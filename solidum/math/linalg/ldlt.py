"""Backend LDLᵀ: factorización simétrica y su inercia comprobada (ADR 0045).

Por la ley de inercia de Sylvester, el número de autovalores negativos de una
matriz simétrica ``K`` es el de su factor diagonal ``D`` en ``K = L·D·Lᵀ``
(con pivotes 1×1 y 2×2, el de los autovalores de ``D``). Es lo que dice si un
equilibrio aceptado es estable: la tangente reducida definida positiva ⇒
estable; con algún autovalor negativo ⇒ inestable. Un LU con pivoteo por
filas no sirve para esto: no conserva la inercia, y extraer ``sign(diag(U))``
no da el número de autovalores negativos.

Dos motores
-----------
- ``"pardiso"``: MKL Pardiso con ``mtype = -2`` (Bunch-Kaufman, estable con
  matrices indefinidas), en un handle propio (:class:`~solidum.math.linalg.
  pardiso.PardisoLDLT`). Inercia de ``iparm(22)`` e ``iparm(23)``.
- ``"superlu"``: SuperLU en modo simétrico sin pivoteo (``MMD_AT_PLUS_A``,
  ``diag_pivot_thresh = 0``). Sin pivoteo, la eliminación es inestable con
  una matriz indefinida (con bloques ``[[δ, 1], [1, δ]]`` y δ = 1e-14 cuenta
  29 negativos de 50, medido por el arquitecto); por eso el conteo sólo se
  acepta si la permutación es simétrica (``perm_r == perm_c``).

Comprobación (los dos motores): el error hacia atrás normado **sin escalar**
(:func:`~solidum.math.linalg.base.normwise_backward_error`) de dos
resoluciones de control (``b = K·1`` y un vector fijo) ≤
``BACKWARD_ERROR_RTOL``. Una factorización estable lo da del orden de
``ε·ρ`` (``ρ``, crecimiento de los factores), y entonces la inercia de la
matriz factorizada es la de ``K`` salvo autovalores menores que ``η·‖K‖``.
Medido sobre 1 880 matrices indefinidas adversarias (banda con diagonales
diminutas, del teórico; bloques δ acoplados, del arquitecto): ningún conteo
comprobado falso con ninguno de los dos motores. El error escalado por la
diagonal no basta: con diagonales diminutas dejaba pasar 2 conteos falsos de
SuperLU y 21 de Pardiso. Pardiso exige además que no haya pivotes
perturbados y que la inercia esté completa (``iparm(22) + iparm(23) = n``).

Es una **prueba**, no un certificado (verificación teórica del 2026-11-29): el
error hacia atrás de dos resoluciones acota la perturbación de la matriz sólo
en esas direcciones, y los autovalores con ``|λ| ≲ η·‖K‖∞`` quedan sin
garantía. En las 1 880 matrices adversarias y en la ventana 1e-14 a 1e-10 no
apareció ningún conteo falso (medido): la defensa es empírica.

``"auto"``: Pardiso si está instalado, si no SuperLU.

Contrato de :class:`LDLTFactorized`
-----------------------------------
- ``n_negative_eigenvalues``: el conteo comprobado, o ``None``
  (``uncertified_reason`` dice por qué).
- ``n_small_pivots``: pivotes con ``|d_i|/|K_ii| < SUSPECT_PIVOT_RTOL``
  (1e-8 respecto de la diagonal, el filtro del ADR 0019), sólo sobre
  diagonales no nulas. Es un filtro: el monitor de estabilidad confirma con
  :func:`nearest_zero_scaled_eigenvalue` si el signo es redondeo (decisión
  del usuario del 2026-11-29). Un pivote perturbado o exactamente nulo deja
  la factorización «no comprobada».
- ``backward_error``: el mayor ``η_N`` de las resoluciones de control.
- ``release()``: suelta la memoria del factor.

Este backend no resuelve el Newton: ``linear_algebra: ldlt`` sigue
resolviéndolo con LU (ver ``dispatcher``). Factorizar el Newton con
Pardiso ``mtype = -2`` sería un cambio de rendimiento con su propio ADR.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from solidum.constants import BACKWARD_ERROR_RTOL, SUSPECT_PIVOT_RTOL
from solidum.core.errors import InvalidParameterError
from solidum.math.linalg.base import (normwise_backward_error, out_of_memory_error, pivot_ratios,
                                      superlu_failure)

try:
    from solidum.math.linalg.pardiso import PardisoLDLT as _PardisoLDLT
    _HAS_PARDISO = True
except ImportError:
    _PardisoLDLT = None
    _HAS_PARDISO = False

ENGINES = ("auto", "pardiso", "superlu")
# Asimetría admitida, relativa a la mayor entrada: la tangente simétrica sale
# del ensamblaje con simetría exacta salvo redondeo de la reducción.
_SYMMETRY_RTOL = 1e-10


class LDLTFactorized:
    """Factorización simétrica retenida con su inercia (ver el módulo)."""

    def __init__(self, *, engine: str, n_negative: int | None, n_small: int,
                 backward_error: float, uncertified_reason: str | None,
                 solve=None, release=None):
        self.engine = engine
        self.n_negative_eigenvalues = n_negative
        self.n_small_pivots = int(n_small)
        self.backward_error = float(backward_error)
        self.uncertified_reason = uncertified_reason
        self._solve = solve
        self._release = release

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self._solve is None:
            raise RuntimeError("LDLTFactorized: la factorización no está disponible.")  # clase C: invariante: sólo un factor no certificado carece de resolución, y stability._classify lo da por «no comprobado» sin resolver con él
        return self._solve(b)

    def release(self) -> None:
        if self._release is not None:
            self._release()
        self._solve = self._release = None


def _symmetry_defect(K) -> float:
    """``max|K − Kᵀ| / max|K|`` (0 en la matriz vacía o nula)."""
    scale = float(abs(K).max()) if K.nnz else 0.0
    if scale == 0.0:
        return 0.0
    D = K - K.T
    return float(abs(D).max()) / scale if D.nnz else 0.0


class LDLTSolver:
    """Factorización ``L·D·Lᵀ`` de una matriz simétrica con su inercia
    comprobada (ADR 0045). ``engine``: ``"auto"``, ``"pardiso"`` o
    ``"superlu"``."""

    name = "ldlt"

    def __init__(self, engine: str = "auto"):
        if engine not in ENGINES:
            raise InvalidParameterError(f"LDLTSolver: motor desconocido {engine!r}; disponibles {ENGINES}.")
        if engine == "pardiso" and not _HAS_PARDISO:
            raise InvalidParameterError("LDLTSolver: el motor 'pardiso' requiere pypardiso.")
        self.engine = ("pardiso" if _HAS_PARDISO else "superlu") if engine == "auto" else engine

    def solve(self, K: sp.spmatrix, b: np.ndarray) -> np.ndarray:
        factor = self.factorize(K)
        try:
            return factor.solve(b)
        finally:
            factor.release()

    def factorize(self, K: sp.spmatrix, *, reuse_analysis_of=None) -> LDLTFactorized:
        K = sp.csr_matrix(K, dtype=np.float64)
        n = K.shape[0]
        if K.shape[0] != K.shape[1]:
            raise ValueError(f"LDLTSolver: la matriz debe ser cuadrada (forma {K.shape}).")  # clase C: mal uso del API: la matriz que recibe del ensamblador es siempre cuadrada
        if n == 0:
            return LDLTFactorized(engine=self.engine, n_negative=0, n_small=0,
                                  backward_error=0.0, uncertified_reason=None,
                                  solve=lambda b: np.zeros(0))
        defect = _symmetry_defect(K)
        if defect > _SYMMETRY_RTOL:
            return LDLTFactorized(
                engine=self.engine, n_negative=None, n_small=0, backward_error=np.nan,
                uncertified_reason=f"la matriz no es simétrica (asimetría relativa {defect:.1e})")
        if self.engine == "pardiso":
            return self._pardiso(K)
        return self._superlu(K)

    @staticmethod
    def _control(K, solve) -> float:
        """Mayor error hacia atrás normado sin escalar de dos resoluciones de
        control: ``b = K·1`` y un vector fijo (determinista)."""
        n = K.shape[0]
        rhs = (K @ np.ones(n), np.cos(np.arange(n) * 0.7071067811865476 + 0.3))
        return max(normwise_backward_error(K, solve(b), b) for b in rhs)

    def _pardiso(self, K) -> LDLTFactorized:
        f = _PardisoLDLT.factorize(K)
        n = K.shape[0]
        try:
            eta = self._control(K, f.solve)
        except RuntimeError:
            eta = np.inf
        n_zero = n - f.n_positive - f.n_negative
        # Un pivote perturbado o un autovalor sin clasificar invalidan la
        # factorización: «no comprobado», no «casi nulo».
        n_small = f.n_small_ratio
        reason = None
        if f.n_perturbed or n_zero:
            reason = (f"la MKL perturbó {f.n_perturbed} pivote(s) o no clasificó "
                      f"{max(n_zero, 0)} autovalor(es)")
        elif not (np.isfinite(eta) and eta <= BACKWARD_ERROR_RTOL):
            reason = (f"la resolución de control no alcanzó la precisión pedida "
                      f"(error hacia atrás {eta:.1e} > {BACKWARD_ERROR_RTOL:.0e})")
        return LDLTFactorized(engine="pardiso", n_negative=None if reason else f.n_negative,
                              n_small=n_small, backward_error=eta, uncertified_reason=reason,
                              solve=f.solve, release=f.release)

    def _superlu(self, K) -> LDLTFactorized:
        A = K.tocsc()
        try:
            lu = spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                           options=dict(SymmetricMode=True))
        except MemoryError:
            raise out_of_memory_error(A.shape[0], "SuperLU, inercia") from None
        except RuntimeError as exc:
            failure = superlu_failure(exc)
            if failure == "memory":
                raise out_of_memory_error(A.shape[0], "SuperLU, inercia") from exc
            if failure == "singular":
                # Pivote exactamente nulo: la eliminación sin pivoteo no puede
                # seguir. Puede ser un autovalor nulo o una diagonal nula de una
                # matriz bien condicionada ([[0, 1], [1, 0]]): no comprobado.
                return LDLTFactorized(
                    engine="superlu", n_negative=None, n_small=0, backward_error=np.inf,
                    uncertified_reason="pivote exactamente nulo en la eliminación sin pivoteo")
            raise
        reason = None
        if not np.array_equal(lu.perm_r, lu.perm_c):
            reason = "SuperLU pivotó por filas (la permutación no es simétrica)"
        d = lu.U.diagonal()
        rows, cols = np.argsort(lu.perm_r), np.argsort(lu.perm_c)
        diag = A.diagonal()
        ratios = pivot_ratios(d, diag, rows=rows, cols=cols)
        # Como en Pardiso: un pivote sobre una diagonal nula no tiene escala
        # propia y no cuenta; su casi singularidad la delata el control.
        scaled = (diag[rows] != 0.0) & (diag[cols] != 0.0)
        n_small = int(np.sum(ratios[scaled] < SUSPECT_PIVOT_RTOL))
        eta = self._control(A, lu.solve)
        if reason is None and not (np.isfinite(eta) and eta <= BACKWARD_ERROR_RTOL):
            reason = (f"la eliminación sin pivoteo perdió precisión (error hacia atrás "
                      f"{eta:.1e} > {BACKWARD_ERROR_RTOL:.0e})")
        return LDLTFactorized(engine="superlu",
                              n_negative=None if reason else int(np.sum(d < 0.0)),
                              n_small=n_small, backward_error=eta, uncertified_reason=reason,
                              solve=lu.solve)


def nearest_zero_scaled_eigenvalue(K, solve, *, residual: bool = False):
    """Autovalor más cercano a cero de la matriz escalada por su diagonal,
    ``K̃ = D^-½·K·D^-½`` (``D = |diag K|``; una diagonal nula cuenta como la
    mayor), con la factorización de ``K`` (``solve(b) = K⁻¹·b``):
    desplazamiento e inversión de Lanczos (ARPACK) con ``K̃⁻¹ = D^½·K⁻¹·D^½``.

    Es la segunda etapa del «indeterminado» (ADR 0045; decisión del usuario
    del 2026-11-29). No depende de las unidades mientras no haya diagonales
    nulas (una diagonal nula se escala con la mayor, y entonces sí). Como usa
    la factorización, es el autovalor de la matriz factorizada ``K + E``, no
    exactamente el de ``K``. Con ``residual=True`` devuelve ``(μ, ρ)`` con
    ``ρ = ‖K̃x − μx‖₂`` (``x`` unitario) calculado con la ``K̃`` verdadera: la
    perturbación de la factorización en esa dirección, y ``K̃`` tiene un
    autovalor a distancia ≤ ρ de μ. Con pocas incógnitas se calcula denso;
    ARPACK arranca de un vector fijo, así que el resultado es determinista.
    Lanza ``RuntimeError`` si ARPACK no converge."""
    K = sp.csr_matrix(K, dtype=np.float64)
    n = K.shape[0]
    d = np.abs(K.diagonal())
    scale = float(d.max()) if d.size and d.max() > 0.0 else 1.0
    s = 1.0 / np.sqrt(np.where(d > 0.0, d, scale))
    if n <= 50:
        Kt = (s[:, None] * K.toarray()) * s[None, :]
        w, V = np.linalg.eigh(Kt)
        i = int(np.argmin(np.abs(w)))
        mu = float(w[i])
        if not residual:
            return mu
        x = V[:, i]
        return mu, float(np.linalg.norm(Kt @ x - mu * x))
    A = spla.LinearOperator((n, n), matvec=lambda x: s * (K @ (s * x)), dtype=np.float64)
    Op = spla.LinearOperator((n, n), matvec=lambda x: solve(x / s) / s, dtype=np.float64)
    try:
        v0 = np.cos(np.arange(n) * 0.7071067811865476 + 0.3) + 1.5
        w, V = spla.eigsh(A, k=1, sigma=0.0, which="LM", OPinv=Op, tol=1e-10, v0=v0,
                          maxiter=max(200, n), return_eigenvectors=True)
    except spla.ArpackNoConvergence as exc:
        raise RuntimeError(f"ARPACK no convergió ({exc})") from exc  # clase C: señal; la captura stability._confirm (único consumidor), que deja el paso «indeterminado»
    mu = float(w[0])
    if not residual:
        return mu
    x = V[:, 0] / np.linalg.norm(V[:, 0])
    return mu, float(np.linalg.norm(A @ x - mu * x))
