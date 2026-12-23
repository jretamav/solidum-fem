"""Corrector de Newton compartido por los solvers no lineales (ADR 0015).

Los cinco solvers iterativos del proyecto —Newton-Raphson incremental,
arc-length cilíndrico y por disipación, Newton-Newmark y Newton-HHT—
ejecutan el mismo bucle de corrección:

1. ensamblar **una vez** en el iterado corriente;
2. formar el residuo y evaluar la convergencia con el par
   ``(‖R(x_k)‖, ‖δ_{k−1}‖)`` (criterio dual, ADR 0007), calibrando el
   criterio en el primer ensamblaje;
3. si converge, comitear el estado trial de ese ensamblaje;
4. si no, calcular la corrección resolviendo con el backend algebraico
   (fallback Cholesky → LU, Newton modificado con factorización congelada,
   ADR 0003), aplicar el line search opcional (descenso no monótono,
   ADR 0011) y avanzar;
5. al agotar el presupuesto, devolver el historial de residuos para que el
   solver clasifique la divergencia (ADR 0011) o biseque su paso.

Lo que cambia de un solver a otro —qué es el iterado (``U``; ``(U, λ)``;
``(u, u̇, ü)``), cómo se forma el residuo, cómo se reduce y resuelve el
sistema tangente, cómo se aplica la corrección— lo aporta un objeto
:class:`NewtonProblem` que cada solver construye por paso. El corrector
no conoce la física ni la cinemática temporal: sólo el protocolo.

Por qué un objeto por paso y no una función: el problema lleva datos del
paso (carga del paso, predictores de Newmark, longitud de arco, término
``α·X_n`` de HHT) y estado del paso (``dU`` acumulado, ``λ`` corriente)
que sólo tienen sentido dentro de él; el corrector, en cambio, conserva
entre pasos lo que sí persiste: el backend algebraico y su degradación a
LU.

Equivalencia: la migración de cada solver a este corrector no cambia
ninguna operación ni su orden; los resultados son los mismos bit a bit
salvo donde se indique en el ADR.
"""
from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np
import scipy.sparse as sp

from solidum.constants import (
    EQUILIBRIUM_RTOL,
    LINE_SEARCH_MAX_BACKTRACKS,
    LINE_SEARCH_RHO,
    MAX_STEP_REVISIONS,
)
from solidum.core.errors import InadmissibleIterateError
from solidum.math.convergence import ConvergenceCriterion, ConvergenceState
from solidum.core.load_vector import is_follower_load
from solidum.math.linalg import IterativeNotConvergedError, StiffnessProperties, select_solver
from solidum.math.solvers._shared import CholeskyNotPositiveDefiniteError, _log
from solidum.math.solvers.diagnostics import (
    IllPosedSystemError,
    InadmissibleIterateStopError,
    SolverDivergedError,
    StepConstraintError,
    StepRevisionError,
    classify_divergence,
)

SolveFn = Callable[[Any, np.ndarray], np.ndarray]


@dataclass
class _Retained:
    """Factorización retenida por el corrector y una copia de la matriz que
    factorizó (ADR 0040): la copia sirve para reconocer una matriz idéntica y
    para factorizarla otra vez si el backend perdió el factor."""

    factor: Any
    matrix: Any


def _copy_matrix(A):
    """Copia de ``A`` (datos, índices y punteros si es dispersa): quien la
    pasó puede modificarla después en sitio."""
    return A.copy() if sp.issparse(A) else np.array(A, copy=True)


def _same_matrix(A, B) -> bool:
    """``True`` si ``A`` y ``B`` son la misma matriz bit a bit: misma forma y
    formato y, si son CSR/CSC, mismos punteros, índices y valores (un cero
    explícito no equivale a una entrada ausente; un NaN nunca coincide)."""
    if B is None or A.shape != B.shape:
        return False
    if sp.issparse(A) and sp.issparse(B):
        if A.format != B.format or A.format not in ("csr", "csc") or A.nnz != B.nnz:
            return False
        return (np.array_equal(A.indptr, B.indptr) and np.array_equal(A.indices, B.indices)
                and np.array_equal(A.data, B.data))
    if isinstance(A, np.ndarray) and isinstance(B, np.ndarray):
        return np.array_equal(A, B)
    return False


def _relative_residual(A, b: np.ndarray, x: np.ndarray) -> float:
    """``‖b − A·x‖/‖b‖`` (``inf`` si no es finito; 0 con ``b`` nulo)."""
    b_norm = float(np.linalg.norm(b))
    if b_norm == 0.0:
        return 0.0
    rel = float(np.linalg.norm(b - A @ x)) / b_norm
    return rel if np.isfinite(rel) else np.inf


def _finite(x: np.ndarray) -> np.ndarray:
    """Vigilancia única de la solución de toda resolución del corrector
    (fresca, reutilizada o congelada): una no finita delata una tangente
    singular o casi singular (ADR 0011)."""
    if not np.all(np.isfinite(x)):
        raise RuntimeError(  # clase C: señal de tangente singular; la capturan el bucle de Newton y los predictores del arco y del módulo de disipación (except RuntimeError)
            "La solución del sistema tangente no es finita (matriz singular o "
            "casi singular).")
    return x


class CorrectionAborted(Exception):
    """El problema no puede producir la corrección de esta iteración
    (raíces imaginarias del arco, denominador nulo en la restricción del
    control indirecto de desplazamiento, …). El corrector abandona el paso
    como *no convergido*
    sin marcarlo como tangente singular."""


class NewtonProblem(Protocol):
    """Lo que un solver aporta al corrector para un paso.

    ``x`` es el iterado, opaco para el corrector (un vector, una tupla,
    …); ``state`` es lo que devuelve :meth:`assemble` (típicamente
    ``Assembler.assemble_loaded_system``: ``(K, F_int, forces)``; el monitor
    de estabilidad lee ``state[0]`` y ``state[1]``), también opaco. Todas las evaluaciones del paso se
    hacen a través de estos métodos, así que un solver nuevo escribe sólo
    su física y hereda el bucle, el backend, el line search y la
    telemetría.
    """

    def assemble(self, x) -> Any:
        """Ensambla en ``x`` (único ensamblaje por iteración) y devuelve el
        estado que consumen el resto de métodos. Deja el trial de los
        elementos evaluado en ``x``. Con cargas, ``Assembler.
        assemble_loaded_system(U, self.load_terms(x))``: las cargas que
        ensambla son las de :meth:`load_terms` (ADR 0047)."""

    def load_terms(self, x=None) -> tuple:
        """Cargas del paso como ``((carga, coeficiente), …)`` (ADR 0047,
        punto 5): con ``x``, los coeficientes de ese iterado (en el arco λ es
        incógnita); sin él, los vigentes. Una sola fuente: :meth:`assemble`
        ensambla ``load_terms(x)`` y el corrector decide con ``load_terms()``
        la simetría de la tangente (una carga con presión seguidora puede
        hacerla no simétrica; su veredicto no depende del coeficiente).
        Obligatorio: un problema que no lo defina falla antes de ensamblar, en
        lugar de declarar «sin cargas» en silencio (N5)."""

    # g_start: atributo **obligatorio** (``_PROTOCOL_ATTRIBUTES``): los valores
    # impuestos al empezar la etapa (``None`` si son nulos), que entran en el
    # criterio de simetría de la presión seguidora con el par (g₀, g) (ADR
    # 0047, punto 5; revisión del diff del paso 2a, A2: sin él el veredicto
    # pasaba a «simétrica», el lado inseguro).

    def residual(self, x, state) -> np.ndarray:
        """Residuo completo (todos los DOF) en ``x``."""

    def residual_norm(self, R: np.ndarray) -> float:
        """Norma del residuo que entra al criterio: la del equilibrio
        reducido, ``‖TᵀR‖`` con ``u = T·u_libre + g`` (ADR 0004). Con sólo
        condiciones de Dirichlet coincide con ``‖R[libres]‖``; con
        restricciones multipunto ``R[libres]`` no se anula en la solución,
        porque la fuerza de cada esclavo pasa a sus maestros."""

    def calibration_scales(self, x, state) -> tuple[float, float]:
        """``(escala de fuerza, escala de desplazamiento)`` para calibrar el
        criterio en el primer ensamblaje (ADR 0007)."""

    def reference_force(self, x, state) -> float:
        """Escala de fuerza corriente del criterio (``max(‖F_ext‖, ‖F_int‖)``)."""

    def roundoff_force(self, x, state) -> float:
        """Escala del error de redondeo de ``‖TᵀR‖`` en ``x``, en unidades de
        fuerza: :func:`solidum.math.convergence.roundoff_scale` con los
        operadores del residuo y el operador ``T`` de la reducción
        (``(K, U)`` en estática; ``(K, u)``, ``(C, u̇)``, ``(M, ü)`` en
        dinámica). Es el piso del criterio de fuerza (ADR 0007, enmienda del
        2026-11-27)."""

    def x_norm(self, x) -> float:
        """Norma del iterado para el criterio en desplazamiento."""

    def correction(self, x, state, R: np.ndarray, solve: SolveFn) -> Any:
        """Corrección ``dx`` a partir del sistema tangente. Resuelve con
        ``solve(A, b)`` (backend del corrector, con fallback y Newton
        modificado). Lanza ``RuntimeError`` si la tangente es singular
        (lo propaga el backend) o :class:`CorrectionAborted` si la
        corrección no existe."""

    def apply(self, x, dx, alpha: float) -> tuple[Any, float]:
        """``(x + α·dx, ‖incremento‖)``: el iterado avanzado y la norma del
        incremento que entra al criterio en desplazamiento."""

    def on_converged(self, x, state) -> bool | None:
        """Se llama con el iterado convergido y el estado de su ensamblaje
        (típicamente: comitear). Devuelve ``False`` si **no** confirma el paso
        (el del arco que rebasa ``max_lambda`` y se repetirá con llegada
        exacta); ``None`` o ``True``, confirmado. Sólo tras un paso confirmado
        se llama al observador del corrector (ADR 0045)."""

    # Para el monitor de estabilidad (ADR 0045; lo exige el observador, no
    # el bucle):
    # PATH_FOLLOWING: bool — True si λ es incógnita (familia del arco).
    # def reduced_tangent(self, x, state):
    #     """``Tᵀ·K·T`` del ensamblaje ``state`` del iterado ``x``."""
    # def load_factor_of(self, x) -> float: ...
    # def displacements_of(self, x) -> np.ndarray: ...
    # def path_direction(self, x, state, solve) -> float:
    #     """Sólo con PATH_FOLLOWING: signo de dλ/ds en ``x`` (> 0 si λ crece
    #     a lo largo del camino recorrido), con la tangente ``K⁻¹·F_ref``
    #     resuelta con ``solve(A, b)``."""

    # Opcional (ADR 0041):
    # def revise(self, x) -> bool:
    #     """Revisión del paso convergido, antes de ``on_converged``: ``True``
    #     si algún elemento cambió una decisión discreta con el campo de
    #     ``x`` (``assembler.revise_all_steps``). El corrector no confirma y
    #     repite la corrección desde el iterado inicial del intento."""


@dataclass
class CorrectorResult:
    """Resultado de :meth:`NewtonCorrector.run` sobre un paso."""

    converged: bool
    x: Any
    state: Any
    n_solves: int
    residual_history: list[float] = field(default_factory=list)
    delta_history: list[float] = field(default_factory=list)
    singular_tangent: bool = False
    # Diagnóstico del backend algebraico cuando el sistema tangente no se
    # pudo resolver por una causa distinta de la singularidad (solver
    # iterativo sin convergencia, ADR 0018). Se añade al mensaje de la
    # excepción tipada para que el usuario vea la causa real.
    linear_solver_note: str = ""
    # Mayor residuo relativo ‖b − A·x‖/‖b‖ de las resoluciones del paso con
    # factorización fresca (ADR 0019). Sólo diagnóstico: el algoritmo no lo
    # usa (resolver sistemas casi singulares es legítimo cerca de un punto
    # límite), pero si el paso fracasa y es grande, la causa probable es una
    # tangente singular —p. ej. un mecanismo— y así se informa.
    max_linear_residual: float = 0.0
    aborted: bool = False
    # Motivo con que el problema abortó la corrección (``CorrectionAborted``):
    # p. ej. las raíces imaginarias de la restricción del arco (ADR 0025).
    abort_reason: str = ""
    last_alpha: float = 1.0
    last_residual: float = float("inf")
    last_delta: float = 0.0
    last_conv: ConvergenceState | None = None
    # Revisión del paso convergido (ADR 0041): veces que el intento se repitió
    # porque un elemento cambió una decisión discreta, resoluciones de las
    # rondas descartadas (``n_solves`` cuenta sólo la última) y si se agotó
    # el tope ``MAX_STEP_REVISIONS``.
    n_revisions: int = 0
    revision_solves: int = 0
    revisions_exhausted: bool = False
    # El residuo del iterado no es finito: algún punto material no devolvió
    # un esfuerzo válido (p. ej. su problema local no convergió, spec de
    # FixedSmearedCrack2D §8b). El intento se abandona sin resolver con él.
    nonfinite_residual: bool = False
    # El iterado no es admisible en un punto (ADR 0049 punto 11): un elemento
    # de cinemática no lineal invertido (det F ≤ 0, spec Quad4TL §13), un
    # corrotacional de longitud nula, el ápice de Drucker-Prager con ψ = 0.
    # El mensaje que nombra la causa; el intento se abandona y el solver que
    # llama biseca el paso, y en el piso lo lleva su error tipado.
    inadmissible_iterate: str = ""

    def revision_note(self) -> str:
        """Fragmento para la línea INFO del paso del solver (ADR 0025): las
        revisiones del paso convergido que lo repitieron (ADR 0041)."""
        return revision_note(self.n_revisions)

    def failure_reason(self) -> str:
        """Motivo breve de un paso que no convergió, para el registro del
        solver que lo reintenta (ADR 0025)."""
        if self.revisions_exhausted:
            return (f"el estado discreto de los elementos siguió cambiando tras "
                    f"{MAX_STEP_REVISIONS} revisiones del paso convergido (ADR 0041): "
                    f"las decisiones de revise_step no se estabilizaron en el paso")
        if self.aborted:
            return self.abort_reason or "la restricción del paso no tiene solución"
        if self.inadmissible_iterate:
            return self.inadmissible_iterate
        if self.nonfinite_residual:
            return ("el residuo no es finito: algún punto material no devolvió un "
                    "esfuerzo válido (su problema local no convergió)")
        if self.linear_solver_note:
            return self.linear_solver_note
        if self.singular_tangent:
            return "tangente singular"
        return f"sin convergencia en {self.n_solves} resoluciones"

    def divergence_error(self, *, last_load_factor: float, n_bisections: int = 0,
                         extra_message: str = "") -> SolverDivergedError:
        """Excepción tipada del modo de divergencia observado (ADR 0011),
        lista para lanzar. Si el problema abortó porque la restricción del
        paso no tiene solución, :class:`StepConstraintError` con el motivo
        (ADR 0025). Si se agotaron las revisiones del paso convergido (ADR
        0041), :class:`StepRevisionError`: el Newton convergía, lo que no
        termina es el estado discreto."""
        if self.revisions_exhausted:
            return StepRevisionError(
                last_residual=self.last_residual,
                last_delta=self.last_delta,
                last_load_factor=last_load_factor,
                n_bisections=n_bisections,
                extra_message=(f"{extra_message}; " if extra_message else "") + self.failure_reason(),
            )
        if self.aborted:
            reason = self.failure_reason()
            return StepConstraintError(
                last_residual=self.last_residual,
                last_delta=self.last_delta,
                last_load_factor=last_load_factor,
                n_bisections=n_bisections,
                extra_message=(f"{extra_message}; " if extra_message else "") + reason,
            )
        if self.inadmissible_iterate:
            # El último intento llegó a un iterado no admisible (ADR 0049
            # punto 11): la causa es ésa, no un modo de divergencia de Newton.
            return InadmissibleIterateStopError(
                last_residual=self.last_residual,
                last_delta=self.last_delta,
                last_load_factor=last_load_factor,
                n_bisections=n_bisections,
                extra_message=(f"{extra_message}; " if extra_message else "")
                + self.inadmissible_iterate,
            )
        bad_linear = self.max_linear_residual > EQUILIBRIUM_RTOL
        err_cls = classify_divergence(
            self.residual_history, self.delta_history,
            singular_tangent_detected=self.singular_tangent or bad_linear,
        )
        note = self.linear_solver_note
        if self.nonfinite_residual and not note:
            note = self.failure_reason()
        if bad_linear and not note:
            note = (f"el sistema tangente no se pudo resolver con precisión "
                    f"(residuo lineal relativo {self.max_linear_residual:.1e}): "
                    f"la tangente es singular o casi singular")
        if note:
            extra_message = (f"{extra_message}; " if extra_message else "") + note
        return err_cls(
            last_residual=self.last_residual,
            last_delta=self.last_delta,
            last_load_factor=last_load_factor,
            n_bisections=n_bisections,
            extra_message=extra_message,
        )


class NewtonCorrector:
    """Bucle de corrección de Newton con backend algebraico persistente.

    Parameters
    ----------
    convergence
        Criterio dual (ADR 0007). Se calibra en el primer ensamblaje.
    max_iter
        Presupuesto de resoluciones por paso (``max_iter + 1`` evaluaciones
        del residuo).
    is_symmetric, is_positive_definite
        Propiedades declaradas de la tangente para el despachador
        (ADR 0003). Si Cholesky reporta no-positividad el corrector
        degrada a LU para el resto del análisis.
    linear_algebra
        Override del backend (``"auto"``, ``"cholesky"``, ``"pardiso"``,
        ``"lu"``, ``"iterative[:precondicionador]"``).
    freeze_tangent_after_iter
        Newton modificado (ADR 0003 fase 2): factoriza fresca las primeras
        ``N`` iteraciones del paso y reusa la factorización después.
        ``None`` ⇒ Newton estándar.
    line_search
        Descenso no monótono (ADR 0011): acepta ``α = 1`` si baja el
        residuo y hace backtracking sólo cuando el paso completo lo sube.
    verbose
        Registra una línea por iteración evaluada (INFO). Los solvers
        transitorios lo desactivan y registran una línea por paso.
    near_nullspace
        Proveedor perezoso del casi-núcleo del sistema reducido
        (``Assembler.near_nullspace``) para el precondicionador AMG del
        backend iterativo (ADR 0018). Lo ignoran los demás backends.
    symmetry
        Proveedor del veredicto de simetría de la tangente,
        ``symmetry(terms, g_start) -> bool`` (``Assembler.tangent_symmetry``;
        ADR 0047, punto 5). Se consulta antes de **cada** factorización fresca
        con los términos de carga vigentes (:meth:`set_load_terms`; ``run``
        los toma del problema): una presión seguidora o un cambio de apoyos
        puede volver no simétrica la tangente a mitad del análisis. Sin
        proveedor, ``is_symmetric`` fijo, como antes.
    """

    def __init__(self, convergence: ConvergenceCriterion, *, max_iter: int,
                 is_symmetric: bool, is_positive_definite: bool = True,
                 linear_algebra: str = "auto",
                 freeze_tangent_after_iter: int | None = None,
                 line_search: bool = False, verbose: bool = True,
                 near_nullspace=None, symmetry=None):
        self.convergence = convergence
        self.max_iter = int(max_iter)
        self.is_symmetric = bool(is_symmetric)
        self.linear_algebra = str(linear_algebra)
        self.freeze_tangent_after_iter = freeze_tangent_after_iter
        self.line_search = bool(line_search)
        self.verbose = bool(verbose)
        self._is_pd = bool(is_positive_definite)
        self.near_nullspace = near_nullspace
        self.symmetry = symmetry
        # Términos de carga vigentes y valores impuestos de partida, para el
        # proveedor de simetría (ADR 0047, punto 5).
        self._load_terms: tuple = ()
        self._g_start = None
        self._linalg = None
        self._linalg_size: int | None = None
        # Factorizaciones retenidas (ADR 0040): la última fresca, que sobrevive
        # al paso y se reutiliza si la matriz es idéntica, y la congelada del
        # Newton modificado, por paso.
        self._last: _Retained | None = None
        self._frozen: _Retained | None = None
        # La cadena de análisis simbólicos (ADR 0040) se rompe hasta el
        # próximo ``release`` en cuanto una factorización perturba pivotes.
        self._chain_ok = True
        self._max_linear_residual = 0.0
        self._factor_inspector: Callable[[Any], None] | None = None
        # Observador del paso confirmado (ADR 0045): ``observer(problem, x,
        # state)`` tras un ``on_converged`` que confirmó. Lo instala y lo quita
        # :func:`releases_corrector` en los solvers estáticos; ``None`` en el
        # resto. Su factorización es aparte de la del Newton.
        self.accepted_step_observer: Callable[[Any, Any, Any], None] | None = None

    # ------------------------------------------------------------------
    # Backend algebraico
    # ------------------------------------------------------------------

    @property
    def is_positive_definite(self) -> bool:
        """``False`` una vez degradado a LU."""
        return self._is_pd

    @property
    def frozen_factor(self):
        """Factorización congelada vigente (Newton modificado) o ``None``."""
        return None if self._frozen is None else self._frozen.factor

    def _backend(self, n: int):
        if self._linalg is None or self._linalg_size != n:
            props = StiffnessProperties(
                is_symmetric=self.is_symmetric,
                is_positive_definite=self._is_pd,
                size=n,
                near_nullspace=self.near_nullspace,
            )
            self._linalg = select_solver(props, override=self.linear_algebra)
            self._linalg_size = n
        return self._linalg

    def set_load_terms(self, terms, g_start=None) -> None:
        """Términos de carga vigentes (``((carga, coeficiente), …)``) y valores
        impuestos al empezar la etapa, con los que el proveedor ``symmetry``
        decide la simetría antes de cada factorización fresca. Los fija cada
        ``solve`` al empezar (antes de la red de seguridad y del predictor) y
        ``run`` con los del problema. Actualiza el veredicto en el acto."""
        terms = tuple(terms)
        if self.symmetry is None and any(is_follower_load(F) for F, _ in terms):
            # Validación temprana (revisión del diff del paso 2a, B9): sin
            # proveedor el veredicto sería el del constructor, que no ve la
            # rigidez de carga, no simétrica en general.
            raise TypeError(  # clase C: mal uso del API: el corrector de un análisis con presión seguidora se construye con su proveedor de simetría
                "NewtonCorrector: los términos de carga tienen presión seguidora y el corrector "
                "no tiene proveedor de simetría; constrúyalo con "
                "symmetry=assembler.tangent_symmetry (ADR 0047, punto 5).")
        self._load_terms = terms
        self._g_start = g_start
        self._refresh_symmetry()

    def _refresh_symmetry(self) -> None:
        if self.symmetry is None:
            return
        flag = bool(self.symmetry(self._load_terms, self._g_start))
        if flag != self.is_symmetric:
            self.set_symmetric(flag)

    def set_symmetric(self, flag: bool) -> None:
        """Cambia el veredicto de simetría: suelta el backend y las
        factorizaciones retenidas (eran de otro tipo de matriz). No toca el
        inspector pendiente de la red de seguridad (ADR 0019) ni la
        degradación a LU."""
        self.is_symmetric = bool(flag)
        self._linalg = None
        self._linalg_size = None
        self._last = None
        self._frozen = None
        # ``_chain_ok`` no se toca: tras pivotes perturbados la cadena de
        # análisis simbólicos queda rota hasta ``release`` (ADR 0040; revisión
        # del diff del paso 2a, B2).

    def _degrade_to_lu(self, n: int):
        _log.warning("Cholesky reportó no-positividad. Degradando a LU para el resto del análisis.")
        self._is_pd = False
        self._linalg = None
        self._last = None
        self._frozen = None
        return self._backend(n)

    def inspect_next_factorization(self, inspector: Callable[[Any, Any], None]) -> None:
        """Entrega a ``inspector`` la próxima factorización fresca, antes de
        usarla, y lo olvida.

        Lo usa la red de seguridad del ADR 0019
        (:func:`~solidum.math.solvers.model_checks.check_initial_tangent`)
        para buscar mecanismos internos en la tangente inicial sin factorizar
        dos veces. ``inspector(factor, A)`` recibe el objeto factorizado (con
        ``n_small_pivots``) y la matriz factorizada, o ``factor = None`` si la
        factorización directa falló por un pivote exactamente nulo; en ese
        caso el ``RuntimeError`` del backend se propaga después, como
        siempre. Si ``inspector`` lanza :class:`IllPosedSystemError`, el
        corrector no la toma por una tangente singular: se propaga hasta el
        usuario."""
        self._factor_inspector = inspector

    def _factorize(self, linalg, A, n: int, previous=None):
        """``linalg.factorize(A)`` con el fallback Cholesky → LU.
        ``previous``: factor anterior de la cadena cuyo análisis simbólico
        puede reutilizar el backend (ADR 0040); sólo llega a los backends que
        lo declaran (``reuses_analysis``), así que los demás no tienen que
        aceptar el argumento."""
        try:
            if previous is not None:
                return linalg.factorize(A, reuse_analysis_of=previous)
            return linalg.factorize(A)
        except CholeskyNotPositiveDefiniteError:
            return self._degrade_to_lu(n).factorize(A)

    def _inspected_factorize(self, linalg, A, n: int, previous=None):
        """Factoriza y entrega el factor al inspector pendiente (ver
        :meth:`inspect_next_factorization`)."""
        inspector, self._factor_inspector = self._factor_inspector, None
        try:
            factor = self._factorize(linalg, A, n, previous)
        except RuntimeError:
            inspector(None, A)       # pivote exactamente nulo
            raise
        inspector(factor, A)
        return factor

    def _current(self, entry: _Retained, linalg, n: int):
        """El factor de ``entry`` listo para resolver: si otra factorización
        lo reemplazó en el backend (``is_current`` falso), se factoriza otra
        vez **su** matriz, lo que conserva la semántica del Newton
        modificado (ADR 0040)."""
        if not getattr(entry.factor, "is_current", True):
            entry.factor = self._factorize(linalg, entry.matrix, n)
        return entry.factor

    def _fresh_factor(self, linalg, A, n: int):
        """Factorización de ``A``: la última, si ``A`` es idéntica a la matriz
        que factorizó (forma, formato, patrón y valores, bit a bit); si no,
        una nueva, que pasa a ser la última (ADR 0040).

        Con IMPL-EX o con material elástico la tangente no depende del
        iterado y se reutiliza dentro del paso (y entre pasos elásticos); con
        daño implícito, plasticidad, contacto o no linealidad geométrica la
        matriz cambia y se factoriza como siempre. La comparación no pide
        nada a materiales ni elementos."""
        last = self._last
        if last is not None and _same_matrix(A, last.matrix):
            factor = self._current(last, linalg, n)
            if self._factor_inspector is not None:
                inspector, self._factor_inspector = self._factor_inspector, None
                inspector(factor, last.matrix)
            # Un inspector puede factorizar otra matriz en el mismo backend
            # (Pardiso guarda una sola): se comprueba otra vez.
            return self._current(last, linalg, n)
        # Matriz nueva. La factorización anterior se suelta antes de calcular
        # la nueva, para no tener dos vivas a la vez (memoria pico); sólo se
        # conserva si el backend puede reutilizar su análisis simbólico, y
        # entonces la memoria del factor ya es la del handle (Pardiso).
        previous = None
        if last is not None and self._chain_ok and getattr(linalg, "reuses_analysis", False):
            previous = last.factor
        self._last = last = None
        # Se factoriza la copia, que sólo posee el corrector: el backend puede
        # conservar la matriz (Pardiso la usa en el refinamiento de cada
        # resolución), y quien pasó ``A`` puede modificarla después en sitio.
        matrix = _copy_matrix(A)
        if self._factor_inspector is not None:
            factor = self._inspected_factorize(linalg, matrix, n, previous)
        else:
            factor = self._factorize(linalg, matrix, n, previous)
        self._last = _Retained(factor, matrix)
        self._watch_chain(factor)
        return self._current(self._last, linalg, n)

    def _watch_chain(self, factor) -> None:
        """Rompe la cadena de análisis simbólicos (ADR 0040) para el resto
        del análisis si la factorización perturbó pivotes: la matriz es
        singular o casi (un mecanismo), y entonces la solución depende de la
        escala de la factorización aunque su residuo sea pequeño. Medido: una
        armadura corrotacional con mecanismo «convergía» a un colapso con el
        análisis reutilizado en vez de dar tangente singular. Sin cadena, cada
        factorización hace su propio análisis, como antes del ADR 0040. Un
        análisis bien planteado no perturba pivotes y no pierde nada."""
        if getattr(factor, "n_perturbed_pivots", 0):
            self._chain_ok = False

    def solve(self, A, b: np.ndarray, iteration: int = 0) -> np.ndarray:
        """``A·x = b`` con la política del corrector: fallback Cholesky → LU,
        factorización reutilizada si ``A`` es idéntica a la última
        factorizada (ADR 0040) y, con ``freeze_tangent_after_iter``,
        factorización congelada a partir de la iteración indicada. Propaga
        ``RuntimeError`` del backend (tangente singular) y lo lanza si la
        solución no es finita."""
        n = A.shape[0]
        frozen = (self.freeze_tangent_after_iter is not None and self._frozen is not None
                  and iteration >= self.freeze_tangent_after_iter
                  and self._frozen.matrix.shape == A.shape)
        if not frozen:
            # Veredicto de simetría antes de toda factorización fresca (ADR
            # 0047, punto 5; revisión del plan del paso 2, P2).
            self._refresh_symmetry()
        linalg = self._backend(n)
        if frozen:
            # Tangente congelada: se resuelve con la matriz de una iteración
            # anterior a propósito, así que el residuo frente a A no significa
            # nada. Si las restricciones cambiaron el número de incógnitas
            # entre iteraciones (contacto), la congelada no sirve y se
            # factoriza la matriz nueva.
            return _finite(self._current(self._frozen, linalg, n).solve(b))
        factor = self._fresh_factor(linalg, A, n)
        if self.freeze_tangent_after_iter is not None:
            self._frozen = self._last
        x = self._solve_with_reference_fallback(factor, linalg, A, b, n)
        self._record_linear_residual(A, b, x)
        return x

    def _solve_with_reference_fallback(self, factor, linalg, A, b: np.ndarray, n: int):
        """``factor.solve(b)``; si el factor reutilizó el análisis simbólico de
        otra matriz (``shares_analysis``) y la resolución no es exacta —residuo
        relativo por encima de ``EQUILIBRIUM_RTOL``, el umbral con el que la
        red de seguridad declara casi singular una resolución (ADR 0019), o
        solución no finita—, se repite con la factorización de referencia, de
        análisis propio (ADR 0040).

        En un sistema bien condicionado el análisis reutilizado sólo cambia el
        redondeo; en uno casi singular (un mecanismo) el redondeo se amplifica
        con el condicionamiento y la solución depende de la escala de la
        factorización: medido, una armadura corrotacional con mecanismo
        «convergía» a un colapso en lugar de dar tangente singular. Con la
        de referencia, el diagnóstico es el de siempre."""
        try:
            x = factor.solve(b)
        except RuntimeError:
            if not getattr(factor, "shares_analysis", False):
                raise
            x = None
        if getattr(factor, "shares_analysis", False):
            if x is None or not (_relative_residual(A, b, x) <= EQUILIBRIUM_RTOL):
                entry = self._last
                entry.factor = None
                entry.factor = factor = self._factorize(linalg, entry.matrix, n)
                self._watch_chain(factor)
                x = factor.solve(b)
        return _finite(x)

    def _record_linear_residual(self, A, b: np.ndarray, x: np.ndarray) -> None:
        """Telemetría del ADR 0019: residuo relativo de la resolución (un
        producto matriz-vector). No interviene en el algoritmo."""
        if float(np.linalg.norm(b)) > 0.0:
            self._max_linear_residual = max(self._max_linear_residual,
                                            _relative_residual(A, b, x))

    def reset_step(self) -> None:
        """Descarta la factorización congelada: la tangente cambia con el
        iterado convergido, así que no vale para el paso siguiente. La última
        factorización se conserva: sólo se reutiliza con una matriz idéntica."""
        self._frozen = None

    def release(self) -> None:
        """Suelta las factorizaciones retenidas. Lo llama cada solver al
        terminar su ``solve()``: con LU, Cholesky o el iterativo el factor
        ocupa memoria propia, y la primera factorización del análisis
        siguiente hace su propio análisis simbólico (ADR 0040)."""
        self._last = None
        self._frozen = None
        self._chain_ok = True
        # Los términos del análisis que termina: no se retienen (B8).
        self._load_terms = ()
        self._g_start = None

    # ------------------------------------------------------------------
    # Bucle de corrección
    # ------------------------------------------------------------------

    def run(self, problem: NewtonProblem, x0, *, check_initial: bool = True,
            initial_delta_norm: float = 0.0) -> CorrectorResult:
        """Corrige ``x0`` hasta converger o agotar ``max_iter`` resoluciones.

        Parameters
        ----------
        check_initial
            Evaluar el criterio en la iteración 0 (antes de resolver). El
            Newton incremental lo desactiva: su iterado inicial es el
            convergido del paso anterior y aún no incorpora el incremento
            de Dirichlet del paso, así que todo paso hace al menos una
            resolución. Los solvers con predictor propio (arc-length,
            Newmark) sí evalúan el iterado predicho.
        initial_delta_norm
            Norma del incremento que produjo ``x0`` (el predictor), para el
            criterio en desplazamiento de la iteración 0.

        Revisión del paso convergido (ADR 0041): si el problema tiene
        ``revise(x)`` y devuelve ``True`` al converger, el intento no se
        confirma y la corrección se repite desde ``x0`` con la decisión
        discreta nueva, hasta que una revisión no cambia nada o se agota
        ``MAX_STEP_REVISIONS`` (entonces el intento fracasa).
        """
        _check_protocol(problem)
        self.set_load_terms(problem.load_terms(), problem.g_start)
        # Lo que el observador del paso confirmado pide al problema (ADR
        # 0045), validado antes de ensamblar y no tras confirmar el paso.
        check = getattr(self.accepted_step_observer, "check_problem", None)
        if check is not None:
            check(problem)
        x = x0
        try:
            state = problem.assemble(x)
        except InadmissibleIterateError as exc:
            # El iterado inicial ya no es admisible (p. ej. invierte un
            # elemento): el intento fracasa (el solver biseca el paso).
            _log.debug(str(exc))
            self.reset_step()
            return CorrectorResult(converged=False, x=x, state=None, n_solves=0,
                                   inadmissible_iterate=str(exc))
        result = CorrectorResult(converged=False, x=x, state=state, n_solves=0)
        self._max_linear_residual = 0.0
        delta_norm = float(initial_delta_norm)
        R_norm = float("inf")
        revise = getattr(problem, "revise", None)
        # Ancla del piso de redondeo en este intento (ADR 0007, segunda
        # enmienda del 2026-11-27): ‖x_1‖ + ‖δx_0‖, fijada en la primera
        # evaluación tras una corrección de Newton (con line search, la
        # corrección aplicada ‖α·δx_0‖). El iterado 0 (predictor) se evalúa
        # sin ancla: aún no hay Newton que pueda divergir.
        anchor = None

        iteration = 0
        while True:
            R = problem.residual(x, state)
            R_norm = problem.residual_norm(R)
            if not (np.isfinite(R_norm) and np.all(np.isfinite(R))):
                # Un punto material sin esfuerzo válido: resolver con este
                # residuo daría una corrección no finita, que se confundiría
                # con una tangente singular. El solver que llama repite el
                # paso más corto (bisección). Se mira el residuo completo y
                # no sólo ‖TᵀR‖: el punto puede estar en un elemento con
                # todos sus grados de libertad prescritos (H2 de la
                # verificación del bloque 2 del modelo 3).
                result.nonfinite_residual = True
                _log.debug(result.failure_reason())
                break

            if not self.convergence.is_calibrated:
                force_scale, disp_scale = problem.calibration_scales(x, state)
                self.convergence.calibrate(force_scale, disp_scale)

            conv = None
            if iteration > 0 or check_initial:
                x_norm = problem.x_norm(x)
                if iteration == 0:
                    current_anchor = None      # predictor: sin tope
                else:
                    if anchor is None:
                        anchor = x_norm + delta_norm
                    current_anchor = anchor
                conv = self.convergence.evaluate(
                    residual_norm=R_norm,
                    ref_force=problem.reference_force(x, state),
                    delta_u_norm=delta_norm,
                    u_norm=x_norm,
                    roundoff_force=problem.roundoff_force(x, state),
                    roundoff_anchor=current_anchor,
                )
                result.residual_history.append(R_norm)
                result.delta_history.append(delta_norm)
                result.last_residual = R_norm
                result.last_delta = delta_norm
                result.last_conv = conv
                # Detalle por iteración en DEBUG (ADR 0025): en INFO cada
                # solver escribe una línea por paso.
                if self.verbose and _log.isEnabledFor(logging.DEBUG):
                    context = getattr(problem, "log_context", None)
                    ctx = context(x) if context is not None else ""
                    alpha_tag = f" | α={result.last_alpha:.3f}" if result.last_alpha < 1.0 else ""
                    _log.debug(
                        f"  Iteración {result.n_solves:2d}{ctx} | "
                        f"R/tol_F: {conv.ratio_force:.4e} | "
                        f"dU/tol_d: {conv.ratio_disp:.4e}{alpha_tag}"
                    )

            if conv is not None and conv.converged:
                if revise is not None and revise(x):
                    # Un elemento cambió una decisión discreta con el campo
                    # convergido: el intento se repite desde ``x0`` sin
                    # confirmar (el trial se recalcula desde el estado
                    # confirmado en el primer ensamblaje).
                    result.n_revisions += 1
                    result.revision_solves += result.n_solves
                    if result.n_revisions > MAX_STEP_REVISIONS:
                        result.revisions_exhausted = True
                        _log.debug(result.failure_reason())
                        break
                    _log.debug(f"  Revisión {result.n_revisions} del paso convergido: "
                               f"cambió el estado discreto; se repite el intento.")
                    self.reset_step()
                    self._max_linear_residual = 0.0
                    x = x0
                    try:
                        state = problem.assemble(x)
                    except InadmissibleIterateError as exc:
                        _log.debug(str(exc))
                        result.inadmissible_iterate = str(exc)
                        break
                    delta_norm = float(initial_delta_norm)
                    result.n_solves = 0
                    result.residual_history = []
                    result.delta_history = []
                    result.last_alpha = 1.0
                    result.last_residual = float("inf")
                    result.last_delta = 0.0
                    result.last_conv = None
                    anchor = None
                    iteration = 0
                    continue
                accepted = problem.on_converged(x, state)
                if accepted is not False and self.accepted_step_observer is not None:
                    self.accepted_step_observer(problem, x, state)
                result.converged = True
                if result.n_revisions:
                    _log.debug(f"  Paso repetido {result.n_revisions} vez/veces: el campo "
                               f"convergido cambió el estado discreto de algún elemento "
                               f"({result.revision_solves} resoluciones descartadas; ADR 0041).")
                break

            if iteration == self.max_iter:
                break  # presupuesto de resoluciones agotado

            try:
                dx = problem.correction(
                    x, state, R, lambda A, b: self.solve(A, b, iteration=iteration),
                )
            # Los fracasos del paso se registran en DEBUG: el solver que llama
            # decide si el paso se recupera (bisección, WARNING con el motivo
            # de ``failure_reason``) o termina el análisis (excepción tipada).
            # ERROR queda para lo que detiene el análisis (ADR 0025).
            except CorrectionAborted as exc:
                _log.debug(str(exc))
                result.aborted = True
                result.abort_reason = str(exc)
                break
            except IterativeNotConvergedError as exc:
                # El sistema tangente no se resolvió, pero no por
                # singularidad: se registra la causa real (ADR 0018 §5).
                _log.debug(str(exc))
                result.singular_tangent = True
                result.linear_solver_note = str(exc)
                break
            except IllPosedSystemError:
                # Veredicto de la red de seguridad sobre la tangente inicial
                # (ADR 0019): un error de planteamiento del modelo, no una
                # tangente singular que bisecar.
                raise
            except RuntimeError:
                _log.debug("Matriz singular detectada.")
                result.singular_tangent = True
                break
            result.n_solves += 1

            try:
                alpha, x, state, delta_norm = self.line_search_step(problem, x, dx, R_norm)
            except InadmissibleIterateError as exc:
                # La corrección lleva a un iterado no admisible (y, con line
                # search, también todos los retrocesos): el intento fracasa y
                # el solver biseca el paso (spec Quad4TL §13; ADR 0049 punto 11).
                _log.debug(str(exc))
                result.inadmissible_iterate = str(exc)
                break
            result.last_alpha = alpha
            iteration += 1

        self.reset_step()
        result.x = x
        result.state = state
        result.max_linear_residual = self._max_linear_residual
        return result

    def line_search_step(self, problem: NewtonProblem, x, dx, R_norm_current: float):
        """Avanza ``x`` con ``dx`` y ensambla en el punto aceptado.

        Devuelve ``(α, x_nuevo, estado, ‖incremento‖)``. Sin line search
        aplica ``α = 1`` y ensambla una vez. Con line search (descenso no
        monótono, variante GLL del ADR 0011) prueba ``α = 1, ρ, ρ², …``
        ensamblando en cada punto hasta que ``‖R‖`` no supere
        ``R_norm_current``; si agota los retrocesos devuelve el último
        punto probado y delega al control externo (bisección del paso).
        El estado devuelto es siempre el del ensamblaje en el punto
        aceptado: no hay reensamblaje redundante.

        Un punto no admisible (:class:`InadmissibleIterateError`: un
        elemento invertido, spec Quad4TL §13, o los demás casos del ADR 0049
        punto 11) cuenta como residuo infinito: se retrocede. Si ningún punto
        es admisible, se propaga la excepción del último.
        """
        if not self.line_search:
            x_new, delta_norm = problem.apply(x, dx, 1.0)
            return 1.0, x_new, problem.assemble(x_new), delta_norm

        alpha = 1.0
        last = None         # último punto admisible probado: (α, x, estado, ‖Δ‖)
        inverted = None     # excepción del último ensamblaje, si no fue admisible
        for _ in range(LINE_SEARCH_MAX_BACKTRACKS + 1):
            x_trial, delta_norm = problem.apply(x, dx, alpha)
            try:
                state = problem.assemble(x_trial)
            except InadmissibleIterateError as exc:
                inverted = exc
                alpha *= LINE_SEARCH_RHO
                continue
            inverted = None
            last = (alpha, x_trial, state, delta_norm)
            R_trial = problem.residual(x_trial, state)
            if problem.residual_norm(R_trial) <= R_norm_current:
                return last
            alpha *= LINE_SEARCH_RHO
        if last is None:
            raise inverted  # clase C: señal InadmissibleIterateError, sin marca a propósito (ADR 0049, punto 11); la captura el bucle de Newton, que abandona el paso
        if inverted is not None:
            # El último ensamblaje fue el de un punto no admisible, que dejó a
            # medias el estado de prueba de los elementos: se vuelve a
            # ensamblar en el último punto admisible.
            a, x_ok, _, d_ok = last
            return a, x_ok, problem.assemble(x_ok), d_ok
        return last


def revision_note(n_revisions: int) -> str:
    """Fragmento de la línea INFO de un paso con ``n_revisions`` revisiones
    del paso convergido (ADR 0041, ADR 0025); vacío si no hubo."""
    return f" | {n_revisions} revisión(es)" if n_revisions else ""


def releases_corrector(solve):
    """Decorador del ``solve()`` de todo solver con uno o más
    :class:`NewtonCorrector` como atributos (ADR 0040): suelta sus
    factorizaciones retenidas al empezar —la primera factorización del
    análisis hace su propio análisis simbólico, sin depender de un análisis
    anterior— y al terminar —con LU, Cholesky o el iterativo el factor ocupa
    memoria propia—. Una prueba exige el decorador en todo solver registrado
    que tenga corrector.

    Al terminar también cierra, sin confirmarlo, el intento de paso que haya
    quedado abierto (ADR 0034, ADR 0041): un trazado que acaba tras un intento
    fallido (``max_steps`` agotado después de una bisección, predictor
    singular en el último paso) no deja un intento abierto que el commit de
    posproceso de ``solidum.run`` tomaría por un paso sin confirmar.

    Antes que nada rechaza una presión seguidora entre los argumentos si el
    solver no la admite (``FOLLOWER_LOADS``, ADR 0047 punto 6 (a)), sin
    cambiar nada. Al empezar retira la base de linealización de un análisis
    de rigidez fija anterior (arranque común del ADR 0048 punto 3).

    En los solvers estáticos con rigidez actualizada instala al empezar el
    monitor de estabilidad (ADR 0045, :mod:`solidum.math.solvers.stability`)
    y lo cierra al terminar, también tras una excepción: el resumen va al
    registro y el historial a ``solver.stability``."""
    @functools.wraps(solve)
    def wrapper(self, *args, **kwargs):
        from solidum.math.solvers._shared import reject_follower_loads
        from solidum.math.solvers.stability import (
            finish_stability_monitor,
            install_stability_monitor,
        )
        # Guarda de la vía de entrada de la carga (ADR 0047, punto 6 (a)):
        # una presión seguidora en un solver que no la admite, antes de tocar
        # nada (ni la base de un análisis anterior ni el monitor; revisión del
        # plan del paso 2, P10). Un solver N+1 con corrector la hereda.
        reject_follower_loads(self, *args, *kwargs.values())
        _release_correctors(self)
        # Arranque común (ADR 0048 punto 3): un análisis con corrector confirma
        # el estado, así que retira antes de su primer ensamblaje la base de
        # linealización de un análisis de rigidez fija anterior. Aquí, para
        # todo solver con corrector, también de los módulos de usuario.
        assembler = getattr(self, "assembler", None)
        if assembler is not None and hasattr(assembler, "begin_analysis"):
            assembler.begin_analysis(None, by=type(self).__name__)
        # Monitor de estabilidad y de rango de pequeñas deformaciones (ADR
        # 0045): en todo solver estático con rigidez actualizada, también en
        # las variantes y en los módulos de usuario, sin una línea propia.
        install_stability_monitor(self)
        failed = False
        try:
            return solve(self, *args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            _release_correctors(self)
            assembler = getattr(self, "assembler", None)
            close = getattr(assembler, "close_step_attempt", None)
            if close is not None:
                close()
            # El intento abierto se cierra antes (ADR 0034, 0041). Un fallo
            # del resumen no oculta la excepción del análisis.
            try:
                finish_stability_monitor(self)
            except Exception:  # captura: limpieza; relanza si el análisis no falló y no oculta su excepción
                if not failed:
                    raise
                _log.exception("No se pudo cerrar el monitor de estabilidad.")
    wrapper.__releases_corrector__ = True
    return wrapper


def _release_correctors(solver) -> None:
    """Suelta todo :class:`NewtonCorrector` que el solver guarde como
    atributo (un esquema escalonado puede tener uno por campo)."""
    for value in vars(solver).values():
        if isinstance(value, NewtonCorrector):
            value.release()


#: Métodos obligatorios del protocolo :class:`NewtonProblem` (``revise`` y
#: ``log_context`` son opcionales).
_PROTOCOL = ("assemble", "load_terms", "residual", "residual_norm", "calibration_scales",
             "reference_force", "roundoff_force", "x_norm", "correction", "apply",
             "on_converged")


#: Atributos obligatorios del protocolo (pueden valer ``None``).
_PROTOCOL_ATTRIBUTES = ("g_start",)


def _check_protocol(problem) -> None:
    """Validación temprana (Reglas §1): un problema de Newton incompleto se
    rechaza antes del primer ensamblaje, con los métodos que le faltan."""
    missing = [name for name in _PROTOCOL if not callable(getattr(problem, name, None))]
    missing += [name for name in _PROTOCOL_ATTRIBUTES if not hasattr(problem, name)]
    if missing:
        raise TypeError(  # clase C: error de programación de un solver: su problema de Newton no cumple el protocolo
            f"{type(problem).__name__} no cumple el protocolo NewtonProblem del "
            f"corrector compartido (ADR 0015): le faltan {missing}. roundoff_force(x, "
            f"state) es la escala del error de redondeo del residuo (ADR 0007, "
            f"enmienda del 2026-11-27): solidum.math.convergence.roundoff_scale con "
            f"los operadores de su residuo.")


def default_calibration_scales(F_ext: np.ndarray, F_int: np.ndarray, K,
                               assembler) -> tuple[float, float]:
    """Escalas de calibración comunes a todos los solvers (ADR 0007):
    ``force = max(‖F_ext‖, ‖F_int‖)`` y ``disp = force / max|diag K|``.

    Sin fuerzas (control en desplazamiento desde el reposo) la escala de
    fuerza es nula y la de desplazamiento, ``‖g‖``: el piso del
    criterio de fuerza lo da el término de redondeo, calculado con el
    modelo, y no una unidad de fuerza, que hacía depender la convergencia de
    las unidades (enmienda del 2026-11-27: un bloque que bajaba sin fuerza por
    una holgura se detenía en N y convergía en kN). La escala de desplazamiento es
    entonces la norma de los valores impuestos del modelo
    (:meth:`Assembler.imposed_values`)."""
    from solidum.math.convergence import stiffness_diag_scale
    force_scale = max(float(np.linalg.norm(F_ext)), float(np.linalg.norm(F_int)))
    if force_scale > 0.0:
        return force_scale, force_scale / stiffness_diag_scale(K)
    return 0.0, float(np.linalg.norm(assembler.imposed_values()))
