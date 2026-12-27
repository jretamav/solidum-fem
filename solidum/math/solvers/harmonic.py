# solidum_fem/solidum/math/solvers/harmonic.py
"""``HarmonicSolver`` — respuesta forzada armónica en el dominio de la
frecuencia (ADR 0009 fase 6).

Resuelve el sistema lineal complejo

.. math:: (-\\omega^2 \\mathbf{M} + i\\omega\\mathbf{C} + \\mathbf{K})\\,\\hat{\\mathbf{u}}(\\omega) = \\hat{\\mathbf{F}}

para un barrido de frecuencias ``ω``. La carga armónica ``F(t) = Re{F̂·e^{iωt}}``
y la respuesta estacionaria ``u(t) = Re{û(ω)·e^{iωt}}`` quedan codificadas
en la amplitud compleja ``û``: módulo = amplitud real, argumento = desfase.

Hipótesis:

- Sistema lineal: ``K`` y ``M`` constantes, ``C = α·M + β·K`` Rayleigh
  (mismo contrato que :class:`NewmarkSolver`).
- Régimen estacionario — el transitorio inicial no se modela (no
  asumiciones sobre condiciones iniciales; la solución dependería sólo
  de la excitación).
- Aritmética compleja completa: ``û``, ``F̂``, y la matriz efectiva
  ``Z(ω) = -ω²M + iωC + K`` son complejas. Cada ω requiere una
  factorización LU compleja distinta (la matriz cambia con ω; no hay
  caché de factorización reutilizable).

Apropiado para:

- Funciones de transferencia (FRFs) entrada→salida.
- Análisis sísmico en el dominio de la frecuencia.
- Diagnóstico de resonancias antes de un análisis transitorio caro.

Referencias:

- Bathe, K.-J. (2014). *Finite Element Procedures*, §9.5 (análisis en el
  dominio de la frecuencia).
- Clough, R. W., Penzien, J. (1993). *Dynamics of Structures*, §4.6.
- Chopra, A. K. (2017). *Dynamics of Structures*, cap. 4 (respuesta
  forzada armónica de sistemas SDOF y MDOF).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from solidum.core.dof_names import MECHANICAL_FIELD
from solidum.bc.constraints import reduce_matrix
from solidum.core.element import check_lumping
from solidum.math.damping import resolve_rayleigh_config
from solidum.math.linalg import LUSolver
from solidum.math.linalg.base import SingularSystemError
from solidum.math.linalg.eigen import massless_dofs
from solidum.math.solvers._shared import (LinearizedStateMixin, _dof_labels, _log,
                                           reject_follower_loads_at_construction)
from solidum.math.solvers.diagnostics import MasslessDofsError
from solidum.registry import SolverRegistry
from solidum.results import HarmonicResult, reaction_dofs, reaction_labels, reactions_from_residual
from solidum.core.errors import InvalidParameterError


@SolverRegistry.register
class HarmonicSolver(LinearizedStateMixin):
    """Análisis de respuesta forzada armónica (ADR 0009 fase 6).

    Parameters
    ----------
    assembler : Assembler
        Vinculación al modelo.
    omega : array-like or None, optional
        Vector explícito de frecuencias angulares (rad/s) a evaluar. Si
        se proporciona, ``omega_min``, ``omega_max``, ``n_omega`` y
        ``scale`` se ignoran. Forma ``(n_omega,)``.
    omega_min, omega_max : float, optional
        Límites del barrido en rad/s (incluyentes). Requeridos si
        ``omega`` no se pasa.
    n_omega : int, default 100
        Número de puntos del barrido.
    scale : {"linear", "log"}, default "linear"
        Espaciado del barrido. ``"log"`` usa ``np.geomspace`` —
        requerido por la convención de FRF en escala dB sobre rangos
        amplios. ``"linear"`` con ``np.linspace``.
    F_amplitude : np.ndarray or None
        Amplitud compleja de la carga, shape ``(ndof,)``. Constante a lo
        largo del barrido. Si ``None``, ceros (caso degenerado: ``û = 0``
        en todas las frecuencias).
    rayleigh : dict or None, default None
        Amortiguamiento Rayleigh ``C = α·M + β·K``. Mismo contrato que
        :class:`NewmarkSolver`. Sin amortiguamiento, los picos de
        resonancia son singulares teóricamente; numéricamente la
        factorización LU se vuelve ill-conditioned cerca de ω_n. La
        resonancia exacta sólo existe sin amortiguamiento alguno (α = β =
        0): una ω en la que ``Z(ω)`` es exactamente singular queda ``NaN``
        en el resultado, marcada en ``singular_mask``, con un aviso; el
        resto del barrido sigue. Un mecanismo sin masa (singular en toda ω)
        detiene el análisis antes del barrido.
    lumping : str, default "consistent"
        Discretización de masa. ``"consistent"`` (default) o ``"lumped"``
        (ADR 0009 fase 2).
    linear_algebra : str, default "auto"
        Backend; aceptado por compatibilidad de firma (:class:`LUSolver`,
        SuperLU, es la única ruta disponible para matrices complejas en
        esta versión inicial).
    """
    # Campos que resuelve (ADR 0049, D13); cada solver registrado lo
    # declara en su propio cuerpo.
    FIELDS = frozenset({MECHANICAL_FIELD})

    PIPELINE_KIND = "harmonic"
    #: Rigidez fija (ADR 0043, «Consecuencias»): ``True`` si el análisis usa una
    #: rigidez que no se actualiza con el estado; entonces rechaza las leyes de
    #: interfaz unilaterales (el contacto). Lo exige el barrido de solvers.
    FIXED_STIFFNESS = True
    #: Presión seguidora (ADR 0047, punto 6), declarada en el cuerpo de la
    #: clase (no se hereda): todavía no la admite; la guarda de cada vía de
    #: entrada de la carga lo dice en voz alta.
    FOLLOWER_LOADS = False

    def __init__(
        self,
        assembler,
        *,
        omega: np.ndarray | None = None,
        omega_min: float | None = None,
        omega_max: float | None = None,
        n_omega: int = 100,
        scale: str = "linear",
        F_amplitude: np.ndarray | None = None,
        rayleigh: dict | None = None,
        lumping: str = "consistent",
        linear_algebra: str = "auto",  # noqa: ARG002 — compat
    ):
        if omega is not None:
            omega_arr = np.asarray(omega, dtype=float).reshape(-1)
            if omega_arr.size == 0:
                raise InvalidParameterError("omega vacío.")
            if np.any(omega_arr <= 0.0):
                raise InvalidParameterError(
                    "todas las frecuencias deben ser "
                    "positivas (ω = 0 ⇒ análisis estático)."
                )
        else:
            if omega_min is None or omega_max is None:
                raise InvalidParameterError(
                    "pasar `omega` o "
                    "(`omega_min`, `omega_max`, `n_omega`)."
                )
            if omega_min <= 0.0 or omega_max <= omega_min:
                raise InvalidParameterError(
                    f"rango inválido "
                    f"omega_min={omega_min}, omega_max={omega_max}. "
                    f"Se requiere 0 < omega_min < omega_max."
                )
            if n_omega < 1:
                raise InvalidParameterError(f"n_omega={n_omega} < 1.")
            if scale == "linear":
                omega_arr = np.linspace(omega_min, omega_max, n_omega)
            elif scale == "log":
                omega_arr = np.geomspace(omega_min, omega_max, n_omega)
            else:
                raise InvalidParameterError(
                    f"scale='{scale}' no soportado. "
                    f"Admitidos: 'linear', 'log'."
                )

        self.assembler = assembler
        self.omega = omega_arr
        # Guarda de la amplitud (ADR 0047, punto 6 (c)): la presión seguidora
        # en el armónico es el paso 4. La amplitud es un dato del constructor:
        # E3 con la marca de entrada (R3 del ADR 0049).
        reject_follower_loads_at_construction(self, F_amplitude)
        self.F_amplitude = F_amplitude
        # Conversiones al construir (ADR 0049, paso 4).
        # (α, β) convertidos una vez, al construir (revisión del diff del paso
        # 4a del ADR 0049, L11): los usan solve y la lectura del YAML.
        self.rayleigh_coefficients = resolve_rayleigh_config(rayleigh)
        check_lumping(lumping)
        self.lumping = str(lumping)

    def solve(self) -> HarmonicResult:
        _log.info("--- INICIANDO SOLVER HARMONIC ---")

        # K: la rigidez en u = 0, o la tangente del estado de la etapa que
        # continúa (ADR 0031); el análisis es lineal alrededor de ese estado.
        K = self._state_stiffness()
        M = self.assembler.assemble_mass_matrix(lumping=self.lumping)

        alpha_r, beta_r = self.rayleigh_coefficients
        C = alpha_r * M + beta_r * K

        # Reducción por Dirichlet. û en DOFs prescritos es cero (el apoyo
        # no oscila bajo la excitación armónica del problema homogéneo
        # asociado).
        cs = self.assembler.constraint_set
        T, _g = cs.build(self.assembler.ndof)

        K_red = reduce_matrix(K, T)
        M_red = reduce_matrix(M, T)
        C_red = reduce_matrix(C, T) if (alpha_r != 0.0 or beta_r != 0.0) \
                else sp.csr_matrix(K_red.shape, dtype=K_red.dtype)

        ndof = self.assembler.ndof
        if self.F_amplitude is None:
            F_amplitude = np.zeros(ndof, dtype=complex)
        else:
            F_amplitude = np.asarray(self.F_amplitude).reshape(ndof).astype(complex)
        F_red = T.T @ F_amplitude

        # Convertir a complejo desde el inicio — Z(ω) es siempre complejo
        # por el término iωC. Si C = 0 y ω real, la solución es real
        # numéricamente; mantenemos el tipo complejo por uniformidad.
        K_red_c = K_red.astype(complex)
        M_red_c = M_red.astype(complex)
        C_red_c = C_red.astype(complex)

        n_omega = self.omega.size
        u_complex = np.zeros((ndof, n_omega), dtype=complex)

        # Cuándo es singular Z(ω) (verificación teórica del 2026-12-25): con C de
        # Rayleigh (α, β ≥ 0) y M semidefinida, también con K la tangente
        # indefinida de una etapa, sólo en dos casos: (b) un mecanismo sin masa,
        # Kφ = Mφ = 0, singular en toda ω, que se rechaza antes del barrido; y
        # (a) sin amortiguamiento alguno (α = β = 0), una ω que coincide con
        # una frecuencia natural. En (a) la respuesta estacionaria no está
        # definida (infinita si φᵀF̂ ≠ 0; con φᵀF̂ = 0, infinitas soluciones):
        # esa ω queda NaN, marcada, y el barrido sigue (decisión del usuario del
        # 2026-12-25, ADR 0049, punto 12).
        _reject_mechanism(K_red, M_red, cs.free_dofs(ndof), self.assembler.domain)
        undamped = alpha_r == 0.0 and beta_r == 0.0
        lu = LUSolver()
        singular = np.zeros(n_omega, dtype=bool)
        undefined = np.full(F_red.shape[0], complex(np.nan, np.nan))
        # Barrido. Cada ω requiere factorizar Z(ω) = -ω²M + iωC + K.
        # No hay cache: la matriz cambia con ω.
        for k, w in enumerate(self.omega):
            Z = (-w * w) * M_red_c + (1j * w) * C_red_c + K_red_c
            try:
                u_red_k = lu.factorize(Z).solve(F_red)
            except SingularSystemError:
                if not np.isfinite(Z.data).all():
                    # Datos fuera de rango: la eliminación propaga NaN y SuperLU
                    # declara la matriz singular. No es una resonancia: la
                    # columna queda NaN sin marcar y la comprobación del
                    # resultado finito detiene el análisis con su causa (V1).
                    u_red_k = undefined
                elif undamped:
                    singular[k] = True
                    u_red_k = undefined
                else:
                    # Con amortiguamiento, una Z(ω) finita y singular sólo puede
                    # ser un mecanismo, que ya se rechazó: no es una resonancia.
                    raise
            u_complex[:, k] = T @ u_red_k
        if singular.any():
            _warn_singular(self.omega[singular])

        _log.info(
            f"  -> {n_omega} frecuencias evaluadas en "
            f"[{self.omega[0]:.4e}, {self.omega[-1]:.4e}] rad/s. "
            f"Rayleigh: α={alpha_r:.4e}, β={beta_r:.4e}."
        )

        # Reacciones de los apoyos (decisión del usuario del 2026-11-09): la
        # ecuación de movimiento en esas filas, R̂ = (K − ω²M + iωC)·û − F̂,
        # y su parte de amortiguamiento iωC·û.
        dofs = reaction_dofs(self.assembler)
        R = np.zeros((dofs.size, n_omega), dtype=complex)
        R_damp = np.zeros((dofs.size, n_omega), dtype=complex)
        for k, w in enumerate(self.omega):
            u_k = u_complex[:, k]
            damping = (1j * w) * (C @ u_k)
            residual = K @ u_k - (w * w) * (M @ u_k) + damping - F_amplitude
            R[:, k] = reactions_from_residual(self.assembler, residual)[dofs]
            R_damp[:, k] = reactions_from_residual(self.assembler, damping)[dofs]

        return HarmonicResult(
            omega=self.omega.copy(),
            u_complex=u_complex,
            F_complex=F_amplitude.copy(),
            alpha_rayleigh=alpha_r,
            beta_rayleigh=beta_r,
            reaction_labels=reaction_labels(self.assembler.domain, dofs),
            R_complex=R,
            R_damping_complex=R_damp,
            singular_mask=singular,
        )


#: Frecuencias singulares que el aviso nombra una por una.
_MAX_LISTED_OMEGA = 8


def _reject_mechanism(K_red, M_red, free_dofs: np.ndarray, domain) -> None:
    """Rechaza el mecanismo sin masa (``Kφ = Mφ = 0``), que hace ``Z(ω)``
    singular en toda ω: es un error del modelo, el mismo que rechazan el modal
    y el transitorio (ADR 0024), no una resonancia.

    Una factorización antes del barrido: con ``M`` semidefinida y ``K``
    simétrica (también una tangente indefinida), el haz ``(K, M)`` es singular
    si y sólo si ``ker K ∩ ker M ≠ {0}``; si no lo es, ``K − σM`` con ``σ < 0``
    sólo es singular si ``σ`` es un valor propio del haz, un caso de medida
    nula (verificación teórica del 2026-12-25; el bloque ``K₀₀`` de los grados
    de libertad sin masa da falsos positivos con una tangente indefinida). Con
    datos fuera de rango la matriz no es finita y no se comprueba: lo detiene
    la comprobación del resultado finito."""
    trace_K = float(np.abs(K_red.diagonal()).sum())
    trace_M = float(np.abs(M_red.diagonal()).sum())
    sigma = -(trace_K / trace_M) if trace_K > 0.0 and trace_M > 0.0 else -1.0
    shifted = sp.csr_matrix(K_red - sigma * M_red)
    if not (np.isfinite(sigma) and np.isfinite(shifted.data).all()):
        return
    try:
        LUSolver().factorize(shifted)
    except SingularSystemError:
        zero = massless_dofs(M_red)
        raise MasslessDofsError(
            cause="massless_mechanism", massless=zero,
            massless_dofs=_dof_labels(domain, np.asarray(free_dofs)[zero]),
            n_mass=int(M_red.shape[0] - zero.size), solver="HarmonicSolver") from None


def _warn_singular(omegas: np.ndarray) -> None:
    """Aviso de las ω del barrido en que ``Z(ω)`` es singular (texto del
    usuario, 2026-12-25): no recomienda cambiar el modelo, dice lo que
    pasa."""
    listed = ", ".join(f"{w:g}" for w in omegas[:_MAX_LISTED_OMEGA]) + " rad/s"
    if omegas.size > _MAX_LISTED_OMEGA:
        listed += f" y {omegas.size - _MAX_LISTED_OMEGA} más"
    if omegas.size == 1:
        _log.warning(
            f"HarmonicSolver: ω = {listed} coincide con una frecuencia natural de "
            f"un modo sin amortiguamiento (la matriz K − ω²M + iωC es singular). La "
            f"respuesta estacionaria en esa frecuencia no está definida (es infinita si "
            f"la carga excita ese modo): queda sin valor (NaN) en el resultado; el resto "
            f"del barrido es válido.")
    else:
        _log.warning(
            f"HarmonicSolver: ω = {listed} coinciden con frecuencias naturales de "
            f"modos sin amortiguamiento (la matriz K − ω²M + iωC es singular). La "
            f"respuesta estacionaria en esas frecuencias no está definida (es infinita si "
            f"la carga excita esos modos): quedan sin valor (NaN) en el resultado; el "
            f"resto del barrido es válido.")
