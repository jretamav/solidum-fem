# solidum_fem/solidum/math/solvers/response_spectrum.py
"""``ResponseSpectrumSolver`` — análisis de respuesta espectral por
combinación modal (ADR 0009 fase 7).

Orquesta:

1. Análisis modal interno vía :class:`ModalSolver` para obtener los
   primeros ``n_modes`` modos y frecuencias del sistema.
2. Cálculo de los factores de participación modal ``Γ_n = φ_nᵀ·M·r``
   donde ``r`` es el vector de excitación rígida (dirección sísmica).
3. Evaluación del espectro de respuesta ``S_d(ω_n)`` para cada modo.
4. Combinación modal: SRSS (default) o CQC (requiere amortiguamiento).
5. Devuelve :class:`ResponseSpectrumResult` con la respuesta máxima
   envolvente, la contribución modal individual, factores de
   participación y masas efectivas.

Limitación inherente del método: la respuesta es **envolvente máxima**,
no historia temporal. Si necesitas la historia completa, usa
transitorio (Newmark, HHT) con un acelerograma — el espectro de
respuesta es un descriptor estadístico de aceleraciones del suelo
agregadas sobre múltiples sismos.

Convención del espectro: ``spectrum_fn(omega)`` devuelve el
**desplazamiento espectral** ``S_d(ω)`` en las unidades del modelo. El
usuario convierte de ``S_a`` (aceleración espectral, lo más común en
normativas) a ``S_d`` vía ``S_d = S_a / ω²`` si su input es ``S_a``;
:func:`spectrum_from_sa` ofrece este wrapper.

Referencias:

- Chopra, A. K. (2017). *Dynamics of Structures*, cap. 13 (análisis
  espectral de sistemas MDOF).
- Wilson, E. L. (2002). *Three-Dimensional Static and Dynamic Analysis
  of Structures*, cap. 15 (CQC).
- Der Kiureghian, A. (1980). "Structural Response to Stationary
  Excitation". *J. Eng. Mech. Div. ASCE*, 106(EM6), 1195-1213.
"""
from __future__ import annotations

from typing import Annotated, Callable

import numpy as np

from solidum.core.dof_names import MECHANICAL_FIELD
from solidum.core.element import check_lumping
from solidum.bc.constraints import reduce_matrix
from solidum.math.modal_response import (
    combine_modal,
    participating_mass,
    response_spectrum_cqc,
    response_spectrum_srss,
)
from solidum.math.rigid_body import dof_unit_vector
from solidum.math.solvers._shared import LinearizedStateMixin, _log
from solidum.math.solvers.diagnostics import UnstableStateError
from solidum.math.solvers.modal import ModalSolver
from solidum.math.solvers.model_checks import ensure_no_unilateral_interfaces
from solidum.registry import SolverRegistry
from solidum.results import (
    ResponseSpectrumResult,
    reaction_dofs,
    reaction_labels,
    reactions_from_residual,
)
from solidum.core.errors import InvalidParameterError
from solidum.core.parameters import NonNegative, Positive, check_keywords, float_array


def spectrum_from_sa(spectrum_sa_fn: Callable[[float], float]) -> Callable[[float], float]:
    """Convierte un espectro de aceleración ``S_a(ω)`` a desplazamiento
    ``S_d(ω) = S_a(ω) / ω²``.

    Aceleración espectral es lo más común en espectros normativos (NCh,
    ASCE 7, Eurocódigo 8, NTC); el solver internamente trabaja con
    desplazamiento espectral porque es lo que aparece en la fórmula
    ``u_n^max = Γ_n·φ_n·S_d(ω_n)``.

    Parameters
    ----------
    spectrum_sa_fn : callable
        ``spectrum_sa_fn(omega) -> S_a`` (aceleración espectral).

    Returns
    -------
    callable
        ``S_d(ω) = S_a(ω) / ω²`` listo para pasar a
        :class:`ResponseSpectrumSolver`.
    """
    def Sd(omega: float) -> float:
        if omega <= 0.0:
            return 0.0
        return float(spectrum_sa_fn(omega)) / (omega * omega)
    return Sd


def spectrum_tabulated(
    periods: np.ndarray,
    values: np.ndarray,
    *,
    kind: str = "Sd",
) -> Callable[[float], float]:
    """Construye un espectro como callable a partir de una tabla
    ``(periodo, valor)``.

    Interpolación lineal en el periodo. Fuera del rango tabulado,
    devuelve los extremos (clamp) — política conservadora; el usuario
    extiende la tabla si necesita extrapolación física.

    Parameters
    ----------
    periods : array-like
        Periodos en segundos, ordenados ascendentemente.
    values : array-like
        Valores del espectro en cada periodo.
    kind : {"Sd", "Sa"}, default "Sd"
        Si ``"Sa"``, se convierte internamente a ``S_d`` vía
        :func:`spectrum_from_sa`.

    Returns
    -------
    callable
        ``S_d(ω) -> float``.
    """
    periods = float_array(periods, "periods").ravel()
    values = float_array(values, "values").ravel()
    if periods.size != values.size:
        raise InvalidParameterError(
            f"periods y values tienen tamaños distintos ({periods.size} y {values.size})."
        )
    if np.any(np.diff(periods) <= 0.0):
        raise InvalidParameterError("periods deben ser estrictamente crecientes.")
    if kind not in ("Sd", "Sa"):
        raise InvalidParameterError(
            f"kind='{kind}' no admitido. Valores válidos: 'Sd', 'Sa'."
        )

    def interp_T(T: float) -> float:
        if T <= periods[0]:
            return float(values[0])
        if T >= periods[-1]:
            return float(values[-1])
        return float(np.interp(T, periods, values))

    if kind == "Sd":
        def Sd(omega: float) -> float:
            if omega <= 0.0:
                return 0.0
            T = 2.0 * np.pi / omega
            return interp_T(T)
        return Sd

    # kind == "Sa": convertir a Sd dentro del propio callable.
    def Sd_from_Sa(omega: float) -> float:
        if omega <= 0.0:
            return 0.0
        T = 2.0 * np.pi / omega
        Sa = interp_T(T)
        return Sa / (omega * omega)

    return Sd_from_Sa



def _direction_block(dof_name: str) -> str:
    """Forma ``{dof_name: ux}`` de ``direction``."""
    return dof_name


def _tabulated_block(type: str, periods: list, values: list,  # noqa: A002 — clave del dato
                     kind: str = "Sd") -> Callable[[float], float]:
    """Forma ``{type: tabulated, periods, values, kind}`` del espectro."""
    return spectrum_tabulated(periods=periods, values=values, kind=kind)


def _constant_block(type: str, Sa: float) -> Callable[[float], float]:  # noqa: A002
    """Forma ``{type: constant_acceleration, Sa}`` del espectro."""
    Sa = float(Sa)
    return spectrum_from_sa(lambda _w: Sa)


_SPECTRUM_TYPES = {"tabulated": _tabulated_block, "constant_acceleration": _constant_block}


def _converted_direction(raw):
    """``direction`` del dato: el nombre de un grado de libertad (un mapa
    ``{dof_name: ...}``) o un vector de números finitos."""
    if isinstance(raw, dict):
        try:
            return _direction_block(**check_keywords(_direction_block, raw))
        except InvalidParameterError as exc:
            raise exc.locate("direction", raw) from None
    return float_array(raw, "direction").ravel()


def _converted_spectrum(raw) -> Callable[[float], float]:
    """El espectro del dato: una función ``S_d(ω)`` (guion) o un mapa con
    ``type``; sus claves, tipos y valores se comprueban aquí."""
    if callable(raw):
        return raw
    if not isinstance(raw, dict):
        raise InvalidParameterError(
            f"spectrum debe ser un mapa con 'type' o una función "
            f"(se recibió {type(raw).__name__}).")
    stype = raw.get("type")
    block = _SPECTRUM_TYPES.get(stype) if isinstance(stype, str) else None
    if block is None:
        raise InvalidParameterError(
            f"spectrum: type={stype!r} no admitido. Valores: "
            f"{', '.join(repr(k) for k in _SPECTRUM_TYPES)}.")
    try:
        return block(**check_keywords(block, raw))
    except InvalidParameterError as exc:
        raise exc.locate("spectrum", raw) from None


def direction_problem(domain, raw, ndof: int) -> str | None:
    """Texto del problema de la dirección de excitación ``raw`` (el nombre de
    un grado de libertad o el vector ya convertido al construir) frente al
    modelo, o ``None``: lo comparten ``_resolve_direction`` al calcular y la
    lectura del YAML (ADR 0049, paso 4b; revisión del diff del paso 4a, L6)."""
    if isinstance(raw, str):
        try:
            dof_unit_vector(domain, raw, ndof)
        except InvalidParameterError as exc:
            return f"direction: {exc}"
        return None
    if np.asarray(raw).size != ndof:
        return (f"direction tiene {np.asarray(raw).size} componentes y el modelo tiene "
                f"{ndof} grados de libertad.")
    return None


@SolverRegistry.register
class ResponseSpectrumSolver(LinearizedStateMixin):
    """Análisis de respuesta espectral por combinación modal (ADR 0009
    fase 7).

    Parameters
    ----------
    assembler : Assembler
        Vinculación al modelo.
    n_modes : int
        Número de modos a calcular y combinar. Recomendado lo suficiente
        para alcanzar masa efectiva acumulada ≥ 90% en la dirección de
        excitación (verificable a posteriori con
        :meth:`ResponseSpectrumResult.cumulative_effective_mass_ratio`).
    direction : array-like, shape (n_dof,) or dict
        Vector de excitación rígida ``r``. Puede pasarse como:

        - ``np.ndarray`` de shape ``(n_dof,)`` — vector directo.
        - ``dict`` con clave ``"dof_name"`` (e.g. ``"ux"``) — el solver
          construye el vector unitario en ese DOF en todos los nodos.
    spectrum : callable or dict
        Espectro de respuesta. Acepta:

        - ``callable`` ``spectrum_fn(omega) -> S_d`` directamente.
        - ``dict`` con forma ``{"type": "tabulated", "periods": [...],
          "values": [...], "kind": "Sd"|"Sa"}`` para construcción desde
          YAML (delega a :func:`spectrum_tabulated`).
        - ``dict`` con forma ``{"type": "constant_acceleration",
          "Sa": ...}`` para excitación aceleración constante.
    combination : {"SRSS", "CQC"}, default "SRSS"
        Método de combinación modal.
    damping : float, default 0.05
        Amortiguamiento modal ξ (mismo para todos los modos), en [0, 1)
        (decisión D9 del usuario, ADR 0049). Sólo usado por CQC para los
        coeficientes de correlación; SRSS lo ignora.
    sigma : float, default 0.0
        Shift para shift-invert en el cálculo modal interno. Mismo
        contrato que :class:`ModalSolver`.
    lumping : str, default "consistent"
        Pasado al ModalSolver interno.
    """
    # Campos que resuelve (ADR 0049, D13); cada solver registrado lo
    # declara en su propio cuerpo.
    FIELDS = frozenset({MECHANICAL_FIELD})

    PIPELINE_KIND = "spectrum"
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
        n_modes: Annotated[int, Positive],
        direction: np.ndarray | list | dict,
        spectrum: Callable[[float], float] | dict,
        combination: str = "SRSS",
        damping: Annotated[float, NonNegative] = 0.05,
        sigma: float = 0.0,
        lumping: str = "consistent",
    ):
        # Tipo, finitud y signo de n_modes y damping: el gancho de la firma
        # (ADR 0049, punto 4).
        if combination not in ("SRSS", "CQC"):
            raise InvalidParameterError(
                f"combination='{combination}' "
                f"no admitido. Valores: 'SRSS', 'CQC'."
            )
        # ξ < 1 (decisión D9 del usuario, 2026-12-23): la correlación CQC
        # supone modos que oscilan; un ξ de 1 o más es casi siempre un error
        # de captura (5 por 0.05).
        if not damping < 1.0:
            raise InvalidParameterError(
                f"damping = {damping:g} debe ser menor que 1 (amortiguamiento modal ξ: la "
                f"combinación CQC supone modos que oscilan, ξ < 1).")

        self.assembler = assembler
        self.n_modes = int(n_modes)
        self.direction_raw = direction
        self.spectrum_raw = spectrum
        # Conversiones al construir (ADR 0049, paso 4): la forma de la
        # dirección y el espectro; lo que depende del modelo (el nombre del
        # grado de libertad, el tamaño del vector), al resolver.
        self._direction = _converted_direction(direction)
        self._spectrum = _converted_spectrum(spectrum)
        self.combination = combination
        self.damping = float(damping)
        self.sigma = float(sigma)
        check_lumping(lumping)       # al construir (ADR 0049, paso 4)
        self.lumping = str(lumping)

    @property
    def direction(self):
        """La dirección de excitación ya convertida al construir: el nombre
        de un grado de libertad o el vector (lo lee la fase vi del YAML)."""
        return self._direction

    def model_problems(self, context) -> list[str]:
        """La dirección de excitación frente al modelo y ``n_modes`` frente a
        los grados de libertad libres (:class:`~solidum.core.solver.Solver`;
        ADR 0049, paso 5b), con los textos del cálculo."""
        from solidum.math.linalg.eigen import n_modes_problem
        problems = list(super().model_problems(context))
        name = type(self).__name__
        problem = direction_problem(context.domain, self.direction, context.ndof)
        if problem is not None:
            problems.append(f"{name}: {problem}")
        problem = n_modes_problem(self.n_modes, context.free_dof_count)
        if problem is not None:
            problems.append(f"{name}: {problem}")
        return problems

    def _resolve_direction(self) -> np.ndarray:
        """El vector de excitación rígida: el del dato (ya convertido al
        construir) o el unitario del grado de libertad ``dof_name``, con lo
        que depende del modelo."""
        ndof = self.assembler.ndof
        raw = self._direction
        problem = direction_problem(self.assembler.domain, raw, ndof)
        if problem is not None:
            raise InvalidParameterError(f"ResponseSpectrumSolver: {problem}")
        if isinstance(raw, str):
            return dof_unit_vector(self.assembler.domain, raw, ndof)
        return raw

    def _resolve_spectrum(self) -> Callable[[float], float]:
        """El espectro ``S_d(ω)``, ya convertido al construir."""
        return self._spectrum


    def solve(self) -> ResponseSpectrumResult:
        _log.info("--- INICIANDO SOLVER RESPONSE SPECTRUM ---")
        # El contacto requiere un análisis no lineal (ADR 0043); antes del
        # modal interno, para que el mensaje nombre este análisis.
        ensure_no_unilateral_interfaces(self.assembler.domain, type(self).__name__)

        # Análisis modal interno.
        modal = ModalSolver(
            self.assembler,
            n_modes=self.n_modes,
            sigma=self.sigma,
            lumping=self.lumping,
        )
        # La base de linealización la resuelve este análisis (ADR 0048, regla
        # de la base única; sobre el estado de una etapa, ADR 0031) y el modal
        # interno la usa.
        self._state_stiffness()
        modal._given_base = self.linearization
        modal_result = modal.solve()
        if modal_result.unstable_modes.size:
            raise UnstableStateError(
                "ResponseSpectrumSolver: el estado sobre el que se calcula tiene modos "
                f"inestables (autovalores negativos en los modos "
                f"{[int(i) + 1 for i in modal_result.unstable_modes]}): no hay respuesta "
                "espectral. Revise la carga de la etapa (¿por encima de la de pandeo?).")

        # Necesitamos M para los factores de participación y la
        # combinación. La masa ya está cacheada en el assembler tras
        # ModalSolver.solve().
        M = self.assembler.assemble_mass_matrix(lumping=self.lumping)

        direction = self._resolve_direction()
        spectrum_fn = self._resolve_spectrum()

        if self.combination == "SRSS":
            u_combined, u_per_mode, gamma = response_spectrum_srss(
                modal_result.modes,
                modal_result.frequencies_rad,
                M,
                direction,
                spectrum_fn,
            )
        else:  # CQC
            u_combined, u_per_mode, gamma = response_spectrum_cqc(
                modal_result.modes,
                modal_result.frequencies_rad,
                M,
                direction,
                spectrum_fn,
                damping=self.damping,
            )

        effective_masses = gamma * gamma
        Mr = M @ direction
        total_mass = float(direction @ Mr)
        # Referencia de la razón acumulada: la masa que puede participar,
        # bᵀ·M_LL⁻¹·b (decisión del usuario del 2026-11-09, ADR 0009 §8).
        T = self.assembler.constraint_set.build(self.assembler.ndof)[0]
        part_mass = participating_mass(reduce_matrix(M, T), T.T @ Mr)

        # Reacciones de los apoyos: las de cada modo, (K − ωₙ²·M)·uₙ en esas
        # filas (la ecuación del modo; sin amortiguamiento, que está en el
        # espectro), combinadas como cualquier otra respuesta.
        K = modal.K_used
        dofs = reaction_dofs(self.assembler)
        R_per_mode = np.zeros((dofs.size, u_per_mode.shape[1]))
        for n, w in enumerate(modal_result.frequencies_rad):
            u_n = u_per_mode[:, n]
            residual = K @ u_n - (w * w) * (M @ u_n)
            R_per_mode[:, n] = reactions_from_residual(self.assembler, residual)[dofs]
        R_combined = combine_modal(R_per_mode, modal_result.frequencies_rad,
                                   self.combination, self.damping)

        _log.info(
            f"  -> {self.n_modes} modos combinados con {self.combination}. "
            f"ξ={self.damping:.3f}. "
            f"Masa efectiva acumulada: "
            f"{100.0 * float(np.sum(effective_masses)) / part_mass:.1f} % de la que puede "
            f"participar ({part_mass:.4e}; total del modelo {total_mass:.4e})."
            if part_mass > 0.0 else
            f"  -> {self.n_modes} modos combinados con {self.combination}: sin masa en la "
            f"dirección de excitación."
        )

        return ResponseSpectrumResult(
            u_combined=u_combined,
            u_per_mode=u_per_mode,
            frequencies_rad=modal_result.frequencies_rad.copy(),
            participation_factors=gamma,
            effective_masses=effective_masses,
            combination=self.combination,
            damping=self.damping if self.combination == "CQC" else 0.0,
            direction=direction.copy(),
            total_mass=total_mass,
            participating_mass=part_mass,
            reaction_labels=reaction_labels(self.assembler.domain, dofs),
            R_per_mode=R_per_mode,
            R_combined=R_combined,
        )
