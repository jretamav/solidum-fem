"""Monitor del equilibrio aceptado: estabilidad y rango de pequeñas
deformaciones (ADR 0045).

En cada paso confirmado de un análisis estático no lineal:

- **Estabilidad.** Cuenta los autovalores negativos de la tangente reducida
  aceptada ``Tᵀ·K_T·T`` (el ensamblaje del iterado convergido, antes de
  confirmar el paso) con :class:`~solidum.math.linalg.ldlt.LDLTSolver`. Por la
  ley de inercia de Sylvester: definida positiva ⇒ estable; con algún
  autovalor negativo ⇒ inestable; con un autovalor cuyo signo es redondeo ⇒
  punto crítico o tangente singular, «indeterminado». Esto último en dos
  etapas (decisión del usuario del 2026-11-29), como la red de seguridad de
  mecanismos del ADR 0019: un pivote menor que ``SUSPECT_PIVOT_RTOL`` de su
  diagonal es sólo un filtro; decide el autovalor más cercano a cero de la
  tangente escalada por su diagonal, «indeterminado» si ``|μ| ≤ 10·ρ`` con
  ρ el residuo del par propio (``STABILITY_RESIDUAL_FACTOR``). Un conteo que la
  factorización no supera el control de precisión es «no comprobado», nunca
  «indeterminado». Sólo con tangente simétrica y consistente (alcance
  decidido por el usuario el 2026-11-29, Diálogo de la spec
  ``NonlinearSolver``); fuera de alcance, «no evaluado».
- **Rango de pequeñas deformaciones.** Compara con ``small_strain_limit``
  las medidas que declaran los elementos (``SMALL_STRAIN_MEASURES``).

Se instala solo, desde :func:`~solidum.math.solvers.corrector.releases_corrector`,
en todo solver estático con corrector de Newton (atributo ``corrector``) y
rigidez actualizada (``PIPELINE_KIND = "static"``, ``FIXED_STIFFNESS``
falso en la instancia): lo heredan las variantes y los módulos de usuario sin
una línea propia. Ocupa la única ranura de observador del corrector
(``accepted_step_observer``), que lo llama tras confirmar el paso
(``on_converged`` distinto de ``False``).

El alcance y la lista de elementos vigilados se recalculan cuando cambia la
topología del dominio (``Domain.topology_version``: un gancho que sustituye o
añade elementos). Límite declarado: una tangente de punto de silla por
construcción (multiplicadores de Lagrange, elementos mixtos u–p) tiene
autovalores negativos sin ser inestable; cuando llegue el primer componente
así, se declarará en :func:`inertia_scope`, el único sitio del alcance del
monitor. El aviso (f) de los integradores lineales (ADR 0048 punto 9) tiene
su propio alcance, sólo la simetría medida de la rigidez de la base
(``linearization._inertia_of_base``): su rigidez es la de descarga y el
operador exacto del modelo linealizado, así que la bandera ``IS_SYMMETRIC``
de los materiales y el filtro de tangentes no consistentes no aplican.

La factorización de la inercia es aparte de la del Newton (otra matriz en
LDLTSolver, o el handle propio de Pardiso): el Newton y sus resultados no
cambian.
"""
from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass

import numpy as np

from solidum.constants import SMALL_STRAIN_LIMIT_DEFAULT, STABILITY_RESIDUAL_FACTOR
from solidum.logging import get_logger
from solidum.math.batch.postprocess import OutputPlan
from solidum.math.linalg.ldlt import LDLTSolver, nearest_zero_scaled_eigenvalue
from solidum.math.solvers._shared import asymmetric_component
from solidum.results import StabilityHistory
from solidum.core.errors import InvalidParameterError

_log = get_logger("solvers")

#: Medidas del rango (``SMALL_STRAIN_MEASURES``): tipo de aviso y descripción.
#: ``chord_rotation`` es un indicador de malla (su remedio es refinar).
MEASURES = {
    "axial": ("range", "deformación axial"),
    "tension": ("range", "deformación de tracción"),
    "fiber": ("range", "deformación de fibra"),
    "fiber_lower_bound": ("range", "deformación de fibra, cota inferior con r = √(I/A)"),
    "chord_rotation": ("mesh", "giro de las secciones respecto de la cuerda"),
    "green_lagrange": ("range", "deformación principal de Green-Lagrange"),
}

#: Lo que el monitor pide al problema de Newton además del protocolo del
#: corrector (``_IncrementalProblem`` y ``ArcProblem`` son el ejemplo).
STABILITY_PROTOCOL = ("reduced_tangent", "load_factor_of", "displacements_of")
#: Además, con ``PATH_FOLLOWING = True`` (λ incógnita del paso).
PATH_PROTOCOL = ("path_direction",)


def validate_small_strain_limit(value) -> float:
    """``small_strain_limit`` como número positivo y finito;
    ``InvalidParameterError`` si no lo es (falla al construir el solver; el
    nombre del solver lo antepone el registro, ADR 0049)."""
    try:
        limit = float(value)
    except (TypeError, ValueError):
        raise InvalidParameterError(f"small_strain_limit={value!r} debe ser un número "
                         f"(una deformación; por omisión {SMALL_STRAIN_LIMIT_DEFAULT:g}).") from None
    if not (math.isfinite(limit) and limit > 0.0):
        raise InvalidParameterError(f"small_strain_limit={value!r} debe ser un número positivo "
                         f"y finito (una deformación; por omisión {SMALL_STRAIN_LIMIT_DEFAULT:g}).")
    return limit


def inertia_scope(domain) -> str | None:
    """``None`` si la inercia de la tangente se evalúa (todos los elementos y
    materiales con tangente simétrica y consistente); si no, la causa, para
    el registro. Único sitio del alcance del monitor (ver el módulo; el
    aviso (f) de los integradores lineales no lo usa)."""
    name = asymmetric_component(domain)
    if name is not None:
        return f"la tangente de {name} no es simétrica"
    for elem in domain.elements.values():
        for material in elem.materials():
            if not getattr(material, "has_consistent_tangent", True):
                detail = (" es secante (IMPL-EX)" if getattr(material, "uses_pseudo_time", False)
                          else " no es la tangente consistente")
                return f"la tangente de {type(material).__name__}{detail}"
    return None


@dataclass(frozen=True)
class TangentInertia:
    """Recuento de autovalores negativos de una tangente reducida simétrica
    (ADR 0045), el resultado de :func:`tangent_inertia`.

    ``negative`` es el número comprobado, o ``None`` si no lo hay: «no
    comprobado» (``reason`` dice por qué: la factorización falló o no superó
    su control de precisión) o «indeterminado» (``indeterminate``: un
    autovalor no se distingue de cero). ``scaled_eigenvalue`` es el autovalor
    más cercano a cero de la tangente escalada por su diagonal cuando se
    calculó para confirmar un candidato a «indeterminado». ``factorized``
    dice si hubo factorización; ``extra``, lo que devolvió ``use_factor``;
    ``out_of_memory``, dónde se agotó la memoria (al factorizar o al
    confirmar), si se agotó.
    """

    negative: int | None
    indeterminate: bool
    reason: str | None
    scaled_eigenvalue: float | None
    factorized: bool
    extra: object = None
    out_of_memory: str | None = None


def inertia_plan(domain, linear_algebra: str) -> tuple[str | None, str | None]:
    """``(motor, motivo)`` del recuento de autovalores negativos en un modelo
    resuelto con ``linear_algebra``: el motor de :func:`tangent_inertia`, o
    ``None`` y el motivo por el que no se evalúa (el alcance de
    :func:`inertia_scope`, o un resolvedor iterativo, que no da la inercia).
    Única regla de motor y alcance del monitor de estabilidad (revisión del
    diff de B-0, hallazgo 3). Los integradores lineales sobre una base usan
    sólo el motor (:func:`inertia_engine`) y su propio alcance, la simetría
    medida (revisión del diff de B-ii, hallazgo 7)."""
    reason = inertia_scope(domain)
    if reason is not None:
        return None, reason
    engine = inertia_engine(linear_algebra)
    if engine is None:
        return None, "el resolvedor iterativo no da la inercia de K_T"
    return engine, None


def tangent_inertia(K_red, engine: str | None, *, use_factor=None) -> TangentInertia:
    """Inercia de la tangente reducida simétrica ``K_red``: factoriza
    ``LDLᵀ``, clasifica los pivotes, confirma el «indeterminado» con el
    autovalor escalado más cercano a cero y libera la factorización.

    Función única del recuento (ADR 0045; revisión del plan del paso B del ADR
    0048, hallazgo 11): la usan el monitor de estabilidad, con el motor de
    :func:`inertia_plan`, y los integradores lineales sobre una base, con el
    de :func:`inertia_engine`; sin motor
    (``None``), «no comprobado». ``use_factor(factor, negative)`` se llama con
    la factorización viva antes de liberarla (el sentido de λ del arco) y su
    resultado vuelve en ``extra``. Una ``MemoryError`` al factorizar o al
    confirmar vuelve en ``out_of_memory`` (quien llama decide si deja de
    evaluar); un fallo de la factorización (``RuntimeError``) da «no
    comprobado» con su motivo.
    """
    if engine is None:
        return TangentInertia(None, False, "sin motor de factorización LDLᵀ", None, False)
    try:
        factor = LDLTSolver(engine).factorize(K_red)
    except MemoryError as exc:
        return TangentInertia(None, False, None, None, False,
                              out_of_memory=f"al factorizar la tangente ({exc})")
    except RuntimeError as exc:
        # Un fallo puntual no apaga el diagnóstico: el paso queda «no comprobado».
        return TangentInertia(None, False, f"la factorización de la tangente falló ({exc})",
                              None, False)
    try:
        negative, indeterminate, reason = _classify(factor)
        mu = None
        if indeterminate:
            try:
                negative, indeterminate, mu = _confirm(factor, K_red)
            except MemoryError as exc:
                return TangentInertia(None, False, None, None, True, out_of_memory=(
                    f"al confirmar el autovalor más cercano a cero ({exc})"))
        extra = use_factor(factor, negative) if use_factor is not None else None
    finally:
        factor.release()
    return TangentInertia(negative, indeterminate, reason, mu, True, extra)


def _classify(factor):
    """``(negativos | None, indeterminado, motivo)`` de una factorización.
    Sin control de precisión superado, los pivotes no significan nada:
    «no comprobado». Con él, un pivote casi nulo frente a su diagonal
    (``SUSPECT_PIVOT_RTOL``) marca «indeterminado» como candidato, que
    confirma o descarta :func:`_confirm`."""
    if factor.uncertified_reason is not None:
        return None, False, factor.uncertified_reason
    if factor.n_small_pivots > 0:
        return None, True, None
    return factor.n_negative_eigenvalues, False, None


def _confirm(factor, K_red):
    """Segunda etapa del «indeterminado» (decisión del usuario del
    2026-11-29): el filtro de pivote saltó; el paso es «indeterminado»
    sólo si el autovalor más cercano a cero de la tangente escalada por
    su diagonal no se distingue de cero frente a la perturbación real de
    la factorización en esa dirección: ``|μ| ≤ STABILITY_RESIDUAL_FACTOR·ρ``
    con ``ρ = ‖K̃x − μx‖``. Si no, vale el conteo comprobado. Devuelve
    ``(negativos | None, indeterminado, μ | None)``; si ARPACK no converge,
    se queda en «indeterminado», sin ``μ``."""
    try:
        mu, rho = nearest_zero_scaled_eigenvalue(K_red, factor.solve, residual=True)
    except (RuntimeError, ValueError):  # captura: ARPACK sin converger; el recuento queda indeterminado
        return None, True, None
    if abs(mu) <= STABILITY_RESIDUAL_FACTOR * rho:
        return None, True, mu
    return factor.n_negative_eigenvalues, False, mu


def inertia_engine(linear_algebra: str) -> str | None:
    """Motor de ``LDLTSolver`` de la misma familia que el backend del Newton
    (ADR 0045): Pardiso con Pardiso, SuperLU con LU o Cholesky (y con
    ``ldlt``, que resuelve el Newton con LU), ninguno con el iterativo (su
    memoria debe seguir proporcional al modelo)."""
    key = str(linear_algebra or "auto").lower().partition(":")[0]
    if key == "iterative":
        return None
    if key in ("lu", "cholesky", "ldlt"):
        return "superlu"
    if key == "pardiso":
        return "pardiso"
    from solidum.math.linalg import _HAS_PARDISO
    return "pardiso" if _HAS_PARDISO else "superlu"


def _digest(A) -> tuple:
    """Huella de una matriz dispersa (forma, patrón y valores, bit a bit):
    reconoce una tangente idéntica sin guardar una copia."""
    A = A.tocsr() if A.format != "csr" else A
    h = hashlib.blake2b(digest_size=16)
    for arr in (A.indptr, A.indices, A.data):
        h.update(np.ascontiguousarray(arr).tobytes())
    return (A.shape, A.nnz, h.digest())


def _percent(x: float) -> str:
    return f"{100.0 * x:.3g} %"


@dataclass
class _Step:
    label: int | None
    load_factor: float
    negative: int | None
    indeterminate: bool
    strain_ratio: float = 0.0
    worst_element: int | None = None
    worst_measure: str | None = None
    worst_value: float = 0.0


class StabilityMonitor:
    """Observador del paso confirmado (ver el módulo). Uno por análisis."""

    def __init__(self, solver, corrector, *, limit: float):
        self.solver = solver
        self.assembler = solver.assembler
        self.limit = float(limit)
        self._linear_algebra = getattr(corrector, "linear_algebra", "auto")
        self._disabled_reason: str | None = None     # por falta de memoria
        self._topology = object()                     # fuerza el primer cálculo
        self._logged_reason: str | None = None
        self.not_evaluated_reason: str | None = None
        self.engine: str | None = None
        self._measured: list = []
        self._steps: list[_Step] = []
        self._cache_key = None
        self._cache_value = None
        # Estado de los avisos (por transiciones).
        self._reported = 0            # último conteo avisado (control de carga)
        self._was_indeterminate = False
        self._prev_count = 0          # último conteo determinado (familia del arco)
        self._prev_sign = 1.0         # sentido de λ a lo largo del camino
        self._uncertified_warned = False
        self._range_warned = False
        self._mesh_warned = False
        self._ever_evaluated = False
        # Causa de la última tangente no simétrica por las cargas (presión
        # seguidora, ADR 0047, punto 5): se decide en cada paso confirmado.
        self._load_reason: str | None = None
        self._first_out_of_range: _Step | None = None
        self.n_inertia_factorizations = 0
        self.last_note = ""
        # Último μ de la segunda etapa del «indeterminado» (diagnóstico).
        self.last_scaled_eigenvalue: float | None = None
        self._refresh()

    @property
    def evaluate_inertia(self) -> bool:
        return self.not_evaluated_reason is None

    def _refresh(self) -> None:
        """Alcance, motor y elementos vigilados de la topología vigente."""
        domain = self.assembler.domain
        version = getattr(domain, "topology_version", None)
        if version == self._topology:
            return
        self._topology = version
        engine, reason = None, self._disabled_reason
        if reason is None:
            engine, reason = inertia_plan(domain, self._linear_algebra)
        self.not_evaluated_reason, self.engine = reason, engine
        measured = []
        for eid, elem in domain.elements.items():
            names = type(elem).SMALL_STRAIN_MEASURES
            if not names:
                continue
            unknown = [n for n in names if n not in MEASURES]
            if unknown:
                raise TypeError(  # clase C: error de programación de un elemento: declara una medida que no existe
                    f"{type(elem).__name__}.SMALL_STRAIN_MEASURES declara {unknown}, que no "
                    f"son medidas conocidas ({sorted(MEASURES)}; ADR 0045).")
            measured.append((eid, elem))
        self._measured = measured
        # Plan de lectura por familias de los vigilados (ADR 0046, paso 3): se
        # rehace solo si el ensamblador rehace sus familias sin cambiar la
        # topología (``batch``, ``parallel``; revisión del arquitecto del plan
        # del paso 3, hallazgo 3).
        self._measured_plan = OutputPlan([elem for _, elem in measured])
        self._cache_key = self._cache_value = None
        if reason is not None and reason != self._logged_reason:
            self._logged_reason = reason
            _log.info(f"La estabilidad del equilibrio no se evalúa: {reason}.")

    def check_problem(self, problem) -> None:
        """Validación temprana (Reglas §1), la llama el corrector al empezar
        el paso: un problema de Newton sin lo que el monitor necesita se
        rechaza antes de ensamblar, no tras confirmar el primer paso."""
        names = STABILITY_PROTOCOL + (PATH_PROTOCOL if getattr(problem, "PATH_FOLLOWING", False)
                                      else ())
        missing = [n for n in names if not callable(getattr(problem, n, None))]
        if missing:
            raise TypeError(  # clase C: error de programación de un solver: su problema de Newton no cumple lo que pide el monitor
                f"{type(problem).__name__} no cumple lo que el monitor de estabilidad pide al "
                f"problema de Newton de un solver estático (ADR 0045): le faltan {missing}. "
                f"Ver _IncrementalProblem (solidum/math/solvers/nonlinear.py) y ArcProblem; "
                f"con λ incógnita, PATH_FOLLOWING = True y path_direction.")

    # ------------------------------------------------------------------
    # Paso confirmado
    # ------------------------------------------------------------------

    def __call__(self, problem, x, state) -> None:
        self._refresh()
        self.last_note = ""
        path = bool(getattr(problem, "PATH_FOLLOWING", False))
        lam = float(problem.load_factor_of(x))
        label = getattr(self.solver, "current_step", None)
        prefix = (f"[PASO {label}] " if label is not None else "") + f"λ = {lam:.4f}: "
        negative, indeterminate, reason, direction = None, False, None, None
        evaluate = self.evaluate_inertia and self._load_terms_symmetric(problem, x)
        if evaluate:
            negative, indeterminate, reason, direction = self._inertia(problem, x, state, path)
        step = _Step(label, lam, negative, indeterminate)
        if self._measured:
            self._strains(problem.displacements_of(x), step, prefix)
        self._steps.append(step)
        # ``_inertia`` puede desactivar el monitor (memoria): se mira otra vez.
        if evaluate and self.evaluate_inertia:
            if path:
                self._report_path(step, prefix, reason, direction)
            else:
                self._report_load_control(step, prefix, reason)
        elif path and self._ever_evaluated:
            self.last_note = " | autovalores negativos de K_T: sin evaluar"

    def _load_terms_symmetric(self, problem, x) -> bool:
        """¿Deja simétrica la tangente de este paso la parte de las cargas?
        Con presión seguidora puede no hacerlo (ADR 0047, punto 5): la inercia
        queda «sin evaluar» en ese paso, como con un material no asociado. Sin
        presión seguidora no cuesta nada (revisión del plan del paso 2, P3)."""
        cause = self.assembler.load_asymmetry(problem.load_terms(x), problem.g_start)
        if cause is None:
            return True
        reason = f"la tangente no es simétrica ({cause})"
        self._load_reason = reason
        if reason != self._logged_reason:
            self._logged_reason = reason
            _log.info(f"La estabilidad del equilibrio no se evalúa: {reason}.")
        return False

    def _inertia(self, problem, x, state, path: bool):
        """``(negativos | None, indeterminado, motivo de «no comprobado»,
        sentido de λ)``."""
        K_red = problem.reduced_tangent(x, state)
        key = None if path else _digest(K_red)   # en el arco el sentido cambia
        if key is not None and key == self._cache_key:
            return self._cache_value

        def direction_of(factor, negative):
            if not path or negative is None:
                return None
            try:
                return problem.path_direction(x, state, lambda A, b: factor.solve(b))
            except (RuntimeError, ValueError):  # captura: diagnóstico opcional; sin dirección del camino
                return None

        inertia = tangent_inertia(K_red, self.engine, use_factor=direction_of)
        if inertia.out_of_memory is not None:
            self._disable(f"memoria insuficiente {inertia.out_of_memory}")
            return None, False, None, None
        if not inertia.factorized:
            return None, False, inertia.reason, None
        self.n_inertia_factorizations += 1
        self._ever_evaluated = True
        if inertia.scaled_eigenvalue is not None:
            self.last_scaled_eigenvalue = inertia.scaled_eigenvalue
        value = (inertia.negative, inertia.indeterminate, inertia.reason, inertia.extra)
        if key is not None:
            self._cache_key, self._cache_value = key, value
        return value

    def _disable(self, reason: str) -> None:
        self._disabled_reason = reason
        self.not_evaluated_reason = reason
        self._logged_reason = reason
        _log.warning(f"La estabilidad del equilibrio deja de evaluarse: {reason}. "
                     f"El análisis sigue.")

    def _measures(self, U) -> list[dict]:
        """``small_strain_measures`` de cada vigilado, en el orden de
        ``_measured``: los de una familia que lee su salida por arreglos, por
        la familia (ADR 0046, paso 3; 0.23 s por paso con 10 000 ``Hex8TL``
        elemento a elemento, *medido*); los demás, elemento a elemento."""
        values: list = [None] * len(self._measured)
        groups, loose = self._measured_plan.resolve()
        for g in groups:
            measures = g.family.small_strain_measures(U, g.members)
            for k, p in enumerate(g.positions):
                values[p] = {name: v[k] for name, v in measures.items()}
        for p in loose:
            values[p] = self._measured[p][1].small_strain_measures(U)
        return values

    def _strains(self, U, step: _Step, prefix: str) -> None:
        worst = (0.0, None, None, 0.0)
        out_range, out_mesh, worst_mesh = [], [], 0.0
        # El mismo bucle en el orden del dominio con y sin familias: el peor
        # elemento con empates no depende de ``batch`` (hallazgo 3).
        for (eid, elem), measures in zip(self._measured, self._measures(U)):
            for name, value in measures.items():
                value = float(value)
                if MEASURES[name][0] == "mesh":
                    worst_mesh = max(worst_mesh, value)
                    if value > self.limit:
                        out_mesh.append(eid)
                    continue
                ratio = value / self.limit
                if ratio > worst[0]:
                    worst = (ratio, eid, name, value)
                if value > self.limit:
                    out_range.append(eid)
        step.strain_ratio, step.worst_element, step.worst_measure, step.worst_value = worst
        if out_range and self._first_out_of_range is None:
            self._first_out_of_range = step
        if out_range and not self._range_warned:
            self._range_warned = True
            elem = self.assembler.domain.elements[step.worst_element]
            _log.warning(
                f"{prefix}{len(out_range)} elemento(s) pasan del rango de pequeñas "
                f"deformaciones (umbral {_percent(self.limit)}): máximo "
                f"{_percent(step.worst_value)} en el elemento {step.worst_element} "
                f"({type(elem).__name__}, {MEASURES[step.worst_measure][1]}). Sus resultados "
                f"ya no son fiables; el umbral se cambia con small_strain_limit.")
        if out_mesh and not self._mesh_warned:
            self._mesh_warned = True
            names = sorted({type(self.assembler.domain.elements[e]).__name__ for e in out_mesh})
            angle = math.degrees(math.sqrt(6.0 * worst_mesh))
            limit_angle = math.degrees(math.sqrt(6.0 * self.limit))
            _log.warning(
                f"{prefix}en {len(out_mesh)} elemento(s) {', '.join(names)} el giro de las "
                f"secciones respecto de la cuerda es grande (máximo {angle:.3g}°; límite "
                f"{limit_angle:.3g}° con el umbral de {_percent(self.limit)}): refine la malla.")

    # ------------------------------------------------------------------
    # Avisos
    # ------------------------------------------------------------------

    def _report_uncertified(self, prefix: str, reason: str | None) -> None:
        if reason is not None and not self._uncertified_warned:
            self._uncertified_warned = True
            _log.warning(f"{prefix}no se pudo comprobar el número de autovalores negativos "
                         f"de K_T ({reason}); el paso queda sin evaluar.")

    def _report_load_control(self, step: _Step, prefix: str, reason) -> None:
        if step.indeterminate:
            if not self._was_indeterminate:
                _log.warning(
                    f"{prefix}un autovalor de K_T es prácticamente nulo; el equilibrio está en "
                    f"un punto crítico (carga de pandeo o punto límite) o la tangente es "
                    f"singular, y su estabilidad no se puede decidir.")
            self._was_indeterminate = True
            return
        self._was_indeterminate = False
        n = step.negative
        if n is None:
            self._report_uncertified(prefix, reason)
            return
        if n > 0 and n != self._reported:
            _log.warning(
                f"{prefix}el equilibrio aceptado es inestable (K_T tiene {n} autovalor(es) "
                f"negativo(s)). Causas posibles: una bifurcación rebasada (p. ej. una columna "
                f"perfecta más allá de su carga de pandeo: introduzca una imperfección), un "
                f"snap-back saltado con desplazamiento impuesto (use longitud de arco) o un "
                f"ablandamiento que no localizó.")
        elif n == 0 and self._reported > 0:
            _log.info(f"{prefix}el equilibrio aceptado vuelve a ser estable (K_T definida positiva).")
        self._reported = n

    def _report_path(self, step: _Step, prefix: str, reason, direction) -> None:
        if step.indeterminate:
            self.last_note = " | autovalores negativos de K_T: indeterminado"
            return
        n = step.negative
        if n is None:
            self.last_note = " | autovalores negativos de K_T: no comprobado"
            self._report_uncertified(prefix, reason)
            return
        self.last_note = f" | autovalores negativos de K_T: {n}"
        sign = self._prev_sign if direction is None or direction == 0.0 else math.copysign(1.0, direction)
        if n != self._prev_count:
            if n >= 2:
                _log.warning(
                    f"{prefix}K_T tiene {n} autovalores negativos: la trayectoria pasó por más "
                    f"de un punto crítico y es probable que siga una rama sin significado "
                    f"físico.")
            elif sign == self._prev_sign:
                _log.warning(
                    f"{prefix}el número de autovalores negativos de K_T pasó de "
                    f"{self._prev_count} a {n} sin que λ cambiara de sentido: la trayectoria "
                    f"cruzó un punto de bifurcación y la rama seguida puede no ser la física. "
                    f"Una imperfección permite seguir la rama postcrítica.")
        self._prev_count = n
        self._prev_sign = sign

    # ------------------------------------------------------------------
    # Cierre
    # ------------------------------------------------------------------

    def history(self) -> StabilityHistory:
        s = self._steps
        return StabilityHistory(
            load_factors=tuple(x.load_factor for x in s),
            negative_eigenvalues=tuple(x.negative for x in s),
            indeterminate=tuple(x.indeterminate for x in s),
            strain_ratio=tuple(x.strain_ratio for x in s),
            worst_element=tuple(x.worst_element for x in s),
            evaluated=any(x.negative is not None or x.indeterminate for x in s),
            not_evaluated_reason=self.not_evaluated_reason or self._load_reason,
            small_strain_limit=self.limit,
        )

    def finish(self) -> None:
        """Resumen en el registro y el historial en ``solver.stability``."""
        self.solver.stability = self.history()
        if not self._steps or not _log.isEnabledFor(logging.INFO):
            return
        parts = []
        n = len(self._steps)
        if self._ever_evaluated:
            # Sólo los pasos con conteo determinado se llaman estables o
            # inestables; los indeterminados y los sin evaluar se dicen aparte.
            unstable = [x for x in self._steps if x.negative]
            stable = sum(1 for x in self._steps if x.negative == 0)
            if unstable:
                lams = [x.load_factor for x in unstable]
                parts.append(f"equilibrio inestable en {len(unstable)} de {n} pasos "
                             f"aceptados (λ de {min(lams):.4g} a {max(lams):.4g})")
            elif stable == n:
                parts.append(f"equilibrio estable en los {n} pasos aceptados")
            elif stable:
                parts.append(f"equilibrio estable en {stable} de {n} pasos aceptados")
            n_ind = sum(x.indeterminate for x in self._steps)
            if n_ind:
                parts.append(f"{n_ind} paso(s) indeterminado(s)")
            n_unk = sum(1 for x in self._steps if x.negative is None and not x.indeterminate)
            if n_unk:
                parts.append(f"{n_unk} paso(s) sin evaluar")
        if self._measured:
            worst = max(self._steps, key=lambda x: x.strain_ratio)
            first = self._first_out_of_range
            if first is not None:
                where = f"el paso {first.label}" if first.label is not None else f"λ = {first.load_factor:.4g}"
                parts.append(f"fuera del rango de pequeñas deformaciones desde {where} (máximo "
                             f"{_percent(worst.worst_value)}, elemento {worst.worst_element})")
            else:
                parts.append(f"deformaciones dentro del rango (máximo {_percent(worst.worst_value)})")
        if parts:
            _log.info("Estabilidad: " + "; ".join(parts) + ".")


def install_stability_monitor(solver):
    """Instala el monitor en el corrector ``solver.corrector`` si el solver es
    estático con rigidez actualizada (ver el módulo; ``FIXED_STIFFNESS`` se
    lee en la instancia, que puede decidirlo con una propiedad) y deja
    ``solver.stability = None`` hasta el cierre. Ocupa la ranura única del
    observador: un observador propio puesto antes se reemplaza. Devuelve el
    monitor o ``None``."""
    if getattr(type(solver), "PIPELINE_KIND", None) != "static":
        return None
    if getattr(solver, "FIXED_STIFFNESS", True):
        return None
    corrector = getattr(solver, "corrector", None)
    if corrector is None or not hasattr(corrector, "accepted_step_observer"):
        return None
    solver.stability = None
    monitor = StabilityMonitor(
        solver, corrector,
        limit=getattr(solver, "small_strain_limit", SMALL_STRAIN_LIMIT_DEFAULT))
    corrector.accepted_step_observer = monitor
    solver.stability_monitor = monitor
    return monitor


def finish_stability_monitor(solver) -> None:
    """Cierra el monitor de ``solver`` (resumen y ``solver.stability``) y lo
    desengancha del corrector."""
    corrector = getattr(solver, "corrector", None)
    monitor = getattr(corrector, "accepted_step_observer", None) if corrector is not None else None
    if not isinstance(monitor, StabilityMonitor):
        return
    corrector.accepted_step_observer = None
    solver.stability_monitor = None
    monitor.finish()
