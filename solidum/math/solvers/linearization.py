"""Base de linealización de los análisis de rigidez fija (ADR 0048, puntos 1–3).

Todo análisis de rigidez fija —el estático lineal y su perturbación sobre una
etapa, los integradores lineales en el tiempo (Newmark, HHT-α, diferencias
centrales lineales), el modal, el armónico y el espectral— es la linealización
completa del modelo, cinemática y material, en un **estado base** (spec
``LinearSolver`` §1, decisión del usuario Q16). Este módulo reúne:

- :class:`LinearizationBase`, el objeto de datos de la base: ``u_b``, ``K_b`` y
  ``F_int(u_b)`` sin reducir, un identificador y la clave de validez (época del
  ensamblador y topología). Es la única fuente de ``K_b`` y de la constante de
  todos esos análisis. No guarda referencias a los elementos: las vistas de
  cada punto las instala el ensamblador (``Assembler.install_virgin_base`` y
  ``Assembler.capture_base``).
- :func:`resolve_linearization_base`, la **regla de la base única**: sin etapa,
  la base virgen en ``u = 0`` (o error si el modelo ya tiene historia, Q16
  (c)); continuando un análisis de rigidez fija, su misma base; continuando
  uno no lineal, la captura en sus desplazamientos con el estado confirmado.
- :func:`start_analysis`, el arranque común de todos los solvers: retira la
  base instalada antes de un análisis que no es de rigidez fija, o resuelve la
  del análisis de rigidez fija.
"""
from __future__ import annotations

import contextlib
import contextvars
import itertools

import numpy as np

from solidum.logging import get_logger

_log = get_logger("solvers")

_ids = itertools.count(1)

# Nombres de etapa del análisis por etapas del YAML en curso (para el aviso
# (e1)): ``(nombre de la etapa que corre, {id(resultado): nombre de su etapa})``.
_stage_names: contextvars.ContextVar = contextvars.ContextVar("_stage_names", default=None)


class LinearizationBase:
    """Estado base de un análisis de rigidez fija (ADR 0048 punto 2).

    Attributes
    ----------
    id
        Identificador único (para ligar a la base una factorización y los
        resultados que se calcularon con ella).
    U
        Desplazamientos de la base, ``u_b`` (globales).
    K
        ``K_b`` global **sin reducir** (los apoyos y las MPC se aplican
        después), CSR.
    F_int
        ``F_int(u_b)`` global sin reducir.
    virgin
        ``True`` si es la base del estado virgen en ``u = 0``; ``False`` si es
        la capturada sobre una etapa no lineal (``Assembler.capture_base``).
        Las dos se instalan en los elementos: sus ganchos responden con la
        linealización de cada punto, y con la capturada los elementos de
        cinemática no lineal con el desarrollo de Taylor en la base (paso B).
    equivalent_loads
        Cargas equivalentes de la carga distribuida en la base, ``{id del
        elemento: f_eq}`` (ejes globales; vacío en la virgen): las de la etapa
        que se continúa. Las usa el giro de ejes de las fuerzas internas de los
        elementos de cinemática no lineal (revisión del plan del paso B,
        hallazgo 7).
    key
        Clave de validez: época del ensamblador (sube con cada
        ``commit_all_states`` e ``invalidate``) y topología del modelo.
        La compara ``Assembler.base_is_current``.
    topology_version
        ``Domain.topology_version`` al crearla: un resultado la compara con la
        del dominio antes de reevaluar sus elementos.
    source
        Nombre del análisis que la creó.
    retired_by
        Nombre del análisis que la retiró del modelo, o ``None`` mientras
        sigue instalada (o si nunca lo estuvo).
    """

    def __init__(self, U, *, virgin: bool, key: tuple, source: str,
                 topology_version=None, equivalent_loads: dict | None = None):
        self.id = next(_ids)
        self.U = np.array(U, dtype=np.float64, copy=True).reshape(-1)
        self.K = None
        self.F_int = None
        self.virgin = bool(virgin)
        self.key = key
        self.topology_version = topology_version
        self.source = str(source)
        self.retired_by: str | None = None
        self.equivalent_loads: dict = dict(equivalent_loads or {})

    @property
    def zero(self) -> bool:
        """La base está en ``u = 0``."""
        return not np.any(self.U)

    @property
    def initial_forces(self) -> np.ndarray | None:
        """``F_int(u_b)``, o ``None`` si es nula (sin esfuerzos iniciales)."""
        return self.F_int if np.any(self.F_int) else None

    def internal_forces_at(self, U) -> np.ndarray:
        """``F_int,lin(U) = F_int(u_b) + K_b·(U − u_b)``: la fuerza interna
        del modelo linealizado (exacta)."""
        dU = np.asarray(U, dtype=np.float64).reshape(-1) - self.U
        return self.F_int + self.K @ dU

    def __repr__(self) -> str:
        kind = "virgen" if self.virgin else "capturada"
        return f"<LinearizationBase {self.id} ({kind}, de {self.source})>"


@contextlib.contextmanager
def stage_naming(current: str, names_by_result: dict):
    """Nombres de etapa para los mensajes de la regla de la base (aviso
    (e1)): los da el análisis por etapas del YAML mientras corre una."""
    token = _stage_names.set((current, names_by_result))
    try:
        yield
    finally:
        _stage_names.reset(token)


# ----------------------------------------------------------------------
# Regla de la base única (ADR 0048 punto 1)
# ----------------------------------------------------------------------

def _has_mechanical_elements(domain) -> bool:
    """El modelo tiene elementos del problema mecánico: la conducción
    estacionaria que resuelve ``LinearSolver`` no tiene material mecánico ni
    base (B3)."""
    from solidum.core.point_quantity import FLUX, point_quantity
    return any(point_quantity(e).kind != FLUX for e in domain.elements.values())


def ensure_no_own_state_elements(domain, solver: str, kind: str | None = None) -> None:
    """La base virgen no admite elementos con estado propio (``OWN_STATE``):
    su respuesta no pasa entera por los ganchos constitutivos, así que no se
    puede sustituir por su linealización (ADR 0048 punto 4). Una base
    capturada sobre una etapa no lineal los admite: el análisis usa la
    rigidez de la etapa (la del ADR 0031) y el elemento recibe sólo una vista
    de guarda, que hace error su reevaluación fuera de la base (paso B-i). La vía de una
    linealización propia del elemento (``OWN_STATE_LINEARIZATION`` con su
    método) se declarará en ``Element`` con el primer caso que la necesite."""
    found: dict[str, list] = {}
    for el in domain.elements.values():
        cls = type(el)
        if getattr(cls, "OWN_STATE", False):
            found.setdefault(cls.__name__, []).append(el.id)
    if not found:
        return
    from solidum.math.solvers.model_checks import nonlinear_alternatives
    names = ", ".join(f"{n} (elementos {ids[:5]}{' …' if len(ids) > 5 else ''})"
                      for n, ids in sorted(found.items()))
    alt = nonlinear_alternatives(kind)
    tail = f" Use un análisis no lineal ({alt})." if alt else " Use un análisis no lineal."
    raise ValueError(
        f"{solver}: el modelo tiene elementos con estado propio fuera de los puntos de "
        f"integración ({names}). Un análisis de rigidez fija desde el estado virgen es la "
        f"linealización del modelo en u = 0, y la de estos elementos no se puede formar "
        f"(ADR 0048).{tail}")


def _committed_history_error(solver: str) -> ValueError:
    return ValueError(
        f"{solver}: el modelo ya tiene historia confirmada (un análisis no lineal anterior "
        f"sobre el mismo ensamblador) y no se indicó qué estado continúa este análisis. "
        f"Un análisis de rigidez fija es la linealización del modelo en un estado base; "
        f"en u = 0 con la historia guardada el material daría una rigidez que nadie eligió. "
        f"Para linealizar sobre esa etapa, pase su resultado como previous (solidum.run(..., "
        f"previous=resultado), o run_modal, run_harmonic, run_transient...); para partir "
        f"del estado virgen, construya el modelo de nuevo.")


def _is_linear_elastic_model(domain) -> bool:
    """Modelo de elementos de cinemática lineal con materiales elásticos
    lineales: la carga del estático lineal no cambia su rigidez."""
    from solidum.core.linearization import material_is_linear_elastic
    for el in domain.elements.values():
        if getattr(type(el), "GEOMETRICALLY_NONLINEAR", False):
            return False
        if any(not material_is_linear_elastic(m) for m in el.materials()):
            return False
    return True


def _warn_linear_static_load(previous, base, solver: str, assembler) -> None:
    """Aviso (e1) (decisión del usuario del 2026-12-09, Diálogo de ``Quad4TL``,
    Q16 (e1)): continuar un estático lineal con carga no nula, o con
    desplazamientos impuestos no nulos (decisión del usuario del 2026-12-14,
    verificación del teórico, hallazgo 3), en un modelo cuya rigidez podría
    cambiar con ellos."""
    from solidum.results import SolveResult
    domain = assembler.domain
    if not isinstance(previous, SolveResult) or getattr(previous, "perturbation", False):
        return
    if not base.zero:
        return
    loaded = bool(np.any(np.asarray(previous.F_applied, dtype=float)))
    # Valores impuestos del modelo (apoyos desplazados y términos de las
    # restricciones lineales): los del estático lineal que se continúa.
    imposed = bool(np.any(assembler.imposed_values()))
    if not (loaded or imposed) or _is_linear_elastic_model(domain):
        return
    # Texto aprobado por el usuario (Q16 (e1)); desde Python, sin nombres de
    # etapa, nombra el análisis y «el estático lineal de previous=».
    names = _stage_names.get()
    stage = None
    if names is not None:
        current, by_result = names
        stage = by_result.get(id(previous))
        analysis = current
    else:
        analysis = solver
    if stage:
        what, fix = f'estático lineal "{stage}"', f'resuelve "{stage}" con NonlinearSolver'
    else:
        what = "estático lineal de previous="
        fix = "resuelve el estático lineal de previous= con NonlinearSolver"
    cause = {(True, False): "su carga no cambia",
             (True, True): "su carga y sus desplazamientos impuestos no cambian",
             (False, True): "sus desplazamientos impuestos no cambian"}[(loaded, imposed)]
    _log.warning(
        f'El análisis "{analysis}" parte de la base del {what} (u = 0): {cause} la rigidez '
        f"(sin P-Δ, sin rigidización de cables, sin daño ni plasticidad). Para incluir su "
        f"efecto, {fix}.")


def resolve_linearization_base(assembler, previous, solver: str, *, kind: str | None = None,
                               allow_nonlinear_previous: bool = True):
    """Base del análisis de rigidez fija ``solver`` que continúa ``previous``
    (o ninguno), según la regla única del ADR 0048 punto 1:

    - sin ``previous``: la base virgen en ``u = 0``; si el modelo ya tiene
      historia confirmada, error (Q16 (c));
    - ``previous`` de rigidez fija (lleva ``linearization``): su misma base,
      con el aviso (e1) si era un estático lineal con carga o desplazamientos
      impuestos;
    - ``previous`` no lineal: la captura en sus desplazamientos con el estado
      confirmado (salvo ``allow_nonlinear_previous=False``: los integradores
      lineales sobre una etapa no lineal llegan en el paso B).

    Devuelve ``None`` en un modelo sólo térmico (conducción estacionaria).
    """
    domain = assembler.domain
    if not _has_mechanical_elements(domain):
        return None
    history = getattr(domain, "committed_history", False)
    if previous is None:
        if history:
            raise _committed_history_error(solver)
        ensure_no_own_state_elements(domain, solver, kind)
        return assembler.install_virgin_base(source=solver)
    base = getattr(previous, "linearization", None)
    if base is not None:
        # Una sola pregunta de vigencia, también con la base instalada: un
        # cambio de topología o de estado la invalida (revisión del diff del
        # paso A, hallazgo 1).
        if not assembler.base_is_current(base):
            if not base.virgin or history:
                who = f" (la retiró {base.retired_by})" if base.retired_by else ""
                raise ValueError(
                    f"{solver}: el análisis que continúa ('previous', de {base.source}) se "
                    f"calculó sobre una base que ya no describe el modelo{who}: el estado "
                    f"de los elementos cambió después. Continúe el último análisis que "
                    f"cambió el estado, o repita aquél antes de éste.")
            # La base virgen de un modelo sin historia es la de su estado
            # virgen: se instala de nuevo, con el modelo actual (si cambió la
            # topología, la del modelo nuevo, como antes del ADR 0048).
            ensure_no_own_state_elements(domain, solver, kind)
            base = assembler.install_virgin_base(source=solver)
        _warn_linear_static_load(previous, base, solver, assembler)
        return base
    if not allow_nonlinear_previous:
        from solidum.math.solvers.model_checks import nonlinear_alternatives
        alt = nonlinear_alternatives(kind)
        raise ValueError(
            f"{solver}: continuar un análisis no lineal con un integrador lineal en el tiempo "
            f"(la linealización sobre el estado de esa etapa) todavía no está disponible "
            f"(ADR 0048, paso B). Use un integrador no lineal"
            + (f" ({alt})." if alt else "."))
    from solidum.results import SolveResult, TransientResult
    if isinstance(previous, SolveResult):
        U = previous.U
    elif isinstance(previous, TransientResult):
        U = previous.u_history[:, -1]
    else:
        raise TypeError(f"{solver}: no se puede linealizar sobre un {type(previous).__name__}.")
    return assembler.capture_base(U, source=solver,
                                  equivalent_loads=getattr(previous, "equivalent_loads", None))


def start_analysis(solver, assembler, previous=None, *, kind: str | None = None,
                   allow_nonlinear_previous: bool = True):
    """Arranque común de los solvers (ADR 0048 punto 3). Un análisis que no es
    de rigidez fija retira la base instalada antes de su primer ensamblaje y
    devuelve ``None``; uno de rigidez fija devuelve su base
    (:func:`resolve_linearization_base`), instalada."""
    from solidum.math.solvers._shared import fixed_stiffness
    name = type(solver).__name__
    if not fixed_stiffness(solver):
        assembler.begin_analysis(None, by=name)
        return None
    base = resolve_linearization_base(assembler, previous, name, kind=kind,
                                      allow_nonlinear_previous=allow_nonlinear_previous)
    if base is not None:
        # Como el ensamblaje de antes: la rigidez del análisis queda a la vista.
        # Es la matriz de la base, no una copia (los análisis que continúan
        # éste la comparten): no debe modificarse en sitio.
        assembler.K_global = base.K
    return base
