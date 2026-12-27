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

from solidum.core.load_vector import has_load, is_follower_load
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
        # De sólo lectura: las familias y las vistas compartidas lo leen sin
        # copia para decidir qué elementos están fuera de la base (revisión del
        # diff del paso C-i del ADR 0048, hallazgo 12).
        self.U.setflags(write=False)
        self.K = None
        self.F_int = None
        self.virgin = bool(virgin)
        self.key = key
        self.topology_version = topology_version
        self.source = str(source)
        self.retired_by: str | None = None
        self.equivalent_loads: dict = dict(equivalent_loads or {})
        # Recuento de autovalores negativos de K_b reducida (aviso (f) de los
        # integradores lineales), por huella de las restricciones: un tramo
        # que continúa la misma rama no vuelve a factorizar (revisión del plan
        # del paso B, hallazgo 11). Valor: (TangentInertia, nombre de la etapa
        # base o None).
        self.inertia: dict = {}
        # Base virgen: ¿algún elemento de cinemática no lineal tiene fuerzas
        # internas en u = 0 (pretensión, también autoequilibrada)? Sin ellas
        # su rigidez geométrica es nula y K_0 es semidefinida: el aviso (f) no
        # cuenta. Lo da la pasada que instala la base (Assembler).
        self.initial_element_forces: bool = False
        # Base virgen: desplazamientos donde valen el registro de esfuerzos de
        # prueba (la última evaluación del modelo) y el confirmado (el último
        # commit de salida de un estático lineal, o u = 0); ``None``: no se
        # sabe (una evaluación a medias). Los pone al día el ensamblador
        # (paso C-ii del ADR 0048; revisión del diff del paso C-i, hallazgo 2).
        self._trial_point: np.ndarray | None = None
        self._committed_point: np.ndarray | None = None
        self._zero_field: np.ndarray | None = None          # :meth:`axes_field`

    @property
    def rotates_axes(self) -> bool:
        """El modelo linealizado sigue el giro de los ejes de los elementos de
        cinemática no lineal: sólo con una base capturada sobre una etapa no
        lineal. Interruptor único (revisión del plan del paso C, hallazgos 4 y
        10) del giro de ejes de las fuerzas internas de extremo
        (``taylor_element_forces``) y de los términos geométricos del diagrama
        a lo largo del elemento; con la base virgen la cinemática es la
        linealizada en ``u = 0`` y ninguno de los dos existe (spec ``Quad4TL``
        Q4; consulta del teórico del 2026-12-16)."""
        return not self.virgin

    def axes_field(self, U) -> np.ndarray:
        """El campo que da los ejes y las longitudes de los elementos 1D en un
        resultado de esta base (diagramas a lo largo del elemento): ``U`` con
        una base que gira los ejes; con la virgen, ``U = 0`` (la cinemática
        linealizada en ``u = 0``: los de la referencia, sin depender de que la
        base siga instalada). Un solo sitio para la regla, con los ceros
        guardados (revisión del diff del paso C-ii, hallazgo 7)."""
        if self.rotates_axes:
            return U
        zeros = getattr(self, "_zero_field", None)
        if zeros is None or zeros.shape != np.shape(U):
            zeros = np.zeros(np.shape(U))
            zeros.setflags(write=False)
            self._zero_field = zeros
        return zeros

    def registry_point(self, trial: bool) -> np.ndarray | None:
        """Desplazamientos globales donde vale el registro de esfuerzos de los
        puntos (el de prueba con ``trial``, el confirmado sin él): fuera de
        ellos, la salida por punto recalcula el del modelo linealizado en
        ``U`` (paso C del ADR 0048). Con la base capturada es ``u_b`` en los
        dos (la regla del paso C-i: el estado de prueba de un elemento de
        cinemática no lineal es el de la base). Con la virgen, el registro de
        prueba vale donde se evaluó el modelo por última vez y el confirmado
        donde lo dejó el último commit de salida (``u = 0`` antes del
        primero): tras un estático lineal, en ``U_lin``, no en la base
        (revisión del diff del paso C-i, hallazgo 2). ``None`` si no se
        sabe: la salida recalcula. Invariante: sólo el ensamblador que tiene
        instalada la base escribe el registro de prueba de los elementos (y lo
        anota con :meth:`note_evaluation`); quien lo escriba por otra vía debe
        anotarlo igual."""
        if not self.virgin:
            return self.U
        return self._trial_point if trial else self._committed_point

    def note_evaluation(self, U) -> None:
        """La evaluación del modelo en ``U`` deja el registro de prueba en
        ``U`` (``None``: empieza una evaluación, y hasta que termine no se
        sabe dónde vale). Sólo cuenta en la base virgen; lo llama el
        ensamblador."""
        if self.virgin:
            self._trial_point = None if U is None else _read_only_copy(U)

    def note_output_commit(self) -> None:
        """El commit de salida del estático lineal (ADR 0048 punto 7) pasa el
        registro de prueba al confirmado: desde aquí el confirmado vale donde
        valía el de prueba."""
        if self.virgin:
            self._committed_point = self._trial_point

    def set_committed_point(self, U) -> None:
        """Dónde vale el registro confirmado al instalar la base virgen
        (``Assembler._committed_registry_point``): el del último commit de
        salida que sigue vigente, ``u = 0`` si no hubo ninguno, o ``None`` si
        no se sabe."""
        self._committed_point = None if U is None else _read_only_copy(U)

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


def _read_only_copy(U) -> np.ndarray:
    """Copia de sólo lectura de un campo global: la comparten sin copia las
    familias y las vistas que deciden dónde vale el registro."""
    out = np.array(U, dtype=np.float64, copy=True).reshape(-1)
    out.setflags(write=False)
    return out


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
    base (B3). Con la regla única de los campos del modelo (ADR 0049, D13)."""
    from solidum.core.dof_names import MECHANICAL_FIELD, model_fields
    return MECHANICAL_FIELD in model_fields(domain.elements.values())


def ensure_no_own_state_elements(domain, solver: str, kind: str | None = None) -> None:
    """La base virgen no admite elementos con estado propio (``OWN_STATE``):
    su respuesta no pasa entera por los ganchos constitutivos, así que no se
    puede sustituir por su linealización (ADR 0048 punto 4). Una base
    capturada sobre una etapa no lineal los admite: el análisis usa la
    rigidez de la etapa (la del ADR 0031) y el elemento recibe sólo una vista
    de guarda, que hace error su reevaluación fuera de la base (paso B-i). La vía de una
    linealización propia del elemento (``OWN_STATE_LINEARIZATION`` con su
    método) se declarará en ``Element`` con el primer caso que la necesite."""
    problem = own_state_elements_problem(domain, solver, kind)
    if problem is not None:
        from solidum.math.solvers.diagnostics import NonlinearAnalysisRequiredError
        raise NonlinearAnalysisRequiredError(problem)


def own_state_elements_problem(domain, solver: str, kind: str | None = None) -> str | None:
    """Texto de :func:`ensure_no_own_state_elements`, o ``None`` si el
    modelo no tiene elementos con estado propio: lo comparten la red al
    calcular y la lectura del YAML (ADR 0049, D3)."""
    found: dict[str, list] = {}
    for el in domain.elements.values():
        cls = type(el)
        if getattr(cls, "OWN_STATE", False):
            found.setdefault(cls.__name__, []).append(el.id)
    if not found:
        return None
    from solidum.math.solvers.model_checks import nonlinear_alternatives
    names = ", ".join(f"{n} (elementos {ids[:5]}{' …' if len(ids) > 5 else ''})"
                      for n, ids in sorted(found.items()))
    alt = nonlinear_alternatives(kind)
    tail = f" Use un análisis no lineal ({alt})." if alt else " Use un análisis no lineal."
    return (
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
    loaded = has_load(previous.F_applied)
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


def _has_nonlinear_kinematics(domain) -> bool:
    return any(getattr(type(e), "GEOMETRICALLY_NONLINEAR", False)
               for e in domain.elements.values())


def _inertia_of_base(base, K_red, T, linear_algebra: str, origin):
    """``(TangentInertia, nombre de la etapa base)`` del recuento de
    autovalores negativos de ``K_red = Tᵀ·K_b·T`` (aviso (f)), una vez por
    base, restricciones y motor: un tramo que continúa la misma rama no vuelve
    a factorizar (revisión del plan del paso B, hallazgo 11) y conserva el
    nombre de la etapa del primero. No se guarda un resultado de memoria
    agotada: puede ser puntual (revisión del diff de B-ii, hallazgo 15).
    Alcance: sólo la simetría, **medida** en ``K_red`` por el propio motor
    (``LDLTSolver.factorize`` da «no comprobado» con la asimetría relativa si
    no lo es), no la declarada por los materiales: ``IS_SYMMETRIC`` describe
    su tangente de carga, y la de la base es la de descarga (con
    Drucker-Prager no asociado la base es simétrica, asimetría 4.5·10⁻¹⁷; con
    daño de tracción y compresión o con la grieta fija aplastada no lo es;
    verificaciones del teórico de B-i y B-ii, hallazgo 3 de ésta). Es el
    alcance de los integradores lineales; el del monitor de estabilidad
    (``stability.inertia_scope``) filtra además las tangentes no consistentes
    (IMPL-EX), que aquí no aplica, porque ``K_b`` es el operador exacto del
    modelo linealizado (ADR 0048 punto 9)."""
    from solidum.math.solvers.stability import (
        TangentInertia, _digest, inertia_engine, tangent_inertia,
    )
    engine = inertia_engine(linear_algebra)
    key = (_digest(T.tocsr() if hasattr(T, "tocsr") else T), engine)
    cached = base.inertia.get(key)
    if cached is not None:
        return cached
    if engine is None:
        result = TangentInertia(None, False, "el resolvedor iterativo no da la inercia",
                                None, False)
    else:
        result = tangent_inertia(K_red, engine)
    if result.out_of_memory is None:
        base.inertia[key] = (result, origin)
    return result, origin


def base_is_counted(base, domain) -> bool:
    """¿Cuenta el aviso (f) los autovalores negativos de esta base? Con una
    capturada sobre una etapa no lineal, sí. Con la virgen en ``u = 0``, sólo
    si algún elemento de cinemática no lineal tiene fuerzas internas en
    ``u = 0`` (``LinearizationBase.initial_element_forces``): sin ellas su
    rigidez geométrica es nula y ``K_0`` es semidefinida por construcción
    (revisión del diff de B-ii, hallazgo 3: contarla costaba un 6–11 % del
    integrador en modelos de cinemática no lineal sin pretensión)."""
    if base is None:
        return False
    if not base.virgin:
        return True
    return bool(base.initial_element_forces) and _has_nonlinear_kinematics(domain)


def warn_unstable_base(solver: str, base, K_red, T, domain, previous,
                       linear_algebra: str = "auto"):
    """Aviso (f) de los integradores lineales (decisión del usuario del
    2026-12-09, Diálogo de ``Quad4TL``, Q16 (f); texto aprobado el 2026-12-14,
    Diálogo de la spec ``NewmarkSolver``): si la rigidez de la base reducida
    tiene autovalores negativos, la etapa terminó en un equilibrio inestable
    y la respuesta lineal crecerá sin límite; se calcula igual. Cuenta sólo
    las bases de :func:`base_is_counted`. Se cuenta **antes** de factorizar
    ``A_eff`` (ADR 0045, ``tangent_inertia``), una vez por base,
    restricciones y motor; «no comprobado» o «indeterminado» van al registro
    informativo, no al aviso.

    Devuelve el recuento (``TangentInertia``) o ``None`` si no se cuenta: el
    integrador declara ``A_eff`` definida positiva sólo si no se contó (``K_b``
    semidefinida) o si se comprobó sin autovalores negativos (revisión del
    diff de B-ii, hallazgo 2; :func:`definite_base`)."""
    if not base_is_counted(base, domain):
        return None
    names = _stage_names.get()
    origin = None
    if names is not None and previous is not None:
        origin = names[1].get(id(previous))
    result, origin_name = _inertia_of_base(base, K_red, T, linear_algebra, origin)
    analysis = names[0] if names is not None else solver
    if result.negative:
        from solidum.math.solvers.model_checks import nonlinear_alternatives
        alt = nonlinear_alternatives("transient")
        tail = (f" Se calcula igual. Para seguir la respuesta real más allá de la "
                f"inestabilidad, use un integrador no lineal{f' ({alt})' if alt else ''}.")
        count = ("1 autovalor negativo" if result.negative == 1
                 else f"{result.negative} autovalores negativos")
        if base.virgin:
            # Base en u = 0 (sin etapa, o la de un estático lineal o un tramo
            # desde ella): la rigidez de la configuración inicial con las
            # fuerzas internas iniciales de los elementos. Texto propuesto por
            # el teórico (verificación de B-ii, hallazgo 1), pendiente de
            # confirmar por el usuario.
            _log.warning(
                f'El análisis "{analysis}" se linealiza en la configuración inicial (u = 0, con '
                f"las fuerzas internas iniciales del modelo), y esa rigidez tiene {count} (p. ej. "
                f"un elemento precomprimido por encima de su carga de pandeo): la respuesta "
                f"lineal crecerá sin límite en esas direcciones.{tail}")
        else:
            where = (f'del estado de la etapa "{origin_name}"' if origin_name
                     else "del estado del análisis de previous=")
            _log.warning(
                f'El análisis "{analysis}" parte {where}, y su rigidez tiene {count}: ese estado '
                f"es inestable (p. ej. una carga axial por encima de la de pandeo) y la respuesta "
                f"lineal crecerá sin límite en esas direcciones.{tail}")
    elif result.negative == 0:
        _log.info("  Rigidez de la base sin autovalores negativos (comprobado, ADR 0045).")
    else:
        if result.indeterminate:
            why = ("un autovalor no se distingue de cero (rigidez singular o casi singular, "
                   "p. ej. con un cable flojo)")
        elif result.out_of_memory:
            why = f"memoria agotada {result.out_of_memory}"
        else:
            why = result.reason or "sin motivo registrado"
        _log.info(f"  No se comprobó si la rigidez de la base tiene autovalores negativos: {why}.")
    return result


def definite_base(inertia) -> bool:
    """¿Es definida positiva la matriz efectiva ``M + γΔt·C + βΔt²·K_b`` de un
    integrador lineal? Sí si la base no se contó (``K_b`` semidefinida, ver
    :func:`base_is_counted`) o si se comprobó sin autovalores negativos; si
    tiene alguno o no se pudo comprobar, no: con ``Δt`` grande deja de serlo
    (columna a 1.2·P_cr, *medido* por el arquitecto), y el despachador
    elegiría Cholesky (revisión del diff de B-ii, hallazgo 2)."""
    return inertia is None or inertia.negative == 0


def resolve_linearization_base(assembler, previous, solver: str, *, kind: str | None = None):
    """Base del análisis de rigidez fija ``solver`` que continúa ``previous``
    (o ninguno), según la regla única del ADR 0048 punto 1:

    - sin ``previous``: la base virgen en ``u = 0``; si el modelo ya tiene
      historia confirmada, error (Q16 (c));
    - ``previous`` de rigidez fija (lleva ``linearization``): su misma base,
      con el aviso (e1) si era un estático lineal con carga o desplazamientos
      impuestos; también un tramo de un integrador lineal sobre una etapa no
      lineal, que otro integrador lineal continúa en el tiempo (la misma
      rama, ADR 0048 punto 8);
    - ``previous`` no lineal: la captura en sus desplazamientos con el estado
      confirmado.

    Devuelve ``None`` en un modelo sólo térmico (conducción estacionaria).
    """
    domain = assembler.domain
    if not _has_mechanical_elements(domain):
        return None
    history = getattr(domain, "committed_history", False)
    if previous is None:
        if history:
            raise _committed_history_error(solver)  # clase C: llamada fuera de orden de un guion (otro análisis sobre el mismo ensamblador sin previous); el YAML pasa siempre la etapa anterior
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
                raise ValueError(  # clase C: previous sobre una base caducada, llamada fuera de orden de un guion; las etapas del YAML continúan siempre la anterior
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
    from solidum.results import SolveResult, TransientResult
    from solidum.math.solvers._shared import follower_base_error
    # Base capturada con presión seguidora (ADR 0047, punto 6 (d); N1): su
    # rigidez de carga K_load es el paso 4. Condición propia de la captura,
    # independiente de la declaración del solver.
    if (is_follower_load(getattr(previous, "F_applied", None))
            or is_follower_load(getattr(previous, "F_constant", None))):
        raise follower_base_error(solver)
    if isinstance(previous, SolveResult):
        U = previous.U
    elif isinstance(previous, TransientResult):
        U = previous.u_history[:, -1]
    else:
        raise TypeError(f"{solver}: no se puede linealizar sobre un {type(previous).__name__}.")  # clase C: tipo de previous; las etapas del YAML lo comprueban antes (UnsupportedStageError)
    return assembler.capture_base(U, source=solver,
                                  equivalent_loads=getattr(previous, "equivalent_loads", None))


def start_analysis(solver, assembler, previous=None, *, kind: str | None = None):
    """Arranque común de los solvers (ADR 0048 punto 3). Un análisis que no es
    de rigidez fija retira la base instalada antes de su primer ensamblaje y
    devuelve ``None``; uno de rigidez fija devuelve su base
    (:func:`resolve_linearization_base`), instalada."""
    from solidum.math.solvers._shared import fixed_stiffness
    name = type(solver).__name__
    if not fixed_stiffness(solver):
        assembler.begin_analysis(None, by=name)
        return None
    base = resolve_linearization_base(assembler, previous, name, kind=kind)
    if base is not None:
        # Como el ensamblaje de antes: la rigidez del análisis queda a la vista.
        # Es la matriz de la base, no una copia (los análisis que continúan
        # éste la comparten): no debe modificarse en sitio.
        assembler.K_global = base.K
    return base
