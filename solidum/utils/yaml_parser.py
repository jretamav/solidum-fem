# solidum_fem/solidum/utils/yaml_parser.py
import math
import re
import yaml
import os
import numpy as np
from dataclasses import dataclass
from solidum.core.dof_names import MECHANICAL as _MECHANICAL_DOFS
from solidum.core.dof_names import MECHANICAL_FIELD, element_fields
from solidum.core.dof_names import TEMPERATURE as _TEMPERATURE_DOF
from collections.abc import Hashable
from solidum.core.domain import Domain, coordinates_problem
from solidum.core.errors import (FailedReference, InvalidParameterError, ModelInputError,
                                 try_build)
from solidum.core.element import Element
from solidum.core.load_vector import has_load
from solidum.core.solver import AnalysisContext, analysis_kind, prescribed_pairs, slave_pairs
from solidum.core.parameters import (Positive, ScalarSpec, accepted_arguments,
                                     check_arguments, check_value, float_array, integer_id,
                                     required_argument)
from solidum.autodiscover import initialize as _ensure_registries_initialized
from solidum.logging import get_logger
from solidum.math.assembly import _constraint_cycles, body_vector_problem
from solidum.math.solvers._shared import stage_place
from solidum.user import available_user_modules, load_user_module
from solidum.utils.node_selection import (COORD_KEYS, COORD_LOCS, dof_targets, nodes_by_coord,
                                          nodes_by_group, nodes_by_id,
                                          prescribed_value_decisions, split_id_problem,
                                          split_problem)
from solidum.registry import (
    ConstraintRegistry,
    ElementRegistry,
    QuadratureRegistry,
    Registry,
    SolverRegistry,
)

_log = get_logger("parsers.yaml")

# Idempotente: garantiza que los registries estén poblados aunque se importe
# este módulo sin pasar por `solidum/__init__.py` (p. ej., en tests aislados).
_ensure_registries_initialized()


# PyYAML usa la spec YAML 1.1, que exige signo explícito en el exponente
# (`2.0e+9` sí, `2.0e9` no — se interpreta como string). Registramos el
# regex de floats de YAML 1.2 sobre SafeLoader para aceptar ambos.
_FLOAT_RESOLVER = re.compile(
    r"""^(?:
         [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9][0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN)
        )$""",
    re.VERBOSE,
)


class _DuplicateKeyError(yaml.constructor.ConstructorError):
    """Una clave escrita dos veces en el mismo mapa (ADR 0049, paso 6b-iii)."""

    def __init__(self, key, first_mark, second_mark, first_key=None):
        super().__init__(None, None, f"clave repetida {key!r}", second_mark)
        self.key = key
        self.first_mark = first_mark
        self.first_key = key if first_key is None else first_key


class _SolidumLoader(yaml.SafeLoader):
    """``SafeLoader`` con floats YAML 1.2 y sin claves repetidas. Subclase
    propia para no mutar el ``SafeLoader`` global de PyYAML, que compartiría
    cualquier otra librería del proceso host (auditoría 2026-09-22)."""

    def flatten_mapping(self, node):
        """YAML 1.2 exige claves únicas en un mapa; PyYAML conserva en silencio
        la última de dos iguales (ADR 0049, paso 6b-iii). Se comparan las
        claves escritas en el mapa, por su valor construido, en la primera
        llamada para ese nodo, antes de que la fusión ``<<`` lo modifique: las
        que trae una fusión se pueden redefinir (YAML 1.1). La primera llamada
        no siempre es la de su propia construcción: un mapa con ancla que otro
        fusiona se aplana en su sitio al fusionarlo, antes de construirse
        (revisión del diff del paso 6b-iii-a, AB3). Dos fusiones ``<<`` en el
        mismo mapa también son una clave repetida: PyYAML descarta la primera
        sin avisar; varias se fusionan con una sola, ``<<: [*a, *b]`` (paso
        6b-iii-b)."""
        checked = self.__dict__.setdefault('_checked_maps', set())
        if id(node) not in checked:
            checked.add(id(node))
            seen = {}
            merge = None
            for key_node, _ in node.value:
                if key_node.tag == 'tag:yaml.org,2002:merge':
                    if merge is not None:
                        raise _DuplicateKeyError(key_node.value, merge, key_node.start_mark)
                    merge = key_node.start_mark
                    continue
                key = self.construct_object(key_node, deep=True)
                # La clave como está escrita: ``true`` y ``1``, no ``True`` y
                # ``1.0`` (revisión del diff del paso 6b-iii-a, AB6f).
                shown = key_node.value if isinstance(key_node, yaml.ScalarNode) else key
                try:
                    first, first_shown = seen.setdefault(key, (key_node.start_mark, shown))
                except TypeError:  # captura: clave no hashable; la rechaza PyYAML con su texto
                    continue
                if first is not key_node.start_mark:
                    raise _DuplicateKeyError(shown, first, key_node.start_mark, first_shown)
        super().flatten_mapping(node)


_SolidumLoader.add_implicit_resolver(
    'tag:yaml.org,2002:float', _FLOAT_RESOLVER, list('-+0123456789.')
)


class YamlValidationError(ModelInputError):
    """Error de validación del archivo YAML de entrada.

    Acumula todos los problemas encontrados y los presenta juntos
    para que el usuario pueda corregirlos en una sola pasada. Lleva la
    marca de entrada (``ModelInputError``, ADR 0049 punto 2) y no es
    ``ValueError``: si lo fuera, los ``except ValueError`` del lector la
    atraparían y aplanarían.
    """
    def __init__(self, errors: list):
        self.errors = errors
        lines = [f"  [{i+1}] {e}" for i, e in enumerate(errors)]
        super().__init__("\n\nEl archivo YAML contiene los siguientes errores:\n" + "\n".join(lines))

    @property
    def problems(self) -> list[str]:
        return list(self.errors)


#: Un número escrito entre comillas (``'1.5e3'``): un texto, no un número.
_QUOTED_NUMBER = re.compile(r"\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?\s*")


class ModelFileNotFoundError(YamlValidationError, FileNotFoundError):
    """El archivo del modelo no existe (ADR 0049, punto 10): un error del
    dato, con la marca de entrada (código 2). Conserva ``FileNotFoundError``
    (con ``errno`` y ``filename``) para los guiones que la capturan."""

    # El texto es el de la marca, no el de ``OSError`` ("[Errno 2] …").
    __str__ = BaseException.__str__

    def __init__(self, path):
        import errno
        name = os.fspath(path)
        YamlValidationError.__init__(self, [f"no existe el archivo del modelo '{name}'."])
        self.errno = errno.ENOENT
        self.strerror = os.strerror(errno.ENOENT)
        self.filename = name


def read_yaml_file(path) -> object:
    """Lee y carga el YAML de ``path`` con el cargador de Solidum. Un archivo
    que no existe, que no se puede leer, que no está en UTF-8 o que no es un
    YAML válido es un error del dato (ADR 0049, punto 10), con la línea y la
    columna donde está el problema."""
    name = os.path.basename(os.fspath(path))
    try:
        with open(path, 'rb') as f:
            raw = f.read()
    except FileNotFoundError:
        raise ModelFileNotFoundError(path) from None
    except OSError as exc:  # captura: un directorio o sin permiso de lectura: dato inválido
        raise YamlValidationError([f"{name}: no se puede leer el archivo ({exc.strerror})."]) from None
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        line = raw.count(b'\n', 0, exc.start) + 1
        raise YamlValidationError([
            f"{name}, línea {line}: el archivo no está en UTF-8 (byte {raw[exc.start]:#04x} "
            f"no válido); guárdelo con la codificación UTF-8."]) from None
    try:
        return yaml.load(text, Loader=_SolidumLoader)
    except _DuplicateKeyError as exc:
        mark = exc.problem_mark
        raise YamlValidationError([
            f"{name}, línea {mark.line + 1}, columna {mark.column + 1}: la clave "
            f"'{exc.key}' está repetida en el mismo bloque (la primera"
            f"{'' if exc.first_key == exc.key else f', {exc.first_key!r}'}, en la línea "
            f"{exc.first_mark.line + 1}). Solidum no admite claves repetidas: "
            f"se tomaría sólo una de las dos sin avisar."
            f"{' Para fusionar varios bloques, una sola clave con la lista: <<: [*a, *b].' if exc.key == '<<' else ''}"]) from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, 'problem_mark', None)
        where = f"{name}, línea {mark.line + 1}, columna {mark.column + 1}" if mark else name
        problem = getattr(exc, 'problem', None) or str(exc).splitlines()[0]
        context = getattr(exc, 'context', None)
        extra = f" ({context})" if context else ""
        raise YamlValidationError([f"{where}: no es un YAML válido: {problem}{extra}."]) from None


from solidum.core.element import BATCH_FORMULATIONS, TOTAL_LAGRANGIAN  # noqa: E402

#: Cinemáticas de la opción de malla ``kinematics`` (ADR 0046 punto 1): las
#: formulaciones del camino por lotes.
MESH_KINEMATICS = BATCH_FORMULATIONS


def total_lagrangian_variant(name: str) -> str | None:
    """Elemento que la opción de malla ``kinematics: total_lagrangian`` pone
    en lugar de ``name`` (ADR 0046 punto 1):

    - la variante de Lagrangiano total de un sólido (``Quad4`` → ``Quad4TL``):
      la subclase registrada que declara ``BATCH_FORMULATION =
      "total_lagrangian"`` y hereda directamente de él, no una tabla de
      nombres;
    - ``name`` si ya es geométricamente no lineal (una variante TL, un
      corrotacional) o no tiene grados de libertad mecánicos (térmicos);
    - ``None`` si es un elemento mecánico de pequeños desplazamientos sin
      variante (barras, marcos): dejarlo como está mezclaría en silencio una
      parte del modelo en desplazamientos pequeños, y la opción lo rechaza
      (spec ``Quad4TL`` Q14; mensaje en :func:`missing_total_lagrangian`)."""
    cls = ElementRegistry.get(name)
    if cls.GEOMETRICALLY_NONLINEAR or MECHANICAL_FIELD not in element_fields(cls):
        return name
    found = [n for n in ElementRegistry.names()
             if (k := ElementRegistry.get(n)).BATCH_FORMULATION == TOTAL_LAGRANGIAN
             and cls in k.__bases__]
    if len(found) > 1:
        raise ValueError(f"{name}: más de una variante de Lagrangiano total registrada {found}.")  # clase C: dos clases registradas como variante TL de un mismo sólido (error de los componentes)
    return found[0] if found else None


def large_displacement_alternatives(name: str) -> list[str]:
    """Elementos registrados geométricamente no lineales cuya linealización
    en ``u = 0`` es ``name`` (``LINEARIZATION``): ``Truss2D`` →
    ``["Truss2DCorot"]``."""
    return sorted(n for n in ElementRegistry.names()
                  if ElementRegistry.get(n).LINEARIZATION == name)


def missing_total_lagrangian(name: str, *, mesh_level: bool) -> str:
    """Mensaje de un elemento sin variante bajo ``kinematics:
    total_lagrangian`` (spec ``Quad4TL`` Q14): qué pasaría y cómo resolverlo,
    con las claves del nivel donde se declaró (la malla entera o un grupo)."""
    element_key, kinematics_key, where = (
        ("mesh_element", "mesh_kinematics", "") if mesh_level
        else ("element", "kinematics", " en este grupo"))
    alternatives = large_displacement_alternatives(name)
    if alternatives:
        use = " o ".join(f"{element_key}: {a}" for a in alternatives)
        return (f"'{name}' no tiene variante de Lagrangiano total: con kinematics: "
                f"total_lagrangian quedaría en desplazamientos pequeños. Para desplazamientos "
                f"grandes use {use} (corrotacional){where}; para desplazamientos pequeños, "
                f"declare {kinematics_key}: small_strain{where}.")
    return (f"'{name}' no tiene versión de desplazamientos grandes en Solidum (ni Lagrangiano "
            f"total ni corrotacional): con kinematics: total_lagrangian quedaría en "
            f"desplazamientos pequeños. Para analizarlo en desplazamientos pequeños, declare "
            f"{kinematics_key}: small_strain{where}.")


#: Lo que el lector pone en la llamada al constructor de un elemento: no
#: falta ni se comprueba al leer (ADR 0049, paso 3b).
_ELEMENT_SUPPLIED = frozenset({'element_id', 'nodes'})
#: Claves de un bloque de solver que el lector trata aparte (``convergence``
#: se materializa; las otras las pone él).
_SOLVER_SUPPLIED = frozenset({'convergence', 'assembler', 'F_amplitude', 'F_func'})
#: Claves de un nodo del bloque ``nodes``.
_NODE_KEYS = ('id', 'coords')
#: Un número positivo y finito (``mesh_thickness``, ``thickness`` de una receta).
_POSITIVE_NUMBER = ScalarSpec(frozenset({float}), False, (Positive,))


def recipe_element(element, kinematics, *, mesh_level: bool) -> tuple:
    """``(elemento que se construye, clave del problema, texto)`` de una receta
    de malla con ``element`` y ``kinematics`` (las declaradas o las de la
    malla): la regla única del lector al leer y al mallar (revisión del diff
    del paso 3b, I7). Comprueba la cinemática, que el elemento esté
    registrado y no sea de interfaz, y traduce a la variante de Lagrangiano
    total (``Quad4`` → ``Quad4TL``; ADR 0046 punto 1). Sin problema, la
    clave y el texto son ``None``; sin elemento (el de cada celda de Gmsh), el
    nombre es ``None``. ``mesh_level``: la receta es la de toda la malla (el
    texto nombra ``mesh_element``/``mesh_kinematics``)."""
    if kinematics is not None and (not isinstance(kinematics, str)
                                   or kinematics not in MESH_KINEMATICS):
        return None, 'kinematics', (f"kinematics={kinematics!r}; se admite "
                                    f"{' o '.join(repr(k) for k in MESH_KINEMATICS)}.")
    if element is None:
        return None, None, None
    if not ElementRegistry.has(element):
        return None, 'element', (f"tipo de elemento desconocido {element!r}. Disponibles: "
                                 f"{ElementRegistry.names()}.")
    from solidum.core.point_quantity import JUMP, point_quantity
    if point_quantity(ElementRegistry.get(element)).kind == JUMP:
        return None, 'element', (f"'{element}' es un elemento de interfaz: lo crea el bloque "
                                 f"'interfaces' (pair o split) entre lados de los sólidos, no un "
                                 f"grupo de la malla.")
    if kinematics == TOTAL_LAGRANGIAN:
        variant = total_lagrangian_variant(element)
        if variant is None:
            return None, 'element', missing_total_lagrangian(element, mesh_level=mesh_level)
        element = variant
    return element, None, None


def _normalize_id(container, key, label: str) -> str | None:
    """Comprueba ``container[key]`` con la regla única del id
    (:func:`~solidum.core.parameters.integer_id`) y, si vale, lo deja
    normalizado **en el sitio** (``1.0`` → ``1``, decisión del usuario H12).
    Devuelve el texto del problema, con ``label`` delante (``nodes[0]: 'id'``),
    o ``None``."""
    value, problem = integer_id(container[key])
    if problem:
        return f"{label} {problem}."
    container[key] = value
    return None


def _scalar_problem(value, spec: ScalarSpec) -> str | None:
    """Texto de :func:`~solidum.core.parameters.check_value` (sin el
    nombre), o ``None`` si el valor vale."""
    verdict = check_value(spec, value, False)
    return verdict + "." if isinstance(verdict, str) else None


def _yaml_number(value: float) -> str:
    """Un número no finito como se escribe en YAML."""
    if value != value:
        return ".nan"
    return ".inf" if value > 0 else "-.inf"


def _non_finite_numbers(obj, path: str, out: list, seen: set | None = None) -> None:
    """Todo número no finito del árbol ``obj``, con su ruta
    (``nodes[0].coords[1]: .nan no es un número finito.``; ADR 0049, paso
    3b). Es la primera comprobación de la lectura: con un número no finito
    en el archivo, sólo se informan éstos (una regla, un texto, sin repetir
    el aviso de cada comprobación de tipo). Las expresiones son textos
    (paso 5). Un contenedor compartido por alias de YAML (``&a`` / ``*a``)
    se recorre una sola vez, también si se contiene a sí mismo (revisión del
    diff del paso 3b, I3)."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return
    if isinstance(obj, (dict, list)):
        seen.add(id(obj))
    if isinstance(obj, dict):
        items = ((f"{path}.{k}" if path else str(k), v) for k, v in obj.items())
    elif isinstance(obj, list):
        items = ((f"{path}[{i}]", v) for i, v in enumerate(obj))
    else:
        return
    for where, value in items:
        if isinstance(value, (dict, list)):
            _non_finite_numbers(value, where, out, seen)
        elif isinstance(value, float) and not math.isfinite(value):
            out.append(f"{where}: {_yaml_number(value)} no es un número finito.")


@dataclass(frozen=True)
class Analysis:
    """Un análisis del archivo para la fase (vi) (``YamlParser._analyses``):
    su lugar en los mensajes (``solver`` o ``stages[i] ('nombre')``), el
    bloque ``solver`` del YAML, el lector de sus cargas y su plan. Con
    nombre, como :class:`StagePlan` (revisión del diff del paso 5b-ii, Y6)."""
    place: str
    config: dict
    parser: "YamlParser"
    plan: "StagePlan"


@dataclass(frozen=True)
class StagePlan:
    """Lo que ``YamlParser.stage_plan`` sabe de una etapa sin construir su
    solver (ADR 0048 punto 8): la clase del solver, su ``PIPELINE_KIND``, si
    es una perturbación (no cambia el estado) y el índice de la etapa cuyo
    resultado continúa (``None`` en la primera). Se lee por atributos y se
    construye por nombre: un dato nuevo no rompe a quien lo lee (revisión
    del diff de B-ii, hallazgo 11; ADR 0049, paso 5b)."""
    cls: type
    kind: str
    perturbation: bool
    continues: int | None


def stage_plan_of(stages) -> list:
    """Plan de las etapas ``stages`` (diccionarios con ``solver``; los del
    YAML, también sin leer el modelo, como en ``solidum-post``): por etapa,
    ``(clase del solver, PIPELINE_KIND, perturbación, continúa)``, sin
    construir el solver (ADR 0048 punto 8).

    - **Perturbación**: un análisis estático de rigidez fija (hoy,
      ``LinearSolver``; la regla única ``static_perturbation``) después de
      una etapa que cambió el estado (ADR 0031), o un integrador lineal en el tiempo
      sobre una etapa no lineal o que continúa un tramo de ésos (Q16 (b):
      una perturbación en el tiempo). No cambian el estado; las modal,
      armónica y espectral tampoco.
    - **Continúa**: el índice de la etapa cuyo resultado continúa (su
      ``previous``), o ``None`` en la primera. Es la última que cambió el
      estado (la base), salvo un integrador lineal tras un tramo de
      perturbación en el tiempo, que continúa ese tramo (la misma rama,
      p. ej. para cambiar el paso). El último tramo se olvida cuando una
      etapa cambia el estado: en ``[no lineal, lineal t, no lineal,
      lineal t]`` el segundo tramo es una rama nueva de la tercera etapa
      (revisión del plan del paso B, hallazgo 10).

    Estados: virgen, base de rigidez fija (un estático lineal o un
    integrador lineal que no es perturbación) y no lineal."""
    from solidum.math.solvers._shared import static_perturbation
    from solidum.math.solvers.model_checks import solver_fixed_stiffness
    plan = []
    has_state = False       # alguna etapa cambió el estado
    nonlinear = False       # la última que lo cambió es no lineal
    base = None             # índice de la última que cambió el estado
    branch = None           # último tramo de perturbación en el tiempo
    for i, st in enumerate(stages or []):
        solver_cfg = st.get('solver') or {}
        cls = SolverRegistry.get(solver_cfg.get('type', 'LinearSolver'))
        kind = getattr(cls, 'PIPELINE_KIND', 'static')
        fixed = solver_fixed_stiffness(cls, solver_cfg)
        if kind == 'static':
            perturbation = static_perturbation(cls, has_state, solver_cfg)
            continues = base
        elif kind == 'transient' and fixed and branch is not None:
            perturbation, continues = True, branch
        elif kind == 'transient' and fixed and nonlinear:
            perturbation, continues = True, base
        else:
            perturbation, continues = False, base
        plan.append(StagePlan(cls=cls, kind=kind, perturbation=perturbation, continues=continues))
        if kind == 'transient' and perturbation:
            branch = i
        elif analysis_kind(kind, cls.__name__).changes_state and not perturbation:
            has_state, base, branch = True, i, None
            # Una etapa térmica no es base de una perturbación mecánica.
            nonlinear = not analysis_kind(kind).thermal and not fixed
    return plan


def stage_name(stage: dict, index: int) -> str:
    """Nombre de la etapa ``index`` (desde 0) del YAML: el declarado o, sin
    él, ``etapa <n>``."""
    return str(stage.get('name', f"etapa {index + 1}"))


def _branch_indices(plan) -> list:
    """Índices de las etapas del plan que escriben su salida en archivos
    propios (:meth:`YamlParser.branch_stages`)."""
    return [i for i, p in enumerate(plan)
            if p.perturbation and analysis_kind(p.kind).steps and not analysis_kind(p.kind).thermal]


def branch_stage_kinds(stages) -> dict:
    """``{nombre de la etapa: es estática}`` de las perturbaciones de
    ``stages`` (las etapas del YAML) que escriben su salida en archivos
    propios (:meth:`YamlParser.branch_stages`): lo que comprueban las
    figuras que nombran una etapa, al leer el modelo y en ``solidum-post``."""
    plan = stage_plan_of(stages)
    return {stage_name(stages[i], i): plan[i].kind == 'static' for i in _branch_indices(plan)}



def solver_kwargs(solver_cls, cfg: dict) -> tuple[dict, list[str]]:
    """La parte **pura** de construir el solver de un bloque ``solver`` del
    YAML (ADR 0049, punto 6): los argumentos del dato, con el bloque
    ``convergence`` convertido en ``ConvergenceCriterion`` si el constructor
    lo acepta; sin cargas y sin tocar el modelo. Devuelve ``(kwargs,
    notas)``: las notas (``convergence`` que no aplica) las avisa una sola
    vez quien construye el solver para calcular, no quien sólo lo valida
    (revisión del plan del paso 4, K13)."""
    kwargs = {k: v for k, v in cfg.items() if k != 'type'}
    notes = []
    # Bloque `convergence:` (ADR 0007). Se materializa como
    # ConvergenceCriterion si el constructor del solver lo acepta; si no
    # (solvers lineales, modal, armónico, espectral) se descarta CON AVISO.
    if 'convergence' in kwargs:
        from solidum.math.convergence import make_convergence_from_config
        accepted, _var_kw = accepted_arguments(solver_cls)
        block = kwargs.pop('convergence')
        if 'convergence' in accepted:
            kwargs['convergence'] = make_convergence_from_config(block)
        else:
            notes.append(f"solver: el bloque 'convergence' no aplica a {solver_cls.__name__} "
                         f"(sin Newton interno); se ignora.")
    return kwargs, notes

class YamlParser:
    """Lector automatizado de modelos estructurales desde archivos YAML."""

    # Bloques del YAML que seleccionan nodos (ADR 0049, punto 8): bloque → tipo
    # de selector. El orden de cada tabla es el de aplicación, del que depende
    # la suma de las cargas y de las masas (resultados bit a bit): apoyos y
    # cargas, por nodo, por coordenada y por grupo; masas, por nodo, por grupo
    # y por coordenada.
    _BC_BLOCKS = {'boundary_conditions': 'id', 'boundary_conditions_by_node': 'id',
                  'boundary_conditions_by_coord': 'coord',
                  'boundary_conditions_by_group': 'group'}
    _POINT_LOAD_BLOCKS = {'point_loads': 'id', 'point_loads_by_node': 'id',
                          'point_loads_by_coord': 'coord', 'point_loads_by_group': 'group'}
    _NODAL_MASS_BLOCKS = {'nodal_masses': 'id', 'nodal_masses_by_group': 'group',
                          'nodal_masses_by_coord': 'coord'}
    _NODE_BLOCKS = {**_BC_BLOCKS, **_POINT_LOAD_BLOCKS, **_NODAL_MASS_BLOCKS}
    # Claves de selector de cada tipo; las demás claves de una entrada son
    # grados de libertad.
    _SELECTOR_KEYS = {'id': ('node_id',), 'coord': COORD_KEYS, 'group': ('group_name',)}
    # Toda clave de selector de nodos del archivo (también las de la historia):
    # en una entrada de otro tipo es un error, no un grado de libertad
    # (revisión del plan del paso 5, T11).
    _ANY_SELECTOR_KEY = frozenset({'node_id', 'node', 'nodes', 'group_name', 'group', 'at',
                                   *COORD_KEYS})
    _SELECTOR_FORM = {
        'id': "{node_id: <id>, <dof>: <valor>}",
        'coord': "{loc: x_min, <dof>: <valor>} o {coord: x, val: <valor>, <dof>: <valor>}",
        'group': "{group_name: <grupo>, <dof>: <valor>}",
    }
    # Secciones de primer nivel propias del lector. Las de las familias de
    # material las declara cada registro (``Registry.YAML_SECTION``).
    _TOP_LEVEL_KEYS = frozenset({
        'nodes', 'elements', 'mesh', 'mesh_element', 'mesh_material', 'mesh_thickness',
        'mesh_quadrature', 'mesh_kinematics', 'mesh_physical_groups',
        *_NODE_BLOCKS, 'linear_constraints', 'body_force', 'gravity',
        'tractions', 'tractions_by_group', 'line_loads',
        'thermal_loads', 'solver', 'output', 'user_modules', 'stages', 'constraints',
        'interfaces',
    })
    # Cargas distribuidas mecánicas: las que dan cargas equivalentes en los
    # marcos (ADR 0027) y, las de línea y de cuerpo, carga a lo largo de los
    # elementos de línea (ADR 0044). Una sola declaración.
    _DISTRIBUTED_LOAD_KEYS = ('body_force', 'gravity', 'tractions', 'tractions_by_group',
                              'line_loads')
    # Bloques de carga: los del nivel raíz y los de ``loads`` de cada etapa.
    _LOAD_KEYS = frozenset({*_POINT_LOAD_BLOCKS, *_DISTRIBUTED_LOAD_KEYS, 'thermal_loads'})
    # Bloques de apoyos y desplazamientos impuestos: los del nivel raíz y los
    # de cada etapa estática (ADR 0026 §7), de la tabla de los selectores.
    _BC_KEYS = tuple(_BC_BLOCKS)
    # Claves de una etapa (``stages``, ADR 0026 y 0029).
    _STAGE_KEYS = frozenset({'name', 'loads', 'solver', *_BC_KEYS})
    # Niveles que admite ``output.log_level`` (política del ADR 0025).
    _LOG_LEVELS = ('DEBUG', 'INFO', 'WARNING', 'ERROR')
    # Sub-bloques de ``thermal_loads``.
    _THERMAL_LOAD_KEYS = frozenset({'body_source', 'boundary_flux', 'boundary_flux_by_group'})

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.domain = Domain()
        # Objetos de cada familia de material, por sección YAML y por id
        # (ADR 0020, P2). ``parser.materials``, ``parser.thermal_materials``…
        # los devuelve ``__getattr__``.
        self.family_objects = {f.YAML_SECTION: {} for f in Registry.families()}
        self.thermal_body_sources = []  # Etapa 8 — fuente volumétrica Q
        self.thermal_boundary_fluxes = []  # Etapa 8 — flujo prescrito q̄
        self.solver_config = {}
        # Cargas puntuales resueltas al leer (ADR 0049, punto 8): ternas
        # ``(nodo, dof, valor)`` en el orden en que se suman (nodos, no
        # índices: la numeración de los grados de libertad es posterior).
        self.point_load_targets = []
        self.body_force = None  # np.ndarray (2,) o (3,), campo b(x) o None
        self.gravity = None     # np.ndarray (2,) o (3,) o None (ADR 0008)
        # Cargas distribuidas resueltas tras construir la malla (ADR 0023):
        # tracciones y presiones, fuentes y flujos térmicos.
        self.surface_loads = []
        # Cargas por unidad de longitud de barras y marcos (ADR 0044):
        # [(elemento, q, local, projected)].
        self.line_loads = []
        self._stage_parsers = None
        self._stage_prescribed = {}     # apoyos resueltos de cada etapa (fase v)
        self._stage_bc_targets = {}     # sus ternas (nodo, dof, valor), en orden
        self.thermal_source_loads = []
        self.thermal_flux_loads = []
        self.output_config = {}
        # Lugar de las cargas de este lector en los mensajes: vacío en el
        # nivel raíz; ``stages[i] ('nombre').loads.`` en el de una etapa.
        self.load_prefix = ""

    def __getattr__(self, name: str):
        objects = self.__dict__.get('family_objects')
        if objects is not None and name in objects:
            return objects[name]
        raise AttributeError(f"{type(self).__name__!r} no tiene el atributo {name!r}")

    def _get_quadrature(self, rule: str) -> tuple:
        """Convierte un string del YAML a una regla de cuadratura inyectable."""
        if rule == "1x1":
            _log.warning("Integración reducida (1x1) seleccionada. Cuidado con modos de energía nula (hourglass).")

        return QuadratureRegistry.get(rule)

    def parse(self) -> Domain:
        _log.info(f"Leyendo modelo desde: {self.filepath} ...")
        data = read_yaml_file(self.filepath)

        if not isinstance(data, dict) or not data:
            raise YamlValidationError(["El archivo YAML está vacío o no tiene formato de mapa clave-valor."])

        # Los registros sólo ven el programa principal y los módulos de
        # usuario que declara el archivo (ADR 0020, P4): lo que otro modelo
        # cargó antes en la sesión no cambia lo que este archivo admite.
        self._user_modules = self.declared_user_modules(data)
        with Registry.user_module_scope(self._user_modules):
            # Las secciones de familia del lector (``parser.materials``…),
            # también las de un módulo, sólo las de lo que ve el archivo.
            self.family_objects = {f.YAML_SECTION: {} for f in Registry.families()}
            for _phase, methods in self.READ_PHASES:
                for name in methods:
                    getattr(self, name)(data)
        return self.domain

    #: Fases de la lectura (ADR 0049, punto 3), como dato: los métodos de
    #: cada una, en orden. Cada método acumula sus errores y lanza al final
    #: un :class:`YamlValidationError` (barrera por método): la lectura se
    #: detiene en el primero que falla, y lo que referencia a un objeto
    #: fallido no añade errores en cadena. De aquí salen también las raíces
    #: de la guarda de los errores del lector y el alcance del barrido de
    #: mutaciones (``tests/test_reader_errors_are_marked.py``).
    READ_PHASES = (
        ("forma y datos", ("_read_form",)),
        ("familias", ("_parse_families",)),
        ("malla", ("_parse_nodes", "_parse_mesh_or_elements", "_check_reference_geometry")),
        ("interfaces y restricciones", ("_parse_interfaces", "_parse_constraints",
                                        "_check_kinematic_compatibility")),
        ("selectores, cargas, etapas y salida", (
            "_parse_node_selectors", "_parse_linear_constraints", "_parse_thermal_loads_config",
            "_parse_body_force", "_parse_distributed_loads", "_parse_stages_and_output")),
    )

    def _read_form(self, data: dict) -> None:
        """Fase (i): forma y datos del archivo, sin construir nada."""
        # Los módulos de usuario se cargan antes de validar: aportan tipos de
        # elemento, materiales y secciones que la validación debe conocer.
        errors = self._load_user_modules(data)
        if errors:
            raise YamlValidationError(errors)
        # Números no finitos en todo el árbol, con su ruta (ADR 0049, paso 3b).
        errors = []
        _non_finite_numbers(data, "", errors)
        if errors:
            raise YamlValidationError(errors)
        errors = self._validate(data)
        if errors:
            raise YamlValidationError(errors)

    #: Fase (vi) de la lectura (ADR 0049, puntos 3, 6 y 7): lo que necesita el
    #: modelo numerado y su ensamblador, que ``load_yaml`` crea después de
    #: :meth:`parse`. Mismo formato que ``READ_PHASES``, pero cada método
    #: recibe el ensamblador; lo recorre :meth:`check_model`, con la misma
    #: barrera por método. No cambia el ensamblador ni el dominio (contrato de
    #: construcción de los solvers, punto 6).
    MODEL_PHASES = (
        ("solvers y plan de etapas", ("_check_solver_fields", "_check_solvers",
                                      "_check_stage_sequence", "_check_model_data")),
        ("cargas de las etapas siguientes", ("_check_stage_loads",)),
        ("salida", ("_check_output",)),
    )

    def check_model(self, assembler) -> None:
        """Fase (vi): comprueba, sin calcular nada, lo que se decide con el
        modelo y el plan de etapas (:attr:`MODEL_PHASES`). La llama
        :func:`solidum.load_yaml` tras crear el ensamblador; :meth:`parse`
        sola no la hace. Cada problema lleva su lugar en el archivo y todos
        juntos salen en un :class:`YamlValidationError` (código 2)."""
        if assembler.domain.total_dofs == 0 and assembler.domain.nodes:
            raise RuntimeError(  # clase C: precondición de la API (load_yaml numera antes de llamarla)
                "check_model necesita el dominio numerado (generate_equation_numbers) y su "
                "ensamblador: las comprobaciones con el modelo cuentan sus grados de libertad.")
        # Los solvers que construye _check_solvers, para las comprobaciones
        # siguientes de la misma fase (revisión del diff del paso 4b, M6).
        self._phase_solvers = {}
        try:
            with Registry.user_module_scope(self.__dict__.get('_user_modules', ())):
                for _phase, methods in self.MODEL_PHASES:
                    for name in methods:
                        getattr(self, name)(assembler)
        finally:
            self._phase_solvers = {}

    def _analyses(self) -> list:
        """El :class:`Analysis` (lugar, configuración, lector, plan) de cada análisis del
        archivo, en orden: el del nivel raíz (``solver``) o el de cada etapa
        (``stages[i] ('nombre')``); los problemas empiezan por el nombre del
        solver, como al calcular."""
        if self.stages is None:
            cfg = self.solver_config or {}
            cls = SolverRegistry.get(cfg.get('type', 'LinearSolver'))
            plan = StagePlan(cls=cls, kind=getattr(cls, 'PIPELINE_KIND', 'static'),
                             perturbation=False, continues=None)
            return [Analysis(place="solver", config=cfg, parser=self, plan=plan)]
        # Los lectores de las etapas los construyó la fase (v); la (vi) no
        # vuelve a leer cargas ni selectores.
        out = []
        for i, (stage, plan, sp) in enumerate(zip(self.stages, self.stage_plan(),
                                                  self._stage_parsers)):
            out.append(Analysis(place=stage_place(i, stage['name']), config=stage['solver'],
                                parser=sp, plan=plan))
        return out

    def _check_solver_fields(self, assembler) -> None:
        """El solver de cada análisis (el de la raíz o el de cada etapa)
        resuelve los campos del modelo (ADR 0049, D13), antes que nada del
        solver: un solver de otra física no se construye ni se comprueba
        con datos que no son los suyos. Con la función de la red al calcular
        (:func:`~solidum.core.solver.solver_field_problem`)."""
        from solidum.core.solver import solver_field_problem
        errors = []
        for analysis in self._analyses():
            problem = solver_field_problem(analysis.plan.cls, self.domain)
            if problem is not None:
                errors.append(f"{analysis.place}: {problem}")
        if errors:
            raise YamlValidationError(errors)

    def _check_solvers(self, assembler) -> None:
        """Construye el solver de cada análisis con sus datos, sólo para
        validarlo, y lo descarta (ADR 0049, punto 6): un parámetro inválido
        del solver de la etapa 3 sale al leer, no después de calcular las
        dos primeras. Las cargas del solver (``F_func``, ``F_amplitude``) no
        se derivan aquí: ensamblarlas cambia el ensamblador (H1). Los avisos
        del constructor salen al construirlo para calcular, una sola vez."""
        from solidum.logging import log_level
        from solidum.math.solvers._shared import fixed_stiffness, solver_fixed_stiffness
        errors = []
        with log_level('ERROR'):
            for i, analysis in enumerate(self._analyses()):
                short, cfg, plan = analysis.place, analysis.config, analysis.plan
                built, problems = try_build(short, solver_kwargs, plan.cls, cfg)
                errors.extend(problems)
                if built is None:
                    continue
                kwargs, _notes = built
                solver, problems = try_build(short, plan.cls, assembler=assembler, **kwargs)
                errors.extend(problems)
                if solver is not None:
                    self.__dict__.setdefault('_phase_solvers', {})[i] = solver
                # Clase = instancia (revisión del plan del paso 4, K6): el plan de
                # etapas decide la rigidez fija sin construir; si la instancia
                # dijera otra cosa, el plan estaría mal.
                if solver is not None and fixed_stiffness(solver) != solver_fixed_stiffness(
                        plan.cls, cfg):
                    raise RuntimeError(  # clase C: contrato del solver (FIXED_STIFFNESS de la clase y de la instancia, ADR 0048 punto 8)
                        f"{plan.cls.__name__}: la rigidez fija de la instancia no es la que "
                        f"decide su clase con las opciones del bloque {short}.")
        if errors:
            raise YamlValidationError(errors)

    def _check_stage_sequence(self, assembler) -> None:
        """Lo que se decide con el modelo y el plan de etapas, sin calcular
        (ADR 0049, punto 7, y D3), con las mismas funciones que la red al
        calcular y en su mismo orden: la etapa que su solver no admite
        (:func:`stage_continuation_problem`, :func:`stage_support_problem`),
        la perturbación de un modelo sólo térmico, el contacto y los elementos
        con estado propio en un análisis de rigidez fija, y la presión
        seguidora que un análisis no admite (textos E3–E5 del ADR 0047).

        El plan se amplía aquí, una vez, con lo que depende del modelo: la
        base de cada análisis de rigidez fija (virgen o capturada) y si el
        resultado de cada etapa lleva presión seguidora (en su carga aplicada
        o en la constante que arrastra)."""
        from solidum.math.solvers._shared import (
            follower_base_error, follower_new_load_error, follower_unsupported_error,
            solver_fixed_stiffness, solver_follower_mode,
            stage_continuation_problem, stage_support_problem,
        )
        from solidum.math.solvers.linearization import (
            _has_mechanical_elements, own_state_elements_problem,
        )
        from solidum.math.solvers.model_checks import unilateral_interfaces_problem
        from solidum.math.solvers.perturbation import thermal_perturbation_error
        domain = self.domain
        mechanical = _has_mechanical_elements(domain)
        errors = []
        fixed, base, follower = {}, {}, {}
        analyses = self._analyses()
        for i, analysis in enumerate(analyses):
            short, cfg, sp, plan = (analysis.place, analysis.config, analysis.parser,
                                    analysis.plan)
            cls, kind, perturbation, prev = plan.cls, plan.kind, plan.perturbation, plan.continues
            traits = analysis_kind(kind, cls.__name__)
            name = cls.__name__
            fixed[i] = solver_fixed_stiffness(cls, cfg)
            mode = solver_follower_mode(cls, cfg)
            # Presión seguidora en las cargas del análisis (ADR 0047): la
            # declarada en sus tracciones, sin ensamblarlas.
            own = any(load.follower for load in sp.surface_loads)
            carried = follower.get(prev, False)
            # Lo que la etapa deja a la siguiente: la carga aplicada de un
            # estático (que incluye la constante) o la constante de un
            # transitorio (ADR 0029).
            follower[i] = (own if kind == 'static' else False) or carried
            # Base de un análisis de rigidez fija (ADR 0048 punto 1): la
            # virgen sin etapa anterior, la de la anterior si también era de
            # rigidez fija, y la capturada sobre una no lineal.
            if not fixed[i] or not mechanical:
                base[i] = None
            elif prev is None:
                base[i] = 'virgin'
            elif fixed.get(prev):
                base[i] = base.get(prev)
            else:
                base[i] = 'captured'
            prev_kind = None if prev is None else analyses[prev].plan.kind

            problem = stage_continuation_problem(cls, prev_kind)
            if problem is not None:
                errors.append(f"{short}: {name}: {problem}")
                continue
            found = []
            if kind == 'static':
                if perturbation and not mechanical:
                    found.append(str(thermal_perturbation_error(name)))
                if mode is None and (own or carried):
                    found.append(str(follower_unsupported_error(name)))
                if perturbation:
                    found.append(unilateral_interfaces_problem(domain, name, 'static'))
                    if own and not fixed.get(prev):
                        found.append(str(follower_new_load_error(name)))
                elif prev is not None:
                    found.append(stage_support_problem(cls))
                elif fixed[i]:
                    found.append(unilateral_interfaces_problem(domain, name, 'static'))
            elif traits.in_time:
                # La condición inicial junto con una etapa que continúa la
                # comprueba el solver (``model_problems``, en la fase siguiente).
                # La constante que arrastra (``continue_from``) y la carga del
                # instante (``external_load``): un solo texto E3.
                if mode is None and (carried or own):
                    found.append(str(follower_unsupported_error(name)))
                if fixed[i] and not traits.thermal:
                    found.append(unilateral_interfaces_problem(domain, name, 'transient'))
            elif traits.linearized:
                # La amplitud del armónico son las cargas del archivo
                # (``_solver_loads``): con presión, el texto E3 de su
                # constructor (R3 del ADR 0049).
                if kind == 'harmonic' and mode is None and own:
                    found.append(str(follower_unsupported_error(name)))
                found.append(unilateral_interfaces_problem(domain, name))
            if base[i] == 'virgin' and not traits.thermal:
                found.append(own_state_elements_problem(
                    domain, name, None if traits.linearized else kind))
            elif base[i] == 'captured' and carried:
                found.append(str(follower_base_error(name)))
            errors.extend(f"{short}: {p}" for p in found if p is not None)
        if errors:
            raise YamlValidationError(errors)
        # Lo que la lectura dedujo de cada etapa, para que la red lo compare
        # con lo que hace al calcular (revisión del diff del paso 4b, M1).
        self.stage_expectations = {i: (base[i], follower[i]) for i in base}

    def _check_kinematic_compatibility(self, data: dict) -> None:
        """Fase (iv): sólidos de desplazamientos grandes con interfaces o
        adherencia (decisión del usuario del 2026-11-30), al leer y con la
        misma función que la red del ensamblador (ADR 0049, paso 4b)."""
        from solidum.math.assembly import kinematic_compatibility_problem
        problem = kinematic_compatibility_problem(list(self.domain.elements.values()))
        if problem is not None:
            raise YamlValidationError([problem])

    def _check_model_data(self, assembler) -> None:
        """Lo que se decide con el modelo numerado y los datos de cada solver,
        sin calcular (ADR 0049, punto 7), con las funciones de la red: la masa
        (o la capacidad) de los análisis que la ensamblan (``ASSEMBLES_MASS``
        de su clase) y el peso propio, una vez por archivo (K3); y lo que cada
        solver comprueba de sus datos con el modelo
        (:meth:`~solidum.core.solver.Solver.model_problems`, paso 5b), con el
        contexto de su análisis: los apoyos del nivel raíz y de las etapas
        hasta la suya (K1), los esclavos de las restricciones lineales, si
        continúa otra etapa y el instante en que empieza, el final del
        transitorio que continúa (``end_time``, K2). Construye otra vez cada
        solver si :meth:`_check_solvers` no lo dejó (los validó ésta) y lo
        descarta."""
        from solidum.logging import log_level
        domain = self.domain
        ndof = domain.total_dofs
        slaves = slave_pairs(domain)
        errors = []
        mass_done = weight_done = False
        prescribed = set(prescribed_pairs(domain))
        end_time = {}
        analyses = self._analyses()
        for i, analysis in enumerate(analyses):
            short, cfg, sp, plan = (analysis.place, analysis.config, analysis.parser,
                                    analysis.plan)
            cls, prev = plan.cls, plan.continues
            traits = analysis_kind(plan.kind, cls.__name__)
            prescribed |= self._stage_prescribed.get(i, set())
            solver = self.__dict__.get('_phase_solvers', {}).get(i)
            if solver is None:
                kwargs, _notes = solver_kwargs(cls, cfg)
                with log_level('ERROR'):
                    solver = cls(assembler=assembler, **kwargs)
            found = []
            if cls.ASSEMBLES_MASS and not mass_done:
                mass_done = True
                found.append(assembler.mass_problem())
            # El peso propio lo aplican los análisis mecánicos que cambian el
            # estado (estático y transitorio) con las cargas del archivo.
            if (traits.changes_state and not traits.thermal
                    and getattr(sp, 'gravity', None) is not None and not weight_done):
                weight_done = True
                found.append(assembler.self_weight_problem())
            # Instante en que empieza: 0 sin etapa o tras un estático; el
            # final del análisis en el tiempo que continúa, o ``None`` si no se
            # conoce (aquél tiene un problema de ventana: no se encadena otro).
            if prev is None or not analysis_kind(analyses[prev].plan.kind).in_time:
                t_start = 0.0
            else:
                t_start = end_time.get(prev)
            context = AnalysisContext(domain=domain, ndof=ndof, prescribed=frozenset(prescribed),
                                      slaves=slaves, continues=prev is not None, t_start=t_start)
            found.extend(solver.model_problems(context))
            if t_start is not None:
                end = solver.end_time(t_start)
                if end is not None:
                    end_time[i] = end
            errors.extend(f"{short}: {p}" for p in found if p is not None)
        if errors:
            raise YamlValidationError(errors)

    def _check_stage_loads(self, assembler) -> None:
        """Las expresiones de las cargas de las etapas que se calculan después
        de otra (la segunda y siguientes), evaluadas al leer como al calcular
        (:meth:`load_expression_problems`; ADR 0049, punto 10): una que no se
        puede evaluar o no es finita en un punto sale al leer, sin calcular
        las etapas anteriores. Las del nivel raíz y las de la primera etapa
        las evalúa el cálculo antes de calcular nada, con la marca y sin
        resultados parciales: evaluarlas también aquí sólo duplicaría su
        costo (revisión del plan del paso 5, T2). No usa el ensamblador."""
        errors = []
        for sp in (self.__dict__.get('_stage_parsers') or [])[1:]:
            errors.extend(sp.load_expression_problems())
        if errors:
            raise YamlValidationError(errors)

    def _check_output(self, assembler) -> None:
        """La salida y las figuras con el modelo construido, sin calcular
        (ADR 0049, paso 5b; decisión D2): con la función que usa el escritor al
        crearse (:func:`solidum.utils.output_writer.output_problems`) y el
        contexto del análisis que usa el despacho (:meth:`writer_context`).
        También con ``write_output=False``: el bloque ``output`` es parte del
        archivo, y un dato inválido lo es llegue por donde llegue."""
        from pathlib import Path
        from solidum.utils.output_writer import output_problems
        problems = output_problems(self.domain, self.output_config,
                                   Path(self.filepath).parent, self.writer_context())
        if problems:
            raise YamlValidationError(problems)

    def writer_context(self):
        """Lo que la salida necesita saber del análisis
        (:class:`~solidum.utils.output_writer.WriterContext`), del plan de
        etapas y sin construir el solver: lo usan la lectura (fase vi) y el
        despacho, que crea con él el escritor (ADR 0049, paso 5b)."""
        from solidum.math.solvers._shared import solver_fixed_stiffness
        from solidum.utils.output_writer import WriterContext
        if self.stages is not None:
            return WriterContext(
                static=not any(analysis_kind(p.kind).in_time for p in self.stage_plan()),
                staged=True, stage_prescribed=frozenset(self.stage_prescribed_dofs()),
                distributed_loads=bool(self.stages_with_distributed_loads()))
        # El análisis del nivel raíz, de la misma lista que las comprobaciones
        # de la fase (vi) (revisión del diff del paso 5b-i, X7).
        root, = self._analyses()
        cfg, plan = root.config, root.plan
        if plan.kind == 'static':
            return WriterContext(static=True)
        traits = analysis_kind(plan.kind, plan.cls.__name__)
        return WriterContext(static=False, distributed_loads=self.has_distributed_loads(),
                             linearized=(traits.in_time and not traits.thermal
                                         and solver_fixed_stiffness(plan.cls, cfg)))

    def _parse_stages_and_output(self, data: dict) -> None:
        """Salida, solver, etapas y figuras (fase v)."""
        self.output_config = data.get('output', {})
        # ``solver: null`` vale como no declarado (el LinearSolver por omisión).
        self.solver_config = data.get('solver') or {}
        self.stages = None
        if data.get('stages'):
            self.stages = [
                {'name': stage_name(st, i),
                 'loads': dict(st.get('loads') or {}),
                 'boundary_conditions': {k: st[k] for k in self._BC_KEYS if st.get(k)},
                 'solver': dict(st['solver'])}
                for i, st in enumerate(data['stages'])
            ]
            # Al leer, no a media corrida: grupo, nodo o DOF inexistente en
            # los apoyos de una etapa, etapa que no los admite, esclavo de una
            # restricción lineal; y las cargas de cada etapa (ADR 0044 §4;
            # ADR 0049, paso 5a), con el prefijo de su etapa. Los apoyos y las
            # cargas son independientes: sus errores salen juntos (revisión del plan del paso 5, T13).
            errors = (self._stage_boundary_condition_errors()
                      + self._stage_branch_name_errors())
            self._stage_parsers = []
            for i, st in enumerate(self.stages):
                try:
                    self._stage_parsers.append(self._build_stage_parser(
                        st, f"{stage_place(i, st['name'])}.loads."))
                except YamlValidationError as exc:
                    errors.extend(exc.errors)
            if errors:
                raise YamlValidationError(errors)
        # Figuras que nombran una etapa (output.plots[].stage), también al
        # leer: con un nombre equivocado, la figura no se dibujaría hasta
        # después de calcular.
        errors = self._plot_stage_errors()
        if errors:
            raise YamlValidationError(errors)
        # Apoyos del nivel raíz: cada análisis por etapas empieza con ellos
        # (las etapas los cambian en el dominio, ADR 0026 §7).
        self._root_boundary_conditions = {nid: dict(n.boundary_conditions)
                                          for nid, n in self.domain.nodes.items()}

    def for_stage(self, stage: dict) -> "YamlParser":
        """Lector de una etapa: el mismo modelo, con las cargas y el solver de
        la etapa (``stages``, ADR 0026 y 0029). Las cargas se resuelven con los
        mismos lectores que las del nivel raíz, al leer el archivo
        (:meth:`parse`); aquí se devuelve el de esa lectura."""
        for st, sp in zip(self.stages or [], self.__dict__.get('_stage_parsers') or []):
            if st is stage:
                return sp
        return self._build_stage_parser(stage, "")

    def _build_stage_parser(self, stage: dict, prefix: str) -> "YamlParser":
        """Lector de las cargas de una etapa, con ``prefix``
        (``stages[i].loads.``) delante de sus problemas, que salen juntos."""
        import copy
        sp = copy.copy(self)
        loads = stage['loads']
        errors = []
        for parse in (lambda: sp._parse_point_loads_config(loads, prefix),
                      lambda: sp._parse_thermal_loads_config(loads, prefix),
                      lambda: sp._parse_body_force(loads, prefix),
                      lambda: sp._parse_distributed_loads(loads, prefix)):
            try:
                parse()
            except YamlValidationError as exc:
                errors.extend(exc.errors)
        if errors:
            raise YamlValidationError(errors)
        sp.solver_config = stage['solver']
        sp.stages = None
        sp._stage_parsers = None
        sp.load_prefix = prefix
        return sp

    def apply_stage_boundary_conditions(self, stage: dict, where: str) -> None:
        """Aplica al dominio los apoyos y desplazamientos impuestos de una etapa
        (ADR 0026 §7). El valor es el total al final de la etapa: el solver lo
        hace crecer desde el que había al empezarla. Lo no declarado sigue como
        estaba, así que lo que impone una etapa sigue en las siguientes. Los
        destinos se resolvieron al leer (fase v), en el orden de aplicación."""
        for node, dof, value in self._stage_targets(stage, where):
            node.fix_dof(dof, value)

    def _stage_targets(self, stage: dict, where: str) -> list:
        """Ternas ``(nodo, dof, valor)`` de los apoyos de ``stage``: las que
        resolvió la lectura o, para una etapa que no viene de ella, resueltas
        ahora (``YamlValidationError`` si tienen problemas)."""
        for i, st in enumerate(self.stages or []):
            if st is stage and i in self._stage_bc_targets:
                return self._stage_bc_targets[i]
        targets, problems = self._resolve_node_blocks(
            stage.get('boundary_conditions') or {}, self._BC_BLOCKS, f"{where}.",
            additive=False, what="el apoyo")
        if problems:
            raise YamlValidationError(problems)
        return targets

    def restore_root_boundary_conditions(self) -> None:
        """Devuelve el dominio a los apoyos del nivel raíz: cada análisis por
        etapas empieza con ellos. Al terminar, el dominio queda con los de la
        última etapa, los del estado final."""
        root = self.__dict__.get('_root_boundary_conditions')
        if root is None:            # lector sin parse(): nada que restaurar
            return
        for nid, node in self.domain.nodes.items():
            node.boundary_conditions.clear()
            node.boundary_conditions.update(root.get(nid, {}))

    def stage_plan(self) -> list:
        """Plan de las etapas de este modelo (:func:`stage_plan_of`)."""
        return stage_plan_of(self.stages)

    def time_branch_stages(self) -> list:
        """Índices de las etapas que son un tramo de perturbación en el tiempo
        (un integrador lineal sobre una etapa no lineal, ADR 0048 punto 8)."""
        return [i for i, p in enumerate(self.stage_plan())
                if p.kind == 'transient' and p.perturbation]

    def branch_stages(self) -> list:
        """Índices de las etapas que escriben su salida en archivos propios
        (ADR 0048 punto 10): las perturbaciones con pasos, un tramo de un
        integrador lineal sobre una etapa no lineal o un ``LinearSolver`` sobre
        una etapa (la perturbación estática, ADR 0031; paso C-ii). Las
        perturbaciones modal, armónica y espectral no escriben salida por
        pasos."""
        return _branch_indices(self.stage_plan())

    def _stage_branch_name_errors(self) -> list:
        """Errores de los nombres de las etapas que escriben su salida en
        archivos propios (:meth:`branch_stages`; ADR 0048 puntos 8 y 10), al
        leer: su salida va a archivos con el prefijo ``<modelo>_<etapa>``, así
        que el nombre de la etapa, saneado (:func:`branch_file_name`), no
        puede faltar, repetirse entre ellas (sin distinguir mayúsculas, como
        el sistema de archivos) ni chocar con los archivos de la línea
        principal o de otra rama."""
        from solidum.utils.output_writer import (
            branch_file_name, branch_name_clash, branch_name_key,
        )
        errors, seen = [], {}           # clave → (nombre de archivo, nombre de la etapa)
        for i in self.branch_stages():
            stage = self.stages[i]
            where = stage_place(i, stage['name'])
            name = branch_file_name(stage['name'])
            if not name:
                errors.append(f"{where}: una perturbación (un análisis lineal sobre una etapa) "
                              f"escribe su salida en archivos <modelo>_<etapa>; el nombre de la "
                              f"etapa no tiene letras ni dígitos.")
                continue
            key = branch_name_key(name)
            if key in seen:
                errors.append(f"{where}: su salida usaría los mismos archivos que la etapa "
                              f"{seen[key][1]!r} (<modelo>_{name}, sin distinguir mayúsculas); "
                              f"cada perturbación necesita un nombre propio.")
                continue
            seen[key] = (name, stage['name'])
        names = [n for n, _ in seen.values()]
        for name, stage_name in seen.values():
            clash = branch_name_clash(name, names)
            if clash is not None:
                errors.append(f"stages ({stage_name!r}): {clash}")
        return errors

    def _plot_stage_errors(self) -> list:
        """Errores de las figuras de ``output.plots`` que nombran una etapa
        (``stage``): tiene que ser una perturbación con archivos propios
        (:meth:`branch_stages`), estática si la figura es un diagrama."""
        output = self.output_config if isinstance(self.output_config, dict) else {}
        plots = output.get('plots')
        if not plots:
            return []
        from solidum.post.plots import plot_stage_errors
        return plot_stage_errors(plots, branch_stage_kinds(self.stages or []))

    def stages_with_distributed_loads(self) -> list:
        """Índices de las etapas con carga distribuida (de cuerpo o de
        contorno), que da cargas equivalentes en los marcos (ADR 0027)."""
        return [i for i, st in enumerate(self.stages or [])
                if any(st['loads'].get(k) for k in self._DISTRIBUTED_LOAD_KEYS)]

    def declared_distributed_loads(self) -> list:
        """Bloques de carga distribuida mecánica que declara este lector: los
        del nivel raíz o, en el lector de una etapa (:meth:`for_stage`), los de
        esa etapa."""
        names = [k for k in ('body_force', 'gravity') if getattr(self, k, None) is not None]
        if getattr(self, 'surface_loads', None):
            names.append('tractions')
        if getattr(self, 'line_loads', None):
            names.append('line_loads')
        return names

    def has_distributed_loads(self) -> bool:
        """¿Declara el archivo carga distribuida mecánica en el nivel raíz o en
        alguna etapa? Con ella, las fuerzas internas de marco de un análisis en
        el tiempo se rechazan en la salida (ADR 0036, 0044 §5)."""
        # Las tracciones actúan sobre sólidos: no dan carga a los marcos.
        root = any(getattr(self, a, None) is not None for a in ('body_force', 'gravity'))
        return bool(root or self.line_loads or self.stages_with_distributed_loads())

    def _stage_boundary_condition_errors(self) -> list:
        """Errores de los apoyos de las etapas, al leer: selector, nodo o DOF
        inexistente; una etapa que no cambia el estado estático (en el tiempo,
        modal, armónica, espectral o perturbación lineal: decisión física
        pendiente); un grado de libertad esclavo de una restricción lineal."""
        errors = []
        self._stage_prescribed = {}
        self._stage_bc_targets = {}
        slaves = {(s['slave'][0], s['slave'][1])
                  for s in getattr(self.domain, 'linear_constraints', [])}
        for i, (stage, plan) in enumerate(zip(self.stages, self.stage_plan())):
            if not stage['boundary_conditions']:
                continue
            kind, perturbation = plan.kind, plan.perturbation
            where = f"{stage_place(i, stage['name'])}: {plan.cls.__name__}"
            if kind != 'static' or perturbation:
                if not perturbation:
                    what = f"un análisis {kind!r}"
                elif kind == 'static':
                    what = "una perturbación lineal"
                else:
                    what = f"una perturbación lineal en el tiempo (un análisis {kind!r})"
                errors.append(
                    f"{where}: los apoyos y desplazamientos impuestos de una etapa sólo se "
                    f"admiten en una etapa estática que cambia el estado; ésta es {what}. "
                    f"Cambiarlos en ella es una decisión física pendiente (cómo varía el "
                    f"valor impuesto en el tiempo, o sobre qué estado se linealiza). "
                    f"Declárelos en el nivel raíz o en una etapa estática anterior.")
            targets, problems = self._resolve_node_blocks(
                stage['boundary_conditions'], self._BC_BLOCKS, f"{stage_place(i, stage['name'])}.",
                additive=False, what="el apoyo")
            if problems:
                errors.extend(problems)
                continue
            # Destinos resueltos de la etapa: la fase (vi) acumula los apoyos
            # sin tocar el dominio (revisión del plan del paso 4, K1), y el
            # cálculo los aplica sin volver a resolverlos.
            self._stage_bc_targets[i] = targets
            self._stage_prescribed[i] = {(n.id, d) for n, d, _ in targets}
            tied = sorted({(n.id, d) for n, d, _ in targets if (n.id, d) in slaves})
            if tied:
                errors.append(
                    f"{where}: {tied[:6]} son esclavos de restricciones lineales "
                    f"(linear_constraints o constraints); su valor lo dan sus maestros y no "
                    f"pueden prescribirse además en la etapa.")
        return errors

    def stage_solver_classes(self) -> list:
        """Clase del solver de cada etapa, sin construirlo (su ``PIPELINE_KIND``
        dice el tipo de análisis)."""
        return [p.cls for p in self.stage_plan()]

    def stage_prescribed_dofs(self) -> set:
        """Pares ``(nodo, dof)`` que alguna etapa prescribe (ADR 0026 §7), sin
        aplicarlos: la historia admite su reacción aunque en el nivel raíz el
        grado de libertad esté libre."""
        pairs = set()
        for i, stage in enumerate(self.stages or []):
            for node, dof, _ in self._stage_targets(stage, stage_place(i, stage['name'])):
                pairs.add((node.id, dof))
        return pairs

    @staticmethod
    def _requested_user_modules(data: dict) -> list | None:
        """Nombres de ``user_modules`` (un nombre suelto vale como lista de
        uno), o ``None`` si la clave no tiene esa forma."""
        requested = data.get('user_modules') or []
        if isinstance(requested, str):
            requested = [requested]
        if not isinstance(requested, list) or not all(isinstance(m, str) for m in requested):
            return None
        return requested

    @classmethod
    def declared_user_modules(cls, data: dict) -> frozenset:
        """Módulos de usuario que declara el archivo: los únicos que ven los
        registros durante su lectura. Con ``user_modules`` mal formada,
        ninguno (el error lo da :meth:`_load_user_modules`)."""
        return frozenset(cls._requested_user_modules(data) or ())

    @classmethod
    def _load_user_modules(cls, data: dict) -> list:
        """Carga los módulos de usuario de ``user_modules`` (ADR 0020, P4)."""
        requested = cls._requested_user_modules(data)
        if requested is None:
            return ["'user_modules' debe ser una lista de nombres de módulos de usuario."]
        errors = []
        for name in requested:
            try:
                load_user_module(name)
            except ModelInputError as exc:
                errors.append(f"user_modules: {exc}")
        return errors

    @classmethod
    def _user_module_hint(cls, data: dict) -> str:
        """Pista para un tipo o una sección desconocidos: pueden venir de un
        módulo de usuario que el YAML no declara. Lista los instalados que el
        archivo no declara (también si declara otros); ninguno, sin pista."""
        declared = cls.declared_user_modules(data)
        disponibles = [m for m in available_user_modules() if m not in declared]
        if not disponibles:
            return ""
        return (f" Si pertenece a un módulo de usuario, decláralo en 'user_modules' "
                f"(disponibles: {disponibles}).")

    def _validate(self, data: dict) -> list:
        """Valida la estructura del YAML y retorna una lista de errores encontrados.

        No lanza excepción: acumula todos los problemas para reportarlos juntos.
        """
        errors = []

        has_mesh = bool(data.get('mesh'))
        has_nodes = bool(data.get('nodes'))
        has_elements = bool(data.get('elements'))

        # --- Estructura top-level ---
        families = Registry.families()
        sections = [f.YAML_SECTION for f in families]
        allowed = self._TOP_LEVEL_KEYS | set(sections)
        unknown_keys = sorted(str(k) for k in data if k not in allowed)
        if unknown_keys:
            errors.append(
                f"Secciones desconocidas: {unknown_keys}. "
                f"Admitidas: {sorted(allowed)}." + self._user_module_hint(data)
            )

        if not has_mesh and not has_nodes:
            errors.append("Falta el bloque 'nodes' (o 'mesh'). El modelo no tiene geometría definida.")

        if not has_mesh and has_elements and not any(data.get(s) for s in sections):
            errors.append(
                f"Falta un bloque de materiales (uno de {sections}). "
                f"Se definieron elementos pero no hay materiales."
            )

        # --- Nodos ---
        known_node_ids = set()
        nodes_data = data.get('nodes', [])
        if isinstance(nodes_data, list):
            for i, node in enumerate(nodes_data):
                ctx = f"nodes[{i}]"
                if not isinstance(node, dict):
                    errors.append(f"{ctx}: cada nodo debe ser un diccionario, se encontró {type(node).__name__}.")
                    continue
                unknown = sorted(str(k) for k in node if k not in _NODE_KEYS)
                if unknown:
                    errors.append(f"{ctx}: claves desconocidas {unknown}; se admiten "
                                  f"{list(_NODE_KEYS)}.")
                if 'id' not in node:
                    errors.append(f"{ctx}: falta el campo obligatorio 'id'.")
                elif (problem := _normalize_id(node, 'id', f"{ctx}: 'id'")):
                    errors.append(problem)
                else:
                    nid = node['id']
                    if nid in known_node_ids:
                        errors.append(f"{ctx}: id de nodo duplicado ({nid}).")
                    known_node_ids.add(nid)
                if 'coords' not in node:
                    errors.append(f"{ctx} (id={node.get('id', '?')}): falta el campo obligatorio 'coords'.")
                else:
                    coords = node['coords']
                    wrong = coordinates_problem(coords)
                    if wrong:
                        errors.append(f"{ctx} (id={node.get('id', '?')}): las coordenadas {wrong}.")
        elif nodes_data:
            errors.append("El bloque 'nodes' debe ser una lista de diccionarios.")

        # --- Familias (ADR 0020, P2; secciones de marco, ADR 0021): una
        # sección por registro, con su propio espacio de ids. Los
        # parámetros de cada objeto se comprueban con el plan del gancho, sin
        # construir (ADR 0049, paso 3b); los de una clase con ``from_yaml``,
        # en su ``from_yaml`` ---
        known_ids = {}
        for fam in families:
            section, label = fam.YAML_SECTION, fam.YAML_LABEL
            ids = known_ids[section] = set()
            registered = set(fam.names())
            block = data.get(section)
            if block is None:
                continue
            if not isinstance(block, list):
                errors.append(f"'{section}' debe ser una lista de {label}s {{id, type, ...}}; "
                              f"se recibió {block!r}.")
                continue
            for i, mat in enumerate(block):
                ctx = f"{section}[{i}]"
                if not isinstance(mat, dict):
                    errors.append(f"{ctx}: cada {label} debe ser un diccionario.")
                    continue
                if 'id' not in mat:
                    errors.append(f"{ctx}: falta el campo obligatorio 'id'.")
                elif (problem := _normalize_id(mat, 'id', f"{ctx}: 'id'")):
                    errors.append(problem)
                elif mat['id'] in ids:
                    # Un id repetido reemplazaría en silencio al objeto
                    # anterior, y los elementos (o las secciones) que lo
                    # referencian tomarían otro distinto del declarado.
                    errors.append(f"{ctx}: id de {label} duplicado ({mat['id']}).")
                else:
                    ids.add(mat['id'])
                where = f"{ctx} (id={mat.get('id', '?')})"
                kind = mat.get('type')
                if 'type' not in mat:
                    errors.append(f"{where}: falta el campo obligatorio 'type'.")
                elif not isinstance(kind, str):
                    errors.append(f"{where}: 'type' debe ser el nombre de un tipo de {label} "
                                  f"(se recibió {kind!r}).")
                elif kind not in registered:
                    errors.append(
                        f"{where}: tipo de {label} desconocido "
                        f"'{kind}'. Disponibles: {sorted(registered)}."
                    )
                else:
                    cls = fam.get(kind)
                    if not callable(getattr(cls, 'from_yaml', None)):
                        kwargs = {k: v for k, v in mat.items() if k not in ('id', 'type')}
                        errors.extend(f"{where}: {cls.__name__}: {p}"
                                      for p in check_arguments(cls, kwargs))

        # --- Elementos (bloque inline, no mesh) ---
        registered_elements = set(ElementRegistry.names())
        elements_data = data.get('elements', [])
        if isinstance(elements_data, list):
            known_elem_ids = set()
            for i, elem in enumerate(elements_data):
                ctx = f"elements[{i}]"
                if not isinstance(elem, dict):
                    errors.append(f"{ctx}: cada elemento debe ser un diccionario.")
                    continue
                if 'id' not in elem:
                    errors.append(f"{ctx}: falta el campo obligatorio 'id'.")
                elif (problem := _normalize_id(elem, 'id', f"{ctx}: 'id'")):
                    errors.append(problem)
                elif elem['id'] in known_elem_ids:
                    errors.append(f"{ctx}: id de elemento duplicado ({elem['id']}).")
                else:
                    known_elem_ids.add(elem['id'])
                eid = elem.get('id')

                ctx = f"elements[{i}] (id={eid if eid is not None else '?'})"
                e_cls = None
                kind = elem.get('type')
                if 'type' not in elem:
                    errors.append(f"{ctx}: falta el campo obligatorio 'type'.")
                elif not isinstance(kind, str):
                    errors.append(f"{ctx}: 'type' debe ser el nombre de un tipo de elemento "
                                  f"(se recibió {kind!r}).")
                elif kind not in registered_elements:
                    errors.append(
                        f"{ctx}: tipo de elemento desconocido '{kind}'. "
                        f"Disponibles: {sorted(registered_elements)}."
                        + self._user_module_hint(data)
                    )
                else:
                    e_cls = ElementRegistry.get(kind)
                if 'element_id' in elem:
                    errors.append(f"{ctx}: clave no admitida 'element_id': el id del elemento "
                                  f"va en 'id'.")
                # Referencias a familias de material que declara el elemento
                # (ADR 0020, P3): el id debe existir en la sección de SU
                # familia. Un elemento térmico que apunta a un material
                # mecánico falla aquí, no al construirse.
                for kw, fam in (e_cls.REFERENCE_KWARGS if e_cls else {}).items():
                    if kw not in elem:
                        if required_argument(e_cls, kw):
                            errors.append(f"{ctx}: falta el campo obligatorio '{kw}'.")
                    elif (problem := _normalize_id(elem, kw, f"{ctx}: '{kw}'")):
                        errors.append(problem)
                    elif elem[kw] not in known_ids.get(fam.YAML_SECTION, set()):
                        errors.append(
                            f"{ctx}: referencia a {fam.YAML_LABEL} inexistente "
                            f"({kw}={elem[kw]}): no está declarado en '{fam.YAML_SECTION}'."
                        )
                if 'nodes' not in elem:
                    errors.append(f"{ctx}: falta el campo obligatorio 'nodes'.")
                elif not isinstance(elem['nodes'], list):
                    errors.append(f"{ctx}: 'nodes' debe ser una lista de ids de nodo "
                                  f"(se recibió {elem['nodes']!r}).")
                else:
                    node_refs = elem['nodes']
                    for j in range(len(node_refs)):
                        if (problem := _normalize_id(node_refs, j, f"{ctx}: nodes[{j}]")):
                            errors.append(problem)
                        elif known_node_ids and node_refs[j] not in known_node_ids:
                            errors.append(f"{ctx}: referencia a nodo inexistente (id={node_refs[j]}).")

                # Parámetros del elemento con el plan del gancho, sin
                # construir: el mismo texto que al construirlo.
                if e_cls is not None:
                    kwargs = {k: v for k, v in elem.items()
                              if k not in ('id', 'type', 'element_id')
                              and (k != 'nodes' or isinstance(v, list))}
                    errors.extend(f"elements[{i}]: {e_cls.__name__}(id={eid}): {p}"
                                  for p in check_arguments(e_cls, kwargs,
                                                           supplied=_ELEMENT_SUPPLIED))
        elif elements_data:
            errors.append("El bloque 'elements' debe ser una lista de diccionarios.")

        # --- Claves de la malla, declaradas aunque ningún grupo las use, y
        # recetas de los grupos de Gmsh (ADR 0049, paso 3b) ---
        errors.extend(self._mesh_keys_problems(data))

        # --- Malla desde la geometría (ADR 0035) o por bloques (ADR 0037) ---
        mesh_decl = data.get('mesh')
        if isinstance(mesh_decl, dict) and 'structured' in mesh_decl:
            from solidum.mesh.structured_blocks import validate_structured_block
            extra = sorted(set(mesh_decl) - {'structured'})
            if extra:
                errors.append(f"'mesh': con 'structured' no se admiten {extra}.")
            if data.get('mesh_physical_groups'):
                errors.append("'mesh_physical_groups' es de las mallas de Gmsh; en una malla "
                              "'structured', la receta del elemento va en cada bloque.")
            errors.extend(validate_structured_block(mesh_decl['structured']))
        elif isinstance(mesh_decl, dict):
            from solidum.mesh.gmsh_geometry import validate_geometry_block
            errors.extend(validate_geometry_block(
                mesh_decl, base_dir=os.path.dirname(self.filepath) or "."))
        elif mesh_decl is not None and not isinstance(mesh_decl, str):
            errors.append("'mesh': se esperaba la ruta de un archivo .msh o .geo, o un bloque "
                          "con 'geometry' (ADR 0035) o 'structured' (ADR 0037).")

        # --- Recetas de grupos sin malla: con nodos y elementos en el archivo
        # no hay grupos físicos, y las recetas se ignorarían sin aviso
        # (revisión del diff del paso 6b-iii-a, AB2; la misma regla que la
        # malla por bloques, arriba) ---
        if not has_mesh and data.get('mesh_physical_groups'):
            errors.append("'mesh_physical_groups' es de las mallas de Gmsh; con 'nodes' y "
                          "'elements' en el archivo no hay grupos físicos, y cada elemento "
                          "lleva su receta en 'elements'.")

        # --- Malla externa + bloques inline: ambigüedad ---
        if has_mesh and (has_nodes or has_elements):
            errors.append(
                "'mesh' no puede combinarse con 'nodes'/'elements' inline: la malla "
                "externa sustituye por completo a la geometría del archivo."
            )

        # --- Archivo de malla inexistente ---
        errors.extend(self._mesh_file_problems(data))

        # --- Apoyos, cargas puntuales y masas de nudo: forma de los bloques que
        # seleccionan nodos (ADR 0049, punto 8) ---
        errors.extend(self._node_blocks_problems(data, self._NODE_BLOCKS, "", known_node_ids))

        # --- Restricciones afines lineales (MPC, ADR 0004 fase 2) ---
        # Forma y tipos aquí; lo que exige el modelo construido (DOF
        # existente en el nodo, esclavo sin apoyo, ciclos) lo comprueba
        # ``_parse_linear_constraints``, que también ve las mallas gmsh.
        errors.extend(self._validate_linear_constraints_shape(
            data.get('linear_constraints'), known_node_ids))

        # --- Generadores de restricciones (ADR 0032) ---
        errors.extend(self._validate_constraints_shape(data.get('constraints')))

        # --- Interfaces de espesor nulo (ADR 0043 §6) ---
        errors.extend(self._validate_interfaces_shape(
            data.get('interfaces'), known_ids.get('interface_materials', set()), has_mesh))

        # --- Salida: nivel de registro ---
        output = data.get('output')
        if output is not None and not isinstance(output, dict):
            errors.append("output: debe ser un diccionario.")
        elif output and 'log_level' in output:
            level = output['log_level']
            if not (isinstance(level, str) and level.upper() in self._LOG_LEVELS):
                errors.append(f"output.log_level: {level!r} no es un nivel de registro; "
                              f"se admiten {list(self._LOG_LEVELS)}.")
        if isinstance(output, dict):
            # Frecuencia de VTK e historia de la respuesta (ADR 0036).
            from solidum.utils.output_writer import validate_output_block
            errors.extend(validate_output_block(output))

        # --- Solver ---
        errors.extend(self._validate_solver_cfg(data.get('solver', {}), 'solver', data))

        # --- Etapas (ADR 0026 y 0029) ---
        errors.extend(self._validate_stages(data, known_node_ids))

        return errors

    def _node_block_entries(self, raw, block: str, prefix: str) -> tuple[list, list]:
        """``([(lugar, entrada)], problemas)`` de un bloque que selecciona
        nodos (:attr:`_NODE_BLOCKS`), del nivel raíz o de una etapa (``prefix``).
        Por coordenada y por grupo se admite también la forma de mapa:
        ``{x_min: {...}}`` (la clave es ``loc`` si es un extremo) y
        ``{<grupo>: {...}}`` (la clave es el grupo). Una sola conversión para
        todos los bloques."""
        kind = self._NODE_BLOCKS[block]
        name = f"{prefix}{block}"
        form = self._SELECTOR_FORM[kind]
        if raw is None or (isinstance(raw, (list, dict)) and not raw):
            return [], []
        entries, problems = [], []
        if isinstance(raw, dict) and kind != 'id':
            for key, spec in raw.items():
                where = f"{name}[{key!r}]"
                if not isinstance(spec, dict):
                    problems.append(f"{where}: se esperaba un diccionario {{<dof>: <valor>}} "
                                    f"(se recibió {spec!r}).")
                    continue
                if kind == 'group':
                    if 'group_name' in spec:
                        problems.append(f"{where}: en la forma de diccionario el grupo es la "
                                        f"clave; quite 'group_name'.")
                        continue
                    entries.append((where, {'group_name': key, **spec}))
                elif key in COORD_LOCS:
                    if any(k in spec for k in ('loc', 'coord', 'val')):
                        problems.append(f"{where}: la clave ya es el extremo 'loc={key}'; "
                                        f"quite 'loc', 'coord' y 'val'.")
                        continue
                    entries.append((where, {**spec, 'loc': key}))
                else:
                    entries.append((where, dict(spec)))
            return entries, problems
        if not isinstance(raw, list):
            alt = " o un diccionario" if kind != 'id' else ""
            return [], [f"{name}: debe ser una lista de entradas {form}{alt} (se recibió {raw!r})."]
        for i, entry in enumerate(raw):
            where = f"{name}[{i}]"
            if not isinstance(entry, dict):
                problems.append(f"{where}: cada entrada debe ser un diccionario de la forma "
                                f"{form} (se recibió {entry!r}).")
                continue
            entries.append((where, entry))
        return entries, problems

    def _node_blocks_problems(self, data: dict, blocks: dict, prefix: str,
                              known_node_ids: set) -> list:
        """Fase (i): forma de los bloques que seleccionan nodos (apoyos,
        cargas puntuales, masas), del nivel raíz o de una etapa (``prefix``),
        sin el modelo: la clave del selector de su tipo y ninguna de otro tipo
        (revisión del plan del paso 5, T11), ids enteros (y existentes, con
        nodos en el archivo), y cada grado de libertad con un número finito
        (no negativo y mecánico en las masas). Lo que necesita el modelo
        construido (el nodo, el grupo, el grado de libertad del nodo) lo
        resuelve la fase (v)."""
        errors = []
        for block in blocks:
            if block not in data:
                continue
            entries, problems = self._node_block_entries(data[block], block, prefix)
            errors.extend(problems)
            kind = self._NODE_BLOCKS[block]
            for where, entry in entries:
                errors.extend(self._node_entry_problems(entry, block, kind, where,
                                                        known_node_ids, in_stage=bool(prefix)))
        return errors

    def _node_entry_problems(self, entry: dict, block: str, kind: str, where: str,
                             known_node_ids: set, in_stage: bool = False) -> list:
        """Problemas de forma de una entrada de un bloque de nodos;
        ``in_stage``: la entrada es de una etapa."""
        problems = []
        form = self._SELECTOR_FORM[kind]
        own = self._SELECTOR_KEYS[kind]
        foreign = sorted(str(k) for k in entry if k in self._ANY_SELECTOR_KEY and k not in own)
        if foreign:
            problems.append(f"{where}: {foreign} no son claves de '{block}'; la forma de una "
                            f"entrada es {form}.")
        if kind == 'id':
            if 'node_id' not in entry:
                problems.append(f"{where}: falta el campo obligatorio 'node_id'.")
            elif (problem := _normalize_id(entry, 'node_id', f"{where}: 'node_id'")):
                problems.append(problem)
            elif known_node_ids and entry['node_id'] not in known_node_ids:
                problems.append(f"{where}: 'node_id={entry['node_id']}' no existe en el bloque "
                                f"'nodes'.")
        elif kind == 'group':
            group = entry.get('group_name')
            if 'group_name' not in entry:
                problems.append(f"{where}: falta el campo obligatorio 'group_name'.")
            elif isinstance(group, bool) or not isinstance(group, (str, int)):
                problems.append(f"{where}: 'group_name' debe ser el nombre de un grupo (se "
                                f"recibió {group!r}).")
        else:
            problems.extend(self._coord_selector_problems(entry, where))
        values = {k: v for k, v in entry.items() if k not in self._ANY_SELECTOR_KEY}
        mass = block in self._NODAL_MASS_BLOCKS
        if not values:
            what = "ninguna masa" if mass else "ningún grado de libertad"
            problems.append(f"{where}: no declara {what}; la forma de una entrada es {form}.")
        for dof, value in values.items():
            if not isinstance(dof, str):
                problems.append(f"{where}: {dof!r} no es el nombre de un grado de libertad.")
            elif mass and dof not in _MECHANICAL_DOFS:
                problems.append(f"{where}: '{dof}' no es un grado de libertad mecánico; "
                                f"admitidos: ux, uy, uz (masa) y rx, ry, rz (inercia "
                                f"rotacional).")
            elif not self._is_finite_number(value) or (mass and float(value) < 0.0):
                need = "un número finito no negativo" if mass else "un número finito"
                hint = ""
                if value is None:
                    # Un valor vacío (``uy:``), que en una etapa suele querer
                    # liberar un apoyo (ADR 0049, paso 6b-iii).
                    if block in self._BC_BLOCKS and in_stage:
                        hint = " Liberar un apoyo en una etapa todavía no se admite."
                    problems.append(f"{where}.{dof}: el valor está vacío; debe ser {need}.{hint}")
                    continue
                if isinstance(value, str) and _QUOTED_NUMBER.fullmatch(value):
                    hint = " Escríbalo sin comillas: entre comillas es un texto."
                elif isinstance(value, str) and block in self._POINT_LOAD_BLOCKS:
                    hint = " Las cargas puntuales no admiten expresiones."
                problems.append(f"{where}.{dof}: debe ser {need} (se recibió {value!r}).{hint}")
        return problems

    def _coord_selector_problems(self, entry: dict, where: str) -> list:
        """Selector por coordenada: ``loc`` (un extremo del modelo) o el par
        ``coord``/``val``, no los dos; ``tol``, un número finito positivo."""
        problems = []
        has_loc = 'loc' in entry
        has_pair = 'coord' in entry or 'val' in entry
        if has_loc and has_pair:
            problems.append(f"{where}: declare 'loc' o el par 'coord'/'val', no los dos.")
        elif has_loc:
            loc = entry['loc']
            if not isinstance(loc, str) or loc not in COORD_LOCS:
                problems.append(f"{where}: 'loc={loc!r}' no válido; use uno de "
                                f"{list(COORD_LOCS)}.")
        elif 'coord' in entry and 'val' in entry:
            coord = entry['coord']
            if not isinstance(coord, str) or coord not in ('x', 'y', 'z'):
                problems.append(f"{where}: 'coord={coord!r}' no válido; use x, y o z.")
            if not self._is_finite_number(entry['val']):
                problems.append(f"{where}: 'val' debe ser un número finito (se recibió "
                                f"{entry['val']!r}).")
        else:
            problems.append(f"{where}: necesita 'loc' o el par 'coord'/'val'.")
        if 'tol' in entry and not (self._is_finite_number(entry['tol']) and entry['tol'] > 0):
            problems.append(f"{where}: 'tol' debe ser un número finito positivo (se recibió "
                            f"{entry['tol']!r}).")
        return problems

    def _validate_stages(self, data: dict, known_node_ids: set) -> list:
        """``stages``: lista de etapas ``{name, loads, solver}``. Con etapas, el
        solver y las cargas van en cada una: un ``solver`` o un bloque de
        cargas en el nivel raíz sería ambiguo."""
        stages = data.get('stages')
        if stages is None:
            return []
        if not isinstance(stages, list) or not stages:
            return ["stages: debe ser una lista no vacía de etapas {name, loads, solver}."]
        errors = []
        clash = sorted(k for k in data if k in self._LOAD_KEYS or k == 'solver')
        if clash:
            errors.append(
                f"stages: con etapas, el solver y las cargas se declaran en cada etapa; "
                f"quite del nivel raíz {clash} (o páselos a 'loads' y 'solver' de la "
                f"etapa que corresponda).")
        names = set()
        for i, st in enumerate(stages):
            ctx = f"stages[{i}]"
            if not isinstance(st, dict):
                errors.append(f"{ctx}: cada etapa debe ser un diccionario.")
                continue
            unknown = sorted(str(k) for k in st if k not in self._STAGE_KEYS)
            if unknown:
                errors.append(f"{ctx}: claves desconocidas {unknown}; se admiten "
                              f"{sorted(self._STAGE_KEYS)}.")
            name = st.get('name', f"etapa {i + 1}")
            if isinstance(name, bool) or not isinstance(name, (str, int)):
                errors.append(f"{ctx}.name: debe ser un texto (se recibió {name!r}).")
                name = f"etapa {i + 1}"
            name = str(name)
            if name in names:
                errors.append(f"{ctx}: nombre de etapa repetido ({name!r}).")
            names.add(name)
            loads = st.get('loads', {}) or {}
            if not isinstance(loads, dict):
                errors.append(f"{ctx}.loads: debe ser un diccionario de bloques de carga.")
            else:
                bc_in_loads = sorted(str(k) for k in loads if k in self._BC_KEYS)
                if bc_in_loads:
                    errors.append(f"{ctx}.loads: {bc_in_loads} no son cargas; los apoyos y "
                                  f"desplazamientos impuestos de la etapa van en la etapa, al "
                                  f"nivel de 'loads' y 'solver'.")
                bad = sorted(str(k) for k in loads
                             if k not in self._LOAD_KEYS and k not in self._BC_KEYS)
                if bad:
                    errors.append(f"{ctx}.loads: bloques desconocidos {bad}; se admiten "
                                  f"{sorted(self._LOAD_KEYS)}.")
            errors.extend(self._node_blocks_problems(st, self._BC_BLOCKS, f"{ctx}.",
                                                    known_node_ids))
            if isinstance(loads, dict):
                errors.extend(self._node_blocks_problems(loads, self._POINT_LOAD_BLOCKS,
                                                        f"{ctx}.loads.", known_node_ids))
            if not st.get('solver'):
                errors.append(f"{ctx}: falta el bloque 'solver'.")
            else:
                errors.extend(self._validate_solver_cfg(st['solver'], f"{ctx}.solver", data))
        return errors

    def _validate_solver_cfg(self, solver_cfg, ctx: str, data: dict) -> list:
        """Errores de un bloque de solver (el del nivel raíz o el de una etapa).
        Sus parámetros se comprueban con el plan del gancho, sin construir
        (ADR 0049, paso 3b)."""
        errors = []
        if solver_cfg is not None and not isinstance(solver_cfg, dict):
            return [f"{ctx}: debe ser un diccionario con 'type'."]
        if solver_cfg:
            s_type = solver_cfg.get('type')
            if not s_type:
                errors.append(f"{ctx}: falta el campo 'type'.")
            elif not isinstance(s_type, str):
                errors.append(f"{ctx}: 'type' debe ser el nombre de un solver (se recibió "
                              f"{s_type!r}).")
            else:
                registered_solvers = set(SolverRegistry.names())
                if registered_solvers and s_type not in registered_solvers:
                    errors.append(
                        f"{ctx}: tipo desconocido '{s_type}'. "
                        f"Disponibles: {sorted(registered_solvers)}."
                        + self._user_module_hint(data)
                    )
                else:
                    # `convergence` se materializa aparte; `F_amplitude` y
                    # `F_func` los inyecta el parser cuando el solver los acepta.
                    kwargs = {k: v for k, v in solver_cfg.items()
                              if k not in ('type', 'convergence', 'assembler')}
                    errors.extend(f"{ctx}: {s_type}: {p}" for p in check_arguments(
                        SolverRegistry.get(s_type), kwargs, supplied=_SOLVER_SUPPLIED))

            # Override del backend algebraico (ADR 0003 §4) — diagnóstico, no
            # decisión de modelado. Validamos contra el registro del despachador.
            la = solver_cfg.get('linear_algebra')
            if la is not None:
                from solidum.math.linalg.dispatcher import (
                    available_overrides, is_valid_override,
                )
                if not is_valid_override(la):
                    errors.append(
                        f"{ctx}: 'linear_algebra' desconocido o no disponible: "
                        f"'{la}'. Disponibles: {available_overrides()}."
                    )

        return errors

    def _mesh_keys_problems(self, data: dict) -> list:
        """Claves de la malla con su tipo, **declaradas aunque no se usen**
        (``mesh_element``, ``mesh_material``, ``mesh_thickness``,
        ``mesh_quadrature``, ``mesh_kinematics``), y las recetas de los grupos
        de Gmsh y de los bloques de una malla estructurada, sin construir
        (ADR 0049, paso 3b). Las referencias de
        una receta a los objetos de las familias se resuelven al mallar."""
        errors = []
        for key, what in (('mesh_thickness', 'thickness'), ('mesh_quadrature', 'quadrature')):
            if key in data:
                errors.extend(self._recipe_value_problems(data, key, what, key))
        if data.get('mesh_material') is not None:
            problem = _normalize_id(data, 'mesh_material', "mesh_material")
            if problem:
                errors.append(problem)
        if 'mesh_element' in data or 'mesh_kinematics' in data:
            _, key, problem = recipe_element(data.get('mesh_element'), data.get('mesh_kinematics'),
                                             mesh_level=True)
            if problem:
                errors.append(f"mesh_{key}: {problem}")
        defaults = self._mesh_defaults(data)
        groups = data.get('mesh_physical_groups')
        if groups is not None:
            if not isinstance(groups, dict):
                errors.append(f"mesh_physical_groups: se esperaba {{grupo: receta}}; se recibió "
                              f"{groups!r}.")
            else:
                for name, props in groups.items():
                    ctx = f"mesh_physical_groups[{name!r}]"
                    if props is None:
                        continue
                    if not isinstance(props, dict):
                        errors.append(f"{ctx}: se esperaba la receta {{element, material, ...}}; "
                                      f"se recibió {props!r}.")
                        continue
                    errors.extend(self._recipe_problems(props, defaults, ctx))
        mesh_decl = data.get('mesh')
        if isinstance(mesh_decl, dict) and isinstance(mesh_decl.get('structured'), dict):
            from solidum.mesh.structured_blocks import BLOCK_KEYS, split_structured
            structured = mesh_decl['structured']
            blocks = split_structured(structured)[0]
            many = 'blocks' in structured
            for k, block in enumerate(blocks if isinstance(blocks, list) else []):
                if isinstance(block, dict):
                    ctx = f"mesh.structured.blocks[{k}]" if many else "mesh.structured"
                    errors.extend(self._recipe_problems(block, defaults, ctx, ignore=BLOCK_KEYS))
        return errors

    @staticmethod
    def _recipe_value_problems(props: dict, key: str, what: str, label: str) -> list:
        """Problemas del espesor (``what='thickness'``) o de la cuadratura
        (``'quadrature'``) ``props[key]`` de una receta de malla, con
        ``label`` (la clave en el YAML) delante. ``null`` vale como no
        declarada en la cuadratura; el espesor debe ser un número."""
        value = props[key]
        if what == 'thickness':
            problem = _scalar_problem(value, _POSITIVE_NUMBER)
            if problem:
                return [f"{label} {problem}"]
        elif value is not None and (not isinstance(value, str)
                                    or value not in QuadratureRegistry.names()):
            return [f"{label}: cuadratura desconocida {value!r}. Disponibles: "
                    f"{QuadratureRegistry.names()}."]
        return []

    def _recipe_problems(self, recipe: dict, defaults: dict, ctx: str,
                         ignore=()) -> list:
        """Problemas de la receta ``recipe`` de un grupo de Gmsh o de un
        bloque de la malla (sin sus claves ``ignore``, las geométricas del
        bloque), sin construir: el espesor, la cuadratura, el elemento y la
        cinemática (:func:`recipe_element`), los ids de las referencias
        (normalizados en el sitio) y los parámetros del elemento con el plan
        del gancho (el mismo texto que al construirlo). Un elemento o una
        cinemática inválidos que hereda de la malla se informan una vez, en
        ``mesh_element`` o ``mesh_kinematics``."""
        errors = []
        for key, what in (('thickness', 'thickness'), ('quadrature', 'quadrature')):
            if key in recipe:
                errors.extend(self._recipe_value_problems(recipe, key, what, f"{ctx}.{key}"))
        name, key, problem = recipe_element(
            recipe.get('element', defaults['element']),
            recipe.get('kinematics', defaults['kinematics']),
            mesh_level='element' not in recipe and 'kinematics' not in recipe)
        if problem:
            if 'element' in recipe or 'kinematics' in recipe:
                errors.append(f"{ctx}: {problem}")
            return errors
        cls = ElementRegistry.get(name) if name else None
        refs = cls.REFERENCE_KWARGS if cls is not None else Element.REFERENCE_KWARGS
        for kw in refs:
            if recipe.get(kw) is not None:
                problem = _normalize_id(recipe, kw, f"{ctx}.{kw}")
                if problem:
                    errors.append(problem)
        strict = {k: v for k, v in recipe.items()
                  if k not in ignore and k != 'element' and k not in refs
                  and k not in self._MESH_OPTIONAL and k not in self._MESH_RECIPE}
        if cls is not None and strict:
            supplied = _ELEMENT_SUPPLIED | set(self._MESH_OPTIONAL) | set(refs)
            errors.extend(f"{ctx}: {cls.__name__}: {p}"
                          for p in check_arguments(cls, strict, supplied=supplied))
        return errors

    def _mesh_file_problems(self, data: dict) -> list:
        """Un archivo de malla (``mesh: placa.msh``) que no existe, al leer
        (ADR 0049, paso 3b; adelantado del paso 5)."""
        mesh_decl = data.get('mesh')
        if not isinstance(mesh_decl, str) or not mesh_decl:
            return []
        path = self._mesh_path(mesh_decl)
        if os.path.exists(path):
            return []
        return [f"mesh: no existe el archivo {mesh_decl!r} (se buscó en {path})."]

    def _mesh_path(self, mesh_file: str) -> str:
        """Ruta del archivo de malla ``mesh_file``, relativa a la carpeta del
        YAML; sin la extensión ``.msh`` si sólo así existe."""
        base_dir = os.path.dirname(self.filepath)
        path = os.path.join(base_dir, mesh_file)
        if not os.path.exists(path):
            bare = os.path.join(base_dir, mesh_file.replace('.msh', ''))
            if os.path.exists(bare):
                path = bare
        return path

    def _parse_nodes(self, data: dict):
        nodes_data = data.get('nodes', [])
        if not nodes_data:
            return
        if not isinstance(nodes_data, list):
            raise ValueError("El bloque 'nodes' debe ser una lista de diccionarios.")  # clase C: inalcanzable, _validate lo rechaza
        errors = []
        for i, node_dict in enumerate(nodes_data):
            _, problems = try_build(f"nodes[{i}] (id={node_dict['id']})", self.domain.add_node,
                                    node_dict['id'], node_dict['coords'])
            errors += problems
        if errors:
            raise YamlValidationError(errors)

    def _check_reference_geometry(self, data: dict) -> None:
        """Fase (iii): coordenadas finitas de todos los nodos y ``det J > 0``
        en los puntos de integración de la configuración de referencia
        (ADR 0049, paso 3b), antes de calcular. Con una malla (``mesh``) que
        pasa la comprobación, su resumen de calidad en el registro."""
        from solidum.mesh.quality import checked_reference_geometry
        problems = checked_reference_geometry(self.domain, log_quality=bool(data.get('mesh')))
        if problems:
            raise YamlValidationError(problems)

    def _parse_families(self, data: dict):
        """Construye los objetos de cada familia a partir de su sección (ADR
        0020, P2). Cada familia tiene registro propio porque su contrato
        difiere (``compute_stress(ε)``, ``compute_flux(∇T)``, ley de
        sección…) y así dos familias no comparten el espacio de nombres de
        ``type``.

        Las familias se construyen **en orden de definición**. Un objeto cuya
        clase declara el método de clase ``from_yaml(data, resolve)`` se
        construye con él (ADR 0021 §2): así resuelve las referencias a
        objetos de familias ya construidas que lleva anidadas (una sección
        por fibras referencia materiales dentro de sus parches). El resto se
        construye con ``cls(**datos)``. Cada objeto se construye con
        :func:`~solidum.core.errors.try_build`: los errores de todos se
        acumulan, con su lugar (``materials[2] (id=3): …``), y se lanzan
        juntos como :class:`YamlValidationError` al final. Un objeto que
        referencia a otro declarado pero fallido no añade un error más
        (:class:`~solidum.core.errors.FailedReference`).
        """
        errors: list = []
        self._built_families: set = set()
        self._declared_ids = {
            fam.YAML_SECTION: {m['id'] for m in (data.get(fam.YAML_SECTION) or [])}
            for fam in Registry.families()}
        # Objetos cuya construcción falló con un error anotado, y señales
        # «referencia a un objeto fallido» emitidas por el resolutor.
        self._failed_objects: set = set()
        self._failed_references: list = []
        for fam in Registry.families():
            objects = self.family_objects.setdefault(fam.YAML_SECTION, {})
            for i, mat_data in enumerate(data.get(fam.YAML_SECTION, []) or []):
                kwargs = {k: v for k, v in mat_data.items() if k not in ('id', 'type')}
                where = f"{fam.YAML_SECTION}[{i}] (id={mat_data['id']})"
                builder = getattr(fam.get(mat_data['type']), 'from_yaml', None)
                if callable(builder):
                    obj, problems = try_build(where, builder, kwargs, self._resolver())
                else:
                    obj, problems = try_build(where, fam.create, mat_data['type'], **kwargs)
                if obj is not None:
                    objects[mat_data['id']] = obj
                elif problems:
                    self._failed_objects.add((fam.YAML_SECTION, mat_data['id']))
                errors += problems
            self._built_families.add(fam.YAML_SECTION)
        self._check_failed_references(errors)
        if errors:
            raise YamlValidationError(errors)

    def _check_failed_references(self, errors: list) -> None:
        """Una señal «referencia a un objeto fallido» calla un componente:
        sólo vale si el error de ese objeto está en la lista de la misma fase.
        Si no, es un fallo de Solidum, nunca un componente que desaparece en
        silencio (revisión del diff del paso 3a, H1)."""
        if self.__dict__.get('_failed_references') and not errors:
            raise RuntimeError(f"Referencias a objetos fallidos sin error anotado: "  # clase C: invariante del lector (la señal sin su error)
                               f"{self._failed_references}.")

    def _resolver(self):
        """Función ``resolve(registro, id, contexto)`` que recibe
        ``from_yaml``: devuelve el objeto de id ``id`` de la familia
        ``registro``, que debe estar ya construida. Una referencia inválida
        lanza :class:`~solidum.core.errors.InvalidParameterError` con el
        ``contexto`` (``patches[0].material: …``): el envoltorio de
        ``from_yaml`` le antepone el componente y :func:`try_build`, el lugar
        del YAML. Una referencia a un objeto declarado cuya construcción falló
        lanza :class:`~solidum.core.errors.FailedReference`: su error ya está
        en la lista."""
        def resolve(registry, ident, context: str):
            section = getattr(registry, 'YAML_SECTION', None)
            if section is None:
                raise RuntimeError(f"{context}: {getattr(registry, '__name__', registry)} no es una "  # clase C: el from_yaml pide un registro sin sección (error del componente)
                                   f"familia con sección YAML; no se puede referenciar por id.")
            if section not in self._built_families:
                raise RuntimeError(f"{context}: la familia '{section}' todavía no está construida; "  # clase C: el orden de las familias lo fija el registro (error del componente)
                                   f"sólo se pueden referenciar familias definidas antes.")
            objects = self.family_objects.get(section, {})
            declared = self._declared_ids.get(section, set())
            # Un booleano no es un id, aunque en Python True == 1: sin esta
            # guarda 'displaces: true' (leído como una bandera) resolvería en
            # silencio al objeto de id 1.
            if isinstance(ident, bool):
                raise InvalidParameterError(
                    f"{context}: {ident!r} no es un id de {registry.YAML_LABEL}: se "
                    f"esperaba el id de un objeto declarado en '{section}' (ids "
                    f"declarados: {sorted(declared, key=str)}).")
            hashable = isinstance(ident, Hashable)
            if hashable and ident in objects:
                return objects[ident]
            if hashable and (section, ident) in self._failed_objects:
                # Su error ya está en la lista: no se añade otro en cadena.
                self._failed_references.append(f"{context}: {section} {ident!r}")
                raise FailedReference(f"{context}: {section} {ident!r} no se pudo construir.")
            if hashable and ident in declared:
                raise RuntimeError(f"{context}: {section} {ident!r} está declarado pero no se "  # clase C: invariante del lector (declarado, ni construido ni fallido con su error)
                                   f"construyó ni tiene un error anotado.")
            raise InvalidParameterError(
                f"{context}: referencia a {registry.YAML_LABEL} inexistente "
                f"({ident!r}): no está declarado en '{section}' (ids "
                f"declarados: {sorted(declared, key=str)}).")
        return resolve

    def _parse_mesh_or_elements(self, data: dict):
        mesh_file = data.get('mesh', None)
        if isinstance(mesh_file, dict) and 'structured' in mesh_file:
            self._parse_structured_mesh(mesh_file['structured'], data)
        elif mesh_file:
            from solidum.utils.gmsh_parser import GmshParser
            base_dir = os.path.dirname(self.filepath)
            if isinstance(mesh_file, dict) or str(mesh_file).lower().endswith('.geo'):
                # Malla generada con Gmsh desde la geometría (ADR 0035).
                from pathlib import Path as _Path
                from solidum.mesh.gmsh_geometry import mesh_from_geometry, options_from_block
                block = mesh_file if isinstance(mesh_file, dict) else {'geometry': mesh_file}
                # Sus mensajes ya dicen 'mesh.geometry' o 'mesh.parameters'.
                made, problems = try_build(
                    None, mesh_from_geometry, options_from_block(block, _Path(base_dir or ".")))
                if made is None:
                    raise YamlValidationError(problems)
                mesh_path = str(made)
            else:
                mesh_path = self._mesh_path(mesh_file)

            defaults = self._mesh_defaults(data)
            errors = []
            default_spec = self._mesh_spec({}, defaults, 'mesh', errors)
            group_specs = {
                name: self._mesh_spec(props or {}, defaults,
                                      f"mesh_physical_groups[{name!r}]", errors)
                for name, props in (data.get('mesh_physical_groups') or {}).items()
            }
            if errors:
                raise YamlValidationError(errors)

            # Un problema por receta que falla, ya con el lugar de la receta
            # ('where' de _mesh_spec): no se antepone otro.
            domain, problems = try_build(None, GmshParser(mesh_path, where='mesh').parse,
                                         default_spec, group_specs)
            if domain is None:
                raise YamlValidationError(problems)
            self.domain = domain
        else:
            elements_data = data.get('elements', [])
            if not isinstance(elements_data, list):
                if elements_data:
                    raise ValueError("El bloque 'elements' debe ser una lista de diccionarios.")  # clase C: inalcanzable, _validate lo rechaza
                return
            errors = []
            for i, elem_dict in enumerate(elements_data):
                e_type = elem_dict['type']
                nodes = [self.domain.get_node(nid) for nid in elem_dict['nodes']]
                # `quadrature` viaja como CLAVE del registro: todos los
                # elementos (2D, 3D y térmicos) la resuelven en su
                # constructor vía ``resolve_quadrature`` y guardan
                # ``quadrature_key`` para diagnósticos. Materializarla aquí
                # como tupla rompía los sólidos 3D (auditoría 2026-09-22).
                kwargs = {k: v for k, v in elem_dict.items() if k not in ('id', 'type', 'nodes')}
                # Cada referencia declarada por el elemento se sustituye
                # por el objeto de su familia (ADR 0020, P3).
                for kw, fam in ElementRegistry.get(e_type).REFERENCE_KWARGS.items():
                    if kw in kwargs:
                        kwargs[kw] = self.family_objects[fam.YAML_SECTION][kwargs[kw]]
                # El lugar sin el id: el constructor ya pone 'Quad4(id=4)'.
                element, problems = try_build(f"elements[{i}]", ElementRegistry.create, e_type,
                                              element_id=elem_dict['id'], nodes=nodes, **kwargs)
                if element is None:
                    errors += problems
                    continue
                self.domain.add_element(element)
            if errors:
                raise YamlValidationError(errors)

    def _mesh_defaults(self, data: dict) -> dict:
        """Valores por omisión de las recetas de la malla. Sin
        ``mesh_material``, el material es el id 1, pero sólo si una receta lo
        usa (``material_declared``; ADR 0049, paso 3b)."""
        return {
            'element': data.get('mesh_element'),
            'material': data.get('mesh_material', 1),
            'material_declared': 'mesh_material' in data,
            'thickness': data.get('mesh_thickness', 1.0),
            # Sin 'mesh_quadrature', cada elemento usa su regla por omisión
            # (Quad4 2x2, Quad8/Quad9 3x3, Tri6 tri_3, sólidos 3D la suya).
            'quadrature': data.get('mesh_quadrature'),
            'kinematics': data.get('mesh_kinematics'),
        }

    def _parse_structured_mesh(self, structured: dict, data: dict) -> None:
        """Malla estructurada por bloques (ADR 0037)."""
        from solidum.mesh.structured_blocks import build_structured_mesh
        defaults = self._mesh_defaults(data)
        errors: list = []

        def recipe(props, ctx):
            spec = self._mesh_spec(props, defaults, ctx, errors)
            if not spec:
                return None
            if spec['element'] is None:
                errors.append(f"{ctx}: falta 'element' (en el bloque o 'mesh_element').")
                return None
            if spec.get('unresolved'):
                errors.append(f"{ctx}: {spec['unresolved']}")
                return None
            accepted, var_kw = accepted_arguments(ElementRegistry.get(spec['element']))
            kwargs = dict(spec['kwargs'])
            kwargs.update({k: v for k, v in spec['optional'].items()
                           if v is not None and (var_kw or k in accepted)})
            return spec['element'], kwargs

        domain = build_structured_mesh(structured, recipe, errors)
        if errors:
            raise YamlValidationError(errors)
        self.domain = domain

    # Claves de un grupo físico que no son argumentos estrictos del elemento.
    _MESH_OPTIONAL = ('thickness', 'quadrature')
    # Opciones de la receta que no pasan al constructor: la cinemática elige
    # la clase (ADR 0046 punto 1).
    _MESH_RECIPE = ('kinematics',)

    def _mesh_spec(self, props: dict, defaults: dict, ctx: str, errors: list) -> dict:
        """Receta de elemento para las celdas gmsh de un grupo físico, o de la
        malla entera (ADR 0020, P7).

        ``element`` elige el tipo (por omisión, el de la celda gmsh: Quad4 o
        Tri3); sus referencias (``REFERENCE_KWARGS``) se buscan en la familia
        que el elemento declara, con ``mesh_material`` como ``material`` por
        omisión; ``thickness`` y ``quadrature`` se pasan sólo si el
        constructor los acepta; el resto de claves son parámetros del
        elemento y se validan contra su firma.

        ``kinematics`` (``mesh_kinematics`` por omisión): ``small_strain`` (los
        elementos tal cual) o ``total_lagrangian``, que cambia cada sólido por
        su variante de Lagrangiano total (``Quad4`` → ``Quad4TL``; ADR 0046
        punto 1), también el elemento por omisión de cada celda gmsh."""
        kinematics = props.get('kinematics', defaults.get('kinematics'))
        element, _, problem = recipe_element(props.get('element', defaults['element']), kinematics,
                                             mesh_level=not props)
        if problem:
            errors.append(f"{ctx}: {problem}")
            return {}
        cls = ElementRegistry.get(element) if element is not None else None
        refs = cls.REFERENCE_KWARGS if cls is not None else Element.REFERENCE_KWARGS

        kwargs = {}
        unresolved = None
        for kw, fam in refs.items():
            ident = props.get(kw, defaults['material'] if kw == 'material' else None)
            if ident is None:
                if cls is not None and required_argument(cls, kw):
                    errors.append(f"{ctx}: falta '{kw}' para el elemento '{element}'.")
                continue
            objects = self.family_objects.get(fam.YAML_SECTION, {})
            if ident not in objects:
                text = (f"{ctx}: {kw}={ident!r} no existe en '{fam.YAML_SECTION}' "
                        f"(ids declarados: {sorted(objects, key=str)}).")
                if kw == 'material' and kw not in props and not defaults.get('material_declared'):
                    # El material implícito (id 1) sólo es error si la receta
                    # se usa: una malla de Gmsh cuyos grupos declaran cada uno
                    # su material no lo necesita (ADR 0049, paso 3b).
                    unresolved = (f"falta 'material' (en la receta o en "
                                  f"'mesh_material'); el id 1 por omisión no existe en "
                                  f"'{fam.YAML_SECTION}' (ids declarados: "
                                  f"{sorted(objects, key=str)}).")
                    continue
                errors.append(text)
                continue
            kwargs[kw] = objects[ident]

        strict = {k: v for k, v in props.items()
                  if k != 'element' and k not in refs and k not in self._MESH_OPTIONAL
                  and k not in self._MESH_RECIPE}
        if strict and cls is None:
            errors.append(
                f"{ctx}: parámetros {sorted(strict)} sin 'element'. Sin él sólo se "
                f"admiten {sorted(('element', *refs, *self._MESH_OPTIONAL, *self._MESH_RECIPE))}."
            )
        kwargs.update(strict)

        quadrature = props.get('quadrature', defaults['quadrature'])
        if quadrature is not None:
            self._get_quadrature(quadrature)        # valida la clave y avisa del 1x1
        optional = {'thickness': float(props.get('thickness', defaults['thickness'])),
                    'quadrature': quadrature}
        # Sólo un 'element' escrito en el propio grupo convierte en elementos
        # sus celdas de contorno (p. ej. barras de línea dentro de un sólido);
        # el heredado de 'mesh_element' no. 'where' es el lugar de la receta
        # en los mensajes del lector de Gmsh.
        return {'element': element, 'kwargs': kwargs, 'optional': optional,
                'explicit_element': 'element' in props, 'kinematics': kinematics,
                'where': ctx, 'unresolved': unresolved}

    def _parse_node_selectors(self, data: dict) -> None:
        """Fase (v): apoyos, cargas puntuales y masas de nudo del nivel raíz,
        por el resolutor de selectores (ADR 0049, punto 8). Los tres son
        independientes y sus problemas salen juntos (revisión del plan del
        paso 5, T13); con alguno no se aplica nada. Los apoyos van al dominio
        (``fix_dof``, el último gana: por nodo, por coordenada, por grupo), las
        masas también (se suman en el orden de :attr:`_NODAL_MASS_BLOCKS`) y
        las cargas puntuales quedan como ternas en el orden en que se suman
        (:meth:`get_external_forces`)."""
        bcs, problems = self._resolve_node_blocks(data, self._BC_BLOCKS, "", additive=False,
                                                  what="el apoyo")
        loads, more = self._resolve_node_blocks(data, self._POINT_LOAD_BLOCKS, "",
                                                additive=True, what="la carga")
        problems += more
        masses, more = self._resolve_nodal_masses(data)
        problems += more
        if problems:
            raise YamlValidationError(problems)
        for node, dof, value in bcs:
            node.fix_dof(dof, value)
        self.point_load_targets = loads
        for node_id, values in masses:
            self.domain.add_nodal_mass(node_id, **values)

    def _entry_nodes(self, entry: dict, kind: str, where: str) -> tuple[list, list]:
        """Nodos del selector de una entrada (ya con su forma comprobada)."""
        if kind == 'id':
            return nodes_by_id(self.domain, entry['node_id'], where)
        if kind == 'coord':
            return nodes_by_coord(self.domain, entry, where)
        return nodes_by_group(self.domain, entry['group_name'], where)

    def _resolve_node_blocks(self, data: dict, blocks: dict, prefix: str, *,
                             additive: bool, what: str) -> tuple[list, list]:
        """Ternas ``(nodo, dof, valor)`` de los ``blocks`` de ``data`` (el
        nivel raíz o una etapa, con ``prefix``), en el orden de la tabla y,
        dentro de cada entrada, nodo a nodo. ``additive``: quien las usa suma
        lo declarado en cada nodo (cargas y masas), así que seleccionar las dos
        copias de un nodo separado por una interfaz es un error (revisión del plan del paso 5, T4).
        Sin ``additive`` (los apoyos), cada grado de libertad toma un solo
        valor: el mismo grado de libertad con dos valores distintos es un error
        (decisión D14 del ADR 0049); el mismo valor dos veces vale (una esquina
        en dos grupos empotrados). Un nodo que dos selecciones (por coordenada
        o por grupo) prescriben distinto, la esquina de dos bordes con
        temperaturas distintas, lo decide una entrada por nodo, con una línea
        del registro (:func:`~solidum.utils.node_selection.prescribed_value_decisions`)."""
        targets, problems = [], []
        given: dict = {}        # (nodo, dof) -> [(valor, lugar, por nodo)], en orden
        selected: dict = {}     # lugar de una selección -> ids de sus nodos
        for block, kind in blocks.items():
            entries, more = self._node_block_entries(data.get(block), block, prefix)
            problems += more
            for where, entry in entries:
                # Forma y resolución en una sola función: lo que no viene de la
                # lectura (una etapa de un guion) también se comprueba (revisión
                # del diff del paso 5a, V3).
                more = self._node_entry_problems(entry, block, kind, where, set(),
                                                 in_stage=bool(prefix))
                if more:
                    problems += more
                    continue
                nodes, more = self._entry_nodes(entry, kind, where)
                if not more:
                    split = split_problem(self.domain, nodes, where, by_id=kind == 'id',
                                          additive=additive, what=what)
                    more = [split] if split else []
                if not more:
                    values = {k: v for k, v in entry.items() if k not in self._ANY_SELECTOR_KEY}
                    found, more = dof_targets(nodes, values, where)
                    targets += found
                    if not additive:
                        for node, dof, value in found:
                            given.setdefault((node.id, dof), []).append(
                                (value, where, kind == 'id'))
                        if kind != 'id':
                            selected[where] = {node.id for node in nodes}
                problems += more
        if not additive:
            decided, more, notes = prescribed_value_decisions(given, selected)
            problems += more
            if decided and not problems:
                targets = [(node, dof, value) for node, dof, value in targets
                           if decided.get((node.id, dof), value) == value]
                for note in notes:
                    _log.info(f"Apoyo decidido por nodo: {note}")
        return targets, problems

    def _resolve_nodal_masses(self, data: dict) -> tuple[list, list]:
        """Masas concentradas en nudos (ADR 0024).

        Sintaxis YAML::

            nodal_masses:
              - {node_id: 5, ux: 12.0e3, uy: 12.0e3}       # masa [kg]
              - {node_id: 9, ux: 12.0e3, rz: 4.0e3}        # rz: inercia [kg·m²]
            nodal_masses_by_group:                          # cada nodo del grupo
              - {group_name: piso_1, ux: 1.5e3, uy: 1.5e3}
            nodal_masses_by_coord:                          # cada nodo que casa
              - {loc: y_max, ux: 800.0}
              - {coord: y, val: 3.0, ux: 800.0}

        Con ``*_by_group`` y ``*_by_coord``, **cada** nodo seleccionado recibe
        la masa indicada (como ``point_loads_by_group``), no una parte de
        ella. Varias entradas sobre el mismo nodo se suman. Devuelve
        ``([(id del nodo, {dof: masa})], problemas)`` en el orden de suma."""
        targets, problems = [], []
        for block, kind in self._NODAL_MASS_BLOCKS.items():
            entries, more = self._node_block_entries(data.get(block), block, "")
            problems += more
            for where, entry in entries:
                more = self._node_entry_problems(entry, block, kind, where, set())
                if more:
                    problems += more
                    continue
                masses = {k: float(v) for k, v in entry.items() if k not in self._ANY_SELECTOR_KEY}
                nodes, more = self._entry_nodes(entry, kind, where)
                if not more:
                    split = split_problem(self.domain, nodes, where, by_id=kind == 'id',
                                          additive=True, what="la masa")
                    more = [split] if split else []
                if not more:
                    _, more = dof_targets(nodes, masses, where)
                if more:
                    problems += more
                    continue
                targets.extend((node.id, masses) for node in nodes)
        return targets, problems

    @staticmethod
    def _validate_constraints_shape(block) -> list:
        """Forma del bloque ``constraints`` (ADR 0032): lista de entradas
        ``{type, …}`` con un ``type`` registrado en ``ConstraintRegistry``.
        Los parámetros de cada tipo los valida su clase al construirse."""
        if block is None:
            return []
        if not isinstance(block, list):
            return ["constraints: debe ser una lista de entradas {type, ...}."]
        errors = []
        names = ConstraintRegistry.names()
        for i, entry in enumerate(block):
            ctx = f"constraints[{i}]"
            if not isinstance(entry, dict):
                errors.append(f"{ctx}: cada entrada debe ser un diccionario.")
            elif 'type' not in entry:
                errors.append(f"{ctx}: falta 'type' (admitidos: {names}).")
            elif entry['type'] not in names:
                errors.append(f"{ctx}: tipo {entry['type']!r} no registrado (admitidos: {names}).")
        return errors

    # Claves de una entrada de ``interfaces`` (ADR 0043 §6).
    _INTERFACE_KEYS = ('name', 'pair', 'split', 'material', 'integration', 'element')

    @classmethod
    def _validate_interfaces_shape(cls, block, material_ids: set, has_mesh: bool) -> list:
        """Forma del bloque ``interfaces``: lista de entradas ``{name, pair |
        split, material, integration}``. Lo que depende de la malla (grupos,
        pares, lados interiores) lo comprueba la creación de las interfaces."""
        if block is None:
            return []
        if not isinstance(block, list):
            return ["interfaces: debe ser una lista de entradas {name, pair o split, material}."]
        from solidum.elements.interface import INTEGRATIONS
        errors = []
        if block and not has_mesh:
            errors.append("interfaces: necesitan una malla con grupos ('mesh'); los bloques "
                          "'nodes'/'elements' no tienen grupos.")
        names = set()
        for i, entry in enumerate(block):
            ctx = f"interfaces[{i}]"
            if not isinstance(entry, dict):
                errors.append(f"{ctx}: cada entrada debe ser un diccionario.")
                continue
            unknown = sorted(str(k) for k in entry if k not in cls._INTERFACE_KEYS)
            if unknown:
                errors.append(f"{ctx}: claves desconocidas {unknown}; se admiten "
                              f"{list(cls._INTERFACE_KEYS)}.")
            name = entry.get('name')
            if not isinstance(name, str) or not name:
                errors.append(f"{ctx}: falta 'name' (nombre de la interfaz; da los grupos "
                              f"<name>_a y <name>_b).")
            elif name in names:
                errors.append(f"{ctx}: nombre repetido ({name!r}).")
            else:
                names.add(name)
            ctx = f"interfaces[{i}] ({name})" if isinstance(name, str) else ctx
            kinds = [k for k in ('pair', 'split') if k in entry]
            if len(kinds) != 1:
                errors.append(f"{ctx}: declare exactamente uno de 'pair: [grupo_a, grupo_b]' (dos "
                              f"caras de contorno) o 'split: grupo' (lados interiores).")
            elif kinds[0] == 'pair':
                pair = entry['pair']
                if (not isinstance(pair, list) or len(pair) != 2
                        or not all(isinstance(g, str) for g in pair)):
                    errors.append(f"{ctx}: 'pair' debe ser una lista de dos nombres de grupo "
                                  f"[grupo_a, grupo_b]; se encontró {pair!r}.")
            else:
                split = entry['split']
                if not (isinstance(split, str) or (isinstance(split, list) and split
                                                   and all(isinstance(g, str) for g in split))):
                    errors.append(f"{ctx}: 'split' debe ser un nombre de grupo o una lista de "
                                  f"nombres; se encontró {split!r}.")
            if 'material' not in entry:
                errors.append(f"{ctx}: falta 'material' (id de 'interface_materials').")
            elif (_normalize_id(entry, 'material', "material")
                  or entry['material'] not in material_ids):
                errors.append(f"{ctx}: material={entry['material']!r} no está declarado en "
                              f"'interface_materials' (ids: {sorted(material_ids, key=str)}).")
            integration = entry.get('integration', 'nodal')
            if not isinstance(integration, str) or integration not in INTEGRATIONS:
                errors.append(f"{ctx}: integration={integration!r}; se admite uno de "
                              f"{list(INTEGRATIONS)}.")
            if 'element' in entry:
                from solidum.registry import ElementRegistry
                from solidum.elements.interface import InterfaceElement
                el = entry['element']
                el_cls = ElementRegistry.get(el) if ElementRegistry.has(el) else None
                if not (isinstance(el_cls, type) and issubclass(el_cls, InterfaceElement)):
                    errors.append(f"{ctx}: element={el!r} no es un elemento de interfaz "
                                  f"registrado (opcional; por omisión, el de las caras).")
        return errors

    def _parse_interfaces(self, data: dict) -> None:
        """Crea los elementos de interfaz del bloque ``interfaces`` (ADR 0043
        §6), justo después de la malla y antes de ``constraints``: una barra
        embebida debe atar sus restricciones a los nodos ya separados. Lo
        creado queda en :attr:`applied_interfaces`, en el orden del bloque."""
        from solidum.mesh.interfaces import pair_interfaces, split_interfaces
        self.applied_interfaces = []
        errors = []
        for i, entry in enumerate(data.get('interfaces') or []):
            where = f"interfaces[{i}] ({entry['name']})"
            kwargs = dict(name=entry['name'], integration=entry.get('integration', 'nodal'),
                          element=entry.get('element'))
            law = self.family_objects['interface_materials'][entry['material']]
            if 'pair' in entry:
                made, problems = try_build(where, pair_interfaces, self.domain, *entry['pair'],
                                           law, **kwargs)
            else:
                made, problems = try_build(where, split_interfaces, self.domain, entry['split'],
                                           law, **kwargs)
            if made is None:
                errors += problems
                continue
            self.applied_interfaces.append(made)
        if errors:
            raise YamlValidationError(errors)

    def _split_copies(self, node_id):
        """Ids de todas las copias si ``node_id`` es uno de los nodos que
        duplicó ``split`` (ADR 0043 §6); si no, ``None``."""
        return self.domain.split_copies(node_id)

    def _split_node_error(self, node_id, ctx: str) -> str | None:
        """Error de una referencia por id a un nodo duplicado por ``split``:
        no dice de qué lado es (el texto del resolutor de selectores)."""
        return split_id_problem(self.domain, node_id, ctx)

    def _parse_constraints(self, data: dict) -> None:
        """Aplica los generadores de restricciones del bloque ``constraints``
        (ADR 0032) sobre los elementos ya creados. Lo que cada uno creó
        queda en :attr:`applied_constraints`, en el orden del bloque."""
        self.applied_constraints = []
        errors = []
        for i, entry in enumerate(data.get('constraints') or []):
            # El lugar sin el tipo: el constructor y 'apply' ya lo nombran
            # ('EmbeddedReinforcement: …').
            where = f"constraints[{i}]"
            cls = ConstraintRegistry.get(entry['type'])
            kwargs = {k: v for k, v in entry.items() if k != 'type'}
            builder = getattr(cls, 'from_yaml', None)
            if callable(builder):
                obj, problems = try_build(where, builder, kwargs, self._resolver())
            else:
                obj, problems = try_build(where, cls, **kwargs)
            if obj is not None:
                # Tras un error, 'apply' deja el dominio a medio modificar (no
                # es atómico): el lector lo descarta al lanzar al final.
                made, problems = try_build(where, obj.apply, self.domain)
                if made is not None:
                    self.applied_constraints.append(made)
            errors += problems
        self._check_failed_references(errors)
        if errors:
            raise YamlValidationError(errors)

    # Claves de una entrada de ``linear_constraints`` y de sus referencias
    # a grados de libertad. Una clave fuera de estas listas es casi siempre
    # una errata (``G: 5`` por ``g: 5``) que dejaría correr el modelo con el
    # valor por omisión: se rechaza.
    _LC_KEYS = ('slave', 'masters', 'coefficients', 'g')
    _LC_REF_KEYS = ('node', 'dof')

    @staticmethod
    def _is_finite_number(value) -> bool:
        return (isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, bool) and bool(np.isfinite(value)))

    @classmethod
    def _validate_linear_constraints_shape(cls, block, known_node_ids: set) -> list:
        """Errores de forma y de tipo del bloque ``linear_constraints``.

        Comprueba que el bloque sea una lista de entradas con las claves
        ``slave``, ``masters``, ``coefficients`` y ``g`` (ninguna otra), que
        las referencias sean ``{node, dof}``, que los coeficientes y ``g`` sean
        números finitos y, si el YAML declara ``nodes``, que los nodos
        existan. Lo que depende del modelo construido lo comprueba
        :meth:`_parse_linear_constraints`."""
        if block is None:
            return []
        if not isinstance(block, list):
            return [
                "'linear_constraints' debe ser una lista de restricciones, cada una "
                "de la forma '- slave: {node: <id>, dof: <nombre>}' con 'masters', "
                f"'coefficients' y, opcionalmente, 'g'; se encontró {type(block).__name__}."
            ]
        errors = []
        for i, lc in enumerate(block):
            ctx = f"linear_constraints[{i}]"
            if not isinstance(lc, dict):
                errors.append(f"{ctx}: cada entrada debe ser un diccionario.")
                continue
            unknown = sorted(str(k) for k in lc if k not in cls._LC_KEYS)
            if unknown:
                errors.append(
                    f"{ctx}: claves desconocidas {unknown}. Admitidas: {list(cls._LC_KEYS)}."
                )
            if 'slave' not in lc:
                errors.append(f"{ctx}: falta el campo obligatorio 'slave'.")
            else:
                errors.extend(cls._check_dof_ref(lc['slave'], f"{ctx}.slave", known_node_ids))
            masters = lc.get('masters', [])
            coefficients = lc.get('coefficients', [])
            if not isinstance(masters, list) or not isinstance(coefficients, list):
                errors.append(f"{ctx}: 'masters' y 'coefficients' deben ser listas.")
            else:
                if len(masters) != len(coefficients):
                    errors.append(
                        f"{ctx}: 'masters' ({len(masters)}) y 'coefficients' "
                        f"({len(coefficients)}) deben tener la misma longitud."
                    )
                for j, m in enumerate(masters):
                    errors.extend(cls._check_dof_ref(m, f"{ctx}.masters[{j}]", known_node_ids))
                for j, c in enumerate(coefficients):
                    if not cls._is_finite_number(c):
                        errors.append(
                            f"{ctx}.coefficients[{j}]: debe ser un número finito, "
                            f"se encontró {c!r}."
                        )
            if 'g' in lc and not cls._is_finite_number(lc['g']):
                errors.append(f"{ctx}: 'g' debe ser un número finito, se encontró {lc['g']!r}.")
        return errors

    @classmethod
    def _check_dof_ref(cls, ref, ctx: str, known_node_ids: set) -> list:
        """Errores de una referencia ``{node, dof}`` de ``linear_constraints``."""
        if not isinstance(ref, dict) or 'node' not in ref or 'dof' not in ref:
            return [f"{ctx}: debe ser {{node: <id>, dof: <nombre>}}, se encontró {ref!r}."]
        errors = []
        unknown = sorted(str(k) for k in ref if k not in cls._LC_REF_KEYS)
        if unknown:
            errors.append(
                f"{ctx}: claves desconocidas {unknown}. Admitidas: {list(cls._LC_REF_KEYS)}."
            )
        if not isinstance(ref['dof'], str):
            errors.append(
                f"{ctx}: 'dof' debe ser el nombre de un grado de libertad ('ux', 'T'…), "
                f"se encontró {ref['dof']!r}."
            )
        # La regla única del id (un booleano no es un id; 3.0 vale 3).
        if (problem := _normalize_id(ref, 'node', f"{ctx}: 'node'")):
            errors.append(problem)
        elif known_node_ids and ref['node'] not in known_node_ids:
            errors.append(f"{ctx}: 'node={ref['node']}' no existe en el bloque 'nodes'.")
        return errors

    def _parse_linear_constraints(self, data: dict):
        """Restricciones afines lineales MPC (ADR 0004 fase 2).

        Sintaxis YAML::

            linear_constraints:
              - slave:  {node: 3, dof: uy}
                masters:
                  - {node: 2, dof: uy}
                  - {node: 2, dof: rz}
                coefficients: [1.0, 0.5]
                g: 0.0          # opcional, default 0.0

        Casos de uso típicos: apoyo en plano oblicuo, periodicidad, unión
        rígida master-slave, simetrías no alineadas con ejes globales.

        Se ejecuta con los elementos y los apoyos ya construidos (también
        desde una malla gmsh) y valida lo que la forma del YAML no puede
        decir: que cada nodo exista y tenga el grado de libertad nombrado,
        que el esclavo no tenga además un apoyo, que no figure entre sus
        propios maestros, que no se declare dos veces con restricciones
        distintas y que las cadenas maestro-esclavo no formen ciclos. Todos
        los errores se acumulan en un único ``YamlValidationError`` que
        nombra la entrada y el par (nodo, dof); antes aparecían de uno en
        uno al ensamblar, con números de ecuación internos.
        """
        errors = []
        entries = []
        declared = {}   # esclavo (nodo, dof) → (índice, maestros, coeficientes, g)
        for i, lc in enumerate(data.get('linear_constraints') or []):
            ctx = f"linear_constraints[{i}]"
            slave = (lc['slave']['node'], lc['slave']['dof'])
            masters = [(m['node'], m['dof']) for m in lc.get('masters', [])]
            coefficients = [float(c) for c in lc.get('coefficients', [])]
            g = float(lc.get('g', 0.0))
            errors.extend(self._check_constraint_dofs(ctx, slave, masters))
            if slave in masters:
                errors.append(
                    f"{ctx}: el esclavo {self._dof_label(slave)} figura entre sus "
                    f"propios maestros."
                )
            previous = declared.get(slave)
            if previous is None:
                declared[slave] = (i, masters, coefficients, g)
            elif previous[1:] != (masters, coefficients, g):
                errors.append(
                    f"{ctx}: el esclavo {self._dof_label(slave)} ya está declarado en "
                    f"linear_constraints[{previous[0]}] con otra restricción; un grado "
                    f"de libertad sólo puede ser esclavo de una restricción."
                )
            entries.append((slave, masters, coefficients, g))
        errors.extend(self._constraint_cycles(declared))
        if errors:
            raise YamlValidationError(errors)

        for slave, masters, coefficients, g in entries:
            self.domain.add_linear_constraint(
                slave=slave, masters=masters, coefficients=coefficients, g=g,
            )

    @staticmethod
    def _dof_label(ref: tuple) -> str:
        return f"(nodo {ref[0]}, '{ref[1]}')"

    def _check_constraint_dofs(self, ctx: str, slave: tuple, masters: list) -> list:
        """Errores de existencia de los grados de libertad de una restricción
        y del apoyo redundante en el esclavo, sobre el modelo construido."""
        errors = []
        for role, ref in [('esclavo', slave)] + [('maestro', m) for m in masters]:
            node = self.domain.get_node(ref[0])
            split_error = self._split_node_error(ref[0], f"{ctx}: el {role} {self._dof_label(ref)}")
            if split_error:
                errors.append(split_error)
            elif node is None:
                errors.append(f"{ctx}: el {role} {self._dof_label(ref)} no existe: "
                              f"no hay ningún nodo {ref[0]} en el modelo.")
            elif ref[1] not in node.dofs:
                errors.append(
                    f"{ctx}: el {role} {self._dof_label(ref)} no existe: el nodo "
                    f"{ref[0]} tiene los grados de libertad {sorted(node.dofs)}."
                )
            elif role == 'esclavo' and ref[1] in node.boundary_conditions:
                errors.append(
                    f"{ctx}: el esclavo {self._dof_label(ref)} tiene además un apoyo "
                    f"({ref[1]} = {node.boundary_conditions[ref[1]]}), y un grado de "
                    f"libertad no puede ser esclavo de dos restricciones (eliminación "
                    f"directa, ADR 0004). Quita el apoyo del esclavo: si sus maestros "
                    f"están prescritos, la restricción le transmite su valor "
                    f"(u_s = g + Σ α·u_m)."
                )
        return errors

    @classmethod
    def _constraint_cycles(cls, declared: dict) -> list:
        """Ciclos de las cadenas maestro-esclavo (``a ← b``, ``b ← a``): la
        eliminación directa exige que toda cadena termine en grados de
        libertad libres o prescritos. La autorreferencia directa se informa
        aparte. La búsqueda de ciclos es la misma que usa el ``Assembler``
        con la API Python."""
        errors = []
        for cycle in _constraint_cycles({s: spec[1] for s, spec in declared.items()}):
            entries = sorted({declared[s][0] for s in cycle})
            errors.append(
                "linear_constraints: restricción cíclica "
                + " ← ".join(cls._dof_label(s) for s in cycle)
                + f" (entradas {entries}): cada esclavo acaba dependiendo de "
                "sí mismo, y las cadenas maestro-esclavo deben terminar en "
                "grados de libertad libres o prescritos."
            )
        return errors

    def _parse_thermal_loads_config(self, data: dict, prefix: str = ""):
        """Bloque ``thermal_loads`` (Etapa 8), con dos sub-bloques opcionales.

        Sección propia y no dentro de ``point_loads`` porque una fuente
        volumétrica y un flujo de frontera no son cargas nodales: se integran
        sobre el elemento y su borde/cara, exactamente como el peso propio no
        vive en ``point_loads``.
        """
        cfg = data.get('thermal_loads')
        if cfg is None:
            cfg = {}
        elif not isinstance(cfg, dict):
            raise YamlValidationError([
                f"{prefix}thermal_loads: debe ser un diccionario con los bloques "
                f"{sorted(self._THERMAL_LOAD_KEYS)} (se recibió {cfg!r})."])
        self.thermal_body_sources = cfg.get('body_source', []) or []
        if isinstance(self.thermal_body_sources, dict):
            self.thermal_body_sources = [self.thermal_body_sources]
        self.thermal_boundary_fluxes = cfg.get('boundary_flux', []) or []
        if isinstance(self.thermal_boundary_fluxes, dict):
            self.thermal_boundary_fluxes = [self.thermal_boundary_fluxes]
        self.thermal_boundary_fluxes_by_group = cfg.get('boundary_flux_by_group') or {}
        self._thermal_load_keys = set(cfg) if isinstance(cfg, dict) else set()

    def _parse_distributed_loads(self, data: dict, prefix: str = ""):
        """Resuelve las cargas distribuidas sobre la malla construida (ADR
        0023): ``tractions`` y ``tractions_by_group`` (tracción ``t`` o presión
        ``pressure``, ``t = −p·n`` con ``p > 0`` de compresión), ``line_loads``
        (carga por unidad de longitud de barras y marcos, ADR 0044) y, en
        ``thermal_loads``, ``body_source``, ``boundary_flux`` y
        ``boundary_flux_by_group``. Los valores son números o expresiones de
        ``x``, ``y``, ``z`` (y de la normal ``nx``, ``ny``, ``nz`` en las de
        contorno). Todos los errores se informan juntos, con ``prefix`` (el de
        una etapa) delante de su bloque."""
        from solidum.utils.yaml_loads import (resolve_body_sources, resolve_boundary_loads,
                                              resolve_line_loads)
        errors = []
        unknown = self._thermal_load_keys - self._THERMAL_LOAD_KEYS
        if unknown:
            errors.append(f"{prefix}thermal_loads: sub-bloques desconocidos {sorted(unknown)}; se "
                          f"admiten {sorted(self._THERMAL_LOAD_KEYS)}.")
        self.surface_loads, e = resolve_boundary_loads(
            self.domain, data.get('tractions'), data.get('tractions_by_group'),
            "mechanical", (f"{prefix}tractions", f"{prefix}tractions_by_group"))
        errors += e
        self.line_loads, e = resolve_line_loads(self.domain, data.get('line_loads'),
                                                f"{prefix}line_loads")
        errors += e
        self.thermal_flux_loads, e = resolve_boundary_loads(
            self.domain, self.thermal_boundary_fluxes, self.thermal_boundary_fluxes_by_group,
            "thermal", (f"{prefix}thermal_loads.boundary_flux",
                        f"{prefix}thermal_loads.boundary_flux_by_group"))
        errors += e
        self.thermal_source_loads, e = resolve_body_sources(
            self.domain, self.thermal_body_sources, f"{prefix}thermal_loads.body_source")
        errors += e
        if errors:
            raise YamlValidationError(errors)

    def _parse_point_loads_config(self, data: dict, prefix: str = "") -> None:
        """Cargas puntuales de ``data`` (las de una etapa, con ``prefix``
        ``stages[i].loads.``), resueltas al leer en ternas ``(nodo, dof,
        valor)`` en el orden en que se suman (:meth:`get_external_forces`).
        Las del nivel raíz las resuelve :meth:`_parse_node_selectors`."""
        targets, problems = self._resolve_node_blocks(data, self._POINT_LOAD_BLOCKS, prefix,
                                                      additive=True, what="la carga")
        if problems:
            raise YamlValidationError(problems)
        self.point_load_targets = targets

    def _parse_body_force(self, data: dict, prefix: str = ""):
        """Lee `body_force` y/o `gravity` del YAML (ADR 0008).

        Formas aceptadas — exclusivas entre sí::

            # Forma 1: peso propio físicamente correcto vía densidades por
            # material (recomendada para análisis estructural):
            gravity: [0.0, -9.81]            # 2D
            gravity: [0.0, 0.0, -9.81]       # 3D

            # Forma 2: fuerza de cuerpo arbitraria (útil cuando no
            # es peso propio, o para modelos monomaterial donde el usuario
            # ya precalculó ρ·g):
            body_force: [0.0, -78.5e3]       # 2D, N/m³ (acero)
            body_force: [0.0, 0.0, -78.5e3]  # 3D
            body_force: [0.0, "-78.5e3*(1 + 0.1*y)"]   # campo b(x) (ADR 0023)

        Declarar ambas en el mismo archivo es ambigüedad y lanza error.
        """
        bf = data.get('body_force')
        gv = data.get('gravity')

        if bf is not None and gv is not None:
            raise YamlValidationError([
                "No se pueden declarar 'body_force' y 'gravity' simultáneamente. "
                "Usar 'gravity' (con 'density' por material) para peso propio físicamente correcto; "
                "usar 'body_force' solo para cargas de cuerpo que no son peso propio."
            ])

        if bf is not None and isinstance(bf, (list, tuple)) and any(isinstance(v, str) for v in bf):
            from solidum.utils.expressions import ExpressionError, load_field
            if len(bf) not in (2, 3):
                raise YamlValidationError(
                    [f"{prefix}body_force: longitud {len(bf)}, esperado 2 ó 3 componentes."])
            try:
                self.body_force = load_field(list(bf), len(bf), normal=False,
                                             context=f'{prefix}body_force')
            except ExpressionError as exc:
                raise YamlValidationError([str(exc)]) from None
            # Un campo b(x) llega a cada elemento, que espera tantas
            # componentes como su dimensión: se comprueba al leer, sin
            # evaluarlo, con la regla del vector constante (ADR 0049, D11).
            problem = body_vector_problem(self.domain, len(bf), f"{prefix}body_force")
            if problem is not None:
                raise YamlValidationError([problem])
            # Elementos que no admiten un campo b(x): lo declara su clase y
            # se decide sin evaluarlo, también en el nivel raíz (revisión del
            # diff del paso 5b-ii, Y1).
            unsupported = {}
            for el in self.domain.elements.values():
                reason = type(el).BODY_FORCE_FIELD_UNSUPPORTED
                if getattr(el, 'compute_body_load', None) is not None and reason is not None:
                    unsupported.setdefault((type(el).__name__, reason), []).append(el.id)
            if unsupported:
                raise YamlValidationError([
                    f"{prefix}body_force: {name}(id={ids[:10]}): la fuerza de cuerpo como "
                    f"campo b(x) {reason}."
                    for (name, reason), ids in unsupported.items()])
        else:
            self.body_force = (self._coerce_vector(bf, f'{prefix}body_force')
                               if bf is not None else None)
        self.gravity = self._coerce_vector(gv, f'{prefix}gravity') if gv is not None else None
        # Un vector constante, con tantas componentes como la dimensión de los
        # elementos que lo reciben (ADR 0049, D11): antes se recortaba o se
        # completaba al ensamblar, y una placa 2D con gravity: [0, 0, -9.81]
        # terminaba sin carga.
        for name, value in (('body_force', self.body_force), ('gravity', self.gravity)):
            if value is not None and not callable(value):
                problem = body_vector_problem(self.domain, len(value), f"{prefix}{name}")
                if problem is not None:
                    raise YamlValidationError([problem])

    @staticmethod
    def _coerce_vector(value, name: str) -> np.ndarray:
        """Convierte una secuencia YAML a np.ndarray (2,) ó (3,)."""
        try:
            arr = float_array(value, name).ravel()
        except InvalidParameterError as exc:
            raise YamlValidationError(exc.problems) from None
        if arr.size not in (2, 3):
            raise YamlValidationError(
                [f"{name}: longitud {arr.size}, esperado 2 ó 3 componentes."]
            )
        return arr
        
    def load_expression_problems(self) -> list[str]:
        """Evalúa, con las funciones del cálculo y sin el ensamblador, las
        cargas de este lector (las del nivel raíz o las de una etapa) que
        llevan una expresión, y descarta los vectores: devuelve los problemas
        de las que no se pueden evaluar o no son finitas en algún punto, y
        los demás datos inválidos que encuentre al integrarlas (con la marca
        de entrada), cada uno con su lugar (ADR 0049, punto 10). Sin
        expresiones no evalúa nada. Cada bloque por separado: los problemas
        de todos salen juntos (revisión del diff del paso 5b-ii, Y1).

        No cambia el ensamblador ni el dominio (revisión del plan del paso 5,
        T1): las tracciones, las presiones seguidoras (evaluadas en los puntos
        de la cara de referencia, T3) y las cargas térmicas se integran
        elemento a elemento, y las de cuerpo y de línea con la parte pura de
        su ensamblaje (:func:`~solidum.math.assembly.element_body_loads`,
        :func:`~solidum.math.assembly.element_line_loads`)."""
        from solidum.math.assembly import (body_force_functions, element_body_loads,
                                           element_line_loads)
        checks = []
        if any(callable(load.value) for load in self.surface_loads):
            checks.append(("tractions", self.get_external_forces))
        if callable(self.body_force):
            checks.append(("body_force", lambda: list(element_body_loads(
                self.domain, *body_force_functions(self.body_force)))))
        if any(callable(q) for _el, q, _local, _projected in self.line_loads):
            checks.append(("line_loads", lambda: element_line_loads(self.domain,
                                                                    self.line_loads)))
        if (any(callable(Q) for _elements, Q in self.thermal_source_loads)
                or any(callable(load.value) for load in self.thermal_flux_loads)):
            checks.append(("thermal_loads", self.get_thermal_loads))
        problems = []
        for block, evaluate in checks:
            place = f"{self.load_prefix}{block}"
            try:
                evaluate()
            except ModelInputError as exc:
                problems.extend(p if p.startswith(place) else f"{place}: {p}"
                                for p in exc.problems)
        return problems

    def get_external_forces(self) -> "np.ndarray | FollowerLoad":
        """Fuerzas externas del archivo: cargas nodales, tracciones y presiones.

        Un vector global ``(ndof,)``; con alguna presión **seguidora** (sobre
        las caras de los sólidos TL, ADR 0047), una ``FollowerLoad``: la parte
        fija más la presión, que el análisis evalúa sobre la cara deformada.
        No es un arreglo: se combina con las demás cargas con ``+``."""
        F_ext = np.zeros(self.domain.total_dofs)
        # Cargas puntuales resueltas al leer, una a una y en su orden (por
        # nodo, por coordenada, por grupo): la misma suma que antes, bit a bit.
        for node, dof, value in self.point_load_targets:
            F_ext[node.dofs[dof]] += value

        # Tracciones y presiones muertas (ADR 0023): integradas sobre la
        # geometría real del borde o de la cara. Las seguidoras (ADR 0047),
        # aparte: las evalúa el análisis en cada estado.
        follower = []
        for load in self.surface_loads:
            if load.follower:
                follower.append((load.element, load.kind, load.index, load.value))
                continue
            f_e = getattr(load.element, load.method)(load.index, load.value)
            F_ext[load.element.get_global_dof_indices()] += f_e
        if follower:
            from solidum.math.follower_pressure import build_follower_load
            return build_follower_load(self.domain, follower) + F_ext
        return F_ext

    def get_body_load(self, assembler) -> np.ndarray:
        """Vector global de fuerzas nodales por fuerza de cuerpo o peso propio.

        Despacha según el bloque presente en el YAML (ADR 0008):

        - ``gravity`` ⇒ ``Assembler.assemble_self_weight(g)`` — peso propio
          físicamente correcto usando ``material.density`` por elemento.
        - ``body_force`` ⇒ ``Assembler.assemble_body_load(b)`` — vector
          uniforme o campo ``b(x)`` aplicado a todos los elementos.
        - Ninguno ⇒ vector de ceros.

        La exclusividad entre los dos bloques se valida en :meth:`_parse_body_force`.
        """
        if self.gravity is not None:
            return assembler.assemble_self_weight(self.gravity)
        if self.body_force is not None:
            return assembler.assemble_body_load(self.body_force)
        return np.zeros(self.domain.total_dofs)

    def get_line_loads(self, assembler) -> np.ndarray:
        """Vector global de las cargas por unidad de longitud (``line_loads``,
        ADR 0044): un ``LoadVector`` con sus cargas equivalentes y sus muestras
        a lo largo de cada elemento."""
        if not self.line_loads:
            return np.zeros(self.domain.total_dofs)
        return assembler.assemble_line_loads(self.line_loads)

    def get_distributed_loads(self, assembler) -> np.ndarray:
        """Cargas distribuidas mecánicas que crecen con la carga: fuerza de
        cuerpo o peso propio más cargas de línea. Lo usan el estático, las
        etapas y los transitorios (ADR 0044 §4). Las tracciones van con las
        cargas nodales (:meth:`get_external_forces`)."""
        body = self.get_body_load(assembler)
        if not self.line_loads:
            return body
        return self.get_line_loads(assembler) + body

    def get_thermal_loads(self) -> np.ndarray:
        """Vector global de cargas térmicas ``F`` [W] declaradas en el YAML.

        Dos bloques, ambos opcionales:

        - ``body_source``: fuente volumétrica ``Q`` [W/m³] aplicada a un
          conjunto de elementos (o a todos). Se integra con
          ``element.compute_body_source(Q)``.
        - ``boundary_flux``: flujo prescrito ``q̄`` [W/m²] sobre bordes (2D) o
          caras (3D) de elementos concretos; ``boundary_flux_by_group``, sobre
          las celdas de contorno de un grupo físico de gmsh. **Convención de
          signo** (``Reglas.md §5``): ``q̄ > 0`` es flujo **saliente** del
          dominio (enfriamiento), de modo que el vector resultante es negativo.

        ``Q`` y ``q̄`` son números o expresiones (ADR 0023), resueltos al leer
        el archivo (:meth:`_parse_distributed_loads`).

        Un borde o cara sin declarar es **adiabático**, análogo al borde libre
        de tracción en mecánica: no hay que declarar el flujo nulo.

        Las cargas nodales concentradas van por el bloque estándar
        ``point_loads`` con ``T: <valor>``, que ya es genérico por nombre de
        DOF y no necesita tratamiento especial.
        """
        F = np.zeros(self.domain.total_dofs)

        for elements, Q in self.thermal_source_loads:
            for elem in elements:
                f_e = elem.compute_body_source(Q)
                for a, node in enumerate(elem.nodes):
                    F[node.dofs[_TEMPERATURE_DOF]] += f_e[a]

        for load in self.thermal_flux_loads:
            f_e = getattr(load.element, load.method)(load.index, load.value)
            for a, node in enumerate(load.element.nodes):
                F[node.dofs[_TEMPERATURE_DOF]] += f_e[a]

        return F

    def get_solver(self, assembler):
        """Construye y retorna el solver dinámicamente según la configuración
        YAML, para calcular: :func:`solver_kwargs` (la parte pura, cuyas notas
        se avisan aquí, una sola vez) y las cargas que el archivo da al
        solver (:meth:`_solver_loads`), que ensamblan las distribuidas y
        modifican el registro de cargas equivalentes del ensamblador (ADR
        0049, punto 6: por eso no se derivan al leer)."""
        s_type = self.solver_config.get('type', 'LinearSolver')
        solver_cls = SolverRegistry.get(s_type)
        kwargs, notes = solver_kwargs(solver_cls, self.solver_config)
        for note in notes:
            _log.warning(note)
        kwargs.update(self._solver_loads(solver_cls, kwargs, assembler))
        return SolverRegistry.create(s_type, assembler=assembler, **kwargs)

    def _solver_loads(self, solver_cls, kwargs: dict, assembler) -> dict:
        """Las cargas del archivo que recibe el constructor del solver, según
        su firma (no su nombre: revisión del plan del paso 4 del ADR 0049):
        ``F_func`` de un transitorio (mecánico o térmico, por
        ``PIPELINE_KIND``) y ``F_amplitude`` de un análisis armónico. Las que
        el dato ya da (desde Python) no se derivan."""
        accepted, _var_kw = accepted_arguments(solver_cls)
        s_type = solver_cls.__name__
        kind = getattr(solver_cls, 'PIPELINE_KIND', None)
        traits = None if kind is None else analysis_kind(kind, s_type)
        in_time = traits is not None and traits.in_time
        loads = {}

        # Solvers transitorios mecánicos: `F_func` es un callable que el YAML
        # no puede expresar. Las cargas del archivo (puntuales + peso propio o
        # fuerza de cuerpo) se aplican como ESCALÓN constante en el tiempo
        # desde t = 0. Antes se descartaban en silencio y el análisis corría
        # como vibración libre (auditoría 2026-09-22). Para una historia F(t)
        # arbitraria, construir el solver desde Python con su propio `F_func`.
        if in_time and not traits.thermal and 'F_func' in accepted and 'F_func' not in kwargs:
            F_const = self.get_external_forces() + self.get_distributed_loads(assembler)
            # «¿Hay carga?», también con presión seguidora (ADR 0047): el
            # transitorio la rechaza con su texto al pedir la carga del instante.
            if has_load(F_const):
                _log.info(
                    f"solver {s_type}: las cargas del YAML se aplican como escalón "
                    f"constante en el tiempo (F_func = cte)."
                )
                loads['F_func'] = lambda t, _F=F_const: _F

        # Análisis armónico (acepta `F_amplitude`): si no se pasó explícita,
        # derivar la amplitud compleja del bloque estándar de cargas externas
        # del YAML (point_loads / etc.). Las cargas se interpretan como
        # amplitudes reales con fase cero; para cargas con fase, el usuario
        # pasa `F_amplitude` numpy complejo directamente desde código (YAML no
        # soporta tipos complejos nativos).
        if 'F_amplitude' in accepted and 'F_amplitude' not in kwargs:
            loads['F_amplitude'] = self.get_external_forces()
            # Las cargas distribuidas no entran en la amplitud: avisarlo, porque
            # sin él la respuesta sale de las nodales (o nula) y quien declaró
            # una carga repartida cree que excita la estructura. Decisión del
            # usuario del 2026-11-27 (Q3, spec HarmonicSolver): avisa sólo el
            # armónico; en el modal y el espectral las cargas no forman parte
            # del análisis, y en una etapa tras una estática son de ésa.
            ignored = self.declared_distributed_loads()
            if ignored:
                _log.warning(
                    f"solver {s_type}: el análisis armónico toma como excitación sólo las "
                    f"cargas nodales (point_loads); las cargas distribuidas del archivo "
                    f"({', '.join(ignored)}) no se aplican.")

        # Solver térmico transitorio: `F_func` es un callable y el YAML no
        # puede expresarlo. Se deriva el vector de carga térmica constante del
        # bloque `thermal_loads` (+ las nodales de `point_loads` con `T:`) y se
        # envuelve en una función del tiempo. Mismo patrón que `F_amplitude`
        # arriba. Para una carga variable en el tiempo, el usuario construye el
        # solver desde código y pasa su propio `F_func`.
        if in_time and traits.thermal and 'F_func' in accepted and 'F_func' not in kwargs:
            F_termico = self.get_thermal_loads() + self.get_external_forces()
            if has_load(F_termico):
                loads['F_func'] = lambda t, _F=F_termico: _F
        return loads