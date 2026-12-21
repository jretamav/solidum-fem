"""Comprobación genérica de los parámetros de un componente a partir de su
firma anotada (ADR 0049, punto 4).

Un componente declara el tipo de cada parámetro en la firma de su
``__init__`` y, si su dominio lo pide, un marcador::

    from typing import Annotated
    from solidum.core.parameters import Positive

    def __init__(self, element_id, nodes, material,
                 A: Annotated[float, Positive], n_ip: int = 3): ...

El registro (:meth:`solidum.registry.Registry.register`) envuelve el
``__init__`` efectivo de cada clase registrada con :func:`install`; los
primitivos que no se registran (parches y fibras de una sección, el mapa
``bond`` del refuerzo) se decoran con :func:`validated_init`. Antes de
construir, el envoltorio comprueba:

- los **escalares** (``float``, ``int``, ``bool``, ``str`` y sus uniones con
  ``None``, ``Optional`` o ``Annotated``): tipo, finitud de todo número y el
  marcador. Un ``int`` acepta un número de valor entero y lo entrega como
  ``int`` (``3.0`` y ``np.int64(3)`` son 3; ``3.5`` se rechaza: decisión del
  usuario H12) si cabe en int64 y, escrito con decimales, si no pasa de 2⁵³
  (``1e308`` se rechaza); ni ``int`` ni ``float`` aceptan un booleano; un arreglo de
  NumPy de dimensión 0 numérico vale como su escalar de Python. Un parámetro cuyo valor por
  omisión es ``None`` acepta ``None``. Las anotaciones de objetos,
  contenedores y ``Callable``, y las uniones que los incluyen, son
  documentación: no se comprueban;
- que no falte un obligatorio ni sobre una clave (``InvalidParameterError``;
  demasiados argumentos posicionales es mal uso del API y queda al
  ``TypeError`` de Python).

Quedan fuera por regla ``self``, ``nodes``, ``element_id``, ``assembler`` y
las referencias a objetos de las familias (``REFERENCE_KWARGS`` del
elemento): su falta sigue siendo el ``TypeError`` de Python, porque sólo la
provoca un guion (el lector YAML siempre los pasa).

Los valores por omisión no se comprueban al construir; un barrido de las
pruebas comprueba una vez que cumplen su anotación y su marcador.

Un error lleva todos los problemas de la llamada (``problems``) y nombra la
clase y, en un elemento, su id: ``Truss2D(id=3): A debe ser positivo (se
recibió -1.0).`` El envoltorio también pone el componente delante de todo
``InvalidParameterError`` que lance el constructor original (o el
``from_yaml`` de la clase, que se envuelve igual): el texto del constructor
no lleva el nombre del objeto que se construye
(:meth:`InvalidParameterError.locate`).

Si el rechazo de un dominio merece una explicación, el marcador la lleva:
``NonNegative.with_note("El ablandamiento (H < 0) requiere una
regularización no implementada")`` es el mismo dominio y su texto se añade
al mensaje. Un marcador sólo actúa en un ``__init__`` envuelto.
"""
from __future__ import annotations

import functools
import inspect
import math
import numbers
import sys
import types
import typing
from typing import Annotated, Any, NamedTuple, get_args, get_origin

import numpy as np

from solidum.core.errors import InvalidParameterError

__all__ = [
    "ParameterDomain", "Positive", "NonNegative", "DOMAINS",
    "install", "validated_init", "validated_classes", "parameter_plan",
    "check_value", "check_call", "VALID", "EXCLUDED", "float_array",
    "ScalarSpec", "PlanEntry", "ParameterPlan",
]


class ParameterDomain:
    """Marcador del dominio de un parámetro numérico escalar, para
    ``Annotated[float, Positive]``. ``name`` es el valor de la clave
    ``domain`` del bloque ``parameters`` de la spec.

    Si el rechazo merece una explicación (por qué el dominio es ése, qué
    significa el valor límite), el marcador la lleva con :meth:`with_note`:
    es el mismo dominio (mismo ``name``) y el gancho añade la nota al texto.
    Así la regla y su explicación tienen una sola fuente. La identidad (y el
    ``hash``) es la del objeto: no se define ``__eq__``."""

    __slots__ = ("name", "_ok", "text", "note")

    def __init__(self, name: str, ok, text: str, note: str | None = None):
        self.name = name
        self._ok = ok
        self.text = text
        self.note = note

    def accepts(self, x: float) -> bool:
        return bool(self._ok(x))

    def with_note(self, note: str) -> "ParameterDomain":
        """El mismo dominio con una explicación para el mensaje de rechazo
        (una frase completa: «Es el paso temporal en segundos; …»)."""
        return ParameterDomain(self.name, self._ok, self.text, note.strip().rstrip("."))

    def __repr__(self) -> str:
        base = {"positive": "Positive", "nonnegative": "NonNegative"}.get(self.name, self.name)
        return base if self.note is None else f"{base}.with_note({self.note!r})"


#: Magnitud estrictamente positiva (área, espesor, inercias, módulo…).
Positive = ParameterDomain("positive", lambda x: x > 0, "debe ser positivo")
#: Magnitud que admite el cero con significado propio (``r_inner = 0``: sección maciza).
NonNegative = ParameterDomain("nonnegative", lambda x: x >= 0, "no puede ser negativo")

#: Dominios que puede declarar una spec en ``parameters[].domain``.
DOMAINS = {d.name: d for d in (Positive, NonNegative)}

#: Parámetros que no se comprueban nunca (además de ``REFERENCE_KWARGS``).
EXCLUDED = frozenset({"self", "nodes", "element_id", "assembler"})

_SCALARS = (float, int, bool, str)
_MAXF = sys.float_info.max
#: Un entero cabe en int64 (los arreglos y los índices de NumPy); escrito
#: con decimales, sólo es exacto hasta 2⁵³ (revisión del plan del paso 3 del
#: ADR 0049: ``ny: 1e308`` llegaba como un ``int`` enorme).
_MAXI = 2 ** 63 - 1
_MAX_EXACT = 2.0 ** 53
_KIND_TEXT = {float: "un número", int: "un entero", bool: "true o false", str: "un texto"}
_SENTINEL = "__solidum_validated__"


class ScalarSpec(NamedTuple):
    """Lo que se comprueba de un parámetro escalar."""
    kinds: frozenset
    allow_none: bool
    domains: tuple


class PlanEntry(NamedTuple):
    name: str
    index: int | None          # posición en la firma (``self`` = 0); None si es sólo por nombre
    required: bool
    default: Any
    spec: ScalarSpec | None    # None: anotación no escalar (documentación) o sin anotar


class ParameterPlan(NamedTuple):
    """Plan de comprobación de una función ``__init__`` (en caché)."""
    names: frozenset           # todos los parámetros de la firma
    max_positional: int | None  # posicionales admitidos (sin ``self``); None con ``*args``
    admitted: tuple            # los que se nombran en el mensaje de una clave desconocida
    var_keyword: bool
    entries: tuple             # PlanEntry de los parámetros no excluidos
    id_index: int | None       # posición de ``element_id``, para el mensaje
    unannotated: tuple         # parámetros no excluidos sin anotación (para el barrido)
    unresolved: tuple          # (parámetro, anotación) que no se pudo evaluar (para el barrido)
    checks: tuple              # (nombre, índice, obligatorio, comprobador o None): la vía rápida


def _is_union(ann) -> bool:
    return get_origin(ann) is typing.Union or isinstance(ann, types.UnionType)


def _evaluate(func, ann):
    """Anotación evaluada en el módulo de ``func``; ``_UNRESOLVED`` si no se
    puede (un nombre importado sólo bajo ``TYPE_CHECKING``)."""
    if not isinstance(ann, str):
        return ann
    namespace = dict(getattr(func, "__globals__", {}))
    namespace.setdefault("Annotated", Annotated)
    try:
        return eval(ann, namespace)  # noqa: S307 — anotación del propio código de Solidum
    except Exception:  # noqa: BLE001
        return _UNRESOLVED


_UNRESOLVED = object()


def scalar_spec(ann) -> ScalarSpec | None:
    """``ScalarSpec`` de una anotación escalar, o ``None`` si no lo es."""
    if ann is inspect.Parameter.empty or ann is None or ann is _UNRESOLVED:
        return None
    kinds: list = []
    domains: list = []
    allow_none = False

    def visit(a) -> bool:
        nonlocal allow_none
        if get_origin(a) is Annotated:
            base, *meta = get_args(a)
            domains.extend(m for m in meta if isinstance(m, ParameterDomain))
            return visit(base)
        if _is_union(a):
            return all(visit(m) for m in get_args(a))
        if a is type(None):
            allow_none = True
            return True
        if a in _SCALARS:
            kinds.append(a)
            return True
        return False

    if not visit(ann) or not kinds:
        return None
    return ScalarSpec(frozenset(kinds), allow_none, tuple(domains))


@functools.lru_cache(maxsize=None)
def parameter_plan(func, excluded: frozenset = frozenset()) -> ParameterPlan:
    """Plan de comprobación de ``func`` (un ``__init__``), sin las
    referencias ``excluded``. Se arma una vez por función."""
    sig = inspect.signature(func)
    names, admitted, entries, unannotated, unresolved = [], [], [], [], []
    var_keyword = False
    positional = 0
    var_positional = False
    id_index = None
    for i, (name, p) in enumerate(sig.parameters.items()):
        if p.kind is p.VAR_KEYWORD:
            var_keyword = True
            continue
        if p.kind is p.VAR_POSITIONAL:
            var_positional = True
            continue
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            positional += 1
        names.append(name)
        if name == "element_id":
            id_index = i
        if name not in EXCLUDED:
            admitted.append(name)
        if name in EXCLUDED or name in excluded:
            continue
        if p.annotation is inspect.Parameter.empty:
            unannotated.append(name)
        ann = _evaluate(func, p.annotation)
        if ann is _UNRESOLVED:
            unresolved.append((name, p.annotation))
        index = None if p.kind is p.KEYWORD_ONLY else i
        entries.append(PlanEntry(name, index, p.default is inspect.Parameter.empty,
                                 p.default, scalar_spec(ann)))
    max_positional = None if var_positional else positional - 1  # sin ``self``
    checks = tuple((e.name, e.index, e.required,
                    None if e.spec is None else _checker(e.spec, e.default is None))
                   for e in entries)
    return ParameterPlan(frozenset(names), max_positional, tuple(admitted), var_keyword,
                         tuple(entries), id_index, tuple(unannotated), tuple(unresolved), checks)


def _show(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return repr(float(value))
    if value is None:
        return "nada (None)"
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _expected(kinds) -> str:
    order = [k for k in _SCALARS if k in kinds]
    if float in order and int in order:
        order.remove(int)
    return " o ".join(_KIND_TEXT[k] for k in order)


_OK = object()
#: Lo que devuelve :func:`check_value` para un valor válido que no hay que normalizar.
VALID = _OK


def check_value(spec: ScalarSpec, value, default_is_none: bool):
    """``VALID``, el valor normalizado o el texto del problema (sin el nombre
    del parámetro). Se normaliza a ``int`` un entero de un parámetro sólo
    entero que no es ``int`` de Python (``3.0``, ``np.int64(3)``), y a su
    escalar de Python un arreglo numérico de dimensión 0."""
    kinds = spec.kinds
    if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind in "biuf":
        item = value.item()
        verdict = check_value(spec, item, default_is_none)
        return item if verdict is _OK else verdict
    if value is None:
        if spec.allow_none or default_is_none:
            return _OK
        return f"debe ser {_expected(kinds)} (se recibió {_show(value)})"
    if isinstance(value, (bool, np.bool_)):
        return _OK if bool in kinds else f"debe ser {_expected(kinds)} (se recibió {_show(value)})"
    if isinstance(value, str):
        return _OK if str in kinds else f"debe ser {_expected(kinds)} (se recibió {_show(value)})"
    if isinstance(value, numbers.Real) and (float in kinds or int in kinds):
        if isinstance(value, numbers.Integral):
            x = int(value)
            if float in kinds and not -_MAXF <= x <= _MAXF:
                return f"debe ser un número finito (se recibió {_show(value)})"
            if float not in kinds and not -_MAXI <= x <= _MAXI:
                return f"es un entero demasiado grande (se recibió {_show(value)})"
            normalized = x if float not in kinds and type(value) is not int else _OK
        else:
            try:
                x = float(value)
            except OverflowError:
                return f"debe ser un número finito (se recibió {_show(value)})"
            if not math.isfinite(x):
                return f"debe ser un número finito (se recibió {_show(value)})"
            normalized = _OK
            if float not in kinds:
                if not x.is_integer():
                    return f"debe ser un entero (se recibió {_show(value)})"
                # Escrito con decimales, un entero sólo es exacto hasta 2⁵³
                # (revisión del plan del paso 3 del ADR 0049).
                if abs(x) > _MAXI:
                    return f"es un entero demasiado grande (se recibió {_show(value)})"
                if abs(x) > _MAX_EXACT:
                    return (f"escrito con decimales no es un entero exacto: escríbalo sin "
                            f"decimales (se recibió {_show(value)})")
                normalized = int(x)
        for domain in spec.domains:
            if not domain.accepts(x):
                note = "" if domain.note is None else f". {domain.note}"
                return f"{domain.text} (se recibió {_show(value)}){note}"
        return normalized
    return f"debe ser {_expected(kinds)} (se recibió {_show(value)})"


def _checker(spec: ScalarSpec, default_is_none: bool):
    """Comprobador de un parámetro: devuelve lo mismo que :func:`check_value`.
    Una vía rápida acepta sin más el caso común (un ``float`` o ``int`` de
    Python finito y en su dominio, un ``str``, un ``bool``); lo demás, y todo
    rechazo, pasa por :func:`check_value`, que da el texto. Así el gancho
    cuesta poco en las mallas grandes, donde un constructor se llama por
    elemento."""
    def slow(v):
        return check_value(spec, v, default_is_none)

    kinds = spec.kinds
    oks = tuple(d._ok for d in spec.domains)
    if len(oks) > 1:
        return slow
    ok = oks[0] if oks else None
    if float in kinds:
        if ok is None:
            def check(v):
                t = type(v)
                if t is float:
                    if v - v == 0.0:
                        return _OK
                elif t is int and -_MAXF <= v <= _MAXF:
                    return _OK
                return slow(v)
        else:
            def check(v):
                t = type(v)
                if t is float:
                    if v - v == 0.0 and ok(v):
                        return _OK
                elif t is int and -_MAXF <= v <= _MAXF and ok(v):
                    return _OK
                return slow(v)
        return check
    if int in kinds:
        if ok is None:
            def check(v):
                return _OK if type(v) is int and -_MAXI <= v <= _MAXI else slow(v)
        else:
            def check(v):
                return _OK if type(v) is int and -_MAXI <= v <= _MAXI and ok(v) else slow(v)
        return check
    if str in kinds and ok is None:
        def check(v):
            return _OK if type(v) is str else slow(v)
        return check
    if bool in kinds and ok is None:
        def check(v):
            return _OK if type(v) is bool else slow(v)
        return check
    return slow


def _label(obj, plan: ParameterPlan, args, kwargs) -> str:
    name = type(obj).__name__
    eid = kwargs.get("element_id", _OK)
    if eid is _OK and plan.id_index is not None and plan.id_index - 1 < len(args):
        eid = args[plan.id_index - 1]
    return name if eid is _OK else f"{name}(id={eid})"


def check_call(func, excluded: frozenset, obj, args: tuple, kwargs: dict):
    """Comprueba una llamada ``func(obj, *args, **kwargs)`` con el plan de
    ``func``. Devuelve ``(args, kwargs)``, con los enteros normalizados, o
    lanza :class:`InvalidParameterError` con todos los problemas."""
    return _check_with_plan(parameter_plan(func, excluded), obj, args, kwargs)


def _check_with_plan(plan: ParameterPlan, obj, args: tuple, kwargs: dict):
    nargs = len(args)
    if plan.max_positional is not None and nargs > plan.max_positional:
        return args, kwargs  # mal uso del API: el TypeError de Python
    problems = []
    if kwargs and not plan.var_keyword:
        names = plan.names
        for key in kwargs:
            if key not in names:
                problems.append(f"parámetro desconocido {key} (admitidos: "
                                f"{', '.join(plan.admitted) or 'ninguno'})")
    new_args = new_kwargs = None
    for name, index, required, check in plan.checks:
        if name in kwargs:
            value, positional = kwargs[name], False
        elif index is not None and index <= nargs:
            value, positional = args[index - 1], True
        else:
            if required:
                problems.append(f"falta el parámetro obligatorio {name}")
            continue
        if check is None:
            continue
        verdict = check(value)
        if verdict is _OK:
            continue
        if isinstance(verdict, str):
            problems.append(f"{name} {verdict}")
            continue
        if positional:
            if new_args is None:
                new_args = list(args)
            new_args[index - 1] = verdict
        else:
            if new_kwargs is None:
                new_kwargs = dict(kwargs)
            new_kwargs[name] = verdict
    if problems:
        texts = [f"{p}." for p in problems]
        error = InvalidParameterError(f"{'; '.join(problems)}.", texts)
        raise error.locate(_label(obj, plan, args, kwargs), obj)
    return (args if new_args is None else tuple(new_args),
            kwargs if new_kwargs is None else new_kwargs)


def _effective_init(cls):
    for klass in cls.__mro__:
        if "__init__" in klass.__dict__:
            return klass.__dict__["__init__"]
    return object.__init__


def _no_parameters_init(self):
    """``__init__`` de un componente sin parámetros: el plan rechaza toda
    clave («admitidos: ninguno») y el exceso de posicionales es el
    ``TypeError`` de Python."""


def install(cls) -> None:
    """Envuelve el ``__init__`` efectivo (el que da el MRO) de ``cls`` con la
    comprobación de su firma. Idempotente: si ya está envuelto (en ``cls`` o
    en una base registrada), no hace nada. Si el ``__init__`` viene de una
    base no envuelta, el envoltorio se instala en ``cls``.

    No se envuelven (y el barrido de las pruebas los señala como «sin
    envolver» si son de Solidum): lo que no es una clase (una fábrica
    registrada), una clase que construye en ``__new__`` sin ``__init__``
    propio (un ``NamedTuple``), un ``__init__`` que no es una función de
    Python y un tipo que no admite atributos (``int``). Una clase con el
    ``__init__`` y el ``__new__`` de ``object`` es un componente sin
    parámetros: recibe uno de firma ``()``.

    Un ``InvalidParameterError`` que lanza el constructor original sale con
    el componente delante (:meth:`InvalidParameterError.locate`); también el
    de su ``from_yaml``, que se envuelve igual."""
    if not isinstance(cls, type):
        return
    _install_from_yaml(cls)
    init = _effective_init(cls)
    if getattr(init, _SENTINEL, False):
        return
    if init is object.__init__:
        if cls.__new__ is not object.__new__:
            return
        init = _no_parameters_init
    elif not inspect.isfunction(init):
        return
    excluded = frozenset(getattr(cls, "REFERENCE_KWARGS", None) or ())
    plan_cell: list = []   # el plan se arma en la primera llamada (las anotaciones
                           # pueden nombrar algo que el módulo define después)

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        if not plan_cell:
            plan_cell.append(parameter_plan(init, excluded))
        plan = plan_cell[0]
        args, kwargs = _check_with_plan(plan, self, args, kwargs)
        try:
            init(self, *args, **kwargs)
        except InvalidParameterError as error:
            error.locate(_label(self, plan, args, kwargs), self)
            raise

    setattr(__init__, _SENTINEL, True)
    try:
        cls.__init__ = __init__
    except TypeError:  # tipo inmutable
        return


def _install_from_yaml(cls) -> None:
    """Envuelve el ``from_yaml`` efectivo de ``cls`` (si lo tiene) para que
    sus errores lleven el componente, como los del constructor: la regla del
    texto es una sola, «no escribas el nombre del componente» (ADR 0049,
    punto 4). Idempotente, como :func:`install`."""
    raw = None
    for klass in cls.__mro__:
        if "from_yaml" in klass.__dict__:
            raw = klass.__dict__["from_yaml"]
            break
    if not isinstance(raw, classmethod) or getattr(raw.__func__, _SENTINEL, False):
        return
    func = raw.__func__

    @functools.wraps(func)
    def from_yaml(klass, *args, **kwargs):
        try:
            return func(klass, *args, **kwargs)
        except InvalidParameterError as error:
            error.locate(klass.__name__, klass)
            raise

    setattr(from_yaml, _SENTINEL, True)
    cls.from_yaml = classmethod(from_yaml)


_VALIDATED: list = []


def validated_init(cls):
    """Decorador de clase para los primitivos que no se registran (parches y
    fibras, el mapa ``bond``): instala la misma comprobación que el registro
    y deja la clase en :func:`validated_classes`, de donde la toman los
    barridos de las pruebas. Funciona también con una dataclass (envuelve el
    ``__init__`` generado; aplicarlo encima de ``@dataclass``)."""
    install(cls)
    if cls not in _VALIDATED:
        _VALIDATED.append(cls)
    return cls


def validated_classes() -> list:
    """Clases decoradas con :func:`validated_init`."""
    return list(_VALIDATED)


def _non_numbers(value) -> bool:
    """¿Hay en ``value`` (anidado en listas o tuplas) un booleano, un texto
    o ``None``? NumPy los convertiría a número en silencio (``True`` → 1.0,
    ``'1.5'`` → 1.5, ``None`` → nan)."""
    if isinstance(value, (list, tuple)):
        return any(_non_numbers(v) for v in value)
    if isinstance(value, np.ndarray):
        return value.dtype.kind not in "iuf"
    return value is None or isinstance(value, (bool, np.bool_, str, bytes))


def float_array(value, name: str) -> np.ndarray:
    """``value`` (una lista del YAML, una tupla, un arreglo) como arreglo de
    ``float``, o :class:`InvalidParameterError` que nombra el parámetro si
    no son números finitos: un texto, un booleano, ``None``, un diccionario,
    listas de longitudes distintas, ``.nan`` o ``.inf``. Es la conversión
    explícita de un parámetro no escalar (ADR 0049, punto 4): la forma la
    comprueba después quien la usa."""
    if _non_numbers(value):
        raise InvalidParameterError(
            f"{name} debe ser una lista de números (se recibió {_show(value)})")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise InvalidParameterError(
            f"{name} debe ser una lista de números (se recibió {_show(value)})") from None
    if not np.all(np.isfinite(array)):
        raise InvalidParameterError(
            f"{name} debe tener sólo números finitos (se recibió {_show(value)})")
    return array
