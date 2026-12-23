"""Barridos de las firmas de todos los componentes (ADR 0049, punto 4).

Derivados del código, sin listas: todas las clases de todos los registros
de Solidum (también las de los módulos de usuario, que se cargan aquí) y
todos los primitivos decorados con ``validated_init``. Un componente N+1
queda cubierto solo:

- su ``__init__`` está envuelto por el gancho del registro;
- su firma no tiene ``**kwargs``, anota todos sus parámetros (salvo los
  excluidos por regla) y sus anotaciones se pueden evaluar;
- sus valores por omisión cumplen su anotación y su marcador (un ``0`` en un
  ``Positive`` sería el «cero con significado propio» de la decisión D1);
- cada parámetro escalar mutado a un valor inválido (tipo equivocado, no
  finito, entero no entero, fuera de su marcador) y cada obligatorio
  omitido se rechazan con ``InvalidParameterError`` que nombra el
  parámetro; un entero escrito con decimales llega como ``int`` (H12);
- los dominios de la firma coinciden con los ``domain`` de su spec, en los
  dos sentidos.

La comprobación se hace con ``check_call`` sobre el plan de la firma, sin
construir el objeto: el gancho rechaza antes de llamar al constructor, así
que no hacen falta objetos válidos de muestra. La mitad «por el YAML» del
invariante (``YamlValidationError`` con contexto) es del paso 3 del ADR.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

import solidum
from solidum.core.errors import InvalidParameterError
from solidum.core.parameters import (
    VALID, Positive, NonNegative, check_call, check_value, parameter_plan, validated_classes,
)
from solidum.registry import Registry
from solidum.tools.spec import (
    inherited_parameter_domains, parse_spec, primitive_domains,
)
from solidum.user import available_user_modules, load_user_module

ROOT = Path(__file__).resolve().parents[1]

for _modulo in available_user_modules():
    load_user_module(_modulo)


def _registros():
    out, pila = [], list(Registry.__subclasses__())
    while pila:
        r = pila.pop()
        if r.__module__.startswith("solidum."):
            out.append(r)
        pila.extend(r.__subclasses__())
    return out


def _componentes():
    """``(etiqueta, clase)`` de cada clase registrada de Solidum y de cada
    primitivo validado."""
    vistos, out = set(), []
    for reg in _registros():
        for nombre, cls in reg._items.items():
            if cls.__module__.startswith("solidum.") and cls not in vistos:
                vistos.add(cls)
                out.append((f"{reg.__name__}:{nombre}", cls))
    for cls in validated_classes():
        if cls.__module__.startswith("solidum.") and cls not in vistos:
            vistos.add(cls)
            out.append((f"primitivo:{cls.__name__}", cls))
    return sorted(out, key=lambda t: t[0])


COMPONENTES = _componentes()
IDS = [e for e, _ in COMPONENTES]


def _original(cls):
    init = cls.__init__
    assert getattr(init, "__solidum_validated__", False), f"{cls.__name__}: __init__ sin envolver"
    return init.__wrapped__, frozenset(getattr(cls, "REFERENCE_KWARGS", None) or ())


def test_el_barrido_ve_todos_los_registros_y_los_primitivos():
    tipos = {e.split(":")[0] for e in IDS}
    assert {"MaterialRegistry", "ElementRegistry", "SolverRegistry", "SectionRegistry",
            "ConstraintRegistry", "ThermalMaterialRegistry", "InterfaceMaterialRegistry",
            "primitivo"} <= tipos
    assert any(cls.__module__.startswith("solidum.user.") for _, cls in COMPONENTES)


@pytest.mark.parametrize("cls", [c for _, c in COMPONENTES], ids=IDS)
def test_firma_envuelta_anotada_sin_kwargs(cls):
    init, excluded = _original(cls)
    plan = parameter_plan(init, excluded)
    assert not plan.var_keyword, f"{cls.__name__}: **kwargs en la firma"
    assert plan.unannotated == (), f"{cls.__name__}: sin anotar {plan.unannotated}"
    assert plan.unresolved == (), f"{cls.__name__}: anotaciones no evaluables {plan.unresolved}"


def test_todo_marcador_esta_en_un_constructor_envuelto():
    """Un marcador (``Positive``, ``NonNegative``) sólo actúa en un
    ``__init__`` que el gancho envuelve. En un ayudante (función de módulo,
    método, ``staticmethod`` o ``classmethod``), en una clase sin registro ni
    ``validated_init`` o en una base cuyo ``__init__`` sólo se alcanza por
    ``super()`` desde otro constructor, sería documentación: si además se
    borró la comprobación del código, el dominio desaparecería en silencio
    (revisión del plan del paso 2b, R4; del diff, Q2). Con el paquete entero
    importado, para no depender de qué importaron otras pruebas."""
    import inspect
    import sys
    from _paquete_completo import importar_todo_solidum
    importar_todo_solidum()
    clases, funciones = [], []
    for mod in list(sys.modules.values()):
        if not (getattr(mod, "__name__", "") or "").startswith("solidum."):
            continue
        for obj in list(vars(mod).values()):
            if getattr(obj, "__module__", None) != mod.__name__:
                continue
            if isinstance(obj, type):
                clases.append(obj)
            elif inspect.isfunction(obj):
                funciones.append(obj)
    envueltos = {inspect.unwrap(k.__dict__["__init__"]) for k in clases
                 if getattr(k.__dict__.get("__init__"), "__solidum_validated__", False)}
    # Una función cuyo mapa del dato comprueba ``check_keywords(funcion, mapa)``
    # (el bloque ``rayleigh``, el espectro): sus marcadores actúan por esa
    # llamada (ADR 0049, paso 4).
    import ast
    for mod in list(sys.modules.values()):
        if not (getattr(mod, "__name__", "") or "").startswith("solidum."):
            continue
        try:
            arbol = ast.parse(inspect.getsource(mod))
        except (OSError, TypeError):
            continue
        for n in ast.walk(arbol):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == "check_keywords" and n.args
                    and isinstance(n.args[0], ast.Name)):
                f = vars(mod).get(n.args[0].id)
                if inspect.isfunction(f):
                    envueltos.add(inspect.unwrap(f))
    candidatas = [(f.__qualname__, f) for f in funciones]
    for k in clases:
        for nombre, v in vars(k).items():
            if isinstance(v, (staticmethod, classmethod)):
                v = v.__func__
            if not inspect.isfunction(v) or getattr(v, "__solidum_validated__", False):
                continue
            candidatas.append((f"{k.__qualname__}.{nombre}", inspect.unwrap(v)))
    sueltos = []
    for nombre, f in candidatas:
        try:
            marcados = [e.name for e in parameter_plan(f, bound=False).entries if e.spec and e.spec.domains]
        except (TypeError, ValueError):   # firma no inspeccionable (p. ej. de C)
            continue
        if marcados and f not in envueltos:
            sueltos.append(f"{f.__module__}.{nombre}: {marcados}")
    assert not sueltos, "marcadores que no actúan:\n" + "\n".join(sorted(set(sueltos)))


@pytest.mark.parametrize("cls", [c for _, c in COMPONENTES], ids=IDS)
def test_los_valores_por_omision_cumplen_su_anotacion(cls):
    init, excluded = _original(cls)
    for e in parameter_plan(init, excluded).entries:
        if e.spec is None or e.required:
            continue
        assert check_value(e.spec, e.default, e.default is None) is VALID, (
            f"{cls.__name__}.{e.name} = {e.default!r} no cumple su anotación")


def _valido(spec):
    if float in spec.kinds:
        return 1.0
    if int in spec.kinds:
        return 1
    if bool in spec.kinds:
        return True
    return "x"


def _mutaciones(spec):
    """Valores inválidos para ``spec``, sin depender de qué otros tipos admite
    la unión: una lista nunca es un escalar; un texto y un booleano, sólo si
    la unión no los admite."""
    out = [[1.0]]
    if str not in spec.kinds:
        out.append("abc")
    if bool not in spec.kinds:
        out.append(True)
    if float in spec.kinds or int in spec.kinds:
        out.append(math.nan)
        if float not in spec.kinds:
            out.append(3.5)
        for d in spec.domains:
            # Derivadas del dominio, no de la identidad del marcador: vale
            # también para un marcador con nota (``with_note``) o uno nuevo.
            fuera = [v for v in (0.0, -1.0) if not d.accepts(v)]
            assert fuera, f"{d!r}: ninguna mutación de prueba fuera del dominio"
            out.extend(fuera)
    return out


def _llamada_valida(plan):
    """Argumentos por nombre: un valor válido en cada escalar, ``None`` en el
    resto (el gancho no los mira)."""
    kw = {}
    for e in plan.entries:
        if e.spec is not None:
            kw[e.name] = _valido(e.spec)
        elif e.required:
            kw[e.name] = None
    return kw


@pytest.mark.parametrize("cls", [c for _, c in COMPONENTES], ids=IDS)
def test_cada_escalar_invalido_y_cada_obligatorio_omitido_se_rechazan(cls):
    init, excluded = _original(cls)
    plan = parameter_plan(init, excluded)
    base = _llamada_valida(plan)
    check_call(init, excluded, object(), (), base)  # la llamada base es válida
    fallos = []
    for e in plan.entries:
        casos = [(m, {**base, e.name: m}) for m in _mutaciones(e.spec)] if e.spec else []
        if e.required:
            casos.append(("<omitido>", {k: v for k, v in base.items() if k != e.name}))
        for valor, kw in casos:
            try:
                check_call(init, excluded, object(), (), kw)
            except InvalidParameterError as exc:
                if not any(f" {e.name} " in f" {p} " or f" {e.name}." in p for p in exc.problems):
                    fallos.append(f"{e.name}={valor!r}: el error no lo nombra ({exc})")
            else:
                fallos.append(f"{e.name}={valor!r}: aceptado")
    assert not fallos, f"{cls.__name__}:\n" + "\n".join(fallos)


@pytest.mark.parametrize("cls", [c for _, c in COMPONENTES], ids=IDS)
def test_un_entero_con_decimales_llega_como_int(cls):
    """Decisión del usuario H12: ``n: 3.0`` es 3, para todo componente."""
    init, excluded = _original(cls)
    plan = parameter_plan(init, excluded)
    base = _llamada_valida(plan)
    for e in plan.entries:
        if e.spec is not None and int in e.spec.kinds and float not in e.spec.kinds:
            _, kw = check_call(init, excluded, object(), (), {**base, e.name: 2.0})
            assert kw[e.name] == 2 and type(kw[e.name]) is int, f"{cls.__name__}.{e.name}"


# ---------------------------------------------------------------------------
# Dominios de la firma frente a los de la spec (decisión D1, ADR 0049)
# ---------------------------------------------------------------------------

def _specs():
    rutas = sorted(ROOT.glob("docs/specs/*.md")) + sorted(ROOT.glob("docs/user/*/specs/*.md"))
    return [parse_spec(r) for r in rutas if not r.name.startswith("_")]


# También las specs en borrador: sus dominios describen ya la firma registrada.
SPECS = {s.name: s for s in _specs()}


def _dominios_de_la_firma(cls):
    init, excluded = _original(cls)
    return {e.name: d.name for e in parameter_plan(init, excluded).entries
            if e.spec is not None for d in e.spec.domains}


@pytest.mark.parametrize("cls", [c for e, c in COMPONENTES if not e.startswith("primitivo:")],
                         ids=[e for e in IDS if not e.startswith("primitivo:")])
def test_los_dominios_de_la_firma_estan_en_la_spec(cls):
    firma = _dominios_de_la_firma(cls)
    spec = SPECS.get(cls.__name__)
    if spec is None:
        assert not firma, f"{cls.__name__} marca {firma} y no tiene spec"
        return
    assert inherited_parameter_domains(spec, SPECS) == firma


def test_los_dominios_de_los_primitivos_estan_en_una_spec():
    declarados = {}
    for spec in SPECS.values():
        for clase, dominios in primitive_domains(spec).items():
            assert clase not in declarados, f"{clase} en dos specs"
            declarados[clase] = dominios
    primitivos = {cls.__name__: cls for cls in validated_classes()
                  if cls.__module__.startswith("solidum.")}
    assert set(declarados) <= set(primitivos), set(declarados) - set(primitivos)
    for nombre, cls in primitivos.items():
        assert declarados.get(nombre, {}) == _dominios_de_la_firma(cls), nombre


def test_la_unica_excepcion_de_d1_admite_el_cero():
    """D1: toda magnitud geométrica es positiva salvo ``r_inner`` de
    ``CircularPatch`` (sección maciza con ``r_inner = 0``). Las magnitudes
    geométricas viven en los elementos, las secciones, las restricciones y
    los primitivos; los marcadores de los materiales y los solvers (signos
    de un solo parámetro, paso 2b) no son de D1. Un ``NonNegative`` nuevo en
    estas clases es otro «cero con significado propio» y se le dice al
    usuario (cláusula de D1)."""
    geometricos = ("ElementRegistry:", "SectionRegistry:", "ConstraintRegistry:")
    # Un primitivo es geométrico si lo declara la spec de un elemento, una
    # sección o una restricción (las fibras, ``Bond``); no lo es el mapa
    # ``convergence:`` de un solver (``ConvergenceCriterion``).
    primitivos_geometricos = {clase for s in SPECS.values()
                              if s.kind in ("element", "section", "constraint")
                              for clase in primitive_domains(s)}
    no_negativos = [(cls.__name__, n) for e, cls in COMPONENTES
                    if e.startswith(geometricos) or (e.startswith("primitivo:")
                                                     and cls.__name__ in primitivos_geometricos)
                    for n, d in _dominios_de_la_firma(cls).items() if d == NonNegative.name]
    assert no_negativos == [("CircularPatch", "r_inner")]
    assert Positive.accepts(1e-300) and not Positive.accepts(0.0)
