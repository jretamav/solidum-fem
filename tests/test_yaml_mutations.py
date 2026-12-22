"""Barrido de mutaciones del YAML (ADR 0049, «Corrida completa con mutaciones»;
paso 3b).

Sobre unos modelos base, cada hoja y cada nodo de los subárboles cubiertos
(:data:`COVERED`, las fases i–iv del lector: geometría, familias, malla,
interfaces y restricciones) se cambia por un valor del tipo equivocado, no
finito o fuera de dominio, se quita o se duplica. La corrida, por
``solidum.__main__.main`` en el proceso, sólo puede terminar en 0
(resultado), 2 (dato inválido) o 3 (análisis detenido): una excepción que
escapa es un fallo de Solidum (código 1), salvo que la función de Solidum más
profunda de su traza esté en :data:`EXCLUDED` (lo que cubren los pasos 4 y 5).
:data:`COVERED` crece en cada paso; :data:`EXCLUDED` se vacía en el cierre.

Cada mutación tiene un tiempo máximo (``faulthandler``): un cuelgue termina el
proceso con la traza de dónde estaba. Cada modelo base se corre antes una vez
sin límite (compila Numba).

Tiempo medido (2026-12-21, estación de la FES, ``-n`` por omisión del
proyecto): el archivo completo, 2884 mutaciones sobre 6 modelos base, tarda unos
18 s de reloj.
"""
from __future__ import annotations

import copy
import faulthandler
import re
import sys
from pathlib import Path

import pytest
import yaml

import solidum  # noqa: F401  (registros)
from solidum.utils.yaml_parser import YamlParser, _SolidumLoader

ROOT = Path(__file__).resolve().parents[1]
PLACA = ROOT / "examples" / "placa.msh"

#: Límite por mutación (s): sólo para detectar cuelgues; holgado.
LIMIT_S = 120

BASES = {
    "marco_fibras": """
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
  - {id: 4, coords: [1.0, 1.0]}
materials:
  - {id: 1, type: Elastic1D, E: 2.0e11, density: 7850.0}
sections:
  - id: 7
    type: FiberSection
    patches:
      - {shape: rectangle, material: 1, y: [-0.25, 0.25], z: [-0.15, 0.15], ny: 10, nz: 1}
elements:
  - {id: 1, type: Frame2DEuler, nodes: [1, 2], section: 7, n_ip: 2}
  - {id: 2, type: Frame2DTimoshenko, nodes: [2, 3], material: 1, A: 0.01, I: 8.33e-6, As: 0.00833}
  - {id: 3, type: Truss2D, nodes: [2, 4], material: 1, A: 0.001}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
  - {node_id: 4, ux: 0.0, uy: 0.0}
point_loads:
  - {node_id: 3, uy: -1.0e3}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
""",
    "solidos_inline": """
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [0.5, 0.0]}
  - {id: 3, coords: [1.0, 0.0]}
  - {id: 4, coords: [0.0, 0.5]}
  - {id: 5, coords: [0.5, 0.5]}
  - {id: 6, coords: [1.0, 0.5]}
materials:
  - {id: 1, type: VonMises2D, E: 200.0e9, nu: 0.3, sigma_y: 250.0e6, H: 2.0e9, density: 7850.0}
  - {id: 2, type: Elastic2D, E: 100.0e9, nu: 0.25}
elements:
  - {id: 1, type: Quad4, material: 1, thickness: 0.1, quadrature: '2x2', nodes: [1, 2, 5, 4]}
  - {id: 2, type: Tri3, material: 2, thickness: 0.1, nodes: [2, 3, 6]}
  - {id: 3, type: Tri3, material: 2, thickness: 0.1, nodes: [2, 6, 5]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 4, ux: 0.0, uy: 0.0}
  - {node_id: 3, ux: 0.0001}
solver: {type: NonlinearSolver, num_steps: 2}
output: {file_name: m, log_level: ERROR}
""",
    "bloques_interfaz_refuerzo": """
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
  - {id: 2, type: Elastic1D, E: 2.0e5}
interface_materials:
  - {id: 1, type: ContactPenalty, K_n: 1.0e5}
mesh_element: Quad4
mesh_thickness: 0.2
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 4, n: 4}, y: {length: 2, n: 4}}
    groups:
      grieta: "near(x, 2) and y < 1.0 + 1e-9"
      izq: "near(x, 0)"
      der: "near(x, 4)"
interfaces:
  - {name: g, split: grieta, material: 1}
constraints:
  - {type: EmbeddedReinforcement, points: [[0.3, 0.55], [3.7, 0.55]], area: 0.01, material: 2}
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
  - {group_name: der, ux: 0.001}
solver: {type: NonlinearSolver, num_steps: 1}
output: {file_name: m, log_level: ERROR}
""",
    "gmsh_grupos": f"""
mesh: {PLACA.as_posix()}
mesh_material: 1
mesh_thickness: 0.01
mesh_quadrature: tri_3
mesh_physical_groups:
  Dominio_Placa: {{element: Tri3, material: 1, thickness: 0.02}}
materials:
  - {{id: 1, type: Elastic2D, E: 200.0e9, nu: 0.3}}
boundary_conditions_by_group:
  - {{group_name: Apoyo_Izquierdo, ux: 0.0, uy: 0.0}}
  - {{group_name: Carga_Derecha, ux: 0.0001}}
solver: {{type: LinearSolver}}
output: {{file_name: m, log_level: ERROR}}
""",
    "bloques_3d_tl": """
materials:
  - {id: 1, type: Elastic3D, E: 1000.0, nu: 0.25}
mesh_element: Hex8
mesh_kinematics: total_lagrangian
mesh:
  structured:
    blocks:
      - {name: cubo, material: 1, x: {length: 1, n: 2}, y: {length: 1, n: 1}, z: {length: 1, n: 1}}
    groups:
      izq: "near(x, 0)"
      der: "near(x, 1)"
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0, uz: 0.0}
  - {group_name: der, ux: 0.001}
solver: {type: NonlinearSolver, num_steps: 1}
output: {file_name: m, log_level: ERROR}
""",
    # Las opciones de la malla por bloques, una interfaz «pair» y un refuerzo
    # con adherencia. Los ids de 'interface_materials' (11, 12) no existen en
    # 'materials': una referencia cruzada entre familias es un error (R8).
    "bloques_opciones": """
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
  - {id: 2, type: Elastic1D, E: 2.0e5}
interface_materials:
  - {id: 11, type: ContactPenalty, K_n: 1.0e5}
  - {id: 12, type: BondSlipMultilinear, points: [[0.001, 5.0], [0.002, 6.0]], k_n: 1.0e4}
mesh_element: Tri3
mesh_thickness: 0.1
mesh:
  structured:
    merge_tol: 1.0e-9
    blocks:
      - name: abajo
        material: 1
        quadrature: tri_3
        kinematics: small_strain
        diagonal: alternate
        mapping: ["x", "y"]
        exclude: "x > 1.5 and y < 0.25"
        x: {length: 2, n: 4}
        y: {length: 1, n: 2, ratio: 1.5}
      - {name: arriba, material: 1, thickness: 0.1, origin: [0, 1.1], x: {length: 2, n: 4},
         y: {length: 1, n: 1}}
    groups:
      izq: "near(x, 0)"
      der: "near(x, 2)"
interfaces:
  - {name: junta, pair: [abajo.ymax, arriba.ymin], material: 11, integration: gauss,
     element: Interface2D4}
constraints:
  - {type: EmbeddedReinforcement, points: [[0.1, 0.55], [1.4, 0.55]], area: 1.0e-4, material: 2,
     bond: {law: 12, diameter: 0.016}}
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
  - {group_name: der, ux: 0.0001}
solver: {type: NonlinearSolver, num_steps: 1}
output: {file_name: m, log_level: ERROR}
""",
}

#: Subárboles del YAML que cubre el barrido: los de las fases i–iv del lector
#: (ADR 0049, paso 3). Los pasos 4 (solvers, etapas) y 5 (selectores, cargas,
#: salida, expresiones) los añaden.
COVERED = ("nodes", "materials", "sections", "interface_materials", "thermal_materials",
           "elements", "mesh", "mesh_element", "mesh_material", "mesh_thickness",
           "mesh_quadrature", "mesh_kinematics", "mesh_physical_groups", "interfaces",
           "constraints")

#: Funciones de Solidum cuyo error sin la marca se tolera todavía, con la
#: mutación que hoy llega a ella (su testigo) y el patrón de las etiquetas de
#: las mutaciones que la toleran (una regresión de otra mutación que acabe en
#: la misma función no se tolera; revisión del diff del paso 3b, I12). Son de
#: la fase v del lector (selectores de los apoyos), que cubre el paso 5: un
#: modelo sin elementos deja los apoyos sin su grado de libertad y un grupo de
#: la malla quitado deja un apoyo sin su grupo. Una exclusión que ya no recibe
#: a su testigo es obsoleta y se borra
#: (:func:`test_cada_exclusion_del_barrido_tiene_todavia_su_testigo`).
EXCLUDED = {
    "solidum.utils.yaml_parser:YamlParser._boundary_condition_targets.<locals>.checked":
        ("marco_fibras", "elements.=[]", r"^elements\.(-0|=None|=\{\}|=\[\])$"),
    "solidum.utils.yaml_parser:YamlParser._group_node_ids":
        ("bloques_3d_tl", "mesh.structured.groups.-izq",
         r"^mesh\.structured\.(-groups|groups\.(-\w+|=None|=\[\]))$"),
}

#: Fallos de Solidum que el barrido encontró y que siguen sin corregir:
#: ``(modelo, patrón de la etiqueta) -> razón``. El barrido no los cuenta como
#: fallo. Un fallo nuevo que no se corrige en el mismo paso entra aquí, con una
#: mutación testigo y una prueba ``xfail(strict=True)`` que pase a XPASS al
#: corregirlo. Hoy, ninguno.
KNOWN_BUGS: dict = {}

#: Testigos de los fallos que el barrido encontró y ya se corrigieron (paso 3b
#: del ADR 0049): cada uno termina hoy en 0, 2 o 3 (regresión).
FIXED_BUG_WITNESSES = [
    # EmbeddedReinforcement.from_yaml convertía 'bond' con dict() sin comprobar
    # que fuera un mapa: ValueError/TypeError sin marca.
    ("bloques_opciones", "constraints.0.bond.='abc'"),
    ("bloques_opciones", "constraints.0.bond.=5"),
    # BondSlipMultilinear convertía 'points' con np.asarray, sin float_array.
    ("bloques_opciones", "interface_materials.1.points.0.0.='abc'"),
    # _validate_interfaces_shape reasignaba 'cls' (el del método de clase)
    # con la clase del elemento de interfaz: AttributeError en la entrada
    # siguiente.
    ("bloques_opciones", "interfaces.dup0"),
]


def _known_bug(model: str, label: str) -> str | None:
    for (m, pattern), reason in KNOWN_BUGS.items():
        if m == model and re.search(pattern, label):
            return reason
    return None


NUM = ["abc", float("nan"), float("inf"), -1, 0, 3.5, 1e308, True, None, [1, 2], {"a": 1}]
STR = [7, "zz_desconocido", None, [], {}]
BOOL = ["abc", 2]
CONT = ["abc", 5, None]


def _load(text: str) -> dict:
    return yaml.load(text, Loader=_SolidumLoader)


def _dump(data) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def _available(model: str) -> bool:
    return model != "gmsh_grupos" or PLACA.is_file()


def _nodes(obj, route=()):
    """``(ruta, valor)`` de todo nodo del árbol."""
    yield route, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _nodes(v, route + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _nodes(v, route + (i,))


def _put(data, route, value):
    d = copy.deepcopy(data)
    cur = d
    for k in route[:-1]:
        cur = cur[k]
    cur[route[-1]] = value
    return d


def _remove(data, route):
    d = copy.deepcopy(data)
    cur = d
    for k in route[:-1]:
        cur = cur[k]
    del cur[route[-1]]
    return d


def mutations(data: dict, subtree: str | None = None):
    """``(etiqueta, datos mutados)`` de las mutaciones de los subárboles
    cubiertos (o sólo de ``subtree``). La etiqueta es la ruta con la
    mutación: ``elements.0.nodes.=[]``, ``mesh.structured.groups.-izq``."""
    for route, v in _nodes(data):
        if not route or route[0] not in COVERED or (subtree and route[0] != subtree):
            continue
        label = ".".join(map(str, route))
        if isinstance(v, bool):
            values = BOOL
        elif isinstance(v, (int, float)):
            values = NUM
        elif isinstance(v, str):
            values = STR
        elif isinstance(v, dict):
            values = CONT + [[]]
            yield f"{label}.+zz_clave", _put(data, route, {**v, "zz_clave": 1})
            for k in v:
                yield f"{label}.-{k}", _remove(data, route + (k,))
        elif isinstance(v, list):
            values = CONT + [{}, []]
            if v:
                yield f"{label}.-0", _put(data, route, v[1:])
                yield f"{label}.dup0", _put(data, route, v + [copy.deepcopy(v[0])])
        else:
            values = NUM
        for m in values:
            if m == v and type(m) is type(v):
                continue
            yield f"{label}.={m!r}", _put(data, route, m)


def _run(text: str, folder: Path):
    """``(código, excepción)`` de ``solidum.__main__.main`` sobre ``text``:
    la excepción que escapa de ``main`` (código 1), o ``None``."""
    from solidum.__main__ import main
    path = folder / "m.yaml"
    path.write_text(text, encoding="utf-8")
    try:
        return main([str(path)]), None
    except Exception as exc:  # noqa: BLE001 — es lo que mide el barrido
        return None, exc


def _deepest_solidum_function(exc) -> tuple[str, str] | None:
    """``(módulo, nombre calificado)`` de la función de Solidum más profunda
    de la traza de ``exc``."""
    found = None
    tb = exc.__traceback__
    while tb is not None:
        module = tb.tb_frame.f_globals.get("__name__", "")
        if module == "solidum" or module.startswith("solidum."):
            code = tb.tb_frame.f_code
            found = (module, getattr(code, "co_qualname", code.co_name))
        tb = tb.tb_next
    return found


def _exclusion_of(found) -> str | None:
    """La clave de :data:`EXCLUDED` que corresponde a ``found``. En Python
    3.10 (sin ``co_qualname``) se compara el último componente del nombre."""
    if found is None:
        return None
    module, qualname = found
    for key in EXCLUDED:
        k_module, k_qualname = key.split(":")
        if k_module == module and (k_qualname == qualname or (
                "." not in qualname and k_qualname.rsplit(".", 1)[-1] == qualname)):
            return key
    return None


@pytest.fixture(scope="module", autouse=True)
def _user_modules():
    """Los módulos de usuario cargados: sus tipos son también tipos del
    barrido (el lector los conoce si el YAML los declara)."""
    from solidum.user import available_user_modules, load_user_module
    for name in available_user_modules():
        load_user_module(name)


def _params():
    out = []
    for model, text in BASES.items():
        keys = [k for k in _load(text) if k in COVERED]
        for key in keys:
            marks = () if _available(model) else (
                pytest.mark.skip(reason="examples/placa.msh no disponible"),)
            out.append(pytest.param(model, key, id=f"{model}-{key}", marks=marks))
    return out


@pytest.mark.parametrize("model", [
    pytest.param(m, marks=() if _available(m) else (
        pytest.mark.skip(reason="examples/placa.msh no disponible"),)) for m in BASES])
def test_cada_modelo_base_del_barrido_termina_con_resultado(model, tmp_path):
    code, exc = _run(BASES[model], tmp_path)
    assert exc is None, f"{model}: {type(exc).__name__}: {exc}"
    assert code == 0


# Los valores absurdos de las mutaciones (1e308) dan desbordamientos numéricos
# que terminan en resultado o en análisis detenido: el aviso no es el objeto.
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("model,subtree", _params())
def test_toda_mutacion_termina_en_resultado_dato_invalido_o_analisis_detenido(
        model, subtree, tmp_path):
    """Sólo los códigos 0, 2 y 3: un error sin marca (código 1) fuera de
    :data:`EXCLUDED`, o un cuelgue (``faulthandler`` termina el proceso), es
    un fallo de Solidum."""
    base = _load(BASES[model])
    code, exc = _run(_dump(base), tmp_path)          # calienta Numba, sin límite
    assert exc is None and code == 0, (model, code, exc)
    failures = []
    count = 0
    for label, data in mutations(base, subtree):
        count += 1
        faulthandler.dump_traceback_later(LIMIT_S, exit=True, file=sys.__stderr__)
        try:
            code, exc = _run(_dump(data), tmp_path)
        finally:
            faulthandler.cancel_dump_traceback_later()
        if exc is not None:
            found = _deepest_solidum_function(exc)
            key = _exclusion_of(found)
            tolerated = key is not None and re.search(EXCLUDED[key][2], label)
            if not tolerated and _known_bug(model, label) is None:
                where = ":".join(found) if found else "fuera de Solidum"
                failures.append(f"{model}: {label} -> {type(exc).__name__} en {where}: "
                                f"{str(exc).splitlines()[0][:200] if str(exc) else ''}")
        elif code not in (0, 2, 3):
            failures.append(f"{model}: {label} -> código {code}")
    assert count > 0
    assert not failures, f"{len(failures)} de {count} mutaciones:\n" + "\n".join(failures[:30])


@pytest.mark.parametrize("model,label", FIXED_BUG_WITNESSES,
                         ids=[lab for _, lab in FIXED_BUG_WITNESSES])
def test_fallo_corregido_del_barrido_termina_en_0_2_o_3(model, label, tmp_path):
    """Regresión de los fallos que encontró el barrido (paso 3b): su testigo
    termina en 0, 2 o 3, sin traza."""
    assert _known_bug(model, label) is None
    found = {lab: data for lab, data in mutations(_load(BASES[model]))}
    code, exc = _run(_dump(found[label]), tmp_path)
    assert exc is None, f"{type(exc).__name__}: {exc}"
    assert code in (0, 2, 3)


@pytest.mark.parametrize("key", sorted(EXCLUDED))
def test_cada_exclusion_del_barrido_tiene_todavia_su_testigo(key, tmp_path):
    """Una exclusión que ya no recibe la traza de su testigo es obsoleta: se
    borra de :data:`EXCLUDED` (el barrido no debe tolerar más de lo que
    necesita)."""
    model, label, pattern = EXCLUDED[key]
    assert re.search(pattern, label), (key, label, pattern)
    base = _load(BASES[model])
    found = {lab: data for lab, data in mutations(base)}
    assert label in found, f"el testigo {model}: {label} ya no es una mutación del barrido"
    code, exc = _run(_dump(found[label]), tmp_path)
    assert exc is not None, (f"exclusión obsoleta: {key} (el testigo {model}: {label} termina "
                             f"con el código {code}); bórrela de EXCLUDED")
    assert _exclusion_of(_deepest_solidum_function(exc)) == key, (
        f"exclusión obsoleta: el testigo de {key} falla ahora en "
        f"{_deepest_solidum_function(exc)}: {exc}")


@pytest.mark.parametrize("where,old,new", [
    ("material", "{id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}",
     "{id: 1, type: Elastic2D, E: 1000.0, nu: 0.25, self: 1}"),
    ("bloque", "{name: placa, material: 1,", "{name: placa, self: 1, material: 1,"),
    ("solver", "solver: {type: NonlinearSolver, num_steps: 1}",
     "solver: {type: NonlinearSolver, num_steps: 1, self: 1}"),
])
def test_una_clave_self_es_un_parametro_desconocido(where, old, new, tmp_path):
    """El primer parámetro de la firma es el objeto que se construye, no un
    parámetro del dato: ``self: 1`` es una clave desconocida, código 2 (antes
    del arreglo, ``TypeError`` con traza; revisión del diff del paso 3b, I1)."""
    text = BASES["bloques_interfaz_refuerzo"]
    assert old in text, where
    code, exc = _run(text.replace(old, new), tmp_path)
    assert exc is None and code == 2, (code, exc)


def test_un_alias_de_yaml_recursivo_o_repetido_no_cuelga_la_lectura(tmp_path):
    """La pasada de finitud recorre cada contenedor una sola vez, también uno
    que se contiene a sí mismo o que comparten muchos alias (revisión del
    diff del paso 3b, I3): código 2 por la sección desconocida, sin traza y
    en menos de un segundo."""
    import time
    recursivo = BASES["solidos_inline"] + "zz_extra: &r [1, *r]\n"
    lineas = ["a0: &a0 [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]"]
    for k in range(1, 9):
        lineas.append(f"a{k}: &a{k} [" + ", ".join([f"*a{k - 1}"] * 10) + "]")
    exponencial = BASES["solidos_inline"] + "zz_extra:\n" + "".join(f"  {l}\n" for l in lineas)
    for text in (recursivo, exponencial):
        t0 = time.perf_counter()
        code, exc = _run(text, tmp_path)
        assert exc is None and code == 2, (code, exc)
        assert time.perf_counter() - t0 < 5.0


def test_las_bases_contienen_todas_las_claves_de_la_malla_y_de_las_interfaces():
    """Una clave que no está en ningún modelo base no la muta el barrido:
    las claves admitidas por el lector, tomadas de sus constantes, deben
    aparecer en alguna base."""
    from solidum.mesh.structured_blocks import BLOCK_KEYS, STRUCTURED_KEYS, _SEGMENT_KEYS
    present = set()
    for text in BASES.values():
        for route, v in _nodes(_load(text)):
            if isinstance(v, dict):
                present.update(v)
    expected = (set(BLOCK_KEYS) | set(_SEGMENT_KEYS) | set(STRUCTURED_KEYS)
                | set(YamlParser._INTERFACE_KEYS) | set(YamlParser._MESH_OPTIONAL)
                | set(YamlParser._MESH_RECIPE))
    assert not expected - present, sorted(expected - present)


# Referencia a un id de otra familia (revisión del plan del paso 2b, R8): un
# id que existe, pero en otra sección, es un dato inválido con su lugar.
CROSS_FAMILY = [
    ("marco_fibras", ("elements", 1, "material"), 7,
     "referencia a material inexistente (material=7)"),
    ("bloques_opciones", ("constraints", 0, "material"), 11,
     "material: referencia a material inexistente (11)"),
    ("bloques_opciones", ("constraints", 0, "bond", "law"), 2,
     "law: referencia a material de interfaz inexistente (2)"),
    ("bloques_opciones", ("interfaces", 0, "material"), 1,
     "no está declarado en 'interface_materials'"),
]


@pytest.mark.parametrize("model,route,value,text", CROSS_FAMILY,
                         ids=[".".join(map(str, c[1])) + f"={c[2]}" for c in CROSS_FAMILY])
def test_una_referencia_a_un_id_de_otra_familia_es_un_dato_invalido(
        model, route, value, text, tmp_path, capsys):
    code, exc = _run(_dump(_put(_load(BASES[model]), route, value)), tmp_path)
    assert exc is None, exc
    err = capsys.readouterr().err
    assert code == 2, err
    assert text in err, err
