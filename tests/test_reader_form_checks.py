"""Lo que el lector del YAML comprueba al leer, antes de calcular (ADR 0049,
paso 3b): forma y datos (fase i), con el plan del gancho y sin construir, y la
geometría de la configuración de referencia (fase iii); las piezas nuevas que
lo sostienen (``Domain.add_node``, ``segment_length``, ``N_NODES``,
``check_arguments``, ``check_keywords``, ``unknown_parameters``) y el
refuerzo embebido que ya no se cuelga."""
from __future__ import annotations

import faulthandler
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import solidum  # noqa: F401  (registros)
from solidum.core.domain import Domain
from solidum.core.errors import InvalidParameterError
from solidum.core.node import Node
from solidum.core.parameters import (
    _class_plan, check_arguments, check_keywords, node_count_text, unknown_parameters)
from solidum.registry import ElementRegistry, Registry, SolverRegistry
from solidum.utils.yaml_parser import YamlParser, YamlValidationError

ROOT = Path(__file__).resolve().parents[1]
PLACA = ROOT / "examples" / "placa.msh"
needs_placa = pytest.mark.skipif(not PLACA.is_file(), reason="examples/placa.msh no disponible")


def _write(tmp_path, text: str) -> Path:
    path = tmp_path / "m.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _errors(tmp_path, text: str) -> list[str]:
    """Errores del lector para ``text`` (lista vacía si se lee)."""
    try:
        YamlParser(str(_write(tmp_path, text))).parse()
    except YamlValidationError as exc:
        return exc.errors
    return []


def _main(tmp_path, text: str, capsys) -> tuple[int, str]:
    from solidum.__main__ import main
    code = main([str(_write(tmp_path, text))])
    return code, capsys.readouterr().err


@pytest.fixture(scope="module", autouse=True)
def _user_modules():
    from solidum.user import available_user_modules, load_user_module
    for name in available_user_modules():
        load_user_module(name)


BARRA = """
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 2.0e11}
elements:
  - {id: 1, type: Truss2D, material: 1, A: 0.01, nodes: [1, 2]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
point_loads:
  - {node_id: 2, ux: 1.0e3}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
"""

SOLIDOS = """
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [1.0, 1.0]}
  - {id: 4, coords: [0.0, 1.0]}
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
elements:
  - {id: 1, type: Quad4, material: 1, thickness: 0.1, nodes: [1, 2, 3, 4]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 4, ux: 0.0}
  - {node_id: 2, ux: 0.001}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
"""

GMSH = f"""
mesh: {PLACA.as_posix()}
mesh_material: 1
mesh_physical_groups:
  Dominio_Placa: {{element: Tri3, material: 1, thickness: 0.02}}
materials:
  - {{id: 1, type: Elastic2D, E: 200.0e9, nu: 0.3}}
  - {{id: 2, type: Elastic1D, E: 200.0e9}}
boundary_conditions_by_group:
  - {{group_name: Apoyo_Izquierdo, ux: 0.0, uy: 0.0}}
  - {{group_name: Carga_Derecha, ux: 0.0001}}
solver: {{type: LinearSolver}}
output: {{file_name: m, log_level: ERROR}}
"""

REFUERZO = """
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
  - {id: 2, type: Elastic1D, E: 2.0e5}
mesh_element: Quad4
mesh_thickness: 0.2
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 4, n: 4}, y: {length: 2, n: 4}}
    groups:
      izq: "near(x, 0)"
      der: "near(x, 4)"
constraints:
  - {type: EmbeddedReinforcement, points: [[0.3, 0.55], [3.7, 0.55]], area: 0.01, material: 2}
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
  - {group_name: der, ux: 0.001}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
"""


# ---------------------------------------------------------------------------
# Casos del inventario: código 2 y su texto
# ---------------------------------------------------------------------------

INVENTARIO = [
    ("quad4_horario", lambda: SOLIDOS.replace("nodes: [1, 2, 3, 4]", "nodes: [1, 4, 3, 2]"),
     "Jacobiano negativo o cero en Quad4"),
    ("elements_no_lista", lambda: BARRA.replace(
        "elements:\n  - {id: 1, type: Truss2D, material: 1, A: 0.01, nodes: [1, 2]}",
        "elements: 5"), "El bloque 'elements' debe ser una lista"),
    ("coords_texto", lambda: BARRA.replace("coords: [1.0, 0.0]", "coords: ['a', 0]"),
     "nodes[1] (id=2): las coordenadas deben ser números"),
    ("mesh_thickness_texto", lambda: REFUERZO.replace("mesh_thickness: 0.2",
                                                     "mesh_thickness: 'abc'"),
     "mesh_thickness debe ser un número"),
    ("malla_inexistente", lambda: GMSH.replace(PLACA.as_posix(), "no_existe.msh"),
     "mesh: no existe el archivo 'no_existe.msh'"),
    ("gmsh_material_incompatible", lambda: GMSH.replace("{element: Tri3, material: 1,",
                                                        "{element: Tri3, material: 2,"),
     "incompatibilidad dimensional"),
]


@pytest.mark.parametrize("make,text", [pytest.param(m, t, id=n, marks=(
    (needs_placa,) if "gmsh" in n or "malla" in n else ())) for n, m, t in INVENTARIO])
def test_un_dato_invalido_de_las_fases_de_lectura_sale_con_codigo_2_y_su_lugar(
        make, text, tmp_path, capsys):
    code, err = _main(tmp_path, make(), capsys)
    assert code == 2, err
    assert text in err, err


# ---------------------------------------------------------------------------
# Fase (i): ids, nodos y claves con su tipo
# ---------------------------------------------------------------------------

def test_un_id_escrito_con_decimales_de_valor_entero_es_el_id_entero(tmp_path, capsys):
    texto = (BARRA.replace("{id: 1, coords", "{id: 1.0, coords")
             .replace("{id: 2, coords", "{id: 2.0, coords")
             .replace("{id: 1, type: Truss2D", "{id: 1.0, type: Truss2D")
             .replace("nodes: [1, 2]", "nodes: [1.0, 2.0]"))
    code, err = _main(tmp_path, texto, capsys)
    assert code == 0, err


@pytest.mark.parametrize("valor", ["3.5", "true", "'a'"])
@pytest.mark.parametrize("sitio", ["nodo", "material", "elemento"])
def test_un_id_que_no_es_entero_se_rechaza_al_leer(sitio, valor, tmp_path):
    viejo = {"nodo": "{id: 2, coords", "material": "{id: 1, type: Elastic1D",
             "elemento": "{id: 1, type: Truss2D"}[sitio]
    nuevo = viejo.replace("id: 2," if sitio == "nodo" else "id: 1,", f"id: {valor},")
    errores = _errors(tmp_path, BARRA.replace(viejo, nuevo))
    assert any("'id' debe ser un id entero" in e for e in errores), errores


def test_una_clave_desconocida_en_un_nodo_se_rechaza(tmp_path):
    errores = _errors(tmp_path, BARRA.replace("{id: 2, coords: [1.0, 0.0]}",
                                              "{id: 2, coords: [1.0, 0.0], zz: 1}"))
    assert "nodes[1]: claves desconocidas ['zz']; se admiten ['id', 'coords']." in errores


def test_element_id_en_un_elemento_se_rechaza(tmp_path):
    errores = _errors(tmp_path, BARRA.replace("A: 0.01, nodes", "A: 0.01, element_id: 9, nodes"))
    assert any("clave no admitida 'element_id'" in e for e in errores), errores


def test_los_elementos_invertidos_se_rechazan_al_leer_juntos(tmp_path):
    """El det J de la referencia se comprueba en la fase de la malla, antes de
    calcular: un Quad4 y un Tri3 invertidos salen juntos en el error del
    lector (sólo ``YamlParser.parse``), cada uno con su texto (revisión del
    diff del paso 3b, I6)."""
    texto = """
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [1.0, 1.0]}
  - {id: 4, coords: [0.0, 1.0]}
  - {id: 5, coords: [2.0, 0.0]}
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
elements:
  - {id: 1, type: Quad4, material: 1, thickness: 1.0, nodes: [1, 4, 3, 2]}
  - {id: 2, type: Tri3, material: 1, thickness: 1.0, nodes: [2, 3, 5]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
solver: {type: LinearSolver}
output: {log_level: ERROR}
"""
    errores = _errors(tmp_path, texto)
    assert len(errores) == 2, errores
    assert any(e.startswith("Jacobiano negativo o cero en Quad4 id=1.") for e in errores), errores
    assert any(e.startswith("Jacobiano negativo o cero en Tri3 id=2.") for e in errores), errores


def test_un_id_de_nodo_booleano_en_un_elemento_se_rechaza(tmp_path):
    errores = _errors(tmp_path, BARRA.replace("nodes: [1, 2]", "nodes: [true, 2]"))
    assert any("nodes[0] debe ser un id entero (se recibió true)" in e for e in errores), errores


def test_el_numero_de_nodos_de_un_elemento_es_el_de_su_clase(tmp_path):
    texto = SOLIDOS.replace("{id: 1, type: Quad4, material: 1, thickness: 0.1, nodes: [1, 2, 3, 4]}",
                            "{id: 1, type: Tri3, material: 1, thickness: 0.1, nodes: [1, 2, 3, 4]}")
    errores = _errors(tmp_path, texto)
    assert "elements[0]: Tri3(id=1): requiere exactamente 3 nodos (se recibieron 4)." in errores


def test_los_numeros_no_finitos_se_informan_solos_con_su_ruta(tmp_path):
    texto = (BARRA.replace("coords: [0.0, 0.0]", "coords: [0.0, .nan]")
             .replace("E: 2.0e11", "E: -.inf"))
    assert _errors(tmp_path, texto) == ["nodes[0].coords[1]: .nan no es un número finito.",
                                        "materials[0].E: -.inf no es un número finito."]


# ---------------------------------------------------------------------------
# Claves de la malla: declaradas aunque no se usen; el material por
# omisión, sólo si se usa
# ---------------------------------------------------------------------------

@needs_placa
def test_una_malla_de_gmsh_cuyos_grupos_declaran_su_material_no_necesita_el_id_1(
        tmp_path, capsys):
    texto = (GMSH.replace("mesh_material: 1\n", "")
             .replace("{id: 1, type: Elastic2D", "{id: 5, type: Elastic2D")
             .replace("{element: Tri3, material: 1,", "{element: Tri3, material: 5,"))
    code, err = _main(tmp_path, texto, capsys)
    assert code == 0, err


@needs_placa
def test_el_material_por_omision_inexistente_es_error_si_una_receta_lo_usa(tmp_path):
    texto = (GMSH.replace("mesh_material: 1\n", "")
             .replace("{id: 1, type: Elastic2D", "{id: 5, type: Elastic2D")
             .replace("  Dominio_Placa: {element: Tri3, material: 1, thickness: 0.02}\n",
                      "  Dominio_Placa: {element: Tri3, thickness: 0.02}\n"))
    errores = _errors(tmp_path, texto)
    assert any("falta 'material'" in e and "el id 1 por omisión no existe" in e
               for e in errores), errores


@needs_placa
def test_una_clave_de_malla_declarada_se_comprueba_aunque_ningun_grupo_la_use(tmp_path):
    errores = _errors(tmp_path, GMSH.replace("mesh_material: 1\n",
                                             "mesh_material: 1\nmesh_thickness: -1.0\n"))
    assert errores == ["mesh_thickness debe ser positivo (se recibió -1.0)."], errores


@needs_placa
def test_null_en_mesh_material_y_en_element_vale_como_no_declarado(tmp_path, capsys):
    texto = (GMSH.replace("mesh_material: 1\n", "mesh_material: null\n")
             .replace("{element: Tri3, material: 1,", "{element: null, material: 1,"))
    code, err = _main(tmp_path, texto, capsys)
    assert code == 0, err


# ---------------------------------------------------------------------------
# Fase (iii): la geometría de la referencia
# ---------------------------------------------------------------------------

def _quad8_cuarto_de_punto():
    from solidum.elements.solid_2d import Quad8
    from solidum.materials.elastic_2d import Elastic2D
    coords = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
              [0.25, 0.0], [1.0, 0.5], [0.5, 1.0], [0.0, 0.25]]
    dom = Domain()
    nodes = [dom.add_node(i + 1, c) for i, c in enumerate(coords)]
    dom.add_element(Quad8(1, nodes, Elastic2D(E=1.0, nu=0.3)))
    return dom


def test_un_quad8_de_cuarto_de_punto_no_se_rechaza_al_leer():
    """det J = 0 en el vértice del cuarto de punto, pero positivo en los
    puntos de integración: el cálculo lo admite y la lectura también."""
    from solidum.mesh.quality import nonpositive_jacobian_ids, reference_geometry_problems
    dom = _quad8_cuarto_de_punto()
    assert nonpositive_jacobian_ids(dom.elements.values()) == {}
    assert reference_geometry_problems(dom) == []


def test_un_quad4_invertido_se_rechaza_al_leer():
    from solidum.elements.solid_2d import Quad4
    from solidum.materials.elastic_2d import Elastic2D
    from solidum.mesh.quality import nonpositive_jacobian_ids, reference_geometry_problems
    dom = Domain()
    coords = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]       # horario
    nodes = [dom.add_node(i + 1, c) for i, c in enumerate(coords)]
    dom.add_element(Quad4(7, nodes, Elastic2D(E=1.0, nu=0.3)))
    assert nonpositive_jacobian_ids(dom.elements.values()) == {Quad4: [7]}
    assert reference_geometry_problems(dom) == [
        "Jacobiano negativo o cero en Quad4 id=7. Revisa la conectividad (orden de nodos) o la "
        "distorsión del elemento."]


def test_las_coordenadas_no_finitas_de_un_nodo_se_informan():
    from solidum.mesh.quality import reference_geometry_problems
    dom = Domain()
    dom.add_node(1, [0.0, 0.0])
    dom.nodes[2] = Node(2, [math.nan, 0.0])          # sin pasar por add_node
    assert reference_geometry_problems(dom) == [
        "1 nodo(s) con coordenadas que no son números finitos: 2."]


# ---------------------------------------------------------------------------
# Domain.add_node
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("node_id,coords,text", [
    (True, [0.0, 0.0], "debe ser un id entero"),
    (10 ** 30, [0.0, 0.0], "debe ser un id entero"),
    (1, [0.0], "deben ser una lista de 2 o 3 números"),
    (1, [0.0, 0.0, 0.0, 0.0], "deben ser una lista de 2 o 3 números"),
    (1, "ab", "deben ser"),
    (1, [True, 0.0], "deben ser números"),
    (1, ["a", 0.0], "deben ser números"),
    (1, [math.nan, 0.0], "deben ser números finitos"),
    (1, [10 ** 400, 0.0], "deben ser números finitos"),
], ids=["id_booleano", "id_enorme", "una_coordenada", "cuatro_coordenadas", "texto", "booleano", "letra",
        "nan", "entero_enorme"])
def test_add_node_rechaza_un_id_o_unas_coordenadas_invalidas(node_id, coords, text):
    with pytest.raises(InvalidParameterError, match=text):
        Domain().add_node(node_id, coords)


def test_add_node_acepta_enteros_y_flotantes_de_numpy_y_guarda_las_coordenadas_tal_cual():
    dom = Domain()
    coords = [1, 2]
    assert dom.add_node(1, coords).coordinates is coords
    dom.add_node(2, [np.float64(0.5), np.float64(1.5), 2.0])
    dom.add_node(np.int64(3), [0.0, 0.0])
    assert dom.nodes[1].coordinates == [1, 2]


# ---------------------------------------------------------------------------
# segment_length
# ---------------------------------------------------------------------------

def test_segment_length_es_igual_bit_a_bit_a_la_formula_de_siempre():
    from solidum.elements._line import segment_length
    rng = random.Random(20261221)
    for _ in range(400):
        dx, dy, dz = (rng.uniform(-1e3, 1e3) * 10 ** rng.randint(-6, 6) for _ in range(3))
        assert segment_length(dx, dy) == math.sqrt(dx**2 + dy**2)
        assert segment_length(dx, dy, dz) == math.sqrt(dx**2 + dy**2 + dz**2)


def test_segment_length_no_desborda_en_los_cuadrados_y_rechaza_lo_no_representable():
    """Sin desbordar ni anularse en los cuadrados; con la potencia de L del
    elemento, ``Lᵖ`` y ``1/Lᵖ`` representables (revisión del diff del paso
    3b, I10): en una barra (p = 1) una longitud de 1e110 vale; en un marco
    (p = 3), no."""
    from solidum.elements._line import segment_length
    assert segment_length(1e100, 1.0) == math.hypot(1e100, 1.0)
    assert segment_length(1e100, 1.0, 2.0) == math.hypot(1e100, 1.0, 2.0)
    assert segment_length(1e-200, 0.0) == 1e-200      # el cuadrado se anula
    assert segment_length(1e110, 0.0) == 1e110
    with pytest.raises(InvalidParameterError, match=r"demasiado grande .*\(L³ no es"):
        segment_length(1e110, 0.0, power=3)
    with pytest.raises(InvalidParameterError, match=r"demasiado pequeña .*\(1/L³ no es"):
        segment_length(1e-120, 0.0, power=3)
    with pytest.raises(InvalidParameterError, match="no es un número finito"):
        segment_length(math.inf, 0.0)
    with pytest.raises(InvalidParameterError, match="no es un número finito"):
        segment_length(1.5e308, 1.5e308)
    assert segment_length(0.0, 0.0) == 0.0             # la longitud nula la rechaza el elemento


# ---------------------------------------------------------------------------
# Refuerzo embebido: sin cuelgues y con el componente una sola vez
# ---------------------------------------------------------------------------

def test_un_punto_del_refuerzo_lejisimo_termina_pronto_con_su_error(tmp_path, capsys):
    """Antes no terminaba (la bisección del corte con un anfitrión no
    avanzaba): un cuelgue lo corta ``faulthandler``, que termina el proceso
    con la traza de dónde estaba (ADR 0049, paso 3b)."""
    _main(tmp_path, REFUERZO, capsys)                 # calienta Numba, sin límite
    t0 = time.perf_counter()
    faulthandler.dump_traceback_later(60, exit=True, file=sys.__stderr__)
    try:
        code, err = _main(tmp_path, REFUERZO.replace("[3.7, 0.55]", "[1.0e308, 0.55]"), capsys)
    finally:
        faulthandler.cancel_dump_traceback_later()
    assert time.perf_counter() - t0 < 5.0
    assert code == 2, err
    assert "no está dentro de ningún elemento anfitrión" in err, err
    assert err.count("EmbeddedReinforcement: ") == 1, err


def test_un_error_de_apply_lleva_el_componente_una_sola_vez(tmp_path, capsys):
    code, err = _main(tmp_path, REFUERZO.replace("material: 2}", "material: 2, hosts: [999]}"),
                      capsys)
    assert code == 2, err
    assert "constraints[0]: EmbeddedReinforcement: anfitriones inexistentes [999]." in err, err
    assert err.count("EmbeddedReinforcement: ") == 1, err


# ---------------------------------------------------------------------------
# check_arguments, check_keywords, unknown_parameters
# ---------------------------------------------------------------------------

def test_unknown_parameters_da_el_texto_unico():
    assert unknown_parameters({"a": 1, "zz": 2}, ("a", "b")) == [
        "parámetro desconocido zz (admitidos: a, b)"]
    assert unknown_parameters(["x"], ()) == ["parámetro desconocido x (admitidos: ninguno)"]


def test_check_arguments_comprueba_sin_construir_con_los_textos_del_gancho():
    from solidum.materials.elastic_2d import Elastic2D
    problemas = check_arguments(Elastic2D, {"E": "abc", "zz": 1})
    assert any(p.startswith("parámetro desconocido zz (admitidos:") for p in problemas), problemas
    assert "E debe ser un número (se recibió 'abc')." in problemas, problemas
    assert "falta el parámetro obligatorio nu." in problemas, problemas
    assert check_arguments(Elastic2D, {"E": 1.0, "nu": 0.3}) == []


def test_check_keywords_rechaza_una_clave_desconocida_de_un_mapa():
    def receta(fc0: float, *, f_yh: float, k_e=None):
        return fc0
    with pytest.raises(InvalidParameterError) as exc:
        check_keywords(receta, {"fc0": "x", "zz": 1})
    assert exc.value.problems == [
        "parámetro desconocido zz (admitidos: fc0, f_yh, k_e).",
        "fc0 debe ser un número (se recibió 'x').",
        "falta el parámetro obligatorio f_yh."]


def test_una_clave_desconocida_en_confinement_es_un_dato_invalido(tmp_path, capsys):
    texto = BARRA.replace("{id: 1, type: Elastic1D, E: 2.0e11}",
                          "{id: 1, type: ManderConcrete1D, confinement: {fc0: 30.0e6, zz: 1}}")
    code, err = _main(tmp_path, texto, capsys)
    assert code == 2, err
    assert "confinement: parámetro desconocido zz" in err, err


# ---------------------------------------------------------------------------
# Número de nodos: dato de la clase
# ---------------------------------------------------------------------------

def _load_user_modules():
    from solidum.user import available_user_modules, load_user_module
    for name in available_user_modules():
        load_user_module(name)


def _element_names():
    """Los elementos registrados, con los de los módulos de usuario (se
    cargan al recolectar: la lista se arma antes de los fixtures)."""
    _load_user_modules()
    return ElementRegistry.names()


@pytest.mark.parametrize("name", _element_names())
def test_el_gancho_rechaza_un_numero_de_nodos_distinto_del_de_la_clase(name):
    cls = ElementRegistry.get(name)
    n = cls.N_NODES
    with pytest.raises(InvalidParameterError) as exc:
        cls(element_id=1, nodes=[object()] * (n + 1))
    assert exc.value.problems[0] == f"{cls.__name__}(id=1): {node_count_text(n, n + 1)}.", \
        exc.value.problems


# ---------------------------------------------------------------------------
# Componentes × firma, por el YAML: cada escalar anotado se comprueba al leer
# ---------------------------------------------------------------------------

def _first_scalar(cls) -> str | None:
    skip = {"convergence", "assembler"}
    for entry in _class_plan(cls).entries:
        if entry.spec is not None and entry.name not in skip:
            return entry.name
    return None


def _component_cases():
    _load_user_modules()
    cases = []
    for fam in Registry.families():
        for kind in fam.names():
            cls = fam.get(kind)
            if callable(getattr(cls, "from_yaml", None)) or _first_scalar(cls) is None:
                continue
            cases.append(pytest.param(fam.YAML_SECTION, kind, id=f"{fam.YAML_SECTION}-{kind}"))
    for kind in ElementRegistry.names():
        if _first_scalar(ElementRegistry.get(kind)) is not None:
            cases.append(pytest.param("elements", kind, id=f"elements-{kind}"))
    for kind in SolverRegistry.names():
        if _first_scalar(SolverRegistry.get(kind)) is not None:
            cases.append(pytest.param("solver", kind, id=f"solver-{kind}"))
    return cases


@pytest.mark.parametrize("section,kind", _component_cases())
def test_un_escalar_invalido_de_un_componente_lo_rechaza_el_lector_con_su_lugar(
        section, kind, tmp_path):
    from solidum.user import user_module_of
    if section == "elements":
        cls = ElementRegistry.get(kind)
    elif section == "solver":
        cls = SolverRegistry.get(kind)
    else:
        cls = next(f for f in Registry.families() if f.YAML_SECTION == section).get(kind)
    param = _first_scalar(cls)
    module = user_module_of(cls)
    lines = [f"user_modules: [{module}]"] if module else []
    lines += ["nodes:", "  - {id: 1, coords: [0.0, 0.0]}", "  - {id: 2, coords: [1.0, 0.0]}"]
    if section == "elements":
        lines += ["elements:", f"  - {{id: 1, type: {kind}, nodes: [1, 2], {param}: {{a: 1}}}}"]
        expected = f"elements[0]: {cls.__name__}(id=1): {param} debe ser"
    elif section == "solver":
        lines += [f"solver: {{type: {kind}, {param}: {{a: 1}}}}"]
        expected = f"solver: {kind}: {param} debe ser"
    else:
        lines += [f"{section}:", f"  - {{id: 1, type: {kind}, {param}: {{a: 1}}}}"]
        expected = f"{section}[0] (id=1): {cls.__name__}: {param} debe ser"
    errores = _errors(tmp_path, "\n".join(lines) + "\n")
    assert any(e.startswith(expected) for e in errores), (expected, errores)
