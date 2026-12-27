"""Selectores de nodos, cargas y archivos al leer (ADR 0049, paso 5a).

Un solo resolutor (:mod:`solidum.utils.node_selection`) para los apoyos, las
cargas puntuales y las masas, en el nivel raíz y en las etapas: sus errores
salen al leer, juntos, con su lugar y la marca de entrada (código 2), sin
calcular nada. Las cargas puntuales se resuelven al leer y se suman en el
orden de siempre (resultados bit a bit). Un archivo que no existe, que no está
en UTF-8 o que no es un YAML válido es también un dato inválido.
"""
from __future__ import annotations

import errno
import itertools
import textwrap

import numpy as np
import pytest

import solidum
from solidum.core.errors import ModelInputError
from solidum.utils.yaml_parser import ModelFileNotFoundError, YamlParser, YamlValidationError

PLACA = """\
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
mesh_element: Quad4
mesh_thickness: 0.1
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 2, n: 4}, y: {length: 1, n: 2}}
    groups:
      izq: "near(x, 0)"
      der: "near(x, 2)"
      punta: "near(x, 2) and near(y, 1)"
"""

BARRA = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 2.0e11, density: 7850.0}
elements:
  - {id: 1, type: Truss2D, material: 1, A: 0.01, nodes: [1, 2]}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
"""


def _yaml(tmp_path, text: str, name: str = "m.yaml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def _errors(tmp_path, text: str) -> list[str]:
    with pytest.raises(YamlValidationError) as info:
        YamlParser(str(_yaml(tmp_path, text))).parse()
    return info.value.errors


# ---------------------------------------------------------------------------
# Los tres bloques, juntos y con su lugar
# ---------------------------------------------------------------------------

def test_apoyos_cargas_y_masas_invalidos_salen_juntos_con_su_lugar(tmp_path):
    """Los tres bloques son independientes: sus errores salen en la misma
    lectura (revisión del plan del paso 5, T13), cada uno con su entrada."""
    errors = _errors(tmp_path, PLACA + """\
boundary_conditions_by_group:
  - {group_name: Arriba, ux: 0.0}
point_loads_by_node:
  - {node_id: 99, ux: 1.0}
nodal_masses_by_group:
  - {group_name: izq, rz: 1.0}
""")
    text = "\n".join(errors)
    assert "boundary_conditions_by_group[0]: no existe el grupo 'Arriba'" in text
    assert "point_loads_by_node[0]: no hay ningún nodo 99 en el modelo" in text
    assert "nodal_masses_by_group[0]: 3 nodos no tienen el grado de libertad 'rz'" in text
    assert len(errors) == 3, errors


def test_un_nodo_sin_grados_de_libertad_es_un_error_de_entrada(tmp_path):
    """Un modelo sin elementos deja los nodos sin grados de libertad: antes,
    traza de Python al aplicar el apoyo."""
    errors = _errors(tmp_path, BARRA.replace(
        "elements:\n  - {id: 1, type: Truss2D, material: 1, A: 0.01, nodes: [1, 2]}\n",
        "elements: []\n"))
    assert any("no tiene grados de libertad: ningún elemento lo usa" in e for e in errors), errors


@pytest.mark.parametrize("entrada,texto", [
    ("boundary_conditions_by_node: [{node_id: 1, group_name: izq, ux: 0.0}]",
     "['group_name'] no son claves de 'boundary_conditions_by_node'"),
    ("boundary_conditions_by_coord: [{loc: x_min, coord: x, val: 0.0, ux: 0.0}]",
     "declare 'loc' o el par 'coord'/'val', no los dos"),
    ("point_loads_by_group: {der: {group_name: der, ux: 1.0}}",
     "en la forma de diccionario el grupo es la clave"),
    ("point_loads_by_node: [{node_id: 3, ux: '1.0'}]", "Escríbalo sin comillas"),
    ("point_loads_by_node: [{node_id: 3, ux: '2*x'}]",
     "Las cargas puntuales no admiten expresiones"),
    ("boundary_conditions_by_node: [{node_id: 1}]", "no declara ningún grado de libertad"),
    ("boundary_conditions_by_node: [{node_id: true, ux: 0.0}]", "debe ser un id entero"),
    ("boundary_conditions_by_coord: [{coord: x, val: 0.0, ux: 0.0, tol: 0}]",
     "'tol' debe ser un número finito positivo"),
    ("point_loads_by_node: 5", "debe ser una lista de entradas"),
    ("nodal_masses: [7]", "cada entrada debe ser un diccionario"),
])
def test_la_forma_de_cada_entrada_se_comprueba_antes_de_construir_el_modelo(
        tmp_path, entrada, texto):
    """Fase (i): la clave del selector de su tipo y ninguna de otro, ids
    enteros, valores numéricos (un número entre comillas es un texto;
    una carga puntual no admite expresiones) y al menos un grado de
    libertad."""
    errors = _errors(tmp_path, PLACA + entrada + "\n")
    assert any(texto in e for e in errors), errors


# ---------------------------------------------------------------------------
# Etapas: al leer, sin calcular las anteriores
# ---------------------------------------------------------------------------

ETAPAS = PLACA + """\
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
stages:
  - name: uno
    loads:
      point_loads_by_group: {punta: {uy: -0.001}}
    solver: {type: NonlinearSolver, num_steps: 2}
  - name: dos
    loads:
      point_loads_by_node: [{node_id: 99, uy: -0.001}]
      point_loads_by_coord: {borde: {coord: y, val: 7.0, uy: -0.001}}
    boundary_conditions_by_group:
      - {group_name: Nada, ux: 0.0}
    solver: {type: NonlinearSolver, num_steps: 2}
output: {file_name: m, log_level: ERROR}
"""


def test_los_apoyos_y_las_cargas_de_una_etapa_posterior_salen_al_leer(tmp_path, monkeypatch):
    """Antes, las cargas de la etapa 2 daban traza después de calcular la 1.
    Ahora salen al leer, juntas, sin construir ningún solver."""
    from solidum.math.solvers import nonlinear
    calls = []
    monkeypatch.setattr(nonlinear.NonlinearSolver, "solve",
                        lambda self, *a, **k: calls.append(1))
    with pytest.raises(YamlValidationError) as info:
        solidum.load_yaml(str(_yaml(tmp_path, ETAPAS)))
    text = "\n".join(info.value.errors)
    assert "stages[1] ('dos').loads.point_loads_by_node[0]: no hay ningún nodo 99" in text
    assert "stages[1] ('dos').loads.point_loads_by_coord['borde']: ningún nodo casa" in text
    assert "stages[1] ('dos').boundary_conditions_by_group[0]: no existe el grupo 'Nada'" in text
    assert not calls


def test_el_comando_da_codigo_2_sin_escribir_resultados(tmp_path):
    from solidum.__main__ import main
    path = _yaml(tmp_path, ETAPAS)
    assert main([str(path)]) == 2
    assert not list(tmp_path.glob("m_*.vtu"))


def test_los_apoyos_de_una_etapa_se_aplican_desde_lo_resuelto_al_leer(tmp_path):
    """El cálculo no vuelve a resolver los apoyos de las etapas: aplica las
    ternas de la lectura."""
    text = ETAPAS.replace("      point_loads_by_node: [{node_id: 99, uy: -0.001}]\n", "") \
        .replace("      point_loads_by_coord: {borde: {coord: y, val: 7.0, uy: -0.001}}\n", "") \
        .replace("      - {group_name: Nada, ux: 0.0}\n",
                 "      - {group_name: der, ux: 0.001}\n"
                 "    boundary_conditions_by_coord:\n"
                 "      x_max: {uy: 0.002}\n") \
        .replace("    loads:\n    boundary", "    boundary")
    model = solidum.load_yaml(str(_yaml(tmp_path, text)))
    parser = model.parser
    targets = parser._stage_bc_targets[1]
    assert {(n.id, d) for n, d, _ in targets} == parser._stage_prescribed[1]
    assert parser.stage_prescribed_dofs() >= parser._stage_prescribed[1]
    # Se quita el grupo del modelo después de leer: si el cálculo volviera a
    # resolver los apoyos, fallaría (revisión del diff del paso 5a, V6). Los
    # dos bloques prescriben grados de libertad distintos de los mismos nodos
    # (x = 2): con el mismo, y valores distintos, la lectura lo rechaza (D14).
    der = model.domain.physical_groups.pop("der")
    parser.apply_stage_boundary_conditions(parser.stages[1], "stages[1]")
    bcs = [model.domain.nodes[i].boundary_conditions for i in der]
    assert [bc["ux"] for bc in bcs] == [0.001] * len(der)
    assert [bc["uy"] for bc in bcs] == [0.002] * len(der)
    parser.restore_root_boundary_conditions()


# ---------------------------------------------------------------------------
# Un grado de libertad con dos valores impuestos (ADR 0049, D14)
# ---------------------------------------------------------------------------

ESQUINA = PLACA + """\
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0}
boundary_conditions_by_coord:
  abajo: {coord: y, val: 0.0, ux: 0.001, uy: 0.0, tol: 1.0e-6}
"""


def test_dos_selecciones_con_valores_distintos_en_una_esquina_son_un_error_que_dice_como_decidirla(
        tmp_path):
    text = "\n".join(_errors(tmp_path, ESQUINA))
    assert ("boundary_conditions_by_group[0]: prescribe ux = 0 en el nodo 1, que "
            "boundary_conditions_by_coord['abajo'] ya prescribe con ux = 0.001") in text
    assert "una entrada de boundary_conditions_by_node decide el valor" in text


@pytest.mark.parametrize("valor", [0.0, 0.001, 0.0005])
def test_una_entrada_por_nodo_decide_la_esquina_y_el_registro_lo_dice(tmp_path, caplog, valor):
    """Gana la entrada por nodo, sea cual sea el orden de los bloques y aunque
    su valor no sea ninguno de los dos (el orden de aplicación de antes daba
    siempre el del grupo, el último)."""
    path = _yaml(tmp_path, ESQUINA + f"boundary_conditions_by_node:\n"
                                     f"  - {{node_id: 1, ux: {valor}}}\n")
    with caplog.at_level("INFO", logger="solidum"):
        parser = YamlParser(str(path))
        domain = parser.parse()
    corner = domain.nodes[1]
    assert tuple(corner.coordinates[:2]) == (0.0, 0.0)
    assert corner.boundary_conditions["ux"] == valor
    assert corner.boundary_conditions["uy"] == 0.0
    assert ("Apoyo decidido por nodo: boundary_conditions_by_node[0]: "
            f"ux = {valor:g} en el nodo 1") in caplog.text
    # Los demás nodos de cada selección conservan su valor.
    others = [n for n in domain.nodes.values() if n.id != 1]
    assert {n.boundary_conditions.get("ux") for n in others
            if abs(n.coordinates[0]) < 1e-9} == {0.0}
    assert {n.boundary_conditions.get("ux") for n in others
            if abs(n.coordinates[1]) < 1e-9} == {0.001}


def test_una_entrada_por_nodo_contra_una_sola_seleccion_sigue_siendo_un_error(tmp_path):
    """Sin dos selecciones que discrepen no hay nada que decidir: el
    empotrado más otro valor en el mismo nodo son dos datos que se
    contradicen."""
    text = "\n".join(_errors(tmp_path, PLACA + """\
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
boundary_conditions_by_node:
  - {node_id: 1, uy: 0.01}
"""))
    assert ("boundary_conditions_by_group[0]: prescribe uy = 0 en el nodo 1, que "
            "boundary_conditions_by_node[0] ya prescribe con uy = 0.01. Un grado de libertad "
            "no admite dos valores impuestos.") in text
    assert "decide el valor" not in text


def test_dos_entradas_por_nodo_distintas_no_se_deciden(tmp_path):
    text = "\n".join(_errors(tmp_path, ESQUINA + """\
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0}
  - {node_id: 1, ux: 0.001}
"""))
    assert "Un grado de libertad no admite dos valores" in text


def test_el_mismo_valor_dos_veces_vale(tmp_path):
    domain = YamlParser(str(_yaml(tmp_path, PLACA + """\
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
boundary_conditions_by_coord:
  abajo: {coord: y, val: 0.0, uy: 0.0, tol: 1.0e-6}
""")) ).parse()
    assert domain.nodes[1].boundary_conditions == {"ux": 0.0, "uy": 0.0}


@pytest.mark.parametrize("etapa", [
    {"boundary_conditions": {"boundary_conditions_by_node": [{"ux": 0.0}]}},
    {"boundary_conditions": {"boundary_conditions_by_node": [{"node_id": 2, "ux": "abc"}]}},
    {"boundary_conditions": {"boundary_conditions_by_coord": [{"loc": "x_max", "tol": "a",
                                                                "ux": 0.0}]}},
])
def test_una_etapa_que_no_viene_de_la_lectura_se_comprueba_con_la_marca(tmp_path, etapa):
    """Un guion que pasa una etapa propia a ``apply_stage_boundary_conditions``
    recibe el error con la marca, no una traza (revisión del diff del paso 5a,
    V3): forma y resolución son una sola función."""
    parser = YamlParser(str(_yaml(tmp_path, BARRA)))
    parser.parse()
    with pytest.raises(ModelInputError):
        parser.apply_stage_boundary_conditions(etapa, "externa")


@pytest.mark.parametrize("cargas", [
    {"point_loads_by_node": [{"ux": 1.0}]},
    {"point_loads_by_node": [{"node_id": 2, "ux": "x"}]},
])
def test_las_cargas_de_una_etapa_que_no_viene_de_la_lectura_se_comprueban(tmp_path, cargas):
    parser = YamlParser(str(_yaml(tmp_path, BARRA)))
    parser.parse()
    with pytest.raises(ModelInputError):
        parser.for_stage({"loads": cargas, "solver": {}})


# ---------------------------------------------------------------------------
# Cargas puntuales: resueltas al leer, sumadas en el orden de siempre
# ---------------------------------------------------------------------------

def _fuerzas(tmp_path, extra: str, name: str):
    parser = YamlParser(str(_yaml(tmp_path, PLACA + """boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
""" + extra, name)))
    dom = parser.parse()
    dom.generate_equation_numbers()
    return parser, parser.get_external_forces(), dom.nodes[15].dofs["ux"]


def test_las_cargas_puntuales_se_suman_en_el_orden_de_los_bloques_y_antes_que_las_tracciones(
        tmp_path):
    """El orden de la suma es el de antes del paso 5a: ``point_loads``,
    ``point_loads_by_node``, por coordenada y por grupo, y después las
    tracciones sobre el mismo vector. Los valores, sobre ``ux`` del nodo 15,
    se eligieron para que en coma flotante sólo ese orden dé el resultado: la
    prueba lo comprueba enumerando los 24 órdenes de los bloques y el de la
    tracción primero (revisión del diff del paso 5a, V6). Dos entradas en el
    primer bloque: las dos primeras sumas desde cero conmutan siempre."""
    bloques = {"point_loads": [0.7, -1.0e16], "point_loads_by_node": [1.0],
               "point_loads_by_coord": [5.0e15], "point_loads_by_group": [3.0]}
    traccion = "tractions:\n  - {element: 8, edge: 1, t: [40.0, 0.0]}\n"
    _, F_t, dof = _fuerzas(tmp_path, traccion, "t.yaml")
    T = F_t[dof]

    def suma(valores):
        acc = 0.0
        for v in valores:
            acc += v
        return acc

    orden = list(bloques)
    esperado = suma([v for b in orden for v in bloques[b]] + [T])
    for otro in itertools.permutations(orden):
        if list(otro) != orden:
            assert suma([v for b in otro for v in bloques[b]] + [T]) != esperado, otro
    assert suma([T] + [v for b in orden for v in bloques[b]]) != esperado

    texto = textwrap.dedent("""\
        point_loads:
          - {node_id: 15, ux: 0.7}
          - {node_id: 15, ux: -1.0e16}
        point_loads_by_node:
          - {node_id: 15, ux: 1.0}
        point_loads_by_coord:
          x_max: {ux: 5.0e15}
        point_loads_by_group:
          punta: {ux: 3.0}
        """) + traccion
    parser, F, dof = _fuerzas(tmp_path, texto, "m.yaml")
    assert F[dof] == esperado
    # Las ternas guardan nodos, no índices (la numeración es posterior).
    assert all(hasattr(node, "dofs") for node, _, _ in parser.point_load_targets)


# ---------------------------------------------------------------------------
# Cargas distribuidas
# ---------------------------------------------------------------------------

def test_un_borde_cargado_colapsado_es_un_error_al_leer(tmp_path):
    """Un nodo movido sobre otro colapsa un borde con flujo: el Jacobiano de
    los puntos de integración del elemento puede seguir positivo, pero el
    borde no tiene longitud. Antes, ``ValueError`` con traza al calcular."""
    text = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [1.0, 1.0]}
  - {id: 4, coords: [1.0, 1.0]}
thermal_materials:
  - {id: 1, type: ThermalConduction, k: 45.0}
elements:
  - {id: 1, type: Quad4Thermal, nodes: [1, 2, 3, 4], material: 1, thickness: 0.3}
boundary_conditions_by_node:
  - {node_id: 1, T: 100.0}
thermal_loads:
  boundary_flux:
    - {element: 1, edge: 2, q: 50.0}
"""
    errors = _errors(tmp_path, text)
    assert any("thermal_loads.boundary_flux[0]: el borde 2 del elemento 1: borde degenerado"
               in e for e in errors), errors


@pytest.mark.parametrize("valor", ["[0.0, '-1.0*(1 + x)', 0.0]", "[0.0, -1.0, 0.0]"])
def test_una_fuerza_de_cuerpo_de_3_componentes_sobre_elementos_2d_es_un_error_al_leer(
        tmp_path, valor):
    """Un campo b(x) o un vector constante de 3 componentes (aun con z nula)
    sobre elementos 2D: se dice al leer, sin evaluarlo y sin recortarlo
    (ADR 0049, D11)."""
    errors = _errors(tmp_path, BARRA + f"body_force: {valor}\n")
    assert any("body_force: tiene 3 componentes" in e and "debe tener 2 (x, y)" in e
               for e in errors), errors


@pytest.mark.parametrize("entrada,texto", [
    ("line_loads: [{elements: {ids: []}, q: [0.0, -1.0]}]", "la lista de ids de elemento está vacía"),
    ("line_loads: [{elements: {id: [1, 2]}, q: [0.0, -1.0]}]", "el id de elemento debe ser"),
    ("line_loads: [{elements: {ids: [1]}, q: [0.0, true]}]", "no es un número ni una expresión"),
    ("thermal_loads: 5", "thermal_loads: debe ser un diccionario"),
])
def test_los_selectores_de_elementos_y_los_valores_de_carga_tienen_forma(
        tmp_path, entrada, texto):
    errors = _errors(tmp_path, BARRA + entrada + "\n")
    assert any(texto in e for e in errors), errors


# ---------------------------------------------------------------------------
# Archivos
# ---------------------------------------------------------------------------

def test_un_yaml_mal_escrito_da_la_linea_y_la_columna(tmp_path):
    path = tmp_path / "malo.yaml"
    path.write_text("nodes:\n  - {id: 1, coords: [0.0, 0.0]\nmaterials: []\n", encoding="utf-8")
    with pytest.raises(YamlValidationError) as info:
        YamlParser(str(path)).parse()
    (problem,) = info.value.errors
    assert problem.startswith("malo.yaml, línea 3, columna 1: no es un YAML válido")


def test_un_archivo_que_no_esta_en_utf8_da_su_linea(tmp_path):
    path = tmp_path / "latin1.yaml"
    path.write_bytes(b"nodes: []\n# comentario con \xf1\n")
    with pytest.raises(YamlValidationError) as info:
        YamlParser(str(path)).parse()
    (problem,) = info.value.errors
    assert problem.startswith("latin1.yaml, línea 2: el archivo no está en UTF-8 (byte 0xf1")


def test_un_archivo_inexistente_es_un_dato_invalido_y_sigue_siendo_file_not_found(tmp_path):
    """Con la marca (código 2) y, para los guiones, ``FileNotFoundError`` con
    ``errno`` y ``filename`` (revisión del plan del paso 5, T16)."""
    path = tmp_path / "no_existe.yaml"
    with pytest.raises(ModelFileNotFoundError) as info:
        solidum.run_yaml(path)
    exc = info.value
    assert isinstance(exc, ModelInputError) and isinstance(exc, FileNotFoundError)
    assert exc.errno == errno.ENOENT and exc.filename == str(path)
    assert exc.problems == [f"no existe el archivo del modelo '{path}'."]
    assert "Errno" not in str(exc)
    from solidum.__main__ import main
    assert main([str(path)]) == 2
    # solidum-post lee con el mismo lector: también código 2 (antes, 1).
    from solidum.post.__main__ import main as post_main
    assert post_main([str(path)]) == 2
