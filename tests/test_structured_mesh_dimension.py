"""Dimensión de los nodos de una malla estructurada (ADR 0049, D11; revisión
del diff del paso 6b-iii-b, AD1).

El generador da a cada nodo las coordenadas de la dimensión del elemento
(``SPATIAL_DIM``), no la de la celda: un bloque de líneas puede ser de barras
o marcos 3D. Un ``mapping`` da exactamente esas componentes: antes, uno de
tres expresiones en un bloque 2D perdía la z en silencio.
"""
from __future__ import annotations

import pytest

import solidum
from solidum.core.errors import InvalidParameterError
from solidum.mesh.structured import structured_mesh
from solidum.materials.elastic import Elastic1D
from solidum.materials.elastic_2d import Elastic2D
from solidum.utils.yaml_parser import YamlValidationError


def test_un_bloque_de_lineas_de_barras_3d_da_nodos_3d_y_corre(tmp_path):
    """Lo documentado («tantos ejes como dimensiones tenga el elemento»): una
    barra 3D en un bloque de líneas, sin mapping, sobre el eje x. Con la
    dimensión de la celda los nodos quedaban en 2D y la barra los rechazaba."""
    ruta = tmp_path / "m.yaml"
    ruta.write_text("""
materials:
  - {id: 1, type: Elastic1D, E: 1000.0}
mesh:
  structured:
    blocks:
      - {name: barra, element: Truss3D, material: 1, A: 1.0, x: {length: 2, n: 2}}
boundary_conditions_by_coord:
  izq: {coord: x, val: 0.0, ux: 0.0, uy: 0.0, uz: 0.0}
  resto: {coord: y, val: 0.0, uy: 0.0, uz: 0.0}
point_loads_by_coord:
  der: {coord: x, val: 2.0, ux: 1.0}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
""", encoding="utf-8")
    modelo = solidum.load_yaml(str(ruta))
    assert sorted(list(n.coordinates) for n in modelo.domain.nodes.values()) == [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    resultado = modelo.solve(write_output=False)
    # u = F·L/(E·A) en la punta.
    assert resultado.U.max() == pytest.approx(2.0 / 1000.0)


def test_un_mapping_con_otra_cantidad_de_componentes_que_el_elemento_es_un_error():
    """Desde Python: el mapping de un Quad4 da 3 componentes (antes se
    recortaba a 2), y el de un Truss3D, 2 (antes se aceptaba tal cual y la
    barra lo rechazaba con un texto de coordenadas que el usuario no escribió)."""
    with pytest.raises(InvalidParameterError, match=r"tiene 3 componentes y el elemento "
                                                    r"'Quad4' es 2D: debe tener 2"):
        structured_mesh("Quad4", (2, 1), mapping=lambda X: [X[0], X[1], 5 * X[0]],
                        material=Elastic2D(E=1000.0, nu=0.25), thickness=0.1)
    with pytest.raises(InvalidParameterError, match=r"tiene 2 componentes y el elemento "
                                                    r"'Truss3D' es 3D: debe tener 3"):
        structured_mesh("Truss3D", (2,), mapping=lambda X: [X[0], 0.0],
                        material=Elastic1D(E=1000.0), A=1.0)


def test_un_mapping_del_yaml_con_otra_cantidad_de_expresiones_es_un_error_al_leer(tmp_path):
    ruta = tmp_path / "m.yaml"
    ruta.write_text("""
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
mesh_element: Quad4
mesh_thickness: 0.1
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 2, n: 2}, y: {length: 1, n: 1}, mapping: ["x", "y", "5*x"]}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
""", encoding="utf-8")
    with pytest.raises(YamlValidationError) as info:
        solidum.load_yaml(str(ruta))
    assert any("mesh.structured.blocks[0].mapping: tiene 3 componentes y el elemento 'Quad4' "
               "es 2D: debe tener 2 (x, y)." in e for e in info.value.errors), info.value.errors
