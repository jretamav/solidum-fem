"""Dimensión de los nodos de una malla de Gmsh (ADR 0049, D11; revisión del
plan del paso 6b-iii, B1).

Cada nodo lleva las coordenadas de la dimensión de los elementos que se
construyen (``SPATIAL_DIM``), no la de las celdas: antes, una malla de
líneas o de superficies perdía su z, así que un marco 3D mallado con líneas
quedaba plano y una placa 2D inclinada tenía el área proyectada, con código
0. Mallas escritas a mano en el formato 2.2 de Gmsh: no hace falta Gmsh.
"""
from __future__ import annotations

import pytest

import solidum
from solidum.utils.yaml_parser import YamlValidationError

#: Dos líneas en el grupo físico «Marco» que suben en z.
LINEAS_3D = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
1
1 1 "Marco"
$EndPhysicalNames
$Nodes
3
1 0 0 0
2 1 0 1
3 2 0 0
$EndNodes
$Elements
2
1 1 2 1 1 1 2
2 1 2 1 1 2 3
$EndElements
"""

#: Un triángulo (grupo «Placa») y una línea en su borde (grupo «Borde»).
TRIANGULO_Y_LINEA = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
2
1 1 "Borde"
2 2 "Placa"
$EndPhysicalNames
$Nodes
3
1 0 0 0
2 1 0 0
3 0 1 0
$EndNodes
$Elements
2
1 1 2 1 1 1 2
2 2 2 2 2 1 2 3
$EndElements
"""

MARCO_3D = """
mesh: m.msh
mesh_element: Frame3D
mesh_material: 1
mesh_physical_groups:
  Marco: {A: 0.01, Iy: 1.0e-5, Iz: 1.0e-5, J: 2.0e-5, nu: 0.3, ref_vector: [0.0, 1.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 2.0e11}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, uz: 0.0, rx: 0.0, ry: 0.0, rz: 0.0}
point_loads_by_node:
  - {node_id: 3, uz: -1000.0}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
"""


def _modelo(tmp_path, malla: str, yaml_texto: str):
    (tmp_path / "m.msh").write_text(malla, encoding="utf-8")
    ruta = tmp_path / "m.yaml"
    ruta.write_text(yaml_texto, encoding="utf-8")
    return solidum.load_yaml(str(ruta))


def test_una_malla_de_lineas_en_3d_conserva_la_z_para_un_marco_3d(tmp_path):
    """Las líneas de Gmsh son marcos 3D: el nodo 2 sigue en z = 1 (antes, la
    malla de líneas se leía en 2D y el marco quedaba plano)."""
    modelo = _modelo(tmp_path, LINEAS_3D, MARCO_3D)
    coords = {n.id: list(n.coordinates) for n in modelo.domain.nodes.values()}
    assert coords == {1: [0.0, 0.0, 0.0], 2: [1.0, 0.0, 1.0], 3: [2.0, 0.0, 0.0]}


def test_una_malla_con_elementos_2d_y_3d_es_un_dato_invalido(tmp_path):
    """Un triángulo (Tri3, 2D) y una línea con receta de marco 3D: los nodos
    de un modelo tienen una sola dimensión."""
    texto = """
mesh: m.msh
mesh_element: Tri3
mesh_material: 1
mesh_thickness: 0.1
mesh_physical_groups:
  Borde: {element: Frame3D, material: 2, A: 0.01, Iy: 1.0e-5, Iz: 1.0e-5, J: 2.0e-5, nu: 0.3}
materials:
  - {id: 1, type: Elastic2D, E: 2.0e11, nu: 0.3}
  - {id: 2, type: Elastic1D, E: 2.0e11}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
"""
    with pytest.raises(YamlValidationError) as info:
        _modelo(tmp_path, TRIANGULO_Y_LINEA, texto)
    assert any("mesh: la malla 'm.msh' tendría elementos 2D (Tri3) y 3D (Frame3D)" in e
               for e in info.value.errors), info.value.errors
