"""Paridad de D3 para los elementos con estado propio (ADR 0049, paso 4b;
revisión del diff, M1): cada solver registrado, en la raíz, tras una etapa
no lineal y tras una lineal, sobre un modelo con ``CST_Embedded2D``. Si la
lectura acepta el archivo, el cálculo no lo rechaza por el estado propio;
si la lectura lo rechaza, el cálculo da el mismo texto.

Alcance medido (2026-12-23): ``CST_Embedded2D``, el único elemento con
estado propio, no tiene matriz de masa, así que un análisis dinámico sobre
él se rechaza antes por la masa; la paridad que esta prueba vigila es la de
los análisis estáticos (quitar la comprobación del estado propio al leer
pone 4 casos en rojo)."""
from __future__ import annotations

import os
import sys

import pytest

_TESTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _TESTS)

from _paridad_d3 import CONTEXTOS, archivo, comprobar  # noqa: E402
from _solvers_minimos import PARAMS, PARAMS_MODULOS  # noqa: E402

MODELO = """\
user_modules: [discontinuities]
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [0.0, 1.0]}
materials:
  - {id: 1, type: Elastic2D, E: 30.0e9, nu: 0.2, hypothesis: plane_strain, density: 2400.0}
interface_materials:
  - {id: 1, type: CohesiveDamageIsotropic, sigma_t0: 2.5e6, G_f: 100.0,
     K_e: 1.0e13, softening: linear}
elements:
  - {id: 1, type: CST_Embedded2D, nodes: [1, 2, 3], material: 1, cohesive_material: 1}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
  - {node_id: 3, ux: 0.0}
"""


def _tabla() -> dict:
    tabla = {n: (None, b) for n, b in PARAMS.items()}
    for modulo, bloques in PARAMS_MODULOS.items():
        tabla.update({n: (modulo, b) for n, b in bloques.items()})
    return tabla


@pytest.mark.parametrize("contexto", CONTEXTOS)
@pytest.mark.parametrize("nombre", sorted(_tabla()))
def test_disc_el_estado_propio_se_decide_igual_al_leer_y_al_calcular(tmp_path, nombre, contexto,
                                                                     monkeypatch):
    modulo, bloque = _tabla()[nombre]
    modelo = MODELO
    if modulo is not None and modulo != "discontinuities":
        modelo = modelo.replace("user_modules: [discontinuities]",
                                f"user_modules: [discontinuities, {modulo}]")
    texto = archivo(modelo, bloque.replace("TIP", "2"), contexto,
                    "{point_loads_by_node: [{node_id: 2, ux: 1000.0}]}")
    comprobar(tmp_path, texto, monkeypatch, "elementos con estado propio")
