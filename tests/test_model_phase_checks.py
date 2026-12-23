"""Fase (vi) de la lectura del YAML: lo que se decide con el modelo y el plan
de etapas sale al leer, sin calcular nada (ADR 0049, puntos 6 y 7; paso 4b).

Cada caso es un archivo con un dato que hoy se detectaba sólo al calcular
(a veces después de calcular las etapas anteriores). Se comprueba:

- **al leer**: ``load_yaml`` lanza ``YamlValidationError`` con el problema y
  su lugar (``solver`` o ``stages[i] ('nombre')``), y no calcula ninguna
  etapa;
- **lectura = red**: con la fase (vi) desactivada, el cálculo detiene el
  análisis con el mismo texto (la red sigue ahí para los guiones de
  Python). Así la lectura y la red no pueden separarse con el tiempo: usan
  la misma función.
"""
from __future__ import annotations

import pytest

import solidum
from solidum.core.errors import AnalysisStoppedError, ModelInputError
from solidum.user import available_user_modules, load_user_module
from solidum.utils.yaml_parser import YamlParser, YamlValidationError

BARRA = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 200.0e9DENS}
elements:
  - {id: 1, type: TIPO, material: 1, A: 0.01, nodes: [1, 2]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
"""

PLACA = """\
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25DENS}
mesh_element: Quad4
mesh:
  structured: {x: {length: 4, n: 2}, y: {length: 1, n: 1}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0}
"""


def _barra(tipo="Truss2D", densidad=True):
    return BARRA.replace("TIPO", tipo).replace("DENS", ", density: 7850.0" if densidad else "")


def _placa(densidad=True):
    return PLACA.replace("DENS", ", density: 1.0" if densidad else "")


CASOS = {
    "t_end de una etapa no posterior al final de la anterior": (
        _barra() + """\
stages:
  - name: a
    loads: {point_loads: [{node_id: 2, ux: 1.0e3}]}
    solver: {type: NewmarkSolver, t_end: 0.02, dt: 0.01}
  - name: b
    solver: {type: NewmarkSolver, t_end: 0.02, dt: 0.01}
""", "stages[1] ('b'): NewmarkSolver: t_end = 0.02 no es posterior al instante en que empieza"),
    "u0 en una etapa que continúa otra": (
        _barra() + """\
stages:
  - name: a
    loads: {point_loads: [{node_id: 2, ux: 1.0e3}]}
    solver: {type: NewmarkSolver, t_end: 0.02, dt: 0.01}
  - name: b
    solver: {type: NewmarkSolver, t_end: 0.04, dt: 0.01, u0: [0.0, 0.0, 0.0, 0.0]}
""", "stages[1] ('b'): NewmarkSolver: u0/u0_dot y el análisis anterior (previous) se excluyen"),
    "u0 de otro tamaño que los grados de libertad": (
        _barra() + """point_loads: [{node_id: 2, ux: 1.0e3}]
solver: {type: NewmarkSolver, t_end: 0.02, dt: 0.01, u0: [0.0, 0.0, 0.0]}
""", "solver: NewmarkSolver: u0 tiene 3 componentes y el modelo tiene 4 grados de libertad"),
    "modal sin densidad": (
        _barra(densidad=False) + "solver: {type: ModalSolver, n_modes: 1}\n",
        "solver: assemble_mass_matrix: el cálculo no puede completarse.\n"
        "- Materiales sin `density` declarada"),
    "peso propio sin densidad": (
        _placa(densidad=False) + "gravity: [0.0, -9.81]\nsolver: {type: LinearSolver}\n",
        "solver: assemble_self_weight: los siguientes materiales no declaran density"),
    "Rayleigh con β y elementos de desplazamientos grandes": (
        _barra(tipo="Truss2DCorot") + """\
point_loads: [{node_id: 2, ux: 1.0e3}]
solver: {type: NewtonNewmarkSolver, t_end: 0.02, dt: 0.01, rayleigh: {alpha: 0.0, beta: 0.001}}
""", "solver: NewtonNewmarkSolver: amortiguamiento de Rayleigh con β = 0.001"),
    "control sobre un grado de libertad que prescribe una etapa anterior": (
        _barra() + """\
stages:
  - name: a
    boundary_conditions: [{node_id: 2, ux: 0.001}]
    solver: {type: NonlinearSolver, num_steps: 1}
  - name: b
    loads: {point_loads: [{node_id: 2, ux: 1.0e3}]}
    solver: {type: IndirectDisplacementSolver, control: [{node: 2, dof: ux, coef: 1.0}],
             initial_dlambda: 0.5, max_lambda: 1.0, max_steps: 5}
""", "stages[1] ('b'): IndirectDisplacementSolver: el grado de libertad 'ux' del nodo 2 está "
     "prescrito"),
    "dirección del espectro que ningún nodo tiene": (
        _placa() + """\
solver: {type: ResponseSpectrumSolver, n_modes: 2, direction: {dof_name: uz},
         spectrum: {type: tabulated, kind: Sa, periods: [0.1, 1.0, 10.0],
                    values: [1.0, 1.0, 1.0]}}
""", "solver: ResponseSpectrumSolver: direction: ningún nodo tiene el grado de libertad 'uz'"),
    "ξ del espectral de 1 o más (D9)": (
        _placa() + """solver: {type: ResponseSpectrumSolver, n_modes: 2, direction: {dof_name: uy},
         combination: CQC, damping: 1.5,
         spectrum: {type: tabulated, kind: Sa, periods: [0.1, 1.0, 10.0],
                    values: [1.0, 1.0, 1.0]}}
""", "solver: ResponseSpectrumSolver: damping = 1.5 debe ser menor que 1"),
    "etapa estática con un solver que no admite etapas": (
        "user_modules: [dissipation_control]\n" + _barra() + """\
stages:
  - name: a
    loads: {point_loads: [{node_id: 2, ux: 1.0e3}]}
    solver: {type: NonlinearSolver, num_steps: 1}
  - name: b
    loads: {point_loads: [{node_id: 2, ux: 1.0e3}]}
    solver: {type: DissipationArcLengthSolver, initial_tau: 1.0e-3, max_steps: 5}
""", "stages[1] ('b'): DissipationArcLengthSolver no admite etapas de carga"),
}


def _escribir(tmp_path, texto) -> str:
    ruta = tmp_path / "m.yaml"
    ruta.write_text(texto, encoding="utf-8")
    return str(ruta)


def _problemas(exc) -> list[str]:
    return list(getattr(exc, "problems", [str(exc)]))


@pytest.mark.parametrize("caso", sorted(CASOS))
def test_se_detecta_al_leer_sin_calcular(tmp_path, caso, monkeypatch):
    texto, esperado = CASOS[caso]
    calculos = []
    from solidum import entry
    monkeypatch.setattr(entry, "_dispatch_yaml_model",
                        lambda *a, **k: calculos.append(1))
    with pytest.raises(YamlValidationError) as info:
        solidum.run_yaml(_escribir(tmp_path, texto))
    problemas = _problemas(info.value)
    assert any(p.startswith(esperado) for p in problemas), problemas
    assert not calculos


@pytest.mark.parametrize("caso", sorted(CASOS))
def test_la_red_al_calcular_da_el_mismo_texto(tmp_path, caso, monkeypatch):
    """Lectura = red: sin la fase (vi), el cálculo da el mismo texto (con la
    etapa delante, K14). Si este caso deja de fallar al calcular, la lectura
    rechaza algo que el cálculo admite."""
    texto, esperado = CASOS[caso]
    ruta = _escribir(tmp_path, texto)
    with pytest.raises(YamlValidationError) as info:
        solidum.load_yaml(ruta)
    lectura = _problemas(info.value)
    monkeypatch.setattr(YamlParser, "check_model", lambda self, assembler: None)
    with pytest.raises((ModelInputError, AnalysisStoppedError)) as red:
        solidum.run_yaml(ruta)
    for p in _problemas(red.value):
        assert any(r.endswith(p) for r in lectura), (p, lectura)


def test_la_temperatura_inicial_que_falta_o_de_otro_tamano():
    from solidum.math.solvers.theta_method import initial_temperature_problem
    assert initial_temperature_problem(0.0, 4) is None
    assert initial_temperature_problem([0.0] * 4, 4) is None
    assert "falta la temperatura inicial" in initial_temperature_problem(None, 4)
    assert "vector de tamaño 3" in initial_temperature_problem([0.0] * 3, 4)


def test_solidos_de_desplazamientos_grandes_con_interfaces_al_leer(tmp_path):
    """Fase (iv): la combinación se rechaza al leer, con el texto de la red
    del ensamblador (decisión del usuario del 2026-11-30); antes salía con la
    traza de un ``ValueError`` al ensamblar."""
    texto = """\
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
interface_materials:
  - {id: 1, type: CohesiveDamageIsotropic, sigma_t0: 1.0, G_f: 0.1, K_e: 1.0e5, softening: linear}
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 4, n: 4}, y: {length: 2, n: 2}}
    groups:
      grieta: "near(x, 2) and y < 1.0 + 1e-9"
interfaces:
  - {name: g, split: grieta, material: 1}
boundary_conditions_by_group:
  placa.xmin: {ux: 0.0, uy: 0.0}
solver: {type: NonlinearSolver}
"""
    with pytest.raises(YamlValidationError, match="combina sólidos de desplazamientos grandes"):
        solidum.load_yaml(_escribir(tmp_path, texto))


def test_el_modulo_de_usuario_de_un_caso_existe():
    """El caso del solver sin etapas usa ``dissipation_control``: si el
    módulo desapareciera, el caso fallaría por otra razón."""
    assert "dissipation_control" in available_user_modules()
    load_user_module("dissipation_control")


# --- Paridad de D3: el contacto en cada solver (revisión del diff, M1) ------

CONTACTO = """\
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.0, density: 1.0}
interface_materials:
  - {id: 1, type: ContactPenalty, K_n: 1.0e5}
mesh_element: Quad4
mesh:
  structured:
    blocks:
      - {name: abajo, material: 1, x: {length: 2, n: 2}, y: {length: 1, n: 1}}
      - {name: arriba, material: 1, origin: [0, 1.1], x: {length: 2, n: 2}, y: {length: 1, n: 1}}
interfaces:
  - {name: junta, pair: [abajo.ymax, arriba.ymin], material: 1}
boundary_conditions_by_group:
  abajo.ymin: {ux: 0.0, uy: 0.0}
  arriba.ymax: {ux: 0.0, uy: -0.2}
"""


def _tip_contacto(tmp_path) -> int:
    ruta = tmp_path / "tip.yaml"
    ruta.write_text(CONTACTO + "solver: {type: NonlinearSolver}\n", encoding="utf-8")
    dom = solidum.load_yaml(str(ruta)).domain
    return max(dom.nodes.values(), key=lambda n: (n.coordinates[1], n.coordinates[0])).id


def _solvers():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _solvers_minimos import PARAMS, PARAMS_MODULOS
    tabla = dict(PARAMS)
    for modulo, bloques in PARAMS_MODULOS.items():
        tabla.update({n: (modulo, b) for n, b in bloques.items()})
    return tabla


@pytest.mark.parametrize("contexto", ["raiz", "tras_no_lineal", "tras_lineal"])
@pytest.mark.parametrize("nombre", sorted(_solvers()))
def test_el_contacto_se_decide_igual_al_leer_y_al_calcular(tmp_path, nombre, contexto,
                                                          monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _paridad_d3 import archivo, comprobar
    entrada = _solvers()[nombre]
    modulo, bloque = entrada if isinstance(entrada, tuple) else (None, entrada)
    tip = _tip_contacto(tmp_path)
    modelo = (f"user_modules: [{modulo}]\n" if modulo else "") + CONTACTO
    texto = archivo(modelo, bloque.replace("TIP", str(tip)), contexto,
                    f"{{point_loads: [{{node_id: {tip}, uy: -1.0}}]}}")
    comprobar(tmp_path, texto, monkeypatch, "el contacto requiere un análisis no lineal")
