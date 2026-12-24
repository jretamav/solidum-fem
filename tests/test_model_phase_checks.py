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


TERMICO = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
  - {id: 4, coords: [0.0, 0.5]}
  - {id: 5, coords: [1.0, 0.5]}
  - {id: 6, coords: [2.0, 0.5]}
thermal_materials:
  - {id: 1, type: ThermalConduction, k: 45.0, c: 460.0, density: 7850.0}
elements:
  - {id: 1, type: Quad4Thermal, nodes: [1, 2, 5, 4], material: 1, thickness: 0.3}
  - {id: 2, type: Quad4Thermal, nodes: [2, 3, 6, 5], material: 1, thickness: 0.3}
boundary_conditions:
  - {node_id: 1, T: 100.0}
  - {node_id: 4, T: 100.0}
"""

# Dos etapas; la carga de la segunda (``CARGA``) se evalúa al leer, sin
# calcular la primera (ADR 0049, punto 10; paso 5b).
ETAPAS_CARGA = """\
stages:
  - name: a
    solver: {type: NonlinearSolver, num_steps: 1}
  - name: b
    loads: {CARGA}
    solver: {type: NonlinearSolver, num_steps: 1}
"""

ETAPAS_TERMICAS = """\
stages:
  - name: a
    solver: {type: ThetaMethodSolver, dt: 2000.0, n_steps: 1, T_initial: 100.0}
  - name: b
    loads: {CARGA}
    solver: {type: ThetaMethodSolver, dt: 2000.0, n_steps: 1}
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
    # --- ADR 0049, paso 5b: lo que comprueba cada solver (model_problems) ---
    # Medido por la revisión del diff del paso 4b (M5): código 2 tras calcular
    # la etapa no lineal.
    "más modos que grados de libertad libres tras una etapa no lineal": (
        _barra() + """\
stages:
  - name: a
    loads: {point_loads: [{node_id: 2, ux: 1.0e3}]}
    solver: {type: NonlinearSolver, num_steps: 1}
  - name: b
    solver: {type: ModalSolver, n_modes: 3}
""", "stages[1] ('b'): ModalSolver: n_modes=3 fuera de rango. Debe cumplir 1 ≤ n_modes ≤ 1"),
    "más modos que grados de libertad libres en el espectral": (
        _barra() + """\
solver: {type: ResponseSpectrumSolver, n_modes: 2, direction: {dof_name: ux},
         spectrum: {type: tabulated, kind: Sa, periods: [0.1, 1.0, 10.0],
                    values: [1.0, 1.0, 1.0]}}
""", "solver: ResponseSpectrumSolver: n_modes=2 fuera de rango. Debe cumplir 1 ≤ n_modes ≤ 1"),
    "T_initial en una etapa térmica que continúa otra": (
        TERMICO + """\
stages:
  - name: a
    solver: {type: ThetaMethodSolver, dt: 2000.0, n_steps: 1, T_initial: 100.0}
  - name: b
    solver: {type: ThetaMethodSolver, dt: 2000.0, n_steps: 1, T_initial: 100.0}
""", "stages[1] ('b'): ThetaMethodSolver: T_initial y el análisis anterior (previous) se "
     "excluyen"),
    # --- ADR 0049, paso 5b: expresiones de carga de una etapa siguiente ---
    "fuerza de cuerpo de una etapa siguiente que no se puede evaluar": (
        _placa() + ETAPAS_CARGA.replace("CARGA", 'body_force: [0.0, "sqrt(x - 5)"]'),
        "stages[1] ('b').loads.body_force: la expresión 'sqrt(x - 5)' no se puede evaluar"),
    "tracción de una etapa siguiente que no se puede evaluar": (
        _placa() + ETAPAS_CARGA.replace(
            "CARGA", 'tractions_by_group: {xmax: {t: ["sqrt(y - 5)", 0.0]}}'),
        "stages[1] ('b').loads.tractions_by_group"),
    "presión seguidora de una etapa siguiente que no se puede evaluar": (
        _placa().replace("mesh_element: Quad4", "mesh_element: Quad4\nmesh_kinematics: "
                         "total_lagrangian") + ETAPAS_CARGA.replace(
            "CARGA", 'tractions_by_group: {xmax: {pressure: "sqrt(x - 5)"}}'),
        "stages[1] ('b').loads.tractions_by_group"),
    "carga de línea de una etapa siguiente que no se puede evaluar": (
        _barra(tipo="Frame2DEuler").replace("A: 0.01,", "A: 0.01, I: 1.0e-5,")
        + "  - {node_id: 1, rz: 0.0}\n"
        + ETAPAS_CARGA.replace("CARGA", 'line_loads: [{elements: {ids: [1]}, '
                               'q: [0.0, "sqrt(x - 5)"]}]'),
        "stages[1] ('b').loads.line_loads"),
    "fuente térmica de una etapa siguiente que no se puede evaluar": (
        TERMICO + ETAPAS_TERMICAS.replace("CARGA", 'thermal_loads: {body_source: '
                                          '[{Q: "sqrt(x - 5)"}]}'),
        "stages[1] ('b').loads.thermal_loads"),
    "flujo térmico de una etapa siguiente que no se puede evaluar": (
        TERMICO + ETAPAS_TERMICAS.replace("CARGA", 'thermal_loads: {boundary_flux: '
                                          '[{element: 2, edge: 1, q: "sqrt(y - 5)"}]}'),
        "stages[1] ('b').loads.thermal_loads"),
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


# --- ADR 0049, paso 5b: contexto del análisis y continuación por la clase ---

CONTEXTO = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
  - {id: 4, coords: [1.0, 1.0]}
materials:
  - {id: 1, type: Elastic1D, E: 200.0e9, density: 7850.0}
elements:
  - {id: 1, type: Truss2D, nodes: [1, 2], material: 1, A: 0.01}
  - {id: 2, type: Truss2D, nodes: [2, 3], material: 1, A: 0.01}
  - {id: 3, type: Truss2D, nodes: [1, 4], material: 1, A: 0.01}
  - {id: 4, type: Truss2D, nodes: [3, 4], material: 1, A: 0.01}
  - {id: 5, type: Truss2D, nodes: [2, 4], material: 1, A: 0.01}
linear_constraints:
  - {slave: {node: 4, dof: ux}, masters: [{node: 2, dof: ux}], coefficients: [1.0]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
stages:
  - name: a
    boundary_conditions: [{node_id: 3, uy: 0.0}]
    loads: {point_loads: [{node_id: 2, uy: -1.0e3}]}
    solver: {type: NonlinearSolver, num_steps: 1}
  - name: b
    solver: {type: NewmarkSolver, t_end: 0.003, dt: 0.002}
  - name: c
    solver: {type: NewmarkSolver, t_end: 0.007, dt: 0.002}
  - name: d
    solver: {type: ModalSolver, n_modes: 2}
"""


def test_el_contexto_de_la_lectura_es_el_del_calculo(tmp_path, monkeypatch):
    """Lectura = red del contexto (revisión del plan del paso 5, T6): el que
    arma la fase (vi) para cada etapa (apoyos acumulados sin aplicarlos,
    esclavos, si continúa, el instante en que empieza) es el que arma
    ``solidum.run*`` desde el estado real; y los grados de libertad libres
    son el tamaño del sistema reducido (M5)."""
    from solidum.core.solver import Solver
    vistos = []
    original = Solver.model_problems
    monkeypatch.setattr(Solver, "model_problems",
                        lambda self, ctx: vistos.append((type(self).__name__, ctx))
                        or original(self, ctx))
    m = solidum.load_yaml(_escribir(tmp_path, CONTEXTO))
    lectura = list(vistos)
    vistos.clear()
    m.solve(write_output=False)
    red = list(vistos)
    assert [n for n, _ in lectura] == [n for n, _ in red] == [
        "NonlinearSolver", "NewmarkSolver", "NewmarkSolver", "ModalSolver"]
    campos = ("ndof", "prescribed", "slaves", "continues", "t_start", "free_dof_count")
    for (nombre, leido), (_n, calculado) in zip(lectura, red):
        for campo in campos:
            assert getattr(leido, campo) == getattr(calculado, campo), (nombre, campo)
    # La segunda Newmark empieza donde termina la primera (0.004, la duración
    # 0.003 no es múltiplo de dt): la misma función que su t_history (K2).
    assert lectura[2][1].t_start == pytest.approx(0.004)
    asm = m.assembler
    assert lectura[3][1].free_dof_count == len(asm.constraint_set.free_dofs(asm.ndof))


def test_un_analisis_sin_continue_from_solo_puede_ser_la_primera_etapa():
    """M10 (a): la continuación se decide con la clase. Un análisis en el
    tiempo sin ``continue_from`` (un solver N+1 que no usa el mixin) no
    continúa otra etapa: hoy sería un ``AttributeError`` al calcular."""
    from solidum.core.solver import Solver
    from solidum.math.solvers._shared import stage_continuation_problem

    class SinContinuar(Solver):
        PIPELINE_KIND = "transient"

    class ConContinuar(SinContinuar):
        def continue_from(self, previous):
            pass

    assert stage_continuation_problem(SinContinuar, None) is None
    texto = stage_continuation_problem(SinContinuar, "static")
    assert texto is not None and "continue_from" in texto
    assert stage_continuation_problem(ConContinuar, "static") is None
    assert stage_continuation_problem(ConContinuar, "modal") is not None    # regla del tipo


def test_el_mismo_solver_continua_dos_tramos_desde_un_guion(tmp_path):
    """Revisión del diff del paso 5b-ii, Y2: la red de ``solidum.run*`` y
    ``continue_from`` deciden «condición inicial declarada» con la misma
    regla; tras una continuación, ``u0`` (o ``T_initial``) es el estado
    heredado, no un dato, y el mismo solver puede continuar otro tramo (el
    paso a paso de un guion). Una condición declarada al construir sigue
    rechazándose."""
    from solidum.math.solvers.newmark import NewmarkSolver
    from solidum.math.solvers.theta_method import ThetaMethodSolver
    from solidum.core.errors import InvalidParameterError
    m = solidum.load_yaml(_escribir(tmp_path, _barra() + "point_loads: [{node_id: 2, ux: 1.0e3}]\n"))
    r0 = solidum.run(m.domain, assembler=m.assembler, F_applied=m.parser.get_external_forces())
    s = NewmarkSolver(m.assembler, t_end=0.002, dt=0.001)
    r1 = solidum.run_transient(m.domain, assembler=m.assembler, solver=s, previous=r0)
    s.t_end = 0.004
    r2 = solidum.run_transient(m.domain, assembler=m.assembler, solver=s, previous=r1)
    assert float(r2.t_history[-1]) == pytest.approx(0.004)
    con_u0 = NewmarkSolver(m.assembler, t_end=0.006, dt=0.001, u0=[0.0] * m.assembler.ndof)
    with pytest.raises(InvalidParameterError, match="u0/u0_dot y el análisis anterior"):
        solidum.run_transient(m.domain, assembler=m.assembler, solver=con_u0, previous=r2)
    # El térmico, con T_initial.
    ruta = tmp_path / "t.yaml"
    ruta.write_text(TERMICO, encoding="utf-8")
    t = solidum.load_yaml(str(ruta))
    primero = ThetaMethodSolver(t.assembler, dt=100.0, n_steps=1, T_initial=100.0)
    q1 = solidum.run_thermal_transient(t.domain, assembler=t.assembler, solver=primero)
    th = ThetaMethodSolver(t.assembler, dt=100.0, n_steps=1)
    q2 = solidum.run_thermal_transient(t.domain, assembler=t.assembler, solver=th, previous=q1)
    q3 = solidum.run_thermal_transient(t.domain, assembler=t.assembler, solver=th, previous=q2)
    assert float(q3.t_history[-1]) == pytest.approx(300.0)
    with pytest.raises(InvalidParameterError, match="T_initial y el análisis anterior"):
        solidum.run_thermal_transient(t.domain, assembler=t.assembler, solver=primero,
                                      previous=q3)


CABLES = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 200.0e9, density: 7850.0}
elements:
  - {id: 1, type: Cable2DCorot, material: 1, A: 0.01, L0: 0.999, nodes: [1, 2]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
"""


def test_un_campo_de_cuerpo_en_un_cable_sale_al_leer_en_toda_etapa(tmp_path):
    """Y1 (c): que un elemento no admita b(x) lo declara su clase
    (``BODY_FORCE_FIELD_UNSUPPORTED``) y se decide al leer, sin evaluar: en
    la primera etapa y en las siguientes, cada una con su lugar y juntas (la
    sonda del revisor daba un solo problema, sin lugar, al evaluar)."""
    texto = CABLES + """\
stages:
  - name: a
    loads: {body_force: ["-1.0*(1 + x)", 0.0]}
    solver: {type: NonlinearSolver, num_steps: 1}
  - name: b
    loads: {body_force: ["-2.0*(1 + x)", 0.0]}
    solver: {type: NonlinearSolver, num_steps: 1}
"""
    with pytest.raises(YamlValidationError) as info:
        solidum.load_yaml(_escribir(tmp_path, texto))
    problemas = _problemas(info.value)
    for etapa in ("stages[0] ('a')", "stages[1] ('b')"):
        assert any(p.startswith(f"{etapa}.loads.body_force: Cable2DCorot(id=[1]): la fuerza "
                                f"de cuerpo como campo b(x) no está implementada en los cables")
                   for p in problemas), problemas
    raiz = CABLES + 'body_force: ["-1.0*(1 + x)", 0.0]\nsolver: {type: NonlinearSolver}\n'
    with pytest.raises(YamlValidationError, match=r"body_force: Cable2DCorot\(id=\[1\]\)"):
        solidum.load_yaml(_escribir(tmp_path, raiz))


def test_un_error_marcado_al_evaluar_las_cargas_de_las_etapas_lleva_su_lugar(tmp_path,
                                                                            monkeypatch):
    """Y1 (a): un dato inválido que el elemento descubre al integrar la carga
    de una etapa siguiente (con la marca, no una expresión) sale con el lugar
    del bloque y junto con el de las demás etapas."""
    from solidum.core.errors import InvalidParameterError
    from solidum.elements.frame.euler import Frame2DEuler

    def rechaza(self, q, local=False, projected=False):
        raise InvalidParameterError(f"Frame2DEuler(id={self.id}): dato inválido de prueba.")
    monkeypatch.setattr(Frame2DEuler, "line_load_samples", rechaza)
    marco = _barra(tipo="Frame2DEuler").replace("A: 0.01,", "A: 0.01, I: 1.0e-5,") + \
        "  - {node_id: 1, rz: 0.0}\n"
    texto = marco + """\
stages:
  - name: a
    solver: {type: NonlinearSolver, num_steps: 1}
  - name: b
    loads: {line_loads: [{elements: {ids: [1]}, q: [0.0, "-1.0*x"]}]}
    solver: {type: NonlinearSolver, num_steps: 1}
  - name: c
    loads: {line_loads: [{elements: {ids: [1]}, q: [0.0, "-2.0*x"]}]}
    solver: {type: NonlinearSolver, num_steps: 1}
"""
    with pytest.raises(YamlValidationError) as info:
        solidum.load_yaml(_escribir(tmp_path, texto))
    assert _problemas(info.value) == [
        f"stages[{i}] ('{n}').loads.line_loads: Frame2DEuler(id=1): dato inválido de prueba."
        for i, n in ((1, "b"), (2, "c"))]
