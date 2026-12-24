"""Energía almacenada de los elementos corrotacionales (ADR 0038, «Enmienda del
2026-11-29»).

``½·u_e·f_e`` no es la energía de un elemento que gira: cuenta su movimiento de
cuerpo rígido (una barra con ε = 1e-3 girada 90° daba 1001 veces la energía).
Cada corrotacional entrega ``½·q·v`` en sus propios ejes: ``½·σ·ε·A·L₀`` en las
barras y cables, ``½·(N·Δl + M₁·θ̄₁ + M₂·θ̄₂)`` en el marco. Valores no
unitarios (E, A, I, L₀) para que un factor olvidado no sea la identidad.
"""
import csv
import logging
import math
import textwrap

import numpy as np
import pytest

import solidum
from solidum.core.errors import ModelInputError
from solidum.core.node import Node
from solidum.registry import ElementRegistry, MaterialRegistry

E, A, I, L = 2.0e11, 3.0e-4, 4.0e-8, 2.5
EPS = 1.0e-3
T1, T2 = 0.02, -0.035  # giros del marco respecto de su cuerda


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _rot2(t):
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def _rot3(t):
    k = np.array([1.0, -2.0, 0.5])
    k /= np.linalg.norm(k)
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(t) * Kx + (1 - math.cos(t)) * Kx @ Kx


def _barra(cls, mat, theta, area=A):
    """Barra inclinada, estirada ε y girada ``theta`` como cuerpo rígido;
    devuelve el elemento, ``u_e`` y la energía en forma cerrada."""
    if cls.endswith("2DCorot"):
        dX = L * np.array([0.6, 0.8])
        nodes = [Node(1, [0.3, -0.7]), Node(2, list(np.array([0.3, -0.7]) + dX))]
        names, R = ("ux", "uy"), _rot2(theta)
    else:
        dX = L * np.array([0.48, 0.6, 0.64])
        nodes = [Node(1, [0.1, 0.2, 0.3]), Node(2, list(np.array([0.1, 0.2, 0.3]) + dX))]
        names, R = ("ux", "uy", "uz"), _rot3(theta)
    k = len(names)
    for j, n in enumerate(nodes):
        n.dofs = {name: j * k + i for i, name in enumerate(names)}
    el = ElementRegistry.get(cls)(1, nodes, MaterialRegistry.get(mat)(E=E), area)
    u = np.concatenate([np.zeros(k), R @ dX * (1 + EPS) - dX])
    return el, u, 0.5 * E * area * L * EPS**2


def _marco(theta):
    dX = L * np.array([0.6, 0.8])
    nodes = [Node(1, [0.0, 0.0]), Node(2, list(dX))]
    for j, n in enumerate(nodes):
        n.dofs = {"ux": 3 * j, "uy": 3 * j + 1, "rz": 3 * j + 2}
    el = ElementRegistry.get("Frame2DEulerCorot")(
        1, nodes, MaterialRegistry.get("Elastic1D")(E=E), A=A, I=I)
    x2 = _rot2(theta) @ dX * (1 + EPS)
    u = np.array([0.0, 0.0, theta + T1, *(x2 - dX), theta + T2])
    psi = (0.5 * E * A / L * (EPS * L) ** 2
           + 0.5 * (E * I / L) * (4 * T1**2 + 4 * T1 * T2 + 4 * T2**2))
    return el, u, psi


BARRAS = [("Truss2DCorot", "Elastic1D"), ("Truss3DCorot", "Elastic1D"),
          ("Cable2DCorot", "CableMaterial1D"), ("Cable3DCorot", "CableMaterial1D")]
GIROS = [0.0, math.radians(10.0), math.radians(90.0), math.radians(180.0)]


def _evaluar(el, u):
    """Estado confirmado en ``u``, como al final de un paso convergido."""
    _, f = el.compute_element_state(u)
    el.state.commit()
    return f


@pytest.mark.parametrize("theta", GIROS)
@pytest.mark.parametrize("cls,mat", BARRAS)
def test_energia_de_la_barra_es_la_de_su_alargamiento_con_cualquier_giro(cls, mat, theta):
    el, u, psi = _barra(cls, mat, theta)
    f = _evaluar(el, u)
    assert el.stored_energy(u) == pytest.approx(psi, rel=1e-10)
    # f_e del mismo estado: la que usa la salida para sustituir ½·u_e·f_e.
    np.testing.assert_allclose(el.nodal_forces(u), f, rtol=1e-12, atol=1e-12 * np.abs(f).max())


@pytest.mark.parametrize("theta", GIROS)
def test_energia_del_marco_es_la_de_sus_deformaciones_basicas_con_cualquier_giro(theta):
    el, u, psi = _marco(theta)
    f = _evaluar(el, u)
    assert el.stored_energy(u) == pytest.approx(psi, rel=1e-10)
    np.testing.assert_allclose(el.nodal_forces(u), f, rtol=1e-12, atol=1e-12 * np.abs(f).max())


@pytest.mark.parametrize("cls,mat", BARRAS)
def test_sin_giro_la_energia_es_la_de_siempre(cls, mat):
    """Sin giro, ``½·q·v`` y ``½·u_e·f_e`` son la misma cifra: los modelos sin
    desplazamientos grandes no cambian."""
    el, u, _ = _barra(cls, mat, 0.0)
    f = _evaluar(el, u)
    assert el.stored_energy(u) == pytest.approx(0.5 * float(u @ f), rel=1e-12)


@pytest.mark.parametrize("cls,mat", BARRAS)
def test_energia_proporcional_al_area_y_con_giro_lejos_de_medio_u_por_f(cls, mat):
    theta = math.radians(90.0)
    el1, u, psi1 = _barra(cls, mat, theta)
    f = _evaluar(el1, u)
    el2, _, _ = _barra(cls, mat, theta, area=2.0 * A)
    _evaluar(el2, u)
    assert el2.stored_energy(u) == pytest.approx(2.0 * el1.stored_energy(u), rel=1e-12)
    # La fórmula anterior, ½·u_e·f_e, está a casi tres órdenes de magnitud.
    assert 0.5 * float(u @ f) > 900.0 * psi1


def test_marco_con_seccion_por_fibras_da_la_energia_de_la_seccion():
    """Camino con sección (``½·Σ_g w_g·L₀·s_g·e_g``): con fibras elásticas
    es la forma cerrada con ``EA = E·b·h`` y ``EI = E·b·h³/12·(1 − 1/n²)``
    (regla del punto medio de ``n`` capas); κ lineal, exacta con 3 puntos."""
    from solidum.sections import FiberSection, RectangularPatch
    b, h, n = 0.02, 0.05, 8
    sec = FiberSection(patches=[RectangularPatch(
        MaterialRegistry.get("Elastic1D")(E=E), y=(-h / 2, h / 2), z=(-b / 2, b / 2), ny=n, nz=1)])
    dX = L * np.array([0.6, 0.8])
    nodes = [Node(1, [0.0, 0.0]), Node(2, list(dX))]
    for j, nd in enumerate(nodes):
        nd.dofs = {"ux": 3 * j, "uy": 3 * j + 1, "rz": 3 * j + 2}
    el = ElementRegistry.get("Frame2DEulerCorot")(1, nodes, section=sec, n_ip=3)
    theta = math.radians(70.0)
    x2 = _rot2(theta) @ dX * (1 + EPS)
    u = np.array([0.0, 0.0, theta + T1, *(x2 - dX), theta + T2])
    f = _evaluar(el, u)
    EA, EI = E * b * h, E * b * h**3 / 12.0 * (1.0 - 1.0 / n**2)
    psi = 0.5 * EA / L * (EPS * L) ** 2 + 0.5 * (EI / L) * (4 * T1**2 + 4 * T1 * T2 + 4 * T2**2)
    assert el.stored_energy(u) == pytest.approx(psi, rel=1e-10)
    np.testing.assert_allclose(el.nodal_forces(u), f, rtol=1e-12, atol=1e-12 * np.abs(f).max())


@pytest.mark.parametrize("cls,mat", BARRAS)
def test_energia_lee_el_estado_pedido_de_prueba_o_confirmado(cls, mat):
    """Confirmado en ``u1`` (ε) y de prueba en ``u2`` (2ε, sin confirmar):
    cada lectura usa la σ de su estado."""
    theta = math.radians(30.0)
    el, u1, psi1 = _barra(cls, mat, theta)
    _evaluar(el, u1)
    dX = (np.asarray(el.nodes[1].coordinates, dtype=float)
          - np.asarray(el.nodes[0].coordinates, dtype=float))
    k = dX.size
    R = _rot2(theta) if k == 2 else _rot3(theta)
    u2 = np.concatenate([np.zeros(k), R @ dX * (1 + 2 * EPS) - dX])
    _, f2 = el.compute_element_state(u2)
    assert el.stored_energy(u1) == pytest.approx(psi1, rel=1e-9)
    assert el.stored_energy(u2, trial=True) == pytest.approx(4.0 * psi1, rel=1e-9)
    np.testing.assert_allclose(el.nodal_forces(u2, trial=True), f2, rtol=1e-12,
                               atol=1e-12 * np.abs(f2).max())


def test_energia_del_marco_lee_el_estado_pedido_de_prueba_o_confirmado():
    """Como en las barras: confirmado en ``u1`` y de prueba en ``u2`` (el
    doble de estiramiento y de giros respecto de la cuerda: 4 veces ψ)."""
    theta = math.radians(40.0)
    el, u1, psi1 = _marco(theta)
    _evaluar(el, u1)
    dX = L * np.array([0.6, 0.8])
    x2 = _rot2(theta) @ dX * (1 + 2 * EPS)
    u2 = np.array([0.0, 0.0, theta + 2 * T1, *(x2 - dX), theta + 2 * T2])
    _, f2 = el.compute_element_state(u2)
    assert el.stored_energy(u1) == pytest.approx(psi1, rel=1e-9)
    assert el.stored_energy(u2, trial=True) == pytest.approx(4.0 * psi1, rel=1e-9)
    np.testing.assert_allclose(el.nodal_forces(u2, trial=True), f2, rtol=1e-12,
                               atol=1e-12 * np.abs(f2).max())


def test_cable_pretensado_guarda_la_energia_del_alargamiento_inicial():
    L0 = 0.999 * L  # ε₀ = L/L₀ − 1
    nodes = [Node(1, [0.0, 0.0]), Node(2, [L, 0.0])]
    for j, n in enumerate(nodes):
        n.dofs = {"ux": 2 * j, "uy": 2 * j + 1}
    el = ElementRegistry.get("Cable2DCorot")(
        1, nodes, MaterialRegistry.get("CableMaterial1D")(E=E), A, L0=L0)
    u = np.zeros(4)
    _evaluar(el, u)
    eps0 = (L - L0) / L0
    assert el.stored_energy(u) == pytest.approx(0.5 * E * eps0**2 * A * L0, rel=1e-10)


def _leer(path):
    with open(path, newline="", encoding="utf-8") as f:
        filas = list(csv.reader(f))
    return {c: np.array([float(r[k]) for r in filas[1:]]) for k, c in enumerate(filas[0])}


def _voladizo(n, P, extra_elem=""):
    nodes = "\n".join(f"  - {{id: {i+1}, coords: [{L*i/n:.12g}, 0.0]}}" for i in range(n + 1))
    elems = "\n".join(f"  - {{id: {i+1}, type: Frame2DEulerCorot, material: 1, "
                      f"nodes: [{i+1}, {i+2}], A: {A}, I: {I}}}" for i in range(n))
    return (f"nodes:\n{nodes}\nmaterials:\n  - {{id: 1, type: Elastic1D, E: {E}}}\n"
            f"elements:\n{elems}\n"
            f"boundary_conditions_by_node:\n  - {{node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}}\n"
            f"point_loads_by_node:\n  - {{node_id: {n+1}, uy: {P:.12g}}}\n")


def test_voladizo_elastico_de_mattiasson_no_disipa(tmp_path):
    """Voladizo de 10 marcos con carga en la punta hasta PL²/EI = 10: la punta
    gira 82°. Elástico, así que D ≈ 0 (sólo el error del trapecio de W). Con
    ½·U·F_int, la energía elástica era ½·P·v y D salía −1.25·W."""
    n, P = 10, 10.0 * E * I / L**2
    ruta = tmp_path / "voladizo.yaml"
    ruta.write_text(_voladizo(n, P) + textwrap.dedent(f"""\
        solver:
          type: NonlinearSolver
          num_steps: 20
          max_iter: 30
          convergence: {{rtol_force: 1.0e-10, rtol_disp: 1.0e-10}}
        output:
          file_name: voladizo
          history:
            columns:
              - {{name: v, displacement: {{node: {n+1}, dof: uy}}}}
              - {{name: W, energy: external_work}}
              - {{name: E, energy: elastic}}
              - {{name: D, energy: dissipated}}
        """), encoding="utf-8")
    solidum.run_yaml(ruta, write_output=True)
    h = _leer(tmp_path / "voladizo_historia.csv")
    # Elástica de Mattiasson (integral elíptica): v/L = 0.81061.
    assert h["v"][-1] / L == pytest.approx(0.81061, rel=5e-3)
    assert np.max(np.abs(h["D"])) < 5e-3 * h["W"][-1]
    # La energía elástica no es ½·P·v (la fórmula anterior: 2.3 veces más).
    assert h["E"][-1] < 0.5 * P * h["v"][-1] / 2.0


def test_armadura_elastica_de_dos_barras_no_disipa(tmp_path):
    """Dos Truss2DCorot con carga en el vértice: las barras giran 4.9°. Con
    ½·U·F_int, D salía +6 % de W."""
    ruta = tmp_path / "armadura.yaml"
    ruta.write_text(textwrap.dedent("""\
        nodes:
          - {id: 1, coords: [-2.0, 0.0]}
          - {id: 2, coords: [0.0, 1.5]}
          - {id: 3, coords: [2.0, 0.0]}
        materials:
          - {id: 1, type: Elastic1D, E: 2.0e8}
        elements:
          - {id: 1, type: Truss2DCorot, material: 1, nodes: [1, 2], A: 1.0e-3}
          - {id: 2, type: Truss2DCorot, material: 1, nodes: [2, 3], A: 1.0e-3}
        boundary_conditions_by_node:
          - {node_id: 1, ux: 0.0, uy: 0.0}
          - {node_id: 3, ux: 0.0, uy: 0.0}
          - {node_id: 2, ux: 0.0}
        point_loads_by_node:
          - {node_id: 2, uy: -12000.0}
        solver:
          type: NonlinearSolver
          num_steps: 20
          max_iter: 30
          convergence: {rtol_force: 1.0e-10, rtol_disp: 1.0e-10}
        output:
          file_name: armadura
          history:
            columns:
              - {name: v, displacement: {node: 2, dof: uy}}
              - {name: W, energy: external_work}
              - {name: E, energy: elastic}
              - {name: D, energy: dissipated}
        """), encoding="utf-8")
    solidum.run_yaml(ruta, write_output=True)
    h = _leer(tmp_path / "armadura_historia.csv")
    assert np.max(np.abs(h["D"])) < 1e-3 * h["W"][-1]


def _pretensado(tmp_path, nombre, elementos):
    ruta = tmp_path / f"{nombre}.yaml"
    ruta.write_text(
        "nodes:\n  - {id: 1, coords: [0.0, 0.0]}\n  - {id: 2, coords: [2.0, 0.0]}\n"
        "materials:\n  - {id: 1, type: CableMaterial1D, E: 2.0e11}\n"
        "  - {id: 2, type: Elastic1D, E: 2.0e11}\n"
        "elements:\n" + textwrap.indent(elementos, "  ") + "\n"
        "boundary_conditions_by_node:\n  - {node_id: 1, ux: 0.0, uy: 0.0}\n  - {node_id: 2, uy: 0.0}\n"
        "point_loads_by_node:\n  - {node_id: 2, ux: 1000.0}\n"
        "solver: {type: NonlinearSolver, num_steps: 2}\n"
        f"output:\n  file_name: {nombre}\n  history:\n    columns:\n"
        "      - {name: D, energy: dissipated}\n", encoding="utf-8")
    return ruta


def test_cable_pretensado_anclado_no_admite_energias(tmp_path):
    ruta = _pretensado(tmp_path, "anclado", textwrap.dedent("""\
        - {id: 1, type: Cable2DCorot, material: 1, nodes: [1, 2], A: 1.0e-4, L0: 1.998}
        - {id: 2, type: Truss2DCorot, material: 2, nodes: [1, 2], A: 1.0e-4}"""))
    with pytest.raises(ValueError, match="fuerzas internas en U = 0"):
        solidum.run_yaml(ruta, write_output=True)


def test_pretension_autoequilibrada_no_admite_energias(tmp_path):
    """Tensegridad mínima: un cable pretensado y, entre los mismos nodos, un
    puntal comprimido con la misma fuerza. ``F_int(0) = 0``, pero cada
    elemento guarda energía: sin el control por elemento D salía −E(0) en
    todos los pasos (teórico, 2026-11-29: D = −120.24 = −E₀)."""
    L01 = 1.998
    eps1 = 2.0 / L01 - 1.0
    L02 = 2.0 / (1.0 - eps1)  # ε₂ = −ε₁: la misma fuerza, en compresión
    ruta = _pretensado(tmp_path, "tensegridad", textwrap.dedent(f"""\
        - {{id: 1, type: Cable2DCorot, material: 1, nodes: [1, 2], A: 1.0e-4, L0: {L01}}}
        - {{id: 2, type: Cable2DCorot, material: 2, nodes: [1, 2], A: 1.0e-4, L0: {L02!r}}}"""))
    with pytest.raises(ValueError, match="tensegridad"):
        solidum.run_yaml(ruta, write_output=True)


def test_corrotacional_con_material_que_no_descarga_por_la_secante_sigue_siendo_error(tmp_path):
    """La regla de qué modelos admiten energías no cambia: con plasticidad la
    energía de la barra no es la recuperable."""
    ruta = tmp_path / "plastica.yaml"
    ruta.write_text(textwrap.dedent("""\
        nodes:
          - {id: 1, coords: [0.0, 0.0]}
          - {id: 2, coords: [2.0, 0.0]}
        materials:
          - {id: 1, type: Elastoplastic1D, E: 2.0e11, sigma_y: 2.5e8}
        elements:
          - {id: 1, type: Truss2DCorot, material: 1, nodes: [1, 2], A: 1.0e-3}
        boundary_conditions_by_node:
          - {node_id: 1, ux: 0.0, uy: 0.0}
          - {node_id: 2, uy: 0.0}
        point_loads_by_node:
          - {node_id: 2, ux: 1000.0}
        solver: {type: NonlinearSolver, num_steps: 2}
        output:
          file_name: plastica
          history:
            columns:
              - {name: E, energy: elastic}
        """), encoding="utf-8")
    # Al leer el archivo (ADR 0049, paso 5b): la clase del material lo decide.
    with pytest.raises(ModelInputError, match="Elastoplastic1D"):
        solidum.load_yaml(ruta)
