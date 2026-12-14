"""Integradores lineales en el tiempo con fuerzas internas en u = 0 (spec
``Quad4TL`` Q15, decisión del usuario del 2026-12-07, opción 1).

``NewmarkSolver``, ``HHTSolver`` y ``CentralDifferenceSolver`` lineal son la
linealización completa en u = 0, como el estático lineal (Q12): resuelven
``M·ü + C·u̇ + K₀·u = F − F_int(0)``. Antes omitían ``F_int(0)``: dos cables
pretensados en V con una masa en el nudo y sin carga quedaban quietos, cuando
el estático lineal sube el nudo 1.43 cm y la dinámica no lineal 22.4 cm.
"""
import logging

import numpy as np
import pytest

import solidum
from solidum.core.domain import Domain
from solidum.elements.cable import Cable2DCorot
from solidum.elements.truss import Truss2D
from solidum.materials.cable_1d import CableMaterial1D
from solidum.materials.elastic import Elastic1D
from solidum.math.assembly import Assembler
from solidum.math.solvers.central_difference import CentralDifferenceSolver
from solidum.math.solvers.linear import LinearSolver
from solidum.math.solvers.newmark import HHTSolver, NewmarkSolver

E, A, MASS = 2.0e11, 3.0e-3, 100.0
T_END = 2.0e-2


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _cables_en_v():
    """Dos cables más cortos que la distancia entre sus nudos (L0 = 0.998·L):
    pretensados, tiran del nudo libre hacia arriba. Masa sólo en ese nudo."""
    dom = Domain()
    pts = [[0.0, 0.0], [5.0, 0.0], [2.5, -1.0]]
    n = [dom.add_node(i + 1, p) for i, p in enumerate(pts)]
    L = float(np.hypot(2.5, 1.0))
    for eid, (a, b) in enumerate(((0, 2), (1, 2)), start=1):
        dom.add_element(Cable2DCorot(eid, [n[a], n[b]], CableMaterial1D(E=E, density=0.0),
                                     A=A, L0=0.998 * L))
    for k in (0, 1):
        n[k].fix_dof("ux", 0.0)
        n[k].fix_dof("uy", 0.0)
    dom.add_nodal_mass(3, ux=MASS, uy=MASS)
    dom.generate_equation_numbers()
    return dom, n[2].dofs["uy"]


#: Integradores lineales; la diferencia central con Δt bajo el límite de
#: estabilidad (ω_max ≈ 2·10³ rad/s, Δt_crít ≈ 1·10⁻³ s).
SOLVERS = {
    "newmark": lambda asm, **kw: NewmarkSolver(asm, t_end=T_END, dt=1.0e-4, **kw),
    "hht": lambda asm, **kw: HHTSolver(asm, t_end=T_END, dt=1.0e-4, alpha=-0.1, **kw),
    "central": lambda asm, **kw: CentralDifferenceSolver(asm, t_end=T_END, dt=1.0e-4, **kw),
}


def _estatico():
    """``U`` del estático lineal sin carga (Q12: K₀·U = −F_int(0))."""
    dom, dof = _cables_en_v()
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=np.zeros(dom.total_dofs))
    return r.U, dof


#: Carga vertical en el nudo que mantiene los cables tensos en todo el
#: movimiento (el tirón vertical de la pretensión es 2·N₀·sen θ ≈ 8.9·10⁵ N):
#: sin ella, al oscilar hasta el doble del estático los cables linealizados
#: se aflojan y su material, que no resiste compresión, deja de ser lineal.
CARGA_TENSA = -2.0e6


def _transitorio(nombre, u0=None, F_y=0.0):
    dom, dof = _cables_en_v()
    asm = Assembler(dom)
    F = np.zeros(dom.total_dofs)
    F[dof] = F_y
    solver = SOLVERS[nombre](asm, F_func=lambda t: F, u0=u0)
    return solidum.run_transient(dom, assembler=asm, solver=solver), asm, dof


@pytest.mark.parametrize("nombre", list(SOLVERS))
def test_la_solucion_estatica_lineal_es_un_equilibrio_de_la_dinamica_lineal(nombre):
    """Partiendo en reposo del desplazamiento del estático lineal, el nudo no
    se mueve: los dos análisis lineales resuelven el mismo problema. Sin
    ``F_int(0)`` la dinámica arrancaba desequilibrada y el nudo caía."""
    U_s, dof = _estatico()
    assert U_s[dof] > 1.0e-2                                 # sube 1.43 cm
    r, _, _ = _transitorio(nombre, u0=U_s)
    desvio = np.max(np.abs(r.u_history - U_s[:, None]))
    assert desvio <= 1.0e-9 * abs(U_s[dof])


def test_desde_cero_oscila_alrededor_de_la_estatica_newmark():
    """Desde u = 0 en reposo, la pretensión actúa como una carga súbita: con la
    regla trapezoidal (β = ¼, γ = ½) la solución discreta de un oscilador sin
    amortiguar es u_n = u_s·(1 − cos(n·θ)), θ = 2·atan(ω·Δt/2), exacta al
    redondeo (el grado vertical está desacoplado del horizontal por simetría).
    Va de 0 a 2·u_s alrededor del desplazamiento estático u_s."""
    U_s, dof = _estatico()
    r, asm, _ = _transitorio("newmark")
    k_yy = float(asm.K_global[dof, dof])
    omega = np.sqrt(k_yy / MASS)
    dt = r.t_history[1] - r.t_history[0]
    theta = 2.0 * np.arctan(0.5 * omega * dt)
    n = np.arange(r.t_history.size)
    esperado = U_s[dof] * (1.0 - np.cos(n * theta))
    np.testing.assert_allclose(r.u_history[dof], esperado, rtol=0, atol=1e-9 * U_s[dof])
    assert r.u_history[dof].max() > 1.99 * U_s[dof]          # llega al doble del estático


@pytest.mark.parametrize("nombre", list(SOLVERS))
def test_las_reacciones_incluyen_la_pretension(nombre):
    """Los apoyos no tienen masa ni amortiguamiento: su reacción en cada
    instante es la fuerza que los cables linealizados ejercen sobre ellos,
    evaluada aquí por los propios elementos (``linearized=True``), pretensión
    incluida. Con sólo ``K·u`` faltaba la pretensión. Con la carga que mantiene
    los cables tensos, su material trabaja en el rango lineal."""
    r, asm, _ = _transitorio(nombre, F_y=CARGA_TENSA)
    dofs = [asm.domain.nodes[nid].dofs[name] for nid, name in r.reaction_labels]
    esperado = np.column_stack([
        asm.assemble_non_linear_system(r.u_history[:, k], linearized=True)[1][dofs]
        for k in range(r.t_history.size)])
    escala = np.max(np.abs(esperado))
    np.testing.assert_allclose(r.R_history, esperado, rtol=0, atol=1e-9 * escala)


@pytest.mark.parametrize("nombre", ["newmark", "central"])
def test_las_reacciones_equilibran_la_inercia(nombre):
    """Equilibrio global: la suma de las reacciones verticales y la carga es la
    fuerza de inercia de la masa, ΣR_y + F_y = m·ü_y. (HHT no: su ecuación de
    movimiento pondera las fuerzas internas de dos instantes, y el equilibrio
    de un solo instante no se cumple exactamente.)"""
    r, _, dof = _transitorio(nombre, F_y=CARGA_TENSA)
    filas_y = [i for i, (_, dof_name) in enumerate(r.reaction_labels) if dof_name == "uy"]
    suma_R = r.R_history[filas_y].sum(axis=0)
    inercia = MASS * r.uddot_history[dof]
    escala = np.max(np.abs(inercia))
    assert escala > 0.0
    np.testing.assert_allclose(suma_R + CARGA_TENSA, inercia, rtol=0, atol=1e-9 * escala)


class _Avisos(logging.Handler):
    """Recoge los avisos del registro ``solidum``."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.mensajes = []

    def emit(self, record):
        self.mensajes.append(record.getMessage())


@pytest.mark.parametrize("nombre", list(SOLVERS))
def test_continuar_el_estatico_lineal_no_mueve_nada_ni_avisa(nombre):
    """Estático lineal con carga (Q12) y, con ``previous=``, un integrador
    lineal con amortiguamiento de Rayleigh y la misma carga constante: el
    estado inicial está en equilibrio, así que no hay aviso de desequilibrio ni
    movimiento. La comprobación de equilibrio al continuar cuenta ``F_int(0)``;
    sin él avisaba de un residuo de orden 1 y el nudo se movía."""
    dom, dof = _cables_en_v()
    asm = Assembler(dom)
    F = np.zeros(dom.total_dofs)
    F[dof] = CARGA_TENSA
    r0 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
    solver = SOLVERS[nombre](asm, rayleigh={"alpha": 3.0, "beta": 2.0e-5})
    avisos = _Avisos()
    registro = logging.getLogger("solidum")
    logging.disable(logging.NOTSET)
    registro.addHandler(avisos)
    try:
        r = solidum.run_transient(dom, assembler=asm, solver=solver, previous=r0)
    finally:
        registro.removeHandler(avisos)
        logging.disable(logging.WARNING)
    assert not [m for m in avisos.mensajes if "no está en equilibrio" in m], avisos.mensajes
    desvio = np.max(np.abs(r.u_history - r0.U[:, None]))
    assert desvio <= 1.0e-9 * np.max(np.abs(r0.U))


def test_sin_esfuerzos_iniciales_no_hay_fuerzas_iniciales():
    """Un modelo sin esfuerzos iniciales no cambia: ``F_int(0)`` es nula y la
    base de linealización la da como ``None`` (los integradores resuelven lo de
    siempre; ADR 0048)."""
    dom = Domain()
    n = [dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [1.0, 0.0])]
    dom.add_element(Truss2D(1, n, Elastic1D(E=E), A=A))
    n[0].fix_dof("ux", 0.0)
    n[0].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    assert Assembler(dom).install_virgin_base("prueba").initial_forces is None
    dom_v, _ = _cables_en_v()
    assert Assembler(dom_v).install_virgin_base("prueba").initial_forces is not None
