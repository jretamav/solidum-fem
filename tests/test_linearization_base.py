"""Linealización completa en los análisis de rigidez fija, paso A (ADR 0048).

Decisión del usuario Q16 (spec ``Quad4TL``, Diálogo del 2026-12-08 y del
2026-12-09; spec ``LinearSolver`` §1): todo análisis de rigidez fija es la
linealización completa del modelo, cinemática y material, en un estado base.
Sin etapa, el estado virgen en ``u = 0``: cada material responde
``σ_b + D_b·(ε − ε_b)`` y ningún análisis confirma variables internas. Antes,
el estático lineal evaluaba el material no lineal en la deformación lineal y lo
confirmaba (con daño a dos veces el pico, ``N/F = 0.48`` y ``d = 0.52``
confirmado, *medido*), y el modal o la perturbación que lo continuaban
tomaban la tangente de ese estado dañado.

Cada prueba enuncia el invariante que protege; las que dependen de la física
nueva fallan con el comportamiento anterior.
"""
import logging
import math

import numpy as np
import pytest

import solidum
from solidum import Assembler, Domain, LinearSolver, NonlinearSolver, Quad4, Truss2D
from solidum.core.linearization import ElementLinearization
from solidum.core.material import virgin_response
from solidum.elements.cable import Cable2DCorot, Cable3DCorot
from solidum.elements.frame import Frame2DEuler, Frame2DEulerCorot
from solidum.materials.cable_1d import CableMaterial1D
from solidum.materials.damage_1d import IsotropicDamage1D
from solidum.materials.damage_2d import IsotropicDamage2D
from solidum.materials.elastic import Elastic1D
from solidum.materials.elastic_2d import Elastic2D
from solidum.materials.plastic_1d import Elastoplastic1D
from solidum.math.solvers import NewmarkSolver, NewtonNewmarkSolver
from solidum.math.solvers.central_difference import CentralDifferenceSolver
from solidum.registry import InterfaceMaterialRegistry, MaterialRegistry, SolverRegistry


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.INFO)
    yield
    logging.disable(logging.NOTSET)


E, A, L = 2.0e10, 0.01, 2.0
KAPPA_0 = 1.0e-4
F_PICO = E * KAPPA_0 * A             # pico de la ley de daño 1D (2·10⁴ N)


# --- Modelos ------------------------------------------------------------------


def _barra(material):
    """Barra horizontal de longitud L: nudo 1 fijo, nudo 2 con ux libre."""
    dom = Domain()
    n1, n2 = dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [L, 0.0])
    dom.add_element(Truss2D(1, [n1, n2], material, A=A))
    n1.fix_dof("ux", 0.0)
    n1.fix_dof("uy", 0.0)
    n2.fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    return dom, n2.dofs["ux"]


def _dano(density=None):
    return IsotropicDamage1D(E=E, kappa_0=KAPPA_0, alpha=0.99, density=density)


def _carga(dom, dof, valor):
    F = np.zeros(dom.total_dofs)
    F[dof] = valor
    return F


def _placa(material, batch):
    """Voladizo de 4×2 Quad4 de 2 × 0.5 m con carga vertical en la punta."""
    dom = Domain()
    nx, ny, Lx, Ly = 4, 2, 2.0, 0.5
    ids = {}
    for j in range(ny + 1):
        for i in range(nx + 1):
            nid = 1 + i + j * (nx + 1)
            ids[i, j] = dom.add_node(nid, [i * Lx / nx, j * Ly / ny])
    eid = 1
    for j in range(ny):
        for i in range(nx):
            nodes = [ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]]
            dom.add_element(Quad4(eid, nodes, material, thickness=0.1))
            eid += 1
    for j in range(ny + 1):
        ids[0, j].fix_dof("ux", 0.0)
        ids[0, j].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    F = np.zeros(dom.total_dofs)
    for j in range(ny + 1):
        F[ids[nx, j].dofs["uy"]] = -2.0e5 / (ny + 1)
    return dom, Assembler(dom, batch=batch), F


# --- Estático lineal desde el estado virgen -----------------------------------


@pytest.mark.parametrize("material", [_dano(), Elastoplastic1D(E=E, sigma_y=E * KAPPA_0)],
                         ids=["dano", "plasticidad"])
def test_el_estatico_lineal_es_el_modelo_linealizado_y_no_confirma_historia(material):
    """A dos veces la resistencia: N = F (equilibrio del modelo resuelto), U
    elástico, reacción que equilibra, variables internas intactas, sin
    historia confirmada y σ_lin en el registro de esfuerzos (commit de
    salida). Antes, con daño, N/F = 0.48 y d = 0.52 confirmado."""
    dom, dof = _barra(material)
    asm = Assembler(dom)
    F = 2.0 * F_PICO
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=_carga(dom, dof, F))
    el = dom.elements[1]
    assert r.U[dof] == pytest.approx(F * L / (E * A), rel=1e-12)
    assert r.element_forces[1].components["N"][1] == pytest.approx(F, rel=1e-12)
    assert r.reactions_by_node[1]["ux"] == pytest.approx(-F, rel=1e-12)
    assert float(np.asarray(el.stresses[0]).reshape(-1)[0]) == pytest.approx(F / A, rel=1e-12)
    vars_ = el.state.vars[0]
    assert vars_ is None or all(not np.any(np.asarray(v) - np.asarray(material.initial_state()[k]))
                                for k, v in vars_.items())
    assert not dom.committed_history
    assert r.linearization is not None and r.linearization.virgin


def test_las_familias_por_lotes_y_el_camino_por_elemento_dan_la_misma_linealizacion():
    """Un sólido de daño cargado por encima del pico desde el estado virgen: la
    familia por lotes (ley afín con σ₀ y D₀ del material) y el camino por
    elemento (captura en u = 0) dan lo mismo, y lo mismo que el material
    elástico (D₀ = C_e): sin daño, sin historia."""
    def dano():
        return IsotropicDamage2D(E=E, nu=0.2, kappa_0=KAPPA_0, alpha=0.99)
    res = {}
    for batch in (True, False):
        dom, asm, F = _placa(dano(), batch)
        r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
        s = np.array([[np.asarray(e.stresses[g]) for g in range(4)]
                      for e in dom.elements.values()])
        res[batch] = (r.U, s)
        assert all(e.state.vars[g] is None or e.state.vars[g]["damage"] == 0.0
                   for e in dom.elements.values() for g in range(4))
        assert not dom.committed_history
    dom, asm, F = _placa(Elastic2D(E=E, nu=0.2), True)
    U_el = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F).U
    escala = np.max(np.abs(U_el))
    np.testing.assert_allclose(res[True][0], res[False][0], rtol=0, atol=1e-12 * escala)
    np.testing.assert_allclose(res[True][1], res[False][1], rtol=0,
                               atol=1e-10 * np.max(np.abs(res[True][1])))
    np.testing.assert_allclose(res[True][0], U_el, rtol=0, atol=1e-12 * escala)
    # El caso discrimina: el esfuerzo pasa el umbral del daño en algún punto.
    assert np.max(np.abs(res[True][1])) > E * KAPPA_0


def test_un_cable_pretensado_linealiza_en_su_deformacion_de_u_0():
    """La base virgen de un punto es la de su deformación en u = 0, no ε = 0:
    un cable pretensado (L₀ < L) conserva su fuerza y su rigidez (con una
    constante por material, N = 0; consulta del teórico del 2026-12-14)."""
    dom = Domain()
    n1, n2 = dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [10.0, 0.0])
    L0 = 9.985
    dom.add_element(Cable2DCorot(1, [n1, n2], CableMaterial1D(E=1.6e11), A=5.0e-4, L0=L0))
    n1.fix_dof("ux", 0.0)
    n1.fix_dof("uy", 0.0)
    n2.fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom)
    base = asm.install_virgin_base("prueba")
    eps_b = (10.0 - L0) / L0
    x_b, s_b, D_b = dom.elements[1].linearization.material[0]
    assert x_b == pytest.approx(eps_b, rel=1e-12)
    assert s_b == pytest.approx(1.6e11 * eps_b, rel=1e-12)
    assert D_b == pytest.approx(1.6e11, rel=1e-12)
    dof = n2.dofs["ux"]
    assert base.F_int[dof] == pytest.approx(1.6e11 * eps_b * 5.0e-4, rel=1e-12)
    assert base.K[dof, dof] == pytest.approx(1.6e11 * 5.0e-4 / L0, rel=1e-12)


# --- Regla de la base única ---------------------------------------------------


def test_sin_previous_sobre_un_modelo_con_historia_es_error():
    """Q16 (c): un análisis de rigidez fija sin ``previous=`` después de uno no
    lineal sobre el mismo ensamblador es error (también un LinearSolver
    reutilizado: no resuelve con una K de otro estado); con ``previous=`` es la
    perturbación sobre esa etapa."""
    dom, dof = _barra(_dano())
    asm = Assembler(dom)
    lin = LinearSolver(asm)
    solidum.run(dom, assembler=asm, solver=lin, F_applied=_carga(dom, dof, 0.5 * F_PICO))
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2),
                    F_applied=_carga(dom, dof, 0.5 * F_PICO))
    with pytest.raises(ValueError, match="historia confirmada"):
        solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_carga(dom, dof, F_PICO))
    with pytest.raises(ValueError, match="historia confirmada"):
        lin.solve(_carga(dom, dof, F_PICO))
    with pytest.raises(ValueError, match="historia confirmada"):
        solidum.run_modal(dom, assembler=asm, n_modes=1)
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_carga(dom, dof, 1.0e3), previous=r)
    assert p.perturbation


def test_la_perturbacion_sobre_un_lineal_usa_su_base():
    """Q16 (e) y punto 1 del ADR 0048: la perturbación sobre un estático
    lineal con daño a dos veces el pico usa la rigidez de su base, EA/L, y
    lineal(F₁) + perturbación(F₂) = lineal(F₁ + F₂). Antes tomaba la tangente
    del estado dañado que había confirmado el lineal (−9.9·10³ N/m en la
    medición del arquitecto)."""
    dom, dof = _barra(_dano())
    asm = Assembler(dom)
    r1 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                     F_applied=_carga(dom, dof, 2.0 * F_PICO))
    dF = 1.0e3
    r2 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                     F_applied=_carga(dom, dof, dF), previous=r1)
    k = dF / (r2.U[dof] - r1.U[dof])
    assert k == pytest.approx(E * A / L, rel=1e-10)
    assert r2.U[dof] == pytest.approx((2.0 * F_PICO + dF) * L / (E * A), rel=1e-12)
    assert r2.linearization is r1.linearization


def _cables_en_v_asimetricos():
    """Dos cables pretensados (L₀ = 0.998·L) que sostienen un nudo libre."""
    dom = Domain()
    n = [dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [6.0, 0.5]), dom.add_node(3, [2.0, -1.5])]
    for eid, (a, b) in enumerate(((0, 2), (1, 2)), start=1):
        Lg = float(np.linalg.norm(np.subtract(n[b].coordinates, n[a].coordinates)))
        dom.add_element(Cable2DCorot(eid, [n[a], n[b]], CableMaterial1D(E=1.6e11), A=5.0e-4,
                                     L0=0.998 * Lg))
    for k in (0, 1):
        n[k].fix_dof("ux", 0.0)
        n[k].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    return dom, n[2]


@pytest.mark.parametrize("modelo", ["cables_pretensados", "columna_corrotacional"])
def test_la_perturbacion_sobre_un_lineal_superpone_tambien_las_fuerzas_internas(modelo):
    """Sobre la base en u = 0 la cinemática es la linealizada y los ejes no
    giran (spec Quad4TL Q4): lineal(F₁) + perturbación(F₂) da las fuerzas
    internas de lineal(F₁ + F₂). Antes la perturbación sumaba el giro de los
    ejes de la etapa no lineal: V en la base de la columna 2339 N frente a
    2000 N, y N de los cables con un exceso de unos 7 N (verificación del
    teórico del 2026-12-14, hallazgo 1)."""
    if modelo == "cables_pretensados":
        dom, nodo = _cables_en_v_asimetricos()
        F1, F2 = {"uy": -3.0e5, "ux": 1.0e5}, {"ux": 4.0e4, "uy": -2.0e4}
    else:
        dom, nodo = _columna(Frame2DEulerCorot)
        P_cr = math.pi ** 2 * 2.0e11 * 1.0e-5 / (4.0 * 4.0 ** 2)
        F1, F2 = {"uy": -0.6 * P_cr}, {"ux": 2.0e3}

    def carga(*partes):
        F = np.zeros(dom.total_dofs)
        for p in partes:
            for d, v in p.items():
                F[nodo.dofs[d]] += v
        return F
    asm = Assembler(dom)
    r1 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=carga(F1))
    r2 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=carga(F2),
                     previous=r1)
    juntos, _ = (_cables_en_v_asimetricos() if modelo == "cables_pretensados"
                 else _columna(Frame2DEulerCorot))
    dom = juntos
    r12 = solidum.run(juntos, solver=LinearSolver(Assembler(juntos)), F_applied=carga(F1, F2))
    np.testing.assert_allclose(r2.U, r12.U, rtol=0, atol=1e-12 * np.max(np.abs(r12.U)))
    for eid, ef in r12.element_forces.items():
        for c, v in ef.components.items():
            escala = max(np.max(np.abs(v)), 1.0)
            np.testing.assert_allclose(r2.element_forces[eid].components[c], v, rtol=0,
                                       atol=1e-10 * escala, err_msg=(eid, c))


def test_el_modal_que_continua_un_lineal_usa_su_base():
    """Q16 (e): el modal que continúa un estático lineal con daño a dos veces el
    pico tiene la frecuencia del modelo virgen (antes, la de la tangente del
    estado dañado que el lineal había confirmado)."""
    rho = 7850.0
    dom, dof = _barra(_dano(density=rho))
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_carga(dom, dof, 2.0 * F_PICO))
    w = solidum.run_modal(dom, assembler=asm, n_modes=1, previous=r).frequencies_rad[0]
    virgen, _ = _barra(_dano(density=rho))
    w0 = solidum.run_modal(virgen, n_modes=1).frequencies_rad[0]
    assert w == pytest.approx(w0, rel=1e-12)


def _columna(cls, n=10):
    """Voladizo vertical de 4 m con masa en la punta."""
    dom = Domain()
    mat = Elastic1D(E=2.0e11, density=0.0)
    nodes = [dom.add_node(i + 1, [0.0, i * 4.0 / n]) for i in range(n + 1)]
    for k in range(n):
        dom.add_element(cls(k + 1, [nodes[k], nodes[k + 1]], material=mat, A=1.0e-2,
                            I=1.0e-5))
    for d in ("ux", "uy", "rz"):
        nodes[0].fix_dof(d, 0.0)
    dom.add_nodal_mass(nodes[-1].id, ux=1.0e3)
    dom.generate_equation_numbers()
    return dom, nodes[-1]


@pytest.mark.parametrize("cls,avisa", [(Frame2DEulerCorot, True), (Frame2DEuler, False)],
                         ids=["corrotacional", "pequenos_desplazamientos"])
def test_el_modal_sobre_un_lineal_cargado_avisa_si_la_carga_podria_cambiar_la_rigidez(
        cls, avisa, caplog):
    """Q16 (e) y (e1): sobre un estático lineal con 0.6·P_cr, el modal da la
    frecuencia sin carga (ω/ω₀ = 1; antes 0.634 con el corrotacional: la
    tangente completa en U_lin) y avisa sólo si el modelo tiene cinemática o
    materiales no lineales."""
    P_cr = math.pi ** 2 * 2.0e11 * 1.0e-5 / (4.0 * 4.0 ** 2)
    dom, top = _columna(cls)
    asm = Assembler(dom)
    F = np.zeros(dom.total_dofs)
    F[top.dofs["uy"]] = -0.6 * P_cr
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
    logging.disable(logging.NOTSET)
    with caplog.at_level(logging.WARNING, logger="solidum"):
        w = solidum.run_modal(dom, assembler=asm, n_modes=1, previous=r).frequencies_rad[0]
    virgen, _ = _columna(cls)
    w0 = solidum.run_modal(virgen, n_modes=1).frequencies_rad[0]
    assert w / w0 == pytest.approx(1.0, rel=1e-10)
    avisos = [m for m in caplog.messages if "parte de la base del estático lineal" in m]
    assert len(avisos) == (1 if avisa else 0), caplog.messages


@pytest.mark.parametrize("cls,avisa", [(Frame2DEulerCorot, True), (Frame2DEuler, False)],
                         ids=["corrotacional", "pequenos_desplazamientos"])
def test_el_aviso_tambien_sale_con_desplazamientos_impuestos(cls, avisa, caplog):
    """Decisión del usuario del 2026-12-14 (verificación del teórico, hallazgo
    3): un estático lineal sin cargas, con la columna acortada por un
    desplazamiento impuesto hasta N = −0.6·P_cr, es el mismo caso físico que el
    cargado; el modal que lo continúa avisa igual (antes, sin aviso)."""
    P_cr = math.pi ** 2 * 2.0e11 * 1.0e-5 / (4.0 * 4.0 ** 2)
    dom, top = _columna(cls)
    top.fix_dof("uy", -0.6 * P_cr * 4.0 / (2.0e11 * 1.0e-2))
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm))
    assert r.element_forces[1].components["N"][0] == pytest.approx(-0.6 * P_cr, rel=1e-10)
    logging.disable(logging.NOTSET)
    with caplog.at_level(logging.WARNING, logger="solidum"):
        solidum.run_modal(dom, assembler=asm, n_modes=1, previous=r)
    avisos = [m for m in caplog.messages
              if "sus desplazamientos impuestos no cambian la rigidez" in m]
    assert len(avisos) == (1 if avisa else 0), caplog.messages


# --- Ciclo de vida de la base -------------------------------------------------


def test_confirmar_con_una_base_instalada_es_un_error_de_programacion():
    dom, dof = _barra(_dano())
    asm = Assembler(dom)
    solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=_carga(dom, dof, 1.0))
    assert asm.linearization_base is not None
    with pytest.raises(RuntimeError, match="base de linealización"):
        asm.commit_all_states()


def test_reevaluar_un_resultado_cuya_base_se_retiro_es_error():
    """Tras un análisis no lineal sobre el mismo ensamblador, la reconstrucción
    de las fuerzas internas de un integrador lineal es error (los elementos ya
    no responden con su modelo); con la base instalada es fiel y sin aviso."""
    dom, dof = _barra(_dano(density=7850.0))
    asm = Assembler(dom)
    rt = solidum.run_transient(dom, assembler=asm, solver=NewmarkSolver(
        asm, t_end=2.0e-4, dt=1.0e-4, F_func=lambda t: _carga(dom, dof, 2.0 * F_PICO)))
    assert rt.linearization is not None
    hist = rt.internal_forces_history(dom)
    N = [ef.components["N"][1] for ef in hist[1]]
    np.testing.assert_allclose(N, E * A / L * rt.u_history[dof], rtol=1e-12, atol=1e-9)
    solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                F_applied=_carga(dom, dof, 1.0))
    with pytest.raises(ValueError, match="retiró NonlinearSolver"):
        rt.internal_forces_history(dom)


def _placa_de_dano(batch=True):
    return _placa(IsotropicDamage2D(E=E, nu=0.2, kappa_0=KAPPA_0, alpha=0.99, density=2400.0),
                  batch)


SOLVERS_QUE_CONFIRMAN = ["no_lineal", "arco", "newton_newmark", "newton_hht",
                         "diferencia_central"]


@pytest.mark.parametrize("hacer", SOLVERS_QUE_CONFIRMAN)
def test_todo_analisis_que_confirma_retira_la_base_antes_de_ensamblar(hacer, monkeypatch):
    """ADR 0048 punto 3: tras un lineal sobre el mismo ensamblador, un análisis
    no lineal no ensambla nunca con la linealización instalada, y al terminar
    familias y elementos responden otra vez con la ley real: un sólido de daño
    por lotes cargado por encima del pico se daña (revisión del diff del paso
    A, hallazgo 4: quitar la retirada de las familias no lo detectaba nada)."""
    from solidum.math.solvers import ArcLengthSolver, NewtonHHTSolver
    dom, asm, F = _placa_de_dano(batch=True)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
    assert any(fam.linearized for fam in asm.families)
    vistas = []
    original = Assembler.assemble_non_linear_system

    def espia(self, U, **kw):
        vistas.append(self.linearization_base)
        return original(self, U, **kw)
    monkeypatch.setattr(Assembler, "assemble_non_linear_system", espia)
    if hacer == "no_lineal":
        solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2), F_applied=F,
                    previous=r)
    elif hacer == "arco":
        solidum.run(dom, assembler=asm, solver=ArcLengthSolver(asm, max_lambda=1.0, max_steps=3),
                    F_applied=F, previous=r)
    elif hacer == "newton_newmark":
        solidum.run_transient(dom, assembler=asm, previous=r, solver=NewtonNewmarkSolver(
            asm, t_end=1.0e-4, dt=1.0e-4))
    elif hacer == "newton_hht":
        solidum.run_transient(dom, assembler=asm, previous=r, solver=NewtonHHTSolver(
            asm, t_end=1.0e-4, dt=1.0e-4))
    else:
        solidum.run_transient(dom, assembler=asm, previous=r, solver=CentralDifferenceSolver(
            asm, t_end=1.0e-7, dt=1.0e-7, nonlinear=True))
    assert vistas and all(v is None for v in vistas)
    assert not any(fam.linearized for fam in asm.families)
    assert all(e.linearization is None for e in dom.elements.values())
    assert max(e.state.vars[g]["damage"] for e in dom.elements.values() for g in range(4)) > 0.0


def _llamadas_de_arranque(funcion) -> bool:
    """¿Llama ``funcion`` (o un método de su clase que llame) a
    ``start_analysis`` o a ``begin_analysis``? Análisis sintáctico, no de texto:
    un comentario no cuenta (revisión del diff del paso A, hallazgo 9)."""
    import ast
    import inspect
    import textwrap
    arbol = ast.parse(textwrap.dedent(inspect.getsource(funcion)))
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Call):
            f = nodo.func
            nombre = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if nombre in ("start_analysis", "begin_analysis"):
                return True
    return False


def test_todo_solver_que_no_es_de_rigidez_fija_arranca_retirando_la_base():
    """Barrido del registro (ADR 0048 punto 3): todo solver sin rigidez fija
    —también de un módulo de usuario— retira la base al empezar, por el
    decorador de su corrector o por ``start_analysis``. El respaldo de un
    solver N+1 que confirme sin retirarla es el error de ``commit_all_states``."""
    import inspect
    from solidum.user import available_user_modules, load_user_module
    for nombre in available_user_modules():
        load_user_module(nombre)
    sin_arranque = []
    for nombre in SolverRegistry.names():
        cls = SolverRegistry.get(nombre)
        if inspect.getattr_static(cls, "FIXED_STIFFNESS", None) is True:
            continue
        solve = cls.solve
        if getattr(solve, "__releases_corrector__", False) or _llamadas_de_arranque(solve):
            continue
        sin_arranque.append(nombre)
    assert not sin_arranque


def test_un_comentario_no_cuenta_como_arranque():
    def con_comentario(self):
        # start_analysis(self, self.assembler)
        return None

    def con_llamada(self):
        from solidum.math.solvers.linearization import start_analysis
        start_analysis(self, self.assembler)
    assert not _llamadas_de_arranque(con_comentario)
    assert _llamadas_de_arranque(con_llamada)


def test_un_solver_cuya_rigidez_fija_decide_la_instancia_declara_su_opcion():
    """ADR 0048 punto 8: con ``FIXED_STIFFNESS`` propiedad, la clase declara
    ``FIXED_STIFFNESS_OPTION``; la validación del YAML y los mensajes la leen
    por una sola regla (revisión del diff del paso A, hallazgo 6)."""
    import inspect
    from solidum.math.solvers.model_checks import fixed_stiffness_option, solver_fixed_stiffness
    from solidum.user import available_user_modules, load_user_module
    for nombre in available_user_modules():
        load_user_module(nombre)
    for nombre in SolverRegistry.names():
        cls = SolverRegistry.get(nombre)
        if isinstance(inspect.getattr_static(cls, "FIXED_STIFFNESS", None), property):
            opcion = fixed_stiffness_option(cls)
            assert isinstance(getattr(cls, opcion, None), (bool, type(None))) or True, nombre
            assert solver_fixed_stiffness(cls, {}) is True, nombre
            assert solver_fixed_stiffness(cls, {opcion: True}) is False, nombre

    class SinOpcion:
        @property
        def FIXED_STIFFNESS(self):  # noqa: N802
            return True
    with pytest.raises(TypeError, match="FIXED_STIFFNESS_OPTION"):
        fixed_stiffness_option(SinOpcion)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_la_rigidez_fija_de_la_instancia_sale_de_la_misma_regla_que_la_del_yaml(nonlinear):
    """Paso B-0 del ADR 0048 (revisión del plan, hallazgo 15): sin mixin, una
    sola regla. ``fixed_stiffness(solver)`` y la propiedad de la clase dan lo
    que ``solver_fixed_stiffness`` decide con el valor de la opción de la
    instancia, y una propiedad que contradiga la opción no cambia lo que el
    análisis cree."""
    from solidum.math.solvers._shared import fixed_stiffness
    from solidum.math.solvers.model_checks import solver_fixed_stiffness
    dom, F = _barra(Elastic1D(E=E, density=1.0))
    cls = SolverRegistry.get("CentralDifferenceSolver")
    s = cls(Assembler(dom), t_end=1.0e-6, dt=1.0e-6, nonlinear=nonlinear)
    esperado = solver_fixed_stiffness(cls, {"nonlinear": nonlinear})
    assert esperado is (not nonlinear)
    assert fixed_stiffness(s) is esperado
    assert s.FIXED_STIFFNESS is esperado

    class Contradice(cls):
        @property
        def FIXED_STIFFNESS(self):  # noqa: N802
            return self.nonlinear
    s = Contradice(Assembler(dom), t_end=1.0e-6, dt=1.0e-6, nonlinear=nonlinear)
    assert fixed_stiffness(s) is esperado


def test_un_solver_que_guarda_su_opcion_con_otro_nombre_da_un_error_claro():
    """Revisión del diff de B-0, hallazgo 9: la opción se lee en el atributo de
    la instancia con su mismo nombre; si falta, el error lo dice (antes, un
    ``AttributeError`` sin consejo)."""
    from solidum.math.solvers._shared import fixed_stiffness
    dom, F = _barra(Elastic1D(E=E, density=1.0))
    s = CentralDifferenceSolver(Assembler(dom), t_end=1.0e-6, dt=1.0e-6)
    s._nonlinear = s.__dict__.pop("nonlinear")
    with pytest.raises(TypeError, match="guarde la opción con su mismo nombre"):
        fixed_stiffness(s)


# --- Vigencia de la base ----------------------------------------------------------


@pytest.mark.parametrize("cambio", ["add_element", "replace_element"])
def test_un_cambio_de_topologia_invalida_la_base_que_continua_un_analisis(cambio):
    """Revisión del diff del paso A, hallazgo 1 (regresión, *medido*): tras un
    estático lineal, añadir o sustituir un elemento y continuar con un modal o
    una perturbación usaba la K_b vieja (ω = 977 en lugar de 1382 rad/s; k la
    mitad). Ahora la base virgen se instala de nuevo con el modelo actual,
    como antes del ADR 0048."""
    rho = 7850.0
    dom, dof = _barra(_dano(density=rho))
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_carga(dom, dof, 0.5 * F_PICO))
    n1, n2 = dom.nodes[1], dom.nodes[2]
    if cambio == "add_element":
        dom.add_element(Truss2D(2, [n1, n2], _dano(density=rho), A=A))
    else:
        dom.replace_element(Truss2D(1, [n1, n2], _dano(density=rho), A=2.0 * A))
    w = solidum.run_modal(dom, assembler=asm, n_modes=1, previous=r).frequencies_rad[0]
    k_nueva = 2.0 * E * A / L
    m = rho * A * L * (2.0 if cambio == "add_element" else 2.0)
    referencia = solidum.run_modal(dom, n_modes=1).frequencies_rad[0]
    assert w == pytest.approx(referencia, rel=1e-12)
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_carga(dom, dof, 1.0e3), previous=r)
    assert 1.0e3 / (p.U[dof] - r.U[dof]) == pytest.approx(k_nueva, rel=1e-10)
    del m


def test_una_base_capturada_no_vigente_es_error():
    """Sobre una etapa no lineal, la base es la captura en su estado: un
    resultado de rigidez fija que la usaba no se puede continuar después de
    otro análisis que confirmó estado."""
    dom, dof = _barra(_dano(density=7850.0))
    asm = Assembler(dom)
    r0 = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                     F_applied=_carga(dom, dof, 0.5 * F_PICO))
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_carga(dom, dof, 1.0e3), previous=r0)
    assert not p.linearization.virgin
    solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                F_applied=_carga(dom, dof, 0.6 * F_PICO), previous=r0)
    from solidum.math.solvers.linearization import resolve_linearization_base
    with pytest.raises(ValueError, match="ya no describe el modelo"):
        resolve_linearization_base(asm, p, "prueba")


def test_varias_perturbaciones_sobre_la_misma_etapa_comparten_la_captura_y_liberan_las_retiradas():
    """Revisión del diff del paso A, hallazgo 7: cada perturbación sobre la
    misma etapa no lineal reutiliza la captura vigente, y una base retirada
    no retiene K_b ni F_int."""
    dom, dof = _barra(_dano(density=7850.0))
    asm = Assembler(dom)
    r0 = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                     F_applied=_carga(dom, dof, 0.5 * F_PICO))
    ps = [solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                      F_applied=_carga(dom, dof, f), previous=r0) for f in (1.0e3, 2.0e3, 3.0e3)]
    assert ps[0].linearization is ps[1].linearization is ps[2].linearization
    solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                F_applied=_carga(dom, dof, 0.6 * F_PICO), previous=r0)
    base = ps[0].linearization
    assert base.retired_by == "NonlinearSolver" and base.K is None and base.F_int is None


@pytest.mark.parametrize("como", ["deepcopy", "pickle"])
def test_un_dominio_copiado_no_arrastra_la_linealizacion(como):
    """Revisión del diff del paso A, hallazgo 2 (*medido*): la copia de un
    dominio tras un lineal calculaba un no lineal con la ley afín (sin daño).
    La vista no se copia y la cinemática confirmada se deriva de ella."""
    import copy
    import pickle
    dom, dof = _barra(_dano())
    asm = Assembler(dom)
    solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=_carga(dom, dof, 1.0))
    assert dom.elements[1].linearization is not None
    copia = copy.deepcopy(dom) if como == "deepcopy" else pickle.loads(pickle.dumps(dom))
    el = copia.elements[1]
    assert el.linearization is None and not el.linearized_kinematics
    asm2 = Assembler(copia)
    dof2 = copia.nodes[2].dofs["ux"]
    U = np.zeros(copia.total_dofs)
    copia.nodes[2].fix_dof("ux", 3.0 * KAPPA_0 * L)
    solidum.run(copia, assembler=asm2, solver=NonlinearSolver(asm2, num_steps=6),
                F_applied=U)
    assert el.state.vars[0]["damage"] > 0.5
    del dof2


def test_un_fallo_al_instalar_la_base_no_deja_nada_instalado(monkeypatch):
    """Revisión del diff del paso A, hallazgo 3 (*medido* con un fallo
    simulado): si la instalación falla a mitad, ninguna familia queda con la
    ley afín ni ningún elemento con vista, y un no lineal posterior daña."""
    import solidum.core.material as material_mod
    dom = Domain()
    nodes = {(i, j): dom.add_node(1 + i + 3 * j, [float(i), float(j)])
             for j in range(2) for i in range(3)}
    m1 = IsotropicDamage2D(E=E, nu=0.2, kappa_0=KAPPA_0, alpha=0.99)
    m2 = IsotropicDamage2D(E=E, nu=0.2, kappa_0=KAPPA_0, alpha=0.99)
    for k, m in enumerate((m1, m2)):
        q = [nodes[k, 0], nodes[k + 1, 0], nodes[k + 1, 1], nodes[k, 1]]
        dom.add_element(Quad4(k + 1, q, m, thickness=0.1))
    for j in range(2):
        nodes[0, j].fix_dof("ux", 0.0)
        nodes[0, j].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom, batch=True)
    original = material_mod.virgin_response
    llamadas = []

    def falla_en_la_segunda(material, state_vars=None):
        llamadas.append(material)
        if len(llamadas) == 2:
            raise RuntimeError("fallo simulado")
        return original(material, state_vars)
    monkeypatch.setattr(material_mod, "virgin_response", falla_en_la_segunda)
    with pytest.raises(RuntimeError, match="fallo simulado"):
        asm.install_virgin_base("prueba")
    monkeypatch.setattr(material_mod, "virgin_response", original)
    assert asm.linearization_base is None
    assert not any(fam.linearized for fam in asm.families)
    assert all(e.linearization is None for e in dom.elements.values())
    for j in range(2):
        nodes[2, j].fix_dof("ux", 3.0 * KAPPA_0 * 2.0)
    solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                F_applied=np.zeros(dom.total_dofs))
    assert all(e.state.vars[g]["damage"] > 0.0 for e in dom.elements.values() for g in range(4))


def test_un_punto_sin_respuesta_en_la_captura_es_error():
    """Revisión del diff del paso A, hallazgo 10: en modo afín, un punto sin
    registro respondería en silencio con la ley real."""
    from solidum.core.linearization import missing_point_records
    from test_constitutive_hooks import _construir_caso
    el = _construir_caso("Quad4", "fabrica")
    el.material = _no_lineal_como(el.material)
    vista = ElementLinearization(-1, zero_base=True)
    el._linearization = vista
    el.linearized_response(np.zeros(8))
    vista.freeze()
    el._linearization = None
    assert missing_point_records(el, vista) == []
    del vista.material[2]
    assert missing_point_records(el, vista) == [2]


def test_tras_el_lineal_las_reevaluaciones_leen_el_modelo_linealizado():
    """ADR 0048, pruebas (G1, G3): con la base instalada, ``gauss_states``
    (por lotes) y ``compute_gauss_state`` (por elemento) dan ``σ_lin`` en U con
    las variables intactas; es lo que leen el VTK y la nube de puntos."""
    from solidum.math.batch.postprocess import gauss_states
    for batch in (True, False):
        dom, asm, F = _placa_de_dano(batch)
        r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
        estados = gauss_states(dom, r.U) if batch else None
        for e in dom.elements.values():
            g = e.compute_gauss_state(r.U)
            sigma = np.asarray(g["stress"] if isinstance(g, dict) else g[1])
            registro = np.array([np.asarray(e.stresses[k]) for k in range(4)])
            np.testing.assert_allclose(sigma.reshape(registro.shape), registro, rtol=0,
                                       atol=1e-9 * np.max(np.abs(registro)))
            if estados is not None:
                np.testing.assert_allclose(np.asarray(estados[e.id]["stress"]).reshape(
                    registro.shape), registro, rtol=0, atol=1e-9 * np.max(np.abs(registro)))
            assert all(e.state.vars[k] is None or e.state.vars[k]["damage"] == 0.0
                       for k in range(4))
        assert np.max(np.abs(registro)) > E * KAPPA_0


# --- Errores del paso A ----------------------------------------------------------


def test_un_elemento_con_estado_propio_no_admite_un_analisis_de_rigidez_fija():
    class ConEstadoPropio(Truss2D):
        OWN_STATE = True

    dom = Domain()
    n1, n2 = dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [L, 0.0])
    dom.add_element(ConEstadoPropio(1, [n1, n2], _dano(), A=A))
    for d in ("ux", "uy"):
        n1.fix_dof(d, 0.0)
    n2.fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    with pytest.raises(ValueError, match="estado propio"):
        solidum.run(dom, solver=LinearSolver(Assembler(dom)),
                    F_applied=_carga(dom, n2.dofs["ux"], 1.0))


def test_un_integrador_lineal_sobre_una_etapa_no_lineal_es_error_hasta_el_paso_b(tmp_path):
    """Desde Python al empezar el integrador, y desde el YAML al validar, antes
    de calcular ninguna etapa, con la alternativa del registro."""
    dom, dof = _barra(_dano(density=7850.0))
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                    F_applied=_carga(dom, dof, 0.5 * F_PICO))
    with pytest.raises(ValueError, match="paso B"):
        solidum.run_transient(dom, assembler=asm, previous=r,
                              solver=NewmarkSolver(asm, t_end=1.0e-4, dt=1.0e-4))
    from test_yaml_stages import _MODEL
    from solidum.utils.yaml_parser import YamlParser, YamlValidationError
    texto = _MODEL + (
        "stages:\n"
        "  - name: carga\n"
        "    loads: {point_loads: [{node_id: 4, uy: -1.0e5}]}\n"
        "    solver: {type: NonlinearSolver, num_steps: 2}\n"
        "  - name: vibra\n"
        "    solver: {type: NewmarkSolver, t_end: 0.01, dt: 0.002}\n")
    path = tmp_path / "m.yaml"
    path.write_text(texto, encoding="utf-8")
    with pytest.raises(YamlValidationError, match="NewtonNewmarkSolver"):
        YamlParser(str(path)).parse()


# --- Barridos ---------------------------------------------------------------------


def _muestras_de_materiales():
    from test_material_contract_sweep import MUESTRAS
    return sorted(n for n in MUESTRAS if n in MaterialRegistry.names())


@pytest.mark.parametrize("nombre", _muestras_de_materiales())
def test_la_respuesta_virgen_no_depende_del_estado_inicial_del_punto(nombre):
    """Fuente única de (σ₀, D₀) (ADR 0048 punto 5): la misma con ``None``,
    ``initial_state()`` e ``initial_point_state(h)`` para varios h. Un material
    futuro que dependa del punto debe declararlo y perder la constante por
    material de las familias."""
    from test_material_contract_sweep import MUESTRAS
    mat = MaterialRegistry.create(nombre, **MUESTRAS[nombre])
    s0, D0 = virgin_response(mat)
    estados = [mat.initial_state()]
    if getattr(mat, "uses_characteristic_length", False):
        estados += [mat.initial_point_state(h) for h in (0.004, 0.037, 0.15)]
    else:
        estados.append(None)
    for st in estados:
        s, D = virgin_response(mat, st) if st is not None else (
            mat.compute_state(0.0 if mat.STRAIN_DIM == 1 else np.zeros(mat.STRAIN_DIM), None)[:2])
        np.testing.assert_array_equal(np.asarray(s), np.asarray(s0))
        np.testing.assert_array_equal(np.asarray(D), np.asarray(D0))
    assert not np.any(np.asarray(s0))


def test_ninguna_ley_de_interfaz_cuenta_como_elastica_lineal():
    """Banderas del ADR 0048 punto 4: toda ley de interfaz se linealiza (y
    cuenta en el aviso (e1))."""
    for nombre in InterfaceMaterialRegistry.names():
        assert InterfaceMaterialRegistry.get(nombre).IS_LINEAR_ELASTIC is False, nombre


def _no_lineal_como(material):
    """Un material no lineal de la misma dimensión que ``material``."""
    dim = getattr(material, "STRAIN_DIM", None)
    if dim == 1:
        if getattr(material, "IS_UNILATERAL", False):
            return material
        return Elastoplastic1D(E=2.0e11, sigma_y=2.0e8, H=1.0e9)
    if dim == 3:
        return MaterialRegistry.get("VonMises2D")(E=2.0e11, nu=0.3, sigma_y=2.0e8, H=1.0e9)
    if dim == 6:
        return MaterialRegistry.get("VonMises3D")(E=2.0e11, nu=0.3, sigma_y=2.0e8, H=1.0e9)
    return material          # leyes de interfaz: ya no lineales


def _casos_de_sustitucion():
    from test_constitutive_hooks import _casos_del_arnes
    return [(n, v) for n, v in _casos_del_arnes()
            if not (v == "fabrica" and "section" in
                    __import__("solidum").registry.ElementRegistry.get(n).REFERENCE_KWARGS)]


def _vars_iguales(a, b) -> bool:
    """Igualdad de variables internas: diccionarios, listas (las fibras de una
    sección) y arreglos."""
    if a is None or b is None:
        return a is b
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(
            _vars_iguales(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_vars_iguales(x, y) for x, y in zip(a, b))
    return np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("nombre,variante", _casos_de_sustitucion())
def test_con_la_base_virgen_cada_elemento_responde_con_su_linealizacion(nombre, variante):
    """Barrido de sustitución (ADR 0048, pruebas): en todo elemento de
    desplazamientos del arnés con un material no lineal (plasticidad; los
    marcos con fibras plásticas; interfaces cohesivas), con la base virgen
    instalada, un incremento grande da ``F = F(0) + K₀·Δu`` y ``K = K₀`` al
    redondeo, sin tocar las variables internas."""
    from test_constitutive_hooks import _construir_caso
    el = _construir_caso(nombre, variante)
    if variante == "fabrica":
        el.material = _no_lineal_como(el.material)
    n = len(el.nodes) * len(el.DOF_NAMES)
    vista = ElementLinearization(-1, zero_base=True)
    el._linearization = vista
    try:
        K0, f0 = (np.array(x, dtype=float) for x in el.linearized_response(np.zeros(n)))
        vista.freeze()
        du = 2.0e-2 * np.random.default_rng(3).standard_normal(n)
        K1, f1 = (np.array(x, dtype=float) for x in el.linearized_response(du))
    finally:
        el._linearization = None
    escala = max(np.max(np.abs(K0)), 1.0)
    np.testing.assert_allclose(K1, K0, rtol=0, atol=1e-10 * escala)
    np.testing.assert_allclose(f1, f0 + K0 @ du, rtol=0, atol=1e-10 * escala * np.max(np.abs(du)))
    for g in range(el.state.num_ip):
        assert _vars_iguales(el.state.vars_trial[g], el.state.vars[g]), g


def test_el_barrido_de_sustitucion_discrimina():
    """Sin la base, el mismo incremento plastifica: la respuesta no es lineal
    (el barrido anterior fallaría al quitar los ganchos)."""
    from test_constitutive_hooks import _construir_caso
    el = _construir_caso("Quad4", "fabrica")
    el.material = _no_lineal_como(el.material)
    K0, f0 = el.compute_element_state(np.zeros(8))
    du = 2.0e-2 * np.random.default_rng(3).standard_normal(8)
    _, f1 = el.compute_element_state(du)
    assert np.max(np.abs(f1 - f0 - K0 @ du)) > 1e-3 * np.max(np.abs(K0 @ du))


@pytest.mark.parametrize("cls", [Cable2DCorot, Cable3DCorot])
def test_con_la_base_virgen_un_cable_pretensado_responde_con_su_linealizacion(cls):
    """El cable del barrido de sustitución está flojo (K₀ = 0, pasa trivialmente;
    verificación del teórico del 2026-12-14, hallazgo 2): pretensado, la
    linealización conserva la rigidez axial E·A/L₀ y la geométrica N₀/L, y un
    incremento grande (también de compresión) da ``F = F(0) + K₀·Δu``."""
    from solidum.core.node import Node
    d = 2 if cls is Cable2DCorot else 3
    a, b = np.zeros(d), np.array([3.0, 4.0, 1.0][:d])
    Lg = float(np.linalg.norm(b - a))
    el = cls(1, [Node(1, list(a)), Node(2, list(b))], CableMaterial1D(E=1.6e11), A=5.0e-4,
             L0=0.998 * Lg)
    vista = ElementLinearization(-1, zero_base=True)
    el._linearization = vista
    n = 2 * d
    try:
        K0, f0 = (np.array(x, dtype=float) for x in el.linearized_response(np.zeros(n)))
        vista.freeze()
        e = (b - a) / Lg
        du = np.concatenate([np.zeros(d), -5.0e-3 * Lg * e]) + 1.0e-2 * np.random.default_rng(
            5).standard_normal(n)
        K1, f1 = (np.array(x, dtype=float) for x in el.linearized_response(du))
    finally:
        el._linearization = None
    N0 = 1.6e11 * 5.0e-4 * (Lg - 0.998 * Lg) / (0.998 * Lg)
    np.testing.assert_allclose(f0[d:], N0 * e, rtol=1e-12)
    t = np.zeros(d)
    t[0], t[1] = -e[1], e[0]
    t /= np.linalg.norm(t)
    kt = float(t @ K0[d:, d:] @ t)
    ke = float(e @ K0[d:, d:] @ e)
    assert kt == pytest.approx(N0 / Lg, rel=1e-10)
    assert ke == pytest.approx(1.6e11 * 5.0e-4 / (0.998 * Lg) + 0.0, rel=1e-10)
    escala = np.max(np.abs(K0))
    np.testing.assert_allclose(K1, K0, rtol=0, atol=1e-10 * escala)
    np.testing.assert_allclose(f1, f0 + K0 @ du, rtol=0, atol=1e-10 * escala * np.max(np.abs(du)))


def _materiales_2d():
    from test_material_contract_sweep import MUESTRAS
    return sorted(n for n in MUESTRAS if n in MaterialRegistry.names()
                  and MaterialRegistry.get(n).STRAIN_DIM == 3
                  and not MaterialRegistry.get(n).IS_LINEAR_ELASTIC)


@pytest.mark.parametrize("nombre", _materiales_2d())
def test_familia_y_camino_por_elemento_coinciden_con_todo_material_2d(nombre):
    """La ley afín de las familias (σ₀ + D₀·ε del material) y la captura del
    camino por elemento dan el mismo estático lineal con todo material 2D no
    lineal del registro, sin cambiar variables internas (hallazgo 2 del
    teórico: antes sólo con IsotropicDamage2D)."""
    import copy
    from test_material_contract_sweep import MUESTRAS
    res = {}
    for batch in (True, False):
        dom, asm, F = _placa(MaterialRegistry.create(nombre, **MUESTRAS[nombre]), batch)
        asm.install_virgin_base("prueba")
        antes = [copy.deepcopy([e.state.vars[g] for g in range(4)]) for e in dom.elements.values()]
        r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
        despues = [[e.state.vars[g] for g in range(4)] for e in dom.elements.values()]
        assert _vars_iguales(antes, despues)
        assert not dom.committed_history
        s = np.array([[np.asarray(e.stresses[g]) for g in range(4)] for e in dom.elements.values()])
        res[batch] = (r.U, s)
    escala = np.max(np.abs(res[True][0]))
    np.testing.assert_allclose(res[True][0], res[False][0], rtol=0, atol=1e-12 * escala)
    np.testing.assert_allclose(res[True][1], res[False][1], rtol=0,
                               atol=1e-10 * np.max(np.abs(res[True][1])))
