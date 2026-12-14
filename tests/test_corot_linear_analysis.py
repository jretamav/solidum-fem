"""Análisis lineal con elementos corrotacionales (decisión del usuario del
2026-11-30, spec ``Quad4TL`` Q4; ADR 0046 punto 10).

En un análisis lineal cada corrotacional se comporta como su linealización en
``u = 0``: con desplazamientos grandes da lo mismo que su versión de
cinemática lineal (desplazamientos, reacciones, fuerzas internas y energía), y
un análisis no lineal posterior vuelve a la cinemática corrotacional.
"""
import logging

import numpy as np
import pytest

import solidum
from solidum.core.domain import Domain
from solidum.elements.cable import Cable2DCorot, Cable3DCorot
from solidum.elements.frame.euler import Frame2DEuler
from solidum.elements.frame.euler_corot import Frame2DEulerCorot
from solidum.elements.truss import Truss2D, Truss2DCorot, Truss3D, Truss3DCorot
from solidum.materials.elastic import Elastic1D
from solidum.math.assembly import Assembler
from solidum.math.solvers.linear import LinearSolver
from solidum.math.solvers.nonlinear import NonlinearSolver

E, A, I = 2.0e11, 3.0e-3, 4.0e-5


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _truss(cls, dim):
    """Armadura de dos barras con carga grande en el nudo libre."""
    dom = Domain()
    pts = ([[0, 0], [4, 0], [2, 1.5]] if dim == 2 else [[0, 0, 0], [4, 0, 0.5], [2, 1.5, 0.3]])
    n = [dom.add_node(i + 1, list(map(float, p))) for i, p in enumerate(pts)]
    mat = Elastic1D(E=E)
    dom.add_element(cls(1, [n[0], n[2]], mat, A=A))
    dom.add_element(cls(2, [n[1], n[2]], mat, A=A))
    names = ("ux", "uy", "uz")[:dim]
    for k in (0, 1):
        for nm in names:
            n[k].fix_dof(nm, 0.0)
    if dim == 3:
        n[2].fix_dof("uz", 0.0)
    dom.generate_equation_numbers()
    F = np.zeros(dom.total_dofs)
    F[n[2].dofs["uy"]] = -4.0e8          # desplazamiento del orden del 10 % de la luz
    return dom, F


def _frame(cls, section: bool):
    dom = Domain()
    n = [dom.add_node(i + 1, [0.0, 3.0 * i / 4]) for i in range(5)]
    for k in range(4):
        if section:
            from solidum.sections.fiber import FiberSection, RectangularPatch
            sec = FiberSection(patches=[RectangularPatch(Elastic1D(E=E), y=(-0.1, 0.1),
                                                         z=(-0.075, 0.075), ny=10, nz=1)])
            el = cls(k + 1, [n[k], n[k + 1]], section=sec)
        else:
            el = cls(k + 1, [n[k], n[k + 1]], Elastic1D(E=E), A=A, I=I)
        dom.add_element(el)
    for nm in ("ux", "uy", "rz"):
        n[0].fix_dof(nm, 0.0)
    dom.generate_equation_numbers()
    F = np.zeros(dom.total_dofs)
    F[n[-1].dofs["ux"]] = 1.2e6
    F[n[-1].dofs["uy"]] = -3.0e6
    return dom, F


def _linear(dom, F):
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
    forces = {eid: {c: np.asarray(v) for c, v in ef.components.items()}
              for eid, ef in r.element_forces.items()}
    # Energía almacenada de los que la entregan (los corrotacionales).
    stored = [el.stored_energy(r.U) for el in dom.elements.values()]
    energy = None if any(e is None for e in stored) else sum(stored)
    return r, forces, energy


def _assert_same(a, b):
    (ra, fa, ea), (rb, fb, eb) = a, b
    scale = np.max(np.abs(rb.U))
    np.testing.assert_allclose(ra.U, rb.U, rtol=0, atol=1e-10 * scale)
    np.testing.assert_allclose(ra.R, rb.R, rtol=0, atol=1e-10 * np.max(np.abs(rb.R)))
    for eid in fb:
        for comp, v in fb[eid].items():
            np.testing.assert_allclose(fa[eid][comp], v, rtol=0,
                                       atol=1e-10 * max(np.max(np.abs(v)), 1.0))


@pytest.mark.parametrize("corot,linear,dim", [(Truss2DCorot, Truss2D, 2), (Truss3DCorot, Truss3D, 3)])
def test_armadura_corrotacional_en_analisis_lineal_es_la_lineal(corot, linear, dim):
    a = _linear(*_truss(corot, dim))
    b = _linear(*_truss(linear, dim))
    assert np.max(np.abs(b[0].U)) > 0.05
    _assert_same(a, b)
    # Energía: la del elemento lineal es ½·u·f_int, y el balance es exacto.
    assert a[2] == pytest.approx(0.5 * float(b[0].U @ b[0].F_applied), rel=1e-10)


@pytest.mark.parametrize("section", [False, True])
def test_marco_corrotacional_en_analisis_lineal_es_el_lineal(section):
    a = _linear(*_frame(Frame2DEulerCorot, section))
    b = _linear(*_frame(Frame2DEuler, section))
    assert np.max(np.abs(b[0].U)) > 0.1
    _assert_same(a, b)
    assert a[2] == pytest.approx(0.5 * float(b[0].U @ b[0].F_applied), rel=1e-10)


@pytest.mark.parametrize("cls,dim", [(Cable2DCorot, 2), (Cable3DCorot, 3)])
@pytest.mark.parametrize("L0_factor", [0.998, 0.995])      # pretensado (flojo: sin rigidez en u = 0)
def test_cable_en_analisis_lineal_es_la_linealizacion_en_u_cero(cls, dim, L0_factor):
    """``F_int(U) = f(0) + K₀·U`` (con la rigidez geométrica de la pretensión):
    el análisis lineal queda en equilibrio exacto."""
    from solidum.materials.cable_1d import CableMaterial1D
    dom = Domain()
    # Cuerda recta pretensada: la pretensión se equilibra en el nudo central.
    pts = ([[0, 0], [5, 0], [2.5, 0]] if dim == 2 else [[0, 0, 0], [5, 0, 0], [2.5, 0, 0]])
    n = [dom.add_node(i + 1, list(map(float, p))) for i, p in enumerate(pts)]
    mat = CableMaterial1D(E=E)
    for eid, (a, b) in enumerate(((0, 2), (1, 2)), start=1):
        L = float(np.linalg.norm(np.subtract(pts[b], pts[a])))
        dom.add_element(cls(eid, [n[a], n[b]], mat, A=A, L0=L0_factor * L))
    names = ("ux", "uy", "uz")[:dim]
    for k in (0, 1):
        for nm in names:
            n[k].fix_dof(nm, 0.0)
    if dim == 3:
        n[2].fix_dof("uz", 0.0)
    dom.generate_equation_numbers()
    F = np.zeros(dom.total_dofs)
    F[n[2].dofs["uy"]] = -2.0e5
    asm = Assembler(dom)
    asm.assemble_system()
    K0 = asm.K_global.toarray()
    F0 = asm.assemble_non_linear_system(np.zeros(dom.total_dofs))[1]
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
    F_int = asm.internal_forces_at(r.U, linearized=True)
    np.testing.assert_allclose(F_int, F0 + K0 @ r.U, rtol=0, atol=1e-9 * np.max(np.abs(F_int)))
    free = [n[2].dofs[nm] for nm in names[:2]]
    assert np.max(np.abs(F_int[free] - F[free])) <= 1e-9 * np.max(np.abs(F))


def test_un_analisis_no_lineal_despues_de_uno_lineal_vuelve_a_la_cinematica_corrotacional():
    dom, F = _frame(Frame2DEulerCorot, False)
    asm = Assembler(dom)
    solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
    assert all(el.linearized_kinematics for el in dom.elements.values())
    r1 = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4), F_applied=F)
    assert not any(el.linearized_kinematics for el in dom.elements.values())
    dom2, F2 = _frame(Frame2DEulerCorot, False)
    asm2 = Assembler(dom2)
    r2 = solidum.run(dom2, assembler=asm2, solver=NonlinearSolver(asm2, num_steps=4), F_applied=F2)
    np.testing.assert_allclose(r1.U, r2.U, rtol=0, atol=1e-10 * np.max(np.abs(r2.U)))


def _single(cls, u_e):
    dom = Domain()
    a, b = dom.add_node(1, [0.3, 0.2]), dom.add_node(2, [3.1, 1.4])
    kw = {"A": A, "I": I} if "Frame" in cls.__name__ else {"A": A}
    el = cls(1, [a, b], Elastic1D(E=E), **kw)
    dom.add_element(el)
    dom.generate_equation_numbers()
    return el


@pytest.mark.parametrize("cls", [Truss2DCorot, Frame2DEulerCorot])
def test_rigidez_linealizada_sin_fuerzas_iniciales_es_K0(cls):
    """Hallazgo 3 del teórico: en modo linealizado K = K_M + K_σ(q₀), aun
    con desplazamientos grandes; sin fuerzas iniciales, K₀."""
    n = 6 if "Frame" in cls.__name__ else 4
    u = np.random.default_rng(3).normal(scale=0.3, size=n)
    el = _single(cls, u)
    K0 = el.compute_global_stiffness()
    K_lin, _ = el.compute_linearized_state(u)
    np.testing.assert_allclose(K_lin, K0, rtol=0, atol=1e-12 * np.max(np.abs(K0)))


def test_marco_linealizado_no_envuelve_el_giro():
    """Hallazgo 5 del teórico: θ̄ = θ − α sin reducir a (−π, π]."""
    u = np.array([0.0, 0.0, 3.3, 0.01, 0.02, -2.9])
    el = _single(Frame2DEulerCorot, u)
    lin = _single(Frame2DEuler, u)
    _, f = el.compute_linearized_state(u)
    _, f_ref = lin.compute_element_state(u)
    np.testing.assert_allclose(f, f_ref, rtol=0, atol=1e-10 * np.max(np.abs(f_ref)))


@pytest.mark.parametrize("cls", [Cable2DCorot, Cable3DCorot])
def test_energia_del_cable_pretensado_cierra_en_analisis_lineal(cls):
    """Hallazgo 4 del teórico: con pretensión, E(U) − E(0) = ½·U·F."""
    from solidum.materials.cable_1d import CableMaterial1D
    dim = 3 if cls is Cable3DCorot else 2
    dom = Domain()
    pts = [[0, 0, 0][:dim], [5, 0, 0][:dim], [2.5, 0, 0][:dim]]
    n = [dom.add_node(i + 1, list(map(float, p))) for i, p in enumerate(pts)]
    for eid, (a, b) in enumerate(((0, 2), (1, 2)), start=1):
        dom.add_element(cls(eid, [n[a], n[b]], CableMaterial1D(E=E), A=A, L0=0.998 * 2.5))
    for k in (0, 1):
        for nm in ("ux", "uy", "uz")[:dim]:
            n[k].fix_dof(nm, 0.0)
    if dim == 3:
        n[2].fix_dof("uz", 0.0)
    dom.generate_equation_numbers()
    F = np.zeros(dom.total_dofs)
    F[n[2].dofs["ux"]] = 3.0e4
    F[n[2].dofs["uy"]] = -2.0e5
    r = solidum.run(dom, solver=LinearSolver(Assembler(dom)), F_applied=F)
    eps0 = (2.5 - 0.998 * 2.5) / (0.998 * 2.5)
    E0 = 2 * 0.5 * E * eps0 ** 2 * A * 0.998 * 2.5
    E_U = sum(el.stored_energy(r.U) for el in dom.elements.values())
    assert E_U - E0 == pytest.approx(0.5 * float(r.U @ F), rel=1e-9)


def test_perturbacion_sobre_un_analisis_lineal_es_superponible():
    """Hallazgo 6 del teórico: lineal(F₁) + perturbación(F₂) = lineal(F₁ + F₂)
    con corrotacionales (la perturbación sigue la cinemática de la base)."""
    dom, F = _truss(Truss2DCorot, 2)
    F1, F2 = 0.6 * F, 0.4 * F
    F2[dom.nodes[3].dofs["ux"]] = 1.0e8
    asm = Assembler(dom)
    r1 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F1)
    r2 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F2, previous=r1)
    dom_b, _ = _truss(Truss2DCorot, 2)
    rb = solidum.run(dom_b, solver=LinearSolver(Assembler(dom_b)), F_applied=F1 + F2)
    np.testing.assert_allclose(r2.U, rb.U, rtol=0, atol=1e-10 * np.max(np.abs(rb.U)))
    for eid in rb.element_forces:
        np.testing.assert_allclose(r2.element_forces[eid].components["N"],
                                   rb.element_forces[eid].components["N"], rtol=1e-10)


@pytest.mark.parametrize("cls", [Cable2DCorot, Cable3DCorot])
def test_analisis_lineal_con_fuerzas_iniciales_no_equilibradas(cls):
    """Q12 (decisión del usuario del 2026-11-30, opción 1): el análisis lineal
    resuelve K₀·U = F − F_int(0). Cables pretensados en V: la pretensión tira
    del nudo hacia arriba unas 50 veces más que la carga hacia abajo, así que
    el nudo sube; el equilibrio en el nudo libre y el global son exactos."""
    from solidum.materials.cable_1d import CableMaterial1D
    dim = 3 if cls is Cable3DCorot else 2
    dom = Domain()
    pts = [[0, 0, 0][:dim], [5, 0, 0][:dim], [2.5, -1.0, 0][:dim]]
    n = [dom.add_node(i + 1, list(map(float, p))) for i, p in enumerate(pts)]
    L = float(np.hypot(2.5, 1.0))
    for eid, (a, b) in enumerate(((0, 2), (1, 2)), start=1):
        dom.add_element(cls(eid, [n[a], n[b]], CableMaterial1D(E=E), A=A, L0=0.998 * L))
    for k in (0, 1):
        for nm in ("ux", "uy", "uz")[:dim]:
            n[k].fix_dof(nm, 0.0)
    if dim == 3:
        n[2].fix_dof("uz", 0.0)
    dom.generate_equation_numbers()
    F = np.zeros(dom.total_dofs)
    F[n[2].dofs["uy"]] = -2.0e4
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
    assert r.U[n[2].dofs["uy"]] > 0.0                        # sube
    F_int = asm.internal_forces_at(r.U, linearized=True)
    free = [n[2].dofs["ux"], n[2].dofs["uy"]]
    assert np.max(np.abs(F_int[free] - F[free])) <= 1e-9 * np.max(np.abs(F_int))
    total = np.array([sum(v.get(c, 0.0) for v in r.reactions_by_node.values()) for c in ("ux", "uy")])
    np.testing.assert_allclose(total + np.array([F[n[2].dofs["ux"]], F[n[2].dofs["uy"]]]), 0.0,
                               atol=1e-9 * np.max(np.abs(F_int)))
