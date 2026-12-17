"""Salida por punto del modelo linealizado sobre una base capturada (ADR 0048,
paso C-i; plan ``informes/analisis/plan_paso_c_adr0048_2026-12-16.md`` §2.1,
§2.2 y §6).

Con una base capturada sobre una etapa no lineal y ``U`` fuera de ella, el
esfuerzo de cada punto que lee la salida (nube de puntos, sondas de la
historia, VTK, texto) es el del modelo linealizado en ``U``, calculado desde
``U`` sin tocar el estado; en ``U = u_b`` y sin base, el guardado, como antes.

- Sólidos de Lagrangiano total: medidas linealizadas (spec ``NewmarkSolver``
  §3): afines en el incremento y derivada de las medidas reales en la base.
- Barras y cables corrotacionales: ``σ_lin = σ_b + E_t,b·e_b·Δd/L₀``.
- Lectores (N3 del ADR 0048): la nube y las sondas tras una perturbación, con
  ``trial`` falso o verdadero, por familias y por elemento, también elásticos.
- Pureza del acceso, contrato (barrido) y prueba sintáctica del acceso único.
"""
import ast
import copy
import csv
import logging
import textwrap
from pathlib import Path

import meshio
import numpy as np
import pytest

import solidum
from solidum import Assembler, Domain, LinearSolver, NonlinearSolver, Quad4
from solidum.core.element import Element, converts_own_state
from solidum.core.point_quantity import has_point_stress_output
from solidum.elements.cable import Cable2DCorot, Cable3DCorot
from solidum.elements.interface._shared import LocalJumpElement
from solidum.elements.interface.interface_2d import Interface2D4
from solidum.elements.solid_3d.hex8 import Hex8
from solidum.elements.solid_tl.solid_2d import Quad4TL
from solidum.elements.solid_tl.solid_3d import Hex8TL
from solidum.elements.truss import Truss2D, Truss2DCorot, Truss3DCorot
from solidum.materials.cable_1d import CableMaterial1D
from solidum.materials.damage_tension_compression_2d import TensionCompressionDamage2D
from solidum.materials.elastic import Elastic1D
from solidum.materials.elastic_2d import Elastic2D
from solidum.materials.elastic_3d import Elastic3D
from solidum.materials.interface.cohesive_damage_mixed_mode import CohesiveDamageMixedMode
from solidum.materials.plastic_1d import Elastoplastic1D
from solidum.materials.von_mises_2d import VonMises2D
from solidum.utils.output_writer import OutputWriter
from solidum.utils.vtk_exporter import VtkExporter

PAQUETE = Path(solidum.__file__).resolve().parent


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


# --- Modelos ------------------------------------------------------------------


def _placa(material, batch=False, cls=Quad4, nx=4, ny=2, thickness=0.1):
    """Voladizo de nx×ny elementos de 2 × 0.5 m empotrado en x = 0."""
    dom = Domain()
    Lx, Ly = 2.0, 0.5
    ids = {}
    for j in range(ny + 1):
        for i in range(nx + 1):
            ids[i, j] = dom.add_node(1 + i + j * (nx + 1), [i * Lx / nx, j * Ly / ny])
    eid = 1
    for j in range(ny):
        for i in range(nx):
            nodes = [ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]]
            dom.add_element(cls(eid, nodes, material, thickness=thickness))
            eid += 1
    for j in range(ny + 1):
        ids[0, j].fix_dof("ux", 0.0)
        ids[0, j].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    tip = [ids[nx, j] for j in range(ny + 1)]
    return dom, Assembler(dom, batch=batch), tip


def _bloque(material, cls=Hex8TL, nx=3):
    """Voladizo 3D de nx×1×1 elementos de 2 × 0.5 × 0.5 m empotrado en x = 0."""
    dom = Domain()
    ids = {}
    k = 1
    for kz in range(2):
        for j in range(2):
            for i in range(nx + 1):
                ids[i, j, kz] = dom.add_node(k, [i * 2.0 / nx, 0.5 * j, 0.5 * kz])
                k += 1
    for i in range(nx):
        nodes = [ids[i, 0, 0], ids[i + 1, 0, 0], ids[i + 1, 1, 0], ids[i, 1, 0],
                 ids[i, 0, 1], ids[i + 1, 0, 1], ids[i + 1, 1, 1], ids[i, 1, 1]]
        dom.add_element(cls(i + 1, nodes, material))
    for j in range(2):
        for kz in range(2):
            for d in ("ux", "uy", "uz"):
                ids[0, j, kz].fix_dof(d, 0.0)
    dom.generate_equation_numbers()
    tip = [ids[nx, j, kz] for j in range(2) for kz in range(2)]
    return dom, Assembler(dom, batch=False), tip


def _carga(dom, items):
    F = np.zeros(dom.total_dofs)
    for node, dof, value in items:
        F[node.dofs[dof]] += value
    return F


def _punta(dom, tip, fy, fx=0.0, fz=0.0):
    items = [(nd, "uy", fy / len(tip)) for nd in tip] + [(nd, "ux", fx / len(tip)) for nd in tip]
    if fz:
        items += [(nd, "uz", fz / len(tip)) for nd in tip]
    return _carga(dom, items)


def _etapa_y_perturbacion(dom, asm, F, dF, pasos=5):
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=pasos),
                    F_applied=F)
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=dF, previous=r)
    assert p.linearization is not None and not p.linearization.virgin
    return r, p


def _tl(caso):
    """Etapa no lineal con giros grandes y perturbación sobre ella."""
    if caso == "Quad4TL_esfuerzo_plano":
        dom, asm, tip = _placa(Elastic2D(E=2.0e9, nu=0.3), cls=Quad4TL)
        r, p = _etapa_y_perturbacion(dom, asm, _punta(dom, tip, -4.0e5),
                                     _punta(dom, tip, -2.0e3, 1.5e3))
    elif caso == "Quad4TL_deformacion_plana":
        dom, asm, tip = _placa(Elastic2D(E=2.0e9, nu=0.3, hypothesis="plane_strain"),
                               cls=Quad4TL)
        r, p = _etapa_y_perturbacion(dom, asm, _punta(dom, tip, -4.0e5),
                                     _punta(dom, tip, -2.0e3, 1.5e3))
    else:
        dom, asm, tip = _bloque(Elastic3D(E=2.0e9, nu=0.3))
        r, p = _etapa_y_perturbacion(dom, asm, _punta(dom, tip, -1.0e6, fz=2.0e5),
                                     _punta(dom, tip, -5.0e3, 2.0e3, 3.0e3))
    return dom, asm, r, p


CASOS_TL = ["Quad4TL_esfuerzo_plano", "Quad4TL_deformacion_plana", "Hex8TL"]
MEDIDAS = ("stress", "pk2_stress", "strain", "green_lagrange_strain")


def _medidas_reales(el, U):
    """Medidas de la cinemática completa con el material real (sin base) en
    ``U``, en el formato de ``point_output``: Cauchy y PK2 (n, 6), Almansi y
    Green-Lagrange."""
    gs = el.compute_gauss_state(U)
    if gs["stress"].shape[1] == 3:
        n = gs["stress"].shape[0]
        cauchy = np.zeros((n, 6))
        pk2 = np.zeros((n, 6))
        cauchy[:, [0, 1, 3]] = gs["stress"]
        cauchy[:, 2] = gs["stress_zz"]
        pk2[:, [0, 1, 3]] = gs["pk2_stress"]
        pk2[:, 2] = gs["pk2_stress_zz"]
    else:
        cauchy, pk2 = gs["stress"], gs["pk2_stress"]
    return {"stress": cauchy, "pk2_stress": pk2, "strain": gs["strain"],
            "green_lagrange_strain": gs["green_lagrange_strain"]}


# --- 1. Medidas linealizadas de los sólidos TL (spec NewmarkSolver §3) --------


@pytest.mark.parametrize("caso", CASOS_TL)
def test_la_salida_tl_fuera_de_la_base_es_afin_en_el_incremento(caso):
    """total(u_b + 2Δu) − base = 2·(total(u_b + Δu) − base) en las cuatro
    medidas, y ``F`` es la de la base."""
    dom, asm, r, p = _tl(caso)
    dU = p.U - r.U
    for el in dom.elements.values():
        base = el.point_output(r.U)
        uno = el.point_output(r.U + dU)
        dos = el.point_output(r.U + 2.0 * dU)
        np.testing.assert_array_equal(uno["F"], base["F"])
        np.testing.assert_array_equal(dos["F"], base["F"])
        for k in MEDIDAS:
            d1 = uno[k] - base[k]
            assert np.max(np.abs(d1)) > 0.0, k
            np.testing.assert_allclose(dos[k] - base[k], 2.0 * d1, rtol=0,
                                       atol=1e-9 * np.max(np.abs(d1)) + 1e-12 * np.max(np.abs(base[k])))


@pytest.mark.parametrize("caso", CASOS_TL)
def test_la_salida_tl_linealizada_es_la_derivada_de_las_medidas_reales_en_la_base(caso):
    """Con un material elástico, el incremento linealizado de cada medida es la
    derivada direccional de la medida real en la base (diferencias centradas
    con la cinemática completa, en una copia del modelo sin base): Cauchy,
    PK2 (con la componente 33 en deformación plana), Almansi y
    Green-Lagrange."""
    dom, asm, r, p = _tl(caso)
    dU = p.U - r.U
    copia = copy.deepcopy(dom)
    h = 1.0e-6 * np.max(np.abs(r.U)) / np.max(np.abs(dU))
    for eid, el in dom.elements.items():
        ref = copia.elements[eid]
        assert ref.linearization is None
        base = el.point_output(r.U)
        lin = el.point_output(r.U + dU)
        mas = _medidas_reales(ref, r.U + h * dU)
        menos = _medidas_reales(ref, r.U - h * dU)
        for k in MEDIDAS:
            fd = (mas[k] - menos[k]) / (2.0 * h)
            d = lin[k] - base[k]
            np.testing.assert_allclose(d, fd, rtol=0, atol=2e-6 * np.max(np.abs(fd)), err_msg=k)


def test_con_plasticidad_el_pk2_linealizado_es_la_respuesta_afin_del_registro():
    """VonMises2D en deformación plana plastificado: ``S_lin = S_b +
    D_b·(E_lin − E_b)`` con el registro de la base y las variables internas de
    la base (Q16 (d))."""
    mat = VonMises2D(E=2.0e11, nu=0.3, sigma_y=2.0e8, H=2.0e9, hypothesis="plane_strain")
    dom, asm, tip = _placa(mat, cls=Quad4TL)
    r, p = _etapa_y_perturbacion(dom, asm, _punta(dom, tip, -1.15e6), _punta(dom, tip, -2.0e4),
                                 pasos=6)
    plasticos = 0
    for el in dom.elements.values():
        E_lin = el.point_output(p.U)["green_lagrange_strain"]
        S = el.output_point_stresses(p.U)
        for g in range(len(S)):
            x_b, y_b, D_b = el.linearization.material_record(el, g)
            np.testing.assert_allclose(S[g], y_b + D_b @ (E_lin[g] - x_b), rtol=1e-12,
                                       atol=1e-9 * np.max(np.abs(y_b)))
            plasticos += el.state.vars[g]["alpha"] > 0.0
    assert plasticos > 0


def test_un_giro_rigido_del_incremento_no_cambia_E_ni_S_y_gira_sigma():
    """``δu = W·(X + u_b)`` con ``W`` antisimétrica: ``δE = 0``, ``δS = 0`` y
    ``δσ = W·σ_b − σ_b·W`` (spec NewmarkSolver §3; teórico, prueba 2)."""
    dom, asm, r, p = _tl("Quad4TL_deformacion_plana")
    w = 1.0e-3
    W = np.array([[0.0, -w], [w, 0.0]])
    dU = np.zeros(dom.total_dofs)
    for nd in dom.nodes.values():
        x = np.asarray(nd.coordinates[:2], dtype=float) + np.array(
            [r.U[nd.dofs["ux"]], r.U[nd.dofs["uy"]]])
        dU[nd.dofs["ux"]], dU[nd.dofs["uy"]] = W @ x
    for el in dom.elements.values():
        base = el.point_output(r.U)
        giro = el.point_output(r.U + dU)
        escala_E = np.max(np.abs(base["green_lagrange_strain"]))
        np.testing.assert_allclose(giro["green_lagrange_strain"], base["green_lagrange_strain"],
                                   rtol=0, atol=1e-12 * escala_E)
        np.testing.assert_allclose(giro["pk2_stress"], base["pk2_stress"], rtol=0,
                                   atol=1e-12 * np.max(np.abs(base["pk2_stress"])))
        for g in range(base["stress"].shape[0]):
            s = base["stress"][g]
            sig = np.array([[s[0], s[3]], [s[3], s[1]]])
            d = W @ sig - sig @ W
            esperado = s.copy()
            esperado[[0, 1, 3]] += [d[0, 0], d[1, 1], d[0, 1]]
            np.testing.assert_allclose(giro["stress"][g], esperado, rtol=0,
                                       atol=1e-9 * w * np.max(np.abs(s)))


def test_sigma_zz_linealizada_nula_en_esfuerzo_plano_y_por_el_acceso_con_dano():
    """En esfuerzo plano ``σ_33 = S_33 = 0`` exactos; en deformación plana con
    daño de tracción (fórmula no afín en S: su tangente ``J_b``), el ``S_33``
    linealizado es el del acceso fuera del plano aplicado a ``S_lin``."""
    dom, asm, r, p = _tl("Quad4TL_esfuerzo_plano")
    for el in dom.elements.values():
        out = el.point_output(p.U)
        assert np.all(out["stress"][:, 2] == 0.0) and np.all(out["pk2_stress"][:, 2] == 0.0)
    dom = Domain()
    xs, ys = [0.0, 0.05, 0.1], [0.0, 0.1]
    nd = {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            nd[i, j] = dom.add_node(1 + i + 3 * j, [x, y])
    mat = TensionCompressionDamage2D(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0,
                                     hypothesis="plane_strain")
    for i in range(2):
        dom.add_element(Quad4TL(i + 1, [nd[i, 0], nd[i + 1, 0], nd[i + 1, 1], nd[i, 1]], mat,
                                thickness=0.1))
    nd[0, 0].fix_dof("uy", 0.0)
    for j in range(2):
        nd[0, j].fix_dof("ux", 0.0)
        nd[2, j].fix_dof("ux", 2.0e-5)
    nd[2, 0].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom, batch=False)
    r, p = _etapa_y_perturbacion(dom, asm, np.zeros(dom.total_dofs),
                                 _carga(dom, [(nd[2, 1], "uy", 2.0e3)]), pasos=8)
    el = dom.elements[1]
    assert el.state.vars[0]["damage_t"] > 0.1
    out = el.point_output(p.U)
    S = el.output_point_stresses(p.U)
    for g in range(len(S)):
        assert out["pk2_stress"][g, 2] == el.point_out_of_plane_stress(g, S[g])
    base = el.point_output(r.U)
    assert np.max(np.abs(out["stress"][:, 2] - base["stress"][:, 2])) > 0.0


def test_compute_gauss_state_y_el_diccionario_legado_de_un_tl_fuera_de_la_base():
    """``compute_gauss_state`` da las medidas de ``point_output`` y el
    diccionario legado ``compute_internal_forces`` de un sólido TL existe fuera
    de la base (pasa por ``compute_gauss_state``; decisión del paso C)."""
    dom, asm, r, p = _tl("Hex8TL")
    for el in dom.elements.values():
        out = el.point_output(p.U)
        gs = el.compute_gauss_state(p.U)
        np.testing.assert_array_equal(gs["stress"], out["stress"])
        np.testing.assert_array_equal(gs["pk2_stress"], out["pk2_stress"])
        np.testing.assert_array_equal(gs["strain"], out["strain"])
        legado = el.compute_internal_forces(p.U)
        np.testing.assert_allclose(legado["stress"], out["stress"].mean(axis=0), rtol=1e-14)


# --- 2. Barras y cables corrotacionales (§2.2) --------------------------------


def _v2d(cls, mats, A, L0s=None, flojo=False):
    dom = Domain()
    n1 = dom.add_node(1, [0.0, 0.0])
    n2 = dom.add_node(2, [3.0, 1.1])
    n3 = dom.add_node(3, [7.0, 0.3])
    kw = (lambda i: {}) if L0s is None else (lambda i: {"L0": L0s[i]})
    dom.add_element(cls(1, [n1, n2], mats[0], A=A, **kw(0)))
    dom.add_element(cls(2, [n2, n3], mats[1], A=A, **kw(1)))
    apoyos = [n1, n3]
    if flojo:
        n4 = dom.add_node(4, [3.5, -2.0])
        dom.add_element(cls(3, [n2, n4], mats[0], A=A, L0=1.05 * np.hypot(0.5, 3.1)))
        apoyos.append(n4)
    for nd in apoyos:
        nd.fix_dof("ux", 0.0)
        nd.fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    return dom, Assembler(dom), n2


def _v3d(cls, mat, A, L0f=None):
    dom = Domain()
    P = [[0, 0, 0], [5, 0, 0.4], [2.5, 4.0, -0.3], [2.4, 1.3, 2.2]]
    ns = [dom.add_node(i + 1, p) for i, p in enumerate(P)]
    for i in range(3):
        kw = {}
        if L0f is not None:
            kw["L0"] = L0f[i] * np.linalg.norm(np.array(P[3], float) - np.array(P[i], float))
        dom.add_element(cls(i + 1, [ns[i], ns[3]], mat, A=A, **kw))
        for d in ("ux", "uy", "uz"):
            ns[i].fix_dof(d, 0.0)
    dom.generate_equation_numbers()
    return dom, Assembler(dom), ns[3]


def _barras(caso):
    cm = CableMaterial1D(E=1.6e11)
    Lg = [np.hypot(3.0, 1.1), np.hypot(4.0, 0.8)]
    if caso == "Truss2DCorot_plastica":
        mat = Elastoplastic1D(E=2.0e11, sigma_y=2.5e8, H=2.0e10)
        dom, asm, ap = _v2d(Truss2DCorot, [mat, Elastic1D(E=7.0e10)], 3.0e-4)
        F = _carga(dom, [(ap, "uy", 6.0e4), (ap, "ux", -2.0e4)])
        dF = _carga(dom, [(ap, "uy", -3.0e3), (ap, "ux", 5.0e3)])
        pasos = 10
    elif caso == "Cable2DCorot_pretensado_y_flojo":
        dom, asm, ap = _v2d(Cable2DCorot, [cm, cm], 2.0e-4,
                            L0s=[Lg[0] * 0.998, Lg[1] * 0.9985], flojo=True)
        F = _carga(dom, [(ap, "uy", 2.0e4)])
        dF = _carga(dom, [(ap, "uy", 1.5e3), (ap, "ux", -2.5e3)])
        pasos = 8
    elif caso == "Truss3DCorot":
        dom, asm, ap = _v3d(Truss3DCorot, Elastic1D(E=2.1e11), 4.0e-4)
        F = _carga(dom, [(ap, "uz", -4.0e5), (ap, "ux", 1.0e5)])
        dF = _carga(dom, [(ap, "uy", 3.0e4), (ap, "uz", 1.0e4)])
        pasos = 8
    else:
        dom, asm, ap = _v3d(Cable3DCorot, cm, 2.0e-4, L0f=[0.997, 0.998, 0.999])
        F = _carga(dom, [(ap, "uz", 3.0e4)])
        dF = _carga(dom, [(ap, "uy", 3.0e3), (ap, "ux", -2.0e3)])
        pasos = 8
    r, p = _etapa_y_perturbacion(dom, asm, F, dF, pasos=pasos)
    return dom, r, p


def _sigma_lin(el, Ub, U):
    """Deducción propia de §2.2 con coordenadas, ``U_b`` y ``U``: la del
    teórico (``g1_barras_cables.py``), con el material real en la base."""
    k = len(el.nodes[0].coordinates)
    X = [np.array(n.coordinates, float) for n in el.nodes]
    idx = el.get_global_dof_indices()
    ub, u = Ub[idx], U[idx]
    d_b = X[1] - X[0] + ub[k:] - ub[:k]
    e_b = d_b / np.linalg.norm(d_b)
    L0 = float(el.L0)
    eps_b = (np.linalg.norm(d_b) - L0) / L0
    sig_b, Et_b, _ = el.material.compute_state(eps_b, el.state.vars[0])
    dd = (u - ub)[k:] - (u - ub)[:k]
    return float(sig_b) + float(Et_b) * float(e_b @ dd) / L0, float(sig_b), float(Et_b)


@pytest.mark.parametrize("caso", ["Truss2DCorot_plastica", "Cable2DCorot_pretensado_y_flojo",
                                  "Truss3DCorot", "Cable3DCorot"])
def test_sigma_de_barras_y_cables_es_la_linealizada_y_coincide_con_N_de_taylor(caso):
    """``σ_lin = σ_b + E_t,b·e_b·(Δu_j − Δu_i)/L₀`` (con ``L₀`` sin esfuerzo en
    los cables pretensados) y, sin peso propio, ``N_lin/A`` en los dos
    extremos de las fuerzas internas de la perturbación. El cable flojo da 0."""
    dom, r, p = _barras(caso)
    flojos = 0
    for eid, el in dom.elements.items():
        s = el.output_point_stresses(p.U)
        assert len(s) == 1 and s[0].shape == (1,)
        esperado, sig_b, Et_b = _sigma_lin(el, r.U, p.U)
        escala = max(abs(sig_b), abs(esperado - sig_b), 1.0)
        assert abs(float(s[0][0]) - esperado) <= 1e-12 * escala
        N = p.element_forces[eid].components["N"]
        np.testing.assert_allclose(N / el.A, float(s[0][0]), rtol=0, atol=1e-11 * escala)
        if Et_b == 0.0:
            flojos += 1
            assert float(s[0][0]) == 0.0
        else:
            assert abs(esperado - sig_b) > 1e-6 * escala            # la prueba actúa
        # En la base, el registro guardado.
        assert float(el.output_point_stresses(r.U)[0][0]) == float(el.state.stresses[0])
    assert flojos == (1 if caso == "Cable2DCorot_pretensado_y_flojo" else 0)


def test_con_peso_propio_sigma_de_la_barra_es_la_media_de_N_en_los_extremos():
    """Con peso propio uniforme ``N`` varía a lo largo de la barra; el esfuerzo
    del punto es el de su cinemática, ``(N_i + N_j)_lin/(2A)`` (teórico,
    revisión del plan, hallazgo 1)."""
    dom = Domain()
    n1 = dom.add_node(1, [0.0, 0.0])
    n2 = dom.add_node(2, [3.0, 1.1])
    n3 = dom.add_node(3, [7.0, 0.3])
    mat = Elastic1D(E=2.0e11, density=7.85e4)
    dom.add_element(Truss2DCorot(1, [n1, n2], mat, A=3.0e-4))
    dom.add_element(Truss2DCorot(2, [n2, n3], mat, A=3.0e-4))
    for nd in (n1, n3):
        nd.fix_dof("ux", 0.0)
        nd.fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom)
    g = np.array([0.0, -9.81])
    F = asm.assemble_self_weight(g) + _carga(dom, [(n2, "uy", -4.0e4)])
    r, p = _etapa_y_perturbacion(dom, asm, F, _carga(dom, [(n2, "ux", 6.0e3)]), pasos=6)
    for eid, el in dom.elements.items():
        N = p.element_forces[eid].components["N"]
        assert abs(N[0] - N[1]) > 1e-3 * abs(N[0])                 # N varía
        s = float(el.output_point_stresses(p.U)[0][0])
        assert s == pytest.approx(0.5 * (N[0] + N[1]) / el.A, rel=1e-10)


# --- 3. Lectores: la nube y las sondas tras una perturbación (N3) ------------


def _nube(dom, U, trial, tmp_path, nombre="p.vtu"):
    VtkExporter(dom).export_integration_points(str(tmp_path / nombre), U, trial=trial)
    return meshio.read(tmp_path / nombre).point_data


def _sonda(dom, asm, U, tmp_path, eid, comp="xx", var="stress", trial=False):
    cfg = {"file_name": "s", "history": {"columns": [
        {"name": "v", "element": {"id": eid, "var": var, "component": comp}}]}}
    w = OutputWriter(dom, asm, cfg, tmp_path / "s.yaml", None)
    probe = w.columns[0]["probe"]
    return probe.values(U, 1.0, trial)


@pytest.mark.parametrize("trial", [False, True], ids=["confirmado", "prueba"])
@pytest.mark.parametrize("batch", [True, False], ids=["familias", "por_elemento"])
@pytest.mark.parametrize("material", ["VonMises2D", "Elastic2D"])
def test_tras_una_perturbacion_la_nube_y_las_sondas_dan_el_modelo_linealizado(
        tmp_path, trial, batch, material):
    """N3 del ADR 0048: tras ``run(LinearSolver, previous=)``, la nube de puntos
    y las sondas en ``U`` dan el esfuerzo del modelo linealizado en ``U`` (el
    de ``compute_gauss_state``, que pasa por los ganchos), con ``trial``
    falso o verdadero, por familias y por elemento, también con un material
    elástico lineal (antes, el de la base: 8 % en el hallazgo 1 del
    arquitecto)."""
    if material == "VonMises2D":
        mat = VonMises2D(E=2.0e8, nu=0.3, sigma_y=4.0e5, H=2.0e6, hypothesis="plane_strain")
        F = 3.0e4
    else:
        mat = Elastic2D(E=2.0e8, nu=0.3, hypothesis="plane_strain")
        F = 1.0e4
    dom, asm, tip = _placa(mat, batch=batch, nx=8, ny=2, thickness=0.3)
    r, p = _etapa_y_perturbacion(dom, asm, _punta(dom, tip, -F, 0.5 * F),
                                 _punta(dom, tip, -0.2 * F, 0.1 * F), pasos=4)
    eid = 9
    el = dom.elements[eid]
    lin = el.compute_gauss_state(p.U)["stress"]
    base = el.compute_gauss_state(r.U)["stress"]
    assert np.max(np.abs(lin - base)) > 1e-3 * np.max(np.abs(base))   # la prueba actúa
    nube = _nube(dom, p.U, trial, tmp_path)
    m = nube["Element_Id"] == eid
    np.testing.assert_allclose(nube["Sigma_XX"][m], lin[:, 0], rtol=1e-10,
                               atol=1e-10 * np.max(np.abs(lin)))
    np.testing.assert_allclose(nube["Tau_XY"][m], lin[:, 2], rtol=1e-10,
                               atol=1e-10 * np.max(np.abs(lin)))
    szz = np.array([el.point_out_of_plane_stress(g, lin[g]) for g in range(len(lin))])
    np.testing.assert_allclose(nube["Sigma_ZZ"][m], szz, rtol=1e-10,
                               atol=1e-10 * np.max(np.abs(lin)))
    sonda = _sonda(dom, asm, p.U, tmp_path, eid, trial=trial)
    np.testing.assert_allclose(sonda, lin[:, 0], rtol=1e-10, atol=1e-10 * np.max(np.abs(lin)))
    # El acceso por elemento, también en un miembro de una familia.
    np.testing.assert_allclose(np.array(el.output_point_stresses(p.U, trial)), lin, rtol=1e-10,
                               atol=1e-10 * np.max(np.abs(lin)))
    # Las variables internas son las de la base (Q16 (d)).
    if material == "VonMises2D":
        q = np.array([el.state.vars[g]["alpha"] for g in range(len(lin))])
        assert q.max() > 0.0
        np.testing.assert_array_equal(nube["alpha"][m], q)


def _interfaz_danada():
    """Una interfaz cohesiva de 1 m entre dos caras, abierta en tracción más
    allá del pico (daño) por desplazamiento impuesto."""
    dom = Domain()
    a = [dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [1.0, 0.0])]
    b = [dom.add_node(3, [0.0, 0.0]), dom.add_node(4, [1.0, 0.0])]
    law = CohesiveDamageMixedMode(sigma_t0=2.0e6, G_f=100.0, K_e=1.0e12, beta=1.0,
                                  softening="linear")
    dom.add_element(Interface2D4(1, [a[0], a[1], b[1], b[0]], law))     # B frente a A
    for nd in a:
        nd.fix_dof("ux", 0.0)
        nd.fix_dof("uy", 0.0)
    for nd in b:
        nd.fix_dof("uy", 4.0e-5)
    dom.generate_equation_numbers()
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=8),
                    F_applied=np.zeros(dom.total_dofs))
    return dom, asm, b, r


@pytest.mark.parametrize("trial", [False, True], ids=["confirmado", "prueba"])
def test_tras_una_perturbacion_la_traccion_de_la_interfaz_es_la_linealizada(tmp_path, trial):
    """La tracción de una interfaz cohesiva dañada en la nube y en la sonda tras
    una perturbación: la del modelo linealizado en ``U`` (la de
    ``interface_points``), no la de la base."""
    dom, asm, b, r = _interfaz_danada()
    el = dom.elements[1]
    assert el.state.vars[0]["damage"] > 0.05
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_carga(dom, [(b[1], "ux", 5.0e4)]), previous=r)
    lin = np.array([q.traction for q in el.interface_points(p.U)])
    base = np.array([np.atleast_1d(t) for t in el.state.stresses], dtype=float)
    assert np.max(np.abs(lin - base)) > 1e-3 * np.max(np.abs(base))
    nube = _nube(dom, p.U, trial, tmp_path)
    comps = el.jump_components()
    for k, c in enumerate(comps):
        np.testing.assert_allclose(nube[f"Traction_{c}"], lin[:, k], rtol=1e-12, atol=1e-6)
    sonda = _sonda(dom, asm, p.U, tmp_path, 1, comp=comps[1], var="traction", trial=trial)
    np.testing.assert_allclose(sonda, lin[:, 1], rtol=1e-12, atol=1e-6)


@pytest.mark.parametrize("trial", [False, True], ids=["confirmado", "prueba"])
def test_las_fuerzas_nodales_de_una_interfaz_fuera_de_la_base_son_las_del_modelo_linealizado(trial):
    """Revisión del diff de C-i, hallazgo 1 (N3): las fuerzas nodales de una
    interfaz (``compute_nodal_forces``, que lee sus tracciones) tras una
    perturbación son las de la evaluación del modelo linealizado en U, no las
    de la base. Vale para toda ``LocalJumpElement`` (también
    ``BondSlipInterface``: misma implementación)."""
    from solidum.core.linearization import evaluate_without_trace
    dom, asm, b, r = _interfaz_danada()
    el = dom.elements[1]
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_carga(dom, [(b[1], "ux", 5.0e4)]), previous=r)
    u_e = np.asarray(el.get_local_displacements(p.U), dtype=float)
    _, f_lin = evaluate_without_trace(el, u_e)
    f = el.nodal_forces(p.U, trial)
    assert np.max(np.abs(f_lin - el.nodal_forces(r.U))) > 1.0e3        # la prueba actúa
    np.testing.assert_allclose(f, f_lin, rtol=1e-12, atol=1e-9 * np.max(np.abs(f_lin)))


@pytest.mark.parametrize("material", ["VonMises2D", "Elastic2D"])
def test_familia_y_elemento_deciden_igual_quien_esta_fuera_de_la_base(material):
    """Revisión del diff de C-i, hallazgo 6: ``Family._elements_off_base`` es
    el gemelo por arreglos de ``Element._base_increment``: con un incremento
    que mueve sólo un nodo, los dos marcan los mismos elementos."""
    mat = (VonMises2D(E=2.0e8, nu=0.3, sigma_y=4.0e5, H=2.0e6, hypothesis="plane_strain")
           if material == "VonMises2D" else Elastic2D(E=2.0e8, nu=0.3))
    dom, asm, tip = _placa(mat, batch=True, nx=8, thickness=0.3)
    r, p = _etapa_y_perturbacion(dom, asm, _punta(dom, tip, -3.0e4, 1.5e4),
                                 _punta(dom, tip, -2.0e3), pasos=4)
    fam = asm.families[0]
    nodo = dom.nodes[14]
    U = r.U.copy()
    U[nodo.dofs["uy"]] -= 1.0e-6       # hacia abajo: el criterio es «distinto»
    por_familia = fam._elements_off_base(U, np.arange(fam.n_elements))
    por_elemento = np.array([e._base_increment(U) is not None for e in fam.elements])
    np.testing.assert_array_equal(por_familia, por_elemento)
    assert 0 < por_elemento.sum() < fam.n_elements
    assert not fam._elements_off_base(r.U, np.arange(fam.n_elements)).any()


@pytest.mark.parametrize("batch", [True, False], ids=["familias", "por_elemento"])
def test_tras_una_perturbacion_sobre_un_estatico_lineal_la_nube_da_el_modelo_linealizado(
        tmp_path, batch):
    """Perturbación sobre un estático lineal (base virgen): la nube en
    ``U_pert`` da σ(U_pert), no el registro del estático, que vale en
    ``U_lin`` (antes 84.6 % en el caso del arquitecto, *medido*; paso C-ii,
    revisión del diff de C-i, hallazgo 2)."""
    mat = Elastic2D(E=2.0e8, nu=0.3, hypothesis="plane_strain")
    dom, asm, tip = _placa(mat, batch=batch, nx=8, thickness=0.3)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_punta(dom, tip, -1.0e4))
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_punta(dom, tip, 0.0, 2.0e3), previous=r)
    el = dom.elements[9]
    lin = el.compute_gauss_state(p.U)["stress"]
    nube = _nube(dom, p.U, False, tmp_path)
    m = nube["Element_Id"] == 9
    np.testing.assert_allclose(nube["Sigma_XX"][m], lin[:, 0], rtol=1e-10,
                               atol=1e-10 * np.max(np.abs(lin)))


@pytest.mark.parametrize("modelo", ["familias", "por_elemento", "Quad4TL"])
def test_en_la_base_la_nube_es_bit_a_bit_la_de_antes(tmp_path, modelo):
    """En ``U = u_b`` el acceso lee el registro guardado: la nube tras instalar
    la base es, bit a bit, la de antes de la perturbación (plan, prueba 3)."""
    mat = VonMises2D(E=2.0e8, nu=0.3, sigma_y=4.0e5, H=2.0e6, hypothesis="plane_strain")
    cls = Quad4TL if modelo == "Quad4TL" else Quad4
    dom, asm, tip = _placa(mat, batch=(modelo == "familias"), cls=cls, nx=8, thickness=0.3)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                    F_applied=_punta(dom, tip, -3.0e4, 1.5e4))
    antes = _nube(dom, r.U, False, tmp_path, "antes.vtu")
    solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                F_applied=_punta(dom, tip, -2.0e3), previous=r)
    despues = _nube(dom, r.U, False, tmp_path, "despues.vtu")
    assert antes.keys() == despues.keys()
    for k in antes:
        np.testing.assert_array_equal(antes[k], despues[k], err_msg=k)


# --- 4. Pureza del acceso -----------------------------------------------------


def _foto(dom, asm):
    """Copia del estado de todos los elementos y familias."""
    out = []
    for el in dom.elements.values():
        st = el.state
        out.append(copy.deepcopy((list(st.stresses), list(st.stresses_trial),
                                  list(st.vars), list(st.vars_trial))))
    for fam in getattr(asm, "families", []) or []:
        st = fam.state
        out.append((st.S_committed.copy(), st.S_trial.copy(), st.sig_committed.copy(),
                    st.sig_trial.copy()))
    return out


def _iguales(a, b):
    import pickle
    return pickle.dumps(a) == pickle.dumps(b)


@pytest.mark.parametrize("modelo", ["Quad4TL", "Truss2DCorot", "familias", "por_elemento"])
def test_el_acceso_no_toca_el_estado_ni_evalua_el_elemento(tmp_path, monkeypatch, modelo):
    """Revisión del plan del paso C, hallazgo 8: la salida fuera de la base no
    llama a la evaluación del elemento, a ``base_response`` ni a
    ``evaluate_without_trace``, y deja el estado intacto (espía)."""
    if modelo == "Quad4TL":
        dom, asm, r, p = _tl("Quad4TL_deformacion_plana")
    elif modelo == "Truss2DCorot":
        dom, r, p = _barras("Truss2DCorot_plastica")
        asm = None
    else:
        mat = VonMises2D(E=2.0e8, nu=0.3, sigma_y=4.0e5, H=2.0e6, hypothesis="plane_strain")
        dom, asm, tip = _placa(mat, batch=(modelo == "familias"), nx=8, thickness=0.3)
        r, p = _etapa_y_perturbacion(dom, asm, _punta(dom, tip, -3.0e4, 1.5e4),
                                     _punta(dom, tip, -2.0e3), pasos=4)
    antes = _foto(dom, asm)

    def prohibido(*a, **k):
        raise AssertionError("la salida evaluó el elemento")

    from solidum.core import linearization
    monkeypatch.setattr(linearization, "evaluate_without_trace", prohibido)
    monkeypatch.setattr(linearization.ElementLinearization, "base_response", prohibido)
    for el in dom.elements.values():
        monkeypatch.setattr(el, "compute_element_state", prohibido)
        el.output_point_stresses(p.U)
        el.output_point_stresses(p.U, trial=True)
        if converts_own_state(el):
            el.point_output(p.U)
    if modelo in ("familias", "por_elemento", "Quad4TL"):
        _nube(dom, p.U, False, tmp_path)
    for fam in getattr(asm, "families", []) or []:
        fam.output_point_stresses(p.U)
    assert _iguales(_foto(dom, asm), antes)


# --- 5. Contrato --------------------------------------------------------------


def test_un_elemento_que_convierte_su_estado_sin_su_linealizacion_da_error_no_la_base():
    """Revisión del plan del paso C, hallazgo 5: un elemento N+1 que convierte
    su estado (aquí, un Quad4TL que no da ``linearized_point_output``) no
    escribe el esfuerzo de la base fuera de ella: la plantilla da error."""

    class _SinLinealizacion(Quad4TL):
        linearized_point_output = Element.linearized_point_output

    mat = Elastic2D(E=2.0e9, nu=0.3)
    dom, asm, tip = _placa(mat, cls=_SinLinealizacion, nx=2, ny=1)
    r, p = _etapa_y_perturbacion(dom, asm, _punta(dom, tip, -2.0e5), _punta(dom, tip, -1.0e3))
    el = dom.elements[1]
    el.point_output(r.U)                                       # en la base, sí
    with pytest.raises(ValueError, match="linearized_point_output"):
        el.point_output(p.U)


@pytest.mark.parametrize("nombre", ["point_output", "output_point_stresses"])
def test_redefinir_las_plantillas_de_salida_por_punto_es_error_al_definir_la_clase(nombre):
    with pytest.raises(TypeError, match=nombre):
        type("_Mala", (Quad4,), {nombre: lambda self, U, trial=False: None})


def _subclases(cls):
    vistas, pila = set(), [cls]
    while pila:
        for sub in pila.pop().__subclasses__():
            if sub not in vistas:
                vistas.add(sub)
                pila.append(sub)
    return vistas


def _concretas_con_esfuerzo_por_punto():
    import solidum.bc.bond_interface  # noqa: F401  (BondSlipInterface, no registrada)
    from solidum.user import available_user_modules, load_user_module
    for nombre in available_user_modules():
        load_user_module(nombre)
    return sorted((c for c in _subclases(Element)
                   if not getattr(c, "__abstractmethods__", None)
                   and c.__module__.startswith("solidum.")
                   # JUMP implica LocalJumpElement; BondSlipInterface declara
                   # JUMP_DIM por instancia (la dimensión de su barra).
                   and (has_point_stress_output(c) or issubclass(c, LocalJumpElement))),
                  key=lambda c: c.__name__)


def test_todo_elemento_con_esfuerzo_por_punto_da_su_linealizacion():
    """Barrido (revisión del plan del paso C, hallazgo 7): toda subclase
    cargada de ``Element`` (registrada o no, con los módulos de usuario) cuyo
    esfuerzo por punto lee la salida (el predicado de los lectores,
    ``has_point_stress_output``) da ``linearized_point_stresses``: la redefine
    o es de cinemática lineal con ``compute_gauss_state``. Quien convierte su
    estado da además ``linearized_point_output``. Criterio único,
    ``missing_output_linearization`` (el de la comprobación antes de calcular
    de una rama; revisión del diff de C-i, hallazgo 9). Los elementos con
    estado propio no se linealizan (su salida fuera de la base es error)."""
    from solidum.core.element import missing_output_linearization
    vistas = _concretas_con_esfuerzo_por_punto()
    faltan = [f"{cls.__name__}: {h}" for cls in vistas for h in missing_output_linearization(cls)]
    assert not faltan, faltan
    nombres = {c.__name__ for c in vistas}
    # No vacuidad: sólidos, TL, barras, cables, interfaces (también la no
    # registrada BondSlipInterface).
    assert {"Quad4", "Hex8TL", "Truss2D", "Truss2D3", "Cable3DCorot", "Interface2D4",
            "BondSlipInterface"} <= nombres
    assert not {"Frame2DEuler", "Frame2DEulerCorot", "Quad4Thermal"} & nombres
    # El criterio detecta un elemento sin su gancho.
    sin_gancho = type("_SinGancho", (Truss2DCorot,),
                      {"linearized_point_stresses": Element.linearized_point_stresses})
    assert missing_output_linearization(sin_gancho) == ["linearized_point_stresses"]


def test_quien_tiene_giros_y_deformacion_por_punto_declara_si_tiene_esfuerzo_por_punto():
    """Revisión del diff de C-i, hallazgo 8: el predicado de los lectores no
    deduce «es un marco» de los grados de giro: un elemento con giros y
    deformación por punto declara ``POINT_STRESS_OUTPUT`` por debajo de
    ``Element`` (los marcos, en ``FrameSectionMixin``). Así una lámina N+1 con
    giros y esfuerzo por punto no queda fuera de la salida sin aviso."""
    from solidum.core.point_quantity import STRAIN, point_quantity
    sin_declarar, vistos = [], 0
    for cls in _subclases(Element):
        if getattr(cls, "__abstractmethods__", None) or not cls.__module__.startswith("solidum."):
            continue
        if point_quantity(cls).kind != STRAIN:
            continue
        if not {"rx", "ry", "rz"} & set(getattr(cls, "DOF_NAMES", ()) or ()):
            continue
        vistos += 1
        if not any("POINT_STRESS_OUTPUT" in k.__dict__ for k in cls.__mro__ if k is not Element):
            sin_declarar.append(cls.__name__)
    assert not sin_declarar, sin_declarar
    assert vistos >= 4                                   # los cuatro marcos


def test_una_rama_con_un_elemento_sin_su_linealizacion_es_error_antes_de_calcular():
    """Revisión del diff de C-i, hallazgo 9: validación temprana. Un elemento
    con esfuerzo por punto que no da la linealización de su salida (aquí, una
    barra corrotacional sintética, definida fuera de ``solidum.``) es error en
    ``branch_output_errors``, antes de calcular la rama, y no al escribir su
    primer instante."""
    from solidum.utils.output_writer import branch_output_errors
    sin_gancho = type("_BarraSinGancho", (Truss2DCorot,),
                      {"linearized_point_stresses": Element.linearized_point_stresses})
    dom = Domain()
    n = [dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [1.0, 0.2])]
    dom.add_element(sin_gancho(1, n, Elastic1D(E=2.0e11), A=1.0e-4))
    dom.generate_equation_numbers()
    errores = branch_output_errors(dom, {})
    assert len(errores) == 1 and "_BarraSinGancho" in errores[0]
    assert "linearized_point_stresses" in errores[0]


# --- 5b. Barrido de comportamiento (revisión del diff de C-i, hallazgo 3) ----


def _nombres_con_esfuerzo_por_punto():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_element_contract_sweep import FABRICAS
    from solidum.registry import ElementRegistry
    return sorted(n for n in FABRICAS if has_point_stress_output(ElementRegistry.get(n)))


def _con_base_capturada(el, rng, amplitud=2.0e-4):
    """El elemento con una base capturada en un ``u_b`` pequeño, como la deja
    una etapa no lineal: evaluado y confirmado en ``u_b`` y capturado después
    (la pasada de captura con el estado confirmado, congelada y con el estado
    de prueba igual al confirmado). Devuelve ``(U_b, v)``: el campo de la base
    y una dirección de incremento."""
    from solidum.core.linearization import ElementLinearization
    k = 0
    for node in el.nodes:
        for dof in node.dofs:
            node.dofs[dof] = k
            k += 1
    X = np.abs(el.get_coordinate_matrix(ndim=3)).max()
    U_b = amplitud * max(X, 1.0) * rng.standard_normal(k)
    u_b = np.asarray(el.get_local_displacements(U_b), dtype=np.float64)
    el.compute_element_state(u_b)
    el.commit_state()
    view = ElementLinearization(1, zero_base=False, n_points=el.state.num_ip, u_b=u_b,
                                base_U=U_b)
    el._linearization = view
    el.compute_element_state(u_b)
    view.freeze()
    el.state.reset_trial()
    return U_b, rng.standard_normal(k) * np.max(np.abs(U_b))


@pytest.mark.parametrize("nombre", _nombres_con_esfuerzo_por_punto())
def test_la_linealizacion_de_la_salida_continua_el_registro_de_la_base(nombre):
    """Barrido de comportamiento con las fábricas del arnés de contrato: con
    una base capturada, ``output_point_stresses(u_b + ε·v)`` tiene la forma del
    registro (la misma medida) y es afín en ε con valor en ε → 0 el registro de
    la base; igual ``point_output`` en quien convierte su estado. Un elemento
    N+1 que devolviera otra medida (Cauchy en lugar de PK2) o otra forma daría
    un salto entre la primera fila de una rama y la segunda."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_element_contract_sweep import ARNES_PROGRAMA_PRINCIPAL
    pasos = (1.0e-3, 1.0e-4)
    # Un u_b que deja la ley con rigidez en algún punto (un cable tenso, una
    # interfaz antes del pico): si no, el incremento es nulo y la prueba no
    # actúa.
    for semilla, amplitud in [(s, a) for a in (2.0e-4, 2.0e-7) for s in range(8)]:
        el = ARNES_PROGRAMA_PRINCIPAL().construir(nombre)
        U_b, v = _con_base_capturada(el, np.random.default_rng(semilla), amplitud)
        base = np.array(el.output_point_stresses(U_b))
        d = [np.array(el.output_point_stresses(U_b + e * v)) - base for e in pasos]
        if np.max(np.abs(d[0])) > 0.0:
            break
    assert np.max(np.abs(d[0])) > 0.0
    escala = max(np.max(np.abs(base)), 1.0)
    for di in d:
        assert di.shape == base.shape
    np.testing.assert_allclose(d[0], 10.0 * d[1], rtol=0,
                               atol=1e-6 * np.max(np.abs(d[0])) + 1e-12 * escala)
    if converts_own_state(el):
        b = el.point_output(U_b)
        for k in MEDIDAS:
            d1 = el.point_output(U_b + pasos[0] * v)[k] - b[k]
            d2 = el.point_output(U_b + pasos[1] * v)[k] - b[k]
            assert d1.shape == b[k].shape
            np.testing.assert_allclose(d1, 10.0 * d2, rtol=0,
                                       atol=1e-6 * np.max(np.abs(d1))
                                       + 1e-12 * max(np.max(np.abs(b[k])), 1e-30), err_msg=k)


# --- 6. Prueba sintáctica del acceso único -----------------------------------
#
# Ningún lector de la salida lee el registro de esfuerzos de un elemento o de
# una familia (``stresses``, ``stresses_trial``, ``sig_trial``,
# ``sig_committed``) sin pasar por ``Element.output_point_stresses`` o
# ``Family.output_point_stresses``: fuera de una base capturada ese registro
# es el de la base. Alcance (como la prueba fuera del plano de B-0): todo
# ``solidum/`` salvo los archivos de las clases de elemento (escriben su
# registro), ``core/element*.py`` y ``math/batch/state.py``. Las excepciones,
# cada una con su razón:

REGISTRO = frozenset({"stresses", "stresses_trial", "sig_trial", "sig_committed"})
EXCEPCIONES_REGISTRO = {
    # El acceso por familias y la evaluación de la familia (escribe sig_trial).
    ("math/batch/family.py", "output_point_stresses"): "el acceso único por familias",
    ("math/batch/family.py", "evaluate"): "la evaluación escribe el registro de prueba",
    ("math/batch/family.py", "install_point_linearization"):
        "deja el registro de prueba igual al confirmado al instalar la base",
    # El objeto de salida de las familias TL (ADR 0046, paso 3): el gemelo por
    # arreglos de las plantillas de salida de solid_tl/_shared.py (archivo de
    # clases de elemento, fuera del alcance), con el mismo despacho del
    # registro que ellas.
    ("math/batch/_output_tl.py", "output_point_stresses"): "el acceso único por familias (TL)",
    ("math/batch/_output_tl.py", "_stored_measures"):
        "point_output donde vale el registro (compute_point_output)",
    ("math/batch/_output_tl.py", "_linearized"):
        "S_b, el PK2 confirmado de la base (_linearized_point_measures)",
    ("math/batch/_output_tl.py", "energy_and_forces"):
        "stored_energy y nodal_forces del S guardado (compute_stored_energy)",
    ("math/batch/_output_tl.py", "_taylor"): "E_b con el S confirmado en u_b (stored_energy)",
    ("math/batch/_output_tl.py", "small_strain_measures"):
        "E_33 del material con el S confirmado (small_strain_measures, Q10)",
    # El ensamblador: deja el de prueba igual al confirmado tras la captura.
    ("math/assembly.py", "_reset_trial_states"): "registro de prueba = confirmado (hallazgo 12)",
    # Energías por zona: f_e = G_e·σ_e con el registro de prueba que deja la
    # evaluación del escritor en U (ADR 0038); con cinemática no lineal, f_e
    # es nodal_forces (ADR 0046, paso 3) y el registro sólo se lee para la
    # comprobación de esfuerzos iniciales; en una rama, el escritor evalúa en
    # U antes de leerlo.
    ("utils/output_writer.py", "zone_stresses"):
        "energías por zona (registro de la evaluación del escritor en U)",
}


def lecturas_del_registro(arbol: ast.AST, origen: str, permitidas=frozenset()) -> list[str]:
    """Lecturas de un atributo del registro de esfuerzos fuera de las funciones
    ``permitidas`` (atributo cargado, también como base de una asignación por
    índice) y cadenas del código que lo nombran (``getattr``)."""
    from test_constitutive_hooks import _docstrings
    excluidos = _docstrings(arbol)
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef)) and nodo.name in permitidas:
            excluidos.update(id(n) for n in ast.walk(nodo))
    malas = []
    for nodo in ast.walk(arbol):
        if id(nodo) in excluidos:
            continue
        if (isinstance(nodo, ast.Attribute) and isinstance(nodo.ctx, ast.Load)
                and nodo.attr in REGISTRO):
            malas.append(f"{origen}:{nodo.lineno} lee {nodo.attr}")
        elif (isinstance(nodo, ast.Constant) and isinstance(nodo.value, str)
              and nodo.value in REGISTRO):
            malas.append(f"{origen}:{nodo.lineno} nombra {nodo.value!r}")
    return malas


def _archivos_fuera_del_alcance() -> set[Path]:
    from test_constitutive_hooks import _archivos_de_clases_de_elemento
    fuera = set(_archivos_de_clases_de_elemento())
    fuera |= {a.resolve() for a in (PAQUETE / "core").glob("element*.py")}
    fuera.add((PAQUETE / "math" / "batch" / "state.py").resolve())
    return fuera


def test_ningun_lector_lee_el_registro_de_esfuerzos_sin_el_acceso_unico():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    fuera = _archivos_fuera_del_alcance()
    malas = []
    vistos = 0
    for archivo in sorted(PAQUETE.rglob("*.py")):
        archivo = archivo.resolve()
        if archivo in fuera:
            continue
        vistos += 1
        rel = archivo.relative_to(PAQUETE).as_posix()
        permitidas = {f for a, f in EXCEPCIONES_REGISTRO if a == rel}
        malas += lecturas_del_registro(ast.parse(archivo.read_text(encoding="utf-8")), rel,
                                       permitidas)
    assert not malas, ("Lea el esfuerzo por punto por Element.output_point_stresses o "
                       "Family.output_point_stresses (ADR 0048, paso C):\n  "
                       + "\n  ".join(malas))
    # No vacuidad: los lectores de la salida están en el alcance y cada
    # excepción existe y lee el registro.
    assert vistos > 50
    assert (PAQUETE / "utils" / "vtk_exporter.py").resolve() not in fuera
    for rel, funcion in EXCEPCIONES_REGISTRO:
        arbol = ast.parse((PAQUETE / rel).read_text(encoding="utf-8"))
        funciones = [n for n in ast.walk(arbol)
                     if isinstance(n, ast.FunctionDef) and n.name == funcion]
        assert any(lecturas_del_registro(f, rel) for f in funciones), (rel, funcion)


@pytest.mark.parametrize("codigo", [
    "s = el.state.stresses[g]",
    "s = st.stresses_trial if trial else st.stresses",
    "sig = fam.state.sig_trial[rows]",
    "sig = (st.sig_trial if trial else st.sig_committed)[rows]",
    "s = el.stresses",
    "s = getattr(st, 'stresses_trial')",
    "s = getattr(st, 'sig_committed')[rows]",
])
def test_la_prueba_del_registro_detecta_cada_lectura_directa(codigo):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    assert lecturas_del_registro(ast.parse(codigo), "x")


@pytest.mark.parametrize("codigo", [
    "s = el.output_point_stresses(U, trial)",
    "s = fam.output_point_stresses(U, rows, trial)",
    "n = st.num_ip",
    "def f():\n    '''Lee ``stresses`` por el acceso.'''",
])
def test_la_prueba_del_registro_admite_el_acceso(codigo):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    assert not lecturas_del_registro(ast.parse(codigo), "x")


# --- 7. YAML: una rama en el tiempo escribe la salida linealizada -------------


def _yaml_rama(tmp_path, cuerpo):
    path = tmp_path / "m.yaml"
    path.write_text(textwrap.dedent(cuerpo), encoding="utf-8")
    model = solidum.load_yaml(path)
    res = model.solve(write_output=True)
    return model, res


def _ultima_nube(tmp_path, prefijo):
    nubes = sorted(tmp_path.glob(f"{prefijo}_puntos_[0-9]*.vtu"))
    assert nubes
    return meshio.read(nubes[-1]).point_data


def test_la_rama_en_el_tiempo_escribe_la_salida_tl_del_modelo_linealizado(tmp_path):
    """YAML ``[no lineal TL, Newmark]`` (antes, error antes de calcular): la
    nube, las sondas y el VTK de la rama son los de ``point_output`` del
    modelo linealizado en cada instante."""
    model, res = _yaml_rama(tmp_path, """\
        materials:
          - {id: 1, type: Elastic2D, E: 2.0e8, nu: 0.3, hypothesis: plane_strain, density: 2.0}
        mesh_element: Quad4
        mesh_kinematics: total_lagrangian
        mesh_thickness: 0.3
        mesh:
          structured: {x: {length: 4.0, n: 4}, y: {length: 0.4, n: 1}}
        boundary_conditions_by_group:
          xmin: {ux: 0.0, uy: 0.0}
        stages:
          - name: carga
            loads: {tractions_by_group: {xmax: {t: [0.0, -1.0e4]}}}
            solver: {type: NonlinearSolver, num_steps: 2}
          - name: vibra
            loads: {tractions_by_group: {xmax: {t: [2.0e3, 0.0]}}}
            solver: {type: NewmarkSolver, t_end: 0.002, dt: 0.001}
        output:
          file_name: m
          results: {frequency: all_steps, integration_points: true}
          history:
            columns:
              - {name: sxx, element: {id: 1, var: stress, component: xx}}
              - {name: exx, element: {id: 1, var: strain, component: xx}}
        """)
    U = res["vibra"].u_history[:, -1]
    U_b = res["carga"].U
    el = model.domain.elements[1]
    out = el.point_output(U)
    assert np.max(np.abs(out["stress"] - el.point_output(U_b)["stress"])) > 0.0
    nube = _ultima_nube(tmp_path, "m_vibra")
    m = nube["Element_Id"] == 1
    np.testing.assert_allclose(nube["Sigma_XX"][m], out["stress"][:, 0], rtol=1e-12,
                               atol=1e-9 * np.max(np.abs(out["stress"])))
    np.testing.assert_allclose(nube["S_XX"][m], out["pk2_stress"][:, 0], rtol=1e-12,
                               atol=1e-9 * np.max(np.abs(out["pk2_stress"])))
    with open(tmp_path / "m_vibra_historia.csv", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    assert float(filas[-1]["sxx"]) == pytest.approx(out["stress"][:, 0].mean(), rel=1e-8)
    assert float(filas[-1]["exx"]) == pytest.approx(out["strain"][:, 0].mean(), rel=1e-8)
    celdas = meshio.read(tmp_path / "m_vibra_final.vtu").cell_data["Sigma_XX"][0]
    assert celdas[0] == pytest.approx(out["stress"][:, 0].mean(), rel=1e-12)


def test_la_rama_en_el_tiempo_escribe_la_sonda_de_un_corrotacional(tmp_path):
    """YAML ``[no lineal Truss2DCorot, Newmark]`` con sonda de esfuerzo (antes,
    error antes de calcular): la del modelo linealizado (§2.2)."""
    model, res = _yaml_rama(tmp_path, """\
        materials:
          - {id: 1, type: Elastoplastic1D, E: 2.0e11, sigma_y: 2.5e8, H: 1.0e9, density: 7850.0}
        nodes:
          - {id: 1, coords: [0.0, 0.0]}
          - {id: 2, coords: [1.0, 0.2]}
          - {id: 3, coords: [2.0, 0.0]}
        elements:
          - {id: 1, type: Truss2DCorot, nodes: [1, 2], material: 1, A: 1.0e-4}
          - {id: 2, type: Truss2DCorot, nodes: [2, 3], material: 1, A: 1.0e-4}
        boundary_conditions:
          - {node_id: 1, ux: 0.0, uy: 0.0}
          - {node_id: 3, ux: 0.0, uy: 0.0}
        stages:
          - name: carga
            loads: {point_loads: [{node_id: 2, uy: -2.0e3}]}
            solver: {type: NonlinearSolver, num_steps: 4}
          - name: vibra
            loads: {point_loads: [{node_id: 2, ux: 5.0e2}]}
            solver: {type: NewmarkSolver, t_end: 2.0e-4, dt: 1.0e-4}
        output:
          file_name: m
          history:
            columns:
              - {name: s, element: {id: 1, var: stress, component: xx}}
        """)
    el = model.domain.elements[1]
    U = res["vibra"].u_history[:, -1]
    esperado, sig_b, _ = _sigma_lin(el, res["carga"].U, U)
    with open(tmp_path / "m_vibra_historia.csv", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    assert float(filas[0]["s"]) == pytest.approx(sig_b, rel=1e-8)
    assert float(filas[-1]["s"]) == pytest.approx(esperado, rel=1e-8)
    assert abs(esperado - sig_b) > 1e-4 * abs(sig_b)
