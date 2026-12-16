"""Integradores lineales sobre una etapa no lineal, paso B-ii (ADR 0048).

Decisión del usuario Q16 (b), (f) y (g) (Diálogo de ``Quad4TL``; spec
``NewmarkSolver`` §1, §5 y §7): un integrador lineal en el tiempo
(``NewmarkSolver``, ``HHTSolver``, ``CentralDifferenceSolver`` lineal) que
continúa una etapa no lineal integra la linealización del modelo en el estado
final de la etapa,

    M·ü + C·u̇ + F_int(u_b) + K_b·(u − u_b) = F(t),   C = α·M + β·K_b,

sin cambiar el estado de los elementos (una **perturbación** en el tiempo).
Criterios de las pruebas: sin carga nueva se queda en reposo en ``u_s``; con
un escalón y mucho amortiguamiento llega a la perturbación estática; su
frecuencia es la del modal sobre la misma etapa; la aceleración inicial cumple
la ecuación linealizada; las reacciones son las del modelo linealizado; la
etapa siguiente continúa la base; avisa si ``K_b`` tiene autovalores
negativos; su salida va a archivos propios. Hasta el paso B-ii era error.
"""
import copy
import csv
import logging
import textwrap

import meshio
import numpy as np
import pytest

import solidum
from solidum import Assembler, Domain, LinearSolver, NonlinearSolver, Quad4, Truss2D
from solidum.elements.frame import Frame2DEulerCorot
from solidum.materials.damage_1d import IsotropicDamage1D
from solidum.materials.drucker_prager_2d import DruckerPrager2D
from solidum.materials.elastic import Elastic1D
from solidum.materials.plastic_1d import Elastoplastic1D
from solidum.math.solvers import (HHTSolver, ModalSolver, NewmarkSolver,
                                  NewtonNewmarkSolver)
from solidum.elements.truss import Truss2DCorot
from solidum.math.solvers.central_difference import CentralDifferenceSolver
from solidum.math.solvers.linearization import LinearizationBase, warn_unstable_base
from solidum.utils.output_writer import OutputWriter
from solidum.utils.yaml_parser import YamlParser, YamlValidationError


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.INFO)
    yield
    logging.disable(logging.NOTSET)


E, A, L, RHO, SY = 2.0e11, 1.0e-4, 2.0, 7850.0, 2.5e8
FY = SY * A
P_CR = np.pi ** 2 * 2.0e11 * 1.0e-5 / (4.0 * 4.0 ** 2)


# --- Modelos ------------------------------------------------------------------


def _carga(dom, items):
    F = np.zeros(dom.total_dofs)
    for node, dof, value in items:
        F[node.dofs[dof]] += value
    return F


def _barra_plastica():
    """Barra que fluye: estático no lineal a 1.5 veces la carga de fluencia."""
    dom = Domain()
    n1, n2 = dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [L, 0.0])
    dom.add_element(Truss2D(1, [n1, n2], Elastoplastic1D(E=E, sigma_y=SY, H=E / 100,
                                                         density=RHO), A=A))
    for d in ("ux", "uy"):
        n1.fix_dof(d, 0.0)
    n2.fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=10),
                    F_applied=_carga(dom, [(n2, "ux", 1.5 * FY)]))
    return dom, asm, n2, r


def _barras_danadas():
    """Dos barras en paralelo, una con daño más allá del pico y otra elástica
    que mantiene la rigidez total positiva: K_b con la secante dañada."""
    dom = Domain()
    n1, n2 = dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [L, 0.0])
    kappa0 = 1.0e-4
    dom.add_element(Truss2D(1, [n1, n2], IsotropicDamage1D(E=E, kappa_0=kappa0, alpha=0.99,
                                                           density=RHO), A=A))
    dom.add_element(Truss2D(2, [n1, n2], Elastic1D(E=E, density=RHO), A=A))
    for d in ("ux", "uy"):
        n1.fix_dof(d, 0.0)
    n2.fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=20),
                    F_applied=_carga(dom, [(n2, "ux", 3.0 * E * kappa0 * A)]))
    assert dom.elements[1].state.vars[0]["kappa"] > 1.2 * kappa0   # dañada de verdad
    return dom, asm, n2, r


def _columna(n=8):
    dom = Domain()
    mat = Elastic1D(E=2.0e11, density=RHO)
    nodes = [dom.add_node(i + 1, [0.0, i * 4.0 / n]) for i in range(n + 1)]
    for k in range(n):
        dom.add_element(Frame2DEulerCorot(k + 1, [nodes[k], nodes[k + 1]], material=mat,
                                          A=1.0e-2, I=1.0e-5))
    for d in ("ux", "uy", "rz"):
        nodes[0].fix_dof(d, 0.0)
    dom.generate_equation_numbers()
    return dom, nodes[-1]


def _columna_cargada(axial=0.6, lateral=1.0e-3):
    """Columna corrotacional con P-Δ: K_b con la rigidez geométrica."""
    dom, tip = _columna()
    asm = Assembler(dom)
    items = [(tip, "uy", -axial * P_CR)] + ([(tip, "ux", lateral * P_CR)] if lateral else [])
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=6),
                    F_applied=_carga(dom, items))
    return dom, asm, tip, r


ETAPAS = {"plasticidad": _barra_plastica, "dano": _barras_danadas,
          "corrotacional": _columna_cargada}


def _integrador(nombre, asm, t_end, dt, **kw):
    if nombre == "newmark":
        return NewmarkSolver(asm, t_end=t_end, dt=dt, **kw)
    if nombre == "hht":
        return HHTSolver(asm, t_end=t_end, dt=dt, alpha=-0.1, **kw)
    return CentralDifferenceSolver(asm, t_end=t_end, dt=dt / 50, **kw)


#: Margen del piso de redondeo de las pruebas de reposo (en unidades de ε).
_REDONDEO = 64.0


def _cota_de_reposo(asm, r, lumping):
    """Cota, por grado de libertad, de cuánto se aparta de u_s el integrador
    en reposo (ADR 0048 punto 9, último guion; verificación del teórico de
    B-ii, hallazgo 4). La etapa terminó en equilibrio salvo su residuo de
    convergencia r, que actúa como un escalón desde el reposo: cada modo
    responde q_st,i·(1 − cos ω_i·t), así que |x_j| ≤ 2·Σ_i |φ_ji·q_st,i| (no
    2·|K⁻¹r|: los modos que se cancelan en la estática no se cancelan en el
    tiempo). Más el piso del redondeo de la forma completa, que opera con
    K_b·u_b: ε·|K_r⁻¹|·|T|ᵀ·|K_b|·|u_b|."""
    import scipy.linalg as sla
    base = asm.linearization_base
    T, _ = asm.constraint_set.build(asm.ndof)
    T = T.toarray()
    K_r = T.T @ base.K.toarray() @ T
    M_r = T.T @ asm.assemble_mass_matrix(lumping=lumping).toarray() @ T
    r_red = T.T @ (np.asarray(r.F_applied, dtype=float) - base.F_int)
    w, phi = sla.eigh(K_r, M_r)            # φᵀ·M·φ = I, φᵀ·K·φ = diag(w)
    modal = 2.0 * np.abs(phi) @ np.abs(phi.T @ r_red / w)
    piso = (_REDONDEO * np.finfo(float).eps * np.abs(np.linalg.inv(K_r))
            @ (np.abs(T).T @ (np.abs(base.K.toarray()) @ np.abs(base.U))))
    return np.abs(T) @ (modal + piso)


# --- Reposo, escalón, frecuencia ------------------------------------------------


@pytest.mark.parametrize("integrador", ["newmark", "hht", "central"])
@pytest.mark.parametrize("etapa", list(ETAPAS))
def test_sin_carga_nueva_el_integrador_lineal_se_queda_en_reposo_en_la_etapa(etapa, integrador):
    """Spec ``NewmarkSolver`` §1: sobre una etapa en equilibrio y sin carga
    nueva, el integrador se queda en u_s y no cambia el estado de los
    elementos. Antes del paso B era error; con la constante de u = 0, la barra
    que fluyó a 8 mm se iba 120 mm. HHT-α con α = −0.1: la constante entra una
    sola vez (ponderada con 1 + α se movería)."""
    if etapa == "corrotacional" and integrador == "central":
        pytest.skip("el marco con masa concentrada no tiene inercia de giro")
    dom, asm, _, r = ETAPAS[etapa]()
    antes = {i: copy.deepcopy(el.state.vars) for i, el in dom.elements.items()}
    epoca = asm.validity_key()
    tr = solidum.run_transient(dom, assembler=asm, previous=r,
                               solver=_integrador(integrador, asm, 2.0e-3, 2.0e-5))
    assert tr.perturbation and not tr.linearization.virgin
    cota = _cota_de_reposo(asm, r, tr.lumping)
    assert np.all(np.max(np.abs(tr.u_history - r.U[:, None]), axis=1) <= cota)
    for i, el in dom.elements.items():
        assert repr(el.state.vars) == repr(antes[i])
    assert asm.validity_key() == epoca


def test_en_reposo_las_reacciones_son_las_de_la_etapa():
    """Reacciones con la fuerza interna del modelo linealizado, F_int(u_b) +
    K_b·(u − u_b) (ADR 0048 punto 9): en reposo son las de la etapa. Con la de
    u = 0, K_b·u + F_int(u_b), salían otras."""
    dom, asm, tip, r = _columna_cargada()
    tr = solidum.run_transient(dom, assembler=asm, previous=r,
                               solver=NewmarkSolver(asm, t_end=1.0e-3, dt=1.0e-4))
    for nid, dofs in r.reactions_by_node.items():
        for d, v in dofs.items():
            assert tr.reactions_by_node(-1)[nid][d] == pytest.approx(
                v, rel=1e-9, abs=1e-9 * P_CR)


def test_con_escalon_y_mucho_amortiguamiento_llega_a_la_perturbacion_estatica():
    """Un escalón ΔF sobre la etapa, con amortiguamiento por encima del
    crítico, termina en u_s + K_b⁻¹·ΔF: la perturbación estática (ADR 0031),
    también en las fuerzas internas del corrotacional con el giro de sus ejes."""
    dom, asm, tip, r = _columna_cargada()
    dF = _carga(dom, [(tip, "ux", 2.0e-3 * P_CR)])
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=dF, previous=r)
    w1 = 2 * np.pi * solidum.run_modal(dom, assembler=asm, solver=ModalSolver(asm, n_modes=1),
                                       previous=r).frequencies_hz[0]
    ray = {"xi1": 2.0, "omega1": w1, "xi2": 2.0, "omega2": 50.0 * w1}
    T1 = 2 * np.pi / w1
    tr = solidum.run_transient(dom, assembler=asm, previous=r, solver=NewmarkSolver(
        asm, t_end=25.0 * T1, dt=T1 / 50, rayleigh=ray, F_func=lambda t: dF,
        record_internal_forces=True))
    du_p = p.U - r.U
    np.testing.assert_allclose(tr.u_history[:, -1] - r.U, du_p, rtol=0,
                               atol=1e-6 * np.max(np.abs(du_p)))
    for i, hist in tr.element_forces_history.items():
        for c, v in p.element_forces[i].components.items():
            np.testing.assert_allclose(hist[-1].components[c], v, rtol=0,
                                       atol=1e-5 * max(np.max(np.abs(v)), 1.0))


def _cruces(t, x):
    """Instantes de los cruces ascendentes por cero (interpolados)."""
    k = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    return t[k] - x[k] * (t[k + 1] - t[k]) / (x[k + 1] - x[k])


def test_la_vibracion_sobre_la_etapa_tiene_la_frecuencia_del_modal_sobre_ella():
    """P-Δ a 0.6·P_cr: la frecuencia del integrador lineal es la del modal
    sobre la misma etapa (la rigidez del ADR 0031), no la de la columna sin
    carga."""
    dom, asm, tip, r = _columna_cargada()
    w1 = 2 * np.pi * solidum.run_modal(dom, assembler=asm, solver=ModalSolver(asm, n_modes=1),
                                       previous=r).frequencies_hz[0]
    T1 = 2 * np.pi / w1
    dF = _carga(dom, [(tip, "ux", 1.0e-4 * P_CR)])
    tr = solidum.run_transient(dom, assembler=asm, previous=r, solver=NewmarkSolver(
        asm, t_end=6.0 * T1, dt=T1 / 400, F_func=lambda t: dF))
    x = tr.u_history[tip.dofs["ux"]] - r.U[tip.dofs["ux"]]
    x = x - 0.5 * (x.max() + x.min())
    w = 2 * np.pi / float(np.mean(np.diff(_cruces(tr.t_history, x))))
    assert w / w1 == pytest.approx(1.0, abs=1e-3)
    dom0, _ = _columna()
    w0 = 2 * np.pi * solidum.run_modal(dom0, n_modes=1).frequencies_hz[0]
    assert abs(w / w0 - 1.0) > 0.2           # la prueba distingue K_b de K_0


# --- Aceleración inicial y continuación en el tiempo --------------------------


def test_la_aceleracion_inicial_cumple_la_ecuacion_linealizada_al_continuar_un_no_lineal():
    """Spec ``NewmarkSolver`` §5: al continuar un transitorio no lineal la
    aceleración se recalcula con la ecuación linealizada (otro amortiguamiento:
    la heredada no la cumpliría), M·ü₀ = F(t₀) − C·u̇₀ − F_int(u_b) −
    K_b·(u₀ − u_b)."""
    dom = Domain()
    n1, n2 = dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [L, 0.0])
    dom.add_element(Truss2D(1, [n1, n2], Elastoplastic1D(E=E, sigma_y=SY, H=E / 100,
                                                         density=RHO), A=A))
    for d in ("ux", "uy"):
        n1.fix_dof(d, 0.0)
    n2.fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom)
    F = _carga(dom, [(n2, "ux", 1.5 * FY)])
    rn = solidum.run_transient(dom, assembler=asm, solver=NewtonNewmarkSolver(
        asm, t_end=3.1e-4, dt=2.0e-6, F_func=lambda t: F * min(1.0, t / 2.0e-4)))
    ray = {"alpha": 200.0, "beta": 0.0}
    tr = solidum.run_transient(dom, assembler=asm, previous=rn, solver=NewmarkSolver(
        asm, t_end=3.2e-4, dt=2.0e-6, rayleigh=ray, F_func=lambda t: F))
    M = asm.assemble_mass_matrix()
    u0, v0, a0 = (h[:, 0] for h in (tr.u_history, tr.udot_history, tr.uddot_history))
    dof = n2.dofs["ux"]
    res = (M @ a0 + 200.0 * (M @ v0) + tr.linearization.internal_forces_at(u0) - F)[dof]
    assert abs(res) <= 1e-9 * 1.5 * FY
    heredada = rn.uddot_history[dof, -1]
    assert abs(a0[dof] - heredada) > 1e-3 * abs(heredada)      # no es la heredada


def test_partir_el_tramo_en_dos_da_lo_mismo_que_no_partirlo():
    """Otro integrador lineal continúa el tramo en el tiempo (la misma rama,
    misma base y mismo Rayleigh): hereda la aceleración y continuar es igual
    que no parar (con HHT-α la del equilibrio instantáneo sería otra)."""
    def tramo(partido):
        dom, asm, tip, r = _barra_plastica()
        dF = _carga(dom, [(tip, "ux", -0.3 * FY)])
        kw = {"F_func": lambda t: dF, "rayleigh": {"alpha": 50.0, "beta": 0.0}}
        if not partido:
            return solidum.run_transient(dom, assembler=asm, previous=r, solver=HHTSolver(
                asm, t_end=2.0e-4, dt=1.0e-5, alpha=-0.1, **kw)).u_history
        a = solidum.run_transient(dom, assembler=asm, previous=r, solver=HHTSolver(
            asm, t_end=1.0e-4, dt=1.0e-5, alpha=-0.1, **kw))
        b = solidum.run_transient(dom, assembler=asm, previous=a, solver=HHTSolver(
            asm, t_end=2.0e-4, dt=1.0e-5, alpha=-0.1, **kw))
        assert b.perturbation and b.linearization is a.linearization
        return np.hstack([a.u_history, b.u_history[:, 1:]])
    np.testing.assert_array_equal(tramo(True), tramo(False))


def test_entre_tramos_con_otro_rayleigh_la_aceleracion_se_recalcula():
    """Revisión del plan del paso B, hallazgo 14: con otro Rayleigh cambia C, y
    la aceleración heredada no cumpliría la ecuación del tramo nuevo."""
    dom, asm, tip, r = _barra_plastica()
    dF = _carga(dom, [(tip, "ux", -0.3 * FY)])
    a = solidum.run_transient(dom, assembler=asm, previous=r, solver=NewmarkSolver(
        asm, t_end=1.3e-4, dt=1.0e-5, F_func=lambda t: dF))
    b = solidum.run_transient(dom, assembler=asm, previous=a, solver=NewmarkSolver(
        asm, t_end=2.0e-4, dt=1.0e-5, rayleigh={"alpha": 300.0, "beta": 0.0},
        F_func=lambda t: dF))
    M = asm.assemble_mass_matrix()
    u0, v0, a0 = (h[:, 0] for h in (b.u_history, b.udot_history, b.uddot_history))
    F = np.asarray(r.F_applied) + dF
    dof = tip.dofs["ux"]
    res = (M @ a0 + 300.0 * (M @ v0) + b.linearization.internal_forces_at(u0) - F)[dof]
    assert abs(res) <= 1e-9 * FY
    assert abs(a0[dof] - a.uddot_history[dof, -1]) > 1e-3 * abs(a.uddot_history[dof, -1])


def test_un_tramo_sobre_la_etapa_solo_lo_continua_otro_integrador_lineal():
    """Q16 (b), ADR 0048 punto 8: cualquier otro análisis (modal, estático,
    integrador no lineal) con ``previous=`` del tramo es error, con el mensaje
    de la perturbación; la etapa base sí se puede continuar."""
    dom, asm, tip, r = _barra_plastica()
    tr = solidum.run_transient(dom, assembler=asm, previous=r,
                               solver=NewmarkSolver(asm, t_end=1.0e-4, dt=1.0e-5))
    with pytest.raises(ValueError, match="tramo de un integrador lineal"):
        solidum.run_modal(dom, assembler=asm, n_modes=1, previous=tr)
    with pytest.raises(ValueError, match="tramo de un integrador lineal"):
        solidum.run_transient(dom, assembler=asm, previous=tr, solver=NewtonNewmarkSolver(
            asm, t_end=2.0e-4, dt=1.0e-5))
    with pytest.raises(ValueError, match="tramo de un integrador lineal"):
        solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                    F_applied=_carga(dom, [(tip, "ux", 0.1 * FY)]), previous=tr)
    with pytest.raises(ValueError, match="tramo de un integrador lineal"):
        CentralDifferenceSolver(asm, t_end=2.0e-4, dt=1.0e-7, nonlinear=True,
                                lumping="lumped").continue_from(tr)
    solidum.run_transient(dom, assembler=asm, previous=tr,
                          solver=NewmarkSolver(asm, t_end=2.0e-4, dt=1.0e-5))


def test_desde_el_estado_virgen_el_integrador_no_es_una_perturbacion():
    dom, tip = _columna()
    asm = Assembler(dom)
    tr = solidum.run_transient(dom, assembler=asm,
                               solver=NewmarkSolver(asm, t_end=1.0e-3, dt=1.0e-4))
    assert not tr.perturbation and tr.linearization.virgin


def test_la_etapa_siguiente_continua_la_base_como_si_la_rama_no_existiera():
    """La rama no cambia el estado: un estático no lineal que continúa la
    etapa base da lo mismo con la rama en medio que sin ella."""
    def final(con_rama):
        dom, asm, tip, r = _barra_plastica()
        if con_rama:
            dF = _carga(dom, [(tip, "ux", -0.3 * FY)])
            solidum.run_transient(dom, assembler=asm, previous=r, solver=NewmarkSolver(
                asm, t_end=1.0e-4, dt=1.0e-5, F_func=lambda t: dF))
        r2 = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=3),
                         F_applied=_carga(dom, [(tip, "ux", 0.2 * FY)]), previous=r)
        return r2.U, dom.elements[1].state.vars[0]["alpha"]
    U1, a1 = final(True)
    U0, a0 = final(False)
    np.testing.assert_array_equal(U1, U0)
    assert a1 == a0


# --- Con una base instalada, la evaluación es la del modelo linealizado --------


def test_con_la_base_instalada_toda_evaluacion_es_la_del_modelo_linealizado():
    """Verificación de B-i, hallazgo 3: con la base de la etapa instalada,
    ``assemble_non_linear_system(U)`` e ``internal_forces_at(U)`` sin
    ``linearized=True`` daban en los corrotacionales la cinemática completa
    con la ley afín (factor 23 en una columna). Ahora, la del modelo
    linealizado, F_int(u_b) + K_b·(U − u_b)."""
    dom, asm, tip, r = _columna_cargada()
    tr = solidum.run_transient(dom, assembler=asm, previous=r, solver=NewmarkSolver(
        asm, t_end=1.0e-3, dt=1.0e-4, F_func=lambda t: _carga(dom, [(tip, "ux", 0.05 * P_CR)])))
    base = asm.linearization_base
    U = tr.u_history[:, -1] + 0.02 * (tr.u_history[:, -1] - r.U) + 1.0e-3
    esperado = base.internal_forces_at(U)
    escala = np.max(np.abs(esperado))
    np.testing.assert_allclose(asm.assemble_non_linear_system(U)[1], esperado, rtol=0,
                               atol=1e-9 * escala)
    np.testing.assert_allclose(asm.internal_forces_at(U), esperado, rtol=0, atol=1e-9 * escala)


# --- Aviso (f) ------------------------------------------------------------------


def _avisos(caplog):
    return [m for m in caplog.messages if "autovalor" in m and "negativo" in m
            and "parte del" in m]


def test_avisa_si_la_rigidez_de_la_base_tiene_autovalores_negativos(caplog):
    """Q16 (f): columna recta a 1.2·P_cr (equilibrio inestable): el
    integrador avisa con el número de autovalores negativos, con el texto
    aprobado por el usuario (Diálogo de ``NewmarkSolver``), y calcula."""
    dom, asm, tip, r = _columna_cargada(axial=1.2, lateral=0.0)
    logging.disable(logging.NOTSET)
    with caplog.at_level(logging.WARNING, logger="solidum"):
        tr = solidum.run_transient(dom, assembler=asm, previous=r,
                                   solver=NewmarkSolver(asm, t_end=1.0e-3, dt=1.0e-4))
    avisos = _avisos(caplog)
    assert len(avisos) == 1, caplog.messages
    assert "tiene 1 autovalor negativo" in avisos[0]
    assert "parte del estado del análisis de previous=" in avisos[0]
    assert "NewtonNewmarkSolver" in avisos[0] and "Se calcula igual" in avisos[0]
    assert tr.converged
    # Un tramo que continúa la rama no vuelve a factorizar: usa el recuento
    # guardado en la base.
    assert len(tr.linearization.inertia) == 1


@pytest.mark.parametrize("etapa", ["corrotacional", "plasticidad"])
def test_no_avisa_con_una_base_estable(etapa, caplog):
    dom, asm, _, r = ETAPAS[etapa]()
    logging.disable(logging.NOTSET)
    with caplog.at_level(logging.INFO, logger="solidum"):
        solidum.run_transient(dom, assembler=asm, previous=r,
                              solver=NewmarkSolver(asm, t_end=1.0e-4, dt=1.0e-5))
    assert not _avisos(caplog)
    assert any("sin autovalores negativos" in m for m in caplog.messages)


def test_el_alcance_es_la_simetria_medida_de_la_base_no_la_declarada(caplog):
    """Verificación del teórico de B-ii, hallazgo 3: Drucker-Prager no
    asociado declara su tangente de carga no simétrica, pero la de la base es
    la de descarga, simétrica: el recuento se hace (antes, «no se comprobó»)."""
    dom = Domain()
    ids = {}
    for j in range(2):
        for i in range(3):
            ids[i, j] = dom.add_node(1 + i + 3 * j, [0.5 * i, 0.5 * j])
    mat = DruckerPrager2D(E=3.0e10, nu=0.2, cohesion=3.0e6, phi_deg=30.0, psi_deg=10.0,
                          H=0.0, hypothesis="plane_strain", density=2400.0)
    assert not mat.IS_SYMMETRIC
    for k in range(2):
        dom.add_element(Quad4(k + 1, [ids[k, 0], ids[k + 1, 0], ids[k + 1, 1], ids[k, 1]],
                              mat, thickness=1.0))
    for j in range(2):
        ids[0, j].fix_dof("ux", 0.0)
        ids[0, j].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                    F_applied=_carga(dom, [(ids[2, 1], "uy", -1.0e3)]))
    logging.disable(logging.NOTSET)
    with caplog.at_level(logging.INFO, logger="solidum"):
        solidum.run_transient(dom, assembler=asm, previous=r,
                              solver=NewmarkSolver(asm, t_end=1.0e-4, dt=1.0e-5))
    assert not _avisos(caplog)
    assert any("sin autovalores negativos" in m for m in caplog.messages), caplog.messages


def test_una_rigidez_de_base_no_simetrica_va_al_registro_informativo(caplog):
    """Fuera del alcance del recuento (una K_b asimétrica, como con daño de
    tracción y compresión aplastado): «no comprobado» en el registro
    informativo, con la asimetría medida, nunca un aviso."""
    import scipy.sparse as sp
    base = LinearizationBase(np.ones(2), virgin=False, key=(), source="prueba")
    K_red = sp.csr_matrix(np.array([[2.0, -3.0], [-1.0, 2.0]]))     # det < 0 si fuera simétrica
    logging.disable(logging.NOTSET)
    with caplog.at_level(logging.INFO, logger="solidum"):
        warn_unstable_base("NewmarkSolver", base, K_red, sp.identity(2, format="csr"), Domain(),
                           None)
    assert not _avisos(caplog)
    assert any("No se comprobó" in m and "no es simétrica" in m for m in caplog.messages), \
        caplog.messages


def test_la_aceleracion_no_se_hereda_con_otra_masa():
    """Verificación del teórico de B-ii, hallazgo 2: de un tramo con masa
    consistente a otro con masa concentrada (misma base y mismo Rayleigh) la
    heredada no cumple la ecuación del tramo nuevo (73 % de error, *medido*
    por el teórico): se recalcula."""
    dom, asm, tip, r = _barra_plastica()
    dF = _carga(dom, [(tip, "ux", -0.3 * FY)])
    a = solidum.run_transient(dom, assembler=asm, previous=r, solver=NewmarkSolver(
        asm, t_end=1.3e-4, dt=1.0e-5, F_func=lambda t: dF))
    b = solidum.run_transient(dom, assembler=asm, previous=a, solver=NewmarkSolver(
        asm, t_end=2.0e-4, dt=1.0e-5, lumping="lumped", F_func=lambda t: dF))
    assert (a.lumping, b.lumping) == ("consistent", "lumped")
    M = asm.assemble_mass_matrix(lumping="lumped")
    u0, a0 = b.u_history[:, 0], b.uddot_history[:, 0]
    dof = tip.dofs["ux"]
    res = (M @ a0 + b.linearization.internal_forces_at(u0) - (np.asarray(r.F_applied) + dF))[dof]
    assert abs(res) <= 1e-9 * FY
    assert abs(a0[dof] - a.uddot_history[dof, -1]) > 1e-3 * abs(a.uddot_history[dof, -1])


# --- Etapas del YAML --------------------------------------------------------------


MODELO = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [0.0, 1.0]}
  - {id: 3, coords: [0.0, 2.0]}
  - {id: 4, coords: [0.0, 3.0]}
materials:
  - {id: 1, type: Elastoplastic1D, E: 2.0e11, sigma_y: 2.5e8, H: 2.0e9, density: 7850.0}
sections:
  - id: 1
    type: FiberSection
    patches:
      - {shape: rectangle, material: 1, y: [-0.15, 0.15], z: [-0.1, 0.1], ny: 16, nz: 1}
elements:
  - {id: 1, type: Frame2DEuler, nodes: [1, 2], section: 1}
  - {id: 2, type: Frame2DEuler, nodes: [2, 3], section: 1}
  - {id: 3, type: Frame2DEuler, nodes: [3, 4], section: 1}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
"""

NL = "    solver: {type: NonlinearSolver, num_steps: 4}\n"
LIN_T = "    solver: {type: NewmarkSolver, t_end: 0.004, dt: 0.001}\n"


def _etapas(tmp_path, etapas, salida=""):
    texto = MODELO + "stages:\n"
    for nombre, cargas, solver in etapas:
        texto += f"  - name: {nombre}\n"
        if cargas:
            texto += f"    loads: {{point_loads: [{{node_id: 4, {cargas}}}]}}\n"
        texto += solver
    path = tmp_path / "m.yaml"
    path.write_text(texto + salida, encoding="utf-8")
    return path


def test_plan_de_etapas_cada_etapa_continua_la_base_o_su_rama(tmp_path):
    """ADR 0048 punto 8 (revisión del plan del paso B, hallazgo 10): un
    integrador lineal sobre una etapa no lineal es una perturbación; otro
    integrador lineal tras él continúa la rama; cualquier otra etapa continúa
    la base; la rama se olvida cuando una etapa cambia el estado."""
    path = _etapas(tmp_path, [
        ("carga", "ux: 1.0e5", NL), ("vibra", "", LIN_T), ("sigue", "", LIN_T),
        ("modos", "", "    solver: {type: ModalSolver, n_modes: 2}\n"),
        ("mas", "ux: 2.0e4", NL), ("vibra2", "", LIN_T)])
    parser = YamlParser(str(path))
    parser.parse()
    plan = [(p, c) for _, _, p, c in parser.stage_plan()]
    assert plan == [(False, None), (True, 0), (True, 1), (False, 0), (False, 0), (True, 4)]
    assert parser.time_branch_stages() == [1, 2, 5]
    path = _etapas(tmp_path, [("a", "ux: 1.0e5", LIN_T), ("b", "", LIN_T)])
    parser = YamlParser(str(path))
    parser.parse()
    assert [(p, c) for _, _, p, c in parser.stage_plan()] == [(False, None), (False, 0)]


def test_en_el_yaml_la_rama_no_cambia_lo_que_calcula_la_etapa_siguiente(tmp_path):
    con = _etapas(tmp_path, [("carga", "ux: 1.0e5", NL), ("vibra", "ux: 1.0e3", LIN_T),
                             ("mas", "ux: 2.0e4", NL)])
    r_con = solidum.run_yaml(con)
    sin_dir = tmp_path / "sin"
    sin_dir.mkdir()
    sin = _etapas(sin_dir, [("carga", "ux: 1.0e5", NL), ("mas", "ux: 2.0e4", NL)])
    r_sin = solidum.run_yaml(sin)
    assert r_con["vibra"].perturbation
    np.testing.assert_array_equal(r_con["mas"].U, r_sin["mas"].U)
    np.testing.assert_array_equal(r_con["mas"].R, r_sin["mas"].R)


SALIDA = """\
output:
  file_name: m
  results: {frequency: all_steps}
  history:
    columns:
      - {name: ux, displacement: {node: 4, dof: ux}}
"""


def test_la_rama_escribe_su_salida_en_archivos_propios(tmp_path):
    """Q16 (g), ADR 0048 punto 10: la historia, el ``.pvd``, los VTK y el
    final de la rama van a ``<modelo>_<etapa>…``, con el estado base como
    primera fila; la historia principal no ve la rama, y ``m_final.vtu`` es
    el último estado de la línea principal (la base)."""
    path = _etapas(tmp_path, [("carga", "ux: 1.0e5", NL), ("vibra 1", "ux: 1.0e3", LIN_T)],
                   SALIDA)
    model = solidum.load_yaml(path)
    res = model.solve(write_output=True)
    u_s = res["carga"].U
    ux = model.domain.nodes[4].dofs["ux"]
    with open(tmp_path / "m_historia.csv", encoding="utf-8") as f:
        principal = list(csv.DictReader(f))
    assert {fila["stage"] for fila in principal} == {"1"}
    with open(tmp_path / "m_vibra_1_historia.csv", encoding="utf-8") as f:
        rama = list(csv.DictReader(f))
    assert len(rama) == res["vibra 1"].n_steps + 1
    assert float(rama[0]["ux"]) == pytest.approx(u_s[ux], rel=1e-9)
    assert float(rama[0]["factor"]) == 0.0
    assert float(rama[-1]["ux"]) == pytest.approx(res["vibra 1"].u_history[ux, -1], rel=1e-9)
    assert (tmp_path / "m_vibra_1.pvd").exists() and (tmp_path / "m_vibra_1_final.vtu").exists()
    final = meshio.read(tmp_path / "m_final.vtu").point_data["Displacements"]
    assert final[3, 0] == pytest.approx(u_s[ux], rel=1e-12)
    rama_final = meshio.read(tmp_path / "m_vibra_1_final.vtu").point_data["Displacements"]
    assert rama_final[3, 0] == pytest.approx(res["vibra 1"].u_history[ux, -1], rel=1e-12)


def test_la_historia_con_archivo_propio_lleva_el_sufijo_de_la_rama(tmp_path):
    salida = SALIDA.replace("  history:\n", "  history:\n    file: h.csv\n")
    path = _etapas(tmp_path, [("carga", "ux: 1.0e5", NL), ("vibra", "", LIN_T)], salida)
    solidum.load_yaml(path).solve(write_output=True)
    assert (tmp_path / "h.csv").exists() and (tmp_path / "h_vibra.csv").exists()


@pytest.mark.parametrize("nombres,motivo", [
    (("puntos", "x"), "línea principal"),
    (("final_2", "x"), "línea principal"),
    (("a", "a_historia"), "la etapa 'a'"),
    (("v 1", "v-1"), None),
    (("v 1", "v/1"), "mismos archivos"),
    (("Rama", "rama"), "mismos archivos"),
    (("Puntos", "x"), "línea principal"),
    (("...", "x"), "no tiene letras"),
])
def test_los_nombres_de_las_ramas_no_chocan_con_otros_archivos(tmp_path, nombres, motivo):
    path = _etapas(tmp_path, [("carga", "ux: 1.0e5", NL), (repr(nombres[0]), "", LIN_T),
                              ("mas", "ux: 1.0e4", NL), (repr(nombres[1]), "", LIN_T)])
    if motivo is None:
        YamlParser(str(path)).parse()
        return
    with pytest.raises(YamlValidationError, match=motivo):
        YamlParser(str(path)).parse()


def test_la_salida_de_los_solidos_tl_en_una_rama_ya_no_es_error_antes_de_calcular(tmp_path):
    """Paso C del ADR 0048: los sólidos de Lagrangiano total sobre una base no
    nula escriben su salida en la rama en el tiempo (antes, error antes de
    calcular). Los valores, en ``tests/test_linearized_point_output.py``."""
    texto = textwrap.dedent("""\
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
            solver: {type: NewmarkSolver, t_end: 0.002, dt: 0.001}
        output:
          file_name: m
        """)
    path = tmp_path / "m.yaml"
    path.write_text(texto, encoding="utf-8")
    res = solidum.load_yaml(path).solve(write_output=True)
    assert res["vibra"].perturbation
    assert (tmp_path / "m_vibra_final.vtu").exists()


def test_la_sonda_de_esfuerzo_de_un_corrotacional_da_la_del_modelo_linealizado(tmp_path):
    """La sonda de esfuerzo de la historia de una barra corrotacional en una
    rama en el tiempo: en u_b, el estado de la etapa; fuera, el del modelo
    linealizado, ``σ_b + E_t,b·e_b·(Δu_j − Δu_i)/L₀`` (paso C del ADR 0048;
    antes, error)."""
    dom = Domain()
    n = [dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [1.0, 0.2]), dom.add_node(3, [2.0, 0.0])]
    mat = Elastoplastic1D(E=2.0e11, sigma_y=2.5e8, H=1.0e9, density=RHO)
    dom.add_element(Truss2DCorot(1, [n[0], n[1]], mat, A=1.0e-4))
    dom.add_element(Truss2DCorot(2, [n[1], n[2]], mat, A=1.0e-4))
    for k in (0, 2):
        n[k].fix_dof("ux", 0.0)
        n[k].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                    F_applied=_carga(dom, [(n[1], "uy", -2.0e3)]))
    tr = solidum.run_transient(dom, assembler=asm, previous=r, solver=NewmarkSolver(
        asm, t_end=2.0e-4, dt=1.0e-4, F_func=lambda t: _carga(dom, [(n[1], "uy", -5.0e2)])))
    cfg = {"file_name": "m", "history": {"columns": [
        {"name": "s", "element": {"id": 1, "var": "stress", "component": "xx"}}]}}
    w = OutputWriter(dom, asm, cfg, tmp_path / "m.yaml", None, static=False, linearized=True)
    el = dom.elements[1]
    w.step(1, r.U, 0.0)                                  # en la base: el estado de la etapa
    U = tr.u_history[:, -1]
    w.step(2, U, tr.t_history[-1])
    w.finish()
    filas = list(csv.DictReader(open(tmp_path / "m_historia.csv", encoding="utf-8")))
    eps_b, sigma_b, Et_b = el.linearization.material_record(el, 0)
    geometry = el._current_geometry(el.linearization.u_b, False)
    e_b = np.asarray(geometry[1:-1])
    du = (U - r.U)[el.get_global_dof_indices()]
    esperado = sigma_b + Et_b * float(e_b @ (du[2:] - du[:2])) / el.L0
    assert float(filas[0]["s"]) == pytest.approx(float(el.state.stresses[0]), rel=1e-8)   # 9 cifras del CSV
    assert float(filas[1]["s"]) == pytest.approx(esperado, rel=1e-8)
    assert abs(esperado - sigma_b) > 1e-4 * abs(sigma_b)         # la prueba actúa


def test_la_comprobacion_previa_solo_rechaza_los_elementos_con_estado_propio():
    """Antes de calcular, con una rama en el tiempo: la nube de puntos y las
    sondas por punto de los elementos de cinemática no lineal ya se escriben
    (paso C del ADR 0048); sólo la salida de los elementos con estado propio
    es error."""
    from solidum.utils.output_writer import branch_output_errors
    dom = Domain()
    n = [dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [1.0, 0.2])]
    dom.add_element(Truss2DCorot(1, n, Elastoplastic1D(E=2.0e11, sigma_y=2.5e8), A=1.0e-4))
    dom.generate_equation_numbers()
    sonda = {"history": {"columns": [{"name": "s", "element": {"id": 1, "var": "stress",
                                                               "component": "xx"}}]}}
    fuerza = {"history": {"columns": [{"name": "N", "element": {"id": 1, "var": "N"}}]}}
    nube = {"results": {"integration_points": True}}
    for cfg in (sonda, nube, fuerza):
        assert branch_output_errors(dom, cfg) == []

    class _ConEstadoPropio(Truss2D):
        OWN_STATE = True

    propio = Domain()
    m = [propio.add_node(1, [0.0, 0.0]), propio.add_node(2, [1.0, 0.0])]
    propio.add_element(_ConEstadoPropio(1, m, Elastic1D(E=2.0e11), A=1.0e-4))
    assert any("estado propio" in e for e in branch_output_errors(propio, {}))


# --- Revisión del diff de B-ii (arquitecto) -------------------------------------


class _Contador:
    """Cuenta las llamadas a ``stability.tangent_inertia`` (el recuento)."""

    def __init__(self, monkeypatch):
        from solidum.math.solvers import stability
        self.n = 0
        real = stability.tangent_inertia

        def espia(*a, **k):
            self.n += 1
            return real(*a, **k)
        monkeypatch.setattr(stability, "tangent_inertia", espia)


def test_un_tramo_que_continua_la_rama_no_vuelve_a_factorizar(monkeypatch):
    """Hallazgo 11 del plan (5a de la revisión del diff): el recuento se
    guarda en la base; el segundo tramo de la rama no llama al recuento."""
    dom, asm, tip, r = _columna_cargada()
    contador = _Contador(monkeypatch)
    a = solidum.run_transient(dom, assembler=asm, previous=r,
                              solver=NewmarkSolver(asm, t_end=1.0e-3, dt=1.0e-4))
    assert contador.n == 1
    solidum.run_transient(dom, assembler=asm, previous=a,
                          solver=NewmarkSolver(asm, t_end=2.0e-3, dt=1.0e-4))
    assert contador.n == 1


def test_la_cache_del_recuento_distingue_restricciones_y_motor(monkeypatch):
    """Hallazgo 15: otra T (otras restricciones) u otro motor no reutilizan el
    recuento guardado; un «no comprobado» del iterativo no tapa al directo."""
    import scipy.sparse as sp
    contador = _Contador(monkeypatch)
    base = LinearizationBase(np.ones(2), virgin=False, key=(), source="prueba")
    K = sp.csr_matrix(np.array([[2.0, -1.0], [-1.0, 2.0]]))
    T1 = sp.identity(2, format="csr")
    T2 = sp.csr_matrix(np.array([[1.0], [0.0]]))
    r1 = warn_unstable_base("NewmarkSolver", base, K, T1, Domain(), None)
    warn_unstable_base("NewmarkSolver", base, K, T1, Domain(), None)
    assert contador.n == 1 and r1.negative == 0
    warn_unstable_base("NewmarkSolver", base, T2.T @ K @ T2, T2, Domain(), None)
    assert contador.n == 2
    r_it = warn_unstable_base("NewmarkSolver", base, K, T1, Domain(), None, "iterative")
    assert r_it.negative is None and contador.n == 2
    base2 = LinearizationBase(np.ones(2), virgin=False, key=(), source="prueba")
    warn_unstable_base("NewmarkSolver", base2, K, T1, Domain(), None, "iterative")
    assert warn_unstable_base("NewmarkSolver", base2, K, T1, Domain(), None).negative == 0
    assert contador.n == 3


def _cables_pretensados(pretension=True):
    from solidum.elements.cable import Cable2DCorot
    from solidum.materials.cable_1d import CableMaterial1D
    dom = Domain()
    n = [dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [6.0, 0.5]), dom.add_node(3, [2.0, -1.5])]
    for eid, (a, b) in enumerate(((0, 2), (1, 2)), start=1):
        Lg = float(np.linalg.norm(np.subtract(n[b].coordinates, n[a].coordinates)))
        dom.add_element(Cable2DCorot(eid, [n[a], n[b]], CableMaterial1D(E=1.6e11, density=RHO),
                                     A=5.0e-4, L0=(0.998 if pretension else 1.0) * Lg))
    for k in (0, 1):
        n[k].fix_dof("ux", 0.0)
        n[k].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    return dom


@pytest.mark.parametrize("pretension,cuenta", [(True, 1), (False, 0)],
                         ids=["con_pretension", "sin_pretension"])
def test_con_la_base_virgen_solo_se_cuenta_si_hay_fuerzas_internas_iniciales(
        monkeypatch, pretension, cuenta):
    """Hallazgo 3: con la base virgen, la rigidez geométrica de los elementos
    de cinemática no lineal sólo existe si tienen fuerzas internas en u = 0;
    sin ellas K_0 es semidefinida y contar sólo costaba (6–11 % del
    integrador, *medido* por el arquitecto)."""
    dom = _cables_pretensados(pretension)
    asm = Assembler(dom)
    contador = _Contador(monkeypatch)
    tr = solidum.run_transient(dom, assembler=asm,
                               solver=NewmarkSolver(asm, t_end=1.0e-3, dt=1.0e-4))
    assert tr.linearization.virgin
    assert tr.linearization.initial_element_forces is pretension
    assert contador.n == cuenta


def test_con_una_base_inestable_la_matriz_efectiva_no_se_declara_definida(monkeypatch):
    """Hallazgo 2: con autovalores negativos en la base, A_eff deja de ser
    definida positiva con Δt grande; declararla así haría elegir Cholesky,
    que falla justo en el caso que el aviso (f) manda calcular. Con una base
    estable, sí."""
    from solidum.math.solvers import newmark
    vistas = []
    real = newmark.select_solver

    def espia(props, **k):
        vistas.append(props.is_positive_definite)
        return real(props, **k)
    monkeypatch.setattr(newmark, "select_solver", espia)
    for axial, esperado in ((1.2, False), (0.6, True)):
        vistas.clear()
        dom, asm, tip, r = _columna_cargada(axial=axial, lateral=0.0)
        for cls in (NewmarkSolver, HHTSolver):
            solidum.run_transient(dom, assembler=asm, previous=r,
                                  solver=cls(asm, t_end=1.0, dt=0.5))
        # Por integrador: la masa (siempre definida) y la matriz efectiva.
        assert vistas[1::2] == [esperado, esperado], vistas


def test_con_la_base_virgen_la_evaluacion_de_un_corrotacional_es_la_linealizada():
    """Hallazgo 3 del teórico en la base virgen (mutación M6 del arquitecto):
    tras un integrador lineal desde u = 0, ``internal_forces_at(U)`` sin
    ``linearized`` da F_int(0) + K_0·U, no la cinemática completa."""
    dom, tip = _columna()
    asm = Assembler(dom)
    tr = solidum.run_transient(dom, assembler=asm, solver=NewmarkSolver(
        asm, t_end=1.0e-3, dt=1.0e-4, F_func=lambda t: _carga(dom, [(tip, "ux", 1.0e5)])))
    base = asm.linearization_base
    assert base.virgin
    U = tr.u_history[:, -1] * 50.0 + 1.0e-2
    esperado = base.internal_forces_at(U)
    np.testing.assert_allclose(asm.internal_forces_at(U), esperado, rtol=0,
                               atol=1e-9 * np.max(np.abs(esperado)))


def test_una_rama_que_se_detiene_cierra_sus_archivos_y_la_linea_principal(tmp_path):
    """Revisión del diff, pregunta 2 (mutación M5): una rama de diferencia
    central que diverge escribe su historia y su VTK final hasta el último
    paso convergido; ``m_final.vtu`` sigue siendo la base."""
    divergente = ("    solver: {type: CentralDifferenceSolver, t_end: 0.5, dt: 0.01, "
                  "divergence_threshold: 10.0}\n")
    path = _etapas(tmp_path, [("carga", "ux: 1.0e5", NL), ("vibra", "ux: 1.0e5", divergente)],
                   SALIDA)
    model = solidum.load_yaml(path)
    from solidum.math.solvers.diagnostics import TimeIntegrationInstabilityError
    with pytest.raises(TimeIntegrationInstabilityError):
        model.solve(write_output=True)
    assert (tmp_path / "m_vibra_final.vtu").exists() and (tmp_path / "m_vibra.pvd").exists()
    with open(tmp_path / "m_vibra_historia.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) >= 2
    u_s = model.assembler.linearization_base.U
    final = meshio.read(tmp_path / "m_final.vtu").point_data["Displacements"]
    assert final[3, 0] == pytest.approx(u_s[model.domain.nodes[4].dofs["ux"]], rel=1e-12)


def test_un_modal_entre_dos_tramos_no_corta_la_rama(tmp_path):
    """`[no lineal, lineal t, modal, lineal t]`: el modal continúa la etapa no
    lineal (reutiliza su base) y el segundo tramo continúa el primero."""
    path = _etapas(tmp_path, [("carga", "ux: 1.0e5", NL), ("vibra", "ux: 1.0e3", LIN_T),
                              ("modos", "", "    solver: {type: ModalSolver, n_modes: 2}\n"),
                              ("sigue", "", LIN_T.replace("t_end: 0.004", "t_end: 0.008"))])
    res = solidum.run_yaml(path)
    assert res["sigue"].perturbation
    assert res["sigue"].linearization is res["vibra"].linearization
    assert res["sigue"].t_history[0] == pytest.approx(res["vibra"].t_history[-1])
    np.testing.assert_array_equal(res["sigue"].u_history[:, 0], res["vibra"].u_history[:, -1])
