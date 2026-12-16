"""Linealización completa sobre una etapa no lineal, paso B-i (ADR 0048).

Un análisis de rigidez fija que continúa una etapa no lineal (la perturbación
estática, el modal, el armónico, el espectral; en el paso B-ii, los
integradores lineales en el tiempo) es la linealización completa del modelo en
el estado de esa etapa (decisión del usuario Q16, spec ``LinearSolver`` §1 y
``NewmarkSolver`` §3). Hasta el paso A, la base capturada sólo daba ``K_b`` y
``F_int(u_b)``, y toda reevaluación posterior del modelo (la salida, la API de
Python) usaba la ley no lineal real: un resultado que no era de ningún modelo.
Desde B-i, la captura instala en cada punto su linealización en la base
(``σ_b + D_b·(ε − ε_b)``, con las variables ``q_b``), y los elementos de
cinemática no lineal responden con el desarrollo de Taylor de su respuesta en
la base (punto 6).

Cada prueba enuncia el invariante que protege. Las que dependen del
comportamiento nuevo fallan con el código de ``3065d08`` (comprobado con
``informes/prototipos_2026-12-16/b_i/mutar_b_i.py``).
"""
import logging

import numpy as np
import pytest

import solidum
from solidum import Assembler, Domain, LinearSolver, NonlinearSolver, Quad4
from solidum.core.element import Element
from solidum.core.linearization import (
    ElementLinearization,
    PointRecords,
    out_of_plane_linearization,
)
from solidum.core.load_vector import as_load_vector
from solidum.core.material import Material
from solidum.elements.cable import Cable2DCorot
from solidum.elements.frame import Frame2DEulerCorot
from solidum.elements.solid_tl.solid_2d import Quad4TL
from solidum.elements.truss import Truss2DCorot
from solidum.materials.damage_tension_compression_2d import TensionCompressionDamage2D
from solidum.materials.elastic import Elastic1D
from solidum.materials.elastic_2d import Elastic2D
from solidum.materials.fixed_smeared_crack_2d import FixedSmearedCrack2D
from solidum.materials.plastic_1d import Elastoplastic1D
from solidum.materials.von_mises_2d import VonMises2D
from solidum.math.solvers import NewtonNewmarkSolver


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.INFO)
    yield
    logging.disable(logging.NOTSET)


# --- Modelos ------------------------------------------------------------------


def _placa(material, batch, cls=Quad4, nx=4, ny=2):
    """Voladizo de nx×ny elementos de 2 × 0.5 m, 0.1 de espesor, empotrado en x = 0."""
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
            dom.add_element(cls(eid, nodes, material, thickness=0.1))
            eid += 1
    for j in range(ny + 1):
        ids[0, j].fix_dof("ux", 0.0)
        ids[0, j].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    tip = [ids[nx, j] for j in range(ny + 1)]
    return dom, Assembler(dom, batch=batch), tip


def _punta(dom, tip, fy, fx=0.0):
    F = np.zeros(dom.total_dofs)
    for nd in tip:
        F[nd.dofs["uy"]] += fy / len(tip)
        F[nd.dofs["ux"]] += fx / len(tip)
    return F


def _plastica():
    return VonMises2D(E=2.0e11, nu=0.3, sigma_y=2.0e8, H=2.0e9, hypothesis="plane_strain")


def _etapa_plastica(batch):
    """Voladizo de acero plastificado en el empotramiento (carga de punta 1.4
    veces la de primera fluencia) y una perturbación estática sobre él."""
    dom, asm, tip = _placa(_plastica(), batch)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=6),
                    F_applied=_punta(dom, tip, -1.15e6))
    return dom, asm, tip, r


def _perturbacion(dom, asm, previous, F):
    return solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F,
                       previous=previous)


# --- Captura y respuesta afín de cada punto -----------------------------------


@pytest.mark.parametrize("batch", [True, False], ids=["familias", "por_elemento"])
def test_la_captura_da_la_rigidez_y_la_fuerza_de_la_ley_real_en_la_base(batch):
    """K_b y F_int(u_b) de la base capturada son, bit a bit, los de la ley real
    con el estado confirmado e incremento nulo (la rigidez del ADR 0031): la
    linealización por punto no cambia ningún resultado del paso A."""
    dom, asm, tip, r = _etapa_plastica(batch)
    K_r, F_r = asm.assemble_non_linear_system(r.U)
    K_r, F_r = K_r.copy(), np.array(F_r)
    p = _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e4))
    base = p.linearization
    assert base is not None and not base.virgin
    assert np.array_equal(base.K.toarray(), K_r.toarray())
    assert np.array_equal(base.F_int, F_r)


@pytest.mark.parametrize("batch", [True, False], ids=["familias", "por_elemento"])
def test_con_la_base_capturada_el_modelo_responde_con_su_linealizacion(batch):
    """Tras la perturbación, reevaluar el modelo con un incremento que con la
    ley real descargaría y volvería a plastificar da F = F_b + K_b·ΔU y K = K_b
    al redondeo, sin tocar variables internas; al retirar la base, la ley real
    vuelve. Antes del paso B-i, la reevaluación usaba la ley real."""
    dom, asm, tip, r = _etapa_plastica(batch)
    p = _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e4))
    base = p.linearization
    dU = -2.5 * r.U                       # descarga y plastifica al otro lado
    K, F = asm.assemble_non_linear_system(r.U + dU, linearized=True)
    escala = np.max(np.abs(base.K.data))
    np.testing.assert_allclose(K.toarray(), base.K.toarray(), rtol=0, atol=1e-12 * escala)
    F_lin = base.F_int + base.K @ dU
    np.testing.assert_allclose(F, F_lin, rtol=0, atol=1e-10 * np.max(np.abs(F_lin)))
    for el in dom.elements.values():
        for g in range(el.state.num_ip):
            np.testing.assert_array_equal(el.state.vars_trial[g]["eps_p"],
                                          el.state.vars[g]["eps_p"])
    asm.begin_analysis(None, by="la prueba")
    _, F_real = asm.assemble_non_linear_system(r.U + dU)
    assert np.max(np.abs(F_real - F_lin)) > 1e-2 * np.max(np.abs(F_lin))


def test_familias_y_camino_por_elemento_dan_la_misma_linealizacion_en_la_base():
    """Las filas de la base de una familia (kernel de captura y kernel afín por
    punto) y el registro de los elementos sueltos dan la misma respuesta."""
    salidas = []
    for batch in (True, False):
        dom, asm, tip, r = _etapa_plastica(batch)
        _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e4))
        salidas.append(asm.assemble_non_linear_system(-1.5 * r.U, linearized=True)[1])
    np.testing.assert_allclose(salidas[0], salidas[1], rtol=0,
                               atol=1e-10 * np.max(np.abs(salidas[1])))


def test_un_elemento_de_una_familia_ve_las_filas_de_la_base():
    """``elem.compute_gauss_state(U)`` de un elemento en familia ve la misma
    linealización que ``Family.gauss_state(U)`` (revisión del plan del paso B,
    hallazgo 5): σ = σ_b + D_b·(ε − ε_b) con las filas de la base."""
    dom, asm, tip, r = _etapa_plastica(True)
    _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e4))
    fam = asm.families[0]
    U = -2.0 * r.U
    gs = fam.gauss_state(U)
    n = fam.n_sigma
    rows = fam.base_rows
    for i, el in enumerate(fam.elements):
        own = el.compute_gauss_state(U)
        np.testing.assert_allclose(own["stress"], gs["stress"][i], rtol=1e-12,
                                   atol=1e-6)
        for g in range(fam.n_gp):
            row = rows[i * fam.n_gp + g]
            esperado = row[n:2 * n] + row[2 * n:].reshape(n, n) @ (own["strain"][g] - row[:n])
            np.testing.assert_allclose(own["stress"][g], esperado, rtol=1e-12, atol=1e-6)


def test_tras_la_captura_el_estado_de_prueba_es_el_confirmado():
    """Revisión del plan del paso B, hallazgo 12: el estado de prueba es q_b."""
    for batch in (True, False):
        dom, asm, tip, r = _etapa_plastica(batch)
        _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e4))
        for el in dom.elements.values():
            for g in range(el.state.num_ip):
                np.testing.assert_array_equal(np.asarray(el.state.stresses_trial[g]),
                                              np.asarray(el.state.stresses[g]))
                for k, v in el.state.vars[g].items():
                    np.testing.assert_array_equal(np.asarray(el.state.vars_trial[g][k]),
                                                  np.asarray(v))


def test_retirar_la_base_capturada_suelta_las_filas_y_los_registros():
    """Revisión del plan del paso B, hallazgo 13: un análisis no lineal
    posterior retira la base, y con ella las filas de las familias y las
    vistas de los elementos."""
    for batch in (True, False):
        dom, asm, tip, r = _etapa_plastica(batch)
        _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e4))
        assert any(el.linearization is not None for el in dom.elements.values())
        solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                    F_applied=_punta(dom, tip, -1.0e3), previous=r)
        assert all(fam.base_rows is None and not fam.linearized for fam in asm.families)
        assert all(el.linearization is None for el in dom.elements.values())


def test_los_registros_por_punto_son_compactos():
    """Revisión del plan del paso B, hallazgo 8: una fila ``[x_b, y_b, vec(D_b)]``
    por punto, sin copias; una ley escalar devuelve escalares; las familias,
    una vista compartida sobre sus filas."""
    rec = PointRecords(4)
    rec.put(2, np.arange(3.0), np.arange(3.0) + 10, np.eye(3))
    assert rec.data.shape == (4, 15) and 2 in rec and 1 not in rec
    x, y, D = rec[2]
    np.testing.assert_array_equal(y, [10.0, 11.0, 12.0])
    assert np.shares_memory(D, rec.data)
    esc = PointRecords(2)
    esc.put(0, np.array([1e-3]), 2.0e8, 2.0e11)
    assert esc[0] == (1e-3, 2.0e8, 2.0e11)
    dom, asm, tip, r = _etapa_plastica(True)
    _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e4))
    fam = asm.families[0]
    # Una vista por familia, compartida, sobre las filas sin copia (revisión
    # del diff de B-i, hallazgo 4).
    vistas = {id(el.linearization) for el in fam.elements}
    assert len(vistas) == 1
    el = fam.elements[3]
    _, sigma_b, D_b = el.linearization.material_record(el, 1)
    assert np.shares_memory(D_b, fam.base_rows)
    np.testing.assert_array_equal(sigma_b, fam.base_rows[3 * fam.n_gp + 1, 3:6])


# --- Componente fuera del plano -----------------------------------------------


def _dano_traccion_plano():
    """Probeta de 0.1 × 0.1 m en deformación plana con daño de tracción (dos
    Quad4), estirada en x hasta dos veces la deformación de pico."""
    mat = TensionCompressionDamage2D(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0,
                                     hypothesis="plane_strain")
    return mat


def _probeta_danada(batch):
    dom = Domain()
    xs, ys = [0.0, 0.05, 0.1], [0.0, 0.1]
    nd = {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            nd[i, j] = dom.add_node(1 + i + 3 * j, [x, y])
    mat = _dano_traccion_plano()
    for i in range(2):
        dom.add_element(Quad4(i + 1, [nd[i, 0], nd[i + 1, 0], nd[i + 1, 1], nd[i, 1]], mat,
                              thickness=0.1))
    nd[0, 0].fix_dof("uy", 0.0)
    for j in range(2):
        nd[0, j].fix_dof("ux", 0.0)
    nd[2, 0].fix_dof("uy", 0.0)
    delta = 2.0e-5
    for j in range(2):
        nd[2, j].fix_dof("ux", delta)
    dom.generate_equation_numbers()
    asm = Assembler(dom, batch=batch)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=8),
                    F_applied=np.zeros(dom.total_dofs))
    return dom, asm, nd, r


@pytest.mark.parametrize("batch", [True, False], ids=["familias", "por_elemento"])
def test_sigma_zz_con_la_base_capturada_es_la_linealizacion_de_la_formula(batch):
    """Con daño de tracción (d⁺ > 0) la fórmula de σ_zz no es afín en σ: con la
    base capturada, el acceso único da g(σ_b, q_b) + J_b·(σ − σ_b) (ADR 0048
    punto 4), no g(σ, q_b). Antes del paso B-i daba g(σ, q_b)."""
    dom, asm, nd, r = _probeta_danada(batch)
    el = dom.elements[1]
    assert el.state.vars[0]["damage_t"] > 0.1
    _perturbacion(dom, asm, r, np.zeros(dom.total_dofs))
    mat = el.material
    sigma_b = np.asarray(el.state.stresses[0], dtype=float)
    q_b = el.state.vars[0]
    sigma = np.array([-2.0, 0.7, 0.9]) * abs(sigma_b[0])     # cambia los signos
    esperado = (mat.out_of_plane_stress(sigma_b, q_b)
                + mat.out_of_plane_stress_tangent(sigma_b, q_b) @ (sigma - sigma_b))
    real = mat.out_of_plane_stress(sigma, q_b)
    assert abs(real - esperado) > 0.05 * abs(esperado)
    if batch:
        fam = asm.families[0]
        got = fam.points_out_of_plane_stress(sigma[None, :], np.array([0]))[0]
    else:
        got = el.point_out_of_plane_stress(0, sigma)
    assert got == pytest.approx(esperado, rel=1e-6, abs=1e-6 * abs(esperado))


def _estados_aleatorios(rng, n, d_c_cero=False):
    sig = rng.standard_normal((n, 3)) * 3.0e6
    d_t = rng.uniform(0.0, 0.95, n)
    d_c = np.zeros(n) if d_c_cero else rng.uniform(0.0, 0.9, n)
    return sig, d_t, d_c


@pytest.mark.parametrize("material,vars_de", [
    (TensionCompressionDamage2D(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0,
                                hypothesis="plane_strain"),
     lambda dt, dc: {"damage_t": dt, "damage_c": dc}),
    (FixedSmearedCrack2D(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0, hypothesis="plane_strain"),
     lambda dt, dc: {"damage_c": dc}),
], ids=["TensionCompressionDamage2D", "FixedSmearedCrack2D"])
def test_la_tangente_fuera_del_plano_es_la_derivada_de_la_formula(material, vars_de):
    """J_b = ∂σ_zz/∂σ con las variables fijas, frente a diferencias centrales
    lejos de los cambios de rama (signo de los principales y de σ̄_zz), por
    punto y por arreglos."""
    rng = np.random.default_rng(11)
    sig, d_t, d_c = _estados_aleatorios(rng, 400)
    d_c[::5] = 0.0
    probados = 0
    for s, dt, dc in zip(sig, d_t, d_c):
        q = vars_de(dt, dc)
        r_ = np.hypot(0.5 * (s[0] - s[1]), s[2])
        m = 0.5 * (s[0] + s[1])
        if min(abs(m + r_), abs(m - r_)) < 2e-3 * abs(s).max():
            continue
        if abs(material.out_of_plane_stress(s, q)) < 2e-3 * abs(s).max():
            continue
        J = material.out_of_plane_stress_tangent(s, q)
        h = 1e-6 * abs(s).max()
        fd = np.array([(material.out_of_plane_stress(s + h * e, q)
                        - material.out_of_plane_stress(s - h * e, q)) / (2 * h)
                       for e in np.eye(3)])
        np.testing.assert_allclose(J, fd, rtol=1e-6, atol=1e-8)
        probados += 1
    assert probados > 200
    S = np.zeros((len(sig), material.STATE_SCHEMA and sum(
        int(np.prod(sh)) if sh else 1 for sh in material.STATE_SCHEMA.values())))
    from solidum.math.batch.schema import StateSchema
    schema = StateSchema(material.STATE_SCHEMA)
    for i, (dt, dc) in enumerate(zip(d_t, d_c)):
        schema.pack({**material.initial_state(), **vars_de(dt, dc)}, S[i])
    Jb = material.batch_out_of_plane_stress_tangent(sig, S)
    Jp = np.array([material.out_of_plane_stress_tangent(s, vars_de(dt, dc))
                   for s, dt, dc in zip(sig, d_t, d_c)])
    np.testing.assert_allclose(Jb, Jp, rtol=1e-14, atol=0)


@pytest.mark.parametrize("material,vars_", [
    (TensionCompressionDamage2D(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0,
                                hypothesis="plane_strain"),
     {"damage_t": 0.4, "damage_c": 0.3}),
    (FixedSmearedCrack2D(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0, hypothesis="plane_strain"),
     {"damage_c": 0.3}),
], ids=["TensionCompressionDamage2D", "FixedSmearedCrack2D"])
def test_con_esfuerzo_nulo_la_tangente_fuera_del_plano_es_la_de_todo_sector(material, vars_):
    """Verificación del teórico del 2026-12-16, hallazgo 1: una base con
    esfuerzo exactamente nulo en un punto dañado (descargado a ε = 0). Con
    σ = 0 la derivada de σ_zz es ν·[1, 1, 0] en todo sector (tracción y
    compresión biaxiales, uniaxial): la tangente no mezcla ramas (antes, en
    FixedSmearedCrack2D, (1 − d⁻)·ν·[1, 1, 0])."""
    J = material.out_of_plane_stress_tangent(np.zeros(3), vars_)
    np.testing.assert_allclose(J, [0.2, 0.2, 0.0], rtol=1e-14, atol=0)
    for d in ([1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]):
        h = 1.0e3 * np.asarray(d)
        derivada = material.out_of_plane_stress(h, vars_) / 1.0e3
        assert derivada == pytest.approx(J @ np.asarray(d), rel=1e-12)


def test_el_gradiente_de_la_suma_ponderada_no_divide_por_cero():
    """Verificación del teórico del 2026-12-16, hallazgo 2: con r = 0 (los dos
    principales iguales) el ayudante no divide por r, aunque los pesos difieran."""
    from solidum.materials._plane_strain import weighted_principal_sum_gradient
    g = weighted_principal_sum_gradient(np.array([1.0, 2.0]), np.array([1.0, 0.0]),
                                        np.array([0.0, 0.0]), np.array([1.0, 1.0]),
                                        np.array([2.0, 2.0]))
    assert np.all(np.isfinite(g))
    np.testing.assert_allclose(g[0], [1.5, 1.5, 0.0])


def test_un_material_sin_declaracion_fuera_del_plano_es_error_con_base_capturada():
    """Sin OUT_OF_PLANE_AFFINE ni tangente, la componente fuera del plano con
    una base capturada no se puede linealizar: error con lo que hay que hacer
    (revisión del plan del paso B, pregunta 4: «sin declaración = afín», no)."""
    class SinDeclarar(Material):
        STRAIN_DIM = 3
        STATE_SCHEMA = {}

        def compute_state(self, strain, state_vars=None):
            return np.zeros(3), np.eye(3), None

        def out_of_plane_stress(self, sigma, state_vars=None):
            return float(abs(sigma[0]))

    mat = SinDeclarar()
    assert out_of_plane_linearization(mat, "stress") is None
    from test_constitutive_hooks import _construir_caso
    el = _construir_caso("Quad4", "fabrica")
    el.material = mat
    vista = ElementLinearization(1, zero_base=False, capturing=False, n_points=4,
                                 u_b=np.zeros(8))
    vista.material.put(0, np.zeros(3), np.ones(3), np.eye(3))
    el._linearization = vista
    try:
        with pytest.raises(TypeError, match="OUT_OF_PLANE_AFFINE"):
            el.point_out_of_plane_stress(0, np.ones(3))
    finally:
        el._linearization = None


# --- Cinemática no lineal: desarrollo de Taylor (punto 6) ---------------------


def _columna_corrotacional(density=0.0, n=8):
    dom = Domain()
    mat = Elastic1D(E=2.0e11, density=density)
    nodes = [dom.add_node(i + 1, [0.0, i * 4.0 / n]) for i in range(n + 1)]
    for k in range(n):
        dom.add_element(Frame2DEulerCorot(k + 1, [nodes[k], nodes[k + 1]], material=mat,
                                          A=1.0e-2, I=1.0e-5))
    for d in ("ux", "uy", "rz"):
        nodes[0].fix_dof(d, 0.0)
    dom.generate_equation_numbers()
    return dom, nodes[-1]


def _carga(dom, items):
    F = np.zeros(dom.total_dofs)
    for node, dof, value in items:
        F[node.dofs[dof]] += value
    return F


def test_las_salidas_de_un_corrotacional_sobre_la_base_son_las_del_modelo_linealizado():
    """Columna corrotacional con P-Δ: tras la perturbación, ``internal_forces``,
    ``nodal_forces`` y ``stored_energy`` del elemento en U son las del
    desarrollo de Taylor en la base (las de la perturbación: f_b + K_b·Δu con el
    giro de ejes; E_b + f_b·Δu + ½·Δuᵀ·K_b·Δu), y en U = u_b las del estado
    confirmado. Antes del paso B-i eran las de la cinemática completa con la
    ley real: un valor de ningún modelo."""
    dom, tip = _columna_corrotacional()
    asm = Assembler(dom)
    Pcr = np.pi ** 2 * 2.0e11 * 1.0e-5 / (4 * 4.0 ** 2)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=5),
                    F_applied=_carga(dom, [(tip, "uy", -0.6 * Pcr), (tip, "ux", 0.02 * Pcr)]))
    antes = {i: (el.internal_forces(r.U), el.stored_energy(r.U), el.nodal_forces(r.U))
             for i, el in dom.elements.items()}
    p = _perturbacion(dom, asm, r, _carga(dom, [(tip, "ux", 0.05 * Pcr)]))
    dU = p.U - r.U
    for i, el in dom.elements.items():
        idx = el.get_global_dof_indices()
        ef = el.internal_forces(p.U, equivalent_load=p.equivalent_loads.get(i))
        for c, v in p.element_forces[i].components.items():
            np.testing.assert_allclose(ef.components[c], v, rtol=1e-12,
                                       atol=1e-9 * np.max(np.abs(v)))
        K_b, f_b = el.linearization.base_response(el)
        du = dU[idx]
        np.testing.assert_allclose(el.nodal_forces(p.U), f_b + K_b @ du, rtol=1e-12,
                                   atol=1e-9 * np.max(np.abs(f_b)))
        E_b = antes[i][1]
        assert el.stored_energy(p.U) == pytest.approx(
            E_b + f_b @ du + 0.5 * du @ (K_b @ du), rel=1e-12)
        # En la base, las del estado confirmado (las de la etapa).
        assert el.stored_energy(r.U) == antes[i][1]
        np.testing.assert_array_equal(el.nodal_forces(r.U), antes[i][2])
        for c, v in antes[i][0].components.items():
            np.testing.assert_array_equal(el.internal_forces(r.U).components[c], v)
    # La cinemática completa con la ley de la base daría otra cosa.
    asm.begin_analysis(None, by="la prueba")
    el = dom.elements[1]
    completo = el.internal_forces(p.U).components["M"]
    assert np.max(np.abs(completo - p.element_forces[1].components["M"])) > 1e-6 * np.max(
        np.abs(completo))


def test_la_respuesta_linealizada_de_un_corrotacional_es_su_desarrollo_de_taylor():
    """``linearized_response`` (la que piden el ensamblador y los integradores)
    de un elemento de cinemática no lineal con una base capturada:
    (K_b, f_b + K_b·Δu), sin tocar su estado de prueba."""
    dom, tip = _columna_corrotacional()
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=3),
                    F_applied=_carga(dom, [(tip, "ux", 4.0e4)]))
    _perturbacion(dom, asm, r, _carga(dom, [(tip, "ux", 1.0e3)]))
    el = dom.elements[2]
    idx = el.get_global_dof_indices()
    u_b = r.U[idx]
    du = 0.3 * u_b + 1.0e-3
    K_b, f_b = el.linearization.base_response(el)
    antes = [np.copy(s) for s in el.state.stresses_trial]
    K, f = el.linearized_response(u_b + du)
    np.testing.assert_array_equal(K, K_b)
    np.testing.assert_allclose(f, f_b + K_b @ du, rtol=1e-13, atol=1e-9)
    for a, b in zip(antes, el.state.stresses_trial):
        np.testing.assert_array_equal(a, b)


def test_la_base_guarda_las_cargas_equivalentes_de_la_etapa():
    """Revisión del plan del paso B, hallazgo 7: el giro de ejes de las fuerzas
    internas de la base necesita sus cargas equivalentes; la base capturada
    guarda las de la etapa (estática o transitoria)."""
    dom, tip = _columna_corrotacional(density=7850.0)
    asm = Assembler(dom)
    F = asm.assemble_self_weight(np.array([0.0, -9.81])) + _carga(dom, [(tip, "ux", 2.0e4)])
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2), F_applied=F)
    assert r.equivalent_loads
    p = _perturbacion(dom, asm, r, _carga(dom, [(tip, "ux", 1.0e3)]))
    assert p.linearization.equivalent_loads.keys() == r.equivalent_loads.keys()
    for k, v in r.equivalent_loads.items():
        np.testing.assert_array_equal(p.linearization.equivalent_loads[k], v)
    for el in dom.elements.values():
        np.testing.assert_array_equal(el.linearization.equivalent_load, r.equivalent_loads[el.id])
    rt = solidum.run_transient(dom, assembler=asm, previous=r, solver=NewtonNewmarkSolver(
        asm, t_end=2.0e-3, dt=1.0e-3, F_func=lambda t: as_load_vector(F)))
    assert rt.equivalent_loads.keys() == r.equivalent_loads.keys()


# --- Lectores del estado guardado (paso C) ------------------------------------


def _armadura_de_von_mises():
    dom = Domain()
    n = [dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [1.0, 0.2]), dom.add_node(3, [2.0, 0.0])]
    mat = Elastoplastic1D(E=2.0e11, sigma_y=2.5e8, H=1.0e9)
    dom.add_element(Truss2DCorot(1, [n[0], n[1]], mat, A=1.0e-4))
    dom.add_element(Truss2DCorot(2, [n[1], n[2]], mat, A=1.0e-4))
    for k in (0, 2):
        n[k].fix_dof("ux", 0.0)
        n[k].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    return dom, n[1]


def test_el_diccionario_legado_de_un_corrotacional_solo_existe_en_la_base():
    """``compute_internal_forces`` lee el estado guardado: con una base
    capturada, en un elemento de cinemática no lineal sólo vale en U = u_b
    (revisión del plan del paso B, hallazgo 2); fuera, error que nombra el paso
    C, no un valor de ningún modelo."""
    dom, top = _armadura_de_von_mises()
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                    F_applied=_carga(dom, [(top, "uy", -2.0e3)]))
    el = dom.elements[1]
    antes = el.compute_internal_forces(r.U)
    p = _perturbacion(dom, asm, r, _carga(dom, [(top, "ux", 1.0e2)]))
    assert el.compute_internal_forces(r.U) == antes
    with pytest.raises(ValueError, match="paso C"):
        el.compute_internal_forces(p.U)


def test_la_salida_de_un_solido_tl_fuera_de_la_base_es_la_del_modelo_linealizado(tmp_path):
    """Regresión de la revisión del plan del paso B (hallazgo 2): tras un
    análisis de rigidez fija sobre una etapa TL, la salida en el estado de la
    etapa sigue funcionando y no cambia (el VTK del YAML [no lineal TL, modal]).
    Fuera de la base, desde el paso C del ADR 0048, la del modelo linealizado:
    ``F`` es la de la base y ``compute_gauss_state`` coincide con
    ``point_output`` (los valores, en ``tests/test_linearized_point_output.py``)."""
    from solidum.utils.vtk_exporter import VtkExporter
    dom, asm, tip = _placa(Elastic2D(E=2.0e9, nu=0.3, density=1.0e3), True, cls=Quad4TL)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                    F_applied=_punta(dom, tip, -4.0e5))
    el = dom.elements[1]
    antes = el.point_output(r.U)
    solidum.run_modal(dom, assembler=asm, n_modes=2, previous=r)
    despues = el.point_output(r.U)
    for k in antes:
        np.testing.assert_array_equal(antes[k], despues[k])
    VtkExporter(dom).export(str(tmp_path / "etapa.vtu"), r.U)
    p = _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e3))
    fuera = el.point_output(p.U)
    np.testing.assert_array_equal(fuera["F"], antes["F"])
    assert np.max(np.abs(fuera["stress"] - antes["stress"])) > 0.0
    gs = el.compute_gauss_state(p.U)
    np.testing.assert_array_equal(gs["stress"], fuera["stress"][:, [0, 1, 3]])
    np.testing.assert_array_equal(gs["stress_zz"], fuera["stress"][:, 2])
    np.testing.assert_array_equal(gs["strain"], fuera["strain"])
    # Las salidas del modelo linealizado: fuerzas nodales y energía.
    K_b, f_b = el.linearization.base_response(el)
    du = (p.U - r.U)[el.get_global_dof_indices()]
    np.testing.assert_allclose(el.nodal_forces(p.U), f_b + K_b @ du, rtol=1e-12,
                               atol=1e-9 * np.max(np.abs(f_b)))


# --- Elementos con estado propio (hallazgo 3) ---------------------------------


class _Quad4ConEstadoPropio(Quad4):
    """Un Quad4 que declara estado propio (como la discontinuidad embebida):
    no se linealiza en una base capturada."""
    OWN_STATE = True

    def commit_state(self) -> None:
        super().commit_state()


def test_un_elemento_con_estado_propio_admite_la_base_capturada_pero_no_reevaluarse_fuera():
    """Revisión del plan del paso B, hallazgo 3: con una base capturada, el
    elemento con estado propio recibe sólo una vista de guarda (K_b como en el
    paso A, el análisis corre) y reevaluarlo fuera de u_b es error; en u_b, su
    evaluación es la de la etapa."""
    dom, asm, tip = _placa(_plastica(), False, cls=_Quad4ConEstadoPropio)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                    F_applied=_punta(dom, tip, -1.15e6))
    el = dom.elements[1]
    antes = el.compute_gauss_state(r.U)
    p = _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e4))
    assert el.linearization is not None and el.linearization.guard_only
    despues = el.compute_gauss_state(r.U)
    np.testing.assert_array_equal(antes["stress"], despues["stress"])
    with pytest.raises(ValueError, match="estado propio"):
        el.compute_gauss_state(p.U)
    with pytest.raises(ValueError, match="estado propio"):
        el.compute_element_state(p.U[el.get_global_dof_indices()])
    with pytest.raises(ValueError, match="estado propio"):
        el.linearized_response(p.U[el.get_global_dof_indices()])


def test_la_guarda_del_estado_propio_cubre_las_evaluaciones_heredadas():
    """La guarda se pone al definir la clase, también sobre los métodos que un
    elemento con estado propio hereda de un padre que no lo tiene."""
    for nombre in ("compute_element_state", "compute_gauss_state"):
        assert getattr(getattr(_Quad4ConEstadoPropio, nombre), "_own_state_guard", False)
        assert not getattr(getattr(Quad4, nombre), "_own_state_guard", False)
    assert not hasattr(Element.compute_element_state, "_own_state_guard")


def test_la_guarda_del_estado_propio_respeta_la_firma_del_metodo():
    """Revisión del diff de B-i, hallazgo 5 (a): llamar a la evaluación con los
    desplazamientos por nombre funciona igual que sin la guarda."""
    dom, asm, tip = _placa(_plastica(), False, cls=_Quad4ConEstadoPropio)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2),
                    F_applied=_punta(dom, tip, -6.0e5))
    el = dom.elements[1]
    u_b = r.U[el.get_global_dof_indices()]
    K1, f1 = el.compute_element_state(u_e=u_b)
    p = _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e4))
    K2, f2 = el.compute_element_state(u_e=u_b)
    np.testing.assert_array_equal(f1, f2)
    with pytest.raises(ValueError, match="estado propio"):
        el.compute_element_state(u_e=p.U[el.get_global_dof_indices()])
    with pytest.raises(ValueError, match="estado propio"):
        el.compute_gauss_state(U_global=p.U)


def test_toda_clase_con_estado_propio_tiene_la_guarda():
    """Revisión del diff de B-i, hallazgo 5 (c): en toda subclase de Element
    con OWN_STATE (del paquete y de los módulos de usuario, registrada o no),
    sus evaluaciones llevan la guarda de la base capturada."""
    from test_constitutive_hooks import _cargar_modulos_de_usuario, _subclases
    _cargar_modulos_de_usuario()
    con_estado = [k for k in _subclases(Element) if getattr(k, "OWN_STATE", False)]
    assert any(k.__name__ == "CST_Embedded2D" for k in con_estado)
    for k in con_estado:
        for nombre in ("compute_element_state", "compute_gauss_state"):
            metodo = getattr(k, nombre, None)
            if metodo is None or getattr(metodo, "__isabstractmethod__", False):
                continue
            assert getattr(metodo, "_own_state_guard", False), (k.__qualname__, nombre)


@pytest.mark.parametrize("batch", [True, False], ids=["familias", "por_elemento"])
def test_un_fallo_al_capturar_la_base_no_deja_nada_instalado(batch, monkeypatch):
    """Revisión del diff de B-i, hallazgo 10: la captura es atómica; un fallo
    en su pasada deja el modelo sin base, sin filas y sin vistas."""
    dom, asm, tip, r = _etapa_plastica(batch)

    def falla(self, U, **kw):
        raise RuntimeError("fallo de prueba")

    monkeypatch.setattr(Assembler, "assemble_non_linear_system", falla)
    with pytest.raises(RuntimeError, match="fallo de prueba"):
        _perturbacion(dom, asm, r, _punta(dom, tip, -1.0e4))
    monkeypatch.undo()
    assert asm.linearization_base is None
    assert all(fam.base_rows is None and not fam.linearized for fam in asm.families)
    assert all(el.linearization is None for el in dom.elements.values())


def test_el_coste_de_las_salidas_de_taylor_no_depende_del_tamano_del_modelo():
    """Revisión del diff de B-i, hallazgo 1: las salidas de Taylor de un
    elemento usan sólo vectores locales. Con un vector global de 3·10⁶ grados
    de libertad, copiarlo por elemento costaba ~12 ms; aquí cada salida lee
    sólo los del elemento (se comprueba que ninguna toca el resto)."""
    dom, tip = _columna_corrotacional()
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=3),
                    F_applied=_carga(dom, [(tip, "ux", 4.0e4)]))
    p = _perturbacion(dom, asm, r, _carga(dom, [(tip, "ux", 1.0e3)]))

    class SoloIndexable:
        """Un U global que sólo admite leer los grados de libertad de un
        elemento (``U[idx]``): copiarlo o recorrerlo entero falla."""
        def __init__(self, U):
            self._U = U

        def __getitem__(self, idx):
            return self._U[idx]

    el = dom.elements[2]
    U = SoloIndexable(p.U)
    esperado = (el.nodal_forces(p.U), el.stored_energy(p.U),
                el.internal_forces(p.U, p.equivalent_loads.get(el.id)))
    np.testing.assert_array_equal(el.nodal_forces(U), esperado[0])
    assert el.stored_energy(U) == esperado[1]
    for c, v in el.internal_forces(U, p.equivalent_loads.get(el.id)).components.items():
        np.testing.assert_array_equal(v, esperado[2].components[c])


def test_una_familia_de_otra_formulacion_no_se_linealiza_sobre_una_etapa():
    """Revisión del diff de B-i, hallazgo 6: las filas de la base valen para
    pequeñas deformaciones; otra formulación por lotes (ADR 0046, paso 2) da
    un error claro en vez de un desarrollo de Taylor sin u_b."""
    dom, asm, tip, r = _etapa_plastica(True)
    fam = asm.families[0]
    fam.element_class = type("Quad4LotesNoLineal", (Quad4,), {"GEOMETRICALLY_NONLINEAR": True})
    with pytest.raises(NotImplementedError, match="ADR 0046"):
        fam.install_point_linearization(1, np.zeros((fam.n_elements * fam.n_gp, 15)), r.U)
