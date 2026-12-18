"""Salida por arreglos de las familias en Lagrangiano total (ADR 0046, paso 3).

Las plantillas por elemento de ``elements/solid_tl/_shared.py`` son la
referencia: los accesos de la familia (``point_output``,
``output_point_stresses``, ``gauss_state``, ``energy_and_forces``,
``small_strain_measures``) deben dar lo mismo en cada casilla de la tabla de
despacho de la §1 del plan del paso 3 (sin base, base virgen dentro y fuera de
su registro, base capturada en la base y fuera de ella, y mezcladas dentro de
una familia), con lecturas de prueba y confirmadas. Además: serie = paralelo y
subconjuntos = total bit a bit, el mismo resultado con muchos trozos de
memoria, pureza (ningún acceso toca el estado ni la matriz global), escalado
con espesor y módulo ≠ 1 (Reglas §6), base poco girada (revisión del
arquitecto, hallazgo 1), las dos listas de métodos propios, el contrato fuera
del plano de los materiales, el elemento invertido, los lectores por lotes =
por elemento y las energías por zona con TL.
"""
import csv
import logging

import numpy as np
import pytest

import solidum
from solidum.core.element import ElementInversionError
from solidum.elements.solid_tl import Hex8TL, Quad4TL, Quad8TL, Tet10TL, Tri3TL
from solidum.materials.elastic_2d import Elastic2D
from solidum.materials.elastic_3d import Elastic3D
from solidum.materials.von_mises_2d import VonMises2D
from solidum.materials.von_mises_3d import VonMises3D
from solidum.math.assembly import Assembler
from solidum.math.batch import family_of, gauss_states, output_family_of
from solidum.math.batch.family import (
    _OWN_OUTPUT_METHODS,
    _OWN_STATE_METHODS,
    element_is_batchable,
)
from solidum.registry import ElementRegistry

from test_solid_tl_batch import NAMES, assert_close, big_rotation_field, mesh_of

E_MOD = 2.0e10


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def material(d, kind, hypothesis="plane_strain"):
    if kind == "elastic":
        return (Elastic2D(E_MOD, 0.2, hypothesis=hypothesis) if d == 2
                else Elastic3D(E_MOD, 0.2))
    return (VonMises2D(E_MOD, 0.2, sigma_y=2.0e7, H=2.0e9, hypothesis=hypothesis) if d == 2
            else VonMises3D(E_MOD, 0.2, sigma_y=2.0e7, H=2.0e9))


def model(cls, kind, hypothesis="plane_strain", **asm_kw):
    d = len(cls.DOF_NAMES)
    dom = mesh_of(cls, material(d, kind, hypothesis))
    asm = Assembler(dom, batch=True, **asm_kw)
    return dom, asm, d


def stage(dom, asm, d, theta=65.0, strain=4.0e-3):
    """Estado confirmado en ``U1`` (giro finito y estiramiento: plastifica con
    VonMises) y estado de prueba en ``U2``, otro campo."""
    U1 = big_rotation_field(dom, d, theta=theta, strain=strain, seed=7)
    asm.assemble_non_linear_system(U1)
    asm.commit_all_states()
    U2 = big_rotation_field(dom, d, theta=theta + 3.0, strain=1.3 * strain, seed=8)
    asm.assemble_non_linear_system(U2)
    return U1, U2


def moved(U, dom, fraction=0.5, seed=3, scale=1.0e-4):
    """``U`` con los nodos de la mitad izquierda movidos: unos elementos fuera
    del registro y otros dentro (despacho mixto en una familia)."""
    rng = np.random.default_rng(seed)
    V = np.array(U, copy=True)
    xs = np.array([n.coordinates[0] for n in dom.nodes.values()])
    cut = np.inf if fraction >= 1.0 else np.quantile(xs, fraction)
    for node in dom.nodes.values():
        if node.coordinates[0] < cut:
            for dof in node.dofs.values():
                V[dof] += scale * rng.standard_normal()
    return V


def sentinels(asm):
    fam = asm.families[0]
    st = fam.state
    return (st.S_trial.copy(), st.S_committed.copy(), st.sig_trial.copy(),
            st.sig_committed.copy(), st.linearized_trial.copy(), st.flags.copy(),
            asm._data.copy())


def check_pure(asm, before):
    for a, b in zip(before, sentinels(asm)):
        np.testing.assert_array_equal(a, b)


def compare(fam, U, trial, rtol=1e-12, energy=True):
    """Cada acceso de la familia frente a la plantilla de cada miembro."""
    n_gp = fam.n_gp
    po = fam.point_output(U, None, trial)
    ops = fam.output_point_stresses(U, None, trial)
    E_e, f_e = fam.energy_and_forces(U, trial)
    sm = fam.small_strain_measures(U)["green_lagrange"]
    gs = fam.gauss_state(U) if not trial else None
    # Acceso único de las dos medidas por punto (serie H3): Cauchy y PK2 son
    # los de point_output, también en la familia.
    pf = fam.output_point_fields(U, None, trial, stresses=True, strains=True)
    pstr = pf.strain_measures
    assert_close(pf.stress_measures.stress, po["stress"], 0.0)
    assert_close(pf.stress_measures.pk2, po["pk2_stress"], 0.0)
    for i, el in enumerate(fam.elements):
        r = slice(i * n_gp, (i + 1) * n_gp)
        ref = el.point_output(U, trial=trial)
        assert set(ref) == set(po)
        for k in ref:
            assert_close(ref[k], po[k][r], rtol)
        assert_close(np.array(el.output_point_stresses(U, trial)), ops[r], rtol)
        ref_f = el.output_point_fields(U, trial, stresses=True, strains=True)
        ref_s = ref_f.strain_measures
        assert ref_s.planar == pstr.planar == (fam.n_sigma == 3)
        assert_close(ref_s.strain, pstr.strain[r], rtol)
        assert_close(ref_s.green_lagrange, pstr.green_lagrange[r], rtol)
        assert_close(ref_f.stress_measures.stress, pf.stress_measures.stress[r], rtol)
        assert_close(ref_f.stress_measures.pk2, pf.stress_measures.pk2[r], rtol)
        if energy:
            e = el.stored_energy(U, trial)
            assert abs(E_e[i] - e) <= rtol * max(abs(e), 1e-30) * 10, (i, E_e[i], e)
        assert_close(el.nodal_forces(U, trial), f_e[i], rtol)
        assert abs(sm[i] - el.small_strain_measures(U)["green_lagrange"]) <= rtol * sm[i]
        if gs is not None:
            g = el.compute_gauss_state(U)
            for k in g:
                if k not in ("points_natural",):
                    assert_close(g[k], gs[k][i], rtol)


# ---------------------------------------------------------------------------
# 1. Gemelos en cada casilla de la tabla
# ---------------------------------------------------------------------------

CASES = [(Quad4TL, "elastic", "plane_strain"), (Quad4TL, "plastic", "plane_strain"),
         (Quad4TL, "plastic", "plane_stress"), (Quad8TL, "plastic", "plane_stress"),
         (Tri3TL, "elastic", "plane_stress"), (Hex8TL, "plastic", None),
         (Tet10TL, "elastic", None)]
IDS = [f"{c.__name__}-{k}-{h}" for c, k, h in CASES]


@pytest.mark.parametrize("cls,kind,hypothesis", CASES, ids=IDS)
def test_sin_base_los_accesos_de_la_familia_son_las_plantillas(cls, kind, hypothesis):
    dom, asm, d = model(cls, kind, hypothesis or "plane_strain")
    U1, U2 = stage(dom, asm, d)
    fam = asm.families[0]
    before = sentinels(asm)
    for U, trial in ((U1, False), (U2, True), (U2, False)):
        compare(fam, U, trial)
    check_pure(asm, before)


@pytest.mark.parametrize("cls,kind,hypothesis", CASES, ids=IDS)
def test_con_base_virgen_dentro_fuera_y_mezclado(cls, kind, hypothesis):
    """Base virgen: el registro de prueba vale donde se evaluó el modelo por
    última vez (máscara ``lt``) y el confirmado en ``u = 0`` (máscara ``LK``);
    fuera de él, las medidas del padre. ``gauss_state``, la energía y las
    fuerzas no miran el registro."""
    dom, asm, d = model(cls, kind, hypothesis or "plane_strain")
    stage(dom, asm, d, theta=0.0, strain=2.0e-3)
    asm.install_virgin_base("prueba")
    fam = asm.families[0]
    assert fam.linearized_kinematics
    assert all(el.linearized_kinematics for el in fam.elements)
    U_lin = 1.0e-3 * big_rotation_field(dom, d, theta=0.0, strain=1.0, seed=11)
    asm.assemble_non_linear_system(U_lin, linearized=True)
    assert fam.state.linearized_trial.all()
    before = sentinels(asm)
    zero = np.zeros(dom.total_dofs)
    mixed = moved(U_lin, dom)
    off = fam._elements_off_base(mixed, np.arange(fam.n_elements), trial=True)
    assert off.any() and not off.all()
    for U, trial in ((U_lin, True), (mixed, True), (zero, False), (U_lin, False),
                     (moved(zero, dom), False)):
        compare(fam, U, trial)
    check_pure(asm, before)


@pytest.mark.parametrize("cls,kind,hypothesis", CASES, ids=IDS)
@pytest.mark.parametrize("theta,strain", [(65.0, 4.0e-3), (0.06, 2.0e-6)],
                         ids=["giro-grande", "poco-girada"])
def test_con_base_capturada_en_la_base_fuera_y_mezclado(cls, kind, hypothesis, theta, strain):
    """Base capturada sobre una etapa TL: en ``u_b`` el registro (la energía,
    el confirmado aunque se pida ``trial``); fuera, el modelo linealizado y el
    desarrollo de Taylor. La base poco girada y poco cargada (hallazgo 1 del
    arquitecto: ``F(δu) − I`` perdía hasta 6 cifras) con incrementos pequeños."""
    dom, asm, d = model(cls, kind, hypothesis or "plane_strain")
    U_b, _ = stage(dom, asm, d, theta=theta, strain=strain)
    asm.capture_base(U_b, "prueba")
    fam = asm.families[0]
    assert fam._base_kind == "captured" and not fam.linearized_kinematics
    scale = 1.0e-3 * max(strain, 1e-6)
    away = U_b + moved(np.zeros_like(U_b), dom, fraction=1.01, scale=scale, seed=21)
    # Un miembro evaluado directamente fuera de la base: su estado de prueba
    # deja de ser el confirmado (en la base, la energía lee el confirmado
    # aunque se pida ``trial``).
    el0 = fam.elements[0]
    el0.compute_element_state(el0.get_local_displacements(away))
    assert np.any(fam.state.sig_trial[:fam.n_gp] != fam.state.sig_committed[:fam.n_gp])
    before = sentinels(asm)
    mixed = moved(U_b, dom, scale=scale)
    off = fam._elements_off_base(mixed, np.arange(fam.n_elements))
    assert off.any() and not off.all()
    for U, trial in ((U_b, False), (U_b, True), (away, False), (mixed, False), (mixed, True)):
        compare(fam, U, trial)
    check_pure(asm, before)


def test_la_mascara_de_lo_confirmado_es_la_de_la_base_no_la_bandera_de_prueba():
    """Hallazgo 2: con la base virgen y el registro de prueba de una evaluación
    completa (``lt`` falso), lo confirmado se lee con la cinemática del padre."""
    dom, asm, d = model(Quad4TL, "plastic")
    stage(dom, asm, d, theta=0.0, strain=2.0e-3)
    asm.install_virgin_base("prueba")
    fam = asm.families[0]
    U = 1.0e-3 * big_rotation_field(dom, d, theta=0.0, strain=1.0, seed=11)
    asm.assemble_non_linear_system(U, linearized=True)
    # Commit de salida del estático lineal: el registro confirmado vale en U.
    asm.commit_output_stresses()
    # Una evaluación directa de dos miembros, con la cinemática completa: su
    # bandera de prueba es falsa, la de sus hermanos verdadera, y la de lo
    # confirmado (LK) verdadera para todos.
    for el in fam.elements[:2]:
        el.compute_element_state(el.get_local_displacements(U))
    lt = fam.state.linearized_trial
    assert not lt[:2].any() and lt[2:].all() and fam.linearized_kinematics
    assert not fam._elements_off_base(U, np.arange(fam.n_elements), trial=False).any()
    compare(fam, U, False)
    compare(fam, U, True)


@pytest.mark.parametrize("name", NAMES)
def test_los_diez_tl_con_base_capturada_fuera_de_la_base(name):
    cls = ElementRegistry.get(name)
    dom, asm, d = model(cls, "plastic")
    U_b, _ = stage(dom, asm, d)
    asm.capture_base(U_b, "prueba")
    compare(asm.families[0], moved(U_b, dom, scale=4.0e-6), False)


# ---------------------------------------------------------------------------
# 2. Bits: serie = paralelo, subconjuntos = total, muchos trozos
# ---------------------------------------------------------------------------

def _all_outputs(fam, U, trial):
    po = fam.point_output(U, None, trial)
    E_e, f_e = fam.energy_and_forces(U, trial)
    gs = fam.gauss_state(U)
    return ([po[k] for k in sorted(po)] + [fam.output_point_stresses(U, None, trial), E_e, f_e,
            fam.small_strain_measures(U)["green_lagrange"]]
            + [v for k, v in sorted(gs.items()) if v is not None])


@pytest.mark.parametrize("base", ["none", "virgin", "captured"])
def test_serie_paralelo_y_muchos_trozos_dan_los_mismos_bits(base):
    out = []
    for kw in ({"parallel": False}, {"parallel": True}, {"batch_memory_budget": 1}):
        dom, asm, d = model(Quad8TL, "plastic", **kw)
        U1, U2 = stage(dom, asm, d)
        U = U2
        if base == "virgin":
            asm.install_virgin_base("prueba")
            asm.assemble_non_linear_system(1e-3 * U1, linearized=True)
            U = moved(1e-3 * U1, dom)
        elif base == "captured":
            asm.capture_base(U1, "prueba")
            U = moved(U1, dom, scale=1e-5)
        fam = asm.families[0]
        if "batch_memory_budget" in kw:
            assert fam._output.chunk == 1 and fam._output.taylor_chunk == 1
        out.append(_all_outputs(fam, U, trial=base == "virgin"))
    for other in out[1:]:
        for a, b in zip(out[0], other):
            np.testing.assert_array_equal(a, b)


def test_un_subconjunto_da_los_bits_del_total():
    dom, asm, d = model(Hex8TL, "plastic")
    U_b, _ = stage(dom, asm, d)
    asm.capture_base(U_b, "prueba")
    fam = asm.families[0]
    U = moved(U_b, dom, scale=1e-5)
    sub = np.array([5, 1, 6])
    rows = (sub[:, None] * fam.n_gp + np.arange(fam.n_gp)).reshape(-1)
    full = fam.point_output(U)
    part = fam.point_output(U, rows)
    for k in full:
        np.testing.assert_array_equal(full[k][rows], part[k])
    np.testing.assert_array_equal(fam.output_point_stresses(U)[rows],
                                  fam.output_point_stresses(U, rows))
    E, f = fam.energy_and_forces(U)
    E_s, f_s = fam.energy_and_forces(U, elements=sub)
    np.testing.assert_array_equal(E[sub], E_s)
    np.testing.assert_array_equal(f[sub], f_s)
    np.testing.assert_array_equal(fam.small_strain_measures(U)["green_lagrange"][sub],
                                  fam.small_strain_measures(U, sub)["green_lagrange"])
    np.testing.assert_array_equal(fam.nodal_forces(U, elements=sub), f_s)
    np.testing.assert_array_equal(fam.stored_energies(U, elements=sub), E_s)


def test_las_fuerzas_del_estado_de_prueba_son_las_del_ensamblaje_bit_a_bit():
    """``nodal_forces`` con el ``S`` de la evaluación en ``U`` suma como el
    kernel de la evaluación: ``F_int`` del ensamblaje bit a bit."""
    dom, asm, d = model(Quad4TL, "plastic")
    _, U2 = stage(dom, asm, d)
    _, F_int = asm.assemble_non_linear_system(U2)
    fam = asm.families[0]
    f = fam.nodal_forces(U2, trial=True)
    F = np.bincount(fam.dof_indices.reshape(-1), weights=f.reshape(-1), minlength=F_int.size)
    np.testing.assert_array_equal(F, F_int)


# ---------------------------------------------------------------------------
# 3. Escalado con espesor y módulo ≠ 1 (Reglas §6, ADR 0010)
# ---------------------------------------------------------------------------

def test_energia_y_fuerzas_escalan_con_el_espesor_y_el_modulo():
    res = {}
    for thick, E in ((1.0, 1.0), (0.3, 1.0), (1.0, 7.0)):
        mat = Elastic2D(E, 0.2, hypothesis="plane_stress")
        from solidum.mesh.structured import structured_mesh
        mesh = structured_mesh(Quad4TL, (3, 2), size=(1.0, 0.8), material=mat, thickness=thick)
        dom = mesh.domain
        dom.generate_equation_numbers()
        asm = Assembler(dom, batch=True)
        U = big_rotation_field(dom, 2, theta=50.0, strain=3e-3)
        asm.assemble_non_linear_system(U)
        asm.commit_all_states()
        fam = asm.families[0]
        res[(thick, E)] = fam.energy_and_forces(U)
        el = fam.elements[2]
        assert abs(res[(thick, E)][0][2] - el.stored_energy(U)) <= 1e-12 * el.stored_energy(U)
    E1, f1 = res[(1.0, 1.0)]
    for (thick, E), (E_e, f_e) in res.items():
        assert_close(thick * E * E1, E_e, rtol=1e-12)
        assert_close(thick * E * f1, f_e, rtol=1e-12)


# ---------------------------------------------------------------------------
# 4. Dos listas de métodos propios (ADR 0020, P8; hallazgo 4)
# ---------------------------------------------------------------------------

def _subclass(method):
    return type(f"Quad4TLCon_{method}", (Quad4TL,),
                {method: getattr(Quad4TL, method)})


@pytest.mark.parametrize("method", _OWN_OUTPUT_METHODS)
def test_una_subclase_que_redefine_una_salida_ensambla_por_lotes_y_su_salida_va_por_elemento(
        method):
    dom = mesh_of(Quad4TL, material(2, "elastic"))
    cls = _subclass(method)
    for el in dom.elements.values():
        el.__class__ = cls
    assert element_is_batchable(next(iter(dom.elements.values())))
    asm = Assembler(dom, batch=True)
    U = big_rotation_field(dom, 2)
    asm.assemble_non_linear_system(U)
    asm.commit_all_states()
    fam = asm.families[0]
    el = fam.elements[0]
    assert family_of(el) is fam and output_family_of(el) is None
    assert not fam.reads_output_by_arrays
    with pytest.raises(NotImplementedError, match="redefine un método de salida"):
        fam.point_output(U)
    gs = gauss_states(dom, U)
    assert_close(el.compute_gauss_state(U)["stress"], gs[el.id]["stress"], rtol=0.0)


def test_una_subclase_de_quad4_que_redefine_su_salida_se_lee_por_elemento():
    """El hueco previo al paso 3: una subclase de ``Quad4`` que redefinía
    ``compute_gauss_state`` veía su salida calculada como la de ``Quad4`` (la
    familia la leía con su kernel de puntos)."""
    from solidum.elements.solid_2d.quad4 import Quad4

    def doubled(self, U):
        out = Quad4.compute_gauss_state(self, U)
        out["stress"] = 2.0 * out["stress"]
        return out
    cls = type("Quad4Doble", (Quad4,), {"compute_gauss_state": doubled})
    dom = mesh_of(Quad4, material(2, "elastic"))
    for el in dom.elements.values():
        el.__class__ = cls
    asm = Assembler(dom, batch=True)
    U = 1e-3 * big_rotation_field(dom, 2, theta=0.0, strain=1.0)
    asm.assemble_non_linear_system(U)
    asm.commit_all_states()
    el = next(iter(dom.elements.values()))
    assert family_of(el) is not None and output_family_of(el) is None
    gs = gauss_states(dom, U)
    np.testing.assert_array_equal(gs[el.id]["stress"], el.compute_gauss_state(U)["stress"])


@pytest.mark.parametrize("method", _OWN_STATE_METHODS)
def test_una_subclase_que_redefine_la_evaluacion_no_va_por_lotes(method):
    dom = mesh_of(Quad4TL, material(2, "elastic"))
    el = next(iter(dom.elements.values()))
    el.__class__ = _subclass(method)
    assert not element_is_batchable(el)


def test_ninguna_clase_batchable_del_registro_redefine_una_salida():
    from solidum.math.batch.family import _has_own_output
    for name in ElementRegistry.names():
        cls = ElementRegistry.get(name)
        if getattr(cls, "BATCH_KINEMATICS", None) is not None:
            assert not _has_own_output(cls), name


# ---------------------------------------------------------------------------
# 5. Contrato fuera del plano de los materiales (hallazgo 7)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hypothesis", ["plane_stress", "plane_strain"])
@pytest.mark.parametrize("kind", ["elastic", "plastic"])
def test_la_deformacion_fuera_del_plano_por_arreglos_es_la_del_material(kind, hypothesis):
    mat = material(2, kind, hypothesis)
    rng = np.random.default_rng(2)
    sigma = 1e7 * rng.standard_normal((9, 3))
    S = np.zeros((9, sum(int(np.prod(s)) for s in (mat.STATE_SCHEMA or {}).values())))
    if S.shape[1]:
        S[:, :4] = 1e-3 * rng.standard_normal((9, 4))
    from solidum.math.batch.schema import StateSchema
    schema = StateSchema(mat.STATE_SCHEMA or {})
    ref = np.array([mat.out_of_plane_strain(sigma[i], schema.unpack(S[i])) for i in range(9)])
    np.testing.assert_allclose(mat.batch_out_of_plane_strain(sigma, S), ref, rtol=1e-15,
                               atol=0.0)


def test_un_material_sin_deformacion_fuera_del_plano_no_la_da_por_arreglos():
    from solidum.core.material import Material
    for name, mat in (("Elastic3D", Elastic3D(1.0, 0.2)),):
        assert type(mat).out_of_plane_strain is Material.out_of_plane_strain
        assert mat.batch_out_of_plane_strain(np.zeros((2, 6)), np.zeros((2, 0))) is None, name


def test_quien_redefine_la_deformacion_fuera_del_plano_redefine_su_version_por_arreglos():
    """Barrido de todos los materiales registrados (y de los módulos de
    usuario): la versión por arreglos que hereda una clase debe estar definida
    en la misma clase que la fórmula o por debajo en el MRO (o ser la de
    ``Material``, que recorre los puntos con la fórmula). Una subclase de
    ``VonMises2D`` que cambiara ``out_of_plane_strain`` heredaría si no la
    vectorizada de su padre: el aviso de rango por familias usaría la
    fórmula vieja."""
    from solidum.core.material import Material
    from solidum.registry import MaterialRegistry
    from test_constitutive_hooks import _cargar_modulos_de_usuario
    _cargar_modulos_de_usuario()

    def where(mro, name):
        return next(k for k, klass in enumerate(mro) if name in klass.__dict__)

    seen = 0
    for name in MaterialRegistry.names():
        cls = MaterialRegistry.get(name)
        mro = cls.__mro__
        k_formula = where(mro, "out_of_plane_strain")
        if mro[k_formula] is Material:
            continue
        seen += 1
        k_batch = where(mro, "batch_out_of_plane_strain")
        assert k_batch <= k_formula or mro[k_batch].__name__ == "BatchMaterialHooks", name
    assert seen >= 2


# ---------------------------------------------------------------------------
# 6. Elemento invertido en la salida y guardas
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("parallel", [False, True])
def test_elemento_invertido_en_la_salida_por_lotes_y_por_elemento(parallel):
    """Hallazgo 8 del plan: los dos caminos lanzan ``ElementInversionError``
    con el mismo elemento y el mismo punto (un estado convergido nunca la
    tiene; sólo desde Python con una ``U`` que invierte un elemento). Se mueve
    un nodo de esquina, que sólo pertenece a un elemento, al otro lado de su
    diagonal (revisión del diff, hallazgo 9)."""
    dom, asm, d = model(Quad4TL, "elastic", parallel=parallel)
    U1, _ = stage(dom, asm, d)
    fam = asm.families[0]
    owners = {}
    for el in dom.elements.values():
        for nd in el.nodes:
            owners.setdefault(nd.id, []).append(el)
    corner = next(nid for nid, els in owners.items() if len(els) == 1 and els[0] is not
                  fam.elements[0])
    el = owners[corner][0]
    k = [nd.id for nd in el.nodes].index(corner)
    x = [np.asarray(nd.coordinates, float) for nd in el.nodes]
    push = 1.6 * (x[(k + 2) % 4] - x[k])        # al otro lado de la diagonal opuesta
    U = np.array(U1, copy=True)
    node = el.nodes[k]
    U[node.dofs["ux"]] += push[0]
    U[node.dofs["uy"]] += push[1]
    errors = []
    for call in (lambda: fam.point_output(U), lambda: fam.energy_and_forces(U),
                 lambda: fam.small_strain_measures(U), lambda: fam.gauss_state(U),
                 lambda: el.point_output(U), lambda: el.stored_energy(U),
                 lambda: el.small_strain_measures(U), lambda: el.compute_gauss_state(U)):
        with pytest.raises(ElementInversionError) as info:
            call()
        errors.append((info.value.element_id, info.value.point))
    assert set(errors) == {(el.id, errors[0][1])}, errors


# ---------------------------------------------------------------------------
# 7. Lectores: por lotes = por elemento
# ---------------------------------------------------------------------------

LECTORES = """\
materials:
  - {{id: 1, type: VonMises2D, E: 2.0e8, nu: 0.3, sigma_y: 6.0e5, H: 1.0e7,
      hypothesis: plane_stress}}
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh_thickness: 0.3
mesh:
  structured: {{x: {{length: 4.0, n: 8}}, y: {{length: 0.4, n: 2}}}}
boundary_conditions_by_group:
  xmin: {{ux: 0.0, uy: 0.0}}
tractions_by_group:
  xmax: {{t: [0.0, -6.0e4]}}
{stages}
output:
  file_name: m
  results: {{frequency: all_steps, integration_points: true}}
  history:
    columns:
      - {{name: sxx, element: {{id: 3, var: stress, component: xx, reduce: max}}}}
      - {{name: szz, element: {{id: 3, var: stress, component: zz, reduce: max}}}}
      - {{name: mises, element: {{id: 3, var: pk2_stress, component: mises, reduce: max}}}}
      - {{name: pmax, element: {{id: 3, var: stress, component: max_principal, reduce: min}}}}
      - {{name: Exx, element: {{id: 3, var: green_lagrange_strain, component: xx, reduce: max}}}}
      - {{name: exx, element: {{id: 3, var: strain, component: xy, reduce: mean}}}}
      - {{name: alpha, element: {{id: 3, var: alpha, reduce: max}}}}
      - {{name: W, energy: external_work}}
      - {{name: Wz, energy: external_work, elements: {{ids: [1, 2, 3, 4, 9, 10, 11, 12]}}}}
"""


def _run_twice(tmp_path, monkeypatch, text, n_vtu):
    import meshio
    import solidum.math.assembly as assembly
    out = {}
    for batch in (False, True):
        monkeypatch.setattr(assembly, "BATCH_ASSEMBLY_DEFAULT", batch)
        folder = tmp_path / f"lotes_{batch}"
        folder.mkdir()
        (folder / "m.yaml").write_text(text, encoding="utf-8")
        model_ = solidum.load_yaml(folder / "m.yaml")
        model_.solve(write_output=True)
        assert bool(model_.assembler.families) == batch
        if batch:
            assert all(output_family_of(e) is not None
                       for e in model_.domain.elements.values())
        hist = []
        for path in sorted(folder.glob("m_historia*.csv")):
            with open(path, encoding="utf-8") as f:
                hist += [[float(v) if v not in ("", None) else np.nan
                          for k, v in row.items() if k != "time"] for row in csv.DictReader(f)]
        fields = []
        for path in sorted(folder.glob("m_*.vtu"))[:n_vtu]:
            m = meshio.read(path)
            if "Element_Id" in m.point_data:
                order = np.lexsort((np.asarray(m.point_data["Point"]),
                                    np.asarray(m.point_data["Element_Id"])))
                for name in sorted(m.point_data):
                    fields.append(np.asarray(m.point_data[name], float)[order])
            else:
                for name in sorted(m.cell_data):
                    fields.append(np.concatenate([np.asarray(b, float).reshape(len(b), -1)
                                                  for b in m.cell_data[name]]))
        out[batch] = (np.array(hist), fields)
    return out


def test_los_lectores_por_lotes_son_los_de_por_elemento(tmp_path, monkeypatch):
    """VTK por celda (Cauchy, PK2, ``Von_Mises_S``), nube de puntos (con PK2 y
    variables internas), sondas (``zz``, ``mises``, ``max_principal``,
    Almansi, Green-Lagrange), trabajo del modelo y de una zona, con
    plasticidad en esfuerzo plano: por lotes = por elemento (antes del paso 3
    la zona con TL era error). Las energías almacenadas (materiales de la
    secante), en las pruebas de las zonas."""
    text = LECTORES.format(stages="solver: {type: NonlinearSolver, num_steps: 3}")
    out = _run_twice(tmp_path, monkeypatch, text, n_vtu=6)
    a, b = out[False][0], out[True][0]
    assert a.shape == b.shape and np.isfinite(a).all()
    assert_close(a, b, rtol=1e-10)
    assert len(out[False][1]) == len(out[True][1]) > 10
    for x, y in zip(*[out[k][1] for k in (False, True)]):
        assert x.shape == y.shape
        if np.isfinite(x).all() and np.abs(x).max() > 0:
            assert_close(x, y, rtol=1e-10)


def test_el_vtk_por_celda_de_una_familia_tl_lleva_su_pk2():
    """Hallazgo 13: las celdas de una familia TL no salen con PK2 = 0."""
    import meshio
    from solidum.utils.vtk_exporter import VtkExporter
    dom, asm, d = model(Quad4TL, "elastic")
    U1, _ = stage(dom, asm, d)
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.vtu"
        VtkExporter(dom).export(str(path), U1)
        m = meshio.read(path)
    S = np.concatenate([np.asarray(b) for b in m.cell_data["S_XX"]])
    ref = np.array([np.mean(el.point_output(U1)["pk2_stress"][:, 0])
                    for el in dom.elements.values()])
    assert np.abs(S).min() > 0
    assert_close(ref, S, rtol=1e-12)


def test_gauss_states_copia_todas_las_claves_de_una_familia_tl():
    dom, asm, d = model(Hex8TL, "plastic")
    U1, _ = stage(dom, asm, d)
    gs = gauss_states(dom, U1)
    for el in dom.elements.values():
        ref = el.compute_gauss_state(U1)
        assert set(gs[el.id]) == set(ref)


# ---------------------------------------------------------------------------
# 8. Energías por zona con TL (ADR 0046 punto 7, corregido en el paso 3)
# ---------------------------------------------------------------------------

ZONA = """\
materials:
  - {{id: 1, type: Elastic2D, E: 2.0e8, nu: 0.3, hypothesis: plane_strain}}
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh_thickness: 0.4
mesh:
  structured: {{x: {{length: 2.0, n: 4}}, y: {{length: 1.0, n: 2}}}}
boundary_conditions_by_group:
  xmin: {{ux: 0.0, uy: 0.0}}
{carga}
solver: {{type: NonlinearSolver, num_steps: 4}}
output:
  file_name: m
  history:
    columns:
      - {{name: W, energy: external_work}}
      - {{name: E, energy: elastic}}
      - {{name: Wa, energy: external_work, elements: {{ids: [1, 2, 5, 6]}}}}
      - {{name: Wb, energy: external_work, elements: {{ids: [3, 4, 7, 8]}}}}
      - {{name: Ea, energy: elastic, elements: {{ids: [1, 2, 5, 6]}}}}
      - {{name: Eb, energy: elastic, elements: {{ids: [3, 4, 7, 8]}}}}
      - {{name: Da, energy: dissipated, elements: {{ids: [1, 2, 5, 6]}}}}
"""


def _history(folder):
    with open(folder / "m_historia.csv", encoding="utf-8") as f:
        return {k: np.array([float(r[k]) for r in rows]) for rows in [list(csv.DictReader(f))]
                for k in rows[0]}


def test_una_particion_en_zonas_suma_las_energias_del_modelo(tmp_path, monkeypatch):
    """Plan del paso 3, §5.5 (a): dos zonas que parten la placa suman el
    trabajo y la energía del modelo (la del modelo, ``½·U·F_int`` corregida
    con ``Σ_e (E_e − ½·u_e·f_e)``; la de las zonas, ``Σ½·S:E·dV₀``); por
    lotes = por elemento."""
    import solidum.math.assembly as assembly
    text = ZONA.format(carga="tractions_by_group:\n  xmax: {t: [2.0e6, -4.0e6]}")
    out = {}
    for batch in (False, True):
        monkeypatch.setattr(assembly, "BATCH_ASSEMBLY_DEFAULT", batch)
        folder = tmp_path / f"lotes_{batch}"
        folder.mkdir()
        (folder / "m.yaml").write_text(text, encoding="utf-8")
        m = solidum.load_yaml(folder / "m.yaml")
        m.solve(write_output=True)
        assert bool(m.assembler.families) == batch
        h = _history(folder)
        assert h["W"][-1] > 0
        assert_close(h["W"], h["Wa"] + h["Wb"], rtol=1e-6)
        assert_close(h["E"], h["Ea"] + h["Eb"], rtol=1e-6)
        # Elástico: lo disipado es el error del trapecio (pequeño frente a W).
        assert np.abs(h["Da"]).max() < 2e-2 * h["W"][-1]
        out[batch] = np.array([h[k] for k in sorted(h) if k != "step"])
    assert_close(out[False], out[True], rtol=1e-9)


@pytest.mark.parametrize("batch", [False, True])
def test_girar_rigidamente_una_zona_tl_estirada_no_le_da_trabajo_ni_energia(batch):
    """Plan del paso 3, §5.5 (b): la zona se estira (ε = 2·10⁻³, cuatro
    pasos) y después gira rígidamente 60° sin cambiar su estiramiento (seis
    pasos). Durante el giro, ``∫S:dE = 0``: el trabajo, la energía y la
    disipación de la zona no cambian (con ``f_e = nodal_forces``, las fuerzas
    giran con el cuerpo y el trapecio del giro es nulo por el equilibrio de
    momentos). Con ``f_e = G_e·σ`` de pequeños desplazamientos (la ruta de
    antes del paso 3), las fuerzas no giran: ``W`` cambia del orden de la
    energía misma."""
    from solidum.mesh.structured import structured_mesh
    from solidum.utils.output_writer import _ZoneEnergy
    from test_solid_tl_batch import rotation
    mat = Elastic2D(2.0e8, 0.3, hypothesis="plane_strain")
    dom = structured_mesh(Quad4TL, (4, 2), size=(2.0, 1.0), material=mat,
                          thickness=0.4).domain
    dom.generate_equation_numbers()
    asm = Assembler(dom, batch=batch)

    class _Writer:
        domain = dom
    which = ("external_work", "elastic", "dissipated")
    zones = [_ZoneEnergy(_Writer(), {"ids": [1, 2, 5, 6]}, "prueba", w) for w in which]
    path = ([(0.0, 2.0e-3 * k / 4) for k in range(1, 5)]
            + [(60.0 * k / 6, 2.0e-3) for k in range(1, 7)])
    rows = []
    for theta, eps in path:
        F = rotation(theta, 2) @ np.diag([1.0 + eps, 1.0 + 0.5 * eps])
        U = np.zeros(dom.total_dofs)
        for node in dom.nodes.values():
            x = np.asarray(node.coordinates, float)[:2]
            U[[node.dofs["ux"], node.dofs["uy"]]] = (F - np.eye(2)) @ x
        asm.assemble_non_linear_system(U)
        asm.commit_all_states()
        rows.append([z.value(U, trial=False) for z in zones])
    assert bool(asm.families) == batch
    h = np.array(rows)
    W_A = h[3, 0]
    assert W_A > 0 and h[3, 1] > 0
    # Piso de redondeo de la invariancia ante el giro: ε_máq·θ/ε² relativo a
    # W (deducido y medido por el teórico, verificación del paso 3,
    # observación 2: 5.8e-11 aquí); la ruta de G_e fija cambia W en 61 veces W.
    floor = np.finfo(float).eps * np.radians(60.0) / 2.0e-3 ** 2
    for row in h[4:]:
        assert np.abs(row - h[3]).max() <= 100 * floor * W_A, (row, h[3])


def test_la_energia_por_zona_tl_de_una_rama_continua_la_de_la_linea_principal(tmp_path,
                                                                               monkeypatch):
    """Plan del paso 3, §5.5 (c): una perturbación estática sobre una etapa TL
    girada: la zona hereda sus acumuladores (primera fila = la última de la
    línea principal), su energía es ``E_b + (W − W_b)`` y no disipa; por lotes
    = por elemento."""
    import textwrap
    import solidum.math.assembly as assembly
    from test_static_perturbation_output import _impreso, _leer, _placa_yaml
    out = {}
    for batch in (False, True):
        monkeypatch.setattr(assembly, "BATCH_ASSEMBLY_DEFAULT", batch)
        folder = tmp_path / f"lotes_{batch}"
        folder.mkdir()
        texto, tip, derecha = _placa_yaml("{id: 1, type: Elastic2D, E: 2.0e10, nu: 0.2}",
                                          cls="Quad4TL")
        cargas = ", ".join(f"{{node_id: {nd}, ux: 150.0}}" for nd in derecha)
        zona = "{ids: [1, 2, 3, 4, 9, 10, 11, 12]}"
        texto += textwrap.dedent(f"""            stages:
              - name: carga
                boundary_conditions_by_node:
                  - {{node_id: {tip}, uy: -0.4}}
                solver: {{type: NonlinearSolver, num_steps: 8}}
              - name: empuje
                loads: {{point_loads: [{cargas}]}}
                solver: {{type: LinearSolver}}
            output:
              file_name: m
              history:
                columns:
                  - {{name: Wz, energy: external_work, elements: {zona}}}
                  - {{name: Ez, energy: elastic, elements: {zona}}}
                  - {{name: Dz, energy: dissipated, elements: {zona}}}
            """)
        (folder / "m.yaml").write_text(texto, encoding="utf-8")
        solidum.load_yaml(folder / "m.yaml").solve(write_output=True)
        principal = _leer(folder / "m_historia.csv")
        rama = _leer(folder / "m_empuje_historia.csv")
        assert rama[0]["Wz"] == principal[-1]["Wz"]
        dW = float(rama[1]["Wz"]) - float(rama[0]["Wz"])
        assert dW != 0.0
        tol = _impreso(*((f, c) for f in rama for c in ("Wz", "Ez", "Dz")))
        assert abs(float(rama[1]["Ez"]) - float(rama[0]["Ez"]) - dW) <= 2 * tol
        assert abs(float(rama[1]["Dz"]) - float(rama[0]["Dz"])) <= tol
        out[batch] = np.array([[float(f[c]) for c in ("Wz", "Ez", "Dz")]
                               for f in principal + rama])
    assert_close(out[False], out[True], rtol=1e-9)


def test_las_fuerzas_de_una_interfaz_son_su_matriz_por_sus_tracciones():
    """El atajo de las zonas con interfaces, ``f_e = G_e·t_e``, es
    ``nodal_forces`` de la interfaz (justificación del criterio de cinemática
    de la zona: ``G_e`` fija sólo vale con cinemática lineal)."""
    from solidum import ContactPenalty, NonlinearSolver, run
    from test_interface_energy import _modelo
    dom = _modelo(ContactPenalty(K_n=1.0), gap=0.0, uy_top=-0.3, ux_top=0.1, E_bloque=1.0e3)
    asm = Assembler(dom)
    r = run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2),
            F_applied=np.zeros(dom.total_dofs))
    checked = 0
    for el in dom.elements.values():
        if hasattr(el, "force_matrix"):
            t = np.concatenate([np.atleast_1d(np.asarray(s, float)) for s in el.state.stresses])
            assert np.abs(t).max() > 0
            assert_close(el.nodal_forces(r.U), el.force_matrix() @ t, rtol=1e-14)
            checked += 1
    assert checked == 1


# ---------------------------------------------------------------------------
# 9. Monitor de rango (hallazgo 3)
# ---------------------------------------------------------------------------

def _monitor_run(batch, F_scale=60.0, limit=1.0e-4):
    from solidum.math.solvers.nonlinear import NonlinearSolver
    from test_solid_tl_batch import _cantilever
    dom, F = _cantilever(Quad4TL, material(2, "plastic", "plane_stress"))
    s = NonlinearSolver(Assembler(dom, batch=batch), num_steps=3, small_strain_limit=limit)
    U = s.solve(F_scale * F)
    return dom, s, U


def test_el_monitor_de_rango_por_familias_es_el_de_por_elemento():
    out = {}
    for batch in (False, True):
        dom, s, U = _monitor_run(batch)
        st = s.stability
        assert max(st.strain_ratio) > 1.0
        out[batch] = (list(st.worst_element), np.array(st.strain_ratio))
    assert out[False][0] == out[True][0]
    assert_close(out[False][1], out[True][1], rtol=1e-12)


@pytest.mark.parametrize("escenario", ["familias_intercaladas", "suelto_primero"])
def test_con_empate_el_peor_elemento_no_depende_de_batch(monkeypatch, escenario):
    """Hallazgo 3 del plan (revisión del diff, hallazgo 1): el monitor reparte
    los valores de las familias en el orden de sus vigilados, así que con un
    empate el peor elemento es el primero en el orden del dominio, por lotes y
    por elemento. Dos familias intercaladas (materiales alternos) con empate
    entre el 2.º elemento (2.ª familia) y el 3.º (1.ª familia), o un primer
    elemento suelto (subclase con salida propia) empatado con el 2.º:
    recorrer «familias primero» daría el 3.º o el 2.º."""
    import copy
    from solidum.elements.solid_tl._shared import TotalLagrangianSolid
    from solidum.math.batch._output_tl import TotalLagrangianOutput
    from solidum.math.solvers.nonlinear import NonlinearSolver
    from test_solid_tl_batch import _cantilever
    table = {}
    monkeypatch.setattr(TotalLagrangianSolid, "small_strain_measures",
                        lambda self, U: {"green_lagrange": table[self.id]})
    monkeypatch.setattr(TotalLagrangianOutput, "small_strain_measures",
                        lambda self, U, elements=None: {"green_lagrange": np.array(
                            [table[self.fam.elements[i].id] for i in elements])})
    own = type("Quad4TLConRango", (Quad4TL,),
               {"small_strain_measures": lambda self, U: {"green_lagrange": table[self.id]}})
    worst = {}
    for batch in (False, True):
        dom, F = _cantilever(Quad4TL, material(2, "elastic", "plane_stress"))
        els = list(dom.elements.values())
        other = copy.deepcopy(els[0].material)
        if escenario == "familias_intercaladas":
            for el in els[1::2]:
                el.material = other
            tie = (els[1].id, els[2].id)
        else:
            els[0].__class__ = own
            tie = (els[0].id, els[1].id)
        table.clear()
        table.update({el.id: 0.1 for el in els})
        table.update({eid: 0.5 for eid in tie})
        s = NonlinearSolver(Assembler(dom, batch=batch), num_steps=1, small_strain_limit=1.0)
        s.solve(np.zeros_like(F) + 1e-3 * F)
        if batch:
            # La subclase con salida propia ensambla por lotes (su propia
            # familia), pero su salida se lee como suelta.
            assert len(s.assembler.families) == 2
            assert output_family_of(els[1]) is not None
            assert (output_family_of(els[0]) is None) == (escenario == "suelto_primero")
        worst[batch] = s.stability.worst_element[-1]
        assert worst[batch] == tie[0], (batch, worst[batch], tie)
    assert worst[False] == worst[True]


# ---------------------------------------------------------------------------
# 10. Casos que fijan piezas concretas
# ---------------------------------------------------------------------------

def test_el_angulo_de_la_grieta_en_la_deformada_por_familias():
    """Q11 por lotes: ``theta_current`` y PK2 de la nube de puntos de una
    familia TL con grieta fija, frente a la plantilla de cada miembro (y el
    giro de 90° con cortante de ``test_solid_tl_output``)."""
    import meshio
    import os
    import tempfile
    from solidum.core.domain import Domain
    from solidum.materials.fixed_smeared_crack_2d import FixedSmearedCrack2D
    from solidum.utils.vtk_exporter import VtkExporter
    dom = Domain()
    X = np.array([[0, 0], [0.1, 0], [0.2, 0], [0, 0.1], [0.1, 0.1], [0.2, 0.1]], float)
    nodes = [dom.add_node(i + 1, list(x)) for i, x in enumerate(X)]
    mat = FixedSmearedCrack2D(3.0e10, 0.0, 3.0e6, 100.0)
    for k, conn in enumerate(([0, 1, 4, 3], [1, 2, 5, 4])):
        dom.add_element(Quad4TL(k + 1, [nodes[i] for i in conn], mat, thickness=0.2))
    dom.generate_equation_numbers()
    asm = Assembler(dom, batch=True)
    t = np.radians(30.0)
    Q = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    U = np.zeros(dom.total_dofs)
    for F in (Q @ np.diag([1.0 + 2.0e-4, 1.0]) @ Q.T,
              R @ (np.eye(2) + np.array([[0.0, 0.02], [0.02, 0.0]]))):
        for k, n in enumerate(nodes):
            U[[n.dofs["ux"], n.dofs["uy"]]] = (F - np.eye(2)) @ X[k]
        asm.assemble_non_linear_system(U)
        asm.commit_all_states()
    fam = asm.families[0]
    assert output_family_of(dom.elements[1]) is fam
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p.vtu")
        VtkExporter(dom).export_integration_points(path, U)
        m = meshio.read(path)
    order = np.lexsort((m.point_data["Point"], m.point_data["Element_Id"]))
    n0 = np.linalg.inv(F).T @ np.array([np.cos(t), np.sin(t)])
    expected = np.arctan2(n0[1], n0[0])
    expected = expected - np.pi if expected > np.pi / 2 else expected
    expected = expected + np.pi if expected <= -np.pi / 2 else expected
    np.testing.assert_allclose(m.point_data["theta_current"], expected, atol=1e-9)
    pk2 = np.vstack([el.point_output(U)["pk2_stress"] for el in dom.elements.values()])
    assert np.abs(pk2[:, 0]).max() > 0
    assert_close(pk2[:, 0], np.asarray(m.point_data["S_XX"])[order], rtol=1e-12)


def test_en_esfuerzo_plano_la_deformacion_fuera_del_plano_cuenta_en_el_rango():
    """Estiramiento equibiaxial con plasticidad en esfuerzo plano: ``|E_33|``
    (elástica más plástica, incompresible) supera a las del plano; la medida
    por familias es la de cada miembro (Q10)."""
    dom, asm, d = model(Quad4TL, "plastic", "plane_stress")
    U = np.zeros(dom.total_dofs)
    for node in dom.nodes.values():
        x = np.asarray(node.coordinates, float)[:2]
        U[[node.dofs["ux"], node.dofs["uy"]]] = 4.0e-3 * x
    asm.assemble_non_linear_system(U)
    asm.commit_all_states()
    fam = asm.families[0]
    measure = fam.small_strain_measures(U)["green_lagrange"]
    from solidum.math.finite_strain import principal_strains
    for i, el in enumerate(fam.elements):
        in_plane = np.abs(principal_strains(el.green_lagrange_strains(U))).max()
        assert measure[i] > 1.2 * in_plane
        assert abs(measure[i] - el.small_strain_measures(U)["green_lagrange"]) <= 1e-14 * measure[i]



# ---------------------------------------------------------------------------
# 11. Revisión del arquitecto del diff
# ---------------------------------------------------------------------------

def _correction_by_element(elements, U):
    return sum(el.stored_energy(U) - 0.5 * float(
        U[el.get_global_dof_indices()] @ el.nodal_forces(U)) for el in elements)


def test_el_plan_de_lectura_se_rehace_si_el_ensamblador_rehace_sus_familias():
    """Hallazgo 2 (a): tras ``invalidate()`` el ensamblador rehace sus
    familias; el plan (``OutputPlan``) deja de leer la liberada y la energía
    del modelo es la de por elemento en la ``U`` nueva (con un plan que no se
    rehiciera, 57 % de error, *medido* por el arquitecto)."""
    from solidum.math.batch import OutputPlan
    from solidum.utils.output_writer import _stored_energy_correction
    dom, asm, d = model(Quad4TL, "elastic")
    U1, _ = stage(dom, asm, d)
    asm.assemble_non_linear_system(U1)
    elements = list(dom.elements.values())
    plan = OutputPlan(elements)
    groups, loose = plan.resolve()
    old = groups[0].family
    assert not loose
    assert abs(_stored_energy_correction(plan, U1, False)
               - _correction_by_element(elements, U1)) <= 1e-12 * abs(
        _correction_by_element(elements, U1))
    asm.invalidate()
    U3 = big_rotation_field(dom, d, theta=40.0, strain=2.0e-3, seed=9)
    asm.assemble_non_linear_system(U3)
    asm.commit_all_states()
    groups, _ = plan.resolve()
    assert groups[0].family is not old and not old.adopted and groups[0].family.adopted
    ref = _correction_by_element(elements, U3)
    assert abs(_stored_energy_correction(plan, U3, False) - ref) <= 1e-12 * abs(ref)


def test_un_plan_hecho_antes_del_primer_ensamblaje_lee_despues_por_la_familia():
    """Hallazgo 2 (b): las familias se crean con el primer ensamblaje; un plan
    hecho antes (todos sueltos) pasa a leer por la familia."""
    from solidum.math.batch import OutputPlan
    from solidum.utils.output_writer import _stored_energy_correction
    dom, asm, d = model(Quad4TL, "elastic")
    elements = list(dom.elements.values())
    plan = OutputPlan(elements)
    groups, loose = plan.resolve()
    assert not groups and len(loose) == len(elements)
    U1, _ = stage(dom, asm, d)
    groups, loose = plan.resolve()
    assert len(groups) == 1 and not loose
    ref = _correction_by_element(elements, U1)
    assert abs(_stored_energy_correction(plan, U1, False) - ref) <= 1e-12 * abs(ref)


@pytest.mark.parametrize("cls,kind,kw", [
    (Quad4TL, "plastic", {}), (Quad8TL, "plastic", {"parallel": True}),
    (Hex8TL, "elastic", {}), (Quad8TL, "plastic", {"batch_memory_budget": 1})],
    ids=["Quad4TL", "Quad8TL-paralelo", "Hex8TL", "Quad8TL-trozo-1"])
def test_la_taylor_de_la_salida_es_la_de_la_evaluacion_bit_a_bit(cls, kind, kw):
    """Hallazgo 5: ``Family._base_response`` (la salida) y la rama de Taylor
    de ``Family.evaluate`` llaman al mismo kernel con los mismos datos: la K
    que la evaluación deja en ``data`` es ``K_b`` y ``F_int`` es la suma de
    ``nodal_forces``, bit a bit. Ata las dos llamadas (duplicación aceptada en
    la revisión del diff)."""
    dom, asm, d = model(cls, kind, **kw)
    U_b, _ = stage(dom, asm, d)
    asm.capture_base(U_b, "prueba")
    fam = asm.families[0]
    U = moved(U_b, dom, fraction=1.01, scale=1e-5)
    assert fam._elements_off_base(U, np.arange(fam.n_elements)).all()
    _, F_int = asm.assemble_non_linear_system(U, linearized=True)
    f = fam.nodal_forces(U)
    F = np.bincount(fam.dof_indices.reshape(-1), weights=f.reshape(-1), minlength=F_int.size)
    np.testing.assert_array_equal(F, F_int)
    n2 = fam.n_dof ** 2
    K_data = asm._data[fam.ptr_start:fam.ptr_start + fam.n_elements * n2].reshape(
        fam.n_elements, fam.n_dof, fam.n_dof)
    K_b, _ = fam._base_response(np.arange(fam.n_elements),
                                np.ascontiguousarray(U_b[fam.dof_indices]))
    np.testing.assert_array_equal(K_data, K_b)


def test_una_familia_sin_objeto_de_salida_da_su_energia_elemento_a_elemento():
    """Hallazgo 13: una familia de pequeñas deformaciones cuya clase declara su
    propio ``BATCH_KINEMATICS`` y su energía (no es «salida propia»: la familia
    la lee) da la energía y las fuerzas de cada miembro; un miembro que no
    entrega su energía es un error, no un ``NaN``."""
    from solidum.elements.solid_2d.quad4 import Quad4

    def energy(self, U, trial=False):
        u = U[self.get_global_dof_indices()]
        return 0.5 * float(u @ self.compute_nodal_forces(U, trial))

    def forces(self, U, trial=False):
        return self.compute_global_stiffness() @ U[self.get_global_dof_indices()]
    cls = type("Quad4ConEnergia", (Quad4,), {"BATCH_KINEMATICS": Quad4.BATCH_KINEMATICS,
                                             "compute_stored_energy": energy,
                                             "compute_nodal_forces": forces})
    dom = mesh_of(Quad4, material(2, "elastic"))
    for el in dom.elements.values():
        el.__class__ = cls
    asm = Assembler(dom, batch=True)
    U = 1e-3 * big_rotation_field(dom, 2, theta=0.0, strain=1.0)
    asm.assemble_non_linear_system(U)
    asm.commit_all_states()
    fam = asm.families[0]
    assert fam._output is None and fam.reads_output_by_arrays
    E_e, f_e = fam.energy_and_forces(U)
    for i, el in enumerate(fam.elements):
        assert E_e[i] == el.stored_energy(U)
        np.testing.assert_array_equal(f_e[i], el.nodal_forces(U))
    cls.compute_stored_energy = lambda self, U, trial=False: None
    with pytest.raises(ValueError, match="no entrega su energía"):
        fam.energy_and_forces(U)
