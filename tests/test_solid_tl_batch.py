"""Camino por lotes de los sólidos en Lagrangiano total (ADR 0046, paso 2).

El camino por elemento (``TotalLagrangianSolid.compute_element_state``) es la
referencia; la familia TL debe reproducirlo en las cuatro evaluaciones de la
tabla del plan del paso 2:

1. no lineal (Newton), con giro finito: igual a por elemento al redondeo, y
   serie = paralelo bit a bit;
2. auxiliar en ``u = 0`` (``assemble_system``): la familia del padre bit a bit;
3. linealizada (análisis lineal, base virgen): la familia del padre bit a bit,
   con la bandera de cinemática linealizada en el estado de la familia;
4. sobre una base capturada (perturbación de una etapa TL): el desarrollo de
   Taylor de su evaluación en la base, igual a por elemento, sin tocar el
   estado de prueba.

Y las piezas de arquitectura: tabla de formulaciones cerrada e importación
perezosa de sus kernels, elemento invertido por lotes y la guarda de la salida
(la de una familia TL se lee elemento a elemento hasta el paso 3).
"""
import logging
import subprocess
import sys

import numpy as np
import pytest

import solidum
from solidum.core.element import (
    BATCH_FORMULATIONS,
    TOTAL_LAGRANGIAN,
    ElementInversionError,
)
from solidum.elements.solid_tl import Quad4TL
from solidum.elements.solid_tl._shared import TotalLagrangianSolid
from solidum.materials.elastic_2d import Elastic2D
from solidum.materials.elastic_3d import Elastic3D
from solidum.materials.von_mises_2d import VonMises2D
from solidum.materials.von_mises_3d import VonMises3D
from solidum.math.assembly import Assembler
from solidum.math.batch import (
    element_is_batchable,
    family_of,
    gauss_states,
    output_family_of,
)
from solidum.math.batch.family import _FORMULATIONS, formulation_kernels
from solidum.math.solvers.linear import LinearSolver
from solidum.math.solvers.nonlinear import NonlinearSolver
from solidum.mesh.structured import structured_mesh
from solidum.registry import ElementRegistry

E_MOD = 2.0e10
THICK = 0.3
NAMES = sorted(n for n in ElementRegistry.names()
               if ElementRegistry.get(n).BATCH_FORMULATION == TOTAL_LAGRANGIAN
               and not ElementRegistry.get(n).__module__.startswith("solidum.user."))
assert len(NAMES) >= 10


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def parent_of(cls):
    mro = cls.__mro__
    return mro[mro.index(TotalLagrangianSolid) + 1]


def rotation(theta_deg, d):
    t = np.radians(theta_deg)
    if d == 2:
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    a = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def material(d, kind):
    if kind == "elastic":
        return Elastic2D(E_MOD, 0.2, hypothesis="plane_strain") if d == 2 else Elastic3D(E_MOD, 0.2)
    return (VonMises2D(E_MOD, 0.2, sigma_y=2.0e7, H=2.0e9) if d == 2
            else VonMises3D(E_MOD, 0.2, sigma_y=2.0e7, H=2.0e9))


def mesh_of(cls, mat, divs=None):
    d = len(cls.DOF_NAMES)
    kw = {"thickness": THICK} if d == 2 else {}
    divs = divs or ((3, 2) if d == 2 else (2, 2, 2))
    mesh = structured_mesh(cls, divs, size=(1.0, 0.8, 0.6)[:d], origin=(0.3, -0.2, 0.1)[:d],
                           material=mat, **kw)
    dom = mesh.domain
    rng = np.random.default_rng(5)
    for node in dom.nodes.values():      # geometría perturbada (aristas curvas incluidas)
        node.coordinates = list(np.asarray(node.coordinates, float)[:d]
                                + 0.02 * rng.uniform(-1, 1, d))
    dom.generate_equation_numbers()
    return dom


def big_rotation_field(dom, d, theta=65.0, strain=4.0e-3, seed=7):
    """Giro rígido finito más un estiramiento y ruido: ``u = (R·S − I)·X + δ``."""
    rng = np.random.default_rng(seed)
    F = rotation(theta, d) @ (np.eye(d) + strain * np.diag(np.arange(1, d + 1)))
    U = np.zeros(dom.total_dofs)
    for node in dom.nodes.values():
        x = np.asarray(node.coordinates, float)[:d]
        u = (F - np.eye(d)) @ x + 0.3 * strain * rng.standard_normal(d)
        for a, name in enumerate(("ux", "uy", "uz")[:d]):
            U[node.dofs[name]] = u[a]
    return U


def trial_rows(dom):
    S, V = [], []
    for el in dom.elements.values():
        st = el.state
        for g in range(st.num_ip):
            S.append(np.asarray(st.stresses_trial[g], float))
            v = st.vars_trial[g]
            V.append(np.concatenate([np.atleast_1d(np.asarray(v[k], float)) for k in sorted(v)])
                     if v else np.zeros(0))
    return np.array(S), np.array(V)


def assert_close(A, B, rtol=1e-13):
    A, B = np.asarray(A), np.asarray(B)
    scale = max(np.abs(A).max(), 1e-300)
    np.testing.assert_allclose(B, A, rtol=0.0, atol=rtol * scale)


# ---------------------------------------------------------------------------
# Tabla de formulaciones e importación perezosa
# ---------------------------------------------------------------------------

def test_la_tabla_de_formulaciones_es_el_conjunto_cerrado():
    assert set(_FORMULATIONS) == set(BATCH_FORMULATIONS)
    with pytest.raises(ValueError, match="desconocida"):
        formulation_kernels("updated_lagrangian")


def test_una_clase_con_formulacion_desconocida_es_error_al_definirla():
    """Validación única y temprana (revisión del arquitecto del plan, hallazgo
    11): ``Element.__init_subclass__``."""
    with pytest.raises(TypeError, match="updated_lagrangian"):
        type("Quad4Raro", (Quad4TL,), {"BATCH_FORMULATION": "updated_lagrangian"})


def test_importar_solidum_no_carga_los_kernels_tl():
    code = ("import sys, solidum; "
            "print('solidum.math.batch._kernels_tl' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "False"


# ---------------------------------------------------------------------------
# 1. Evaluación no lineal: por lotes = por elemento con giro finito
# ---------------------------------------------------------------------------

def _evaluate(dom, U, batch, parallel=False):
    asm = Assembler(dom, batch=batch, parallel=parallel)
    K, F = asm.assemble_non_linear_system(U)
    S, V = trial_rows(dom)
    out = (K.toarray(), np.array(F), S, V)
    if batch:
        fam = asm.families
        assert len(fam) == 1 and fam[0].formulation == TOTAL_LAGRANGIAN
    asm.invalidate()
    return out, asm


@pytest.mark.parametrize("kind", ["elastic", "plastic"])
@pytest.mark.parametrize("name", NAMES)
def test_por_lotes_igual_a_por_elemento_con_giro_finito(name, kind):
    cls = ElementRegistry.get(name)
    d = len(cls.DOF_NAMES)
    dom = mesh_of(cls, material(d, kind))
    for el in dom.elements.values():
        assert element_is_batchable(el)
    U = big_rotation_field(dom, d)
    ref, _ = _evaluate(dom, U, batch=False)
    serie, _ = _evaluate(dom, U, batch=True, parallel=False)
    paralelo, _ = _evaluate(dom, U, batch=True, parallel=True)
    for a, b in zip(serie, paralelo):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(ref, serie):
        if a.size:
            assert_close(a, b)
    if kind == "plastic":
        assert np.abs(ref[3]).max() > 0.0          # plastificó: la historia cuenta
    # Historia: commit por elemento y segunda evaluación por los dos caminos.
    asm = Assembler(dom, batch=False)
    asm.assemble_non_linear_system(U)
    asm.commit_all_states()
    asm.invalidate()
    U2 = big_rotation_field(dom, d, theta=80.0, strain=2.0e-3, seed=8)
    ref2, _ = _evaluate(dom, U2, batch=False)
    lot2, _ = _evaluate(dom, U2, batch=True)
    for a, b in zip(ref2, lot2):
        if a.size:
            assert_close(a, b)


# ---------------------------------------------------------------------------
# 2 y 3. Rigidez inicial y análisis lineal: la familia del padre, bit a bit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_rigidez_inicial_es_la_de_la_familia_del_padre_bit_a_bit(name):
    cls = ElementRegistry.get(name)
    d = len(cls.DOF_NAMES)
    out = []
    for klass in (cls, parent_of(cls)):
        dom = mesh_of(klass, material(d, "plastic"))
        asm = Assembler(dom, batch=True)
        asm.assemble_system()
        assert len(asm.families) == 1
        out.append(asm.K_global.toarray())
    np.testing.assert_array_equal(out[0], out[1])


def _cantilever(cls, mat):
    d = len(cls.DOF_NAMES)
    dom = mesh_of(cls, mat, divs=(6, 2) if d == 2 else (4, 2, 2))
    xs = [np.asarray(n.coordinates, float)[0] for n in dom.nodes.values()]
    x0, x1 = min(xs), max(xs)
    F = np.zeros(dom.total_dofs)
    for node in dom.nodes.values():
        x = node.coordinates[0]
        if abs(x - x0) < 0.05:
            for name in ("ux", "uy", "uz")[:d]:
                node.fix_dof(name, 0.0)
        elif abs(x - x1) < 0.05:
            F[node.dofs["uy"]] -= 1.0e5
    dom.generate_equation_numbers()
    return dom, F


@pytest.mark.parametrize("kind", ["elastic", "plastic"])
@pytest.mark.parametrize("name", ["Quad4TL", "Quad8TL", "Tri6TL", "Hex8TL", "Tet10TL"])
def test_analisis_lineal_es_la_familia_del_padre_bit_a_bit(name, kind):
    """Spec ``Quad4TL`` Q4: en un análisis lineal el TL es su padre. Por lotes,
    con la base virgen (ley afín si el material no es elástico), el kernel del
    padre: los mismos desplazamientos y esfuerzos bit a bit."""
    cls = ElementRegistry.get(name)
    d = len(cls.DOF_NAMES)
    res = []
    for klass in (cls, parent_of(cls)):
        dom, F = _cantilever(klass, material(d, kind))
        asm = Assembler(dom, batch=True)
        r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
        fam = asm.families[0]
        res.append((r.U, fam.state.sig_committed.copy(), fam, dom))
    np.testing.assert_array_equal(res[0][0], res[1][0])
    np.testing.assert_array_equal(res[0][1], res[1][1])
    fam_tl, dom_tl = res[0][2], res[0][3]
    assert fam_tl.state.linearized_trial.all()
    el = next(iter(dom_tl.elements.values()))
    assert el.state.linearized_trial and el.linearized_kinematics


def test_la_bandera_de_cinematica_es_una_por_elemento_en_la_familia():
    """``linearized_trial`` vive en ``FamilyState``, una por elemento
    (revisión del arquitecto del plan, hallazgo 6): la llena cada evaluación
    de la familia, la restaura ``keep_trial``, la conservan ``invalidate``
    (``to_plain``) y la nueva adopción, y una evaluación directa de un
    miembro (o su ``compute_global_stiffness``) no cambia la de sus
    hermanos."""
    dom, F = _cantilever(Quad4TL, material(2, "elastic"))
    asm = Assembler(dom, batch=True)
    U = np.zeros(dom.total_dofs)
    asm.assemble_non_linear_system(U, linearized=True)
    fam = asm.families[0]
    els = list(dom.elements.values())
    assert fam.state.linearized_trial.all() and all(e.state.linearized_trial for e in els)
    asm.assemble_system()                        # auxiliar: no deja huella
    assert fam.state.linearized_trial.all()
    els[0].compute_global_stiffness()            # por elemento, con instantánea
    assert fam.state.linearized_trial.all()
    els[0].compute_element_state(np.zeros(8))    # evaluación directa de un miembro
    assert not els[0].state.linearized_trial
    assert all(e.state.linearized_trial for e in els[1:])
    asm.assemble_non_linear_system(U, linearized=True)
    asm.invalidate()
    assert all(e.state.linearized_trial for e in els)       # ElementState clásico
    asm.assemble_non_linear_system(U)            # nueva familia; evaluación completa
    assert not asm.families[0].state.linearized_trial.any()
    snap = els[0].state.snapshot_trial()
    els[0].state.linearized_trial = True
    els[0].state.restore_trial(snap)
    assert not asm.families[0].state.linearized_trial.any()


# ---------------------------------------------------------------------------
# 4. Base capturada: el desarrollo de Taylor de la familia = por elemento
# ---------------------------------------------------------------------------

def _etapa_tl(batch):
    dom, F = _cantilever(Quad4TL, material(2, "plastic"))
    asm = Assembler(dom, batch=batch)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                    F_applied=2.5 * F)
    return dom, asm, F, r


def test_una_familia_tl_sobre_una_etapa_evalua_el_desarrollo_de_taylor():
    """Perturbación estática sobre una etapa TL plastificada, por lotes y por
    elemento: la misma base (``K_b``, ``F_int(u_b)``), la misma perturbación,
    y la reevaluación fuera de la base da ``K_b`` y ``f_b + K_b·Δu`` sin tocar
    el estado de prueba de la familia."""
    out = {}
    for batch in (False, True):
        dom, asm, F, r = _etapa_tl(batch)
        assert r.converged
        p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=0.1 * F,
                        previous=r)
        base = p.linearization
        assert base is not None and not base.virgin
        out[batch] = (r.U, base.K.toarray(), base.F_int, p.U, dom, asm)
    for k in range(4):
        assert_close(out[False][k], out[True][k], rtol=1e-11)
    dom, asm = out[True][4], out[True][5]
    fam = asm.families[0]
    assert fam.base_rows is not None
    # Centinelas: si la evaluación de Taylor escribiera el estado de prueba
    # (en u_b daría exactamente σ_b, lo que ya hay), no se vería sin ellos
    # (revisión del diff, hallazgo 6).
    fam.state.sig_trial[:] = 1.234567e-3
    if fam.state.S_trial.shape[1]:
        fam.state.S_trial[:] = 7.654321e-3
    S0, s0 = fam.state.S_trial.copy(), fam.state.sig_trial.copy()
    flag0 = fam.state.linearized_trial.copy()
    r_U, K_b, F_b, p_U = out[True][:4]
    dU = 0.7 * (p_U - r_U)
    K, Fi = asm.assemble_non_linear_system(r_U + dU)
    np.testing.assert_array_equal(fam.state.S_trial, S0)
    np.testing.assert_array_equal(fam.state.sig_trial, s0)
    np.testing.assert_array_equal(fam.state.linearized_trial, flag0)
    assert_close(K_b, K.toarray(), rtol=1e-14)
    assert_close(F_b + K_b @ dU, Fi, rtol=1e-12)


def test_la_captura_tl_por_lotes_guarda_green_lagrange_y_pk2():
    """Las filas de la base de una familia TL son ``[E_b, S_b, vec(D_b)]`` con
    la deformación de Green-Lagrange (no ``B·u``) y el PK2 confirmado."""
    dom, asm, F, r = _etapa_tl(True)
    solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=0.1 * F, previous=r)
    fam = asm.families[0]
    rows = fam.base_rows
    n = fam.n_sigma
    E_el = np.vstack([el.green_lagrange_strains(r.U) for el in fam.elements])
    assert_close(E_el, rows[:, :n], rtol=1e-13)
    assert_close(fam.state.sig_committed, rows[:, n:2 * n], rtol=1e-13)


# ---------------------------------------------------------------------------
# Elemento invertido por lotes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("parallel", [False, True], ids=["serie", "paralelo"])
def test_elemento_invertido_por_lotes_lanza_el_error_del_camino_por_elemento(parallel):
    dom, _ = _cantilever(Quad4TL, material(2, "elastic"))
    target = dom.elements[5]
    U = np.zeros(dom.total_dofs)
    # Refleja en y los nodos del elemento 5 respecto de su centro: det F < 0.
    yc = np.mean([n.coordinates[1] for n in target.nodes])
    for n in target.nodes:
        U[n.dofs["uy"]] = 2.0 * (yc - n.coordinates[1])
    errors = []
    for batch in (False, True):
        asm = Assembler(dom, batch=batch, parallel=parallel)
        with pytest.raises(ElementInversionError) as info:
            asm.assemble_non_linear_system(U)
        errors.append(info.value)
        asm.invalidate()
    ref, lot = errors
    assert not isinstance(lot, ValueError)
    assert (lot.element_id, lot.point) == (ref.element_id, ref.point)
    assert lot.det_F == pytest.approx(ref.det_F, rel=1e-12) and lot.det_F < 0.0


# ---------------------------------------------------------------------------
# Guarda de la salida: una familia TL se lee elemento a elemento (paso 3)
# ---------------------------------------------------------------------------

def test_la_salida_de_una_familia_tl_se_lee_elemento_a_elemento():
    dom = mesh_of(Quad4TL, material(2, "elastic"))
    U = big_rotation_field(dom, 2)
    asm = Assembler(dom, batch=True)
    asm.assemble_non_linear_system(U)
    asm.commit_all_states()
    fam = asm.families[0]
    el = fam.elements[0]
    # La familia evalúa el elemento, pero su salida se lee elemento a elemento:
    # su formulación no tiene kernel de puntos (revisión del diff, hallazgo 1).
    assert family_of(el) is fam and output_family_of(el) is None
    assert fam.gauss_kernel is None and not fam.reads_output_by_arrays
    for call in (lambda: fam.gauss_state(U),
                 lambda: fam.output_point_stresses(U),
                 lambda: fam.points_out_of_plane_stress(fam.state.sig_committed)):
        with pytest.raises(NotImplementedError, match="ADR 0046"):
            call()
    gs = gauss_states(dom, U)
    ref = el.compute_gauss_state(U)
    for key in ("stress", "strain", "green_lagrange_strain", "pk2_stress"):
        np.testing.assert_array_equal(gs[el.id][key], ref[key])


# ---------------------------------------------------------------------------
# Revisión del arquitecto del plan del paso 2: pruebas que faltaban
# ---------------------------------------------------------------------------

def _imports_from_solidum(path):
    """``(módulo, nombres)`` de cada importación de Solidum del archivo; las
    relativas (``from ..x import y``) cuentan como del paquete, con su
    nombre absoluto."""
    import ast
    tree = ast.parse(path.read_text(encoding="utf-8"))
    package = "solidum.math.batch"
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                base = package.split(".")[:len(package.split(".")) - (node.level - 1)]
                module = ".".join(base + ([module] if module else []))
            if module.startswith("solidum"):
                out.append((module, [a.name for a in node.names]))
        elif isinstance(node, ast.Import):
            out += [(a.name, []) for a in node.names if a.name.startswith("solidum")]
    return out


def _compiles(path):
    """El archivo define funciones compiladas: algún decorador ``njit`` o
    ``jit`` (``@njit``, ``@numba.njit(...)``, ``@jit``), visto en el AST."""
    import ast
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                name = (target.attr if isinstance(target, ast.Attribute)
                        else getattr(target, "id", None))
                if name in ("njit", "jit"):
                    return True
    return False


def test_los_kernels_compilados_solo_importan_las_firmas():
    """Hallazgo 1 (a): un archivo de kernels compilados de ``math/batch`` no
    llama directamente a funciones compiladas de otro archivo ni lee sus
    constantes (su caché de Numba no vería los cambios): de Solidum sólo
    importa los tipos de ``signatures``. Vale para la formulación N+1."""
    import pathlib
    folder = pathlib.Path(solidum.__file__).parent / "math" / "batch"
    compiled = [p for p in sorted(folder.glob("*.py")) if _compiles(p)]
    assert {p.name for p in compiled} >= {"kernels.py", "_kernels_tl.py"}
    for path in compiled:
        for module, names in _imports_from_solidum(path):
            assert module == "solidum.math.batch.signatures", (path.name, module, names)
            assert all(n.isupper() or n.endswith("_SIG") for n in names), (path.name, names)


def test_los_lectores_de_la_salida_solo_obtienen_familias_por_su_acceso():
    """Hallazgo 5: fuera de ``math/batch`` (donde viven las familias), nadie
    obtiene la familia de un elemento por ``_batch_family``, ``family_of`` o
    ``group_by_family`` (la que evalúa): los lectores de la salida, sólo por
    ``output_family_of`` o ``group_by_output_family``, que respetan la
    formulación. Recorre todo el paquete (un lector nuevo en ``post/`` o en
    los solvers también cuenta)."""
    import ast
    import pathlib
    banned = {"family_of", "group_by_family", "_batch_family"}
    root = pathlib.Path(solidum.__file__).parent
    batch = root / "math" / "batch"
    for path in sorted(root.rglob("*.py")):
        if batch in path.parents:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            name = (node.id if isinstance(node, ast.Name)
                    else node.attr if isinstance(node, ast.Attribute)
                    else node.name if isinstance(node, ast.alias) else None)
            assert name not in banned, (path.name, name, getattr(node, "lineno", None))


def _etapa_elastica(batch):
    dom, F = _cantilever(Quad4TL, material(2, "elastic"))
    asm = Assembler(dom, batch=batch)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=3),
                    F_applied=40.0 * F)
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=2.0 * F,
                    previous=r)
    return dom, asm, r, p


def test_fuera_de_la_base_las_plantillas_de_un_miembro_dan_lo_mismo_por_lotes():
    """Hallazgos 2 y 4 (c): con una base capturada sobre una etapa TL, fuera de
    la base, la energía, las fuerzas nodales y la evaluación linealizada de un
    TL en familia (vista compartida, sin ``u_b`` propio) son las del mismo TL
    suelto. Antes del arreglo de ``base_response``, ``AttributeError``."""
    res = {}
    for batch in (False, True):
        dom, asm, r, p = _etapa_elastica(batch)
        assert p.linearization is not None and not p.linearization.virgin
        el = dom.elements[4]
        if batch:
            assert family_of(el) is not None
        u_e = p.U[el.get_global_dof_indices()]
        assert np.any(u_e != r.U[el.get_global_dof_indices()])
        res[batch] = (el.stored_energy(p.U), el.nodal_forces(p.U),
                      *el.linearized_response(u_e))
    for a, b in zip(res[False], res[True]):
        assert_close(np.atleast_1d(a), np.atleast_1d(b), rtol=1e-12)


def test_con_base_capturada_la_rigidez_auxiliar_no_es_taylor():
    """Hallazgo 3 (b): sin ``linearized`` (``assemble_system``, la revisión del
    modelo) la familia TL evalúa su kernel con la ley instalada, como el camino
    por elemento (``compute_global_stiffness``), nunca el desarrollo de
    Taylor."""
    from solidum.math.solvers.model_checks import _element_blocks
    out = {}
    for batch in (False, True):
        dom, asm, r, p = _etapa_elastica(batch)
        asm.assemble_system()
        blocks, _ = _element_blocks(asm)
        out[batch] = (asm.K_global.toarray(), np.stack([b[2] for b in blocks]))
    for a, b in zip(out[False], out[True]):
        assert_close(a, b, rtol=1e-13)
    # Y no es K_b (en u = 0 la rigidez geométrica de la etapa no está).
    dom, asm, r, p = _etapa_elastica(True)
    asm.assemble_system()
    assert np.abs(asm.K_global.toarray() - p.linearization.K.toarray()).max() > 1e-6 * np.abs(
        p.linearization.K.toarray()).max()


def test_integrador_lineal_desde_el_estado_virgen_con_material_no_lineal(tmp_path, monkeypatch):
    """Hallazgo 6 (d): Newmark lineal con una familia TL de VonMises2D (ley
    afín de la base virgen): la historia, las celdas y la nube de puntos de
    cada instante, que leen el estado de prueba con su bandera, son las
    mismas por lotes y por elemento."""
    import csv
    import meshio
    import solidum.math.assembly as assembly
    text = """\
materials:
  - {id: 1, type: VonMises2D, E: 2.0e8, nu: 0.3, sigma_y: 1.0e5, H: 1.0e6, density: 2.0}
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh_thickness: 0.3
mesh:
  structured: {x: {length: 4.0, n: 8}, y: {length: 0.4, n: 2}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0}
tractions_by_group:
  xmax: {t: [3.0e5, -5.0e5]}
solver: {type: NewmarkSolver, t_end: 4.0e-3, dt: 1.0e-3}
output:
  file_name: m
  results: {frequency: all_steps, integration_points: true}
  history:
    columns:
      - {name: sxx, element: {id: 15, var: stress, component: xx, reduce: max}}
      - {name: szz, element: {id: 15, var: stress, component: zz, reduce: max}}
      - {name: Exx, element: {id: 15, var: green_lagrange_strain, component: xx, reduce: max}}
"""
    out = {}
    for batch in (False, True):
        monkeypatch.setattr(assembly, "BATCH_ASSEMBLY_DEFAULT", batch)
        folder = tmp_path / f"lotes_{batch}"
        folder.mkdir()
        (folder / "m.yaml").write_text(text, encoding="utf-8")
        model = solidum.load_yaml(folder / "m.yaml")
        model.solve(write_output=True)
        fam = [f for f in model.assembler.families] if batch else []
        assert bool(fam) == batch
        with open(folder / "m_historia.csv", encoding="utf-8") as f:
            hist = [[float(v) for k, v in row.items() if k != "time" and v not in ("", None)]
                    for row in csv.DictReader(f)]
        cells = []
        for n in range(1, 5):
            m = meshio.read(folder / f"m_{n:04d}.vtu")
            cells.append(np.concatenate([np.asarray(b, float) for b in m.cell_data["Sigma_XX"]]))
            m = meshio.read(folder / f"m_puntos_{n:04d}.vtu")
            order = np.lexsort((np.asarray(m.point_data["Point"]),
                                np.asarray(m.point_data["Element_Id"])))
            for name in ("Sigma_XX", "Sigma_ZZ", "Von_Mises"):
                cells.append(np.asarray(m.point_data[name], float)[order])
        out[batch] = (np.array(hist), cells)
    assert_close(out[False][0], out[True][0], rtol=1e-10)
    for a, b in zip(out[False][1], out[True][1]):
        assert np.abs(a).max() > 0.0
        assert_close(a, b, rtol=1e-10)


def test_una_subclase_que_redefine_la_evaluacion_linealizada_va_por_elemento():
    """Hallazgo 7 (f): la familia TL sustituye ``compute_linearized_state``
    por el kernel del padre; una subclase que la redefine no entra."""
    cls = type("Quad4TLPropio", (Quad4TL,), {
        "compute_linearized_state": lambda self, u_e: Quad4TL.compute_linearized_state(self, u_e)})
    dom = mesh_of(Quad4TL, material(2, "elastic"))
    el = dom.elements[1]
    assert element_is_batchable(el)
    el.__class__ = cls
    assert not element_is_batchable(el)


def test_elemento_invertido_en_la_captura_y_prioridad_de_las_marcas():
    """Hallazgo 4 (g): la captura de la base convierte la marca de elemento
    invertido en error (no deja filas a cero), y en un mismo trozo un
    jacobiano de referencia degenerado (error de malla, −1) se informa antes
    que un elemento invertido (−2)."""
    dom, _ = _cantilever(Quad4TL, material(2, "elastic"))
    U = np.zeros(dom.total_dofs)
    target = dom.elements[5]
    yc = np.mean([n.coordinates[1] for n in target.nodes])
    for n in target.nodes:
        U[n.dofs["uy"]] = 2.0 * (yc - n.coordinates[1])
    # El primero que se invierte, en el orden de la familia (los vecinos del 5
    # también se deforman), según el camino por elemento.
    first = None
    for el in dom.elements.values():
        try:
            el.compute_element_state(U[el.get_global_dof_indices()])
        except ElementInversionError as exc:
            first = exc
            break
    assert first is not None
    asm = Assembler(dom, batch=True)
    asm.assemble_system()
    fam = asm.families[0]
    with pytest.raises(ElementInversionError) as info:
        fam.capture_base_rows(U)
    assert (info.value.element_id, info.value.point) == (first.element_id, first.point)
    assert info.value.det_F == pytest.approx(first.det_F, rel=1e-12)
    # Referencia degenerada en el elemento 9 (nodos en sentido horario) e
    # invertido el 5: gana el error de malla.
    asm.invalidate()
    bad = dom.elements[9]
    bad.nodes = bad.nodes[::-1]
    asm = Assembler(dom, batch=True)
    with pytest.raises(ValueError, match="Jacobiano") as info2:
        asm.assemble_non_linear_system(U)
    assert not isinstance(info2.value, ElementInversionError)


def test_modelo_mixto_con_familias_de_pequenas_deformaciones_y_tl():
    """Hallazgo (h): una malla con una familia ``Quad4`` y otra ``Quad4TL``
    que comparten nodos: por lotes = por elemento, y cada familia con su
    formulación."""
    from solidum.elements.solid_2d.quad4 import Quad4
    dom, F = _cantilever(Quad4TL, material(2, "plastic"))
    mat = next(iter(dom.elements.values())).material
    for eid, el in list(dom.elements.items()):
        if eid % 2:
            dom.elements[eid] = Quad4(eid, el.nodes, mat, thickness=THICK)
    dom.generate_equation_numbers()
    U = big_rotation_field(dom, 2, theta=20.0, strain=2.0e-3)
    ref, _ = _evaluate_mixed(dom, U, batch=False)
    lot, families = _evaluate_mixed(dom, U, batch=True)
    assert sorted(f.formulation for f in families) == ["small_strain", TOTAL_LAGRANGIAN]
    for a, b in zip(ref, lot):
        assert_close(a, b)


def _evaluate_mixed(dom, U, batch):
    asm = Assembler(dom, batch=batch)
    K, F = asm.assemble_non_linear_system(U)
    S, V = trial_rows(dom)
    out = (K.toarray(), np.array(F), S, V)
    families = list(asm.families)
    asm.invalidate()
    return out, families


def test_el_maximo_de_fuerzas_por_elemento_no_depende_de_batch():
    """Hallazgo 3: ``_forces_of`` (el aviso de fuerzas iniciales de la base
    virgen) recibe el máximo de ``|f_e|`` también de los elementos en familia,
    y la instalación de la base virgen siembra las posiciones de las familias
    de cinemática no lineal. Con los materiales actuales σ₀ = 0, así que se
    comprueba el mecanismo: el mismo diccionario por los dos caminos."""
    dom, _ = _cantilever(Quad4TL, material(2, "plastic"))
    U = big_rotation_field(dom, 2, theta=30.0, strain=2.0e-3)
    picos = {}
    for batch in (False, True):
        asm = Assembler(dom, batch=batch)
        asm.assemble_system()
        forces = {pos: 0.0 for pos in range(len(dom.elements))}
        asm.assemble_non_linear_system(U, _forces_of=forces)
        picos[batch] = np.array([forces[pos] for pos in sorted(forces)])
        asm.invalidate()
    assert np.all(picos[True] > 0.0)
    assert_close(picos[False], picos[True], rtol=1e-12)
    # La siembra de la base virgen incluye las posiciones de la familia TL.
    asm = Assembler(dom, batch=True)
    asm.assemble_system()
    sembradas = []
    original = asm.assemble_non_linear_system

    def espia(U, **kw):
        if kw.get("_forces_of") is not None:
            sembradas.append(set(kw["_forces_of"]))
        return original(U, **kw)
    asm.assemble_non_linear_system = espia
    base = asm.install_virgin_base("prueba")
    assert sembradas and sembradas[0] == set(range(len(dom.elements)))
    assert base.initial_element_forces is False


def test_al_retirar_la_base_la_familia_olvida_su_tipo():
    """Hallazgo 4: tras retirar una base capturada, la familia no queda con
    el tipo «capturada»: una evaluación linealizada posterior es la del padre
    (no un desarrollo de Taylor sin base)."""
    dom, asm, r, p = _etapa_elastica(True)
    fam = asm.families[0]
    assert fam._base_kind == "captured"
    asm.begin_analysis(None, by="prueba")
    assert fam._base_kind is None
    U = 0.5 * p.U
    K, F = asm.assemble_non_linear_system(U, linearized=True)
    assert fam.state.linearized_trial.all()
    # El padre suelto, con el mismo estado confirmado, da lo mismo.
    ref = {}
    for el in fam.elements:
        u_e = U[el.get_global_dof_indices()]
        ref[el.id] = el.compute_linearized_state(u_e)
    F_ref = np.zeros_like(F)
    for el in fam.elements:
        F_ref[el.get_global_dof_indices()] += ref[el.id][1]
    assert_close(F_ref, F, rtol=1e-12)
