"""Presión seguidora en los análisis estáticos (ADR 0047, paso 2a).

El ensamblaje con cargas (``Assembler.assemble_loaded_system``), los
problemas de Newton, arco e indirecto con la carga evaluada en cada iterado,
la simetría por término en el corrector y en el monitor, las etapas, el
resultado (``F_applied`` definición, ``applied_forces`` evaluada), el análisis
lineal (presión muerta, ``f(0)``) y las guardas de las vías que todavía no la
admiten. La física por elemento la prueban ``test_follower_pressure.py`` y
``test_follower_load_type.py`` (paso 1).

Modelo de referencia: voladizo de Quad4TL empotrado a la izquierda con
presión seguidora en la cara superior (curva abierta: tangente no simétrica).
"""
import logging

import numpy as np
import pytest

import solidum
from solidum.core.domain import Domain
from solidum.core.follower_load import FollowerLoad, FollowerLoadError
from solidum.core.load_vector import LoadVector
from solidum.math.assembly import Assembler
from solidum.math.follower_pressure import follower_forces
from solidum.math.solvers import (
    ArcLengthSolver,
    HarmonicSolver,
    IndirectDisplacementSolver,
    LinearSolver,
    ModalSolver,
    NewmarkSolver,
    NewtonNewmarkSolver,
    NonlinearSolver,
)
from solidum.math.solvers import corrector as corrector_module
from solidum.math.solvers._shared import FOLLOWS, LINEARIZES, follower_mode
from solidum.math.solvers.arclength import _ArcProblem
from solidum.math.solvers.stages import make_stage
from solidum.materials.elastic import Elastic1D
from solidum.materials.elastic_2d import Elastic2D
from solidum.registry import ElementRegistry

P = 6.0
NX, NY = 20, 2


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def voladizo(nx=NX, ny=NY, L=10.0, h=1.0, E=1.0e4, x0=0.0, element="Quad4TL", dom=None,
             first=1):
    """Voladizo empotrado en x = x0; devuelve (dominio, elementos de la cara
    superior, ids de nodo por (i, j), todos los elementos por (i, j))."""
    dom = dom or Domain()
    ids = {}
    k = first
    for i in range(nx + 1):
        for j in range(ny + 1):
            dom.add_node(k, [x0 + L * i / nx, h * j / ny])
            ids[(i, j)] = k
            k += 1
    mat = Elastic2D(E, 0.0, hypothesis="plane_stress", density=1.0)
    Q = ElementRegistry.get(element)
    top, grid = [], {}
    eid = max(dom.elements, default=0) + 1
    for i in range(nx):
        for j in range(ny):
            nodes = [dom.nodes[ids[c]] for c in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
            el = Q(eid, nodes, mat, thickness=1.0)
            dom.add_element(el)
            grid[(i, j)] = el
            if j == ny - 1:
                top.append(el)
            eid += 1
    for j in range(ny + 1):
        dom.nodes[ids[(0, j)]].fix_dof("ux", 0.0)
        dom.nodes[ids[(0, j)]].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    return dom, top, ids, grid


def top_pressure(asm, top, p=P):
    return asm.follower_pressure([(el, "edge", 2, p) for el in top])


def dead_top_pressure(dom, top, p=P):
    F = np.zeros(dom.total_dofs)
    for el in top:
        F[el.get_global_dof_indices()] += el.compute_edge_traction(2, lambda x, n: -p * n)
    return F


def deformed(dom, seed=1, amp=0.05):
    rng = np.random.default_rng(seed)
    U = amp * rng.standard_normal(dom.total_dofs)
    for node in dom.nodes.values():
        for c, v in node.boundary_conditions.items():
            U[node.dofs[c]] = v
    return U


def free_dofs(asm):
    return asm.constraint_set.free_dofs(asm.domain.total_dofs)


# ---------------------------------------------------------------------------
# Ensamblaje con cargas
# ---------------------------------------------------------------------------

def test_without_follower_pressure_the_loaded_system_is_the_nonlinear_system_bit_for_bit():
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    U = deformed(dom)
    F1 = LoadVector(dead_top_pressure(dom, top))
    F2 = np.zeros(dom.total_dofs)
    F2[dom.nodes[ids[(NX, 0)]].dofs["uy"]] = -1.0
    K0, F_int0 = asm.assemble_non_linear_system(U)
    K, F_int, forces = asm.assemble_loaded_system(U, [(F1, 0.7), (F2, 1.0)])
    assert np.array_equal(K.data, K0.data) and np.array_equal(K.indices, K0.indices)
    assert np.array_equal(K.indptr, K0.indptr) and np.array_equal(F_int, F_int0)
    assert forces[0] is F1 and forces[1] is F2


@pytest.mark.parametrize("batch,parallel", [(True, False), (True, True), (False, False)])
def test_the_loaded_tangent_adds_the_load_stiffness_of_each_term(batch, parallel):
    dom, top, ids, grid = voladizo()
    asm = Assembler(dom, batch=batch, parallel=parallel)
    U = deformed(dom)
    F1 = top_pressure(asm, top)
    # Otra carga sobre el extremo y parte de la cara superior (se solapan).
    F2 = asm.follower_pressure([(grid[(NX - 1, j)], "edge", 1, 2.5) for j in range(NY)]
                               + [(el, "edge", 2, -1.5) for el in top[: NX // 2]])
    F2 = F2 + LoadVector(np.full(dom.total_dofs, 0.01))
    c1, c2 = 0.8, 0.3
    K_T, F_int_T = asm.assemble_non_linear_system(U)
    K, F_int, forces = asm.assemble_loaded_system(U, [(F1, c1), (F2, c2)])
    _, KL1 = follower_forces(F1.follower, U, dom, stiffness=True)
    _, KL2 = follower_forces(F2.follower, U, dom, stiffness=True)
    expected = (c1 * KL1 + c2 * KL2).toarray()
    got = (K - K_T).toarray()
    assert np.abs(got - expected).max() <= 1e-12 * np.abs(expected).max()
    assert np.array_equal(F_int, F_int_T)
    for F, f in zip((F1, F2), forces):
        assert isinstance(f, LoadVector)
        assert np.allclose(f, F.evaluate(U, dom), rtol=0, atol=1e-13 * np.abs(f).max())


def test_the_system_tangent_matches_finite_differences_relative_to_the_load_stiffness():
    # R(U) = c1·F1(U) + c2·F2(U) − F_int(U), K = −∂R/∂U. El error se mide
    # contra ‖Σc·K_L·v‖: relativo a ‖K‖ la mutación «λ en las dos» pasaría.
    dom, top, ids, grid = voladizo()
    asm = Assembler(dom)
    U = deformed(dom)
    F1 = top_pressure(asm, top)
    F2 = asm.follower_pressure([(grid[(NX - 1, j)], "edge", 1, 4.0) for j in range(NY)])
    terms = [(F1, 1.0), (F2, 0.3)]

    def R(V):
        K, F_int, forces = asm.assemble_loaded_system(V, terms)
        return sum(c * np.asarray(f) for (_, c), f in zip(terms, forces)) - F_int

    K = asm.assemble_loaded_system(U, terms).K
    K_T = asm.assemble_non_linear_system(U)[0]
    rng = np.random.default_rng(7)
    for _ in range(3):
        v = rng.standard_normal(dom.total_dofs)
        eps = 1e-6
        dR = (R(U + eps * v) - R(U - eps * v)) / (2 * eps)
        load_part = (K - K_T) @ v
        assert np.linalg.norm(-dR - K @ v) <= 1e-5 * np.linalg.norm(load_part)


def test_a_follower_pressure_is_not_assembled_over_a_linearization_base():
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    F = top_pressure(asm, top)
    LinearSolver(asm).solve(F)              # instala la base virgen
    with pytest.raises(ValueError, match="base de linealización"):
        asm.assemble_loaded_system(np.zeros(dom.total_dofs), [(F, 1.0)])


def test_a_load_built_for_another_state_of_the_model_is_an_error():
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    F = top_pressure(asm, top)
    old = top[3]
    Q4 = ElementRegistry.get("Quad4")
    dom.replace_element(Q4(old.id, old.nodes, old.material, thickness=1.0))
    with pytest.raises(ValueError, match="otro estado del modelo"):
        asm.assemble_loaded_system(np.zeros(dom.total_dofs), [(F, 1.0)])


# ---------------------------------------------------------------------------
# Protocolo de Newton
# ---------------------------------------------------------------------------

def test_a_newton_problem_without_load_terms_fails_before_assembling():
    calls = []

    class NoLoads:
        def assemble(self, x):
            calls.append(x)

        residual = residual_norm = calibration_scales = reference_force = assemble
        roundoff_force = x_norm = correction = apply = on_converged = assemble

    from solidum.math.convergence import ConvergenceCriterion
    corr = corrector_module.NewtonCorrector(ConvergenceCriterion(), max_iter=3, is_symmetric=True)
    with pytest.raises(TypeError, match="load_terms"):
        corr.run(NoLoads(), np.zeros(2))
    assert calls == []


def _overlapping(dom, top):
    F = LoadVector(dead_top_pressure(dom, top))
    F_c = LoadVector(0.37 * dead_top_pressure(dom, top) + 1e-3 * np.arange(dom.total_dofs))
    return F, F_c


def test_newton_and_arc_residuals_keep_the_operation_order_of_a_fixed_load():
    # Revisión del plan del paso 2, P4: con cargas que se solapan, el residuo
    # del arco era (λF − F_int) + F_c y no (F_c + λF) − F_int; reasociarlo
    # cambiaba el último bit de U.
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    F, F_c = _overlapping(dom, top)
    U0 = deformed(dom, amp=0.01)
    stage = make_stage(asm, U0, F_c, "prueba")
    U = U0 + deformed(dom, seed=3, amp=0.01)
    lam = 0.3712345
    newton = NonlinearSolver(asm).make_problem(F, lam, stage)
    state = newton.assemble(U)
    F_int = state[1]
    expected = (np.asarray(stage.F_const) + np.asarray(F) * lam) - F_int
    assert np.array_equal(np.asarray(newton.residual(U, state)), expected)
    arc = _ArcProblem(asm, U0, 0.2, F, free_dofs(asm), mode="cylindrical", dl=1.0, stage=stage)
    x = (U, lam, U - U0)
    state = arc.assemble(x)
    expected = (lam * np.asarray(F) - state[1]) + np.asarray(stage.F_const)
    assert np.array_equal(np.asarray(arc.residual(x, state)), expected)


def test_each_problem_assembles_exactly_the_loads_of_its_load_terms(monkeypatch):
    # Una sola fuente (P7): lo que ensambla assemble(x) son, por identidad,
    # las cargas de load_terms().
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    F = top_pressure(asm, top)
    F_c = top_pressure(asm, top, 1.0)
    stage = make_stage(asm, None, F_c, "prueba")
    seen = []
    original = asm.assemble_loaded_system

    def spy(U, terms):
        seen.append(tuple(t[0] for t in terms))
        return original(U, terms)

    monkeypatch.setattr(asm, "assemble_loaded_system", spy)
    U = np.zeros(dom.total_dofs)
    newton = NonlinearSolver(asm).make_problem(F, 0.5, stage)
    newton.assemble(U)
    arc = _ArcProblem(asm, U, 0.0, F, free_dofs(asm), mode="cylindrical", dl=1.0, stage=stage)
    arc.assemble((U, 0.4, U))
    indirect = IndirectDisplacementSolver(asm, control=[(ids[(NX, 0)], "uy", -1.0)],
                                          initial_dlambda=0.1)
    indirect._stage = stage
    problem = indirect._step_problem(U, 0.0, F, free_dofs(asm), 1.0)
    problem.assemble((U, 0.1, U))
    expected = [tuple(t[0] for t in p.load_terms()) for p in (newton, arc, problem)]
    assert len(seen) == 3
    for got, want in zip(seen, expected):
        assert len(got) == len(want) and all(a is b for a, b in zip(got, want))


# ---------------------------------------------------------------------------
# Simetría por término
# ---------------------------------------------------------------------------

def block(nx=3, ny=2):
    dom, _, ids, grid = voladizo(nx=nx, ny=ny, L=float(nx), h=float(ny))
    # Sólo apoyos que no impiden la deformación (isostático).
    for node in dom.nodes.values():
        node.boundary_conditions.clear()
    dom.nodes[ids[(0, 0)]].fix_dof("ux", 0.0)
    dom.nodes[ids[(0, 0)]].fix_dof("uy", 0.0)
    dom.nodes[ids[(nx, 0)]].fix_dof("uy", 0.0)
    loop = ([(grid[(i, 0)], 0) for i in range(nx)] + [(grid[(nx - 1, j)], 1) for j in range(ny)]
            + [(grid[(i, ny - 1)], 2) for i in reversed(range(nx))]
            + [(grid[(0, j)], 3) for j in reversed(range(ny))])
    return dom, ids, grid, loop


def measured_asymmetry(asm, F):
    _, K = follower_forces(F.follower, deformed(asm.domain, amp=0.2), asm.domain, stiffness=True)
    free = free_dofs(asm)
    Kf = K[free][:, free].toarray()
    return np.linalg.norm(Kf - Kf.T) / np.linalg.norm(K.toarray())


def test_a_closed_pressurized_contour_keeps_the_tangent_symmetric_and_an_open_face_does_not():
    dom, ids, grid, loop = block()
    asm = Assembler(dom)
    closed = asm.follower_pressure([(el, "edge", k, P) for el, k in loop])
    # La cara inferior y el primer borde de la derecha: la curva acaba en un
    # nodo libre en sus dos direcciones (la cara inferior sola no: sus dos
    # extremos tienen apoyo, y el criterio la da simétrica).
    opened = asm.follower_pressure([(el, "edge", k, P) for el, k in loop[:4]])
    assert asm.tangent_symmetry([(closed, 1.0)]) and measured_asymmetry(asm, closed) < 1e-14
    assert not asm.tangent_symmetry([(opened, 1.0)]) and measured_asymmetry(asm, opened) > 1e-3
    # El veredicto es del término, no de su coeficiente.
    for c in (1e-6, 0.4, 7.0):
        assert asm.tangent_symmetry([(closed, c)])
        assert not asm.tangent_symmetry([(opened, c)])
    # Dos términos simétricos por separado: simétrica; uno abierto basta.
    assert not asm.tangent_symmetry([(closed, 1.0), (opened, 0.5)])


def test_the_verdict_is_redone_when_a_support_changes():
    # Cara izquierda del voladizo cargada: con todos sus nodos empotrados la
    # rigidez de carga reducida es nula (simétrica); al soltar uno, no.
    dom, top, ids, grid = voladizo()
    asm = Assembler(dom)
    left = asm.follower_pressure([(grid[(0, j)], "edge", 3, P) for j in range(NY)])
    assert asm.tangent_symmetry([(left, 1.0)])
    corner = dom.nodes[ids[(0, NY)]]
    corner.boundary_conditions.clear()
    assert not asm.tangent_symmetry([(left, 1.0)])
    corner.fix_dof("ux", 0.0)
    corner.fix_dof("uy", 0.0)
    assert asm.tangent_symmetry([(left, 1.0)])


def test_a_multipoint_constraint_on_a_loaded_node_makes_the_term_nonsymmetric():
    dom, ids, grid, loop = block()
    asm = Assembler(dom)
    closed = asm.follower_pressure([(el, "edge", k, P) for el, k in loop])
    assert asm.tangent_symmetry([(closed, 1.0)])
    a, b = ids[(1, 2)], ids[(2, 2)]
    dom.add_linear_constraint((b, "uy"), [(a, "uy")], [1.0])
    assert "multipunto" in asm.load_asymmetry([(closed, 1.0)])


class _Recorder:
    def __init__(self, monkeypatch):
        self.flags = []
        original = corrector_module.select_solver

        def select(props, override="auto"):
            self.flags.append(props.is_symmetric)
            return original(props, override=override)

        monkeypatch.setattr(corrector_module, "select_solver", select)


@pytest.mark.parametrize("solver_kind", ["newton", "arc"])
def test_the_corrector_factorizes_the_first_matrix_with_the_load_verdict(monkeypatch, solver_kind):
    # P2: el veredicto se fija antes de la primera factorización de cada
    # solve (en el arco, la del predictor, antes del primer run).
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    F = top_pressure(asm, top)
    solver = (NonlinearSolver(asm, num_steps=2) if solver_kind == "newton"
              else ArcLengthSolver(asm, max_lambda=1.0, initial_dlambda=0.5, max_steps=10))
    assert solver.corrector.is_symmetric          # el constructor no ve cargas
    rec = _Recorder(monkeypatch)
    solver.solve(F)
    assert rec.flags and rec.flags[0] is False and not any(rec.flags)


def test_a_closed_contour_is_solved_with_a_symmetric_backend(monkeypatch):
    dom, ids, grid, loop = block()
    asm = Assembler(dom)
    F = asm.follower_pressure([(el, "edge", k, 50.0) for el, k in loop])
    rec = _Recorder(monkeypatch)
    NonlinearSolver(asm, num_steps=2).solve(F)
    assert rec.flags and all(rec.flags)


def test_the_stability_monitor_does_not_count_the_inertia_of_a_nonsymmetric_tangent():
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    s = NonlinearSolver(asm, num_steps=2)
    s.solve(top_pressure(asm, top))
    assert not s.stability.evaluated
    assert "no es simétrica" in s.stability.not_evaluated_reason
    assert all(n is None for n in s.stability.negative_eigenvalues)


# ---------------------------------------------------------------------------
# Newton, arco e indirecto
# ---------------------------------------------------------------------------

def _run(solver_of, p=P, follower=True):
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    F = top_pressure(asm, top, p) if follower else dead_top_pressure(dom, top, p)
    s = solver_of(asm, ids)
    r = solidum.run(dom, assembler=asm, solver=s, F_applied=F)
    return dom, asm, r, ids


SOLVERS = {
    "newton": lambda asm, ids: NonlinearSolver(asm, num_steps=8),
    "arc": lambda asm, ids: ArcLengthSolver(asm, max_lambda=1.0, initial_dlambda=0.1,
                                            max_steps=200),
    "indirect": lambda asm, ids: IndirectDisplacementSolver(
        asm, control=[(ids[(NX, 0)], "uy", -1.0)], initial_dlambda=0.1, max_lambda=1.0,
        max_steps=200),
}


@pytest.fixture(scope="module")
def runs():
    return {name: _run(make) for name, make in SOLVERS.items()}


@pytest.mark.parametrize("name", list(SOLVERS))
def test_the_static_solvers_reach_equilibrium_with_the_load_evaluated_on_the_deformed_faces(
        runs, name):
    dom, asm, r, ids = runs[name]
    assert r.converged and r.load_factor == pytest.approx(1.0)
    assert isinstance(r.F_applied, FollowerLoad)
    assert isinstance(r.applied_forces, LoadVector)
    f = r.F_applied.evaluate(r.U, dom)
    assert np.allclose(r.applied_forces, f, rtol=0, atol=1e-14 * np.abs(f).max())
    F_int = asm.internal_forces_at(r.U)
    free = free_dofs(asm)
    assert (np.linalg.norm((np.asarray(f) - F_int)[free])
            <= 1e-6 * np.linalg.norm(np.asarray(f)))
    # Reacciones con la carga evaluada: equilibrio global de fuerzas.
    for c in ("ux", "uy"):
        dofs = [n.dofs[c] for n in dom.nodes.values()]
        total = np.sum(np.asarray(r.applied_forces)[dofs]) + np.sum(r.R[dofs])
        assert abs(total) <= 1e-8 * np.abs(np.asarray(f)).sum()


def test_newton_arc_and_indirect_trace_the_same_follower_solution(runs):
    U = {name: runs[name][2].U for name in SOLVERS}
    scale = np.abs(U["newton"]).max()
    assert np.abs(U["arc"] - U["newton"]).max() <= 1e-6 * scale
    assert np.abs(U["indirect"] - U["newton"]).max() <= 1e-5 * scale


def test_the_follower_solution_differs_from_the_dead_one(runs):
    _, _, dead, ids = _run(SOLVERS["newton"], follower=False)
    dom, _, r, _ = runs["newton"]
    tip = dom.nodes[ids[(NX, 0)]].dofs["ux"]
    # Medido: ux de la punta −3.931 (seguidora) frente a −2.917 (muerta).
    assert r.U[tip] < dead.U[tip] - 0.5


def test_newton_converges_faster_with_the_load_stiffness(monkeypatch):
    def solves(monkey_off):
        counts = []
        original = corrector_module.NewtonCorrector.run

        def run(self, problem, x0, **kw):
            res = original(self, problem, x0, **kw)
            counts.append(res.n_solves)
            return res

        with monkeypatch.context() as m:
            m.setattr(corrector_module.NewtonCorrector, "run", run)
            if monkey_off:
                m.setattr(Assembler, "_add_load_stiffness", lambda *a, **k: None)
            _run(lambda asm, ids: NonlinearSolver(asm, num_steps=8, adaptive=True))
        return counts

    full = solves(False)
    without = solves(True)
    assert max(full) <= 5
    assert sum(without) >= sum(full) + len(full)


def test_the_arc_correction_is_the_newton_step_of_the_bordered_system():
    # Con ∂R/∂λ = F(U): [K  −F(U); cᵀ 0]·[du; ddλ] = [R; Δl − cᵀ·ΔU] con la
    # carga evaluada en el iterado, no en el inicio del paso (ADR 0047, punto 4).
    dom, top, ids, _ = voladizo(nx=6)
    asm = Assembler(dom)
    F = top_pressure(asm, top)
    U0 = deformed(dom, seed=2, amp=0.05)
    U = U0 + deformed(dom, seed=5, amp=0.05)
    c = np.zeros(dom.total_dofs)
    c[dom.nodes[ids[(6, 0)]].dofs["uy"]] = -1.0
    problem = _ArcProblem(asm, U0, 0.3, F, free_dofs(asm), mode="indirect", dl=0.2,
                          control_vector=c)
    x = (U, 0.45, U - U0)
    state = problem.assemble(x)
    R = problem.residual(x, state)
    du, ddl = problem.correction(x, state, R, lambda A, b: np.linalg.solve(A.toarray(), b))
    free = free_dofs(asm)
    # El jacobiano por diferencias del residuo del problema, no la K del
    # código (verificación del teórico del paso 2a, hallazgo 2): así la
    # prueba ve también una K_L mal sumada dentro del arco.
    lam = x[1]

    def residual_at(V):
        xv = (V, lam, V - U0)
        return np.asarray(problem.residual(xv, problem.assemble(xv)))[free]

    eps = 1e-6
    K = np.zeros((free.size, free.size))
    for k, dof in enumerate(free):
        e = np.zeros(dom.total_dofs)
        e[dof] = eps
        K[:, k] = -(residual_at(U + e) - residual_at(U - e)) / (2 * eps)
    problem.assemble(x)
    Fu = np.asarray(F.evaluate(U, dom))[free]
    n = free.size
    A = np.zeros((n + 1, n + 1))
    A[:n, :n], A[:n, n], A[n, :n] = K, -Fu, c[free]
    b = np.concatenate([np.asarray(R)[free], [0.2 - c @ (U - U0)]])
    sol = np.linalg.solve(A, b)
    assert np.abs(du[free] - sol[:n]).max() <= 1e-7 * np.abs(sol[:n]).max()
    assert ddl == pytest.approx(sol[n], rel=1e-7)  # diferencias centrales: 1.4e-9 medido


def test_the_arc_predictor_uses_the_tangent_of_the_last_converged_state(monkeypatch):
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    F = top_pressure(asm, top)
    s = ArcLengthSolver(asm, max_lambda=1.0, initial_dlambda=0.2, max_steps=50)
    seen, converged = [], [0.0]
    original = ArcLengthSolver._tangent_predictor

    def spy(self, U, F_ref, dU, step, *, load_factor):
        seen.append(load_factor)
        out = original(self, U, F_ref, dU, step, load_factor=load_factor)
        # El predictor es K(U_n, λ_n)⁻¹·F(U_n), con la rigidez de carga.
        K = asm.assemble_loaded_system(U, [(F_ref, load_factor)]).K
        free = free_dofs(asm)
        expected = np.linalg.solve(K.toarray()[np.ix_(free, free)],
                                   np.asarray(F_ref.evaluate(U, dom))[free])
        assert np.abs(out[0][free] - expected).max() <= 1e-8 * np.abs(expected).max()
        return out

    monkeypatch.setattr(ArcLengthSolver, "_tangent_predictor", spy)
    s.solve(F, step_callback=lambda step, U, lam: converged.append(lam))
    assert seen == converged[:len(seen)] and len(seen) >= 3 and seen[1] > 0.0


def test_the_follower_solution_does_not_depend_on_a_large_translation_of_the_model():
    U = []
    for x0 in (0.0, 1.0e6):
        dom, top, ids, _ = voladizo(x0=x0)
        asm = Assembler(dom)
        U.append(NonlinearSolver(asm, num_steps=8).solve(top_pressure(asm, top)))
    assert np.abs(U[1] - U[0]).max() <= 1e-7 * np.abs(U[0]).max()


# ---------------------------------------------------------------------------
# Etapas, análisis lineal y resultados
# ---------------------------------------------------------------------------

def test_a_follower_pressure_stays_a_follower_in_the_next_stage(caplog):
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    r1 = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                     F_applied=top_pressure(asm, top, 3.0))
    F2 = np.zeros(dom.total_dofs)
    F2[dom.nodes[ids[(NX, 0)]].dofs["uy"]] = -2.0
    logging.disable(logging.NOTSET)
    with caplog.at_level(logging.WARNING):
        r2 = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                         F_applied=F2, previous=r1)
    # La etapa empieza en equilibrio con F_c evaluada en su estado de partida.
    assert not any("fuera de equilibrio" in m for m in caplog.messages)
    assert isinstance(r2.F_constant, FollowerLoad)
    assert isinstance(r2.F_applied, FollowerLoad)
    f_c = np.asarray(r2.F_constant.evaluate(r2.U, dom))
    assert not np.allclose(f_c, r1.applied_forces)           # siguió a la cara
    total = f_c + F2
    F_int = asm.internal_forces_at(r2.U)
    free = free_dofs(asm)
    assert np.linalg.norm((total - F_int)[free]) <= 1e-6 * np.linalg.norm(total)


def test_the_linear_analysis_applies_the_follower_pressure_as_a_dead_load():
    out = []
    for kind in ("follower", "dead", "parent"):
        dom, top, ids, _ = voladizo(element="Quad4" if kind == "parent" else "Quad4TL")
        asm = Assembler(dom)
        F = top_pressure(asm, top) if kind == "follower" else dead_top_pressure(dom, top)
        r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F)
        out.append(r)
    follower, dead, parent = out
    assert isinstance(follower.F_applied, FollowerLoad)
    assert np.allclose(follower.applied_forces, dead.F_applied, rtol=0, atol=1e-12)
    scale = np.abs(dead.U).max()
    assert np.abs(follower.U - dead.U).max() <= 1e-10 * scale
    assert np.abs(follower.U - parent.U).max() <= 1e-10 * scale
    assert np.allclose(follower.R, dead.R, rtol=0, atol=1e-10 * np.abs(dead.R).max())


def test_a_follower_result_cannot_be_used_as_an_array():
    dom, asm, r, ids = _run(SOLVERS["newton"], p=1.0)
    with pytest.raises(FollowerLoadError):
        r.F_applied[0]
    with pytest.raises(FollowerLoadError):
        np.asarray(r.F_applied)


def test_follower_pressure_beside_frames_with_self_weight_keeps_their_end_forces():
    # N4: la carga equivalente de los marcos viaja en la parte fija de la
    # carga con presión seguidora.
    def model(with_solid):
        dom = Domain()
        dom.add_node(1, [0.0, 5.0])
        dom.add_node(2, [4.0, 5.0])
        mat = Elastic1D(2.0e5)
        Frame = ElementRegistry.get("Frame2DEuler")
        frame = Frame(1, [dom.nodes[1], dom.nodes[2]], mat, A=0.01, I=1e-4)
        dom.add_element(frame)
        for c in ("ux", "uy", "rz"):
            dom.nodes[1].fix_dof(c, 0.0)
        top = []
        if with_solid:
            _, top, _, _ = voladizo(dom=dom, first=10)
        dom.generate_equation_numbers()
        asm = Assembler(dom)
        F = asm.assemble_line_loads([(frame, [0.0, -3.0], False, False)])
        if with_solid:
            F = top_pressure(asm, top) + F
        r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                        F_applied=F)
        return r.element_forces[1]

    alone, mixed = model(False), model(True)
    assert set(alone.components) == set(mixed.components) and alone.components
    # La carga de línea las hace no nulas (V y M; N es nula).
    assert max(np.abs(v).max() for v in alone.components.values()) > 1.0
    for name, value in alone.components.items():
        np.testing.assert_allclose(mixed.components[name], value, rtol=1e-9, atol=1e-9)


def test_a_nonlinear_stage_after_a_linear_one_with_follower_pressure_explains_the_rebalance(
        caplog):
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    r1 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                     F_applied=top_pressure(asm, top, 1.0))
    logging.disable(logging.NOTSET)
    with caplog.at_level(logging.WARNING):
        solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2),
                    F_applied=np.zeros(dom.total_dofs), previous=r1)
    assert any("ahora sigue a la cara deformada" in m for m in caplog.messages)


# ---------------------------------------------------------------------------
# Declaración y guardas
# ---------------------------------------------------------------------------

def test_the_follower_mode_of_each_static_solver():
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    assert follower_mode(LinearSolver(asm)) == LINEARIZES
    assert follower_mode(NonlinearSolver(asm)) == FOLLOWS
    assert follower_mode(ArcLengthSolver(asm)) == FOLLOWS
    assert follower_mode(IndirectDisplacementSolver(asm, control=[(ids[(NX, 0)], "uy", 1.0)])) \
        == FOLLOWS


def test_a_subclass_that_does_not_declare_follower_loads_rejects_them_without_side_effects():
    class Arc(ArcLengthSolver):
        pass

    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    F = top_pressure(asm, top)
    LinearSolver(asm).solve(np.zeros(dom.total_dofs))
    base = asm.linearization_base
    assert base is not None
    with pytest.raises(FollowerLoadError, match="todavía no la admite"):
        Arc(asm).solve(F)
    assert asm.linearization_base is base                    # nada cambió


def _transient_rejects(make):
    dom, top, ids, _ = voladizo(nx=4)
    asm = Assembler(dom)
    F = top_pressure(asm, top)
    with pytest.raises(FollowerLoadError, match="todavía no la admite"):
        make(asm, F).solve()


def test_the_transients_reject_a_follower_load_of_the_instant():
    _transient_rejects(lambda asm, F: NewmarkSolver(asm, 1e-3, 1e-4, F_func=lambda t: F))
    _transient_rejects(lambda asm, F: NewtonNewmarkSolver(asm, 1e-3, 1e-4, F_func=lambda t: F))


def test_a_transient_cannot_continue_a_static_with_follower_pressure():
    dom, top, ids, _ = voladizo(nx=4)
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2),
                    F_applied=top_pressure(asm, top, 1.0))
    with pytest.raises(FollowerLoadError, match="todavía no la admite"):
        NewtonNewmarkSolver(asm, 1e-3, 1e-4).continue_from(r)


def test_the_harmonic_amplitude_cannot_be_a_follower_pressure():
    dom, top, ids, _ = voladizo(nx=4)
    asm = Assembler(dom)
    with pytest.raises(FollowerLoadError, match="todavía no la admite"):
        HarmonicSolver(asm, omega=np.array([1.0]), F_amplitude=top_pressure(asm, top))


def test_a_fixed_stiffness_analysis_over_a_stage_with_follower_pressure_is_rejected():
    dom, top, ids, _ = voladizo(nx=4)
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2),
                    F_applied=top_pressure(asm, top, 1.0))
    with pytest.raises(FollowerLoadError, match="linealizar esa carga"):
        solidum.run_modal(dom, assembler=asm, solver=ModalSolver(asm, n_modes=2), previous=r)
    with pytest.raises(FollowerLoadError, match="linealizar esa carga"):
        solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=np.zeros(dom.total_dofs), previous=r)


def test_a_new_follower_pressure_over_a_nonlinear_stage_is_rejected():
    dom, top, ids, _ = voladizo(nx=4)
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2),
                    F_applied=dead_top_pressure(dom, top, 1.0))
    with pytest.raises(FollowerLoadError, match="la carga nueva tiene presión seguidora"):
        solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=top_pressure(asm, top, 1.0), previous=r)


def test_a_perturbation_over_a_linear_static_applies_the_follower_pressure_as_dead():
    dom, top, ids, _ = voladizo()
    asm = Assembler(dom)
    r1 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                     F_applied=top_pressure(asm, top, 1.0))
    r2 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                     F_applied=top_pressure(asm, top, 2.0), previous=r1)
    dom3, top3, _, _ = voladizo()
    asm3 = Assembler(dom3)
    r3 = solidum.run(dom3, assembler=asm3, solver=LinearSolver(asm3),
                     F_applied=dead_top_pressure(dom3, top3, 3.0))
    assert np.abs(r2.U - r3.U).max() <= 1e-10 * np.abs(r3.U).max()  # 1.3e-12 con MKL_CBWR=COMPATIBLE
    assert np.allclose(r2.applied_forces, r3.F_applied, rtol=0, atol=1e-12)


def test_the_public_api_checks_its_entries():
    dom, top, ids, grid = voladizo(nx=4)
    asm = Assembler(dom)
    other, other_top, _, _ = voladizo(nx=4)
    with pytest.raises(ValueError, match="no es de este modelo"):
        asm.follower_pressure([(other_top[0], "edge", 2, P)])
    with pytest.raises(ValueError, match="fuera de rango"):
        asm.follower_pressure([(top[0], "edge", 7, P)])
    dom_q, top_q, _, _ = voladizo(nx=4, element="Quad4")
    with pytest.raises(ValueError, match="no admite la presión seguidora"):
        Assembler(dom_q).follower_pressure([(top_q[0], "edge", 2, P)])


# ---------------------------------------------------------------------------
# Propiedades de diseño (revisión del diff del paso 2a, A1, A2, B6–B9)
# ---------------------------------------------------------------------------

def _corrector(provider):
    from solidum.math.convergence import ConvergenceCriterion
    return corrector_module.NewtonCorrector(ConvergenceCriterion(), max_iter=3, is_symmetric=True,
                                            symmetry=provider)


def _spd():
    import scipy.sparse as sp
    return sp.csr_matrix(np.array([[4.0, 1.0], [1.0, 3.0]])), np.array([1.0, 2.0])


def test_the_corrector_decides_the_symmetry_before_every_fresh_factorization(monkeypatch):
    # Un apoyo que cambia entre la fijación de los términos y la
    # factorización (contacto, un gancho) se ve en la factorización misma.
    verdict = {"sym": True}
    corr = _corrector(lambda terms, g: verdict["sym"])
    rec = _Recorder(monkeypatch)
    corr.set_load_terms(())
    verdict["sym"] = False
    corr.solve(*_spd())
    assert rec.flags == [False]


def test_a_symmetry_change_keeps_the_pending_inspector_of_the_safety_net():
    verdict = {"sym": True}
    corr = _corrector(lambda terms, g: verdict["sym"])
    corr.set_load_terms(())
    seen = []
    corr.inspect_next_factorization(lambda factor, A: seen.append(A.shape))
    verdict["sym"] = False
    corr.solve(*_spd())
    assert seen == [(2, 2)] and corr.is_symmetric is False


class _Settled:
    """Problema que ya está en equilibrio: el corrector sólo lo evalúa."""

    def __init__(self, terms, g_start):
        self.terms, self.g_start = terms, g_start

    def load_terms(self, x=None):
        return self.terms

    def assemble(self, x):
        return (None, np.zeros(2), ())

    def residual(self, x, state):
        return np.zeros(2)

    def residual_norm(self, R):
        return 0.0

    def calibration_scales(self, x, state):
        return 1.0, 1.0

    def reference_force(self, x, state):
        return 1.0

    def roundoff_force(self, x, state):
        return 0.0

    def x_norm(self, x):
        return 0.0

    def correction(self, x, state, R, solve):
        raise AssertionError("no debe corregir")

    def apply(self, x, dx, alpha):
        return x, 0.0

    def on_converged(self, x, state):
        return True


def test_the_corrector_takes_the_load_terms_and_g_start_from_the_problem():
    seen = []
    corr = _corrector(lambda terms, g: seen.append((terms, g)) or True)
    g0 = np.array([0.5, 0.0])
    terms = ((np.ones(2), 0.3),)
    assert corr.run(_Settled(terms, g0), np.zeros(2)).converged
    assert seen[-1][0] == terms and seen[-1][1] is g0


def test_a_newton_problem_without_g_start_fails_before_assembling():
    class NoStart(_Settled):
        pass

    problem = NoStart((), None)
    del problem.g_start
    with pytest.raises(TypeError, match="g_start"):
        _corrector(lambda terms, g: True).run(problem, np.zeros(2))


def _plane_of_symmetry_block():
    # Dos Hex8TL con la cara superior cargada; arriba, uy impuesto 0.01 en
    # todos los nodos y ux fijo en los extremos (guion F del arquitecto).
    from solidum.materials.elastic_3d import Elastic3D
    dom = Domain()
    H = ElementRegistry.get("Hex8TL")
    nid, c = {}, 1
    for i in range(3):
        for j in range(2):
            for kz in range(2):
                dom.add_node(c, [0.5 * i, float(j), float(kz)])
                nid[(i, j, kz)] = c
                c += 1

    def hexa(i):
        a = lambda ii, jj, kk: dom.nodes[nid[(ii, jj, kk)]]  # noqa: E731
        return [a(i, 0, 0), a(i + 1, 0, 0), a(i + 1, 1, 0), a(i, 1, 0),
                a(i, 0, 1), a(i + 1, 0, 1), a(i + 1, 1, 1), a(i, 1, 1)]

    els = [H(e + 1, hexa(e), Elastic3D(1.0e4, 0.0)) for e in range(2)]
    for el in els:
        dom.add_element(el)
    for (i, j, kz), n in nid.items():
        node = dom.nodes[n]
        if kz == 0:
            for d in ("ux", "uy", "uz"):
                node.fix_dof(d, 0.0)
        else:
            node.fix_dof("uy", 0.01)
            if i in (0, 2):
                node.fix_dof("ux", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom)
    face = [f for f, loc in enumerate(H.FACE_NODES) if set(loc) == {4, 5, 6, 7}][0]
    F = asm.follower_pressure([(el, "face", face, 1.0) for el in els])
    g0 = np.zeros(dom.total_dofs)
    for (i, j, kz), n in nid.items():
        if kz == 1:
            g0[dom.nodes[n].dofs["uy"]] = 0.01 if i != 1 else 0.0
    return asm, F, g0


def test_the_values_imposed_at_the_start_of_a_stage_enter_the_symmetry_verdict():
    # Mismo g al final, g₀ distinto en el nodo central: la tangente no es
    # simétrica mientras λ < 1 (teórico, paso 2a: 5.2e-3 en λ = 0).
    asm, F, g0 = _plane_of_symmetry_block()
    assert asm.load_asymmetry([(F, 1.0)], g0) is not None
    assert asm.load_asymmetry([(F, 1.0)], None) is None


def test_the_load_stiffness_lands_on_the_new_pattern_after_a_topology_change():
    dom, top, ids, grid = voladizo(nx=4)
    asm = Assembler(dom)
    F = top_pressure(asm, top)
    U = np.zeros(dom.total_dofs)
    asm.assemble_loaded_system(U, [(F, 1.0)])          # posiciones de la topología vieja
    Truss = ElementRegistry.get("Truss2D")
    a, b = dom.nodes[ids[(1, 1)]], dom.nodes[ids[(4, 2)]]
    dom.add_element(Truss(100, [a, b], Elastic1D(1.0e3), A=1.0))
    dom.generate_equation_numbers()
    K = asm.assemble_loaded_system(U, [(F, 1.0)]).K
    K_T = asm.assemble_non_linear_system(U)[0]
    _, K_L = follower_forces(F.follower, U, dom, stiffness=True)
    assert abs((K - K_T) - K_L).max() <= 1e-12 * abs(K_L).max()


def test_the_element_symmetry_is_redone_after_replacing_an_element_or_invalidating():
    dom, top, ids, grid = voladizo(nx=4)
    asm = Assembler(dom)
    assert asm.tangent_symmetry(())
    old = grid[(0, 0)]
    mat = Elastic2D(1.0e4, 0.0, hypothesis="plane_stress", density=1.0)
    mat.IS_SYMMETRIC = False                         # tangente no simétrica
    Q = ElementRegistry.get("Quad4TL")
    dom.replace_element(Q(old.id, old.nodes, mat, thickness=1.0))
    assert not asm.tangent_symmetry(())
    mat.IS_SYMMETRIC = True                          # cambio sin huella...
    assert not asm.tangent_symmetry(())
    asm.invalidate()                                 # ...que invalidate hace ver
    assert asm.tangent_symmetry(())


def test_a_load_with_another_number_of_dofs_is_a_stale_load_for_every_consumer():
    dom, top, ids, grid = voladizo(nx=4)
    asm = Assembler(dom)
    F = top_pressure(asm, top)
    n = max(dom.nodes) + 1
    dom.add_node(n, [20.0, 0.0])
    dom.add_node(n + 1, [21.0, 0.0])
    Truss = ElementRegistry.get("Truss2D")
    dom.add_element(Truss(100, [dom.nodes[n], dom.nodes[n + 1]], Elastic1D(1.0e3), A=1.0))
    dom.nodes[n].fix_dof("ux", 0.0)
    dom.nodes[n].fix_dof("uy", 0.0)
    dom.nodes[n + 1].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    with pytest.raises(ValueError, match="otro estado del modelo"):
        LinearSolver(Assembler(dom)).solve(F)
    with pytest.raises(ValueError, match="otro estado del modelo"):
        asm.assemble_loaded_system(np.zeros(dom.total_dofs), [(F, 1.0)])


def test_the_public_api_reports_a_face_on_a_2d_element_with_the_element_text():
    dom, top, ids, grid = voladizo(nx=4)
    with pytest.raises(ValueError, match="no aplica a este elemento"):
        Assembler(dom).follower_pressure([(top[0], "face", 0, P)])


def test_a_corrector_without_symmetry_provider_rejects_follower_terms():
    dom, top, ids, grid = voladizo(nx=4)
    asm = Assembler(dom)
    corr = _corrector(None)
    with pytest.raises(TypeError, match="proveedor de simetría"):
        corr.set_load_terms(((top_pressure(asm, top), 1.0),))


def test_the_corrector_forgets_the_load_terms_when_released():
    dom, top, ids, grid = voladizo(nx=4)
    asm = Assembler(dom)
    s = NonlinearSolver(asm, num_steps=2)
    s.solve(top_pressure(asm, top))
    assert s.corrector._load_terms == () and s.corrector._g_start is None
