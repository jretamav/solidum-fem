"""Sólidos en Lagrangiano total (spec ``docs/specs/Quad4TL.md``, ADR 0046).

Cada prueba enuncia el invariante que protege. Valores ≠ 1 en espesor, módulo
y dimensiones (Reglas §6): un factor olvidado no queda escondido por la
identidad.
"""
import logging

import numpy as np
import pytest

import solidum
from solidum.core.domain import Domain
from solidum.core.element import ElementInversionError
from solidum.core.node import Node
from solidum.elements import solid_tl
from solidum.elements.solid_tl import Hex8TL, Quad4TL, Quad9TL
from solidum.elements.solid_tl._shared import TotalLagrangianSolid
from solidum.materials.elastic_2d import Elastic2D
from solidum.materials.elastic_3d import Elastic3D
from solidum.materials.orthotropic_2d import Orthotropic2D
from solidum.materials.von_mises_2d import VonMises2D
from solidum.materials.von_mises_3d import VonMises3D
from solidum.math.assembly import Assembler
from solidum.math.finite_strain import stress_measures
from solidum.math.solvers.linear import LinearSolver
from solidum.math.solvers.nonlinear import NonlinearSolver
from solidum.registry import ElementRegistry

E_MOD = 3.0e10
THICK = 0.3
# Los TL del programa principal, derivados del registro (no de una lista).
NAMES = sorted(n for n in ElementRegistry.names()
               if ElementRegistry.get(n).BATCH_FORMULATION == "total_lagrangian"
               and not ElementRegistry.get(n).__module__.startswith("solidum.user."))
assert len(NAMES) >= 10


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def rotation(theta_deg: float, d: int, axis=(1.0, 2.0, 0.5)) -> np.ndarray:
    t = np.radians(theta_deg)
    if d == 2:
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def parent_of(cls):
    mro = cls.__mro__
    return mro[mro.index(TotalLagrangianSolid) + 1]


def material_for(d: int, kind: str = "elastic"):
    if kind == "elastic":
        return Elastic2D(E_MOD, 0.2, hypothesis="plane_strain") if d == 2 else Elastic3D(E_MOD, 0.2)
    if kind == "plastic":
        return (VonMises2D(E_MOD, 0.2, sigma_y=2.0e7, H=3.0e9) if d == 2
                else VonMises3D(E_MOD, 0.2, sigma_y=2.0e7, H=3.0e9))
    if kind == "damage":
        from solidum.materials.damage_2d import IsotropicDamage2D
        from solidum.materials.damage_3d import IsotropicDamage3D
        return (IsotropicDamage2D(E_MOD, 0.2, kappa_0=1e-4, alpha=300.0, hypothesis="plane_strain")
                if d == 2 else IsotropicDamage3D(E_MOD, 0.2, kappa_0=1e-4, alpha=300.0))
    raise ValueError(kind)


def element_coords(cls, seed: int = 3) -> np.ndarray:
    """Celda de referencia del elemento, distorsionada y alejada del origen."""
    rng = np.random.default_rng(seed)
    ref = np.asarray(cls.REFERENCE_NODES, float)
    d = ref.shape[1]
    A = np.eye(d) * 1.7 + 0.2 * rng.standard_normal((d, d))
    return ref @ A.T + 0.03 * rng.standard_normal(ref.shape) + 5.0


def build(cls, X, material):
    nodes = [Node(i, list(X[i])) for i in range(len(X))]
    k = 0
    for n in nodes:
        for name in cls.DOF_NAMES:
            n.dofs[name] = k
            k += 1
    kw = {"thickness": THICK} if X.shape[1] == 2 else {}
    return cls(1, nodes, material, **kw)


def homogeneous(F: np.ndarray, X: np.ndarray) -> np.ndarray:
    """``u = (F − I)·(X − X₀)``: el campo de gradiente F (con traslación)."""
    d = X.shape[1]
    return ((F - np.eye(d)) @ (X - X[0]).T).T.reshape(-1)


def fd_tangent(el, u, h=1e-6):
    K = np.zeros((u.size, u.size))
    for j in range(u.size):
        e = np.zeros(u.size)
        e[j] = h
        K[:, j] = (el.compute_element_state(u + e)[1] - el.compute_element_state(u - e)[1]) / (2 * h)
    return K


def energy(el, u):
    """``∫½S:E dV₀`` de un elástico (estado sin variables internas)."""
    el.compute_element_state(u)
    el.state.commit()
    return el.stored_energy(_global(el, u))


def _global(el, u):
    U = np.zeros(max(el.get_global_dof_indices()) + 1)
    U[el.get_global_dof_indices()] = u
    return U


# ---------------------------------------------------------------------------
# Contrato de clase
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_cada_clase_tl_declara_en_su_cuerpo_las_cinco_declaraciones(name):
    cls = ElementRegistry.get(name)
    for attr in ("GEOMETRICALLY_NONLINEAR", "SMALL_STRAIN_MEASURES", "BATCH_KINEMATICS",
                 "BATCH_GRADIENT", "BATCH_FORMULATION"):
        assert attr in vars(cls), f"{name} no declara {attr} en su cuerpo (ADR 0046 punto 1)"
    assert cls.GEOMETRICALLY_NONLINEAR is True
    assert cls.SMALL_STRAIN_MEASURES == ("green_lagrange",)
    assert cls.BATCH_FORMULATION == "total_lagrangian"
    assert cls.BATCH_KINEMATICS is parent_of(cls).BATCH_KINEMATICS


def test_cinematica_no_lineal_con_kernel_por_lotes_no_declara_pequenas_deformaciones():
    """Invariante del ADR 0046 (punto 12): un elemento con
    ``GEOMETRICALLY_NONLINEAR`` y ``BATCH_KINEMATICS`` no puede usar el kernel
    de pequeñas deformaciones."""
    formulations = {"small_strain", "total_lagrangian"}
    for name in ElementRegistry.names():
        cls = ElementRegistry.get(name)
        assert cls.BATCH_FORMULATION in formulations, name
        if cls.GEOMETRICALLY_NONLINEAR and cls.BATCH_KINEMATICS is not None:
            assert cls.BATCH_FORMULATION != "small_strain", name


# ---------------------------------------------------------------------------
# Verificación (spec, acceptance.verification)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_rigidez_en_u_cero_es_la_del_padre_bit_a_bit(name):
    cls = ElementRegistry.get(name)
    X = element_coords(cls)
    mat = material_for(X.shape[1])
    tl, parent = build(cls, X, mat), build(parent_of(cls), X, mat)
    K_tl, f_tl = tl.compute_element_state(np.zeros(X.size))
    K_p, f_p = parent.compute_element_state(np.zeros(X.size))
    assert np.array_equal(K_tl, K_p)
    assert np.array_equal(f_tl, f_p)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("theta", [10.0, 90.0, 180.0, 300.0])
def test_giro_rigido_finito_no_produce_fuerzas_ni_deformacion(name, theta):
    cls = ElementRegistry.get(name)
    X = element_coords(cls)
    d = X.shape[1]
    el = build(cls, X, material_for(d))
    u = homogeneous(rotation(theta, d), X)
    _, f = el.compute_element_state(u)
    L = np.ptp(X, axis=0).max()
    scale = E_MOD * (THICK * L if d == 2 else L * L)
    assert np.max(np.abs(f)) <= 1e-12 * scale
    E = el.green_lagrange_strains(_global(el, u))
    assert np.max(np.abs(E)) <= 1e-12
    S = np.array(el.state.stresses_trial)
    assert np.max(np.abs(S)) <= 1e-12 * E_MOD


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("kind,var", [("plastic", "alpha"), ("damage", "damage")])
def test_giro_rigido_conserva_el_estado_previo_y_gira_cauchy(name, kind, var):
    """Con deformación plástica o daño previos, un giro rígido no cambia S ni
    las variables internas, y σ = R·σ₀·Rᵀ."""
    from solidum.math.finite_strain import _tensor_from_voigt
    cls = ElementRegistry.get(name)
    X = element_coords(cls)
    d = X.shape[1]
    el = build(cls, X, material_for(d, kind))
    U0 = np.eye(d) + np.diag([4e-3, -1.5e-3, 1e-3][:d])
    U0[0, 1] = U0[1, 0] = 1e-3
    u0 = homogeneous(U0, X)
    el.compute_element_state(u0)
    el.state.commit()
    S0 = np.array(el.state.stresses)
    vars0 = [dict(v) for v in el.state.vars]
    sig0 = el.point_output(_global(el, u0))["stress"]
    assert min(float(v[var]) for v in vars0) > 0.0        # plastificó o se dañó
    scale = np.max(np.abs(S0))
    R = rotation(73.0, d)
    u1 = homogeneous(R @ U0, X)
    el.compute_element_state(u1)
    np.testing.assert_allclose(np.array(el.state.stresses_trial), S0, rtol=0, atol=1e-9 * scale)
    for v1, v0 in zip(el.state.vars_trial, vars0):
        for key in v0:
            ref = np.asarray(v0[key], float)
            np.testing.assert_allclose(np.asarray(v1[key], float), ref, rtol=0,
                                       atol=1e-10 * max(1.0, float(np.max(np.abs(ref)))))
    el.state.commit()
    sig1 = el.point_output(_global(el, u1))["stress"]
    T0 = _tensor_from_voigt(sig0, engineering=False)
    T1 = _tensor_from_voigt(sig1, engineering=False)
    R3 = np.eye(3)
    R3[:d, :d] = R
    np.testing.assert_allclose(T1, np.einsum("ij,njk,lk->nil", R3, T0, R3), rtol=0, atol=1e-9 * scale)


@pytest.mark.parametrize("name", NAMES)
def test_fuerzas_internas_objetivas_y_derivadas_de_la_energia(name):
    cls = ElementRegistry.get(name)
    X = element_coords(cls)
    d = X.shape[1]
    el = build(cls, X, material_for(d))
    U = np.eye(d) + np.diag([8e-3, -5e-3, 3e-3][:d])
    U[0, 1] = U[1, 0] = 2e-3
    R = rotation(60.0, d)
    uU, uRU = homogeneous(U, X), homogeneous(R @ U, X)
    K_U, f_U = el.compute_element_state(uU)
    K_RU, f_RU = el.compute_element_state(uRU)
    T = np.kron(np.eye(len(X)), R)
    scale = np.max(np.abs(f_U))
    np.testing.assert_allclose(f_RU, T @ f_U, rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(K_RU, T @ K_U @ T.T, rtol=0, atol=1e-9 * np.max(np.abs(K_U)))
    # f_int = ∂(∫½S:E dV₀)/∂u (diferencias centradas)
    h = 1e-7
    rng = np.random.default_rng(5)
    u = uRU + 1e-3 * rng.standard_normal(X.size)
    _, f = el.compute_element_state(u)
    g = np.array([(energy(el, u + h * e) - energy(el, u - h * e)) / (2 * h) for e in np.eye(X.size)])
    np.testing.assert_allclose(g, f, rtol=0, atol=1e-6 * np.max(np.abs(f)))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("kind", ["elastic", "plastic"])
def test_tangente_consistente_por_diferencias_finitas(name, kind):
    cls = ElementRegistry.get(name)
    X = element_coords(cls)
    d = X.shape[1]
    el = build(cls, X, material_for(d, kind))
    F = rotation(45.0, d) @ (np.eye(d) + np.diag([1e-2, -4e-3, 2e-3][:d]))
    u = homogeneous(F, X) + 1e-4 * np.random.default_rng(2).standard_normal(X.size)
    K, _ = el.compute_element_state(u)
    K_fd = fd_tangent(el, u, h=1e-8)
    assert np.linalg.norm(K - K_fd) / np.linalg.norm(K) < 1e-6


@pytest.mark.parametrize("name", NAMES)
def test_reduccion_al_padre_con_desplazamientos_pequenos(name):
    """``f_int − f_int,padre = O(‖∇u‖²)``: el cociente al reducir u a la mitad
    tiende a 1/4."""
    cls = ElementRegistry.get(name)
    X = element_coords(cls)
    mat = material_for(X.shape[1])
    tl, parent = build(cls, X, mat), build(parent_of(cls), X, mat)
    u = 1e-3 * np.random.default_rng(7).standard_normal(X.size)
    diffs = []
    for k in range(4):
        uk = u / 2 ** k
        diffs.append(np.linalg.norm(tl.compute_element_state(uk)[1]
                                    - parent.compute_element_state(uk)[1]))
    ratios = np.array(diffs[1:]) / np.array(diffs[:-1])
    assert abs(ratios[-1] - 0.25) < 1e-3


_LINEAR_OF_CELL = {"quad": "Quad4", "tri": "Tri3", "hex": "Hex8", "tet": "Tet4"}
_N_CORNERS = {"quad": 4, "tri": 3, "hex": 8, "tet": 4}


def _patch_domain(cls, F: np.ndarray, material):
    """Parche de 2×2(×2) celdas con los vértices interiores desplazados y los
    demás nodos sobre la interpolación lineal de los vértices (aristas
    rectas: así el Tet10 con su regla de 4 puntos integra exacto, hallazgo 5
    del teórico). ``u = (F − I)·X`` en todos los nodos."""
    from solidum.mesh.structured import structured_mesh
    d = len(cls.DOF_NAMES)
    kw = {"thickness": THICK} if d == 2 else {}
    mesh = structured_mesh(cls, (2,) * d, size=(1.4,) * d, origin=(3.0,) * d,
                           material=material, **kw)
    dom = mesh.domain
    cell = cls.REFERENCE_CELL
    nc = _N_CORNERS[cell]
    corner_ids = {el.nodes[k].id for el in dom.elements.values() for k in range(nc)}
    boundary = {n.id for side in mesh.sides for n in mesh.nodes_on(side)}
    rng = np.random.default_rng(11)
    for nid in sorted(corner_ids - boundary):
        c = np.asarray(dom.nodes[nid].coordinates, float) + 0.12 * rng.uniform(-1, 1, d)
        dom.nodes[nid].coordinates = list(c)
    lin = ElementRegistry.get(_LINEAR_OF_CELL[cell])
    for el in dom.elements.values():
        Xc = np.array([el.nodes[k].coordinates for k in range(nc)], float)
        for k in range(nc, len(el.nodes)):
            N = np.asarray(lin.BATCH_SHAPE_FUNCTIONS(*cls.REFERENCE_NODES[k]), float)
            el.nodes[k].coordinates = list(N @ Xc)
    dom.generate_equation_numbers()
    U = np.zeros(dom.total_dofs)
    X0 = np.full(d, 3.0)
    interior = []
    for node in dom.nodes.values():
        u = (F - np.eye(d)) @ (np.asarray(node.coordinates, float) - X0)
        for a, nm in enumerate(cls.DOF_NAMES):
            U[node.dofs[nm]] = u[a]
        if node.id not in boundary:
            interior += [node.dofs[nm] for nm in cls.DOF_NAMES]
    return dom, U, interior


_F_PATCH = {2: rotation(60.0, 2) @ np.diag([1.02, 0.99]),
            3: rotation(50.0, 3) @ np.array([[1.02, 0.004, -0.003], [0.004, 0.99, 0.006],
                                             [-0.003, 0.006, 1.01]])}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("kind", ["isotropic", "anisotropic"])
def test_parche_de_F_constante(name, kind):
    """Campo ``u = (F − I)·X`` en todos los nodos de una malla distorsionada:
    residuo nulo en los nodos interiores y ``E = ½(FᵀF − I)`` en todos los
    puntos (Jetteur–Cescotto; con F general en 3D detecta una permutación
    23↔13 hecha a la vez en B_L y en E)."""
    cls = ElementRegistry.get(name)
    dim = len(cls.DOF_NAMES)
    F = _F_PATCH[dim]
    if kind == "isotropic":
        mat = Elastic2D(E_MOD, 0.2, hypothesis="plane_stress") if dim == 2 else Elastic3D(E_MOD, 0.2)
    elif dim == 2:
        mat = Orthotropic2D(E1=4e10, E2=1e10, G12=5e9, nu12=0.25, theta=0.4)
    else:
        pytest.skip("sin material ortótropo 3D")
    dom, U, interior = _patch_domain(cls, F, mat)
    _, F_int = Assembler(dom).assemble_non_linear_system(U)
    assert interior
    assert np.max(np.abs(F_int[interior])) <= 1e-10 * np.max(np.abs(F_int))
    E_exact = 0.5 * (F.T @ F - np.eye(dim))
    voigt = ([E_exact[0, 0], E_exact[1, 1], 2 * E_exact[0, 1]] if dim == 2 else
             [E_exact[0, 0], E_exact[1, 1], E_exact[2, 2],
              2 * E_exact[0, 1], 2 * E_exact[1, 2], 2 * E_exact[0, 2]])
    for el in dom.elements.values():
        np.testing.assert_allclose(el.green_lagrange_strains(U),
                                   np.tile(voigt, (el.state.num_ip, 1)), rtol=0, atol=1e-13)


# ---------------------------------------------------------------------------
# Elemento invertido (spec §13)
# ---------------------------------------------------------------------------

def test_elemento_invertido_lanza_el_error_con_su_id():
    X = element_coords(Quad4TL)
    el = build(Quad4TL, X, material_for(2))
    u = homogeneous(np.diag([1.0, -0.5]), X)        # y → −y: det F < 0
    with pytest.raises(ElementInversionError) as info:
        el.compute_element_state(u)
    assert info.value.element_id == 1
    assert not isinstance(info.value, ValueError)


def _inverting_once(asm, dof, limit):
    """El ensamblaje lanza ``ElementInversionError`` la primera vez que un
    iterado lleva ``|U[dof]|`` por encima de ``limit``: un iterado que
    invierte un elemento, sin depender de cuándo lo hace la física."""
    original = asm.assemble_non_linear_system
    state = {"raised": 0}

    def wrapped(U, **kw):
        if state["raised"] == 0 and abs(U[dof]) > limit:
            state["raised"] += 1
            raise ElementInversionError(7, "Quad4TL", 0, -0.1)
        return original(U, **kw)
    asm.assemble_non_linear_system = wrapped
    return state


@pytest.mark.parametrize("line_search", [False, True])
def test_elemento_invertido_en_un_iterado(line_search):
    """Sin búsqueda en línea el intento fracasa y el solver biseca el paso;
    con ella, el punto invertido cuenta como residuo infinito y se retrocede
    (spec §13, ADR 0046 punto 4). La solución es la misma."""
    dom, F, tip = _cantilever(Quad4TL, nx=4)
    F = 0.01 * F                                  # casi lineal
    ref = solidum.run(dom, solver=NonlinearSolver(Assembler(dom), num_steps=1), F_applied=F)
    dof = tip.dofs["uy"]
    dom, F2, tip = _cantilever(Quad4TL, nx=4)
    asm = Assembler(dom)
    state = _inverting_once(asm, dof, 0.75 * abs(ref.U[dof]))
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1,
                                                                 line_search=line_search),
                    F_applied=0.01 * F2)
    assert state["raised"] == 1
    assert r.converged
    assert (r.num_steps == 1) if line_search else (r.num_steps > 1)
    np.testing.assert_allclose(r.U, ref.U, rtol=0, atol=1e-6 * np.max(np.abs(ref.U)))


# ---------------------------------------------------------------------------
# Salida, energía y rango
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", [Quad4TL, Hex8TL])
def test_salida_en_un_estado_homogeneo(cls):
    """Estiramiento uniaxial λ girado θ: Cauchy = J⁻¹·F·S·Fᵀ, PK2 y Von Mises
    de cada uno con sus valores cerrados."""
    X = element_coords(cls)
    d = X.shape[1]
    mat = Elastic2D(E_MOD, 0.0, hypothesis="plane_stress") if d == 2 else Elastic3D(E_MOD, 0.0)
    el = build(cls, X, mat)
    lam, theta = 1.01, 35.0
    R = rotation(theta, d, axis=(0.0, 0.0, 1.0)) if d == 3 else rotation(theta, 2)
    F = R @ np.diag([lam] + [1.0] * (d - 1))
    u = homogeneous(F, X)
    el.compute_element_state(u)
    el.state.commit()
    out = el.point_output(_global(el, u))
    S11 = E_MOD * 0.5 * (lam ** 2 - 1)          # SVK con ν = 0
    sig = lam * S11                              # σ = J⁻¹·λ²·S, J = λ
    n = R[:, 0]
    expected = np.zeros(6)
    expected[0], expected[1], expected[3] = sig * n[0] ** 2, sig * n[1] ** 2, sig * n[0] * n[1]
    np.testing.assert_allclose(out["stress"], np.tile(expected, (el.state.num_ip, 1)),
                               rtol=0, atol=1e-10 * S11)
    np.testing.assert_allclose(out["pk2_stress"][:, 0], S11, rtol=1e-12)
    from solidum.utils.vtk_exporter import von_mises_rows
    np.testing.assert_allclose(von_mises_rows(out["stress"]), sig, rtol=1e-12)
    np.testing.assert_allclose(von_mises_rows(out["pk2_stress"]), S11, rtol=1e-12)
    gs = el.compute_gauss_state(_global(el, u))
    np.testing.assert_allclose(gs["stress"], out["stress"][:, [0, 1, 3]] if d == 2 else out["stress"],
                               rtol=0, atol=1e-10 * S11)
    # Almansi e = ½(1 − λ⁻²)·n⊗n en ejes de la deformada; Green-Lagrange
    # E = ½(λ² − 1) en el eje de la referencia (x). Voigt engineering.
    ea, Ea = 0.5 * (1.0 - lam ** -2), 0.5 * (lam ** 2 - 1.0)
    if d == 2:
        e_exp, E_exp = [ea * n[0] ** 2, ea * n[1] ** 2, 2 * ea * n[0] * n[1]], [Ea, 0.0, 0.0]
    else:
        e_exp = [ea * n[0] ** 2, ea * n[1] ** 2, ea * n[2] ** 2,
                 2 * ea * n[0] * n[1], 2 * ea * n[1] * n[2], 2 * ea * n[0] * n[2]]
        E_exp = [Ea, 0, 0, 0, 0, 0]
    for key, exp in (("strain", e_exp), ("green_lagrange_strain", E_exp)):
        np.testing.assert_allclose(out[key], np.tile(exp, (el.state.num_ip, 1)), rtol=0, atol=1e-14)
        np.testing.assert_allclose(gs[key], np.tile(exp, (el.state.num_ip, 1)), rtol=0, atol=1e-14)


@pytest.mark.parametrize("name", NAMES)
def test_energia_almacenada_y_fuerzas_nodales_del_estado(name):
    cls = ElementRegistry.get(name)
    X = element_coords(cls)
    d = X.shape[1]
    el = build(cls, X, material_for(d))
    F = rotation(80.0, d) @ (np.eye(d) + np.diag([6e-3, -2e-3, 1e-3][:d]))
    u = homogeneous(F, X)
    _, f = el.compute_element_state(u)
    el.state.commit()
    U = _global(el, u)
    np.testing.assert_allclose(el.nodal_forces(U), f, rtol=0, atol=1e-12 * np.max(np.abs(f)))
    # Estado homogéneo: ½·S:E·V₀ en forma cerrada.
    E = 0.5 * (F.T @ F - np.eye(d))
    E_v = ([E[0, 0], E[1, 1], 2 * E[0, 1]] if d == 2 else
           [E[0, 0], E[1, 1], E[2, 2], 2 * E[0, 1], 2 * E[1, 2], 2 * E[0, 2]])
    C = el.material.compute_state(np.zeros(len(E_v)), None)[1]
    pts, w = el.batch_quadrature()
    V0 = 0.0
    dN = np.empty((d, len(X)))
    for p, wg in zip(pts, w):
        V0 += wg * type(el).BATCH_GRADIENT(p, np.ascontiguousarray(X), dN)
    V0 *= THICK if d == 2 else 1.0
    expected = 0.5 * np.dot(E_v, C @ E_v) * V0
    assert el.stored_energy(U) == pytest.approx(expected, rel=1e-10)


def test_medida_de_rango_green_lagrange():
    X = element_coords(Quad4TL)
    el = build(Quad4TL, X, Elastic2D(E_MOD, 0.2, hypothesis="plane_strain"))
    for e1, e2 in ((0.012, -0.004), (0.008, 0.003)):
        C = np.eye(2) + 2 * np.diag([e1, e2])
        F = rotation(70.0, 2) @ np.sqrt(C)
        U = _global(el, homogeneous(F, X))
        assert el.small_strain_measures(U)["green_lagrange"] == pytest.approx(max(abs(e1), abs(e2)),
                                                                              rel=1e-10)


def test_rango_en_esfuerzo_plano_incluye_E33_del_material():
    """Q10: en esfuerzo plano la medida incluye |E_33| cuando el material lo
    da (plasticidad isócora: el espesor se deforma más que el plano)."""
    X = element_coords(Quad4TL)
    mat = VonMises2D(E_MOD, 0.3, sigma_y=2.0e7, H=0.0, hypothesis="plane_stress")
    el = build(Quad4TL, X, mat)
    F = np.diag([1.008, 1.008])                  # biaxial, plástico
    u = homogeneous(F, X)
    el.compute_element_state(u)
    el.state.commit()
    U = _global(el, u)
    E_plane = 0.5 * (1.008 ** 2 - 1)
    m = el.small_strain_measures(U)["green_lagrange"]
    e33 = mat.out_of_plane_strain(np.asarray(el.state.stresses[0]), el.state.vars[0])
    assert abs(e33) > E_plane
    assert m == pytest.approx(abs(e33), rel=1e-12)


def test_cauchy_con_sigma_zz_de_deformacion_plana():
    """σ_33 = S_33/J con S_33 del material aplicado a S (no a σ)."""
    F = np.array([[[1.01, 0.02], [0.0, 0.99]]])
    S = np.array([[2.0e6, -1.0e6, 3.0e5]])
    nu = 0.25
    S33 = nu * (S[0, 0] + S[0, 1])
    cauchy, pk2 = stress_measures(F, S, np.array([S33]))
    J = np.linalg.det(F[0])
    assert cauchy[0, 2] == pytest.approx(S33 / J, rel=1e-14)
    assert pk2[0, 2] == pytest.approx(S33, rel=1e-14)


# ---------------------------------------------------------------------------
# Análisis lineal (Q4) y análisis completo
# ---------------------------------------------------------------------------

def _cantilever(cls, nx=8, L=2.0, h=0.25):
    dom = Domain()
    order = 2 if cls in (Quad9TL, ElementRegistry.get("Quad9")) else 1
    nxn, nyn = order * nx + 1, order + 1
    ids = np.zeros((nxn, nyn), int)
    k = 0
    for i in range(nxn):
        for j in range(nyn):
            k += 1
            ids[i, j] = k
            dom.add_node(k, [L * i / (nxn - 1), h * (j / (nyn - 1) - 0.5)])
    mat = Elastic2D(2.0e8, 0.0, hypothesis="plane_stress")
    for i in range(nx):
        a = order * i
        if order == 2:
            c = [ids[a, 0], ids[a + 2, 0], ids[a + 2, 2], ids[a, 2], ids[a + 1, 0],
                 ids[a + 2, 1], ids[a + 1, 2], ids[a, 1], ids[a + 1, 1]]
        else:
            c = [ids[a, 0], ids[a + 1, 0], ids[a + 1, 1], ids[a, 1]]
        dom.add_element(cls(i + 1, [dom.nodes[n] for n in c], mat, thickness=THICK))
    for j in range(nyn):
        dom.nodes[ids[0, j]].fix_dof("ux", 0.0)
        dom.nodes[ids[0, j]].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    EI = 2.0e8 * THICK * h ** 3 / 12.0
    F = np.zeros(dom.total_dofs)
    w = [1 / 6, 4 / 6, 1 / 6] if order == 2 else [0.5, 0.5]
    for j in range(nyn):
        F[dom.nodes[ids[-1, j]].dofs["uy"]] = -10.0 * EI / L ** 2 * w[j]
    return dom, F, dom.nodes[ids[-1, nyn // 2 if order == 2 else 0]]


@pytest.mark.parametrize("name", NAMES)
def test_analisis_lineal_con_tl_es_el_del_padre(name):
    """Q4: en un análisis lineal el TL es su linealización en u = 0: mismos
    desplazamientos, reacciones, esfuerzos y deformaciones que el padre, aun
    con desplazamientos grandes. Al redondeo, no bit a bit: el padre se
    ensambla por lotes (hallazgo 2 del teórico)."""
    from solidum.mesh.structured import structured_mesh
    out = []
    for cls in (ElementRegistry.get(name), parent_of(ElementRegistry.get(name))):
        d = len(cls.DOF_NAMES)
        kw = {"thickness": THICK} if d == 2 else {}
        mat = Elastic2D(2.0e8, 0.25, hypothesis="plane_stress") if d == 2 else Elastic3D(2.0e8, 0.25)
        mesh = structured_mesh(cls, (4, 2, 2)[:d], size=(4.0, 1.0, 1.0)[:d],
                               material=mat, **kw)
        dom = mesh.domain
        for node in mesh.nodes_on("xmin"):
            for nm in cls.DOF_NAMES:
                node.fix_dof(nm, 0.0)
        dom.generate_equation_numbers()
        F = np.zeros(dom.total_dofs)
        tip = mesh.nodes_on("xmax")
        for node in tip:
            F[node.dofs["uy"]] = -2.0e7 * (THICK if d == 2 else 1.0) / len(tip)
        r = solidum.run(dom, solver=LinearSolver(Assembler(dom)), F_applied=F)
        gs = [e.compute_gauss_state(r.U) for e in dom.elements.values()]
        out.append((r.U, r.R, np.vstack([g["stress"] for g in gs]),
                    np.vstack([g["strain"] for g in gs])))
    tl, p = out
    assert np.max(np.abs(tl[0])) > 0.05                       # desplazamientos grandes
    for a, b in zip(tl, p):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * np.max(np.abs(b)))


def test_voladizo_de_mattiasson():
    """Escalón N1.2 corto (la escalera completa la corre el validador):
    PL²/EI = 10 con Quad9TL, punta en u/L = −0.55500, v/L = 0.81061."""
    dom, F, tip = _cantilever(Quad9TL, nx=24, L=4.0, h=0.08)
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=10), F_applied=F)
    assert r.converged
    assert r.U[tip.dofs["ux"]] / 4.0 == pytest.approx(-0.55500, abs=2e-3)
    assert -r.U[tip.dofs["uy"]] / 4.0 == pytest.approx(0.81061, abs=2e-3)


@pytest.mark.parametrize("offset", [(1.0e5, 2.0e5), (5.0e5, 1.0e6)])
def test_piso_de_redondeo_con_coordenadas_desplazadas(offset):
    """ADR 0046 punto 9 (ADR 0007): H sale de dN/dX·u, sin restar posiciones,
    así que el mismo voladizo lejos del origen converge en los mismos pasos a
    la misma solución, a la tolerancia del criterio."""
    def run(off):
        dom, F, tip = _cantilever(Quad4TL, nx=8, L=2.0, h=0.25)
        for node in dom.nodes.values():
            node.coordinates = [node.coordinates[0] + off[0], node.coordinates[1] + off[1]]
        asm = Assembler(dom)
        return solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                           F_applied=0.5 * F)
    r0, r1 = run((0.0, 0.0)), run(offset)
    assert r0.converged and r1.converged
    assert r1.num_steps == r0.num_steps
    np.testing.assert_allclose(r1.U, r0.U, rtol=0, atol=1e-5 * np.max(np.abs(r0.U)))
