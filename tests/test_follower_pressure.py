"""Presión seguidora a nivel de elemento (ADR 0047, paso 1; spec ``Quad4TL``
§12 y su ``acceptance``).

Invariantes, en los diez sólidos TL (derivados del registro):

- en ``u = 0`` la seguidora es la muerta: ``f(0) = compute_*_traction(−p·n)``;
- ``K_L = −∂f/∂u`` (diferencias centradas, error relativo a ``‖K_L‖``) en un
  estado con giro grande y deformación;
- la regla de cada borde o cara integra ``f`` y ``K_L`` exactamente (igual que
  una regla de orden alto);
- sobre una superficie cerrada con ``p`` uniforme la resultante y el momento
  son nulos y ``K_L`` es simétrica; abierta, no;
- las fuerzas giran con el cuerpo; ``f`` y ``K_L`` son proporcionales a
  ``t₀`` (borde a borde) y a ``p``;
- con coordenadas lejos del origen y una traslación rígida grande, ``f`` sigue
  linealizándose con ``K_L`` (forma con coordenadas relativas);
- el criterio estructural de simetría coincide con ``‖K_L − K_Lᵀ‖`` medida en
  los grados de libertad libres (casos de las tablas del teórico) y nunca da
  «simétrica» de más en mallas aleatorias;
- la evaluación global es la suma de la de cada elemento (misma función);
- admiten la presión seguidora todos los elementos de cinemática no lineal con
  cargas de cara, y ninguno de cinemática lineal.
"""
import logging

import numpy as np
import pytest

from solidum.core.domain import Domain
from solidum.core.follower_load import FollowerLoad, FollowerPressure
from solidum.math.distributed_loads import _lagrange_1d
from solidum.math.follower_pressure import (
    FollowerSurface,
    build_follower_load,
    element_follower_pressure,
    follower_asymmetry,
    follower_forces,
    supports_follower_pressure,
)
from solidum.materials.elastic_2d import Elastic2D
from solidum.materials.elastic_3d import Elastic3D
from solidum.registry import ElementRegistry, QuadratureRegistry

P = 2.5e5
THICK = 0.3
# Los elementos del programa principal que admiten la presión seguidora, con
# la función única que lo decide (ADR 0047, punto 2), no con una lista.
NAMES = sorted(n for n in ElementRegistry.names()
               if supports_follower_pressure(ElementRegistry.get(n))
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


def _material(d):
    return (Elastic2D(3.0e10, 0.2, hypothesis="plane_strain") if d == 2
            else Elastic3D(3.0e10, 0.2))


def _element(name, X=None, thickness=THICK, seed=3):
    """El elemento ``name`` en un dominio propio, sobre su celda de referencia
    distorsionada (aristas cuadráticas curvas) y alejada del origen."""
    cls = ElementRegistry.get(name)
    d = len(cls.DOF_NAMES)
    if X is None:
        rng = np.random.default_rng(seed)
        ref = np.asarray(cls.REFERENCE_NODES, float)
        A = np.eye(d) * 1.7 + 0.2 * rng.standard_normal((d, d))
        X = ref @ A.T + 0.03 * rng.standard_normal(ref.shape) + 5.0
    dom = Domain()
    for i, x in enumerate(X, start=1):
        dom.add_node(i, list(x))
    kw = {"thickness": thickness} if d == 2 else {}
    el = cls(1, [dom.nodes[i] for i in range(1, len(X) + 1)], _material(d), **kw)
    dom.add_element(el)
    dom.generate_equation_numbers()
    return dom, el


def _sides(el):
    d = len(el.DOF_NAMES)
    return ("edge", len(el.EDGE_NODES)) if d == 2 else ("face", len(el.FACE_NODES))


def _compute(el, kind):
    return el.compute_edge_follower_pressure if kind == "edge" else el.compute_face_follower_pressure


def _deformed(el, theta=45.0, strain=0.01, seed=2):
    """Desplazamientos de un estado con giro ``theta`` y deformación ~``strain``."""
    d = len(el.DOF_NAMES)
    X = el.get_coordinate_matrix(ndim=d)
    rng = np.random.default_rng(seed)
    F = rotation(theta, d) @ (np.eye(d) + strain * rng.standard_normal((d, d)))
    u = ((F - np.eye(d)) @ (X - X[0]).T).T
    return (u + 0.2 * strain * rng.standard_normal(u.shape)).reshape(-1)


# ---------------------------------------------------------------------------
# Elemento: límite muerto, tangente, cuadratura
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_follower_pressure_at_zero_displacement_is_the_dead_pressure(name):
    _, el = _element(name)
    kind, n = _sides(el)
    dead = el.compute_edge_traction if kind == "edge" else el.compute_face_traction
    zero = np.zeros(len(el.nodes) * len(el.DOF_NAMES))
    field = lambda X: P * (1.0 + 0.1 * X[0] - 0.05 * X[1])  # noqa: E731
    for i in range(n):
        for p, t in ((P, lambda x, nn: -P * np.asarray(nn)),
                     (field, lambda x, nn: -field(x) * np.asarray(nn))):
            f, _ = _compute(el, kind)(i, p, zero)
            ref = dead(i, t)
            np.testing.assert_allclose(f, ref, rtol=0, atol=1e-13 * np.abs(ref).max())


@pytest.mark.parametrize("name", NAMES)
def test_load_stiffness_is_minus_the_derivative_of_the_follower_forces(name):
    _, el = _element(name)
    kind, n = _sides(el)
    u = _deformed(el)
    h = 1e-6
    for i in range(n):
        compute = _compute(el, kind)
        _, K = compute(i, P, u)
        K_fd = np.zeros_like(K)
        for j in range(u.size):
            e = np.zeros(u.size)
            e[j] = h
            K_fd[:, j] = -(compute(i, P, u + e)[0] - compute(i, P, u - e)[0]) / (2 * h)
        assert np.linalg.norm(K - K_fd) <= 1e-6 * np.linalg.norm(K)


def _high_order_surface(el, surface):
    """La misma cara con una regla de orden alto (Gauss 10 por variable; en un
    triángulo, la transformación de Duffy)."""
    s, w = np.polynomial.legendre.leggauss(10)
    if surface.kind == "edge":
        N, dN = _lagrange_1d(len(surface.local_nodes), s)
        return FollowerSurface("edge", surface.local_nodes, N, dN[:, None, :], w,
                               surface.scale, ("alta",))
    cls = type(el)
    if len(surface.local_nodes) in (3, 6):
        a = (1.0 + s) / 2.0
        pts = [(ai, (1.0 - ai) * (1.0 + bj) / 2.0) for ai in a for bj in s]
        wts = [wi * wj * (1.0 - ai) / 4.0 for ai, wi in zip(a, w) for wj in w]
    else:
        pts = [(si, sj) for si in s for sj in s]
        wts = [wi * wj for wi in w for wj in w]
    N = np.array([cls._FACE_N_FN(a, b) for a, b in pts])
    dN = np.array([cls._FACE_DN_FN(a, b) for a, b in pts])
    return FollowerSurface("face", surface.local_nodes, N, dN, np.asarray(wts), 1.0,
                           ("alta",), surface.edges)


@pytest.mark.parametrize("name", NAMES)
def test_the_face_rule_integrates_the_follower_pressure_exactly(name):
    # Grado 2p−1 en un borde, 3p−1 por variable en un cuadrilátero, 3p−2 en un
    # triángulo: la regla del elemento da lo mismo que una de orden alto.
    _, el = _element(name)
    kind, n = _sides(el)
    u = _deformed(el)
    for i in range(n):
        surface = el.follower_surface_data(kind, i)
        f, K = element_follower_pressure(el, surface, P, u)
        f_hi, K_hi = element_follower_pressure(el, _high_order_surface(el, surface), P, u)
        np.testing.assert_allclose(f, f_hi, rtol=0, atol=1e-13 * np.abs(f_hi).max())
        np.testing.assert_allclose(K, K_hi, rtol=0, atol=1e-13 * np.abs(K_hi).max())


# ---------------------------------------------------------------------------
# Superficie cerrada, giro, escalado, coordenadas lejos del origen
# ---------------------------------------------------------------------------

def _all_sides(el, u, p=P):
    kind, n = _sides(el)
    f = np.zeros(u.size)
    K = np.zeros((u.size, u.size))
    for i in range(n):
        fi, Ki = _compute(el, kind)(i, p, u)
        f += fi
        K += Ki
    return f, K


@pytest.mark.parametrize("name", NAMES)
def test_uniform_pressure_on_a_closed_surface_has_no_resultant_and_symmetric_stiffness(name):
    _, el = _element(name)
    d = len(el.DOF_NAMES)
    u = _deformed(el, theta=130.0)
    f, K = _all_sides(el, u)
    x = el.get_coordinate_matrix(ndim=d) + u.reshape(-1, d)
    fn = f.reshape(-1, d)
    scale = np.abs(f).sum()
    np.testing.assert_allclose(fn.sum(axis=0), 0.0, atol=1e-12 * scale)
    moment = (np.cross(x, fn) if d == 3 else x[:, 0] * fn[:, 1] - x[:, 1] * fn[:, 0]).sum(axis=0)
    np.testing.assert_allclose(moment, 0.0, atol=1e-12 * scale * np.abs(x).max())
    assert np.linalg.norm(K - K.T) <= 1e-12 * np.linalg.norm(K)
    # Abierta (un solo borde o cara, todo libre): no simétrica.
    kind, _ = _sides(el)
    _, K1 = _compute(el, kind)(0, P, u)
    assert np.linalg.norm(K1 - K1.T) > 1e-3 * np.linalg.norm(K1)


@pytest.mark.parametrize("name", NAMES)
def test_follower_forces_rotate_with_the_body(name):
    _, el = _element(name)
    d = len(el.DOF_NAMES)
    X = el.get_coordinate_matrix(ndim=d)
    u = _deformed(el)
    R = rotation(73.0, d)
    u_rot = ((X + u.reshape(-1, d)) @ R.T - X).reshape(-1)
    kind, n = _sides(el)
    for i in range(n):
        f, _ = _compute(el, kind)(i, P, u)
        f_rot, _ = _compute(el, kind)(i, P, u_rot)
        expected = (f.reshape(-1, d) @ R.T).reshape(-1)
        np.testing.assert_allclose(f_rot, expected, rtol=0, atol=1e-12 * np.abs(f).max())


@pytest.mark.parametrize("name", NAMES)
def test_follower_forces_and_stiffness_scale_with_thickness_and_pressure(name):
    # Reglas §6: parámetros ≠ 1; con t₀ = 1 o p = 1 un factor olvidado sería
    # la identidad.
    cls = ElementRegistry.get(name)
    d = len(cls.DOF_NAMES)
    _, el = _element(name)
    u = _deformed(el)
    f, K = _all_sides(el, u)
    f2, K2 = _all_sides(el, u, p=3.0 * P)
    np.testing.assert_allclose(f2, 3.0 * f, rtol=1e-13, atol=1e-13 * np.abs(f).max())
    np.testing.assert_allclose(K2, 3.0 * K, rtol=1e-13, atol=1e-13 * np.abs(K).max())
    if d == 2:
        _, el_t = _element(name, thickness=0.7)
        ft, Kt = _all_sides(el_t, u)
        np.testing.assert_allclose(ft, f * 0.7 / THICK, rtol=1e-13,
                                   atol=1e-13 * np.abs(ft).max())
        np.testing.assert_allclose(Kt, K * 0.7 / THICK, rtol=1e-13,
                                   atol=1e-13 * np.abs(Kt).max())


@pytest.mark.parametrize("name", NAMES)
def test_follower_forces_linearize_far_from_the_origin_and_after_a_large_translation(name):
    # Lección del ADR 0007 (revisión del teórico del 2026-12-18): con X + 1e6,
    # una traslación rígida de 1e6 e incrementos de 1e-9, f(u + δ) − f(u) =
    # −K_L·δ salvo el redondeo de f; con coordenadas absolutas el error es O(1).
    cls = ElementRegistry.get(name)
    d = len(cls.DOF_NAMES)
    rng = np.random.default_rng(7)
    ref = np.asarray(cls.REFERENCE_NODES, float)
    X = ref @ (np.eye(d) * 1.7 + 0.2 * rng.standard_normal((d, d))).T + 1.0e6
    _, el = _element(name, X=X)
    base = (np.full((len(X), d), 1.0e6) + 0.05 * rng.standard_normal((len(X), d))).reshape(-1)
    delta = (base + 1e-9 * rng.standard_normal(base.size)) - base   # el incremento representado
    kind, n = _sides(el)
    for i in range(n):
        f0, K0 = _compute(el, kind)(i, P, base)
        f1, _ = _compute(el, kind)(i, P, base + delta)
        lin = -K0 @ delta
        assert np.linalg.norm((f1 - f0) - lin) <= 1e-4 * np.linalg.norm(lin)


# ---------------------------------------------------------------------------
# Criterio estructural de simetría frente a la asimetría medida
# ---------------------------------------------------------------------------

_NAMES_3 = ("ux", "uy", "uz")


def _prescribed(dom):
    return {n.id: {_NAMES_3.index(c): v for c, v in n.boundary_conditions.items()}
            for n in dom.nodes.values() if n.boundary_conditions}


def _state(dom, seed=4, amp=0.3):
    """Estado deformado: los grados de libertad prescritos con su valor y los
    libres al azar (desplazamientos del orden de ``amp``·tamaño)."""
    rng = np.random.default_rng(seed)
    U = amp * rng.standard_normal(dom.total_dofs)
    for node in dom.nodes.values():
        for c, v in node.boundary_conditions.items():
            U[node.dofs[c]] = v
    return U


def _measured_asymmetry(dom, F):
    _, K = follower_forces(F.follower, _state(dom), dom, stiffness=True)
    free = sorted(i for n in dom.nodes.values() for c, i in n.dofs.items()
                  if c not in n.boundary_conditions)
    Kf = K[free][:, free].toarray()
    # Relativa a la K_L completa: la reducida puede ser nula (una sola
    # dirección libre en una cara plana).
    return np.linalg.norm(Kf - Kf.T) / np.linalg.norm(K.toarray())


def _verdicts(dom, F):
    """(veredicto del criterio: simétrica, asimetría medida)."""
    return follower_asymmetry(F.follower, _prescribed(dom)) is None, _measured_asymmetry(dom, F)


def _grid(nx, ny, thickness=None, x0=0.0, y0=0.0, first=1, dom=None, eid0=1):
    """Malla de nx × ny Quad4TL de lado 1; devuelve el dominio, los elementos
    ``e[i][j]`` y el contorno antihorario como ``[(elemento, borde)]``."""
    dom = dom or Domain()
    ids = {}
    k = first
    for i in range(nx + 1):
        for j in range(ny + 1):
            key = (x0 + i, y0 + j)
            existing = next((n for n in dom.nodes.values()
                             if tuple(n.coordinates) == (float(key[0]), float(key[1]))), None)
            if existing is not None:
                ids[(i, j)] = existing.id
                continue
            while k in dom.nodes:
                k += 1
            dom.add_node(k, [float(key[0]), float(key[1])])
            ids[(i, j)] = k
    mat = _material(2)
    e = [[None] * ny for _ in range(nx)]
    eid = eid0
    for i in range(nx):
        for j in range(ny):
            t = THICK if thickness is None else thickness[i][j]
            nodes = [dom.nodes[ids[c]] for c in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
            e[i][j] = type_quad4tl()(eid, nodes, mat, thickness=t)
            dom.add_element(e[i][j])
            eid += 1
    loop = ([(e[i][0], 0) for i in range(nx)] + [(e[nx - 1][j], 1) for j in range(ny)]
            + [(e[i][ny - 1], 2) for i in reversed(range(nx))]
            + [(e[0][j], 3) for j in reversed(range(ny))])
    return dom, e, loop, ids


def type_quad4tl():
    return ElementRegistry.get("Quad4TL")


def _load(dom, sides, p):
    return build_follower_load(dom, [(el, "edge", k, p) for el, k in sides])


def _fix(dom, node_id, **values):
    for c, v in values.items():
        dom.nodes[node_id].fix_dof(c, v)


def _cases_2d():
    cases = {}
    dom, _, loop, _ = _grid(3, 2)
    cases["lazo cerrado, p uniforme"] = (dom, _load(dom, loop, P), True)

    dom, _, loop, _ = _grid(2, 1, thickness=[[0.3], [0.5]])
    cases["lazo cerrado, espesor escalonado"] = (dom, _load(dom, loop, P), False)

    dom, _, loop, ids = _grid(3, 1)
    cases["borde abierto libre"] = (dom, _load(dom, loop[:3], P), False)

    dom, _, loop, ids = _grid(3, 1)
    _fix(dom, ids[(0, 0)], uy=0.0)
    _fix(dom, ids[(3, 0)], uy=0.0)
    cases["borde abierto con rodillos en los extremos"] = (dom, _load(dom, loop[:3], P), True)

    dom, _, loop, _ = _grid(3, 2)
    F = build_follower_load(dom, [(el, "edge", k, 2.0 * P if k == 0 else P) for el, k in loop])
    cases["lazo cerrado, p por tramos"] = (dom, F, False)

    dom, _, loop, _ = _grid(3, 2)
    F = build_follower_load(dom, [(el, "edge", k, lambda X: P * (1.0 + 0.2 * X[0]))
                                  for el, k in loop])
    cases["lazo cerrado, campo p(X)"] = (dom, F, False)

    # Dos elementos que se tocan en un vértice V = (1, 1).
    dom, eA, loopA, idsA = _grid(1, 1)
    dom, eB, loopB, idsB = _grid(1, 1, x0=1.0, y0=1.0, dom=dom, eid0=2)
    V = idsA[(1, 1)]
    assert idsB[(0, 0)] == V
    _fix(dom, idsA[(0, 1)], ux=0.0, uy=0.0)
    _fix(dom, idsB[(1, 0)], ux=0.0, uy=0.0)
    F = build_follower_load(dom, [(eA[0][0], "edge", 2, P), (eB[0][0], "edge", 0, P)])
    cases["vértice con dos bordes salientes"] = (dom, F, False)

    dom, eA, loopA, _ = _grid(1, 1)
    dom, eB, loopB, _ = _grid(1, 1, x0=1.0, y0=1.0, dom=dom, eid0=2)
    F = build_follower_load(dom, [(el, "edge", k, 1.0 * P) for el, k in loopA]
                            + [(el, "edge", k, 3.0 * P) for el, k in loopB])
    cases["dos lazos con un nodo común, p = 1 y 3"] = (dom, F, True)

    dom, _, loop, ids = _grid(3, 2)
    _fix(dom, ids[(0, 0)], ux=0.0, uy=0.0)
    _fix(dom, ids[(3, 0)], ux=0.0, uy=0.0)
    F = build_follower_load(dom, [(el, "edge", k, 2.0 * P if k == 0 else P) for el, k in loop])
    cases["saltos de p con los nodos del salto fijos"] = (dom, F, True)
    return cases


_CASES_2D = _cases_2d()


@pytest.mark.parametrize("case", sorted(_CASES_2D))
def test_symmetry_criterion_matches_the_measured_asymmetry_in_2d(case):
    dom, F, expected = _CASES_2D[case]
    criterion, measured = _verdicts(dom, F)
    assert criterion is expected
    if expected:
        assert measured <= 1e-12
    else:
        assert measured > 1e-3


NAMES_3D = [n for n in NAMES if len(ElementRegistry.get(n).DOF_NAMES) == 3]


def _solid(name, seed=5, cut=False, edit=None):
    """Elemento 3D en su celda de referencia distorsionada; con ``cut``, los
    nodos de la cara en x mínima conservan esa x (un plano de simetría);
    ``edit(X, face)`` retoca las coordenadas. Devuelve el dominio, el elemento
    y el índice de esa cara."""
    cls = ElementRegistry.get(name)
    ref = np.asarray(cls.REFERENCE_NODES, float)
    rng = np.random.default_rng(seed)
    X = ref @ (np.eye(3) + 0.15 * rng.standard_normal((3, 3))).T
    X += 0.04 * rng.standard_normal(X.shape)
    plane = next(k for k, face in enumerate(cls.FACE_NODES)
                 if np.all(ref[list(face), 0] == ref[:, 0].min()))
    if cut:
        X[list(cls.FACE_NODES[plane]), 0] = -2.0
    if edit is not None:
        edit(X, cls.FACE_NODES[plane])
    dom, el = _element(name, X=X)
    return dom, el, plane


def _cases_3d(name):
    cases = {}
    n_faces = len(ElementRegistry.get(name).FACE_NODES)
    dom, el, _ = _solid(name)
    cases["superficie cerrada, p uniforme"] = (
        dom, build_follower_load(dom, [(el, "face", k, P) for k in range(n_faces)]), True)
    dom, el, _ = _solid(name)
    cases["una cara, libre"] = (dom, build_follower_load(dom, [(el, "face", 0, P)]), False)
    dom, el, _ = _solid(name)
    cases["superficie cerrada, campo p(X)"] = (dom, build_follower_load(
        dom, [(el, "face", k, lambda X: P * (1.0 + 0.3 * X[2])) for k in range(n_faces)]), False)
    for label, values, expected in (("cortada por un plano de simetría", (0.0, 0.0), True),
                                    ("plano con el mismo desplazamiento impuesto", (0.05, 0.05),
                                     True),
                                    ("plano con desplazamientos impuestos distintos",
                                     (0.05, 0.08), False),
                                    ("cortada sin restringir el plano", None, False)):
        dom, el, plane = _solid(name, cut=True)
        if values is not None:
            for j, a in enumerate(el.FACE_NODES[plane]):
                el.nodes[a].fix_dof("ux", values[j % 2])
        F = build_follower_load(dom, [(el, "face", k, P) for k in range(n_faces) if k != plane])
        cases[label] = (dom, F, expected)
    dom, el, _ = _solid(name)
    for a in el.FACE_NODES[0]:
        el.nodes[a].fix_dof("uy", 0.0)
        el.nodes[a].fix_dof("uz", 0.0)
    cases["una cara con una sola dirección libre"] = (
        dom, build_follower_load(dom, [(el, "face", 0, P)]), True)
    return cases


@pytest.mark.parametrize("name", NAMES_3D)
def test_symmetry_criterion_matches_the_measured_asymmetry_in_3d(name):
    for label, (dom, F, expected) in _cases_3d(name).items():
        criterion, measured = _verdicts(dom, F)
        assert criterion is expected, label
        if expected:
            assert measured <= 1e-12, label
        else:
            assert measured > 1e-3, label


@pytest.mark.parametrize("name", ["Quad8TL", "Quad9TL", "Tri6TL"])
def test_symmetry_criterion_on_quadratic_edges_uses_the_end_nodes(name):
    # Con bordes de 3 nodos la parte antisimétrica sólo queda en los extremos
    # (inicio y fin del borde), no en el nodo medio (verificación del paso 1,
    # hallazgo 1: con Quad4TL el medio y el fin son el mismo nodo).
    n_edges = len(ElementRegistry.get(name).EDGE_NODES)
    cases = {}
    dom, el = _element(name)
    cases["lazo cerrado"] = (dom, build_follower_load(
        dom, [(el, "edge", k, P) for k in range(n_edges)]), True)
    dom, el = _element(name)
    start, mid, end = el.EDGE_NODES[0]
    el.nodes[start].fix_dof("uy", 0.0)
    el.nodes[end].fix_dof("uy", 0.0)
    cases["borde abierto con rodillos en los extremos"] = (
        dom, build_follower_load(dom, [(el, "edge", 0, P)]), True)
    dom, el = _element(name)
    el.nodes[mid].fix_dof("ux", 0.0)
    el.nodes[mid].fix_dof("uy", 0.0)
    cases["borde abierto con el nodo medio fijo"] = (
        dom, build_follower_load(dom, [(el, "edge", 0, P)]), False)
    for label, (dom, F, expected) in cases.items():
        criterion, measured = _verdicts(dom, F)
        assert criterion is expected, label
        assert bool(measured <= 1e-12) is expected, label


@pytest.mark.parametrize("name", ["Hex20TL", "Hex27TL", "Tet10TL"])
def test_symmetry_criterion_on_a_symmetry_plane_checks_the_mid_nodes(name):
    # La regla |D| = 2 mira todos los nodos de la arista, también el medio
    # (verificación del paso 1, hallazgo 1).
    n_faces = len(ElementRegistry.get(name).FACE_NODES)
    from solidum.math.follower_pressure import face_edges

    def mid_of(face):
        return face[face_edges(len(face))[0][1]]

    # El nodo medio de una arista del plano, libre en la normal.
    dom, el, plane = _solid(name, cut=True)
    face = el.FACE_NODES[plane]
    for a in face:
        if a != mid_of(face):
            el.nodes[a].fix_dof("ux", 0.0)
    F = build_follower_load(dom, [(el, "face", k, P) for k in range(n_faces) if k != plane])
    criterion, measured = _verdicts(dom, F)
    assert criterion is False and measured > 1e-3

    # Sólo el nodo medio de una arista fuera del plano.
    def push_mid(X, face):
        X[mid_of(face), 0] += 0.1

    dom, el, plane = _solid(name, cut=True, edit=push_mid)
    for a in el.FACE_NODES[plane]:
        el.nodes[a].fix_dof("ux", 0.0)
    F = build_follower_load(dom, [(el, "face", k, P) for k in range(n_faces) if k != plane])
    criterion, measured = _verdicts(dom, F)
    assert criterion is False and measured > 1e-3


@pytest.mark.parametrize("name", ["Hex8TL", "Hex20TL", "Hex27TL"])
def test_symmetry_criterion_on_two_glued_solids_with_shuffled_node_ids(name):
    # Superficie de dos elementos con aristas compartidas y ids de nodo
    # desordenados (verificación del paso 1, hallazgo 1).
    cls = ElementRegistry.get(name)
    ref = np.asarray(cls.REFERENCE_NODES, float)
    cells = [ref, ref + np.array([2.0, 0.0, 0.0])]
    keys, coords, conn = {}, [], []
    for cell in cells:
        row = []
        for x in cell:
            k = tuple(np.round(x, 12))
            if k not in keys:
                keys[k] = len(coords)
                coords.append(x)
            row.append(keys[k])
        conn.append(row)
    rng = np.random.default_rng(21)
    coords = np.array(coords) + 0.03 * rng.standard_normal((len(coords), 3))
    ids = rng.permutation(len(coords)) * 7 + 100
    dom = Domain()
    for i, x in enumerate(coords):
        dom.add_node(int(ids[i]), list(x))
    elements = []
    for e, row in enumerate(conn, start=1):
        el = cls(e, [dom.nodes[int(ids[i])] for i in row], _material(3))
        dom.add_element(el)
        elements.append(el)
    dom.generate_equation_numbers()
    faces = [(el, k, frozenset(el.nodes[a].id for a in f))
             for el in elements for k, f in enumerate(el.FACE_NODES)]
    count = {}
    for _, _, key in faces:
        count[key] = count.get(key, 0) + 1
    exterior = [(el, k) for el, k, key in faces if count[key] == 1]
    assert len(exterior) == 10
    F = build_follower_load(dom, [(el, "face", k, P) for el, k in exterior])
    criterion, measured = _verdicts(dom, F)
    assert criterion is True and measured <= 1e-12
    F = build_follower_load(dom, [(el, "face", k, P) for el, k in exterior[2:]])
    criterion, measured = _verdicts(dom, F)
    assert criterion is False and measured > 1e-3


@pytest.mark.parametrize("name", NAMES)
def test_pressure_resultant_is_minus_p_times_the_current_area_and_pushes_into_the_solid(name):
    # Signo y valor absoluto sin pasar por la carga muerta (verificación del
    # paso 1, hallazgo 6): sobre una cara plana con F homogéneo la resultante
    # es −p·(vector área actual) (Nanson; en 2D −p·t₀·Q·(x_fin − x_inicio)) y
    # apunta hacia el interior del elemento.
    cls = ElementRegistry.get(name)
    d = len(cls.DOF_NAMES)
    rng = np.random.default_rng(13)
    ref = np.asarray(cls.REFERENCE_NODES, float)
    X = ref @ (np.eye(d) * 1.7 + 0.2 * rng.standard_normal((d, d))).T + 5.0
    _, el = _element(name, X=X)
    F = rotation(60.0, d) @ (np.eye(d) + 0.05 * rng.standard_normal((d, d)))
    x = (X - X[0]) @ F.T + X[0]
    u = (x - X).reshape(-1)
    centroid = x.mean(axis=0)
    kind, n = _sides(el)
    for i in range(n):
        f, _ = _compute(el, kind)(i, P, u)
        resultant = f.reshape(-1, d).sum(axis=0)
        local = (el.EDGE_NODES if d == 2 else el.FACE_NODES)[i]
        xs = x[list(local)]
        if d == 2:
            chord = xs[-1] - xs[0]
            area = THICK * np.array([chord[1], -chord[0]])
        elif len(local) in (3, 6):
            area = 0.5 * np.cross(xs[1] - xs[0], xs[2] - xs[0])
        else:
            area = 0.5 * np.cross(xs[2] - xs[0], xs[3] - xs[1])
        np.testing.assert_allclose(resultant, -P * area, rtol=0,
                                   atol=1e-12 * P * np.linalg.norm(area))
        assert resultant @ (centroid - xs.mean(axis=0)) > 0.0


@pytest.mark.parametrize("name", ["Quad8TL", "Quad9TL", "Hex20TL", "Hex27TL"])
def test_a_pressure_field_equal_at_the_first_and_last_points_is_not_uniform(name):
    # p simétrica respecto al centro de cada borde o cara: el primer y el
    # último punto de la regla valen lo mismo y el resto no (verificación del
    # paso 1, mutación «sólo el primer y el último punto»).
    cls = ElementRegistry.get(name)
    d = len(cls.DOF_NAMES)
    ref = np.asarray(cls.REFERENCE_NODES, float)
    dom, el = _element(name, X=ref * 1.5)
    kind, n = _sides(el)
    F = build_follower_load(dom, [(el, kind, k, lambda X: P * (1.0 + 0.3 * float(X @ X)))
                                  for k in range(n)])
    # El campo da el mismo valor en los dos puntos salvo el redondeo de N·X,
    # que depende de la plataforma (el CI dio la Hex20TL distinta en el último
    # bit, 2026-12-18): se igualan a mano, sin cambiar el resto.
    values = []
    for v in F.follower.p:
        v = v.copy()
        v[:, -1] = v[:, 0]
        values.append(v)
    F = FollowerLoad(F.fixed, FollowerPressure(F.follower.layout, values))
    for p in F.follower.p:
        assert np.all(p[:, 0] == p[:, -1]) and np.ptp(p) > 0.0
    criterion, measured = _verdicts(dom, F)
    assert criterion is False and measured > 1e-3


@pytest.mark.parametrize("name", ["Quad8TL", "Quad9TL", "Tri6TL", "Hex27TL"])
def test_a_pressure_field_is_nonsymmetric_even_with_the_edge_ends_fixed(name):
    # Con p(X) la parte antisimétrica tiene un término interior que el balance
    # por nodos o por aristas no ve (spec §12; teórico, 2026-12-18: Quad9 con
    # los nodos de arista fijos, 2.0): queda libre el nodo medio del borde
    # cuadrático (2D) o el central de la cara Quad9 (3D).
    _, el = _element(name)
    d = len(el.DOF_NAMES)
    kind = "edge" if d == 2 else "face"
    local = (el.EDGE_NODES if d == 2 else el.FACE_NODES)[0]
    fixed = (local[0], local[-1]) if d == 2 else local[:8]
    for a in fixed:
        for c in el.DOF_NAMES:
            el.nodes[a].fix_dof(c, 0.0)
    dom = el.domain
    F = build_follower_load(dom, [(el, kind, 0, lambda X: P * (1.0 + 0.3 * X[0] + 0.2 * X[1]))])
    criterion, measured = _verdicts(dom, F)
    assert criterion is False
    assert measured > 1e-3


@pytest.mark.parametrize("name", NAMES_3D)
def test_symmetry_criterion_never_declares_symmetric_a_nonsymmetric_stiffness(name):
    # Mallas al azar (un elemento): caras cargadas, presiones de dos valores,
    # apoyos y valores impuestos al azar. El criterio es suficiente: puede
    # decir «no simétrica» de más, nunca «simétrica».
    rng = np.random.default_rng(11)
    n_faces = len(ElementRegistry.get(name).FACE_NODES)
    symmetric = nonsymmetric = 0
    for case in range(40):
        cut = bool(rng.integers(2))
        dom, el, plane = _solid(name, seed=case, cut=cut)
        if cut and rng.random() < 0.7:
            # El plano con su normal impuesta: el mismo valor o, a veces, otro.
            same = rng.random() < 0.7
            for j, a in enumerate(el.FACE_NODES[plane]):
                el.nodes[a].fix_dof("ux", 0.05 if same or j % 2 else 0.08)
        for node in el.nodes:
            for c in _NAMES_3:
                if c not in node.boundary_conditions and rng.random() < 0.2:
                    node.fix_dof(c, float(rng.choice([0.0, 0.05])))
        faces = [k for k in range(n_faces) if not (cut and k == plane)]
        if rng.random() < 0.5:
            faces = [k for k in faces if rng.random() < 0.7] or [faces[0]]
        uniform = rng.random() < 0.6
        F = build_follower_load(dom, [(el, "face", k, P if uniform
                                       else P * float(rng.choice([1.0, 2.0]))) for k in faces])
        criterion, measured = _verdicts(dom, F)
        if criterion:
            symmetric += 1
            assert measured <= 1e-12, (case, faces)
        else:
            nonsymmetric += 1
    assert symmetric >= 5 and nonsymmetric >= 5


# ---------------------------------------------------------------------------
# Evaluación global = suma por elemento; quién la admite
# ---------------------------------------------------------------------------

def test_global_evaluation_is_the_sum_of_the_element_evaluations():
    dom, _, loop, _ = _grid(3, 2, thickness=[[0.3, 0.4], [0.5, 0.3], [0.6, 0.2]])
    F = build_follower_load(dom, [(el, "edge", k, lambda X: P * (1.0 + 0.1 * X[1]))
                                  for el, k in loop])
    U = _state(dom, amp=0.1)
    f, K = follower_forces(F.follower, U, dom, stiffness=True)
    f_ref = np.zeros(dom.total_dofs)
    K_ref = np.zeros((dom.total_dofs, dom.total_dofs))
    for el, k in loop:
        dofs = np.array([n.dofs[c] for n in el.nodes for c in ("ux", "uy")])
        fe, Ke = el.compute_edge_follower_pressure(k, lambda X: P * (1.0 + 0.1 * X[1]), U[dofs])
        f_ref[dofs] += fe
        K_ref[np.ix_(dofs, dofs)] += Ke
    np.testing.assert_allclose(f, f_ref, rtol=0, atol=1e-12 * np.abs(f_ref).max())
    np.testing.assert_allclose(K.toarray(), K_ref, rtol=0, atol=1e-12 * np.abs(K_ref).max())
    np.testing.assert_allclose(F.evaluate(U, dom), f, rtol=0, atol=0)


def _loose_elements(names, seed=17):
    """Un elemento de cada tipo en el mismo dominio, sin nodos compartidos."""
    dom = Domain()
    rng = np.random.default_rng(seed)
    elements, first = [], 1
    for e, name in enumerate(names, start=1):
        cls = ElementRegistry.get(name)
        d = len(cls.DOF_NAMES)
        ref = np.asarray(cls.REFERENCE_NODES, float)
        X = (ref @ (np.eye(d) * 1.5 + 0.2 * rng.standard_normal((d, d))).T
             + 0.03 * rng.standard_normal(ref.shape) + 4.0 * e)
        ids = list(range(first, first + len(X)))
        for i, x in zip(ids, X):
            dom.add_node(i, list(x))
        first += len(X)
        kw = {"thickness": THICK + 0.1 * e} if d == 2 else {}
        el = cls(e, [dom.nodes[i] for i in ids], _material(d), **kw)
        dom.add_element(el)
        elements.append(el)
    dom.generate_equation_numbers()
    return dom, elements


@pytest.mark.parametrize("dim", [2, 3])
def test_global_evaluation_with_several_element_types_is_the_sum_per_element(dim):
    # Revisión del diff del paso 1, hallazgo H1: varias reglas en la misma
    # carga, cada cara con la suya.
    names = [n for n in NAMES if len(ElementRegistry.get(n).DOF_NAMES) == dim]
    dom, elements = _loose_elements(names)
    field = lambda X: P * (1.0 + 0.05 * X[0])  # noqa: E731
    kind = "edge" if dim == 2 else "face"
    entries = [(el, kind, k, field) for el in elements
               for k in range(len(el.EDGE_NODES if dim == 2 else el.FACE_NODES))]
    F = build_follower_load(dom, entries)
    assert len(F.follower.layout.groups) >= (2 if dim == 2 else 5)
    U = _state(dom, amp=0.1)
    f, K = follower_forces(F.follower, U, dom, stiffness=True)
    f_ref = np.zeros(dom.total_dofs)
    K_ref = np.zeros((dom.total_dofs, dom.total_dofs))
    names_dof = ("ux", "uy", "uz")[:dim]
    for el, _, k, p in entries:
        dofs = np.array([n.dofs[c] for n in el.nodes for c in names_dof])
        fe, Ke = _compute(el, kind)(k, p, U[dofs])
        f_ref[dofs] += fe
        K_ref[np.ix_(dofs, dofs)] += Ke
    np.testing.assert_allclose(f, f_ref, rtol=0, atol=1e-12 * np.abs(f_ref).max())
    np.testing.assert_allclose(K.toarray(), K_ref, rtol=0, atol=1e-12 * np.abs(K_ref).max())


def _face_functions(n_fn, dn_fn, perm):
    """Funciones de una cara con sus nodos permutados (fábrica: mismo nombre)."""
    perm = list(perm)

    def N(s, r):
        return np.asarray(n_fn(s, r))[perm]

    def dN(s, r):
        return np.asarray(dn_fn(s, r))[:, perm]
    return N, dN


def test_faces_with_the_same_function_name_but_another_rule_are_not_grouped():
    # Hallazgo H1: la clave de grupo es el contenido de la regla, no el nombre.
    from solidum.elements.solid_2d._shared import _dN_quad4, _shape_functions_quad4
    from solidum.math.follower_pressure import face_surface
    N1, dN1 = _face_functions(_shape_functions_quad4, _dN_quad4, (0, 1, 2, 3))
    N2, dN2 = _face_functions(_shape_functions_quad4, _dN_quad4, (1, 2, 3, 0))
    assert N1.__qualname__ == N2.__qualname__
    a = face_surface((0, 1, 2, 3), N1, dN1, "2x2")
    b = face_surface((0, 1, 2, 3), N2, dN2, "2x2")
    c = face_surface((4, 5, 6, 7), *_face_functions(_shape_functions_quad4, _dN_quad4,
                                                    (0, 1, 2, 3)), "2x2")
    assert a.rule != b.rule
    assert a.rule == c.rule


def test_a_face_with_another_node_numbering_is_rejected():
    # Hallazgo H6: las aristas del criterio salen de la numeración de Solidum;
    # una cara con los nodos medios intercalados es un error, no aristas
    # equivocadas en silencio.
    from solidum.elements.solid_2d._shared import _dN_quad8, _N_quad8
    from solidum.math.follower_pressure import face_surface
    N, dN = _face_functions(_N_quad8, _dN_quad8, (0, 4, 1, 5, 2, 6, 3, 7))
    with pytest.raises(ValueError, match="numeración"):
        face_surface(tuple(range(8)), N, dN, "3x3")


def test_follower_surface_of_the_wrong_kind_is_an_error():
    _, el2 = _element("Quad4TL")
    _, el3 = _element("Hex8TL")
    with pytest.raises(ValueError):
        el2.follower_surface_data("face", 0)
    with pytest.raises(ValueError):
        el3.follower_surface_data("edge", 0)
    with pytest.raises(ValueError):
        el2.follower_surface_data("edge", 4)
