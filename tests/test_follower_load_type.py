"""La carga con parte seguidora no es un arreglo (ADR 0047, punto 1).

Invariantes: toda operación de arreglo lanza con el texto del ADR (lo que hoy
haría ``np.asarray`` o el indexado con un vector perdería la presión o la
volvería muerta sin aviso, hallazgo G1); sólo pasa el álgebra de las cargas
(ADR 0027), que conserva las dos partes y las cargas equivalentes de la fija;
copia, ``deepcopy`` y serialización conservan las dos partes; los predicados
únicos ``is_load`` y ``has_load`` entienden el tipo nuevo.
"""
import copy
import pickle

import numpy as np
import pytest
import scipy.sparse as sp

from solidum.core.domain import Domain
from solidum.core.follower_load import (
    FOLLOWER_LOAD_MESSAGE,
    FollowerLoad,
    FollowerLoadError,
)
from solidum.core.load_vector import (
    EquivalentLoads,
    LoadVector,
    as_load_vector,
    equivalent_loads_of,
    has_load,
    is_load,
)
from solidum.elements.solid_tl import Quad4TL
from solidum.materials.elastic_2d import Elastic2D
from solidum.math.follower_pressure import build_follower_load


def _model():
    """Dos Quad4TL de espesor 0.3 (nodos 1-6) y la presión seguidora 2.5 en
    el borde inferior del primero y 4.0 en el derecho del segundo."""
    dom = Domain()
    for i, xy in enumerate([(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)], start=1):
        dom.add_node(i, [float(xy[0]), float(xy[1])])
    mat = Elastic2D(2.0e8, 0.2, hypothesis="plane_stress")
    e1 = Quad4TL(1, [dom.nodes[n] for n in (1, 2, 5, 4)], mat, thickness=0.3)
    e2 = Quad4TL(2, [dom.nodes[n] for n in (2, 3, 6, 5)], mat, thickness=0.3)
    dom.add_element(e1)
    dom.add_element(e2)
    dom.generate_equation_numbers()
    return dom, e1, e2


@pytest.fixture
def loads():
    dom, e1, e2 = _model()
    A = build_follower_load(dom, [(e1, "edge", 0, 2.5)])
    B = build_follower_load(dom, [(e2, "edge", 1, 4.0)])
    eq = EquivalentLoads.from_dict({1: np.arange(8.0)})
    lv = LoadVector(np.linspace(1.0, 2.0, dom.total_dofs), eq)
    return dom, A, B, lv


def _pressure_at(F, element_id, side):
    """Presión de la cara en la carga (un valor por punto de la regla)."""
    for g, p in zip(F.follower.layout.groups, F.follower.p):
        r = g.row(element_id, side)
        if r is not None:
            return p[r]
    return None


# ---------------------------------------------------------------------------
# Toda operación de arreglo lanza (las del guion del arquitecto, G1)
# ---------------------------------------------------------------------------

_N = 12
_T = sp.random(_N, 4, density=0.6, format="csr", random_state=1)
_K = sp.random(_N, _N, density=0.6, format="csr", random_state=2)
_IDX = np.array([0, 2, 4])

ARRAY_OPERATIONS = {
    "np.asarray": lambda F: np.asarray(F),
    "np.asarray dtype reshape": lambda F: np.asarray(F, dtype=float).reshape(_N),
    "np.array dtype": lambda F: np.array(F, dtype=float),
    "indexado": lambda F: F[_IDX],
    "asignación por índice": lambda F: F.__setitem__(_IDX, 0.0),
    "T.T @ F (scipy)": lambda F: _T.T @ F,
    "K @ F (scipy)": lambda F: _K @ F,
    "np.linalg.norm": lambda F: np.linalg.norm(F),
    "np.any": lambda F: np.any(F),
    "np.dot": lambda F: np.dot(F, F),
    "F @ x": lambda F: F @ np.ones(_N),
    "np.max(np.abs)": lambda F: np.max(np.abs(F)),
    "x[idx] += F[idx]": lambda F: np.zeros(_N).__setitem__(_IDX, F[_IDX]),
    "np.concatenate": lambda F: np.concatenate([F, F]),
    "len": lambda F: len(F),
    "iteración": lambda F: list(F),
    "valor de verdad": lambda F: bool(F),
    "float": lambda F: float(F),
    "producto elemento a elemento": lambda F: F * np.ones(_N),
    "suma de un escalar no nulo": lambda F: F + 1.0,
    "ufunc fuera del álgebra": lambda F: np.sqrt(F),
    "ufunc del álgebra con out=": lambda F: np.add(F, F, out=np.zeros(_N)),
    "np.ndim": lambda F: np.ndim(F),
    # Atributos y comparaciones de un arreglo (revisión del diff del paso 1, H3).
    "F.copy()": lambda F: F.copy(),
    "F.view(np.ndarray)": lambda F: F.view(np.ndarray),
    "F.shape": lambda F: F.shape,
    "F.size": lambda F: F.size,
    "F.astype": lambda F: F.astype(float),
    "F.reshape": lambda F: F.reshape(-1),
    "F.sum()": lambda F: F.sum(),
    "F.T": lambda F: F.T,
    "F == 0": lambda F: F == 0,
    "F != 0": lambda F: F != 0,
    "np.flatnonzero(F != 0)": lambda F: np.flatnonzero(F != 0),
}


@pytest.mark.parametrize("operation", sorted(ARRAY_OPERATIONS))
def test_every_array_operation_on_a_follower_load_raises_with_the_adr_text(loads, operation):
    _, A, _, _ = loads
    assert A.ndof == _N
    with pytest.raises(FollowerLoadError) as info:
        ARRAY_OPERATIONS[operation](A)
    assert FOLLOWER_LOAD_MESSAGE in str(info.value)


def test_a_follower_load_is_not_an_ndarray(loads):
    _, A, B, _ = loads
    assert not isinstance(A, np.ndarray)
    assert isinstance(FollowerLoadError("x"), TypeError)
    # Comparar con otra carga es identidad; con None, distinta; se puede usar
    # como clave.
    assert A == A and A != B and A != None  # noqa: E711
    assert {A: 1}[A] == 1
    assert getattr(A, "equivalent_loads", None) is None


def test_an_empty_follower_pressure_is_an_error():
    dom, _, _ = _model()
    with pytest.raises(ValueError):
        build_follower_load(dom, [])


# ---------------------------------------------------------------------------
# El álgebra conserva las dos partes y las cargas equivalentes
# ---------------------------------------------------------------------------

def test_algebra_with_load_vectors_keeps_both_parts_and_equivalent_loads(loads):
    _, A, B, lv = loads
    for F in (A + lv, lv + A, np.add(lv, A)):
        assert isinstance(F, FollowerLoad)
        np.testing.assert_array_equal(F.fixed, lv)
        np.testing.assert_array_equal(F.fixed.equivalent_loads.get(1), np.arange(8.0))
        np.testing.assert_array_equal(_pressure_at(F, 1, 0), 2.5)
    G = 2.0 * A - lv / 4.0 + 0.5 * B
    assert isinstance(G, FollowerLoad)
    np.testing.assert_allclose(G.fixed, -lv / 4.0)
    np.testing.assert_allclose(G.fixed.equivalent_loads.get(1), -np.arange(8.0) / 4.0)
    np.testing.assert_array_equal(_pressure_at(G, 1, 0), 5.0)
    np.testing.assert_array_equal(_pressure_at(G, 2, 1), 2.0)
    H = lv - A
    np.testing.assert_array_equal(H.fixed, lv)
    np.testing.assert_array_equal(_pressure_at(H, 1, 0), -2.5)


def test_algebra_with_plain_arrays_and_scalars(loads):
    _, A, _, _ = loads
    x = np.arange(float(_N))
    for F in (A + x, x + A):
        np.testing.assert_array_equal(F.fixed, x)
        assert F.fixed.equivalent_loads is None
    np.testing.assert_array_equal((x - A).fixed, x)
    np.testing.assert_array_equal(_pressure_at(x - A, 1, 0), -2.5)
    np.testing.assert_array_equal(_pressure_at(np.float64(3.0) * A, 1, 0), 7.5)
    np.testing.assert_array_equal(_pressure_at(A / 2, 1, 0), 1.25)
    np.testing.assert_array_equal(_pressure_at(-A, 1, 0), -2.5)
    assert +A is A
    assert sum([A, A]).follower.p[0][0, 0] == 5.0


def test_pressures_on_the_same_face_add_point_by_point(loads):
    dom, A, B, _ = loads
    C = build_follower_load(dom, [(dom.elements[1], "edge", 0, lambda X: 10.0 * X[0])])
    S = A + B + C
    p_C = _pressure_at(C, 1, 0)
    assert np.ptp(p_C) > 0.0          # un campo: un valor distinto por punto
    np.testing.assert_allclose(_pressure_at(S, 1, 0), 2.5 + p_C, rtol=1e-15)
    np.testing.assert_array_equal(_pressure_at(S, 2, 1), 4.0)
    faces = sum(g.n_rows for g in S.follower.layout.groups)
    assert faces == 2


def test_combined_follower_load_evaluates_to_the_sum_of_the_parts(loads):
    dom, A, B, lv = loads
    U = 1e-2 * np.random.default_rng(0).standard_normal(dom.total_dofs)
    S = 2.0 * A - B + lv
    expected = 2.0 * A.evaluate(U, dom) - B.evaluate(U, dom) + lv
    np.testing.assert_allclose(S.evaluate(U, dom), expected, rtol=0, atol=1e-14)
    assert S.evaluate(U, dom).equivalent_loads is not None


def test_mixing_loads_of_different_sizes_is_an_error(loads):
    _, A, _, _ = loads
    with pytest.raises(ValueError):
        A + np.zeros(_N + 1)


# ---------------------------------------------------------------------------
# Copia y serialización; predicados
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("clone", [copy.copy, copy.deepcopy,
                                   lambda F: pickle.loads(pickle.dumps(F))])
def test_copy_deepcopy_and_pickle_keep_both_parts(loads, clone):
    dom, A, _, lv = loads
    F = A + lv
    G = clone(F)
    assert isinstance(G, FollowerLoad) and G is not F
    np.testing.assert_array_equal(G.fixed, F.fixed)
    np.testing.assert_array_equal(G.fixed.equivalent_loads.get(1), np.arange(8.0))
    U = 1e-3 * np.ones(dom.total_dofs)
    np.testing.assert_array_equal(G.evaluate(U, dom), F.evaluate(U, dom))
    G.fixed[0] = -99.0
    assert F.fixed[0] != -99.0


def test_predicates_understand_the_follower_load(loads):
    _, A, _, lv = loads
    assert is_load(A) and is_load(lv) and not is_load(np.zeros(3))
    assert has_load(A) and has_load(lv) and not has_load(np.zeros(3)) and not has_load(None)
    assert not has_load(A - A)
    assert has_load(A - A + lv)
    assert equivalent_loads_of(A + lv).get(1) is not None
    assert equivalent_loads_of(A) is None
    assert as_load_vector(A) is A
