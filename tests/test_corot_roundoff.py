"""Redondeo de la cinemática corrotacional (ADR 0007, limitación de los
elementos geométricamente no lineales; Pendientes 10).

Los cinco elementos corrotacionales (``Truss2DCorot``, ``Truss3DCorot``,
``Cable2DCorot``, ``Cable3DCorot``, ``Frame2DEulerCorot``) forman la cuerda
con coordenadas relativas, ``d = (X₂ − X₁) + (u₂ − u₁)``, el alargamiento sin
cancelación, ``l − L = du·(2·dX + du)/(l + L)``, y el giro de la cuerda del
marco como ``atan2(dX × du, dX · d)``. Son las mismas ecuaciones; cambia sólo
el redondeo, que deja de crecer con las coordenadas ``|X|``:

- la deformación axial y el giro de la cuerda tienen un error de redondeo
  del orden de ``ε·(|ε| + |du|/L0)`` a cualquier distancia del origen (antes,
  hasta ``1e11`` veces más, y ``2e6`` veces ya en el origen con ``ε = 1e-7``);
- una armadura trasladada sin fuerzas converge sin fuerzas internas (antes
  se detenía en el primer paso);
- un marco con cargas reales da la misma respuesta a 1e6 m del origen
  (coordenadas UTM) que en el origen (antes se detenía).

Las referencias exactas se calculan con 50 cifras (mpmath) a partir de la
entrada tal como la ve el elemento.
"""
import logging
import math
import unittest

import mpmath as mp
import numpy as np

import solidum  # noqa: F401 - dispara autodiscover
from solidum.core.domain import Domain
from solidum.core.node import Node
from solidum.elements.cable import Cable2DCorot, Cable3DCorot
from solidum.elements.frame import Frame2DEulerCorot
from solidum.elements.truss import Truss2DCorot, Truss3DCorot
from solidum.materials.elastic import Elastic1D
from solidum.math.assembly import Assembler
from solidum.math.geometry import chord_stretch
from solidum.math.solvers import NonlinearSolver

EPS = float(np.finfo(float).eps)
E, A, I = 2.0e11, 3.0e-3, 2.3e-5
AXIAL = (Truss2DCorot, Truss3DCorot, Cable2DCorot, Cable3DCorot)
ALL = AXIAL + (Frame2DEulerCorot,)
# Distancias al origen: el origen, 1e5 m y el orden de las coordenadas UTM.
OFFSETS = (0.0, 1.0e5, 2.2e6)


def _exact_strain_and_angle(dX, du, L0):
    """``ε`` exacta (50 cifras) de la entrada en coma flotante y, en 2D, el
    giro exacto de la cuerda."""
    with mp.workdps(50):
        dXm = [mp.mpf(float(a)) for a in dX]
        dm = [a + mp.mpf(float(b)) for a, b in zip(dXm, du)]
        Lm = mp.sqrt(sum(a * a for a in dXm))
        lm = mp.sqrt(sum(c * c for c in dm))
        eps = (lm - Lm) / mp.mpf(L0)
        alpha = None
        if len(dX) == 2:
            alpha = mp.atan2(dXm[0] * dm[1] - dXm[1] * dm[0],
                             dXm[0] * dm[0] + dXm[1] * dm[1])
        return eps, alpha


def _rotation(dim, theta):
    if dim == 2:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, -s], [s, c]])
    ax = np.array([0.3, -0.5, 0.8]) / math.sqrt(0.98)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * K @ K


def _element(cls, offset):
    """Elemento con el nodo i a ``offset·(1, 2[, 0.5])`` y una cuerda no
    alineada con los ejes; devuelve también la cuerda que ve en coma flotante."""
    dim = 3 if cls in (Truss3DCorot, Cable3DCorot) else 2
    D = np.array([1.7, 1.3, -0.9][:dim])
    base = np.array([1.0, 2.0, 0.5][:dim]) * offset
    n1, n2 = Node(1, list(base)), Node(2, list(base + D))
    mat = Elastic1D(E=E)
    el = cls(1, [n1, n2], mat, A=A, I=I) if cls is Frame2DEulerCorot else cls(1, [n1, n2], mat, A=A)
    dX = np.array(n2.coordinates[:dim], float) - np.array(n1.coordinates[:dim], float)
    return el, dim, dX


# (nombre, giro θ, deformación axial impuesta); traslación previa común u1.
CASES = (
    ("traslación de 100 m", 0.0, 0.0),
    ("giro de 1e-3 rad", 1.0e-3, 0.0),
    ("giro de 0.5 rad", 0.5, 0.0),
    ("estirada 1e-7", 0.0, 1.0e-7),
    ("estirada 1e-3 con giro de 0.2 rad", 0.2, 1.0e-3),
)


def _states(cls):
    """Para cada distancia y caso: el elemento, ``u_e``, ``du``, la cuerda y
    el giro nodal ``θ`` (marco: igual al giro exacto de la cuerda)."""
    for offset in OFFSETS:
        for name, theta, strain in CASES:
            el, dim, dX = _element(cls, offset)
            u1 = np.array([100.0, 50.0, -30.0][:dim]) if theta == 0.0 and strain == 0.0 \
                else np.array([0.013, -0.007, 0.004][:dim])
            R = _rotation(dim, theta)
            u2 = u1 + (R @ dX - dX) + strain * (R @ dX)
            du = u2 - u1
            if cls is Frame2DEulerCorot:
                rz = float(_exact_strain_and_angle(dX, du, el.L0)[1])
                u_e = np.array([u1[0], u1[1], rz, u2[0], u2[1], rz])
            else:
                rz = None
                u_e = np.concatenate([u1, u2])
            yield offset, name, el, u_e, du, dX, rz


class TestChordStretch(unittest.TestCase):

    def test_sin_desplazamiento_relativo_el_alargamiento_es_cero_exacto(self):
        for dX in ((1.7, 1.3), (1.7, 1.3, -0.9), (3.0e5, -2.0e-3)):
            L = math.sqrt(sum(a * a for a in dX))
            d, l, elong = chord_stretch(dX, L, (0.0,) * len(dX))
            self.assertEqual(elong, 0.0)
            self.assertEqual(d, tuple(dX))
            self.assertEqual(l, L)

    def test_alargamiento_sin_cancelacion_frente_a_50_cifras(self):
        """``|Δl − Δl_exacto| ≤ 2·ε·(|Δl| + |du|)`` para desplazamientos
        relativos de 1e-12 a 1 veces la longitud, en cualquier dirección."""
        rng = np.random.default_rng(20261128)
        for _ in range(400):
            dim = int(rng.integers(2, 4))
            dX = rng.normal(size=dim) * 10.0 ** rng.uniform(-2, 3)
            du = rng.normal(size=dim) * np.linalg.norm(dX) * 10.0 ** rng.uniform(-12, 0)
            L = float(np.linalg.norm(dX))
            _, _, elong = chord_stretch(tuple(dX), L, tuple(du))
            with mp.workdps(50):
                Lm = mp.sqrt(sum(mp.mpf(float(a)) ** 2 for a in dX))
                lm = mp.sqrt(sum((mp.mpf(float(a)) + mp.mpf(float(b))) ** 2 for a, b in zip(dX, du)))
                exact = lm - Lm
                # ``L`` es |dX| redondeado: su error relativo entra en l + L.
                err = abs(mp.mpf(elong) - exact)
            bound = 2.0 * EPS * (abs(float(exact)) + float(np.linalg.norm(du)))
            self.assertLessEqual(float(err), bound, f"dX={dX}, du={du}")


class TestCorotKinematicsRoundoff(unittest.TestCase):

    def test_deformacion_axial_no_depende_de_la_distancia_al_origen(self):
        """``|ε − ε_exacta| ≤ 2·ε_m·(|ε| + |du|/L0)`` hasta 2.2e6 m del
        origen (antes: hasta 8e11 veces la cota; 2e6 veces en el origen con
        ε = 1e-7)."""
        for cls in ALL:
            for offset, name, el, u_e, du, dX, _ in _states(cls):
                with self.subTest(elemento=cls.__name__, caso=name, origen=offset):
                    el.compute_element_state(u_e)
                    eps = float(el.state.stresses_trial[0]) / E
                    eps_ref, _ = _exact_strain_and_angle(dX, du, el.L0)
                    bound = 2.0 * EPS * (abs(float(eps_ref)) + float(np.linalg.norm(du)) / el.L0)
                    # σ = E·ε añade un redondeo relativo: ε_m·|ε|.
                    bound += EPS * abs(float(eps_ref))
                    self.assertLessEqual(abs(eps - float(eps_ref)), bound)

    def test_giro_de_la_cuerda_del_marco_no_depende_de_la_distancia_al_origen(self):
        """Con el giro nodal igual al giro exacto de la cuerda, los momentos
        nodales son ``6·EI/L0·(θ − α_e)``: su error de redondeo es del orden
        de ``6·EI/L0·ε_m·(|α| + |du|/L0)`` a cualquier distancia (antes, hasta
        9e11 veces)."""
        k = 6.0 * E * I
        for offset, name, el, u_e, du, dX, rz in _states(Frame2DEulerCorot):
            with self.subTest(caso=name, origen=offset):
                _, F = el.compute_element_state(u_e)
                _, alpha_ref = _exact_strain_and_angle(dX, du, el.L0)
                M_ref = k / el.L0 * float(mp.mpf(rz) - alpha_ref)
                bound = k / el.L0 * 2.0 * EPS * (abs(float(alpha_ref)) + float(np.linalg.norm(du)) / el.L0)
                self.assertLessEqual(abs(F[2] - M_ref), bound)
                self.assertLessEqual(abs(F[5] - M_ref), bound)


def _armadura(cls, dim, t):
    """Armadura de 6 paneles en el origen con los dos apoyos trasladados
    ``t``, sin fuerzas: toda la armadura se traslada rígida."""
    d = Domain()
    mat = Elastic1D(E=E)
    z = [0.0] if dim == 3 else []
    bot = [d.add_node(i + 1, [1.7 * i, 0.0] + z) for i in range(7)]
    top = [d.add_node(i + 8, [1.7 * i + 0.85, 1.3] + z) for i in range(6)]
    e = 0
    for i in range(6):
        pares = [(bot[i], bot[i + 1]), (bot[i], top[i]), (top[i], bot[i + 1])]
        if i:
            pares.append((top[i - 1], top[i]))
        for a, b in pares:
            e += 1
            d.add_element(cls(e, [a, b], mat, A=A))
    for n in (bot[0], bot[-1]):
        n.fix_dof("ux", t[0])
        n.fix_dof("uy", t[1])
    if dim == 3:
        for n in bot + top:
            n.fix_dof("uz", 0.0)
    d.generate_equation_numbers(verbose=False)
    return d


def _marco(offset, nseg=4):
    """Marco de 2 niveles y 1 crujía (``Frame2DEulerCorot``), 300 kN de carga
    vertical y 60 kN laterales, con el origen de coordenadas en ``-offset``."""
    d = Domain()
    mat = Elastic1D(E=E)
    nid = [0]
    local = {}  # id → posición local (sin el desplazamiento del origen)

    def nodo(p):
        nid[0] += 1
        local[nid[0]] = np.asarray(p, dtype=float)
        return d.add_node(nid[0], [p[0] + offset[0], p[1] + offset[1]])

    esquinas = {(lev, col): nodo((6.5 * col, 3.2 * lev)) for lev in range(3) for col in range(2)}
    eid = [0]

    def miembro(a, b):
        prev = a
        pa, pb = local[a.id], local[b.id]
        for q in range(1, nseg + 1):
            cur = b if q == nseg else nodo(pa + (pb - pa) * q / nseg)
            eid[0] += 1
            d.add_element(Frame2DEulerCorot(eid[0], [prev, cur], mat, A=0.012, I=2.3e-4))
            prev = cur

    for lev in range(2):
        miembro(esquinas[lev, 0], esquinas[lev + 1, 0])
        miembro(esquinas[lev, 1], esquinas[lev + 1, 1])
        miembro(esquinas[lev + 1, 0], esquinas[lev + 1, 1])
    for col in range(2):
        for q in ("ux", "uy", "rz"):
            esquinas[0, col].fix_dof(q)
    d.generate_equation_numbers(verbose=False)
    F = np.zeros(d.total_dofs)
    F[esquinas[2, 0].dofs["ux"]] = 4.0e4
    F[esquinas[1, 0].dofs["ux"]] = 2.0e4
    F[esquinas[2, 1].dofs["uy"]] = -3.0e5
    return d, F, esquinas


class TestCorotModelsRoundoff(unittest.TestCase):

    def setUp(self):
        logging.disable(logging.WARNING)

    def tearDown(self):
        logging.disable(logging.NOTSET)

    def test_armadura_trasladada_sin_fuerzas_converge_sin_fuerzas_internas(self):
        """Antes se detenía en λ = 0: el redondeo de ``X + u`` daba un
        residuo de 1e-6 N frente a una tolerancia de 1e-11 N."""
        t = (0.013, -0.007)
        for cls, dim in ((Truss2DCorot, 2), (Truss3DCorot, 3), (Cable2DCorot, 2), (Cable3DCorot, 3)):
            with self.subTest(elemento=cls.__name__):
                d = _armadura(cls, dim, t)
                U = NonlinearSolver(Assembler(d), num_steps=4).solve(np.zeros(d.total_dofs))
                for n in d.nodes.values():
                    self.assertAlmostEqual(U[n.dofs["ux"]], t[0], delta=1e-12)
                    self.assertAlmostEqual(U[n.dofs["uy"]], t[1], delta=1e-12)
                N = max(abs(float(el.state.stresses[0])) * el.A for el in d.elements.values())
                self.assertLessEqual(N, 10.0 * EPS * E * A * math.hypot(*t) / 1.3)

    def test_marco_lejos_del_origen_da_la_misma_respuesta_que_en_el_origen(self):
        """La respuesta no depende de dónde está el origen de coordenadas: a
        (5e5, 1e6) m antes se detenía en el primer paso."""
        d0, F0, e0 = _marco((0.0, 0.0))
        U0 = NonlinearSolver(Assembler(d0), num_steps=4).solve(F0)
        top0 = e0[2, 0].dofs["ux"]
        for offset in ((1.0e5, 2.0e5), (5.0e5, 1.0e6), (2.2e6, 4.4e6)):
            with self.subTest(origen=offset):
                d, F, e = _marco(offset)
                U = NonlinearSolver(Assembler(d), num_steps=4).solve(F)
                # Mismo problema (misma numeración): mismos desplazamientos a
                # la tolerancia del criterio de convergencia.
                np.testing.assert_allclose(U, U0, rtol=0.0, atol=1e-5 * np.max(np.abs(U0)))
                self.assertAlmostEqual(U[e[2, 0].dofs["ux"]], U0[top0], delta=1e-5 * abs(U0[top0]))


if __name__ == "__main__":
    unittest.main()
