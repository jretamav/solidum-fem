"""Inercia de la tangente aceptada y aviso de equilibrio inestable o fuera de
rango (ADR 0045; decisiones del usuario del 2026-11-29 en los Diálogos de las
specs NonlinearSolver, ArcLengthSolver, Truss2DCorot y Frame2DEulerCorot).

Valores analíticos de la revisión del teórico
(``informes/teorico/revision_plan_aviso_estabilidad_2026-11-29.md`` §5):

- arco de von Mises: con carga muerta, 1 autovalor negativo entre
  ``v* = y* − h`` y ``−y* − h``, con ``l* = (L₀b²)^{1/3}``, ``y* = √(l*² − b²)``;
  ``P_lím = 2EA(1 − cos^{2/3}β)^{3/2}``;
- columna articulada de n elementos iguales: cargas críticas discretas
  ``P_cr,k = (6EI/h²)(1 − cos θ)/(2 + cos θ)``, ``θ = kπ/n``;
- cadena en serie con ablandamiento y desplazamiento impuesto:
  ``n_neg = (elementos en ablandamiento) − [Σ1/kᵢ < 0]``.
"""
import logging
import math
import os
import sys
import unittest
from contextlib import contextmanager
from unittest import mock

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(__file__))

import solidum  # noqa: E402  (registro)
from solidum import Assembler, NonlinearSolver, Truss2DCorot  # noqa: E402
from solidum.constants import SMALL_STRAIN_LIMIT_DEFAULT  # noqa: E402
from solidum.core.domain import Domain  # noqa: E402
from solidum.elements.cable import Cable2DCorot  # noqa: E402
from solidum.elements.frame.euler_corot import Frame2DEulerCorot  # noqa: E402
from solidum.elements.solid_2d.quad4 import Quad4  # noqa: E402
from solidum.elements.truss import Truss2D  # noqa: E402
from solidum.materials.cable_1d import CableMaterial1D  # noqa: E402
from solidum.materials.damage_1d import IsotropicDamage1D  # noqa: E402
from solidum.materials.damage_crack_band_2d import IsotropicDamageCrackBand2D  # noqa: E402
from solidum.materials.elastic import Elastic1D  # noqa: E402
from solidum.math.linalg import _HAS_PARDISO  # noqa: E402
from solidum.math.linalg.ldlt import LDLTSolver  # noqa: E402
from solidum.math.solvers import ArcLengthSolver, IndirectDisplacementSolver  # noqa: E402
from solidum.math.solvers import stability as stab  # noqa: E402
from solidum.registry import ElementRegistry, SolverRegistry  # noqa: E402
from solidum.sections import FiberSection, RectangularPatch  # noqa: E402

from _armadura_pratt import armadura  # noqa: E402

ENGINES = ("superlu", "pardiso") if _HAS_PARDISO else ("superlu",)
BACKENDS = ("lu", "pardiso") if _HAS_PARDISO else ("lu",)


@contextmanager
def captured(level=logging.INFO):
    """Registros de ``solidum`` desde ``level``, sin escribirlos en pantalla."""
    root = logging.getLogger("solidum")
    records = []

    class Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    saved_handlers, saved_level = list(root.handlers), root.level
    root.handlers = [Collect(level=logging.DEBUG)]
    root.setLevel(level)
    logging.disable(logging.NOTSET)
    try:
        yield records
    finally:
        root.handlers = saved_handlers
        root.setLevel(saved_level)


def warnings_of(records):
    return [r.getMessage() for r in records if r.levelno == logging.WARNING]


def infos_of(records):
    return [r.getMessage() for r in records if r.levelno == logging.INFO]


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------

VM_B, VM_H, VM_E, VM_A = 2.5, 0.35, 2.0e11, 1.85e-5


def von_mises():
    """Arco de von Mises de dos barras (``h/b = 0.14``: |ε| máx < 1 %)."""
    EA = VM_E * VM_A
    L0 = math.hypot(VM_B, VM_H)
    l_star = (L0 * VM_B ** 2) ** (1.0 / 3.0)
    y_star = math.sqrt(l_star ** 2 - VM_B ** 2)
    P_lim = 2.0 * EA * (1.0 - (VM_B / L0) ** (2.0 / 3.0)) ** 1.5
    dom = Domain()
    mat = Elastic1D(E=VM_E)
    n1 = dom.add_node(1, [-VM_B, 0.0]); n2 = dom.add_node(2, [0.0, VM_H]); n3 = dom.add_node(3, [VM_B, 0.0])
    dom.add_element(Truss2DCorot(1, [n1, n2], mat, A=VM_A))
    dom.add_element(Truss2DCorot(2, [n2, n3], mat, A=VM_A))
    for n in (n1, n3):
        n.fix_dof("ux", 0.0); n.fix_dof("uy", 0.0)
    dom.generate_equation_numbers(verbose=False)
    F = np.zeros(dom.total_dofs)
    F[n2.dofs["uy"]] = -P_lim
    return dom, F, n2, (y_star - VM_H, -y_star - VM_H)


COL_L, COL_EA, COL_EI, COL_E = 3.2, 8.4e8, 2.6e5, 2.1e11


def columna(nel, imperfeccion=0.0, section=None):
    """Columna articulada de ``nel`` marcos corrotacionales con carga axial
    unitaria de compresión en el extremo (rodillo), imperfección senoidal."""
    dom = Domain()
    xs = np.linspace(0.0, COL_L, nel + 1)
    nodes = [dom.add_node(i + 1, [x, imperfeccion * COL_L * math.sin(math.pi * x / COL_L)])
             for i, x in enumerate(xs)]
    for i in range(nel):
        if section is None:
            el = Frame2DEulerCorot(i + 1, [nodes[i], nodes[i + 1]], Elastic1D(E=COL_E),
                                   A=COL_EA / COL_E, I=COL_EI / COL_E)
        else:
            el = Frame2DEulerCorot(i + 1, [nodes[i], nodes[i + 1]], section=section)
        dom.add_element(el)
    nodes[0].fix_dof("ux", 0.0); nodes[0].fix_dof("uy", 0.0); nodes[-1].fix_dof("uy", 0.0)
    dom.generate_equation_numbers(verbose=False)
    F = np.zeros(dom.total_dofs)
    F[nodes[-1].dofs["ux"]] = -1.0
    return dom, F, nodes


def columna_mm(nel):
    """La columna de :func:`columna` en N y mm: ``(dominio, carga unitaria,
    P_cr discreta en N)``."""
    E = COL_E * 1e-6                        # N/mm²
    L, A, I = COL_L * 1e3, COL_EA / COL_E * 1e6, COL_EI / COL_E * 1e12
    dom = Domain()
    xs = np.linspace(0.0, L, nel + 1)
    nodes = [dom.add_node(i + 1, [x, 0.0]) for i, x in enumerate(xs)]
    for i in range(nel):
        dom.add_element(Frame2DEulerCorot(i + 1, [nodes[i], nodes[i + 1]], Elastic1D(E=E),
                                          A=A, I=I))
    nodes[0].fix_dof("ux", 0.0); nodes[0].fix_dof("uy", 0.0); nodes[-1].fix_dof("uy", 0.0)
    dom.generate_equation_numbers(verbose=False)
    F = np.zeros(dom.total_dofs)
    F[nodes[-1].dofs["ux"]] = -1.0
    th, h = math.pi / nel, L / nel
    return dom, F, 6.0 * E * I / h ** 2 * (1.0 - math.cos(th)) / (2.0 + math.cos(th))


def p_cr(nel, k=1):
    """Carga crítica discreta ``k`` de la columna de ``nel`` elementos."""
    th = k * math.pi / nel
    h = COL_L / nel
    return 6.0 * COL_EI / h ** 2 * (1.0 - math.cos(th)) / (2.0 + math.cos(th))


def cadena_con_dano(alpha, kappa_b=1.05e-4):
    """Dos barras con ``IsotropicDamage1D`` en serie, extremo con
    desplazamiento impuesto; la segunda con umbral ``kappa_b``."""
    dom = Domain()
    n1 = dom.add_node(1, [0.0, 0.0]); n2 = dom.add_node(2, [1.0, 0.0]); n3 = dom.add_node(3, [2.0, 0.0])
    dom.add_element(Truss2D(1, [n1, n2], IsotropicDamage1D(E=30e9, kappa_0=1e-4, alpha=alpha), A=0.01))
    dom.add_element(Truss2D(2, [n2, n3], IsotropicDamage1D(E=30e9, kappa_0=kappa_b, alpha=alpha), A=0.01))
    for n in (n1, n2, n3):
        n.fix_dof("uy", 0.0)
    n1.fix_dof("ux", 0.0); n3.fix_dof("ux", 4e-4)
    dom.generate_equation_numbers(verbose=False)
    return dom


def placa_con_dano(**material):
    """Un Quad4 con banda de grieta, tracción impuesta en un borde."""
    dom = Domain()
    xy = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    nodes = [dom.add_node(i + 1, list(p)) for i, p in enumerate(xy)]
    mat = IsotropicDamageCrackBand2D(E=30000.0, nu=0.2, f_t=3.0, G_f=0.1, **material)
    dom.add_element(Quad4(1, nodes, mat, thickness=1.0))
    nodes[0].fix_dof("ux", 0.0); nodes[0].fix_dof("uy", 0.0); nodes[3].fix_dof("ux", 0.0)
    nodes[1].fix_dof("ux", 2e-3); nodes[2].fix_dof("ux", 2e-3)
    dom.generate_equation_numbers(verbose=False)
    return dom


def dense_negatives(K):
    return int(np.sum(np.linalg.eigvalsh(sp.csr_matrix(K).toarray()) < 0.0))


# ---------------------------------------------------------------------------
# Capa algebraica
# ---------------------------------------------------------------------------

class TestLDLTMotores(unittest.TestCase):
    """``LDLTSolver``: conteo comprobado igual al de ``eigvalsh``, o nada."""

    def setUp(self):
        n = 300
        self.L = (sp.diags([2.0] * n) + sp.diags([-1.0] * (n - 1), 1)
                  + sp.diags([-1.0] * (n - 1), -1)).tocsr()
        self.ev = np.linalg.eigvalsh(self.L.toarray())

    def test_conteo_igual_a_eigvalsh_con_desplazamientos_del_espectro(self):
        for engine in ENGINES:
            for k in (0, 1, 5, 20, 60, 120):
                with self.subTest(engine=engine, k=k):
                    sigma = 0.5 * (self.ev[k - 1] + self.ev[k]) if k else 0.5 * self.ev[0]
                    B = (self.L - sigma * sp.identity(self.L.shape[0])).tocsr()
                    f = LDLTSolver(engine).factorize(B)
                    self.assertEqual(f.n_negative_eigenvalues, k)
                    self.assertEqual(f.n_small_pivots, 0)
                    f.release()

    def test_superlu_sin_pivoteo_nunca_da_un_conteo_falso(self):
        # Bloques [[δ, 1], [1, δ]] bien condicionados: SuperLU sin pivoteo
        # pierde precisión con δ pequeño (contaba 29 de 50 con δ = 1e-14).
        for delta in (1e-2, 1e-6, 1e-10, 1e-14):
            m = 100
            A = np.zeros((m, m))
            for i in range(0, m, 2):
                A[i, i] = A[i + 1, i + 1] = delta
                A[i, i + 1] = A[i + 1, i] = 1.0
            for engine in ENGINES:
                with self.subTest(engine=engine, delta=delta):
                    f = LDLTSolver(engine).factorize(sp.csr_matrix(A))
                    self.assertIn(f.n_negative_eigenvalues, (50, None))
                    if f.n_negative_eigenvalues is None:
                        self.assertIsNotNone(f.uncertified_reason)
                    f.release()
        f = LDLTSolver("superlu").factorize(sp.csr_matrix(A))
        self.assertIsNone(f.n_negative_eigenvalues, "δ = 1e-14: SuperLU debe negarse")

    @staticmethod
    def _adversarias():
        """Matrices banda indefinidas con 5 diagonales diminutas (generador
        del teórico, ``s5_guardia.py``) y su número de autovalores negativos."""
        rng = np.random.default_rng(7)
        out = []
        for small in (1e-300, 1e-16):
            for _ in range(300):
                T = rng.standard_normal((60, 60))
                A = np.triu(np.tril(T, 3), -3)
                A = A + A.T
                A[np.diag_indices(60)] = rng.standard_normal(60) * 4
                idx = rng.choice(60, 5, replace=False)
                A[idx, idx] = small * rng.standard_normal(5)
                out.append((sp.csr_matrix(A), int(np.sum(np.linalg.eigvalsh(A) < 0))))
        return out

    @staticmethod
    def _falsos(engine, mats):
        """``(comprobados, falsos)``: conteos determinados (comprobados y sin
        pivotes pequeños) y cuántos difieren de ``eigvalsh``."""
        cert = falsos = 0
        with np.errstate(all="ignore"):
            for K, ref in mats:
                f = LDLTSolver(engine).factorize(K)
                if f.n_negative_eigenvalues is not None and f.n_small_pivots == 0:
                    cert += 1
                    falsos += f.n_negative_eigenvalues != ref
                f.release()
        return cert, falsos

    def test_ningun_conteo_comprobado_es_falso(self):
        mats = self._adversarias()
        for engine in ENGINES:
            with self.subTest(engine=engine):
                cert, falsos = self._falsos(engine, mats)
                self.assertGreater(cert, len(mats) // 3)
                self.assertEqual(falsos, 0)

    def test_sin_el_control_de_precision_habria_conteos_falsos(self):
        # Rompe a propósito el control (error hacia atrás sin escalar): con
        # él desactivado aparecen conteos falsos, así que la prueba anterior
        # vigila algo.
        mats = self._adversarias()
        for engine in ENGINES:
            with self.subTest(engine=engine), \
                    mock.patch("solidum.math.linalg.ldlt.BACKWARD_ERROR_RTOL", np.inf):
                self.assertGreater(self._falsos(engine, mats)[1], 0)

    def test_matriz_singular_nunca_da_un_conteo(self):
        # Un autovalor nulo: o pivote casi nulo («indeterminado») o la
        # factorización no se comprueba; nunca un conteo determinado.
        Lf = self.L.tolil()
        Lf[0, 0] = 1.0
        Lf[-1, -1] = 1.0          # laplaciano libre: modo constante nulo
        for engine in ENGINES:
            with self.subTest(engine=engine):
                f = LDLTSolver(engine).factorize(Lf.tocsr())
                self.assertTrue(f.n_small_pivots >= 1 or f.n_negative_eigenvalues is None)
                f.release()

    def test_diagonales_nulas_bien_condicionadas(self):
        # Matrices simétricas bien condicionadas con 4 diagonales nulas: un
        # conteo determinado (comprobado y sin pivote pequeño) es el de
        # eigvalsh, y el filtro de pivote no se dispara por las diagonales
        # nulas (antes SuperLU les daba cociente 0: «indeterminado» en falso).
        rng = np.random.default_rng(3)
        for engine in ENGINES:
            det = indet = 0
            for _ in range(150):
                T_ = rng.standard_normal((40, 40))
                A = np.triu(np.tril(T_, 3), -3)
                A = A + A.T
                A[np.diag_indices(40)] = rng.standard_normal(40) * 4
                idx = rng.choice(40, 4, replace=False)
                A[idx, idx] = 0.0
                ev = np.linalg.eigvalsh(A)
                if np.abs(ev).min() < 1e-4 * np.abs(ev).max():
                    continue
                f = LDLTSolver(engine).factorize(sp.csr_matrix(A))
                if f.n_negative_eigenvalues is not None:
                    det += 1
                    indet += f.n_small_pivots > 0
                    self.assertEqual(f.n_negative_eigenvalues, int(np.sum(ev < 0)))
                f.release()
            with self.subTest(engine=engine):
                self.assertGreater(det, 0)
                self.assertEqual(indet, 0)

    def test_sistema_vacio(self):
        for engine in ENGINES:
            f = LDLTSolver(engine).factorize(sp.csr_matrix((0, 0)))
            self.assertEqual((f.n_negative_eigenvalues, f.n_small_pivots), (0, 0))

    def test_matriz_no_simetrica_no_se_comprueba(self):
        A = self.L.tolil()
        A[0, 1] = -3.0
        f = LDLTSolver("superlu").factorize(A.tocsr())
        self.assertIsNone(f.n_negative_eigenvalues)
        self.assertIn("no es simétrica", f.uncertified_reason)

    @unittest.skipUnless(_HAS_PARDISO, "pypardiso no instalado")
    def test_pardiso_con_diagonal_ausente(self):
        # La MKL con mtype = -2 exige la diagonal completa (error -2 sin ella).
        m = 20
        A = np.zeros((m, m))
        for i in range(0, m, 2):
            A[i, i + 1] = A[i + 1, i] = 1.0
        f = LDLTSolver("pardiso").factorize(sp.csr_matrix(A))
        self.assertEqual(f.n_negative_eigenvalues, 10)
        self.assertEqual(f.n_small_pivots, 0)
        f.release()

    def test_pratt_mecanismo_y_silla(self):
        # Mecanismo en U = 0: 0 negativos y al menos 1 pivote pequeño. En el
        # equilibrio que halle el Newton (sea cual sea), el conteo es el de
        # eigvalsh de esa misma tangente.
        d, F = armadura(sin_diagonal=True, carga="vertical", elemento=Truss2DCorot)
        asm = Assembler(d)
        K, R = asm.assemble_non_linear_system(np.zeros(d.total_dofs))
        K0 = asm.reduce(K, np.zeros_like(R), U_current=np.zeros(d.total_dofs), load_factor=1.0)[0]
        for engine in ENGINES:
            with self.subTest(engine=engine, estado="U = 0"):
                f = LDLTSolver(engine).factorize(K0)
                self.assertGreaterEqual(f.n_small_pivots, 1)
                f.release()
        with captured(logging.CRITICAL):
            try:
                U = NonlinearSolver(asm, num_steps=1, linear_algebra="lu").solve(F)
            except Exception:
                self.skipTest("el Newton no convergió desde el mecanismo")
        K, R = asm.assemble_non_linear_system(U)
        Ks = asm.reduce(K, np.zeros_like(R), U_current=U, load_factor=1.0)[0]
        ref = dense_negatives(Ks)
        for engine in ENGINES:
            with self.subTest(engine=engine, estado="equilibrio"):
                f = LDLTSolver(engine).factorize(Ks)
                self.assertIn(f.n_negative_eigenvalues, (ref, None))
                f.release()


# ---------------------------------------------------------------------------
# Física: conteos frente a los valores analíticos
# ---------------------------------------------------------------------------

class TestConteoFisico(unittest.TestCase):

    def test_arco_de_von_mises_con_longitud_de_arco(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                dom, F, apex, (v_up, v_down) = von_mises()
                vs = []
                s = ArcLengthSolver(Assembler(dom), max_lambda=1.5, max_steps=80,
                                    initial_dlambda=0.2, linear_algebra=backend)
                with captured() as rec:
                    s.solve(F, step_callback=lambda st, U, lam: vs.append(U[apex.dofs["uy"]]))
                esperado = tuple(1 if v_down < v < v_up else 0 for v in vs)
                self.assertEqual(s.stability.negative_eigenvalues, esperado)
                self.assertIn(1, esperado)
                self.assertEqual(len(s.stability.load_factors), s.steps_done)
                # Dos puntos límite, ninguna bifurcación: ningún aviso.
                self.assertEqual(warnings_of(rec), [])
                pasos = [m for m in infos_of(rec) if m.startswith("[PASO")]
                self.assertTrue(all("autovalores negativos de K_T: " in m for m in pasos))

    def test_arco_con_desplazamiento_impuesto_es_estable(self):
        # Con v impuesto, la reducida fija ese grado de libertad: 0 en todo
        # el camino (entrelazamiento de Cauchy).
        dom, F, apex, _ = von_mises()
        apex.fix_dof("uy", -1.5 * VM_H)
        dom.generate_equation_numbers(verbose=False)
        s = NonlinearSolver(Assembler(dom), num_steps=20, linear_algebra="lu")
        with captured():
            s.solve(np.zeros(dom.total_dofs))
        self.assertEqual(set(s.stability.negative_eigenvalues), {0})

    def test_columna_perfecta_antes_y_despues_de_la_carga_critica(self):
        for backend in BACKENDS:
            for nel in (2, 4, 8):
                for factor, n_esp in ((0.98, 0), (1.02, 1)):
                    with self.subTest(backend=backend, nel=nel, factor=factor):
                        dom, F, _ = columna(nel)
                        s = NonlinearSolver(Assembler(dom), num_steps=4, linear_algebra=backend)
                        with captured() as rec:
                            s.solve(F * factor * p_cr(nel))
                        self.assertEqual(s.stability.negative_eigenvalues[-1], n_esp)
                        avisos = [m for m in warnings_of(rec) if "es inestable" in m]
                        self.assertEqual(len(avisos), n_esp)

    def test_segunda_carga_critica_da_dos_negativos(self):
        nel = 4
        for factor, n_esp in ((0.98, 1), (1.03, 2)):
            with self.subTest(factor=factor):
                dom, F, _ = columna(nel)
                s = NonlinearSolver(Assembler(dom), num_steps=1, linear_algebra="lu")
                with captured():
                    s.solve(F * factor * p_cr(nel, 2))
                self.assertEqual(s.stability.negative_eigenvalues[-1], n_esp)

    def test_bifurcacion_con_longitud_de_arco(self):
        dom, F, _ = columna(4)
        s = ArcLengthSolver(Assembler(dom), max_lambda=1.3, max_steps=40, initial_dlambda=0.3,
                            linear_algebra="lu")
        with captured() as rec:
            s.solve(F * p_cr(4))
        self.assertEqual(s.stability.negative_eigenvalues[-1], 1)
        bif = [m for m in warnings_of(rec) if "punto de bifurcación" in m]
        self.assertEqual(len(bif), 1)
        self.assertIn("pasó de 0 a 1", bif[0])

    def test_dos_o_mas_negativos_en_el_arco(self):
        # Columna perfecta con longitud de arco más allá de la segunda carga
        # crítica discreta: 0 → 1 (bifurcación) → 2 (aviso «≥ 2»).
        nel = 4
        dom, F, _ = columna(nel)
        s = ArcLengthSolver(Assembler(dom), max_lambda=1.05 * p_cr(nel, 2) / p_cr(nel),
                            max_steps=80, initial_dlambda=0.3, linear_algebra="lu")
        with captured() as rec:
            s.solve(F * p_cr(nel))
        self.assertEqual(s.stability.negative_eigenvalues[-1], 2)
        dos = [m for m in warnings_of(rec) if "K_T tiene 2 autovalores negativos" in m]
        self.assertEqual(len(dos), 1)
        self.assertIn("más de un punto crítico", dos[0])

    def test_tangente_aceptada_con_ablandamiento(self):
        # Cadena en serie con desplazamiento impuesto:
        # n_neg = (elementos en ablandamiento) − [Σ1/kᵢ < 0].
        # - Umbrales iguales: por simetría las dos barras ablandan a la vez
        #   (solución sin localizar), 2 − 1 = 1, con cualquier número de pasos.
        # - Umbrales distintos y pasos finos: localiza en una (la otra
        #   descarga), sin snap-back (α·κ₀ < 1): 1 − 1 = 0.
        # La tangente aceptada (antes de confirmar) es la de carga: con la de
        # descarga, que se ensambla tras confirmar, el primer caso daría 0.
        for kappa_b, pasos, n_esp in ((1.0e-4, 10, 1), (1.0e-4, 25, 1), (1.05e-4, 40, 0)):
            with self.subTest(kappa_b=kappa_b, pasos=pasos):
                dom = cadena_con_dano(2000.0, kappa_b=kappa_b)
                s = NonlinearSolver(Assembler(dom), num_steps=pasos, linear_algebra="lu")
                with captured(logging.CRITICAL):
                    s.solve(np.zeros(dom.total_dofs))
                d1 = dom.elements[1].state.vars[0]["damage"]
                d2 = dom.elements[2].state.vars[0]["damage"]
                self.assertGreater(d1, 0.3)
                if n_esp == 1:
                    self.assertAlmostEqual(d1, d2, places=10)      # sin localizar
                else:
                    self.assertLess(d2, d1)                         # localizada
                self.assertEqual(s.stability.negative_eigenvalues[-1], n_esp)


# ---------------------------------------------------------------------------
# Rango de pequeñas deformaciones
# ---------------------------------------------------------------------------

class TestRango(unittest.TestCase):

    def test_columna_imperfecta_fibra_y_malla(self):
        dom, F, nodes = columna(8, imperfeccion=1e-3)
        s = NonlinearSolver(Assembler(dom), num_steps=15, linear_algebra="lu")
        with captured() as rec:
            U = s.solve(F * 1.5 * p_cr(8))
        st = s.stability
        self.assertEqual(set(st.negative_eigenvalues), {0})
        self.assertGreater(max(st.strain_ratio), 1.0)
        avisos = warnings_of(rec)
        rango = [m for m in avisos if "rango de pequeñas deformaciones" in m]
        malla = [m for m in avisos if "refine la malla" in m]
        self.assertEqual(len(rango), 1)
        self.assertIn("cota inferior con r = √(I/A)", rango[0])
        self.assertEqual(len(malla), 1)
        # La medida, recalculada a mano con la cinemática del elemento.
        el = dom.elements[st.worst_element[-1]]
        u = el.get_local_displacements(U)
        _, _, _, du, t1, t2 = el._basic_deformations(u)
        k = max(abs(-4 * t1 - 2 * t2), abs(2 * t1 + 4 * t2)) / el.L0
        fibra = math.hypot(du / el.L0, k * math.sqrt(el.I / el.A))
        self.assertAlmostEqual(st.strain_ratio[-1], fibra / SMALL_STRAIN_LIMIT_DEFAULT, places=10)

    def test_umbral_del_usuario(self):
        dom, F, _ = columna(8, imperfeccion=1e-3)
        s = NonlinearSolver(Assembler(dom), num_steps=15, linear_algebra="lu",
                            small_strain_limit=0.05)
        with captured() as rec:
            s.solve(F * 1.5 * p_cr(8))
        self.assertEqual(s.stability.small_strain_limit, 0.05)
        self.assertFalse([m for m in warnings_of(rec) if "rango de pequeñas" in m])

    def test_umbral_invalido(self):
        dom, _, _ = columna(2)
        for bad in (0.0, -0.01, float("nan"), float("inf"), "uno"):
            with self.subTest(valor=bad):
                with self.assertRaises(ValueError):
                    NonlinearSolver(Assembler(dom), small_strain_limit=bad)
                with self.assertRaises(ValueError):
                    ArcLengthSolver(Assembler(dom), small_strain_limit=bad)

    def test_fibra_con_seccion(self):
        mat = Elastic1D(E=COL_E)
        b_, h_ = 0.1, 0.2
        sec = FiberSection(patches=[RectangularPatch(mat, y=(-h_ / 2, h_ / 2), z=(-b_ / 2, b_ / 2),
                                                     ny=20, nz=1)])
        dom, F, _ = columna(8, imperfeccion=1e-3, section=sec)
        EI = COL_E * b_ * h_ ** 3 / 12
        Pcr = 6.0 * EI / (COL_L / 8) ** 2 * (1 - math.cos(math.pi / 8)) / (2 + math.cos(math.pi / 8))
        s = NonlinearSolver(Assembler(dom), num_steps=8, linear_algebra="lu")
        with captured():
            U = s.solve(F * 1.2 * Pcr)
        el = dom.elements[1]
        m = el.small_strain_measures(U)
        self.assertEqual(set(m), {"fiber", "chord_rotation"})
        u = el.get_local_displacements(U)
        _, _, _, du, t1, t2 = el._basic_deformations(u)
        e0 = du / el.L0
        ks = ((-4 * t1 - 2 * t2) / el.L0, (2 * t1 + 4 * t2) / el.L0)
        y = sec.y
        esperado = max(np.max(np.abs(e0 - y * k)) for k in ks)
        self.assertAlmostEqual(m["fiber"], esperado, delta=1e-15 + 1e-12 * esperado)

    def test_giro_respecto_de_la_cuerda(self):
        # chord_rotation = máx(θ̄₁², θ̄₂²)/6: giros de nudo impuestos con la
        # cuerda fija (θ̄ = giro del nudo), valores no unitarios.
        dom = Domain()
        n1 = dom.add_node(1, [0.0, 0.0]); n2 = dom.add_node(2, [2.5, 0.0])
        el = Frame2DEulerCorot(1, [n1, n2], Elastic1D(E=COL_E), A=0.01, I=2e-5)
        dom.add_element(el)
        dom.generate_equation_numbers(verbose=False)
        U = np.zeros(dom.total_dofs)
        U[n1.dofs["rz"]] = 0.1
        U[n2.dofs["rz"]] = -0.3
        m = el.small_strain_measures(U)
        self.assertAlmostEqual(m["chord_rotation"], 0.3 ** 2 / 6.0, places=14)
        # κ en los extremos: (−4θ̄₁ − 2θ̄₂)/L₀ y (2θ̄₁ + 4θ̄₂)/L₀; sin alargamiento.
        k = max(abs(-4 * 0.1 - 2 * -0.3), abs(2 * 0.1 + 4 * -0.3)) / 2.5
        self.assertAlmostEqual(m["fiber_lower_bound"], k * math.sqrt(2e-5 / 0.01), places=14)

    def test_cota_de_fibra_en_seccion_no_simetrica(self):
        # Dos patines desiguales con el eje en su centroide (la sección que
        # alcanza la cota): el marco con A e I equivalentes nunca mide más que
        # la fibra extrema real de la sección por fibras, con los mismos
        # movimientos. Con la cota anterior, |ε₀| + |κ|·r, sí (decisión del
        # usuario del 2026-11-29; verificación teórica, hallazgo 3).
        from solidum.sections.fiber import Fiber
        steel = Elastic1D(E=2e11)
        ys, a_s, yo, a_o = 0.05, 0.3, -0.3, 0.05       # a_s·y_s + a_o·y_o = 0
        sec = FiberSection(fibers=[Fiber(ys, 0.0, a_s, steel), Fiber(yo, 0.0, a_o, steel)])
        A, I = a_s + a_o, a_s * ys ** 2 + a_o * yo ** 2

        def marco(**kw):
            dom = Domain()
            n1 = dom.add_node(1, [0.0, 0.0]); n2 = dom.add_node(2, [3.0, 0.0])
            el = Frame2DEulerCorot(1, [n1, n2], **kw)
            dom.add_element(el)
            dom.generate_equation_numbers(verbose=False)
            return dom, el
        dom_f, el_f = marco(section=sec)
        dom_ai, el_ai = marco(material=steel, A=A, I=I)
        rng = np.random.default_rng(5)
        antes = 0
        for _ in range(400):
            U = np.zeros(dom_f.total_dofs)
            U[dom_f.nodes[2].dofs["ux"]] = rng.uniform(-1, 1) * 0.03
            U[dom_f.nodes[1].dofs["rz"]] = rng.uniform(-1, 1) * 0.05
            U[dom_f.nodes[2].dofs["rz"]] = rng.uniform(-1, 1) * 0.05
            real = el_f.small_strain_measures(U)["fiber"]
            cota = el_ai.small_strain_measures(U)["fiber_lower_bound"]
            self.assertLessEqual(cota, real * (1 + 1e-12))
            u = el_ai.get_local_displacements(U)
            _, _, _, du, t1, t2 = el_ai._basic_deformations(u)
            k = max(abs(-4 * t1 - 2 * t2), abs(2 * t1 + 4 * t2)) / el_ai.L0
            antes += abs(du / el_ai.L0) + k * math.sqrt(I / A) > real * (1 + 1e-12)
        self.assertGreater(antes, 0, "la cota anterior también pasaría: la prueba no vigila nada")

    def test_cable_flojo_sin_aviso_de_rango(self):
        dom = Domain()
        n1 = dom.add_node(1, [0.0, 0.0]); n2 = dom.add_node(2, [1.0, 0.0]); n3 = dom.add_node(3, [2.0, 0.0])
        mat = CableMaterial1D(E=2e11)
        dom.add_element(Cable2DCorot(1, [n1, n2], mat, A=1e-4))
        dom.add_element(Cable2DCorot(2, [n2, n3], mat, A=1e-4))
        for n in (n1, n2, n3):
            n.fix_dof("uy", 0.0)
        n1.fix_dof("ux", 0.0); n3.fix_dof("ux", 0.0)
        dom.generate_equation_numbers(verbose=False)
        # n2 se mueve 5 cm: un cable se alarga 5 % y el otro se acorta 5 %.
        e1, e2 = dom.elements[1], dom.elements[2]
        U = np.zeros(dom.total_dofs)
        U[n2.dofs["ux"]] = 0.05
        self.assertAlmostEqual(e1.small_strain_measures(U)["tension"], 0.05)
        self.assertEqual(e2.small_strain_measures(U)["tension"], 0.0)


# ---------------------------------------------------------------------------
# Alcance y «no evaluado»
# ---------------------------------------------------------------------------

class TestAlcance(unittest.TestCase):

    def _solve(self, dom, **kw):
        s = NonlinearSolver(Assembler(dom), num_steps=4, **kw)
        with captured() as rec, mock.patch.object(
                LDLTSolver, "factorize", autospec=True, side_effect=LDLTSolver.factorize) as spy:
            try:
                s.solve(np.zeros(dom.total_dofs))
            except Exception:
                pass
        return s, rec, spy

    def test_impl_ex_no_se_evalua(self):
        s, rec, spy = self._solve(placa_con_dano(equivalent_strain="energy", integration="impl-ex"))
        self.assertEqual(spy.call_count, 0)
        # El historial se publica igual, con la causa (no sólo en el registro).
        self.assertFalse(s.stability.evaluated)
        self.assertIn("secante (IMPL-EX)", s.stability.not_evaluated_reason)
        self.assertEqual(set(s.stability.negative_eigenvalues), {None})
        self.assertTrue(any("no se evalúa" in m and "secante (IMPL-EX)" in m for m in infos_of(rec)))
        self.assertFalse([m for m in infos_of(rec) if m.startswith("Estabilidad:")])

    def test_rankine_no_simetrica_no_se_evalua(self):
        s, rec, spy = self._solve(placa_con_dano(equivalent_strain="rankine"))
        self.assertEqual(spy.call_count, 0)
        self.assertTrue(any("no se evalúa" in m and "no es simétrica" in m for m in infos_of(rec)))

    def test_energia_implicita_se_evalua(self):
        s, rec, spy = self._solve(placa_con_dano(equivalent_strain="energy", integration="implicit"))
        self.assertGreater(spy.call_count, 0)
        self.assertTrue(s.stability.evaluated)

    def test_iterativo_no_disponible(self):
        dom, F, _ = columna(4)
        s = NonlinearSolver(Assembler(dom), num_steps=2, linear_algebra="iterative:none")
        with captured() as rec:
            s.solve(F * 0.5 * p_cr(4))
        self.assertFalse(s.stability.evaluated)
        self.assertIn("iterativo", s.stability.not_evaluated_reason)
        self.assertTrue(any("no se evalúa" in m for m in infos_of(rec)))

    def test_cache_en_meseta_elastica(self):
        # Pequeños desplazamientos y material elástico: la tangente no cambia
        # entre pasos y la inercia se factoriza una sola vez.
        d, F = armadura(sin_diagonal=False, carga="vertical", elemento=Truss2D)
        s = NonlinearSolver(Assembler(d), num_steps=6, linear_algebra="lu")
        with mock.patch.object(LDLTSolver, "factorize", autospec=True,
                               side_effect=LDLTSolver.factorize) as spy, captured():
            s.solve(F)
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(len(s.stability.load_factors), s.steps_done)

    def test_memoria_insuficiente_no_detiene_el_analisis(self):
        dom, F, _ = columna(4)
        s = NonlinearSolver(Assembler(dom), num_steps=3, linear_algebra="lu")
        with mock.patch.object(LDLTSolver, "factorize", side_effect=MemoryError("sin memoria")), \
                captured() as rec:
            s.solve(F * 0.5 * p_cr(4))
        self.assertTrue(s.completed)
        self.assertEqual(s.stability.negative_eigenvalues, (None, None, None))
        self.assertFalse(s.stability.evaluated)
        self.assertEqual(len([m for m in warnings_of(rec) if "deja de evaluarse" in m]), 1)

    def _con_filtro(self, mu):
        """Columna a 0.5·P_cr con el filtro de pivote forzado y la segunda
        etapa devolviendo ``mu`` (``None``: la real)."""
        dom, F, _ = columna(4)
        s = NonlinearSolver(Assembler(dom), num_steps=2, linear_algebra="lu")
        real = LDLTSolver.factorize

        def casi_nulo(self, K):
            f = real(self, K)
            f.n_small_pivots = 1
            return f
        parches = [mock.patch.object(LDLTSolver, "factorize", autospec=True,
                                     side_effect=casi_nulo)]
        if mu is not None:
            parches.append(mock.patch.object(stab, "nearest_zero_scaled_eigenvalue",
                                             return_value=(mu, 1e-16)))
        with parches[0], (parches[1] if len(parches) > 1 else mock.patch.object(
                stab, "_percent", stab._percent)), captured() as rec:
            s.solve(F * 0.5 * p_cr(4))
        return s, rec

    def test_pivote_casi_nulo_con_signo_de_redondeo_es_indeterminado(self):
        # Filtro y segunda etapa (decisión del usuario del 2026-11-29):
        # |μ| ≤ 10·ρ ⇒ «indeterminado», un solo aviso por transiciones.
        s, rec = self._con_filtro(1e-18)
        self.assertEqual(s.stability.indeterminate, (True, True))
        self.assertEqual(s.stability.negative_eigenvalues, (None, None))
        ind = [m for m in warnings_of(rec) if "prácticamente nulo" in m]
        self.assertEqual(len(ind), 1)

    def test_filtro_sin_confirmacion_da_el_conteo(self):
        # El filtro salta pero el autovalor escalado no es redondeo: vale el
        # conteo, sin aviso de «indeterminado».
        s, rec = self._con_filtro(None)
        self.assertEqual(s.stability.indeterminate, (False, False))
        self.assertEqual(s.stability.negative_eigenvalues, (0, 0))
        self.assertFalse([m for m in warnings_of(rec) if "prácticamente nulo" in m])

    def test_malla_fina_no_es_indeterminada(self):
        # Viga de 1 024 elementos: el cociente pivote/diagonal (≈ 2/n³) pasa
        # el filtro con LU, pero el autovalor escalado (≈ 2.6e-12 con 1 024,
        # 5.1e-13 con 1 536) no es redondeo: el residuo del par propio es
        # ≈ 3e-16. Con el umbral n·ε, 1 536 elementos daban «indeterminado»
        # (segunda verificación teórica del 2026-11-29).
        for nel in (1024, 1536):
            with self.subTest(nel=nel):
                dom, F, _ = columna(nel)
                s = NonlinearSolver(Assembler(dom), num_steps=2, linear_algebra="lu")
                with captured() as rec:
                    s.solve(F * 0.3 * p_cr(nel))
                self.assertEqual(s.stability.negative_eigenvalues, (0, 0))
                self.assertEqual(s.stability.indeterminate, (False, False))
                self.assertFalse([m for m in warnings_of(rec) if "prácticamente nulo" in m])

    @unittest.skipUnless(_HAS_PARDISO, "pypardiso no instalado")
    def test_pardiso_en_milimetros(self):
        # La misma columna en N y mm con Pardiso: el cociente de
        # pardiso_getdiag no es invariante ante el escalado y saltaba en
        # falso; el conteo debe ser el mismo que en metros (0 y 1).
        for factor, n_esp in ((0.5, 0), (1.5, 1)):
            with self.subTest(factor=factor):
                dom, F, P = columna_mm(128)
                s = NonlinearSolver(Assembler(dom), num_steps=1, linear_algebra="pardiso")
                with captured():
                    s.solve(F * factor * P)
                self.assertEqual(s.stability.negative_eigenvalues, (n_esp,))
                self.assertEqual(s.stability.indeterminate, (False,))

    def test_mecanismo_es_indeterminado(self):
        # Pratt sin diagonal en U = 0: el autovalor escalado es redondeo.
        d, _ = armadura(sin_diagonal=True, carga="vertical", elemento=Truss2DCorot)
        asm = Assembler(d)
        U = np.zeros(d.total_dofs)
        K, R = asm.assemble_non_linear_system(U)
        K0 = asm.reduce(K, np.zeros_like(R), U_current=U, load_factor=1.0)[0]
        comprobados = 0
        for engine in ENGINES:
            with self.subTest(engine=engine):
                f = LDLTSolver(engine).factorize(K0)
                if f.uncertified_reason is None:
                    comprobados += 1
                    mu, rho = stab.nearest_zero_scaled_eigenvalue(K0, f.solve, residual=True)
                    self.assertLessEqual(abs(mu), stab.STABILITY_RESIDUAL_FACTOR * rho)
                f.release()
        self.assertGreater(comprobados, 0, "ningún motor comprobó la factorización")

    def test_autovalor_escalado_por_arpack(self):
        # Camino de ARPACK (más de 50 incógnitas, diagonal heterogénea: giros
        # y traslaciones en mm) frente al cálculo denso de K̃ = D^-½·K·D^-½.
        dom, F, P = columna_mm(128)
        asm = Assembler(dom)
        U = np.zeros(dom.total_dofs)
        K, R = asm.assemble_non_linear_system(U)
        Kr = asm.reduce(K, np.zeros_like(R), U_current=U, load_factor=1.0)[0]
        Kd = Kr.toarray()
        s = 1.0 / np.sqrt(np.abs(np.diag(Kd)))
        w = np.linalg.eigvalsh(s[:, None] * Kd * s[None, :])
        ref = w[np.argmin(np.abs(w))]
        self.assertGreater(Kr.shape[0], 50)
        for engine in ENGINES:
            with self.subTest(engine=engine):
                f = LDLTSolver(engine).factorize(Kr)
                mu = stab.nearest_zero_scaled_eigenvalue(Kr, f.solve)
                self.assertAlmostEqual(mu, ref, delta=1e-6 * abs(ref))
                self.assertEqual(mu, stab.nearest_zero_scaled_eigenvalue(Kr, f.solve))
                f.release()


# ---------------------------------------------------------------------------
# Arquitectura
# ---------------------------------------------------------------------------

class TestInerciaDeLaTangente(unittest.TestCase):
    """``tangent_inertia``: la función única del recuento (ADR 0045; paso B-0
    del ADR 0048, hallazgo 11 del arquitecto), que usan el monitor y, en el
    paso B, los integradores lineales sobre una base."""

    def test_cuenta_los_autovalores_negativos_y_libera_la_factorizacion(self):
        K = sp.csc_matrix(np.diag([4.0, -2.0, 3.0, -1.0]))
        liberadas = []
        real = LDLTSolver.factorize

        def factorize(solver, A, **kw):
            factor = real(solver, A, **kw)
            release = factor.release
            factor.release = lambda: (liberadas.append(True), release())
            return factor
        with mock.patch.object(LDLTSolver, "factorize", factorize):
            r = stab.tangent_inertia(K, "superlu",
                                     use_factor=lambda f, n: (n, f.solve(np.ones(4))))
        self.assertTrue(r.factorized)
        self.assertEqual(r.negative, 2)
        self.assertFalse(r.indeterminate)
        self.assertIsNone(r.reason)
        self.assertEqual(r.extra[0], 2)
        np.testing.assert_allclose(r.extra[1], [0.25, -0.5, 1.0 / 3.0, -1.0])
        self.assertEqual(liberadas, [True])

    def test_libera_la_factorizacion_aunque_falle_quien_la_usa(self):
        liberadas = []
        real = LDLTSolver.factorize

        def factorize(solver, A, **kw):
            factor = real(solver, A, **kw)
            release = factor.release
            factor.release = lambda: (liberadas.append(True), release())
            return factor

        def falla(factor, negative):
            raise KeyError("quien la usa")
        with mock.patch.object(LDLTSolver, "factorize", factorize):
            with self.assertRaises(KeyError):
                stab.tangent_inertia(sp.csc_matrix(np.eye(3)), "superlu", use_factor=falla)
        self.assertEqual(liberadas, [True])

    def test_un_fallo_de_la_factorizacion_es_no_comprobado_y_la_memoria_se_informa(self):
        with mock.patch.object(LDLTSolver, "factorize", side_effect=RuntimeError("pivote")):
            r = stab.tangent_inertia(sp.csc_matrix(np.eye(2)), "superlu")
        self.assertFalse(r.factorized)
        self.assertIsNone(r.negative)
        self.assertIn("pivote", r.reason)
        with mock.patch.object(LDLTSolver, "factorize", side_effect=MemoryError("sin RAM")):
            r = stab.tangent_inertia(sp.csc_matrix(np.eye(2)), "superlu")
        self.assertFalse(r.factorized)
        self.assertEqual(r.out_of_memory, "al factorizar la tangente (sin RAM)")

    def test_la_memoria_agotada_al_confirmar_se_informa_y_se_libera(self):
        """Revisión del diff de B-0, hallazgo 4: como al factorizar; antes la
        excepción abortaba el análisis."""
        liberadas = []
        real = LDLTSolver.factorize

        def factorize(solver, A, **kw):
            factor = real(solver, A, **kw)
            release = factor.release
            factor.release = lambda: (liberadas.append(True), release())
            factor.n_small_pivots = 1          # candidato a «indeterminado»
            return factor
        with mock.patch.object(LDLTSolver, "factorize", factorize), \
                mock.patch.object(stab, "nearest_zero_scaled_eigenvalue",
                                  side_effect=MemoryError("ARPACK")):
            r = stab.tangent_inertia(sp.csc_matrix(np.eye(3)), "superlu")
        self.assertEqual(r.out_of_memory, "al confirmar el autovalor más cercano a cero (ARPACK)")
        self.assertIsNone(r.negative)
        self.assertEqual(liberadas, [True])

    def test_sin_motor_es_no_comprobado(self):
        r = stab.tangent_inertia(sp.csc_matrix(np.eye(2)), None)
        self.assertFalse(r.factorized)
        self.assertIsNone(r.negative)
        self.assertIsNotNone(r.reason)

    def test_el_plan_de_inercia_da_el_motor_o_el_motivo(self):
        """Hallazgo 3: una sola regla de motor y alcance para el monitor y los
        integradores."""
        dom, _, _ = columna(2)
        self.assertEqual(stab.inertia_plan(dom, "lu"), ("superlu", None))
        motor, motivo = stab.inertia_plan(dom, "iterative:amg")
        self.assertIsNone(motor)
        self.assertIn("iterativo", motivo)
        with mock.patch.object(stab, "inertia_scope", return_value="la tangente no es simétrica"):
            self.assertEqual(stab.inertia_plan(dom, "lu"), (None, "la tangente no es simétrica"))


class TestArquitectura(unittest.TestCase):

    def test_resultados_identicos_con_y_sin_monitor(self):
        # Con SuperLU el Newton es determinista: la comprobación no cambia
        # ni un bit de U, λ ni el número de pasos.
        def run(con_monitor):
            dom, F, _ = columna(8, imperfeccion=1e-3)
            s = NonlinearSolver(Assembler(dom), num_steps=10, linear_algebra="lu")
            with captured(logging.CRITICAL):
                if con_monitor:
                    U = s.solve(F * 1.2 * p_cr(8))
                else:
                    with mock.patch.object(stab, "install_stability_monitor", return_value=None):
                        U = s.solve(F * 1.2 * p_cr(8))
            return U, s.steps_done, s.stability
        U1, n1, st1 = run(True)
        U0, n0, st0 = run(False)
        self.assertIsNotNone(st1)
        self.assertIsNone(st0)
        self.assertEqual(n1, n0)
        self.assertTrue(np.array_equal(U1, U0))

    @unittest.skipUnless(_HAS_PARDISO, "pypardiso no instalado")
    def test_pardiso_el_factor_del_newton_sigue_vigente(self):
        dom, F, _ = columna(4)
        s = NonlinearSolver(Assembler(dom), num_steps=2, linear_algebra="pardiso")
        vigente = []
        real = stab.StabilityMonitor.__call__

        def espia(self, problem, x, state):
            real(self, problem, x, state)
            last = s.corrector._last
            vigente.append(last is not None and getattr(last.factor, "is_current", True))
        with mock.patch.object(stab.StabilityMonitor, "__call__", espia), captured():
            s.solve(F * 0.5 * p_cr(4))
        self.assertEqual(vigente, [True, True])

    def test_un_registro_por_paso_confirmado_y_antes_del_callback(self):
        # El arco que rebasa max_lambda no confirma el paso y aterriza: un
        # solo registro. El de cada paso está antes de su callback.
        dom, F, apex, _ = von_mises()
        s = ArcLengthSolver(Assembler(dom), max_lambda=0.9, max_steps=40, initial_dlambda=0.35,
                            linear_algebra="lu")
        visto = []
        with captured():
            s.solve(F, step_callback=lambda st, U, lam: visto.append(
                (len(s.stability_monitor.history().load_factors), lam)))
        self.assertEqual(len(s.stability.load_factors), s.steps_done)
        self.assertEqual([n for n, _ in visto], list(range(1, s.steps_done + 1)))
        self.assertEqual([lam for _, lam in visto], list(s.stability.load_factors))
        self.assertAlmostEqual(s.stability.load_factors[-1], 0.9)

    def test_todo_solver_estatico_lleva_el_monitor(self):
        # Barrido del registro: todo solver estático con rigidez actualizada
        # deja su historial (los del módulo de usuario, en tests/user/).
        fabricas = {
            "NonlinearSolver": lambda a: NonlinearSolver(a, num_steps=2, linear_algebra="lu"),
            "ArcLengthSolver": lambda a: ArcLengthSolver(a, max_lambda=0.5, max_steps=10,
                                                         linear_algebra="lu"),
            "IndirectDisplacementSolver": lambda a: IndirectDisplacementSolver(
                a, control=[(5, "ux", -1.0)], max_lambda=0.5, max_steps=10,
                initial_dl=1e-6, linear_algebra="lu"),
        }
        for name in SolverRegistry.names():
            cls = SolverRegistry.get(name)
            if getattr(cls, "PIPELINE_KIND", None) != "static" or cls.FIXED_STIFFNESS:
                continue
            if cls.__module__.startswith("solidum.user."):
                continue
            with self.subTest(solver=name):
                self.assertIn(name, fabricas, f"{name}: añadir su fábrica a esta prueba")
                dom, F, _ = columna(4)
                s = fabricas[name](Assembler(dom))
                with captured(logging.CRITICAL):
                    s.solve(F * p_cr(4))
                self.assertIsNotNone(s.stability)
                self.assertEqual(len(s.stability.load_factors), s.steps_done)

    def test_resultado_publico(self):
        # ``solidum.run`` pasa el historial al ``SolveResult`` (como
        # ``termination``), y un análisis lineal no lo tiene.
        dom, F, _ = columna(4)
        asm = Assembler(dom)
        with captured(logging.CRITICAL):
            res = solidum.run(dom, assembler=asm, F_applied=F * 1.02 * p_cr(4),
                              solver=NonlinearSolver(asm, num_steps=4, linear_algebra="lu"))
        self.assertIsInstance(res.stability, solidum.StabilityHistory)
        self.assertEqual(res.stability.first_unstable, 1.0)
        self.assertEqual(res.stability.unstable_steps, (3,))
        dom, F, _ = columna(4)
        with captured(logging.CRITICAL):
            lin = solidum.run(dom, F_applied=F)
        self.assertIsNone(lin.stability)



class TestRegistroVeraz(unittest.TestCase):
    """El registro y el historial no afirman lo que no se calculó (hallazgo 1
    del arquitecto, revisión del diff del 2026-11-29)."""

    def test_memoria_a_mitad_del_arco(self):
        # MemoryError en la 3.ª factorización: los pasos siguientes dicen
        # «sin evaluar» (no «0»), el historial None y el resumen no dice
        # «estable en todos».
        dom, F, apex, _ = von_mises()
        s = ArcLengthSolver(Assembler(dom), max_lambda=1.5, max_steps=80, initial_dlambda=0.2,
                            linear_algebra="lu")
        real = LDLTSolver.factorize
        llamadas = []

        def falla_la_tercera(self, K):
            llamadas.append(1)
            if len(llamadas) == 3:
                raise MemoryError("simulada")
            return real(self, K)
        with mock.patch.object(LDLTSolver, "factorize", autospec=True,
                               side_effect=falla_la_tercera), captured() as rec:
            s.solve(F)
        st = s.stability
        self.assertEqual(st.negative_eigenvalues[:2], (0, 0))
        self.assertTrue(all(n is None for n in st.negative_eigenvalues[2:]))
        pasos = [m for m in infos_of(rec) if m.startswith("[PASO")]
        self.assertTrue(all("K_T: sin evaluar" in m for m in pasos[2:]))
        resumen = [m for m in infos_of(rec) if m.startswith("Estabilidad:")][0]
        self.assertNotIn(f"estable en los {s.steps_done}", resumen)
        self.assertIn("sin evaluar", resumen)
        self.assertEqual(len([m for m in warnings_of(rec) if "deja de evaluarse" in m]), 1)

    def test_fallo_puntual_no_apaga_el_diagnostico(self):
        # Un RuntimeError en un paso deja ese paso «no comprobado»; los
        # siguientes se evalúan.
        dom, F, _ = columna(4)
        s = NonlinearSolver(Assembler(dom), num_steps=4, linear_algebra="lu")
        real = LDLTSolver.factorize
        llamadas = []

        def falla_la_segunda(self, K):
            llamadas.append(1)
            if len(llamadas) == 2:
                raise RuntimeError("simulada")
            return real(self, K)
        with mock.patch.object(LDLTSolver, "factorize", autospec=True,
                               side_effect=falla_la_segunda), captured() as rec:
            s.solve(F * 1.02 * p_cr(4))
        self.assertEqual(s.stability.negative_eigenvalues, (0, None, 0, 1))
        self.assertEqual(len([m for m in warnings_of(rec) if "no se pudo comprobar" in m]), 1)

    def test_todo_sin_comprobar(self):
        dom, F, _ = columna(4)
        s = NonlinearSolver(Assembler(dom), num_steps=4, linear_algebra="lu")
        real = LDLTSolver.factorize

        def sin_comprobar(self, K):
            f = real(self, K)
            f.n_negative_eigenvalues = None
            f.uncertified_reason = "simulada"
            return f
        with mock.patch.object(LDLTSolver, "factorize", autospec=True,
                               side_effect=sin_comprobar), captured() as rec:
            s.solve(F * 1.02 * p_cr(4))
        self.assertFalse(s.stability.evaluated)
        self.assertEqual(s.stability.indeterminate, (False,) * 4)
        resumen = [m for m in infos_of(rec) if m.startswith("Estabilidad:")][0]
        self.assertNotIn("estable", resumen.replace("inestable", ""))
        self.assertIn("4 paso(s) sin evaluar", resumen)


class TestContratoDelMonitor(unittest.TestCase):

    def test_problema_sin_los_metodos_del_monitor(self):
        # Un solver estático N+1 con su propio problema: el corrector lo
        # rechaza al empezar el paso, antes de ensamblar o confirmar nada.
        from solidum.math.solvers.nonlinear import _IncrementalProblem
        dom, F, _ = columna(2)
        s = NonlinearSolver(Assembler(dom), num_steps=1, linear_algebra="lu")
        stab.install_stability_monitor(s)
        base = s.make_problem(F, 0.5)

        class Recortado:
            def __getattr__(self, name):
                if name in ("load_factor_of", "reduced_tangent"):
                    raise AttributeError(name)
                return getattr(base, name)
        ensamblado = []
        with mock.patch.object(_IncrementalProblem, "assemble",
                               side_effect=lambda U: ensamblado.append(1)):
            with self.assertRaisesRegex(TypeError, "load_factor_of"):
                s.corrector.run(Recortado(), np.zeros(dom.total_dofs), check_initial=False)
        self.assertEqual(ensamblado, [])

    def test_motor_de_la_misma_familia(self):
        self.assertEqual(stab.inertia_engine("lu"), "superlu")
        self.assertEqual(stab.inertia_engine("ldlt"), "superlu")
        self.assertEqual(stab.inertia_engine("cholesky"), "superlu")
        self.assertIsNone(stab.inertia_engine("iterative:amg"))
        if _HAS_PARDISO:
            self.assertEqual(stab.inertia_engine("pardiso"), "pardiso")
            self.assertEqual(stab.inertia_engine("auto"), "pardiso")

    def test_rigidez_fija_se_lee_en_la_instancia(self):
        class PorInstancia(NonlinearSolver):
            @property
            def FIXED_STIFFNESS(self):
                return self._fija

        dom, F, _ = columna(2)
        s = PorInstancia(Assembler(dom), num_steps=1, linear_algebra="lu")
        s._fija = False
        self.assertIsNotNone(stab.install_stability_monitor(s))
        s._fija = True
        self.assertIsNone(stab.install_stability_monitor(s))

    def test_medida_desconocida_es_error_al_instalar(self):
        dom, F, _ = columna(2)
        el = dom.elements[1]
        with mock.patch.object(type(el), "SMALL_STRAIN_MEASURES", ("fiber", "inventada")):
            s = NonlinearSolver(Assembler(dom), num_steps=1, linear_algebra="lu")
            with self.assertRaisesRegex(TypeError, "inventada"):
                stab.install_stability_monitor(s)

    def test_topologia_que_cambia_a_mitad_del_analisis(self):
        # Un elemento sustituido (replace_element, ADR 0042) se vigila desde
        # el paso siguiente; el viejo deja de medirse.
        dom, F, nodes = columna(4, imperfeccion=1e-3)
        s = NonlinearSolver(Assembler(dom), num_steps=3, linear_algebra="lu")
        vistos = []

        def cambia(step, U, lam):
            mon = s.stability_monitor
            vistos.append({id(e) for _, e in mon._measured})
            if step == 1:
                viejo = dom.elements[2]
                nuevo = Frame2DEulerCorot(2, list(viejo.nodes), Elastic1D(E=COL_E),
                                          A=viejo.A, I=viejo.I)
                dom.replace_element(nuevo)
                vistos.append(("nuevo", id(nuevo), id(viejo)))
        with captured(logging.CRITICAL):
            s.solve(F * 0.5 * p_cr(4), step_callback=cambia)
        _, id_nuevo, id_viejo = vistos[1]
        self.assertIn(id_viejo, vistos[0])
        self.assertIn(id_nuevo, vistos[2])
        self.assertNotIn(id_viejo, vistos[2])


class TestSinEfectoEnElAnalisis(unittest.TestCase):
    """El monitor no ensambla ni evalúa elementos: mismas llamadas, mismos
    pasos, mismos resultados bit a bit (SuperLU), con material con historia y
    en la familia del arco (hallazgo 6 del arquitecto)."""

    def _corre(self, fabrica, con_monitor):
        from solidum.math.assembly import Assembler as A
        from solidum.core.element import Element
        cuenta = {"ensamblajes": 0, "estados": 0}
        real_asm = A.assemble_non_linear_system

        def espia_asm(self_, *a, **k):
            cuenta["ensamblajes"] += 1
            return real_asm(self_, *a, **k)
        dom, s, F = fabrica()
        estados = []
        for e in dom.elements.values():
            real_cs = e.compute_element_state

            def espia_cs(*a, _real=real_cs, **k):
                cuenta["estados"] += 1
                return _real(*a, **k)
            e.compute_element_state = espia_cs
            estados.append(e)
        with mock.patch.object(A, "assemble_non_linear_system", espia_asm), \
                captured(logging.CRITICAL):
            if con_monitor:
                U = s.solve(F)
            else:
                with mock.patch.object(stab, "install_stability_monitor", return_value=None):
                    U = s.solve(F)
        return np.array(U, copy=True), s.steps_done, getattr(s, "lambda_final", None), cuenta

    def test_mismas_llamadas_y_resultados(self):
        def cadena():
            dom = cadena_con_dano(2000.0, kappa_b=1.0e-4)
            return dom, NonlinearSolver(Assembler(dom), num_steps=12, linear_algebra="lu"), \
                np.zeros(dom.total_dofs)

        def arco():
            dom, F, _, _ = von_mises()
            return dom, ArcLengthSolver(Assembler(dom), max_lambda=1.5, max_steps=80,
                                        initial_dlambda=0.2, linear_algebra="lu"), F
        for nombre, fabrica in (("cadena con daño", cadena), ("arco", arco)):
            with self.subTest(caso=nombre):
                U1, n1, l1, c1 = self._corre(fabrica, True)
                U0, n0, l0, c0 = self._corre(fabrica, False)
                self.assertTrue(np.array_equal(U1, U0))
                self.assertEqual((n1, l1), (n0, l0))
                self.assertEqual(c1, c0)


class TestYaml(unittest.TestCase):
    """``small_strain_limit`` en el bloque ``solver`` del YAML."""

    MODELO = (
        "nodes:\n  - {id: 1, coords: [0.0, 0.0]}\n  - {id: 2, coords: [1.0, 0.0]}\n"
        "materials:\n  - {id: 1, type: Elastic1D, E: 1000.0}\n"
        "elements:\n  - {id: 1, type: Truss2DCorot, material: 1, A: 1.0, nodes: [1, 2]}\n"
        "boundary_conditions_by_node:\n  - {node_id: 1, ux: 0.0, uy: 0.0}\n"
        "  - {node_id: 2, uy: 0.0}\n"
        "point_loads_by_node:\n  - {node_id: 2, ux: 10.0}\n"
    )

    def _run(self, solver_line):
        import tempfile
        from solidum.entry import run_yaml
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.yaml")
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.MODELO + solver_line)
            with captured() as rec:
                res = run_yaml(path)
        return res, rec

    def test_umbral_desde_el_yaml(self):
        # La barra se alarga 1 %: con el umbral de 0.5 % sale el aviso.
        res, rec = self._run("solver: {type: NonlinearSolver, num_steps: 2, "
                             "small_strain_limit: 0.005}\n")
        self.assertEqual(res.stability.small_strain_limit, 0.005)
        self.assertAlmostEqual(res.stability.strain_ratio[-1], 2.0, places=6)
        self.assertEqual(len([m for m in warnings_of(rec) if "rango de pequeñas" in m]), 1)
        res, rec = self._run("solver: {type: NonlinearSolver, num_steps: 2}\n")
        self.assertEqual(res.stability.small_strain_limit, SMALL_STRAIN_LIMIT_DEFAULT)

    def test_umbral_invalido_es_error(self):
        # Un texto lo rechaza el lector al leer (plan del gancho, ADR 0049
        # paso 3b); el signo, el constructor del solver. Los dos son datos
        # inválidos: la marca de entrada.
        from solidum.core.errors import ModelInputError
        for bad in ("0.0", "-1.0e-2", "uno"):
            with self.subTest(valor=bad), self.assertRaises(ModelInputError):
                self._run(f"solver: {{type: ArcLengthSolver, small_strain_limit: {bad}}}\n")


class TestBarridoDeElementos(unittest.TestCase):

    def test_toda_clase_declara_sus_medidas(self):
        from solidum.user import available_user_modules, load_user_module
        for name in available_user_modules():
            load_user_module(name)
        for name in ElementRegistry.names():
            cls = ElementRegistry.get(name)
            with self.subTest(elemento=name):
                self.assertIn("SMALL_STRAIN_MEASURES", vars(cls),
                              f"{name} no declara SMALL_STRAIN_MEASURES en su cuerpo (ADR 0045)")
                for m in cls.SMALL_STRAIN_MEASURES:
                    self.assertIn(m, stab.MEASURES)

    @staticmethod
    def _con_medidas():
        """Un modelo pequeño por cada clase registrada con medidas de rango:
        una clase nueva con medidas hace fallar la prueba hasta tener el suyo."""
        def barra(cls, dim, mat, **kw):
            dom = Domain()
            c2 = [1.3, 0.4] if dim == 2 else [1.3, 0.4, -0.2]
            n1 = dom.add_node(1, [0.0] * dim); n2 = dom.add_node(2, c2)
            dom.add_element(cls(1, [n1, n2], mat, **kw))
            dom.generate_equation_numbers(verbose=False)
            return dom, dom.elements[1]
        def solido(cls):
            # Sólido en Lagrangiano total (ADR 0046) sobre su celda de
            # referencia escalada y trasladada.
            from solidum.materials.elastic_2d import Elastic2D
            from solidum.materials.elastic_3d import Elastic3D
            ref = np.asarray(cls.REFERENCE_NODES, dtype=float)
            dom = Domain()
            nodes = [dom.add_node(i + 1, list(1.3 * r + 0.7)) for i, r in enumerate(ref)]
            mat = Elastic2D(3e10, 0.2) if ref.shape[1] == 2 else Elastic3D(3e10, 0.2)
            dom.add_element(cls(1, nodes, mat))
            dom.generate_equation_numbers(verbose=False)
            return dom, dom.elements[1]
        from solidum.elements.cable import Cable3DCorot
        from solidum.elements.truss import Truss3DCorot
        steel = Elastic1D(E=2e11)
        sec = FiberSection(patches=[RectangularPatch(steel, y=(-0.1, 0.1), z=(-0.05, 0.05),
                                                     ny=8, nz=1)])
        return {
            "Truss2DCorot": [lambda: barra(Truss2DCorot, 2, steel, A=1e-3)],
            "Truss3DCorot": [lambda: barra(Truss3DCorot, 3, steel, A=1e-3)],
            "Cable2DCorot": [lambda: barra(Cable2DCorot, 2, CableMaterial1D(E=2e11), A=1e-4)],
            "Cable3DCorot": [lambda: barra(Cable3DCorot, 3, CableMaterial1D(E=2e11), A=1e-4)],
            "Frame2DEulerCorot": [lambda: barra(Frame2DEulerCorot, 2, steel, A=1e-2, I=2e-5),
                                  lambda: (lambda d: (d, d.elements[1]))(
                                      columna(2, imperfeccion=1e-3, section=sec)[0])],
            **{name: [lambda name=name: solido(ElementRegistry.get(name))]
               for name in ElementRegistry.names()
               if ElementRegistry.get(name).BATCH_FORMULATION == "total_lagrangian"
               and not ElementRegistry.get(name).__module__.startswith("solidum.user.")},
        }

    def test_las_medidas_son_puras_y_declaradas(self):
        fabricas = self._con_medidas()
        con_medidas = sorted(n for n in ElementRegistry.names()
                             if ElementRegistry.get(n).SMALL_STRAIN_MEASURES
                             and not ElementRegistry.get(n).__module__.startswith("solidum.user."))
        self.assertEqual(con_medidas, sorted(fabricas))
        casos = [f() for lista in fabricas.values() for f in lista]
        for dom, el in casos:
            with self.subTest(elemento=type(el).__name__):
                asm = Assembler(dom)
                U = np.random.default_rng(1).normal(scale=1e-3, size=dom.total_dofs)
                asm.assemble_non_linear_system(U)
                antes = (repr(el.state.vars_trial), repr(el.state.stresses_trial),
                         repr(el.state.vars))
                m = el.small_strain_measures(U)
                despues = (repr(el.state.vars_trial), repr(el.state.stresses_trial),
                           repr(el.state.vars))
                self.assertEqual(antes, despues)
                self.assertTrue(set(m) <= set(type(el).SMALL_STRAIN_MEASURES))
                self.assertTrue(m)


if __name__ == "__main__":
    unittest.main()
