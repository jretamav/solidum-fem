"""``LinearSolver`` sobre una etapa: perturbación lineal (ADR 0031, decisión
del usuario del 2026-11-09). ``K_t(u_b)·ΔU = ΔF``, ``U = u_b + ΔU``; las
reacciones y las fuerzas internas son lineales en ``ΔU``; el estado no cambia.

Criterios:

1. Modelo elástico lineal: la perturbación da lo mismo que un análisis lineal
   con todas las cargas (desplazamientos, reacciones, fuerzas internas).
2. P-Δ: columna esbelta comprimida por P = 0.5·P_cr; una carga lateral H da
   en la cabeza ``H/k(P)`` con la rigidez lateral exacta, a 1e-3.
3. Material no lineal (fibras que fluyeron): dos casos laterales son
   superponibles en desplazamientos, reacciones y fuerzas internas; el
   equilibrio global se cumple con las reacciones lineales; una etapa
   posterior da lo mismo con o sin las perturbaciones.
4. Una perturbación no se puede continuar; en el YAML la etapa siguiente
   continúa la anterior.
5. En los elementos corrotacionales, las fuerzas internas son la
   linealización de las del análisis no lineal (giro de la cuerda; decisión
   del usuario del 2026-11-28).
"""
import logging
import math
import os
import tempfile
import textwrap
import unittest

import numpy as np

import solidum
from solidum import Assembler, Domain
from solidum.elements.frame import Frame2DEuler
from solidum.materials.elastic import Elastic1D
from solidum.math.solvers import IndirectDisplacementSolver, LinearSolver, NonlinearSolver
from test_linearized_stage import I_S, P_CR, axial_stage, k_lateral, steel_cantilever

E, L = 2.0e11, 3.0


class _Quiet(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)


def frame():
    """Marco elástico de un nivel con una diagonal."""
    dom = Domain()
    mat = Elastic1D(E=E)
    pts = {1: (0.0, 0.0), 2: (0.0, 3.0), 3: (5.0, 3.0), 4: (5.0, 0.0)}
    n = {k: dom.add_node(k, list(v)) for k, v in pts.items()}
    for eid, (a, b) in enumerate([(1, 2), (2, 3), (3, 4), (1, 3)], start=1):
        dom.add_element(Frame2DEuler(eid, [n[a], n[b]], material=mat, A=0.02, I=3e-4))
    for nid in (1, 4):
        for d in ("ux", "uy", "rz"):
            n[nid].fix_dof(d, 0.0)
    dom.generate_equation_numbers()
    return dom, n


def load(dom, items):
    F = np.zeros(dom.total_dofs)
    for node, dof, value in items:
        F[node.dofs[dof]] += value
    return F


class TestModeloLineal(_Quiet):
    """Criterio 1."""

    def test_igual_que_un_lineal_con_todo(self):
        dom, n = frame()
        Fg = load(dom, [(n[2], "uy", -2e5), (n[3], "uy", -2e5)])
        Fh = load(dom, [(n[2], "ux", 5e4)])
        asm = Assembler(dom)
        base = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2),
                           F_applied=Fg)
        pert = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=Fh,
                           previous=base)
        self.assertTrue(pert.perturbation)
        dom2, n2 = frame()
        ref = solidum.run(dom2, F_applied=load(dom2, [(n2[2], "uy", -2e5), (n2[3], "uy", -2e5),
                                                     (n2[2], "ux", 5e4)]))
        scale = np.max(np.abs(ref.U))
        np.testing.assert_allclose(pert.U, ref.U, rtol=0, atol=1e-10 * scale)
        np.testing.assert_allclose(pert.R, ref.R, rtol=0, atol=1e-8 * np.max(np.abs(ref.R)))
        for eid, ef in ref.element_forces.items():
            for comp, val in ef.components.items():
                np.testing.assert_allclose(pert.element_forces[eid].components[comp], val,
                                           rtol=0, atol=1e-6 * max(1.0, np.max(np.abs(val))))


class TestPDelta(_Quiet):
    """Criterio 2."""

    def test_carga_lateral_sobre_columna_comprimida(self):
        dom, top, asm, base = axial_stage(0.5 * P_CR)
        H = 1.0e3
        F = np.zeros(dom.total_dofs)
        F[top.dofs["ux"]] = H
        pert = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=F,
                           previous=base)
        delta = pert.U[top.dofs["ux"]] - base.U[top.dofs["ux"]]
        self.assertAlmostEqual(delta / (H / k_lateral(0.5 * P_CR)), 1.0, delta=1e-3)
        # P-Δ: la compresión amplifica el desplazamiento de la columna sin
        # carga axial (≈ 1/(1 − P/P_cr) = 2).
        amplification = delta / (H * L ** 3 / (3 * E * I_S))
        self.assertGreater(amplification, 1.9)
        self.assertLess(amplification, 2.1)
        # Equilibrio global con las reacciones lineales.
        self.assertAlmostEqual(pert.reactions_by_node[1]["ux"] / -H, 1.0, delta=1e-9)
        self.assertAlmostEqual(pert.reactions_by_node[1]["uy"] / (0.5 * P_CR), 1.0, delta=1e-9)


class TestMaterialNoLineal(_Quiet):
    """Criterio 3."""

    def _base(self):
        dom, top = steel_cantilever()
        asm = Assembler(dom)
        F = np.zeros(dom.total_dofs)
        F[top.dofs["ux"]] = 1.0e5
        s = IndirectDisplacementSolver(asm, control=[(top.id, "ux", 1.0)], control_target=0.04,
                                       initial_dl=0.004, max_lambda=1e9, max_steps=200)
        base = solidum.run(dom, assembler=asm, solver=s, F_applied=F)
        return dom, top, asm, base

    def test_superposicion_y_estado_intacto(self):
        dom, top, asm, base = self._base()
        H1 = np.zeros(dom.total_dofs)
        H1[top.dofs["ux"]] = 2.0e4
        H2 = np.zeros(dom.total_dofs)
        H2[top.dofs["uy"]] = -3.0e4
        p1 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=H1, previous=base)
        p2 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=H2, previous=base)
        p12 = solidum.run(dom, assembler=asm, solver=LinearSolver(asm), F_applied=H1 + H2,
                          previous=base)
        scale = np.max(np.abs(p12.U - base.U))
        np.testing.assert_allclose(p12.U - base.U, (p1.U - base.U) + (p2.U - base.U),
                                   rtol=0, atol=1e-10 * scale)
        np.testing.assert_allclose(p12.R - base.R, (p1.R - base.R) + (p2.R - base.R),
                                   rtol=0, atol=1e-6)
        for eid in base.element_forces:
            for comp in ("N", "V", "M"):
                b = base.element_forces[eid].components[comp]
                np.testing.assert_allclose(
                    p12.element_forces[eid].components[comp] - b,
                    (p1.element_forces[eid].components[comp] - b)
                    + (p2.element_forces[eid].components[comp] - b), rtol=0, atol=1e-5)
        # Equilibrio global en x con las reacciones lineales.
        self.assertAlmostEqual(p12.reactions_by_node[1]["ux"],
                               -(base.F_applied[top.dofs["ux"]] + 2.0e4), delta=1e-4)
        # El estado no cambió: seguir empujando da lo mismo que sin ellas.
        dom2, top2, asm2, base2 = self._base()
        F = np.zeros(dom.total_dofs)
        F[top.dofs["ux"]] = 1.0e5
        push = lambda d, t, a, prev: solidum.run(d, assembler=a, solver=IndirectDisplacementSolver(
            a, control=[(t.id, "ux", 1.0)], control_target=0.06, initial_dl=0.004,
            max_lambda=1e9, max_steps=200), F_applied=F, previous=prev)
        np.testing.assert_allclose(push(dom, top, asm, base).U, push(dom2, top2, asm2, base2).U,
                                   rtol=0, atol=1e-12)


class TestNoSeContinua(_Quiet):
    """Criterio 4."""

    def test_guardas(self):
        dom, n = frame()
        asm = Assembler(dom)
        base = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                           F_applied=load(dom, [(n[2], "uy", -1e5)]))
        pert = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                           F_applied=load(dom, [(n[2], "ux", 1e4)]), previous=base)
        for call in (
            lambda: solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=1),
                                F_applied=load(dom, [(n[2], "ux", 1e4)]), previous=pert),
            lambda: solidum.run_modal(dom, assembler=asm, n_modes=1, previous=pert),
        ):
            with self.assertRaisesRegex(ValueError, "perturbación lineal"):
                call()

    def test_yaml(self):
        model = textwrap.dedent("""\
            nodes:
              - {id: 1, coords: [0.0, 0.0]}
              - {id: 2, coords: [0.0, 1.5]}
              - {id: 3, coords: [0.0, 3.0]}
            materials:
              - {id: 1, type: Elastoplastic1D, E: 2.0e11, sigma_y: 2.5e8, H: 2.0e9}
            sections:
              - id: 1
                type: FiberSection
                patches:
                  - {shape: rectangle, material: 1, y: [-0.15, 0.15], z: [-0.1, 0.1], ny: 16, nz: 1}
            elements:
              - {id: 1, type: Frame2DEuler, nodes: [1, 2], section: 1}
              - {id: 2, type: Frame2DEuler, nodes: [2, 3], section: 1}
            boundary_conditions_by_node:
              - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
            """)
        gravity = """\
              - name: gravedad
                loads:
                  point_loads:
                    - {node_id: 3, uy: -5.0e5}
                solver: {type: NonlinearSolver, num_steps: 2}
            """
        linear = """\
              - name: caso_viento
                loads:
                  point_loads:
                    - {node_id: 3, ux: 2.0e4}
                solver: {type: LinearSolver}
            """
        push = """\
              - name: empuje
                loads:
                  point_loads:
                    - {node_id: 3, ux: 1.0e5}
                solver: {type: NonlinearSolver, num_steps: 4}
            """
        with tempfile.TemporaryDirectory() as tmp:
            def run(stages):
                path = os.path.join(tmp, "m.yaml")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(model + "stages:\n" + "".join(
                        textwrap.indent(textwrap.dedent(st), "  ") for st in stages))
                return solidum.run_yaml(path)
            with_lin = run([gravity, linear, push])
            without = run([gravity, push])
        self.assertTrue(with_lin["caso_viento"].perturbation)
        np.testing.assert_allclose(with_lin["empuje"].U, without["empuje"].U, rtol=0, atol=1e-12)


class TestGiroDeLaCuerda(_Quiet):
    """Criterio 5 (decisión del usuario del 2026-11-28, spec Frame2DEulerCorot
    §11): en los elementos corrotacionales, las fuerzas internas de una
    perturbación son la linealización de las que reporta el análisis no
    lineal, que las proyecta sobre la cuerda corriente: la proyección con los
    ejes del estado base más el giro de esos ejes sobre las fuerzas netas del
    estado base."""

    def _corrotacionales(self):
        from solidum.elements.cable import Cable2DCorot, Cable3DCorot
        from solidum.elements.frame import Frame2DEulerCorot
        from solidum.elements.truss import Truss2DCorot, Truss3DCorot
        mat = Elastic1D(E=E)
        X2, X3 = [[0.3, -0.2], [2.9, 1.4]], [[0.3, -0.2, 0.5], [2.9, 1.4, -0.7]]
        casos = {"Frame2DEulerCorot": (X2, lambda n: Frame2DEulerCorot(1, n, mat, A=0.013, I=2.1e-5)),
                 "Truss2DCorot": (X2, lambda n: Truss2DCorot(1, n, mat, A=3e-5)),
                 "Truss3DCorot": (X3, lambda n: Truss3DCorot(1, n, mat, A=3e-5)),
                 "Cable2DCorot": (X2, lambda n: Cable2DCorot(1, n, mat, A=3e-5)),
                 "Cable3DCorot": (X3, lambda n: Cable3DCorot(1, n, mat, A=3e-5))}
        for name, (X, make) in casos.items():
            dom = Domain()
            el = make([dom.add_node(k + 1, x) for k, x in enumerate(X)])
            dom.add_element(el)
            dom.generate_equation_numbers()
            yield name, dom, el

    def test_es_la_derivada_de_la_proyeccion_con_las_fuerzas_fijas(self):
        """``internal_forces_axes_rate`` frente a diferencias centradas de
        ``internal_forces_from_nodal`` en ``U ± h·ΔU`` con las mismas fuerzas
        nodales; lo que no devuelve (los momentos) no depende de los ejes."""
        rng = np.random.default_rng(7)
        for name, dom, el in self._corrotacionales():
            with self.subTest(name):
                n, k = dom.total_dofs, len(el.get_global_dof_indices())
                U, dU = 0.05 * rng.standard_normal(n), 0.02 * rng.standard_normal(n)
                F, f_eq = 100.0 * rng.standard_normal(k), 30.0 * rng.standard_normal(k)
                rate = el.internal_forces_axes_rate(F, U, el.get_local_displacements(dU), f_eq)
                h = 1e-6
                plus = el.internal_forces_from_nodal(F, U + h * dU, f_eq).components
                minus = el.internal_forces_from_nodal(F, U - h * dU, f_eq).components
                for c, value in plus.items():
                    fd = (value - minus[c]) / (2.0 * h)
                    got = rate[c] if c in rate else np.zeros(2)
                    np.testing.assert_allclose(got, fd, rtol=1e-6,
                                               atol=1e-8 * np.max(np.abs(F)), err_msg=c)

    def test_los_elementos_lineales_no_giran(self):
        from solidum.elements.truss import Truss2D, Truss3D
        mat = Elastic1D(E=E)
        for cls, X, kw in ((Frame2DEuler, [[0.0, 0.0], [3.0, 1.0]], dict(A=0.02, I=3e-4)),
                           (Truss2D, [[0.0, 0.0], [3.0, 1.0]], dict(A=0.02)),
                           (Truss3D, [[0.0, 0.0, 0.0], [3.0, 1.0, 2.0]], dict(A=0.02))):
            with self.subTest(cls.__name__):
                dom = Domain()
                el = cls(1, [dom.add_node(k + 1, x) for k, x in enumerate(X)], mat, **kw)
                dom.add_element(el)
                dom.generate_equation_numbers()
                k = len(el.get_global_dof_indices())
                self.assertIsNone(el.internal_forces_axes_rate(
                    np.ones(k), np.zeros(dom.total_dofs), np.ones(k)))

    def test_cable_pesado_n_de_segundo_orden(self):
        """Cable en V colgado con peso propio, que el cable pasa a los nodos
        (carga transversal a cada tramo), y una carga lateral de perturbación
        ``ε·H``: N de la perturbación frente a la del análisis no lineal del
        elemento en ``u_b + ΔU_ε``, error O(ε²). Con los ejes del estado base
        era O(ε): ``Δe·F⊥,b`` con ``F⊥,b`` el peso que el tramo pasa al nodo."""
        from solidum.elements.cable import Cable2DCorot
        errores = []
        for eps in (0.4, 0.2, 0.1):
            dom = Domain()
            mat = Elastic1D(E=E, density=7.85e5)
            n = [dom.add_node(k + 1, x) for k, x in enumerate([[0.0, 0.0], [2.0, -1.1], [4.3, 0.0]])]
            els = [Cable2DCorot(1, [n[0], n[1]], mat, A=1e-4), Cable2DCorot(2, [n[1], n[2]], mat, A=1e-4)]
            for el in els:
                dom.add_element(el)
            for k in (0, 2):
                n[k].fix_dof("ux", 0.0)
                n[k].fix_dof("uy", 0.0)
            dom.generate_equation_numbers()
            asm = Assembler(dom)
            F_b = asm.assemble_self_weight(np.array([0.0, -9.81])) + load(dom, [(n[1], "uy", -500.0)])
            base = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                               F_applied=F_b)
            pert = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                               F_applied=load(dom, [(n[1], "ux", eps * 800.0)]), previous=base)
            # Con la base de la perturbación instalada, internal_forces es la del
            # modelo linealizado (ADR 0048, paso B): la del elemento no lineal se
            # lee tras retirarla.
            asm.begin_analysis(None, by="la comparación con el elemento no lineal")
            err = 0.0
            for el in els:
                N = pert.element_forces[el.id].components["N"]
                N_nl = el.internal_forces(pert.U, equivalent_load=pert.equivalent_loads.get(el.id))
                scale = np.max(np.abs(base.element_forces[el.id].components["N"]))
                err = max(err, np.max(np.abs(N - N_nl.components["N"])) / scale)
            errores.append(err)
        orden = np.log2(np.array(errores[:-1]) / np.array(errores[1:]))
        self.assertTrue(np.all(orden > 1.8), (errores, orden))


if __name__ == "__main__":
    unittest.main()
