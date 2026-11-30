"""Monitor de estabilidad en el arco por disipación (ADR 0045).

``DissipationArcLengthSolver`` reescribe ``solve`` entero; el monitor le llega
por el corrector y por ``releases_corrector``, sin código propio del módulo
salvo la nota de su línea INFO (``stability_note``) y el parámetro
``small_strain_limit``. Barra con daño 1D más allá del pico: con la carga
muerta al λ del paso, la reducida (1×1) es negativa en la rama descendente;
el pico es un punto límite (λ invierte su sentido), no una bifurcación.
"""
from __future__ import annotations

import logging
import os
import sys
import unittest

import numpy as np

_TESTS = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, _TESTS)

import solidum  # noqa: E402
from solidum.math.convergence import ConvergenceCriterion  # noqa: E402
from solidum.core.domain import Domain  # noqa: E402
from solidum.elements.truss import Truss2D  # noqa: E402
from solidum.materials.damage_1d import IsotropicDamage1D  # noqa: E402
from solidum.math.assembly import Assembler  # noqa: E402

solidum.load_user_module("dissipation_control")
from solidum.user.dissipation_control import DissipationArcLengthSolver  # noqa: E402

from test_stability_monitor import captured, infos_of, warnings_of  # noqa: E402


class TestMonitorEnElArcoPorDisipacion(unittest.TestCase):

    def test_conteo_por_paso_sin_aviso_en_el_punto_limite(self):
        dom = Domain()
        n1 = dom.add_node(1, [0.0, 0.0]); n2 = dom.add_node(2, [1.0, 0.0])
        dom.add_element(Truss2D(1, [n1, n2], IsotropicDamage1D(E=1.0e5, kappa_0=1.0e-3,
                                                                alpha=500.0), A=1.0))
        n1.fix_dof('ux', 0.0); n1.fix_dof('uy', 0.0); n2.fix_dof('uy', 0.0)
        dom.generate_equation_numbers(verbose=False)
        F = np.zeros(dom.total_dofs)
        F[n2.dofs['ux']] = 200.0
        solver = DissipationArcLengthSolver(
            Assembler(dom), convergence=ConvergenceCriterion(rtol_force=1e-6, rtol_disp=1e-6),
            max_lambda=1.0, initial_dl=1.0e-4, max_steps=60, max_iter=30, initial_tau=1.0e-5,
            linear_algebra="lu")
        with captured() as rec:
            solver.solve(F)
        st = solver.stability
        self.assertIsNotNone(st)
        self.assertTrue(st.evaluated)
        self.assertEqual(len(st.load_factors), solver.steps_done)
        conteos = st.negative_eigenvalues
        self.assertEqual(conteos[0], 0)
        self.assertIn(1, conteos)
        # El pico es un punto límite: λ cambia de sentido; ningún aviso.
        self.assertEqual([m for m in warnings_of(rec) if "autovalores" in m], [])
        pasos = [m for m in infos_of(rec) if m.startswith("[PASO")]
        self.assertTrue(pasos and all("autovalores negativos de K_T: " in m for m in pasos))

    def test_umbral_invalido(self):
        dom = Domain()
        n1 = dom.add_node(1, [0.0, 0.0]); n2 = dom.add_node(2, [1.0, 0.0])
        dom.add_element(Truss2D(1, [n1, n2], IsotropicDamage1D(E=1.0e5, kappa_0=1.0e-3,
                                                                alpha=500.0), A=1.0))
        dom.generate_equation_numbers(verbose=False)
        with self.assertRaises(ValueError):
            DissipationArcLengthSolver(Assembler(dom), initial_tau=1.0e-5,
                                       small_strain_limit=-1.0)


if __name__ == "__main__":
    unittest.main()
