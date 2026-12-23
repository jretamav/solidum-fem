"""Parámetros mínimos del bloque ``solver`` del YAML de cada solver
registrado: una sola tabla para los barridos que recorren todos los solvers
(la presión seguidora, ``tests/test_follower_pressure_yaml.py``; el contrato
de construcción, ``tests/test_solver_construction_contract.py``; revisión
del plan del paso 4 del ADR 0049, K4). ``TIP`` es el nodo de control del
modelo de cada prueba. Las pruebas de cobertura exigen una entrada por solver
(y por opción de rigidez fija); un solver nuevo, del programa principal o de
un módulo de usuario, se añade aquí.
"""

#: Solvers del programa principal (y sus opciones de rigidez fija).
PARAMS = {
    "LinearSolver": "{type: LinearSolver}",
    "NonlinearSolver": "{type: NonlinearSolver, num_steps: 2}",
    "ArcLengthSolver": "{type: ArcLengthSolver, max_lambda: 1.0, initial_dlambda: 0.5, "
                       "max_steps: 50}",
    "IndirectDisplacementSolver": "{type: IndirectDisplacementSolver, control: [{node: TIP, "
                                  "dof: uy, coef: -1.0}], initial_dlambda: 0.5, max_lambda: 1.0, "
                                  "max_steps: 50}",
    "ModalSolver": "{type: ModalSolver, n_modes: 2}",
    "ResponseSpectrumSolver": "{type: ResponseSpectrumSolver, n_modes: 2, direction: {dof_name: "
                              "uy}, spectrum: {type: tabulated, kind: Sa, periods: [0.1, 1.0, "
                              "10.0], values: [1.0, 1.0, 1.0]}}",
    "HarmonicSolver": "{type: HarmonicSolver, omega_min: 1.0, omega_max: 2.0, n_omega: 2}",
    "NewmarkSolver": "{type: NewmarkSolver, t_end: 0.02, dt: 0.01}",
    "HHTSolver": "{type: HHTSolver, t_end: 0.02, dt: 0.01}",
    "NewtonNewmarkSolver": "{type: NewtonNewmarkSolver, t_end: 0.02, dt: 0.01}",
    "NewtonHHTSolver": "{type: NewtonHHTSolver, t_end: 0.02, dt: 0.01}",
    "CentralDifferenceSolver": "{type: CentralDifferenceSolver, t_end: 2.0e-4, dt: 1.0e-4}",
    "CentralDifferenceSolver[nonlinear]": "{type: CentralDifferenceSolver, t_end: 2.0e-4, "
                                          "dt: 1.0e-4, nonlinear: true}",
    "ThetaMethodSolver": "{type: ThetaMethodSolver, n_steps: 2, dt: 0.01, T_initial: 0.0}",
}

#: Solvers de los módulos de usuario, por módulo.
PARAMS_MODULOS = {
    "dissipation_control": {
        "DissipationArcLengthSolver": "{type: DissipationArcLengthSolver, initial_tau: 1.0e-3, "
                                      "max_steps: 5}",
    },
}
