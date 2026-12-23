# solidum_fem/solidum/math/solvers/perturbation.py
"""Perturbación lineal estática sobre el estado de una etapa (ADR 0031).

Un ``LinearSolver`` que continúa una etapa (``solidum.run(..., previous=…)``,
o una etapa ``stages`` del YAML) no avanza el estado: calcula la respuesta
lineal a las cargas nuevas con la rigidez tangente del estado de la etapa
(decisión del usuario del 2026-11-09),

    K_t(u_b)·ΔU = ΔF,        U = u_b + ΔU,

con los valores impuestos que cambien respecto de la etapa (``Δg``). Las
reacciones y las fuerzas internas son lineales en ``ΔU``: las del estado base
más ``K_t·ΔU`` y, en los elementos corrotacionales, el giro de la cuerda
(la linealización de lo que reporta el análisis no lineal). El estado interno de los elementos no cambia, así que varios
casos lineales sobre la misma etapa son superponibles y la etapa siguiente
continúa la etapa base. Es el caso de carga lineal sobre el estado P-Δ de
ETABS y SAP2000 y el paso de perturbación lineal de Abaqus.
"""
from __future__ import annotations

import numpy as np

from solidum.core.linearization import evaluate_without_trace, taylor_element_forces
from solidum.core.load_vector import as_load_vector, equivalent_loads_of, is_follower_load
from solidum.math.linalg import StiffnessProperties, select_solver
from solidum.math.solvers._shared import (
    LINEARIZES,
    _log,
    applied_load,
    domain_is_symmetric,
    follower_new_load_error,
    UnsupportedStageError,
)
from solidum.math.solvers.model_checks import ensure_no_unilateral_interfaces
from solidum.math.solvers.stages import make_stage


def _tangent_and_force(elem, u_e: np.ndarray, linearized: bool = False):
    """``(K_e, f_e)`` del elemento en ``u_e`` sin dejar huella en su estado
    trial: es la evaluación de un estado ya comprometido, no un iterado. Con
    ``linearized`` (la base es la del estado virgen en ``u = 0``), la
    linealización del elemento (spec Quad4TL Q4; ADR 0048). La misma
    evaluación sin huella que el desarrollo de Taylor
    (``evaluate_without_trace``)."""
    evaluate = elem.linearized_response if linearized else elem.compute_element_state
    return evaluate_without_trace(elem, u_e, evaluate)


def linear_perturbation(domain, assembler, solver, F_applied, previous):
    """``SolveResult`` de la perturbación lineal de ``F_applied`` sobre el
    estado de ``previous`` (ver el docstring del módulo).

    La rigidez y la fuerza interna del estado de la etapa salen de la base de
    linealización (regla de la base única, ADR 0048 punto 1): sobre un
    estático lineal, su misma base (``K_b`` en ``u = 0``, así que lineal(F₁) +
    perturbación(F₂) es lineal(F₁ + F₂)); sobre una etapa no lineal, la
    captura en sus desplazamientos con el estado confirmado. En incrementos,
    ``K_b·ΔU = ΔF``, como antes (ADR 0048 punto 9)."""
    from solidum.math.solvers.linearization import start_analysis
    from solidum.results import build_solve_result

    name = type(solver).__name__
    # El contacto requiere un análisis no lineal (ADR 0043): también sobre el
    # estado de una etapa.
    ensure_no_unilateral_interfaces(domain, name, "static")
    # Presión seguidora nueva sobre una etapa no lineal: f(u_b) sobre la cara
    # deformada de la base, con K_load (ADR 0047, punto 7): es el paso 4. Se
    # rechaza antes de tocar la base (revisión del plan del paso 2, P10).
    if is_follower_load(F_applied) and getattr(previous, "linearization", None) is None:
        raise follower_new_load_error(name)
    stage = make_stage(assembler, previous.U, previous.F_applied, name)
    u_b = stage.U0
    base = start_analysis(solver, assembler, previous, kind="static")
    if base is None:
        # Un modelo sólo térmico no tiene base mecánica (antes, AttributeError).
        raise thermal_perturbation_error(name)
    linearized = base.virgin
    K_t = base.K
    # F_int en el estado de la etapa, del modelo linealizado (exacta).
    F_int_b = base.internal_forces_at(u_b)
    # Con la base virgen (continúa un estático lineal), la presión seguidora
    # actúa como muerta, f(0) (ADR 0047, punto 7).
    dF = np.asarray(applied_load(F_applied, None, assembler, LINEARIZES),
                    dtype=float).reshape(-1)

    # Δg: los valores impuestos del modelo menos los del estado base.
    K_red, F_red, T, dg = assembler.reduce(K_t, dF, g_start=stage.g_start)
    props = StiffnessProperties(
        is_symmetric=domain_is_symmetric(domain), is_positive_definite=False,
        size=K_red.shape[0], near_nullspace=assembler.near_nullspace)
    lin = select_solver(props, override=getattr(solver, "linear_algebra", "auto"))
    du_red = lin.solve(K_red.tocsr(), F_red)
    dU = assembler.expand(du_red, T, dg)
    U = u_b + dU
    _log.info(f"{name}: perturbación lineal sobre el estado de la etapa anterior "
              f"(ADR 0031), rigidez tangente; el estado no cambia.")

    # Cargas: la constante de la etapa (con sus cargas equivalentes) más la nueva.
    F_constant = as_load_vector(previous.F_applied, previous.equivalent_loads)
    F_new = (F_applied if is_follower_load(F_applied) or equivalent_loads_of(F_applied) is not None
             else as_load_vector(dF, {}))
    F_total = F_constant + F_new
    carried = equivalent_loads_of(F_total)
    eq_loads = {} if carried is None else carried.as_dict()

    # Fuerzas lineales: las del estado base más K_t·ΔU. Las fuerzas internas,
    # la linealización de las del análisis no lineal: proyección con los ejes
    # de u_b más el giro de esos ejes sobre las fuerzas netas del estado base
    # (spec Frame2DEulerCorot §11, decisión del usuario del 2026-11-28). Sobre
    # la base en u = 0 de un estático lineal la cinemática es la linealizada y
    # los ejes no giran (spec Quad4TL Q4): sin ese término, para que
    # lineal(F₁) + perturbación(F₂) sea lineal(F₁ + F₂) también en las fuerzas
    # internas (verificación del teórico del 2026-12-14, hallazgo 1: V de un
    # marco corrotacional 2339 N frente a 2000 N, *medido*).
    F_int_lin = F_int_b + K_t @ dU
    # Las cargas equivalentes de la base, las de la etapa (las guarda la base
    # al capturarla; ADR 0048, paso B).
    base_eq = base.equivalent_loads
    element_forces = {}
    for elem_id, elem in domain.elements.items():
        if not _defines_from_nodal(elem):
            continue
        idx = elem.get_global_dof_indices()
        K_e, f_e = _tangent_and_force(elem, u_b[idx], linearized)
        ef = taylor_element_forces(elem, K_e, f_e, u_b, dU[idx], eq_loads.get(elem_id),
                                   base_eq.get(elem_id), rotate_axes=base.rotates_axes)
        if ef is None:
            continue
        element_forces[elem_id] = ef

    return build_solve_result(
        domain, assembler, U, F_total,
        applied_forces=applied_load(F_total, U, assembler, LINEARIZES),
        F_constant=F_constant, equivalent_loads=eq_loads,
        F_int=F_int_lin, element_forces=element_forces, perturbation=True,
        perturbation_base=previous, condition_estimate=None, linearization=base,
    )


def thermal_perturbation_error(where: str) -> UnsupportedStageError:
    """Error de una perturbación estática sobre una etapa de un modelo sólo
    térmico (revisión del plan del paso C del ADR 0048, hallazgo 12): la
    perturbación lineal (ADR 0031) es del estado mecánico. Texto de hechos,
    sin recomendar qué hacer: qué deben hacer las etapas estacionarias
    térmicas lo decidirá el usuario."""
    return UnsupportedStageError(
        f"{where}: un análisis estático de rigidez fija sobre una etapa es una perturbación "
        f"lineal del estado mecánico de esa etapa (ADR 0031), y el modelo sólo tiene "
        f"elementos térmicos: la perturbación de un estado térmico no está definida.")


def _defines_from_nodal(elem) -> bool:
    """``True`` si la clase del elemento redefine la conversión de fuerzas
    nodales a fuerzas internas (los elementos estructurales 1D)."""
    from solidum.core.element import Element
    return type(elem).internal_forces_from_nodal is not Element.internal_forces_from_nodal
