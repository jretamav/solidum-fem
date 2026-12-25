"""Entrypoints públicos de Solidum FEM (ADR 0002).

Encapsulan el pipeline completo ``Assembler → solver.solve → SolveResult`` para
consumidores externos (GUIs, scripts). Retornan ``SolveResult`` inmutable y lo
cachean en ``domain.last_result``.

- :func:`run`: recibe un ``Domain`` ya construido (y opcionalmente solver y
  cargas) y resuelve. Es la vía para modelos construidos programáticamente.
- :func:`run_modal`: análoga para análisis modal (ADR 0009). Devuelve
  :class:`ModalResult` en vez de :class:`SolveResult` — son análisis de
  naturaleza distinta y no se comparte el pipeline.
- :func:`run_thermal_transient`: análoga para conducción de calor transitoria
  (Etapa 8). Devuelve :class:`ThermalTransientResult`; pipeline propio porque
  la ecuación es de primer orden y no comparte semántica con el transitorio
  dinámico.
- :func:`run_yaml`: parsea un archivo YAML, arma el modelo y despacha a
  :func:`run` o :func:`run_modal` según el ``type`` de solver declarado.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from solidum.core.domain import Domain
from solidum.core.errors import InvalidParameterError, ModelInputError
from solidum.core.load_vector import LoadVector, as_load_vector, is_load
from solidum.core.nonfinite import NonFiniteError, raise_if_nonfinite
from solidum.core.solver import ANALYSIS_KINDS, analysis_kind, raise_model_problems
from solidum.math.assembly import Assembler
from solidum.math.solvers._shared import (applied_load, fixed_stiffness, follower_mode,
                                           reject_follower_loads, reject_perturbation,
                                           result_kind, stage_continuation_problem, stage_place,
                                           stage_support_problem, static_perturbation,
                                           warn_follower_after_linear, UnsupportedStageError)
from solidum.math.solvers import (  # noqa: F401 — NewmarkSolver default de run_transient
    HarmonicSolver,
    LinearSolver,
    ModalSolver,
    NewmarkSolver,
    ResponseSpectrumSolver,
    ThetaMethodSolver,
)
from solidum.logging import get_logger
from solidum.results import (
    HarmonicResult,
    ModalResult,
    ResponseSpectrumResult,
    SolveResult,
    StagedResult,
    ThermalTransientResult,
    TransientResult,
    build_solve_result,
    legacy_equivalent_loads,
)

_log = get_logger("solidum.entry")


def _plain_variable_equivalent_loads(assembler, previous) -> dict:
    """Cargas equivalentes de una carga aplicada que es un ``np.ndarray``
    simple (no las lleva, ADR 0027): las del registro heredado del
    ensamblador, sin escalar. En una etapa, sólo si la carga de cuerpo
    registrada se ensambló después de la etapa anterior; si no, es de aquélla
    y ya está en la carga constante."""
    if previous is not None and (getattr(assembler, "equivalent_loads_version", None)
                                 == previous._equivalent_loads_version):
        return {}
    return legacy_equivalent_loads(assembler, 1.0)

StepCallback = Callable[[int, np.ndarray, float], None]


# Valores válidos para el atributo declarativo PIPELINE_KIND de los solvers:
# los de la tabla única de los tipos de análisis. Cualquier solver con un
# valor fuera de este conjunto será rechazado en ``run_yaml`` con ValueError
# (regla C del ADR 0009 + fail-fast del proyecto).
_KNOWN_PIPELINE_KINDS = frozenset(ANALYSIS_KINDS)


def _invoke_solve(solver: Any, F_applied: np.ndarray,
                   step_callback: StepCallback | None,
                   stage_kwargs: dict | None = None) -> np.ndarray:
    """Llama ``solver.solve`` pasando ``step_callback`` solo si el solver lo acepta.

    ``LinearSolver.solve`` no lo admite; los no-lineales sí. Detectar por firma
    en tiempo de llamada evita forzar el callback donde no aplica. Los datos
    de una etapa (``u0``, ``constant_load``, ADR 0026) se pasan sólo a un
    solver que los admite; si no, es un error.
    """
    if stage_kwargs:
        problem = stage_support_problem(type(solver))
        if problem is not None:
            raise UnsupportedStageError(problem)
        if step_callback is None:
            return solver.solve(F_applied, **stage_kwargs)
        return solver.solve(F_applied, step_callback=step_callback, **stage_kwargs)
    if step_callback is None:
        return solver.solve(F_applied)
    # Por firma, no por ``except TypeError``: un TypeError genuino dentro del
    # solve se enmascaraba y el análisis se ejecutaba dos veces (la segunda
    # sobre elementos ya comiteados por la primera).
    params = inspect.signature(solver.solve).parameters
    accepts = 'step_callback' in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts:
        return solver.solve(F_applied, step_callback=step_callback)
    return solver.solve(F_applied)


def run(
    domain: Domain,
    *,
    assembler: Assembler | None = None,
    solver: Any | None = None,
    F_applied: np.ndarray | None = None,
    step_callback: StepCallback | None = None,
    previous: SolveResult | None = None,
) -> SolveResult:
    """Ejecuta el pipeline completo y retorna el resultado agregado.

    Con ``previous`` (el resultado de la etapa anterior) el análisis es una
    **etapa** que continúa aquella (ADR 0026): parte de sus desplazamientos,
    mantiene constante su carga aplicada (con sus cargas distribuidas) y hace
    crecer ``F_applied`` con λ desde 0. Use el mismo ``assembler``: guarda el
    estado interno de los elementos. El resultado separa la carga constante
    (``F_constant``) de la que creció (``F_variable``).

    Parameters
    ----------
    domain
        Dominio con nodos, elementos y BCs ya configurados. Si ``total_dofs==0``
        se invoca ``generate_equation_numbers`` automáticamente.
    assembler
        Assembler opcional. Si es ``None`` se construye uno nuevo sobre ``domain``.
    solver
        Instancia de solver ya vinculada al assembler. Si es ``None`` se usa un
        ``LinearSolver`` por defecto.
    F_applied
        Vector global ``(n_dof,)`` de cargas aplicadas. Si es ``None`` se usa
        ceros (útil para problemas controlados por desplazamientos).
    step_callback
        Callback opcional ``(step, U, load_factor) -> None`` para solvers
        incrementales. Se ignora en solvers que no lo admiten.

    Returns
    -------
    SolveResult
        Resultado inmutable. También queda en ``domain.last_result``.
    """
    if domain.total_dofs == 0:
        domain.generate_equation_numbers()
    if assembler is None:
        assembler = Assembler(domain)
    if solver is None:
        solver = LinearSolver(assembler)
    if F_applied is None:
        F_applied = np.zeros(domain.total_dofs)

    if previous is not None:
        reject_perturbation(previous, "run")
    # Presión seguidora en un solver que no la admite (ADR 0047, punto 6):
    # antes de tocar nada, para todo solver estático llamado por ``run``.
    reject_follower_loads(solver, F_applied,
                          None if previous is None else previous.F_applied)
    # Lo que el solver comprueba con el modelo (ADR 0049, paso 5b): la
    # misma función que la lectura del YAML.
    raise_model_problems(solver, domain, previous)
    if static_perturbation(solver, previous is not None):
        # Perturbación lineal sobre el estado de la etapa (ADR 0031): no lo
        # cambia ni comitea; reacciones y fuerzas internas lineales.
        from solidum.math.solvers.perturbation import linear_perturbation
        result = linear_perturbation(domain, assembler, solver, F_applied, previous)
        return _deliver(domain, result)

    stage_kwargs = None
    mode = follower_mode(solver)
    if previous is not None:
        stage_kwargs = {"u0": previous.U, "constant_load": previous.F_applied}
        warn_follower_after_linear(previous, mode, type(solver).__name__)
    U = _invoke_solve(solver, F_applied, step_callback, stage_kwargs)

    # Metadatos que el solver expone tras resolver (ADR 0002). Un solver sin
    # ellos (LinearSolver) es un paso único convergido con λ = 1:
    # - ``lambda_final``: factor de carga alcanzado. El arc-length puede
    #   detenerse antes de ``max_lambda`` (o terminar en ``max_lambda ≠ 1``),
    #   y las cargas que realmente ve el sistema son ``λ_final · F_applied``;
    #   con ellas las reacciones ``R = F_int − F`` son coherentes.
    # - ``completed`` → ``converged`` (llegó a ``max_lambda`` o al objetivo de
    #   la magnitud controlada; ``reached_max_lambda`` en un solver sin él);
    #   ``termination`` → ``termination`` (ADR 0025); ``steps_done`` →
    #   ``num_steps``.
    lambda_final = float(getattr(solver, "lambda_final", 1.0))
    completed = getattr(solver, "completed", None)
    if completed is None:
        completed = getattr(solver, "reached_max_lambda", True)
    # Las cargas llevan sus cargas equivalentes por elemento (``LoadVector``,
    # ADR 0027) y la aritmética las combina: ``F_total`` lleva las de la
    # carga constante con factor 1 y las de la que crece con λ.
    F_variable = F_applied
    if not is_load(F_variable):
        F_variable = as_load_vector(F_variable, _plain_variable_equivalent_loads(
            assembler, previous))
    F_total = F_variable * lambda_final
    F_constant = None
    equivalent_loads = None
    if previous is not None:
        # Etapa (ADR 0026): carga constante = la aplicada en la anterior.
        F_constant = as_load_vector(previous.F_applied, previous.equivalent_loads)
        F_total = F_constant + F_total
    # Un análisis de rigidez fija (``FIXED_STIFFNESS``: el lineal) es la
    # linealización completa del modelo en su base (spec Quad4TL Q4 y Q16,
    # ADR 0048): la evaluación en U con la base instalada es la del modelo
    # linealizado, y no confirma variables internas. El commit de salida
    # escribe sólo sus esfuerzos en el registro de esfuerzos confirmados (ADR
    # 0048 punto 7): las fuerzas internas del resultado y la salida los leen.
    F_int = None
    linear = fixed_stiffness(solver)
    if linear:
        F_int = assembler.internal_forces_at(U, linearized=True)
        assembler.commit_output_stresses()
    result = build_solve_result(
        domain, assembler, U, F_total,
        # La carga que aplicó el análisis (ADR 0047, punto 8): con presión
        # seguidora, en U si la sigue y sobre la geometría inicial si es lineal.
        applied_forces=applied_load(F_total, U, assembler, mode),
        F_int=F_int,
        converged=bool(completed),
        num_steps=int(getattr(solver, "steps_done", 1)),
        load_factor=lambda_final,
        # Capa 4 del ADR 0019: el LinearSolver estima el condicionamiento.
        condition_estimate=getattr(solver, "condition_estimate", None),
        termination=getattr(solver, "termination", None),
        F_constant=F_constant,
        equivalent_loads=equivalent_loads,
        # Estabilidad y rango por paso (ADR 0045), como ``termination``.
        stability=getattr(solver, "stability", None),
        linearization=getattr(solver, "linearization", None) if linear else None,
    )
    # El estado final de un análisis estático es, por definición, convergido:
    # tras ``build_solve_result`` el estado trial es coherente con ``U`` —o
    # acaba de ensamblarse en ``U`` o, si ``U`` es el paso confirmado, no ha
    # cambiado desde el commit (ADR 0040)— y aquí se promueve a committed.
    # Para los solvers incrementales es un no-op en valor (ya comitearon al
    # converger el último paso). El análisis de rigidez fija no confirma
    # variables internas (ADR 0048 punto 7): su commit de salida va arriba.
    if not linear:
        assembler.commit_all_states()
    return _deliver(domain, result)


def _deliver(domain, result):
    """El resultado de un análisis, comprobado y guardado en
    ``domain.last_result``: la única salida de los ``run*`` (revisión del plan
    del paso 6 del ADR 0049, Z3). Un valor no finito que no es una convención
    del resultado detiene el análisis (:class:`NonFiniteResultError`, ADR 0049
    punto 12): antes terminaba como completado con reacciones o frecuencias
    infinitas."""
    raise_if_nonfinite(result, domain)
    domain.last_result = result
    return result


def _require_stage_assembler(previous, assembler_given: bool, where: str) -> None:
    """Un análisis sobre el estado de una etapa necesita el ensamblador de esa
    etapa: guarda el estado interno de los elementos (ADR 0026, 0031)."""
    if not assembler_given:
        raise ValueError(  # clase C: mal uso del API de guion; las etapas del YAML pasan siempre su ensamblador
            f"{where}: con 'previous' pase también el 'assembler' de la etapa "
            f"anterior; guarda el estado interno de los elementos y uno nuevo "
            f"partiría del estado virgen.")


def run_modal(
    domain: Domain,
    *,
    assembler: Assembler | None = None,
    solver: ModalSolver | None = None,
    n_modes: int | None = None,
    previous: SolveResult | TransientResult | None = None,
) -> ModalResult:
    """Ejecuta un análisis modal y retorna el resultado.

    Parameters
    ----------
    domain
        Dominio con nodos, elementos y BCs ya configurados. Si
        ``total_dofs == 0`` se invoca ``generate_equation_numbers``
        automáticamente.
    assembler
        Assembler opcional. Si es ``None`` se construye sobre ``domain``.
    solver
        Instancia de ``ModalSolver`` ya vinculada al assembler. Si es
        ``None`` se construye con ``ModalSolver(assembler, n_modes=n_modes)``
        y los demás parámetros por defecto.
    n_modes
        Número de modos a calcular cuando ``solver is None``. Requerido en
        ese caso; ignorado si ``solver`` se pasa explícitamente.
    previous
        Etapa de la que continúa (ADR 0031): el análisis linealiza alrededor
        de su estado final con la rigidez tangente (P-Δ, daño), sin
        cambiarlo. Requiere el ``assembler`` de esa etapa, que guarda el
        estado interno de los elementos.

    Returns
    -------
    ModalResult
        Resultado inmutable. Queda también en ``domain.last_result``.
    """
    # El solver dado trae su ensamblador.
    assembler_given = assembler is not None or solver is not None
    if domain.total_dofs == 0:
        domain.generate_equation_numbers()
    if assembler is None:
        assembler = Assembler(domain)
    if solver is None:
        if n_modes is None:
            raise ValueError(  # clase C: mal uso del API de guion (el lector construye el solver)
                "run_modal: pasar `solver` o `n_modes` (no ambos None)."
            )
        solver = ModalSolver(assembler, n_modes=n_modes)

    # La red al calcular de lo que el solver comprueba con el modelo (ADR
    # 0049, paso 5b), con sus datos tal como se construyó (antes de
    # continue_from, que los sustituye por el estado anterior): la misma
    # función y el mismo contexto que la lectura del YAML.
    raise_model_problems(solver, domain, previous)
    if previous is not None:
        _require_stage_assembler(previous, assembler_given, 'run_modal')
        solver.continue_from(previous)
    result = solver.solve()
    return _deliver(domain, result)


def run_transient(
    domain: Domain,
    *,
    assembler: Assembler | None = None,
    solver: Any | None = None,
    t_end: float | None = None,
    dt: float | None = None,
    previous: SolveResult | TransientResult | None = None,
    step_callback: StepCallback | None = None,
    **solver_kwargs,
) -> TransientResult:
    """Ejecuta un análisis dinámico transitorio y retorna el resultado.

    Acepta cualquier solver con ``PIPELINE_KIND="transient"`` y firma
    ``solve() -> TransientResult`` (NewmarkSolver, NewtonNewmarkSolver,
    HHTSolver, NewtonHHTSolver, CentralDifferenceSolver). Si ``solver is
    None`` construye un ``NewmarkSolver`` con los kwargs siguientes.

    Parameters
    ----------
    domain
        Dominio con nodos, elementos y BCs ya configurados.
    assembler
        Assembler opcional. Si es ``None`` se construye sobre ``domain``.
    solver
        Instancia de solver transitorio ya vinculada al assembler.
    t_end, dt
        Tiempo final y paso temporal. Requeridos cuando ``solver is None``.
    previous
        Análisis del que continúa (ADR 0029): un estático (``SolveResult``,
        p. ej. la gravedad; parte en reposo de sus desplazamientos y su carga
        se mantiene constante) o un transitorio (parte de su estado final en
        su instante final; ``t_end`` es entonces el instante final absoluto).
        Use el mismo ``assembler``: guarda el estado interno de los elementos.
        Un integrador lineal que continúa un análisis no lineal integra la
        linealización del modelo en su estado final y no lo cambia (una
        perturbación en el tiempo, ``result.perturbation``; ADR 0048): sólo
        otro integrador lineal puede continuarlo.
    step_callback
        ``callback(step, U, t)`` tras cada paso convergido: el paso, los
        desplazamientos globales y el instante (progreso, monitoreo).
    **solver_kwargs
        Resto de parámetros del constructor del NewmarkSolver default.

    Returns
    -------
    TransientResult
        Historiales temporales de ``u, u̇, ü``. Queda también en
        ``domain.last_result``.

    Notes
    -----
    Un integrador lineal (``NewmarkSolver``, ``HHTSolver``,
    ``CentralDifferenceSolver`` lineal) no evalúa los elementos en sus pasos
    (spec ``Quad4TL`` Q13): su estado guardado es el de antes del análisis.
    Sobre una etapa no lineal (base capturada), el esfuerzo por punto de un
    instante (``point_output``, ``output_point_stresses``, la nube de puntos)
    ya se calcula desde ``U`` con el modelo linealizado (ADR 0048, paso C).
    Desde el estado virgen, para leer esfuerzos de un instante
    (``VtkExporter.export``, ``point_output``), evalúelos antes en ``U``,
    ``assembler.assemble_non_linear_system(U, linearized=True)``, y lea el
    estado de prueba (``trial=True``), como hace la salida del YAML. Las
    fuerzas internas de los elementos 1D (``element_forces_history``,
    ``internal_forces_history``) ya son las linealizadas.
    """
    if domain.total_dofs == 0:
        domain.generate_equation_numbers()
    if assembler is None:
        assembler = Assembler(domain)
    if solver is None:
        if t_end is None or dt is None:
            raise ValueError(  # clase C: mal uso del API de guion (el lector construye el solver)
                "run_transient: pasar `solver` o (`t_end` y `dt`)."
            )
        solver = NewmarkSolver(assembler, t_end=t_end, dt=dt, **solver_kwargs)

    # La red al calcular de lo que el solver comprueba con el modelo (ADR
    # 0049, paso 5b), con sus datos tal como se construyó (antes de
    # continue_from, que los sustituye por el estado anterior): la misma
    # función y el mismo contexto que la lectura del YAML.
    raise_model_problems(solver, domain, previous)
    if previous is not None:
        solver.continue_from(previous)
    result = _solve_with_progress(solver, step_callback)
    return _deliver(domain, result)


def _solve_with_progress(solver, step_callback):
    """``solver.solve()`` de un análisis en el tiempo con ``step_callback``
    durante la llamada (el del solver se restituye después)."""
    if step_callback is None:
        return solver.solve()
    before = getattr(solver, "step_callback", None)
    solver.step_callback = step_callback
    try:
        return solver.solve()
    finally:
        solver.step_callback = before


def run_thermal_transient(
    domain: Domain,
    *,
    assembler: Assembler | None = None,
    solver: Any | None = None,
    dt: float | None = None,
    n_steps: int | None = None,
    T_initial: float | np.ndarray | None = None,
    previous: SolveResult | ThermalTransientResult | None = None,
    step_callback: StepCallback | None = None,
    **solver_kwargs,
) -> ThermalTransientResult:
    """Ejecuta un análisis **térmico transitorio** y retorna el resultado.

    Acepta cualquier solver con ``PIPELINE_KIND="thermal_transient"`` y firma
    ``solve() -> ThermalTransientResult``. Si ``solver is None`` construye un
    :class:`ThetaMethodSolver` con los kwargs siguientes.

    Pipeline propio y no ``run_transient`` porque la ecuación integrada es de
    **primer orden** (``C·Ṫ + K·T = F``) y el resultado tiene semántica
    distinta: no hay velocidad ni aceleración del campo, ni amortiguamiento
    de Rayleigh. El régimen **estacionario** no pasa por aquí — lo resuelve
    ``run``/``LinearSolver`` sin modificación.

    Parameters
    ----------
    domain
        Dominio con nodos, elementos térmicos y BCs de temperatura ya
        configurados. Debe imponer al menos un Dirichlet.
    assembler
        Assembler opcional. Si es ``None`` se construye sobre ``domain``.
    solver
        Instancia de solver térmico transitorio ya vinculada al assembler.
    dt, n_steps, T_initial
        Paso temporal, número de pasos y condición inicial. Requeridos
        cuando ``solver is None``; ``T_initial`` no, si hay ``previous``.
    previous
        Análisis del que continúa (ADR 0029): un estacionario
        (``SolveResult``; su carga se mantiene) o un transitorio térmico
        (parte de sus temperaturas finales en su instante final).
    step_callback
        ``callback(step, T, t)`` tras cada paso convergido: el paso, las
        temperaturas globales y el instante.
    **solver_kwargs
        Resto de parámetros del constructor del ``ThetaMethodSolver``
        (``theta``, ``lumping``, ``F_func``, ``dirichlet_func``,
        ``output_every``, ``linear_algebra``).

    Returns
    -------
    ThermalTransientResult
        Historia ``(t, T)`` del campo de temperatura. Queda también en
        ``domain.last_result``.
    """
    if domain.total_dofs == 0:
        domain.generate_equation_numbers()
    if assembler is None:
        assembler = Assembler(domain)
    if solver is None:
        if dt is None or n_steps is None or (T_initial is None and previous is None):
            raise ValueError(  # clase C: mal uso del API de guion (el lector construye el solver)
                "run_thermal_transient: pasar `solver`, o bien `dt`, "
                "`n_steps` y `T_initial` (o `previous`)."
            )
        solver = ThetaMethodSolver(
            assembler, dt=dt, n_steps=n_steps, T_initial=T_initial,
            **solver_kwargs,
        )

    # La red al calcular de lo que el solver comprueba con el modelo (ADR
    # 0049, paso 5b), con sus datos tal como se construyó (antes de
    # continue_from, que los sustituye por el estado anterior): la misma
    # función y el mismo contexto que la lectura del YAML.
    raise_model_problems(solver, domain, previous)
    if previous is not None:
        solver.continue_from(previous)
    result = _solve_with_progress(solver, step_callback)
    return _deliver(domain, result)


def run_harmonic(
    domain: Domain,
    *,
    assembler: Assembler | None = None,
    solver: HarmonicSolver | None = None,
    previous: SolveResult | TransientResult | None = None,
    **solver_kwargs,
) -> HarmonicResult:
    """Ejecuta un análisis de respuesta armónica y retorna el resultado.

    Acepta cualquier solver con ``PIPELINE_KIND="harmonic"`` y firma
    ``solve() -> HarmonicResult``. Si ``solver is None`` construye un
    :class:`HarmonicSolver` con los kwargs siguientes.

    Parameters
    ----------
    domain
        Dominio con nodos, elementos y BCs ya configurados.
    assembler
        Assembler opcional. Si es ``None`` se construye sobre ``domain``.
    solver
        Instancia ya vinculada al assembler. Si es ``None``, se construye
        con los kwargs siguientes.
    **solver_kwargs
        Parámetros del constructor de :class:`HarmonicSolver`
        (``omega`` / ``omega_min`` / ``omega_max`` / ``n_omega`` /
        ``scale`` / ``F_amplitude`` / ``rayleigh`` / ``lumping``).
    previous
        Etapa de la que continúa (ADR 0031): el análisis linealiza alrededor
        de su estado final con la rigidez tangente (P-Δ, daño), sin
        cambiarlo. Requiere el ``assembler`` de esa etapa, que guarda el
        estado interno de los elementos.

    Returns
    -------
    HarmonicResult
        Amplitud compleja del desplazamiento para cada frecuencia del
        barrido. Queda también en ``domain.last_result``.
    """
    # El solver dado trae su ensamblador.
    assembler_given = assembler is not None or solver is not None
    if domain.total_dofs == 0:
        domain.generate_equation_numbers()
    if assembler is None:
        assembler = Assembler(domain)
    if solver is None:
        solver = HarmonicSolver(assembler, **solver_kwargs)

    # La red al calcular de lo que el solver comprueba con el modelo (ADR
    # 0049, paso 5b), con sus datos tal como se construyó (antes de
    # continue_from, que los sustituye por el estado anterior): la misma
    # función y el mismo contexto que la lectura del YAML.
    raise_model_problems(solver, domain, previous)
    if previous is not None:
        _require_stage_assembler(previous, assembler_given, 'run_harmonic')
        solver.continue_from(previous)
    result = solver.solve()
    return _deliver(domain, result)


def run_response_spectrum(
    domain: Domain,
    *,
    assembler: Assembler | None = None,
    solver: ResponseSpectrumSolver | None = None,
    previous: SolveResult | TransientResult | None = None,
    **solver_kwargs,
) -> ResponseSpectrumResult:
    """Ejecuta un análisis de respuesta espectral y retorna el resultado.

    Acepta cualquier solver con ``PIPELINE_KIND="spectrum"`` y firma
    ``solve() -> ResponseSpectrumResult``. Si ``solver is None``
    construye un :class:`ResponseSpectrumSolver` con los kwargs
    siguientes.

    Parameters
    ----------
    domain
        Dominio con nodos, elementos y BCs ya configurados.
    assembler
        Assembler opcional. Si es ``None`` se construye sobre ``domain``.
    solver
        Instancia ya vinculada al assembler. Si es ``None``, se construye
        con los kwargs siguientes.
    **solver_kwargs
        Parámetros del constructor de :class:`ResponseSpectrumSolver`
        (``n_modes``, ``direction``, ``spectrum``, ``combination``,
        ``damping``, ``sigma``, ``lumping``).
    previous
        Etapa de la que continúa (ADR 0031): el análisis linealiza alrededor
        de su estado final con la rigidez tangente (P-Δ, daño), sin
        cambiarlo. Requiere el ``assembler`` de esa etapa, que guarda el
        estado interno de los elementos.

    Returns
    -------
    ResponseSpectrumResult
        Respuesta máxima envolvente. Queda también en
        ``domain.last_result``.
    """
    # El solver dado trae su ensamblador.
    assembler_given = assembler is not None or solver is not None
    if domain.total_dofs == 0:
        domain.generate_equation_numbers()
    if assembler is None:
        assembler = Assembler(domain)
    if solver is None:
        solver = ResponseSpectrumSolver(assembler, **solver_kwargs)

    # La red al calcular de lo que el solver comprueba con el modelo (ADR
    # 0049, paso 5b), con sus datos tal como se construyó (antes de
    # continue_from, que los sustituye por el estado anterior): la misma
    # función y el mismo contexto que la lectura del YAML.
    raise_model_problems(solver, domain, previous)
    if previous is not None:
        _require_stage_assembler(previous, assembler_given, 'run_response_spectrum')
        solver.continue_from(previous)
    result = solver.solve()
    return _deliver(domain, result)


def _run_yaml_stages(parser, domain, assembler, step_callback, on_stage=None,
                     open_branch=None, record_state=None) -> StagedResult:
    """Etapas del YAML (``stages``): cada una continúa la anterior (ADR 0026
    para las estáticas, ADR 0029 para las en el tiempo). Una etapa estática
    hace crecer sus cargas con λ manteniendo constantes las ya aplicadas, y
    sus desplazamientos impuestos, desde el valor que tenían hasta el que
    declara (ADR 0026 §7); una etapa en el tiempo aplica sus cargas como
    escalón desde su instante inicial, sobre la carga constante de las
    anteriores.

    Qué etapa continúa cada una lo dice ``parser.stage_plan()`` (ADR 0048
    punto 8): la última que cambió el estado, salvo un integrador lineal que
    continúa un tramo de perturbación en el tiempo (la misma rama). Las
    perturbaciones (``LinearSolver`` sobre una etapa, modal, armónico,
    espectral, integrador lineal sobre una etapa no lineal) no cambian el
    estado.

    ``on_stage(número, F_constante, F_referencia)`` (opcional) se llama antes
    de cada etapa con pasos de la línea principal: la estática que cambia el
    estado, con su carga constante (``None`` en la primera) y la que crece
    con λ; la en el tiempo, con ``None, None`` y ``linearized`` (si es un
    integrador lineal, spec ``Quad4TL`` Q13). Siempre con ``follower_mode``,
    el del solver de la etapa: con él la salida evalúa una presión seguidora
    (ADR 0047, P1). Lo usa la historia de la salida (ADR 0036). ``open_branch(nombre, número, (U, t), **etapa)`` (opcional)
    abre el escritor de una perturbación con pasos (un tramo de un integrador
    lineal sobre una etapa no lineal o, con ``static=True``, un
    ``LinearSolver`` sobre una etapa) y devuelve ``(callback de paso,
    escritor)``: la rama escribe en sus propios archivos (Q16 (g), ADR 0048
    punto 10). ``record_state(U)`` (opcional) da a la línea principal la fila
    de una etapa estática que cambió el estado sin dar ningún paso (un
    ``LinearSolver`` que no es perturbación), leyendo su estado confirmado
    (el commit de salida; revisión del plan del paso C, hallazgo 2).

    El ``step_callback`` del usuario recibe sólo los pasos que dan los
    solvers: las filas que añade la salida (la de una etapa sin pasos, la
    base y la perturbada de una rama estática, la base de una rama en el
    tiempo) no lo llaman, así que recibe lo mismo con y sin ``write_output``
    (revisión del diff del paso C-ii, hallazgo 5).

    Empieza con los apoyos del nivel raíz y termina con los de la última
    etapa (los del estado final); que una etapa los admita lo comprobó el
    lector al leer el archivo."""
    from solidum.math.solvers.linearization import _has_mechanical_elements, stage_naming
    from solidum.math.solvers.perturbation import thermal_perturbation_error
    plan = parser.stage_plan()
    if not _has_mechanical_elements(domain):
        # Antes de calcular ninguna etapa (revisión del diff del paso C-ii,
        # hallazgo 10): la perturbación estática es del estado mecánico.
        for i, (stage, p) in enumerate(zip(parser.stages, plan)):
            if p.perturbation and p.kind == "static":
                raise thermal_perturbation_error(
                    f"{stage_place(i, stage['name'])}: {p.cls.__name__}")
    names, results = [], []
    names_by_result: dict = {}       # para los mensajes de la base (Q16 (e1), (f))
    by_stage: dict = {}              # resultado de cada etapa, por su índice
    parser.restore_root_boundary_conditions()
    expected = getattr(parser, "stage_expectations", None)
    for i, (stage, p) in enumerate(zip(parser.stages, plan)):
        previous = None if p.continues is None else by_stage[p.continues]
        where = stage_place(i, stage['name'])
        with stage_naming(stage['name'], names_by_result):
            try:
                by_stage[i] = _run_yaml_stage(parser, domain, assembler, step_callback,
                                              on_stage, open_branch, i, stage, p.cls, p.kind,
                                              p.perturbation, previous, record_state)
            except InvalidParameterError as exc:
                # Un dato inválido que sólo se descubre calculando (la red de
                # la lectura) lleva la etapa delante, como los problemas que
                # da la lectura (revisión del plan del paso 4 del ADR 0049, K14).
                raise exc.locate(where, stage)
            except ModelInputError as error:
                # Cualquier otro error de entrada, también con la etapa
                # (revisión del diff del paso 4b, M12), salvo el que ya la
                # lleva en su lugar (``stages[1] ('x').loads.body_force: …``).
                raise InvalidParameterError.from_problems(
                    [q if q.startswith(where) else f"{where}: {q}"
                     for q in error.problems]) from error
            except NonFiniteError as stopped:
                # El resultado no finito de la etapa, o lo que iba a escribir,
                # con la etapa delante (lo comprobó su ``run*`` o el escritor;
                # revisión del plan del paso 6, Z3).
                raise stopped.located(where)
        if expected is not None:
            _check_stage_expectation(expected.get(i), assembler, by_stage[i], p.kind, where)
        names.append(stage['name'])
        results.append(by_stage[i])
        names_by_result[id(by_stage[i])] = stage['name']
    staged = StagedResult(names=tuple(names), results=tuple(results))
    domain.last_result = staged.final
    return staged


def _check_stage_expectation(expected, assembler, result, kind: str, where: str) -> None:
    """Lo que la lectura dedujo de la etapa (``YamlParser.stage_expectations``:
    su base de linealización y si su resultado lleva presión seguidora)
    frente a lo que hizo al calcular. La lectura decide D3 con esa
    deducción sin calcular; si dejara de coincidir con el cálculo, aceptaría
    archivos que el cálculo rechaza (revisión del diff del paso 4b del ADR
    0049, M1). Así toda corrida con etapas es también una prueba de esa
    paridad."""
    if expected is None:
        return
    from solidum.core.load_vector import is_follower_load
    base_kind, follower = expected
    if base_kind is not None:
        base = assembler.linearization_base
        actual = None if base is None else ('virgin' if base.virgin else 'captured')
        if actual != base_kind:
            raise RuntimeError(  # clase C: la deducción de la lectura (fase vi) no coincide con el cálculo
                f"{where}: la lectura dedujo una base {base_kind!r} y el cálculo usó "
                f"{actual!r} (YamlParser._check_stage_sequence frente a "
                f"resolve_linearization_base).")
    if analysis_kind(kind).changes_state:
        carried = getattr(result, "F_applied" if kind == "static" else "F_constant", None)
        if bool(is_follower_load(carried)) != bool(follower):
            raise RuntimeError(  # clase C: la deducción de la lectura (fase vi) no coincide con el cálculo
                f"{where}: la lectura dedujo que la etapa {'deja' if follower else 'no deja'} "
                f"presión seguidora a la siguiente y el cálculo no coincide.")


def _start_of(previous):
    """``(U, t)`` del estado del que parte un análisis en el tiempo que
    continúa ``previous``: el estático en ``t = 0`` o el último instante del
    transitorio (ADR 0029)."""
    if isinstance(previous, TransientResult):
        return previous.u_history[:, -1], float(previous.t_history[-1])
    return previous.U, 0.0


def _run_yaml_stage(parser, domain, assembler, step_callback, on_stage, open_branch, i, stage,
                    cls, kind, perturbation, previous, record_state=None):
    """Una etapa de :func:`_run_yaml_stages` que continúa ``previous``;
    devuelve su resultado."""
    where = f"stages[{i}] ({stage['name']!r}, {cls.__name__})"
    # La misma regla que la lectura del archivo (fase vi, ADR 0049 punto 7):
    # aquí es la red de lo que el lector ya rechazó. La etapa la antepone
    # _run_yaml_stages (K14), como a todo error de entrada de la etapa.
    problem = stage_continuation_problem(cls, result_kind(previous))
    if problem is not None:
        raise UnsupportedStageError(f"{cls.__name__}: {problem}")
    if stage.get("boundary_conditions"):
        # Antes de construir el solver: lo que valide sobre los grados de
        # libertad libres (p. ej. el control indirecto) ve los de la etapa.
        parser.apply_stage_boundary_conditions(stage, stage_place(i, stage['name']))
    sp = parser.for_stage(stage)
    solver = sp.get_solver(assembler)
    if kind == "static":
        F = (sp.get_external_forces() + sp.get_distributed_loads(assembler)
             + sp.get_thermal_loads())
        F_const = (None if previous is None
                   else as_load_vector(previous.F_applied, previous.equivalent_loads))
        if on_stage is not None and not perturbation:
            on_stage(i + 1, F_const, F, follower_mode=follower_mode(solver))
        if perturbation and open_branch is not None:
            # Un LinearSolver sobre una etapa es una perturbación (ADR 0031):
            # no cambia el estado, y la etapa siguiente continúa la anterior.
            # Su salida va a los archivos de su rama (paso C-ii del ADR 0048):
            # la fila de la base (factor 0) y la perturbada (factor 1), con la
            # carga de la base más la de la perturbación; se cierra con la
            # base aún instalada.
            _, branch = open_branch(stage['name'], i + 1, (previous.U, 0.0), static=True,
                                    F_constant=F_const, F_reference=F,
                                    follower_mode=follower_mode(solver))
            try:
                r = run(domain, assembler=assembler, solver=solver, F_applied=F,
                        previous=previous)
                branch.step(1, r.U, 1.0)
                # El cierre, por el mismo manejo de la detención (revisión del
                # plan del paso 6, Z2).
                branch.finish()
            except Exception as exc:
                branch.finish_stopped(exc)
                raise
            return r
        pasos = []

        def contado(step, U, factor):
            pasos.append(step)
            if step_callback is not None:
                step_callback(step, U, factor)
        r = run(domain, assembler=assembler, solver=solver, F_applied=F,
                step_callback=step_callback if record_state is None else contado,
                previous=previous)
        if record_state is not None and not perturbation and not pasos:
            # La etapa cambió el estado sin dar ningún paso (un análisis
            # estático de rigidez fija): su fila en la línea principal, con su
            # estado confirmado (el commit de salida). Antes la línea
            # principal no la tenía, o la tomaba del último resultado, la
            # perturbación. Se decide por lo que hizo la etapa, no por el tipo
            # de solver (revisión del diff del paso C-ii, hallazgo 5).
            record_state(r.U)
        return r
    if kind == "transient":
        if perturbation and open_branch is not None:
            # Integrador lineal sobre una etapa no lineal (Q16 (b), (g)): su
            # salida va a los archivos de la rama, con el estado base como
            # primera fila; la línea principal no la ve. Su VTK final y su
            # .pvd se cierran al terminar el tramo, con la base instalada.
            cb, branch = open_branch(stage['name'], i + 1, _start_of(previous),
                                     load_at=solver.load_at,
                                     follower_mode=follower_mode(solver))
            try:
                r = run_transient(domain, assembler=assembler, solver=solver,
                                  previous=previous, step_callback=cb)
                branch.finish()
            except Exception as exc:
                branch.finish_stopped(exc)
                raise
            return r
        if on_stage is not None:
            # Integrador lineal: sus pasos no evalúan los elementos, y la
            # salida los evalúa con su linealización (spec Quad4TL Q13).
            # La carga de cada instante la da el solver (defecto M8 del ADR 0047).
            on_stage(i + 1, None, None, linearized=fixed_stiffness(solver),
                     load_at=solver.load_at, follower_mode=follower_mode(solver))
        return run_transient(domain, assembler=assembler, solver=solver, previous=previous,
                             step_callback=step_callback)
    if kind == "thermal_transient":
        if on_stage is not None:
            on_stage(i + 1, None, None, load_at=solver.load_at,
                     follower_mode=follower_mode(solver))
        return run_thermal_transient(domain, assembler=assembler, solver=solver,
                                     previous=previous, step_callback=step_callback)
    if analysis_kind(kind).linearized:
        # Perturbación lineal alrededor del estado de la etapa que continúa
        # (ADR 0031): no lo cambia. Que la etapa anterior sea mecánica lo
        # comprobó stage_continuation_problem arriba.
        run_fn = {"modal": run_modal, "harmonic": run_harmonic,
                  "spectrum": run_response_spectrum}[kind]
        return run_fn(domain, assembler=assembler, solver=solver, previous=previous)
    raise ValueError(  # clase C: PIPELINE_KIND fuera de _KNOWN_PIPELINE_KINDS (contrato del solver); todos los conocidos se despachan arriba
        f"{where}: tipo de análisis {kind!r} no admitido en una etapa.")


@dataclass
class YamlModel:
    """Modelo leído de un archivo YAML, listo para resolver (:func:`load_yaml`).

    Da acceso al modelo antes y después de resolverlo: los grados de libertad
    de cada nodo, la matriz de masa, la exportación VTK, el estado interno de
    los elementos tras el análisis.

    Attributes
    ----------
    domain : Domain
        Nodos, elementos, apoyos, restricciones y masas de nudo, con los
        grados de libertad ya numerados.
    assembler : Assembler
        Ensamblador vinculado a ``domain``; el que usa :meth:`solve`.
    parser : YamlParser
        Lector del archivo: cargas (``get_external_forces``, ``get_body_load``,
        ``get_thermal_loads``), solver (``get_solver``), ``stages``,
        ``output_config``.
    """

    domain: Domain
    assembler: Assembler
    parser: Any

    def solve(self, *, step_callback: StepCallback | None = None, write_output: bool = False):
        """Resuelve el análisis declarado en el YAML: el mismo despacho y el
        mismo resultado que :func:`run_yaml`. Con ``output.log_level`` en el
        archivo, el registro usa ese nivel durante el análisis y después
        vuelve al de antes. Con ``write_output=True`` escribe junto al YAML
        los resultados que declara su bloque ``output`` (ADR 0036)."""
        level = (self.parser.output_config or {}).get('log_level')
        if level is None:
            return _solve_yaml_model(self, step_callback, write_output)
        from solidum.logging import log_level
        with log_level(level):
            return _solve_yaml_model(self, step_callback, write_output)


def load_yaml(path: str | Path) -> YamlModel:
    """Lee un archivo YAML y arma el modelo sin resolverlo.

    Comprueba todo lo que se decide con los datos antes de calcular (ADR
    0049): las fases de ``YamlParser.parse`` (forma, familias, malla,
    interfaces, selectores, cargas, etapas y salida) y, con el modelo y su
    ensamblador, la fase (vi) (``YamlParser.check_model``: el solver de cada
    análisis, la secuencia de etapas y la salida con sus figuras, también si
    después se resuelve sin escribir resultados). Un error sale como
    ``YamlValidationError`` con todos los problemas de la primera fase que
    falla. ``YamlParser.parse`` sola no hace la fase (vi).

    ``load_yaml(path).solve()`` equivale a ``run_yaml(path)``; el
    :class:`YamlModel` conserva el dominio y el ensamblador para consultarlos
    después.
    """
    # Import diferido para evitar costes si el consumidor no usa YAML.
    from solidum.utils.yaml_parser import YamlParser

    parser = YamlParser(str(path))
    domain = parser.parse()
    # Debe numerarse antes de get_external_forces, que indexa por DOF.
    domain.generate_equation_numbers()
    assembler = Assembler(domain)
    # Fase (vi) de la lectura (ADR 0049, punto 3): los solvers y el plan de
    # etapas, con el modelo, sin calcular nada.
    parser.check_model(assembler)
    return YamlModel(domain=domain, assembler=assembler, parser=parser)


def run_yaml(
    path: str | Path,
    *,
    step_callback: StepCallback | None = None,
    write_output: bool = False,
) -> SolveResult | ModalResult | TransientResult | HarmonicResult | ResponseSpectrumResult:
    """Parsea un archivo YAML, arma el modelo completo y lo resuelve.

    Con ``write_output=True`` escribe junto al YAML los resultados de su
    bloque ``output`` (ADR 0036): VTK según ``results.frequency``, la historia
    ``history`` en CSV y la salida de texto; ``python -m solidum modelo.yaml``
    lo hace desde la terminal. Por omisión no escribe archivos.

    Despacha según el atributo de clase ``PIPELINE_KIND`` del solver
    declarado en el YAML:

    - ``"modal"`` → :func:`run_modal`, retorna ``ModalResult``.
    - ``"transient"`` → :func:`run_transient`, retorna ``TransientResult``.
    - ``"harmonic"`` → :func:`run_harmonic`, retorna ``HarmonicResult``.
    - ``"spectrum"`` → :func:`run_response_spectrum`, retorna ``ResponseSpectrumResult``.
    - ``"static"`` (default) → :func:`run`, retorna ``SolveResult``.

    Con un bloque ``stages`` (ADR 0026 y 0029), cada etapa declara sus cargas
    y su solver y continúa la anterior; retorna un ``StagedResult`` con un
    resultado por etapa (``result["nombre"]``, ``result.final``).

    El despacho declarativo (atributo de clase en lugar de cadena de
    ``isinstance``) permite añadir nuevos solvers no clásicos sin tocar
    este archivo: el solver declara su ``PIPELINE_KIND`` y queda
    automáticamente despachado al pipeline correcto.

    Para conservar el modelo (dominio y ensamblador) y consultarlo después
    de resolver, :func:`load_yaml` y :meth:`YamlModel.solve`.

    Returns
    -------
    SolveResult | ModalResult | TransientResult
        Resultado agregado. Inspeccionar el tipo concreto si el consumidor
        necesita distinguir (e.g. ``isinstance(result, TransientResult)``).
    """
    return load_yaml(path).solve(step_callback=step_callback, write_output=write_output)


def _solve_yaml_model(model: YamlModel, step_callback, write_output: bool = False):
    """Despacho de :meth:`YamlModel.solve` según el ``PIPELINE_KIND`` del
    solver; con ``write_output``, el escritor de resultados (ADR 0036) se
    engancha al callback de paso y cierra la salida al terminar."""
    if not write_output:
        return _dispatch_yaml_model(model, step_callback)
    from solidum.utils.output_writer import OutputWriter

    holder = {}

    def make_writer(F_ext, context, **runtime):
        holder["w"] = OutputWriter(model.domain, model.assembler, model.parser.output_config,
                                   model.parser.filepath, F_ext, **context.writer_kwargs(),
                                   **runtime)
        holder["w"].start()

        def cb(step, U, factor):
            holder["w"].step(step, U, factor)
            if step_callback is not None:
                step_callback(step, U, factor)
        return cb, holder["w"]

    try:
        result = _dispatch_yaml_model(model, step_callback, make_writer)
        if "w" in holder:
            # El cierre normal, por el mismo manejo de la detención: si lo
            # final no se puede escribir, quedan los resultados hasta el último
            # paso completo (revisión del plan del paso 6, Z2).
            if model.parser.stages is not None:
                # Con etapas, cada etapa que cambió el estado ya dio sus filas:
                # la línea principal termina en su último estado, no en el del
                # último resultado (que puede ser una perturbación; ADR 0048
                # punto 10, paso C-ii).
                holder["w"].finish()
            else:
                final = getattr(result, "final", result)
                U = getattr(final, "U", None)
                if U is not None and np.ndim(U) == 2:
                    U = U[-1]
                holder["w"].finish(U)
    except Exception as exc:
        # Un análisis detenido (no converge, mecanismo...) conserva lo
        # calculado: VTK final, .pvd, texto y figuras con el último paso
        # convergido. El error original sigue su curso.
        writer = holder.get("w")
        if writer is not None:
            writer.finish_stopped(exc)
        raise
    return result


def _dispatch_yaml_model(model: YamlModel, step_callback, make_writer=None):
    """Despacho según el ``PIPELINE_KIND`` del solver. ``make_writer(F,
    contexto, **en_marcha)`` (opcional) crea el escritor de resultados con el
    contexto del análisis que comprobó la lectura
    (``YamlParser.writer_context``; ADR 0049, paso 5b) y lo que sólo da el
    solver (``load_at``, ``follower_mode``), y devuelve el callback de paso que
    lo alimenta y el escritor."""
    parser, domain, assembler = model.parser, model.domain, model.assembler
    if parser.stages is not None:
        on_stage = open_branch = record_state = None
        if make_writer is not None:
            user_callback = step_callback
            if parser.branch_stages():
                # Antes de calcular ninguna etapa: la salida de una
                # perturbación que no se puede escribir (ADR 0048, paso C).
                from solidum.utils.output_writer import branch_output_errors
                from solidum.utils.yaml_parser import YamlValidationError
                errors = branch_output_errors(domain)
                if errors:
                    raise YamlValidationError(errors)
            # Reacciones y energías de la historia: en las etapas estáticas,
            # con la carga de cada una (ADR 0036, 0038); no si alguna etapa
            # es en el tiempo (el contexto de la lectura).
            step_callback, writer = make_writer(parser.get_external_forces(),
                                                parser.writer_context())
            on_stage = writer.begin_stage

            def open_branch(name, number, start, **stage_info):
                # Escritor de la rama (ADR 0048 punto 10) y su callback, que
                # avisa también al del usuario.
                child = writer.open_branch(name, number, start, **stage_info)

                def cb(step, U, factor):
                    child.step(step, U, factor)
                    if user_callback is not None:
                        user_callback(step, U, factor)
                return cb, child

            def record_state(U):
                # La fila de una etapa estática de rigidez fija que cambió el
                # estado sin pasos (revisión del plan del paso C, hallazgo 2).
                writer.step(1, U, 1.0)
        return _run_yaml_stages(parser, domain, assembler, step_callback, on_stage, open_branch,
                                record_state)
    solver = parser.get_solver(assembler)

    pipeline_kind = getattr(solver, "PIPELINE_KIND", "static")
    if pipeline_kind not in _KNOWN_PIPELINE_KINDS:
        raise ValueError(  # clase C: contrato del solver (un PIPELINE_KIND que Solidum no despacha)
            f"run_yaml: PIPELINE_KIND={pipeline_kind!r} no reconocido en "
            f"{type(solver).__name__}. Valores válidos: "
            f"{sorted(_KNOWN_PIPELINE_KINDS)}."
        )

    # ``step_callback`` lo consumen los pipelines con pasos: el estático
    # (``callback(step, U, λ)``) y los en el tiempo (``callback(step, U, t)``).
    # En el modal, el armónico y el espectral no hay pasos: se avisa en vez de
    # ignorarlo en silencio (H-1.8).
    if step_callback is not None and not ANALYSIS_KINDS[pipeline_kind].steps:
        _log.warning(
            "run_yaml: step_callback ignorado — solver %s declara "
            "PIPELINE_KIND=%r, sin pasos. step_callback sólo afecta a los "
            "análisis estáticos y en el tiempo.",
            type(solver).__name__, pipeline_kind,
        )

    if make_writer is not None and pipeline_kind != "static":
        # Sólo las cargas nodales: el escritor sabe aparte si hay carga
        # distribuida, para rechazar las fuerzas de marco que no la descuentan
        # (ADR 0036, 0044 §5). En el tiempo, la carga de cada instante la da el
        # solver (el callback recibe t, no un factor de carga; defecto M8 del
        # ADR 0047).
        in_time = ANALYSIS_KINDS[pipeline_kind].in_time
        step_callback, _ = make_writer(
            parser.get_external_forces(), parser.writer_context(),
            load_at=solver.load_at if in_time else None,
            follower_mode=follower_mode(solver))

    if pipeline_kind == "modal":
        return run_modal(domain, assembler=assembler, solver=solver)
    if pipeline_kind == "transient":
        return run_transient(domain, assembler=assembler, solver=solver,
                             step_callback=step_callback)
    if pipeline_kind == "harmonic":
        return run_harmonic(domain, assembler=assembler, solver=solver)
    if pipeline_kind == "spectrum":
        return run_response_spectrum(
            domain, assembler=assembler, solver=solver,
        )
    if pipeline_kind == "thermal_transient":
        return run_thermal_transient(
            domain, assembler=assembler, solver=solver, step_callback=step_callback,
        )

    # "static" — pipeline genérico con fuerzas externas y peso propio.
    # Las cargas térmicas (`thermal_loads`: fuente volumétrica y flujo de
    # frontera) entran por la misma vía: en régimen estacionario el problema
    # térmico es `K·T = F` y lo resuelve el LinearSolver sin distinción. En un
    # modelo mecánico el bloque no existe y el término es cero.
    F_ext = (parser.get_external_forces()
             + parser.get_distributed_loads(assembler)
             + parser.get_thermal_loads())
    if make_writer is not None:
        # Sin convertir: un LoadVector lleva las cargas equivalentes por
        # elemento que descuentan las fuerzas internas de la historia.
        step_callback, _ = make_writer(F_ext, parser.writer_context(),
                                       follower_mode=follower_mode(solver))
    return run(
        domain,
        assembler=assembler,
        solver=solver,
        F_applied=F_ext,
        step_callback=step_callback,
    )
