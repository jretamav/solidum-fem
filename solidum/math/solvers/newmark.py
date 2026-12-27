# solidum_fem/solidum/math/solvers/newmark.py
"""``NewmarkSolver`` — integración Newmark-β para ``M·ü + C·u̇ + K·u = F(t)``
(ADR 0009 fase 3).

``NewtonNewmarkSolver`` (ADR 0009 fase 4) — variante no lineal con Newton-Raphson
dentro de cada paso temporal. Subclase de ``NewmarkSolver`` que reusa
predictores/correctores y reducción de Dirichlet, sobrescribe ``solve()`` para
ensamblar el residuo dinámico no lineal y resolver iterativamente.
"""
from __future__ import annotations

from typing import Annotated, Callable

import numpy as np
import scipy.sparse as sp

from solidum.core.dof_names import MECHANICAL_FIELD
from solidum.bc.constraints import reduce_matrix
from solidum.math.convergence import ConvergenceCriterion, roundoff_scale
from solidum.math.damping import (
    reject_stiffness_damping_with_large_rotations,
    resolve_rayleigh_config,
)
from solidum.math.linalg import StiffnessProperties, select_solver
from solidum.math.solvers._shared import (
    transient_time_grid,
    TransientTerminationMixin,
    _log,
    base_constant,
    domain_is_symmetric,
    initial_acceleration,
    initial_state_error,
    initial_vector,
    mechanical_trace,
    step_exceeds_duration,
    warn_initial_conditions_off_constraints,
)
from solidum.math.solvers.linearization import (
    definite_base, start_analysis, warn_unstable_base,
)
from solidum.math.solvers.model_checks import ensure_no_unilateral_interfaces
from solidum.math.solvers.corrector import (
    NewtonCorrector,
    default_calibration_scales,
    releases_corrector,
    revision_note,
)
from solidum.math.solvers.diagnostics import SolverDivergedError
from solidum.registry import SolverRegistry
from solidum.results import TransientResult
from solidum.core.element import check_lumping
from solidum.core.errors import InadmissibleIterateError, InvalidParameterError
from solidum.core.parameters import NonNegative, Positive, float_array

#: Subdivisiones máximas del paso de los Newton dinámicos: ≥ 0, y el 0 tiene
#: significado propio (ADR 0049, punto 4: la razón va en el mensaje).
_SUBDIVISIONS = NonNegative.with_note("0 desactiva la subdivisión del paso")


#: Tolerancia del rango de α de HHT; también la de γ ≥ 1/2, para que el γ
#: autoderivado de un α admitido (γ = 1/2 − α) no se rechace (revisión del
#: diff del paso 4a del ADR 0049, L9).
_HHT_ALPHA_TOL = 1.0e-12

#: Dominio de β de la familia de Newmark (decisión D6 del usuario, ADR 0049,
#: 2026-12-23): β ≥ 0. γ ≥ 1/2 es un rango y lo comprueba el constructor.
NEWMARK_BETA = NonNegative.with_note(
    "Con beta < 0 el límite de estabilidad, ω·Δt ≤ 1/√(gamma/2 − beta), queda por debajo "
    "del de la diferencia central (beta = 0)")


@SolverRegistry.register
class NewmarkSolver(TransientTerminationMixin):
    """Análisis dinámico transitorio lineal por integración Newmark-β (ADR 0009 fase 3).

    Resuelve ``M·ü + C·u̇ + K·u = F(t)`` con amortiguamiento Rayleigh
    ``C = α·M + β·K`` y apoyos Dirichlet constantes en el tiempo. ``K`` y
    ``M`` se asumen constantes (problema lineal); la formulación se
    reduce a DOFs libres por eliminación directa (ADR 0004) y la matriz
    efectiva ``A_eff = M_red + γΔt·C_red + βΔt²·K_red`` se factoriza una
    sola vez al inicio (ADR 0003), por lo que cada paso temporal es una
    resolución triangular barata.

    Parameters
    ----------
    assembler : Assembler
        Vinculación al modelo.
    t_end : float
        Tiempo final (s).
    dt : float
        Paso temporal constante (s).
    beta, gamma : float, default 0.25, 0.5
        Parámetros de la familia Newmark. Default = average acceleration,
        incondicionalmente estable y sin amortiguamiento numérico.
    rayleigh : dict or None, default None
        Amortiguamiento Rayleigh ``C = α·M + β·K``. Tres formas aceptadas:
        - ``None``: sin amortiguamiento (α = β = 0).
        - ``{"alpha": ..., "beta": ...}``: coeficientes directos.
        - ``{"xi1": ..., "omega1": ..., "xi2": ..., "omega2": ...}``:
          calibración modal automática.
    u0, u0_dot : np.ndarray or None
        Condiciones iniciales globales (shape ``(ndof,)``). Cero por
        defecto. Sólo se conservan sus componentes en los DOFs libres; los
        DOFs esclavos se reconstruyen con el operador de eliminación
        directa (ADR 0004): ``u0 ← T·u0[libres] + g`` y
        ``u̇0 ← T·u̇0[libres]``. En un apoyo Dirichlet eso impone el valor
        prescrito (``u̇0 = 0``); en el esclavo de una restricción multipunto,
        la combinación de sus maestros. El valor dado en un esclavo se
        descarta: si incumple una MPC con maestros, el solver lo avisa en el
        log y la respuesta depende de qué DOF se declaró esclavo
        (``ModalResult.free_vibration``, que proyecta en norma M, daría
        otra). Deben darse coherentes con las restricciones.
    F_func : callable or None
        ``F_func(t: float) -> np.ndarray`` devuelve el vector global de
        fuerzas externas en el instante ``t``. ``None`` ⇒ vibración libre.
    linear_algebra : str, default "auto"
        Backend para factorizar ``A_eff_red`` (ADR 0003).
    lumping : str, default "consistent"
        Discretización de masa. ``"consistent"`` (default) o ``"lumped"``
        (ADR 0009 fase 2).

    Notes
    -----
    Las restricciones multipunto (``Domain.add_linear_constraint``) entran
    por el mismo operador ``T`` que los apoyos: ``M_red = TᵀMT``,
    ``C_red = TᵀCT``, ``K_red = TᵀKT``, ``F_red = TᵀF`` y los historiales se
    expanden con ``T`` (``u = T·u_libre + g``, ``u̇ = T·u̇_libre``,
    ``ü = T·ü_libre``). Verificado con el oráculo del nodo fundido en
    ``tests/test_mpc_dynamic.py`` (auditoría de las MPC, 2026-09-30).

    Es la linealización completa del modelo en su base (spec ``Quad4TL`` Q4,
    Q13 y Q16; spec ``NewmarkSolver`` §1; ADR 0048): sin etapa o continuando
    un análisis de rigidez fija, el estado virgen en ``u = 0``; continuando un
    análisis no lineal, su estado final ``u_s`` (una **perturbación** en el
    tiempo: no cambia el estado de los elementos, y sólo otro integrador
    lineal la continúa). Integra ``M·ü + C·u̇ + F_int(u_b) + K_b·(u − u_b) =
    F(t)`` con ``C = α·M + β·K_b``, ``K_b`` y ``F_int(u_b)`` de la base y los
    materiales sustituidos por su linealización; si ``K_b`` tiene autovalores
    negativos, avisa y calcula (Q16 (f)). La base sigue instalada al terminar,
    y los pasos no evalúan los elementos: el estado guardado (esfuerzos,
    variables internas) es el de antes del análisis. Quien lo lea en un
    ``step_callback`` o al terminar (p. ej. ``VtkExporter.export``) debe
    evaluarlos antes en ``U``, ``assembler.assemble_non_linear_system(U)``
    (con la base instalada, la evaluación es la del modelo linealizado), y
    leer el estado de prueba (``export(..., trial=True)``), como hace el
    escritor de resultados del YAML. Lo mismo en ``HHTSolver`` y en
    ``CentralDifferenceSolver`` lineal.
    """
    # Campos que resuelve (ADR 0049, D13); cada solver registrado lo
    # declara en su propio cuerpo.
    FIELDS = frozenset({MECHANICAL_FIELD})

    PIPELINE_KIND = "transient"
    #: Rigidez fija (ADR 0043, «Consecuencias»): ``True`` si el análisis usa una
    #: rigidez que no se actualiza con el estado; entonces rechaza las leyes de
    #: interfaz unilaterales (el contacto). Lo exige el barrido de solvers.
    FIXED_STIFFNESS = True
    #: Presión seguidora (ADR 0047, punto 6), declarada en el cuerpo de la
    #: clase (no se hereda): todavía no la admite; la guarda de cada vía de
    #: entrada de la carga lo dice en voz alta.
    FOLLOWER_LOADS = False

    def __init__(
        self,
        assembler,
        t_end: Annotated[float, Positive],
        dt: Annotated[float, Positive],
        *,
        beta: Annotated[float, NEWMARK_BETA] = 0.25,
        gamma: float = 0.5,
        rayleigh: dict | None = None,
        u0: np.ndarray | None = None,
        u0_dot: np.ndarray | None = None,
        F_func: Callable[[float], np.ndarray] | None = None,
        linear_algebra: str = "auto",
        lumping: str = "consistent",
        record_internal_forces: bool = False,
    ):
        # Tipo, finitud y signo de t_end, dt y beta: el gancho de la firma
        # (ADR 0049, punto 4). Aquí, lo que cruza parámetros, los rangos y las
        # conversiones (paso 4): un dato inválido se rechaza al construir, por
        # el YAML y por un guion, no al calcular.
        if not float(gamma) >= 0.5 - _HHT_ALPHA_TOL:
            raise InvalidParameterError(
                f"gamma = {gamma:g} es menor que 1/2: con gamma < 1/2 el esquema es "
                f"inestable con cualquier Δt y mete energía en vez de disiparla.")
        problem = step_exceeds_duration(0.0, float(t_end), float(dt))
        if problem is not None:
            raise InvalidParameterError(problem)
        # (α, β) convertidos una vez, al construir (revisión del diff del paso
        # 4a del ADR 0049, L11): los usan solve y la lectura del YAML.
        self.rayleigh_coefficients = resolve_rayleigh_config(rayleigh)
        check_lumping(lumping)
        self.assembler = assembler
        self.t_end = float(t_end)
        self.dt = float(dt)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.u0 = None if u0 is None else float_array(u0, "u0").reshape(-1)
        self.u0_dot = None if u0_dot is None else float_array(u0_dot, "u0_dot").reshape(-1)
        self.F_func = F_func
        self.linear_algebra = str(linear_algebra)
        self.lumping = str(lumping)
        # Registro de fuerzas internas por paso (ADR 0002 / deuda #15):
        # opt-in porque cuesta una evaluacion por elemento 1D y paso.
        self.record_internal_forces = bool(record_internal_forces)


    def solve(self) -> TransientResult:
        self._begin_trace()
        _log.info("--- INICIANDO SOLVER NEWMARK ---")

        # El contacto requiere un análisis no lineal (ADR 0043).
        ensure_no_unilateral_interfaces(self.assembler.domain, type(self).__name__, "transient")
        # K y la constante de la base de linealización (ADR 0048) y M
        # (consistente, cacheada). Sobre una etapa no lineal, la base es su
        # estado final (una perturbación en el tiempo, paso B).
        base = start_analysis(self, self.assembler, self._continued, kind="transient")
        self.linearization = base
        K = base.K
        M = self.assembler.assemble_mass_matrix(lumping=self.lumping)

        # Amortiguamiento Rayleigh: C = α·M + β·K_b.
        alpha_r, beta_r = self.rayleigh_coefficients
        C = alpha_r * M + beta_r * K

        # Reducción por Dirichlet y MPC (ADR 0004): u = T·u_libre + g. T
        # selecciona los DOFs libres y combina los maestros en las filas
        # esclavas; g recoge valores prescritos constantes en el tiempo.
        cs = self.assembler.constraint_set
        T, g = cs.build(self.assembler.ndof)
        free_dofs = cs.free_dofs(self.assembler.ndof)

        K_red = reduce_matrix(K, T)
        M_red = reduce_matrix(M, T)
        C_red = reduce_matrix(C, T) if (alpha_r != 0.0 or beta_r != 0.0) \
                else sp.csr_matrix(K_red.shape)
        # Término constante de F_int,lin = F_int(u_b) + K_b·(u − u_b) en los
        # libres: apoyos prescritos y fuerzas internas de la base (spec
        # NewmarkSolver §7; con u_b = 0, Q15).
        F_dir = base_constant(base, T, g)
        # Aviso (f): autovalores negativos de K_b, antes de factorizar A_eff.
        inertia = warn_unstable_base(type(self).__name__, base, K_red, T,
                                     self.assembler.domain, self._continued,
                                     self.linear_algebra)

        ndof = self.assembler.ndof
        n_free = K_red.shape[0]

        # Condiciones iniciales en globales → proyección a DOFs libres.
        u0_global = initial_vector(self.u0, ndof, "u0", type(self).__name__)
        u0_dot_global = initial_vector(self.u0_dot, ndof, "u0_dot", type(self).__name__)
        u_free = u0_global[free_dofs].copy()
        udot_free = u0_dot_global[free_dofs].copy()
        warn_initial_conditions_off_constraints(
            T, g, free_dofs, self.u0, self.u0_dot, type(self).__name__,
            self.assembler.domain,
        )

        # F(0) reducido.
        F0_raw, F0_global = self._external_load(self.t_start, ndof)
        F0_red = T.T @ F0_global
        self._check_initial_equilibrium(T, K_red @ u_free + F_dir, K, T @ u_free + g)

        # Aceleración inicial: M_red · ü₀ = F₀ − F_dir − C_red·u̇₀ − K_red·u₀.
        rhs0 = F0_red - F_dir - C_red @ udot_free - K_red @ u_free
        props_M = StiffnessProperties(
            is_symmetric=domain_is_symmetric(self.assembler.domain),
            is_positive_definite=True,
            size=n_free,
            near_nullspace=self.assembler.near_nullspace,
        )
        M_solver = select_solver(props_M, override=self.linear_algebra)
        uddot_free = self._carried_acceleration(free_dofs, rayleigh=(alpha_r, beta_r))
        if uddot_free is None:
            uddot_free = initial_acceleration(
                M_solver, M_red, K_red, rhs0, type(self).__name__,
                domain=self.assembler.domain, free_dofs=free_dofs,
                force_scale=float(np.linalg.norm(F0_red - F_dir))
                + float(np.linalg.norm(K_red @ u_free)))

        # Factorización reutilizable de A_eff = M + γΔt·C + βΔt²·K.
        dt = self.dt
        beta = self.beta
        gamma = self.gamma
        A_eff = (M_red + gamma * dt * C_red + beta * dt * dt * K_red).tocsr()
        # Definida positiva sólo si la base lo es: con autovalores negativos
        # (aviso (f)) A_eff deja de serlo con Δt grande (revisión del diff de
        # B-ii, hallazgo 2).
        props_A = StiffnessProperties(
            is_symmetric=domain_is_symmetric(self.assembler.domain),
            is_positive_definite=definite_base(inertia),
            size=n_free,
            near_nullspace=self.assembler.near_nullspace,
        )
        A_solver = select_solver(props_A, override=self.linear_algebra)
        A_factor = A_solver.factorize(A_eff)

        # Historiales en globales. n_steps + 1 columnas (incluye t=0).
        n_steps = self._number_of_steps(dt)
        t_history = transient_time_grid(self.t_start, n_steps, dt)
        trace = mechanical_trace(self, t_history, ndof, alpha_r, beta_r, M=M, C=C, base=base)
        # Estado inicial en globales (con apoyos g).
        u0_total = T @ u_free + g
        trace.converged(0, self.t_start, u0_total)
        trace.store(0, u0_total, T @ udot_free, T @ uddot_free, F_ext=F0_raw)

        # Bucle temporal.
        half_dt2 = 0.5 * dt * dt
        one_minus_2beta = 1.0 - 2.0 * beta
        one_minus_gamma = 1.0 - gamma
        beta_dt2 = beta * dt * dt
        gamma_dt = gamma * dt

        for step in range(n_steps):
            t_next = t_history[step + 1]

            # Predictores.
            u_pred = u_free + dt * udot_free + half_dt2 * one_minus_2beta * uddot_free
            udot_pred = udot_free + dt * one_minus_gamma * uddot_free

            # F(t_{n+1}) reducido.
            F_raw, F_global = self._external_load(t_next, ndof)
            F_red = T.T @ F_global

            # Sistema efectivo: A_eff · ü_{n+1} = F − F_dir − C·u̇_pred − K·u_pred.
            rhs = F_red - F_dir - C_red @ udot_pred - K_red @ u_pred
            uddot_free = A_factor.solve(rhs)

            # Correctores.
            u_free = u_pred + beta_dt2 * uddot_free
            udot_free = udot_pred + gamma_dt * uddot_free

            # Volcado a historial global.
            u_total = T @ u_free + g
            trace.converged(step + 1, t_next, u_total)
            trace.store(step + 1, u_total, T @ udot_free, T @ uddot_free, F_ext=F_raw)

        _log.info(f"  -> {n_steps} pasos completados. "
                   f"Rayleigh: α={alpha_r:.4e}, β={beta_r:.4e}.")

        return trace.finish()



class _DynamicNewtonProblem:
    """Paso de Newton-Newmark / Newton-HHT en el protocolo ``NewtonProblem``
    (ADR 0015).

    El iterado ``x`` es ``(u, u̇, ü, ü_libre)``; la incógnita del Newton es
    ``ü_libre`` y ``u``, ``u̇`` se reconstruyen con los correctores de Newmark
    (``u = ũ + βΔt²·ü``, ``u̇ = ũ̇ + γΔt·ü``) y con ``T`` (Dirichlet y MPC).
    El estado es ``(K_t, F_int, forces)``. ``residual_fn(F_int, u̇, ü)`` es la forma
    del residuo dinámico del solver (Newmark o HHT-α) y ``jac_scale`` el
    factor ``(1+α)`` que HHT aplica a los términos de rigidez y
    amortiguamiento del jacobiano.
    """

    def __init__(self, assembler, T_op, free_dofs, M, C, M_red, C_red,
                 u_pred, udot_pred, beta_dt2, gamma_dt, F_ext_next, residual_fn,
                 jac_scale: float = 1.0):
        self.assembler = assembler
        self.T_op = T_op
        self.free_dofs = free_dofs
        self.M = M
        self.C = C
        self.M_red = M_red
        self.C_red = C_red
        self.u_pred = u_pred
        self.udot_pred = udot_pred
        self.beta_dt2 = float(beta_dt2)
        self.gamma_dt = float(gamma_dt)
        self.F_ext_next = F_ext_next
        # Protocolo (ADR 0047): los valores impuestos de los transitorios
        # siguen su propia función del tiempo; sin presión seguidora (paso 3)
        # no entran en ningún criterio.
        self.g_start = None
        self.residual_fn = residual_fn
        self.jac_scale = float(jac_scale)

    def initial_iterate(self, uddot_free):
        """``ü^(0) = ü_n`` (continuidad) y los ``u``, ``u̇`` correspondientes."""
        return self._iterate(np.array(uddot_free, dtype=float, copy=True))

    def _iterate(self, uddot_free):
        uddot = np.asarray(self.T_op @ uddot_free, dtype=float)
        u = self.u_pred + self.beta_dt2 * uddot
        udot = self.udot_pred + self.gamma_dt * uddot
        return (u, udot, uddot, uddot_free)

    # --- protocolo ----------------------------------------------------------

    def load_terms(self, x=None):
        # La carga del instante como término único (ADR 0047): hoy un vector
        # fijo; la presión seguidora en los transitorios es el paso 3 y la
        # rechaza la guarda de la carga del instante.
        return ((self.F_ext_next, 1.0),)

    def assemble(self, x):
        return self.assembler.assemble_loaded_system(x[0], self.load_terms(x))

    def residual(self, x, state):
        return self.residual_fn(state[1], x[1], x[2])

    def residual_norm(self, R):
        return float(np.linalg.norm(self.T_op.T @ R))

    def calibration_scales(self, x, state):
        return default_calibration_scales(self.F_ext_next, state[1], state[0],
                                          self.assembler)

    def reference_force(self, x, state):
        return max(float(np.linalg.norm(self.F_ext_next)), float(np.linalg.norm(state[1])))

    def roundoff_force(self, x, state):
        # Residuo dinámico F − F_int − C·u̇ − M·ü: redondeo de los tres términos.
        # En HHT los pesos del paso n y del n+1 suman 1 para α ∈ [−1/3, 0]:
        # basta la suma sin pesos en n+1 (verificación teórica 2026-11-27).
        return roundoff_scale((state[0], x[0]), (self.C, x[1]), (self.M, x[2]),
                              T=self.T_op)

    def x_norm(self, x):
        return float(np.linalg.norm(x[0][self.free_dofs]))

    def correction(self, x, state, R, solve):
        # Jacobiano dinámico: J = M + s·γΔt·C + s·βΔt²·K_t (s = 1 en
        # Newmark, 1+α en HHT). Una tangente singular la señala el backend
        # con RuntimeError, que el corrector clasifica (ADR 0011).
        T_op = self.T_op
        J = (self.M_red
             + self.jac_scale * self.gamma_dt * self.C_red
             + self.jac_scale * self.beta_dt2 * reduce_matrix(state[0], T_op)).tocsr()
        return solve(J, T_op.T @ R)

    def apply(self, x, delta_uddot_red, alpha):
        step = alpha * delta_uddot_red
        # δu corresponde a βΔt² · α · δü (cambio en desplazamiento por la iter).
        return self._iterate(x[3] + step), self.beta_dt2 * float(np.linalg.norm(step))

    def revise(self, x):
        # Revisión del paso convergido antes de confirmarlo (ADR 0041).
        return self.assembler.revise_all_steps(x[0])

    def on_converged(self, x, state):
        self.assembler.commit_all_states()

@SolverRegistry.register
class NewtonNewmarkSolver(NewmarkSolver):
    """Análisis dinámico transitorio **no lineal** por Newmark + Newton (ADR 0009 fase 4).

    Subclase de :class:`NewmarkSolver` para problemas con materiales con historia
    (plasticidad, daño) o no linealidad geométrica. En cada paso temporal
    introduce un bucle de Newton-Raphson sobre el residuo dinámico:

    .. math::

        \\mathbf R(\\ddot{\\mathbf u}_{n+1}) = \\mathbf F_\\text{ext}(t_{n+1}) - \\mathbf F_\\text{int}(\\mathbf u_{n+1})
                                              - \\mathbf C\\,\\dot{\\mathbf u}_{n+1} - \\mathbf M\\,\\ddot{\\mathbf u}_{n+1}

    El jacobiano dinámico
    ``J = M + γΔt·C + βΔt²·K_tangente`` se re-factoriza cada iteración (o
    cada N iter con ``freeze_tangent_after_iter``, Newton modificado ADR 0003).

    El amortiguamiento Rayleigh se calibra con la rigidez **elástica de
    referencia** ``K_0`` (al inicio del análisis, ``u = 0``) y se mantiene
    constante en el tiempo. Convención estándar (Abaqus, ANSYS, OpenSees);
    evita acoplamiento ad-hoc entre disipación viscosa y plástica.

    Parameters extra a :class:`NewmarkSolver`
    -----------------------------------------
    convergence : ConvergenceCriterion, optional
        Política de convergencia (ADR 0007). Default: ``ConvergenceCriterion()``
        con tolerancias por defecto del proyecto.
    max_iter : int, default 20
        Máximo iteraciones Newton por paso temporal. Si se agota, el paso se
        subdivide (``max_subdivisions``); si ni así converge, el análisis se
        detiene con ``SolverDivergedError`` y el resultado parcial termina en
        el último estado convergido. El estado trial no se commitea.
    freeze_tangent_after_iter : int or None, default None
        Si ``int``, Newton modificado (ADR 0003 fase 2): factoriza fresco las
        primeras N iter de cada paso y reusa la factorización en las siguientes.
        ``None`` ⇒ Newton estándar (re-factoriza cada iteración).
    max_subdivisions : int, default 6
        Paso adaptativo (decisión del usuario del 2026-11-09): si el Newton
        de un paso no converge, el paso se repite desde el último estado
        convergido en dos mitades, y así hasta ``max_subdivisions`` niveles
        (``Δt/2⁶ = Δt/64`` por omisión). Superado el paso difícil se vuelve a
        ``Δt``. El historial queda en la malla del usuario (los subpasos son
        internos; la carga se evalúa en sus instantes) y cada subdivisión se
        avisa. Si ni con el mínimo converge, el análisis se detiene como sin
        subdivisión; el resultado parcial termina entonces en el último
        subpaso convergido, el estado que guardan los elementos. ``0``
        desactiva la subdivisión. Tras ``solve``, ``n_subdivisions`` cuenta
        las subdivisiones hechas. Newmark y HHT son métodos de un paso:
        cambiar ``Δt`` entre pasos no les quita la estabilidad incondicional.

    Notes
    -----
    Si los materiales son lineales, el solver converge en una iteración por
    paso y reproduce exactamente :class:`NewmarkSolver` (validado en
    ``tests/test_newmark_nonlinear.py``).

    Ver ``docs/specs/NewtonNewmarkSolver.md``.
    """
    # Campos que resuelve (ADR 0049, D13); cada solver registrado lo
    # declara en su propio cuerpo.
    FIELDS = frozenset({MECHANICAL_FIELD})

    #: Rigidez fija (ADR 0043, «Consecuencias»): ``True`` si el análisis usa una
    #: rigidez que no se actualiza con el estado; entonces rechaza las leyes de
    #: interfaz unilaterales (el contacto). Lo exige el barrido de solvers.
    FIXED_STIFFNESS = False
    #: Presión seguidora (ADR 0047, punto 6), declarada en el cuerpo de la
    #: clase (no se hereda): todavía no la admite; la guarda de cada vía de
    #: entrada de la carga lo dice en voz alta.
    FOLLOWER_LOADS = False

    def __init__(
        self,
        assembler,
        t_end: Annotated[float, Positive],
        dt: Annotated[float, Positive],
        *,
        convergence: ConvergenceCriterion | None = None,
        max_iter: int = 20,
        freeze_tangent_after_iter: int | None = None,
        line_search: bool = False,
        beta: Annotated[float, NEWMARK_BETA] = 0.25,
        gamma: float = 0.5,
        rayleigh: dict | None = None,
        u0: np.ndarray | None = None,
        u0_dot: np.ndarray | None = None,
        F_func: Callable[[float], np.ndarray] | None = None,
        linear_algebra: str = "auto",
        lumping: str = "consistent",
        record_internal_forces: bool = False,
        max_subdivisions: Annotated[int, _SUBDIVISIONS] = 6,
    ):
        super().__init__(
            assembler, t_end, dt,
            beta=beta, gamma=gamma, rayleigh=rayleigh,
            u0=u0, u0_dot=u0_dot, F_func=F_func,
            linear_algebra=linear_algebra, lumping=lumping,
            record_internal_forces=record_internal_forces,
        )
        # max_subdivisions: entero ≥ 0, el gancho de la firma (ADR 0049).
        self.max_subdivisions = int(max_subdivisions)
        self.n_subdivisions = 0
        # Repeticiones de paso por la revisión del paso convergido (ADR 0041).
        self.n_revisions = 0
        self.convergence = convergence if convergence is not None else ConvergenceCriterion()
        self.max_iter = int(max_iter)
        self.freeze_tangent_after_iter = freeze_tangent_after_iter
        # Line search por descenso no monótono (ADR 0011). Default ``False``
        # por la misma razón que ``NonlinearSolver``: contraproducente en
        # regímenes con tangente consistente cuasi-cuadrática. La masa del
        # jacobiano dinámico además estabiliza el Newton sin necesidad de
        # globalización en la mayoría de los casos (ver auditoría fase A).
        self.line_search = bool(line_search)
        # Corrector compartido (ADR 0015): bucle de Newton, backend
        # algebraico con degradación a LU, Newton modificado y line search.
        # Sin línea por iteración: el solver registra una por paso.
        self.corrector = NewtonCorrector(
            self.convergence,
            max_iter=self.max_iter,
            is_symmetric=domain_is_symmetric(assembler.domain),
            is_positive_definite=True,
            linear_algebra=self.linear_algebra,
            freeze_tangent_after_iter=self.freeze_tangent_after_iter,
            line_search=self.line_search,
            verbose=False,
            near_nullspace=assembler.near_nullspace,
            # Simetría antes de cada factorización fresca (ADR 0047, punto 5).
            symmetry=assembler.tangent_symmetry,
        )

    def _begin_trace(self) -> None:
        super()._begin_trace()
        self.n_subdivisions = 0
        self.n_revisions = 0

    def _advance(self, attempt, state: dict, t_to: float, level: int = 0):
        """Avanza de ``state["t"]`` a ``t_to`` con ``attempt(state, t_to)``
        (un paso de Newton); si no converge, lo repite en dos mitades hasta
        ``max_subdivisions`` niveles (paso adaptativo).

        Devuelve ``(estado, res, último_bueno)``: el estado en ``t_to`` (o
        ``None`` si no se llegó), el resultado del último Newton y el último
        estado convergido (en ``t_to`` si se llegó)."""
        res, new = attempt(state, t_to)
        if new is not None:
            return new, res, new
        if level >= self.max_subdivisions:
            return None, res, state
        if level == 0:
            _log.warning(
                f"{type(self).__name__}: el paso hasta t={t_to:.4e} no converge "
                f"({res.failure_reason()}); se subdivide (hasta Δt/{2 ** self.max_subdivisions}).")
        self.n_subdivisions += 1
        t_mid = 0.5 * (state["t"] + t_to)
        mid, res1, good1 = self._advance(attempt, state, t_mid, level + 1)
        if mid is None:
            return None, res1, good1
        end, res2, good2 = self._advance(attempt, mid, t_to, level + 1)
        if end is None:
            return None, res2, good2
        return end, res2, end

    def _fail_step(self, trace, state, good, res, t_next, message: str) -> "SolverDivergedError":
        """Excepción tipada de un paso que no convergió ni subdividido; con
        un subpaso convergido fuera de la malla, el resultado parcial termina
        en él (el estado que guardan los elementos)."""
        if good["t"] > state["t"]:
            trace.store_substep(good["t"], good["u"], good["v"], good["a"],
                                F_ext=good["F_raw"], F_int=good["F_int"])
        subdiv = (f" ni subdividido hasta Δt/{2 ** self.max_subdivisions}"
                  if self.max_subdivisions else "")
        return trace.fail(res.divergence_error(
            last_load_factor=t_next,
            extra_message=f"{message}{subdiv}; último estado convergido en t={good['t']:.4e}.",
        ), t_next)

    @releases_corrector
    def solve(self) -> TransientResult:
        self._begin_trace()
        _log.info("--- INICIANDO SOLVER NEWMARK NO LINEAL (Newton dentro de Newmark) ---")

        # Disparar el build de topología del assembler antes de leer ndof.
        # `assembler.ndof` solo se rellena tras un primer ensamblaje.
        if self.assembler.domain.total_dofs == 0:
            self.assembler.domain.generate_equation_numbers()
        ndof = self.assembler.domain.total_dofs

        # Reducción por Dirichlet / MPC (ADR 0004): ``u = T·u_free + g``,
        # ``u̇ = T·u̇_free``, ``ü = T·ü_free``. Trabajar con la incógnita
        # reducida y reconstruir los vectores completos con ``T`` cubre a la
        # vez los apoyos (fila nula + g) y las restricciones lineales con
        # maestros (fila con los coeficientes α_si); actualizar sólo
        # ``free_dofs`` dejaba los esclavos congelados y el Newton no podía
        # anular el residuo con MPC (auditoría 2026-09-22).
        cs = self.assembler.constraint_set
        T_op, g_vec = cs.build(ndof)
        free_dofs = cs.free_dofs(ndof)
        n_free = T_op.shape[1]

        # Condiciones iniciales del usuario proyectadas sobre la variedad de
        # restricciones ANTES de cualquier ensamblaje: se conservan sus
        # componentes libres y los DOFs no libres se reconstruyen (apoyo
        # constante ⇒ g; esclavo ⇒ combinación de maestros; si el valor dado
        # en un esclavo incumple su MPC, se avisa en el log). Ensamblar
        # ``F_int(u₀)`` antes de imponer ``g`` daba ü₀ inconsistente con
        # apoyos prescritos no nulos.
        u0_global = initial_vector(self.u0, ndof, "u0", type(self).__name__)
        udot0_global = initial_vector(self.u0_dot, ndof, "u0_dot", type(self).__name__)
        u_total = np.asarray(T_op @ u0_global[free_dofs] + g_vec, dtype=float)
        udot_total = np.asarray(T_op @ udot0_global[free_dofs], dtype=float)
        warn_initial_conditions_off_constraints(
            T_op, g_vec, free_dofs, self.u0, self.u0_dot, type(self).__name__,
            self.assembler.domain,
        )

        # Masa (constante).
        M = self.assembler.assemble_mass_matrix(lumping=self.lumping)

        # Sistema no lineal en u_0 para obtener K_0 (Rayleigh) y F_int(u_0).
        try:
            K_0, F_int = self.assembler.assemble_non_linear_system(u_total)
        except InadmissibleIterateError as exc:
            # Fuera del corrector (ADR 0049, punto 11; H4 y K10).
            raise initial_state_error(self, exc, self.t_start) from exc
        self._check_initial_equilibrium(T_op, T_op.T @ F_int, K_0, u_total)

        alpha_r, beta_r = self.rayleigh_coefficients
        reject_stiffness_damping_with_large_rotations(
            self.assembler.domain, beta_r, type(self).__name__)
        C = alpha_r * M + beta_r * K_0

        # Reducción de las matrices invariantes en el tiempo.
        M_red = reduce_matrix(M, T_op)
        if alpha_r != 0.0 or beta_r != 0.0:
            C_red = reduce_matrix(C, T_op)
        else:
            C_red = sp.csr_matrix(M_red.shape)

        # Aceleración inicial consistente: M·ü₀ = F_ext(0) - F_int(u₀) - C·u̇₀.
        F0_raw, F0_global = self._external_load(self.t_start, ndof)
        rhs0 = T_op.T @ (F0_global - F_int - C @ udot_total)
        props_M = StiffnessProperties(
            is_symmetric=domain_is_symmetric(self.assembler.domain),
            is_positive_definite=True,
            size=n_free,
            near_nullspace=self.assembler.near_nullspace,
        )
        M_solver = select_solver(props_M, override=self.linear_algebra)
        uddot_free = self._carried_acceleration(free_dofs)
        if uddot_free is None:
            uddot_free = initial_acceleration(
                M_solver, M_red, reduce_matrix(K_0, T_op), rhs0, type(self).__name__,
                domain=self.assembler.domain, free_dofs=free_dofs,
                force_scale=float(np.linalg.norm(T_op.T @ F0_global))
                + float(np.linalg.norm(T_op.T @ F_int)))
        uddot_total = np.asarray(T_op @ uddot_free, dtype=float)

        # Historiales.
        dt = self.dt
        beta = self.beta
        gamma = self.gamma
        n_steps = self._number_of_steps(dt)
        t_history = transient_time_grid(self.t_start, n_steps, dt)
        trace = mechanical_trace(self, t_history, ndof, alpha_r, beta_r, M=M, C=C)
        trace.converged(0, self.t_start, u_total)
        trace.store(0, u_total, udot_total, uddot_total, F_ext=F0_raw, F_int=F_int)

        def attempt(state, t_to):
            """Un paso de Newton de ``state["t"]`` a ``t_to`` (``h = t_to − t``)."""
            h = t_to - state["t"]
            # Gancho de inicio de paso (ADR 0020, P5) con el estado
            # convergido del paso anterior. Mismo protocolo que los solvers
            # estáticos.
            self.assembler.prepare_all_steps(state["u"], pseudo_time_increment=h)
            # Predictores Newmark.
            u_pred = state["u"] + h * state["v"] + 0.5 * h * h * (1.0 - 2.0 * beta) * state["a"]
            udot_pred = state["v"] + h * (1.0 - gamma) * state["a"]
            F_raw, F_next = self._external_load(t_to, ndof)

            def residual(F_int_at, udot_at, uddot_at):
                return F_next - F_int_at - C @ udot_at - M @ uddot_at

            # Corrector compartido (ADR 0015): un ensamblaje por iteración,
            # convergencia evaluada ANTES de resolver con el par
            # (‖R(u_k)‖, ‖δu_{k−1}‖) y commit del estado trial del ensamblaje
            # convergido. El Newton arranca en ü^(0) = ü_n (continuidad).
            problem = _DynamicNewtonProblem(
                self.assembler, T_op, free_dofs, M, C, M_red, C_red,
                u_pred, udot_pred, beta * h * h, gamma * h, F_next, residual,
            )
            res = self.corrector.run(problem, problem.initial_iterate(state["a_free"]))
            self.n_revisions += res.n_revisions
            if not res.converged:
                return res, None
            u_n, v_n, a_n, a_free_n = res.x
            return res, dict(u=u_n, v=v_n, a=a_n, a_free=a_free_n, t=t_to,
                             F_int=res.state[1], F_ext=F_next, F_raw=F_raw)

        state = dict(u=u_total, v=udot_total, a=uddot_total, a_free=uddot_free,
                     t=self.t_start, F_int=F_int, F_ext=F0_global, F_raw=F0_raw)
        for step in range(n_steps):
            t_next = t_history[step + 1]
            before = self.n_subdivisions
            rev_before = self.n_revisions
            new, res, good = self._advance(attempt, state, t_next)
            if new is None:
                # Excepción tipada (ADR 0011) con el historial hasta el último
                # estado convergido (ADR 0025).
                raise self._fail_step(trace, state, good, res, t_next, (
                    f"NewtonNewmarkSolver: paso {step+1} (t={t_next:.4e}) no "
                    f"convergió en {self.max_iter} iteraciones; "
                    f"line_search={'on' if self.line_search else 'off'}; "
                    f"último α={res.last_alpha:.3f}"))
            state = new
            _log.info(
                f"  [PASO {step+1}/{n_steps}] t={t_next:.4e} | "
                f"iter={res.n_solves}{revision_note(self.n_revisions - rev_before)} | "
                f"R/tol_F={res.last_conv.ratio_force:.2e}"
                + (f" | subdividido ({self.n_subdivisions - before})"
                   if self.n_subdivisions > before else "")
            )
            u_total = state["u"]
            trace.converged(step + 1, t_next, u_total)
            trace.store(step + 1, u_total, state["v"], state["a"], F_ext=state["F_raw"],
                        F_int=state["F_int"])

        _log.info(f"  -> {n_steps} pasos completados (no lineal). "
                  f"Rayleigh: α={alpha_r:.4e}, β={beta_r:.4e}.")

        return trace.finish()


def _hht_autoderive_beta_gamma(alpha: float) -> tuple[float, float]:
    """Auto-derivación de β, γ desde α para HHT-α (Hilber 1977).

    Preserva orden 2 de precisión y estabilidad incondicional:
        β = (1 − α)² / 4
        γ = (1 − 2α) / 2
    Con α=0 recupera Newmark trapezoidal (β=1/4, γ=1/2).
    """
    beta = (1.0 - alpha) ** 2 / 4.0
    gamma = (1.0 - 2.0 * alpha) / 2.0
    return beta, gamma


@SolverRegistry.register
class HHTSolver(NewmarkSolver):
    """Análisis dinámico transitorio lineal por Hilber-Hughes-Taylor α (1977).

    Variante de :class:`NewmarkSolver` con **disipación numérica controlada**
    en altas frecuencias. La ecuación de equilibrio temporal evalúa fuerzas
    elásticas, viscosas y externas en un instante intermedio ``t_{n+1−α}``,
    mientras la fuerza inercial se mantiene en ``t_{n+1}``:

    .. math::

        \\mathbf M\\,\\ddot{\\mathbf u}_{n+1}
          + (1+\\alpha)\\mathbf C\\dot{\\mathbf u}_{n+1} - \\alpha\\mathbf C\\dot{\\mathbf u}_n
          + (1+\\alpha)\\mathbf K\\mathbf u_{n+1} - \\alpha\\mathbf K\\mathbf u_n
          = (1+\\alpha)\\mathbf F_{n+1} - \\alpha\\mathbf F_n

    Para preservar segundo orden y estabilidad incondicional, ``β`` y ``γ``
    se auto-derivan desde ``α`` (Hilber 1977): ``β=(1−α)²/4, γ=(1−2α)/2``.
    Con ``α=0`` recupera Newmark trapezoidal exactamente.

    Parameters
    ----------
    alpha : float, default −0.05
        Parámetro HHT en [−1/3, 0]. Valor canónico ``−0.05`` (Hilber 1977,
        Abaqus, OpenSees). ``α=0`` → sin disipación numérica. ``α=−1/3`` →
        disipación máxima manteniendo orden 2. Radio espectral en alta
        frecuencia: ``ρ_∞ = (1+α)/(1−α)``.
    beta, gamma : float or None
        Si ``None`` (default), se autoderivan desde ``alpha``. Override
        explícito posible pero no recomendado: combinaciones arbitrarias
        pueden perder estabilidad incondicional u orden 2.
    (resto heredado de NewmarkSolver — ver docstring del padre)

    Notes
    -----
    La matriz efectiva ``A_eff = M + (1+α)γΔt·C + (1+α)βΔt²·K`` es constante
    (depende solo de M, C, K y de los coeficientes) y se factoriza una sola
    vez al inicio. Cada paso temporal es una resolución triangular barata,
    igual que `NewmarkSolver`.

    Ver ``docs/specs/HHTSolver.md``.
    """
    # Campos que resuelve (ADR 0049, D13); cada solver registrado lo
    # declara en su propio cuerpo.
    FIELDS = frozenset({MECHANICAL_FIELD})

    #: Rigidez fija (ADR 0043, «Consecuencias»): ``True`` si el análisis usa una
    #: rigidez que no se actualiza con el estado; entonces rechaza las leyes de
    #: interfaz unilaterales (el contacto). Lo exige el barrido de solvers.
    FIXED_STIFFNESS = True
    #: Presión seguidora (ADR 0047, punto 6), declarada en el cuerpo de la
    #: clase (no se hereda): todavía no la admite; la guarda de cada vía de
    #: entrada de la carga lo dice en voz alta.
    FOLLOWER_LOADS = False

    def __init__(
        self,
        assembler,
        t_end: Annotated[float, Positive],
        dt: Annotated[float, Positive],
        *,
        alpha: float = -0.05,
        beta: Annotated[float | None, NEWMARK_BETA] = None,
        gamma: float | None = None,
        rayleigh: dict | None = None,
        u0: np.ndarray | None = None,
        u0_dot: np.ndarray | None = None,
        F_func: Callable[[float], np.ndarray] | None = None,
        linear_algebra: str = "auto",
        lumping: str = "consistent",
        record_internal_forces: bool = False,
    ):
        if not (-1.0 / 3.0 - _HHT_ALPHA_TOL <= alpha <= 0.0 + _HHT_ALPHA_TOL):
            raise InvalidParameterError(
                f"alpha={alpha} fuera del rango [-1/3, 0]. "
                "Valores fuera de este rango pierden estabilidad incondicional u orden 2."
            )
        beta_eff, gamma_eff = _hht_autoderive_beta_gamma(alpha)
        if beta is not None or gamma is not None:
            # Override explícito de la autoderivación Hilber 1977: la propiedad
            # "estabilidad incondicional + orden 2" sólo se preserva con
            # β=(1-α)²/4, γ=(1-2α)/2. Cualquier otra combinación queda fuera
            # del régimen probado; avisamos en lugar de fallar silenciosamente.
            override_note = (
                f"HHTSolver: override explícito de beta/gamma "
                f"(beta={beta}, gamma={gamma}) reemplaza los valores "
                f"autoderivados desde alpha={alpha} "
                f"(β={beta_eff}, γ={gamma_eff}). Combinaciones distintas "
                "de las Hilber 1977 (β=(1-α)²/4, γ=(1-2α)/2) pueden romper "
                "la estabilidad incondicional o el orden 2.")
        else:
            override_note = None
        if beta is not None:
            beta_eff = float(beta)
        if gamma is not None:
            gamma_eff = float(gamma)

        super().__init__(
            assembler, t_end, dt,
            beta=beta_eff, gamma=gamma_eff, rayleigh=rayleigh,
            u0=u0, u0_dot=u0_dot, F_func=F_func,
            linear_algebra=linear_algebra, lumping=lumping,
            record_internal_forces=record_internal_forces,
        )
        self.alpha = float(alpha)
        if override_note is not None:
            # En el registro, después de las comprobaciones del constructor
            # (revisión del diff del paso 4a del ADR 0049, L8).
            _log.warning(override_note)

    def solve(self) -> TransientResult:
        self._begin_trace()
        _log.info(f"--- INICIANDO SOLVER HHT-α (alpha={self.alpha:.4f}) ---")

        # El contacto requiere un análisis no lineal (ADR 0043).
        ensure_no_unilateral_interfaces(self.assembler.domain, type(self).__name__, "transient")
        # K y la constante de la base de linealización (ADR 0048).
        base = start_analysis(self, self.assembler, self._continued, kind="transient")
        self.linearization = base
        K = base.K
        M = self.assembler.assemble_mass_matrix(lumping=self.lumping)

        alpha_r, beta_r = self.rayleigh_coefficients
        C = alpha_r * M + beta_r * K

        cs = self.assembler.constraint_set
        T, g = cs.build(self.assembler.ndof)
        free_dofs = cs.free_dofs(self.assembler.ndof)

        K_red = reduce_matrix(K, T)
        M_red = reduce_matrix(M, T)
        C_red = reduce_matrix(C, T) if (alpha_r != 0.0 or beta_r != 0.0) \
                else sp.csr_matrix(K_red.shape)
        # Término constante: apoyos prescritos y fuerzas internas de la base
        # (spec NewmarkSolver §7). Con F_int,lin = F_int(u_b) + K_b·(u − u_b),
        # sus pesos (1+α) y −α suman 1: entra una sola vez, como K·g (con la
        # ponderada sólo por 1+α, 11 % de error a α = −0.1, calculado por el
        # teórico).
        F_dir = base_constant(base, T, g)
        # Aviso (f): autovalores negativos de K_b, antes de factorizar A_eff.
        inertia = warn_unstable_base(type(self).__name__, base, K_red, T,
                                     self.assembler.domain, self._continued,
                                     self.linear_algebra)

        ndof = self.assembler.ndof
        n_free = K_red.shape[0]

        u0_global = initial_vector(self.u0, ndof, "u0", type(self).__name__)
        u0_dot_global = initial_vector(self.u0_dot, ndof, "u0_dot", type(self).__name__)
        u_free = u0_global[free_dofs].copy()
        udot_free = u0_dot_global[free_dofs].copy()
        warn_initial_conditions_off_constraints(
            T, g, free_dofs, self.u0, self.u0_dot, type(self).__name__,
            self.assembler.domain,
        )

        F0_raw, F0_global = self._external_load(self.t_start, ndof)
        F0_red = T.T @ F0_global
        self._check_initial_equilibrium(T, K_red @ u_free + F_dir, K, T @ u_free + g)

        # Aceleración inicial consistente con la ecuación de movimiento en t=0
        # (idéntica a Newmark: no involucra α porque no hay paso anterior).
        rhs0 = F0_red - F_dir - C_red @ udot_free - K_red @ u_free
        props_M = StiffnessProperties(
            is_symmetric=domain_is_symmetric(self.assembler.domain),
            is_positive_definite=True,
            size=n_free,
            near_nullspace=self.assembler.near_nullspace,
        )
        M_solver = select_solver(props_M, override=self.linear_algebra)
        uddot_free = self._carried_acceleration(free_dofs, rayleigh=(alpha_r, beta_r))
        if uddot_free is None:
            uddot_free = initial_acceleration(
                M_solver, M_red, K_red, rhs0, type(self).__name__,
                domain=self.assembler.domain, free_dofs=free_dofs,
                force_scale=float(np.linalg.norm(F0_red - F_dir))
                + float(np.linalg.norm(K_red @ u_free)))

        # Sistema efectivo HHT-α: A_eff = M + (1+α)γΔt·C + (1+α)βΔt²·K.
        # Constante en el tiempo → factorización única reutilizable.
        alpha_hht = self.alpha
        one_plus_alpha = 1.0 + alpha_hht
        dt = self.dt
        beta = self.beta
        gamma = self.gamma
        A_eff = (M_red
                 + one_plus_alpha * gamma * dt * C_red
                 + one_plus_alpha * beta * dt * dt * K_red).tocsr()
        # Definida positiva sólo si la base lo es: con autovalores negativos
        # (aviso (f)) A_eff deja de serlo con Δt grande (revisión del diff de
        # B-ii, hallazgo 2).
        props_A = StiffnessProperties(
            is_symmetric=domain_is_symmetric(self.assembler.domain),
            is_positive_definite=definite_base(inertia),
            size=n_free,
            near_nullspace=self.assembler.near_nullspace,
        )
        A_solver = select_solver(props_A, override=self.linear_algebra)
        A_factor = A_solver.factorize(A_eff)

        n_steps = self._number_of_steps(dt)
        t_history = transient_time_grid(self.t_start, n_steps, dt)
        trace = mechanical_trace(self, t_history, ndof, alpha_r, beta_r, M=M, C=C, base=base)
        u0_total = T @ u_free + g
        trace.converged(0, self.t_start, u0_total)
        trace.store(0, u0_total, T @ udot_free, T @ uddot_free, F_ext=F0_raw)

        half_dt2 = 0.5 * dt * dt
        one_minus_2beta = 1.0 - 2.0 * beta
        one_minus_gamma = 1.0 - gamma
        beta_dt2 = beta * dt * dt
        gamma_dt = gamma * dt

        # Cache de F_n (carga del paso anterior) para los términos α·F_n.
        F_n_red = F0_red

        for step in range(n_steps):
            t_next = t_history[step + 1]

            # Predictores Newmark (idénticos al padre).
            u_pred = u_free + dt * udot_free + half_dt2 * one_minus_2beta * uddot_free
            udot_pred = udot_free + dt * one_minus_gamma * uddot_free

            # u_n, u̇_n son el estado al inicio del paso (antes del avance).
            u_n = u_free
            udot_n = udot_free

            F_raw, F_global = self._external_load(t_next, ndof)
            F_next_red = T.T @ F_global

            # RHS HHT-α: (1+α)·F_{n+1} − α·F_n − F_dir
            #            − (1+α)·C·ũ̇ + α·C·u̇_n
            #            − (1+α)·K·ũ + α·K·u_n
            rhs = (one_plus_alpha * F_next_red - alpha_hht * F_n_red
                   - F_dir
                   - one_plus_alpha * (C_red @ udot_pred) + alpha_hht * (C_red @ udot_n)
                   - one_plus_alpha * (K_red @ u_pred) + alpha_hht * (K_red @ u_n))

            uddot_free = A_factor.solve(rhs)

            # Correctores Newmark.
            u_free = u_pred + beta_dt2 * uddot_free
            udot_free = udot_pred + gamma_dt * uddot_free

            u_total = T @ u_free + g
            trace.converged(step + 1, t_next, u_total)
            trace.store(step + 1, u_total, T @ udot_free, T @ uddot_free, F_ext=F_raw)

            F_n_red = F_next_red

        _log.info(f"  -> {n_steps} pasos completados (HHT-α). "
                   f"alpha={alpha_hht:.4f}, ρ_∞={(one_plus_alpha)/(1.0-alpha_hht):.4f}. "
                   f"Rayleigh: α={alpha_r:.4e}, β={beta_r:.4e}.")

        return trace.finish()


@SolverRegistry.register
class NewtonHHTSolver(NewtonNewmarkSolver):
    """Análisis dinámico transitorio **no lineal** por HHT-α + Newton.

    Variante de :class:`NewtonNewmarkSolver` que aplica el esquema temporal
    HHT-α al residuo dinámico no lineal. Residuo y jacobiano modificados:

    .. math::

        \\mathbf R(\\ddot{\\mathbf u}_{n+1}) =
          (1+\\alpha)\\mathbf F_{n+1} - \\alpha\\mathbf F_n
          - [(1+\\alpha)\\mathbf F_\\text{int}(\\mathbf u_{n+1}) - \\alpha\\mathbf F_\\text{int}(\\mathbf u_n)]
          - [(1+\\alpha)\\mathbf C\\dot{\\mathbf u}_{n+1} - \\alpha\\mathbf C\\dot{\\mathbf u}_n]
          - \\mathbf M\\ddot{\\mathbf u}_{n+1}

    .. math::

        \\mathbf J = \\mathbf M + (1+\\alpha)\\gamma\\Delta t\\,\\mathbf C
                                  + (1+\\alpha)\\beta\\Delta t^2\\,\\mathbf K_\\text{t}

    Todo lo demás (criterio de convergencia, line search opt-in, telemetría
    tipada, commit/rollback de estado, Rayleigh con K_0 constante) se hereda
    de ``NewtonNewmarkSolver`` sin cambios.

    Parameters
    ----------
    alpha : float, default −0.05
        Parámetro HHT (ver `HHTSolver`).
    beta, gamma : float or None
        Auto-derivados desde alpha si `None`.
    (resto heredado de NewtonNewmarkSolver)

    Notes
    -----
    Con materiales lineales, este solver reproduce exactamente `HHTSolver`
    (el residuo de Newton se anula en una iteración). Validado en tests.

    Ver ``docs/specs/HHTSolver.md``.
    """
    # Campos que resuelve (ADR 0049, D13); cada solver registrado lo
    # declara en su propio cuerpo.
    FIELDS = frozenset({MECHANICAL_FIELD})

    #: Rigidez fija (ADR 0043, «Consecuencias»): ``True`` si el análisis usa una
    #: rigidez que no se actualiza con el estado; entonces rechaza las leyes de
    #: interfaz unilaterales (el contacto). Lo exige el barrido de solvers.
    FIXED_STIFFNESS = False
    #: Presión seguidora (ADR 0047, punto 6), declarada en el cuerpo de la
    #: clase (no se hereda): todavía no la admite; la guarda de cada vía de
    #: entrada de la carga lo dice en voz alta.
    FOLLOWER_LOADS = False

    def __init__(
        self,
        assembler,
        t_end: Annotated[float, Positive],
        dt: Annotated[float, Positive],
        *,
        alpha: float = -0.05,
        convergence: ConvergenceCriterion | None = None,
        max_iter: int = 20,
        freeze_tangent_after_iter: int | None = None,
        line_search: bool = False,
        beta: Annotated[float | None, NEWMARK_BETA] = None,
        gamma: float | None = None,
        rayleigh: dict | None = None,
        u0: np.ndarray | None = None,
        u0_dot: np.ndarray | None = None,
        F_func: Callable[[float], np.ndarray] | None = None,
        linear_algebra: str = "auto",
        lumping: str = "consistent",
        record_internal_forces: bool = False,
        max_subdivisions: Annotated[int, _SUBDIVISIONS] = 6,
    ):
        if not (-1.0 / 3.0 - _HHT_ALPHA_TOL <= alpha <= 0.0 + _HHT_ALPHA_TOL):
            raise InvalidParameterError(
                f"alpha={alpha} fuera del rango [-1/3, 0]. "
                "Valores fuera de este rango pierden estabilidad incondicional u orden 2."
            )
        beta_eff, gamma_eff = _hht_autoderive_beta_gamma(alpha)
        if beta is not None or gamma is not None:
            # Mismo aviso que HHTSolver (override fuera del régimen Hilber 1977).
            override_note = (
                f"NewtonHHTSolver: override explícito de beta/gamma "
                f"(beta={beta}, gamma={gamma}) reemplaza los valores "
                f"autoderivados desde alpha={alpha} "
                f"(β={beta_eff}, γ={gamma_eff}). Combinaciones distintas "
                "de las Hilber 1977 (β=(1-α)²/4, γ=(1-2α)/2) pueden romper "
                "la estabilidad incondicional o el orden 2.")
        else:
            override_note = None
        if beta is not None:
            beta_eff = float(beta)
        if gamma is not None:
            gamma_eff = float(gamma)

        super().__init__(
            assembler, t_end, dt,
            convergence=convergence, max_iter=max_iter,
            freeze_tangent_after_iter=freeze_tangent_after_iter,
            line_search=line_search,
            beta=beta_eff, gamma=gamma_eff, rayleigh=rayleigh,
            u0=u0, u0_dot=u0_dot, F_func=F_func,
            linear_algebra=linear_algebra, lumping=lumping,
            record_internal_forces=record_internal_forces,
            max_subdivisions=max_subdivisions,
        )
        self.alpha = float(alpha)
        if override_note is not None:
            _log.warning(override_note)        # L8, como HHTSolver

    @releases_corrector
    def solve(self) -> TransientResult:
        self._begin_trace()
        _log.info(f"--- INICIANDO SOLVER HHT-α NO LINEAL (alpha={self.alpha:.4f}) ---")

        if self.assembler.domain.total_dofs == 0:
            self.assembler.domain.generate_equation_numbers()
        ndof = self.assembler.domain.total_dofs

        # Reducción por Dirichlet / MPC y proyección de las condiciones
        # iniciales sobre la variedad de restricciones antes de ensamblar.
        # Ver NewtonNewmarkSolver.solve para la justificación.
        cs = self.assembler.constraint_set
        T_op, g_vec = cs.build(ndof)
        free_dofs = cs.free_dofs(ndof)
        n_free = T_op.shape[1]

        u0_global = initial_vector(self.u0, ndof, "u0", type(self).__name__)
        udot0_global = initial_vector(self.u0_dot, ndof, "u0_dot", type(self).__name__)
        u_total = np.asarray(T_op @ u0_global[free_dofs] + g_vec, dtype=float)
        udot_total = np.asarray(T_op @ udot0_global[free_dofs], dtype=float)
        warn_initial_conditions_off_constraints(
            T_op, g_vec, free_dofs, self.u0, self.u0_dot, type(self).__name__,
            self.assembler.domain,
        )

        M = self.assembler.assemble_mass_matrix(lumping=self.lumping)

        try:
            K_0, F_int = self.assembler.assemble_non_linear_system(u_total)
        except InadmissibleIterateError as exc:
            # Fuera del corrector (ADR 0049, punto 11; H4 y K10).
            raise initial_state_error(self, exc, self.t_start) from exc
        self._check_initial_equilibrium(T_op, T_op.T @ F_int, K_0, u_total)

        alpha_r, beta_r = self.rayleigh_coefficients
        reject_stiffness_damping_with_large_rotations(
            self.assembler.domain, beta_r, type(self).__name__)
        C = alpha_r * M + beta_r * K_0

        M_red = reduce_matrix(M, T_op)
        if alpha_r != 0.0 or beta_r != 0.0:
            C_red = reduce_matrix(C, T_op)
        else:
            C_red = sp.csr_matrix(M_red.shape)

        F0_raw, F0_global = self._external_load(self.t_start, ndof)
        rhs0 = T_op.T @ (F0_global - F_int - C @ udot_total)
        props_M = StiffnessProperties(
            is_symmetric=domain_is_symmetric(self.assembler.domain),
            is_positive_definite=True,
            size=n_free,
            near_nullspace=self.assembler.near_nullspace,
        )
        M_solver = select_solver(props_M, override=self.linear_algebra)
        uddot_free = self._carried_acceleration(free_dofs)
        if uddot_free is None:
            uddot_free = initial_acceleration(
                M_solver, M_red, reduce_matrix(K_0, T_op), rhs0, type(self).__name__,
                domain=self.assembler.domain, free_dofs=free_dofs,
                force_scale=float(np.linalg.norm(T_op.T @ F0_global))
                + float(np.linalg.norm(T_op.T @ F_int)))
        uddot_total = np.asarray(T_op @ uddot_free, dtype=float)

        # Estado del paso anterior (al inicio del análisis: instante 0).
        # Usado en los términos α·X_n de HHT.
        F_int_prev = F_int.copy()
        udot_prev = udot_total.copy()
        F_prev_global = F0_global.copy()

        dt = self.dt
        beta = self.beta
        gamma = self.gamma
        alpha_hht = self.alpha
        one_plus_alpha = 1.0 + alpha_hht
        n_steps = self._number_of_steps(dt)
        t_history = transient_time_grid(self.t_start, n_steps, dt)
        trace = mechanical_trace(self, t_history, ndof, alpha_r, beta_r, M=M, C=C)
        trace.converged(0, self.t_start, u_total)
        trace.store(0, u_total, udot_total, uddot_total, F_ext=F0_raw, F_int=F_int)

        def attempt(state, t_to):
            """Un paso HHT-α de ``state["t"]`` a ``t_to``; los términos α·X_n
            son los del estado de partida (el inicio del paso o del subpaso)."""
            h = t_to - state["t"]
            # Gancho de inicio de paso (ADR 0020, P5) con el estado
            # convergido del paso anterior, como en NewtonNewmarkSolver.
            self.assembler.prepare_all_steps(state["u"], pseudo_time_increment=h)
            u_pred = state["u"] + h * state["v"] + 0.5 * h * h * (1.0 - 2.0 * beta) * state["a"]
            udot_pred = state["v"] + h * (1.0 - gamma) * state["a"]
            F_raw, F_next = self._external_load(t_to, ndof)
            F_prev, F_int_n, udot_n = state["F_ext"], state["F_int"], state["v"]

            def residual(F_int_at, udot_at, uddot_at):
                # Residuo HHT-α no lineal:
                # R = (1+α)·F_{n+1} − α·F_n
                #     − [(1+α)·F_int(u_{n+1}) − α·F_int_n]
                #     − [(1+α)·C·u̇_{n+1} − α·C·u̇_n]
                #     − M·ü_{n+1}
                return (one_plus_alpha * F_next - alpha_hht * F_prev
                        - one_plus_alpha * F_int_at + alpha_hht * F_int_n
                        - one_plus_alpha * (C @ udot_at) + alpha_hht * (C @ udot_n)
                        - M @ uddot_at)

            # Corrector compartido (ADR 0015); jacobiano
            # J = M + (1+α)·γΔt·C + (1+α)·βΔt²·K_t.
            problem = _DynamicNewtonProblem(
                self.assembler, T_op, free_dofs, M, C, M_red, C_red,
                u_pred, udot_pred, beta * h * h, gamma * h, F_next, residual,
                jac_scale=one_plus_alpha,
            )
            res = self.corrector.run(problem, problem.initial_iterate(state["a_free"]))
            self.n_revisions += res.n_revisions
            if not res.converged:
                return res, None
            u_n, v_n, a_n, a_free_n = res.x
            return res, dict(u=u_n, v=v_n.copy(), a=a_n, a_free=a_free_n, t=t_to,
                             F_int=res.state[1], F_ext=F_next, F_raw=F_raw)

        state = dict(u=u_total, v=udot_total, a=uddot_total, a_free=uddot_free,
                     t=self.t_start, F_int=F_int_prev, F_ext=F_prev_global, F_raw=F0_raw)
        for step in range(n_steps):
            t_next = t_history[step + 1]
            before = self.n_subdivisions
            rev_before = self.n_revisions
            new, res, good = self._advance(attempt, state, t_next)
            if new is None:
                raise self._fail_step(trace, state, good, res, t_next, (
                    f"NewtonHHTSolver (alpha={alpha_hht:.4f}): "
                    f"paso {step+1} (t={t_next:.4e}) no convergió en "
                    f"{self.max_iter} iteraciones; "
                    f"line_search={'on' if self.line_search else 'off'}"))
            state = new
            _log.info(
                f"  [PASO {step+1}/{n_steps}] t={t_next:.4e} | "
                f"iter={res.n_solves}{revision_note(self.n_revisions - rev_before)} | "
                f"R/tol_F={res.last_conv.ratio_force:.2e}"
                + (f" | subdividido ({self.n_subdivisions - before})"
                   if self.n_subdivisions > before else "")
            )
            u_total = state["u"]
            trace.converged(step + 1, t_next, u_total)
            trace.store(step + 1, u_total, state["v"], state["a"], F_ext=state["F_raw"],
                        F_int=state["F_int"])

        _log.info(f"  -> {n_steps} pasos completados (HHT-α no lineal). "
                  f"Rayleigh: α={alpha_r:.4e}, β={beta_r:.4e}.")

        return trace.finish()
