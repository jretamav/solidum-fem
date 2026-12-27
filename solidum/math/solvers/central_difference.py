# solidum_fem/solidum/math/solvers/central_difference.py
"""``CentralDifferenceSolver`` — integración explícita por diferencias centradas
para ``M·ü + C·u̇ + K·u = F(t)`` (ADR 0009 fase 5).

Esquema **explícito de segundo orden** (sin amortiguamiento; con Rayleigh la
fuerza viscosa se evalúa en ``v_{n+1/2}`` a la Belytschko y el orden observado
cae a 1 — auditoría 2026-09-22) sin sistema lineal a resolver en cada
paso — la única "inversión" es ``M⁻¹``, trivial cuando M es diagonal
(ADR 0009 fase 2, mass lumping). Apropiado para:

- Wave propagation en sólidos (ondas elásticas, impacto).
- Dinámica no lineal de respuesta rápida (rotura por impacto, explosión).
- Problemas donde el paso temporal Δt natural cae por debajo del paso de
  estabilidad incondicional de Newmark.

**Condición de estabilidad** (Courant-Friedrichs-Lewy, sistema no
amortiguado):

.. math:: \\Delta t \\le \\frac{2}{\\omega_\\max}

donde ``ω_max`` es la frecuencia natural máxima del sistema discreto. Para
una barra axial elástica con ``L_el = L/N`` y ``c_p = √(E/ρ)``:

.. math:: \\Delta t_\\text{crit} \\approx \\frac{L_\\text{el}}{c_p}

(condición CFL). Si se excede, la solución diverge — el solver detecta la
explosión exponencial y lanza ``RuntimeError`` con mensaje informativo.

**Esquema predictor-corrector (leapfrog Belytschko-Liu-Moran)**:

.. code-block:: text

    Inicialización:
        a_0 = M⁻¹·(F(0) − F_int(u_0) − C·v_0 − F_dir)
        v_{1/2} = v_0 + (Δt/2)·a_0

    Paso n → n+1:
        u_{n+1}   = u_n + Δt·v_{n+1/2}
        F_int_{n+1} = K·u_{n+1}    (lineal; F_int(0) va en F_dir)
                    = ensamble(u_{n+1})  (no lineal)
        a_{n+1}   = M⁻¹·(F(t_{n+1}) − F_int_{n+1} − C·v_{n+1/2} − F_dir)
        v_{n+1}   = v_{n+1/2} + (Δt/2)·a_{n+1}
        v_{n+3/2} = v_{n+1} + (Δt/2)·a_{n+1}    [para el paso siguiente]

Sin Newton interno — para problemas no lineales basta con reevaluar
``F_int(u_{n+1})`` con el estado actual; no se requiere convergencia
iterativa porque la ecuación de aceleración es explícita.

Referencias:

- Belytschko, T., Liu, W. K., Moran, B. (2014). *Nonlinear Finite Elements
  for Continua and Structures*, §6.2.
- Hughes, T. J. R. (2000). *The Finite Element Method*, §9.1.
- Crisfield, M. A. (1997). *Non-Linear Finite Element Analysis of Solids
  and Structures*, vol. 2, §24.6.
"""
from __future__ import annotations

from typing import Annotated, Callable

import numpy as np
import scipy.sparse as sp

from solidum.core.dof_names import MECHANICAL_FIELD
from solidum.constants import LUMPED_MASS_OFF_DIAGONAL_RTOL
from solidum.core.errors import InadmissibleIterateError
from solidum.bc.constraints import reduce_matrix
from solidum.math.damping import (
    reject_stiffness_damping_with_large_rotations,
    resolve_rayleigh_config,
)
from solidum.math.solvers._shared import (
    transient_time_grid,
    TransientTerminationMixin,
    _dof_labels,
    _log,
    base_constant,
    fixed_stiffness,
    initial_state_error,
    initial_vector,
    massless_error,
    mechanical_trace,
    step_exceeds_duration,
    warn_initial_conditions_off_constraints,
)
from solidum.math.solvers.diagnostics import (
    ExplicitInadmissibleStateError,
    TimeIntegrationInstabilityError,
)
from solidum.math.solvers.linearization import start_analysis, warn_unstable_base
from solidum.math.solvers.model_checks import ensure_no_unilateral_interfaces
from solidum.registry import SolverRegistry
from solidum.results import TransientResult
from solidum.core.errors import InvalidParameterError
from solidum.core.parameters import Positive, float_array


@SolverRegistry.register
class CentralDifferenceSolver(TransientTerminationMixin):
    """Integración explícita por diferencias centradas (ADR 0009 fase 5).

    Parameters
    ----------
    assembler : Assembler
        Vinculación al modelo.
    t_end : float
        Tiempo final (s).
    dt : float
        Paso temporal constante (s). Debe satisfacer la condición CFL
        ``Δt < 2/ω_max``; el solver detecta divergencia a posteriori.
    nonlinear : bool, default False
        Si ``True``, recalcula ``F_int`` cada paso vía
        ``Assembler.assemble_non_linear_system`` (descarta la tangente).
        Si ``False``, usa ``K·u`` con ``K`` constante ensamblada una vez.
    rayleigh : dict or None, default None
        Amortiguamiento Rayleigh ``C = α·M + β·K``. Mismo contrato que
        :class:`NewmarkSolver`. Con amortiguamiento, el ``Δt_crit`` cae
        ligeramente — responsabilidad del usuario.
    u0, u0_dot : np.ndarray or None
        Condiciones iniciales globales (shape ``(ndof,)``). Cero por
        defecto. Sólo se conservan sus componentes libres; los DOFs
        esclavos se reconstruyen como ``T·u0[libres] + g`` y
        ``T·u̇0[libres]`` (ADR 0004), igual que en :class:`NewmarkSolver`:
        un valor en un esclavo que incumpla su MPC se descarta con un aviso
        de log.
    F_func : callable or None
        ``F_func(t) -> np.ndarray`` evaluado en cada paso. ``None`` ⇒
        vibración libre.
    lumping : str, default "lumped"
        Masa lumped por defecto — el esquema explícito **pierde su razón
        de ser** sin M diagonal (cada paso requeriría una factorización).
        Si se pasa ``"consistent"`` el solver lanza ``ValueError``: usar
        Newmark implícito si la formulación requiere masa consistente.
    divergence_threshold : float, default 1.0e8
        Factor multiplicativo sobre la escala inicial de ``u`` por encima
        del cual se considera divergencia. Determina el momento en que se
        aborta con ``RuntimeError`` (típicamente porque ``Δt > Δt_crit``).
    linear_algebra : str, default "auto"
        El esquema explícito no factoriza nada; sólo el aviso (f) de la
        variante lineal sobre una base que lo necesita (ADR 0048 punto 9)
        factoriza una vez la rigidez de la base con el motor de esta opción.
        Con ``"iterative"`` no se factoriza y el recuento queda «no
        comprobado» en el registro (en un modelo explícito grande, la
        factorización cuesta memoria: +1.45 GB con 124 000 grados de libertad
        en 3D, *medido* por el arquitecto).

    Notes
    -----
    El solver no calcula ``Δt_crit`` automáticamente. Una estimación
    canónica por elemento es ``Δt_crit_el = L_el / c_p`` con
    ``c_p = √(E/ρ)`` (barras y sólidos 2D); el ``Δt_crit`` del sistema es
    el mínimo entre elementos.

    El esquema exige que la masa reducida ``M_red = TᵀMT`` sea
    estrictamente diagonal (umbral relativo
    ``max|fuera de la diagonal| ≤ LUMPED_MASS_OFF_DIAGONAL_RTOL · max|diagonal|``,
    independiente de las unidades). Dos causas la rompen y se rechazan con
    ``ValueError``:

    - **Restricción multipunto con varios maestros** cuyo esclavo tiene masa
      (nodo colgante ``u_h = ½·u_a + ½·u_b``, unión rígida con giro): con M
      concentrada ``TᵀMT = Σ_s m_s·T_sᵀT_s``, y una fila ``T_s`` con dos o
      más coeficientes (tras el cierre transitivo) acopla a esos maestros.
      El mensaje nombra los DOFs esclavos; usa ``NewmarkSolver`` o
      ``HHTSolver``. Las MPC de un solo maestro por esclavo (atado de nodos,
      periodicidad, apoyo oblicuo ``u_y = tanθ·u_x``) mantienen la diagonal
      y se admiten, igual que un esclavo multimaestro sin masa.
    - **Frame3D con eje oblicuo** a los globales: su masa concentrada es
      bloque-diagonal por nodo e invertir bloques 6×6 cada paso no está
      implementado.
    """
    # Campos que resuelve (ADR 0049, D13); cada solver registrado lo
    # declara en su propio cuerpo.
    FIELDS = frozenset({MECHANICAL_FIELD})

    PIPELINE_KIND = "transient"
    #: Opción booleana que vuelve no lineal al solver (ADR 0048 punto 8): con
    #: ella, ``FIXED_STIFFNESS`` es una propiedad de la instancia, y el lector
    #: YAML y los mensajes la leen sin construir el solver
    #: (``_shared.solver_fixed_stiffness``).
    FIXED_STIFFNESS_OPTION = "nonlinear"
    #: Presión seguidora (ADR 0047, punto 6), declarada en el cuerpo de la
    #: clase (no se hereda): todavía no la admite; la guarda de cada vía de
    #: entrada de la carga lo dice en voz alta.
    FOLLOWER_LOADS = False

    @property
    def FIXED_STIFFNESS(self) -> bool:  # noqa: N802 — contrato declarativo
        """Rigidez fija (ADR 0043): la versión lineal usa la de su base; con
        ``nonlinear=True`` se reevalúan las fuerzas internas en cada paso. La
        decide la regla única de la opción (``fixed_stiffness``)."""
        return fixed_stiffness(self)

    def __init__(
        self,
        assembler,
        t_end: Annotated[float, Positive],
        dt: Annotated[float, Positive],
        *,
        nonlinear: bool = False,
        rayleigh: dict | None = None,
        u0: np.ndarray | None = None,
        u0_dot: np.ndarray | None = None,
        F_func: Callable[[float], np.ndarray] | None = None,
        lumping: str = "lumped",
        divergence_threshold: float = 1.0e8,
        linear_algebra: str = "auto",
        record_internal_forces: bool = False,
    ):
        # Tipo, finitud y signo de t_end y dt: el gancho de la firma (ADR
        # 0049, punto 4).
        if lumping != "lumped":
            raise InvalidParameterError(
                f"lumping='{lumping}' no soportado. "
                f"El esquema explícito requiere M diagonal — usa "
                f"lumping='lumped' (ADR 0009 fase 2). Si la formulación "
                f"requiere masa consistente, usa NewmarkSolver implícito."
            )
        # Conversiones y lo que cruza parámetros, al construir (ADR 0049, paso 4).
        problem = step_exceeds_duration(0.0, float(t_end), float(dt))
        if problem is not None:
            raise InvalidParameterError(problem)
        # (α, β) convertidos una vez, al construir (revisión del diff del paso
        # 4a del ADR 0049, L11): los usan solve y la lectura del YAML.
        self.rayleigh_coefficients = resolve_rayleigh_config(rayleigh)
        self.assembler = assembler
        self.t_end = float(t_end)
        self.dt = float(dt)
        self.nonlinear = bool(nonlinear)
        self.u0 = None if u0 is None else float_array(u0, "u0").reshape(-1)
        self.u0_dot = None if u0_dot is None else float_array(u0_dot, "u0_dot").reshape(-1)
        self.F_func = F_func
        self.lumping = lumping
        self.divergence_threshold = float(divergence_threshold)
        # Sólo para el aviso (f) de la variante lineal (ver la clase).
        self.linear_algebra = str(linear_algebra)
        # Registro de fuerzas internas por paso (deuda #15): opt-in.
        self.record_internal_forces = bool(record_internal_forces)

    @staticmethod
    def _multi_master_slaves_with_mass(T, M) -> np.ndarray:
        """DOFs esclavos cuya fila de ``T`` tiene varios maestros y masa propia.

        Con M concentrada (diagonal), ``(TᵀMT)_jk = Σ_s M_ss·T_sj·T_sk``: sólo
        una fila de ``T`` con dos o más coeficientes no nulos (tras el cierre
        transitivo de ``ConstraintSet.build``) y ``M_ss ≠ 0`` genera términos
        fuera de la diagonal. Se usa sólo para elegir el mensaje de error.
        """
        T_csr = sp.csr_matrix(T, copy=True)
        T_csr.eliminate_zeros()
        rows = np.flatnonzero(np.diff(T_csr.indptr) >= 2)
        if rows.size == 0:
            return rows
        M_abs = abs(sp.csr_matrix(M))
        row_mass = np.asarray(M_abs.sum(axis=1)).ravel()
        return rows[row_mass[rows] > 0.0]

    @staticmethod
    def _invert_diagonal_mass(M_red: sp.spmatrix, *, T=None, M=None,
                              domain=None, free_dofs=None) -> np.ndarray:
        """Devuelve el vector ``1/diag(M_red)`` si M_red es diagonal pura.

        El esquema explícito sólo es eficiente con M estrictamente diagonal
        (ADR 0009 fase 2 garantiza esto para todos los elementos excepto
        Frame3D oblicuo). Si ``M_red`` tiene términos fuera de la diagonal
        por encima de ``LUMPED_MASS_OFF_DIAGONAL_RTOL · max|diag|`` (umbral
        puramente relativo: vale igual en un modelo a escala de 10 µm que a
        escala de metros), se rechaza con ``ValueError``.

        ``T`` y ``M`` (masa global), opcionales, sólo sirven para
        diagnosticar la causa en el mensaje: una restricción multipunto con
        varios maestros cuyo esclavo tiene masa, o, si no hay ninguna,
        Frame3D con eje oblicuo. ``domain`` permite nombrar nodo y DOF.
        """
        # Sin densificar: ``M_red`` puede tener decenas de miles de DOFs en
        # propagación de ondas y ``toarray()`` costaría O(n²) de memoria.
        M_sp = sp.csr_matrix(M_red)
        diag = np.asarray(M_sp.diagonal()).ravel()
        off = M_sp - sp.diags(diag, format="csr")
        off_max = float(np.max(np.abs(off.data))) if off.nnz else 0.0
        diag_max = float(np.max(np.abs(diag))) if diag.size else 0.0
        # Umbral relativo puro. Con ``diag_max = 0`` cualquier término fuera
        # de la diagonal se rechaza; sin ninguno actúa la comprobación de
        # diagonal no positiva de abajo.
        if off_max > LUMPED_MASS_OFF_DIAGONAL_RTOL * diag_max:
            multi = (np.empty(0, dtype=np.int64) if T is None or M is None
                     else CentralDifferenceSolver._multi_master_slaves_with_mass(T, M))
            if multi.size:
                muestra = ", ".join(_dof_labels(domain, multi[:8]))
                if multi.size > 8:
                    muestra += f", … (+{multi.size - 8})"
                raise InvalidParameterError(
                    "CentralDifferenceSolver: la masa reducida TᵀMT no es "
                    "estrictamente diagonal porque hay restricciones "
                    "multipunto con varios maestros cuyo DOF esclavo tiene "
                    f"masa ({multi.size} DOF esclavo(s): {muestra}). Con masa "
                    "concentrada, la inercia de cada uno de esos esclavos "
                    "acopla a sus maestros, y el esquema explícito exige un "
                    "solo maestro por esclavo (tras el cierre transitivo). "
                    "Usa NewmarkSolver o HHTSolver con lumping='lumped'. "
                    f"Fuera de la diagonal max = {off_max:.3e} vs diagonal "
                    f"max = {diag_max:.3e}."
                )
            raise InvalidParameterError(
                "CentralDifferenceSolver: M_lumped no es estrictamente "
                "diagonal tras reducir Dirichlet — probablemente Frame3D "
                "con eje oblicuo a globales (ADR 0009 fase 2 docs). "
                "Alinea el eje del frame con un eje global o usa "
                f"NewmarkSolver. Off-diagonal max = {off_max:.3e} vs "
                f"diag max = {diag_max:.3e}."
            )
        error = massless_error(M_sp, "CentralDifferenceSolver", "explicit_integration",
                               domain=domain, free_dofs=free_dofs)
        if error is not None:
            raise error
        if np.min(diag) < 0.0:
            raise InvalidParameterError(
                "CentralDifferenceSolver: M_lumped tiene entradas negativas en "
                f"la diagonal (min={np.min(diag):.3e}): densidad o masa de nudo "
                "negativa."
            )
        return 1.0 / diag

    def solve(self) -> TransientResult:
        self._begin_trace()
        _log.info("--- INICIANDO SOLVER CENTRAL DIFFERENCES ---")

        if not self.nonlinear:
            # El contacto requiere un análisis no lineal (ADR 0043).
            ensure_no_unilateral_interfaces(self.assembler.domain, type(self).__name__,
                                            "transient")
        # La rama lineal es la linealización en su base (ADR 0048): K y la
        # constante salen de ella (sobre una etapa no lineal, su estado final:
        # una perturbación en el tiempo). La no lineal retira la base
        # instalada y ensambla K con el estado confirmado (amortiguamiento).
        base = start_analysis(self, self.assembler, self._continued, kind="transient")
        self.linearization = base
        if base is None:
            self.assembler.assemble_system()
            K = self.assembler.K_global
        else:
            K = base.K
        M = self.assembler.assemble_mass_matrix(lumping=self.lumping)

        # Amortiguamiento Rayleigh.
        alpha_r, beta_r = self.rayleigh_coefficients
        if self.nonlinear:
            reject_stiffness_damping_with_large_rotations(
                self.assembler.domain, beta_r, type(self).__name__)

        # Reducción por Dirichlet y MPC (ADR 0004): u = T·u_libre + g.
        cs = self.assembler.constraint_set
        T, g = cs.build(self.assembler.ndof)
        free_dofs = cs.free_dofs(self.assembler.ndof)

        K_red = reduce_matrix(K, T)
        M_red = reduce_matrix(M, T)
        C_red = alpha_r * M_red + beta_r * K_red
        # Término constante de la rama lineal (F_int,lin = F_int(u_b) +
        # K_b·(u − u_b)): apoyos prescritos y fuerzas internas de la base
        # (spec NewmarkSolver §7, que vale para la diferencia central
        # lineal). En la no lineal F_dir = Tᵀ·K·g se cancela
        # (_compute_internal_forces_reduced) y F_int(u) ya trae los esfuerzos
        # iniciales.
        F_dir = T.T @ (K @ g) if base is None else base_constant(base, T, g)
        # Aviso (f) de la rama lineal: autovalores negativos de K_b. Cuesta una
        # factorización dispersa, una vez por base (el esquema explícito no
        # factoriza); si no cabe en memoria, «no comprobado» en el registro.
        warn_unstable_base(type(self).__name__, base, K_red, T, self.assembler.domain,
                           self._continued, self.linear_algebra)

        # M⁻¹ diagonal — vector denso, multiplicación trivial.
        M_inv_diag = self._invert_diagonal_mass(
            M_red, T=T, M=M, domain=self.assembler.domain, free_dofs=free_dofs,
        )

        ndof = self.assembler.ndof
        n_free = K_red.shape[0]

        # Condiciones iniciales.
        u0_global = initial_vector(self.u0, ndof, "u0", type(self).__name__)
        u0_dot_global = initial_vector(self.u0_dot, ndof, "u0_dot", type(self).__name__)
        u_free = u0_global[free_dofs].copy()
        v_free = u0_dot_global[free_dofs].copy()
        warn_initial_conditions_off_constraints(
            T, g, free_dofs, self.u0, self.u0_dot, type(self).__name__,
            self.assembler.domain,
        )

        # F_int(u_0) y a_0.
        F0_raw, F0_global = self._external_load(self.t_start, ndof)
        F0_red = T.T @ F0_global

        try:
            F_int_red = self._compute_internal_forces_reduced(u_free, T, g, K_red, F_dir)
        except InadmissibleIterateError as exc:
            # Fuera del bucle de pasos (ADR 0049, punto 11; H4 y K10).
            raise initial_state_error(self, exc, self.t_start) from exc
        self._check_initial_equilibrium(T, F_int_red + F_dir, K, T @ u_free + g)

        a_free = self._carried_acceleration(free_dofs, rayleigh=(alpha_r, beta_r))
        if a_free is None:
            a_free = M_inv_diag * (F0_red - F_int_red - C_red @ v_free - F_dir)

        # Inicialización leapfrog: v_{1/2} = v_0 + (Δt/2)·a_0.
        dt = self.dt
        half_dt = 0.5 * dt
        v_half = v_free + half_dt * a_free

        # Historiales.
        n_steps = self._number_of_steps(dt)
        t_history = transient_time_grid(self.t_start, n_steps, dt)
        C = alpha_r * M + beta_r * K
        trace = mechanical_trace(self, t_history, ndof, alpha_r, beta_r, M=M, C=C, base=base)
        u0_total = T @ u_free + g
        trace.converged(0, self.t_start, u0_total)
        trace.store(0, u0_total, T @ v_free, T @ a_free, F_ext=F0_raw,
                    F_int=self._last_F_int)

        # Escala inicial para detección de divergencia.
        initial_scale = max(
            float(np.linalg.norm(u_free)),
            float(np.linalg.norm(F0_red)) / max(float(np.max(M_red.diagonal())), 1.0),
            1.0,
        )
        threshold = self.divergence_threshold * initial_scale

        # Bucle temporal.
        for step in range(n_steps):
            t_next = t_history[step + 1]

            # u_{n+1} = u_n + Δt·v_{n+1/2}.
            u_free = u_free + dt * v_half

            # F_int(u_{n+1}). Un estado no admisible (elemento invertido,
            # det F ≤ 0, y los demás casos del ADR 0049 punto 11) detiene el
            # análisis con el historial hasta el último instante (ADR 0046
            # punto 4): sin corrector no hay intento que repetir. Con su propio
            # error, no el de inestabilidad: la causa puede no ser el paso de
            # tiempo (decisión del usuario del 2026-12-20, H10).
            try:
                F_int_red = self._compute_internal_forces_reduced(u_free, T, g, K_red, F_dir)
            except InadmissibleIterateError as exc:
                raise trace.fail(ExplicitInadmissibleStateError(
                    time=t_next, scheme="La diferencia central",
                    extra_message=f"CentralDifferenceSolver: {exc}"), t_next) from exc

            # F(t_{n+1}).
            F_raw, F_global = self._external_load(t_next, ndof)
            F_red = T.T @ F_global

            # a_{n+1} = M⁻¹·(F − F_int − C·v_{n+1/2} − F_dir).
            a_free = M_inv_diag * (F_red - F_int_red - C_red @ v_half - F_dir)

            # v_{n+1} (output) = v_{n+1/2} + (Δt/2)·a_{n+1}.
            v_free = v_half + half_dt * a_free
            # v_{n+3/2} (próximo paso) = v_{n+1} + (Δt/2)·a_{n+1}.
            v_half = v_free + half_dt * a_free

            # Detección de divergencia.
            u_norm = float(np.linalg.norm(u_free))
            if not np.isfinite(u_norm) or u_norm > threshold:
                raise trace.fail(TimeIntegrationInstabilityError(
                    time=t_next, solution_norm=u_norm, threshold=threshold,
                    extra_message=(
                        f"CentralDifferenceSolver: divergencia detectada en el "
                        f"paso {step + 1}/{n_steps}. Probable violación de la "
                        f"condición CFL Δt < 2/ω_max. Reduce dt (actual "
                        f"{dt:.3e}) o usa NewmarkSolver implícito "
                        f"(incondicionalmente estable)."),
                ), t_next)

            # Volcado a historial global. El estado del paso ya está
            # comiteado (rama no lineal) o no existe (lineal): las fuerzas
            # registradas son las del instante.
            u_total = T @ u_free + g
            trace.converged(step + 1, t_next, u_total)
            trace.store(step + 1, u_total, T @ v_free, T @ a_free, F_ext=F_raw,
                        F_int=self._last_F_int)

        _log.info(
            f"  -> {n_steps} pasos completados. "
            f"Rayleigh: α={alpha_r:.4e}, β={beta_r:.4e}. "
            f"Modo: {'no lineal' if self.nonlinear else 'lineal'}."
        )

        return trace.finish()

    def _compute_internal_forces_reduced(
        self,
        u_free: np.ndarray,
        T,
        g: np.ndarray,
        K_red: sp.spmatrix,
        F_dir: np.ndarray,
    ) -> np.ndarray:
        """``F_int`` proyectado a DOFs libres, **excluyendo la contribución del apoyo**.

        Ambas ramas devuelven ``F_int`` sin el término constante ``F_dir``:
        el que mueve a los DOFs prescritos y, en la rama lineal, las fuerzas
        internas de la base (``_shared.base_constant``: ``Tᵀ·(F_int(u_b) +
        K_b·(g − u_b))``; spec ``NewmarkSolver`` §7, ADR 0048 punto 9). El
        cómputo de la aceleración resta ``-F_dir`` una vez fuera de este
        método, de modo que la rama lineal y la no lineal pasan por el mismo
        balance.

        - Lineal: ``F_int,lin(u_global) = F_int(u_b) + K_b·(u_global − u_b)``
          con ``u_global = T·u_free + g``; proyectado a libres queda
          ``K_red·u_free + F_dir``. Aquí devolvemos sólo ``K_red·u_free`` (el
          resto viene de ``-F_dir`` en el llamador).
        - No lineal: ``Assembler.assemble_non_linear_system(u_global)`` recalcula
          ``F_int`` sobre el estado actual e incluye **implícitamente** la
          contribución del apoyo (porque ``u_global = T·u_free + g``) y los
          esfuerzos iniciales (aquí ``F_dir = T.T·K·g``). Restamos
          ``F_dir`` aquí dentro para alinearnos con la rama lineal — si no se
          restara, el llamador contaría el efecto del apoyo dos veces y la
          dinámica con apoyos prescritos no nulos saldría corrompida.
        """
        if not self.nonlinear:
            self._last_F_int = None          # el registro usa K·u
            return K_red @ u_free
        # Reconstruir u_global con apoyos prescritos y recalcular F_int.
        u_global = T @ u_free + g
        # Pseudo-tiempo del instante = Δt (ADR 0034: materiales IMPL-EX).
        self.assembler.set_pseudo_time_increment(self.dt)
        _K_t, F_int_global = self.assembler.assemble_non_linear_system(u_global)
        self._last_F_int = F_int_global     # reacciones de los apoyos
        # En un esquema explícito ``u_global`` es la configuración definitiva
        # del instante (no un iterado tentativo): el estado trial que deja el
        # ensamblaje es el estado convergido y se promueve a committed aquí
        # mismo. Sin este commit los materiales con historia (plasticidad,
        # daño) reevaluarían cada paso desde el estado virgen y el solver
        # integraría un material elástico no lineal sin disipación.
        self.assembler.commit_all_states()
        return T.T @ F_int_global - F_dir
