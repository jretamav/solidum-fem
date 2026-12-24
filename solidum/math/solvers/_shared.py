# solidum_fem/solidum/math/solvers/_shared.py
"""Utilidades compartidas entre solvers del paquete ``solidum.math.solvers``.

- :data:`_log`: logger común ``"solvers"`` reutilizado por todos los módulos
  para mantener el nombre histórico en filtros y captura de tests.
- :func:`domain_is_symmetric`: agregación de los flags declarativos
  ``IS_SYMMETRIC`` / ``PRESERVES_SYMMETRY`` (ADR 0003 §2). Lo consumen
  ``LinearSolver``, ``NonlinearSolver``, ``ArcLengthSolver`` y ``NewmarkSolver``
  al construir las ``StiffnessProperties`` que entran al despachador.
- :class:`CholeskyNotPositiveDefiniteError`: alias del error real cuando
  ``scikit-sparse`` está instalado; placeholder inerte si no lo está
  (así los ``except`` no fallan en imports). ADR 0003 §5.
- :func:`warn_initial_conditions_off_constraints`: aviso de log de los
  solvers transitorios cuando ``u0`` o ``u̇0`` incumplen una restricción
  multipunto con maestros (ADR 0004).
"""
import inspect
import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from solidum.constants import CONVERGENCE_ROUNDOFF_FACTOR, INITIAL_CONDITION_MPC_RTOL
from solidum.core.load_vector import (LoadVector, as_load_vector, equivalent_loads_of,
                                      is_follower_load)
from solidum.core.errors import InvalidParameterError
from solidum.core.solver import ANALYSIS_KINDS, Solver, analysis_kind
from solidum.logging import get_logger
from solidum.math.convergence import roundoff_vector
from solidum.math.linalg import IterativeNotConvergedError
from solidum.math.linalg.eigen import massless_dofs
from solidum.math.solvers.diagnostics import MasslessDofsError, SingularMassError, Termination


_log = get_logger("solvers")


class UnsupportedStageError(InvalidParameterError, TypeError):
    """Un análisis que no puede continuar el resultado que se le da (un
    transitorio que continúa un modal, un térmico que continúa un mecánico):
    en el YAML es una secuencia de etapas que su solver no admite, un dato
    (ADR 0049, punto 7). Conserva ``TypeError``, la clase que lanzaba
    ``continue_from``."""


class TransientTerminationMixin(Solver):
    """Estado de terminación de un análisis en el tiempo (ADR 0025).

    Tras ``solve()`` —también si termina con una excepción— el solver deja:

    - ``termination``: ``"t_end"`` si llegó al instante final, ``"diverged"``
      si se detuvo (``Termination``); ``None`` antes de integrar o si
      ``solve`` falló antes del primer paso (modelo mal planteado).
    - ``completed``: ``True`` si llegó al instante final.
    - ``steps_done``, ``t_final``: último paso convergido y su instante.
    - ``U_final``: campo global (desplazamientos o temperaturas) de ese paso.
    - ``partial_result``: si se detuvo, el resultado hasta el último paso
      convergido (también en ``exc.partial_result``); ``None`` si terminó.

    ``solve`` lo reinicia al empezar con :meth:`_begin_trace`.

    Progreso: si ``step_callback`` no es ``None``, se llama
    ``step_callback(step, U, t)`` tras cada paso convergido (``step ≥ 1``),
    con el campo global (desplazamientos o temperaturas) y el instante: la
    misma forma que el ``callback(step, U, λ)`` de los solvers estáticos.

    Continuación (ADR 0029): :meth:`continue_from` hace que el análisis parta
    del estado final de otro —un estático (``SolveResult``) o un transitorio
    del mismo tipo—, con su instante (``t_start``) y su carga constante
    (``constant_load``), que se suma en todo instante a la de ``F_func``.

    Comprobaciones con el modelo (:meth:`model_problems`, ADR 0049 paso 5b):
    en uno mecánico, el tamaño de ``u0`` y ``u0_dot`` si no continúa otro
    análisis (y, si lo continúa, que no los declare: se excluyen), la
    ventana de tiempo desde el instante en que empieza y el
    amortiguamiento de Rayleigh con β en uno no lineal con elementos de
    desplazamientos grandes; las mismas funciones que al calcular.
    """

    #: Ensambla la masa (o la capacidad térmica): :class:`~solidum.core.solver.Solver`.
    ASSEMBLES_MASS = True

    termination: Termination | None = None
    steps_done: int = 0
    t_final: float = 0.0
    U_final: np.ndarray | None = None
    partial_result = None
    #: ``callback(step, U, t)`` tras cada paso convergido, o ``None``.
    step_callback = None

    def _begin_trace(self) -> None:
        self.termination = None
        self.steps_done = 0
        self.t_final = 0.0
        self.U_final = None
        self.partial_result = None

    @property
    def completed(self) -> bool:
        return self.termination == Termination.T_END

    # ------------------------------------------------------------------
    # Continuación de un análisis anterior (ADR 0029)
    # ------------------------------------------------------------------

    #: Instante en que empieza el análisis (``t_history[0]``).
    t_start: float = 0.0
    #: Carga que actúa constante en todo instante, además de ``F_func(t)``.
    constant_load = None
    _continues_static: bool = False
    _continuing: bool = False
    _carried_uddot = None
    _continued = None
    #: Base de linealización del último ``solve`` de un integrador lineal
    #: (ADR 0048); ``None`` en uno no lineal.
    linearization = None

    @property
    def _is_thermal(self) -> bool:
        return analysis_kind(self.PIPELINE_KIND, type(self).__name__).thermal

    def _declares_initial_condition(self) -> bool:
        """¿Declaró quien construyó el solver una condición inicial
        (``T_initial``, o ``u0``/``u0_dot``)? Tras :meth:`continue_from` esos
        atributos son el estado heredado, no un dato: no cuentan, y el mismo
        solver puede continuar otro tramo. Una sola regla para
        :meth:`continue_from` y :meth:`model_problems` (revisión del diff del
        paso 5b-ii del ADR 0049, Y2)."""
        if self._continuing:
            return False
        if self._is_thermal:
            return getattr(self, "T_initial", None) is not None
        return self.u0 is not None or self.u0_dot is not None

    def model_problems(self, context) -> list[str]:
        """Ver la clase. Un integrador térmico añade los suyos (la
        temperatura inicial) encadenando con ``super()``."""
        problems = list(super().model_problems(context))
        if self._is_thermal:
            return problems
        name = type(self).__name__
        if context.continues:
            if self._declares_initial_condition():
                problems.append(f"{name}: {initial_condition_conflict(False)}")
        else:
            for attr in ("u0", "u0_dot"):
                problem = initial_vector_problem(getattr(self, attr), context.ndof, attr)
                if problem is not None:
                    problems.append(f"{name}: {problem}")
        if context.t_start is not None:
            problem = time_window_problem(context.t_start, self.t_end, self.dt)
            if problem is not None:
                problems.append(f"{name}: {problem}")
        if not fixed_stiffness(self):
            from solidum.math.damping import stiffness_damping_large_rotations_problem
            _alpha, beta = self.rayleigh_coefficients
            problem = stiffness_damping_large_rotations_problem(context.domain, beta, name)
            if problem is not None:
                problems.append(problem)
        return problems

    def end_time(self, t_start: float) -> float | None:
        """El instante final de un integrador mecánico que empieza en
        ``t_start``: la misma función que su ``t_history`` (revisión del plan
        del paso 4 del ADR 0049, K2); ``None`` con una ventana inválida. El
        térmico avanza un número de pasos y ninguna comprobación depende de
        su instante: ``None``."""
        if self._is_thermal or time_window_problem(t_start, self.t_end, self.dt) is not None:
            return None
        return transient_final_time(t_start, self.t_end, self.dt)

    def continue_from(self, previous) -> None:
        """Hace que este análisis continúe ``previous`` (ADR 0029).

        - Desde un **estático** (``SolveResult``): parte de sus desplazamientos
          (o temperaturas) en reposo, en ``t = 0``, y su carga aplicada se
          mantiene constante (con sus cargas distribuidas, ADR 0027); ``F_func``
          añade la que varía. Si el estado no está en equilibrio con esa carga,
          se avisa: la diferencia daría una aceleración inicial espuria.
        - Desde un **transitorio** del mismo tipo: parte de su estado final
          (desplazamientos y velocidades, o temperaturas) en su instante final,
          con la misma carga constante. ``F_func`` se evalúa en tiempo
          absoluto y ``t_end`` es el instante final absoluto.
        - Un resultado parcial (análisis detenido) se admite: el nuevo parte
          del último paso convergido, p. ej. con un paso de tiempo menor.

        El estado interno de los elementos es el que guarda el ensamblador:
        use el mismo. Las condiciones iniciales del constructor (``u0``,
        ``u0_dot``, ``T_initial``) y ``previous`` se excluyen.

        Un tramo de un integrador lineal sobre una etapa no lineal (una
        perturbación en el tiempo, ADR 0048 punto 8) sólo lo continúa otro
        integrador lineal, con la misma base; cualquier otro análisis
        continúa la etapa sobre la que se calculó.
        """
        reject_perturbation(previous, f"{type(self).__name__}.continue_from",
                            allow_time_continuation=(not self._is_thermal
                                                     and fixed_stiffness(self)))
        from solidum.results import (
            SolveResult, ThermalTransientResult, TransientResult,
        )
        name = type(self).__name__
        rate = None
        if isinstance(previous, SolveResult):
            state = np.asarray(previous.U, dtype=float)
            t0 = 0.0
            constant = as_load_vector(previous.F_applied, previous.equivalent_loads)
            # Guarda al encadenar, no en el primer paso (ADR 0047, punto 6 (b)).
            reject_follower_loads(self, constant)
            static = True
        elif isinstance(previous, TransientResult) and not self._is_thermal:
            state = previous.u_history[:, -1]
            rate = previous.udot_history[:, -1]
            t0 = float(previous.t_history[-1])
            constant = previous.F_constant
            static = False
            # La aceleración final del anterior, no la del equilibrio
            # instantáneo: con HHT-α no coinciden (la ecuación del método
            # promedia con α), y continuar debe ser igual que no parar.
            self._carried_uddot = np.array(previous.uddot_history[:, -1], dtype=float)
        elif isinstance(previous, ThermalTransientResult) and self._is_thermal:
            state = previous.T_history[:, -1]
            t0 = float(previous.t_history[-1])
            constant = previous.F_constant
            static = False
        else:
            kind = "térmico" if self._is_thermal else "mecánico"
            raise UnsupportedStageError(
                f"{name}.continue_from: un análisis {kind} en el tiempo continúa un "
                f"estático (SolveResult) o un transitorio del mismo tipo; se recibió "
                f"{type(previous).__name__}.")
        if self._declares_initial_condition():
            raise InvalidParameterError(f"{name}: {initial_condition_conflict(self._is_thermal)}")
        if self._is_thermal:
            self.T_initial = np.array(state, dtype=float)
        else:
            self.u0 = np.array(state, dtype=float)
            self.u0_dot = None if rate is None else np.array(rate, dtype=float)
        self.t_start = t0
        self.constant_load = constant
        self._continues_static = static
        self._continuing = True
        # El análisis que continúa: un integrador lineal toma de él su base de
        # linealización (regla de la base única, ADR 0048 punto 1).
        self._continued = previous
        if not getattr(previous, "converged", True):
            _log.warning(
                f"{name}: continúa un análisis que no terminó "
                f"({getattr(previous, 'termination', None)}); parte de su último "
                f"estado convergido, en t = {t0:.6g}.")

    def _carried_acceleration(self, free_dofs, *, rayleigh=None):
        """Aceleración inicial heredada de un transitorio anterior (en los
        grados de libertad libres), o ``None``: entonces se calcula del
        equilibrio en el instante inicial.

        Un integrador de rigidez fija (``fixed_stiffness``) pasa su Rayleigh
        ``(α, β)`` y decide aquí, no en cada integrador (revisión del diff de
        B-ii, hallazgo 12): hereda sólo de un tramo con su misma ecuación
        linealizada (:func:`linear_equation`: misma base, mismo Rayleigh y
        misma masa; continuar = no parar). En cualquier otro caso la heredada
        no cumple su ecuación (spec ``NewmarkSolver`` §5; ADR 0048 punto 9):
        al continuar un transitorio no lineal el amortiguamiento pasa de
        ``β·K_0`` a ``β·K_b``; entre tramos lineales con otro Rayleigh cambia
        ``C``, y con otra discretización de la masa, ``M`` (73 % de error en
        ``ü₀`` de un Newmark con masa consistente a uno con masa concentrada,
        *medido* por el teórico, verificación de B-ii, hallazgo 2). Un
        integrador no lineal hereda de cualquier transitorio."""
        if self._carried_uddot is None:
            return None
        if not self._is_thermal and fixed_stiffness(self):
            if rayleigh is None:
                raise TypeError(  # clase C: contrato interno entre el integrador y el mixin, no depende de los datos
                    f"{type(self).__name__}: un integrador de rigidez fija pasa su Rayleigh "
                    f"(α, β) a _carried_acceleration (ADR 0048 punto 9).")
            prev = self._continued
            mine = linear_equation(self.linearization, *rayleigh, getattr(self, "lumping", None))
            theirs = linear_equation(getattr(prev, "linearization", None),
                                     getattr(prev, "alpha_rayleigh", None),
                                     getattr(prev, "beta_rayleigh", None),
                                     getattr(prev, "lumping", None))
            if mine != theirs:
                return None
        return self._carried_uddot[free_dofs].copy()


    def _external_load(self, t: float, ndof: int):
        """``(F_crudo, F)`` en ``t``: la carga constante más ``F_func(t)``. El
        crudo conserva las cargas equivalentes por elemento (ADR 0027)."""
        raw, F = external_load(self.F_func, t, ndof, solver=self)
        # Guarda de la carga del instante (ADR 0047, punto 6 (b)): también la
        # constante de un análisis que continúa otro.
        reject_follower_loads(self, self.constant_load)
        if self.constant_load is None:
            return raw, F
        total = self.constant_load if raw is None else self.constant_load + raw
        return total, np.asarray(total, dtype=float).reshape(ndof)

    def load_at(self, t: float):
        """La carga que el análisis aplica en el instante ``t`` (absoluto),
        como definición (una carga, :func:`~solidum.core.load_vector.is_load`,
        con sus cargas equivalentes): la constante del análisis que continúa
        (ADR 0029) más ``F_func(t)``, la misma cuenta que sus pasos. La lee la
        salida del YAML (``External_Forces``), cuyo callback de paso recibe
        ``t`` y no un factor de carga; con presión seguidora (ADR 0047, paso
        3) la evaluará según el modo del análisis."""
        raw, F = self._external_load(float(t), self.assembler.domain.total_dofs)
        return as_load_vector(F if raw is None else raw)

    def _number_of_steps(self, dt: float) -> int:
        """Pasos de ``t_start`` a ``t_end`` (instante final absoluto).

        Red al calcular de lo que se decide con los datos (ADR 0049, paso 4):
        ``t_end`` no posterior al instante en que empieza y ``dt`` mayor que
        la duración (decisión D7 del usuario), con la marca de entrada. Si la
        duración no es múltiplo de ``dt``, el análisis termina en el primer
        instante que llega a ``t_end`` o lo pasa (:func:`transient_final_time`)
        y lo avisa en una línea (D7)."""
        name = type(self).__name__
        problem = time_window_problem(self.t_start, self.t_end, dt)
        if problem is not None:
            raise InvalidParameterError(f"{name}: {problem}")
        n = number_of_steps(self.t_end - self.t_start, dt)
        t_final = transient_final_time(self.t_start, self.t_end, dt)
        if not _whole_steps(self.t_end - self.t_start, dt):
            _log.warning(
                f"{name}: el análisis termina en t = {t_final:.6g}, después de "
                f"t_end = {self.t_end:.6g}: la duración no es múltiplo de dt = {dt:.6g}.")
        return n

    def _check_initial_equilibrium(self, T_op, F_int_red, K, u0) -> None:
        """Al continuar un estático, el estado inicial debe equilibrar la carga
        constante: ``Tᵀ·F_c − F_int,red(u₀) ≈ 0`` (fuerzas internas reducidas,
        apoyos prescritos incluidos). Si no, avisa: la diferencia se convierte
        en una aceleración inicial espuria.

        Un residuo del orden del error de redondeo con que se calculan las
        fuerzas internas, ``roundoff_factor · ε·(|T|ᵀ|K||u₀|)_i`` componente a
        componente, cuenta como cero (ADR 0007, enmienda del 2026-11-27): sin
        él, un estático con desplazamiento impuesto y sin fuerzas avisaba de un
        desequilibrio inexistente (residuo relativo 1.0, el propio ruido)."""
        if not self._continues_static or self.constant_load is None:
            return
        Fc = T_op.T @ np.asarray(self.constant_load, dtype=float).ravel()
        Fi = np.asarray(F_int_red, dtype=float).ravel()
        r = np.abs(Fc - Fi)
        scale = max(float(np.max(np.abs(Fc), initial=0.0)),
                    float(np.max(np.abs(Fi), initial=0.0)), 1e-300)
        floor = roundoff_vector((K, u0), T=T_op)
        if floor is not None:
            r = np.maximum(r - CONVERGENCE_ROUNDOFF_FACTOR * floor, 0.0)
        rel = float(np.max(r, initial=0.0)) / scale
        if rel > 1e-6:
            _log.warning(
                f"{type(self).__name__}: el estado inicial no está en equilibrio con "
                f"la carga constante del análisis anterior (residuo relativo "
                f"{rel:.2e}): la diferencia actúa como una fuerza súbita en t = "
                f"{self.t_start:.6g}. ¿El análisis estático no convergió, o cambió "
                f"el modelo entre los dos?")


def initial_condition_conflict(thermal: bool) -> str:
    """Texto de un análisis en el tiempo que continúa otro y declara además
    su condición inicial (``T_initial``, o ``u0``/``u0_dot``): lo comparten
    ``continue_from`` y la lectura de las etapas del YAML (ADR 0049, paso 4b)."""
    if thermal:
        return ("T_initial y el análisis anterior (previous) se excluyen: la temperatura "
                "inicial es la final de aquél.")
    return ("u0/u0_dot y el análisis anterior (previous) se excluyen: el estado inicial es "
            "el final de aquél.")


def linear_equation(base, alpha, beta, lumping) -> tuple | None:
    """La ecuación de movimiento de un tramo de integrador lineal, para
    decidir si otro tramo la continúa sin cambiarla (y hereda su
    aceleración): la base de linealización (``K_b``, ``F_int(u_b)``), el
    Rayleigh ``(α, β)`` (``C``) y la discretización de la masa (``M``). Una
    sola definición (revisión del diff de B-ii, hallazgo 12); ``None`` sin
    base (un transitorio no lineal)."""
    if base is None or alpha is None or beta is None:
        return None
    return (base.id, float(alpha), float(beta), lumping)


def reject_perturbation(previous, where: str, *, allow_time_continuation: bool = False) -> None:
    """Una perturbación lineal no cambia el estado interno de los elementos:
    no se puede continuar. Es un ``LinearSolver`` sobre una etapa
    (``SolveResult.perturbation``, ADR 0031) o un tramo de un integrador
    lineal sobre una etapa no lineal (``TransientResult.perturbation``, ADR
    0048 punto 8). Al tramo en el tiempo lo continúa sólo otro integrador
    lineal (``allow_time_continuation``), con la misma base: la misma rama,
    p. ej. para cambiar el paso."""
    if not getattr(previous, "perturbation", False):
        return
    from solidum.results import TransientResult
    if isinstance(previous, TransientResult):
        if allow_time_continuation:
            return
        raise InvalidParameterError(
            f"{where}: 'previous' es un tramo de un integrador lineal sobre una etapa no "
            f"lineal (una perturbación en el tiempo, ADR 0048), que no cambia el estado de "
            f"los elementos; sólo otro integrador lineal lo continúa en el tiempo. Para "
            f"cualquier otro análisis, continúe la etapa sobre la que se calculó.")
    raise InvalidParameterError(
        f"{where}: 'previous' es una perturbación lineal (un LinearSolver sobre "
        f"una etapa, ADR 0031), que no cambia el estado de los elementos; "
        f"continúe la etapa sobre la que se calculó.")


class LinearizedStateMixin(Solver):
    """Análisis lineal alrededor del estado de una etapa (ADR 0031, decisión
    del usuario del 2026-11-09; regla de la base única del ADR 0048).

    Modal, armónico y espectral (``ModalSolver``, ``HarmonicSolver``,
    ``ResponseSpectrumSolver``) son perturbaciones lineales: usan la rigidez
    ``K_b`` de su base de linealización
    (:func:`~solidum.math.solvers.linearization.resolve_linearization_base`).
    Sin etapa, la del estado virgen en ``u = 0`` (si el modelo ya tiene
    historia confirmada, error: Q16 (c)). Con :meth:`continue_from` de un
    análisis no lineal, la **rigidez tangente del estado** que dejó la etapa:
    la que dan los elementos en sus desplazamientos con su estado interno y
    sin incremento adicional, que incluye la rigidez geométrica de los
    elementos corrotacionales (P-Δ), la de descarga de la plasticidad
    (elástica, como la perturbación lineal de Abaqus) y la dañada del daño o
    del concreto agrietado. De un análisis de rigidez fija (estático lineal,
    integrador lineal), su misma base (Q16 (e)), con un aviso si la carga de
    aquel estático lineal podría haber cambiado la rigidez (Q16 (e1)). El
    estado interno lo guarda el ensamblador: use el mismo de la etapa. No
    cambia el estado.
    """

    #: Ensambla la masa: :class:`~solidum.core.solver.Solver`.
    ASSEMBLES_MASS = True

    _previous = None
    # Base ya resuelta por el análisis que contiene a éste (el modal interno
    # del espectral): la usa sin volver a resolverla.
    _given_base = None
    #: Base de linealización del último análisis (ADR 0048).
    linearization = None

    def continue_from(self, previous) -> None:
        """Hace que el análisis linealice alrededor del estado final de
        ``previous``: un estático (``SolveResult``) o un transitorio
        mecánico (``TransientResult``, su último instante)."""
        from solidum.results import SolveResult, TransientResult
        reject_perturbation(previous, f"{type(self).__name__}.continue_from")
        if isinstance(previous, SolveResult):
            U = previous.U
        elif isinstance(previous, TransientResult):
            U = previous.u_history[:, -1]
        else:
            raise UnsupportedStageError(
                f"{type(self).__name__}.continue_from: se esperaba un resultado "
                f"estático (SolveResult) o un transitorio mecánico "
                f"(TransientResult); se recibió {type(previous).__name__}.")
        U = np.asarray(U, dtype=float).ravel()
        if U.size != self.assembler.ndof:
            raise ValueError(  # clase C: el estado de otro modelo sólo lo puede pasar un guion; las etapas del YAML comparten el modelo
                f"{type(self).__name__}.continue_from: el estado tiene {U.size} grados "
                f"de libertad y el modelo {self.assembler.ndof}; ¿otro modelo?")
        self._previous = previous

    def _state_stiffness(self):
        """``K_b`` de la base de linealización del análisis (ver la clase).
        Una ley de interfaz unilateral (contacto) es error: su rigidez depende
        de si la interfaz está abierta o cerrada (ADR 0043)."""
        from solidum.math.solvers.linearization import start_analysis
        from solidum.math.solvers.model_checks import ensure_no_unilateral_interfaces
        ensure_no_unilateral_interfaces(self.assembler.domain, type(self).__name__)
        base = self._given_base
        if not self.assembler.base_is_current(base):
            base = start_analysis(self, self.assembler, self._previous)
        self.linearization = base
        if not base.virgin:
            _log.info("  Rigidez tangente del estado de la etapa anterior (ADR 0031).")
        return base.K


def external_load(F_func, t: float, ndof: int, *, solver=None):
    """``(F_crudo, F)``: lo que devuelve ``F_func(t)`` (un ``LoadVector`` lleva
    sus cargas equivalentes, ADR 0027) y su vector global ``(ndof,)``;
    ``(None, 0)`` sin ``F_func``. Con ``solver``, la guarda de la presión
    seguidora de la carga del instante (ADR 0047, punto 6 (b))."""
    if F_func is None:
        return None, np.zeros(ndof)
    raw = F_func(t)
    if solver is not None:
        reject_follower_loads(solver, raw)
    return raw, np.asarray(raw, dtype=float).reshape(ndof)


def fixed_stiffness_option(cls) -> str | None:
    """La opción booleana que vuelve no lineal a un solver cuya rigidez fija
    decide la instancia (``FIXED_STIFFNESS`` propiedad), o ``None`` si la
    decide la clase. Una propiedad sin ``FIXED_STIFFNESS_OPTION`` es un error
    del contrato (ADR 0048 punto 8; lo exige un barrido)."""
    flag = inspect.getattr_static(cls, "FIXED_STIFFNESS", None)
    if not isinstance(flag, property):
        return None
    option = getattr(cls, "FIXED_STIFFNESS_OPTION", None)
    if not isinstance(option, str):
        raise TypeError(  # clase C: contrato de quien programa el solver (ADR 0048, punto 8)
            f"{cls.__name__}: FIXED_STIFFNESS es una propiedad de la instancia y la clase no "
            f"declara FIXED_STIFFNESS_OPTION, la opción booleana que la vuelve no lineal "
            f"(ADR 0048 punto 8).")
    return option


def solver_fixed_stiffness(cls, options: dict) -> bool:
    """¿Es de rigidez fija el solver ``cls`` con las ``options`` de su bloque
    YAML? Sin construirlo: la constante de la clase, o la opción
    ``FIXED_STIFFNESS_OPTION`` (desactivada por omisión) si la decide la
    instancia. Lo usan la validación de las etapas del YAML y los mensajes
    de las alternativas no lineales (una sola regla, revisión del diff del
    paso A, hallazgo 6)."""
    option = fixed_stiffness_option(cls)
    if option is not None:
        return not bool((options or {}).get(option, False))
    return inspect.getattr_static(cls, "FIXED_STIFFNESS", False) is True


def fixed_stiffness(solver) -> bool:
    """¿Usa ``solver`` una rigidez fija? Entonces el análisis es la
    linealización completa del modelo en su base (spec ``Quad4TL`` Q4, Q13 y
    Q16; ADR 0048). La regla es una sola, :func:`solver_fixed_stiffness`,
    la misma con la que el lector YAML decide sin construir el solver (ADR 0048
    punto 8): la constante ``FIXED_STIFFNESS`` de la clase o, si la clase
    declara ``FIXED_STIFFNESS_OPTION``, el valor de esa opción en la
    instancia. Sin la declaración, no: la exige el barrido de solvers del
    programa principal. (El monitor de estabilidad y el texto de los análisis
    no lineales alternativos la leen aparte, con otros fines.) La opción se
    lee en el atributo de la instancia con su mismo nombre: un solver que la
    guarde con otro nombre es un error del contrato."""
    cls = type(solver)
    option = fixed_stiffness_option(cls)
    options = {}
    if option is not None:
        if not hasattr(solver, option):
            raise TypeError(  # clase C: contrato de quien programa el solver (ADR 0048, punto 8)
                f"{cls.__name__} declara FIXED_STIFFNESS_OPTION = {option!r} pero la instancia no "
                f"tiene el atributo {option!r}: guarde la opción con su mismo nombre "
                f"(self.{option} = …; ADR 0048 punto 8).")
        options = {option: getattr(solver, option)}
    return solver_fixed_stiffness(cls, options)


def static_perturbation(solver, continues_state: bool, options: dict | None = None) -> bool:
    """¿Es una perturbación estática (ADR 0031) el análisis del ``solver``
    (instancia, o clase con las ``options`` de su bloque YAML) que continúa un
    estado (``continues_state``: ``previous`` en Python; en el YAML, alguna
    etapa anterior cambió el estado)? Lo es todo análisis estático de rigidez
    fija sobre una etapa: no cambia el estado. Regla única de ``solidum.run``,
    del plan de etapas del lector YAML y de sus ramas de salida (revisión del
    plan del paso C del ADR 0048, hallazgo 9): un solver estático N+1 de
    rigidez fija se clasifica igual en Python y en el YAML."""
    if not continues_state:
        return False
    cls = solver if isinstance(solver, type) else type(solver)
    if getattr(cls, "PIPELINE_KIND", "static") != "static":
        return False
    if isinstance(solver, type):
        return solver_fixed_stiffness(cls, options or {})
    return fixed_stiffness(solver)


# ---------------------------------------------------------------------------
# Presión seguidora: modo de cada análisis, evaluación y guardas (ADR 0047)
# ---------------------------------------------------------------------------

#: La presión sigue a la cara deformada (análisis de rigidez actualizada).
FOLLOWS = "follows"
#: La presión se linealiza en el estado base (análisis de rigidez fija).
LINEARIZES = "linearizes"


def declares_follower_loads(cls):
    """``FOLLOWER_LOADS`` declarado **en el cuerpo** de la clase ``cls`` (no
    heredado; ADR 0047 punto 6, M5), o ``None`` si no lo declara."""
    return cls.__dict__.get("FOLLOWER_LOADS")


def follower_mode(solver) -> str | None:
    """Cómo trata ``solver`` (instancia) una presión seguidora (ADR 0047,
    punto 6): :data:`FOLLOWS` si la admite y su rigidez se actualiza con el
    estado (la presión sigue a la cara), :data:`LINEARIZES` si la admite y es
    de rigidez fija (se linealiza en su base), ``None`` si no la admite. Única
    regla: la leen las guardas, el resultado y el escritor."""
    if declares_follower_loads(type(solver)) is not True:
        return None
    return LINEARIZES if fixed_stiffness(solver) else FOLLOWS


def solver_follower_mode(cls, options: dict) -> str | None:
    """:func:`follower_mode` del solver ``cls`` con las ``options`` de su
    bloque YAML, sin construirlo (la misma regla, con
    :func:`solver_fixed_stiffness`): lo usa la lectura de las etapas (ADR
    0049, paso 4b)."""
    if declares_follower_loads(cls) is not True:
        return None
    return LINEARIZES if solver_fixed_stiffness(cls, options) else FOLLOWS


def result_kind(previous) -> str | None:
    """``PIPELINE_KIND`` del análisis que dio el resultado ``previous`` (el
    que continúa una etapa), o ``None`` sin él: la misma clave con que la
    lectura de las etapas decide sin calcular (:func:`stage_continuation_problem`).
    La clase del resultado de cada tipo, de la tabla única
    (:data:`~solidum.core.solver.ANALYSIS_KINDS`)."""
    if previous is None:
        return None
    import solidum.results as results
    for kind, traits in ANALYSIS_KINDS.items():
        if traits.result is not None and isinstance(previous, getattr(results, traits.result)):
            return kind
    return type(previous).__name__


def stage_place(index: int, name) -> str:
    """Lugar de una etapa en los mensajes: ``stages[1] ('descarga')``. Uno
    solo para la lectura y el cálculo (revisión del diff del paso 5a del ADR
    0049, V7); lo que sigue va detrás con un punto (``….loads.point_loads[0]``)
    o con dos puntos y el solver (``…: NewmarkSolver: …``)."""
    return f"stages[{index}] ({name!r})"


def stage_continuation_problem(cls, previous_kind: str | None) -> str | None:
    """Texto del problema de una etapa cuyo solver es ``cls`` que continúa
    una de tipo ``previous_kind`` (:func:`result_kind`), o ``None`` si la
    admite. Una sola regla para la lectura del YAML y para la red al
    calcular cada etapa (ADR 0049, punto 7), decidida con la clase (revisión
    del diff del paso 4b, M10): una estática sólo continúa otra estática; el
    modal, el armónico y el espectral linealizan alrededor de un estado
    mecánico; un análisis en el tiempo continúa un estático o un transitorio
    de su mismo tipo (mecánico o térmico); y un análisis que no es estático
    continúa otro sólo si su clase define ``continue_from`` (ADR 0029)."""
    if previous_kind is None:
        return None
    kind = getattr(cls, "PIPELINE_KIND", "static")
    traits = analysis_kind(kind, cls.__name__)
    before = ANALYSIS_KINDS.get(previous_kind)
    previous = before.result if before is not None and before.result else previous_kind
    if kind == "static" and previous_kind != "static":
        return ("una etapa estática no puede continuar un análisis en el tiempo (qué carga se "
                "mantiene y qué pasa con la velocidad son decisiones físicas pendientes); "
                "sólo continúa otra estática.")
    mechanical_state = before is not None and before.changes_state and not before.thermal
    if traits.linearized and not mechanical_state:
        return (f"un análisis {kind!r} linealiza alrededor de un estado mecánico; la etapa "
                f"anterior es {previous}.")
    if traits.in_time and previous_kind not in ("static", kind):
        what = "térmico" if traits.thermal else "mecánico"
        return (f"un análisis {what} en el tiempo continúa un estático (SolveResult) o un "
                f"transitorio del mismo tipo; la etapa anterior es {previous}.")
    if kind != "static" and not callable(getattr(cls, "continue_from", None)):
        return ("este análisis no continúa otros (su solver no define continue_from, ADR "
                "0029): sólo puede ser la primera etapa.")
    return None


def solve_accepts_stages(cls) -> bool:
    """¿Admite ``cls.solve`` los datos de una etapa estática (``u0`` y
    ``constant_load``, ADR 0026)? Se infiere de la firma (Reglas §1)."""
    params = inspect.signature(cls.solve).parameters
    return all(k in params for k in ("u0", "constant_load"))


def stage_support_problem(cls) -> str | None:
    """Texto del problema de un solver estático ``cls`` que continúa una
    etapa sin admitir etapas de carga (:func:`solve_accepts_stages`), o
    ``None``. Los solvers que sí las admiten salen del registro (revisión del
    diff del paso 4a del ADR 0049, L13)."""
    if solve_accepts_stages(cls):
        return None
    from solidum.registry import SolverRegistry
    names = [n for n in SolverRegistry.names()
             if getattr(SolverRegistry.get(n), "PIPELINE_KIND", "static") == "static"
             and solve_accepts_stages(SolverRegistry.get(n))]
    return (f"{cls.__name__} no admite etapas de carga (u0, constant_load): continuar un "
            f"análisis exige un solver incremental ({', '.join(names)}).")


def follower_capable_solvers() -> tuple[list[str], list[str]]:
    """Solvers registrados que admiten la presión seguidora (``FOLLOWER_LOADS``
    verdadero en su cuerpo), para los mensajes: ``(la siguen, la aplican
    sobre la geometría inicial)``, según su rigidez fija. La lista sale del
    registro, no del texto (revisión del plan del paso 2, P10)."""
    from solidum.registry import SolverRegistry
    follows, linear = [], []
    for name in SolverRegistry.names():
        cls = SolverRegistry.get(name)
        if declares_follower_loads(cls) is True:
            (linear if solver_fixed_stiffness(cls, {}) else follows).append(name)
    return follows, linear


def follower_unsupported_text() -> str:
    """Texto E3 (ADR 0047), sin el análisis delante: lo ponen
    :func:`follower_unsupported_error` o el envoltorio del constructor."""
    follows, linear = follower_capable_solvers()
    applies = (f"; {', '.join(linear)} la aplica{'n' if len(linear) > 1 else ''} sobre la "
               f"geometría inicial" if linear else "")
    return (f"la carga tiene presión seguidora (actúa sobre la cara deformada) y "
            f"este análisis todavía no la admite. La siguen a la cara: {', '.join(follows)}"
            f"{applies}. Para una presión muerta: follower: false en el YAML, o la tracción "
            f"−p·n en Python (compute_edge_traction, compute_face_traction).")


def follower_unsupported_error(solver_name: str) -> "UnsupportedFollowerLoadError":
    """Error de un análisis que no admite la presión seguidora (texto E3)
    al calcular: análisis detenido. El tipo de retorno anotado lo leen las
    guardas de los errores."""
    from solidum.core.follower_load import UnsupportedFollowerLoadError
    return UnsupportedFollowerLoadError(f"{solver_name}: {follower_unsupported_text()}")


def reject_follower_loads_at_construction(solver, *loads) -> None:
    """Guarda E3 de una carga que recibe el **constructor** (la amplitud del
    armónico): un dato inválido, :class:`FollowerLoadInputError` con el texto
    E3; el envoltorio del constructor pone el análisis delante (R3 del ADR
    0049)."""
    from solidum.core.follower_load import FollowerLoadInputError
    if follower_mode(solver) is None and any(is_follower_load(F) for F in loads):
        raise FollowerLoadInputError(follower_unsupported_text())


def follower_base_error(solver_name: str) -> "UnsupportedFollowerLoadError":
    """Error de un análisis de rigidez fija sobre un estado con presión
    seguidora (texto E4; base capturada con presión, paso 4 del ADR 0047)."""
    from solidum.core.follower_load import UnsupportedFollowerLoadError
    return UnsupportedFollowerLoadError(
        f"{solver_name}: el análisis anterior tiene presión seguidora; continuarlo con un "
        f"análisis de rigidez fija exige linealizar esa carga en su estado final, y eso "
        f"todavía no está disponible.")


def follower_new_load_error(solver_name: str) -> "UnsupportedFollowerLoadError":
    """Error de una presión seguidora **nueva** aplicada con un análisis de
    rigidez fija sobre una etapa no lineal (texto E5; perturbación, paso 4
    del ADR 0047; revisión del diff del paso 2a, A3: E4 habla de la etapa
    anterior y aquí la presión es la carga nueva)."""
    from solidum.core.follower_load import UnsupportedFollowerLoadError
    return UnsupportedFollowerLoadError(
        f"{solver_name}: la carga nueva tiene presión seguidora; aplicarla sobre el estado "
        f"deformado de la etapa anterior exige linealizarla en ese estado, y eso todavía no "
        f"está disponible.")


def reject_follower_loads(solver, *loads) -> None:
    """Guarda de una vía de entrada de la carga (ADR 0047, punto 6, G2): si
    alguna de ``loads`` tiene presión seguidora y ``solver`` no la admite,
    error E3. No cambia nada del modelo."""
    if follower_mode(solver) is None and any(is_follower_load(F) for F in loads):
        raise follower_unsupported_error(type(solver).__name__)


def warn_follower_after_linear(previous, mode, solver_name: str) -> None:
    """Aviso A1 (ADR 0047, punto 8; revisión del plan del paso 2, P13): un
    análisis que sigue a la cara continúa un estático lineal con presión
    seguidora. Sin caso especial: el primer paso reequilibra (lo avisa
    también ``check_initial_equilibrium``); esto explica por qué. Lo emiten
    ``run`` y las etapas del YAML, que ven ``previous.linearization``."""
    if (mode == FOLLOWS and getattr(previous, "linearization", None) is not None
            and is_follower_load(getattr(previous, "F_applied", None))):
        _log.warning(
            f"{solver_name}: la etapa anterior es un análisis lineal: su presión actuó sobre la "
            f"geometría inicial y ahora sigue a la cara deformada, así que el primer paso "
            f"reequilibra.")


def applied_load(F, U, assembler, mode):
    """La carga aplicada por un análisis de modo ``mode`` (:func:`follower_mode`)
    en el estado ``U``: la **única** evaluación de la carga del resultado, la
    historia, ``External_Forces`` y las reacciones (ADR 0047, puntos 7 y 9).

    Sin parte seguidora, ``F`` tal cual. Con ella: en un análisis que la
    sigue, ``F.evaluate(U)``; en uno de rigidez fija con la base virgen (o sin
    base), ``F.evaluate(0)`` (la presión actúa como muerta, punto 7); con una
    base capturada, error E4 (paso 4)."""
    if not is_follower_load(F):
        return F
    domain = assembler.domain
    if mode == FOLLOWS:
        return F.evaluate(U, domain)
    if mode == LINEARIZES:
        base = assembler.linearization_base
        if base is not None and not base.virgin:
            raise follower_base_error(base.source or "el análisis")
        return F.evaluate(np.zeros(domain.total_dofs), domain)
    raise follower_unsupported_error("el análisis")


def base_constant(base, T, g) -> np.ndarray:
    """Término constante de los grados de libertad libres de un integrador
    lineal sobre su base (spec ``NewmarkSolver`` §7; ADR 0048 punto 9):

        ``F_dir = Tᵀ·(K_b·g + F_int(u_b) − K_b·u_b)``,

    de ``F_int,lin(u) = F_int(u_b) + K_b·(u − u_b)`` con ``u = T·u_libre +
    g``: los apoyos prescritos y las fuerzas internas de la base. Una sola
    función para los tres integradores lineales; en HHT-α entra una sola vez
    (sus pesos ``1 + α`` y ``−α`` suman 1). Con la base en ``u = 0`` es la
    forma de Q15, ``Tᵀ·(K_0·g + F_int(0))``, bit a bit (``g − 0 = g`` y la
    suma es conmutativa; revisión del diff de B-ii, hallazgo 10)."""
    return T.T @ (base.F_int + base.K @ (np.asarray(g, dtype=float) - base.U))


def mechanical_trace(solver, t_history, ndof: int, alpha_r: float, beta_r: float,
                     *, M=None, C=None, base=None):
    """:class:`TransientTrace` de un transitorio mecánico (``TransientResult``).

    Con ``M`` y ``C`` globales registra además las reacciones de los apoyos
    en cada paso guardado, ``R = F_int + M·ü + C·u̇ − F`` y su parte ``C·u̇``
    (decisión del usuario del 2026-11-09). ``base`` es la base de
    linealización de un integrador lineal (ADR 0048): su fuerza interna es la
    del modelo linealizado, ``F_int(u_b) + K_b·(u − u_b)``
    (:meth:`LinearizationBase.internal_forces_at`); uno no lineal pasa
    ``F_int`` a :meth:`TransientTrace.store`.

    El resultado lleva la base de linealización de un integrador de rigidez
    fija (``solver.linearization``; ``None`` en uno no lineal): la base sigue
    instalada al terminar, y lo que reevalúa los elementos después (la salida,
    ``internal_forces_history``) ve el modelo linealizado. Con una base
    capturada sobre una etapa no lineal, el tramo es una perturbación
    (``perturbation``, ADR 0048 punto 8)."""
    from solidum.results import TransientResult

    def build(h, t, n_steps, termination, forces, reactions):
        labels, R, R_damp = reactions if reactions is not None else ((), None, None)
        linearization = (getattr(solver, "linearization", None) if fixed_stiffness(solver)
                         else None)
        return TransientResult(
            t_history=t, u_history=h["u"], udot_history=h["udot"],
            uddot_history=h["uddot"], n_steps=int(t.size - 1),
            alpha_rayleigh=alpha_r, beta_rayleigh=beta_r,
            converged=termination == Termination.T_END.value,
            termination=termination, element_forces_history=forces,
            F_constant=getattr(solver, "constant_load", None),
            reaction_labels=labels, R_history=R, R_damping_history=R_damp,
            linearization=linearization,
            equivalent_loads=trace.last_equivalent_loads(),
            perturbation=linearization is not None and not linearization.virgin,
            lumping=getattr(solver, "lumping", None),
        )

    trace = TransientTrace(solver, t_history=t_history, n_rows=ndof,
                           fields=("u", "udot", "uddot"), build=build,
                           record_forces=solver.record_internal_forces,
                           dynamics=None if M is None else (M, C, base))
    return trace


class TransientTrace:
    """Historiales de un análisis transitorio y su terminación (ADR 0025).

    Reserva los historiales de ``n_steps + 1`` instantes, guarda cada paso
    convergido (:meth:`store`) y construye el resultado al llegar al final
    (:meth:`finish`) o hasta el último paso convergido si el análisis se
    detiene (:meth:`fail`). ``fields`` nombra los historiales (``"u"``,
    ``"udot"``, ``"uddot"`` en mecánica; ``"T"`` en el térmico) y
    ``build(histories, t, n_steps, termination, forces, reactions)`` crea el
    resultado. Con ``dynamics = (M, C, base)`` registra las reacciones de los
    apoyos de cada paso guardado (ver :func:`mechanical_trace`), con la
    fuerza interna del modelo linealizado de la base si el paso no la da.
    """

    def __init__(self, solver, *, t_history, n_rows: int, fields: tuple[str, ...],
                 build, record_forces: bool = False, store_columns=None,
                 dynamics=None):
        self.solver = solver
        self.t = np.asarray(t_history, dtype=float)
        self.fields = fields
        self.histories = {f: np.zeros((n_rows, self.t.size)) for f in fields}
        self.build = build
        self.forces = ElementForcesRecorder(
            solver.assembler.domain, record_forces, assembler=solver.assembler)
        self.last = -1          # última columna guardada
        self._last_F_ext = None  # carga externa del último estado guardado
        self.step = 0           # último paso convergido
        # Columna de cada paso cuando sólo se guardan algunos (térmico con
        # ``output_every``); ``None`` = una columna por paso.
        self.store_columns = store_columns
        # Reacciones de los apoyos (decisión del usuario del 2026-11-09).
        self.dynamics = dynamics
        if dynamics is not None:
            from solidum.results import reaction_dofs, reaction_labels
            asm = solver.assembler
            self.reaction_dofs = reaction_dofs(asm)
            self.reaction_labels = reaction_labels(asm.domain, self.reaction_dofs)
            n_s = self.reaction_dofs.size
            self.R = np.zeros((n_s, self.t.size))
            self.R_damping = np.zeros((n_s, self.t.size))

    def converged(self, step: int, t: float, U: np.ndarray) -> None:
        """Marca el paso ``step`` (instante ``t``) como convergido y avisa al
        ``step_callback`` del solver, si lo tiene (no en el estado inicial)."""
        self.step = int(step)
        self.solver.steps_done = int(step)
        self.solver.t_final = float(t)
        self._U = U
        callback = getattr(self.solver, "step_callback", None)
        if callback is not None and step > 0:
            callback(int(step), U, float(t))

    def last_equivalent_loads(self) -> dict:
        """Cargas equivalentes de la carga externa del último estado guardado
        (``{id: f_eq}``; vacío si no las lleva): las de la base de un análisis
        de rigidez fija que continúe éste (ADR 0048, paso B, hallazgo 7)."""
        carried = equivalent_loads_of(getattr(self, "_last_F_ext", None))
        return {} if carried is None else carried.as_dict()

    def store(self, column: int, *values, F_ext=None, F_int=None) -> None:
        self._last_F_ext = F_ext
        for name, value in zip(self.fields, values):
            self.histories[name][:, column] = value
        if self.fields[0] == "u":
            self.forces.record(self.histories["u"][:, column], F_ext)
            if self.dynamics is not None:
                self._store_reactions(column, F_ext, F_int)
        self.last = column

    def _reactions_of(self, u, udot, uddot, F_ext, F_int):
        """``(R, C·u̇)`` en los apoyos para un estado: ``R = F_int + M·ü + C·u̇ − F``.
        Sin ``F_int`` del paso (integrador lineal), la del modelo linealizado
        de la base, ``F_int(u_b) + K_b·(u − u_b)`` (ADR 0048 punto 9)."""
        from solidum.results import reactions_from_residual
        M, C, base = self.dynamics
        if F_int is None:
            F_int = base.internal_forces_at(u)
        damping = C @ udot
        residual = np.asarray(F_int, dtype=float) + M @ uddot + damping
        if F_ext is not None:
            residual = residual - np.asarray(F_ext, dtype=float).reshape(-1)
        asm = self.solver.assembler
        dofs = self.reaction_dofs
        return (reactions_from_residual(asm, residual)[dofs],
                reactions_from_residual(asm, damping)[dofs])

    def _store_reactions(self, column: int, F_ext, F_int) -> None:
        """``R = F_int + M·ü + C·u̇ − F`` y ``C·u̇`` en los apoyos."""
        self.R[:, column], self.R_damping[:, column] = self._reactions_of(
            self.histories["u"][:, column], self.histories["udot"][:, column],
            self.histories["uddot"][:, column], F_ext, F_int)

    def store_substep(self, t: float, *values, F_ext=None, F_int=None) -> None:
        """Último subpaso convergido de un paso subdividido que no terminó
        (paso adaptativo): el estado que guardan los elementos, fuera de la
        malla de salida. El resultado parcial lo añade como última columna,
        para que continuarlo (ADR 0029) parta de ese mismo estado."""
        self._last_F_ext = F_ext
        cols = [np.array(v, dtype=float, copy=True) for v in values]
        reactions = None
        if self.dynamics is not None:
            reactions = self._reactions_of(*cols, F_ext, F_int)
        if self.fields[0] == "u":
            self.forces.record(cols[0], F_ext)
        self._substep = (float(t), cols, reactions)
        self.solver.t_final = float(t)
        self._U = cols[0]

    def _result(self, termination: Termination):
        n = self.last + 1
        histories = {f: (h if n == h.shape[1] else h[:, :n].copy())
                     for f, h in self.histories.items()}
        t = self.t if n == self.t.size else self.t[:n].copy()
        reactions = None
        if self.dynamics is not None:
            cut = (lambda a: a if n == a.shape[1] else a[:, :n].copy())
            reactions = (self.reaction_labels, cut(self.R), cut(self.R_damping))
        substep = getattr(self, "_substep", None)
        if substep is not None and termination != Termination.T_END:
            t_sub, cols, sub_reactions = substep
            t = np.append(t, t_sub)
            histories = {f: np.column_stack([h, c]) for (f, h), c in zip(histories.items(), cols)}
            if reactions is not None:
                labels, R, R_d = reactions
                reactions = (labels, np.column_stack([R, sub_reactions[0]]),
                             np.column_stack([R_d, sub_reactions[1]]))
        return self.build(histories, t, self.step, str(termination), self.forces.result(),
                          reactions)

    def finish(self):
        s = self.solver
        s.termination = Termination.T_END
        s.U_final = np.array(self._U, dtype=float, copy=True)
        return self._result(Termination.T_END)

    def fail(self, error, t_attempt: float):
        """Deja el estado de un análisis que se detiene y devuelve la excepción
        tipada (con ``partial_result``), lista para lanzar."""
        s = self.solver
        s.termination = Termination.DIVERGED
        U = getattr(self, "_U", None)
        s.U_final = None if U is None else np.array(U, dtype=float, copy=True)
        partial = self._result(Termination.DIVERGED) if self.last >= 0 else None
        s.partial_result = partial
        error.partial_result = partial
        _log.error(
            f"{type(s).__name__}: análisis detenido ({error.mode}) en t = "
            f"{t_attempt:.6g}. Último paso convergido: {s.steps_done} "
            f"(t = {s.t_final:.6g}); el historial hasta ahí está en "
            f"partial_result.")
        return error


def domain_is_symmetric(domain) -> bool:
    """``True`` si todos los componentes del dominio preservan simetría de ``K``.

    Recorre elementos y materiales y agrega los flags declarativos
    ``PRESERVES_SYMMETRY`` y ``IS_SYMMETRIC``. Default en ambos es ``True`` —
    sólo plasticidad no asociada, follower loads y similares lo desactivan.

    Los flags se leen **a nivel de instancia** (no de clase) para permitir
    que un material derive su simetría dinámicamente del estado del
    constructor (p. ej. ``DruckerPrager2D`` asociado con ``ψ=φ`` tiene
    tangente simétrica; con ψ≠φ no). La instancia hereda del ClassVar
    cuando no hay override, así que el caso clásico sigue funcionando.

    Se recorren **todos** los materiales de cada elemento
    (``element.materials()``, ADR 0021 §4): un marco con sección por fibras
    tiene los de sus fibras.
    """
    return asymmetric_component(domain) is None


def asymmetric_component(domain) -> str | None:
    """Nombre de la clase del primer elemento (``PRESERVES_SYMMETRY``) o
    material (``IS_SYMMETRIC``) del dominio cuya tangente no es simétrica, o
    ``None`` si todos lo son. Único recorrido de la simetría: lo usan el
    despachador algebraico (:func:`domain_is_symmetric`) y el alcance del
    monitor de estabilidad (ADR 0045), que nombra la causa."""
    for elem in domain.elements.values():
        if not getattr(elem, "PRESERVES_SYMMETRY", True):
            return type(elem).__name__
        for material in elem.materials():
            if not getattr(material, "IS_SYMMETRIC", True):
                return type(material).__name__
    return None


try:
    from solidum.math.linalg.cholesky import CholeskyNotPositiveDefiniteError
except ImportError:
    class CholeskyNotPositiveDefiniteError(Exception):
        """Placeholder cuando ``scikit-sparse`` no está instalado (nunca se lanza)."""


# Tolerancia relativa para reconocer ``t_end = n·dt`` pese al redondeo
# binario (``3 * 0.1 / 0.1 = 3.0000000000000004``). Sin ella ``ceil`` añade
# un paso espurio en una fracción apreciable de las parejas ``(n, dt)``.
_STEP_COUNT_RTOL = 1.0e-9
#: Pasos que caben en un entero de 64 bits (con margen): más es un dato que
#: no describe un análisis (``t_end: 1e308``).
_MAX_STEPS = float(2 ** 62)


def step_exceeds_duration(t_start: float, t_end: float, dt: float) -> str | None:
    """Texto del problema de un ``dt`` mayor que la duración ``t_end − t_start``
    de un transitorio que integra hasta ``t_end`` (decisión D7 del usuario,
    ADR 0049, 2026-12-23), o ``None``. Con un solo paso hasta
    ``t_start + dt`` el análisis terminaría después de ``t_end``, con la
    carga evaluada fuera de lo declarado. Lo llaman el constructor del
    solver (con ``t_start = 0``: sin continuar otro análisis) y
    ``_number_of_steps`` al calcular (con el instante en que empieza)."""
    duration = float(t_end) - float(t_start)
    if not duration > 0.0 or float(dt) <= duration * (1.0 + _STEP_COUNT_RTOL):
        return None
    if t_start == 0.0:
        span = f"t_end = {t_end:.6g}"
    else:
        span = f"t_end − t_start = {t_end:.6g} − {t_start:.6g} = {duration:.6g}"
    return (f"dt = {dt:.6g} es mayor que la duración del análisis, {span}: con un solo "
            f"paso terminaría en t = {t_start + dt:.6g}, con la carga evaluada después de "
            f"t_end.")


def time_window_problem(t_start: float, t_end: float, dt: float) -> str | None:
    """Texto del problema de la ventana de un transitorio que integra de
    ``t_start`` a ``t_end`` con paso ``dt``, o ``None``: ``t_end`` no
    posterior al instante en que empieza, o ``dt`` mayor que la duración
    (:func:`step_exceeds_duration`, D7). Lo comparten ``_number_of_steps``
    al calcular y la lectura de las etapas del YAML, con el instante en que
    empieza cada una (ADR 0049, paso 4b)."""
    if not t_end > t_start:
        return (f"t_end = {t_end:.6g} no es posterior al instante en que empieza el "
                f"análisis, t_start = {t_start:.6g}. Al continuar un transitorio, t_end es "
                f"el instante final absoluto.")
    return step_exceeds_duration(t_start, t_end, dt)


def transient_final_time(t_start: float, t_end: float, dt: float) -> float:
    """Instante en que termina un transitorio de ``t_start`` a ``t_end`` con
    paso ``dt``: ``t_start + n·dt`` con ``n`` de :func:`number_of_steps`, la
    misma aritmética que el último instante de ``t_history``. Si la duración
    no es múltiplo de ``dt``, es el primer instante que llega a ``t_end`` o
    lo pasa. Una sola función para los solvers y el plan de etapas
    (revisión del plan del paso 4 del ADR 0049, K2)."""
    n = number_of_steps(float(t_end) - float(t_start), dt)
    return float(transient_time_grid(t_start, n, dt)[-1])


def transient_time_grid(t_start: float, n_steps: int, dt: float) -> np.ndarray:
    """Instantes ``t_start + k·dt`` (``k = 0 … n_steps``) de un transitorio:
    la única malla de tiempos, la de ``t_history`` de los cinco integradores
    y la de :func:`transient_final_time` (revisión del diff del paso 4a del
    ADR 0049, L5)."""
    return t_start + np.linspace(0.0, n_steps * dt, n_steps + 1)


def _whole_steps(duration: float, dt: float) -> bool:
    """¿La duración es un número entero de pasos? La misma regla adimensional
    con que :func:`number_of_steps` decide no añadir un paso: no depende de
    las unidades de tiempo (revisión del diff del paso 4a, L4)."""
    ratio = float(duration) / float(dt)
    return abs(ratio - round(ratio)) <= _STEP_COUNT_RTOL * max(1.0, abs(ratio))


def initial_vector(value, ndof: int, name: str, solver: str) -> np.ndarray:
    """Condición inicial global ``(ndof,)`` de un transitorio: ceros si es
    ``None``; si no, el arreglo ya convertido por el constructor
    (:func:`~solidum.core.parameters.float_array`), con su tamaño frente a
    los grados de libertad del modelo, que el constructor no conoce (un
    guion puede construir el solver antes de numerar). Un tamaño distinto
    es un dato inválido (ADR 0049, paso 4)."""
    if value is None:
        return np.zeros(ndof)
    problem = initial_vector_problem(value, ndof, name)
    if problem is not None:
        raise InvalidParameterError(f"{solver}: {problem}")
    return np.asarray(value, dtype=float).reshape(-1).copy()


def initial_vector_problem(value, ndof: int, name: str) -> str | None:
    """Texto del problema de tamaño de la condición inicial ``name`` frente a
    los ``ndof`` grados de libertad del modelo, o ``None``: lo comparten
    :func:`initial_vector` y la lectura del YAML (revisión del diff del paso
    4a del ADR 0049, L14)."""
    if value is None:
        return None
    size = np.asarray(value, dtype=float).reshape(-1).size
    if size != ndof:
        return f"{name} tiene {size} componentes y el modelo tiene {ndof} grados de libertad."
    return None


def initial_state_error(solver, exc, t: float
                        ) -> "InvalidParameterError | InadmissibleInitialStateError":
    """Error de un estado inicial no admisible evaluado **fuera del
    corrector** (``F_int(u₀)`` de un transitorio no lineal; ADR 0049, punto
    11, H4). Si la condición inicial es un dato del usuario (``u0``, sin
    continuar otra etapa), es un dato inválido: la marca de entrada. Si el
    análisis continúa otra etapa, el estado no lo escribió el usuario: se
    detiene el análisis (:class:`InadmissibleInitialStateError`; revisión
    del plan del paso 4, K10). ``exc`` lleva la causa y el elemento."""
    from solidum.math.solvers.diagnostics import InadmissibleInitialStateError
    name = type(solver).__name__
    if getattr(solver, "_continuing", False):
        return InadmissibleInitialStateError(time=t, extra_message=f"{name}: {exc}")
    return InvalidParameterError(
        f"{name}: la condición inicial (u0, u0_dot) lleva a un estado que el modelo no "
        f"admite: {exc}")


def number_of_steps(t_end: float, dt: float) -> int:
    """Número de pasos temporales que cubren ``[0, t_end]`` con paso ``dt``.

    ``ceil(t_end/dt)`` salvo que el cociente esté a menos de
    ``_STEP_COUNT_RTOL`` (relativo) de un entero, en cuyo caso se toma ese
    entero: así ``t_end = k·T`` con ``dt = T/N`` produce exactamente ``k·N``
    pasos y el instante final es ``t_end`` y no ``t_end + dt``.
    """
    if dt <= 0.0:
        raise InvalidParameterError(f"dt={dt} debe ser > 0.")
    ratio = float(t_end) / float(dt)
    if not math.isfinite(ratio) or ratio > _MAX_STEPS:
        raise InvalidParameterError(
            f"t_end/dt = {t_end:.6g}/{dt:.6g} no es un número de pasos representable.")
    nearest = round(ratio)
    if abs(ratio - nearest) <= _STEP_COUNT_RTOL * max(1.0, abs(ratio)):
        return int(nearest)
    return int(math.ceil(ratio))


class ElementForcesRecorder:
    """Registra ``elem.internal_forces(U)`` en cada paso comiteado de un
    análisis transitorio, para ``TransientResult.element_forces_history``.

    Con materiales con historia (plasticidad, daño) o elementos
    corotacionales, las fuerzas internas de un paso sólo pueden evaluarse
    **durante** el análisis, con el estado interno de ese paso: reevaluar
    después desde ``u_history`` usa el estado final y no es fiel (deuda #15
    de ``STATUS.md``). El registro es opt-in (``record_internal_forces``)
    porque cuesta una evaluación por elemento 1D y paso.

    Las fuerzas de extremo descuentan las cargas equivalentes de la carga
    distribuida del instante (``F_int − f_eq``, ADR 0002), que lleva la carga
    externa ``F(t)`` cuando es un ``LoadVector`` (ADR 0027): con
    ``F(t) = F_peso + a(t)·F_viento``, ``f_eq = f_eq,peso + a(t)·f_eq,viento``.
    Si ``F(t)`` es un ``np.ndarray`` simple y el ensamblador registró cargas
    de cuerpo, no hay forma de saber con qué factor actúan en cada instante:
    se avisa una vez y no se descuentan.

    Sólo participan los elementos cuyo ``internal_forces`` no devuelve
    ``None`` (estructurales 1D, ADR 0002); se sondea en el primer registro.
    """

    def __init__(self, domain, enabled: bool, assembler=None):
        self.domain = domain
        self.enabled = bool(enabled)
        self.assembler = assembler
        self._history: dict[int, list] = {}
        self._elements: list | None = None
        self._warned_plain = False

    def _equivalent_loads(self, F_ext):
        carried = equivalent_loads_of(F_ext)
        if carried is not None or isinstance(F_ext, LoadVector):
            return carried
        recorded = getattr(self.assembler, "equivalent_loads", None)
        if recorded and not self._warned_plain:
            self._warned_plain = True
            _log.warning(
                "Historial de fuerzas internas: la carga externa F(t) es un "
                "np.ndarray simple y el ensamblador tiene cargas de cuerpo "
                "ensambladas; no se sabe con qué factor actúan en cada instante, "
                "así que los extremos de los elementos con carga distribuida NO "
                "descuentan sus cargas equivalentes. Construya F(t) combinando "
                "con + y escalares las cargas que devuelven assemble_self_weight / "
                "assemble_body_load (ADR 0027).")
        return None

    def record(self, U: np.ndarray, F_ext=None) -> None:
        """Añade el paso actual; llamar tras comitear el estado del paso.
        ``F_ext`` es la carga externa del instante (para ``f_eq``)."""
        if not self.enabled:
            return
        U = np.asarray(U, dtype=float)
        eq = self._equivalent_loads(F_ext)

        def forces_of(elem_id, elem):
            f_eq = None if eq is None else eq.get(elem_id)
            return elem.internal_forces(U, equivalent_load=f_eq)

        if self._elements is None:
            self._elements = []
            for elem_id, elem in self.domain.elements.items():
                forces = forces_of(elem_id, elem)
                if forces is None:
                    continue
                self._elements.append((elem_id, elem))
                self._history[elem_id] = [forces]
            return
        for elem_id, elem in self._elements:
            self._history[elem_id].append(forces_of(elem_id, elem))

    def result(self) -> dict[int, list] | None:
        """``{elem_id: [ElementForces por paso]}`` o ``None`` si no se registró."""
        if not self.enabled:
            return None
        return {k: list(v) for k, v in self._history.items()}


def _dof_index_map(domain) -> dict[int, tuple[int, str]]:
    """``índice global → (id del nodo, nombre del grado de libertad)``."""
    if domain is None:
        return {}
    return {int(idx): (node.id, dof_name)
            for node in domain.nodes.values() for dof_name, idx in node.dofs.items()}


def _dof_keys(domain, dofs) -> list[tuple[int, str]]:
    """``(id del nodo, nombre del grado de libertad)`` de los DOFs globales dados."""
    index = _dof_index_map(domain)
    return [index[int(d)] for d in dofs]


def _dof_labels(domain, dofs) -> list[str]:
    """Etiquetas ``"nodo <id> (<dof>)"`` para los DOFs globales dados."""
    index = _dof_index_map(domain)
    return [f"nodo {index[int(d)][0]} ({index[int(d)][1]})" if int(d) in index
            else f"DOF {int(d)}" for d in dofs]


def warn_initial_conditions_off_constraints(
    T, g, free_dofs, u0, u0_dot, solver_name: str, domain=None,
) -> None:
    """Avisa (log, no error) si ``u0`` o ``u̇0`` incumplen una MPC con maestros.

    Los solvers transitorios conservan sólo las componentes libres de las
    condiciones iniciales y reconstruyen los DOFs esclavos con el operador
    de eliminación directa (ADR 0004): ``u0 ← T·u0[libres] + g`` y
    ``u̇0 ← T·u̇0[libres]``. El valor que el usuario dé en un esclavo se
    descarta. Si es coherente con la restricción no cambia nada; si no lo es,
    la respuesta depende de qué DOF se declaró esclavo, y
    ``ModalResult.free_vibration`` —que proyecta en norma M— daría otra.
    Este aviso lo hace visible sin cambiar la conducta.

    Sólo se examinan las filas esclavas con maestros (al menos un
    coeficiente no nulo en ``T``). Las filas Dirichlet (sin maestros) quedan
    fuera: su proyección sobre el valor prescrito es deliberada y tiene test
    propio.

    Parameters
    ----------
    T, g : operador y término independiente de ``ConstraintSet.build``.
    free_dofs : DOFs libres (``ConstraintSet.free_dofs``).
    u0, u0_dot : condiciones iniciales globales dadas por el usuario, o
        ``None`` (no se examina).
    solver_name : nombre del solver para el mensaje.
    domain : opcional, para nombrar nodo y DOF en el mensaje.
    """
    if u0 is None and u0_dot is None:
        return
    T_csr = sp.csr_matrix(T, copy=True)
    T_csr.eliminate_zeros()
    ndof = T_csr.shape[0]
    slaves = np.setdiff1d(np.arange(ndof), np.asarray(free_dofs, dtype=np.int64))
    if slaves.size == 0:
        return
    with_masters = slaves[np.diff(T_csr.indptr)[slaves] > 0]
    if with_masters.size == 0:
        return
    free_dofs = np.asarray(free_dofs, dtype=np.int64)
    g = np.asarray(g, dtype=float)
    checks = (
        ("u0", u0, g, "T·u0[libres] + g"),
        ("u0_dot", u0_dot, np.zeros_like(g), "T·u0_dot[libres]"),
    )
    for label, vec, offset, formula in checks:
        if vec is None:
            continue
        vec = np.asarray(vec, dtype=float).reshape(ndof)
        recon = np.asarray(T_csr @ vec[free_dofs], dtype=float) + offset
        scale = max(float(np.max(np.abs(vec))), float(np.max(np.abs(recon))))
        if scale == 0.0:
            continue
        diff = np.abs(vec[with_masters] - recon[with_masters])
        bad = with_masters[diff > INITIAL_CONDITION_MPC_RTOL * scale]
        if bad.size == 0:
            continue
        labels = _dof_labels(domain, bad[:8])
        muestra = ", ".join(labels)
        if bad.size > 8:
            muestra += f", … (+{bad.size - 8})"
        _log.warning(
            "%s: la condición inicial %s incumple la restricción multipunto en "
            "%d DOF esclavo(s) [%s]. El valor dado en el esclavo se descarta y "
            "se reconstruye desde sus maestros como %s (ADR 0004): la "
            "respuesta depende de qué DOF se declaró esclavo, y "
            "ModalResult.free_vibration, que proyecta en norma M, daría otra. "
            "Da condiciones iniciales coherentes con las restricciones.",
            solver_name, label, int(bad.size), muestra, formula,
        )


def massless_error(M_red, solver_name: str, cause: str, *, domain=None,
                   free_dofs=None) -> MasslessDofsError | None:
    """``MasslessDofsError`` que nombra los grados de libertad libres sin masa
    (diagonal nula de ``M_red``) como ``"nodo <id> (<dof>)"``, o ``None`` si
    todos tienen masa. ``free_dofs`` traduce el índice reducido al global."""
    zero = massless_dofs(sp.csr_matrix(M_red))
    if zero.size == 0:
        return None
    global_idx = zero if free_dofs is None else np.asarray(free_dofs)[zero]
    return MasslessDofsError(
        cause=cause, massless=zero,
        massless_dofs=_dof_labels(domain, global_idx),
        n_mass=int(M_red.shape[0] - zero.size), solver=solver_name,
    )


def solve_mass_system(M_solver, M_red, rhs, solver_name: str, *, domain=None,
                      free_dofs=None):
    """``M_red · x = rhs`` con diagnóstico accionable si ``M_red`` es singular.

    Para una ``M_red`` con masa en todos los grados de libertad (los que no
    la tienen los trata :func:`initial_acceleration`). Una ``M_red`` singular
    por otra causa da :class:`SingularMassError` (``ValueError`` con la marca
    del análisis detenido) en vez de propagar ``NaN`` en silencio.
    La falta de convergencia del solver iterativo no es una masa singular:
    sigue su curso con su propio mensaje (y la marca del análisis detenido).
    """
    try:
        x = M_solver.solve(M_red, rhs)
    except IterativeNotConvergedError:
        raise
    except RuntimeError as exc:
        raise SingularMassError(
            f"{solver_name}: la matriz de masa reducida es singular "
            f"({exc}). Algún DOF libre carece de masa: revise materiales con "
            f"density = 0.0 o secciones sin inercia rotacional en los "
            f"elementos que lo comparten."
        ) from exc
    if not np.all(np.isfinite(x)):
        raise SingularMassError(
            f"{solver_name}: la matriz de masa reducida es singular o casi "
            f"singular (la aceleración inicial no es finita). Algún DOF libre "
            f"carece de masa: revise materiales con density = 0.0 o secciones "
            f"sin inercia rotacional en los elementos que lo comparten."
        )
    return x


# Residuo de las filas sin masa en t₀, relativo a la escala de las fuerzas,
# por encima del cual el estado inicial no las equilibra.
_MASSLESS_RESIDUAL_RTOL = 1.0e-8


def initial_acceleration(M_solver, M_red, K_red, rhs, solver_name: str, *,
                         domain=None, free_dofs=None, force_scale: float = 0.0):
    """Aceleración inicial ``ü₀`` de ``M·ü₀ = rhs`` en un integrador implícito,
    con grados de libertad sin masa (decisión del usuario, 2026-11-09; ADR 0024).

    ``rhs = F(t₀) − F_int(u₀) − C·u̇₀`` reducido. Sin grados de libertad sin
    masa es ``M⁻¹·rhs``. Con ellos (diagonal nula de ``M``; con ``M``
    semidefinida, fila y columna nulas), con ``m`` los que tienen masa y ``0``
    los demás:

    - ``üₘ = Mₘₘ⁻¹·rhsₘ``: las filas con masa la determinan;
    - ``ü₀ = −K₀₀⁻¹·K₀ₘ·üₘ``: la aceleración **consistente**. Las filas sin
      masa no tienen inercia, ``K₀·u = F₀`` en todo instante (con Rayleigh,
      ``C₀ = a₁·K₀`` en esas filas), y derivarla da esa relación: los grados
      de libertad sin masa siguen de forma cuasiestática a los que la tienen.
      Es la condensación del análisis modal.

    La elección de ``ü₀`` no cambia los desplazamientos ni las velocidades de
    la integración (la ecuación algebraica fija ``u₀`` en cada paso); sí la
    aceleración que se reporta en los grados de libertad sin masa: con
    ``ü₀ = 0`` arrastraría un error que Newmark no amortigua (medido: 50 % de
    la aceleración de piso con una carga aplicada desde ``t₀``).

    ``K_red`` es la rigidez (tangente) reducida en ``u₀``. Si el estado inicial
    no equilibra las filas sin masa (una carga aplicada de golpe en un nudo
    sin masa), se avisa: esos grados de libertad se ajustan en el primer paso.
    Se lanza :class:`~solidum.math.solvers.diagnostics.MasslessDofsError` si
    ningún grado de libertad tiene masa, si los que no la tienen forman un
    mecanismo (``K₀₀`` singular) o si la masa de los demás es singular.
    """
    M_red = sp.csr_matrix(M_red)
    zero = massless_dofs(M_red)
    if zero.size == 0:
        return solve_mass_system(M_solver, M_red, rhs, solver_name,
                                 domain=domain, free_dofs=free_dofs)
    n = M_red.shape[0]
    mass = np.setdiff1d(np.arange(n), zero)
    global_idx = zero if free_dofs is None else np.asarray(free_dofs)[zero]

    def fail(cause: str) -> MasslessDofsError:
        return MasslessDofsError(cause=cause, massless=zero,
                                 massless_dofs=_dof_labels(domain, global_idx),
                                 n_mass=int(mass.size), solver=solver_name)

    rows = M_red[zero]
    if rows.nnz and np.any(rows.data != 0.0):
        raise fail("indefinite_mass")
    if mass.size == 0:
        raise fail("no_mass")
    K_red = sp.csr_matrix(K_red)
    try:
        lu_zz = spla.splu(K_red[zero][:, zero].tocsc())
    except RuntimeError as exc:
        raise fail("massless_mechanism") from exc
    try:
        a_m = M_solver.solve(M_red[mass][:, mass].tocsr(), rhs[mass])
    except IterativeNotConvergedError:
        # Sin convergencia del solver iterativo, no masa singular: sigue con
        # su propio mensaje y su marca (como en ``solve_mass_system``).
        raise
    except RuntimeError as exc:
        raise fail("singular_mass") from exc
    if not np.all(np.isfinite(a_m)):
        raise fail("singular_mass")
    a = np.empty(n)
    a[mass] = a_m
    a[zero] = -lu_zz.solve(np.asarray(K_red[zero][:, mass] @ a_m).ravel())

    residual = float(np.linalg.norm(rhs[zero]))
    scale = max(float(force_scale), float(np.linalg.norm(rhs)))
    if residual > _MASSLESS_RESIDUAL_RTOL * scale and residual > 0.0:
        bad = zero[np.abs(rhs[zero]) > _MASSLESS_RESIDUAL_RTOL * scale]
        labels = _dof_labels(domain, bad if free_dofs is None else np.asarray(free_dofs)[bad])
        muestra = ", ".join(labels[:8]) + (f", … (+{len(labels) - 8})" if len(labels) > 8 else "")
        _log.warning(
            "%s: en t₀ la carga sobre grados de libertad sin masa no está "
            "equilibrada por el estado inicial [%s]. No tienen inercia: se "
            "ajustan de golpe en el primer paso, y el estado reportado en t₀ "
            "no es de equilibrio en ellos.", solver_name, muestra)
    _log.info("  %d grado(s) de libertad sin masa: aceleración inicial consistente "
              "ü₀ = −K₀₀⁻¹·K₀ₘ·üₘ (ADR 0024).", zero.size)
    return a
