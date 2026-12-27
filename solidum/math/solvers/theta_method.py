# solidum_fem/solidum/math/solvers/theta_method.py
"""``ThetaMethodSolver`` — integración temporal de primer orden (Etapa 8).

Resuelve el sistema semidiscreto de conducción de calor::

    C·Ṫ + K·T = F(t)

**No es una variante de** :class:`NewmarkSolver`. La familia Newmark integra
la ecuación de *segundo* orden ``M·ü + C·u̇ + K·u = F`` mediante hipótesis
sobre la aceleración dentro del paso. En conducción no existe segunda
derivada temporal: no hay aceleración, no hay inercia, y las hipótesis de
Newmark no tienen sobre qué aplicarse. Forzar Newmark con ``M = 0``
degenera el esquema. Es por tanto un solver de familia propia.

El régimen **estacionario** no lo usa: ``K·T = F`` lo resuelve el
``LinearSolver`` existente sin modificación.

Ver ``docs/specs/ThetaMethodSolver.md``.
"""
from __future__ import annotations

from typing import Annotated, Callable

import numpy as np

from solidum.core.dof_names import THERMAL_FIELD
from solidum.core.element import check_lumping, element_dimension
from solidum.bc.constraints import reduce_matrix
from solidum.core.point_quantity import FLUX, point_quantity
from solidum.math.linalg import LUSolver, StiffnessProperties, select_solver
from solidum.math.solvers._shared import (
    CholeskyNotPositiveDefiniteError,
    TransientTerminationMixin,
    TransientTrace,
    _log,
    initial_condition_conflict,
    reject_follower_loads,
)
from solidum.math.solvers.diagnostics import TimeIntegrationInstabilityError, Termination
from solidum.registry import SolverRegistry
from solidum.results import ThermalTransientResult
from solidum.core.errors import InvalidParameterError
from solidum.core.parameters import Positive, float_array

#: Paso temporal y frecuencia de salida, con la explicación del rechazo
#: (ADR 0049, punto 4).
_DT = Positive.with_note(
    "Es el paso temporal en segundos; contrástalo con el Δt característico h²/α "
    "que el solver reporta al arrancar")
_OUTPUT_EVERY = Positive.with_note(
    "Es cada cuántos pasos se almacena el campo; 1 almacena todos")

#: Tolerancia relativa para declarar que ``T_initial`` contradice un valor
#: Dirichlet impuesto en el mismo DOF. Escalada con la magnitud del campo
#: para ser invariante ante el cambio de unidades (K vs °C).
_DIRICHLET_MISMATCH_RTOL = 1e-9

#: Factor sobre el rango de los datos por encima del cual se declara
#: divergencia. Generoso a propósito: el objetivo es distinguir una
#: explosión numérica (θ < 0.5 fuera de su límite de estabilidad, donde el
#: campo crece órdenes de magnitud por paso) de una oscilación espuria
#: acotada, que es un resultado malo pero no un fallo del bucle.
_DIVERGENCE_FACTOR = 1e6


def initial_temperature_problem(T0, ndof: int) -> str | None:
    """Texto del problema de la temperatura inicial de un transitorio térmico
    que no continúa otro análisis (falta, o es un vector de otro tamaño), o
    ``None``: lo comparten ``_expand_initial`` y la lectura del YAML
    (revisión del diff del paso 4a del ADR 0049, L14)."""
    if T0 is None:
        return ("falta la temperatura inicial: dé T_initial, o continúe un análisis "
                "anterior (previous / continue_from, ADR 0029).")
    if np.isscalar(T0) or (isinstance(T0, np.ndarray) and T0.ndim == 0):
        return None
    size = np.asarray(T0, dtype=float).ravel().size
    if size != ndof:
        return (f"T_initial es un vector de tamaño {size}, pero el modelo tiene {ndof} DOFs. "
                "Pasa un escalar para un campo inicial uniforme, o un vector con un valor "
                "por DOF de temperatura.")
    return None


@SolverRegistry.register
class ThetaMethodSolver(TransientTerminationMixin):
    """Integración temporal θ para ``C·Ṫ + K·T = F(t)`` (Etapa 8).

    Aproxima la ecuación en un punto intermedio del paso, ponderando el
    estado con ``θ ∈ [0, 1]``:

    .. math::

        \\mathbf C\\,\\frac{\\mathbf T_{n+1} - \\mathbf T_n}{\\Delta t}
        + \\mathbf K\\left[\\theta\\,\\mathbf T_{n+1}
        + (1-\\theta)\\,\\mathbf T_n\\right]
        = \\theta\\,\\mathbf F_{n+1} + (1-\\theta)\\,\\mathbf F_n

    lo que conduce al sistema por paso

    .. math::

        \\underbrace{(\\mathbf C + \\theta\\Delta t\\,\\mathbf K)}_{\\mathbf A}
        \\,\\mathbf T_{n+1}
        = \\left[\\mathbf C - (1-\\theta)\\Delta t\\,\\mathbf K\\right]\\mathbf T_n
        + \\Delta t\\left[\\theta\\mathbf F_{n+1} + (1-\\theta)\\mathbf F_n\\right]

    ``A`` es simétrica y definida positiva para todo ``θ ∈ [0, 1]``: suma de
    ``C`` definida positiva y ``K`` semidefinida, **con o sin Dirichlet**
    (el modo de temperatura uniforme anula ``K`` pero no ``C``). Por eso el
    transitorio admite un cuerpo aislado, que el estacionario ``K·T = F``
    no admite. El despachador algebraico (ADR 0003) elige Cholesky. Con ``Δt``
    constante **se factoriza una sola vez** y se reutiliza en todos los
    pasos: el problema es lineal y sin historia, así que ``K`` y ``C`` se
    ensamblan también una única vez. El coste por paso es una sustitución
    triangular.

    Casos particulares de ``θ``
    ---------------------------

    ==========  =========================  ======  ==========================
    ``θ``       Nombre                     Orden   Estabilidad
    ==========  =========================  ======  ==========================
    ``0``       Euler explícito            1       Condicional ``Δt ≤ 2/λ_max``
    ``1/2``     Crank-Nicolson             **2**   Incondicional (A-estable)
    ``2/3``     Galerkin                   1       Incondicional
    ``1``       Euler implícito            1       Incondicional, **L-estable**
    ==========  =========================  ======  ==========================

    Estabilidad no es ausencia de oscilaciones
    ------------------------------------------

    Crank-Nicolson es el más preciso de la tabla, pero A-estable y **no**
    L-estable: su factor de amplificación tiende a ``−1`` para los modos de
    frecuencia alta en vez de a ``0``. Ante un cambio brusco —un escalón de
    temperatura en la frontera, típico en el arranque— produce oscilaciones
    amortiguadas lentamente, con temperaturas que pueden salirse del rango
    de los datos y **violar el principio del máximo** de la ecuación de
    difusión: un resultado cualitativamente imposible, no sólo impreciso.

    Euler implícito es sólo de primer orden, pero L-estable: amortigua los
    modos altos por completo en un paso y nunca oscila. **Por eso el default
    es** ``theta = 1``. Es el mismo criterio que fijó ``lumped`` como default
    de la capacidad, aplicado al eje temporal en vez del espacial. Como
    contrapartida honesta, el solver **reporta el orden efectivo** del
    esquema (:attr:`order`, y en el ``ThermalTransientResult``) para que el
    coste en precisión del default robusto sea visible.

    Parameters
    ----------
    assembler : Assembler
        Vinculación al modelo, mallado con elementos térmicos. **No exige
        Dirichlet**: sin temperatura impuesta el cuerpo está aislado, su
        nivel de temperatura lo fijan ``T_initial`` y el calor aportado, y
        la energía almacenada crece exactamente lo que aportan las fuentes
        (un cuerpo aislado calentado por una fuente interna).
    dt : float
        Paso temporal constante [s]. No limitado por estabilidad si
        ``θ ≥ 0.5``, sí por precisión: contrastar con el ``Δt``
        característico ``h²/α`` que se reporta al arrancar.
    n_steps : int
        Número de pasos a integrar.
    T_initial : float or array-like
        Condición inicial. Escalar ⇒ campo uniforme (el caso frecuente:
        cuerpo a temperatura ambiente); vector de tamaño ``ndof`` ⇒ valor
        por nodo (p. ej. el resultado de un estacionario previo). A
        diferencia del mecánico **no hay condición inicial de velocidad**:
        la ecuación es de primer orden y ``T_0`` la determina por completo.
    theta : float, default 1.0
        Peso del esquema ``∈ [0, 1]``. Ver tabla superior.
    lumping : {"lumped", "consistent"}, default "lumped"
        Forma de la matriz de capacidad. Default ``lumped`` por el mismo
        criterio físico que en los elementos térmicos.
    F_func : callable or None
        ``F_func(t) -> np.ndarray`` de shape ``(ndof,)``: vector global de
        cargas térmicas (fuente volumétrica y flujo de frontera ya
        ensamblados) en el instante ``t``. ``None`` ⇒ sin carga aplicada,
        el transitorio lo mueven las condiciones iniciales y Dirichlet.
    dirichlet_func : callable or None
        ``dirichlet_func(t) -> np.ndarray`` de shape ``(ndof,)``: valores
        prescritos en el instante ``t``, en la posición global de cada DOF.
        Permite una temperatura impuesta variable en el tiempo (un ciclo
        térmico sobre una superficie). Sólo se leen las entradas de los DOF
        con Dirichlet declarado en el modelo (``fix_dof``, o una restricción
        lineal sin maestros): el conjunto de DOF prescritos lo fija el
        modelo y la función sólo da su valor. Las filas de los esclavos de
        restricciones multipunto (MPC) se reconstruyen con la propia MPC,
        ``g_s(t) = g_mpc,s + Σ α·ḡ_d(t)`` (``ConstraintSet.build_g``): un
        esclavo atado a un maestro con Dirichlet sigue su valor y el salto
        ``g`` propio de la MPC se conserva, así que la entrada del esclavo
        en el vector no se usa. Un valor no nulo en un DOF libre (ni
        Dirichlet ni esclavo de MPC) se rechaza con ``ValueError``: prescribirlo exige
        declararlo en el modelo. Se evalúa también en ``t = 0``, que es el
        valor que se almacena en el instante inicial y contra el que se
        compara ``T_initial``. ``None`` ⇒ los valores declarados en el
        modelo, constantes.
    output_every : int, default 1
        Almacenar el campo cada ``N`` pasos. Limita la memoria en corridas
        largas; **no** afecta a la integración, que recorre todos los pasos.
        El instante inicial y el final se almacenan siempre.
    linear_algebra : str, default "auto"
        Backend algebraico (ADR 0003). ``A`` es SPD ⇒ Cholesky por defecto.

    Notes
    -----
    **Sin amortiguamiento de Rayleigh.** ``C = α·M + β·K`` es un modelo de
    disipación de la ecuación de segundo orden. En conducción la disipación
    es la conducción misma, ya contenida en ``K``. El parámetro no existe en
    este solver.
    """
    # Campos que resuelve (ADR 0049, D13); cada solver registrado lo
    # declara en su propio cuerpo.
    FIELDS = frozenset({THERMAL_FIELD})

    PIPELINE_KIND = "thermal_transient"
    #: Rigidez fija (ADR 0043): no aplica, el análisis es térmico (las leyes de
    #: interfaz son mecánicas).
    FIXED_STIFFNESS = None
    #: Presión seguidora (ADR 0047, punto 6): no aplica, el análisis es
    #: térmico.
    FOLLOWER_LOADS = None

    def __init__(
        self,
        assembler,
        dt: Annotated[float, _DT],
        n_steps: Annotated[int, Positive],
        T_initial: float | np.ndarray | None = None,
        *,
        theta: float = 1.0,
        lumping: str = "lumped",
        F_func: Callable[[float], np.ndarray] | None = None,
        dirichlet_func: Callable[[float], np.ndarray] | None = None,
        output_every: Annotated[int, _OUTPUT_EVERY] = 1,
        linear_algebra: str = "auto",
    ):
        if not (0.0 <= float(theta) <= 1.0):
            raise InvalidParameterError(
                f"theta={theta} fuera de [0, 1]. Valores usuales: "
                "1.0 Euler implícito (L-estable, default), 0.5 Crank-Nicolson "
                "(2º orden), 2/3 Galerkin, 0.0 explícito."
            )
        # Tipo, finitud y signo de dt, n_steps y output_every: el gancho de
        # la firma (ADR 0049, punto 4).

        self.assembler = assembler
        self.dt = float(dt)
        self.n_steps = int(n_steps)
        # Conversión al construir (ADR 0049, paso 4): un número o una lista de
        # números finitos; su tamaño frente al modelo, al resolver.
        self.T_initial = None if T_initial is None else float_array(T_initial, "T_initial")
        self.theta = float(theta)
        check_lumping(lumping)       # al construir (ADR 0049, paso 4)
        self.lumping = str(lumping)
        self.F_func = F_func
        self.dirichlet_func = dirichlet_func
        self.output_every = int(output_every)
        self.linear_algebra = str(linear_algebra)

    # ------------------------------------------------------------------
    # Comprobaciones con el modelo (ADR 0049, paso 5b)
    # ------------------------------------------------------------------

    def model_problems(self, context) -> list[str]:
        """La temperatura inicial frente a los grados de libertad, si no
        continúa otro análisis (con la función de :meth:`_expand_initial`), o
        que no la declare si lo continúa (se excluyen, :meth:`continue_from`)
        (:class:`~solidum.core.solver.Solver`)."""
        problems = list(super().model_problems(context))
        if context.continues:
            if self._declares_initial_condition():
                problems.append(f"{type(self).__name__}: {initial_condition_conflict(True)}")
        else:
            problem = initial_temperature_problem(self.T_initial, context.ndof)
            if problem is not None:
                problems.append(f"{type(self).__name__}: {problem}")
        return problems

    # ------------------------------------------------------------------
    # Diagnósticos declarativos
    # ------------------------------------------------------------------

    @property
    def order(self) -> int:
        """Orden de convergencia temporal efectivo del esquema.

        ``2`` sólo para Crank-Nicolson exacto (``θ = 1/2``), donde el
        término de error de truncación de primer orden se cancela; ``1``
        en cualquier otro ``θ``. Se expone como propiedad para que el coste
        en precisión del default robusto ``θ = 1`` sea consultable antes de
        correr el análisis, y no una penalización silenciosa.
        """
        return 2 if abs(self.theta - 0.5) < 1e-12 else 1

    @property
    def is_unconditionally_stable(self) -> bool:
        """``True`` si ``θ ≥ 1/2`` — ningún ``Δt`` produce divergencia."""
        return self.theta >= 0.5 - 1e-12

    @property
    def is_l_stable(self) -> bool:
        """``True`` sólo para ``θ = 1``.

        L-estabilidad ⇒ el factor de amplificación tiende a ``0`` para los
        modos altos, que quedan amortiguados por completo en un paso. Es la
        propiedad que garantiza monotonía ante un escalón, más fuerte que la
        A-estabilidad de Crank-Nicolson (factor → ``−1``, que oscila).
        """
        return abs(self.theta - 1.0) < 1e-12

    def characteristic_dt(self) -> float | None:
        """``Δt`` característico ``h²/α`` estimado sobre el modelo [s].

        ``α = k/(ρc)`` es la difusividad térmica y ``h`` el tamaño
        característico de elemento. Es el tiempo que tarda el frente térmico
        en atravesar un elemento: un ``Δt ≫ Δt_car`` es estable (con
        ``θ ≥ 1/2``) pero **no resuelve el transitorio** — salta por encima
        de la física que se quiere ver.

        Es **información, no restricción**: igual que el
        ``CentralDifferenceSolver`` no impone el ``Δt`` crítico, aquí no se
        limita el paso. Devuelve ``None`` si el modelo no permite estimarlo
        (material anisótropo, sin ``ρc`` declarada, o elementos sin
        geometría interrogable).
        """
        elements = list(self.assembler.domain.elements.values())
        if not elements:
            return None

        dt_min = np.inf
        for elem in elements:
            mat = elem.material
            try:
                alpha = mat.thermal_diffusivity
            except (AttributeError, ValueError):  # captura: diagnóstico del Δt característico; sin él, no se informa
                # Anisótropo (difusividad no escalar) o sin ρc declarada.
                return None
            if not np.isfinite(alpha) or alpha <= 0.0:
                return None

            h = self._element_size(elem)
            if h is None:
                return None
            dt_min = min(dt_min, h * h / alpha)

        return float(dt_min) if np.isfinite(dt_min) else None

    @staticmethod
    def _element_size(elem) -> float | None:
        """Tamaño característico ``h``: diagonal del bounding box del elemento.

        Estimador deliberadamente grosero. El diagnóstico busca el orden de
        magnitud del ``Δt`` característico, no un valor exacto: una medida
        más fina (raíz del volumen, mínima distancia internodal) cambiaría
        el resultado en un factor de orden 1, irrelevante frente a los
        órdenes de magnitud que separan un ``Δt`` razonable de uno que se
        salta el transitorio.
        """
        q = point_quantity(elem)
        if q.kind != FLUX:
            return None
        ndim = element_dimension(elem)
        try:
            coords = elem.get_coordinate_matrix(ndim=ndim)
        except (AttributeError, TypeError, ValueError):  # captura: diagnóstico del Δt característico; sin él, no se informa
            return None
        extent = np.max(coords, axis=0) - np.min(coords, axis=0)
        h = float(np.linalg.norm(extent))
        return h if h > 0.0 else None

    # ------------------------------------------------------------------
    # Condición inicial
    # ------------------------------------------------------------------

    def _expand_initial(self, ndof: int) -> np.ndarray:
        """Normaliza ``T_initial`` a un vector global de tamaño ``ndof``."""
        T0 = self.T_initial
        problem = initial_temperature_problem(T0, ndof)
        if problem is not None:
            raise InvalidParameterError(f"{type(self).__name__}: {problem}")
        if np.isscalar(T0) or (isinstance(T0, np.ndarray) and T0.ndim == 0):
            return np.full(ndof, float(T0))
        return np.asarray(T0, dtype=float).ravel()

    def _warn_initial_dirichlet_mismatch(
        self, T0: np.ndarray, g: np.ndarray, prescribed: np.ndarray,
    ) -> None:
        """Avisa —sin abortar— si ``T_0`` contradice un Dirichlet impuesto.

        Es una discontinuidad en ``t = 0``, físicamente legítima: un choque
        térmico es exactamente eso, y es un caso de uso central. Pero es
        también la situación que más excita las oscilaciones espurias de un
        esquema no L-estable, así que merece señalarse.

        ``prescribed`` son sólo los DOF con Dirichlet declarado
        (``ConstraintSet.dirichlet_dofs``) y ``g`` el vector en ``t = 0``.
        Los esclavos de las MPC no entran: su ``g`` es el término
        independiente de la restricción, no una temperatura impuesta.
        """
        if prescribed.size == 0:
            return
        diff = np.abs(T0[prescribed] - g[prescribed])
        scale = max(
            float(np.max(np.abs(g[prescribed]))),
            float(np.max(np.abs(T0))) if T0.size else 0.0,
            1.0,
        )
        bad = prescribed[diff > _DIRICHLET_MISMATCH_RTOL * scale]
        if bad.size == 0:
            return

        muestra = ", ".join(str(int(d)) for d in bad[:8])
        if bad.size > 8:
            muestra += f", … (+{bad.size - 8})"
        # El riesgo que se añade depende de θ: ninguno con θ = 1 (L-estable),
        # oscilación amortiguada con 1/2 ≤ θ < 1 (A-estable), y estabilidad
        # sólo condicional con θ < 1/2.
        extra = ""
        if not self.is_l_stable and self.is_unconditionally_stable:
            extra = (
                f" Con theta={self.theta:g} el esquema es A-estable pero no "
                "L-estable: este escalón puede producir oscilación amortiguada "
                "en los primeros pasos, con temperaturas fuera del rango de "
                "los datos. Usa theta=1.0 si necesitas monotonía garantizada."
            )
        elif not self.is_unconditionally_stable:
            extra = (
                f" Con theta={self.theta:g} < 0.5 el esquema es sólo "
                "condicionalmente estable (ni A-estable ni L-estable): aun "
                "dentro de su límite de Δt, este escalón puede producir "
                "oscilación en los primeros pasos, con temperaturas fuera del "
                "rango de los datos. Usa theta=1.0 si necesitas monotonía "
                "garantizada."
            )
        _log.warning(
            "%s: T_initial contradice el valor Dirichlet impuesto en %d DOF(s) "
            "[%s]. Es una discontinuidad en t=0 — modelización legítima (choque "
            "térmico), no un error; el análisis continúa tomando el valor "
            "prescrito desde el primer paso.%s",
            type(self).__name__, int(bad.size), muestra, extra,
        )

    # ------------------------------------------------------------------
    # Integración
    # ------------------------------------------------------------------

    def solve(self) -> ThermalTransientResult:
        cls = type(self).__name__
        self._begin_trace()
        _log.info("--- INICIANDO SOLVER THETA-METHOD (térmico transitorio) ---")
        # Arranque común (ADR 0048 punto 3): confirma el estado, así que retira
        # la base de linealización que hubiera en el ensamblador.
        from solidum.math.solvers.linearization import start_analysis
        start_analysis(self, self.assembler)

        theta, dt, n_steps = self.theta, self.dt, self.n_steps
        nombre = {1.0: "Euler implícito", 0.5: "Crank-Nicolson",
                  0.0: "Euler explícito"}.get(round(theta, 12), f"θ={theta:g}")
        _log.info(
            "  theta=%g (%s) · orden efectivo %d · %s%s",
            theta, nombre, self.order,
            "incondicionalmente estable" if self.is_unconditionally_stable
            else "CONDICIONALMENTE estable",
            ", L-estable" if self.is_l_stable else "",
        )
        if not self.is_unconditionally_stable:
            _log.warning(
                "%s: theta=%g < 0.5 ⇒ estabilidad CONDICIONAL, el paso está "
                "limitado por Δt ≤ 2/((1 − 2θ)·λ_max). Con capacidad consistente λ_max es "
                "grande y el esquema resulta prácticamente inutilizable; usa "
                "lumping='lumped', o theta ≥ 0.5 para eliminar el límite.",
                cls, theta,
            )

        # --- Ensamblaje: una sola vez (problema lineal, sin historia) ---
        self.assembler.assemble_system()
        K = self.assembler.K_global
        C = self.assembler.assemble_mass_matrix(lumping=self.lumping)

        ndof = self.assembler.ndof
        cs = self.assembler.constraint_set
        T_op, g0 = cs.build(ndof)
        free_dofs = cs.free_dofs(ndof)
        n_free = T_op.shape[1]
        # Sólo el Dirichlet declarado: los esclavos de las MPC también salen
        # del sistema reducido, pero no prescriben ninguna temperatura.
        prescribed = cs.dirichlet_dofs

        # Sin Dirichlet no hay nada que rechazar (A = C + θΔt·K es definida
        # positiva por C), pero se deja constancia: quien olvidó fijar una
        # temperatura obtiene la respuesta de un cuerpo aislado.
        if prescribed.size == 0:
            _log.info(
                "  Sin temperatura impuesta: cuerpo aislado. El nivel de "
                "temperatura lo fijan T_initial y el calor aportado."
            )

        # Diagnóstico de Δt: información, no restricción.
        dt_car = self.characteristic_dt()
        if dt_car is not None:
            ratio = dt / dt_car
            msg = ("  Δt característico h²/α ≈ %.4e s · Δt usado %.4e s "
                    "(razón %.3g)")
            if ratio > 10.0:
                _log.warning(
                    msg + " — el paso es mucho mayor que el tiempo que tarda "
                    "el frente térmico en cruzar un elemento: el resultado "
                    "será estable pero puede saltarse el transitorio que se "
                    "quiere observar.", dt_car, dt, ratio,
                )
            else:
                _log.info(msg, dt_car, dt, ratio)
        else:
            _log.info("  Δt característico no estimable en este modelo "
                       "(material anisótropo o sin ρc declarada).")

        # --- Condición inicial ---
        T_full = self._expand_initial(ndof)
        # g en t = 0: con `dirichlet_func` es su valor inicial, no el declarado.
        g_init = self._g_at(self.t_start, g0, cs, free_dofs)
        self._warn_initial_dirichlet_mismatch(T_full, g_init, prescribed)
        # El valor prescrito manda desde t=0: el DOF no es incógnita. Los
        # esclavos de las MPC se reconstruyen con su restricción.
        T_free = T_full[free_dofs].copy()

        # --- Matrices reducidas y factorización única ---
        K_ff = reduce_matrix(K, T_op)
        C_ff = reduce_matrix(C, T_op)

        A = (C_ff + (theta * dt) * K_ff).tocsr()
        B = (C_ff - ((1.0 - theta) * dt) * K_ff).tocsr()

        props = StiffnessProperties(
            is_symmetric=True,
            # A = C + θΔt·K con C definida positiva y K semidefinida ⇒ SPD
            # para θ ≥ 0. Con θ = 0 se reduce a C, que sigue siendo SPD.
            is_positive_definite=True,
            size=n_free,
            near_nullspace=self.assembler.near_nullspace,
        )
        linalg = select_solver(props, override=self.linear_algebra)
        try:
            factor = linalg.factorize(A)
        except CholeskyNotPositiveDefiniteError:
            _log.warning(
                "%s: Cholesky reportó no-positividad sobre A = C + θΔt·K. "
                "Degradando a LU (ADR 0003 §5). Revisa que la capacidad "
                "volumétrica ρc sea positiva en todos los materiales.", cls,
            )
            factor = LUSolver().factorize(A)
        self._n_factorizations = 1   # contador para el test de reutilización

        # --- Historial: submuestreo por `output_every` ---
        stored = [k for k in range(n_steps + 1) if k % self.output_every == 0]
        if stored[-1] != n_steps:
            stored.append(n_steps)          # el instante final siempre entra
        store_at = set(stored)

        t_history = np.array([self.t_start + k * dt for k in stored], dtype=float)
        col_of = {k: i for i, k in enumerate(stored)}

        def build(h, t, n_done, termination, _forces, _reactions):
            return ThermalTransientResult(
                t_history=t, T_history=h["T"], n_steps=int(n_done), theta=theta,
                dt=dt, order=self.order,
                converged=termination == Termination.T_END.value,
                termination=termination, F_constant=self.constant_load,
            )

        trace = TransientTrace(self, t_history=t_history, n_rows=ndof,
                               fields=("T",), build=build)

        def _ensamblar_global(T_f: np.ndarray, g: np.ndarray) -> np.ndarray:
            return T_op @ T_f + g

        T0 = _ensamblar_global(T_free, g_init)
        trace.converged(0, self.t_start, T0)
        trace.store(0, T0)

        # --- Estado en t = 0 para el primer paso ---
        F_prev = self._F_at(self.t_start, ndof)
        g_prev = g_init
        # Rango de referencia para detectar explosión numérica.
        ref = max(float(np.max(np.abs(T0))), float(np.max(np.abs(g_init))), 1.0)
        threshold = _DIVERGENCE_FACTOR * ref

        for step in range(n_steps):
            t_next = self.t_start + (step + 1) * dt
            F_next = self._F_at(t_next, ndof)
            g_next = self._g_at(t_next, g0, cs, free_dofs)

            # rhs = B·T_n + Δt·[θ·F_{n+1} + (1−θ)·F_n] − acoplamiento Dirichlet.
            rhs = B @ T_free + dt * (
                T_op.T @ (theta * F_next + (1.0 - theta) * F_prev)
            )

            # Acoplamiento con los DOFs prescritos. Dos contribuciones:
            #   - conductividad: −Δt·K_fp·[θ·ḡ_{n+1} + (1−θ)·ḡ_n]
            #   - capacidad: −C_fp·(ḡ_{n+1} − ḡ_n), sólo si ḡ varía en el
            #     tiempo. Es el término que la mayoría de implementaciones
            #     olvida y que sesga el resultado cuando el Dirichlet es un
            #     ciclo térmico: la energía que entra por calentar el nodo
            #     prescrito no aparece si sólo se considera K.
            g_theta = theta * g_next + (1.0 - theta) * g_prev
            rhs -= dt * (T_op.T @ (K @ g_theta))
            if self.dirichlet_func is not None:
                rhs -= T_op.T @ (C @ (g_next - g_prev))

            T_free = factor.solve(rhs)

            T_norm = float(np.max(np.abs(T_free))) if T_free.size else 0.0
            if not np.all(np.isfinite(T_free)) or T_norm > threshold:
                # ADR 0025: la integración se detiene con una excepción
                # tipada y el historial hasta el último paso convergido; no
                # se devuelve un resultado con columnas sin calcular.
                raise trace.fail(TimeIntegrationInstabilityError(
                    time=t_next, solution_norm=T_norm, threshold=threshold,
                    extra_message=(
                        f"{cls}: divergencia detectada en el paso {step + 1}. "
                        f"Con theta={theta:g} el esquema es "
                        + ("incondicionalmente estable: revisa los datos del "
                           "modelo (ρc positiva, conductividad bien condicionada)."
                           if self.is_unconditionally_stable else
                           f"condicionalmente estable: reduce Δt o usa theta ≥ 0.5 "
                           f"(Δt actual: {dt:g} s).")),
                ), t_next)

            T_step = _ensamblar_global(T_free, g_next)
            trace.converged(step + 1, t_next, T_step)
            if step + 1 in store_at:
                trace.store(col_of[step + 1], T_step)

            F_prev, g_prev = F_next, g_next

        T_hist = trace.histories["T"]
        _log.info("  -> %d pasos completados. T ∈ [%.6g, %.6g].",
                   n_steps, float(np.min(T_hist)), float(np.max(T_hist)))

        return trace.finish()

    # ------------------------------------------------------------------
    # Evaluación de cargas y Dirichlet en un instante
    # ------------------------------------------------------------------

    def _F_at(self, t: float, ndof: int) -> np.ndarray:
        """Carga en ``t``: la constante del análisis anterior (ADR 0029) más
        ``F_func(t)``."""
        if self.constant_load is not None:
            reject_follower_loads(self, self.constant_load)
            return np.asarray(self.constant_load, dtype=float).ravel() + self._F_func_at(t, ndof)
        return self._F_func_at(t, ndof)

    def _F_func_at(self, t: float, ndof: int) -> np.ndarray:
        if self.F_func is None:
            return np.zeros(ndof)
        raw = self.F_func(t)
        # Guarda de la carga del instante (ADR 0047, punto 6 (b)).
        reject_follower_loads(self, raw)
        F = np.asarray(raw, dtype=float).ravel()
        if F.size != ndof:
            raise ValueError(  # clase C: F_func de un guion; la que arma el lector tiene el tamaño del modelo
                f"{type(self).__name__}: F_func({t}) devolvió un vector de "
                f"tamaño {F.size}; se esperaban {ndof} (un valor por DOF)."
            )
        return F

    def _g_at(self, t: float, g0: np.ndarray, cs, free_dofs: np.ndarray) -> np.ndarray:
        """Vector ``g`` del modelo afín ``T = T_op·T_libre + g`` en el instante ``t``.

        Sin ``dirichlet_func`` es el ``g0`` declarado. Con ella, sus valores
        en los DOF con Dirichlet declarado entran en
        ``ConstraintSet.build_g``, que reconstruye las filas esclavas de las
        MPC (``g_s = g_mpc,s + Σ α·ḡ_d``); el resto de entradas no se lee,
        salvo para rechazar un valor no nulo en un DOF libre.
        """
        if self.dirichlet_func is None:
            return g0
        cls = type(self).__name__
        values = np.asarray(self.dirichlet_func(t), dtype=float).ravel()
        if values.size != g0.size:
            raise ValueError(  # clase C: dirichlet_func sólo la da un guion (el lector no la arma)
                f"{cls}: dirichlet_func({t}) devolvió un vector de tamaño "
                f"{values.size}; se esperaban {g0.size} (un valor por DOF, "
                "no nulo sólo en los DOF con Dirichlet declarado)."
            )
        libres_con_valor = free_dofs[values[free_dofs] != 0.0]
        if libres_con_valor.size:
            muestra = ", ".join(str(int(d)) for d in libres_con_valor[:8])
            if libres_con_valor.size > 8:
                muestra += f", … (+{libres_con_valor.size - 8})"
            raise ValueError(  # clase C: dirichlet_func sólo la da un guion (el lector no la arma)
                f"{cls}: dirichlet_func({t}) da un valor no nulo en "
                f"{libres_con_valor.size} DOF(s) sin Dirichlet declarado "
                f"[{muestra}]. La función sólo da el valor de los DOF que el "
                "modelo prescribe: declara el Dirichlet con "
                "`fix_dof(\"T\", valor)` para que el DOF sea prescrito."
            )
        return cs.build_g(g0.size, values)
