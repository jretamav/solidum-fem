# solidum_fem/solidum/math/solvers/linear.py
"""``LinearSolver`` — un paso, sistema ``K·U = F`` con Dirichlet por eliminación.

Es la linealización completa del modelo en su base (spec ``LinearSolver`` §1,
ADR 0048): sin etapa, el estado virgen en ``u = 0``, ``K_b·U = F − F_int(0)``,
con cada material sustituido por su linealización en ese estado; ningún
análisis lineal confirma variables internas. ``K_b`` y ``F_int(0)`` los da la
base de linealización (:mod:`solidum.math.solvers.linearization`).

La factorización se cachea entre llamadas a :meth:`solve` (ADR 0003), ligada
a la base con que se calculó: la primera llamada toma ``K_b``, reduce a DOFs
libres (ADR 0004) y factoriza; las siguientes reúsan el factor para resolver
con un ``F`` distinto mientras la base siga vigente. El patrón es el mismo que
aplica :class:`NewmarkSolver` a ``A_eff`` y permite barridos baratos sobre
cargas (multiplicidad de cargas, FRF lineal, parametric studies) sin pagar la
factorización en cada llamada.

Si el usuario modifica el modelo entre llamadas sin dejar huella (un material
o un espesor cambiados dentro de un elemento existente) debe invocar
:meth:`invalidate_cache` para forzar reensamblaje y refactorización.
"""
import numpy as np

from solidum.core.dof_names import MECHANICAL_FIELD, THERMAL_FIELD
from solidum.math.linalg import LUSolver, StiffnessProperties, select_solver
from solidum.math.solvers._shared import (
    CholeskyNotPositiveDefiniteError,
    _log,
    applied_load,
    follower_mode,
    domain_is_symmetric,
)
from solidum.math.solvers.linearization import start_analysis
from solidum.math.solvers.diagnostics import IllPosedSystemError
from solidum.math.solvers.model_checks import (
    backward_error_scaling,
    check_linear_solution,
    condition_estimate,
    ensure_no_internal_mechanisms,
    ensure_no_unilateral_interfaces,
    ensure_statically_restrained,
    find_internal_mechanisms,
    warn_if_ill_conditioned,
    warn_if_pivots_unavailable,
)
from solidum.core.solver import Solver
from solidum.registry import SolverRegistry


@SolverRegistry.register
class LinearSolver(Solver):
    """Solucionador de sistemas algebraicos lineales en un solo paso."""
    # Campos que resuelve (ADR 0049, D13); cada solver registrado lo
    # declara en su propio cuerpo.
    FIELDS = frozenset({MECHANICAL_FIELD, THERMAL_FIELD})

    PIPELINE_KIND = "static"
    #: Rigidez fija (ADR 0043, «Consecuencias»): ``True`` si el análisis usa una
    #: rigidez que no se actualiza con el estado; entonces rechaza las leyes de
    #: interfaz unilaterales (el contacto). Lo exige el barrido de solvers.
    FIXED_STIFFNESS = True
    #: Presión seguidora (ADR 0047, punto 6), declarada en el cuerpo de la
    #: clase (no se hereda): la admite; la regla de cómo, ``follower_mode``.
    FOLLOWER_LOADS = True

    def __init__(self, assembler, linear_algebra: str = "auto"):
        self.assembler = assembler
        self.linear_algebra = linear_algebra
        # Cache lazy — se llena en la 1ª llamada a `solve`.
        self._factor = None
        self._T = None
        self._g_full = None
        self._F_dir = None
        self._F_int0 = None
        self._n_free = None
        # Número de condición estimado de la K reducida y escalada por la
        # diagonal (capa 4 del ADR 0019); ``None`` hasta factorizar, con el
        # backend iterativo o con K no simétrica. Llega a
        # ``SolveResult.condition_estimate``.
        self.condition_estimate: float | None = None
        #: Base de linealización con que se factorizó (ADR 0048); ``None`` en
        #: la conducción estacionaria, que no tiene base.
        self.linearization = None
        self._thermal = False

    def invalidate_cache(self) -> None:
        """Descarta la factorización cacheada.

        Necesario sólo si el modelo cambia entre llamadas a :meth:`solve`
        (nuevos elementos, nuevas BCs, cambios de materiales). Para
        barrido de cargas con el mismo modelo no hace falta — la cache
        sobrevive entre invocaciones de ``solve``.
        """
        self._factor = None
        self._T = None
        self._g_full = None
        self._F_dir = None
        self._F_int0 = None
        self._n_free = None
        self.condition_estimate = None
        self.linearization = None
        # Las cachés del Assembler (topología, restricciones, masa) también.
        self.assembler.invalidate()

    def _resolve_base(self):
        """Base de linealización del análisis (sin etapa: la virgen en
        ``u = 0``; con historia confirmada, error, Q16 (c)), o ``None`` en la
        conducción estacionaria."""
        # El contacto requiere un análisis no lineal (decisión del usuario del
        # 2026-11-26, ADR 0043).
        ensure_no_unilateral_interfaces(self.assembler.domain, type(self).__name__, "static")
        return start_analysis(self, self.assembler, None, kind="static")

    def _build_cache(self, base) -> None:
        """Toma ``K_b`` (o ensambla ``K`` en la conducción), reduce a libres,
        factoriza y guarda el factor.

        Llamado lazy desde :meth:`solve`. Maneja el fallback
        Cholesky → LU (ADR 0003 §5) si la matriz no es PD efectiva.
        """
        _log.info("--- LINEARSOLVER · ensamblando y factorizando ---")
        self.linearization = base
        self._thermal = base is None
        if base is None:
            self.assembler.assemble_system()
            K_global = self.assembler.K_global.copy()
        else:
            K_global = base.K.copy()
            # Como el ensamblaje de antes: la K del análisis queda a la vista.
            self.assembler.K_global = base.K
        # Red de seguridad, capa 1 (ADR 0019): un mecanismo rígido se
        # rechaza antes de factorizar, con el movimiento libre en palabras.
        ensure_statically_restrained(self.assembler, type(self).__name__)

        # Reducir con F dummy: sólo necesitamos K_red, T y g_full aquí.
        K_red, _F_red_dummy, T, g_full = self.assembler.reduce(
            K_global, np.zeros(self.assembler.ndof),
        )

        # F_dir = T.T · K · g (contribución de Dirichlet no homogéneo).
        # Constante mientras K y g lo sean — se cachea junto al factor.
        F_dir = T.T @ (K_global @ g_full)

        # En estática lineal, si el dominio es simétrico (todos los
        # materiales con tangente simétrica) asumimos PD; si no, LU. El
        # fallback automático Cholesky→LU sigue cubriendo los casos donde
        # la simetría no implique PD (degenerados, casi-singulares).
        is_sym = domain_is_symmetric(self.assembler.domain)
        props = StiffnessProperties(
            is_symmetric=is_sym,
            is_positive_definite=is_sym,
            size=K_red.shape[0],
            near_nullspace=self.assembler.near_nullspace,
        )
        linalg = select_solver(props, override=self.linear_algebra)
        try:
            try:
                factor = linalg.factorize(K_red)
            except CholeskyNotPositiveDefiniteError:
                # Fallback automático SPD→LU (ADR 0003 §5).
                _log.warning("Cholesky reportó no-positividad. Degradando a LU.")
                factor = LUSolver().factorize(K_red)
        except RuntimeError as exc:
            # Red de seguridad, capa 3 (ADR 0019): una factorización directa
            # que no se completa (pivote exactamente nulo, fila vacía: un
            # nudo o un grado de libertad sin rigidez) es la forma extrema de
            # un pivote nulo; se explica en vez de dejar salir el error del
            # backend ("Factor is exactly singular"), y desde el 2026-10-20
            # se localiza el mecanismo con la factorización de K + σ·diag(K).
            found = find_internal_mechanisms(self.assembler, K_red, None) or []
            raise IllPosedSystemError(
                factorization_error=str(exc), solver=type(self).__name__,
                zero_pivots=sum(m.dimension for m in found) or None,
                mechanisms=[m.description for m in found]) from exc
        # Capa 3 sin pivotes (backend iterativo, ADR 0019, 2026-09-30): se
        # avisa una vez por factorización —una por análisis— de que un
        # mecanismo interno que la carga no active no se comprueba.
        warn_if_pivots_unavailable(factor, type(self).__name__)
        # Capa 3 (ADR 0019, ampliación del 2026-10-20): un mecanismo interno
        # se rechaza antes de resolver, localizado, aunque la carga no lo
        # active. Decide la energía del modo, no el tamaño del pivote.
        ensure_no_internal_mechanisms(self.assembler, K_red, factor, type(self).__name__)

        self._factor = factor
        self._K_red = K_red
        self._backward_scaling = backward_error_scaling(K_red)
        # Capa 4 (ADR 0019, 2026-10-27): número de condición estimado con la
        # factorización ya hecha, y aviso si la solución puede perder cifras.
        # La estimación es diagnóstico: si falla, el análisis sigue sin ella.
        try:
            self.condition_estimate = condition_estimate(
                K_red, factor, self._backward_scaling, symmetric=is_sym)
        except (RuntimeError, ArithmeticError, ValueError) as exc:  # captura: diagnóstico opcional; el análisis sigue sin la estimación
            _log.debug(f"LinearSolver: no se pudo estimar el condicionamiento ({exc}).")
            self.condition_estimate = None
        warn_if_ill_conditioned(self.condition_estimate, type(self).__name__)
        self._T = T
        self._g_full = g_full
        self._F_dir = F_dir
        # Fuerzas internas en u = 0 (decisión del usuario del 2026-11-30, spec
        # Quad4TL Q12): el análisis lineal es la linealización completa en
        # u = 0, K₀·U = F − F_int(0), la primera iteración de Newton desde
        # u = 0. Con fuerzas iniciales que no se equilibran (cables
        # pretensados en V) omitirlas daba el desplazamiento con el signo
        # contrario y reacciones que no equilibraban la carga. Sin fuerzas
        # iniciales es cero y el resultado no cambia.
        self._F_int0 = None if base is None else base.initial_forces
        self._n_free = K_red.shape[0]

    def solve(self, F_ext_global: np.ndarray) -> np.ndarray:
        # La factorización sigue valiendo mientras su base sea la instalada y
        # vigente (sólo la clave, sin recorrer el modelo: revisión del diff
        # del paso A, hallazgo 8); si no, se resuelve la base (y sus errores).
        if self._factor is not None and (
                self._thermal or self.assembler.base_is_current(self.linearization)):
            _log.info("--- LINEARSOLVER · reusando factorización cacheada ---")
        else:
            base = self._resolve_base()
            if self._factor is None or base is not self.linearization or (
                    base is None and not self._thermal):
                self._build_cache(base)

        # Presión seguidora (ADR 0047, punto 7): con la base virgen actúa como
        # muerta, f(0); λ·K_L·u es de segundo orden. Sin ella, F tal cual.
        F_ext_global = applied_load(F_ext_global, None, self.assembler, follower_mode(self))
        # F_red = T.T · (F − K · g) = T.T · F − F_dir, con F_dir cacheado.
        F_red = self._T.T @ (F_ext_global if self._F_int0 is None
                             else F_ext_global - self._F_int0) - self._F_dir
        u_red = self._factor.solve(F_red)
        # Red de seguridad, capa 2 (ADR 0019): la solución resuelve el
        # sistema (error hacia atrás normado, desde el 2026-10-20; antes el
        # residuo relativo, que rechazaba contrastes de rigidez legítimos).
        check_linear_solution(self._K_red, u_red, F_red, self._backward_scaling)
        U = self.assembler.expand(u_red, self._T, self._g_full)
        _log.info("  -> CONVERGENCIA ALCANZADA (1 Iteración).")
        return U
