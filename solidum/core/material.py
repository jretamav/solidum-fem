# solidum_fem/solidum/core/material.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, ClassVar

import numpy as np

from solidum.constants import ADMISSIBILITY_TOL_ABS, ADMISSIBILITY_TOL_REL
from solidum.core.errors import InadmissibleIterateError


class BatchMaterialHooks:
    """Contrato opcional del camino por lotes (ADR 0014), común a las
    familias de materiales (mecánicos y térmicos).

    STATE_SCHEMA : ClassVar[dict | None]
        Variables internas como ``{nombre: forma}`` en el orden en que se
        almacenan por filas: ``{"eps_p": (4,), "alpha": ()}``. ``{}`` para
        un material sin historia. **Obligatorio en todo material del
        catálogo** (lo exige el barrido de contratos): con él, el estado
        interno se guarda como arreglos y el commit deja de copiar
        diccionarios, tenga o no el material kernel por lotes. ``None``
        (el default de la base) significa "no declarado" y excluye al
        material del camino por lotes sin más consecuencia.

    BATCH_KERNEL : ClassVar[callable | None]
        Función ``@njit`` con la firma ``MAT_SIG`` de
        ``solidum.math.batch.signatures``. Opcional. Un material cuya
        constitutiva dependa de la instancia (hipótesis plane stress /
        plane strain) sobreescribe :meth:`batch_kernel` en vez del
        atributo.

    Los tres métodos siguientes alimentan al kernel con constantes de la
    familia: :meth:`batch_params` (escalares en el orden que el kernel
    documenta), :meth:`batch_matrix` (la matriz ``C`` del material) e
    :meth:`initial_state` (valores iniciales de las variables internas,
    p. ej. ``κ = κ₀`` en daño). :meth:`batch_report` recibe el número de
    puntos que el kernel marcó con ``flag = 1`` tras cada evaluación (avisos,
    o un error del modelo que el material explica).

    **Iterado no admisible** (ADR 0049, punto 11): si en un punto no hay una
    respuesta válida del material para la deformación del iterado (p. ej. el
    ápice de Drucker-Prager con ψ = 0), el camino por elemento lanza
    :meth:`inadmissible_iterate_error` desde ``compute_state`` (nunca un
    ``ValueError``: no es un error de entrada) y el kernel por lotes marca el
    punto con ``flag = 2`` (``FLAG_INADMISSIBLE`` de
    ``solidum.math.batch.kernels``) sin lanzar, porque una excepción dentro
    del kernel paralelo llega como ``SystemError`` de Numba. La familia
    convierte la marca en la misma excepción y el ensamblaje la ubica en su
    elemento; el corrector abandona el paso y el solver lo repite más corto.
    """

    STATE_SCHEMA: ClassVar[dict | None] = None
    BATCH_KERNEL: ClassVar[Callable | None] = None

    def batch_kernel(self) -> Callable | None:
        return type(self).BATCH_KERNEL

    def batch_params(self) -> np.ndarray:
        return np.zeros(0)

    def batch_matrix(self) -> np.ndarray:
        raise NotImplementedError(
            f"{type(self).__name__} declara un kernel por lotes pero no "
            f"implementa batch_matrix()."
        )

    def initial_state(self) -> dict | None:
        """Estado inicial por punto de Gauss: ceros para todas las variables
        del esquema (``None`` si no hay)."""
        schema = self.STATE_SCHEMA
        if not schema:
            return None
        out = {}
        for name, shape in schema.items():
            shape = tuple(shape)
            out[name] = 0.0 if shape == () else np.zeros(shape)
        return out

    def batch_report(self, n_flagged: int) -> None:
        """Hook tras cada evaluación por lotes con puntos marcados con
        ``flag = 1`` (avisos o un error del modelo que el material explica).
        La marca ``flag = 2`` no llega aquí: es el iterado no admisible
        (:meth:`inadmissible_iterate_error`)."""
        return None

    def inadmissible_iterate_error(self) -> InadmissibleIterateError:
        """La causa de un iterado no admisible en un punto de este material
        (ADR 0049, punto 11), sin elemento: lo ubica el ensamblaje. La lanza
        ``compute_state`` y la usa la familia para la marca ``flag = 2`` del
        kernel por lotes. Un material que la señale sobreescribe este método
        con el texto de su causa (en el programa principal, lo exige
        ``tests/test_inadmissible_iterate.py``). El texto por omisión, que
        sólo verá quien use un material de un módulo de usuario que no la
        describe, lo dice (decisión del usuario del 2026-12-20)."""
        return InadmissibleIterateError(
            f"con {type(self).__name__}: un punto no tiene respuesta admisible del "
            f"material para la deformación del iterado. El material no describe la causa.")

    def batch_out_of_plane_stress(self, sigma: np.ndarray, S: np.ndarray) -> np.ndarray:
        """``σ_zz`` de ``P`` puntos a la vez: ``(P,)`` a partir de los
        esfuerzos ``sigma`` ``(P, n_sigma)`` y de las filas de estado
        committed ``S`` ``(P, n_state)``. Es la versión por arreglos de
        :meth:`Material.out_of_plane_stress` para el post-proceso por
        lotes (exportador VTK).

        Por defecto: ceros si el material no sobreescribe
        ``out_of_plane_stress`` (plane stress, 1D, 3D, térmicos); si lo
        sobreescribe y no aporta versión vectorizada, se evalúa punto a
        punto desempaquetando cada fila (correcto, más lento). Los
        materiales 2D con plane strain del catálogo sobreescriben este
        método con la fórmula vectorizada.
        """
        P = int(sigma.shape[0])
        fn = getattr(type(self), "out_of_plane_stress", None)
        base = getattr(Material, "out_of_plane_stress", None)
        if fn is None or fn is base:
            return np.zeros(P)
        from solidum.math.batch.schema import StateSchema
        schema = StateSchema(self.STATE_SCHEMA or {})
        return np.array([float(self.out_of_plane_stress(sigma[i], schema.unpack(S[i])))
                         for i in range(P)])

    def batch_out_of_plane_strain(self, sigma: np.ndarray, S: np.ndarray) -> np.ndarray | None:
        """``ε_zz`` de ``P`` puntos a la vez, ``(P,)``, para los esfuerzos del
        plano ``sigma`` ``(P, 3)`` y las filas de estado ``S`` ``(P,
        n_state)``, o ``None`` si el material no la da (no redefine
        :meth:`Material.out_of_plane_strain`): la versión por arreglos que usa
        el aviso de rango de las familias en Lagrangiano total (ADR 0046, paso
        3). Por omisión, punto a punto desempaquetando cada fila (``NaN`` en un
        punto donde la fórmula devuelve ``None``); ``Elastic2D`` y
        ``VonMises2D`` la vectorizan. Un material batchable que redefine
        ``out_of_plane_strain`` y la vectoriza debe mantener las dos iguales
        (lo vigila un barrido)."""
        fn = getattr(type(self), "out_of_plane_strain", None)
        base = getattr(Material, "out_of_plane_strain", None)
        if fn is None or fn is base:
            if getattr(self, "hypothesis", None) == 'plane_strain':
                return np.zeros(int(sigma.shape[0]))
            return None
        from solidum.math.batch.schema import StateSchema
        schema = StateSchema(self.STATE_SCHEMA or {})
        values = [self.out_of_plane_strain(sigma[i], schema.unpack(S[i]))
                  for i in range(int(sigma.shape[0]))]
        return out_of_plane_strain_values(self, values)

    def batch_out_of_plane_strain_tangent(self, sigma: np.ndarray, S: np.ndarray) -> np.ndarray:
        """``∂ε_zz/∂σ`` de ``P`` puntos a la vez, ``(P, n_sigma)``: la versión
        por arreglos de :meth:`Material.out_of_plane_strain_tangent` (la
        linealización en una base capturada de una fórmula no afín; revisión
        del arquitecto del plan del paso 3 del ADR 0046, hallazgo 7). Por
        omisión, punto a punto desempaquetando cada fila."""
        from solidum.math.batch.schema import StateSchema
        schema = StateSchema(self.STATE_SCHEMA or {})
        return np.array([np.asarray(self.out_of_plane_strain_tangent(sigma[i], schema.unpack(S[i])),
                                    dtype=np.float64).reshape(-1)
                         for i in range(int(sigma.shape[0]))]).reshape(sigma.shape)

    def batch_out_of_plane_stress_tangent(self, sigma: np.ndarray, S: np.ndarray) -> np.ndarray:
        """``∂σ_zz/∂σ`` de ``P`` puntos a la vez, ``(P, n_sigma)``: la versión
        por arreglos de :meth:`Material.out_of_plane_stress_tangent`, que usa
        la salida por familias con una base capturada (ADR 0048 punto 4). Por
        omisión, punto a punto desempaquetando cada fila."""
        from solidum.math.batch.schema import StateSchema
        schema = StateSchema(self.STATE_SCHEMA or {})
        return np.array([np.asarray(self.out_of_plane_stress_tangent(sigma[i], schema.unpack(S[i])),
                                    dtype=np.float64).reshape(-1)
                         for i in range(int(sigma.shape[0]))]).reshape(sigma.shape)


class Material(BatchMaterialHooks, ABC):
    """Clase base abstracta para todos los materiales de Solidum FEM.

    Constructor (ADR 0049, punto 4): firma anotada; el signo de un solo
    parámetro es un marcador (``E: Annotated[float, Positive]``, con
    ``with_note`` si el rechazo merece explicación), y los rangos y los
    cruces se comprueban en el constructor con ``InvalidParameterError``, sin
    el nombre del material en el mensaje (lo pone el registro).

    Contrato de subclases
    ---------------------
    STRAIN_DIM : ClassVar[int]
        Dimensión del vector de deformación que el material espera/produce:
            1  → escalar 1D (Truss, Frame)
            3  → Voigt 2D plano [εxx, εyy, γxy]
            6  → Voigt 3D       [εxx, εyy, εzz, γxy, γyz, γxz]
        Los elementos validan al construirse que `material.STRAIN_DIM`
        coincide con la dimensión que ellos requieren, atajando errores
        que de otro modo aparecerían como `matmul` críptico en runtime.

    PRIMARY_STATE_VAR : ClassVar[str | None]
        Nombre de la clave principal dentro del dict de state_vars
        (ej. 'alpha', 'damage'). Se usa en VtkExporter para exportar
        la variable de estado sin hardcodear nombres. `None` para
        materiales puramente elásticos sin variables internas.

    IS_SYMMETRIC : ClassVar[bool]
        Indica si la contribución del material a la matriz tangente es
        simétrica. ``True`` para elasticidad, daño isótropo, plasticidad
        asociada (J2, etc.). ``False`` para plasticidad no asociada,
        daño anisótropo con back-stress, viscoplasticidad con
        endurecimiento cinemático no asociado. La capa algebraica
        (ADR 0003) lo agrega para elegir entre Cholesky/LDLᵀ/LU.

    IS_UNILATERAL : ClassVar[bool]
        ``True`` para materiales con respuesta unilateral cuyo módulo
        tangente puede colapsar a cero en algún régimen (p. ej. cables
        sin rigidez en compresión, gaps de solo compresión). Solo se
        aceptan en elementos que declaren ``ACCEPTS_UNILATERAL = True``
        — habitualmente formulaciones corotacionales preparadas para
        manejar rigidez nula sin degenerar la matriz global.

    IS_LINEAR_ELASTIC : ClassVar[bool]
        ``True`` sólo si el material es elástico lineal: ``σ = C·ε`` con
        ``C`` constante, sin variables internas y bilateral (ADR 0021).
        Lo exigen los elementos cuya formulación con ``material`` es una
        forma cerrada elástica que escala toda su rigidez con un único
        módulo —los marcos con ``material`` + propiedades geométricas—, y
        que darían resultados incorrectos en silencio con un material
        inelástico. Default ``False``: un material nuevo no pasa esa guarda
        hasta que lo declara expresamente. El barrido de contrato de
        materiales comprueba que la declaración es veraz.

    SECANT_UNLOADING : ClassVar[bool]
        ``True`` si el material descarga por la secante hasta el origen
        (elásticos, daño): la energía elástica recuperable es ``½·σ·ε`` y la
        de toda la estructura, ``½·U·F_int(U)``. La usan las energías de la
        historia de la salida (ADR 0038). Default ``False`` (plasticidad,
        concreto con deformación residual): un material nuevo no la
        declara hasta que es cierta.

    STATE_SCHEMA : ClassVar[dict]
        Variables internas como ``{nombre: forma}`` (ADR 0014). Obligatorio;
        ``{}`` si el material no tiene historia. Ver
        :class:`BatchMaterialHooks` para el resto del contrato por lotes
        (``BATCH_KERNEL``, ``batch_params``, ``batch_matrix``,
        ``initial_state``), todo opcional.

    STATE_ANGLES : ClassVar[tuple[str, ...]]
        Variables internas escalares que son el ángulo de una dirección
        (la de una grieta fija, en radianes). El VTK por celda no las
        promedia —la media de direcciones de puntos distintos, o de un
        punto sin grieta, no es una dirección—; se leen en el archivo por
        puntos de integración (ADR 0036). Default ``()``.
    STATE_ANGLE_KINDS : ClassVar[dict[str, str]]
        Qué dirección es cada ángulo de ``STATE_ANGLES``: ``"normal"`` (la
        normal de un plano material, como la de una grieta; se transforma con
        ``F⁻ᵀ``) o ``"line"`` (una línea material; con ``F``). Con elementos de
        cinemática no lineal, la salida escribe además el ángulo en la
        configuración deformada, ``<nombre>_current`` (ADR 0046 punto 5).
        Obligatoria para cada nombre de ``STATE_ANGLES``, sin valor por omisión
        (lo exige el barrido de materiales): el tipo es física del material.

    OUT_OF_PLANE_AFFINE : ClassVar[bool | None]
        ``True`` si las fórmulas de la componente fuera del plano que redefine
        el material (:meth:`out_of_plane_stress`, :meth:`out_of_plane_strain`)
        son afines en ``σ`` con las variables internas fijas: entonces su valor
        con el esfuerzo linealizado de un análisis de rigidez fija sobre una
        etapa no lineal es exactamente su linealización (ADR 0048 punto 4).
        Si no lo son (p. ej. lineales a trozos por el signo de los esfuerzos
        principales), el material implementa la tangente,
        :meth:`out_of_plane_stress_tangent` (y
        :meth:`out_of_plane_strain_tangent`). Todo material que redefina una
        de esas fórmulas declara una de las dos cosas (lo exige un barrido,
        que comprueba además numéricamente la afinidad declarada); sin
        declaración (``None``), un análisis de rigidez fija sobre una etapa no
        lineal da error al pedir esa salida.

    hypothesis : str | None
        Hipótesis del plano de un material 2D (``STRAIN_DIM = 3``):
        ``'plane_stress'`` o ``'plane_strain'``; ``None`` en los demás. Todo
        material 2D la declara, como atributo de la clase o de la instancia o
        como propiedad (lo exige el barrido de materiales). Con ella, la base
        da ``ε_zz = 0`` en deformación plana con cualquier material
        (:meth:`out_of_plane_strain`; decisión del usuario del 2026-12-25,
        ADR 0049 punto 12, paso 6a-ii).
    """

    STRAIN_DIM: ClassVar[int]
    PRIMARY_STATE_VAR: ClassVar[str | None] = None
    IS_SYMMETRIC: ClassVar[bool] = True
    IS_UNILATERAL: ClassVar[bool] = False
    IS_LINEAR_ELASTIC: ClassVar[bool] = False
    SECANT_UNLOADING: ClassVar[bool] = False
    STATE_ANGLES: ClassVar[tuple[str, ...]] = ()
    STATE_ANGLE_KINDS: ClassVar[dict[str, str]] = {}
    OUT_OF_PLANE_AFFINE: ClassVar[bool | None] = None
    hypothesis: str | None = None

    # Densidad física del medio continuo (kg/m³, en las unidades del usuario).
    # Opcional al construir: análisis que no invocan peso propio o matriz de
    # masa no necesitan declararla. Default `None` indica "no declarada".
    # Cuando un consumidor que requiere masa la lee y encuentra `None`, falla
    # con `ValueError` identificando el material — sin posibilidad de fallo
    # silencioso de masa cero. Ver ADR 0008.
    density: float | None = None

    @abstractmethod
    def compute_state(self, strain, state_vars=None):
        """Calcula esfuerzo, módulo tangente/secante y nuevas variables internas.

        Semántica trial/commit
        ----------------------
        ``compute_state`` se llama múltiples veces por paso de carga: una vez
        por cada iteración del solver no lineal (Newton-Raphson, arc-length,
        Newton dinámico). El ``new_state_vars`` devuelto es el estado **trial**
        del paso — refleja la actualización tentativa correspondiente al
        ``strain`` recibido, pero **no se considera definitivo hasta que el
        solver invoque ``commit_all_states()`` al converger el paso**.

        Quien gestiona la promoción trial → committed es el ``ElementState``
        (ver ``solidum.core.element``): cada iteración Newton produce un nuevo
        ``state_vars`` trial; el commit congela los trial actuales como
        committed para que en el siguiente paso se construya el predictor
        elástico a partir del estado convergido (``ε^p_n``, ``α_n``, ``κ_n``,
        ``d_n``, ...).

        Si el paso no converge, el solver llama a la lógica de rollback que
        descarta los trial — los committed sobreviven. Esto es esencial para
        bisección adaptativa y para line search: una llamada a
        ``compute_state`` con un ``strain`` distinto **no contamina** el
        estado committed, sólo el trial corriente.

        Las llamadas a ``compute_state`` deben ser puras respecto al estado
        que el material guarda internamente — toda la historia entra por
        ``state_vars`` y sale por ``new_state_vars``. La instancia ``self``
        sólo contiene parámetros constantes del modelo (E, ν, σ_y, ...) y,
        en los materiales con :attr:`uses_pseudo_time`, la razón de
        incrementos de pseudo-tiempo del intento de paso en curso, que fija
        el ensamblador (ADR 0034); no es historia.

        Returns
        -------
        (stress, tangent_modulus, new_state_vars)
            ``new_state_vars`` es **trial**; el solver decide cuándo
            promoverlo a committed.

        Raises
        ------
        InadmissibleIterateError
            Si no hay respuesta válida del material para ``strain`` (ADR 0049,
            punto 11): lanzar :meth:`inadmissible_iterate_error`, nunca un
            ``ValueError``. El corrector abandona el paso y el solver lo
            repite más corto; el kernel por lotes marca el punto con
            ``flag = 2`` (ver :class:`BatchMaterialHooks`).
        """
        pass

    # ------------------------------------------------------------------
    # Longitud característica del punto de integración
    # ------------------------------------------------------------------

    @property
    def uses_characteristic_length(self) -> bool:
        """``True`` si la respuesta depende de la longitud característica
        ``h`` del punto de integración: un material con ablandamiento
        regularizado por energía de fractura (banda de fisuración, Bažant y
        Oh 1983), cuya rama descendente se ajusta para disipar ``G_f/h`` por
        unidad de volumen. Depende de la instancia (p. ej. sólo si se dio la
        energía de fractura). Por omisión, ``False``."""
        return False

    def initial_point_state(self, characteristic_length: float) -> dict | None:
        """Estado inicial de un punto de integración de longitud
        característica ``h`` (> 0).

        Lo llama el elemento al terminar de construirse, una vez por punto,
        cuando :attr:`uses_characteristic_length` es ``True``; el material
        guarda ``h`` en el estado y lo arrastra en cada ``compute_state``.
        Debe lanzar ``ValueError`` si ``h`` no es admisible (p. ej. una rama
        de ablandamiento que tendría retroceso en el propio material). Por
        omisión, el estado inicial ordinario."""
        return self.initial_state()

    # ------------------------------------------------------------------
    # Pseudo-tiempo del paso (ADR 0034)
    # ------------------------------------------------------------------

    @property
    def uses_pseudo_time(self) -> bool:
        """``True`` si la respuesta del punto depende de la razón de
        incrementos de pseudo-tiempo ``r = Δτ_{n+1}/Δτ_n`` del paso: un
        material integrado con IMPL-EX (Oliver, Huespe y Cante 2008), que
        extrapola su variable histórica con los dos últimos pasos
        convergidos. Depende de la instancia. Por omisión, ``False``."""
        return False

    @property
    def has_consistent_tangent(self) -> bool:
        """``True`` si el módulo tangente que devuelve ``compute_state`` es la
        derivada consistente del esfuerzo respecto de la deformación en el
        punto (ADR 0045). Sólo con ella la inercia de la tangente aceptada
        dice si el equilibrio es estable: con una secante o la elástica
        inicial, el conteo de autovalores negativos no significa nada y el
        análisis lo declara «no evaluado». Por omisión, ``True`` salvo con
        IMPL-EX (:attr:`uses_pseudo_time`), cuya tangente es la secante del
        daño extrapolado (Oliver, Huespe y Cante 2008). Un material nuevo con
        tangente no consistente debe declararlo."""
        return not self.uses_pseudo_time

    def set_pseudo_time_ratio(self, ratio: float | None) -> None:
        """Razón ``r = Δτ_{n+1}/Δτ_n`` del intento de paso en curso, o
        ``None`` fuera de un paso (antes del primero, entre el commit y el
        siguiente intento, y en los análisis lineales y el post-proceso).

        La llama el ensamblador (``Assembler.set_pseudo_time_increment`` y
        ``commit_all_states``) en los materiales con :attr:`uses_pseudo_time`;
        tras cambiarla, refresca los ``batch_params`` de sus familias. Por
        omisión no hace nada."""
        return None

    # ------------------------------------------------------------------
    # Política de tolerancias del criterio de admisibilidad (ADR 0006)
    # ------------------------------------------------------------------

    def admissibility_scale(self, state_vars=None) -> float:
        """Escala característica del criterio de admisibilidad, **en unidades
        de esfuerzo**.

        Se usa para normalizar la tolerancia de la comparación ``f ≤ tol``
        (fluencia, umbral de daño, etc.) según el estado corriente del
        material, garantizando invariancia bajo cambio de unidades y
        adaptatividad ante endurecimiento o evolución de variables internas.

        Returns
        -------
        float
            Esfuerzo característico positivo. El default ``1.0`` solo lo
            usan materiales sin check de admisibilidad (elásticos puros,
            cables); para esos materiales la magnitud es irrelevante porque
            ``admissibility_scale`` no se invoca.
        """
        return 1.0

    def admissibility_tol(self, state_vars=None) -> float:
        """Tolerancia numérica del criterio de admisibilidad, en unidades de esfuerzo.

        Política única del proyecto (ADR 0006), combinada absoluta + relativa::

            tol = ADMISSIBILITY_TOL_ABS + ADMISSIBILITY_TOL_REL · escala

        donde ``escala = admissibility_scale(state_vars)``. Es el **único punto**
        donde vive la fórmula; modificarla aquí propaga a todos los consumidores,
        incluidos los que no pueden invocar ``is_admissible`` por estar dentro
        de un kernel ``@njit`` y precomputar la tolerancia fuera (ver VonMises2D).
        """
        return ADMISSIBILITY_TOL_ABS + ADMISSIBILITY_TOL_REL * self.admissibility_scale(state_vars)

    def is_admissible(self, f: float, state_vars=None) -> bool:
        """Decide si el estado de prueba está dentro de la región admisible.

        Aplica la política estándar combinada absoluta + relativa::

            f ≤ ADMISSIBILITY_TOL_ABS + ADMISSIBILITY_TOL_REL · escala

        donde ``escala = admissibility_scale(state_vars)``. Tanto ``f`` como
        la escala deben venir en unidades de esfuerzo. El término absoluto
        actúa como piso para estados donde ``escala → 0``.
        """
        return f <= self.admissibility_tol(state_vars)

    # ------------------------------------------------------------------
    # Componente fuera del plano (post-proceso de materiales 2D)
    # ------------------------------------------------------------------

    def out_of_plane_strain(self, sigma, state_vars=None) -> float | None:
        """``ε_zz`` de un material 2D en el estado ``σ = [σ_xx, σ_yy, σ_xy]``
        con sus variables internas, o ``None`` si el material no la da.

        En esfuerzo plano ``ε_zz`` no es cinemática: sale de la constitutiva
        (elástica y, con plasticidad, la plástica). La usa el aviso de rango de
        los sólidos en Lagrangiano total (decisión del usuario del 2026-11-30,
        spec ``Quad4TL`` Q10): en esfuerzo plano el espesor se supone constante
        y el aviso dice cuándo deja de valer. Con cinemática no lineal ``σ`` es
        el PK2 y ``ε_zz`` es ``E_33``.

        Por omisión: ``0`` en deformación plana, con cualquier material (es la
        hipótesis; con cinemática no lineal, ``F_33 = 1`` y ``E_33 = 0``;
        decisión del usuario del 2026-12-25), y ``None`` en esfuerzo plano: la
        salida la escribe como desconocida y el aviso usa sólo las del plano.
        Un material la da en todos sus puntos o en ninguno: ``None`` en unos y
        un número en otros es un error de programación del material (ADR 0049,
        punto 12, paso 6a-ii).
        """
        return 0.0 if self.hypothesis == 'plane_strain' else None

    def out_of_plane_stress(self, sigma, state_vars=None) -> float:
        """``σ_zz`` asociada a un estado Voigt 2D ``σ = [σ_xx, σ_yy, σ_xy]``.

        Sólo tiene contenido en materiales 2D bajo *plane strain*, donde
        ``σ_zz ≠ 0`` pero no forma parte del vector que devuelve
        ``compute_state``. Los consumidores de post-proceso (invariantes 3D
        como Von Mises en el exportador VTK) la necesitan para no calcular
        un invariante de plane stress sobre un estado de plane strain.

        El default ``0.0`` cubre plane stress, los materiales 1D y los 3D
        (cuyo ``σ_zz`` ya viaja en el vector Voigt 6D). Las subclases 2D
        con hipótesis plane strain lo sobreescriben con su propia
        constitutiva; ver ``solidum.materials._plane_strain``.
        """
        return 0.0

    def out_of_plane_stress_tangent(self, sigma, state_vars=None) -> np.ndarray:
        """``∂σ_zz/∂σ`` ``(3,)`` de :meth:`out_of_plane_stress` en ``σ`` con las
        variables internas fijas: la linealización de la salida fuera del plano
        en el estado base de un análisis de rigidez fija sobre una etapa no
        lineal (ADR 0048 punto 4). La implementa el material cuya fórmula no
        es afín en ``σ`` (:attr:`OUT_OF_PLANE_AFFINE`); donde no es derivable,
        la de la rama que usa la fórmula en ``σ``."""
        raise NotImplementedError(
            f"{type(self).__name__} no implementa out_of_plane_stress_tangent: declare "
            f"OUT_OF_PLANE_AFFINE = True si su out_of_plane_stress es afín en σ.")

    def out_of_plane_strain_tangent(self, sigma, state_vars=None) -> np.ndarray:
        """``∂ε_zz/∂σ`` ``(3,)`` de :meth:`out_of_plane_strain`, como
        :meth:`out_of_plane_stress_tangent`."""
        raise NotImplementedError(
            f"{type(self).__name__} no implementa out_of_plane_strain_tangent: declare "
            f"OUT_OF_PLANE_AFFINE = True si su out_of_plane_strain es afín en σ.")


def out_of_plane_strain_values(material, values) -> np.ndarray | None:
    """``ε_zz`` de varios puntos desde lo que da ``out_of_plane_strain`` en
    cada uno: ``None`` si no la da en ninguno, el arreglo ``(P,)`` si la da en
    todos. Un material la da en todos sus puntos o en ninguno (ADR 0049, punto
    12, paso 6a-ii): lo desconocido es una propiedad del material, no del
    punto, y viaja fuera de banda hasta la salida (``PointStrains.zz_known``),
    nunca como un ``NaN`` que se confundiría con un desbordamiento. La regla
    única de los lectores por punto (por elemento, por familias y la
    plantilla de los sólidos que convierten su estado)."""
    values = list(values)
    missing = [v is None for v in values]
    if not values or all(missing):
        return None
    if any(missing):
        raise TypeError(  # clase C: un material que da ε_zz en unos puntos y no en otros (contrato de out_of_plane_strain)
            f"{type(material).__name__}.out_of_plane_strain devuelve None en {sum(missing)} de "
            f"{len(values)} puntos y un número en los demás: un material da ε_zz en todos sus "
            f"puntos o en ninguno (ADR 0049, punto 12).")
    return np.array([float(v) for v in values], dtype=np.float64)


def virgin_response(material, state_vars=None):
    """``(σ₀, D₀)``: el esfuerzo y la tangente del material en ``ε = 0`` con un
    estado inicial (por omisión ``material.initial_state()``).

    Fuente única de la respuesta virgen del material (ADR 0048, punto 5 y
    pendiente (vi)): la linealización de un punto en el estado virgen cuando su
    deformación en ``u = 0`` es nula, el módulo de las rigideces de sección
    elásticas y la matriz de la verificación por soluciones manufacturadas. Con
    incremento nulo, la tangente es la de la rama cerrada de una ley no
    derivable en el origen (0 en un cable, ``E`` en el concreto sin
    resistencia a tracción). Es un dato del material, no la respuesta de un
    punto de un elemento (ésa pasa por los ganchos de ``Element``). En todo el
    registro da lo mismo con ``None``, ``initial_state()`` e
    ``initial_point_state(h)`` (*medido* por el teórico el 2026-12-14; lo
    vigila un barrido): ``h`` sólo entra en las ramas de ablandamiento."""
    if state_vars is None:
        initial = getattr(material, "initial_state", None)
        state_vars = None if initial is None else initial()
    dim = int(getattr(material, "STRAIN_DIM", 1))
    strain = 0.0 if dim == 1 else np.zeros(dim)
    sigma, tangent, _ = material.compute_state(strain, state_vars)
    return sigma, tangent


def linear_tangent(material) -> float:
    """Módulo ``E`` de un material 1D elástico lineal: su tangente en el
    origen con el estado virgen (:func:`virgin_response`).

    Lo usan las rigideces de sección elásticas de las barras y los marcos
    (``section_rigidities``), que exigen material elástico lineal."""
    return float(virgin_response(material)[1])
