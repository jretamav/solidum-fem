# solidum_fem/solidum/core/element.py
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from fractions import Fraction
from typing import ClassVar, List, Tuple

import numpy as np

from solidum.core.element_forces import ElementForces
from solidum.core.element_state import ElementState
from solidum.core.errors import InadmissibleIterateError
from solidum.core.material import Material
from solidum.core.node import Node
from solidum.logging import get_logger
from solidum.registry import MaterialRegistry
from solidum.core.errors import InvalidParameterError

_log = get_logger("core.element")
# Aviso de la banda de grieta con elementos cuadráticos: una vez por proceso
# y por (elemento, regla de cuadratura), no una por elemento de la malla.
_crack_band_warned: set = set()


# Valores válidos del kwarg ``lumping`` de :meth:`Element.compute_mass_matrix`
# (ADR 0009 fase 2). Centralizado aquí para que la validación no se duplique
# en cada subclase concreta (auditoría H-1.6).
SUPPORTED_LUMPING: frozenset[str] = frozenset({"consistent", "lumped"})


class UnsupportedLumpingError(InvalidParameterError, NotImplementedError):
    """Discretización de la masa (``lumping``) no admitida. Es un dato
    inválido (la marca de entrada, ADR 0049) y conserva ``NotImplementedError``,
    la clase que prometía :func:`validate_lumping_kwarg`."""


def lumping_problem(lumping) -> str | None:
    """Texto único de un ``lumping`` no admitido (los elementos y los solvers
    que lo reciben; revisión del plan del paso 4 del ADR 0049, K9), o
    ``None`` si es válido."""
    if lumping in SUPPORTED_LUMPING:
        return None
    return (f"lumping={lumping!r} no admitido; admitidos: "
            f"{', '.join(repr(v) for v in sorted(SUPPORTED_LUMPING))}.")


def check_lumping(lumping) -> None:
    """:class:`UnsupportedLumpingError` si ``lumping`` no es un valor
    admitido; la llaman los constructores de los solvers que lo reciben,
    para que el dato se rechace al construir y no al ensamblar la masa."""
    problem = lumping_problem(lumping)
    if problem is not None:
        raise UnsupportedLumpingError(problem)


def validate_lumping_kwarg(lumping: str, elem_class_name: str) -> None:
    """Valida el kwarg ``lumping`` de ``compute_mass_matrix`` contra el set
    canónico del proyecto, con el texto de :func:`lumping_problem`.

    Lanza :class:`UnsupportedLumpingError` (un ``NotImplementedError``) si
    el valor no está soportado. El segundo argumento es el nombre de la
    clase concreta, para que el mensaje le sea útil al usuario.
    """
    problem = lumping_problem(lumping)
    if problem is not None:
        raise UnsupportedLumpingError(f"{elem_class_name}.compute_mass_matrix: {problem}")


#: Formulaciones cinemáticas del camino por lotes (``BATCH_FORMULATION``,
#: ADR 0046 punto 3): conjunto cerrado; el paso 2 lo convierte en la tabla de
#: kernels de ``family.py``.
SMALL_STRAIN = "small_strain"
TOTAL_LAGRANGIAN = "total_lagrangian"
BATCH_FORMULATIONS = (SMALL_STRAIN, TOTAL_LAGRANGIAN)

# Métodos plantilla de :class:`Element` que ninguna subclase redefine (ADR 0048
# puntos 4 y 6), con lo que debe hacerse en su lugar. Lo comprueba
# ``Element.__init_subclass__`` al definir la clase (por resolución, así que ve
# también los mixins), en los módulos de usuario igual; un barrido de
# ``tests/test_constitutive_hooks.py`` lo repite sobre toda subclase cargada.
_HOOK_ADVICE = ("transforme la deformación antes de llamar al gancho (p. ej. reste la "
                "deformación térmica); varias leyes por punto se componen en un material "
                "o una sección")
_FINAL_METHODS = {
    "linearized_response": "elige la evaluación de los análisis de rigidez fija; para "
                           "cambiar la linealización del elemento en u = 0, redefina "
                           "compute_linearized_state",
    "material_response": _HOOK_ADVICE,
    "section_response": _HOOK_ADVICE,
    "interface_response": _HOOK_ADVICE,
    "interface_energy": _HOOK_ADVICE,
    "material_probe": _HOOK_ADVICE,
    "section_probe": _HOOK_ADVICE,
    "internal_forces": "implemente las fuerzas internas del elemento en "
                       "compute_element_forces",
    "stored_energy": "implemente la energía almacenada del elemento en compute_stored_energy",
    "nodal_forces": "implemente las fuerzas nodales del elemento en compute_nodal_forces",
    "compute_internal_forces": "las fuerzas internas (ElementForces) van en "
                               "compute_element_forces; el diccionario legado de "
                               "posproceso, en compute_legacy_output",
    "point_out_of_plane_stress": "la componente fuera del plano la da el material "
                                 "(out_of_plane_stress)",
    "point_out_of_plane_strain": "la componente fuera del plano la da el material "
                                 "(out_of_plane_strain)",
    "output_point_stresses": "el esfuerzo de cada punto en el modelo linealizado sobre una "
                             "base capturada va en linearized_point_stresses",
    "output_point_fields": "el esfuerzo y la deformación de cada punto salen de "
                           "output_point_stresses y compute_gauss_state (o, si el elemento "
                           "convierte su estado, de compute_point_output)",
    "point_output": "la salida de un elemento que convierte su estado va en "
                    "compute_point_output; su linealización sobre una base capturada, en "
                    "linearized_point_output",
}


# Evaluaciones de un elemento con estado propio (``OWN_STATE``) que se guardan
# al definir su clase: ``(nombre, recibe los desplazamientos locales)``.
_OWN_STATE_EVALUATIONS = (("compute_element_state", True), ("compute_gauss_state", False))


def _own_state_guarded(method, local: bool):
    """``method`` con la guarda de una base capturada: con la vista de guarda
    de un elemento con estado propio, evaluar fuera de ``u_b`` es error.
    Toma los desplazamientos con la firma del original (primer parámetro tras
    ``self``), también si se pasan por nombre (revisión del diff de B-i,
    hallazgo 5). También las evaluaciones auxiliares en ``u = 0``
    (``compute_global_stiffness``, diagnósticos): con una base capturada
    instalada, el modelo es el linealizado en la etapa, y el de este elemento
    no se puede formar."""
    import functools
    import inspect

    signature = inspect.signature(method)
    first = list(signature.parameters)[1]

    @functools.wraps(method)
    def guarded(self, *args, **kwargs):
        lin = self._linearization
        if lin is not None and lin.guard_only:
            u = signature.bind(self, *args, **kwargs).arguments[first]
            u_e = u if local else self.get_local_displacements(u)
            lin.require_base(self, u_e, "la evaluación")
        return method(self, *args, **kwargs)

    guarded._own_state_guard = True
    return guarded


def _implements(elem, name: str) -> bool:
    """El elemento (su clase o la propia instancia) redefine la implementación
    ``name`` de :class:`Element`."""
    hook = getattr(elem, name, None)
    return callable(hook) and getattr(hook, "__func__", hook) is not getattr(Element, name)


def defines_stored_energy(elem) -> bool:
    """El elemento conoce su energía almacenada (redefine
    :meth:`Element.compute_stored_energy`: las interfaces, los corrotacionales
    y los sólidos de desplazamientos grandes; ADR 0043 §5, ADR 0038). La
    salida lo decide con la clase, sin evaluarla (ADR 0049, paso 5b)."""
    return _implements(elem, "compute_stored_energy")


def defines_nodal_forces(elem) -> bool:
    """El elemento implementa sus fuerzas nodales sin evaluar el material
    (redefine :meth:`Element.compute_nodal_forces`): la pareja obligatoria de
    :meth:`Element.compute_stored_energy` (ADR 0043 §5). Lo comprueba la
    salida al crear las columnas de energía."""
    return _implements(elem, "compute_nodal_forces")


def defines_element_forces(elem) -> bool:
    """El elemento tiene fuerzas internas seccionales (redefine
    :meth:`Element.compute_element_forces`: barras, cables y marcos). La
    salida recorre sólo esos elementos para las fuerzas internas. Quien las
    implementa da también ``internal_forces_from_nodal`` (lo exige un
    barrido), el detector de la perturbación lineal."""
    return _implements(elem, "compute_element_forces")


# Claves 33 de ``point_output`` en 2D: se definen con la regla de las medidas
# por punto (``core/point_fields.py``, que no importa este módulo) y se
# reexportan aquí para las plantillas de los elementos.
from solidum.core.point_fields import POINT_OUTPUT_OUT_OF_PLANE_KEYS  # noqa: E402,F401
from solidum.core.point_fields import (  # noqa: E402
    PointFields,
    element_point_strains,
    element_point_stresses,
    point_strains_from_output,
    point_stresses_from_output,
    require_measures,
    solid_output_error,
)
from solidum.core.point_quantity import solid_point_quantity  # noqa: E402


def converts_own_state(elem) -> bool:
    """El elemento convierte su propio estado para la salida: implementa
    :meth:`Element.compute_point_output` (contrato de la docstring de
    :class:`Element`; ADR 0046 punto 5). Se pide por la plantilla
    :meth:`Element.point_output`. Lo consultan la salida VTK y la historia."""
    return _implements(elem, "compute_point_output")


def missing_output_linearization(element) -> list[str]:
    """Ganchos que le faltan a ``element`` (instancia o clase) para dar su
    salida por punto en el modelo linealizado sobre una base capturada (ADR
    0048, paso C): ``linearized_point_stresses`` si tiene esfuerzo por punto
    que lee la salida (``has_point_stress_output``) y no lo redefine ni es de
    cinemática lineal con ``compute_gauss_state`` (la reevaluación por
    omisión), y ``linearized_point_output`` si convierte su estado y no lo
    redefine. Criterio único del barrido de contrato y de la comprobación
    antes de calcular de una rama (``branch_output_errors``; revisión del
    diff del paso C-i, hallazgo 9). Los elementos con estado propio no se
    linealizan (su salida fuera de la base es error por otra vía)."""
    from solidum.core.point_quantity import has_point_stress_output
    cls = element if isinstance(element, type) else type(element)
    if getattr(cls, "OWN_STATE", False):
        return []
    missing = []
    if has_point_stress_output(element):
        own = cls.linearized_point_stresses is not Element.linearized_point_stresses
        default = (not getattr(cls, "GEOMETRICALLY_NONLINEAR", False)
                   and callable(getattr(cls, "compute_gauss_state", None)))
        if not (own or default):
            missing.append("linearized_point_stresses")
    if converts_own_state(cls) and cls.linearized_point_output is Element.linearized_point_output:
        missing.append("linearized_point_output")
    return missing


def element_dimension(element) -> int:
    """Dimensión espacial de un elemento (o de una clase de elemento): su
    ``SPATIAL_DIM``, 2 ó 3. Una sola regla para las coordenadas de sus
    nodos, las cargas de cuerpo, de línea y de contorno, y la salida (ADR
    0049, D11; antes se deducía de ``'uz' in DOF_NAMES``, que da 2 para un
    elemento térmico 3D). Una clase registrada que no la declara es un
    contrato roto, no un dato del modelo."""
    d = getattr(element, "SPATIAL_DIM", None)
    if d not in (2, 3):
        cls = element if isinstance(element, type) else type(element)
        raise TypeError(  # clase C: contrato del elemento (SPATIAL_DIM sin declarar)
            f"{cls.__name__} no declara SPATIAL_DIM (2 ó 3), la dimensión del espacio en que "
            f"vive: declárela junto a DOF_NAMES.")
    return d


class ElementInversionError(InadmissibleIterateError):
    """Un elemento de cinemática no lineal se invirtió: ``det F ≤ 0`` en un
    punto de integración (spec ``Quad4TL`` §13, ADR 0046 punto 4).

    No es un error del modelo (no deriva de ``ValueError``): la configuración
    del iterado no es admisible (:class:`InadmissibleIterateError`, ADR 0049
    punto 11). El corrector la trata como un intento no convergido y biseca
    el paso; la búsqueda en línea, como residuo infinito. El ``det J₀`` de la
    referencia no la detecta: ése es un error de malla.
    """

    def __init__(self, element_id, element_type: str, point: int, det_F: float):
        self.point = point
        self.det_F = float(det_F)
        super().__init__(
            f"invertido: det F = {self.det_F:.4g} ≤ 0 en su punto de integración {point}. "
            f"La configuración del iterado no es admisible.",
            element_id=element_id, element_type=element_type)


class Element(ABC):
    """Clase base abstracta para todos los elementos finitos de Solidum FEM.

    Constructor (ADR 0049, punto 4): firma anotada (las magnitudes
    geométricas, ``Annotated[float, Positive]``: decisión D1); lo demás
    (número de nodos, material incompatible, medida del elemento) con
    ``InvalidParameterError`` sin el nombre del elemento: el registro
    antepone ``Nombre(id=N): ``.

    Contrato declarativo de subclases
    ---------------------------------
    DOF_NAMES : ClassVar[List[str]]
        Lista canónica de DOFs por nodo (ej. Quad4: ['ux', 'uy']).
    SPATIAL_DIM : ClassVar[int]
        Dimensión del espacio en que vive el elemento (2 ó 3): cuántas
        coordenadas tiene cada uno de sus nodos y cuántas componentes los
        vectores espaciales que recibe (gravedad, fuerza de cuerpo,
        tracciones, cargas de línea). Es la regla única de la dimensión
        (:func:`element_dimension`; ADR 0049, D11): un nodo con otra cantidad
        de coordenadas se rechaza al construir el elemento, sin recortarlas
        ni completarlas. Se declara junto a ``DOF_NAMES`` (los térmicos,
        junto a ``FLUX_DIM``) y lo vigila el barrido de contrato de
        elementos.
    STRAIN_DIM : ClassVar[int]
        Dimensión de strain que el elemento requiere del material:
            1  → 1D (Truss, Frame; epsilon escalar)
            3  → Voigt 2D plano
            6  → Voigt 3D
        Validado contra `material.STRAIN_DIM` al construir. Los elementos
        térmicos declaran ``FLUX_DIM`` y los de interfaz ``JUMP_DIM`` en su
        lugar, con ``STRAIN_DIM = None``; el tipo de cada elemento lo da
        :func:`solidum.core.point_quantity.point_quantity` (ADR 0043 §3).
    N_INTEGRATION_POINTS : ClassVar[int], default=1
        Puntos de Gauss del elemento. Determina el tamaño del ElementState.
    PRESERVES_SYMMETRY : ClassVar[bool], default=True
        Indica si la matriz tangente del elemento es simétrica cuando lo es
        la del material. ``True`` para todos los elementos derivados de un
        funcional de energía con cargas conservativas (formulación
        variacional estándar). ``False`` para follower loads (presión que
        sigue a la superficie deformada) y formulaciones corrotacionales con
        rotaciones finitas no simetrizadas. La capa algebraica (ADR 0003)
        lo agrega con ``material.IS_SYMMETRIC`` para elegir backend.
    ACCEPTS_UNILATERAL : ClassVar[bool], default=False
        Indica si el elemento es robusto frente a materiales unilaterales
        (``material.IS_UNILATERAL = True``), cuyo módulo tangente puede
        colapsar a cero en algún régimen. Solo elementos preparados para
        manejar rigidez nula localmente (típicamente corotacionales con
        K_G no degenerado) deben sobreescribir a ``True``. Validado en
        construcción para evitar que un truss ordinario acepte un material
        de cable.
    GEOMETRICALLY_NONLINEAR : ClassVar[bool], default=False
        ``True`` si la cinemática del elemento es geométricamente no lineal
        (corrotacional, grandes desplazamientos): su rigidez tangente depende
        de la configuración deformada y de las fuerzas internas (rigidez
        geométrica), así que puede crecer respecto de la de ``U = 0``.
        ``False`` en pequeños desplazamientos: la matriz ``B`` es constante y,
        con un material que sólo pierde rigidez, un mecanismo de la tangente
        inicial lo es en todo el análisis. Lo consulta la red de seguridad de
        los solvers estáticos no lineales (ADR 0019, 2026-09-30) para decidir
        si un pivote nulo de la tangente inicial es un error o sólo un aviso.
    LINEARIZATION : ClassVar[str | None], default=None
        Nombre del elemento registrado de pequeños desplazamientos que es la
        linealización en ``u = 0`` de este elemento geométricamente no lineal,
        construido con los mismos argumentos (``Truss2DCorot`` → ``Truss2D``,
        ``Frame2DEulerCorot`` → ``Frame2DEuler``). Con él, la opción de malla
        ``kinematics: total_lagrangian`` sugiere este elemento cuando el
        declarado no tiene variante de Lagrangiano total (spec ``Quad4TL``
        Q14). Las variantes de Lagrangiano total no lo declaran: su
        linealización es su padre directo. Lo comprueba un barrido (misma
        rigidez en ``u = 0``).
    SMALL_STRAIN_MEASURES : ClassVar[tuple[str, ...]], default=()
        Medidas del rango de pequeñas deformaciones que el elemento vigila
        en los análisis estáticos no lineales (ADR 0045): el nombre de cada
        valor que devuelve :meth:`small_strain_measures`, que el monitor de
        estabilidad compara con el umbral ``small_strain_limit``. Medidas:
        ``axial`` (|ε| de una barra), ``tension`` (ε > 0 de un cable),
        ``fiber`` (|ε| de los puntos de la sección de un marco),
        ``fiber_lower_bound`` (√(ε₀² + (κ·√(I/A))²), cota inferior de la de la
        fibra extrema) y ``chord_rotation`` (θ̄²/6, la deformación axial
        espuria de un marco corrotacional: indicador de malla). **Toda clase
        de elemento registrada la declara en su propio cuerpo** (lo exige un
        barrido): ``()`` si no tiene rango que vigilar, como un elemento de
        pequeños desplazamientos o uno de deformaciones finitas.
    REFERENCE_KWARGS : ClassVar[dict], default={"material": MaterialRegistry}
        Parámetros del constructor que, en el YAML, son el ``id`` de un
        objeto de una familia (de materiales, de secciones…), y el registro
        de esa familia (ADR 0020, P3). El lector YAML valida que el ``id``
        exista en la sección de la familia (``Registry.YAML_SECTION``) y
        pasa el objeto construido. Un elemento térmico declara
        ``{"material": ThermalMaterialRegistry}``; un marco con sección por
        fibras, ``{"material": MaterialRegistry, "section": SectionRegistry}``
        (ADR 0021). La referencia es obligatoria si el constructor no le da
        valor por defecto.
    BATCH_KINEMATICS : ClassVar[callable | None], default=None
        Contrato **opcional** del camino por lotes (ADR 0014): función
        ``@njit`` con la firma ``KIN_SIG`` de
        ``solidum.math.batch.signatures`` — ``detJ = kin(pt, coords, B)``,
        que rellena la matriz ``B`` en el punto natural ``pt`` a partir de
        las coordenadas de referencia. Debe ser **la misma función** que
        usa ``compute_element_state``, para que ambos caminos coincidan a
        precisión de máquina. Un elemento sin ella (o cuyo material no
        declara kernel) sigue el camino por elemento.
    BATCH_FORMULATION : ClassVar[str], default="small_strain"
        Formulación cinemática del camino por lotes (ADR 0046, punto 3):
        ``"small_strain"`` (``ε = B·u`` con la ``B`` de ``BATCH_KINEMATICS``)
        o ``"total_lagrangian"`` (Green-Lagrange con ``B_L(F)`` a partir de
        ``BATCH_GRADIENT``). Un elemento con ``GEOMETRICALLY_NONLINEAR`` y
        ``BATCH_KINEMATICS`` no puede declarar ``"small_strain"``: el kernel
        lineal le daría resultados falsos.
    BATCH_GRADIENT : ClassVar[callable | None], default=None
        Gradiente compilado de las funciones de forma, firma ``KIN_SIG``:
        ``detJ = grad(pt, coords, dN_dx)`` con ``dN_dx`` ``(d, n_nodos)``
        respecto de las coordenadas de referencia. Lo declaran los sólidos en
        Lagrangiano total, cuyo integrador forma ``F`` con él (ADR 0046, punto
        2); los elementos térmicos usan la misma función como su
        ``BATCH_KINEMATICS``.
    BATCH_SCALE : ClassVar[str | None], default=None
        Nombre del atributo escalar por elemento que multiplica el
        diferencial de volumen en el camino por lotes (``"thickness"`` en
        los sólidos planos). ``None`` ⇒ factor 1.
    BATCH_SHAPE_FUNCTIONS : ClassVar[callable | None], default=None
        Función ``N(ξ, η[, ζ]) → (n_nodos,)`` de forma del elemento de
        referencia. Sólo la usa el post-proceso por lotes para situar los
        puntos de Gauss en globales (``points_global = N·X``); sin ella la
        familia devuelve ``points_global = None``. Las bases que ya tienen
        la función como atributo (``_SHAPE_FN``, ``_shape_functions``)
        sobreescriben :meth:`batch_shape_functions` en su lugar.
    REFERENCE_CELL : ClassVar[str | None], default=None
        Celda de referencia del elemento isoparamétrico (ADR 0022):
        ``"quad"`` (cuadrado ``[-1, 1]²``), ``"tri"`` (triángulo de
        coordenadas de área ``ξ, η ≥ 0``, ``ξ + η ≤ 1``), ``"hex"`` o
        ``"tet"``. ``None`` en los elementos sin celda de referencia
        (estructurales 1D).
    CHARACTERISTIC_LENGTH_FACTOR : ClassVar[float | None], default=None
        Longitud característica geométrica de los sólidos para materiales
        con banda de grieta (``Material.uses_characteristic_length``):
        ``h = α·factor·Ω_e^(1/d)``, con ``Ω_e`` el área (``d = 2``) o el
        volumen (``d = 3``) del elemento, la misma en todos sus puntos de
        integración, y ``α`` el de ``CRACK_BAND_LOCALIZATION``. ``factor`` es
        el ancho de una banda de un elemento: 1 en cuadriláteros y hexaedros,
        √2 en triángulos (Rots 1988) y ∛6 en tetraedros, lineales o
        cuadráticos (con el √A de Abaqus los triángulos disipaban
        1.41·G_f·A; decisiones del usuario 2026-11-11). Con un valor, la base
        siembra ``h`` al construir el elemento (necesita ``points``,
        ``weights`` y ``BATCH_KINEMATICS``). ``None``: el elemento no la
        calcula así.
    CRACK_BAND_LOCALIZATION : ClassVar[dict | None], default=None
        Fracción ``α`` del elemento que se ablanda cuando una banda de grieta
        se localiza en él, por clave de la regla de cuadratura. ``None``:
        elemento de deformación lineal a través de la banda (Tri3, Quad4,
        Tet4, Hex8), que se ablanda entero: ``α = 1``. En los cuadráticos la
        deformación varía dentro del elemento y, con gradiente, el
        ablandamiento se localiza en una parte de las filas de puntos de
        Gauss (Jirásek y Bauer 2012, §4; Slobbe, Hendriks y Rots 2013): en
        Quad8 y Quad9, dos de tres con Gauss 3×3 (``α = 13/18``, medido 0.72
        en la viga de Petersson) y una de dos con 2×2 (½). Un cuadrático con
        diccionario sin la regla usada (vacío en Tri6, Hex20, Hex27 y Tet10:
        en Tri6 la fracción varía entre ⅔ y 1 de un triángulo a otro; en 3D no
        está medida) conserva ``α = 1`` y se avisa: no hay un factor
        establecido. Con esfuerzo uniforme el cuadrático se ablanda entero y
        ``α < 1`` sobrestima la energía (1/α). Decisión del usuario
        2026-11-12.
    SEEDS_CHARACTERISTIC_LENGTH : ClassVar[bool], default=False
        El elemento siembra él mismo ``h`` con
        :meth:`_seed_characteristic_lengths` al terminar de construirse
        (barras y marcos). Un material que necesita ``h`` en un elemento
        sin este dato ni ``CHARACTERISTIC_LENGTH_FACTOR`` se rechaza al
        construirlo.
    N_NODES : ClassVar[int | None], default=None
        Número de nodos del elemento. Lo deriva la base de
        ``REFERENCE_NODES`` (y las interfaces, de ``N_FACE_NODES``); lo
        declaran los elementos sin nodos de referencia (barras, cables,
        marcos). El gancho del registro rechaza al construir una lista de
        nodos de otra longitud (``InvalidParameterError``) y el lector del
        YAML, al leer; ningún constructor lo comprueba a mano. Todo elemento
        registrado lo declara (lo exige un barrido); ``None`` sólo en un
        elemento de número de nodos variable, que lo comprueba él mismo.
    REFERENCE_NODES : ClassVar[tuple | None], default=None
        Coordenadas naturales de los nodos en ese orden local, una tupla por
        nodo. Las funciones de forma valen ``N_i(ξ_j) = δ_ij`` en ellos (lo
        exige ``tests/test_reference_nodes_contract.py``). Con este dato el
        generador de mallas estructuradas (``solidum.mesh``) coloca los nodos
        de cualquier elemento sin código propio, y la verificación por
        soluciones manufacturadas (``solidum.verification``) deduce su orden
        de convergencia.
    POINT_STRESS_OUTPUT : ClassVar[bool], default=True
        Un elemento con deformación por punto (``STRAIN_DIM``) guarda en su
        registro un esfuerzo por punto que leen la nube de puntos y las sondas
        de la historia (``point_quantity.has_point_stress_output``). Lo
        declaran falso los que guardan resultantes de sección (los marcos,
        ``FrameSectionMixin``). Se declara, no se deduce de los grados de giro
        (ADR 0048, paso C).
    OWN_STATE : ClassVar[bool], default=False
        El elemento guarda estado constitutivo fuera de ``ElementState`` (ADR
        0048 punto 4): su respuesta no pasa entera por los ganchos
        constitutivos. Lo declara en su cuerpo toda clase con material
        mecánico que redefina ``commit_state``, ``prepare_step`` o
        ``revise_step`` (lo exige un barrido). Fuera de ``solidum/elements/``,
        la prueba sintáctica de los ganchos exime a sus clases.
    INTERNAL_FORCE_NAMES : ClassVar[tuple[str, ...]], default=()
        Las fuerzas internas que da :meth:`internal_forces`, en su orden
        (``COMPONENTS_OF_KIND`` de su familia en ``core/element_forces.py``):
        ``("N",)`` en barras y cables, ``("N", "V", "M")`` en los marcos 2D y
        las seis del marco 3D. Vacía en los demás. La salida las lee de la
        clase, sin evaluar el elemento: las columnas de la historia, los
        campos del VTK y la figura del diagrama se comprueban al leer el
        archivo (ADR 0049, paso 5b). Todo elemento con fuerzas internas la
        declara (lo exige un barrido, que la compara con ``internal_forces``).
    BODY_FORCE_FIELD_UNSUPPORTED : ClassVar[str | None], default=None
        En un elemento con ``compute_body_load`` que no admite la fuerza de
        cuerpo como campo ``b(x)``, la razón, a media frase («no está
        implementada en los cables, que …»); ``None`` si la admite. Con ella
        el elemento rechaza el campo con ``InvalidParameterError`` y la
        lectura del YAML lo rechaza al leer, sin evaluarlo (ADR 0049, paso
        5b). Un barrido compara la declaración con lo que hace el elemento.

    Respuesta constitutiva: ganchos de la clase base (ADR 0048, pieza P11 del ADR 0020)
    ----------------------------------------------------------------------------------
    Todo elemento llega a la respuesta de su material, sección o ley de
    interfaz **sólo** por estos métodos, con el índice del punto explícito; los
    seis leen el estado del punto, ``self.state.vars[g]`` (la energía de la
    interfaz, también el de prueba con ``trial``), y no lo reciben del
    llamador. Así un análisis de rigidez fija puede sustituir la
    respuesta del punto por su linealización sin tocar el elemento. Ninguna
    subclase los redefine (lo comprueba ``__init_subclass__``).

    Invariante: en cada evaluación del elemento (``compute_element_state``,
    ``linearized_response``), cada punto recibe **exactamente una** respuesta
    (``material_response``, ``section_response`` o ``interface_response``);
    toda otra consulta va por las sondas (``material_probe``,
    ``section_probe``). Lo vigilan, en ``tests/test_constitutive_hooks.py``,
    un espía que cuenta las llamadas por punto en todo elemento del arnés y una
    prueba sintáctica: en ``solidum/elements/`` y en los archivos de las demás
    clases de elemento, cualquier referencia a ``compute_state``,
    ``compute_traction``, ``response_*`` o a ``stored_energy`` de otro objeto,
    o tomarlos con ``getattr``, no pasa.

    Con una linealización instalada (:attr:`linearization`, ADR 0048 punto 3),
    los ganchos responden con la linealización de cada punto en el estado
    base y las variables confirmadas (:mod:`solidum.core.linearization`).

    Las consultas de salida de la componente fuera del plano tienen su propio
    punto de acceso, :meth:`point_out_of_plane_stress` y
    :meth:`point_out_of_plane_strain` (en las familias,
    ``Family.points_out_of_plane_stress``): ningún lector llama directamente
    a ``out_of_plane_*`` del material (lo vigila una prueba sintáctica). Con la
    base virgen la fórmula del material ya es la linealización exacta en todo
    el registro (consulta del teórico del 2026-12-14); con una base capturada
    sobre una etapa no lineal, el acceso aplica la tangente de la fórmula
    donde no es afín en σ (``Material.OUT_OF_PLANE_AFFINE``; ADR 0048 punto 4).

    Con una base capturada, los elementos de cinemática no lineal dan en
    :meth:`linearized_response` y en las plantillas de salida el desarrollo de
    Taylor de su respuesta en la base (ADR 0048 punto 6). El esfuerzo de cada
    punto que lee la salida tiene su acceso único, :meth:`output_point_stresses`
    (en las familias, ``Family.output_point_stresses``), y la de los elementos
    que convierten su estado, :meth:`point_output`: con una base capturada y
    ``U`` fuera de la base, el del modelo linealizado en ``U``, calculado desde
    ``U`` sin tocar el estado (ADR 0048, paso C); ningún lector de la salida
    lee el registro de esfuerzos directamente (lo vigila una prueba
    sintáctica). Los sólidos tienen además el acceso único de sus dos medidas
    en seis componentes, :meth:`output_point_fields` (en las familias,
    ``Family.output_point_fields``), con las reglas de
    ``core/point_fields.py`` (serie H3): ningún lector completa σ_zz o ε_zz,
    ni elige entre Cauchy y PK2, por su cuenta (lo vigila otra prueba
    sintáctica). Un elemento con ``OWN_STATE`` no se linealiza:
    ``__init_subclass__`` guarda su ``compute_element_state`` y su
    ``compute_gauss_state``, que fuera de la base de una etapa son error.

    material_response(g, strain) → (σ, D, q de prueba)
        Punto material σ–ε: sólidos, barras, cables y marcos con material.
    section_response(g, e) → (s, k, q de prueba)
        Sección de un marco (fibras o resultantes), con el método que nombra
        ``SECTION_RESPONSE``.
    interface_response(g, jump) → (t, T, q de prueba)
        Ley tracción–salto de una interfaz.
    interface_energy(g, jump, trial=False) → ψ
        Energía almacenada por unidad de área de la ley de interfaz, con el
        estado confirmado o el de prueba del punto.
    material_probe(g, strain) → (σ, D, q de prueba)
        Consulta auxiliar al material del punto, fuera de la evaluación del
        elemento (el esfuerzo inicial en ``u = 0`` de un corrotacional, la
        tangente de su energía almacenada): misma respuesta que
        ``material_response``, pero no cuenta como la respuesta del punto.
    section_probe(g, e) → (s, k, q de prueba)
        La consulta auxiliar a la sección (las fuerzas en ``v = 0`` de un
        marco corrotacional con sección).

    Métodos abstractos a implementar
    --------------------------------
    compute_element_state(u_e) → (K_e, F_int_e)

    Métodos opcionales (implementan análisis específicos)
    -----------------------------------------------------
    compute_mass_matrix(lumping)
        Matriz de masa elemental en ejes globales. Necesaria para análisis
        modal y dinámico (ADR 0009). Si no se sobreescribe, la base lanza
        ``NotImplementedError`` con mensaje claro al ser invocada. El
        contrato declarativo acepta el parámetro ``lumping`` desde el día
        uno (fase 1: solo ``"consistent"``; fases futuras: ``"lumped"``,
        ``"hrz"``, ...) para que la extensión sea aditiva.
    compute_body_load(b), compute_edge_traction(edge, t_vec)
        Cargas distribuidas consistentes. Opcionales según el tipo. En los
        sólidos 2D la carga es una constante o un campo de la posición
        (``b(x)``, ``t(x, n)``; ADR 0022).
    compute_linearized_state(u_e)
        ``(K_e, F_int_e)`` del elemento linealizado en ``u = 0``: la evaluación
        de los análisis de rigidez fija (``FIXED_STIFFNESS``, el lineal; spec
        ``Quad4TL`` Q4). Por omisión, ``compute_element_state``; todo elemento
        con ``GEOMETRICALLY_NONLINEAR`` la redefine (lo exige un barrido) y
        anota en ``state.linearized_trial`` con qué cinemática calculó sus
        esfuerzos. Los análisis no la llaman directamente: llaman a
        :meth:`linearized_response`, que ninguna subclase redefine.
    compute_point_output(U, trial=False)
        Implementación de los elementos que convierten su estado para la
        salida (``converts_own_state``; ADR 0046 punto 5), que se pide por la
        plantilla :meth:`point_output`: ``{"stress", "pk2_stress"}``
        ``(n_g, 6)`` en ``[xx, yy, zz, xy, yz, xz]`` (Cauchy y PK2),
        ``{"strain", "green_lagrange_strain"}`` ``(n_g, n_v)`` (Almansi y
        Green-Lagrange, Voigt *engineering*) y ``"F"`` ``(n_g, d, d)``, desde
        el estado guardado y sin evaluar el material; en 2D, también
        ``{"strain_zz", "green_lagrange_strain_zz"}`` ``(n_g,)``: la
        componente 33 que da el material sobre ``S`` (``NaN`` si no la da), con
        el mismo estado que la de los esfuerzos, y ``"strain_zz_known"``
        ``(n_g,)`` booleana, dónde la da: lo desconocido viaja fuera de banda,
        no en el ``NaN`` (ADR 0049, punto 12, paso 6a-ii;
        ``POINT_OUTPUT_OUT_OF_PLANE_KEYS``). Lo define todo sólido
        (deformación con 3 ó 6 componentes) de cinemática no lineal (lo exige
        un barrido); sin él, la salida escribiría el esfuerzo guardado (PK2)
        rotulado como Cauchy. Su linealización sobre una base capturada va en
        :meth:`linearized_point_output`.
    linearized_point_stresses(U), linearized_point_output(U)
        El esfuerzo de cada punto (la medida que guarda el elemento: σ, PK2,
        la tracción de una interfaz) y la salida convertida en el modelo
        linealizado sobre una base capturada, fuera de la base, calculados
        desde ``U`` sin tocar el estado (ADR 0048, paso C). Los piden las
        plantillas :meth:`output_point_stresses` y :meth:`point_output`. Por
        omisión, en cinemática lineal, la reevaluación por los ganchos de
        ``compute_gauss_state`` (los sólidos); en cinemática no lineal no
        existen y su lectura es error: todo elemento de cinemática no lineal
        con un lector de su esfuerzo por punto los redefine (lo exige un
        barrido).
    compute_self_weight(g)
        Peso propio consistente para la aceleración ``g``. La base lo
        deriva de ``compute_body_load(ρ·g)`` con la densidad del material
        del elemento; lo sobreescribe el elemento cuya masa no viene de un
        único material (un marco con sección por fibras usa ``ρA`` de la
        sección).
    materials()
        Materiales que usa el elemento (por defecto ``[self.material]``).
        Lo recorren las comprobaciones agregadas del ensamblador (densidad
        para masa y peso propio) y de los solvers (simetría).
    compute_element_forces(U, equivalent_load), compute_stored_energy(U, trial),
    compute_nodal_forces(U, trial), compute_legacy_output(U)
        La implementación de las salidas del elemento: sus fuerzas internas
        (elementos 1D), su energía almacenada y sus fuerzas nodales sin
        evaluar el material (ADR 0043 §5) y el diccionario legado de
        posproceso. Se piden por los métodos plantilla :meth:`internal_forces`,
        :meth:`stored_energy`, :meth:`nodal_forces` y
        :meth:`compute_internal_forces`, que ninguna subclase redefine (ADR
        0048 punto 6): con una base de linealización instalada, eligen la
        respuesta del modelo linealizado.

    Métodos heredados (no sobreescribir salvo necesidad)
    ----------------------------------------------------
    commit_state(), state_vars, stresses, get_global_dof_indices,
    get_local_displacements, compute_global_stiffness.
    """

    DOF_NAMES: ClassVar[List[str]]
    SPATIAL_DIM: ClassVar[int | None] = None
    STRAIN_DIM: ClassVar[int]
    N_INTEGRATION_POINTS: ClassVar[int] = 1
    PRESERVES_SYMMETRY: ClassVar[bool] = True
    ACCEPTS_UNILATERAL: ClassVar[bool] = False
    GEOMETRICALLY_NONLINEAR: ClassVar[bool] = False
    LINEARIZATION: ClassVar[str | None] = None
    SMALL_STRAIN_MEASURES: ClassVar[tuple[str, ...]] = ()
    REFERENCE_KWARGS: ClassVar[dict] = {"material": MaterialRegistry}
    BATCH_KINEMATICS: ClassVar = None
    BATCH_FORMULATION: ClassVar[str] = SMALL_STRAIN
    BATCH_GRADIENT: ClassVar = None
    BATCH_SCALE: ClassVar[str | None] = None
    BATCH_SHAPE_FUNCTIONS: ClassVar = None
    REFERENCE_CELL: ClassVar[str | None] = None
    REFERENCE_NODES: ClassVar[tuple | None] = None
    N_NODES: ClassVar[int | None] = None
    CHARACTERISTIC_LENGTH_FACTOR: ClassVar[float | None] = None
    CRACK_BAND_LOCALIZATION: ClassVar[dict | None] = None
    SEEDS_CHARACTERISTIC_LENGTH: ClassVar[bool] = False
    POINT_STRESS_OUTPUT: ClassVar[bool] = True
    OWN_STATE: ClassVar[bool] = False
    INTERNAL_FORCE_NAMES: ClassVar[tuple[str, ...]] = ()
    BODY_FORCE_FIELD_UNSUPPORTED: ClassVar[str | None] = None
    # Referencia débil al dominio que contiene el elemento (pieza P10, ADR
    # 0042). La ponen sólo ``Domain.add_element`` y ``Domain.replace_element``;
    # se lee con :attr:`domain`. No se copia ni se serializa (``__getstate__``):
    # ``Domain.__setstate__`` vuelve a enlazar sus elementos.
    _domain_ref = None
    # Vista sobre la linealización instalada por un análisis de rigidez fija
    # (ADR 0048 punto 3; :attr:`linearization`). La ponen y la quitan sólo
    # ``Assembler.install_virgin_base`` y la retirada de la base. No se copia ni
    # se serializa (``__getstate__``): un dominio copiado no tiene base.
    _linearization = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Número de nodos: dato de la clase, derivado de REFERENCE_NODES si
        # no lo declara (ADR 0049, paso 3b). Lo
        # comprueba el gancho del registro al construir y el lector del YAML
        # al leer, sin comprobaciones a mano en cada constructor.
        ref = cls.REFERENCE_NODES
        if ref is not None:
            declared = cls.__dict__.get("N_NODES")
            if declared is None:
                cls.N_NODES = len(ref)
            elif declared != len(ref):
                raise TypeError(f"{cls.__name__}: N_NODES={declared!r}, pero REFERENCE_NODES "
                                f"tiene {len(ref)} nodos.")
        # La formulación cinemática del camino por lotes es un conjunto
        # cerrado con kernels (tabla de ``math/batch/family.py``): se
        # comprueba aquí, al definir la clase, una sola vez (revisión del
        # arquitecto del plan del paso 2 del ADR 0046, hallazgo 11).
        if cls.BATCH_FORMULATION not in BATCH_FORMULATIONS:
            raise TypeError(
                f"{cls.__name__}.BATCH_FORMULATION = {cls.BATCH_FORMULATION!r}: las "
                f"formulaciones del camino por lotes son {list(BATCH_FORMULATIONS)}. Una "
                f"formulación nueva necesita su entrada en BATCH_FORMULATIONS "
                f"(solidum/core/element.py) y en la tabla de kernels de "
                f"solidum/math/batch/family.py; sin kernel, el elemento no declara "
                f"BATCH_KINEMATICS y va por elemento.")
        for name, advice in _FINAL_METHODS.items():
            if getattr(cls, name) is not getattr(Element, name):
                raise TypeError(
                    f"{cls.__name__} redefine {name} (en su clase o en una de sus bases), "
                    f"método plantilla de Element que ninguna subclase redefine (ADR 0048): "
                    f"{advice}.")
        if getattr(cls, "OWN_STATE", False):
            # Un elemento con estado propio no se linealiza en una base
            # capturada (no toda su respuesta pasa por los ganchos): sus
            # evaluaciones fuera de la base son error (ADR 0048, revisión del
            # plan del paso B, hallazgo 3). La guarda se pone aquí, al definir
            # la clase, para que ningún elemento de usuario tenga que acordarse;
            # también sobre los métodos heredados de un padre sin estado propio.
            for name, local in _OWN_STATE_EVALUATIONS:
                method = getattr(cls, name, None)
                if (callable(method) and not getattr(method, "_own_state_guard", False)
                        and not getattr(method, "__isabstractmethod__", False)):
                    setattr(cls, name, _own_state_guarded(method, local))

    @property
    def domain(self):
        """Dominio que contiene el elemento, o ``None`` (pieza P10, ADR 0042).

        Es el dominio al que lo añadió ``Domain.add_element`` (o
        ``replace_element``) mientras siga vivo y el elemento siga siendo el
        suyo con ese id; si no, ``None``. Para componentes que necesitan ver
        el modelo entero desde un elemento (p. ej. el contorno libre de todo
        el dominio), no para recorrerlo en el ensamblaje.
        """
        ref = self._domain_ref
        dom = ref() if ref is not None else None
        if dom is None or dom.elements.get(self.id) is not self:
            return None
        return dom

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_domain_ref", None)
        state.pop("_linearization", None)
        return state

    def __init__(self, element_id: int, nodes: List[Node],
                 material: Material | None = None):
        self.id = element_id
        self.nodes = nodes
        self.material = material

        self._validate_node_dimension()
        self._validate_material_compatibility()
        self._register_dofs()
        self._init_state()
        self._seed_geometric_characteristic_length()

    # ------------------------------------------------------------------
    # Inicialización compartida
    # ------------------------------------------------------------------

    def _validate_node_dimension(self) -> None:
        """Cada nodo tiene tantas coordenadas como la dimensión del elemento
        (``SPATIAL_DIM``; ADR 0049, D11): en 2D no se admite una tercera,
        ni siquiera nula, y en 3D no se completan dos con z = 0. Antes se
        recortaban o completaban en silencio (un nodo ``[1.5, 0, 5]`` de un
        marco 2D quedaba en ``[1.5, 0]``)."""
        d = element_dimension(self)
        wrong = [node for node in self.nodes if len(node.coordinates) != d]
        if not wrong:
            return
        shown = "; ".join(f"el nodo {node.id} tiene {len(node.coordinates)} "
                          f"({[float(c) for c in node.coordinates]})" for node in wrong[:3])
        more = f" y {len(wrong) - 3} nodo(s) más" if len(wrong) > 3 else ""
        raise InvalidParameterError(
            f"es un elemento {d}D: cada uno de sus nodos lleva {d} coordenadas, y {shown}"
            f"{more}.")

    def _validate_material_compatibility(self) -> None:
        """Atrapa al construir el mismatch material/elemento (1D vs 2D, etc).

        Sin esto el error aparece como `matmul` críptico tras varias iteraciones
        del solver. Con esto, falla inmediatamente con un mensaje claro.
        """
        if self.material is None:
            return
        mat_dim = getattr(self.material, "STRAIN_DIM", None)
        if mat_dim is None:
            from solidum.core.interface_material import InterfaceMaterial
            if isinstance(self.material, InterfaceMaterial) and isinstance(self.STRAIN_DIM, int):
                raise InvalidParameterError(
                    f"{type(self.material).__name__} es una "
                    f"ley de interfaz (tracción frente a salto), no un material de sólido; la "
                    f"usan los elementos de interfaz y las restricciones que la declaran.")
            return
        if mat_dim != self.STRAIN_DIM:
            raise InvalidParameterError(
                f"incompatibilidad dimensional. "
                f"El elemento requiere STRAIN_DIM={self.STRAIN_DIM} pero el material "
                f"{type(self.material).__name__} declara STRAIN_DIM={mat_dim}. "
                f"Use un material 1D con elementos Truss/Frame, 2D con Quad/Tri, etc."
            )
        cls = type(self)
        if (getattr(self.material, "uses_characteristic_length", False)
                and cls.CHARACTERISTIC_LENGTH_FACTOR is None
                and not cls.SEEDS_CHARACTERISTIC_LENGTH):
            raise InvalidParameterError(
                f"el material "
                f"{type(self.material).__name__} necesita la longitud característica "
                f"h de cada punto de integración (banda de grieta) y este elemento no "
                f"la proporciona. La proporcionan las barras, los marcos y los "
                f"sólidos 2D y 3D (Tri3, Quad4, Tri6, Quad8, Quad9, Hex8, Tet4, Hex20, "
                f"Hex27, Tet10)."
            )
        if getattr(self.material, "IS_UNILATERAL", False) and not self.ACCEPTS_UNILATERAL:
            raise InvalidParameterError(
                f"material unilateral "
                f"{type(self.material).__name__} no admitido. Su módulo tangente "
                f"puede colapsar a cero y degenerar la matriz global en este "
                f"elemento. Use un elemento que lo acepte (p. ej. Cable2DCorot o "
                f"Cable3DCorot) o sustituya el material por uno bilateral."
            )

    def _register_dofs(self) -> None:
        for node in self.nodes:
            for dof_name in self.DOF_NAMES:
                node.add_dof(dof_name)

    def _init_state(self) -> None:
        init_stress = 0.0 if self.STRAIN_DIM == 1 else np.zeros(self.STRAIN_DIM)
        self.state = ElementState(self.N_INTEGRATION_POINTS, init_stress=init_stress)

    def _seed_geometric_characteristic_length(self) -> None:
        """Siembra ``h = α·factor·Ω_e^(1/d)`` en todos los puntos de un sólido
        (``CHARACTERISTIC_LENGTH_FACTOR``, ``CRACK_BAND_LOCALIZATION``), sólo
        si el material la usa.

        ``Ω_e = Σ_g w_g·det J_g`` con la cuadratura y la cinemática del propio
        elemento (``BATCH_KINEMATICS``): exacta para el área o el volumen de
        un elemento isoparamétrico con la regla de integración del elemento.
        """
        factor = type(self).CHARACTERISTIC_LENGTH_FACTOR
        if factor is None or not getattr(self.material, "uses_characteristic_length", False):
            return
        factor = factor * self._crack_band_localization()
        points = np.asarray(getattr(self, "points"), dtype=np.float64)
        weights = np.asarray(getattr(self, "weights"), dtype=np.float64)
        dim = points.shape[1]                 # la de la medida Ω_e (exponente 1/d)
        coords = np.ascontiguousarray(self.get_coordinate_matrix())
        kin = type(self).BATCH_KINEMATICS
        B = np.zeros((self.STRAIN_DIM, len(self.nodes) * len(self.DOF_NAMES)))
        measure = 0.0
        for pt, w in zip(points, weights):
            measure += w * kin(np.ascontiguousarray(pt), coords, B)
        if not measure > 0.0:
            raise InvalidParameterError(
                f"medida del elemento "
                f"{measure:.4g} ≤ 0; no se puede calcular su longitud característica.")
        h = factor * measure ** (1.0 / dim)
        self._seed_characteristic_lengths(np.full(self.state.num_ip, h))

    def _crack_band_localization(self) -> float:
        """``α`` de ``CRACK_BAND_LOCALIZATION`` para la regla de este
        elemento, con un aviso único por proceso y por (elemento, regla) en
        los cuadráticos: la corrección sólo es fiable con la banda alineada
        con la malla (Jirásek y Bauer 2012), o no hay factor establecido."""
        table = type(self).CRACK_BAND_LOCALIZATION
        if table is None:
            return 1.0
        key = getattr(self, "quadrature_key", None)
        alpha = table.get(key) if key is not None else None
        tag = (type(self).__name__, key)
        if tag not in _crack_band_warned:
            _crack_band_warned.add(tag)
            name = f"{type(self).__name__} (cuadratura {key or 'dada por puntos'})"
            # El aviso describe la limitación y no recomienda un orden de
            # elemento: lo que Solidum recomienda lo decide el usuario
            # (Reglas §3; 2026-11-12).
            if alpha is None:
                _log.warning(
                    f"Banda de grieta con {name}: no hay un factor de localización "
                    f"establecido para este elemento y esta regla; h es el ancho del "
                    f"elemento (α = 1). En flexión la banda de un elemento cuadrático "
                    f"puede ablandarse sólo en una parte de sus puntos de Gauss y "
                    f"disipar menos que G_f (Jirásek y Bauer 2012): sin corrección, "
                    f"Quad8 y Tri6 disiparon un 20-30 % menos en la viga de "
                    f"Petersson. Con esfuerzo uniforme en el elemento, que se ablanda "
                    f"entero, disipa G_f.")
            else:
                frac = Fraction(alpha).limit_denominator(100)
                _log.warning(
                    f"Banda de grieta con {name}: h multiplicada por α = {frac} "
                    f"({alpha:.4f}), la fracción del elemento que se ablanda cuando, "
                    f"en flexión, la banda se localiza en una parte de sus puntos de "
                    f"Gauss (Jirásek y Bauer 2012). La corrección es fiable con la "
                    f"banda alineada con la malla. Con la banda inclinada respecto de "
                    f"la malla la respuesta resulta demasiado dúctil, y con esfuerzo "
                    f"uniforme en el elemento, que se ablanda entero, la energía "
                    f"disipada es G_f/α = {1.0 / alpha:.4g}·G_f.")
        return 1.0 if alpha is None else float(alpha)

    def _seed_characteristic_lengths(self, lengths) -> None:
        """Entrega a cada punto de integración su longitud característica.

        La llama la subclase al terminar de construirse, cuando ya conoce su
        geometría: ``lengths[g]`` es la longitud ``h`` asociada al punto
        ``g`` (``L`` en una barra; ``w_g·L`` en un marco con sección). Los
        materiales con :attr:`~solidum.core.material.Material.uses_characteristic_length`
        reciben su estado inicial de :meth:`~solidum.core.material.Material.initial_point_state`;
        los demás no cambian. Con sección, la sección reparte ``h`` entre
        sus puntos materiales. Un ``h`` inadmisible para el material se
        rechaza aquí, al construir, nombrando el elemento.
        """
        lengths = np.asarray(lengths, dtype=float).reshape(-1)
        if lengths.shape[0] != self.state.num_ip:
            raise InvalidParameterError(
                f"{lengths.shape[0]} longitudes "
                f"características para {self.state.num_ip} puntos de integración."
            )
        self.characteristic_lengths = lengths
        section = getattr(self, "section", None)
        if section is not None:
            if not any(getattr(m, "uses_characteristic_length", False)
                       for m in section.materials()):
                return
        elif not getattr(self.material, "uses_characteristic_length", False):
            return
        for g, h in enumerate(lengths):
            # Un h inadmisible lo rechaza el material con la marca de entrada
            # (InvalidParameterError, que nombra el material); el envoltorio
            # del registro le antepone este elemento (ADR 0049, punto 4).
            if section is not None:
                seeded = section.initial_states(characteristic_length=float(h))
            else:
                seeded = self.material.initial_point_state(float(h))
            self.state.vars[g] = copy.deepcopy(seeded)
            self.state.vars_trial[g] = copy.deepcopy(seeded)

    # ------------------------------------------------------------------
    # Acceso al estado interno (heredado por todas las subclases)
    # ------------------------------------------------------------------

    @property
    def state_vars(self):
        return self.state.vars

    @property
    def stresses(self):
        return self.state.stresses

    def commit_state(self) -> None:
        """Confirma las variables internas trial como estado convergido.

        Se llama una vez por paso de carga, después de que el solver converja.
        Para materiales puramente elásticos es esencialmente un no-op pero el
        método debe existir.
        """
        self.state.commit()

    def materials(self) -> list:
        """Materiales que usa el elemento (ADR 0021 §4).

        Por defecto ``[self.material]`` (lista vacía si el elemento no tiene
        material). Lo sobreescribe un elemento que usa varios materiales o
        ninguno directamente: un marco con sección por fibras devuelve los
        materiales de sus fibras. Las comprobaciones agregadas del
        ensamblador (``density`` para masa y peso propio) y de los solvers
        (``IS_SYMMETRIC``, ADR 0003) recorren esta lista en vez de leer
        ``element.material``, así que ven todos los materiales del elemento.
        """
        material = getattr(self, "material", None)
        return [] if material is None else [material]

    def small_strain_measures(self, U_global: np.ndarray) -> dict[str, float]:
        """Medidas del rango de pequeñas deformaciones en ``U_global``
        (ADR 0045): ``{nombre: valor}`` con nombres de
        :attr:`SMALL_STRAIN_MEASURES` y valores adimensionales comparables con
        el umbral ``small_strain_limit`` (una deformación). Es **pura**: sólo
        cinemática, sin evaluar el elemento ni tocar su estado (no borra las
        fuerzas confirmadas que reutiliza el posproceso, ADR 0040). Por
        omisión, ninguna."""
        return {}

    # ------------------------------------------------------------------
    # Contrato abstracto
    # ------------------------------------------------------------------

    @abstractmethod
    def compute_element_state(self, u_e: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Calcula la matriz tangente local K_e y el vector de fuerzas internas F_int_e.

        Actualiza variables internas en estado *trial* (sin commitear).

        Returns
        -------
        K_e      : ndarray (ndof_e × ndof_e)
        F_int_e  : ndarray (ndof_e,)

        Raises
        ------
        InadmissibleIterateError
            Si ``u_e`` no es una configuración admisible del elemento (ADR
            0049, punto 11): invertido (:class:`ElementInversionError`),
            longitud actual nula de un corrotacional, o la causa que lance su
            material. Nunca un ``ValueError``: el corrector abandona el paso y
            el solver lo repite más corto. Si el elemento no conoce la causa
            de su material, el ensamblaje la ubica en él.
        """

    def compute_linearized_state(self, u_e: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(K_e, F_int_e)`` del elemento linealizado en ``u = 0``: la
        evaluación de un **análisis lineal** (``LinearSolver``).

        Decisión del usuario del 2026-11-30 (spec ``Quad4TL``, Q4; ADR 0046
        punto 10): en un análisis lineal, un elemento de cinemática no lineal
        (``GEOMETRICALLY_NONLINEAR``) se comporta como su linealización en el
        estado base ``u = 0``: rigidez, deformación ``B·u``, esfuerzo y energía
        idénticos a los del elemento de cinemática lineal. Así el balance de
        energía y las reacciones de un análisis lineal son exactos. Por
        omisión, la evaluación de siempre (en un elemento de cinemática lineal
        las dos coinciden); lo redefinen los de cinemática no lineal, que anotan
        en su estado (``state.linearized_trial``) con qué cinemática calcularon
        sus esfuerzos, para la salida.
        """
        return self.compute_element_state(u_e)

    def linearized_response(self, u_e: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(K_e, F_int_e)`` del elemento en un análisis de rigidez fija: la
        evaluación que piden el ensamblador y la perturbación lineal.

        Método plantilla (ADR 0048 punto 6) que ninguna subclase redefine (lo
        comprueba ``__init_subclass__``): elige la linealización del elemento.
        Con la base virgen (o sin base), su linealización en ``u = 0``,
        :meth:`compute_linearized_state`, que sí redefinen los elementos de
        cinemática no lineal. Con una base capturada sobre una etapa no
        lineal, un elemento de cinemática no lineal da el desarrollo de Taylor
        de su respuesta en la base, ``f_b + K_b·(u − u_b)`` (``K_b`` y ``f_b``
        recalculados en ``u_b`` con el estado confirmado); los demás, su
        evaluación con la linealización de cada punto, que ya es exacta.
        """
        lin = self._linearization
        if lin is not None and lin.guard_only:
            lin.require_base(self, u_e, "la evaluación")
            return self.compute_element_state(u_e)
        if lin is not None and lin.captured and self.GEOMETRICALLY_NONLINEAR:
            K_b, f_b = lin.base_response(self)
            du = np.asarray(u_e, dtype=np.float64) - self._base_displacements()
            return K_b, f_b + K_b @ du
        return self.compute_linearized_state(u_e)

    def _base_displacements(self):
        """``u_b``, los desplazamientos locales del elemento (orden de
        ``compute_element_state``) en la base capturada instalada, o ``None``
        sin ella (sin base, con la virgen, con la vista de guarda). Único sitio
        que los lee (revisión del diff del paso C-i, hallazgo 6): la vista de un
        elemento suelto con registro los guarda (``lin.u_b``); la compartida
        de una familia o de los sueltos sin registro los toma del campo global
        de la base (``lin.base_U``)."""
        lin = self._linearization
        if lin is None or not lin.captured:
            return None
        if lin.u_b is not None:
            return lin.u_b
        if lin.base_U is None:
            return None
        return np.asarray(self.get_local_displacements(lin.base_U), dtype=np.float64)

    def _base_increment(self, U_global: np.ndarray):
        """``Δu_e = u_e − u_b`` (vector local, orden de
        ``compute_element_state``) si hay una base capturada sobre una etapa no
        lineal y ``U_global`` se aparta de ella en los grados de libertad del
        elemento; ``None`` sin base, con la virgen, con la vista de guarda o en
        ``U = u_b``. Predicado puro, único sitio que decide «fuera de la base»
        por elemento (revisión del plan del paso C, hallazgo 8; su gemelo por
        arreglos es ``Family._elements_off_base``, con una prueba de
        equivalencia): no evalúa el elemento ni toca su estado.

        Con la base **virgen** no decide nada (no hay desarrollo de Taylor):
        la salida decide con :meth:`_reads_registry`."""
        u_b = self._base_displacements()
        if u_b is None:
            return None
        du = np.asarray(self.get_local_displacements(U_global), dtype=np.float64) - u_b
        return du if np.any(du) else None

    def _reads_registry(self, U_global: np.ndarray, trial: bool) -> bool:
        """¿Vale en ``U_global`` el registro de esfuerzos guardado del elemento
        (el de prueba con ``trial``, el confirmado sin él)? Predicado puro de
        las plantillas de la salida por punto (:meth:`output_point_stresses`,
        :meth:`point_output`); su gemelo por arreglos es
        ``Family._elements_off_base``.

        Sin base, sí: el registro es el que dejó el análisis. Con una base
        capturada, sólo en ``U = u_b`` (:meth:`_base_increment`; ``trial`` no
        interviene: el estado de prueba de un elemento de cinemática no lineal
        es el de la base). Con la virgen, donde lo dice la base
        (``LinearizationBase.registry_point``): el de prueba, donde se evaluó
        el modelo por última vez; el confirmado, donde lo dejó el último
        commit de salida, que tras un estático lineal es ``U_lin`` y no
        ``u = 0`` (paso C-ii del ADR 0048; revisión del diff del paso C-i,
        hallazgo 2: una perturbación sobre un estático lineal leía en su ``U``
        el registro del estático, 84.6 % *medido*)."""
        lin = self._linearization
        if lin is None:
            return True
        if not lin.zero_base:
            return self._base_increment(U_global) is None
        if lin.registry is None:
            return True
        point = lin.registry.registry_point(trial)
        if point is None or np.shape(point) != np.shape(U_global):
            return False
        get = self.get_local_displacements
        d = (np.asarray(get(U_global), dtype=np.float64)
             - np.asarray(get(point), dtype=np.float64))
        return not np.any(d)

    def _taylor_at(self, U_global: np.ndarray, what: str):
        """``(K_b, f_b, Δu_e, vista)`` si la salida ``what`` del
        elemento en ``U_global`` es la del desarrollo de Taylor en una base
        capturada (cinemática no lineal, ``U`` distinto de la base en sus
        grados de libertad); ``None`` si es la del propio elemento: sin base,
        con la virgen, con cinemática lineal o en ``U = u_b``, donde el estado
        confirmado es el de la base. Con la vista de guarda de un elemento con
        estado propio, fuera de ``u_b`` es error. Sólo vectores locales: el
        coste no depende del tamaño del modelo (revisión del diff de B-i,
        hallazgo 1); el campo global de la base es ``lin.base_U``, sin copia."""
        lin = self._linearization
        if lin is None or lin.zero_base:
            return None
        if lin.guard_only:
            lin.require_base(self, self.get_local_displacements(U_global), what)
            return None
        if not self.GEOMETRICALLY_NONLINEAR:
            return None
        du = self._base_increment(U_global)
        if du is None:
            return None
        K_b, f_b = lin.base_response(self)
        return K_b, f_b, du, lin

    def _at_base(self, U_global: np.ndarray) -> bool:
        """Hay una base capturada y ``U_global`` son sus desplazamientos en los
        grados de libertad de un elemento de cinemática no lineal: las
        salidas leen el estado confirmado, que es el de la base."""
        return (self.GEOMETRICALLY_NONLINEAR and self._base_displacements() is not None
                and self._base_increment(U_global) is None)

    def ensure_output_at_base(self, U_global: np.ndarray, what: str) -> None:
        """Comprueba que ``what``, una salida antigua que lee el estado
        guardado del elemento (el diccionario legado de
        :meth:`compute_internal_forces`), es la del modelo linealizado en
        ``U_global``.

        Con una base capturada sobre una etapa no lineal, el estado guardado
        es el de la base: en un elemento de cinemática no lineal que no
        convierte su estado (barras, cables y marcos corrotacionales), fuera de
        ``u_b`` esa salida no está disponible y es error; sus magnitudes están
        en :meth:`internal_forces` y en :meth:`output_point_stresses` (revisión
        del plan del paso C, hallazgo 6). Con la vista de guarda de un
        elemento con estado propio, fuera de ``u_b`` también es error. Sin
        base, con la virgen, con cinemática lineal o en un elemento que
        convierte su estado (que da su salida linealizada) no comprueba nada."""
        lin = self._linearization
        if lin is None or lin.zero_base:
            return
        if lin.guard_only:
            lin.require_base(self, self.get_local_displacements(U_global), what)
            return
        if self.GEOMETRICALLY_NONLINEAR and not converts_own_state(self):
            if self._base_increment(U_global) is not None:
                raise ValueError(lin.stored_state_message(self, what))

    # ------------------------------------------------------------------
    # Esfuerzo por punto de la salida (ADR 0048, paso C)
    # ------------------------------------------------------------------

    def output_point_stresses(self, U_global: np.ndarray, trial: bool = False) -> list:
        """El esfuerzo de cada punto que describe la salida en ``U_global``:
        la medida que guarda el elemento (σ en Voigt, el PK2 de un sólido de
        cinemática no lineal, la tracción de una interfaz, σ escalar de una
        barra), una lista de arreglos 1D, uno por punto.

        Método plantilla (ADR 0048, paso C) que ninguna subclase redefine:
        acceso único de los lectores de la salida (nube de puntos, sondas de la
        historia) al esfuerzo de un elemento suelto; el de las familias es
        ``Family.output_point_stresses``. Donde vale el registro guardado
        (confirmado o, con ``trial``, de prueba; :meth:`_reads_registry`), ése,
        como siempre: sin base, en ``U = u_b`` de una base capturada, y con la
        virgen donde se evaluó o se confirmó por última vez. Fuera de él, con
        una base instalada, el del modelo linealizado en ``U``,
        :meth:`linearized_point_stresses`, calculado desde ``U`` sin tocar el
        estado. Con la vista de guarda de un elemento con estado propio, fuera
        de ``u_b`` es error."""
        lin = self._linearization
        if lin is not None and lin.guard_only:
            lin.require_base(self, self.get_local_displacements(U_global),
                             "el esfuerzo por punto de la salida")
        if self._reads_registry(U_global, trial):
            st = self.state
            stored = st.stresses_trial if trial else st.stresses
            return [np.atleast_1d(np.asarray(s, dtype=float)) for s in stored]
        out = self.linearized_point_stresses(U_global)
        return [np.atleast_1d(np.asarray(s, dtype=float)) for s in out]

    def linearized_point_stresses(self, U_global: np.ndarray):
        """El esfuerzo de cada punto (la medida que guarda el elemento) en el
        modelo linealizado sobre la base instalada (capturada sobre una etapa
        no lineal, o la virgen en ``u = 0``), en ``U_global``, desde ``U`` y
        sin tocar el estado: lo pide la plantilla
        :meth:`output_point_stresses` donde el registro guardado no vale.

        Por omisión, en un elemento de cinemática lineal con
        ``compute_gauss_state`` (los sólidos), su reevaluación en ``U``: los
        ganchos ya responden con la linealización de cada punto en la base. En
        los demás no existe (error): un elemento de cinemática no lineal la
        redefine con la linealización de sus medidas, y uno de cinemática
        lineal sin ``compute_gauss_state`` (barras, interfaces), con la
        reevaluación de sus puntos por los ganchos (lo exige un barrido)."""
        if not self.GEOMETRICALLY_NONLINEAR and callable(getattr(self, "compute_gauss_state",
                                                                  None)):
            return np.asarray(self.compute_gauss_state(U_global)["stress"], dtype=float)
        from solidum.core.linearization import linearized_output_unavailable
        raise linearized_output_unavailable(self, "el esfuerzo por punto de la salida",
                                            "linearized_point_stresses")

    def output_point_fields(self, U_global: np.ndarray, trial: bool = False, *,
                            stresses: bool, strains: bool):
        """El esfuerzo y la deformación de cada punto que describe la salida
        en ``U_global`` (``PointFields`` de ``core/point_fields.py``: σ o Cauchy
        y PK2, ε o Almansi y Green-Lagrange, en seis componentes; ``None`` la
        medida que no se pide). Las banderas no tienen valor por omisión: una
        lectura de una sola medida no paga la otra.

        Método plantilla que ninguna subclase redefine: acceso único de los
        lectores de la salida que leen el estado con que el análisis equilibró
        el paso (nube de puntos, sondas de la historia) a las medidas de un
        sólido suelto (``has_solid_point_output``); el de las familias es
        ``Family.output_point_fields``. En un elemento que convierte su estado,
        las de **una** :meth:`point_output`. En los demás, **una** evaluación
        del esfuerzo de salida (:meth:`output_point_stresses`, con las
        variables de ``trial``), con la que se forman σ_zz y ε_zz en 2D, y ε
        de :meth:`compute_gauss_state` en ``U`` (con una base instalada, la
        del modelo linealizado). El VTK por celda, función pura de ``U``, forma
        las suyas con las mismas reglas desde su reevaluación
        (``element_point_stresses``, ``element_point_strains``)."""
        require_measures(stresses, strains)
        q = solid_point_quantity(self)
        if q is None:
            raise solid_output_error(type(self).__name__)
        if converts_own_state(self):
            po = self.point_output(U_global, trial)
            return PointFields(point_stresses_from_output(po) if stresses else None,
                               point_strains_from_output(po) if strains else None)
        planar = q.dim == 3
        sigma = (self.output_point_stresses(U_global, trial) if stresses or planar
                 else None)
        s = element_point_stresses(self, sigma, trial) if stresses else None
        e = None
        if strains:
            eps = self.compute_gauss_state(U_global)["strain"]
            e = element_point_strains(self, eps, sigma, trial)
        return PointFields(s, e)

    def point_output(self, U_global: np.ndarray, trial: bool = False) -> dict:
        """Medidas de salida en cada punto de un elemento que convierte su
        estado (``converts_own_state``; ADR 0046 punto 5): Cauchy y PK2,
        Almansi y Green-Lagrange y ``F`` (claves en
        :meth:`compute_point_output`).

        Método plantilla (ADR 0048, paso C) que ninguna subclase redefine, con
        el despacho de :meth:`output_point_stresses`: donde vale el registro
        guardado (:meth:`_reads_registry`), :meth:`compute_point_output` desde
        el estado guardado (confirmado o de prueba); fuera de él, con una base
        instalada, :meth:`linearized_point_output`, la salida del modelo
        linealizado en ``U``."""
        if not converts_own_state(self):
            raise NotImplementedError(
                f"{type(self).__name__} no convierte su estado para la salida (no define "
                f"compute_point_output): su esfuerzo por punto se lee con "
                f"output_point_stresses.")
        lin = self._linearization
        if lin is not None and lin.guard_only:
            lin.require_base(self, self.get_local_displacements(U_global),
                             "la salida por punto (point_output)")
        if self._reads_registry(U_global, trial):
            return self.compute_point_output(U_global, trial)
        return self.linearized_point_output(U_global)

    def compute_point_output(self, U_global: np.ndarray, trial: bool = False) -> dict:
        """La implementación de :meth:`point_output` de un elemento que
        convierte su estado, desde el estado guardado (contrato en la docstring
        de :class:`Element`). Por omisión no existe."""
        raise NotImplementedError(
            f"{type(self).__name__} no define compute_point_output.")

    def linearized_point_output(self, U_global: np.ndarray) -> dict:
        """La salida de :meth:`point_output` en el modelo linealizado sobre la
        base instalada (capturada o virgen), en ``U_global``, desde ``U`` y sin
        tocar el estado. Por omisión no existe (error): la redefine todo
        elemento que convierte su estado (lo exige un barrido)."""
        from solidum.core.linearization import linearized_output_unavailable
        raise linearized_output_unavailable(self, "la salida por punto (point_output)",
                                            "linearized_point_output")

    # ------------------------------------------------------------------
    # Respuesta constitutiva: ganchos de la clase base (ADR 0048, P11)
    # ------------------------------------------------------------------

    def material_response(self, g: int, strain):
        """``(σ, D, q de prueba)`` del material del elemento en su punto ``g``
        para la deformación ``strain`` (Voigt, o escalar en barras y marcos),
        desde el estado confirmado del punto, ``self.state.vars[g]``.

        Es el único camino del elemento a su material (pieza P11 del ADR
        0020): la usan los bucles de integración y las reevaluaciones de la
        salida. El elemento guarda lo que devuelve en su estado de prueba como
        hasta ahora. Una llamada por punto y por evaluación: cualquier otra
        consulta al material del punto va por :meth:`material_probe`. Sin una
        linealización instalada, es la respuesta del material
        (``compute_state``); con ella, la linealización del punto en el estado
        base, ``σ_b + D_b·(ε − ε_b)`` con las variables ``q_b`` (ADR 0048).
        """
        lin = self._linearization
        if lin is not None:
            return lin.material_response(self, g, strain, record=True)
        return self.material.compute_state(strain, self.state.vars[g])

    def section_response(self, g: int, e):
        """``(s, k, q de prueba)`` de la sección del elemento en su punto ``g``
        para las deformaciones generalizadas ``e``, desde el estado confirmado
        del punto: el método de la sección que nombra ``SECTION_RESPONSE``
        (``response_2d`` o ``response_3d``). Una llamada por punto y por
        evaluación; las demás consultas, por :meth:`section_probe`. Con una
        linealización instalada, ``s_b + k_b·(e − e_b)`` (ADR 0048)."""
        lin = self._linearization
        if lin is not None:
            return lin.section_response(self, g, e, self._section_method(), record=True)
        return self._section_law(g, e)

    def interface_response(self, g: int, jump):
        """``(t, T, q de prueba)`` de la ley de interfaz del elemento en su
        punto ``g`` para el salto local ``jump``, desde el estado confirmado
        del punto (``compute_traction`` de la ley). Con una linealización
        instalada, ``t_b + T_b·(δ − δ_b)`` (ADR 0048)."""
        lin = self._linearization
        if lin is not None:
            return lin.interface_response(self, g, jump)
        return self.material.compute_traction(jump, self.state.vars[g])

    def interface_energy(self, g: int, jump, trial: bool = False) -> float:
        """Energía almacenada por unidad de área ``ψ`` de la ley de interfaz en
        el punto ``g`` para el salto ``jump``, con el estado confirmado del
        punto o, con ``trial``, el de prueba: el que devolvió la ley para ese
        salto (``stored_energy`` de la ley; ADR 0043 §4). Con una
        linealización instalada, la del modelo linealizado,
        ``ψ_b + t_b·Δδ + ½·Δδᵀ·T_b·Δδ`` (ADR 0048 punto 4)."""
        lin = self._linearization
        if lin is not None:
            return lin.interface_energy(self, g, jump, trial)
        vars_ = self.state.vars_trial if trial else self.state.vars
        return self.material.stored_energy(jump, vars_[g])

    def material_probe(self, g: int, strain):
        """``(σ, D, q de prueba)`` del material en el punto ``g`` con su estado
        confirmado: una consulta auxiliar, fuera de la evaluación del elemento
        (el esfuerzo inicial en ``u = 0`` de un corrotacional, la tangente de
        su energía almacenada).

        Da lo mismo que :meth:`material_response`, pero no cuenta como la
        respuesta del punto: cuando un análisis de rigidez fija registre la
        respuesta de cada punto en su estado base (ADR 0048 punto 5), estas
        consultas no la sustituyen, sea cual sea el orden de las llamadas.
        Con una linealización instalada, la misma respuesta afín del punto.
        """
        lin = self._linearization
        if lin is not None:
            return lin.material_response(self, g, strain, record=False)
        return self.material.compute_state(strain, self.state.vars[g])

    def section_probe(self, g: int, e):
        """``(s, k, q de prueba)`` de la sección en el punto ``g`` con su estado
        confirmado: la consulta auxiliar de :meth:`section_response`, como
        :meth:`material_probe` lo es de :meth:`material_response` (las
        fuerzas en ``v = 0`` de un marco corrotacional con sección). Llama a la
        sección directamente, no a :meth:`section_response`: así la consulta no
        cuenta nunca como la respuesta del punto."""
        lin = self._linearization
        if lin is not None:
            return lin.section_response(self, g, e, self._section_method(), record=False)
        return self._section_law(g, e)

    def _section_method(self):
        """El método de respuesta de la sección del elemento (``SECTION_RESPONSE``)."""
        section = getattr(self, "section", None)
        if section is None:
            raise TypeError(f"{type(self).__name__}(id={self.id}) no tiene sección; su "
                            f"punto material se evalúa con material_response.")
        return getattr(section, self.SECTION_RESPONSE)

    def _section_law(self, g: int, e):
        """La respuesta de la sección en el punto ``g`` con su estado
        confirmado; la comparten :meth:`section_response` y :meth:`section_probe`."""
        return self._section_method()(e, self.state.vars[g])

    def point_out_of_plane_stress(self, g: int, sigma, trial: bool = False) -> float:
        """``σ_zz`` del punto ``g`` para el esfuerzo del plano ``sigma =
        [σ_xx, σ_yy, σ_xy]`` (en un sólido de cinemática no lineal, el PK2 y su
        ``S_33``), con las variables internas confirmadas del punto o, con
        ``trial``, las de prueba: ``out_of_plane_stress`` del material.

        Punto de acceso único de la salida por elemento a la componente fuera
        del plano (ADR 0048 punto 4); el de las familias es
        ``Family.points_out_of_plane_stress``. Ningún lector llama al
        material directamente (lo vigila una prueba sintáctica). Sin base o
        con la virgen, es la fórmula del material con el estado del punto, que
        ya es la linealización exacta; con una base capturada sobre una etapa
        no lineal, la linealización de esa fórmula en el esfuerzo de la base
        si no es afín en ``σ`` (``OUT_OF_PLANE_AFFINE``,
        ``out_of_plane_stress_tangent``).
        """
        vars_ = self._point_vars(g, trial)
        lin = self._linearization
        if lin is not None and lin.captured:
            return float(lin.out_of_plane(self, g, sigma, vars_, "stress"))
        return float(self.material.out_of_plane_stress(sigma, vars_))

    def point_out_of_plane_strain(self, g: int, sigma, trial: bool = False) -> float | None:
        """``ε_zz`` del punto ``g`` para el esfuerzo del plano ``sigma``, o
        ``None`` si el material no la da: ``out_of_plane_strain`` del material
        con las variables internas confirmadas (o de prueba) del punto. Mismo
        punto de acceso único y misma linealización en una base capturada que
        :meth:`point_out_of_plane_stress`."""
        vars_ = self._point_vars(g, trial)
        lin = self._linearization
        if lin is not None and lin.captured:
            return lin.out_of_plane(self, g, sigma, vars_, "strain")
        return self.material.out_of_plane_strain(sigma, vars_)

    def _point_vars(self, g: int, trial: bool):
        """Variables internas confirmadas (o de prueba) del punto ``g``
        (``None`` si el elemento no tiene estado). Un punto que no existe es
        un error del lector, no el estado virgen."""
        state = getattr(self, "state", None)
        if state is None:
            return None
        return (state.vars_trial if trial else state.vars)[g]

    @property
    def linearized_kinematics(self) -> bool:
        """La cinemática del estado confirmado es la linealización en ``u = 0``
        (la base virgen instalada; spec ``Quad4TL`` Q4, ADR 0048 punto 7): la
        leen las salidas de los elementos de cinemática no lineal que
        reconstruyen sus fuerzas o su energía del estado confirmado. Se deriva
        de la base, no se guarda. Con una base capturada sobre una etapa no
        lineal es falsa aunque esté en ``u = 0``: el estado confirmado es el
        de la etapa, con su cinemática completa."""
        lin = self._linearization
        return lin is not None and lin.zero_base

    @property
    def linearization(self):
        """Vista del elemento sobre la linealización instalada por un análisis
        de rigidez fija (:class:`~solidum.core.linearization.ElementLinearization`),
        o ``None`` sin ella (ADR 0048 punto 3). La pone y la quita el
        ensamblador; con ella, los ganchos constitutivos responden con la
        linealización de cada punto en el estado base."""
        return self._linearization

    # ------------------------------------------------------------------
    # Gancho de inicio de paso (ADR 0020, P5)
    # ------------------------------------------------------------------

    def prepare_step(self, U_committed: np.ndarray) -> None:
        """Prepara el elemento al inicio de un paso de carga, antes del Newton.

        Parte del contrato genérico de un elemento (ADR 0020, P5), como la
        tarea de inicio de paso de un elemento de usuario de FEAP. Lo invocan
        los solvers que avanzan por pasos una vez por intento de paso, con el
        campo de desplazamientos **convergido** del paso anterior. La
        implementación base es no-op; lo sobreescriben los elementos que
        toman decisiones discretas entre pasos (activar una grieta o un
        contacto) y que se romperían si las tomaran dentro del Newton, donde
        los predictores lineales oscilan sobre el umbral (chattering).
        Debe ser idempotente para el mismo ``U_committed``: tras una
        bisección el solver repite la llamada.

        Parameters
        ----------
        U_committed : np.ndarray
            Campo global de desplazamientos convergido del paso anterior. El
            elemento extrae los DOFs locales con ``get_local_displacements``
            si los necesita.
        """
        # No-op por defecto. Subclases pueden sobreescribir.

    # ------------------------------------------------------------------
    # Gancho de revisión del paso convergido (ADR 0041, P9)
    # ------------------------------------------------------------------

    def revise_step(self, U_converged: np.ndarray) -> bool:
        """Revisa una decisión discreta con el campo convergido del propio
        paso, antes de confirmarlo.

        Parte del contrato genérico de un elemento (ADR 0041, P9), como la
        comprobación de fin de paso de un elemento de usuario de FEAP. El
        corrector compartido lo invoca al converger cada intento de paso y
        antes de confirmar el estado. Si algún elemento devuelve ``True``, el
        intento no se confirma: se repite desde su iterado inicial, con la
        decisión nueva, hasta que ninguno cambia (cascada). Así la decisión no
        llega un paso tarde, y tampoco se toma dentro de las iteraciones, donde
        el predictor oscila sobre el umbral (chattering).

        Contrato:

        - devolver ``True`` sólo si cambió una decisión que obliga a repetir
          el intento; la repetición la acota ``MAX_STEP_REVISIONS`` (agotado,
          el intento fracasa), así que conviene que los cambios sean finitos
          (con decisiones irreversibles, como activar una grieta, lo son);
        - **idempotente**: con el mismo campo y sin cambios intermedios,
          devuelve ``False``;
        - no tocar el estado confirmado ni las restricciones o la topología
          del modelo (el ensamblador lo comprueba): el intento repetido parte
          del mismo estado confirmado; lo que cambia es la decisión discreta,
          que el elemento conserva.
        - El ensamblador sólo lo llama en puntos que el solver va a confirmar
          (no en uno que rebasa el final de un trazado).

        La implementación base devuelve ``False``. :meth:`prepare_step` (P5)
        sigue disponible; un elemento puede usar los dos.

        Parameters
        ----------
        U_converged : np.ndarray
            Campo global de desplazamientos convergido del intento, todavía
            sin confirmar.

        Returns
        -------
        bool
            ``True`` si el elemento cambió una decisión discreta y el intento
            debe repetirse.
        """
        return False

    # ------------------------------------------------------------------
    # Contrato opcional para análisis modal y dinámico (ADR 0009)
    # ------------------------------------------------------------------

    def compute_mass_matrix(self, lumping: str = "consistent") -> np.ndarray:
        """Matriz de masa elemental en ejes globales, ordenada como ``compute_element_state``.

        El contrato base lanza ``NotImplementedError`` para señalar que la
        subclase no la implementa. El ``Assembler.assemble_mass_matrix``
        intercepta el fallo y reporta de forma agregada qué tipos de
        elemento carecen de masa, evitando que un análisis modal se cuelgue
        en runtime con un mensaje críptico.

        Parameters
        ----------
        lumping : {"consistent"}, default "consistent"
            Estrategia de discretización de la inercia (ADR 0009 §1). En la
            fase 1 solo se admite ``"consistent"`` (masa de Galerkin
            ``∫ρ·NᵀN dΩ``); las subclases deben lanzar
            ``NotImplementedError`` para otros valores hasta que la rama
            correspondiente se implemente (e.g. ``"lumped"``, ``"hrz"``).
            El parámetro vive en la firma desde el día uno para que añadir
            esas ramas sea aditivo y no rompa llamadores existentes.

        Returns
        -------
        np.ndarray, shape (ndof_e, ndof_e)
            Matriz de masa simétrica, positiva semi-definida.
        """
        raise NotImplementedError(
            f"{type(self).__name__} no implementa `compute_mass_matrix`. "
            f"El análisis solicitado (modal o dinámico) requiere la matriz "
            f"de masa elemental. Implementa el método en la subclase o "
            f"retira este elemento del modelo."
        )

    # ------------------------------------------------------------------
    # Energía almacenada (ADR 0038 y ADR 0043 §5)
    # ------------------------------------------------------------------

    def stored_energy(self, U_global: np.ndarray, trial: bool = False) -> float | None:
        """Energía almacenada del elemento con el estado confirmado (o de
        prueba, con ``trial``), o ``None`` si el elemento no la conoce por sí
        mismo (:meth:`compute_stored_energy`).

        Método plantilla (ADR 0048 punto 6) que ninguna subclase redefine (lo
        comprueba ``__init_subclass__``): elige la energía del modelo que
        corresponde. Es la del elemento, :meth:`compute_stored_energy`, salvo
        en un elemento de cinemática no lineal con una base capturada sobre
        una etapa no lineal: la del modelo linealizado, ``E_b + f_b·Δu +
        ½·Δuᵀ·K_b·Δu`` con ``E_b`` la del elemento en la base (teórico,
        sección 4); en ``U = u_b``, ``E_b``.
        """
        if self._at_base(U_global):
            return self.compute_stored_energy(U_global, False)
        taylor = self._taylor_at(U_global, "la energía almacenada")
        if taylor is None:
            return self.compute_stored_energy(U_global, trial)
        K_b, f_b, du, lin = taylor
        E_b = self.compute_stored_energy(lin.base_U, False)
        if E_b is None:
            return None
        return float(E_b + f_b @ du + 0.5 * du @ (K_b @ du))

    def nodal_forces(self, U_global: np.ndarray, trial: bool = False) -> np.ndarray:
        """Fuerzas nodales ``f_e`` del elemento (ejes globales, orden de
        ``compute_element_state``) con el estado confirmado (o de prueba), sin
        evaluar el material: la pareja de :meth:`stored_energy` (ADR 0043 §5),
        :meth:`compute_nodal_forces`.

        Método plantilla (ADR 0048 punto 6) que ninguna subclase redefine: es
        :meth:`compute_nodal_forces` del elemento, salvo en un elemento de
        cinemática no lineal con una base capturada: ``f_b + K_b·Δu``; en
        ``U = u_b``, las del estado confirmado.
        """
        if self._at_base(U_global):
            return self.compute_nodal_forces(U_global, False)
        taylor = self._taylor_at(U_global, "las fuerzas nodales")
        if taylor is None:
            return self.compute_nodal_forces(U_global, trial)
        K_b, f_b, du, _ = taylor
        return f_b + K_b @ du

    def compute_nodal_forces(self, U_global: np.ndarray, trial: bool = False) -> np.ndarray:
        """``f_e`` del estado confirmado (o de prueba) sin evaluar el material.

        Lo define todo elemento que redefine :meth:`compute_stored_energy`
        (ADR 0043 §5; lo comprueba la salida al crear las columnas de energía
        con :func:`defines_nodal_forces`). Por omisión no existe.
        """
        raise NotImplementedError(
            f"{type(self).__name__} no define compute_nodal_forces: sus fuerzas nodales "
            f"salen de evaluar el elemento (compute_element_state).")

    def compute_stored_energy(self, U_global: np.ndarray, trial: bool = False) -> float | None:
        """Energía almacenada del elemento con el estado confirmado (o de
        prueba, con ``trial``), o ``None`` si el elemento no la conoce por sí
        mismo. Se pide por el método plantilla :meth:`stored_energy`.

        Con ``None`` (los elementos de cinemática lineal), las energías de la
        historia toman ``½·u_e·f_e``, que es la energía elástica recuperable
        sólo si los materiales del elemento descargan por la secante hasta el
        origen (``SECANT_UNLOADING``, ADR 0038). Un elemento cuya energía no es
        ``½·u_e·f_e`` la devuelve aquí y define además
        :meth:`compute_nodal_forces`, el ``f_e`` del mismo estado, para
        que la salida pueda sustituir su término ``½·u_e·f_e`` (ADR 0043 §5):

        - las interfaces (fricción, holgura inicial): la de su ley, ``Σ_g m_g·ψ_g``;
        - los elementos geométricamente no lineales (``GEOMETRICALLY_NONLINEAR``):
          ``½·q·v``, sus fuerzas por sus deformaciones en sus propios ejes
          (``½·σ·ε·A·L₀`` en una barra), porque ``½·u_e·f_e`` cuenta los
          desplazamientos de cuerpo rígido (ADR 0038, «Enmienda del
          2026-11-29»). Con cinemática lineal las dos cifras coinciden. Sigue
          siendo la energía recuperable sólo con materiales de la secante:
          fuera de las interfaces, la salida lo exige también.

        Si su material no la conoce, lanza ``NotImplementedError``. Una
        redefinición devuelve siempre un número (nunca ``None``): la salida
        decide al leer el archivo, por la clase (``defines_stored_energy``) y
        por sus materiales (``SECANT_UNLOADING``; en una interfaz,
        ``InterfaceMaterial.knows_stored_energy``), si la energía está
        disponible, sin evaluarla (ADR 0049, paso 5b). Lo vigila el barrido de
        elementos.
        """
        return None

    # ------------------------------------------------------------------
    # Peso propio (ADR 0008)
    # ------------------------------------------------------------------

    def compute_self_weight(self, g: np.ndarray) -> np.ndarray:
        """Vector nodal consistente del peso propio para la aceleración ``g``
        (ejes globales, 2 ó 3 componentes según el elemento).

        Por defecto es la fuerza de cuerpo ``b = ρ·g`` con la densidad del
        material del elemento: ``compute_body_load(ρ·g)``. Sólo aplica a
        elementos que implementan ``compute_body_load``. Un elemento cuya
        masa no viene de un único material lo sobreescribe (un marco con
        sección por fibras integra ``ρA = Σ ρ_i A_i``). La comprobación de
        que las densidades existen la hace antes, agregada, el ensamblador
        (``Assembler.assemble_self_weight``).
        """
        return self.compute_body_load(self.material.density * np.asarray(g, dtype=float))

    # ------------------------------------------------------------------
    # API pública de resultados (ADR 0002)
    # ------------------------------------------------------------------

    def internal_forces_from_nodal(self, F_e: np.ndarray, U_global: np.ndarray,
                                   equivalent_load: np.ndarray | None = None
                                   ) -> ElementForces | None:
        """Fuerzas internas a partir de un vector de fuerzas nodales del
        elemento ``F_e`` dado (ejes globales, layout del elemento), con la
        geometría de la configuración ``U_global``: la conversión de
        :meth:`internal_forces` sin evaluar el elemento.

        La usa la perturbación lineal (ADR 0031), cuyas fuerzas son
        ``f_int(u_b) + K_t·Δu``: lineales en el incremento. ``None`` en los
        elementos sin fuerzas internas seccionales (sólidos), como
        :meth:`internal_forces`.
        """
        return None

    def internal_forces_axes_rate(self, F_e: np.ndarray, U_global: np.ndarray, du_e: np.ndarray,
                                  equivalent_load: np.ndarray | None = None
                                  ) -> dict[str, np.ndarray] | None:
        """Derivada direccional de :meth:`internal_forces_from_nodal` respecto
        de la configuración ``U_global``, en la dirección del incremento
        **local** del elemento ``du_e`` (orden de ``compute_element_state``) y
        con las fuerzas nodales ``F_e`` fijas: el giro de los ejes en que se
        proyectan las fuerzas internas, ``{componente: (2,)}`` en la
        convención pública. Local para que su coste no dependa del tamaño del
        modelo (ADR 0048, revisión del diff de B-i, hallazgo 1).

        La perturbación lineal (ADR 0031) la suma con las fuerzas nodales
        netas del estado base, para que sus fuerzas internas sean la
        linealización de las que reporta el análisis no lineal (spec
        Frame2DEulerCorot §11, decisión del usuario del 2026-11-28). ``None``
        cuando los ejes no dependen de la configuración (elementos
        geométricamente lineales).
        """
        return None

    def internal_forces(self, U_global: np.ndarray,
                        equivalent_load: np.ndarray | None = None) -> ElementForces | None:
        """Fuerzas internas en ejes locales — **solo elementos estructurales
        1D** (contrato en :meth:`compute_element_forces`).

        Método plantilla (ADR 0048 punto 6) que ninguna subclase redefine (lo
        comprueba ``__init_subclass__``): elige las fuerzas internas del modelo
        que corresponde. Son las del elemento, :meth:`compute_element_forces`,
        salvo en un elemento de cinemática no lineal con una base capturada
        sobre una etapa no lineal: las del modelo linealizado, la conversión
        de ``f_b + K_b·Δu`` con los ejes de la base más el giro de esos ejes
        (las de la perturbación estática; ``taylor_element_forces``); en
        ``U = u_b``, las del estado confirmado.
        """
        if not _implements(self, "compute_element_forces"):
            return self.compute_element_forces(U_global, equivalent_load)
        taylor = self._taylor_at(U_global, "las fuerzas internas")
        if taylor is None:
            return self.compute_element_forces(U_global, equivalent_load)
        from solidum.core.linearization import taylor_element_forces
        K_b, f_b, du, lin = taylor
        return taylor_element_forces(self, K_b, f_b, lin.base_U, du, equivalent_load,
                                     lin.equivalent_load)

    def compute_internal_forces(self, U_global: np.ndarray) -> dict:
        """Diccionario legado de posproceso (no es el contrato del ADR 0002):
        ``{N, V, M}`` en los marcos, ``{axial_force, stress, strain}`` en las
        barras, ``{stress, strain}`` promediados en los sólidos.

        Método plantilla (ADR 0048 punto 6) que ninguna subclase redefine: es
        :meth:`compute_legacy_output` del elemento. Lee su estado guardado:
        con una base capturada, en un elemento de cinemática no lineal que no
        convierte su estado sólo en ``U = u_b`` (:meth:`ensure_output_at_base`;
        decidido en el paso C del ADR 0048: es la API antigua, sin lectores en
        el programa, y sus magnitudes están en :meth:`internal_forces` y en
        :meth:`output_point_stresses`).
        """
        self.ensure_output_at_base(U_global, "el diccionario de salida compute_internal_forces")
        return self.compute_legacy_output(U_global)

    def compute_legacy_output(self, U_global: np.ndarray) -> dict:
        """La implementación del diccionario legado de
        :meth:`compute_internal_forces`. Por omisión no existe: los elementos
        nuevos implementan :meth:`compute_element_forces` (1D; se pide por
        :meth:`internal_forces`) o :meth:`compute_gauss_state` (sólidos)."""
        raise NotImplementedError(
            f"{type(self).__name__} no tiene el diccionario legado compute_internal_forces; "
            f"use internal_forces (elementos 1D) o compute_gauss_state (sólidos).")

    def compute_element_forces(self, U_global: np.ndarray,
                               equivalent_load: np.ndarray | None = None) -> ElementForces | None:
        """Fuerzas internas en ejes locales — **solo elementos estructurales 1D**.
        Se piden por el método plantilla :meth:`internal_forces`.

        ``equivalent_load`` es el vector nodal consistente (ejes globales,
        layout del elemento) de la carga distribuida aplicada al elemento —
        peso propio o fuerza de cuerpo ensamblados por el ``Assembler``—,
        ya escalado por el factor de carga. Las fuerzas internas en los
        extremos son ``F_int − f_eq`` en ejes locales: con carga
        distribuida ``K·u`` solo da las fuerzas nodales, no las fuerzas
        internas del elemento (un voladizo bajo peso propio tendría
        ``V_i = qL/2`` y ``M_i = −5qL²/12`` en vez de ``qL`` y ``−qL²/2``,
        auditoría 2026-09-22). ``None`` ⇒ sin carga distribuida.

        Contrato canónico del ADR 0002 con **dominio acotado por ADR 0012**:
        aplica a elementos estructurales 1D (trusses, cables, frames 2D/3D)
        que sí tienen fuerzas internas seccionales discretas por extremo
        (``N``, ``V``, ``M``, ``T``) — resultantes integradas de $\\sigma$
        sobre la sección, no esfuerzos. Devuelve un :class:`ElementForces`
        inmutable. Convenciones
        de signo en Reglas.md §5:

        - Frames 2D, trusses y cables: convención de viga estructural
          (``V`` con signo invertido respecto al interno; ``M`` positivo
          = sagging con ``+y`` arriba).
        - Frames 3D: stress-resultant / RHR pura sin inversión de signos.

        Los elementos corotacionales deben usar su ``state`` ya comprometido
        tras la solución (no recomputar desde cero).

        Returns
        -------
        ElementForces | None
            ``None`` para **sólidos 2D y 3D** (Tri3, Quad4, Tri6, Quad8,
            Quad9, Hex8, Tet4). En un sólido continuo el
            equivalente de "fuerza interna seccional" es el campo tensorial
            ``σ(x)``, accesible vía :meth:`compute_gauss_state(U)`. La
            conversión a un único valor representativo por elemento
            (promedio, centroide, ponderado por volumen) la decide cada
            consumidor según su semántica — no la inventa este contrato.

            Las subclases barra/viga/cable implementan este método y
            devuelven el ``ElementForces`` tipado.

        Notes
        -----
        Cierre del ADR 0002 con dominio explícito (ADR 0012, 2026-05-19):
        no es deuda pendiente, es decisión arquitectural. Sólidos exponen
        :meth:`compute_gauss_state` como API canónica de salida; estructurales
        exponen :meth:`internal_forces`. Las dos APIs coexisten porque
        responden a primitivas físicamente distintas — ``σ(x)`` campo
        tensorial vs ``(N, V, M, T)`` resultantes seccionales.

        Adicionalmente, varios elementos exponen un método legado
        :meth:`compute_internal_forces` (implementado en
        :meth:`compute_legacy_output`) que devuelve un ``dict`` ad-hoc
        por familia (``{N, V, M}`` para frames, ``{stress, strain}``
        promediado para sólidos). Es la API histórica para post-proceso
        libre (VTK exporter, scripts) y **no es el contrato del ADR 0002**.
        Coexisten ambas.
        """
        return None

    # ------------------------------------------------------------------
    # Utilidades heredadas
    # ------------------------------------------------------------------

    def get_global_dof_indices(self) -> List[int]:
        """Mapea DOF_NAMES × nodos a índices globales de ecuación."""
        indices = []
        for node in self.nodes:
            for dof_name in self.DOF_NAMES:
                indices.append(node.dofs[dof_name])
        return indices

    def get_local_displacements(self, U_global: np.ndarray) -> np.ndarray:
        """Extrae el vector u_e del campo de desplazamientos global."""
        return U_global[self.get_global_dof_indices()]

    def compute_global_stiffness(self) -> np.ndarray:
        """Matriz de rigidez K_e evaluada en el estado no deformado (u_e = 0).

        Punto de partida del análisis lineal y delegación garantizada en la
        misma `compute_element_state`, asegurando consistencia lineal/no-lineal.

        **No deja huella en el estado trial**: la evaluación en ``u = 0`` es
        auxiliar (rigidez inicial para un análisis lineal, modal o
        dinámico), no un iterado del paso en curso, así que el trial que
        hubiera antes (p. ej. el del último ensamblaje del Newton) se
        restaura al salir. Sin esto, llamar a ``assemble_system`` a mitad
        de un análisis no lineal sobrescribía el trial con el estado en
        ``u = 0`` y un ``commit`` posterior lo consolidaba (deuda #18 de
        ``STATUS.md``).
        """
        ndof_e = len(self.DOF_NAMES) * len(self.nodes)
        state = getattr(self, "state", None)
        snapshot = None if state is None else state.snapshot_trial()
        try:
            K_e, _ = self.compute_element_state(np.zeros(ndof_e))
        finally:
            if snapshot is not None:
                state.restore_trial(snapshot)
        return K_e

    def get_coordinate_matrix(self, ndim: int | None = None) -> np.ndarray:
        """Coordenadas de los nodos en una matriz NumPy (n_nodos × ndim).
        Por omisión ``ndim`` es la dimensión del elemento (``SPATIAL_DIM``);
        una mayor completa con ceros (el VTK escribe tres), una menor es un
        error de contrato: recortaría en silencio una coordenada (revisión del
        diff del paso 6b-iii-b del ADR 0049, AD4)."""
        ndim = element_dimension(self) if ndim is None else ndim
        coords = np.zeros((len(self.nodes), ndim))
        for i, node in enumerate(self.nodes):
            if len(node.coordinates) > ndim:
                raise ValueError(  # clase C: contrato (una llamada que recortaría coordenadas)
                    f"get_coordinate_matrix(ndim={ndim}): el nodo {node.id} tiene "
                    f"{len(node.coordinates)} coordenadas; no se recortan.")
            for j in range(len(node.coordinates)):
                coords[i, j] = node.coordinates[j]
        return coords

    # ------------------------------------------------------------------
    # Datos que el camino por lotes toma del elemento (ADR 0014)
    # ------------------------------------------------------------------

    def batch_quadrature(self) -> Tuple[np.ndarray, np.ndarray]:
        """Puntos ``(n_gp, d)`` y pesos ``(n_gp,)`` de la cuadratura del
        elemento, como arreglos contiguos. Requiere ``self.points`` y
        ``self.weights``, que declaran todos los sólidos isoparamétricos."""
        pts = np.ascontiguousarray(np.asarray(self.points, dtype=np.float64))
        n_gp = pts.shape[0]
        return pts.reshape(n_gp, -1), np.ascontiguousarray(
            np.asarray(self.weights, dtype=np.float64).reshape(n_gp))

    def batch_reference_coordinates(self, ndim: int) -> np.ndarray:
        """Coordenadas de referencia ``(n_nodos, ndim)`` que recibe el kernel
        por lotes. Es la geometría **no deformada**: el kernel recompone lo
        que necesite a partir de ella y de los desplazamientos."""
        return np.ascontiguousarray(self.get_coordinate_matrix(ndim=ndim))

    def batch_shape_functions(self, pts: np.ndarray):
        """Funciones de forma del elemento de referencia en los puntos
        naturales ``pts`` ``(n_gp, d)``: arreglo ``(n_gp, n_nodos)`` o
        ``None`` si el elemento no declara ``BATCH_SHAPE_FUNCTIONS``. Las
        familias lo evalúan una vez (es el mismo para todos sus elementos)
        para obtener ``points_global`` en el post-proceso por lotes."""
        fn = type(self).BATCH_SHAPE_FUNCTIONS
        if fn is None:
            return None
        return np.array([np.asarray(fn(*p), dtype=np.float64).reshape(-1) for p in pts])
