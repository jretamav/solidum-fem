"""Registries de Solidum FEM (Material, Element, Solver, Quadrature).

Soporta tres formas de registro:

    @MaterialRegistry.register            # nombre = cls.__name__
    class Foo(Material): ...

    @MaterialRegistry.register("Alias")   # nombre explícito
    class Foo(Material): ...

    MaterialRegistry.register("Foo", Foo) # forma legacy explícita

Las clases se descubren automáticamente al importar `solidum` gracias a
`solidum.autodiscover.initialize()`, eliminando la necesidad de mantener
listas de imports en `registry_initialization.py`.

Un registro que declara ``YAML_SECTION`` es una **familia**: el lector YAML
construye sus objetos a partir de esa sección sin conocerla por nombre (ADR
0020, P1). Así un módulo de usuario declara su propia familia sin tocar el
programa principal. Las familias del programa principal son las de
materiales (mecánicos y térmicos) y la de secciones de marco (ADR 0021).

Un objeto de familia se construye con ``cls(**datos)``; si su clase declara
el método de clase ``from_yaml(data, resolve)``, el lector lo usa en su
lugar y le pasa ``resolve(registro, id, contexto)`` para las referencias a
objetos de otras familias ya construidas (ADR 0021 §2).

Al registrar una clase, su ``__init__`` efectivo y su ``from_yaml`` quedan
envueltos (ADR 0049, punto 4): el ``__init__`` comprueba antes de construir
los escalares de la firma anotada, y los dos ponen el componente delante de
todo ``InvalidParameterError`` que lance la construcción (``Quad4(id=12):
…``; encadenado si un componente se construye dentro de otro). Un nombre que
no está registrado lanza ``UnknownComponentError`` (marca de entrada; es
también ``KeyError``).

Mientras dura :meth:`Registry.user_module_scope` (lo abre el lector del
YAML con los ``user_modules`` del archivo), los registros sólo ven las
entradas del programa principal y las de esos módulos de usuario: las de un
módulo cargado antes en la sesión, pero que el archivo no declara, se tratan
como no registradas (ADR 0020, P4). Así un YAML da el mismo resultado en un
proceso nuevo que en una sesión con otros módulos cargados.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, ClassVar, Dict, Iterable, Iterator, Type

from solidum.core.errors import UnknownComponentError
from solidum.core.solver import Solver
from solidum.core.parameters import install as _install_parameter_check
from solidum.user import user_module_of

# Módulos de usuario que ven los registros: ``None`` (por omisión), todos los
# cargados; un conjunto, sólo esos (``Registry.user_module_scope``). Una
# variable de contexto, no un atributo de clase: el alcance se restaura al
# salir aunque falle la lectura, y no se filtra a otro hilo. Por lo mismo, un
# hilo nuevo no lo hereda: el trabajo que una lectura reparta a otros hilos
# debe correr en ``contextvars.copy_context()`` (o ``Thread(context=…)``).
_VISIBLE_USER_MODULES: ContextVar[frozenset | None] = ContextVar(
    "solidum_visible_user_modules", default=None)


def _is_visible(obj) -> bool:
    """``obj`` (una clase registrada o una familia) es del programa
    principal o de un módulo de usuario visible en el alcance actual."""
    visible = _VISIBLE_USER_MODULES.get()
    if visible is None:
        return True
    owner = user_module_of(obj)
    return owner is None or owner in visible


def _check_base(registry, klass: Type) -> None:
    """Una clase que no deriva de la base que exige el registro
    (``REQUIRED_BASE``) se rechaza al registrarla, con un texto claro, en vez
    de fallar después al leer un YAML (validación temprana, Reglas §1)."""
    base = registry.REQUIRED_BASE
    if base is not None and not (isinstance(klass, type) and issubclass(klass, base)):
        raise TypeError(  # clase C: contrato del componente que se registra (programación, no un dato)
            f"{registry._label()} {getattr(klass, '__name__', klass)!r}: debe derivar de "
            f"{base.__module__}.{base.__qualname__}.")
    problem = registry._contract_problem(klass)
    if problem is not None:
        raise TypeError(  # clase C: contrato del componente que se registra (programación, no un dato)
            f"{registry._label()} {getattr(klass, '__name__', klass)!r}: {problem}")


def _store(items: Dict[str, Type], name: str, klass: Type, label: str) -> None:
    """Inscribe ``klass`` bajo ``name`` avisando si pisa a otra clase distinta,
    y envuelve su ``__init__`` efectivo con la comprobación de su firma
    anotada y su ``from_yaml`` con la ubicación de los errores (ADR 0049,
    punto 4: :func:`solidum.core.parameters.install`), lo mismo por
    cualquier camino que construya el objeto (YAML o guion).

    Con el descubrimiento recursivo el ganador de una colisión dependía del
    orden de importación, en silencio. Re-registrar el mismo objeto (p. ej.
    un módulo recargado) no avisa."""
    _install_parameter_check(klass)
    previous = items.get(name)
    if previous is not None and previous is not klass:
        from solidum.logging import get_logger
        get_logger("registry").warning(
            f"{label} '{name}' ya estaba registrado ({previous.__module__}."
            f"{previous.__qualname__}); lo sustituye {klass.__module__}."
            f"{klass.__qualname__}."
        )
    items[name] = klass


class Registry:
    """Base genérica para registries con decorador.

    Cada subclase recibe su propio dict ``_items`` (``__init_subclass__``): si
    lo heredara, compartiría en silencio el almacenamiento de la base. Por eso
    una subclase no lo declara. El método ``register`` admite tres formas (ver
    módulo).

    Una subclase declara sólo atributos públicos (ADR 0020, P1); son todo lo
    que un módulo de usuario necesita para definir su propio registro:

    ``YAML_LABEL``
        Nombre de un objeto del registro en los mensajes de error, tanto del
        lector YAML como del propio registro (``"material térmico"``). En
        minúscula: los mensajes lo insertan a media frase.
    ``SPEC_KIND``
        El ``kind`` de las specs (``docs/specs/*.md``) cuyos componentes viven
        en él. ``tools/spec.py`` localiza el registro por este valor, sin
        lista fija.
    ``YAML_SECTION``
        Sólo en una familia: sección de primer nivel del YAML con sus objetos
        (lista de ``{id, type, …}``). Declararla convierte al registro en una
        familia que el lector YAML recorre sin conocerla por nombre.
    ``REQUIRED_BASE``
        Opcional: la clase de la que debe derivar todo lo que se registra
        (``SolverRegistry``: ``solidum.core.solver.Solver``). Una clase que no
        deriva de ella se rechaza al registrarla.
    """

    _items: Dict[str, Type] = {}
    YAML_SECTION: ClassVar[str | None] = None
    YAML_LABEL: ClassVar[str] = "objeto"
    SPEC_KIND: ClassVar[str | None] = None
    REQUIRED_BASE: ClassVar[type | None] = None

    @classmethod
    def _contract_problem(cls, klass) -> str | None:
        """Lo que la clase ``klass`` incumple del contrato de este registro,
        comprobado al registrarla, o ``None`` (por omisión, nada)."""
        return None
    _families: ClassVar[list] = []
    _spec_kinds: ClassVar[dict] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "_items" not in cls.__dict__:
            cls._items = {}
        kind = cls.__dict__.get("SPEC_KIND")
        if kind is not None:
            other = Registry._spec_kinds.get(kind)
            if other is not None and other.__qualname__ != cls.__qualname__:
                raise ValueError(
                    f"Tipo de spec '{kind}' ya declarado por "
                    f"{other.__module__}.{other.__qualname__}."
                )
            Registry._spec_kinds[kind] = cls
        section = cls.__dict__.get("YAML_SECTION")
        if section is not None:
            for other in Registry._families:
                if other.YAML_SECTION == section and other.__qualname__ != cls.__qualname__:
                    raise ValueError(
                        f"Sección YAML '{section}' ya declarada por "
                        f"{other.__module__}.{other.__qualname__}."
                    )
            # Recargar el módulo que define la familia la sustituye.
            Registry._families[:] = [f for f in Registry._families
                                     if f.__qualname__ != cls.__qualname__]
            Registry._families.append(cls)

    @staticmethod
    def families() -> list:
        """Familias (registros con ``YAML_SECTION``), en orden de definición:
        el orden en que el lector YAML las construye. Dentro de
        :meth:`user_module_scope`, sin las de los módulos no visibles."""
        return [f for f in Registry._families if _is_visible(f)]

    @staticmethod
    @contextmanager
    def user_module_scope(names: Iterable[str]) -> Iterator[None]:
        """Durante el bloque, los registros (``get``, ``create``, ``names``,
        ``families``) sólo ven el programa principal y los módulos de usuario
        ``names``; lo de otro módulo cargado en la sesión se trata como no
        registrado. Lo abre el lector del YAML con los ``user_modules`` del
        archivo: un tipo de un módulo que el archivo no declara da el mismo
        error en un proceso nuevo que en una sesión que ya lo cargó (ADR 0020,
        P4). No carga ni descarga nada; registrar dentro del bloque sí
        inscribe (la carga de los módulos declarados ocurre dentro).
        ``names`` es una colección de nombres, nunca un nombre suelto."""
        if isinstance(names, str):
            raise TypeError(  # clase C: precondición de la API (el lector normaliza user_modules antes)
                f"user_module_scope recibe una colección de nombres de módulos, no el "
                f"texto {names!r}: escriba [{names!r}].")
        token = _VISIBLE_USER_MODULES.set(frozenset(names))
        try:
            yield
        finally:
            _VISIBLE_USER_MODULES.reset(token)

    @staticmethod
    def for_spec_kind(kind: str):
        """Registro cuyo ``SPEC_KIND`` es ``kind``, o ``None``."""
        return Registry._spec_kinds.get(kind)

    @staticmethod
    def spec_kinds() -> list:
        """Todos los ``kind`` de spec declarados por algún registro."""
        return sorted(Registry._spec_kinds)

    @classmethod
    def _label(cls) -> str:
        """``YAML_LABEL`` con mayúscula inicial, para abrir un mensaje."""
        return cls.YAML_LABEL[:1].upper() + cls.YAML_LABEL[1:]

    @classmethod
    def register(cls, name_or_class: str | Type | None = None,
                 klass: Type | None = None) -> Type | Callable[[Type], Type]:
        # Forma legacy: register("Foo", FooClass)
        if klass is not None:
            _check_base(cls, klass)
            _store(cls._items, name_or_class, klass, cls._label())
            return klass

        # Forma decorador-sin-paréntesis: @register
        if isinstance(name_or_class, type):
            _check_base(cls, name_or_class)
            _store(cls._items, name_or_class.__name__, name_or_class, cls._label())
            return name_or_class

        # Forma decorador-con-paréntesis: @register("Alias") o @register()
        def decorator(target: Type) -> Type:
            registered_name = name_or_class if isinstance(name_or_class, str) else target.__name__
            _check_base(cls, target)
            _store(cls._items, registered_name, target, cls._label())
            return target
        return decorator

    @classmethod
    def create(cls, name: str, **kwargs) -> Any:
        return cls.get(name)(**kwargs)

    @classmethod
    def names(cls) -> list:
        """Nombres registrados y visibles en el alcance actual
        (:meth:`user_module_scope`), ordenados."""
        return sorted(n for n, klass in cls._items.items() if _is_visible(klass))

    @classmethod
    def has(cls, name) -> bool:
        """``name`` está registrado y es visible en el alcance actual: lo
        mismo que ``name in cls.names()``, sin recorrer el registro (se llama
        por cada celda al leer una malla). Un nombre que no es un texto (un
        dato del YAML mal escrito) no está registrado."""
        klass = cls._items.get(name) if isinstance(name, str) else None
        return klass is not None and _is_visible(klass)

    @classmethod
    def get(cls, name: str) -> Type:
        """Devuelve la clase registrada bajo ``name`` sin instanciarla.

        Útil para introspección (firmas de constructor, atributos de clase
        declarativos como ``PIPELINE_KIND``) cuando ``create(name, **kwargs)``
        no aplica porque se quiere consultar la clase sin construirla.

        Raises
        ------
        UnknownComponentError
            Si ``name`` no está registrado o es de un módulo de usuario no
            visible en el alcance actual (es ``KeyError`` y lleva la marca de
            entrada: un nombre desconocido es un dato inválido, ADR 0049).
        """
        klass = cls._items.get(name)
        if klass is None or not _is_visible(klass):
            raise UnknownComponentError(
                f"{cls._label()} '{name}' no registrado. "
                f"Disponibles: {cls.names()}"
            )
        return klass


class MaterialRegistry(Registry):
    SPEC_KIND = "material"
    YAML_SECTION = "materials"
    YAML_LABEL = "material"


class ThermalMaterialRegistry(Registry):
    """Registry paralelo a ``MaterialRegistry`` para materiales térmicos
    (Etapa 8). Separado intencionalmente: un material térmico relaciona el flujo de calor ``q`` con el gradiente
    ``∇T`` —dos vectores del espacio físico, sin notación Voigt ni tensor
    simétrico de por medio— en vez de ``σ`` con ``ε``. Compartir registro
    obligaría al parser YAML y a los elementos a discriminar por tipo en
    cada uso."""
    SPEC_KIND = "thermal_material"
    YAML_SECTION = "thermal_materials"
    YAML_LABEL = "material térmico"


class InterfaceMaterialRegistry(Registry):
    """Familia de materiales de interfaz (ADR 0033): leyes tracción–
    desplazamiento relativo sobre una superficie de discontinuidad o sobre la
    línea de una barra embebida (``solidum.core.interface_material``).
    Separada de ``MaterialRegistry`` por la misma razón que la térmica: no
    relacionan σ con ε en Voigt."""
    SPEC_KIND = "interface_material"
    YAML_SECTION = "interface_materials"
    YAML_LABEL = "material de interfaz"


class SectionRegistry(Registry):
    """Familia de secciones de marco (ADR 0021).

    Una sección se declara una vez en la sección YAML ``sections`` y la
    comparten muchos marcos, como un material. Sus objetos referencian
    materiales dentro de sus parches: por eso se define **después** de
    ``MaterialRegistry`` (las familias se construyen en orden de definición)
    y su clase construye el objeto con el gancho genérico
    ``from_yaml(data, resolve)`` del lector YAML."""
    SPEC_KIND = "section"
    YAML_SECTION = "sections"
    YAML_LABEL = "sección"


class ElementRegistry(Registry):
    SPEC_KIND = "element"
    YAML_LABEL = "elemento"

    @classmethod
    def _contract_problem(cls, klass) -> str | None:
        """Un elemento declara su dimensión espacial (``SPATIAL_DIM``, 2 ó 3;
        ADR 0049, D11): sin ella, fallaría con una traza al construirlo
        (revisión del diff del paso 6b-iii-b, AD11)."""
        if getattr(klass, "SPATIAL_DIM", None) not in (2, 3):
            return ("no declara SPATIAL_DIM (2 ó 3), la dimensión del espacio en que vive: "
                    "declárela junto a DOF_NAMES.")
        return None


class SolverRegistry(Registry):
    """Solvers (métodos de solución).

    **Contrato de construcción** (ADR 0049, punto 6; para todo solver, también
    los de los módulos de usuario): construir un solver no cambia el
    ensamblador ni el dominio, y su constructor no lee los apoyos ni los
    grados de libertad libres (cambian entre etapas y con el contacto). El
    constructor convierte y comprueba sus datos (tipos, dominios, rangos, los
    bloques como ``rayleigh``) y lanza ``InvalidParameterError``; lo que
    depende del modelo (el tamaño de un vector frente a los grados de
    libertad, un nodo que existe) se comprueba al resolver. El lector del YAML
    construye cada solver sólo para validarlo y lo descarta; las cargas que el
    archivo le da (``F_func``, ``F_amplitude``) las deriva aparte, al calcular.
    Lo vigila ``tests/test_solver_construction_contract.py``.

    Todo solver registrado deriva de ``solidum.core.solver.Solver`` (ADR 0049,
    paso 5b; ``REQUIRED_BASE``: el registro rechaza otra clase): declara con
    ``model_problems`` lo que comprueba de sus datos con el modelo, y lo
    llaman la lectura del YAML y ``solidum.run*``."""
    SPEC_KIND = "solver"
    YAML_LABEL = "solver"
    REQUIRED_BASE = Solver


class ConstraintRegistry(Registry):
    """Generadores de restricciones (ADR 0032).

    Un generador, aplicado a un dominio ya mallado con ``apply(domain)``,
    crea a partir de su geometría los nodos, los elementos y las
    restricciones afines (ADR 0004) que necesita: el refuerzo embebido, y
    más adelante los acoplamientos de dimensión mixta. En el YAML se
    declaran en el bloque ``constraints`` (lista de ``{type, …}``), que el
    lector aplica después de crear los elementos. Si la clase referencia
    objetos de las familias (un material), declara
    ``from_yaml(data, resolve)`` como las secciones (ADR 0021 §2)."""
    SPEC_KIND = "constraint"
    YAML_LABEL = "restricción"


class QuadratureRegistry:
    """Registry para reglas de integración (puntos, pesos)."""
    _rules: Dict[str, tuple] = {}

    @classmethod
    def register(cls, name: str, points: list, weights: list) -> None:
        cls._rules[name] = (points, weights)

    @classmethod
    def names(cls) -> list:
        """Nombres de las reglas registradas."""
        return sorted(cls._rules)

    @classmethod
    def get(cls, name: str) -> tuple:
        if name not in cls._rules:
            raise UnknownComponentError(
                f"Cuadratura '{name}' no registrada. "
                f"Disponibles: {sorted(cls._rules.keys())}"
            )
        return cls._rules[name]
