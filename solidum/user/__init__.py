"""Módulos de usuario (ADR 0020).

Formulaciones no estándar que viven fuera del programa principal, como los
elementos, materiales y macros de usuario de FEAP (``elmtNN``, ``umati``,
``umacr``). Cada módulo es un subpaquete ``solidum/user/<nombre>/`` que se
conecta a las piezas genéricas del programa principal —registros, familias de
material con su sección YAML, referencias declaradas por el elemento, gancho
de inicio de paso— y que el programa principal no importa nunca. Lo carga el
modelo que lo pide:

- en YAML, ``user_modules: [<nombre>]``;
- en Python, ``solidum.load_user_module("<nombre>")``.

La carga es explícita a propósito: el YAML dice qué formulación necesita, y un
modelo no funciona en una sesión y falla en otra según lo que se haya
importado antes. Por la misma razón, el lector del YAML sólo ve los módulos
que declara el archivo (``Registry.user_module_scope``), aunque otros estén
cargados en la sesión.

Un módulo de usuario sólo **añade** entradas a los registros; nunca sustituye
una existente. Si lo intenta (p. ej. registra otra clase como ``Elastic2D``),
la carga falla y se deshace: cambiaría en silencio el comportamiento del
programa principal para todos los modelos posteriores de la sesión. Y sólo
registra clases definidas en él o en los módulos de usuario que importa (un
módulo puede reutilizar otro): el lector atribuye cada entrada a su módulo
por el módulo de su clase (``user_module_of``), así que un alias de una clase
del programa principal o de un módulo cargado antes, o una regla de
cuadratura (sin módulo), también hacen fallar la carga. Estas reglas valen
por el cargador; importar un módulo directamente las salta (límite conocido,
ADR 0020).
"""
import importlib
import pkgutil
import sys

from solidum.core.errors import InvalidParameterError


def available_user_modules() -> list:
    """Nombres de los módulos de usuario instalados (subpaquetes públicos)."""
    return sorted(name for _, name, ispkg in pkgutil.iter_modules(__path__)
                  if ispkg and not name.startswith("_"))


def user_module_of(obj) -> str | None:
    """Nombre del módulo de usuario al que pertenece ``obj`` (una clase o una
    función, por su ``__module__``), o ``None`` si es del programa principal.
    Parte del cargador genérico: con ella el programa principal distingue lo
    suyo de lo que aportó un módulo (p. ej. para elegir por omisión un
    elemento del programa principal) sin nombrar ningún módulo."""
    module = getattr(obj, "__module__", None) or ""
    prefix = __name__ + "."
    return module[len(prefix):].split(".")[0] if module.startswith(prefix) else None


def load_user_module(name: str):
    """Carga el módulo de usuario ``name`` y lo devuelve.

    Importa recursivamente sus submódulos, como hace el programa principal
    con los suyos, para que sus decoradores registren elementos, materiales y
    familias. Cargarlo dos veces no hace nada.

    La carga es atómica: si falla —por un error del propio módulo, porque
    reasigna una entrada ya registrada o porque registra lo que no define
    (``ValueError``)— los registros y ``sys.modules`` vuelven a como estaban,
    y un segundo intento vuelve a fallar en vez de devolver un módulo a medio
    registrar."""
    disponibles = available_user_modules()
    if name not in disponibles:
        raise InvalidParameterError(
            f"Módulo de usuario '{name}' desconocido. Disponibles: {disponibles}."
        )
    from solidum.autodiscover import _discover_package
    package = f"{__name__}.{name}"
    snapshot = _snapshot()
    try:
        _discover_package(package)
        module = importlib.import_module(package)
        reassigned = _reassigned(snapshot)
        if reassigned:
            raise InvalidParameterError(
                f"Módulo de usuario '{name}': reasigna entradas ya registradas "
                f"({'; '.join(reassigned)}). Un módulo de usuario sólo puede "
                f"añadir entradas a los registros, nunca sustituirlas: da a sus "
                f"clases nombres propios. La carga se ha deshecho."
            )
        foreign = _foreign(snapshot, name)
        if foreign:
            raise InvalidParameterError(
                f"Módulo de usuario '{name}': registra lo que no es suyo "
                f"({'; '.join(foreign)}). Un módulo de usuario sólo registra "
                f"clases definidas en él o en los módulos de usuario que importa: "
                f"no un alias de una clase del programa principal o de un módulo "
                f"cargado antes (define una subclase en el módulo) ni una regla "
                f"de cuadratura. El lector del YAML atribuye cada entrada a su "
                f"módulo por su clase, para admitir sólo las de los módulos que "
                f"declara el archivo. La carga se ha deshecho."
            )
    except BaseException:
        _restore(snapshot)
        raise
    return module


# ---------------------------------------------------------------------------
# Instantánea de los registros para la carga atómica
# ---------------------------------------------------------------------------

def _registries() -> list:
    """Todos los registros vivos: subclases de ``Registry`` a cualquier
    profundidad, incluidas las familias que declaran los módulos de usuario."""
    from solidum.registry import Registry
    found, pending = [], list(Registry.__subclasses__())
    while pending:
        reg = pending.pop()
        if reg not in found:
            found.append(reg)
            pending.extend(reg.__subclasses__())
    return found


def _snapshot() -> dict:
    """Entradas de cada registro, familias, tipos de spec y módulos de
    usuario importados, para detectar reasignaciones y deshacer la carga."""
    from solidum.registry import QuadratureRegistry, Registry
    return {
        "items": {reg: dict(reg._items) for reg in _registries()},
        "quadratures": dict(QuadratureRegistry._rules),
        "families": list(Registry._families),
        "spec_kinds": dict(Registry._spec_kinds),
        "modules": {m for m in sys.modules if m.startswith(f"{__name__}.")},
    }


def _qualified(obj) -> str:
    return (f"{getattr(obj, '__module__', '?')}."
            f"{getattr(obj, '__qualname__', type(obj).__name__)}")


def _reassigned(snapshot: dict) -> list:
    """Entradas de la instantánea que ahora apuntan a otro objeto."""
    from solidum.registry import QuadratureRegistry
    found = []
    for reg, items in snapshot["items"].items():
        for key, old in items.items():
            new = reg._items.get(key, old)
            if new is not old:
                found.append(f"{reg.__name__} '{key}': {_qualified(old)} → {_qualified(new)}")
    for key, old in snapshot["quadratures"].items():
        if QuadratureRegistry._rules.get(key, old) is not old:
            found.append(f"QuadratureRegistry '{key}'")
    return found


def _foreign(snapshot: dict, name: str) -> list:
    """Lo que la carga del módulo ``name`` añadió sin que sea de un módulo de
    usuario importado por esa carga: entradas cuya clase se define en el
    programa principal o en un módulo cargado antes (un alias de una clase
    ajena), familias definidas fuera de esos módulos y reglas de cuadratura
    (no llevan módulo: no se pueden atribuir). Lo que registra otro módulo
    que ``name`` importa (un módulo que reutiliza otro) es de ese módulo, y
    la carga lo admite en cualquier orden. Sin esta regla, el alcance de los
    módulos declarados (``Registry.user_module_scope``) vería esas entradas
    aunque el YAML no declare el módulo."""
    from solidum.registry import QuadratureRegistry, Registry
    prefix = f"{__name__}."
    imported = {name} | {m[len(prefix):].split(".")[0] for m in sys.modules
                         if m.startswith(prefix) and m not in snapshot["modules"]}
    found = []
    for reg in _registries():
        old = snapshot["items"].get(reg, {})
        for key, obj in reg._items.items():
            if key not in old and user_module_of(obj) not in imported:
                found.append(f"{reg.__name__} '{key}': {_qualified(obj)}")
    for fam in Registry._families:
        if fam not in snapshot["families"] and user_module_of(fam) not in imported:
            found.append(f"familia {_qualified(fam)}")
    for key in QuadratureRegistry._rules.keys() - snapshot["quadratures"].keys():
        found.append(f"QuadratureRegistry '{key}'")
    return found


def _restore(snapshot: dict) -> None:
    """Devuelve los registros y ``sys.modules`` al estado de la instantánea."""
    from solidum.registry import QuadratureRegistry, Registry
    for reg in _registries():
        reg._items.clear()
        reg._items.update(snapshot["items"].get(reg, {}))
    QuadratureRegistry._rules.clear()
    QuadratureRegistry._rules.update(snapshot["quadratures"])
    Registry._families[:] = snapshot["families"]
    Registry._spec_kinds.clear()
    Registry._spec_kinds.update(snapshot["spec_kinds"])
    parent = sys.modules[__name__]
    for m in [m for m in sys.modules
              if m.startswith(f"{__name__}.") and m not in snapshot["modules"]]:
        del sys.modules[m]
        if m.count(".") == __name__.count(".") + 1:
            parent.__dict__.pop(m.rsplit(".", 1)[1], None)
