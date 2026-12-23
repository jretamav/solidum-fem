"""Todo error de los solvers, del álgebra lineal y del cálculo que dirige el
análisis lleva una marca o la etiqueta de error de programación (ADR 0049,
«Guardas sintácticas» y paso 4).

Al calcular, un error tiene tres salidas por ``python -m solidum`` (ADR 0049,
punto 1): código 2 si es un dato inválido (``ModelInputError``), código 3 si
el análisis se detuvo con una explicación (``AnalysisStoppedError``) y la
traza de Python si es un fallo de Solidum. Esta guarda recorre **todo**
``raise`` de los módulos de ``ALCANCE`` (no sólo lo que alcanza un
constructor: aquí sí se calcula) y exige que

- lance una clase con una de las dos marcas;
- llame a una función cuyo tipo de retorno anotado lleva una marca; o, si la
  función devuelve su argumento (``raise self._fail(Error(...))``), que ese
  argumento la lleve, resuelto en cada llamada; o
- tenga en su línea la etiqueta ``# clase C: <razón>``: error de
  programación o mal uso del API (un objeto del tipo equivocado, una llamada
  fuera de orden, un invariante interno).

El ``raise`` desnudo (relanzar) está exento. Resolución de nombres: la de la
guarda de los constructores (globales del módulo, ``import`` locales,
cierres, builtins, métodos de la propia clase por el MRO).
"""
from __future__ import annotations

import ast
import builtins
import functools
import importlib
import importlib.util
import inspect
import pkgutil
import sys
import types
from pathlib import Path

import pytest

import solidum  # noqa: F401
from solidum.core.errors import AnalysisStoppedError, ModelInputError

import test_constructor_errors_are_marked as guarda

#: Módulos cuyo ``raise`` se recorre entero: los paquetes de los solvers y del
#: álgebra lineal, y los módulos que el cálculo usa al dirigir el análisis
#: (revisión del plan del paso 4, K8: el amortiguamiento, origen de 127 de
#: las 530 trazas del barrido, la convergencia, la presión seguidora y la
#: entrada que corre las etapas).
PAQUETES = ("solidum.math.solvers", "solidum.math.linalg")
MODULOS = ("solidum.math.damping", "solidum.math.convergence", "solidum.entry",
           "solidum.math.follower_pressure", "solidum.core.follower_load")
#: Funciones sueltas de módulos que no se recorren enteros: la comprobación
#: de la masa y de la densidad del ensamblador (K8).
FUNCIONES = ("solidum.math.assembly.Assembler.assemble_mass_matrix",
             "solidum.math.assembly.Assembler.assemble_self_weight",
             "solidum.math.assembly.Assembler.mass_problem",
             "solidum.math.assembly.Assembler.self_weight_problem",
             "solidum.math.assembly.check_kinematic_compatibility")

MARCAS = (ModelInputError, AnalysisStoppedError)


def _senales() -> tuple:
    """Señales del protocolo entre el paso y el corrector, no errores: el
    corrector las captura y abandona el paso o lo repite más corto
    (``CorrectionAborted``; ``InadmissibleIterateError``, ADR 0049, punto 11).
    Se admiten en todo el alcance, también en los solvers de los módulos de
    usuario (revisión del diff del paso 4a, L7)."""
    from solidum.core.errors import InadmissibleIterateError
    from solidum.math.solvers.corrector import CorrectionAborted
    return (CorrectionAborted, InadmissibleIterateError)


class _Ausente(types.ModuleType):
    """Una dependencia opcional que no está instalada (CHOLMOD en Windows,
    PARDISO en el trabajo del CI sin extras): todo atributo es una clase
    vacía, para que el módulo de Solidum que la importa se pueda cargar y
    recorrer igual. Lo que se recorre es el código de Solidum, no el ajeno."""

    def __getattr__(self, nombre):
        if nombre.startswith("__"):
            raise AttributeError(nombre)
        return type(nombre, (Exception,), {"__module__": self.__name__})


def _importar(nombre: str):
    """El módulo ``nombre``; si falta una dependencia opcional declarada en
    ``pyproject.toml``, una copia aislada (fuera de ``sys.modules``) cargada
    con esa dependencia sustituida por :class:`_Ausente`."""
    try:
        return importlib.import_module(nombre)
    except ImportError as e:
        if not guarda._ausente_tolerado(0, e.name):
            raise
    origen = importlib.util.find_spec(nombre).origin
    mod = types.ModuleType(nombre)
    mod.__file__ = origen
    mod.__package__ = nombre.rpartition(".")[0]
    importar = builtins.__import__

    def con_ausentes(n, globales=None, locales=None, lista=(), nivel=0):
        try:
            return importar(n, globales, locales, lista, nivel)
        except ImportError:
            if nivel == 0 and guarda._ausente_tolerado(0, n):
                return _Ausente(n)
            raise

    mod.__dict__["__builtins__"] = {**vars(builtins), "__import__": con_ausentes}
    previo = sys.modules.get(nombre)
    sys.modules[nombre] = mod          # las dataclasses buscan su módulo al crearse
    try:
        exec(compile(Path(origen).read_text(encoding="utf-8"), origen, "exec"), mod.__dict__)
    finally:
        if previo is None:
            sys.modules.pop(nombre, None)
        else:
            sys.modules[nombre] = previo
    return mod


def _modulos() -> list:
    nombres = set(MODULOS)
    for p in PAQUETES:
        paquete = importlib.import_module(p)
        nombres.add(p)
        for info in pkgutil.walk_packages(paquete.__path__, prefix=f"{p}."):
            nombres.add(info.name)
    # Los módulos de los solvers registrados, con los módulos de usuario
    # cargados (revisión del diff del paso 4a, L7): un solver N+1 de un
    # módulo de usuario queda bajo la guarda sin darlo de alta aquí.
    from solidum.registry import SolverRegistry
    from solidum.user import available_user_modules, load_user_module
    for nombre in available_user_modules():
        load_user_module(nombre)
    for n in SolverRegistry.names():
        nombres.add(SolverRegistry.get(n).__module__)
    return [_importar(n) for n in sorted(nombres)]


def _funciones_del_modulo(mod) -> list:
    """``(clase o None, función)`` definidas en ``mod``: las del nivel del
    módulo y los métodos, propiedades y métodos de clase o estáticos de sus
    clases (también las anidadas). Las funciones anidadas dentro de otras
    quedan dentro del árbol de la que las contiene."""
    out, vistas = [], set()

    def anotar(cls, obj):
        if callable(obj) and hasattr(obj, "__wrapped__"):
            obj = inspect.unwrap(obj)        # @lru_cache y demás envoltorios
        f = guarda._funcion(obj)
        if f is None or f.__module__ != mod.__name__ or f in vistas:
            return
        if f.__code__.co_filename.startswith("<") or f.__name__ == "__annotate__":
            return      # generada (el __init__ de una dataclass, las anotaciones de 3.14)
        vistas.add(f)
        out.append((cls, f))

    def clase(k):
        for v in vars(k).values():
            if isinstance(v, property):
                for g in (v.fget, v.fset, v.fdel):
                    if g is not None:
                        anotar(k, g)
            elif isinstance(v, type) and v.__module__ == mod.__name__ and v.__qualname__.startswith(k.__qualname__):
                clase(v)
            else:
                anotar(k, v)

    for v in vars(mod).values():
        if isinstance(v, type) and v.__module__ == mod.__name__:
            clase(v)
        else:
            anotar(None, v)
    return out


def _funcion_por_nombre(ruta: str):
    modulo, _, resto = ruta.partition(".math.assembly.")
    mod = importlib.import_module(f"{modulo}.math.assembly")
    obj = mod
    for parte in resto.split("."):
        obj = getattr(obj, parte)
    clase = getattr(mod, resto.split(".")[0])
    return clase, guarda._funcion(obj)


def _marcada(clase) -> bool:
    """Una clase con una de las dos marcas; en una unión (``X | None``, el
    tipo de retorno de una fábrica que puede no tener error), todas las
    clases que no son ``None``."""
    argumentos = getattr(clase, "__args__", None)
    if argumentos is not None and not isinstance(clase, type):
        clases = [a for a in argumentos if a is not type(None)]
        return bool(clases) and all(_marcada(a) for a in clases)
    return isinstance(clase, type) and issubclass(clase, (*MARCAS, *_senales()))


def _variable_marcada(cls, func, nombre: str) -> bool:
    """``raise nombre`` con ``nombre`` asignado en ``func`` (``error =
    massless_error(...)``): todas sus asignaciones dan una clase marcada."""
    valores = []
    for n in ast.walk(guarda._arbol(func)[0]):
        if isinstance(n, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == nombre for t in n.targets):
            valores.append(n.value)
        elif (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
              and n.target.id == nombre and n.value is not None):
            valores.append(n.value)
    return bool(valores) and all(isinstance(v, ast.Call) and _bien_marcado(cls, func, v)
                                 for v in valores)


def _retorno_marcado(func) -> bool:
    guardada = guarda._marcada
    try:
        guarda._marcada = _marcada
        return guarda._retorno_marcado(func)
    finally:
        guarda._marcada = guardada


def _devuelve_su_argumento(func) -> str | None:
    """Nombre del parámetro que ``func`` devuelve tal cual (``return exc``),
    si todos sus ``return`` lo devuelven; o ``None``."""
    datos = guarda._arbol(func)
    if datos is None:
        return None
    arbol = datos[0]
    definicion = arbol.body[0]
    if not isinstance(definicion, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    parametros = [a.arg for a in definicion.args.posonlyargs + definicion.args.args]
    retornos = [n for n in ast.walk(definicion) if isinstance(n, ast.Return)]
    if not retornos:
        return None
    nombres = {r.value.id for r in retornos if isinstance(r.value, ast.Name)}
    if len(nombres) != 1 or any(not isinstance(r.value, ast.Name) for r in retornos):
        return None
    nombre = nombres.pop()
    return nombre if nombre in parametros else None


def _clase_lanzada(cls, func, exc):
    """Objeto llamado o lanzado por ``raise exc``, resuelto."""
    llamado = exc.func if isinstance(exc, ast.Call) else exc
    if (isinstance(llamado, ast.Attribute) and isinstance(llamado.value, ast.Name)
            and llamado.value.id in ("self", "cls") and isinstance(cls, type)):
        obj = guarda._por_mro(cls, llamado.attr)
        return llamado, (guarda._DINAMICO if obj is None else obj)
    if isinstance(llamado, (ast.Name, ast.Attribute)):
        return llamado, guarda._resolver(func, llamado)
    return llamado, guarda._DINAMICO


def _anotacion_marcada(func, anotacion) -> bool:
    """¿La anotación (texto o nodo) nombra una clase marcada, evaluada en el
    espacio de ``func`` (globales e ``import`` locales)?"""
    if isinstance(anotacion, ast.AST):
        anotacion = ast.unparse(anotacion)
    espacio = dict(func.__globals__)
    espacio.update(guarda._ligados(func)[1])
    for _ in range(2):
        if not isinstance(anotacion, str):
            break
        try:
            anotacion = eval(anotacion, espacio)  # noqa: S307 — anotación del propio código
        except Exception:  # noqa: BLE001
            return False
    return _marcada(anotacion)


def _fabrica_local(func, nombre: str) -> bool:
    """``raise nombre(...)`` con ``nombre`` ligado dentro de ``func``: una
    función anidada con el tipo de retorno marcado
    (``def fail(cause) -> MasslessDofsError``), o un parámetro anotado como
    ``Callable[..., ClaseMarcada]``."""
    arbol = guarda._arbol(func)[0]
    anidadas = [n for n in ast.walk(arbol)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == nombre]
    if anidadas:
        return all(n.returns is not None and _anotacion_marcada(func, n.returns)
                   for n in anidadas)
    clases = guarda._clases_anotadas(func, nombre)
    return bool(clases) and all(_marcada(c) for c in clases)


def _por_su_nombre(cls, func, exc, llamado) -> bool:
    """``raise objeto.metodo(...)`` con un receptor sin tipo estático
    (``res.divergence_error(...)``, ``trace.fail(error, t)``): el método, por
    su nombre, en todas las clases de Solidum que lo definen; todas deben
    devolver una clase marcada o su argumento marcado."""
    capturadas = guarda._clases_capturadas(func, llamado.value)
    if capturadas:
        # ``except Clase as exc: raise exc.locate(...)``: el tipo del receptor
        # es la clase capturada.
        return all(getattr(k, llamado.attr, None) is not None
                   and _retorno_marcado(getattr(k, llamado.attr)) for k in capturadas)
    metodos = guarda._indices()[0].get(llamado.attr, ())
    if not metodos:
        return False
    return all(_retorno_marcado(f) or _argumento_marcado(cls, func, exc, f, llamado)
               for _k, f in metodos)


def _bien_marcado(cls, func, exc) -> bool:
    llamado, obj = _clase_lanzada(cls, func, exc)
    if isinstance(obj, type):
        return _marcada(obj)
    if isinstance(exc, ast.Name) and obj is guarda._DINAMICO:
        return _variable_marcada(cls, func, exc.id)
    if not isinstance(exc, ast.Call) or obj in (guarda._NO_RESUELTO, guarda._AUSENTE):
        return False
    if obj is guarda._DINAMICO:
        if (isinstance(llamado, ast.Attribute) and isinstance(llamado.value, ast.Call)
                and isinstance(llamado.value.func, (ast.Name, ast.Attribute))):
            # raise Clase(...).metodo(...): el tipo de retorno del método
            # (``InvalidParameterError(...).locate(...)``).
            clase = guarda._resolver(func, llamado.value.func)
            metodo = getattr(clase, llamado.attr, None) if isinstance(clase, type) else None
            return metodo is not None and _retorno_marcado(metodo)
        if isinstance(llamado, ast.Name):
            return _fabrica_local(func, llamado.id)
        if isinstance(llamado, ast.Attribute):
            return _por_su_nombre(cls, func, exc, llamado)
        return False
    if _retorno_marcado(obj):
        return True
    f = guarda._funcion(obj)
    if f is None:
        return False
    return _argumento_marcado(cls, func, exc, f, llamado)


def _argumento_marcado(cls, func, exc, f, llamado) -> bool:
    """La fábrica ``f`` devuelve su argumento (``return error``): lo lanzado
    es ese argumento, resuelto en esta llamada (revisión del plan del paso 4,
    K8)."""
    parametro = _devuelve_su_argumento(f)
    if parametro is None:
        return False
    firma = inspect.signature(f)
    posicionales = [p for p in firma.parameters
                    if firma.parameters[p].kind in (inspect.Parameter.POSITIONAL_ONLY,
                                                    inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    if posicionales and posicionales[0] in ("self", "cls") and isinstance(llamado, ast.Attribute):
        posicionales = posicionales[1:]
    argumento = None
    for k in exc.keywords:
        if k.arg == parametro:
            argumento = k.value
    if argumento is None and parametro in posicionales:
        i = posicionales.index(parametro)
        if i < len(exc.args):
            argumento = exc.args[i]
    if argumento is None:
        return False
    return _bien_marcado(cls, func, argumento)


def _raises(cls, func):
    """``(línea absoluta, texto, ¿bien?)`` de cada ``raise`` de ``func``."""
    datos = guarda._arbol(func)
    assert datos is not None, f"{func.__module__}.{func.__qualname__}: sin código fuente"
    arbol, lineas = datos
    out = []
    for n in ast.walk(arbol):
        if not isinstance(n, ast.Raise) or n.exc is None:
            continue
        linea = func.__code__.co_firstlineno + n.lineno - 1
        bien = bool(guarda._ETIQUETA.search(lineas[n.lineno - 1])) or _bien_marcado(cls, func, n.exc)
        llamado = n.exc.func if isinstance(n.exc, ast.Call) else n.exc
        out.append((linea, ast.unparse(llamado)[:60], bien))
    return out


@functools.lru_cache(maxsize=None)
def _recorrido():
    """``({(archivo, línea): descripción}`` de los ``raise`` sin marca, conjunto
    de ``(archivo, línea)`` vistos)``."""
    sitios, vistos = {}, set()
    pares = [(mod, par) for mod in _modulos() for par in _funciones_del_modulo(mod)]
    pares += [(None, _funcion_por_nombre(r)) for r in FUNCIONES]
    for _mod, (cls, func) in pares:
        archivo = func.__code__.co_filename
        nombre = f"{func.__module__}.{func.__qualname__}"
        for linea, texto, bien in _raises(cls, func):
            vistos.add((archivo, linea))
            if not bien:
                sitios[(archivo, linea)] = (f"{Path(archivo).relative_to(RAIZ)}:{linea} "
                                            f"raise {texto} en {nombre}")
    return sitios, vistos


RAIZ = Path(solidum.__file__).resolve().parent.parent


def test_todo_raise_de_los_solvers_y_del_calculo_lleva_una_marca_o_la_etiqueta():
    sitios, _ = _recorrido()
    problemas = sorted(sitios.values())
    assert not problemas, (
        f"{len(problemas)} raise sin marca en los solvers y el cálculo (ADR 0049, paso 4): "
        "cada raise lanza una clase con la marca de entrada (InvalidParameterError…) o "
        "del análisis detenido (AnalysisStoppedError…), una función que la declara como "
        "tipo de retorno (o que devuelve su argumento marcado), o lleva "
        "'# clase C: <razón>' en su línea.\n  " + "\n  ".join(problemas))


def test_la_guarda_ve_todo_raise_de_los_modulos_del_alcance():
    """Ningún ``raise`` de un módulo del alcance queda fuera del recorrido
    (en el nivel del módulo, en una clase que no se ve por ``vars``…)."""
    _, vistos = _recorrido()
    faltan = []
    for mod in _modulos():
        archivo = inspect.getsourcefile(mod)
        arbol = ast.parse(Path(archivo).read_text(encoding="utf-8"))
        for n in ast.walk(arbol):
            if isinstance(n, ast.Raise) and n.exc is not None and (archivo, n.lineno) not in vistos:
                faltan.append(f"{Path(archivo).relative_to(RAIZ)}:{n.lineno}")
    assert not faltan, "raise fuera del recorrido de la guarda:\n  " + "\n  ".join(faltan)
