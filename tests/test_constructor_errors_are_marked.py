"""Todo error que puede lanzar la construcción de un componente lleva la
marca de entrada (ADR 0049, punto 4 y «Guardas sintácticas»; paso 2b).

Un dato inválido se rechaza al construir el componente, llegue por el YAML
(cualquiera de los caminos que construyen elementos) o por un guion; un
error sin la marca ``ModelInputError`` sale por ``python -m solidum`` con la
traza de Python, como un fallo de Solidum. La guarda lo impide sin listas:
para cada clase registrada (también las de los módulos de usuario) y cada
primitivo validado, recorre el grafo de llamadas desde su ``__init__``
original (sin el envoltorio del gancho) y su ``from_yaml``, resuelto en
ejecución, y exige que todo ``raise`` alcanzado

- lance una clase con la marca de entrada (subclase de ``ModelInputError``);
- llame a una función cuyo tipo de retorno anotado la lleva; o
- tenga en su línea la etiqueta ``# clase C: <razón>``: error de
  programación o mal uso del API que el YAML no puede producir (la razón
  dice por qué; si es un objeto del tipo equivocado, qué invariante del
  lector lo hace inalcanzable).

El ``raise`` desnudo (relanzar) está exento. Sin excepciones: la presión
seguidora no admitida que detecta un constructor (el armónico) lleva la
marca de entrada desde el paso 4 del ADR (R3).

Resolución del grafo:

- ``self.m()`` y ``cls.m()`` por el MRO de la clase; ``super().m()`` a partir
  de la clase dueña de la función; ``self.x`` que es una propiedad, su
  ``fget`` (y por nombre, la de cualquier clase, en otro objeto);
- nombres por los ``import`` del cuerpo de la función, los globales del
  módulo, las variables de cierre y los builtins;
- una clase de Solidum llamada: su ``__init__`` (sin el envoltorio) o, en
  una dataclass, su ``__post_init__``; y su ``__new__`` si es de Solidum;
- un método de un objeto que no se resuelve estáticamente
  (``self.material.initial_point_state(h)``): por su nombre, en todas las
  clases de Solidum (con el paquete entero importado, para que el resultado
  no dependa de qué importaron antes otras pruebas), cada una con su propio
  MRO; y en las clases que el receptor puede ser (un parámetro anotado, o
  lo que se le asigna: ``t = Clase(...)``, ``self.t = Clase(...)``). Un
  nombre de método o de propiedad de los contenedores de Python o de los
  arreglos de NumPy (``values``, ``get``, ``add``, ``size``…) sólo se sigue
  en las clases del receptor: por su nombre arrastraba 65 ``raise`` de la
  salida y del cálculo que ningún constructor alcanza (*medido*). Hueco
  que queda: un receptor sin tipo deducible (el elemento de una lista)
  con un método de nombre de contenedor.

Son fallos de la guarda una función de Solidum sin código fuente y un nombre
de llamada que no se resuelve (ni importado, ni global, ni de cierre, ni
builtin, ni ligado dentro de la función).
"""
from __future__ import annotations

import ast
import builtins
import dataclasses
import importlib
import inspect
import re
import sys
import textwrap
from collections import defaultdict
from pathlib import Path
from functools import lru_cache

import numpy as np
import pytest

import solidum  # noqa: F401  (carga los registros)
from solidum.core.errors import FailedReference, ModelInputError, try_build
from solidum.core.parameters import validated_classes
from solidum.registry import Registry

from _paquete_completo import importar_todo_solidum

# Antes de tomar las raíces y el índice del despacho: el resultado no debe
# depender de qué importaron antes otras pruebas (revisión del diff, Q6).
importar_todo_solidum()

#: Clases sin la marca de entrada admitidas, con su razón y su caducidad.
#: Vacía desde el paso 4 del ADR 0049 (R3): la presión seguidora no admitida
#: que detecta un constructor lleva la marca de entrada.
EXCEPCIONES = ()

_ETIQUETA = re.compile(r"#\s*clase C:\s*\S")


def _de_solidum(obj) -> bool:
    return (getattr(obj, "__module__", None) or "").startswith("solidum")


def _registros():
    out, pila, vistos = [], list(Registry.__subclasses__()), set()
    while pila:
        r = pila.pop()
        if r in vistos:
            continue
        vistos.add(r)
        out.append(r)
        pila.extend(r.__subclasses__())
    return out


def _raices():
    """Clases registradas de Solidum y primitivos validados."""
    vistas = {}
    for reg in _registros():
        for cls in reg._items.values():
            if isinstance(cls, type) and _de_solidum(cls):
                vistas[cls] = None
    for cls in validated_classes():
        if _de_solidum(cls):
            vistas[cls] = None
    return sorted(vistas, key=lambda c: f"{c.__module__}.{c.__qualname__}")


def _funcion(obj):
    """Función de Python detrás de ``obj`` (sin envoltorios), o ``None``."""
    if isinstance(obj, (staticmethod, classmethod)):
        obj = obj.__func__
    if isinstance(obj, property):
        obj = obj.fget
    if inspect.ismethod(obj):
        obj = obj.__func__
    if not inspect.isfunction(obj):
        return None
    return inspect.unwrap(obj)


def _clases_de_solidum():
    out = {}
    for mod in list(sys.modules.values()):
        if not (getattr(mod, "__name__", "") or "").startswith("solidum"):
            continue
        for obj in list(vars(mod).values()):
            if isinstance(obj, type) and _de_solidum(obj):
                out[obj] = None
    return list(out)


@lru_cache(maxsize=None)
def _arbol(func):
    """``(árbol, líneas)`` del código de ``func``, o ``None`` sin fuente."""
    try:
        fuente = textwrap.dedent(inspect.getsource(func))
    except (OSError, TypeError):
        return None
    return ast.parse(fuente), fuente.splitlines()


@lru_cache(maxsize=None)
def _ligados(func):
    """Nombres que la función liga dentro de su cuerpo (parámetros,
    asignaciones, bucles, ``with``, ``except``, comprensiones, funciones y
    clases anidadas) y los de sus ``import`` locales (nombre → objeto)."""
    arbol, _ = _arbol(func)
    ligados, importados = set(), {}
    for n in ast.walk(arbol):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = n.args
            for arg in a.posonlyargs + a.args + a.kwonlyargs:
                ligados.add(arg.arg)
            if a.vararg:
                ligados.add(a.vararg.arg)
            if a.kwarg:
                ligados.add(a.kwarg.arg)
            if not isinstance(n, ast.Lambda):
                ligados.add(n.name)
        elif isinstance(n, ast.ClassDef):
            ligados.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            ligados.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            ligados.add(n.name)
        elif isinstance(n, ast.ImportFrom):
            # Un import relativo se resuelve con el paquete de la función.
            paquete = getattr(sys.modules.get(func.__module__), "__package__", None)
            nombre = "." * n.level + (n.module or "")
            if n.level and not paquete:
                continue        # relativo fuera de un paquete: queda «no resuelto»
            for a in n.names:
                try:
                    modulo = importlib.import_module(nombre, package=paquete)
                    objeto = getattr(modulo, a.name, None)
                    if objeto is None and n.module is None:      # from . import submódulo
                        objeto = importlib.import_module(f"{nombre}{a.name}", package=paquete)
                except ImportError:
                    if _ausente_tolerado(n.level, n.module):
                        importados[a.asname or a.name] = _AUSENTE
                    continue
                importados[a.asname or a.name] = objeto
        elif isinstance(n, ast.Import):
            for a in n.names:
                nombre = a.name if a.asname else a.name.split(".")[0]
                try:
                    importados[a.asname or a.name.split(".")[0]] = importlib.import_module(nombre)
                except ImportError:
                    if _ausente_tolerado(0, a.name):
                        importados[a.asname or a.name.split(".")[0]] = _AUSENTE
                    continue
    return frozenset(ligados), importados


def _dependencias_opcionales() -> frozenset:
    """Módulos raíz de las dependencias opcionales del proyecto, leídos de
    ``[project.optional-dependencies]`` de ``pyproject.toml`` (sin
    ``tomllib``, que no existe en Python 3.10). Un paquete cuyo nombre de
    importación no es el de su distribución va en ``_IMPORTACION``."""
    texto = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    bloque = texto.split("[project.optional-dependencies]", 1)[1]
    bloque = re.split(r"^\[", bloque, maxsplit=1, flags=re.M)[0]
    lineas = [l.split("#", 1)[0] for l in bloque.splitlines()]
    nombres = re.findall(r'"([A-Za-z0-9_.\-]+)', "\n".join(lineas))
    raices = {n.lower().replace("-", "_") for n in nombres}
    return frozenset(_IMPORTACION.get(r, r) for r in raices)


#: Distribuciones cuyo módulo de importación tiene otro nombre.
_IMPORTACION = {"scikit_sparse": "sksparse", "pytest_xdist": "xdist"}
_OPCIONALES = _dependencias_opcionales()


def _ausente_tolerado(level: int, modulo: str | None) -> bool:
    """¿Se toma por ajeno un ``import`` que falla? Sólo uno absoluto de una
    dependencia opcional declarada (Gmsh en los trabajos del CI sin el grupo
    ``mesh``, CI 50902074088): un import relativo o con una errata sigue
    siendo «no resuelto», y la guarda falla (revisión del diff del paso 3b,
    I2)."""
    return level == 0 and (modulo or "").split(".")[0] in _OPCIONALES


_NO_RESUELTO = object()
_DINAMICO = object()
#: Un módulo externo importado dentro de una función que no está instalado
#: (una dependencia opcional): sus llamadas son ajenas a Solidum y no se
#: siguen, como las de un módulo externo instalado.
_AUSENTE = object()


def _resolver(func, nodo):
    """Valor estático de un ``Name`` o ``Attribute`` en ``func``:
    el objeto, ``_DINAMICO`` (ligado dentro de la función, o atributo de algo
    dinámico) o ``_NO_RESUELTO``."""
    if isinstance(nodo, ast.Name):
        ligados, importados = _ligados(func)
        if nodo.id in importados:
            return importados[nodo.id]
        if nodo.id in ligados:
            return _DINAMICO
        if nodo.id in func.__globals__:
            return func.__globals__[nodo.id]
        if func.__closure__:
            libres = dict(zip(func.__code__.co_freevars, func.__closure__))
            if nodo.id in libres:
                try:
                    return libres[nodo.id].cell_contents
                except ValueError:
                    return _DINAMICO
        if hasattr(builtins, nodo.id):
            return getattr(builtins, nodo.id)
        return _NO_RESUELTO
    if isinstance(nodo, ast.Attribute):
        base = _resolver(func, nodo.value)
        if base is _NO_RESUELTO or base is _DINAMICO or base is _AUSENTE:
            return base
        return getattr(base, nodo.attr, _DINAMICO)
    return _DINAMICO


#: Nombres de métodos de los contenedores de Python (ver ``despachar``).
_CONTENEDORES = frozenset(n for t in (dict, list, set, frozenset, tuple, str, bytes)
                          for n in dir(t) if not n.startswith("__"))
#: Nombres de atributos de los contenedores y de los arreglos de NumPy
#: (``size``, ``shape``…): una propiedad de Solidum con ese nombre leída en
#: otro objeto sólo se sigue si el receptor tiene tipo (ver ``propiedad``).
_COMUNES = _CONTENEDORES | frozenset(n for n in dir(np.ndarray) if not n.startswith("__"))


def _clases_anotadas(func, parametro: str) -> tuple:
    """Clases de Solidum con que está anotado el parámetro ``parametro`` de
    ``func`` (``crack_tracker: CrackTracking | None``), o ``()``."""
    try:
        anotacion = inspect.signature(func).parameters[parametro].annotation
    except (KeyError, TypeError, ValueError, NameError):
        return ()
    if isinstance(anotacion, str):
        espacio = dict(func.__globals__)
        espacio.update(_ligados(func)[1])
        try:
            anotacion = eval(anotacion, espacio)  # noqa: S307 — anotación del propio código
        except Exception:  # noqa: BLE001
            return ()
    pendientes, out = [anotacion], []
    while pendientes:
        a = pendientes.pop()
        if isinstance(a, type) and _de_solidum(a):
            out.append(a)
        pendientes.extend(getattr(a, "__args__", ()) or ())
    return tuple(out)


def _clases_de_registro(metodo) -> tuple:
    """Si ``metodo`` es ``get`` o ``create`` de un registro de Solidum, las
    clases registradas en él; si no, ``()``."""
    registro = getattr(metodo, "__self__", None)     # los registros son clases
    if (isinstance(registro, type) and issubclass(registro, Registry)
            and getattr(metodo, "__name__", "") in ("get", "create")):
        return tuple(k for k in registro._items.values() if isinstance(k, type))
    return ()


def _asignaciones(func, nombre: str) -> list:
    """Valores asignados a la variable ``nombre`` en ``func`` (``x = v``)."""
    datos = _arbol(func)
    if datos is None:
        return []
    out = []
    for n in ast.walk(datos[0]):
        if isinstance(n, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == nombre for t in n.targets):
            out.append(n.value)
    return out


def _clases_que_es(func, nodo, prof: int = 3) -> tuple:
    """Clases de Solidum que **es** (como objeto clase) la expresión ``nodo``,
    o cuyo ``from_yaml`` es: una clase, ``Registro.get(...)``, una variable
    asignada así, ``Clase.from_yaml`` o ``getattr(clase, 'from_yaml', …)``
    (revisión del diff del paso 3a, H9: la fábrica de ``try_build``)."""
    if prof <= 0:
        return ()
    if isinstance(nodo, (ast.Name, ast.Attribute)):
        obj = _resolver(func, nodo)
        if isinstance(obj, type) and _de_solidum(obj):
            return (obj,)
        if isinstance(nodo, ast.Attribute) and nodo.attr == "from_yaml":
            return _clases_que_es(func, nodo.value, prof - 1)
        if isinstance(nodo, ast.Name) and obj is _DINAMICO:
            out = []
            for v in _asignaciones(func, nodo.id):
                out += _clases_que_es(func, v, prof - 1)
            return tuple(out)
        return ()
    if isinstance(nodo, ast.Call) and isinstance(nodo.func, (ast.Name, ast.Attribute)):
        f = _resolver(func, nodo.func)
        if f is getattr and len(nodo.args) >= 2:
            return _clases_que_es(func, nodo.args[0], prof - 1)
        if not isinstance(f, type):
            return _clases_de_registro(f) if getattr(f, "__name__", "") == "get" else ()
    return ()


def _tipos_del_valor(func, valor) -> tuple:
    """Clases de Solidum de las que es instancia un valor asignado:
    ``Clase(...)``, ``Registro.create(...)``, ``try_build(lugar, fábrica,
    ...)`` (lo que construye la fábrica; H9) o un parámetro anotado de
    ``func``."""
    if isinstance(valor, ast.Call) and isinstance(valor.func, (ast.Name, ast.Attribute)):
        obj = _resolver(func, valor.func)
        if isinstance(obj, type) and _de_solidum(obj):
            return (obj,)
        if obj is try_build and len(valor.args) >= 2:
            return _clases_que_es(func, valor.args[1])
        if getattr(obj, "__name__", "") == "create":
            return _clases_de_registro(obj)
    if isinstance(valor, ast.Name):
        return _clases_anotadas(func, valor.id)
    return ()


def _mismo_destino(objetivo, receptor) -> bool:
    if isinstance(receptor, ast.Name):
        return isinstance(objetivo, ast.Name) and objetivo.id == receptor.id
    return (isinstance(objetivo, ast.Attribute) and objetivo.attr == receptor.attr
            and ast.dump(objetivo.value) == ast.dump(receptor.value))


def _clases_del_receptor(cls, func, receptor) -> tuple:
    """Clases de Solidum que puede ser el receptor de una llamada o de una
    lectura de atributo (revisión del diff, Q1): un parámetro anotado
    (``crack_tracker: CrackTracking``), o lo que se le asigna en la función o,
    si es ``self.x``, en el ``__init__`` de la clase (``x = Clase(...)``,
    ``self.x = Clase(...)``, ``self.x = parametro_anotado``)."""
    out: list = []
    if isinstance(receptor, ast.Call):
        # Clase(...).metodo(...): el tipo es la clase construida.
        return _tipos_del_valor(func, receptor)
    if isinstance(receptor, ast.Name):
        out += _clases_anotadas(func, receptor.id)
        funciones = [func]
    elif (isinstance(receptor, ast.Attribute) and isinstance(receptor.value, ast.Name)
          and receptor.value.id == "self"):
        funciones = [func]
        if isinstance(cls, type):
            init = _por_mro(cls, "__init__")
            init = _funcion(init) if init is not None else None
            if init is not None and init is not func:
                funciones.append(init)
    else:
        return ()
    for f in funciones:
        datos = _arbol(f)
        if datos is None:
            continue
        for n in ast.walk(datos[0]):
            if isinstance(n, ast.Assign):
                objetivos, valor = n.targets, n.value
            elif isinstance(n, ast.AnnAssign) and n.value is not None:
                objetivos, valor = [n.target], n.value
            else:
                continue
            if any(_mismo_destino(t, receptor) for t in objetivos):
                out += _tipos_del_valor(f, valor)
            elif (isinstance(receptor, ast.Name) and isinstance(valor, ast.Call)
                  and any(isinstance(t, ast.Tuple) and t.elts and _mismo_destino(t.elts[0], receptor)
                          for t in objetivos)):
                # obj, problemas = try_build(lugar, fábrica, ...) (H9).
                out += _tipos_del_valor(f, valor)
    return tuple(out)


def _subclases(cls) -> list:
    """``cls`` y sus subclases de Solidum (todas las generaciones)."""
    out, pila, vistas = [], [cls], set()
    while pila:
        k = pila.pop()
        if k in vistas:
            continue
        vistas.add(k)
        if _de_solidum(k):
            out.append(k)
        pila.extend(type.__subclasses__(k))      # también para k = type
    return out


def _por_mro(cls, nombre, despues_de=None):
    mro = cls.__mro__
    if despues_de is not None and despues_de in mro:
        mro = mro[mro.index(despues_de) + 1:]
    for k in mro:
        if nombre in k.__dict__:
            return k.__dict__[nombre]
    return None


def _duena(cls, func):
    for k in cls.__mro__:
        for v in k.__dict__.values():
            if _funcion(v) is func:
                return k
    return None


#: Señales que no son un error del modelo, con las únicas funciones que
#: pueden lanzarlas: el ayudante del lector las convierte en «sin objeto y
#: sin error nuevo» (``try_build``; ADR 0049, punto 3, fallido ≠ no
#: declarado). En cualquier otro sitio, un componente desaparecería en
#: silencio (revisión del diff del paso 3a, H1).
LUGARES_DE_LAS_SENALES = {
    FailedReference: {"solidum.utils.yaml_parser.YamlParser._resolver"},
}


def _marcada(clase) -> bool:
    return isinstance(clase, type) and issubclass(clase, (ModelInputError, *EXCEPCIONES))


def _senal_admitida(clase, funcion: str) -> bool:
    return any(isinstance(clase, type) and issubclass(clase, s) and funcion in lugares
               for s, lugares in LUGARES_DE_LAS_SENALES.items())


def _retorno_marcado(func) -> bool:
    """La anotación de retorno de ``func`` es una clase marcada (evaluada con
    los globales de su módulo y sus ``import`` locales)."""
    func = _funcion(func)
    if func is None:
        return False
    try:
        anotacion = func.__annotations__.get("return")
    except NameError:  # 3.14: anotación diferida que nombra un import local
        import annotationlib
        anotacion = annotationlib.get_annotations(
            func, format=annotationlib.Format.STRING).get("return")
    espacio = None
    for _ in range(2):   # -> "Clase" con anotaciones diferidas: dos niveles de texto
        if not isinstance(anotacion, str):
            break
        if espacio is None:
            espacio = dict(func.__globals__)
            if _arbol(func) is not None:
                espacio.update(_ligados(func)[1])
        try:
            anotacion = eval(anotacion, espacio)  # noqa: S307 — anotación del propio código
        except Exception:  # noqa: BLE001
            return False
    return _marcada(anotacion)


def _clases_capturadas(func, receptor) -> tuple:
    """Clases que captura ``except Clase as receptor`` en ``func`` (todas
    las capturas con ese nombre), o ``()`` si el receptor no es una variable
    de captura o alguna no se resuelve a clases."""
    if not isinstance(receptor, ast.Name) or _arbol(func) is None:
        return ()
    tipos = [n.type for n in ast.walk(_arbol(func)[0])
             if isinstance(n, ast.ExceptHandler) and n.name == receptor.id]
    clases = []
    for t in tipos:
        nodos = t.elts if isinstance(t, ast.Tuple) else [t]
        for nodo in nodos:
            k = _resolver(func, nodo) if isinstance(nodo, (ast.Name, ast.Attribute)) else None
            if not isinstance(k, type):
                return ()
            clases.append(k)
    return tuple(clases)


class _Recorrido:
    """Grafo de llamadas desde una raíz y los ``raise`` que alcanza."""

    def __init__(self, indice_metodos, indice_propiedades, clases):
        self.metodos = indice_metodos
        self.propiedades = indice_propiedades
        self.clases = clases
        self.vistos = set()
        self.funciones = set()
        self.fallos = []          # textos
        self.sitios = {}          # (archivo, línea) -> descripción

    # -- entradas ------------------------------------------------------------
    def raiz(self, cls):
        self.clase(cls)
        fy = cls.__dict__.get("from_yaml")
        if fy is None:
            fy = _por_mro(cls, "from_yaml")
        f = _funcion(fy) if fy is not None else None
        if f is not None and _de_solidum(f):
            self.visitar(cls, f)

    def clase(self, cls):
        """Construir ``cls``: su ``__init__`` (o ``__post_init__``) y ``__new__``."""
        if not _de_solidum(cls):
            return
        if dataclasses.is_dataclass(cls):
            post = _por_mro(cls, "__post_init__")
            f = _funcion(post) if post is not None else None
        else:
            init = _por_mro(cls, "__init__")
            f = _funcion(init) if init is not None else None
        if f is not None and _de_solidum(f):
            self.visitar(cls, f)
        nuevo = _por_mro(cls, "__new__")
        f = _funcion(nuevo) if nuevo is not None else None
        if f is not None and _de_solidum(f):
            self.visitar(cls, f)

    # -- recorrido -------------------------------------------------------------
    def visitar(self, cls, func):
        clave = (cls, func)
        if clave in self.vistos:
            return
        self.vistos.add(clave)
        self.funciones.add(func)
        datos = _arbol(func)
        nombre = f"{func.__module__}.{func.__qualname__}"
        if datos is None:
            self.fallos.append(f"{nombre}: función de Solidum sin código fuente")
            return
        arbol, lineas = datos
        duena = _duena(cls, func) if isinstance(cls, type) else None
        for n in ast.walk(arbol):
            if isinstance(n, ast.Raise):
                self.comprobar_raise(cls, func, n, lineas, nombre)
            elif isinstance(n, ast.Call):
                self.llamada(cls, func, n, duena, nombre)
            elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
                self.propiedad(cls, func, n)

    def comprobar_raise(self, cls, func, n, lineas, nombre):
        archivo = func.__code__.co_filename
        linea = func.__code__.co_firstlineno + n.lineno - 1
        if n.exc is None or _ETIQUETA.search(lineas[n.lineno - 1]):
            return
        exc = n.exc
        llamado = exc.func if isinstance(exc, ast.Call) else exc
        if (isinstance(llamado, ast.Attribute) and isinstance(llamado.value, ast.Name)
                and llamado.value.id in ("self", "cls") and isinstance(cls, type)):
            obj = _por_mro(cls, llamado.attr)   # un método de la propia clase
            obj = _DINAMICO if obj is None else obj
        elif isinstance(llamado, (ast.Name, ast.Attribute)):
            obj = _resolver(func, llamado)
        else:
            obj = _DINAMICO
        bien = False
        if isinstance(obj, type):
            bien = _marcada(obj) or _senal_admitida(obj, nombre)
        elif isinstance(exc, ast.Call) and obj not in (_DINAMICO, _NO_RESUELTO, _AUSENTE):
            bien = _retorno_marcado(obj)
        elif (isinstance(exc, ast.Call) and isinstance(llamado, ast.Attribute)
              and _clases_capturadas(func, llamado.value)):
            # except Clase as exc: raise exc.locate(...): el tipo de retorno
            # del método en la clase capturada (paso 4).
            bien = all(getattr(k, llamado.attr, None) is not None
                       and _retorno_marcado(getattr(k, llamado.attr))
                       for k in _clases_capturadas(func, llamado.value))
        elif (isinstance(exc, ast.Call) and isinstance(llamado, ast.Attribute)
              and isinstance(llamado.value, ast.Call)
              and isinstance(llamado.value.func, (ast.Name, ast.Attribute))):
            # raise Clase(...).metodo(...): el tipo de retorno del método
            # (``InvalidParameterError(...).locate(...)``; revisión del diff, Q7)
            clase = _resolver(func, llamado.value.func)
            metodo = getattr(clase, llamado.attr, None) if isinstance(clase, type) else None
            bien = metodo is not None and _retorno_marcado(metodo)
        if not bien:
            texto = ast.unparse(llamado)[:60]
            self.sitios[(archivo, linea)] = f"{archivo}:{linea} raise {texto} en {nombre}"

    def llamada(self, cls, func, n, duena, nombre):
        f = n.func
        if isinstance(f, ast.Attribute):
            v = f.value
            if isinstance(v, ast.Name) and v.id in ("self", "cls") and isinstance(cls, type):
                obj = _por_mro(cls, f.attr)
                if obj is None:
                    self.despachar(f.attr)
                else:
                    self.seguir(cls, obj)
                return
            if (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "super"
                    and isinstance(cls, type)):
                obj = _por_mro(cls, f.attr, despues_de=duena)
                if obj is not None:
                    self.seguir(cls, obj)
                return
            base = _resolver(func, v)
            if base is _AUSENTE:
                return
            if base is _NO_RESUELTO:
                self.fallos.append(f"{nombre}: llamada no resuelta {ast.unparse(f)[:60]}")
            elif base is _DINAMICO:
                self.despachar(f.attr, _clases_del_receptor(cls, func, v))
            else:
                obj = getattr(base, f.attr, None)
                if obj is None:
                    self.despachar(f.attr)
                else:
                    # Clase.metodo(...): el método con el MRO de esa clase
                    self.seguir(base if isinstance(base, type) else None, obj)
                    self.fabrica(cls, func, n, obj, duena, nombre)
            return
        if isinstance(f, ast.Name):
            obj = _resolver(func, f)
            if obj is _AUSENTE:
                return
            if obj is _NO_RESUELTO:
                self.fallos.append(f"{nombre}: llamada no resuelta {f.id}")
            elif obj is not _DINAMICO:
                self.seguir(None, obj)
                self.fabrica(cls, func, n, obj, duena, nombre)

    def fabrica(self, cls, func, n, obj, duena, nombre):
        """``try_build(lugar, fábrica, ...)`` (por su nombre o calificado,
        ``errors.try_build``) llama a la fábrica: se sigue como si la llamada
        estuviera escrita."""
        if obj is try_build and len(n.args) >= 2:
            self.llamada(cls, func, ast.Call(func=n.args[1], args=[], keywords=[]), duena, nombre)

    def propiedad(self, cls, func, n):
        v = n.value
        if isinstance(v, ast.Name) and v.id in ("self", "cls") and isinstance(cls, type):
            obj = _por_mro(cls, n.attr)
            if isinstance(obj, property):
                for g in (obj.fget, obj.fset):
                    if g is not None and _de_solidum(g):
                        self.visitar(cls, inspect.unwrap(g))
            return
        tipos = _clases_del_receptor(cls, func, v) if n.attr in _COMUNES else ()
        for k, g in self.propiedades.get(n.attr, ()):
            if n.attr in _COMUNES and not any(issubclass(k, a) for a in tipos):
                continue
            self.visitar(k, g)

    def seguir(self, cls, obj):
        if isinstance(obj, type):
            self.clase(obj)
            return
        if isinstance(obj, property):
            for g in (obj.fget, obj.fset):
                if g is not None and _de_solidum(g):
                    self.visitar(cls, inspect.unwrap(g))
            return
        f = _funcion(obj)
        if f is not None and _de_solidum(f):
            contexto = cls
            if contexto is None and inspect.ismethod(obj) and isinstance(obj.__self__, type):
                contexto = obj.__self__          # método de clase ligado: Clase.metodo
            self.visitar(contexto, f)

    def despachar(self, nombre_metodo, tipos=()):
        """Un método de un objeto que no se resuelve estáticamente.

        Si el receptor tiene tipo deducido (``tipos``: parámetro anotado o
        valor asignado, :func:`_clases_del_receptor`), se sigue el método en
        esos tipos y en sus subclases de Solidum, y sólo en ellos si alguno lo
        define (revisión del plan del paso 3: ``gmsh_parser.parse(...)``
        por su nombre arrastraba ``YamlParser.parse`` y con él toda la fase
        de selectores y cargas, *medido*). Sin tipo, o si ninguno lo define,
        por su nombre en todas las clases de Solidum. Un nombre de método de
        los contenedores de Python (``values``, ``get``, ``add``…) por su
        nombre arrastraría código que ningún constructor alcanza (*medido*:
        65 ``raise`` de la salida y del cálculo): ése sólo se sigue en las
        clases del receptor. Hueco que queda: un receptor sin tipo deducible
        (el elemento de una lista, el valor de un diccionario) con un método
        de nombre de contenedor."""
        encontrado = False
        for a in tipos:
            for k in _subclases(a):
                obj = _por_mro(k, nombre_metodo)
                f = _funcion(obj) if obj is not None else None
                if f is not None and _de_solidum(f):
                    encontrado = True
                    self.visitar(k, f)
        if encontrado:
            return
        for k, f in self.metodos.get(nombre_metodo, ()):
            if nombre_metodo in _CONTENEDORES and not any(issubclass(k, a) for a in tipos):
                continue
            self.visitar(k, f)


@lru_cache(maxsize=None)
def _indices():
    clases = _clases_de_solidum()
    metodos, propiedades = defaultdict(set), defaultdict(set)
    for k in clases:
        for nombre in {n for base in k.__mro__ if _de_solidum(base) for n in base.__dict__}:
            obj = _por_mro(k, nombre)
            if isinstance(obj, property):
                for g in (obj.fget, obj.fset):
                    if g is not None and _de_solidum(g):
                        propiedades[nombre].add((k, inspect.unwrap(g)))
                continue
            f = _funcion(obj)
            if f is not None and _de_solidum(f):
                metodos[nombre].add((k, f))
    return dict(metodos), dict(propiedades), clases


def _recorrer(cls) -> _Recorrido:
    metodos, propiedades, clases = _indices()
    r = _Recorrido(metodos, propiedades, clases)
    r.raiz(cls)
    return r


RAICES = _raices()


def test_la_guarda_ve_todos_los_registros_y_los_primitivos():
    nombres = {c.__name__ for c in RAICES}
    assert {"Quad4", "Elastic2D", "NewmarkSolver", "EmbeddedReinforcement",
            "RectangularPatch", "Bond"} <= nombres
    assert any(c.__module__.startswith("solidum.user.") for c in RAICES)


def test_la_guarda_sigue_los_caminos_indirectos():
    """El recorrido llega a lo que sólo se alcanza por despacho a otro objeto
    (la banda de grieta), por el ``__post_init__`` de una dataclass (``Bond``)
    y por un ``import`` dentro de la función (el confinamiento de Mander).
    Si el resolutor se degrada, esta prueba lo dice antes de que la guarda
    quede en verde sin mirar."""
    from solidum.bc.embedded import Bond, EmbeddedReinforcement
    from solidum.materials.concrete_1d import ManderConcrete1D
    from solidum.elements.solid_2d import Quad4
    alcanzadas = {f.__qualname__ for f in _recorrer(Quad4).funciones}
    assert "CrackBandMixin.initial_point_state" in alcanzadas
    alcanzadas = {f.__qualname__ for f in _recorrer(EmbeddedReinforcement).funciones}
    assert "Bond.__post_init__" in alcanzadas
    modulos = {f.__module__ for f in _recorrer(ManderConcrete1D).funciones}
    assert "solidum.materials.concrete_confinement" in modulos
    assert Bond in RAICES
    # Un método con nombre de contenedor sobre un parámetro anotado.
    from solidum.user.discontinuities.embedded_cst import CST_Embedded2D
    assert "CrackTracking.add" in {f.__qualname__ for f in _recorrer(CST_Embedded2D).funciones}


@pytest.mark.parametrize("cls", RAICES, ids=[f"{c.__module__.split('.')[-1]}.{c.__name__}" for c in RAICES])
def test_todo_raise_alcanzable_desde_el_constructor_lleva_la_marca_o_la_etiqueta(cls):
    r = _recorrer(cls)
    problemas = sorted(r.fallos) + sorted(r.sitios.values())
    assert not problemas, (
        f"{cls.__name__}: {len(problemas)} problema(s) de la guarda de los constructores "
        "(ADR 0049, punto 4): cada raise lanza una clase con la marca de entrada "
        "(InvalidParameterError…), una función que la declara como tipo de retorno, o "
        "lleva '# clase C: <razón>' en su línea.\n  " + "\n  ".join(problemas))


# ---------------------------------------------------------------------------
# El receptor con tipo deducido por asignación (revisión del diff, Q1)
# ---------------------------------------------------------------------------

class _Auxiliar:
    def add(self, k):
        raise ValueError("sin marca")


class _ConAtributo:
    def __init__(self):
        self.t = _Auxiliar()
        self.t.add(1)


class _ConLocal:
    def __init__(self):
        t = _Auxiliar()
        t.add(1)


def _como_de_solidum(*clases):
    """Las clases de prueba, vistas por la guarda como código de Solidum."""
    for c in clases:
        c.__module__ = "solidum._guarda_de_prueba"
        for v in vars(c).values():
            if inspect.isfunction(v):
                v.__module__ = "solidum._guarda_de_prueba"


_como_de_solidum(_Auxiliar, _ConAtributo, _ConLocal)


@pytest.mark.parametrize("cls", [_ConAtributo, _ConLocal], ids=["self.t.add", "t.add"])
def test_un_metodo_con_nombre_de_contenedor_sobre_un_receptor_con_tipo_se_recorre(cls):
    """``add`` es nombre de un método de ``set``: por su nombre no se
    despacha, pero el receptor tiene tipo por lo que se le asignó."""
    r = _recorrer(cls)
    assert "_Auxiliar.add" in {f.__qualname__ for f in r.funciones}
    assert len(r.sitios) == 1


# ---------------------------------------------------------------------------
# Imports locales que fallan (CI 50902074088; revisión del diff del paso 3b, I2)
# ---------------------------------------------------------------------------

def _con_opcional_ausente():
    import gmsh  # noqa: F401  — dependencia opcional (grupo 'mesh')
    gmsh.initialize()


def _con_errata():
    import numpyy  # noqa: F401  — errata a propósito
    numpyy.zeros(3)


def _con_relativo():
    from .no_existe import algo  # noqa: F401  — relativo a propósito
    algo()


def test_un_import_ausente_solo_se_tolera_si_es_una_dependencia_opcional(monkeypatch):
    """Un ``import`` local que falla se toma por ajeno a Solidum (sus
    llamadas no se siguen) sólo si es absoluto y de una dependencia opcional
    declarada en ``pyproject.toml`` (Gmsh en los trabajos del CI sin el grupo
    ``mesh``). Una errata o un import relativo siguen «no resueltos»: la
    guarda falla en vez de dejar sin revisar la función importada."""
    monkeypatch.setitem(sys.modules, "gmsh", None)       # import gmsh -> ImportError
    _ligados.cache_clear()
    assert "gmsh" in _OPCIONALES and "numpyy" not in _OPCIONALES
    assert _ligados(_con_opcional_ausente)[1].get("gmsh") is _AUSENTE
    assert "numpyy" not in _ligados(_con_errata)[1]
    assert "algo" not in _ligados(_con_relativo)[1]
    nodo = ast.parse("numpyy").body[0].value
    assert _resolver(_con_errata, nodo) is _NO_RESUELTO
