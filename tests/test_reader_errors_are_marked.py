"""Los errores al construir el modelo desde el YAML llevan la marca de entrada,
su lugar en el archivo y se acumulan (ADR 0049, puntos 3 a 5; paso 3a).

- **Guarda del lector**: todo ``raise`` que alcanzan las fases (i)–(iv) de
  la lectura (forma y datos, familias, malla, interfaces y restricciones),
  con las raíces tomadas de ``YamlParser.READ_PHASES`` y el mismo resolutor
  que la guarda de los constructores, lanza una clase marcada o lleva la
  etiqueta ``# clase C: <razón>``.
- **Guarda de las capturas** (punto 5; revisión del plan): en el código
  que construye el modelo (``utils/``, ``mesh/``, ``bc/``, ``sections/`` y
  todo ``from_yaml``), un ``except`` que atrapa una clase sin la marca que
  es superclase de ``InvalidParameterError`` (``ValueError``,
  ``Exception``, ``BaseException``, la captura desnuda) o un error de
  programación (``TypeError``, ``AttributeError``, ``LookupError``,
  ``ArithmeticError``) lleva la etiqueta ``# captura: <razón>``. Exentas
  dos formas que se comprueban: la **conversión** (el ``try`` sólo llama a
  conversiones de builtins o de NumPy y el ``except`` sólo lanza una clase
  marcada) y la evaluación de una expresión del usuario
  (``expressions._evaluated``).
- **Todo se construye bajo el ayudante**: al leer los YAML de
  ``examples/`` y unos modelos base, toda construcción de una clase
  registrada ocurre por debajo de ``try_build``.
- **Paridad de los cinco caminos**: el mismo error del constructor
  llega con el mismo texto por ``elements``, la malla estructurada, Gmsh,
  ``interfaces`` y el refuerzo de ``constraints``; el lector sólo antepone
  el lugar.
"""
from __future__ import annotations

import ast
import builtins
import contextlib
import importlib
import importlib.util
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import solidum
from solidum.core.errors import (FailedReference, InvalidParameterError, ModelInputError,
                                 try_build)
from solidum.registry import Registry
from solidum.utils.yaml_parser import YamlParser, YamlValidationError

import test_constructor_errors_are_marked as guarda

RAIZ = Path(solidum.__file__).resolve().parent
EJEMPLOS = RAIZ.parent / "examples"
PLACA = EJEMPLOS / "placa.msh"


# ---------------------------------------------------------------------------
# Guarda del lector
# ---------------------------------------------------------------------------

#: Fases de ``READ_PHASES`` que la guarda todavía no cubre, con el paso del
#: ADR 0049 que las cubrirá. La guarda recorre todas las demás: una fase
#: nueva queda cubierta sola, y una pendiente que ya no existe hace fallar la
#: prueba (revisión del diff del paso 3a, H5). Desde el paso 5a, ninguna.
FASES_PENDIENTES: dict = {}


def _fases_cubiertas() -> list:
    """Las fases de ``READ_PHASES`` que la guarda cubre y las de
    ``MODEL_PHASES`` (la fase vi, con el modelo; paso 4b, K5)."""
    return ([(f, ns) for f, ns in YamlParser.READ_PHASES if f not in FASES_PENDIENTES]
            + list(YamlParser.MODEL_PHASES))


def _recorrido_del_lector():
    metodos, propiedades, clases = guarda._indices()
    r = guarda._Recorrido(metodos, propiedades, clases)
    for _fase, nombres in _fases_cubiertas():
        for nombre in nombres:
            r.visitar(YamlParser, guarda._funcion(getattr(YamlParser, nombre)))
    return r


def test_las_fases_del_lector_son_las_que_lee_parse():
    """``parse`` recorre ``READ_PHASES``: las raíces de la guarda son las
    del lector, no una lista aparte; y toda fase pendiente existe."""
    nombres = [n for _, ns in YamlParser.READ_PHASES for n in ns]
    assert len(nombres) == len(set(nombres))
    for n in nombres:
        assert callable(getattr(YamlParser, n, None)), n
    fuente = guarda._arbol(guarda._funcion(YamlParser.parse))
    assert "READ_PHASES" in "\n".join(fuente[1])
    fases = {f for f, _ in YamlParser.READ_PHASES}
    assert set(FASES_PENDIENTES) <= fases, set(FASES_PENDIENTES) - fases
    assert [f for f, _ in _fases_cubiertas()] == [
        "forma y datos", "familias", "malla", "interfaces y restricciones",
        "selectores, cargas, etapas y salida", "solvers y plan de etapas",
        "cargas de las etapas siguientes", "salida"]
    # La fase (vi) la recorre check_model, y load_yaml la llama (K5).
    nombres = [n for _, ns in YamlParser.MODEL_PHASES for n in ns]
    for n in nombres:
        assert callable(getattr(YamlParser, n, None)), n
    fuente = guarda._arbol(guarda._funcion(YamlParser.check_model))[1]
    assert "MODEL_PHASES" in "".join(fuente)
    from solidum.entry import load_yaml
    assert ".check_model(" in "".join(guarda._arbol(guarda._funcion(load_yaml))[1])


def test_la_guarda_del_lector_llega_a_los_cinco_caminos():
    """Si el resolutor se degrada (deja de seguir las fábricas de
    ``try_build`` o el despacho tipado), esta prueba lo dice antes de que la
    guarda quede en verde sin mirar."""
    alcanzadas = {f"{f.__module__}.{f.__qualname__}" for f in _recorrido_del_lector().funciones}
    for nombre in ("solidum.mesh.structured.structured_mesh",
                   "solidum.utils.gmsh_parser.GmshParser.parse",
                   "solidum.mesh.interfaces.pair_interfaces",
                   "solidum.mesh.interfaces.split_interfaces",
                   "solidum.bc.embedded.EmbeddedReinforcement.apply",
                   "solidum.core.domain.Domain.add_node",
                   "solidum.registry.Registry.create"):
        assert nombre in alcanzadas, nombre
    # El despacho tipado: 'GmshParser(...).parse' no arrastra 'YamlParser.parse'.
    assert "solidum.utils.yaml_parser.YamlParser.parse" not in alcanzadas
    # La fase de selectores y cargas (paso 5a): el resolutor de nodos y la
    # comprobación de los bordes de carga.
    for nombre in ("solidum.utils.yaml_parser.YamlParser._parse_node_selectors",
                   "solidum.utils.node_selection.nodes_by_coord",
                   "solidum.utils.yaml_loads.degenerate_entities"):
        assert nombre in alcanzadas, nombre
    # H9 (paso 4): lo que devuelve 'try_build(lugar, Registro.get(...), ...)' es
    # de las clases del registro; su 'apply' no arrastra el de los solvers.
    assert "solidum.math.solvers.corrector.NewtonProblem.apply" not in alcanzadas


def test_todo_raise_de_las_fases_que_construyen_el_modelo_lleva_la_marca_o_la_etiqueta():
    r = _recorrido_del_lector()
    problemas = sorted(r.fallos) + sorted(r.sitios.values())
    assert not problemas, (
        f"{len(problemas)} problema(s) de la guarda del lector (ADR 0049, punto 3): cada "
        "raise que alcanzan las fases (i)–(iv) y (vi) lanza una clase con la marca de entrada "
        "(InvalidParameterError…), una función que la declara como tipo de retorno, o lleva "
        "'# clase C: <razón>' en su línea.\n  " + "\n  ".join(problemas))


def test_la_senal_de_referencia_fallida_solo_la_lanza_el_resolutor():
    """``FailedReference`` calla un componente: la guarda la admite sólo en
    ``YamlParser._resolver`` (revisión del diff del paso 3a, H1)."""
    assert guarda.LUGARES_DE_LAS_SENALES[FailedReference] == {
        "solidum.utils.yaml_parser.YamlParser._resolver"}


# ---------------------------------------------------------------------------
# Guarda de las capturas
# ---------------------------------------------------------------------------

CARPETAS = ("utils", "mesh", "bc", "sections")
_ETIQUETA_CAPTURA = re.compile(r"#\s*captura:\s*\S")
#: Errores de programación de Python: atraparlos sin más oculta un fallo de
#: Solidum como si fuera un dato.
_PROGRAMACION = (TypeError, AttributeError, LookupError, ArithmeticError)
#: Conversiones admitidas en el cuerpo de un ``try`` exento: los builtins
#: (por identidad, no por nombre) y estas funciones de NumPy.
_CONVERSIONES = (float, int, list, tuple, iter, str, bool, len)
_CONVERSIONES_NUMPY = (np.asarray, np.array)
#: Funciones donde se evalúa una expresión del usuario (exentas por nombre).
_EVALUACION = {("solidum.utils.expressions", "_evaluated")}


def _modulo_de(ruta: Path) -> str:
    return ".".join(ruta.relative_to(RAIZ.parent).with_suffix("").parts)


def _importados_del_archivo(modulo) -> dict:
    """Nombres que importa el archivo del módulo en cualquier sitio (también
    dentro de las funciones): ``except ExpressionError`` con un import
    local."""
    out = {}
    for n in ast.walk(ast.parse(Path(modulo.__file__).read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            try:
                origen = importlib.import_module(n.module)
            except ImportError:
                continue
            for a in n.names:
                if hasattr(origen, a.name):
                    out[a.asname or a.name] = getattr(origen, a.name)
    return out


def _espacio(modulo) -> dict:
    espacio = dict(vars(builtins))
    espacio.update(_importados_del_archivo(modulo))
    espacio.update(vars(modulo))
    return espacio


def _valor(espacio, nodo):
    try:
        return eval(ast.unparse(nodo), dict(espacio))  # noqa: S307 — nombres del propio código
    except Exception:  # noqa: BLE001
        return None


def _resolver_en(espacio, nodo):
    """Clase(s) de la expresión de un ``except`` o de un ``suppress``."""
    if nodo is None:
        return [BaseException]
    if isinstance(nodo, ast.Tuple):
        return [c for e in nodo.elts for c in _resolver_en(espacio, e)]
    valor = _valor(espacio, nodo)
    return list(valor) if isinstance(valor, tuple) else [valor]


def _atrapa_de_mas(clase) -> bool:
    if not isinstance(clase, type):
        return True                          # no se resuelve: que lo mire alguien
    if guarda._marcada(clase):
        return False
    return issubclass(InvalidParameterError, clase) or issubclass(clase, _PROGRAMACION)


def _solo_conversiones(espacio, cuerpo) -> bool:
    """El cuerpo del ``try`` sólo convierte: cada llamada es a una conversión
    de builtins (por identidad) o de NumPy, y no hay subíndices, bucles,
    comprensiones ni lecturas de atributo (que ejecutan código de Solidum:
    ``__getitem__``, ``__iter__``, una propiedad)."""
    for st in cuerpo:
        for n in ast.walk(st):
            if isinstance(n, (ast.Subscript, ast.For, ast.While, ast.comprehension, ast.Lambda,
                              ast.BinOp, ast.Compare)):
                return False
            if isinstance(n, ast.Attribute):
                if not (isinstance(n.value, ast.Name)
                        and _valor(espacio, n) in _CONVERSIONES_NUMPY):
                    return False
            if isinstance(n, ast.Call):
                f = _valor(espacio, n.func)
                if not any(f is c for c in _CONVERSIONES + _CONVERSIONES_NUMPY):
                    return False
    return True


def _manejo_exento(espacio, handler) -> bool:
    """El ``except`` sólo lanza clases marcadas, o sólo pone un valor
    constante (``x = math.nan``, ``ok = False``), o limpia y relanza tal cual
    (``raise`` desnudo al final, sin otro ``raise``): no convierte un error
    en otro."""
    cuerpo = handler.body
    if not cuerpo:
        return False
    if isinstance(cuerpo[-1], ast.Raise) and cuerpo[-1].exc is None:
        return not any(isinstance(n, ast.Raise) for st in cuerpo[:-1] for n in ast.walk(st))
    if all(isinstance(st, ast.Raise) and st.exc is not None for st in cuerpo):
        for st in cuerpo:
            llamado = st.exc.func if isinstance(st.exc, ast.Call) else st.exc
            if not all(isinstance(c, type) and guarda._marcada(c)
                       for c in _resolver_en(espacio, llamado)):
                return False
        return True
    return all(isinstance(st, ast.Assign) and isinstance(st.value, (ast.Constant, ast.Attribute))
               and (isinstance(st.value, ast.Constant) or _valor(espacio, st.value) in (math.nan,)
                    or (isinstance(_valor(espacio, st.value), float)
                        and math.isnan(_valor(espacio, st.value))))
               for st in cuerpo)


def _es_suppress(espacio, nodo) -> bool:
    return isinstance(nodo, ast.Call) and _valor(espacio, nodo.func) is contextlib.suppress


def _capturas_sin_justificar(ruta: Path, lineas_alcanzadas=None) -> list[str]:
    """Capturas de más del archivo ``ruta``: todas (``lineas_alcanzadas`` es
    ``None``) o sólo las que están dentro de esos intervalos de líneas."""
    nombre_modulo = _modulo_de(ruta)
    # Un módulo de una dependencia opcional ausente (pypardiso, sksparse), en
    # la copia aislada de la guarda de los solvers (L6 del paso 4a).
    import test_solver_errors_are_marked as guarda_solvers
    modulo = guarda_solvers._importar(nombre_modulo)
    espacio = _espacio(modulo)
    fuente = ruta.read_text(encoding="utf-8")
    lineas = fuente.splitlines()
    arbol = ast.parse(fuente)
    out = []

    def dentro(lineno) -> bool:
        return lineas_alcanzadas is None or any(a <= lineno <= b for a, b in lineas_alcanzadas)

    def visitar(nodo, funciones):
        for hijo in ast.iter_child_nodes(nodo):
            pila = funciones
            if isinstance(hijo, (ast.FunctionDef, ast.AsyncFunctionDef)):
                pila = funciones + (hijo.name,)
            if isinstance(hijo, ast.Try) and dentro(hijo.lineno):
                for h in hijo.handlers:
                    revisar_except(hijo, h, funciones)
            if isinstance(hijo, ast.With) and dentro(hijo.lineno):
                for item in hijo.items:
                    if _es_suppress(espacio, item.context_expr):
                        revisar_suppress(hijo, item.context_expr)
            visitar(hijo, pila)

    def anotar(lineno):
        rel = ruta.relative_to(RAIZ.parent).as_posix()
        out.append(f"{rel}:{lineno} {lineas[lineno - 1].strip()}")

    def revisar_except(try_nodo, h, funciones):
        if _ETIQUETA_CAPTURA.search(lineas[h.lineno - 1]):
            return
        if any((nombre_modulo, f) in _EVALUACION for f in funciones):
            return
        if not any(_atrapa_de_mas(c) for c in _resolver_en(espacio, h.type)):
            return
        if _solo_conversiones(espacio, try_nodo.body) and _manejo_exento(espacio, h):
            return
        if isinstance(h.body[-1], ast.Raise) and h.body[-1].exc is None and _manejo_exento(espacio, h):
            return                               # limpia y relanza tal cual
        anotar(h.lineno)

    def revisar_suppress(with_nodo, llamada):
        if _ETIQUETA_CAPTURA.search(lineas[with_nodo.lineno - 1]):
            return
        if any(_atrapa_de_mas(c) for a in llamada.args for c in _resolver_en(espacio, a)):
            anotar(with_nodo.lineno)

    visitar(arbol, ())
    return out


def _archivos_de_construccion():
    vistos = []
    for carpeta in CARPETAS:
        vistos += sorted((RAIZ / carpeta).rglob("*.py"))
    return vistos


def _intervalos_de_from_yaml(ruta: Path) -> list:
    arbol = ast.parse(ruta.read_text(encoding="utf-8"))
    return [(n.lineno, n.end_lineno) for n in ast.walk(arbol)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "from_yaml"]


def _intervalos_alcanzados() -> dict:
    """``{archivo: [(primera, última línea)]}`` de las funciones que alcanzan
    las tres guardas de los ``raise`` (constructores, lector y solvers) y de todo
    ``from_yaml``: el mismo ámbito que esas guardas, no una lista de
    carpetas (revisión del diff del paso 3a, H3)."""
    funciones = set(_recorrido_del_lector().funciones)
    for cls in guarda.RAICES:
        funciones |= guarda._recorrer(cls).funciones
    # Y el de la guarda de los solvers y del cálculo (revisión del diff del
    # paso 4a, L6): sus módulos enteros.
    import test_solver_errors_are_marked as guarda_solvers
    for mod in guarda_solvers._modulos():
        funciones |= {func for _cls, func in guarda_solvers._funciones_del_modulo(mod)}
    out: dict = {}
    for f in funciones:
        archivo = Path(f.__code__.co_filename).resolve()
        if RAIZ not in archivo.parents:
            continue
        datos = guarda._arbol(f)
        if datos is None:
            continue
        primera = f.__code__.co_firstlineno
        out.setdefault(archivo, []).append((primera, primera + len(datos[1]) - 1))
    for ruta in sorted(RAIZ.rglob("*.py")):
        intervalos = _intervalos_de_from_yaml(ruta)
        if intervalos:
            out.setdefault(ruta.resolve(), []).extend(intervalos)
    return out


def test_la_guarda_de_las_capturas_ve_lo_que_alcanzan_las_guardas_de_los_raise():
    alcanzados = {p.name for p in _intervalos_alcanzados()}
    for nombre in ("concrete_confinement.py", "_crack_band.py", "embedded.py", "fiber.py",
                   "response_spectrum.py", "newmark.py", "damping.py", "entry.py"):
        assert nombre in alcanzados, nombre


#: Pasos del ADR 0049 todavía abiertos: una etiqueta ``# captura:`` que
#: remite a otro paso («la estrecha el paso N») habla de uno ya cerrado y
#: quedó vieja (revisión del plan del paso 5, T12). Al cerrar un paso se
#: quitó de aquí y la prueba señaló sus etiquetas. Vacío desde el paso 6b-ii:
#: ninguna etiqueta remite a un paso pendiente.
PASOS_ABIERTOS: set[str] = set()
_PASO_EN_ETIQUETA = re.compile(r"#\s*captura:.*?\bpaso (\w+) del ADR 0049")


def test_ninguna_etiqueta_de_captura_remite_a_un_paso_cerrado():
    viejas = []
    for ruta in sorted(RAIZ.rglob("*.py")):
        for n, linea in enumerate(ruta.read_text(encoding="utf-8").splitlines(), start=1):
            m = _PASO_EN_ETIQUETA.search(linea)
            if m and m.group(1) not in PASOS_ABIERTOS:
                viejas.append(f"{ruta.relative_to(RAIZ.parent)}:{n}: paso {m.group(1)}")
    assert not viejas, ("etiquetas '# captura:' que remiten a un paso cerrado del ADR 0049 "
                        "(estrechar la captura o reescribir la razón):\n  " + "\n  ".join(viejas))


def test_ninguna_captura_del_codigo_que_construye_el_modelo_atrapa_de_mas():
    problemas = []
    carpetas = set()
    for ruta in _archivos_de_construccion():
        carpetas.add(ruta.resolve())
        problemas += _capturas_sin_justificar(ruta)
    for ruta, intervalos in sorted(_intervalos_alcanzados().items()):
        if ruta not in carpetas:
            problemas += _capturas_sin_justificar(ruta, intervalos)
    assert not problemas, (
        f"{len(problemas)} captura(s) que atrapan un error sin la marca de entrada (ADR 0049, "
        "punto 5): capture la clase marcada (ModelInputError…), o justifique la captura con "
        "'# captura: <razón>' en la línea del except. Exentas: la conversión (el try sólo "
        "llama a float/int/list/np.asarray… y el except sólo lanza una clase marcada o pone "
        "un valor constante) y la limpieza que relanza tal cual.\n  " + "\n  ".join(problemas))


@pytest.mark.parametrize("codigo, detecta", [
    # El error de un primitivo relanzado con la marca sin quitar el try: un
    # error de programación del primitivo saldría como «sus datos están mal».
    ("try:\n    prim_cls(**entry)\nexcept (TypeError, ValueError) as exc:\n"
     "    raise InvalidParameterError(str(exc))\n", True),
    ("try:\n    hacer()\nexcept ValueError as exc:\n    errores.append(str(exc))\n", True),
    ("try:\n    hacer()\nexcept KeyError:\n    pass\n", True),
    ("try:\n    hacer()\nexcept:\n    pass\n", True),
    ("with contextlib.suppress(ValueError):\n    hacer()\n", True),
    ("try:\n    v = float(entry[x])\nexcept (KeyError, ValueError):\n"
     "    raise InvalidParameterError('no')\n", True),
    ("try:\n    v = float(prim_cls.valor)\nexcept ValueError:\n"
     "    raise InvalidParameterError('no')\n", True),
    ("try:\n    v = prim_cls.asarray(x)\nexcept ValueError:\n"
     "    raise InvalidParameterError('no')\n", True),
    ("try:\n    for p in entry:\n        v = float(p)\nexcept ValueError:\n"
     "    raise InvalidParameterError('no')\n", True),
    ("try:\n    v = float(x)\nexcept (TypeError, ValueError):\n"
     "    raise InvalidParameterError('no es un número') from None\n", False),
    ("try:\n    v = np.asarray(x, dtype=float)\nexcept (TypeError, ValueError):\n"
     "    raise InvalidParameterError('no') from None\n", False),
    ("try:\n    v = float(x)\nexcept (TypeError, ValueError):\n    v = math.nan\n", False),
    ("try:\n    hacer()\nexcept BaseException:\n    errores.clear()\n    raise\n", False),
    ("try:\n    hacer()\nexcept ModelInputError as exc:\n    errores.append(str(exc))\n", False),
    ("try:\n    hacer()\nexcept ValueError:  # captura: razón\n    pass\n", False),
], ids=["primitivo_relanzado", "valueerror", "keyerror", "desnuda", "suppress", "subindice",
        "propiedad", "metodo_asarray", "bucle", "conversion", "conversion_numpy",
        "conversion_con_valor", "limpia_y_relanza", "marcada", "etiquetada"])
def test_la_guarda_de_las_capturas_distingue_las_formas(tmp_path, monkeypatch, codigo, detecta):
    """La guarda se comprueba con las mutaciones que debe detectar (Reglas
    §6), sobre un módulo de prueba dentro del paquete."""
    paquete = tmp_path / "solidum"
    (paquete / "mesh").mkdir(parents=True)
    ruta = paquete / "mesh" / "_captura_de_prueba.py"
    ruta.write_text("import contextlib\nimport math\n\nimport numpy as np\n\n"
                    "from solidum.core.errors import InvalidParameterError, ModelInputError\n\n"
                    "def f(hacer, prim_cls, entry, x, errores):\n"
                    + "".join(f"    {ln}\n" for ln in codigo.splitlines()), encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "RAIZ", paquete)
    spec = importlib.util.spec_from_file_location("solidum.mesh._captura_de_prueba", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setitem(sys.modules, "solidum.mesh._captura_de_prueba", mod)
    assert bool(_capturas_sin_justificar(ruta)) is detecta


# ---------------------------------------------------------------------------
# Todo se construye bajo el ayudante
# ---------------------------------------------------------------------------

BASE_SOLIDOS = """
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [1.0, 1.0]}
  - {id: 4, coords: [0.0, 1.0]}
materials:
  - {id: 1, type: Elastic2D, E: 200.0e9, nu: 0.3}
elements:
  - {id: 4, type: Quad4, material: 1, thickness: 0.1, nodes: [1, 2, 3, 4]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 4, ux: 0.0}
point_loads:
  - {node_id: 2, ux: 1.0}
solver: {type: LinearSolver}
output: {log_level: ERROR}
"""

BASE_BLOQUES = """
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
  - {id: 2, type: Elastic1D, E: 2.0e5}
interface_materials:
  - {id: 1, type: ContactPenalty, K_n: 1.0e5}
mesh_element: Quad4
mesh_thickness: 0.2
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 4, n: 4}, y: {length: 2, n: 4}}
    groups:
      grieta: "near(x, 2) and y < 1.0 + 1e-9"
      izq: "near(x, 0)"
interfaces:
  - {name: g, split: grieta, material: 1}
constraints:
  - {type: EmbeddedReinforcement, points: [[0.3, 0.55], [3.7, 0.55]], area: 0.01, material: 2}
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
solver: {type: LinearSolver}
output: {log_level: ERROR}
"""

BASE_GMSH = f"""
mesh: {PLACA.as_posix()}
mesh_material: 1
mesh_thickness: 0.01
mesh_physical_groups:
  Dominio_Placa: {{element: Tri3, material: 1, thickness: 0.02}}
materials:
  - {{id: 1, type: Elastic2D, E: 200.0e9, nu: 0.3}}
boundary_conditions_by_group:
  - {{group_name: Apoyo_Izquierdo, ux: 0.0, uy: 0.0}}
solver: {{type: LinearSolver}}
output: {{log_level: ERROR}}
"""


def _escribir(tmp_path, texto: str, nombre: str = "m.yaml") -> Path:
    ruta = tmp_path / nombre
    ruta.write_text(texto, encoding="utf-8")
    return ruta


def _registradas():
    out = set()
    for reg in guarda._registros():
        for cls in reg._items.values():
            # Sólo las de Solidum: otras pruebas registran clases propias
            # (y hasta tipos inmutables) en registros de prueba.
            if isinstance(cls, type) and guarda._de_solidum(cls):
                out.add(cls)
    return sorted(out, key=lambda c: f"{c.__module__}.{c.__qualname__}")


def _bajo_el_ayudante() -> bool:
    f = sys._getframe(2)
    while f is not None:
        if f.f_code is try_build.__code__:
            return True
        f = f.f_back
    return False


def _yaml_de_ejemplos() -> list[Path]:
    out = []
    for ruta in sorted(EJEMPLOS.rglob("*.yaml")):
        texto = ruta.read_text(encoding="utf-8")
        m = re.search(r"^mesh:\s*(\S+\.msh)\s*$", texto, re.MULTILINE)
        if m and not (ruta.parent / m.group(1).strip("'\"")).is_file():
            continue                          # malla no versionada (ver test_examples_yaml)
        out.append(ruta)
    return out


def test_toda_construccion_de_una_clase_registrada_ocurre_bajo_el_ayudante(tmp_path, monkeypatch):
    """Un camino nuevo del lector que construya sin ``try_build`` saldría con
    código 2 (lleva la marca), pero sin el lugar ni la acumulación, y ni el
    barrido ni la guarda sintáctica lo verían (revisión del plan)."""
    fuera: list = []
    for cls in _registradas():
        original = cls.__init__

        def init(self, *args, __original=original, __cls=cls, **kwargs):
            if not _bajo_el_ayudante():
                fuera.append(__cls.__name__)
            return __original(self, *args, **kwargs)
        monkeypatch.setattr(cls, "__init__", init)
    modelos = _yaml_de_ejemplos() + [_escribir(tmp_path, t, f"base{k}.yaml") for k, t in
                                     enumerate((BASE_SOLIDOS, BASE_BLOQUES, BASE_GMSH))]
    assert len(modelos) >= 10
    for ruta in modelos:
        fuera.clear()
        YamlParser(str(ruta)).parse()
        assert not fuera, f"{ruta.name}: construidos fuera de try_build: {sorted(set(fuera))}"


# ---------------------------------------------------------------------------
# Expresiones de la malla (revisión del plan y revisión del diff, H2)
# ---------------------------------------------------------------------------

MALLA_SOLA = """
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
mesh_element: Quad4
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 4, n: 4}, y: {length: 2, n: 2}}
    groups:
      izq: "near(x, 0)"
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
solver: {type: LinearSolver}
output: {log_level: ERROR}
"""


@pytest.mark.parametrize("cambio, comienzo", [
    ('mapping: ["sqrt(x - 10)", "y"]', "mesh.structured.blocks[0]: la expresión 'sqrt(x - 10)' "
                                       "no se puede evaluar en x = "),
    ('mapping: ["x/(x - x)", "y"]', "mesh.structured.blocks[0]: la expresión 'x/(x - x)' "
                                    "no se puede evaluar en x = "),
    ('mapping: ["1e308*x*10", "y"]', "mesh.structured.blocks[0]: la expresión '1e308*x*10' vale inf "),
    ('exclude: "sqrt(x - 10) > 1"', "mesh.structured.blocks[0]: la expresión 'sqrt(x - 10) > 1' "
                                    "no se puede evaluar en x = "),
], ids=["mapping_sqrt", "mapping_division", "mapping_no_finito", "exclude_sqrt"])
def test_una_expresion_de_un_bloque_que_no_se_puede_evaluar_es_un_error_de_entrada(
        tmp_path, cambio, comienzo):
    """Lo que hizo seguro estrechar las capturas de la malla a la marca: la
    evaluación vigilada de las expresiones. Sin ella, estos casos salen con
    la traza de Python (*medido* por el arquitecto)."""
    texto = MALLA_SOLA.replace("y: {length: 2, n: 2}}", f"y: {{length: 2, n: 2}}, {cambio}}}")
    msg = _un_error(tmp_path, texto)
    assert msg.startswith(comienzo), msg


def test_un_grupo_que_no_se_puede_evaluar_es_un_error_de_entrada(tmp_path):
    texto = MALLA_SOLA.replace('izq: "near(x, 0)"', 'izq: "near(x, 0)"\n      mal: "sqrt(x - 10) > 0"')
    msg = _un_error(tmp_path, texto)
    assert msg.startswith("mesh.structured.groups['mal']: la expresión 'sqrt(x - 10) > 0' "
                          "no se puede evaluar en x = "), msg


# ---------------------------------------------------------------------------
# Fallido ≠ no declarado; acumulación con el lugar
# ---------------------------------------------------------------------------

SECCION = """
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
materials:
  - {id: 1, type: ManderConcrete1D, fc: 30.0e6, eps_c: 0.002, E: 30.0e9, eps_cu: 0.004,
     confinement: {fc0: 30.0e6}}
  - {id: 2, type: Elastic1D, E: 2.0e11}
sections:
  - id: 7
    type: FiberSection
    patches:
      - {shape: rectangle, material: 1, y: [-0.25, 0.25], z: [-0.15, 0.15], ny: 10, nz: 1}
elements:
  - {id: 1, type: Frame2DEuler, nodes: [1, 2], section: 7}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
solver: {type: LinearSolver}
output: {log_level: ERROR}
"""


def test_un_material_invalido_no_hace_fallar_en_cadena_a_la_seccion_que_lo_usa(tmp_path):
    """El material inválido sale con su lugar y la sección que lo usa no
    añade un falso «no está declarado». Un error que sólo ve el constructor
    (una combinación de parámetros): los escalares inválidos los rechaza el
    lector antes de construir (paso 3b)."""
    with pytest.raises(YamlValidationError) as exc:
        YamlParser(str(_escribir(tmp_path, SECCION))).parse()
    errores = exc.value.errors
    assert len(errores) == 1, errores
    assert errores[0].startswith("materials[0] (id=1): ManderConcrete1D: con 'confinement' no "
                                 "se declaran"), errores


def test_una_senal_sin_su_error_es_un_fallo_de_solidum_no_un_silencio(tmp_path, monkeypatch):
    """Si el resolutor emitiera la señal sin que el error del objeto fallido
    esté en la lista, la sección desaparecería del modelo sin aviso: la
    barrera lo convierte en un ``RuntimeError`` (revisión del diff, H1)."""
    def resolutor_roto(self):
        def resolve(registry, ident, context):
            self._failed_references.append(context)
            raise FailedReference(context)
        return resolve
    monkeypatch.setattr(YamlParser, "_resolver", resolutor_roto)
    texto = SECCION.replace(
        "fc: 30.0e6, eps_c: 0.002, E: 30.0e9, eps_cu: 0.004,\n     confinement: {fc0: 30.0e6}}",
        "fc: 30.0e6, eps_c: 0.002, E: 30.0e9, eps_cu: 0.004}")
    with pytest.raises(RuntimeError, match="sin error anotado"):
        YamlParser(str(_escribir(tmp_path, texto))).parse()


def test_una_fabrica_que_no_devuelve_nada_es_un_fallo_de_solidum():
    """``(None, [])`` sólo significa «referencia a un objeto fallido»
    (revisión del diff, H4)."""
    with pytest.raises(RuntimeError, match="no devolvió nada"):
        try_build("lugar", lambda: None)


def test_la_referencia_a_un_objeto_fallido_es_una_senal_que_el_ayudante_calla():
    def fabrica():
        raise FailedReference("x")
    assert try_build("lugar", fabrica) == (None, [])
    assert not issubclass(FailedReference, (ModelInputError, ValueError))


def test_el_ayudante_no_atrapa_un_error_de_programacion():
    def fabrica():
        raise TypeError("fallo de Solidum")
    with pytest.raises(TypeError):
        try_build("lugar", fabrica)


# ---------------------------------------------------------------------------
# Paridad de los cinco caminos
# ---------------------------------------------------------------------------

def _error_del_api(texto_del_lector: str, cls_nombre: str, construir) -> str:
    """El texto del error del constructor llamado por el API con el mismo
    id que el lector (el id del primer elemento que falla)."""
    m = re.search(rf"{cls_nombre}\(id=(\d+)\)", texto_del_lector)
    assert m, texto_del_lector
    with pytest.raises(InvalidParameterError) as exc:
        construir(int(m.group(1)))
    return str(exc.value)


def _un_error(tmp_path, texto) -> str:
    with pytest.raises(YamlValidationError) as exc:
        YamlParser(str(_escribir(tmp_path, texto))).parse()
    assert len(exc.value.errors) == 1, exc.value.errors
    return exc.value.errors[0]


def _nodos(n):
    """``n`` nodos de un elemento recto y no degenerado (2, 3 o 4)."""
    from solidum.core.node import Node
    coords = {2: [[0.0, 0.0], [1.0, 0.0]], 3: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
              4: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}[n]
    return [Node(i + 1, c) for i, c in enumerate(coords)]


def _quad4(eid, material=None, **kw):
    from solidum.elements.solid_2d import Quad4
    from solidum.materials.elastic_2d import Elastic2D
    return Quad4(eid, _nodos(4), material or Elastic2D(E=1.0, nu=0.3), **kw)


# Desde el paso 3b, el lector comprueba los escalares al leer (el plan del
# gancho): la paridad de las mallas se mide con un error que sólo ve el
# constructor, un material de otra dimensión.

def test_paridad_elementos_en_linea(tmp_path):
    msg = _un_error(tmp_path, BASE_SOLIDOS.replace("thickness: 0.1", "thickness: -1.0"))
    assert msg == "elements[0]: " + _error_del_api(
        msg, "Quad4", lambda eid: _quad4(eid, thickness=-1.0))


def test_paridad_malla_estructurada(tmp_path):
    from solidum.materials.elastic import Elastic1D
    msg = _un_error(tmp_path, BASE_BLOQUES.replace("{name: placa, material: 1,",
                                                   "{name: placa, material: 2,"))
    api = _error_del_api(msg, "Quad4", lambda eid: _quad4(eid, Elastic1D(E=1.0)))
    assert msg == f"mesh.structured.blocks[0]: {api} Quedan 16 de 16 elementos sin construir."


@pytest.mark.skipif(not PLACA.is_file(), reason="placa.msh no disponible")
def test_paridad_gmsh(tmp_path):
    from solidum.elements.solid_2d import Tri3
    from solidum.materials.elastic import Elastic1D
    texto = BASE_GMSH.replace("Dominio_Placa: {element: Tri3, material: 1,",
                              "Dominio_Placa: {element: Tri3, material: 2,").replace(
        "  - {id: 1, type: Elastic2D, E: 200.0e9, nu: 0.3}\n",
        "  - {id: 1, type: Elastic2D, E: 200.0e9, nu: 0.3}\n  - {id: 2, type: Elastic1D, E: 1.0}\n")
    msg = _un_error(tmp_path, texto)
    api = _error_del_api(msg, "Tri3", lambda eid: Tri3(eid, _nodos(3), Elastic1D(E=1.0)))
    assert msg.startswith(f"mesh_physical_groups['Dominio_Placa']: {api} Quedan ")
    assert re.search(r"Quedan (\d+) de \1 elementos sin construir\.$", msg), msg


def test_paridad_refuerzo(tmp_path):
    from solidum.elements.truss import Truss2D
    from solidum.materials.elastic import Elastic1D
    texto = BASE_BLOQUES.replace("area: 0.01, material: 2}",
                                 "area: 0.01, material: 2, element_kwargs: {zz: 1}}")
    msg = _un_error(tmp_path, texto)
    api = _error_del_api(msg, "Truss2D", lambda eid: Truss2D(eid, _nodos(2), Elastic1D(E=1.0),
                                                             A=0.01, zz=1))
    assert msg.startswith(f"constraints[0]: EmbeddedReinforcement: {api} Quedan ")


PAR = """
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
interface_materials:
  - {id: 1, type: CohesiveDamageIsotropic, sigma_t0: 1.0, G_f: 0.1, K_e: 1.0e5, softening: linear}
mesh_element: Quad4
mesh:
  structured:
    blocks:
      - {name: a, material: 1, x: {length: 1, n: 2}, y: {length: 1, n: 1}}
      - {name: b, material: 1, x: {length: 1, n: 2}, y: {length: 1, n: 1}, origin: [1.1, 0.0]}
boundary_conditions_by_group:
  - {group_name: a.xmin, ux: 0.0, uy: 0.0}
solver: {type: LinearSolver}
output: {log_level: ERROR}
"""


def test_paridad_interfaces(tmp_path):
    """Lo que llega al constructor de la interfaz: la holgura inicial con
    una ley que no la admite. El lector antepone sólo el lugar a lo que dice
    ``pair_interfaces`` por el API, y eso nombra al elemento."""
    from solidum.mesh.interfaces import pair_interfaces
    con = PAR + "interfaces:\n  - {name: g, pair: [a.xmax, b.xmin], material: 1}\n"
    with pytest.raises(YamlValidationError) as exc:
        YamlParser(str(_escribir(tmp_path, con))).parse()
    sin = YamlParser(str(_escribir(tmp_path, PAR, "sin.yaml")))
    sin.parse()
    law = sin.family_objects["interface_materials"][1]
    with pytest.raises(InvalidParameterError) as api:
        pair_interfaces(sin.domain, "a.xmax", "b.xmin", law, name="g")
    assert exc.value.errors == [f"interfaces[0] (g): {p}" for p in api.value.problems]
    assert all("Interface2D4(id=" in p for p in api.value.problems), api.value.problems
