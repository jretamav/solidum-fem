"""Figuras de los resultados de un modelo YAML (ADR 0039).

Se dibujan a partir de lo que Solidum escribe (ADR 0036 y 0038): los VTK por
instante con su ``.pvd``, el ``<nombre>_final.vtu`` y la historia en CSV. Así
las mismas figuras salen al terminar ``python -m solidum modelo.yaml`` o, sin
volver a calcular, con ``python -m solidum.post modelo.yaml``.

``output.plots`` es una lista de figuras:

- ``{type: mesh}``: la malla sin deformar, con los nodos con grados de
  libertad restringidos, las fuerzas nodales y las cargas a lo largo de las
  barras y los marcos (del archivo de cargas que escribe la salida, ADR 0039
  §8);
- ``{type: deformed, at: [f1, ...], field: Internal_State, scale: auto}``:
  la deformada en los instantes escritos más cercanos a cada factor de carga
  (``final`` para el último), coloreada por un campo del VTK (por celda, o
  ``displacement``: la magnitud del desplazamiento), un panel por instante con
  la misma escala de color;
- ``{type: curve, x: columna, y: columna | [columnas], compare: [otros.yaml]}``:
  columnas de la historia, también de otros modelos (estudios de malla), con
  curvas o bandas externas (``reference``: un ensayo, otra publicación) en
  tinta neutra, y ejes con límites (``xlim``, ``ylim``) o logarítmicos
  (``xscale``, ``yscale``);
- ``{type: diagram, var: M | V | N, at: [final]}``: el diagrama de una fuerza
  interna de barras y marcos 2D (ADR 0044 §5), del archivo de diagramas; el
  flector del lado de la fibra en tracción; ``reference`` superpone valores
  externos a lo largo de los elementos (una solución cerrada) en tinta
  neutra, con la misma escala.

``deformed``, ``curve`` y ``diagram`` admiten ``stage: <etapa>``: la figura
es de la rama de esa etapa (una perturbación con archivos propios
``<modelo>_<etapa>…``, ADR 0048 punto 10), con sus instantes, su historia y
sus diagramas; ``at`` da los factores (o los tiempos) de la rama, que los
escribe aunque ``results.frequency`` no los pida (en una perturbación
estática sólo hay dos, 0 y 1). Con
``compare``, las historias de los otros modelos son las de su etapa del mismo
nombre.

Mallas 2D (sólidos planos y elementos de línea en el plano); las 3D, todavía
no. Colores (guía de visualización del proyecto): curvas con la paleta
categórica en orden fijo; campos positivos con una rampa azul de un solo
tono, campos con signo con la divergente azul–gris–rojo centrada en cero.
"""
from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from solidum.core.element_forces import COMPONENTS_OF_KIND
from solidum.logging import get_logger
from solidum.utils.files import ensure_folder, folder_problem

_log = get_logger("post")

PLOT_TYPES = ("mesh", "deformed", "curve", "diagram")
#: Fuerzas internas que dibuja la figura 'diagram' (ADR 0044 §5): las de los
#: marcos 2D, de la tabla única de las familias.
_DIAGRAM_VARS = COMPONENTS_OF_KIND["frame2d"]
_KEYS = {
    "diagram": {"type", "file", "title", "zoom", "at", "var", "scale", "reference", "stage"},
    "mesh": {"type", "file", "title", "zoom", "markers"},
    "deformed": {"type", "file", "title", "zoom", "at", "field", "field_label", "scale", "limits",
                 "edges", "label_column", "show_undeformed", "stage"},
    "curve": {"type", "file", "title", "x", "y", "compare", "labels", "xlabel", "ylabel",
              "reference", "xlim", "ylim", "xscale", "yscale", "stage"},
}
_REFERENCE_KEYS = {"file", "points", "x", "y", "label", "style", "scale"}
#: Referencia de un diagrama: valores a lo largo de los elementos.
_DIAGRAM_REFERENCE_KEYS = {"file", "points", "value", "position", "label", "style", "scale"}
_POSITIONS = ("s", "xi")
_AXIS_SCALES = ("linear", "log")
_FORMATS = (".png", ".pdf", ".svg")

# Paleta de referencia de la guía de visualización (modo claro, impresión).
_SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
_BLUE_RAMP = ("#f7f9fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
              "#0d366b")
# Con más polígonos que esto, los bordes de los elementos tapan el campo.
_EDGES_AUTO_MAX = 3000
_DIVERGING = ("#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f3b0ad", "#e66767", "#b8302f")
_INK, _INK_2, _GRID = "#0b0b0b", "#52514e", "#d9d8d4"
_EDGE = "#3b3a37"
# Referencias externas de las curvas (ensayos, otras publicaciones): tinta
# neutra, distinguidas por el trazo; las bandas, en gris claro.
_BAND = "#d9d8d4"
_REF_LINESTYLES = ("--", ":", "-.", (0, (5, 1, 1, 1)))
_REF_MARKERS = ("o", "s", "^", "D")
# Celdas sin el campo (p. ej. el acero elástico en un campo de daño).
_NO_FIELD = "#dddcd8"

# Contorno de cada celda VTK de 2D en el orden de sus nodos (vértices y nodos
# intermedios alternados).
_OUTLINE = {
    "triangle": (0, 1, 2), "triangle6": (0, 3, 1, 4, 2, 5),
    "quad": (0, 1, 2, 3), "quad8": (0, 4, 1, 5, 2, 6, 3, 7), "quad9": (0, 4, 1, 5, 2, 6, 3, 7),
}
_LINES = {"line": (0, 1), "line3": (0, 2, 1)}
_CELLS_3D = {"tetra", "tetra10", "hexahedron", "hexahedron20", "hexahedron27", "wedge", "pyramid"}


# ----------------------------------------------------------------------------
# Validación
# ----------------------------------------------------------------------------

def validate_plots_block(plots) -> list[str]:
    """Errores de forma de ``output.plots`` (todos juntos)."""
    if plots is None:
        return []
    if not isinstance(plots, list) or not plots:
        return ["output.plots: se esperaba una lista de figuras ({type: mesh | deformed | curve, ...})."]
    errors = []
    files = set()
    for i, p in enumerate(plots):
        ctx = f"output.plots[{i}]"
        if not isinstance(p, dict) or p.get("type") not in PLOT_TYPES:
            errors.append(f"{ctx}: se esperaba un diccionario con type: {' | '.join(PLOT_TYPES)}.")
            continue
        kind = p["type"]
        extra = set(p) - _KEYS[kind]
        if extra:
            errors.append(f"{ctx}: claves no admitidas {sorted(extra)} en una figura '{kind}'; se "
                          f"admiten {sorted(_KEYS[kind])}.")
        f = p.get("file")
        if f is not None:
            if not isinstance(f, str) or not f:
                errors.append(f"{ctx}.file: se esperaba un nombre de archivo.")
            elif Path(f).suffix and Path(f).suffix.lower() not in _FORMATS:
                errors.append(f"{ctx}.file: formato {Path(f).suffix!r} no admitido; {list(_FORMATS)}.")
            elif f in files:
                errors.append(f"{ctx}.file: {f!r} repetido.")
            if isinstance(f, str):
                files.add(f)
        if "zoom" in p and not _numbers(p["zoom"], 4):
            errors.append(f"{ctx}.zoom: se esperaba [xmin, xmax, ymin, ymax].")
        if "stage" in p and not (isinstance(p["stage"], str) and p["stage"].strip()):
            errors.append(f"{ctx}.stage: se esperaba el nombre de una etapa (la de una "
                          "perturbación, que escribe archivos propios).")
        if kind == "deformed":
            at = p.get("at", ["final"])
            if not isinstance(at, list) or not at or not all(
                    v == "final" or _is_number(v) for v in at):
                errors.append(f"{ctx}.at: se esperaba una lista de factores de carga (o 'final').")
            if p.get("edges", "auto") not in ("auto", True, False):
                errors.append(f"{ctx}.edges: se esperaba 'auto', true o false.")
            sc = p.get("scale", "auto")
            if not (sc == "auto" or (_is_number(sc) and sc >= 0)):
                errors.append(f"{ctx}.scale: se esperaba 'auto' o un número ≥ 0.")
            if "limits" in p and not _numbers(p["limits"], 2):
                errors.append(f"{ctx}.limits: se esperaba [mínimo, máximo].")
            if "field" in p and not isinstance(p["field"], str):
                errors.append(f"{ctx}.field: se esperaba el nombre de un campo.")
        if kind == "diagram":
            if p.get("var") not in _DIAGRAM_VARS:
                errors.append(f"{ctx}.var: se esperaba una fuerza interna de marco 2D "
                              f"{list(_DIAGRAM_VARS)}.")
            at = p.get("at", ["final"])
            if not isinstance(at, list) or not at or not all(
                    v == "final" or _is_number(v) for v in at):
                errors.append(f"{ctx}.at: se esperaba una lista de factores de carga (o 'final').")
            sc = p.get("scale", "auto")
            if not (sc == "auto" or (_is_number(sc) and sc > 0)):
                errors.append(f"{ctx}.scale: se esperaba 'auto' o un número > 0 (longitud del "
                              "dibujo por unidad de la fuerza interna).")
            if "reference" in p:
                errors.extend(_validate_diagram_references(p["reference"], f"{ctx}.reference"))
        if kind == "curve":
            if not isinstance(p.get("x"), str):
                errors.append(f"{ctx}.x: falta la columna del eje x.")
            ys = p.get("y")
            if not (isinstance(ys, str) or (isinstance(ys, list) and ys
                                           and all(isinstance(v, str) for v in ys))):
                errors.append(f"{ctx}.y: se esperaba una columna o una lista de columnas.")
            comp = p.get("compare", [])
            if not isinstance(comp, list) or not all(isinstance(v, str) for v in comp):
                errors.append(f"{ctx}.compare: se esperaba una lista de archivos YAML.")
            labels = p.get("labels")
            if labels is not None and not (isinstance(labels, list)
                                           and all(isinstance(v, str) for v in labels)):
                errors.append(f"{ctx}.labels: se esperaba una lista de nombres.")
            for key in ("xlim", "ylim"):
                if key in p and not (_numbers(p[key], 2) and p[key][0] < p[key][1]):
                    errors.append(f"{ctx}.{key}: se esperaba [mínimo, máximo] con mínimo < máximo.")
            for key in ("xscale", "yscale"):
                if key in p and p[key] not in _AXIS_SCALES:
                    errors.append(f"{ctx}.{key}: se esperaba 'linear' o 'log'.")
            if "reference" in p:
                errors.extend(_validate_references(p["reference"], f"{ctx}.reference"))
    return errors


def figure_stage(spec) -> str | None:
    """Etapa que nombra una figura (``stage``), o ``None``: la de la línea
    principal. El nombre se compara tal cual con el de la etapa
    (``stages[].name``) en todos los sitios: al leer el modelo
    (:func:`plot_stage_errors`), en el escritor de la rama
    (:func:`stage_figures`) y al dibujar (:func:`make_plots`)."""
    stage = spec.get("stage") if isinstance(spec, dict) else None
    return stage if isinstance(stage, str) else None


def stage_figures(plots, stage: str) -> list[dict]:
    """Figuras de ``plots`` que nombran la etapa ``stage``: sus instantes los
    escribe la rama de esa etapa."""
    return [p for p in (plots or []) if figure_stage(p) == stage]


def plot_stage_errors(plots, branches: dict) -> list[str]:
    """Errores, al leer el modelo, de las figuras que nombran una etapa
    (``stage``). ``branches``: ``{nombre de la etapa: es estática}`` de las
    perturbaciones que escriben archivos propios (``branch_stage_kinds``;
    vacío sin etapas). La etapa tiene que ser una de ellas (las demás no
    escriben archivos propios: sus resultados son los de la línea principal);
    la de una figura ``diagram``, una perturbación estática (los diagramas
    sólo se escriben en análisis estáticos), y en una perturbación estática
    ``at`` sólo puede pedir sus dos instantes, 0 y 1."""
    if not isinstance(plots, list):
        return []
    errors = []
    for i, p in enumerate(plots):
        stage = figure_stage(p)
        if stage is None:
            continue
        ctx = f"output.plots[{i}].stage"
        if stage not in branches:
            where = (f"en este modelo, {', '.join(repr(n) for n in branches)}" if branches
                     else "este modelo no tiene ninguna")
            errors.append(f"{ctx}: {stage!r} no es una etapa con archivos propios; los escriben "
                          f"las perturbaciones (un análisis lineal sobre una etapa): {where}. Los "
                          f"resultados de las demás etapas son los de la línea principal (la "
                          f"figura sin 'stage').")
        elif p.get("type") == "diagram" and not branches[stage]:
            errors.append(f"{ctx}: la etapa {stage!r} es en el tiempo; los diagramas de fuerzas "
                          f"internas sólo se escriben en análisis estáticos (en el tiempo "
                          f"faltarían la inercia y el amortiguamiento repartidos sobre el "
                          f"elemento).")
        elif branches[stage] and isinstance(p.get("at"), list):
            other = [v for v in p["at"] if v != "final" and _is_number(v) and v not in (0, 1)]
            if other:
                errors.append(f"output.plots[{i}].at: la perturbación estática {stage!r} tiene "
                              f"dos instantes, 0 (el estado de la etapa que continúa) y 1 (el "
                              f"perturbado); se admiten 0, 1 y 'final', no {other}.")
    return errors


def _validate_references(refs, ctx: str) -> list[str]:
    """Errores de forma de ``reference`` de una curva: datos externos
    (ensayo, otra publicación) que se superponen a la historia."""
    if not isinstance(refs, list) or not refs:
        return [f"{ctx}: se esperaba una lista de curvas o bandas de referencia."]
    errors = []
    for i, r in enumerate(refs):
        c = f"{ctx}[{i}]"
        if not isinstance(r, dict):
            errors.append(f"{c}: se esperaba un diccionario con 'file' (y 'x', 'y') o 'points'.")
            continue
        extra = set(r) - _REFERENCE_KEYS
        if extra:
            errors.append(f"{c}: claves no admitidas {sorted(extra)}; se admiten "
                          f"{sorted(_REFERENCE_KEYS)}.")
        if ("file" in r) == ("points" in r):
            errors.append(f"{c}: declare 'file' (un CSV con encabezado) o 'points', uno de los dos.")
        if "file" in r:
            if not isinstance(r["file"], str) or not r["file"]:
                errors.append(f"{c}.file: se esperaba la ruta de un CSV.")
            if not isinstance(r.get("x"), str):
                errors.append(f"{c}.x: falta la columna del eje x del CSV.")
            y = r.get("y")
            if not (isinstance(y, str) or (isinstance(y, list) and len(y) == 2
                                           and all(isinstance(v, str) for v in y))):
                errors.append(f"{c}.y: se esperaba una columna (curva) o [mínimo, máximo] "
                              "(banda).")
        elif "points" in r:
            pts = r["points"]
            widths = {len(q) for q in pts if isinstance(q, list)} if isinstance(pts, list) else set()
            if not (isinstance(pts, list) and len(pts) >= 2 and len(widths) == 1
                    and widths <= {2, 3}
                    and all(isinstance(q, list) and _numbers(q, len(q)) for q in pts)):
                errors.append(f"{c}.points: se esperaba una lista de [x, y] (curva) o de "
                              "[x, y_min, y_max] (banda), con al menos dos puntos.")
            if "x" in r or "y" in r:
                errors.append(f"{c}: 'x' e 'y' sólo con 'file'.")
        if "style" in r and r["style"] not in ("line", "markers"):
            errors.append(f"{c}.style: se esperaba 'line' o 'markers'.")
        if "scale" in r and not _numbers(r["scale"], 2):
            errors.append(f"{c}.scale: se esperaba [factor x, factor y].")
        if "label" in r and not isinstance(r["label"], str):
            errors.append(f"{c}.label: se esperaba un texto.")
    return errors


def _validate_diagram_references(refs, ctx: str) -> list[str]:
    """Errores de forma de ``reference`` de un diagrama: valores a lo largo de
    los elementos (una solución cerrada, otro programa) que se dibujan con la
    misma escala y del mismo lado que el diagrama."""
    if not isinstance(refs, list) or not refs:
        return [f"{ctx}: se esperaba una lista de referencias ({{file: ...}} o {{points: ...}})."]
    errors = []
    for i, r in enumerate(refs):
        c = f"{ctx}[{i}]"
        if not isinstance(r, dict):
            errors.append(f"{c}: se esperaba un diccionario con 'file' o 'points'.")
            continue
        extra = set(r) - _DIAGRAM_REFERENCE_KEYS
        if extra:
            errors.append(f"{c}: claves no admitidas {sorted(extra)}; se admiten "
                          f"{sorted(_DIAGRAM_REFERENCE_KEYS)}.")
        if ("file" in r) == ("points" in r):
            errors.append(f"{c}: declare 'file' (un CSV con las columnas element, s o xi, y el "
                          "valor) o 'points', uno de los dos.")
        if "file" in r and (not isinstance(r["file"], str) or not r["file"]):
            errors.append(f"{c}.file: se esperaba la ruta de un CSV.")
        if "points" in r:
            pts = r["points"]
            if not (isinstance(pts, list) and pts and all(
                    _numbers(q, 3) and float(q[0]).is_integer() for q in pts)):
                errors.append(f"{c}.points: se esperaba una lista de [elemento, posición, valor].")
            if "value" in r:
                errors.append(f"{c}: 'value' (la columna del valor) sólo con 'file'.")
        if "value" in r and not isinstance(r["value"], str):
            errors.append(f"{c}.value: se esperaba el nombre de la columna del valor.")
        if "position" in r and r["position"] not in _POSITIONS:
            errors.append(f"{c}.position: se esperaba 's' (distancia desde el nodo i, como en "
                          "el archivo de diagramas) o 'xi' (fracción de la longitud).")
        if "style" in r and r["style"] not in ("line", "markers"):
            errors.append(f"{c}.style: se esperaba 'line' o 'markers'.")
        if "scale" in r and not _numbers(r["scale"], 2):
            errors.append(f"{c}.scale: se esperaba [factor de la posición, factor del valor].")
        if "label" in r and not isinstance(r["label"], str):
            errors.append(f"{c}.label: se esperaba un texto.")
    return errors


#: Curvas de una figura 'curve': una por color de la paleta categórica.
MAX_CURVES = len(_SERIES)


def plot_problems(output_config: dict, folder: Path, staged: bool) -> list[str]:
    """Problemas de ``output.plots`` que se deciden con el YAML y sin el
    modelo (ADR 0049, paso 5b; decisión D2: una figura mal declarada es un
    error del archivo, no un ``[ERROR]`` después de calcular). Los comparten
    la lectura y ``solidum-post``. Con la forma ya válida
    (:func:`validate_plots_block`):

    - las columnas de ``curve`` (``x``, ``y``) y ``label_column``, entre las
      de la historia declarada (``step``, ``stage`` con etapas, ``factor`` y
      las de ``history.columns``);
    - ``labels``, uno por curva, y como mucho :data:`MAX_CURVES` curvas;
    - los archivos de ``reference``: existen (relativos a ``folder``, la
      carpeta del YAML), son un CSV numérico y tienen las columnas pedidas;
    - ``deformed``: instantes numéricos en la línea principal con
      ``frequency: last_step`` (sólo se escribe el final) y los
      desplazamientos en ``nodal_results`` si se filtran.

    - la carpeta de ``file``: que se pueda crear (D12 del ADR 0049).

    ``compare`` (los resultados de otras corridas) se comprueba al dibujar
    (D2)."""
    from solidum.utils.output_writer import history_column_names
    plots = output_config.get("plots") or []
    columns = history_column_names(output_config, staged)
    res = output_config.get("results") or {}
    n_vars = res.get("nodal_results")
    freq = res.get("frequency", "last_step")
    problems = []
    for i, p in enumerate(plots):
        ctx = f"output.plots[{i}]"
        kind = p["type"]
        problem = folder_problem(p["file"], folder, f"{ctx}.file") if p.get("file") else None
        if problem:
            problems.append(problem)
        if kind == "curve":
            ys = [p["y"]] if isinstance(p["y"], str) else list(p["y"])
            problems += _column_problems(ctx, {"x": [p["x"]], "y": ys}, columns, "curve")
            n = (1 + len(p.get("compare") or [])) * len(ys)
            problems += _curve_count_problems(ctx, p.get("labels"), n)
            for k, ref in enumerate(p.get("reference") or []):
                if "file" in ref:
                    problems += _reference_file_problems(folder, ref["file"],
                                                         _curve_reference_columns(ref),
                                                         f"{ctx}.reference[{k}]")
        elif kind == "deformed":
            if p.get("label_column"):
                problems += _column_problems(ctx, {"label_column": [p["label_column"]]},
                                             columns, "deformed")
            numeric = [v for v in p.get("at", ["final"]) if v != "final"]
            if numeric and figure_stage(p) is None and freq == "last_step":
                problems.append(f"{ctx}.at: {numeric}: con results.frequency: last_step sólo se "
                                f"escribe el instante final; declare output.results.frequency "
                                f"({{at: [...]}}, {{every: N}} o all_steps) o pida 'final'.")
            if n_vars is not None and "Displacements" not in n_vars:
                problems.append(f"{ctx}: la deformada necesita los desplazamientos, y "
                                f"output.results.nodal_results no tiene 'Displacements'.")
        elif kind == "diagram":
            for k, ref in enumerate(p.get("reference") or []):
                if "file" in ref:
                    problems += _diagram_reference_problems(folder, ref, p["var"],
                                                            f"{ctx}.reference[{k}]")
    return problems


def _diagram_reference_problems(folder: Path, ref: dict, var: str, ctx: str) -> list[str]:
    """El CSV de una referencia de diagrama: existe, tiene ``element``, la
    posición y el valor, alguna fila completa y elementos enteros (las reglas
    de :func:`_diagram_reference_rows`, las del dibujo)."""
    wanted = _diagram_reference_columns(ref, var)
    _, position, col = wanted
    problems = _reference_file_problems(folder, ref["file"], wanted, ctx,
                                        _DIAGRAM_REFERENCE_HINT.format(position=position, col=col))
    if problems:
        return problems
    table, _ = csv_table(_reference_path(folder, ref["file"]))
    _, problem = _diagram_reference_rows(table["element"], table[position], table[col],
                                         ref.get("label", Path(ref["file"]).stem))
    return [] if problem is None else [f"{ctx}.file: {problem}"]


def _reference_path(folder: Path, file: str) -> Path:
    """Ruta de un archivo de referencia: relativa a la carpeta del YAML."""
    path = Path(file)
    return path if path.is_absolute() else folder / path


def _diagram_reference_rows(el, pos, val, label) -> tuple[tuple | None, str | None]:
    """``((elementos, posiciones, valores), problema)`` de una referencia de
    diagrama: las filas completas (finitas), con números de elemento
    enteros."""
    ok = np.isfinite(el) & np.isfinite(pos) & np.isfinite(val)
    if not np.any(ok):
        return None, f"Referencia {label!r}: ninguna fila con elemento, posición y valor."
    el, pos, val = el[ok], pos[ok], val[ok]
    if np.any(el != np.round(el)):
        return None, (f"Referencia {label!r}: la columna 'element' debe tener números de "
                      f"elemento enteros.")
    return (el, pos, val), None


def _column_problems(ctx: str, keys: dict, columns, kind: str) -> list[str]:
    """Columnas pedidas por una figura que no están en la historia."""
    if columns is None:
        return [f"{ctx}: la figura '{kind}' lee columnas de la historia; declare "
                f"output.history."]
    problems = []
    for key, names in keys.items():
        for c in names:
            if c not in columns:
                problems.append(f"{ctx}.{key}: {c!r} no es una columna de la historia "
                                f"({columns}).")
    return problems


def _reference_file_problems(folder: Path, file: str, wanted: list, ctx: str,
                             hint: str = "") -> list[str]:
    """El CSV de una referencia existe, es numérico y tiene las columnas
    ``wanted``: las mismas reglas que al dibujar (:func:`csv_table`,
    :func:`_missing_columns_problem`)."""
    path = _reference_path(folder, file)
    table, problem = csv_table(path)
    if problem is None:
        problem = _missing_columns_problem(path, table, wanted, hint)
    return [] if problem is None else [f"{ctx}.file: {problem}"]


def _missing_columns_problem(path: Path, table: dict, wanted: list, hint: str = "") -> str | None:
    """Las columnas ``wanted`` que el CSV de una referencia no tiene."""
    missing = [c for c in wanted if c not in table]
    if not missing:
        return None
    return f"{path.name} no tiene las columnas {missing} ({sorted(table)}).{hint}"


def _curve_reference_columns(ref: dict) -> list:
    """Columnas del CSV de una referencia de ``curve``: ``x`` y la ``y`` de la
    curva (o las dos de la banda)."""
    return [ref["x"], *([ref["y"]] if isinstance(ref["y"], str) else ref["y"])]


def _diagram_reference_columns(ref: dict, var: str) -> list:
    """Columnas del CSV de una referencia de ``diagram``: ``element``, la
    posición y el valor."""
    return ["element", ref.get("position", "s"), ref.get("value", var)]


_DIAGRAM_REFERENCE_HINT = (" Una referencia de diagrama lleva 'element', la posición "
                           "('{position}') y el valor ('{col}').")


def _curve_count_problems(ctx: str, labels, n: int) -> list[str]:
    """Un nombre de ``labels`` por curva y como mucho :data:`MAX_CURVES`
    curvas (una por color de la paleta). La regla de la lectura y del
    dibujo."""
    problems = []
    if labels is not None and len(labels) != n:
        problems.append(f"{ctx}.labels: {len(labels)} nombres para {n} curvas.")
    if n > MAX_CURVES:
        problems.append(f"{ctx}: {n} curvas en una figura; como mucho {MAX_CURVES} "
                        "(divida la figura).")
    return problems


def model_plot_problems(domain, output_config: dict, folder: Path) -> list[str]:
    """Problemas de ``output.plots`` que se deciden con el modelo construido,
    sin calcular (ADR 0049, paso 5b): las mallas 3D (las figuras son 2D), el
    ``field`` de una deformada frente a los campos que escribe el VTK de este
    modelo con los filtros de ``results`` (``written_field_names``, la regla
    del exportador) y la figura ``diagram``: estructura en el plano, la fuerza
    interna ``var`` en los elementos que dan sus fuerzas a lo largo y, en sus
    referencias, los elementos y las posiciones."""
    from solidum.utils.vtk_exporter import cell_type_for, written_field_names
    plots = output_config.get("plots") or []
    if not plots:
        return []
    res = output_config.get("results") or {}
    exported = [e for e in domain.elements.values()
                if getattr(e, "VTK_EXPORT", True) is not False and cell_type_for(e) is not None]
    solid_3d = any(cell_type_for(e) in _CELLS_3D for e in exported)
    nodal, cell = written_field_names(domain, res.get("nodal_results"), res.get("element_results"))
    fields = {"displacement", *nodal, *cell}
    along = [e for e in domain.elements.values()
             if type(e).INTERNAL_FORCE_NAMES and getattr(e, "INTERNAL_FORCES_ALONG", False)]
    problems = []
    for i, p in enumerate(plots):
        ctx = f"output.plots[{i}]"
        kind = p["type"]
        if kind in ("mesh", "deformed") and solid_3d:
            problems.append(f"{ctx}: las figuras de mallas 3D todavía no están disponibles (use "
                            f"los VTK).")
            continue
        if kind == "deformed" and p.get("field") and p["field"] not in fields:
            problems.append(f"{ctx}.field: {p['field']!r} no es un campo del VTK de este "
                            f"modelo; hay {sorted(fields)}.")
        if kind == "diagram":
            if any(len(n.coordinates) > 2 and float(n.coordinates[2]) != 0.0
                   for e in along for n in e.nodes[:2]):
                problems.append(f"{ctx}: la figura 'diagram' es 2D; en 3D use el archivo de "
                                f"diagramas.")
                continue
            present = sorted({c for e in along for c in type(e).INTERNAL_FORCE_NAMES})
            if p["var"] not in present:
                problems.append(
                    f"{ctx}.var: los elementos de este modelo no dan {p['var']!r} a lo largo del "
                    f"elemento; dan {present}." if present else
                    f"{ctx}.var: este modelo no tiene barras ni marcos que den sus fuerzas "
                    f"internas a lo largo del elemento.")
            by_id = {e.id: e for e in along}
            for k, ref in enumerate(p.get("reference") or []):
                rows = _diagram_reference_points(folder, ref, p["var"])
                if rows is None:
                    continue
                key = "points" if "points" in ref else "file"
                missing = sorted({int(e) for e in rows[0]} - set(by_id))
                if missing:
                    problems.append(f"{ctx}.reference[{k}].{key}: los elementos {missing[:10]} "
                                    f"no están en el archivo de diagramas.")
                    continue
                problems += _reference_position_problems(ref, rows, by_id,
                                                         f"{ctx}.reference[{k}].{key}")
    return problems


def _diagram_reference_points(folder: Path, ref: dict, var: str):
    """``(elementos, posiciones, valores)`` de una referencia de diagrama, con
    las posiciones escaladas (``scale``), o ``None`` si su archivo ya tiene
    otro problema (lo dice :func:`plot_problems`)."""
    sp = ref.get("scale", [1.0, 1.0])[0]
    if "points" in ref:
        data = np.asarray(ref["points"], dtype=float)
        rows, _ = _diagram_reference_rows(data[:, 0], data[:, 1], data[:, 2], "")
    else:
        table, problem = csv_table(_reference_path(folder, ref["file"]))
        position, col = ref.get("position", "s"), ref.get("value", var)
        if problem is not None or any(c not in table for c in ("element", position, col)):
            return None
        rows, _ = _diagram_reference_rows(table["element"], table[position], table[col], "")
    return None if rows is None else (rows[0], sp * rows[1], rows[2])


def _reference_position_problems(ref: dict, rows, by_id: dict, ctx: str) -> list[str]:
    """Las posiciones de una referencia de diagrama dentro de su elemento, con
    la tolerancia del dibujo: la fracción ``xi`` entre 0 y 1; la distancia
    ``s`` entre 0 y la longitud del elemento. En un elemento de cinemática no
    lineal las estaciones miden la cuerda deformada (``s = ξ·l``): su ``s`` se
    comprueba al dibujar."""
    from solidum.utils.element_selection import pad3
    position = ref.get("position", "s")
    problems = []
    for eid in sorted({int(e) for e in rows[0]}):
        el = by_id[eid]
        if position == "s" and getattr(el, "GEOMETRICALLY_NONLINEAR", False):
            continue
        if position == "xi":
            span = 1.0
        else:
            a, b = (np.asarray(pad3(n.coordinates), dtype=float) for n in el.nodes[:2])
            span = float(np.linalg.norm(b - a))
        pos = rows[1][rows[0] == eid]
        tol = 1e-9 * max(abs(span), 1.0)
        if np.any(pos < -tol) or np.any(pos > span + tol):
            problems.append(f"{ctx}: elemento {eid}, posiciones fuera del elemento ({position} "
                            f"entre 0 y {span:.6g}).")
    return problems


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _numbers(v, n) -> bool:
    return isinstance(v, list) and len(v) == n and all(_is_number(x) for x in v)


# ----------------------------------------------------------------------------
# Lectura de la salida de Solidum
# ----------------------------------------------------------------------------

class ResultFiles:
    """Archivos de resultados de un modelo: ``<carpeta>/<nombre>*``; con
    ``stage``, los de la rama de esa etapa (:meth:`branch`)."""

    def __init__(self, base_dir, base_name, history_file=None):
        self.base_dir = Path(base_dir)
        self.base_name = base_name
        # ``output.history.file`` tal como lo declara el YAML (sin el sufijo
        # de una rama): de él sale la historia de cada rama.
        self.history_file = history_file
        self.stage = None
        self.history_path = self.base_dir / (history_file or f"{base_name}_historia.csv")

    def branch(self, stage: str) -> "ResultFiles":
        """Archivos de la rama de la etapa ``stage`` (ADR 0048 punto 10):
        ``<nombre>_<etapa>*``, con los nombres que da el escritor de la rama
        (``branch_file_name``, ``branch_history_file``)."""
        from solidum.utils.output_writer import branch_file_name, branch_history_file
        name = branch_file_name(stage)
        if not name:
            raise ValueError(f"La etapa {stage!r} no tiene un nombre válido para sus archivos.")
        out = ResultFiles(self.base_dir, f"{self.base_name}_{name}",
                          None if self.history_file is None
                          else branch_history_file(self.history_file, name))
        out.history_file = self.history_file
        out.stage = stage
        return out

    @classmethod
    def of_yaml(cls, yaml_path) -> "ResultFiles":
        """Los archivos de resultados de un modelo YAML, con el mismo lector
        que ``solidum`` (``read_yaml_file``; ADR 0049, punto 10): un archivo
        que no existe o que no es un YAML válido es un dato inválido."""
        from solidum.utils.yaml_parser import read_yaml_file
        yaml_path = Path(yaml_path)
        data = read_yaml_file(yaml_path)
        out = data.get("output") if isinstance(data, dict) else None
        out = out if isinstance(out, dict) else {}
        hist = out.get("history") if isinstance(out.get("history"), dict) else {}
        name = out.get("file_name") if isinstance(out.get("file_name"), str) else None
        file = hist.get("file") if isinstance(hist.get("file"), str) else None
        return cls(yaml_path.parent, name or yaml_path.stem, file)

    def instants(self) -> list[tuple[float, Path]]:
        """``[(factor, archivo)]`` de los VTK por instante, según el ``.pvd``."""
        pvd = self.base_dir / f"{self.base_name}.pvd"
        if not pvd.is_file():
            return []
        root = ET.parse(pvd).getroot()
        return [(float(ds.get("timestep")), self.base_dir / ds.get("file"))
                for ds in root.iter("DataSet")]

    def final(self) -> Path:
        return self.base_dir / f"{self.base_name}_final.vtu"

    def history(self) -> dict[str, np.ndarray]:
        if not self.history_path.is_file():
            raise FileNotFoundError(f"No existe la historia {self.history_path}: declare "
                                    "output.history y resuelva el modelo.")
        with open(self.history_path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        # Celda vacía = «no aplica» (la reacción de un apoyo que una etapa
        # posterior impone, ADR 0036): NaN, un hueco en la curva.
        data = (np.array([[float(c) if c.strip() else np.nan for c in r] for r in rows[1:]],
                         dtype=float)
                if len(rows) > 1 else np.zeros((0, len(rows[0]))))
        return {name: data[:, k] for k, name in enumerate(rows[0])}


def _read_vtu(path: Path):
    from solidum.utils.files import read_mesh_file
    from solidum.utils.vtk_exporter import ensure_meshio_cells
    ensure_meshio_cells()       # celdas de Solidum que meshio no sabe leer (Interface2D6)
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path}: resuelva el modelo con write_output.")
    m = read_mesh_file(path, what="el archivo de resultados")
    kinds = {b.type for b in m.cells}
    if kinds & _CELLS_3D:
        raise ValueError(f"{path.name}: las figuras de mallas 3D todavía no están disponibles "
                         "(use los VTK).")
    return m


def _polygons(m, U=None, scale=0.0):
    """Polígonos de las celdas 2D, segmentos de las de línea y, por bloque, a
    cuál pertenece cada uno (para los campos por celda)."""
    pts = np.asarray(m.points[:, :2], dtype=float)
    if U is not None:
        pts = pts + scale * U[:, :2]
    polys, poly_src, segs, seg_src = [], [], [], []
    for b, block in enumerate(m.cells):
        if block.type in _OUTLINE:
            order = list(_OUTLINE[block.type])
            polys.extend(pts[block.data[:, order]])
            poly_src.extend((b, k) for k in range(len(block.data)))
        elif block.type in _LINES:
            segs.extend(pts[block.data[:, list(_LINES[block.type])]])
            seg_src.extend((b, k) for k in range(len(block.data)))
    return pts, polys, poly_src, segs, seg_src


def _cell_values(m, field: str, src) -> np.ndarray:
    if field == "displacement":
        mag = np.linalg.norm(np.asarray(m.point_data["Displacements"], dtype=float), axis=1)
        return np.array([mag[m.cells[b].data[k]].mean() for b, k in src])
    if field in m.cell_data:
        return np.array([float(m.cell_data[field][b][k]) for b, k in src])
    if field in m.point_data:
        v = np.asarray(m.point_data[field], dtype=float)
        v = np.linalg.norm(v, axis=1) if v.ndim == 2 else v
        return np.array([v[m.cells[b].data[k]].mean() for b, k in src])
    avail = sorted(set(m.cell_data) | set(m.point_data) | {"displacement"})
    raise ValueError(f"Campo {field!r} inexistente en el VTK; disponibles: {avail}.")


# ----------------------------------------------------------------------------
# Dibujo
# ----------------------------------------------------------------------------

def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise ImportError("Las figuras necesitan matplotlib (pip install matplotlib, o el grupo "
                          "opcional 'plot' de solidum).") from exc
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": _INK_2, "axes.labelcolor": _INK, "xtick.color": _INK_2,
        "ytick.color": _INK_2, "axes.titlesize": 9, "axes.titlecolor": _INK,
        "figure.dpi": 100, "savefig.dpi": 200, "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def _frame(ax, pts, zoom):
    ax.set_aspect("equal")
    if zoom:
        ax.set_xlim(zoom[0], zoom[1])
        ax.set_ylim(zoom[2], zoom[3])
    else:
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = 0.03 * float(np.max(hi - lo))
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.tick_params(length=2)


def _panel_size(pts, zoom, n_panels=1, width=7.0):
    if zoom:
        w, h = zoom[1] - zoom[0], zoom[3] - zoom[2]
    else:
        span = pts.max(axis=0) - pts.min(axis=0)
        w, h = float(span[0]) or 1.0, float(span[1]) or 1.0
    panel = float(np.clip(width * h / w, 1.1, 6.0)) + 0.5
    return width, min(panel * n_panels, 11.0)


def _output_path(files: ResultFiles, spec: dict, index: int) -> Path:
    name = spec.get("file") or f"{files.base_name}_{spec['type']}_{index + 1}"
    p = Path(name)
    if not p.suffix:
        p = p.with_suffix(".png")
    return p if p.is_absolute() else files.base_dir / p


def _read_loads(files: ResultFiles):
    """Cargas del archivo ``<nombre>_cargas.csv`` (ADR 0039 §8): ``(nodos,
    líneas)`` con ``nodos = (posiciones (n, 2), fuerzas (n, 2))`` y ``líneas =
    {elemento: (ξ (m,), posiciones (m, 2), carga (m, 2))}`` en sus estaciones,
    o ``None`` si el archivo no existe (resultados escritos antes) o es
    anterior al VTK final: lo escribió otra corrida (la salida sólo lo
    reescribe cuando el YAML pide una figura ``mesh``) y sus cargas pueden no
    ser las de los resultados."""
    path = files.base_dir / f"{files.base_name}_cargas.csv"
    if not path.is_file():
        return None
    final = files.final()
    if final.is_file() and path.stat().st_mtime < final.stat().st_mtime:
        _log.warning(f"{path.name} es anterior a {final.name} (de otra corrida): la figura "
                     "'mesh' dibuja la fuerza nodal del VTK. Resuelva de nuevo el modelo con la "
                     "figura 'mesh' para dibujar las cargas de línea.")
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    nodal = [r for r in rows if r["kind"] == "node"]
    P = np.array([[float(r["x"]), float(r["y"])] for r in nodal]).reshape(-1, 2)
    F = np.array([[float(r["Fx"]), float(r["Fy"])] for r in nodal]).reshape(-1, 2)
    lines: dict = {}
    for r in rows:
        if r["kind"] == "line":
            lines.setdefault(int(r["id"]), []).append(
                (float(r["xi"]), float(r["x"]), float(r["y"]), float(r["qx"]), float(r["qy"])))
    out = {}
    for eid, items in lines.items():
        a = np.array(sorted(items))
        out[eid] = (a[:, 0], a[:, 1:3], a[:, 3:5])
    return (P, F), out


def _draw_line_loads(ax, loads: dict, size: float, color: str):
    """Cargas a lo largo de los elementos de línea: flechas que llegan al
    elemento desde el lado de donde viene la carga y la envolvente por sus
    colas. La mayor carga mide el 7 % del tamaño del modelo. Devuelve los
    puntos dibujados (para el encuadre) y los rótulos del valor máximo de
    cada elemento, ``(valor, punto, dirección hacia afuera)``, que se ponen
    con :func:`_place_labels` una vez fijado el encuadre."""
    qmax = max((float(np.max(np.linalg.norm(q, axis=1))) for _, _, q in loads.values()),
               default=0.0)
    if qmax <= 0.0:
        return np.zeros((0, 2)), []
    length = 0.07 * size / qmax
    drawn, tails_all, heads_all = [], [], []
    labels = []
    for xs, P, q in loads.values():
        mag = np.linalg.norm(q, axis=1)
        if not np.any(mag > 1e-12 * qmax):
            continue
        env = P - length * q
        ax.plot(env[:, 0], env[:, 1], color=color, lw=0.9, zorder=3.5)
        drawn.append(env)
        L_e = float(np.linalg.norm(P[-1] - P[0]))
        n = max(2, int(round(L_e / (size / 24.0))) + 1)
        s = np.linspace(0.0, 1.0, n)
        Pk = np.column_stack([np.interp(s, xs, P[:, c]) for c in range(2)])
        qk = np.column_stack([np.interp(s, xs, q[:, c]) for c in range(2)])
        keep = np.linalg.norm(qk, axis=1) > 1e-12 * qmax
        tails_all.append(Pk[keep] - length * qk[keep])
        heads_all.append(Pk[keep])
        # El rótulo, en la estación de la carga máxima más cercana al centro
        # (la carga uniforme se rotula a la mitad del elemento, lejos de los
        # nudos).
        top = np.where(mag >= (1.0 - 1e-9) * mag.max())[0]
        k = int(top[np.argmin(np.abs(xs[top] - 0.5))])
        labels.append((float(mag[k]), env[k], -q[k] / mag[k]))
    if tails_all:
        T, H = np.vstack(tails_all), np.vstack(heads_all)
        d = H - T
        ax.quiver(T[:, 0], T[:, 1], d[:, 0], d[:, 1], angles="xy", scale_units="xy", scale=1.0,
                  color=color, width=0.0025, headwidth=4.5, headlength=5.0, zorder=3.5)
    return (np.vstack(drawn) if drawn else np.zeros((0, 2))), labels


def _place_labels(ax, labels, size: float) -> None:
    """Rótulos ``(valor, punto, dirección hacia afuera)`` de mayor a menor:
    el texto sale del punto hacia afuera (no cruza el elemento); se omite un
    rótulo que tocaría a otro ya puesto o que repite el mismo texto a menos
    del 30 % del tamaño del modelo."""
    if not labels:
        return
    ax.apply_aspect()             # encuadre definitivo antes de medir los textos
    renderer = ax.figure.canvas.get_renderer()
    boxes, placed = [], []
    for v, q, o in sorted(labels, key=lambda e: -e[0]):
        text = _fmt(v)
        if any(t == text and np.linalg.norm(q - p) < 0.3 * size for t, p in placed):
            continue
        ann = _outward_annotation(ax, text, q, o, fontsize=7)
        box = ann.get_window_extent(renderer)
        if any(box.overlaps(b) for b in boxes):
            ann.remove()
            continue
        boxes.append(box)
        placed.append((text, q))


def _include_texts(ax, zoom) -> None:
    """Amplía el encuadre para que quepan los rótulos (sin ``zoom``, que lo
    fija el usuario): un rótulo que sale hacia afuera de un elemento del
    borde quedaría fuera de los ejes, encima de sus números."""
    if zoom or not ax.texts:
        return
    renderer = ax.figure.canvas.get_renderer()
    for _ in range(2):    # al ampliar cambia la escala; dos pasadas bastan
        ax.apply_aspect()
        inv = ax.transData.inverted()
        corners = np.vstack([inv.transform(t.get_window_extent(renderer).get_points())
                             for t in ax.texts])
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        if lo[0] >= x0 and hi[0] <= x1 and lo[1] >= y0 and hi[1] <= y1:
            return
        pad = 0.01 * max(x1 - x0, y1 - y0)
        ax.set_xlim(min(x0, lo[0] - pad), max(x1, hi[0] + pad))
        ax.set_ylim(min(y0, lo[1] - pad), max(y1, hi[1] + pad))


def _fit_texts(ax, zoom) -> None:
    """Encuadre definitivo de los rótulos: :func:`_include_texts` y, como
    ampliar el encuadre achica la escala y acerca rótulos vecinos (que se
    colocaron sin encimarse con la escala anterior), una última pasada quita
    los que hayan quedado encimados, conservando los primeros, que son los de
    mayor valor. Medido: en el flector de la viga continua de doce elementos,
    «10500» y «750.0» pasaban de 0.96 a 0.21 píxeles de separación y en el CI
    de Linux se encimaban (2026-11-28). Quitar un rótulo no cambia el
    encuadre."""
    _include_texts(ax, zoom)
    if not ax.texts:
        return
    ax.apply_aspect()
    renderer = ax.figure.canvas.get_renderer()
    kept = []
    for t in list(ax.texts):
        box = t.get_window_extent(renderer)
        if any(box.overlaps(b) for b in kept):
            t.remove()
            continue
        kept.append(box)


def _outward_annotation(ax, text: str, point, outward, fontsize=7):
    """Rótulo en ``point`` que se extiende en la dirección ``outward`` (en
    datos; los ejes tienen la misma escala en x y en y): así no cruza el
    elemento del que sale."""
    o = np.asarray(outward, dtype=float)
    n = float(np.linalg.norm(o))
    o = o / n if n > 0.0 else np.array([0.0, 1.0])
    ha = "left" if o[0] > 0.38 else ("right" if o[0] < -0.38 else "center")
    va = "bottom" if o[1] > 0.38 else ("top" if o[1] < -0.38 else "center")
    return ax.annotate(text, point, fontsize=fontsize, color=_INK, ha=ha, va=va,
                       xytext=(3.0 * o[0], 3.0 * o[1]), textcoords="offset points")


def plot_mesh(files: ResultFiles, spec: dict, out: Path) -> Path:
    plt = _pyplot()
    from matplotlib.collections import LineCollection, PolyCollection
    pre = files.base_dir / f"{files.base_name}_pre_proceso.vtu"
    final = _read_vtu(files.final())
    m = _read_vtu(pre) if pre.is_file() else final
    pts, polys, _, segs, _ = _polygons(m)
    fig, ax = plt.subplots(figsize=_panel_size(pts, spec.get("zoom")))
    if polys:
        ax.add_collection(PolyCollection(polys, facecolors="#f6f5f2", edgecolors=_EDGE,
                                         linewidths=0.3))
    if segs:
        ax.add_collection(LineCollection(segs, colors=_SERIES[0], linewidths=1.5))
    extent = [pts]
    if spec.get("markers", True):
        handles = []
        sup = np.asarray(final.point_data.get("Supports", np.zeros((len(pts), 3))),
                         dtype=float)[:, :2] != 0.0
        u_fin = np.asarray(final.point_data.get("Displacements", np.zeros((len(pts), 3))),
                           dtype=float)[:, :2]
        # Un grado de libertad restringido que se movió tiene desplazamiento impuesto.
        imposed = np.any(sup & (u_fin != 0.0), axis=1)
        fixed = np.where(np.any(sup, axis=1) & ~imposed)[0]
        if fixed.size:
            handles.append(ax.scatter(pts[fixed, 0], pts[fixed, 1], marker="^", s=36,
                                      color=_INK_2, zorder=3, label="apoyos"))
        moved = np.where(imposed)[0]
        if moved.size:
            handles.append(ax.scatter(pts[moved, 0], pts[moved, 1], marker="v", s=40,
                                      color=_SERIES[1], zorder=3,
                                      label="desplazamiento impuesto"))
        size = float(np.max(pts.max(axis=0) - pts.min(axis=0))) or 1.0
        loads = _read_loads(files)
        if loads is None:
            # Resultados escritos sin el archivo de cargas: la fuerza nodal
            # aplicada del VTK, que incluye las equivalentes de las cargas
            # repartidas.
            P = pts
            F = np.asarray(m.point_data.get("External_Forces", np.zeros((len(pts), 3))),
                           dtype=float)[:, :2]
            lines = {}
        else:
            (P, F), lines = loads
        loaded = np.where(np.linalg.norm(F, axis=1) > 0.0)[0]
        if loaded.size:
            d = F[loaded] / np.max(np.linalg.norm(F[loaded], axis=1)) * 0.06 * size
            ax.quiver(P[loaded, 0] - d[:, 0], P[loaded, 1] - d[:, 1], d[:, 0], d[:, 1],
                      angles="xy", scale_units="xy", scale=1.0, color=_SERIES[1], width=0.004,
                      zorder=4)
            extent.append(P[loaded] - d)
            handles.append(plt.Line2D([], [], color=_SERIES[1], lw=2, label="fuerzas nodales"))
        drawn, labels = _draw_line_loads(ax, lines, size, _SERIES[2])
        if len(drawn):
            extent.append(drawn)
            handles.append(plt.Line2D([], [], color=_SERIES[2], lw=1.2, label="cargas de línea"))
        if handles:
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                       ncol=len(handles), frameon=False)
    else:
        labels, size = [], 1.0
    _frame(ax, np.vstack(extent), spec.get("zoom"))
    _place_labels(ax, labels, size)
    _fit_texts(ax, spec.get("zoom"))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    n_el = sum(len(b.data) for b in m.cells if b.type in _OUTLINE or b.type in _LINES)
    ax.set_title(spec.get("title") or f"Malla: {n_el} elementos, {len(pts)} nodos")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _instant_files(files: ResultFiles, at) -> list[tuple[str, float | None, Path]]:
    inst = files.instants()
    out = []
    for f in at:
        if f == "final":
            out.append(("final", None, files.final()))
            continue
        if not inst:
            raise ValueError("No hay VTK por instante: declare output.results.frequency "
                             "({at: [...]}, {every: N} o all_steps).")
        k = int(np.argmin([abs(fac - float(f)) for fac, _ in inst]))
        out.append((f, inst[k][0], inst[k][1]))
    return out


def _geometrically_nonlinear(mesh) -> bool:
    """El VTK tiene elementos de cinemática no lineal (campo por celda que
    escribe el exportador; los archivos anteriores no lo tienen: no)."""
    from solidum.utils.vtk_exporter import GEOMETRICALLY_NONLINEAR_FIELD
    blocks = (getattr(mesh, "cell_data", None) or {}).get(GEOMETRICALLY_NONLINEAR_FIELD) or []
    return any(np.any(np.asarray(b) > 0.5) for b in blocks)


def deformed_scale(meshes, sc) -> float:
    """Factor de la deformada: ``sc`` si es un número; con ``"auto"``, la
    escala real si algún VTK tiene elementos de cinemática no lineal
    (decisión del usuario del 2026-11-30, spec Quad4TL Q7: amplificar
    dibujaría un giro como un estiramiento y encoger escondería la
    deformada); si no, el mayor desplazamiento dibujado mide el 5 % del
    tamaño del modelo."""
    if sc != "auto":
        return float(sc)
    if any(_geometrically_nonlinear(m) for m in meshes):
        return 1.0
    ref = np.asarray(meshes[0].points[:, :2], dtype=float)
    size = float(np.max(ref.max(axis=0) - ref.min(axis=0)))
    umax = max(float(np.max(np.linalg.norm(np.asarray(m.point_data["Displacements"])[:, :2], axis=1)))
               for m in meshes)
    return 0.05 * size / umax if umax > 0 else 1.0


def plot_deformed(files: ResultFiles, spec: dict, out: Path, ctx: str = "deformed") -> Path:
    plt = _pyplot()
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
    chosen = _instant_files(files, spec.get("at", ["final"]))
    meshes = [_read_vtu(p) for _, _, p in chosen]
    field = spec.get("field")
    # Escala común (deformed_scale).
    ref = np.asarray(meshes[0].points[:, :2], dtype=float)
    scale = deformed_scale(meshes, spec.get("scale", "auto"))
    geo = [_polygons(m, np.asarray(m.point_data["Displacements"], dtype=float), scale) for m in meshes]
    values = None
    norm, cmap = None, None
    if field:
        values = [_cell_values(m, field, g[2] + g[4]) for m, g in zip(meshes, geo)]
        allv = np.concatenate(values)
        lo, hi = spec.get("limits") or [float(np.nanmin(allv)), float(np.nanmax(allv))]
        if lo < 0.0 < hi:
            cmap = LinearSegmentedColormap.from_list("div", _DIVERGING)
            norm = TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi)
        else:
            cmap = LinearSegmentedColormap.from_list("seq", _BLUE_RAMP)
            norm = Normalize(vmin=lo, vmax=hi if hi > lo else lo + 1.0)
        # Celdas cuyo material no tiene el campo (NaN en el VTK): gris claro.
        cmap = cmap.with_extremes(bad=_NO_FIELD)
    hist = None
    col = spec.get("label_column")
    if col:
        hist = files.history()
        problems = _column_problems(ctx, {"label_column": [col]}, list(hist), "deformed")
        if problems:
            raise ValueError(problems[0])
    zoom = spec.get("zoom")
    w, h = _panel_size(ref, zoom, n_panels=len(chosen))
    fig, axes = plt.subplots(len(chosen), 1, figsize=(w, h), squeeze=False)
    edges = spec.get("edges", "auto")
    if edges == "auto":
        edges = max(len(g[1]) for g in geo) <= _EDGES_AUTO_MAX
    mappable = None
    for ax, (req, fac, path), m, g, k in zip(axes[:, 0], chosen, meshes, geo, range(len(chosen))):
        pts, polys, poly_src, segs, seg_src = g
        frame_pts = pts
        if spec.get("show_undeformed", False):
            und = _polygons(m)
            if und[1]:
                ax.add_collection(PolyCollection(und[1], facecolors="none", edgecolors=_GRID,
                                                 linewidths=0.4))
            if und[3]:
                # Barras y marcos: la configuración inicial en tinta neutra
                # discontinua (una línea gris claro no se ve sobre el blanco).
                ax.add_collection(LineCollection(und[3], colors=_INK_2, linewidths=0.8,
                                                 linestyles="--"))
            frame_pts = np.vstack([pts, und[0]])
        if polys:
            pc = PolyCollection(polys, edgecolors=_EDGE if edges else "face",
                                linewidths=0.2 if edges else 0.0)
            if values is not None:
                pc.set_array(values[k][:len(polys)])
                pc.set_cmap(cmap)
                pc.set_norm(norm)
                mappable = pc
            else:
                pc.set_facecolor("#e3eefb")
            ax.add_collection(pc)
        if segs:
            if values is not None:
                # Borde oscuro debajo, como el de los polígonos: los valores
                # bajos de la rampa son casi blancos y no se verían.
                ax.add_collection(LineCollection(segs, colors=_EDGE, linewidths=3.0))
            # Sin color fijo cuando se colorea por el campo: un color dado al
            # crear la colección no se sustituye por el del mapa.
            lc = LineCollection(segs, linewidths=2.0 if values is not None else 1.5)
            if values is not None:
                lc.set_array(values[k][len(polys):])
                lc.set_cmap(cmap)
                lc.set_norm(norm)
                mappable = mappable or lc
            else:
                lc.set_color(_SERIES[0])
            ax.add_collection(lc)
        _frame(ax, frame_pts, zoom)
        if req == "final":
            label = "final"
        else:
            label = f"factor {fac:.4g}"
        if hist is not None:
            step = _step_of(path)
            if step is None:
                row = len(hist["step"]) - 1
            else:
                rows = np.where(hist["step"] == step)[0]
                row = int(rows[0]) if rows.size else None
            if row is not None and row >= 0:
                label = f"{col} = {hist[col][row]:.4g}"
        ax.set_title(label, loc="left")
    if mappable is not None:
        cb = fig.colorbar(mappable, ax=list(axes[:, 0]), shrink=0.9, pad=0.02)
        cb.set_label(spec.get("field_label") or field)
        cb.outline.set_visible(False)
    fig.suptitle(spec.get("title") or (f"Deformada × {scale:.3g}"
                                       + (f", {spec.get('field_label') or field}" if field else "")
                                       + _stage_suffix(files)),
                 color=_INK, fontsize=10)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _stage_suffix(files: ResultFiles) -> str:
    """Rótulo de la etapa en el título por omisión de una figura de una rama."""
    return "" if files.stage is None else f", etapa {files.stage}"


def _step_of(path: Path):
    tail = path.stem.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None


def plot_curve(files: ResultFiles, spec: dict, out: Path, ctx: str = "curve") -> Path:
    plt = _pyplot()
    x = spec["x"]
    ys = [spec["y"]] if isinstance(spec["y"], str) else list(spec["y"])
    runs = [(files.base_name, files)]
    for other in spec.get("compare", []):
        path = Path(other)
        if not path.is_absolute():
            path = files.base_dir / path
        run = ResultFiles.of_yaml(path)
        runs.append((path.stem, run if files.stage is None else run.branch(files.stage)))
    series = [(name, run, y) for name, run in runs for y in ys]
    labels = spec.get("labels")
    problems = _curve_count_problems(ctx, labels, len(series))
    if problems:
        raise ValueError(problems[0])
    refs = [_reference_data(files, r, i) for i, r in enumerate(spec.get("reference") or [])]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    # Referencias externas debajo y en tinta neutra: la paleta queda para las
    # curvas de Solidum.
    n_lines = 0
    for r in refs:
        if r["band"]:
            ax.fill_between(r["x"], r["y"][0], r["y"][1], color=_BAND, alpha=0.75, lw=0.0,
                            zorder=1, label=r["label"])
            continue
        ls = _REF_LINESTYLES[n_lines % len(_REF_LINESTYLES)]
        mk = _REF_MARKERS[n_lines % len(_REF_MARKERS)]
        n_lines += 1
        if r["style"] == "markers":
            ax.plot(r["x"], r["y"], ls="none", marker=mk, ms=4, mfc="none", color=_INK_2,
                    mew=0.9, zorder=1.5, label=r["label"])
        else:
            ax.plot(r["x"], r["y"], ls=ls, color=_INK_2, lw=1.1, zorder=1.5, label=r["label"])
    for k, (name, run, y) in enumerate(series):
        h = run.history()
        for c in (x, y):
            if c not in h:
                raise ValueError(f"{run.history_path.name}: no tiene la columna {c!r} "
                                 f"({sorted(h)}).")
        label = labels[k] if labels else (name if len(ys) == 1 else
                                          (y if len(runs) == 1 else f"{name}: {y}"))
        ax.plot(h[x], h[y], color=_SERIES[k], lw=1.6, label=label, zorder=2)
    ax.set_xlabel(spec.get("xlabel") or x)
    ax.set_ylabel(spec.get("ylabel") or (ys[0] if len(ys) == 1 else ""))
    ax.set_xscale(spec.get("xscale", "linear"))
    ax.set_yscale(spec.get("yscale", "linear"))
    if spec.get("xlim"):
        ax.set_xlim(*spec["xlim"])
    if spec.get("ylim"):
        ax.set_ylim(*spec["ylim"])
    ax.grid(True, color=_GRID, lw=0.6)
    ax.set_axisbelow(True)
    if len(series) + len(refs) > 1:
        ax.legend(frameon=False)
    if spec.get("title"):
        ax.set_title(spec["title"])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _reference_data(files: ResultFiles, ref: dict, index: int) -> dict:
    """Datos de una referencia externa de ``curve``: ``{x, y, band, label,
    style}``, con ``y`` un arreglo (curva) o el par ``(mínimo, máximo)``
    (banda), ya escalados con ``scale: [sx, sy]``."""
    sx, sy = ref.get("scale", [1.0, 1.0])
    if "points" in ref:
        data = np.asarray(ref["points"], dtype=float)
        x, cols = data[:, 0], [data[:, k] for k in range(1, data.shape[1])]
        default = f"referencia {index + 1}"
    else:
        path = _reference_path(files.base_dir, ref["file"])
        table = _read_csv_columns(path)
        wanted = _curve_reference_columns(ref)
        problem = _missing_columns_problem(path, table, wanted)
        if problem is not None:
            raise ValueError(problem)
        x, cols = table[wanted[0]], [table[c] for c in wanted[1:]]
        default = path.stem
    band = len(cols) == 2
    y = (sy * cols[0], sy * cols[1]) if band else sy * cols[0]
    return {"x": sx * x, "y": y, "band": band, "label": ref.get("label", default),
            "style": ref.get("style", "line")}


def _read_csv_columns(path: Path) -> dict[str, np.ndarray]:
    """Columnas numéricas de un CSV con encabezado (:func:`csv_table`); un
    archivo que no existe o que no es un CSV numérico, la excepción de
    siempre del dibujo."""
    table, problem = csv_table(path)
    if problem is not None:
        if not path.is_file():
            raise FileNotFoundError(problem)
        raise ValueError(problem)
    return table


def csv_table(path: Path) -> tuple[dict[str, np.ndarray] | None, str | None]:
    """``(columnas, problema)`` de un CSV con encabezado (separador ``,``,
    ``;`` o tabulador): las columnas numéricas, con una celda vacía como
    ``NaN`` (hueco en la curva). La regla única de la lectura (las referencias
    de las figuras, al leer el modelo) y del dibujo."""
    if not path.is_file():
        return None, f"No existe el archivo de referencia {path}."
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            text = f.read()
    except UnicodeDecodeError:
        return None, f"{path.name}: no está en UTF-8."
    try:
        dialect = csv.Sniffer().sniff(text.splitlines()[0] if text else "", delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = [r for r in csv.reader(text.splitlines(), dialect) if any(c.strip() for c in r)]
    if len(rows) < 3:
        return None, f"{path.name}: se esperaba un encabezado y al menos dos filas de datos."
    header = [h.strip() for h in rows[0]]
    values = np.full((len(rows) - 1, len(header)), np.nan)
    for i, row in enumerate(rows[1:]):
        for j, cell in enumerate(row[:len(header)]):
            cell = cell.strip()
            if not cell:
                continue
            try:
                values[i, j] = float(cell)
            except ValueError:  # captura: conversión de una celda del CSV de referencia
                return None, (f"{path.name}, línea {i + 2}, columna {header[j]!r}: "
                              f"{cell!r} no es un número.")
    return {name: values[:, j] for j, name in enumerate(header)}, None


def _diagram_file(files: ResultFiles, at) -> tuple[str, Path]:
    """Archivo de diagramas del instante ``at`` (``final`` o el factor más
    cercano del índice que escribe la salida)."""
    if at == "final":
        return "final", files.base_dir / f"{files.base_name}_diagramas_final.csv"
    index = files.base_dir / f"{files.base_name}_diagramas_indice.csv"
    if not index.is_file():
        raise FileNotFoundError(f"No existe {index.name}: resuelva el modelo con write_output.")
    with open(index, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    factors = np.array([float(r[0]) for r in rows])
    k = int(np.argmin(np.abs(factors - float(at))))
    return f"factor {factors[k]:.4g}", files.base_dir / rows[k][1]


def _read_diagrams(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"No existe {path.name}: declare output.results.diagrams o una "
                                "figura 'diagram' y resuelva el modelo con write_output.")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    out = {name: [] for name in head}
    for r in rows[1:]:
        for name, v in zip(head, r):
            out[name].append(float(v) if v.strip() else np.nan)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def _fmt(v: float) -> str:
    """Número legible con unas 4 cifras significativas, sin notación
    exponencial entre 1e-3 y 1e9."""
    a = abs(v)
    if a == 0.0 or not (1e-3 <= a < 1e9):
        return f"{v:.4g}"
    digits = max(0, 3 - int(np.floor(np.log10(a))))
    return f"{v:.{digits}f}"


def _drawing_normal(t: np.ndarray, var: str) -> np.ndarray:
    """Dirección en que se dibuja el valor positivo de ``var`` sobre un
    elemento de eje ``t`` (``i → j``). Flector: hacia la fibra en tracción,
    ``−y'`` (``M > 0`` tracciona ``y' < 0``; decisión del usuario del
    2026-11-27, Q1 de la spec Frame2DEuler): no depende de la numeración,
    porque al permutar los nodos cambian a la vez el signo de ``M`` y ``y'``.
    ``N`` y ``V``: hacia ``+y'`` de unos ejes de dibujo con ``x'`` hacia
    ``+x`` (o hacia ``+y`` en una barra vertical), los mismos en todas las
    barras sin importar la numeración."""
    y = np.array([-t[1], t[0]])
    if var == "M":
        return -y
    flip = t[0] < -1e-9 or (abs(t[0]) <= 1e-9 and t[1] < 0.0)
    return -y if flip else y


def _diagram_reference_data(files: ResultFiles, ref: dict, index: int, var: str) -> dict:
    """Datos de una referencia de ``diagram``: ``{items, position, label,
    style}`` con ``items = {elemento: (posiciones, valores)}`` ordenados a lo
    largo del elemento y ya escalados con ``scale: [factor de la posición,
    factor del valor]``. Una fila con una celda vacía es un hueco."""
    sp, sv = ref.get("scale", [1.0, 1.0])
    position = ref.get("position", "s")
    if "points" in ref:
        data = np.asarray(ref["points"], dtype=float)
        el, pos, val = data[:, 0], data[:, 1], data[:, 2]
        default = f"referencia {index + 1}"
    else:
        path = _reference_path(files.base_dir, ref["file"])
        table = _read_csv_columns(path)
        wanted = _diagram_reference_columns(ref, var)
        col = wanted[2]
        problem = _missing_columns_problem(path, table, wanted, _DIAGRAM_REFERENCE_HINT.format(
            position=position, col=col))
        if problem is not None:
            raise ValueError(problem)
        el, pos, val = table["element"], table[position], table[col]
        default = path.stem
    rows, problem = _diagram_reference_rows(el, pos, val, ref.get("label", default))
    if problem is not None:
        raise ValueError(problem)
    el, pos, val = rows
    items = {}
    for e in np.unique(el):
        sel = el == e
        order = np.argsort(pos[sel], kind="stable")
        items[int(e)] = (sp * pos[sel][order], sv * val[sel][order])
    return {"items": items, "position": position, "label": ref.get("label", default),
            "style": ref.get("style", "line")}


def _diagram_reference_curves(ref: dict, d: dict, var: str, scale: float) -> list[np.ndarray]:
    """Puntos dibujados ``(m, 2)`` de cada elemento de una referencia de
    diagrama: la posición a lo largo del elemento se lleva a la geometría con
    las estaciones del archivo de diagramas (``s`` o ``xi`` frente a ``x``,
    ``y``) y el valor, con la escala y la dirección del diagrama."""
    curves = []
    for eid, (pos, val) in ref["items"].items():
        sel = d["element"] == eid
        if not np.any(sel):
            raise ValueError(f"Referencia {ref['label']!r}: el elemento {eid} no está en el archivo "
                             "de diagramas.")
        key = d[ref["position"]][sel]
        x, y = d["x"][sel], d["y"][sel]
        span = float(key[-1] - key[0])
        tol = 1e-9 * max(abs(span), 1.0)
        if np.any(pos < key[0] - tol) or np.any(pos > key[-1] + tol):
            raise ValueError(f"Referencia {ref['label']!r}, elemento {eid}: posiciones fuera del "
                             f"elemento ({ref['position']} entre {key[0]:.6g} y {key[-1]:.6g}).")
        P = np.column_stack([np.interp(pos, key, x), np.interp(pos, key, y)])
        t = np.array([x[-1] - x[0], y[-1] - y[0]])
        t = t / np.linalg.norm(t)
        curves.append(P + scale * val[:, None] * _drawing_normal(t, var)[None, :])
    return curves


def plot_diagram(files: ResultFiles, spec: dict, out: Path) -> Path:
    """Diagrama de una fuerza interna sobre la estructura sin deformar (ADR
    0044 §5): un panel por instante, cada elemento con su diagrama
    perpendicular al eje y los extremos rotulados."""
    plt = _pyplot()
    from matplotlib.collections import LineCollection, PolyCollection
    var = spec["var"]
    panels = [(label, _read_diagrams(path))
              for label, path in (_diagram_file(files, a) for a in spec.get("at", ["final"]))]
    _, first = panels[0]
    if np.any(np.abs(first["z"]) > 0.0):
        raise ValueError("La figura 'diagram' es 2D; en 3D use el archivo de diagramas.")
    if var not in first:
        raise ValueError(f"El archivo de diagramas no tiene {var!r}; tiene "
                         f"{[c for c in first if c not in ('element', 's', 'xi', 'x', 'y', 'z')]}.")
    pts = np.column_stack([first["x"], first["y"]])
    size = float(np.max(pts.max(axis=0) - pts.min(axis=0))) or 1.0
    peak = max(float(np.nanmax(np.abs(d[var]))) if np.any(np.isfinite(d[var])) else 0.0
               for _, d in panels)
    sc = spec.get("scale", "auto")
    scale = (0.12 * size / peak if peak > 0 else 0.0) if sc == "auto" else float(sc)
    refs = [_diagram_reference_data(files, r, i, var)
            for i, r in enumerate(spec.get("reference") or [])]
    width, height = _panel_size(pts, spec.get("zoom"), len(panels))
    fig, axes = plt.subplots(len(panels), 1, figsize=(width, height), squeeze=False)
    for ax, (label, d) in zip(axes[:, 0], panels):
        segs, fills, drawn = [], [], [pts]
        extremes = []
        for eid in np.unique(d["element"]):
            sel = d["element"] == eid
            P = np.column_stack([d["x"][sel], d["y"][sel]])
            v = d[var][sel]
            segs.append([P[0], P[-1]])
            if not np.all(np.isfinite(v)):
                continue
            t = P[-1] - P[0]
            t = t / np.linalg.norm(t)
            normal = _drawing_normal(t, var)
            Q = P + scale * v[:, None] * normal[None, :]
            fills.append(np.vstack([P, Q[::-1]]))
            drawn.append(Q)
            # Candidatos a rótulo: los extremos del elemento y sus extremos
            # interiores (máximos o mínimos locales del valor, p. ej. el
            # flector donde el cortante se anula), aunque su valor absoluto no
            # supere al de los extremos: el máximo del claro de una viga
            # continua es menor que el flector del apoyo, y en una columna con
            # viento el extremo puede ser el menor valor absoluto del tramo.
            # La tolerancia descarta el redondeo de un valor constante (N, o V
            # sin carga).
            tol = 1e-6 * float(np.max(np.abs(v)))
            keep = [0, len(v) - 1] + [
                m for m in range(1, len(v) - 1)
                if (v[m] - v[m - 1]) * (v[m] - v[m + 1]) > 0.0
                and max(abs(v[m] - v[m - 1]), abs(v[m] - v[m + 1])) > tol]
            # Hacia afuera: del eje al diagrama, para que el rótulo no cruce la
            # barra; en los extremos, además hacia el interior del elemento,
            # para que no cruce la barra que llega al mismo nudo.
            inward = {0: t, len(v) - 1: -t}
            extremes.extend((v[m], Q[m], np.sign(v[m]) * normal + inward.get(m, 0.0 * t))
                            for m in keep)
        ax.add_collection(PolyCollection(fills, facecolors=_BLUE_RAMP[2], edgecolors=_SERIES[0],
                                         linewidths=0.8, alpha=0.85))
        ax.add_collection(LineCollection(segs, colors=_INK, linewidths=1.6))
        handles = []
        for k, r in enumerate(refs):
            for curve in _diagram_reference_curves(r, d, var, scale):
                drawn.append(curve)
                if r["style"] == "markers":
                    line, = ax.plot(curve[:, 0], curve[:, 1], ls="none",
                                    marker=_REF_MARKERS[k % len(_REF_MARKERS)], ms=3.5,
                                    mfc="none", mew=0.9, color=_INK_2, zorder=3)
                else:
                    line, = ax.plot(curve[:, 0], curve[:, 1],
                                    ls=_REF_LINESTYLES[k % len(_REF_LINESTYLES)], lw=1.1,
                                    color=_INK_2, zorder=3)
            line.set_label(r["label"])
            handles.append(line)
        _frame(ax, np.vstack(drawn), spec.get("zoom"))
        if handles and ax is axes[0, 0]:
            import matplotlib.patches as mpatches
            solid = mpatches.Patch(facecolor=_BLUE_RAMP[2], edgecolor=_SERIES[0], label="Solidum")
            fig.legend(handles=[solid, *handles], loc="upper center", bbox_to_anchor=(0.5, 0.0),
                       ncol=len(handles) + 1, frameon=False)
        # Rótulos: el valor en los extremos de cada elemento y en sus extremos
        # interiores, de mayor a menor, sin encimarse (un rótulo que tocaría a
        # uno ya puesto se omite: una vez por lugar, como un diagrama a mano);
        # con muchos elementos, sólo los tres mayores en lugares distintos. El
        # flector, sin signo (el lado del dibujo es la fibra en tracción y su
        # signo depende de la numeración); N y V, con su signo. Cada rótulo
        # sale del diagrama hacia afuera: no cruza la barra. El mismo valor en
        # el mismo punto (el de dos elementos colineales en su nudo común) se
        # rotula una vez.
        ax.apply_aspect()
        renderer = fig.canvas.get_renderer()
        many = len(extremes) > 60
        order = np.argsort([-abs(e[0]) for e in extremes], kind="stable")
        placed, boxes, texts = [], [], []
        for k in order:
            v, q, o = extremes[k]
            if abs(v) <= 1e-9 * peak or (many and len(placed) == 3):
                continue
            if many and any(np.linalg.norm(q - p) < 0.08 * size for p in placed):
                continue
            text = _fmt(abs(v) if var == "M" else v)
            if any(t == text and np.linalg.norm(q - p) <= 1e-6 * size
                   for t, p in zip(texts, placed)):
                continue
            ann = _outward_annotation(ax, text, q, o, fontsize=7 if not many else 8)
            box = ann.get_window_extent(renderer)
            if any(box.overlaps(b) for b in boxes):
                ann.remove()
                continue
            placed.append(q)
            texts.append(text)
            boxes.append(box)
        _fit_texts(ax, spec.get("zoom"))
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        side = " (del lado de la fibra en tracción)" if var == "M" else ""
        ax.set_title(spec.get("title") or f"{var}{side}, {label}{_stage_suffix(files)}")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


_DRAW = {"mesh": plot_mesh, "deformed": plot_deformed, "curve": plot_curve,
         "diagram": plot_diagram}


def make_plots(files: ResultFiles, plots: list, skip_missing: bool = False) -> list[Path]:
    """Dibuja las figuras de ``plots`` (``output.plots``) con los resultados de
    ``files``; devuelve las rutas escritas. Con ``skip_missing`` (el cierre de
    un análisis detenido al escribir sus resultados; ADR 0049, punto 12, paso
    6a-ii), una figura cuyo archivo de resultados no se escribió se omite con
    un aviso en vez de detener las demás."""
    written = []
    for i, spec in enumerate(plots or []):
        out = _output_path(files, spec, i)
        ensure_folder(out.parent)
        # Una figura que nombra una etapa lee los archivos de su rama; el
        # archivo de la figura sigue el nombre del modelo.
        stage = figure_stage(spec)
        source = files if stage is None else files.branch(stage)
        draw = _DRAW[spec["type"]]
        try:
            written.append(draw(source, spec, out, f"output.plots[{i}]")
                           if spec["type"] in ("curve", "deformed") else draw(source, spec, out))
        except FileNotFoundError as exc:  # captura: el cierre de un análisis detenido al escribir: la figura sin su archivo se omite (las demás se dibujan)
            if not skip_missing:
                raise
            _log.warning(f"output.plots[{i}] no se dibuja: su archivo de resultados no se "
                         f"escribió ({exc}).")
            continue
        _log.info(f"Figura escrita: {out}")
    return written
