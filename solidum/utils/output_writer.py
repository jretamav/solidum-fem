"""Escritura de los resultados declarados en el bloque ``output`` del YAML (ADR 0036).

:class:`OutputWriter` se engancha al ``step_callback`` del análisis y escribe,
junto al YAML:

- el modelo sin deformar (``pre_process.export``): ``<nombre>_pre_proceso.vtu``;
- los resultados por paso en VTK según ``results.frequency``:
  ``"last_step"`` (por omisión, sólo el final), ``"all_steps"``,
  ``{every: N}`` (cada N pasos) o ``{at: [f1, f2, ...]}`` (el primer paso
  convergido con factor de carga, o tiempo, ≥ cada valor); con más de un
  paso, un ``<nombre>.pvd`` para ParaView; siempre ``<nombre>_final.vtu``;
- la **historia** (``history``): un CSV con una fila por paso convergido,
  ``step``, ``factor`` y las columnas declaradas (desplazamiento medio, mínimo
  o máximo de un nodo, grupo físico o coordenada; reacción sumada de un grupo
  de apoyos o de desplazamiento impuesto; energías; esfuerzo, deformación,
  variable interna o fuerza interna de un elemento o de un conjunto de
  elementos; salto o tracción locales de una interfaz, ``var: jump |
  traction`` con ``component: n | s | s1 | s2`` (``n1``, ``n2`` en la
  adherencia 3D), y los elementos de una interfaz por su nombre,
  ``interface: <nombre>``, ADR 0043 §7). Se escribe fila a fila, así que un
  análisis interrumpido conserva lo calculado;
- la salida en texto estilo FEAP (``text_export``);
- las figuras de ``plots`` (ADR 0039), dibujadas al terminar con los archivos
  anteriores (:mod:`solidum.post`).

La reacción de un paso es ``F_int(U) − F`` en los grados de libertad
prescritos (sin restricciones multipunto de apoyo), la del ADR 0004 §3, con
``F`` la carga aplicada del paso: ``factor·F_ref`` o, en una etapa,
``F_c + λ·F_ref`` (ADR 0026); sólo en los análisis estáticos.

Con etapas (``stages``) la historia lleva además la columna ``stage``, el
número de la etapa (desde 1); ``factor`` es el λ de la etapa, que vuelve a
empezar en 0 en cada una. Las reacciones y las energías se registran si
ninguna etapa es en el tiempo; la reacción de un grado de libertad que en esa
etapa todavía está libre es una celda vacía («no aplica»).

Energías (análisis estáticos, también por etapas; ADR 0038). En equilibrio, la fuerza
que el exterior (cargas y apoyos) ejerce sobre la estructura es
``F_int(U)``, así que:

- trabajo externo ``W_n = W_{n−1} + ½ (F_int,n + F_int,n−1)·(U_n − U_{n−1})``
  (regla del trapecio entre pasos convergidos; incluye el trabajo de los
  desplazamientos impuestos);
- energía elástica (almacenada) ``E_n = Σ_e E_e``: ``½ u_e·f_e`` en cada
  elemento, la que se recupera descargando hasta el origen, válida si sus
  materiales descargan por la secante (elásticos y de daño:
  ``SECANT_UNLOADING``) y no hay esfuerzos iniciales; los elementos que
  conocen su energía almacenada la entregan (``Element.stored_energy``: las
  interfaces, ``Σ_g m_g·ψ_g`` de su ley, que cubre la fricción y la holgura
  inicial, ADR 0043 §5; los geométricamente no lineales, ``½·q·v`` en sus
  propios ejes, porque ``½ u_e·f_e`` cuenta su movimiento de cuerpo rígido,
  ADR 0038, enmienda del 2026-11-29). Sin esos elementos,
  ``E_n = ½ U_n·F_int,n``;
- energía disipada ``D_n = W_n − E_n``. Con la regla del trapecio, un paso
  que cruza un cambio brusco de rigidez (una interfaz que se cierra o empieza
  a deslizar dentro del paso) añade a ``W`` un error que aparece como
  disipación y baja con el tamaño del paso.

Las magnitudes de elemento se leen del estado confirmado del paso (el mismo
que el análisis usó), sin volver a evaluar el material; la deformación, de
``B·u``.
"""
from __future__ import annotations

import copy
import csv
import dataclasses
from pathlib import Path

import numpy as np

from solidum.core.element_forces import COMPONENTS_OF_KIND, ElementForces
from solidum.core.errors import InvalidParameterError, ModelInputError
from solidum.core.interface_material import all_component_names
from solidum.core.load_vector import is_follower_load
from solidum.core.nonfinite import NonFiniteOutputError, written_places
from solidum.core.point_quantity import (
    JUMP,
    STRAIN,
    has_solid_point_output,
    has_point_stress_output,
    point_quantity,
)
from solidum.utils.element_selection import pad3, select_elements
from solidum.utils.files import ensure_folder, folder_problem
from solidum.core.element import converts_own_state, defines_nodal_forces
from solidum.logging import get_logger
from solidum.math.batch.postprocess import OutputPlan

_log = get_logger("output")

_FREQ_WORDS = ("last_step", "all_steps")
_REDUCE = {"mean": np.mean, "min": np.min, "max": np.max, "sum": np.sum}
_COLUMN_KINDS = ("displacement", "reaction", "energy", "element")
_SELECTORS = ("node", "nodes", "group", "at")
#: Energías de la historia.
ENERGIES = ("external_work", "elastic", "dissipated")
_ELEMENT_SELECTORS = ("id", "ids", "group", "where", "interface")
_ELEMENT_KEYS = {"var", "component", "end", "at", "reduce", *_ELEMENT_SELECTORS}
#: Fuerzas internas de los elementos estructurales 1D (ElementForces), de la
#: tabla única de las familias (``COMPONENTS_OF_KIND``).
FORCE_COMPONENTS = tuple(dict.fromkeys(c for names in COMPONENTS_OF_KIND.values()
                                       for c in names))
_VOIGT = {1: ("xx",), 3: ("xx", "yy", "xy"), 6: ("xx", "yy", "zz", "xy", "yz", "xz")}
_DERIVED = {"stress": ("mises", "max_principal"), "strain": ("max_principal",),
            "pk2_stress": ("mises", "max_principal"), "green_lagrange_strain": ("max_principal",)}
#: Esfuerzos y deformaciones por punto de integración (ADR 0046 punto 5): Cauchy
#: con Almansi en ejes de la configuración deformada, y PK2 con Green-Lagrange
#: en ejes de la referencia. En los sólidos de cinemática lineal, las dos
#: parejas son σ y ε.
STRESS_VARS = ("stress", "pk2_stress")
STRAIN_VARS = ("strain", "green_lagrange_strain")
_POINT_VARS = STRESS_VARS + STRAIN_VARS
#: Magnitudes por punto de los elementos de interfaz (ADR 0043 §7), en ejes locales.
INTERFACE_VARS = ("jump", "traction")
#: Componentes locales de una interfaz: de superficie (n, s / n, s1, s2) o de
#: la adherencia de una barra (n, s / n1, n2, s); de la fuente única de la
#: familia (``solidum.core.interface_material``).
INTERFACE_COMPONENTS = all_component_names()


#: Estaciones uniformes por elemento del archivo de diagramas, por omisión.
DIAGRAM_STATIONS = 11
#: Campos que escribe la salida de texto (``text_export``).
TEXT_NODAL_FIELDS = ("Displacements", "External_Forces")
TEXT_ELEMENT_FIELDS = ("Von_Mises", "Internal_State")
#: Estaciones uniformes por elemento de la carga de línea en el archivo de
#: cargas que dibuja la figura 'mesh' (ADR 0039 §8).
LOAD_STATIONS = 11
#: Una fuerza nodal del archivo de cargas que, al descontar las equivalentes de
#: las cargas de línea, queda por debajo de esta fracción de la suma de los
#: valores absolutos que se restaron es residuo de redondeo de la resta, no una
#: carga: ``(a + b) − b`` deja hasta unos ε·|b| por término.
_LOAD_CANCEL_RTOL = 1e-10
#: Orden de las columnas de fuerzas internas en el archivo de diagramas.
_DIAGRAM_COMPONENTS = FORCE_COMPONENTS
#: Sufijos con que la salida nombra sus archivos tras ``<modelo>_`` (VTK y
#: ``.pvd`` de la nube de puntos, final, cargas, pre-proceso, historia,
#: diagramas, salida de texto): el nombre de una rama no puede empezar por
#: ellos (ADR 0048 punto 10). La regla es **conservadora a propósito**: de
#: verdad sólo chocan ``puntos`` (con la nube de puntos) y, con un
#: ``history.file`` en la raíz del modelo, ``cargas`` y ``diagramas``
#: (revisión del diff de B-ii, hallazgo 9); prohibir todos es más fácil de
#: explicar y no depende de cómo se nombre un archivo nuevo de la salida.
RESERVED_FILE_WORDS = ("puntos", "final", "cargas", "pre_proceso", "historia", "diagramas",
                       "text_export")


@dataclasses.dataclass(frozen=True)
class _StaticBranchBase:
    """Estado base de una rama estática (una perturbación lineal sobre una
    etapa; ADR 0048 punto 10), tomado de su primera fila: ``U``, los
    desplazamientos de la base; ``forces``, las fuerzas de extremo de la
    base; ``samples``, la carga de la base a lo largo de cada elemento;
    ``rotates_axes``, si la base gira los ejes
    (``LinearizationBase.rotates_axes``: los términos geométricos del
    diagrama)."""

    U: np.ndarray
    forces: dict
    samples: dict
    rotates_axes: bool
    #: El campo que da los ejes y las longitudes de los diagramas
    #: (``LinearizationBase.axes_field``): el de la base capturada o, con la
    #: virgen, ``U = 0``, como ``SolveResult.internal_forces_along``.
    U_axes: np.ndarray


#: ``follower_mode`` no recibido (distinto de ``None``, «el análisis no la
#: admite»): con presión seguidora, error interno (revisión del diff del paso
#: 2b, H3).
_MODE_UNSET = object()


def _load_definition(F, n: int):
    """Carga de un análisis tal como la guarda el escritor: ceros si no hay;
    la definición si tiene presión seguidora (``FollowerLoad``, que no es un
    arreglo: se evalúa en cada instante con el modo del análisis, ADR 0047);
    si no, el arreglo de siempre (bit a bit)."""
    if F is None:
        return np.zeros(n)
    if is_follower_load(F):
        return F
    return np.asarray(F, dtype=float)


def _undeformed(F, domain):
    """``F`` sobre la geometría inicial: con presión seguidora, ``f(0)``
    (preproceso y archivo de cargas, revisión del plan del ADR 0047, B3); si
    no, ``F`` tal cual."""
    from solidum.math.follower_pressure import evaluate_load
    if not is_follower_load(F):
        return F
    return evaluate_load(F, np.zeros(domain.total_dofs), domain)


def branch_file_name(stage_name: str) -> str:
    """Nombre de archivo de la rama de la etapa ``stage_name`` (ADR 0048
    punto 10): letras, dígitos, ``-`` y ``_``; cualquier otro tramo de
    caracteres (espacios, barras, puntos) se cambia por ``_``. Vacío si no
    queda ninguna letra ni dígito."""
    import re
    import unicodedata
    name = unicodedata.normalize("NFC", str(stage_name))
    name = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_")
    return name if re.search(r"[^\W_]", name, flags=re.UNICODE) else ""


def branch_history_file(history_file: str, branch: str) -> str:
    """Historia de la rama ``branch`` (nombre de archivo, :func:`branch_file_name`)
    cuando la línea principal declara ``output.history.file``: el mismo
    archivo con el sufijo ``_<rama>`` (``h.csv`` → ``h_<rama>.csv``). La usan el
    escritor de la rama y las figuras que la nombran (``stage``)."""
    stem = Path(history_file)
    return str(stem.with_name(f"{stem.stem}_{branch}{stem.suffix}"))


def branch_name_key(name: str) -> str:
    """Clave con la que se comparan dos nombres de archivo de rama: sin
    distinguir mayúsculas, como el sistema de archivos de Windows (NTFS) y el
    de macOS (revisión del diff de B-ii, hallazgo 1: «Rama» y «rama»
    escribían los mismos archivos y la segunda borraba la primera)."""
    import unicodedata
    return unicodedata.normalize("NFC", name).casefold()


def branch_name_clash(name: str, others) -> str | None:
    """Motivo por el que los archivos ``<modelo>_<name>…`` de una rama
    chocarían con los de la línea principal (``<modelo>_puntos_0001.vtu``,
    ``<modelo>_final.vtu``…) o con los de otra rama ``<modelo>_<otra>…`` de
    ``others``; ``None`` si no chocan. Sin distinguir mayúsculas
    (:func:`branch_name_key`)."""
    key = branch_name_key(name)
    for prefix, owner in [("", "la línea principal"),
                          *((o + "_", f"la etapa {o!r}") for o in others
                            if branch_name_key(o) != key)]:
        if not key.startswith(branch_name_key(prefix)):
            continue
        rest = key[len(branch_name_key(prefix)):]
        word = next((w for w in RESERVED_FILE_WORDS if rest == w or rest.startswith(w + "_")),
                    None)
        if word is not None:
            return (f"el nombre de la etapa da archivos <modelo>_{name}… que chocan con los de "
                    f"{owner} (<modelo>_{prefix}{word}…). Cambie el nombre de la etapa: una "
                    f"perturbación (un análisis lineal sobre una etapa) escribe su salida con él.")
    return None


def branch_output_errors(domain) -> list[str]:
    """Errores, antes de calcular ninguna etapa, de la salida de una
    perturbación (un integrador lineal sobre una etapa no lineal o un
    ``LinearSolver`` sobre una etapa; ADR 0048 puntos 8 y 10) que no puede
    escribirse: la de los elementos con estado propio (``OWN_STATE``), cuya
    linealización sobre la etapa no se puede formar y cuya reevaluación fuera
    de la base es error. Desde el paso C, la salida por punto de los demás
    (sólidos de Lagrangiano total, barras y cables corrotacionales, sondas y
    nube de puntos) es la del modelo linealizado en cada instante. No depende
    del bloque ``output``: es un límite de la escritura, que el despacho
    comprueba al crear el escritor (con ``write_output=False`` el análisis
    corre; ADR 0049, paso 5b)."""
    from solidum.core.element import missing_output_linearization
    errors = []
    elements = list(domain.elements.values())
    own = sorted({type(e).__name__ for e in elements if getattr(type(e), "OWN_STATE", False)})
    if own:
        errors.append(
            f"una perturbación (un análisis lineal sobre una etapa) no puede escribir la salida "
            f"de los elementos con estado propio ({', '.join(own)}): su linealización sobre esa "
            f"etapa no se puede formar, y reevaluarlos fuera del estado de la etapa es error "
            f"(ADR 0048).")
    # Validación temprana (revisión del diff del paso C-i, hallazgo 9): un
    # elemento sin la linealización de su salida por punto fallaría al
    # escribir el primer instante de la rama, después de calcularla.
    faltan = {}
    for e in elements:
        for hook in missing_output_linearization(e):
            faltan.setdefault(type(e).__name__, set()).add(hook)
    for name in sorted(faltan):
        errors.append(
            f"una perturbación (un análisis lineal sobre una etapa) no puede escribir la salida "
            f"por punto de {name}: el elemento no da la linealización de sus medidas sobre esa "
            f"etapa ({', '.join(sorted(faltan[name]))}; ADR 0048, paso C).")
    return errors


def _validate_diagrams(spec) -> list[str]:
    """``output.results.diagrams``: ``true`` o ``{at: [factores] | final,
    stations: n}`` (ADR 0044 §5)."""
    ctx = "output.results.diagrams"
    if isinstance(spec, bool):
        return []
    if not isinstance(spec, dict):
        return [f"{ctx}: se esperaba true o {{at: [factores], stations: n}}."]
    errors = []
    extra = set(spec) - {"at", "stations"}
    if extra:
        errors.append(f"{ctx}: claves no admitidas {sorted(extra)}; se admiten 'at' y 'stations'.")
    at = spec.get("at", ["final"])
    if not isinstance(at, list) or not at or not all(
            v == "final" or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in at):
        errors.append(f"{ctx}.at: se esperaba una lista de factores de carga (o 'final').")
    n = spec.get("stations", DIAGRAM_STATIONS)
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        errors.append(f"{ctx}.stations: se esperaba un entero ≥ 2.")
    return errors


def _validate_text_export(spec: dict) -> list[str]:
    """``output.text_export``: los campos de ``nodal_results`` y
    ``element_results`` son los que escribe la salida de texto (antes, un
    nombre desconocido se ignoraba en silencio)."""
    errors = []
    hints = {"nodal_results": " Las reacciones se registran en la historia (columnas "
                              "'reaction').",
             "element_results": " Los demás campos van al VTK (results.element_results); "
                                "las fuerzas internas de barras y marcos, a la historia o "
                                "al archivo de diagramas."}
    for key, known in (("nodal_results", TEXT_NODAL_FIELDS),
                       ("element_results", TEXT_ELEMENT_FIELDS)):
        names = spec.get(key)
        if names is None:
            continue
        if not (isinstance(names, list) and names and all(isinstance(v, str) for v in names)):
            # Vacía no: la salida de texto la leería como «todos los campos».
            errors.append(f"output.text_export.{key}: se esperaba una lista no vacía de nombres "
                          f"de campos, de {list(known)} (sin la clave, se escriben todos).")
            continue
        unknown = [v for v in names if v not in known]
        if unknown:
            errors.append(f"output.text_export.{key}: campos no admitidos {unknown}; la salida "
                          f"de texto escribe {list(known)}.{hints[key]}")
    for key in ("nodes", "elements"):
        ids = spec.get(key)
        if ids is None or (isinstance(ids, str) and ids.lower() == "all"):
            continue
        if not (isinstance(ids, list) and all(_is_id(v) for v in ids)):
            errors.append(f"output.text_export.{key}: se esperaba 'all' o una lista de ids.")
    return errors


def _is_id(v) -> bool:
    """Un id del archivo: entero, o un número de valor entero (``1.0``)."""
    if isinstance(v, bool):
        return False
    return isinstance(v, int) or (isinstance(v, float) and v.is_integer())


#: Claves de cada bloque de ``output`` (ADR 0049, paso 5b): una clave que no
#: está es un error, como en el resto del archivo (antes se ignoraba: una
#: ``histroy`` o una ``frecuency`` mal escritas no daban la salida pedida).
OUTPUT_KEYS = ("file_name", "log_level", "pre_process", "results", "history", "text_export",
               "plots")
_BLOCK_KEYS = {
    "results": ("frequency", "nodal_results", "element_results", "integration_points",
                "diagrams"),
    "pre_process": ("export",),
    "text_export": ("export", "nodes", "elements", "nodal_results", "element_results"),
}


def _form_problems(output: dict) -> list[str]:
    """Claves admitidas de ``output`` y de sus bloques, y el tipo de cada
    bloque y de los nombres de archivo."""
    errors = []
    extra = [k for k in output if k not in OUTPUT_KEYS]
    if extra:
        errors.append(f"output: claves no admitidas {extra}; se admiten {list(OUTPUT_KEYS)}.")
    for block, keys in _BLOCK_KEYS.items():
        spec = output.get(block)
        if spec is None:
            continue
        if not isinstance(spec, dict):
            errors.append(f"output.{block}: se esperaba un diccionario con {list(keys)}.")
            continue
        extra = [k for k in spec if k not in keys]
        if extra:
            errors.append(f"output.{block}: claves no admitidas {extra}; se admiten {list(keys)}.")
    name = output.get("file_name")
    if name is not None and not (isinstance(name, str) and name.strip()):
        errors.append("output.file_name: se esperaba el nombre base de los archivos (un texto).")
    for block in ("pre_process", "text_export"):
        spec = output.get(block)
        if isinstance(spec, dict) and not isinstance(spec.get("export", False), bool):
            errors.append(f"output.{block}.export: se esperaba true o false.")
    return errors


def validate_output_block(output) -> list[str]:
    """Errores de forma de ``output``: sus claves y las de sus bloques,
    ``results``, ``text_export``, ``history`` y ``plots``."""
    errors = []
    if not isinstance(output, dict):
        return errors
    errors.extend(_form_problems(output))
    res = output.get("results") or {}
    if isinstance(res, dict) and not isinstance(res.get("integration_points", False), bool):
        errors.append("output.results.integration_points: se esperaba true o false.")
    if isinstance(res, dict):
        for key in ("nodal_results", "element_results"):
            names = res.get(key)
            if names is not None and not (isinstance(names, list)
                                          and all(isinstance(v, str) for v in names)):
                errors.append(f"output.results.{key}: se esperaba una lista de nombres de campos.")
    if isinstance(res, dict) and "diagrams" in res:
        errors.extend(_validate_diagrams(res["diagrams"]))
    if isinstance(output.get("text_export"), dict):
        errors.extend(_validate_text_export(output["text_export"]))
    if isinstance(res, dict) and "frequency" in res:
        freq = res["frequency"]
        if isinstance(freq, str):
            if freq not in _FREQ_WORDS:
                errors.append(f"output.results.frequency: {freq!r} no admitido; se admiten "
                              f"{list(_FREQ_WORDS)}, {{every: N}} o {{at: [f1, f2, ...]}}.")
        elif isinstance(freq, dict) and len(freq) == 1 and "every" in freq:
            n = freq["every"]
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                errors.append(f"output.results.frequency.every: se esperaba un entero ≥ 1, no {n!r}.")
        elif isinstance(freq, dict) and len(freq) == 1 and "at" in freq:
            at = freq["at"]
            if not (isinstance(at, list) and at and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) for v in at)):
                errors.append("output.results.frequency.at: se esperaba una lista de números.")
        else:
            errors.append("output.results.frequency: se admite 'last_step', 'all_steps', "
                          "{every: N} o {at: [f1, f2, ...]}.")
    if "plots" in output:
        from solidum.post.plots import validate_plots_block
        errors.extend(validate_plots_block(output["plots"]))
    hist = output.get("history")
    if hist is None:
        return errors
    if not isinstance(hist, dict) or not isinstance(hist.get("columns"), list) or not hist["columns"]:
        errors.append("output.history: se esperaba {columns: [...]} (y opcionalmente 'file').")
        return errors
    unknown = set(hist) - {"columns", "file"}
    if unknown:
        errors.append(f"output.history: claves no admitidas {sorted(unknown)}; se admiten 'columns' y 'file'.")
    if "file" in hist and not (isinstance(hist["file"], str) and hist["file"].strip()):
        errors.append("output.history.file: se esperaba el nombre del archivo CSV (un texto).")
    names = set()
    for i, col in enumerate(hist["columns"]):
        ctx = f"output.history.columns[{i}]"
        if not isinstance(col, dict):
            errors.append(f"{ctx}: se esperaba un diccionario.")
            continue
        name = col.get("name")
        if not isinstance(name, str) or not name or name in HISTORY_FIXED_COLUMNS or name in names:
            errors.append(f"{ctx}.name: se esperaba un nombre único (no 'step', 'stage' ni 'factor').")
        if isinstance(name, str):
            names.add(name)
        kinds = [k for k in _COLUMN_KINDS if k in col]
        if len(kinds) != 1:
            errors.append(f"{ctx}: declare exactamente una magnitud: {list(_COLUMN_KINDS)}.")
            continue
        extra = set(col) - {"name", "scale", kinds[0]} - ({"elements"} if kinds[0] == "energy"
                                                          else set())
        if extra:
            errors.append(f"{ctx}: claves no admitidas {sorted(extra)}.")
        if "scale" in col and (isinstance(col["scale"], bool) or not isinstance(col["scale"], (int, float))):
            errors.append(f"{ctx}.scale: se esperaba un número.")
        if kinds[0] == "energy":
            if col["energy"] not in ENERGIES:
                errors.append(f"{ctx}.energy: {col['energy']!r} no admitida; una de {list(ENERGIES)}.")
            if "elements" in col:
                errors.extend(_validate_zone(col["elements"], f"{ctx}.elements"))
            continue
        if kinds[0] == "element":
            errors.extend(_validate_element_column(col["element"], f"{ctx}.element"))
            continue
        sel = col[kinds[0]]
        if not isinstance(sel, dict):
            errors.append(f"{ctx}.{kinds[0]}: se esperaba un diccionario con 'dof' y uno de {list(_SELECTORS)}.")
            continue
        found = [s for s in _SELECTORS if s in sel]
        if len(found) != 1:
            errors.append(f"{ctx}.{kinds[0]}: declare exactamente uno de {list(_SELECTORS)}.")
        if not isinstance(sel.get("dof"), str):
            errors.append(f"{ctx}.{kinds[0]}.dof: falta el grado de libertad (p. ej. 'uy').")
        allowed = {"dof", "tol", *_SELECTORS} | ({"reduce"} if kinds[0] == "displacement" else set())
        if set(sel) - allowed:
            errors.append(f"{ctx}.{kinds[0]}: claves no admitidas {sorted(set(sel) - allowed)}.")
        if "reduce" in sel and sel["reduce"] not in ("mean", "min", "max"):
            errors.append(f"{ctx}.{kinds[0]}.reduce: se admite 'mean', 'min' o 'max'.")
        errors.extend(_node_selector_form(sel, f"{ctx}.{kinds[0]}"))
    return errors


def _node_selector_form(sel: dict, ctx: str) -> list[str]:
    """Forma del selector de nodos de una columna: ``node`` es un id;
    ``nodes``, una lista no vacía de ids; ``group``, un nombre; ``at``, un
    punto de 2 o 3 números; ``tol``, un número no negativo (0: sólo los nodos
    en el punto exacto)."""
    errors = []
    if "node" in sel and not _is_id(sel["node"]):
        errors.append(f"{ctx}.node: se esperaba el id de un nodo.")
    if "nodes" in sel and not (isinstance(sel["nodes"], list) and sel["nodes"]
                               and all(_is_id(v) for v in sel["nodes"])):
        errors.append(f"{ctx}.nodes: se esperaba una lista de ids de nodos.")
    if "group" in sel and not (isinstance(sel["group"], str) and sel["group"]):
        errors.append(f"{ctx}.group: se esperaba el nombre de un grupo.")
    if "at" in sel and not (isinstance(sel["at"], list) and len(sel["at"]) in (2, 3) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in sel["at"])):
        errors.append(f"{ctx}.at: se esperaba un punto [x, y] o [x, y, z].")
    if "tol" in sel and not (isinstance(sel["tol"], (int, float))
                             and not isinstance(sel["tol"], bool) and sel["tol"] >= 0):
        errors.append(f"{ctx}.tol: se esperaba un número no negativo.")
    return errors


def _validate_zone(sel, ctx: str) -> list[str]:
    """Selector de elementos de una energía por zona: exactamente uno de
    ``id``, ``ids``, ``group`` o ``where``."""
    if not isinstance(sel, dict):
        return [f"{ctx}: se esperaba un diccionario con uno de {list(_ELEMENT_SELECTORS)}."]
    errors = []
    found = [k for k in _ELEMENT_SELECTORS if k in sel]
    if len(found) != 1 or set(sel) - set(_ELEMENT_SELECTORS):
        errors.append(f"{ctx}: declare exactamente uno de {list(_ELEMENT_SELECTORS)}.")
    if "where" in sel:
        from solidum.utils.expressions import ExpressionError, PointExpression
        try:
            PointExpression(sel["where"], predicate=True,
                            functions={"near": lambda a, b, tol=None: True})
        except ExpressionError as exc:
            errors.append(f"{ctx}.where: {exc}")
    return errors


def _validate_element_column(sel, ctx: str) -> list[str]:
    errors = []
    if not isinstance(sel, dict):
        return [f"{ctx}: se esperaba un diccionario con 'var' y, opcionalmente, uno de "
                f"{list(_ELEMENT_SELECTORS)}."]
    if set(sel) - _ELEMENT_KEYS:
        errors.append(f"{ctx}: claves no admitidas {sorted(set(sel) - _ELEMENT_KEYS)}; se admiten "
                      f"{sorted(_ELEMENT_KEYS)}.")
    found = [k for k in _ELEMENT_SELECTORS if k in sel]
    if len(found) > 1:
        errors.append(f"{ctx}: declare como mucho uno de {list(_ELEMENT_SELECTORS)} (sin ninguno, "
                      "todos los elementos).")
    var = sel.get("var")
    if not isinstance(var, str) or not var:
        errors.append(f"{ctx}.var: falta la magnitud ('stress', 'strain', 'pk2_stress', "
                      f"'green_lagrange_strain', 'jump', 'traction', una "
                      f"variable interna como 'damage', o una fuerza interna "
                      f"{list(FORCE_COMPONENTS)}).")
        return errors
    comp = sel.get("component")
    if var in _POINT_VARS:
        valid = sorted({c for cs in _VOIGT.values() for c in cs} | {"zz"} | set(_DERIVED[var]))
        if comp not in valid:
            errors.append(f"{ctx}.component: con var: {var} se requiere uno de {valid}.")
    elif var in INTERFACE_VARS:
        if comp not in INTERFACE_COMPONENTS:
            errors.append(f"{ctx}.component: con var: {var} se requiere una componente local "
                          f"{list(INTERFACE_COMPONENTS)}.")
    elif comp is not None:
        errors.append(f"{ctx}.component: sólo con var: stress, strain, pk2_stress, "
                      f"green_lagrange_strain, jump o traction.")
    if var in FORCE_COMPONENTS:
        if ("end" in sel) == ("at" in sel):
            errors.append(f"{ctx}: con una fuerza interna se requiere el extremo (end: i | j) o "
                          "un punto del elemento (at: fracción de la longitud desde el nodo i, "
                          "entre 0 y 1), uno de los dos.")
        elif "end" in sel and sel["end"] not in ("i", "j"):
            errors.append(f"{ctx}.end: se admite 'i' o 'j'.")
        elif "at" in sel and not (isinstance(sel["at"], (int, float))
                                  and not isinstance(sel["at"], bool) and 0.0 <= sel["at"] <= 1.0):
            errors.append(f"{ctx}.at: se esperaba la fracción de la longitud desde el nodo i, "
                          "un número entre 0 y 1.")
    else:
        for key in ("end", "at"):
            if key in sel:
                errors.append(f"{ctx}.{key}: sólo con una fuerza interna {list(FORCE_COMPONENTS)}.")
    if "reduce" in sel and sel["reduce"] not in ("mean", "min", "max"):
        errors.append(f"{ctx}.reduce: se admite 'mean', 'min' o 'max'.")
    if "where" in sel:
        from solidum.utils.expressions import ExpressionError, PointExpression
        try:
            PointExpression(sel["where"], predicate=True,
                            functions={"near": lambda a, b, tol=None: True})
        except ExpressionError as exc:
            errors.append(f"{ctx}.where: {exc}")
    return errors


# ---------------------------------------------------------------------------
# Comprobaciones de la salida con el modelo (ADR 0049, paso 5b)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class WriterContext:
    """Lo que la salida necesita saber del análisis, además del modelo y del
    bloque ``output`` (ADR 0049, paso 5b). Lo arma, con el plan de etapas y sin
    construir el solver, ``YamlParser.writer_context``; lo usan, con el mismo
    valor, la lectura (:func:`output_problems`, fase vi) y el despacho, que
    crea con él el escritor.

    Attributes
    ----------
    static : bool
        El análisis es estático (con etapas, si ninguna es en el tiempo):
        reacciones, energías y diagramas sólo se definen ahí.
    staged : bool
        Análisis por etapas: la historia lleva la columna ``stage``.
    stage_prescribed : frozenset
        Pares ``(nodo, dof)`` que prescribe alguna etapa (ADR 0026 §7): su
        reacción se admite aunque estén libres en el nivel raíz.
    distributed_loads : bool
        Un análisis que no es estático declara carga distribuida mecánica (en
        el nivel raíz o en alguna etapa): su escritor no la recibe, y las
        fuerzas internas de marco se rechazan (ADR 0036, 0044 §5).
    linearized : bool
        Integrador lineal en el tiempo sin etapas (``FIXED_STIFFNESS``): la
        salida evalúa los elementos con su linealización en cada instante.
    """
    static: bool
    staged: bool = False
    stage_prescribed: frozenset = frozenset()
    distributed_loads: bool = False
    linearized: bool = False

    def writer_kwargs(self) -> dict:
        """Los argumentos de :class:`OutputWriter` que da el contexto."""
        return {"static": self.static, "staged": self.staged,
                "stage_prescribed": set(self.stage_prescribed),
                "distributed_loads": self.distributed_loads, "linearized": self.linearized}


#: Columnas fijas de la historia, antes de las declaradas: ``step``, ``stage``
#: (con etapas) y ``factor``. Una sola lista para el encabezado del CSV, los
#: nombres reservados y las columnas que admiten las figuras.
HISTORY_FIXED_COLUMNS = ("step", "stage", "factor")


def history_column_names(output_config, staged: bool) -> list[str] | None:
    """Columnas del CSV de la historia que declara ``output`` (``None`` sin
    ``history``): ``step``, ``stage`` con etapas, ``factor`` y las declaradas,
    en el orden del encabezado."""
    hist = (output_config or {}).get("history") if isinstance(output_config, dict) else None
    if not isinstance(hist, dict) or not isinstance(hist.get("columns"), list):
        return None
    fixed = [c for c in HISTORY_FIXED_COLUMNS if c != "stage" or staged]
    return fixed + [c["name"] for c in hist["columns"] if isinstance(c, dict)]


def output_problems(domain, output_config, folder, context: WriterContext) -> list[str]:
    """Problemas del bloque ``output`` con el modelo construido, sin calcular
    nada (ADR 0049, paso 5b; decisión D2): la forma
    (:func:`validate_output_block`) y, si es válida, los campos de
    ``nodal_results`` y ``element_results``, los diagramas en un análisis que
    no es estático, cada columna de la historia (sus nodos o elementos, el
    grado de libertad, la reacción, las energías), los ids de
    ``text_export``, las figuras (:func:`solidum.post.plots.plot_problems`) y
    las carpetas de salida que no se podrían crear (D12).
    La llaman la lectura (fase vi) y :class:`OutputWriter` al crearse: los dos
    dicen lo mismo. ``folder`` es la carpeta del YAML (los archivos de
    ``reference`` de las figuras son relativos a ella). Lo que sólo se sabe
    ensamblando (las fuerzas internas en U = 0 de las energías) se comprueba
    al crear el escritor, antes de calcular."""
    cfg = output_config if isinstance(output_config, dict) else {}
    problems = validate_output_block(cfg)
    if problems:
        return problems
    from solidum.post.plots import model_plot_problems, plot_problems
    # Las carpetas que se crearían al escribir (D12): una que no se puede
    # crear sale aquí, con su clave, no al escribir (revisión del diff del
    # paso 6b-iii-a, AB1). Las de las figuras, en plot_problems.
    for where, path in (("output.file_name", cfg.get("file_name")),
                        ("output.history.file", (cfg.get("history") or {}).get("file"))):
        problem = folder_problem(path, folder, where) if path else None
        if problem:
            problems.append(problem)
    problems += _field_problems(domain, cfg.get("results") or {})
    problems += _diagram_problems(cfg, context)
    problems += _history_problems(domain, cfg.get("history"), context)
    problems += _text_export_problems(domain, cfg.get("text_export") or {})
    problems += plot_problems(cfg, Path(folder), context.staged)
    problems += model_plot_problems(domain, cfg, Path(folder))
    return problems


def _field_problems(domain, res: dict) -> list[str]:
    """Un nombre de ``nodal_results`` o ``element_results`` que no es un campo
    del VTK de este modelo (antes, los nodales se comparaban con todos los
    que sabe escribir el exportador, y uno que el modelo no tiene se omitía en
    silencio)."""
    from solidum.utils.vtk_exporter import (
        cell_field_names, nodal_field_names, state_variable_names,
    )
    problems = []
    n_vars = res.get("nodal_results")
    if n_vars is not None:
        known = nodal_field_names(domain)
        unknown = [v for v in n_vars if v not in known]
        if unknown:
            problems.append(f"output.results.nodal_results: campos inexistentes en este modelo "
                            f"{unknown}; se admiten {known}.")
    e_vars = res.get("element_results")
    if e_vars is not None:
        # La lista única de lo que el VTK escribe en este modelo (revisión
        # del arquitecto de H3, hallazgo 1).
        known = cell_field_names(domain)
        _, angles = state_variable_names(list(domain.elements.values()))
        unknown = [v for v in e_vars if v not in known]
        if unknown:
            hint = (f" {sorted(angles & set(unknown))} son ángulos o códigos: no se promedian "
                    f"por celda; se leen en el archivo por puntos de integración "
                    f"(results.integration_points: true)." if angles & set(unknown) else "")
            problems.append(f"output.results.element_results: campos inexistentes en este "
                            f"modelo {unknown}; se admiten {known}.{hint}")
    return problems


def _diagram_problems(cfg: dict, context: WriterContext) -> list[str]:
    """Los diagramas de fuerzas internas (``results.diagrams`` o una figura
    ``diagram`` de la línea principal) sólo se escriben en análisis
    estáticos."""
    if context.static:
        return []
    from solidum.post.plots import figure_stage
    why = ("los diagramas de fuerzas internas sólo se escriben en análisis estáticos (con "
           "etapas, si ninguna es en el tiempo): en el tiempo faltarían la inercia y el "
           "amortiguamiento repartidos sobre el elemento.")
    problems = []
    if (cfg.get("results") or {}).get("diagrams", False):
        problems.append(f"output.results.diagrams: {why}")
    for i, p in enumerate(cfg.get("plots") or []):
        if isinstance(p, dict) and p.get("type") == "diagram" and figure_stage(p) is None:
            problems.append(f"output.plots[{i}]: la figura 'diagram' lee el archivo de "
                            f"diagramas; {why}")
    return problems


def _text_export_problems(domain, spec: dict) -> list[str]:
    """Los ids de ``text_export.nodes`` y ``text_export.elements`` existen
    (antes, uno inexistente se omitía en silencio)."""
    problems = []
    for key, pool, word in (("nodes", domain.nodes, "nodos"),
                            ("elements", domain.elements, "elementos")):
        ids = spec.get(key)
        if not isinstance(ids, list):
            continue
        missing = [i for i in ids if i not in pool]
        if missing:
            problems.append(f"output.text_export.{key}: {word} inexistentes {missing[:10]}.")
    return problems


def _history_problems(domain, hist, context: WriterContext) -> list[str]:
    """Problemas de cada columna de la historia con el modelo."""
    if not hist:
        return []
    problems = []
    for i, col in enumerate(hist["columns"]):
        kind = next(k for k in _COLUMN_KINDS if k in col)
        ctx = f"output.history.columns[{i}] ({col['name']})"
        if kind == "energy":
            problems += _energy_column_problems(domain, col, ctx, context)
        elif kind == "element":
            problems += probe_elements(domain, col["element"], ctx, context)[1]
        else:
            problems += column_nodes(domain, col[kind], ctx, kind, context)[1]
    return problems


def column_nodes(domain, sel: dict, ctx: str, kind: str,
                 context: WriterContext) -> tuple[list, list[str]]:
    """``(nodos, problemas)`` de una columna ``displacement`` o ``reaction``:
    los nodos del selector, por el resolutor de los selectores de nodos
    (:mod:`solidum.utils.node_selection`; por id, por grupo o por un punto),
    con el grado de libertad ``dof``; la reacción, en un análisis estático y
    con el grado de libertad prescrito en todos ellos (en el nivel raíz o en
    alguna etapa)."""
    from solidum.utils.node_selection import (
        dof_targets, nodes_by_group, nodes_by_id, nodes_by_point, split_problem,
    )
    if kind == "reaction" and not context.static:
        return [], [f"{ctx}: la reacción sólo se registra en análisis estáticos (con etapas, si "
                    f"ninguna es en el tiempo)."]
    where = f"{ctx}.{kind}"
    if "node" in sel or "nodes" in sel:
        nodes, problems = [], []
        for nid in ([sel["node"]] if "node" in sel else list(sel["nodes"])):
            found, p = nodes_by_id(domain, nid, where)
            nodes += found
            problems += p
        if problems:
            return [], problems
        # Un nodo duplicado por ``split`` (ADR 0043 §6): el id no dice de qué lado.
        split = split_problem(domain, nodes, where, by_id=True, additive=False,
                              what="la lectura")
        if split is not None:
            return [], [split]
    elif "group" in sel:
        nodes, problems = nodes_by_group(domain, sel["group"], where)
    else:
        nodes, problems = nodes_by_point(domain, sel["at"], float(sel.get("tol", 1e-6)), where)
    if problems:
        return [], problems
    dof = sel["dof"]
    _, problems = dof_targets(nodes, {dof: 0.0}, where)
    if problems:
        return [], problems
    if kind == "reaction":
        # Con etapas basta que alguna lo prescriba (ADR 0026 §7): donde
        # está libre, F_int − F es el residuo de equilibrio (≈ 0).
        free = [n.id for n in nodes if dof not in n.boundary_conditions
                and (n.id, dof) not in context.stage_prescribed]
        if free:
            where_bc = " (en el nivel raíz o en alguna etapa)" if context.staged else ""
            return [], [f"{ctx}: la reacción necesita '{dof}' prescrito en todos los nodos del "
                        f"selector{where_bc}; libres: {free[:10]}."]
    return nodes, []


def _energy_column_problems(domain, col: dict, ctx: str, context: WriterContext) -> list[str]:
    """Problemas de una columna ``energy``: en un análisis estático; con
    ``elements``, una zona de sólidos isoparamétricos o interfaces; la
    elástica y la disipada, con la energía almacenada conocida de cada
    elemento. Las fuerzas internas en U = 0 (esfuerzos iniciales) necesitan
    ensamblar: las comprueba el escritor al crearse, antes de calcular."""
    which = col["energy"]
    if not context.static:
        return [f"{ctx}: las energías sólo se registran en análisis estáticos (con etapas, si "
                f"ninguna es en el tiempo: la energía cinética y la amortiguada no entran en la "
                f"cuenta)."]
    if "elements" in col:
        return zone_elements(domain, col["elements"], ctx, which)[2]
    if which == "external_work":
        return []
    _, unknown = _stored_energy_split(domain.elements.values())
    if unknown:
        return [f"{ctx}: la energía {which!r} necesita la energía almacenada de cada elemento. "
                f"Los de interfaz la toman de su ley; los demás usan ½·u_e·f_e (½·q·v en sus "
                f"ejes los de desplazamientos grandes), que sólo es la energía elástica "
                f"recuperable si sus materiales descargan por la secante hasta el origen "
                f"(elásticos y de daño). No se conoce para {unknown[:6]}. El trabajo externo "
                f"('external_work') sí está disponible."]
    return []


def zone_elements(domain, sel: dict, ctx: str, which: str) -> tuple[list, list, list[str]]:
    """``(elementos, los que entregan su energía, problemas)`` de una energía
    por zona: el selector; sólidos isoparamétricos (cinemática compilada) o
    interfaces; y, para la elástica y la disipada, la energía almacenada
    conocida de cada uno."""
    from solidum.math.batch.family import _has_own_state
    elements, problems = select_elements(domain, sel, ctx)
    if problems:
        return [], [], problems
    bad = [el.id for el in elements if not _is_interface(el) and (
           getattr(type(el), "BATCH_KINEMATICS", None) is None
           or getattr(el, "points", None) is None or _has_own_state(type(el))
           or {"rx", "ry", "rz", "T"} & set(getattr(el, "DOF_NAMES", ())))]
    if bad:
        return [], [], [f"{ctx}: la energía por zona necesita sólidos isoparamétricos (fuerza "
                        f"interna ∫Bᵀσ) o elementos de interfaz; no lo son los elementos "
                        f"{bad[:10]}."]
    known = []
    if which != "external_work":
        known, unknown = _stored_energy_split(elements)
        if unknown:
            return [], [], [
                f"{ctx}: la energía {which!r} necesita la energía almacenada de cada elemento "
                f"de la zona. Los de interfaz la toman de su ley; los sólidos usan ½·u·f_int "
                f"(Σ½·S:E·dV₀ los de desplazamientos grandes), que sólo es la energía "
                f"elástica recuperable si sus materiales descargan por la secante. No se "
                f"conoce para {unknown[:6]}. El trabajo ('external_work') sí está "
                f"disponible."]
    return elements, known, []


def probe_elements(domain, sel: dict, ctx: str, context: WriterContext) -> tuple[list, list[str]]:
    """``(elementos, problemas)`` de una columna ``element``: los del selector
    (todos sin selector) que tienen la magnitud ``var``; con un selector
    explícito, todos deben tenerla. Una fuerza interna, por lo que declara la
    clase (``INTERNAL_FORCE_NAMES``), sin evaluar el elemento; con carga
    distribuida, sólo en análisis estáticos; a lo largo del elemento
    (``at``), sólo en los que la dan y en análisis estáticos. Un esfuerzo o
    una deformación por punto, con un solo número de componentes y la
    componente que existe."""
    var, component = sel["var"], sel.get("component")
    elements, problems = select_elements(domain, sel, ctx)
    if problems:
        return [], problems
    explicit = any(k in sel for k in _ELEMENT_SELECTORS)
    ok, bad = [], []
    for el in elements:
        supported, reason = _supports(el, var, component)
        if reason is not None:
            return [], [f"{ctx}: {reason}"]
        (ok if supported else bad).append(el)
    what = _probe_what(var, component)
    if explicit and bad:
        return [], [f"{ctx}: los elementos {[el.id for el in bad][:10]} no tienen {what}."]
    if not ok:
        return [], [f"{ctx}: ningún elemento del selector tiene {what}."]
    if var in FORCE_COMPONENTS:
        if not context.static and context.distributed_loads:
            # El escritor de un análisis en el tiempo recibe sólo las cargas
            # nodales; basta que el archivo declare carga distribuida (ADR
            # 0044 §5), también en una etapa estática anterior, cuya constante
            # sigue en la etapa en el tiempo.
            return [], [f"{ctx}: las fuerzas internas con carga distribuida sólo se registran "
                        "en análisis estáticos (con etapas, si ninguna es en el tiempo)."]
        if sel.get("at") is not None:
            lacking = [el.id for el in ok if not getattr(el, "INTERNAL_FORCES_ALONG", False)]
            if lacking:
                return [], [f"{ctx}: los elementos {lacking[:10]} no dan fuerzas internas a lo "
                            "largo del elemento ('at')."]
            if not context.static:
                return [], [f"{ctx}: las fuerzas internas a lo largo del elemento ('at') sólo "
                            "se registran en análisis estáticos: en el tiempo faltarían la "
                            "inercia y el amortiguamiento repartidos."]
    elif var in _POINT_VARS:
        dims = {point_quantity(el).dim for el in ok}
        if len(dims) != 1:
            return [], [f"{ctx}: elementos con distinto número de componentes {sorted(dims)}."]
        n_sigma = next(iter(dims))
        allowed = set(_VOIGT[n_sigma]) | set(_DERIVED[var]) | (
            {"zz"} if var in STRESS_VARS and n_sigma == 3 else set())
        if component not in allowed:
            return [], [f"{ctx}: component {component!r} no existe con {n_sigma} componentes; "
                        f"se admiten {sorted(allowed)}."]
    return ok, []


def _probe_what(var: str, component) -> str:
    """La magnitud de una columna ``element``, para los mensajes."""
    if var in FORCE_COMPONENTS:
        return f"la fuerza interna {var!r}"
    if var in _POINT_VARS:
        return (f"{'esfuerzos' if var in STRESS_VARS else 'deformaciones'} por punto "
                f"de integración")
    if var in INTERFACE_VARS:
        word = "el salto" if var == "jump" else "la tracción"
        return (f"{word} de interfaz con la componente {component!r} (las interfaces de "
                f"superficie tienen n, s en 2D y n, s1, s2 en 3D; la adherencia de una "
                f"barra, n, s en 2D y n1, n2, s en 3D)")
    return f"la variable interna escalar {var!r}"


def _supports(el, var: str, component) -> tuple[bool, str | None]:
    """``(el elemento tiene la magnitud, problema)``: el problema, si la
    historia no sabe leer el esfuerzo por punto de un elemento que lo tiene
    (dice qué le falta)."""
    if var in FORCE_COMPONENTS:
        return var in type(el).INTERNAL_FORCE_NAMES, None
    if point_quantity(el).kind == JUMP:
        # Interfaces (ADR 0043 §7): salto y tracción locales por punto y las
        # variables escalares de su ley. JUMP implica LocalJumpElement (lo
        # exige el barrido de elementos).
        if var in INTERFACE_VARS:
            return component in el.jump_components(), None
        schema = getattr(getattr(el, "material", None), "STATE_SCHEMA", None) or {}
        return tuple(schema.get(var, (None,))) == (), None
    if var in INTERFACE_VARS:
        return False, None
    # Sólo elementos de desplazamientos con esfuerzos por punto de integración
    # (sólidos y barras): no los térmicos (flujo), ni las interfaces (salto y
    # tracción en ejes locales), ni los marcos (resultantes de sección).
    # Predicado único de los lectores del esfuerzo por punto
    # (solidum.core.point_quantity; ADR 0048, paso C).
    mechanical = has_point_stress_output(el) and point_quantity(el).kind == STRAIN
    state = getattr(el, "state", None)
    if not mechanical or state is None or not int(getattr(state, "num_ip", 0) or 0):
        return False, None
    if var in STRESS_VARS:
        # Los sólidos, por el acceso único de sus dos medidas; las barras y los
        # cables (una componente axial que no convierten su estado), por el
        # del esfuerzo por punto. Lo demás no tiene regla con que leerse:
        # error que dice qué falta, nunca otra medida en silencio (revisiones
        # del arquitecto del plan del gemelo del esfuerzo, hallazgo 5, y de su
        # diff, hallazgos 1 y 7).
        if has_solid_point_output(el):
            return True, None
        dim = point_quantity(el).dim
        if dim == 1 and not converts_own_state(el):
            return True, None
        return False, _unread_stress_reason(el, dim)
    if var in STRAIN_VARS:
        # Predicado único de las medidas de sólido por punto (serie H3).
        return has_solid_point_output(el), None
    schema = getattr(getattr(el, "material", None), "STATE_SCHEMA", None) or {}
    return tuple(schema.get(var, (None,))) == (), None


class OutputWriter:
    """Escribe los resultados declarados en ``output`` mientras corre el análisis.

    Parameters
    ----------
    domain, assembler
        Modelo y ensamblador del análisis.
    output_config : dict
        Bloque ``output`` del YAML.
    yaml_path : str | Path
        Archivo del modelo: los resultados van a su carpeta, con
        ``output.file_name`` (por omisión, el nombre del YAML) como base.
    F_ext : ndarray, LoadVector or FollowerLoad
        Carga de referencia del análisis (la que escala el factor de carga).
        Con presión seguidora es su definición (``FollowerLoad``), que el
        escritor evalúa en cada instante con ``follower_mode``.
    static : bool
        ``True`` si el análisis es estático (las reacciones de la historia
        sólo se definen ahí); con etapas, si ninguna es en el tiempo.
    staged : bool
        ``True`` en un análisis por etapas: la historia lleva la columna
        ``stage`` (número de la etapa, desde 1) y la carga de cada etapa la da
        :meth:`begin_stage`.
    stage_prescribed : set, optional
        Pares ``(nodo, dof)`` que prescribe alguna etapa (ADR 0026 §7): su
        reacción se admite aunque estén libres en el nivel raíz.
    stage_distributed_loads : bool
        ``True`` si alguna etapa tiene carga distribuida: con una etapa en el
        tiempo, las fuerzas internas de marco de la historia serían sin su
        carga equivalente, y se rechazan.
    linearized : bool
        ``True`` si el análisis es un integrador lineal en el tiempo
        (``FIXED_STIFFNESS``): sus pasos no evalúan los elementos, y la salida
        los evalúa con su linealización en cada instante que lee su estado
        (decisión del usuario del 2026-11-30, spec ``Quad4TL`` Q13). Con
        etapas, lo da :meth:`begin_stage` para cada una.
    load_at : callable, optional
        En un análisis en el tiempo, ``load_at(t)``: la carga que aplica el
        solver en el instante ``t`` (``load_at`` de los solvers en el tiempo),
        la de ``External_Forces`` y la salida de texto. El callback de paso
        recibe ``t`` donde un estático recibe el factor de carga: sin ella, la
        carga sería ``t·F_ext`` (defecto M8 del ADR 0047). Con etapas, lo da
        :meth:`begin_stage` para cada una.
    follower_mode : str, optional
        Cómo trata el análisis una presión seguidora (``follower_mode`` del
        solver, ADR 0047 punto 6): la carga del instante se evalúa con
        ``applied_load`` en su modo, sobre la cara deformada si la sigue y
        sobre la inicial si es de rigidez fija (revisión del plan del paso 2,
        P1: el modo explícito, nunca deducido). Con etapas, lo da
        :meth:`begin_stage` para cada una. Sin presión seguidora no importa;
        con ella y sin modo, error interno (no el de un análisis que no la
        admite; revisión del diff del paso 2b, H3).
    branch : str, optional
        Nombre de la etapa de una perturbación (ADR 0048 punto 10): un
        integrador lineal sobre una etapa no lineal o un ``LinearSolver`` sobre
        una etapa. Es el escritor hijo de esa rama, que crea
        :meth:`open_branch`. Todos sus archivos llevan el prefijo
        ``<modelo>_<etapa>`` (historia ``<modelo>_<etapa>_historia.csv``, o
        ``<file>`` con el sufijo ``_<etapa>``; VTK, ``.pvd``, final, nube de
        puntos y diagramas), sin pre-proceso, archivo de cargas ni figuras,
        que son de la línea principal (la que dibuja también, al terminar,
        las figuras que nombran la rama con ``stage``).
    parent : OutputWriter, optional
        El escritor de la línea principal de una rama: el hijo toma su
        configuración ya resuelta (las columnas de la historia, con sus sondas
        y zonas) y su estado en marcha (acumuladores de las energías, también
        los de cada zona, y los veredictos de las comprobaciones de las
        energías), sin repetir comprobaciones ni ensamblar en ``U = 0``: con
        una base instalada esas comprobaciones darían un resultado falso
        (revisión del plan del paso C, hallazgo 3; teórico, hallazgos 4 y 5).
    """

    #: Nombre de archivo de la rama (``None`` en la línea principal).
    branch: str | None = None

    #: Estado del paso transaccional (ver ``__init__``), con sus valores de
    #: partida también en la clase: un escritor que no pasó por el
    #: constructor (las pruebas de ``finish_stopped``) los tiene.
    _latest: dict | None = None
    _previous: tuple | None = None
    _output_failure = None
    _failure_source = None
    _finish_started = False

    def __init__(self, domain, assembler, output_config: dict, yaml_path, F_ext, *,
                 static: bool = True, staged: bool = False, stage_prescribed: set | None = None,
                 stage_distributed_loads: bool = False, distributed_loads: bool = False,
                 linearized: bool = False, load_at=None, branch: str | None = None,
                 parent: "OutputWriter | None" = None, follower_mode=_MODE_UNSET):
        self.domain, self.assembler = domain, assembler
        cfg = output_config or {}
        self._cfg, self._yaml_path = cfg, yaml_path
        yaml_path = Path(yaml_path)
        # Lo que el escritor sabe del análisis (el contexto de la lectura) y,
        # en la línea principal, las mismas comprobaciones que la lectura
        # (ADR 0049, paso 5b): un guion que crea el escritor sin leer el
        # archivo recibe los mismos problemas, con la marca. Es la foto de la
        # creación, para esas comprobaciones: lo que cambia por etapas
        # (``linearized``, la carga) lo da ``begin_stage``. Una carga con
        # cargas equivalentes por elemento (``LoadVector`` de una carga
        # distribuida) cuenta como carga distribuida aunque no lo diga la
        # bandera: así la ve también un guion (revisión del diff, X2).
        from solidum.core.load_vector import equivalent_loads_of
        self.context = WriterContext(
            static=bool(static), staged=bool(staged),
            stage_prescribed=frozenset(stage_prescribed or ()),
            distributed_loads=bool(stage_distributed_loads or distributed_loads or (
                not static and equivalent_loads_of(F_ext) is not None)),
            linearized=bool(linearized))
        if parent is None:
            problems = output_problems(domain, cfg, yaml_path.parent, self.context)
            if problems:
                raise InvalidParameterError.from_problems(problems)
        self.base_dir = yaml_path.parent
        self.base_name = cfg.get("file_name") or yaml_path.stem
        self.branch = None if branch is None else branch_file_name(branch)
        if branch is not None and not self.branch:
            raise ValueError(f"La etapa {branch!r} no tiene un nombre válido para sus archivos.")
        if self.branch:
            self.base_name = f"{self.base_name}_{self.branch}"
        self.base = str(self.base_dir / self.base_name)
        # La carpeta de los resultados se crea si no existe (decisión D12 del
        # ADR 0049); la de la historia, abajo.
        ensure_folder(Path(self.base).parent)
        # Estado base de una rama, ``(U, t)``: su primera fila, que se escribe
        # con el primer paso (la base ya está instalada; ADR 0048 punto 10).
        self._pending_start = None
        from solidum.core.load_vector import equivalent_loads_of
        self.equivalent_loads = equivalent_loads_of(F_ext)
        self.F_ext = _load_definition(F_ext, domain.total_dofs)
        # Carga aplicada de un paso: F_const + factor·F_ext (ADR 0026); sin
        # etapas, F_const = 0. Cargas equivalentes por elemento de cada parte
        # (ADR 0027), para las fuerzas internas de la historia.
        self.F_const = np.zeros(domain.total_dofs)
        # En el tiempo, la carga del instante la da el solver (ver load_at).
        self._load_at = load_at
        # Modo de la presión seguidora (ver la clase). La carga de un instante
        # queda atada a él (``_instant_load``, que fija ``step``) y se evalúa
        # una vez (P16): ``finish`` la lee del último instante escrito, aunque
        # después empiece otra etapa (revisión del diff del paso 2b, H1).
        self._follower_mode = follower_mode
        self._instant_load = None
        self._applied_now = None
        self._eq_const = None
        self._eq_ref = self.equivalent_loads
        # Cargas nominales del archivo de cargas (ADR 0039 §8): las de la
        # última etapa estática (una etapa en el tiempo no recibe su carga).
        self._nominal = (self.F_const, self.F_ext, None, self._eq_ref)
        self.static = bool(static)
        self.staged = bool(staged)
        self.stage = None
        self._stage_prescribed = set(stage_prescribed or ())
        # ¿Tiene el análisis carga distribuida mecánica (en el nivel raíz o en
        # alguna etapa)? En un análisis en el tiempo, las fuerzas internas de
        # marco se rechazan con ella (ADR 0036, 0044 §5): el escritor de un
        # transitorio recibe sólo las cargas nodales.
        self._stage_distributed_loads = bool(stage_distributed_loads or distributed_loads)
        # Fuerzas internas de los elementos estructurales 1D del instante en
        # curso, una vez por instante (VTK, historia, diagramas; ADR 0044 §5).
        from solidum.core.element import defines_element_forces
        self._force_elements = [el for el in domain.elements.values()
                                if defines_element_forces(el)]
        self._forces_now = None
        self._samples_const = None
        self._samples_ref = equivalent_loads_of(F_ext)
        self._samples_ref = None if self._samples_ref is None else self._samples_ref.samples
        self._W = 0.0
        self._U_prev = None
        self._F_prev = None
        # Elementos que entregan su energía almacenada; None mientras ninguna
        # columna pida 'elastic' o 'dissipated' (ADR 0043 §5).
        self._stored_elements = None
        # Su plan de lectura por familias (``OutputPlan``; ADR 0046, paso 3).
        self._stored_plan = None
        # Rama: ``(W, E)`` de su primera fila (la base). Desde ahí la energía
        # almacenada es la del modelo linealizado, ``E = E_b + (W − W_b)``, y
        # la disipada queda en la de la base (Q16 (g2), decisión del usuario
        # del 2026-12-16; teórico, revisión del plan del paso C, hallazgo 3).
        self._branch_energy = None
        # Rama estática: su estado base (``_StaticBranchBase``), de su primera
        # fila; lo leen los diagramas.
        self._static_branch = None
        self._static_branch_pending = False
        # Rama de una perturbación estática (``open_branch(static=True)``).
        self._branch_static = False
        # Magnitudes de elemento del estado de prueba: en el análisis lineal
        # (``finish`` sin pasos) y en los integradores lineales en el tiempo,
        # cuyo estado de prueba deja en U la evaluación linealizada de cada
        # instante escrito (``_linearized``; spec Quad4TL Q13).
        self._linearized = bool(linearized)
        self._read_trial = self._linearized
        self._linearized_step = None       # instante con la evaluación vigente
        res = cfg.get("results") or {}
        self.freq = res.get("frequency", "last_step")
        self.n_vars = res.get("nodal_results")
        self.e_vars = res.get("element_results")
        self.integration_points = bool(res.get("integration_points", False))
        # Archivo de diagramas (ADR 0044 §5): instantes propios, por omisión
        # sólo el final; también los que pidan las figuras 'diagram' de la
        # línea principal (las que nombran una rama con 'stage' los piden a
        # esa rama: open_branch).
        from solidum.post.plots import figure_stage
        diag = res.get("diagrams", False)
        wanted = [p for p in (cfg.get("plots") or []) if isinstance(p, dict)
                  and p.get("type") == "diagram" and figure_stage(p) is None]
        self.diagram_at: list = []
        self.diagram_stations = DIAGRAM_STATIONS
        if diag or wanted:
            spec = diag if isinstance(diag, dict) else {}
            at = list(spec.get("at", ["final"]) if diag else [])
            for p in wanted:
                at.extend(p.get("at", ["final"]))
            self.diagram_at = at
            self.diagram_stations = int(spec.get("stations", DIAGRAM_STATIONS))
        self._diagram_pending = sorted({float(v) for v in self.diagram_at if v != "final"})
        self.diagram_files: list = []
        self.pvd_points: list = []
        self.pre = bool((cfg.get("pre_process") or {}).get("export", False)) and not self.branch
        self.text_cfg = cfg.get("text_export") or {}
        self.export_text = bool(self.text_cfg.get("export", False))
        # Las figuras, el pre-proceso y el archivo de cargas son de la línea
        # principal. Las figuras de una rama (las que la nombran con 'stage')
        # también las dibuja la línea principal, al terminar, cuando ya
        # están escritos los archivos de todas las ramas.
        self.plots = [] if self.branch else (cfg.get("plots") or [])
        # Archivo de cargas del modelo, el que dibuja la figura 'mesh' (ADR 0039 §8).
        self._loads_file = any(isinstance(p, dict) and p.get("type") == "mesh"
                               for p in self.plots)
        self.history_file = (cfg.get("history") or {}).get("file")
        if self.history_file and self.branch:
            self.history_file = branch_history_file(self.history_file, self.branch)
        self.n_steps = 0
        self.last = None
        self.pvd: list = []
        self.text_data: list = []
        # Paso transaccional (ADR 0049, punto 12, paso 6a-ii): lo que escribió
        # el último paso confirmado (para retirarlo si su VTK final no se puede
        # escribir) y el paso confirmado antes; el error de la propia salida
        # (``finish_stopped`` lo reconoce por identidad, no por tipo: el de una
        # rama llega también a la línea principal; revisión del plan del paso
        # 6a-ii, Y3) y si ``finish`` ya empezó.
        self._latest: dict | None = None
        self._previous: tuple | None = None
        self._output_failure = None
        self._finish_started = False
        self._at_pending = sorted(float(v) for v in self.freq["at"]) if isinstance(self.freq, dict) and "at" in self.freq else []
        if parent is None:
            self.columns = self._resolve_columns(cfg.get("history"))
        else:
            self._adopt_parent(parent)
        self.history_path = None
        # El encabezado de la historia de una rama se escribe con su primera
        # fila: una rama que se detiene antes no deja un archivo vacío
        # (revisión del diff del paso C-ii, hallazgo 10).
        self._history_header_pending = False
        if self.columns:
            self.history_path = self.base_dir / (self.history_file
                                                 or f"{self.base_name}_historia.csv")
            ensure_folder(self.history_path.parent)
            if self.branch:
                self._history_header_pending = True
            else:
                self._write_history_header()

    def _write_history_header(self) -> None:
        with open(self.history_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([*(c for c in HISTORY_FIXED_COLUMNS
                                      if c != "stage" or self.staged),
                                    *[c["name"] for c in self.columns]])
        self._history_header_pending = False

    def begin_stage(self, number: int, F_constant=None, F_reference=None, *,
                    linearized: bool = False, load_at=None, follower_mode) -> None:
        """Empieza la etapa ``number`` (desde 1) de un análisis por etapas.

        En una etapa estática la carga aplicada de un paso es ``F_constant +
        λ·F_reference`` (ADR 0026): la de las etapas anteriores, constante, y
        la de ésta, que crece con λ; con ella se calculan las reacciones y las
        fuerzas internas con carga distribuida. En una etapa en el tiempo,
        ``None, None`` y ``load_at``, la carga del instante que aplica su
        solver (ver la clase). El trabajo externo y las energías siguen
        acumulándose de una etapa a otra: la regla del trapecio usa ``F_int``,
        que no depende de cómo se reparta la carga. ``linearized``: la etapa
        es un integrador lineal en el tiempo (ver la clase). ``follower_mode``:
        el de su solver (ver la clase), obligatorio (revisión del diff del paso
        2b, H3). La carga del último instante escrito no cambia: la lee
        ``finish`` (H1)."""
        from solidum.core.load_vector import equivalent_loads_of
        n = self.domain.total_dofs
        self.stage = int(number)
        self._linearized = self._read_trial = bool(linearized)
        self._load_at = load_at
        self._follower_mode = follower_mode
        self._linearized_step = None
        self.F_const = _load_definition(F_constant, n)
        self.F_ext = _load_definition(F_reference, n)
        self._eq_const = equivalent_loads_of(F_constant)
        self._eq_ref = equivalent_loads_of(F_reference)
        self._samples_const = None if self._eq_const is None else self._eq_const.samples
        self._samples_ref = None if self._eq_ref is None else self._eq_ref.samples
        if F_reference is not None:
            self._nominal = (self.F_const, self.F_ext, self._eq_const, self._eq_ref)
        # Una etapa estática recibe su carga de referencia; una en el tiempo, no.
        self._stage_static = F_reference is not None

    def open_branch(self, stage_name: str, number: int, start, *, static: bool = False,
                    F_constant=None, F_reference=None, load_at=None,
                    follower_mode) -> "OutputWriter":
        """Escritor hijo de la perturbación de la etapa ``number``
        (``stage_name``), que no cambia el estado (Q16 (b) y (g), ADR 0048
        punto 10; revisión del plan del paso B, hallazgo 4): un tramo de un
        integrador lineal sobre una etapa no lineal o, con ``static``, un
        ``LinearSolver`` sobre una etapa (la perturbación estática, ADR 0031).
        Nace del estado de éste (``parent`` en la clase), con sus archivos
        propios (``branch``). Su primera fila es el estado base ``start = (U,
        t)``, que se escribe con el primer resultado, cuando la base ya está
        instalada; en la estática, con factor 0, y la perturbada con factor 1:
        la carga aplicada es ``F_constant + λ·F_reference`` (la de la etapa
        base más la de la perturbación, con sus cargas equivalentes), así que
        las reacciones y las fuerzas internas de los elementos 1D son las del
        resultado de la perturbación. Los diagramas de una rama estática se
        escriben en su instante final si la línea principal pide diagramas
        (``at`` con factores de la línea principal no tiene sentido en la
        perturbación; revisión del plan del paso C, hallazgo 10) y en los
        instantes que pidan las figuras ``diagram`` que la nombran
        (``stage``), con los factores de la rama. Sus VTK por instante son
        sus dos filas, la base y la perturbada, siempre que la línea
        principal escriba instantes (:meth:`_want_vtk`). En toda rama, las
        figuras ``deformed`` que la nombran le piden además los instantes de
        su ``at`` (factores o tiempos de la rama): la frecuencia de la línea
        principal está en sus propios factores y la figura no encontraría su
        instante. Los acumuladores de este escritor (la línea principal) no
        ven la rama: la etapa siguiente continúa la base. Lo cierra quien lo
        abre (``finish`` al terminar, con la base aún instalada, o
        ``finish_stopped`` si se detiene). ``follower_mode``: el del solver
        de la rama (ver la clase), obligatorio."""
        from solidum.post.plots import stage_figures
        child = OutputWriter(self.domain, self.assembler, self._cfg, self._yaml_path, None,
                             static=self.static, staged=self.staged,
                             stage_prescribed=self._stage_prescribed,
                             stage_distributed_loads=self._stage_distributed_loads,
                             branch=stage_name, parent=self)
        child._branch_static = bool(static)
        figures = stage_figures(self._cfg.get("plots"), stage_name)
        instants = {float(v) for p in figures if p.get("type") == "deformed"
                    for v in p.get("at", ["final"]) if v != "final"}
        if static:
            child.begin_stage(number, F_constant, F_reference, linearized=True,
                              follower_mode=follower_mode)
            child._static_branch_pending = True
            # Los factores 'at' de la línea principal no son los de la rama.
            child._at_pending = sorted(instants)
            at = ["final"] if self.diagram_at else []
            for p in figures:
                if p.get("type") == "diagram":
                    at.extend(p.get("at", ["final"]))
            child.diagram_at = at
            child._diagram_pending = sorted({float(v) for v in at if v != "final"})
        else:
            child.begin_stage(number, None, None, linearized=True, load_at=load_at,
                              follower_mode=follower_mode)
            child._at_pending = sorted(set(child._at_pending) | instants)
        U0, t0 = start
        child._pending_start = (np.array(U0, dtype=float, copy=True), float(t0))
        return child

    def _adopt_parent(self, parent: "OutputWriter") -> None:
        """Configuración ya resuelta y estado en marcha de ``parent`` en este
        escritor hijo (ver ``parent`` en la clase): las columnas de la
        historia, con copias propias de sus sondas (que leen este escritor) y
        de sus zonas (con sus acumuladores); el trabajo acumulado y el último
        estado del trapecio; los elementos que entregan su energía y los
        veredictos de las comprobaciones de las energías, que no se repiten."""
        columns = []
        for c in parent.columns:
            c = dict(c)
            if c["kind"] == "element":
                c["probe"] = c["probe"].branch_copy(self)
            elif c["kind"] == "zone_energy":
                c["zone"] = c["zone"].branch_copy()
            columns.append(c)
        self.columns = columns
        self._W = parent._W
        self._U_prev = None if parent._U_prev is None else np.array(parent._U_prev, copy=True)
        self._F_prev = None if parent._F_prev is None else np.array(parent._F_prev, copy=True)
        self._stored_elements = parent._stored_elements
        self._stored_plan = parent._stored_plan
        for name in ("_K0_scale", "_f0_elements"):
            if hasattr(parent, name):
                setattr(self, name, getattr(parent, name))

    def element_line_samples(self, element_id: int, factor: float):
        """Muestras de la carga a lo largo del elemento en el paso (ADR 0044
        §3): las de la carga constante más ``factor`` veces las de la de
        referencia; ``None`` si no tiene."""
        parts = []
        if self._samples_const is not None and (c := self._samples_const.get(element_id)) is not None:
            parts.append(np.asarray(c, dtype=float))
        if self._samples_ref is not None and (r := self._samples_ref.get(element_id)) is not None:
            parts.append(factor * np.asarray(r, dtype=float))
        return sum(parts) if parts else None

    def line_samples_checked(self, element_id: int, factor: float):
        """:meth:`element_line_samples`, con error si el elemento tiene carga
        equivalente pero no su carga a lo largo de él (nunca un diagrama sin
        la carga)."""
        samples = self.element_line_samples(element_id, factor)
        if samples is None:
            f_eq = self.element_equivalent_load(element_id, factor)
            if f_eq is not None and np.any(f_eq):
                raise ValueError(f"El elemento {element_id} tiene carga distribuida pero la "
                                 "carga no lleva sus valores a lo largo del elemento.")
        return samples

    def step_forces(self, U, factor) -> dict:
        """Fuerzas internas de extremo de los elementos estructurales 1D en el
        instante (con su carga equivalente), calculadas una vez y compartidas
        por el VTK, la historia y los diagramas (ADR 0044 §5)."""
        if self._forces_now is None:
            out = {}
            for el in self._force_elements:
                ef = el.internal_forces(U, equivalent_load=self.element_equivalent_load(el.id, factor))
                if ef is not None:
                    out[el.id] = ef
            self._forces_now = out
        return self._forces_now

    def _along_entry(self, el, forces, U, factor):
        """Entrada del evaluador único de los diagramas
        (``forces_along_elements``) para el elemento ``el`` en el instante:
        sus fuerzas de extremo y su carga del paso. En la línea principal,
        con los ejes de ``U``. En una rama estática (una perturbación sobre
        una etapa; ADR 0048 punto 10), con los ejes y la longitud de la base y,
        si la base gira los ejes (``LinearizationBase.rotates_axes``), con los
        términos geométricos sobre las fuerzas de extremo y la carga de la
        base (las de su primera fila): los mismos valores que
        ``SolveResult.internal_forces_along`` de la perturbación."""
        from solidum.core.element_forces import AlongBase, AlongEntry
        samples = self.line_samples_checked(el.id, factor)
        branch = self._static_branch
        if branch is None:
            return AlongEntry(el, forces, samples, U)
        base = None
        if branch.rotates_axes:
            base = AlongBase(branch.forces[el.id], np.asarray(U, dtype=float) - branch.U,
                             branch.samples.get(el.id))
        return AlongEntry(el, forces, samples, branch.U_axes, base)

    def forces_along(self, el, forces, U, factor, xi):
        """Fuerzas internas del elemento ``el`` a lo largo de él en ``xi``, en
        el instante (las de la sonda con ``at``): por el evaluador único de
        los diagramas, como el archivo de diagramas."""
        from solidum.core.element_forces import forces_along_elements
        return forces_along_elements([self._along_entry(el, forces, U, factor)], xi)[0]

    def _diagram_table(self, U, factor) -> "_PendingCsv":
        """Archivo de diagramas del instante (ADR 0044 §5), sin escribirlo: una
        fila por estación de cada elemento con fuerzas internas a lo largo de
        él (``n`` uniformes más los ceros de cada cortante, donde su flector es
        extremo), con ``element, s, xi, x, y, z`` (posición sobre la geometría
        de referencia) y las componentes, vacías donde no aplican. Por el
        evaluador único de los diagramas (``forces_along_elements``; revisión
        del plan del paso C del ADR 0048, hallazgos 4 y 10), con los elementos
        en grupos de la misma familia y la misma carga representada. Cada
        componente es un campo de la comprobación de lo escrito, donde el
        elemento la tiene."""
        from solidum.core.element_forces import forces_along_elements
        forces = self.step_forces(U, factor)
        entries, rank = [], {}
        for el in self._force_elements:
            if not getattr(el, "INTERNAL_FORCES_ALONG", False) or el.id not in forces:
                continue
            entries.append(self._along_entry(el, forces[el.id], U, factor))
            rank.setdefault((forces[el.id].kind, tuple(el.LINE_LOAD_POINTS)), len(rank))
        xi_u = np.linspace(0.0, 1.0, self.diagram_stations)
        alongs = forces_along_elements(entries, xi_u, shear_zero_stations=True)
        order = sorted(range(len(entries)), key=lambda n: rank[(
            entries[n].forces.kind, tuple(entries[n].element.LINE_LOAD_POINTS))])
        present = [c for c in _DIAGRAM_COMPONENTS
                   if any(c in e.forces.components for e in entries)]
        ids, s, xi, xyz, places = [], [], [], [], []
        values = {c: [] for c in present}
        applies = {c: [] for c in present}
        for n in order:
            el, along = entries[n].element, alongs[n]
            X = np.array([pad3(nd.coordinates) for nd in el.nodes[:2]])
            for m, x in enumerate(along.xi):
                ids.append(el.id)
                s.append(along.s[m])
                xi.append(x)
                xyz.append(X[0] + x * (X[1] - X[0]))
                places.append(f"el elemento {el.id}, s = {along.s[m]:.6g}")
                for c in present:
                    has = c in along.components
                    values[c].append(along.components[c][m] if has else np.nan)
                    applies[c].append(has)
        place = places.__getitem__
        every = [True] * len(ids)
        xyz = np.array(xyz, dtype=float).reshape(-1, 3)
        return _PendingCsv([("element", ids, every, None, place),
                            ("s", s, every, _g, place), ("xi", xi, every, _g, place),
                            *((axis, xyz[:, k], every, _g, place)
                              for k, axis in enumerate(("x", "y", "z"))),
                            # Las componentes, vacías donde no aplican; sin «-0».
                            *((c, values[c], applies[c], _g0, place) for c in present)])

    def _loads_table(self) -> "_PendingCsv":
        """Archivo de cargas del modelo, ``<nombre>_cargas.csv`` (ADR 0039 §8),
        sin escribirlo: las nominales (factor 1; con etapas, las de la última
        etapa estática: la constante de las anteriores más la suya), las que
        dibuja la figura ``mesh``.

        - Filas ``node``: la fuerza y el momento aplicados en cada nodo
          (``Fx, Fy, Fz``, ``Mx, My, Mz``) descontadas las equivalentes de las
          cargas a lo largo de los elementos de línea: las cargas puntuales y
          las fuerzas nodales de las tracciones y de la fuerza de cuerpo de los
          sólidos.
        - Filas ``line``: la carga por unidad de longitud del elemento en ejes
          globales (``qx, qy, qz``) en ``LOAD_STATIONS`` estaciones uniformes,
          ``xi`` desde el nodo i y ``x, y, z`` sobre la geometría de
          referencia: cargas de línea, peso propio y fuerza de cuerpo de barras
          y marcos.

        Un análisis en el tiempo recibe sólo las cargas nodales: no tiene filas
        ``line``."""
        from solidum.core.load_vector import LineLoadSamples
        F_c, F_r, eq_c, eq_r = self._nominal

        def per_element(eid, channel):
            parts = [part for eq in (eq_c, eq_r) if eq is not None
                     and (part := channel(eq, eid)) is not None]
            return sum(np.asarray(p, dtype=float) for p in parts) if parts else None

        if is_follower_load(F_c) or is_follower_load(F_r):
            # La presión seguidora, sobre la geometría inicial (revisión del
            # plan del ADR 0047, B3): la figura dibuja el modelo sin deformar.
            F = np.array(_undeformed(F_c + F_r, self.domain), dtype=float)
        else:
            F = np.asarray(F_c, dtype=float) + np.asarray(F_r, dtype=float)
        removed = np.zeros_like(F)
        xi = np.linspace(0.0, 1.0, LOAD_STATIONS)
        line_rows = []
        for el in self.domain.elements.values():
            samples = per_element(el.id, lambda eq, e: eq.samples_of(e))
            if samples is None:
                continue
            f_eq = per_element(el.id, lambda eq, e: eq.get(e))
            if f_eq is not None:
                idx = np.asarray(el.get_global_dof_indices(), dtype=int)
                F[idx] -= f_eq
                removed[idx] += np.abs(f_eq)
            q = LineLoadSamples(el.LINE_LOAD_POINTS, samples).at(xi)
            if not np.any(q):
                continue
            X = np.array([pad3(nd.coordinates) for nd in el.nodes[:2]])
            for x, qk in zip(xi, q):
                line_rows.append((el.id, x, X[0] + x * (X[1] - X[0]), pad3(qk)))
        F[np.abs(F) <= _LOAD_CANCEL_RTOL * removed] = 0.0
        node_rows = []
        for node in self.domain.nodes.values():
            comps = [F[node.dofs[d]] if d in node.dofs else 0.0
                     for d in ("ux", "uy", "uz", "rx", "ry", "rz")]
            if any(comps):
                node_rows.append((node.id, pad3(node.coordinates), comps))
        # Las filas «node» primero y después las «line»; cada columna numérica
        # aplica en las filas de su clase (vacía en las otras).
        n_node, n_line = len(node_rows), len(line_rows)
        kinds = ["node"] * n_node + ["line"] * n_line
        ids = [r[0] for r in node_rows] + [r[0] for r in line_rows]
        places = ([f"el nodo {r[0]}" for r in node_rows]
                  + [f"el elemento {r[0]}, ξ = {r[1]:.6g}" for r in line_rows]).__getitem__
        is_node = [True] * n_node + [False] * n_line
        is_line = [not v for v in is_node]
        every = [True] * (n_node + n_line)
        xyz = np.array([r[1] for r in node_rows] + [r[2] for r in line_rows],
                       dtype=float).reshape(-1, 3)
        xi_col = [0.0] * n_node + [r[1] for r in line_rows]
        forces = np.array([r[2] for r in node_rows] + [[0.0] * 6] * n_line,
                          dtype=float).reshape(-1, 6)
        qs = np.array([[0.0] * 3] * n_node + [r[3] for r in line_rows], dtype=float).reshape(-1, 3)
        return _PendingCsv([("kind", kinds, every, None, places), ("id", ids, every, None, places),
                            ("xi", xi_col, is_line, _g, places),
                            *((axis, xyz[:, k], every, _g, places)
                              for k, axis in enumerate(("x", "y", "z"))),
                            *((name, forces[:, k], is_node, _g0, places)
                              for k, name in enumerate(("Fx", "Fy", "Fz", "Mx", "My", "Mz"))),
                            *((name, qs[:, k], is_line, _g0, places)
                              for k, name in enumerate(("qx", "qy", "qz")))])

    def _vtk_forces(self, U, factor):
        """``(fuerzas, desconocidas)`` de extremo para el VTK: las del instante
        con su carga equivalente (antes, las fuerzas nodales ``K·u``), también
        en las etapas estáticas de un análisis con alguna etapa en el tiempo.
        En un instante en el tiempo con carga distribuida no se conoce la carga
        del instante (ni entra la inercia repartida): sus elementos van en
        ``desconocidas`` (ids), «no aplica», como la historia, que las rechaza
        (ADR 0036, 0044 §5), fuera de banda y no como ``NaN`` dentro de un
        ``ElementForces`` (ADR 0049, punto 12, paso 6a-ii); sin carga
        distribuida, ``internal_forces(U)``, exactas (``None``)."""
        if not self._force_elements:
            return None, frozenset()
        if self.static or (self.staged and getattr(self, "_stage_static", False)):
            return self.step_forces(U, factor), frozenset()
        if not self._stage_distributed_loads:
            return None, frozenset()
        return {}, frozenset(el.id for el in self._force_elements)

    def _applied(self, factor: float, U) -> np.ndarray:
        """Carga aplicada del paso en el estado ``U``: ``F_const +
        factor·F_ext``; en el tiempo (``factor`` es el instante), la que
        aplica el solver en ese instante. Con presión seguidora, evaluada en el
        modo del análisis (``applied_load``, la única evaluación de la carga
        aplicada; ADR 0047 puntos 7 y 9): en ``U`` si la sigue, sobre la
        geometría inicial si es de rigidez fija. Una vez por instante (P16):
        la usan el VTK, la historia y la salida de texto. Con la carga del
        instante (``_instant_load``): la de la etapa en que se escribió, también
        en ``finish`` si después empezó otra (revisión del diff del paso 2b,
        H1)."""
        if self._applied_now is not None:
            return self._applied_now
        F_const, F_ext, load_at, mode = self._instant_load
        if load_at is not None:
            F = load_at(factor)
        else:
            F = F_const + factor * F_ext
        if is_follower_load(F):
            if mode is _MODE_UNSET:
                raise RuntimeError(
                    "OutputWriter: la carga tiene presión seguidora y el escritor no recibió el "
                    "modo del análisis (follower_mode). Es un error de programación de Solidum, "
                    "no del modelo: quien crea el escritor o empieza la etapa debe pasar "
                    "follower_mode(solver).")
            from solidum.math.solvers._shared import applied_load
            F = applied_load(F, U, self.assembler, mode)
        if load_at is not None or is_follower_load(F_const) or is_follower_load(F_ext):
            F = np.asarray(F, dtype=float).reshape(self.domain.total_dofs)
        self._applied_now = F
        return F

    def element_equivalent_load(self, element_id: int, factor: float):
        """Carga equivalente de la carga distribuida del elemento en el paso
        (ADR 0027): la constante más ``factor`` veces la de referencia;
        ``None`` si el elemento no tiene."""
        parts = []
        if self._eq_const is not None and (c := self._eq_const.get(element_id)) is not None:
            parts.append(np.asarray(c, dtype=float))
        if self._eq_ref is not None and (r := self._eq_ref.get(element_id)) is not None:
            parts.append(factor * np.asarray(r, dtype=float))
        return sum(parts) if parts else None

    # ------------------------------------------------------------------
    def _resolve_columns(self, hist):
        """Las columnas de la historia, ya comprobadas por
        :func:`output_problems` al crear el escritor: sus nodos o sus
        elementos, con las mismas funciones (:func:`column_nodes`,
        :func:`probe_elements`, :func:`zone_elements`)."""
        if not hist:
            return []
        cols = []
        for i, col in enumerate(hist["columns"]):
            kind = next(k for k in _COLUMN_KINDS if k in col)
            ctx = f"output.history.columns[{i}] ({col['name']})"
            if kind == "energy":
                cols.append(self._energy_column(col, ctx))
                continue
            if kind == "element":
                cols.append({"name": col["name"], "kind": "element",
                             "probe": _ElementProbe(self, col["element"], ctx),
                             "reduce": _REDUCE[col["element"].get("reduce", "mean")],
                             "scale": float(col.get("scale", 1.0))})
                continue
            sel = col[kind]
            nodes, problems = column_nodes(self.domain, sel, ctx, kind, self.context)
            if problems:
                raise InvalidParameterError.from_problems(problems)
            dof = sel["dof"]
            dofs = np.array([n.dofs[dof] for n in nodes], dtype=int)
            cols.append({"name": col["name"], "kind": kind, "dofs": dofs, "nodes": nodes,
                         "dof": dof,
                         "reduce": _REDUCE[sel.get("reduce", "mean") if kind == "displacement" else "sum"],
                         "scale": float(col.get("scale", 1.0))})
        return cols

    @staticmethod
    def _reaction(c, F_int, F_applied):
        """Reacción sumada de la columna ``c`` en los nodos donde el grado de
        libertad está prescrito ahora; ``None`` si en ninguno (una etapa
        anterior a la que lo prescribe: no hay apoyo, y ``F_int − F`` sería
        sólo el residuo del equilibrio)."""
        on = np.array([c["dof"] in n.boundary_conditions for n in c["nodes"]], dtype=bool)
        if not on.any():
            return None
        dofs = c["dofs"][on]
        return np.sum(F_int[dofs] - F_applied[dofs])

    def _energy_column(self, col, ctx):
        """Una columna de energía, ya comprobada por :func:`output_problems`
        salvo lo que necesita ensamblar en U = 0: las fuerzas internas
        iniciales (esfuerzos iniciales), con la marca, antes de calcular."""
        which = col["energy"]
        problems = _energy_column_problems(self.domain, col, ctx, self.context)
        if problems:
            raise InvalidParameterError.from_problems(problems)
        if "elements" in col:
            return {"name": col["name"], "kind": "zone_energy",
                    "zone": _ZoneEnergy(self, col["elements"], ctx, which),
                    "scale": float(col.get("scale", 1.0))}
        if self._F_prev is None:
            K0, F0 = self.assembler.assemble_non_linear_system(np.zeros(self.domain.total_dofs))
            self._F_prev = np.array(F0, dtype=float)
            self._U_prev = np.zeros(self.domain.total_dofs)
            self._K0_scale = float(np.max(np.abs(K0.diagonal()))) if K0.shape[0] else 0.0
        if which != "external_work":
            known, _ = _stored_energy_split(self.domain.elements.values())
            self._stored_elements = known
            self._stored_plan = OutputPlan(known)
            coords = np.array([list(n.coordinates) + [0.0] * (3 - len(n.coordinates))
                               for n in self.domain.nodes.values()])
            size = float(np.linalg.norm(coords.max(axis=0) - coords.min(axis=0))) if len(coords) else 0.0
            f0 = max(np.max(np.abs(self._F_prev), initial=0.0), self._initial_element_force(known))
            if f0 > 1e-10 * self._K0_scale * size:
                # Sólo ensamblando: se queda en el escritor, antes de calcular
                # (la lectura no ensambla; ADR 0049, paso 5b).
                raise InvalidParameterError(
                    f"{ctx}: el modelo tiene fuerzas internas en U = 0 (esfuerzos iniciales: cables "
                    f"pretensados, también si se equilibran entre sí con puntales comprimidos, como en "
                    f"una tensegridad). La energía {which!r} no está disponible: el trabajo externo "
                    f"empieza en 0 y la energía almacenada no. El trabajo externo ('external_work') "
                    f"sí está disponible.")
        return {"name": col["name"], "kind": "energy", "energy": which,
                "scale": float(col.get("scale", 1.0))}

    def _initial_element_force(self, known) -> float:
        """Mayor |f_e| en U = 0 de los elementos geométricamente no lineales que
        entregan su energía (los corrotacionales, con la pretensión de un
        cable). ``F_int(0)`` no basta: en una tensegridad los cables
        pretensados y los puntales comprimidos se equilibran entre sí y
        ``F_int(0) = 0``, pero cada elemento guarda energía y la disipada
        saldría ``−E(0)`` desde el primer paso. Se calcula una vez."""
        if getattr(self, "_f0_elements", None) is None:
            nonlinear = [el for el in known if not _is_interface(el)
                         and getattr(el, "GEOMETRICALLY_NONLINEAR", False)]
            self._f0_elements = 0.0
            if nonlinear:
                U0 = np.zeros(self.domain.total_dofs)
                # Deja el estado de prueba de cada elemento en U = 0 (como la
                # F_int(0) de arriba); las familias, por arreglos (ADR 0046,
                # paso 3), y los sueltos (corrotacionales), por elemento.
                self.assembler.assemble_non_linear_system(U0)
                groups, loose = OutputPlan(nonlinear).resolve()
                peaks = [float(np.max(np.abs(g.family.nodal_forces(U0, True, g.members)),
                                      initial=0.0)) for g in groups]
                peaks += [float(np.max(np.abs(nonlinear[p].nodal_forces(U0, trial=True))))
                          for p in loose]
                self._f0_elements = max(peaks)
        return self._f0_elements

    # ------------------------------------------------------------------
    def start(self):
        if self.pre:
            from solidum.utils.vtk_exporter import VtkExporter
            ruta = self.base + "_pre_proceso.vtu"
            # Modelo sin deformar: la presión seguidora, sobre la geometría
            # inicial (B3).
            data = VtkExporter(self.domain).build(None, _undeformed(self.F_ext, self.domain),
                                                  self.n_vars, self.e_vars)
            if data is None:
                return
            places = data.places(Path(ruta).name)
            if places:
                self._fail(places, "los campos del modelo sin deformar (pre-proceso)", "pre")
            data.write(ruta)
            _log.info(f"Modelo sin deformar exportado a {ruta}")

    def _want_vtk(self, step, factor) -> bool:
        f = self.freq
        # Instantes pendientes: los de 'at' y, en una rama, los que piden sus
        # figuras (open_branch); se consumen aunque otra regla ya escriba el
        # instante, para no repetirlo en el paso siguiente.
        due = bool(self._at_pending) and factor >= self._at_pending[0] - 1e-12 * max(1.0, abs(factor))
        while self._at_pending and factor >= self._at_pending[0] - 1e-12 * max(1.0, abs(factor)):
            self._at_pending.pop(0)
        if self._branch_static:
            # La rama estática tiene dos instantes, la base (factor 0) y la
            # perturbada (factor 1): se escriben los dos, con su .pvd, siempre
            # que la línea principal escriba instantes. Los pasos ('every') y
            # los factores ('at') de la línea principal no tienen sentido en
            # la perturbación: con ellos la rama no escribía ningún instante
            # (validación del paso C del ADR 0048, hueco H2, 2026-12-17).
            return f != "last_step" or due
        if f == "all_steps":
            return True
        if isinstance(f, dict) and "every" in f:
            return due or step % int(f["every"]) == 0
        return due

    def step(self, step, U, factor):
        """Callback de paso convergido: ``(paso, U, factor de carga o tiempo)``.
        En una rama, el primero escribe antes el estado base (:meth:`open_branch`).

        Paso transaccional (ADR 0049, punto 12, paso 6a-ii): todo lo del paso
        (VTK, nube de puntos, diagramas, fila de la historia, entrada de texto)
        se calcula y se comprueba antes de escribir nada; con un valor no
        finito donde aplica, :class:`~solidum.core.nonfinite.NonFiniteOutputError`
        y no se escribe nada del paso. Tras un fallo, el escritor no admite
        más pasos (revisión del plan del paso 6a-ii, Y9)."""
        self._raise_if_failed()
        start, self._pending_start = self._pending_start, None
        if start is not None:
            self.step(0, *start)
        n = self.n_steps + 1
        factor = float(factor)
        self._forces_now = None            # las del instante se calculan una vez
        # También la carga aplicada (P16), atada a este instante (H1).
        self._applied_now = None
        self._instant_load = (self.F_const, self.F_ext, self._load_at, self._follower_mode)
        if self._static_branch_pending:
            # Primera fila de una rama estática: su estado base, el que leen
            # los diagramas de la perturbación (ejes, fuerzas de extremo y
            # carga de la base).
            self._static_branch_pending = False
            base = self.assembler.linearization_base
            U_b = np.array(U, dtype=float, copy=True)
            self._static_branch = _StaticBranchBase(
                U=U_b,
                forces=dict(self.step_forces(U, factor)) if self._force_elements else {},
                samples={el.id: self.element_line_samples(el.id, factor)
                         for el in self._force_elements},
                rotates_axes=base is not None and base.rotates_axes,
                U_axes=U_b if base is None else base.axes_field(U_b))
        want_vtk = self._want_vtk(n, factor)
        F_lin = None
        if want_vtk or self.export_text or any(c["kind"] != "displacement" for c in self.columns):
            F_lin = self._evaluate_linearized(n, U)
        # 1. Calcular, sin escribir. La aritmética de la salida, sin avisos de
        # NumPy: un desbordamiento queda en los valores y lo dice la
        # comprobación.
        vtk_name = f"{self.base_name}_{n:04d}.vtu"
        points_name = f"{self.base_name}_puntos_{n:04d}.vtu"
        diagram_name = f"{self.base_name}_diagramas_{n:04d}.csv"
        vtk = points = diagram = row = text = None
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if want_vtk:
                from solidum.utils.vtk_exporter import VtkExporter
                forces, unknown = self._vtk_forces(U, factor)
                vtk = VtkExporter(self.domain).build(U, self._applied(factor, U), self.n_vars,
                                                     self.e_vars, element_forces=forces,
                                                     trial=self._read_trial,
                                                     unknown_forces=unknown)
                if self.integration_points:
                    points = VtkExporter(self.domain).build_integration_points(
                        U, trial=self._read_trial)
            if self._diagram_pending and factor >= self._diagram_pending[0] - 1e-12 * max(1.0, abs(factor)):
                while self._diagram_pending and factor >= (self._diagram_pending[0]
                                                           - 1e-12 * max(1.0, abs(factor))):
                    self._diagram_pending.pop(0)
                diagram = self._diagram_table(U, factor)
            if self.columns:
                row = self._history_row(n, U, factor, F_lin)
            if self.export_text:
                text = self._text_step(n, U, factor)
        # 2. Comprobar todo lo del paso.
        places = []
        for pending, name in ((vtk, vtk_name), (points, points_name), (diagram, diagram_name),
                              (row, self._history_label()), (text, self._text_label())):
            if pending is not None:
                places += pending.places(name)
        if places:
            self._fail(places, self._step_what(n, factor))
        # 3. Escribir y confirmar.
        if vtk is not None:
            vtk.write(str(self.base_dir / vtk_name))
            self.pvd.append((factor, vtk_name))
        if points is not None:
            points.write(str(self.base_dir / points_name))
            self.pvd_points.append((factor, points_name))
        if diagram is not None:
            diagram.write(self.base_dir / diagram_name)
            self.diagram_files.append((factor, diagram_name))
        history_pos = None
        if row is not None:
            if self._history_header_pending:
                self._write_history_header()
            history_pos = self.history_path.stat().st_size
            row.append_to(self.history_path)
        if text is not None:
            self.text_data.append(text.entry)
        # El registro del paso confirmado, con su etapa y su rótulo (factor o
        # t) de ese momento (revisión del diff del paso 6a-ii, J4); el del
        # anterior, entero, para volver a él si éste se retira (J6).
        self._previous = self._latest
        self._latest = {"n": n, "factor": factor, "stage": self._current_stage(),
                        "timed": self._timed(),
                        "vtk": vtk_name if vtk is not None else None,
                        "points": points_name if points is not None else None,
                        "diagram": diagram_name if diagram is not None else None,
                        "history_pos": history_pos, "text": text is not None}
        self.n_steps = n
        self.last = (n, np.array(U, copy=True), factor)

    def _history_row(self, n, U, factor, F_lin) -> "_PendingRow":
        """La fila de la historia del paso, sin escribirla: celda vacía donde
        la columna no aplica («no aplica»: las figuras la leen como NaN, un
        hueco); cada columna, un campo de la comprobación de lo escrito."""
        row = [n, *([self.stage] if self.staged else []), factor]
        # En un integrador lineal en el tiempo, la evaluación del instante
        # (o ninguna, si la historia sólo lee desplazamientos).
        F_int = F_lin
        if self._linearized:
            pass
        elif self._read_trial:
            # Análisis sin estado confirmado (lineal): las magnitudes de
            # elemento se leen del estado de prueba, en U y con la
            # linealización de los elementos de cinemática no lineal (spec
            # Quad4TL Q4): la evaluación que dejó el análisis, sin
            # reensamblar si U es la confirmada (ADR 0040).
            F_int = self.assembler.internal_forces_at(U, linearized=True)
        elif any(c["kind"] in ("reaction", "energy") for c in self.columns):
            # La F_int del paso confirmado, sin reensamblar (ADR 0040).
            F_int = self.assembler.internal_forces_at(U)
        energies = self._energies(U, F_int) if self._F_prev is not None else None
        F_applied = self._applied(factor, U)
        values = []
        for c in self.columns:
            if c["kind"] == "displacement":
                val = c["reduce"](U[c["dofs"]])
            elif c["kind"] == "reaction":
                val = self._reaction(c, F_int, F_applied)
            elif c["kind"] == "energy":
                val = energies[c["energy"]]
            elif c["kind"] == "zone_energy":
                val = c["zone"].value(U, self._read_trial)
            else:
                val = c["reduce"](c["probe"].values(U, factor, self._read_trial))
            values.append(None if val is None else c["scale"] * float(val))
        return _PendingRow(row, [c["name"] for c in self.columns], values)

    def _history_label(self) -> str:
        return "" if self.history_path is None else self.history_path.name

    def _text_label(self) -> str:
        return f"{self.base_name}_text_export.txt"

    def _current_stage(self):
        """La etapa en curso (``None`` sin etapas)."""
        return self.stage if self.staged and self.stage is not None else None

    def _timed(self) -> bool:
        """¿El instante en curso es un tiempo y no un factor de carga? Con el
        criterio de :meth:`_vtk_forces`: una etapa estática de un análisis con
        alguna etapa en el tiempo es de factor (revisión del diff del paso
        6a-ii, J4)."""
        if self._branch_static or self.static:
            return False
        return not (self.staged and getattr(self, "_stage_static", False))

    def _step_place(self, n: int, factor: float, stage=None, timed: bool | None = None,
                    with_stage: bool = True) -> str:
        """El paso ``n`` para los textos: como en la columna ``step`` de la
        historia, con la etapa (``with_stage``) o la perturbación y su factor
        o su instante (revisión del plan del paso 6a-ii, Y13). Sin ``stage`` ni
        ``timed``, los del instante en curso; para un paso ya confirmado, los
        de su registro (J4)."""
        timed = self._timed() if timed is None else timed
        if self.branch:
            where = f" de la perturbación de la etapa {self.stage}"
        elif with_stage and stage is not None:
            where = f" de la etapa {stage}"
        else:
            where = ""
        value = f"t = {factor:.6g}" if timed else f"factor {factor:.6g}"
        return f"paso {n}{where} ({value})"

    def _step_what(self, n: int, factor: float) -> str:
        # Sin la etapa: el error de un paso en una etapa ya lleva la etapa
        # delante (``stages[1] ('carga'): …``; J4).
        return f"los resultados del {self._step_place(n, factor, with_stage=False)}"

    def _fail(self, places, what: str, source: str = "step"):
        """Lanza el error de lo escrito y lo recuerda: ``finish_stopped`` lo
        reconoce por identidad (revisión del plan del paso 6a-ii, Y3), y la
        nota dice qué falló (``source``: ``"pre"``, ``"step"`` o ``"final"``;
        revisión del diff, J5)."""
        exc = NonFiniteOutputError(places, what)
        self._output_failure = exc
        self._failure_source = source
        raise exc

    def _raise_if_failed(self) -> None:
        if self._output_failure is not None:
            raise self._output_failure

    def _evaluate_linearized(self, n, U):
        """En un integrador lineal en el tiempo, evalúa los elementos en ``U``
        con su linealización (``compute_linearized_state``) una vez por
        instante que lee su estado, sin confirmarlo, y devuelve ``F_int(U)``;
        en otro análisis, ``None``. Sus pasos no evalúan los elementos: sin
        esto la salida leería el estado inicial (decisión del usuario del
        2026-11-30, spec ``Quad4TL`` Q13). Ensambla siempre: el registro de
        :meth:`Assembler.internal_forces_at` es el del estado confirmado."""
        if not self._linearized:
            return None
        if self._linearized_step != n:
            self._F_lin = self.assembler.assemble_non_linear_system(U, linearized=True)[1]
            self._linearized_step = n
        return self._F_lin

    def _energies(self, U, F_int) -> dict:
        U = np.asarray(U, dtype=float)
        self._W += 0.5 * float((F_int + self._F_prev) @ (U - self._U_prev))
        self._U_prev, self._F_prev = U.copy(), np.array(F_int, dtype=float)
        E = None
        if self._stored_elements is not None:
            if self.branch and self._branch_energy is not None:
                # Rama (una perturbación): la energía almacenada del modelo
                # linealizado, E_b + f_b·Δu + ½·Δuᵀ·K_b·Δu en cada elemento,
                # que suma E_b + (W − W_b): el trapecio con F_int lineal es
                # exacto. La disipada queda en la de la base (Q16 (g2);
                # teórico, revisión del plan del paso C, hallazgo 3: ½·u·f
                # dejaba una disipada que variaba un 8.4 % de ΔW con daño de
                # tracción y compresión en Quad4, *medido*).
                W_b, E_b = self._branch_energy
                E = E_b + (self._W - W_b)
            else:
                # E = Σ_e E_e: ½·u_e·f_e salvo en los elementos que entregan su
                # energía almacenada (interfaces; ADR 0043 §5).
                E = 0.5 * float(U @ F_int)
                if self._stored_elements:
                    E += _stored_energy_correction(self._stored_plan, U, self._read_trial)
                if self.branch:
                    # La primera fila de la rama es su estado base.
                    self._branch_energy = (self._W, E)
        return {"external_work": self._W, "elastic": E,
                "dissipated": None if E is None else self._W - E}

    def finish_stopped(self, exc: BaseException) -> None:
        """Cierra la salida de un análisis detenido (``exc``) con el último
        paso convergido: VTK final, ``.pvd``, texto y figuras. La historia ya
        está escrita fila a fila. Si escribe, lo anota en ``exc`` (nota de
        PEP 678, que muestran la traza y ``python -m solidum``). No lanza: un
        fallo aquí se registra y no tapa el error que detuvo el análisis.

        Con un dato inválido (``ModelInputError``, ADR 0049 punto 2) no
        escribe nada: no hay resultado que conservar. Sólo lo registra, con
        el aviso de que pueden quedar los archivos ya escritos paso a paso.

        Si lo que detuvo el análisis es la propia salida de este escritor (un
        valor no finito en lo que iba a escribir; ADR 0049, punto 12, paso
        6a-ii), no recalcula nada: el estado de los elementos ya es el del
        paso que falló. Cierra con lo escrito (:meth:`_close_written`). Lo
        reconoce por identidad y no por tipo: el error de la salida de una
        rama llega también a la línea principal, que cierra como siempre
        (revisión del plan del paso 6a-ii, Y3)."""
        from solidum.core.errors import ModelInputError
        if isinstance(exc, ModelInputError):
            what = (f"La perturbación de la etapa {self.stage}" if self.branch
                    else "El análisis")
            _log.warning(f"{what} se detuvo por un dato inválido del modelo "
                         f"({type(exc).__name__}): no se escriben los resultados finales. "
                         f"Pueden quedar en {self.base_dir} los archivos que ya se escribieron "
                         f"paso a paso (historia y VTK de los pasos calculados) y los resultados "
                         f"finales de una corrida anterior.")
            return
        if exc is self._output_failure:
            self._close_written(exc)
            return
        if self._finish_started:
            # El cierre normal ya falló por otra causa: no se repite, y el
            # error sigue su curso, que lo informa (revisión del diff del paso
            # 6a-ii, J10).
            return
        if self.last is None:
            if self.branch:
                # La rama escribe su primera fila (la base) con su primer resultado.
                _log.warning(f"La perturbación de la etapa {self.stage} se detuvo antes de su "
                             f"primer resultado: no hay resultados de la rama que escribir.")
            else:
                _log.warning("El análisis se detuvo antes del primer paso convergido: no hay "
                             "resultados que escribir (salvo el pre-proceso).")
            return
        n, _, factor = self.last
        # n cuenta la primera fila de una rama (el estado base).
        where = (f"factor {factor:.6g}" if getattr(self, "_branch_static", False)
                 else f"paso {n - 1} del integrador, t = {factor:.6g}")
        try:
            self.finish()
        except NonFiniteOutputError as err:
            # Lo final no se pudo escribir: lo escrito hasta el último paso
            # completo, y la nota lo dice con lo que no se pudo escribir
            # (revisión del diff del paso 6a-ii, J1).
            self._close_written(exc, err)
            return
        except Exception as err:  # noqa: BLE001  # captura: al cerrar un análisis ya detenido, un fallo de la escritura no tapa el error del análisis (se registra)
            _log.error(f"No se pudieron cerrar los resultados del análisis detenido: {err}")
            return
        # El aviso, cuando ya se sabe que lo final se escribió (J1).
        if self.branch:
            _log.warning(f"La perturbación de la etapa {self.stage} se detuvo "
                         f"({type(exc).__name__}); se escribieron sus resultados hasta el último "
                         f"que se calculó: {where}.")
        else:
            _log.warning(f"El análisis se detuvo ({type(exc).__name__}); se escribieron los "
                         f"resultados del último paso convergido: paso {n}, factor {factor:.6g}.")
        if self.branch:
            note = (f"Resultados de la perturbación de la etapa {self.stage} escritos hasta el "
                    f"último que se calculó ({where}): historia y VTK en {self.base_dir} "
                    f"({self.base_name}*).")
        else:
            note = (f"Resultados escritos hasta el último paso convergido (paso {n}, factor "
                    f"{factor:.6g}): historia, VTK final y figuras en {self.base_dir}.")
        _add_note(exc, note)

    def _complete(self):
        """El registro del último paso completo, o ``None``."""
        return self._latest

    def _rollback_latest(self) -> None:
        """Retira lo que escribió el último paso confirmado cuando su VTK, que
        se calcula en ``finish`` (frecuencia ``last_step`` o ``every``), no se
        puede escribir: un paso está completo sólo con todo lo suyo escrito
        (revisión del plan del paso 6a-ii, Y1). La fila de la historia se
        trunca, el diagrama del paso se borra y su entrada de texto sale; el
        último completo vuelve a ser el anterior, con sus archivos (J6)."""
        latest = self._latest
        if latest is None or latest["vtk"] is not None:
            return
        if latest["history_pos"] is not None:
            with open(self.history_path, "r+b") as f:
                f.truncate(latest["history_pos"])
        if latest["diagram"] is not None:
            (self.base_dir / latest["diagram"]).unlink(missing_ok=True)
            self.diagram_files = [d for d in self.diagram_files if d[1] != latest["diagram"]]
        if latest["text"] and self.text_data:
            self.text_data.pop()
        self._latest, self._previous = self._previous, None

    def _close_written(self, exc: BaseException, output_error=None) -> None:
        """Cierra con lo ya escrito, sin recalcular nada, tras un fallo de la
        salida (``output_error``, o ``exc`` si es él): los índices de lo
        escrito (``.pvd``, ``_puntos.pvd``, ``_diagramas_indice.csv``) y el
        texto de los pasos completos, o se borran los de una corrida anterior
        si esta corrida no tiene ninguno (revisión del diff del paso 6a-ii,
        J2); el archivo de cargas si es finito; los archivos finales como copia
        de los del último paso completo **sólo si son de ese paso** (en una
        corrida normal son iguales byte a byte; si no, se borra el que haya de
        una corrida anterior); y las figuras que tienen sus archivos. Así
        ninguna figura lee como de ésta lo de otra corrida. Anota en ``exc``
        hasta dónde quedó escrito y, si la detención fue por otra causa, lo
        que no se pudo escribir (J1)."""
        import shutil
        latest = self._latest or {}
        finals = ((latest.get("vtk"), self.base + "_final.vtu"),
                  (latest.get("points"), self.base + "_puntos_final.vtu"),
                  (latest.get("diagram") if "final" in self.diagram_at else None,
                   self.base + "_diagramas_final.csv"))
        try:
            for entries, target in ((self.pvd, self.base + ".pvd"),
                                    (self.pvd_points, self.base + "_puntos.pvd")):
                if entries:
                    _write_pvd(target, entries)
                else:
                    Path(target).unlink(missing_ok=True)
            for source, target in finals:
                if source is not None:
                    shutil.copyfile(self.base_dir / source, target)
                else:
                    Path(target).unlink(missing_ok=True)
            if "final" in self.diagram_at and latest.get("diagram") is not None:
                self.diagram_files.append((latest["factor"], Path(finals[2][1]).name))
            if self.diagram_files:
                self._write_diagram_index()
            else:
                Path(self.base + "_diagramas_indice.csv").unlink(missing_ok=True)
            if self.history_path is not None and self._history_header_pending:
                # Una rama que no escribió ninguna fila: ni la historia de otra corrida.
                self.history_path.unlink(missing_ok=True)
            if self._loads_file:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    loads = self._loads_table()
                if not loads.places(Path(self.base + "_cargas.csv").name):
                    loads.write(self.base + "_cargas.csv")
            if self.export_text:
                if self.text_data:
                    self._write_text()
                else:
                    Path(self.base + "_text_export.txt").unlink(missing_ok=True)
            self._draw(skip_missing=True)
        except Exception as err:  # noqa: BLE001  # captura: al cerrar un análisis ya detenido, un fallo de la escritura no tapa el error del análisis (se registra)
            _log.error(f"No se pudieron cerrar los resultados del análisis detenido: {err}")
            return
        what = (f"de la perturbación de la etapa {self.stage} " if self.branch else "")
        folder = Path(self.base_dir).resolve()
        if output_error is not None and output_error is not exc:
            _add_note(exc, f"Además, al cerrar: {output_error}")
        if not latest:
            if getattr(self, "_failure_source", None) == "pre":
                note = (f"No se escribió ningún resultado {what}en {folder}: el modelo sin "
                        f"deformar ya tenía valores no finitos.")
            else:
                note = (f"No se escribió ningún resultado {what}en {folder}: ya el primer paso "
                        f"tenía valores no finitos.")
        else:
            place = self._step_place(latest["n"], latest["factor"], latest["stage"],
                                     latest["timed"])
            note = (f"Resultados {what}escritos hasta el {place}, el último completo, en "
                    f"{folder} ({self.base_name}*); los del paso siguiente no se escribieron.")
        _add_note(exc, note)

    def finish(self, U_final=None):
        """Cierra la salida: resultado final, archivo PVD y texto. Lo final se
        calcula y se comprueba antes de escribir nada (paso transaccional; ADR
        0049, punto 12, paso 6a-ii): si el VTK final no se puede escribir y el
        último paso no tenía VTK propio, se retira también lo que ese paso ya
        escribió (:meth:`_rollback_latest`)."""
        from solidum.utils.vtk_exporter import VtkExporter
        self._raise_if_failed()
        self._finish_started = True
        if self.n_steps == 0 and U_final is not None:
            # Análisis sin pasos (lineal): un único estado con factor 1. El
            # solver lineal no confirma el estado: las magnitudes de elemento
            # se leen del de prueba, que deja el ensamblaje en U.
            self._read_trial = True
            self.step(1, U_final, 1.0)
        if self.last is None:
            return
        n, U, factor = self.last
        # Siempre de nuevo: después del último instante escrito pudo ensamblar
        # otro análisis (una etapa modal) o un step_callback (A2 del arquitecto).
        self._linearized_step = None
        self._evaluate_linearized(n, U)
        final_name = self.base_name + "_final.vtu"
        points_name = self.base_name + "_puntos_final.vtu"
        diagram_name = f"{self.base_name}_diagramas_final.csv"
        points = diagram = loads = None
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            forces, unknown = self._vtk_forces(U, factor)
            vtk = VtkExporter(self.domain).build(U, self._applied(factor, U), self.n_vars,
                                                 self.e_vars, element_forces=forces,
                                                 trial=self._read_trial, unknown_forces=unknown)
            if self.integration_points:
                points = VtkExporter(self.domain).build_integration_points(
                    U, trial=self._read_trial)
            if "final" in self.diagram_at:
                diagram = self._diagram_table(U, factor)
            if self._loads_file:
                loads = self._loads_table()
        step_places = []
        for pending, name in ((vtk, final_name), (points, points_name), (diagram, diagram_name)):
            if pending is not None:
                step_places += pending.places(name)
        places = step_places + ([] if loads is None
                                else loads.places(self.base_name + "_cargas.csv"))
        if places:
            if step_places:
                self._rollback_latest()
            self._fail(places, f"los resultados finales, los del "
                               f"{self._step_place(n, factor, self._current_stage())},", "final")
        if self.pvd:
            # También con un solo instante: el .pvd es el índice factor → archivo
            # que usan las figuras (ADR 0039).
            _write_pvd(self.base + ".pvd", self.pvd)
        if self.pvd_points:
            _write_pvd(self.base + "_puntos.pvd", self.pvd_points)
        if vtk is not None:
            vtk.write(str(self.base_dir / final_name))
        if points is not None:
            points.write(str(self.base_dir / points_name))
        if diagram is not None:
            diagram.write(self.base_dir / diagram_name)
            self.diagram_files.append((factor, diagram_name))
        if self.diagram_files:
            self._write_diagram_index()
        if loads is not None:
            loads.write(self.base + "_cargas.csv")
        if self.export_text:
            self._write_text()
        _log.info(f"Resultados escritos en {self.base_dir} ({self.base_name}*)")
        self._draw()

    def _write_diagram_index(self) -> None:
        """Índice factor → archivo, el que lee la figura 'diagram' (ADR 0039, 0044)."""
        with open(self.base + "_diagramas_indice.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["factor", "file"])
            w.writerows((f"{fac:.10g}", name) for fac, name in self.diagram_files)

    def _draw(self, skip_missing: bool = False) -> None:
        """Las figuras, con los archivos ya escritos. ``skip_missing``: tras
        un fallo de la salida, una figura cuyo archivo no se escribió se omite
        con un aviso (revisión del plan del paso 6a-ii, Y6)."""
        if not self.plots:
            return
        from solidum.post.plots import ResultFiles, make_plots
        try:
            make_plots(ResultFiles(self.base_dir, self.base_name, self.history_file), self.plots,
                       skip_missing=skip_missing)
        except (FileNotFoundError, ValueError, ImportError, ModelInputError) as exc:  # captura: D2 (ADR 0049): lo que sólo falla al dibujar (los resultados de otra corrida en compare, el contenido de los archivos escritos), con los resultados ya escritos, sale como [ERROR] y código 0
            # Los resultados ya están escritos: un fallo de una figura no
            # invalida el análisis; se corrige el YAML y se regeneran con
            # solidum-post (= python -m solidum.post).
            _log.error(f"No se pudieron dibujar las figuras: {exc} Los resultados están "
                       f"escritos; corrija output.plots y regenérelas con "
                       f"'solidum-post modelo.yaml' (o 'python -m solidum.post modelo.yaml').")

    # ------------------------------------------------------------------
    # Salida de texto estilo FEAP (trasladada de examples/ejecutar_yaml.py)
    def _sel(self, key, pool):
        # Sin la clave (o con null), ninguno; 'all', todos.
        v = self.text_cfg.get(key) or []
        return list(pool) if isinstance(v, str) and v.lower() == "all" else list(v)

    def _text_step(self, n, U, factor) -> "_PendingText":
        """La entrada de texto del paso, sin escribirla, con sus campos para la
        comprobación de lo escrito. Von Mises con NumPy: un desbordamiento da
        ``inf``, no ``OverflowError`` (revisión del plan del paso 6a-ii, Y2)."""
        from solidum.utils.vtk_exporter import element_average_stress, von_mises_rows
        n_vars = self.text_cfg.get("nodal_results", [])
        e_vars = self.text_cfg.get("element_results", [])
        F = self._applied(factor, U)
        nodes = {}
        node_U, node_F, node_ids = [], [], []
        for nid in self._sel("nodes", self.domain.nodes):
            node = self.domain.nodes.get(nid)
            if node is None:
                continue
            entry = {}
            if not n_vars or "Displacements" in n_vars:
                entry["U"] = tuple(U[node.dofs[d]] if d in node.dofs else 0.0 for d in ("ux", "uy"))
                node_U.append(entry["U"])
            if not n_vars or "External_Forces" in n_vars:
                entry["F"] = tuple(F[node.dofs[d]] if d in node.dofs else 0.0
                                   for d in ("ux", "uy"))
                node_F.append(entry["F"])
            node_ids.append(nid)
            nodes[nid] = entry
        elems = {}
        vm, state, elem_ids = [], [], []
        for eid in self._sel("elements", self.domain.elements):
            el = self.domain.elements.get(eid)
            if el is None:
                continue
            entry = {}
            if not e_vars or "Von_Mises" in e_vars:
                s6 = element_average_stress(el, U, trial=self._read_trial)
                entry["Von_Mises"] = float(von_mises_rows(np.asarray(s6).reshape(1, 6))[0])
                vm.append(entry["Von_Mises"])
            if not e_vars or "Internal_State" in e_vars:
                svs = (getattr(getattr(el, "state", None),
                               "vars_trial" if self._read_trial else "vars", None)
                       or getattr(el, "state_vars", None))
                val = 0.0
                if svs and svs[0] is not None:
                    key = getattr(getattr(el, "material", None), "PRIMARY_STATE_VAR", None)
                    vals = [sv[key] if (key and key in sv and isinstance(sv[key], (int, float)))
                            else next((v for v in sv.values()
                                       if isinstance(v, (int, float)) and not isinstance(v, bool)), 0.0)
                            for sv in svs if sv is not None]
                    val = sum(vals) / len(vals) if vals else 0.0
                entry["Internal_State"] = val
                state.append(val)
            elem_ids.append(eid)
            elems[eid] = entry

        def rows(values, width):
            a = np.array(values, dtype=float)
            return a.reshape(-1, width) if width > 1 else a.reshape(-1)

        node_place = (lambda k: f"el nodo {node_ids[k]}")
        elem_place = (lambda k: f"el elemento {elem_ids[k]}")
        fields = [(name, rows(values, width), np.ones(len(values), dtype=bool), place)
                  for name, values, width, place in (
                      ("Displacements", node_U, 2, node_place),
                      ("External_Forces", node_F, 2, node_place),
                      ("Von_Mises", vm, 1, elem_place),
                      ("Internal_State", state, 1, elem_place)) if values]
        return _PendingText({"step": n, "factor": factor, "nodes": nodes, "elems": elems}, fields)

    def _write_text(self):
        n_vars = self.text_cfg.get("nodal_results", [])
        e_vars = self.text_cfg.get("element_results", [])
        ruta = self.base + "_text_export.txt"
        dom = self.domain
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(" * * * * *  S O L I D U M   F E M   O U T P U T  * * * * *\n\n")
            f.write(f"     Problem Name            - - - - - - : {self.base_name}\n")
            f.write(f"     Number of Nodal Points  - - - - - - : {len(dom.nodes)}\n")
            f.write(f"     Number of Elements  - - - - - - - - : {len(dom.elements)}\n")
            f.write(f"     Total Degrees-of-Freedom  - - - - - : {dom.total_dofs}\n")
            has_disp = not n_vars or "Displacements" in n_vars
            has_force = not n_vars or "External_Forces" in n_vars
            has_vm = not e_vars or "Von_Mises" in e_vars
            has_is = not e_vars or "Internal_State" in e_vars
            for st in self.text_data:
                f.write("\n ---------------------------------------------------\n\n")
                f.write(f"     Step:{st['step']:8d}    Load Factor:{st['factor']:14.5E}\n")
                if has_disp:
                    f.write("\n     N o d a l   D i s p l a c e m e n t s\n\n      Node       1 Displ       2 Displ\n")
                    for nid, d in st["nodes"].items():
                        if "U" in d:
                            f.write(f"{nid:10d}{d['U'][0]:14.4E}{d['U'][1]:14.4E}\n")
                if has_force:
                    f.write("\n     N o d a l   F o r c e s\n\n      Node       1 Force       2 Force\n")
                    for nid, d in st["nodes"].items():
                        if "F" in d:
                            f.write(f"{nid:10d}{d['F'][0]:14.4E}{d['F'][1]:14.4E}\n")
                if st["elems"]:
                    f.write("\n     E l e m e n t   V a r i a b l e s\n\n")
                    f.write("      Elmt" + ("     Von_Mises" if has_vm else "") + ("     Int_State" if has_is else "") + "\n")
                    for eid, d in st["elems"].items():
                        line = f"{eid:10d}"
                        if has_vm and "Von_Mises" in d:
                            line += f"{d['Von_Mises']:14.4E}"
                        if has_is and "Internal_State" in d:
                            line += f"{d['Internal_State']:14.4E}"
                        f.write(line + "\n")
        _log.info(f"Salida de texto (estilo FEAP) escrita en {ruta}")


def _add_note(exc: BaseException, note: str) -> None:
    """Anota ``note`` en ``exc`` (PEP 678; la lista la lee python -m solidum)."""
    if hasattr(exc, "add_note"):
        exc.add_note(note)
    else:  # Python 3.10: PEP 678 llega en 3.11
        exc.__notes__ = [*getattr(exc, "__notes__", ()), note]


class _Pending:
    """Lo que se va a escribir, con sus campos para la comprobación de lo
    escrito (ADR 0049, punto 12, paso 6a-ii): ``(nombre, valores, aplica,
    lugar)`` por campo (:func:`~solidum.core.nonfinite.written_places`)."""

    def __init__(self, fields):
        self.fields = list(fields)

    def places(self, label: str) -> list:
        return written_places((f"{name} en {label}" if label else name, values, applies, place)
                              for name, values, applies, place in self.fields)


def _g(v) -> str:
    return f"{v:.10g}"


def _g0(v) -> str:
    """Sin «-0»."""
    return f"{v + 0.0:.10g}"


class _PendingCsv(_Pending):
    """Un archivo CSV que se va a escribir, por columnas. Cada columna es
    ``(encabezado, valores, aplica, formato, lugar)``: numérica, con su
    formato y lo que aplica (celda vacía donde no), y se comprueba; o de
    texto (``formato`` ``None``: los valores ya son el texto). Las filas se
    forman al escribir desde los mismos valores que se comprobaron (revisión
    del diff del paso 6a-ii, J7)."""

    def __init__(self, columns):
        self.columns = list(columns)
        super().__init__([(head, np.asarray(values, dtype=float), np.asarray(applies, bool), place)
                          for head, values, applies, fmt, place in self.columns
                          if fmt is not None])

    def write(self, path) -> None:
        n = len(self.columns[0][1]) if self.columns else 0
        cells = [[(str(values[i]) if fmt is None else (fmt(values[i]) if applies[i] else ""))
                  for i in range(n)]
                 for _, values, applies, fmt, _ in self.columns]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([c[0] for c in self.columns])
            w.writerows(zip(*cells))


class _PendingRow(_Pending):
    """Una fila de la historia que se va a añadir: las columnas fijas y, por
    columna de la historia, su valor (``None``: no aplica, celda vacía),
    formado al escribir desde el mismo valor que se comprobó (J7)."""

    def __init__(self, fixed, names, values):
        self.fixed, self.values = list(fixed), list(values)
        super().__init__((name, np.array([np.nan if v is None else v], dtype=float),
                          np.array([v is not None]), lambda k: None)
                         for name, v in zip(names, values))

    def append_to(self, path) -> None:
        row = [*self.fixed, *("" if v is None else _g(v) for v in self.values)]
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)


class _PendingText(_Pending):
    """La entrada de un paso de la salida de texto (se escribe al cerrar)."""

    def __init__(self, entry, fields):
        super().__init__(fields)
        self.entry = entry


def _write_pvd(path: str, entries: list) -> None:
    """Índice ``factor → archivo`` de ParaView (y de las figuras, ADR 0039)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" '
                'byte_order="LittleEndian">\n<Collection>\n')
        for fac, name in entries:
            f.write(f'  <DataSet timestep="{fac:.6f}" group="" part="0" file="{name}"/>\n')
        f.write("</Collection>\n</VTKFile>\n")


def _non_secant(el) -> list[str]:
    """Nombres de los materiales del elemento que no descargan por la secante
    (``SECANT_UNLOADING``); el propio elemento si no se le encuentra material."""
    refs = [getattr(el, kw, None) for kw in getattr(el, "REFERENCE_KWARGS", {"material": None})]
    refs = [r for r in refs if r is not None]
    if not refs:
        return [type(el).__name__]
    return [type(r).__name__ for r in refs if not getattr(r, "SECANT_UNLOADING", False)]


def _stored_energy_split(elements) -> tuple[list, list[str]]:
    """Elementos que entregan su energía almacenada (``Element.stored_energy``,
    ADR 0043 §5) y nombres de los materiales cuya energía no se conoce: los de
    las interfaces cuya ley no la define y, en los demás elementos, los que no
    descargan por la secante. Fuera de las interfaces la energía es ``½·u_e·f_e``
    (ADR 0038) o, en los geométricamente no lineales, ``½·q·v`` (enmienda del
    2026-11-29): las dos son la recuperable sólo con materiales de la secante.

    La clasificación sólo depende de la clase del elemento y de sus
    materiales, sin evaluarlos (la lectura la decide sin calcular; ADR 0049,
    paso 5b): se calcula una vez por ``(clase, materiales)`` (revisión del
    arquitecto del plan del paso 3 del ADR 0046, hallazgo 9), con y sin
    familias."""
    known, unknown = [], set()
    verdicts: dict = {}
    for el in elements:
        key = (type(el), tuple(id(m) for m in el.materials()))
        verdict = verdicts.get(key)
        if verdict is None:
            verdict = verdicts[key] = _stored_energy_verdict(el)
        kind, names = verdict
        unknown.update(names)
        if kind == "known":
            known.append(el)
    return known, sorted(unknown)


def _stored_energy_verdict(el) -> tuple[str, list[str]]:
    """``("known" | "unknown" | "none", materiales sin energía conocida)`` de
    un elemento (los de su clase con sus materiales): la regla de
    :func:`_stored_energy_split`. Un elemento que no la conoce por sí mismo
    (``"none"``) usa ``½·u_e·f_e`` si sus materiales descargan por la secante.
    Una interfaz la toma de su ley: la conoce la que la define o la que
    descarga por la secante (``InterfaceMaterial.stored_energy``)."""
    from solidum.core.element import defines_stored_energy
    if not defines_stored_energy(el):
        non_secant = _non_secant(el)
        return ("unknown", non_secant) if non_secant else ("none", [])
    if _is_interface(el):
        laws = el.materials()
        if not all(type(m).knows_stored_energy() for m in laws):
            return "unknown", [type(m).__name__ for m in laws]
    else:
        non_secant = _non_secant(el)
        if non_secant:
            return "unknown", non_secant
    # Contrato de la pareja (ADR 0043 §5): quien entrega su energía da
    # también el f_e del mismo estado; y G_e (force_matrix) es fija, de
    # desplazamientos pequeños. Se comprueba aquí, al crear la columna, y
    # no en el primer paso.
    if not defines_nodal_forces(el):
        raise TypeError(  # clase C: contrato del elemento (ADR 0043 §5)
            f"{type(el).__name__}(id={el.id}) define compute_stored_energy sin "
            f"compute_nodal_forces (ADR 0043 §5).")
    if getattr(el, "GEOMETRICALLY_NONLINEAR", False) and _is_interface(el):
        raise ValueError(  # clase C: contrato de las interfaces (G_e de desplazamientos pequeños)
            f"{type(el).__name__}(id={el.id}): las energías de la historia usan la matriz "
            f"G_e de desplazamientos pequeños de las interfaces; con desplazamientos "
            f"grandes no están disponibles.")
    return "known", []


def _stored_energy_correction(plan, U: np.ndarray, trial: bool) -> float:
    """``Σ_e (E_e − ½·u_e·f_e)`` de los elementos que entregan su energía (su
    ``OutputPlan``): lo que hay que sumar a ``½·U·F_int`` para tener ``Σ_e
    E_e``. Los miembros de una familia, por arreglos (``energy_and_forces``,
    una pasada; ADR 0046, paso 3); los sueltos, elemento a elemento."""
    groups, loose = plan.resolve()
    total = 0.0
    for g in groups:
        fam = g.family
        E_e, f_e = fam.energy_and_forces(U, trial, g.members)
        u_e = U[fam.dof_indices[g.members]]
        total += float(np.sum(E_e - 0.5 * np.einsum("ei,ei->e", u_e, f_e)))
    for p in loose:
        el = plan.elements[p]
        u_e = U[el.get_global_dof_indices()]
        total += el.stored_energy(U, trial) - 0.5 * float(u_e @ el.nodal_forces(U, trial))
    return total


class _ElementProbe:
    """Valores de una magnitud de elemento en los elementos de un selector:
    por punto de integración (esfuerzo, deformación, variable interna) o por
    elemento (fuerza interna en un extremo)."""

    def __init__(self, writer, sel: dict, ctx: str):
        self.writer = writer
        self.var = sel["var"]
        self.component = sel.get("component")
        self.end = 0 if sel.get("end", "i") == "i" else 1
        # Punto del elemento (fracción desde el nodo i, ADR 0044 §5).
        self.at = None if sel.get("at") is None else float(sel["at"])
        self.ctx = ctx
        # Los elementos que tienen la magnitud, con las comprobaciones de la
        # lectura (:func:`probe_elements`; ADR 0049, paso 5b).
        ok, problems = probe_elements(writer.domain, sel, ctx, writer.context)
        if problems:
            raise InvalidParameterError.from_problems(problems)
        self.elements = ok
        if self.var in _POINT_VARS:
            # Sólidos (acceso de las dos medidas) o barras: la rama, por el
            # predicado (una sonda tiene una sola dimensión).
            self._solid = all(has_solid_point_output(el) for el in ok)

    def branch_copy(self, writer) -> "_ElementProbe":
        """La sonda del escritor hijo ``writer`` de una rama (ADR 0048 punto
        10): la misma selección ya resuelta, sin repetir sus comprobaciones,
        leyendo el hijo (sus cargas y sus fuerzas del instante). No guarda
        estado en marcha; si un día lo guarda (una caché), se copia aquí, no
        se comparte con la línea principal (revisión del diff del paso C-ii,
        hallazgo 3). Una caché que se valida sola contra las familias
        vigentes, como su plan de lectura (``OutputPlan``), sí se comparte: no
        guarda nada de una corrida (revisión del diff del paso 3 del ADR 0046,
        hallazgo 10)."""
        other = copy.copy(self)
        other.writer = writer
        return other

    # -- valores -------------------------------------------------------------
    def values(self, U, factor, trial: bool) -> np.ndarray:
        if self.var in FORCE_COMPONENTS:
            # Las del instante, con la carga del paso: constante de las etapas
            # anteriores más factor veces la que crece (ADR 0026 §5, 0027); las
            # mismas que escribe el VTK (ADR 0044 §5).
            forces = self.writer.step_forces(U, factor)
            out = []
            for el in self.elements:
                ef = forces[el.id]
                if self.at is None:
                    out.append(float(ef.components[self.var][self.end]))
                else:
                    along = self.writer.forces_along(el, ef, U, factor, self.at)
                    out.append(float(along.components[self.var][0]))
            return np.array(out)
        if self.var in _POINT_VARS and self._solid:
            # Acceso único de las dos medidas de los sólidos (serie H3): σ o
            # Cauchy y PK2 en seis componentes (σ_zz del material en 2D), ε o
            # Almansi y Green-Lagrange; todas las familias por arreglos y
            # después los sueltos. Sólo la medida que lee la sonda.
            stresses = self.var in STRESS_VARS
            groups, loose = self.plan.resolve()
            parts = [g.family.output_point_fields(U, g.rows, trial, stresses=stresses,
                                                  strains=not stresses) for g in groups]
            parts += [self.elements[p].output_point_fields(U, trial, stresses=stresses,
                                                           strains=not stresses) for p in loose]
            return _point_component(parts, self.var, self.component)
        if self.var in INTERFACE_VARS:
            return self._interface_values(U, trial)
        if self.var in STRESS_VARS:
            # Barras y cables: el esfuerzo axial, en el tensor [σ, 0, 0, 0, 0, 0].
            return _stress_component(_axial_six(self._axial_stresses(U, trial)), self.component)
        return self._state_values(U, trial)

    def _interface_values(self, U, trial: bool) -> np.ndarray:
        """Salto o tracción local de las interfaces de la sonda: el salto, de
        ``U`` (cinemática, como la deformación); la tracción, del estado con
        que el análisis equilibró el paso, por el acceso único del esfuerzo
        por punto (ADR 0048, paso C)."""
        out = []
        for el in self.elements:
            k = el.jump_components().index(self.component)
            if self.var == "jump":
                out.append(np.asarray(el.jumps(el.get_local_displacements(U)))[:, k])
            else:
                out.append([float(t[k]) for t in el.output_point_stresses(U, trial)])
        return np.concatenate([np.asarray(v, dtype=float).reshape(-1) for v in out])

    def _axial_stresses(self, U, trial: bool) -> np.ndarray:
        """El esfuerzo axial ``(P,)`` de las barras y los cables de la sonda,
        en ejes locales, por el acceso único del esfuerzo por punto (ADR 0048,
        paso C): las familias por arreglos y después los sueltos."""
        groups, loose = self.plan.resolve()
        parts = [np.asarray(g.family.output_point_stresses(U, g.rows, trial),
                            dtype=float).reshape(-1) for g in groups]
        parts += [np.asarray(s, dtype=float).reshape(-1) for p in loose
                  for s in self.elements[p].output_point_stresses(U, trial)]
        return np.concatenate(parts) if parts else np.zeros(0)

    def _state_values(self, U, trial: bool) -> np.ndarray:
        """La variable interna escalar de la sonda en cada punto: de los
        arreglos de estado de las familias y, en los sueltos, de las variables
        de cada punto (las de la base, Diálogo de Quad4TL, Q16 (d))."""
        groups, loose = self.plan.resolve()
        parts = []
        for g in groups:
            fam = g.family
            S = fam.state.S_trial if trial else fam.state.S_committed
            k = fam.schema.names.index(self.var)
            parts.append(S[g.rows, fam.schema.offsets[k]])
        loose_out = []
        for p in loose:
            st = self.elements[p].state
            vars_ = st.vars_trial if trial else st.vars
            loose_out.extend(float(vars_[g][self.var]) for g in range(st.num_ip))
        return np.concatenate([*(np.asarray(v, dtype=float).reshape(-1) for v in parts),
                               np.asarray(loose_out, dtype=float)])

    @property
    def plan(self) -> OutputPlan:
        """Plan de lectura por familias de sus elementos (el auxiliar único,
        ``OutputPlan``): se rehace solo si una familia se libera o un elemento
        suelto gana familia. Una copia de rama comparte el de la línea
        principal (sólo es una caché de la selección)."""
        plan = getattr(self, "_output_plan", None)
        if plan is None:
            plan = self._output_plan = OutputPlan(self.elements)
        return plan




class _ZoneEnergy:
    """Energías de un conjunto de elementos (``energy`` con ``elements``).

    Con la fuerza interna de cada elemento ``f_e`` del estado con que el
    análisis equilibró el paso, las mismas fórmulas que las del modelo
    completo restringidas a la zona:

    - trabajo ``W_n = W_{n−1} + ½ Σ_e (f_e,n + f_e,n−1)·(u_e,n − u_e,n−1)``:
      el que recibe el material de la zona, ``∫∫σ:dε dV``; para todo el
      modelo es el trabajo externo;
    - energía elástica ``E_n = Σ_e E_e``: ``½·u_e·f_e`` (materiales que
      descargan por la secante), o la que entrega el elemento
      (``stored_energy``, ADR 0043 §5);
    - energía disipada ``D_n = W_n − E_n``.

    La suma sobre una partición del modelo da las energías del modelo
    completo (hasta el redondeo). Sólo sólidos isoparamétricos (cinemática
    compilada, ``BATCH_KINEMATICS``) y elementos de interfaz. La fuerza
    interna depende de la cinemática (ADR 0046 punto 7, corregido en el paso
    3): con cinemática lineal es ``f_e = G_e·σ_e`` con ``G_e = [w_g·detJ_g·
    s·B_gᵀ]`` fija (``s``: espesor en 2D) y, en una interfaz, ``G_e·t_e``
    (``force_matrix``; su energía la da la ley); con cinemática no lineal (los
    sólidos en Lagrangiano total), ``G_e`` no es fija: ``f_e = Σ_g B_L(F)ᵀ·S·
    dV₀`` y ``E_e = Σ_g ½·S:E·dV₀`` del elemento (``nodal_forces`` y
    ``stored_energy``; sobre una base capturada, su desarrollo de Taylor). Los
    marcos y barras corrotacionales no entran (no son sólidos
    isoparamétricos; su exclusión ya no depende de ``G_e``, anotado en el ADR
    0046 como mejora posible).
    """

    def __init__(self, writer, sel: dict, ctx: str, which: str):
        self.which = which
        # La zona con las comprobaciones de la lectura (:func:`zone_elements`;
        # ADR 0049, paso 5b).
        elements, known, problems = zone_elements(writer.domain, sel, ctx, which)
        if problems:
            raise InvalidParameterError.from_problems(problems)
        groups: dict = {}
        for el in elements:
            if _is_interface(el):
                key = (type(el), el.force_matrix().shape)
            else:
                pts, w = el.batch_quadrature()
                key = (type(el), pts.shape, len(el.get_global_dof_indices()))
            groups.setdefault(key, []).append(el)
        known_ids = {id(el) for el in known}
        self.groups = [_ZoneGroup(members, known_ids) for members in groups.values()]
        for g in self.groups:
            if np.any(g.zone_stresses(trial=False) != 0.0):
                # Lee el estado de las familias del ensamblador: se queda en el
                # escritor, antes de calcular (ADR 0049, paso 5b).
                raise InvalidParameterError(f"{ctx}: la zona tiene esfuerzos iniciales: sus "
                                            f"energías no se pueden obtener de ½·u·f_int.")
        self.W = 0.0
        # Copia de una rama (:meth:`branch_copy`): ``(W, E)`` de su primera
        # fila, la base; ``None`` hasta escribirla. ``False`` en la línea
        # principal.
        self._branch_energy = False

    def branch_copy(self) -> "_ZoneEnergy":
        """La zona de un escritor hijo (una perturbación; ADR 0048 punto 10):
        con el trabajo acumulado y el último estado del trapecio de ésta, sin
        repetir sus comprobaciones (con la etapa base, sus esfuerzos no son
        nulos: revisión del plan del paso C, hallazgo 3; teórico, hallazgo 4).
        Su energía almacenada es la del modelo linealizado, como la del modelo
        completo de la rama (``E = E_b + (W − W_b)``)."""
        other = copy.copy(self)
        other.groups = [copy.copy(g) for g in self.groups]
        for g in other.groups:
            g.f_prev, g.u_prev = np.array(g.f_prev, copy=True), np.array(g.u_prev, copy=True)
        other._branch_energy = None
        return other

    def value(self, U: np.ndarray, trial: bool) -> float:
        E = 0.0
        # En una rama la energía almacenada sólo se calcula en su primera fila
        # (la base); después es E_b + (W − W_b) (revisión del arquitecto del
        # plan del paso 3, hallazgo 11). El trabajo no la necesita.
        first_branch_row = self._branch_energy is None
        need_energy = self.which != "external_work" and (
            first_branch_row or self._branch_energy is False)
        for g in self.groups:
            u = U[g.dofs]
            if g.G is None:
                # Cinemática no lineal: f_e y E_e del elemento en una pasada.
                E_e, f = g.energy_and_forces(U, trial, need_energy)
            else:
                f = np.einsum("mij,mj->mi", g.G, g.zone_stresses(trial))
            self.W += 0.5 * float(np.sum((f + g.f_prev) * (u - g.u_prev)))
            if not need_energy:
                pass
            elif g.G is None:
                E += float(np.sum(E_e))
            elif g.stored.any():
                # Los que entregan su energía almacenada (ADR 0043 §5).
                E += 0.5 * float(np.sum(u[~g.stored] * f[~g.stored]))
                E += sum(el.stored_energy(U, trial)
                         for el, s in zip(g.members, g.stored) if s)
            else:
                E += 0.5 * float(np.sum(u * f))
            g.f_prev, g.u_prev = f, u
        if first_branch_row:
            self._branch_energy = (self.W, E)          # la primera fila: la base
        elif self._branch_energy is not False:
            W_b, E_b = self._branch_energy
            E = E_b + (self.W - W_b)
        return {"external_work": self.W, "elastic": E, "dissipated": self.W - E}[self.which]


def _is_interface(el) -> bool:
    """Elemento de salto local con ``f_e = G_e·t_e`` (ADR 0043): ``JUMP``
    implica ``LocalJumpElement`` (lo exige el barrido de elementos)."""
    return point_quantity(el).kind == JUMP


class _ZoneGroup:
    """Elementos de una zona con la misma clase y regla de integración:
    ``f_e = G_e·σ_e`` con ``G_e = [w_g·detJ_g·s·B_gᵀ]`` fijo (cinemática
    lineal) y ``σ_e`` los esfuerzos de sus puntos en fila; en una interfaz,
    ``G_e = [m_g·(W·R·B)_gᵀ]`` y ``σ_e`` las tracciones. Con cinemática no
    lineal (``GEOMETRICALLY_NONLINEAR``) no hay ``G_e`` fija (``G`` es
    ``None``; tampoco se forma: 0.9 GB con 10⁵ ``Hex8``, *calculado* por el
    arquitecto): ``f_e`` y ``E_e`` son ``nodal_forces`` y ``stored_energy``
    del elemento (:meth:`energy_and_forces`). ``stored[m]``: el miembro ``m``
    entrega su energía almacenada."""

    def __init__(self, members: list, stored_ids=frozenset()):
        self.members = members
        self.stored = np.array([id(el) in stored_ids for el in members], dtype=bool)
        el0 = members[0]
        cls = type(el0)
        self.dofs = np.array([el.get_global_dof_indices() for el in members], dtype=np.int64)
        n_dof = self.dofs.shape[1]
        self.plan = OutputPlan(members)
        if _is_interface(el0):
            G = np.array([el.force_matrix() for el in members])
            self.n_flat = G.shape[2]
        elif getattr(cls, "GEOMETRICALLY_NONLINEAR", False):
            G = None
            self.n_flat = len(el0.batch_quadrature()[0]) * int(el0.STRAIN_DIM)
        else:
            pts, w = el0.batch_quadrature()
            n_sig = int(el0.STRAIN_DIM)
            scale_attr = getattr(cls, "BATCH_SCALE", None)
            B = np.zeros((n_sig, n_dof))
            G = np.zeros((len(members), n_dof, len(pts) * n_sig))
            for m, el in enumerate(members):
                coords = np.ascontiguousarray(el.get_coordinate_matrix(), dtype=np.float64)
                s = 1.0 if scale_attr is None else float(getattr(el, scale_attr))
                # La regla de cada elemento (dos de la misma clase pueden tener
                # reglas distintas con el mismo número de puntos).
                pts_e, w_e = el.batch_quadrature()
                for g, (pt, wg) in enumerate(zip(pts_e, w_e)):
                    detJ = cls.BATCH_KINEMATICS(np.ascontiguousarray(pt), coords, B)
                    G[m, :, g * n_sig:(g + 1) * n_sig] = (wg * detJ * s) * B.T
            self.n_flat = G.shape[2]
        self.G = G
        self.f_prev = np.zeros((len(members), n_dof))
        self.u_prev = np.zeros((len(members), n_dof))

    def energy_and_forces(self, U: np.ndarray, trial: bool, energy: bool = True):
        """``(E_e, f_e)`` de los miembros de cinemática no lineal: los de una
        familia, por arreglos (``Family.energy_and_forces``, una pasada; ADR
        0046, paso 3); los sueltos, elemento a elemento. ``E_e`` es ``None``
        sin ``energy``."""
        groups, loose = self.plan.resolve()
        n = len(self.members)
        f = np.zeros((n, self.dofs.shape[1]))
        E = np.zeros(n) if energy else None
        for g in groups:
            E_g, f_g = g.family.energy_and_forces(U, trial, g.members, energy)
            f[g.positions] = f_g
            if energy:
                E[g.positions] = E_g
        for m in loose:
            el = self.members[m]
            f[m] = el.nodal_forces(U, trial)
            if energy:
                E[m] = el.stored_energy(U, trial)
        return E, f

    def zone_stresses(self, trial: bool) -> np.ndarray:
        """``σ_e`` en fila de cada miembro de la zona: el registro de prueba (o
        confirmado) que dejó la evaluación del escritor en ``U`` (ADR 0038). No
        pasa por el acceso único de la salida (paso C del ADR 0048): la energía
        necesita ``f_e = G_e·σ_e`` de esa misma evaluación (con cinemática no
        lineal, ``f_e`` es ``nodal_forces``: :meth:`energy_and_forces`). Lo lee
        también la comprobación de esfuerzos iniciales de la zona."""
        groups, loose = self.plan.resolve()
        out = np.zeros((len(self.members), self.n_flat))
        for g in groups:
            fam = g.family
            sig = fam.state.sig_trial if trial else fam.state.sig_committed
            out[g.positions] = sig[g.rows].reshape(len(g.positions), self.n_flat)
        for m in loose:
            st = self.members[m].state
            s = st.stresses_trial if trial else st.stresses
            out[m] = np.concatenate([np.atleast_1d(np.asarray(x, dtype=float)) for x in s])
        return out




#: Columna de cada componente en las seis del Voigt 3D del proyecto
#: ``[xx, yy, zz, xy, yz, xz]`` (esfuerzo y deformación).
_COLUMNS = {"xx": 0, "yy": 1, "zz": 2, "xy": 3, "yz": 4, "xz": 5}


def _point_component(parts, var: str, component: str) -> np.ndarray:
    """Componente o invariante de la medida ``var`` de los puntos de ``parts``
    (``PointFields`` del acceso único), por la tabla única
    ``POINT_FIELD_OF``: una variable que no está es error, nunca otra medida en
    su lugar (revisión del arquitecto del plan del gemelo del esfuerzo,
    hallazgo 2)."""
    from solidum.core.point_fields import POINT_FIELD_OF, point_field
    values = np.vstack([point_field(p, var) for p in parts])
    if POINT_FIELD_OF[var][0] == "strain_measures":
        return _strain_component(values, [p.strain_measures for p in parts], component)
    return _stress_component(values, component)


def _strain_component(e6: np.ndarray, strains, component: str) -> np.ndarray:
    """Componente o mayor principal de la deformación ``e6`` ``(P, 6)`` de los
    puntos de ``strains`` (``PointStrains``), en el Voigt del proyecto
    (cortante *engineering*). La principal, con la función única de la salida
    (``max_principal_strains``): en 2D, la del plano, por la bandera
    ``planar`` del acceso (revisión del arquitecto del plan del acceso a la
    deformación, hallazgo 9)."""
    from solidum.math.finite_strain import max_principal_strains
    if component == "max_principal":
        planar = np.concatenate([np.full(s.strain.shape[0], s.planar) for s in strains])
        return max_principal_strains(e6, planar)
    return e6[:, _COLUMNS[component]]


def _unread_stress_reason(el, dim) -> str:
    """Por qué la historia no sabe leer el esfuerzo por punto de ``el`` (ni
    sólido de la salida ni barra que guarda su esfuerzo) y qué falta."""
    name = f"{type(el).__name__}(id={el.id})"
    if dim == 1:
        return (f"{name} convierte su estado para la salida (compute_point_output): la historia "
                f"lee el esfuerzo de las barras del registro, y una barra que convierte su "
                f"estado (Cauchy y PK2) no tiene todavía su contrato de point_output ni su regla "
                f"en core/point_fields.py; defínalos antes de registrar su esfuerzo.")
    if dim in (3, 6):
        return (f"{name} tiene esfuerzo por punto de {dim} componentes, pero no es un sólido de "
                f"la salida (has_solid_point_output: magnitud STRAIN de 3 o 6 componentes con "
                f"compute_gauss_state): defina compute_gauss_state para que la historia lea su "
                f"esfuerzo por el acceso único output_point_fields.")
    return (f"{name} tiene esfuerzo por punto de {dim} componentes: la salida de los sólidos "
            f"conoce el Voigt de 3 o 6 componentes; la regla de otra dimensión va en "
            f"core/point_fields.py (y sus componentes, en _VOIGT de la historia).")


def _axial_six(sigma: np.ndarray) -> np.ndarray:
    """``(P, 6)`` ``[σ, 0, 0, 0, 0, 0]`` del esfuerzo axial ``(P,)`` de una
    barra o un cable (el tensor de un esfuerzo uniaxial)."""
    out = np.zeros((sigma.shape[0], 6))
    out[:, 0] = sigma
    return out


def _stress_component(s6: np.ndarray, component: str) -> np.ndarray:
    """Componente o invariante del esfuerzo ``s6`` ``(P, 6)`` en el Voigt del
    proyecto: una columna, o Von Mises y la principal mayor del tensor
    completo (en 2D, con σ_zz; en las barras, el uniaxial). La función única de
    la historia para sólidos y barras (revisión del arquitecto del plan del
    gemelo del esfuerzo, hallazgo 11)."""
    if component in _COLUMNS:
        return s6[:, _COLUMNS[component]]
    if component not in ("mises", "max_principal"):
        raise ValueError(f"Componente de esfuerzo {component!r} desconocida: se admiten "
                         f"{sorted(_COLUMNS)}, 'mises' y 'max_principal'.")
    T = np.zeros((s6.shape[0], 3, 3))
    T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = s6[:, 0], s6[:, 1], s6[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = s6[:, 3]
    T[:, 1, 2] = T[:, 2, 1] = s6[:, 4]
    T[:, 0, 2] = T[:, 2, 0] = s6[:, 5]
    if component == "max_principal":
        return np.linalg.eigvalsh(T)[:, -1]
    dev = T - np.trace(T, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3.0
    return np.sqrt(1.5 * np.einsum("pij,pij->p", dev, dev))
