"""Mallado con Gmsh desde un archivo de geometría ``.geo`` (ADR 0035).

El YAML declara la geometría y las opciones de la malla; Solidum llama a Gmsh,
escribe el ``.msh`` y lo lee con :class:`solidum.utils.gmsh_parser.GmshParser`.
Así un estudio de malla (h = 10, 5, 2.5 mm) o el paso de primer a segundo
orden es cambiar un dato del YAML, y el modelo es reproducible.

Parámetros del ``.geo``: el archivo los declara con su valor por omisión,
``DefineConstant[ h = 10 ];``, y ``parameters`` del YAML los sobrescribe
(``gmsh.parser.setNumber`` antes de ``gmsh.merge``; ``DefineConstant`` conserva
el valor ya definido).

Gmsh es una dependencia opcional (``pip install gmsh`` o el grupo ``mesh`` de
Solidum): sólo se usa al mallar, en un proceso propio por mallado
(:mod:`solidum.mesh._gmsh_worker`, ADR 0035, punto 8).
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from solidum.core.errors import InvalidParameterError, missing_dependency_text
from solidum.logging import get_logger
from solidum.utils.files import ensure_folder, folder_problem

_log = get_logger("mesh.gmsh")

# Claves admitidas en el bloque ``mesh`` del YAML cuando se malla desde la geometría.
GEOMETRY_KEYS = ("geometry", "parameters", "order", "element_shape", "serendipity", "output")


@dataclass
class GeometryMeshOptions:
    """Opciones de la malla generada desde un ``.geo``.

    Attributes
    ----------
    geometry : Path
        Archivo ``.geo`` de Gmsh.
    parameters : dict[str, float]
        Valores de los parámetros del ``.geo`` (``DefineConstant``).
    order : int
        1 (elementos lineales) o 2 (cuadráticos).
    element_shape : str
        ``"tri"`` (triángulos y tetraedros, por omisión) o ``"quad"``
        (recombinación en cuadriláteros; en 3D, los hexaedros los define el
        ``.geo`` con mallas transfinitas y ``Recombine``).
    serendipity : bool
        Con ``order = 2``: ``True`` (por omisión) da cuadriláteros de 8 nodos y
        hexaedros de 20 (``Quad8``, ``Hex20``); ``False``, de 9 y 27.
    output : Path
        ``.msh`` que se escribe.
    """
    geometry: Path
    output: Path
    parameters: dict = field(default_factory=dict)
    order: int = 1
    element_shape: str = "tri"
    serendipity: bool = True


def validate_geometry_block(block: dict, ctx: str = "mesh", base_dir=None) -> list[str]:
    """Errores de forma del bloque ``mesh`` con ``geometry`` (sin abrir Gmsh).
    Con ``base_dir`` (la carpeta del YAML), también la carpeta de ``output``
    que no se podría crear (D12 del ADR 0049; revisión del diff del paso
    6b-iii-a, AB1)."""
    errors = []
    unknown = set(block) - set(GEOMETRY_KEYS)
    if unknown:
        errors.append(f"{ctx}: claves no admitidas {sorted(unknown)}; se admiten {list(GEOMETRY_KEYS)}.")
    geo = block.get("geometry")
    if not isinstance(geo, str) or not geo.lower().endswith(".geo"):
        errors.append(f"{ctx}.geometry: se esperaba la ruta de un archivo .geo, no {geo!r}.")
    params = block.get("parameters", {}) or {}
    if not isinstance(params, dict):
        errors.append(f"{ctx}.parameters: se esperaba un diccionario {{nombre: valor}}.")
    else:
        for k, v in params.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                errors.append(f"{ctx}.parameters.{k}: se esperaba un número, no {v!r}.")
    if block.get("order", 1) not in (1, 2):
        errors.append(f"{ctx}.order: se admite 1 o 2, no {block.get('order')!r}.")
    if block.get("element_shape", "tri") not in ("tri", "quad"):
        errors.append(f"{ctx}.element_shape: se admite 'tri' o 'quad', no {block.get('element_shape')!r}.")
    if not isinstance(block.get("serendipity", True), bool):
        errors.append(f"{ctx}.serendipity: se esperaba true o false.")
    out = block.get("output")
    if out is not None and (not isinstance(out, str) or not out.lower().endswith(".msh")):
        errors.append(f"{ctx}.output: se esperaba la ruta de un archivo .msh, no {out!r}.")
    elif out is not None and base_dir is not None:
        problem = folder_problem(out, base_dir, f"{ctx}.output")
        if problem:
            errors.append(problem)
    return errors


def options_from_block(block: dict, base_dir: Path) -> GeometryMeshOptions:
    geo = (base_dir / block["geometry"]).resolve()
    out = block.get("output") or geo.with_suffix(".msh").name
    return GeometryMeshOptions(
        geometry=geo, output=(base_dir / out).resolve(),
        parameters={k: float(v) for k, v in (block.get("parameters") or {}).items()},
        order=int(block.get("order", 1)), element_shape=block.get("element_shape", "tri"),
        serendipity=bool(block.get("serendipity", True)))


def _gmsh_detail(text: str) -> str:
    """El texto de Gmsh sin la ruta completa del archivo que la antecede
    (``'C:\\...\\g.geo', line 0: syntax error (un)`` → ``line 0: syntax
    error (un)``)."""
    match = re.match(r"^'[^']*',\s*(.*)$", text)
    return (match.group(1) if match else text).rstrip(".") + "."


#: Guion que malla en un proceso propio (ADR 0035, punto 8).
_WORKER = Path(__file__).with_name("_gmsh_worker.py")


def _run_worker(request: dict, folder: Path, geometry_name: str) -> dict:
    """La respuesta de :mod:`solidum.mesh._gmsh_worker` a ``request``, con
    el pedido y la respuesta en ``folder``.

    ``-P``: el proceso no antepone la carpeta del guion a sus rutas de
    importación (allí hay módulos de Solidum, no bibliotecas)."""
    asked, answered = folder / "pedido.json", folder / "respuesta.json"
    asked.write_text(json.dumps(request), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "-P", str(_WORKER), str(asked), str(answered)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        # Sin ventana de consola si quien llama no la tiene (Jupyter, pythonw).
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if answered.is_file():
        return json.loads(answered.read_text(encoding="utf-8"))
    if process.returncode == 0:
        # Sin respuesta y con código 0 sólo termina el proceso un .geo que
        # cierra Gmsh (`Exit;`, propio de un .geo para usar por lotes).
        raise InvalidParameterError(
            f"mesh.geometry: {geometry_name} cierra Gmsh antes de que Solidum lo malle "
            f"(un 'Exit;' en el .geo); quítelo.")
    lines = [s for s in process.stderr.splitlines() if s.strip()]
    last = f": {lines[-1].strip()}" if lines else ""
    raise RuntimeError(  # clase C: Gmsh se cerró sin responder; no se sabe si por el dato o por un fallo propio
        f"mesh: Gmsh terminó de forma anormal al mallar {geometry_name} "
        f"(código de salida {process.returncode}){last}")


def mesh_from_geometry(opts: GeometryMeshOptions) -> Path:
    """Malla ``opts.geometry`` con Gmsh y escribe ``opts.output``; devuelve su ruta.

    Gmsh corre en un proceso propio, uno por mallado (ADR 0035, punto 8):
    una lectura fallida de Gmsh no afecta a las siguientes de la misma
    sesión de Python."""
    try:
        spec = importlib.util.find_spec("gmsh")
    except ValueError:  # captura: 'gmsh' en sys.modules sin especificación (un sustituto); se busca el módulo en las rutas de importación
        spec = importlib.machinery.PathFinder.find_spec("gmsh")
    if spec is None or spec.origin is None:
        raise InvalidParameterError(missing_dependency_text(
            "Mallar desde un .geo", "Gmsh", "mesh",
            "genere el .msh aparte y declárelo con 'mesh: archivo.msh'"))
    if not opts.geometry.is_file():
        raise InvalidParameterError(f"mesh.geometry: no existe {opts.geometry}.")
    texto = opts.geometry.read_text(encoding="utf-8", errors="replace")
    ausentes = [k for k in opts.parameters if not re.search(rf"\b{re.escape(k)}\b", texto)]
    if ausentes:
        raise InvalidParameterError(f"mesh.parameters: {ausentes} no aparecen en {opts.geometry.name} "
                         "(¿errata? el .geo debe declararlos con DefineConstant).")
    # Sin traza si un antivirus retiene la malla temporal al borrarla.
    with tempfile.TemporaryDirectory(prefix="solidum_gmsh_", ignore_cleanup_errors=True) as tmp:
        made = Path(tmp) / "malla.msh"
        answer = _run_worker({
            "gmsh": spec.origin, "pid": os.getpid(), "geometry": str(opts.geometry),
            "output": str(made), "parameters": opts.parameters, "order": opts.order,
            "element_shape": opts.element_shape, "serendipity": opts.serendipity},
            Path(tmp), opts.geometry.name)
        error = answer.get("error")
        if error == "read":
            raise InvalidParameterError(
                f"mesh.geometry: Gmsh no puede leer {opts.geometry.name}: {_gmsh_detail(answer['detail'])}")
        if error == "empty":
            raise InvalidParameterError(f"mesh.geometry: {opts.geometry.name} no define superficies ni volúmenes.")
        if error == "mesh":
            # La causa puede ser la geometría o un parámetro (un tamaño de
            # elemento negativo): el texto nombra el bloque y los parámetros
            # (revisión del diff del paso 6b-iii-a, AB6d).
            given = ", ".join(f"{k}: {v:g}" for k, v in opts.parameters.items())
            given = f" con mesh.parameters {{{given}}}" if given else ""
            raise InvalidParameterError(
                f"mesh: Gmsh no puede mallar {opts.geometry.name}{given}: {_gmsh_detail(answer['detail'])}")
        if error is not None or "version" not in answer or not made.is_file():
            raise RuntimeError(  # clase C: el guion y quien lo lanza no coinciden en el protocolo
                f"mesh: respuesta inesperada del proceso de Gmsh al mallar {opts.geometry.name}: {answer!r}")
        # La carpeta se crea sólo con la malla hecha, como antes (D12).
        ensure_folder(opts.output.parent)
        shutil.copyfile(made, opts.output)
    _log.info(f"Malla generada con Gmsh {answer['version']} desde {opts.geometry.name} "
              f"(orden {opts.order}, {opts.element_shape}, parámetros {answer['used']}) -> {opts.output}")
    return opts.output
