"""Archivos que Solidum lee o escribe fuera del YAML (ADR 0049, paso 6b-iii).

Dos reglas, una por sentido, cada una en un solo lugar:

- **Escribir** (:func:`ensure_folder`): la carpeta de un archivo de salida que
  no existe se crea y se dice en una línea del registro (decisión del usuario
  D12 del ADR 0049). La usan los resultados (``output.file_name``), la
  historia (``output.history.file``), la malla generada con Gmsh
  (``mesh.output``) y las figuras.
  Lo que impide crearla (la ruta pasa por un archivo) lo dice la lectura,
  con su clave (:func:`folder_problem`).
- **Leer una malla** (:func:`read_mesh_file`): un archivo de malla o de
  resultados que meshio no puede leer (cortado, vacío, con basura) es un dato
  inválido, con el archivo y la causa probable. meshio señala algunos de esos
  fallos con ``sys.exit(1)``: sin esta captura, el proceso terminaría sin
  mensaje de Solidum, y un guion que llama al API moriría con él.
"""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path

from solidum.core.errors import InvalidParameterError
from solidum.logging import get_logger

_log = get_logger("files")


def blocking_file(folder) -> Path | None:
    """El archivo que impide crear la carpeta ``folder``: ella misma o la
    más cercana de las que la contienen que ya existe, si no es una carpeta;
    ``None`` si nada lo impide por esa razón."""
    folder = Path(folder)
    for path in (folder, *folder.parents):
        if path.exists():
            return None if path.is_dir() else path
    return None


def _shown(path: Path, base) -> str:
    """``path`` relativo a ``base`` si está debajo de ella; si no, entero."""
    try:
        return Path(path).relative_to(Path(base)).as_posix()
    except ValueError:  # captura: fuera de ``base``, se muestra la ruta entera
        return str(path)


def folder_problem(path, base, where: str) -> str | None:
    """Problema, al leer, de la carpeta del archivo de salida ``path``
    (relativo a ``base``, la carpeta del YAML; ADR 0049, D12): la que
    :func:`ensure_folder` no podría crear porque su ruta pasa por un archivo.
    La llaman la lectura y ``solidum-post`` con el lugar de la clave, antes de
    calcular (revisión del diff del paso 6b-iii-a, AB1)."""
    path = Path(path)
    full = path if path.is_absolute() else Path(base) / path
    blocking = blocking_file(full.parent)
    if blocking is None:
        return None
    return (f"{where}: no se puede crear la carpeta de '{path.as_posix()}': "
            f"'{_shown(blocking, base)}' es un archivo, no una carpeta.")


def ensure_folder(folder) -> None:
    """Crea la carpeta ``folder`` (y las que le faltan por encima) si no
    existe, con una línea del registro. Un camino que no puede ser una carpeta
    (un archivo con ese nombre, sin permiso) es un dato inválido; el caso del
    archivo ya lo dice la lectura con su clave (:func:`folder_problem`)."""
    folder = Path(folder)
    if folder.is_dir():
        return
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:  # captura: un archivo con el nombre de la carpeta o sin permiso: dato inválido
        blocking = blocking_file(folder)
        why = (f"'{_shown(blocking, Path.cwd())}' es un archivo, no una carpeta"
               if blocking is not None else (exc.strerror or str(exc)))
        raise InvalidParameterError(
            f"no se puede crear la carpeta de salida '{_shown(folder, Path.cwd())}': {why}."
        ) from None
    _log.info(f"Carpeta creada: {_shown(folder, Path.cwd())}")


def read_mesh_file(path, file_format: str | None = None, what: str = "la malla",
                   where: str | None = None):
    """``meshio.read`` de ``path``; si meshio no puede leerlo, un
    :class:`InvalidParameterError` con el archivo y la causa probable.
    ``what`` nombra el archivo en el texto (``la malla``, ``los resultados``);
    ``where``, si se da, es el lugar en el YAML que lo nombra (``mesh``).

    meshio escribe en la consola sus propias líneas al fallar («Error:
    Couldn't read file …»): se recogen para que el usuario vea sólo el
    mensaje de Solidum, con la causa de meshio como detalle cuando es suya
    (``ReadError``), no la de una excepción interna de Python (revisión del
    diff del paso 6b-iii-a, AB6a y AB6b)."""
    import meshio

    name = os.path.basename(os.fspath(path))
    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(io.StringIO()):
            return meshio.read(os.fspath(path), file_format=file_format)
    except FileNotFoundError:
        raise
    # meshio señala un archivo que no puede leer con ``sys.exit(1)``
    # (``SystemExit``, después de escribir la causa) o con una excepción propia
    # o de Python (``ReadError``, ``ValueError`` de un archivo cortado).
    except (SystemExit, Exception) as exc:  # captura: biblioteca externa, meshio no distingue el archivo ilegible de otros fallos
        if isinstance(exc, meshio.ReadError):
            detail = str(exc)
        elif isinstance(exc, SystemExit):
            detail = next((line.strip() for line in said.getvalue().splitlines()
                           if line.strip()), "")
        else:
            detail = ""
        detail = f" Detalle de meshio: {detail}" if detail else ""
        place = f"{where}: " if where else ""
        raise InvalidParameterError(
            f"{place}no se puede leer {what} '{name}': el archivo está incompleto o dañado, o "
            f"no es del formato esperado.{detail}") from None
