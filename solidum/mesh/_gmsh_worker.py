"""Mallado con Gmsh en un proceso propio (ADR 0035, punto 8).

Lo lanza :func:`solidum.mesh.gmsh_geometry.mesh_from_geometry` con
``python -P _gmsh_worker.py <pedido.json> <respuesta.json>``: cada mallado
empieza con un Gmsh nuevo. Gmsh guarda el estado de su lector del ``.geo``
en variables globales de la biblioteca, que ni ``finalize`` ni ``clear``
reinician: tras un ``.geo`` con un error de sintaxis, las lecturas
siguientes del mismo proceso fallan con errores que no son de su archivo
(*medido* en 4.15.2 y 5.0.0).

Sólo importa la biblioteca estándar (una prueba lo vigila: importar Solidum
aquí costaría 0.7 s por mallado) y Gmsh, cargado desde el archivo que halló
el proceso que lo lanza (``pedido["gmsh"]``), para que los dos usen el
mismo. No lee la configuración personal de Gmsh (``gmshrc``,
``gmsh-options``): la malla depende sólo del ``.geo`` y del YAML. Termina
si muere el proceso de Solidum (``pedido["pid"]``), para no seguir mallando
sin nadie que espere la malla.

Respuesta: ``{"version", "used"}`` si malló; ``{"error": "read" | "mesh",
"detail"}`` si Gmsh no pudo leer o mallar; ``{"error": "empty"}`` si el
``.geo`` no define superficies ni volúmenes. Cualquier otro fallo termina
el proceso sin respuesta, con su traza en la salida de errores.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import threading
import time


def _load_gmsh(origin: str):
    spec = importlib.util.spec_from_file_location("gmsh", origin)
    module = importlib.util.module_from_spec(spec)
    sys.modules["gmsh"] = module
    spec.loader.exec_module(module)
    return module


def _on_parent_death(pid: int, folder: str) -> None:
    """Termina este proceso cuando muere el de Solidum (``pid``) y borra la
    carpeta temporal del mallado, que ya nadie borraría. ``pid`` no es
    siempre el padre directo: en Windows, el ``python.exe`` de un entorno
    virtual es un lanzador que arranca el intérprete en otro proceso."""
    def finish():
        shutil.rmtree(folder, ignore_errors=True)
        os._exit(3)

    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        synchronize, infinite = 0x00100000, 0xFFFFFFFF
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            finish()                      # ya no existe: nadie espera la malla

        def watch():
            kernel32.WaitForSingleObject(handle, infinite)
            finish()
    else:
        direct = os.getppid() == pid

        def alive() -> bool:
            if direct:                    # sin el riesgo de un pid reutilizado
                return os.getppid() == pid
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:       # existe, aunque sea de otro usuario
                return True
            return not _zombie(pid)

        def _zombie(pid: int) -> bool:
            """Un proceso que terminó y que su padre no ha recogido sigue
            respondiendo a ``kill(pid, 0)``: en Linux, su estado en
            ``/proc`` es ``Z``. Sin ``/proc`` (macOS), no se sabe."""
            try:
                with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
                    return f.read().rsplit(")", 1)[-1].split()[:1] == ["Z"]
            except OSError:               # captura: sin /proc, o el proceso ya no existe
                return False

        def watch():
            while alive():
                time.sleep(0.5)
            finish()

    threading.Thread(target=watch, daemon=True).start()


def mesh(request: dict) -> dict:
    """Malla ``request["geometry"]`` y escribe ``request["output"]``."""
    # Los campos del pedido se leen fuera de las capturas: una clave que
    # falta es un fallo de Solidum, no un .geo que Gmsh no puede leer.
    geometry, output = request["geometry"], request["output"]
    parameters, order = request["parameters"], request["order"]
    quad, serendipity = request["element_shape"] == "quad", request["serendipity"]
    gmsh = _load_gmsh(request["gmsh"])
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        for name, value in parameters.items():
            gmsh.parser.setNumber(name, [value])
        try:
            gmsh.merge(geometry)
            gmsh.model.geo.synchronize()
        except Exception as exc:  # captura: biblioteca externa, Gmsh señala un .geo que no puede leer con Exception (esa clase exacta; otra sale sin respuesta, clase C)
            if type(exc) is not Exception:
                raise
            return {"error": "read", "detail": str(exc)}
        if quad:
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
            gmsh.option.setNumber("Mesh.Algorithm", 8)          # Frontal-Delaunay para cuadriláteros
            gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
        dim = max((d for d, _ in gmsh.model.getEntities()), default=0)
        if dim < 2:
            return {"error": "empty"}
        try:
            gmsh.model.mesh.generate(dim)
            if order == 2:
                gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1 if serendipity else 0)
                gmsh.model.mesh.setOrder(2)
        except Exception as exc:  # captura: biblioteca externa, Gmsh señala una geometría que no puede mallar con Exception (esa clase exacta; otra sale sin respuesta, clase C)
            if type(exc) is not Exception:
                raise
            return {"error": "mesh", "detail": str(exc)}
        gmsh.write(output)
        used = {k: float(gmsh.parser.getNumber(k)[0]) for k in parameters}
        return {"version": gmsh.__version__, "used": used}
    finally:
        gmsh.finalize()


def main(argv: list[str]) -> None:
    with open(argv[1], encoding="utf-8") as f:
        request = json.load(f)
    _on_parent_death(request["pid"], os.path.dirname(argv[2]))
    answer = mesh(request)
    # La respuesta aparece entera o no aparece: quien lanzó el proceso no
    # puede leer una a medias si éste se interrumpe al escribirla.
    partial = argv[2] + ".parcial"
    with open(partial, "w", encoding="utf-8") as f:
        json.dump(answer, f)
    os.replace(partial, argv[2])


if __name__ == "__main__":
    main(sys.argv)
