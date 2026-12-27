"""Mallado desde la geometría en el YAML (ADR 0035).

``mesh: {geometry: placa.geo, parameters: {h: ...}, order: ..., element_shape: ...}``
llama a Gmsh, escribe el ``.msh`` y lo lee. Las pruebas que mallan necesitan
Gmsh (grupo opcional ``mesh``); las de validación del bloque, no.
"""
import textwrap
from pathlib import Path

import numpy as np
import pytest

import solidum  # noqa: F401
from solidum.mesh.gmsh_geometry import validate_geometry_block
from solidum.utils.yaml_parser import YamlParser, YamlValidationError

GEO = (Path(__file__).resolve().parent / "data" / "gmsh" / "placa.geo").as_posix()

_MATERIAL = """\
    materials:
      - {id: 1, type: Elastic2D, E: 200.0, nu: 0.3, hypothesis: plane_stress}
    mesh_thickness: 0.1
    """


def _parse(tmp_path, mesh_block: str):
    ruta = tmp_path / "modelo.yaml"
    ruta.write_text(textwrap.dedent(mesh_block) + textwrap.dedent(_MATERIAL), encoding="utf-8")
    return YamlParser(str(ruta)).parse()


def _tipos(dom):
    return {type(e).__name__ for e in dom.elements.values()}


def _area(dom):
    total = 0.0
    for el in dom.elements.values():
        xy = np.array([n.coordinates for n in el.nodes])[:3 if type(el).__name__.startswith("Tri") else 4]
        x, y = xy[:, 0], xy[:, 1]
        total += 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return total


# ---------------------------------------------------------------------------
# Validación del bloque (sin Gmsh)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bloque,mensaje", [
    ({"geometry": "a.geo", "orden": 2}, "claves no admitidas"),
    ({"geometry": "a.msh"}, "archivo .geo"),
    ({"geometry": "a.geo", "order": 3}, "se admite 1 o 2"),
    ({"geometry": "a.geo", "element_shape": "hex"}, "'tri' o 'quad'"),
    ({"geometry": "a.geo", "parameters": {"h": "fino"}}, "se esperaba un número"),
    ({"geometry": "a.geo", "serendipity": "si"}, "true o false"),
    ({"geometry": "a.geo", "output": "a.vtk"}, "archivo .msh"),
])
def test_validacion_del_bloque(bloque, mensaje):
    errores = validate_geometry_block(bloque)
    assert any(mensaje in e for e in errores), errores


def test_el_yaml_rechaza_un_bloque_mal_formado(tmp_path):
    with pytest.raises(YamlValidationError, match="se admite 1 o 2"):
        _parse(tmp_path, f"""\
            mesh:
              geometry: {GEO}
              order: 3
            """)


# ---------------------------------------------------------------------------
# Mallado con Gmsh
# ---------------------------------------------------------------------------

@pytest.fixture
def gmsh():
    return pytest.importorskip("gmsh")


def test_ruta_al_geo_con_los_valores_por_omision(tmp_path, gmsh):
    dom = _parse(tmp_path, f"mesh: {GEO}\n")
    assert _tipos(dom) == {"Tri3"}
    assert _area(dom) == pytest.approx(2.0, rel=1e-12)


def test_el_tamano_del_yaml_sobrescribe_el_del_geo(tmp_path, gmsh):
    grueso = _parse(tmp_path, f"""\
        mesh:
          geometry: {GEO}
          output: grueso.msh
        """)
    fino = _parse(tmp_path, f"""\
        mesh:
          geometry: {GEO}
          parameters: {{h: 0.125}}
          output: fino.msh
        """)
    assert len(fino.elements) > 8 * len(grueso.elements) / 2
    assert (tmp_path / "grueso.msh").is_file() and (tmp_path / "fino.msh").is_file()


@pytest.mark.parametrize("forma,orden,serendipito,principal,permitidos", [
    ("tri", 2, True, "Tri6", {"Tri6"}),
    ("quad", 1, True, "Quad4", {"Quad4", "Tri3"}),
    ("quad", 2, True, "Quad8", {"Quad8", "Tri6"}),
    ("quad", 2, False, "Quad9", {"Quad9", "Tri6"}),
])
def test_orden_y_forma(tmp_path, gmsh, forma, orden, serendipito, principal, permitidos):
    """La recombinación en cuadriláteros puede dejar algún triángulo."""
    dom = _parse(tmp_path, f"""\
        mesh:
          geometry: {GEO}
          parameters: {{h: 0.25}}
          order: {orden}
          element_shape: {forma}
          serendipity: {str(serendipito).lower()}
          output: m.msh
        """)
    tipos = _tipos(dom)
    assert principal in tipos and tipos <= permitidos
    assert _area(dom) == pytest.approx(2.0, rel=1e-12)


def test_grupos_fisicos_del_geo_llegan_al_modelo(tmp_path, gmsh):
    dom = _parse(tmp_path, f"""\
        mesh:
          geometry: {GEO}
          parameters: {{h: 0.25}}
          order: 2
          element_shape: quad
          output: m.msh
        boundary_conditions_by_group:
          - {{group_name: Izquierda, ux: 0.0, uy: 0.0}}
        """)
    assert {"Placa", "Izquierda", "Derecha"} <= set(dom.physical_groups)
    izq = [dom.nodes[i] for i in dom.physical_groups["Izquierda"]]
    assert izq and all(abs(n.coordinates[0]) < 1e-12 for n in izq)


def test_parametro_inexistente_en_el_geo_es_un_error(tmp_path, gmsh):
    with pytest.raises(YamlValidationError, match=r"mesh.parameters: \['hh'\] no aparecen en placa.geo"):
        _parse(tmp_path, f"""\
            mesh:
              geometry: {GEO}
              parameters: {{hh: 0.1}}
            """)


# ---------------------------------------------------------------------------
# Gmsh en un proceso propio por mallado (ADR 0035, punto 8)
# ---------------------------------------------------------------------------

DATA = Path(__file__).resolve().parent / "data" / "gmsh"


def _sin_configuracion_de_gmsh(tmp_path, monkeypatch):
    """Carpeta personal vacía: Gmsh busca allí ``gmshrc`` y ``gmsh-options``
    (``APPDATA`` en Windows, ``HOME`` en Linux). Leer un ``gmshrc`` al
    iniciar limpiaba el lector y ocultaba el fallo de la prueba siguiente."""
    casa = tmp_path / "casa"
    casa.mkdir()
    monkeypatch.setenv("APPDATA", str(casa))
    monkeypatch.setenv("HOME", str(casa))
    return casa


def test_un_geo_ilegible_no_afecta_a_los_siguientes_de_la_misma_sesion(tmp_path, gmsh, monkeypatch):
    """Tras un .geo con un error de sintaxis, Gmsh arrastra restos de su
    lector a las lecturas siguientes del mismo proceso, aunque se cierre y se
    vuelva a abrir: «syntax error (DefineConstant)», «([)», «(])» en archivos
    correctos (*medido* en Gmsh 4.15.2 y 5.0.0; CI 52025257378). Cada mallado
    corre en un proceso propio."""
    _sin_configuracion_de_gmsh(tmp_path, monkeypatch)
    malo = tmp_path / "malo.geo"
    malo.write_text("Point(1) = {0, 0, 0, 0.5};\nesto no es una geometria de Gmsh\n", encoding="utf-8")
    with pytest.raises(YamlValidationError, match=r"Gmsh no puede leer malo.geo: line 2: syntax error"):
        _parse(tmp_path, f"mesh: {malo.as_posix()}\n")
    for nombre in ("grieta.geo", "bloques.geo", "placa.geo", "placa.geo"):
        dom = _parse(tmp_path, f"mesh: {{geometry: {(DATA / nombre).as_posix()}, output: m.msh}}\n")
        assert dom.elements, nombre


def test_la_configuracion_personal_de_gmsh_no_cambia_la_malla(tmp_path, gmsh, monkeypatch):
    """Un ``gmsh-options`` en la carpeta personal (el que guarda la interfaz
    gráfica de Gmsh; ``.gmsh-options`` en Linux) no cambia la malla: depende
    sólo del .geo y del YAML. Leyéndolo, la placa pasaba de 22 a 86
    elementos (*medido*)."""
    casa = _sin_configuracion_de_gmsh(tmp_path, monkeypatch)
    bloque = f"mesh: {{geometry: {GEO}, output: m.msh}}\n"
    antes = len(_parse(tmp_path, bloque).elements)
    for nombre in ("gmsh-options", ".gmsh-options"):
        (casa / nombre).write_text("Mesh.MeshSizeFactor = 0.5;\n", encoding="utf-8")
    assert len(_parse(tmp_path, bloque).elements) == antes


def _guion_falso(tmp_path, monkeypatch, codigo: str):
    """Sustituye el guion de Gmsh por ``codigo``."""
    import solidum.mesh.gmsh_geometry as geometria
    guion = tmp_path / "guion_falso.py"
    guion.write_text(codigo, encoding="utf-8")
    monkeypatch.setattr(geometria, "_WORKER", guion)


def test_gmsh_que_termina_sin_responder_es_un_error_con_su_codigo(tmp_path, gmsh, monkeypatch):
    """Si el proceso de Gmsh se cierra sin respuesta (una caída de la
    biblioteca), el error dice el código de salida y la última línea de su
    salida de errores; no se crea la carpeta de la malla."""
    _guion_falso(tmp_path, monkeypatch, "import sys\nprint('se cayó', file=sys.stderr)\nsys.exit(7)\n")
    with pytest.raises(RuntimeError, match=r"^mesh: Gmsh terminó de forma anormal al mallar placa.geo "
                                           r"\(código de salida 7\): se cayó$"):
        _parse(tmp_path, f"mesh: {{geometry: {GEO}, output: sub/m.msh}}\n")
    assert not (tmp_path / "sub").exists()


def test_una_respuesta_que_no_es_del_protocolo_es_un_fallo_de_solidum(tmp_path, gmsh, monkeypatch):
    """Una respuesta sin error conocido y sin malla no se toma por buena: es
    un fallo de Solidum (clase C), y no se crea la carpeta de la malla
    (revisión del diff, AC2)."""
    _guion_falso(tmp_path, monkeypatch,
                 "import json, sys\njson.dump({'error': 'otro'}, open(sys.argv[2], 'w'))\n")
    with pytest.raises(RuntimeError, match=r"^mesh: respuesta inesperada del proceso de Gmsh"):
        _parse(tmp_path, f"mesh: {{geometry: {GEO}, output: sub/m.msh}}\n")
    assert not (tmp_path / "sub").exists()


def test_un_geo_que_cierra_gmsh_es_un_dato_invalido(tmp_path, gmsh):
    """``Exit;`` en el .geo (propio de un .geo para usar por lotes) cierra el
    proceso de Gmsh con código 0 y sin respuesta; antes cerraba en silencio la
    sesión de Python entera (*medido*, revisión del diff, AC6)."""
    geo = tmp_path / "por_lotes.geo"
    geo.write_text((DATA / "placa.geo").read_text(encoding="utf-8") + "\nExit;\n", encoding="utf-8")
    with pytest.raises(YamlValidationError,
                       match=r"mesh.geometry: por_lotes.geo cierra Gmsh antes de que Solidum lo malle"):
        _parse(tmp_path, f"mesh: {geo.as_posix()}\n")


def test_un_geo_sin_superficies_es_un_dato_invalido(tmp_path, gmsh):
    geo = tmp_path / "curvas.geo"
    geo.write_text("Point(1) = {0, 0, 0, 0.5};\nPoint(2) = {1, 0, 0, 0.5};\nLine(1) = {1, 2};\n",
                   encoding="utf-8")
    with pytest.raises(YamlValidationError, match=r"mesh.geometry: curvas.geo no define superficies ni volúmenes"):
        _parse(tmp_path, f"mesh: {geo.as_posix()}\n")


def test_sin_gmsh_el_mensaje_dice_como_instalarlo(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "gmsh", None)
    with pytest.raises(YamlValidationError, match=r"Mallar desde un .geo necesita Gmsh, que no está instalado"):
        _parse(tmp_path, f"mesh: {GEO}\n")


def test_el_guion_de_gmsh_solo_importa_la_biblioteca_estandar():
    """El guion corre en un proceso nuevo por mallado: importar Solidum (o
    NumPy) allí costaría 0.7 s por mallado (*medido*, revisión del diff, AC5).
    Gmsh se carga desde su archivo, no con ``import``."""
    import ast
    import sys
    from solidum.mesh import gmsh_geometry
    arbol = ast.parse(gmsh_geometry._WORKER.read_text(encoding="utf-8"))
    nombres = set()
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            nombres |= {a.name.split(".")[0] for a in nodo.names}
        elif isinstance(nodo, ast.ImportFrom):
            nombres.add((nodo.module or "").split(".")[0] if nodo.level == 0 else ".")
    assert nombres and nombres <= set(sys.stdlib_module_names), nombres - set(sys.stdlib_module_names)


def test_el_proceso_de_gmsh_termina_si_muere_solidum(tmp_path):
    """Si el proceso de Solidum muere a la fuerza (reiniciar el núcleo de
    Jupyter, el límite de tiempo del CI), el de Gmsh no sigue mallando: se
    cierra y borra su carpeta temporal (antes seguía y dejaba la malla en la
    carpeta temporal, *medido*; revisión del diff, AC3). Un Gmsh falso que se
    queda dormido al cargarse; no hace falta Gmsh."""
    import json
    import subprocess
    import sys
    import time
    from solidum.mesh import gmsh_geometry
    dormido = tmp_path / "gmsh_dormido.py"
    dormido.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    solidum_proceso = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])
    carpeta = tmp_path / "mallado"
    carpeta.mkdir()
    pedido = carpeta / "pedido.json"
    pedido.write_text(json.dumps({
        "gmsh": str(dormido), "pid": solidum_proceso.pid, "geometry": "x.geo",
        "output": str(carpeta / "malla.msh"), "parameters": {}, "order": 1,
        "element_shape": "tri", "serendipity": True}), encoding="utf-8")
    inicio = time.perf_counter()
    guion = subprocess.run([sys.executable, "-P", str(gmsh_geometry._WORKER), str(pedido),
                            str(carpeta / "respuesta.json")], capture_output=True, timeout=50)
    duracion = time.perf_counter() - inicio
    solidum_proceso.wait()
    assert guion.returncode == 3, guion.stderr
    assert duracion < 30                      # el Gmsh falso duerme 60 s
    assert not carpeta.exists()


def test_el_proceso_de_gmsh_termina_si_muere_el_proceso_que_lo_lanzo(tmp_path):
    """El caso real: muere el proceso de Solidum que lanzó el mallado (su
    padre, salvo el lanzador del entorno virtual en Windows). En Linux lo ve
    porque cambia su padre; la prueba anterior, con un proceso que no es su
    padre, ejercita el otro camino (el CI de Linux falló en ella: el proceso
    muerto sin recoger, un zombi, seguía respondiendo como vivo). El proceso
    de Gmsh no es hijo de la prueba: se observa que borra su carpeta."""
    import json
    import subprocess
    import sys
    import time
    from solidum.mesh import gmsh_geometry
    dormido = tmp_path / "gmsh_dormido.py"
    dormido.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    carpeta = tmp_path / "mallado"
    carpeta.mkdir()
    pedido = carpeta / "pedido.json"
    lanzador = tmp_path / "solidum_falso.py"
    lanzador.write_text(
        "import json, os, subprocess, sys, time\n"
        "gmsh, pedido, respuesta, guion = sys.argv[1:5]\n"
        "with open(pedido, 'w', encoding='utf-8') as f:\n"
        "    json.dump({'gmsh': gmsh, 'pid': os.getpid(), 'geometry': 'x.geo',\n"
        "               'output': os.path.join(os.path.dirname(pedido), 'malla.msh'),\n"
        "               'parameters': {}, 'order': 1, 'element_shape': 'tri',\n"
        "               'serendipity': True}, f)\n"
        "subprocess.Popen([sys.executable, '-P', guion, pedido, respuesta],\n"
        "                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "time.sleep(1)\n"
        "os._exit(0)\n", encoding="utf-8")
    inicio = time.perf_counter()
    subprocess.run([sys.executable, str(lanzador), str(dormido), str(pedido),
                    str(carpeta / "respuesta.json"), str(gmsh_geometry._WORKER)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    while carpeta.exists() and time.perf_counter() - inicio < 30:   # el Gmsh falso duerme 60 s
        time.sleep(0.2)
    assert not carpeta.exists()


def test_un_fallo_que_no_es_de_gmsh_no_se_toma_por_un_geo_ilegible(tmp_path):
    """Gmsh señala con ``Exception`` (esa clase exacta) el .geo que no puede
    leer; cualquier otra excepción en la lectura es un fallo de Solidum y el
    guion termina sin respuesta (clase C), no con «Gmsh no puede leer»
    (revisión del diff, AC1). Un Gmsh falso; no hace falta Gmsh."""
    import json
    import subprocess
    import sys
    from solidum.mesh import gmsh_geometry
    falso = tmp_path / "gmsh_falso.py"
    falso.write_text(
        "class _Nada:\n"
        "    def __getattr__(self, nombre):\n"
        "        return lambda *a, **k: None\n"
        "option = parser = _Nada()\n"
        "def initialize(**k): pass\n"
        "def finalize(): pass\n"
        "def merge(ruta): raise TypeError('fallo de programación')\n", encoding="utf-8")
    carpeta = tmp_path / "mallado"
    carpeta.mkdir()
    pedido, respuesta = carpeta / "pedido.json", carpeta / "respuesta.json"
    pedido.write_text(json.dumps({
        "gmsh": str(falso), "pid": __import__("os").getpid(), "geometry": "x.geo",
        "output": str(carpeta / "malla.msh"), "parameters": {}, "order": 1,
        "element_shape": "tri", "serendipity": True}), encoding="utf-8")
    # UTF-8 en los dos lados, como en _run_worker: con PYTHONIOENCODING en el
    # entorno de quien corre las pruebas, el hijo escribe UTF-8 y la página de
    # códigos de Windows lo leería mal.
    guion = subprocess.run([sys.executable, "-P", str(gmsh_geometry._WORKER), str(pedido), str(respuesta)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"}, timeout=50)
    assert guion.returncode == 1
    assert not respuesta.exists()
    assert "TypeError: fallo de programación" in guion.stderr
