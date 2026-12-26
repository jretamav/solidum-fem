"""La carpeta de un archivo de salida que no existe se crea, con una línea del
registro, en los cuatro sitios que escriben archivos (decisión D12 del ADR
0049, paso 6b-iii): los resultados (``output.file_name``), la historia
(``output.history.file``), las figuras (``output.plots[i].file``) y la malla
generada con Gmsh (``mesh.output``). Antes, los dos primeros terminaban con la
traza de Python «No such file or directory» y los dos últimos creaban la
carpeta sin decirlo. Una carpeta que no se puede crear porque su ruta pasa
por un archivo es un error al leer, con su clave (revisión del diff, AB1).
"""
from __future__ import annotations

import importlib.util
import logging
import shutil
from pathlib import Path

import pytest

from solidum.__main__ import main
from solidum.core.errors import InvalidParameterError
from solidum.utils.files import ensure_folder

ROOT = Path(__file__).resolve().parents[1]

MARCO = """nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 2.0e11}
elements:
  - {id: 1, type: Frame2DEuler, nodes: [1, 2], material: 1, A: 0.01, I: 8.33e-6}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
point_loads_by_node:
  - {node_id: 2, uy: -1000.0}
solver: {type: LinearSolver}
"""


def _correr(tmp_path, monkeypatch, caplog, yaml_text: str) -> str:
    (tmp_path / "m.yaml").write_text(yaml_text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    with caplog.at_level(logging.INFO, logger="solidum"):
        assert main(["m.yaml"]) == 0
    return caplog.text


def test_la_carpeta_de_los_resultados_se_crea_y_se_dice(tmp_path, monkeypatch, caplog):
    texto = _correr(tmp_path, monkeypatch, caplog,
                    MARCO + "output: {file_name: resultados/sub/viga}\n")
    assert (tmp_path / "resultados" / "sub" / "viga_final.vtu").is_file()
    assert "Carpeta creada: " in texto and "sub" in texto


def test_la_carpeta_de_la_historia_se_crea_y_se_dice(tmp_path, monkeypatch, caplog):
    texto = _correr(tmp_path, monkeypatch, caplog, MARCO + """output:
  file_name: viga
  history:
    file: historias/h.csv
    columns:
      - {name: v, displacement: {node: 2, dof: uy}}
""")
    assert (tmp_path / "historias" / "h.csv").is_file()
    assert "Carpeta creada: " in texto and "historias" in texto


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="sin matplotlib")
def test_la_carpeta_de_una_figura_se_crea_y_se_dice(tmp_path, monkeypatch, caplog):
    texto = _correr(tmp_path, monkeypatch, caplog, MARCO + """output:
  file_name: viga
  plots:
    - {type: mesh, file: figuras/malla}
""")
    assert any((tmp_path / "figuras").glob("malla.*"))
    assert "Carpeta creada: " in texto and "figuras" in texto


@pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="sin Gmsh")
def test_la_carpeta_de_la_malla_generada_se_crea_y_se_dice(tmp_path, monkeypatch, caplog):
    shutil.copy(ROOT / "tests" / "data" / "gmsh" / "placa.geo", tmp_path / "placa.geo")
    texto = _correr(tmp_path, monkeypatch, caplog, """mesh: {geometry: placa.geo, output: mallas/placa.msh}
mesh_element: Tri3
mesh_material: 1
mesh_thickness: 0.1
materials:
  - {id: 1, type: Elastic2D, E: 2.0e11, nu: 0.3, hypothesis: plane_stress}
boundary_conditions_by_coord:
  x_min: {ux: 0.0, uy: 0.0, tol: 1.0e-6}
solver: {type: LinearSolver}
output: {file_name: placa}
""")
    assert (tmp_path / "mallas" / "placa.msh").is_file()
    assert "Carpeta creada: " in texto and "mallas" in texto


@pytest.mark.parametrize("output,lugar", [
    ("output: {file_name: estorbo.txt/viga}\n", "output.file_name"),
    ("""output:
  file_name: viga
  history:
    file: estorbo.txt/h.csv
    columns:
      - {name: v, displacement: {node: 2, dof: uy}}
""", "output.history.file"),
    ("""output:
  file_name: viga
  plots:
    - {type: mesh, file: estorbo.txt/malla}
""", "output.plots[0].file"),
])
def test_una_carpeta_de_salida_que_pasa_por_un_archivo_es_un_error_al_leer_con_su_clave(
        tmp_path, monkeypatch, capsys, output, lugar):
    """Sale al leer, antes de calcular, con la clave que la pide y el archivo
    que estorba (revisión del diff del paso 6b-iii-a, AB1); antes, la de una
    figura terminaba con código 0 y un [ERROR] después de calcular."""
    (tmp_path / "estorbo.txt").write_text("x", encoding="utf-8")
    (tmp_path / "m.yaml").write_text(MARCO + output, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert main(["m.yaml"]) == 2
    err = capsys.readouterr().err
    assert f"{lugar}: no se puede crear la carpeta de 'estorbo.txt/" in err
    assert "'estorbo.txt' es un archivo, no una carpeta." in err
    assert not list(tmp_path.glob("viga*.vtu"))


@pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="sin Gmsh")
def test_la_carpeta_de_la_malla_generada_que_pasa_por_un_archivo_es_un_error_al_leer(
        tmp_path, monkeypatch, capsys):
    shutil.copy(ROOT / "tests" / "data" / "gmsh" / "placa.geo", tmp_path / "placa.geo")
    (tmp_path / "estorbo.txt").write_text("x", encoding="utf-8")
    (tmp_path / "m.yaml").write_text(
        "mesh: {geometry: placa.geo, output: estorbo.txt/placa.msh}\n"
        "mesh_element: Tri3\nmesh_material: 1\nmesh_thickness: 0.1\n"
        "materials:\n  - {id: 1, type: Elastic2D, E: 2.0e11, nu: 0.3}\n"
        "solver: {type: LinearSolver}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert main(["m.yaml"]) == 2
    assert ("mesh.output: no se puede crear la carpeta de 'estorbo.txt/placa.msh': "
            "'estorbo.txt' es un archivo, no una carpeta.") in capsys.readouterr().err


def test_una_carpeta_que_ya_existe_no_se_anuncia(tmp_path, caplog):
    (tmp_path / "ya").mkdir()
    with caplog.at_level(logging.INFO, logger="solidum"):
        ensure_folder(tmp_path / "ya")
    assert "Carpeta creada" not in caplog.text


def test_una_carpeta_que_no_se_puede_crear_es_un_dato_invalido(tmp_path):
    (tmp_path / "archivo").write_text("x", encoding="utf-8")
    with pytest.raises(InvalidParameterError, match="no se puede crear la carpeta de salida") as info:
        ensure_folder(tmp_path / "archivo" / "sub")
    assert "es un archivo, no una carpeta" in str(info.value)
