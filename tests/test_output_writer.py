"""Salida de resultados del YAML (ADR 0036): historia y frecuencia de VTK.

Barra de dos tramos (Truss2D, EA = 2000, L = 2) con el extremo derecho
desplazado u = 0.01 en 10 pasos: la reacción del extremo es P = EA/L·u en
cada paso y la del apoyo, −P.
"""
import csv
import textwrap
from pathlib import Path

import numpy as np
import pytest

import solidum
from solidum.utils.output_writer import validate_output_block
from solidum.utils.yaml_parser import YamlValidationError

EA, L, U_END, STEPS = 2000.0, 2.0, 0.01, 10


def _modelo(tmp_path, output: str, solver: str = None) -> Path:
    ruta = tmp_path / "barra.yaml"
    ruta.write_text(textwrap.dedent("""\
        nodes:
          - {id: 1, coords: [0.0, 0.0]}
          - {id: 2, coords: [1.0, 0.0]}
          - {id: 3, coords: [2.0, 0.0]}
        materials:
          - {id: 1, type: Elastic1D, E: 2000.0}
        elements:
          - {id: 1, type: Truss2D, material: 1, nodes: [1, 2], A: 1.0}
          - {id: 2, type: Truss2D, material: 1, nodes: [2, 3], A: 1.0}
        boundary_conditions:
          - {node_id: 1, ux: 0.0, uy: 0.0}
          - {node_id: 2, uy: 0.0}
          - {node_id: 3, ux: 0.01, uy: 0.0}
        """) + textwrap.dedent(solver or """\
        solver:
          type: NonlinearSolver
          num_steps: 10
        """) + textwrap.dedent(output), encoding="utf-8")
    return ruta


_HIST = """\
    output:
      file_name: barra
      history:
        columns:
          - {name: u, displacement: {node: 3, dof: ux}}
          - {name: P, reaction: {node: 3, dof: ux}}
          - {name: R1, reaction: {at: [0.0, 0.0], dof: ux}}
          - {name: u_media, displacement: {nodes: [1, 2, 3], dof: ux, reduce: mean}}
    """


def _leer(path):
    with open(path, newline="", encoding="utf-8") as f:
        filas = list(csv.reader(f))
    return filas[0], np.array(filas[1:], dtype=float)


def test_historia_reaccion_y_desplazamiento(tmp_path):
    ruta = _modelo(tmp_path, _HIST)
    solidum.run_yaml(ruta, write_output=True)
    cab, datos = _leer(tmp_path / "barra_historia.csv")
    assert cab == ["step", "factor", "u", "P", "R1", "u_media"]
    assert len(datos) == STEPS
    np.testing.assert_allclose(datos[:, 1], np.arange(1, STEPS + 1) / STEPS)
    np.testing.assert_allclose(datos[:, 2], datos[:, 1] * U_END, rtol=1e-9)
    np.testing.assert_allclose(datos[:, 3], EA / L * datos[:, 2], rtol=1e-8)
    np.testing.assert_allclose(datos[:, 4], -datos[:, 3], rtol=1e-8)
    np.testing.assert_allclose(datos[:, 5], datos[:, 2] / 2.0, rtol=1e-9)
    assert (tmp_path / "barra_final.vtu").is_file()


def test_sin_write_output_no_se_escribe_nada(tmp_path):
    ruta = _modelo(tmp_path, _HIST)
    solidum.run_yaml(ruta)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["barra.yaml"]


@pytest.mark.parametrize("freq,pasos", [
    ('"all_steps"', list(range(1, 11))),
    ("{every: 4}", [4, 8]),
    ("{at: [0.25, 0.5, 1.0]}", [3, 5, 10]),
    ('"last_step"', []),
])
def test_frecuencia_de_vtk(tmp_path, freq, pasos):
    ruta = _modelo(tmp_path, f"""\
        output:
          file_name: barra
          results:
            frequency: {freq}
        """)
    solidum.run_yaml(ruta, write_output=True)
    escritos = sorted(int(p.stem.split("_")[-1]) for p in tmp_path.glob("barra_[0-9]*.vtu"))
    assert escritos == pasos
    assert (tmp_path / "barra_final.vtu").is_file()
    assert (tmp_path / "barra.pvd").is_file() == (len(pasos) >= 1)


def test_solver_lineal_escribe_una_fila(tmp_path):
    ruta = _modelo(tmp_path, _HIST, solver="solver: {type: LinearSolver}\n")
    solidum.run_yaml(ruta, write_output=True)
    _, datos = _leer(tmp_path / "barra_historia.csv")
    assert datos.shape[0] == 1
    assert datos[0, 3] == pytest.approx(EA / L * U_END, rel=1e-9)


def test_python_m_solidum(tmp_path):
    from solidum.__main__ import main
    ruta = _modelo(tmp_path, _HIST)
    assert main([str(ruta)]) == 0
    assert (tmp_path / "barra_historia.csv").is_file()


def test_los_comandos_solidum_y_solidum_post_apuntan_a_sus_main():
    """pyproject declara los comandos que crea la instalación (``solidum``,
    ``solidum-post``) y apuntan a las funciones ``main`` que ejercitan
    test_python_m_solidum y test_post_plots. Que el comando instalado corra
    lo comprueba el CI con una instalación limpia (job install-windows)."""
    import importlib
    tomllib = pytest.importorskip("tomllib")
    with open(Path(__file__).resolve().parents[1] / "pyproject.toml", "rb") as f:
        scripts = tomllib.load(f)["project"]["scripts"]
    assert scripts == {"solidum": "solidum.__main__:main",
                       "solidum-post": "solidum.post.__main__:main"}
    for destino in scripts.values():
        modulo, funcion = destino.split(":")
        assert callable(getattr(importlib.import_module(modulo), funcion))


def test_los_comandos_escriben_utf8_cuando_la_salida_no_es_una_consola(tmp_path):
    """Con la salida encauzada —así la lee el asistente de IA que corre el
    comando, o un archivo con ``>``— los acentos llegan en UTF-8. En Windows,
    sin el ajuste, Python escribía en cp1252 y se leía «An�lisis» (2026-11-24).
    Sin PYTHONIOENCODING ni PYTHONUTF8, que lo ocultarían."""
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONIOENCODING", "PYTHONUTF8", "PYTHONLEGACYWINDOWSSTDIO")}
    ruta = _modelo(tmp_path, _HIST)
    r = subprocess.run([sys.executable, "-m", "solidum", ruta.name], cwd=tmp_path, env=env,
                       capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr.decode("utf-8", errors="replace")
    assert "Análisis completado" in r.stdout.decode("utf-8")   # estricto: falla con cp1252
    # Un YAML mal escrito: dato inválido (código 2), con la línea y la columna
    # (ADR 0049, punto 10); el texto lleva acentos.
    (tmp_path / "malo.yaml").write_text("output: [1, 2\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "solidum.post", "malo.yaml"], cwd=tmp_path,
                       env=env, capture_output=True, timeout=300)
    assert r.returncode == 2
    assert "malo.yaml, línea 2" in r.stderr.decode("utf-8")


@pytest.mark.parametrize("bloque,mensaje", [
    ({"results": {"frequency": "a_veces"}}, "no admitido"),
    ({"results": {"frequency": {"every": 0}}}, "entero ≥ 1"),
    ({"results": {"frequency": {"at": "fin"}}}, "lista de números"),
    ({"history": {"columns": []}}, "se esperaba {columns"),
    ({"history": {"columns": [{"name": "P", "reaction": {"node": 3}}]}}, "falta el grado de libertad"),
    ({"history": {"columns": [{"name": "P", "fuerza": {"node": 3, "dof": "ux"}}]}}, "exactamente una magnitud"),
    ({"history": {"columns": [{"name": "u", "displacement": {"node": 3, "group": "A", "dof": "ux"}}]}},
     "exactamente uno de"),
    ({"history": {"columns": [{"name": "step", "displacement": {"node": 3, "dof": "ux"}}]}}, "nombre único"),
    ({"history": {"columns": [{"name": "u", "displacement": {"node": 3, "dof": "ux", "reduce": "sum"}}]}},
     "'mean', 'min' o 'max'"),
])
def test_validacion(bloque, mensaje):
    errores = validate_output_block(bloque)
    assert any(mensaje in e for e in errores), errores


def test_el_yaml_rechaza_una_frecuencia_invalida(tmp_path):
    ruta = _modelo(tmp_path, """\
        output:
          results: {frequency: siempre}
        """)
    with pytest.raises(YamlValidationError, match="frequency"):
        solidum.run_yaml(ruta)


def test_reaccion_en_un_nodo_libre_es_un_error(tmp_path):
    ruta = _modelo(tmp_path, """\
        output:
          history:
            columns:
              - {name: P, reaction: {node: 2, dof: ux}}
        """)
    # Al leer el archivo (ADR 0049, paso 5b).
    with pytest.raises(YamlValidationError, match="necesita 'ux' prescrito"):
        solidum.load_yaml(ruta)
