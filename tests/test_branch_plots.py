"""Figuras de una rama y VTK por instante de la rama estática (ADR 0048
punto 10; validación del paso C del 2026-12-17, huecos H1 y H2).

Una perturbación (un ``LinearSolver`` sobre una etapa, o un integrador lineal
sobre una etapa no lineal) escribe su salida en archivos propios
``<modelo>_<etapa>…``. Las figuras ``deformed``, ``curve`` y ``diagram`` que
la nombran con ``stage`` leen esos archivos; antes no se podían pedir, y una
deformada con un instante de la rama tomaba sin avisar el más cercano de la
línea principal. La rama estática escribe sus dos instantes (la base, factor
0, y la perturbada, factor 1) con su ``.pvd`` siempre que la línea principal
escriba instantes; antes, con ``at`` o ``every``, no escribía ninguno.
"""
import csv
import logging
import xml.etree.ElementTree as ET

import meshio
import numpy as np
import pytest

import solidum
from solidum.post import plots as plots_mod
from solidum.post.__main__ import main as post_main
from solidum.utils.yaml_parser import YamlValidationError

pytest.importorskip("matplotlib")


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


N = 4
NL = "{type: NonlinearSolver, num_steps: 4}"
LIN = "{type: LinearSolver}"
NEWMARK = "{type: NewmarkSolver, t_end: 4.0e-3, dt: 1.0e-3}"


def _marco():
    """Columna corrotacional inclinada de ``N`` marcos, empotrada en la base."""
    H = 4.0
    nodes = "\n".join(f"  - {{id: {i + 1}, coords: [{0.3 * H * i / N!r}, {H * i / N!r}]}}"
                      for i in range(N + 1))
    elems = "\n".join(f"  - {{id: {i + 1}, type: Frame2DEulerCorot, material: 1, "
                      f"nodes: [{i + 1}, {i + 2}], A: 0.013, I: 2.1e-5}}" for i in range(N))
    return (f"nodes:\n{nodes}\nmaterials:\n  - {{id: 1, type: Elastic1D, E: 2.1e11, "
            f"density: 7850.0}}\nelements:\n{elems}\nboundary_conditions_by_node:\n"
            f"  - {{node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}}\n")


CARGA = f"{{point_loads: [{{node_id: {N + 1}, ux: 2.0e3, uy: -4.0e5}}], gravity: [0.0, -9.81]}}"
VIENTO = f"{{point_loads: [{{node_id: {N + 1}, ux: 5.0e3, uy: 0.0}}]}}"
COLUMNA = f"      - {{name: ux, displacement: {{node: {N + 1}, dof: ux}}}}\n"


def _modelo(folder, etapas, results, plots="", file_name="m", history_file=None, yaml="m.yaml"):
    """``etapas``: ``(nombre, cargas, solver)``; ``plots``: líneas de la lista."""
    texto = _marco()
    if etapas:
        texto += "stages:\n"
        for nombre, cargas, solver in etapas:
            texto += f"  - name: {nombre}\n"
            if cargas:
                texto += f"    loads: {cargas}\n"
            texto += f"    solver: {solver}\n"
    else:
        texto += (f"point_loads:\n  - {{node_id: {N + 1}, ux: 2.0e3, uy: -4.0e5}}\n"
                  f"solver: {NL}\n")
    texto += f"output:\n  file_name: {file_name}\n  results: {results}\n  history:\n"
    if history_file:
        texto += f"    file: {history_file}\n"
    texto += "    columns:\n" + COLUMNA
    if plots:
        texto += "  plots:\n" + plots
    path = folder / yaml
    path.write_text(texto, encoding="utf-8")
    return path


ESTATICA = [("carga", CARGA, NL), ("viento", VIENTO, LIN)]
EN_EL_TIEMPO = [("carga", CARGA, NL), ("vibra", VIENTO, NEWMARK)]


@pytest.fixture
def leidos(monkeypatch):
    """Archivos de resultados que leen las figuras, en orden."""
    lista = []
    read_vtu, read_diagrams = plots_mod._read_vtu, plots_mod._read_diagrams
    history = plots_mod.ResultFiles.history

    def vtu(path):
        lista.append(path.name)
        return read_vtu(path)

    def diagrams(path):
        lista.append(path.name)
        return read_diagrams(path)

    def hist(self):
        lista.append(self.history_path.name)
        return history(self)

    monkeypatch.setattr(plots_mod, "_read_vtu", vtu)
    monkeypatch.setattr(plots_mod, "_read_diagrams", diagrams)
    monkeypatch.setattr(plots_mod.ResultFiles, "history", hist)
    return lista


def _timesteps(pvd):
    return [(float(ds.get("timestep")), ds.get("file")) for ds in ET.parse(pvd).getroot().iter("DataSet")]


def _desplazamientos(path):
    return np.asarray(meshio.read(path).point_data["Displacements"])


# --- Figuras que nombran una rama --------------------------------------------------

def test_una_figura_con_stage_lee_los_archivos_de_su_rama(tmp_path, leidos):
    """Hueco H1: cada figura lee los archivos de la línea que nombra; sin
    ``stage``, los de la línea principal, como antes."""
    plots = ("    - {type: deformed, file: d_principal}\n"
             "    - {type: deformed, file: d_rama, stage: viento, at: [0.0, 1.0]}\n"
             "    - {type: diagram, file: M_rama, var: M, stage: viento}\n"
             "    - {type: curve, file: c_rama, x: factor, y: ux, stage: viento}\n")
    path = _modelo(tmp_path, ESTATICA, "{frequency: {at: [0.5, 1.0]}}", plots)
    solidum.load_yaml(path).solve(write_output=True)
    assert leidos == ["m_final.vtu", "m_viento_0001.vtu", "m_viento_0002.vtu",
                      "m_viento_diagramas_final.csv", "m_viento_historia.csv"]
    for nombre in ("d_principal", "d_rama", "M_rama", "c_rama"):
        assert (tmp_path / f"{nombre}.png").is_file(), nombre


def test_solidum_post_dibuja_las_figuras_de_la_rama(tmp_path, leidos):
    """``solidum-post`` regenera las figuras de una rama sin calcular."""
    plots = ("    - {type: deformed, file: d_rama, stage: viento}\n"
             "    - {type: curve, file: c_rama, x: factor, y: ux, stage: viento}\n")
    path = _modelo(tmp_path, ESTATICA, "{frequency: last_step}", plots)
    solidum.load_yaml(path).solve(write_output=True)
    for nombre in ("d_rama", "c_rama"):
        (tmp_path / f"{nombre}.png").unlink()
    leidos.clear()
    assert post_main([str(path)]) == 0
    assert leidos == ["m_viento_final.vtu", "m_viento_historia.csv"]
    for nombre in ("d_rama", "c_rama"):
        assert (tmp_path / f"{nombre}.png").is_file(), nombre


def test_la_deformada_de_una_rama_en_el_tiempo_usa_sus_instantes(tmp_path, leidos):
    """Hueco H1: ``at`` de una figura de la rama da sus tiempos; antes el
    instante salía de la línea principal (sus factores de carga)."""
    plots = "    - {type: deformed, file: d_vibra, stage: vibra, at: [2.0e-3]}\n"
    path = _modelo(tmp_path, EN_EL_TIEMPO, "{frequency: all_steps}", plots)
    solidum.load_yaml(path).solve(write_output=True)
    elegido = [f for t, f in _timesteps(tmp_path / "m_vibra.pvd") if t == pytest.approx(2.0e-3)]
    assert len(elegido) == 1 and leidos == elegido


@pytest.mark.parametrize("frecuencia", ["{at: [0.5, 1.0]}", "last_step"])
def test_una_figura_de_la_rama_le_pide_sus_instantes(tmp_path, leidos, frecuencia):
    """Revisión del diff: la frecuencia de la línea principal está en sus
    propios factores (con ``at: [0.5, 1.0]`` una rama de 4 ms no escribía
    ningún instante y la figura fallaba después de calcular); la figura de la
    rama le pide los instantes de su ``at``, aquí ``t = 2 ms``."""
    plots = "    - {type: deformed, file: d_vibra, stage: vibra, at: [2.0e-3]}\n"
    path = _modelo(tmp_path, EN_EL_TIEMPO, f"{{frequency: {frecuencia}}}", plots)
    solidum.load_yaml(path).solve(write_output=True)
    escritos = _timesteps(tmp_path / "m_vibra.pvd")
    assert [t for t, _ in escritos] == [pytest.approx(2.0e-3)]
    assert leidos == [escritos[0][1]]
    assert (tmp_path / "d_vibra.png").is_file()


def test_la_deformada_de_la_rama_estatica_pide_sus_instantes_sin_frecuencia(tmp_path, leidos):
    """Con ``last_step`` la rama estática sólo escribe sus instantes si una
    figura los pide: la base (0) y la perturbada (1)."""
    plots = "    - {type: deformed, file: d_rama, stage: viento, at: [0, 1]}\n"
    path = _modelo(tmp_path, ESTATICA, "{frequency: last_step}", plots)
    solidum.load_yaml(path).solve(write_output=True)
    assert _timesteps(tmp_path / "m_viento.pvd") == [(0.0, "m_viento_0001.vtu"),
                                                     (1.0, "m_viento_0002.vtu")]
    assert leidos == ["m_viento_0001.vtu", "m_viento_0002.vtu"]


def test_solidum_post_comprueba_la_etapa_como_al_leer_el_modelo(tmp_path, capsys):
    """Revisión del diff: una etapa mal escrita da en ``solidum-post`` el
    mismo error que al leer el modelo, no el de un archivo que falta."""
    plots = "    - {type: deformed, file: d_rama, stage: viento}\n"
    path = _modelo(tmp_path, ESTATICA, "{frequency: last_step}", plots)
    solidum.load_yaml(path).solve(write_output=True)
    path.write_text(path.read_text(encoding="utf-8").replace("stage: viento", "stage: Viento"),
                    encoding="utf-8")
    assert post_main([str(path)]) == 2
    assert "'Viento' no es una etapa con archivos propios" in capsys.readouterr().err


def test_compare_con_stage_usa_la_rama_de_cada_modelo(tmp_path, leidos):
    """Estudio de malla de una perturbación: con ``stage``, ``compare`` lee la
    historia de la etapa del mismo nombre de cada modelo, también con
    ``history.file`` (``h.csv`` → ``h_<etapa>.csv``)."""
    otro = _modelo(tmp_path, ESTATICA, "{frequency: last_step}", file_name="m2",
                   history_file="h2.csv", yaml="m2.yaml")
    solidum.load_yaml(otro).solve(write_output=True)
    plots = "    - {type: curve, file: c, x: factor, y: ux, stage: viento, compare: [m2.yaml]}\n"
    path = _modelo(tmp_path, ESTATICA, "{frequency: last_step}", plots, history_file="h.csv")
    solidum.load_yaml(path).solve(write_output=True)
    assert leidos == ["h_viento.csv", "h2_viento.csv"]


# --- Rama estática: instantes y diagramas ----------------------------------------------

@pytest.mark.parametrize("frecuencia", ["{at: [0.5, 1.0]}", "{every: 5}", "all_steps"])
def test_la_rama_estatica_escribe_sus_dos_instantes_con_cualquier_frecuencia(tmp_path,
                                                                             frecuencia):
    """Hueco H2: la base (factor 0, el estado final de la línea principal) y
    la perturbada (factor 1, la del VTK final de la rama), con su ``.pvd``."""
    path = _modelo(tmp_path, ESTATICA, f"{{frequency: {frecuencia}}}")
    solidum.load_yaml(path).solve(write_output=True)
    assert _timesteps(tmp_path / "m_viento.pvd") == [(0.0, "m_viento_0001.vtu"),
                                                     (1.0, "m_viento_0002.vtu")]
    np.testing.assert_array_equal(_desplazamientos(tmp_path / "m_viento_0001.vtu"),
                                  _desplazamientos(tmp_path / "m_final.vtu"))
    np.testing.assert_array_equal(_desplazamientos(tmp_path / "m_viento_0002.vtu"),
                                  _desplazamientos(tmp_path / "m_viento_final.vtu"))


def test_sin_instantes_en_la_linea_principal_la_rama_estatica_tampoco_los_escribe(tmp_path):
    """Con ``last_step`` sólo los VTK finales, como en la línea principal."""
    path = _modelo(tmp_path, ESTATICA, "{frequency: last_step}")
    solidum.load_yaml(path).solve(write_output=True)
    assert (tmp_path / "m_viento_final.vtu").is_file()
    assert not list(tmp_path.glob("m_viento*.pvd"))
    assert not list(tmp_path.glob("m_viento_0*.vtu"))


def _diagramas(path):
    with open(path, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    return {c: np.array([float(r[c]) for r in filas]) for c in ("element", "xi", "N", "V", "M")}


def test_el_diagrama_de_la_rama_en_el_factor_0_es_el_de_la_base(tmp_path):
    """Una figura ``diagram`` de la rama pide sus instantes con los factores
    de la rama: en el factor 0 el diagrama es el del estado final de la
    línea principal."""
    plots = "    - {type: diagram, file: M_rama, var: M, stage: viento, at: [0.0, final]}\n"
    path = _modelo(tmp_path, ESTATICA, "{frequency: last_step, diagrams: true}", plots)
    solidum.load_yaml(path).solve(write_output=True)
    with open(tmp_path / "m_viento_diagramas_indice.csv", encoding="utf-8") as f:
        indice = list(csv.DictReader(f))
    assert [float(r["factor"]) for r in indice][:1] == [0.0]
    base = _diagramas(tmp_path / indice[0]["file"])
    principal = _diagramas(tmp_path / "m_diagramas_final.csv")
    np.testing.assert_array_equal(base["element"], principal["element"])
    np.testing.assert_array_equal(base["xi"], principal["xi"])
    for c in ("N", "V", "M"):
        np.testing.assert_allclose(base[c], principal[c], rtol=1e-9, atol=1e-6, err_msg=c)
    final = _diagramas(tmp_path / "m_viento_diagramas_final.csv")
    assert np.max(np.abs(final["M"] - base["M"])) > 1.0


def test_un_diagrama_de_la_rama_no_pide_diagramas_a_la_linea_principal(tmp_path):
    """Los instantes de una figura de la rama son de la rama: la línea
    principal no escribe diagramas que nadie pidió."""
    plots = "    - {type: diagram, file: M_rama, var: M, stage: viento}\n"
    path = _modelo(tmp_path, ESTATICA, "{frequency: last_step}", plots)
    solidum.load_yaml(path).solve(write_output=True)
    assert (tmp_path / "m_viento_diagramas_final.csv").is_file()
    assert not list(tmp_path.glob("m_diagramas_*.csv"))
    assert (tmp_path / "M_rama.png").is_file()


# --- Errores al leer ----------------------------------------------------------------------

@pytest.mark.parametrize("etapas, figura, texto", [
    (ESTATICA, "{type: deformed, stage: nada}", "en este modelo, 'viento'"),
    (ESTATICA, "{type: curve, x: factor, y: ux, stage: carga}", "no es una etapa con archivos"),
    (None, "{type: deformed, stage: viento}", "este modelo no tiene ninguna"),
    (EN_EL_TIEMPO, "{type: diagram, var: M, stage: vibra}", "es en el tiempo"),
    (ESTATICA, "{type: mesh, stage: viento}", "claves no admitidas ['stage']"),
    (ESTATICA, "{type: deformed, stage: 3}", "se esperaba el nombre de una etapa"),
    (ESTATICA, "{type: deformed, stage: viento, at: [0, 0.5]}", "dos instantes"),
    (ESTATICA, "{type: diagram, var: M, stage: viento, at: [2.0]}", "dos instantes"),
])
def test_una_figura_que_nombra_una_etapa_sin_rama_es_error_al_leer(tmp_path, etapas, figura,
                                                                   texto):
    path = _modelo(tmp_path, etapas, "{frequency: last_step}", f"    - {figura}\n")
    with pytest.raises(YamlValidationError) as exc:
        solidum.load_yaml(path)
    assert any(texto in e for e in exc.value.errors), exc.value.errors
