"""Figuras de barras y marcos (ADR 0039 §8–§11; huecos de los reportes de
validación de las cargas de línea del 2026-11-27):

- la figura ``mesh`` dibuja las cargas a lo largo de los elementos desde el
  archivo de cargas ``<nombre>_cargas.csv`` y rotula «fuerzas nodales» sólo las
  que quedan en los nodos (antes dibujaba como «cargas nodales» el vector
  nodal equivalente de las cargas de línea);
- la deformada de un marco se colorea por el campo y dibuja la configuración
  inicial (antes, un solo color y sin configuración inicial);
- el diagrama admite una referencia externa y sus rótulos no cruzan las
  barras (antes, «−13240» quedaba con el signo tapado por la viga);
- ``text_export`` rechaza un campo que no escribe (antes lo ignoraba).

Parámetros ≠ 1 y una carga variable (Reglas §6).
"""
from __future__ import annotations

import csv
import textwrap

import numpy as np
import pytest

from solidum.entry import load_yaml
from solidum.utils.yaml_parser import YamlValidationError

PORTAL = """
nodes:
  - {{id: 1, coords: [0.0, 0.0]}}
  - {{id: 2, coords: [0.0, 4.0]}}
  - {{id: 3, coords: [3.0, 4.0]}}
  - {{id: 4, coords: [6.0, 4.0]}}
  - {{id: 5, coords: [6.0, 0.0]}}
materials:
  - {{id: 1, type: Elastic1D, E: 25.0e9}}
elements:
  - {{id: 1, type: Frame2DEuler, material: 1, nodes: [1, 2], A: 0.09, I: 6.75e-4}}
  - {{id: 2, type: Frame2DEuler, material: 1, nodes: [2, 3], A: 0.12, I: 1.6e-3}}
  - {{id: 3, type: Frame2DEuler, material: 1, nodes: [4, 3], A: 0.12, I: 1.6e-3}}
  - {{id: 4, type: Frame2DEuler, material: 1, nodes: [5, 4], A: 0.09, I: 6.75e-4}}
boundary_conditions_by_node:
  - {{node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}}
  - {{node_id: 5, ux: 0.0, uy: 0.0, rz: 0.0}}
{loads}
{solver}
output:
  results: {{diagrams: true}}
  plots:
{plots}
"""
LOADS = """point_loads:
  - {node_id: 3, ux: 4.5e3, uy: -20.0e3}
line_loads:
  - {elements: {ids: [2, 3]}, q: [0.0, -12.0e3]}
  - {elements: {id: 1}, q: ["3.0e3*y/4.0", 0.0]}"""
LINEAR = "solver:\n  type: LinearSolver"
MESH = "    - {type: mesh, file: malla}"


def write(tmp_path, text, name="m.yaml"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(text), encoding="utf-8")
    return p


def portal(tmp_path, loads=LOADS, solver=LINEAR, plots=MESH):
    p = write(tmp_path, PORTAL.format(loads=loads, solver=solver, plots=plots))
    load_yaml(p).solve(write_output=True)
    return p


def read_loads(path, columns=("Fx", "Fy", "Fz")):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    nodes = {int(r["id"]): np.array([float(r[c]) for c in columns])
             for r in rows if r["kind"] == "node"}
    lines: dict = {}
    for r in rows:
        if r["kind"] == "line":
            lines.setdefault(int(r["id"]), []).append(
                [float(r[c]) for c in ("xi", "x", "y", "z", "qx", "qy", "qz")])
    return nodes, {e: np.array(v) for e, v in lines.items()}


def figure_of(draw, files, spec, out):
    """Dibuja una figura y devuelve sus ejes (la figura cerrada, con un lienzo
    nuevo ya dibujado)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    created = []
    real = plt.subplots

    def spy(*a, **k):
        fig, axes = real(*a, **k)
        created.append((fig, axes))
        return fig, axes
    try:
        plt.subplots = spy
        draw(files, spec, out)
    finally:
        plt.subplots = real
    fig, axes = created[0]
    FigureCanvasAgg(fig).draw()
    return fig, (axes if not hasattr(axes, "shape") else axes.ravel()[0])


# ---------------------------------------------------------------------------
# Archivo de cargas y figura 'mesh'
# ---------------------------------------------------------------------------

class TestArchivoDeCargas:

    def test_separa_las_fuerzas_nodales_de_las_cargas_de_linea(self, tmp_path):
        """El nodo 3 conserva sólo su carga puntual; los nodos 1, 2 y 4, que
        reciben la equivalente de las cargas de línea, no aparecen. Las cargas
        de línea, en sus estaciones: uniforme en las vigas (la 3 numerada al
        revés) y triangular en la columna, qx = 3000·y/4."""
        import meshio
        portal(tmp_path)
        nodes, lines = read_loads(tmp_path / "m_cargas.csv")
        assert set(nodes) == {3}
        np.testing.assert_array_equal(nodes[3], [4.5e3, -20.0e3, 0.0])
        assert set(lines) == {1, 2, 3}
        for e in (2, 3):
            np.testing.assert_allclose(lines[e][:, 4:], [[0.0, -12.0e3, 0.0]] * 11, atol=1e-9)
        xi, y = lines[1][:, 0], lines[1][:, 2]
        np.testing.assert_allclose(xi, np.linspace(0.0, 1.0, 11), atol=1e-12)
        np.testing.assert_allclose(y, 4.0 * xi, atol=1e-12)
        np.testing.assert_allclose(lines[1][:, 4], 3.0e3 * y / 4.0, rtol=1e-12, atol=1e-9)
        # Resultante: fuerzas nodales + ∫q ds = la fuerza aplicada del VTK.
        total = sum(nodes.values())
        for e, a in lines.items():
            P = a[:, 1:4]
            length = float(np.linalg.norm(P[-1] - P[0]))
            total = total + length * np.trapezoid(a[:, 4:], a[:, 0], axis=0)
        F_vtk = np.asarray(meshio.read(tmp_path / "m_final.vtu").point_data["External_Forces"])
        np.testing.assert_allclose(total, F_vtk.sum(axis=0), rtol=1e-12, atol=1e-6)

    def test_carga_proyectada_por_unidad_de_longitud_del_elemento(self, tmp_path):
        """Faldón a 30°: 2000 por metro de proyección horizontal actúan como
        2000·cos 30° por metro de elemento."""
        text = """
            nodes:
              - {id: 1, coords: [0.0, 0.0]}
              - {id: 2, coords: [6.0, 3.4641016151377544]}
            materials:
              - {id: 1, type: Elastic1D, E: 2.1e8}
            elements:
              - {id: 1, type: Frame2DEuler, material: 1, nodes: [1, 2], A: 0.013, I: 2.1e-4}
            boundary_conditions_by_node:
              - {node_id: 1, ux: 0.0, uy: 0.0}
              - {node_id: 2, uy: 0.0}
            line_loads:
              - {elements: {id: 1}, q: [0.0, -2.0e3], projected: true}
            solver:
              type: LinearSolver
            output:
              plots:
                - {type: mesh}
            """
        load_yaml(write(tmp_path, text)).solve(write_output=True)
        nodes, lines = read_loads(tmp_path / "m_cargas.csv")
        assert nodes == {}
        # El archivo se imprime con 10 cifras: error relativo ≤ 5e-10.
        np.testing.assert_allclose(lines[1][:, 5], -2.0e3 * np.cos(np.pi / 6), rtol=1e-9)

    def test_con_etapas_son_las_nominales_de_la_ultima(self, tmp_path):
        """La etapa 2 parte de la carga de la 1 (constante) y añade la suya:
        el archivo tiene las dos con factor 1."""
        stages = textwrap.dedent("""
            stages:
              - name: vigas
                loads:
                  line_loads:
                    - {elements: {ids: [2, 3]}, q: [0.0, -12.0e3]}
                solver: {type: NonlinearSolver, num_steps: 2}
              - name: puntual
                loads:
                  point_loads_by_node:
                    - {node_id: 3, uy: -20.0e3}
                solver: {type: NonlinearSolver, num_steps: 2}""")
        portal(tmp_path, loads="", solver=stages)
        nodes, lines = read_loads(tmp_path / "m_cargas.csv")
        assert set(nodes) == {3}
        np.testing.assert_allclose(nodes[3], [0.0, -20.0e3, 0.0], atol=1e-9)
        assert set(lines) == {2, 3}
        np.testing.assert_allclose(lines[2][:, 5], -12.0e3, rtol=1e-12)

    def test_sin_residuo_de_la_resta_en_los_nodos(self, tmp_path):
        """Arco de 7 barras inclinadas con carga variable, proyectada y peso
        propio, sin cargas puntuales: al descontar las equivalentes quedan
        residuos de redondeo (1e-12, *medido*) que se dibujarían como fuerzas
        nodales; el piso del redondeo los quita."""
        n = 7
        th = np.linspace(np.pi, 0.0, n + 1)
        X = np.column_stack([5.3 * np.cos(th), 3.7 * np.sin(th)])
        nodes = "\n".join(f"  - {{id: {i + 1}, coords: [{float(x)!r}, {float(y)!r}]}}"
                          for i, (x, y) in enumerate(X))
        els = "\n".join(f"  - {{id: {i + 1}, type: Frame2DEuler, material: 1, "
                        f"nodes: [{i + 1}, {i + 2}], A: 0.013, I: 2.1e-4}}" for i in range(n))
        text = (f"nodes:\n{nodes}\nmaterials:\n"
                "  - {id: 1, type: Elastic1D, E: 2.1e8, density: 7850.0}\n"
                f"elements:\n{els}\nboundary_conditions_by_node:\n"
                "  - {node_id: 1, ux: 0.0, uy: 0.0}\n"
                f"  - {{node_id: {n + 1}, ux: 0.0, uy: 0.0}}\n"
                "gravity: [0.0, -9.81]\nline_loads:\n"
                f"  - {{elements: {{ids: {list(range(1, n + 1))}}}, "
                "q: [0.0, \"-7.3e3*(1 + 0.37*x)\"]}\n"
                "  - {elements: {ids: [2, 3, 4]}, q: [1.9e3, -2.3e3], projected: true}\n"
                "solver:\n  type: LinearSolver\noutput:\n  plots:\n    - {type: mesh}\n")
        load_yaml(write(tmp_path, text)).solve(write_output=True)
        nodes_, lines = read_loads(tmp_path / "m_cargas.csv")
        assert nodes_ == {}
        assert set(lines) == set(range(1, n + 1))

    def test_con_una_ultima_etapa_en_el_tiempo_son_las_de_la_ultima_estatica(self, tmp_path):
        """Una etapa en el tiempo no recibe su carga (begin_stage con None):
        el archivo conserva las de la última etapa estática en vez de quedar
        vacío (revisión del 2026-11-28)."""
        stages = textwrap.dedent("""
            stages:
              - name: carga
                loads:
                  line_loads:
                    - {elements: {ids: [2, 3]}, q: [0.0, -12.0e3]}
                  point_loads_by_node:
                    - {node_id: 3, uy: -20.0e3}
                solver: {type: NonlinearSolver, num_steps: 1}
              - name: vibra
                loads: {}
                solver: {type: NewtonNewmarkSolver, dt: 1.0e-3, t_end: 2.0e-3}""")
        # Sin diagramas (no se escriben con una etapa en el tiempo) y con masa.
        text = PORTAL.format(loads="", solver=stages, plots=MESH).replace(
            "results: {diagrams: true}", "results: {frequency: all_steps}").replace(
            "{id: 1, type: Elastic1D, E: 25.0e9}",
            "{id: 1, type: Elastic1D, E: 25.0e9, density: 2400.0}")
        load_yaml(write(tmp_path, text)).solve(write_output=True)
        nodes, lines = read_loads(tmp_path / "m_cargas.csv")
        assert set(nodes) == {3}
        np.testing.assert_allclose(nodes[3], [0.0, -20.0e3, 0.0], atol=1e-9)
        assert set(lines) == {2, 3}
        np.testing.assert_allclose(lines[3][:, 5], -12.0e3, rtol=1e-12)

    def test_momento_nodal_en_su_columna(self, tmp_path):
        """Un nudo con sólo un momento aplicado tiene su fila (antes se
        perdía), y el momento equivalente de las cargas de línea se descuenta
        en los nudos de las vigas."""
        loads = LOADS.replace("point_loads:\n  - {node_id: 3, ux: 4.5e3, uy: -20.0e3}",
                              "point_loads:\n  - {node_id: 2, rz: 7.5e3}")
        portal(tmp_path, loads=loads)
        nodes, _ = read_loads(tmp_path / "m_cargas.csv",
                              columns=("Fx", "Fy", "Fz", "Mx", "My", "Mz"))
        assert set(nodes) == {2}
        np.testing.assert_allclose(nodes[2], [0, 0, 0, 0, 0, 7.5e3], atol=1e-9)

    def test_solo_con_la_figura_mesh(self, tmp_path):
        portal(tmp_path, plots="    - {type: diagram, var: M}")
        assert not (tmp_path / "m_cargas.csv").exists()


class TestFiguraMesh:

    def test_dibuja_las_cargas_de_linea_y_las_fuerzas_nodales(self, tmp_path):
        from solidum.post import ResultFiles
        from solidum.post.plots import plot_mesh
        p = portal(tmp_path)
        fig, ax = figure_of(plot_mesh, ResultFiles.of_yaml(p), {"type": "mesh"},
                            tmp_path / "f.png")
        legend = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
        assert "cargas de línea" in legend and "fuerzas nodales" in legend
        assert "cargas nodales" not in legend
        from matplotlib.quiver import Quiver
        quivers = [c for c in ax.collections if isinstance(c, Quiver)]
        # Una flecha nodal (el nodo 3) y las de las cargas de línea.
        assert sorted(len(q.U) for q in quivers)[0] == 1
        texts = [t.get_text() for t in ax.texts]
        assert "12000" in texts and "3000" in texts

    def test_sin_archivo_de_cargas_dibuja_la_fuerza_nodal_del_vtk(self, tmp_path):
        """Resultados escritos antes del archivo de cargas: la figura sigue
        saliendo, con la fuerza nodal aplicada del VTK."""
        from solidum.post import ResultFiles
        from solidum.post.plots import plot_mesh
        p = portal(tmp_path)
        (tmp_path / "m_cargas.csv").unlink()
        fig, _ = figure_of(plot_mesh, ResultFiles.of_yaml(p), {"type": "mesh"},
                           tmp_path / "f.png")
        legend = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
        assert "fuerzas nodales" in legend and "cargas de línea" not in legend

    def test_un_archivo_de_cargas_de_otra_corrida_no_se_usa(self, tmp_path):
        """La salida sólo reescribe el archivo con la figura 'mesh': uno
        anterior al VTK final es de otra corrida y sus cargas pueden no ser las
        de los resultados (revisión del 2026-11-28)."""
        import os
        from solidum.post import ResultFiles
        from solidum.post.plots import plot_mesh
        p = portal(tmp_path)
        loads, final = tmp_path / "m_cargas.csv", tmp_path / "m_final.vtu"
        t = final.stat().st_mtime
        os.utime(loads, (t - 60.0, t - 60.0))
        fig, _ = figure_of(plot_mesh, ResultFiles.of_yaml(p), {"type": "mesh"},
                           tmp_path / "f.png")
        legend = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
        assert "cargas de línea" not in legend

    def test_los_rotulos_caben_en_los_ejes(self, tmp_path):
        """El rótulo de la carga de la columna izquierda sale hacia afuera del
        modelo: el encuadre se amplía para que no quede sobre los números del
        eje."""
        from solidum.post import ResultFiles
        from solidum.post.plots import plot_mesh
        p = portal(tmp_path)
        fig, ax = figure_of(plot_mesh, ResultFiles.of_yaml(p), {"type": "mesh"},
                            tmp_path / "f.png")
        renderer = fig.canvas.get_renderer()
        axes_box = ax.get_window_extent(renderer)
        assert {"3000", "12000"} <= {t.get_text() for t in ax.texts}
        for t in ax.texts:
            b = t.get_window_extent(renderer)
            assert axes_box.x0 <= b.x0 and b.x1 <= axes_box.x1, t.get_text()
            assert axes_box.y0 <= b.y0 and b.y1 <= axes_box.y1, t.get_text()


# ---------------------------------------------------------------------------
# Deformada de marcos
# ---------------------------------------------------------------------------

class TestDeformadaDeMarcos:

    def test_coloreada_por_el_campo_y_con_la_configuracion_inicial(self, tmp_path):
        from matplotlib.collections import LineCollection
        from solidum.post import ResultFiles
        from solidum.post.plots import plot_deformed
        p = portal(tmp_path)
        spec = {"type": "deformed", "field": "displacement", "show_undeformed": True}
        _, ax = figure_of(plot_deformed, ResultFiles.of_yaml(p), spec, tmp_path / "f.png")
        lines = [c for c in ax.collections if isinstance(c, LineCollection)]
        mapped = [c for c in lines if c.get_array() is not None]
        assert len(mapped) == 1
        colors = mapped[0].get_colors()
        assert len(colors) == 4 and len(np.unique(np.round(colors, 6), axis=0)) > 1
        # Configuración inicial: los cuatro elementos en sus coordenadas.
        dashed = [c for c in lines if c.get_linestyle()[0][1] is not None]
        assert len(dashed) == 1
        segs = sorted(tuple(map(tuple, np.round(s, 12))) for s in dashed[0].get_segments())
        assert segs == sorted([((0.0, 0.0), (0.0, 4.0)), ((0.0, 4.0), (3.0, 4.0)),
                               ((6.0, 4.0), (3.0, 4.0)), ((6.0, 0.0), (6.0, 4.0))])


# ---------------------------------------------------------------------------
# Diagrama: referencia y rótulos
# ---------------------------------------------------------------------------

def _labels_cross_bars(fig, ax, d) -> list:
    """Rótulos cuya caja contiene algún punto de una barra (en pantalla)."""
    renderer = fig.canvas.get_renderer()
    crossing = []
    s = np.linspace(0.0, 1.0, 400)
    bars = []
    for e in np.unique(d["element"]):
        sel = d["element"] == e
        P0 = np.array([d["x"][sel][0], d["y"][sel][0]])
        P1 = np.array([d["x"][sel][-1], d["y"][sel][-1]])
        bars.append(ax.transData.transform(P0 + s[:, None] * (P1 - P0)))
    pts = np.vstack(bars)
    for t in ax.texts:
        b = t.get_window_extent(renderer)
        inside = ((pts[:, 0] > b.x0 + 0.5) & (pts[:, 0] < b.x1 - 0.5)
                  & (pts[:, 1] > b.y0 + 0.5) & (pts[:, 1] < b.y1 - 0.5))
        if np.any(inside):
            crossing.append(t.get_text())
    return crossing


class TestDiagrama:

    def test_rotulos_no_cruzan_las_barras(self, tmp_path):
        """Marco portal: en el cortante, el rótulo del extremo superior de la
        columna quedaba sobre la viga (validación 2026-11-27, «−4750 y −8036
        quedan cruzados por la viga»)."""
        from solidum.post import ResultFiles
        from solidum.post.plots import _read_diagrams, plot_diagram
        p = portal(tmp_path)
        d = _read_diagrams(tmp_path / "m_diagramas_final.csv")
        for var in ("V", "M", "N"):
            fig, ax = figure_of(plot_diagram, ResultFiles.of_yaml(p),
                                {"type": "diagram", "var": var}, tmp_path / f"{var}.png")
            assert len(ax.texts) >= 4
            assert _labels_cross_bars(fig, ax, d) == [], var

    def test_sin_rotulos_encimados_aunque_el_encuadre_cambie_despues(self, tmp_path,
                                                                      monkeypatch):
        """Los rótulos se colocan sin encimarse con una escala y el encuadre
        se amplía después para que quepan: la escala baja y dos vecinos
        pueden juntarse (CI de Linux con Python 3.10, 2026-11-28: «10500» y
        «750.0» en la viga continua). Aquí el encuadre se amplía al triple
        después de colocarlos, como lo haría otra métrica de las fuentes:
        al final no queda ningún par encimado."""
        import solidum.post.plots as P
        from solidum.post import ResultFiles
        original = P._include_texts

        def ampliar(ax, zoom):
            original(ax, zoom)
            for get, put in ((ax.get_xlim, ax.set_xlim), (ax.get_ylim, ax.set_ylim)):
                a, b = get()
                c, h = 0.5 * (a + b), 1.5 * (b - a)
                put(c - h, c + h)
        monkeypatch.setattr(P, "_include_texts", ampliar)
        # Viga continua de 5 + 7 m con nudos cada metro y 10 kN/m: muchos
        # rótulos vecinos.
        nodes = "\n".join(f"  - {{id: {x + 1}, coords: [{float(x)}, 0.0]}}" for x in range(13))
        els = "\n".join(f"  - {{id: {x + 1}, type: Frame2DEuler, material: 1, nodes: "
                        f"[{x + 1}, {x + 2}], A: 0.013, I: 2.1e-4}}" for x in range(12))
        text = (f"nodes:\n{nodes}\nmaterials:\n  - {{id: 1, type: Elastic1D, E: 2.1e8}}\n"
                f"elements:\n{els}\nboundary_conditions_by_node:\n"
                "  - {node_id: 1, ux: 0.0, uy: 0.0}\n  - {node_id: 6, uy: 0.0}\n"
                "  - {node_id: 13, uy: 0.0}\nline_loads:\n"
                f"  - {{elements: {{ids: {list(range(1, 13))}}}, q: [0.0, -10.0e3]}}\n"
                "solver:\n  type: LinearSolver\noutput:\n  results: {diagrams: true}\n")
        p = write(tmp_path, text)
        load_yaml(p).solve(write_output=True)
        for var in ("M", "V"):
            fig, ax = figure_of(P.plot_diagram, ResultFiles.of_yaml(p),
                                {"type": "diagram", "var": var}, tmp_path / f"{var}.png")
            renderer = fig.canvas.get_renderer()
            boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in ax.texts]
            assert len(boxes) >= 3, var
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    assert not boxes[i][1].overlaps(boxes[j][1]), (var, boxes[i][0], boxes[j][0])

    def test_mismo_valor_en_el_mismo_punto_se_rotula_una_vez(self, tmp_path):
        """El flector del nudo 3, común a las dos vigas colineales, es el
        mismo punto del dibujo: un solo rótulo."""
        from solidum.post import ResultFiles
        from solidum.post.plots import _fmt, _read_diagrams, plot_diagram
        p = portal(tmp_path)
        d = _read_diagrams(tmp_path / "m_diagramas_final.csv")
        sel = (d["element"] == 2) & (d["xi"] == 1.0)
        m3 = _fmt(abs(float(d["M"][sel][0])))
        _, ax = figure_of(plot_diagram, ResultFiles.of_yaml(p),
                          {"type": "diagram", "var": "M"}, tmp_path / "M.png")
        assert [t.get_text() for t in ax.texts].count(m3) == 1

    def test_referencia_igual_al_diagrama_coincide_con_su_contorno(self, tmp_path):
        """El archivo de diagramas usado como referencia (columnas element, s
        y M, con la posición en s) se dibuja sobre el contorno del diagrama
        de Solidum: misma escala, mismo lado, también en la viga numerada al
        revés y en la columna."""
        from matplotlib.collections import PolyCollection
        from solidum.post import ResultFiles
        from solidum.post.plots import plot_diagram
        p = portal(tmp_path)
        spec = {"type": "diagram", "var": "M", "scale": 1.0e-4,
                "reference": [{"file": "m_diagramas_final.csv", "label": "estática"}]}
        fig, ax = figure_of(plot_diagram, ResultFiles.of_yaml(p), spec, tmp_path / "M.png")
        poly = [c for c in ax.collections if isinstance(c, PolyCollection)][0]
        outline = np.vstack([path.vertices for path in poly.get_paths()])
        ref = np.vstack([ln.get_xydata() for ln in ax.lines])
        assert len(ref) > 40
        dist = np.min(np.linalg.norm(ref[:, None, :] - outline[None, :, :], axis=2), axis=1)
        assert np.max(dist) < 1e-9
        legend = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
        assert legend == ["Solidum", "estática"]

    def test_referencia_en_linea_con_xi_y_escala(self, tmp_path):
        """``points`` con la posición en ``xi`` y ``scale: [2, −1]``: en la viga
        2 (de 3 m), ξ = 2·0.25 y M = −(−v) caen donde el diagrama de M = v en
        su centro."""
        from solidum.post import ResultFiles
        from solidum.post.plots import _drawing_normal, _read_diagrams, plot_diagram
        p = portal(tmp_path)
        d = _read_diagrams(tmp_path / "m_diagramas_final.csv")
        sel = (d["element"] == 2) & (np.abs(d["xi"] - 0.5) < 1e-12)
        v = float(d["M"][sel][0])
        spec = {"type": "diagram", "var": "M", "scale": 2.0e-5,
                "reference": [{"points": [[2, 0.25, -v], [2, 0.3, -v]], "position": "xi",
                               "scale": [2.0, -1.0], "style": "markers"}]}
        _, ax = figure_of(plot_diagram, ResultFiles.of_yaml(p), spec, tmp_path / "M.png")
        first = ax.lines[0].get_xydata()[0]
        expected = np.array([1.5, 4.0]) + 2.0e-5 * v * _drawing_normal(np.array([1.0, 0.0]), "M")
        np.testing.assert_allclose(first, expected, rtol=1e-12, atol=1e-12)

    def test_errores_de_la_referencia(self, tmp_path):
        from solidum.post import ResultFiles
        from solidum.post.plots import plot_diagram, validate_plots_block
        bad = validate_plots_block([{"type": "diagram", "var": "M", "reference": [
            {"points": [[2, 0.5]]}, {"file": "a.csv", "points": [[1, 0, 0]]},
            {"file": "a.csv", "position": "x", "otra": 1}]}])
        text = " ".join(bad)
        for frag in ("[elemento, posición, valor]", "uno de los dos", "'s'", "otra"):
            assert frag in text, (frag, bad)
        p = portal(tmp_path)
        files = ResultFiles.of_yaml(p)
        with pytest.raises(ValueError, match="el elemento 9 no está"):
            plot_diagram(files, {"type": "diagram", "var": "M",
                                 "reference": [{"points": [[9, 0.0, 1.0]]}]}, tmp_path / "x.png")
        with pytest.raises(ValueError, match="fuera del elemento"):
            plot_diagram(files, {"type": "diagram", "var": "M",
                                 "reference": [{"points": [[2, 3.5, 1.0]]}]}, tmp_path / "x.png")
        # Un CSV sin ninguna fila completa (antes, UnboundLocalError).
        (tmp_path / "vacio.csv").write_text("element,s,M\n2,0.0,\n2,1.0,\n", encoding="utf-8")
        with pytest.raises(ValueError, match="ninguna fila"):
            plot_diagram(files, {"type": "diagram", "var": "M",
                                 "reference": [{"file": "vacio.csv"}]}, tmp_path / "x.png")
        (tmp_path / "medio.csv").write_text("element,s,M\n2.5,0.0,1\n2.5,1.0,2\n",
                                            encoding="utf-8")
        with pytest.raises(ValueError, match="enteros"):
            plot_diagram(files, {"type": "diagram", "var": "M",
                                 "reference": [{"file": "medio.csv"}]}, tmp_path / "x.png")


# ---------------------------------------------------------------------------
# text_export
# ---------------------------------------------------------------------------

class TestTextExport:

    TEXT = PORTAL.replace("output:\n  results: {{diagrams: true}}\n  plots:\n{plots}\n",
                          "output:\n  text_export:\n{text}\n")

    def _p(self, tmp_path, text):
        return write(tmp_path, self.TEXT.format(loads=LOADS, solver=LINEAR, text=text))

    def test_un_campo_que_no_escribe_es_un_error(self, tmp_path):
        p = self._p(tmp_path, "    export: true\n    nodal_results: [Displacements, Reactions]")
        with pytest.raises(YamlValidationError, match=r"text_export\.nodal_results.*'Reactions'"
                                                      r".*historia"):
            load_yaml(p)
        p = self._p(tmp_path, "    export: true\n    element_results: [Von_Mises, M_i]")
        with pytest.raises(YamlValidationError, match=r"text_export\.element_results.*'M_i'"):
            load_yaml(p)
        # Vacía: la salida de texto la leería como «todos los campos».
        p = self._p(tmp_path, "    export: true\n    nodal_results: []")
        with pytest.raises(YamlValidationError, match=r"text_export\.nodal_results.*no vacía"):
            load_yaml(p)

    def test_los_campos_que_escribe_se_admiten(self, tmp_path):
        p = self._p(tmp_path, "    export: true\n    nodes: all\n    elements: [1]\n"
                              "    nodal_results: [Displacements, External_Forces]\n"
                              "    element_results: [Von_Mises, Internal_State]")
        load_yaml(p).solve(write_output=True)
        assert (tmp_path / "m_text_export.txt").is_file()
