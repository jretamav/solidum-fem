"""Salida de la perturbación estática y base virgen, paso C-ii (ADR 0048).

Q16 (g) (Diálogo de ``Quad4TL``) y ADR 0048 punto 10: un ``LinearSolver``
sobre una etapa (la perturbación estática, ADR 0031) no cambia el estado; su
salida va a archivos propios ``<modelo>_<etapa>…`` con la fila del estado
base (factor 0) y la perturbada (factor 1), y la línea principal termina en el
último estado que cambió. La energía almacenada de la rama es la del modelo
linealizado (Q16 (g2), decisión del usuario del 2026-12-16), los diagramas
son los de ``SolveResult.internal_forces_along`` (un solo evaluador) y, sobre
la base virgen, sin términos geométricos (consulta del teórico del
2026-12-16). Con la base virgen, el registro de esfuerzos confirmado vale en
``U_lin`` tras el estático lineal, no en ``u = 0`` (revisión del diff del paso
C-i, hallazgo 2): la salida recalcula donde no vale.
"""
import csv
import logging
import textwrap

import meshio
import numpy as np
import pytest

import solidum
from solidum import Assembler, Domain, LinearSolver, NonlinearSolver, Quad4
from solidum.elements.solid_tl.solid_2d import Quad4TL
from solidum.elements.truss import Truss2DCorot
from solidum.materials.elastic import Elastic1D
from solidum.materials.elastic_2d import Elastic2D
from solidum.math.solvers import NewmarkSolver
from solidum.utils.yaml_parser import YamlParser, YamlValidationError


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _leer(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _impreso(*filas_y_columnas):
    """Cota del error de los valores de la historia, que se escriben con 10
    cifras significativas (medio último dígito: hasta 5·10⁻¹⁰ relativo con el
    dígito inicial 1): 10⁻⁹ veces el mayor de ellos."""
    return 1e-9 * max(abs(float(f[c])) for f, c in filas_y_columnas)


# --- Modelos -----------------------------------------------------------------

MARCO_PLASTICO = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [0.0, 1.0]}
  - {id: 3, coords: [0.0, 2.0]}
  - {id: 4, coords: [0.0, 3.0]}
materials:
  - {id: 1, type: Elastoplastic1D, E: 2.0e11, sigma_y: 2.5e8, H: 2.0e9, density: 7850.0}
sections:
  - id: 1
    type: FiberSection
    patches:
      - {shape: rectangle, material: 1, y: [-0.15, 0.15], z: [-0.1, 0.1], ny: 16, nz: 1}
elements:
  - {id: 1, type: Frame2DEuler, nodes: [1, 2], section: 1}
  - {id: 2, type: Frame2DEuler, nodes: [2, 3], section: 1}
  - {id: 3, type: Frame2DEuler, nodes: [3, 4], section: 1}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
"""

NL = "{type: NonlinearSolver, num_steps: 4}"
LIN = "{type: LinearSolver}"

SALIDA_MARCO = """\
output:
  file_name: m
  results: {frequency: last_step, diagrams: true}
  history:
    columns:
      - {name: ux, displacement: {node: 4, dof: ux}}
      - {name: R, reaction: {node: 1, dof: ux}}
      - {name: W, energy: external_work}
      - {name: M1, element: {id: 1, var: M, end: i}}
      - {name: Mmid, element: {id: 1, var: M, at: 0.5}}
"""


def _etapas(tmp_path, modelo, etapas, salida):
    """``etapas``: ``(nombre, bloque de cargas, solver)``."""
    texto = modelo + "stages:\n"
    for nombre, cargas, solver in etapas:
        texto += f"  - name: {nombre}\n"
        if cargas:
            texto += f"    loads: {cargas}\n"
        texto += f"    solver: {solver}\n"
    path = tmp_path / "m.yaml"
    path.write_text(texto + salida, encoding="utf-8")
    return path


def _punta(valor):
    return f"{{point_loads: [{{node_id: 4, {valor}}}]}}"


def _marco_corrotacional(n=4, inclinado=0.3):
    """Columna corrotacional inclinada de ``n`` marcos, empotrada en la base."""
    H = 4.0
    nodes = "\n".join(f"  - {{id: {i + 1}, coords: [{inclinado * H * i / n!r}, {H * i / n!r}]}}"
                      for i in range(n + 1))
    elems = "\n".join(f"  - {{id: {i + 1}, type: Frame2DEulerCorot, material: 1, "
                      f"nodes: [{i + 1}, {i + 2}], A: 0.013, I: 2.1e-5}}" for i in range(n))
    return (f"nodes:\n{nodes}\nmaterials:\n  - {{id: 1, type: Elastic1D, E: 2.1e11, "
            f"density: 7850.0}}\nelements:\n{elems}\nboundary_conditions_by_node:\n"
            f"  - {{node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}}\n")


def _carga_marco(n, fx, fy, peso=True):
    extra = ", gravity: [0.0, -9.81]" if peso else ""
    return f"{{point_loads: [{{node_id: {n + 1}, ux: {fx}, uy: {fy}}}]{extra}}}"


# --- Archivos de la rama ------------------------------------------------------

def test_la_perturbacion_estatica_escribe_su_salida_en_archivos_propios(tmp_path):
    """Q16 (g), ADR 0048 punto 10: historia con la fila de la base (factor 0,
    los valores de la última fila de la línea principal) y la perturbada
    (factor 1, los del resultado), VTK final y diagramas en
    ``m_<etapa>…``; la línea principal no ve la rama y termina en la base."""
    path = _etapas(tmp_path, MARCO_PLASTICO, [("carga", _punta("ux: 3.0e5"), NL),
                                              ("viento", _punta("ux: 1.0e4"), LIN)], SALIDA_MARCO)
    model = solidum.load_yaml(path)
    res = model.solve(write_output=True)
    principal = _leer(tmp_path / "m_historia.csv")
    rama = _leer(tmp_path / "m_viento_historia.csv")
    assert {f["stage"] for f in principal} == {"1"}
    assert [f["stage"] for f in rama] == ["2", "2"]
    assert [float(f["factor"]) for f in rama] == [0.0, 1.0]
    for col in ("ux", "R", "W", "M1", "Mmid"):
        assert rama[0][col] == principal[-1][col], col
    pert = res["viento"]
    dom = model.domain
    ux, rx = dom.nodes[4].dofs["ux"], dom.nodes[1].dofs["ux"]
    assert float(rama[1]["ux"]) == pytest.approx(pert.U[ux], rel=1e-9)
    assert float(rama[1]["R"]) == pytest.approx(pert.R[rx], rel=1e-9)
    assert float(rama[1]["M1"]) == pytest.approx(pert.element_forces[1].components["M"][0],
                                                 rel=1e-9)
    along = pert.internal_forces_along(dom.elements[1], 0.5).components["M"][0]
    assert float(rama[1]["Mmid"]) == pytest.approx(along, rel=1e-9)
    for nombre in ("m_viento_final.vtu", "m_viento_diagramas_final.csv"):
        assert (tmp_path / nombre).exists(), nombre
    final = meshio.read(tmp_path / "m_final.vtu").point_data["Displacements"]
    assert final[3, 0] == pytest.approx(res["carga"].U[ux], rel=1e-12)
    rama_final = meshio.read(tmp_path / "m_viento_final.vtu").point_data["Displacements"]
    assert rama_final[3, 0] == pytest.approx(pert.U[ux], rel=1e-12)


@pytest.mark.parametrize("primera", ["no_lineal", "lineal"])
def test_el_diagrama_de_la_rama_es_el_del_resultado_de_la_perturbacion(tmp_path, primera):
    """Un solo evaluador de diagramas (revisión del plan del paso C,
    hallazgos 4 y 10): el archivo de diagramas de la rama de un marco
    corrotacional con P-Δ y peso propio da, en cada estación, lo mismo que
    ``SolveResult.internal_forces_along`` de la perturbación; sobre la base
    capturada (con términos geométricos) y sobre la virgen (sin ellos)."""
    n = 4
    solver = NL if primera == "no_lineal" else LIN
    path = _etapas(tmp_path, _marco_corrotacional(n),
                   [("carga", _carga_marco(n, 2.0e3, -4.0e5), solver),
                    ("viento", _carga_marco(n, 5.0e3, 0.0, peso=False), LIN)],
                   "output:\n  file_name: m\n  results: {diagrams: true}\n")
    model = solidum.load_yaml(path)
    res = model.solve(write_output=True)
    pert = res["viento"]
    filas = _leer(tmp_path / "m_viento_diagramas_final.csv")
    assert filas
    for eid in range(1, n + 1):
        mias = [f for f in filas if int(f["element"]) == eid]
        xi = np.array([float(f["xi"]) for f in mias])
        along = pert.internal_forces_along(model.domain.elements[eid], xi)
        for c in ("N", "V", "M"):
            np.testing.assert_allclose([float(f[c]) for f in mias], along.components[c],
                                       rtol=1e-8, atol=1e-6, err_msg=f"{eid} {c}")


def _diagrama_y_extremos(result, elem):
    along = result.internal_forces_along(elem, np.array([0.0, 1.0]))
    ends = result.element_forces[elem.id]
    return along, ends


@pytest.mark.parametrize("primera", ["no_lineal", "lineal"])
def test_el_diagrama_coincide_con_sus_extremos_en_toda_perturbacion(tmp_path, primera):
    """Revisión del plan del paso C, hallazgo 4; consulta del teórico del
    2026-12-16: en ξ = 0 y ξ = 1 el diagrama da las fuerzas de extremo del
    resultado. Sobre la base virgen de un estático lineal antes se apartaba en
    Δl·V_i,b (59 N·m *medido*): los términos geométricos se sumaban sin el
    giro de ejes de los extremos."""
    n = 3
    solver = NL if primera == "no_lineal" else LIN
    path = _etapas(tmp_path, _marco_corrotacional(n, inclinado=0.6),
                   [("carga", _carga_marco(n, 0.0, -3.0e5, peso=False), solver),
                    ("empuje", _carga_marco(n, 4.0e4, 0.0, peso=False), LIN)], "")
    res = solidum.run_yaml(path)
    model = solidum.load_yaml(path)
    for eid in range(1, n + 1):
        along, ends = _diagrama_y_extremos(res["empuje"], model.domain.elements[eid])
        for c in ("N", "V", "M"):
            np.testing.assert_allclose(along.components[c], ends.components[c],
                                       rtol=1e-9, atol=1e-6, err_msg=f"{eid} {c}")


def test_los_diagramas_de_la_rama_solo_se_escriben_en_su_instante_final(tmp_path):
    """Revisión del plan del paso C, hallazgo 10: ``at`` con factores de la
    línea principal no tiene sentido en la perturbación."""
    salida = SALIDA_MARCO.replace("diagrams: true", "diagrams: {at: [0.5, 1.0]}")
    path = _etapas(tmp_path, MARCO_PLASTICO, [("carga", _punta("ux: 3.0e5"), NL),
                                              ("viento", _punta("ux: 1.0e4"), LIN)], salida)
    solidum.load_yaml(path).solve(write_output=True)
    rama = sorted(p.name for p in tmp_path.glob("m_viento_diagramas_*.csv"))
    assert rama == ["m_viento_diagramas_final.csv", "m_viento_diagramas_indice.csv"]
    assert (tmp_path / "m_diagramas_0002.csv").exists()


# --- Energías -------------------------------------------------------------------

def _placa_yaml(material, cls="Quad4", nx=8, ny=4):
    Lx, Ly = 2.0, 0.5
    nodes, elems = [], []
    nid = lambda i, j: 1 + i + j * (nx + 1)
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append(f"  - {{id: {nid(i, j)}, coords: [{i * Lx / nx!r}, {j * Ly / ny!r}]}}")
    e = 1
    for j in range(ny):
        for i in range(nx):
            ns = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
            elems.append(f"  - {{id: {e}, type: {cls}, nodes: {ns}, material: 1, "
                         f"thickness: 0.1}}")
            e += 1
    bcs = "\n".join(f"  - {{node_id: {nid(0, j)}, ux: 0.0, uy: 0.0}}" for j in range(ny + 1))
    tip = nid(nx, ny // 2)
    texto = ("nodes:\n" + "\n".join(nodes) + f"\nmaterials:\n  - {material}\n"
             "elements:\n" + "\n".join(elems) + f"\nboundary_conditions_by_node:\n{bcs}\n")
    derecha = [nid(nx, j) for j in range(ny + 1)]
    return texto, tip, derecha


TCD = ("{id: 1, type: TensionCompressionDamage2D, E: 2.0e10, nu: 0.2, f_t: 2.0e6, G_f: 100.0, "
       "hypothesis: plane_strain}")


@pytest.mark.parametrize("batch", [True, False], ids=["familias", "por_elemento"])
def test_la_energia_de_la_rama_es_la_del_modelo_linealizado(tmp_path, batch):
    """Q16 (g2) (decisión del usuario del 2026-12-16; teórico, revisión del
    plan del paso C, hallazgo 3): en la rama, la energía almacenada es la del
    modelo linealizado, ``E = E_b + (W − W_b)``, y la disipada queda en la de
    la base. Con daño de tracción y compresión en Quad4, ½·u·f la hacía
    variar un 8.4 % de ΔW (*medido*). El trabajo de la primera fila es el de
    la línea principal (los acumuladores del padre)."""
    texto, tip, derecha = _placa_yaml(TCD)
    cargas = ", ".join(f"{{node_id: {nd}, ux: 150.0}}" for nd in derecha)
    texto += textwrap.dedent(f"""\
        stages:
          - name: carga
            boundary_conditions_by_node:
              - {{node_id: {tip}, uy: -1.2e-3}}
            solver: {{type: NonlinearSolver, num_steps: 12}}
          - name: empuje
            loads: {{point_loads: [{cargas}]}}
            solver: {{type: LinearSolver}}
        output:
          file_name: m
          history:
            columns:
              - {{name: W, energy: external_work}}
              - {{name: E, energy: elastic}}
              - {{name: D, energy: dissipated}}
        """)
    path = tmp_path / "m.yaml"
    path.write_text(texto, encoding="utf-8")
    model = solidum.load_yaml(path)
    model.assembler.batch = batch
    res = model.solve(write_output=True)
    principal = _leer(tmp_path / "m_historia.csv")
    rama = _leer(tmp_path / "m_empuje_historia.csv")
    assert float(principal[-1]["D"]) > 0.0                     # la etapa dañó
    assert rama[0]["W"] == principal[-1]["W"]
    W0, W1 = float(rama[0]["W"]), float(rama[1]["W"])
    assert abs(W1 - W0) > 1e-6 * abs(W0)
    # El trabajo de la perturbación, por su cuenta (teórico, verificación del
    # paso C-ii, observación 1): sin carga en la base (desplazamiento
    # impuesto, que no se mueve en la rama), ΔW = ½·ΔF·ΔU.
    dU = res["empuje"].U - res["carga"].U
    dW = sum(0.5 * 150.0 * dU[model.domain.nodes[nd].dofs["ux"]] for nd in derecha)
    assert abs((W1 - W0) - dW) <= 2 * _impreso((rama[0], "W"), (rama[1], "W"))
    E0, E1 = float(rama[0]["E"]), float(rama[1]["E"])
    tol = _impreso(*((f, c) for f in rama for c in ("W", "E", "D")))
    assert abs((E1 - E0) - (W1 - W0)) <= 2 * tol
    assert abs((W1 - W0) - (E1 - E0)) <= 1e-6 * abs(W1 - W0)
    assert abs(float(rama[1]["D"]) - float(rama[0]["D"])) <= tol


def test_la_energia_por_zona_de_la_rama_continua_la_de_la_linea_principal(tmp_path):
    """Revisión del plan del paso C, hallazgo 3; teórico, hallazgo 4: la zona
    de la rama hereda sus acumuladores (su trabajo de la primera fila es el de
    la línea principal) y no repite la comprobación de esfuerzos iniciales,
    que con la etapa base daría un error falso."""
    texto, tip, derecha = _placa_yaml(TCD)
    cargas = ", ".join(f"{{node_id: {nd}, ux: 150.0}}" for nd in derecha)
    zona = "{ids: [1, 2, 3, 4, 9, 10, 11, 12]}"
    texto += textwrap.dedent(f"""\
        stages:
          - name: carga
            boundary_conditions_by_node:
              - {{node_id: {tip}, uy: -1.2e-3}}
            solver: {{type: NonlinearSolver, num_steps: 12}}
          - name: empuje
            loads: {{point_loads: [{cargas}]}}
            solver: {{type: LinearSolver}}
        output:
          file_name: m
          history:
            columns:
              - {{name: Wz, energy: external_work, elements: {zona}}}
              - {{name: Ez, energy: elastic, elements: {zona}}}
              - {{name: Dz, energy: dissipated, elements: {zona}}}
        """)
    path = tmp_path / "m.yaml"
    path.write_text(texto, encoding="utf-8")
    solidum.load_yaml(path).solve(write_output=True)
    principal = _leer(tmp_path / "m_historia.csv")
    rama = _leer(tmp_path / "m_empuje_historia.csv")
    assert rama[0]["Wz"] == principal[-1]["Wz"]
    dW = float(rama[1]["Wz"]) - float(rama[0]["Wz"])
    assert dW != 0.0
    tol = _impreso(*((f, c) for f in rama for c in ("Wz", "Ez", "Dz")))
    assert abs(float(rama[1]["Ez"]) - float(rama[0]["Ez"]) - dW) <= 2 * tol
    assert abs(float(rama[1]["Dz"]) - float(rama[0]["Dz"])) <= tol


ARMADURA_CORROTACIONAL = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [2.0, 0.0]}
  - {id: 3, coords: [1.0, 0.4]}
materials:
  - {id: 1, type: Elastic1D, E: 2.0e11}
elements:
  - {id: 1, type: Truss2DCorot, nodes: [1, 3], material: 1, A: 1.0e-4}
  - {id: 2, type: Truss2DCorot, nodes: [2, 3], material: 1, A: 1.0e-4}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, ux: 0.0, uy: 0.0}
"""


def test_dos_perturbaciones_seguidas_no_dependen_del_orden(tmp_path):
    """Revisión del plan del paso C, hallazgo 3 (``m7``); teórico, hallazgo 5:
    el hijo de la segunda perturbación se construía con la base de la primera
    instalada y su comprobación «fuerzas internas en U = 0» rechazaba
    'elastic'. Ahora hereda los veredictos del padre: las dos ramas tienen la
    misma primera fila (la base) y sus energías."""
    carga = "{point_loads: [{node_id: 3, uy: -2.0e4}]}"
    salida = textwrap.dedent("""\
        output:
          file_name: m
          history:
            columns:
              - {name: v, displacement: {node: 3, dof: uy}}
              - {name: W, energy: external_work}
              - {name: E, energy: elastic}
        """)
    path = _etapas(tmp_path, ARMADURA_CORROTACIONAL,
                   [("carga", carga, NL), ("a", "{point_loads: [{node_id: 3, ux: 1.0e3}]}", LIN),
                    ("b", "{point_loads: [{node_id: 3, uy: -1.0e3}]}", LIN)], salida)
    model = solidum.load_yaml(path)
    res = model.solve(write_output=True)
    a = _leer(tmp_path / "m_a_historia.csv")
    b = _leer(tmp_path / "m_b_historia.csv")
    for col in ("v", "W", "E"):
        assert a[0][col] == b[0][col], col
    # El trabajo de cada perturbación, por su cuenta (teórico, verificación del
    # paso C-ii, observación 1): con carga en la base, ΔW = (F_b + ½·ΔF)·ΔU,
    # de primer orden en ΔU.
    nudo = model.domain.nodes[3].dofs
    for rama, filas, (fx, fy) in (("a", a, (1.0e3, 0.0)), ("b", b, (0.0, -1.0e3))):
        dU = res[rama].U - res["carga"].U
        dW = (0.5 * fx) * dU[nudo["ux"]] + (-2.0e4 + 0.5 * fy) * dU[nudo["uy"]]
        W0, W1 = float(filas[0]["W"]), float(filas[1]["W"])
        assert abs((W1 - W0) - dW) <= 2 * _impreso((filas[0], "W"), (filas[1], "W")), rama
    tol = _impreso(*((f, c) for f in b for c in ("W", "E")))
    assert abs((float(b[1]["E"]) - float(b[0]["E"]))
               - (float(b[1]["W"]) - float(b[0]["W"]))) <= 2 * tol


# --- Línea principal (revisión del plan del paso C, hallazgo 2) ----------------

def _placa_elastica(tmp_path, etapas, salida):
    texto, tip, derecha = _placa_yaml(
        "{id: 1, type: Elastic2D, E: 2.0e8, nu: 0.3, hypothesis: plane_strain, density: 2.0}",
        nx=6, ny=2)
    texto += "stages:\n"
    for nombre, carga, solver in etapas:
        texto += f"  - name: {nombre}\n"
        if carga:
            texto += f"    loads: {{point_loads: [{{node_id: {tip}, {carga}}}]}}\n"
        texto += f"    solver: {solver}\n"
    path = tmp_path / "m.yaml"
    path.write_text(texto + salida, encoding="utf-8")
    return path, tip


SALIDA_PLACA = """\
output:
  file_name: m
  results: {frequency: last_step, integration_points: true}
  history:
    columns:
      - {name: v, displacement: {node: TIP, dof: uy}}
      - {name: R, reaction: {node: 1, dof: uy}}
"""


def test_lineal_y_perturbacion_la_linea_principal_termina_en_el_estado_lineal(tmp_path):
    """Cambio intencionado (plan del paso C §0.3): antes ``m_final.vtu`` y la
    única fila de la historia eran la perturbación, con la etiqueta y la carga
    de la primera etapa. Ahora la línea principal termina en el estado lineal
    (con la nube de puntos de ese estado) y la perturbación va a su rama."""
    path, tip = _placa_elastica(tmp_path, [("lin", "uy: -1.0e4", LIN),
                                           ("pert", "ux: 2.0e3", LIN)], "")
    path.write_text(path.read_text(encoding="utf-8")
                    + SALIDA_PLACA.replace("TIP", str(tip)), encoding="utf-8")
    model = solidum.load_yaml(path)
    res = model.solve(write_output=True)
    dom = model.domain
    vy, ry = dom.nodes[tip].dofs["uy"], dom.nodes[1].dofs["uy"]
    principal = _leer(tmp_path / "m_historia.csv")
    assert [f["stage"] for f in principal] == ["1"]
    assert float(principal[0]["v"]) == pytest.approx(res["lin"].U[vy], rel=1e-9)
    assert float(principal[0]["R"]) == pytest.approx(res["lin"].R[ry], rel=1e-9)
    final = meshio.read(tmp_path / "m_final.vtu")
    np.testing.assert_allclose(final.point_data["Displacements"][tip - 1, 1], res["lin"].U[vy],
                               rtol=1e-12)
    rama = _leer(tmp_path / "m_pert_historia.csv")
    assert float(rama[1]["v"]) == pytest.approx(res["pert"].U[vy], rel=1e-9)
    # La nube del estado lineal: los esfuerzos de σ(U_lin), por punto.
    nube = meshio.read(tmp_path / "m_puntos_final.vtu").point_data
    el = dom.elements[1]
    s = el.compute_gauss_state(res["lin"].U)["stress"]
    m = nube["Element_Id"] == 1
    np.testing.assert_allclose(nube["Sigma_XX"][m], s[:, 0], rtol=1e-9,
                               atol=1e-9 * np.max(np.abs(s)))
    nube_rama = meshio.read(tmp_path / "m_pert_puntos_final.vtu").point_data
    s = el.compute_gauss_state(res["pert"].U)["stress"]
    np.testing.assert_allclose(nube_rama["Sigma_XX"][m], s[:, 0], rtol=1e-9,
                               atol=1e-9 * np.max(np.abs(s)))


@pytest.mark.parametrize("segunda", ["modal", "no_lineal"])
def test_la_etapa_lineal_da_su_fila_a_la_linea_principal(tmp_path, segunda):
    """Antes, ``[lineal, modal]`` escribía sólo el encabezado de la historia
    (sin VTK) y ``[lineal, no lineal]`` no tenía la fila de la etapa lineal
    (*medido* por el arquitecto, ``m1`` y ``m5``)."""
    solver = ("{type: ModalSolver, n_modes: 2}" if segunda == "modal"
              else "{type: NonlinearSolver, num_steps: 2}")
    carga = "" if segunda == "modal" else "uy: -5.0e3"
    path, tip = _placa_elastica(tmp_path, [("lin", "uy: -1.0e4", LIN), ("dos", carga, solver)],
                                "")
    path.write_text(path.read_text(encoding="utf-8")
                    + SALIDA_PLACA.replace("TIP", str(tip)), encoding="utf-8")
    res = solidum.load_yaml(path).solve(write_output=True)
    principal = _leer(tmp_path / "m_historia.csv")
    assert principal[0]["stage"] == "1"
    assert (tmp_path / "m_final.vtu").exists()
    if segunda == "no_lineal":
        assert [f["stage"] for f in principal] == ["1", "2", "2"]
        assert float(principal[-1]["v"]) == pytest.approx(
            res["dos"].U[solidum.load_yaml(path).domain.nodes[tip].dofs["uy"]], rel=1e-9)
    else:
        assert len(principal) == 1


def test_una_etapa_lineal_escribe_lo_mismo_que_el_analisis_unico(tmp_path):
    """La fila de la etapa lineal lee el estado confirmado (el commit de
    salida) y el análisis único el de prueba: son el mismo registro y dan los
    mismos archivos (bit a bit)."""
    unico, por_etapas = tmp_path / "unico", tmp_path / "etapas"
    unico.mkdir()
    por_etapas.mkdir()
    path, tip = _placa_elastica(por_etapas, [("lin", "uy: -1.0e4", LIN)], "")
    path.write_text(path.read_text(encoding="utf-8")
                    + SALIDA_PLACA.replace("TIP", str(tip)), encoding="utf-8")
    texto, tip, _ = _placa_yaml(
        "{id: 1, type: Elastic2D, E: 2.0e8, nu: 0.3, hypothesis: plane_strain, density: 2.0}",
        nx=6, ny=2)
    (unico / "m.yaml").write_text(
        texto + f"point_loads_by_node:\n  - {{node_id: {tip}, uy: -1.0e4}}\n"
        + "solver: {type: LinearSolver}\n" + SALIDA_PLACA.replace("TIP", str(tip)),
        encoding="utf-8")
    solidum.load_yaml(path).solve(write_output=True)
    solidum.load_yaml(unico / "m.yaml").solve(write_output=True)
    a, b = _leer(unico / "m_historia.csv"), _leer(por_etapas / "m_historia.csv")
    assert [{k: v for k, v in f.items() if k != "stage"} for f in b] == a
    for nombre in ("m_final.vtu", "m_puntos_final.vtu"):
        va, vb = meshio.read(unico / nombre), meshio.read(por_etapas / nombre)
        for k in va.point_data:
            np.testing.assert_array_equal(va.point_data[k], vb.point_data[k], err_msg=k)
        for k in va.cell_data:
            np.testing.assert_array_equal(va.cell_data[k][0], vb.cell_data[k][0], err_msg=k)


# --- Lectura del YAML -------------------------------------------------------------

@pytest.mark.parametrize("nombres,motivo", [
    (("final",), "línea principal"),
    (("puntos_x",), "línea principal"),
    (("viento", "Viento"), "mismos archivos"),
    (("...",), "no tiene letras"),
])
def test_los_nombres_de_las_perturbaciones_estaticas_se_validan_al_leer(tmp_path, nombres,
                                                                         motivo):
    """Plan del paso C §0.5: los nombres de las perturbaciones estáticas se
    validan como los de las ramas en el tiempo; antes ``final`` corría y no
    escribía la perturbación."""
    etapas = [("carga", _punta("ux: 1.0e5"), NL)]
    etapas += [(repr(nm), _punta("ux: 1.0e3"), LIN) for nm in nombres]
    path = _etapas(tmp_path, MARCO_PLASTICO, etapas, "")
    with pytest.raises(YamlValidationError, match=motivo):
        YamlParser(str(path)).parse()


def test_las_perturbaciones_estaticas_son_ramas_de_salida(tmp_path):
    """``branch_stages`` reúne las dos perturbaciones con pasos; la modal no
    escribe salida por pasos. La comprobación previa de la salida (los
    elementos con estado propio) se hace también con una perturbación
    estática."""
    path = _etapas(tmp_path, MARCO_PLASTICO, [
        ("carga", _punta("ux: 1.0e5"), NL), ("estatica", _punta("ux: 1.0e3"), LIN),
        ("modos", "", "{type: ModalSolver, n_modes: 2}"),
        ("vibra", "", "{type: NewmarkSolver, t_end: 0.004, dt: 0.001}")], "")
    parser = YamlParser(str(path))
    parser.parse()
    assert parser.branch_stages() == [1, 3]
    assert parser.time_branch_stages() == [3]


class _EstaticoDeRigidezFija:
    """Un solver estático de rigidez fija N+1 que no deriva de ``LinearSolver``
    (para la prueba de la regla única)."""

    PIPELINE_KIND = "static"
    FIXED_STIFFNESS = True
    linear_algebra = "auto"

    def __init__(self, assembler, **_):
        self.assembler = assembler


def test_la_regla_de_la_perturbacion_estatica_es_una_sola(tmp_path, monkeypatch):
    """Revisión del plan del paso C, hallazgo 9; del diff de C-ii, hallazgo 4:
    ``run`` y el plan de etapas del YAML clasifican con la misma regla
    (``static_perturbation``: estático de rigidez fija sobre un estado), no
    por la clase ``LinearSolver``. Un solver N+1 estático de rigidez fija es
    una perturbación en Python y en el YAML."""
    from solidum.math.solvers import perturbation
    from solidum.math.solvers._shared import static_perturbation
    from solidum.math.solvers.model_checks import solver_fixed_stiffness
    from solidum.registry import SolverRegistry
    for name in SolverRegistry.names():
        cls = SolverRegistry.get(name)
        esperado = (getattr(cls, "PIPELINE_KIND", "static") == "static"
                    and solver_fixed_stiffness(cls, {}))
        assert static_perturbation(cls, True, {}) == esperado, name
        assert not static_perturbation(cls, False, {}), name
    # En Python: va a la perturbación lineal.
    llamadas = []
    real = perturbation.linear_perturbation
    monkeypatch.setattr(perturbation, "linear_perturbation",
                        lambda *a, **k: llamadas.append(1) or real(*a, **k))
    dom, asm, tip = _placa_python()
    r = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=2),
                    F_applied=_fuerza(dom, tip, 0.0, -1.0e4))
    p = solidum.run(dom, assembler=asm, solver=_EstaticoDeRigidezFija(asm),
                    F_applied=_fuerza(dom, tip, 2.0e3, 0.0), previous=r)
    assert llamadas == [1] and p.perturbation
    # En el YAML: el plan de etapas la marca como perturbación.
    monkeypatch.setitem(SolverRegistry._items, "_EstaticoDeRigidezFija", _EstaticoDeRigidezFija)
    path = _etapas(tmp_path, MARCO_PLASTICO, [
        ("carga", _punta("ux: 1.0e5"), NL), ("otra", _punta("ux: 1.0e3"), "{type: _EstaticoDeRigidezFija}")],
        "")
    parser = YamlParser(str(path))
    parser.parse()
    assert [p.perturbation for p in parser.stage_plan()] == [False, True]
    assert parser.branch_stages() == [1]


def test_un_linearsolver_sobre_una_etapa_de_un_modelo_termico_da_un_error_claro(tmp_path):
    """Antes, ``AttributeError: 'NoneType' object has no attribute
    'virgin'`` (*medido*): la perturbación lineal supone un estado mecánico."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_thermal_yaml import _pared_plana
    texto = _pared_plana(nx=2, solver_block=(
        "stages:\n  - name: a\n    solver: {type: LinearSolver}\n"
        "  - name: b\n    solver: {type: LinearSolver}"))
    path = tmp_path / "t.yaml"
    path.write_text(texto, encoding="utf-8")
    from solidum.utils.yaml_parser import YamlValidationError
    with pytest.raises(YamlValidationError,          # al leer (ADR 0049, paso 4b)
                       match=r"stages\[1\] \('b'\): LinearSolver: .*sólo tiene elementos térmicos"):
        solidum.run_yaml(path)
    uno = tmp_path / "uno.yaml"
    uno.write_text(_pared_plana(nx=2), encoding="utf-8")
    m = solidum.load_yaml(uno)
    r = m.solve()
    with pytest.raises(ValueError, match="sólo tiene elementos térmicos"):
        solidum.run(m.domain, assembler=m.assembler, solver=LinearSolver(m.assembler),
                    F_applied=np.zeros(m.domain.total_dofs), previous=r)


# --- Base virgen: dónde vale el registro (revisión del diff de C-i, hallazgo 2) ---

def _placa_python(cls=Quad4, batch=False, mat=None, nx=4):
    mat = mat or Elastic2D(E=2.0e8, nu=0.3, hypothesis="plane_strain", density=2.0)
    dom = Domain()
    ids = {}
    for j in range(3):
        for i in range(nx + 1):
            ids[i, j] = dom.add_node(1 + i + j * (nx + 1), [i * 2.0 / nx, j * 0.25])
    e = 1
    for j in range(2):
        for i in range(nx):
            dom.add_element(cls(e, [ids[i, j], ids[i + 1, j], ids[i + 1, j + 1],
                                    ids[i, j + 1]], mat, thickness=0.3))
            e += 1
    for j in range(3):
        ids[0, j].fix_dof("ux", 0.0)
        ids[0, j].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    return dom, Assembler(dom, batch=batch), ids[nx, 1]


def _fuerza(dom, nodo, fx, fy):
    F = np.zeros(dom.total_dofs)
    F[nodo.dofs["ux"]] += fx
    F[nodo.dofs["uy"]] += fy
    return F


@pytest.mark.parametrize("batch", [True, False], ids=["familias", "por_elemento"])
def test_con_la_base_virgen_el_registro_vale_donde_se_evaluo_o_se_confirmo(batch):
    """Con la base virgen, el registro confirmado vale en ``U_lin`` tras el
    estático lineal (se lee tal cual, bit a bit) y el de prueba donde se
    evaluó el modelo por última vez; en otro ``U``, la salida recalcula el
    esfuerzo del modelo linealizado. Familias y elementos sueltos deciden
    igual (gemelos ``Family._elements_off_base`` y
    ``Element._reads_registry``)."""
    dom, asm, tip = _placa_python(batch=batch)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_fuerza(dom, tip, 0.0, -1.0e4))
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_fuerza(dom, tip, 2.0e3, 0.0), previous=r)
    el = dom.elements[3]
    assert el._reads_registry(r.U, trial=False)
    assert not el._reads_registry(p.U, trial=False)
    np.testing.assert_array_equal(np.vstack(el.output_point_stresses(r.U)),
                                  np.vstack(el.state.stresses))
    lin = el.compute_gauss_state(p.U)["stress"]
    np.testing.assert_allclose(np.vstack(el.output_point_stresses(p.U)), lin, rtol=1e-12)
    asm.assemble_non_linear_system(p.U)          # el registro de prueba, en U_pert
    assert el._reads_registry(p.U, trial=True)
    assert not el._reads_registry(r.U, trial=True)
    np.testing.assert_array_equal(np.vstack(el.output_point_stresses(p.U, trial=True)),
                                  np.vstack(el.state.stresses_trial))
    if batch:
        from solidum.math.batch.postprocess import family_of
        fam = family_of(el)
        todos = np.arange(fam.n_elements)
        for U in (r.U, p.U):
            for trial in (False, True):
                por_familia = fam._elements_off_base(U, todos, trial)
                por_elemento = [not e._reads_registry(U, trial) for e in fam.elements]
                np.testing.assert_array_equal(por_familia, por_elemento)


def test_con_la_base_virgen_la_salida_tl_fuera_del_registro_es_la_del_padre():
    """Variante en ``u = 0`` de los sólidos de Lagrangiano total (spec
    ``Quad4TL`` Q4): fuera del registro, la salida recalculada desde ``U`` es
    la que deja la evaluación linealizada en ``U`` (las medidas del padre)."""
    dom, asm, tip = _placa_python(cls=Quad4TL)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_fuerza(dom, tip, 0.0, -1.0e4))
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_fuerza(dom, tip, 2.0e3, 0.0), previous=r)
    el = dom.elements[3]
    fuera = el.point_output(p.U)
    asm.assemble_non_linear_system(p.U)
    dentro = el.compute_point_output(p.U, trial=True)
    for k in ("stress", "pk2_stress", "strain", "green_lagrange_strain", "F"):
        np.testing.assert_allclose(fuera[k], dentro[k], rtol=1e-12,
                                   atol=1e-12 * np.max(np.abs(dentro[k])), err_msg=k)
    np.testing.assert_allclose(np.vstack(el.output_point_stresses(p.U)),
                               np.vstack(el.state.stresses_trial), rtol=1e-12)


def test_con_la_base_virgen_la_barra_corrotacional_fuera_del_registro_es_la_linealizada():
    dom = Domain()
    n1, n2, n3 = dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [2.0, 0.0]), dom.add_node(3, [1.0, 0.4])
    dom.add_element(Truss2DCorot(1, [n1, n3], Elastic1D(E=2.0e11), A=1.0e-4))
    dom.add_element(Truss2DCorot(2, [n2, n3], Elastic1D(E=2.0e11), A=1.0e-4))
    for nd in (n1, n2):
        nd.fix_dof("ux", 0.0)
        nd.fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_fuerza(dom, n3, 0.0, -2.0e4))
    p = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_fuerza(dom, n3, 3.0e3, 0.0), previous=r)
    el = dom.elements[1]
    fuera = np.vstack(el.output_point_stresses(p.U))
    asm.assemble_non_linear_system(p.U)
    np.testing.assert_allclose(fuera, np.vstack(el.state.stresses_trial), rtol=1e-12)
    assert not np.allclose(fuera, np.vstack(el.state.stresses))


def test_el_integrador_lineal_desde_el_estado_virgen_no_recalcula_la_salida(tmp_path,
                                                                            monkeypatch):
    """En un integrador lineal sin etapa, la salida evalúa el modelo en cada
    instante y lee el registro de prueba, que vale allí: la nube y las sondas
    no recalculan (mismo coste y mismos bits que antes del paso C-ii). Por
    familias, cuenta toda reevaluación con ``_gauss_points`` salvo las de sus
    llamadores legítimos, que evalúan la cinemática de U o la celda (función
    pura de U): ``gauss_state`` y ``output_point_fields`` (la ε del acceso de
    las dos medidas, serie H3). Decide el método conocido más interno de la
    pila: una reevaluación pedida por ``output_point_stresses`` (también dentro
    del acceso de las dos medidas) o
    por un camino nuevo cuenta (revisión del arquitecto del diff del acceso a
    la deformación, hallazgo 8)."""
    import sys as _sys
    from solidum.core.element import Element
    from solidum.math.batch.family import Family
    llamadas = []
    real_el, real_fam = Element.linearized_point_stresses, Family._gauss_points
    legitimos = {"gauss_state", "output_point_fields"}
    conocidos = legitimos | {"output_point_stresses"}

    def familia(self, U, els):
        f = _sys._getframe(1)
        while f is not None and f.f_code.co_name not in conocidos:
            f = f.f_back
        if f is None or f.f_code.co_name not in legitimos:
            llamadas.append("fam")
        return real_fam(self, U, els)
    monkeypatch.setattr(Element, "linearized_point_stresses",
                        lambda self, U: llamadas.append("el") or real_el(self, U))
    monkeypatch.setattr(Family, "_gauss_points", familia)
    texto, tip, _ = _placa_yaml(
        "{id: 1, type: Elastic2D, E: 2.0e8, nu: 0.3, hypothesis: plane_strain, density: 2.0}",
        nx=4, ny=2)
    texto += textwrap.dedent(f"""\
        point_loads_by_node:
          - {{node_id: {tip}, uy: -1.0e3}}
        solver: {{type: NewmarkSolver, t_end: 0.003, dt: 0.001}}
        output:
          file_name: m
          results: {{frequency: all_steps, integration_points: true}}
          history:
            columns:
              - {{name: s, element: {{id: 1, var: stress, component: xx}}}}
        """)
    path = tmp_path / "m.yaml"
    path.write_text(texto, encoding="utf-8")
    solidum.load_yaml(path).solve(write_output=True)
    assert (tmp_path / "m_puntos_0002.vtu").exists()
    assert llamadas == []


def test_otro_ensamblador_del_mismo_dominio_sabe_donde_vale_el_registro():
    """El punto donde vale el registro confirmado vive con el registro, en el
    dominio (revisión del diff del paso C-ii, hallazgo 1): una base virgen
    instalada por otro ensamblador sabe que tras el estático lineal vale en
    ``U_lin``, no en ``u = 0`` (antes, en ``u = 0`` la salida daba el registro
    del estático, 3.7e5 en lugar de 0, *medido*)."""
    dom, asm, tip = _placa_python()
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_fuerza(dom, tip, 0.0, -1.0e4))
    otro = Assembler(dom, batch=False)
    p = solidum.run(dom, assembler=otro, solver=LinearSolver(otro),
                    F_applied=_fuerza(dom, tip, 2.0e3, 0.0), previous=r)
    assert p.linearization is not r.linearization
    el = dom.elements[3]
    assert el._reads_registry(r.U, trial=False)
    np.testing.assert_array_equal(np.vstack(el.output_point_stresses(r.U)),
                                  np.vstack(el.state.stresses))
    cero = np.vstack(el.output_point_stresses(np.zeros_like(r.U)))
    np.testing.assert_array_equal(cero, np.zeros_like(cero))


@pytest.mark.parametrize("batch", [True, False], ids=["familias", "por_elemento"])
@pytest.mark.parametrize("cambio", ["invalidate", "topologia", "sustitucion"])
def test_tras_un_cambio_del_modelo_no_se_supone_donde_vale_el_registro(batch, cambio):
    """Tras ``invalidate`` (el modelo cambió: aquí el módulo de un material) o
    un cambio de topología, la base virgen nueva no supone que el registro del
    último estático lineal siga valiendo en ``U_lin``: «no se sabe» y la salida
    recalcula (revisión del diff del paso C-ii, hallazgo 1: antes, 67 % con el
    material viejo e ``IndexError`` con un elemento nuevo, *medido*)."""
    dom, asm, tip = _placa_python(batch=batch)
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_fuerza(dom, tip, 0.0, -1.0e4))
    el = dom.elements[3]
    if cambio == "sustitucion":
        # Mismos grados de libertad, elemento nuevo (registro virgen): la
        # topología cambió aunque el campo tenga el mismo tamaño.
        el = Quad4(el.id, list(el.nodes), el.material, thickness=0.3)
        dom.replace_element(el)
    if cambio == "invalidate":
        el.material.E *= 2.0
        el.material.__init__(E=el.material.E, nu=el.material.nu,
                             hypothesis=el.material.hypothesis, density=2.0)
        asm.invalidate()
    elif cambio == "topologia":
        n = dom.add_node(99, [2.5, 0.25])
        dom.add_element(Truss2DCorot(99, [tip, n], Elastic1D(E=2.0e11, density=7850.0),
                                     A=1.0e-4))
        n.fix_dof("ux", 0.0)
        n.fix_dof("uy", 0.0)
        dom.generate_equation_numbers()
    if cambio in ("invalidate", "sustitucion"):
        solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_fuerza(dom, tip, 2.0e3, 0.0), previous=r)
        U = r.U
    else:
        # Otro análisis de rigidez fija sin etapa, que no confirma esfuerzos.
        F = _fuerza(dom, tip, 2.0e3, 0.0)
        t = solidum.run_transient(dom, assembler=asm, solver=NewmarkSolver(
            asm, t_end=2.0e-3, dt=1.0e-3, F_func=lambda _t: F))
        U = np.concatenate([r.U, np.zeros(dom.total_dofs - r.U.size)])
        assert np.all(np.isfinite(np.vstack(
            dom.elements[99].output_point_stresses(t.u_history[:, -1]))))
    assert not el._reads_registry(U, trial=False)
    np.testing.assert_allclose(np.vstack(el.output_point_stresses(U)),
                               el.compute_gauss_state(U)["stress"], rtol=1e-12)


# --- Barrido de comportamiento con la base virgen -------------------------------

class _RegistroVirgen:
    """Base virgen mínima para un elemento suelto: dónde vale cada registro."""

    def __init__(self):
        self.puntos = {True: None, False: None}

    def registry_point(self, trial):
        return self.puntos[trial]


def _nombres_con_esfuerzo_por_punto():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from solidum.core.point_quantity import has_point_stress_output
    from solidum.registry import ElementRegistry
    from test_element_contract_sweep import FABRICAS
    return sorted(n for n in FABRICAS if has_point_stress_output(ElementRegistry.get(n))
                  and not getattr(ElementRegistry.get(n), "OWN_STATE", False))


@pytest.mark.parametrize("nombre", _nombres_con_esfuerzo_por_punto())
def test_con_la_base_virgen_la_salida_fuera_del_registro_es_la_evaluacion_linealizada(nombre):
    """Barrido de comportamiento con las fábricas del arnés de contrato (paso
    C-ii): con la base virgen, tras un commit de salida en ``U₁``, la salida por
    punto en otro ``U₂`` (fuera del registro, por los ganchos y sin tocar el
    estado) es la que deja la evaluación linealizada en ``U₂``; igual
    ``point_output`` en quien convierte su estado. Un elemento N+1 que sólo
    diera la variante de la base capturada leería el registro de ``U₁``."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from solidum.core.element import converts_own_state
    from test_element_contract_sweep import ARNES_PROGRAMA_PRINCIPAL
    # Se buscan desplazamientos con los que la prueba actúe: la salida en U₂
    # distinta del registro de U₁.
    for semilla in range(16):
        el = ARNES_PROGRAMA_PRINCIPAL().construir(nombre)
        if getattr(el, "_L_geo", None) is not None:
            # Un cable sin pretensión no tiene rigidez en u = 0 (Q16): su
            # linealización es nula en todo U. Pretensado, sí.
            el = type(el)(el.id, el.nodes, el.material, A=el.A, L0=0.998 * el._L_geo)
        r = _salida_virgen_dentro_y_fuera(el, semilla)
        if r["actua"]:
            break
    assert r["actua"], "la prueba no actuó: la salida en U₂ es el registro de U₁"
    fuera, dentro = r["fuera"], r["dentro"]
    assert fuera.shape == dentro.shape
    tol = 1e-10 * max(np.max(np.abs(dentro)), 1e-300)
    np.testing.assert_allclose(fuera, dentro, rtol=1e-9, atol=tol)
    if r["fuera_po"] is not None:
        for clave, valor in r["dentro_po"].items():
            np.testing.assert_allclose(r["fuera_po"][clave], valor, rtol=1e-9,
                                       atol=1e-10 * max(np.max(np.abs(valor)), 1e-300),
                                       err_msg=clave)


def _salida_virgen_dentro_y_fuera(el, semilla):
    """Para el barrido con la base virgen: instala en ``el`` una base virgen
    mínima (captura en ``u = 0``), lo evalúa en ``U₁`` con commit de salida y
    devuelve su salida en ``U₂`` (fuera del registro, por los ganchos) y la
    que deja la evaluación linealizada en ``U₂`` (el registro de prueba)."""
    from solidum.core.element import converts_own_state
    from solidum.core.linearization import ElementLinearization
    k = 0
    for node in el.nodes:
        for dof in node.dofs:
            node.dofs[dof] = k
            k += 1
    rng = np.random.default_rng(semilla)
    escala = 2.0e-4 * max(np.abs(el.get_coordinate_matrix(ndim=3)).max(), 1.0)
    U1, U2 = escala * rng.standard_normal(k), escala * rng.standard_normal(k)
    local = lambda U: np.asarray(el.get_local_displacements(U), dtype=np.float64)
    reg = _RegistroVirgen()
    view = ElementLinearization(1, zero_base=True, registry=reg)
    el._linearization = view
    el.linearized_response(local(np.zeros(k)))          # captura en u = 0
    view.freeze()
    el.linearized_response(local(U1))                   # el estático lineal
    commit = getattr(el.state, "commit_stresses", None)
    if commit is not None:
        commit()
    reg.puntos = {True: U1, False: U1}
    registro_U1 = np.array(el.output_point_stresses(U1))
    fuera = np.array(el.output_point_stresses(U2))
    fuera_po = el.point_output(U2) if converts_own_state(el) else None
    el.linearized_response(local(U2))                   # la evaluación en U₂
    reg.puntos[True] = U2
    dentro = np.array(el.output_point_stresses(U2, trial=True))
    dentro_po = el.compute_point_output(U2, trial=True) if fuera_po is not None else None
    escala_s = max(np.max(np.abs(dentro)), np.max(np.abs(registro_U1)), 1e-300)
    actua = bool(np.max(np.abs(dentro - registro_U1)) > 1e-6 * escala_s)
    return {"fuera": fuera, "dentro": dentro, "fuera_po": fuera_po, "dentro_po": dentro_po,
            "actua": actua}


@pytest.mark.parametrize("batch", [True, False], ids=["familias", "por_elemento"])
def test_la_rama_no_toca_la_linea_principal(tmp_path, batch):
    """Revisión del diff del paso C-ii, hallazgo 3: ``[NL1, perturbación,
    NL2]`` da la misma historia principal que ``[NL1, NL2]`` (energías
    globales y por zona, sonda de esfuerzo), valor a valor: el hijo copia el
    estado del padre y no lo comparte (con las zonas compartidas, el trabajo
    de la zona de la línea principal crecía un 1.2 %, *medido*)."""
    texto, tip, derecha = _placa_yaml(TCD)
    cargas = ", ".join(f"{{node_id: {nd}, ux: 150.0}}" for nd in derecha)
    zona = "{ids: [1, 2, 3, 4, 9, 10, 11, 12]}"
    salida = textwrap.dedent(f"""\
        output:
          file_name: m
          history:
            columns:
              - {{name: W, energy: external_work}}
              - {{name: E, energy: elastic}}
              - {{name: Wz, energy: external_work, elements: {zona}}}
              - {{name: Ez, energy: elastic, elements: {zona}}}
              - {{name: s, element: {{id: 1, var: stress, component: xx}}}}
        """)
    filas = {}
    for con in (False, True):
        lineas = ["stages:", "  - name: carga", "    boundary_conditions_by_node:",
                  f"      - {{node_id: {tip}, uy: -1.0e-3}}",
                  "    solver: {type: NonlinearSolver, num_steps: 6}"]
        if con:
            lineas += ["  - name: empuje", f"    loads: {{point_loads: [{cargas}]}}",
                       "    solver: {type: LinearSolver}"]
        lineas += ["  - name: mas", "    boundary_conditions_by_node:",
                   f"      - {{node_id: {tip}, uy: -1.6e-3}}",
                   "    solver: {type: NonlinearSolver, num_steps: 4}"]
        etapas = "\n".join(lineas) + "\n"
        d = tmp_path / ("con" if con else "sin")
        d.mkdir()
        (d / "m.yaml").write_text(texto + etapas + salida, encoding="utf-8")
        model = solidum.load_yaml(d / "m.yaml")
        model.assembler.batch = batch
        model.solve(write_output=True)
        filas[con] = _leer(d / "m_historia.csv")
    assert (tmp_path / "con" / "m_empuje_historia.csv").exists()
    sin, con = filas[False], filas[True]
    assert len(sin) == len(con) == 10
    for a, b in zip(sin, con):
        for col in ("W", "E", "Wz", "Ez", "s"):
            assert a[col] == b[col], (a["step"], col)


class _BarraSoloCapturada(Truss2DCorot):
    """Un N+1 con el gancho del paso C-i, sólo para la base capturada (el
    patrón natural: ``_base_increment`` vale ``None`` con la base virgen y
    devuelve el registro)."""

    def linearized_point_stresses(self, U_global):
        du = self._base_increment(U_global)
        if du is None:
            return np.array([[self._state_stress(trial=False)]])
        geometry = self._current_geometry(self._base_displacements(), False)
        e_b = np.asarray(geometry[1:-1], dtype=np.float64)
        k = e_b.size
        L0 = float(self.L0)
        eps = float(geometry[-1]) / L0 + float(e_b @ (du[k:2 * k] - du[:k])) / L0
        return np.array([[float(np.asarray(self.material_probe(0, eps)[0]).reshape(-1)[0])]])


def test_el_barrido_con_la_base_virgen_detecta_un_gancho_solo_para_la_capturada():
    """Control del barrido anterior (revisión del diff del paso C-ii, hallazgo
    2): un elemento N+1 cuyo gancho sólo sabe de la base capturada pasa los
    barridos de C-i, pero con la base virgen su salida fuera del registro es
    el registro del estático (6.4 % *medido* por el arquitecto) y este
    barrido lo ve."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_element_contract_sweep import ARNES_PROGRAMA_PRINCIPAL
    base = ARNES_PROGRAMA_PRINCIPAL().construir("Truss2DCorot")
    el = _BarraSoloCapturada(base.id, base.nodes, base.material, A=base.A)
    r = _salida_virgen_dentro_y_fuera(el, 0)
    assert r["actua"]
    assert not np.allclose(r["fuera"], r["dentro"], rtol=1e-6)


def test_una_evaluacion_que_falla_a_medias_deja_el_registro_de_prueba_sin_punto():
    """Revisión del diff del paso C-ii, hallazgo 6: con la base virgen, una
    evaluación que falla a medias deja un registro de prueba mezclado; la
    salida no lo lee como válido donde se evaluó antes («no se sabe»: lo
    recalcula). Sin la anotación, 200 % de error *medido*."""
    dom, asm, tip = _placa_python()
    r = solidum.run(dom, assembler=asm, solver=LinearSolver(asm),
                    F_applied=_fuerza(dom, tip, 0.0, -1.0e4))
    asm.assemble_non_linear_system(r.U)              # registro de prueba en U₁
    ultimo = dom.elements[max(dom.elements)]

    def falla(self, u):
        raise RuntimeError("fallo a medias")
    ultimo.linearized_response = falla.__get__(ultimo)
    with pytest.raises(RuntimeError):
        asm.assemble_non_linear_system(3.0 * r.U)   # falla en el último elemento
    el = dom.elements[3]
    assert not el._reads_registry(r.U, trial=True)
    np.testing.assert_allclose(np.vstack(el.output_point_stresses(r.U, trial=True)),
                               el.compute_gauss_state(r.U)["stress"], rtol=1e-12)
