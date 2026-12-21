"""Marca de entrada inválida (ADR 0049, punto 2) y decisión D1 del usuario.

Un dato inválido sale de ``python -m solidum`` con el código 2 y un mensaje
que nombra el parámetro, sin traza ni resultados, llegue por donde llegue.
Antes de la decisión D1, un área o un espesor no positivos corrían con el
código 0 y el resultado al revés, y un módulo ``.nan`` terminaba
diagnosticado como «matriz singular» con el código 3."""
import pytest

from solidum.__main__ import main
from solidum.core.errors import AnalysisStoppedError, InvalidParameterError, ModelInputError
from solidum.utils.yaml_parser import YamlValidationError

BARRA = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 200.0e9}
elements:
  - {id: 1, type: Truss2D, material: 1, A: 0.01, nodes: [1, 2]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
point_loads:
  - {node_id: 2, ux: 1000.0}
solver: {type: LinearSolver}
output: {log_level: ERROR}
"""

MALLA = """\
materials:
  - {id: 1, type: Elastic2D, E: 30000.0, nu: 0.2, hypothesis: plane_stress}
mesh_element: Quad4
mesh_thickness: 1.0
mesh:
  structured:
    blocks:
      - {name: a, material: 1, x: {length: 10, n: 2}, y: {length: 2, n: 1}}
boundary_conditions_by_group:
  a.xmin: {ux: 0.0, uy: 0.0}
point_loads_by_group:
  a.xmax: {uy: -1.0}
solver: {type: LinearSolver}
output: {log_level: ERROR}
"""


def _correr(tmp_path, texto, capsys):
    ruta = tmp_path / "m.yaml"
    ruta.write_text(texto, encoding="utf-8")
    codigo = main([str(ruta)])
    return codigo, capsys.readouterr().err


@pytest.mark.parametrize("texto, mensaje", [
    (BARRA.replace("A: 0.01", "A: -1"), "Truss2D(id=1): A debe ser positivo (se recibió -1)."),
    (BARRA.replace("A: 0.01", "A: 0"), "Truss2D(id=1): A debe ser positivo (se recibió 0)."),
    (BARRA.replace("E: 200.0e9", "E: .nan"), "Elastic1D: E debe ser un número finito (se recibió nan)."),
    (MALLA.replace("mesh_thickness: 1.0", "mesh_thickness: -1.0"),
     "Quad4(id=1): thickness debe ser positivo (se recibió -1.0)."),
], ids=["area_negativa", "area_nula", "modulo_nan", "espesor_negativo"])
def test_un_dato_invalido_sale_con_codigo_2_y_nombra_el_parametro(tmp_path, capsys, texto, mensaje):
    codigo, err = _correr(tmp_path, texto, capsys)
    assert codigo == 2
    assert "El modelo tiene errores" in err and mensaje in err
    assert "Traceback" not in err
    assert not (tmp_path / "m_final.vtu").exists()


def test_el_modelo_valido_sigue_corriendo(tmp_path, capsys):
    codigo, _ = _correr(tmp_path, BARRA, capsys)
    assert codigo == 0


def test_jerarquia_de_las_marcas():
    """``InvalidParameterError`` es la marca de entrada y un ``ValueError``
    (lo que capturan los guiones); ``YamlValidationError`` lleva la marca y
    no es ``ValueError`` (los ``except ValueError`` del lector la
    aplanarían). Ninguna es un análisis detenido."""
    assert issubclass(InvalidParameterError, ModelInputError)
    assert issubclass(InvalidParameterError, ValueError)
    assert issubclass(YamlValidationError, ModelInputError)
    assert not issubclass(YamlValidationError, ValueError)
    assert not issubclass(ModelInputError, AnalysisStoppedError)
    assert not issubclass(AnalysisStoppedError, ModelInputError)


def test_el_error_lleva_la_lista_de_problemas():
    e = InvalidParameterError("X: a mal; b mal.", ["X: a mal.", "X: b mal."])
    assert e.problems == ["X: a mal.", "X: b mal."]
    assert InvalidParameterError("X: a mal.").problems == ["X: a mal."]


# ---------------------------------------------------------------------------
# Paso 2b del ADR 0049: las comprobaciones de los constructores
# ---------------------------------------------------------------------------

MANDER = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
materials:
  - {id: 1, type: ManderConcrete1D, fc: 30.0e6, eps_c: 0.002, E: 30.0e9, eps_cu: 0.0035,
     ft: 3.0e6, G_f: 100.0}
elements:
  - {id: 1, type: Truss2D, material: 1, A: 0.01, nodes: [1, 2]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
point_loads:
  - {node_id: 2, ux: -1000.0}
solver: {type: LinearSolver}
output: {log_level: ERROR}
"""

CONFINADO = MANDER.replace(
    "fc: 30.0e6, eps_c: 0.002, E: 30.0e9, eps_cu: 0.0035,\n     ft: 3.0e6, G_f: 100.0",
    "confinement: {fc0: 30.0e6, f_yh: 400.0e6, eps_su: 0.1, eps_c0: 0.002, k_e: 0.95,"
    " rho_s: -0.01}")

DRUCKER = MALLA.replace(
    "{id: 1, type: Elastic2D, E: 30000.0, nu: 0.2, hypothesis: plane_stress}",
    "{id: 1, type: DruckerPrager2D, E: 30000.0, nu: 0.2, cohesion: 10.0, phi_deg: 20.0}")

QUAD4 = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [1.0, 1.0]}
  - {id: 4, coords: [0.0, 1.0]}
materials:
  - {id: 1, type: Elastic2D, E: 30000.0, nu: 0.2}
elements:
  - {id: 1, type: Quad4, material: 1, nodes: [1, 2, 3, 4], quadrature: '4x4'}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 4, ux: 0.0}
point_loads:
  - {node_id: 2, ux: 1.0}
solver: {type: LinearSolver}
output: {log_level: ERROR}
"""


@pytest.mark.parametrize("texto, mensaje", [
    # (i) signo de un solo parámetro: el marcador de la firma
    (BARRA.replace("E: 200.0e9", "E: -2.0e11"),
     "Elastic1D: E debe ser positivo (se recibió -200000000000.0)."),
    # (ii) rango, opción, cruce de parámetros
    (MALLA.replace("nu: 0.2", "nu: 0.6"), "Elastic2D: nu=0.6 fuera del rango admisible (-1, 0.5)."),
    (DRUCKER.replace("phi_deg: 20.0", "phi_deg: 20.0, psi_deg: 30.0"),
     "DruckerPrager2D: psi_deg debe cumplir 0 ≤ ψ ≤ φ"),
    # antes NotImplementedError: un dato del archivo
    (DRUCKER.replace("phi_deg: 20.0", "phi_deg: 20.0, hypothesis: plane_stress"),
     "DruckerPrager2D: hypothesis='plane_stress' no soportado."),
    # un nombre desconocido en un registro (UnknownComponentError)
    (QUAD4, "Quad4(id=1): Cuadratura '4x4' no registrada."),
    # combinación elemento × material: un método del material desde el
    # constructor del elemento; el elemento y el material, nombrados
    (MANDER, "Truss2D(id=1): ManderConcrete1D: la longitud característica h = 1 supera el límite"),
    # una función importada dentro del constructor (el confinamiento)
    (CONFINADO, "ManderConcrete1D: confinement: rho_s debe ser un número finito ≥ 0 (recibido -0.01)."),
    # un primitivo que el lector construye desde un mapa del YAML
    (BARRA.replace("solver: {type: LinearSolver}",
                   "solver: {type: NonlinearSolver, convergence: {rtol_force: -1.0}}"),
     "convergence: ConvergenceCriterion: rtol_force no puede ser negativo (se recibió -1.0)."),
], ids=["signo", "rango", "cruce", "opcion_no_admitida", "nombre_desconocido", "elemento_y_material",
        "confinamiento", "mapa_convergence"])
def test_las_comprobaciones_del_constructor_salen_con_codigo_2(tmp_path, capsys, texto, mensaje):
    """Hasta el paso 2b salían con la traza de Python y el código 1 (comprobado
    con el código anterior): un ``ValueError`` (o ``NotImplementedError``) sin
    la marca de entrada."""
    codigo, err = _correr(tmp_path, texto, capsys)
    assert "Traceback" not in err, err
    assert codigo == 2, err
    assert mensaje in err, err
