"""Análisis detenido con un elemento con estado propio (ADR 0036, punto 6;
ADR 0048, punto 4).

``CST_Embedded2D`` declara ``OWN_STATE``: su linealización en u = 0 no se
puede formar, y un análisis de rigidez fija desde el estado virgen lo rechaza
con una explicación. Hasta el 2026-12-19 ``python -m solidum`` la mostraba
con traza de Python y el código 1 (*medido*); ahora el error lleva la marca
común del análisis detenido y el comando la explica con el código 3.
"""
import subprocess
import sys

from solidum.core.errors import AnalysisStoppedError

ESTATICO_LINEAL = """\
user_modules: [discontinuities]
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [0.0, 1.0]}
materials:
  - {id: 1, type: Elastic2D, E: 30.0e9, nu: 0.2, hypothesis: plane_strain}
interface_materials:
  - {id: 1, type: CohesiveDamageIsotropic, sigma_t0: 2.5e6, G_f: 100.0,
     K_e: 1.0e13, softening: linear}
elements:
  - {id: 1, type: CST_Embedded2D, nodes: [1, 2, 3], material: 1, cohesive_material: 1}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
  - {node_id: 3, ux: 0.0}
point_loads_by_node:
  - {node_id: 2, ux: 1000.0}
solver: {type: LinearSolver}
output:
  file_name: propio
  log_level: ERROR
"""


def test_disc_python_m_solidum_explica_un_estatico_lineal_con_estado_propio(tmp_path):
    # El comando en un proceso aparte: un módulo de usuario sólo usa el
    # contrato público del programa principal, y ``solidum.__main__`` no lo es.
    ruta = tmp_path / "propio.yaml"
    ruta.write_text(ESTATICO_LINEAL, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "solidum", str(ruta)],
                          capture_output=True, encoding="utf-8", errors="replace",
                          cwd=tmp_path, timeout=300)
    # Desde D3 del ADR 0049 (paso 4b), al leer: código 2, mismo texto.
    assert proc.returncode == 2, proc.stderr
    assert "El modelo tiene errores" in proc.stderr
    assert "LinearSolver: el modelo tiene elementos con estado propio" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_disc_el_error_de_estado_propio_lleva_la_marca_y_sigue_siendo_value_error():
    from solidum.math.solvers.diagnostics import NonlinearAnalysisRequiredError
    assert issubclass(NonlinearAnalysisRequiredError, AnalysisStoppedError)
    assert issubclass(NonlinearAnalysisRequiredError, ValueError)
