"""Marca común del análisis detenido (``AnalysisStoppedError``; ADR 0036,
punto 6, ampliación del 2026-12-19).

``python -m solidum`` explica sin traza y termina con el código 3 todo error
que detiene un análisis con una explicación para el usuario. Hasta el
2026-12-19 el comando llevaba una lista de tres tipos, y dos errores con
explicación salían como traza de Python con el código 1 (*medido*): el de una
etapa modal sobre una etapa con presión seguidora (validación N1.3) y el de un
modal sin masa. Ahora el comando reconoce la marca, y los barridos de abajo
vigilan quién la lleva, sacados del código y no de una lista a mano.
"""
import pytest

from solidum.core.errors import AnalysisStoppedError
from solidum.core.follower_load import FollowerLoadError

SEGUIDORA_Y_MODAL = """\
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh_material: 1
mesh_thickness: 0.1
mesh:
  structured:
    blocks:
      - {name: v, x: {length: 1.0, n: 4}, y: {length: 0.1, n: 1}}
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.0, hypothesis: plane_stress, density: 1.0}
boundary_conditions_by_group:
  v.xmin: {ux: 0.0, uy: 0.0}
stages:
  - name: carga
    loads:
      tractions_by_group:
        v.ymax: {pressure: 0.01}
    solver: {type: NonlinearSolver, num_steps: 2}
  - name: modos
    solver: {type: ModalSolver, n_modes: 2}
output:
  file_name: seg
  log_level: ERROR
"""

MODAL_SIN_MASA = """\
mesh_element: Quad4
mesh_material: 1
mesh_thickness: 1.0
mesh:
  structured:
    blocks:
      - {name: b, x: {length: 2.0, n: 2}, y: {length: 1.0, n: 1}}
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.2, hypothesis: plane_stress, density: 0.0}
boundary_conditions_by_group:
  b.xmin: {ux: 0.0, uy: 0.0}
solver: {type: ModalSolver, n_modes: 2}
output:
  file_name: sinmasa
  log_level: ERROR
"""


def _main(tmp_path, nombre, texto):
    from solidum.__main__ import main
    ruta = tmp_path / nombre
    ruta.write_text(texto, encoding="utf-8")
    return main([str(ruta)])


def test_python_m_solidum_explica_un_modal_sobre_una_etapa_con_presion_seguidora(
        tmp_path, capsys):
    """Error E4 del ADR 0047: el comando lo explica, termina con el código 3
    y conserva los resultados de la etapa con presión."""
    assert _main(tmp_path, "seg.yaml", SEGUIDORA_Y_MODAL) == 3
    err = capsys.readouterr().err
    assert "El análisis se detuvo" in err
    assert "ModalSolver: el análisis anterior tiene presión seguidora" in err
    assert "Resultados escritos hasta el último paso convergido" in err
    assert (tmp_path / "seg_final.vtu").is_file()


def test_python_m_solidum_explica_un_modal_sin_masa(tmp_path, capsys):
    assert _main(tmp_path, "sinmasa.yaml", MODAL_SIN_MASA) == 3
    err = capsys.readouterr().err
    assert "El análisis se detuvo" in err
    assert "ningún grado de libertad libre tiene masa" in err


def test_todo_error_del_diagnostico_lleva_la_marca_y_conserva_su_clase_de_python():
    """Barrido de las clases de error definidas en ``diagnostics`` (derivado
    del módulo): todas llevan la marca, y la clase de Python con la que las
    capturan los guiones no cambia."""
    from solidum.math.linalg.eigen import SemidefiniteMassError
    from solidum.math.solvers import diagnostics
    clases = [c for c in vars(diagnostics).values()
              if isinstance(c, type) and issubclass(c, BaseException)
              and c.__module__ == diagnostics.__name__]
    assert len(clases) >= 4
    for c in clases:
        assert issubclass(c, AnalysisStoppedError), c.__name__
    assert issubclass(diagnostics.SolverDivergedError, RuntimeError)
    assert issubclass(diagnostics.IllPosedSystemError, RuntimeError)
    assert issubclass(diagnostics.MechanismError, ValueError)
    assert issubclass(diagnostics.MasslessDofsError, SemidefiniteMassError)


def test_los_errores_de_presion_seguidora_no_admitida_llevan_la_marca():
    """Barrido de los generadores ``follower_*_error`` de los solvers (E3, E4,
    E5; derivados del módulo): dan un error con la marca, que sigue siendo
    ``FollowerLoadError``. El uso como arreglo de la carga, en cambio, es un
    error del guion y no la lleva: sale con su traza."""
    from solidum.math.solvers import _shared
    generadores = [f for n, f in vars(_shared).items()
                   if n.startswith("follower_") and n.endswith("_error") and callable(f)]
    assert len(generadores) >= 3
    for f in generadores:
        exc = f("XSolver")
        assert isinstance(exc, AnalysisStoppedError), f.__name__
        assert isinstance(exc, FollowerLoadError), f.__name__
    assert not issubclass(FollowerLoadError, AnalysisStoppedError)
