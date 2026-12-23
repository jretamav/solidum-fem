"""Marca común del análisis detenido (``AnalysisStoppedError``; ADR 0036,
punto 6, ampliación del 2026-12-19).

``python -m solidum`` explica sin traza y termina con el código 3 todo error
que detiene un análisis con una explicación para el usuario. Hasta el
2026-12-19 el comando llevaba una lista de tres tipos, y dos errores con
explicación salían como traza de Python con el código 1 (*medido*): el de una
etapa modal sobre una etapa con presión seguidora (validación N1.3) y el de un
modal sin masa. Ahora el comando reconoce la marca, y los barridos de abajo
vigilan quién la lleva, sacados del código y no de una lista a mano.

Segunda tanda (2026-12-19): el contacto y los elementos con estado propio en
un análisis de rigidez fija, el control indirecto cuya magnitud no crece o no
responde a la carga y el solver iterativo sin convergencia salían también con
traza y código 1 (*medido*). La prueba del elemento con estado propio está en
``tests/user/discontinuities/test_disc_analisis_detenido.py``: el único que lo
declara es del módulo de usuario.
"""
import functools

import numpy as np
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
    """Error E4 del ADR 0047. Desde D3 del ADR 0049 (paso 4b) sale al leer,
    con el mismo texto y el código 2, sin calcular ninguna etapa: no se
    escriben resultados de la etapa con presión."""
    assert _main(tmp_path, "seg.yaml", SEGUIDORA_Y_MODAL) == 2
    err = capsys.readouterr().err
    assert "El modelo tiene errores" in err
    assert "ModalSolver: el análisis anterior tiene presión seguidora" in err
    assert "Resultados escritos" not in err
    assert not (tmp_path / "seg_final.vtu").exists()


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


# --- Segunda tanda (2026-12-19) ----------------------------------------------

CONTACTO_LINEAL = """\
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.0}
interface_materials:
  - {id: 1, type: ContactPenalty, K_n: 1.0e5}
mesh_element: Quad4
mesh:
  structured:
    blocks:
      - {name: abajo, material: 1, x: {length: 2, n: 2}, y: {length: 1, n: 1}}
      - {name: arriba, material: 1, origin: [0, 1.1], x: {length: 2, n: 2}, y: {length: 1, n: 1}}
interfaces:
  - {name: junta, pair: [abajo.ymax, arriba.ymin], material: 1}
boundary_conditions_by_group:
  abajo.ymin: {ux: 0.0, uy: 0.0}
  arriba.ymax: {ux: 0.0, uy: -0.2}
solver: {type: LinearSolver}
output:
  file_name: contacto
  log_level: ERROR
"""

CONTROL_QUE_NO_CRECE = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [0.5, 0.0]}
  - {id: 3, coords: [1.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 1000.0}
elements:
  - {id: 1, type: Truss2D, material: 1, A: 1.0, nodes: [1, 2]}
  - {id: 2, type: Truss2D, material: 1, A: 1.0, nodes: [2, 3]}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
  - {node_id: 3, uy: 0.0}
point_loads_by_node:
  - {node_id: 3, ux: 10.0}
solver:
  type: IndirectDisplacementSolver
  initial_dlambda: 0.5
  control:
    - {node: 3, dof: ux, coef: -1.0}
output:
  file_name: indirecto
  log_level: ERROR
"""

LINEAL_ITERATIVO = """\
mesh_element: Quad4
mesh_material: 1
mesh_thickness: 1.0
mesh:
  structured:
    blocks:
      - {name: b, x: {length: 4.0, n: 8}, y: {length: 1.0, n: 2}}
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.2, hypothesis: plane_stress}
boundary_conditions_by_group:
  b.xmin: {ux: 0.0, uy: 0.0}
tractions_by_group:
  b.xmax: {t: [0.0, -1.0]}
solver: {type: LinearSolver, linear_algebra: "iterative:none"}
output:
  file_name: iterativo
  log_level: ERROR
"""


def test_python_m_solidum_explica_el_contacto_en_un_analisis_de_rigidez_fija(
        tmp_path, capsys):
    """Desde D3 del ADR 0049 (paso 4b), al leer: código 2, mismo texto."""
    assert _main(tmp_path, "contacto.yaml", CONTACTO_LINEAL) == 2
    err = capsys.readouterr().err
    assert "El modelo tiene errores" in err
    assert "LinearSolver: el contacto requiere un análisis no lineal" in err


def test_python_m_solidum_explica_un_control_indirecto_cuya_magnitud_no_crece(
        tmp_path, capsys):
    assert _main(tmp_path, "indirecto.yaml", CONTROL_QUE_NO_CRECE) == 3
    err = capsys.readouterr().err
    assert "El análisis se detuvo" in err
    assert "la magnitud controlada no crece" in err


def test_python_m_solidum_explica_el_solver_iterativo_que_no_converge(
        tmp_path, capsys, monkeypatch):
    """Con un presupuesto de una iteración: ningún modelo pequeño agota de
    forma reproducible las del valor por omisión (``ITERATIVE_MAX_ITER``)."""
    from solidum.math.linalg import dispatcher
    from solidum.math.linalg.iterative import IterativeSolver
    monkeypatch.setattr(dispatcher, "IterativeSolver",
                        functools.partial(IterativeSolver, max_iter=1))
    assert _main(tmp_path, "iterativo.yaml", LINEAL_ITERATIVO) == 3
    err = capsys.readouterr().err
    assert "El análisis se detuvo" in err
    assert "Solver iterativo (CG, precondicionador 'none') sin convergencia" in err


def test_el_control_indirecto_que_no_responde_a_la_carga_lleva_la_marca():
    """La magnitud controlada deja de responder a la carga a mitad del
    trazado (cᵀ·du_t ≈ 0 en el predictor de un paso). Ningún YAML pequeño
    llega ahí de forma reproducible (en el primer paso, cᵀ·du_t = 0 es el
    error de la magnitud que no crece), así que se prueba sobre el predictor.
    Sigue siendo ``RuntimeError``."""
    from solidum.math.solvers import IndirectDisplacementSolver
    solver = IndirectDisplacementSolver.__new__(IndirectDisplacementSolver)
    solver._c = np.array([1.0, 0.0])
    with pytest.raises(RuntimeError, match="no responde a la carga") as info:
        solver._predictor_dlambda(np.array([0.0, 1.0]), 1.0, 0.1)
    assert isinstance(info.value, AnalysisStoppedError)


def test_el_solver_iterativo_sin_convergencia_lleva_la_marca_y_sigue_siendo_runtime_error():
    """El corrector del Newton lo captura como ``IterativeNotConvergedError``
    y abandona el paso (ADR 0018 §5); la marca no cambia esa captura."""
    from solidum.math.linalg import IterativeNotConvergedError
    assert issubclass(IterativeNotConvergedError, AnalysisStoppedError)
    assert issubclass(IterativeNotConvergedError, RuntimeError)


NEWMARK_ITERATIVO = """\
mesh_element: Quad4
mesh_material: 1
mesh_thickness: 1.0
mesh:
  structured:
    blocks:
      - {name: b, x: {length: 4.0, n: 8}, y: {length: 1.0, n: 2}}
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.2, hypothesis: plane_stress, density: 1.0}
boundary_conditions_by_group:
  b.xmin: {ux: 0.0, uy: 0.0}
tractions_by_group:
  b.xmax: {t: [0.0, -1.0]}
solver: {type: NewmarkSolver, dt: 0.01, t_end: 0.05, linear_algebra: "iterative:none"}
output:
  file_name: newmark
  log_level: ERROR
"""


def test_el_solver_iterativo_sin_convergencia_en_la_masa_no_se_diagnostica_como_masa_singular(
        tmp_path, capsys, monkeypatch):
    """Hasta el 2026-12-19 la resolución con la masa (aceleración inicial)
    convertía todo ``RuntimeError`` en «la matriz de masa reducida es
    singular… algún DOF libre carece de masa», también la falta de
    convergencia del solver iterativo con masa en todos los grados de
    libertad (*medido*), y salía con traza y código 1."""
    from solidum.math.linalg import dispatcher
    from solidum.math.linalg.iterative import IterativeSolver
    monkeypatch.setattr(dispatcher, "IterativeSolver",
                        functools.partial(IterativeSolver, max_iter=1))
    assert _main(tmp_path, "newmark.yaml", NEWMARK_ITERATIVO) == 3
    err = capsys.readouterr().err
    assert "Solver iterativo (CG, precondicionador 'none') sin convergencia" in err
    assert "masa reducida es singular" not in err
