"""Presión seguidora en el YAML y en la salida (ADR 0047, paso 2b).

- El YAML: ``pressure`` sobre las caras de los sólidos TL es seguidora por
  omisión (decisión del usuario del 2026-11-29) y da lo mismo que la carga de
  Python (``Assembler.follower_pressure``); ``follower: false`` da la muerta de
  siempre; ``p`` es función de la posición de referencia (Q1); la normal en la
  expresión (E1) y un grupo con caras TL y de cinemática lineal sin
  ``follower`` (E2) son errores; las etapas la conservan.
- El escritor: la carga del instante evaluada con el modo del análisis
  (revisión del plan del paso 2, P1), una vez por instante (P16); el
  preproceso y el archivo de cargas, sobre la geometría inicial (B3).
- El barrido de «no silencio» por YAML (revisión del diff del paso 2a, B12):
  todo solver mecánico, con una presión seguidora en el archivo, o la aplica
  con la evaluación de su modo y equilibra, o lanza con el texto del ADR.

Modelo: voladizo de Quad4TL (L = 10, h = 1, E = 1e4, ν = 0) empotrado a la
izquierda con presión en la cara superior (curva abierta).
"""
import csv
import glob
import logging
import os
import textwrap

import meshio
import numpy as np
import pytest

import solidum
from solidum.core.follower_load import FollowerLoad, FollowerLoadError
from solidum.core.load_vector import LoadVector
from solidum.math.assembly import Assembler
from solidum.math.solvers import LinearSolver, NonlinearSolver
from solidum.utils.yaml_parser import YamlValidationError

P = 6.0


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


VOLADIZO = """\
materials:
  - {{id: 1, type: Elastic2D, E: 10000.0, nu: 0.0, hypothesis: plane_stress, density: 1.0}}
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh:
  structured: {{x: {{length: 10, n: {nx}}}, y: {{length: 1, n: 2}}}}
boundary_conditions_by_group:
  xmin: {{ux: 0.0, uy: 0.0}}
"""


def _write(tmp_path, body: str, nx: int = 20, name: str = "v") -> str:
    ruta = tmp_path / f"{name}.yaml"
    ruta.write_text(VOLADIZO.format(nx=nx) + textwrap.dedent(body), encoding="utf-8")
    return str(ruta)


def _top(dom):
    """Elementos de la cara superior (y = 1): su borde 2."""
    return [el for el in dom.elements.values()
            if min(n.coordinates[1] for n in el.nodes) > 0.49]


def _python(path, load, solver=lambda asm: NonlinearSolver(asm, num_steps=8)):
    """El mismo modelo leído del YAML, resuelto desde Python con ``load(asm,
    top)``."""
    m = solidum.load_yaml(path)
    dom, asm = m.domain, m.assembler
    r = solidum.run(dom, assembler=asm, solver=solver(asm), F_applied=load(asm, _top(dom)))
    return dom, asm, r


def _follower(p=P):
    return lambda asm, top: asm.follower_pressure([(el, "edge", 2, p) for el in top])


def _dead(asm, top, p=P):
    F = np.zeros(asm.domain.total_dofs)
    for el in top:
        F[el.get_global_dof_indices()] += el.compute_edge_traction(2, lambda x, n: -p * n)
    return F


NEWTON = "solver: {type: NonlinearSolver, num_steps: 8}\n"


# ---------------------------------------------------------------------------
# YAML
# ---------------------------------------------------------------------------

def test_a_pressure_on_tl_faces_is_a_follower_by_default_and_equals_the_python_load(tmp_path):
    path = _write(tmp_path, "tractions_by_group:\n  ymax: {pressure: 6.0}\n" + NEWTON)
    r = solidum.run_yaml(path)
    assert isinstance(r.F_applied, FollowerLoad) and r.converged
    _, _, r_py = _python(path, _follower())
    np.testing.assert_array_equal(r.U, r_py.U)
    np.testing.assert_array_equal(r.applied_forces, r_py.applied_forces)


def test_the_yaml_load_keeps_the_fixed_loads_beside_the_follower_pressure(tmp_path):
    tip = _tip_node(tmp_path, nx=20)
    path = _write(tmp_path, f"point_loads:\n  - {{node_id: {tip}, ux: 4.0}}\n"
                  "tractions_by_group:\n  ymax: {pressure: 6.0}\n" + NEWTON)
    r = solidum.run_yaml(path)

    def load(asm, top):
        F = np.zeros(asm.domain.total_dofs)
        F[asm.domain.nodes[tip].dofs["ux"]] = 4.0
        return _follower()(asm, top) + F

    _, _, r_py = _python(path, load)
    assert r.F_applied.fixed[r_py.F_applied.fixed != 0].tolist() == [4.0]
    np.testing.assert_array_equal(r.U, r_py.U)


def test_follower_true_on_tl_faces_is_the_same_follower_pressure(tmp_path):
    a = solidum.run_yaml(_write(tmp_path, "tractions_by_group:\n  ymax: {pressure: 6.0}\n"
                                + NEWTON, name="a"))
    b = solidum.run_yaml(_write(tmp_path, "tractions_by_group:\n  ymax: {pressure: 6.0, "
                                          "follower: true}\n" + NEWTON, name="b"))
    np.testing.assert_array_equal(a.U, b.U)


def test_follower_false_gives_the_dead_pressure_of_before(tmp_path):
    path = _write(tmp_path, "tractions_by_group:\n  ymax: {pressure: 6.0, follower: false}\n"
                  + NEWTON)
    model = solidum.load_yaml(path)
    assert not isinstance(model.parser.get_external_forces(), FollowerLoad)
    r = model.solve()
    _, _, r_py = _python(path, _dead)
    np.testing.assert_array_equal(r.U, r_py.U)
    # Medido: ux de la punta −3.93 con la seguidora y −2.92 con la muerta.
    follower = solidum.run_yaml(_write(tmp_path, "tractions_by_group:\n  ymax: {pressure: 6.0}\n"
                                       + NEWTON, name="seguidora"))
    assert np.abs(follower.U - r.U).max() > 0.5


def test_the_follower_pressure_field_is_a_function_of_the_reference_position(tmp_path):
    # Q1: p(X) con X la posición inicial; con p ≠ cte la diferencia con la
    # posición actual sería de orden 1 (la punta baja ≈ 7).
    path = _write(tmp_path, "tractions_by_group:\n  ymax: {pressure: '1.2 * x'}\n" + NEWTON)
    r = solidum.run_yaml(path)
    _, _, r_py = _python(path, lambda asm, top: asm.follower_pressure(
        [(el, "edge", 2, lambda X: 1.2 * X[0]) for el in top]))
    np.testing.assert_array_equal(r.U, r_py.U)


def test_a_follower_pressure_with_the_normal_in_its_expression_is_an_error(tmp_path):
    with pytest.raises(YamlValidationError, match="no admite 'nx', 'ny' ni 'nz'"):
        solidum.load_yaml(_write(tmp_path, "tractions_by_group:\n  ymax: {pressure: '6 * ny'}\n"
                                 + NEWTON))
    # Muerta, con la normal inicial: como siempre.
    model = solidum.load_yaml(_write(tmp_path, "tractions_by_group:\n  ymax: {pressure: "
                                               "'6 * ny', follower: false}\n" + NEWTON,
                                     name="muerta"))
    assert not isinstance(model.parser.get_external_forces(), FollowerLoad)


def test_an_invalid_follower_expression_reports_its_own_error_not_the_normal(tmp_path):
    with pytest.raises(YamlValidationError) as info:
        solidum.load_yaml(_write(tmp_path, "tractions_by_group:\n  ymax: {pressure: 'foo + 1'}\n"
                                 + NEWTON))
    assert "foo" in str(info.value) and "nx" not in str(info.value)


DOS_BLOQUES = """\
DefineConstant[ h = 0.5 ];
Point(1) = {0, 0, 0, h};
Point(2) = {1, 0, 0, h};
Point(3) = {2, 0, 0, h};
Point(4) = {2, 1, 0, h};
Point(5) = {1, 1, 0, h};
Point(6) = {0, 1, 0, h};
Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 5};
Line(5) = {5, 6};
Line(6) = {6, 1};
Line(7) = {2, 5};
Curve Loop(1) = {1, 7, 5, 6};
Plane Surface(1) = {1};
Curve Loop(2) = {2, 3, 4, -7};
Plane Surface(2) = {2};
Physical Surface("Izq") = {1};
Physical Surface("Der") = {2};
Physical Curve("Techo") = {4, 5};
Physical Curve("Apoyo") = {6};
"""


def _dos_bloques(tmp_path, carga: str, der: str = "kinematics: small_strain"):
    """Dos bloques; el izquierdo TL y el derecho según ``der``; la presión
    ``carga`` sobre el techo de los dos."""
    (tmp_path / "dos.geo").write_text(DOS_BLOQUES, encoding="utf-8")
    ruta = tmp_path / "dos.yaml"
    ruta.write_text(
        "materials:\n"
        "  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.0, hypothesis: plane_stress}\n"
        "mesh: {geometry: dos.geo, element_shape: quad}\n"
        "mesh_kinematics: total_lagrangian\n"
        "mesh_physical_groups:\n"
        "  Izq: {material: 1}\n"
        f"  Der: {{material: 1, {der}}}\n"
        "boundary_conditions_by_group:\n  Apoyo: {ux: 0.0, uy: 0.0}\n"
        f"tractions_by_group:\n  Techo: {{{carga}}}\n"
        "solver: {type: NonlinearSolver, num_steps: 2}\n", encoding="utf-8")
    return solidum.load_yaml(ruta)


def test_a_group_with_tl_and_linear_faces_needs_an_explicit_follower(tmp_path):
    pytest.importorskip("gmsh")
    with pytest.raises(YamlValidationError, match="el grupo 'Techo' tiene caras de elementos "
                                                  "de desplazamientos grandes"):
        _dos_bloques(tmp_path, "pressure: 1.0")
    model = _dos_bloques(tmp_path, "pressure: 1.0, follower: false")
    assert {type(e).__name__ for e in model.domain.elements.values()} == {"Quad4", "Quad4TL"}
    assert not isinstance(model.parser.get_external_forces(), FollowerLoad)
    with pytest.raises(YamlValidationError, match="follower: true sobre el elemento"):
        _dos_bloques(tmp_path, "pressure: 1.0, follower: true")
    # Con los dos bloques TL, el grupo es seguidor.
    model = _dos_bloques(tmp_path, "pressure: 1.0", der="material: 1")
    assert isinstance(model.parser.get_external_forces(), FollowerLoad)


class _LargeWithoutFaceData:
    """Elemento N+1 de desplazamientos grandes con cargas de borde pero sin
    los datos de cara de la presión seguidora (como uno de un módulo de
    usuario)."""
    GEOMETRICALLY_NONLINEAR = True
    id = 7

    def compute_edge_traction(self, k, t):
        return None


def test_a_large_displacement_element_without_follower_data_never_gets_a_silent_dead_pressure():
    # Revisión del diff del paso 2b, H2: antes del arreglo recibía una presión
    # muerta sin aviso (Reglas §5: sobre él la presión es seguidora).
    from solidum.utils.yaml_loads import _pressure_follows
    for follower in (None, True):
        spec = {"pressure": 1.0} if follower is None else {"pressure": 1.0, "follower": True}
        errors = []
        assert _pressure_follows(spec, [_LargeWithoutFaceData()], "tractions[0]", errors) is None
        assert len(errors) == 1
        assert "de desplazamientos grandes" in errors[0] and "no ofrece la presión" in errors[0]
        assert "cinemática lineal" not in errors[0]
    errors = []
    spec = {"pressure": 1.0, "follower": False}
    assert _pressure_follows(spec, [_LargeWithoutFaceData()], "x", errors) is False
    assert not errors


def test_a_yaml_follower_pressure_stays_a_follower_in_the_next_stage(tmp_path):
    tip = _tip_node(tmp_path, nx=20)
    path = _write(tmp_path, f"""\
        stages:
          - name: presion
            loads:
              tractions_by_group:
                ymax: {{pressure: 3.0}}
            solver: {{type: NonlinearSolver, num_steps: 4}}
          - name: punta
            loads:
              point_loads:
                - {{node_id: {tip}, uy: -2.0}}
            solver: {{type: NonlinearSolver, num_steps: 4}}
        """)
    staged = solidum.run_yaml(path)
    r1, r2 = staged["presion"], staged["punta"]
    assert isinstance(r2.F_constant, FollowerLoad) and isinstance(r2.F_applied, FollowerLoad)
    # La receta de Python del manual (constant_load = la carga de la anterior)
    # da lo mismo.
    m = solidum.load_yaml(path)
    dom, asm = m.domain, m.assembler
    p1 = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                     F_applied=_follower(3.0)(asm, _top(dom)))
    F2 = np.zeros(dom.total_dofs)
    F2[dom.nodes[tip].dofs["uy"]] = -2.0
    p2 = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4),
                     F_applied=F2, previous=p1)
    np.testing.assert_array_equal(r1.U, p1.U)
    np.testing.assert_array_equal(r2.U, p2.U)
    np.testing.assert_array_equal(r2.applied_forces, p2.applied_forces)


def test_a_nonlinear_yaml_stage_after_a_linear_one_with_follower_pressure_warns(tmp_path, caplog):
    # A1 desde las etapas del YAML (revisión del plan del paso 2, P13).
    path = _write(tmp_path, """\
        stages:
          - name: lineal
            loads:
              tractions_by_group:
                ymax: {pressure: 1.0}
            solver: {type: LinearSolver}
          - name: no_lineal
            loads: {}
            solver: {type: NonlinearSolver, num_steps: 2}
        """)
    logging.disable(logging.NOTSET)
    with caplog.at_level(logging.WARNING):
        solidum.run_yaml(path)
    assert any("ahora sigue a la cara deformada" in m for m in caplog.messages)


# ---------------------------------------------------------------------------
# Salida
# ---------------------------------------------------------------------------

SALIDA = """\
output:
  file_name: v
  results:
    frequency: all_steps
    nodal_results: [Displacements, External_Forces]
  history:
    columns:
      - {name: Rx, reaction: {dof: ux, group: xmin}}
      - {name: Ry, reaction: {dof: uy, group: xmin}}
"""


def _vtk_forces(path, dom) -> np.ndarray:
    """``External_Forces`` del VTK como vector global."""
    data = meshio.read(path).point_data["External_Forces"]
    F = np.zeros(dom.total_dofs)
    for k, node in enumerate(dom.nodes.values()):
        F[node.dofs["ux"]], F[node.dofs["uy"]] = data[k][0], data[k][1]
    return F


def _history(tmp_path) -> list[dict]:
    with open(tmp_path / "v_historia.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _support_reactions(dom, F_int, F):
    """Σ (F_int − F) en los nodos del empotramiento, por dirección."""
    nodes = [n for n in dom.nodes.values() if n.coordinates[0] == 0.0]
    return [sum(F_int[n.dofs[c]] - F[n.dofs[c]] for n in nodes) for c in ("ux", "uy")]


def test_the_output_writes_the_follower_load_evaluated_on_each_step(tmp_path):
    path = _write(tmp_path, "tractions_by_group:\n  ymax: {pressure: 6.0}\n" + NEWTON + SALIDA)
    model = solidum.load_yaml(path)
    steps = []
    r = model.solve(step_callback=lambda s, U, lam: steps.append((np.array(U), lam)),
                    write_output=True)
    dom, asm = model.domain, model.assembler
    files = sorted(glob.glob(os.path.join(tmp_path, "v_[0-9][0-9][0-9][0-9].vtu")))
    assert len(files) == len(steps) == 8
    rows = _history(tmp_path)
    for (U, lam), name, row in zip(steps, files, rows):
        f = np.asarray((lam * r.F_applied).evaluate(U, dom))
        scale = np.abs(f).max()
        # La carga sobre la cara deformada del paso (el VTK guarda Float64).
        np.testing.assert_allclose(_vtk_forces(name, dom), f, rtol=0, atol=1e-12 * scale)
        F_int = asm.assemble_non_linear_system(U)[1]
        Rx, Ry = _support_reactions(dom, F_int, f)
        assert float(row["Rx"]) == pytest.approx(Rx, rel=1e-9, abs=1e-9 * scale)
        assert float(row["Ry"]) == pytest.approx(Ry, rel=1e-9, abs=1e-9 * scale)
    # La del final: la del resultado.
    np.testing.assert_allclose(_vtk_forces(tmp_path / "v_final.vtu", dom), r.applied_forces,
                               rtol=0, atol=1e-12 * np.abs(r.applied_forces).max())
    # Sobre la cara deformada, no la inicial (medido: difieren en orden 1).
    f0 = np.asarray(r.F_applied.evaluate(np.zeros(dom.total_dofs), dom))
    assert np.abs(_vtk_forces(files[-1], dom) - f0).max() > 0.1 * np.abs(f0).max()


def test_the_linear_analysis_writes_the_pressure_on_the_undeformed_faces(tmp_path):
    path = _write(tmp_path, "tractions_by_group:\n  ymax: {pressure: 6.0}\n"
                  "solver: {type: LinearSolver}\n" + SALIDA)
    r = solidum.load_yaml(path).solve(write_output=True)
    m = solidum.load_yaml(path)
    dom = m.domain
    f0 = _dead(m.assembler, _top(dom))
    np.testing.assert_allclose(_vtk_forces(tmp_path / "v_final.vtu", dom), f0,
                               rtol=0, atol=1e-12 * np.abs(f0).max())
    # Reacciones de la historia: las que equilibran K₀·U con f(0).
    row = _history(tmp_path)[-1]
    nodes = [n for n in dom.nodes.values() if n.coordinates[0] == 0.0]
    for c, name in (("ux", "Rx"), ("uy", "Ry")):
        expected = sum(r.R[n.dofs[c]] for n in nodes)
        assert float(row[name]) == pytest.approx(expected, rel=1e-9, abs=1e-9)
    assert float(row["Ry"]) == pytest.approx(P * 10.0, rel=1e-9)     # p·L


def test_the_pre_process_and_the_loads_file_use_the_undeformed_faces(tmp_path):
    path = _write(tmp_path, "tractions_by_group:\n  ymax: {pressure: 6.0}\n" + NEWTON
                  + "output:\n  file_name: v\n  pre_process: {export: true}\n"
                    "  results: {nodal_results: [Displacements, External_Forces]}\n"
                    "  plots:\n    - {type: mesh}\n")
    solidum.load_yaml(path).solve(write_output=True)
    m = solidum.load_yaml(path)
    dom = m.domain
    f0 = _dead(m.assembler, _top(dom))
    np.testing.assert_allclose(_vtk_forces(tmp_path / "v_pre_proceso.vtu", dom), f0,
                               rtol=0, atol=1e-12 * np.abs(f0).max())
    with open(tmp_path / "v_cargas.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["kind"] == "node"]
    got = np.zeros(dom.total_dofs)
    for row in rows:
        node = dom.nodes[int(row["id"])]
        got[node.dofs["ux"]], got[node.dofs["uy"]] = float(row["Fx"]), float(row["Fy"])
    # El archivo se escribe con 10 cifras.
    np.testing.assert_allclose(got, f0, rtol=1e-9, atol=1e-12 * np.abs(f0).max())


def test_the_output_of_yaml_stages_evaluates_the_load_of_each_stage(tmp_path):
    # El modo llega a cada etapa (on_stage, P1): la constante de la etapa
    # anterior sigue a la cara.
    tip = _tip_node(tmp_path, nx=20)
    path = _write(tmp_path, textwrap.dedent(f"""\
        stages:
          - name: presion
            loads:
              tractions_by_group:
                ymax: {{pressure: 3.0}}
            solver: {{type: NonlinearSolver, num_steps: 4}}
          - name: punta
            loads:
              point_loads:
                - {{node_id: {tip}, uy: -2.0}}
            solver: {{type: NonlinearSolver, num_steps: 4}}
        """) + SALIDA)
    model = solidum.load_yaml(path)
    staged = model.solve(write_output=True)
    r2 = staged["punta"]
    dom = model.domain
    np.testing.assert_allclose(_vtk_forces(tmp_path / "v_final.vtu", dom), r2.applied_forces,
                               rtol=0, atol=1e-12 * np.abs(r2.applied_forces).max())
    nodes = [n for n in dom.nodes.values() if n.coordinates[0] == 0.0]
    row = _history(tmp_path)[-1]
    for c, name in (("ux", "Rx"), ("uy", "Ry")):
        expected = sum(r2.R[n.dofs[c]] for n in nodes)
        assert float(row[name]) == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_the_output_of_a_perturbation_over_a_linear_stage_writes_the_dead_pressure(tmp_path):
    # La rama estática (open_branch, P1): LinearSolver sobre una etapa lineal
    # con presión seguidora, las dos sobre la geometría inicial.
    path = _write(tmp_path, textwrap.dedent("""\
        stages:
          - name: lineal
            loads:
              tractions_by_group:
                ymax: {pressure: 1.0}
            solver: {type: LinearSolver}
          - name: perturbacion
            loads:
              tractions_by_group:
                ymax: {pressure: 2.0}
            solver: {type: LinearSolver}
        """) + SALIDA)
    model = solidum.load_yaml(path)
    staged = model.solve(write_output=True)
    pert = staged["perturbacion"]
    assert pert.perturbation
    dom = model.domain
    f0 = _dead(model.assembler, _top(dom), 3.0)
    np.testing.assert_allclose(pert.applied_forces, f0, rtol=0, atol=1e-12 * np.abs(f0).max())
    np.testing.assert_allclose(_vtk_forces(tmp_path / "v_perturbacion_final.vtu", dom), f0,
                               rtol=0, atol=1e-12 * np.abs(f0).max())


@pytest.mark.parametrize("frequency", ["all_steps", "last_step"])
@pytest.mark.parametrize("second,load", [
    # Rechaza la presión seguidora de la etapa anterior antes de su primer paso.
    ("{type: NewtonNewmarkSolver, t_end: 0.02, dt: 0.01}", "{}"),
    # Diverge en su primer paso, con una carga propia grande.
    ("{type: NonlinearSolver, num_steps: 1, max_iter: 1, adaptive: false}",
     "{point_loads: [{node_id: TIP, uy: -50.0}]}"),
])
def test_a_stage_stopped_before_its_first_step_keeps_the_load_of_the_last_written_instant(
        tmp_path, second, load, frequency):
    # Revisión del diff del paso 2b, H1 (medido por el arquitecto): el VTK
    # final escribía el último estado con la carga de la etapa nueva (0 o
    # 52.5 en lugar de 2.5). La carga queda atada al instante escrito: el
    # VTK final es el del modelo con sólo la primera etapa. Con 'last_step'
    # el último paso no evalúa la carga, y la evalúa el cierre.
    tip = _tip_node(tmp_path)
    first = ("stages:\n"
             "  - name: presion\n"
             "    loads: {tractions_by_group: {ymax: {pressure: 1.0}}}\n"
             "    solver: {type: NonlinearSolver, num_steps: 2}\n")
    second_stage = ("  - name: otra\n"
                    f"    loads: {load.replace('TIP', str(tip))}\n"
                    f"    solver: {second}\n")
    output = ("output:\n  file_name: v\n"
              f"  results: {{frequency: {frequency}, "
              "nodal_results: [Displacements, External_Forces]}\n")
    alone = tmp_path / "sola"
    alone.mkdir()
    solidum.load_yaml(_write(alone, first + output, nx=4)).solve(write_output=True)
    model = solidum.load_yaml(_write(tmp_path, first + second_stage + output, nx=4))
    with pytest.raises(Exception):
        model.solve(write_output=True)
    dom = model.domain
    expected = _vtk_forces(alone / "v_final.vtu", dom)
    assert np.abs(expected).max() > 1.0
    np.testing.assert_array_equal(_vtk_forces(tmp_path / "v_final.vtu", dom), expected)


def test_a_writer_without_the_follower_mode_is_an_internal_error_not_the_users(tmp_path):
    # Revisión del diff del paso 2b, H3: un escritor al que no le llegó el
    # modo no culpa al análisis del usuario (E3), nombra lo que falta.
    from solidum.utils.output_writer import OutputWriter
    m = solidum.load_yaml(_write(tmp_path, "solver: {type: NonlinearSolver}\n" + SALIDA))
    F = m.assembler.follower_pressure([(el, "edge", 2, P) for el in _top(m.domain)])
    w = OutputWriter(m.domain, m.assembler, m.parser.output_config, m.parser.filepath, F)
    with pytest.raises(RuntimeError, match="no recibió el modo del análisis"):
        w.step(1, np.zeros(m.domain.total_dofs), 1.0)


def test_the_writer_evaluates_the_load_once_per_instant(tmp_path, monkeypatch):
    from solidum.math.solvers import _shared
    calls = []
    real = _shared.applied_load
    monkeypatch.setattr(_shared, "applied_load",
                        lambda F, U, asm, mode: calls.append(1) or real(F, U, asm, mode))
    path = _write(tmp_path, "tractions_by_group:\n  ymax: {pressure: 6.0}\n"
                  "solver: {type: NonlinearSolver, num_steps: 3}\n"
                  + SALIDA + "  text_export: {export: true}\n")
    solidum.load_yaml(path).solve(write_output=True)
    # VTK, historia y texto en cada paso, más el VTK final: una por instante.
    assert len(calls) == 3


# ---------------------------------------------------------------------------
# Barrido de «no silencio» por YAML (B12)
# ---------------------------------------------------------------------------

#: Parámetros mínimos de cada solver del programa principal en el YAML del
#: barrido; con opción de rigidez fija (``FIXED_STIFFNESS_OPTION``), también
#: una entrada ``Nombre[opción]`` con la opción activada. Un solver nuevo sin
#: entrada hace fallar la prueba: un N+1 no queda fuera del barrido por
#: omisión (revisión del diff del paso 2b, H5).
PARAMS = {
    "LinearSolver": "{type: LinearSolver}",
    "NonlinearSolver": "{type: NonlinearSolver, num_steps: 2}",
    "ArcLengthSolver": "{type: ArcLengthSolver, max_lambda: 1.0, initial_dlambda: 0.5, "
                       "max_steps: 50}",
    "IndirectDisplacementSolver": "{type: IndirectDisplacementSolver, control: [{node: TIP, "
                                  "dof: uy, coef: -1.0}], initial_dlambda: 0.5, max_lambda: 1.0, "
                                  "max_steps: 50}",
    "ModalSolver": "{type: ModalSolver, n_modes: 2}",
    "ResponseSpectrumSolver": "{type: ResponseSpectrumSolver, n_modes: 2, direction: {dof_name: "
                              "uy}, spectrum: {type: tabulated, kind: Sa, periods: [0.1, 1.0, "
                              "10.0], values: [1.0, 1.0, 1.0]}}",
    "HarmonicSolver": "{type: HarmonicSolver, omega_min: 1.0, omega_max: 2.0, n_omega: 2}",
    "NewmarkSolver": "{type: NewmarkSolver, t_end: 0.02, dt: 0.01}",
    "HHTSolver": "{type: HHTSolver, t_end: 0.02, dt: 0.01}",
    "NewtonNewmarkSolver": "{type: NewtonNewmarkSolver, t_end: 0.02, dt: 0.01}",
    "NewtonHHTSolver": "{type: NewtonHHTSolver, t_end: 0.02, dt: 0.01}",
    "CentralDifferenceSolver": "{type: CentralDifferenceSolver, t_end: 2.0e-4, dt: 1.0e-4}",
    "CentralDifferenceSolver[nonlinear]": "{type: CentralDifferenceSolver, t_end: 2.0e-4, "
                                          "dt: 1.0e-4, nonlinear: true}",
    "ThetaMethodSolver": "{type: ThetaMethodSolver, n_steps: 2, dt: 0.01, T_initial: 0.0}",
}

#: Textos con que un análisis rechaza la presión seguidora (E3, E4, E5).
REFUSALS = ("todavía no la admite", "linealizar esa carga", "la carga nueva tiene presión "
            "seguidora")


def test_every_solver_has_sweep_parameters():
    from _programa_principal import nombres_programa_principal
    from solidum.math.solvers.model_checks import fixed_stiffness_option
    from solidum.registry import SolverRegistry
    wanted = []
    for name in nombres_programa_principal(SolverRegistry):
        wanted.append(name)
        option = fixed_stiffness_option(SolverRegistry.get(name))
        if option is not None:
            wanted.append(f"{name}[{option}]")
    missing = [n for n in wanted if n not in PARAMS]
    assert not missing, (f"Añada a PARAMS los parámetros mínimos de {missing}: el barrido de "
                         f"«no silencio» de la presión seguidora debe cubrir todo solver.")


def _tip_node(tmp_path, nx: int = 4) -> int:
    """Id del nodo de la punta inferior (x = 10, y = 0) del voladizo."""
    m = solidum.load_yaml(_write(tmp_path, "solver: {type: LinearSolver}\n", nx=nx, name="tip"))
    return next(n.id for n in m.domain.nodes.values()
                if n.coordinates[0] == 10.0 and n.coordinates[1] == 0.0)


def _check_static(result, path, tmp_path):
    """Un estático que aplicó la presión: con la evaluación del modo de su
    solver (``follower_mode``, la regla única: sobre la cara deformada si la
    sigue, sobre la inicial si es de rigidez fija), en equilibrio con ella y
    escrita así en el VTK final (revisión del diff del paso 2b, H4)."""
    from solidum.math.solvers._shared import LINEARIZES, follower_mode
    m = solidum.load_yaml(path)
    dom = m.domain
    assert isinstance(result.F_applied, FollowerLoad), path
    parser = m.parser.for_stage(m.parser.stages[-1]) if m.parser.stages else m.parser
    mode = follower_mode(parser.get_solver(m.assembler))
    U_eval = np.zeros(dom.total_dofs) if mode == LINEARIZES else result.U
    f = np.asarray(result.F_applied.evaluate(U_eval, dom))
    scale = np.abs(f).max()
    np.testing.assert_allclose(result.applied_forces, f, rtol=0, atol=1e-12 * scale)
    free = m.assembler.constraint_set.free_dofs(dom.total_dofs)
    np.testing.assert_allclose((np.asarray(result.R))[free], 0.0, atol=1e-6 * scale)
    np.testing.assert_allclose(_vtk_forces(tmp_path / "v_final.vtu", dom), f,
                               rtol=0, atol=1e-12 * scale)


SWEEP_OUTPUT = ("output:\n  file_name: v\n"
                "  results: {nodal_results: [Displacements, External_Forces]}\n")


@pytest.mark.parametrize("where", ["root", "stage"])
@pytest.mark.parametrize("name", sorted(PARAMS))
def test_no_solver_silences_a_yaml_follower_pressure(tmp_path, name, where):
    tip = _tip_node(tmp_path)
    solver = PARAMS[name].replace("TIP", str(tip))
    if where == "root":
        body = f"tractions_by_group:\n  ymax: {{pressure: 1.0}}\nsolver: {solver}\n"
    else:
        # La etapa que continúa lleva su propia carga (el arco la necesita).
        body = ("stages:\n"
                "  - name: presion\n"
                "    loads: {tractions_by_group: {ymax: {pressure: 1.0}}}\n"
                "    solver: {type: NonlinearSolver, num_steps: 2}\n"
                "  - name: otra\n"
                f"    loads: {{point_loads: [{{node_id: {tip}, uy: -0.1}}]}}\n"
                f"    solver: {solver}\n")
    path = _write(tmp_path, body + SWEEP_OUTPUT, nx=4)
    try:
        result = solidum.load_yaml(path).solve(write_output=True)
    except FollowerLoadError as exc:
        assert any(t in str(exc) for t in REFUSALS), str(exc)
        return
    final = getattr(result, "final", result)
    kind = type(final).__name__
    if kind == "SolveResult":
        _check_static(final, path, tmp_path)
    elif kind in ("ModalResult", "ResponseSpectrumResult") and where == "root":
        pass        # sin etapas, las cargas no forman parte del análisis (Q3)
    else:
        pytest.fail(f"{name} ({where}) devolvió {kind} con presión seguidora sin rechazarla ni "
                    f"comprobarse aquí su equilibrio (al admitirla, ampliar el barrido).")
