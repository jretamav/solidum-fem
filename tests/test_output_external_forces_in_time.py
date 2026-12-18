"""``External_Forces`` del VTK en los análisis en el tiempo del YAML (defecto
M8 del ADR 0047, *medido* por el arquitecto el 2026-12-18).

En un análisis en el tiempo el escritor recibe el instante ``t`` donde un
estático recibe el factor de carga; antes escribía ``t·F`` (10 N en escalón
salían 1.25, 2.5, 3.75 y 5.0) y, en una etapa en el tiempo, cero. Ahora
escribe la carga que el solver aplica en ese instante: la constante de la
etapa anterior más la de la etapa, en escalón.

Barra (Truss2D, EA = 25, L = 1, ρ = 3) con el nodo 2 libre en x; cargas ≠ 1
y pasos de tiempo con ``t ≠ 1`` para que ningún factor sea la identidad.
"""
import glob
import os
import textwrap

import meshio
import numpy as np

import solidum

_MODEL = """\
    nodes:
      - {id: 1, coords: [0.0, 0.0]}
      - {id: 2, coords: [1.0, 0.0]}
    materials:
      - {id: 1, type: Elastic1D, E: 25.0, density: 3.0}
    elements:
      - {id: 1, type: Truss2D, material: 1, A: 1.0, nodes: [1, 2]}
    boundary_conditions_by_node:
      - {node_id: 1, ux: 0.0, uy: 0.0}
      - {node_id: 2, uy: 0.0}
    output:
      file_name: "t"
      results:
        frequency: "all_steps"
        nodal_results: ["Displacements", "External_Forces"]
    """


def _run(tmp_path, body: str) -> None:
    ruta = tmp_path / "t.yaml"
    ruta.write_text(textwrap.dedent(_MODEL) + textwrap.dedent(body), encoding="utf-8")
    solidum.run_yaml(ruta, write_output=True)


def _fx_node2(path) -> float:
    return float(meshio.read(path).point_data["External_Forces"][1][0])


def _instants(tmp_path, prefix: str) -> list[str]:
    return sorted(glob.glob(os.path.join(tmp_path, f"{prefix}_[0-9][0-9][0-9][0-9].vtu")))


def test_external_forces_of_a_transient_are_the_step_load_at_every_instant(tmp_path):
    _run(tmp_path, """\
        point_loads:
          - {node_id: 2, ux: 10.0}
        solver:
          type: NewmarkSolver
          t_end: 0.5
          dt: 0.125
        """)
    files = _instants(tmp_path, "t")
    assert len(files) == 4
    np.testing.assert_allclose([_fx_node2(f) for f in files], 10.0, rtol=0, atol=1e-12)
    assert _fx_node2(tmp_path / "t_final.vtu") == 10.0


def test_external_forces_of_a_time_stage_add_the_previous_constant_load(tmp_path):
    # Etapa estática (4 N, dos pasos: λ·4) y después una en el tiempo (6 N en
    # escalón): en ésta actúan 4 + 6 = 10 N en todo instante (antes, cero).
    _run(tmp_path, """\
        stages:
          - name: previa
            loads:
              point_loads:
                - {node_id: 2, ux: 4.0}
            solver: {type: NonlinearSolver, num_steps: 2}
          - name: escalon
            loads:
              point_loads:
                - {node_id: 2, ux: 6.0}
            solver: {type: NewtonNewmarkSolver, t_end: 0.5, dt: 0.125}
        """)
    fx = [_fx_node2(f) for f in _instants(tmp_path, "t")]
    np.testing.assert_allclose(fx[:2], [2.0, 4.0], rtol=0, atol=1e-12)
    assert len(fx) == 6
    np.testing.assert_allclose(fx[2:], 10.0, rtol=0, atol=1e-12)
    assert _fx_node2(tmp_path / "t_final.vtu") == 10.0


def test_external_forces_of_a_time_perturbation_branch_add_the_base_load(tmp_path):
    # Un integrador lineal sobre una etapa no lineal escribe en los archivos de
    # su rama (ADR 0048 punto 10), desde el estado base: también 4 + 6 N.
    _run(tmp_path, """\
        stages:
          - name: previa
            loads:
              point_loads:
                - {node_id: 2, ux: 4.0}
            solver: {type: NonlinearSolver, num_steps: 2}
          - name: rama
            loads:
              point_loads:
                - {node_id: 2, ux: 6.0}
            solver: {type: NewmarkSolver, t_end: 0.5, dt: 0.125}
        """)
    files = _instants(tmp_path, "t_rama")
    assert len(files) == 5
    np.testing.assert_allclose([_fx_node2(f) for f in files], 10.0, rtol=0, atol=1e-12)
    assert _fx_node2(tmp_path / "t_rama_final.vtu") == 10.0
