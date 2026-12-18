"""Rutas de salida de los sólidos en Lagrangiano total (ADR 0046 puntos 5 y 12;
revisión del arquitecto del 2026-11-30, A2, A3 y M6).

Toda ruta de salida da el mismo esfuerzo y el mismo σ_zz en cada punto con un
TL girado: celda VTK (media por elemento), nube de puntos, historia y
``compute_gauss_state``, para Cauchy y para PK2. El ángulo de la grieta se
escribe en los dos ejes, y el VTK declara la cinemática no lineal para la
escala real de la deformada.
"""
import csv
import logging

import meshio
import numpy as np
import pytest

import solidum
from solidum.core.domain import Domain
from solidum.elements.solid_tl import Quad4TL
from solidum.utils.vtk_exporter import VtkExporter

E_ID = 4


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


MODEL_2D = """\
materials:
  - {id: 1, type: Elastic2D, E: 2.0e8, nu: 0.3, hypothesis: plane_strain}
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh_thickness: 0.3
mesh:
  structured: {x: {length: 4.0, n: 8}, y: {length: 0.4, n: 2}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0}
tractions_by_group:
  xmax: {t: [0.0, -5.0e5]}
solver: {type: NonlinearSolver, num_steps: 12}
"""

MODEL_3D = """\
materials:
  - {id: 1, type: Elastic3D, E: 2.0e8, nu: 0.3}
mesh_element: Hex8
mesh_kinematics: total_lagrangian
mesh:
  structured: {x: {length: 4.0, n: 6}, y: {length: 0.4, n: 2}, z: {length: 0.3, n: 1}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0, uz: 0.0}
tractions_by_group:
  xmax: {t: [0.0, -4.0e5, 0.0]}
solver: {type: NonlinearSolver, num_steps: 12}
"""

COLUMNS = [("sxx", "stress", "xx"), ("szz", "stress", "zz"), ("smises", "stress", "mises"),
           ("Sxx", "pk2_stress", "xx"), ("Szz", "pk2_stress", "zz"), ("Smises", "pk2_stress", "mises"),
           ("exx", "strain", "xx"), ("Exx", "green_lagrange_strain", "xx")]


def _run(tmp_path, text):
    cols = "".join(f"      - {{name: {n}, element: {{id: {E_ID}, var: {v}, component: {c}, "
                   f"reduce: max}}}}\n" for n, v, c in COLUMNS)
    path = tmp_path / "m.yaml"
    path.write_text(text + "output:\n  file_name: m\n  results: {integration_points: true}\n"
                    f"  text_export: {{export: true, elements: [{E_ID}]}}\n"
                    "  history:\n    columns:\n" + cols, encoding="utf-8")
    model = solidum.load_yaml(path)
    result = model.solve(write_output=True)
    return model, result


def _last_row(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: float(v) for k, v in rows[-1].items() if v not in ("", None)}


def _cell_values(mesh, name, index):
    """Valor de la celda ``index`` (orden de los elementos) en el campo
    ``name``, recorriendo los bloques de celdas."""
    flat = np.concatenate([np.asarray(b) for b in mesh.cell_data[name]])
    return flat[index]


@pytest.mark.parametrize("text,dim", [(MODEL_2D, 2), (MODEL_3D, 3)])
def test_todas_las_rutas_dan_el_mismo_esfuerzo_con_un_tl_girado(tmp_path, text, dim):
    from solidum.utils.vtk_exporter import von_mises_rows
    model, r = _run(tmp_path, text)
    dom = model.domain
    tip = max(abs(r.U))
    assert tip > 0.3                                    # giro grande
    el = dom.elements[E_ID]
    out = el.point_output(r.U)
    sig, pk2 = out["stress"], out["pk2_stress"]
    assert np.max(np.abs(sig[:, 2])) > 0.0 if dim == 2 else True     # σ_zz de deformación plana
    scale = np.max(np.abs(sig))
    # compute_gauss_state (reevaluación del material) = almacén convertido.
    gs = el.compute_gauss_state(r.U)
    np.testing.assert_allclose(gs["stress"], sig[:, [0, 1, 3]] if dim == 2 else sig,
                               rtol=0, atol=1e-9 * scale)
    if dim == 2:
        np.testing.assert_allclose(gs["stress_zz"], sig[:, 2], rtol=0, atol=1e-9 * scale)
    # Celda VTK: media de los puntos.
    order = list(dom.elements)
    k = order.index(E_ID)
    final = meshio.read(tmp_path / "m_final.vtu")
    names = ("Sigma_XX", "Sigma_YY", "Sigma_ZZ", "Tau_XY", "Tau_YZ", "Tau_XZ")
    pk2_names = ("S_XX", "S_YY", "S_ZZ", "S_XY", "S_YZ", "S_XZ")
    for j, (a, b) in enumerate(zip(names, pk2_names)):
        assert _cell_values(final, a, k) == pytest.approx(sig[:, j].mean(), abs=1e-9 * scale)
        assert _cell_values(final, b, k) == pytest.approx(pk2[:, j].mean(), abs=1e-9 * scale)
    # Nube de puntos: cada punto del elemento.
    pts = meshio.read(tmp_path / "m_puntos_final.vtu")
    mine = np.asarray(pts.point_data["Element_Id"]) == E_ID
    order_pts = np.argsort(np.asarray(pts.point_data["Point"])[mine])
    for j, (a, b) in enumerate(zip(names, pk2_names)):
        np.testing.assert_allclose(np.asarray(pts.point_data[a])[mine][order_pts], sig[:, j],
                                   rtol=0, atol=1e-9 * scale)
        np.testing.assert_allclose(np.asarray(pts.point_data[b])[mine][order_pts], pk2[:, j],
                                   rtol=0, atol=1e-9 * scale)
    # Historia: máximo sobre los puntos del elemento.
    row = _last_row(tmp_path / "m_historia.csv")
    expected = {"sxx": sig[:, 0].max(), "szz": sig[:, 2].max(), "smises": von_mises_rows(sig).max(),
                "Sxx": pk2[:, 0].max(), "Szz": pk2[:, 2].max(),
                "Smises": von_mises_rows(pk2).max(),
                "exx": out["strain"][:, 0].max(), "Exx": out["green_lagrange_strain"][:, 0].max()}
    for name, value in expected.items():
        assert row[name] == pytest.approx(value, rel=1e-8, abs=1e-9 * abs(value) + 1e-30), name
    # Salida de texto: Von Mises del Cauchy medio del elemento (no del PK2;
    # revisión del arquitecto del diff del gemelo del esfuerzo, hallazgo 3),
    # con las 5 cifras que escribe.
    texto = (tmp_path / "m_text_export.txt").read_text(encoding="utf-8").splitlines()
    cabecera = next(ln.split() for ln in texto if ln.split()[:2] == ["Elmt", "Von_Mises"])
    filas = [ln.split() for ln in texto
             if ln.split()[:1] == [str(E_ID)] and len(ln.split()) == len(cabecera)]
    vm_texto = float(filas[-1][cabecera.index("Von_Mises")])
    vm_cauchy = von_mises_rows(sig.mean(axis=0))[0]
    assert vm_texto == pytest.approx(vm_cauchy, rel=1e-4)
    assert abs(von_mises_rows(pk2.mean(axis=0))[0] - vm_cauchy) > 1e-3 * vm_cauchy
    # Cauchy y PK2 difieren con el giro (si no, la prueba no distinguiría las rutas).
    assert np.max(np.abs(sig - pk2)) > 0.1 * scale


def test_el_vtk_declara_la_cinematica_no_lineal_y_la_deformada_va_a_escala_real(tmp_path):
    from solidum.post.plots import deformed_scale
    model, r = _run(tmp_path, MODEL_2D)
    final = meshio.read(tmp_path / "m_final.vtu")
    assert deformed_scale([final], "auto") == 1.0
    assert deformed_scale([final], 3.0) == 3.0
    # Sin elementos de cinemática no lineal: la regla del 5 %.
    model2, r2 = _run(tmp_path, MODEL_2D.replace("mesh_kinematics: total_lagrangian\n", ""))
    final2 = meshio.read(tmp_path / "m_final.vtu")
    assert deformed_scale([final2], "auto") != 1.0
    assert "Geometrically_Nonlinear" not in final2.cell_data


def test_angulo_de_la_grieta_en_los_dos_ejes():
    """Q11: grieta con normal a 30° en la referencia; tras un giro rígido de
    90°, ``theta`` sigue en 30° (el del material) y ``theta_current`` es
    120° ≡ −60° (el de la deformada, con F⁻ᵀ)."""
    from solidum.materials.fixed_smeared_crack_2d import FixedSmearedCrack2D
    dom = Domain()
    X = np.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]], float)
    nodes = [dom.add_node(i + 1, list(x)) for i, x in enumerate(X)]
    el = Quad4TL(1, nodes, FixedSmearedCrack2D(3.0e10, 0.0, 3.0e6, 100.0), thickness=0.2)
    dom.add_element(el)
    dom.generate_equation_numbers()
    t = np.radians(30.0)
    Q = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    stretch = Q @ np.diag([1.0 + 2.0e-4, 1.0]) @ Q.T
    U = np.zeros(dom.total_dofs)

    def impose(F):
        for k, n in enumerate(nodes):
            u = (F - np.eye(2)) @ X[k]
            U[n.dofs["ux"]], U[n.dofs["uy"]] = u
        el.compute_element_state(U[el.get_global_dof_indices()])
        el.state.commit()
    impose(stretch)
    theta0 = [v["theta"] for v in el.state.vars]
    np.testing.assert_allclose(theta0, np.radians(30.0), atol=1e-6)
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    # Giro de 90° con un cortante del 2 %, cuyas direcciones principales (45°)
    # no son la normal de la grieta: F⁻ᵀ·n₀ y F·n₀ difieren (≈ 2°).
    F = R @ (np.eye(2) + np.array([[0.0, 0.02], [0.02, 0.0]]))
    impose(F)
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p.vtu")
        VtkExporter(dom).export_integration_points(path, U)
        m = meshio.read(path)
    np.testing.assert_allclose(m.point_data["theta"], np.radians(30.0), atol=1e-6)
    n = np.linalg.inv(F).T @ np.array([np.cos(t), np.sin(t)])
    expected = np.arctan2(n[1], n[0])
    expected = expected - np.pi if expected > np.pi / 2 else expected
    expected = expected + np.pi if expected <= -np.pi / 2 else expected
    assert abs(expected - np.radians(-60.0)) > np.radians(0.3)     # el cortante cuenta
    np.testing.assert_allclose(m.point_data["theta_current"], expected, atol=1e-9)


def test_rayleigh_beta_con_tl_en_diferencia_central_no_lineal_es_error():
    from solidum.materials.elastic_2d import Elastic2D
    from solidum.math.assembly import Assembler
    from solidum.math.solvers.central_difference import CentralDifferenceSolver
    dom = Domain()
    xs = [[0, 0], [1, 0], [1, 1], [0, 1]]
    n = [dom.add_node(i + 1, list(map(float, p))) for i, p in enumerate(xs)]
    dom.add_element(Quad4TL(1, n, Elastic2D(2e5, 0.3, density=7.85e-9), thickness=0.3))
    for k in (0, 3):
        n[k].fix_dof("ux", 0.0)
        n[k].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    s = CentralDifferenceSolver(Assembler(dom), t_end=1e-6, dt=1e-7, nonlinear=True,
                                rayleigh={"alpha": 0.0, "beta": 1e-6},
                                F_func=lambda t: np.zeros(dom.total_dofs))
    with pytest.raises(ValueError, match="Rayleigh con β"):
        s.solve()
