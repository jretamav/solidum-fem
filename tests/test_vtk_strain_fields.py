"""Deformaciones en el VTK por celda y en la nube de puntos (H3 de la validación
del paso C, 2026-12-17; plan en informes/analisis/plan_h3_deformaciones_vtk_2026-12-17.md).

``Epsilon_*``, ``Gamma_*`` y ``Epsilon_Max_Principal``: ε en los sólidos de
cinemática lineal, Almansi en los TL; ``E_*``, ``E_Gamma_*`` y
``E_Max_Principal`` (sólo con TL): Green-Lagrange, ε en los demás sólidos.
Cortante *engineering*; ``ε_zz`` de esfuerzo plano, la del material (``NaN`` si
no la da); ``NaN`` fuera de los sólidos.
"""
import csv
import logging

import meshio
import numpy as np
import pytest

import solidum
from solidum.utils.vtk_exporter import (
    GREEN_LAGRANGE_COMPONENT_NAMES,
    GREEN_LAGRANGE_PRINCIPAL_NAME,
    STRAIN_COMPONENT_NAMES,
    STRAIN_PRINCIPAL_NAME,
    VtkExporter,
)

EPS_NAMES = (*STRAIN_COMPONENT_NAMES, STRAIN_PRINCIPAL_NAME)
GL_NAMES = (*GREEN_LAGRANGE_COMPONENT_NAMES, GREEN_LAGRANGE_PRINCIPAL_NAME)

# Parámetros distintos de 1 (Reglas §6): módulo, Poisson, espesor, esfuerzo.
E_MOD, NU, THICK, SIGMA = 2.5e7, 0.27, 0.3, 1.2e4


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _cells(path) -> dict:
    """Campos por celda del VTK, concatenados en el orden de los elementos."""
    mesh = meshio.read(path)
    return {k: np.concatenate([np.asarray(b, dtype=float) for b in v])
            for k, v in mesh.cell_data.items()}


def _points(path) -> dict:
    return {k: np.asarray(v, dtype=float) for k, v in meshio.read(path).point_data.items()}


def _load(tmp_path, text: str):
    path = tmp_path / "m.yaml"
    path.write_text(text, encoding="utf-8")
    return solidum.load_yaml(path)


def _block(material: str, element="Quad4", tl=False, dim=2, solver=None, extra="",
           traction=None, bc=None, output=None) -> str:
    kin = "mesh_kinematics: total_lagrangian\n" if tl else ""
    if dim == 2:
        mesh = "mesh:\n  structured: {x: {length: 2.0, n: 4}, y: {length: 0.5, n: 2}}\n"
        thick = f"mesh_thickness: {THICK}\n"
    else:
        mesh = ("mesh:\n  structured: {x: {length: 2.0, n: 3}, y: {length: 0.5, n: 2}, "
                "z: {length: 0.4, n: 1}}\n")
        thick = ""
    text = (f"materials:\n  - {{id: 1, {material}}}\nmesh_element: {element}\n{kin}{thick}{mesh}")
    if bc:
        text += f"boundary_conditions_by_group:\n{bc}"
    if traction:
        text += f"tractions_by_group:\n  xmax: {{t: {traction}}}\n"
    text += f"solver: {solver or '{type: NonlinearSolver, num_steps: 1}'}\n"
    text += output or ("output:\n  file_name: m\n  results: {integration_points: true}\n")
    return text + extra


def _affine_U(domain, F: np.ndarray) -> np.ndarray:
    """``u = (F − I)·X`` en todos los nodos."""
    U = np.zeros(domain.total_dofs)
    d = F.shape[0]
    H = F - np.eye(d)
    names = ("ux", "uy", "uz")[:d]
    for node in domain.nodes.values():
        X = np.asarray(node.coordinates, dtype=float)[:d]
        u = H @ X
        for k, name in enumerate(names):
            U[node.dofs[name]] = u[k]
    return U


def _voigt_engineering(T: np.ndarray) -> np.ndarray:
    """``[xx, yy, zz, γxy, γyz, γxz]`` de un tensor 2×2 (zz = 0) o 3×3."""
    if T.shape == (2, 2):
        return np.array([T[0, 0], T[1, 1], 0.0, 2 * T[0, 1], 0.0, 0.0])
    return np.array([T[0, 0], T[1, 1], T[2, 2], 2 * T[0, 1], 2 * T[1, 2], 2 * T[0, 2]])


def _rotation(theta: float, d: int) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    R = np.eye(d)
    R[:2, :2] = [[c, -s], [s, c]]
    return R


def _assemble_at_zero(model):
    """Estado confirmado en ``U = 0`` y familias por lotes formadas."""
    U0 = np.zeros(model.domain.total_dofs)
    model.assembler.assemble_non_linear_system(U0)
    model.assembler.commit_all_states()
    assert model.assembler.families


def _export_both(model, U, tmp_path, tag):
    exp = VtkExporter(model.domain)
    exp.export(str(tmp_path / f"{tag}.vtu"), U)
    exp.export_integration_points(str(tmp_path / f"{tag}_p.vtu"), U)
    return _cells(tmp_path / f"{tag}.vtu"), _points(tmp_path / f"{tag}_p.vtu")


# --- Valores analíticos -------------------------------------------------------

@pytest.mark.parametrize("dim,stretch", [(2, (1.3, 0.85)), (3, (1.3, 0.85, 1.1)),
                                         (2, (1.0, 1.0)), (3, (1.0, 1.0, 1.0))])
def test_almansi_y_green_lagrange_exactos_en_un_estiramiento_girado_por_familias_y_sueltos(
        tmp_path, dim, stretch):
    """``F = R(60°)·diag(λ)`` uniforme: ``E = ½(Λ² − I)`` en ejes de la
    referencia y ``e = R·½(I − Λ⁻²)·Rᵀ`` en los de la deformada, en cada celda y
    cada punto, por familias y elemento a elemento; con ``λ = 1`` (giro rígido
    de 60°), las dos nulas."""
    material = ("type: Elastic2D, E: 2.5e7, nu: 0.27, hypothesis: plane_strain" if dim == 2
                else "type: Elastic3D, E: 2.5e7, nu: 0.27")
    bc = ("  xmin: {ux: 0.0, uy: 0.0}\n" if dim == 2 else "  xmin: {ux: 0.0, uy: 0.0, uz: 0.0}\n")
    model = _load(tmp_path, _block(material, "Quad4" if dim == 2 else "Hex8", tl=True, dim=dim,
                                   bc=bc))
    _assemble_at_zero(model)
    lam = np.diag(stretch)
    R = _rotation(np.pi / 3, dim)
    U = _affine_U(model.domain, R @ lam)
    E_exp = _voigt_engineering(0.5 * (lam @ lam - np.eye(dim)))
    e_exp = _voigt_engineering(R @ (0.5 * (np.eye(dim) - np.linalg.inv(lam @ lam))) @ R.T)
    used = stretch[:2] if dim == 2 else stretch       # en 2D, la principal del plano
    gl_max = max(0.5 * (s * s - 1.0) for s in used)
    e_max = max(0.5 * (1.0 - 1.0 / (s * s)) for s in used)
    for tag in ("lotes", "sueltos"):
        if tag == "sueltos":
            model.assembler.invalidate()
            assert not model.assembler.families
        cells, pts = _export_both(model, U, tmp_path, tag)
        for fields in (cells, pts):
            for k, (ne, nE) in enumerate(zip(STRAIN_COMPONENT_NAMES,
                                             GREEN_LAGRANGE_COMPONENT_NAMES)):
                np.testing.assert_allclose(fields[ne], e_exp[k], rtol=0, atol=1e-14, err_msg=ne)
                np.testing.assert_allclose(fields[nE], E_exp[k], rtol=0, atol=1e-14, err_msg=nE)
            np.testing.assert_allclose(fields[STRAIN_PRINCIPAL_NAME], e_max, rtol=0, atol=1e-14)
            np.testing.assert_allclose(fields[GREEN_LAGRANGE_PRINCIPAL_NAME], gl_max, rtol=0,
                                       atol=1e-14)
    if stretch[0] != 1.0:
        # Almansi y Green-Lagrange difieren (si no, la prueba no distinguiría las medidas).
        assert abs(e_exp[3]) > 0.05 and abs(E_exp[0] - e_exp[0]) > 0.05


@pytest.mark.parametrize("dim", [2, 3])
def test_cortante_engineering_y_parte_simetrica_en_pequenas_deformaciones(tmp_path, dim):
    """``u = H·X`` con ``H`` no simétrica: ``Epsilon_*`` es la parte simétrica de
    ``H`` y ``Gamma_ij = H_ij + H_ji`` (γ = 2ε_ij, el número de ``component: xy``
    de la historia), en celdas y puntos, por familias y sueltos; ``E_*`` no se
    escribe sin elementos TL; deformación plana: ``Epsilon_ZZ = 0``."""
    material = ("type: Elastic2D, E: 2.5e7, nu: 0.27, hypothesis: plane_strain" if dim == 2
                else "type: Elastic3D, E: 2.5e7, nu: 0.27")
    bc = ("  xmin: {ux: 0.0, uy: 0.0}\n" if dim == 2 else "  xmin: {ux: 0.0, uy: 0.0, uz: 0.0}\n")
    model = _load(tmp_path, _block(material, "Quad4" if dim == 2 else "Hex8", dim=dim, bc=bc))
    _assemble_at_zero(model)
    H = np.array([[2.0e-4, 7.0e-4, -3.0e-4], [-1.0e-4, -5.0e-4, 4.0e-4],
                  [6.0e-4, 1.5e-4, 3.0e-4]])[:dim, :dim]
    U = _affine_U(model.domain, np.eye(dim) + H)
    eps = _voigt_engineering(0.5 * (H + H.T))
    assert eps[3] == pytest.approx(H[0, 1] + H[1, 0])
    for tag in ("lotes", "sueltos"):
        if tag == "sueltos":
            model.assembler.invalidate()
        cells, pts = _export_both(model, U, tmp_path, tag)
        for fields in (cells, pts):
            for k, name in enumerate(STRAIN_COMPONENT_NAMES):
                np.testing.assert_allclose(fields[name], eps[k], rtol=0, atol=1e-15, err_msg=name)
            T = 0.5 * (H + H.T)
            expected = np.linalg.eigvalsh(T)[-1]
            np.testing.assert_allclose(fields[STRAIN_PRINCIPAL_NAME], expected, rtol=1e-12)
            assert not any(n in fields for n in GL_NAMES)


@pytest.mark.parametrize("hypothesis", ["plane_stress", "plane_strain"])
@pytest.mark.parametrize("tl", [False, True])
def test_traccion_uniforme_con_la_deformacion_fuera_del_plano_del_material(tmp_path, hypothesis,
                                                                         tl):
    """Tracción ``σ`` uniforme (rodillos en ``xmin`` e ``ymin``): esfuerzo plano,
    ``ε_xx = σ/E`` y ``ε_yy = ε_zz = −ν·σ/E``; deformación plana,
    ``ε_xx = (1 − ν²)·σ/E``, ``ε_yy = −ν(1 + ν)·σ/E`` y ``ε_zz = 0``. Con TL
    (``σ/E`` pequeño, misma respuesta al orden lineal), ``E_ZZ`` es la ``E_33``
    del material, ``−ν/E·(S_xx + S_yy)`` en esfuerzo plano, y ``Epsilon_ZZ = E_ZZ``
    (``F_33 = 1``, Q9 (a)). Por familias (la salida de la corrida) y elemento a
    elemento (la misma ``U`` exportada sin familias)."""
    material = f"type: Elastic2D, E: {E_MOD}, nu: {NU}, hypothesis: {hypothesis}"
    model = _load(tmp_path, _block(material, tl=tl, traction=f"[{SIGMA}, 0.0]",
                                   bc="  xmin: {ux: 0.0}\n  ymin: {uy: 0.0}\n"))
    result = model.solve(write_output=True)
    assert model.assembler.families
    pairs = [(_cells(tmp_path / "m_final.vtu"), _points(tmp_path / "m_puntos_final.vtu"))]
    model.assembler.invalidate()
    pairs.append(_export_both(model, result.U, tmp_path, "sueltos"))
    s = SIGMA / E_MOD
    if hypothesis == "plane_stress":
        exp = {"Epsilon_XX": s, "Epsilon_YY": -NU * s, "Epsilon_ZZ": -NU * s}
    else:
        exp = {"Epsilon_XX": (1 - NU ** 2) * s, "Epsilon_YY": -NU * (1 + NU) * s,
               "Epsilon_ZZ": 0.0}
    exp.update({"Gamma_XY": 0.0, "Gamma_YZ": 0.0, "Gamma_XZ": 0.0,
                STRAIN_PRINCIPAL_NAME: exp["Epsilon_XX"]})
    rtol = 5e-3 if tl else 1e-10           # TL: Almansi ≈ ε(1 − 3ε), ε = σ/E ≈ 5e-4
    for fields in (f for pair in pairs for f in pair):
        for name, value in exp.items():
            np.testing.assert_allclose(fields[name], value, rtol=rtol, atol=1e-12 * s,
                                       err_msg=name)
        if tl:
            # E_33 del material sobre el PK2 de cada celda o punto (afín: la media conmuta).
            e33 = -NU / E_MOD * (fields["S_XX"] + fields["S_YY"]) \
                if hypothesis == "plane_stress" else 0.0
            np.testing.assert_allclose(fields["E_ZZ"], e33, rtol=1e-12, atol=1e-20)
            np.testing.assert_array_equal(fields["Epsilon_ZZ"], fields["E_ZZ"])
        else:
            assert "E_ZZ" not in fields


@pytest.mark.parametrize("tl", [False, True])
def test_epsilon_zz_es_nan_si_el_material_no_la_da_y_lo_demas_sigue(tmp_path, tl):
    """Un material de esfuerzo plano sin ``out_of_plane_strain``
    (``IsotropicDamage2D``): ``Epsilon_ZZ`` (y ``E_ZZ``) son ``NaN``, nunca un 0
    falso; las demás componentes y la principal (la del plano) son finitas."""
    material = ("type: IsotropicDamage2D, E: 2.5e7, nu: 0.27, kappa_0: 1.0e-2, alpha: 0.9, "
                "hypothesis: plane_stress")
    model = _load(tmp_path, _block(material, tl=tl, traction=f"[{SIGMA}, 0.0]",
                                   bc="  xmin: {ux: 0.0}\n  ymin: {uy: 0.0}\n"))
    model.solve(write_output=True)
    for fields in (_cells(tmp_path / "m_final.vtu"), _points(tmp_path / "m_puntos_final.vtu")):
        assert np.all(np.isnan(fields["Epsilon_ZZ"]))
        np.testing.assert_allclose(fields["Epsilon_XX"], SIGMA / E_MOD, rtol=5e-3)
        np.testing.assert_allclose(fields[STRAIN_PRINCIPAL_NAME], SIGMA / E_MOD, rtol=5e-3)
        if tl:
            assert np.all(np.isnan(fields["E_ZZ"]))
            assert np.all(np.isfinite(fields[GREEN_LAGRANGE_PRINCIPAL_NAME]))


# --- Coherencia entre las salidas ---------------------------------------------

CANTILEVER = """\
materials:
  - {{id: 1, type: VonMises2D, E: 2.0e8, nu: 0.3, sigma_y: 4.0e5, H: 2.0e6, hypothesis: {hyp}}}
mesh_element: Quad4
{kin}mesh_thickness: 0.3
mesh:
  structured: {{x: {{length: 4.0, n: 8}}, y: {{length: 0.4, n: 2}}}}
boundary_conditions_by_group:
  xmin: {{ux: 0.0, uy: 0.0}}
tractions_by_group:
  xmax: {{t: [3.0e5, -5.0e5]}}
solver: {{type: NonlinearSolver, num_steps: 4}}
output:
  file_name: m
  results: {{integration_points: true}}
  history:
    columns:
      - {{name: gxy, element: {{id: 4, var: strain, component: xy, reduce: max}}}}
      - {{name: emax, element: {{id: 4, var: strain, component: max_principal, reduce: max}}}}
      - {{name: Gxy, element: {{id: 4, var: green_lagrange_strain, component: xy, reduce: max}}}}
      - {{name: Emax, element: {{id: 4, var: green_lagrange_strain, component: max_principal,
           reduce: max}}}}
"""


@pytest.mark.parametrize("tl", [False, True])
@pytest.mark.parametrize("hyp", ["plane_stress", "plane_strain"])
def test_la_celda_es_la_media_de_la_nube_y_la_nube_coincide_con_la_historia(tmp_path, tl, hyp):
    """Plasticidad (``VonMises2D``, cuya ``ε_zz`` lleva la plástica): cada
    campo de la celda es la media de los puntos de la nube (la principal, la
    del tensor medio), y el máximo de la nube en un elemento es el de la
    historia, con el mismo nombre (``xy`` = ``Gamma_XY``). Por familias (la
    corrida) y elemento a elemento (la misma ``U`` exportada sin familias), que
    coinciden punto a punto (revisión del arquitecto de H3, hallazgo 4)."""
    from solidum.math.finite_strain import max_principal_strains
    model = _load(tmp_path, CANTILEVER.format(
        hyp=hyp, kin="mesh_kinematics: total_lagrangian\n" if tl else ""))
    result = model.solve(write_output=True)
    assert model.assembler.families
    cells = _cells(tmp_path / "m_final.vtu")
    pts = _points(tmp_path / "m_puntos_final.vtu")
    model.assembler.invalidate()
    cells_l, pts_l = _export_both(model, result.U, tmp_path, "sueltos")
    assert np.max(np.abs(cells["Epsilon_ZZ"])) > 0.0 if hyp == "plane_stress" else True
    ids = list(model.domain.elements)
    groups = [(STRAIN_COMPONENT_NAMES, STRAIN_PRINCIPAL_NAME)]
    if tl:
        groups.append((GREEN_LAGRANGE_COMPONENT_NAMES, GREEN_LAGRANGE_PRINCIPAL_NAME))
    for names, principal in groups:
        scale = max(np.max(np.abs(pts[n])) for n in names)
        for name in (*names, principal):
            # Familias = sueltos, en la celda y en cada punto (mismo orden de la nube).
            np.testing.assert_allclose(cells_l[name], cells[name], rtol=1e-11,
                                       atol=1e-13 * scale, err_msg=name)
            np.testing.assert_allclose(pts_l[name], pts[name], rtol=1e-11,
                                       atol=1e-13 * scale, err_msg=name)
        for c, p in ((cells, pts), (cells_l, pts_l)):
            for k, eid in enumerate(ids):
                mine = p["Element_Id"] == eid
                for name in names:
                    assert c[name][k] == pytest.approx(p[name][mine].mean(), rel=1e-12,
                                                       abs=1e-14 * scale), (name, eid)
                e6 = np.array([[c[n][k] for n in names]])
                assert c[principal][k] == pytest.approx(max_principal_strains(e6, True)[0],
                                                        rel=1e-12, abs=1e-14 * scale)
    with open(tmp_path / "m_historia.csv", encoding="utf-8") as f:
        row = list(csv.DictReader(f))[-1]
    mine = pts["Element_Id"] == 4
    expected = {"gxy": pts["Gamma_XY"][mine].max(), "emax": pts[STRAIN_PRINCIPAL_NAME][mine].max(),
                "Gxy": pts["E_Gamma_XY" if tl else "Gamma_XY"][mine].max(),
                "Emax": pts[GREEN_LAGRANGE_PRINCIPAL_NAME if tl
                            else STRAIN_PRINCIPAL_NAME][mine].max()}
    for name, value in expected.items():
        assert float(row[name]) == pytest.approx(value, rel=1e-9), name   # CSV: 10 cifras


MIXED = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [1.0, 1.0]}
  - {id: 4, coords: [0.0, 1.0]}
  - {id: 5, coords: [2.0, 0.0]}
  - {id: 6, coords: [2.0, 1.0]}
materials:
  - {id: 1, type: Elastic2D, E: 2.5e7, nu: 0.27, hypothesis: plane_strain}
  - {id: 2, type: Elastic1D, E: 2.0e8}
elements:
  - {id: 1, type: Quad4TL, material: 1, thickness: 0.3, nodes: [1, 2, 3, 4]}
  - {id: 2, type: Quad4, material: 1, thickness: 0.3, nodes: [2, 5, 6, 3]}
  - {id: 3, type: Truss2D, material: 2, A: 1.0e-3, nodes: [4, 6]}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 4, ux: 0.0, uy: 0.0}
point_loads:
    - {node_id: 5, ux: 2.0e5, uy: -1.0e5}
    - {node_id: 6, ux: 2.0e5, uy: -1.0e5}
solver: {type: NonlinearSolver, num_steps: 2}
output:
  file_name: m
  results: {integration_points: true}
"""


def test_modelo_mixto_green_lagrange_es_epsilon_en_los_lineales_y_nan_fuera_de_los_solidos(
        tmp_path):
    """Un TL, un sólido de cinemática lineal y una barra en el mismo modelo:
    ``E_*`` vale ``Epsilon_*`` en el sólido lineal, difiere en el TL, y todas
    las deformaciones son ``NaN`` en la barra (celda y nube)."""
    text = MIXED
    model = _load(tmp_path, text)
    model.solve(write_output=True)
    cells = _cells(tmp_path / "m_final.vtu")
    ids = list(model.domain.elements)
    tl, lin, bar = ids.index(1), ids.index(2), ids.index(3)
    for ne, nE in zip(EPS_NAMES, GL_NAMES):
        assert cells[nE][lin] == cells[ne][lin], ne
        assert np.isnan(cells[ne][bar]) and np.isnan(cells[nE][bar]), ne
    assert abs(cells["E_XX"][tl] - cells["Epsilon_XX"][tl]) > 1e-3 * abs(cells["E_XX"][tl])
    pts = _points(tmp_path / "m_puntos_final.vtu")
    mine = pts["Element_Id"] == 2
    for ne, nE in zip(EPS_NAMES, GL_NAMES):
        np.testing.assert_array_equal(pts[nE][mine], pts[ne][mine])


def test_rama_sobre_una_base_capturada_con_la_e33_linealizada(tmp_path):
    """``[no lineal, LinearSolver]`` con TL en esfuerzo plano: en el VTK de la
    rama (el modelo linealizado sobre la base capturada) ``E_ZZ`` sigue siendo
    ``−ν/E·(S_xx + S_yy)`` del PK2 de la rama (la fórmula es afín) y
    ``Epsilon_ZZ = E_ZZ``; con la etapa lineal sola (base virgen), Almansi y
    Green-Lagrange coinciden (``F = I``)."""
    base = _block(f"type: Elastic2D, E: {E_MOD}, nu: {NU}, hypothesis: plane_stress", tl=True,
                  bc="  xmin: {ux: 0.0, uy: 0.0}\n",
                  output="output:\n  file_name: m\n  results: {integration_points: true}\n")
    base = base.replace("solver: {type: NonlinearSolver, num_steps: 1}\n", "")
    load = "{tractions_by_group: {xmax: {t: [4.0e5, -6.0e5]}}}"
    text = base + ("stages:\n  - name: carga\n    loads: " + load +
                   "\n    solver: {type: NonlinearSolver, num_steps: 3}\n"
                   "  - name: viento\n    loads: {tractions_by_group: {xmax: {t: [0.0, 2.0e5]}}}\n"
                   "    solver: {type: LinearSolver}\n")
    model = _load(tmp_path, text)
    model.solve(write_output=True)
    branch = sorted(p.name for p in tmp_path.glob("m_viento*final*.vtu"))
    assert branch, sorted(p.name for p in tmp_path.iterdir())
    for name in branch:
        fields = (_points if "puntos" in name else _cells)(tmp_path / name)
        e33 = -NU / E_MOD * (fields["S_XX"] + fields["S_YY"])
        np.testing.assert_allclose(fields["E_ZZ"], e33, rtol=1e-12, atol=1e-20)
        np.testing.assert_array_equal(fields["Epsilon_ZZ"], fields["E_ZZ"])
        assert np.max(np.abs(fields["E_ZZ"])) > 0.0
    # Etapa lineal sola: la linealización en u = 0 (F = I), Almansi = Green-Lagrange.
    lineal = _load(tmp_path, base.replace("output:", "solver: {type: LinearSolver}\ntractions_by_group:"
                                          "\n  xmax: {t: [4.0e5, -6.0e5]}\noutput:"))
    lineal.solve(write_output=True)
    cells = _cells(tmp_path / "m_final.vtu")
    for ne, nE in zip(EPS_NAMES, GL_NAMES):
        np.testing.assert_array_equal(cells[ne], cells[nE])


# --- Validación de element_results ---------------------------------------------

def test_element_results_admite_deformaciones_y_pk2_y_escribe_solo_lo_pedido(tmp_path):
    """En un modelo TL se pueden pedir ``S_XX`` (antes: «campo inexistente»),
    ``E_XX``, ``Epsilon_XX`` y las principales; el VTK lleva sólo esos (más la
    bandera de cinemática no lineal, que se escribe siempre)."""
    wanted = ["S_XX", "Von_Mises_S", "E_XX", "Epsilon_XX", STRAIN_PRINCIPAL_NAME,
              GREEN_LAGRANGE_PRINCIPAL_NAME]
    out = ("output:\n  file_name: m\n  results: {element_results: " + str(wanted) + "}\n")
    model = _load(tmp_path, _block("type: Elastic2D, E: 2.5e7, nu: 0.27, hypothesis: plane_strain",
                                   tl=True, traction=f"[{SIGMA}, 0.0]",
                                   bc="  xmin: {ux: 0.0}\n  ymin: {uy: 0.0}\n", output=out))
    model.solve(write_output=True)
    assert set(_cells(tmp_path / "m_final.vtu")) == {*wanted, "Geometrically_Nonlinear"}


@pytest.mark.parametrize("asked,text", [
    ("E_XX", "solid"),           # Green-Lagrange sin elementos TL
    ("S_XX", "solid"),           # PK2 sin elementos TL
    ("Epsilon_XX", "frame"),     # deformación sin sólidos
])
def test_element_results_rechaza_lo_que_este_modelo_no_escribe(tmp_path, asked, text):
    if text == "solid":
        body = _block("type: Elastic2D, E: 2.5e7, nu: 0.27, hypothesis: plane_strain",
                      traction=f"[{SIGMA}, 0.0]", bc="  xmin: {ux: 0.0}\n  ymin: {uy: 0.0}\n",
                      output=f"output:\n  file_name: m\n  results: {{element_results: [{asked}]}}\n")
    else:
        body = ("nodes:\n  - {id: 1, coords: [0.0, 0.0]}\n  - {id: 2, coords: [0.0, 3.0]}\n"
                "materials:\n  - {id: 1, type: Elastic1D, E: 2.1e11}\n"
                "elements:\n  - {id: 1, type: Frame2DEuler, material: 1, nodes: [1, 2], "
                "A: 0.01, I: 2.0e-5}\n"
                "boundary_conditions_by_node:\n  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}\n"
                "point_loads:\n  - {node_id: 2, ux: 1.0e3}\n"
                "solver: {type: LinearSolver}\n"
                f"output:\n  file_name: m\n  results: {{element_results: [{asked}]}}\n")
    # Al leer el archivo (ADR 0049, paso 5b).
    from solidum.core.errors import ModelInputError
    with pytest.raises(ModelInputError,
                       match=f"campos inexistentes en este modelo \\['{asked}'\\]"):
        _load(tmp_path, body)


# --- Lista única de campos por celda (revisión del arquitecto de H3, hallazgo 1) --

_OUT = "output:\n  file_name: m\n"
_SWEEP = {
    "solido_2d": _block("type: VonMises2D, E: 2.5e7, nu: 0.27, sigma_y: 1.0e4, H: 1.0e5, "
                        "hypothesis: plane_stress", traction=f"[{SIGMA}, 0.0]",
                        bc="  xmin: {ux: 0.0}\n  ymin: {uy: 0.0}\n", output=_OUT),
    "solido_3d": _block("type: Elastic3D, E: 2.5e7, nu: 0.27", element="Hex8", dim=3,
                        traction=f"[{SIGMA}, 0.0, 0.0]",
                        bc="  xmin: {ux: 0.0, uy: 0.0, uz: 0.0}\n", output=_OUT),
    "tl": _block("type: Elastic2D, E: 2.5e7, nu: 0.27, hypothesis: plane_strain", tl=True,
                 traction=f"[{SIGMA}, 0.0]", bc="  xmin: {ux: 0.0}\n  ymin: {uy: 0.0}\n",
                 output=_OUT),
    "marco_2d": ("nodes:\n  - {id: 1, coords: [0.0, 0.0]}\n  - {id: 2, coords: [0.0, 3.0]}\n"
                 "materials:\n  - {id: 1, type: Elastic1D, E: 2.1e11}\n"
                 "elements:\n  - {id: 1, type: Frame2DEuler, material: 1, nodes: [1, 2], "
                 "A: 0.01, I: 2.0e-5}\n"
                 "boundary_conditions_by_node:\n  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}\n"
                 "point_loads:\n  - {node_id: 2, ux: 1.0e3}\nsolver: {type: LinearSolver}\n" + _OUT),
    "marco_3d": ("nodes:\n  - {id: 1, coords: [0.0, 0.0, 0.0]}\n  - {id: 2, coords: [2.5, 0.0, 0.0]}\n"
                 "materials:\n  - {id: 1, type: Elastic1D, E: 2.0e11}\n"
                 "sections:\n  - id: 1\n    type: FiberSection\n    GJ: 4.0e6\n    patches:\n"
                 "      - {shape: circle, material: 1, r_outer: 0.1, n_rad: 4, n_circ: 16}\n"
                 "elements:\n  - {id: 1, type: Frame3D, nodes: [1, 2], section: 1}\n"
                 "boundary_conditions_by_node:\n"
                 "  - {node_id: 1, ux: 0.0, uy: 0.0, uz: 0.0, rx: 0.0, ry: 0.0, rz: 0.0}\n"
                 "point_loads:\n  - {node_id: 2, rx: 1.0e3, uz: -1.0e3}\n"
                 "solver: {type: LinearSolver}\n" + _OUT),
    "armadura": ("nodes:\n  - {id: 1, coords: [0.0, 0.0]}\n  - {id: 2, coords: [2.0, 0.0]}\n"
                 "  - {id: 3, coords: [1.0, 1.0]}\n"
                 "materials:\n  - {id: 1, type: Elastic1D, E: 2.0e8}\n"
                 "elements:\n  - {id: 1, type: Truss2D, material: 1, A: 1.0e-3, nodes: [1, 3]}\n"
                 "  - {id: 2, type: Truss2D, material: 1, A: 1.0e-3, nodes: [2, 3]}\n"
                 "boundary_conditions_by_node:\n  - {node_id: 1, ux: 0.0, uy: 0.0}\n"
                 "  - {node_id: 2, ux: 0.0, uy: 0.0}\n"
                 "point_loads:\n  - {node_id: 3, uy: -1.0e3}\nsolver: {type: LinearSolver}\n" + _OUT),
    "termico": ("nodes:\n  - {id: 1, coords: [0.0, 0.0]}\n  - {id: 2, coords: [1.0, 0.0]}\n"
                "  - {id: 3, coords: [1.0, 1.0]}\n  - {id: 4, coords: [0.0, 1.0]}\n"
                "thermal_materials:\n  - {id: 1, type: ThermalConduction, k: 45.0}\n"
                "elements:\n  - {id: 1, type: Quad4Thermal, nodes: [1, 2, 3, 4], material: 1, "
                "thickness: 0.3}\n"
                "boundary_conditions:\n  - {node_id: 1, T: 0.0}\n  - {node_id: 2, T: 0.0}\n"
                "  - {node_id: 3, T: 80.0}\n  - {node_id: 4, T: 80.0}\n"
                "solver: {type: LinearSolver}\n" + _OUT),
    "interfaces": ("materials:\n  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.0}\n"
                   "interface_materials:\n  - {id: 1, type: ContactPenalty, K_n: 1.0e5}\n"
                   "mesh_element: Quad4\nmesh_thickness: 3.0\nmesh:\n  structured:\n    blocks:\n"
                   "      - {name: abajo, material: 1, x: {length: 2, n: 4}, y: {length: 1, n: 2}}\n"
                   "      - {name: arriba, material: 1, origin: [0, 1.1], x: {length: 2, n: 4}, "
                   "y: {length: 1, n: 2}}\n"
                   "    groups:\n      Origen: \"near(x, 0) and near(y, 0)\"\n"
                   "interfaces:\n  - {name: junta, pair: [abajo.ymax, arriba.ymin], material: 1}\n"
                   "boundary_conditions_by_group:\n  abajo.ymin: {uy: 0.0}\n  Origen: {ux: 0.0}\n"
                   "  arriba.ymax: {uy: -0.2, ux: 0.0}\n"
                   "solver: {type: NonlinearSolver, num_steps: 4}\n" + _OUT),
    "mixto": MIXED.replace("  results: {integration_points: true}\n", ""),
    # Masas de nudo con giros (Nodal_Mass y Nodal_Inertia) y una armadura con
    # masas sin giros (sólo Nodal_Mass): los campos nodales de cada modelo.
    "marco_masas": ("nodes:\n  - {id: 1, coords: [0.0, 0.0]}\n  - {id: 2, coords: [0.0, 3.0]}\n"
                    "materials:\n  - {id: 1, type: Elastic1D, E: 2.1e11}\n"
                    "elements:\n  - {id: 1, type: Frame2DEuler, material: 1, nodes: [1, 2], "
                    "A: 0.01, I: 2.0e-5}\n"
                    "boundary_conditions_by_node:\n  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}\n"
                    "nodal_masses:\n  - {node_id: 2, ux: 10.0, uy: 10.0, rz: 2.0}\n"
                    "point_loads:\n  - {node_id: 2, ux: 1.0e3}\nsolver: {type: LinearSolver}\n"
                    + _OUT),
    "armadura_masas": ("nodes:\n  - {id: 1, coords: [0.0, 0.0]}\n  - {id: 2, coords: [2.0, 0.0]}\n"
                       "materials:\n  - {id: 1, type: Elastic1D, E: 2.0e8}\n"
                       "elements:\n  - {id: 1, type: Truss2D, material: 1, A: 1.0e-3, "
                       "nodes: [1, 2]}\n"
                       "boundary_conditions_by_node:\n  - {node_id: 1, ux: 0.0, uy: 0.0}\n"
                       "  - {node_id: 2, uy: 0.0}\n"
                       "nodal_masses:\n  - {node_id: 2, ux: 5.0}\n"
                       "point_loads:\n  - {node_id: 2, ux: 1.0e3}\nsolver: {type: LinearSolver}\n"
                       + _OUT),
}


@pytest.mark.parametrize("name", sorted(_SWEEP))
def test_el_vtk_escribe_exactamente_los_campos_que_admite_element_results(tmp_path, name):
    """Una sola lista (``cell_field_names``) para lo que escribe el VTK sin
    filtro y lo que admite ``element_results``: igualdad de conjuntos en un
    barrido de tipos de modelo (sin ``Geometrically_Nonlinear``, que no se
    filtra). Antes eran dos copias: ``S_XX`` se rechazaba con TL y ``Flux`` se
    admitía sin temperaturas."""
    from solidum.utils.vtk_exporter import cell_field_names
    model = _load(tmp_path, _SWEEP[name])
    model.solve(write_output=True)
    written = set(_cells(tmp_path / "m_final.vtu")) - {"Geometrically_Nonlinear"}
    assert written == set(cell_field_names(model.domain))


@pytest.mark.parametrize("name", sorted(_SWEEP))
def test_el_vtk_escribe_exactamente_los_campos_nodales_que_admite_nodal_results(tmp_path, name):
    """La gemela de la anterior para los campos nodales (ADR 0049, paso 5b):
    ``nodal_field_names`` es la lista que admite ``nodal_results`` y la que
    escribe el VTK sin filtro, en el mismo orden. Antes se admitía todo campo
    que el exportador sabe escribir, y uno que el modelo no tiene (``Rotations``
    sin giros) se omitía en silencio."""
    from solidum.utils.vtk_exporter import nodal_field_names
    model = _load(tmp_path, _SWEEP[name])
    model.solve(write_output=True)
    written = list(meshio.read(tmp_path / "m_final.vtu").point_data)
    assert written == nodal_field_names(model.domain)


@pytest.mark.parametrize("name", sorted(_SWEEP))
def test_lo_que_escribe_el_vtk_con_filtros_es_lo_que_comprueba_la_lectura(tmp_path, name):
    """``written_field_names`` (ADR 0049, paso 5b; revisión del diff, X1): los
    campos del VTK con los filtros ``nodal_results`` y ``element_results`` —
    ninguno (``None``), vacíos (``[]``) o parciales— son los que escribe el
    exportador, con ``Geometrically_Nonlinear`` sólo si hay elementos de
    cinemática no lineal. Con ella se comprueba al leer el ``field`` de una
    deformada."""
    from solidum.utils.vtk_exporter import VtkExporter, written_field_names
    model = _load(tmp_path, _SWEEP[name])
    res = model.solve()
    U = res.U if np.ndim(res.U) == 1 else np.asarray(res.U)[-1]
    nodal_all, cell_all = written_field_names(model.domain)
    filtros = [(None, None), ([], []), (nodal_all[:1], cell_all[:2]),
               (nodal_all[1:], [c for c in cell_all if c != "Geometrically_Nonlinear"][1:])]
    for k, (n_vars, e_vars) in enumerate(filtros):
        ruta = tmp_path / f"f{k}.vtu"
        VtkExporter(model.domain).export(str(ruta), U, np.zeros(model.domain.total_dofs),
                                         n_vars, e_vars)
        m = meshio.read(ruta)
        nodal, cell = written_field_names(model.domain, n_vars, e_vars)
        assert list(m.point_data) == nodal, (n_vars, list(m.point_data), nodal)
        assert set(m.cell_data) == set(cell), (e_vars, sorted(m.cell_data), sorted(cell))
