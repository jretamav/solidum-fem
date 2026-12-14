"""Salida de los integradores lineales en el tiempo (decisión del usuario del
2026-11-30, spec ``Quad4TL`` Q13; revisión del arquitecto del 2026-11-30, A1).

``NewmarkSolver``, ``HHTSolver`` y la diferencia central lineal son la
linealización en ``u = 0``: sus pasos no evalúan los elementos, y la salida
los evalúa con ``compute_linearized_state`` en cada instante que escribe. Un
sólido en Lagrangiano total y su padre de pequeñas deformaciones dan entonces
la misma salida en todas las rutas (celda VTK, nube de puntos, historia), y
una barra corrotacional la misma fuerza axial que la lineal. Antes, el TL
escribía σ = 0 en todas, el ``Quad4`` en la nube de puntos y la historia, y la
corrotacional su fuerza con la cinemática corrotacional.

Al empezar se confirma sólo la cinemática linealizada, y la salida no confirma
nada: con un material con historia, el resultado no depende de cada cuánto se
escribe ni de dónde se parte el análisis en etapas (revisión del arquitecto del
2026-11-30, A1).
"""
import csv
import logging

import meshio
import numpy as np
import pytest

import solidum

E_ID = 15          # junto al extremo cargado: en la diferencia central se mueve desde el paso 1
N_STEPS = 6

SOLVERS = {
    "newmark": "{type: NewmarkSolver, t_end: 6.0e-3, dt: 1.0e-3}",
    "hht": "{type: HHTSolver, t_end: 6.0e-3, dt: 1.0e-3, alpha: -0.1}",
    "central": "{type: CentralDifferenceSolver, t_end: 6.0e-6, dt: 1.0e-6}",
}


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


SOLID = """\
materials:
  - {{id: 1, type: Elastic2D, E: 2.0e8, nu: 0.3, hypothesis: plane_strain, density: 2.0}}
mesh_element: Quad4
{kinematics}mesh_thickness: 0.3
mesh:
  structured: {{x: {{length: 4.0, n: 8}}, y: {{length: 0.4, n: 2}}}}
boundary_conditions_by_group:
  xmin: {{ux: 0.0, uy: 0.0}}
tractions_by_group:
  xmax: {{t: [3.0e5, -5.0e5]}}
solver: {solver}
output:
  file_name: m
  results: {{frequency: all_steps, integration_points: true}}
  history:
    columns:
"""

COLUMNS = [("sxx", "stress", "xx"), ("sxy", "stress", "xy"), ("szz", "stress", "zz"),
           ("smises", "stress", "mises"), ("Sxx", "pk2_stress", "xx"),
           ("exx", "strain", "xx"), ("Exx", "green_lagrange_strain", "xx")]
CELL_FIELDS = ("Sigma_XX", "Sigma_YY", "Sigma_ZZ", "Tau_XY", "Von_Mises")


def _solid(tmp_path, name, solver, tl):
    folder = tmp_path / name
    folder.mkdir()
    text = SOLID.format(kinematics="mesh_kinematics: total_lagrangian\n" if tl else "",
                        solver=SOLVERS[solver])
    text += "".join(f"      - {{name: {n}, element: {{id: {E_ID}, var: {v}, component: {c}, "
                    f"reduce: max}}}}\n" for n, v, c in COLUMNS)
    path = folder / "m.yaml"
    path.write_text(text, encoding="utf-8")
    model = solidum.load_yaml(path)
    result = model.solve(write_output=True)
    return folder, model, result


def _history(folder):
    with open(folder / "m_historia.csv", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items() if v not in ("", None)}
                for row in csv.DictReader(f)]


def _cells(path, name):
    m = meshio.read(path)
    return np.concatenate([np.asarray(b, dtype=float) for b in m.cell_data[name]])


def _points(path, name):
    m = meshio.read(path)
    order = np.lexsort((np.asarray(m.point_data["Point"]), np.asarray(m.point_data["Element_Id"])))
    return np.asarray(m.point_data[name], dtype=float)[order]


@pytest.mark.parametrize("solver", sorted(SOLVERS))
def test_un_tl_da_la_salida_de_su_padre_en_todas_las_rutas(tmp_path, solver):
    parent, model_p, r_p = _solid(tmp_path, "padre", solver, tl=False)
    tl, model_t, r_t = _solid(tmp_path, "tl", solver, tl=True)
    # Redondeo: el padre ensambla por lotes y el TL por elemento.
    np.testing.assert_allclose(r_t.u_history, r_p.u_history, rtol=0,
                               atol=1e-10 * np.max(np.abs(r_p.u_history)))
    # Referencia: el padre reevaluado en U de cada instante.
    el = model_p.domain.elements[E_ID]
    hist_p, hist_t = _history(parent), _history(tl)
    assert len(hist_p) == len(hist_t) == N_STEPS
    for n in range(1, N_STEPS + 1):
        U = r_p.u_history[:, n]
        sigma = np.asarray(el.compute_gauss_state(U)["stress"])
        scale = np.max(np.abs(sigma))
        assert scale > 0.0
        # Historia: la del padre es su esfuerzo en U, y el TL la repite.
        assert hist_p[n - 1]["sxx"] == pytest.approx(sigma[:, 0].max(), rel=1e-9)
        assert hist_p[n - 1]["sxy"] == pytest.approx(sigma[:, 2].max(), rel=1e-9)
        for name, _, _ in COLUMNS:
            ref = hist_p[n - 1][name]
            assert hist_t[n - 1][name] == pytest.approx(ref, rel=1e-9, abs=1e-12 * scale), (n, name)
        # Celdas y nube de puntos de cada instante escrito.
        for kind, read, suffix in (("celda", _cells, ""), ("puntos", _points, "_puntos")):
            fp, ft = parent / f"m{suffix}_{n:04d}.vtu", tl / f"m{suffix}_{n:04d}.vtu"
            for field in CELL_FIELDS:
                a, b = read(fp, field), read(ft, field)
                assert np.max(np.abs(a)) > 0.0, (kind, field)
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-9 * scale, err_msg=(kind, field, n))
    # El archivo final (sin evaluación pendiente) también.
    for field in CELL_FIELDS:
        np.testing.assert_allclose(_cells(tl / "m_final.vtu", field),
                                   _cells(parent / "m_final.vtu", field), rtol=0,
                                   atol=1e-9 * np.max(np.abs(_cells(parent / "m_final.vtu", field))))


def test_en_etapas_un_tl_da_la_salida_de_su_padre(tmp_path):
    """La etapa en el tiempo le dice a la salida que es un integrador lineal
    (``begin_stage(..., linearized=True)``): dos etapas de Newmark, la segunda
    en vibración libre desde el final de la primera."""
    stages = ("stages:\n"
              "  - name: golpe\n"
              "    loads: {tractions_by_group: {xmax: {t: [3.0e5, -5.0e5]}}}\n"
              f"    solver: {SOLVERS['newmark']}\n"
              "  - name: libre\n"
              "    solver: {type: NewmarkSolver, t_end: 1.2e-2, dt: 1.0e-3}\n")
    hist = {}
    for name, tl in (("padre", False), ("tl", True)):
        folder = tmp_path / name
        folder.mkdir()
        text = SOLID.format(kinematics="mesh_kinematics: total_lagrangian\n" if tl else "",
                            solver=SOLVERS["newmark"])
        text = text.replace("tractions_by_group:\n  xmax: {t: [3.0e5, -5.0e5]}\n", "")
        text = text.replace(f"solver: {SOLVERS['newmark']}\n", stages)
        text += "".join(f"      - {{name: {n}, element: {{id: {E_ID}, var: {v}, component: {c}, "
                        f"reduce: max}}}}\n" for n, v, c in COLUMNS)
        (folder / "m.yaml").write_text(text, encoding="utf-8")
        solidum.load_yaml(folder / "m.yaml").solve(write_output=True)
        hist[name] = _history(folder)
    assert len(hist["padre"]) == 2 * N_STEPS
    assert {row["stage"] for row in hist["tl"]} == {1.0, 2.0}
    scale = max(abs(row["smises"]) for row in hist["padre"])
    assert min(abs(row["smises"]) for row in hist["padre"]) > 0.0
    for a, b in zip(hist["tl"], hist["padre"]):
        for name, _, _ in COLUMNS:
            assert a[name] == pytest.approx(b[name], rel=1e-9, abs=1e-12 * scale), (a["step"], name)


# ---------------------------------------------------------------------------
# Corrotacionales: la fuerza axial de la barra lineal
# ---------------------------------------------------------------------------

TRUSS = """\
nodes:
  - {{id: 1, coords: [0.0, 0.0]}}
  - {{id: 2, coords: [4.0, 0.0]}}
  - {{id: 3, coords: [2.0, 1.5]}}
materials:
  - {{id: 1, type: Elastic1D, E: 2.0e11, density: 7850.0}}
elements:
  - {{id: 1, type: {cls}, material: 1, nodes: [1, 3], A: 3.0e-3}}
  - {{id: 2, type: {cls}, material: 1, nodes: [2, 3], A: 3.0e-3}}
boundary_conditions:
  - {{node_id: 1, ux: 0.0, uy: 0.0}}
  - {{node_id: 2, ux: 0.0, uy: 0.0}}
point_loads:
  - {{node_id: 3, ux: 1.0e8, uy: -4.0e8}}
solver: {solver}
output:
  file_name: m
  results: {{frequency: all_steps}}
  history:
    columns:
      - {{name: N1, element: {{id: 1, var: N, end: i}}}}
      - {{name: N2, element: {{id: 2, var: N, end: j}}}}
"""

TRUSS_SOLVERS = {
    "newmark": "{type: NewmarkSolver, t_end: 6.0e-3, dt: 1.0e-3, record_internal_forces: true}",
    "hht": "{type: HHTSolver, t_end: 6.0e-3, dt: 1.0e-3, alpha: -0.1, "
           "record_internal_forces: true}",
    # Δt bajo el límite de estabilidad (L/c ≈ 5e-4 s).
    "central": "{type: CentralDifferenceSolver, t_end: 6.0e-4, dt: 1.0e-4, "
               "record_internal_forces: true}",
}


def _truss(tmp_path, cls, solver):
    folder = tmp_path / cls
    folder.mkdir()
    path = folder / "m.yaml"
    path.write_text(TRUSS.format(cls=cls, solver=TRUSS_SOLVERS[solver]), encoding="utf-8")
    model = solidum.load_yaml(path)
    return folder, model, model.solve(write_output=True)


@pytest.mark.parametrize("solver", sorted(TRUSS_SOLVERS))
def test_una_barra_corrotacional_da_la_fuerza_axial_de_la_lineal(tmp_path, solver):
    lin, model_l, r_l = _truss(tmp_path, "Truss2D", solver)
    cor, model_c, r_c = _truss(tmp_path, "Truss2DCorot", solver)
    np.testing.assert_allclose(r_c.u_history, r_l.u_history, rtol=0,
                               atol=1e-10 * np.max(np.abs(r_l.u_history)))
    # Desplazamientos grandes: la corrotacional daría otra fuerza axial.
    assert np.max(np.abs(r_l.u_history)) > 0.05
    scale = max(abs(ef.components["N"]).max() for efs in r_l.element_forces_history.values()
                for ef in efs)
    # element_forces_history (registro por paso) y su reconstrucción posterior.
    for history in (lambda r, m: r.element_forces_history,
                    lambda r, m: r.internal_forces_history(m.domain)):
        h_l, h_c = history(r_l, model_l), history(r_c, model_c)
        for eid in (1, 2):
            for a, b in zip(h_c[eid], h_l[eid]):
                np.testing.assert_allclose(a.components["N"], b.components["N"], rtol=0,
                                           atol=1e-9 * scale)
    # Historia y celdas VTK de cada instante.
    hist_l, hist_c = _history(lin), _history(cor)
    for n, (a, b) in enumerate(zip(hist_c, hist_l), start=1):
        assert a["N1"] == pytest.approx(b["N1"], rel=1e-9, abs=1e-9 * scale)
        assert a["N2"] == pytest.approx(b["N2"], rel=1e-9, abs=1e-9 * scale)
        for field in ("N_i", "N_j"):
            np.testing.assert_allclose(_cells(cor / f"m_{n:04d}.vtu", field),
                                       _cells(lin / f"m_{n:04d}.vtu", field), rtol=0,
                                       atol=1e-9 * scale)
    assert max(abs(row["N1"]) for row in hist_l) > 0.0


def _transient_fixed_stiffness_solvers():
    """Los integradores en el tiempo de rigidez fija del registro (M1 del
    arquitecto): un integrador lineal N+1 queda cubierto sin darse de alta.
    ``FIXED_STIFFNESS`` puede ser una propiedad de la instancia (diferencia
    central): se decide al construirlo, con sus opciones por omisión."""
    import inspect
    from solidum.registry import SolverRegistry
    return sorted(n for n in SolverRegistry.names()
                  if getattr(SolverRegistry.get(n), "PIPELINE_KIND", None) == "transient"
                  and not SolverRegistry.get(n).__module__.startswith("solidum.user.")
                  and inspect.getattr_static(SolverRegistry.get(n), "FIXED_STIFFNESS", None)
                  is not False)


@pytest.mark.parametrize("name", _transient_fixed_stiffness_solvers())
def test_todo_integrador_lineal_da_la_fuerza_axial_de_la_barra_lineal(name):
    from solidum.core.domain import Domain
    from solidum.elements.truss import Truss2D, Truss2DCorot
    from solidum.materials.elastic import Elastic1D
    from solidum.math.assembly import Assembler
    from solidum.math.solvers._shared import fixed_stiffness
    from solidum.registry import SolverRegistry
    cls = SolverRegistry.get(name)
    out = {}
    for element in (Truss2D, Truss2DCorot):
        dom = Domain()
        n = [dom.add_node(i + 1, p) for i, p in enumerate(([0.0, 0.0], [4.0, 0.0], [2.0, 1.5]))]
        mat = Elastic1D(E=2.0e11, density=7850.0)
        dom.add_element(element(1, [n[0], n[2]], mat, A=3.0e-3))
        dom.add_element(element(2, [n[1], n[2]], mat, A=3.0e-3))
        for k in (0, 1):
            n[k].fix_dof("ux", 0.0)
            n[k].fix_dof("uy", 0.0)
        dom.generate_equation_numbers()
        F = np.zeros(dom.total_dofs)
        F[n[2].dofs["ux"]], F[n[2].dofs["uy"]] = 1.0e8, -4.0e8
        asm = Assembler(dom)
        solver = cls(asm, t_end=6.0e-4, dt=1.0e-4, F_func=lambda t, F=F: F,
                     record_internal_forces=True)
        assert fixed_stiffness(solver), name
        out[element] = solidum.run_transient(dom, assembler=asm, solver=solver)
    r_l, r_c = out[Truss2D], out[Truss2DCorot]
    assert np.max(np.abs(r_l.u_history)) > 0.05          # desplazamientos grandes
    scale = max(abs(ef.components["N"]).max() for efs in r_l.element_forces_history.values()
                for ef in efs)
    for eid in (1, 2):
        for a, b in zip(r_c.element_forces_history[eid], r_l.element_forces_history[eid]):
            np.testing.assert_allclose(a.components["N"], b.components["N"], rtol=0,
                                       atol=1e-9 * scale)


# ---------------------------------------------------------------------------
# Material con historia: la salida no depende de cada cuánto se escribe ni de
# dónde se parte el análisis en etapas
# ---------------------------------------------------------------------------

DAMAGE = ("type: IsotropicDamage2D, E: 2.0e8, nu: 0.3, hypothesis: plane_strain, density: 2.0, "
          "kappa_0: 5.0e-4, alpha: 300.0")


def test_partir_en_etapas_no_cambia_la_salida(tmp_path):
    """ADR 0029: parar y continuar es igual que no parar. Newmark de 0 a 24 ms
    con daño, en una corrida o en dos etapas (0→8 y 8→24 ms, la misma carga):
    mismos desplazamientos, daño y esfuerzo en cada instante (revisión del
    arquitecto del 2026-11-30, A1: confirmar el estado en el instante inicial
    de la segunda etapa los cambiaba hasta un 70 %). Desde Q16 (ADR 0048) el
    material responde con su linealización en el estado virgen: sin daño, con
    esfuerzos por encima del umbral."""
    base = SOLID.replace("type: Elastic2D, E: 2.0e8, nu: 0.3, hypothesis: plane_strain, "
                         "density: 2.0", DAMAGE)
    load = "{tractions_by_group: {xmax: {t: [3.0e3, -5.0e3]}}}"
    single = base.format(kinematics="", solver="{type: NewmarkSolver, t_end: 2.4e-2, dt: 1.0e-3}")
    single = single.replace("t: [3.0e5, -5.0e5]", "t: [3.0e3, -5.0e3]")
    split = base.format(kinematics="", solver="X").replace(
        "tractions_by_group:\n  xmax: {t: [3.0e5, -5.0e5]}\n", "").replace(
        "solver: X\n",
        "stages:\n"
        f"  - {{name: a, loads: {load}, solver: {{type: NewmarkSolver, t_end: 8.0e-3, dt: 1.0e-3}}}}\n"
        f"  - {{name: b, loads: {load}, solver: {{type: NewmarkSolver, t_end: 2.4e-2, dt: 1.0e-3}}}}\n")
    col = "      - {name: v, displacement: {group: xmax, dof: uy}}\n"
    folders = {}
    for name, text in (("una", single), ("partida", split)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "m.yaml").write_text(text + col, encoding="utf-8")
        folders[name] = (folder, solidum.load_yaml(folder / "m.yaml").solve(write_output=True))
    (f1, r1), (f2, r2) = folders.values()
    u2 = np.hstack([r2.results[0].u_history, r2.results[1].u_history[:, 1:]])
    np.testing.assert_array_equal(u2, r1.u_history)
    for n in (8, 12, 16, 24):
        for field in ("Internal_State", "Sigma_XX"):
            np.testing.assert_array_equal(_cells(f2 / f"m_{n:04d}.vtu", field),
                                          _cells(f1 / f"m_{n:04d}.vtu", field), err_msg=(n, field))
    _sin_dano_por_encima_del_umbral(f1)


def test_el_archivo_final_es_el_ultimo_instante_aunque_siga_una_etapa_modal(tmp_path):
    """A2 del arquitecto: una etapa modal después del Newmark ensambla en U con
    la cinemática no lineal; el archivo final debe volver a evaluar."""
    text = SOLID.format(kinematics="mesh_kinematics: total_lagrangian\n", solver="X").replace(
        "tractions_by_group:\n  xmax: {t: [3.0e5, -5.0e5]}\n", "").replace(
        "solver: X\n",
        "stages:\n"
        "  - {name: golpe, loads: {tractions_by_group: {xmax: {t: [3.0e5, -5.0e5]}}}, "
        f"solver: {SOLVERS['newmark']}}}\n"
        "  - {name: modos, solver: {type: ModalSolver, n_modes: 3}}\n")
    text += "      - {name: v, displacement: {group: xmax, dof: uy}}\n"
    (tmp_path / "m.yaml").write_text(text, encoding="utf-8")
    solidum.load_yaml(tmp_path / "m.yaml").solve(write_output=True)
    last = tmp_path / f"m_{N_STEPS:04d}.vtu"
    for field in CELL_FIELDS:
        a = _cells(last, field)
        assert np.max(np.abs(a)) > 0.0
        np.testing.assert_allclose(_cells(tmp_path / "m_final.vtu", field), a, rtol=0,
                                   atol=1e-12 * np.max(np.abs(a)), err_msg=field)
    np.testing.assert_allclose(_points(tmp_path / "m_puntos_final.vtu", "Sigma_XX"),
                               _points(tmp_path / f"m_puntos_{N_STEPS:04d}.vtu", "Sigma_XX"),
                               rtol=0, atol=1e-12 * np.max(np.abs(a)))

def test_la_salida_no_depende_de_cada_cuanto_se_escribe(tmp_path):
    """La salida evalúa los elementos en cada instante escrito sin confirmar
    su estado: con un material de daño, el último instante escrito en cada
    paso o cada 8 pasos da el mismo daño y el mismo esfuerzo. La respuesta
    dura un periodo (T ≈ 0.025 s): la deformación sube y vuelve a bajar.
    Desde Q16 (ADR 0048), sin daño en ningún instante."""
    base = SOLID.replace(
        "type: Elastic2D, E: 2.0e8, nu: 0.3, hypothesis: plane_strain, density: 2.0",
        DAMAGE).replace("t: [3.0e5, -5.0e5]", "t: [3.0e3, -5.0e3]")
    out = {}
    for k, freq in enumerate(("all_steps", "{every: 8}")):
        folder = tmp_path / f"f{k}"
        folder.mkdir()
        text = base.format(kinematics="", solver="{type: NewmarkSolver, t_end: 2.4e-2, dt: 1.0e-3}")
        text = text.replace("frequency: all_steps", f"frequency: {freq}")
        # Sólo un desplazamiento: la historia no evalúa los elementos, y con
        # {every: 8} se evalúan sólo en los instantes 8, 16 y 24.
        text += "      - {name: v, displacement: {group: xmax, dof: uy}}\n"
        (folder / "m.yaml").write_text(text, encoding="utf-8")
        solidum.load_yaml(folder / "m.yaml").solve(write_output=True)
        out[freq] = folder
    f1, f8 = out.values()
    for n in (16, 24):
        a, b = f1 / f"m_{n:04d}.vtu", f8 / f"m_{n:04d}.vtu"
        np.testing.assert_array_equal(_cells(b, "Internal_State"), _cells(a, "Internal_State"))
        np.testing.assert_array_equal(_cells(b, "Sigma_XX"), _cells(a, "Sigma_XX"))
    _sin_dano_por_encima_del_umbral(f1)


def _sin_dano_por_encima_del_umbral(folder):
    """Q16 (decisión del usuario del 2026-12-08, ADR 0048): el integrador
    lineal es la linealización del material en el estado virgen, así que no
    hay daño en ningún instante aunque el esfuerzo pase el umbral E·κ₀ = 1e5
    (el caso discrimina: con el material evaluado, el paso 8 dañaba)."""
    for n in (8, 16, 24):
        assert not np.any(_cells(folder / f"m_{n:04d}.vtu", "Internal_State")), n
    assert np.max(np.abs(_cells(folder / "m_0008.vtu", "Sigma_XX"))) > 2.0e8 * 5.0e-4
