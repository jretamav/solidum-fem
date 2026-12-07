"""Guardas de los sólidos en Lagrangiano total mientras faltan piezas (ADR 0046
punto 8) y opción de malla ``kinematics`` (punto 1).

Ningún TL da resultados falsos sin aviso entre commits: lo que todavía no
existe (presión seguidora, energías por zona, variantes con ejes que giran) o
lo que el usuario decidió rechazar (Rayleigh β, interfaces) es un error claro.
"""
import logging
import shutil
from pathlib import Path

import numpy as np
import pytest

import solidum
from solidum.core.domain import Domain
from solidum.elements.solid_tl import Quad4TL
from solidum.math.assembly import Assembler
from solidum.registry import ElementRegistry

DATA = Path(__file__).parent / "data" / "gmsh"


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


PLACA = """\
materials:
  - {id: 1, type: Elastic2D, E: 200000.0, nu: 0.3, density: 7.85e-9}
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh:
  structured: {x: {length: 1, n: 2}, y: {length: 1, n: 2}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0}
"""


def _write(tmp_path, text: str) -> Path:
    ruta = tmp_path / "placa.yaml"
    ruta.write_text(text, encoding="utf-8")
    return ruta


# ---------------------------------------------------------------------------
# Opción de malla kinematics
# ---------------------------------------------------------------------------

def test_kinematics_total_lagrangian_traduce_los_solidos_de_la_malla(tmp_path):
    model = solidum.load_yaml(_write(tmp_path, PLACA + "solver: {type: LinearSolver}\n"))
    assert {type(e).__name__ for e in model.domain.elements.values()} == {"Quad4TL"}


@pytest.mark.parametrize("msh,expected", [("quad4.msh", "Quad4TL"), ("quad8.msh", "Quad8TL"),
                                          ("hex8.msh", "Hex8TL"), ("hex20.msh", "Hex20TL")])
def test_kinematics_traduce_el_elemento_por_omision_de_cada_celda_gmsh(tmp_path, msh, expected):
    shutil.copy(DATA / msh, tmp_path / msh)
    material = ("{id: 1, type: Elastic3D, E: 1.0, nu: 0.2}" if msh.startswith("hex")
                else "{id: 1, type: Elastic2D, E: 1.0, nu: 0.2}")
    text = (f"materials:\n  - {material}\nmesh: {msh}\nmesh_kinematics: total_lagrangian\n"
            f"solver: {{type: LinearSolver}}\n")
    model = solidum.load_yaml(_write(tmp_path, text))
    names = {type(e).__name__ for e in model.domain.elements.values()}
    assert expected in names
    assert all(n.endswith("TL") for n in names)


def test_kinematics_desconocida_es_error(tmp_path):
    text = PLACA.replace("total_lagrangian", "updated_lagrangian") + "solver: {type: LinearSolver}\n"
    with pytest.raises(Exception, match="kinematics"):
        solidum.load_yaml(_write(tmp_path, text))


def test_la_variante_se_deriva_de_las_clases():
    from solidum.utils.yaml_parser import total_lagrangian_variant
    for name in ("Tri3", "Tri6", "Quad4", "Quad8", "Quad9", "Tet4", "Tet10", "Hex8", "Hex20", "Hex27"):
        assert total_lagrangian_variant(name) == f"{name}TL"
        assert total_lagrangian_variant(f"{name}TL") == f"{name}TL"
    assert total_lagrangian_variant("Truss2D") is None


# ---------------------------------------------------------------------------
# Barras y marcos bajo kinematics: total_lagrangian (spec Quad4TL Q14): error
# con la alternativa, nunca desplazamientos pequeños en silencio
# ---------------------------------------------------------------------------

def _malla_con_barra(tmp_path, grupo: str):
    """Placa de Tri3 (``tri3.msh``) con su grupo de líneas ``Barra`` y la
    malla entera en Lagrangiano total."""
    ruta = tmp_path / "modelo.yaml"
    ruta.write_text(
        f"mesh: {(DATA / 'tri3.msh').as_posix()}\n"
        "materials:\n"
        "  - {id: 1, type: Elastic2D, E: 200.0, nu: 0.3, hypothesis: plane_stress}\n"
        "  - {id: 2, type: Elastic1D, E: 2000.0}\n"
        "mesh_thickness: 0.1\n"
        "mesh_kinematics: total_lagrangian\n"
        f"mesh_physical_groups:\n  Barra: {grupo}\n"
        "solver: {type: LinearSolver}\n", encoding="utf-8")
    return ruta


BARRA_LINEAL = "{element: Truss2D, material: 2, A: 0.01}"


def test_barra_sin_variante_bajo_lagrangiano_total_es_error_con_la_alternativa(tmp_path):
    """Antes la barra quedaba en desplazamientos pequeños sin aviso dentro de
    un modelo de sólidos en Lagrangiano total."""
    with pytest.raises(Exception) as info:
        solidum.load_yaml(_malla_con_barra(tmp_path, BARRA_LINEAL))
    mensaje = str(info.value)
    assert "mesh_physical_groups['Barra']: 'Truss2D' no tiene variante de Lagrangiano total" in mensaje
    assert "element: Truss2DCorot (corrotacional) en este grupo" in mensaje
    assert "declare kinematics: small_strain en este grupo" in mensaje


@pytest.mark.parametrize("grupo,alternativa", [
    ("{element: Frame2DEuler, material: 2, A: 0.01, I: 1.0e-5}", "element: Frame2DEulerCorot"),
    ("{element: Frame2DTimoshenko, material: 2, A: 0.01, I: 1.0e-5, As: 0.008, nu: 0.3}", None),
    ("{element: Truss2D3, material: 2, A: 0.01}", None),
])
def test_marco_o_barra_cuadratica_sin_variante_es_error(tmp_path, grupo, alternativa):
    with pytest.raises(Exception) as info:
        solidum.load_yaml(_malla_con_barra(tmp_path, grupo))
    mensaje = str(info.value)
    assert "kinematics: small_strain en este grupo" in mensaje
    if alternativa is None:
        assert "ni Lagrangiano total ni corrotacional" in mensaje
    else:
        assert alternativa in mensaje


def test_las_dos_salidas_del_mensaje_construyen_el_modelo(tmp_path):
    """Lo que el mensaje propone funciona: la barra corrotacional, o la barra
    lineal con ``kinematics: small_strain`` en su grupo."""
    corot = solidum.load_yaml(_malla_con_barra(
        tmp_path, "{element: Truss2DCorot, material: 2, A: 0.01}"))
    pequenos = solidum.load_yaml(_malla_con_barra(
        tmp_path, "{element: Truss2D, material: 2, A: 0.01, kinematics: small_strain}"))
    for model, barra in ((corot, "Truss2DCorot"), (pequenos, "Truss2D")):
        assert {type(e).__name__ for e in model.domain.elements.values()} == {"Tri3TL", barra}


def test_en_la_malla_entera_el_mensaje_usa_las_claves_mesh():
    from solidum.utils.yaml_parser import missing_total_lagrangian
    mensaje = missing_total_lagrangian("Truss2D", mesh_level=True)
    assert "mesh_element: Truss2DCorot" in mensaje
    assert "mesh_kinematics: small_strain" in mensaje
    assert "en este grupo" not in mensaje


def test_ningun_elemento_mecanico_queda_en_pequenos_desplazamientos_en_silencio():
    """Barrido del registro: bajo Lagrangiano total, todo elemento mecánico de
    pequeños desplazamientos pasa a su variante TL o es error, y el error
    sugiere exactamente los elementos que declaran ser su versión de
    desplazamientos grandes (``LINEARIZATION``). Los geométricamente no
    lineales y los térmicos no cambian."""
    from solidum.core.dof_names import MECHANICAL
    from solidum.core.point_quantity import JUMP, point_quantity
    from solidum.utils.yaml_parser import missing_total_lagrangian, total_lagrangian_variant
    revisados = 0
    for name in ElementRegistry.names():
        cls = ElementRegistry.get(name)
        if point_quantity(cls).kind == JUMP:
            continue  # las interfaces no se declaran en un grupo de la malla
        variant = total_lagrangian_variant(name)
        if cls.GEOMETRICALLY_NONLINEAR or not set(cls.DOF_NAMES) & MECHANICAL:
            assert variant == name, name
            continue
        revisados += 1
        if variant is not None:
            assert ElementRegistry.get(variant).GEOMETRICALLY_NONLINEAR, name
            continue
        sugeridos = sorted(n for n in ElementRegistry.names()
                           if ElementRegistry.get(n).LINEARIZATION == name)
        mensaje = missing_total_lagrangian(name, mesh_level=False)
        for s in sugeridos:
            assert f"element: {s}" in mensaje, name
        if not sugeridos:
            assert "ni Lagrangiano total ni corrotacional" in mensaje, name
    assert revisados >= 16


# ---------------------------------------------------------------------------
# Presión sobre caras TL (hasta el paso 4): error salvo follower: false
# ---------------------------------------------------------------------------

def _con_presion(extra: str) -> str:
    return (PLACA + "tractions_by_group:\n  xmax: {pressure: 10.0" + extra + "}\n"
            + "solver: {type: NonlinearSolver, num_steps: 1}\n")


def test_presion_sobre_cara_tl_sin_follower_es_error(tmp_path):
    with pytest.raises(Exception, match="seguidora por omisión"):
        solidum.run_yaml(_write(tmp_path, _con_presion("")))


def test_presion_muerta_explicita_sobre_cara_tl_se_admite(tmp_path):
    r = solidum.run_yaml(_write(tmp_path, _con_presion(", follower: false")))
    assert r.converged


def test_follower_true_en_cinematica_lineal_es_error(tmp_path):
    text = _con_presion(", follower: true").replace("mesh_kinematics: total_lagrangian\n", "")
    with pytest.raises(Exception, match="cinemática lineal"):
        solidum.run_yaml(_write(tmp_path, text))


def test_follower_con_traccion_es_error(tmp_path):
    text = (PLACA + "tractions_by_group:\n  xmax: {t: [1.0, 0.0], follower: false}\n"
            + "solver: {type: NonlinearSolver, num_steps: 1}\n")
    with pytest.raises(Exception, match="'follower' sólo se admite con 'pressure'"):
        solidum.run_yaml(_write(tmp_path, text))


# ---------------------------------------------------------------------------
# Rayleigh β con cinemática no lineal en dinámica no lineal (Q5)
# ---------------------------------------------------------------------------

def _bloque_tl():
    from solidum.materials.elastic_2d import Elastic2D
    dom = Domain()
    xs = [[0, 0], [1, 0], [1, 1], [0, 1]]
    n = [dom.add_node(i + 1, list(map(float, x))) for i, x in enumerate(xs)]
    dom.add_element(Quad4TL(1, n, Elastic2D(2e5, 0.3, density=7.85e-9), thickness=0.3))
    for k in (0, 3):
        n[k].fix_dof("ux", 0.0)
        n[k].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    F = np.zeros(dom.total_dofs)
    F[n[2].dofs["uy"]] = -1.0
    return dom, F


@pytest.mark.parametrize("solver", ["NewtonNewmarkSolver", "NewtonHHTSolver"])
def test_rayleigh_beta_con_tl_en_dinamica_no_lineal_es_error(solver):
    from solidum.registry import SolverRegistry
    dom, F = _bloque_tl()
    s = SolverRegistry.get(solver)(Assembler(dom), t_end=2e-4, dt=1e-4,
                                   rayleigh={"alpha": 0.0, "beta": 1e-4}, F_func=lambda t: F)
    with pytest.raises(ValueError, match="Rayleigh con β"):
        s.solve()


def test_rayleigh_solo_alfa_con_tl_se_admite():
    from solidum.math.solvers.newmark import NewtonNewmarkSolver
    dom, F = _bloque_tl()
    r = NewtonNewmarkSolver(Assembler(dom), t_end=2e-4, dt=1e-4,
                            rayleigh={"alpha": 5.0, "beta": 0.0}, F_func=lambda t: F).solve()
    assert r.converged
    assert np.all(np.isfinite(r.u_history))


def test_rayleigh_beta_con_corrotacionales_en_dinamica_no_lineal_es_error():
    from solidum.elements.truss import Truss2DCorot
    from solidum.materials.elastic import Elastic1D
    from solidum.math.solvers.newmark import NewtonNewmarkSolver
    dom = Domain()
    a, b = dom.add_node(1, [0.0, 0.0]), dom.add_node(2, [1.0, 0.0])
    dom.add_element(Truss2DCorot(1, [a, b], Elastic1D(E=2e11, density=7850.0), A=1e-3))
    a.fix_dof("ux", 0.0)
    a.fix_dof("uy", 0.0)
    b.fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    solver = NewtonNewmarkSolver(Assembler(dom), t_end=2e-4, dt=1e-4,
                                 rayleigh={"alpha": 0.0, "beta": 1e-4},
                                 F_func=lambda t: np.zeros(dom.total_dofs))
    with pytest.raises(ValueError, match="Truss2DCorot"):
        solver.solve()


# ---------------------------------------------------------------------------
# Interfaces y adherencia con TL (Q2); energía por zona; soluciones manufacturadas
# ---------------------------------------------------------------------------

def test_tl_con_interfaces_es_error():
    from solidum.elements.interface.interface_2d import Interface2D4
    from solidum.materials.elastic_2d import Elastic2D
    from solidum.registry import InterfaceMaterialRegistry
    dom = Domain()
    xs = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 1], [1, 1], [1, 2], [0, 2]]
    n = [dom.add_node(i + 1, list(map(float, x))) for i, x in enumerate(xs)]
    mat = Elastic2D(1e3, 0.2)
    dom.add_element(Quad4TL(1, n[0:4], mat))
    dom.add_element(ElementRegistry.get("Quad4")(2, n[4:8], mat))
    law = InterfaceMaterialRegistry.create("ContactPenalty", K_n=1e6, **{})
    dom.add_element(Interface2D4(3, [n[3], n[2], n[5], n[4]], law))
    dom.generate_equation_numbers()
    with pytest.raises(ValueError, match="interfaces o adherencia"):
        Assembler(dom).assemble_system()


def test_energia_por_zona_con_tl_es_error(tmp_path):
    text = (PLACA + "boundary_conditions_by_group_extra: {}\n").replace(
        "boundary_conditions_by_group_extra: {}\n", "")
    text = (text.replace("xmin: {ux: 0.0, uy: 0.0}", "xmin: {ux: 0.0, uy: 0.0}\n  xmax: {ux: 0.003}")
            + "solver: {type: NonlinearSolver, num_steps: 1}\n"
            + "output:\n  file_name: placa\n  history:\n    columns:\n"
            + "      - {name: W, energy: external_work, elements: {id: 1}}\n")
    with pytest.raises(ValueError, match="cinemática no lineal"):
        solidum.run_yaml(_write(tmp_path, text), write_output=True)


def test_soluciones_manufacturadas_rechazan_tl():
    pytest.importorskip("sympy")
    from solidum.materials.elastic_2d import Elastic2D
    from solidum.mesh.structured import structured_mesh
    from solidum.verification.mms import ManufacturedElasticity, solve_manufactured
    mat = Elastic2D(1.0, 0.25)
    mesh = structured_mesh(Quad4TL, (2, 2), size=(1.0, 1.0), material=mat, thickness=1.0)
    sol = ManufacturedElasticity.from_material(["x*y", "x**2"], mat)
    with pytest.raises(ValueError, match="cinemática lineal"):
        solve_manufactured(mesh, sol)
