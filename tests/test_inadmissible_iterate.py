"""Iterado no admisible y análisis detenidos con la marca (ADR 0049, punto 11).

Un iterado de Newton sin respuesta válida en un punto
(``InadmissibleIterateError``) abandona el paso y el solver lo repite más
corto; si la bisección llega a su piso, el error tipado del solver lleva la
marca del análisis detenido y la causa con el elemento. Casos:

- Ápice de Drucker-Prager con ψ = 0 (decisión del usuario del 2026-12-19,
  Diálogo de las specs ``DruckerPrager2D`` y ``DruckerPrager3D``). Hasta
  entonces era un ``ValueError`` sin marca por el camino por elemento y un
  ``SystemError`` de Numba por lotes: traza y código 1 (*medido*), también
  en análisis que convergen con un paso más corto.
- Longitud actual nula de los corrotacionales (barra, cable, marco): la
  misma salida que ``det F ≤ 0`` de los sólidos (spec ``Quad4TL`` §13).

Y los análisis detenidos del grupo G9 del inventario que salían con traza:
masa reducida singular, ARPACK sin ningún modo, modos inestables en el
espectral, memoria insuficiente.

Modelo del ápice: el mínimo de la consulta del ápice del teórico
(``informes/teorico/consulta_f6_detener_o_abandonar_2026-12-19.md``): un
Quad4 en deformación plana bajo tracción biaxial uniforme, estáticamente
determinado (σ = [σxx, σyy, ·] en todo punto).
"""
import inspect
import logging
import re
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import solidum  # noqa: F401  (autodiscover)
from solidum.core.domain import Domain
from solidum.core.element import ElementInversionError
from solidum.core.errors import AnalysisStoppedError, InadmissibleIterateError
from solidum.core.node import Node
from solidum.elements.cable import Cable2DCorot, Cable3DCorot
from solidum.elements.frame import Frame2DEulerCorot
from solidum.elements.solid_2d import Quad4
from solidum.elements.solid_3d.hex8 import Hex8
from solidum.elements.truss import Truss2DCorot, Truss3DCorot
from solidum.materials.cable_1d import CableMaterial1D
from solidum.materials.drucker_prager_2d import DruckerPrager2D
from solidum.materials.drucker_prager_3d import DruckerPrager3D
from solidum.materials.elastic import Elastic1D
from solidum.math.assembly import Assembler
from solidum.math.convergence import ConvergenceCriterion
from solidum.math.solvers import NonlinearSolver
from solidum.math.solvers.diagnostics import (
    InadmissibleIterateStopError,
    SingularMassError,
)

A_X, B_Y, T = 2.0, 1.5, 0.25


def _dp_quad(H, *, batch=True):
    """Quad4 de 2 × 1.5, espesor 0.25, Drucker-Prager ψ = 0 (E = 2·10⁴,
    ν = 0.3, c = 10, φ = 30°), apoyado sin restringir la expansión."""
    logging.disable(logging.WARNING)
    try:
        mat = DruckerPrager2D(E=2.0e4, nu=0.3, cohesion=10.0, phi_deg=30.0, psi_deg=0.0, H=H)
    finally:
        logging.disable(logging.NOTSET)
    d = Domain()
    n1 = d.add_node(1, [0.0, 0.0])
    n2 = d.add_node(2, [A_X, 0.0])
    n3 = d.add_node(3, [A_X, B_Y])
    n4 = d.add_node(4, [0.0, B_Y])
    el = Quad4(1, [n1, n2, n3, n4], mat, thickness=T)
    d.add_element(el)
    n1.fix_dof("ux", 0.0)
    n1.fix_dof("uy", 0.0)
    n2.fix_dof("uy", 0.0)
    n4.fix_dof("ux", 0.0)
    d.generate_equation_numbers(verbose=False)
    return d, el, Assembler(d, batch=batch)


def _biaxial(d, sxx, syy):
    n2, n3, n4 = d.nodes[2], d.nodes[3], d.nodes[4]
    F = np.zeros(d.total_dofs)
    F[n2.dofs["ux"]] += 0.5 * sxx * B_Y * T
    F[n3.dofs["ux"]] += 0.5 * sxx * B_Y * T
    F[n3.dofs["uy"]] += 0.5 * syy * A_X * T
    F[n4.dofs["uy"]] += 0.5 * syy * A_X * T
    return F


def _expansion(d, eps):
    """Desplazamientos de una expansión biaxial uniforme ε_xx = ε_yy = eps."""
    U = np.zeros(d.total_dofs)
    for node in d.nodes.values():
        x, y = node.coordinates[:2]
        if "ux" in node.dofs:
            U[node.dofs["ux"]] = eps * x
        if "uy" in node.dofs:
            U[node.dofs["uy"]] = eps * y
    return U


def _solver(asm, num_steps, adaptive=True):
    return NonlinearSolver(asm, convergence=ConvergenceCriterion(rtol_force=1e-8, rtol_disp=1e-8),
                           num_steps=num_steps, max_iter=30, adaptive=adaptive)


# --- Ápice de Drucker-Prager con ψ = 0 ---------------------------------------

@pytest.mark.parametrize("mat, strain", [
    (lambda H: DruckerPrager2D(E=200.0, nu=0.3, cohesion=1.0, phi_deg=30.0, psi_deg=0.0, H=H),
     np.array([0.03, 0.03, 0.0])),
    (lambda H: DruckerPrager3D(E=200.0, nu=0.3, cohesion=1.0, phi_deg=30.0, psi_deg=0.0, H=H),
     np.array([0.03, 0.03, 0.03, 0.0, 0.0, 0.0])),
])
@pytest.mark.parametrize("H", [0.0, 10.0])
def test_el_apice_con_psi_cero_es_un_iterado_no_admisible_y_no_un_error_del_modelo(mat, strain, H):
    """Con H = 0 y con H > 0: la causa, sin elemento (el material no lo
    conoce), y no un ``ValueError`` (no es un error de entrada)."""
    logging.disable(logging.WARNING)
    try:
        m = mat(H)
    finally:
        logging.disable(logging.NOTSET)
    with pytest.raises(InadmissibleIterateError) as info:
        m.compute_state(strain)
    assert not isinstance(info.value, ValueError)
    assert not isinstance(info.value, AnalysisStoppedError)
    assert info.value.element_id is None
    assert "ψ = 0" in str(info.value) and "ápice" in str(info.value)


@pytest.mark.parametrize("batch", [True, False])
def test_el_ensamblaje_ubica_el_apice_en_su_elemento_por_los_dos_caminos(batch):
    """Por lotes, la marca del kernel llega como la misma causa que por
    elemento, con el elemento (antes: ``SystemError`` de Numba por lotes)."""
    d, el, asm = _dp_quad(0.0, batch=batch)
    with pytest.raises(InadmissibleIterateError) as info:
        asm.assemble_non_linear_system(_expansion(d, 0.01))
    assert info.value.element_id == 1
    assert info.value.element_type == "Quad4"
    assert str(info.value).startswith("Quad4(id=1) con DruckerPrager2D y ψ = 0")


def test_el_apice_3d_por_lotes_es_la_misma_causa_con_su_elemento():
    m = DruckerPrager3D(E=200.0, nu=0.3, cohesion=1.0, phi_deg=30.0, psi_deg=0.0, H=0.0)
    d = Domain()
    coords = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    nodes = [d.add_node(i + 1, list(map(float, c))) for i, c in enumerate(coords)]
    d.add_element(Hex8(5, nodes, m))
    d.generate_equation_numbers(verbose=False)
    U = np.zeros(d.total_dofs)
    for node in nodes:
        for k, name in enumerate(("ux", "uy", "uz")):
            U[node.dofs[name]] = 0.03 * node.coordinates[k]
    for batch in (True, False):
        with pytest.raises(InadmissibleIterateError) as info:
            Assembler(d, batch=batch).assemble_non_linear_system(U)
        assert str(info.value).startswith("Hex8(id=5) con DruckerPrager3D y ψ = 0")


@pytest.mark.parametrize("batch", [True, False])
def test_un_paso_que_cruza_el_apice_con_psi_cero_se_repite_mas_corto_y_converge(batch):
    """Con H = 100 la solución existe (σ = [24, 20, ·], α = 0.06133 con 40
    pasos; consulta del ápice). Con un solo paso, los iterados grandes cruzan el
    ápice; la bisección llega a la misma solución (5 bisecciones, *medido*)."""
    d40, el40, asm40 = _dp_quad(100.0, batch=batch)
    _solver(asm40, 40).solve(_biaxial(d40, 24.0, 20.0))
    d, el, asm = _dp_quad(100.0, batch=batch)
    s = _solver(asm, 1)
    s.solve(_biaxial(d, 24.0, 20.0))
    assert s.n_bisections > 0
    np.testing.assert_allclose(el.state.stresses[0][:2], [24.0, 20.0], rtol=1e-8)
    assert el.state.vars[0]["alpha"] == pytest.approx(el40.state.vars[0]["alpha"], rel=1e-8)
    assert el.state.vars[0]["alpha"] == pytest.approx(0.06133, abs=5e-6)


@pytest.mark.parametrize("adaptive", [True, False])
def test_si_el_paso_mas_corto_no_basta_se_detiene_con_la_marca_y_la_causa(adaptive):
    """Tracción por encima de la capacidad con H = 0: la bisección llega a su
    piso (o no la hay) y el error tipado lleva la causa con el elemento."""
    d, el, asm = _dp_quad(0.0)
    with pytest.raises(InadmissibleIterateStopError) as info:
        _solver(asm, 1, adaptive=adaptive).solve(_biaxial(d, 30.0, 30.0))
    err = info.value
    assert isinstance(err, AnalysisStoppedError)
    assert err.mode == "inadmissible_iterate"
    assert "Quad4(id=1) con DruckerPrager2D y ψ = 0" in str(err)


APICE_SIN_SOLUCION = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [2.0, 0.0]}
  - {id: 3, coords: [2.0, 1.5]}
  - {id: 4, coords: [0.0, 1.5]}
materials:
  - {id: 1, type: DruckerPrager2D, E: 20000.0, nu: 0.3, cohesion: 10.0, phi_deg: 30.0,
     psi_deg: 0.0, H: 0.0}
elements:
  - {id: 1, type: Quad4, material: 1, thickness: 0.25, nodes: [1, 2, 3, 4]}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
  - {node_id: 4, ux: 0.0}
point_loads_by_node:
  - {node_id: 2, ux: 5.625}
  - {node_id: 3, ux: 5.625, uy: 7.5}
  - {node_id: 4, uy: 7.5}
solver: {type: NonlinearSolver, num_steps: 1}
output: {file_name: apice, log_level: ERROR}
"""

# La misma geometría con H = 100 y la carga de la consulta del ápice (σ = 24, 20).
APICE_CON_SOLUCION = (APICE_SIN_SOLUCION.replace("H: 0.0}", "H: 100.0}")
                      .replace("ux: 5.625", "ux: 4.5").replace("uy: 7.5", "uy: 5.0")
                      .replace("file_name: apice", "file_name: apice_ok"))


def _main(tmp_path, nombre, texto):
    from solidum.__main__ import main
    ruta = tmp_path / nombre
    ruta.write_text(texto, encoding="utf-8")
    return main([str(ruta)])


def test_python_m_solidum_resuelve_el_apice_que_un_paso_mas_corto_evita(tmp_path, capsys):
    assert _main(tmp_path, "apice_ok.yaml", APICE_CON_SOLUCION) == 0


def test_python_m_solidum_explica_el_apice_sin_solucion(tmp_path, capsys):
    assert _main(tmp_path, "apice.yaml", APICE_SIN_SOLUCION) == 3
    err = capsys.readouterr().err
    assert "El análisis se detuvo" in err
    assert "Quad4(id=1) con DruckerPrager2D y ψ = 0" in err
    assert "Traceback" not in err


# La misma geometría y carga, con la diferencia central: el esquema explícito no
# repite pasos. Δt = 5·10⁻⁴ está muy por debajo del límite de estabilidad
# (h/c ≈ 1.5/141 ≈ 10⁻²): se detiene en t = 0.008 con la norma de la solución
# 10⁻¹² veces el umbral de divergencia, y con un Δt diez veces menor en el mismo
# instante (*medido*, 2026-12-20).
APICE_EXPLICITO = (APICE_SIN_SOLUCION.replace("H: 0.0}", "H: 0.0, density: 1.0}")
                   .replace("solver: {type: NonlinearSolver, num_steps: 1}",
                            "solver: {type: CentralDifferenceSolver, t_end: 0.2, dt: 0.0005, "
                            "lumping: lumped, nonlinear: true}")
                   .replace("file_name: apice", "file_name: apice_cd"))


def test_la_diferencia_central_detiene_el_apice_con_su_causa_y_no_como_inestabilidad(tmp_path):
    """Decisión del usuario del 2026-12-20 (H10): el estado no admisible en un
    esquema explícito es su propio error, no el de inestabilidad, cuyo Hint
    («reduzca dt») apunta a otra causa; conserva el historial hasta el instante
    anterior."""
    from solidum.math.solvers.diagnostics import (
        ExplicitInadmissibleStateError,
        TimeIntegrationInstabilityError,
    )
    ruta = tmp_path / "apice_cd.yaml"
    ruta.write_text(APICE_EXPLICITO, encoding="utf-8")
    logging.disable(logging.ERROR)
    try:
        with pytest.raises(ExplicitInadmissibleStateError) as info:
            solidum.run_yaml(str(ruta))
    finally:
        logging.disable(logging.NOTSET)
    err = info.value
    assert isinstance(err, InadmissibleIterateStopError)
    assert isinstance(err, AnalysisStoppedError)
    assert not isinstance(err, TimeIntegrationInstabilityError)
    assert err.mode == "inadmissible_iterate"
    assert isinstance(err.__cause__, InadmissibleIterateError)
    assert err.partial_result is not None
    assert err.partial_result.t_history[-1] < err.last_load_factor
    texto = str(err)
    assert "La diferencia central no repite pasos" in texto
    assert "Quad4(id=1) con DruckerPrager2D y ψ = 0" in texto
    assert "límite de estabilidad del esquema" not in texto


def test_python_m_solidum_explica_el_apice_en_la_diferencia_central(tmp_path, capsys):
    assert _main(tmp_path, "apice_cd.yaml", APICE_EXPLICITO) == 3
    err = capsys.readouterr().err
    assert "[inadmissible_iterate] La integración explícita se detuvo." in err
    assert "La diferencia central no repite pasos" in err
    assert "Quad4(id=1) con DruckerPrager2D y ψ = 0" in err
    assert "unstable_time_integration" not in err
    assert "Traceback" not in err


# --- Causa declarada por el material ------------------------------------------

# Un material señala un punto no admisible lanzando ``InadmissibleIterateError``
# (o su ``inadmissible_iterate_error()``) desde ``compute_state``, o con la marca
# ``flag = 2`` de su kernel por lotes.
_SENAL_NO_ADMISIBLE = re.compile(
    r"InadmissibleIterateError|inadmissible_iterate_error\(\)|FLAG_INADMISSIBLE"
    r"|\bflag\s*\[[^\]]*\]\s*=\s*2\b")


def test_todo_material_del_programa_principal_que_senala_un_punto_no_admisible_describe_su_causa():
    """Decisión del usuario del 2026-12-20: el texto por omisión dice que el
    material no describe la causa, y sólo puede verlo quien use un material de
    un módulo de usuario. Barrido derivado de los registros: toda clase
    registrada con el contrato de ``BatchMaterialHooks`` (mecánica, térmica o
    la que venga) cuyo módulo contiene la señal redefine
    ``inadmissible_iterate_error``."""
    from solidum.core.material import BatchMaterialHooks
    from solidum.registry import Registry
    from solidum.user import user_module_of

    clases = {cls for registro in Registry.__subclasses__()
              for cls in (registro.get(n) for n in registro.names())
              if isinstance(cls, type) and issubclass(cls, BatchMaterialHooks)}
    assert len(clases) > 19     # mecánicos y térmicos (19 mecánicos el 2026-12-20)
    sin_causa, con_senal = [], []
    for cls in sorted(clases, key=lambda c: c.__name__):
        nombre = cls.__name__
        if user_module_of(cls) is not None:
            continue
        fuente = inspect.getsource(sys.modules[cls.__module__])
        if not _SENAL_NO_ADMISIBLE.search(fuente):
            continue
        con_senal.append(nombre)
        if cls.inadmissible_iterate_error is BatchMaterialHooks.inadmissible_iterate_error:
            sin_causa.append(nombre)
    assert {"DruckerPrager2D", "DruckerPrager3D"} <= set(con_senal)
    assert not sin_causa, (
        f"Señalan un punto no admisible sin describir la causa: {sin_causa}. "
        f"Redefinir inadmissible_iterate_error() con el texto de la causa.")


def test_el_texto_por_omision_dice_que_el_material_no_describe_la_causa():
    exc = Elastic1D(E=1000.0).inadmissible_iterate_error()
    exc.locate(3, "Truss2D")
    assert str(exc) == ("Truss2D(id=3) con Elastic1D: un punto no tiene respuesta admisible "
                        "del material para la deformación del iterado. El material no "
                        "describe la causa.")


# --- Longitud actual nula de los corrotacionales -------------------------------

def _corot(cls):
    n1 = Node(1, [0.0, 0.0, 0.0] if "3D" in cls.__name__ else [0.0, 0.0])
    n2 = Node(2, [2.0, 0.0, 0.0] if "3D" in cls.__name__ else [2.0, 0.0])
    if cls is Frame2DEulerCorot:
        return cls(9, [n1, n2], Elastic1D(E=1000.0), A=0.5, I=0.01)
    if cls in (Cable2DCorot, Cable3DCorot):
        return cls(9, [n1, n2], CableMaterial1D(E=1000.0), A=0.5)
    return cls(9, [n1, n2], Elastic1D(E=1000.0), A=0.5)


@pytest.mark.parametrize("cls", [Truss2DCorot, Truss3DCorot, Cable2DCorot, Cable3DCorot,
                                 Frame2DEulerCorot])
def test_un_corrotacional_de_longitud_nula_es_un_iterado_no_admisible_con_su_id(cls):
    """El nodo j sobre el i (u_j = −L x̂): misma salida que ``det F ≤ 0``."""
    el = _corot(cls)
    ndof = len(el.DOF_NAMES)
    u = np.zeros(2 * ndof)
    u[ndof] = -2.0
    with pytest.raises(InadmissibleIterateError) as info:
        el.compute_element_state(u)
    assert not isinstance(info.value, ValueError)
    assert info.value.element_id == 9
    assert str(info.value).startswith(f"{cls.__name__}(id=9) con longitud actual nula")


def test_la_barra_cuyo_primer_iterado_tiene_longitud_nula_converge_mas_corto():
    """Consulta del ápice, caso 2: con Fx = −EA₁ el primer iterado lleva el nodo 2
    exactamente sobre el 1; con 2 pasos converge a u = (−1.92282, 0.00513)."""
    def model():
        d = Domain()
        n1 = d.add_node(1, [0.0, 0.0])
        n2 = d.add_node(2, [2.0, 0.0])
        n3 = d.add_node(3, [2.0, -3.0])
        mat = Elastic1D(E=1000.0)
        d.add_element(Truss2DCorot(1, [n1, n2], mat, A=0.5))
        d.add_element(Truss2DCorot(2, [n3, n2], mat, A=0.2))
        for n in (n1, n3):
            n.fix_dof("ux", 0.0)
            n.fix_dof("uy", 0.0)
        d.generate_equation_numbers(verbose=False)
        F = np.zeros(d.total_dofs)
        F[n2.dofs["ux"]] = -500.0
        return d, n2, F

    d, n2, F = model()
    U2 = NonlinearSolver(Assembler(d), num_steps=2, max_iter=40).solve(F)
    d, n2, F = model()
    s = NonlinearSolver(Assembler(d), num_steps=1, max_iter=40)
    U1 = s.solve(F)
    assert s.n_bisections >= 1
    idx = [n2.dofs["ux"], n2.dofs["uy"]]
    np.testing.assert_allclose(U1[idx], U2[idx], rtol=0, atol=1e-8)
    np.testing.assert_allclose(U1[idx], [-1.92282, 0.00513], atol=1e-5)


def test_la_ubicacion_no_reemplaza_un_elemento_ya_nombrado():
    exc = ElementInversionError(7, "Quad4TL", 0, -0.1)
    texto = str(exc)
    assert exc.locate(99, "Otro") is exc
    assert exc.element_id == 7 and str(exc) == texto
    assert texto.startswith("Quad4TL(id=7) invertido: det F = -0.1 ≤ 0")


# --- Análisis detenidos del grupo G9 -----------------------------------------

class _SolverQueFalla:
    def __init__(self, x=None):
        self.x = x

    def solve(self, A, b):
        if self.x is None:
            raise RuntimeError("Factor is exactly singular")
        return self.x


@pytest.mark.parametrize("solver", [_SolverQueFalla(), _SolverQueFalla(np.array([np.nan, 1.0]))])
def test_la_masa_reducida_singular_detiene_el_analisis_con_la_marca(solver):
    from solidum.math.solvers._shared import solve_mass_system
    M = sp.csr_matrix(np.diag([1.0, 0.0]))
    with pytest.raises(SingularMassError) as info:
        solve_mass_system(solver, M, np.ones(2), "NewmarkSolver")
    assert isinstance(info.value, AnalysisStoppedError)
    assert isinstance(info.value, ValueError)
    assert "matriz de masa reducida es singular" in str(info.value)


def test_arpack_sin_ningun_modo_detiene_el_analisis_con_la_marca(monkeypatch):
    from solidum.math.linalg import eigen

    def sin_modos(*args, **kwargs):
        raise spla.ArpackNoConvergence("sin convergencia", np.array([]), np.zeros((4, 0)))

    monkeypatch.setattr(eigen.spla, "eigsh", sin_modos)
    K = sp.identity(4, format="csr")
    with pytest.raises(eigen.EigenNotConvergedError) as info:
        eigen.EigenSolver()._eigsh(K, K, 1, 0.0)
    assert isinstance(info.value, AnalysisStoppedError)
    assert isinstance(info.value, RuntimeError)


def test_la_memoria_insuficiente_detiene_el_analisis_con_la_marca_y_sigue_siendo_memory_error():
    from solidum.math.linalg.base import out_of_memory_error
    exc = out_of_memory_error(1000, "SuperLU")
    assert isinstance(exc, AnalysisStoppedError)
    assert isinstance(exc, MemoryError)
    assert "Memoria insuficiente" in str(exc)

# Los modos inestables del espectral: en ``tests/test_linearized_stage.py``,
# ``TestInestable`` (columna por encima de la carga de pandeo).


def test_arpack_sin_convergencia_no_se_reintenta_como_rigidez_singular(monkeypatch):
    """El reintento con desplazamiento es para la ``K`` singular con σ = 0;
    ARPACK sin ningún modo sale una sola vez con su marca, sin el aviso
    equivocado de ``K − σM`` singular."""
    from solidum.math.linalg import eigen
    llamadas = []

    def sin_modos(*args, **kwargs):
        llamadas.append(kwargs.get("sigma"))
        raise spla.ArpackNoConvergence("sin convergencia", np.array([]), np.zeros((4, 0)))

    monkeypatch.setattr(eigen.spla, "eigsh", sin_modos)
    n = eigen._DENSE_FALLBACK_SIZE + 10
    K = sp.diags(np.arange(1.0, n + 1.0), format="csr")
    with pytest.raises(eigen.EigenNotConvergedError):
        eigen.EigenSolver().solve(K, sp.identity(n, format="csr"), 2)
    assert len(llamadas) == 1


def test_el_solver_iterativo_sin_convergencia_en_la_aceleracion_inicial_no_es_masa_singular():
    """Con grados de libertad sin masa, la falta de convergencia del solver
    iterativo de ``M`` sigue con su mensaje y su marca, como en
    ``solve_mass_system`` (ADR 0036)."""
    from solidum.math.linalg import IterativeNotConvergedError
    from solidum.math.solvers._shared import initial_acceleration

    class _NoConverge:
        def solve(self, A, b):
            raise IterativeNotConvergedError(method="CG", preconditioner="none", iterations=1,
                                             relative_residual=1.0, rtol=1e-10, size=A.shape[0])

    M = sp.csr_matrix(np.diag([1.0, 1.0, 0.0]))
    K = sp.csr_matrix(np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]]))
    with pytest.raises(IterativeNotConvergedError) as info:
        initial_acceleration(_NoConverge(), M, K, np.ones(3), "NewmarkSolver")
    assert isinstance(info.value, AnalysisStoppedError)


# --- Ubicación en una familia de varios elementos (revisión del arquitecto,
# H1 y H5) ---------------------------------------------------------------------

def _tres_quad(cls=Quad4):
    """Tres elementos desconectados con el mismo material (una familia), ids
    10, 20 y 30, Drucker-Prager ψ = 0 y H = 0."""
    logging.disable(logging.WARNING)
    try:
        mat = DruckerPrager2D(E=2.0e4, nu=0.3, cohesion=10.0, phi_deg=30.0, psi_deg=0.0, H=0.0)
    finally:
        logging.disable(logging.NOTSET)
    d = Domain()
    els, nid = [], 1
    for k in range(3):
        x0 = 10.0 * k
        ns = [d.add_node(nid + i, [x0 + a, b])
              for i, (a, b) in enumerate([(0, 0), (A_X, 0), (A_X, B_Y), (0, B_Y)])]
        nid += 4
        el = cls(10 * (k + 1), ns, mat, thickness=T)
        d.add_element(el)
        els.append(el)
    d.generate_equation_numbers(verbose=False)
    return d, els


def _expandir(d, els, cuales, eps=0.01):
    U = np.zeros(d.total_dofs)
    for k in cuales:
        x0 = els[k].nodes[0].coordinates[0]
        for node in els[k].nodes:
            x, y = node.coordinates[:2]
            U[node.dofs["ux"]] = eps * (x - x0)
            U[node.dofs["uy"]] = eps * y
    return U


@pytest.mark.parametrize("batch", [True, False])
@pytest.mark.parametrize("cuales, esperado", [([2], 30), ([1, 2], 20)])
def test_la_causa_nombra_el_primer_elemento_marcado_de_la_familia(batch, cuales, esperado):
    """El mismo id por los dos caminos, también cuando el marcado no es el
    primero de la familia."""
    d, els = _tres_quad()
    asm = Assembler(d, batch=batch)
    with pytest.raises(InadmissibleIterateError) as info:
        asm.assemble_non_linear_system(_expandir(d, els, cuales))
    if batch:
        assert [f.n_elements for f in asm.families] == [3]
    assert info.value.element_id == esperado


def test_la_causa_de_un_subconjunto_de_puntos_nombra_su_elemento():
    """La ley de una familia TL evaluada sólo en los puntos del tercer
    elemento (``_output_tl._law``, salida por arreglos) ubica la causa en
    él, no en el primero de la familia."""
    from solidum.elements.solid_tl.solid_2d import Quad4TL
    d, els = _tres_quad(Quad4TL)
    asm = Assembler(d, batch=True)
    asm.assemble_non_linear_system(np.zeros(d.total_dofs))
    fam = asm.families[0]
    rows = np.arange(2 * fam.n_gp, 3 * fam.n_gp)
    E = np.tile(np.array([0.01, 0.01, 0.0]), (rows.size, 1))
    with pytest.raises(InadmissibleIterateError) as info:
        fam._output._law(E, rows)
    assert info.value.element_id == 30
