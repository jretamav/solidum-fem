"""Contrato de los elementos de cinemática no lineal (ADR 0046 punto 12;
revisión del arquitecto del 2026-11-30, M2, M6, B7 y B11).

Barridos derivados del registro: un elemento o material N+1 queda cubierto sin
darse de alta en la prueba.
"""
import inspect
import logging
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import solidum  # noqa: F401,E402  — autodiscover
from solidum.core.element import Element, converts_own_state  # noqa: E402
from solidum.core.material import Material  # noqa: E402
from solidum.core.point_quantity import STRAIN, point_quantity  # noqa: E402
from solidum.registry import ElementRegistry, MaterialRegistry  # noqa: E402
from test_element_contract_sweep import ARNES_PROGRAMA_PRINCIPAL  # noqa: E402


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _con_modulos_de_usuario():
    from solidum.user import available_user_modules, load_user_module
    for name in available_user_modules():
        load_user_module(name)
    return [ElementRegistry.get(n) for n in ElementRegistry.names()]


def _principal(nombre):
    return not ElementRegistry.get(nombre).__module__.startswith("solidum.user.")


NO_LINEALES = sorted(n for n in ElementRegistry.names()
                     if ElementRegistry.get(n).GEOMETRICALLY_NONLINEAR and _principal(n))


def test_todo_elemento_de_cinematica_no_lineal_redefine_su_linealizacion():
    """Sin ``compute_linearized_state`` propio, un análisis lineal lo evaluaría
    con la cinemática no lineal (spec Quad4TL Q4)."""
    for cls in _con_modulos_de_usuario():
        if cls.GEOMETRICALLY_NONLINEAR:
            assert cls.compute_linearized_state is not Element.compute_linearized_state, cls.__name__


def test_todo_solido_de_cinematica_no_lineal_convierte_su_estado():
    """Sin ``compute_point_output``, la salida escribiría el PK2 guardado
    rotulado como Cauchy (ADR 0046 punto 5)."""
    vistos = 0
    for cls in _con_modulos_de_usuario():
        q = point_quantity(cls)
        if cls.GEOMETRICALLY_NONLINEAR and q.kind == STRAIN and q.dim in (3, 6):
            assert converts_own_state(cls), cls.__name__
            vistos += 1
    assert vistos >= 10


def test_todo_solido_2d_que_convierte_su_estado_da_las_componentes_33_de_la_deformacion():
    """Contrato de ``compute_point_output`` (H3, revisión del arquitecto,
    hallazgo 3): en 2D, ``point_output`` da ``POINT_OUTPUT_OUT_OF_PLANE_KEYS``
    ``(n_g,)``. Sin ellas el VTK escribiría ``NaN`` como si el material no la
    diera. Barrido del registro, también con los módulos de usuario: un
    elemento de un módulo sin fábrica en el arnés falla aquí, para que se le
    añada."""
    from solidum.core.element import POINT_OUTPUT_OUT_OF_PLANE_KEYS
    _con_modulos_de_usuario()
    arnes = ARNES_PROGRAMA_PRINCIPAL()
    rng = np.random.default_rng(17)
    vistos = 0
    for nombre in ElementRegistry.names():
        cls = ElementRegistry.get(nombre)
        q = point_quantity(cls)
        if not (converts_own_state(cls) and q.kind == STRAIN and q.dim == 3):
            continue
        assert nombre in arnes.fabricas_barrido(), (
            f"{nombre}: sin fábrica en el arnés del barrido; añádala para cubrir su contrato")
        el = arnes.construir(nombre)
        k = 0
        for node in el.nodes:
            for dof in node.dofs:
                node.dofs[dof] = k
                k += 1
        out = el.point_output(1e-3 * rng.standard_normal(k))
        n_g = np.asarray(out["strain"]).shape[0]
        for key in POINT_OUTPUT_OUT_OF_PLANE_KEYS:
            assert key in out, (nombre, key)
            assert np.asarray(out[key]).shape == (n_g,), (nombre, key)
        vistos += 1
    assert vistos >= 5


@pytest.mark.parametrize("nombre", NO_LINEALES)
@pytest.mark.parametrize("theta", [35.0, 160.0])
def test_giro_rigido_finito_no_produce_fuerzas_internas(nombre, theta):
    """Todo elemento con ``GEOMETRICALLY_NONLINEAR`` (sólidos TL y
    corrotacionales): un giro rígido finito no produce fuerzas internas."""
    el = ARNES_PROGRAMA_PRINCIPAL().construir(nombre)
    k = 0
    for node in el.nodes:
        for dof in node.dofs:
            node.dofs[dof] = k
            k += 1
    X = el.get_coordinate_matrix(ndim=3)
    t = np.radians(theta)
    R = np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
    u = np.zeros(k)
    X0 = X[0]
    for a, node in enumerate(el.nodes):
        disp = (R - np.eye(3)) @ (X[a] - X0)
        for j, dof in enumerate(("ux", "uy", "uz")):
            if dof in node.dofs:
                u[node.dofs[dof]] = disp[j]
        if "rz" in node.dofs:
            u[node.dofs["rz"]] = t
    _, f = el.compute_element_state(u[el.get_global_dof_indices()])
    # Escala: la rigidez con un estiramiento pequeño en x (un cable sin
    # tensión no tiene rigidez en u = 0).
    stretch = np.zeros(k)
    for a, node in enumerate(el.nodes):
        stretch[node.dofs["ux"]] = 1e-6 * (X[a, 0] - X0[0])
    K_ref, _ = el.compute_element_state(stretch[el.get_global_dof_indices()])
    L = float(np.ptp(X, axis=0).max())
    assert np.max(np.abs(f)) <= 1e-10 * np.max(np.abs(K_ref)) * L


def test_cada_angulo_guardado_declara_su_tipo():
    """``STATE_ANGLE_KINDS`` obligatorio para cada ``STATE_ANGLES``, sin valor
    por omisión: si es una normal (F⁻ᵀ) o una línea material (F) es física del
    material (ADR 0046 punto 5, Q11)."""
    for name in MaterialRegistry.names():
        cls = MaterialRegistry.get(name)
        kinds = getattr(cls, "STATE_ANGLE_KINDS", {}) or {}
        for angle in getattr(cls, "STATE_ANGLES", ()):
            assert kinds.get(angle) in ("normal", "line"), (name, angle)


# Materiales 2D con esfuerzo plano que no dan E_33 (``out_of_plane_strain``
# devuelve None): el aviso de rango de los TL usa entonces sólo el plano (Q10,
# «cuando el material lo da»). Exclusión explícita: un material nuevo de
# esfuerzo plano decide si lo da.
SIN_E33 = {
    "IsotropicDamage2D", "IsotropicDamageCrackBand2D", "TensionCompressionDamage2D",
    "DruckerPrager2D", "FixedSmearedCrack2D",
}


def test_los_materiales_de_esfuerzo_plano_dan_E33_o_lo_declaran():
    con_esfuerzo_plano = set()
    for name in MaterialRegistry.names():
        cls = MaterialRegistry.get(name)
        if getattr(cls, "STRAIN_DIM", None) != 3 or cls.__module__.startswith("solidum.user."):
            continue
        params = inspect.signature(cls.__init__).parameters
        if "hypothesis" not in params:
            continue
        con_esfuerzo_plano.add(name)
        propio = cls.out_of_plane_strain is not Material.out_of_plane_strain
        assert propio != (name in SIN_E33), (
            f"{name}: {'da E_33: quítalo de SIN_E33' if propio else 'no da E_33: añádelo a SIN_E33'}")
    assert SIN_E33 <= con_esfuerzo_plano


def test_busqueda_en_linea_vuelve_a_ensamblar_en_el_ultimo_punto_admisible():
    """B7: si el último retroceso invierte un elemento y uno anterior era
    admisible (sin bajar el residuo), el corrector devuelve el admisible con
    un ensamblaje nuevo en él: el estado de prueba no queda a medias."""
    from solidum.core.element import ElementInversionError
    from solidum.math.convergence import ConvergenceCriterion
    from solidum.math.solvers.corrector import LINE_SEARCH_MAX_BACKTRACKS, NewtonCorrector

    class Problema:
        def __init__(self):
            self.assembled = []

        def apply(self, x, dx, alpha):
            return x + alpha * dx, float(abs(alpha * dx))

        def assemble(self, x):
            self.assembled.append(float(x))
            if x < 0.3:                      # retrocesos pequeños: invertido
                raise ElementInversionError(1, "Quad4TL", 0, -1.0)
            return ("estado", float(x))

        def residual(self, x, state):
            return np.array([10.0])          # nunca baja

        def residual_norm(self, R):
            return float(R[0])

    corrector = NewtonCorrector(ConvergenceCriterion(), max_iter=5, is_symmetric=True,
                                line_search=True)
    problem = Problema()
    alpha, x, state, _ = corrector.line_search_step(problem, 0.0, 1.0, 1.0)
    assert x >= 0.3 and state == ("estado", x)
    assert problem.assembled[-1] == x        # se volvió a ensamblar en el admisible
    assert len(problem.assembled) == LINE_SEARCH_MAX_BACKTRACKS + 2
