"""Los datos de los solvers se comprueban al construirlos (ADR 0049, paso 4a).

- **D5** (decisión del usuario, 2026-12-23): coeficientes de Rayleigh
  negativos (α, β, ξ₁, ξ₂) se rechazan; el cero vale.
- **D6**: γ < 1/2 y β < 0 de la familia de Newmark se rechazan.
- **D7**: ``dt`` mayor que la duración del transitorio se rechaza; si la
  duración no es múltiplo de ``dt``, el análisis termina después de ``t_end``
  y lo avisa en una línea.
- **D8**: el ajuste de Rayleigh a dos modos que da α < 0 o β < 0 se rechaza;
  el texto nombra el coeficiente y ω₀ = √(−α/β).
- Conversiones al construir (revisión del plan del paso 4, K9): el bloque
  ``rayleigh``, ``u0``/``u0_dot``, el espectro, ``direction``, ``T_initial``
  y ``lumping`` (un solo texto); lo que depende del modelo (el tamaño frente
  a los grados de libertad, el nombre del grado de libertad), al resolver.
- **H4** (con K10): una condición inicial ``u0`` que lleva a un estado no
  admisible es un dato inválido; al continuar otra etapa, un análisis
  detenido.
- **R3**: la presión seguidora en la amplitud del armónico, al construir,
  con la marca de entrada (y ``FollowerLoadError``).
- Lo que un solver no admite, de su firma: ``DissipationArcLengthSolver``
  no declara las etapas en ``solve``.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pytest

import solidum
from solidum.__main__ import main
from solidum.core.element import UnsupportedLumpingError, lumping_problem
from solidum.core.errors import (AnalysisStoppedError, InadmissibleIterateError,
                                 InvalidParameterError, ModelInputError)
from solidum.core.follower_load import FollowerLoadError, FollowerLoadInputError
from solidum.math.damping import rayleigh_from_modes, resolve_rayleigh_config
from solidum.math.solvers import (CentralDifferenceSolver, HarmonicSolver, HHTSolver,
                                  NewmarkSolver, NewtonHHTSolver, NewtonNewmarkSolver,
                                  ResponseSpectrumSolver, ThetaMethodSolver)
from solidum.math.solvers._shared import (UnsupportedStageError, initial_state_error,
                                          transient_final_time)
from solidum.math.solvers.diagnostics import InadmissibleInitialStateError

VOLADIZO = """\
materials:
  - {{id: 1, type: Elastic2D, E: 2.0e4, nu: 0.25, hypothesis: plane_stress, density: 2.5}}
mesh_element: Quad4
mesh_kinematics: {kin}
mesh:
  structured: {{x: {{length: 4, n: {nx}}}, y: {{length: 1, n: 1}}}}
boundary_conditions_by_group:
  xmin: {{ux: 0.0, uy: 0.0}}
"""


def _modelo(tmp_path, kin="small_strain", nx=2, cola=""):
    ruta = tmp_path / "m.yaml"
    ruta.write_text(VOLADIZO.format(kin=kin, nx=nx) + cola, encoding="utf-8")
    return solidum.load_yaml(str(ruta)), ruta


@pytest.fixture
def asm(tmp_path):
    return _modelo(tmp_path)[0].assembler


#: Solvers que leen el bloque ``rayleigh``, con sus parámetros mínimos.
CON_RAYLEIGH = {
    NewmarkSolver: dict(t_end=0.2, dt=0.05),
    HHTSolver: dict(t_end=0.2, dt=0.05),
    NewtonNewmarkSolver: dict(t_end=0.2, dt=0.05),
    NewtonHHTSolver: dict(t_end=0.2, dt=0.05),
    CentralDifferenceSolver: dict(t_end=2e-4, dt=1e-4),
    HarmonicSolver: dict(omega_min=1.5, omega_max=3.0, n_omega=2),
}


# ---------------------------------------------------------------------------
# D5 y D8: Rayleigh
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", list(CON_RAYLEIGH), ids=lambda c: c.__name__)
@pytest.mark.parametrize("bloque, clave", [
    ({"alpha": -0.3, "beta": 0.0}, "alpha"),
    ({"alpha": 0.0, "beta": -2e-4}, "beta"),
    ({"xi1": -0.02, "omega1": 12.0, "xi2": 0.05, "omega2": 30.0}, "xi1"),
    ({"xi1": 0.02, "omega1": 12.0, "xi2": -0.05, "omega2": 30.0}, "xi2"),
])
def test_un_coeficiente_de_rayleigh_negativo_se_rechaza_al_construir(asm, cls, bloque, clave):
    with pytest.raises(InvalidParameterError) as e:
        cls(asm, rayleigh=bloque, **CON_RAYLEIGH[cls])
    texto = str(e.value)
    assert texto.startswith(f"{cls.__name__}: rayleigh: {clave} no puede ser negativo"), texto
    assert "mete energía" in texto


@pytest.mark.parametrize("cls", list(CON_RAYLEIGH), ids=lambda c: c.__name__)
def test_el_cero_de_rayleigh_vale(asm, cls):
    cls(asm, rayleigh={"alpha": 0.0, "beta": 0.0}, **CON_RAYLEIGH[cls])
    cls(asm, rayleigh={"xi1": 0.0, "omega1": 12.0, "xi2": 0.0, "omega2": 30.0},
        **CON_RAYLEIGH[cls])


@pytest.mark.parametrize("xi1, xi2, negativo, lado", [
    (0.01, 0.05, "alpha", "por debajo"),     # ξ₂/ξ₁ = 5 > ω₂/ω₁ = 2.5
    (0.05, 0.01, "beta", "por encima"),      # ξ₂/ξ₁ = 0.2 < ω₁/ω₂ = 0.4
])
def test_el_ajuste_a_dos_modos_que_da_un_coeficiente_negativo_se_rechaza(xi1, xi2, negativo, lado):
    """D8: el texto nombra el coeficiente y ω₀ = √(−α/β) (con valores ≠ 1)."""
    alpha, beta = rayleigh_from_modes(xi1, 12.0, xi2, 30.0)
    assert (alpha < 0) == (negativo == "alpha") and (beta < 0) == (negativo == "beta")
    omega0 = math.sqrt(-alpha / beta)
    with pytest.raises(InvalidParameterError) as e:
        resolve_rayleigh_config({"xi1": xi1, "omega1": 12.0, "xi2": xi2, "omega2": 30.0})
    texto = str(e.value)
    assert texto.startswith("rayleigh: el ajuste con xi1"), texto
    assert f"da {negativo} = " in texto and lado in texto
    assert f"{omega0:.4g} rad/s" in texto


def test_un_ajuste_con_coeficientes_positivos_da_los_de_siempre():
    """Sin cambio de resultados: con ξ₂/ξ₁ entre ω₁/ω₂ y ω₂/ω₁ el ajuste es
    el de ``rayleigh_from_modes``, bit a bit."""
    cfg = {"xi1": 0.02, "omega1": 12.0, "xi2": 0.03, "omega2": 30.0}
    assert resolve_rayleigh_config(cfg) == rayleigh_from_modes(0.02, 12.0, 0.03, 30.0)
    assert resolve_rayleigh_config({"alpha": 0.7, "beta": 3e-4}) == (0.7, 3e-4)


@pytest.mark.parametrize("bloque, texto", [
    ({"alpha": 0.1, "beta": 0.0, "xi1": 0.02}, "no con las dos formas"),
    ({"alpha": 0.1, "beta": 0.0, "gamma": 1.0}, "parámetro desconocido gamma"),
    ({"alpha": True, "beta": 0.0}, "alpha debe ser un número"),
    ({"alpha": "0.1", "beta": 0.0}, "alpha debe ser un número"),
    ({"alpha": 0.1}, "falta el parámetro obligatorio beta"),
    ({}, "debe ser un mapa con alpha y beta"),
    ([0.1, 0.0], "debe ser un mapa con alpha y beta"),
    ({"xi1": 0.02, "omega1": 12.0, "xi2": 0.03, "omega2": 12.0}, "coinciden"),
])
def test_la_forma_del_bloque_rayleigh_se_comprueba(bloque, texto):
    with pytest.raises(InvalidParameterError, match=texto):
        resolve_rayleigh_config(bloque)


# ---------------------------------------------------------------------------
# D6: β y γ de Newmark
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", [NewmarkSolver, NewtonNewmarkSolver, HHTSolver, NewtonHHTSolver],
                         ids=lambda c: c.__name__)
def test_gamma_menor_que_un_medio_y_beta_negativo_se_rechazan(asm, cls):
    with pytest.raises(InvalidParameterError, match=r"gamma = 0\.45 es menor que 1/2"):
        cls(asm, 0.2, 0.05, gamma=0.45)
    with pytest.raises(InvalidParameterError, match="beta no puede ser negativo"):
        cls(asm, 0.2, 0.05, beta=-0.01)


def test_la_diferencia_central_y_la_estabilidad_condicional_siguen_valiendo(asm):
    NewmarkSolver(asm, 0.2, 0.05, beta=0.0, gamma=0.5)
    NewmarkSolver(asm, 0.2, 0.05, beta=1.0 / 6.0, gamma=0.5)
    NewmarkSolver(asm, 0.2, 0.05, beta=0.3025, gamma=0.6)


# ---------------------------------------------------------------------------
# D7: dt frente a la duración
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls, kw", [(NewmarkSolver, {}), (NewtonNewmarkSolver, {}),
                                     (CentralDifferenceSolver, {})], ids=lambda x: getattr(x, "__name__", ""))
def test_dt_mayor_que_la_duracion_se_rechaza_al_construir(asm, cls, kw):
    with pytest.raises(InvalidParameterError, match=r"dt = 1 es mayor que la duración del "
                                                    r"análisis, t_end = 0\.25"):
        cls(asm, 0.25, 1.0, **kw)
    cls(asm, 0.25, 0.25, **kw)            # un solo paso exacto vale


def test_dt_mayor_que_la_duracion_de_una_etapa_se_rechaza_al_calcular(asm):
    s = NewmarkSolver(asm, 0.8, 0.4)
    s.t_start = 0.5                       # continúa una etapa que terminó en 0.5
    with pytest.raises(InvalidParameterError, match=r"t_end − t_start = 0\.8 − 0\.5 = 0\.3"):
        s._number_of_steps(0.4)


def test_si_la_duracion_no_es_multiplo_de_dt_lo_avisa(asm, caplog):
    assert transient_final_time(0.0, 0.25, 0.1) == pytest.approx(0.3, rel=1e-12)
    assert transient_final_time(0.5, 1.1, 0.2) == pytest.approx(1.1, rel=1e-12)
    s = NewmarkSolver(asm, 0.25, 0.1)
    with caplog.at_level(logging.WARNING, logger="solidum"):
        assert s._number_of_steps(0.1) == 3
    assert "termina en t = 0.3, después de t_end = 0.25" in caplog.text
    caplog.clear()
    s = NewmarkSolver(asm, 0.3, 0.1)
    with caplog.at_level(logging.WARNING, logger="solidum"):
        s._number_of_steps(0.1)
    assert "después de t_end" not in caplog.text


# ---------------------------------------------------------------------------
# Conversiones al construir (K9)
# ---------------------------------------------------------------------------

def test_lumping_desconocido_tiene_un_solo_texto(asm):
    for cls, kw in [(NewmarkSolver, dict(t_end=0.2, dt=0.05)),
                    (HarmonicSolver, dict(omega_min=1.5, omega_max=3.0, n_omega=2))]:
        with pytest.raises(UnsupportedLumpingError) as e:
            cls(asm, lumping="hrz", **kw)
        assert str(e.value) == f"{cls.__name__}: {lumping_problem('hrz')}"
        assert isinstance(e.value, NotImplementedError)
    el = next(iter(asm.domain.elements.values()))
    with pytest.raises(UnsupportedLumpingError, match=r"Quad4\.compute_mass_matrix: lumping='hrz'"):
        el.compute_mass_matrix("hrz")


def test_u0_se_convierte_al_construir_y_su_tamano_se_comprueba_al_resolver(asm):
    with pytest.raises(InvalidParameterError, match="NewmarkSolver: u0 debe ser una lista de números"):
        NewmarkSolver(asm, 0.2, 0.05, u0=[0.0, "x"])
    with pytest.raises(InvalidParameterError, match="u0_dot debe tener sólo números finitos"):
        NewmarkSolver(asm, 0.2, 0.05, u0_dot=[0.0, float("nan")])
    n = asm.domain.total_dofs
    s = NewmarkSolver(asm, 0.2, 0.05, u0=np.zeros(n + 3))
    with pytest.raises(InvalidParameterError, match=f"u0 tiene {n + 3} componentes y el modelo "
                                                    f"tiene {n} grados de libertad"):
        s.solve()


def test_el_espectro_y_la_direccion_se_convierten_al_construir(asm):
    espectro = {"type": "tabulated", "periods": [0.1, 1.0], "values": [2.5, 2.5]}
    with pytest.raises(InvalidParameterError, match="spectrum: parámetro desconocido escala"):
        ResponseSpectrumSolver(asm, n_modes=2, direction={"dof_name": "uy"},
                               spectrum={**espectro, "escala": 9.81})
    with pytest.raises(InvalidParameterError, match="spectrum: type='plano' no admitido"):
        ResponseSpectrumSolver(asm, n_modes=2, direction={"dof_name": "uy"},
                               spectrum={"type": "plano"})
    with pytest.raises(InvalidParameterError, match="direction debe ser una lista de números"):
        ResponseSpectrumSolver(asm, n_modes=2, direction=["uy"], spectrum=espectro)
    s = ResponseSpectrumSolver(asm, n_modes=2, direction={"dof_name": "rz"}, spectrum=espectro)
    with pytest.raises(InvalidParameterError, match="ResponseSpectrumSolver: direction: "):
        s._resolve_direction()


def test_t_initial_se_convierte_al_construir(asm):
    with pytest.raises(InvalidParameterError, match="T_initial debe ser una lista de números"):
        ThetaMethodSolver(asm, dt=0.1, n_steps=2, T_initial="20")
    assert ThetaMethodSolver(asm, dt=0.1, n_steps=2, T_initial=20.0).T_initial == 20.0


# ---------------------------------------------------------------------------
# H4 (con K10): la condición inicial fuera del corrector
# ---------------------------------------------------------------------------

def test_una_condicion_inicial_que_invierte_un_elemento_es_un_dato_invalido(tmp_path):
    """Por el YAML: código 2, con la causa (*medido* antes del paso 4: traza)."""
    m, _ = _modelo(tmp_path, kin="total_lagrangian", nx=1)
    n = m.domain.total_dofs
    u0 = [-6.0 if i % 2 == 0 else 0.0 for i in range(n)]     # x = 4 → x = −2
    _, ruta = _modelo(tmp_path, kin="total_lagrangian", nx=1, cola=(
        f"solver: {{type: NewtonNewmarkSolver, t_end: 0.02, dt: 0.01, u0: {u0}}}\n"))
    assert main([str(ruta)]) == 2


def test_la_condicion_inicial_al_continuar_una_etapa_detiene_el_analisis():
    """K10: si el estado no lo escribió el usuario (continúa otra etapa), no
    es un dato: análisis detenido con su propio texto."""
    causa = InadmissibleIterateError("det F ≤ 0", element_id=7, element_type="Quad4")

    class _Dato:
        _continuing = False

    class _Etapa:
        _continuing = True

    dato = initial_state_error(_Dato(), causa, 0.0)
    assert isinstance(dato, InvalidParameterError)
    assert "la condición inicial (u0, u0_dot)" in str(dato) and "det F" in str(dato)
    etapa = initial_state_error(_Etapa(), causa, 0.5)
    assert isinstance(etapa, InadmissibleInitialStateError)
    assert isinstance(etapa, AnalysisStoppedError) and not isinstance(etapa, ModelInputError)
    assert "El estado inicial del análisis no es admisible" in str(etapa)


# ---------------------------------------------------------------------------
# R3 y las etapas por la firma
# ---------------------------------------------------------------------------

def test_la_presion_seguidora_en_el_armonico_es_un_dato_invalido_al_construir(tmp_path):
    m, _ = _modelo(tmp_path, kin="total_lagrangian")
    asm = m.assembler
    arriba = [el for el in m.domain.elements.values()]
    carga = asm.follower_pressure([(el, "edge", 2, 3.5) for el in arriba])
    with pytest.raises(FollowerLoadInputError) as e:
        HarmonicSolver(asm, omega_min=1.5, omega_max=3.0, n_omega=2, F_amplitude=carga)
    assert isinstance(e.value, FollowerLoadError) and isinstance(e.value, ModelInputError)
    assert str(e.value).startswith("HarmonicSolver: la carga tiene presión seguidora")


def test_un_solver_que_no_declara_las_etapas_en_solve_no_las_admite(tmp_path):
    from solidum.entry import _invoke_solve
    from solidum.user import load_user_module
    load_user_module("dissipation_control")
    from solidum.registry import SolverRegistry
    m, _ = _modelo(tmp_path)
    cls = SolverRegistry.get("DissipationArcLengthSolver")
    s = cls(m.assembler, initial_tau=1e-3)
    n = m.domain.total_dofs
    with pytest.raises(UnsupportedStageError, match="no admite etapas de carga"):
        _invoke_solve(s, np.zeros(n), None, stage_kwargs={"u0": np.zeros(n)})


# ---------------------------------------------------------------------------
# Revisión del diff del paso 4a (L2, L3, L4, L9, L10)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nombre", ["NewtonNewmarkSolver", "NewtonHHTSolver", "CentralDifferenceSolver"])
def test_al_continuar_una_etapa_con_un_estado_invertido_el_analisis_se_detiene(tmp_path, nombre):
    """K10 por el YAML (L10): una etapa lineal deja un elemento TL invertido
    (apoyo prescrito ux = −6 en x = 4) y el integrador no lineal que la
    continúa lo evalúa por primera vez: código 3, no el de un dato."""
    solver = ("{type: CentralDifferenceSolver, t_end: 2.0e-4, dt: 1.0e-4, nonlinear: true}"
              if nombre == "CentralDifferenceSolver" else f"{{type: {nombre}, t_end: 0.02, dt: 0.01}}")
    _, ruta = _modelo(tmp_path, kin="total_lagrangian", nx=1, cola=(
        "stages:\n"
        "  - name: lineal\n"
        "    boundary_conditions_by_group:\n"
        "      xmax: {ux: -6.0}\n"
        "    solver: {type: LinearSolver}\n"
        "  - name: dinamica\n"
        f"    solver: {solver}\n"))
    assert main([str(ruta)]) == 3


@pytest.mark.parametrize("bloque", [
    {"xi1": 0.05, "omega1": 1e308, "xi2": 0.05, "omega2": 1.0e308},     # ω² desborda
    {"xi1": 1e308, "omega1": 10.0, "xi2": 1e308, "omega2": 20.0},       # α, β infinitos
])
def test_un_ajuste_que_no_da_coeficientes_finitos_se_rechaza(bloque):
    with pytest.raises(InvalidParameterError, match="rayleigh: "):
        resolve_rayleigh_config(bloque)


def test_frecuencias_diminutas_o_enormes_se_ajustan_sin_desbordar():
    """L2: la forma escalada (r = ω₂/ω₁) da el mismo ajuste que la directa."""
    alpha, beta = rayleigh_from_modes(0.02, 12.0, 0.03, 30.0)
    for escala in (1e-200, 1e200):
        a, b = rayleigh_from_modes(0.02, 12.0 * escala, 0.03, 30.0 * escala)
        assert a == pytest.approx(alpha * escala, rel=1e-12)
        assert b == pytest.approx(beta / escala, rel=1e-12)


@pytest.mark.parametrize("control, texto", [
    (5, "debe ser una lista no vacía"),
    ([{"node": 3, "dof": "uy", "coef": "abc"}], "coef 'abc' del término 0"),
    ([{"node": 3, "dof": "uy", "coef": True}], "coef True del término 0"),
    ([{"node": [1], "dof": "uy"}], "node del término 0 de 'control' debe ser un id entero"),
])
def test_control_se_convierte_al_construir(asm, control, texto):
    from solidum.math.solvers import IndirectDisplacementSolver
    with pytest.raises(InvalidParameterError, match=texto):
        IndirectDisplacementSolver(asm, control=control, initial_dlambda=0.5)


def test_un_t_end_sin_numero_de_pasos_representable_es_un_dato_invalido(asm):
    s = NewmarkSolver(asm, 1e308, 0.5)
    with pytest.raises(InvalidParameterError, match="no es un número de pasos representable"):
        s._number_of_steps(0.5)


@pytest.mark.parametrize("escala", [1.0, 1e-9, 1e-12])
def test_el_aviso_de_d7_no_depende_de_las_unidades_de_tiempo(asm, caplog, escala):
    """L4: la misma regla adimensional de ``number_of_steps``."""
    s = NewmarkSolver(asm, 2.5 * escala, 1.0 * escala)
    with caplog.at_level(logging.WARNING, logger="solidum"):
        assert s._number_of_steps(1.0 * escala) == 3
    assert "después de t_end" in caplog.text


@pytest.mark.parametrize("cls", [HHTSolver, NewtonHHTSolver], ids=lambda c: c.__name__)
def test_hht_con_alpha_dentro_de_la_tolerancia_sigue_valiendo(asm, cls):
    """L9: γ = 1/2 − α autoderivado de un α admitido no se rechaza."""
    cls(asm, 0.2, 0.05, alpha=1e-13)


def test_superlu_con_una_matriz_singular_detiene_el_analisis():
    """L3: la misma clase que Pardiso (sigue siendo ``RuntimeError``)."""
    import scipy.sparse as sp
    from solidum.math.linalg import LUSolver
    from solidum.math.linalg.base import SingularSystemError
    K = sp.csc_matrix(np.array([[2.0, 0.0], [0.0, 0.0]]))
    with pytest.raises(SingularSystemError) as e:
        LUSolver().factorize(K)
    assert isinstance(e.value, RuntimeError) and isinstance(e.value, AnalysisStoppedError)
