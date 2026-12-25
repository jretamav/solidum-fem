"""Resultado finito (ADR 0049, punto 12; deuda 37; paso 6a-i).

Un análisis cuyo resultado tiene un valor no finito que no es una convención
declarada se detiene con la marca de análisis detenido (código 3). Aquí:

- el cableado: todo solver del programa principal, por el API, por el
  comando y como etapa, pasa por la comprobación (un ``inf`` inyectado en lo
  que devuelve su ``solve``); los tipos de análisis de ``ANALYSIS_KINDS``,
  todos cubiertos (revisión del plan del paso 6, Z3);
- las convenciones acotadas: el periodo infinito sólo donde f = 0, la
  frecuencia y el periodo ``NaN`` sólo donde λ < 0 (Z5);
- el contrato de las clases de resultado: lo que declaran nombra campos que
  existen, los ejes declarados coinciden con los arreglos reales, y un tipo
  que no se sabe recorrer es un error de programación (Z5);
- el filtro por la suma no da falsos positivos ni negativos (Z11).

Los testigos medidos del barrido de mutaciones (código 3 por el comando y la
excepción por el API) están en ``tests/test_yaml_mutations.py``
(``NONFINITE_RESULT_WITNESSES``).
"""
from __future__ import annotations

import dataclasses
import functools
import textwrap

import numpy as np
import pytest
import yaml

import solidum
import solidum.results as results_module
from solidum.core.element_forces import ElementForces
from solidum.core.load_vector import LineLoadSamples
from solidum.core.nonfinite import NonFiniteResultError, nonfinite_places
from solidum.core.solver import ANALYSIS_KINDS
from solidum.registry import SolverRegistry
from solidum.results import ModalResult, SolveResult, TransientResult
from solidum.user import load_user_module

from _solvers_minimos import PARAMS, PARAMS_MODULOS

for _modulo in PARAMS_MODULOS:
    load_user_module(_modulo)

#: ``{solver: (módulo de usuario o None, bloque)}``: los del programa
#: principal y los de los módulos (revisión del diff del paso 6a-i, W11).
TABLA = {**{n: (None, b) for n, b in PARAMS.items()},
         **{n: (m, b) for m, bloques in PARAMS_MODULOS.items() for n, b in bloques.items()}}

MECANICO = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
  - {id: 4, coords: [0.0, 0.5]}
  - {id: 5, coords: [1.0, 0.5]}
  - {id: 6, coords: [2.0, 0.5]}
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25, hypothesis: plane_stress, density: 1.0}
elements:
  - {id: 1, type: Quad4, nodes: [1, 2, 5, 4], material: 1, thickness: 0.1}
  - {id: 2, type: Quad4, nodes: [2, 3, 6, 5], material: 1, thickness: 0.1}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 4, ux: 0.0, uy: 0.0}
"""
CARGA = "point_loads: [{node_id: 6, uy: -1.0}]\n"

TERMICO = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
  - {id: 4, coords: [0.0, 0.5]}
  - {id: 5, coords: [1.0, 0.5]}
  - {id: 6, coords: [2.0, 0.5]}
thermal_materials:
  - {id: 1, type: ThermalConduction, k: 45.0, c: 460.0, density: 7850.0}
elements:
  - {id: 1, type: Quad4Thermal, nodes: [1, 2, 5, 4], material: 1, thickness: 0.3}
  - {id: 2, type: Quad4Thermal, nodes: [2, 3, 6, 5], material: 1, thickness: 0.3}
boundary_conditions:
  - {node_id: 1, T: 100.0}
  - {node_id: 4, T: 100.0}
"""
CARGA_TERMICA = "thermal_loads: {body_source: [{Q: 1000.0}]}\n"

SALIDA = "output: {file_name: m, log_level: ERROR}\n"


def _clase(nombre: str):
    return SolverRegistry.get(yaml.safe_load(TABLA[nombre][1])["type"])


def _termico(nombre: str) -> bool:
    return ANALYSIS_KINDS[getattr(_clase(nombre), "PIPELINE_KIND", "static")].thermal


def _bloque(nombre: str) -> str:
    return TABLA[nombre][1].replace("TIP", "6")


def _modelo(nombre: str, etapa: bool) -> str:
    base, carga = (TERMICO, CARGA_TERMICA) if _termico(nombre) else (MECANICO, CARGA)
    modulo = TABLA[nombre][0]
    if modulo is not None:
        base = f"user_modules: [{modulo}]\n" + base
    if not etapa:
        return base + carga + f"solver: {_bloque(nombre)}\n" + SALIDA
    cargas = textwrap.indent(carga, "      ")
    return (base + "stages:\n  - name: unica\n    loads:\n" + cargas
            + f"    solver: {_bloque(nombre)}\n" + SALIDA)


def _envenenado(valor):
    """``valor`` con un ``inf`` en su primer número: el vector solución de un
    solver estático, o el primer arreglo de coma flotante de un resultado."""
    if isinstance(valor, np.ndarray):
        v = np.array(valor, dtype=float, copy=True)
        v.flat[0] = np.inf
        return v
    for f in dataclasses.fields(valor):
        x = getattr(valor, f.name)
        if isinstance(x, np.ndarray) and x.dtype.kind in "fc" and x.size:
            y = x.copy()
            y.flat[0] = np.inf
            return dataclasses.replace(valor, **{f.name: y})
    raise AssertionError(f"{type(valor).__name__} sin arreglos que envenenar")


@pytest.fixture
def envenenar(monkeypatch):
    def aplicar(nombre):
        cls = _clase(nombre)
        original = cls.solve

        # La firma de ``solve`` dice qué recibe (``entry._invoke_solve``).
        @functools.wraps(original)
        def solve(self, *args, **kwargs):
            return _envenenado(original(self, *args, **kwargs))
        monkeypatch.setattr(cls, "solve", solve)
    return aplicar


def test_la_tabla_de_solvers_cubre_todos_los_tipos_de_analisis():
    """El cableado se prueba con un solver de cada ``PIPELINE_KIND``: un tipo
    de análisis nuevo entra solo, si su solver está en la tabla."""
    cubiertos = {getattr(_clase(n), "PIPELINE_KIND", "static") for n in TABLA}
    assert cubiertos == set(ANALYSIS_KINDS)


#: Longitud de cada eje de ``NONFINITE_AXES``, de su fuente (revisión del
#: diff del paso 6a-i, W3: comparar sólo la dimensión dejaba pasar ejes
#: cruzados).
LONGITUD_DEL_EJE = {
    "dof": lambda r, dominio: dominio.total_dofs,
    "time": lambda r, dominio: len(r.t_history),
    "reaction": lambda r, dominio: len(r.reaction_labels),
    "frequency": lambda r, dominio: len(r.omega),
    "mode": lambda r, dominio: len(r.frequencies_rad),
    "end": lambda r, dominio: 2,
}


def _dataclasses_alcanzadas(obj, vistas=None) -> set:
    """Las clases de las dataclasses que cuelgan de ``obj`` (sin los opacos)."""
    vistas = set() if vistas is None else vistas
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        vistas.add(type(obj))
        opacos = getattr(type(obj), "NONFINITE_OPAQUE", {})
        for f in dataclasses.fields(obj):
            if f.name not in opacos:
                _dataclasses_alcanzadas(getattr(obj, f.name), vistas)
    elif isinstance(obj, dict):
        for v in obj.values():
            _dataclasses_alcanzadas(v, vistas)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _dataclasses_alcanzadas(v, vistas)
    return vistas


@pytest.mark.parametrize("etapa", [False, True], ids=["raiz", "etapa"])
@pytest.mark.parametrize("nombre", sorted(TABLA))
def test_el_modelo_del_cableado_termina_con_resultado_finito(nombre, etapa, tmp_path):
    """Sin envenenar, el modelo de cada solver termina: lo que detiene las
    pruebas de abajo es el ``inf`` inyectado. En sus resultados reales, cada
    eje declarado tiene la longitud de su fuente, cada campo con convención es
    un arreglo, y lo que declara cada dataclass alcanzada nombra sus campos."""
    ruta = tmp_path / "m.yaml"
    ruta.write_text(_modelo(nombre, etapa), encoding="utf-8")
    modelo = solidum.load_yaml(ruta)
    resultado = modelo.solve()
    for r in getattr(resultado, "results", (resultado,)):
        assert nonfinite_places(r) == []
        for campo, ejes in getattr(type(r), "NONFINITE_AXES", {}).items():
            valor = getattr(r, campo)
            for arreglo in (valor.values() if isinstance(valor, dict) else (valor,)):
                if isinstance(arreglo, np.ndarray):
                    esperado = tuple(LONGITUD_DEL_EJE[e](r, modelo.domain) for e in ejes)
                    assert arreglo.shape == esperado, (type(r).__name__, campo, ejes)
        for campo in getattr(type(r), "NONFINITE_CONVENTIONS", {}):
            assert isinstance(getattr(r, campo), (np.ndarray, type(None))), campo
        for cls in _dataclasses_alcanzadas(r):
            _comprobar_declaraciones(cls)


def test_el_retorno_de_la_perturbacion_estatica_pasa_por_la_comprobacion(tmp_path,
                                                                         monkeypatch):
    """La perturbación estática (un ``LinearSolver`` sobre una etapa no
    lineal) devuelve su resultado por un camino propio de ``run``; el
    envenenamiento de ``solve`` no lo alcanza (revisión del diff del paso
    6a-i, W2; testigo del revisor)."""
    import solidum.math.solvers.perturbation as perturbacion
    original = perturbacion.linear_perturbation
    llamadas = []

    def envenenada(*args, **kwargs):
        r = original(*args, **kwargs)
        llamadas.append(r.perturbation)
        U = r.U.copy()
        U[0] = np.inf
        return dataclasses.replace(r, U=U)
    monkeypatch.setattr(perturbacion, "linear_perturbation", envenenada)
    ruta = tmp_path / "m.yaml"
    ruta.write_text(MECANICO + textwrap.dedent("""\
        stages:
          - name: base
            loads:
              point_loads: [{node_id: 6, uy: -1.0}]
            solver: {type: NonlinearSolver, num_steps: 2}
          - name: pert
            loads:
              point_loads: [{node_id: 6, ux: 1.0}]
            solver: {type: LinearSolver}
        """) + SALIDA, encoding="utf-8")
    with pytest.raises(NonFiniteResultError) as info:
        solidum.run_yaml(ruta)
    assert llamadas == [True]
    assert "stages[1] ('pert')" in str(info.value)


@pytest.mark.parametrize("etapa", [False, True], ids=["raiz", "etapa"])
@pytest.mark.parametrize("nombre", sorted(TABLA))
def test_un_resultado_no_finito_detiene_el_analisis(nombre, etapa, tmp_path, envenenar):
    """Por el API y por el comando: la marca de análisis detenido, el código
    3 y, en una etapa, la etapa delante."""
    from solidum.__main__ import main
    ruta = tmp_path / "m.yaml"
    ruta.write_text(_modelo(nombre, etapa), encoding="utf-8")
    envenenar(nombre)
    with pytest.raises(NonFiniteResultError) as info:
        solidum.run_yaml(ruta)
    texto = str(info.value)
    assert "no son números finitos" in texto and "1,8e308" in texto
    assert info.value.result is not None
    assert ("stages[0] ('unica')" in texto) is etapa
    assert main([str(ruta)]) == 3


# --- Convenciones acotadas (Z5) ------------------------------------------------

def _modal(f_hz, periods, eigenvalues):
    f_hz = np.asarray(f_hz, dtype=float)
    return ModalResult(frequencies_rad=2 * np.pi * f_hz, frequencies_hz=f_hz,
                       periods=np.asarray(periods, dtype=float), modes=np.zeros((4, f_hz.size)),
                       n_modes=f_hz.size,
                       eigenvalues=None if eigenvalues is None else np.asarray(eigenvalues))


def test_el_periodo_infinito_de_un_modo_de_cuerpo_rigido_es_una_convencion():
    assert nonfinite_places(_modal([0.0, 2.0], [np.inf, 0.5], [0.0, 158.0])) == []


def test_un_periodo_infinito_con_frecuencia_no_nula_no_es_una_convencion():
    (lugar,) = nonfinite_places(_modal([1.0, 2.0], [np.inf, 0.5], [39.5, 158.0]))
    assert lugar[0] == "periods" and lugar[1] == 1 and "modo 1" in lugar[3]


def test_la_frecuencia_nan_de_un_modo_inestable_es_una_convencion():
    r = _modal([np.nan, 2.0], [np.nan, 0.5], [-3.0, 158.0])
    assert nonfinite_places(r) == []


def test_una_frecuencia_nan_con_autovalor_no_negativo_no_es_una_convencion():
    r = _modal([np.nan, 2.0], [np.nan, 0.5], [3.0, 158.0])
    assert {p[0] for p in nonfinite_places(r)} == {"frequencies_rad", "frequencies_hz",
                                                   "periods"}
    sin_autovalores = _modal([np.nan, 2.0], [np.nan, 0.5], None)
    assert {p[0] for p in nonfinite_places(sin_autovalores)} == {
        "frequencies_rad", "frequencies_hz", "periods"}


def test_un_periodo_infinito_de_un_modo_inestable_no_es_una_convencion():
    """Inestable: el periodo es NaN, no infinito."""
    (lugar,) = nonfinite_places(_modal([np.nan, 2.0], [np.inf, 0.5], [-3.0, 158.0]))
    assert lugar[0] == "periods"


# --- La resonancia exacta del armónico (revisión del diff del paso 6a-i, W1) --
# Decisión del usuario del 2026-12-25: el barrido sigue, la ω en que Z(ω) es
# singular queda NaN (convención acotada a esa columna) y Solidum avisa.

#: Barra con k = EA/L = 4 y m = 1 en el nudo 2, sin amortiguamiento: ω_n = 2
#: rad/s exacto; el barrido 1, 2, 3 rad/s pasa por ella.
RESONANCIA = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 4.0, density: 0.0}
elements:
  - {id: 1, type: Truss2D, material: 1, A: 1.0, nodes: [1, 2]}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
nodal_masses:
  - {node_id: 2, ux: 1.0}
point_loads:
  - {node_id: 2, ux: 1.0}
solver: {type: HarmonicSolver, omega_min: 1.0, omega_max: 3.0, n_omega: 3}
"""


def test_la_resonancia_exacta_sin_amortiguamiento_deja_esa_frecuencia_sin_valor(tmp_path,
                                                                                 caplog):
    """El análisis termina (código 0); las otras frecuencias son la solución
    exacta û = F/(k − ω²m), y la singular queda NaN, marcada y avisada."""
    import logging
    from solidum.__main__ import main
    ruta = tmp_path / "m.yaml"
    ruta.write_text(RESONANCIA, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="solidum"):
        r = solidum.run_yaml(ruta)
    assert "ω = 2 rad/s coincide con una frecuencia natural" in caplog.text
    assert r.singular_mask.tolist() == [False, True, False]
    assert r.singular_omega.tolist() == [2.0]
    ux2 = 2  # nudo 2, ux
    np.testing.assert_allclose(r.u_complex[ux2, [0, 2]], [1.0 / 3.0, -0.2], rtol=1e-12)
    assert np.isnan(r.u_complex[ux2, 1])
    assert np.isfinite(r.u_complex[:, [0, 2]]).all() and np.isfinite(r.R_complex[:, [0, 2]]).all()
    assert main([str(ruta)]) == 0


def _armonico(u_complex, singular_mask):
    u = np.asarray(u_complex, dtype=complex)
    return results_module.HarmonicResult(omega=np.array([1.0, 2.0, 3.0]), u_complex=u,
                                         F_complex=np.ones(u.shape[0], dtype=complex),
                                         singular_mask=singular_mask)


def test_un_nan_fuera_de_las_frecuencias_singulares_no_es_una_convencion(monkeypatch):
    nan = complex(np.nan, np.nan)
    singular = np.array([False, True, False])
    lugares = nonfinite_places(_armonico([[1.0, nan, 1.0], [nan, nan, 1.0]], singular))
    assert [(p[0], p[1]) for p in lugares] == [("u_complex", 1)]
    infinito = nonfinite_places(_armonico([[1.0, complex(np.inf, 0.0), 1.0]], singular))
    assert [(p[0], p[1]) for p in infinito] == [("u_complex", 1)]
    sin_marca = nonfinite_places(_armonico([[1.0, nan, 1.0]], None))
    assert [(p[0], p[1]) for p in sin_marca] == [("u_complex", 1)]

    import solidum.core.nonfinite as nf

    def prohibido(*args, **kwargs):
        raise AssertionError("recorrido detallado")
    monkeypatch.setattr(nf, "_Walk", prohibido)
    assert nonfinite_places(_armonico([[1.0, nan, 1.0], [0.0, nan, 2.0]], singular)) == []


def test_el_aviso_de_la_resonancia_nombra_las_frecuencias(caplog):
    import logging
    from solidum.math.solvers.harmonic import _warn_singular
    with caplog.at_level(logging.WARNING, logger="solidum"):
        _warn_singular(np.array([2.0, 5.5]))
        _warn_singular(np.arange(1.0, 11.0))
    primero, segundo = (r.getMessage() for r in caplog.records)
    assert "ω = 2, 5.5 rad/s coinciden con frecuencias naturales" in primero
    assert "ω = 1, 2, 3, 4, 5, 6, 7, 8 rad/s y 2 más coinciden" in segundo
    assert "amortiguamiento" in primero and "añad" not in primero.lower()


@pytest.mark.parametrize("rayleigh", ["", ", rayleigh: {alpha: 0.1, beta: 0.01}"],
                         ids=["sin_amortiguamiento", "rayleigh"])
def test_un_mecanismo_sin_masa_detiene_el_armonico_y_no_es_una_resonancia(rayleigh, tmp_path):
    """El uy del nudo 2 sin apoyo, sin rigidez y sin masa: Z(ω) es singular en
    toda ω (Kφ = Mφ = 0). Es el error de modelo del modal y del transitorio,
    no una resonancia (revisión de seguimiento de 6a-i, V2; verificación
    teórica del 2026-12-25)."""
    from solidum.__main__ import main
    from solidum.math.solvers.diagnostics import MasslessDofsError
    texto = (RESONANCIA.replace("  - {node_id: 2, uy: 0.0}\n", "")
             .replace("n_omega: 3}", f"n_omega: 3{rayleigh}}}"))
    ruta = tmp_path / "m.yaml"
    ruta.write_text(texto, encoding="utf-8")
    with pytest.raises(MasslessDofsError, match="HarmonicSolver: los grados de libertad sin masa "
                                                "forman un mecanismo") as info:
        solidum.run_yaml(ruta)
    assert "nodo 2 (uy)" in str(info.value)
    assert main([str(ruta)]) == 3


def test_el_mecanismo_es_el_nucleo_comun_de_k_y_m_no_el_bloque_sin_masa():
    """Con una tangente indefinida, K₀₀ = 0 no es un mecanismo si el haz (K, M)
    es regular; y un núcleo común de K y M sin grados de libertad sin masa sí
    lo es (casos calculados por el teórico, 2026-12-25)."""
    import scipy.sparse as sp
    from solidum.math.solvers.diagnostics import MasslessDofsError
    from solidum.math.solvers.harmonic import _reject_mechanism
    regular = (sp.csr_matrix([[0.0, 40.0], [40.0, 0.0]]), sp.csr_matrix(np.diag([0.0, 2.5])))
    _reject_mechanism(*regular, np.arange(2), None)
    comun = (sp.csr_matrix(250.0 * np.ones((2, 2))), sp.csr_matrix(3.0 * np.ones((2, 2))))
    with pytest.raises(MasslessDofsError):
        _reject_mechanism(*comun, np.arange(2), None)


# --- Contrato de las clases de resultado (Z5) ---------------------------------

def _clases_de_resultado():
    clases = [c for c in vars(results_module).values()
              if isinstance(c, type) and dataclasses.is_dataclass(c)
              and c.__module__ == results_module.__name__]
    return [*clases, ElementForces]


@pytest.mark.parametrize("cls", _clases_de_resultado(), ids=lambda c: c.__name__)
def test_lo_que_declara_cada_clase_de_resultado_nombra_campos_que_existen(cls):
    _comprobar_declaraciones(cls)


def _comprobar_declaraciones(cls):
    campos = {f.name for f in dataclasses.fields(cls)}
    for atributo in ("NONFINITE_CONVENTIONS", "NONFINITE_OPAQUE", "NONFINITE_AXES"):
        declarados = set(getattr(cls, atributo, {}))
        assert declarados <= campos, (cls.__name__, atributo, declarados - campos)
        assert atributo not in campos, f"{cls.__name__}.{atributo} no debe ser un campo"
    for ejes in getattr(cls, "NONFINITE_AXES", {}).values():
        assert set(ejes) <= {"dof", "time", "mode", "frequency", "reaction", "end"}
    for razon in getattr(cls, "NONFINITE_OPAQUE", {}).values():
        assert isinstance(razon, str) and razon


def _solve_result(**campos):
    base = dict(U=np.zeros(3), F_applied=np.zeros(3), R=np.zeros(3))
    return SolveResult(**{**base, **campos})


def test_un_tipo_que_no_se_sabe_recorrer_es_un_error_de_programacion():
    """Ni dataclass, ni mapa, ni lista, ni arreglo, ni escalar, ni
    ``FINITE_FIELDS``: clase C (``TypeError``), sin la marca."""
    with pytest.raises(TypeError, match="FINITE_FIELDS") as info:
        nonfinite_places(_solve_result(equivalent_loads={1: object()}))
    assert not isinstance(info.value, NonFiniteResultError)


def test_los_numeros_de_un_tipo_con_finite_fields_se_comprueban():
    muestras = LineLoadSamples([0.0, 1.0], [[0.0, 1.0], [np.inf, 1.0]])
    (lugar,) = nonfinite_places(_solve_result(line_load_samples={7: muestras}))
    assert lugar[0] == "line_load_samples"
    assert lugar[3] == "line_load_samples[7].values, la posición (1, 0)"


def _clases_con_finite_fields() -> list:
    """Las clases del programa principal y de los módulos de usuario que
    declaran ``FINITE_FIELDS`` (todos los módulos importados)."""
    import importlib
    import pkgutil
    import sys
    import solidum as paquete
    from solidum.user import available_user_modules
    for m in available_user_modules():
        load_user_module(m)
    for info in pkgutil.walk_packages(paquete.__path__, "solidum."):
        try:
            importlib.import_module(info.name)
        except ImportError:      # dependencia opcional ausente (Gmsh en el CI)
            continue
    clases = {c for nombre, mod in list(sys.modules.items())
              if nombre == "solidum" or nombre.startswith("solidum.")
              for c in vars(mod).values()
              # También las que lo heredan: una subclase que añade un
              # atributo con números y no lo declara escaparía (V7b).
              if isinstance(c, type) and getattr(c, "FINITE_FIELDS", None) is not None}
    return sorted(clases, key=lambda c: c.__qualname__)


def test_un_tipo_con_finite_fields_nombra_todos_sus_atributos():
    """Entre ``FINITE_FIELDS`` y ``FINITE_FIELDS_SKIPPED`` (con su razón),
    todos sus ``__slots__``: un atributo nuevo con números no queda sin
    comprobar en silencio (revisión del diff del paso 6a-i, W6). Por eso un
    tipo con ``FINITE_FIELDS`` tiene ``__slots__`` (atributos cerrados)."""
    clases = _clases_con_finite_fields()
    assert {c.__name__ for c in clases} >= {"LineLoadSamples", "FollowerLoad",
                                            "FollowerPressure"}
    for cls in clases:
        slots = {n for k in cls.__mro__ for n in vars(k).get("__slots__", ())}
        assert "__dict__" not in slots and all("__slots__" in vars(k) for k in cls.__mro__[:-1]), (
            f"{cls.__name__} declara FINITE_FIELDS sin __slots__")
        omitidos = getattr(cls, "FINITE_FIELDS_SKIPPED", {})
        assert all(isinstance(r, str) and r for r in omitidos.values())
        assert slots - {"__weakref__"} == set(cls.FINITE_FIELDS) | set(omitidos), cls.__name__


def test_lo_opaco_no_se_recorre():
    base = _solve_result(R=np.array([np.inf, 0.0, 0.0]))
    assert nonfinite_places(_solve_result(perturbation_base=base)) == []


def test_el_lugar_de_las_fuerzas_de_un_elemento_es_su_extremo():
    fuerzas = ElementForces(kind="truss", components={"N": np.array([1.0, np.nan])})
    (lugar,) = nonfinite_places(_solve_result(element_forces={4: fuerzas}))
    assert lugar[0] == "element_forces"
    assert lugar[3] == "element_forces[4].components.N, el extremo j"


def test_una_linea_por_campo_del_resultado_y_un_objeto_compartido_una_vez():
    """Veinte elementos con fuerzas no finitas son una magnitud, no veinte;
    ``F_applied`` y ``applied_forces`` son el mismo arreglo (revisión del diff
    del paso 6a-i, W4)."""
    fuerzas = {e: ElementForces(kind="truss", components={"N": np.array([np.nan, np.nan])})
               for e in range(1, 21)}
    carga = np.array([0.0, np.inf, 0.0])
    r = _solve_result(F_applied=carga, element_forces=fuerzas)
    assert r.applied_forces is r.F_applied
    lugares = nonfinite_places(r)
    assert [x[:3] for x in lugares] == [("F_applied", 1, 3), ("element_forces", 40, 40)]
    assert lugares[1][3] == "element_forces[1].components.N, el extremo i"


def test_el_primero_es_el_del_primer_instante():
    """Con un eje de tiempo, «el primero» es el del primer instante, no el
    primero en memoria (revisión del diff del paso 6a-i, W5)."""
    u = np.zeros((40, 11))
    u[37, 5:] = np.inf               # desde t = 0.5 en el grado de libertad 37
    u[2, 9:] = np.inf                # desde t = 0.9 en el 2
    t = np.linspace(0.0, 1.0, 11)
    r = TransientResult(t_history=t, u_history=u, udot_history=np.zeros_like(u),
                        uddot_history=np.zeros_like(u), n_steps=10)
    (lugar,) = nonfinite_places(r)
    assert lugar[3] == "el grado de libertad 37; t = 0.5"


def test_el_error_lleva_el_resultado_y_sobrevive_a_pickle():
    """``exc.result`` (W7) y ``pickle`` (W10, para un ``ProcessPoolExecutor``)."""
    import pickle
    from solidum.core.nonfinite import raise_if_nonfinite
    r = _solve_result(R=np.array([np.inf, 0.0, 0.0]))
    with pytest.raises(NonFiniteResultError) as info:
        raise_if_nonfinite(r)
    assert info.value.result is r
    info.value.located("stages[0] ('a')")
    copia = pickle.loads(pickle.dumps(info.value))
    assert str(copia) == str(info.value) and copia.places == info.value.places


def test_una_convencion_sobre_un_arreglo_de_objetos_no_esconde_un_valor_no_finito():
    """La pasada rápida no salta un campo con convención que es un arreglo de
    objetos: lo deja al recorrido detallado (revisión de seguimiento de
    6a-i, V7a)."""
    periodos = np.array([0.5, np.inf], dtype=object)
    r = _modal([1.0, 2.0], [0.5, 0.25], [39.5, 158.0])
    r = dataclasses.replace(r, periods=periodos)
    assert nonfinite_places(r) != []


def test_las_convenciones_se_resuelven_en_la_pasada_rapida(monkeypatch):
    """Un resultado con una convención (un modo de cuerpo rígido) no recorre
    el detallado (revisión del diff del paso 6a-i, W9)."""
    import solidum.core.nonfinite as nf

    def prohibido(*args, **kwargs):
        raise AssertionError("recorrido detallado")
    monkeypatch.setattr(nf, "_Walk", prohibido)
    assert nonfinite_places(_modal([0.0, 2.0], [np.inf, 0.5], [0.0, 158.0])) == []


# --- El filtro por la suma (Z11) ----------------------------------------------

@pytest.mark.parametrize("valores", [
    [np.inf, -np.inf, 0.0],                  # la suma es NaN
    [1.0, np.nan],
    [0.0, complex(0.0, np.nan)],
    [complex(np.inf, 0.0), complex(-np.inf, 0.0)],
], ids=["inf_menos_inf", "nan", "complejo_nan", "complejo_inf"])
def test_el_filtro_por_la_suma_no_deja_pasar_un_valor_no_finito(valores):
    (lugar,) = nonfinite_places(_solve_result(R=np.array(valores)))
    assert lugar[0] == "R"


def test_la_pasada_rapida_ve_un_valor_no_finito_en_un_arreglo_grande_y_en_uno_de_objetos():
    """Los arreglos grandes se suman uno a uno y los de objetos se recorren
    (la pasada rápida); un mapa con valores de varios tipos se agrupa."""
    grande = np.zeros(1000)
    grande[777] = np.inf
    (lugar,) = nonfinite_places(_solve_result(R=grande))
    assert lugar[:3] == ("R", 1, 1000)
    objetos = np.empty(2, dtype=object)
    objetos[0], objetos[1] = np.zeros(3), np.array([np.nan])
    (lugar,) = nonfinite_places(_solve_result(equivalent_loads={1: objetos}))
    assert lugar[0] == "equivalent_loads"
    assert lugar[3] == "equivalent_loads[1][1], la posición 0"
    mezcla = {"a": "texto", "b": 3, "c": np.array([1.0, np.nan]), "d": 2.5}
    (lugar,) = nonfinite_places(_solve_result(equivalent_loads={2: mezcla}))
    assert lugar[3] == "equivalent_loads[2].c, la posición 1"


def test_un_arreglo_pequeno_de_texto_no_esconde_un_valor_no_finito():
    """Un tramo de arreglos pequeños que no se une en un arreglo numérico se
    separa por tipo de dato (revisión del diff del paso 6a-i, W8)."""
    valores = {1: np.array(["a", "b"]), 2: np.array([0.0, 1.0]), 3: np.array([np.inf])}
    (lugar,) = nonfinite_places(_solve_result(equivalent_loads=valores))
    assert lugar[3] == "equivalent_loads[3], la posición 0"


def test_valores_finitos_cuya_suma_desborda_no_son_un_problema():
    """La suma de valores grandes finitos desborda: no es un valor no finito
    del resultado (se busca valor a valor)."""
    assert nonfinite_places(_solve_result(R=np.array([1e308, 1e308, 1e308]))) == []


def test_el_texto_dice_la_magnitud_el_lugar_y_la_causa():
    class _Nodo:
        def __init__(self, nid, dofs):
            self.id, self.dofs = nid, dofs

    class _Dominio:
        nodes = {1: _Nodo(1, {"ux": 0, "uy": 1}), 2: _Nodo(2, {"ux": 2})}

    with pytest.raises(NonFiniteResultError) as info:
        from solidum.core.nonfinite import raise_if_nonfinite
        raise_if_nonfinite(_solve_result(R=np.array([0.0, np.inf, np.nan])), _Dominio())
    texto = str(info.value)
    assert "R: 2 de 3 valores; el primero, en el nodo 1, uy." in texto
    assert texto.endswith("los parámetros de los materiales.")
    assert info.value.located("stages[1] ('b')") is info.value
    assert str(info.value).startswith("stages[1] ('b'): el resultado tiene valores")
