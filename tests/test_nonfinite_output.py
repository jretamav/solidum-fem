"""Salida finita (ADR 0049, punto 12; deuda 37; paso 6a-ii).

Lo que se escribe es un número que aplica o «no aplica / desconocido» (``NaN``
en el VTK, celda vacía en los CSV). Lo que no aplica lo declara quien lo
produce, fuera de banda (``Column`` del exportador, ``PointStrains.zz_known``,
las fuerzas desconocidas del escritor); un valor no finito donde aplica
detiene el análisis con la marca (código 3) y no se escribe nada de ese paso.
Aquí:

- la demostración (una placa con una tracción de 1e308): código 3 por el
  comando, la excepción por el API con salida, sin salida termina; también con
  la salida de texto (antes, ``OverflowError`` y código 1) y con historia;
- el paso transaccional: lo que se escribió hasta el último paso completo, el
  ``.pvd``, el ``_final.vtu`` como copia del último paso, la historia
  truncada cuando el VTK final del último paso falla, la rama que falla sin
  tocar el cierre de la línea principal (revisión del plan del paso 6a-ii,
  Y1–Y3, Y6);
- lo que aplica en cada campo escrito, frente a un oráculo derivado de la
  clasificación de cada elemento, no de la implementación (Y7); todo campo
  escrito pasa por la comprobación (Y8);
- los falsos positivos de cada clase de relleno (código 0) y la ε_zz: cero en
  deformación plana con cualquier material (decisión del usuario del
  2026-12-25), desconocida en esfuerzo plano con un material que no la da, y
  un material la da en todos sus puntos o en ninguno.

El testigo medido del barrido de mutaciones (el flujo térmico de 1e308) está
en ``tests/test_yaml_mutations.py`` (``NONFINITE_OUTPUT_WITNESSES``).
"""
from __future__ import annotations

import pickle
import textwrap
import warnings
from pathlib import Path

import meshio
import numpy as np
import pytest

import solidum
from solidum.core.element import defines_element_forces
from solidum.core.errors import AnalysisStoppedError
from solidum.core.material import Material, out_of_plane_strain_values
from solidum.core.nonfinite import (
    NonFiniteError,
    NonFiniteOutputError,
    NonFiniteResultError,
    written_places,
)
from solidum.core.point_quantity import JUMP, has_solid_point_output, point_quantity
from solidum.registry import MaterialRegistry
from solidum.utils import output_writer as ow
from solidum.utils import vtk_exporter as vx

ROOT = Path(__file__).resolve().parents[1]

PLACA = """\
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
mesh_element: Quad4
mesh_thickness: 0.1
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 4, n: 8}, y: {length: 2, n: 4}}
    groups:
      izq: "near(x, 0)"
      der: "near(x, 4)"
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
tractions_by_group:
  der: {t: [1.0e308, 0.0]}
"""

#: Tres pasos no lineales de una placa con una carga ordinaria.
TRES_PASOS = """\
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
mesh_element: Quad4
mesh_thickness: 0.1
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 2, n: 2}, y: {length: 1, n: 1}}
    groups:
      izq: "near(x, 0)"
      der: "near(x, 2)"
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
tractions_by_group:
  der: {t: [1.0, 0.0]}
solver: {type: NonlinearSolver, num_steps: 3}
"""

HISTORIA = """\
  history:
    columns:
      - {name: u_der, displacement: {group: der, dof: ux}}
"""


def _escribir(tmp_path: Path, texto: str, salida: str) -> Path:
    path = tmp_path / "m.yaml"
    path.write_text(texto + "output:\n  file_name: m\n  log_level: ERROR\n" + salida,
                    encoding="utf-8")
    return path


def _main(path: Path, capsys=None, avisos_son_error: bool = True):
    """``python -m solidum`` en el proceso. Los avisos de NumPy son error:
    la salida hace su aritmética sin ellos y el desbordamiento lo informa la
    comprobación."""
    from solidum.__main__ import main
    with warnings.catch_warnings():
        if avisos_son_error:
            warnings.simplefilter("error", RuntimeWarning)
        code = main([str(path)])
    return code, (capsys.readouterr() if capsys is not None else None)


# --- La demostración -----------------------------------------------------------

def test_la_placa_con_una_traccion_enorme_detiene_el_analisis_sin_escribir(tmp_path, capsys):
    """Antes: código 0, «Análisis completado», tres RuntimeWarning y
    ``Sigma_XX`` y ``Von_Mises`` infinitos en los 45 nodos y las 32 celdas.
    Ahora: código 3, el campo y el lugar, ningún aviso de NumPy (la prueba los
    convierte en error) y ningún VTK."""
    path = _escribir(tmp_path, PLACA, "")
    code, out = _main(path, capsys)
    assert code == 3
    texto = out.out + out.err
    assert "Sigma_XX en m_final.vtu: 32 de 32 valores; el primero, en el elemento" in texto
    assert "Von_Mises_nodal en m_final.vtu: 45 de 45 valores" in texto
    assert "no se escriben" in texto
    assert not list(tmp_path.glob("m*.vtu"))


def test_por_el_api_la_salida_no_finita_es_la_marca_y_no_el_error_del_resultado(tmp_path):
    """Hermanas bajo una base común (Y10): ``exc.result`` es el resultado sólo
    en la del resultado. Sin salida, el análisis termina: su resultado es
    finito."""
    path = _escribir(tmp_path, PLACA, "")
    with pytest.raises(NonFiniteOutputError) as info:
        solidum.run_yaml(path, write_output=True)
    assert isinstance(info.value, AnalysisStoppedError)
    assert isinstance(info.value, NonFiniteError)
    assert not isinstance(info.value, NonFiniteResultError)
    result = solidum.run_yaml(path, write_output=False)
    assert np.isfinite(result.U).all()


def test_la_salida_de_texto_con_un_desbordamiento_no_sale_con_traza(tmp_path, capsys):
    """Y2: ``von_mises`` con los ``float`` de Python daba ``OverflowError``,
    traza y código 1 antes de comprobar nada."""
    path = _escribir(tmp_path, PLACA, "  text_export: {export: true, elements: all}\n")
    code, out = _main(path, capsys)
    assert code == 3
    assert "Von_Mises en m_text_export.txt" in out.out + out.err
    assert not (tmp_path / "m_text_export.txt").exists()


def test_con_historia_no_queda_la_fila_del_paso_que_no_se_pudo_escribir(tmp_path, capsys):
    """Y1: con la frecuencia por omisión el VTK del último paso se calcula al
    cerrar; si no se puede escribir, su fila de la historia se retira."""
    path = _escribir(tmp_path, PLACA, HISTORIA)
    code, out = _main(path, capsys)
    assert code == 3
    filas = (tmp_path / "m_historia.csv").read_text(encoding="utf-8").splitlines()
    assert filas == [filas[0]] and filas[0].startswith("step")
    assert "No se escribió ningún resultado" in out.out + out.err


# --- El paso transaccional ----------------------------------------------------

@pytest.fixture
def veneno(monkeypatch):
    """Un ``inf`` en ``Sigma_XX`` de la primera celda que aplica en las
    construcciones del VTK por celda que se pidan (``veneno.cuando(k)``: la
    k-ésima, desde 1), sin tocar el cálculo."""
    original = vx.VtkExporter._build

    class Veneno:
        llamadas = 0
        en: set = set()
        rama = False

        def cuando(self, *k):
            """Envenena la k-ésima construcción desde ahora (el contador se
            reinicia)."""
            self.en = set(k)
            Veneno.llamadas = 0

    v = Veneno()

    def build(self, *a, **k):
        data = original(self, *a, **k)
        Veneno.llamadas += 1
        if Veneno.llamadas in v.en:
            col = data.cell_data["Sigma_XX"][0]
            k0 = int(np.flatnonzero(col.applies)[0])
            col.values[k0] = np.inf
        return data

    monkeypatch.setattr(vx.VtkExporter, "_build", build)
    return v


def test_un_paso_que_no_se_puede_escribir_deja_lo_escrito_hasta_el_anterior(tmp_path, capsys,
                                                                          veneno):
    """La prueba del revisor (Z2): tres pasos con VTK en cada uno y la salida
    del paso 2 envenenada. Código 3; la nota dice el paso 1; el ``.pvd`` tiene
    una entrada; ``_final.vtu`` es el del paso 1 byte a byte; sin «[ERROR]»."""
    path = _escribir(tmp_path, TRES_PASOS,
                     "  results: {frequency: all_steps}\n" + HISTORIA)
    veneno.cuando(2)
    code, out = _main(path, capsys)
    texto = out.out + out.err
    assert code == 3
    assert "Los resultados del paso 2 (factor" in texto
    assert "escritos hasta el paso 1 (factor" in texto
    assert "[ERROR]" not in texto
    pvd = (tmp_path / "m.pvd").read_text(encoding="utf-8")
    assert pvd.count("<DataSet") == 1 and "m_0001.vtu" in pvd
    assert not (tmp_path / "m_0002.vtu").exists()
    assert (tmp_path / "m_final.vtu").read_bytes() == (tmp_path / "m_0001.vtu").read_bytes()
    filas = (tmp_path / "m_historia.csv").read_text(encoding="utf-8").splitlines()
    assert [f.split(",")[0] for f in filas[1:]] == ["1"]


def test_si_el_vtk_final_falla_se_retira_la_fila_del_ultimo_paso(tmp_path, capsys, veneno):
    """Y1 con varios pasos: la frecuencia por omisión calcula el VTK sólo al
    cerrar; envenenado, el último paso se retira de la historia y la nota dice
    el penúltimo. Sin VTK de ese paso no queda ``_final.vtu``, ni uno de una
    corrida anterior (Y6)."""
    path = _escribir(tmp_path, TRES_PASOS, HISTORIA)
    (tmp_path / "m_final.vtu").write_text("de otra corrida", encoding="utf-8")
    veneno.cuando(1)                       # el único VTK: el final
    code, out = _main(path, capsys)
    assert code == 3
    filas = (tmp_path / "m_historia.csv").read_text(encoding="utf-8").splitlines()
    assert [f.split(",")[0] for f in filas[1:]] == ["1", "2"]
    assert "escritos hasta el paso 2 (factor" in out.out + out.err
    assert not (tmp_path / "m_final.vtu").exists()


def test_el_escritor_no_admite_mas_pasos_tras_un_fallo(tmp_path):
    """Y9: tras un fallo de la salida, otro paso (un solver que capturara el
    error y siguiera) relanza el mismo error y no escribe nada más."""
    path = _escribir(tmp_path, TRES_PASOS, "  results: {frequency: all_steps}\n")
    model = solidum.load_yaml(path)
    w = ow.OutputWriter(model.domain, model.assembler, model.parser.output_config, path,
                        model.parser.get_external_forces(), follower_mode=None)
    U = np.zeros(model.domain.total_dofs)
    malo = U.copy()
    malo[-1] = np.inf
    with pytest.raises(NonFiniteOutputError) as info:
        w.step(1, malo, 1 / 3)
    with pytest.raises(NonFiniteOutputError) as again:
        w.step(2, U, 2 / 3)
    assert again.value is info.value
    assert w.n_steps == 0 and not list(tmp_path.glob("m_*.vtu"))


def test_la_salida_de_una_rama_que_falla_no_cambia_el_cierre_de_la_linea_principal(
        tmp_path, capsys, monkeypatch):
    """Y3: el error de la salida de una rama llega también a la línea
    principal, que no falló: escribe su ``_final.vtu`` y su nota de siempre."""
    texto = (ROOT / "tests/data/barrido_paso4/etapas_estatica_perturbacion_modal.yaml"
             ).read_text(encoding="utf-8")
    texto = texto.replace("output: {file_name: m, log_level: ERROR}", "")
    path = _escribir(tmp_path, texto, "")
    import sys
    original = vx.VtkExporter._build

    def de_una_rama() -> bool:
        frame = sys._getframe(1)
        while frame is not None:
            writer = frame.f_locals.get("self")
            if isinstance(writer, ow.OutputWriter):
                return bool(writer.branch)
            frame = frame.f_back
        return False

    def build(self, *a, **k):
        data = original(self, *a, **k)
        if de_una_rama():
            data.point_data["Displacements"].values[0, 0] = np.inf
        return data

    monkeypatch.setattr(vx.VtkExporter, "_build", build)
    from solidum.__main__ import main
    code = main([str(path)])
    salida = capsys.readouterr()
    texto = salida.out + salida.err
    assert code == 3
    assert "Displacements en m_" in texto
    assert (tmp_path / "m_final.vtu").exists()
    assert "Resultados escritos hasta el último paso convergido" in texto


@pytest.mark.filterwarnings("ignore::RuntimeWarning")   # el del lector, al sumar las cargas
def test_un_pre_proceso_con_cargas_que_desbordan_detiene_antes_de_calcular(tmp_path, capsys):
    """Dos cargas de 1e308 en el mismo nodo: el modelo sin deformar tiene una
    fuerza infinita (Y13: su propio encabezado)."""
    texto = PLACA.replace("tractions_by_group:\n  der: {t: [1.0e308, 0.0]}\n",
                          "point_loads:\n  - {node_id: 45, ux: 1.0e308}\n"
                          "  - {node_id: 45, ux: 1.0e308}\n")
    path = _escribir(tmp_path, texto, "  pre_process: {export: true}\n")
    # El aviso de NumPy aquí es del lector, al sumar las dos cargas.
    code, out = _main(path, capsys, avisos_son_error=False)
    assert code == 3
    assert "Los campos del modelo sin deformar (pre-proceso) tienen valores" in out.out + out.err
    assert not (tmp_path / "m_pre_proceso.vtu").exists()


def test_el_error_de_la_salida_sobrevive_a_pickle():
    err = NonFiniteOutputError([("Sigma_XX en m.vtu", 2, 4, "el elemento 1")],
                               "los resultados del paso 3 (factor 0.5)")
    copia = pickle.loads(pickle.dumps(err))
    assert type(copia) is NonFiniteOutputError and str(copia) == str(err)
    assert copia.what == err.what and copia.places == err.places


# --- Lo que aplica: un oráculo independiente (Y7) ------------------------------

MIXTO_SOLIDOS = """\
materials:
  - {id: 1, type: IsotropicDamage2D, E: 3.0e4, nu: 0.2, hypothesis: plane_stress,
     kappa_0: 1.0e-4, alpha: 100.0}
  - {id: 2, type: Elastic2D, E: 1000.0, nu: 0.0, hypothesis: plane_strain}
interface_materials:
  - {id: 1, type: ContactPenalty, K_n: 1.0e5}
mesh_element: Quad4
mesh:
  structured:
    blocks:
      - {name: abajo, material: 1, x: {length: 2, n: 2}, y: {length: 1, n: 1}}
      - {name: arriba, material: 2, origin: [0, 1.1], x: {length: 2, n: 2}, y: {length: 1, n: 1}}
interfaces:
  - {name: junta, pair: [abajo.ymax, arriba.ymin], material: 1}
boundary_conditions_by_group:
  abajo.ymin: {ux: 0.0, uy: 0.0}
  arriba.ymax: {ux: 0.0, uy: -0.2}
solver: {type: NonlinearSolver, num_steps: 2}
"""


def _modelo_mixto_de_lineas() -> str:
    from test_yaml_mutations import BASES
    return BASES["marco_fibras"].replace("output: {file_name: m, log_level: ERROR}\n", "")


def _da_ezz(material) -> bool:
    return (getattr(material, "hypothesis", None) == "plane_strain"
            or type(material).out_of_plane_strain is not Material.out_of_plane_strain)


def _oraculo(elem, campo: str) -> bool:
    """¿El campo por celda ``campo`` tiene valor en la celda de ``elem``? Por la
    clasificación del elemento, sin el exportador."""
    from solidum.utils.vtk_exporter import (
        GREEN_LAGRANGE_COMPONENT_NAMES,
        GREEN_LAGRANGE_PRINCIPAL_NAME,
        PK2_COMPONENT_NAMES,
        STRAIN_COMPONENT_NAMES,
        STRAIN_PRINCIPAL_NAME,
        STRESS_COMPONENT_NAMES,
    )
    interfaz = point_quantity(elem).kind == JUMP
    solido = has_solid_point_output(elem)
    plano = getattr(elem, "STRAIN_DIM", None) == 3
    if campo in ("Internal_State", "Flux"):
        return True
    if campo in (*STRESS_COMPONENT_NAMES, "Von_Mises"):
        return not interfaz
    if campo in (*PK2_COMPONENT_NAMES, "Von_Mises_S"):
        return solido
    if campo in (*STRAIN_COMPONENT_NAMES, *GREEN_LAGRANGE_COMPONENT_NAMES):
        if not solido:
            return False
        if campo in (STRAIN_COMPONENT_NAMES[2], GREEN_LAGRANGE_COMPONENT_NAMES[2]):
            return not plano or _da_ezz(elem.material)
        return True
    if campo in (STRAIN_PRINCIPAL_NAME, GREEN_LAGRANGE_PRINCIPAL_NAME):
        return solido
    if campo.startswith(("Jump_", "Traction_")):
        return interfaz and campo.split("_", 1)[1] in elem.jump_components()
    if campo.endswith(("_i", "_j")) and defines_element_forces(elem):
        return campo[:-2] in type(elem).INTERNAL_FORCE_NAMES
    if campo.endswith(("_i", "_j")) and campo[:-2] in ("N", "V", "M", "Vy", "Vz", "T", "My", "Mz"):
        return False
    # Una variable interna: la tiene escalar algún material del elemento.
    materiales = elem.materials() if hasattr(elem, "materials") else [elem.material]
    return any(tuple((getattr(m, "STATE_SCHEMA", None) or {}).get(campo, (None,))) == ()
               for m in materiales)


def _celdas(domain):
    """Los elementos con celda, en el orden de los bloques del VTK."""
    por_tipo: dict = {}
    for e in domain.elements.values():
        if getattr(e, "VTK_EXPORT", True) is False:
            continue
        ct = vx.cell_type_for(e)
        if ct is not None:
            por_tipo.setdefault(ct, []).append(e)
    return [e for ct in por_tipo for e in por_tipo[ct]]


@pytest.mark.parametrize("texto", [MIXTO_SOLIDOS, "marco", "tl"], ids=["solidos_interfaz", "marco", "tl_barra"])
def test_lo_que_aplica_en_cada_campo_coincide_con_el_oraculo(texto, tmp_path):
    texto = {"marco": _modelo_mixto_de_lineas(), "tl": MIXTO_TL}.get(texto, texto)
    path = _escribir(tmp_path, texto, "")
    model = solidum.load_yaml(path)
    result = model.solve()
    U = result.U
    data = vx.VtkExporter(model.domain).build(U, None)
    celdas = _celdas(model.domain)
    revisados = 0
    for campo, columnas in data.cell_data.items():
        if campo == vx.GEOMETRICALLY_NONLINEAR_FIELD:
            continue
        aplica = np.concatenate([c.applies for c in columnas])
        esperado = np.array([_oraculo(e, campo) for e in celdas])
        assert np.array_equal(aplica, esperado), (campo, aplica, esperado)
        revisados += 1
    assert revisados >= 10
    for campo, columna in data.point_data.items():
        assert columna.applies.all(), campo


def test_todo_campo_escrito_pasa_por_la_comprobacion(tmp_path):
    """Y8: un ``inf`` en una fila que aplica de cualquier campo, por celda o
    nodal, aparece en la comprobación con su nombre."""
    path = _escribir(tmp_path, MIXTO_SOLIDOS, "  results: {integration_points: true}\n")
    model = solidum.load_yaml(path)
    U = model.solve().U
    for data in (vx.VtkExporter(model.domain).build(U, None),
                 vx.VtkExporter(model.domain).build_integration_points(U)):
        assert data.places("x.vtu") == []
        campos = [(n, [c]) for n, c in data.point_data.items()] + list(data.cell_data.items())
        for campo, columnas in campos:
            col = next((c for c in columnas if c.applies.any()), None)
            if col is None:
                continue
            k = int(np.flatnonzero(col.applies)[0])
            viejo = np.array(col.values[k], copy=True)
            col.values[k] = np.inf
            try:
                assert [p[0] for p in data.places("x.vtu")] == [f"{campo} en x.vtu"], campo
            finally:
                col.values[k] = viejo


def test_un_campo_sin_su_mascara_no_llega_al_archivo():
    """Y8: el único constructor del ``meshio.Mesh`` rechaza lo que no es una
    ``Column`` (error de programación)."""
    puntos = np.zeros((2, 3))
    with pytest.raises(TypeError, match="no es una Column"):
        vx.VtkData(puntos, [], {"U": np.zeros(2)}, {}, str)


def test_un_desbordamiento_puede_escribir_nan_y_no_solo_inf():
    """Por qué no basta «comprobar sólo inf» (alternativa descartada, ADR
    0049 punto 12): una diferencia de dos infinitos da ``NaN``, idéntico al
    relleno «no aplica». Von Mises con σ_xx y σ_zz infinitas."""
    with np.errstate(all="ignore"):
        vm = vx.von_mises_rows(np.array([[np.inf, 0.0, np.inf, 0.0, 0.0, 0.0]]))
    assert np.isnan(vm[0])
    assert written_places([("Von_Mises", vm, [True], str)])


def test_la_comprobacion_de_lo_escrito_ignora_lo_que_no_aplica():
    valores = np.array([1.0, np.nan, np.inf, 2.0])
    assert written_places([("c", valores, [True, False, False, True], str)]) == []
    assert written_places([("c", valores, [True, True, False, True], str)]) == [
        ("c", 1, 3, "1")]


# --- Falsos positivos: cada clase de relleno, código 0 --------------------------

def test_las_celdas_de_otro_tipo_y_lo_que_el_material_no_tiene_terminan_bien(tmp_path):
    """Relleno del exportador (interfaces sin esfuerzo de sólido, variables de
    daño que el elástico no tiene) y ε_zz desconocida (daño en esfuerzo
    plano): código 0 y ``NaN`` en el archivo."""
    path = _escribir(tmp_path, MIXTO_SOLIDOS, "  results: {integration_points: true}\n")
    code, _ = _main(path)
    assert code == 0
    m = meshio.read(tmp_path / "m_final.vtu")
    assert np.isnan(np.concatenate(m.cell_data["Sigma_XX"])).any()
    assert np.isnan(np.concatenate(m.cell_data["Epsilon_ZZ"])).any()


def test_las_fuerzas_de_marco_desconocidas_en_el_tiempo_terminan_bien(tmp_path):
    """Relleno del escritor: en el tiempo con carga distribuida las fuerzas de
    extremo no se conocen (ADR 0036, 0044 §5): sus campos están y no aplican."""
    texto = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 2.0e11, density: 7850.0}
elements:
  - {id: 1, type: Frame2DEuler, nodes: [1, 2], material: 1, A: 0.01, I: 8.33e-6}
  - {id: 2, type: Frame2DEuler, nodes: [2, 3], material: 1, A: 0.01, I: 8.33e-6}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
line_loads:
  - {elements: {ids: [1, 2]}, q: [0.0, -1000.0]}
solver: {type: NewmarkSolver, dt: 0.001, t_end: 0.003}
"""
    path = _escribir(tmp_path, texto, "")
    code, _ = _main(path)
    assert code == 0
    m = meshio.read(tmp_path / "m_final.vtu")
    assert np.isnan(np.concatenate(m.cell_data["M_i"])).all()


def test_el_ejemplo_del_bambu_termina_bien():
    """El único ejemplo con valores ``NaN`` escritos (ε_zz del ortótropo en
    esfuerzo plano), *medido* por el revisor el 2026-12-24."""
    import shutil
    import tempfile
    origen = ROOT / "examples" / "bambu_ortotropo" / "tira_45_grados.yaml"
    with tempfile.TemporaryDirectory() as d:
        destino = Path(d) / origen.name
        shutil.copy(origen, destino)
        for extra in origen.parent.glob("*.msh"):
            shutil.copy(extra, Path(d) / extra.name)
        code, _ = _main(destino)
    assert code == 0


# --- La ε_zz ------------------------------------------------------------------

DANO_PLANO = """\
materials:
  - {id: 1, type: IsotropicDamage2D, E: 3.0e10, nu: 0.2, hypothesis: HIP, kappa_0: 1.0e-4,
     alpha: 100.0}
mesh_element: ELEM
mesh_thickness: 0.1
mesh:
  structured: {x: {length: 1.0, n: 2}, y: {length: 0.5, n: 1}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0}
tractions_by_group:
  xmax: {t: [1.0e5, 0.0]}
solver: {type: NonlinearSolver, num_steps: 1}
"""


@pytest.mark.parametrize("elemento", ["Quad4", "Quad4TL"])
def test_en_deformacion_plana_la_ezz_es_cero_con_cualquier_material(elemento, tmp_path):
    """Decisión del usuario del 2026-12-25: en deformación plana ε_zz = 0 por
    la hipótesis (con cinemática no lineal, E_33 = 0), también con un material
    que no la calcula. Antes se escribía ``NaN``."""
    texto = DANO_PLANO.replace("HIP", "plane_strain").replace("ELEM", elemento)
    path = _escribir(tmp_path, texto, "  results: {integration_points: true}\n")
    code, _ = _main(path)
    assert code == 0
    for archivo, datos in (("m_final.vtu", "cell"), ("m_puntos_final.vtu", "point")):
        m = meshio.read(tmp_path / archivo)
        campos = m.cell_data if datos == "cell" else m.point_data
        for nombre in ("Epsilon_ZZ", *(["E_ZZ"] if elemento == "Quad4TL" else [])):
            valores = np.concatenate(campos[nombre]) if datos == "cell" else campos[nombre]
            assert np.array_equal(valores, np.zeros_like(valores)), (archivo, nombre)


def test_en_esfuerzo_plano_la_ezz_de_un_material_que_no_la_da_es_desconocida(tmp_path):
    texto = DANO_PLANO.replace("HIP", "plane_stress").replace("ELEM", "Quad4")
    path = _escribir(tmp_path, texto, "")
    assert _main(path)[0] == 0
    m = meshio.read(tmp_path / "m_final.vtu")
    assert np.isnan(np.concatenate(m.cell_data["Epsilon_ZZ"])).all()
    assert np.isfinite(np.concatenate(m.cell_data["Epsilon_Max_Principal"])).all()


def _materiales_2d():
    from test_material_contract_sweep import MUESTRAS
    return sorted(n for n in MUESTRAS if n in MaterialRegistry.names()
                  and MaterialRegistry.get(n).STRAIN_DIM == 3)


@pytest.mark.parametrize("nombre", _materiales_2d())
def test_todo_material_2d_declara_su_hipotesis_y_da_la_ezz_de_la_deformacion_plana(nombre):
    """``Material.hypothesis`` declarado en todo material 2D; en deformación
    plana da ``ε_zz = 0`` (la suya o la de la base) en su estado inicial; un
    material que redefine la fórmula da un número en su estado inicial."""
    import inspect
    from test_material_contract_sweep import MUESTRAS
    cls = MaterialRegistry.get(nombre)
    mat = MaterialRegistry.create(nombre, **MUESTRAS[nombre])
    assert mat.hypothesis in ("plane_stress", "plane_strain"), nombre
    sigma = np.array([1.0, -0.5, 0.25])
    if type(mat).out_of_plane_strain is not Material.out_of_plane_strain:
        assert isinstance(mat.out_of_plane_strain(sigma, mat.initial_state()), float)
    if "hypothesis" in inspect.signature(cls.__init__).parameters:
        plano = MaterialRegistry.create(nombre, **{**MUESTRAS[nombre],
                                                   "hypothesis": "plane_strain"})
    elif mat.hypothesis == "plane_strain":
        plano = mat
    else:
        return
    assert plano.out_of_plane_strain(sigma, plano.initial_state()) == 0.0
    S = np.zeros((2, max(1, sum(int(np.prod(s)) for s in (plano.STATE_SCHEMA or {}).values()))))
    np.testing.assert_array_equal(
        plano.batch_out_of_plane_strain(np.tile(sigma, (2, 1)), S), np.zeros(2))


def test_un_material_que_da_la_ezz_en_unos_puntos_y_no_en_otros_es_un_error():
    class AMedias:
        pass
    assert out_of_plane_strain_values(AMedias(), [None, None]) is None
    np.testing.assert_array_equal(out_of_plane_strain_values(AMedias(), [0.5, 1.0]), [0.5, 1.0])
    with pytest.raises(TypeError, match="en todos sus puntos o en ninguno"):
        out_of_plane_strain_values(AMedias(), [0.5, None])


def test_la_principal_de_una_fila_que_aplica_y_no_es_finita_no_se_calcula():
    """La principal no decide qué aplica: deja ``NaN`` sin llamar a
    ``eigvalsh`` donde la deformación no es finita, y quien escribe dice si esa
    fila aplica."""
    from solidum.math.finite_strain import max_principal_strains
    e6 = np.array([[1.0, 0.0, np.nan, 0.0, 0.0, 0.0], [np.inf, 0.0, 0.0, 0.0, 0.0, 0.0]])
    out = max_principal_strains(e6, np.array([True, True]))
    assert out[0] == 1.0 and np.isnan(out[1])


def test_el_texto_del_modelo_no_cambia_lo_que_ya_era_finito(tmp_path):
    """La placa con una carga ordinaria y todas las salidas: código 0, sin
    avisos (la suite y las huellas lo comprueban en todos los modelos)."""
    texto = PLACA.replace("1.0e308", "1.0")
    path = _escribir(tmp_path, texto, "  results: {integration_points: true}\n"
                     "  text_export: {export: true, elements: all, nodes: all}\n" + HISTORIA)
    assert _main(path)[0] == 0
    assert (tmp_path / "m_final.vtu").exists() and (tmp_path / "m_text_export.txt").exists()
    _ = textwrap  # (estilo de los demás archivos de pruebas)


# --- Revisión del diff del paso 6a-ii (J1–J4, J11) ------------------------------

class _Detenido(AnalysisStoppedError, RuntimeError):
    """Una detención de otra causa (como la de un solver que no converge)."""


def test_una_detencion_seguida_de_un_final_no_finito_dice_lo_que_no_se_escribio(
        tmp_path, capsys, veneno, monkeypatch):
    """J1: el análisis se detiene tras el paso 3 por otra causa y el VTK final
    (del paso 3) no se puede escribir: la nota dice hasta el paso 2 y qué no se
    pudo escribir."""
    texto = TRES_PASOS.replace("num_steps: 3", "num_steps: 4")
    path = _escribir(tmp_path, texto, HISTORIA)
    step = ow.OutputWriter.step

    def step_y_detener(self, n, U, factor):
        step(self, n, U, factor)
        if self.n_steps == 3:
            raise _Detenido("no converge (simulado)")

    monkeypatch.setattr(ow.OutputWriter, "step", step_y_detener)
    veneno.cuando(1)                       # el único VTK: el final
    code, out = _main(path, capsys)
    texto = out.out + out.err
    assert code == 3
    assert "no converge (simulado)" in texto
    assert "Además, al cerrar:" in texto and "Sigma_XX en m_final.vtu" in texto
    assert "escritos hasta el paso 2 (factor" in texto
    filas = (tmp_path / "m_historia.csv").read_text(encoding="utf-8").splitlines()
    assert [f.split(",")[0] for f in filas[1:]] == ["1", "2"]


def test_tras_un_fallo_de_la_salida_no_queda_nada_de_otra_corrida_que_dibujar(tmp_path, veneno):
    """J2: una corrida que termina bien deja su ``.pvd``, sus VTK y su texto;
    la siguiente, que falla en el paso 1, no deja un ``.pvd`` ni un texto de la
    anterior, y su figura no se dibuja con ellos."""
    texto = TRES_PASOS.replace("num_steps: 3", "num_steps: 2")
    salida = ("  results: {frequency: all_steps}\n"
              "  text_export: {export: true, nodes: all}\n"
              "  plots:\n    - {type: deformed, file: deformada, at: [0.5], field: Von_Mises}\n")
    path = _escribir(tmp_path, texto, salida)
    assert _main(path)[0] == 0
    figuras = list(tmp_path.glob("deformada*"))
    assert figuras and (tmp_path / "m.pvd").exists()
    for f in figuras:
        f.unlink()
    veneno.cuando(1)
    assert _main(path)[0] == 3
    assert not (tmp_path / "m.pvd").exists()
    assert not (tmp_path / "m_text_export.txt").exists()
    assert not list(tmp_path.glob("deformada*"))


ETAPAS_TRANSITORIO = (ROOT / "tests/data/barrido_paso4/etapas_transitorio.yaml").read_text(
    encoding="utf-8").replace("output: {file_name: m, log_level: ERROR}\n", "")


def test_la_nota_nombra_la_etapa_y_el_factor_del_paso_que_cita(tmp_path, capsys, veneno):
    """J4: el VTK del paso 3 (el primero de la etapa en el tiempo) no se puede
    escribir; la nota cita el paso 2, que es de la etapa 1 y estático (factor,
    no t). Antes decía «de la etapa 2 (t = 1)». El error lleva la etapa
    delante y no la repite."""
    path = _escribir(tmp_path, ETAPAS_TRANSITORIO, "  results: {frequency: all_steps}\n")
    veneno.cuando(3)
    code, out = _main(path, capsys, avisos_son_error=False)
    texto = out.out + out.err
    assert code == 3
    assert "stages[1] ('golpe'): los resultados del paso 3 (t = 0.002)" in texto
    assert "escritos hasta el paso 2 de la etapa 1 (factor 1)" in texto


@pytest.mark.filterwarnings("ignore::RuntimeWarning")   # el del lector, al sumar las cargas
def test_la_nota_de_un_pre_proceso_que_falla_dice_que_fue_el_modelo_sin_deformar(tmp_path,
                                                                                capsys):
    """J5."""
    texto = PLACA.replace("tractions_by_group:\n  der: {t: [1.0e308, 0.0]}\n",
                          "point_loads:\n  - {node_id: 45, ux: 1.0e308}\n"
                          "  - {node_id: 45, ux: 1.0e308}\n")
    path = _escribir(tmp_path, texto, "  pre_process: {export: true}\n")
    code, out = _main(path, capsys, avisos_son_error=False)
    assert code == 3
    assert "el modelo sin deformar ya tenía valores no finitos" in out.out + out.err


# J3: las comprobaciones de los CSV, con la inyección en el productor.

def test_una_columna_de_la_historia_que_desborda_detiene_el_analisis(tmp_path, capsys):
    """El desplazamiento es finito (≈ 2) y su escala de 1e308 lo saca de rango."""
    texto = TRES_PASOS.replace("t: [1.0, 0.0]", "t: [1000.0, 0.0]")
    path = _escribir(tmp_path, texto, """\
  history:
    columns:
      - {name: u_der, displacement: {group: der, dof: ux}, scale: 1.0e308}
""")
    code, out = _main(path, capsys)
    assert code == 3
    assert "u_der en m_historia.csv" in out.out + out.err


MARCO_CON_CARGA = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 2.0e11}
elements:
  - {id: 1, type: Frame2DEuler, nodes: [1, 2], material: 1, A: 0.01, I: 8.33e-6}
  - {id: 2, type: Frame2DEuler, nodes: [2, 3], material: 1, A: 0.01, I: 8.33e-6}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
line_loads:
  - {elements: {ids: [1, 2]}, q: [0.0, -1000.0]}
"""


def test_un_diagrama_que_no_es_finito_detiene_el_analisis(tmp_path, capsys, monkeypatch):
    """El evaluador de los diagramas (el productor) da un ``inf``."""
    import solidum.core.element_forces as ef
    original = ef.forces_along_elements

    def envenenado(*a, **k):
        out = original(*a, **k)
        comp = next(iter(out[0].components))
        out[0].components[comp][0] = np.inf
        return out

    monkeypatch.setattr(ef, "forces_along_elements", envenenado)
    path = _escribir(tmp_path, MARCO_CON_CARGA, "  results: {diagrams: true}\n")
    code, out = _main(path, capsys)
    assert code == 3
    assert "en m_diagramas_final.csv" in out.out + out.err


def test_una_carga_del_archivo_de_cargas_que_no_es_finita_detiene_el_analisis(
        tmp_path, capsys, monkeypatch):
    """La carga a lo largo de un elemento (el productor del archivo de
    cargas, que lee la figura ``mesh``) da un ``inf``."""
    from solidum.core.load_vector import LineLoadSamples
    original = LineLoadSamples.at

    def envenenada(self, xi):
        q = np.array(original(self, xi), dtype=float)
        q[0, 1] = np.inf
        return q

    monkeypatch.setattr(LineLoadSamples, "at", envenenada)
    path = _escribir(tmp_path, MARCO_CON_CARGA, "  plots:\n    - {type: mesh, file: malla}\n")
    code, out = _main(path, capsys)
    assert code == 3
    assert "en m_cargas.csv" in out.out + out.err


# J11: lo que aplica por la clase del elemento, también con un modelo en
# Lagrangiano total, una barra y sin familias.

MIXTO_TL = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
  - {id: 4, coords: [0.0, 1.0]}
  - {id: 5, coords: [1.0, 1.0]}
  - {id: 6, coords: [2.0, 1.0]}
materials:
  - {id: 1, type: IsotropicDamage2D, E: 3.0e4, nu: 0.2, hypothesis: plane_stress,
     kappa_0: 1.0e-4, alpha: 100.0}
  - {id: 2, type: Elastic2D, E: 1000.0, nu: 0.2, hypothesis: plane_strain}
  - {id: 3, type: Elastic1D, E: 2000.0}
elements:
  - {id: 1, type: Quad4TL, nodes: [1, 2, 5, 4], material: 1, thickness: 0.1}
  - {id: 2, type: Quad4, nodes: [2, 3, 6, 5], material: 2, thickness: 0.1}
  - {id: 3, type: Truss2D, nodes: [4, 6], material: 3, A: 0.01}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 4, ux: 0.0, uy: 0.0}
point_loads:
  - {node_id: 3, ux: 0.1}
solver: {type: NonlinearSolver, num_steps: 1}
"""


@pytest.mark.parametrize("texto", [MIXTO_SOLIDOS, MIXTO_TL], ids=["solidos_interfaz", "tl_barra"])
def test_lo_que_aplica_no_depende_del_camino_de_calculo(texto, tmp_path, monkeypatch):
    """J11: por familias y por elemento, lo que aplica en cada campo por celda
    es el mismo y el del oráculo."""
    path = _escribir(tmp_path, texto, "")
    model = solidum.load_yaml(path)
    U = model.solve().U
    por_familias = vx.VtkExporter(model.domain).build(U, None)
    monkeypatch.setattr(vx, "group_by_output_family",
                        lambda elements: ({}, list(range(len(elements)))))
    por_elemento = vx.VtkExporter(model.domain).build(U, None)
    celdas = _celdas(model.domain)
    assert list(por_familias.cell_data) == list(por_elemento.cell_data)
    for campo in por_familias.cell_data:
        if campo == vx.GEOMETRICALLY_NONLINEAR_FIELD:
            continue
        a = np.concatenate([c.applies for c in por_familias.cell_data[campo]])
        b = np.concatenate([c.applies for c in por_elemento.cell_data[campo]])
        esperado = np.array([_oraculo(e, campo) for e in celdas])
        assert np.array_equal(a, esperado) and np.array_equal(b, esperado), (campo, a, b, esperado)


def test_solo_vtkdata_construye_el_archivo_vtk():
    """J7: ninguna otra parte del paquete arma un ``meshio.Mesh`` ni llama a
    ``meshio.write``: todo VTK pasa por la comprobación de lo escrito."""
    import ast
    paquete = ROOT / "solidum"
    hallados = []
    for archivo in paquete.rglob("*.py"):
        arbol = ast.parse(archivo.read_text(encoding="utf-8"))
        for nodo in ast.walk(arbol):
            if (isinstance(nodo, ast.Attribute) and isinstance(nodo.value, ast.Name)
                    and nodo.value.id == "meshio" and nodo.attr in ("Mesh", "write")):
                hallados.append((archivo.relative_to(ROOT).as_posix(), nodo.lineno, nodo.attr))
    fuera = [h for h in hallados if h[0] != "solidum/utils/vtk_exporter.py"]
    assert not fuera, fuera
    assert [h[2] for h in hallados if h[0] == "solidum/utils/vtk_exporter.py"] == ["Mesh"]
