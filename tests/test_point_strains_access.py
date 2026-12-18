"""Acceso único a la deformación por punto de la salida (serie H3, 2026-12-17).

Plan: ``informes/analisis/plan_acceso_deformacion_2026-12-17.md`` (versión 2, tras
la revisión del arquitecto). Propiedades:

1. Familia = suelto en cada sólido de pequeñas deformaciones por lotes y en cada
   material (con ``ε_zz`` del material, ``NaN`` donde no la da), con lecturas
   confirmadas y de prueba distintas (plasticidad que avanza). Los TL, en los
   gemelos de ``test_solid_tl_batch_output.compare`` (todas las casillas del
   despacho).
2. Trozos: con el presupuesto mínimo (un elemento por trozo) y con filas
   desordenadas, repetidas o vacías, los mismos bits que el total; un espía
   comprueba que ninguna evaluación pasa de ``output_chunk`` elementos.
3. El VTK por celda es función pura de ``(dominio, U)``: exportado en un ``U``
   lejos del registro, ``Epsilon_ZZ`` es la exacta (hallazgo 1 de la revisión
   del plan; la mutación M-b lo rompe).
4. La nube y la historia leen el acceso.
5. Prueba sintáctica: nadie fuera de los productores forma la deformación por
   punto por su cuenta.
6. Contrato: plantilla final, error fuera de los sólidos, arreglos de sólo
   lectura. (El barrido del registro, con los módulos de usuario, está en la
   batería de ``test_element_contract_sweep.TestDeformacionDeSalida``.)
"""
import ast
import csv
import logging
import sys
from pathlib import Path

import meshio
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import solidum  # noqa: E402
from solidum.core.element import Element  # noqa: E402
from solidum.core.point_strains import PointStrains  # noqa: E402
from solidum.math.assembly import Assembler  # noqa: E402
from solidum.math.batch import family_of  # noqa: E402
from solidum.math.finite_strain import max_principal_strains  # noqa: E402
from solidum.registry import ElementRegistry, MaterialRegistry  # noqa: E402
from solidum.utils.vtk_exporter import STRAIN_COMPONENT_NAMES, STRAIN_PRINCIPAL_NAME  # noqa: E402
from solidum.utils.vtk_exporter import VtkExporter  # noqa: E402

from test_batch_assembly import _domain_of, _field, _materials_for  # noqa: E402

PAQUETE = Path(solidum.__file__).resolve().parent


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _close(a, b, rtol=1e-12):
    """Iguales con los ``NaN`` en las mismas posiciones."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    fin = np.isfinite(a)
    scale = max(np.abs(a[fin]).max() if fin.any() else 0.0, 1e-300)
    np.testing.assert_allclose(b[fin], a[fin], rtol=0.0, atol=rtol * scale)


def _loaded(name, mat_key, n_copies=4, amplitude=1.0e-2, **asm_kw):
    """Dominio de ``n_copies`` elementos ``name`` en una familia, confirmado en
    ``U`` y con el estado de prueba en ``1.5·U`` (plasticidad que avanza:
    lecturas de prueba ≠ confirmadas)."""
    cls = ElementRegistry.get(name)
    mat = _materials_for(cls.STRAIN_DIM)[mat_key]
    dom = _domain_of(name, mat, n_copies=n_copies)
    U = _field(dom, amplitude)
    asm = Assembler(dom, batch=True, **asm_kw)
    asm.assemble_non_linear_system(U)
    asm.commit_all_states()
    asm.assemble_non_linear_system(1.5 * U)
    fam = family_of(next(iter(dom.elements.values())))
    assert fam is not None and fam.n_elements == n_copies
    return dom, asm, fam, U


def _small_strain_batched() -> list[str]:
    """Los sólidos de pequeñas deformaciones por lotes del programa principal,
    derivados del registro (un sólido N+1 entra sin darse de alta; si no tiene
    geometría en el arnés de ``test_batch_assembly``, la prueba falla para que
    se le añada)."""
    from solidum.core.element import SMALL_STRAIN
    from solidum.core.point_quantity import has_point_strain_output
    out = []
    for name in ElementRegistry.names():
        cls = ElementRegistry.get(name)
        if (not cls.__module__.startswith("solidum.user.") and has_point_strain_output(cls)
                and cls.BATCH_FORMULATION == SMALL_STRAIN
                and getattr(cls, "BATCH_KINEMATICS", None) is not None):
            out.append(name)
    return sorted(out)


SMALL = _small_strain_batched()
MATS = {3: ["VonMises2D-plane_stress", "VonMises2D-plane_strain", "Elastic2D",
            "IsotropicDamage2D", "Orthotropic2D"],
        6: ["VonMises3D", "Elastic3D"]}
CASES = [(n, m) for n in SMALL for m in MATS[ElementRegistry.get(n).STRAIN_DIM]]


def test_los_casos_salen_del_registro():
    assert len(SMALL) >= 10 and {"Quad4", "Hex27", "Tet10"} <= set(SMALL)


# ---------------------------------------------------------------------------
# 1. Familia = suelto
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,mat_key", CASES, ids=[f"{n}-{m}" for n, m in CASES])
def test_familia_igual_a_suelto_con_lecturas_confirmadas_y_de_prueba(name, mat_key):
    dom, asm, fam, U = _loaded(name, mat_key)
    V = 1.5 * U
    n_gp = fam.n_gp
    per_trial = {}
    for trial in (False, True):
        ps = fam.output_point_strains(V, None, trial)
        assert isinstance(ps, PointStrains)
        assert ps.planar == (fam.n_sigma == 3)
        assert ps.strain.shape == (fam.n_elements * n_gp, 6)
        assert ps.green_lagrange is ps.strain           # cinemática lineal: E = ε
        for i, el in enumerate(fam.elements):
            ref = el.output_point_strains(V, trial)
            assert ref.planar == ps.planar
            _close(ref.strain, ps.strain[i * n_gp:(i + 1) * n_gp])
        per_trial[trial] = ps.strain
    # Las componentes del plano no dependen de trial (cinemática de U)...
    _close(per_trial[False][:, [0, 1, 3, 4, 5]], per_trial[True][:, [0, 1, 3, 4, 5]], 0.0)
    if mat_key == "VonMises2D-plane_stress":
        # ...y ε_zz sí: la prueba de trial actúa (plasticidad que avanza).
        assert not np.allclose(per_trial[False][:, 2], per_trial[True][:, 2], rtol=1e-6)
    if mat_key in ("IsotropicDamage2D", "Orthotropic2D"):
        assert np.all(np.isnan(per_trial[False][:, 2]))   # el material no la da: NaN, no 0
    if mat_key.endswith("plane_strain"):
        assert np.all(per_trial[False][:, 2] == 0.0)


# ---------------------------------------------------------------------------
# 2. Trozos, filas desordenadas y vacías
# ---------------------------------------------------------------------------

def test_trozos_y_filas_desordenadas_dan_los_mismos_bits():
    _, _, fam, U = _loaded("Quad8", "VonMises2D-plane_stress", n_copies=6)
    _, _, fam1, _ = _loaded("Quad8", "VonMises2D-plane_stress", n_copies=6,
                            batch_memory_budget=1)
    assert fam1.output_chunk == 1 and fam.output_chunk == fam.n_elements
    V = 1.5 * U
    n_gp = fam.n_gp
    rng = np.random.default_rng(4)
    rows = rng.permutation(fam.n_elements * n_gp)[:17]
    rows = np.concatenate([rows, rows[:3]])               # repetidas también
    for trial in (False, True):
        full = fam.output_point_strains(V, None, trial).strain
        # Dominio distinto (otra copia de la malla aleatoria): sólo comparar
        # cada familia consigo misma.
        np.testing.assert_array_equal(fam.output_point_strains(V, rows, trial).strain, full[rows])
        full1 = fam1.output_point_strains(V, None, trial).strain
        np.testing.assert_array_equal(fam1.output_point_strains(V, rows, trial).strain,
                                      full1[rows])
    empty = fam.output_point_strains(V, np.array([], dtype=np.int64), False)
    assert empty.strain.shape == (0, 6) and empty.planar


def test_presupuesto_minimo_da_los_mismos_bits_que_un_solo_trozo():
    """La misma familia con dos presupuestos: un trozo o uno por elemento (dos
    copias del mismo dominio virgen, para que el estado confirmado sea el mismo)."""
    import copy
    cls = ElementRegistry.get("Quad4")
    mat = _materials_for(cls.STRAIN_DIM)["VonMises2D-plane_stress"]
    dom0 = _domain_of("Quad4", mat, n_copies=5)
    U = _field(dom0, 1.0e-2)
    out = {}
    for budget in (None, 1):
        dom = copy.deepcopy(dom0)
        asm = Assembler(dom, batch=True, batch_memory_budget=budget)
        asm.assemble_non_linear_system(U)
        asm.commit_all_states()
        fam = family_of(next(iter(dom.elements.values())))
        out[budget] = (fam.output_chunk, fam.output_point_strains(1.3 * U, None, False).strain)
        asm.invalidate()
    assert out[None][0] == 5 and out[1][0] == 1
    np.testing.assert_array_equal(out[None][1], out[1][1])


def test_ninguna_evaluacion_pasa_de_output_chunk(monkeypatch, tmp_path):
    """Espía del kernel: el acceso, la celda VTK y la nube recorren la familia
    por trozos de ``output_chunk`` elementos (revisión del plan, hallazgo 2)."""
    dom, asm, fam, U = _loaded("Quad4", "VonMises2D-plane_stress", n_copies=7,
                               batch_memory_budget=1)
    sizes = []
    original = type(fam)._gauss_points

    def spy(self, U_, elements):
        sizes.append(self.n_elements if elements is None else len(elements))
        return original(self, U_, elements)

    monkeypatch.setattr(type(fam), "_gauss_points", spy)
    fam.output_point_strains(U, None, False)
    exp = VtkExporter(dom)
    exp.export(str(tmp_path / "c.vtu"), U)
    exp.export_integration_points(str(tmp_path / "p.vtu"), U)
    assert len(sizes) >= 3 * fam.n_elements
    assert max(sizes) <= fam.output_chunk == 1


def test_con_base_capturada_tampoco_pasa_de_output_chunk(monkeypatch, tmp_path):
    """Perturbación estática (base capturada; la salida de la rama fuera del
    registro): el esfuerzo de salida de las familias también va por trozos
    (revisión del arquitecto del diff, hallazgo 2)."""
    import textwrap
    from solidum.math.batch import family as family_mod
    from solidum.math.batch.family import Family
    from test_static_perturbation_output import _placa_yaml
    monkeypatch.setattr(family_mod, "BATCH_MEMORY_BUDGET_BYTES", 1)
    sizes = []
    original = Family._gauss_points

    def spy(self, U_, elements):
        sizes.append((self.n_elements if elements is None else len(elements), self.output_chunk))
        return original(self, U_, elements)

    monkeypatch.setattr(Family, "_gauss_points", spy)
    mat = ("{id: 1, type: VonMises2D, E: 2.0e8, nu: 0.3, sigma_y: 4.0e5, H: 2.0e6, "
           "hypothesis: plane_stress}")
    texto, tip, derecha = _placa_yaml(mat)
    cargas = ", ".join(f"{{node_id: {nd}, ux: 150.0}}" for nd in derecha)
    texto += textwrap.dedent(f"""\
        stages:
          - name: carga
            boundary_conditions_by_node:
              - {{node_id: {tip}, uy: -1.2e-3}}
            solver: {{type: NonlinearSolver, num_steps: 2}}
          - name: empuje
            loads: {{point_loads: [{cargas}]}}
            solver: {{type: LinearSolver}}
        output:
          file_name: m
          results: {{frequency: all_steps, integration_points: true}}
        """)
    path = tmp_path / "m.yaml"
    path.write_text(texto, encoding="utf-8")
    solidum.load_yaml(path).solve(write_output=True)
    assert sizes and all(chunk == 1 for _, chunk in sizes)
    assert max(n for n, _ in sizes) == 1


def test_pedir_un_elemento_no_reserva_memoria_que_crezca_con_la_familia():
    """Las filas de un elemento: el pico de memoria es el mismo con 50 y con 400
    elementos en la familia; reunir ``U`` de toda la familia añadiría
    ``8·n_dof·N`` bytes (revisión del arquitecto del diff, hallazgo 1)."""
    import tracemalloc
    picos = {}
    for N in (50, 400):
        _, _, fam, U = _loaded("Quad8", "VonMises2D-plane_stress", n_copies=N)
        rows = np.arange(fam.n_gp)
        fam.output_point_strains(U, rows)                  # calentamiento
        tracemalloc.start()
        tracemalloc.reset_peak()
        fam.output_point_strains(U, rows)
        picos[N] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        n_dof = fam.n_dof
    assert picos[400] - picos[50] < 8 * n_dof * (400 - 50) / 4, picos


# ---------------------------------------------------------------------------
# 3. La celda VTK es función pura de (dominio, U)
# ---------------------------------------------------------------------------

E_MOD, NU = 2.5e7, 0.27
CELL_YAML = """\
materials:
  - {id: 1, type: MAT, E: E_MOD, nu: NU, hypothesis: plane_stressEXTRA}
mesh_element: Quad4
mesh_thickness: 0.3
mesh:
  structured: {x: {length: 2.0, n: 4}, y: {length: 0.5, n: 2}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0}
solver: {type: NonlinearSolver, num_steps: 1}
output:
  file_name: m
"""


@pytest.mark.parametrize("mat,extra", [("Elastic2D", ""),
                                       ("VonMises2D", ", sigma_y: 1.0e9, H: 1.0e8")])
def test_la_celda_es_funcion_pura_de_U(tmp_path, mat, extra):
    """Estado confirmado en ``U = 0``; exportación en un ``U`` afín, lejos del
    registro: ``Epsilon_ZZ`` = ``−ν/(1−ν)·(ε_xx + ε_yy)`` (elástico en los dos
    materiales), por familias y elemento a elemento. Con la ε_zz del registro
    (la mutación M-b de la revisión del plan) daría 0."""
    path = tmp_path / "m.yaml"
    text = (CELL_YAML.replace("MAT", mat).replace("E_MOD", repr(E_MOD)).replace("NU", repr(NU))
            .replace("EXTRA", extra))
    path.write_text(text, encoding="utf-8")
    model = solidum.load_yaml(path)
    model.assembler.assemble_non_linear_system(np.zeros(model.domain.total_dofs))
    model.assembler.commit_all_states()
    H = np.array([[4.0e-4, 1.0e-4], [-2.0e-4, 1.0e-4]])
    U = np.zeros(model.domain.total_dofs)
    for node in model.domain.nodes.values():
        u = H @ np.asarray(node.coordinates, float)[:2]
        U[node.dofs["ux"]], U[node.dofs["uy"]] = u
    exact = -NU / (1 - NU) * (H[0, 0] + H[1, 1])
    for tag in ("familias", "sueltos"):
        if tag == "sueltos":
            model.assembler.invalidate()
        else:
            assert model.assembler.families
        VtkExporter(model.domain).export(str(tmp_path / f"{tag}.vtu"), U)
        m = meshio.read(tmp_path / f"{tag}.vtu")
        ezz = np.concatenate([np.asarray(b, float) for b in m.cell_data["Epsilon_ZZ"]])
        np.testing.assert_allclose(ezz, exact, rtol=1e-12, atol=0.0, err_msg=tag)


# ---------------------------------------------------------------------------
# 4. La nube y la historia leen el acceso
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("batch", [True, False])
def test_la_nube_escribe_el_acceso_punto_a_punto(tmp_path, batch):
    """Con el estado de prueba distinto del confirmado (``trial=True``): cada
    punto de la nube es el de ``output_point_strains`` de su elemento, y la
    principal la de ``max_principal_strains`` con la bandera del plano."""
    dom, asm, fam, U = _loaded("Quad4", "VonMises2D-plane_stress", n_copies=5)
    if not batch:
        asm.invalidate()
    V = 1.5 * U
    VtkExporter(dom).export_integration_points(str(tmp_path / "p.vtu"), V, trial=True)
    pd = meshio.read(tmp_path / "p.vtu").point_data
    ids = np.asarray(pd["Element_Id"]).astype(int)
    point = np.asarray(pd["Point"]).astype(int)
    e6 = np.column_stack([pd[n] for n in STRAIN_COMPONENT_NAMES])
    for el in dom.elements.values():
        ref = el.output_point_strains(V, True)
        mine = np.flatnonzero(ids == el.id)
        mine = mine[np.argsort(point[mine])]
        _close(ref.strain, e6[mine])
        _close(max_principal_strains(ref.strain, ref.planar), pd[STRAIN_PRINCIPAL_NAME][mine])


HIST_YAML = """\
materials:
  - {id: 1, type: VonMises2D, E: 2.0e8, nu: 0.3, sigma_y: 4.0e5, H: 2.0e6, hypothesis: plane_stress}
mesh_element: Quad8
mesh_thickness: 0.3
mesh:
  structured: {x: {length: 4.0, n: 8}, y: {length: 0.4, n: 2}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0}
tractions_by_group:
  xmax: {t: [3.0e5, -5.0e5]}
solver: {type: NonlinearSolver, num_steps: 2}
output:
  file_name: m
  history:
    columns:
      - {name: exx, element: {ids: [9, 2, 14, 5], var: strain, component: xx, reduce: mean}}
      - {name: gxy, element: {ids: [9, 2, 14, 5], var: strain, component: xy, reduce: min}}
      - {name: emax, element: {ids: [9, 2, 14, 5], var: strain, component: max_principal, reduce: max}}
      - {name: emin, element: {ids: [9, 2, 14, 5], var: strain, component: max_principal, reduce: min}}
      - {name: Exx, element: {ids: [9, 2, 14, 5], var: green_lagrange_strain, component: xx, reduce: max}}
"""


@pytest.mark.parametrize("batch", [True, False])
def test_la_historia_lee_el_acceso_con_ids_desordenados(tmp_path, monkeypatch, batch):
    import solidum.math.assembly as assembly
    monkeypatch.setattr(assembly, "BATCH_ASSEMBLY_DEFAULT", batch)
    path = tmp_path / "m.yaml"
    path.write_text(HIST_YAML, encoding="utf-8")
    model = solidum.load_yaml(path)
    result = model.solve(write_output=True)
    assert bool(model.assembler.families) == batch
    with open(tmp_path / "m_historia.csv", encoding="utf-8") as f:
        row = list(csv.DictReader(f))[-1]
    els = [model.domain.elements[i] for i in (9, 2, 14, 5)]
    parts = [el.output_point_strains(result.U, False) for el in els]
    e6 = np.vstack([p.strain for p in parts])
    expected = {"exx": e6[:, 0].mean(), "gxy": e6[:, 3].min(),
                "emax": max_principal_strains(e6, True).max(),
                "emin": max_principal_strains(e6, True).min(), "Exx": e6[:, 0].max()}
    for k, v in expected.items():
        # El CSV guarda 10 cifras significativas.
        assert float(row[k]) == pytest.approx(v, rel=1e-9, abs=1e-15), k


def test_la_principal_de_la_historia_es_la_del_plano_en_2d():
    """Compresión en el plano con ε_zz > 0: la mayor principal de la historia es
    la del tensor del plano (bandera ``planar``), no la ε_zz; en 3D, la del tensor
    completo."""
    from solidum.core.point_strains import PointStrains
    from solidum.utils.output_writer import _strain_component
    e6 = np.array([[-2.0e-3, -1.0e-3, 9.0e-4, 4.0e-4, 0.0, 0.0]])
    plano = PointStrains(e6, e6, True)
    T = np.array([[-2.0e-3, 2.0e-4], [2.0e-4, -1.0e-3]])
    assert _strain_component([plano], False, "max_principal")[0] == pytest.approx(
        np.linalg.eigvalsh(T)[-1], rel=1e-14)
    solido = PointStrains(e6, e6, False)
    assert _strain_component([solido], False, "max_principal")[0] == pytest.approx(9.0e-4,
                                                                                   rel=1e-14)
    assert _strain_component([plano], False, "xy")[0] == 4.0e-4       # engineering, como el VTK


# ---------------------------------------------------------------------------
# 5. Prueba sintáctica: nadie forma la deformación por punto por su cuenta
# ---------------------------------------------------------------------------

#: Evaluaciones por punto cuyo resultado sólo se lee con las claves admitidas.
FUENTES = frozenset({"point_output", "compute_point_output", "linearized_point_output",
                     "gauss_state", "compute_gauss_state"})
#: Claves admitidas sobre esos resultados: las deformaciones van por el acceso.
ADMITIDAS = frozenset({"stress", "pk2_stress", "F", "stress_zz", "pk2_stress_zz", "flux",
                       "grad_T", "points_natural", "points_global"})
#: Nombres de la regla que sólo usan los productores, el acceso y las
#: reevaluaciones de la celda (excepciones nombradas): con
#: ``element_point_strains`` / ``family_point_strains`` se formaría una
#: deformación con una ε propia (revisión del arquitecto del diff, respuesta 4).
NOMBRES_DE_LA_REGLA = frozenset({"point_out_of_plane_strain", "points_out_of_plane_strain",
                                 "POINT_OUTPUT_OUT_OF_PLANE_KEYS", "element_point_strains",
                                 "family_point_strains"})
CLAVES_DE_DEFORMACION = frozenset({"strain", "green_lagrange_strain",
                                   "strain_zz", "green_lagrange_strain_zz"})
#: (archivo, función): reevaluaciones de la celda VTK, función pura de U
#: (revisión del arquitecto del plan, hallazgo 1): forman su deformación con la
#: regla única (``element_point_strains`` / ``family_point_strains``) desde su
#: propia evaluación.
EXCEPCIONES = {
    ("utils/vtk_exporter.py", "_element_cell_fields"): "celda VTK: reevaluación en U",
    ("utils/vtk_exporter.py", "_family_cell_fields"): "celda VTK: reevaluación en U",
}


def lecturas_de_deformacion(arbol: ast.AST, origen: str, permitidas=frozenset()) -> list[str]:
    """Formas de leer la deformación por punto fuera del acceso, como
    ``origen:línea``: (1) los nombres de la regla; (2) un subíndice con una
    clave de deformación; (3) sobre el resultado de una evaluación por punto
    (la llamada o un nombre asignado desde ella en la misma función), un
    subíndice no constante o con una clave no admitida."""
    from test_constitutive_hooks import _docstrings
    excluidos = _docstrings(arbol)
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef)) and nodo.name in permitidas:
            excluidos.update(id(n) for n in ast.walk(nodo))

    def es_fuente(v) -> bool:
        return (isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute)
                and v.func.attr in FUENTES)

    ambitos = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)

    def propios(ambito):
        """Los nodos del ámbito, sin entrar en los ámbitos anidados."""
        pila = list(ast.iter_child_nodes(ambito))
        while pila:
            n = pila.pop()
            yield n
            if not isinstance(n, ambitos):
                pila.extend(ast.iter_child_nodes(n))

    # Nombres ligados al resultado de una evaluación por punto, por ámbito.
    ligados: dict[int, set[str]] = {}
    for ambito in (n for n in ast.walk(arbol) if isinstance(n, ambitos)):
        nodos = list(propios(ambito))
        nombres = set()
        for n in nodos:
            if isinstance(n, ast.Assign) and es_fuente(n.value):
                nombres |= {t.id for t in n.targets if isinstance(t, ast.Name)}
            elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)) and n.value is not None \
                    and es_fuente(n.value) and isinstance(n.target, ast.Name):
                nombres.add(n.target.id)
        for n in nodos:
            ligados[id(n)] = nombres
    malas = []
    for nodo in ast.walk(arbol):
        if id(nodo) in excluidos:
            continue
        if isinstance(nodo, ast.Attribute) and nodo.attr in NOMBRES_DE_LA_REGLA:
            malas.append(f"{origen}:{nodo.lineno} usa {nodo.attr}")
        elif isinstance(nodo, ast.Name) and nodo.id in NOMBRES_DE_LA_REGLA:
            malas.append(f"{origen}:{nodo.lineno} usa {nodo.id}")
        elif isinstance(nodo, ast.alias) and nodo.name in NOMBRES_DE_LA_REGLA:
            malas.append(f"{origen}:{getattr(nodo, 'lineno', 0)} importa {nodo.name}")
        elif (isinstance(nodo, ast.Constant) and isinstance(nodo.value, str)
              and nodo.value in NOMBRES_DE_LA_REGLA):
            malas.append(f"{origen}:{nodo.lineno} nombra {nodo.value!r}")
        else:
            # Un subíndice o un ``.get(clave)`` (la misma lectura).
            if isinstance(nodo, ast.Subscript):
                base, clave = nodo.value, nodo.slice
            elif (isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Attribute)
                  and nodo.func.attr == "get" and nodo.args):
                base, clave = nodo.func.value, nodo.args[0]
            else:
                continue
            constante = isinstance(clave, ast.Constant) and isinstance(clave.value, str)
            if constante and clave.value in CLAVES_DE_DEFORMACION:
                malas.append(f"{origen}:{nodo.lineno} lee [{clave.value!r}]")
                continue
            fuente = es_fuente(base) or (isinstance(base, ast.Name)
                                          and base.id in ligados.get(id(nodo), ()))
            if fuente and not (constante and clave.value in ADMITIDAS):
                malas.append(f"{origen}:{nodo.lineno} lee una evaluación por punto con "
                             f"{ast.unparse(clave)}")
    return malas


def _productores() -> set[Path]:
    from test_constitutive_hooks import _archivos_de_clases_de_elemento, _cargar_modulos_de_usuario
    _cargar_modulos_de_usuario()
    fuera = set(_archivos_de_clases_de_elemento())
    fuera |= {a.resolve() for a in (PAQUETE / "core").glob("element*.py")}
    fuera |= {(PAQUETE / p).resolve() for p in ("core/point_strains.py", "math/batch/family.py",
                                                "math/batch/_output_tl.py")}
    return fuera


def test_nadie_forma_la_deformacion_por_punto_sin_el_acceso_unico():
    fuera = _productores()
    malas, vistos = [], 0
    for archivo in sorted(PAQUETE.rglob("*.py")):
        archivo = archivo.resolve()
        if archivo in fuera:
            continue
        vistos += 1
        rel = archivo.relative_to(PAQUETE).as_posix()
        permitidas = {f for a, f in EXCEPCIONES if a == rel}
        malas += lecturas_de_deformacion(ast.parse(archivo.read_text(encoding="utf-8")), rel,
                                         permitidas)
    assert not malas, ("Lea la deformación por punto por Element.output_point_strains o "
                       "Family.output_point_strains (o, desde una point_output que ya tiene, "
                       "point_strains_from_output):\n  " + "\n  ".join(malas))
    # No vacuidad: los lectores están en el alcance y cada excepción existe y
    # lee la deformación.
    assert vistos > 50
    for rel in ("utils/vtk_exporter.py", "utils/output_writer.py", "math/batch/postprocess.py"):
        assert (PAQUETE / rel).resolve() not in fuera
    for (rel, funcion), _ in EXCEPCIONES.items():
        arbol = ast.parse((PAQUETE / rel).read_text(encoding="utf-8"))
        funciones = [n for n in ast.walk(arbol)
                     if isinstance(n, ast.FunctionDef) and n.name == funcion]
        assert any(lecturas_de_deformacion(f, rel) for f in funciones), (rel, funcion)


@pytest.mark.parametrize("codigo", [
    "e = el.compute_gauss_state(U)['strain']",
    "e = fam.gauss_state(U)['green_lagrange_strain']",
    "e = el.point_output(U, trial)[self.var]",
    "po = fam.point_output(U, rows, trial)\nx = po[var]",
    "def f():\n    po = el.point_output(U)\n    return po['strain_zz']",
    "def f():\n    gs = el.compute_gauss_state(U)\n    return gs[k]",
    "z = el.point_out_of_plane_strain(g, s, trial)",
    "z = fam.points_out_of_plane_strain(s, rows, trial)",
    "from solidum.core.element import POINT_OUTPUT_OUT_OF_PLANE_KEYS",
    "f = getattr(el, 'point_out_of_plane_strain')",
    "e = fields['strain']",
    "e = po.get('strain')",
    "e = el.point_output(U).get(var)",
    "def f():\n    gs = fam.gauss_state(U)\n    return gs.get('green_lagrange_strain_zz')",
    "ps = element_point_strains(el, eps, sig)",
    "from solidum.core.point_strains import family_point_strains",
])
def test_la_prueba_sintactica_detecta_cada_lectura_directa(codigo):
    assert lecturas_de_deformacion(ast.parse(codigo), "x")


@pytest.mark.parametrize("codigo", [
    "ps = el.output_point_strains(U, trial)",
    "ps = fam.output_point_strains(U, rows, trial)\ne = ps.strain",
    "s = el.point_output(U, trial)['stress']",
    "s = fam.gauss_state(U)['flux']",
    "po = fam.point_output(U)\np = po['pk2_stress']",
    "def f():\n    '''Lee ``strain`` por el acceso.'''",
    "STRAIN_VARS = ('strain', 'green_lagrange_strain')",
    "s = el.point_output(U).get('pk2_stress')",
    "x = opciones.get(nombre)",
    "from solidum.core.point_strains import point_strains_from_output",
])
def test_la_prueba_sintactica_admite_el_acceso(codigo):
    assert not lecturas_de_deformacion(ast.parse(codigo), "x")


class _Espia(dict):
    """Resultado de una evaluación por punto que anota quién lee una clave de
    deformación (archivo y función del lector)."""
    lecturas: list = []

    def _anota(self, clave):
        if clave in CLAVES_DE_DEFORMACION:
            f = sys._getframe(2)
            _Espia.lecturas.append((Path(f.f_code.co_filename).resolve(), f.f_code.co_name))

    def __getitem__(self, clave):
        self._anota(clave)
        return super().__getitem__(clave)

    def get(self, clave, default=None):
        self._anota(clave)
        return super().get(clave, default)


DYN_YAML = """\
materials:
  - {id: 1, MATERIAL}
mesh_element: ELEMENT
KINmesh:
  structured: MESH
boundary_conditions_by_group:
  xmin: BC
tractions_by_group:
  xmax: {t: TRACTION}
solver: {type: NonlinearSolver, num_steps: 2}
output:
  file_name: m
  results: {frequency: all_steps, integration_points: true}
  history:
    columns:
      - {name: e, element: {ids: [3, 1, 2], var: strain, component: xx, reduce: mean}}
      - {name: E, element: {ids: [3, 1, 2], var: green_lagrange_strain, component: max_principal, reduce: max}}
"""
DYN_2D = {"MESH": "{x: {length: 2.0, n: 4}, y: {length: 0.5, n: 2}}", "BC": "{ux: 0.0, uy: 0.0}",
          "TRACTION": "[3.0e5, -2.0e5]"}
DYN_3D = {"MESH": "{x: {length: 2.0, n: 3}, y: {length: 0.5, n: 2}, z: {length: 0.4, n: 1}}",
          "BC": "{ux: 0.0, uy: 0.0, uz: 0.0}", "TRACTION": "[3.0e5, -2.0e5, 1.0e5]"}
VM_PS = "type: VonMises2D, E: 2.0e8, nu: 0.3, sigma_y: 4.0e5, H: 2.0e6, hypothesis: plane_stress"
DYN_CASES = [
    ("Quad4", VM_PS, "", DYN_2D, True), ("Quad4", VM_PS, "", DYN_2D, False),
    ("Quad4", VM_PS, "mesh_kinematics: total_lagrangian\n", DYN_2D, True),
    ("Quad8", VM_PS, "mesh_kinematics: total_lagrangian\n", DYN_2D, False),
    ("Hex8", "type: VonMises3D, E: 2.0e8, nu: 0.3, sigma_y: 4.0e5, H: 2.0e6", "", DYN_3D, True),
]


def test_en_ejecucion_nadie_lee_la_deformacion_fuera_del_acceso(tmp_path, monkeypatch):
    """Complemento dinámico de la prueba sintáctica (revisión del arquitecto del
    diff, respuesta 4: un subíndice sobre el parámetro de un auxiliar no se ve sin
    flujo de datos): los resultados de ``point_output``, ``gauss_state`` y
    ``compute_gauss_state`` anotan quién lee una clave de deformación al escribir
    la celda, la nube y la historia, en pequeñas deformaciones y TL, 2D y 3D, por
    familias y sueltos; sólo los productores, el acceso y las reevaluaciones de
    la celda pueden leerlas."""
    import solidum.math.assembly as assembly
    from solidum.core.element import Element as ElementBase
    from solidum.math.batch.family import Family

    def envolver(owner, name):
        original = owner.__dict__[name]

        def envuelto(*args, **kwargs):
            r = original(*args, **kwargs)
            return _Espia(r) if isinstance(r, dict) else r
        monkeypatch.setattr(owner, name, envuelto)

    envolver(ElementBase, "point_output")
    envolver(Family, "point_output")
    envolver(Family, "gauss_state")
    clases = {k for n in ElementRegistry.names() for k in ElementRegistry.get(n).__mro__
              if "compute_gauss_state" in k.__dict__}
    for k in clases:
        envolver(k, "compute_gauss_state")
    permitidos = _productores()
    vtk = (PAQUETE / "utils" / "vtk_exporter.py").resolve()
    celda = {(vtk, f) for (rel, f) in EXCEPCIONES if rel == "utils/vtk_exporter.py"}
    _Espia.lecturas = []
    for k, (element, material, kin, dims, batch) in enumerate(DYN_CASES):
        monkeypatch.setattr(assembly, "BATCH_ASSEMBLY_DEFAULT", batch)
        texto = (DYN_YAML.replace("MATERIAL", material).replace("ELEMENT", element)
                 .replace("KIN", kin))
        for clave, valor in dims.items():
            texto = texto.replace(clave, valor)
        carpeta = tmp_path / str(k)
        carpeta.mkdir()
        (carpeta / "m.yaml").write_text(texto, encoding="utf-8")
        solidum.load_yaml(carpeta / "m.yaml").solve(write_output=True)
    malas = sorted({(a.name, f) for a, f in _Espia.lecturas
                    if a not in permitidos and (a, f) not in celda})
    assert not malas, f"lecturas de la deformación fuera del acceso: {malas}"
    # No vacuidad: la prueba ve las lecturas del acceso, de la regla y de la celda.
    vistos = {(a.name, f) for a, f in _Espia.lecturas}
    assert ("element.py", "output_point_strains") in vistos
    assert any(a == "point_strains.py" for a, _ in vistos)
    assert {("vtk_exporter.py", "_element_cell_fields"),
            ("vtk_exporter.py", "_family_cell_fields")} <= vistos


# ---------------------------------------------------------------------------
# 6. Contrato
# ---------------------------------------------------------------------------

def test_la_plantilla_no_se_puede_redefinir():
    Quad4 = ElementRegistry.get("Quad4")
    with pytest.raises(TypeError, match="output_point_strains"):
        type("Quad4Propio", (Quad4,), {"output_point_strains": lambda self, U, trial=False: None})


def test_fuera_de_los_solidos_es_error():
    mat = MaterialRegistry.create("Elastic1D", E=2.0e11)
    Truss2D = ElementRegistry.get("Truss2D")
    from solidum.core.node import Node
    el = Truss2D(1, [Node(1, [0.0, 0.0]), Node(2, [1.0, 0.0])], mat, A=1.0e-3)
    k = 0
    for node in el.nodes:
        for dof in node.dofs:
            node.dofs[dof] = k
            k += 1
    with pytest.raises(NotImplementedError, match="deformación de sólido"):
        el.output_point_strains(np.zeros(k))
    from solidum.registry import ThermalMaterialRegistry
    tm = ThermalMaterialRegistry.create("ThermalConduction", k=np.eye(2) * 40.0, dim=2)
    dom = _domain_of("Quad4Thermal", tm, n_copies=3)
    asm = Assembler(dom, batch=True)
    asm.assemble_non_linear_system(np.zeros(dom.total_dofs))
    fam = family_of(next(iter(dom.elements.values())))
    assert fam is not None
    with pytest.raises(NotImplementedError, match="has_point_strain_output"):
        fam.output_point_strains(np.zeros(dom.total_dofs))
    el_t = next(iter(dom.elements.values()))
    with pytest.raises(NotImplementedError, match="deformación de sólido"):
        el_t.output_point_strains(np.zeros(dom.total_dofs))


def test_los_arreglos_son_de_solo_lectura():
    _, _, fam, U = _loaded("Quad4", "VonMises2D-plane_stress", n_copies=2)
    for ps in (fam.output_point_strains(U), fam.elements[0].output_point_strains(U)):
        assert not ps.strain.flags.writeable
        assert not ps.green_lagrange.flags.writeable
        with pytest.raises(ValueError):
            ps.strain[0, 0] = 1.0


def test_una_medida_de_esfuerzo_desconocida_es_error_en_la_historia():
    """Revisión del arquitecto del diff, hallazgo 7: nunca Cauchy en su lugar."""
    from solidum.utils.output_writer import _converted_stress
    po = {"stress": np.ones((1, 6)), "pk2_stress": 2 * np.ones((1, 6))}
    assert _converted_stress(po, "stress")[0, 0] == 1.0
    assert _converted_stress(po, "pk2_stress")[0, 0] == 2.0
    with pytest.raises(ValueError, match="desconocido"):
        _converted_stress(po, "kirchhoff_stress")


def test_la_plantilla_esta_en_la_lista_de_metodos_finales():
    from solidum.core.element import _FINAL_METHODS
    assert "output_point_strains" in _FINAL_METHODS
    assert Element.output_point_strains.__qualname__ == "Element.output_point_strains"
