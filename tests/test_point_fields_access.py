"""Acceso único a las medidas por punto de la salida de los sólidos (serie H3).

Planes: ``informes/analisis/plan_acceso_deformacion_2026-12-17.md`` (la
deformación) y ``informes/analisis/plan_esfuerzo_seis_2026-12-17.md`` (el
gemelo de seis componentes del esfuerzo y el acceso de las dos medidas,
``output_point_fields``), cada uno en su versión tras la revisión del
arquitecto. Propiedades:

1. Familia = suelto en cada sólido de pequeñas deformaciones por lotes y en cada
   material, para el esfuerzo (σ_zz del material) y la deformación (``ε_zz``,
   ``NaN`` donde no la da), con lecturas confirmadas y de prueba distintas
   (plasticidad que avanza). Los TL, en los gemelos de
   ``test_solid_tl_batch_output.compare`` (todas las casillas del despacho).
2. Trozos: con el presupuesto mínimo (un elemento por trozo) y con filas
   desordenadas, repetidas o vacías, los mismos bits que el total; un espía
   comprueba que ninguna evaluación pasa de ``output_chunk`` elementos. Una
   evaluación del esfuerzo de salida por lectura de las dos medidas.
3. El VTK por celda es función pura de ``(dominio, U)``: exportado en un ``U``
   lejos del registro, ``Epsilon_ZZ`` y ``Sigma_ZZ`` son las exactas, y no
   depende de ``trial`` (las variables confirmadas, también en una exportación
   de prueba).
4. La nube y la historia leen el acceso (también el esfuerzo en deformación
   plana con plasticidad, donde σ_zz ≠ 0 y depende de ``trial``).
5. Prueba sintáctica, con su complemento dinámico: nadie fuera de los
   productores forma las medidas por punto de un sólido por su cuenta (ni
   completa σ_zz o ε_zz, ni elige Cauchy o PK2, ni pide el esfuerzo crudo de un
   sólido).
6. Contrato: plantilla final, banderas sin valor por omisión, error fuera de los
   sólidos, arreglos de sólo lectura, tabla única de las medidas. (El barrido
   del registro, con los módulos de usuario, está en la batería de
   ``test_element_contract_sweep.TestDeformacionDeSalida``.)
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
from solidum.core.point_fields import PointFields, PointStrains, PointStresses  # noqa: E402
from solidum.math.assembly import Assembler  # noqa: E402
from solidum.math.batch import family_of  # noqa: E402
from solidum.math.finite_strain import max_principal_strains  # noqa: E402
from solidum.registry import ElementRegistry, MaterialRegistry  # noqa: E402
from solidum.utils.vtk_exporter import STRAIN_COMPONENT_NAMES, STRAIN_PRINCIPAL_NAME  # noqa: E402
from solidum.utils.vtk_exporter import STRESS_COMPONENT_NAMES, VtkExporter  # noqa: E402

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


def _both(obj, U, *args):
    """Las dos medidas por el acceso (elemento: ``args = (trial,)``; familia:
    ``args = (rows, trial)``)."""
    return obj.output_point_fields(U, *args, stresses=True, strains=True)


def _by_hand(el, U, trial):
    """Las seis componentes del esfuerzo de salida de un sólido suelto de
    cinemática lineal, formadas a mano con el registro (``output_point_stresses``)
    y el acceso fuera del plano: la referencia de la regla."""
    sig = [np.asarray(s, dtype=float) for s in el.output_point_stresses(U, trial)]
    out = np.zeros((len(sig), 6))
    for g, s in enumerate(sig):
        if s.size == 3:
            out[g, [0, 1, 3]] = s
            out[g, 2] = el.point_out_of_plane_stress(g, s, trial)
        else:
            out[g] = s
    return out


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
    from solidum.core.point_quantity import has_solid_point_output
    out = []
    for name in ElementRegistry.names():
        cls = ElementRegistry.get(name)
        if (not cls.__module__.startswith("solidum.user.") and has_solid_point_output(cls)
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
    per_trial, szz = {}, {}
    for trial in (False, True):
        pf = _both(fam, V, None, trial)
        assert isinstance(pf, PointFields)
        ps, st = pf.strain_measures, pf.stress_measures
        assert isinstance(ps, PointStrains) and isinstance(st, PointStresses)
        assert ps.planar == (fam.n_sigma == 3)
        assert ps.strain.shape == st.stress.shape == (fam.n_elements * n_gp, 6)
        assert ps.green_lagrange is ps.strain           # cinemática lineal: E = ε
        assert st.pk2 is st.stress                      # cinemática lineal: S = σ
        for i, el in enumerate(fam.elements):
            r = slice(i * n_gp, (i + 1) * n_gp)
            ref = _both(el, V, trial)
            assert ref.strain_measures.planar == ps.planar
            _close(ref.strain_measures.strain, ps.strain[r])
            _close(ref.stress_measures.stress, st.stress[r])
            # La regla, frente a las seis formadas a mano con el registro.
            _close(_by_hand(el, V, trial), st.stress[r])
        per_trial[trial] = ps.strain
        szz[trial] = st.stress[:, 2]
    # Las componentes del plano no dependen de trial (cinemática de U)...
    _close(per_trial[False][:, [0, 1, 3, 4, 5]], per_trial[True][:, [0, 1, 3, 4, 5]], 0.0)
    if mat_key == "VonMises2D-plane_stress":
        # ...y ε_zz sí: la prueba de trial actúa (plasticidad que avanza).
        assert not np.allclose(per_trial[False][:, 2], per_trial[True][:, 2], rtol=1e-6)
        assert np.all(szz[False] == 0.0)
    if mat_key == "VonMises2D-plane_strain":
        # σ_zz ≠ 0 y depende de trial: las mutaciones «σ_zz = 0» y «confirmadas
        # en vez de prueba» actúan aquí (revisión del plan, hallazgo 3).
        assert np.all(szz[True] != 0.0)
        assert not np.allclose(szz[False], szz[True], rtol=1e-6)
    if mat_key in ("IsotropicDamage2D", "Orthotropic2D"):
        assert np.all(np.isnan(per_trial[False][:, 2]))   # el material no la da: NaN, no 0
    if mat_key.endswith("plane_strain"):
        assert np.all(per_trial[False][:, 2] == 0.0)


# ---------------------------------------------------------------------------
# 2. Trozos, filas desordenadas y vacías; una evaluación
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mat_key", ["VonMises2D-plane_stress", "VonMises2D-plane_strain"])
def test_trozos_y_filas_desordenadas_dan_los_mismos_bits(mat_key):
    _, _, fam, U = _loaded("Quad8", mat_key, n_copies=6)
    _, _, fam1, _ = _loaded("Quad8", mat_key, n_copies=6, batch_memory_budget=1)
    assert fam1.output_chunk == 1 and fam.output_chunk == fam.n_elements
    V = 1.5 * U
    n_gp = fam.n_gp
    rng = np.random.default_rng(4)
    rows = rng.permutation(fam.n_elements * n_gp)[:17]
    rows = np.concatenate([rows, rows[:3]])               # repetidas también
    for trial in (False, True):
        # Dominio distinto (otra copia de la malla aleatoria): sólo comparar
        # cada familia consigo misma.
        for f in (fam, fam1):
            full = _both(f, V, None, trial)
            part = _both(f, V, rows, trial)
            np.testing.assert_array_equal(part.strain_measures.strain, full.strain_measures.strain[rows])
            np.testing.assert_array_equal(part.stress_measures.stress, full.stress_measures.stress[rows])
    empty = _both(fam, V, np.array([], dtype=np.int64), False)
    assert empty.strain_measures.strain.shape == empty.stress_measures.stress.shape == (0, 6)
    assert empty.strain_measures.planar


def test_presupuesto_minimo_da_los_mismos_bits_que_un_solo_trozo():
    """La misma familia con dos presupuestos: un trozo o uno por elemento (dos
    copias del mismo dominio virgen, para que el estado confirmado sea el mismo)."""
    import copy
    cls = ElementRegistry.get("Quad4")
    mat = _materials_for(cls.STRAIN_DIM)["VonMises2D-plane_strain"]
    dom0 = _domain_of("Quad4", mat, n_copies=5)
    U = _field(dom0, 1.0e-2)
    out = {}
    for budget in (None, 1):
        dom = copy.deepcopy(dom0)
        asm = Assembler(dom, batch=True, batch_memory_budget=budget)
        asm.assemble_non_linear_system(U)
        asm.commit_all_states()
        fam = family_of(next(iter(dom.elements.values())))
        pf = _both(fam, 1.3 * U, None, False)
        out[budget] = (fam.output_chunk, pf.strain_measures.strain, pf.stress_measures.stress)
        asm.invalidate()
    assert out[None][0] == 5 and out[1][0] == 1
    np.testing.assert_array_equal(out[None][1], out[1][1])
    np.testing.assert_array_equal(out[None][2], out[1][2])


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
    _both(fam, U, None, False)
    exp = VtkExporter(dom)
    exp.export(str(tmp_path / "c.vtu"), U)
    exp.export_integration_points(str(tmp_path / "p.vtu"), U)
    assert len(sizes) >= 3 * fam.n_elements
    assert max(sizes) <= fam.output_chunk == 1


def test_con_base_capturada_tampoco_pasa_de_output_chunk(monkeypatch, tmp_path):
    """Perturbación estática (base capturada; la salida de la rama fuera del
    registro): el esfuerzo de salida de las familias también va por trozos
    (revisión del arquitecto del diff, hallazgo 2)."""
    from solidum.math.batch import family as family_mod
    from solidum.math.batch.family import Family
    monkeypatch.setattr(family_mod, "BATCH_MEMORY_BUDGET_BYTES", 1)
    sizes = []
    original = Family._gauss_points

    def spy(self, U_, elements):
        sizes.append((self.n_elements if elements is None else len(elements), self.output_chunk))
        return original(self, U_, elements)

    monkeypatch.setattr(Family, "_gauss_points", spy)
    _run_branch(tmp_path)
    assert sizes and all(chunk == 1 for _, chunk in sizes)
    assert max(n for n, _ in sizes) == 1


def _run_branch(tmp_path, batch=True, monkeypatch=None, cls="Quad4"):
    """Placa en esfuerzo plano de elementos ``cls``: etapa no lineal y
    perturbación estática lineal (base capturada) con la nube de puntos en
    cada paso y una columna de esfuerzo en la historia."""
    import textwrap
    from test_static_perturbation_output import _placa_yaml
    if monkeypatch is not None:
        import solidum.math.assembly as assembly
        monkeypatch.setattr(assembly, "BATCH_ASSEMBLY_DEFAULT", batch)
    mat = ("{id: 1, type: VonMises2D, E: 2.0e8, nu: 0.3, sigma_y: 4.0e5, H: 2.0e6, "
           "hypothesis: plane_stress}")
    texto, tip, derecha = _placa_yaml(mat, cls=cls)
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
          history:
            columns:
              - {{name: s, element: {{ids: [1, 5, 9], var: stress, component: xx}}}}
        """)
    path = tmp_path / "m.yaml"
    path.write_text(texto, encoding="utf-8")
    return solidum.load_yaml(path).solve(write_output=True)


@pytest.mark.parametrize("cls", ["Quad4", "Quad4TL"])
@pytest.mark.parametrize("batch", [True, False])
def test_la_nube_evalua_una_vez_el_esfuerzo_de_salida(tmp_path, monkeypatch, batch, cls):
    """Revisiones del arquitecto del plan del gemelo del esfuerzo (hallazgos 10
    y 12) y de su diff (hallazgos 2 y 5).

    En cada nube de puntos, **una** evaluación del esfuerzo de salida por
    familia o por elemento suelto (``output_point_stresses``), con la que se
    forman σ_zz y ε_zz. La cinemática de ε es aparte: sin base, una corrida del
    kernel (o de ``compute_gauss_state``) por trozo o elemento; con la base
    capturada de la perturbación, dos (ε y la reevaluación del esfuerzo fuera
    del registro; antes, tres). Un elemento que convierte su estado (TL) pide
    **una** ``point_output`` por familia o por elemento y no pasa por el acceso.
    Una columna de esfuerzo de la historia no paga la deformación: sin base,
    ninguna corrida del kernel; con la base, sólo la del esfuerzo."""
    from solidum.math.batch.family import Family
    from solidum.utils import output_writer, vtk_exporter
    cuentas: dict[str, list[dict]] = {"nube": [], "historia": []}
    activo: list[str] = []

    def contar(owner, name, clave):
        original = owner.__dict__[name]

        def envuelto(*args, **kwargs):
            if activo:
                ultima = cuentas[activo[-1]][-1]
                ultima[clave] = ultima.get(clave, 0) + 1
            return original(*args, **kwargs)
        monkeypatch.setattr(owner, name, envuelto)

    def contexto(owner, name, etiqueta):
        original = owner.__dict__[name]

        def envuelto(self, *args, **kwargs):
            if etiqueta == "historia" and self.var != "stress":
                return original(self, *args, **kwargs)
            cuentas[etiqueta].append({})
            activo.append(etiqueta)
            try:
                return original(self, *args, **kwargs)
            finally:
                activo.pop()
        monkeypatch.setattr(owner, name, envuelto)

    contar(Element, "output_point_stresses", "sigma_el")
    contar(Family, "output_point_stresses", "sigma_fam")
    contar(Element, "point_output", "po_el")
    contar(Family, "point_output", "po_fam")
    contar(Family, "_gauss_points", "kernel")
    clase = ElementRegistry.get(cls)
    for k in {k for k in clase.__mro__ if "compute_gauss_state" in k.__dict__}:
        contar(k, "compute_gauss_state", "gauss_el")
    # La construcción de la nube (el escritor la comprueba antes de escribirla;
    # ADR 0049, punto 12, paso 6a-ii).
    contexto(vtk_exporter.VtkExporter, "build_integration_points", "nube")
    contexto(output_writer._ElementProbe, "values", "historia")
    _run_branch(tmp_path, batch, monkeypatch, cls)
    nubes, historia = cuentas["nube"], cuentas["historia"]
    assert len(nubes) >= 4 and len(historia) >= 4
    n_el = 32                                               # la placa de _placa_yaml
    if cls == "Quad4TL":
        clave, esperado = ("po_fam", 1) if batch else ("po_el", n_el)
        assert all(c.get(clave) == esperado for c in nubes), nubes
        assert not any("sigma_el" in c or "sigma_fam" in c for c in nubes), nubes
        return
    if batch:
        assert all(c.get("sigma_fam") == 1 and "sigma_el" not in c for c in nubes), nubes
        kernel = sorted({c.get("kernel", 0) for c in nubes})
        kernel_h = sorted({c.get("kernel", 0) for c in historia})
    else:
        assert all(c.get("sigma_el") == n_el and "sigma_fam" not in c for c in nubes), nubes
        kernel = sorted({c.get("gauss_el", 0) // n_el for c in nubes})
        kernel_h = sorted({c.get("gauss_el", 0) for c in historia})
    # Nube: 1 en la etapa no lineal (ε), 2 en la rama (ε y σ fuera del registro).
    assert kernel == [1, 2], nubes
    # Historia de esfuerzo: 0 sin base; con la base, sólo la reevaluación del
    # esfuerzo de sus 3 elementos (1 trozo, o 3 elementos sueltos).
    assert kernel_h == [0, 1 if batch else 3], historia


def test_pedir_un_elemento_no_reserva_memoria_que_crezca_con_la_familia():
    """Las filas de un elemento: el pico de memoria es el mismo con 50 y con 400
    elementos en la familia; reunir ``U`` de toda la familia añadiría
    ``8·n_dof·N`` bytes (revisión del arquitecto del diff, hallazgo 1)."""
    import tracemalloc
    picos = {}
    for N in (50, 400):
        _, _, fam, U = _loaded("Quad8", "VonMises2D-plane_stress", n_copies=N)
        rows = np.arange(fam.n_gp)
        _both(fam, U, rows, False)                          # calentamiento
        tracemalloc.start()
        tracemalloc.reset_peak()
        _both(fam, U, rows, False)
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
  - {id: 1, type: MAT, E: E_MOD, nu: NU, hypothesis: HYPEXTRA}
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
CELL_CASES = [("Elastic2D", "plane_stress", ""),
              ("VonMises2D", "plane_stress", ", sigma_y: 1.0e9, H: 1.0e8"),
              ("Elastic2D", "plane_strain", ""),
              ("VonMises2D", "plane_strain", ", sigma_y: 1.0e9, H: 1.0e8")]


@pytest.mark.parametrize("mat,hyp,extra", CELL_CASES)
def test_la_celda_es_funcion_pura_de_U(tmp_path, mat, hyp, extra):
    """Estado confirmado en ``U = 0``; exportación en un ``U`` afín, lejos del
    registro (elástico en los dos materiales), por familias y elemento a
    elemento. En esfuerzo plano, ``Epsilon_ZZ = −ν/(1−ν)·(ε_xx + ε_yy)`` y
    ``Sigma_ZZ = 0``; en deformación plana, ``Epsilon_ZZ = 0`` y ``Sigma_ZZ =
    ν(σ_xx + σ_yy)``, con el ``Von_Mises`` del tensor completo. Con las ``zz``
    del registro (la mutación M-b de la revisión del plan) darían 0."""
    path = tmp_path / "m.yaml"
    text = (CELL_YAML.replace("MAT", mat).replace("E_MOD", repr(E_MOD)).replace("NU", repr(NU))
            .replace("HYP", hyp).replace("EXTRA", extra))
    path.write_text(text, encoding="utf-8")
    model = solidum.load_yaml(path)
    model.assembler.assemble_non_linear_system(np.zeros(model.domain.total_dofs))
    model.assembler.commit_all_states()
    H = np.array([[4.0e-4, 1.0e-4], [-2.0e-4, 1.0e-4]])
    U = np.zeros(model.domain.total_dofs)
    for node in model.domain.nodes.values():
        u = H @ np.asarray(node.coordinates, float)[:2]
        U[node.dofs["ux"]], U[node.dofs["uy"]] = u
    for tag in ("familias", "sueltos"):
        if tag == "sueltos":
            model.assembler.invalidate()
        else:
            assert model.assembler.families
        VtkExporter(model.domain).export(str(tmp_path / f"{tag}.vtu"), U)
        m = meshio.read(tmp_path / f"{tag}.vtu")
        cell = {k: np.concatenate([np.asarray(b, float) for b in m.cell_data[k]])
                for k in ("Epsilon_ZZ", "Sigma_XX", "Sigma_YY", "Sigma_ZZ", "Tau_XY",
                          "Von_Mises")}
        sxx, syy, sxy = cell["Sigma_XX"], cell["Sigma_YY"], cell["Tau_XY"]
        if hyp == "plane_stress":
            exact_ezz = -NU / (1 - NU) * (H[0, 0] + H[1, 1])
            exact_szz = np.zeros_like(sxx)
        else:
            exact_ezz = 0.0
            exact_szz = NU * (sxx + syy)
            assert np.all(np.abs(exact_szz) > 0.0)
        np.testing.assert_allclose(cell["Epsilon_ZZ"], exact_ezz, rtol=1e-12, atol=0.0,
                                   err_msg=tag)
        np.testing.assert_allclose(cell["Sigma_ZZ"], exact_szz, rtol=1e-12, atol=1e-9,
                                   err_msg=tag)
        szz = exact_szz
        vm = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                     + 3.0 * sxy ** 2)
        np.testing.assert_allclose(cell["Von_Mises"], vm, rtol=1e-12, err_msg=tag)


@pytest.mark.parametrize("batch", [True, False])
def test_la_celda_no_depende_de_trial(tmp_path, batch):
    """Revisión del plan del gemelo del esfuerzo, hallazgo 3: en un sólido de
    cinemática lineal, ``Sigma_*``, ``Von_Mises`` y ``Epsilon_*`` de la celda
    (y ``element_average_stress``) usan las variables confirmadas también en
    una exportación de prueba. VonMises2D en deformación plana, confirmado en
    ``U`` y de prueba en ``1.5·U``: σ_zz con las variables de prueba es
    distinta (lo comprueba la prueba), así que pasar ``trial`` a la regla de la
    celda la rompe."""
    from solidum.utils.vtk_exporter import element_average_stress
    dom, asm, fam, U = _loaded("Quad4", "VonMises2D-plane_strain", n_copies=5)
    if not batch:
        asm.invalidate()
    V = 1.5 * U
    el = next(iter(dom.elements.values()))
    sig = [np.asarray(s, float) for s in el.output_point_stresses(V, False)]
    assert not np.isclose(el.point_out_of_plane_stress(0, sig[0], False),
                          el.point_out_of_plane_stress(0, sig[0], True), rtol=1e-6)
    campos = {}
    for trial in (False, True):
        VtkExporter(dom).export(str(tmp_path / f"c{trial}.vtu"), V, trial=trial)
        m = meshio.read(tmp_path / f"c{trial}.vtu")
        campos[trial] = {k: np.concatenate([np.asarray(b, float) for b in m.cell_data[k]])
                         for k in (*STRESS_COMPONENT_NAMES, "Von_Mises", *STRAIN_COMPONENT_NAMES)}
    for k in campos[False]:
        np.testing.assert_array_equal(campos[False][k], campos[True][k], err_msg=k)
    for e in dom.elements.values():
        np.testing.assert_array_equal(element_average_stress(e, V, trial=False),
                                      element_average_stress(e, V, trial=True))


# ---------------------------------------------------------------------------
# 4. La nube y la historia leen el acceso
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("batch", [True, False])
@pytest.mark.parametrize("mat_key", ["VonMises2D-plane_stress", "VonMises2D-plane_strain"])
def test_la_nube_escribe_el_acceso_punto_a_punto(tmp_path, batch, mat_key):
    """Con el estado de prueba distinto del confirmado (``trial=True``): cada
    punto de la nube es el de ``output_point_fields`` de su elemento (σ en seis
    componentes, con σ_zz ≠ 0 en deformación plana, y ε), con la principal de
    ``max_principal_strains`` y la bandera del plano."""
    dom, asm, fam, U = _loaded("Quad4", mat_key, n_copies=5)
    if not batch:
        asm.invalidate()
    V = 1.5 * U
    VtkExporter(dom).export_integration_points(str(tmp_path / "p.vtu"), V, trial=True)
    pd = meshio.read(tmp_path / "p.vtu").point_data
    ids = np.asarray(pd["Element_Id"]).astype(int)
    point = np.asarray(pd["Point"]).astype(int)
    e6 = np.column_stack([pd[n] for n in STRAIN_COMPONENT_NAMES])
    s6 = np.column_stack([pd[n] for n in STRESS_COMPONENT_NAMES])
    for el in dom.elements.values():
        ref = _both(el, V, True)
        mine = np.flatnonzero(ids == el.id)
        mine = mine[np.argsort(point[mine])]
        _close(ref.strain_measures.strain, e6[mine])
        _close(ref.stress_measures.stress, s6[mine])
        _close(_by_hand(el, V, True), s6[mine])
        _close(max_principal_strains(ref.strain_measures.strain, ref.strain_measures.planar),
               pd[STRAIN_PRINCIPAL_NAME][mine])


HIST_YAML = """\
materials:
  - {id: 1, type: VonMises2D, E: 2.0e8, nu: 0.3, sigma_y: 4.0e5, H: 2.0e6, hypothesis: HYP}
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
      - {name: sxx, element: {ids: [9, 2, 14, 5], var: stress, component: xx, reduce: mean}}
      - {name: szz, element: {ids: [9, 2, 14, 5], var: stress, component: zz, reduce: max}}
      - {name: svm, element: {ids: [9, 2, 14, 5], var: stress, component: mises, reduce: max}}
      - {name: smax, element: {ids: [9, 2, 14, 5], var: stress, component: max_principal, reduce: min}}
      - {name: Szz, element: {ids: [9, 2, 14, 5], var: pk2_stress, component: zz, reduce: min}}
"""


def _mises_y_principal(s6):
    T = np.zeros((s6.shape[0], 3, 3))
    T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = s6[:, 0], s6[:, 1], s6[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = s6[:, 3]
    T[:, 1, 2] = T[:, 2, 1] = s6[:, 4]
    T[:, 0, 2] = T[:, 2, 0] = s6[:, 5]
    dev = T - np.trace(T, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3.0
    return np.sqrt(1.5 * np.einsum("pij,pij->p", dev, dev)), np.linalg.eigvalsh(T)[:, -1]


@pytest.mark.parametrize("batch", [True, False])
@pytest.mark.parametrize("hyp", ["plane_stress", "plane_strain"])
def test_la_historia_lee_el_acceso_con_ids_desordenados(tmp_path, monkeypatch, batch, hyp):
    import solidum.math.assembly as assembly
    monkeypatch.setattr(assembly, "BATCH_ASSEMBLY_DEFAULT", batch)
    path = tmp_path / "m.yaml"
    path.write_text(HIST_YAML.replace("HYP", hyp), encoding="utf-8")
    model = solidum.load_yaml(path)
    result = model.solve(write_output=True)
    assert bool(model.assembler.families) == batch
    with open(tmp_path / "m_historia.csv", encoding="utf-8") as f:
        row = list(csv.DictReader(f))[-1]
    els = [model.domain.elements[i] for i in (9, 2, 14, 5)]
    parts = [_both(el, result.U, False) for el in els]
    e6 = np.vstack([p.strain_measures.strain for p in parts])
    s6 = np.vstack([np.vstack([_by_hand(el, result.U, False)]) for el in els])
    _close(np.vstack([p.stress_measures.stress for p in parts]), s6)
    vm, smax = _mises_y_principal(s6)
    expected = {"exx": e6[:, 0].mean(), "gxy": e6[:, 3].min(),
                "emax": max_principal_strains(e6, True).max(),
                "emin": max_principal_strains(e6, True).min(), "Exx": e6[:, 0].max(),
                "sxx": s6[:, 0].mean(), "szz": s6[:, 2].max(), "svm": vm.max(),
                "smax": smax.min(), "Szz": s6[:, 2].min()}
    if hyp == "plane_strain":
        assert np.all(s6[:, 2] != 0.0)
    for k, v in expected.items():
        # El CSV guarda 10 cifras significativas.
        assert float(row[k]) == pytest.approx(v, rel=1e-9, abs=1e-15), k


def test_la_principal_de_la_historia_es_la_del_plano_en_2d():
    """Compresión en el plano con ε_zz > 0: la mayor principal de la
    deformación en la historia es la del tensor del plano (bandera ``planar``),
    no la ε_zz; en 3D, la del tensor completo. La del esfuerzo es siempre la
    del tensor completo (con σ_zz)."""
    from solidum.utils.output_writer import _point_component
    e6 = np.array([[-2.0e-3, -1.0e-3, 9.0e-4, 4.0e-4, 0.0, 0.0]])
    plano = PointFields(None, PointStrains(e6, e6, True))
    T = np.array([[-2.0e-3, 2.0e-4], [2.0e-4, -1.0e-3]])
    assert _point_component([plano], "strain", "max_principal")[0] == pytest.approx(
        np.linalg.eigvalsh(T)[-1], rel=1e-14)
    solido = PointFields(None, PointStrains(e6, e6, False))
    assert _point_component([solido], "strain", "max_principal")[0] == pytest.approx(
        9.0e-4, rel=1e-14)
    assert _point_component([plano], "strain", "xy")[0] == 4.0e-4       # engineering, como el VTK
    s6 = np.array([[-2.0e6, -1.0e6, 9.0e5, 4.0e5, 0.0, 0.0]])
    esfuerzo = PointFields(PointStresses(s6, 2.0 * s6), None)
    assert _point_component([esfuerzo], "stress", "max_principal")[0] == pytest.approx(9.0e5,
                                                                                    rel=1e-14)
    assert _point_component([esfuerzo], "pk2_stress", "zz")[0] == 1.8e6


def test_las_barras_de_la_historia_son_el_tensor_uniaxial():
    """Una sola función de componentes (revisión del plan, hallazgo 11): el
    esfuerzo axial entra como ``[σ, 0, 0, 0, 0, 0]``; Von Mises = |σ| y la
    principal mayor, max(σ, 0)."""
    from solidum.utils.output_writer import _axial_six, _stress_component
    s = np.array([3.0e8, -2.0e8])
    six = _axial_six(s)
    np.testing.assert_array_equal(_stress_component(six, "xx"), s)
    np.testing.assert_allclose(_stress_component(six, "mises"), np.abs(s), rtol=1e-15)
    np.testing.assert_allclose(_stress_component(six, "max_principal"), [3.0e8, 0.0],
                               rtol=1e-15, atol=1e-7)
    with pytest.raises(ValueError, match="desconocida"):
        _stress_component(six, "tresca")


def test_la_historia_rechaza_un_esfuerzo_que_no_sabe_leer():
    """Revisiones del arquitecto del plan (hallazgo 5) y del diff (hallazgos 1
    y 7): la rama de la historia va por el predicado. Un elemento N+1 con
    esfuerzo de 3 componentes sin ``compute_gauss_state``, uno de 4
    (axisimétrico) o una barra que convierte su estado (Cauchy y PK2) no
    tienen regla con que leerse: error que dice qué falta, no σ_zz = 0 ni el
    registro con la etiqueta de Cauchy en silencio. Una barra que guarda su
    esfuerzo sí entra."""
    from types import SimpleNamespace
    from solidum.utils.output_writer import _supports
    # El problema que devuelve la comprobación de la columna (al leer el
    # archivo, ADR 0049, paso 5b), con el texto de lo que falta.
    estado = SimpleNamespace(num_ip=4)
    membrana = SimpleNamespace(STRAIN_DIM=3, id=7, state=estado)
    assert "defina compute_gauss_state" in _supports(membrana, "stress", "xx")[1]
    axisimetrico = SimpleNamespace(STRAIN_DIM=4, id=9, state=estado,
                                   compute_gauss_state=lambda U: None)
    assert "Voigt de 3 o 6 componentes" in _supports(axisimetrico, "stress", "xx")[1]
    barra_tl = SimpleNamespace(STRAIN_DIM=1, id=10, state=SimpleNamespace(num_ip=1),
                               compute_point_output=lambda U, trial=False: {})
    assert "convierte su estado" in _supports(barra_tl, "stress", "xx")[1]
    barra = SimpleNamespace(STRAIN_DIM=1, id=8, state=SimpleNamespace(num_ip=1))
    assert _supports(barra, "stress", "xx") == (True, None)


def test_todo_esfuerzo_por_punto_es_de_solido_o_axial_guardado():
    """Barrido del registro (con los módulos de usuario): toda clase de
    magnitud ``STRAIN`` con esfuerzo por punto es un sólido de la salida
    (la historia la lee por el acceso), o tiene una componente y no convierte
    su estado (la lee del registro). Un N+1 fuera de la partición obliga a
    decidir su regla en vez de pasar en silencio (revisiones del arquitecto
    del plan, hallazgo 5, y del diff, hallazgo 1)."""
    from solidum.core.element import converts_own_state
    from solidum.core.point_quantity import (
        STRAIN,
        has_point_stress_output,
        has_solid_point_output,
        point_quantity,
    )
    from test_constitutive_hooks import _cargar_modulos_de_usuario
    _cargar_modulos_de_usuario()
    solidos = axiales = 0
    for name in ElementRegistry.names():
        cls = ElementRegistry.get(name)
        q = point_quantity(cls)
        if not (q.kind == STRAIN and has_point_stress_output(cls)):
            continue
        if has_solid_point_output(cls):
            solidos += 1
        else:
            assert q.dim == 1 and not converts_own_state(cls), name
            axiales += 1
    assert solidos >= 20 and axiales >= 5


# ---------------------------------------------------------------------------
# 5. Prueba sintáctica: nadie forma las medidas por punto por su cuenta
# ---------------------------------------------------------------------------

#: Evaluaciones por punto cuyo resultado sólo se lee con las claves admitidas.
FUENTES = frozenset({"point_output", "compute_point_output", "linearized_point_output",
                     "gauss_state", "compute_gauss_state"})
#: Claves admitidas sobre esos resultados: las medidas de los sólidos van por
#: el acceso o la regla (Cauchy y PK2 de una point_output, por
#: point_stresses_from_output; revisión del plan del gemelo del esfuerzo,
#: hallazgo 1); queda F (los ángulos de la nube) y lo que no es de sólidos.
ADMITIDAS = frozenset({"F", "flux", "grad_T", "points_natural", "points_global"})
#: Nombres de la regla que sólo usan los productores, el acceso y las
#: reevaluaciones de la celda (excepciones nombradas): con ellos se formaría
#: una medida con una evaluación propia (revisión del arquitecto del diff del
#: acceso a la deformación, respuesta 4).
NOMBRES_DE_LA_REGLA = frozenset({"point_out_of_plane_strain", "points_out_of_plane_strain",
                                 "point_out_of_plane_stress", "points_out_of_plane_stress",
                                 "POINT_OUTPUT_OUT_OF_PLANE_KEYS", "element_point_strains",
                                 "family_point_strains", "element_point_stresses",
                                 "family_point_stresses", "strain_six", "stress_six"})
#: Claves que nadie lee fuera de los productores y de la celda, de ningún
#: diccionario.
CLAVES_PROHIBIDAS = frozenset({"strain", "green_lagrange_strain", "strain_zz",
                               "green_lagrange_strain_zz", "stress_zz", "pk2_stress_zz"})
#: Las claves de las medidas que anota el espía dinámico.
CLAVES_DE_MEDIDA = CLAVES_PROHIBIDAS | {"stress", "pk2_stress"}
#: (archivo, función): reevaluaciones de la celda VTK, función pura de U
#: (revisión del arquitecto del plan del acceso a la deformación, hallazgo 1):
#: forman sus medidas con la regla única desde su propia evaluación.
EXCEPCIONES = {
    ("utils/vtk_exporter.py", "_element_cell_fields"): "celda VTK: reevaluación en U",
    ("utils/vtk_exporter.py", "_family_cell_fields"): "celda VTK: reevaluación en U",
    ("utils/vtk_exporter.py", "element_average_stress"): "celda y Von_Mises del texto: "
                                                        "reevaluación en U",
}
#: (archivo, función): los únicos lectores del esfuerzo crudo por punto
#: (``output_point_stresses``) fuera de los productores, de lo que no es un
#: sólido (revisión del plan del gemelo del esfuerzo, hallazgo 1).
LECTORES_DEL_ESFUERZO_CRUDO = {
    ("utils/vtk_exporter.py", "_interface_points"): "tracción de las interfaces en la nube",
    ("utils/output_writer.py", "_interface_values"): "tracción de las interfaces en la historia",
    ("utils/output_writer.py", "_axial_stresses"): "esfuerzo de barras y cables en la historia",
}
ESFUERZO_CRUDO = "output_point_stresses"


def lecturas_por_punto(arbol: ast.AST, origen: str, regla=frozenset(),
                       crudo=frozenset()) -> list[str]:
    """Formas de formar las medidas por punto de un sólido fuera del acceso,
    como ``origen:línea``: (1) los nombres de la regla; (2) un subíndice con una
    clave prohibida; (3) sobre el resultado de una evaluación por punto (la
    llamada o un nombre asignado desde ella en la misma función), un subíndice
    no constante o con una clave no admitida; (4) el esfuerzo crudo por punto.
    Las funciones ``regla`` no se miran en (1)-(3) y las ``crudo``, en (4)."""
    from test_constitutive_hooks import _docstrings
    docstrings = _docstrings(arbol)
    sin_regla, sin_crudo = set(), set()
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if nodo.name in regla:
                sin_regla.update(id(n) for n in ast.walk(nodo))
            if nodo.name in crudo:
                sin_crudo.update(id(n) for n in ast.walk(nodo))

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
        if id(nodo) in docstrings:
            continue
        if id(nodo) not in sin_crudo:
            if isinstance(nodo, ast.Attribute) and nodo.attr == ESFUERZO_CRUDO:
                malas.append(f"{origen}:{nodo.lineno} pide {ESFUERZO_CRUDO}")
            elif (isinstance(nodo, ast.Constant) and isinstance(nodo.value, str)
                  and nodo.value == ESFUERZO_CRUDO):
                malas.append(f"{origen}:{nodo.lineno} nombra {ESFUERZO_CRUDO!r}")
        if id(nodo) in sin_regla:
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
            if constante and clave.value in CLAVES_PROHIBIDAS:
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
    fuera |= {(PAQUETE / p).resolve() for p in ("core/point_fields.py", "math/batch/family.py",
                                                "math/batch/_output_tl.py")}
    return fuera


def _permitidas(tabla, rel):
    return {f for a, f in tabla if a == rel}


def test_nadie_forma_las_medidas_por_punto_sin_el_acceso_unico():
    fuera = _productores()
    malas, vistos = [], 0
    for archivo in sorted(PAQUETE.rglob("*.py")):
        archivo = archivo.resolve()
        if archivo in fuera:
            continue
        vistos += 1
        rel = archivo.relative_to(PAQUETE).as_posix()
        malas += lecturas_por_punto(ast.parse(archivo.read_text(encoding="utf-8")), rel,
                                    _permitidas(EXCEPCIONES, rel),
                                    _permitidas(LECTORES_DEL_ESFUERZO_CRUDO, rel))
    assert not malas, ("Lea el esfuerzo y la deformación por punto de un sólido por "
                       "Element.output_point_fields o Family.output_point_fields (o, desde "
                       "una point_output que ya tiene, point_stresses_from_output y "
                       "point_strains_from_output):\n  " + "\n  ".join(malas))
    # No vacuidad: los lectores están en el alcance y cada excepción existe y
    # hace lo que excusa.
    assert vistos > 50
    for rel in ("utils/vtk_exporter.py", "utils/output_writer.py", "math/batch/postprocess.py"):
        assert (PAQUETE / rel).resolve() not in fuera
    for tabla in (EXCEPCIONES, LECTORES_DEL_ESFUERZO_CRUDO):
        for (rel, funcion), _ in tabla.items():
            arbol = ast.parse((PAQUETE / rel).read_text(encoding="utf-8"))
            funciones = [n for n in ast.walk(arbol)
                         if isinstance(n, ast.FunctionDef) and n.name == funcion]
            assert any(lecturas_por_punto(f, rel) for f in funciones), (rel, funcion)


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
    "from solidum.core.point_fields import family_point_strains",
    # Esfuerzo (revisión del plan del gemelo del esfuerzo, hallazgo 1).
    "s = el.point_output(U, trial)['stress']",
    "po = fam.point_output(U)\np = po['pk2_stress']",
    "s = el.point_output(U).get('pk2_stress')",
    "s = el.compute_gauss_state(U)['stress']",
    "def f():\n    gs = fam.gauss_state(U)\n    return gs['pk2_stress']",
    "z = el.point_out_of_plane_stress(g, s, trial)",
    "z = fam.points_out_of_plane_stress(s, rows, trial)",
    "s = fam.output_point_stresses(U, rows, trial)",
    "s = el.output_point_stresses(U, trial)",
    "f = getattr(el, 'output_point_stresses')",
    "z = gs['stress_zz']",
    "st = family_point_stresses(fam, sig, rows)",
    "from solidum.core.point_fields import stress_six",
])
def test_la_prueba_sintactica_detecta_cada_lectura_directa(codigo):
    assert lecturas_por_punto(ast.parse(codigo), "x")


@pytest.mark.parametrize("codigo", [
    "pf = el.output_point_fields(U, trial, stresses=True, strains=True)",
    "pf = fam.output_point_fields(U, rows, trial, stresses=False, strains=True)\ne = pf.strain_measures",
    "s = fam.gauss_state(U)['flux']",
    "f = el.point_output(U)['F']",
    "def f():\n    '''Lee ``strain`` y ``stress`` por el acceso.'''",
    "STRAIN_VARS = ('strain', 'green_lagrange_strain')",
    "STRESS_VARS = ('stress', 'pk2_stress')",
    "x = opciones.get(nombre)",
    "out = {'stress': s}\ny = out['stress']",
    "from solidum.core.point_fields import point_strains_from_output",
    "st = point_stresses_from_output(po)",
])
def test_la_prueba_sintactica_admite_el_acceso(codigo):
    assert not lecturas_por_punto(ast.parse(codigo), "x")


def test_las_excepciones_no_cruzan():
    """Una excepción de la celda no excusa el esfuerzo crudo, y un lector del
    esfuerzo crudo no excusa la regla."""
    codigo = ("def celda():\n    s = el.output_point_stresses(U)\n"
              "def lector():\n    z = el.point_out_of_plane_stress(0, s)\n")
    malas = lecturas_por_punto(ast.parse(codigo), "x", regla={"celda"}, crudo={"lector"})
    assert any("output_point_stresses" in m for m in malas)
    assert any("point_out_of_plane_stress" in m for m in malas)


class _Espia(dict):
    """Resultado de una evaluación por punto que anota quién lee una clave de
    las medidas (archivo y función del lector)."""
    lecturas: list = []

    def _anota(self, clave):
        if clave in CLAVES_DE_MEDIDA:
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
  text_export: {export: true, elements: all}
  history:
    columns:
      - {name: e, element: {ids: [3, 1, 2], var: strain, component: xx, reduce: mean}}
      - {name: E, element: {ids: [3, 1, 2], var: green_lagrange_strain, component: max_principal, reduce: max}}
      - {name: s, element: {ids: [3, 1, 2], var: stress, component: mises, reduce: max}}
      - {name: S, element: {ids: [3, 1, 2], var: pk2_stress, component: xx, reduce: min}}
"""
DYN_2D = {"MESH": "{x: {length: 2.0, n: 4}, y: {length: 0.5, n: 2}}", "BC": "{ux: 0.0, uy: 0.0}",
          "TRACTION": "[3.0e5, -2.0e5]"}
DYN_3D = {"MESH": "{x: {length: 2.0, n: 3}, y: {length: 0.5, n: 2}, z: {length: 0.4, n: 1}}",
          "BC": "{ux: 0.0, uy: 0.0, uz: 0.0}", "TRACTION": "[3.0e5, -2.0e5, 1.0e5]"}
VM_PS = "type: VonMises2D, E: 2.0e8, nu: 0.3, sigma_y: 4.0e5, H: 2.0e6, hypothesis: plane_stress"
VM_PE = "type: VonMises2D, E: 2.0e8, nu: 0.3, sigma_y: 4.0e5, H: 2.0e6, hypothesis: plane_strain"
DYN_CASES = [
    ("Quad4", VM_PS, "", DYN_2D, True), ("Quad4", VM_PE, "", DYN_2D, False),
    ("Quad4", VM_PS, "mesh_kinematics: total_lagrangian\n", DYN_2D, True),
    ("Quad8", VM_PS, "mesh_kinematics: total_lagrangian\n", DYN_2D, False),
    ("Hex8", "type: VonMises3D, E: 2.0e8, nu: 0.3, sigma_y: 4.0e5, H: 2.0e6", "", DYN_3D, True),
]


def test_en_ejecucion_nadie_lee_las_medidas_fuera_del_acceso(tmp_path, monkeypatch):
    """Complemento dinámico de la prueba sintáctica (revisión del arquitecto del
    diff del acceso a la deformación, respuesta 4: un subíndice sobre el
    parámetro de un auxiliar no se ve sin flujo de datos): los resultados de
    ``point_output``, ``gauss_state`` y ``compute_gauss_state`` anotan quién
    lee una clave de las medidas, y ``output_point_stresses`` anota quién lo
    llama (revisión del plan del gemelo del esfuerzo, hallazgo 1), al escribir
    la celda, la nube, la historia y el texto, en pequeñas deformaciones y TL,
    2D y 3D, por familias y sueltos; sólo los productores, el acceso, las
    reevaluaciones de la celda y los lectores del esfuerzo crudo nombrados
    pueden hacerlo."""
    import solidum.math.assembly as assembly
    from solidum.math.batch.family import Family

    def envolver(owner, name):
        original = owner.__dict__[name]

        def envuelto(*args, **kwargs):
            r = original(*args, **kwargs)
            return _Espia(r) if isinstance(r, dict) else r
        monkeypatch.setattr(owner, name, envuelto)

    crudos = []

    def espiar_crudo(owner):
        original = owner.__dict__[ESFUERZO_CRUDO]

        def envuelto(*args, **kwargs):
            f = sys._getframe(1)
            crudos.append((Path(f.f_code.co_filename).resolve(), f.f_code.co_name))
            return original(*args, **kwargs)
        monkeypatch.setattr(owner, ESFUERZO_CRUDO, envuelto)

    envolver(Element, "point_output")
    envolver(Family, "point_output")
    envolver(Family, "gauss_state")
    clases = {k for n in ElementRegistry.names() for k in ElementRegistry.get(n).__mro__
              if "compute_gauss_state" in k.__dict__}
    for k in clases:
        envolver(k, "compute_gauss_state")
    espiar_crudo(Element)
    espiar_crudo(Family)
    permitidos = _productores()
    celda = {((PAQUETE / rel).resolve(), f) for (rel, f) in EXCEPCIONES}
    lectores_crudos = {((PAQUETE / rel).resolve(), f) for (rel, f) in LECTORES_DEL_ESFUERZO_CRUDO}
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
    assert not malas, f"lecturas de las medidas fuera del acceso: {malas}"
    malas = sorted({(a.name, f) for a, f in crudos
                    if a not in permitidos and (a, f) not in lectores_crudos})
    assert not malas, f"esfuerzo crudo por punto fuera de sus lectores nombrados: {malas}"
    # No vacuidad: la prueba ve las lecturas del acceso, de la regla y de la celda.
    vistos = {(a.name, f) for a, f in _Espia.lecturas}
    assert ("element.py", "output_point_fields") in vistos
    assert any(a == "point_fields.py" for a, _ in vistos)
    assert {("vtk_exporter.py", "_element_cell_fields"),
            ("vtk_exporter.py", "_family_cell_fields"),
            ("vtk_exporter.py", "element_average_stress")} <= vistos
    assert {("element.py", "output_point_fields"),
            ("family.py", "output_point_fields")} <= {(a.name, f) for a, f in crudos}


# ---------------------------------------------------------------------------
# 6. Contrato
# ---------------------------------------------------------------------------

def test_la_plantilla_no_se_puede_redefinir():
    Quad4 = ElementRegistry.get("Quad4")
    with pytest.raises(TypeError, match="output_point_fields"):
        type("Quad4Propio", (Quad4,), {"output_point_fields": lambda self, U, trial=False: None})


def test_las_banderas_no_tienen_valor_por_omision():
    """Revisión del plan, hallazgo 12: una lectura de una sola medida no paga la
    otra por olvido; pedir ninguna es error."""
    _, _, fam, U = _loaded("Quad4", "VonMises2D-plane_stress", n_copies=2)
    el = fam.elements[0]
    for obj, args in ((fam, (None, False)), (el, (False,))):
        with pytest.raises(TypeError):
            obj.output_point_fields(U, *args)
        with pytest.raises(ValueError, match="al menos una medida"):
            obj.output_point_fields(U, *args, stresses=False, strains=False)
        solo = obj.output_point_fields(U, *args, stresses=True, strains=False)
        assert solo.strain_measures is None and solo.stress_measures is not None
        solo = obj.output_point_fields(U, *args, stresses=False, strains=True)
        assert solo.stress_measures is None and solo.strain_measures is not None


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
    for medidas in ({"stresses": True, "strains": False}, {"stresses": False, "strains": True}):
        with pytest.raises(NotImplementedError, match="output_point_stresses"):
            el.output_point_fields(np.zeros(k), **medidas)
    from solidum.registry import ThermalMaterialRegistry
    tm = ThermalMaterialRegistry.create("ThermalConduction", k=np.eye(2) * 40.0, dim=2)
    dom = _domain_of("Quad4Thermal", tm, n_copies=3)
    asm = Assembler(dom, batch=True)
    asm.assemble_non_linear_system(np.zeros(dom.total_dofs))
    fam = family_of(next(iter(dom.elements.values())))
    assert fam is not None
    with pytest.raises(NotImplementedError, match="has_solid_point_output"):
        fam.output_point_fields(np.zeros(dom.total_dofs), stresses=True, strains=False)
    el_t = next(iter(dom.elements.values()))
    with pytest.raises(NotImplementedError, match="esfuerzo ni deformación de sólido"):
        el_t.output_point_fields(np.zeros(dom.total_dofs), stresses=False, strains=True)


def test_los_arreglos_son_de_solo_lectura():
    _, _, fam, U = _loaded("Quad4", "VonMises2D-plane_stress", n_copies=2)
    for pf in (_both(fam, U, None, False), _both(fam.elements[0], U, False)):
        for a in (pf.strain_measures.strain, pf.strain_measures.green_lagrange, pf.stress_measures.stress,
                  pf.stress_measures.pk2):
            assert not a.flags.writeable
            with pytest.raises(ValueError):
                a[0, 0] = 1.0


def test_la_tabla_de_las_medidas_cubre_la_historia_y_rechaza_las_desconocidas():
    """Revisión del arquitecto del diff del acceso a la deformación, hallazgo 7,
    y del plan del gemelo del esfuerzo, hallazgo 2: cada variable por punto de
    la historia tiene su medida y su campo; una desconocida (o una medida que
    no se pidió) es error, nunca Cauchy o Almansi en su lugar."""
    from solidum.core.point_fields import POINT_FIELD_OF, point_field
    from solidum.utils.output_writer import _POINT_VARS
    assert set(POINT_FIELD_OF) == set(_POINT_VARS)
    s6, p6 = np.ones((1, 6)), 2.0 * np.ones((1, 6))
    e6, g6 = 3.0 * np.ones((1, 6)), 4.0 * np.ones((1, 6))
    pf = PointFields(PointStresses(s6, p6), PointStrains(e6, g6, False))
    esperado = {"stress": s6, "pk2_stress": p6, "strain": e6, "green_lagrange_strain": g6}
    for var in _POINT_VARS:
        assert point_field(pf, var) is esperado[var]
    for var in ("kirchhoff_stress", "log_strain"):
        with pytest.raises(ValueError, match="desconocida"):
            point_field(pf, var)
    with pytest.raises(ValueError, match="no trae strain_measures"):
        point_field(PointFields(PointStresses(s6, p6), None), "strain")


def test_el_esfuerzo_del_plano_sin_szz_es_error():
    """σ_zz la da todo material plano: completar sin ella sería un 0 falso."""
    from solidum.core.point_fields import stress_six, strain_six
    with pytest.raises(ValueError, match="σ_zz"):
        stress_six(np.ones((2, 3)))
    assert np.all(np.isnan(strain_six(np.ones((2, 3)))[:, 2]))   # ε_zz: NaN, no se sabe
    np.testing.assert_array_equal(stress_six(np.ones((2, 3)), [5.0, 6.0])[:, 2], [5.0, 6.0])


def test_la_plantilla_esta_en_la_lista_de_metodos_finales():
    from solidum.core.element import _FINAL_METHODS
    assert "output_point_fields" in _FINAL_METHODS
    assert "output_point_strains" not in _FINAL_METHODS
    assert Element.output_point_fields.__qualname__ == "Element.output_point_fields"
