"""Construir un solver no cambia el ensamblador ni el dominio (ADR 0049,
punto 6; paso 4; revisión del plan, K1 y K4).

Es contrato para todo solver registrado, también los de los módulos de
usuario: el lector del YAML construirá cada solver (raíz y etapas) sólo para
validarlo y lo descartará (fase vi), así que un constructor que ensamblara
cargas, numerara grados de libertad, leyera los apoyos o cambiara el
registro de cargas equivalentes cambiaría los resultados de las etapas
anteriores (hallazgo H1 del ADR: *medido*, el ``get_solver`` de antes cambiaba
las fuerzas internas de la etapa 1). Lo que sí puede llenarse son las cachés
que el ensamblador declara (``Assembler.CACHES``): se reconstruyen solas.

La comparación es la huella de todo ``vars()`` del ensamblador menos sus
cachés, del dominio (nodos, apoyos, restricciones, numeración), de cada
elemento y de los arreglos de estado de las familias por lotes, en dos
estados del modelo: recién leído y tras una etapa no lineal (con historia
confirmada). La tabla de solvers sale del registro con los módulos de
usuario cargados (``tests/_solvers_minimos.py``) y una prueba exige que
cubra todos.
"""
from __future__ import annotations

import hashlib
import textwrap
import weakref

import numpy as np
import pytest
import scipy.sparse as sp
import yaml

import solidum
from solidum.registry import SolverRegistry
from solidum.user import available_user_modules, load_user_module
from solidum.utils.yaml_parser import solver_kwargs

from _programa_principal import nombres_programa_principal
from _solvers_minimos import PARAMS, PARAMS_MODULOS

for _modulo in available_user_modules():
    load_user_module(_modulo)

MODELO = """\
materials:
  - {id: 1, type: Elastic2D, E: 10000.0, nu: 0.0, hypothesis: plane_stress, density: 1.0}
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh:
  structured: {x: {length: 10, n: 4}, y: {length: 1, n: 2}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0}
gravity: [0.0, -9.81]
point_loads: [{node_id: TIP, uy: -5.0}]
solver: {type: NonlinearSolver, num_steps: 2}
"""


def _tabla() -> dict:
    """``{nombre: bloque solver}`` de todo solver registrado con su tabla."""
    tabla = dict(PARAMS)
    for bloques in PARAMS_MODULOS.values():
        tabla.update(bloques)
    return tabla


TABLA = _tabla()


def _huella(v, prof: int = 3):
    """Huella comparable de un valor: arreglos por su contenido, escalares
    por su valor, contenedores recursivamente y objetos por su identidad y
    sus atributos (hasta ``prof`` niveles)."""
    if isinstance(v, np.ndarray):
        return ("arr", v.shape, str(v.dtype), hashlib.sha1(np.ascontiguousarray(v).tobytes()).hexdigest()
                if v.dtype != object else tuple(_huella(x, prof - 1) for x in v.ravel()))
    if sp.issparse(v):
        c = v.tocsr()
        return ("sp", c.shape, c.nnz, hashlib.sha1(c.data.tobytes() + c.indices.tobytes()
                                                   + c.indptr.tobytes()).hexdigest())
    if v is None or isinstance(v, (bool, int, str, bytes, np.integer, np.bool_)):
        return v
    if isinstance(v, (float, np.floating)):
        return "nan" if v != v else float(v)
    if isinstance(v, (weakref.WeakKeyDictionary, weakref.WeakValueDictionary)):
        return ("débil", len(v))
    if callable(v) and not hasattr(v, "__dict__"):
        return ("invocable", id(v))
    if prof <= 0:
        return (type(v).__name__, id(v))
    if isinstance(v, (list, tuple)):
        return (type(v).__name__, tuple(_huella(x, prof - 1) for x in v))
    if isinstance(v, (set, frozenset)):
        return (type(v).__name__, len(v), tuple(sorted(repr(x) for x in v))[:50])
    if isinstance(v, dict):
        return ("dict", tuple((repr(k), _huella(x, prof - 1)) for k, x in v.items()))
    atributos = getattr(v, "__dict__", None)
    if atributos is None and hasattr(type(v), "__slots__"):
        atributos = {s: getattr(v, s) for s in type(v).__slots__ if hasattr(v, s)}
    if atributos is None:
        return (type(v).__name__, id(v))
    return (type(v).__name__, id(v),
            tuple((k, _huella(x, prof - 1)) for k, x in atributos.items()))


def _instantanea(asm) -> dict:
    """Lo que ningún constructor de solver debe cambiar."""
    dom = asm.domain
    foto = {f"asm.{k}": _huella(v) for k, v in vars(asm).items() if k not in asm.CACHES}
    foto.update({f"dom.{k}": _huella(v) for k, v in vars(dom).items()
                 if k not in ("elements", "nodes")})
    for nid, nodo in dom.nodes.items():
        foto[f"nodo {nid}"] = _huella(nodo, 2)
    for eid, el in dom.elements.items():
        foto[f"elemento {eid}"] = _huella(el, 2)
    for i, fam in enumerate(getattr(asm, "_families", ())):
        foto[f"familia {i}"] = tuple(
            (k, _huella(v, 1)) for k, v in vars(fam).items() if isinstance(v, np.ndarray))
    return foto


def _modelo(tmp_path, etapa_no_lineal: bool):
    ruta = tmp_path / "m.yaml"
    ruta.write_text(MODELO.replace("TIP", "1"), encoding="utf-8")
    m = solidum.load_yaml(str(ruta))
    tip = next(n.id for n in m.domain.nodes.values()
               if n.coordinates[0] == 10.0 and n.coordinates[1] == 0.0)
    ruta.write_text(MODELO.replace("TIP", str(tip)), encoding="utf-8")
    m = solidum.load_yaml(str(ruta))
    if etapa_no_lineal:
        F = m.parser.get_external_forces() + m.parser.get_distributed_loads(m.assembler)
        solidum.run(m.domain, assembler=m.assembler, solver=m.parser.get_solver(m.assembler),
                    F_applied=F)
        assert getattr(m.domain, "committed_history", False)
    return m, tip


def _cfg(nombre: str, tip: int) -> dict:
    return yaml.safe_load(TABLA[nombre].replace("TIP", str(tip)))


def test_la_tabla_cubre_todo_solver_registrado_con_los_modulos_de_usuario():
    """El contrato vale también para los solvers de los módulos de usuario:
    la tabla sale del registro con todos ellos cargados."""
    registrados = set(SolverRegistry._items)
    faltan = sorted(registrados - {n.split("[")[0] for n in TABLA})
    assert not faltan, (f"Añada a tests/_solvers_minimos.py los parámetros mínimos de "
                        f"{faltan}: el contrato de construcción cubre todo solver.")
    assert set(nombres_programa_principal(SolverRegistry)) <= {n.split("[")[0] for n in PARAMS}


@pytest.mark.parametrize("etapa_no_lineal", [False, True], ids=["recien_leido", "tras_no_lineal"])
def test_construir_un_solver_no_cambia_el_ensamblador_ni_el_dominio(tmp_path, etapa_no_lineal):
    m, tip = _modelo(tmp_path, etapa_no_lineal)
    asm = m.assembler
    antes = _instantanea(asm)
    cambios = []
    for nombre in TABLA:
        cfg = _cfg(nombre, tip)
        cls = SolverRegistry.get(cfg["type"])
        kwargs, _notas = solver_kwargs(cls, cfg)
        cls(assembler=asm, **kwargs)
        despues = _instantanea(asm)
        distintos = sorted(k for k in set(antes) | set(despues) if antes.get(k) != despues.get(k))
        if distintos:
            cambios.append(f"{nombre}: {distintos[:8]}")
            antes = despues
    assert not cambios, ("construir estos solvers cambia el ensamblador o el dominio (ADR "
                         "0049, punto 6):\n  " + "\n  ".join(cambios))


def test_la_instantanea_ve_lo_que_cambiaba_el_get_solver_de_antes(tmp_path):
    """La prueba no es ciega (Reglas §6): derivar las cargas de un transitorio
    con peso propio, lo que hacía construir el solver con el ``get_solver``
    anterior al paso 4 (H1), cambia la instantánea (el registro de cargas
    equivalentes); y construirlo con :func:`solver_kwargs`, no."""
    m, tip = _modelo(tmp_path, etapa_no_lineal=False)
    asm = m.assembler
    cls = SolverRegistry.get("NewmarkSolver")
    antes = _instantanea(asm)
    kwargs, _ = solver_kwargs(cls, _cfg("NewmarkSolver", tip))
    cls(assembler=asm, **kwargs)
    assert _instantanea(asm) == antes
    m.parser._solver_loads(cls, kwargs, asm)
    distintos = {k for k, v in _instantanea(asm).items() if antes.get(k) != v}
    assert any(k.startswith("asm.equivalent_loads") for k in distintos), distintos


def test_invalidate_descarta_las_caches_declaradas(tmp_path):
    """``invalidate`` recorre la misma tabla que excluye la prueba: una caché
    declarada vuelve a su valor de partida."""
    m, _tip = _modelo(tmp_path, etapa_no_lineal=False)
    asm = m.assembler
    asm.assemble_mass_matrix(lumping="consistent")
    assert asm._M_global is not None
    asm.invalidate()
    for nombre, valor in asm._RESET_CACHES.items():
        esperado = valor() if callable(valor) else valor
        assert getattr(asm, nombre) == esperado, nombre


# --- Revisión del diff del paso 4a (L1) y de la fase (vi) del paso 4b (K3) ---

SUELTOS = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
  - {id: 4, coords: [1.0, 1.0]}
materials:
  - {id: 1, type: Elastic1D, E: 200.0e9, density: 7850.0}
elements:
  - {id: 1, type: Frame2DEulerCorot, nodes: [1, 2], material: 1, A: 0.01, I: 1.0e-5}
  - {id: 2, type: Frame2DEulerCorot, nodes: [2, 3], material: 1, A: 0.01, I: 1.0e-5}
  - {id: 3, type: Truss2D, nodes: [1, 4], material: 1, A: 0.001}
  - {id: 4, type: Truss2D, nodes: [3, 4], material: 1, A: 0.001}
linear_constraints:
  - {slave: {node: 4, dof: ux}, masters: [{node: 2, dof: ux}], coefficients: [1.0]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 3, uy: 0.0}
point_loads: [{node_id: TIP, uy: -1000.0}]
solver: {type: NonlinearSolver, num_steps: 2}
"""


def _instantanea_profunda(asm) -> dict:
    """La de :func:`_instantanea`, con el estado de los elementos (su
    ``ElementState``: variables internas y esfuerzos, confirmados y de prueba)
    a la profundidad que lo ve por dentro (L1)."""
    foto = _instantanea(asm)
    for eid, el in asm.domain.elements.items():
        foto[f"elemento {eid}"] = _huella(el, 4)
    return foto


def _sueltos(tmp_path, etapa_no_lineal: bool):
    ruta = tmp_path / "s.yaml"
    ruta.write_text(SUELTOS.replace("TIP", "2"), encoding="utf-8")
    m = solidum.load_yaml(str(ruta))
    if etapa_no_lineal:
        F = m.parser.get_external_forces()
        solidum.run(m.domain, assembler=m.assembler, solver=m.parser.get_solver(m.assembler),
                    F_applied=F)
    return m, 2


@pytest.mark.parametrize("etapa_no_lineal", [False, True], ids=["recien_leido", "tras_no_lineal"])
def test_construir_un_solver_no_cambia_un_modelo_de_elementos_sueltos(tmp_path, etapa_no_lineal):
    """Marcos corrotacionales y barras (fuera de las familias por lotes) con
    una restricción lineal, con el estado de los elementos por dentro (L1)."""
    m, tip = _sueltos(tmp_path, etapa_no_lineal)
    asm = m.assembler
    antes = _instantanea_profunda(asm)
    cambios = []
    for nombre in TABLA:
        cfg = _cfg(nombre, tip)
        cls = SolverRegistry.get(cfg["type"])
        kwargs, _notas = solver_kwargs(cls, cfg)
        cls(assembler=asm, **kwargs)
        despues = _instantanea_profunda(asm)
        distintos = sorted(k for k in set(antes) | set(despues) if antes.get(k) != despues.get(k))
        if distintos:
            cambios.append(f"{nombre}: {distintos[:8]}")
            antes = despues
    assert not cambios, ("construir estos solvers cambia el ensamblador o el dominio (ADR "
                         "0049, punto 6):\n  " + "\n  ".join(cambios))


def test_construir_un_solver_no_lee_los_apoyos_ni_los_grados_de_libertad_libres(
        tmp_path, monkeypatch):
    """K1: el constructor de un solver no lee las restricciones ni los grados
    de libertad libres (un espía en ``constraint_set`` y ``free_dofs``): los
    apoyos de una etapa se aplican después de construir su solver."""
    from solidum.bc.constraints import ConstraintSet
    from solidum.math.assembly import Assembler
    m, tip = _modelo(tmp_path, etapa_no_lineal=False)
    lecturas = []
    propiedad = Assembler.constraint_set
    monkeypatch.setattr(Assembler, "constraint_set", property(
        lambda self: lecturas.append("constraint_set") or propiedad.fget(self)))
    libres = ConstraintSet.free_dofs
    monkeypatch.setattr(ConstraintSet, "free_dofs",
                        lambda self, ndof: lecturas.append("free_dofs") or libres(self, ndof))
    leen = []
    for nombre in TABLA:
        cfg = _cfg(nombre, tip)
        cls = SolverRegistry.get(cfg["type"])
        kwargs, _notas = solver_kwargs(cls, cfg)
        lecturas.clear()
        cls(assembler=m.assembler, **kwargs)
        if lecturas:
            leen.append(f"{nombre}: {sorted(set(lecturas))}")
    assert not leen, "constructores que leen los apoyos o los libres (K1):\n  " + "\n  ".join(leen)


def test_el_espia_de_los_apoyos_no_es_ciego(tmp_path, monkeypatch):
    """La prueba anterior ve una lectura de los libres (Reglas §6)."""
    from solidum.bc.constraints import ConstraintSet
    m, _tip = _modelo(tmp_path, etapa_no_lineal=False)
    lecturas = []
    libres = ConstraintSet.free_dofs
    monkeypatch.setattr(ConstraintSet, "free_dofs",
                        lambda self, ndof: lecturas.append("free_dofs") or libres(self, ndof))
    m.assembler.constraint_set.free_dofs(m.assembler.ndof)
    assert lecturas == ["free_dofs"]


ETAPAS = """\
materials:
  - {id: 1, type: Elastic2D, E: 10000.0, nu: 0.0, hypothesis: plane_stress, density: 1.0}
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh:
  structured: {x: {length: 10, n: 4}, y: {length: 1, n: 2}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0}
stages:
  - name: carga
    loads: {gravity: [0.0, -9.81]}
    solver: {type: NonlinearSolver, num_steps: 2}
  - name: vibra
    solver: {type: NewtonNewmarkSolver, t_end: 0.02, dt: 0.01, rayleigh: {alpha: 0.1, beta: 0.0}}
  - name: modos
    solver: {type: ModalSolver, n_modes: 2}
"""


def test_la_fase_vi_no_cambia_el_modelo_ni_construye_la_topologia_ni_la_masa(tmp_path):
    """K3: la fase (vi) completa (``check_model``) deja el ensamblador y el
    dominio como estaban, y no construye la topología ni la masa: las
    comprobaciones de la masa y del peso propio no ensamblan."""
    ruta = tmp_path / "e.yaml"
    ruta.write_text(ETAPAS, encoding="utf-8")
    m = solidum.load_yaml(str(ruta))      # ya corrió la fase (vi) una vez
    asm = m.assembler
    assert not asm._topology_built and asm._M_global is None
    antes = _instantanea_profunda(asm)
    m.parser.check_model(asm)
    assert _instantanea_profunda(asm) == antes
    assert not asm._topology_built and asm._M_global is None


SALIDA_SUELTOS = SUELTOS.replace("TIP", "2") + """\
output:
  file_name: s
  results: {nodal_results: [Displacements, Rotations], element_results: [N_i, Von_Mises]}
  text_export: {export: true, nodes: [1, 2], elements: all}
  history:
    columns:
      - {name: v, displacement: {node: 2, dof: uy}}
      - {name: R, reaction: {node: 1, dof: uy}}
      - {name: E, energy: elastic}
      - {name: W, energy: external_work}
      - {name: N1, element: {id: 1, var: N, end: i}}
      - {name: M1, element: {id: 1, var: M, at: 0.5}}
      - {name: s3, element: {id: 3, var: stress, component: xx}}
  plots:
    - {type: mesh}
    - {type: deformed, at: [final], field: N_i}
    - {type: curve, x: v, y: R}
    - {type: diagram, var: M}
"""

SALIDA_TL = """\
materials:
  - {id: 1, type: Elastic2D, E: 10000.0, nu: 0.0, hypothesis: plane_stress, density: 1.0}
mesh_element: Quad4
mesh_kinematics: total_lagrangian
mesh:
  structured: {x: {length: 10, n: 4}, y: {length: 1, n: 2}}
boundary_conditions_by_group:
  xmin: {ux: 0.0, uy: 0.0}
point_loads_by_group:
  xmax: {uy: -1.0}
solver: {type: NonlinearSolver, num_steps: 2}
output:
  results: {element_results: [Von_Mises, S_XX], nodal_results: [Displacements, Sigma_XX_nodal]}
  history:
    columns:
      - {name: v, displacement: {group: xmax, dof: uy, reduce: min}}
      - {name: R, reaction: {group: xmin, dof: uy}}
      - {name: E, energy: elastic}
      - {name: D, energy: dissipated, elements: {where: "x < 5"}}
      - {name: e, element: {var: green_lagrange_strain, component: xx, reduce: max}}
      - {name: s, element: {id: 1, var: pk2_stress, component: mises}}
  plots:
    - {type: deformed, field: S_XX, label_column: v}
"""


@pytest.mark.parametrize("texto", [SALIDA_SUELTOS, SALIDA_TL], ids=["marcos_y_barras", "solidos_tl"])
def test_la_salida_comprobada_al_leer_no_cambia_el_modelo(tmp_path, texto):
    """K3 con la fase de la salida (ADR 0049, paso 5b): comprobar al leer las
    columnas de la historia (energías incluidas), los campos, la salida de
    texto y las figuras deja el ensamblador y el dominio como estaban, sin
    construir la topología: la energía almacenada se decide con la clase del
    elemento y de sus materiales, y las fuerzas internas con la que declara
    la clase."""
    ruta = tmp_path / "o.yaml"
    ruta.write_text(texto, encoding="utf-8")
    m = solidum.load_yaml(str(ruta))
    asm = m.assembler
    assert not asm._topology_built
    antes = _instantanea_profunda(asm)
    m.parser._check_output(asm)
    assert _instantanea_profunda(asm) == antes
    assert not asm._topology_built
    m.solve(write_output=True)            # la salida declarada se escribe
