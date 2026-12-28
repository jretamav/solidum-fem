"""Barrido de mutaciones del YAML (ADR 0049, «Corrida completa con mutaciones»;
paso 3b).

Sobre unos modelos base, el nodo raíz y cada hoja y cada nodo de todas las
secciones se cambian por un valor del tipo equivocado, no finito o fuera de
dominio, se quitan o se duplican; el solver de cada etapa se sustituye además
por el de cada solver registrado (mutaciones derivadas, paso 4). El alcance es
el del lector: toda sección de primer nivel que admite (las suyas y las de las
familias, también las de los módulos de usuario) está en alguna base
(:func:`test_toda_seccion_raiz_que_admite_el_lector_esta_en_una_base_del_barrido`);
sólo el interior del solver de una etapa no se muta campo a campo
(:func:`_pending`). La corrida, por ``solidum.__main__.main`` en el proceso,
sólo puede terminar en 0 (resultado), 2 (dato inválido) o 3 (análisis
detenido): una excepción que escapa es un fallo de Solidum (código 1), salvo
que la función de Solidum más profunda de su traza esté en :data:`EXCLUDED`,
vacío desde el paso 5a. El alcance creció paso a paso (las fases i–iv del
lector, paso 3; los solvers y las etapas, paso 4; los apoyos, las cargas, las
masas y los módulos de usuario, paso 5a; la salida, paso 5b; la familia de un
módulo de usuario y el nodo raíz, paso 6b-i) hasta el completo (paso 6b-ii).

Oráculos de lo que se acepta en silencio (paso 6b-iii; revisión del plan,
B8b y O1-O5): un texto desconocido (``"zz_desconocido"``, ``"zz/m"``,
``"m.yaml/zz"``) que termina en código 0 en una clave que no es de texto
libre (:data:`FREE_TEXT_KEYS`, salvo la que nombra un archivo de entrada) es
un fallo: una opción enumerada que no se comprueba; una ruta de salida que
pasa por un archivo (``"m.yaml/zz"``) también; una sección escrita dos veces en el mismo archivo, un mapa por
grupo con un grupo que el modelo no tiene y un archivo de entrada cortado,
vacío o con basura deben dar código 2 (el cortado, nunca una traza). Las
bases leen también una geometría de Gmsh y un CSV de referencia (B9).

Paso 6b-iii-b (revisión del plan, B5): el solver de la raíz se sustituye
también por cada solver registrado (O3; un solver de otra física, código 2
por la regla de los campos, D13), y a cada lista de números o expresiones de
la posición de las bases se le añade una componente (O2, diferencial: código
2 o una salida distinta; :func:`test_una_componente_de_mas_en_una_lista_de_numeros_no_se_acepta_en_silencio`).
Límite de O2 (*medido* sobre el código anterior a D11): si la salida repite
el dato de entrada (el VTK escribe la z de un nodo), la salida cambia aunque
el análisis lo haya ignorado; marcó las coordenadas en 3 de las 19 bases que
las tienen. Las coordenadas las vigila además el contrato de elementos.

Cada mutación tiene un tiempo máximo (``faulthandler``): un cuelgue termina el
proceso con la traza de dónde estaba. Cada modelo base se corre antes una vez
sin límite (compila Numba).

Tiempo medido (2026-12-27, paso 6b-iii-b, estación de la FES, ``-n auto``):
el archivo completo, 471 pruebas (``output`` y ``stages`` partidos por su
clave de segundo nivel, :data:`SPLIT`; el nodo raíz de cada base, una
prueba), tarda unos 59 s de reloj (la base de la salida dibuja sus figuras en
cada mutación); O2, 5,6 s.
"""
from __future__ import annotations

import copy
import faulthandler
import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

import solidum  # noqa: F401  (registros)
from solidum.utils.yaml_parser import YamlParser, _SolidumLoader

ROOT = Path(__file__).resolve().parents[1]
PLACA = ROOT / "examples" / "placa.msh"
#: Archivos de entrada de las bases del paso 6b-iii: una geometría de Gmsh y
#: el CSV de referencia de una figura (revisión del plan del paso 6b-iii, B9).
GEO = ROOT / "tests" / "data" / "gmsh" / "placa.geo"
REFERENCIA = ROOT / "tests" / "data" / "barrido_paso6" / "referencia.csv"

#: Límite por mutación (s): sólo para detectar cuelgues; holgado.
LIMIT_S = 120

BASES = {
    "marco_fibras": """
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
  - {id: 4, coords: [1.0, 1.0]}
materials:
  - {id: 1, type: Elastic1D, E: 2.0e11, density: 7850.0}
sections:
  - id: 7
    type: FiberSection
    patches:
      - {shape: rectangle, material: 1, y: [-0.25, 0.25], z: [-0.15, 0.15], ny: 10, nz: 1}
elements:
  - {id: 1, type: Frame2DEuler, nodes: [1, 2], section: 7, n_ip: 2}
  - {id: 2, type: Frame2DTimoshenko, nodes: [2, 3], material: 1, A: 0.01, I: 8.33e-6, As: 0.00833}
  - {id: 3, type: Truss2D, nodes: [2, 4], material: 1, A: 0.001}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
  - {node_id: 4, ux: 0.0, uy: 0.0}
point_loads:
  - {node_id: 3, uy: -1.0e3}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
""",
    "solidos_inline": """
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [0.5, 0.0]}
  - {id: 3, coords: [1.0, 0.0]}
  - {id: 4, coords: [0.0, 0.5]}
  - {id: 5, coords: [0.5, 0.5]}
  - {id: 6, coords: [1.0, 0.5]}
materials:
  - {id: 1, type: VonMises2D, E: 200.0e9, nu: 0.3, sigma_y: 250.0e6, H: 2.0e9, density: 7850.0}
  - {id: 2, type: Elastic2D, E: 100.0e9, nu: 0.25}
elements:
  - {id: 1, type: Quad4, material: 1, thickness: 0.1, quadrature: '2x2', nodes: [1, 2, 5, 4]}
  - {id: 2, type: Tri3, material: 2, thickness: 0.1, nodes: [2, 3, 6]}
  - {id: 3, type: Tri3, material: 2, thickness: 0.1, nodes: [2, 6, 5]}
boundary_conditions:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 4, ux: 0.0, uy: 0.0}
  - {node_id: 3, ux: 0.0001}
solver: {type: NonlinearSolver, num_steps: 2}
output: {file_name: m, log_level: ERROR}
""",
    "bloques_interfaz_refuerzo": """
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
  - {id: 2, type: Elastic1D, E: 2.0e5}
interface_materials:
  - {id: 1, type: ContactPenalty, K_n: 1.0e5}
mesh_element: Quad4
mesh_thickness: 0.2
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 4, n: 4}, y: {length: 2, n: 4}}
    groups:
      grieta: "near(x, 2) and y < 1.0 + 1e-9"
      izq: "near(x, 0)"
      der: "near(x, 4)"
interfaces:
  - {name: g, split: grieta, material: 1}
constraints:
  - {type: EmbeddedReinforcement, points: [[0.3, 0.55], [3.7, 0.55]], area: 0.01, material: 2}
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
  - {group_name: der, ux: 0.001}
solver: {type: NonlinearSolver, num_steps: 1}
output: {file_name: m, log_level: ERROR}
""",
    "gmsh_grupos": f"""
mesh: {PLACA.as_posix()}
mesh_material: 1
mesh_thickness: 0.01
mesh_quadrature: tri_3
mesh_physical_groups:
  Dominio_Placa: {{element: Tri3, material: 1, thickness: 0.02}}
materials:
  - {{id: 1, type: Elastic2D, E: 200.0e9, nu: 0.3}}
boundary_conditions_by_group:
  - {{group_name: Apoyo_Izquierdo, ux: 0.0, uy: 0.0}}
  - {{group_name: Carga_Derecha, ux: 0.0001}}
solver: {{type: LinearSolver}}
output: {{file_name: m, log_level: ERROR}}
""",
    "bloques_3d_tl": """
materials:
  - {id: 1, type: Elastic3D, E: 1000.0, nu: 0.25}
mesh_element: Hex8
mesh_kinematics: total_lagrangian
mesh:
  structured:
    blocks:
      - {name: cubo, material: 1, x: {length: 1, n: 2}, y: {length: 1, n: 1}, z: {length: 1, n: 1}}
    groups:
      izq: "near(x, 0)"
      der: "near(x, 1)"
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0, uz: 0.0}
  - {group_name: der, ux: 0.001}
solver: {type: NonlinearSolver, num_steps: 1}
output: {file_name: m, log_level: ERROR}
""",
    # Las opciones de la malla por bloques, una interfaz «pair» y un refuerzo
    # con adherencia. Los ids de 'interface_materials' (11, 12) no existen en
    # 'materials': una referencia cruzada entre familias es un error (R8).
    "bloques_opciones": """
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
  - {id: 2, type: Elastic1D, E: 2.0e5}
interface_materials:
  - {id: 11, type: ContactPenalty, K_n: 1.0e5}
  - {id: 12, type: BondSlipMultilinear, points: [[0.001, 5.0], [0.002, 6.0]], k_n: 1.0e4}
mesh_element: Tri3
mesh_thickness: 0.1
mesh:
  structured:
    merge_tol: 1.0e-9
    blocks:
      - name: abajo
        material: 1
        quadrature: tri_3
        kinematics: small_strain
        diagonal: alternate
        mapping: ["x", "y"]
        exclude: "x > 1.5 and y < 0.25"
        x: {length: 2, n: 4}
        y: {length: 1, n: 2, ratio: 1.5}
      - {name: arriba, material: 1, thickness: 0.1, origin: [0, 1.1], x: {length: 2, n: 4},
         y: {length: 1, n: 1}}
    groups:
      izq: "near(x, 0)"
      der: "near(x, 2)"
interfaces:
  - {name: junta, pair: [abajo.ymax, arriba.ymin], material: 11, integration: gauss,
     element: Interface2D4}
constraints:
  - {type: EmbeddedReinforcement, points: [[0.1, 0.55], [1.4, 0.55]], area: 1.0e-4, material: 2,
     bond: {law: 12, diameter: 0.016}}
boundary_conditions_by_group:
  - {group_name: izq, ux: 0.0, uy: 0.0}
  - {group_name: der, ux: 0.0001}
solver: {type: NonlinearSolver, num_steps: 1}
output: {file_name: m, log_level: ERROR}
""",
}

#: Modelos base del paso 4 (ADR 0049): uno por solver del programa principal y
#: tres con etapas (estática → perturbación → modal; estática → NewtonNewmark
#: → NewtonHHT → perturbación en el tiempo; presión seguidora en cuatro
#: etapas). Son los del barrido medido del plan del paso 4
#: (``informes/prototipos_2026-12-21/paso4_adr0049/bases/``).
BASES["p4_contacto_etapas"] = """
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.0, density: 1.0}
interface_materials:
  - {id: 1, type: ContactPenalty, K_n: 1.0e5}
mesh_element: Quad4
mesh:
  structured:
    blocks:
      - {name: abajo, material: 1, x: {length: 2, n: 2}, y: {length: 1, n: 1}}
      - {name: arriba, material: 1, origin: [0, 1.1], x: {length: 2, n: 2}, y: {length: 1, n: 1}}
interfaces:
  - {name: junta, pair: [abajo.ymax, arriba.ymin], material: 1}
boundary_conditions_by_group:
  abajo.ymin: {ux: 0.0, uy: 0.0}
  arriba.ymax: {ux: 0.0, uy: -0.2}
stages:
  - name: cierra
    solver: {type: NonlinearSolver, num_steps: 2}
  - name: sigue
    solver: {type: NonlinearSolver, num_steps: 1}
output: {file_name: m, log_level: ERROR}
"""
BASES_PASO4 = ROOT / "tests" / "data" / "barrido_paso4"
for _ruta in sorted(BASES_PASO4.glob("*.yaml")):
    BASES[f"p4_{_ruta.stem}"] = _ruta.read_text(encoding="utf-8")
#: Modelos base del paso 5a: apoyos, cargas puntuales y distribuidas, masas,
#: restricciones multipunto y un módulo de usuario, en el nivel raíz y en las
#: etapas (``informes/prototipos_2026-12-23/paso5_adr0049/bases/``).
BASES_PASO5 = ROOT / "tests" / "data" / "barrido_paso5"
for _ruta in sorted(BASES_PASO5.glob("*.yaml")):
    BASES[f"p5_{_ruta.stem}"] = _ruta.read_text(encoding="utf-8")
#: Modelos base de los módulos de usuario (paso 6b-i): cada módulo trae los
#: suyos en ``tests/user/<módulo>/data/barrido/``, sin tocar este archivo
#: (revisión del diff del paso 6b-i, AA11); se llaman ``u_<módulo>_<base>``.
#: Hoy, la familia ``crack_trackers`` de ``discontinuities``.
for _ruta in sorted((ROOT / "tests" / "user").glob("*/data/barrido/*.yaml")):
    BASES[f"u_{_ruta.parents[2].name}_{_ruta.stem}"] = _ruta.read_text(encoding="utf-8")
#: Modelos base del paso 6b-iii (B9): archivos de entrada que nombra el YAML
#: (una geometría que malla Gmsh y el CSV de referencia de una figura), para
#: que el barrido mute su ruta y :func:`test_un_archivo_de_entrada_cortado_vacio_o_con_basura_no_termina_con_traza`
#: los corrompa.
BASES["p6_geometria_gmsh"] = f"""
mesh: {{geometry: {GEO.as_posix()}, output: malla.msh, parameters: {{h: 0.5}}}}
mesh_element: Tri3
mesh_material: 1
mesh_thickness: 0.1
mesh_physical_groups:
  Placa: {{thickness: 0.2}}
materials:
  - {{id: 1, type: Elastic2D, E: 200.0e9, nu: 0.3}}
boundary_conditions_by_group:
  - {{group_name: Izquierda, ux: 0.0, uy: 0.0}}
point_loads_by_group:
  Derecha: {{ux: 1.0}}
solver: {{type: LinearSolver}}
output: {{file_name: m, log_level: ERROR}}
"""
BASES["p6_referencia_csv"] = f"""
nodes:
  - {{id: 1, coords: [0.0, 0.0]}}
  - {{id: 2, coords: [1.0, 0.0]}}
materials:
  - {{id: 1, type: Elastic1D, E: 1000.0}}
elements:
  - {{id: 1, type: Truss2D, material: 1, A: 1.0, nodes: [1, 2]}}
boundary_conditions_by_node:
  - {{node_id: 1, ux: 0.0, uy: 0.0}}
  - {{node_id: 2, uy: 0.0}}
point_loads_by_node:
  - {{node_id: 2, ux: 10.0}}
solver: {{type: NonlinearSolver, num_steps: 2}}
output:
  file_name: m
  log_level: ERROR
  history:
    file: historias/h.csv
    columns:
      - {{name: u, displacement: {{node: 2, dof: ux}}}}
      - {{name: P, reaction: {{node: 1, dof: ux}}, scale: -1}}
  plots:
    - type: curve
      file: curva
      x: u
      y: P
      reference:
        - {{file: {REFERENCIA.as_posix()}, x: u, y: P, label: referencia}}
"""

#: Mallas por bloques con ``mapping`` (revisión del diff del paso 6b-iii-b, AD1
#: y AD7): un bloque 2D con una transformación y un bloque de líneas de barras
#: 3D, para que el barrido mute las expresiones y las coordenadas generadas.
BASES["p6_bloques_mapping"] = """
materials:
  - {id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}
mesh_element: Quad4
mesh_thickness: 0.1
mesh:
  structured:
    blocks:
      - {name: placa, material: 1, x: {length: 2, n: 2}, y: {length: 1, n: 1},
         mapping: ["x", "y + 0.1*x"]}
    groups:
      izq: "near(x, 0)"
      der: "near(x, 2)"
boundary_conditions_by_group:
  izq: {ux: 0.0, uy: 0.0}
point_loads_by_group:
  der: {uy: -0.01}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
"""
BASES["p6_bloques_lineas_3d"] = """
materials:
  - {id: 1, type: Elastic1D, E: 1000.0}
mesh:
  structured:
    blocks:
      - {name: barra, element: Truss3D, material: 1, A: 1.0, x: {length: 2, n: 1},
         mapping: ["x", "0.5*x", 0.0]}
boundary_conditions_by_coord:
  izq: {coord: x, val: 0.0, ux: 0.0, uy: 0.0, uz: 0.0}
  punta: {coord: x, val: 2.0, uy: 0.0, uz: 0.0}
point_loads_by_coord:
  der: {coord: x, val: 2.0, ux: 1.0}
solver: {type: LinearSolver}
output: {file_name: m, log_level: ERROR}
"""

#: Etiqueta del nodo raíz en las mutaciones (``raíz.-nodes``) y en los ids de
#: las pruebas; su subárbol es ``()``.
ROOT_LABEL = "raíz"
#: El archivo entero como algo que no es un mapa: vacío, lista vacía, lista,
#: texto y número (revisión del plan del paso 6, Z7).
ROOT_NOT_A_MAP = [None, [], [1, 2], "abc", 5]

#: Claves que el barrido parte por su segundo nivel (revisión del plan del
#: paso 5, T15): cada prueba muta el nodo del bloque o una de sus entradas
#: (``output.history``, ``stages.1``), para que ninguna sea demasiado larga.
SPLIT = ("output", "stages")

def _pending(route) -> bool:
    """¿La ruta es del interior del solver de una etapa? No se muta campo a
    campo: lo cubren las bases de un solo solver y las mutaciones derivadas
    (revisión del plan del paso 4, K12). Las cargas y los apoyos de las etapas
    sí se mutan desde el paso 5a."""
    return len(route) >= 4 and route[0] == "stages" and route[2] == "solver"

#: Funciones de Solidum cuyo error sin la marca se tolera todavía: ``clave
#: "módulo:nombre" -> (modelo, mutación testigo, patrón de las etiquetas que
#: la toleran)`` (una regresión de otra mutación que acabe en la misma función
#: no se tolera; revisión del diff del paso 3b, I12). Una exclusión que ya no
#: recibe a su testigo es obsoleta y se borra
#: (:func:`test_cada_exclusion_del_barrido_tiene_todavia_su_testigo`). Desde
#: el paso 5a, ninguna: las tres de la fase v (el borde colapsado de una carga,
#: el apoyo sin su grado de libertad y el grupo quitado) salen al leer, y sus
#: testigos están en :data:`FIXED_BUG_WITNESSES`.
EXCLUDED: dict = {}

#: Fallos de Solidum que el barrido encontró y que siguen sin corregir:
#: ``(modelo, patrón de la etiqueta) -> razón``. El barrido no los cuenta como
#: fallo. Un fallo nuevo que no se corrige en el mismo paso entra aquí, con una
#: mutación testigo y una prueba ``xfail(strict=True)`` que pase a XPASS al
#: corregirlo. Hoy, ninguno.
KNOWN_BUGS: dict = {}

#: Testigos de los fallos que el barrido encontró y ya se corrigieron (paso 3b
#: del ADR 0049): cada uno termina hoy en 0, 2 o 3 (regresión).
FIXED_BUG_WITNESSES = [
    # Paso 6b-i, base con crack_trackers: CST_Embedded2D (sin cinemática
    # compilada) no comprobaba su det J al construirse (ValueError al calcular)
    # y PrescribedCrackPath convertía 'points' con np.asarray.
    ("u_discontinuities_embebida_seguimiento", "nodes.0.coords.0.=3.5"),
    ("u_discontinuities_embebida_seguimiento", "nodes.1.coords.0.=0"),
    ("u_discontinuities_embebida_seguimiento", "crack_trackers.1.points.='abc'"),
    ("u_discontinuities_embebida_seguimiento", "crack_trackers.1.points.0.-0"),
    # EmbeddedReinforcement.from_yaml convertía 'bond' con dict() sin comprobar
    # que fuera un mapa: ValueError/TypeError sin marca.
    ("bloques_opciones", "constraints.0.bond.='abc'"),
    ("bloques_opciones", "constraints.0.bond.=5"),
    # BondSlipMultilinear convertía 'points' con np.asarray, sin float_array.
    ("bloques_opciones", "interface_materials.1.points.0.0.='abc'"),
    # _validate_interfaces_shape reasignaba 'cls' (el del método de clase)
    # con la clase del elemento de interfaz: AttributeError en la entrada
    # siguiente.
    ("bloques_opciones", "interfaces.dup0"),
    # Paso 5a, antes exclusiones y subrutas pendientes (traza al calcular):
    # un nodo movido sobre otro colapsa el borde con flujo térmico
    # (ValueError de edge_load); un modelo sin elementos deja el apoyo sin su
    # grado de libertad; el grupo quitado deja el apoyo sin su grupo; las
    # cargas y los apoyos de una etapa que no son un mapa.
    ("p4_theta_termico", "nodes.5.coords.1.=0"),
    ("marco_fibras", "elements.=[]"),
    ("bloques_3d_tl", "mesh.structured.groups.-izq"),
    ("p4_etapas_estatica_perturbacion_modal", "stages.0.loads.point_loads.='abc'"),
    ("p4_etapas_estatica_perturbacion_modal", "stages.0.boundary_conditions_by_node.0.='abc'"),
    # Paso 5a, hallados por el barrido con las claves nuevas (traza antes):
    # 'thermal_loads' que no es un mapa; una fuente sin lista de elementos;
    # ids de elemento que no son números (fuente térmica, flujo, tracción,
    # carga de línea); un campo b(x) de 3 componentes sobre elementos 2D; un
    # modal denso que LAPACK no resuelve (E enorme); la masa concentrada de
    # elementos sin densidad propia (density: 0 con 'lumped').
    ("p4_theta_termico", "thermal_loads.='abc'"),
    ("p4_theta_termico", "thermal_loads.body_source.=5"),
    ("p5_termico_grupos", "thermal_loads.body_source.1.elements.0.=[1, 2]"),
    ("p4_theta_termico", "thermal_loads.boundary_flux.0.element.={'a': 1}"),
    ("p5_selectores_solido", "tractions.0.element.=[1, 2]"),
    ("p5_marco_lineas", "line_loads.0.elements.ids.=5"),
    ("p5_marco_lineas", "line_loads.2.elements.id.=[1, 2]"),
    ("p5_selectores_solido", "body_force.dup0"),
    ("p5_masas_modal", "materials.0.E.=1e+308"),
    ("p5_masas_modal", "materials.0.density.=0"),
    # Paso 5b, hallados al cubrir la salida (traza antes): un nombre de columna
    # o de archivo de figura que no es un texto (no se podía guardar en el
    # conjunto de los repetidos); text_export.nodes: null.
    ("p5_salida_figuras", "output.history.columns.0.name.=[]"),
    ("p5_salida_figuras", "output.plots.0.file.={}"),
    ("p5_salida_figuras", "output.text_export.nodes.=None"),
]


#: Testigos del resultado no finito (ADR 0049, punto 12; paso 6a-i): un dato
#: de 1e308 que lleva el resultado fuera del rango de los números de coma
#: flotante. Hasta el paso 6a-i terminaban con código 0 y reacciones,
#: amplitudes o masas infinitas (*medido*:
#: ``informes/prototipos_2026-12-24/paso6_adr0049/no_finitos/``); ahora con
#: código 3 por el comando y la marca por el API con salida.
NONFINITE_RESULT_WITNESSES = [
    ("p4_armonico", "point_loads.0.ux.=1e+308"),
    # Datos de 1e308 en la rigidez o el amortiguamiento: Z(ω) no es finita y
    # SuperLU la declara singular; no es una resonancia (revisión de
    # seguimiento de 6a-i, V1). La segunda mezcla columnas finitas y no finitas.
    ("p4_armonico", "materials.0.E.=1e+308"),
    ("p4_armonico", "solver.rayleigh.alpha.=1e+308"),
    ("p5_marco_lineas", "line_loads.1.q_local.0.=1e+308"),
    ("p5_masas_modal", "nodal_masses_by_group.0.ux.=1e+308"),
    ("p5_masas_modal", "nodal_masses_by_group.0.uy.=1e+308"),
    ("p5_masas_modal", "nodal_masses_by_coord.0.ux.=1e+308"),
    ("p5_masas_modal", "nodal_masses_by_coord.1.uy.=1e+308"),
]

#: Testigos de la salida no finita (ADR 0049, punto 12; paso 6a-ii): el
#: resultado es finito, pero lo que se escribe no. Hasta el paso 6a-ii
#: terminaban con código 0 (*medido*:
#: ``informes/prototipos_2026-12-24/paso6_adr0049/no_finitos/``). La placa de
#: la demostración está en ``tests/test_nonfinite_output.py``.
NONFINITE_OUTPUT_WITNESSES = [
    ("p5_termico_grupos", "thermal_loads.boundary_flux.0.q.=1e+308"),
]

#: Un dato de 1e308 que no lleva nada fuera de rango: el desplazamiento
#: transversal impuesto en el extremo de una barra no le da fuerza (cinemática
#: lineal), y el ``NaN`` de ``V_i`` y ``M_i`` en la celda de la barra es el
#: relleno «no aplica», el mismo del modelo sin mutar (*medido* el 2026-12-25).
#: Se clasificó como salida no finita al planear el paso 6; termina con 0.
NONFINITE_OUTPUT_FALSE_WITNESSES = [
    ("marco_fibras", "boundary_conditions_by_node.1.ux.=1e+308"),
]

#: Limitación conocida (deuda 38 de ``docs/STATUS.md``): una masa de 1e308 en
#: un solo nudo deja su autovalor por debajo del recorte numérico de ω, y el
#: modal informa un modo de cuerpo rígido que no existe (periodo infinito, la
#: convención de f = 0), con todo lo demás finito: código 0. Es precisión, no
#: desbordamiento; la comprobación de finitud no puede verlo.
NONFINITE_PRECISION_LIMITS = [
    ("p5_masas_modal", "nodal_masses.0.ux.=1e+308"),
    ("p5_masas_modal", "nodal_masses.0.uy.=1e+308"),
]


#: Datos inválidos que sólo se conocen calculando (la red tardía de la
#: lectura, ADR 0049, punto 2): con la marca de entrada, al calcular. Todo
#: otro error de entrada que aparezca al calcular un archivo que la lectura
#: aceptó es una comprobación de la lectura que no se hizo, o que no coincide
#: con su red (paridad sobre todo el barrido; revisión del plan del paso 4,
#: K12). Medido el 2026-12-23 sobre 11 264 mutaciones: sólo estos.
LATE_NETWORK = (
    "la carga de referencia no produce desplazamiento",      # ‖K⁻¹·F_ref‖ = 0
    "se anulan entre sí (Tᵀ·c",                             # control, con T
    "maestros están todos prescritos",                      # cierre transitivo
    "la condición inicial (u0, u0_dot) lleva a un estado",  # estado no admisible
    # El solver del módulo de usuario dissipation_control con elementos de
    # desplazamientos grandes: un solo caso, sigue al calcular, con la marca
    # (plan del paso 4, «Fuera de este paso»).
    "no admite elementos de desplazamientos grandes",
    # Las energías de la historia con esfuerzos iniciales (cables
    # pretensados): sólo ensamblando en U = 0, al crear el escritor, antes de
    # calcular (paso 5b; la lectura no ensambla).
    "tiene fuerzas internas en U = 0",
    "la zona tiene esfuerzos iniciales",
)


#: Figuras que se comprueban al dibujar, no al leer (decisión D2 del usuario):
#: los resultados de otras corridas (``compare``). Patrones de las etiquetas
#: de las mutaciones.
DRAW_ONLY = (r"\.compare(\.|$)",)


def _known_bug(model: str, label: str) -> str | None:
    for (m, pattern), reason in KNOWN_BUGS.items():
        if m == model and re.search(pattern, label):
            return reason
    return None


NUM = ["abc", float("nan"), float("inf"), -1, 0, 3.5, 1e308, True, None, [1, 2], {"a": 1}]
#: ``"zz/m"``: un texto con forma de ruta en una carpeta que no existe (paso
#: 6b-iii, O5): en una ruta de salida, Solidum crea la carpeta (D12).
#: ``"m.yaml/zz"``: una ruta que pasa por un archivo (el YAML de la mutación):
#: en una ruta de salida es un dato inválido, al leer (revisión del diff del
#: paso 6b-iii-a, AB1).
UNDER_A_FILE = "m.yaml/zz"
STR = [7, "zz_desconocido", "zz/m", UNDER_A_FILE, None, [], {}]
#: Textos desconocidos (:data:`STR`) que un dato de texto no puede aceptar con
#: código 0, salvo un texto libre (paso 6b-iii, B8: una opción enumerada que
#: se valida sólo en el camino que la usa).
UNKNOWN_TEXTS = ("zz_desconocido", "zz/m", UNDER_A_FILE)
#: Claves de texto libre, las únicas donde un texto cualquiera es válido:
#: nombres (que se definen ahí), rótulos de las figuras y rutas de salida.
#: Una clave nueva que acepta cualquier texto entra aquí a sabiendas.
FREE_TEXT_KEYS = ("name", "file_name", "file", "labels", "xlabel", "ylabel", "label")
BOOL = ["abc", 2]
CONT = ["abc", 5, None]


def _load(text: str) -> dict:
    return yaml.load(text, Loader=_SolidumLoader)


def _dump(data) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def _available(model: str) -> bool:
    if model == "gmsh_grupos":
        return PLACA.is_file()
    if model == "p6_geometria_gmsh":
        return importlib.util.find_spec("gmsh") is not None
    if model == "p6_referencia_csv":
        return importlib.util.find_spec("matplotlib") is not None
    return True


def _route_value(data, label: str):
    """El valor de ``data`` en la ruta de una etiqueta (``None`` si la ruta
    no se puede seguir, p. ej. una clave con un punto)."""
    node = data
    for part in label.rsplit(".=", 1)[0].split("."):
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node


def _free_text(base, label: str) -> bool:
    """La mutación cae en una clave de texto libre (:data:`FREE_TEXT_KEYS`)
    que no nombra un archivo de entrada: una clave ``file`` cuyo valor en la
    base es un archivo que existe (la referencia de una figura) no es libre
    (revisión del diff del paso 6b-iii-a, AB8)."""
    if _last_key(label) not in FREE_TEXT_KEYS:
        return False
    original = _route_value(base, label)
    return not (isinstance(original, str) and Path(original).is_file())


def _last_key(label: str) -> str:
    """La última clave (no un índice) de la ruta de una etiqueta:
    ``plots.0.labels.0.='zz'`` → ``labels``."""
    route = label.rsplit(".=", 1)[0].split(".")
    return next((k for k in reversed(route) if not k.isdigit()), "")


def _nodes(obj, route=()):
    """``(ruta, valor)`` de todo nodo del árbol."""
    yield route, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _nodes(v, route + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _nodes(v, route + (i,))


def _put(data, route, value):
    d = copy.deepcopy(data)
    cur = d
    for k in route[:-1]:
        cur = cur[k]
    cur[route[-1]] = value
    return d


def _remove(data, route):
    d = copy.deepcopy(data)
    cur = d
    for k in route[:-1]:
        cur = cur[k]
    del cur[route[-1]]
    return d


def _in_subtree(route, subtree) -> bool:
    """¿La ruta es del subárbol ``subtree``? Una clave de :data:`SPLIT` sola
    (``("output",)``) es sólo su nodo; con su segundo nivel (``("output",
    "history")``), todo lo que cuelga de él. Las demás claves, todo su
    subárbol."""
    if subtree is None:
        return True
    if len(subtree) == 1 and subtree[0] in SPLIT:
        return tuple(route) == tuple(subtree)
    return tuple(route[:len(subtree)]) == tuple(subtree)


def _root_mutations(data: dict):
    """Mutaciones del nodo raíz: una sección desconocida, quitar cada sección
    y el archivo como algo que no es un mapa (:data:`ROOT_NOT_A_MAP`)."""
    yield f"{ROOT_LABEL}.+zz_clave", {**data, "zz_clave": 1}
    for k in data:
        yield f"{ROOT_LABEL}.-{k}", {kk: v for kk, v in data.items() if kk != k}
    for m in ROOT_NOT_A_MAP:
        yield f"{ROOT_LABEL}.={m!r}", copy.deepcopy(m)


def mutations(data: dict, subtree: tuple | None = None):
    """``(etiqueta, datos mutados)`` de las mutaciones del nodo raíz y de
    todas las secciones (o sólo de ``subtree``, una ruta: ``()``, la raíz;
    ``("nodes",)``, ``("output", "history")``). La etiqueta es la ruta con la
    mutación: ``elements.0.nodes.=[]``, ``mesh.structured.groups.-izq``,
    ``raíz.-nodes``."""
    if subtree is None or subtree == ():
        yield from _root_mutations(data)
        if subtree == ():
            return
    for route, v in _nodes(data):
        if not route or not _in_subtree(route, subtree):
            continue
        if _pending(route):
            continue
        label = ".".join(map(str, route))
        if isinstance(v, bool):
            values = BOOL + [not v]
        elif isinstance(v, (int, float)):
            values = NUM
        elif isinstance(v, str):
            values = STR
        elif isinstance(v, dict):
            values = CONT + [[]]
            yield f"{label}.+zz_clave", _put(data, route, {**v, "zz_clave": 1})
            for k in v:
                yield f"{label}.-{k}", _remove(data, route + (k,))
        elif isinstance(v, list):
            values = CONT + [{}, []]
            if v:
                yield f"{label}.-0", _put(data, route, v[1:])
                yield f"{label}.dup0", _put(data, route, v + [copy.deepcopy(v[0])])
        else:
            values = NUM
        for m in values:
            if m == v and type(m) is type(v):
                continue
            yield f"{label}.={m!r}", _put(data, route, m)
    # Mutaciones derivadas (K12): el solver de cada etapa sustituido por el de
    # cada solver registrado, con sus parámetros mínimos (la misma tabla del
    # contrato de construcción, ``tests/_solvers_minimos.py``).
    if (subtree is None or subtree[0] == "stages") and isinstance(data.get("stages"), list):
        for i, stage in enumerate(data["stages"]):
            if not isinstance(stage, dict) or (subtree is not None and subtree != ("stages", i)):
                continue
            for nombre, mutated in _solver_swaps(data, ("stages", i, "solver")):
                yield f"stages.{i}.solver:={nombre}", mutated
    # El de la raíz también (O3, paso 6b-iii-b; revisión del plan del paso
    # 6b-iii, B5): un solver de otra física sobre el modelo daba traza o
    # código 0; con la regla de los campos (D13), código 2.
    if ((subtree is None or subtree == ("solver",)) and isinstance(data.get("solver"), dict)
            and "stages" not in data):
        for nombre, mutated in _solver_swaps(data, ("solver",)):
            yield f"solver:={nombre}", mutated


def _solver_swaps(data, route):
    """``(nombre, datos)`` con el bloque del solver en ``route`` sustituido
    por el de cada solver registrado, con sus parámetros mínimos y el módulo
    de usuario que lo trae declarado."""
    from _solvers_minimos import PARAMS, PARAMS_MODULOS
    tabla = {n: (None, b) for n, b in PARAMS.items()}
    for modulo, bloques in PARAMS_MODULOS.items():
        tabla.update({n: (modulo, b) for n, b in bloques.items()})
    for nombre, (modulo, bloque) in tabla.items():
        cfg = yaml.safe_load(bloque.replace("TIP", str(_tip(data))))
        mutated = _put(data, route, cfg)
        if modulo is not None:
            mutated["user_modules"] = list(mutated.get("user_modules") or []) + [modulo]
        yield nombre, mutated


def _tip(data) -> int:
    """El nodo de los parámetros mínimos que lo nombran (el control del
    indirecto): el de mayor id de ``nodes``, o 1."""
    ids = [n.get("id") for n in data.get("nodes") or [] if isinstance(n, dict)]
    ids = [i for i in ids if isinstance(i, int)]
    return max(ids) if ids else 1


def _run(text: str, folder: Path):
    """``(código, excepción)`` de ``solidum.__main__.main`` sobre ``text``:
    la excepción que escapa de ``main`` (código 1), o ``None``."""
    from solidum.__main__ import main
    path = folder / "m.yaml"
    path.write_text(text, encoding="utf-8")
    try:
        return main([str(path)]), None
    except Exception as exc:  # noqa: BLE001 — es lo que mide el barrido
        return None, exc


def _deepest_solidum_function(exc) -> tuple[str, str] | None:
    """``(módulo, nombre calificado)`` de la función de Solidum más profunda
    de la traza de ``exc``."""
    found = None
    tb = exc.__traceback__
    while tb is not None:
        module = tb.tb_frame.f_globals.get("__name__", "")
        if module == "solidum" or module.startswith("solidum."):
            code = tb.tb_frame.f_code
            found = (module, getattr(code, "co_qualname", code.co_name))
        tb = tb.tb_next
    return found


def _exclusion_of(found) -> str | None:
    """La clave de :data:`EXCLUDED` que corresponde a ``found``. En Python
    3.10 (sin ``co_qualname``) se compara el último componente del nombre."""
    if found is None:
        return None
    module, qualname = found
    for key in EXCLUDED:
        k_module, k_qualname = key.split(":")
        if k_module == module and (k_qualname == qualname or (
                "." not in qualname and k_qualname.rsplit(".", 1)[-1] == qualname)):
            return key
    return None


@pytest.fixture(scope="module", autouse=True)
def _user_modules():
    """Los módulos de usuario cargados: sus tipos son también tipos del
    barrido. El lector sólo ve los que declara cada YAML (paso 6b-i), así que
    cargarlos todos no cambia lo que admite: un tipo de un módulo no
    declarado es un dato inválido, como en un proceso nuevo
    (:func:`test_un_tipo_de_un_modulo_cargado_que_el_archivo_no_declara_es_un_dato_invalido`)."""
    from solidum.user import available_user_modules, load_user_module
    for name in available_user_modules():
        load_user_module(name)


def _subtrees(data: dict) -> list[tuple]:
    """Los subárboles de un modelo base que muta cada prueba: el nodo raíz
    (``()``), cada sección y, las de :data:`SPLIT`, su nodo y cada entrada de
    segundo nivel."""
    out = [()]
    for key in data:
        value = data[key]
        out.append((key,))
        if key in SPLIT and isinstance(value, (dict, list)):
            out += [(key, k) for k in (value if isinstance(value, dict) else range(len(value)))]
    return out


def _params():
    out = []
    for model, text in BASES.items():
        for subtree in _subtrees(_load(text)):
            marks = () if _available(model) else (
                pytest.mark.skip(reason=f"{model}: archivo o dependencia no disponible"),)
            name = ".".join(map(str, subtree)) or ROOT_LABEL
            out.append(pytest.param(model, subtree, id=f"{model}-{name}", marks=marks))
    return out


@pytest.mark.parametrize("model", [
    pytest.param(m, marks=() if _available(m) else (
        pytest.mark.skip(reason=f"{m}: archivo o dependencia no disponible"),)) for m in BASES])
def test_cada_modelo_base_del_barrido_termina_con_resultado(model, tmp_path):
    code, exc = _run(BASES[model], tmp_path)
    assert exc is None, f"{model}: {type(exc).__name__}: {exc}"
    assert code == 0


# Los valores absurdos de las mutaciones (1e308) dan desbordamientos numéricos
# que terminan en resultado o en análisis detenido: el aviso no es el objeto.
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("model,subtree", _params())
def test_toda_mutacion_termina_en_resultado_dato_invalido_o_analisis_detenido(
        model, subtree, tmp_path, monkeypatch):
    """Sólo los códigos 0, 2 y 3: un error sin marca (código 1) fuera de
    :data:`EXCLUDED`, o un cuelgue (``faulthandler`` termina el proceso), es
    un fallo de Solidum. Y un dato inválido que sale al calcular un archivo
    que la lectura aceptó sólo puede ser de :data:`LATE_NETWORK`."""
    base = _load(BASES[model])
    code, exc = _run(_dump(base), tmp_path)          # calienta Numba, sin límite
    assert exc is None and code == 0, (model, code, exc)
    failures = []
    count = 0
    # Espía de la paridad: los errores de entrada que salen al calcular.
    from solidum import entry
    from solidum.core.errors import ModelInputError
    from solidum.core.follower_load import UnsupportedFollowerLoadError
    from solidum.math.solvers.diagnostics import NonlinearAnalysisRequiredError
    late = []
    dispatch = entry._dispatch_yaml_model

    def spy(*args, **kwargs):
        try:
            return dispatch(*args, **kwargs)
        except ModelInputError as error:
            late.append(str(error))
            raise
        except (NonlinearAnalysisRequiredError, UnsupportedFollowerLoadError) as error:
            # D3: se decide al leer; al calcular un archivo aceptado, nunca
            # (revisión del diff del paso 4b, M1).
            late.append(f"[D3] {error}")
            raise
    monkeypatch.setattr(entry, "_dispatch_yaml_model", spy)
    # Espía de las figuras (decisión D2, paso 5b): una figura que falla al
    # dibujar, con los resultados escritos, da [ERROR] y código 0; sólo puede
    # ser lo que se decide al dibujar (DRAW_ONLY).
    from solidum.utils import output_writer
    drawn = []
    error = output_writer._log.error
    monkeypatch.setattr(output_writer._log, "error", lambda msg, *a, **k: (
        drawn.append(str(msg)), error(msg, *a, **k)))
    for label, data in mutations(base, subtree):
        count += 1
        late.clear()
        drawn.clear()
        faulthandler.dump_traceback_later(LIMIT_S, exit=True, file=sys.__stderr__)
        try:
            code, exc = _run(_dump(data), tmp_path)
        finally:
            faulthandler.cancel_dump_traceback_later()
        if exc is not None:
            found = _deepest_solidum_function(exc)
            key = _exclusion_of(found)
            tolerated = key is not None and re.search(EXCLUDED[key][2], label)
            if not tolerated and _known_bug(model, label) is None:
                where = ":".join(found) if found else "fuera de Solidum"
                failures.append(f"{model}: {label} -> {type(exc).__name__} en {where}: "
                                f"{str(exc).splitlines()[0][:200] if str(exc) else ''}")
        elif code not in (0, 2, 3):
            failures.append(f"{model}: {label} -> código {code}")
        elif (code == 0 and label.endswith(tuple(f".={t!r}" for t in UNKNOWN_TEXTS))
              and not _free_text(base, label)):
            failures.append(f"{model}: {label} -> código 0: un texto desconocido aceptado "
                            f"(¿una opción que se valida sólo en el camino que la usa?)")
        elif (code == 0 and label.endswith(f".={UNDER_A_FILE!r}")
              and _last_key(label) in ("file_name", "file")):
            failures.append(f"{model}: {label} -> código 0: una ruta de salida que pasa por "
                            f"un archivo aceptada al leer")
        for text in late:
            if text.startswith("[D3]") or not any(mark in text for mark in LATE_NETWORK):
                failures.append(f"{model}: {label} -> la lectura lo aceptó y el cálculo lo "
                                f"rechazó como dato: {text.splitlines()[0][:200]}")
        for text in drawn:
            if text.startswith("No se pudieron dibujar") and not any(
                    re.search(pattern, label) for pattern in DRAW_ONLY):
                failures.append(f"{model}: {label} -> la lectura aceptó una figura que falla "
                                f"al dibujar: {text.splitlines()[0][:200]}")
    assert count > 0
    assert not failures, f"{len(failures)} de {count} mutaciones:\n" + "\n".join(failures[:30])


@pytest.mark.parametrize("model,label", FIXED_BUG_WITNESSES,
                         ids=[lab for _, lab in FIXED_BUG_WITNESSES])
def test_fallo_corregido_del_barrido_termina_en_0_2_o_3(model, label, tmp_path):
    """Regresión de los fallos que encontró el barrido (paso 3b): su testigo
    termina en 0, 2 o 3, sin traza."""
    assert _known_bug(model, label) is None
    found = {lab: data for lab, data in mutations(_load(BASES[model]))}
    code, exc = _run(_dump(found[label]), tmp_path)
    assert exc is None, f"{type(exc).__name__}: {exc}"
    assert code in (0, 2, 3)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("model,label", NONFINITE_RESULT_WITNESSES,
                         ids=[lab for _, lab in NONFINITE_RESULT_WITNESSES])
def test_un_dato_que_lleva_el_resultado_fuera_de_rango_detiene_el_analisis(
        model, label, tmp_path):
    """Código 3 con la causa por el comando y la misma marca por el API con
    salida (paridad; revisión del plan del paso 6, Z4)."""
    import solidum
    from solidum.core.nonfinite import NonFiniteResultError
    found = {lab: data for lab, data in mutations(_load(BASES[model]))}
    code, exc = _run(_dump(found[label]), tmp_path)
    assert exc is None, f"{type(exc).__name__}: {exc}"
    assert code == 3
    with pytest.raises(NonFiniteResultError, match="no son números finitos"):
        solidum.run_yaml(tmp_path / "m.yaml", write_output=True)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("model,label", NONFINITE_OUTPUT_WITNESSES,
                         ids=[lab for _, lab in NONFINITE_OUTPUT_WITNESSES])
def test_un_dato_que_lleva_lo_escrito_fuera_de_rango_detiene_el_analisis(
        model, label, tmp_path):
    """Código 3 por el comando y la marca del análisis detenido por el API con
    salida; sin salida, el análisis termina (su resultado es finito)."""
    import solidum
    from solidum.core.errors import AnalysisStoppedError
    found = {lab: data for lab, data in mutations(_load(BASES[model]))}
    code, exc = _run(_dump(found[label]), tmp_path)
    assert exc is None, f"{type(exc).__name__}: {exc}"
    assert code == 3
    with pytest.raises(AnalysisStoppedError, match="no son números finitos"):
        solidum.run_yaml(tmp_path / "m.yaml", write_output=True)
    solidum.run_yaml(tmp_path / "m.yaml", write_output=False)


@pytest.mark.parametrize("model,label", NONFINITE_OUTPUT_FALSE_WITNESSES,
                         ids=[lab for _, lab in NONFINITE_OUTPUT_FALSE_WITNESSES])
def test_el_relleno_de_una_barra_con_un_dato_enorme_que_no_actua_termina_bien(
        model, label, tmp_path):
    found = {lab: data for lab, data in mutations(_load(BASES[model]))}
    code, exc = _run(_dump(found[label]), tmp_path)
    assert exc is None and code == 0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("model,label", NONFINITE_PRECISION_LIMITS,
                         ids=[lab for _, lab in NONFINITE_PRECISION_LIMITS])
def test_la_masa_enorme_en_un_nudo_es_una_limitacion_conocida(model, label, tmp_path):
    """Deuda 38: hoy termina con código 0 (un modo de cuerpo rígido que no
    existe). Al saldarla, esta prueba cambia con la decisión del usuario."""
    found = {lab: data for lab, data in mutations(_load(BASES[model]))}
    code, exc = _run(_dump(found[label]), tmp_path)
    assert exc is None and code == 0


def test_cada_exclusion_del_barrido_tiene_todavia_su_testigo(tmp_path):
    """Una exclusión que ya no recibe la traza de su testigo es obsoleta: se
    borra de :data:`EXCLUDED` (el barrido no debe tolerar más de lo que
    necesita). Una sola prueba que recorre la tabla: vacía, no hay nada que
    comprobar (y no queda una prueba omitida)."""
    for key, (model, label, pattern) in sorted(EXCLUDED.items()):
        assert re.search(pattern, label), (key, label, pattern)
        base = _load(BASES[model])
        found = {lab: data for lab, data in mutations(base)}
        assert label in found, f"el testigo {model}: {label} ya no es una mutación del barrido"
        code, exc = _run(_dump(found[label]), tmp_path)
        assert exc is not None, (f"exclusión obsoleta: {key} (el testigo {model}: {label} "
                                 f"termina con el código {code}); bórrela de EXCLUDED")
        assert _exclusion_of(_deepest_solidum_function(exc)) == key, (
            f"exclusión obsoleta: el testigo de {key} falla ahora en "
            f"{_deepest_solidum_function(exc)}: {exc}")


@pytest.mark.parametrize("where,old,new", [
    ("material", "{id: 1, type: Elastic2D, E: 1000.0, nu: 0.25}",
     "{id: 1, type: Elastic2D, E: 1000.0, nu: 0.25, self: 1}"),
    ("bloque", "{name: placa, material: 1,", "{name: placa, self: 1, material: 1,"),
    ("solver", "solver: {type: NonlinearSolver, num_steps: 1}",
     "solver: {type: NonlinearSolver, num_steps: 1, self: 1}"),
])
def test_una_clave_self_es_un_parametro_desconocido(where, old, new, tmp_path):
    """El primer parámetro de la firma es el objeto que se construye, no un
    parámetro del dato: ``self: 1`` es una clave desconocida, código 2 (antes
    del arreglo, ``TypeError`` con traza; revisión del diff del paso 3b, I1)."""
    text = BASES["bloques_interfaz_refuerzo"]
    assert old in text, where
    code, exc = _run(text.replace(old, new), tmp_path)
    assert exc is None and code == 2, (code, exc)


def test_un_alias_de_yaml_recursivo_o_repetido_no_cuelga_la_lectura(tmp_path):
    """La pasada de finitud recorre cada contenedor una sola vez, también uno
    que se contiene a sí mismo o que comparten muchos alias (revisión del
    diff del paso 3b, I3): código 2 por la sección desconocida, sin traza y
    en menos de un segundo."""
    import time
    recursivo = BASES["solidos_inline"] + "zz_extra: &r [1, *r]\n"
    lineas = ["a0: &a0 [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]"]
    for k in range(1, 9):
        lineas.append(f"a{k}: &a{k} [" + ", ".join([f"*a{k - 1}"] * 10) + "]")
    exponencial = BASES["solidos_inline"] + "zz_extra:\n" + "".join(f"  {l}\n" for l in lineas)
    for text in (recursivo, exponencial):
        t0 = time.perf_counter()
        code, exc = _run(text, tmp_path)
        assert exc is None and code == 2, (code, exc)
        assert time.perf_counter() - t0 < 5.0


def test_las_bases_contienen_todas_las_claves_de_la_malla_y_de_las_interfaces():
    """Una clave que no está en ningún modelo base no la muta el barrido:
    las claves admitidas por el lector, tomadas de sus constantes, deben
    aparecer en alguna base."""
    from solidum.mesh.structured_blocks import BLOCK_KEYS, STRUCTURED_KEYS, _SEGMENT_KEYS
    present = set()
    for text in BASES.values():
        for route, v in _nodes(_load(text)):
            if isinstance(v, dict):
                present.update(v)
    expected = (set(BLOCK_KEYS) | set(_SEGMENT_KEYS) | set(STRUCTURED_KEYS)
                | set(YamlParser._INTERFACE_KEYS) | set(YamlParser._MESH_OPTIONAL)
                | set(YamlParser._MESH_RECIPE))
    assert not expected - present, sorted(expected - present)


def test_las_bases_contienen_cada_bloque_de_nodos_y_de_cargas_en_la_raiz_y_en_las_etapas():
    """Cada bloque que selecciona nodos (apoyos, cargas puntuales, masas) y
    cada bloque de carga está en alguna base, en el nivel raíz; los apoyos y
    las cargas, también dentro de una etapa (paso 5a). Las tablas salen del
    lector: un bloque nuevo sin base hace fallar la prueba."""
    root, staged = set(), set()
    for text in BASES.values():
        data = _load(text)
        root.update(data)
        for stage in data.get("stages") or []:
            staged.update(stage)
            staged.update(stage.get("loads") or {})
    expected_root = (set(YamlParser._NODE_BLOCKS) | set(YamlParser._LOAD_KEYS)
                     | {"linear_constraints", "user_modules"})
    assert not expected_root - root, sorted(expected_root - root)
    expected_staged = set(YamlParser._BC_BLOCKS) | set(YamlParser._POINT_LOAD_BLOCKS)
    assert not expected_staged - staged, sorted(expected_staged - staged)


def test_toda_seccion_raiz_que_admite_el_lector_esta_en_una_base_del_barrido():
    """Las secciones de primer nivel que admite el lector, tomadas de él (las
    suyas y las de cada familia, también las de los módulos de usuario, que
    la fixture carga), están en alguna base, y el barrido muta todas las de
    las bases: una sección nueva sin base hace fallar la prueba (revisión del
    plan del paso 6, Z7; sin lista de lo cubierto desde el paso 6b-ii)."""
    from solidum.registry import Registry
    admitted = set(YamlParser._TOP_LEVEL_KEYS) | {f.YAML_SECTION for f in Registry.families()}
    present = set().union(*(_load(text) for text in BASES.values()))
    assert not admitted - present, sorted(admitted - present)
    # Lo que corren las pruebas parametrizadas (cada subárbol de
    # :func:`_subtrees`), no lo que puede dar el generador (revisión del plan
    # del paso 6b-iii, A3).
    mutated = set()
    for text in BASES.values():
        data = _load(text)
        for subtree in _subtrees(data):
            mutated |= {label.split(".", 1)[0] for label, _ in mutations(data, subtree)}
    assert not present - mutated, sorted(present - mutated)


#: Un tipo o una sección de un módulo de usuario que el archivo no declara,
#: con el módulo cargado en el proceso (la fixture los carga todos): código 2
#: y el texto de un proceso nuevo (paso 6b-i; antes, código 0). Las dos
#: primeras son mutaciones del barrido; la tercera sustituye además el solver;
#: la cuarta declara otro módulo, y la pista lista el que falta (AA7).
UNDECLARED_MODULE_WITNESSES = [
    ("u_discontinuities_embebida_seguimiento", "user_modules.=[]", {},
     "Secciones desconocidas: ['crack_trackers']"),
    ("u_discontinuities_embebida_seguimiento", f"{ROOT_LABEL}.-user_modules", {},
     "Secciones desconocidas: ['crack_trackers']"),
    ("p5_marco_lineas", "user_modules.=[]",
     {"solver": {"type": "DissipationArcLengthSolver", "initial_tau": 1.0e-3, "max_steps": 5}},
     "solver: tipo desconocido 'DissipationArcLengthSolver'"),
    ("u_discontinuities_embebida_seguimiento", "user_modules.=[]",
     {"user_modules": ["dissipation_control"]},
     "decláralo en 'user_modules' (disponibles: ['discontinuities'])"),
]


@pytest.mark.parametrize("model,label,extra,text", UNDECLARED_MODULE_WITNESSES,
                         ids=[f"{m}-{lab}-{'+'.join(e) or 'base'}"
                              for m, lab, e, _ in UNDECLARED_MODULE_WITNESSES])
def test_un_tipo_de_un_modulo_cargado_que_el_archivo_no_declara_es_un_dato_invalido(
        model, label, extra, text, tmp_path, capsys):
    from solidum.registry import ElementRegistry
    assert "CST_Embedded2D" in ElementRegistry.names()       # cargado en el proceso
    found = dict(mutations(_load(BASES[model])))
    assert label in found, f"{model}: {label} ya no es una mutación del barrido"
    code, exc = _run(_dump({**found[label], **extra}), tmp_path)
    err = capsys.readouterr().err
    assert exc is None and code == 2, (code, exc, err)
    assert text in err, err
    assert "decláralo en 'user_modules'" in err, err


# Referencia a un id de otra familia (revisión del plan del paso 2b, R8): un
# id que existe, pero en otra sección, es un dato inválido con su lugar.
CROSS_FAMILY = [
    ("marco_fibras", ("elements", 1, "material"), 7,
     "referencia a material inexistente (material=7)"),
    ("bloques_opciones", ("constraints", 0, "material"), 11,
     "material: referencia a material inexistente (11)"),
    ("bloques_opciones", ("constraints", 0, "bond", "law"), 2,
     "law: referencia a material de interfaz inexistente (2)"),
    ("bloques_opciones", ("interfaces", 0, "material"), 1,
     "no está declarado en 'interface_materials'"),
]


@pytest.mark.parametrize("model,route,value,text", CROSS_FAMILY,
                         ids=[".".join(map(str, c[1])) + f"={c[2]}" for c in CROSS_FAMILY])
def test_una_referencia_a_un_id_de_otra_familia_es_un_dato_invalido(
        model, route, value, text, tmp_path, capsys):
    code, exc = _run(_dump(_put(_load(BASES[model]), route, value)), tmp_path)
    assert exc is None, exc
    err = capsys.readouterr().err
    assert code == 2, err
    assert text in err, err


# ---------------------------------------------------------------------------
# Oráculos del paso 6b-iii: aceptaciones en silencio que el barrido no ve con
# los códigos (una mutación cuyo resultado correcto nunca es 0).
# ---------------------------------------------------------------------------

def test_una_seccion_escrita_dos_veces_es_un_dato_invalido(tmp_path, capsys):
    """Cada sección de primer nivel de cada base, escrita otra vez al final del
    archivo (O1): código 2 con la línea de las dos. Antes, PyYAML conservaba
    la última en silencio (código 0)."""
    failures, count = [], 0
    for model, text in BASES.items():
        if not _available(model):
            continue
        for key, value in _load(text).items():
            count += 1
            code, exc = _run(text + "\n" + _dump({key: value}), tmp_path)
            err = capsys.readouterr().err
            if exc is not None or code != 2 or f"la clave '{key}' está repetida" not in err:
                failures.append(f"{model}: {key} -> {code} {exc or err.strip()[:150]}")
    assert count > 0
    assert not failures, f"{len(failures)} de {count}:\n" + "\n".join(failures[:20])


def _group_keyed_maps(data, groups):
    """``(ruta, clave)`` de los mapas cuyas claves son todas grupos del modelo
    (``*_by_group``, ``mesh_physical_groups``…), fuera de ``mesh``, donde se
    definen los grupos de una malla por bloques."""
    for route, v in _nodes(data):
        if route[:1] == ("mesh",) or not isinstance(v, dict) or not v:
            continue
        if all(isinstance(k, str) and k in groups for k in v):
            for k in v:
                yield route, k


def test_un_mapa_por_grupo_con_un_grupo_que_el_modelo_no_tiene_es_un_dato_invalido(
        tmp_path, capsys):
    """Cada clave de un mapa por nombre de grupo, renombrada a un grupo que
    el modelo no tiene (O4): código 2. Los mapas se derivan de los grupos del
    modelo construido, no de una lista. Antes, la receta de un grupo de Gmsh
    inexistente se ignoraba (código 0)."""
    failures, count = [], 0
    for model, text in BASES.items():
        if not _available(model):
            continue
        (tmp_path / "m.yaml").write_text(text, encoding="utf-8")
        try:
            domain = solidum.load_yaml(tmp_path / "m.yaml").domain
            groups = set(getattr(domain, "physical_groups", None) or {})
        finally:
            capsys.readouterr()
        data = _load(text)
        for route, key in _group_keyed_maps(data, groups):
            count += 1
            parent = data
            for k in route:
                parent = parent[k]
            renamed = {("zz_grupo" if k == key else k): v for k, v in parent.items()}
            code, exc = _run(_dump(_put(data, route, renamed) if route else renamed), tmp_path)
            err = capsys.readouterr().err
            if exc is not None or code != 2 or "zz_grupo" not in err:
                label = ".".join(map(str, route))
                failures.append(f"{model}: {label}.{key} -> {code} {exc or err.strip()[:150]}")
    assert count > 0
    assert not failures, f"{len(failures)} de {count}:\n" + "\n".join(failures[:20])


#: Corrupciones de un archivo de entrada (O5): cortado a la mitad, vacío y con
#: bytes que no son de ningún formato de texto.
CORRUPTIONS = {
    "cortado": lambda raw: raw[: len(raw) // 2],
    "vacío": lambda raw: b"",
    "basura": lambda raw: b"\x00\xff\xfezz\x00" * 8,
}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_un_archivo_de_entrada_cortado_vacio_o_con_basura_no_termina_con_traza(tmp_path):
    """Los archivos que nombra cada base (las hojas de texto que son un archivo
    existente: la malla, la geometría, el CSV de referencia; sin lista),
    cortados, vacíos o con basura (O5): nunca código 1 ni una excepción (meshio
    responde a un archivo vacío con ``sys.exit``, que también cuenta). Vacío o
    con basura, el resultado correcto es siempre un dato inválido (código 2);
    cortado puede ser todavía un archivo válido (un CSV con menos filas)."""
    failures, count = [], 0
    for model, text in BASES.items():
        if not _available(model):
            continue
        data = _load(text)
        for route, value in _nodes(data):
            if not isinstance(value, str) or not Path(value).is_absolute() \
                    or not Path(value).is_file():
                continue
            raw = Path(value).read_bytes()
            for name, corrupt in CORRUPTIONS.items():
                count += 1
                copy_path = tmp_path / f"corrupto{Path(value).suffix}"
                copy_path.write_bytes(corrupt(raw))
                try:
                    code, exc = _run(_dump(_put(data, route, copy_path.as_posix())), tmp_path)
                except SystemExit as stop:  # meshio: el proceso terminaría
                    code, exc = None, stop
                label = f"{model}: {'.'.join(map(str, route))} {name}"
                if exc is not None:
                    failures.append(f"{label} -> {type(exc).__name__}: {exc}")
                elif code == 1 or (name != "cortado" and code != 2):
                    failures.append(f"{label} -> código {code}")
    assert count > 0
    assert not failures, f"{len(failures)} de {count}:\n" + "\n".join(failures)


# ---------------------------------------------------------------------------
# O2: una componente de más en una lista de números (paso 6b-iii-b; revisión
# del plan del paso 6b-iii, B5)
# ---------------------------------------------------------------------------
#: La componente que se añade: no nula y no entera (un id que no es un id, una
#: coordenada que no es cero).
EXTRA_COMPONENT = 0.37


#: Listas de longitud libre en las que un elemento más puede, legítimamente, no
#: cambiar la salida: los instantes de ``results.frequency.at``, cada uno
#: escrito en el primer paso con factor (o tiempo) ≥ él (manual de usuario,
#: «Salida»), así que 0.37 cae en un paso que ya se escribía. Es la ruta, no la
#: clave: el ``at`` de una columna de la historia es un punto del espacio.
FREE_LENGTH_ROUTES = (("output", "results", "frequency", "at"),)


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_position_expression(x) -> bool:
    """Un texto que es una expresión de la posición (``"5*x"``, ``"y"``)."""
    from solidum.utils.expressions import ExpressionError, PointExpression
    if not isinstance(x, str):
        return False
    try:
        PointExpression(x)
    except ExpressionError:
        return False
    return True


def _numeric_lists(data):
    """``(ruta, lista)`` de cada lista no vacía de números o expresiones de la
    posición (``body_force: [0.0, "-1*(1+y)"]``, ``mapping: ["x", "y"]``;
    revisión del diff del paso 6b-iii-b, AD7) del árbol, salvo el interior del
    solver de una etapa (:func:`_pending`) y las de :data:`FREE_LENGTH_ROUTES`."""
    for route, v in _nodes(data):
        if (route and isinstance(v, list) and v and not _pending(route)
                and tuple(route) not in FREE_LENGTH_ROUTES
                and all(_is_number(x) or _is_position_expression(x) for x in v)):
            yield route, v


def _output_fingerprint(folder: Path) -> str:
    """Huella de todo lo que el análisis escribió en ``folder`` (nombres y
    contenidos), salvo el YAML."""
    import hashlib
    h = hashlib.sha1()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name != "m.yaml":
            h.update(path.relative_to(folder).as_posix().encode("utf-8"))
            h.update(path.read_bytes())
    return h.hexdigest()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("model", [
    pytest.param(m, marks=() if _available(m) else (
        pytest.mark.skip(reason=f"{m}: archivo o dependencia no disponible"),)) for m in BASES])
def test_una_componente_de_mas_en_una_lista_de_numeros_no_se_acepta_en_silencio(
        model, tmp_path):
    """Oráculo diferencial O2, independiente de la corrección (sin una tabla
    de los vectores espaciales): a cada lista de números de la base se le
    añade una componente no nula. El resultado debe ser un dato inválido
    (código 2) o una salida distinta de la de la base; código 0 o 3 con la
    misma salida es una componente descartada en silencio, como las
    coordenadas y la gravedad hasta el paso 6b-iii-b (D11). Nunca código 1."""
    base = _load(BASES[model])
    runs = iter(range(10 ** 6))

    def run(data):
        folder = tmp_path / f"r{next(runs)}"
        folder.mkdir()
        code, exc = _run(_dump(data), folder)
        return code, exc, _output_fingerprint(folder)

    code, exc, reference = run(base)                 # calienta Numba
    assert exc is None and code == 0, (model, code, exc)
    assert run(base)[2] == reference, f"{model}: la salida de la base no es reproducible"
    failures, count = [], 0
    for route, values in _numeric_lists(base):
        count += 1
        label = ".".join(map(str, route)) + f".+{EXTRA_COMPONENT}"
        faulthandler.dump_traceback_later(LIMIT_S, exit=True, file=sys.__stderr__)
        try:
            code, exc, fingerprint = run(_put(base, route, values + [EXTRA_COMPONENT]))
        finally:
            faulthandler.cancel_dump_traceback_later()
        if exc is not None:
            failures.append(f"{model}: {label} -> {type(exc).__name__}: "
                            f"{str(exc).splitlines()[0][:200] if str(exc) else ''}")
        elif code not in (0, 2, 3):
            failures.append(f"{model}: {label} -> código {code}")
        elif code != 2 and fingerprint == reference:
            failures.append(f"{model}: {label} -> código {code} y la misma salida que la base: "
                            f"una componente de más aceptada en silencio")
    assert not failures, f"{len(failures)} de {count} listas:\n" + "\n".join(failures)


# ---------------------------------------------------------------------------
# O6: un eje que el modelo no tiene (ADR 0049, D15; revisión del diff del paso
# 6b-iii-c, AE1)
# ---------------------------------------------------------------------------
#: ``near`` para clasificar un texto como condición, sin evaluarla.
_NEAR_ANY = {"near": lambda a, b, tol=None: True}
#: Claves cuyo texto no es una expresión de la posición aunque lo parezca:
#: selectores, nombres de grupos y de magnitudes (más :data:`FREE_TEXT_KEYS`).
NOT_EXPRESSION_KEYS = ("coord", "loc", "type", "group_name", "element", "group", "interface",
                       "var", "component", "reduce", "end", "which", "dof")


def _expression_kind(text: str) -> str | None:
    """``"posición"``, ``"normal"`` o ``"condición"``: qué es ``text`` en el
    lenguaje de las expresiones del YAML; ``None`` si no es ninguna."""
    from solidum.utils.expressions import ExpressionError, PointExpression
    for kind, kwargs in (("posición", {}), ("normal", {"normal": True}),
                         ("condición", {"predicate": True, "functions": _NEAR_ANY})):
        try:
            PointExpression(text, **kwargs)
            return kind
        except ExpressionError:
            pass
    return None


def _missing_axis_mutations(data):
    """``(etiqueta, árbol)`` de cada mutación que hace usar z (o nz) a una
    expresión, una condición o un selector por coordenada, **sin cambiar su
    valor si z valiera 0**: ``(e) + 0*z``, ``(e) + 0*nz``, ``(c) and z <
    1e300``, ``loc`` y ``coord`` al eje z, y la clave de un extremo en la
    forma de mapa de un ``*_by_coord`` (``x_min:`` → ``z_min:``)."""
    from solidum.utils.node_selection import COORD_LOCS
    for route, v in _nodes(data):
        if not route or _pending(route):
            continue
        label = ".".join(map(str, route))
        last = next((k for k in reversed(route) if isinstance(k, str)), "")
        if isinstance(v, str):
            if last == "loc" and v in COORD_LOCS and v[0] != "z":
                yield f"{label}=z{v[1:]}", _put(data, route, "z" + v[1:])
            elif last == "coord" and v in ("x", "y"):
                yield f"{label}=z", _put(data, route, "z")
            elif last not in NOT_EXPRESSION_KEYS and last not in FREE_TEXT_KEYS:
                kind = _expression_kind(v)
                if kind == "posición":
                    yield f"{label}+0*z", _put(data, route, f"({v}) + 0*z")
                elif kind == "normal":
                    yield f"{label}+0*nz", _put(data, route, f"({v}) + 0*nz")
                elif kind == "condición":
                    yield f"{label} and z", _put(data, route, f"({v}) and z < 1e300")
        elif isinstance(v, dict) and str(last).endswith("_by_coord"):
            for key in v:
                if key in COORD_LOCS and key[0] != "z":
                    new = {("z" + k[1:] if k == key else k): val for k, val in v.items()}
                    yield f"{label}.{key}->z{key[1:]}", _put(data, route, new)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("model", [
    pytest.param(m, marks=() if _available(m) else (
        pytest.mark.skip(reason=f"{m}: archivo o dependencia no disponible"),)) for m in BASES])
def test_un_eje_que_un_modelo_2d_no_tiene_es_un_dato_invalido(model, tmp_path, monkeypatch):
    """Oráculo O6, derivado de las bases (ADR 0049, D15): en un modelo 2D,
    cada expresión de la posición, condición o selector por coordenada se
    cambia por uno que usa z sin cambiar su valor si z valiera 0
    (:func:`_missing_axis_mutations`). Antes de D15 la corrida terminaba
    como la base (código 0); debe ser un dato inválido, código 2. Vale
    también para una sección N+1 que evalúe una expresión de la posición.
    Las bases que no son 2D se omiten."""
    from solidum.core.element import element_dimension
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "base.yaml"
    path.write_text(BASES[model], encoding="utf-8")
    dims = {element_dimension(e) for e in YamlParser(str(path)).parse().elements.values()}
    if dims != {2}:
        pytest.skip(f"{model}: no es un modelo 2D (dimensiones {sorted(dims)})")
    failures, count = [], 0
    for label, mutated in _missing_axis_mutations(_load(BASES[model])):
        count += 1
        folder = tmp_path / f"r{count}"
        folder.mkdir()
        faulthandler.dump_traceback_later(LIMIT_S, exit=True, file=sys.__stderr__)
        try:
            code, exc = _run(_dump(mutated), folder)
        finally:
            faulthandler.cancel_dump_traceback_later()
        if exc is not None:
            failures.append(f"{model}: {label} -> {type(exc).__name__}: "
                            f"{str(exc).splitlines()[0][:200] if str(exc) else ''}")
        elif code != 2:
            failures.append(f"{model}: {label} -> código {code}: el eje z de un modelo 2D "
                            "aceptado")
    if not count:
        pytest.skip(f"{model}: sin expresiones ni selectores por coordenada")
    assert not failures, f"{len(failures)} de {count}:\n" + "\n".join(failures)
