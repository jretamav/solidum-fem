"""La salida y las figuras comprobadas al leer el archivo (ADR 0049, paso 5b;
decisión D2 del usuario).

Cada caso es uno de los que antes salían con traza al crear el escritor, o
con ``[ERROR]`` y código 0 después de calcular (``informes/prototipos_
2026-12-23/paso5_adr0049/exploracion_salida_archivos.md``, tabla 2). Ahora:

- ``python -m solidum`` termina con el código 2 y sin escribir resultados;
- **lectura = cálculo**: el escritor de resultados, creado sin la fase de la
  salida de la lectura (un guion que no lee el archivo), da los mismos
  problemas, con la marca de entrada: los dos llaman a ``output_problems``
  con el mismo contexto del análisis (``YamlParser.writer_context``).
"""
from __future__ import annotations

import pytest

import solidum
from solidum.core.errors import ModelInputError

BARRAS = """\
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 200.0e9, density: 7850.0}
elements:
  - {id: 1, type: Truss2D, material: 1, A: 0.01, nodes: [1, 2]}
  - {id: 2, type: Truss2D, material: 1, A: 0.01, nodes: [2, 3]}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}
  - {node_id: 3, uy: 0.0}
point_loads_by_node:
  - {node_id: 3, ux: 1000.0}
"""
ESTATICO = "solver: {type: NonlinearSolver, num_steps: 2}\n"
NEWMARK = "solver: {type: NewmarkSolver, t_end: 0.002, dt: 0.001}\n"
HISTORIA = ("  history:\n    columns:\n      - {name: u, displacement: {node: 3, dof: ux}}\n"
            "      - {name: P, reaction: {node: 1, dof: ux}}\n")

#: (caso, solver, bloque output (sin la clave), texto del problema)
CASOS = [
    ("nodo inexistente", ESTATICO,
     "  history:\n    columns:\n      - {name: u, displacement: {node: 99, dof: ux}}\n",
     "no hay ningún nodo 99"),
    ("grupo inexistente", ESTATICO,
     "  history:\n    columns:\n      - {name: u, displacement: {group: Arriba, dof: ux}}\n",
     "no tiene grupos"),
    ("punto sin nodo", ESTATICO,
     "  history:\n    columns:\n      - {name: u, displacement: {at: [5.0, 5.0], dof: ux}}\n",
     "ningún nodo a distancia"),
    ("grado de libertad que el nodo no tiene", ESTATICO,
     "  history:\n    columns:\n      - {name: u, displacement: {node: 3, dof: rz}}\n",
     "no tiene el grado de libertad 'rz'"),
    ("reacción en un grado de libertad libre", ESTATICO,
     "  history:\n    columns:\n      - {name: R, reaction: {node: 3, dof: ux}}\n",
     "necesita 'ux' prescrito"),
    ("variable interna que no existe", ESTATICO,
     "  history:\n    columns:\n      - {name: d, element: {var: damage}}\n",
     "ningún elemento del selector tiene la variable interna escalar 'damage'"),
    ("campo nodal que el modelo no tiene", ESTATICO,
     "  results: {nodal_results: [Rotations]}\n",
     "nodal_results: campos inexistentes en este modelo ['Rotations']"),
    ("campo por celda que el modelo no tiene", ESTATICO,
     "  results: {element_results: [Damage]}\n",
     "element_results: campos inexistentes en este modelo ['Damage']"),
    ("diagramas en el tiempo", NEWMARK,
     "  results: {diagrams: true}\n",
     "output.results.diagrams: los diagramas de fuerzas internas sólo se escriben"),
    ("energía en el tiempo", NEWMARK,
     "  history:\n    columns:\n      - {name: W, energy: external_work}\n",
     "las energías sólo se registran en análisis estáticos"),
    ("reacción en el tiempo", NEWMARK,
     "  history:\n    columns:\n      - {name: R, reaction: {node: 1, dof: ux}}\n",
     "la reacción sólo se registra en análisis estáticos"),
    ("nombre de archivo que no es un texto", ESTATICO,
     "  file_name: 5\n", "output.file_name: se esperaba el nombre base"),
    ("historia en un archivo que no es un texto", ESTATICO,
     "  history:\n    file: 5\n    columns:\n      - {name: u, displacement: {node: 3, dof: ux}}\n",
     "output.history.file: se esperaba el nombre del archivo"),
    ("ids de text_export que no son una lista", ESTATICO,
     "  text_export: {export: true, nodes: 5}\n",
     "output.text_export.nodes: se esperaba 'all' o una lista de ids"),
    ("ids de text_export inexistentes", ESTATICO,
     "  text_export: {export: true, nodes: [1, 99]}\n",
     "output.text_export.nodes: nodos inexistentes [99]"),
    ("clave mal escrita en output", ESTATICO,
     "  histroy: {columns: [{name: u, displacement: {node: 3, dof: ux}}]}\n",
     "output: claves no admitidas ['histroy']"),
    ("clave mal escrita en results", ESTATICO,
     "  results: {frecuency: all_steps}\n",
     "output.results: claves no admitidas ['frecuency']"),
    ("columna de una curva que no está en la historia", ESTATICO,
     HISTORIA + "  plots:\n    - {type: curve, x: u, y: P_kN}\n",
     "output.plots[0].y: 'P_kN' no es una columna de la historia"),
    ("curva sin historia", ESTATICO,
     "  plots:\n    - {type: curve, x: u, y: P}\n",
     "la figura 'curve' lee columnas de la historia"),
    ("campo de la deformada que el modelo no tiene", ESTATICO,
     "  plots:\n    - {type: deformed, field: Damage}\n",
     "output.plots[0].field: 'Damage' no es un campo del VTK"),
    ("label_column que no está en la historia", ESTATICO,
     HISTORIA + "  plots:\n    - {type: deformed, label_column: v}\n",
     "output.plots[0].label_column: 'v' no es una columna"),
    ("referencia que no existe", ESTATICO,
     HISTORIA + "  plots:\n    - {type: curve, x: u, y: P, reference: "
                "[{file: ensayo.csv, x: u, y: P}]}\n",
     "No existe el archivo de referencia"),
    ("instante numérico con last_step", ESTATICO,
     "  plots:\n    - {type: deformed, at: [0.5]}\n",
     "output.plots[0].at: [0.5]: con results.frequency: last_step"),
    ("deformada sin desplazamientos en nodal_results", ESTATICO,
     "  results: {nodal_results: [Supports]}\n  plots:\n    - {type: deformed}\n",
     "no tiene 'Displacements'"),
    ("diagrama de M en barras", ESTATICO,
     "  plots:\n    - {type: diagram, var: M}\n",
     "output.plots[0].var: los elementos de este modelo no dan 'M' a lo largo del elemento"),
    # Revisión del diff, X1: los campos del VTK con los filtros, y las
    # posiciones de las referencias de un diagrama.
    ("campo de la deformada con element_results vacío", ESTATICO,
     "  results: {element_results: []}\n  plots:\n    - {type: deformed, field: Von_Mises}\n",
     "output.plots[0].field: 'Von_Mises' no es un campo del VTK"),
    ("bandera de cinemática no lineal sin elementos no lineales", ESTATICO,
     "  plots:\n    - {type: deformed, field: Geometrically_Nonlinear}\n",
     "output.plots[0].field: 'Geometrically_Nonlinear' no es un campo del VTK"),
    ("referencia de diagrama fuera del elemento", ESTATICO,
     "  plots:\n    - {type: diagram, var: N, reference: [{points: [[1, 0.0, 1.0], "
     "[1, 5.0, 1.0]]}]}\n",
     "output.plots[0].reference[0].points: elemento 1, posiciones fuera del elemento (s entre 0 "
     "y 1)"),
    ("referencia de diagrama de un elemento que no está", ESTATICO,
     "  plots:\n    - {type: diagram, var: N, reference: [{points: [[7, 0.0, 1.0], "
     "[7, 0.5, 1.0]]}]}\n",
     "output.plots[0].reference[0].points: los elementos [7] no están en el archivo de diagramas"),
    ("diagrama en el tiempo", NEWMARK,
     "  plots:\n    - {type: diagram, var: N}\n",
     "output.plots[0]: la figura 'diagram' lee el archivo de diagramas"),
]


def _escribir(tmp_path, solver: str, salida: str):
    ruta = tmp_path / "m.yaml"
    ruta.write_text(BARRAS + solver + "output:\n" + salida, encoding="utf-8")
    return ruta


@pytest.mark.parametrize("caso,solver,salida,texto", CASOS, ids=[c[0] for c in CASOS])
def test_la_salida_mal_declarada_es_un_error_al_leer_con_codigo_2(
        tmp_path, capsys, caso, solver, salida, texto):
    from solidum.__main__ import main
    ruta = _escribir(tmp_path, solver, salida)
    with pytest.raises(ModelInputError) as exc:
        solidum.load_yaml(ruta)
    assert any(texto in p for p in exc.value.problems), exc.value.problems
    assert main([str(ruta)]) == 2
    assert texto in capsys.readouterr().err
    # No calculó ni escribió nada.
    assert not list(tmp_path.glob("m_*"))


@pytest.mark.parametrize("caso,solver,salida,texto", CASOS, ids=[c[0] for c in CASOS])
def test_el_escritor_da_los_mismos_problemas_que_la_lectura(
        tmp_path, caso, solver, salida, texto):
    """Lectura = cálculo: el escritor de resultados, creado por un guion con
    el mismo bloque ``output`` sobre el mismo modelo (leído sin él) y el
    contexto del análisis de la lectura, da los mismos problemas, con la
    marca, antes de calcular."""
    import yaml
    from solidum.utils.output_writer import OutputWriter
    ruta = _escribir(tmp_path, solver, salida)
    with pytest.raises(ModelInputError) as leido:
        solidum.load_yaml(ruta)
    sin_salida = tmp_path / "sin.yaml"
    sin_salida.write_text(BARRAS + solver, encoding="utf-8")
    modelo = solidum.load_yaml(sin_salida)
    cfg = yaml.safe_load("output:\n" + salida)["output"]
    contexto = modelo.parser.writer_context()
    with pytest.raises(ModelInputError) as escrito:
        OutputWriter(modelo.domain, modelo.assembler, cfg, ruta,
                     modelo.parser.get_external_forces(), **contexto.writer_kwargs())
    assert escrito.value.problems == leido.value.problems


def test_la_salida_valida_se_acepta_y_se_escribe(tmp_path):
    """El caso válido de la misma familia: historia, figuras de cada tipo que
    admite el modelo, salida de texto e ids existentes."""
    salida = (HISTORIA + "  results: {frequency: all_steps, nodal_results: [Displacements]}\n"
              "  text_export: {export: true, nodes: [1, 3], elements: all}\n"
              "  plots:\n    - {type: mesh}\n    - {type: curve, x: u, y: P}\n"
              "    - {type: deformed, at: [0.5, final], label_column: u}\n"
              "    - {type: diagram, var: N}\n")
    ruta = _escribir(tmp_path, ESTATICO, salida)
    solidum.load_yaml(ruta).solve(write_output=True)
    assert (tmp_path / "m_historia.csv").is_file()
    assert (tmp_path / "m_text_export.txt").is_file()


def test_solidum_post_comparte_las_comprobaciones_sin_modelo(tmp_path):
    """``solidum-post`` (sin construir el modelo) rechaza con código 2 lo que
    se decide sin él: una columna de una curva que no está en la historia."""
    from solidum.post.__main__ import main as post_main
    ruta = _escribir(tmp_path, ESTATICO, HISTORIA + "  plots:\n    - {type: curve, x: u, y: Q}\n")
    assert post_main([str(ruta)]) == 2


# --- Paridad del contexto del despacho (revisión del diff, X8; T5) -----------

MARCO_LINEAS = """\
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
point_loads_by_node:
  - {node_id: 3, uy: -1.0e3}
line_loads:
  - {elements: {ids: [1]}, q: [0.0, -10.0]}
"""

ETAPAS = MARCO_LINEAS.split("point_loads_by_node:")[0] + """\
stages:
  - name: carga
    loads:
      point_loads_by_node:
        - {node_id: 3, uy: -1.0e3}
      line_loads:
        - {elements: {ids: [1]}, q: [0.0, -10.0]}
    boundary_conditions_by_node:
      - {node_id: 2, uy: 0.0}
    solver: {type: NonlinearSolver, num_steps: 2}
  - name: vibra
    solver: {type: NewtonNewmarkSolver, t_end: 0.02, dt: 0.01}
"""


class _Alto(Exception):
    """Detiene el despacho en cuanto crea el escritor."""


def _modelos_de_paridad():
    from _solvers_minimos import PARAMS, PARAMS_MODULOS
    # El solver de un módulo de usuario, con su módulo declarado: el lector
    # sólo ve los módulos que declara el archivo (ADR 0020, P4).
    tabla = {n: (b, "") for n, b in PARAMS.items()}
    for modulo, bloques in PARAMS_MODULOS.items():
        tabla.update({n: (b, f"user_modules: [{modulo}]\n") for n, b in bloques.items()})
    casos = [(n, modulos + MARCO_LINEAS + "solver: " + b.replace("TIP", "3") + "\n")
             for n, (b, modulos) in tabla.items() if not n.startswith("ThetaMethod")]
    return casos + [("etapas", ETAPAS)]


@pytest.mark.parametrize("nombre,texto", _modelos_de_paridad(),
                         ids=[c[0] for c in _modelos_de_paridad()])
def test_el_despacho_crea_el_escritor_con_el_contexto_de_la_lectura(
        tmp_path, monkeypatch, nombre, texto):
    """El escritor que crea el despacho (``write_output=True``) recibe el mismo
    contexto que la lectura usó para comprobar la salida
    (``YamlParser.writer_context``), para cada solver registrado sobre un
    marco con carga de línea y para un modelo con etapas (una estática y otra
    en el tiempo). Un despacho que pasara otro contexto haría que la lectura
    y el escritor dijeran cosas distintas."""
    from solidum.user import available_user_modules, load_user_module
    from solidum.utils.output_writer import OutputWriter
    for m in available_user_modules():
        load_user_module(m)
    ruta = tmp_path / "m.yaml"
    ruta.write_text(texto, encoding="utf-8")
    modelo = solidum.load_yaml(ruta)
    creados = []
    init = OutputWriter.__init__

    def espia(self, *args, **kwargs):
        init(self, *args, **kwargs)
        creados.append(self.context)
        raise _Alto
    monkeypatch.setattr(OutputWriter, "__init__", espia)
    with pytest.raises(_Alto):
        modelo.solve(write_output=True)
    assert creados == [modelo.parser.writer_context()]


def test_un_guion_con_cargas_equivalentes_en_el_tiempo_rechaza_las_fuerzas_de_marco(tmp_path):
    """Revisión del diff, X2: un guion que crea el escritor de un análisis en
    el tiempo con una carga que trae cargas equivalentes por elemento (un
    ``LoadVector`` de una carga distribuida) sin la bandera
    ``distributed_loads`` rechaza la fuerza interna de un marco, como antes
    del paso 5b: la carga del instante no se descontaría bien."""
    from solidum.utils.output_writer import OutputWriter
    ruta = tmp_path / "m.yaml"
    ruta.write_text(MARCO_LINEAS + "solver: {type: LinearSolver}\n", encoding="utf-8")
    modelo = solidum.load_yaml(ruta)
    F = (modelo.parser.get_external_forces()
         + modelo.parser.get_distributed_loads(modelo.assembler))
    cfg = {"history": {"columns": [{"name": "M", "element": {"id": 1, "var": "M", "end": "i"}}]}}
    with pytest.raises(ModelInputError, match="con carga distribuida sólo se registran"):
        OutputWriter(modelo.domain, modelo.assembler, cfg, ruta, F, static=False)
    # Estático, la misma carga es la del análisis: se acepta.
    OutputWriter(modelo.domain, modelo.assembler, cfg, ruta, F, static=True)
