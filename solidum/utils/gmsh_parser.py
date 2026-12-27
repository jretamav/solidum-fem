# solidum_fem/solidum/utils/gmsh_parser.py
"""Lector de mallas de Gmsh (``.msh``) a un :class:`Domain`.

Celdas admitidas (nombres de meshio) y elemento por omisión:

====================  ==========  ==================
celda                 dimensión   elemento
====================  ==========  ==================
``triangle``          2           ``Tri3``
``triangle6``         2           ``Tri6``
``quad``              2           ``Quad4``
``quad8``             2           ``Quad8``
``quad9``             2           ``Quad9``
``tetra``             3           ``Tet4``
``tetra10``           3           ``Tet10``
``hexahedron``        3           ``Hex8``
``hexahedron20``      3           ``Hex20``
``hexahedron27``      3           ``Hex27``
``line``, ``line3``   1           ninguno (contorno)
====================  ==========  ==================

Las celdas de la dimensión de la malla (la mayor presente) son elementos. Las
de dimensión menor (líneas en 2D; triángulos y cuadriláteros en 3D) sólo son
contorno, para las cargas por grupo físico (ADR 0023), salvo que su grupo
físico pida un elemento explícito (``element`` en ``mesh_physical_groups``):
así entran, p. ej., barras de refuerzo dentro de un sólido.

**Orden de los nodos.** Cada celda trae sus nodos en el orden de meshio. Se
llevan al orden del elemento de Solidum casando sus coordenadas de referencia
(``_CELL_REFERENCE``, tomadas de Gmsh con la permutación de meshio aplicada)
con las ``REFERENCE_NODES`` del elemento (ADR 0022), que usan las mismas
celdas de referencia. Un elemento sin ``REFERENCE_NODES`` recibe los nodos en
el orden de la celda.

**Orientación.** Un elemento sólido con jacobiano negativo en el centro
(celda horaria en 2D, invertida en 3D) se reordena reflejando su celda de
referencia (ξ ↔ η); uno degenerado (jacobiano nulo) es un error.
"""
from __future__ import annotations

import os

import numpy as np

from solidum.core.domain import Domain
from solidum.core.errors import (InvalidParameterError, ModelInputError, located_problems,
                                 stopped_building)
from solidum.logging import get_logger
from solidum.registry import ElementRegistry
from solidum.utils.files import read_mesh_file
from solidum.utils.node_selection import empty_group_problem, missing_group_problem

try:
    import meshio
except ImportError:
    raise ImportError("Falta la librería 'meshio'. Instálala con: pip install meshio")

_log = get_logger("parsers.gmsh")

_L = ((-1.0,), (1.0,))
_TRI = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
_QUAD = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
_QUAD_MID = ((0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))
_TET = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_HEX = ((-1.0, -1.0, -1.0), (1.0, -1.0, -1.0), (1.0, 1.0, -1.0), (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0))
_HEX_MID = ((0.0, -1.0, -1.0), (1.0, 0.0, -1.0), (0.0, 1.0, -1.0), (-1.0, 0.0, -1.0),
            (0.0, -1.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (-1.0, 0.0, 1.0),
            (-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0))

# Celda de meshio → (celda de referencia, coordenadas de referencia de sus
# nodos en el orden de meshio, elemento por omisión). Las coordenadas salen de
# ``gmsh.model.mesh.getElementProperties`` con ``_gmsh_to_meshio_order`` de
# meshio aplicado; tests/test_gmsh_parser_celdas.py lo comprueba con Gmsh.
_CELL_REFERENCE = {
    "line": ("line", _L, None),
    "line3": ("line", _L + ((0.0,),), None),
    "triangle": ("tri", _TRI, "Tri3"),
    "triangle6": ("tri", _TRI + ((0.5, 0.0), (0.5, 0.5), (0.0, 0.5)), "Tri6"),
    "quad": ("quad", _QUAD, "Quad4"),
    "quad8": ("quad", _QUAD + _QUAD_MID, "Quad8"),
    "quad9": ("quad", _QUAD + _QUAD_MID + ((0.0, 0.0),), "Quad9"),
    "tetra": ("tet", _TET, "Tet4"),
    "tetra10": ("tet", _TET + ((0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.0),
                               (0.0, 0.0, 0.5), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)), "Tet10"),
    "hexahedron": ("hex", _HEX, "Hex8"),
    "hexahedron20": ("hex", _HEX + _HEX_MID, "Hex20"),
    "hexahedron27": ("hex", _HEX + _HEX_MID + (
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)), "Hex27"),
}
_CELL_DIM = {"line": 1, "tri": 2, "quad": 2, "tet": 3, "hex": 3}
_N_CORNERS = {"line": 2, "tri": 3, "quad": 4, "tet": 4, "hex": 8}

# Elemento por omisión de cada celda (compatibilidad: antes sólo quad y triangle).
GMSH_TYPE_MAP = {cell: default for cell, (_, _, default) in _CELL_REFERENCE.items()
                 if default is not None}


def _match(points_from, points_to, what: str) -> list[int]:
    """Índices ``j`` tales que ``points_from[j] == points_to[k]`` para cada ``k``."""
    a = np.asarray(points_from, dtype=float)
    perm = []
    for p in np.asarray(points_to, dtype=float):
        hits = np.flatnonzero(np.all(np.abs(a - p) < 1e-9, axis=1))
        if len(hits) != 1:
            raise InvalidParameterError(what)
        perm.append(int(hits[0]))
    return perm


def _cell_choice(cell_dim, mesh_dim, tag, tag_to_name, default_spec, group_specs,
                 cell_default):
    """``(receta, grupo, nombre del elemento)`` de una celda de dimensión
    ``cell_dim`` con la etiqueta física ``tag``, o ``None`` si no es un
    elemento: una celda de dimensión menor que la malla es contorno, salvo
    que su grupo pida un elemento explícito; sin elemento en la receta, el de
    la celda (``GMSH_TYPE_MAP``), si lo tiene."""
    spec, group_name = default_spec, None
    if tag is not None and int(tag) in tag_to_name:
        group_name = tag_to_name[int(tag)]
        spec = group_specs.get(group_name, default_spec)
    if cell_dim < mesh_dim:
        gspec = group_specs.get(group_name, {})
        if not (gspec.get('element') and gspec.get('explicit_element', True)):
            return None
    name = spec.get('element') or cell_default
    if name is None:
        return None
    return spec, group_name, name


class GmshParser:
    """Lector de mallas generadas en Gmsh (.msh) utilizando meshio."""

    def __init__(self, filepath: str, where: str | None = None):
        self.filepath = filepath
        # Lugar del archivo en los mensajes (el lector del YAML pone 'mesh').
        self.where = where
        self.domain = Domain()
        self._perm_cache: dict = {}
        self.n_reoriented = 0

    def parse(self, default_spec: dict, group_specs: dict | None = None) -> Domain:
        """Lee el archivo de malla y retorna un objeto Domain poblado.

        Cada *Physical Group* puede llevar su propia receta de elemento; las
        celdas sin grupo con receta usan ``default_spec``. Una receta es un
        dict (ADR 0020, P7):

        ``element``
            Tipo registrado, o ``None`` para el que corresponde a la celda
            gmsh (``GMSH_TYPE_MAP``). Las celdas de dimensión menor que la de
            la malla sólo son elementos si su grupo nombra uno.
        ``kwargs``
            Argumentos del constructor que el elemento debe aceptar
            (``material`` ya resuelto, parámetros propios del elemento).
        ``optional``
            Argumentos que se pasan sólo si el constructor los acepta
            (``thickness``, ``quadrature``: ``Tri3`` no tiene cuadratura);
            un valor ``None`` no se pasa.
        ``where`` (opcional)
            Lugar de la receta en los mensajes (el lector del YAML pone
            ``mesh_physical_groups['Dominio']``); por omisión, ``grupo
            'Dominio'`` o ``malla``.

        Raises
        ------
        InvalidParameterError
            Con un problema por receta que falla (ADR 0049, punto 3): el
            primer elemento que no se puede construir detiene su receta, y el
            texto dice cuántos quedan sin construir; las demás recetas siguen.
            También si la malla no tiene celdas admitidas o elementos.
        """
        group_specs = group_specs or {}
        _log.info(f"Leyendo malla Gmsh desde: {self.filepath} ...")
        mesh = read_mesh_file(self.filepath, file_format="gmsh", where=self.where)

        unsupported = sorted({b.type for b in mesh.cells if b.type not in _CELL_REFERENCE
                              and b.type != "vertex"})
        if unsupported:
            _log.warning(f"  -> Celdas gmsh no admitidas, se ignoran: {unsupported}")
        dims = [_CELL_DIM[_CELL_REFERENCE[b.type][0]] for b in mesh.cells if b.type in _CELL_REFERENCE]
        if not dims:
            raise InvalidParameterError("la malla no tiene celdas admitidas "
                               f"({sorted(_CELL_REFERENCE)}).")
        mesh_dim = max(dims)

        # Grupos físicos: nodos y celdas (ids de nodo de cada una). Las celdas
        # de un grupo de contorno son los bordes o caras exactos sobre los que
        # se aplica una carga distribuida (ADR 0023).
        self.domain.physical_groups = {}
        self.domain.physical_group_cells = {}
        tag_to_name: dict[int, str] = {}
        physical = mesh.cell_data.get("gmsh:physical") if hasattr(mesh, "cell_data") else None
        if hasattr(mesh, "field_data") and physical is not None:
            tag_to_name = {int(data[0]): name for name, data in mesh.field_data.items()}
            for name in tag_to_name.values():
                self.domain.physical_groups[name] = set()
                self.domain.physical_group_cells[name] = []
            for i, block in enumerate(mesh.cells):
                for j, connectivity in enumerate(block.data):
                    tag = int(physical[i][j])
                    if tag in tag_to_name:
                        name = tag_to_name[tag]
                        self.domain.physical_group_cells[name].append(
                            tuple(int(k) + 1 for k in connectivity))
                        self.domain.physical_groups[name].update(int(k) + 1 for k in connectivity)
            for name in self.domain.physical_groups:
                self.domain.physical_groups[name] = sorted(self.domain.physical_groups[name])
        # Una receta para un grupo que la malla no tiene (también la receta
        # vacía) es un dato inválido: se ignoraría sin aviso (ADR 0049, paso
        # 6b-iii). El texto es el de todo grupo inexistente.
        # Lo mismo para la de un grupo que existe pero no tiene celdas (una
        # entidad en dos grupos físicos queda sólo en uno; revisión del diff
        # del paso 6b-iii-a, AB2).
        missing = [missing_group_problem(spec.get('where') or f"grupo {name!r}", name,
                                         self.domain.physical_groups)
                   if name not in self.domain.physical_groups else
                   empty_group_problem(spec.get('where') or f"grupo {name!r}", name, "celdas")
                   for name, spec in group_specs.items()
                   if not self.domain.physical_group_cells.get(name)]
        if missing:
            raise InvalidParameterError.from_problems(missing)

        # Cada nodo lleva las coordenadas de la dimensión de los elementos que
        # se construyen (``SPATIAL_DIM``; ADR 0049, D11), no la de las celdas:
        # unas líneas de Gmsh pueden ser marcos 3D. Una malla de elementos 2D
        # fuera del plano xy es un error: antes se descartaba su z y una placa
        # inclinada tenía el área proyectada (revisión del plan del paso
        # 6b-iii, B1).
        where = f"{self.where}: " if self.where else ""
        mesh_name = f"{where}la malla {os.path.basename(self.filepath)!r}"
        node_dim = self._node_dimension(mesh, mesh_dim, physical, tag_to_name,
                                        default_spec, group_specs, mesh_name)
        points = np.asarray(mesh.points, dtype=float)
        if node_dim is None:
            # Sin elementos que construir: la dimensión de la malla, y el
            # error que corresponde lo da el recorrido de las celdas
            # (revisión del diff del paso 6b-iii-b, AD5).
            node_dim = 3 if mesh_dim == 3 else 2
        elif node_dim == 2 and points.shape[1] > 2 and len(points):
            # Tolerancia de redondeo, relativa al tamaño de la malla.
            extent = float(np.ptp(points, axis=0).max())
            off = np.flatnonzero(np.abs(points[:, 2]) > 1e-9 * extent)
            if off.size:
                k = int(off[0])
                raise InvalidParameterError(
                    f"{mesh_name} no está en el plano xy: el nodo {k + 1} tiene z = "
                    f"{points[k, 2]:.6g} ({off.size} nodo(s) fuera del plano) y sus elementos "
                    f"son 2D, que viven en el plano xy. Si toda la malla está en un "
                    f"plano z = constante, trasládela a z = 0.")
        for i, pt in enumerate(points):
            self.domain.add_node(i + 1, [float(c) for c in pt[:node_dim]])
        _log.info(f"  -> Nodos importados: {len(self.domain.nodes)} (malla {mesh_dim}D)")

        # Por receta (un grupo con receta propia, o la de la malla): cuántas
        # celdas son elementos, cuántos se construyeron y el primer error. El
        # primer elemento que falla detiene su receta, no las demás (ADR 0049,
        # punto 3): un error de la receta no se repite por cada elemento.
        total: dict = {}
        built: dict = {}
        failed: dict = {}
        elem_id = 1
        for i, block in enumerate(mesh.cells):
            if block.type not in _CELL_REFERENCE:
                continue
            ref_cell, ref_coords, cell_default = _CELL_REFERENCE[block.type]
            cell_dim = _CELL_DIM[ref_cell]
            tags = physical[i] if physical is not None else None
            for j, connectivity in enumerate(block.data):
                choice = _cell_choice(cell_dim, mesh_dim, None if tags is None else tags[j],
                                      tag_to_name, default_spec, group_specs, cell_default)
                if choice is None:
                    continue
                spec, group_name, name = choice
                recipe = group_name if group_name in group_specs else None
                total[recipe] = total.get(recipe, 0) + 1
                if recipe in failed:
                    continue
                try:
                    element = self._element(spec, name, group_name, group_specs, block.type,
                                            ref_cell, ref_coords, connectivity, elem_id)
                except ModelInputError as error:
                    failed[recipe] = error
                    continue
                self.domain.add_element(element)
                built[recipe] = built.get(recipe, 0) + 1
                elem_id += 1
        if failed:
            # Un problema por receta fallida, con el lugar de la receta: el
            # del YAML si el lector lo puso ('where'), o el grupo.
            problems = []
            for recipe, error in failed.items():
                spec = default_spec if recipe is None else group_specs[recipe]
                where = spec.get('where') or ("malla" if recipe is None else f"grupo {recipe!r}")
                problems += located_problems(where, stopped_building(
                    error, total[recipe] - built.get(recipe, 0), total[recipe]))
            raise InvalidParameterError.from_problems(problems)

        if len(self.domain.elements) == 0:
            raise InvalidParameterError("no se importó ningún elemento. Revisa que tu malla "
                               "tenga superficies (2D) o volúmenes (3D).")
        if self.n_reoriented:
            _log.info(f"  -> {self.n_reoriented} elemento(s) reorientado(s) (jacobiano negativo en la malla).")
        _log.info(f"  -> Elementos importados: {len(self.domain.elements)}")
        return self.domain

    @staticmethod
    def _node_dimension(mesh, mesh_dim, physical, tag_to_name, default_spec,
                        group_specs, mesh_name: str) -> int | None:
        """Dimensión de las coordenadas de los nodos: la ``SPATIAL_DIM`` de
        los elementos que se construirán (las mismas recetas que el
        recorrido de las celdas), o ``None`` si no se construirá ninguno (lo
        dice después el recorrido). Elementos 2D y 3D en la misma malla son
        un error: un nodo tiene una sola dimensión."""
        from solidum.core.element import element_dimension
        found: dict[int, set] = {}
        for i, block in enumerate(mesh.cells):
            if block.type not in _CELL_REFERENCE:
                continue
            ref_cell, _, cell_default = _CELL_REFERENCE[block.type]
            tags = [None] if physical is None else np.unique(physical[i]).tolist()
            for tag in tags:
                choice = _cell_choice(_CELL_DIM[ref_cell], mesh_dim, tag, tag_to_name,
                                      default_spec, group_specs, cell_default)
                # Un nombre que no está registrado lo informa el recorrido.
                if choice is not None and ElementRegistry.has(choice[2]):
                    cls = ElementRegistry.get(choice[2])
                    found.setdefault(element_dimension(cls), set()).add(choice[2])
        if len(found) > 1:
            raise InvalidParameterError(
                f"{mesh_name} tendría elementos 2D ({', '.join(sorted(found[2]))}) y 3D "
                f"({', '.join(sorted(found[3]))}): los nodos de un modelo tienen una sola "
                f"dimensión.")
        return next(iter(found)) if found else None

    def _element(self, spec, name, group_name, group_specs, cell_type, ref_cell, ref_coords,
                 connectivity, elem_id):
        """Elemento de una celda con la receta ``spec``; los errores del dato
        (receta, celda, constructor) llevan la marca de entrada."""
        from solidum.core.element import TOTAL_LAGRANGIAN
        from solidum.core.parameters import accepted_arguments
        from solidum.utils.yaml_parser import recipe_element
        if spec.get('unresolved'):
            # Una referencia implícita que no existe, sólo si la receta se usa
            # (ADR 0049, paso 3b).
            raise InvalidParameterError(spec['unresolved'])
        if spec.get('kinematics') == TOTAL_LAGRANGIAN:
            # La celda por omisión, a su variante de Lagrangiano total (ADR
            # 0046 punto 1; la explícita ya viene traducida y sin variante ya
            # es error en la receta, spec Quad4TL Q14), con la regla única de
            # la receta (revisión del diff del paso 3b, I7).
            name, _, problem = recipe_element(name, TOTAL_LAGRANGIAN,
                                              mesh_level=group_name not in group_specs)
            if problem:
                raise InvalidParameterError(problem)
        cls = ElementRegistry.get(name)
        nodes = self._ordered_nodes(cls, name, cell_type, ref_cell, ref_coords, connectivity)
        accepted, var_kw = accepted_arguments(cls)
        kwargs = dict(spec.get('kwargs', {}))
        kwargs.update({k: v for k, v in spec.get('optional', {}).items()
                       if v is not None and (var_kw or k in accepted)})
        return ElementRegistry.create(name, element_id=elem_id, nodes=nodes, **kwargs)

    # ------------------------------------------------------------------
    def _permutations(self, cls, name, cell_type, ref_cell, ref_coords):
        """(permutación meshio → elemento, reflexión del elemento, celda de
        referencia del elemento o None) para la pareja (celda, elemento)."""
        key = (cell_type, cls)
        if key in self._perm_cache:
            return self._perm_cache[key]
        ref_nodes = getattr(cls, "REFERENCE_NODES", None)
        n_cls = len(ref_nodes) if ref_nodes is not None else getattr(cls, "N_NODES", None)
        if n_cls is not None and n_cls != len(ref_coords):
            raise InvalidParameterError(
                f"el elemento '{name}' tiene {n_cls} nodos y la celda gmsh '{cell_type}', "
                f"{len(ref_coords)}.")
        if ref_nodes is None:
            out = (list(range(len(ref_coords))), None, None)
        else:
            cls_cell = getattr(cls, "REFERENCE_CELL", None)
            what = (f"los nodos de referencia del elemento '{name}' (celda {cls_cell!r}) no "
                    f"corresponden a los de la celda gmsh '{cell_type}'.")
            if cls_cell is not None and cls_cell != ref_cell:
                raise InvalidParameterError(what)
            perm = _match(ref_coords, ref_nodes, what)
            flip = None
            if _CELL_DIM[ref_cell] >= 2:
                refl = np.array(ref_nodes, dtype=float)
                refl[:, [0, 1]] = refl[:, [1, 0]]
                flip = _match(ref_nodes, refl, what)
            out = (perm, flip, ref_cell)
        self._perm_cache[key] = out
        return out

    def _ordered_nodes(self, cls, name, cell_type, ref_cell, ref_coords, connectivity):
        perm, flip, cell = self._permutations(cls, name, cell_type, ref_cell, ref_coords)
        nodes = [self.domain.get_node(int(connectivity[k]) + 1) for k in perm]
        if flip is None or cell is None:
            return nodes
        det = _center_jacobian_det(cell, [n.coordinates for n in nodes[:_N_CORNERS[cell]]])
        if abs(det) <= 1e-14 * max(1.0, _scale(nodes)) ** _CELL_DIM[cell]:
            raise InvalidParameterError(f"Elemento '{name}' degenerado (jacobiano nulo) con los nodos "
                             f"{[n.id for n in nodes]}.")
        if det < 0.0:
            self.n_reoriented += 1
            nodes = [nodes[k] for k in flip]
        return nodes


def _scale(nodes) -> float:
    X = np.array([n.coordinates for n in nodes], dtype=float)
    return float(np.ptp(X, axis=0).max()) if len(X) else 1.0


def _center_jacobian_det(cell: str, corners) -> float:
    """Determinante del jacobiano de la geometría lineal de las esquinas en el
    centro de la celda (signo = orientación)."""
    X = np.array(corners, dtype=float)
    if cell in ("tri", "tet"):
        d = 2 if cell == "tri" else 3
        J = (X[1:d + 1, :d] - X[0, :d]).T
    else:
        d = 2 if cell == "quad" else 3
        R = np.array(_QUAD if cell == "quad" else _HEX)
        J = X[:, :d].T @ R / R.shape[0]
    return float(np.linalg.det(J))
