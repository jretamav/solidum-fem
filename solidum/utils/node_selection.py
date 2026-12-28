"""Selectores de nodos del archivo de entrada (ADR 0049, punto 8).

Un solo resolutor para los apoyos, las cargas puntuales y las masas de nudo,
en el nivel raíz y en las etapas. Cada tipo de selector tiene **su** regla, la
misma en todos los bloques que lo usan:

- **por id** (``node_id``): el nodo de ese número;
- **por coordenada** (``loc`` o el par ``coord``/``val``, con ``tol``): los
  nodos con grados de libertad, salvo los que crea Solidum (los de una barra
  embebida, ADR 0032), cuya coordenada en ese eje dista del valor menos que
  ``tol`` (absoluta; 1e-6 por omisión); ``loc`` toma el extremo del modelo en
  su eje (``x_min``, ``y_max``…);
- **por grupo** (``group_name``): los nodos del grupo, de la malla de Gmsh o
  de los ``groups`` de una malla por bloques.

No se unifican la coordenada con el ``near`` de las mallas por bloques ni con
el punto (``at``) de la historia: son selectores distintos (un plano frente a
un punto; una tolerancia absoluta declarada frente a una relativa a la caja
del modelo), y unificarlos cambiaría qué nodos se seleccionan en el borde de la
tolerancia.

Las funciones devuelven ``(resultado, problemas)`` y nunca lanzan: quien las
usa acumula los problemas de todo el archivo y los informa juntos.
"""
from __future__ import annotations

#: Extremos del modelo que admite ``loc``.
COORD_LOCS = ('x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max')
#: Claves de control de una entrada por coordenada (el resto son grados de
#: libertad).
COORD_KEYS = ('tol', 'coord', 'val', 'loc')
_AXES = {'x': 0, 'y': 1, 'z': 2}
#: Tolerancia por omisión de la selección por coordenada.
DEFAULT_TOL = 1e-6


def missing_group_problem(where: str, name, available) -> str:
    """Texto de un grupo que el modelo no tiene: uno solo para los nodos, las
    celdas de contorno y los elementos."""
    if not available:
        return (f"{where}: el modelo no tiene grupos (los dan los grupos físicos de una malla "
                f"de Gmsh o los 'groups' de una malla por bloques); no existe el grupo {name!r}.")
    return f"{where}: no existe el grupo {name!r}; los grupos del modelo son {sorted(available)}."


def empty_group_problem(where: str, name, what: str = "nodos") -> str:
    """Texto de un grupo que existe pero está vacío: lo que se le aplica no
    llegaría a ningún nodo o celda, sin aviso (revisión del diff del paso
    6b-iii-a del ADR 0049, AB2). La causa conocida es la de Gmsh: una entidad
    en dos grupos físicos queda en uno solo al leer la malla."""
    return (f"{where}: el grupo {name!r} no tiene {what} en la malla. En una malla de Gmsh, "
            f"una entidad que está en dos grupos físicos queda sólo en uno de ellos al "
            f"leerla: dé a cada entidad un solo grupo físico.")


def nodes_by_id(domain, node_id, where: str) -> tuple[list, list]:
    """El nodo ``node_id``."""
    node = domain.get_node(node_id)
    if node is None:
        return [], [f"{where}: no hay ningún nodo {node_id} en el modelo."]
    return [node], []


def nodes_by_coord(domain, spec: dict, where: str) -> tuple[list, list]:
    """Nodos que casan con una entrada por coordenada (``loc`` o
    ``coord``/``val``, con ``tol``). Un eje que los nodos no tienen (``z``
    en un modelo 2D) es un problema, no una coordenada que vale 0 (ADR 0049,
    D15: antes, ``loc: z_min`` en 2D seleccionaba todos los nodos)."""
    from solidum.utils.expressions import missing_axis_text
    generated = domain.generated_nodes
    nodes = [n for n in domain.nodes.values() if n.dofs and n.id not in generated]

    tol = float(spec.get('tol', DEFAULT_TOL))
    loc, coord = spec.get('loc'), spec.get('coord')
    if loc is not None:
        if loc not in COORD_LOCS:
            return [], [f"{where}: 'loc={loc}' no válido; use uno de {list(COORD_LOCS)}."]
        axis, declared = loc[0], f"'loc: {loc}'"
    elif coord is not None and 'val' in spec:
        if coord not in _AXES:
            return [], [f"{where}: 'coord={coord}' no válido; use x, y o z."]
        axis, declared = coord, f"'coord: {coord}'"
    else:
        return [], [f"{where}: cada entrada necesita 'loc' o el par 'coord'/'val'."]
    ax = _AXES[axis]
    if not nodes:
        return [], [f"{where}: ningún nodo casa con {spec}: el modelo no tiene nodos con "
                    f"grados de libertad."]
    d = min(len(n.coordinates) for n in nodes)
    if ax >= d:
        return [], [f"{where}: {declared} {missing_axis_text(axis, d)}."]
    vals = [float(n.coordinates[ax]) for n in nodes]
    target = (min(vals) if loc.endswith('min') else max(vals)) if loc is not None \
        else float(spec['val'])
    matched = [n for n, v in zip(nodes, vals) if abs(v - target) < tol]
    if not matched:
        return [], [f"{where}: ningún nodo casa con {spec}."]
    return matched, []


def nodes_by_group(domain, group_name, where: str) -> tuple[list, list]:
    """Nodos del grupo ``group_name``, en el orden del grupo."""
    groups = getattr(domain, 'physical_groups', None) or {}
    if group_name not in groups:
        return [], [missing_group_problem(where, group_name, groups)]
    if not groups[group_name]:
        return [], [empty_group_problem(where, group_name)]
    return [domain.get_node(nid) for nid in groups[group_name]], []


def nodes_by_point(domain, point, tol: float, where: str) -> tuple[list, list]:
    """Nodos a una distancia euclídea ≤ ``tol`` del punto ``point`` (el ``at``
    de las columnas de la historia), con todas sus coordenadas: el selector de
    un punto, distinto del de una coordenada (un plano)."""
    import numpy as np
    p = np.asarray(point, dtype=float)
    # El punto tiene tantas componentes como las coordenadas de los nodos
    # (ADR 0049, D11): antes, uno 2D en un modelo 3D casaba con todos los
    # nodos de una vertical, y uno 3D en un modelo 2D con ninguno.
    dims = sorted({len(n.coordinates) for n in domain.nodes.values()})
    if dims and len(p) not in dims:
        d = dims[-1]
        return [], [f"{where}: el punto {[float(v) for v in p]} tiene {len(p)} componentes y "
                    f"los nodos del modelo tienen {d}: debe tener {d} "
                    f"({'x, y, z' if d == 3 else 'x, y'})."]
    found = [n for n in domain.nodes.values()
             if len(n.coordinates) == len(p)
             and np.linalg.norm(np.asarray(n.coordinates, dtype=float) - p) <= tol]
    if not found:
        return [], [f"{where}: ningún nodo a distancia ≤ {tol:g} de {[float(v) for v in p]}."]
    return found, []


def split_id_problem(domain, node_id, where: str) -> str | None:
    """Referencia por id a un nodo duplicado por ``split`` (ADR 0043 §6): el
    id no dice de qué lado es. Un solo texto para los apoyos, las cargas, las
    masas y las restricciones multipunto."""
    copies = domain.split_copies(node_id)
    if copies is None:
        return None
    return (f"{where}: el nodo {node_id} se duplicó al separar una interfaz (nodos "
            f"{list(copies)} en la misma posición, uno por lado); una referencia por id no "
            f"dice a qué lado se aplica. Los grupos <nombre>_a y <nombre>_b de la interfaz "
            f"tienen los nodos de cada lado.")


def split_problem(domain, nodes: list, where: str, *, by_id: bool, additive: bool,
                  what: str) -> str | None:
    """Selección de nodos duplicados por ``split`` (ADR 0043 §6). Por id, un
    error para todo bloque: el id no dice de qué lado es. Por grupo o por
    coordenada, error sólo si quien la usa **suma** lo declarado en cada nodo
    (``additive``: cargas y masas), porque cada copia lo recibiría entero; un
    apoyo o una lectura de la salida valen en las dos copias."""
    if not getattr(domain, 'split_nodes', None):
        return None
    if by_id:
        return next((p for p in (split_id_problem(domain, n.id, where) for n in nodes) if p),
                    None)
    if not additive:
        return None
    chosen = {n.id for n in nodes}
    for original, ids in sorted(domain.split_nodes.items()):
        if len(chosen & set(ids)) > 1:
            return (f"{where}: selecciona {len(chosen & set(ids))} copias del nodo {original} "
                    f"(nodos {list(ids)}, duplicado al separar una interfaz) y cada una "
                    f"recibiría {what} entera. Los grupos <nombre>_a y <nombre>_b de la "
                    f"interfaz tienen los nodos de cada lado.")
    return None


def dof_targets(nodes: list, values: dict, where: str) -> tuple[list, list]:
    """Ternas ``(nodo, dof, valor)`` de una entrada, en el orden nodo a nodo
    y, en cada nodo, el de sus claves. Un problema por entrada, no por nodo
    (un grupo puede tener cientos)."""
    empty = [n.id for n in nodes if not n.dofs]
    if empty:
        if len(empty) == 1:
            return [], [f"{where}: el nodo {empty[0]} no tiene grados de libertad: ningún "
                        f"elemento lo usa."]
        return [], [f"{where}: {len(empty)} nodos no tienen grados de libertad (ningún "
                    f"elemento los usa): {empty[:10]}."]
    bad = [n for n in nodes if any(dof not in n.dofs for dof in values)]
    if bad:
        missing = sorted({d for n in bad for d in values if d not in n.dofs})
        names = ", ".join(repr(d) for d in missing)
        if len(bad) == 1:
            return [], [f"{where}: el nodo {bad[0].id} no tiene el grado de libertad {names} "
                        f"(tiene {sorted(bad[0].dofs)})."]
        return [], [f"{where}: {len(bad)} nodos no tienen el grado de libertad {names} (el "
                    f"nodo {bad[0].id} tiene {sorted(bad[0].dofs)})."]
    return [(n, dof, float(v)) for n in nodes for dof, v in values.items()], []


# ---------------------------------------------------------------------------
# Un grado de libertad, un valor impuesto (decisión D14 del ADR 0049)
# ---------------------------------------------------------------------------

def _value_text(value) -> str:
    """El valor con ``:g`` si basta para distinguirlo; si no, con todas sus
    cifras (``0.0100000001`` no sale como ``0.01``; revisión del diff del
    paso 6b-iii-a, AB4)."""
    short = f"{value:g}"
    return short if float(short) == float(value) else repr(float(value))


def _prescribed_twice_problem(place: str, where: str, items: list, corner: bool) -> str:
    """Texto de la entrada ``where`` que prescribe grados de libertad que
    ``place`` ya prescribió con otro valor: uno por par de entradas, no por
    nodo (un grupo puede tener cientos). ``corner``: las dos son selecciones
    (por coordenada o por grupo) que sólo comparten una parte de sus nodos
    (una esquina) y ninguna entrada por nodo los decide; el texto dice cómo
    hacerlo, sin recomendar un valor (revisión del diff del paso 6b-iii-a,
    AB5)."""
    node_id, dof, before, value = items[0]
    if len(items) == 1:
        text = (f"{where}: prescribe {dof} = {_value_text(value)} en el nodo {node_id}, que "
                f"{place} ya prescribe con {dof} = {_value_text(before)}. Un grado de libertad "
                f"no admite dos valores impuestos.")
    else:
        text = (f"{where}: prescribe en {len(items)} grados de libertad valores distintos de "
                f"los que les da {place} (el primero, {dof} del nodo {node_id}: "
                f"{_value_text(before)} y {_value_text(value)}). Un grado de libertad no admite "
                f"dos valores impuestos.")
    if corner:
        text += (f" En un nodo que comparten las dos selecciones (una esquina), una entrada "
                 f"de boundary_conditions_by_node decide el valor: "
                 f"{{node_id: {node_id}, {dof}: <valor>}}.")
    return text


def prescribed_value_decisions(given: dict, selected: dict) -> tuple[dict, list, list]:
    """Valor de cada grado de libertad de apoyo que dos entradas prescriben
    distinto, dentro de un análisis (decisión D14 del ADR 0049, con la esquina
    del 2026-12-26).

    ``given``: ``(nodo, dof) -> [(valor, lugar, por nodo)]`` en el orden de
    la lectura; ``selected``: ``lugar -> ids de los nodos`` de cada selección
    (por coordenada o por grupo). Dos selecciones que dan valores distintos a
    un nodo que comparten, la esquina de dos bordes, son un error salvo que
    una entrada por nodo lo decida; entonces queda su valor. Una entrada por
    nodo frente a una sola selección con otro valor (el empotrado más
    ``uy: 0.01`` en el mismo nodo) sigue siendo un error: no hay nada que
    decidir, sólo dos datos que se contradicen.

    Devuelve ``(decididos, problemas, notas)``: ``(nodo, dof) -> valor`` de la
    entrada por nodo, los textos de error y las líneas del registro."""
    clashes: dict = {}      # (lugar anterior, lugar, sin entrada por nodo) -> [(nodo, dof, antes, valor)]
    decided: dict = {}      # (nodo, dof) -> valor de la entrada por nodo
    chosen: dict = {}       # lugar de la entrada por nodo -> [(nodo, dof, valor, selecciones)]
    for (node_id, dof), entries in given.items():
        if len({value for value, _, _ in entries}) == 1:
            continue
        by_node = [(value, where) for value, where, by_id in entries if by_id]
        selections = [(value, where) for value, where, by_id in entries if not by_id]
        if (by_node and len({value for value, _ in by_node}) == 1
                and len({value for value, _ in selections}) > 1):
            value, where = by_node[0]
            decided[(node_id, dof)] = value
            chosen.setdefault(where, []).append((node_id, dof, value, selections))
            continue
        before, place, _ = entries[0]
        for value, where, _ in entries[1:]:
            if value != before:
                clashes.setdefault((place, where, not by_node), []).append(
                    (node_id, dof, before, value))
    problems = []
    for (place, where, unresolved), items in clashes.items():
        shared = {node_id for node_id, *_ in items}
        corner = (unresolved and place in selected and where in selected
                  and shared < selected[place] and shared < selected[where])
        problems.append(_prescribed_twice_problem(place, where, items, corner))
    notes = []
    for where, items in chosen.items():
        node_id, dof, value, selections = items[0]
        others = " y ".join(f"{place} da {_value_text(other)}" for other, place in selections)
        if len(items) == 1:
            notes.append(f"{where}: {dof} = {_value_text(value)} en el nodo {node_id}, "
                         f"donde {others}.")
        else:
            notes.append(f"{where}: decide {len(items)} grados de libertad que las selecciones "
                         f"prescriben distinto (el primero, {dof} = {_value_text(value)} en el "
                         f"nodo {node_id}, donde {others}).")
    return decided, problems, notes
