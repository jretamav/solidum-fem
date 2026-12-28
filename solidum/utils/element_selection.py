"""Selectores de elementos del YAML: los de la historia y las energías por zona
(ADR 0036, 0038) y los de las cargas de línea (ADR 0044).

Un selector es un diccionario con una de las claves ``id``, ``ids``, ``group``,
``where`` o ``interface``:

- ``id`` / ``ids``: los elementos de esos números;
- ``where``: los que tienen el centro donde se cumple la condición (expresión
  de ``x``, ``y``, ``z`` con comparaciones, ``and``, ``or``, ``not`` y ``near``);
- ``interface``: los elementos de la interfaz de ese nombre (ADR 0043 §7);
- ``group``: en la historia, los elementos con todos sus nodos en el grupo
  físico (:func:`select_elements`); en las cargas de línea, los que coinciden
  con una **celda** del grupo (:func:`select_by_cells`), como las tracciones
  (ADR 0023 §2).
"""
from __future__ import annotations

import numpy as np

from solidum.utils.node_selection import missing_group_problem


def pad3(c) -> list:
    """Coordenadas con tres componentes (las que faltan, cero), para
    representar (los archivos de salida, las figuras); nunca para evaluar
    una expresión del usuario, que usa las coordenadas que el punto tiene
    (``PointExpression``; ADR 0049, D15)."""
    c = [float(v) for v in c]
    return c + [0.0] * (3 - len(c))


def element_ids(value, ctx: str, *, many: bool) -> tuple[list, list]:
    """``(ids, problemas)`` de los ids de elemento de un selector: uno
    (``many`` falso) o una lista (``many``), con la regla única del id
    (:func:`~solidum.core.parameters.integer_id`)."""
    from solidum.core.parameters import integer_id
    if many and not isinstance(value, list):
        return [], [f"{ctx}: se esperaba una lista de ids de elemento (se recibió {value!r})."]
    if many and not value:
        # Un selector que no selecciona nada es un error del modelo, no una
        # carga que se aplica a ningún elemento en silencio.
        return [], [f"{ctx}: la lista de ids de elemento está vacía."]
    ids, problems = [], []
    for v in (value if many else [value]):
        ident, problem = integer_id(v)
        if problem:
            problems.append(f"{ctx}: el id de elemento {problem}.")
        else:
            ids.append(ident)
    return ids, problems


def select_elements(dom, sel: dict, ctx: str) -> tuple[list, list]:
    """``(elementos, problemas)`` de un selector ``id`` | ``ids`` | ``group``
    (todos sus nodos en el grupo físico) | ``where`` (condición sobre el
    centro) | ``interface`` (los elementos de la interfaz de ese nombre, ADR
    0043 §7); sin selector, todos. No lanza: quien lo usa acumula los
    problemas (la convención del resolutor de nodos,
    :mod:`solidum.utils.node_selection`)."""
    if "id" in sel or "ids" in sel:
        ids, problems = (element_ids(sel["id"], ctx, many=False) if "id" in sel
                         else element_ids(sel["ids"], ctx, many=True))
        if problems:
            return [], problems
    elif "interface" in sel:
        interfaces = getattr(dom, "interfaces", None) or {}
        if sel["interface"] not in interfaces:
            return [], [f"{ctx}: interfaz {sel['interface']!r} inexistente. Disponibles (bloque "
                        f"'interfaces'): {sorted(interfaces)}."]
        ids = list(interfaces[sel["interface"]])
    elif "group" in sel:
        groups = getattr(dom, "physical_groups", None) or {}
        if sel["group"] not in groups:
            return [], [missing_group_problem(ctx, sel["group"], groups)]
        inside = set(groups[sel["group"]])
        ids = [eid for eid, el in dom.elements.items()
               if all(nd.id in inside for nd in el.nodes)]
        if not ids:
            return [], [f"{ctx}: ningún elemento tiene todos sus nodos en el grupo "
                        f"{sel['group']!r}."]
    elif "where" in sel:
        ids, problems = _where(dom, sel["where"], ctx)
        if problems:
            return [], problems
    else:
        ids = list(dom.elements)
    missing = [i for i in ids if i not in dom.elements]
    if missing:
        return [], [f"{ctx}: elementos inexistentes {missing[:10]}."]
    return [dom.elements[i] for i in ids], []


def _where(dom, condition: str, ctx: str) -> tuple[list, list]:
    from solidum.utils.expressions import (ExpressionError, PointExpression, bounding_diagonal,
                                           near_function)
    near = near_function(bounding_diagonal(nd.coordinates for nd in dom.nodes.values()))
    # Una condición mal escrita o que no se puede evaluar es un problema de
    # la entrada, devuelto como los demás (revisión del diff del paso 5a, V5).
    # El centro de cada elemento, con las coordenadas de sus nodos: z en un
    # modelo 2D es un error (ADR 0049, D15).
    try:
        pred = PointExpression(condition, predicate=True, functions={"near": near})
        ids = [eid for eid, el in dom.elements.items()
               if pred(np.mean([nd.coordinates for nd in el.nodes], axis=0))]
    except ExpressionError as exc:
        return [], [f"{ctx}.where: {exc}"]
    if not ids:
        return [], [f"{ctx}: ningún elemento tiene el centro donde {condition!r}."]
    return ids, []


def select_by_cells(dom, group: str, accepts, ctx: str) -> tuple[list, list]:
    """``(elementos, problemas)``: los elementos que coinciden por sus nodos
    con una celda del grupo físico ``group`` y cumplen ``accepts(elemento)``
    (ADR 0044 §4). Problema si el grupo no existe, si ninguna celda coincide o
    si una coincide con dos elementos (se cargaría dos veces)."""
    cells = getattr(dom, "physical_group_cells", None) or {}
    if group not in cells:
        return [], [missing_group_problem(ctx, group, cells)]
    index: dict = {}
    for el in dom.elements.values():
        index.setdefault(frozenset(nd.id for nd in el.nodes), []).append(el)
    found, double, refused = [], 0, []
    for cell in cells[group]:
        hits = index.get(frozenset(cell), [])
        ok = [el for el in hits if accepts(el)]
        if len(ok) == 1:
            found.append(ok[0])
        elif ok:
            double += 1
        elif hits:
            refused.extend(hits)
    if refused:
        kinds = sorted({type(el).__name__ for el in refused})
        return [], [f"{ctx}: los elementos {[el.id for el in refused][:10]} "
                    f"({', '.join(kinds)}) del grupo {group!r} no admiten cargas de línea."]
    if double:
        return [], [f"{ctx}: {double} celda(s) del grupo {group!r} coinciden con dos "
                    "elementos de línea a la vez."]
    if not found:
        return [], [f"{ctx}: ninguna celda del grupo {group!r} es un elemento que admita "
                    "cargas de línea."]
    return found, []
