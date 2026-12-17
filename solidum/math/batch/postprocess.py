"""Post-proceso por lotes desde el dominio (ADR 0014 §9).

El exportador VTK y cualquier consumidor de ``compute_gauss_state`` sólo
ven el dominio, no el ``Assembler``. Cada familia deja en sus elementos
la referencia ``_batch_family`` al adoptar sus estados, así que desde el
dominio se puede recomponer qué elementos pertenecen a qué familia y
evaluar el post-proceso por arreglos (:meth:`Family.gauss_state`) en vez
de elemento a elemento. Los elementos sin familia (camino por elemento,
o dominio ensamblado con ``batch=False``) siguen usando su
``compute_gauss_state``: el resultado es el mismo, cambia el coste.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from solidum.math.batch.family import Family


def family_of(elem) -> Family | None:
    """Familia vigente del elemento, o ``None`` si se ensambla por elemento
    (o si el ensamblador que la creó ya la liberó)."""
    fam = getattr(elem, "_batch_family", None)
    if fam is None or not fam.adopted:
        return None
    return fam


def output_family_of(elem) -> Family | None:
    """Familia por cuyos arreglos se lee la **salida** del elemento, o
    ``None`` si se lee elemento a elemento: sin familia vigente, o con una
    cuya formulación no lee su salida por arreglos
    (``Family.reads_output_by_arrays``: la clase redefine un método de
    salida, ADR 0020, P8). Es el acceso único de los lectores de la salida
    (VTK, nube de puntos, historia, zonas de energía, energía del modelo,
    monitor de rango, :func:`gauss_states`); ninguno obtiene la familia de
    otra forma (prueba sintáctica). :func:`family_of` responde otra pregunta:
    qué familia evalúa el elemento."""
    fam = family_of(elem)
    if fam is None or not fam.reads_output_by_arrays:
        return None
    return fam


def group_by_family(elements) -> tuple[dict[Family, list[int]], list[int]]:
    """Separa ``elements`` (secuencia) en ``{familia: [posiciones]}`` y la
    lista de posiciones sin familia. Las posiciones se refieren a
    ``elements``; dentro de cada familia se conserva el orden."""
    return _group(elements, family_of)


def group_by_output_family(elements) -> tuple[dict[Family, list[int]], list[int]]:
    """:func:`group_by_family` con las familias por las que se lee la salida
    (:func:`output_family_of`): la que usan los lectores de la salida."""
    return _group(elements, output_family_of)


def _group(elements, of) -> tuple[dict[Family, list[int]], list[int]]:
    groups: dict[Family, list[int]] = {}
    loose: list[int] = []
    for pos, elem in enumerate(elements):
        fam = of(elem)
        if fam is None:
            loose.append(pos)
        else:
            groups.setdefault(fam, []).append(pos)
    return groups, loose


def _family_rows(fam: Family, members) -> np.ndarray:
    """Índice de fila en la familia de cada elemento de ``members``."""
    index = fam.member_index
    return np.array([index[id(e)] for e in members], dtype=np.int64)


class FamilyGroup(NamedTuple):
    """Los elementos de un plan que se leen por una familia: ``positions``
    (posiciones en la lista del plan), ``members`` (índices en la familia) y
    ``rows`` (filas de punto de esos miembros, en el mismo orden)."""
    family: Family
    positions: np.ndarray
    members: np.ndarray
    rows: np.ndarray


class OutputPlan:
    """Plan de lectura por familias de una lista fija de elementos: qué
    elementos se leen por cuál familia de salida (:func:`output_family_of`) y
    cuáles elemento a elemento.

    Auxiliar único de los lectores que guardan una selección (sondas de la
    historia, zonas de energía, energía del modelo, monitor de rango;
    revisión del arquitecto del plan del paso 3 del ADR 0046, hallazgo 10:
    había dos copias con reglas distintas). El plan se rehace solo cuando deja
    de valer: una familia liberada (el ensamblador rehace sus familias al
    cambiar ``batch``, ``parallel`` o la topología, sin cambiar
    ``topology_version``) o un elemento suelto que ganó familia (las familias
    se crean con el primer ensamblaje)."""

    def __init__(self, elements):
        self.elements = list(elements)
        self._groups: list[FamilyGroup] | None = None
        self._loose: list[int] = []

    def _valid(self) -> bool:
        if self._groups is None:
            return False
        if not all(g.family.adopted for g in self._groups):
            return False
        return all(output_family_of(self.elements[p]) is None for p in self._loose)

    def resolve(self) -> tuple[list[FamilyGroup], list[int]]:
        """``(grupos, sueltos)``: un :class:`FamilyGroup` por familia, en orden
        de primera aparición, y las posiciones de los elementos sueltos."""
        if not self._valid():
            groups, loose = group_by_output_family(self.elements)
            built = []
            for fam, positions in groups.items():
                members = _family_rows(fam, [self.elements[p] for p in positions])
                n_gp = fam.n_gp
                rows = (members[:, None] * n_gp + np.arange(n_gp)[None, :]).reshape(-1)
                built.append(FamilyGroup(fam, np.asarray(positions, dtype=np.int64),
                                         members, rows))
            self._groups, self._loose = built, loose
        return self._groups, self._loose


def gauss_states(domain, U: np.ndarray) -> dict[int, dict]:
    """``{elem_id: compute_gauss_state(U)}`` para todos los elementos del
    dominio que lo implementan, evaluando cada familia de una vez.

    Las entradas de los elementos en familia son vistas sobre los arreglos
    de la familia (no copias), con todas sus claves por punto (las de la
    plantilla TL incluidas: ``stress_zz``, ``pk2_stress``…); las de los
    elementos sueltos son lo que devuelve su ``compute_gauss_state``. Un
    elemento sin ese método (1D) no aparece en el resultado.
    """
    elements = list(domain.elements.values())
    groups, loose = group_by_output_family(elements)
    out: dict[int, dict] = {}
    for fam, positions in groups.items():
        members = [elements[p] for p in positions]
        rows = _family_rows(fam, members)
        gs = fam.gauss_state(U)
        pg = gs["points_global"]
        for r, elem in zip(rows, members):
            entry = {"points_natural": gs["points_natural"],
                     "points_global": None if pg is None else pg[r]}
            for key, value in gs.items():
                if key not in entry:
                    entry[key] = value[r]
            out[elem.id] = entry
    for p in loose:
        elem = elements[p]
        if hasattr(elem, "compute_gauss_state"):
            out[elem.id] = elem.compute_gauss_state(U)
    return out
