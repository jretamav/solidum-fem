"""Calidad de la malla (ADR 0037).

Medidas por elemento de los sólidos 2D y 3D (celdas ``tri``, ``quad``,
``tet`` y ``hex``, de primer y segundo orden):

- **razón de jacobianos**: ``max det J / min det J`` en los nodos del
  elemento (vértices y nodos intermedios), con la cinemática del propio
  elemento (``BATCH_KINEMATICS``). Vale 1 en un paralelogramo, un
  paralelepípedo o un símplex de lados rectos con los nodos intermedios en el
  centro; crece con la distorsión. Si ``det J ≤ 0`` en algún nodo, vale
  ``inf``;
- **invertido o degenerado**: ``det J ≤ 0`` en algún punto de integración
  (el criterio del cálculo, :func:`nonpositive_jacobian_ids`). Un elemento
  con ``det J ≤ 0`` sólo en un nodo y positivo en los puntos de integración
  (el de cuarto de punto de la punta de una grieta, singular a propósito) no
  lo es: se avisa aparte;
- **razón de aspecto**: arista más larga / más corta entre vértices;
- **ángulos** de los vértices (2D): el mínimo y el máximo de cada elemento.

:func:`log_mesh_quality` resume la malla en el registro y avisa de los
elementos fuera de los límites de :data:`LIMITS`, que son los límites de
aviso por omisión de la comprobación de forma de ANSYS. Es un diagnóstico: no
detiene el análisis (un jacobiano no positivo lo detiene el ensamblaje).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numba import njit, types

from solidum.core.point_quantity import FLUX, STRAIN, point_quantity
from solidum.logging import get_logger
from solidum.math.batch.signatures import F64_2, F64_3, KIN_SIG

_log = get_logger("mesh")

#: Límites de aviso.
LIMITS = {
    "jacobian_ratio": 30.0,
    "aspect_ratio": 20.0,
    "max_angle_tri": 165.0,
    "max_angle_quad": 155.0,
}

_CORNERS = {"tri": 3, "quad": 4, "tet": 4, "hex": 8}
_EDGES = {
    "tri": ((0, 1), (1, 2), (2, 0)),
    "quad": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "tet": ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    "hex": ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7)),
}

_DETJ_SIG = types.void(types.FunctionType(KIN_SIG), F64_3, F64_2, F64_2, F64_2)


@njit(_DETJ_SIG, cache=True)
def _detj_at_points(kin, X, pts, B, out):
    for e in range(X.shape[0]):
        for p in range(pts.shape[0]):
            out[e, p] = kin(pts[p], X[e], B)


@dataclass
class MeshQuality:
    """Medidas por elemento, alineadas con ``element_ids``.

    ``jacobian_ratio`` es ``nan`` en los elementos sin cinemática compilada;
    ``min_angle`` y ``max_angle`` (grados), ``nan`` en 3D. ``inverted``:
    ``det J ≤ 0`` en algún punto de integración."""
    element_ids: np.ndarray
    cells: np.ndarray
    jacobian_ratio: np.ndarray
    aspect_ratio: np.ndarray
    min_angle: np.ndarray
    max_angle: np.ndarray
    inverted: np.ndarray | None = None

    def __post_init__(self):
        if self.inverted is None:
            self.inverted = np.zeros(np.shape(self.element_ids), dtype=bool)

    @property
    def n_inverted(self) -> int:
        return int(np.sum(self.inverted))

    @property
    def singular_at_nodes(self) -> np.ndarray:
        """``det J ≤ 0`` en algún nodo pero positivo en los puntos de
        integración (p. ej. un elemento de cuarto de punto)."""
        return np.isinf(self.jacobian_ratio) & ~self.inverted

    def summary(self) -> str:
        n = self.element_ids.size
        if n == 0:
            return "Calidad de la malla: sin elementos sólidos que medir."
        lines = [f"Calidad de la malla ({n} elementos sólidos):"]
        jr = self.jacobian_ratio[np.isfinite(self.jacobian_ratio)]
        if jr.size:
            lines.append(f"  razón de jacobianos (máx/mín de det J en los nodos): máx {jr.max():.3g}, "
                         f"media {jr.mean():.3g} (aviso > {LIMITS['jacobian_ratio']:g})")
        lines.append(f"  razón de aspecto (arista mayor/menor): máx {self.aspect_ratio.max():.3g}, "
                     f"media {self.aspect_ratio.mean():.3g} (aviso > {LIMITS['aspect_ratio']:g})")
        if np.any(np.isfinite(self.min_angle)):
            lines.append(f"  ángulos de los vértices: mín {np.nanmin(self.min_angle):.1f}°, "
                         f"máx {np.nanmax(self.max_angle):.1f}° (aviso > "
                         f"{LIMITS['max_angle_tri']:g}° en triángulos, "
                         f"> {LIMITS['max_angle_quad']:g}° en cuadriláteros)")
        lines.append(f"  elementos invertidos o degenerados (det J ≤ 0 en un punto de "
                     f"integración): {self.n_inverted}")
        singular = int(np.sum(self.singular_at_nodes))
        if singular:
            lines.append(f"  elementos con det J ≤ 0 sólo en algún nodo: {singular}")
        return "\n".join(lines)

    def warnings(self) -> list[str]:
        out = []

        def report(mask, what, values, fmt):
            if np.any(mask):
                k = int(np.nanargmax(np.where(mask, values, -np.inf)))
                out.append(f"Malla: {int(mask.sum())} elemento(s) con {what} (el peor, el "
                           f"{int(self.element_ids[k])}: {fmt(values[k])}).")

        def listed(mask) -> str:
            ids = self.element_ids[mask]
            return ", ".join(map(str, ids[:10])) + (" ..." if ids.size > 10 else "")

        if np.any(self.inverted):
            out.append(f"Malla: {int(self.inverted.sum())} elemento(s) invertido(s) o "
                       f"degenerado(s) (det J ≤ 0 en algún punto de integración): "
                       f"{listed(self.inverted)}.")
        singular = self.singular_at_nodes
        if np.any(singular):
            out.append(f"Malla: {int(singular.sum())} elemento(s) con det J ≤ 0 en algún nodo "
                       f"pero positivo en los puntos de integración, como los de cuarto de "
                       f"punto de la punta de una grieta: {listed(singular)}.")
        jr = np.where(np.isinf(self.jacobian_ratio), np.nan, self.jacobian_ratio)
        with np.errstate(invalid="ignore"):
            report(jr > LIMITS["jacobian_ratio"], "razón de jacobianos > "
                   f"{LIMITS['jacobian_ratio']:g}", jr, lambda v: f"{v:.3g}")
            report(self.aspect_ratio > LIMITS["aspect_ratio"], "razón de aspecto > "
                   f"{LIMITS['aspect_ratio']:g}", self.aspect_ratio, lambda v: f"{v:.3g}")
            limit = np.where(self.cells == "tri", LIMITS["max_angle_tri"],
                             LIMITS["max_angle_quad"])
            report(self.max_angle > limit, "un ángulo mayor que el límite (165° en triángulos, "
                   "155° en cuadriláteros)", self.max_angle, lambda v: f"{v:.1f}°")
        return out


def _corner_angles(P: np.ndarray) -> np.ndarray:
    """Ángulos (grados) en los vértices de los polígonos ``P`` (N, k, 2)."""
    prev = np.roll(P, 1, axis=1) - P
    nxt = np.roll(P, -1, axis=1) - P
    cos = np.sum(prev * nxt, axis=2) / (np.linalg.norm(prev, axis=2)
                                         * np.linalg.norm(nxt, axis=2))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _detj_ratio(cls, X: np.ndarray) -> np.ndarray:
    kin = getattr(cls, "BATCH_KINEMATICS", None)
    q = point_quantity(cls)
    rows = q.dim if q.kind in (STRAIN, FLUX) else None
    if kin is None or rows is None:
        return np.full(X.shape[0], np.nan)
    pts = np.ascontiguousarray(cls.REFERENCE_NODES, dtype=np.float64)
    n_dof = X.shape[1] * len(cls.DOF_NAMES)
    B = np.zeros((int(rows), n_dof))
    detj = np.zeros((X.shape[0], pts.shape[0]))
    _detj_at_points(kin, np.ascontiguousarray(X), pts, B, detj)
    lo, hi = detj.min(axis=1), detj.max(axis=1)
    with np.errstate(divide="ignore"):
        return np.where(lo > 0.0, hi / np.where(lo > 0.0, lo, 1.0), np.inf)


def bad_jacobian_text(class_name: str, ids: list) -> str:
    """Texto único de un elemento con det J no positivo en la configuración
    de referencia: lo usan la lectura del modelo
    (:func:`reference_geometry_problems`) y la red del ensamblaje por lotes."""
    shown = ids[:10]
    more = "" if len(ids) <= 10 else f" (y {len(ids) - 10} más)"
    return (f"Jacobiano negativo o cero en {class_name} "
            f"id={shown if len(shown) > 1 else shown[0]}{more}. Revisa la conectividad "
            f"(orden de nodos) o la distorsión del elemento.")


def _measured_rows(cls) -> int | None:
    """Filas de ``B`` de la cinemática compilada de ``cls``, o ``None`` si
    la clase no tiene det J que medir (sin cinemática compilada o sin nodos
    de referencia)."""
    if getattr(cls, "BATCH_KINEMATICS", None) is None or cls.REFERENCE_NODES is None:
        return None
    q = point_quantity(cls)
    return int(q.dim) if q.kind in (STRAIN, FLUX) else None


def _reference_coordinates(els, d: int) -> np.ndarray:
    """Coordenadas de referencia ``(n_e, n_nodos, d)`` de los elementos
    ``els`` (de una misma clase), por el contrato del camino por lotes
    (``Element.batch_reference_coordinates``): la misma geometría que usa el
    cálculo (revisión del diff del paso 3b, I5). Si la clase no lo redefine,
    por la vía vectorizada equivalente (las coordenadas de los nodos; un nodo
    con menos de ``d`` se completa con ceros)."""
    from solidum.core.element import Element
    if type(els[0]).batch_reference_coordinates is not Element.batch_reference_coordinates:
        return np.array([el.batch_reference_coordinates(d) for el in els], dtype=np.float64)
    try:
        return np.array([[nd.coordinates[:d] for nd in el.nodes] for el in els],
                        dtype=np.float64)
    except ValueError:  # captura: lista irregular (un nodo con menos coordenadas); se rellena con ceros
        return np.array([el.batch_reference_coordinates(d) for el in els], dtype=np.float64)


def nonpositive_jacobian_ids(elements) -> dict:
    """``{clase: [ids]}`` de los elementos de ``elements`` con ``det J`` no
    positivo (o no finito) en algún punto de integración de su
    configuración de referencia, con su cinemática compilada
    (``BATCH_KINEMATICS``) y su cuadratura (``batch_quadrature``): el mismo
    criterio que aplica el ensamblaje por lotes (``not det J > 0`` tras la
    tolerancia relativa de ``JACOBIAN_RTOL``; ADR 0049, paso 3b). Los
    elementos sin cinemática compilada quedan fuera: su constructor
    comprueba su geometría (la longitud de barras y marcos)."""
    # Por clase y regla de cuadratura (``quadrature_key``; sin ella, por los
    # puntos de cada elemento): los puntos se piden a un elemento del grupo.
    measured: dict = {}
    groups: dict = {}
    for el in elements:
        cls = type(el)
        rows = measured.get(cls, False)
        if rows is False:
            rows = measured[cls] = _measured_rows(cls)
        if rows is None:
            continue
        key = getattr(el, "quadrature_key", None)
        if key is None:
            pts = el.batch_quadrature()[0]
            key = (pts.tobytes(), pts.shape)
        groups.setdefault((cls, key), []).append(el)
    bad: dict = {}
    for (cls, _), els in groups.items():
        pts = els[0].batch_quadrature()[0]
        X = _reference_coordinates(els, pts.shape[1])
        B = np.zeros((measured[cls], X.shape[1] * len(cls.DOF_NAMES)))
        detj = np.zeros((X.shape[0], pts.shape[0]))
        with np.errstate(all="ignore"):
            _detj_at_points(cls.BATCH_KINEMATICS, np.ascontiguousarray(X),
                            np.ascontiguousarray(pts), B, detj)
            wrong = ~np.all(detj > 0.0, axis=1)
        if np.any(wrong):
            bad.setdefault(cls, []).extend(int(els[k].id) for k in np.flatnonzero(wrong))
    return {cls: sorted(ids) for cls, ids in bad.items()}


def reference_geometry_problems(domain) -> list[str]:
    """Problemas de la geometría de referencia de ``domain``, al leer el
    modelo (ADR 0049, paso 3b): nodos con coordenadas no finitas y elementos
    con ``det J`` no positivo en sus puntos de integración. Todo nodo que
    crean el lector y los generadores pasa por ``Domain.add_node``, que ya
    rechaza las coordenadas no finitas: la primera comprobación es una red
    (para un nodo creado de otro modo, como el de un guion)."""
    return _reference_geometry(domain)[0]


def _reference_geometry(domain) -> tuple[list[str], dict]:
    """``(problemas, {clase: ids con det J ≤ 0})`` de :func:`reference_geometry_problems`."""
    problems = []
    bad_nodes = []
    values = np.fromiter(itertools.chain.from_iterable(
        nd.coordinates for nd in domain.nodes.values()), dtype=np.float64)
    if not np.all(np.isfinite(values)):
        bad_nodes = [nid for nid, nd in domain.nodes.items()
                     if not np.all(np.isfinite(np.asarray(nd.coordinates, dtype=np.float64)))]
    if bad_nodes:
        shown = ", ".join(map(str, bad_nodes[:10])) + (" ..." if len(bad_nodes) > 10 else "")
        problems.append(f"{len(bad_nodes)} nodo(s) con coordenadas que no son números "
                        f"finitos: {shown}.")
        return problems, {}
    inverted = nonpositive_jacobian_ids(domain.elements.values())
    for cls, ids in inverted.items():
        problems.append(bad_jacobian_text(cls.__name__, ids))
    return problems, inverted


def checked_reference_geometry(domain, log_quality: bool) -> list[str]:
    """:func:`reference_geometry_problems` y, si no hay ninguno y
    ``log_quality``, el resumen de calidad de la malla en el registro, con el
    det J ya calculado (no se calcula dos veces)."""
    problems, inverted = _reference_geometry(domain)
    if not problems and log_quality:
        log_mesh_quality(domain, inverted=inverted)
    return problems


def mesh_quality(domain, inverted: dict | None = None) -> MeshQuality:
    """Medidas de calidad de los sólidos 2D y 3D de ``domain``.
    ``inverted``: el resultado de :func:`nonpositive_jacobian_ids` si ya se
    calculó (la lectura del modelo lo calcula antes); si no, se calcula."""
    by_class: dict = {}
    for el in domain.elements.values():
        cell = getattr(el, "REFERENCE_CELL", None)
        if cell in _CORNERS and getattr(el, "REFERENCE_NODES", None) is not None:
            by_class.setdefault(type(el), []).append(el)
    parts = []
    for cls, els in by_class.items():
        cell = cls.REFERENCE_CELL
        d = 2 if cell in ("tri", "quad") else 3
        X = np.array([[list(nd.coordinates)[:d] for nd in el.nodes] for el in els],
                     dtype=np.float64)
        corners = X[:, :_CORNERS[cell]]
        lengths = np.stack([np.linalg.norm(corners[:, b] - corners[:, a], axis=1)
                            for a, b in _EDGES[cell]], axis=1)
        with np.errstate(divide="ignore"):
            aspect = lengths.max(axis=1) / lengths.min(axis=1)
        if cell in ("tri", "quad"):
            ang = _corner_angles(corners)
            amin, amax = ang.min(axis=1), ang.max(axis=1)
        else:
            amin = amax = np.full(len(els), np.nan)
        ids = np.array([el.id for el in els])
        found = nonpositive_jacobian_ids(els) if inverted is None else inverted
        bad = set(found.get(cls, ()))
        parts.append((ids, np.full(len(els), cell), _detj_ratio(cls, X), aspect, amin, amax,
                      np.array([int(i) in bad for i in ids], dtype=bool)))
    if not parts:
        empty = np.zeros(0)
        return MeshQuality(empty.astype(int), empty.astype(str), empty, empty, empty, empty,
                           empty.astype(bool))
    cols = [np.concatenate(c) for c in zip(*parts)]
    order = np.argsort(cols[0], kind="stable")
    return MeshQuality(*(c[order] for c in cols))


def log_mesh_quality(domain, inverted: dict | None = None) -> MeshQuality:
    """Calcula la calidad de la malla, la resume en el registro (INFO) y avisa
    (WARNING) de los elementos fuera de :data:`LIMITS`. ``inverted``, como en
    :func:`mesh_quality`."""
    q = mesh_quality(domain, inverted)
    if q.element_ids.size:
        for line in q.summary().splitlines():
            _log.info(line)
        for w in q.warnings():
            _log.warning(w)
    return q
