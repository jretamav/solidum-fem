"""Presión seguidora sobre las caras de los sólidos TL (ADR 0047; spec
``docs/specs/Quad4TL.md`` §12).

La presión ``p`` (fuerza por unidad de área actual, ``p > 0`` compresión,
Reglas §5) actúa sobre la cara **deformada**, con su normal y su área
actuales. Su vector nodal y su rigidez de carga ``K_L = −∂f/∂u`` (se suma a
la tangente, ``K_T = ∂(f_int − f_ext)/∂u``):

- 2D, borde de parámetro ``ξ`` recorrido como ``EDGE_NODES`` (antihorario),
  espesor ``t₀``, ``Q = [[0, 1], [−1, 0]]`` (tangente girada −90°):
  ``f_a = −t₀ ∫ p N_a Q x_,ξ dξ`` y ``K_L,ab = t₀ (∫ p N_a N_b,ξ dξ) Q``.
- 3D, cara de parámetros ``(s, r)`` antihoraria vista desde fuera como
  ``FACE_NODES``: ``f_a = −∫ p N_a (x_,s × x_,r) ds dr`` y
  ``K_L,ab = ∫ p N_a (N_b,r [x_,s]× − N_b,s [x_,r]×) ds dr``.

``x_,ξ`` se forma con coordenadas y desplazamientos relativos al primer nodo
de la cara, ``Σ N_a,ξ [(X_a − X_1) + (u_a − u_1)]`` (``Σ N_a,ξ = 0``): no
resta coordenadas grandes ni una traslación rígida grande. ``p`` se evalúa en
la posición de **referencia** de cada punto (Q1, decisión del usuario del
2026-12-18), una vez, al construir la carga; ``K_L`` no tiene término de
``∂p/∂x``.

Piezas:

- :class:`FollowerSurface`: los datos de un borde o una cara que da un
  elemento (``follower_surface_data``): nodos, ``N``, ``∂N``, pesos y espesor,
  construidos con lo que el elemento ya declara para las cargas muertas.
  :func:`supports_follower_pressure` decide qué elementos la admiten.
- :func:`follower_group_kernel`: la única función que calcula ``f`` y
  ``K_L``, vectorizada sobre las caras de un grupo; la usan el elemento
  (``compute_*_follower_pressure``) y la evaluación global, «misma función».
- :func:`evaluate_follower_pressure`: la única evaluación global, con el
  mapa de grados de libertad de su único proveedor, :func:`follower_dof_maps`
  (en caché por numeración); :func:`follower_forces` las junta con la matriz
  dispersa, y el ensamblador las usará con su patrón (paso 2).
- :func:`build_follower_load`: la carga (``FollowerLoad``) de una lista de
  ``(elemento, "edge" | "face", índice, p)``.
- :func:`follower_asymmetry`: el criterio estructural de simetría de ``K_L``
  (spec §12), sin tolerancia.

Las reglas de borde (Gauss de 3 puntos) y de cara (``2x2``, ``3x3``,
``tri_3``, ``tri_6``) integran exacto ``f`` y ``K_L`` con ``p`` constante
(grados ``2p − 1``, ``3p − 1`` por variable y ``3p − 2``); con una regla más
baja ``K_L`` deja de ser simétrica aunque la superficie sea cerrada.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from solidum.core.follower_load import (
    FollowerGroup,
    FollowerLayout,
    FollowerLoad,
    FollowerPressure,
)
from solidum.core.load_vector import is_follower_load
from solidum.math.distributed_loads import edge_rule, face_rule, field_values

#: Grados de libertad de traslación por dimensión, en el orden local de los nodos.
_DOFS = {2: ("ux", "uy"), 3: ("ux", "uy", "uz")}


# ---------------------------------------------------------------------------
# Datos de un borde o una cara
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FollowerSurface:
    """Datos de un borde 2D (``kind = "edge"``) o una cara 3D (``"face"``) de
    un elemento para la presión seguidora.

    - ``local_nodes``: nodos de la cara en el elemento (orden de
      ``EDGE_NODES``/``FACE_NODES``);
    - ``N`` ``(n_g, k)``, ``dN`` ``(n_g, m, k)`` (``m`` = 1 en un borde: la
      derivada respecto de ``ξ``; 2 en una cara: respecto de ``s`` y ``r``) y
      ``weights`` ``(n_g,)``: la regla de la cara (de sólo lectura,
      compartida entre caras del mismo tipo);
    - ``scale``: el espesor ``t₀`` en 2D, 1 en 3D;
    - ``rule``: clave de la regla, su contenido (``N``, ``∂N``, pesos y
      aristas); las caras con la misma clave forman un grupo de la carga;
    - ``edges``: aristas de la cara (índices de la cara, ``(inicio, [medio],
      fin)``, antihorarias); ``None`` en un borde.
    """

    kind: str
    local_nodes: tuple
    N: np.ndarray
    dN: np.ndarray
    weights: np.ndarray
    scale: float
    rule: tuple
    edges: tuple | None = None

    @property
    def dim(self) -> int:
        return 2 if self.kind == "edge" else 3


def _rule_key(kind: str, N, dN, w, edges) -> tuple:
    """Clave de la regla de un borde o una cara: su contenido (``N``, ``∂N``,
    pesos y aristas), no el nombre de sus funciones (revisión del diff del
    paso 1, hallazgo H1: dos funciones de fábrica con el mismo nombre
    juntaban caras de reglas distintas). Caras idénticas de clases distintas
    van al mismo grupo."""
    return (kind, int(N.shape[1]), N.tobytes(), dN.tobytes(), w.tobytes(), edges)


@lru_cache(maxsize=None)
def _edge_rule(n_nodes: int):
    N, dN, w = edge_rule(n_nodes)
    N, dN, w = (np.ascontiguousarray(N), np.ascontiguousarray(dN[:, None, :]),
                np.ascontiguousarray(w))
    for a in (N, dN, w):
        a.setflags(write=False)
    return N, dN, w, _rule_key("edge", N, dN, w, None)


#: Aristas de una cara por su número de nodos, con la numeración de las caras
#: de Solidum: vértices antihorarios y después los nodos medios (el medio
#: ``i`` entre los vértices ``i`` e ``i+1``; ``_N_tri6``, ``_N_quad8``,
#: ``_N_quad9``); el nodo central de la Quad9 no está en ninguna arista.
_FACE_EDGES = {
    3: ((0, 1), (1, 2), (2, 0)),
    4: ((0, 1), (1, 2), (2, 3), (3, 0)),
    6: ((0, 3, 1), (1, 4, 2), (2, 5, 0)),
    8: ((0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0)),
    9: ((0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0)),
}


def face_edges(n_nodes: int) -> tuple:
    """Aristas de una cara de ``n_nodes`` nodos (ver ``_FACE_EDGES``)."""
    try:
        return _FACE_EDGES[n_nodes]
    except KeyError:  # captura: búsqueda en la tabla de aristas; relanza un error de clase C
        raise ValueError(f"Cara de {n_nodes} nodos sin aristas declaradas para la presión "  # clase C: error de programación de un elemento: declara una cara con un número de nodos sin aristas
                         f"seguidora (se admiten {sorted(_FACE_EDGES)}).") from None


def _parametric_positions(n_fn, n_nodes: int) -> dict:
    """Posición paramétrica ``(s, r)`` de cada nodo de la cara: el punto
    candidato (vértices, puntos medios y centro del triángulo o del cuadrado
    de referencia) donde su función vale 1 y las demás 0."""
    if n_nodes in (3, 6):
        candidates = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]
    else:
        candidates = [(a, b) for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)]
    positions = {}
    for c in candidates:
        N = np.asarray(n_fn(*c), dtype=np.float64).reshape(-1)
        a = int(np.argmax(N))
        if abs(N[a] - 1.0) < 1e-12 and np.abs(np.delete(N, a)).max(initial=0.0) < 1e-12:
            positions[a] = np.array(c)
    return positions


@lru_cache(maxsize=None)
def _checked_face_edges(n_fn, n_nodes: int) -> tuple:
    """Las aristas de ``_FACE_EDGES`` para una cara de ``n_nodes`` nodos,
    comprobadas una vez contra sus funciones de forma (revisión del diff del
    paso 1, hallazgo H6): vértices antihorarios en ``(s, r)``, cada arista un
    lado de la celda de referencia con su nodo medio en el punto medio y
    ningún otro nodo sobre el contorno. Una cara N+1 con otra numeración
    daría al criterio de simetría aristas equivocadas: es un error."""
    edges = face_edges(n_nodes)
    pos = _parametric_positions(n_fn, n_nodes)
    corners = [e[0] for e in edges]
    ok = len(pos) == n_nodes and corners == list(range(len(edges)))
    if ok:
        on_edge = set()
        for i, e in enumerate(edges):
            a, b = e[0], e[-1]
            ok &= b == corners[(i + 1) % len(corners)]
            if n_nodes not in (3, 6):
                ok &= int(np.count_nonzero(pos[b] != pos[a])) == 1
            if len(e) == 3:
                ok &= bool(np.all(pos[e[1]] == 0.5 * (pos[a] + pos[b])))
            on_edge.update(e)
        P = np.array([pos[c] for c in corners])
        area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
        ok &= bool(area > 0.0)
        for a, (s, r) in pos.items():
            boundary = (s == 0.0 or r == 0.0 or s + r == 1.0) if n_nodes in (3, 6) \
                else (abs(s) == 1.0 or abs(r) == 1.0)
            ok &= a in on_edge or not boundary
    if not ok:
        name = getattr(n_fn, "__qualname__", repr(n_fn))
        raise ValueError(  # clase C: error de programación de un elemento: sus funciones de forma de cara no siguen la numeración de Solidum
            f"Las funciones de forma de la cara de {n_nodes} nodos ({name}) no siguen la "
            f"numeración de las caras de Solidum (vértices antihorarios y después los nodos "
            f"medios, el medio i entre los vértices i e i+1): el criterio de simetría de la "
            f"presión seguidora recibiría aristas equivocadas.")
    return edges


def edge_surface(local_nodes, thickness: float) -> FollowerSurface:
    """Borde 2D de nodos ``local_nodes`` (2 ó 3, en el orden ``(inicio,
    [medio], fin)`` de ``EDGE_NODES``), con la regla de las cargas de borde."""
    local = tuple(int(i) for i in local_nodes)
    N, dN, w, key = _edge_rule(len(local))
    return FollowerSurface("edge", local, N, dN, w, float(thickness), key)


def face_surface(local_nodes, n_fn, dn_fn, quadrature: str) -> FollowerSurface:
    """Cara 3D de nodos ``local_nodes`` (orden de ``FACE_NODES``), con las
    funciones de forma de la cara y la regla de sus cargas muertas
    (``_FACE_N_FN``, ``_FACE_DN_FN``, ``_FACE_QUADRATURE``; :func:`~solidum.
    math.distributed_loads.face_rule`)."""
    local = tuple(int(i) for i in local_nodes)
    N, dN, w = face_rule(n_fn, dn_fn, str(quadrature))
    if N.shape[1] != len(local):
        raise ValueError(f"Cara de {len(local)} nodos con funciones de forma de "  # clase C: error de programación de un elemento: funciones de forma de cara de otro número de nodos
                         f"{N.shape[1]}.")
    edges = _checked_face_edges(n_fn, len(local))
    return FollowerSurface("face", local, N, dN, w, 1.0, _rule_key("face", N, dN, w, edges),
                           edges)


def supports_follower_pressure(element) -> bool:
    """¿Admite ``element`` (instancia o clase) la presión seguidora? Sí si
    ofrece los datos de sus caras (``follower_surface_data``): los sólidos TL.
    Única función que lo decide (ADR 0047, punto 2): la usan el YAML, el API y
    los barridos."""
    return callable(getattr(element, "follower_surface_data", None))


def pressure_values(p, points) -> np.ndarray:
    """Presión ``(n_g,)`` en los puntos ``points`` ``(n_g, d)`` de la
    referencia: ``p`` constante o campo ``p(X)`` de la posición de referencia
    (Q1)."""
    return field_values(p, points, 1, "de presión").reshape(-1).copy()


# ---------------------------------------------------------------------------
# f y K_L: la única función
# ---------------------------------------------------------------------------

def _skew(v: np.ndarray) -> np.ndarray:
    """``[v]×`` de los vectores ``v`` ``(..., 3)``: ``[v]×·w = v × w``."""
    S = np.zeros(v.shape + (3,))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


def follower_group_kernel(dX, u, N, dN, wp, stiffness: bool = True):
    """``f`` y ``K_L`` de las ``F`` caras de un grupo (spec §12).

    Parameters
    ----------
    dX : (F, k, d)
        Coordenadas de referencia de los nodos de cada cara relativas a su
        primer nodo.
    u : (F, k, d)
        Desplazamientos totales de esos nodos.
    N, dN : (n_g, k), (n_g, m, k)
        Funciones de forma de la cara y sus derivadas en los puntos de la
        regla (``m = 1`` en 2D, ``2`` en 3D).
    wp : (F, n_g)
        ``espesor·peso·p`` en cada punto.
    stiffness : bool
        Calcular también ``K_L``.

    Returns
    -------
    f : (F, k·d)
        Fuerzas nodales en el orden ``[x_1, y_1, (z_1), x_2, ...]``.
    K : (F, k·d, k·d) or None
        Rigidez de carga ``K_L = −∂f/∂u``, no simétrica en general.
    """
    dX = np.asarray(dX, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    n_f, k, d = dX.shape
    x = dX + (u - u[:, :1, :])
    B = np.asarray(wp, dtype=np.float64)[:, :, None] * N[None, :, :]       # (F, g, k)
    if d == 2:
        g = np.einsum("gk,fkd->fgd", dN[:, 0, :], x)                         # x_,ξ
        Qg = np.stack([g[..., 1], -g[..., 0]], axis=-1)                      # Q·x_,ξ
        f = -np.einsum("fga,fgd->fad", B, Qg)
        if not stiffness:
            return f.reshape(n_f, k * d), None
        A = np.einsum("fga,gb->fab", B, dN[:, 0, :])                        # ∫ p N_a N_b,ξ
        K = np.zeros((n_f, k, 2, k, 2))
        K[:, :, 0, :, 1] = A
        K[:, :, 1, :, 0] = -A
        return f.reshape(n_f, k * d), K.reshape(n_f, k * d, k * d)
    xs = np.einsum("gk,fkd->fgd", dN[:, 0, :], x)
    xr = np.einsum("gk,fkd->fgd", dN[:, 1, :], x)
    f = -np.einsum("fga,fgd->fad", B, np.cross(xs, xr))
    if not stiffness:
        return f.reshape(n_f, k * d), None
    K = (np.einsum("fga,gb,fgij->faibj", B, dN[:, 1, :], _skew(xs), optimize=True)
         - np.einsum("fga,gb,fgij->faibj", B, dN[:, 0, :], _skew(xr), optimize=True))
    return f.reshape(n_f, k * d), K.reshape(n_f, k * d, k * d)


def element_follower_pressure(element, surface: FollowerSurface, p, u_e):
    """``(f, K_L)`` de la presión ``p`` (constante o campo ``p(X)`` de la
    referencia) sobre ``surface`` de ``element``, en sus grados de libertad
    locales ``(n_nodos·d,)`` y ``(n_nodos·d, n_nodos·d)``; ``u_e``: sus
    desplazamientos totales. Calcula con :func:`follower_group_kernel`."""
    d = surface.dim
    local = list(surface.local_nodes)
    n = len(element.nodes)
    X = np.asarray(element.get_coordinate_matrix(ndim=d), dtype=np.float64)[local]
    u = np.asarray(u_e, dtype=np.float64).reshape(n, d)[local]
    wp = surface.scale * surface.weights * pressure_values(p, surface.N @ X)
    f_s, K_s = follower_group_kernel((X - X[:1])[None], u[None], surface.N, surface.dN,
                                     wp[None])
    idx = (d * np.asarray(local)[:, None] + np.arange(d)).reshape(-1)
    f = np.zeros(n * d)
    K = np.zeros((n * d, n * d))
    f[idx] = f_s[0]
    K[np.ix_(idx, idx)] = K_s[0]
    return f, K


# ---------------------------------------------------------------------------
# La carga y su evaluación global
# ---------------------------------------------------------------------------

def build_follower_load(domain, entries) -> FollowerLoad:
    """Carga (``FollowerLoad``, parte fija nula) de la presión seguidora
    ``entries``: ``(elemento, "edge" | "face", índice, p)`` con ``p``
    constante o campo ``p(X)`` de la posición de referencia. Dos entradas
    sobre la misma cara suman su presión."""
    if domain.total_dofs == 0:
        domain.generate_equation_numbers()
    groups = {}
    for element, kind, index, p in entries:
        surface = element.follower_surface_data(kind, index)
        d = surface.dim
        local = list(surface.local_nodes)
        X = np.asarray(element.get_coordinate_matrix(ndim=d), dtype=np.float64)[local]
        values = pressure_values(p, surface.N @ X)
        acc = groups.setdefault(surface.rule, {"surface": surface, "rows": {}, "data": []})
        key = (int(element.id), int(index))
        row = acc["rows"].get(key)
        if row is not None:
            acc["data"][row]["p"] = acc["data"][row]["p"] + values
            continue
        acc["rows"][key] = len(acc["data"])
        acc["data"].append(dict(element=int(element.id), side=int(index), local=local,
                                nodes=[int(element.nodes[i].id) for i in local], X=X,
                                scale=surface.scale, p=values))
    if not groups:
        raise ValueError("build_follower_load: sin bordes ni caras; una carga sin presión "  # clase C: mal uso del API: una carga sin presión seguidora es un vector (el YAML sólo la construye con presiones seguidoras)
                         "seguidora es un vector de cargas, no una FollowerLoad.")
    built, p_values = [], []
    for rule, acc in groups.items():
        s, data = acc["surface"], acc["data"]
        built.append(FollowerGroup(
            rule, s.kind, [r["element"] for r in data], [r["side"] for r in data],
            [r["local"] for r in data], [r["nodes"] for r in data],
            np.array([r["X"] for r in data]), s.N, s.dN, s.weights,
            [r["scale"] for r in data], s.edges))
        p_values.append(np.array([r["p"] for r in data]))
    pressure = FollowerPressure(FollowerLayout(built), p_values)
    return FollowerLoad(np.zeros(domain.total_dofs), pressure)


def _numbering_key(domain) -> tuple:
    """Clave de la numeración de ``domain`` (la del ensamblador,
    ``Assembler._current_topology_key``, sin sus opciones): cambia al añadir o
    sustituir elementos y al renumerar."""
    return (getattr(domain, "topology_version", None), domain.total_dofs,
            len(domain.elements), len(domain.nodes))


def follower_dof_maps(layout: FollowerLayout, domain) -> tuple:
    """Grados de libertad globales ``(F, k, d)`` de los nodos de las caras de
    cada grupo, con la numeración vigente de ``domain``. Único proveedor del
    mapa (revisión del diff del paso 1, hallazgo H2), en caché en la
    disposición por dominio y numeración: reunirlo en Python cuesta más que
    evaluar la presión (14.7 ms con 10⁴ caras, *medido* por el arquitecto)."""
    key = _numbering_key(domain)
    hit = layout._dof_cache.get(domain)
    if hit is not None and hit[0] == key:
        return hit[1]
    # Con cada numeración nueva, la carga debe seguir describiendo el modelo:
    # aquí la ven todos los consumidores, también los que no ensamblan K_L
    # (f(0) del lineal, la calibración, el equilibrio de una etapa; revisión
    # del diff del paso 2a, B7).
    _check_layout_in_model(layout, domain)
    maps = []
    for group in layout.groups:
        names = _DOFS[group.dim]
        try:
            dofs = np.array([[[domain.nodes[int(nid)].dofs[c] for c in names] for nid in row]
                             for row in group.node_ids], dtype=np.int64)
        except KeyError as exc:  # captura: búsqueda de nodos y grados de libertad; relanza un error de clase C
            raise ValueError(f"Presión seguidora sobre un nodo o grado de libertad que el "  # clase C: mal uso del API: carga construida antes de sustituir elementos o nodos (sólo desde un guion)
                             f"modelo ya no tiene ({exc}): ¿se sustituyeron elementos o nodos "
                             f"después de construir la carga?") from None
        dofs.setflags(write=False)
        maps.append(dofs)
    maps = tuple(maps)
    layout._dof_cache[domain] = (key, maps)
    return maps


_STALE_LOAD = ("Presión seguidora: carga construida para otro estado del modelo ({}); "
               "constrúyala de nuevo con el modelo actual.")


def _check_layout_in_model(layout: FollowerLayout, domain) -> None:
    """Cada cara de ``layout`` es de un elemento que sigue en ``domain`` con
    los mismos nodos y admite la presión seguidora (revisión del plan del paso
    2, P6)."""
    elements = domain.elements
    for group in layout.groups:
        for eid, local, nodes in zip(group.element_ids, group.local_nodes, group.node_ids):
            el = elements.get(int(eid))
            ok = (el is not None and supports_follower_pressure(el)
                  and [el.nodes[int(i)].id for i in local] == [int(n) for n in nodes])
            if not ok:
                raise ValueError(_STALE_LOAD.format(  # clase C: mal uso del API: carga construida antes de cambiar el modelo (sólo desde un guion)
                    f"el elemento {int(eid)} ya no está, cambió de nodos o no admite la presión "
                    f"seguidora"))


def check_follower_ndof(F: FollowerLoad, ndof: int) -> None:
    """La carga ``F`` tiene el número de grados de libertad del estado."""
    if F.ndof != int(ndof):
        raise ValueError(_STALE_LOAD.format(  # clase C: mal uso del API: carga construida antes de cambiar el modelo (sólo desde un guion)
            f"la carga tiene {F.ndof} grados de libertad y el estado {int(ndof)}"))


def evaluate_follower_pressure(pressure: FollowerPressure, U, dof_maps, *,
                               stiffness: bool = False):
    """La única evaluación global de la presión seguidora (coeficiente 1) en
    el estado ``U`` (revisión del diff del paso 1, hallazgo H2): ``f(U)``
    ``(ndof,)`` y, con ``stiffness``, los bloques de ``K_L(U)`` de los grupos
    con presión, ``[(j, gdl (F, m), K (F, m, m))]`` (``j``: el grupo en la
    disposición), para que quien llama los disperse en su patrón.
    ``dof_maps``: el de :func:`follower_dof_maps`."""
    U = np.asarray(U, dtype=np.float64).reshape(-1)
    f = np.zeros(U.size)
    blocks = []
    for j, (group, p, dofs) in enumerate(zip(pressure.layout.groups, pressure.p, dof_maps)):
        if not np.any(p):
            continue
        wp = group.scale[:, None] * group.weights[None, :] * p
        f_g, K_g = follower_group_kernel(group.dX, U[dofs], group.N, group.dN, wp, stiffness)
        flat = dofs.reshape(group.n_rows, -1)
        np.add.at(f, flat, f_g)
        if stiffness:
            blocks.append((j, flat, K_g))
    return (f, blocks) if stiffness else f


def evaluate_load(F, U, domain):
    """La carga ``F`` en el estado ``U``: ``F`` tal cual (el mismo objeto) si
    no tiene parte seguidora; si la tiene (``FollowerLoad``), ``F.fixed +
    f(U)`` con las cargas equivalentes de la parte fija. Es la evaluación de
    un análisis en que la presión **sigue** a la cara; quien decide el estado
    según el análisis es :func:`solidum.math.solvers._shared.applied_load`."""
    if is_follower_load(F):
        return F.evaluate(U, domain)
    return F


def follower_forces(pressure: FollowerPressure, U, domain, *, stiffness: bool = False):
    """``f(U)`` ``(ndof,)`` de la presión seguidora (coeficiente 1) en el
    estado ``U``; con ``stiffness``, también ``K_L(U)`` como matriz dispersa
    ``(ndof, ndof)``. Con :func:`follower_dof_maps` y
    :func:`evaluate_follower_pressure`, la misma evaluación que hará el
    ensamblador sobre su patrón (ADR 0047, punto 3)."""
    maps = follower_dof_maps(pressure.layout, domain)
    if not stiffness:
        return evaluate_follower_pressure(pressure, U, maps)
    f, blocks = evaluate_follower_pressure(pressure, U, maps, stiffness=True)
    import scipy.sparse as sp
    n = f.size
    if not blocks:
        return f, sp.csr_matrix((n, n))
    rows = np.concatenate([np.repeat(flat, flat.shape[1], axis=1).reshape(-1)
                           for _, flat, _ in blocks])
    cols = np.concatenate([np.tile(flat, (1, flat.shape[1])).reshape(-1)
                           for _, flat, _ in blocks])
    vals = np.concatenate([K.reshape(-1) for _, _, K in blocks])
    return f, sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


# ---------------------------------------------------------------------------
# Criterio estructural de simetría (spec §12)
# ---------------------------------------------------------------------------

def follower_asymmetry(pressure: FollowerPressure, prescribed) -> str | None:
    """``None`` si la rigidez de carga de este término, reducida a los grados
    de libertad libres, es simétrica según el criterio estructural de la spec
    §12; si no, la causa.

    Se aplica a cada término de carga con factor propio, ya combinado
    (``F_c`` entero y ``F`` entero; un coeficiente no nulo no cambia el
    veredicto), sin tolerancia:

    - ``p`` constante en cada borde o cara cargado (comparación exacta);
    - 2D: en cada nodo de la curva cargada, la suma orientada de ``p·t₀``
      (bordes que llegan menos los que salen) es cero, o el nodo tiene menos
      de dos grados de libertad libres;
    - 3D: en cada arista de las caras cargadas cuya suma orientada de ``p`` no
      es cero, con ``D`` las direcciones en que algún nodo de la arista está
      libre: ``|D| ≤ 1``, simétrica; ``|D| = 2``, sólo si la coordenada de
      referencia en la dirección que falta y su valor impuesto son idénticos
      en todos los nodos de la arista (un plano de simetría, también
      trasladado); ``|D| = 3``, no simétrica.

    Las sumas se hacen con ``math.fsum`` (exactas antes de redondear). Las
    restricciones multipunto y los apoyos en ejes no globales los resuelve
    quien llama (no simétrica, lado seguro).

    Parameters
    ----------
    pressure : FollowerPressure
        La parte seguidora del término.
    prescribed : Mapping[int, Mapping[int, Hashable]]
        Por id de nodo, sus direcciones prescritas (0 = x, 1 = y, 2 = z) con
        una clave de su valor impuesto (valor y función de carga): dos nodos
        con la misma clave tienen el mismo desplazamiento impuesto en todo
        instante. Una dirección ausente está libre.
    """
    loads_2d = {}
    edges_3d = {}
    for group, p in zip(pressure.layout.groups, pressure.p):
        where = "el borde" if group.kind == "edge" else "la cara"
        for r in range(group.n_rows):
            values = p[r]
            if not np.any(values):
                continue
            p0 = float(values[0])
            if np.any(values != p0):
                return (f"presión seguidora no uniforme en {where} {int(group.sides[r])} del "
                        f"elemento {int(group.element_ids[r])}")
            ids = group.node_ids[r]
            if group.kind == "edge":
                v = p0 * float(group.scale[r])
                loads_2d.setdefault(int(ids[-1]), []).append(v)      # llega
                loads_2d.setdefault(int(ids[0]), []).append(-v)      # sale
                continue
            for edge in group.edges:
                e_ids = ids[list(edge)]
                a, b = int(e_ids[0]), int(e_ids[-1])
                key = tuple(sorted(int(i) for i in e_ids))
                entry = edges_3d.get(key)
                if entry is None:
                    entry = edges_3d[key] = ([], e_ids, group.X[r, list(edge)])
                entry[0].append(p0 if a < b else -p0)
    for node, values in loads_2d.items():
        if math.fsum(values) != 0.0 and 2 - len(_prescribed_of(prescribed, node, 2)) >= 2:
            return (f"presión seguidora sobre una curva que no se cierra en el nodo {node}, "
                    f"libre en sus dos direcciones")
    for key, (values, ids, X) in edges_3d.items():
        if math.fsum(values) == 0.0:
            continue
        fixed = [_prescribed_of(prescribed, int(n), 3) for n in ids]
        free = {k for k in range(3) for fx in fixed if k not in fx}
        if len(free) <= 1:
            continue
        if len(free) == 2:
            k = ({0, 1, 2} - free).pop()
            if np.all(X[:, k] == X[0, k]) and len({fx[k] for fx in fixed}) == 1:
                continue
        return (f"presión seguidora sobre una superficie que no se cierra en la arista de "
                f"los nodos {list(key)}")
    return None


def follower_term_asymmetry(pressure: FollowerPressure, domain, constraint_set,
                            g_start=None) -> str | None:
    """Veredicto del criterio (:func:`follower_asymmetry`) para un término de
    carga con las restricciones vigentes del modelo: ``None`` si su rigidez
    de carga reducida es simétrica; si no, la causa.

    Construye ``prescribed`` sólo para los nodos de las caras cargadas: por
    dirección con Dirichlet declarado, la clave ``(g₀, g)``, porque en una
    etapa estática todo valor impuesto recorre ``g₀ + λ·(g − g₀)`` con el
    mismo λ (``g_start``: los valores impuestos al empezar la etapa, ``None``
    si son nulos). Un grado de libertad de una cara cargada que es esclavo de
    una restricción con maestros (también un apoyo en ejes girados, que en
    Solidum es una restricción lineal) hace el término no simétrico, del lado
    seguro (ADR 0047, punto 5); un maestro en la cara no obliga."""
    if pressure.is_zero():
        return None
    declared = {c.slave_dof: c for c in constraint_set.declared}
    prescribed = {}
    for group in pressure.layout.groups:
        names = _DOFS[group.dim]
        for nid in np.unique(group.node_ids):
            node = domain.nodes.get(int(nid))
            if node is None:
                continue
            fixed = {}
            for k, name in enumerate(names):
                dof = node.dofs.get(name)
                c = None if dof is None else declared.get(dof)
                if c is None:
                    continue
                if not c.is_dirichlet():
                    return (f"presión seguidora sobre el nodo {int(nid)}, con una restricción "
                            f"multipunto en su dirección {name}")
                g0 = 0.0 if g_start is None else float(g_start[dof])
                fixed[k] = (g0, float(c.g))
            if fixed:
                prescribed[int(nid)] = fixed
    return follower_asymmetry(pressure, prescribed)


def _prescribed_of(prescribed, node: int, dim: int) -> dict:
    """Direcciones prescritas del nodo (``{k: clave}``, ``k < dim``)."""
    fixed = prescribed.get(node, {}) if prescribed else {}
    return {int(k): v for k, v in fixed.items() if 0 <= int(k) < dim}
