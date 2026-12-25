"""Carga con parte seguidora (ADR 0047, punto 1).

Una presión seguidora actúa sobre la cara deformada: su vector nodal depende
del estado, ``f(U)``, y no se puede guardar como un vector fijo. Una carga que
la contiene es un :class:`FollowerLoad`: su **parte fija** (``fixed``, un
:class:`~solidum.core.load_vector.LoadVector` con sus cargas equivalentes) y
su **parte seguidora** (``follower``, un :class:`FollowerPressure`: la presión
en cada punto de la regla de cada cara).

Un :class:`FollowerLoad` **no es un arreglo**. Toda operación de arreglo
(``np.asarray``, indexado, ``len``, normas, productos por matrices, ufuncs que
no son el álgebra de la carga) lanza :class:`FollowerLoadError` con el texto
«esta carga tiene presión seguidora: evalúela en un estado
(``F.evaluate(U, domain)``) o tome su parte fija (``F.fixed``)». Así ningún
sitio que use la carga como vector la pierde o la vuelve muerta en silencio
(hallazgo G1 de la revisión del ADR: ``np.asarray`` no pasa por ningún gancho
de una subclase de ``ndarray``).

Sólo pasa el álgebra de las cargas (ADR 0027), con ``FollowerLoad``,
``LoadVector``, ``ndarray`` y escalares: ``F1 + F2``, ``F1 − F2``, ``−F``,
``a·F`` y ``F/a``. La parte fija se combina con el álgebra del
``LoadVector`` (conserva las cargas equivalentes) y la seguidora combinando la
presión punto a punto sobre la unión de las disposiciones (clave: elemento y
borde o cara). Sin parte seguidora, una carga sigue siendo un ``LoadVector``:
este tipo sólo aparece cuando hay presión seguidora.

La física (la evaluación de ``f(U)`` y de la rigidez de carga ``K_L``, el
criterio de simetría y los datos de cada cara) está en
:mod:`solidum.math.follower_pressure`.
"""
from __future__ import annotations

import copy as _copy
import numbers
import weakref

import numpy as np

from solidum.core.errors import AnalysisStoppedError, InvalidParameterError
from solidum.core.load_vector import LoadVector

#: Texto de todo uso como arreglo de una carga con presión seguidora.
FOLLOWER_LOAD_MESSAGE = (
    "esta carga tiene presión seguidora: evalúela en un estado (`F.evaluate(U, domain)`) "
    "o tome su parte fija (`F.fixed`). La carga que aplicó un análisis está en "
    "`resultado.applied_forces`")


class FollowerLoadError(TypeError):
    """Uso como arreglo de una carga con presión seguidora (ADR 0047, punto 1).

    Desde Python es un error de programación del guion y sale con su traza;
    lo que un análisis todavía no admite es :class:`UnsupportedFollowerLoadError`."""


class UnsupportedFollowerLoadError(AnalysisStoppedError, FollowerLoadError):
    """El análisis pedido todavía no admite la presión seguidora del modelo
    (textos E3, E4 y E5 del ADR 0047). Es también ``FollowerLoadError``; como
    detiene el análisis con una explicación para el usuario,
    ``python -m solidum`` la explica sin traza y termina con el código 3."""


class FollowerLoadInputError(InvalidParameterError, FollowerLoadError):
    """La presión seguidora no admitida (texto E3 del ADR 0047) detectada al
    **construir** el análisis: la amplitud del armónico es un dato de su
    constructor, así que es un dato inválido (la marca de entrada, código 2;
    revisión del plan del paso 2b del ADR 0049, R3). Es también
    ``FollowerLoadError``, como :class:`UnsupportedFollowerLoadError`, que es
    la clase de E3 al **calcular** (``run``: análisis detenido, código 3).
    Dos clases según el camino (revisión del plan del paso 4, K16)."""


def _refuse(operation: str):
    raise FollowerLoadError(f"{operation}: {FOLLOWER_LOAD_MESSAGE}.")  # clase C: uso de una FollowerLoad como arreglo: error del guion (docstring de FollowerLoadError)


# ---------------------------------------------------------------------------
# Disposición: qué caras y con qué regla
# ---------------------------------------------------------------------------

class FollowerGroup:
    """Caras con la misma regla (mismo número de nodos, mismas funciones de
    forma y misma cuadratura) de una carga seguidora. Inmutable.

    Atributos, con ``F`` caras de ``k`` nodos, ``d`` dimensiones y ``n_g``
    puntos de la regla:

    - ``key``: la regla (``FollowerSurface.rule``); ``kind``: ``"edge"``
      (borde 2D) o ``"face"`` (cara 3D);
    - ``element_ids``, ``sides`` ``(F,)``: elemento y su borde o cara;
    - ``local_nodes``, ``node_ids`` ``(F, k)``: nodos de la cara en el
      elemento y sus ids, en el orden de ``EDGE_NODES``/``FACE_NODES``;
    - ``X`` ``(F, k, d)``: coordenadas de referencia de esos nodos; ``dX``,
      las mismas relativas al primero de la cara (spec ``Quad4TL`` §12, forma
      numérica);
    - ``N`` ``(n_g, k)``, ``dN`` ``(n_g, m, k)`` (``m`` = 1 en un borde, 2 en
      una cara) y ``weights`` ``(n_g,)``: la regla; ``scale`` ``(F,)``: el
      espesor ``t₀`` de cada elemento en 2D, 1 en 3D;
    - ``edges``: en una cara, sus aristas como índices de la cara
      (``(inicio, [medio], fin)``, antihorarias); ``None`` en un borde.
    """

    __slots__ = ("key", "kind", "element_ids", "sides", "local_nodes", "node_ids", "X", "dX",
                 "N", "dN", "weights", "scale", "edges", "_index")

    def __init__(self, key, kind, element_ids, sides, local_nodes, node_ids, X, N, dN,
                 weights, scale, edges=None):
        self.key = key
        self.kind = str(kind)
        self.element_ids = np.asarray(element_ids, dtype=np.int64).reshape(-1)
        self.sides = np.asarray(sides, dtype=np.int64).reshape(-1)
        self.local_nodes = np.asarray(local_nodes, dtype=np.int64)
        self.node_ids = np.asarray(node_ids, dtype=np.int64)
        self.X = np.asarray(X, dtype=np.float64)
        self.N = np.asarray(N, dtype=np.float64)
        self.dN = np.asarray(dN, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        self.scale = np.asarray(scale, dtype=np.float64).reshape(-1)
        self.edges = None if edges is None else tuple(tuple(int(i) for i in e) for e in edges)
        n = self.element_ids.size
        k = self.N.shape[1]
        if (self.sides.shape != (n,) or self.local_nodes.shape != (n, k)
                or self.node_ids.shape != (n, k) or self.X.shape[:2] != (n, k)
                or self.scale.shape != (n,) or self.dN.shape[0] != self.N.shape[0]
                or self.dN.shape[2] != k or self.weights.shape != (self.N.shape[0],)):
            raise ValueError("FollowerGroup: datos de caras con formas incompatibles.")  # clase C: invariante interno: build_follower_load arma las caras con formas coherentes
        # Relativas al primer nodo de la cara: x_,ξ = Σ N_a,ξ·(X_a − X_1) da lo
        # mismo (Σ N_a,ξ = 0) sin restar coordenadas grandes (ADR 0007).
        self.dX = self.X - self.X[:, :1, :]
        self._index = {(int(e), int(s)): r for r, (e, s) in
                       enumerate(zip(self.element_ids, self.sides))}
        if len(self._index) != n:
            raise ValueError("FollowerGroup: una cara aparece dos veces.")  # clase C: invariante interno: build_follower_load acumula una cara repetida en una sola fila

    @property
    def n_rows(self) -> int:
        return int(self.element_ids.size)

    @property
    def n_points(self) -> int:
        return int(self.N.shape[0])

    @property
    def dim(self) -> int:
        return int(self.X.shape[2])

    def row(self, element_id: int, side: int) -> int | None:
        """Fila de la cara ``side`` del elemento ``element_id``, o ``None``."""
        return self._index.get((int(element_id), int(side)))

    def extended(self, other: "FollowerGroup", rows) -> "FollowerGroup":
        """Este grupo con las filas ``rows`` de ``other`` (misma regla) al final."""
        rows = np.asarray(rows, dtype=np.int64)
        return FollowerGroup(
            self.key, self.kind,
            np.concatenate([self.element_ids, other.element_ids[rows]]),
            np.concatenate([self.sides, other.sides[rows]]),
            np.concatenate([self.local_nodes, other.local_nodes[rows]]),
            np.concatenate([self.node_ids, other.node_ids[rows]]),
            np.concatenate([self.X, other.X[rows]]),
            self.N, self.dN, self.weights,
            np.concatenate([self.scale, other.scale[rows]]),
            self.edges)

    def __reduce__(self):
        return (FollowerGroup, (self.key, self.kind, self.element_ids, self.sides,
                                self.local_nodes, self.node_ids, self.X, self.N, self.dN,
                                self.weights, self.scale, self.edges))


class FollowerLayout:
    """Grupos de caras de una carga seguidora (:class:`FollowerGroup`), uno por
    regla. La comparten, sin copias, todas las cargas que salen de la misma
    con el álgebra; combinar dos con disposiciones distintas usa su unión, en
    caché por par de disposiciones (como ``EquivalentLoadLayout``)."""

    __slots__ = ("groups", "_keys", "_union_cache", "_dof_cache", "__weakref__")

    def __init__(self, groups):
        self.groups = tuple(groups)
        self._keys = {g.key: i for i, g in enumerate(self.groups)}
        if len(self._keys) != len(self.groups):
            raise ValueError("FollowerLayout: dos grupos con la misma regla.")  # clase C: invariante interno: la unión de disposiciones agrupa por regla
        self._union_cache = weakref.WeakKeyDictionary()
        # Mapa de grados de libertad por dominio y numeración
        # (solidum.math.follower_pressure.follower_dof_maps).
        self._dof_cache = weakref.WeakKeyDictionary()

    def same_as(self, other: "FollowerLayout") -> bool:
        if other is self:
            return True
        if len(other.groups) != len(self.groups):
            return False
        return all(a.key == b.key and np.array_equal(a.element_ids, b.element_ids)
                   and np.array_equal(a.sides, b.sides)
                   for a, b in zip(self.groups, other.groups))

    def union_with(self, other: "FollowerLayout"):
        """``(unión, mapas)``: la unión conserva los grupos y las filas de
        ``self`` en su sitio (añade al final las caras nuevas y los grupos
        nuevos); ``mapas[j] = (grupo en la unión, filas en la unión)`` del
        grupo ``j`` de ``other``. En caché por par de disposiciones."""
        hit = self._union_cache.get(other)
        if hit is not None:
            return hit
        groups = list(self.groups)
        maps = []
        for g in other.groups:
            i = self._keys.get(g.key)
            if i is None:
                groups.append(g)
                maps.append((len(groups) - 1, np.arange(g.n_rows, dtype=np.int64)))
                continue
            base = groups[i]
            pos = np.array([-1 if (r := base.row(e, s)) is None else r
                            for e, s in zip(g.element_ids, g.sides)], dtype=np.int64)
            common = pos >= 0
            if np.any(common) and not np.array_equal(base.node_ids[pos[common]],
                                                     g.node_ids[common]):
                raise ValueError(  # clase C: mal uso del API: sumar cargas de modelos distintos (el YAML las construye todas sobre el mismo modelo)
                    "FollowerPressure: la misma cara con nodos distintos en las dos cargas; "
                    "¿cargas de modelos distintos?")
            new = ~common
            if np.any(new):
                groups[i] = base.extended(g, np.flatnonzero(new))
                pos[new] = base.n_rows + np.arange(int(new.sum()), dtype=np.int64)
            maps.append((i, pos))
        result = (FollowerLayout(groups), tuple(maps))
        self._union_cache[other] = result
        return result

    def __reduce__(self):
        return (FollowerLayout, (self.groups,))


class FollowerPressure:
    """Parte seguidora de una carga: la presión ``p`` (fuerza por unidad de
    área actual, ``p > 0`` compresión; Reglas §5) en cada punto de la regla de
    cada cara de la disposición, ``p[j]`` ``(filas, n_g)`` para el grupo
    ``j``. Como ``p`` se evalúa en la posición de referencia del punto (Q1,
    decisión del usuario del 2026-12-18), se calcula una vez al construir la
    carga. Inmutable: toda combinación crea un objeto nuevo."""

    # ``__weakref__``: el ensamblador guarda el veredicto de simetría de cada
    # presión en una caché débil (ADR 0047, punto 5).
    __slots__ = ("layout", "p", "__weakref__")
    #: Sus números, para la comprobación del resultado finito (ADR 0049, punto
    #: 12): la presión de cada punto.
    FINITE_FIELDS = ("p",)
    FINITE_FIELDS_SKIPPED = {"layout": "la disposición de las caras (índices y geometría "
                                       "de referencia del modelo, no un resultado)"}

    def __init__(self, layout: FollowerLayout, p):
        p = tuple(np.asarray(v, dtype=np.float64) for v in p)
        if len(p) != len(layout.groups) or any(
                v.shape != (g.n_rows, g.n_points) for v, g in zip(p, layout.groups)):
            raise ValueError("FollowerPressure: valores de p incompatibles con la disposición.")  # clase C: invariante interno: la presión se calcula con la disposición que la acompaña
        self.layout = layout
        self.p = p

    def is_zero(self) -> bool:
        """``True`` si la presión es nula en todos los puntos."""
        return not any(np.any(v) for v in self.p)

    def scaled(self, factor: float) -> "FollowerPressure":
        a = float(factor)
        return FollowerPressure(self.layout, tuple(a * v for v in self.p))

    def plus(self, other: "FollowerPressure", factor: float = 1.0) -> "FollowerPressure":
        """``self + factor·other``, punto a punto."""
        a = float(factor)
        if self.layout.same_as(other.layout):
            return FollowerPressure(self.layout, tuple(u + a * v for u, v in zip(self.p, other.p)))
        union, maps = self.layout.union_with(other.layout)
        values = [np.zeros((g.n_rows, g.n_points)) for g in union.groups]
        for j, v in enumerate(self.p):
            values[j][:v.shape[0]] = v
        for (i, rows), v in zip(maps, other.p):
            values[i][rows] += a * v
        return FollowerPressure(union, tuple(values))

    def __reduce__(self):
        return (FollowerPressure, (self.layout, self.p))

    def __repr__(self) -> str:
        faces = sum(g.n_rows for g in self.layout.groups)
        return f"FollowerPressure({faces} bordes o caras)"


# ---------------------------------------------------------------------------
# La carga
# ---------------------------------------------------------------------------

def _is_scalar(x) -> bool:
    if isinstance(x, np.ndarray):
        return x.ndim == 0
    return isinstance(x, numbers.Real)


#: Atributos públicos de un arreglo: en una FollowerLoad lanzan con el texto
#: del ADR, no con un AttributeError sin guía (revisión del diff del paso 1,
#: hallazgo H3: ``F.copy()``, ``F.view``, ``F.shape``, ``F.sum()``...).
_ARRAY_ATTRIBUTES = frozenset(n for n in dir(np.ndarray) if not n.startswith("_"))


class FollowerLoad:
    """Carga con parte seguidora: ``fixed`` (``LoadVector``) más ``follower``
    (:class:`FollowerPressure`). No es un arreglo: ver el módulo.

    **Inmutable**, como un ``LoadVector`` combinado con el álgebra: no
    modifique ``fixed`` en su sitio (``0 + F`` y ``+F`` devuelven el mismo
    objeto; la copia, ``copy.copy(F)``, tiene su propia parte fija).

    Parameters
    ----------
    fixed : array_like (ndof,)
        Parte fija: cargas nodales y distribuidas de dirección fija, con sus
        cargas equivalentes si es un ``LoadVector``.
    follower : FollowerPressure
        Presión seguidora, con coeficiente 1.
    """

    __slots__ = ("fixed", "follower")
    #: Sus números, para la comprobación del resultado finito (ADR 0049, punto 12).
    FINITE_FIELDS = ("fixed", "follower")

    def __init__(self, fixed, follower: FollowerPressure):
        if isinstance(fixed, FollowerLoad):
            raise TypeError("FollowerLoad: la parte fija no puede ser otra FollowerLoad.")  # clase C: mal uso del API: tipo equivocado
        if not isinstance(fixed, LoadVector):
            fixed = LoadVector(np.asarray(fixed, dtype=float))
        if fixed.ndim != 1:
            raise ValueError("FollowerLoad: la parte fija es un vector (ndof,).")  # clase C: mal uso del API: la parte fija es un vector
        if not isinstance(follower, FollowerPressure):
            raise TypeError("FollowerLoad: la parte seguidora es una FollowerPressure.")  # clase C: mal uso del API: tipo equivocado
        self.fixed = fixed
        self.follower = follower

    @property
    def ndof(self) -> int:
        """Número de grados de libertad del modelo."""
        return int(self.fixed.size)

    def evaluate(self, U, domain) -> LoadVector:
        """La carga en el estado ``U`` (desplazamientos globales ``(ndof,)``)
        con la presión sobre las caras deformadas: ``fixed + f(U)``, con las
        cargas equivalentes de la parte fija. Los grados de libertad salen de
        la numeración de ``domain``.

        Es la carga de un análisis en que la presión **sigue** a la cara.
        Un análisis de rigidez fija (lineal, perturbación, integradores
        lineales) usa la carga linealizada en su estado base (ADR 0047,
        punto 7), nunca ``f(U)`` del estado final."""
        from solidum.math.follower_pressure import check_follower_ndof, follower_forces
        U = np.asarray(U, dtype=np.float64).reshape(-1)
        check_follower_ndof(self, U.size)
        check_follower_ndof(self, domain.total_dofs)
        f = follower_forces(self.follower, U, domain)
        return LoadVector(self.fixed.view(np.ndarray) + f, self.fixed.equivalent_loads)

    # --- álgebra (ADR 0027) ----------------------------------------------------

    def _plus(self, other, sign: float) -> "FollowerLoad":
        """``self + sign·other``."""
        if isinstance(other, FollowerLoad):
            return FollowerLoad(self.fixed + sign * other.fixed,
                                self.follower.plus(other.follower, sign))
        if isinstance(other, np.ndarray) and other.ndim == 1:
            if other.shape != self.fixed.shape:
                raise ValueError(f"FollowerLoad: se suma un vector de {other.size} componentes "  # clase C: mal uso del API: sumar a la carga un vector de otro tamaño
                                 f"a una carga de {self.ndof}.")
            return FollowerLoad(self.fixed + sign * other, self.follower)
        if _is_scalar(other) and float(other) == 0.0:
            # 0 + F (sum() de cargas) no la cambia.
            return self
        _refuse("suma con un valor que no es una carga")

    def _scaled(self, factor) -> "FollowerLoad":
        a = float(factor)
        return FollowerLoad(a * self.fixed, self.follower.scaled(a))

    def __add__(self, other):
        return self._plus(other, 1.0)

    def __radd__(self, other):
        return self._plus(other, 1.0)

    def __sub__(self, other):
        return self._plus(other, -1.0)

    def __rsub__(self, other):
        return self._scaled(-1.0)._plus(other, 1.0)

    def __mul__(self, other):
        if _is_scalar(other):
            return self._scaled(other)
        _refuse("producto por algo que no es un escalar")

    __rmul__ = __mul__

    def __truediv__(self, other):
        if _is_scalar(other):
            return self._scaled(1.0 / float(other))
        _refuse("división por algo que no es un escalar")

    def __neg__(self):
        return self._scaled(-1.0)

    def __pos__(self):
        return self

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # Sólo el álgebra de la carga; cualquier otra ufunc (o con out=) lanza.
        if method == "__call__" and not kwargs:
            if ufunc is np.add and len(inputs) == 2:
                a, b = inputs
                return a._plus(b, 1.0) if isinstance(a, FollowerLoad) else b._plus(a, 1.0)
            if ufunc is np.subtract and len(inputs) == 2:
                a, b = inputs
                return a._plus(b, -1.0) if isinstance(a, FollowerLoad) else b.__rsub__(a)
            if ufunc is np.multiply and len(inputs) == 2:
                a, b = inputs
                if isinstance(a, FollowerLoad) and _is_scalar(b):
                    return a._scaled(b)
                if isinstance(b, FollowerLoad) and _is_scalar(a):
                    return b._scaled(a)
            if ufunc is np.true_divide and len(inputs) == 2:
                a, b = inputs
                if isinstance(a, FollowerLoad) and _is_scalar(b):
                    return a._scaled(1.0 / float(b))
            if ufunc is np.negative and len(inputs) == 1:
                return inputs[0]._scaled(-1.0)
            if ufunc is np.positive and len(inputs) == 1:
                return inputs[0]
        _refuse(f"numpy.{ufunc.__name__}")

    # --- todo lo demás de un arreglo lanza ---------------------------------------

    def __array__(self, dtype=None, copy=None):
        _refuse("conversión a arreglo")

    def __getitem__(self, key):
        _refuse("indexado")

    def __setitem__(self, key, value):
        _refuse("asignación por índice")

    def __len__(self):
        _refuse("len()")

    def __iter__(self):
        _refuse("iteración")

    def __bool__(self):
        _refuse("valor de verdad")

    def __float__(self):
        _refuse("float()")

    def __matmul__(self, other):
        _refuse("producto matricial")

    def __rmatmul__(self, other):
        _refuse("producto matricial")

    def __getattr__(self, name):
        # Sólo se llama si el atributo no existe: los de un arreglo lanzan con
        # el texto del ADR; los demás, el AttributeError de siempre.
        if name in _ARRAY_ATTRIBUTES:
            _refuse(f"atributo de arreglo .{name}")
        raise AttributeError(f"'FollowerLoad' object has no attribute {name!r}")  # clase C: protocolo de Python: atributo inexistente

    def __eq__(self, other):
        # Comparar con un valor (F == 0, F != 0) sería una operación de
        # arreglo; con otra carga, identidad; con None, distinta.
        if isinstance(other, FollowerLoad):
            return other is self
        if other is None:
            return False
        _refuse("comparación con un valor")

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = object.__hash__

    # --- copia y serialización conservan las dos partes ---------------------------

    def __copy__(self):
        return FollowerLoad(self.fixed.copy(), self.follower)

    def __deepcopy__(self, memo):
        return FollowerLoad(_copy.deepcopy(self.fixed, memo), _copy.deepcopy(self.follower, memo))

    def __reduce__(self):
        return (FollowerLoad, (self.fixed, self.follower))

    def __repr__(self) -> str:
        return f"FollowerLoad(ndof={self.ndof}, {self.follower!r})"
