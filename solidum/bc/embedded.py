"""Refuerzo embebido, con adherencia perfecta o con adherencia-deslizamiento
(spec ``EmbeddedReinforcement``, ADR 0032).

La barra es una cadena de elementos 1D ordinarios (``Truss2D``,
``Truss3D``, sus variantes corrotacionales, cables, y las barras de tres
nodos ``Truss2D3`` y ``Truss3D3``) con su propia malla, definida por una
polilínea. Cada nodo de la barra, también el intermedio de las de tres nodos,
queda atado al desplazamiento interpolado del elemento de sólido que lo
contiene,

    u(X_b) = Σ_i N_i(ξ_b)·u_i,

una restricción afín por traslación (ADR 0004). La polilínea se corta en los
bordes de los anfitriones para que cada tramo quede dentro de uno solo: con
anfitriones de interpolación lineal a lo largo de una recta la deformación de
la barra es la del sólido proyectada sobre su eje; con anfitriones
cuadráticos, la barra de tres nodos sigue exactamente su campo cuadrático a lo
largo de la recta.

El área de concreto que ocupa la barra no se descuenta (decisión del
usuario, 2026-11-10; de Borst et al. 2012, ec. 6.136): la barra se superpone
al sólido.

Con ``bond`` (spec §12) los nodos de la barra no se atan: cada tramo se une a
su anfitrión con una interfaz de adherencia-deslizamiento distribuida
(:class:`~solidum.bc.bond_interface.BondSlipInterface`), gobernada por un
material de interfaz de línea (ADR 0033).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Iterable, Optional, Sequence

import numpy as np

from solidum.bc.bond_interface import INTEGRATIONS, BondSlipInterface, InterfacePoint
from solidum.core.dof_names import TRANSLATIONS
from solidum.core.interface_material import InterfaceMaterial
from solidum.core.material import Material
from solidum.core.parameters import Positive, float_array, unknown_parameters, validated_init
from solidum.mesh.point_location import PointLocator, is_locatable, shape_values
from solidum.registry import (
    ConstraintRegistry,
    ElementRegistry,
    InterfaceMaterialRegistry,
    MaterialRegistry,
)
from solidum.core.errors import InvalidParameterError, ModelInputError, stopped_building

# Elemento 1D por omisión según la dimensión del sólido.
_DEFAULT_ELEMENT = {2: "Truss2D", 3: "Truss3D"}
# Un coeficiente de interpolación menor que esto es un cero de redondeo.
_ZERO_COEFF = 1.0e-14
# Tramos más cortos que esta fracción del tamaño del anfitrión más pequeño se
# funden con el vecino (un roce con un vértice).
_MIN_PIECE = 1.0e-9
# Avance, relativo al anfitrión más pequeño, con que se entra en el anfitrión
# siguiente al salir de uno.
_PROBE = 1.0e-6
# Iteraciones máximas de la bisección del corte con el borde de un
# anfitrión. Lo que asegura el fin es que el punto medio deje de estar entre
# los extremos (números contiguos); este tope sólo se alcanza con una barra
# unas 1e72 veces más larga que el menor anfitrión.
_MAX_BISECTIONS = 200


@validated_init
@dataclass(frozen=True)
class Bond:
    """Adherencia-deslizamiento de una barra embebida (spec §12).

    Attributes
    ----------
    law
        Material de interfaz de línea (``BondSlipModelCode``,
        ``BondSlipMultilinear``…).
    diameter
        ``d_b``: ancho de la tracción normal.
    perimeter
        Perímetro de la tracción de adherencia; por omisión ``π·d_b`` (en un
        paquete de barras, el suyo).
    integration
        ``"nodal"`` (por omisión) o ``"gauss"``.
    """
    law: InterfaceMaterial
    diameter: Annotated[float, Positive]
    perimeter: Optional[Annotated[float, Positive]] = None
    integration: str = "nodal"

    def __post_init__(self):
        if not isinstance(self.law, InterfaceMaterial) or self.law.GEOMETRY != "line":
            raise InvalidParameterError(
                f"law debe ser un material de interfaz de línea (GEOMETRY='line'); "
                f"recibido {type(self.law).__name__}.")
        if self.integration not in INTEGRATIONS:
            raise InvalidParameterError(
                f"integration debe ser uno de {INTEGRATIONS} (recibido "
                f"{self.integration!r}).")


@dataclass(frozen=True)
class EmbeddedBar:
    """Lo que creó un refuerzo embebido en el dominio.

    Attributes
    ----------
    node_ids
        Nodos de la barra, en el orden de la polilínea (con los intermedios
        entre sus extremos en las barras de tres nodos).
    element_ids
        Elementos 1D de la barra. Con ``o`` nodos por elemento menos uno
        (1 en las de dos nodos, 2 en las de tres), ``element_ids[k]`` une
        ``node_ids[o·k]`` y ``node_ids[o·k + o]``; en las de tres nodos su
        intermedio es ``node_ids[2k + 1]``.
    host_ids
        Elemento anfitrión al que está atado cada nodo.
    natural_coordinates
        ``ξ`` de cada nodo en su anfitrión, shape ``(n_nodos, ndim)``.
    length
        Longitud de la barra en la configuración de referencia.
    dofs
        Grados de libertad atados en cada nodo (``("ux", "uy"[, "uz"])``).
    interface_ids
        Con adherencia-deslizamiento, las interfaces de cada tramo
        (``interface_ids[k]`` es la del elemento ``element_ids[k]``); vacío con
        adherencia perfecta.
    """

    node_ids: tuple
    element_ids: tuple
    host_ids: tuple
    natural_coordinates: np.ndarray
    length: float
    dofs: tuple
    interface_ids: tuple = ()

    def bond_state(self, domain, U) -> list[list[InterfacePoint]]:
        """Con adherencia-deslizamiento: deslizamiento, tracciones y fuerza de
        adherencia en los puntos de integración de cada tramo, para el campo
        ``U`` (``result.U``)."""
        if not self.interface_ids:
            raise ValueError("bond_state: la barra tiene adherencia perfecta (sin bond).")
        return [domain.elements[i].interface_state(np.asarray(U)) for i in self.interface_ids]

    def bond_forces(self, result) -> np.ndarray:
        """Fuerzas de adherencia concentradas que el sólido ejerce sobre la
        barra en cada uno de sus nodos, shape ``(n_nodos, ndim)``.

        Son las fuerzas de las restricciones de embebido en los nodos de la
        barra (``result.constraint_forces_by_node``, ADR 0004 §3): con ellas y
        las cargas aplicadas en sus nodos, la barra está en equilibrio.
        """
        if self.interface_ids:
            raise ValueError(
                "bond_forces: con adherencia-deslizamiento no hay restricciones de "
                "embebido; las fuerzas de adherencia están en las interfaces "
                "(EmbeddedBar.bond_state).")
        by_node = getattr(result, "constraint_forces_by_node", None)
        if by_node is None:
            raise ValueError(
                "bond_forces: el resultado no tiene constraint_forces_by_node "
                "(sólo lo da un análisis estático, SolveResult)."
            )
        return np.array([[by_node.get(n, {}).get(d, 0.0) for d in self.dofs]
                         for n in self.node_ids])


@ConstraintRegistry.register
class EmbeddedReinforcement:
    """Barra de refuerzo embebida en elementos de sólido 2D/3D.

    Parameters
    ----------
    points
        Polilínea de la barra en la configuración de referencia: al menos
        dos puntos de ``ndim`` coordenadas, todos dentro de los anfitriones.
    area
        Área de la barra ``A_s``.
    material
        Material 1D de la barra (instancia).
    element
        Nombre del elemento 1D registrado (``Truss2D`` por omisión en 2D,
        ``Truss3D`` en 3D); cualquier elemento de línea de dos nodos o de
        tres (``REFERENCE_NODES`` con el intermedio, como ``Truss2D3``) con
        firma ``(id, nodos, material, A, **element_kwargs)``.
    hosts
        Ids de los elementos anfitriones admitidos. Por omisión, todos los
        sólidos isoparamétricos de la dimensión de la barra.
    subdivisions
        Partes iguales en que se divide cada tramo (1 por omisión).
    element_kwargs
        Argumentos adicionales del elemento 1D (p. ej. ``L0`` de un cable).
    bond
        Adherencia-deslizamiento (:class:`Bond` o un mapping con sus campos);
        sin él, adherencia perfecta.
    """

    def __init__(self, points: Sequence[Sequence[float]], area: Annotated[float, Positive],
                 material: Material,
                 element: Optional[str] = None, hosts: Optional[Iterable[int]] = None,
                 subdivisions: Annotated[int, Positive] = 1,
                 element_kwargs: Optional[dict] = None,
                 bond: Bond | dict | None = None):
        pts = float_array(points, "points")
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] not in (2, 3):
            raise InvalidParameterError(
                "'points' debe ser una lista de al menos dos "
                f"puntos de 2 o 3 coordenadas; se recibió la forma {pts.shape}."
            )
        if np.any(np.all(np.diff(pts, axis=0) == 0.0, axis=1)):
            raise InvalidParameterError("'points' tiene puntos consecutivos repetidos.")
        self.points = pts
        self.ndim = pts.shape[1]
        self.area = float(area)
        self.material = material
        self.element = element or _DEFAULT_ELEMENT[self.ndim]
        ElementRegistry.get(self.element)          # error temprano si no existe
        self.hosts = None if hosts is None else [int(h) for h in hosts]
        self.subdivisions = subdivisions
        self.element_kwargs = dict(element_kwargs or {})
        if isinstance(bond, dict):
            bond = Bond(**bond)
        if bond is not None and not isinstance(bond, Bond):
            raise InvalidParameterError(f"bond debe ser un Bond o un mapping; "
                             f"recibido {type(bond).__name__}.")
        if bond is not None and not bond.law.accepts("line", self.ndim):
            raise InvalidParameterError(
                f"la ley de adherencia {type(bond.law).__name__} no "
                f"admite {self.ndim} componentes.")
        self.bond = bond

    @classmethod
    def from_yaml(cls, data: dict, resolve) -> "EmbeddedReinforcement":
        """Construye el refuerzo desde su entrada del bloque ``constraints``::

            constraints:
              - type: EmbeddedReinforcement
                points: [[0.0, 0.04], [2.0, 0.04]]
                area: 4.0e-4
                material: 2          # id de un material 1D de 'materials'
                element: Truss2D     # opcional
                hosts: [1, 2, 3]     # opcional: ids de los anfitriones
                subdivisions: 1      # opcional
                bond:                # opcional: adherencia-deslizamiento (§12)
                  law: 1             # id de un material de 'interface_materials'
                  diameter: 0.016
                  integration: nodal # o gauss
        """
        data = dict(data)
        allowed = ("points", "area", "material", "element", "hosts", "subdivisions",
                   "element_kwargs", "bond")
        unknown = unknown_parameters(data, allowed)
        if unknown:
            raise InvalidParameterError.from_problems([f"{p}." for p in unknown])
        for key in ("points", "area", "material"):
            if key not in data:
                raise InvalidParameterError(f"falta '{key}'.")
        data["material"] = resolve(MaterialRegistry, data["material"], "material")
        if "bond" in data:
            if not isinstance(data["bond"], dict):
                raise InvalidParameterError(
                    f"bond debe ser un mapa {{law, diameter[, perimeter, integration]}} (se "
                    f"recibió {data['bond']!r}).")
            bond = dict(data["bond"])
            unknown = unknown_parameters(bond, ("law", "diameter", "perimeter", "integration"))
            if unknown:
                raise InvalidParameterError.from_problems([f"bond: {p}." for p in unknown])
            for key in ("law", "diameter"):
                if key not in bond:
                    raise InvalidParameterError(f"bond sin '{key}'.")
            bond["law"] = resolve(InterfaceMaterialRegistry, bond["law"], "law")
            data["bond"] = bond
        return cls(**data)

    # ------------------------------------------------------------------
    # Aplicación al dominio
    # ------------------------------------------------------------------

    def apply(self, domain) -> EmbeddedBar:
        """Crea en ``domain`` los nodos, los elementos 1D y las restricciones
        de la barra. Si el dominio ya estaba numerado, lo renumera.

        Un dato que no encaja con el dominio (un punto fuera de los
        anfitriones, un elemento de la barra que no se puede construir) lanza
        ``InvalidParameterError``, con ``EmbeddedReinforcement`` delante
        (como los errores de su constructor). **No es atómico**: los nodos de
        la barra se crean antes que sus elementos, así que tras un error el
        dominio queda a medio modificar y no debe reutilizarse (el lector del
        YAML lo descarta)."""
        try:
            return self._apply(domain)
        except InvalidParameterError as error:
            error.locate(type(self).__name__, self)
            raise

    def _apply(self, domain) -> EmbeddedBar:
        hosts = self._host_elements(domain)
        locator = PointLocator(hosts, self.ndim)
        h_min = float(locator.sizes.min())
        # Los vértices de la polilínea, dentro de los anfitriones antes de
        # recorrerla: un punto lejano (o enorme) no se recorre (ADR 0049,
        # paso 3b: cuelgues del refuerzo).
        for x in self.points:
            if locator.locate(x) is None:
                raise InvalidParameterError(
                    f"el punto {_point_text(x, 12)} de la barra no está dentro de "
                    f"ningún elemento anfitrión.")
        positions = self._bar_positions(locator, h_min)

        located = []
        for x in positions:
            hit = locator.locate(x)
            if hit is None:
                raise InvalidParameterError(
                    f"el punto {_point_text(x, 12)} de la "
                    f"barra no está dentro de ningún elemento anfitrión.")
            located.append(hit)

        dofs = TRANSLATIONS[:self.ndim]
        element_cls = ElementRegistry.get(self.element)
        n_el_nodes = _line_node_count(element_cls)
        if n_el_nodes == 3:
            # Nodo intermedio en el punto medio de cada tramo: queda dentro del
            # anfitrión del tramo (o en su borde, donde el campo es continuo).
            mids = 0.5 * (positions[:-1] + positions[1:])
            ordered = np.empty((2 * len(positions) - 1, positions.shape[1]))
            ordered[0::2], ordered[1::2] = positions, mids
            mid_hits = []
            for x in mids:
                hit = locator.locate(x)
                if hit is None:
                    raise InvalidParameterError(
                        f"el punto medio {_point_text(x, 12)} "
                        f"de un tramo no está dentro de ningún anfitrión.")
                mid_hits.append(hit)
            hits = [None] * len(ordered)
            hits[0::2], hits[1::2] = located, mid_hits
            positions, located = ordered, hits
        next_node = max(domain.nodes, default=0) + 1
        next_element = max(domain.elements, default=0) + 1
        node_ids = []
        for x in positions:
            node = domain.add_node(next_node, [float(c) for c in x])
            node_ids.append(node.id)
            next_node += 1
        step = n_el_nodes - 1
        element_ids = []
        starts = range(0, len(node_ids) - 1, step)
        for done, k in enumerate(starts):
            ends = [node_ids[k], node_ids[k + step]]
            ids = ends if step == 1 else ends + [node_ids[k + 1]]
            try:
                el = element_cls(next_element, [domain.nodes[i] for i in ids], self.material,
                                 A=self.area, **self.element_kwargs)
            except ModelInputError as error:
                # La receta es la misma en todos los tramos: el primero que
                # falla detiene la barra (ADR 0049, punto 3).
                raise stopped_building(error, len(starts) - done, len(starts)) from error
            missing = set(dofs) - set(el.DOF_NAMES)
            if missing or len(el.nodes) != n_el_nodes:
                raise InvalidParameterError(
                    f"{self.element} no es un elemento 1D de "
                    f"{n_el_nodes} nodos con traslaciones {list(dofs)}.")
            domain.add_element(el)
            element_ids.append(el.id)
            next_element += 1

        host_ids, xis = [], []
        for nid, (index, xi) in zip(node_ids, located):
            host = locator.elements[index]
            if self.bond is None:
                N = shape_values(host, xi)
                keep = np.abs(N) > _ZERO_COEFF
                masters = [host.nodes[i].id for i in np.nonzero(keep)[0]]
                coeffs = [float(c) for c in N[keep]]
                for d in dofs:
                    domain.add_linear_constraint((nid, d), [(m, d) for m in masters], coeffs)
            host_ids.append(host.id)
            xis.append(xi)
        interface_ids = []
        if self.bond is not None:
            for done, eid in enumerate(element_ids):
                bar_el = domain.elements[eid]
                X = np.array([np.asarray(n.coordinates[:self.ndim], float)
                              for n in bar_el.nodes[:2]])
                hit = locator.locate(0.5 * (X[0] + X[1]))
                host = locator.elements[hit[0]]
                try:
                    iface = BondSlipInterface(next_element, bar_el, host, self.bond.law,
                                              self.bond.diameter, self.bond.perimeter,
                                              self.bond.integration)
                except ModelInputError as error:
                    # La receta de la adherencia es la misma en todos los
                    # tramos: el primero que falla la detiene (revisión del
                    # diff del paso 3a del ADR 0049, H12).
                    raise stopped_building(error, len(element_ids) - done,
                                           len(element_ids)) from error
                domain.add_element(iface)
                interface_ids.append(iface.id)
                next_element += 1
        domain.generated_nodes.update(node_ids)
        domain.renumber_if_numbered()
        length = float(np.sum(np.linalg.norm(np.diff(self.points, axis=0), axis=1)))
        return EmbeddedBar(tuple(node_ids), tuple(element_ids), tuple(host_ids),
                           np.array(xis), length, dofs, tuple(interface_ids))

    def _host_elements(self, domain) -> list:
        if self.hosts is None:
            hosts = [e for e in domain.elements.values() if is_locatable(e, self.ndim)]
            if not hosts:
                raise InvalidParameterError(
                    f"el dominio no tiene elementos de sólido "
                    f"{self.ndim}D donde embeber la barra.")
            return hosts
        missing = [h for h in self.hosts if h not in domain.elements]
        if missing:
            raise InvalidParameterError(f"anfitriones inexistentes {missing}.")
        wrong = [h for h in self.hosts if not is_locatable(domain.elements[h], self.ndim)]
        if wrong:
            raise InvalidParameterError(
                f"los elementos {wrong} no son sólidos "
                f"isoparamétricos {self.ndim}D con funciones de forma.")
        return [domain.elements[h] for h in self.hosts]

    def _bar_positions(self, locator: PointLocator, h_min: float) -> np.ndarray:
        """Nodos de la barra: los vértices de la polilínea, sus cortes con los
        bordes de los anfitriones y las subdivisiones de cada tramo."""
        positions = [self.points[0]]
        for p, q in zip(self.points[:-1], self.points[1:]):
            params = self._crossings(locator, p, q, h_min)
            for t0, t1 in zip(params[:-1], params[1:]):
                for k in range(1, self.subdivisions + 1):
                    t = t0 + (t1 - t0) * k / self.subdivisions
                    positions.append(p + t * (q - p))
        return np.array(positions)

    def _crossings(self, locator: PointLocator, p, q, h_min: float) -> list:
        """Parámetros ``t ∈ [0, 1]`` de ``p + t·(q − p)`` donde la recta cambia
        de anfitrión, con ``0`` y ``1``."""
        d = q - p
        L = float(np.linalg.norm(d))
        probe = _PROBE * h_min / L
        min_piece = _MIN_PIECE * h_min / L
        params = [0.0]
        t = 0.0
        while t < 1.0 - min_piece:
            hit = locator.locate(p + min(t + probe, 1.0) * d)
            if hit is None:
                x = p + min(t + probe, 1.0) * d
                raise InvalidParameterError(
                    f"la barra sale de los anfitriones cerca de "
                    f"{_point_text(x, 9)}.")
            index = hit[0]
            if locator.natural_coordinates(index, q) is not None:
                t_exit = 1.0
            else:
                lo, hi = min(t + probe, 1.0), 1.0
                # Termina cuando lo y hi son números contiguos (el punto medio
                # ya no está entre ellos) o tras _MAX_BISECTIONS (ADR 0049,
                # paso 3b: cuelgues del refuerzo).
                for _ in range(_MAX_BISECTIONS):
                    mid = 0.5 * (lo + hi)
                    if (hi - lo) * L <= 1.0e-12 * h_min or not lo < mid < hi:
                        break
                    if locator.natural_coordinates(index, p + mid * d) is not None:
                        lo = mid
                    else:
                        hi = mid
                t_exit = 0.5 * (lo + hi)
            if t_exit - params[-1] > min_piece:
                params.append(t_exit)
            t = t_exit
        params[-1] = 1.0
        return params


def _point_text(x, digits: int) -> list:
    """Un punto para un mensaje, redondeado sin desbordar (``np.round`` de
    un número enorme da ``inf``)."""
    return [round(float(c), digits) for c in x]


def _line_node_count(element_cls) -> int:
    """Nodos de un elemento de línea: su ``N_NODES`` (2 ó 3; ADR 0049, paso
    3b)."""
    n = element_cls.N_NODES
    if n not in (2, 3):
        raise InvalidParameterError(
            f"{element_cls.__name__} tiene {n} nodos; la barra "
            f"admite elementos de línea de dos o tres nodos.")
    return n


def embed_reinforcement(domain, points, area: float, material, *, element: Optional[str] = None,
                        hosts: Optional[Iterable[int]] = None, subdivisions: int = 1,
                        element_kwargs: Optional[dict] = None, bond=None) -> EmbeddedBar:
    """Embebe una barra de refuerzo en los sólidos de ``domain``, con
    adherencia perfecta o, con ``bond``, con adherencia-deslizamiento (spec
    ``EmbeddedReinforcement``). Ver
    :class:`EmbeddedReinforcement` para los parámetros; devuelve el
    :class:`EmbeddedBar` con los nodos, elementos y anfitriones creados."""
    return EmbeddedReinforcement(points, area, material, element=element, hosts=hosts,
                                 subdivisions=subdivisions, element_kwargs=element_kwargs,
                                 bond=bond).apply(domain)
