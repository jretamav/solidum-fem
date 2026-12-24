# solidum_fem/solidum/elements/cable.py
"""Elementos de cable.

Implementación **independiente** de los elementos de armadura (`Truss*`).
La duplicación de la maquinaria cinemática respecto a `Truss2DCorot` es
deliberada: si la formulación de armaduras cambia, los cables no se ven
arrastrados, y viceversa. Ver docs/specs/Cable2DCorot.md.
"""
import math
from typing import Annotated, List

import numpy as np

from solidum.elements._line import segment_length
from solidum.core.element import Element, validate_lumping_kwarg
from solidum.core.parameters import Positive
from solidum.elements._corot import CorotAxialMixin, zero_length_error
from solidum.core.material import Material
from solidum.core.node import Node
from solidum.math.geometry import chord_stretch, perpendicular_projector
from solidum.registry import ElementRegistry
from solidum.core.element_forces import COMPONENTS_OF_KIND, axial_end_forces
from solidum.results import ElementForces
from solidum.core.errors import InvalidParameterError


def _unstressed_length(L_geo: float, L0: float | None) -> float:
    """Longitud sin tensión del cable, validada.

    Por defecto es la longitud geométrica entre nodos (cable sin tensión en
    la configuración inicial). Una ``L0`` menor que la geométrica pretensa
    el cable: en la geometría inicial ``ε₀ = (L − L₀)/L₀ > 0``. Una mayor lo
    deja flojo.
    """
    if L_geo == 0.0:
        raise InvalidParameterError("la longitud del cable no puede ser cero.")
    if L0 is None:
        return L_geo
    # Positiva y finita: la comprueba la firma del constructor (ADR 0049).
    return float(L0)


@ElementRegistry.register
class Cable2DCorot(CorotAxialMixin, Element):
    """Cable 2D corotacional — tracción unilateral, grandes rotaciones.

    Dos nodos articulados en el plano, 2 DOFs por nodo (ux, uy). La
    cinemática corotacional (Updated Lagrangian) recalcula longitud y
    cosenos directores en configuración corriente en cada evaluación.

    La propiedad de unilateralidad no vive en esta clase — el elemento
    delega la relación constitutiva al material. Para obtener respuesta
    físicamente correcta de cable, emparejar con un material unilateral
    como `CableMaterial1D`.

    Parameters
    ----------
    element_id : int
    nodes : List[Node]
        Exactamente 2 nodos extremos.
    material : Material
        Material 1D (STRAIN_DIM=1). Para comportamiento de cable genuino,
        debe ser unilateral (p. ej. CableMaterial1D).
    A : float
        Área de la sección transversal del cable.
    L0 : float, optional
        Longitud sin tensión del cable. Por defecto, la longitud geométrica
        entre nodos. Si es menor, el cable arranca pretensado con
        ``ε₀ = (L − L₀)/L₀``; si es mayor, arranca flojo. La deformación,
        la rigidez material, la masa y la carga de cuerpo usan ``L₀``.
    """

    # Rango de pequeñas deformaciones vigilado (ADR 0045).
    SMALL_STRAIN_MEASURES = ("tension",)
    INTERNAL_FORCE_NAMES = COMPONENTS_OF_KIND["cable"]
    DOF_NAMES = ['ux', 'uy']
    N_NODES = 2
    STRAIN_DIM = 1
    N_INTEGRATION_POINTS = 1
    ACCEPTS_UNILATERAL = True
    GEOMETRICALLY_NONLINEAR = True
    #: La fuerza de cuerpo como campo b(x) no se admite (``Element``).
    BODY_FORCE_FIELD_UNSUPPORTED = ("no está implementada en los cables, que reparten la "
                                    "carga con su longitud sin tensión L₀; use un valor "
                                    "constante")

    def __init__(self, element_id: int, nodes: List[Node], material: Material,
                 A: Annotated[float, Positive], L0: Annotated[float, Positive] | None = None):
        self.A = A
        super().__init__(element_id, nodes, material)

        coords1 = self.nodes[0].coordinates
        coords2 = self.nodes[1].coordinates
        dx0, dy0 = coords2[0] - coords1[0], coords2[1] - coords1[1]
        self._dX = (dx0, dy0)
        self._L_geo = segment_length(dx0, dy0)
        self.L0 = _unstressed_length(self._L_geo, L0)
        # ``L_geo − L0``: el alargamiento inicial del cable pretensado (cero
        # exacto si L0 es la geométrica).
        self._initial_elongation = self._L_geo - self.L0

    def _corotational_geometry(self, u_e: np.ndarray):
        """Longitud, cosenos directores y alargamiento ``l − L0`` en la
        configuración corriente, con coordenadas relativas
        (:func:`~solidum.math.geometry.chord_stretch`)."""
        (dx, dy), l, elongation = chord_stretch(
            self._dX, self._L_geo, (u_e[2] - u_e[0], u_e[3] - u_e[1]))
        if l == 0.0:
            raise zero_length_error(self)
        return l, dx / l, dy / l, elongation + self._initial_elongation

    def _evaluate_state(self, u_e: np.ndarray):
        l, c_t, s_t, elongation = self._current_geometry(u_e)

        epsilon = elongation / self.L0
        sigma, E_t, new_state = self.material_response(0, epsilon)
        self.state.vars_trial[0] = new_state
        self.state.stresses_trial[0] = sigma

        N = sigma * self.A
        d = np.array([-c_t, -s_t, c_t, s_t])
        n = np.array([-s_t, c_t, s_t, -c_t])

        K_M = ((E_t * self.A) / self.L0) * np.outer(d, d)
        K_G = (N / l) * np.outer(n, n)
        F_int_e = N * d

        return K_M + K_G, F_int_e

    def compute_legacy_output(self, U_global: np.ndarray) -> dict:
        u_e = self.get_local_displacements(U_global)
        epsilon = self._current_geometry(u_e, self._kinematics_flag(False))[-1] / self.L0
        sigma, _, _ = self.material_response(0, epsilon)
        N = self.A * sigma
        return {'axial_force': N, 'stress': sigma, 'strain': epsilon}

    def small_strain_measures(self, U_global: np.ndarray) -> dict[str, float]:
        """``tension``: ε > 0 del cable (ADR 0045; spec Truss2DCorot, Diálogo
        del 2026-11-29). Un cable flojo puede acortarse cualquier cantidad con
        N = 0, y eso es legítimo: sólo cuenta el alargamiento."""
        return {"tension": max(self._axial_strain(U_global), 0.0)}

    def _axis_direction(self, u_e: np.ndarray) -> np.ndarray:
        """Cosenos directores unitarios del eje ``i → j``."""
        _, c_t, s_t, _ = self._current_geometry(u_e, self._kinematics_flag(False))
        return np.array([c_t, s_t])

    def compute_element_forces(self, U_global: np.ndarray,
                               equivalent_load: np.ndarray | None = None) -> ElementForces:
        """API pública (ADR 0002): N en ejes locales, tracción positiva (§5).

        La unilateralidad (N≥0, cero cuando slack) está delegada al material;
        si se emparejó con CableMaterial1D, el valor ya refleja la rama correcta.

        Sin carga distribuida el axial es uniforme y el valor en i y j
        coincide. Con ``equivalent_load`` (vector nodal consistente de la
        carga distribuida, ejes globales) se devuelven las fuerzas de extremo
        netas ``F_int − f_eq`` proyectadas sobre el eje, distintas en i y j.
        """
        N = self.compute_legacy_output(U_global)['axial_force']
        N_i = N_j = N
        if equivalent_load is not None:
            u_e = self.get_local_displacements(U_global)
            _, F_int = self._evaluate_without_trace(u_e)
            N_i, N_j = axial_end_forces(
                F_int - np.asarray(equivalent_load, dtype=float),
                self._axis_direction(u_e),
            )
        return ElementForces(kind="cable", components={"N": np.array([N_i, N_j])})

    def internal_forces_from_nodal(self, F_e, U_global, equivalent_load=None) -> ElementForces:
        """N de extremo a partir de unas fuerzas nodales dadas: su proyección
        sobre el eje en la configuración ``U_global`` (tracción positiva)."""
        F = np.asarray(F_e, dtype=float)
        if equivalent_load is not None:
            F = F - np.asarray(equivalent_load, dtype=float)
        N_i, N_j = axial_end_forces(F, self._axis_direction(self.get_local_displacements(U_global)))
        return ElementForces(kind="cable", components={"N": np.array([N_i, N_j])})

    def compute_body_load(self, b: np.ndarray) -> np.ndarray:
        """Vector nodal consistente con ∫NᵀbA dx en configuración de referencia.

        Reparto exacto ``b · A · L₀ / 2`` por nodo, en cada componente global,
        evaluado sobre la geometría inicial; ``L₀`` es la longitud sin tensión
        (el volumen de material del cable), por defecto la geométrica.
        Aproximación estándar para cargas de cuerpo en elementos
        corotacionales: para grandes rotaciones con cargas conservadoras
        (gravedad), la diferencia frente a la integración sobre la geometría
        corriente es de segundo orden.

        Parameters
        ----------
        b : np.ndarray, shape (2,)
            Fuerza de cuerpo por unidad de volumen en ejes globales.

        Returns
        -------
        np.ndarray, shape (4,)
            ``[Fx_i, Fy_i, Fx_j, Fy_j]`` en ejes globales.
        """
        if callable(b):
            raise InvalidParameterError(
                f"{type(self).__name__}(id={self.id}): la fuerza de cuerpo como campo "
                f"b(x) {self.BODY_FORCE_FIELD_UNSUPPORTED}.")
        b = np.asarray(b, dtype=float).reshape(2)
        half = 0.5 * self.A * self.L0
        return np.array([half * b[0], half * b[1], half * b[0], half * b[1]])

    def compute_mass_matrix(self, lumping: str = "consistent") -> np.ndarray:
        """Matriz de masa elemental (ADR 0009 §1, fase 2 con ``lumping="lumped"``).

        **Consistente**: idéntica en forma a Truss2D
        ``M = (ρAL₀/6) · kron([[2,1],[1,2]], I₂)``, evaluada en configuración
        de referencia (Lagrangeano total), con ``L₀`` la longitud sin tensión:
        la masa es la del material del cable descargado. La unilateralidad
        del cable afecta a la rigidez, no a la inercia: la masa total siempre
        es física.

        **Lumped**: masa nodal uniforme ``ρAL₀/2`` por DOF traslacional
        (HRZ = nodal directo en barras articuladas).

        Returns
        -------
        np.ndarray, shape (4, 4)
        """
        validate_lumping_kwarg(lumping, type(self).__name__)
        m_e = self.material.density * self.A * self.L0
        if lumping == "lumped":
            return np.diag([0.5 * m_e] * 4)
        coef = m_e / 6.0
        return coef * np.array([
            [2.0, 0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0, 1.0],
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 1.0, 0.0, 2.0],
        ])


@ElementRegistry.register
class Cable3DCorot(CorotAxialMixin, Element):
    """Cable 3D corotacional — tracción unilateral, grandes rotaciones en el espacio.

    Dos nodos articulados, 3 DOFs por nodo (ux, uy, uz). Cinemática
    corotacional 3D: longitud y cosenos directores se recalculan en
    configuración corriente. La respuesta física de cable (unilateralidad)
    vive en el material; el elemento delega sin filtrar por signo.

    Clase totalmente autónoma: hereda directamente de Element, sin relación
    con Cable2DCorot ni con los elementos de armadura.

    Parameters
    ----------
    element_id : int
    nodes : List[Node]
        Exactamente 2 nodos extremos. Acepta nodos con 2 ó 3 coordenadas
        (completa con z=0 si falta).
    material : Material
        Material 1D (STRAIN_DIM=1). Para cable genuino, unilateral
        (p. ej. CableMaterial1D).
    A : float
        Área de la sección transversal del cable.
    L0 : float, optional
        Longitud sin tensión del cable; por defecto, la geométrica. Ver
        Cable2DCorot.
    """

    # Rango de pequeñas deformaciones vigilado (ADR 0045).
    SMALL_STRAIN_MEASURES = ("tension",)
    INTERNAL_FORCE_NAMES = COMPONENTS_OF_KIND["cable"]
    DOF_NAMES = ['ux', 'uy', 'uz']
    N_NODES = 2
    STRAIN_DIM = 1
    N_INTEGRATION_POINTS = 1
    ACCEPTS_UNILATERAL = True
    GEOMETRICALLY_NONLINEAR = True
    #: La fuerza de cuerpo como campo b(x) no se admite (``Element``).
    BODY_FORCE_FIELD_UNSUPPORTED = ("no está implementada en los cables, que reparten la "
                                    "carga con su longitud sin tensión L₀; use un valor "
                                    "constante")

    def __init__(self, element_id: int, nodes: List[Node], material: Material,
                 A: Annotated[float, Positive], L0: Annotated[float, Positive] | None = None):
        self.A = A
        super().__init__(element_id, nodes, material)

        c1 = self.nodes[0].coordinates
        c2 = self.nodes[1].coordinates
        z1_0 = c1[2] if len(c1) > 2 else 0.0
        z2_0 = c2[2] if len(c2) > 2 else 0.0
        dx0, dy0, dz0 = c2[0] - c1[0], c2[1] - c1[1], z2_0 - z1_0
        self._dX = (dx0, dy0, dz0)
        self._L_geo = segment_length(dx0, dy0, dz0)
        self.L0 = _unstressed_length(self._L_geo, L0)
        # ``L_geo − L0``: el alargamiento inicial (ver Cable2DCorot).
        self._initial_elongation = self._L_geo - self.L0

    def _corotational_geometry(self, u_e: np.ndarray):
        """Longitud, cosenos directores y alargamiento ``l − L0`` en la
        configuración corriente, con coordenadas relativas
        (:func:`~solidum.math.geometry.chord_stretch`)."""
        (dx, dy, dz), l, elongation = chord_stretch(
            self._dX, self._L_geo, (u_e[3] - u_e[0], u_e[4] - u_e[1], u_e[5] - u_e[2]))
        if l == 0.0:
            raise zero_length_error(self)
        return l, dx / l, dy / l, dz / l, elongation + self._initial_elongation

    def _evaluate_state(self, u_e: np.ndarray):
        l, cx, cy, cz, elongation = self._current_geometry(u_e)

        epsilon = elongation / self.L0
        sigma, E_t, new_state = self.material_response(0, epsilon)
        self.state.vars_trial[0] = new_state
        self.state.stresses_trial[0] = sigma

        N = sigma * self.A
        d = np.array([-cx, -cy, -cz, cx, cy, cz])
        P = perpendicular_projector(np.array([cx, cy, cz]))

        K_M = ((E_t * self.A) / self.L0) * np.outer(d, d)

        K_G = np.zeros((6, 6))
        K_G[:3, :3] = P
        K_G[3:, 3:] = P
        K_G[:3, 3:] = -P
        K_G[3:, :3] = -P
        K_G *= (N / l)

        F_int_e = N * d
        return K_M + K_G, F_int_e

    def compute_legacy_output(self, U_global: np.ndarray) -> dict:
        u_e = self.get_local_displacements(U_global)
        epsilon = self._current_geometry(u_e, self._kinematics_flag(False))[-1] / self.L0
        sigma, _, _ = self.material_response(0, epsilon)
        N = self.A * sigma
        return {'axial_force': N, 'stress': sigma, 'strain': epsilon}

    def small_strain_measures(self, U_global: np.ndarray) -> dict[str, float]:
        """``tension``: ε > 0 del cable (ADR 0045; spec Truss2DCorot, Diálogo
        del 2026-11-29). Un cable flojo puede acortarse cualquier cantidad con
        N = 0, y eso es legítimo: sólo cuenta el alargamiento."""
        return {"tension": max(self._axial_strain(U_global), 0.0)}

    def _axis_direction(self, u_e: np.ndarray) -> np.ndarray:
        """Cosenos directores unitarios del eje ``i → j``."""
        _, cx, cy, cz, _ = self._current_geometry(u_e, self._kinematics_flag(False))
        return np.array([cx, cy, cz])

    def compute_element_forces(self, U_global: np.ndarray,
                               equivalent_load: np.ndarray | None = None) -> ElementForces:
        """API pública (ADR 0002): N en ejes locales, tracción positiva (§5).

        La unilateralidad está delegada al material (ver Cable2DCorot).

        Sin carga distribuida el axial es uniforme y el valor en i y j
        coincide. Con ``equivalent_load`` (vector nodal consistente de la
        carga distribuida, ejes globales) se devuelven las fuerzas de extremo
        netas ``F_int − f_eq`` proyectadas sobre el eje, distintas en i y j.
        """
        N = self.compute_legacy_output(U_global)['axial_force']
        N_i = N_j = N
        if equivalent_load is not None:
            u_e = self.get_local_displacements(U_global)
            _, F_int = self._evaluate_without_trace(u_e)
            N_i, N_j = axial_end_forces(
                F_int - np.asarray(equivalent_load, dtype=float),
                self._axis_direction(u_e),
            )
        return ElementForces(kind="cable", components={"N": np.array([N_i, N_j])})

    def internal_forces_from_nodal(self, F_e, U_global, equivalent_load=None) -> ElementForces:
        """N de extremo a partir de unas fuerzas nodales dadas: su proyección
        sobre el eje en la configuración ``U_global`` (tracción positiva)."""
        F = np.asarray(F_e, dtype=float)
        if equivalent_load is not None:
            F = F - np.asarray(equivalent_load, dtype=float)
        N_i, N_j = axial_end_forces(F, self._axis_direction(self.get_local_displacements(U_global)))
        return ElementForces(kind="cable", components={"N": np.array([N_i, N_j])})

    def compute_body_load(self, b: np.ndarray) -> np.ndarray:
        """Vector nodal consistente con ∫NᵀbA dx para cable 3D.

        Reparto exacto ``b · A · L₀ / 2`` por nodo, en cada componente global,
        sobre la geometría inicial. Ver Cable2DCorot para la justificación
        del uso de la configuración de referencia.

        Parameters
        ----------
        b : np.ndarray, shape (3,)
            Fuerza de cuerpo por unidad de volumen en ejes globales.

        Returns
        -------
        np.ndarray, shape (6,)
            ``[Fx_i, Fy_i, Fz_i, Fx_j, Fy_j, Fz_j]`` en ejes globales.
        """
        if callable(b):
            raise InvalidParameterError(
                f"{type(self).__name__}(id={self.id}): la fuerza de cuerpo como campo "
                f"b(x) {self.BODY_FORCE_FIELD_UNSUPPORTED}.")
        b = np.asarray(b, dtype=float).reshape(3)
        half = 0.5 * self.A * self.L0
        return np.array([half * b[0], half * b[1], half * b[2],
                         half * b[0], half * b[1], half * b[2]])

    def compute_mass_matrix(self, lumping: str = "consistent") -> np.ndarray:
        """Matriz de masa elemental (ADR 0009 §1, fase 2 con ``lumping="lumped"``).

        **Consistente**: análoga a Truss3D
        ``M = (ρAL₀/6) · kron([[2,1],[1,2]], I₃)``.

        **Lumped**: masa nodal uniforme ``ρAL₀/2`` por DOF traslacional.

        Returns
        -------
        np.ndarray, shape (6, 6)
        """
        validate_lumping_kwarg(lumping, type(self).__name__)
        m_e = self.material.density * self.A * self.L0
        if lumping == "lumped":
            return np.diag([0.5 * m_e] * 6)
        coef = m_e / 6.0
        I3 = np.eye(3)
        M = np.block([[2.0 * I3, I3       ],
                      [I3,       2.0 * I3]])
        return coef * M
