import math
import numpy as np
from typing import Annotated, List
from solidum.core.element import Element, validate_lumping_kwarg
from solidum.core.node import Node
from solidum.core.material import Material
from solidum.core.material import linear_tangent
from solidum.core.parameters import Positive
from solidum.elements._line import LineElementMixin
from solidum.elements._corot import CorotAxialMixin, zero_length_error
from solidum.math.geometry import chord_stretch, perpendicular_projector
from solidum.registry import ElementRegistry
from solidum.core.element_forces import axial_end_forces
from solidum.results import ElementForces
from solidum.core.errors import InvalidParameterError


class _TrussLine(LineElementMixin):
    """Campo interior de las armaduras lineales (ADR 0022, fase 4): sólo el
    desplazamiento axial ``u`` y la deformación ``ε``, lineales; la barra no
    tiene rigidez transversal."""
    LINE_FIELDS = ("u",)
    LINE_STRAINS = ("eps",)
    # La armadura reparte cada componente global de la carga con sus funciones
    # axiales (la perpendicular al eje es fuerza nodal pura, spec Truss2D §12).
    LINE_LOAD_BY_COMPONENT = True

    def _line_interpolation(self, xi):
        n, L = len(xi), self.L0
        N = np.column_stack([1.0 - xi, xi]).reshape(n, 1, 2)
        B = np.broadcast_to(np.array([[[-1.0 / L, 1.0 / L]]]), (n, 1, 2))
        return N, B

    def _load_axes(self):
        """Ejes locales de la carga en 2D: ``x'`` de i a j e ``y'`` girado 90°
        antihorario (Reglas §5). En 3D no hay ejes transversales
        (``LINE_LOAD_LOCAL_AXES = False``)."""
        e = self._reference_axis()
        if len(e) != 2:
            raise ValueError(f"{type(self).__name__}(id={self.id}): la armadura 3D no define "
                             "ejes transversales.")
        return np.array([[e[0], e[1]], [-e[1], e[0]]])

    def internal_force_axes(self, U_global):
        """Sólo el eje (la fuerza interna es axial): el corriente en las
        corotacionales, como ``internal_forces``, con su longitud corriente
        (la distancia ``s`` del archivo de diagramas, como en el marco
        corrotacional)."""
        u_e = self.get_local_displacements(U_global)
        e = np.asarray(self._axis_direction(u_e), dtype=np.float64)
        current = getattr(self, "_current_geometry", None)
        l = float(current(u_e)[0]) if current is not None else float(self.L0)
        return e[None, :], float(self.L0), l

    def _to_local(self, u_e):
        X = self._line_ends()
        e = (X[1] - X[0]) / self.L0
        d = len(e)
        return np.array([e @ u_e[:d], e @ u_e[d:]])

    def section_rigidities(self) -> np.ndarray:
        return np.array([linear_tangent(self.material) * self.A])

    def linearized_point_stresses(self, U_global: np.ndarray) -> np.ndarray:
        """``σ`` del punto único en ``U_global`` con una base capturada: su
        reevaluación por el gancho del material, que responde con la
        linealización del punto en la base (cinemática lineal; ADR 0048, paso
        C). No toca el estado: es una consulta auxiliar, por la sonda
        (``material_probe``; revisión del diff de C-i, hallazgo 11)."""
        u_e = np.asarray(self.get_local_displacements(U_global), dtype=np.float64)
        e = np.asarray(self._axis_direction(u_e), dtype=np.float64)
        k = e.size
        epsilon = float(e @ (u_e[k:2 * k] - u_e[:k])) / float(self.L0)
        sigma = self.material_probe(0, epsilon)[0]
        return np.array([[float(np.asarray(sigma, dtype=float).reshape(-1)[0])]])

    def _evaluate_without_trace(self, u_e: np.ndarray):
        """``compute_element_state(u_e)`` sin dejar huella en el trial: la
        evaluación para post-proceso no es un iterado del paso en curso."""
        snapshot = self.state.snapshot_trial()
        try:
            return self.compute_element_state(u_e)
        finally:
            self.state.restore_trial(snapshot)


class _CorotTrussLine(CorotAxialMixin):
    """Lo que comparten las armaduras corrotacionales 2D y 3D: en una
    perturbación lineal, el giro del eje en las fuerzas de extremo
    (:class:`CorotAxialMixin`) y a lo largo del elemento; y la medida del
    rango de pequeñas deformaciones."""

    def small_strain_measures(self, U_global: np.ndarray) -> dict[str, float]:
        """``axial``: |ε| de la barra (ADR 0045; spec Truss2DCorot, Diálogo
        del 2026-11-29). El rango de validez del elemento es ``|ε| ≲ 1e-2``."""
        return {"axial": abs(self._axial_strain(U_global))}

    def _perturbation_geometric_terms(self, base_forces, U_base, dU, xi, base_samples) -> dict:
        """``ΔN(ξ) = −L0·∫₀^ξ q̃_b·Δe``: el giro del eje sobre la carga del
        estado base (spec Frame2DEulerCorot §11; en 2D, ``−Δα·L0·∫q̃_y',b``).
        El de las fuerzas de extremo ya va en ``N_i``."""
        from solidum.core.element_forces import load_integral
        if base_samples is None:
            return {}
        de = self._chord_rate(U_base, self.get_local_displacements(dU))
        q_de = np.asarray(base_samples, dtype=np.float64) @ de
        Q = load_integral(self.LINE_LOAD_POINTS, q_de[:, None], xi)[:, 0]
        return {"N": -float(self.L0) * Q}


@ElementRegistry.register
class Truss2D(_TrussLine, Element):
    """
    Elemento de armadura 2D, primer orden, formulación lineal infinitesimal.

    Barra articulada que transmite únicamente fuerza axial. Régimen válido:
    pequeños desplazamientos, pequeñas rotaciones, |ε| ≲ 1e-2. Para grandes
    rotaciones con pequeña deformación usar Truss2DCorot.

    Parameters
    ----------
    element_id : int
    nodes : List[Node]
        Exactamente 2 nodos extremos.
    material : Material
        Material 1D (STRAIN_DIM=1).
    A : float
        Área de la sección transversal.
    """
    # Sin rango de pequeñas deformaciones que vigilar (ADR 0045).
    SMALL_STRAIN_MEASURES = ()
    DOF_NAMES = ['ux', 'uy']
    STRAIN_DIM = 1
    SEEDS_CHARACTERISTIC_LENGTH = True  # siembra h con _seed_characteristic_lengths
    N_INTEGRATION_POINTS = 1

    def __init__(self, element_id: int, nodes: List[Node], material: Material,
                 A: Annotated[float, Positive]):
        if len(nodes) != 2:
            raise InvalidParameterError("requiere exactamente 2 nodos.")

        self.A = A
        super().__init__(element_id, nodes, material)

        coords1 = self.nodes[0].coordinates
        coords2 = self.nodes[1].coordinates
        dx, dy = coords2[0] - coords1[0], coords2[1] - coords1[1]
        self.L0 = math.sqrt(dx**2 + dy**2)
        if self.L0 == 0.0:
            raise InvalidParameterError("la longitud del elemento no puede ser cero.")
        self.c = dx / self.L0
        self.s = dy / self.L0
        # Un único punto de integración con deformación uniforme: h = L.
        self._seed_characteristic_lengths([self.L0])

    def compute_element_state(self, u_e: np.ndarray):
        c, s, L = self.c, self.s, self.L0
        B = np.array([-c, -s, c, s]) / L
        epsilon = np.dot(B, u_e)

        sigma, E_t, new_state = self.material_response(0, epsilon)
        self.state.vars_trial[0] = new_state
        self.state.stresses_trial[0] = sigma

        d = np.array([-c, -s, c, s])
        K_e = ((E_t * self.A) / L) * np.outer(d, d)
        F_int_e = (sigma * self.A) * d
        return K_e, F_int_e

    def compute_legacy_output(self, U_global: np.ndarray) -> dict:
        """Utilidad para reportes de post-procesamiento."""
        u_e = self.get_local_displacements(U_global)
        c, s, L = self.c, self.s, self.L0
        B = np.array([-c, -s, c, s]) / L
        epsilon = np.dot(B, u_e)

        sigma, _, _ = self.material_response(0, epsilon)
        N = self.A * sigma
        return {'axial_force': N, 'stress': sigma, 'strain': epsilon}

    def _axis_direction(self, u_e: np.ndarray) -> np.ndarray:
        """Cosenos directores unitarios del eje ``i → j``."""
        return np.array([self.c, self.s])

    def compute_element_forces(self, U_global: np.ndarray,
                               equivalent_load: np.ndarray | None = None) -> ElementForces:
        """API pública (ADR 0002): N en ejes locales, tracción positiva (§5).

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
        return ElementForces(kind="truss", components={"N": np.array([N_i, N_j])})

    def internal_forces_from_nodal(self, F_e, U_global, equivalent_load=None) -> ElementForces:
        """N de extremo a partir de unas fuerzas nodales dadas: su proyección
        sobre el eje en la configuración ``U_global`` (tracción positiva)."""
        F = np.asarray(F_e, dtype=float)
        if equivalent_load is not None:
            F = F - np.asarray(equivalent_load, dtype=float)
        N_i, N_j = axial_end_forces(F, self._axis_direction(self.get_local_displacements(U_global)))
        return ElementForces(kind="truss", components={"N": np.array([N_i, N_j])})

    def compute_body_load(self, b: np.ndarray) -> np.ndarray:
        """Vector nodal consistente con la integral ∫NᵀbA dx (peso propio).

        Para una armadura recta de sección constante con funciones de forma
        lineales, el reparto es exacto: ``b · A · L / 2`` a cada nodo, en cada
        componente global. La armadura solo transmite axial; la componente
        transversal de ``b`` se traduce en fuerza nodal pura que debe ser
        equilibrada por el resto del modelo o por restricciones.

        Parameters
        ----------
        b : np.ndarray, shape (2,), o callable
            Fuerza de cuerpo por unidad de volumen en ejes globales (e.g.
            ``b = (0, -ρ·g)`` para peso propio con ``+y`` hacia arriba), o un
            campo ``b(x)`` de la posición (ADR 0022), integrado con Gauss de
            4 puntos sobre la geometría de referencia.

        Returns
        -------
        np.ndarray, shape (4,)
            ``[Fx_i, Fy_i, Fx_j, Fy_j]`` en ejes globales.
        """
        if callable(b):
            return self._field_load_by_component(b, self.A)
        b = np.asarray(b, dtype=float).reshape(2)
        half = 0.5 * self.A * self.L0
        return np.array([half * b[0], half * b[1], half * b[0], half * b[1]])

    def compute_mass_matrix(self, lumping: str = "consistent") -> np.ndarray:
        """Matriz de masa elemental (ADR 0009 §1, fase 2 con ``lumping="lumped"``).

        **Consistente** (default): masa translacional invariante rotacional
        ``M = (ρAL₀/6) · M̂`` con ``M̂ = [[2I, I], [I, 2I]]`` (``I = I₂``).
        Sale del Galerkin sobre funciones de forma lineales aplicadas
        independientemente a cada componente traslacional. La inercia
        aparece tanto en la dirección axial como en la transversal — la
        barra articulada **transmite** solo axial, pero su masa física tiene
        componente traslacional global completa. Convención canónica
        (SAP2000, OpenSees, ANSYS). Invariante a la orientación.

        **Lumped**: masa nodal uniforme ``ρAL₀/2`` por DOF traslacional. Sin
        DOFs rotacionales en la barra articulada, el lumping HRZ canónico
        coincide con la fórmula nodal directa (suma de fila / partición
        equitativa entre nodos). Diagonal e invariante a rotación.

        Parameters
        ----------
        lumping : {"consistent", "lumped"}, default "consistent"

        Returns
        -------
        np.ndarray, shape (4, 4)
            Simétrica positiva definida.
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
class Truss2DCorot(_CorotTrussLine, Truss2D):
    """
    Armadura 2D corotacional (Updated Lagrangian).

    Hereda identidad estructural de Truss2D (mismos DOFs, parámetros, material)
    y redefine la evaluación de estado para capturar grandes desplazamientos y
    rotaciones manteniendo la hipótesis de pequeña deformación (|ε| ≲ 1e-2).

    Rigidez tangente = K_M (material) + K_G (geométrica); las fuerzas internas
    se proyectan sobre la dirección corriente del eje de la barra.
    """

    # Rango de pequeñas deformaciones vigilado (ADR 0045).
    SMALL_STRAIN_MEASURES = ("axial",)
    GEOMETRICALLY_NONLINEAR = True
    LINEARIZATION = "Truss2D"

    def __init__(self, element_id: int, nodes: List[Node], material: Material,
                 A: Annotated[float, Positive]):
        super().__init__(element_id, nodes, material, A)
        c1, c2 = self.nodes[0].coordinates, self.nodes[1].coordinates
        self._dX = (c2[0] - c1[0], c2[1] - c1[1])

    def _axis_direction(self, u_e: np.ndarray) -> np.ndarray:
        _, c_t, s_t, _ = self._current_geometry(u_e, self._kinematics_flag(False))
        return np.array([c_t, s_t])

    def _corotational_geometry(self, u_e: np.ndarray):
        """Longitud, cosenos directores y alargamiento ``l − L0`` en la
        configuración corriente, con coordenadas relativas
        (:func:`~solidum.math.geometry.chord_stretch`)."""
        (dx, dy), l, elongation = chord_stretch(
            self._dX, self.L0, (u_e[2] - u_e[0], u_e[3] - u_e[1]))
        if l == 0.0:
            raise zero_length_error(self)
        return l, dx / l, dy / l, elongation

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


@ElementRegistry.register
class Truss3D(_TrussLine, Element):
    """
    Elemento de armadura 3D, primer orden, formulación lineal infinitesimal.

    Barra articulada en el espacio que transmite únicamente fuerza axial.
    Dos nodos, tres DOFs de desplazamiento por nodo. Régimen válido: pequeños
    desplazamientos, pequeñas rotaciones, |ε| ≲ 1e-2. La configuración de
    referencia es fija; no existe variante corotacional en este elemento.

    Parameters
    ----------
    element_id : int
    nodes : List[Node]
        Exactamente 2 nodos extremos. Acepta nodos con 2 ó 3 coordenadas
        (completa con z=0 si la tercera falta).
    material : Material
        Material 1D (STRAIN_DIM=1).
    A : float
        Área de la sección transversal.
    """
    # Sin rango de pequeñas deformaciones que vigilar (ADR 0045).
    SMALL_STRAIN_MEASURES = ()
    DOF_NAMES = ['ux', 'uy', 'uz']
    STRAIN_DIM = 1
    SEEDS_CHARACTERISTIC_LENGTH = True  # siembra h con _seed_characteristic_lengths
    N_INTEGRATION_POINTS = 1
    # Sin sección orientada no hay ejes transversales (spec Truss3D §12).
    LINE_LOAD_LOCAL_AXES = False

    def __init__(self, element_id: int, nodes: List[Node], material: Material,
                 A: Annotated[float, Positive]):
        if len(nodes) != 2:
            raise InvalidParameterError("requiere exactamente 2 nodos.")

        self.A = A
        super().__init__(element_id, nodes, material)

        coords1 = self.nodes[0].coordinates
        coords2 = self.nodes[1].coordinates
        # Soporte para nodos con 2 ó 3 coordenadas
        x1, y1 = coords1[0], coords1[1]
        z1 = coords1[2] if len(coords1) > 2 else 0.0
        x2, y2 = coords2[0], coords2[1]
        z2 = coords2[2] if len(coords2) > 2 else 0.0

        dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
        self.L0 = math.sqrt(dx**2 + dy**2 + dz**2)
        if self.L0 == 0.0:
            raise InvalidParameterError("la longitud del elemento no puede ser cero.")

        self.cx = dx / self.L0
        self.cy = dy / self.L0
        self.cz = dz / self.L0
        # Un único punto de integración con deformación uniforme: h = L.
        self._seed_characteristic_lengths([self.L0])

    def compute_element_state(self, u_e: np.ndarray):
        cx, cy, cz, L = self.cx, self.cy, self.cz, self.L0
        B_dir = np.array([-cx, -cy, -cz, cx, cy, cz])
        B = B_dir / L
        epsilon = np.dot(B, u_e)

        sigma, E_t, new_state = self.material_response(0, epsilon)
        self.state.vars_trial[0] = new_state
        self.state.stresses_trial[0] = sigma

        coef = (E_t * self.A) / L
        K_e = coef * np.outer(B_dir, B_dir)
        F_int_e = (sigma * self.A) * B_dir

        return K_e, F_int_e

    def compute_legacy_output(self, U_global: np.ndarray) -> dict:
        u_e = self.get_local_displacements(U_global)
        cx, cy, cz, L = self.cx, self.cy, self.cz, self.L0
        B = np.array([-cx, -cy, -cz, cx, cy, cz]) / L

        epsilon = np.dot(B, u_e)
        sigma, _, _ = self.material_response(0, epsilon)
        N = self.A * sigma
        return {'axial_force': N, 'stress': sigma, 'strain': epsilon}

    def _axis_direction(self, u_e: np.ndarray) -> np.ndarray:
        """Cosenos directores unitarios del eje ``i → j``."""
        return np.array([self.cx, self.cy, self.cz])

    def compute_element_forces(self, U_global: np.ndarray,
                               equivalent_load: np.ndarray | None = None) -> ElementForces:
        """API pública (ADR 0002): N en ejes locales, tracción positiva (§5).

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
        return ElementForces(kind="truss", components={"N": np.array([N_i, N_j])})

    def internal_forces_from_nodal(self, F_e, U_global, equivalent_load=None) -> ElementForces:
        """N de extremo a partir de unas fuerzas nodales dadas: su proyección
        sobre el eje en la configuración ``U_global`` (tracción positiva)."""
        F = np.asarray(F_e, dtype=float)
        if equivalent_load is not None:
            F = F - np.asarray(equivalent_load, dtype=float)
        N_i, N_j = axial_end_forces(F, self._axis_direction(self.get_local_displacements(U_global)))
        return ElementForces(kind="truss", components={"N": np.array([N_i, N_j])})

    def compute_body_load(self, b: np.ndarray) -> np.ndarray:
        """Vector nodal consistente con ∫NᵀbA dx para una armadura 3D.

        Reparto exacto ``b · A · L / 2`` por nodo, en cada componente global.
        Mismas consideraciones que en 2D: la componente perpendicular al eje
        de la barra es fuerza nodal pura.

        Parameters
        ----------
        b : np.ndarray, shape (3,), o callable
            Fuerza de cuerpo por unidad de volumen en ejes globales (e.g.
            ``b = (0, 0, -ρ·g)`` para peso propio con ``+z`` hacia arriba), o
            un campo ``b(x)`` de la posición (ADR 0022), integrado con Gauss
            de 4 puntos sobre la geometría de referencia.

        Returns
        -------
        np.ndarray, shape (6,)
            ``[Fx_i, Fy_i, Fz_i, Fx_j, Fy_j, Fz_j]`` en ejes globales.
        """
        if callable(b):
            return self._field_load_by_component(b, self.A)
        b = np.asarray(b, dtype=float).reshape(3)
        half = 0.5 * self.A * self.L0
        return np.array([half * b[0], half * b[1], half * b[2],
                         half * b[0], half * b[1], half * b[2]])

    def compute_mass_matrix(self, lumping: str = "consistent") -> np.ndarray:
        """Matriz de masa elemental (ADR 0009 §1, fase 2 con ``lumping="lumped"``).

        **Consistente**: versión 3D de la masa translacional de Truss2D,
        ``M = (ρAL₀/6) · kron([[2,1],[1,2]], I₃)``. Invariante rotacional.

        **Lumped**: masa nodal uniforme ``ρAL₀/2`` por DOF traslacional.
        Análogo al caso 2D — sin DOFs rotacionales en la barra articulada,
        HRZ coincide con la fórmula nodal directa. Diagonal en globales.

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


@ElementRegistry.register
class Truss3DCorot(_CorotTrussLine, Truss3D):
    """
    Armadura 3D corotacional (Updated Lagrangian).

    Hereda identidad estructural de Truss3D (mismos DOFs, parámetro A,
    contrato con el material) y redefine la evaluación de estado para
    capturar grandes desplazamientos y rotaciones en el espacio, manteniendo
    la hipótesis de pequeña deformación (|ε| ≲ 1e-2).

    Rigidez tangente = K_M (material, rango 1) + K_G (geométrica, rango 2,
    proyector perpendicular al eje corriente); fuerzas internas proyectadas
    sobre la dirección actual de la barra.
    """

    # Rango de pequeñas deformaciones vigilado (ADR 0045).
    SMALL_STRAIN_MEASURES = ("axial",)
    GEOMETRICALLY_NONLINEAR = True
    LINEARIZATION = "Truss3D"

    def __init__(self, element_id: int, nodes: List[Node], material: Material,
                 A: Annotated[float, Positive]):
        super().__init__(element_id, nodes, material, A)
        c1, c2 = self.nodes[0].coordinates, self.nodes[1].coordinates
        z1 = c1[2] if len(c1) > 2 else 0.0
        z2 = c2[2] if len(c2) > 2 else 0.0
        self._dX = (c2[0] - c1[0], c2[1] - c1[1], z2 - z1)

    def _axis_direction(self, u_e: np.ndarray) -> np.ndarray:
        _, cx, cy, cz, _ = self._current_geometry(u_e, self._kinematics_flag(False))
        return np.array([cx, cy, cz])

    def _corotational_geometry(self, u_e: np.ndarray):
        """Longitud, cosenos directores y alargamiento ``l − L0`` en la
        configuración corriente, con coordenadas relativas
        (:func:`~solidum.math.geometry.chord_stretch`)."""
        (dx, dy, dz), l, elongation = chord_stretch(
            self._dX, self.L0, (u_e[3] - u_e[0], u_e[4] - u_e[1], u_e[5] - u_e[2]))
        if l == 0.0:
            raise zero_length_error(self)
        return l, dx / l, dy / l, dz / l, elongation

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

