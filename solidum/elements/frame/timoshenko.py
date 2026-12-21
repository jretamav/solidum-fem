"""``Frame2DTimoshenko`` — viga 2D Timoshenko con deformación por cortante.
"""
from typing import Annotated, List

import numpy as np

from solidum.core.element import Element
from solidum.core.material import Material
from solidum.core.node import Node
from solidum.core.material import linear_tangent
from solidum.core.parameters import Positive
from solidum.elements.frame._section import FrameSectionMixin
from solidum.elements.frame._shared import (
    Frame2DLine,
    _frame2d_consistent_body_load,
    _frame2d_consistent_mass_local,
    _frame2d_forces_from_local,
    _frame2d_lumped_mass_local,
    _log,
    build_geometry_2d,
)
from solidum.registry import ElementRegistry
from solidum.results import ElementForces
from solidum.core.errors import InvalidParameterError


@ElementRegistry.register
class Frame2DTimoshenko(Frame2DLine, FrameSectionMixin, Element):
    """Marco/viga 2D basado en Timoshenko.

    Dos nodos rígidamente conectados, 3 DOFs por nodo (ux, uy, rz). Incluye
    deformación por cortante transversal; apropiado para vigas peraltadas
    o cortas (L/h ≲ 10). El factor Φ = 12·E·I/(G·A_s·L²) corrige la rigidez
    para evitar shear locking en el límite esbelto.

    Parameters
    ----------
    element_id : int
    nodes : List[Node]
        Exactamente 2 nodos extremos.
    material : Material
        Material 1D elástico lineal (``STRAIN_DIM = 1``,
        ``IS_LINEAR_ELASTIC = True``). Si expone atributo `nu`, se usa ese
        valor para el módulo de corte; en su defecto se usa el parámetro
        nu del elemento. Un material inelástico se rechaza al construir: la
        forma cerrada escalaría toda la rigidez con la ``E_t`` axial, y la
        sección por fibras de este elemento (con su cinemática de cortante)
        es la etapa 2 del ADR 0021.
    A : float
        Área de la sección transversal.
    I : float
        Momento de inercia respecto al eje perpendicular al plano (z).
    As : float
        Área efectiva de cortante.
    nu : float, optional
        Coeficiente de Poisson si el material no lo expone. Default: 0.3.
    """

    # Sin rango de pequeñas deformaciones que vigilar (ADR 0045).
    SMALL_STRAIN_MEASURES = ()
    DOF_NAMES = ['ux', 'uy', 'rz']
    STRAIN_DIM = 1
    N_INTEGRATION_POINTS = 1
    LINE_STRAINS = ("eps", "kappa_z", "gamma_y")

    def __init__(self, element_id: int, nodes: List[Node], material: Material,
                 A: Annotated[float, Positive], I: Annotated[float, Positive],
                 As: Annotated[float, Positive], nu: float | None = None):
        if len(nodes) != 2:
            raise InvalidParameterError("requiere exactamente 2 nodos.")

        self.A = A
        self.I = I
        self.As = As
        super().__init__(element_id, nodes, material)

        # Fuente del Poisson: material.nu si existe; si no, parámetro del
        # elemento. `None` distingue "no declarado" (aviso + 0.3) de un 0.3
        # declarado a propósito, que antes también disparaba el aviso.
        if hasattr(material, 'nu'):
            self.nu = material.nu
        else:
            if nu is None:
                nu = 0.3
                _log.warning(
                    f"Frame2DTimoshenko (id={element_id}): el material no expone 'nu'. "
                    f"Se usará nu={nu} (default). Especifique 'nu' en el YAML del elemento si esto es incorrecto."
                )
            self.nu = float(nu)

        self.L0, self.c, self.s, self.T = build_geometry_2d(self.nodes)

    def compute_element_state(self, u_e: np.ndarray):
        L = self.L0
        u_local = self.T @ u_e

        epsilon = (u_local[3] - u_local[0]) / L
        sigma, E_t, new_state = self.material_response(0, epsilon)
        self.state.vars_trial[0] = new_state
        self.state.stresses_trial[0] = sigma

        G = E_t / (2.0 * (1.0 + self.nu))
        # Φ = 12·E·I/(G·A_s·L²) con G = E/(2(1+ν)) ⇒ Φ = 24(1+ν)·I/(A_s·L²):
        # no depende de E_t, así que E_t = 0 (plasticidad perfecta) no divide
        # por cero (auditoría 2026-09-22).
        Phi = 24.0 * (1.0 + self.nu) * self.I / (self.As * (L**2))

        EA_L = E_t * self.A / L
        EI_L = E_t * self.I / L

        a = 12 * EI_L / (L**2 * (1 + Phi))
        b = 6 * EI_L / (L * (1 + Phi))
        c_coef = (4 + Phi) * EI_L / (1 + Phi)
        d_coef = (2 - Phi) * EI_L / (1 + Phi)

        K_local = np.array([
            [ EA_L,  0,       0, -EA_L,  0,       0],
            [    0,  a,       b,     0, -a,       b],
            [    0,  b,  c_coef,     0, -b,  d_coef],
            [-EA_L,  0,       0,  EA_L,  0,       0],
            [    0, -a,      -b,     0,  a,      -b],
            [    0,  b,  d_coef,     0, -b,  c_coef],
        ])

        F_int_local = K_local @ u_local
        # Componente axial con el σ del material. Con material elástico lineal
        # (única opción admitida, ADR 0021) coincide con la fila axial de
        # ``K_local @ u_local``.
        F_int_local[0] = -sigma * self.A
        F_int_local[3] =  sigma * self.A

        K_global = self.T.T @ K_local @ self.T
        F_int_e = self.T.T @ F_int_local
        return K_global, F_int_e

    def compute_legacy_output(self, U_global: np.ndarray) -> dict:
        u_e = self.get_local_displacements(U_global)
        _, F_int = self.compute_element_state(u_e)
        # Doble rotación ``T @ (T.T @ F_int_local)`` = identidad (T ortogonal);
        # cosmético por uniformidad del contrato. Ver H-2.8.
        F_local = self.T @ F_int

        u_local = self.T @ u_e
        epsilon = (u_local[3] - u_local[0]) / self.L0
        sigma, _, _ = self.material_response(0, epsilon)

        return {
            'axial_force': F_local[0],
            'shear_force': F_local[1],
            'moment_i': F_local[2],
            'moment_j': F_local[5],
            'stress': sigma,
            'strain': epsilon,
        }

    def compute_element_forces(self, U_global: np.ndarray,
                               equivalent_load: np.ndarray | None = None) -> ElementForces:
        """API pública (ADR 0002): N, V, M en nodos i, j, convención §5."""
        u_e = self.get_local_displacements(U_global)
        _, F_int = self.compute_element_state(u_e)
        return self.internal_forces_from_nodal(F_int, U_global, equivalent_load)

    def internal_forces_from_nodal(self, F_e, U_global, equivalent_load=None) -> ElementForces:
        """Conversión de :meth:`internal_forces` para unas fuerzas nodales dadas."""
        F_int = np.asarray(F_e, dtype=float)
        if equivalent_load is not None:
            # Fuerzas internas de extremo = fuerzas nodales − carga equivalente.
            F_int = F_int - np.asarray(equivalent_load, dtype=float)
        return _frame2d_forces_from_local(self.T @ F_int)

    def compute_body_load(self, b: np.ndarray) -> np.ndarray:
        """Vector nodal consistente con una fuerza de cuerpo ``b`` (por unidad
        de volumen), carga por unidad de longitud ``A·b``.

        Se reparte con las funciones de interdependencia del elemento
        (Friedman y Kosmatka 1993, :meth:`_line_interpolation`), las que dan
        su rigidez con la corrección ``Φ``: así se conserva la exactitud
        nodal. Con ``b`` constante coinciden con Hermite (``qL/2`` y
        ``±qL²/12``, independientes de ``Φ``) y se usa la forma cerrada de
        :func:`_frame2d_consistent_body_load`; un campo ``b(x)`` (ADR 0022)
        se integra con 4 puntos de Gauss.
        """
        if callable(b):
            return self._field_line_load(b, self.A)
        return _frame2d_consistent_body_load(b, self.A, self.L0, self.T)

    def _load_area(self) -> float:
        """Área de la fuerza de cuerpo: ``A`` (sin camino con sección)."""
        return float(self.A)

    def _phi(self) -> float:
        """``Φ = 12·EI/(G·A_s·L²) = 24(1 + ν)·I/(A_s·L²)``."""
        return 24.0 * (1.0 + self.nu) * self.I / (self.As * self.L0**2)

    def _line_interpolation(self, xi):
        """Funciones de interdependencia (Friedman y Kosmatka 1993): ``v``
        cúbica y ``θ`` cuadrática, solución exacta de la viga de Timoshenko
        sin carga; con ellas ``½∫(EI·θ'² + G·A_s·γ²) dx`` da exactamente la
        rigidez del elemento, y ``γ = v' − θ`` es constante en el elemento.
        Con ``Φ = 0`` son las de Hermite."""
        L, P = self.L0, self._phi()
        n = len(xi)
        k = 1.0 / (1.0 + P)
        Nv = k * np.column_stack([
            2 * xi**3 - 3 * xi**2 - P * xi + 1 + P,
            L * (xi**3 - (2 + P / 2) * xi**2 + (1 + P / 2) * xi),
            -2 * xi**3 + 3 * xi**2 + P * xi,
            L * (xi**3 - (1 - P / 2) * xi**2 - (P / 2) * xi)])
        Nt = k * np.column_stack([
            6 * (xi**2 - xi) / L, 3 * xi**2 - (4 + P) * xi + 1 + P,
            6 * (xi - xi**2) / L, 3 * xi**2 - (2 - P) * xi])
        dNt = k * np.column_stack([
            (12 * xi - 6) / L**2, (6 * xi - 4 - P) / L,
            (6 - 12 * xi) / L**2, (6 * xi - 2 + P) / L])
        gamma = P * k * np.array([-1.0 / L, -0.5, 1.0 / L, -0.5])
        N = np.zeros((n, 3, 6))
        B = np.zeros((n, 3, 6))
        N[:, 0, 0], N[:, 0, 3] = 1.0 - xi, xi
        N[:, 1, [1, 2, 4, 5]] = Nv
        N[:, 2, [1, 2, 4, 5]] = Nt
        B[:, 0, 0], B[:, 0, 3] = -1.0 / L, 1.0 / L
        B[:, 1, [1, 2, 4, 5]] = dNt
        B[:, 2, [1, 2, 4, 5]] = gamma
        return N, B

    def section_rigidities(self) -> np.ndarray:
        """``[EA, EI, G·A_s]`` con ``G = E/(2(1 + ν))``."""
        E = linear_tangent(self.material)
        return np.array([E * self.A, E * self.I, E / (2.0 * (1.0 + self.nu)) * self.As])

    def compute_mass_matrix(self, lumping: str = "consistent") -> np.ndarray:
        """Matriz de masa del Frame2DTimoshenko en ejes globales (ADR 0009).

        Con **inercia rotatoria** de la sección: en Timoshenko el giro es
        independiente de la pendiente y su energía cinética ``½ρIθ̇²`` no se
        desprecia (a diferencia de los marcos Euler-Bernoulli, que no la
        llevan). Se conserva esta masa hasta la etapa 2 de las fibras
        (ADR 0021).

        **Consistente**: axial lineal + flexión hermítica ``ρAL/420·H`` (la
        versión con interpolación dependiente de ``Φ`` añadiría términos
        ``O(Φ)`` que aquí se desprecian) + inercia rotatoria
        ``ρIL/6·[[2,1],[1,2]]`` en ``(rz_i, rz_j)``. Ver
        :func:`_frame2d_consistent_mass_local`.

        **Concentrada** (``"lumped"``): ``ρAL/2`` traslacional + ``ρIL/2``
        rotacional por nodo. Ver :func:`_frame2d_lumped_mass_local`.
        """
        rho = self.material.density
        rhoA, rhoI = rho * self.A, rho * self.I
        if lumping == "lumped":
            M_local = _frame2d_lumped_mass_local(rhoA, self.L0, rotary_inertia=rhoI)
        elif lumping == "consistent":
            M_local = _frame2d_consistent_mass_local(rhoA, self.L0, rotary_inertia=rhoI)
        else:
            raise NotImplementedError(
                f"Frame2DTimoshenko.compute_mass_matrix: lumping='{lumping}' "
                f"no soportado. Valores admitidos: 'consistent', 'lumped'."
            )
        return self.T.T @ M_local @ self.T
