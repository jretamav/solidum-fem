"""``Frame2DEulerCorot`` — viga 2D Euler-Bernoulli corotacional
(Updated Lagrangian, grandes desplazamientos y rotaciones rígidas).
"""
import math
from typing import Annotated, List

import numpy as np

from solidum.core.element import Element
from solidum.core.material import Material
from solidum.core.node import Node
from solidum.core.parameters import Positive
from solidum.core.section import Section
from solidum.elements._corot import CorotLinearizationMixin, zero_length_error
from solidum.elements.frame._section import DEFAULT_N_IP, FrameSectionMixin
from solidum.math.geometry import chord_stretch
from solidum.elements.frame._shared import (
    Frame2DLine,
    _frame2d_consistent_body_load,
    _frame2d_consistent_mass_local,
    _frame2d_forces_from_local,
    _frame2d_lumped_mass_local,
)
from solidum.registry import ElementRegistry, MaterialRegistry, SectionRegistry
from solidum.results import ElementForces
from solidum.core.errors import InvalidParameterError


@ElementRegistry.register
class Frame2DEulerCorot(CorotLinearizationMixin, Frame2DLine, FrameSectionMixin, Element):
    """Marco/viga 2D Euler-Bernoulli corotacional (Updated Lagrangian).

    Dos nodos, 3 DOFs por nodo (ux, uy, rz). Captura grandes desplazamientos
    y grandes rotaciones rígidas del elemento con pequeñas deformaciones
    axiales. Rotaciones deformacionales nodales moderadas (|θ̄| ≲ 30°).

    Implementación autónoma: hereda directamente de Element, sin relación
    con Frame2DEuler ni con ningún otro elemento. La construcción de la
    cinemática corotacional se hace íntegramente dentro de la clase.

    La ley del elemento vive en el **sistema básico**
    ``v = [Δl, θ̄₁, θ̄₂]`` con fuerzas básicas ``q = [N, M₁, M₂]`` y su
    tangente ``K_ll``; la cinemática corotacional las transforma a globales
    y añade la rigidez geométrica con ``N``, ``M₁``, ``M₂``. Dos caminos
    excluyentes para la ley básica (ADR 0021):

    - ``material`` + ``A``, ``I``: forma cerrada elástica
      (``N = σA``, ``M = (EI/L₀)·[[4, 2], [2, 4]]·θ̄``). Sólo materiales
      elásticos lineales.
    - ``section`` (+ ``n_ip``): la sección se integra en ``n_ip`` puntos de
      Gauss-Legendre con ``ε₀ = Δl/L₀`` y
      ``κ_z(x) = [(6x/L₀ − 4)·θ̄₁ + (6x/L₀ − 2)·θ̄₂]/L₀`` (spec
      ``FiberSection`` §5).

    Parameters
    ----------
    element_id : int
    nodes : List[Node]
        Exactamente 2 nodos extremos.
    material : Material, optional
        Material 1D elástico lineal (``STRAIN_DIM = 1``).
    A : float, optional
        Área de la sección transversal (camino con material).
    I : float, optional
        Momento de inercia respecto al eje perpendicular al plano (camino
        con material).
    section : Section, optional
        Sección de marco; excluyente con ``material``, ``A`` e ``I``.
    n_ip : int, default 3
        Puntos de Gauss-Legendre (≥ 2); sólo con ``section``.
    """

    # Rango de pequeñas deformaciones vigilado (ADR 0045).
    SMALL_STRAIN_MEASURES = ("fiber", "fiber_lower_bound", "chord_rotation")
    DOF_NAMES = ['ux', 'uy', 'rz']
    STRAIN_DIM = 1
    SEEDS_CHARACTERISTIC_LENGTH = True  # siembra h con _seed_characteristic_lengths
    N_INTEGRATION_POINTS = 1
    GEOMETRICALLY_NONLINEAR = True
    LINEARIZATION = "Frame2DEuler"
    REFERENCE_KWARGS = {"material": MaterialRegistry, "section": SectionRegistry}
    SECTION_DIM = 2
    SECTION_RESPONSE = "response_2d"

    def __init__(self, element_id: int, nodes: List[Node], material: Material | None = None,
                 A: Annotated[float, Positive] | None = None,
                 I: Annotated[float, Positive] | None = None, *,
                 section: Section | None = None, n_ip: int = DEFAULT_N_IP):
        if len(nodes) != 2:
            raise InvalidParameterError("requiere exactamente 2 nodos.")

        self._setup_constitution(material, section, n_ip,
                                 geometry={"A": A, "I": I})
        self.A = A
        self.I = I
        super().__init__(element_id, nodes, material)

        c1 = self.nodes[0].coordinates
        c2 = self.nodes[1].coordinates
        dx0, dy0 = c2[0] - c1[0], c2[1] - c1[1]
        self._dX = (dx0, dy0)
        self.L0 = math.sqrt(dx0**2 + dy0**2)
        if self.L0 == 0.0:
            raise InvalidParameterError("la longitud del elemento no puede ser cero.")
        self.alpha0 = math.atan2(dy0, dx0)
        if self.section is not None:
            self._B_basic = self._build_basic_B()
            self._wL = self._gauss_w * self.L0
            self._seed_characteristic_lengths(self._wL)

    def _build_basic_B(self) -> np.ndarray:
        """``B_g`` (2×3) del sistema básico: ``[ε₀, κ_z(x_g)] = B_g·[Δl, θ̄₁, θ̄₂]``."""
        L0 = self.L0
        B = np.zeros((self.n_ip, 2, 3))
        for g, xi in enumerate(self._gauss_xi):
            B[g, 0, 0] = 1.0 / L0
            B[g, 1, 1] = (6.0 * xi - 4.0) / L0
            B[g, 1, 2] = (6.0 * xi - 2.0) / L0
        return B

    @staticmethod
    def _unwrap(angle: float) -> float:
        """Lleva un ángulo al intervalo (-π, π]."""
        return math.atan2(math.sin(angle), math.cos(angle))

    def _corotational_geometry(self, u_e):
        """Longitud, cosenos directores, giro de la cuerda ``α_e ∈ (−π, π]``
        y alargamiento ``l − L0`` en la configuración corriente, con
        coordenadas relativas (:func:`~solidum.math.geometry.chord_stretch`).

        El giro es el ángulo de ``dX`` a ``d = dX + du``,
        ``atan2(dX × du, dX · d)`` (``dX × d = dX × du``), sin restar dos
        ángulos absolutos: el error de redondeo es del orden de ``ε·|du|/L0``
        y no de ``ε`` por radián de orientación de la barra."""
        du_x, du_y = u_e[3] - u_e[0], u_e[4] - u_e[1]
        (dx, dy), l, elongation = chord_stretch(self._dX, self.L0, (du_x, du_y))
        if l == 0.0:
            raise zero_length_error(self)
        dX, dY = self._dX
        alpha_e = math.atan2(dX * du_y - dY * du_x, dX * dx + dY * dy)
        return l, dx / l, dy / l, alpha_e, elongation

    def _reference_geometry(self, u_e):
        """La geometría de ``_current_geometry`` linealizada en ``u = 0``
        (análisis lineal, spec Quad4TL Q4): longitud y cosenos de la cuerda
        inicial, giro ``α = (dX·Δu_y − dY·Δu_x)/L₀²`` y alargamiento
        ``(dX·Δu_x + dY·Δu_y)/L₀``."""
        du_x, du_y = u_e[3] - u_e[0], u_e[4] - u_e[1]
        dX, dY = self._dX
        L0 = self.L0
        return (L0, dX / L0, dY / L0, (dX * du_y - dY * du_x) / (L0 * L0),
                (dX * du_x + dY * du_y) / L0)

    def _sigma_stiffness(self, q):
        """``K_σ(q)`` en la cuerda inicial (la de ``_evaluate_state`` con
        ``l = L₀``)."""
        L0 = self.L0
        c, s = self._dX[0] / L0, self._dX[1] / L0
        r = np.array([-c, -s, 0, c, s, 0])
        z = np.array([-s, c, 0, s, -c, 0])
        N, M1, M2 = q
        return (N / L0) * np.outer(z, z) - ((M1 + M2) / L0 ** 2) * (np.outer(r, z) + np.outer(z, r))

    def _basic_matrix_reference(self):
        L0 = self.L0
        c, s = self._dX[0] / L0, self._dX[1] / L0
        return np.array([
            [  -c,   -s, 0,    c,    s, 0],
            [-s/L0, c/L0, 1, s/L0, -c/L0, 0],
            [-s/L0, c/L0, 0, s/L0, -c/L0, 1],
        ])

    def _geometric_stiffness_pair(self, f, u_e):
        """``(K_σ(q₀), K_σ(q_lin))`` en la cuerda inicial: ``q₀`` de las
        fuerzas básicas en ``v = 0`` con el estado confirmado (nulas en el
        caso corriente) y ``q_lin`` de ``f = B₀ᵀ·q`` (con ``f = None``, sólo
        la primera)."""
        if self.section is not None:
            _, s0 = self._section_forces_at(self._B_basic, np.zeros(3), probe=True)
            q0 = np.zeros(3)
            for g in range(self.n_ip):
                q0 += self._wL[g] * (self._B_basic[g].T @ np.asarray(s0[g], dtype=float))
        else:
            sigma0 = float(self.material_probe(0, 0.0)[0])
            q0 = np.array([sigma0 * self.A, 0.0, 0.0])
        if f is None:
            return self._sigma_stiffness(q0), None
        B0 = self._basic_matrix_reference()
        q_lin = np.linalg.lstsq(B0.T, np.asarray(f, dtype=float), rcond=None)[0]
        return self._sigma_stiffness(q0), self._sigma_stiffness(q_lin)

    def _basic_deformations(self, u_e, linearized: bool | None = None):
        """Geometría corriente y deformaciones básicas ``v = [Δl, θ̄₁, θ̄₂]``,
        con la cinemática del estado de prueba o la indicada."""
        if linearized is None:
            linearized = bool(self.state.linearized_trial)
        l, c, s, alpha_e, u_elong = self._current_geometry(u_e, linearized)
        if linearized:
            # Linealización en u = 0: θ̄ = θ − α sin envolver, como el marco
            # lineal (el giro no es un ángulo a reducir).
            return l, c, s, u_elong, u_e[2] - alpha_e, u_e[5] - alpha_e
        theta_bar_1 = self._unwrap(u_e[2] - alpha_e)
        theta_bar_2 = self._unwrap(u_e[5] - alpha_e)
        return l, c, s, u_elong, theta_bar_1, theta_bar_2

    def _basic_response(self, u_elong, theta_bar_1, theta_bar_2):
        """Fuerzas básicas ``q = [N, M₁, M₂]`` y su tangente ``K_ll`` (3×3);
        actualiza el trial."""
        if self.section is not None:
            v = np.array([u_elong, theta_bar_1, theta_bar_2])
            K_ll, F_l = self._integrate_section(self._B_basic, self._wL, v)
            return F_l, K_ll

        epsilon = u_elong / self.L0
        sigma, E_t, new_state = self.material_response(0, epsilon)
        self.state.vars_trial[0] = new_state
        self.state.stresses_trial[0] = sigma

        EA_L0 = E_t * self.A / self.L0
        EI_L0 = E_t * self.I / self.L0
        K_ll = np.array([
            [EA_L0,        0,        0],
            [    0, 4*EI_L0, 2*EI_L0],
            [    0, 2*EI_L0, 4*EI_L0],
        ])

        N  = sigma * self.A
        M1 = K_ll[1, 1] * theta_bar_1 + K_ll[1, 2] * theta_bar_2
        M2 = K_ll[2, 1] * theta_bar_1 + K_ll[2, 2] * theta_bar_2
        return np.array([N, M1, M2]), K_ll

    def small_strain_measures(self, U_global: np.ndarray) -> dict[str, float]:
        """Rango de pequeñas deformaciones (ADR 0045; specs Truss2DCorot y
        Frame2DEulerCorot, Diálogo del 2026-11-29), sólo con la cinemática:

        - ``fiber`` (con sección): la mayor |ε| de los puntos de la sección
          (``Section.strains_2d``) en los dos extremos, donde la curvatura
          ``κ(ξ) = [(6ξ − 4)·θ̄₁ + (6ξ − 2)·θ̄₂]/L₀``, lineal, es extrema;
        - ``fiber_lower_bound`` (con A e I): ``√(ε₀² + (κ·r)²)`` con
          ``r = √(I/A)`` y la mayor |κ| de los extremos. Es cota inferior de
          la fibra extrema en **toda** sección con el eje en su centroide
          (decisión del usuario del 2026-11-29): de ``I ≤ c_sup·c_inf·A``, el
          mínimo de ``máx|ε₀ − y·κ|`` sobre las secciones con esos A e I es
          ese valor, alcanzado por dos patines desiguales. Llega tarde, nunca
          en falso. ``|ε₀| + |κ|·r`` sólo lo era en secciones simétricas
          respecto del eje de flexión: en una T pasaba del valor real;
        - ``chord_rotation``: ``θ̄²/6`` con el mayor giro local, la
          deformación axial espuria del acortamiento por flexión que el
          elemento desprecia (indicador de malla)."""
        u_e = self.get_local_displacements(U_global)
        _, _, _, u_elong, t1, t2 = self._basic_deformations(u_e)
        eps0 = u_elong / self.L0
        kappas = ((-4.0 * t1 - 2.0 * t2) / self.L0, (2.0 * t1 + 4.0 * t2) / self.L0)
        out = {"chord_rotation": max(t1 * t1, t2 * t2) / 6.0}
        if self.section is not None:
            out["fiber"] = max(float(np.max(np.abs(self.section.strains_2d(np.array([eps0, k])))))
                               for k in kappas)
        else:
            r = math.sqrt(self.I / self.A)
            out["fiber_lower_bound"] = math.hypot(eps0, max(abs(k) for k in kappas) * r)
        return out

    def _evaluate_state(self, u_e):
        l, c, s, u_elong, theta_bar_1, theta_bar_2 = self._basic_deformations(u_e)
        F_l, K_ll = self._basic_response(u_elong, theta_bar_1, theta_bar_2)
        N, M1, M2 = F_l[0], F_l[1], F_l[2]

        B = np.array([
            [  -c,   -s, 0,    c,    s, 0],
            [-s/l,  c/l, 1,  s/l, -c/l, 0],
            [-s/l,  c/l, 0,  s/l, -c/l, 1],
        ])

        F_int_e = B.T @ F_l

        K_material = B.T @ K_ll @ B

        r = np.array([  -c,   -s, 0,    c,    s, 0])
        z = np.array([  -s,    c, 0,    s,   -c, 0])
        K_sigma = (N / l) * np.outer(z, z) \
                - ((M1 + M2) / (l**2)) * (np.outer(r, z) + np.outer(z, r))

        K_T = K_material + K_sigma
        return K_T, F_int_e

    def _basic_state(self, U_global: np.ndarray, trial: bool):
        """Matriz ``B`` (3×6) de la geometría corriente en ``U_global``,
        deformaciones básicas ``v`` y fuerzas básicas ``q`` del estado
        confirmado (o de prueba), con los esfuerzos guardados (ADR 0038 §3):
        con sección, ``q = Σ_g w_g·L₀·B_gᵀ·s_g`` con las ``s_g`` guardadas;
        con material, ``N = σ·A`` con la σ guardada y los momentos de la forma
        cerrada con el módulo del material. Ese módulo sí se pide al material
        (con el estado confirmado también si ``trial``): el camino con material
        sólo admite elásticos lineales (ADR 0021), así que no depende del
        estado."""
        u_e = self.get_local_displacements(U_global)
        l, c, s, u_elong, t1, t2 = self._basic_deformations(u_e, self._kinematics_flag(trial))
        v = np.array([u_elong, t1, t2])
        stresses = self.state.stresses_trial if trial else self.state.stresses
        if self.section is not None:
            q = np.zeros(3)
            for g in range(self.n_ip):
                q += self._wL[g] * (self._B_basic[g].T @ np.asarray(stresses[g], dtype=float))
        else:
            sigma = float(np.asarray(stresses[0], dtype=float).reshape(-1)[0])
            E_t = float(self.material_probe(0, u_elong / self.L0)[1])
            EI_L0 = E_t * self.I / self.L0
            q = np.array([sigma * self.A, EI_L0 * (4.0 * t1 + 2.0 * t2),
                          EI_L0 * (2.0 * t1 + 4.0 * t2)])
        B = np.array([
            [  -c,   -s, 0,    c,    s, 0],
            [-s/l,  c/l, 1,  s/l, -c/l, 0],
            [-s/l,  c/l, 0,  s/l, -c/l, 1],
        ])
        return B, v, q

    def compute_stored_energy(self, U_global: np.ndarray, trial: bool = False) -> float:
        """``½·q·v = ½·(N·Δl + M₁·θ̄₁ + M₂·θ̄₂)`` en el sistema básico (ADR 0038,
        «Enmienda del 2026-11-29»); con sección es ``½·Σ_g w_g·L₀·s_g·e_g``.
        ``½·u_e·f_e`` contaría además el movimiento de cuerpo rígido."""
        _, v, q = self._basic_state(U_global, trial)
        u_e = np.asarray(self.get_local_displacements(U_global), dtype=np.float64)
        return 0.5 * float(q @ v) + self._initial_force_energy(u_e, trial)

    def compute_nodal_forces(self, U_global: np.ndarray, trial: bool = False) -> np.ndarray:
        """``f_e = Bᵀ·q`` con la geometría corriente en ``U_global`` y ``q``
        del estado confirmado (o de prueba)."""
        B, _, q = self._basic_state(U_global, trial)
        f = B.T @ q
        if self._kinematics_flag(trial):
            # Término de las fuerzas iniciales de la linealización (q₀ ≠ 0).
            G0, _ = self._geometric_stiffness_pair(None, self.get_local_displacements(U_global))
            f = f + G0 @ np.asarray(self.get_local_displacements(U_global), dtype=np.float64)
        return f

    def compute_legacy_output(self, U_global):
        """Diccionario legado de post-proceso (no es el contrato del ADR 0002).

        Fuerzas de extremo proyectadas en el sistema corotado. Con material,
        además ``stress`` y ``strain`` axiales; con sección, ``strain``
        (``ε₀ = Δl/L₀``), ``section_deformations`` y ``section_forces``
        ``(n_ip, 2)`` en los puntos de Gauss.
        """
        u_e = self.get_local_displacements(U_global)
        l, c, s, u_elong, theta_bar_1, theta_bar_2 = self._basic_deformations(
            u_e, self._kinematics_flag(False))
        epsilon = u_elong / self.L0

        _, F_int = self._evaluate_without_trace(u_e)
        # Proyección a sistema local corotacional para separar axial/cortante
        lam2 = np.array([[c, s], [-s, c]])
        F1 = lam2 @ F_int[0:2]
        out = {
            'axial_force': F1[0],
            'shear_force': F1[1],
            'moment_i': F_int[2],
            'moment_j': F_int[5],
            'strain': epsilon,
        }
        if self.section is None:
            sigma, _, _ = self.material_response(0, epsilon)
            out['stress'] = sigma
        else:
            v = np.array([u_elong, theta_bar_1, theta_bar_2])
            e, q = self._section_forces_at(self._B_basic, v)
            out['section_deformations'] = e
            out['section_forces'] = q
        return out

    def compute_element_forces(self, U_global: np.ndarray,
                               equivalent_load: np.ndarray | None = None) -> ElementForces:
        """API pública (ADR 0002): N, V, M en nodos i, j, convención §5.

        Usa los cosenos directores de la configuración corriente (corotacional);
        el ``state`` interno ya está comprometido tras ``solve()``.
        """
        u_e = self.get_local_displacements(U_global)
        _, F_int = self._evaluate_without_trace(u_e)
        return self.internal_forces_from_nodal(F_int, U_global, equivalent_load)

    def internal_forces_from_nodal(self, F_e, U_global, equivalent_load=None) -> ElementForces:
        """Conversión de :meth:`internal_forces` para unas fuerzas nodales
        dadas, con los cosenos directores de la configuración ``U_global``."""
        # Los ejes de la cuerda corriente, en un solo lugar (ADR 0044 §1).
        lam2, _, _ = self.internal_force_axes(U_global)
        F_int = np.asarray(F_e, dtype=float)
        if equivalent_load is not None:
            # Fuerzas internas de extremo = fuerzas nodales − carga equivalente.
            F_int = F_int - np.asarray(equivalent_load, dtype=float)
        F_local = np.empty(6)
        F_local[0:2] = lam2 @ F_int[0:2]
        F_local[2]   = F_int[2]
        F_local[3:5] = lam2 @ F_int[3:5]
        F_local[5]   = F_int[5]
        return _frame2d_forces_from_local(F_local)

    def internal_forces_axes_rate(self, F_e, U_global, du_e, equivalent_load=None) -> dict:
        """Giro de los ejes de la cuerda en :meth:`internal_forces_from_nodal`
        (spec §11): con ``Δe_x' = (I − e_x'·e_x'ᵀ)·Δd / l`` y ``Δe_y'`` su giro
        de 90°, las componentes ``Δe·F`` de las fuerzas de extremo; los
        momentos no dependen de los ejes. En la convención pública,
        ``ΔN = −Δα·V`` y ``ΔV = Δα·N`` en los dos extremos."""
        from solidum.math.geometry import chord_direction_rate
        R, _, l = self.internal_force_axes(U_global)
        du = np.asarray(du_e, dtype=float)
        de_x = chord_direction_rate(R[0], l, np.array([du[3] - du[0], du[4] - du[1]]))
        dR = np.array([de_x, [-de_x[1], de_x[0]]])
        F = np.asarray(F_e, dtype=float)
        if equivalent_load is not None:
            F = F - np.asarray(equivalent_load, dtype=float)
        F_local = np.zeros(6)
        F_local[0:2] = dR @ F[0:2]
        F_local[3:5] = dR @ F[3:5]
        rate = _frame2d_forces_from_local(F_local).components
        return {"N": rate["N"], "V": rate["V"]}

    def compute_body_load(self, b: np.ndarray) -> np.ndarray:
        """Vector nodal consistente con una fuerza de cuerpo uniforme ``b``,
        evaluado en la configuración de referencia (carga por unidad de
        longitud ``A·b``; ``A = Σ A_i`` con sección).

        Para grandes rotaciones con cargas conservadoras (gravedad), la
        diferencia frente a la integración sobre la geometría corriente es
        de segundo orden y se acepta como aproximación estándar. Ver
        :func:`_frame2d_consistent_body_load`. Un campo ``b(x)`` (ADR 0022)
        se reparte en la misma configuración con las funciones de Hermite.
        """
        if callable(b):
            return self._field_line_load(b, self._axial_area())
        T = self._reference_transform()
        return _frame2d_consistent_body_load(b, self._axial_area(), self.L0, T)

    def compute_self_weight(self, g: np.ndarray) -> np.ndarray:
        """Peso propio en la configuración de referencia: ``ρA·g`` por unidad
        de longitud (``ρA = Σ ρ_i A_i`` con sección, spec §6)."""
        if self.section is None:
            return super().compute_self_weight(g)
        rhoA = self.section.mass_properties()["rhoA"]
        return _frame2d_consistent_body_load(g, rhoA, self.L0, self._reference_transform())

    def _line_transform(self) -> np.ndarray:
        """El campo interior y la carga como campo usan la geometría de
        referencia (ADR 0022)."""
        return self._reference_transform()

    def internal_force_axes(self, U_global):
        """Ejes de la cuerda corriente y su longitud ``l`` (spec §11): los de
        ``internal_forces_from_nodal``."""
        l, c, s, _, _ = self._current_geometry(self.get_local_displacements(U_global),
                                               self._kinematics_flag(False))
        return np.array([[c, s], [-s, c]]), float(self.L0), float(l)

    def _perturbation_geometric_terms(self, base_forces, U_base, dU, xi, base_samples) -> dict:
        """Términos de primer orden del diagrama de una perturbación lineal
        (spec §11) sobre la estática del tramo de sus fuerzas de extremo, que
        ya llevan el giro de la cuerda (:meth:`internal_forces_axes_rate`):

            ΔN = −Δα·L0·∫q̃_y',b,    ΔV = −Δα·L0·∫q̃_x',b,
            ΔM = Δl·[ξ·V_i,b + L0·∫(ξ−ξ')q̃_y',b] − l_b·Δα·L0·∫(ξ−ξ')q̃_x',b,

        el giro de los ejes de la carga del estado base y, en M, el
        alargamiento de los brazos y el P-Δ de esa carga; el P-Δ de las
        fuerzas de extremo, ``ξ·l_b·Δα·N_i,b``, ya va en ``V_i``. Con
        ``Δl = e_x'·Δd``, ``Δα = e_y'·Δd / l_b`` y ``Δd = Δu_j − Δu_i``, todo
        en los ejes de la cuerda del estado base."""
        from solidum.core.element_forces import load_integral, load_moment_integral
        R, L0, l_b = self.internal_force_axes(U_base)
        du = self.get_local_displacements(dU)
        dd = np.array([du[3] - du[0], du[4] - du[1]])
        dl = float(R[0] @ dd)
        dalpha = float(R[1] @ dd) / l_b
        xi = np.asarray(xi, dtype=np.float64)
        V_i = float(base_forces.components["V"][0])
        if base_samples is None:
            Q = r = np.zeros((len(xi), 2))
        else:
            local = (np.asarray(base_samples, dtype=np.float64) @ R.T)[:, :2]
            Q = load_integral(self.LINE_LOAD_POINTS, local, xi)
            r = load_moment_integral(self.LINE_LOAD_POINTS, local, xi)
        dN = -dalpha * L0 * Q[:, 1]
        dV = -dalpha * L0 * Q[:, 0]
        dM = dl * (xi * V_i + L0 * r[:, 1]) - l_b * dalpha * L0 * r[:, 0]
        return {"N": dN, "V": dV, "M": dM}

    def _reference_transform(self) -> np.ndarray:
        """Matriz de transformación 6×6 en la configuración de referencia."""
        c, s = math.cos(self.alpha0), math.sin(self.alpha0)
        return np.array([
            [ c,  s, 0, 0, 0, 0],
            [-s,  c, 0, 0, 0, 0],
            [ 0,  0, 1, 0, 0, 0],
            [ 0,  0, 0, c, s, 0],
            [ 0,  0, 0,-s, c, 0],
            [ 0,  0, 0, 0, 0, 1],
        ])

    def _linear_density(self) -> float:
        """Densidad lineal ``ρA``: ``ρ·A`` con material; ``Σρ_i A_i`` de
        ``section.mass_properties()`` con sección (spec FiberSection §6)."""
        if self.section is None:
            return self.material.density * self.A
        return self.section.mass_properties()["rhoA"]

    def compute_mass_matrix(self, lumping: str = "consistent") -> np.ndarray:
        """Matriz de masa del Frame2DEulerCorot en ejes globales (ADR 0009).

        Evaluada en la configuración de referencia (Lagrangeano total), con
        la matriz de transformación reconstruida desde ``alpha0``. La misma
        de ``Frame2DEuler``: sin inercia rotatoria de la sección
        (Euler-Bernoulli), sólo depende de ``ρA``.

        **Consistente**: axial lineal y flexión hermítica,
        :func:`_frame2d_consistent_mass_local`.

        **Concentrada** (``"lumped"``): HRZ, ``ρAL/2`` traslacional y
        ``ρAL³/78`` rotacional por nodo, :func:`_frame2d_lumped_mass_local`.
        """
        if lumping not in ("lumped", "consistent"):
            raise NotImplementedError(
                f"Frame2DEulerCorot.compute_mass_matrix: lumping='{lumping}' "
                f"no soportado. Valores admitidos: 'consistent', 'lumped'."
            )
        rhoA = self._linear_density()
        if lumping == "lumped":
            M_local = _frame2d_lumped_mass_local(rhoA, self.L0)
        else:
            M_local = _frame2d_consistent_mass_local(rhoA, self.L0)
        T = self._reference_transform()
        return T.T @ M_local @ T
