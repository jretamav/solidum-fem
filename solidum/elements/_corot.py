"""Piezas compartidas de las barras corrotacionales (armaduras y cables): el
giro de la cuerda en las fuerzas internas de una perturbación lineal
(ADR 0031; spec Frame2DEulerCorot §11, decisión del usuario del 2026-11-28).
"""
from __future__ import annotations

import numpy as np

from solidum.core.element_forces import axial_end_forces
from solidum.core.errors import InadmissibleIterateError
from solidum.math.geometry import chord_direction_rate


def zero_length_error(element) -> InadmissibleIterateError:
    """Longitud actual nula de un elemento corrotacional en un iterado: sin
    cuerda no hay marco corrotacional; es ``det F = 0`` del elemento de
    línea y tiene la misma salida que ``det F ≤ 0`` de los sólidos (spec
    ``Quad4TL`` §13): el paso se repite más corto (ADR 0049 punto 11)."""
    return InadmissibleIterateError(
        "con longitud actual nula: sus dos nodos coinciden en el iterado. "
        "La configuración del iterado no es admisible.",
        element_id=element.id, element_type=type(element).__name__)


class CorotLinearizationMixin:
    """Linealización en ``u = 0`` de los elementos corrotacionales para el
    análisis lineal (decisión del usuario del 2026-11-30, spec ``Quad4TL`` Q4;
    ADR 0046 punto 10): el elemento se comporta como su versión de cinemática
    lineal, con la geometría de la configuración inicial.

    Cada clase evalúa en ``_evaluate_state(u_e)`` y obtiene su geometría de
    ``_current_geometry(u_e)``, que devuelve la geometría corrotacional o la
    linealizada (``_reference_geometry``) según con qué cinemática se evaluó
    el estado de prueba (``state.linearized_trial``). Así la evaluación y
    todas las salidas que pasan por la geometría (fuerzas internas, ejes,
    energía) usan la misma cinemática. Con fuerzas iniciales en ``u = 0``
    (un cable pretensado) se añade el término geométrico de la linealización:
    ``f = f(v_lin) + K_σ(q₀)·u`` y ``K = K_M + K_σ(q₀)``.
    """

    def compute_element_state(self, u_e: np.ndarray):
        self.state.linearized_trial = False
        return self._evaluate_state(u_e)

    def compute_linearized_state(self, u_e: np.ndarray):
        self.state.linearized_trial = True
        K, f = self._evaluate_state(u_e)
        return self._initial_force_terms(K, f, np.asarray(u_e, dtype=np.float64))

    def _kinematics_flag(self, trial: bool) -> bool:
        """Cinemática con que se calcularon los esfuerzos del estado de prueba
        (``trial``) o del confirmado: ``True``, la linealizada."""
        return bool(self.state.linearized_trial if trial else self.linearized_kinematics)

    def _current_geometry(self, u_e: np.ndarray, linearized: bool | None = None):
        """La geometría corrotacional o la linealizada en ``u = 0``. Por
        omisión, la del estado de prueba (la evaluación); las salidas que leen
        el estado confirmado pasan su bandera."""
        if linearized is None:
            linearized = self.state.linearized_trial
        if linearized:
            return self._reference_geometry(u_e)
        return self._corotational_geometry(u_e)

    def _evaluate_without_trace(self, u_e: np.ndarray):
        """``(K_e, f_e)`` del estado confirmado en ``u_e``, con su cinemática
        (y el término de las fuerzas iniciales si es la linealizada), sin dejar
        huella en el estado de prueba (post-proceso)."""
        snapshot = self.state.snapshot_trial()
        try:
            linearized = bool(self.linearized_kinematics)
            self.state.linearized_trial = linearized
            K, f = self._evaluate_state(u_e)
            if linearized:
                K, f = self._initial_force_terms(K, f, np.asarray(u_e, dtype=np.float64))
            return K, f
        finally:
            self.state.restore_trial(snapshot)

    def _initial_force_terms(self, K, f, u_e):
        """``(K, f)`` linealizados exactos: ``K = K_M + K_σ(q₀)`` (la
        evaluación da ``K_M + K_σ(q_lin)``) y ``f + K_σ(q₀)·u``. Sin fuerzas
        iniciales, ``K = K₀ = K_M`` y ``f`` sin cambio."""
        G0, G_lin = self._geometric_stiffness_pair(f, u_e)
        return K - G_lin + G0, f + G0 @ u_e

    def _initial_force_energy(self, u_e, trial: bool) -> float:
        """``½·uᵀ·K_σ(q₀)·u`` en el estado linealizado (0 sin fuerzas
        iniciales o con el estado corrotacional): el término de segundo orden
        de la energía de las fuerzas iniciales."""
        linearized = self.state.linearized_trial if trial else self.linearized_kinematics
        if not linearized:
            return 0.0
        G0, _ = self._geometric_stiffness_pair(None, u_e)
        return 0.5 * float(u_e @ G0 @ u_e)


class CorotAxialMixin(CorotLinearizationMixin):
    """Barra corrotacional cuya fuerza interna es la proyección de sus fuerzas
    nodales sobre el eje corriente (``_axis_direction`` y
    ``_current_geometry`` de la clase, con la longitud corriente primero)."""

    def _reference_chord(self):
        """``(L, e₀, δ₀)``: longitud de la cuerda inicial, su versor y el
        alargamiento inicial (``L_geo − L₀`` de un cable pretensado; 0 en una
        barra)."""
        L = float(getattr(self, "_L_geo", self.L0))
        e0 = np.asarray(self._dX, dtype=np.float64) / L
        return L, e0, float(getattr(self, "_initial_elongation", 0.0))

    def _reference_geometry(self, u_e: np.ndarray):
        """La geometría de ``_current_geometry`` linealizada en ``u = 0``:
        longitud y cosenos de la cuerda inicial y alargamiento
        ``δ₀ + e₀·(u_j − u_i)``."""
        L, e0, d0 = self._reference_chord()
        k = e0.size
        du = np.asarray(u_e[k:2 * k], dtype=np.float64) - np.asarray(u_e[:k], dtype=np.float64)
        return (L, *e0, d0 + float(e0 @ du))

    def _geometric_stiffness_pair(self, f, u_e):
        """``(K_σ(N₀), K_σ(N_lin))`` en la cuerda inicial, con
        ``K_σ(N) = (N/L)·[[P, −P], [−P, P]]``, ``P = I − e₀e₀ᵀ``; ``N₀`` del
        alargamiento inicial con el estado confirmado y ``N_lin`` del estado
        de prueba."""
        L, e0, d0 = self._reference_chord()
        sigma0 = float(self.material_probe(0, d0 / self.L0)[0])
        k = e0.size
        P = np.eye(k) - np.outer(e0, e0)
        G = np.block([[P, -P], [-P, P]]) / L
        N_lin = self._state_stress(trial=True) * self.A
        return (sigma0 * self.A) * G, N_lin * G

    def _axial_strain(self, U_global, trial: bool = False) -> float:
        """``ε = (l − L0)/L0`` en ``U_global``, sólo cinemática (ADR 0045):
        el alargamiento de ``_current_geometry`` (el último valor, con la
        longitud corriente primero) sobre la longitud sin esfuerzo, con la
        cinemática del estado confirmado (o de prueba)."""
        u_e = self.get_local_displacements(U_global)
        return float(self._current_geometry(u_e, self._kinematics_flag(trial))[-1]) / float(self.L0)

    def _chord_rate(self, U_global, du_e) -> np.ndarray:
        """``Δe = (I − e·eᵀ)·Δd / l``: el cambio del versor del eje en la
        configuración ``U_global`` en la dirección del incremento local
        ``du_e``."""
        u_e = self.get_local_displacements(U_global)
        e = np.asarray(self._axis_direction(u_e), dtype=np.float64)
        du = np.asarray(du_e, dtype=np.float64)
        k = e.size
        length = self._current_geometry(u_e, self._kinematics_flag(False))[0]
        return chord_direction_rate(e, length, du[k:2 * k] - du[:k])

    def linearized_point_stresses(self, U_global: np.ndarray) -> np.ndarray:
        """``σ`` del punto único en el modelo linealizado en ``U_global`` sobre
        la base capturada (ADR 0048, paso C; Diálogo de la spec, Q16 (d)):
        ``ε_lin = ε_b + e_b·(Δu_j − Δu_i)/L₀``, la derivada de
        ``ε = (l − L₀)/L₀`` en la base (``L₀`` la longitud sin esfuerzo, también
        en un cable pretensado), y ``σ_lin`` la respuesta afín del material en
        ``ε_lin``, ``σ_b + E_t,b·δε`` (``material_probe``). Sin peso propio
        coincide con ``N_lin/A`` de las fuerzas internas de Taylor: el giro del
        eje no cambia ``N`` (``f_b ∥ e_b``, ``Δe ⊥ e_b``; teórico, revisión del
        plan del paso C, hallazgo 1). Con la base virgen, la cinemática
        linealizada en ``u = 0`` (spec ``Quad4TL`` Q4): ``ε = (δ₀ + e₀·Δd)/L₀``
        con la cuerda inicial, la de la evaluación linealizada (paso C-ii).
        Puro: no evalúa el elemento."""
        if self.linearized_kinematics:
            u_e = np.asarray(self.get_local_displacements(U_global), dtype=np.float64)
            eps = float(self._reference_geometry(u_e)[-1]) / float(self.L0)
            sigma = self.material_probe(0, eps)[0]
            return np.array([[float(np.asarray(sigma, dtype=float).reshape(-1)[0])]])
        du = self._base_increment(U_global)
        if du is None:
            return np.array([[self._state_stress(trial=False)]])
        geometry = self._current_geometry(self._base_displacements(), False)
        e_b = np.asarray(geometry[1:-1], dtype=np.float64)
        k = e_b.size
        L0 = float(self.L0)
        eps = float(geometry[-1]) / L0 + float(e_b @ (du[k:2 * k] - du[:k])) / L0
        sigma = self.material_probe(0, eps)[0]
        return np.array([[float(np.asarray(sigma, dtype=float).reshape(-1)[0])]])

    def _state_stress(self, trial: bool) -> float:
        """``σ`` del punto único con el estado confirmado (o de prueba): el
        que equilibró el paso, sin volver a evaluar el material (ADR 0038 §3)."""
        s = (self.state.stresses_trial if trial else self.state.stresses)[0]
        return 0.0 if s is None else float(np.asarray(s, dtype=float).reshape(-1)[0])

    def compute_stored_energy(self, U_global: np.ndarray, trial: bool = False) -> float:
        """``½·σ·ε·A·L₀`` (ADR 0038, «Enmienda del 2026-11-29»): la fuerza axial
        por el alargamiento, ``½·N·(l − L₀)``. ``½·u_e·f_e`` contaría además el
        movimiento de cuerpo rígido de la barra (con 90° de giro, 1001 veces
        la energía de una barra con ε = 1e-3). Con un cable pretensado incluye
        la energía del alargamiento inicial."""
        energy = 0.5 * self._state_stress(trial) * self._axial_strain(U_global, trial) * self.A * self.L0
        u_e = np.asarray(self.get_local_displacements(U_global), dtype=np.float64)
        return energy + self._initial_force_energy(u_e, trial)

    def compute_nodal_forces(self, U_global: np.ndarray, trial: bool = False) -> np.ndarray:
        """``f_e = N·[−e, e]`` con el eje corriente en ``U_global`` y ``N``
        del estado confirmado (o de prueba): la fuerza interna del elemento
        en ese estado, sin evaluar el material. Con el estado de un análisis
        lineal, la linealizada (con el término de la fuerza inicial)."""
        u_e = self.get_local_displacements(U_global)
        linearized = self._kinematics_flag(trial)
        e = np.asarray(self._current_geometry(u_e, linearized)[1:-1], dtype=np.float64)
        f = (self._state_stress(trial) * self.A) * np.concatenate((-e, e))
        if linearized:
            G0, _ = self._geometric_stiffness_pair(f, u_e)
            f = f + G0 @ np.asarray(u_e, dtype=np.float64)
        return f

    def internal_forces_axes_rate(self, F_e, U_global, du_e, equivalent_load=None) -> dict:
        """Giro del eje en ``internal_forces_from_nodal``: ``ΔN_i = −F_i·Δe`` y
        ``ΔN_j = F_j·Δe`` con las fuerzas nodales netas ``F_e − f_eq``. Sólo
        su parte perpendicular al eje cuenta: la carga transversal que la
        barra pasa a los nodos (peso propio)."""
        F = np.asarray(F_e, dtype=float)
        if equivalent_load is not None:
            F = F - np.asarray(equivalent_load, dtype=float)
        N_i, N_j = axial_end_forces(F, self._chord_rate(U_global, du_e))
        return {"N": np.array([N_i, N_j])}
