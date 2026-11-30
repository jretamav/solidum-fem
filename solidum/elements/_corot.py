"""Piezas compartidas de las barras corrotacionales (armaduras y cables): el
giro de la cuerda en las fuerzas internas de una perturbación lineal
(ADR 0031; spec Frame2DEulerCorot §11, decisión del usuario del 2026-11-28).
"""
from __future__ import annotations

import numpy as np

from solidum.core.element_forces import axial_end_forces
from solidum.math.geometry import chord_direction_rate


class CorotAxialMixin:
    """Barra corrotacional cuya fuerza interna es la proyección de sus fuerzas
    nodales sobre el eje corriente (``_axis_direction`` y
    ``_current_geometry`` de la clase, con la longitud corriente primero)."""

    def _axial_strain(self, U_global) -> float:
        """``ε = (l − L0)/L0`` en ``U_global``, sólo cinemática (ADR 0045):
        el alargamiento de ``_current_geometry`` (el último valor, con la
        longitud corriente primero) sobre la longitud sin esfuerzo."""
        u_e = self.get_local_displacements(U_global)
        return float(self._current_geometry(u_e)[-1]) / float(self.L0)

    def _chord_rate(self, U_global, dU) -> np.ndarray:
        """``Δe = (I − e·eᵀ)·Δd / l``: el cambio del versor del eje en la
        configuración ``U_global`` en la dirección ``dU``."""
        u_e = self.get_local_displacements(U_global)
        e = np.asarray(self._axis_direction(u_e), dtype=np.float64)
        du = self.get_local_displacements(dU)
        k = e.size
        return chord_direction_rate(e, self._current_geometry(u_e)[0], du[k:2 * k] - du[:k])

    def _state_stress(self, trial: bool) -> float:
        """``σ`` del punto único con el estado confirmado (o de prueba): el
        que equilibró el paso, sin volver a evaluar el material (ADR 0038 §3)."""
        s = (self.state.stresses_trial if trial else self.state.stresses)[0]
        return 0.0 if s is None else float(np.asarray(s, dtype=float).reshape(-1)[0])

    def stored_energy(self, U_global: np.ndarray, trial: bool = False) -> float:
        """``½·σ·ε·A·L₀`` (ADR 0038, «Enmienda del 2026-11-29»): la fuerza axial
        por el alargamiento, ``½·N·(l − L₀)``. ``½·u_e·f_e`` contaría además el
        movimiento de cuerpo rígido de la barra (con 90° de giro, 1001 veces
        la energía de una barra con ε = 1e-3). Con un cable pretensado incluye
        la energía del alargamiento inicial."""
        return 0.5 * self._state_stress(trial) * self._axial_strain(U_global) * self.A * self.L0

    def nodal_forces(self, U_global: np.ndarray, trial: bool = False) -> np.ndarray:
        """``f_e = N·[−e, e]`` con el eje corriente en ``U_global`` y ``N``
        del estado confirmado (o de prueba): la fuerza interna del elemento
        en ese estado, sin evaluar el material."""
        u_e = self.get_local_displacements(U_global)
        e = np.asarray(self._axis_direction(u_e), dtype=np.float64)
        return (self._state_stress(trial) * self.A) * np.concatenate((-e, e))

    def internal_forces_axes_rate(self, F_e, U_global, dU, equivalent_load=None) -> dict:
        """Giro del eje en ``internal_forces_from_nodal``: ``ΔN_i = −F_i·Δe`` y
        ``ΔN_j = F_j·Δe`` con las fuerzas nodales netas ``F_e − f_eq``. Sólo
        su parte perpendicular al eje cuenta: la carga transversal que la
        barra pasa a los nodos (peso propio)."""
        F = np.asarray(F_e, dtype=float)
        if equivalent_load is not None:
            F = F - np.asarray(equivalent_load, dtype=float)
        N_i, N_j = axial_end_forces(F, self._chord_rate(U_global, dU))
        return {"N": np.array([N_i, N_j])}
