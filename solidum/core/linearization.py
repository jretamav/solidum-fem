"""Linealización del punto material en el estado base de un análisis de
rigidez fija (ADR 0048, puntos 4 y 5).

Un análisis de rigidez fija (estático lineal, integradores lineales, modal,
armónico, espectral) es la linealización completa del modelo en un estado base
(spec ``LinearSolver`` §1). En cada punto, la ley responde con su
linealización en ese estado y no actualiza variables internas:

- punto material σ–ε: ``σ = σ_b + D_b·(ε − ε_b)``, tangente ``D_b``;
- sección de un marco: ``s = s_b + k_b·(e − e_b)``, tangente ``k_b``;
- ley tracción–salto: ``t = t_b + T_b·(δ − δ_b)``, tangente ``T_b``, y energía
  ``ψ_b + t_b·(δ − δ_b) + ½·(δ − δ_b)ᵀ·T_b·(δ − δ_b)``;

con las variables de prueba iguales a las confirmadas, ``q_b``.

:class:`ElementLinearization` es la vista de un elemento sobre esos datos: la
leen los ganchos constitutivos de :class:`~solidum.core.element.Element` y la
instala el ensamblador (``Assembler``); la base del análisis
(``solidum.math.solvers.linearization.LinearizationBase``) no guarda
referencias a los elementos. Tiene dos modos:

- **captura**: los ganchos llaman a la ley real y registran la respuesta de
  cada punto (``(x_b, y_b, D_b)``), una por punto: la de su evaluación en el
  estado base con el estado confirmado e incremento nulo (la tangente de
  descarga del ADR 0031). Las sondas no se registran.
- **afín**: los ganchos devuelven la respuesta afín del registro del punto.

Un punto cuya ley es elástica lineal (``IS_LINEAR_ELASTIC``; una sección con
todos sus materiales elásticos lineales) no se registra: su ley real ya es su
linealización exacta, y llamarla da los mismos bits que antes (prueba bit a bit
de los modelos elásticos). Las leyes de interfaz se registran siempre.

Con una constante (``constant``), todos los puntos de material comparten el
mismo registro: la base virgen de las familias por lotes, ``(0, σ₀, D₀)`` del
material (deformación nula en ``u = 0``; consulta del teórico del 2026-12-14).
"""
from __future__ import annotations

import numpy as np


def _copy(value):
    """Copia independiente de un escalar o arreglo de la respuesta de una ley."""
    if np.ndim(value) == 0:
        return float(value)
    return np.array(value, dtype=np.float64, copy=True)


def _affine(record, x):
    """``(y_b + D_b·(x − x_b), D_b)`` del registro ``(x_b, y_b, D_b, …)``, con la
    forma de la respuesta real (escalar en 1D)."""
    x_b, y_b, D_b = record[0], record[1], record[2]
    if np.ndim(y_b) == 0:
        dx = float(np.asarray(x, dtype=np.float64).reshape(-1)[0]) - x_b
        return y_b + D_b * dx, D_b
    dx = np.asarray(x, dtype=np.float64).reshape(np.shape(x_b)) - x_b
    return y_b + D_b @ dx, D_b.copy()


def material_is_linear_elastic(material) -> bool:
    """La ley σ–ε es su propia linealización en cualquier estado."""
    return bool(getattr(material, "IS_LINEAR_ELASTIC", False))


def section_is_linear_elastic(section) -> bool:
    """La sección es su propia linealización: todos sus materiales son
    elásticos lineales (la deformación de cada fibra es lineal en ``e``)."""
    materials = section.materials()
    return bool(materials) and all(material_is_linear_elastic(m) for m in materials)


def missing_point_records(elem, view) -> list[int]:
    """Puntos del elemento cuya ley no es elástica lineal y que no dejaron su
    respuesta en la captura de ``view`` (revisión del diff del paso A,
    hallazgo 10): en modo afín responderían en silencio con la ley real."""
    from solidum.core.interface_material import InterfaceMaterial
    section = getattr(elem, "section", None)
    if section is not None:
        if section_is_linear_elastic(section):
            return []
        records = view.section
    else:
        material = getattr(elem, "material", None)
        if material is None or material_is_linear_elastic(material):
            return []
        records = view.interface if isinstance(material, InterfaceMaterial) else view.material
    return [g for g in range(elem.state.num_ip) if g not in records]


class ElementLinearization:
    """Vista de un elemento sobre la base instalada (ver el módulo).

    ``base_id`` identifica la base; ``zero_base`` dice si la base es ``u = 0``
    (entonces la cinemática del elemento es su linealización en ``u = 0``).
    """

    __slots__ = ("base_id", "zero_base", "capturing", "constant",
                 "material", "section", "interface")

    def __init__(self, base_id: int, zero_base: bool, *, capturing: bool = True,
                 constant=None):
        self.base_id = int(base_id)
        self.zero_base = bool(zero_base)
        self.capturing = bool(capturing)
        self.constant = constant
        self.material: dict = {}
        self.section: dict = {}
        self.interface: dict = {}

    def freeze(self) -> None:
        """Termina la captura: desde aquí los ganchos responden con la ley afín."""
        self.capturing = False

    # ------------------------------------------------------------------
    # Punto material σ–ε
    # ------------------------------------------------------------------

    def material_response(self, elem, g: int, strain, record: bool):
        vars_b = elem.state.vars[g]
        if not self.capturing:
            rec = self.constant if self.constant is not None else self.material.get(g)
            if rec is not None:
                sigma, D = _affine(rec, strain)
                return sigma, D, vars_b
        out = elem.material.compute_state(strain, vars_b)
        if self.capturing and record and not material_is_linear_elastic(elem.material):
            self.material[g] = (_copy(strain), _copy(out[0]), _copy(out[1]))
        return out

    # ------------------------------------------------------------------
    # Sección de un marco
    # ------------------------------------------------------------------

    def section_response(self, elem, g: int, e, law, record: bool):
        vars_b = elem.state.vars[g]
        if not self.capturing:
            rec = self.section.get(g)
            if rec is not None:
                s, k = _affine(rec, e)
                return s, k, vars_b
        out = law(e, vars_b)
        if self.capturing and record and not section_is_linear_elastic(elem.section):
            self.section[g] = (_copy(e), _copy(out[0]), _copy(out[1]))
        return out

    # ------------------------------------------------------------------
    # Ley tracción–salto
    # ------------------------------------------------------------------

    def interface_response(self, elem, g: int, jump):
        vars_b = elem.state.vars[g]
        if not self.capturing:
            rec = self.interface.get(g)
            if rec is not None:
                t, T = _affine(rec, jump)
                return t, T, vars_b
        out = elem.material.compute_traction(jump, vars_b)
        if self.capturing:
            self.interface[g] = (_copy(jump), _copy(out[0]), _copy(out[1]))
        return out

    def interface_energy(self, elem, g: int, jump, trial: bool):
        """Energía del modelo linealizado: ``ψ_b + t_b·Δδ + ½·Δδᵀ·T_b·Δδ``, con
        ``ψ_b`` la de la ley en el salto de la base con el estado confirmado.
        La bandera ``trial`` no interviene: el estado de prueba es ``q_b``."""
        rec = None if self.capturing else self.interface.get(g)
        if rec is None:
            vars_ = elem.state.vars_trial if trial else elem.state.vars
            return elem.material.stored_energy(jump, vars_[g])
        d_b, t_b, T_b = rec
        psi_b = elem.material.stored_energy(d_b, elem.state.vars[g])
        dd = np.asarray(jump, dtype=np.float64).reshape(np.shape(d_b)) - d_b
        return float(psi_b + t_b @ dd + 0.5 * dd @ (T_b @ dd))
