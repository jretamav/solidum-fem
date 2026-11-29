"""Utilidades geométricas puras reutilizables entre elementos.

Funciones libres de estado, independientes de Element/Material/Solver. Sirven
de cajón único para operaciones geométricas que aparezcan duplicadas entre
módulos.
"""
from __future__ import annotations

import math

import numpy as np


def chord_stretch(dX, length: float, du):
    """Cuerda corriente de un elemento de dos nodos, su longitud y su
    alargamiento, formados con coordenadas relativas.

    Con ``dX = X_j − X_i`` la cuerda de referencia (``length = |dX|``) y
    ``du = u_j − u_i``:

        d = dX + du,    l = |d|,    l − L = du·(2·dX + du) / (l + L),

    la identidad ``l − L = (l² − L²)/(l + L)``, sin restar dos números casi
    iguales. Formar ``x = X + u`` en cada nodo y restar ``l − L`` deja en el
    alargamiento un error de redondeo del orden de ``ε·|X|`` (las
    coordenadas) y, aun en el origen, de ``ε·L``: una fuerza axial espuria
    de ``ε·EA·|X|/L`` que el piso de redondeo del criterio de convergencia
    no cubre (ADR 0007). Así el error es del orden de ``ε·|du|``.

    Parameters
    ----------
    dX : sequence of float
        Cuerda de referencia (2 ó 3 componentes).
    length : float
        ``|dX|``, la longitud de referencia que el elemento guarda.
    du : sequence of float
        Desplazamiento relativo de los extremos, mismas componentes.

    Returns
    -------
    d : tuple of float
        Cuerda corriente ``dX + du``.
    l : float
        Longitud corriente ``|d|``.
    elongation : float
        ``l − length``.
    """
    d = tuple(a + b for a, b in zip(dX, du))
    l = math.sqrt(sum(c * c for c in d))
    elongation = sum(b * (a + a + b) for a, b in zip(dX, du)) / (l + length)
    return d, l, elongation


def perpendicular_projector(unit_vec: np.ndarray) -> np.ndarray:
    """Proyector ortogonal al subespacio generado por un vector unitario.

    Devuelve la matriz :math:`\\mathbf P = \\mathbf I - \\hat{\\mathbf e}\\hat{\\mathbf e}^\\top`
    de dimensión ``(n, n)`` donde ``n = len(unit_vec)``. Aplicada a un vector
    cualquiera, le quita su componente paralela a ``unit_vec`` y deja la
    perpendicular.

    Empleado por las cinemáticas corotacionales 3D (Truss3DCorot,
    Cable3DCorot) para construir la rigidez geométrica en el plano normal
    al eje del elemento.

    Parameters
    ----------
    unit_vec : np.ndarray
        Vector director (``shape=(n,)``). Se asume unitario; si no lo es,
        la matriz seguirá siendo simétrica pero ya no será un proyector
        idempotente. La normalización es responsabilidad del que llama.

    Returns
    -------
    np.ndarray
        Matriz proyectora ``(n, n)``.
    """
    return np.eye(unit_vec.size) - np.outer(unit_vec, unit_vec)


def chord_direction_rate(unit_vec: np.ndarray, length: float, dd: np.ndarray) -> np.ndarray:
    """Derivada direccional del versor de una cuerda ``e = d/|d|`` en la
    dirección ``Δd`` (el cambio del vector cuerda ``d = x_j − x_i``):

        Δe = (I − e·eᵀ)·Δd / l,

    perpendicular a ``e``. En 2D, ``Δe = Δα·e⊥`` con ``Δα = e⊥·Δd / l`` el
    giro de la cuerda. Lo usan las fuerzas internas de una perturbación
    lineal sobre elementos corrotacionales (ADR 0031; spec Frame2DEulerCorot
    §11)."""
    e = np.asarray(unit_vec, dtype=np.float64)
    return perpendicular_projector(e) @ np.asarray(dd, dtype=np.float64) / float(length)
