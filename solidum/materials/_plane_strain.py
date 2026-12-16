"""Utilidad compartida por los materiales 2D en hipótesis *plane strain*.

En deformación plana la componente ``σ_zz`` no es nula pero tampoco forma
parte del vector Voigt 2D ``[σ_xx, σ_yy, σ_xy]`` que devuelve
``compute_state``. Para recuperarla (invariantes 3D como Von Mises en el
post-proceso) hace falta el modelo constitutivo: aquí vive la fórmula
común a los materiales isótropos con descomposición
``σ = 2G·dev(ε − ε_p) + K·tr(ε − ε_p)·I`` (elástico, J2, Drucker-Prager).

Con ``a = ε − ε_p`` y ``ε_zz = 0`` se tiene ``a_zz = −ε^p_zz`` y, llamando
``λ = K − 2G/3`` al primer parámetro de Lamé,

    σ_xx + σ_yy = 2(λ + G)·(a_xx + a_yy) + 2λ·a_zz
    σ_zz        = λ·(a_xx + a_yy) + (λ + 2G)·a_zz

de donde ``a_xx + a_yy`` se despeja de las componentes en plano conocidas.
Con ``ε_p = 0`` se recupera el resultado elástico ``σ_zz = ν(σ_xx + σ_yy)``.
"""
from __future__ import annotations


def sigma_zz_plane_strain(sigma_xx: float, sigma_yy: float,
                          eps_p_zz: float, K: float, G: float) -> float:
    """``σ_zz`` en deformación plana a partir de las componentes en plano y
    de la deformación plástica fuera del plano.

    Parameters
    ----------
    sigma_xx, sigma_yy
        Componentes normales en plano del esfuerzo (Voigt 2D).
    eps_p_zz
        Componente ``zz`` de la deformación plástica (tensorial). Cero en
        materiales sin plasticidad.
    K, G
        Módulos volumétrico y de cortante del medio.
    """
    lam = K - 2.0 * G / 3.0
    a_zz = -eps_p_zz
    a_sum = (sigma_xx + sigma_yy - 2.0 * lam * a_zz) / (2.0 * (lam + G))
    return lam * a_sum + (lam + 2.0 * G) * a_zz


def weighted_principal_sum_gradient(sigma_xx, sigma_yy, sigma_xy, w1, w2):
    """``∂(w₁·σ₁ + w₂·σ₂)/∂σ`` con los pesos fijos: la derivada respecto del
    vector Voigt ``σ = [σ_xx, σ_yy, σ_xy]`` (cortante tensorial) de una suma
    ponderada de los esfuerzos principales del plano, ``σ₁,₂ = σ_m ± r`` con
    ``σ_m = (σ_xx + σ_yy)/2`` y ``r = √(((σ_xx − σ_yy)/2)² + σ_xy²)``:

        ½·(w₁ + w₂)·[1, 1, 0] + (w₁ − w₂)·[(σ_xx − σ_yy)/(4r), −(σ_xx − σ_yy)/(4r), σ_xy/r].

    Es la tangente de ``σ_zz`` de los materiales cuya fórmula fuera del plano
    pondera cada esfuerzo principal según su signo (ADR 0048 punto 4). Con
    ``w₁ = w₂`` el segundo término no existe (también con ``r = 0``); con
    ``w₁ ≠ w₂`` los dos principales tienen signo distinto y ``r > 0``.
    Precondición: con ``r = 0`` los dos principales son el mismo número y
    deben tener el mismo peso; si no, la derivada no existe y el segundo
    término se omite (no se divide por ``r``).
    Admite escalares o arreglos ``(P,)`` y devuelve ``(3,)`` o ``(P, 3)``."""
    import numpy as np
    sx = np.asarray(sigma_xx, dtype=np.float64)
    sy = np.asarray(sigma_yy, dtype=np.float64)
    sxy = np.asarray(sigma_xy, dtype=np.float64)
    w1 = np.asarray(w1, dtype=np.float64)
    w2 = np.asarray(w2, dtype=np.float64)
    r = np.hypot(0.5 * (sx - sy), sxy)
    half = 0.5 * (w1 + w2)
    dw = w1 - w2
    split = (dw != 0.0) & (r > 0.0)
    safe_r = np.where(split, r, 1.0)
    a = np.where(split, dw * (sx - sy) / (4.0 * safe_r), 0.0)
    b = np.where(split, dw * sxy / safe_r, 0.0)
    return np.stack([half + a, half - a, b], axis=-1)
