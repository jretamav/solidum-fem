"""Medidas de esfuerzo y deformación con cinemática no lineal (ADR 0046, punto 5).

Un solo punto de conversión para la salida de los sólidos en Lagrangiano total
(spec ``Quad4TL`` §14): el almacén guarda lo que devuelve el material, el
segundo esfuerzo de Piola-Kirchhoff ``S``, y la salida lo convierte aquí con el
gradiente de deformación ``F``, sin volver a evaluar el material.

- :func:`stress_measures` — Cauchy ``σ = J⁻¹·F·S·Fᵀ`` y PK2 completos, con su
  componente fuera del plano en 2D.
- :func:`almansi_strain` — deformación de Almansi ``e = F⁻ᵀ·E·F⁻¹``.
- :func:`current_angle` — ángulo de una dirección guardada en la referencia,
  llevado a la configuración deformada.

Convenciones (Reglas §5): Voigt del proyecto, cortante tensorial en los
esfuerzos y *engineering* (``γ = 2ε``) en las deformaciones. Los esfuerzos se
devuelven siempre con seis componentes en el orden
``[xx, yy, zz, xy, yz, xz]`` (el de ``STRESS_COMPONENT_NAMES`` del VTK).
"""
from __future__ import annotations

import numpy as np


def _tensor_from_voigt(v: np.ndarray, engineering: bool) -> np.ndarray:
    """``(n, d, d)`` desde Voigt ``(n, 3)`` (2D) o ``(n, 6)`` (3D)."""
    v = np.asarray(v, dtype=np.float64)
    f = 0.5 if engineering else 1.0
    if v.shape[1] == 3:
        T = np.empty((v.shape[0], 2, 2))
        T[:, 0, 0] = v[:, 0]
        T[:, 1, 1] = v[:, 1]
        T[:, 0, 1] = T[:, 1, 0] = f * v[:, 2]
        return T
    T = np.empty((v.shape[0], 3, 3))
    T[:, 0, 0] = v[:, 0]
    T[:, 1, 1] = v[:, 1]
    T[:, 2, 2] = v[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = f * v[:, 3]
    T[:, 1, 2] = T[:, 2, 1] = f * v[:, 4]
    T[:, 0, 2] = T[:, 2, 0] = f * v[:, 5]
    return T


def _voigt_from_tensor(T: np.ndarray, engineering: bool) -> np.ndarray:
    """Voigt del proyecto desde ``(n, 2, 2)`` o ``(n, 3, 3)``."""
    f = 2.0 if engineering else 1.0
    if T.shape[1] == 2:
        return np.stack([T[:, 0, 0], T[:, 1, 1], f * T[:, 0, 1]], axis=1)
    return np.stack([T[:, 0, 0], T[:, 1, 1], T[:, 2, 2],
                     f * T[:, 0, 1], f * T[:, 1, 2], f * T[:, 0, 2]], axis=1)


def stress_measures(F: np.ndarray, S: np.ndarray, S33=None) -> tuple[np.ndarray, np.ndarray]:
    """Cauchy y PK2 completos en cada punto: ``(σ, S)``, cada uno ``(n, 6)``.

    Parameters
    ----------
    F : (n, d, d)
        Gradiente de deformación (en 2D, el del plano; ``F_33 = 1``).
    S : (n, 3) o (n, 6)
        PK2 en Voigt, el que guarda el material.
    S33 : (n,), opcional
        En 2D, ``S_33`` que da el material con su fórmula de fuera del plano
        aplicada a su propia medida, ``S`` (deformación plana; cero en esfuerzo
        plano). Se ignora en 3D.

    En 2D, ``J = det F`` del plano (decisión del usuario del 2026-11-30, Q9 (a):
    espesor constante en esfuerzo plano) y ``σ_33 = F_33²·S_33/J = S_33/J``.
    """
    F = np.asarray(F, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    n = S.shape[0]
    St = _tensor_from_voigt(S, engineering=False)
    J = np.linalg.det(F)
    sig = np.einsum("nij,njk,nlk->nil", F, St, F) / J[:, None, None]
    cauchy = np.zeros((n, 6))
    pk2 = np.zeros((n, 6))
    if S.shape[1] == 3:
        s33 = np.zeros(n) if S33 is None else np.asarray(S33, dtype=np.float64).reshape(n)
        cauchy[:, 0] = sig[:, 0, 0]
        cauchy[:, 1] = sig[:, 1, 1]
        cauchy[:, 2] = s33 / J
        cauchy[:, 3] = sig[:, 0, 1]
        pk2[:, 0] = S[:, 0]
        pk2[:, 1] = S[:, 1]
        pk2[:, 2] = s33
        pk2[:, 3] = S[:, 2]
        return cauchy, pk2
    return _voigt_from_tensor(sig, engineering=False), S.copy()


def almansi_strain(F: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Deformación de Almansi ``e = F⁻ᵀ·E·F⁻¹`` en Voigt *engineering*, con
    ``E`` de Green-Lagrange en Voigt *engineering* (``(n, 3)`` en el plano u
    ``(n, 6)``). En los ejes globales de la configuración deformada."""
    F = np.asarray(F, dtype=np.float64)
    Et = _tensor_from_voigt(E, engineering=True)
    Finv = np.linalg.inv(F)
    e = np.einsum("nji,njk,nkl->nil", Finv, Et, Finv)
    return _voigt_from_tensor(e, engineering=True)


def current_angle(F: np.ndarray, theta: np.ndarray, kind: str = "normal") -> np.ndarray:
    """Ángulo en la configuración deformada de una dirección guardada en la
    referencia con ángulo ``theta`` (radianes, plano xy).

    ``kind = "normal"``: la normal de un plano material, que se transforma con
    ``F⁻ᵀ`` (fórmula de Nanson; la normal de una grieta). ``kind = "line"``: una
    línea material, que se transforma con ``F``. En el plano: ``F`` ``(n, 2, 2)``
    (o el bloque del plano de un ``(n, 3, 3)``). Decisión del usuario del
    2026-11-30, Q11 (spec ``Quad4TL`` §14).
    """
    F = np.asarray(F, dtype=np.float64)[:, :2, :2]
    theta = np.asarray(theta, dtype=np.float64)
    d0 = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    if kind == "normal":
        M = np.transpose(np.linalg.inv(F), (0, 2, 1))
    elif kind == "line":
        M = F
    else:
        raise ValueError(f"current_angle: kind={kind!r}; se admiten 'normal' y 'line'.")
    d = np.einsum("nij,nj->ni", M, d0)
    # Una dirección sin sentido (±d): el ángulo en (−π/2, π/2], el intervalo
    # de los ángulos que guardan los materiales (θ = ½·atan2(…)).
    a = np.arctan2(d[:, 1], d[:, 0])
    a = np.where(a > 0.5 * np.pi, a - np.pi, a)
    return np.where(a <= -0.5 * np.pi, a + np.pi, a)
