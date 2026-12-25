"""Medidas de esfuerzo y deformación con cinemática no lineal (ADR 0046, punto 5).

Un solo punto de conversión para la salida de los sólidos en Lagrangiano total
(spec ``Quad4TL`` §14): el almacén guarda lo que devuelve el material, el
segundo esfuerzo de Piola-Kirchhoff ``S``, y la salida lo convierte aquí con el
gradiente de deformación ``F``, sin volver a evaluar el material.

- :func:`stress_measures` — Cauchy ``σ = J⁻¹·F·S·Fᵀ`` y PK2 completos, con su
  componente fuera del plano en 2D.
- :func:`almansi_strain` — deformación de Almansi ``e = F⁻ᵀ·E·F⁻¹``; en 2D,
  :func:`almansi_out_of_plane` da su componente 33 desde la ``E_33`` del
  material.
- :func:`current_angle` — ángulo de una dirección guardada en la referencia,
  llevado a la configuración deformada.
- :func:`principal_strains` — valores principales de una deformación en Voigt
  (el aviso de rango).
- :func:`linearized_stress_measures` y :func:`linearized_almansi` — las mismas
  medidas en el modelo linealizado en un estado base (spec ``NewmarkSolver``
  §3; ADR 0048, paso C): la base más su derivada direccional en el incremento.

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


def _embedded(T: np.ndarray, t33=None) -> np.ndarray:
    """``(n, 3, 3)`` con el bloque del plano de ``T`` ``(n, 2, 2)`` y ``t33``
    en la componente 33 (los demás términos fuera del plano, nulos); un
    ``(n, 3, 3)`` se devuelve tal cual."""
    if T.shape[1] == 3:
        return T
    out = np.zeros((T.shape[0], 3, 3))
    out[:, :2, :2] = T
    if t33 is not None:
        out[:, 2, 2] = t33
    return out


def linearized_stress_measures(F_b: np.ndarray, S_b: np.ndarray, dF: np.ndarray,
                               dS: np.ndarray, S33_b=None, dS33=None
                               ) -> tuple[np.ndarray, np.ndarray]:
    """Cauchy y PK2 ``(n, 6)`` del modelo linealizado en un estado base:
    ``σ_b + δσ`` y ``S_b + δS`` (spec ``NewmarkSolver`` §3; ADR 0048, paso C).

    Con ``l = δF·F_b⁻¹``:
    ``δσ = J_b⁻¹·F_b·δS·F_bᵀ + l·σ_b + σ_b·lᵀ − tr(l)·σ_b``, la derivada
    direccional de ``σ = J⁻¹·F·S·Fᵀ`` en la base. ``σ_b`` es el de
    :func:`stress_measures` con ``(F_b, S_b)``: con ``δF = 0`` y ``δS = 0`` el
    resultado es el de la base, bit a bit.

    Parameters
    ----------
    F_b, dF : (n, d, d)
        Gradiente de deformación de la base y su incremento ``∇₀δu``.
    S_b, dS : (n, 3) o (n, 6)
        PK2 de la base en Voigt y su incremento ``S_lin − S_b`` (el del
        material en ``E_b + δE``, con la ley afín del punto).
    S33_b, dS33 : (n,), opcionales
        En 2D, ``S_33`` de la base y su incremento (deformación plana; cero en
        esfuerzo plano). Los tensores del plano se embeben en 3×3 con
        ``F_33 = 1`` y ``δF_33 = 0``: la componente 33 da
        ``δσ_33 = δS_33/J − tr(l)·σ_33,b`` sin rama aparte.

    Ningún lector convierte ``S_b + δS`` con :func:`stress_measures`: perdería
    los términos de ``l`` (revisión del plan del paso C, teórico, hallazgo 2).
    """
    F_b = np.asarray(F_b, dtype=np.float64)
    dF = np.asarray(dF, dtype=np.float64)
    S_b = np.asarray(S_b, dtype=np.float64)
    dS = np.asarray(dS, dtype=np.float64)
    n = S_b.shape[0]
    two_d = S_b.shape[1] == 3
    cauchy_b, pk2_b = stress_measures(F_b, S_b, S33_b)
    s33_b = np.zeros(n) if (not two_d or S33_b is None) else np.asarray(
        S33_b, dtype=np.float64).reshape(n)
    ds33 = np.zeros(n) if (not two_d or dS33 is None) else np.asarray(
        dS33, dtype=np.float64).reshape(n)
    F3 = _embedded(F_b, 1.0)
    dF3 = _embedded(dF)
    dS3 = _embedded(_tensor_from_voigt(dS, engineering=False), ds33)
    sig_b = _embedded(_tensor_from_voigt(cauchy_b[:, [0, 1, 3]], engineering=False),
                      cauchy_b[:, 2]) if two_d else _tensor_from_voigt(cauchy_b,
                                                                         engineering=False)
    J = np.linalg.det(F_b)
    l = np.einsum("nij,njk->nik", dF3, np.linalg.inv(F3))
    tr = np.trace(l, axis1=1, axis2=2)
    d_sig = (np.einsum("nij,njk,nlk->nil", F3, dS3, F3) / J[:, None, None]
             + np.einsum("nij,njk->nik", l, sig_b) + np.einsum("nij,nkj->nik", sig_b, l)
             - tr[:, None, None] * sig_b)
    cauchy = cauchy_b + _voigt_from_tensor(d_sig, engineering=False)
    pk2 = pk2_b.copy()
    if two_d:
        pk2[:, 0] += dS[:, 0]
        pk2[:, 1] += dS[:, 1]
        pk2[:, 2] = s33_b + ds33
        pk2[:, 3] += dS[:, 2]
    else:
        pk2 += dS
    return cauchy, pk2


def linearized_almansi(F_b: np.ndarray, E_b: np.ndarray, dF: np.ndarray,
                       dE: np.ndarray) -> np.ndarray:
    """Deformación de Almansi del modelo linealizado en un estado base,
    ``e_b + δe`` en Voigt *engineering* (spec ``NewmarkSolver`` §3; ADR 0048,
    paso C), con ``l = δF·F_b⁻¹``:
    ``δe = F_b⁻ᵀ·δE·F_b⁻¹ − lᵀ·e_b − e_b·l``, la derivada direccional de
    ``e = F⁻ᵀ·E·F⁻¹``. ``e_b`` es el de :func:`almansi_strain`: con ``δF = 0`` y
    ``δE = 0``, el de la base bit a bit. En 2D, sólo las componentes del plano:
    con ``F_33 = 1`` la 33 no se acopla con ellas y va aparte, por
    :func:`almansi_out_of_plane` (``δe_33 = δE_33``, con la ``E_33`` del
    material)."""
    F_b = np.asarray(F_b, dtype=np.float64)
    dF = np.asarray(dF, dtype=np.float64)
    e_b = almansi_strain(F_b, E_b)
    Finv = np.linalg.inv(F_b)
    l = np.einsum("nij,njk->nik", dF, Finv)
    eb = _tensor_from_voigt(e_b, engineering=True)
    dEt = _tensor_from_voigt(np.asarray(dE, dtype=np.float64), engineering=True)
    d_e = (np.einsum("nji,njk,nkl->nil", Finv, dEt, Finv)
           - np.einsum("nji,njk->nik", l, eb) - np.einsum("nij,njk->nik", eb, l))
    return e_b + _voigt_from_tensor(d_e, engineering=True)


def almansi_strain(F: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Deformación de Almansi ``e = F⁻ᵀ·E·F⁻¹`` en Voigt *engineering*, con
    ``E`` de Green-Lagrange en Voigt *engineering* (``(n, 3)`` en el plano u
    ``(n, 6)``). En los ejes globales de la configuración deformada."""
    F = np.asarray(F, dtype=np.float64)
    Et = _tensor_from_voigt(E, engineering=True)
    Finv = np.linalg.inv(F)
    e = np.einsum("nji,njk,nkl->nil", Finv, Et, Finv)
    return _voigt_from_tensor(e, engineering=True)


def almansi_out_of_plane(E33) -> np.ndarray:
    """``e_33`` de Almansi en 2D desde ``E_33`` ``(n,)``: ``e_33 = F_33⁻²·E_33``
    con ``F_33 = 1``, la de todas las conversiones del plano (decisión del
    usuario del 2026-11-30, spec ``Quad4TL`` Q9 (a): espesor constante en
    esfuerzo plano; en deformación plana ``E_33 = 0``). ``E_33`` es la que da
    el material con su fórmula de fuera del plano aplicada a ``S``
    (``out_of_plane_strain``; ``NaN`` donde no la da). Con ``F_33 = 1`` la
    linealización en una base es la misma fórmula (``δe_33 = δE_33``, como
    en :func:`linearized_almansi`). Un solo punto de conversión, por elemento
    y por familias."""
    return np.array(E33, dtype=np.float64, copy=True)


def principal_strains(E: np.ndarray) -> np.ndarray:
    """Valores principales ``(n, d)`` de deformaciones en Voigt *engineering*
    (``(n, 3)`` en el plano u ``(n, 6)``), en orden creciente: la medida del
    aviso de rango de los sólidos en Lagrangiano total (spec ``Quad4TL`` §14,
    ADR 0045), la misma por elemento y por familias."""
    return np.linalg.eigvalsh(_tensor_from_voigt(np.atleast_2d(E), engineering=True))


def max_principal_strains(e6, planar) -> np.ndarray:
    """La mayor deformación principal de cada fila ``(n, 6)`` (Voigt 3D del
    proyecto ``[xx, yy, zz, xy, yz, xz]``, cortante *engineering*); en las filas
    ``planar`` (2D; un booleano o uno por fila), la del tensor del plano, sin
    ``ε_zz``. ``NaN`` en una fila con alguna componente usada que no es finita,
    sin calcularla: la función no decide qué filas aplican (una celda que no es
    de sólido, o un desbordamiento); lo dice quien escribe, con la máscara de
    sus entradas (ADR 0049, punto 12, paso 6a-ii). La función única de la
    salida (VTK por celda, nube de puntos e historia; revisión del arquitecto
    del plan del acceso a la deformación, hallazgo 9), con
    :func:`principal_strains`."""
    e6 = np.asarray(e6, dtype=float).reshape(-1, 6)
    n = e6.shape[0]
    planar = np.broadcast_to(np.asarray(planar, dtype=bool), (n,))
    out = np.full(n, np.nan)
    for flag, cols in ((True, [0, 1, 3]), (False, [0, 1, 2, 3, 4, 5])):
        rows = np.flatnonzero(planar == flag)
        if rows.size == 0:
            continue
        v = e6[np.ix_(rows, cols)]
        ok = np.all(np.isfinite(v), axis=1)
        if ok.any():
            out[rows[ok]] = principal_strains(v[ok])[:, -1]
    return out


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
