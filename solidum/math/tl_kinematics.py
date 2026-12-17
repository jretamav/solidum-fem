"""Cinemática de Lagrangiano total por punto: núcleos compilados (ADR 0046, punto 2).

De las derivadas ``dN/dX`` del punto (las del gradiente de la referencia,
``BATCH_GRADIENT`` del elemento) y de los desplazamientos ``u_e`` a ``F``,
``J = det F``, la deformación de Green-Lagrange ``E`` en Voigt y ``B_L(F)``
(:func:`tl2d_kinematics`, :func:`tl3d_kinematics`), y la rigidez geométrica
``K_σ`` del punto (:func:`tl2d_geometric_stiffness`,
:func:`tl3d_geometric_stiffness`), y el gradiente ``∇₀u`` de un campo de
desplazamientos (:func:`tl2d_displacement_gradient`,
:func:`tl3d_displacement_gradient`; el ``δF`` de la salida del modelo
linealizado, paso 3). ``H = ∇₀u`` se forma con ``dN/dX`` y ``u``, nunca
restando posiciones (spec ``Quad4TL`` §2; lección del ADR 0007).

Son **las mismas funciones** en los dos caminos (contrato «misma función que
``compute_element_state``», ``core/element.py``): las llama el integrador por
elemento de ``elements/solid_tl/_shared.py`` y el kernel de familia de
``math/batch/_kernels_tl.py``. Viven en ``math`` y no en el paquete de los
elementos porque ``math`` no depende de ``elements`` (paso 2 del ADR 0046).
Sin firma explícita: se compilan al primer uso, así que importarlas no cuesta.
"""
from typing import Callable, NamedTuple

from numba import njit
import numpy as np


# ---------------------------------------------------------------------------
# Núcleos compilados 2D (Voigt [E_11, E_22, 2E_12]; deformación o esfuerzo
# plano: F_33 = 1 en la cinemática, spec §2).
# ---------------------------------------------------------------------------

@njit(cache=True)
def tl2d_kinematics(dN_dx, u_e, F, E, B):
    """Cinemática TL 2D de un punto: escribe ``F`` ``(2, 2)``, ``E`` ``(3,)``
    (Green-Lagrange en Voigt, cortante *engineering*) y ``B_L`` ``(3, 2n)``, y
    devuelve ``J = det F`` (del plano).

    ``dN_dx`` ``(2, n)`` son las derivadas respecto de las coordenadas de
    referencia y ``u_e`` ``(2n,)`` los desplazamientos ``[ux_1, uy_1, …]``.
    ``H_kI = Σ_a u_ak·N_a,I``; ``E = ½(H + Hᵀ + HᵀH)``. La columna del grado de
    libertad ``k`` del nodo ``a`` de ``B_L`` es ``F_kI·N_a,I`` en las filas
    normales y ``F_kI·N_a,J + F_kJ·N_a,I`` en la de cortante (spec §8)."""
    n = dN_dx.shape[1]
    H00 = 0.0
    H01 = 0.0
    H10 = 0.0
    H11 = 0.0
    for a in range(n):
        ux = u_e[2 * a]
        uy = u_e[2 * a + 1]
        d0 = dN_dx[0, a]
        d1 = dN_dx[1, a]
        H00 += ux * d0
        H01 += ux * d1
        H10 += uy * d0
        H11 += uy * d1
    F00 = 1.0 + H00
    F01 = H01
    F10 = H10
    F11 = 1.0 + H11
    F[0, 0] = F00
    F[0, 1] = F01
    F[1, 0] = F10
    F[1, 1] = F11
    E[0] = H00 + 0.5 * (H00 * H00 + H10 * H10)
    E[1] = H11 + 0.5 * (H01 * H01 + H11 * H11)
    E[2] = H01 + H10 + (H00 * H01 + H10 * H11)
    for a in range(n):
        d0 = dN_dx[0, a]
        d1 = dN_dx[1, a]
        c = 2 * a
        B[0, c] = F00 * d0
        B[0, c + 1] = F10 * d0
        B[1, c] = F01 * d1
        B[1, c + 1] = F11 * d1
        B[2, c] = F00 * d1 + F01 * d0
        B[2, c + 1] = F10 * d1 + F11 * d0
    return F00 * F11 - F01 * F10


@njit(cache=True)
def tl2d_geometric_stiffness(dN_dx, S, dV, K):
    """Suma a ``K`` ``(2n, 2n)`` la rigidez geométrica del punto,
    ``(K_σ)_{ak,bl} = δ_kl·∇₀N_a·S·∇₀N_b·dV`` con ``S = [S_11, S_22, S_12]``
    (cortante tensorial). ``S_33`` no entra: ``N_a,3 = 0`` (spec §9)."""
    n = dN_dx.shape[1]
    for a in range(n):
        g0 = S[0] * dN_dx[0, a] + S[2] * dN_dx[1, a]
        g1 = S[2] * dN_dx[0, a] + S[1] * dN_dx[1, a]
        for b in range(n):
            g = (g0 * dN_dx[0, b] + g1 * dN_dx[1, b]) * dV
            K[2 * a, 2 * b] += g
            K[2 * a + 1, 2 * b + 1] += g


# ---------------------------------------------------------------------------
# Núcleos compilados 3D (Voigt [11, 22, 33, 12, 23, 13], Reglas §5).
# ---------------------------------------------------------------------------

@njit(cache=True)
def tl3d_kinematics(dN_dx, u_e, F, E, B):
    """Cinemática TL 3D de un punto: escribe ``F`` ``(3, 3)``, ``E`` ``(6,)``
    y ``B_L`` ``(6, 3n)`` y devuelve ``J = det F``. Misma construcción que
    :func:`tl2d_kinematics`, con las filas de cortante en el orden de Voigt
    del proyecto ``(12, 23, 13)``.

    ``H`` se acumula en nueve escalares (como en 2D) y no en un arreglo: sin
    asignar memoria en cada punto, también dentro de ``prange`` (12–18 % del
    kernel por lotes de ``Hex8TL``, *medido* en la revisión del diff del paso
    2 del ADR 0046, hallazgo 2). Cada ``H_kI`` suma sobre los nodos en el
    mismo orden que antes: mismos bits."""
    n = dN_dx.shape[1]
    H00 = 0.0
    H01 = 0.0
    H02 = 0.0
    H10 = 0.0
    H11 = 0.0
    H12 = 0.0
    H20 = 0.0
    H21 = 0.0
    H22 = 0.0
    for a in range(n):
        ux = u_e[3 * a]
        uy = u_e[3 * a + 1]
        uz = u_e[3 * a + 2]
        d0 = dN_dx[0, a]
        d1 = dN_dx[1, a]
        d2 = dN_dx[2, a]
        H00 += ux * d0
        H01 += ux * d1
        H02 += ux * d2
        H10 += uy * d0
        H11 += uy * d1
        H12 += uy * d2
        H20 += uz * d0
        H21 += uz * d1
        H22 += uz * d2
    F[0, 0] = H00 + 1.0
    F[0, 1] = H01
    F[0, 2] = H02
    F[1, 0] = H10
    F[1, 1] = H11 + 1.0
    F[1, 2] = H12
    F[2, 0] = H20
    F[2, 1] = H21
    F[2, 2] = H22 + 1.0
    # (HᵀH)_IJ = Σ_k H_kI·H_kJ
    E[0] = H00 + 0.5 * (H00 * H00 + H10 * H10 + H20 * H20)
    E[1] = H11 + 0.5 * (H01 * H01 + H11 * H11 + H21 * H21)
    E[2] = H22 + 0.5 * (H02 * H02 + H12 * H12 + H22 * H22)
    E[3] = H01 + H10 + (H00 * H01 + H10 * H11 + H20 * H21)
    E[4] = H12 + H21 + (H01 * H02 + H11 * H12 + H21 * H22)
    E[5] = H02 + H20 + (H00 * H02 + H10 * H12 + H20 * H22)
    for a in range(n):
        d0 = dN_dx[0, a]
        d1 = dN_dx[1, a]
        d2 = dN_dx[2, a]
        for k in range(3):
            c = 3 * a + k
            f0 = F[k, 0]
            f1 = F[k, 1]
            f2 = F[k, 2]
            B[0, c] = f0 * d0
            B[1, c] = f1 * d1
            B[2, c] = f2 * d2
            B[3, c] = f0 * d1 + f1 * d0
            B[4, c] = f1 * d2 + f2 * d1
            B[5, c] = f0 * d2 + f2 * d0
    return (F[0, 0] * (F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1])
            - F[0, 1] * (F[1, 0] * F[2, 2] - F[1, 2] * F[2, 0])
            + F[0, 2] * (F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0]))


@njit(cache=True)
def tl3d_geometric_stiffness(dN_dx, S, dV, K):
    """Rigidez geométrica 3D del punto, con
    ``S = [S_11, S_22, S_33, S_12, S_23, S_13]``."""
    n = dN_dx.shape[1]
    for a in range(n):
        x = dN_dx[0, a]
        y = dN_dx[1, a]
        z = dN_dx[2, a]
        g0 = S[0] * x + S[3] * y + S[5] * z
        g1 = S[3] * x + S[1] * y + S[4] * z
        g2 = S[5] * x + S[4] * y + S[2] * z
        for b in range(n):
            g = (g0 * dN_dx[0, b] + g1 * dN_dx[1, b] + g2 * dN_dx[2, b]) * dV
            K[3 * a, 3 * b] += g
            K[3 * a + 1, 3 * b + 1] += g
            K[3 * a + 2, 3 * b + 2] += g


# ---------------------------------------------------------------------------
# Gradiente de un campo de desplazamientos (salida del modelo linealizado)
# ---------------------------------------------------------------------------

@njit(cache=True)
def tl2d_displacement_gradient(dN_dx, u_e, H):
    """``H = ∇₀u`` ``(2, 2)`` de un punto: ``H_kI = Σ_a u_ak·N_a,I``, sin sumar
    la identidad. Es el incremento ``δF = ∇₀δu`` de la salida del modelo
    linealizado en una base capturada (ADR 0048, paso C): formar ``F(δu)`` y
    restarle ``I`` borraría los bits de ``H`` por debajo de 1.1e-16 en la
    diagonal (revisión del arquitecto del plan del paso 3 del ADR 0046,
    hallazgo 1). Mismo orden de sumas que :func:`tl2d_kinematics`."""
    n = dN_dx.shape[1]
    H00 = 0.0
    H01 = 0.0
    H10 = 0.0
    H11 = 0.0
    for a in range(n):
        ux = u_e[2 * a]
        uy = u_e[2 * a + 1]
        d0 = dN_dx[0, a]
        d1 = dN_dx[1, a]
        H00 += ux * d0
        H01 += ux * d1
        H10 += uy * d0
        H11 += uy * d1
    H[0, 0] = H00
    H[0, 1] = H01
    H[1, 0] = H10
    H[1, 1] = H11


@njit(cache=True)
def tl3d_displacement_gradient(dN_dx, u_e, H):
    """``H = ∇₀u`` ``(3, 3)`` de un punto, como :func:`tl2d_displacement_gradient`."""
    n = dN_dx.shape[1]
    for k in range(3):
        for i in range(3):
            H[k, i] = 0.0
    for a in range(n):
        for k in range(3):
            uk = u_e[3 * a + k]
            for i in range(3):
                H[k, i] += uk * dN_dx[i, a]


class PointFunctions(NamedTuple):
    """Funciones del punto de una dimensión espacial: la cinemática TL
    (``F``, ``E``, ``B_L``, ``det F``), la rigidez geométrica ``K_σ`` y el
    gradiente de un campo de desplazamientos (``∇₀u``)."""
    kinematics: Callable
    geometric_stiffness: Callable
    displacement_gradient: Callable


# Funciones del punto por dimensión espacial: las que recibe como argumentos el
# kernel por lotes de una familia TL (nunca las importa: caché de Numba) y las
# que usa el camino por elemento.
POINT_FUNCTIONS = {
    2: PointFunctions(tl2d_kinematics, tl2d_geometric_stiffness, tl2d_displacement_gradient),
    3: PointFunctions(tl3d_kinematics, tl3d_geometric_stiffness, tl3d_displacement_gradient),
}


def point_det_F(grad, pt, X_e, u_e) -> float:
    """``det F`` de un punto, en Python: el mensaje de un elemento que el
    kernel por lotes marcó como invertido (la marca no lleva el valor). Misma
    cinemática que el kernel: el gradiente de la referencia del elemento
    (``BATCH_GRADIENT``) y :data:`POINT_FUNCTIONS`."""
    X_e = np.ascontiguousarray(X_e, dtype=np.float64)
    n, d = X_e.shape
    n_sig = 3 if d == 2 else 6
    dN = np.zeros((d, n))
    grad(np.ascontiguousarray(pt, dtype=np.float64), X_e, dN)
    F = np.zeros((d, d))
    E = np.zeros(n_sig)
    B = np.zeros((n_sig, d * n))
    kin = POINT_FUNCTIONS[d].kinematics
    return float(kin(dN, np.ascontiguousarray(u_e, dtype=np.float64), F, E, B))
