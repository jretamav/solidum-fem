"""Kernels puntuales compartidos del camino por lotes (ADR 0014).

Todo material del catálogo que participa en el ensamblaje por lotes
expone una función ``@njit`` con la firma ``MAT_SIG`` de
``solidum.math.batch.signatures``::

    C_t = kernel(strain, S_old, S_new, params, C, sigma, C_out, flag)

Este módulo contiene el kernel de los materiales **lineales sin
historia** (elásticos isótropos, ortótropo, conducción de Fourier), que
comparten la misma operación ``σ = C·ε`` con tangente constante. Los
materiales con historia definen su adaptador junto a su return mapping,
en su propio módulo, para que la física siga viviendo en un solo sitio.
"""
from numba import njit


@njit(cache=True)
def linear_material_kernel(strain, S_old, S_new, params, C, sigma, C_out, flag):
    """``σ = C·ε``, ``C_t = C``. Sin variables internas (``n_state = 0``)."""
    n = strain.shape[0]
    for a in range(n):
        s = 0.0
        for b in range(n):
            s += C[a, b] * strain[b]
        sigma[a] = s
    return C


@njit(cache=True)
def affine_material_kernel(strain, S_old, S_new, params, C, sigma, C_out, flag):
    """Linealización de cualquier material en la base virgen de un análisis
    de rigidez fija (ADR 0048 punto 5): ``σ = σ₀ + D₀·ε`` con ``params = σ₀`` y
    ``C = D₀`` (la deformación de la base es nula), tangente ``D₀`` y las
    variables de prueba iguales a las confirmadas (no evolucionan)."""
    n = strain.shape[0]
    for a in range(n):
        s = params[a]
        for b in range(n):
            s += C[a, b] * strain[b]
        sigma[a] = s
    for k in range(S_old.shape[0]):
        S_new[k] = S_old[k]
    return C


@njit(cache=True)
def point_affine_material_kernel(strain, S_old, S_new, params, C, sigma, C_out, flag):
    """Linealización de cualquier material en una base capturada sobre una
    etapa no lineal (ADR 0048 punto 5): ``σ = σ_b + D_b·(ε − ε_b)`` con la
    fila de la base del punto ``S_old = [ε_b, σ_b, vec(D_b)]`` en el lugar de
    su fila de estado, tangente ``D_b``. No escribe variables internas
    (``S_new`` es un espacio de ancho nulo): la familia mantiene las de prueba
    iguales a las confirmadas, ``q_b``. En ``ε = ε_b`` da, bit a bit, ``σ_b`` y
    ``D_b``: la respuesta de la ley que se capturó."""
    n = strain.shape[0]
    for a in range(n):
        s = S_old[n + a]
        for b in range(n):
            d = S_old[2 * n + a * n + b]
            C_out[a, b] = d
            s += d * (strain[b] - S_old[b])
        sigma[a] = s
    return C_out
