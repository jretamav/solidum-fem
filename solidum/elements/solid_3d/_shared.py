"""Utilidades compartidas por los elementos del paquete ``solidum.elements.solid_3d`` (ADR 0012).

Cinco grupos:

1. **Kinematics Numba** para los elementos lineales (Hex8, Tet4):
   :func:`_compute_kinematics_hex8`, :func:`_compute_kinematics_tet4`,
   :func:`_compute_integrands_3d`, :func:`_shape_functions_hex8`,
   :func:`_det_jacobian_hex8`, :func:`_shape_functions_tet4`.
2. **Funciones de forma y derivadas en numpy puro** para los elementos
   de orden superior 3D (sub-etapa A.ter): :func:`_N_hex20`,
   :func:`_dN_hex20`, :func:`_N_hex27`, :func:`_dN_hex27` (y, en sub-fase
   sucesiva, sus equivalentes para Tet10).
3. **Kinematics genérico de orden superior 3D**:
   :func:`_kinematics_higher_order_3d` — calcula ``B`` (6×(3·n_nodes)) y
   ``detJ`` a partir de un par ``(shape_fn, grad_fn)`` arbitrario y la
   matriz de coordenadas globales.
4. **Expansor escalar→bloque 3D** para masa traslacional:
   :func:`_expand_scalar_mass_3d`.
5. **Bases internas**: :class:`_SolidLoads3D`, las cargas distribuidas
   consistentes de los cinco sólidos 3D (constantes o campos, ADR 0022), y
   :class:`_HigherOrderSolid3D`, que comparten Hex20, Hex27 y Tet10.
   Comparte los bucles de Gauss para ``K``, ``F_int``, ``gauss_state`` y
   masa consistente. Cada subclase declara las funciones de forma, la
   cuadratura por defecto, la cuadratura específica de masa (cuando la
   del elemento subintegra), las funciones de forma 2D de cara y la
   cuadratura de cara.

Convenciones de caras (numeración y nodos locales) viven en cada
elemento como atributo de clase, no aquí.

Convención Voigt 3D del proyecto (ADR 0012, ``Reglas.md §5``):
``[ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_xz]`` con ``γ_ij = 2·ε_ij`` *engineering*.

Todos los símbolos llevan guion bajo: son privados al paquete.
"""
from typing import List

import math

import numpy as np
from numba import njit

from solidum.constants import JACOBIAN_RTOL
from solidum.core.errors import InvalidParameterError
from solidum.core.element import Element, validate_lumping_kwarg
from solidum.core.material import Material
from solidum.core.node import Node
from solidum.math.distributed_loads import body_load, face_load, face_rule
from solidum.math.integration import resolve_quadrature
from solidum.math.mass_lumping import lump_hrz
from solidum.registry import QuadratureRegistry


# ---------------------------------------------------------------------------
# Hex8 — hexaedro trilineal isoparamétrico.
# ---------------------------------------------------------------------------

@njit(cache=True)
def _jacobian_scale_3d(J):
    """Producto de las normas de las filas de ``J`` (3×3): cota de Hadamard
    de ``|det J|``. Hace adimensional el chequeo de jacobiano degenerado
    (``det J <= JACOBIAN_RTOL · escala``), invariante al sistema de unidades."""
    return (math.sqrt(J[0, 0] * J[0, 0] + J[0, 1] * J[0, 1] + J[0, 2] * J[0, 2])
            * math.sqrt(J[1, 0] * J[1, 0] + J[1, 1] * J[1, 1] + J[1, 2] * J[1, 2])
            * math.sqrt(J[2, 0] * J[2, 0] + J[2, 1] * J[2, 1] + J[2, 2] * J[2, 2]))


@njit(cache=True)
def _shape_functions_hex8(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Funciones de forma trilineales del Hex8 en (ξ, η, ζ) ∈ [-1, 1]³.

    Orden de nodos VTK_HEXAHEDRON:
        0: (-1, -1, -1)   4: (-1, -1, +1)
        1: (+1, -1, -1)   5: (+1, -1, +1)
        2: (+1, +1, -1)   6: (+1, +1, +1)
        3: (-1, +1, -1)   7: (-1, +1, +1)
    """
    N = np.zeros(8, dtype=np.float64)
    xi_sign = (-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
    eta_sign = (-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0)
    zeta_sign = (-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0)
    for i in range(8):
        N[i] = 0.125 * (1.0 + xi_sign[i] * xi) \
                     * (1.0 + eta_sign[i] * eta) \
                     * (1.0 + zeta_sign[i] * zeta)
    return N


@njit(cache=True)
def _dN_hex8(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Derivadas naturales ``(3, 8)`` de las funciones de forma trilineales."""
    xi_sign = (-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
    eta_sign = (-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0)
    zeta_sign = (-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0)

    dN_dxi = np.zeros((3, 8), dtype=np.float64)
    for i in range(8):
        sx = xi_sign[i]
        sy = eta_sign[i]
        sz = zeta_sign[i]
        dN_dxi[0, i] = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta)
        dN_dxi[1, i] = 0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta)
        dN_dxi[2, i] = 0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta)
    return dN_dxi


@njit(cache=True)
def _grad3d_core(dN_dxi, coords, dN_dx):
    """Núcleo 3D común: de las derivadas naturales ``(3, n)`` y las
    coordenadas ``(n, 3)`` a las derivadas globales ``dN_dx`` ``(3, n)``,
    escritas in situ. Devuelve ``det J``.

    **No lanza.** Si el jacobiano degenera (chequeo relativo de Hadamard,
    ``JACOBIAN_RTOL``) devuelve un valor ``≤ 0`` y deja ``dN_dx`` sin
    escribir (ver ``_grad2d_core``: la señal viaja en el retorno para que
    el núcleo sirva dentro de un bucle ``prange``).

    Única implementación del jacobiano 3×3 (inversa por cofactores):
    la comparten los sólidos 3D lineales y de orden superior, el
    ``Hex8Thermal`` y los kernels por lotes (ADR 0014).
    """
    n = dN_dxi.shape[1]
    J00 = 0.0; J01 = 0.0; J02 = 0.0
    J10 = 0.0; J11 = 0.0; J12 = 0.0
    J20 = 0.0; J21 = 0.0; J22 = 0.0
    for i in range(n):
        d0 = dN_dxi[0, i]
        d1 = dN_dxi[1, i]
        d2 = dN_dxi[2, i]
        x = coords[i, 0]
        y = coords[i, 1]
        z = coords[i, 2]
        J00 += d0 * x; J01 += d0 * y; J02 += d0 * z
        J10 += d1 * x; J11 += d1 * y; J12 += d1 * z
        J20 += d2 * x; J21 += d2 * y; J22 += d2 * z

    # det(J) por expansión de la primera fila.
    detJ = (
        J00 * (J11 * J22 - J12 * J21)
        - J01 * (J10 * J22 - J12 * J20)
        + J02 * (J10 * J21 - J11 * J20)
    )
    scale = (math.sqrt(J00 * J00 + J01 * J01 + J02 * J02)
             * math.sqrt(J10 * J10 + J11 * J11 + J12 * J12)
             * math.sqrt(J20 * J20 + J21 * J21 + J22 * J22))
    # ``not … >``: un det J no finito (geometría no finita) es también
    # degenerado, como en la cinemática TL (ADR 0049, paso 3b).
    if not detJ > JACOBIAN_RTOL * scale:
        return detJ if detJ <= 0.0 else 0.0

    # Inversa 3×3 por cofactores.
    i00 = (J11 * J22 - J12 * J21) / detJ
    i01 = -(J01 * J22 - J02 * J21) / detJ
    i02 = (J01 * J12 - J02 * J11) / detJ
    i10 = -(J10 * J22 - J12 * J20) / detJ
    i11 = (J00 * J22 - J02 * J20) / detJ
    i12 = -(J00 * J12 - J02 * J10) / detJ
    i20 = (J10 * J21 - J11 * J20) / detJ
    i21 = -(J00 * J21 - J01 * J20) / detJ
    i22 = (J00 * J11 - J01 * J10) / detJ

    for i in range(n):
        d0 = dN_dxi[0, i]
        d1 = dN_dxi[1, i]
        d2 = dN_dxi[2, i]
        dN_dx[0, i] = i00 * d0 + i01 * d1 + i02 * d2
        dN_dx[1, i] = i10 * d0 + i11 * d1 + i12 * d2
        dN_dx[2, i] = i20 * d0 + i21 * d1 + i22 * d2
    return detJ


@njit(cache=True)
def _grad3d_from_dN(dN_dxi, coords, dN_dx):
    """``_grad3d_core`` que lanza ``ValueError`` si el jacobiano degenera.
    Es la versión del camino por elemento."""
    detJ = _grad3d_core(dN_dxi, coords, dN_dx)
    if detJ <= 0.0:
        raise ValueError(
            "Jacobiano negativo o cero detectado en un elemento 3D. Revisa la "
            "conectividad (orden VTK, volumen positivo) o la distorsión."
        )
    return detJ


@njit(cache=True)
def _kin3d_core(dN_dxi, coords, B):
    """Núcleo mecánico 3D: rellena ``B`` ``(6, 3n)`` en Voigt 6D del
    proyecto ``[xx, yy, zz, xy, yz, xz]`` y devuelve ``det J``. No lanza:
    con jacobiano degenerado devuelve ``≤ 0`` y no escribe ``B``."""
    n = dN_dxi.shape[1]
    dN_dx = np.empty((3, n), dtype=np.float64)
    detJ = _grad3d_core(dN_dxi, coords, dN_dx)
    if detJ <= 0.0:
        return detJ
    for a in range(6):
        for j in range(3 * n):
            B[a, j] = 0.0
    for i in range(n):
        bx = dN_dx[0, i]
        by = dN_dx[1, i]
        bz = dN_dx[2, i]
        c0 = 3 * i
        B[0, c0]     = bx
        B[1, c0 + 1] = by
        B[2, c0 + 2] = bz
        # γ_xy
        B[3, c0]     = by
        B[3, c0 + 1] = bx
        # γ_yz
        B[4, c0 + 1] = bz
        B[4, c0 + 2] = by
        # γ_xz
        B[5, c0]     = bz
        B[5, c0 + 2] = bx
    return detJ


@njit(cache=True)
def _kin3d_from_dN(dN_dxi, coords, B):
    """``_kin3d_core`` que lanza ``ValueError`` si el jacobiano degenera.
    Es la versión del camino por elemento."""
    detJ = _kin3d_core(dN_dxi, coords, B)
    if detJ <= 0.0:
        raise ValueError(
            "Jacobiano negativo o cero detectado en un elemento 3D. Revisa la "
            "conectividad (orden VTK, volumen positivo) o la distorsión."
        )
    return detJ


@njit(cache=True)
def _compute_kinematics_hex8(xi: float, eta: float, zeta: float,
                             coords: np.ndarray):
    """Calcula B (6×24) y det(J) del Hex8 en (ξ, η, ζ).

    ``coords`` es la matriz 8×3 de coordenadas globales de los nodos
    en orden VTK. Devuelve la matriz B en convención Voigt 6D del
    proyecto (ADR 0012) y el determinante del Jacobiano.
    """
    B = np.empty((6, 24), dtype=np.float64)
    detJ = _kin3d_from_dN(_dN_hex8(xi, eta, zeta), coords, B)
    return B, detJ


@njit(cache=True)
def _batch_kin_hex8(pt, coords, B):
    """``BATCH_KINEMATICS`` del Hex8 (firma ``KIN_SIG``, ADR 0014)."""
    return _kin3d_core(_dN_hex8(pt[0], pt[1], pt[2]), coords, B)


@njit(cache=True)
def _compute_gradient_kinematics_hex8(xi: float, eta: float, zeta: float,
                                      coords: np.ndarray):
    """Gradiente de las funciones de forma del Hex8 en globales.

    Devuelve ``(dN_dx, detJ)`` con ``dN_dx`` de forma ``(3, 8)``: es la
    matriz ``B`` de un problema de campo escalar (conducción de calor),
    donde ``∇T = B·T_e``.

    Misma materia prima que ``_compute_kinematics_hex8`` usa para el
    problema mecánico; allí las derivadas se reordenan en la matriz
    ``(6, 24)`` de Voigt, aquí se usan directas. Comparten
    ``_grad3d_from_dN`` para no duplicar el jacobiano 3×3 ni su inversión
    por cofactores.
    """
    dN_dx = np.empty((3, 8), dtype=np.float64)
    detJ = _grad3d_from_dN(_dN_hex8(xi, eta, zeta), coords, dN_dx)
    return dN_dx, detJ


@njit(cache=True)
def _batch_grad_hex8(pt, coords, B):
    """``BATCH_KINEMATICS`` del Hex8Thermal: ``B`` es ``(3, 8)``."""
    return _grad3d_core(_dN_hex8(pt[0], pt[1], pt[2]), coords, B)


@njit(cache=True)
def _det_jacobian_hex8(xi: float, eta: float, zeta: float,
                       coords: np.ndarray) -> float:
    """Solo det(J) del Hex8 (para body load, cuando B no se necesita)."""
    xi_sign = (-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
    eta_sign = (-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0)
    zeta_sign = (-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0)

    dN_dxi = np.zeros((3, 8), dtype=np.float64)
    for i in range(8):
        sx = xi_sign[i]
        sy = eta_sign[i]
        sz = zeta_sign[i]
        dN_dxi[0, i] = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta)
        dN_dxi[1, i] = 0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta)
        dN_dxi[2, i] = 0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta)

    J = dN_dxi @ coords
    detJ = (
        J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
        - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
        + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0])
    )
    return detJ


# ---------------------------------------------------------------------------
# Tet4 — tetraedro lineal (CST 3D).
# ---------------------------------------------------------------------------

@njit(cache=True)
def _shape_functions_tet4(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Funciones de forma lineales del Tet4 en coordenadas baricéntricas.

    Vértices del tetraedro de referencia:
        0: (0, 0, 0)
        1: (1, 0, 0)
        2: (0, 1, 0)
        3: (0, 0, 1)
    """
    N = np.zeros(4, dtype=np.float64)
    N[0] = 1.0 - xi - eta - zeta
    N[1] = xi
    N[2] = eta
    N[3] = zeta
    return N


# Derivadas constantes de N_i en coordenadas naturales:
# ∂N_1/∂(ξ,η,ζ) = (-1, -1, -1), ∂N_2 = (1, 0, 0), ∂N_3 = (0, 1, 0), ∂N_4 = (0, 0, 1).
_DN_TET4 = np.array([[-1.0, 1.0, 0.0, 0.0],
                     [-1.0, 0.0, 1.0, 0.0],
                     [-1.0, 0.0, 0.0, 1.0]])


@njit(cache=True)
def _compute_kinematics_tet4(coords: np.ndarray):
    """Calcula B (6×12) y det(J) del Tet4. Ambos constantes sobre el elemento.

    ``coords`` es la matriz 4×3 de coordenadas globales de los nodos.
    Devuelve B en convención Voigt 6D y det(J) = 6·V_e con V_e el volumen
    del tetraedro.
    """
    B = np.empty((6, 12), dtype=np.float64)
    detJ = _kin3d_from_dN(_DN_TET4, coords, B)
    return B, detJ


@njit(cache=True)
def _batch_kin_tet4(pt, coords, B):
    """``BATCH_KINEMATICS`` del Tet4 (el punto natural no interviene)."""
    return _kin3d_core(_DN_TET4, coords, B)


# ---------------------------------------------------------------------------
# Integrandos 3D — comunes a Hex8, Tet4.
# ---------------------------------------------------------------------------

@njit(cache=True)
def _compute_integrands_3d(B: np.ndarray, C: np.ndarray, sigma: np.ndarray,
                           detJ: float, w: float):
    """Contribuciones K_contrib y F_contrib de un punto de Gauss 3D.

    Sin thickness: el volumen ya está incluido en detJ·w.
    """
    factor = detJ * w
    K_contrib = B.T @ C @ B * factor
    F_contrib = B.T @ sigma * factor
    return K_contrib, F_contrib


# ---------------------------------------------------------------------------
# Hex20 — hexaedro serendípito 3D de orden 2 (20 nodos).
#
# Numeración VTK_QUADRATIC_HEXAHEDRON:
#   0-7   : vértices (idéntico Hex8)
#   8-11  : medios de aristas de la cara inferior (z=-1)
#             8 entre (0,1), 9 entre (1,2), 10 entre (2,3), 11 entre (3,0)
#   12-15 : medios de aristas de la cara superior (z=+1)
#             12 entre (4,5), 13 entre (5,6), 14 entre (6,7), 15 entre (7,4)
#   16-19 : medios de aristas verticales (entre caras inferior y superior)
#             16 entre (0,4), 17 entre (1,5), 18 entre (2,6), 19 entre (3,7)
#
# Funciones de forma serendípitas (Cook-Malkus-Plesha-Witt §6.5):
#   - Vértice i con (xi_i, eta_i, zeta_i) ∈ {±1}³:
#       N_i = (1/8)(1+u)(1+v)(1+w)(u+v+w-2)
#       con u=xi_i·xi, v=eta_i·eta, w=zeta_i·zeta.
#   - Medio paralelo a xi (xi_i=0): N = (1/4)(1-xi²)(1+v)(1+w).
#   - Medio paralelo a eta (eta_i=0): N = (1/4)(1+u)(1-eta²)(1+w).
#   - Medio paralelo a zeta (zeta_i=0): N = (1/4)(1+u)(1+v)(1-zeta²).
# ---------------------------------------------------------------------------

# Signos de las coordenadas naturales por nodo en el orden VTK_QUADRATIC_HEXAHEDRON.
# Para vértices: ±1; para medios: 0 en el eje del cual son punto medio.
_HEX20_XI = (
    -1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0,  # 0-7 vértices
     0.0,  1.0,  0.0, -1.0,                          # 8-11 cara inferior
     0.0,  1.0,  0.0, -1.0,                          # 12-15 cara superior
    -1.0,  1.0,  1.0, -1.0,                          # 16-19 verticales
)
_HEX20_ETA = (
    -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0,
    -1.0,  0.0,  1.0,  0.0,
    -1.0,  0.0,  1.0,  0.0,
    -1.0, -1.0,  1.0,  1.0,
)
_HEX20_ZETA = (
    -1.0, -1.0, -1.0, -1.0,  1.0,  1.0,  1.0,  1.0,
    -1.0, -1.0, -1.0, -1.0,
     1.0,  1.0,  1.0,  1.0,
     0.0,  0.0,  0.0,  0.0,
)
# Tipo de nodo: 0=vértice, 1=medio paralelo a xi, 2=medio paralelo a eta,
# 3=medio paralelo a zeta. Se infiere del cero en la terna (xi_i, eta_i, zeta_i).
_HEX20_KIND = (
    0, 0, 0, 0, 0, 0, 0, 0,         # vértices
    1, 2, 1, 2,                     # 8(xi), 9(eta), 10(xi), 11(eta) — cara inferior
    1, 2, 1, 2,                     # 12(xi), 13(eta), 14(xi), 15(eta) — cara superior
    3, 3, 3, 3,                     # 16-19 verticales
)


def _N_hex20(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Funciones de forma serendípitas del Hex20 en (ξ, η, ζ) ∈ [-1, 1]³.

    Devuelve un array de longitud 20 con ``N[i]`` evaluado en el punto.
    Convención VTK_QUADRATIC_HEXAHEDRON.
    """
    N = np.zeros(20, dtype=np.float64)
    for i in range(20):
        kind = _HEX20_KIND[i]
        xi_i = _HEX20_XI[i]
        eta_i = _HEX20_ETA[i]
        zeta_i = _HEX20_ZETA[i]
        if kind == 0:  # vértice
            u = xi_i * xi
            v = eta_i * eta
            w = zeta_i * zeta
            N[i] = 0.125 * (1.0 + u) * (1.0 + v) * (1.0 + w) * (u + v + w - 2.0)
        elif kind == 1:  # medio paralelo a ξ (xi_i = 0)
            N[i] = 0.25 * (1.0 - xi * xi) * (1.0 + eta_i * eta) * (1.0 + zeta_i * zeta)
        elif kind == 2:  # medio paralelo a η (eta_i = 0)
            N[i] = 0.25 * (1.0 + xi_i * xi) * (1.0 - eta * eta) * (1.0 + zeta_i * zeta)
        else:  # kind == 3: medio paralelo a ζ (zeta_i = 0)
            N[i] = 0.25 * (1.0 + xi_i * xi) * (1.0 + eta_i * eta) * (1.0 - zeta * zeta)
    return N


@njit(cache=True)
def _dN_hex20(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Derivadas de las funciones de forma del Hex20 en (ξ, η, ζ).

    Devuelve una matriz 3×20 con ``dN[0,i] = ∂N_i/∂ξ``,
    ``dN[1,i] = ∂N_i/∂η``, ``dN[2,i] = ∂N_i/∂ζ``.
    """
    dN = np.zeros((3, 20), dtype=np.float64)
    for i in range(20):
        kind = _HEX20_KIND[i]
        xi_i = _HEX20_XI[i]
        eta_i = _HEX20_ETA[i]
        zeta_i = _HEX20_ZETA[i]
        if kind == 0:  # vértice
            u = xi_i * xi
            v = eta_i * eta
            w = zeta_i * zeta
            dN[0, i] = 0.125 * xi_i * (1.0 + v) * (1.0 + w) * (2.0 * u + v + w - 1.0)
            dN[1, i] = 0.125 * eta_i * (1.0 + u) * (1.0 + w) * (u + 2.0 * v + w - 1.0)
            dN[2, i] = 0.125 * zeta_i * (1.0 + u) * (1.0 + v) * (u + v + 2.0 * w - 1.0)
        elif kind == 1:  # medio paralelo a ξ
            dN[0, i] = -0.5 * xi * (1.0 + eta_i * eta) * (1.0 + zeta_i * zeta)
            dN[1, i] = 0.25 * eta_i * (1.0 - xi * xi) * (1.0 + zeta_i * zeta)
            dN[2, i] = 0.25 * zeta_i * (1.0 - xi * xi) * (1.0 + eta_i * eta)
        elif kind == 2:  # medio paralelo a η
            dN[0, i] = 0.25 * xi_i * (1.0 - eta * eta) * (1.0 + zeta_i * zeta)
            dN[1, i] = -0.5 * eta * (1.0 + xi_i * xi) * (1.0 + zeta_i * zeta)
            dN[2, i] = 0.25 * zeta_i * (1.0 + xi_i * xi) * (1.0 - eta * eta)
        else:  # kind == 3: medio paralelo a ζ
            dN[0, i] = 0.25 * xi_i * (1.0 + eta_i * eta) * (1.0 - zeta * zeta)
            dN[1, i] = 0.25 * eta_i * (1.0 + xi_i * xi) * (1.0 - zeta * zeta)
            dN[2, i] = -0.5 * zeta * (1.0 + xi_i * xi) * (1.0 + eta_i * eta)
    return dN


# ---------------------------------------------------------------------------
# Hex27 — hexaedro Lagrangiano 3D triquadrático (27 nodos, sub-etapa A.ter).
#
# Numeración VTK_TRIQUADRATIC_HEXAHEDRON:
#   0-7   : vértices (idéntico Hex8/Hex20)
#   8-19  : medios de arista (idéntico Hex20)
#   20    : centro de cara en ξ = -1 (cara 5 de la convención Hex8: -x)
#   21    : centro de cara en ξ = +1 (cara 3: +x)
#   22    : centro de cara en η = -1 (cara 2: -y)
#   23    : centro de cara en η = +1 (cara 4: +y)
#   24    : centro de cara en ζ = -1 (cara 0: -z)
#   25    : centro de cara en ζ = +1 (cara 1: +z)
#   26    : centro del cuerpo (ξ = η = ζ = 0)
#
# Funciones de forma: producto tensorial de Lagrange cuadráticos:
#   L_{-1}(x) = x(x-1)/2,  L_0(x) = 1 - x²,  L_{+1}(x) = x(x+1)/2.
#   N_{ijk}(ξ, η, ζ) = L_i(ξ) · L_j(η) · L_k(ζ)  con i, j, k ∈ {-1, 0, +1}.
# ---------------------------------------------------------------------------

# (i, j, k) signs per node — orden VTK_TRIQUADRATIC_HEXAHEDRON.
_HEX27_I = (
    -1, 1, 1, -1, -1, 1, 1, -1,   # 0-7 vértices
     0, 1, 0, -1,                  # 8-11 bottom edge mids
     0, 1, 0, -1,                  # 12-15 top edge mids
    -1, 1, 1, -1,                  # 16-19 vertical edge mids
    -1, 1,                         # 20-21 face centers -x, +x
     0, 0,                         # 22-23 face centers -y, +y
     0, 0,                         # 24-25 face centers -z, +z
     0,                            # 26 body center
)
_HEX27_J = (
    -1, -1, 1, 1, -1, -1, 1, 1,
    -1, 0, 1, 0,
    -1, 0, 1, 0,
    -1, -1, 1, 1,
     0, 0,
    -1, 1,
     0, 0,
     0,
)
_HEX27_K = (
    -1, -1, -1, -1, 1, 1, 1, 1,
    -1, -1, -1, -1,
     1, 1, 1, 1,
     0, 0, 0, 0,
     0, 0,
     0, 0,
    -1, 1,
     0,
)


@njit(cache=True)
def _L_lagrange_quad(idx: int, x: float) -> float:
    """Lagrange cuadrático 1D evaluado en ``x`` para índice ``idx ∈ {-1, 0, +1}``."""
    if idx == -1:
        return 0.5 * x * (x - 1.0)
    if idx == 0:
        return 1.0 - x * x
    return 0.5 * x * (x + 1.0)


@njit(cache=True)
def _dL_lagrange_quad(idx: int, x: float) -> float:
    """Derivada del Lagrange cuadrático 1D."""
    if idx == -1:
        return x - 0.5
    if idx == 0:
        return -2.0 * x
    return x + 0.5


def _N_hex27(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Funciones de forma triquadráticas Lagrange del Hex27.

    Devuelve un array de longitud 27 con ``N[i]`` en el punto natural
    ``(ξ, η, ζ) ∈ [-1, 1]³``. Convención VTK_TRIQUADRATIC_HEXAHEDRON.
    """
    N = np.zeros(27, dtype=np.float64)
    for n in range(27):
        N[n] = (
            _L_lagrange_quad(_HEX27_I[n], xi)
            * _L_lagrange_quad(_HEX27_J[n], eta)
            * _L_lagrange_quad(_HEX27_K[n], zeta)
        )
    return N


@njit(cache=True)
def _dN_hex27(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Derivadas de las funciones de forma del Hex27 en (ξ, η, ζ).

    Devuelve una matriz 3×27 con ``dN[0,i] = ∂N_i/∂ξ``, etc.
    """
    dN = np.zeros((3, 27), dtype=np.float64)
    for n in range(27):
        i_idx = _HEX27_I[n]
        j_idx = _HEX27_J[n]
        k_idx = _HEX27_K[n]
        Lx = _L_lagrange_quad(i_idx, xi)
        Ly = _L_lagrange_quad(j_idx, eta)
        Lz = _L_lagrange_quad(k_idx, zeta)
        dLx = _dL_lagrange_quad(i_idx, xi)
        dLy = _dL_lagrange_quad(j_idx, eta)
        dLz = _dL_lagrange_quad(k_idx, zeta)
        dN[0, n] = dLx * Ly * Lz
        dN[1, n] = Lx * dLy * Lz
        dN[2, n] = Lx * Ly * dLz
    return dN


# ---------------------------------------------------------------------------
# Tet10 — tetraedro cuadrático isoparamétrico (10 nodos, sub-etapa A.ter).
#
# Numeración VTK_QUADRATIC_TETRA:
#   0-3 : vértices (idéntico Tet4)
#       0: (0, 0, 0),  1: (1, 0, 0),  2: (0, 1, 0),  3: (0, 0, 1)
#   4-9 : medios de arista
#       4: medio arista 0-1  →  (0.5, 0, 0)
#       5: medio arista 1-2  →  (0.5, 0.5, 0)
#       6: medio arista 2-0  →  (0, 0.5, 0)
#       7: medio arista 0-3  →  (0, 0, 0.5)
#       8: medio arista 1-3  →  (0.5, 0, 0.5)
#       9: medio arista 2-3  →  (0, 0.5, 0.5)
#
# Coordenadas baricéntricas en (ξ, η, ζ):
#   L_1 = 1 − ξ − η − ζ,  L_2 = ξ,  L_3 = η,  L_4 = ζ
#
# Funciones de forma cuadráticas:
#   - Vértices: N_i = L_i (2 L_i - 1)  con i ∈ {1, 2, 3, 4}.
#   - Medios:   N_ij = 4 L_i L_j       con (i, j) la arista correspondiente.
# ---------------------------------------------------------------------------

# Mapeo nodo local → barycentric flags: para cada nodo, la lista de los
# L_k que aparecen multiplicados. Vértice 0 ↔ L_1, vértice 1 ↔ L_2, etc.
# Para medios, dos L_k.
_TET10_VERTEX_L = (1, 2, 3, 4)  # nodo i → índice barycentric (1..4)
_TET10_EDGE_LS = (
    (1, 2),  # 4: medio 0-1
    (2, 3),  # 5: medio 1-2
    (3, 1),  # 6: medio 2-0  (= 0-2)
    (1, 4),  # 7: medio 0-3
    (2, 4),  # 8: medio 1-3
    (3, 4),  # 9: medio 2-3
)


def _N_tet10(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Funciones de forma cuadráticas del Tet10 en coordenadas naturales
    ``(ξ, η, ζ)`` (= ``(L_2, L_3, L_4)`` baricéntricas).

    Convención VTK_QUADRATIC_TETRA.
    """
    L = (1.0 - xi - eta - zeta, xi, eta, zeta)  # L_1..L_4 indexable 0..3
    N = np.zeros(10, dtype=np.float64)
    # Vértices: N_i = L_i (2 L_i - 1).
    for i in range(4):
        N[i] = L[i] * (2.0 * L[i] - 1.0)
    # Medios: N_ij = 4 L_i L_j.
    for k, (i_idx, j_idx) in enumerate(_TET10_EDGE_LS):
        # _TET10_EDGE_LS usa índices 1..4; convertimos a 0..3.
        N[4 + k] = 4.0 * L[i_idx - 1] * L[j_idx - 1]
    return N


# Índices (0..3) de los dos L_k que forman cada nodo medio del Tet10, en
# el orden de _TET10_EDGE_LS; formato plano para el kernel compilado.
_TET10_EDGE_I = (0, 1, 2, 0, 1, 2)
_TET10_EDGE_J = (1, 2, 0, 3, 3, 3)


@njit(cache=True)
def _dN_tet10(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Derivadas de las funciones de forma del Tet10 en (ξ, η, ζ).

    Devuelve matriz 3×10 con ``dN[0,i] = ∂N_i/∂ξ``, etc.

    Recordando que en (ξ, η, ζ):
        ∂L_1/∂(ξ,η,ζ) = (-1, -1, -1)
        ∂L_2/∂(ξ,η,ζ) = ( 1,  0,  0)
        ∂L_3/∂(ξ,η,ζ) = ( 0,  1,  0)
        ∂L_4/∂(ξ,η,ζ) = ( 0,  0,  1)
    """
    L = np.array([1.0 - xi - eta - zeta, xi, eta, zeta])
    # dL_k/d(ξ, η, ζ) por k = 0..3 (fila k = L_{k+1}).
    dL = np.array([
        [-1.0, -1.0, -1.0],   # L_1
        [ 1.0,  0.0,  0.0],   # L_2
        [ 0.0,  1.0,  0.0],   # L_3
        [ 0.0,  0.0,  1.0],   # L_4
    ])
    dN = np.zeros((3, 10), dtype=np.float64)
    # Vértices: N_i = L_i(2L_i-1) → dN_i/dx_k = (4L_i - 1) · dL_i/dx_k.
    for i in range(4):
        factor = 4.0 * L[i] - 1.0
        for axis in range(3):
            dN[axis, i] = factor * dL[i, axis]
    # Medios: N_ij = 4 L_i L_j → dN_ij/dx_k = 4 (L_j dL_i/dx_k + L_i dL_j/dx_k).
    for k in range(6):
        i_ = _TET10_EDGE_I[k]
        j_ = _TET10_EDGE_J[k]
        for axis in range(3):
            dN[axis, 4 + k] = 4.0 * (L[j_] * dL[i_, axis] + L[i_] * dL[j_, axis])
    return dN


# ---------------------------------------------------------------------------
# Kinematics genérico de orden superior 3D (sub-etapa A.ter).
# ---------------------------------------------------------------------------

def _kinematics_higher_order_3d(grad_fn, xi: float, eta: float, zeta: float,
                                coords: np.ndarray, n_nodes: int):
    """Calcula B (6×3·n_nodes) y det(J) para un sólido 3D de orden superior.

    Paritario con :func:`solidum.elements.solid_2d._shared._kinematics_higher_order`,
    pero en 3D y con la convención Voigt 6D del proyecto (ADR 0012):
    ``[ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_xz]``.

    Parameters
    ----------
    grad_fn : callable
        Función ``(xi, eta, zeta) -> ndarray (3, n_nodes)`` con las derivadas
        en coordenadas naturales de las funciones de forma del elemento
        concreto (e.g. :func:`_dN_hex20`).
    xi, eta, zeta : float
        Coordenadas naturales del punto de Gauss.
    coords : ndarray (n_nodes, 3)
        Coordenadas globales de los nodos del elemento.
    n_nodes : int
        Número de nodos del elemento (necesario para dimensionar B sin
        depender del shape de ``coords`` exclusivamente).

    Returns
    -------
    B : ndarray (6, 3·n_nodes)
        Matriz deformación-desplazamiento en convención Voigt 6D del proyecto.
    detJ : float
        Determinante del Jacobiano 3×3.
    """
    B = np.empty((6, 3 * n_nodes), dtype=np.float64)
    detJ = _kin3d_from_dN(grad_fn(xi, eta, zeta), np.ascontiguousarray(coords), B)
    return B, detJ


@njit(cache=True)
def _batch_kin_hex20(pt, coords, B):
    return _kin3d_core(_dN_hex20(pt[0], pt[1], pt[2]), coords, B)


@njit(cache=True)
def _batch_kin_hex27(pt, coords, B):
    return _kin3d_core(_dN_hex27(pt[0], pt[1], pt[2]), coords, B)


@njit(cache=True)
def _batch_kin_tet10(pt, coords, B):
    return _kin3d_core(_dN_tet10(pt[0], pt[1], pt[2]), coords, B)


# Gradientes compilados de los sólidos 3D (``BATCH_GRADIENT``, firma
# ``KIN_SIG`` con ``B = dN/dX`` ``(3, n)``): los usa el integrador de los
# sólidos en Lagrangiano total (ADR 0046, punto 2). El del Hex8 es
# ``_batch_grad_hex8``.

@njit(cache=True)
def _batch_grad_tet4(pt, coords, B):
    return _grad3d_core(_DN_TET4, coords, B)


@njit(cache=True)
def _batch_grad_hex20(pt, coords, B):
    return _grad3d_core(_dN_hex20(pt[0], pt[1], pt[2]), coords, B)


@njit(cache=True)
def _batch_grad_hex27(pt, coords, B):
    return _grad3d_core(_dN_hex27(pt[0], pt[1], pt[2]), coords, B)


@njit(cache=True)
def _batch_grad_tet10(pt, coords, B):
    return _grad3d_core(_dN_tet10(pt[0], pt[1], pt[2]), coords, B)


# ---------------------------------------------------------------------------
# Expansor escalar → bloque 3D para masa traslacional.
# ---------------------------------------------------------------------------

def _expand_scalar_mass_3d(M_scalar: np.ndarray) -> np.ndarray:
    """Expande una matriz escalar (n_nodes × n_nodes) a una matriz 3D
    traslacional (3·n_nodes × 3·n_nodes) por producto de Kronecker con I_3.

    Análogo 3D de :func:`solidum.elements.solid_2d._shared._expand_scalar_mass`.
    Usado por ``Hex8.compute_mass_matrix`` y ``Tet4.compute_mass_matrix``.
    """
    n = M_scalar.shape[0]
    M = np.zeros((3 * n, 3 * n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            v = M_scalar[i, j]
            M[3 * i,     3 * j]     = v
            M[3 * i + 1, 3 * j + 1] = v
            M[3 * i + 2, 3 * j + 2] = v
    return M


# ---------------------------------------------------------------------------
# Cargas distribuidas consistentes, comunes a los cinco sólidos 3D (ADR 0022).
# ---------------------------------------------------------------------------

class _SolidLoads3D:
    """Fuerza de cuerpo y tracción de cara de los sólidos 3D.

    La fuerza de cuerpo se integra con ``_LOAD_QUADRATURE``, la regla de la
    masa consistente: integra exactamente ``N_i·N_j``, y por tanto ``N_i·b``
    con ``b`` del grado de la interpolación, aunque la regla de la rigidez
    sea reducida. La tracción se integra sobre la geometría real de la cara
    con sus funciones de forma (``_FACE_N_FN``, ``_FACE_DN_FN``) y la regla
    ``_FACE_QUADRATURE``, exacta para ``N_k·N_l`` de la cara
    (:func:`solidum.math.distributed_loads.face_load`). Las dos admiten una
    constante o un campo de la posición.
    """
    _LOAD_QUADRATURE = "hex_2x2x2"
    _FACE_N_FN = staticmethod(lambda s, t: None)
    _FACE_DN_FN = staticmethod(lambda s, t: None)
    _FACE_QUADRATURE = ""

    def compute_body_load(self, b) -> np.ndarray:
        """Vector nodal consistente ``∫ Nᵀ b dV``.

        Parameters
        ----------
        b : array (3,) o callable
            Fuerza de cuerpo por unidad de volumen en ejes globales:
            constante (``ρ·g`` para el peso propio) o campo ``b(x)`` de la
            posición ``x = (x, y, z)``.

        Returns
        -------
        ndarray (3·n_nodos,)
            Cargas equivalentes ``[fx_1, fy_1, fz_1, ...]``.
        """
        pts, wts = QuadratureRegistry.get(self._LOAD_QUADRATURE)
        pts = np.asarray(pts, dtype=np.float64).reshape(len(wts), 3)
        coords = np.ascontiguousarray(self.get_coordinate_matrix(ndim=3))
        kin = type(self).BATCH_KINEMATICS
        B = np.empty((6, 3 * len(self.nodes)))
        detJ = np.array([kin(p, coords, B) for p in pts])
        if np.any(detJ <= 0.0):
            raise InvalidParameterError(  # geometría del elemento: un dato del modelo (la lectura la comprueba antes, fase iii)
                f"Jacobiano no positivo en {type(self).__name__} id={self.id}.")
        N = self.batch_shape_functions(pts)
        return body_load(N, detJ * np.asarray(wts), N @ coords, b)

    def compute_face_traction(self, face: int, t) -> np.ndarray:
        """Vector nodal consistente ``∫_Γ Nᵀ t dA`` sobre una cara.

        Parameters
        ----------
        face : int
            Índice de la cara en ``FACE_NODES`` (nodos antihorarios vistos
            desde fuera, ADR 0012).
        t : array (3,) o callable
            Tracción en ejes globales: constante o campo ``t(x, n)`` de la
            posición y de la normal exterior unitaria de la cara. Una
            presión ``p`` (positiva hacia el interior) es
            ``lambda x, n: -p * n``. Es siempre una carga **muerta** (sobre la
            cara sin deformar), también en los sólidos TL; la presión que
            sigue a la cara deformada es ``Assembler.follower_pressure`` (ADR
            0047).

        Returns
        -------
        ndarray (3·n_nodos,)
            Cargas equivalentes en los DOFs locales (nulas fuera de la cara).
        """
        if not 0 <= face < len(self.FACE_NODES):
            raise ValueError(f"face={face} fuera de rango para {type(self).__name__} "
                             f"(0..{len(self.FACE_NODES) - 1}).")
        local = self.FACE_NODES[face]
        N, dN, w = face_rule(self._FACE_N_FN, self._FACE_DN_FN, self._FACE_QUADRATURE)
        X = self.get_coordinate_matrix(ndim=3)[list(local)]
        f_face = face_load(N, dN, w, X, t)
        f = np.zeros(3 * len(self.nodes))
        for k, i in enumerate(local):
            f[3 * i:3 * i + 3] = f_face[3 * k:3 * k + 3]
        return f


# ---------------------------------------------------------------------------
# Base interna compartida por los sólidos 3D isoparamétricos de orden
# superior: Hex20, Hex27 (sub-etapa A.ter), y Tet10 (sub-fase 3).
# ---------------------------------------------------------------------------

class _HigherOrderSolid3D(_SolidLoads3D, Element):
    """Base interna para sólidos 3D isoparamétricos de orden superior.

    Comparte los bucles de Gauss para ``K``, ``F_int``, ``gauss_state`` y
    masa consistente; las cargas distribuidas vienen de
    :class:`_SolidLoads3D`. Cada subclase declara:

    - ``_SHAPE_FN`` / ``_GRAD_FN`` — funciones de forma y derivadas 3D.
    - ``_DEFAULT_QUADRATURE`` — nombre de la cuadratura por defecto en
      ``QuadratureRegistry`` (e.g. ``"hex_3x3x3"``).
    - ``_MASS_QUADRATURE`` — cuadratura específica para la matriz de masa
      (independiente de la elegida para ``K``). ``None`` = usa la del
      elemento.
    - ``_LOAD_QUADRATURE`` — la misma, para la fuerza de cuerpo.
    - ``FACE_NODES`` — tupla de tuplas con los nodos locales por cara.
      Cada tupla tiene tantos elementos como nodos por cara (8 en
      Hex20, 9 en Hex27, 6 en Tet10).
    - ``_FACE_N_FN`` / ``_FACE_DN_FN`` — funciones de forma 2D de cara
      y su gradiente (e.g. Quad8 para Hex20, Quad9 para Hex27, Tri6
      para Tet10).
    - ``_FACE_QUADRATURE`` — nombre de la cuadratura 2D de cara en
      ``QuadratureRegistry`` (e.g. ``"3x3"`` para cuadriláteros,
      ``"tri_6"`` para triángulos cuadráticos).

    El número de nodos se infiere de ``len(self.nodes)``: la base no
    presupone forma (cubo, tetraedro, etc.).

    Convención Voigt 6D del proyecto (ADR 0012):
    ``[ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_xz]`` con ``γ_ij = 2·ε_ij``.
    """

    DOF_NAMES = ['ux', 'uy', 'uz']
    SPATIAL_DIM = 3
    STRAIN_DIM = 6

    # Atributos a sobreescribir por cada subclase concreta:
    _SHAPE_FN = staticmethod(lambda xi, eta, zeta: None)
    _GRAD_FN = staticmethod(lambda xi, eta, zeta: None)

    def batch_shape_functions(self, pts):
        return np.array([np.asarray(self._SHAPE_FN(p[0], p[1], p[2]), dtype=np.float64) for p in pts])
    _DEFAULT_QUADRATURE: str = ""
    _QUADRATURE_FAMILY: str = "hex"
    _MASS_QUADRATURE: str | None = None
    FACE_NODES: tuple = ()

    def __init__(self, element_id: int, nodes: List[Node], material: Material,
                 quadrature: str | tuple | None = None):
        self.points, self.weights, self.quadrature_key = resolve_quadrature(
            quadrature, self._DEFAULT_QUADRATURE, family=self._QUADRATURE_FAMILY,
        )
        self.N_INTEGRATION_POINTS = len(self.points)
        super().__init__(element_id, nodes, material)

    @property
    def _n_nodes(self) -> int:
        return len(self.nodes)

    # ------------------------------------------------------------------
    # Contrato principal
    # ------------------------------------------------------------------

    def compute_element_state(self, u_e: np.ndarray):
        n = self._n_nodes
        ndof = 3 * n
        K_e = np.zeros((ndof, ndof))
        F_int_e = np.zeros(ndof)
        coords = self.get_coordinate_matrix(ndim=3)
        for idx, ((xi, eta, zeta), w) in enumerate(zip(self.points, self.weights)):
            B, detJ = _kinematics_higher_order_3d(
                self._GRAD_FN, xi, eta, zeta, coords, n
            )
            strain = B @ u_e
            sigma, C_tangent, new_state = self.material_response(idx, strain)
            self.state.vars_trial[idx] = new_state
            self.state.stresses_trial[idx] = sigma
            factor = detJ * w
            K_e += (B.T @ C_tangent @ B) * factor
            F_int_e += (B.T @ sigma) * factor
        return K_e, F_int_e

    # ------------------------------------------------------------------
    # Salida por punto de Gauss (ADR 0012)
    # ------------------------------------------------------------------

    def compute_legacy_output(self, U_global: np.ndarray) -> dict:
        """Promedio del campo σ y ε sobre los puntos de Gauss del elemento.

        Para acceso no promediado por punto de integración úsese
        :meth:`compute_gauss_state`.
        """
        gs = self.compute_gauss_state(U_global)
        return {
            'stress': gs['stress'].mean(axis=0),
            'strain': gs['strain'].mean(axis=0),
        }

    def compute_gauss_state(self, U_global: np.ndarray) -> dict:
        """Estado por punto de Gauss para sólidos 3D de orden superior."""
        u_e = self.get_local_displacements(U_global)
        coords = self.get_coordinate_matrix(ndim=3)
        n = self._n_nodes
        n_g = self.N_INTEGRATION_POINTS

        nat = np.asarray(self.points, dtype=np.float64).reshape(n_g, 3)
        glb = np.zeros((n_g, 3))
        eps = np.zeros((n_g, 6))
        sig = np.zeros((n_g, 6))

        for idx, (xi, eta, zeta) in enumerate(self.points):
            N = self._SHAPE_FN(xi, eta, zeta)
            glb[idx] = N @ coords
            B, _ = _kinematics_higher_order_3d(
                self._GRAD_FN, xi, eta, zeta, coords, n
            )
            strain = B @ u_e
            stress, _, _ = self.material_response(idx, strain)
            eps[idx] = strain
            sig[idx] = stress
        return {
            'points_natural': nat,
            'points_global': glb,
            'strain': eps,
            'stress': sig,
        }

    # ------------------------------------------------------------------
    # Masa elemental (ADR 0009)
    # ------------------------------------------------------------------

    def compute_mass_matrix(self, lumping: str = "consistent") -> np.ndarray:
        """Masa del sólido 3D de orden superior.

        **Consistente** (default): cuando la subclase declara
        ``_MASS_QUADRATURE`` (no None), se usa esa cuadratura
        independientemente de la elegida para ``K``. Si es ``None`` se
        usa la del elemento — el caso típico cuando la cuadratura del
        elemento ya integra exactamente la masa.

        **Lumped**: HRZ canónico (ADR 0009 fase 2). Para elementos de
        orden superior con nodos intermedios/face/body, HRZ es la única
        opción razonable: row-sum produciría masas negativas en
        vértices (Bathe FEP §9.2.4).

        Returns
        -------
        np.ndarray, shape (3·n_nodes, 3·n_nodes)
        """
        rho = self.material.density
        coords = self.get_coordinate_matrix(ndim=3)
        n = self._n_nodes

        if self._MASS_QUADRATURE is None:
            mass_pts, mass_wts = self.points, self.weights
        else:
            mass_pts, mass_wts = QuadratureRegistry.get(self._MASS_QUADRATURE)

        M_s = np.zeros((n, n))
        m_total = 0.0
        for (xi, eta, zeta), w in zip(mass_pts, mass_wts):
            N = self._SHAPE_FN(xi, eta, zeta)
            _, detJ = _kinematics_higher_order_3d(
                self._GRAD_FN, xi, eta, zeta, coords, n
            )
            weight = detJ * w
            M_s += rho * np.outer(N, N) * weight
            m_total += rho * weight
        M_consistent = _expand_scalar_mass_3d(M_s)

        validate_lumping_kwarg(lumping, type(self).__name__)
        if lumping == "lumped":
            return lump_hrz(M_consistent, total_mass=m_total, n_translational_dirs=3)
        return M_consistent
