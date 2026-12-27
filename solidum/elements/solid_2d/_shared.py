"""Utilidades compartidas por los elementos del paquete ``solidum.elements.solid_2d``.

Cuatro grupos:

1. **Kinematics Numba** para los elementos lineales (Quad4, Tri3):
   :func:`_compute_kinematics`, :func:`compute_kinematics_tri3`,
   :func:`compute_integrands`, :func:`_shape_functions_quad4`,
   :func:`_det_jacobian_quad4`.
2. **Funciones de forma y derivadas en numpy puro** para los elementos
   de orden superior (Quad8, Quad9, Tri6): :func:`_N_quad8`,
   :func:`_dN_quad8`, :func:`_N_quad9`, :func:`_dN_quad9`,
   :func:`_N_tri6`, :func:`_dN_tri6`.
3. **Kinematics genérico de orden superior**: :func:`_kinematics_higher_order`.
   Más el expansor escalar→bloque para masa traslacional:
   :func:`_expand_scalar_mass`.
4. **Bases internas**: :class:`_PlaneSolidLoads`, las cargas distribuidas
   consistentes de los cinco sólidos 2D (constantes o campos, ADR 0022), y
   :class:`_HigherOrderSolid2D`, que comparten Quad8, Quad9 y Tri6 (mismo
   bucle de Gauss, distinto par ``_SHAPE_FN``/``_GRAD_FN``, y cuadratura
   específica para masa cuando la del elemento subintegra el producto
   cuadrático×cuadrático).

El módulo es interno al paquete y puede reorganizarse. Los símbolos con guion
bajo son privados; los pocos que importan tests existentes se reexportan desde
``__init__.py`` sin entrar en ``__all__``. Las dos excepciones sin guion bajo,
:func:`compute_kinematics_tri3` y :func:`compute_integrands`, son API pública
para elementos de usuario (ADR 0020, P6) y se definen aquí porque las
comparten Tri3 y Quad4; su ruta pública es ``solidum.elements.solid_2d``, no
este módulo.
"""
from typing import Annotated, List

import math

import numpy as np
from numba import njit

from solidum.constants import JACOBIAN_RTOL
from solidum.core.errors import InvalidParameterError
from solidum.core.element import Element, validate_lumping_kwarg
from solidum.core.material import Material
from solidum.core.node import Node
from solidum.core.parameters import Positive
from solidum.math.distributed_loads import body_load, edge_load
from solidum.math.integration import resolve_quadrature
from solidum.math.mass_lumping import lump_hrz
from solidum.registry import QuadratureRegistry


# ---------------------------------------------------------------------------
# Kinematics Numba — elementos lineales Quad4 y Tri3.
# ---------------------------------------------------------------------------

@njit(cache=True)
def _jacobian_scale_2d(J):
    """Producto de las normas de las filas de ``J`` (2×2): cota de Hadamard
    de ``|det J|``. Hace adimensional el chequeo de jacobiano degenerado
    (``det J <= JACOBIAN_RTOL · escala``), invariante al sistema de unidades."""
    return (math.sqrt(J[0, 0] * J[0, 0] + J[0, 1] * J[0, 1])
            * math.sqrt(J[1, 0] * J[1, 0] + J[1, 1] * J[1, 1]))


@njit(cache=True)
def _dN_quad4(xi, eta):
    """Derivadas naturales ``(2, 4)`` de las funciones de forma bilineales."""
    dN_dxi = np.zeros((2, 4), dtype=np.float64)
    dN_dxi[0, 0] = -(1.0 - eta) / 4.0
    dN_dxi[0, 1] =  (1.0 - eta) / 4.0
    dN_dxi[0, 2] =  (1.0 + eta) / 4.0
    dN_dxi[0, 3] = -(1.0 + eta) / 4.0
    dN_dxi[1, 0] = -(1.0 - xi) / 4.0
    dN_dxi[1, 1] = -(1.0 + xi) / 4.0
    dN_dxi[1, 2] =  (1.0 + xi) / 4.0
    dN_dxi[1, 3] =  (1.0 - xi) / 4.0
    return dN_dxi


@njit(cache=True)
def _grad2d_core(dN_dxi, coords, dN_dx):
    """Núcleo 2D común: de las derivadas naturales ``(2, n)`` y las
    coordenadas ``(n, 2)`` a las derivadas globales ``dN_dx`` ``(2, n)``,
    escritas in situ. Devuelve ``det J``.

    **No lanza.** Si el jacobiano degenera (chequeo relativo de Hadamard,
    ``JACOBIAN_RTOL``) devuelve un valor ``≤ 0`` y deja ``dN_dx`` sin
    escribir; el llamador decide qué hacer. Es lo que permite usar el
    mismo núcleo dentro de un bucle ``prange`` (ADR 0014 §9): una
    excepción lanzada en una región paralela de Numba se pierde sin
    aviso, así que la señal viaja en el valor de retorno.

    Es la única implementación del jacobiano 2D: la usan los elementos
    mecánicos (vía ``_kin2d_core``) y térmicos, en el camino por elemento
    y en el camino por lotes, de modo que ambos caminos ejecutan las
    mismas operaciones en el mismo orden.
    """
    n = dN_dxi.shape[1]
    J00 = 0.0
    J01 = 0.0
    J10 = 0.0
    J11 = 0.0
    for i in range(n):
        J00 += dN_dxi[0, i] * coords[i, 0]
        J01 += dN_dxi[0, i] * coords[i, 1]
        J10 += dN_dxi[1, i] * coords[i, 0]
        J11 += dN_dxi[1, i] * coords[i, 1]
    detJ = J00 * J11 - J01 * J10
    scale = math.sqrt(J00 * J00 + J01 * J01) * math.sqrt(J10 * J10 + J11 * J11)
    # ``not … >``: un det J no finito (geometría no finita) es también
    # degenerado, como en la cinemática TL (ADR 0049, paso 3b).
    if not detJ > JACOBIAN_RTOL * scale:
        return detJ if detJ <= 0.0 else 0.0
    i00 = J11 / detJ
    i01 = -J01 / detJ
    i10 = -J10 / detJ
    i11 = J00 / detJ
    for i in range(n):
        dN_dx[0, i] = i00 * dN_dxi[0, i] + i01 * dN_dxi[1, i]
        dN_dx[1, i] = i10 * dN_dxi[0, i] + i11 * dN_dxi[1, i]
    return detJ


@njit(cache=True)
def _grad2d_from_dN(dN_dxi, coords, dN_dx):
    """``_grad2d_core`` que lanza ``ValueError`` si el jacobiano degenera.
    Es la versión del camino por elemento."""
    detJ = _grad2d_core(dN_dxi, coords, dN_dx)
    if detJ <= 0.0:
        raise ValueError(
            "Jacobiano negativo o cero detectado en un elemento 2D. Revisa la "
            "conectividad (orden antihorario) o la distorsion."
        )
    return detJ


@njit(cache=True)
def _kin2d_core(dN_dxi, coords, B):
    """Núcleo mecánico 2D: rellena ``B`` ``(3, 2n)`` en Voigt 2D del
    proyecto a partir de las derivadas naturales y devuelve ``det J``.
    Firma compatible con ``KIN_SIG`` una vez fijadas las derivadas. No
    lanza: con jacobiano degenerado devuelve ``≤ 0`` y no escribe ``B``."""
    n = dN_dxi.shape[1]
    dN_dx = np.empty((2, n), dtype=np.float64)
    detJ = _grad2d_core(dN_dxi, coords, dN_dx)
    if detJ <= 0.0:
        return detJ
    for i in range(n):
        bx = dN_dx[0, i]
        by = dN_dx[1, i]
        B[0, 2 * i] = bx
        B[0, 2 * i + 1] = 0.0
        B[1, 2 * i] = 0.0
        B[1, 2 * i + 1] = by
        B[2, 2 * i] = by
        B[2, 2 * i + 1] = bx
    return detJ


@njit(cache=True)
def _kin2d_from_dN(dN_dxi, coords, B):
    """``_kin2d_core`` que lanza ``ValueError`` si el jacobiano degenera.
    Es la versión del camino por elemento."""
    detJ = _kin2d_core(dN_dxi, coords, B)
    if detJ <= 0.0:
        raise ValueError(
            "Jacobiano negativo o cero detectado en un elemento 2D. Revisa la "
            "conectividad (orden antihorario) o la distorsion."
        )
    return detJ


@njit(cache=True)
def _compute_kinematics(xi, eta, coords):
    """``(B, detJ)`` del Quad4 en ``(ξ, η)``. Camino por elemento."""
    B = np.empty((3, 8), dtype=np.float64)
    detJ = _kin2d_from_dN(_dN_quad4(xi, eta), coords, B)
    return B, detJ


@njit(cache=True)
def _batch_kin_quad4(pt, coords, B):
    """``BATCH_KINEMATICS`` del Quad4 (firma ``KIN_SIG``, ADR 0014)."""
    return _kin2d_core(_dN_quad4(pt[0], pt[1]), coords, B)


@njit(cache=True)
def _compute_gradient_kinematics_quad4(xi, eta, coords):
    """Gradiente de las funciones de forma del Quad4 en globales.

    Devuelve ``(dN_dx, detJ)`` con ``dN_dx`` de forma ``(2, 4)``: es
    literalmente la matriz ``B`` de un problema de campo escalar
    (conducción de calor), donde ``∇T = B·T_e``.

    Es la misma materia prima que usa ``_compute_kinematics`` para el
    problema mecánico; la diferencia está en el ensamblaje posterior —
    allí las derivadas se reordenan en la matriz ``(3, 8)`` de Voigt, aquí
    se usan directas. Comparten ``_grad2d_from_dN`` para no duplicar el
    jacobiano ni su inversión.
    """
    dN_dx = np.empty((2, 4), dtype=np.float64)
    detJ = _grad2d_from_dN(_dN_quad4(xi, eta), coords, dN_dx)
    return dN_dx, detJ


@njit(cache=True)
def _batch_grad_quad4(pt, coords, B):
    """``BATCH_KINEMATICS`` del Quad4Thermal: ``B`` es ``(2, 4)``."""
    return _grad2d_core(_dN_quad4(pt[0], pt[1]), coords, B)


@njit(cache=True)
def compute_integrands(B, C_alg, sigma, detJ, weight, thickness):
    dV = detJ * weight * thickness

    # Descomponer el triple producto tensorial evita errores de Numba
    temp = np.dot(B.T, C_alg)
    K_contrib = np.dot(temp, B) * dV

    F_contrib = np.dot(B.T, sigma) * dV
    return K_contrib, F_contrib


@njit(cache=True)
def _shape_functions_quad4(xi, eta):
    """Funciones de forma bilineales del Quad4 evaluadas en (xi, eta)."""
    N = np.zeros(4, dtype=np.float64)
    N[0] = 0.25 * (1.0 - xi) * (1.0 - eta)
    N[1] = 0.25 * (1.0 + xi) * (1.0 - eta)
    N[2] = 0.25 * (1.0 + xi) * (1.0 + eta)
    N[3] = 0.25 * (1.0 - xi) * (1.0 + eta)
    return N


@njit(cache=True)
def _det_jacobian_quad4(xi, eta, coords):
    """det J del mapeo isoparamétrico del Quad4 en (xi, eta).

    Reutilizable desde compute_body_load sin pagar el coste de armar B.
    """
    dN_dxi = np.zeros((2, 4), dtype=np.float64)
    dN_dxi[0, 0] = -(1.0 - eta) / 4.0
    dN_dxi[0, 1] =  (1.0 - eta) / 4.0
    dN_dxi[0, 2] =  (1.0 + eta) / 4.0
    dN_dxi[0, 3] = -(1.0 + eta) / 4.0
    dN_dxi[1, 0] = -(1.0 - xi) / 4.0
    dN_dxi[1, 1] = -(1.0 + xi) / 4.0
    dN_dxi[1, 2] =  (1.0 + xi) / 4.0
    dN_dxi[1, 3] =  (1.0 - xi) / 4.0
    J = np.dot(dN_dxi, coords)
    return J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]


# Derivadas naturales constantes del Tri3 (CST): filas ∂/∂ξ, ∂/∂η.
_DN_TRI3 = np.array([[-1.0, 1.0, 0.0],
                     [-1.0, 0.0, 1.0]])


@njit(cache=True)
def compute_kinematics_tri3(coords):
    """``(B, detJ)`` del Tri3, constantes sobre el elemento."""
    B = np.empty((3, 6), dtype=np.float64)
    detJ = _kin2d_from_dN(_DN_TRI3, coords, B)
    return B, detJ


@njit(cache=True)
def _batch_kin_tri3(pt, coords, B):
    """``BATCH_KINEMATICS`` del Tri3 (el punto natural no interviene)."""
    return _kin2d_core(_DN_TRI3, coords, B)


def _dN_tri3(xi, eta):
    """Derivadas naturales ``(2, 3)`` del Tri3 (constantes). Las usa la
    integral de cara del Tet4."""
    return _DN_TRI3


def _shape_functions_tri3(xi, eta):
    """Funciones de forma del Tri3 en coordenadas de área ``(ξ, η)``:
    ``N = [1 − ξ − η, ξ, η]``. Sólo las usa el post-proceso por lotes
    (``BATCH_SHAPE_FUNCTIONS``) para situar los puntos de Gauss."""
    return np.array([1.0 - xi - eta, xi, eta])


# ---------------------------------------------------------------------------
# Funciones de forma y derivadas — elementos de orden superior. Las
# derivadas están compiladas (ADR 0014) porque las consumen los kernels
# por lotes; las funciones de forma siguen en numpy puro (masa, cargas).
# ---------------------------------------------------------------------------

def _N_quad8(xi, eta):
    """Funciones de forma serendípitas del Quad8.

    Numeración: 0..3 vértices antihorarios desde (-1,-1); 4 medio del borde
    0-1 (η=-1), 5 medio del 1-2 (ξ=+1), 6 medio del 2-3 (η=+1), 7 medio del
    3-0 (ξ=-1).
    """
    N = np.zeros(8)
    xs = np.array([-1.0, 1.0, 1.0, -1.0])
    ys = np.array([-1.0, -1.0, 1.0, 1.0])
    for i in range(4):
        N[i] = 0.25 * (1 + xs[i] * xi) * (1 + ys[i] * eta) * (xs[i] * xi + ys[i] * eta - 1)
    N[4] = 0.5 * (1 - xi * xi) * (1 - eta)
    N[5] = 0.5 * (1 + xi)      * (1 - eta * eta)
    N[6] = 0.5 * (1 - xi * xi) * (1 + eta)
    N[7] = 0.5 * (1 - xi)      * (1 - eta * eta)
    return N


@njit(cache=True)
def _dN_quad8(xi, eta):
    dN = np.zeros((2, 8))
    xs = np.array([-1.0, 1.0, 1.0, -1.0])
    ys = np.array([-1.0, -1.0, 1.0, 1.0])
    for i in range(4):
        s = xs[i]; t = ys[i]
        dN[0, i] = 0.25 * s * (1 + t * eta) * (2 * s * xi + t * eta)
        dN[1, i] = 0.25 * t * (1 + s * xi)  * (s * xi + 2 * t * eta)
    dN[0, 4] = -xi * (1 - eta)
    dN[1, 4] = -0.5 * (1 - xi * xi)
    dN[0, 5] =  0.5 * (1 - eta * eta)
    dN[1, 5] = -eta * (1 + xi)
    dN[0, 6] = -xi * (1 + eta)
    dN[1, 6] =  0.5 * (1 - xi * xi)
    dN[0, 7] = -0.5 * (1 - eta * eta)
    dN[1, 7] = -eta * (1 - xi)
    return dN


def _N_quad9(xi, eta):
    L_xi  = np.array([0.5 * xi  * (xi  - 1), 1 - xi  * xi,  0.5 * xi  * (xi  + 1)])
    L_eta = np.array([0.5 * eta * (eta - 1), 1 - eta * eta, 0.5 * eta * (eta + 1)])
    N = np.zeros(9)
    N[0] = L_xi[0] * L_eta[0]
    N[1] = L_xi[2] * L_eta[0]
    N[2] = L_xi[2] * L_eta[2]
    N[3] = L_xi[0] * L_eta[2]
    N[4] = L_xi[1] * L_eta[0]
    N[5] = L_xi[2] * L_eta[1]
    N[6] = L_xi[1] * L_eta[2]
    N[7] = L_xi[0] * L_eta[1]
    N[8] = L_xi[1] * L_eta[1]
    return N


_QUAD9_IDX_I = (0, 2, 2, 0, 1, 2, 1, 0, 1)
_QUAD9_IDX_J = (0, 0, 2, 2, 0, 1, 2, 1, 1)


@njit(cache=True)
def _dN_quad9(xi, eta):
    L_xi  = np.array([0.5 * xi  * (xi  - 1), 1 - xi  * xi,  0.5 * xi  * (xi  + 1)])
    L_eta = np.array([0.5 * eta * (eta - 1), 1 - eta * eta, 0.5 * eta * (eta + 1)])
    dL_xi  = np.array([xi  - 0.5, -2 * xi,  xi  + 0.5])
    dL_eta = np.array([eta - 0.5, -2 * eta, eta + 0.5])
    dN = np.zeros((2, 9))
    for k in range(9):
        i = _QUAD9_IDX_I[k]
        j = _QUAD9_IDX_J[k]
        dN[0, k] = dL_xi[i] * L_eta[j]
        dN[1, k] = L_xi[i]  * dL_eta[j]
    return dN


def _N_tri6(xi, eta):
    """Numeración Tri6: vértices 0,1,2 en (0,0),(1,0),(0,1); medios
    3 (de 0-1), 4 (de 1-2), 5 (de 2-0)."""
    L1 = 1 - xi - eta; L2 = xi; L3 = eta
    N = np.zeros(6)
    N[0] = L1 * (2 * L1 - 1)
    N[1] = L2 * (2 * L2 - 1)
    N[2] = L3 * (2 * L3 - 1)
    N[3] = 4 * L1 * L2
    N[4] = 4 * L2 * L3
    N[5] = 4 * L3 * L1
    return N


@njit(cache=True)
def _dN_tri6(xi, eta):
    L1 = 1 - xi - eta; L2 = xi; L3 = eta
    dN = np.zeros((2, 6))
    dN[0, 0] = -(4 * L1 - 1); dN[1, 0] = -(4 * L1 - 1)
    dN[0, 1] =  (4 * L2 - 1); dN[1, 1] =  0.0
    dN[0, 2] =  0.0;          dN[1, 2] =  (4 * L3 - 1)
    dN[0, 3] = 4 * (L1 - L2); dN[1, 3] = -4 * L2
    dN[0, 4] = 4 * L3;        dN[1, 4] =  4 * L2
    dN[0, 5] = -4 * L3;       dN[1, 5] =  4 * (L1 - L3)
    return dN


def _kinematics_higher_order(grad_fn, xi, eta, coords, n_nodes):
    """``(B, detJ)`` de un sólido 2D de orden superior a partir de su
    función de derivadas naturales. Camino por elemento; la misma
    aritmética compilada que los kernels por lotes (``_kin2d_from_dN``)."""
    B = np.empty((3, 2 * n_nodes))
    detJ = _kin2d_from_dN(grad_fn(xi, eta), np.ascontiguousarray(coords), B)
    return B, detJ


@njit(cache=True)
def _batch_kin_quad8(pt, coords, B):
    return _kin2d_core(_dN_quad8(pt[0], pt[1]), coords, B)


@njit(cache=True)
def _batch_kin_quad9(pt, coords, B):
    return _kin2d_core(_dN_quad9(pt[0], pt[1]), coords, B)


@njit(cache=True)
def _batch_kin_tri6(pt, coords, B):
    return _kin2d_core(_dN_tri6(pt[0], pt[1]), coords, B)


# Gradientes compilados de los sólidos 2D (``BATCH_GRADIENT``, firma
# ``KIN_SIG`` con ``B = dN/dX`` ``(2, n)``): los usa el integrador de los
# sólidos en Lagrangiano total (ADR 0046, punto 2). El del Quad4 es
# ``_batch_grad_quad4``.

@njit(cache=True)
def _batch_grad_tri3(pt, coords, B):
    return _grad2d_core(_DN_TRI3, coords, B)


@njit(cache=True)
def _batch_grad_quad8(pt, coords, B):
    return _grad2d_core(_dN_quad8(pt[0], pt[1]), coords, B)


@njit(cache=True)
def _batch_grad_quad9(pt, coords, B):
    return _grad2d_core(_dN_quad9(pt[0], pt[1]), coords, B)


@njit(cache=True)
def _batch_grad_tri6(pt, coords, B):
    return _grad2d_core(_dN_tri6(pt[0], pt[1]), coords, B)


def _expand_scalar_mass(M_scalar: np.ndarray) -> np.ndarray:
    """Expande una masa escalar (n_nodos × n_nodos) a la matriz traslacional
    completa (2·n_nodos × 2·n_nodos) por bloque diagonal: cada componente
    (ux, uy) hereda independientemente el mismo escalar de masa nodal.

    ``M[2i, 2j]     = M_scalar[i, j]``     (componente x)
    ``M[2i+1, 2j+1] = M_scalar[i, j]``     (componente y)
    El acoplamiento ux↔uy entre el mismo o distinto nodo es cero — los dos
    grados de libertad traslacionales del continuo son ortogonales en la
    integral ``∫N^T N``.
    """
    n = M_scalar.shape[0]
    M = np.zeros((2 * n, 2 * n))
    for i in range(n):
        for j in range(n):
            v = M_scalar[i, j]
            M[2 * i,     2 * j]     = v
            M[2 * i + 1, 2 * j + 1] = v
    return M


# ---------------------------------------------------------------------------
# Cargas distribuidas consistentes, comunes a los cinco sólidos 2D (ADR 0022).
# ---------------------------------------------------------------------------

class _PlaneSolidLoads:
    """Fuerza de cuerpo y tracción de borde de los sólidos planos.

    La fuerza de cuerpo se integra con ``_LOAD_QUADRATURE``, la regla de la
    masa consistente del elemento: integra exactamente ``N_i·N_j``, y por
    tanto ``N_i·b`` con ``b`` del grado de la interpolación, aunque la regla
    de la rigidez sea reducida. La tracción se integra sobre la geometría
    real del borde (:func:`solidum.math.distributed_loads.edge_load`). Las
    dos admiten una constante o un campo de la posición.
    """
    _LOAD_QUADRATURE = "2x2"

    def compute_body_load(self, b) -> np.ndarray:
        """Vector nodal consistente ``∫ Nᵀ b · espesor dA``.

        Parameters
        ----------
        b : array (2,) o callable
            Fuerza de cuerpo por unidad de volumen en ejes globales:
            constante (``ρ·g`` para el peso propio) o campo ``b(x)`` de la
            posición ``x = (x, y)``.

        Returns
        -------
        ndarray (2·n_nodos,)
            Cargas equivalentes ``[fx_1, fy_1, ..., fx_n, fy_n]``.
        """
        pts, wts = QuadratureRegistry.get(self._LOAD_QUADRATURE)
        pts = np.asarray(pts, dtype=np.float64).reshape(len(wts), 2)
        coords = np.ascontiguousarray(self.get_coordinate_matrix(ndim=2))
        kin = type(self).BATCH_KINEMATICS
        B = np.empty((3, 2 * len(self.nodes)))
        detJ = np.array([kin(p, coords, B) for p in pts])
        if np.any(detJ <= 0.0):
            raise InvalidParameterError(  # geometría del elemento: un dato del modelo (la lectura la comprueba antes, fase iii)
                f"Jacobiano no positivo en {type(self).__name__} id={self.id}.")
        N = self.batch_shape_functions(pts)
        return body_load(N, detJ * np.asarray(wts) * self.thickness, N @ coords, b)

    def compute_edge_traction(self, edge: int, t) -> np.ndarray:
        """Vector nodal consistente ``∫_Γ Nᵀ t · espesor ds`` sobre un borde.

        Parameters
        ----------
        edge : int
            Índice del borde en ``EDGE_NODES``, que recorre el contorno en
            sentido antihorario (Quad: 0=(n0,n1), 1=(n1,n2), 2=(n2,n3),
            3=(n3,n0); Tri: 0=(n0,n1), 1=(n1,n2), 2=(n2,n0); los cuadráticos
            intercalan el nodo medio).
        t : array (2,) o callable
            Tracción en ejes globales: constante o campo ``t(x, n)`` de la
            posición y de la normal exterior unitaria del borde. Una presión
            ``p`` (positiva hacia el interior) es ``lambda x, n: -p * n``.
            Es siempre una carga **muerta** (sobre el borde sin deformar),
            también en los sólidos TL; la presión que sigue al borde deformado
            es ``Assembler.follower_pressure`` (ADR 0047).

        Returns
        -------
        ndarray (2·n_nodos,)
            Cargas equivalentes en los DOFs locales del elemento.
        """
        if not 0 <= edge < len(self.EDGE_NODES):
            raise ValueError(f"edge={edge} fuera de rango para {type(self).__name__} "
                             f"(0..{len(self.EDGE_NODES) - 1}).")
        local = self.EDGE_NODES[edge]
        X = self.get_coordinate_matrix(ndim=2)[list(local)]
        f_edge = edge_load(X, t) * self.thickness
        f = np.zeros(2 * len(self.nodes))
        for k, i in enumerate(local):
            f[2 * i:2 * i + 2] = f_edge[2 * k:2 * k + 2]
        return f


# ---------------------------------------------------------------------------
# Base interna compartida por todos los elementos sólidos 2D isoparamétricos
# de orden superior (cuadrático o más): Quad8, Quad9, Tri6.
# ---------------------------------------------------------------------------

class _HigherOrderSolid2D(_PlaneSolidLoads, Element):
    """Base interna para sólidos 2D isoparamétricos de orden superior.

    Comparte los bucles de Gauss para K, F_int, gauss state y masa
    consistente; las cargas distribuidas vienen de :class:`_PlaneSolidLoads`.
    Cada subclase declara las funciones de forma (``_SHAPE_FN``,
    ``_GRAD_FN``), la cuadratura por defecto del elemento
    (``_DEFAULT_QUADRATURE``), una cuadratura independiente para la matriz
    de masa (``_MASS_QUADRATURE``) y la misma para las cargas
    (``_LOAD_QUADRATURE``). El
    número de nodos se infiere de ``len(self.nodes)``: la base no
    presupone si la geometría es cuadrilátera o triangular.
    """
    DOF_NAMES = ['ux', 'uy']
    SPATIAL_DIM = 2
    STRAIN_DIM = 3
    # Camino por lotes (ADR 0014): cada subclase declara BATCH_KINEMATICS
    # con el kernel de su función de forma; el espesor escala dV.
    BATCH_SCALE = "thickness"
    _SHAPE_FN = staticmethod(lambda xi, eta: None)

    def batch_shape_functions(self, pts):
        return np.array([np.asarray(self._SHAPE_FN(p[0], p[1]), dtype=np.float64) for p in pts])
    _GRAD_FN = staticmethod(lambda xi, eta: None)
    _DEFAULT_QUADRATURE = "3x3"
    # Familia geométrica ("quad" | "tri") para validar la regla recibida.
    _QUADRATURE_FAMILY = "quad"
    # Cuadratura de la masa consistente: siempre una regla que integre
    # exactamente el producto cuadrático×cuadrático (orden 4), con
    # independencia de la regla de K (que puede ser reducida). ``None``
    # reusa la del elemento, pero ninguna subclase lo deja así.
    _MASS_QUADRATURE: str | None = None

    def __init__(self, element_id: int, nodes: List[Node], material: Material,
                 thickness: Annotated[float, Positive] = 1.0,
                 quadrature: str | tuple | None = None):
        self.points, self.weights, self.quadrature_key = resolve_quadrature(
            quadrature, self._DEFAULT_QUADRATURE, family=self._QUADRATURE_FAMILY,
        )
        self.thickness = thickness
        self.N_INTEGRATION_POINTS = len(self.points)
        super().__init__(element_id, nodes, material)

    @property
    def _n_nodes(self) -> int:
        return len(self.nodes)

    def compute_element_state(self, u_e: np.ndarray):
        n = self._n_nodes
        K_e = np.zeros((2 * n, 2 * n))
        F_int_e = np.zeros(2 * n)
        coords = self.get_coordinate_matrix(ndim=2)
        for idx, ((xi, eta), w) in enumerate(zip(self.points, self.weights)):
            B, detJ = _kinematics_higher_order(self._GRAD_FN, xi, eta, coords, n)
            strain = B @ u_e
            sigma, C, new_state = self.material_response(idx, strain)
            self.state.vars_trial[idx] = new_state
            self.state.stresses_trial[idx] = sigma
            K_contrib, F_contrib = compute_integrands(B, C, sigma, detJ, w, self.thickness)
            K_e += K_contrib
            F_int_e += F_contrib
        return K_e, F_int_e

    def compute_legacy_output(self, U_global: np.ndarray) -> dict:
        """API legada: devuelve ``{stress, strain}`` promediados sobre
        los puntos de Gauss del elemento (consumida por el VTK exporter
        y scripts de post-proceso libre).

        **No es el contrato del ADR 0002** — ese es :meth:`internal_forces`
        que devuelve ``ElementForces`` para barras/vigas/cables y ``None``
        para sólidos (ver docstring base en :class:`Element` para la
        deuda técnica documentada). Para acceso por punto de integración
        usar :meth:`compute_gauss_state`, que esta función agrega.
        """
        gs = self.compute_gauss_state(U_global)
        return {'stress': gs['stress'].mean(axis=0), 'strain': gs['strain'].mean(axis=0)}

    def compute_gauss_state(self, U_global: np.ndarray) -> dict:
        u_e = self.get_local_displacements(U_global)
        coords = self.get_coordinate_matrix(ndim=2)
        n = self._n_nodes
        n_g = self.N_INTEGRATION_POINTS
        nat = np.asarray(self.points, dtype=np.float64).reshape(n_g, 2)
        glb = np.zeros((n_g, 2))
        eps = np.zeros((n_g, 3))
        sig = np.zeros((n_g, 3))
        for idx, (xi, eta) in enumerate(self.points):
            N = self._SHAPE_FN(xi, eta)
            glb[idx] = N @ coords
            B, _ = _kinematics_higher_order(self._GRAD_FN, xi, eta, coords, n)
            strain = B @ u_e
            stress, _, _ = self.material_response(idx, strain)
            eps[idx] = strain
            sig[idx] = stress
        return {'points_natural': nat, 'points_global': glb,
                'strain': eps, 'stress': sig}

    def compute_mass_matrix(self, lumping: str = "consistent") -> np.ndarray:
        """Masa del elemento sólido 2D de orden superior (ADR 0009).

        **Consistente** (default): cuando la cuadratura del elemento integra
        exactamente el producto cuadrático×cuadrático (Quad8/Quad9 con 3×3,
        orden 5), la masa se integra con esa misma cuadratura — caso
        ``_MASS_QUADRATURE = None``. Cuando subintegra (Tri6 con ``tri_3``,
        orden 2, frente al producto de orden 4 de la masa), la subclase
        declara ``_MASS_QUADRATURE`` con una regla específica
        suficientemente exacta (e.g. ``tri_6``, Dunavant orden 4), evitando
        modos nulos espurios en M.

        **Lumped** (fase 2): HRZ canónico aplicado a la diagonal
        consistente. En Tri6/Quad8/Quad9 (con nodos intermedios o
        centroide) el HRZ preserva masa total y mantiene la
        proporcionalidad de la diagonal; row-sum daría masas negativas en
        los vértices y debe evitarse (Bathe FEP §9.2.4).

        Returns
        -------
        np.ndarray, shape (2·n_nodos, 2·n_nodos)
        """
        rho = self.material.density
        coords = self.get_coordinate_matrix(ndim=2)
        n = self._n_nodes
        if self._MASS_QUADRATURE is None:
            mass_points, mass_weights = self.points, self.weights
        else:
            mass_points, mass_weights = QuadratureRegistry.get(self._MASS_QUADRATURE)
        M_s = np.zeros((n, n))
        m_total = 0.0
        for (xi, eta), w in zip(mass_points, mass_weights):
            N = self._SHAPE_FN(xi, eta)
            _, detJ = _kinematics_higher_order(
                self._GRAD_FN, xi, eta, coords, n
            )
            weight = detJ * w * self.thickness
            M_s += rho * np.outer(N, N) * weight
            m_total += rho * weight
        M_consistent = _expand_scalar_mass(M_s)
        validate_lumping_kwarg(lumping, type(self).__name__)
        if lumping == "lumped":
            return lump_hrz(M_consistent, total_mass=m_total, n_translational_dirs=2)
        return M_consistent
