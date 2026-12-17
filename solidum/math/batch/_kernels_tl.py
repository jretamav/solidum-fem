"""Kernels de familia de los sólidos en Lagrangiano total (ADR 0046, paso 2).

El bucle exterior compilado de una familia TL, gemelo de ``kernels.py``: no
contiene física propia. Todo lo que hace cálculo llega como **función tipada**
(``signatures.py``): el gradiente de la referencia del elemento
(``BATCH_GRADIENT``, ``KIN_SIG``), la cinemática TL del punto (``F``,
``J = det F``, Green-Lagrange ``E`` y ``B_L(F)``, ``TL_KIN_SIG``), su rigidez
geométrica ``K_σ`` (``TL_GEO_SIG``) y la constitutiva (``MAT_SIG``). Son **las
mismas funciones compiladas que usa el camino por elemento**
(``solidum.math.tl_kinematics``, ``elements/solid_tl/_shared.py``).

Por qué funciones tipadas y no llamadas directas: Numba incrusta en el código
cacheado de un kernel las funciones que llama directamente y sólo invalida su
caché cuando cambia **este** archivo; un cambio futuro de la cinemática TL no
llegaría al camino por lotes (revisión del arquitecto del plan del paso 2,
hallazgo 1, *medido*). Por la misma razón las constantes se declaran aquí y
``family.py`` comprueba al cargar este módulo que coinciden con las de
``kernels.py``; y este archivo sólo importa de Solidum los tipos de
``signatures`` (prueba sintáctica).

Por qué un archivo aparte, privado: conservar bit a bit el kernel de pequeñas
deformaciones y su caché (ADR 0046 punto 3), y no cargar estos kernels en todo
análisis: el descubrimiento automático salta los módulos privados y
``family.py`` importa éste al construir la primera familia TL.

Mismo contrato que ``kernels.py``: variantes serie y paralela con la misma
aritmética (bit a bit iguales) y señalización sin excepciones:
``FLAG_BAD_JACOBIAN`` (−1) si la referencia está degenerada (error de malla) y
``FLAG_INVERTED`` (−2) si ``det F ≤ 0`` (elemento invertido: el paso no
converge; ADR 0046 punto 4). Quien llama (``Family``) convierte las marcas en
la excepción del camino por elemento.

La parte material ``B_Lᵀ·C_t·B_L`` y ``B_Lᵀ·S`` usa **los mismos bucles y el
mismo orden de sumas** que ``_element_integrals`` de ``kernels.py``: con
``u = 0`` (``F = I``), ``B_L`` es por valor la ``B`` del padre y ``K_σ(S = 0)``
suma ceros, así que la rigidez inicial de una familia TL es la de la familia
del padre bit a bit por valor (lo comprueba una prueba).
"""
import numpy as np
from numba import njit, prange

from solidum.math.batch.signatures import TL_CAPTURE_SIG, TL_FAMILY_SIG

# Marcas en ``flags`` y tamaño de bloque de la variante paralela. Son copias de
# las de ``kernels.py`` (Numba congela las globales al compilar y la caché de
# este archivo no vería un cambio de aquel): ``family.py`` comprueba que
# coinciden. Las incidencias del material usan +1.
FLAG_BAD_JACOBIAN = -1
FLAG_INVERTED = -2
PARALLEL_BLOCK = 32


@njit(cache=True)
def _tl_point(grad, tl_kin, e, g, X, u, pts, dN, Fd, E, B, flags, row):
    """Cinemática TL del punto ``g`` del elemento ``e``: escribe ``dN/dX``,
    ``F``, ``E`` y ``B_L`` y devuelve ``det J₀`` (``≤ 0`` con la marca puesta
    si el punto no es admisible)."""
    detJ0 = grad(pts[g], X[e], dN)
    # Mismo criterio que el camino por elemento (``not detJ0 > 0``): también
    # un NaN es error de malla y no un elemento invertido.
    if not detJ0 > 0.0:
        flags[row] = FLAG_BAD_JACOBIAN
        return -1.0
    J = tl_kin(dN, u[e], Fd, E, B)
    if not J > 0.0:
        flags[row] = FLAG_INVERTED
        return -1.0
    return detJ0


@njit(cache=True)
def _tl_element_integrals(grad, tl_kin, tl_geo, mat, e, X, u, pts, w, scale, S_in, S_out,
                          params, C, K, F, sig_out, flags, dN, Fd, E, B, CB, sigma, C_out):
    """``K_e = ∫(B_Lᵀ·C_t·B_L + K_σ) dV₀`` y ``F_e = ∫B_Lᵀ·S dV₀`` del
    elemento ``e`` (spec ``Quad4TL`` §9–§10)."""
    n_gp = pts.shape[0]
    n_dof = u.shape[1]
    n_sig = sig_out.shape[1]

    for i in range(n_dof):
        F[i] = 0.0
        for j in range(n_dof):
            K[i, j] = 0.0

    for g in range(n_gp):
        row = e * n_gp + g
        detJ0 = _tl_point(grad, tl_kin, e, g, X, u, pts, dN, Fd, E, B, flags, row)
        if detJ0 <= 0.0:
            continue

        Ct = mat(E, S_in[row], S_out[row], params, C, sigma, C_out, flags[row:row + 1])

        dV = detJ0 * w[g] * scale[e]

        # CB = (C_t · B_L) · dV   (mismo orden que _element_integrals)
        for a in range(n_sig):
            for j in range(n_dof):
                CB[a, j] = 0.0
            for b in range(n_sig):
                c = Ct[a, b]
                for j in range(n_dof):
                    CB[a, j] += c * B[b, j]
            for j in range(n_dof):
                CB[a, j] *= dV

        # K += B_Lᵀ · CB ;  F += B_Lᵀ · (S · dV)
        for a in range(n_sig):
            sa = sigma[a] * dV
            for i in range(n_dof):
                bai = B[a, i]
                F[i] += bai * sa
                for j in range(n_dof):
                    K[i, j] += bai * CB[a, j]

        # K += K_σ(S)
        tl_geo(dN, sigma, dV, K)

        for a in range(n_sig):
            sig_out[row, a] = sigma[a]


@njit(TL_FAMILY_SIG, cache=True)
def tl_family_kernel(grad, tl_kin, tl_geo, mat, X, u, pts, w, scale, S_in, S_out, params, C,
                     K_out, F_out, sig_out, flags):
    n_elem = X.shape[0]
    n_nodes = X.shape[1]
    d = X.shape[2]
    n_dof = u.shape[1]
    n_sig = sig_out.shape[1]

    dN = np.zeros((d, n_nodes))
    Fd = np.zeros((d, d))
    E = np.zeros(n_sig)
    B = np.zeros((n_sig, n_dof))
    CB = np.zeros((n_sig, n_dof))
    sigma = np.zeros(n_sig)
    C_out = np.zeros((n_sig, n_sig))

    for e in range(n_elem):
        _tl_element_integrals(grad, tl_kin, tl_geo, mat, e, X, u, pts, w, scale, S_in, S_out,
                              params, C, K_out[e], F_out[e], sig_out, flags,
                              dN, Fd, E, B, CB, sigma, C_out)


@njit(TL_FAMILY_SIG, cache=True, parallel=True)
def tl_family_kernel_parallel(grad, tl_kin, tl_geo, mat, X, u, pts, w, scale, S_in, S_out,
                              params, C, K_out, F_out, sig_out, flags):
    n_elem = X.shape[0]
    n_nodes = X.shape[1]
    d = X.shape[2]
    n_dof = u.shape[1]
    n_sig = sig_out.shape[1]
    n_blocks = (n_elem + PARALLEL_BLOCK - 1) // PARALLEL_BLOCK

    for blk in prange(n_blocks):
        dN = np.zeros((d, n_nodes))
        Fd = np.zeros((d, d))
        E = np.zeros(n_sig)
        B = np.zeros((n_sig, n_dof))
        CB = np.zeros((n_sig, n_dof))
        sigma = np.zeros(n_sig)
        C_out = np.zeros((n_sig, n_sig))
        e0 = blk * PARALLEL_BLOCK
        e1 = min(n_elem, e0 + PARALLEL_BLOCK)
        for e in range(e0, e1):
            _tl_element_integrals(grad, tl_kin, tl_geo, mat, e, X, u, pts, w, scale, S_in,
                                  S_out, params, C, K_out[e], F_out[e], sig_out, flags,
                                  dN, Fd, E, B, CB, sigma, C_out)


# ---------------------------------------------------------------------------
# Captura de la base de linealización (ADR 0048 punto 5) con cinemática TL
# ---------------------------------------------------------------------------
#
# Filas ``[E_b, S_b, vec(D_b)]`` de cada punto: la deformación de
# Green-Lagrange en ``u_b`` y la respuesta del material desde el estado
# confirmado con incremento nulo, sin tocar el de prueba. Es lo que registra
# por elemento la vista de captura dentro de ``compute_element_state(u_b)``.
# La ``E`` de una evaluación posterior en ``u_b`` es, bit a bit, ``E_b`` (misma
# función con los mismos datos), así que la ley afín por punto devuelve
# exactamente ``S_b`` y ``D_b`` en la base.

@njit(cache=True)
def _tl_element_capture(grad, tl_kin, mat, e, X, u, pts, S_in, S_scratch, params, C,
                        rows_out, flags, dN, Fd, E, B, sigma, C_out):
    n_gp = pts.shape[0]
    n_sig = C.shape[0]
    for g in range(n_gp):
        row = e * n_gp + g
        detJ0 = _tl_point(grad, tl_kin, e, g, X, u, pts, dN, Fd, E, B, flags, row)
        if detJ0 <= 0.0:
            continue
        Ct = mat(E, S_in[row], S_scratch[row], params, C, sigma, C_out, flags[row:row + 1])
        for a in range(n_sig):
            rows_out[row, a] = E[a]
            rows_out[row, n_sig + a] = sigma[a]
            for b in range(n_sig):
                rows_out[row, 2 * n_sig + a * n_sig + b] = Ct[a, b]


@njit(TL_CAPTURE_SIG, cache=True)
def tl_family_capture_kernel(grad, tl_kin, mat, X, u, pts, S_in, S_scratch, params, C,
                             rows_out, flags):
    n_elem = X.shape[0]
    n_nodes = X.shape[1]
    d = X.shape[2]
    n_dof = u.shape[1]
    n_sig = C.shape[0]
    dN = np.zeros((d, n_nodes))
    Fd = np.zeros((d, d))
    E = np.zeros(n_sig)
    B = np.zeros((n_sig, n_dof))
    sigma = np.zeros(n_sig)
    C_out = np.zeros((n_sig, n_sig))
    for e in range(n_elem):
        _tl_element_capture(grad, tl_kin, mat, e, X, u, pts, S_in, S_scratch, params, C,
                            rows_out, flags, dN, Fd, E, B, sigma, C_out)


@njit(TL_CAPTURE_SIG, cache=True, parallel=True)
def tl_family_capture_kernel_parallel(grad, tl_kin, mat, X, u, pts, S_in, S_scratch, params,
                                      C, rows_out, flags):
    n_elem = X.shape[0]
    n_nodes = X.shape[1]
    d = X.shape[2]
    n_dof = u.shape[1]
    n_sig = C.shape[0]
    n_blocks = (n_elem + PARALLEL_BLOCK - 1) // PARALLEL_BLOCK
    for blk in prange(n_blocks):
        dN = np.zeros((d, n_nodes))
        Fd = np.zeros((d, d))
        E = np.zeros(n_sig)
        B = np.zeros((n_sig, n_dof))
        sigma = np.zeros(n_sig)
        C_out = np.zeros((n_sig, n_sig))
        e0 = blk * PARALLEL_BLOCK
        e1 = min(n_elem, e0 + PARALLEL_BLOCK)
        for e in range(e0, e1):
            _tl_element_capture(grad, tl_kin, mat, e, X, u, pts, S_in, S_scratch, params, C,
                                rows_out, flags, dN, Fd, E, B, sigma, C_out)
