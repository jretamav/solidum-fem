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

Desde el paso 3, también los kernels de la salida por arreglos: la cinemática
de cada punto (``tl_family_points_kernel``, con fuerzas e incrementos a
pedido) y la ley de la familia en deformaciones dadas
(``material_points_kernel``); los usa ``_output_tl.py``.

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

from solidum.math.batch.signatures import (
    MATERIAL_POINTS_SIG,
    TL_CAPTURE_SIG,
    TL_FAMILY_SIG,
    TL_POINTS_SIG,
)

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


# ---------------------------------------------------------------------------
# Salida por arreglos (ADR 0046, paso 3)
# ---------------------------------------------------------------------------
#
# Cinemática de cada punto de los elementos de una familia TL, sin material ni
# estado: ``F``, ``E`` (Green-Lagrange) y ``dV₀``; con ``linear[e]``, la del
# padre (``F = I``, ``E = B·u`` con ``B = B_L(I)``, la de
# ``_point_kinematics(linearized=True)``). A pedido (arreglos no vacíos): las
# fuerzas ``f_e = Σ_g B_Lᵀ·S·dV₀`` con el mismo orden de sumas que
# ``_tl_element_integrals`` (con el ``S`` de la evaluación, las ``F_int`` del
# ensamblaje bit a bit), y los incrementos del modelo linealizado en una base
# capturada, ``δE = B_L·δu`` con la ``B_L`` del punto y ``δF = ∇₀δu`` exacto
# (``F(δu) − I`` perdería hasta 6 cifras; revisión del arquitecto del plan del
# paso 3, hallazgo 1). Mismas marcas que la evaluación.

@njit(cache=True)
def _tl_element_points(grad, tl_kin, tl_grad_u, e, X, u, pts, w, scale, linear, S, du,
                       F_out, E_out, dV_out, f_out, dE_out, dF_out, flags,
                       dN, Fd, E, B, zero, H):
    n_gp = pts.shape[0]
    n_dof = u.shape[1]
    n_sig = E.shape[0]
    d = Fd.shape[0]
    forces = f_out.shape[0] > 0
    increment = du.shape[0] > 0
    if forces:
        for i in range(n_dof):
            f_out[e, i] = 0.0
    for g in range(n_gp):
        row = e * n_gp + g
        detJ0 = grad(pts[g], X[e], dN)
        if not detJ0 > 0.0:
            flags[row] = FLAG_BAD_JACOBIAN
            continue
        if linear[e]:
            tl_kin(dN, zero, Fd, E, B)
            for a in range(n_sig):
                s = 0.0
                for i in range(n_dof):
                    s += B[a, i] * u[e, i]
                E[a] = s
        else:
            J = tl_kin(dN, u[e], Fd, E, B)
            if not J > 0.0:
                flags[row] = FLAG_INVERTED
                continue
        dV = detJ0 * w[g] * scale[e]
        dV_out[row] = dV
        for a in range(n_sig):
            E_out[row, a] = E[a]
        for k in range(d):
            for m in range(d):
                F_out[row, k, m] = Fd[k, m]
        if forces:
            for a in range(n_sig):
                sa = S[row, a] * dV
                for i in range(n_dof):
                    f_out[e, i] += B[a, i] * sa
        if increment:
            for a in range(n_sig):
                s = 0.0
                for i in range(n_dof):
                    s += B[a, i] * du[e, i]
                dE_out[row, a] = s
            tl_grad_u(dN, du[e], H)
            for k in range(d):
                for m in range(d):
                    dF_out[row, k, m] = H[k, m]


@njit(TL_POINTS_SIG, cache=True)
def tl_family_points_kernel(grad, tl_kin, tl_grad_u, X, u, pts, w, scale, linear, S, du,
                            F_out, E_out, dV_out, f_out, dE_out, dF_out, flags):
    n_elem = X.shape[0]
    n_nodes = X.shape[1]
    d = X.shape[2]
    n_dof = u.shape[1]
    n_sig = E_out.shape[1]
    dN = np.zeros((d, n_nodes))
    Fd = np.zeros((d, d))
    E = np.zeros(n_sig)
    B = np.zeros((n_sig, n_dof))
    zero = np.zeros(n_dof)
    H = np.zeros((d, d))
    for e in range(n_elem):
        _tl_element_points(grad, tl_kin, tl_grad_u, e, X, u, pts, w, scale, linear, S, du,
                           F_out, E_out, dV_out, f_out, dE_out, dF_out, flags,
                           dN, Fd, E, B, zero, H)


@njit(TL_POINTS_SIG, cache=True, parallel=True)
def tl_family_points_kernel_parallel(grad, tl_kin, tl_grad_u, X, u, pts, w, scale, linear, S,
                                     du, F_out, E_out, dV_out, f_out, dE_out, dF_out, flags):
    n_elem = X.shape[0]
    n_nodes = X.shape[1]
    d = X.shape[2]
    n_dof = u.shape[1]
    n_sig = E_out.shape[1]
    n_blocks = (n_elem + PARALLEL_BLOCK - 1) // PARALLEL_BLOCK
    for blk in prange(n_blocks):
        dN = np.zeros((d, n_nodes))
        Fd = np.zeros((d, d))
        E = np.zeros(n_sig)
        B = np.zeros((n_sig, n_dof))
        zero = np.zeros(n_dof)
        H = np.zeros((d, d))
        e0 = blk * PARALLEL_BLOCK
        e1 = min(n_elem, e0 + PARALLEL_BLOCK)
        for e in range(e0, e1):
            _tl_element_points(grad, tl_kin, tl_grad_u, e, X, u, pts, w, scale, linear, S, du,
                               F_out, E_out, dV_out, f_out, dE_out, dF_out, flags,
                               dN, Fd, E, B, zero, H)


# La ley de la familia en deformaciones dadas, punto a punto (la ``S`` de la
# salida del modelo linealizado, o la reevaluación de ``compute_gauss_state``),
# desde las filas ``S_in`` y sin tocar el estado. La deformación se copia a una
# zona de trabajo: el kernel del material la recibe como su entrada, igual
# que en la evaluación.

@njit(cache=True)
def _material_point(mat, p, E, S_in, S_scratch, params, C, sig_out, flags,
                    strain, sigma, C_out):
    n_sig = sig_out.shape[1]
    for a in range(n_sig):
        strain[a] = E[p, a]
    mat(strain, S_in[p], S_scratch[p], params, C, sigma, C_out, flags[p:p + 1])
    for a in range(n_sig):
        sig_out[p, a] = sigma[a]


@njit(MATERIAL_POINTS_SIG, cache=True)
def material_points_kernel(mat, E, S_in, S_scratch, params, C, sig_out, flags):
    n_sig = sig_out.shape[1]
    strain = np.zeros(n_sig)
    sigma = np.zeros(n_sig)
    C_out = np.zeros((n_sig, n_sig))
    for p in range(E.shape[0]):
        _material_point(mat, p, E, S_in, S_scratch, params, C, sig_out, flags,
                        strain, sigma, C_out)


@njit(MATERIAL_POINTS_SIG, cache=True, parallel=True)
def material_points_kernel_parallel(mat, E, S_in, S_scratch, params, C, sig_out, flags):
    n_sig = sig_out.shape[1]
    P = E.shape[0]
    n_blocks = (P + PARALLEL_BLOCK - 1) // PARALLEL_BLOCK
    for blk in prange(n_blocks):
        strain = np.zeros(n_sig)
        sigma = np.zeros(n_sig)
        C_out = np.zeros((n_sig, n_sig))
        p0 = blk * PARALLEL_BLOCK
        p1 = min(P, p0 + PARALLEL_BLOCK)
        for p in range(p0, p1):
            _material_point(mat, p, E, S_in, S_scratch, params, C, sig_out, flags,
                            strain, sigma, C_out)
