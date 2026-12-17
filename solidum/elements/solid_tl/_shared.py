"""Base e integrador común de los sólidos en Lagrangiano total (ADR 0046).

Formulación: spec ``docs/specs/Quad4TL.md`` (nivel N1: giros y
desplazamientos grandes, deformaciones pequeñas). Todo se escribe en la
configuración de referencia: los nodos guardan sus coordenadas iniciales y el
elemento recibe los desplazamientos totales ``u_e``. El material recibe la
deformación de Green-Lagrange ``E`` y devuelve el segundo esfuerzo de
Piola-Kirchhoff ``S`` con la firma de pequeñas deformaciones (spec §3), así que
los materiales se reutilizan sin cambio.

Dos piezas:

1. **Núcleos compilados por dimensión** (punto 2 del ADR 0046): de las
   derivadas ``dN/dX`` del punto (las del gradiente del padre,
   ``BATCH_GRADIENT``) y de ``u_e`` a ``F``, ``J = det F``, ``E`` en Voigt y
   ``B_L(F)`` (:func:`_tl2d_kinematics`, :func:`_tl3d_kinematics`), y la
   rigidez geométrica ``K_σ`` (:func:`_tl2d_geometric_stiffness`,
   :func:`_tl3d_geometric_stiffness`). ``H = ∇₀u`` se forma con ``dN/dX`` y
   ``u``, nunca restando posiciones (spec §2; lección del ADR 0007). La parte
   material ``B_Lᵀ·C_t·B_L`` y ``B_Lᵀ·S`` usa los mismos integrandos que el
   padre, de modo que con ``u = 0`` la rigidez es la del padre bit a bit.
2. **Base** :class:`TotalLagrangianSolid`, que comparten los diez sólidos TL
   (``Quad4TL(TotalLagrangianSolid, Quad4)``). No define ``__init__``: el
   lector valida los argumentos por la firma del constructor del padre.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from solidum.core.element import ElementInversionError
from solidum.elements.solid_2d._shared import compute_integrands
from solidum.elements.solid_3d._shared import _compute_integrands_3d
from solidum.math.finite_strain import almansi_strain, stress_measures


# ---------------------------------------------------------------------------
# Núcleos compilados 2D (Voigt [E_11, E_22, 2E_12]; deformación o esfuerzo
# plano: F_33 = 1 en la cinemática, spec §2).
# ---------------------------------------------------------------------------

@njit(cache=True)
def _tl2d_kinematics(dN_dx, u_e, F, E, B):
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
def _tl2d_geometric_stiffness(dN_dx, S, dV, K):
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
def _tl3d_kinematics(dN_dx, u_e, F, E, B):
    """Cinemática TL 3D de un punto: escribe ``F`` ``(3, 3)``, ``E`` ``(6,)``
    y ``B_L`` ``(6, 3n)`` y devuelve ``J = det F``. Misma construcción que
    :func:`_tl2d_kinematics`, con las filas de cortante en el orden de Voigt
    del proyecto ``(12, 23, 13)``."""
    n = dN_dx.shape[1]
    H = np.zeros((3, 3))
    for a in range(n):
        for k in range(3):
            uk = u_e[3 * a + k]
            for i in range(3):
                H[k, i] += uk * dN_dx[i, a]
    for k in range(3):
        for i in range(3):
            F[k, i] = H[k, i]
        F[k, k] += 1.0
    # (HᵀH)_IJ = Σ_k H_kI·H_kJ
    E[0] = H[0, 0] + 0.5 * (H[0, 0] * H[0, 0] + H[1, 0] * H[1, 0] + H[2, 0] * H[2, 0])
    E[1] = H[1, 1] + 0.5 * (H[0, 1] * H[0, 1] + H[1, 1] * H[1, 1] + H[2, 1] * H[2, 1])
    E[2] = H[2, 2] + 0.5 * (H[0, 2] * H[0, 2] + H[1, 2] * H[1, 2] + H[2, 2] * H[2, 2])
    E[3] = H[0, 1] + H[1, 0] + (H[0, 0] * H[0, 1] + H[1, 0] * H[1, 1] + H[2, 0] * H[2, 1])
    E[4] = H[1, 2] + H[2, 1] + (H[0, 1] * H[0, 2] + H[1, 1] * H[1, 2] + H[2, 1] * H[2, 2])
    E[5] = H[0, 2] + H[2, 0] + (H[0, 0] * H[0, 2] + H[1, 0] * H[1, 2] + H[2, 0] * H[2, 2])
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
def _tl3d_geometric_stiffness(dN_dx, S, dV, K):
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


def _voigt_to_tensor(v: np.ndarray, engineering: bool) -> np.ndarray:
    """Tensores ``(n, d, d)`` de vectores de Voigt ``(n, 3)`` o ``(n, 6)`` del
    proyecto; ``engineering`` divide las componentes de cortante entre 2
    (deformaciones)."""
    v = np.atleast_2d(np.asarray(v, dtype=np.float64))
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


def _principal_values(E_voigt: np.ndarray) -> np.ndarray:
    """Valores principales ``(n, d)`` de deformaciones en Voigt *engineering*."""
    return np.linalg.eigvalsh(_voigt_to_tensor(E_voigt, engineering=True))


# Núcleos por dimensión espacial: (cinemática, rigidez geométrica, componentes
# de Voigt).
_KERNELS = {
    2: (_tl2d_kinematics, _tl2d_geometric_stiffness, 3),
    3: (_tl3d_kinematics, _tl3d_geometric_stiffness, 6),
}


class TotalLagrangianSolid:
    """Base de los sólidos en Lagrangiano total (ADR 0046, punto 1).

    Se combina con el elemento padre, ``Quad4TL(TotalLagrangianSolid,
    Quad4)``: hereda del padre los nodos, la interpolación, la cuadratura, las
    cargas muertas, la masa y la celda de referencia, y sustituye sólo la
    cinemática. Lo que el padre aporta al integrador es su gradiente
    ``BATCH_GRADIENT`` (``detJ₀ = grad(pt, coords, dN_dx)``, el jacobiano de la
    referencia), que cada clase TL declara en su propio cuerpo.

    El almacén de estado (``ElementState``) guarda lo que devuelve el
    material: ``S`` en ``stresses``. La conversión a Cauchy es de la salida.
    """

    def _tl_setup(self):
        """``(d, coords, puntos, pesos, escala)`` del elemento: dimensión
        espacial, coordenadas de referencia contiguas, cuadratura y factor del
        diferencial de volumen (el espesor en 2D)."""
        cls = type(self)
        d = len(cls.DOF_NAMES)
        coords = np.ascontiguousarray(self.get_coordinate_matrix(ndim=d))
        pts, wts = self.batch_quadrature()
        scale_attr = cls.BATCH_SCALE
        scale = 1.0 if scale_attr is None else float(getattr(self, scale_attr))
        return d, coords, pts, wts, scale

    def _tl_gradient(self, pt, coords, dN_dx) -> float:
        """``det J₀`` del punto y ``dN/dX`` en ``dN_dx``; ``ValueError`` si la
        referencia está degenerada (error de malla, como en el padre)."""
        detJ0 = type(self).BATCH_GRADIENT(pt, coords, dN_dx)
        if not detJ0 > 0.0:
            raise ValueError(
                f"{type(self).__name__}(id={self.id}): jacobiano negativo o cero en la "
                f"configuración de referencia. Revisa la conectividad (orden antihorario "
                f"en 2D, volumen positivo en 3D) o la distorsión.")
        return detJ0

    def _tl_integrands(self, d, B, C, S, detJ0, w, scale):
        """Parte material ``B_Lᵀ·C_t·B_L·dV₀`` y ``B_Lᵀ·S·dV₀`` con los
        integrandos del padre."""
        if d == 2:
            return compute_integrands(B, C, S, detJ0, w, scale)
        return _compute_integrands_3d(B, C, S, detJ0 * scale, w)

    def compute_element_state(self, u_e: np.ndarray):
        """``(K_e, f_int)`` en Lagrangiano total (spec §9–§10):
        ``K = ∫B_LᵀC_tB_L dV₀ + K_σ`` y ``f = ∫B_LᵀS dV₀``.

        Lanza :class:`~solidum.core.element.ElementInversionError` si
        ``det F ≤ 0`` en algún punto (spec §13): la configuración no es
        admisible y el paso no converge."""
        d, coords, pts, wts, scale = self._tl_setup()
        kin, geo, nv = _KERNELS[d]
        n = len(self.nodes)
        ndof = d * n
        u_e = np.ascontiguousarray(u_e, dtype=np.float64)
        K_e = np.zeros((ndof, ndof))
        f_e = np.zeros(ndof)
        dN_dx = np.empty((d, n))
        F = np.empty((d, d))
        B = np.empty((nv, ndof))
        for idx in range(pts.shape[0]):
            detJ0 = self._tl_gradient(pts[idx], coords, dN_dx)
            E = np.empty(nv)
            J = kin(dN_dx, u_e, F, E, B)
            if not J > 0.0:
                raise ElementInversionError(self.id, type(self).__name__, idx, J)
            S, C, new_state = self.material_response(idx, E)
            self.state.vars_trial[idx] = new_state
            self.state.stresses_trial[idx] = S
            K_c, f_c = self._tl_integrands(d, B, C, np.asarray(S, dtype=np.float64),
                                           detJ0, wts[idx], scale)
            K_e += K_c
            f_e += f_c
            geo(dN_dx, np.asarray(S, dtype=np.float64), detJ0 * wts[idx] * scale, K_e)
        self.state.linearized_trial = False
        return K_e, f_e

    def compute_linearized_state(self, u_e: np.ndarray):
        """Evaluación de un análisis lineal: la linealización en ``u = 0``,
        que es el elemento padre (``E → B·u``, ``S → σ``; spec §9, Q4)."""
        K_e, f_e = super(TotalLagrangianSolid, self).compute_element_state(u_e)
        self.state.linearized_trial = True
        return K_e, f_e

    # ------------------------------------------------------------------
    # Cinemática y medidas en cada punto (salida, energía, rango)
    # ------------------------------------------------------------------

    def _point_kinematics(self, U_global: np.ndarray, linearized: bool):
        """``(F, E, B_L, dV₀)`` en cada punto: ``F`` ``(n_g, d, d)``, ``E``
        ``(n_g, n_v)``, ``B_L`` ``(n_g, n_v, n_dof)`` y ``dV₀`` ``(n_g,)``. Con
        ``linearized``, la cinemática del padre: ``F = I``, ``E = B·u``,
        ``B_L = B``. Sólo cinemática."""
        d, coords, pts, wts, scale = self._tl_setup()
        kin, _, nv = _KERNELS[d]
        n = len(self.nodes)
        ndof = d * n
        u_e = np.ascontiguousarray(self.get_local_displacements(U_global), dtype=np.float64)
        n_g = pts.shape[0]
        F = np.empty((n_g, d, d))
        E = np.empty((n_g, nv))
        B = np.empty((n_g, nv, ndof))
        dV = np.empty(n_g)
        dN_dx = np.empty((d, n))
        zero = np.zeros(ndof)
        for g in range(n_g):
            detJ0 = self._tl_gradient(pts[g], coords, dN_dx)
            kin(dN_dx, zero if linearized else u_e, F[g], E[g], B[g])
            if linearized:
                E[g] = B[g] @ u_e
            dV[g] = detJ0 * wts[g] * scale
        return F, E, B, dV

    def _stored(self, trial: bool):
        """``(S, vars, linearized)`` del estado confirmado (o de prueba)."""
        st = self.state
        S = st.stresses_trial if trial else st.stresses
        vars_ = st.vars_trial if trial else st.vars
        linearized = st.linearized_trial if trial else self.linearized_kinematics
        return np.array([np.asarray(s, dtype=np.float64) for s in S]), vars_, linearized

    def compute_point_output(self, U_global: np.ndarray, trial: bool = False) -> dict:
        """Medidas de salida en cada punto desde el estado guardado, sin volver
        a evaluar el material (ADR 0046 punto 5; spec §14), que pide la
        plantilla ``point_output``:

        - ``stress``: Cauchy ``(n_g, 6)`` ``[xx, yy, zz, xy, yz, xz]``, en ejes
          globales de la configuración deformada;
        - ``pk2_stress``: PK2 ``(n_g, 6)``, en ejes de la referencia;
        - ``strain``: Almansi ``(n_g, n_v)`` (Voigt *engineering*);
        - ``green_lagrange_strain``: ``E`` ``(n_g, n_v)``;
        - ``F``: ``(n_g, d, d)``.

        En 2D la componente ``zz`` sale de ``S_33``, que da el material con su
        fórmula de fuera del plano aplicada a ``S``. Si el estado viene de un
        análisis lineal (linealización en ``u = 0``), ``F = I``: las cuatro
        medidas son las del padre. Con una base capturada sobre una etapa no
        lineal y ``U`` fuera de ella, la plantilla pide en su lugar
        :meth:`linearized_point_output`."""
        S, vars_, linearized = self._stored(trial)
        F, E, _, _ = self._point_kinematics(U_global, linearized)
        S33 = None
        if S.shape[1] == 3:
            S33 = np.array([self.point_out_of_plane_stress(g, S[g], trial)
                            for g in range(S.shape[0])])
        cauchy, pk2 = stress_measures(F, S, S33)
        return {"stress": cauchy, "pk2_stress": pk2, "strain": almansi_strain(F, E),
                "green_lagrange_strain": E, "F": F}

    def compute_gauss_state(self, U_global: np.ndarray) -> dict:
        """Estado en cada punto de Gauss, como el del padre: el material se
        evalúa en ``U_global`` con las variables internas confirmadas.

        ``stress`` es Cauchy y ``strain`` Almansi (ejes globales de la
        configuración deformada), con las claves adicionales ``stress_zz``
        (2D: ``σ_33``), ``pk2_stress``, ``pk2_stress_zz`` y
        ``green_lagrange_strain``. Las posiciones ``points_global`` son las de
        la referencia (el punto material). Con el estado de un análisis lineal,
        los valores del padre. Con una base capturada sobre una etapa no
        lineal y ``U`` fuera de ella, las medidas del modelo linealizado en
        ``U`` (las de :meth:`linearized_point_output`; ADR 0048, paso C)."""
        du = self._base_increment(U_global)
        m = (self._linearized_point_measures(du) if du is not None
             else self._point_measures(U_global, self.linearized_kinematics))
        F, E, cauchy, pk2, S, S33 = (m["F"], m["green_lagrange_strain"], m["stress"],
                                     m["pk2_stress"], m["S"], m["S33"])
        strain = m["strain"]
        pts, _ = self.batch_quadrature()
        d = pts.shape[1]
        Nf = self.batch_shape_functions(pts)
        coords = self.get_coordinate_matrix(ndim=d)
        out = {"points_natural": pts.copy(),
               "points_global": None if Nf is None else Nf @ coords,
               "strain": strain, "green_lagrange_strain": E}
        if E.shape[1] == 3:
            out["stress"] = cauchy[:, [0, 1, 3]]
            out["stress_zz"] = cauchy[:, 2]
            out["pk2_stress"] = S
            out["pk2_stress_zz"] = S33
        else:
            out["stress"] = cauchy
            out["pk2_stress"] = pk2
        return out

    # ------------------------------------------------------------------
    # Salida del modelo linealizado sobre una base capturada (ADR 0048, paso C)
    # ------------------------------------------------------------------

    def _linearized_point_measures(self, du: np.ndarray) -> dict:
        """Medidas de cada punto en el modelo linealizado en la base capturada,
        para el incremento local ``du = u_e − u_b`` (spec ``NewmarkSolver``
        §3): la cinemática de la base (``F_b``, ``E_b``, ``B_L(u_b)``), los
        incrementos ``δF = ∇₀δu`` y ``δE = B_L(u_b)·δu``, el PK2 ``S_lin`` del
        material en ``E_b + δE`` (la respuesta afín del punto; sin registro, la
        ley elástica lineal, exacta) con su ``S_33`` (2D) por el acceso fuera
        del plano, y las medidas convertidas por las funciones linealizadas
        (``F`` es ``F_b``: la que lleva los ángulos a la deformada). ``S_b``,
        el PK2 confirmado (el de la base).

        Puro (revisión del plan del paso C, hallazgo 8): no llama a la
        evaluación del elemento ni a ``base_response``, y no toca el estado."""
        from solidum.math.finite_strain import linearized_almansi, linearized_stress_measures
        d, coords, pts, wts, scale = self._tl_setup()
        kin, _, nv = _KERNELS[d]
        n = len(self.nodes)
        u_b = np.ascontiguousarray(self._base_displacements(), dtype=np.float64)
        du = np.asarray(du, dtype=np.float64)
        n_g = pts.shape[0]
        F_b = np.empty((n_g, d, d))
        E_b = np.empty((n_g, nv))
        dF = np.empty((n_g, d, d))
        dE = np.empty((n_g, nv))
        dN_dx = np.empty((d, n))
        B = np.empty((nv, d * n))
        du_nodes = du.reshape(n, d)
        for g in range(n_g):
            self._tl_gradient(pts[g], coords, dN_dx)
            kin(dN_dx, u_b, F_b[g], E_b[g], B)
            # δH_kI = Σ_a δu_ak·N_a,I
            dF[g] = du_nodes.T @ dN_dx.T
            dE[g] = B @ du
        S_b, _, _ = self._stored(trial=False)
        S_lin = np.array([np.asarray(self.material_probe(g, E_b[g] + dE[g])[0],
                                     dtype=np.float64).reshape(nv) for g in range(n_g)])
        S33 = S33_b = None
        if nv == 3:
            S33_b = np.array([self.point_out_of_plane_stress(g, S_b[g]) for g in range(n_g)])
            S33 = np.array([self.point_out_of_plane_stress(g, S_lin[g]) for g in range(n_g)])
        cauchy, pk2 = linearized_stress_measures(
            F_b, S_b, dF, S_lin - S_b, S33_b, None if S33 is None else S33 - S33_b)
        return {"stress": cauchy, "pk2_stress": pk2,
                "strain": linearized_almansi(F_b, E_b, dF, dE),
                "green_lagrange_strain": E_b + dE, "F": F_b,
                "S": S_lin, "S33": np.zeros(n_g) if S33 is None else S33}

    def _point_state(self, U_global: np.ndarray, linearized: bool):
        """``(F, E, S, S_33)`` de cada punto desde ``U_global``: la cinemática
        completa o, con ``linearized``, la del padre (``F = I``, ``E = B·u``),
        y ``S`` = la respuesta del material en ``E`` con las variables
        confirmadas (una consulta auxiliar, ``material_probe``; con una base
        instalada, la afín de su registro), con su ``S_33`` (2D) por el acceso
        fuera del plano (``None`` en 3D). Puro: no toca el estado."""
        F, E, _, _ = self._point_kinematics(U_global, linearized)
        n_g, nv = E.shape
        S = np.array([np.asarray(self.material_probe(g, E[g].copy())[0],
                                 dtype=np.float64).reshape(nv) for g in range(n_g)])
        S33 = None
        if nv == 3:
            S33 = np.array([self.point_out_of_plane_stress(g, S[g]) for g in range(n_g)])
        return F, E, S, S33

    def _point_measures(self, U_global: np.ndarray, linearized: bool) -> dict:
        """Las medidas de :meth:`_point_state` convertidas (Cauchy y PK2,
        Almansi): las de :meth:`compute_gauss_state` sin base capturada y,
        con ``linearized``, las del modelo linealizado en la base virgen."""
        F, E, S, S33 = self._point_state(U_global, linearized)
        cauchy, pk2 = stress_measures(F, S, S33)
        return {"stress": cauchy, "pk2_stress": pk2, "strain": almansi_strain(F, E),
                "green_lagrange_strain": E, "F": F, "S": S,
                "S33": np.zeros(E.shape[0]) if S33 is None else S33}

    def _virgin_point_measures(self, U_global: np.ndarray) -> dict:
        """Medidas de cada punto en el modelo linealizado en la base virgen
        (``u = 0``), en ``U_global``: las del padre (spec §9, Q4), ``F = I``,
        ``E = B·u`` y ``S`` = la respuesta del material en ``E`` (la afín del
        registro en ``u = 0``, o la ley elástica lineal, exacta), con su
        ``S_33`` (2D) por el acceso fuera del plano; Cauchy y PK2 coinciden y
        Almansi es ``E``. Las mismas fórmulas con que el registro de la
        evaluación linealizada se convierte en :meth:`compute_point_output`,
        desde ``U`` (paso C-ii del ADR 0048). Puro: no toca el estado."""
        return self._point_measures(U_global, True)

    def linearized_point_stresses(self, U_global: np.ndarray) -> np.ndarray:
        """El PK2 de cada punto (la medida que guarda el elemento) en el modelo
        linealizado en ``U_global`` sobre la base instalada (ADR 0048, paso C;
        lo pide ``output_point_stresses`` donde el registro no vale): con una
        base capturada, ``S_lin``, la respuesta afín del material en ``E_b +
        B_L(u_b)·δu``; con la virgen, la del padre en ``B·u``."""
        if self.linearized_kinematics:
            return self._point_state(U_global, True)[2]
        du = self._base_increment(U_global)
        if du is None:
            return self._stored(trial=False)[0]
        return self._linearized_point_measures(du)["S"]

    def linearized_point_output(self, U_global: np.ndarray) -> dict:
        """La salida de ``point_output`` en el modelo linealizado en
        ``U_global`` sobre la base instalada (ADR 0048, paso C): con una base
        capturada (spec ``NewmarkSolver`` §3), Cauchy y Almansi por las
        funciones linealizadas, ``S_lin`` y ``E_b + δE``, y ``F = F_b``, con
        las variables internas de la base (Diálogo de ``Quad4TL``, Q16 (d));
        con la virgen, las medidas del padre (Q4)."""
        keys = ("stress", "pk2_stress", "strain", "green_lagrange_strain", "F")
        if self.linearized_kinematics:
            m = self._virgin_point_measures(U_global)
            return {k: m[k] for k in keys}
        du = self._base_increment(U_global)
        if du is None:
            return self.compute_point_output(U_global, False)
        m = self._linearized_point_measures(du)
        return {k: m[k] for k in keys}

    # ------------------------------------------------------------------
    # Energía almacenada (ADR 0038, enmienda del 2026-11-29; spec §14)
    # ------------------------------------------------------------------

    def compute_stored_energy(self, U_global: np.ndarray, trial: bool = False) -> float:
        """``Σ_g ½·S:E·dV₀`` con ``S`` del estado guardado y ``E`` de
        ``U_global``. ``½·u_e·f_e`` contaría el movimiento de cuerpo rígido.
        Es la energía recuperable sólo con materiales de la secante (la salida
        lo exige). Con el estado de un análisis lineal, ``½·σ:(B·u)·dV``."""
        S, _, linearized = self._stored(trial)
        _, E, _, dV = self._point_kinematics(U_global, linearized)
        # S·E en Voigt: cortante tensorial por cortante engineering = S:E.
        return 0.5 * float(np.sum(np.sum(S * E, axis=1) * dV))

    def compute_nodal_forces(self, U_global: np.ndarray, trial: bool = False) -> np.ndarray:
        """``f_e = Σ_g B_L(F)ᵀ·S·dV₀`` en ``U_global`` con ``S`` del estado
        guardado: las fuerzas internas de ese estado, sin evaluar el material."""
        S, _, linearized = self._stored(trial)
        _, _, B, dV = self._point_kinematics(U_global, linearized)
        return np.einsum("gvi,gv,g->i", B, S, dV)

    def small_strain_measures(self, U_global: np.ndarray) -> dict[str, float]:
        """``green_lagrange``: la mayor deformación principal de Green-Lagrange
        en valor absoluto en los puntos del elemento (spec §14, ADR 0045). En
        2D, los valores principales del tensor del plano y, en esfuerzo plano,
        ``|E_33|`` del material cuando lo da (``out_of_plane_strain`` con el
        estado confirmado; decisión del usuario del 2026-11-30, Q10). No toca
        el estado."""
        E = self.green_lagrange_strains(U_global)
        worst = float(np.max(np.abs(_principal_values(E))))
        if E.shape[1] == 3:
            S, _, _ = self._stored(trial=False)
            for g in range(S.shape[0]):
                e33 = self.point_out_of_plane_strain(g, S[g])
                if e33 is not None:
                    worst = max(worst, abs(float(e33)))
        return {"green_lagrange": worst}

    def green_lagrange_strains(self, U_global: np.ndarray) -> np.ndarray:
        """``E`` en Voigt en cada punto de integración ``(n_g, n_voigt)`` en
        ``U_global``: sólo cinemática, sin evaluar el material ni tocar el
        estado."""
        d, coords, pts, wts, scale = self._tl_setup()
        kin, _, nv = _KERNELS[d]
        n = len(self.nodes)
        u_e = np.ascontiguousarray(self.get_local_displacements(U_global), dtype=np.float64)
        dN_dx = np.empty((d, n))
        F = np.empty((d, d))
        B = np.empty((nv, d * n))
        out = np.empty((pts.shape[0], nv))
        for idx in range(pts.shape[0]):
            self._tl_gradient(pts[idx], coords, dN_dx)
            kin(dN_dx, u_e, F, out[idx], B)
        return out
