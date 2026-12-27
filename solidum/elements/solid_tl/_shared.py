"""Base e integrador común de los sólidos en Lagrangiano total (ADR 0046).

Formulación: spec ``docs/specs/Quad4TL.md`` (nivel N1: giros y
desplazamientos grandes, deformaciones pequeñas). Todo se escribe en la
configuración de referencia: los nodos guardan sus coordenadas iniciales y el
elemento recibe los desplazamientos totales ``u_e``. El material recibe la
deformación de Green-Lagrange ``E`` y devuelve el segundo esfuerzo de
Piola-Kirchhoff ``S`` con la firma de pequeñas deformaciones (spec §3), así que
los materiales se reutilizan sin cambio.

Dos piezas:

1. **Núcleos compilados por dimensión** (punto 2 del ADR 0046), en
   :mod:`solidum.math.tl_kinematics` (los comparte el kernel por lotes de
   ``math/batch/_kernels_tl.py``; paso 2): de las derivadas ``dN/dX`` del punto
   (las del gradiente del padre, ``BATCH_GRADIENT``) y de ``u_e`` a ``F``,
   ``J = det F``, ``E`` en Voigt y ``B_L(F)``, y la rigidez geométrica
   ``K_σ``. La parte material ``B_Lᵀ·C_t·B_L`` y ``B_Lᵀ·S`` usa los mismos
   integrandos que el padre, de modo que con ``u = 0`` la rigidez es la del
   padre bit a bit.
2. **Base** :class:`TotalLagrangianSolid`, que comparten los diez sólidos TL
   (``Quad4TL(TotalLagrangianSolid, Quad4)``). No define ``__init__``: el
   lector valida los argumentos por la firma del constructor del padre.
"""
from __future__ import annotations

import numpy as np

from solidum.core.element import (POINT_OUTPUT_OUT_OF_PLANE_KEYS, ElementInversionError,
                                  element_dimension)
from solidum.elements.solid_2d._shared import compute_integrands
from solidum.elements.solid_3d._shared import _compute_integrands_3d
from solidum.math.finite_strain import (
    almansi_out_of_plane,
    almansi_strain,
    principal_strains,
    stress_measures,
)
from solidum.math.tl_kinematics import POINT_FUNCTIONS


# Núcleos por dimensión espacial: (cinemática, rigidez geométrica, componentes
# de Voigt). Las funciones son las de ``POINT_FUNCTIONS``, la misma tabla que
# recibe el kernel por lotes (revisión del diff del paso 2, hallazgo 8).
_KERNELS = {d: (POINT_FUNCTIONS[d].kinematics, POINT_FUNCTIONS[d].geometric_stiffness, nv)
            for d, nv in ((2, 3), (3, 6))}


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

    # --- presión seguidora (ADR 0047, punto 2; spec Quad4TL §12) -------------------

    def follower_surface_data(self, kind: str, index: int):
        """Datos del borde (``kind = "edge"``, 2D) o la cara (``"face"``, 3D)
        ``index`` para la presión seguidora (:class:`~solidum.math.
        follower_pressure.FollowerSurface`): nodos locales, ``N``, ``∂N``,
        pesos y espesor, construidos con lo que el padre declara para sus
        cargas muertas (``EDGE_NODES`` y la interpolación de Lagrange del
        borde; ``FACE_NODES``, ``_FACE_N_FN``, ``_FACE_DN_FN``,
        ``_FACE_QUADRATURE``). Un sólido TL nuevo la tiene sin escribir nada."""
        from solidum.math.follower_pressure import edge_surface, face_surface
        cls = type(self)
        dim = len(cls.DOF_NAMES)
        if kind not in ("edge", "face"):
            raise ValueError(f"{cls.__name__}: kind={kind!r}; se esperaba 'edge' o 'face'.")
        declared = getattr(cls, "EDGE_NODES" if kind == "edge" else "FACE_NODES", None)
        if (kind == "edge") != (dim == 2) or not declared:
            what = "bordes (sólidos 2D)" if kind == "edge" else "caras (sólidos 3D)"
            raise ValueError(f"{cls.__name__}: la presión seguidora sobre {what} no aplica a "
                             f"este elemento.")
        if not 0 <= index < len(declared):
            raise ValueError(f"{cls.__name__}(id={self.id}): {kind}={index} fuera de rango "
                             f"(0..{len(declared) - 1}).")
        local = declared[index]
        if kind == "edge":
            return edge_surface(local, float(self.thickness))
        return face_surface(local, cls._FACE_N_FN, cls._FACE_DN_FN, cls._FACE_QUADRATURE)

    def compute_edge_follower_pressure(self, edge: int, p, u_e: np.ndarray):
        """``(f, K_L)`` de una presión seguidora ``p`` sobre el borde ``edge``
        (2D) en el estado ``u_e`` (desplazamientos totales del elemento), en
        sus grados de libertad locales: ``f_a = −t₀∫p N_a Q x_,ξ dξ`` y
        ``K_L = −∂f/∂u`` (spec §12). ``p``: constante o campo ``p(X)`` de la
        posición de referencia; ``p > 0`` empuja hacia el sólido."""
        from solidum.math.follower_pressure import element_follower_pressure
        return element_follower_pressure(self, self.follower_surface_data("edge", edge), p, u_e)

    def compute_face_follower_pressure(self, face: int, p, u_e: np.ndarray):
        """``(f, K_L)`` de una presión seguidora ``p`` sobre la cara ``face``
        (3D) en el estado ``u_e``, en los grados de libertad locales:
        ``f_a = −∫p N_a (x_,s × x_,r) ds dr`` y ``K_L = −∂f/∂u`` (spec §12)."""
        from solidum.math.follower_pressure import element_follower_pressure
        return element_follower_pressure(self, self.follower_surface_data("face", face), p, u_e)

    def _tl_setup(self):
        """``(d, coords, puntos, pesos, escala)`` del elemento: dimensión
        espacial, coordenadas de referencia contiguas, cuadratura y factor del
        diferencial de volumen (el espesor en 2D)."""
        cls = type(self)
        d = element_dimension(cls)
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
        ``B_L = B``. Sólo cinemática. Con ``U_global`` que invierte el elemento
        (``det F ≤ 0``), :class:`~solidum.core.element.ElementInversionError`,
        como por lotes (revisión del arquitecto del plan del paso 3, hallazgo
        8): un estado convergido nunca la tiene."""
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
            J = kin(dN_dx, zero if linearized else u_e, F[g], E[g], B[g])
            if linearized:
                E[g] = B[g] @ u_e
            elif not J > 0.0:
                raise ElementInversionError(self.id, type(self).__name__, g, J)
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
        - ``F``: ``(n_g, d, d)``;
        - en 2D, ``green_lagrange_strain_zz`` y ``strain_zz`` ``(n_g,)``: ``E_33``
          y ``e_33`` (:meth:`_out_of_plane_strain_keys`).

        En 2D la componente ``zz`` de los esfuerzos sale de ``S_33``, que da el
        material con su fórmula de fuera del plano aplicada a ``S``, y la de
        las deformaciones, de ``E_33``, igual. Si el estado viene de un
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
                "green_lagrange_strain": E, "F": F,
                **self._out_of_plane_strain_keys(S, trial)}

    def _out_of_plane_strain_keys(self, S: np.ndarray, trial: bool = False) -> dict:
        """En 2D, ``green_lagrange_strain_zz``: ``E_33`` de cada punto, la que
        da el material con su fórmula de fuera del plano aplicada al PK2 del
        plano ``S`` y las variables confirmadas (o de prueba), por el acceso
        único (con una base capturada, su linealización; ``NaN`` donde el
        material no la da); ``strain_zz``: Almansi
        (:func:`almansi_out_of_plane`), ``(n_g,)``; y ``strain_zz_known``,
        dónde la da ``(n_g,)``. En 3D, ninguna: las dos
        van en el Voigt de seis componentes."""
        if S.shape[1] != 3:
            return {}
        from solidum.core.material import out_of_plane_strain_values
        values = [self.point_out_of_plane_strain(g, S[g], trial) for g in range(S.shape[0])]
        e33 = out_of_plane_strain_values(self.material, values)
        # Lo desconocido, fuera de banda (ADR 0049, punto 12, paso 6a-ii).
        known = np.full(S.shape[0], e33 is not None)
        if e33 is None:
            e33 = np.full(S.shape[0], np.nan)
        return dict(zip(POINT_OUTPUT_OUT_OF_PLANE_KEYS,
                        (almansi_out_of_plane(e33), e33, known)))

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
        grad_u = POINT_FUNCTIONS[d].displacement_gradient
        n = len(self.nodes)
        u_b = np.ascontiguousarray(self._base_displacements(), dtype=np.float64)
        du = np.ascontiguousarray(du, dtype=np.float64)
        n_g = pts.shape[0]
        F_b = np.empty((n_g, d, d))
        E_b = np.empty((n_g, nv))
        dF = np.empty((n_g, d, d))
        dE = np.empty((n_g, nv))
        dN_dx = np.empty((d, n))
        B = np.empty((nv, d * n))
        for g in range(n_g):
            self._tl_gradient(pts[g], coords, dN_dx)
            J = kin(dN_dx, u_b, F_b[g], E_b[g], B)
            if not J > 0.0:
                raise ElementInversionError(self.id, type(self).__name__, g, J)
            # δF = ∇₀δu (δH_kI = Σ_a δu_ak·N_a,I), la misma función que el
            # kernel por lotes; δE = B_L(u_b)·δu.
            grad_u(dN_dx, du, dF[g])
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
        else:
            du = self._base_increment(U_global)
            if du is None:
                return self.compute_point_output(U_global, False)
            m = self._linearized_point_measures(du)
        # En 2D, las componentes 33 de las deformaciones con el mismo S que
        # S_33: sólo en los caminos de point_output (revisión del arquitecto
        # del diff de H3, hallazgo 7).
        return {**{k: m[k] for k in keys}, **self._out_of_plane_strain_keys(m["S"])}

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
        worst = float(np.max(np.abs(principal_strains(E))))
        if E.shape[1] == 3:
            # E₃₃ con la regla de la salida (la misma función que point_output).
            S, _, _ = self._stored(trial=False)
            keys = self._out_of_plane_strain_keys(S)
            known = keys[POINT_OUTPUT_OUT_OF_PLANE_KEYS[2]]
            if known.any():
                worst = max(worst, float(np.max(np.abs(keys[POINT_OUTPUT_OUT_OF_PLANE_KEYS[1]][known]))))
        return {"green_lagrange": worst}

    def green_lagrange_strains(self, U_global: np.ndarray) -> np.ndarray:
        """``E`` en Voigt en cada punto de integración ``(n_g, n_voigt)`` en
        ``U_global``: sólo cinemática, sin evaluar el material ni tocar el
        estado. ``ElementInversionError`` si ``det F ≤ 0``."""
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
            J = kin(dN_dx, u_e, F, out[idx], B)
            if not J > 0.0:
                raise ElementInversionError(self.id, type(self).__name__, idx, J)
        return out
