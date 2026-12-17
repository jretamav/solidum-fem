"""Salida por arreglos de las familias en Lagrangiano total (ADR 0046, paso 3).

El gemelo por arreglos de las plantillas de salida de
``elements/solid_tl/_shared.py`` (``point_output``, ``output_point_stresses``,
``compute_gauss_state``, ``stored_energy``, ``nodal_forces`` y
``small_strain_measures``): mismas fórmulas, calculadas sobre los arreglos de
la familia en vez de elemento a elemento. ``Family`` delega en él los accesos
de salida de una familia TL (objeto de salida de la formulación, revisión del
arquitecto del plan del paso 3, hallazgo 6); la de pequeñas deformaciones sigue
en ``family.py``.

Despacho por acceso y por estado de la base (tabla de la §1 del plan del paso
3; revisión del arquitecto, hallazgos 2 y 15). ``lt`` es la bandera por
elemento ``FamilyState.linearized_trial``; ``LK``, ``Family.linearized_kinematics``
(base virgen). La máscara de las lecturas confirmadas sale de ``LK``, nunca de
``lt``:

- ``point_output`` y ``output_point_stresses``: donde vale el registro
  guardado (``Family._elements_off_base``; sin base, siempre), el ``S``
  guardado (de prueba con ``trial``) con la máscara ``trial ? lt : LK``; fuera
  de él, con la base virgen, las medidas del padre (``F = I``, ``S`` de la ley
  de la familia en ``B·u``) y, con una capturada, las del modelo linealizado
  en la base (``δE = B_L(u_b)·δu``, ``δF = ∇₀δu``, ``S_lin``).
- ``gauss_state``: reevalúa siempre (ley de la familia en ``E(U)`` con la
  máscara ``LK``; no mira el registro), salvo fuera de una base capturada:
  las medidas linealizadas.
- ``energy_and_forces``: el ``S`` guardado con la máscara ``trial ? lt : LK``
  (no mira el registro); con una base capturada, en la base el ``S``
  confirmado (``trial`` no cuenta) y fuera de ella el desarrollo de Taylor,
  ``E_b + f_b·δu + ½·δuᵀ·K_b·δu`` y ``f_b + K_b·δu``.
- ``small_strain_measures``: la cinemática completa en ``U``, sin máscara, y
  ``|E_33|`` del material en esfuerzo plano con el ``S`` confirmado.

Memoria (hallazgo 5): todo se calcula por trozos de elementos dentro del
presupuesto de la familia (``Family.memory_budget``); un subconjunto da los
mismos bits que el total. Ningún acceso toca el estado de la familia ni el
vector ``data`` de la matriz global.
"""
from __future__ import annotations

import numpy as np

from solidum.core.element import POINT_OUTPUT_OUT_OF_PLANE_KEYS
from solidum.math.finite_strain import (
    almansi_out_of_plane,
    almansi_strain,
    linearized_almansi,
    linearized_stress_measures,
    principal_strains,
    stress_measures,
)

# Números de 8 bytes por punto que ocupa a la vez un trozo de la salida: la
# cinemática (F, E, dV, δF, δE), los esfuerzos (S, S_lin, S₃₃), las medidas
# convertidas (Cauchy, PK2, Almansi) y los temporales de las conversiones
# (tensores 3×3 de ``linearized_stress_measures``). Con 3D, unos 120 (*contado*).
_NUMBERS_PER_POINT = 128

_KEYS = ("stress", "pk2_stress", "strain", "green_lagrange_strain", "F")
#: En 2D, las componentes 33 de las deformaciones (``_out_of_plane_strains``).
_KEYS_2D = POINT_OUTPUT_OUT_OF_PLANE_KEYS


class TotalLagrangianOutput:
    """Accesos de salida por arreglos de una familia TL (``fam``)."""

    def __init__(self, fam):
        # Importación perezosa, como los kernels de la evaluación (ADR 0046
        # punto 3): sólo en los análisis con una familia TL.
        from solidum.math.batch import _kernels_tl as kernels
        from solidum.math.tl_kinematics import POINT_FUNCTIONS
        self.fam = fam
        pick = 1 if fam.parallel else 0
        self._points_kernel = (kernels.tl_family_points_kernel,
                               kernels.tl_family_points_kernel_parallel)[pick]
        self._material_kernel = (kernels.material_points_kernel,
                                 kernels.material_points_kernel_parallel)[pick]
        functions = POINT_FUNCTIONS[fam.spatial_dim]
        self._tl_kin = functions.kinematics
        self._grad_u = functions.displacement_gradient
        per_elem = 8 * fam.n_gp * _NUMBERS_PER_POINT
        self.chunk = int(max(1, min(fam.n_elements, fam.memory_budget // per_elem)))
        # Taylor: K_b de un trozo de elementos fuera de la base (hallazgo 5:
        # trozo propio, nunca en ``data``).
        self.taylor_chunk = int(max(1, min(fam.n_elements,
                                           fam.memory_budget // (8 * fam.n_dof ** 2))))

    # ------------------------------------------------------------------
    # Piezas
    # ------------------------------------------------------------------

    def _rows(self, elements: np.ndarray) -> np.ndarray:
        n_gp = self.fam.n_gp
        return (elements[:, None] * n_gp + np.arange(n_gp)[None, :]).reshape(-1)

    def _local(self, U: np.ndarray, elements: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(U[self.fam.dof_indices[elements]], dtype=np.float64)

    def _points(self, u, elements, linear, S=None, du=None):
        """Cinemática de los puntos de ``elements`` (índices en la familia) con
        sus desplazamientos locales ``u`` ``(n, n_dof)``: ``(F, E, dV₀, f,
        δE, δF)``. ``linear`` ``(n,)``: la del padre. ``f`` (con las filas
        ``S``) y ``δE``, ``δF`` (con ``du``), sólo si se piden. Las marcas del
        kernel son el error del camino por elemento."""
        fam = self.fam
        n = elements.size
        P = n * fam.n_gp
        d, nv, n_dof = fam.spatial_dim, fam.n_sigma, fam.n_dof
        F = np.zeros((P, d, d))
        E = np.zeros((P, nv))
        dV = np.zeros(P)
        f = np.zeros((0 if S is None else n, n_dof))
        dE = np.zeros((0 if du is None else P, nv))
        dF = np.zeros((0 if du is None else P, d, d))
        S_in = np.zeros((0, nv)) if S is None else np.ascontiguousarray(S, dtype=np.float64)
        du_in = (np.zeros((0, n_dof)) if du is None
                 else np.ascontiguousarray(du, dtype=np.float64))
        flags = np.zeros(P, dtype=np.int8)
        u = np.ascontiguousarray(u, dtype=np.float64)
        self._points_kernel(
            fam.kin_fn, self._tl_kin, self._grad_u,
            np.ascontiguousarray(fam.X[elements]), u, fam.gp_points, fam.gp_weights,
            np.ascontiguousarray(fam.scale[elements]),
            np.ascontiguousarray(linear, dtype=np.bool_), S_in, du_in,
            F, E, dV, f, dE, dF, flags)
        fam._raise_point_flags(flags, elements, u)
        return F, E, dV, f, dE, dF

    def _law(self, E: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """``S`` de la ley de la familia (la real, la afín de la base virgen o
        la afín por punto de una capturada) en las deformaciones ``E`` de las
        filas ``rows``, con sus variables confirmadas (o sus filas de la base),
        sin tocar el estado: ``material_probe`` de cada punto."""
        fam = self.fam
        if fam._base_rows is not None:
            S_in, width = fam._base_rows[rows], 0
        else:
            S_in, width = fam.state.S_committed[rows], fam.state.S_committed.shape[1]
        P = rows.size
        sig = np.zeros((P, fam.n_sigma))
        flags = np.zeros(P, dtype=np.int8)
        self._material_kernel(fam.mat_fn, np.ascontiguousarray(E, dtype=np.float64),
                              np.ascontiguousarray(S_in), np.zeros((P, width)),
                              fam.mat_params, fam.C, sig, flags)
        fam._report_material_flags(flags)
        return sig

    def _out_of_plane(self, S, rows, trial: bool = False):
        """``S_33`` (2D; ``None`` en 3D) por el acceso único de la familia."""
        if self.fam.n_sigma != 3:
            return None
        return self.fam._points_out_of_plane("stress", S, rows, trial)

    def _out_of_plane_strains(self, S, rows, trial: bool = False) -> dict:
        """En 2D, ``green_lagrange_strain_zz`` (``E_33`` del material con su
        fórmula de fuera del plano aplicada a ``S``, por el acceso único de la
        familia, con la misma ``trial`` que ``S_33``; ``NaN`` donde no la da) y
        ``strain_zz`` (Almansi, :func:`almansi_out_of_plane`); en 3D, nada.
        Gemelo de ``_out_of_plane_strain_keys`` de la plantilla por elemento."""
        if self.fam.n_sigma != 3:
            return {}
        e33 = self.fam._points_out_of_plane("strain", S, rows, trial)
        e33 = (np.full(rows.size, np.nan) if e33 is None
               else np.asarray(e33, dtype=np.float64).reshape(rows.size))
        return dict(zip(POINT_OUTPUT_OUT_OF_PLANE_KEYS, (almansi_out_of_plane(e33), e33)))

    def _chunks(self, elements: np.ndarray, size: int | None = None):
        size = self.chunk if size is None else size
        for c0 in range(0, elements.size, size):
            yield c0, elements[c0:c0 + size]

    # ------------------------------------------------------------------
    # Medidas por punto de un conjunto de elementos
    # ------------------------------------------------------------------

    def _stored_measures(self, U, elements, trial: bool) -> dict:
        """``compute_point_output``: el ``S`` guardado convertido con la
        cinemática de ``U`` (la del padre con la máscara ``trial ? lt : LK``)."""
        fam = self.fam
        st = fam.state
        rows = self._rows(elements)
        S = (st.sig_trial if trial else st.sig_committed)[rows]
        linear = (st.linearized_trial[elements] if trial
                  else np.full(elements.size, fam.linearized_kinematics))
        F, E, _, _, _, _ = self._points(self._local(U, elements), elements, linear)
        cauchy, pk2 = stress_measures(F, S, self._out_of_plane(S, rows, trial))
        return {"stress": cauchy, "pk2_stress": pk2, "strain": almansi_strain(F, E),
                "green_lagrange_strain": E, "F": F,
                **self._out_of_plane_strains(S, rows, trial)}

    def _reevaluated(self, U, elements, linear: bool) -> dict:
        """``_point_measures``: la cinemática de ``U`` (la del padre con
        ``linear``) y ``S`` de la ley de la familia en ``E``, con su ``S_33``
        de las variables confirmadas."""
        rows = self._rows(elements)
        F, E, _, _, _, _ = self._points(self._local(U, elements), elements,
                                        np.full(elements.size, linear))
        S = self._law(E, rows)
        S33 = self._out_of_plane(S, rows)
        cauchy, pk2 = stress_measures(F, S, S33)
        return {"stress": cauchy, "pk2_stress": pk2, "strain": almansi_strain(F, E),
                "green_lagrange_strain": E, "F": F, "S": S,
                "S33": np.zeros(rows.size) if S33 is None else S33,
                **self._out_of_plane_strains(S, rows)}

    def _base_increments(self, U, elements):
        """``(F_b, E_b, δE, δF, filas)`` en la base capturada para ``δu = u −
        u_b``: ``δE = B_L(u_b)·δu`` y ``δF = ∇₀δu`` en el kernel."""
        fam = self.fam
        u = self._local(U, elements)
        u_b = self._local(fam._base_U, elements)
        F_b, E_b, _, _, dE, dF = self._points(u_b, elements, np.zeros(elements.size, bool),
                                              du=u - u_b)
        return F_b, E_b, dE, dF, self._rows(elements)

    def _linearized(self, U, elements) -> dict:
        """``_linearized_point_measures``: las medidas del modelo linealizado
        en la base capturada (spec ``NewmarkSolver`` §3)."""
        F_b, E_b, dE, dF, rows = self._base_increments(U, elements)
        S_b = self.fam.state.sig_committed[rows]
        S_lin = self._law(E_b + dE, rows)
        S33_b = self._out_of_plane(S_b, rows)
        S33 = self._out_of_plane(S_lin, rows)
        cauchy, pk2 = linearized_stress_measures(
            F_b, S_b, dF, S_lin - S_b, S33_b, None if S33 is None else S33 - S33_b)
        return {"stress": cauchy, "pk2_stress": pk2,
                "strain": linearized_almansi(F_b, E_b, dF, dE),
                "green_lagrange_strain": E_b + dE, "F": F_b, "S": S_lin,
                "S33": np.zeros(rows.size) if S33 is None else S33,
                **self._out_of_plane_strains(S_lin, rows)}

    def _model_measures(self, U, elements) -> dict:
        """``linearized_point_output`` de los elementos fuera del registro:
        con la base virgen, las del padre; con una capturada, las
        linealizadas."""
        if self.fam.linearized_kinematics:
            return self._reevaluated(U, elements, True)
        return self._linearized(U, elements)

    def _model_stresses(self, U, elements) -> np.ndarray:
        """``linearized_point_stresses``: el ``S`` del modelo linealizado."""
        if self.fam.linearized_kinematics:
            rows = self._rows(elements)
            _, E, _, _, _, _ = self._points(self._local(U, elements), elements,
                                            np.ones(elements.size, bool))
            return self._law(E, rows)
        _, E_b, dE, _, rows = self._base_increments(U, elements)
        return self._law(E_b + dE, rows)

    # ------------------------------------------------------------------
    # Accesos
    # ------------------------------------------------------------------

    def point_output(self, U, rows=None, trial: bool = False) -> dict:
        """``point_output`` de las filas ``rows`` (``None``: todas): las claves
        de ``compute_point_output`` con forma ``(P, …)``."""
        fam = self.fam
        n_gp, d, nv = fam.n_gp, fam.spatial_dim, fam.n_sigma
        rows = (np.arange(fam.n_elements * n_gp) if rows is None
                else np.asarray(rows, dtype=np.int64).reshape(-1))
        P = rows.size
        out = {"stress": np.zeros((P, 6)), "pk2_stress": np.zeros((P, 6)),
               "strain": np.zeros((P, nv)), "green_lagrange_strain": np.zeros((P, nv)),
               "F": np.zeros((P, d, d))}
        keys = _KEYS
        if nv == 3:
            keys = _KEYS + _KEYS_2D
            out.update({k: np.zeros(P) for k in _KEYS_2D})
        if P == 0:
            return out
        elems = rows // n_gp
        asked = np.unique(elems)
        off = fam._elements_off_base(U, asked, trial)
        order = np.argsort(elems, kind="stable")
        sorted_elems = elems[order]
        local = np.full(fam.n_elements, -1, dtype=np.int64)
        for c0, chunk in self._chunks(asked):
            lo = np.searchsorted(sorted_elems, chunk[0], "left")
            hi = np.searchsorted(sorted_elems, chunk[-1], "right")
            wanted = order[lo:hi]
            off_c = off[c0:c0 + chunk.size]
            for group, measures in ((chunk[~off_c], self._stored_measures),
                                    (chunk[off_c], None)):
                if group.size == 0:
                    continue
                m = (measures(U, group, trial) if measures is not None
                     else self._model_measures(U, group))
                local[group] = np.arange(group.size)
                sel = wanted[local[elems[wanted]] >= 0]
                src = local[elems[sel]] * n_gp + rows[sel] % n_gp
                for key in keys:
                    out[key][sel] = m[key][src]
                local[group] = -1
        return out

    def output_point_stresses(self, U, rows=None, trial: bool = False) -> np.ndarray:
        """``output_point_stresses`` de las filas ``rows``: el PK2 guardado
        donde vale el registro; fuera de él, el del modelo linealizado."""
        fam = self.fam
        n_gp = fam.n_gp
        st = fam.state
        stored = st.sig_trial if trial else st.sig_committed
        rows = (np.arange(stored.shape[0]) if rows is None
                else np.asarray(rows, dtype=np.int64).reshape(-1))
        out = np.array(stored[rows], dtype=np.float64)
        if not fam.has_output_base:
            return out
        elems = rows // n_gp
        asked = np.unique(elems)
        moved = asked[fam._elements_off_base(U, asked, trial)]
        if moved.size == 0:
            return out
        position = np.full(fam.n_elements, -1, dtype=np.int64)
        for _, chunk in self._chunks(moved):
            S = self._model_stresses(U, chunk)
            position[chunk] = np.arange(chunk.size)
            sel = np.flatnonzero(position[elems] >= 0)
            out[sel] = S[position[elems[sel]] * n_gp + rows[sel] % n_gp]
            position[chunk] = -1
        return out

    def gauss_state(self, U) -> dict:
        """``compute_gauss_state`` de toda la familia: arreglos ``(N, n_gp, …)``
        con las claves de la plantilla TL (Cauchy y Almansi, PK2 y
        Green-Lagrange; en 2D, ``stress_zz`` y ``pk2_stress_zz``)."""
        fam = self.fam
        N, n_gp, nv = fam.n_elements, fam.n_gp, fam.n_sigma
        P = N * n_gp
        acc = {"stress": np.zeros((P, 6)), "pk2_stress": np.zeros((P, 6)),
               "strain": np.zeros((P, nv)), "green_lagrange_strain": np.zeros((P, nv)),
               "S": np.zeros((P, nv)), "S33": np.zeros(P)}
        captured = fam._base_kind == "captured"
        everything = np.arange(N)
        for _, chunk in self._chunks(everything):
            off = (fam._elements_off_base(U, chunk) if captured
                   else np.zeros(chunk.size, dtype=bool))
            for group, linearized in ((chunk[~off], False), (chunk[off], True)):
                if group.size == 0:
                    continue
                m = (self._linearized(U, group) if linearized
                     else self._reevaluated(U, group, fam.linearized_kinematics))
                r = self._rows(group)
                for key in acc:
                    acc[key][r] = m[key]
        out = {"points_natural": fam.gp_points.copy(),
               "points_global": fam.gauss_points_global(),
               "strain": acc["strain"].reshape(N, n_gp, nv),
               "green_lagrange_strain": acc["green_lagrange_strain"].reshape(N, n_gp, nv)}
        if nv == 3:
            out["stress"] = acc["stress"][:, [0, 1, 3]].reshape(N, n_gp, 3)
            out["stress_zz"] = acc["stress"][:, 2].reshape(N, n_gp)
            out["pk2_stress"] = acc["S"].reshape(N, n_gp, 3)
            out["pk2_stress_zz"] = acc["S33"].reshape(N, n_gp)
        else:
            out["stress"] = acc["stress"].reshape(N, n_gp, 6)
            out["pk2_stress"] = acc["pk2_stress"].reshape(N, n_gp, 6)
        return out

    def energy_and_forces(self, U, trial: bool = False, elements=None,
                          energy: bool = True) -> tuple[np.ndarray | None, np.ndarray]:
        """``(E_e, f_e)`` de ``stored_energy`` y ``nodal_forces`` de los
        elementos ``elements`` (índices en la familia; ``None``: todos) en una
        sola pasada (revisión del arquitecto, hallazgo 11). Con ``energy``
        falso, sólo las fuerzas (``E_e`` es ``None``)."""
        fam = self.fam
        st = fam.state
        n_gp = fam.n_gp
        elements = (np.arange(fam.n_elements) if elements is None
                    else np.asarray(elements, dtype=np.int64).reshape(-1))
        n = elements.size
        E_out = np.zeros(n) if energy else None
        f_out = np.zeros((n, fam.n_dof))
        captured = fam._base_kind == "captured"
        off = (fam._elements_off_base(U, elements) if captured
               else np.zeros(n, dtype=bool))
        # Con una base capturada, en la base se lee el estado confirmado (el
        # de la base); fuera de ella, Taylor: ``trial`` no interviene.
        use_trial = trial and not captured
        S_all = st.sig_trial if use_trial else st.sig_committed
        for c0, chunk in self._chunks(elements):
            off_c = off[c0:c0 + chunk.size]
            at = np.flatnonzero(~off_c)
            if at.size:
                group = chunk[at]
                rows = self._rows(group)
                S = S_all[rows]
                linear = (st.linearized_trial[group] if use_trial
                          else np.full(group.size, fam.linearized_kinematics))
                _, E, dV, f, _, _ = self._points(self._local(U, group), group, linear, S=S)
                f_out[c0 + at] = f
                if energy:
                    E_out[c0 + at] = 0.5 * np.sum(
                        (np.sum(S * E, axis=1) * dV).reshape(group.size, n_gp), axis=1)
            away = np.flatnonzero(off_c)
            for t0 in range(0, away.size, self.taylor_chunk):
                idx = away[t0:t0 + self.taylor_chunk]
                E_t, f_t = self._taylor(U, chunk[idx], energy)
                f_out[c0 + idx] = f_t
                if energy:
                    E_out[c0 + idx] = E_t
        return E_out, f_out

    def _taylor(self, U, elements, energy: bool):
        """Desarrollo de Taylor en la base capturada de ``elements`` (un trozo
        propio, hallazgo 5): ``f_b + K_b·δu`` y ``E_b + f_b·δu + ½·δuᵀ·K_b·δu``
        con ``K_b`` y ``f_b`` de la evaluación en ``u_b`` con la ley de la
        familia (``Family._base_response``) y ``E_b`` del ``S`` confirmado en
        ``u_b`` (``stored_energy`` por elemento)."""
        fam = self.fam
        u_b = self._local(fam._base_U, elements)
        du = self._local(U, elements) - u_b
        K_b, f_b = fam._base_response(elements, u_b)
        K_du = np.einsum("eij,ej->ei", K_b, du)
        f = f_b + K_du
        if not energy:
            return None, f
        rows = self._rows(elements)
        S = fam.state.sig_committed[rows]
        _, E_b, dV, _, _, _ = self._points(u_b, elements, np.zeros(elements.size, bool))
        energy_b = 0.5 * np.sum((np.sum(S * E_b, axis=1) * dV).reshape(elements.size, fam.n_gp),
                                axis=1)
        return (energy_b + np.einsum("ei,ei->e", f_b, du)
                + 0.5 * np.einsum("ei,ei->e", du, K_du)), f

    def small_strain_measures(self, U, elements=None) -> dict[str, np.ndarray]:
        """``{"green_lagrange": (n,)}``: la mayor deformación principal de
        Green-Lagrange en valor absoluto de cada elemento en ``U`` (cinemática
        completa, sin máscara) y, en esfuerzo plano, ``|E_33|`` del material
        con el ``S`` y las variables confirmados (spec ``Quad4TL`` §14, Q10)."""
        fam = self.fam
        n_gp = fam.n_gp
        elements = (np.arange(fam.n_elements) if elements is None
                    else np.asarray(elements, dtype=np.int64).reshape(-1))
        worst = np.zeros(elements.size)
        for c0, chunk in self._chunks(elements):
            _, E, _, _, _, _ = self._points(self._local(U, chunk), chunk,
                                            np.zeros(chunk.size, bool))
            value = np.max(np.abs(principal_strains(E)), axis=1)
            if fam.n_sigma == 3:
                rows = self._rows(chunk)
                e33 = fam._points_out_of_plane("strain", fam.state.sig_committed[rows], rows,
                                               False)
                if e33 is not None:
                    e33 = np.abs(np.asarray(e33, dtype=np.float64))
                    value = np.maximum(value, np.where(np.isnan(e33), 0.0, e33))
            worst[c0:c0 + chunk.size] = value.reshape(chunk.size, n_gp).max(axis=1)
        return {"green_lagrange": worst}
