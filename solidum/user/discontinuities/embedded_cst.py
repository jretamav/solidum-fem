"""``CST_Embedded2D`` — triángulo CST con discontinuidad interior embebida (KOS).

Fase 2 del ADR 0010. Cinemática enriquecida fiel al Cap. 2, 5, 7 de Retama
(2010); longitud efectiva ``l_d = (A_e/h)·cos ψ`` del Cap. 6, con su signo. El
nodo solitario lo dicta la trayectoria (seguimiento de grieta, spec
``CrackTracking``). Ver
``docs/user/discontinuities/specs/CST_Embedded2D.md`` para la formulación completa.
"""
from __future__ import annotations

from typing import Annotated, List

import numpy as np

from solidum.core.element import Element
from solidum.core.material import Material
from solidum.core.node import Node
from solidum.core.parameters import Positive
from solidum.logging import get_logger
from solidum.elements.solid_2d import compute_integrands, compute_kinematics_tri3
from solidum.math.distributed_loads import edge_load
from solidum.core.interface_material import InterfaceMaterial
from solidum.registry import ElementRegistry, InterfaceMaterialRegistry, MaterialRegistry
from solidum.user.discontinuities.constants import LOCAL_JUMP_MAX_ITER, LOCAL_JUMP_RTOL
from solidum.user.discontinuities.crack_tracking import (
    CrackTracking,
    admissible_cos_psi,
    default_tracker,
    register_default,
    root_partition,
)
from solidum.user.discontinuities.discontinuity_state import DiscontinuityState
from solidum.user.discontinuities.registry import CrackTrackerRegistry
from solidum.core.errors import InvalidParameterError

_log = get_logger("user.discontinuities")


# Tolerancias del Newton local del salto (algoritmo de condensación), en
# las constantes del módulo; alias con guion bajo para los imports históricos.
_LOCAL_JUMP_MAX_ITER = LOCAL_JUMP_MAX_ITER
_LOCAL_JUMP_RTOL = LOCAL_JUMP_RTOL

# Bulks aceptados en fase 1 (ver punto abierto A de la spec, decisión cerrada
# 2026-05-18: la discrete approach presupone bulk elástico).
_ACCEPTED_BULKS = ('Elastic2D',)


@ElementRegistry.register
class CST_Embedded2D(Element):
    """
    Triángulo CST 2D con discontinuidad interior embebida (formulación KOS).

    En estado intacto se comporta exactamente como :class:`Tri3` (mismo `B`,
    misma rigidez, mismas fuerzas internas). Cuando un paso de carga cruza el
    umbral de tracción :math:`\\sigma_{t0}` del material cohesivo, el
    elemento activa una discontinuidad interna (irreversible) y a partir de
    ese paso enriquece su cinemática con un salto :math:`[[u]]` localizado
    en :math:`\\Gamma_d`. Los DOFs enriquecidos son elementales: se
    condensan estáticamente dentro de :meth:`compute_element_state` y nunca
    llegan al ensamblador global (ADR 0010 §3).

    Parameters
    ----------
    element_id : int
    nodes : list of Node
        Tres nodos del CST padre, en orden antihorario.
    material : Material
        Material elástico del bulk. **Fase 1: solo Elastic2D** (la discrete
        approach de Retama 2010 supone bulk elástico; mezclar plasticidad
        del bulk con cohesivo es out-of-scope).
    cohesive_material : InterfaceMaterial
        Ley cohesiva *tracción-salto* que gobierna :math:`\\Gamma_d` una vez
        activado: un material de interfaz de superficie (ADR 0033) que admita
        dos componentes ``(n, s)``.
    thickness : float, default 1.0
        Espesor para estado plano.
    crack_tracker : CrackTracking, optional
        Seguimiento de grieta compartido por los elementos de la región. Sin
        él, cada región conexa de elementos embebidos recibe uno con los
        valores por omisión.

    Notes
    -----
    La activación se evalúa con cada campo convergido, nunca dentro de las
    iteraciones del Newton (chattering, ADR 0010 §5): en :meth:`revise_step`,
    al final de cada paso y antes de confirmarlo (si activa, el paso se
    repite con las grietas nuevas; ADR 0041), y en :meth:`prepare_step`, al
    inicio del paso. La decide el seguimiento de grieta: qué elementos se
    agrietan y con qué nodo solitario. Una vez activada, la discontinuidad es
    irreversible.
    """

    # Sin rango de pequeñas deformaciones que vigilar (ADR 0045).
    SMALL_STRAIN_MEASURES = ()
    # Estado propio fuera de ElementState (ADR 0048 punto 4): la ley cohesiva
    # lleva su estado en la discontinuidad y el elemento llama directamente a
    # sus leyes; los análisis de rigidez fija no lo linealizan.
    OWN_STATE = True
    DOF_NAMES = ['ux', 'uy']
    SPATIAL_DIM = 2
    N_NODES = 3
    STRAIN_DIM = 3
    # Lados del triángulo, antihorarios (como Tri3): el contorno libre del
    # dominio (``solidum.mesh.free_boundary``) los cuenta para que el lado
    # común de dos regiones embebidas, o de una región embebida y un sólido,
    # no parezca libre; ``compute_edge_traction`` carga cada lado por su
    # índice (``tractions`` y ``tractions_by_group`` del YAML).
    EDGE_NODES = ((0, 1), (1, 2), (2, 0))
    REFERENCE_KWARGS = {"material": MaterialRegistry,
                        "cohesive_material": InterfaceMaterialRegistry,
                        "crack_tracker": CrackTrackerRegistry}
    N_INTEGRATION_POINTS = 1

    def __init__(self, element_id: int, nodes: List[Node],
                 material: Material, cohesive_material: InterfaceMaterial,
                 thickness: Annotated[float, Positive] = 1.0,
                 crack_tracker: CrackTracking | None = None):
        # Validación de bulk (fase 1)
        bulk_name = type(material).__name__
        if bulk_name not in _ACCEPTED_BULKS:
            raise InvalidParameterError(
                f"bulk '{bulk_name}' no admitido "
                f"en fase 1. Bulks aceptados: {_ACCEPTED_BULKS}. La discrete "
                f"approach presupone bulk elástico (la disipación se concentra "
                f"en Γ_d). Otros bulks → out-of-scope en esta entrega."
            )
        # Validación de cohesivo
        if not isinstance(cohesive_material, InterfaceMaterial):
            raise TypeError(  # clase C: el lector lo toma de la familia de interfaz (REFERENCE_KWARGS); sólo un guion pasa otro
                f"CST_Embedded2D(id={element_id}): cohesive_material debe ser "
                f"un material de interfaz (InterfaceMaterial); recibido "
                f"{type(cohesive_material).__name__}."
            )
        if not cohesive_material.accepts("surface", 2):
            raise InvalidParameterError(
                f"cohesive_material "
                f"{type(cohesive_material).__name__} (GEOMETRY="
                f"{getattr(cohesive_material, 'GEOMETRY', None)!r}, JUMP_DIM="
                f"{getattr(cohesive_material, 'JUMP_DIM', None)}) no sirve a una "
                f"superficie de discontinuidad 2D: se requiere GEOMETRY='surface' "
                f"con dos componentes (n, s)."
            )

        self.thickness = thickness
        self.cohesive_material = cohesive_material
        self.discontinuity_state: DiscontinuityState | None = None
        # Deuda #12: evaluaciones en que el Newton local del salto agotó sus
        # iteraciones (diagnóstico; el cálculo sigue).
        self.local_newton_failures = 0
        self._local_newton_warned = False
        super().__init__(element_id, nodes, material)
        # Geometría de referencia (ADR 0049, paso 3b): la lectura comprueba el
        # det J de los elementos con cinemática compilada; uno sin ella, como
        # éste, la comprueba al construirse, con el mismo criterio (la
        # cinemática del Tri3: tolerancia relativa y geometría no finita).
        try:
            compute_kinematics_tri3(self.get_coordinate_matrix(ndim=2))
        except ValueError:  # captura: la cinemática señala el det J no positivo con ValueError
            raise InvalidParameterError(
                "Jacobiano negativo o cero. Revisa la conectividad (orden de nodos "
                "antihorario) o la distorsión del elemento.") from None
        self.crack_tracker = crack_tracker
        if crack_tracker is None:
            register_default(self)
        else:
            crack_tracker.add(self)

    # ------------------------------------------------------------------
    # Hook de activación (ADR 0010 §5)
    # ------------------------------------------------------------------

    def prepare_step(self, U_committed: np.ndarray) -> None:
        """Activación al inicio del paso con el estado convergido.

        La decide el seguimiento de grieta de la región (spec
        ``CrackTracking``): criterio de Rankine, partición dictada por
        la trayectoria y regla del vértice. El primer elemento de cada ronda
        la dispara para toda la región; el resto no hace nada. Usa el estado
        committed (no trial) para evitar chattering por el predictor lineal
        dentro del Newton (ADR 0010 §5). Una vez activado, nunca revierte.
        """
        tracker = self.crack_tracker or default_tracker(self)
        tracker.prepare_step(self, U_committed)

    def revise_step(self, U_converged: np.ndarray) -> bool:
        """Activación con el campo convergido del paso, antes de confirmarlo
        (gancho P9, ADR 0041; spec §14).

        Delega en el seguimiento de grieta de la región, como
        :meth:`prepare_step`. Devuelve ``True`` si se activó algún elemento de
        la región: el corrector repite entonces el paso desde el estado
        confirmado anterior, con las grietas nuevas (salto inicial nulo),
        hasta que no entra ninguna.
        """
        tracker = self.crack_tracker or default_tracker(self)
        return bool(tracker.revise_step(self, U_converged))

    def principal_stress(self, U_committed: np.ndarray):
        """``(σ_I, n)`` del bulk intacto con el campo ``U_committed``: esfuerzo
        principal mayor y su dirección unitaria (criterio de Rankine)."""
        u_e = self.get_local_displacements(U_committed)
        B, _ = compute_kinematics_tri3(self.get_coordinate_matrix(ndim=2))
        sigma, _, _ = self.material.compute_state(B @ u_e, self.state.vars[0])
        return _max_principal_stress_2d(sigma)

    def activate(self, normal: np.ndarray, solitary_node: int, point: np.ndarray,
                 crack: int | None = None) -> None:
        """Crea la discontinuidad con la partición dada.

        Parameters
        ----------
        normal : (2,)
            Normal a ``Γ_d`` (Rankine), orientada hacia el nodo solitario.
        solitary_node : int
            Índice local (0, 1, 2) del nodo aislado por la trayectoria.
        point : (2,)
            Punto de ``Γ_d`` en el elemento (sólo posproceso: la posición no
            entra en las ecuaciones).
        crack : int, optional
            Índice de la grieta en su seguimiento.

        Raises
        ------
        ValueError
            Si ``cos ψ ≤ 0`` (``l_d ≤ 0``), con el cero de redondeo de
            ``admissible_cos_psi``: la regla del vértice lo impide en el
            seguimiento, así que llegar aquí es un error de quien llama.
        """
        coords = self.get_coordinate_matrix(ndim=2)
        n = np.asarray(normal, dtype=np.float64)
        n = n / np.linalg.norm(n)
        tangent = np.array([-n[1], n[0]])
        l_d = _compute_ld(coords, tangent, solitary_node)
        # l_d = (A_e/h)·cos ψ con A_e/h la mitad del lado opuesto al solitario.
        others = [i for i in range(3) if i != solitary_node]
        half_opp = 0.5 * float(np.linalg.norm(coords[others[1]] - coords[others[0]]))
        if not admissible_cos_psi(l_d / half_opp):
            raise ValueError(
                f"CST_Embedded2D(id={self.id}): partición con cos ψ = {l_d / half_opp:.3e} ≤ 0 "
                f"(l_d = {l_d:.3e}); la regla del vértice exige que el nodo solitario "
                f"cambie de lado."
            )
        # Estado committed = jump cero, cohesivo virgen (se llenará en commit
        # tras la primera convergencia post-activación).
        self.discontinuity_state = DiscontinuityState(
            normal=n,
            tangent=tangent,
            centroid=np.asarray(point, dtype=np.float64).copy(),
            solitary_node=int(solitary_node),
            l_d=l_d,
            crack=crack,
        )

    def _activate(self, n_dir: np.ndarray, coords: np.ndarray) -> None:
        """Activa el elemento como raíz de una grieta con normal ``n_dir``.

        Partición de la raíz (spec ``CrackTracking`` §3): la recta por
        el centroide, o la del otro lado del nodo intermedio si aquella da
        ``cos ψ ≤ 0``. El seguimiento incorpora después el elemento a una
        grieta. Útil para preparar estados agrietados en pruebas.
        """
        solitary, n, point = root_partition(np.asarray(coords, dtype=float)[:, :2], n_dir)
        self.activate(n, solitary, point)

    # ------------------------------------------------------------------
    # API principal: rigidez + fuerzas internas (estado intacto o agrietado)
    # ------------------------------------------------------------------

    def compute_element_state(self, u_e: np.ndarray):
        coords = self.get_coordinate_matrix(ndim=2)
        B, detJ = compute_kinematics_tri3(coords)

        if self.discontinuity_state is None:
            return self._element_state_intact(u_e, B, detJ)
        return self._element_state_cracked(u_e, B, detJ)

    def _element_state_intact(self, u_e, B, detJ):
        """Bit-exact con Tri3 (mismo B, mismo material, mismo cuadratura)."""
        strain = B @ u_e
        sigma, C_tan, new_state = self.material.compute_state(strain, self.state.vars[0])
        self.state.vars_trial[0] = new_state
        self.state.stresses_trial[0] = sigma
        K_e, F_int_e = compute_integrands(B, C_tan, sigma, detJ, 0.5, self.thickness)
        return K_e, F_int_e

    def _element_state_cracked(self, u_e, B_std, detJ):
        """Cinemática KOS + Newton local del salto + condensación estática."""
        ds = self.discontinuity_state
        G = np.column_stack([ds.normal, ds.tangent])              # 2×2
        i_star = ds.solitary_node
        B_phi = B_std[:, 2 * i_star:2 * i_star + 2]                 # 3×2 (B^φ)

        A_e = 0.5 * detJ                                            # área del CST
        vol = A_e * self.thickness                                  # factor de bulk
        C_e = self.material.C                                       # tensor elástico

        # Newton local sobre [[u]] hasta R^{[[u]]} = 0. CohesiveDamageIsotropic
        # tiene tangente piecewise constante (cargando vs descargando), así
        # que típicamente converge en 1-3 iteraciones. σ/t/R/K se evalúan
        # siempre con el ``jump`` actual y *antes* del update; salimos del
        # bucle sin actualizar (por convergencia o agotando max_iter) para
        # que las cantidades persistidas sean consistentes con ``jump_trial``.
        jump = np.copy(ds.jump_trial)
        coh_committed = ds.cohesive_state_committed or None

        for it in range(_LOCAL_JUMP_MAX_ITER):
            # Bulk: σ = C_e · (B_std·d − B^φ·G·[[u]])
            strain_bulk = B_std @ u_e - B_phi @ (G @ jump)
            sigma, C_tan_bulk, mat_state = self.material.compute_state(
                strain_bulk, self.state.vars[0]
            )

            # Cohesivo: t, T_tan en frame local
            t_local, T_coh, coh_state = self.cohesive_material.compute_traction(
                jump, coh_committed
            )

            # Residual y rigidez del salto:
            #   R^{[[u]]} = −G^T · (B^φ)^T · σ · vol + l_d · t · thickness
            #   K_jj    = G^T · (B^φ)^T · C_tan_bulk · B^φ · G · vol + l_d · T_coh · thickness
            # El factor ``thickness`` en los términos cohesivos cierra la
            # consistencia dimensional: el bulk lleva ``vol = A_e · thickness``
            # mientras que el cohesivo en 2D entrega ``t · l_d`` con unidades
            # N/m por unidad de espesor; multiplicarlo por ``thickness``
            # devuelve fuerza 3D N y rigidez N/m. Con ``thickness = 1.0`` el
            # bug es invisible (caso de todos los tests previos).
            R_jump = -G.T @ (B_phi.T @ sigma) * vol + ds.l_d * t_local * self.thickness
            K_jj = G.T @ (B_phi.T @ C_tan_bulk @ B_phi) @ G * vol + ds.l_d * T_coh * self.thickness

            scale = max(np.linalg.norm(t_local) * ds.l_d, 1.0)
            converged = np.linalg.norm(R_jump) < _LOCAL_JUMP_RTOL * scale
            if converged or it == _LOCAL_JUMP_MAX_ITER - 1:
                break

            jump = jump - np.linalg.solve(K_jj, R_jump)

        # Deuda #12: agotar las iteraciones no detiene el cálculo (como en la
        # tesis, §7.2: la condensación conserva el residuo local y el Newton
        # global lo ve como desequilibrio), pero ya no pasa en silencio. Un
        # aviso por elemento hasta que vuelva a converger, para no inundar el
        # registro en un ciclo de periodo 2.
        if converged:
            self._local_newton_warned = False
        else:
            self.local_newton_failures += 1
            if not self._local_newton_warned:
                _log.warning(
                    f"CST_Embedded2D(id={self.id}): el Newton local del salto no "
                    f"convergió en {_LOCAL_JUMP_MAX_ITER} iteraciones (‖R‖ = "
                    f"{np.linalg.norm(R_jump):.2e} N, tolerancia "
                    f"{_LOCAL_JUMP_RTOL * scale:.2e} N). Se sigue con el residuo "
                    f"local en la fuerza interna; si se repite, reducir el paso."
                )
                self._local_newton_warned = True

        # Persistir trial
        ds.jump_trial = jump
        ds.cohesive_state_trial = coh_state
        self.state.vars_trial[0] = mat_state
        self.state.stresses_trial[0] = sigma

        # Matrices acopladas (vol ya aplicado):
        # K_dd = B_std^T · C_tan_bulk · B_std · vol         (6×6)
        # K_du = −B_std^T · C_tan_bulk · B^φ · G · vol      (6×2)
        K_dd = B_std.T @ C_tan_bulk @ B_std * vol
        K_du = -B_std.T @ (C_tan_bulk @ B_phi) @ G * vol

        # Condensación: K_cond = K_dd − K_du · K_jj^{-1} · K_du^T
        X = np.linalg.solve(K_jj, K_du.T)                   # (2×6)
        K_cond = K_dd - K_du @ X

        # F_int^cond = F_d − K_du · K_jj^{-1} · R_jump,
        # donde F_d = B_std^T · σ · vol.
        F_d = B_std.T @ sigma * vol
        F_int_cond = F_d - K_du @ np.linalg.solve(K_jj, R_jump)

        return K_cond, F_int_cond

    # ------------------------------------------------------------------
    # Commit del estado (incluye recuperación del salto convergido)
    # ------------------------------------------------------------------

    def commit_state(self) -> None:
        super().commit_state()
        if self.discontinuity_state is not None:
            self.discontinuity_state.commit()

    def compute_global_stiffness(self) -> np.ndarray:
        """Rigidez en ``u = 0`` sin dejar huella: además del trial del
        material (que ya aísla la base), el Newton local del salto escribe
        ``jump_trial`` y ``cohesive_state_trial``; se restauran al salir."""
        ds = self.discontinuity_state
        if ds is None:
            return super().compute_global_stiffness()
        import copy
        saved = (np.copy(ds.jump_trial), copy.deepcopy(ds.cohesive_state_trial))
        try:
            return super().compute_global_stiffness()
        finally:
            ds.jump_trial, ds.cohesive_state_trial = saved

    # ------------------------------------------------------------------
    # Cargas de borde
    # ------------------------------------------------------------------

    def compute_edge_traction(self, edge: int, t) -> np.ndarray:
        """Vector nodal consistente ``∫_Γ Nᵀ t · espesor ds`` sobre un lado.

        Es el de :class:`Tri3` (mismas funciones de forma del CST padre y la
        misma integración sobre el lado, :func:`edge_load`): la tracción de
        borde entra en ``f_ext_d``, el residual de los DOFs regulares; el
        salto, condensado dentro del elemento, no recibe carga exterior
        (spec §5). Es independiente del estado del elemento: la carga es
        muerta y no depende de que el lado esté cruzado por ``Γ_d``.

        Parameters
        ----------
        edge : int
            Índice del lado en ``EDGE_NODES``: 0=(n0,n1), 1=(n1,n2), 2=(n2,n0).
        t : array (2,) o callable
            Tracción en ejes globales: constante o campo ``t(x, n)`` de la
            posición y de la normal exterior unitaria del lado. Una presión
            ``p`` (positiva hacia el interior) es ``lambda x, n: -p * n``.

        Returns
        -------
        ndarray (6,)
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

    # ------------------------------------------------------------------
    # Post-procesamiento (compute_gauss_state extendido)
    # ------------------------------------------------------------------

    def compute_legacy_output(self, U_global: np.ndarray) -> dict:
        gs = self.compute_gauss_state(U_global)
        return {'stress': gs['stress'][0], 'strain': gs['strain'][0]}

    def compute_gauss_state(self, U_global: np.ndarray) -> dict:
        """σ, ε en el punto central + información de la grieta si está activada.

        En estado intacto coincide con :meth:`Tri3.compute_gauss_state`. En
        estado agrietado añade la clave ``'discontinuity'`` con la geometría
        de ``Γ_d`` (normal, tangente, centroide, l_d, nodo solitario) y el
        estado actual del salto (jump, tracción y damage en frame local).
        """
        u_e = self.get_local_displacements(U_global)
        coords = self.get_coordinate_matrix(ndim=2)
        B, _ = compute_kinematics_tri3(coords)

        if self.discontinuity_state is None:
            strain = B @ u_e
            stress, _, _ = self.material.compute_state(strain, self.state.vars[0])
            centroid = coords.mean(axis=0)
            return {
                'points_natural': np.array([[1.0 / 3.0, 1.0 / 3.0]]),
                'points_global': centroid.reshape(1, 2),
                'strain': strain.reshape(1, 3),
                'stress': stress.reshape(1, 3),
            }

        # Estado agrietado: bulk evaluado con ε neta y discontinuity payload.
        ds = self.discontinuity_state
        G = np.column_stack([ds.normal, ds.tangent])
        i_star = ds.solitary_node
        B_phi = B[:, 2 * i_star:2 * i_star + 2]
        strain_bulk = B @ u_e - B_phi @ (G @ ds.jump_committed)
        stress, _, _ = self.material.compute_state(strain_bulk, self.state.vars[0])
        t_local, _, _ = self.cohesive_material.compute_traction(
            ds.jump_committed, ds.cohesive_state_committed or None
        )
        damage = (ds.cohesive_state_committed or {}).get('damage', 0.0)

        return {
            'points_natural': np.array([[1.0 / 3.0, 1.0 / 3.0]]),
            'points_global': ds.centroid.reshape(1, 2),
            'strain': strain_bulk.reshape(1, 3),
            'stress': stress.reshape(1, 3),
            'discontinuity': {
                'normal': np.copy(ds.normal),
                'tangent': np.copy(ds.tangent),
                'centroid': np.copy(ds.centroid),
                'solitary_node': ds.solitary_node,
                'l_d': ds.l_d,
                'jump': np.copy(ds.jump_committed),
                'traction': np.copy(t_local),
                'damage': float(damage),
            },
        }


# =========================================================================
# Helpers privados (módulo) — fuera de la clase para facilitar tests aislados
# =========================================================================


def _max_principal_stress_2d(sigma: np.ndarray):
    """Devuelve ``(σ_I, n)`` con ``σ_I`` el esfuerzo principal mayor y ``n``
    su autovector unitario en el plano. ``sigma`` en Voigt ``[xx, yy, xy]``.
    """
    sxx, syy, sxy = float(sigma[0]), float(sigma[1]), float(sigma[2])
    mean = 0.5 * (sxx + syy)
    half_diff = 0.5 * (sxx - syy)
    radius = float(np.hypot(half_diff, sxy))
    sigma_I = mean + radius

    # Autovector: ángulo principal 2·θ_p = atan2(2·σ_xy, σ_xx − σ_yy)
    theta_p = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
    n = np.array([np.cos(theta_p), np.sin(theta_p)])
    return sigma_I, n


def _compute_ld(coords: np.ndarray, tangent: np.ndarray, solitary: int) -> float:
    """Longitud efectiva de Γ_d en el CST: ``l_d = (A_e/h)·cos ψ``, con su signo.

    Implementa la fórmula del Cap. 6 de Retama (2010) (ec. 6.24), válida para
    todo ángulo. ``ψ`` es el ángulo entre la normal ``n = (t_y, −t_x)`` de
    ``Γ_d`` y la normal ``n_e`` al lado opuesto al nodo solitario, orientada
    hacia él; ``A_e/h`` es la mitad de la longitud de ese lado. Equivale a
    ``(A_e/h)·cos(θ − α)`` con el lado recorrido de modo que su normal derecha
    sea ``n_e``. Hasta el 2026-11-10 se tomaba ``|cos|``; desde entonces la
    regla del vértice garantiza ``cos ψ > 0`` en todo elemento activado (desde
    el 2026-11-28, ``cos ψ > COS_PSI_ZERO_TOL``: el cero de redondeo cuenta
    como cero).
    """
    coords = np.asarray(coords, dtype=float)[:, :2]
    others = [i for i in range(3) if i != solitary]
    edge = coords[others[1]] - coords[others[0]]
    L_opp = float(np.hypot(edge[0], edge[1]))
    n_e = np.array([-edge[1], edge[0]]) / L_opp
    if n_e @ (coords[solitary] - coords[others[0]]) < 0.0:
        n_e = -n_e
    normal = np.array([tangent[1], -tangent[0]], dtype=float)
    normal = normal / np.linalg.norm(normal)
    return float(0.5 * L_opp * (normal @ n_e))
