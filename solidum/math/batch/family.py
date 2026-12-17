"""Familias de lote: agrupación de elementos derivada de los contratos (ADR 0014).

Una *familia* es el conjunto de elementos del dominio que comparten
clase de elemento, **instancia** de material, regla de cuadratura y
número de nodos. La clave se deriva de atributos que ya existen; un
elemento nuevo cae en su propia familia sin tocar el ensamblador.

Un elemento participa en el camino por lotes si su clase declara
``BATCH_KINEMATICS`` (y la cinemática que pida su formulación) y su material
declara ``STATE_SCHEMA`` y un kernel puntual (``batch_kernel()``). Si falta
cualquiera de las dos cosas, el elemento queda en el camino por elemento de
siempre, sin penalización de diseño: el kernel por lotes es una capacidad que
cada componente declara, no un requisito del contrato.

Tabla de formulaciones (ADR 0046 punto 3, paso 2): la formulación cinemática
de la clase (``BATCH_FORMULATION``) elige los kernels de la familia. Pequeñas
deformaciones (``kernels.py``, ``B`` de ``BATCH_KINEMATICS``) y Lagrangiano
total (``_kernels_tl.py``, ``dN/dX`` de ``BATCH_GRADIENT``; importado al
construir la primera familia TL). Una formulación fuera de la tabla es error.

Por qué la instancia de material y no su clase: los parámetros del
material (``E``, ``σ_y``, …) entran al kernel como constantes de la
familia, así que dos instancias distintas de la misma clase son dos
familias.
"""
from __future__ import annotations

import numpy as np

from typing import Callable, NamedTuple

from solidum.constants import BATCH_MEMORY_BUDGET_BYTES, BATCH_PARALLEL_DEFAULT
from solidum.core.element import SMALL_STRAIN, TOTAL_LAGRANGIAN, ElementInversionError
from solidum.core.point_quantity import FLUX, point_quantity
from solidum.logging import get_logger
from solidum.math.batch.kernels import (
    FLAG_BAD_JACOBIAN,
    solid_family_capture_kernel,
    solid_family_capture_kernel_parallel,
    solid_family_gauss_kernel,
    solid_family_gauss_kernel_parallel,
    solid_family_kernel,
    solid_family_kernel_parallel,
)
from solidum.math.batch.schema import StateSchema
from solidum.math.batch.state import BatchedElementState, FamilyState

_log = get_logger("assembly.batch")


class FormulationKernels(NamedTuple):
    """Kernels de una formulación cinemática del camino por lotes (ADR 0046
    punto 3).

    - ``kinematics``: atributo de clase con la función cinemática que reciben
      los kernels (``BATCH_KINEMATICS``: ``B`` y ``det J``; ``BATCH_GRADIENT``:
      ``dN/dX`` y ``det J₀``).
    - ``evaluate`` y ``capture``: ``(serie, paralelo)`` con las firmas
      ``FAMILY_SIG`` y ``CAPTURE_SIG`` (``TL_FAMILY_SIG``, ``TL_CAPTURE_SIG``).
    - ``gauss``: ``(serie, paralelo)`` del kernel de puntos de la salida
      (``GAUSS_SIG``), o ``None`` si la formulación aún no lo tiene (TL, hasta
      el paso 3 del ADR 0046): entonces los lectores de la salida leen la
      familia elemento a elemento (``postprocess.output_family_of``) y sus
      accesos de salida por arreglos son error. Es la única marca de la
      salida por arreglos (revisión del diff del paso 2, hallazgo 1): una
      familia sin kernel de puntos no puede reevaluar sus puntos con el de
      otra formulación.
    - ``evaluate_args`` y ``capture_args``: ``d → tupla`` de las funciones del
      punto que reciben esos kernels detrás de la cinemática (las de
      Lagrangiano total por dimensión; ninguna en pequeñas deformaciones).
    - ``linearizes_to_parent``: su evaluación linealizada en ``u = 0`` (análisis
      lineal, base virgen) es la de pequeñas deformaciones con la ``B`` de
      ``BATCH_KINEMATICS`` (la del elemento padre; spec ``Quad4TL`` Q4), y con
      una base capturada, el desarrollo de Taylor de su evaluación en la base
      (ADR 0048 punto 6).
    - ``flag_inverted`` y ``det_F``: marca de elemento invertido de sus
      kernels (``None`` si la formulación no la tiene) y ``det F`` del punto
      marcado, ``det_F(cinemática, punto, X_e, u_e)``, para el mensaje.
    """
    kinematics: str
    evaluate: tuple
    capture: tuple
    evaluate_args: Callable
    capture_args: Callable
    gauss: tuple | None
    linearizes_to_parent: bool
    flag_inverted: int | None
    det_F: Callable | None


def _small_strain_kernels(kinematics: str) -> FormulationKernels:
    return FormulationKernels(
        kinematics,
        (solid_family_kernel, solid_family_kernel_parallel),
        (solid_family_capture_kernel, solid_family_capture_kernel_parallel),
        evaluate_args=lambda d: (), capture_args=lambda d: (),
        gauss=(solid_family_gauss_kernel, solid_family_gauss_kernel_parallel),
        linearizes_to_parent=False, flag_inverted=None, det_F=None)


def _total_lagrangian_kernels(kinematics: str) -> FormulationKernels:
    # Importación perezosa (ADR 0046 punto 3): los kernels TL se compilan o
    # se cargan del caché sólo en los análisis que tienen una familia TL.
    from solidum.math.batch import _kernels_tl as kernels_tl
    from solidum.math.batch import kernels
    from solidum.math.tl_kinematics import POINT_FUNCTIONS, point_det_F
    # Las constantes del kernel TL son copias (su caché no vería un cambio de
    # las de kernels.py; revisión del arquitecto del plan del paso 2, hallazgo 1).
    for name in ("FLAG_BAD_JACOBIAN", "PARALLEL_BLOCK"):
        if getattr(kernels_tl, name) != getattr(kernels, name):
            raise RuntimeError(
                f"_kernels_tl.{name} = {getattr(kernels_tl, name)} y kernels.{name} = "
                f"{getattr(kernels, name)}: las dos copias deben coincidir.")
    # La salida de una familia TL por arreglos (Cauchy y Almansi desde el
    # almacén de PK2; su kernel de puntos) es del paso 3: hasta entonces, sin
    # kernel de puntos, elemento a elemento.
    return FormulationKernels(
        kinematics,
        (kernels_tl.tl_family_kernel, kernels_tl.tl_family_kernel_parallel),
        (kernels_tl.tl_family_capture_kernel, kernels_tl.tl_family_capture_kernel_parallel),
        evaluate_args=lambda d: POINT_FUNCTIONS[d],
        capture_args=lambda d: POINT_FUNCTIONS[d][:1],
        gauss=None, linearizes_to_parent=True,
        flag_inverted=kernels_tl.FLAG_INVERTED, det_F=point_det_F)


# Formulación → (cinemática que exige la clase, cargador de sus kernels). La
# cinemática vive sólo aquí: el cargador la recibe (revisión del diff del paso
# 2, hallazgo 8). Las claves son el conjunto cerrado ``BATCH_FORMULATIONS`` de
# ``core/element.py`` (lo comprueba una prueba).
_FORMULATIONS = {
    SMALL_STRAIN: ("BATCH_KINEMATICS", _small_strain_kernels),
    TOTAL_LAGRANGIAN: ("BATCH_GRADIENT", _total_lagrangian_kernels),
}
_LOADED: dict[str, FormulationKernels] = {}


def _formulation_entry(name: str):
    entry = _FORMULATIONS.get(name)
    if entry is None:
        raise ValueError(
            f"Formulación cinemática del camino por lotes desconocida: {name!r}. "
            f"Las que tienen kernels son {sorted(_FORMULATIONS)} (BATCH_FORMULATIONS de "
            f"solidum.core.element).")
    return entry


def formulation_kernels(name: str) -> FormulationKernels:
    """Kernels de la formulación ``name`` (``BATCH_FORMULATION``); los carga
    la primera vez. ``ValueError`` si no está en la tabla."""
    kernels = _LOADED.get(name)
    if kernels is None:
        kinematics, loader = _formulation_entry(name)
        kernels = _LOADED[name] = loader(kinematics)
    return kernels


def material_is_batchable(material) -> bool:
    """El material declara esquema de estado y kernel puntual."""
    if material is None:
        return False
    if getattr(material, "STATE_SCHEMA", None) is None:
        return False
    kernel = getattr(material, "batch_kernel", None)
    return callable(kernel) and kernel() is not None


# Los ganchos de paso (``prepare_step``, P5; ``revise_step``, P9 del ADR 0041)
# también cuentan: un elemento que toma decisiones discretas guarda estado que
# el núcleo compilado no ve. ``compute_linearized_state`` también: la familia
# de una formulación de cinemática no lineal la sustituye por el kernel del
# padre (revisión del arquitecto del plan del paso 2, hallazgo 7).
_OWN_STATE_METHODS = ("compute_element_state", "compute_linearized_state", "commit_state",
                      "prepare_step", "revise_step")


def _has_own_state(cls) -> bool:
    """La clase redefine el cálculo o el commit por debajo de la clase que
    declaró ``BATCH_KINEMATICS`` (ADR 0020, P8).

    Es el caso de un elemento con **estado propio** fuera de ``ElementState``
    (p. ej. uno de usuario que hereda de ``Tri3`` y añade historia). El camino
    por lotes no llamaría a sus redefiniciones: calcularía como la clase base
    y haría el commit sin ellas, en silencio."""
    for klass in cls.__mro__:
        if klass.__dict__.get("BATCH_KINEMATICS") is not None:
            return False
        if any(m in klass.__dict__ for m in _OWN_STATE_METHODS):
            return True
    return False


def element_is_batchable(elem) -> bool:
    """El elemento declara cinemática compilada (la ``B`` de
    ``BATCH_KINEMATICS`` y la que pida su formulación), no tiene estado propio
    y su material es batchable. La formulación de la clase ya está en la tabla:
    lo comprueba ``Element.__init_subclass__`` al definirla."""
    cls = type(elem)
    if getattr(cls, "BATCH_KINEMATICS", None) is None:
        return False
    kinematics, _ = _formulation_entry(getattr(cls, "BATCH_FORMULATION", SMALL_STRAIN))
    if getattr(cls, kinematics, None) is None:
        return False
    if _has_own_state(type(elem)):
        return False
    if getattr(elem, "points", None) is None:
        return False
    return material_is_batchable(getattr(elem, "material", None))


def _quadrature_signature(elem) -> tuple:
    key = getattr(elem, "quadrature_key", None)
    if key is not None:
        return ("key", key)
    pts = tuple(tuple(float(c) for c in p) for p in elem.points)
    wts = tuple(float(w) for w in elem.weights)
    return ("tuple", pts, wts)


def family_key(elem) -> tuple:
    return (type(elem), id(elem.material), _quadrature_signature(elem), len(elem.nodes))


class Family:
    """Elementos que comparten receta y sus datos por filas."""

    def __init__(self, key: tuple, elements: list, positions: list[int],
                 dof_indices: list[list[int]],
                 memory_budget: int | None = None,
                 parallel: bool | None = None):
        self.key = key
        self.elements = elements
        self.positions = np.asarray(positions, dtype=np.int64)
        self.parallel = BATCH_PARALLEL_DEFAULT if parallel is None else bool(parallel)
        elem0 = elements[0]
        self.element_class = type(elem0)
        # Kernels de la formulación de la clase (tabla, ADR 0046 punto 3).
        self.formulation = getattr(self.element_class, "BATCH_FORMULATION", SMALL_STRAIN)
        self._kernels = formulation_kernels(self.formulation)
        pick = 1 if self.parallel else 0
        self.kernel = self._kernels.evaluate[pick]
        self.capture_kernel = self._kernels.capture[pick]
        gauss = self._kernels.gauss
        self.gauss_kernel = None if gauss is None else gauss[pick]
        # Evaluación linealizada en u = 0 de una formulación de cinemática no
        # lineal: la de pequeñas deformaciones con la B del padre.
        self.linear_kernel = solid_family_kernel_parallel if self.parallel else solid_family_kernel
        # Familia térmica: el "esfuerzo" del kernel es k·∇T = −q.
        quantity = point_quantity(elem0)
        self.is_thermal = quantity.kind == FLUX
        self.material = elem0.material
        N = len(elements)

        pts, w = elem0.batch_quadrature()
        self.gp_points = np.ascontiguousarray(pts, dtype=np.float64)
        self.gp_weights = np.ascontiguousarray(w, dtype=np.float64)
        self.n_gp = int(self.gp_points.shape[0])
        self.spatial_dim = int(self.gp_points.shape[1])
        self.n_nodes = len(elem0.nodes)
        self.n_dof = len(elem0.DOF_NAMES) * self.n_nodes
        self.n_sigma = int(quantity.dim)

        self.kin_fn = getattr(self.element_class, self._kernels.kinematics)
        self.linear_kin_fn = self.element_class.BATCH_KINEMATICS
        # Funciones del punto que reciben los kernels de la formulación (las
        # de Lagrangiano total de la dimensión; ninguna en pequeñas
        # deformaciones).
        self._evaluate_args = tuple(self._kernels.evaluate_args(self.spatial_dim))
        self._capture_args = tuple(self._kernels.capture_args(self.spatial_dim))
        self.mat_fn = self.material.batch_kernel()
        self.mat_params = np.ascontiguousarray(
            np.asarray(self.material.batch_params(), dtype=np.float64).reshape(-1))
        C = np.asarray(self.material.batch_matrix(), dtype=np.float64)
        if C.shape != (self.n_sigma, self.n_sigma):
            raise ValueError(
                f"{type(self.material).__name__}.batch_matrix() devuelve forma "
                f"{C.shape}; se esperaba ({self.n_sigma}, {self.n_sigma}) para "
                f"{self.element_class.__name__}."
            )
        self.C = np.ascontiguousarray(C)

        self.X = np.ascontiguousarray(np.stack(
            [e.batch_reference_coordinates(self.spatial_dim) for e in elements]
        ), dtype=np.float64)
        scale_attr = getattr(self.element_class, "BATCH_SCALE", None)
        if scale_attr is None:
            self.scale = np.ones(N)
        else:
            self.scale = np.ascontiguousarray(
                [float(getattr(e, scale_attr)) for e in elements], dtype=np.float64)

        self.dof_indices = np.ascontiguousarray(
            np.asarray(dof_indices, dtype=np.int64).reshape(N, self.n_dof))
        self.dof_flat = self.dof_indices.reshape(-1)

        self.schema = StateSchema(self.material.STATE_SCHEMA)
        initial = np.zeros(self.schema.n_state)
        self.schema.pack(self.material.initial_state(), initial)
        self.state = FamilyState(N, self.n_gp, self.schema, self.n_sigma, initial)

        # Posición del bloque contiguo de esta familia en el vector `data`
        # de la COO cacheada; la fija el Assembler al construir la topología.
        # El kernel escribe las K_e directamente en ese bloque (vista
        # ``(n, n_dof, n_dof)`` sobre ``data``): no hay copia ni buffer
        # aparte para las matrices elementales.
        self.ptr_start: int | None = None
        self.n_entries = N * self.n_dof * self.n_dof

        # El único temporal por trozo es F_e (8·n_dof bytes por elemento).
        budget = BATCH_MEMORY_BUDGET_BYTES if memory_budget is None else int(memory_budget)
        per_elem = 8 * self.n_dof
        self.chunk = int(max(1, min(N, budget // per_elem)))
        self._F_out = np.zeros((self.chunk, self.n_dof))

        # Funciones de forma en los puntos de Gauss del elemento de
        # referencia (iguales para toda la familia); se evalúan al primer
        # post-proceso que las pida.
        self._N_gp = None
        self._N_gp_ready = False

        self._adopted = False
        # Ley del material mientras una linealización la sustituye (ADR 0048
        # punto 5): ``(mat_fn, mat_params, C)`` reales, o ``None``.
        self._real_law = None
        # Filas de una base capturada, ``(P, 2n + n²)`` con ``[ε_b, σ_b,
        # vec(D_b)]`` por punto, y la zona de trabajo de ancho nulo que recibe
        # el kernel afín por punto como fila de prueba; ``None`` sin ella.
        self._base_rows = None
        self._no_state = None
        # Campo global de los desplazamientos de una base capturada instalada
        # (sin copia), o ``None``: el acceso al esfuerzo de salida decide con
        # él qué elementos están fuera de la base (paso C del ADR 0048).
        self._base_U = None
        # Base virgen instalada (``registry_point(trial)``: dónde vale el
        # registro de esfuerzos), o ``None`` (paso C-ii del ADR 0048).
        self._registry = None
        # Tipo de la base instalada: ``None``, ``"virgin"`` o ``"captured"``
        # (revisión del arquitecto del plan del paso 2, hallazgo 3): decide la
        # evaluación linealizada de una formulación de cinemática no lineal.
        self._base_kind = None

    # ------------------------------------------------------------------
    # Linealización de un análisis de rigidez fija (ADR 0048 punto 5)
    # ------------------------------------------------------------------

    @property
    def linearized(self) -> bool:
        """La familia evalúa la linealización de su material en vez de la ley."""
        return self._real_law is not None

    @property
    def reads_output_by_arrays(self) -> bool:
        """Los lectores de la salida leen esta familia por arreglos
        (``postprocess.output_family_of``): su formulación tiene kernel de
        puntos. Una familia TL no (hasta el paso 3 del ADR 0046): su almacén
        guarda PK2 y su salida se convierte elemento a elemento por la
        plantilla ``point_output``."""
        return self.gauss_kernel is not None

    def _require_array_output(self, what: str) -> None:
        """Los accesos de salida de la familia (:meth:`gauss_state`,
        :meth:`output_point_stresses`, :meth:`points_out_of_plane_stress`)
        leen el registro como esfuerzo de pequeñas deformaciones: en una
        familia cuya formulación no lee su salida por arreglos sería PK2
        rotulado como Cauchy, y es error (ADR 0046 punto 8, guarda hasta el
        paso 3; también la reevaluación fuera del registro, revisión del diff
        de B-i, hallazgo 6, y de C-ii, hallazgo 9)."""
        if not self.reads_output_by_arrays:
            raise NotImplementedError(
                f"{what} por arreglos de una familia de {self.element_class.__name__} "
                f"(formulación {self.formulation}): su salida se lee elemento a elemento "
                f"(point_output) hasta el paso 3 del ADR 0046.")

    def install_linearization(self, sigma0, D0, view) -> None:
        """Sustituye la ley del material por su linealización en la base
        virgen, ``σ = σ₀ + D₀·ε`` (deformación nula en ``u = 0``), con las
        variables de prueba iguales a las confirmadas; ``view`` es la vista
        que reciben sus elementos (``elem.compute_gauss_state`` ve la misma
        linealización que la familia)."""
        from solidum.materials._batch import affine_material_kernel
        if self._real_law is None:
            self._real_law = (self.mat_fn, self.mat_params, self.C)
        self._base_kind = "virgin"
        self.mat_fn = affine_material_kernel
        self.mat_params = np.ascontiguousarray(
            np.asarray(sigma0, dtype=np.float64).reshape(self.n_sigma))
        self.C = np.ascontiguousarray(np.asarray(D0, dtype=np.float64).reshape(
            self.n_sigma, self.n_sigma))
        for elem in self.elements:
            elem._linearization = view

    def capture_base_rows(self, U: np.ndarray) -> np.ndarray:
        """Filas de la base capturada en ``U`` (ADR 0048 punto 5):
        ``[ε_b, σ_b, vec(D_b)]`` de cada punto, la respuesta de la ley real
        desde el estado confirmado e incremento nulo (la del ADR 0031), sin
        tocar el estado de prueba. En una familia TL, ``ε_b`` es la
        deformación de Green-Lagrange y ``σ_b`` el PK2 (el kernel de captura
        de su formulación)."""
        if self._real_law is not None:
            raise RuntimeError("Family.capture_base_rows con una linealización instalada.")
        n = self.n_sigma
        P = self.n_elements * self.n_gp
        rows = np.zeros((P, 2 * n + n * n))
        u = np.ascontiguousarray(U[self.dof_indices], dtype=np.float64)
        st = self.state
        flags = np.zeros(P, dtype=np.int8)
        self.capture_kernel(
            self.kin_fn, *self._capture_args, self.mat_fn, self.X, u, self.gp_points,
            st.S_committed, np.empty_like(st.S_trial), self.mat_params, self.C, rows, flags)
        self._raise_if_bad_jacobian(flags)
        self._raise_if_inverted(flags, u)
        self._report_material_flags(flags)
        return rows

    def install_virgin_output(self, base, view=None) -> None:
        """Registra la base virgen ``base`` en la familia (paso C-ii del ADR
        0048): el acceso :meth:`output_point_stresses` recalcula en ``U`` el
        esfuerzo de los elementos donde el registro no vale
        (``base.registry_point``; tras el commit de salida de un estático
        lineal, el confirmado vale en ``U_lin``, no en ``u = 0``). ``view``,
        la vista de sus elementos si la familia ya linealizó su ley
        (:meth:`install_linearization`); sin ella (ley elástica lineal), una
        vista virgen sin registro, que no cambia su respuesta."""
        from solidum.core.linearization import ElementLinearization
        self._registry = base
        self._base_kind = "virgin"
        if view is None:
            view = ElementLinearization(base.id, zero_base=True, capturing=False, registry=base)
            for elem in self.elements:
                elem._linearization = view

    def install_output_base(self, base_id: int, base_U: np.ndarray) -> None:
        """Registra una base capturada en ``base_U`` en una familia cuya ley
        no se sustituye (material elástico lineal: su ley ya es su
        linealización): sus elementos comparten una vista sin filas y el
        acceso :meth:`output_point_stresses` recalcula en ``U`` el esfuerzo de
        los elementos fuera de la base (paso C del ADR 0048, revisión del plan,
        hallazgo 1)."""
        from solidum.core.linearization import ElementLinearization
        self._base_U = base_U
        self._base_kind = "captured"
        view = ElementLinearization(base_id, zero_base=False, capturing=False, base_U=base_U)
        for elem in self.elements:
            elem._linearization = view

    def install_point_linearization(self, base_id: int, rows: np.ndarray,
                                    base_U: np.ndarray) -> None:
        """Sustituye la ley del material por su linealización en una base
        capturada, punto a punto: ``σ = σ_b + D_b·(ε − ε_b)`` con las filas
        ``rows`` de :meth:`capture_base_rows` en el lugar de las filas de
        estado del kernel (``point_affine_material_kernel``). Las filas de
        estado no cambian (``fam.schema`` tampoco): las de prueba quedan
        iguales a las confirmadas, ``q_b``. Sus elementos comparten una vista
        cuyo registro de material son sus filas de la base, sin copiarlas
        (revisión del plan del paso B, hallazgo 5): su ``compute_gauss_state``
        ve la misma linealización que la familia. ``base_U``, el campo de la
        base: con él, la salida sabe qué elementos están fuera de la base
        (paso C)."""
        from solidum.core.linearization import ElementLinearization
        from solidum.materials._batch import point_affine_material_kernel
        if self._real_law is None:
            self._real_law = (self.mat_fn, self.mat_params, self.C)
        self.mat_fn = point_affine_material_kernel
        self._base_kind = "captured"
        self._base_rows = np.ascontiguousarray(rows, dtype=np.float64)
        self._no_state = np.zeros((self._base_rows.shape[0], 0))
        np.copyto(self.state.S_trial, self.state.S_committed)
        np.copyto(self.state.sig_trial, self.state.sig_committed)
        # Una vista por familia, compartida por sus elementos (revisión del
        # diff de B-i, hallazgo 4): el registro de cada punto es su fila.
        self._base_U = base_U
        view = ElementLinearization(base_id, zero_base=False, capturing=False,
                                    rows=self._base_rows, rows_n_gp=self.n_gp,
                                    rows_dim=self.n_sigma, base_U=base_U)
        for elem in self.elements:
            elem._linearization = view

    @property
    def base_rows(self) -> np.ndarray | None:
        """Filas de la base capturada instalada, o ``None``."""
        return self._base_rows

    def remove_linearization(self) -> None:
        """Devuelve la ley real del material y quita la vista de sus elementos
        (y suelta las filas de una base capturada; revisión del plan del paso
        B, hallazgo 13)."""
        if self._real_law is not None:
            self.mat_fn, self.mat_params, self.C = self._real_law
            self._real_law = None
        self._base_rows = None
        self._no_state = None
        self._base_U = None
        self._registry = None
        self._base_kind = None
        for elem in self.elements:
            elem._linearization = None

    def refresh_material_params(self) -> None:
        """Vuelve a leer ``batch_params`` del material (la razón de
        pseudo-tiempo, ADR 0034), también mientras una linealización lo
        sustituye: entonces se actualiza la ley guardada."""
        params = self.mat_params if self._real_law is None else self._real_law[1]
        np.copyto(params, np.asarray(self.material.batch_params(),
                                     dtype=np.float64).reshape(-1))

    # ------------------------------------------------------------------

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    def adopt_states(self) -> None:
        """Sustituye el ``ElementState`` de cada elemento por una vista sobre
        los arreglos de la familia, conservando el contenido previo, y deja
        en cada elemento la referencia ``_batch_family`` que usa el
        post-proceso por lotes para encontrar la familia desde el dominio."""
        if self._adopted:
            return
        for e, elem in enumerate(self.elements):
            elem._batch_family = self
            plain = getattr(elem, "state", None)
            if plain is None:
                # Elementos sin estado (térmicos): no se les impone uno.
                continue
            view = BatchedElementState(self.state, e)
            view.adopt(plain)
            elem.state = view
        self._adopted = True

    def release(self) -> None:
        """Devuelve a cada elemento un ``ElementState`` clásico con el
        contenido actual de los arreglos (al invalidar la topología) y
        retira la referencia a la familia."""
        if not self._adopted:
            return
        for elem in self.elements:
            if getattr(elem, "_batch_family", None) is self:
                elem._batch_family = None
            st = getattr(elem, "state", None)
            if isinstance(st, BatchedElementState) and st.family_state is self.state:
                elem.state = st.to_plain()
        self._adopted = False

    @property
    def adopted(self) -> bool:
        return self._adopted

    def commit(self) -> None:
        self.state.commit()

    # ------------------------------------------------------------------

    def evaluate(self, U: np.ndarray, data: np.ndarray, F_int: np.ndarray,
                 keep_trial: bool = False, linearized: bool = False,
                 force_peak: np.ndarray | None = None) -> None:
        """Evalúa ``K_e`` y ``F_int_e`` de todos los elementos en ``U`` y los
        vuelca en el vector COO ``data`` (contiguo, ``float64``) y en
        ``F_int``. Escribe el estado y los esfuerzos **trial** de la familia,
        salvo con ``keep_trial=True`` (evaluación auxiliar, p. ej. la rigidez
        en ``u = 0`` de ``assemble_system``): entonces el trial previo se
        restaura al salir, como hace ``Element.compute_global_stiffness``.

        ``linearized`` es la evaluación de un análisis de rigidez fija (la de
        ``Element.linearized_response``; ADR 0046 punto 10, ADR 0048 punto 6).
        En pequeñas deformaciones no cambia nada (la evaluación es su
        linealización). En una formulación de cinemática no lineal
        (``linearizes_to_parent``), la tabla de la revisión del arquitecto del
        plan del paso 2 (hallazgo 3), la del camino por elemento:

        - ``linearized`` con una base **capturada**: el desarrollo de Taylor
          de su respuesta en la base, ``K_b`` y ``f_b + K_b·(u − u_b)``, con
          ``K_b`` y ``f_b`` del kernel de la formulación en ``u_b`` con la ley
          de la familia, sin tocar el estado de prueba ni su bandera;
        - ``linearized`` sin base o con la virgen: la del padre, el kernel de
          pequeñas deformaciones con ``BATCH_KINEMATICS``, que anota la
          cinemática linealizada en el estado (spec ``Quad4TL`` Q4);
        - sin ``linearized`` (Newton, pasada de captura, ``assemble_system``):
          el kernel de la formulación con la ley instalada (real, afín
          constante o afín por punto); nunca Taylor.

        ``force_peak`` ``(N,)``, si se da, recibe el máximo de ``|f_e|`` de cada
        elemento (el aviso de fuerzas iniciales de la base virgen, sin
        depender de si el elemento va en familia)."""
        if keep_trial:
            st = self.state
            saved = (st.S_trial.copy(), st.sig_trial.copy(), st.linearized_trial.copy())
            try:
                self.evaluate(U, data, F_int, keep_trial=False, linearized=linearized,
                              force_peak=force_peak)
            finally:
                np.copyto(st.S_trial, saved[0])
                np.copyto(st.sig_trial, saved[1])
                np.copyto(st.linearized_trial, saved[2])
            return
        if self.ptr_start is None:
            raise RuntimeError("Family.evaluate: la familia no tiene posición en la COO.")
        N = self.n_elements
        n_gp = self.n_gp
        n_dof = self.n_dof
        u = np.ascontiguousarray(U[self.dof_indices], dtype=np.float64)
        st = self.state
        st.flags.fill(0)
        n2 = n_dof * n_dof
        # Con una base capturada, el kernel afín por punto lee las filas de la
        # base en el lugar de las de estado y no escribe variables internas.
        S_in, S_out = self._state_rows()
        sig_out = st.sig_trial
        kernel, kin, args = self.kernel, self.kin_fn, self._evaluate_args
        u_eval, du = u, None
        nonlinear = self._kernels.linearizes_to_parent
        if nonlinear and linearized and self._base_kind == "captured":
            # Taylor en la base: el kernel se evalúa en u_b hacia zonas de
            # trabajo; el estado de prueba (el de la base) no cambia.
            u_eval = np.ascontiguousarray(self._base_U[self.dof_indices], dtype=np.float64)
            du = u - u_eval
            if S_out is st.S_trial:
                S_out = np.empty_like(st.S_trial)
            sig_out = np.empty_like(st.sig_trial)
        elif nonlinear and linearized:
            kernel, kin, args = self.linear_kernel, self.linear_kin_fn, ()
            st.linearized_trial.fill(True)
        else:
            st.linearized_trial.fill(False)
        for e0 in range(0, N, self.chunk):
            e1 = min(N, e0 + self.chunk)
            n = e1 - e0
            r0, r1 = e0 * n_gp, e1 * n_gp
            p0 = self.ptr_start + e0 * n2
            K_out = data[p0:p0 + n * n2].reshape(n, n_dof, n_dof)
            F_out = self._F_out[:n]
            kernel(
                kin, *args, self.mat_fn,
                self.X[e0:e1], u_eval[e0:e1], self.gp_points, self.gp_weights,
                self.scale[e0:e1],
                S_in[r0:r1], S_out[r0:r1],
                self.mat_params, self.C,
                K_out, F_out, sig_out[r0:r1], st.flags[r0:r1],
            )
            self._raise_if_bad_jacobian(st.flags[r0:r1], e0)
            self._raise_if_inverted(st.flags[r0:r1], u_eval, e0)
            if du is not None:
                F_out += np.einsum("eij,ej->ei", K_out, du[e0:e1])
            if force_peak is not None:
                force_peak[e0:e1] = np.max(np.abs(F_out), axis=1)
            F_int += np.bincount(
                self.dof_flat[e0 * n_dof:e1 * n_dof],
                weights=F_out.reshape(-1), minlength=F_int.shape[0],
            )
        self._report_material_flags(st.flags)

    def _state_rows(self):
        """``(S_in, S_out)`` del kernel: las filas de estado confirmadas y de
        prueba o, con una base capturada, sus filas y la zona de ancho nulo."""
        if self._base_rows is not None:
            return self._base_rows, self._no_state
        return self.state.S_committed, self.state.S_trial

    # ------------------------------------------------------------------

    def _raise_if_bad_jacobian(self, flags: np.ndarray, e_offset: int = 0) -> None:
        """Convierte las marcas ``FLAG_BAD_JACOBIAN`` del kernel en el
        ``ValueError`` del camino por elemento, con los ids afectados."""
        bad = np.flatnonzero(flags == FLAG_BAD_JACOBIAN)
        if bad.size == 0:
            return
        elems = sorted({int(e_offset + r // self.n_gp) for r in bad})
        ids = [self.elements[e].id for e in elems[:10]]
        more = "" if len(elems) <= 10 else f" (y {len(elems) - 10} más)"
        raise ValueError(
            f"Jacobiano negativo o cero en {self.element_class.__name__} "
            f"id={ids if len(ids) > 1 else ids[0]}{more}. Revisa la conectividad "
            f"(orden de nodos) o la distorsión del elemento."
        )

    def _raise_if_inverted(self, flags: np.ndarray, u: np.ndarray, e_offset: int = 0) -> None:
        """Convierte la marca de elemento invertido de los kernels de una
        formulación de cinemática no lineal (``det F ≤ 0``) en la
        ``ElementInversionError`` del camino por elemento, con el id del
        primer elemento marcado, su punto y su ``det F`` (ADR 0046 punto 4).
        ``u`` son los desplazamientos locales de toda la familia con que se
        evaluó; ``e_offset``, el primer elemento de ``flags``."""
        mark = self._kernels.flag_inverted
        if mark is None:
            return
        bad = np.flatnonzero(flags == mark)
        if bad.size == 0:
            return
        r = int(bad[0])
        e, g = e_offset + r // self.n_gp, r % self.n_gp
        det_F = self._kernels.det_F(self.kin_fn, self.gp_points[g], self.X[e], u[e])
        raise ElementInversionError(self.elements[e].id, self.element_class.__name__, g, det_F)

    def _report_material_flags(self, flags: np.ndarray) -> None:
        n_flagged = int(np.count_nonzero(flags > 0))
        if n_flagged:
            self.material.batch_report(n_flagged)

    # ------------------------------------------------------------------
    # Post-proceso por familia (ADR 0014 §9)
    # ------------------------------------------------------------------

    def gauss_shape_functions(self):
        """``N`` en los puntos de Gauss del elemento de referencia,
        ``(n_gp, n_nodos)``, o ``None`` si el elemento no las declara."""
        if not self._N_gp_ready:
            N = self.elements[0].batch_shape_functions(self.gp_points)
            self._N_gp = None if N is None else np.ascontiguousarray(N, dtype=np.float64)
            self._N_gp_ready = True
        return self._N_gp

    def gauss_points_global(self):
        """Coordenadas globales de los puntos de Gauss, ``(N, n_gp, d)``:
        ``x_g = N(ξ_g)·X_e`` sobre la geometría de referencia. ``None`` si
        el elemento no declara funciones de forma."""
        N = self.gauss_shape_functions()
        if N is None:
            return None
        return np.einsum("gn,end->egd", N, self.X)

    def gauss_state(self, U: np.ndarray) -> dict:
        """``compute_gauss_state`` de toda la familia en una llamada.

        Evalúa la cinemática y la constitutiva en cada punto de Gauss desde
        el estado **committed** (como hace ``compute_gauss_state`` en el
        camino por elemento) sin tocar el trial. Devuelve arreglos con el
        eje de elemento delante, en el orden de ``self.elements``:

        - mecánica: ``strain`` y ``stress`` ``(N, n_gp, n_sigma)``;
        - térmica: ``grad_T`` y ``flux`` ``(N, n_gp, d)`` con ``q = −k·∇T``;
        - ``points_natural`` ``(n_gp, d)`` y ``points_global`` ``(N, n_gp, d)``
          (``None`` si el elemento no declara funciones de forma).

        La rodaja ``[i]`` de cada arreglo es exactamente lo que devolvería
        ``self.elements[i].compute_gauss_state(U)`` (salvo el último bit
        del orden de suma de ``B·u``).
        """
        self._require_array_output("compute_gauss_state")
        N = self.n_elements
        n_gp = self.n_gp
        n_sig = self.n_sigma
        eps, sig = self._gauss_points(U, None)
        eps = eps.reshape(N, n_gp, n_sig)
        sig = sig.reshape(N, n_gp, n_sig)
        out = {
            "points_natural": self.gp_points.copy(),
            "points_global": self.gauss_points_global(),
        }
        if self.is_thermal:
            out["grad_T"] = eps
            out["flux"] = -sig
        else:
            out["strain"] = eps
            out["stress"] = sig
        return out

    def _gauss_points(self, U: np.ndarray, elements) -> tuple[np.ndarray, np.ndarray]:
        """``(ε, σ)`` ``(P, n_sigma)`` de los puntos de los elementos
        ``elements`` (índices en ``self.elements``, ordenados; ``None``: todos)
        en ``U``, desde el estado confirmado (o las filas de la base) y sin
        tocar el de prueba: el núcleo de :meth:`gauss_state`, que evalúa cada
        elemento por separado (un subconjunto da los mismos bits)."""
        self._require_array_output("La reevaluación de los puntos")
        n_gp = self.n_gp
        n_sig = self.n_sigma
        st = self.state
        u = U[self.dof_indices]
        X = self.X
        if self._base_rows is not None:
            S_in, scratch = self._base_rows, self._no_state
        else:
            S_in, scratch = st.S_committed, st.S_trial
        if elements is not None:
            elements = np.asarray(elements, dtype=np.int64)
            rows = (elements[:, None] * n_gp + np.arange(n_gp)[None, :]).reshape(-1)
            u, X = u[elements], X[elements]
            S_in, scratch = S_in[rows], scratch[rows]
        u = np.ascontiguousarray(u, dtype=np.float64)
        X = np.ascontiguousarray(X)
        S_in = np.ascontiguousarray(S_in)
        scratch = np.empty_like(scratch)
        P = u.shape[0] * n_gp
        eps = np.zeros((P, n_sig))
        sig = np.zeros((P, n_sig))
        flags = np.zeros(P, dtype=np.int8)
        self.gauss_kernel(
            self.kin_fn, self.mat_fn, X, u, self.gp_points,
            S_in, scratch, self.mat_params, self.C, eps, sig, flags,
        )
        if elements is None:
            self._raise_if_bad_jacobian(flags)
        elif np.any(flags == FLAG_BAD_JACOBIAN):
            # Las marcas en las filas de la familia, para nombrar los elementos.
            full = np.zeros(self.n_elements * n_gp, dtype=np.int8)
            full[rows[flags == FLAG_BAD_JACOBIAN]] = FLAG_BAD_JACOBIAN
            self._raise_if_bad_jacobian(full)
        self._report_material_flags(flags)
        return eps, sig

    def _elements_off_base(self, U: np.ndarray, elements, trial: bool = False) -> np.ndarray:
        """``(len(elements),)``: los elementos ``elements`` (índices en
        ``self.elements``) cuyos desplazamientos en ``U`` se apartan de los del
        punto donde vale su registro de esfuerzos: los de la base capturada o,
        con la virgen, los de ``registry_point(trial)`` (todos, si no se
        sabe). Gemelo por arreglos de ``Element._reads_registry`` (mismo
        criterio: algún grado de libertad del elemento distinto; lo comprueba
        una prueba de equivalencia); sólo lee las filas pedidas (revisión del
        diff de C-i, hallazgo 4)."""
        elements = np.asarray(elements, dtype=np.int64)
        point = self._base_U
        if self._registry is not None:
            point = self._registry.registry_point(trial)
            if point is None or np.shape(point) != np.shape(U):
                return np.ones(elements.size, dtype=bool)
        dofs = self.dof_indices[elements]
        return np.any(U[dofs] != point[dofs], axis=1)

    def output_point_stresses(self, U: np.ndarray, rows=None, trial: bool = False) -> np.ndarray:
        """El esfuerzo de salida ``(P, n_sigma)`` de los puntos ``rows`` de la
        familia (índices de fila de sus arreglos de estado; ``None``: todos, en
        orden) en ``U``: el acceso único de los lectores de la salida por
        familias (ADR 0048, paso C), el de ``Element.output_point_stresses``.

        Sin base, el registro guardado (confirmado o, con ``trial``, de
        prueba), como siempre; también en los elementos donde vale (los que
        están en la base capturada; con la virgen, donde se evaluó o se
        confirmó por última vez, :meth:`_elements_off_base`). En los demás,
        con una base instalada, el del modelo linealizado en ``U``: su
        reevaluación (la de :meth:`gauss_state`, con la ley afín por punto o
        la elástica de la familia), sin tocar el estado."""
        self._require_array_output("El esfuerzo de salida")
        st = self.state
        stored = st.sig_trial if trial else st.sig_committed
        rows = (np.arange(stored.shape[0]) if rows is None
                else np.asarray(rows, dtype=np.int64).reshape(-1))
        out = np.array(stored[rows], dtype=np.float64)
        if (self._base_U is None and self._registry is None) or self.is_thermal:
            return out
        elem_of_row = rows // self.n_gp
        asked = np.unique(elem_of_row)
        moved = np.zeros(self.n_elements, dtype=bool)
        moved[asked] = self._elements_off_base(U, asked, trial)
        sel = moved[elem_of_row]
        if not sel.any():
            return out
        elements = np.unique(elem_of_row[sel])
        _, sig = self._gauss_points(U, elements)
        position = np.full(self.n_elements, -1, dtype=np.int64)
        position[elements] = np.arange(elements.size)
        r = rows[sel]
        out[sel] = sig[position[r // self.n_gp] * self.n_gp + r % self.n_gp]
        return out

    def state_average(self, name: str | None, trial: bool = False):
        """Promedio sobre los puntos de Gauss de la variable interna escalar
        ``name`` del estado committed (o del de prueba), ``(N,)``. Si ``name``
        no es una variable escalar del esquema se toma la primera escalar; si
        no hay ninguna, ceros. Es la versión por arreglos del promedio de la
        ``PRIMARY_STATE_VAR`` que exporta el VTK."""
        schema = self.schema
        col = None
        if name is not None and name in schema.names:
            k = schema.names.index(name)
            if schema.shapes[k] == ():
                col = schema.offsets[k]
        if col is None:
            for k, shape in enumerate(schema.shapes):
                if shape == ():
                    col = schema.offsets[k]
                    break
        if col is None:
            return np.zeros(self.n_elements)
        S = self.state.S_trial if trial else self.state.S_committed
        return S[:, col].reshape(self.n_elements, self.n_gp).mean(axis=1)

    def points_out_of_plane_stress(self, sigma: np.ndarray, rows=None,
                                   trial: bool = False) -> np.ndarray:
        """``σ_zz`` ``(P,)`` de los puntos ``rows`` de la familia (índices de
        fila de sus arreglos de estado; ``None``: todos, en orden) para sus
        esfuerzos del plano ``sigma`` ``(P, 3)``, con las variables internas
        confirmadas o, con ``trial``, las de prueba:
        ``batch_out_of_plane_stress`` del material.

        Punto de acceso único de la salida por familias a la componente fuera
        del plano (ADR 0048 punto 4), el de ``Element.point_out_of_plane_stress``
        en los elementos sueltos: ningún lector llama al material
        directamente (prueba sintáctica). Con una base capturada y una fórmula
        que no es afín en ``σ``, su linealización en el esfuerzo de la base de
        cada punto, ``g(σ_b, q_b) + J_b·(σ − σ_b)`` (paso B)."""
        from solidum.core.linearization import (
            out_of_plane_linearization,
            undeclared_out_of_plane_error,
        )
        self._require_array_output("La componente fuera del plano")
        S = self.state.S_trial if trial else self.state.S_committed
        if rows is not None:
            S = S[rows]
        material = self.material
        if self._base_rows is not None:
            mode = out_of_plane_linearization(material, "stress")
            if mode is None:
                raise undeclared_out_of_plane_error(material, "stress")
            if mode == "tangent":
                base = self._base_rows if rows is None else self._base_rows[rows]
                n = self.n_sigma
                sigma_b = np.ascontiguousarray(base[:, n:2 * n])
                value_b = material.batch_out_of_plane_stress(sigma_b, S)
                J = material.batch_out_of_plane_stress_tangent(sigma_b, S)
                return value_b + np.einsum("pa,pa->p", J, np.asarray(sigma) - sigma_b)
        return material.batch_out_of_plane_stress(sigma, S)


def build_families(elements: list, dof_indices: list[list[int]],
                   memory_budget: int | None = None,
                   parallel: bool | None = None) -> tuple[list[Family], list[int]]:
    """Agrupa los elementos batchables por clave de familia.

    Returns
    -------
    families, loose
        Familias construidas (en orden de primera aparición) y posiciones
        (índices en ``elements``) de los elementos que siguen el camino
        por elemento.
    """
    groups: dict[tuple, tuple[list, list[int]]] = {}
    loose: list[int] = []
    for pos, elem in enumerate(elements):
        if not element_is_batchable(elem):
            loose.append(pos)
            continue
        key = family_key(elem)
        if key not in groups:
            groups[key] = ([], [])
        groups[key][0].append(elem)
        groups[key][1].append(pos)

    families = []
    for key, (elems, positions) in groups.items():
        fam = Family(key, elems, positions, [dof_indices[p] for p in positions],
                     memory_budget=memory_budget, parallel=parallel)
        families.append(fam)
    if families:
        _log.debug(
            "Ensamblaje por lotes: %d familia(s), %d elemento(s) por lotes, %d por elemento.",
            len(families), sum(f.n_elements for f in families), len(loose),
        )
    return families, loose
