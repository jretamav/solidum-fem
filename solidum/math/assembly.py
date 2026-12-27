# solidum_fem/solidum/math/assembly.py
import re
import weakref
from typing import Callable, NamedTuple

import numpy as np
import scipy.sparse as sp

from solidum.bc.constraints import ConstraintSet, reduce_matrix
from solidum.constants import BATCH_ASSEMBLY_DEFAULT, BATCH_PARALLEL_DEFAULT
from solidum.core.element import element_dimension
from solidum.core.domain import Domain
from solidum.core.element import Element
from solidum.core.errors import InadmissibleIterateError, InvalidParameterError
from solidum.core.load_vector import (EquivalentLoadLayout, EquivalentLoads, LoadSamples,
                                      LoadVector, is_follower_load)
from solidum.logging import get_logger
from solidum.math.batch.family import Family, build_families
from solidum.math.batch.kernels import coo_to_csr_reduce, coo_to_csr_reduce_parallel

_log = get_logger("assembly")


class LoadedSystem(NamedTuple):
    """Sistema ensamblado con sus cargas (``Assembler.assemble_loaded_system``,
    ADR 0047, punto 3): la tangente con la rigidez de carga de los términos
    con presión seguidora, las fuerzas internas y cada carga evaluada en el
    estado (``forces[i]``, sin su coeficiente)."""
    K: sp.csr_matrix
    F_int: np.ndarray
    forces: tuple


def _own_linearization(elem) -> bool:
    """El elemento redefine su linealización en ``u = 0`` (cinemática no
    lineal): su estado lleva la bandera ``linearized``."""
    return type(elem).compute_linearized_state is not Element.compute_linearized_state


def _law_is_linear_elastic(material) -> bool:
    from solidum.core.linearization import material_is_linear_elastic
    return material_is_linear_elastic(material)


def _needs_point_linearization(elem) -> bool:
    """Algún punto del elemento tiene una ley que no es su propia
    linealización (ADR 0048 punto 5): material o sección no elásticos
    lineales, o una ley de interfaz. Los térmicos no tienen base."""
    from solidum.core.linearization import section_is_linear_elastic
    from solidum.core.point_quantity import FLUX, point_quantity
    if point_quantity(elem).kind == FLUX:
        return False
    section = getattr(elem, "section", None)
    if section is not None and not section_is_linear_elastic(section):
        return True
    material = getattr(elem, "material", None)
    return material is not None and not _law_is_linear_elastic(material)


def _constraint_cycles(masters_of: dict) -> list[list]:
    """Ciclos de las cadenas maestro-esclavo de las restricciones lineales.

    ``masters_of`` asocia cada esclavo con sus maestros (en cualquier
    identificación hashable: número de ecuación o par ``(nodo, dof)``). Sólo
    cuentan los maestros que son a su vez esclavos; la autorreferencia directa
    (``s`` entre sus propios maestros) no se informa aquí. Devuelve cada ciclo
    como ``[s₀, s₁, …, s₀]``, con ``s_{k+1}`` maestro de ``s_k``.

    La usan el lector YAML, que valida el bloque ``linear_constraints`` al
    leer, y el ``Assembler``, que nombra los grados de libertad del ciclo
    cuando el cierre transitivo del ``ConstraintSet`` falla: ese cierre no
    detecta como autorreferencia un ciclo de tres o más esclavos, que rota
    sin cerrarse, y su mensaje no dice qué grados de libertad lo forman."""
    graph = {s: [m for m in masters if m in masters_of and m != s]
             for s, masters in masters_of.items()}
    state = dict.fromkeys(graph, 0)        # 0 sin visitar, 1 en curso, 2 hecho
    cycles = []
    for root in graph:
        if state[root]:
            continue
        path, stack = [root], [iter(graph[root])]
        state[root] = 1
        while stack:
            nxt = next(stack[-1], None)
            if nxt is None:
                state[path.pop()] = 2
                stack.pop()
            elif state[nxt] == 0:
                state[nxt] = 1
                path.append(nxt)
                stack.append(iter(graph[nxt]))
            elif state[nxt] == 1:
                cycles.append(path[path.index(nxt):] + [nxt])
    return cycles


def check_kinematic_compatibility(elements) -> None:
    """Red al ensamblar de :func:`kinematic_compatibility_problem`: un dato
    del modelo, con la marca de entrada (lo comprueba también la lectura del
    YAML, fase iv; ADR 0049, paso 4b)."""
    problem = kinematic_compatibility_problem(elements)
    if problem is not None:
        raise InvalidParameterError(problem)


def kinematic_compatibility_problem(elements) -> str | None:
    """Texto del problema si el modelo combina sólidos de cinemática no lineal
    (los TL) con elementos de salto local de cinemática lineal (interfaces
    cohesivas o de contacto y adherencia barra–sólido).

    Decisión del usuario del 2026-11-30 (spec ``Quad4TL``, Q2; ADR 0046 punto
    8): los ejes de la junta son fijos en la referencia y, con giros grandes,
    leen el salto en ejes equivocados (una junta girada 30° con abertura δ lee
    0.87·δ de abertura y 0.5·δ de deslizamiento; con fricción, una fricción
    inexistente). Es error hasta que exista la variante con ejes que giran con
    la junta (un elemento de salto con ``GEOMETRICALLY_NONLINEAR``)."""
    from solidum.core.element import SMALL_STRAIN
    from solidum.core.point_quantity import JUMP, point_quantity
    large, joints = [], []
    for el in elements:
        nonlinear = getattr(el, "GEOMETRICALLY_NONLINEAR", False)
        # Sólido de cinemática no lineal: el que declara una formulación de
        # sólido distinta de la de pequeñas deformaciones (ADR 0046).
        if nonlinear and getattr(el, "BATCH_FORMULATION", SMALL_STRAIN) != SMALL_STRAIN:
            large.append(el)
        elif point_quantity(el).kind == JUMP and not nonlinear:
            joints.append(el)
    if large and joints:
        solids = sorted({type(e).__name__ for e in large})
        kinds = sorted({type(e).__name__ for e in joints})
        return (
            f"El modelo combina sólidos de desplazamientos grandes ({', '.join(solids)}) con "
            f"interfaces o adherencia ({', '.join(kinds)}; elementos "
            f"{[e.id for e in joints][:10]}). Las interfaces y la adherencia miden el salto en "
            f"ejes fijos de la configuración inicial: con giros grandes leerían la abertura "
            f"como deslizamiento (y una fricción inexistente). Esta combinación todavía no "
            f"está disponible; use los sólidos de cinemática lineal o quite las interfaces.")
    return None


class Assembler:
    """Ensambla las matrices y vectores globales del dominio.

    Dos caminos coexisten (ADR 0014):

    - **por lotes** (``batch=True``, default de ``BATCH_ASSEMBLY_DEFAULT``):
      los elementos cuya clase declara ``BATCH_KINEMATICS`` y cuyo material
      declara ``STATE_SCHEMA`` + kernel puntual se agrupan en *familias*
      (misma clase, misma instancia de material, misma cuadratura, mismo
      número de nodos) y se evalúan dentro de un único kernel compilado;
      su estado interno vive en arreglos (``FamilyState``) y ``elem.state``
      pasa a ser una vista sobre ellos.
    - **por elemento**: el bucle de siempre sobre ``compute_element_state``.
      Lo siguen los elementos sin kernel (1D, elementos con estado propio,
      materiales sin esquema) y todo el modelo cuando ``batch=False``.

    Ambos caminos ejecutan las mismas funciones compiladas por punto de
    Gauss y producen ``K`` y ``F_int`` idénticos a precisión de máquina; lo
    garantiza ``tests/test_batch_assembly.py`` sobre los registros
    completos. Los solvers no distinguen el camino: consumen
    ``assemble_non_linear_system``, ``commit_all_states`` y ``reduce`` como
    siempre.

    Parameters
    ----------
    domain
        Dominio con nodos y elementos.
    batch
        ``True`` / ``False`` para forzar el camino; ``None`` lee
        ``solidum.constants.BATCH_ASSEMBLY_DEFAULT``.
    batch_memory_budget
        Presupuesto (bytes) para los temporales de un trozo de familia;
        ``None`` ⇒ ``BATCH_MEMORY_BUDGET_BYTES``.
    parallel
        Variante del kernel de familia: ``True`` reparte los elementos de
        cada trozo entre los hilos de Numba (``prange``), ``False`` usa la
        variante serie; ``None`` lee ``BATCH_PARALLEL_DEFAULT``. El
        resultado es bit a bit el mismo. El número de hilos lo fija Numba
        (``numba.set_num_threads`` / ``NUMBA_NUM_THREADS``).
    """

    #: Cachés derivadas del modelo, con su valor de partida: se reconstruyen
    #: solas cuando hacen falta y no son estado. :meth:`invalidate` las
    #: descarta recorriendo esta tabla (un valor invocable da uno nuevo).
    _RESET_CACHES = {
        "_topology_built": False, "_topology_key": None,
        "_constraint_set": None, "_constraint_fp": None,
        "_M_global": None, "_M_lumping": None, "_M_nodal_key": None,
        "_pt_cache": None, "_hook_cache": dict, "_element_symmetry": None,
    }
    #: Lo que construye la topología y el ensamblaje (válido mientras
    #: ``_topology_built``; se rehace al reconstruirla) y las cachés débiles.
    _DERIVED_CACHES = (
        "ndof", "K_global", "F_global", "_coo_rows", "_coo_cols", "_total_entries",
        "_elem_dof_indices", "_elem_ptr", "_csr_indptr", "_csr_indices", "_nnz",
        "_csr_src_ptr", "_csr_src_idx", "_data", "_families", "_loose",
        "_load_symmetry", "_follower_positions",
    )
    #: Todo lo que no es estado del ensamblador. La prueba del contrato de
    #: construcción de los solvers (``tests/test_solver_construction_contract.py``;
    #: ADR 0049, punto 6) compara todo lo demás antes y después de construir
    #: cada solver; el estado de las familias por lotes (``_families``) lo
    #: compara aparte. Un atributo nuevo es estado salvo que se declare aquí.
    CACHES = tuple(_RESET_CACHES) + _DERIVED_CACHES

    def __init__(self, domain: Domain, batch: bool | None = None,
                 batch_memory_budget: int | None = None,
                 parallel: bool | None = None):
        self.domain = domain
        self.ndof = 0
        self.K_global = None
        self.F_global = None

        self.batch = BATCH_ASSEMBLY_DEFAULT if batch is None else bool(batch)
        self.batch_memory_budget = batch_memory_budget
        self.parallel = BATCH_PARALLEL_DEFAULT if parallel is None else bool(parallel)

        # Cachés con su valor de partida: el mismo que restituye
        # ``invalidate()`` (revisión del diff del paso 4a del ADR 0049, L12).
        for nombre, valor in self._RESET_CACHES.items():
            setattr(self, nombre, valor() if callable(valor) else valor)

        # Variables para caché de topología COO
        self._coo_rows = None
        self._coo_cols = None
        self._total_entries = 0
        self._elem_dof_indices = []
        # Posición del bloque de cada elemento (orden del dominio) en `data`.
        self._elem_ptr = np.zeros(0, dtype=np.int64)
        # Familias por lotes y posiciones (orden del dominio) de los
        # elementos que siguen el camino por elemento.
        self._families: list[Family] = []
        self._loose: list[int] = []

        # Pseudo-tiempo de los solvers incrementales (ADR 0034): incremento
        # del intento de paso en curso, el del último paso confirmado y si
        # hay un intento abierto (``prepare_all_steps`` sin commit todavía).
        self._pseudo_time_increment: float | None = None
        self._pseudo_time_last_increment: float | None = None
        self._step_attempt_open = False

        # Elementos cuya clase redefine cada gancho de paso (``prepare_step``,
        # ``revise_step``; ADR 0020 P5 y ADR 0041 P9), por nombre, con la
        # huella de topología con que se calcularon; y si la última evaluación
        # pasó por la revisión del paso convergido (guarda del commit):
        # ``_hook_cache``, en ``_RESET_CACHES``.
        self._evaluation_revised = False

        # Caché del ConstraintSet (ADR 0004 fase 1): ``_constraint_set``, en
        # ``_RESET_CACHES``.

        # Fuerzas internas del paso confirmado (ADR 0040, punto 4): ``(U, F_int)``
        # de la última evaluación (``assemble_non_linear_system``) y, tras el
        # commit, las del estado confirmado. Ver :meth:`internal_forces_at`.
        self._last_evaluation: tuple[np.ndarray, np.ndarray] | None = None
        self._converged_forces: tuple[np.ndarray, np.ndarray] | None = None

        # Base de linealización instalada por un análisis de rigidez fija (ADR
        # 0048 punto 3) y época del estado interno: sube con cada commit e
        # ``invalidate`` (clave de validez de las bases).
        self._base = None
        self._epoch = 0
        # Presión seguidora (ADR 0047, puntos 3 y 5): posiciones CSR de los
        # bloques de cada disposición de caras, por clave de topología; el
        # veredicto de simetría de elementos y materiales, por clave de
        # topología, y el de cada presión, por restricciones y g₀.
        self._follower_positions = weakref.WeakKeyDictionary()
        self._load_symmetry = weakref.WeakKeyDictionary()
        # Mientras ``capture_base`` evalúa en u_b (la pasada que da K_b y
        # registra cada punto): esa pasada es la evaluación real del elemento,
        # no su respuesta linealizada. En Δu = 0 las dos dan lo mismo (Taylor
        # en la base es ``base_response``, *medido* bit a bit por el
        # arquitecto, revisión del diff de B-ii, hallazgo 8), pero por
        # ``linearized_response`` cada elemento de cinemática no lineal se
        # evaluaría dos veces (``evaluate_without_trace``) y la captura
        # dependería de esa coincidencia.
        self._capturing = False

        # Casi-núcleo del sistema reducido para el precondicionador AMG
        # (ADR 0018), con la huella (topología, restricciones) con que se
        # calculó.
        self._near_nullspace: np.ndarray | None = None
        self._near_nullspace_key: tuple | None = None
        # Modos de cuerpo rígido en el espacio completo, con sus etiquetas
        # (ADR 0019): los comparten AMG y la detección de mecanismos.
        self._rigid_basis = None
        self._rigid_basis_key: tuple | None = None

        # Caché de la matriz de masa global (ADR 0009; ``_M_global``,
        # ``_M_lumping`` y ``_M_nodal_key``, la huella de las masas de nudo,
        # ADR 0024) y huellas del modelo entre llamadas (``_topology_key``,
        # ``_constraint_fp``; auditoría 2026-09-22): en ``_RESET_CACHES``.

        # Registro heredado (anterior al ADR 0027): cargas nodales equivalentes
        # por elemento del último ``assemble_body_load`` / ``assemble_self_weight``
        # y su versión, que aumenta con cada carga de cuerpo ensamblada. Desde
        # el ADR 0027 cada carga lleva las suyas (``LoadVector``); el registro
        # sólo se usa para un ``np.ndarray`` simple que las perdió, y la
        # versión delata la ambigüedad de varias cargas de cuerpo.
        self.equivalent_loads: dict[int, np.ndarray] = {}
        self.equivalent_loads_version: int = 0
        # Disposición compartida de las cargas equivalentes de este
        # ensamblador: combinar dos cargas suyas es una suma vectorizada.
        self._equivalent_layout: EquivalentLoadLayout | None = None
        # Ídem para las muestras de la carga a lo largo de los elementos de
        # línea (ADR 0044 §3).
        self._sample_layout: EquivalentLoadLayout | None = None

    def _get_element_global_indices(self, element) -> list:
        """Extrae los índices globales de DOFs del elemento en el orden correcto.

        Delega en element.get_global_dof_indices(), que itera sobre DOF_NAMES × nodos
        sin asumir uniformidad de DOFs entre nodos.
        """
        return element.get_global_dof_indices()

    def _build_topology(self):
        """Precalcula y cachea la topología de ensamblaje (filas, columnas y
        mapeo) una sola vez, y construye las familias por lotes.

        El vector COO ``data`` se ordena **por familia**: cada familia ocupa
        un bloque contiguo (sus elementos en orden del dominio) y los
        elementos del camino por elemento van detrás. La conversión a CSR
        suma duplicados con independencia del orden, así que el patrón de
        ``K`` no cambia; lo que se gana es volcar cada trozo de familia con
        una asignación de rodaja en vez de un índice disperso.
        """
        if self.domain.total_dofs == 0:
            self.domain.generate_equation_numbers()

        self.forget_converged_forces()
        self.ndof = self.domain.total_dofs
        elements = list(self.domain.elements.values())
        check_kinematic_compatibility(elements)
        self._elem_dof_indices = [self._get_element_global_indices(e) for e in elements]
        for e, idx in zip(elements, self._elem_dof_indices):
            if idx and min(idx) < 0:
                # Un índice −1 leería en silencio el último grado de libertad.
                raise ValueError(
                    f"el elemento {e.id} tiene grados de libertad sin numerar (nodos "
                    f"{[n.id for n in e.nodes if any(v < 0 for v in n.dofs.values())]}): el "
                    f"modelo cambió después de numerarlo; llame a "
                    f"domain.generate_equation_numbers() antes de ensamblar.")
        self._total_entries = sum(len(idx) ** 2 for idx in self._elem_dof_indices)

        # La base instalada describe la topología anterior (ADR 0048 punto 3).
        if self._base is not None:
            self._retire_base("un cambio de la topología del modelo")
        self._release_families()
        if self.batch:
            self._families, self._loose = build_families(
                elements, self._elem_dof_indices, self.batch_memory_budget,
                parallel=self.parallel)
        else:
            self._families, self._loose = [], list(range(len(elements)))

        self._coo_rows = np.zeros(self._total_entries, dtype=np.int32)
        self._coo_cols = np.zeros(self._total_entries, dtype=np.int32)
        self._elem_ptr = np.zeros(len(elements), dtype=np.int64)

        ptr = 0

        def _place(pos: int) -> None:
            nonlocal ptr
            global_indices = self._elem_dof_indices[pos]
            n_idx = len(global_indices)
            self._coo_rows[ptr:ptr + n_idx ** 2] = np.repeat(global_indices, n_idx)
            self._coo_cols[ptr:ptr + n_idx ** 2] = np.tile(global_indices, n_idx)
            self._elem_ptr[pos] = ptr
            ptr += n_idx ** 2

        for fam in self._families:
            fam.ptr_start = ptr
            for pos in fam.positions:
                _place(int(pos))
            fam.adopt_states()
        for pos in self._loose:
            _place(pos)

        self._build_csr_map()

        self._topology_built = True
        self._topology_key = self._current_topology_key()
        # La masa cacheada corresponde a la topología anterior.
        self._M_global = None
        self._M_lumping = None

    def _build_csr_map(self) -> None:
        """Estructura CSR de ``K`` y mapa inverso COO → CSR, calculados una vez.

        ``scipy.sparse.coo_matrix(...).tocsr()`` ordena y suma duplicados en
        **cada** ensamblaje (unos 115 ms para 8 000 Hex8, más que el propio
        kernel elástico por lotes). Con el patrón fijo, basta calcular una
        vez qué entradas COO alimentan cada entrada CSR (``_csr_src_ptr``,
        ``_csr_src_idx``: la lista de fuentes de cada posición CSR, en orden
        creciente de índice COO) y reducir con un kernel compilado, serie o
        paralelo según ``parallel``. La suma por posición sigue el mismo
        orden que ``np.bincount``, así que el resultado es idéntico bit a
        bit; la diferencia es que cada posición CSR se calcula de forma
        independiente y se reparte entre hilos. Las filas y columnas COO se
        descartan después: el mapa inverso (4 B por entrada más 8 B por
        entrada CSR) ocupa menos que ellas.
        """
        n = self._total_entries
        ndof = self.ndof
        rows = self._coo_rows
        cols = self._coo_cols
        pattern = sp.csr_matrix(
            (np.ones(n, dtype=np.float64), (rows, cols)), shape=(ndof, ndof)
        )
        pattern.sum_duplicates()
        pattern.sort_indices()
        self._csr_indptr = pattern.indptr.astype(np.int32, copy=False)
        self._csr_indices = pattern.indices.astype(np.int32, copy=False)
        self._nnz = int(self._csr_indices.shape[0])
        csr_keys = (np.repeat(np.arange(ndof, dtype=np.int64), np.diff(self._csr_indptr))
                    * ndof + self._csr_indices)
        coo_keys = rows.astype(np.int64) * ndof + cols
        csr_map = np.searchsorted(csr_keys, coo_keys)
        # Mapa inverso: fuentes COO de cada posición CSR, estables en el
        # orden COO (mismo orden de acumulación que ``np.bincount``).
        order = np.argsort(csr_map, kind="stable")
        counts = np.bincount(csr_map, minlength=self._nnz)
        self._csr_src_ptr = np.zeros(self._nnz + 1, dtype=np.int64)
        np.cumsum(counts, out=self._csr_src_ptr[1:])
        self._csr_src_idx = np.ascontiguousarray(order, dtype=np.int32)
        self._coo_rows = None
        self._coo_cols = None
        # Vector COO reutilizado en cada ensamblaje: todas sus entradas se
        # sobreescriben (bloques completos por familia y por elemento), así
        # que no hace falta ponerlo a cero.
        self._data = np.empty(n, dtype=np.float64)

    def _to_csr(self, data: np.ndarray) -> sp.csr_matrix:
        """Matriz CSR a partir del vector de entradas COO (patrón cacheado)."""
        values = np.empty(self._nnz, dtype=np.float64)
        reduce = coo_to_csr_reduce_parallel if self.parallel else coo_to_csr_reduce
        reduce(np.ascontiguousarray(data, dtype=np.float64),
               self._csr_src_ptr, self._csr_src_idx, values)
        return sp.csr_matrix(
            (values, self._csr_indices, self._csr_indptr),
            shape=(self.ndof, self.ndof),
        )

    def _release_families(self) -> None:
        """Devuelve el estado de las familias a los ``ElementState`` clásicos
        y olvida las familias (antes de reconstruir la topología)."""
        for fam in self._families:
            fam.release()
        self._families = []
        self._loose = []

    @property
    def families(self) -> list[Family]:
        """Familias por lotes construidas con la topología vigente (vacía si
        ``batch=False`` o si aún no se ha ensamblado)."""
        return list(self._families)

    def _current_topology_key(self) -> tuple:
        # ``topology_version`` (ADR 0042) cambia con cada add_element y
        # replace_element: un elemento sustituido no cambia ``len``.
        return (len(self.domain.elements), getattr(self.domain, "topology_version", None),
                self.domain.total_dofs, self.batch, self.parallel)

    def _ensure_topology(self) -> None:
        """Construye la topología COO si falta o si el modelo cambió de
        topología (elementos añadidos o sustituidos con ``Domain.replace_element``,
        renumeración) desde la última vez."""
        if not self._topology_built or self._topology_key != self._current_topology_key():
            self._build_topology()

    def invalidate(self) -> None:
        """Descarta todas las cachés (topología, familias, restricciones, masa).

        Las huellas de topología y de restricciones ya detectan por sí solas
        elementos nuevos o sustituidos (``Domain.replace_element``, ADR 0042) y
        apoyos/MPC añadidos o cambiados; este método es el punto explícito para
        cambios que no dejan huella (densidad de un material, un material o un
        espesor cambiados dentro de un elemento existente, ...). El estado interno de las familias vuelve a los
        elementos, así que no se pierde historia. Retira la base de
        linealización instalada y la invalida (ADR 0048 punto 3)."""
        if self._base is not None:
            self._retire_base("Assembler.invalidate")
        if getattr(self.domain, "output_registry", None) is not None:
            # El modelo cambió (un material, un espesor): el registro del
            # último commit de salida ya no es el del modelo (revisión del
            # diff del paso C-ii, hallazgo 1: 67 % *medido* tras cambiar E).
            self.domain.output_registry = (None, None)
        self._epoch += 1
        self._release_families()
        self.forget_converged_forces()
        # Topología, restricciones, masa y simetría de los elementos (un
        # material cambiado dentro de un elemento puede cambiarla).
        for name, value in self._RESET_CACHES.items():
            setattr(self, name, value() if callable(value) else value)

    def _elements(self) -> list:
        return list(self.domain.elements.values())

    def assemble_system(self):
        """Matriz de rigidez global en la configuración de referencia
        (``u = 0``): ``compute_global_stiffness`` en el camino por elemento y
        el kernel de familia con ``U = 0`` en el camino por lotes. En ambos
        casos el estado *trial* **no se modifica**: es una evaluación
        auxiliar y el trial previo se restaura al salir."""
        self._ensure_topology()

        self.F_global = np.zeros(self.ndof)
        data = self._data

        if self._families:
            U0 = np.zeros(self.ndof)
            F_discard = np.zeros(self.ndof)
            for fam in self._families:
                fam.evaluate(U0, data, F_discard, keep_trial=True)

        elements = self._elements()
        for pos in self._loose:
            K_e = elements[pos].compute_global_stiffness()
            n_idx = len(self._elem_dof_indices[pos])
            p0 = self._elem_ptr[pos]
            data[p0:p0 + n_idx ** 2] = K_e.ravel()

        # CSR: eficiente para solve y para modificar entradas diagonales existentes
        self.K_global = self._to_csr(data)

    def assemble_non_linear_system(self, U_current: np.ndarray, *, linearized: bool = False,
                                   _forces_of: dict | None = None):
        """Construye la matriz tangente global y el vector de fuerzas internas a máxima velocidad.

        Con ``linearized`` es la evaluación de un análisis lineal: cada
        elemento se evalúa con ``linearized_response`` (su linealización en
        ``u = 0`` con la base virgen, el desarrollo de Taylor en la base con
        una capturada; spec ``Quad4TL`` Q4, ADR 0046 punto 10; ADR 0048 punto
        6). **Con una base instalada la evaluación es siempre ésa**, pida o no
        ``linearized`` (ADR 0048 punto 3: toda reevaluación posterior ve el
        modelo linealizado): con la cinemática completa y la ley afín, un
        elemento de cinemática no lineal daría una respuesta de nadie (factor
        23 en una columna corrotacional, *medido* por el teórico en la
        verificación de B-i, hallazgo 3); la alcanzaban
        ``internal_forces_at(U)``, ``build_solve_result(F_int=None)`` y la
        historia. Las familias reciben ``linearized``: las de pequeñas
        deformaciones no cambian (su evaluación es su linealización); una de
        cinemática no lineal (TL) evalúa el kernel de su padre con la base
        virgen o en un análisis lineal, y el desarrollo de Taylor en la base
        con una capturada (``Family.evaluate``; ADR 0046, paso 2).

        ``_forces_of`` (de uso interno: lo pasa la instalación de la base
        virgen) es ``{posición: máximo}``: guarda el máximo de ``|f_e|`` de los
        elementos de esas posiciones, sueltos o en familia (el aviso no
        depende de ``batch``; revisión del arquitecto del plan del paso 2 del
        ADR 0046, hallazgo 8), sin otra evaluación."""
        if self._base is not None and not self._capturing:
            linearized = True
        self._ensure_topology()
        # La evaluación cambia el estado de prueba (ADR 0040, punto 4): las
        # fuerzas del paso confirmado dejan de describirlo, también si la
        # evaluación falla a medias.
        self.forget_converged_forces()
        # Con la base virgen, el registro de prueba vale donde termina esta
        # evaluación; mientras dura, en ningún sitio conocido (paso C-ii).
        base = self._base
        if base is not None:
            base.note_evaluation(None)
        # Evaluación nueva: todavía no revisada (ADR 0041, guarda del commit).
        self._evaluation_revised = False

        F_int_global = np.zeros(self.ndof)
        data = self._data
        U_current = np.asarray(U_current, dtype=np.float64)

        for fam in self._families:
            peaks = None
            if _forces_of is not None and any(int(p) in _forces_of for p in fam.positions):
                peaks = np.zeros(fam.n_elements)
            fam.evaluate(U_current, data, F_int_global, linearized=linearized, force_peak=peaks)
            if peaks is not None:
                for e, pos in enumerate(fam.positions):
                    if int(pos) in _forces_of:
                        _forces_of[int(pos)] = float(peaks[e])

        elements = self._elements()
        for pos in self._loose:
            element = elements[pos]
            global_indices = self._elem_dof_indices[pos]
            u_local = U_current[global_indices]

            try:
                if linearized:
                    K_e, F_int_e = element.linearized_response(u_local)
                else:
                    K_e, F_int_e = element.compute_element_state(u_local)
            except InadmissibleIterateError as exc:
                # La causa de un material no conoce su elemento (ADR 0049
                # punto 11): se ubica aquí, una vez para todos los elementos.
                raise exc.locate(element.id, type(element).__name__)

            F_int_global[global_indices] += F_int_e
            if _forces_of is not None and pos in _forces_of:
                _forces_of[pos] = float(np.max(np.abs(F_int_e), initial=0.0))

            n_idx = len(global_indices)
            p0 = self._elem_ptr[pos]
            data[p0:p0 + n_idx ** 2] = K_e.ravel()

        self._last_evaluation = (U_current.copy(), F_int_global.copy())
        if base is not None:
            base.note_evaluation(U_current)
        return self._to_csr(data), F_int_global

    def internal_forces_at(self, U: np.ndarray, *, linearized: bool = False) -> np.ndarray:
        """Fuerzas internas ``F_int(U)`` con el estado interno vigente (ADR 0040).

        Si ``U`` es, bit a bit, el estado que acaba de confirmarse
        (``commit_all_states``) y nada lo ha cambiado después, devuelve la
        ``F_int`` de la evaluación que se confirmó, sin ensamblar: es la que
        aceptó el criterio de convergencia (con daño, idéntica a la de un
        reensamblaje; con *return mapping*, igual salvo el redondeo). Si no,
        ensambla en ``U``, lo que deja el estado de prueba en ``U`` (lo
        necesita, p. ej., el análisis lineal, que no confirma estado), con
        ``linearized_response`` si ``linearized`` (el análisis lineal) o si
        hay una base de linealización instalada (ADR 0048 punto 3).

        Devuelve un arreglo de sólo lectura en el primer caso.
        """
        U = np.asarray(U, dtype=np.float64)
        self._ensure_topology()     # un elemento añadido olvida el registro
        record = self._converged_forces
        if record is not None and record[0].shape == U.shape and np.array_equal(record[0], U):
            F_int = record[1].view()
            F_int.flags.writeable = False
            return F_int
        if linearized:
            return self.assemble_non_linear_system(U, linearized=True)[1]
        return self.assemble_non_linear_system(U)[1]

    # ------------------------------------------------------------------
    # Sistema con cargas: presión seguidora (ADR 0047, punto 3)
    # ------------------------------------------------------------------

    def assemble_loaded_system(self, U_current: np.ndarray, terms) -> LoadedSystem:
        """Tangente, fuerzas internas y cargas evaluadas en ``U_current``.

        ``terms`` es una secuencia de ``(carga, coeficiente)``. Devuelve
        :class:`LoadedSystem` ``(K, F_int, forces)`` con ``K = K_T + Σ cᵢ·K_L,i(U)``
        y ``forces[i]`` la carga ``i`` en ``U`` sin su coeficiente: la misma
        carga si no tiene presión seguidora; si la tiene (``FollowerLoad``),
        su parte fija más ``f(U)``, con las cargas equivalentes de la parte
        fija. Sin presión seguidora entre los términos, ``K`` y ``F_int`` son
        los de :meth:`assemble_non_linear_system`, bit a bit.

        ``K_L`` se suma sobre el patrón CSR en caché (cada cara cae en el
        bloque de su elemento: sin patrón nuevo ni análisis simbólico nuevo;
        ADR 0040), una sola vez por evaluación con la presión combinada
        ``Σ cᵢ·pᵢ`` (``K_L`` es lineal en ``p``; revisión del plan del paso 2,
        P5); ``f`` se evalúa por término. La evaluación no se guarda en caché
        por ``U`` (M7). Con una base de linealización instalada, una presión
        seguidora es error: los análisis de rigidez fija usan la carga
        linealizada en su base (ADR 0047, punto 7; N9)."""
        terms = tuple(terms)
        followers = [(i, F, float(c)) for i, (F, c) in enumerate(terms) if is_follower_load(F)]
        if followers and self._base is not None and not self._capturing:
            raise ValueError(
                "assemble_loaded_system: una presión seguidora no se ensambla con una base de "
                "linealización instalada (ADR 0047, punto 7): un análisis de rigidez fija usa "
                "la carga linealizada en su base.")
        K, F_int = self.assemble_non_linear_system(U_current)
        if not followers:
            return LoadedSystem(K, F_int, tuple(F for F, _ in terms))
        from solidum.math.follower_pressure import (
            check_follower_ndof,
            evaluate_follower_pressure,
            follower_dof_maps,
        )
        U = np.asarray(U_current, dtype=np.float64)
        for _, F, _ in followers:
            check_follower_ndof(F, U.size)
        forces = [F for F, _ in terms]
        domain = self.domain
        if len(followers) == 1:
            i, F, c = followers[0]
            layout = F.follower.layout
            maps = follower_dof_maps(layout, domain)
            if c != 0.0:
                f, blocks = evaluate_follower_pressure(F.follower, U, maps, stiffness=True)
                self._add_load_stiffness(K, layout, blocks, c)
            else:
                f = evaluate_follower_pressure(F.follower, U, maps)
            forces[i] = LoadVector(F.fixed.view(np.ndarray) + f, F.fixed.equivalent_loads)
        else:
            combined = None
            for i, F, c in followers:
                maps = follower_dof_maps(F.follower.layout, domain)
                f = evaluate_follower_pressure(F.follower, U, maps)
                forces[i] = LoadVector(F.fixed.view(np.ndarray) + f, F.fixed.equivalent_loads)
                combined = (F.follower.scaled(c) if combined is None
                            else combined.plus(F.follower, c))
            if not combined.is_zero():
                layout = combined.layout
                _, blocks = evaluate_follower_pressure(
                    combined, U, follower_dof_maps(layout, domain), stiffness=True)
                self._add_load_stiffness(K, layout, blocks, 1.0)
        return LoadedSystem(K, F_int, tuple(forces))

    def _add_load_stiffness(self, K, layout, blocks, coefficient: float) -> None:
        """Suma ``coeficiente·K_L`` de los bloques ``[(j, gdl, K_g)]`` del grupo
        ``j`` de ``layout`` en ``K.data`` (matriz recién creada por
        :meth:`_to_csr`, que nadie más posee)."""
        positions = self._follower_block_positions(layout)
        for j, _, K_g in blocks:
            values = K_g.reshape(-1)
            if coefficient != 1.0:
                values = coefficient * values
            np.add.at(K.data, positions[j], values)

    def _follower_block_positions(self, layout) -> tuple:
        """Posición en ``K.data`` de cada entrada de los bloques de cada grupo
        de ``layout`` (orden ``[cara, a, b]``), en caché por disposición y
        clave de topología. Comprueba que cada cara siga en el modelo tal como
        se construyó la carga y que cada par (fila, columna) esté en el patrón
        (revisión del plan del paso 2, P6): ``searchsorted`` daría una posición
        ajena sin avisar."""
        from solidum.math.follower_pressure import follower_dof_maps
        key = self._topology_key
        hit = self._follower_positions.get(layout)
        if hit is not None and hit[0] == key:
            return hit[1]
        maps = follower_dof_maps(layout, self.domain)
        ndof = self.ndof
        row_of = np.repeat(np.arange(ndof, dtype=np.int64), np.diff(self._csr_indptr))
        csr_keys = row_of * ndof + self._csr_indices
        nnz = csr_keys.size
        positions = []
        for dofs in maps:
            flat = dofs.reshape(dofs.shape[0], -1).astype(np.int64)
            m = flat.shape[1]
            rows = np.repeat(flat, m, axis=1).reshape(-1)
            cols = np.tile(flat, (1, m)).reshape(-1)
            wanted = rows * ndof + cols
            pos = np.searchsorted(csr_keys, wanted)
            if pos.size and (pos.max() >= nnz or np.any(csr_keys[pos] != wanted)):
                raise ValueError(
                    "Presión seguidora: carga construida para otro estado del modelo (un par de "
                    "grados de libertad de una cara cargada no está en el patrón de la "
                    "rigidez); construya la carga de nuevo con el modelo actual.")
            pos.setflags(write=False)
            positions.append(pos)
        positions = tuple(positions)
        self._follower_positions[layout] = (key, positions)
        return positions

    # ------------------------------------------------------------------
    # Simetría de la tangente (ADR 0047, punto 5)
    # ------------------------------------------------------------------

    def tangent_asymmetry(self, terms=(), g_start=None) -> str | None:
        """Causa de que la tangente reducida no sea simétrica, o ``None``:
        primero los elementos y materiales (``PRESERVES_SYMMETRY``,
        ``IS_SYMMETRIC``), en caché por clave de topología; después los
        términos de carga con presión seguidora (:meth:`load_asymmetry`). Es
        el proveedor del corrector y del monitor de estabilidad: sin presión
        seguidora cuesta una consulta de diccionario (revisión del plan del
        paso 2, P3)."""
        key = self._current_topology_key()
        if self._element_symmetry is None or self._element_symmetry[0] != key:
            from solidum.math.solvers._shared import asymmetric_component
            name = asymmetric_component(self.domain)
            self._element_symmetry = (
                key, None if name is None else f"la tangente de {name} no es simétrica")
        if self._element_symmetry[1] is not None:
            return self._element_symmetry[1]
        return self.load_asymmetry(terms, g_start)

    def tangent_symmetry(self, terms=(), g_start=None) -> bool:
        """``True`` si la tangente reducida es simétrica (:meth:`tangent_asymmetry`)."""
        return self.tangent_asymmetry(terms, g_start) is None

    def load_asymmetry(self, terms, g_start=None) -> str | None:
        """Causa de que los términos de carga ``terms`` (``(carga,
        coeficiente)``) hagan no simétrica la tangente reducida, o ``None``.
        Sólo cuentan los que tienen presión seguidora, con el criterio
        estructural de la spec ``Quad4TL`` §12 aplicado a cada término (su
        veredicto no depende del coeficiente) con las restricciones vigentes
        y los valores impuestos de partida ``g_start``. En caché por presión
        (objeto inmutable, referencia débil), restricciones, ``g₀`` y
        topología: nunca el ``id()`` de un objeto efímero (N5). La topología
        es defensiva: hoy la cubre el objeto ``ConstraintSet``, que cambia con
        los apoyos y el número de grados de libertad (una mutación que la
        quite no cambia ningún veredicto, revisión del diff del paso 2a)."""
        pressures = [F.follower for F, _ in terms if is_follower_load(F)]
        if not pressures:
            return None
        from solidum.math.follower_pressure import follower_term_asymmetry
        cs = self.constraint_set
        topology = self._current_topology_key()
        # Los bytes, no su hash: una colisión daría un veredicto equivocado.
        g_key = None if g_start is None else np.asarray(g_start, dtype=float).tobytes()
        for pressure in pressures:
            hit = self._load_symmetry.get(pressure)
            if hit is not None and hit[0] is cs and hit[1] == g_key and hit[2] == topology:
                cause = hit[3]
            else:
                cause = follower_term_asymmetry(pressure, self.domain, cs, g_start)
                self._load_symmetry[pressure] = (cs, g_key, topology, cause)
            if cause is not None:
                return cause
        return None

    def forget_converged_forces(self) -> None:
        """Olvida las fuerzas del paso confirmado (ADR 0040, punto 4).

        Punto único de invalidación, público: lo llama todo lo que pueda
        cambiar ``F_int`` sin cambiar ``U``. En el ensamblador, el intento de
        paso nuevo, el pseudo-tiempo, la topología, ``invalidate`` y toda
        evaluación. Fuera de él —un solver o un módulo de usuario que
        actualice un campo acoplado (la temperatura de un esquema
        termomecánico escalonado), active o elimine elementos o cambie el
        contacto tras el commit— debe llamarlo también; si no, la historia y
        las reacciones tomarían la ``F_int`` anterior con la misma ``U``."""
        self._converged_forces = None
        self._last_evaluation = None

    # ------------------------------------------------------------------
    # Imposición de Dirichlet por eliminación directa (ADR 0004 fase 1).
    # ------------------------------------------------------------------

    def _constraint_fingerprint(self) -> int:
        """Huella de las restricciones declaradas en el dominio (Dirichlet y
        MPC). O(n_restricciones) por llamada; despreciable frente a un
        ensamblaje y evita servir un ``ConstraintSet`` obsoleto."""
        dirichlet = tuple(
            (nid, dof, float(val))
            for nid, node in self.domain.nodes.items()
            for dof, val in node.boundary_conditions.items()
        )
        linear = tuple(
            (tuple(spec['slave']), tuple(tuple(m) for m in spec['masters']),
             tuple(float(c) for c in spec['coefficients']), float(spec.get('g', 0.0)))
            for spec in getattr(self.domain, 'linear_constraints', [])
        )
        return hash((dirichlet, linear, self.domain.total_dofs))

    def imposed_values(self) -> np.ndarray:
        """Valores impuestos del modelo: el término independiente ``g`` de
        ``u = T·u_libre + g`` (ADR 0004), desplazamientos prescritos y términos
        independientes de las restricciones lineales. Es la escala de
        desplazamiento con que se calibra el criterio de convergencia cuando no
        hay fuerzas (ADR 0007, enmienda del 2026-11-27)."""
        return self.constraint_set.build(self.ndof)[1]

    @property
    def constraint_set(self) -> ConstraintSet:
        """ConstraintSet derivado de ``Node.boundary_conditions`` y de las
        restricciones lineales del dominio. Se reconstruye automáticamente si
        cambian (huella), así que añadir un apoyo tras el primer ``solve``
        surte efecto en el siguiente."""
        fp = self._constraint_fingerprint()
        if self._constraint_set is None or fp != self._constraint_fp:
            self._constraint_set = self._build_constraint_set()
            self._constraint_fp = fp
        return self._constraint_set

    def _build_constraint_set(self) -> ConstraintSet:
        """``ConstraintSet`` con los apoyos y las restricciones lineales del
        dominio, ya cerrado (cierre transitivo de las cadenas maestro-esclavo).

        El ``ConstraintSet`` trabaja con números de ecuación globales; sus
        errores se traducen aquí a pares (nodo, dof) del esclavo y de los
        maestros, con la corrección probable cuando se conoce (un esclavo que
        tiene además un apoyo: quitar el apoyo del esclavo). Un ciclo de las
        cadenas maestro-esclavo se nombra por sus pares (nodo, dof), también
        cuando tiene tres o más esclavos y el cierre sólo dice que no
        converge."""
        self._ensure_topology()
        cs = ConstraintSet()
        for node in self.domain.nodes.values():
            for dof_name, value in node.boundary_conditions.items():
                cs.add_dirichlet(node.dofs[dof_name], value)
        for spec in getattr(self.domain, "linear_constraints", []):
            slave_node_id, slave_dof_name = spec["slave"]
            slave_node = self.domain.get_node(slave_node_id)
            if slave_node is None or slave_dof_name not in slave_node.dofs:
                raise ValueError(
                    f"Restricción lineal: nodo {slave_node_id} o DOF "
                    f"'{slave_dof_name}' inexistente."
                )
            slave = slave_node.dofs[slave_dof_name]
            masters: list[int] = []
            for nid, dn in spec["masters"]:
                node = self.domain.get_node(nid)
                if node is None or dn not in node.dofs:
                    raise ValueError(
                        f"Restricción lineal: nodo maestro {nid} o DOF "
                        f"'{dn}' inexistente."
                    )
                masters.append(node.dofs[dn])
            try:
                cs.add_linear(slave, masters, spec["coefficients"], spec.get("g", 0.0))
            except ValueError as exc:
                raise ValueError(self._linear_constraint_error(spec, exc)) from exc
        try:
            cs.build(self.domain.total_dofs)
        except ValueError as exc:
            cycles = _constraint_cycles({
                tuple(spec["slave"]): [tuple(m) for m in spec["masters"]]
                for spec in getattr(self.domain, "linear_constraints", [])
            })
            if cycles:
                raise ValueError(
                    "Restricciones lineales cíclicas: "
                    + "; ".join(" ← ".join(f"(nodo {n}, '{d}')" for n, d in cycle)
                                for cycle in cycles)
                    + ". Cada esclavo acaba dependiendo de sí mismo, y las cadenas "
                    "maestro-esclavo deben terminar en grados de libertad libres "
                    "o prescritos."
                ) from exc
            raise ValueError(
                "Restricciones lineales incoherentes: "
                + self._with_dof_labels(str(exc))
            ) from exc
        return cs

    def _dof_labels(self) -> dict[int, str]:
        """Número de ecuación → ``"(nodo N, 'dof')"``. Sólo para mensajes de
        error: se construye cuando hace falta."""
        return {
            index: f"(nodo {node.id}, '{dof}')"
            for node in self.domain.nodes.values()
            for dof, index in node.dofs.items()
        }

    def _with_dof_labels(self, message: str) -> str:
        """Añade el par (nodo, dof) a cada ``DOF <n>`` de ``message``."""
        labels = self._dof_labels()
        return re.sub(
            r"\bDOF (\d+)",
            lambda m: f"DOF {m.group(1)} {labels.get(int(m.group(1)), '')}".rstrip(),
            message,
        )

    def _linear_constraint_error(self, spec: dict, exc: ValueError) -> str:
        """Mensaje de un ``ValueError`` de ``ConstraintSet.add_linear`` en
        términos de (nodo, dof)."""
        slave_id, slave_dof = spec["slave"]
        slave_node = self.domain.get_node(slave_id)
        head = (
            f"Restricción lineal con esclavo (nodo {slave_id}, '{slave_dof}') y "
            f"maestros [{', '.join(f'(nodo {n}, {d!r})' for n, d in spec['masters'])}]: "
        )
        if (slave_id, slave_dof) in [tuple(m) for m in spec["masters"]]:
            body = "el esclavo figura entre sus propios maestros."
        elif slave_dof in slave_node.boundary_conditions:
            body = (
                f"el esclavo tiene además un apoyo ({slave_dof} = "
                f"{slave_node.boundary_conditions[slave_dof]}), y un grado de libertad "
                f"no puede ser esclavo de dos restricciones (eliminación directa, "
                f"ADR 0004). Quita el apoyo del esclavo: si sus maestros están "
                f"prescritos, la restricción le transmite su valor (u_s = g + Σ α·u_m)."
            )
        elif sum(1 for other in self.domain.linear_constraints
                 if tuple(other["slave"]) == (slave_id, slave_dof)) > 1:
            body = (
                "el esclavo está declarado en otra restricción lineal distinta; un "
                "grado de libertad sólo puede ser esclavo de una restricción."
            )
        else:
            body = "restricción no admitida."
        return f"{head}{body} Detalle: {self._with_dof_labels(str(exc))}"

    def reduce(
        self,
        K: sp.spmatrix,
        F: np.ndarray,
        U_current: np.ndarray | None = None,
        load_factor: float = 1.0,
        g_start: np.ndarray | None = None,
    ):
        """Reduce ``K, F`` a la subred de DOFs libres (eliminación directa).

        Modelo afín ``u = T·u_libre + g`` con ``T`` sparse de shape
        ``(ndof, n_libre)`` que selecciona DOFs libres y, en filas esclavas,
        lleva los coeficientes ``α_si`` de las restricciones lineales. ``g``
        es no nulo solo en filas esclavas con término independiente.

        Para sistemas incrementales (Newton, corrector arc-length) se
        interpreta el resultado como ``δu = T·δu_libre + g_inc`` con
        ``g_inc = T·U_current[free] + load_factor·g_indep − U_current``,
        que en DOFs libres se anula y en DOFs esclavos representa la
        corrección necesaria para satisfacer la restricción.

        En una etapa de carga (ADR 0026) los valores impuestos crecen de los
        de partida ``g_start`` a los del modelo, ``g(λ) = g_start + λ·(g_indep −
        g_start)``: ``g_start`` sustituye a cero en la fórmula anterior, y sin
        ``U_current`` (dirección tangente ``∂U/∂λ``) la parte impuesta es
        ``load_factor·(g_indep − g_start)``.

        Las restricciones se leen en cada llamada (``constraint_set``, con
        su huella): un cambio entre dos iteraciones surte efecto en la
        siguiente reducción. ``K_red`` sale de :func:`reduce_matrix`, que con
        sólo apoyos extrae la submatriz de los DOF libres (ADR 0040).

        Returns
        -------
        K_red, F_red, T, g
            ``K_red = TᵀKT`` (CSR), ``F_red = Tᵀ(F − K·g)``, el operador ``T``
            y el vector ``g``. La reconstrucción se hace con :meth:`expand`.
        """
        cs = self.constraint_set
        T, g_indep = cs.build(self.ndof)

        if g_start is None:
            g_target = load_factor * g_indep
        else:
            g_target = g_start + load_factor * (g_indep - g_start)
        if U_current is None:
            g = g_target if g_start is None else load_factor * (g_indep - g_start)
        else:
            free_dofs = cs.free_dofs(self.ndof)
            u_free = U_current[free_dofs]
            g = T @ u_free + g_target - U_current

        K_red = reduce_matrix(K, T)
        F_red = T.T @ (F - K @ g)
        return K_red, F_red, T, g

    def expand(
        self,
        u_red: np.ndarray,
        T: sp.spmatrix,
        g: np.ndarray,
    ) -> np.ndarray:
        """Reconstruye ``u`` completo: ``u = T·u_red + g``."""
        return T @ u_red + g

    # ------------------------------------------------------------------
    # Matriz de masa global (ADR 0009)
    # ------------------------------------------------------------------

    def assemble_mass_matrix(self, lumping: str = "consistent") -> sp.csr_matrix:
        """Ensambla la matriz de masa global ``M`` (ADR 0009).

        Reutiliza la topología cacheada por ``_build_topology`` (posición de
        cada elemento en el vector de entradas y mapa COO → CSR) — ``M`` y
        ``K`` comparten el mismo patrón de sparsity porque se ensamblan sobre
        los mismos pares de DOFs elemento a elemento. El coste de ensamblaje
        de ``M`` es comparable al de ``K`` por elemento.

        La masa lineal es constante en el tiempo y se cachea por análisis:
        llamadas sucesivas con el mismo ``lumping`` y las mismas masas de
        nudo devuelven el resultado previo sin recomputar.

        Las **masas de nudo** del dominio (``Domain.add_nodal_mass``,
        ADR 0024) se suman a la entrada diagonal de su grado de libertad,
        igual con los dos esquemas: una masa puntual es la misma en ambos.

        Pre-validación agregada (espíritu de ADR 0008 y del YAML parser):

        - Materiales que no declaran ``density`` se acumulan y reportan
          juntos con ``ValueError``.
        - Elementos cuya subclase no override ``compute_mass_matrix`` (la
          base lanza ``NotImplementedError``) se reportan en la misma
          excepción.
        - Masas de nudo en un grado de libertad que el nodo no tiene, en la
          misma excepción.

        Parameters
        ----------
        lumping : {"consistent"}, default "consistent"
            Estrategia de discretización de la inercia. Se propaga literal
            a cada elemento; cada subclase valida los valores que admite.

        Returns
        -------
        scipy.sparse.csr_matrix, shape (ndof, ndof)
            Matriz de masa global, simétrica, positiva (semi)definida.

        Raises
        ------
        ValueError
            Si algún material no declara ``density`` o algún elemento no
            implementa ``compute_mass_matrix``. El mensaje agrupa ambos
            tipos de problema.
        """
        self._ensure_topology()

        nodal_masses = getattr(self.domain, "nodal_masses", None) or {}
        nodal_key = tuple(sorted(nodal_masses.items()))
        if (self._M_global is not None and self._M_lumping == lumping
                and self._M_nodal_key == nodal_key):
            return self._M_global

        problem = self.mass_problem()
        if problem is not None:
            raise InvalidParameterError(problem)
        nodal_dofs, nodal_values, _missing = self._nodal_mass_entries(nodal_masses)

        data = self._data
        for i, element in enumerate(self.domain.elements.values()):
            M_e = element.compute_mass_matrix(lumping=lumping)
            n_idx = len(self._elem_dof_indices[i])
            p0 = self._elem_ptr[i]
            data[p0:p0 + n_idx ** 2] = M_e.ravel()

        M = self._to_csr(data)
        if nodal_dofs.size:
            M = self._add_to_diagonal(M, nodal_dofs, nodal_values)
        self._M_global = M
        self._M_lumping = lumping
        self._M_nodal_key = nodal_key
        return self._M_global

    def mass_problem(self) -> str | None:
        """Lo que impide ensamblar la masa (o la capacidad térmica), sin
        ensamblar nada (revisión del plan del paso 4 del ADR 0049, K3):
        materiales sin ``density``, elementos sin ``compute_mass_matrix`` y
        masas de nudo en un grado de libertad que el nodo no tiene, en un
        solo texto; o el de un material que explica su propio requisito (la
        capacidad de uno térmico). ``None`` si no hay. Lo comparten
        :meth:`assemble_mass_matrix` y la lectura del YAML (fase vi)."""
        missing_density: list[str] = []
        missing_method: list[str] = []
        for element in self.domain.elements.values():
            # Todos los materiales del elemento (ADR 0021 §4): un marco con
            # sección por fibras tiene uno por fibra.
            mats = element.materials()
            if not mats:
                missing_density.append("<sin material>")
            for mat in mats:
                # Un material que sabe explicar su propio requisito lo hace
                # él mismo, y comprueba todo lo que le hace falta (ρ y c en
                # uno térmico, también con ρ declarada; ADR 0049, paso 4b).
                # El mensaje genérico de abajo está escrito para el dominio
                # mecánico —donde `density = 0.0` es legítimo en un material
                # sin masa por diseño (penalty, restricción)— y ese consejo es
                # FÍSICAMENTE INCORRECTO en otras familias: en un material
                # térmico produciría `ρc = 0`, capacidad calorífica nula, que
                # hace singular la matriz de capacidad y deja el transitorio
                # irresoluble. Delegar preserva el diagnóstico accionable de
                # cada familia sin que el ensamblador tenga que conocerlas
                # (Reglas.md §1: el coste del componente N+1).
                explicar = getattr(mat, "capacity_problem", None)
                if callable(explicar):
                    problem = explicar(consumer="el ensamblaje de la matriz de capacidad")
                    if problem is not None:
                        return problem
                    continue
                if getattr(mat, "density", None) is not None:
                    continue
                missing_density.append(type(mat).__name__)
            if type(element).compute_mass_matrix is Element.compute_mass_matrix:
                missing_method.append(type(element).__name__)

        nodal_masses = getattr(self.domain, "nodal_masses", None) or {}
        _dofs, _values, missing_nodal = self._nodal_mass_entries(nodal_masses)
        parts = []
        if missing_density:
            parts.append(
                "- Materiales sin `density` declarada (ADR 0008): "
                f"{sorted(set(missing_density))}. Añade el atributo "
                "`density` (kg/m³ en las unidades del problema) en cada "
                "uno; usa 0.0 explícitamente si el material es sin masa "
                "por diseño (penalty, restricción)."
            )
        if missing_method:
            parts.append(
                "- Elementos sin `compute_mass_matrix` implementado "
                f"(ADR 0009): {sorted(set(missing_method))}. La subclase "
                "debe sobreescribir el método para participar en análisis "
                "modal o dinámico."
            )
        if missing_nodal:
            parts.append(
                "- Masas de nudo (ADR 0024) en grados de libertad que el "
                "nodo no tiene: " + "; ".join(missing_nodal) + "."
            )
        if not parts:
            return None
        return "\n".join(["assemble_mass_matrix: el cálculo no puede completarse."] + parts)

    def _nodal_mass_entries(self, nodal_masses: dict):
        """Masas de nudo como (números de ecuación, valores) y la lista de
        las que piden un grado de libertad que el nodo no tiene (ADR 0024)."""
        dofs, values, missing = [], [], []
        for (node_id, dof), value in sorted(nodal_masses.items()):
            node = self.domain.get_node(node_id)
            if node is None:
                missing.append(f"nodo {node_id} (ya no existe en el modelo)")
            elif dof not in node.dofs:
                missing.append(
                    f"(nodo {node_id}, '{dof}'): el nodo sólo tiene {sorted(node.dofs)}"
                )
            else:
                dofs.append(node.dofs[dof])
                values.append(value)
        return (np.asarray(dofs, dtype=np.int64), np.asarray(values, dtype=float),
                missing)

    @staticmethod
    def _add_to_diagonal(M: sp.csr_matrix, dofs: np.ndarray,
                         values: np.ndarray) -> sp.csr_matrix:
        """Suma ``values`` a las entradas diagonales ``(dofs, dofs)`` de ``M``.

        Sobre el patrón existente (índices ordenados por fila, como los deja
        ``_to_csr``), para que ``M`` conserve el patrón de ``K``. Un grado de
        libertad sin entrada diagonal en el patrón —un DOF que ningún
        elemento toca— se añade con una suma dispersa."""
        indptr, indices, data = M.indptr, M.indices, M.data
        outside = []
        for dof, value in zip(dofs, values):
            lo, hi = indptr[dof], indptr[dof + 1]
            k = lo + int(np.searchsorted(indices[lo:hi], dof))
            if k < hi and indices[k] == dof:
                data[k] += value
            else:
                outside.append((dof, value))
        if outside:
            rows = np.array([d for d, _ in outside], dtype=np.int64)
            vals = np.array([v for _, v in outside], dtype=float)
            M = (M + sp.csr_matrix((vals, (rows, rows)), shape=M.shape)).tocsr()
        return M

    def rigid_basis(self):
        """Modos de cuerpo rígido del dominio en el espacio completo, con qué
        es cada columna (:class:`~solidum.math.linalg.nullspace.RigidBasis`).
        Cacheado mientras no cambie la topología."""
        from solidum.math.linalg.nullspace import rigid_body_basis

        self._ensure_topology()
        if self._rigid_basis is None or self._rigid_basis_key != self._topology_key:
            self._rigid_basis = rigid_body_basis(self.domain)
            self._rigid_basis_key = self._topology_key
        return self._rigid_basis

    def near_nullspace(self) -> np.ndarray:
        """Modos de cuerpo rígido restringidos a los DOF libres (ADR 0018).

        Casi-núcleo del sistema reducido ``K_red = TᵀKT`` para el
        precondicionador AMG del backend iterativo. Se derivan de
        coordenadas y nombres de DOF (:func:`rigid_body_modes`) y se
        restringen a los DOF libres en el orden de las columnas de ``T``:
        con restricciones afines el valor en un esclavo lo reconstruye
        ``T`` a partir de sus maestros, así que basta la restricción.

        Se calcula sólo si alguien lo pide —los solvers lo pasan como
        proveedor perezoso en ``StiffnessProperties.near_nullspace`` y sólo
        AMG lo invoca— y se cachea mientras no cambien la topología ni las
        restricciones.
        """
        self._ensure_topology()
        cs = self.constraint_set
        key = (self._topology_key, self._constraint_fp)
        if self._near_nullspace is None or self._near_nullspace_key != key:
            B = self.rigid_basis().B
            free = cs.free_dofs(self.ndof)
            self._near_nullspace = np.ascontiguousarray(B[free])
            self._near_nullspace_key = key
        return self._near_nullspace

    def reduce_pair(
        self,
        K: sp.spmatrix,
        M: sp.spmatrix,
    ) -> tuple[sp.spmatrix, sp.spmatrix, sp.spmatrix]:
        """Reduce simultáneamente ``K`` y ``M`` por eliminación directa.

        Variante de :meth:`reduce` para el problema generalizado modal
        ``K·φ = ω²·M·φ`` (ADR 0009 §5). Los términos ``g_indep`` de
        restricciones lineales no homogéneas no aplican: los modos son
        solución del problema homogéneo asociado, así que el operador ``T``
        de selección/coeficientes basta para mapear DOFs libres a globales.

        Returns
        -------
        K_red, M_red, T
            Matrices reducidas ``K_red = TᵀKT`` y ``M_red = TᵀMT``, junto al
            operador ``T``. La expansión de modos al espacio completo se
            obtiene como ``φ = T·φ_red`` (en DOFs prescritos el modo es 0).
        """
        cs = self.constraint_set
        T, _g_indep = cs.build(self.ndof)
        K_red = reduce_matrix(K, T)
        M_red = reduce_matrix(M, T)
        return K_red, M_red, T

    def commit_all_states(self):
        """Confirma las variables internas de todos los elementos tras la
        convergencia del paso: copia trial → committed por familia (una
        asignación de arreglo) y ``commit_state`` en los elementos del
        camino por elemento.

        Marca el dominio con ``committed_history``: su estado interno ya no es
        el inicial, y una corrida que empiece en ``U = 0`` sin continuar la
        anterior lo avisa si ese estado no está en equilibrio (ADR 0026).

        Pseudo-tiempo (ADR 0034): si el modelo tiene materiales que lo usan
        y se confirma un intento de paso abierto con ``prepare_all_steps``
        sin que el solver haya declarado su incremento, lanza ``ValueError``
        (el solver no admite IMPL-EX). Al confirmar, el incremento del paso
        pasa a ser la referencia ``Δτ_n`` del siguiente y los materiales
        vuelven a «fuera de un paso».

        Con una base de linealización instalada es un error de programación
        (ADR 0048 punto 3): un análisis de rigidez fija no confirma variables
        internas, y uno no lineal retira la base al empezar."""
        if self._base is not None:
            raise RuntimeError(
                f"Assembler.commit_all_states con la base de linealización de "
                f"{self._base.source} instalada: un análisis de rigidez fija no confirma "
                f"variables internas, y un análisis que las confirma debe retirar la base al "
                f"empezar (solidum.math.solvers.linearization.start_analysis; ADR 0048).")
        pt_materials = self._pseudo_time_materials()
        if pt_materials and self._step_attempt_open and self._pseudo_time_increment is None:
            names = sorted({type(m).__name__ for m in pt_materials})
            raise ValueError(
                f"El modelo tiene materiales integrados con IMPL-EX ({', '.join(names)}) "
                f"y el solver no declaró el incremento de su pseudo-tiempo "
                f"(Assembler.set_pseudo_time_increment o prepare_all_steps(..., "
                f"pseudo_time_increment=Δτ); ADR 0034). Use un solver incremental que "
                f"lo declare (NonlinearSolver, ArcLengthSolver y sus variantes, "
                f"NewtonNewmarkSolver, NewtonHHTSolver, CentralDifferenceSolver) o integre "
                f"el material de forma implícita (integration='implicit').")
        revisers = self._hook_elements("revise_step")
        if revisers and self._step_attempt_open and not self._evaluation_revised:
            names = sorted({type(e).__name__ for e in revisers})
            raise ValueError(
                f"El modelo tiene elementos que revisan el paso convergido antes de "
                f"confirmarlo ({', '.join(names)}; ADR 0041) y el solver confirmó un paso "
                f"sin esa revisión: sus decisiones discretas (p. ej. activar una grieta) "
                f"llegarían un paso tarde o nunca. Use un solver incremental cuyo corrector "
                f"revise el paso (NonlinearSolver, ArcLengthSolver y sus variantes, "
                f"NewtonNewmarkSolver, NewtonHHTSolver) o, si escribe un solver, dé a su "
                f"problema de paso el método revise(x) → assembler.revise_all_steps(U).")
        self._commit_states()
        self._epoch += 1
        # La última evaluación es la del estado que se confirma (ADR 0040,
        # punto 4); sin evaluación desde el commit anterior, no hay registro.
        self._converged_forces, self._last_evaluation = self._last_evaluation, None
        if self._pseudo_time_increment is not None:
            self._pseudo_time_last_increment = self._pseudo_time_increment
        self._pseudo_time_increment = None
        self._step_attempt_open = False
        if pt_materials:
            self._push_pseudo_time_ratio(pt_materials, None)

    # ------------------------------------------------------------------
    # Base de linealización de los análisis de rigidez fija (ADR 0048)
    # ------------------------------------------------------------------

    @property
    def linearization_base(self):
        """Base de linealización instalada (``LinearizationBase``) o ``None``."""
        return self._base

    def validity_key(self) -> tuple:
        """Clave de validez de una base (ADR 0048 punto 2): la época del
        estado interno (sube con cada ``commit_all_states`` e ``invalidate``,
        no con el commit de salida del estático lineal) y la topología."""
        return (self._epoch, *self._current_topology_key())

    def base_is_current(self, base) -> bool:
        """¿Es ``base`` la base instalada y sigue describiendo el modelo? La
        única pregunta de vigencia (ADR 0048 punto 3; revisión del diff del
        paso A, hallazgo 1): primero pone al día la topología, que retira la
        base si el modelo cambió (un elemento añadido o sustituido), y compara
        siempre la clave."""
        if base is None:
            return False
        self._ensure_topology()
        return self._base is base and base.key == self.validity_key()

    def begin_analysis(self, base, by: str = "") -> None:
        """Punto único donde se retira la base instalada (ADR 0048 punto 3):
        al empezar cualquier análisis cuya base sea otra (``None`` en uno que
        no es de rigidez fija). ``by`` nombra el análisis, para el error de
        quien reevalúe un resultado de la base retirada."""
        if self._base is not None and self._base is not base:
            self._retire_base(by or "otro análisis")

    def _retire_base(self, by: str) -> None:
        """Quita la base del modelo: las familias vuelven a su ley y los
        elementos pierden su vista. Libera ``K_b`` y ``F_int(u_b)`` (revisión
        del diff del paso A, hallazgo 7): una base retirada no vuelve a
        calcular nada (la virgen se instala de nuevo; la capturada da error), y
        los resultados que la conservan no retienen la matriz."""
        base, self._base = self._base, None
        base.retired_by = by
        base.K = base.F_int = None
        for fam in self._families:
            fam.remove_linearization()
        for elem in self.domain.elements.values():
            if elem._linearization is not None:
                elem._linearization = None
        # Cambia F_int(U) sin cambiar U (ADR 0040, punto 4).
        self.forget_converged_forces()

    def install_virgin_base(self, source: str):
        """Instala (o reutiliza, si sigue vigente) la base virgen en ``u = 0``
        y la devuelve (ADR 0048 puntos 2, 3 y 5).

        Cada punto cuya ley no es elástica lineal responde desde aquí con su
        linealización en el estado virgen: las familias con la ley afín de su
        material, ``σ = σ₀ + D₀·ε`` (:func:`~solidum.core.material.virgin_response`;
        la deformación de un sólido en ``u = 0`` es nula), y los elementos del
        camino por elemento con la respuesta de cada punto capturada en su
        evaluación en ``u = 0`` con el estado confirmado (un cable pretensado
        tiene deformación en ``u = 0``; consulta del teórico del 2026-12-14).
        La misma pasada da ``K_b`` y ``F_int(0)``. Los elementos de cinemática
        no lineal reciben una vista aunque su ley sea elástica: su cinemática
        confirmada pasa a ser la linealizada (``Element.linearized_kinematics``).
        Toda familia y todo elemento mecánico reciben la base, también con una
        ley elástica lineal (una vista virgen sin registro, que no cambia su
        respuesta): su salida por punto sabe así dónde vale su registro de
        esfuerzos (``LinearizationBase.registry_point``) y fuera de él
        recalcula el del modelo linealizado (paso C-ii; revisión del diff del
        paso C-i, hallazgo 2). El registro confirmado vale donde lo dejó el
        último commit de salida (``u = 0`` si no hubo).

        Atómica (revisión del diff del paso A, hallazgo 3): la base se registra
        antes de tocar familias o elementos, y cualquier fallo la retira entera.
        """
        from solidum.core.linearization import ElementLinearization, missing_point_records
        from solidum.core.material import virgin_response
        from solidum.math.solvers.linearization import LinearizationBase
        self._ensure_topology()
        if self.base_is_current(self._base) and self._base.virgin:
            return self._base
        from solidum.core.point_quantity import FLUX, point_quantity
        self.begin_analysis(None, by=source)
        base = LinearizationBase(np.zeros(self.ndof), virgin=True,
                                 key=self.validity_key(), source=source,
                                 topology_version=getattr(self.domain, "topology_version", None))
        base.set_committed_point(self._committed_registry_point())
        self._base = base
        try:
            for fam in self._families:
                if fam.is_thermal:
                    continue
                if _law_is_linear_elastic(fam.material):
                    fam.install_virgin_output(base)
                    continue
                sigma0, D0 = virgin_response(fam.material)
                n = fam.n_sigma
                view = ElementLinearization(
                    base.id, zero_base=True, capturing=False,
                    constant=(np.zeros(n), np.array(sigma0, dtype=np.float64).reshape(n),
                              np.array(D0, dtype=np.float64).reshape(n, n)), registry=base)
                fam.install_linearization(sigma0, D0, view)
                fam.install_virgin_output(base, view)
            elements = self._elements()
            views = []
            shared = None
            # Fuerzas internas en u = 0 de los elementos de cinemática no lineal
            # (su rigidez geométrica; aviso (f) de los integradores lineales),
            # sueltos o en familia.
            nonlinear = {int(pos): 0.0 for fam in self._families
                         if getattr(fam.element_class, "GEOMETRICALLY_NONLINEAR", False)
                         for pos in fam.positions}
            for pos in self._loose:
                elem = elements[pos]
                if _own_linearization(elem) or _needs_point_linearization(elem):
                    elem._linearization = view = ElementLinearization(base.id, zero_base=True,
                                                                      registry=base)
                    views.append((elem, view))
                elif point_quantity(elem).kind != FLUX:
                    # Sin nada que registrar: una vista compartida sin
                    # registro, para que su salida sepa dónde vale su registro
                    # de esfuerzos (paso C-ii). Sus ganchos responden con la ley.
                    if shared is None:
                        shared = ElementLinearization(base.id, zero_base=True, capturing=False,
                                                      registry=base)
                    elem._linearization = shared
                if getattr(type(elem), "GEOMETRICALLY_NONLINEAR", False):
                    nonlinear[pos] = 0.0
            K, F_int = self.assemble_non_linear_system(np.zeros(self.ndof), linearized=True,
                                                       _forces_of=nonlinear)
            base.initial_element_forces = any(v > 0.0 for v in nonlinear.values())
            for elem, view in views:
                view.freeze()
                missing = missing_point_records(elem, view)
                if missing:
                    raise RuntimeError(
                        f"{type(elem).__name__}(id={elem.id}): su evaluación en u = 0 no pasó "
                        f"por los puntos {missing}, cuya ley no es elástica lineal; sin su "
                        f"respuesta en la base, responderían con la ley real (ADR 0048 punto "
                        f"5). Cada evaluación del elemento debe dar una respuesta por punto.")
            base.K, base.F_int = K, np.array(F_int, dtype=np.float64)
        except BaseException:
            if self._base is base:
                self._retire_base("un error al instalar la base")
            raise
        self.forget_converged_forces()
        return base

    def capture_base(self, U, source: str, equivalent_loads: dict | None = None):
        """Instala (o reutiliza) la base capturada en ``U`` sobre una etapa no
        lineal y la devuelve (ADR 0048 puntos 2, 3, 5 y 6; paso B).

        En la misma pasada que da ``K_b`` y ``F_int(U)`` (cinemática completa,
        estado confirmado e incremento nulo: la rigidez del ADR 0031) se
        captura la respuesta de cada punto cuya ley no es elástica lineal
        (captura **ansiosa**; revisión del plan del paso B, pregunta 1): las
        familias guardan sus filas ``[ε_b, σ_b, vec(D_b)]`` y pasan a la ley
        afín por punto; los elementos sueltos, el registro de su vista. Toda
        familia y todo elemento mecánico reciben la base, también con una ley
        elástica lineal: fuera de ella, su esfuerzo de salida se recalcula en
        ``U`` (paso C). Desde
        aquí, toda reevaluación del modelo (la salida, la API de Python) es la
        del modelo linealizado en la base: los ganchos dan ``σ_b + D_b·(ε −
        ε_b)`` con las variables ``q_b``, y los elementos de cinemática no
        lineal, el desarrollo de Taylor de su respuesta en ``u_b`` (punto 6).
        Los elementos con estado propio (``OWN_STATE``) no se linealizan:
        reciben una vista de guarda, y su reevaluación fuera de ``u_b`` es
        error (hallazgo 3). Al terminar, el estado de prueba es el confirmado
        (hallazgo 12).

        ``equivalent_loads`` son las cargas equivalentes de la carga
        distribuida en la base (``{id: f_eq}``, de la etapa que se continúa;
        hallazgo 7): el giro de ejes de las fuerzas internas las necesita.

        Reutiliza la instalada si es una captura vigente en los mismos
        desplazamientos (varias perturbaciones sobre la misma etapa).
        Atómica, como :meth:`install_virgin_base`."""
        from solidum.core.linearization import ElementLinearization, missing_point_records
        from solidum.core.point_quantity import FLUX, point_quantity
        from solidum.math.solvers.linearization import LinearizationBase
        U = np.asarray(U, dtype=np.float64).reshape(-1)
        current = self._base
        if (self.base_is_current(current) and not current.virgin
                and np.array_equal(current.U, U)):
            return current
        self.begin_analysis(None, by=source)
        loads = {int(k): np.array(v, dtype=np.float64, copy=True)
                 for k, v in (equivalent_loads or {}).items()}
        base = LinearizationBase(U, virgin=False, key=self.validity_key(), source=source,
                                 topology_version=getattr(self.domain, "topology_version", None),
                                 equivalent_loads=loads)
        self._base = base
        try:
            for fam in self._families:
                if fam.is_thermal:
                    continue
                if _law_is_linear_elastic(fam.material):
                    # Sin linealización por punto (la ley es la suya), pero
                    # con la base: su salida fuera de ella se recalcula en U
                    # (paso C del ADR 0048, revisión del plan, hallazgo 1).
                    fam.install_output_base(base.id, base.U)
                    continue
                fam.install_point_linearization(base.id, fam.capture_base_rows(U), base.U)
            elements = self._elements()
            views = []
            # Todo elemento mecánico recibe la base, también con una ley
            # elástica lineal: su salida sabe así que hay una (paso C del ADR
            # 0048, revisión del plan, hallazgo 1). Los que no tienen nada que
            # registrar ni cinemática no lineal comparten una vista sin
            # registro que lee sus desplazamientos en el campo de la base
            # (memoria O(1); revisión del diff de C-i, hallazgo 5).
            shared = None
            for pos in self._loose:
                elem = elements[pos]
                if point_quantity(elem).kind == FLUX:
                    continue
                u_b = U[self._elem_dof_indices[pos]]
                if getattr(type(elem), "OWN_STATE", False):
                    elem._linearization = ElementLinearization(
                        base.id, zero_base=False, capturing=False, u_b=u_b, guard_only=True)
                elif (getattr(type(elem), "GEOMETRICALLY_NONLINEAR", False)
                      or _own_linearization(elem) or _needs_point_linearization(elem)):
                    state = getattr(elem, "state", None)
                    elem._linearization = view = ElementLinearization(
                        base.id, zero_base=False,
                        n_points=0 if state is None else state.num_ip,
                        u_b=u_b, base_U=base.U, equivalent_load=loads.get(elem.id))
                    views.append((elem, view))
                else:
                    if shared is None:
                        shared = ElementLinearization(base.id, zero_base=False,
                                                      capturing=False, base_U=base.U)
                    elem._linearization = shared
            # La pasada de captura: cinemática completa en u_b con el estado
            # confirmado (la rigidez del ADR 0031), no el modelo linealizado.
            self._capturing = True
            try:
                K, F_int = self.assemble_non_linear_system(U)
            finally:
                self._capturing = False
            for elem, view in views:
                view.freeze()
                missing = missing_point_records(elem, view)
                if missing:
                    raise RuntimeError(
                        f"{type(elem).__name__}(id={elem.id}): su evaluación en la base de "
                        f"{source} no pasó por los puntos {missing}, cuya ley no es elástica "
                        f"lineal; sin su respuesta en la base, responderían con la ley real "
                        f"(ADR 0048 punto 5). Cada evaluación del elemento debe dar una "
                        f"respuesta por punto.")
            self._reset_trial_states()
            base.K, base.F_int = K, np.array(F_int, dtype=np.float64)
        except BaseException:
            if self._base is base:
                self._retire_base("un error al capturar la base")
            raise
        return base

    def _reset_trial_states(self) -> None:
        """Estado de prueba ← confirmado en familias y elementos sueltos: tras
        la captura, el de prueba es ``q_b`` exactamente, no el que dejó la ley
        con incremento nulo (revisión del plan del paso B, hallazgo 12). Los
        elementos con estado propio quedan como los dejó su evaluación en la
        base (como en el paso A): parte de su estado no vive en ``ElementState``."""
        for fam in self._families:
            np.copyto(fam.state.S_trial, fam.state.S_committed)
            np.copyto(fam.state.sig_trial, fam.state.sig_committed)
        elements = self._elements()
        for pos in self._loose:
            elem = elements[pos]
            if getattr(type(elem), "OWN_STATE", False):
                continue
            reset = getattr(getattr(elem, "state", None), "reset_trial", None)
            if reset is not None:
                reset()

    def commit_output_stresses(self) -> None:
        """Commit de salida del estático lineal (ADR 0048 punto 7): los
        esfuerzos de prueba —la evaluación en ``U`` del modelo linealizado— pasan
        al registro de esfuerzos confirmados; las variables internas no
        cambian, ni la época de las bases, ni ``domain.committed_history``.
        Así ``elem.stresses`` y las salidas que leen el estado confirmado ven
        ``σ_lin``. Desde aquí el registro confirmado vale donde valía el de
        prueba (``U_lin``), no en la base virgen (paso C-ii)."""
        self._ensure_topology()
        for fam in self._families:
            fam.state.commit_stresses()
        elements = self._elements()
        for pos in self._loose:
            state = getattr(elements[pos], "state", None)
            commit = getattr(state, "commit_stresses", None)
            if commit is not None:
                commit()
        base = self._base
        if base is not None:
            base.note_output_commit()
            self.domain.output_registry = (base.registry_point(trial=False),
                                           getattr(self.domain, "topology_version", None))
        self._converged_forces, self._last_evaluation = self._last_evaluation, None

    def _committed_registry_point(self):
        """Dónde vale el registro de esfuerzos confirmado de los elementos al
        instalar la base virgen (paso C-ii; revisión del diff, hallazgo 1): el
        del último commit de salida, que guarda el dominio con su versión de
        topología; ``u = 0`` sólo si el dominio nunca tuvo uno (vale el estado
        inicial); ``None`` («no se sabe»: la salida recalcula, que siempre es
        correcto) si dejó de saberse (``invalidate``, un commit del estado) o
        si la topología o el número de grados de libertad cambiaron."""
        record = getattr(self.domain, "output_registry", None)
        if record is None:
            return np.zeros(self.ndof)
        U, version = record
        if (U is None or version != getattr(self.domain, "topology_version", None)
                or np.shape(U) != (self.ndof,)):
            return None
        return U

    def _commit_states(self) -> None:
        self.domain.committed_history = True
        # El registro confirmado vale ahora en el U del commit, que aquí no se
        # conoce (y con historia no hay base virgen; Q16 (c)).
        self.domain.output_registry = (None, None)
        if not self._topology_built or self._topology_key != self._current_topology_key():
            for elem in self.domain.elements.values():
                elem.commit_state()
            return
        for fam in self._families:
            fam.commit()
        elements = self._elements()
        for pos in self._loose:
            elements[pos].commit_state()

    def prepare_all_steps(self, U_committed: np.ndarray,
                          pseudo_time_increment: float | None = None) -> None:
        """Invoca ``prepare_step(U_committed)`` en todos los elementos del dominio.

        Gancho de inicio de paso (ADR 0020, P5). Lo llaman los solvers que
        avanzan por pasos, una vez por intento de paso, con el campo
        convergido del paso anterior y antes del primer ensamblaje del
        Newton. La implementación base de ``Element.prepare_step`` es no-op;
        la sobreescriben los elementos que toman decisiones discretas entre
        pasos.

        Abre un intento de paso (ADR 0034). Si el solver ya conoce el
        incremento de su parámetro de control (factor de carga, tiempo), lo
        pasa en ``pseudo_time_increment``; si lo conoce después (longitud
        de arco tras el predictor), llama a :meth:`set_pseudo_time_increment`
        antes del corrector.
        """
        self._step_attempt_open = True
        self._pseudo_time_increment = None
        self.forget_converged_forces()
        for elem in self._hook_elements("prepare_step"):
            elem.prepare_step(U_committed)
        if pseudo_time_increment is not None:
            self.set_pseudo_time_increment(pseudo_time_increment)

    def close_step_attempt(self) -> None:
        """Cierra sin confirmar el intento de paso abierto, si lo hay.

        Lo llama el decorador ``releases_corrector`` al terminar el ``solve``
        de un solver (ADR 0041): un trazado que acaba tras un intento fallido
        deja el intento abierto, y el commit de posproceso de
        ``solidum.run`` lo tomaría por un paso confirmado sin revisión (o sin
        pseudo-tiempo, ADR 0034). Los materiales vuelven a «fuera de un
        paso». Tras un commit normal no hace nada."""
        if not self._step_attempt_open:
            return
        self._step_attempt_open = False
        self._pseudo_time_increment = None
        pt_materials = self._pseudo_time_materials()
        if pt_materials:
            self._push_pseudo_time_ratio(pt_materials, None)

    def revise_all_steps(self, U_converged: np.ndarray) -> bool:
        """Invoca ``revise_step(U_converged)`` en los elementos que lo
        redefinen y devuelve si alguno cambió una decisión discreta.

        Gancho de revisión del paso convergido (ADR 0041, P9). Lo llama el
        corrector compartido al converger un intento de paso, sólo en puntos
        que el solver va a confirmar y antes de confirmarlos; si devuelve
        ``True``, el corrector repite el intento. Se llama a todos los
        elementos que lo redefinen (no se corta en el primero que cambia: cada
        uno decide con el mismo campo). En un modelo sin elementos que lo
        redefinan no recorre el dominio.

        Raises
        ------
        ValueError
            Si una revisión cambia las restricciones o la topología del modelo:
            el problema de paso las guarda para todo el intento (operador
            ``T`` del criterio de convergencia), y repetirlo con otras sería
            incoherente. Un consumidor que lo necesite (contacto) pasará el
            reinicio al problema (ADR 0041, «Diferido»).
        """
        elements = self._hook_elements("revise_step")
        if not elements:
            self._evaluation_revised = True
            return False
        fingerprint = (self._constraint_fingerprint(), self._current_topology_key())
        # Vista de sólo lectura: el campo es el iterado vivo del corrector.
        U_view = np.asarray(U_converged).view()
        U_view.flags.writeable = False
        changed_ids = [elem.id for elem in elements if elem.revise_step(U_view)]
        if (self._constraint_fingerprint(), self._current_topology_key()) != fingerprint:
            raise ValueError(
                "Assembler.revise_all_steps: la revisión del paso convergido de los "
                f"elementos {changed_ids[:10]} cambió las restricciones o la topología del "
                "modelo. revise_step sólo puede cambiar decisiones internas del elemento "
                "(ADR 0041); un cambio de restricciones dentro del paso no está admitido.")
        if changed_ids:
            # La decisión cambia F_int sin cambiar U (ADR 0040, punto 4).
            self.forget_converged_forces()
            # Un elemento que decide por una región (el seguimiento de grieta)
            # devuelve True sólo en la primera llamada de la ronda: la lista
            # dice qué llamadas avisaron, no qué elementos cambiaron.
            _log.debug(f"Revisión del paso convergido: avisaron de un cambio los elementos "
                       f"{changed_ids[:20]}" + (" …" if len(changed_ids) > 20 else ""))
            return True
        self._evaluation_revised = True
        return False

    def _hook_elements(self, name: str) -> list:
        """Elementos cuya clase redefine el gancho de paso ``name`` de
        :class:`Element` (en caché por huella de topología; ``invalidate`` la
        borra). Los ganchos de la base son no-op: no hace falta llamarlos."""
        key = self._current_topology_key()
        cached = self._hook_cache.get(name)
        if cached is None or cached[0] != key:
            base = getattr(Element, name)
            cached = (key, [e for e in self.domain.elements.values()
                            if getattr(type(e), name, base) is not base])
            self._hook_cache[name] = cached
        return cached[1]

    # ------------------------------------------------------------------
    # Pseudo-tiempo de los solvers incrementales (ADR 0034)
    # ------------------------------------------------------------------

    def set_pseudo_time_increment(self, increment: float) -> None:
        """Declara el incremento ``Δτ_{n+1} > 0`` del parámetro de control
        del intento de paso en curso (factor de carga, desplazamiento
        prescrito, longitud de arco, magnitud del control indirecto,
        tiempo) y entrega a los materiales que lo usan la razón
        ``r = Δτ_{n+1}/Δτ_n`` respecto del último paso confirmado (``r = 1``
        en el primer paso). Repetir el intento con otro incremento
        (bisección) sólo cambia ``r``: el estado confirmado no cambia."""
        dtau = float(increment)
        if not (np.isfinite(dtau) and dtau > 0.0):
            raise ValueError(
                f"set_pseudo_time_increment: el incremento de pseudo-tiempo debe ser un "
                f"número finito > 0 (recibido {increment!r}).")
        self._step_attempt_open = True
        self._pseudo_time_increment = dtau
        self.forget_converged_forces()
        pt_materials = self._pseudo_time_materials()
        if not pt_materials:
            return
        last = self._pseudo_time_last_increment
        self._push_pseudo_time_ratio(pt_materials, 1.0 if last is None else dtau / last)

    @property
    def pseudo_time_increment(self) -> float | None:
        """Incremento de pseudo-tiempo del intento de paso en curso (o
        ``None`` fuera de un paso o si el solver no lo declaró)."""
        return self._pseudo_time_increment

    def _pseudo_time_materials(self) -> list:
        """Materiales distintos de los elementos del dominio con
        ``uses_pseudo_time``. Se guarda con la huella de topología: lo
        consultan cada intento de paso y cada commit (en dinámica explícita,
        miles de veces)."""
        key = self._current_topology_key()
        cached = self._pt_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        found: dict = {}
        for elem in self.domain.elements.values():
            mat = getattr(elem, "material", None)
            if mat is not None and getattr(mat, "uses_pseudo_time", False):
                found[id(mat)] = mat
        self._pt_cache = (key, list(found.values()))
        return self._pt_cache[1]

    def _push_pseudo_time_ratio(self, materials: list, ratio: float | None) -> None:
        """Entrega ``ratio`` a los materiales y refresca, en sitio, los
        parámetros por lotes de sus familias (el kernel compilado los lee de
        ``Family.mat_params``)."""
        ids = {id(m) for m in materials}
        for mat in materials:
            mat.set_pseudo_time_ratio(ratio)
        for fam in self._families:
            if id(fam.material) in ids:
                fam.refresh_material_params()

    def apply_point_load(self, node_id: int, dof_name: str, value: float):
        node = self.domain.get_node(node_id)
        if node and dof_name in node.dofs:
            idx = node.dofs[dof_name]
            self.F_global[idx] += value

    def _body_vector(self, v, name: str) -> np.ndarray:
        """El vector constante ``v`` de una carga de cuerpo, con tantas
        componentes como la dimensión de los elementos que la reciben
        (:func:`body_vector_problem`; ADR 0049, D11): sin recortarlo ni
        completarlo."""
        arr = np.asarray(v, dtype=float).ravel()
        problem = body_vector_problem(self.domain, arr.size, name)
        if problem is not None:
            raise InvalidParameterError(problem)
        return arr

    def _iterate_body_force(self, load_for_element: Callable,
                            samples_for_element: Callable | None = None) -> LoadVector:
        """Recorrido interno común a `assemble_body_load` y `assemble_self_weight`.

        Itera sobre todos los elementos que declaran `compute_body_load` y
        delega en `load_for_element(element) -> np.ndarray` el vector nodal
        consistente de cada uno (fuerza de cuerpo o peso propio). Devuelve un
        :class:`~solidum.core.load_vector.LoadVector` que lleva esos vectores
        como sus cargas equivalentes por elemento (ADR 0027) y, con
        ``samples_for_element``, las muestras de la carga a lo largo de los
        elementos de línea (ADR 0044 §3).
        """
        self._ensure_topology()

        F_body = np.zeros(self.ndof)
        ids: list[int] = []
        blocks: list[np.ndarray] = []
        samples: dict[int, np.ndarray] = {}
        for i, element, f_e, s in element_body_loads(self.domain, load_for_element,
                                                     samples_for_element):
            F_body[self._elem_dof_indices[i]] += f_e
            ids.append(element.id)
            blocks.append(f_e)
            if s is not None:
                samples[element.id] = s
        return self._load_vector(F_body, ids, blocks, samples)

    def _load_vector(self, F, ids, blocks, samples: dict) -> LoadVector:
        """``LoadVector`` con sus cargas equivalentes y sus muestras, con las
        disposiciones compartidas de este ensamblador."""
        layout = self._equivalent_layout
        if layout is None or not layout.same_as(
                EquivalentLoadLayout(ids, [b.size for b in blocks])):
            layout = self._equivalent_layout = EquivalentLoadLayout(
                ids, [b.size for b in blocks])
        sample_channel = None
        if samples:
            s_ids = list(samples)
            s_blocks = [samples[e] for e in s_ids]
            candidate = EquivalentLoadLayout(s_ids, [b.size for b in s_blocks],
                                             [b.shape[1] for b in s_blocks])
            s_layout = self._sample_layout
            if s_layout is None or not (s_layout.same_as(candidate)
                                        and np.array_equal(s_layout.cols, candidate.cols)):
                s_layout = self._sample_layout = candidate
            sample_channel = LoadSamples(s_layout, np.concatenate([b.ravel() for b in s_blocks]))
        equivalent = (EquivalentLoads(layout, np.concatenate(blocks), sample_channel)
                      if blocks else None)
        # Registro heredado (ver __init__).
        self.equivalent_loads = dict(zip(ids, blocks))
        self.equivalent_loads_version += 1
        return LoadVector(F, equivalent)

    def assemble_line_loads(self, loads) -> LoadVector:
        """Cargas por unidad de longitud de barras y marcos (ADR 0044).

        ``loads``: iterable de ``(elemento, q, local, projected)`` con ``q``
        constante o campo ``q(x)``; cada elemento calcula sus muestras
        (``line_load_samples``) y su vector consistente
        (``line_load_vector``). Varias entradas sobre un elemento se suman.
        Devuelve un ``LoadVector`` con las cargas equivalentes y las muestras
        de los elementos cargados."""
        self._ensure_topology()
        F = np.zeros(self.ndof)
        ids, blocks, samples = [], [], {}
        for i, el, f_e, s in element_line_loads(self.domain, loads):
            F[self._elem_dof_indices[i]] += f_e
            ids.append(el.id)
            blocks.append(f_e)
            samples[el.id] = s
        if not ids:
            return LoadVector(F, None)
        # Disposición propia (no la del peso propio, que abarca todos los
        # elementos): no se guarda como la compartida del ensamblador.
        layout = EquivalentLoadLayout(ids, [b.size for b in blocks])
        s_layout = EquivalentLoadLayout(ids, [samples[e].size for e in ids],
                                        [samples[e].shape[1] for e in ids])
        channel = LoadSamples(s_layout, np.concatenate([samples[e].ravel() for e in ids]))
        # Registro heredado (ver __init__), como las cargas de cuerpo: si la
        # carga pierde sus equivalentes (np.asarray), el resultado las recupera
        # o avisa de la ambigüedad, y las fuerzas a lo largo del elemento dan
        # error en vez de un diagrama sin la carga (ADR 0044 §3).
        self.equivalent_loads = dict(zip(ids, blocks))
        self.equivalent_loads_version += 1
        return LoadVector(F, EquivalentLoads(layout, np.concatenate(blocks), channel))

    def follower_pressure(self, loads):
        """Presión seguidora sobre bordes (2D) o caras (3D) de sólidos TL (ADR
        0047, punto 10): actúa sobre la cara **deformada**, con su normal y su
        área actuales (``p > 0`` comprime, Reglas §5).

        ``loads``: iterable de ``(elemento, "edge" | "face", índice, p)`` con
        ``p`` constante o campo ``p(X)`` de la posición de **referencia** (Q1).
        Varias entradas sobre la misma cara suman su presión. Devuelve una
        ``FollowerLoad``, que se combina con las demás cargas con ``+`` y
        ``a·F`` y no es un arreglo: la evalúa el análisis (los estáticos no
        lineales la siguen; el lineal la aplica sobre la geometría inicial).
        Para una presión muerta sobre un TL, la tracción ``t = −p·n`` con
        ``compute_edge_traction``/``compute_face_traction`` (U2)."""
        from solidum.math.follower_pressure import build_follower_load, supports_follower_pressure
        self._ensure_topology()
        entries = []
        for i, entry in enumerate(loads):
            try:
                element, kind, index, p = entry
            except (TypeError, ValueError):
                raise ValueError(f"follower_pressure: la entrada {i} debe ser (elemento, "
                                 f"'edge' | 'face', índice, p); se recibió {entry!r}.") from None
            if self.domain.elements.get(getattr(element, "id", None)) is not element:
                raise ValueError(f"follower_pressure: la entrada {i}: el elemento "
                                 f"{getattr(element, 'id', element)!r} no es de este modelo.")
            name = type(element).__name__
            if not supports_follower_pressure(element):
                raise ValueError(f"follower_pressure: el elemento {element.id} ({name}) no "
                                 f"admite la presión seguidora: sólo los sólidos de "
                                 f"desplazamientos grandes (TL).")
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
                raise ValueError(f"follower_pressure: la entrada {i}: el índice {index!r} no es "
                                 f"un entero.")
            # El tipo de cara frente a la dimensión y el rango los decide el
            # elemento, con su texto (un solo validador; revisión del diff del
            # paso 2a, B6).
            try:
                element.follower_surface_data(kind, int(index))
            except ValueError as exc:
                raise ValueError(f"follower_pressure: la entrada {i}: {exc}") from None
            entries.append((element, kind, int(index), p))
        return build_follower_load(self.domain, entries)

    def assemble_body_load(self, b) -> np.ndarray:
        """Acumula la integral consistente de fuerza de cuerpo uniforme.

        Aplica el mismo vector `b` (fuerza por unidad de volumen, en ejes
        globales) a todos los elementos. Útil cuando el usuario precalcula
        `ρ·g` para una estructura monomaterial, o cuando la fuerza de cuerpo
        no proviene de gravedad (campo electromagnético, centrífuga, etc.).

        Para peso propio en estructuras multimaterial, preferir
        :meth:`assemble_self_weight` que usa `material.density` por elemento
        (ADR 0008).

        Dimensión: `b` constante tiene tantas componentes como la dimensión
        de los elementos que la reciben (`SPATIAL_DIM`; ADR 0049, D11); con
        otra cantidad, `InvalidParameterError` (:func:`body_vector_problem`),
        sin recortarlo ni completarlo. La omisión silenciosa de elementos sin
        `compute_body_load` es deliberada — el método es opcional, no parte
        del contrato base de `Element`.

        Un campo `b(x)` (ADR 0022) pasa sin cambios a cada elemento, que lo
        evalúa en sus puntos de Gauss con la posición en su dimensión y
        espera tantas componentes como ella; lo admiten los sólidos 2D y 3D,
        las armaduras y los marcos, no los cables.

        Parameters
        ----------
        b : np.ndarray, list or callable
            Fuerza de cuerpo por unidad de volumen en ejes globales:
            constante de 2 ó 3 componentes, o campo `b(x)`.

        Returns
        -------
        np.ndarray, shape (ndof,)
            Vector global de fuerzas nodales consistentes con `∫NᵀbA dx`.
        """
        if not callable(b):
            b = self._body_vector(b, "assemble_body_load")
        return self._iterate_body_force(*body_force_functions(b))

    def self_weight_problem(self) -> str | None:
        """Lo que impide calcular el peso propio, sin calcularlo (revisión del
        plan del paso 4 del ADR 0049, K3): materiales de los elementos con
        carga de cuerpo que no declaran ``density``. Texto o ``None``; lo
        llaman :meth:`assemble_self_weight` y la lectura del YAML (fase vi)."""
        missing: list[str] = []
        for element in self.domain.elements.values():
            if getattr(element, "compute_body_load", None) is None:
                continue
            for mat in element.materials():
                if getattr(mat, "density", None) is None:
                    missing.append(type(mat).__name__)
        if not missing:
            return None
        return ("assemble_self_weight: los siguientes materiales no declaran "
                "density y son requeridos por el cálculo de peso propio: "
                f"{sorted(set(missing))}. Añade el atributo `density` (kg/m³ en las unidades "
                "del problema) en cada uno de ellos. Si el material no tiene "
                "masa física (penalty/restricción), declarar `density=0.0` "
                "explícitamente para silenciar este error.")

    def assemble_self_weight(self, g) -> np.ndarray:
        """Acumula peso propio usando la `density` de los materiales de cada
        elemento (ADR 0008).

        Cada elemento calcula su vector con ``compute_self_weight(g)``: por
        defecto la fuerza de cuerpo ``b = material.density · g``; un marco
        con sección por fibras usa ``ρA = Σ ρ_i A_i`` de su sección (ADR
        0021). Antes de calcular se comprueban, agregadas, las densidades de
        **todos** los materiales de cada elemento (``element.materials()``).
        Comportamiento según el valor de `density` de cada material:

        - `density is None` (no declarado al construir el material): el
          cálculo no puede completarse físicamente — falta información de
          masa. La función falla con `ValueError` listando los materiales
          afectados por nombre. Sin posibilidad de fallo silencioso.
        - `density == 0.0` declarado explícitamente: caso legítimo de
          material sin masa (penalty, restricción, fixture). Aporte nulo
          al vector global; emite `WARNING` informativo.
        - `density > 0`: aporte normal `ρ·g·integral consistente`.

        Dimensión: la misma regla que `assemble_body_load`.

        Parameters
        ----------
        g : np.ndarray or list, shape (2,) en 2D, (3,) en 3D
            Vector aceleración gravitatoria en ejes globales (m/s² o las
            unidades correspondientes del problema). Típicamente
            `[0, -9.81]` en 2D ó `[0, 0, -9.81]` en 3D.

        Returns
        -------
        np.ndarray, shape (ndof,)
            Vector global de fuerzas nodales consistentes con peso propio.

        Raises
        ------
        ValueError
            Si algún material del modelo no declara `density` y se invoca
            este cálculo.
        """
        g = self._body_vector(g, "assemble_self_weight")
        problem = self.self_weight_problem()
        if problem is not None:
            raise InvalidParameterError(problem)
        warned_materials: set[int] = set()
        for element in self.domain.elements.values():
            if getattr(element, "compute_body_load", None) is None:
                continue
            for mat in element.materials():
                if getattr(mat, "density", None) == 0.0 and id(mat) not in warned_materials:
                    warned_materials.add(id(mat))
                    _log.warning(
                        f"assemble_self_weight: material '{type(mat).__name__}' "
                        f"declara density=0.0 explícitamente; su aporte al peso propio "
                        f"es nulo. Caso legítimo si el material representa restricción/penalty "
                        f"sin masa física; revísalo si esperabas peso propio aquí."
                    )
        return self._iterate_body_force(
            lambda element: element.compute_self_weight(g),
            lambda element: element.self_weight_samples(g))


# ---------------------------------------------------------------------------
# Cargas distribuidas sin el ensamblador (ADR 0049, paso 5b)
# ---------------------------------------------------------------------------
# La parte pura de integrar una carga de cuerpo o de línea: cada elemento da su
# vector consistente y sus muestras, sin la topología ni el registro de cargas
# equivalentes del ensamblador. La usan el ensamblaje (que coloca los
# vectores y registra las cargas) y la lectura del YAML, que evalúa así las
# expresiones de las etapas siguientes sin cambiar el ensamblador (revisión
# del plan del paso 5, T1).

def body_force_functions(b) -> tuple:
    """``(carga del elemento, muestras del elemento)`` de una fuerza de cuerpo
    ``b``, que pasa tal cual a cada elemento: un campo ``b(x)`` o un vector
    constante con las componentes de la dimensión de los elementos (lo
    comprueba :func:`body_vector_problem`, al leer y al ensamblar)."""
    if not callable(b):
        b = np.asarray(b, dtype=float).ravel()
    return (lambda element: element.compute_body_load(b),
            lambda element: element.body_load_samples(b))


#: Nombres de los ejes de cada dimensión, para los textos.
_AXES = {2: "x, y", 3: "x, y, z"}


def body_vector_problem(domain, n: int, name: str) -> str | None:
    """Una carga de cuerpo (``gravity``, ``body_force``) de ``n``
    componentes frente a los elementos de ``domain`` que la reciben (los que
    declaran ``compute_body_load``): cada uno espera tantas como su dimensión
    (``SPATIAL_DIM``; ADR 0049, D11). Antes, un vector de 3 componentes se
    recortaba en los elementos 2D (``gravity: [0, 0, -9.81]`` daba una carga
    nula) y uno de 2 se completaba con z = 0 en los 3D. Texto o ``None``; lo
    usan la lectura del YAML, también para un campo b(x), y el ensamblaje."""
    other: dict[int, list] = {}
    for element in domain.elements.values():
        if getattr(element, "compute_body_load", None) is None:
            continue
        d = element_dimension(element)
        if d != n:
            other.setdefault(d, []).append(element)
    if not other:
        return None
    d = min(other)
    elements = other[d]
    kinds = ", ".join(sorted({type(el).__name__ for el in elements}))
    return (f"{name}: tiene {n} componentes y los elementos "
            f"{[el.id for el in elements][:10]} ({kinds}) son {d}D: debe tener {d} "
            f"({_AXES.get(d, d)}).")


def element_body_loads(domain, load_for_element: Callable,
                       samples_for_element: Callable | None = None):
    """``(posición, elemento, f_e, muestras)`` de cada elemento de ``domain``
    que declara ``compute_body_load``, en el orden del dominio: su vector
    consistente ``load_for_element(elemento)`` y, con ``samples_for_element``
    y si el elemento las da (``body_load_samples``), sus muestras a lo largo
    (ADR 0044 §3); si no, ``None``. No usa el ensamblador."""
    for i, element in enumerate(domain.elements.values()):
        if getattr(element, "compute_body_load", None) is None:
            continue
        f_e = np.asarray(load_for_element(element), dtype=float).ravel()
        samples = None
        if samples_for_element is not None and hasattr(element, "body_load_samples"):
            samples = np.asarray(samples_for_element(element), dtype=float)
        yield i, element, f_e, samples


def element_line_loads(domain, loads) -> list:
    """``(posición, elemento, f_e, muestras)`` de los elementos con carga por
    unidad de longitud (``loads``: ``(elemento, q, local, projected)``), en el
    orden del dominio: las muestras (``line_load_samples``; varias entradas
    sobre un elemento se suman) y su vector consistente
    (``line_load_vector``). No usa el ensamblador."""
    per_element: dict[int, np.ndarray] = {}
    for element, q, local, projected in loads:
        s = np.asarray(element.line_load_samples(q, local=local, projected=projected),
                       dtype=float)
        acc = per_element.get(element.id)
        per_element[element.id] = s if acc is None else acc + s
    out = []
    for i, el in enumerate(domain.elements.values()):        # orden del dominio
        if el.id not in per_element:
            continue
        s = per_element[el.id]
        out.append((i, el, np.asarray(el.line_load_vector(s), dtype=float).ravel(), s))
    return out
