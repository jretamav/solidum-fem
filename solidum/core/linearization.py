"""Linealización del punto material en el estado base de un análisis de
rigidez fija (ADR 0048, puntos 4 a 6).

Un análisis de rigidez fija (estático lineal, integradores lineales, modal,
armónico, espectral) es la linealización completa del modelo en un estado base
(spec ``LinearSolver`` §1). En cada punto, la ley responde con su
linealización en ese estado y no actualiza variables internas:

- punto material σ–ε: ``σ = σ_b + D_b·(ε − ε_b)``, tangente ``D_b``;
- sección de un marco: ``s = s_b + k_b·(e − e_b)``, tangente ``k_b``;
- ley tracción–salto: ``t = t_b + T_b·(δ − δ_b)``, tangente ``T_b``, y energía
  ``ψ_b + t_b·(δ − δ_b) + ½·(δ − δ_b)ᵀ·T_b·(δ − δ_b)``;

con las variables de prueba iguales a las confirmadas, ``q_b``.

:class:`ElementLinearization` es la vista de un elemento sobre esos datos: la
leen los ganchos constitutivos de :class:`~solidum.core.element.Element` y la
instala el ensamblador (``Assembler``); la base del análisis
(``solidum.math.solvers.linearization.LinearizationBase``) no guarda
referencias a los elementos. Tiene dos modos:

- **captura**: los ganchos llaman a la ley real y registran la respuesta de
  cada punto (``(x_b, y_b, D_b)``), una por punto: la de su evaluación en el
  estado base con el estado confirmado e incremento nulo (la tangente de
  descarga del ADR 0031). Las sondas no se registran.
- **afín**: los ganchos devuelven la respuesta afín del registro del punto.

El registro de cada vista es un arreglo compacto ``(n_puntos, 2n + n²)``,
``[x_b, y_b, vec(D_b)]`` por fila (:class:`PointRecords`; revisión del plan
del paso B, hallazgo 8). Los elementos de una familia por lotes comparten una
vista sobre las filas de la base de la familia, sin copia (hallazgo 5; una por
familia, revisión del diff de B-i, hallazgo 4): su ``compute_gauss_state`` ve
la misma linealización que la familia.

Un punto cuya ley es elástica lineal (``IS_LINEAR_ELASTIC``; una sección con
todos sus materiales elásticos lineales) no se registra: su ley real ya es su
linealización exacta, y llamarla da los mismos bits que antes (prueba bit a bit
de los modelos elásticos). Las leyes de interfaz se registran siempre.

Con una constante (``constant``), todos los puntos de material comparten el
mismo registro: la base virgen de las familias por lotes, ``(0, σ₀, D₀)`` del
material (deformación nula en ``u = 0``; consulta del teórico del 2026-12-14).

**Base virgen** (paso C-ii del ADR 0048): también todo elemento mecánico
recibe una vista, con ``registry`` = la base, que dice dónde vale su registro
de esfuerzos (``LinearizationBase.registry_point``): el de prueba, donde se
evaluó el modelo por última vez; el confirmado, donde lo dejó el último commit
de salida de un estático lineal (``U_lin``, no ``u = 0``). Los que no tienen
nada que registrar comparten una vista sin registro, que no cambia su
respuesta. Fuera de ese punto la salida por punto recalcula el esfuerzo del
modelo linealizado (``Element._reads_registry``).

**Base capturada** sobre una etapa no lineal (paso B del ADR 0048): todo
elemento mecánico recibe una vista, también con una ley elástica lineal, para
que su salida sepa que hay una base (paso C: fuera de ella, el esfuerzo por
punto es el del modelo linealizado en ``U``, no el guardado). La vista de un
elemento suelto guarda sus desplazamientos en la base, ``u_b`` (y la carga
equivalente de la base, para el giro de ejes de las fuerzas internas); la de
una familia, el campo global de la base (``base_U``). Un
elemento de cinemática no lineal responde entonces con el desarrollo de Taylor
de su respuesta en la base, ``f_b + K_b·(u − u_b)`` (punto 6), con ``K_b`` y
``f_b`` recalculados bajo demanda (:meth:`ElementLinearization.base_response`).
Un elemento con estado propio (``OWN_STATE``) recibe sólo una **vista de
guarda** (``guard_only``): sin linealización por punto, su reevaluación fuera de
``u_b`` es error (revisión del plan del paso B, hallazgo 3).
"""
from __future__ import annotations

import dataclasses

import numpy as np


def _affine(record, x):
    """``(y_b + D_b·(x − x_b), D_b)`` del registro ``(x_b, y_b, D_b)``, con la
    forma de la respuesta real (escalar en 1D)."""
    x_b, y_b, D_b = record[0], record[1], record[2]
    if np.ndim(y_b) == 0:
        dx = float(np.asarray(x, dtype=np.float64).reshape(-1)[0]) - x_b
        return y_b + D_b * dx, D_b
    dx = np.asarray(x, dtype=np.float64).reshape(np.shape(x_b)) - x_b
    return y_b + D_b @ dx, D_b.copy()


def material_is_linear_elastic(material) -> bool:
    """La ley σ–ε es su propia linealización en cualquier estado."""
    return bool(getattr(material, "IS_LINEAR_ELASTIC", False))


def section_is_linear_elastic(section) -> bool:
    """La sección es su propia linealización: todos sus materiales son
    elásticos lineales (la deformación de cada fibra es lineal en ``e``)."""
    materials = section.materials()
    return bool(materials) and all(material_is_linear_elastic(m) for m in materials)


def record_width(n: int) -> int:
    """Ancho de una fila del registro de una ley de dimensión ``n``:
    ``[x_b (n), y_b (n), vec(D_b) (n²)]``."""
    return 2 * n + n * n


def _dimension_of(width: int) -> int:
    n = int(round(np.sqrt(1.0 + width) - 1.0))
    if record_width(n) != width:
        raise ValueError(f"Ancho de registro {width} no corresponde a ninguna dimensión.")
    return n


class PointRecords:
    """Respuesta de la ley en el estado base de cada punto de un elemento, en
    un arreglo compacto ``(n_puntos, 2n + n²)`` (ver el módulo).

    Se reserva con la primera respuesta (``n`` sale de ella). Una ley escalar
    (1D) guarda ``n = 1`` y devuelve los tres valores como escalares, como su
    respuesta real. Con ``data`` dado (las filas de la base de una familia),
    todos los puntos están registrados y no se copia nada. Crear uno vacío no
    reserva nada (una vista por elemento de cada familia).
    """

    __slots__ = ("data", "present", "scalar", "n", "n_points")

    def __init__(self, n_points: int = 0, data: np.ndarray | None = None,
                 scalar: bool = False, n: int | None = None):
        self.scalar = bool(scalar)
        self.data = data
        # Puntos registrados: ``None`` con ``data`` dado significa «todos».
        self.present = None
        self.n_points = int(n_points)
        self.n = None if data is None else (_dimension_of(data.shape[1]) if n is None
                                            else int(n))

    def put(self, g: int, x, y, D) -> None:
        """Registra la respuesta ``(y, D)`` del punto ``g`` a ``x``."""
        if self.data is None:
            self.scalar = np.ndim(y) == 0
            self.n = 1 if self.scalar else int(np.size(y))
            self.data = np.zeros((max(self.n_points, g + 1), record_width(self.n)))
            self.present = np.zeros(self.data.shape[0], dtype=bool)
        elif self.present is None:
            self.present = np.ones(self.data.shape[0], dtype=bool)
        if g >= self.data.shape[0]:
            grown = np.zeros((g + 1, self.data.shape[1]))
            grown[:self.data.shape[0]] = self.data
            self.data = grown
            present = np.zeros(g + 1, dtype=bool)
            present[:len(self.present)] = self.present
            self.present = present
        n = self.n
        row = self.data[g]
        row[:n] = np.asarray(x, dtype=np.float64).reshape(-1)
        row[n:2 * n] = np.asarray(y, dtype=np.float64).reshape(-1)
        row[2 * n:] = np.asarray(D, dtype=np.float64).reshape(-1)
        self.present[g] = True

    def __contains__(self, g) -> bool:
        if self.data is None or not 0 <= g < self.data.shape[0]:
            return False
        return self.present is None or bool(self.present[g])

    def get(self, g: int):
        """``(x_b, y_b, D_b)`` del punto ``g`` (vistas del arreglo), o ``None``
        si no está registrado."""
        if g not in self:
            return None
        row = self.data[g]
        n = self.n
        if self.scalar:
            return float(row[0]), float(row[1]), float(row[2])
        return row[:n], row[n:2 * n], row[2 * n:].reshape(n, n)

    def __getitem__(self, g: int):
        rec = self.get(g)
        if rec is None:
            raise KeyError(g)
        return rec

    def __delitem__(self, g: int) -> None:
        if g not in self:
            raise KeyError(g)
        if self.present is None:
            self.present = np.ones(self.data.shape[0], dtype=bool)
        self.present[g] = False

    def __len__(self) -> int:
        if self.data is None:
            return 0
        return self.data.shape[0] if self.present is None else int(np.count_nonzero(self.present))

    @property
    def nbytes(self) -> int:
        return 0 if self.data is None else int(self.data.nbytes)


def missing_point_records(elem, view) -> list[int]:
    """Puntos del elemento cuya ley no es elástica lineal y que no dejaron su
    respuesta en la captura de ``view`` (revisión del diff del paso A,
    hallazgo 10): en modo afín responderían en silencio con la ley real."""
    from solidum.core.interface_material import InterfaceMaterial
    section = getattr(elem, "section", None)
    if section is not None:
        if section_is_linear_elastic(section):
            return []
        records = view.section
    else:
        material = getattr(elem, "material", None)
        if material is None or material_is_linear_elastic(material):
            return []
        records = view.interface if isinstance(material, InterfaceMaterial) else view.material
    return [g for g in range(elem.state.num_ip) if g not in records]


# ----------------------------------------------------------------------
# Componente fuera del plano con una base capturada (ADR 0048 punto 4)
# ----------------------------------------------------------------------

def _defining_index(mro, name: str):
    """Índice en el MRO de la clase que define ``name``, o ``None``."""
    for k, klass in enumerate(mro):
        if name in klass.__dict__:
            return k
    return None


def out_of_plane_linearization(material, which: str) -> str | None:
    """Cómo se linealiza ``out_of_plane_<which>`` (``"stress"`` o ``"strain"``)
    del material en una base capturada: ``"affine"`` si la fórmula es afín en
    ``σ`` con las variables fijas (la del ``Material`` base, o declarada con
    ``OUT_OF_PLANE_AFFINE = True``), ``"tangent"`` si el material da su
    tangente (``out_of_plane_<which>_tangent``), ``None`` si no lo declara
    (revisión del plan del paso B, hallazgo 6; lo exige un barrido).

    La declaración sólo cuenta si está en la clase que define la fórmula o
    por debajo en el MRO (revisión del diff de B-i, hallazgo 2; la regla de
    ``OWN_STATE``): una subclase que redefine la fórmula no hereda la
    declaración de su padre. La más cercana manda: un ``False`` por debajo
    anula un ``True`` heredado."""
    from solidum.core.material import Material
    name = f"out_of_plane_{which}"
    mro = type(material).__mro__
    k_formula = _defining_index(mro, name)
    if k_formula is None or mro[k_formula] is Material:
        return "affine"
    for klass in mro[:k_formula + 1]:
        declared = klass.__dict__.get("OUT_OF_PLANE_AFFINE", None)
        if declared is not None:
            if declared is True:
                return "affine"
            break
    k_tangent = _defining_index(mro, name + "_tangent")
    if k_tangent is not None and k_tangent <= k_formula and mro[k_tangent] is not Material:
        return "tangent"
    return None


def undeclared_out_of_plane_error(material, which: str) -> TypeError:
    return TypeError(
        f"{type(material).__name__} redefine out_of_plane_{which} sin declarar cómo se "
        f"linealiza en un estado base (ADR 0048 punto 4): declare OUT_OF_PLANE_AFFINE = True "
        f"en la clase que define la fórmula si es afín en σ con las variables internas fijas, "
        f"o implemente out_of_plane_{which}_tangent(σ, variables) con su derivada respecto "
        f"de σ.")


def evaluate_without_trace(elem, u_e, evaluate=None):
    """``(K_e, f_e)`` de ``evaluate(u_e)`` (por omisión
    ``elem.compute_element_state``) sin dejar huella en el estado de prueba del
    elemento: la evaluación de un estado ya confirmado, no un iterado. Fuente
    única de la perturbación estática y del desarrollo de Taylor (revisión del
    diff de B-i, hallazgo 7)."""
    evaluate = elem.compute_element_state if evaluate is None else evaluate
    state = getattr(elem, "state", None)
    if state is not None and hasattr(state, "snapshot_trial"):
        snapshot = state.snapshot_trial()
        try:
            return evaluate(u_e)
        finally:
            state.restore_trial(snapshot)
    return evaluate(u_e)


class ElementLinearization:
    """Vista de un elemento sobre la base instalada (ver el módulo).

    Modos, nombrados una sola vez (revisión del diff de B-i, hallazgo 9):

    - ``zero_base``: la base es la **virgen** en ``u = 0``; la cinemática del
      elemento es su linealización en ``u = 0`` (``Element.linearized_kinematics``).
    - :attr:`captured`: una base capturada sobre una etapa no lineal (nunca
      virgen, aunque sus desplazamientos sean nulos: la cinemática de los
      elementos de cinemática no lineal es el desarrollo de Taylor en la base,
      que incluye la rigidez geométrica de su estado de esfuerzos).
    - ``guard_only``: la vista de guarda de un elemento con estado propio
      (``OWN_STATE``) en una base capturada: sin linealización por punto; su
      evaluación fuera de ``u_b`` es error.

    ``u_b`` son los desplazamientos del elemento en la base capturada (orden de
    ``compute_element_state``) y ``base_U`` los globales de la base (el mismo
    arreglo de la base, sin copia: la energía de la base del elemento y los
    ejes de sus fuerzas internas lo leen en sus grados de libertad);
    ``equivalent_load``, su carga equivalente en la base (ejes globales;
    ``None`` sin carga distribuida).

    Con ``rows`` (las filas de la base de una familia, ``[ε_b, σ_b,
    vec(D_b)]``), la vista es **una por familia**, compartida por sus
    elementos: el registro del punto ``g`` de un elemento es la fila
    ``elem.state.elem_index·n_gp + g``, sin copia (revisión del diff de B-i,
    hallazgo 4). La vista compartida no tiene ``u_b``: cada elemento lee sus
    desplazamientos de la base en ``base_U`` (``Element._base_increment``).
    Una familia de material elástico lineal también recibe una, sin filas.
    """

    __slots__ = ("base_id", "zero_base", "capturing", "constant",
                 "material", "section", "interface", "u_b", "base_U",
                 "equivalent_load", "guard_only", "rows", "rows_n_gp", "rows_dim", "registry")

    def __init__(self, base_id: int, zero_base: bool, *, capturing: bool = True,
                 constant=None, n_points: int = 0, rows: np.ndarray | None = None,
                 rows_n_gp: int = 0, rows_dim: int | None = None, u_b=None, base_U=None,
                 equivalent_load=None, guard_only: bool = False, registry=None):
        self.base_id = int(base_id)
        self.zero_base = bool(zero_base)
        self.capturing = bool(capturing)
        self.constant = constant
        self.material = PointRecords(n_points)
        self.section = PointRecords(n_points)
        self.interface = PointRecords(n_points)
        self.rows = rows
        self.rows_n_gp = int(rows_n_gp)
        self.rows_dim = None if rows is None else (
            _dimension_of(rows.shape[1]) if rows_dim is None else int(rows_dim))
        self.u_b = None if u_b is None else np.array(u_b, dtype=np.float64, copy=True)
        self.base_U = base_U
        self.equivalent_load = (None if equivalent_load is None
                                else np.array(equivalent_load, dtype=np.float64, copy=True))
        self.guard_only = bool(guard_only)
        # Base virgen: la base del análisis (``registry_point(trial)``), que
        # dice dónde vale el registro de esfuerzos (paso C-ii del ADR 0048).
        # ``None`` en una vista suelta (pruebas): la salida lee el registro.
        self.registry = registry

    @property
    def captured(self) -> bool:
        """Base capturada sobre una etapa no lineal, con la linealización de
        cada punto (no la virgen ni la vista de guarda)."""
        return not self.zero_base and not self.guard_only

    def freeze(self) -> None:
        """Termina la captura: desde aquí los ganchos responden con la ley afín."""
        self.capturing = False

    @property
    def nbytes(self) -> int:
        """Memoria de los registros propios (no la de las filas de una familia)."""
        return self.material.nbytes + self.section.nbytes + self.interface.nbytes

    def material_record(self, elem, g: int):
        """``(ε_b, σ_b, D_b)`` del punto ``g`` del elemento, o ``None`` si el
        punto no tiene registro (su ley es elástica lineal)."""
        if self.constant is not None:
            return self.constant
        if self.rows is not None:
            row = self.rows[elem.state.elem_index * self.rows_n_gp + g]
            n = self.rows_dim
            return row[:n], row[n:2 * n], row[2 * n:].reshape(n, n)
        return self.material.get(g)

    # ------------------------------------------------------------------
    # Punto material σ–ε
    # ------------------------------------------------------------------

    def material_response(self, elem, g: int, strain, record: bool):
        vars_b = elem.state.vars[g]
        if not self.capturing:
            rec = self.material_record(elem, g)
            if rec is not None:
                sigma, D = _affine(rec, strain)
                return sigma, D, vars_b
        out = elem.material.compute_state(strain, vars_b)
        if self.capturing and record and not material_is_linear_elastic(elem.material):
            self.material.put(g, strain, out[0], out[1])
        return out

    # ------------------------------------------------------------------
    # Sección de un marco
    # ------------------------------------------------------------------

    def section_response(self, elem, g: int, e, law, record: bool):
        vars_b = elem.state.vars[g]
        if not self.capturing:
            rec = self.section.get(g)
            if rec is not None:
                s, k = _affine(rec, e)
                return s, k, vars_b
        out = law(e, vars_b)
        if self.capturing and record and not section_is_linear_elastic(elem.section):
            self.section.put(g, e, out[0], out[1])
        return out

    # ------------------------------------------------------------------
    # Ley tracción–salto
    # ------------------------------------------------------------------

    def interface_response(self, elem, g: int, jump):
        vars_b = elem.state.vars[g]
        if not self.capturing:
            rec = self.interface.get(g)
            if rec is not None:
                t, T = _affine(rec, jump)
                return t, T, vars_b
        out = elem.material.compute_traction(jump, vars_b)
        if self.capturing:
            self.interface.put(g, jump, out[0], out[1])
        return out

    def interface_energy(self, elem, g: int, jump, trial: bool):
        """Energía del modelo linealizado: ``ψ_b + t_b·Δδ + ½·Δδᵀ·T_b·Δδ``, con
        ``ψ_b`` la de la ley en el salto de la base con el estado confirmado.
        La bandera ``trial`` no interviene: el estado de prueba es ``q_b``."""
        rec = None if self.capturing else self.interface.get(g)
        if rec is None:
            vars_ = elem.state.vars_trial if trial else elem.state.vars
            return elem.material.stored_energy(jump, vars_[g])
        d_b, t_b, T_b = rec
        if np.ndim(t_b) == 0:
            psi_b = elem.material.stored_energy(d_b, elem.state.vars[g])
            dd = float(np.asarray(jump, dtype=np.float64).reshape(-1)[0]) - d_b
            return float(psi_b + t_b * dd + 0.5 * T_b * dd * dd)
        psi_b = elem.material.stored_energy(np.array(d_b), elem.state.vars[g])
        dd = np.asarray(jump, dtype=np.float64).reshape(np.shape(d_b)) - d_b
        return float(psi_b + t_b @ dd + 0.5 * dd @ (T_b @ dd))

    # ------------------------------------------------------------------
    # Componente fuera del plano (ADR 0048 punto 4)
    # ------------------------------------------------------------------

    def out_of_plane(self, elem, g: int, sigma, vars_, which: str):
        """``out_of_plane_<which>`` del punto ``g`` en el modelo linealizado.

        Con la base virgen, la fórmula del material con las variables del
        punto es exacta en todo el registro (consulta del teórico del
        2026-12-14). Con una base capturada, también si la fórmula es afín en
        ``σ``; si no, su linealización en el esfuerzo de la base,
        ``g(σ_b, q_b) + J_b·(σ − σ_b)`` con ``J_b = ∂g/∂σ`` en la base. Un
        punto sin registro tiene una ley elástica lineal (su propia
        linealización)."""
        material = elem.material
        formula = getattr(material, f"out_of_plane_{which}")
        if self.zero_base:
            return formula(sigma, vars_)
        mode = out_of_plane_linearization(material, which)
        rec = self.material_record(elem, g)
        if mode == "affine" or rec is None:
            return formula(sigma, vars_)
        if mode is None:
            raise undeclared_out_of_plane_error(material, which)
        sigma_b = np.array(rec[1], dtype=np.float64)
        value_b = formula(sigma_b, vars_)
        if value_b is None:
            return None
        J = np.asarray(getattr(material, f"out_of_plane_{which}_tangent")(sigma_b, vars_),
                       dtype=np.float64).reshape(-1)
        d_sigma = np.asarray(sigma, dtype=np.float64).reshape(-1) - sigma_b
        return float(value_b + J @ d_sigma)

    # ------------------------------------------------------------------
    # Desarrollo de Taylor en una base capturada (ADR 0048 punto 6)
    # ------------------------------------------------------------------

    def base_response(self, elem):
        """``(K_b, f_b)`` del elemento en su estado base: su evaluación en
        ``u_b`` con el estado confirmado (los ganchos dan la respuesta del
        registro, que en ``u_b`` es la de la ley), sin dejar huella en su
        estado de prueba. No se guardan (1.4 GB con 50 000 Hex20TL): se
        recalculan bajo demanda, una evaluación por elemento. ``u_b`` por su
        acceso único, ``Element._base_displacements``: la vista compartida de
        una familia no lo guarda y lo lee del campo de la base (un TL por
        lotes; paso 2 del ADR 0046)."""
        return evaluate_without_trace(elem, np.array(elem._base_displacements(), copy=True))

    def require_base(self, elem, u_e, what: str) -> None:
        """Error si ``u_e`` no son los desplazamientos de la base: ``what`` del
        elemento fuera del estado base no está disponible."""
        if self.u_b is not None and np.array_equal(np.asarray(u_e, dtype=np.float64), self.u_b):
            return
        raise ValueError(self.unavailable_message(elem, what))

    def unavailable_message(self, elem, what: str) -> str:
        """Texto del error de la vista de guarda de un elemento con estado
        propio (``OWN_STATE``) fuera de ``u_b``."""
        # Textos de hechos, sin recomendar qué hacer (Reglas §3, segunda
        # pregunta; revisión del diff de B-i, hallazgo 11).
        name = f"{type(elem).__name__}(id={elem.id})"
        return (f"{name}: {what} fuera del estado base de la etapa no lineal que continúa "
                f"este análisis de rigidez fija no está disponible. El elemento tiene "
                f"estado propio fuera de sus puntos de integración (OWN_STATE) y su "
                f"linealización en esa base no se puede formar (ADR 0048): su respuesta "
                f"sería la de la ley no lineal, no la del modelo linealizado.")

    def stored_state_message(self, elem, what: str) -> str:
        """Texto del error de una salida antigua que lee el estado guardado de
        un elemento de cinemática no lineal fuera de ``u_b`` (el diccionario
        legado ``compute_internal_forces``; paso C del ADR 0048)."""
        name = f"{type(elem).__name__}(id={elem.id})"
        return (f"{name}: {what} fuera del estado base de la etapa no lineal que continúa "
                f"este análisis de rigidez fija no está disponible: lee el estado guardado "
                f"del elemento, que es el de la base, y el elemento es de cinemática no "
                f"lineal (ADR 0048, paso C). Sus fuerzas internas (internal_forces), su "
                f"esfuerzo por punto (output_point_stresses), sus fuerzas nodales y su "
                f"energía sí lo están.")


def linearized_output_unavailable(elem, what: str, hook: str) -> ValueError:
    """Error de un elemento que no da la linealización de su salida por punto
    sobre una base capturada (``hook``: ``linearized_point_stresses`` o
    ``linearized_point_output``; ADR 0048, paso C): un error, nunca el
    esfuerzo de la base leído como el del instante."""
    return ValueError(
        f"{type(elem).__name__}(id={elem.id}): {what} del modelo linealizado de este análisis "
        f"de rigidez fija no está disponible fuera del estado en que vale su registro: el "
        f"elemento no da la linealización de sus medidas en la base del análisis ({hook}; ADR "
        f"0048, paso C). Los desplazamientos, las reacciones, las fuerzas nodales y la energía "
        f"sí lo están; en el estado base, también esta salida.")


def taylor_element_forces(elem, K_b, f_b, U_b, du_e, equivalent_load=None,
                          base_equivalent_load=None, rotate_axes: bool = True):
    """Fuerzas internas de un elemento 1D en el modelo linealizado en una base
    capturada (ADR 0048 punto 6; spec ``Frame2DEulerCorot`` §11): la
    conversión de ``f_b + K_b·Δu`` con la geometría de la base más el giro de
    sus ejes sobre las fuerzas nodales netas de la base. Es la de la
    perturbación estática (ADR 0031) y la del camino de Taylor de los
    elementos de cinemática no lineal.

    ``U_b`` es el campo global de la base (el elemento lee sus grados de
    libertad) y ``du_e`` el incremento **local** del elemento (orden de
    ``compute_element_state``): el coste no depende del tamaño del modelo
    (revisión del diff de B-i, hallazgo 1). ``equivalent_load`` es la carga
    equivalente del estado ``u_b + Δu`` y ``base_equivalent_load`` la de la
    base. Sin ``rotate_axes`` (la base virgen de un estático lineal, cuya
    cinemática es la linealizada en ``u = 0``: spec ``Quad4TL`` Q4), sin el
    giro de ejes. ``None`` si el elemento no tiene fuerzas internas
    seccionales."""
    du = np.asarray(du_e, dtype=np.float64)
    ef = elem.internal_forces_from_nodal(f_b + K_b @ du, U_b, equivalent_load)
    if ef is None or not rotate_axes:
        return ef
    rate = elem.internal_forces_axes_rate(f_b, U_b, du, base_equivalent_load)
    if rate:
        ef = dataclasses.replace(ef, components={
            c: v + rate[c] if c in rate else v for c, v in ef.components.items()})
    return ef
