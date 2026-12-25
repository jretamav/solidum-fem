"""Export del dominio y resultados a formato VTK (ParaView, vía ``meshio``).

Cobertura
---------
La celda VTK de cada elemento se **deriva de su contrato**, sin listas de
clases: número de nodos y dimensión espacial (``'uz' in DOF_NAMES`` en los
mecánicos, ``FLUX_DIM`` en los térmicos, ``JUMP_DIM`` en las interfaces; la
clasificación es la de ``solidum.core.point_quantity``, ADR 0043 §3).

- 2D: 3 → ``triangle``, 4 → ``quad``, 6 → ``triangle6``, 8 → ``quad8``,
  9 → ``quad9``. Cubre Tri3, Quad4, Tri6, Quad8, Quad9 y ``Quad4Thermal``
  (y cualquier elemento de un módulo de usuario con esos nodos).
- 3D: 4 → ``tetra``, 8 → ``hexahedron``, 10 → ``tetra10``,
  20 → ``hexahedron20``, 27 → ``hexahedron27``. Cubre Tet4, Hex8, Tet10,
  Hex20, Hex27 y ``Hex8Thermal``. La numeración de nodos medios del
  proyecto coincide con la de VTK (verificado contra meshio).
- Cualquier elemento de 2 nodos (trusses, cables, frames 2D/3D) → ``line``.
  No aportan campos de esfuerzo; sí sus **fuerzas internas** de extremo
  (ADR 0002), como campos por celda ``<comp>_i`` / ``<comp>_j`` (ver
  "Fuerzas internas por celda").
- Un elemento puede forzar su celda declarando ``VTK_CELL_TYPE`` como
  atributo de clase (p. ej. una cuña de 6 nodos en 3D, que la tabla
  confundiría con ``triangle6``).
- Un elemento sin celda propia por diseño (la interfaz de adherencia, que
  une los nodos de una barra con los de su anfitrión) declara
  ``VTK_EXPORT = False`` y se omite sin aviso.

Un dominio sin ninguna celda soportada lanza ``ValueError``: meshio no
puede releer un archivo sin celdas y fallar aquí es más útil que escribir
un ``.vtu`` corrupto.

Lo que se escribe es un número que aplica o «no aplica» (``NaN``), y sólo lo
primero se comprueba antes de escribir: un valor no finito donde aplica lanza
:class:`~solidum.core.nonfinite.NonFiniteOutputError` y no escribe el archivo
(ADR 0049, punto 12, paso 6a-ii; ver :class:`Column` y :class:`VtkData`).

Campos por celda (sólidos mecánicos)
------------------------------------
``Sigma_XX, Sigma_YY, Sigma_ZZ, Tau_XY, Tau_YZ, Tau_XZ, Von_Mises``,
promediados sobre los puntos de Gauss **evaluados en ``U``** vía
``compute_gauss_state`` (API canónica de los sólidos, ADR 0012). El
exportador no depende de qué solver produjo ``U`` ni de si el estado quedó
comiteado: es una función pura de ``(dominio, U)``; la historia interna
(plasticidad, daño) entra por el estado committed de cada punto de Gauss,
como en cualquier reevaluación.

En 2D la componente ``σ_zz`` la aporta el material (``out_of_plane_stress``,
por el acceso único ``Element.point_out_of_plane_stress`` o
``Family.points_out_of_plane_stress``), con la regla única de las seis
componentes de ``core/point_fields.py`` (``element_point_stresses``,
``family_point_stresses``; en un TL, ``point_stresses_from_output``):
nula en plane stress y ``≠ 0`` en plane strain, donde el Von Mises en plano
``√(σ_xx² + σ_yy² − σ_xx·σ_yy + 3τ²)`` sería el invariante equivocado. Las
componentes ``yz``/``xz`` son cero en 2D. ``Internal_State`` es el promedio
de la ``PRIMARY_STATE_VAR`` del material sobre el estado committed.

Deformación (H3, 2026-12-17): ``Epsilon_XX, Epsilon_YY, Epsilon_ZZ,
Gamma_XY, Gamma_YZ, Gamma_XZ`` (Voigt del proyecto, cortante *engineering*) y
``Epsilon_Max_Principal`` (la del tensor medio; en 2D, la del plano), sólo si el
modelo tiene sólidos (:func:`has_strain_fields`); no aplican (``NaN``) en las
demás celdas. En 2D, ``ε_zz`` la aporta el material por el mismo acceso que
``σ_zz`` (``point_out_of_plane_strain``, ``Family.points_out_of_plane_strain``):
0 en deformación plana con cualquier material (decisión del usuario del
2026-12-25), desconocida (``NaN``, fuera de banda en ``PointStrains.zz_known``)
en esfuerzo plano si el material no la da. En los elementos que convierten
su estado (TL), Almansi; en esos modelos, también Green-Lagrange (``E_*``,
``E_Gamma_*``, ``E_Max_Principal``) con las reglas del PK2 (ε en los demás
sólidos). La nube de puntos lleva los mismos campos por punto.

Camino por lotes (ADR 0014 §9)
------------------------------
Los elementos que un ``Assembler`` por lotes agrupó en familias se
evalúan **por familia** (``Family.gauss_state``: un kernel compilado sobre
todos sus puntos de Gauss, ``σ_zz`` y ``Internal_State`` por arreglos),
y sólo los elementos sin familia pasan por ``compute_gauss_state`` uno a
uno. El resultado es el mismo; el coste por elemento baja de decenas de
microsegundos a uno. Los nodos, las celdas y el suavizado nodal también
se calculan por arreglos.

Campos por celda (térmicos)
---------------------------
``Flux``: vector ``q`` [W/m²] promediado sobre los puntos de Gauss,
completado con ceros a 3 componentes.

Campos por celda (interfaces, ADR 0043 §7)
------------------------------------------
Los elementos de interfaz de espesor nulo tienen celda propia (``quad``,
``quad6``, ``wedge`` o ``hexahedron`` por ``VTK_CELL_TYPE``, degenerada si
las caras coinciden) con ``Jump_<c>`` y ``Traction_<c>``: el salto y la
tracción en los ejes locales de la interfaz, ``<c>`` en ``n``, ``s`` (2D) o
``n``, ``s1``, ``s2`` (3D), media de los puntos de integración de la celda.
``Jump_n`` es la holgura normal actual (con la inicial; en el pre-proceso,
la holgura inicial). Las variables internas escalares de la ley (presión de
contacto, daño…) van por su nombre, salvo los códigos (``STATE_CODES``,
p. ej. el régimen del contacto), que se leen por punto. Los campos de
esfuerzo de sólido valen ``NaN`` en estas celdas y las interfaces no entran
en el suavizado nodal. La adherencia barra–sólido no tiene celda
(``VTK_EXPORT = False``).

Fuerzas internas por celda (estructurales 1D)
---------------------------------------------
``N_i``, ``N_j``, ``V_i``, ``M_i``… (``Vy``, ``Vz``, ``T``, ``My``, ``Mz`` en
3D): fuerzas internas de extremo de ``internal_forces`` (ADR 0002) en ejes
locales, nodo i y nodo j, convención de Reglas.md §5. ``NaN`` en las celdas
sin esa componente. Con carga distribuida, pase
``element_forces=SolveResult.element_forces`` para que descuenten la carga
equivalente. ``Internal_State`` de un marco con sección por fibras promedia la
``PRIMARY_STATE_VAR`` sobre fibras y puntos de Gauss; las fibras de
compensación de las barras con ``displaces`` no entran
(``Section.material_point_states``).

Campos nodales
--------------
- ``Displacements``: vector 3D ``(ux, uy, uz)``; ``uz = 0`` en modelos 2D.
- ``Rotations``: ``(rx, ry, rz)``, sólo si algún nodo tiene DOF rotacional.
- ``Temperature``: escalar, sólo si algún nodo tiene el DOF ``T``.
- ``Supports`` / ``Supports_Rot``: 1.0 en cada componente con Dirichlet.
- ``External_Forces``: fuerzas nodales aplicadas ``(fx, fy, fz)``.
- ``Sigma_XX_nodal`` … ``Von_Mises_nodal``: suavizado nodal de orden 0
  (media simple sobre las celdas adyacentes) de los campos anteriores.
  Sólo promedia las celdas de **sólidos mecánicos**: ni las líneas ni los
  elementos térmicos ni las interfaces, tampoco cuando un térmico se superpone a un sólido con
  los mismos nodos (dominio multicampo ``(ux, uy, T)``, ADR 0016). Un modelo
  sin ningún sólido mecánico (sólo térmico, sólo estructural 1D) no exporta
  estos campos.

Restricciones multipunto (ADR 0004)
-----------------------------------
El exportador recibe el ``U`` completo, con los DOF esclavos ya expandidos
(``u = T·u_libre + g``), así que ``Displacements``, ``Temperature``, los
campos por celda (``Sigma_*``, ``Flux``…) y las fuerzas internas son los del
modelo resuelto también en los nodos esclavos. **Limitación del suavizado
nodal**: dos nodos coincidentes atados por una MPC (``u_s = u_m``, p. ej.
para unir mallas no conformes o pegar dos partes) siguen siendo nodos
distintos, y cada uno promedia sólo las celdas de su lado. En la interfaz
``Sigma_*_nodal`` del maestro y del esclavo difieren entre sí y del valor
del modelo con el nodo fundido (que, con el mismo número de celdas a cada
lado, es su media). Los valores por celda no se ven afectados; para leer el
esfuerzo en la interfaz, use los campos por celda o promedie a mano las dos
copias.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np

from solidum.core.dof_names import ROTATIONS as _ROTATIONAL_DOFS
from solidum.core.dof_names import element_dimension
from solidum.core.dof_names import TEMPERATURE as _TEMPERATURE_DOF
from solidum.core.dof_names import TRANSLATIONS as _TRANSLATIONAL_DOFS
from solidum.core.domain import Domain
from solidum.core.nonfinite import NonFiniteOutputError, written_places
from solidum.core.point_fields import point_strains_from_output, point_stresses_from_output
from solidum.core.point_quantity import FLUX, JUMP, has_solid_point_output, point_quantity
from solidum.core.section import Section
from solidum.logging import get_logger
from solidum.math.batch.postprocess import group_by_output_family
from solidum.math.finite_strain import max_principal_strains

try:
    import meshio
except ImportError:
    meshio = None

_log = get_logger("exporters.vtk")

# Celdas que la tabla de tipos VTK de meshio conoce y sus tablas de dimensión
# topológica y de número de nodos no (meshio 5.3.5): sin ellas, meshio no
# crea el bloque al escribir ni al leer. VTK 30 (cuadrilátero
# cuadrático–lineal: 4 vértices y los intermedios de los lados 1-2 y 3-4) es
# la celda de Interface2D6. Celda → (dimensión, nodos).
_MESHIO_MISSING_CELLS = {"quad6": (2, 6)}


def ensure_meshio_cells() -> None:
    """Completa las tablas de meshio con las celdas que usa Solidum y le
    faltan (:data:`_MESHIO_MISSING_CELLS`). Idempotente; no cambia una
    entrada que meshio ya tenga. La llaman el exportador al importarse y el
    lector de las figuras."""
    if meshio is None:
        return
    try:
        from meshio._common import num_nodes_per_cell
        from meshio._mesh import topological_dimension
    except ImportError:         # otra versión de meshio, con otra organización
        return
    for cell, (dim, n_nodes) in _MESHIO_MISSING_CELLS.items():
        topological_dimension.setdefault(cell, dim)
        num_nodes_per_cell.setdefault(cell, n_nodes)


def _check_meshio_cells(cell_types) -> None:
    """Error claro si una celda de :data:`_MESHIO_MISSING_CELLS` no quedó en
    las tablas de meshio (otra versión con otra organización interna): sin
    esto, meshio fallaría con un ``KeyError`` sin explicación."""
    needed = [c for c in cell_types if c in _MESHIO_MISSING_CELLS]
    if not needed:
        return
    try:
        from meshio._common import num_nodes_per_cell
        from meshio._mesh import topological_dimension
        ok = all(c in num_nodes_per_cell and c in topological_dimension for c in needed)
    except ImportError:
        ok = False
    if not ok:
        raise RuntimeError(
            f"VtkExporter: esta versión de meshio ({getattr(meshio, '__version__', '?')}) no sabe "
            f"escribir las celdas {needed} (Interface2D6: celda VTK 30) y Solidum no pudo "
            f"completarle las tablas (solidum.utils.vtk_exporter.ensure_meshio_cells).")


ensure_meshio_cells()

# Celda VTK por (dimensión espacial, número de nodos). Los elementos de dos
# nodos se resuelven aparte como ``line``.
_CELL_2D = {3: "triangle", 4: "quad", 6: "triangle6", 8: "quad8", 9: "quad9"}
_CELL_3D = {4: "tetra", 8: "hexahedron", 10: "tetra10",
            20: "hexahedron20", 27: "hexahedron27"}

# Nombres y orden de las seis componentes de esfuerzo exportadas.
STRESS_COMPONENT_NAMES = ("Sigma_XX", "Sigma_YY", "Sigma_ZZ",
                          "Tau_XY", "Tau_YZ", "Tau_XZ")
#: Segundo esfuerzo de Piola-Kirchhoff, en ejes de la referencia (ADR 0046
#: punto 5): sólo en los modelos con elementos que convierten su estado
#: (``point_output``, los sólidos en Lagrangiano total). En los sólidos de
#: cinemática lineal vale σ; en las demás celdas, NaN.
PK2_COMPONENT_NAMES = ("S_XX", "S_YY", "S_ZZ", "S_XY", "S_YZ", "S_XZ")
#: Deformación de los sólidos mecánicos (H3 de la validación del paso C,
#: 2026-12-17): ε en los de cinemática lineal; Almansi en los que convierten su
#: estado (TL), en ejes globales de la configuración deformada, la pareja de
#: ``Sigma_*`` (Cauchy). Cortante *engineering* ``γ = 2ε_ij`` (Voigt del
#: proyecto, el número de ``component: xy`` de la historia; decisión del usuario
#: del 2026-12-17). En 2D, ``Epsilon_ZZ`` es la del material en esfuerzo plano
#: (``out_of_plane_strain``; ``NaN`` si no la da) y 0 en deformación plana.
#: ``NaN`` en las celdas que no son de sólido. Sólo si el modelo tiene sólidos.
STRAIN_COMPONENT_NAMES = ("Epsilon_XX", "Epsilon_YY", "Epsilon_ZZ",
                          "Gamma_XY", "Gamma_YZ", "Gamma_XZ")
#: La mayor deformación principal: la de ``max_principal`` de la historia (en
#: 2D, la del plano); en la celda, la del tensor medio (como ``Von_Mises``).
STRAIN_PRINCIPAL_NAME = "Epsilon_Max_Principal"
#: Green-Lagrange, en ejes de la referencia, la pareja de ``S_*`` (PK2): sólo en
#: los modelos con elementos que convierten su estado, con sus mismas reglas
#: (en los sólidos de cinemática lineal vale ε; en las demás celdas, NaN).
GREEN_LAGRANGE_COMPONENT_NAMES = ("E_XX", "E_YY", "E_ZZ",
                                  "E_Gamma_XY", "E_Gamma_YZ", "E_Gamma_XZ")
GREEN_LAGRANGE_PRINCIPAL_NAME = "E_Max_Principal"


#: Campo por celda del VTK: 1 en los elementos de cinemática no lineal
#: (``GEOMETRICALLY_NONLINEAR``), 0 en los demás; sólo si el modelo tiene
#: alguno. Lo lee la figura de la deformada (escala real, Q7). Es un campo por
#: celda y no un dato de campo porque meshio no escribe ``field_data`` en el
#: VTU (*medido* con meshio 5.3.5; revisión del arquitecto del 2026-11-30).
GEOMETRICALLY_NONLINEAR_FIELD = "Geometrically_Nonlinear"


from solidum.core.element import converts_own_state  # noqa: E402  (contrato de core)
#: Campos nodales que puede escribir el exportador (los de un modelo concreto
#: son un subconjunto: sin giros no hay ``Rotations``...).
NODAL_FIELD_NAMES = ("Displacements", "Rotations", "Temperature", "Supports", "Supports_Rot",
                     "External_Forces", "Nodal_Mass", "Nodal_Inertia",
                     *(f"{c}_nodal" for c in STRESS_COMPONENT_NAMES), "Von_Mises_nodal")


# ---------------------------------------------------------------------------
# Clasificación de elementos
# ---------------------------------------------------------------------------

def _is_thermal(elem) -> bool:
    return point_quantity(elem).kind == FLUX


def _spatial_dim(elem) -> int:
    q = point_quantity(elem)
    if q.kind in (FLUX, JUMP):
        return int(q.dim)
    return element_dimension(elem)


def cell_type_for(elem) -> str | None:
    """Celda VTK de un elemento, o ``None`` si no hay una soportada."""
    forced = getattr(elem, "VTK_CELL_TYPE", None)
    if forced:
        return str(forced)
    n = len(elem.nodes)
    if n == 2:
        return "line"
    table = _CELL_3D if _spatial_dim(elem) == 3 else _CELL_2D
    return table.get(n)


def _is_mechanical_solid(elem) -> bool:
    # El predicado único de los lectores de las medidas de sólido por punto
    # (revisión del arquitecto del plan del acceso, hallazgo 6).
    return has_solid_point_output(elem)


def has_strain_fields(elements) -> bool:
    """Si el VTK de un modelo con ``elements`` lleva los campos de deformación
    (:data:`STRAIN_COMPONENT_NAMES`): con algún sólido mecánico con celda. La
    regla única del exportador y de la comprobación de ``element_results``."""
    return any(getattr(e, "VTK_EXPORT", True) is not False and _is_mechanical_solid(e)
               and cell_type_for(e) is not None for e in elements)


def cell_field_names(domain) -> list[str]:
    """Los campos por celda que escribe :meth:`VtkExporter.export` en un modelo
    con ``U`` (sin filtro y sin ``Geometrically_Nonlinear``, que se escribe
    siempre): la lista única que admite ``element_results`` (revisión del
    arquitecto de H3, hallazgo 1; una prueba de propiedad compara los dos
    lados en un barrido de modelos). Las componentes de las fuerzas internas
    de cada clase con fuerzas seccionales son las que declara
    (``INTERNAL_FORCE_NAMES``), sin evaluar el elemento: la lectura del
    archivo las comprueba sin calcular (ADR 0049, paso 5b)."""
    from solidum.core.element import defines_element_forces
    elements = list(domain.elements.values())
    exported = [e for e in elements
                if getattr(e, "VTK_EXPORT", True) is not False and cell_type_for(e) is not None]
    names = ["Internal_State", *STRESS_COMPONENT_NAMES, "Von_Mises"]
    if has_strain_fields(elements):
        names += [*STRAIN_COMPONENT_NAMES, STRAIN_PRINCIPAL_NAME]
    if any(converts_own_state(e) for e in elements):
        names += [*PK2_COMPONENT_NAMES, "Von_Mises_S", *GREEN_LAGRANGE_COMPONENT_NAMES,
                  GREEN_LAGRANGE_PRINCIPAL_NAME]
    if any(_TEMPERATURE_DOF in node.dofs for node in domain.nodes.values()):
        names.append("Flux")
    components: dict[type, tuple] = {}
    for e in exported:
        if defines_element_forces(e) and type(e) not in components:
            components[type(e)] = type(e).INTERNAL_FORCE_NAMES
    names += [f"{c}_{end}" for comps in components.values() for c in comps for end in ("i", "j")]
    names += [f"{p}_{c}" for e in exported if _is_interface_cell(e)
              for p in ("Jump", "Traction") for c in e.jump_components()]
    states, angles = state_variable_names(elements)
    names += [s for s in states if s not in angles]
    return list(dict.fromkeys(names))


def nodal_field_names(domain) -> list[str]:
    """Los campos nodales que escribe :meth:`VtkExporter.export` en este
    modelo, sin filtro: la lista que admite ``nodal_results`` (ADR 0049, paso
    5b; antes, la de todo campo que el exportador sabe escribir,
    ``NODAL_FIELD_NAMES``, y un campo que el modelo no tiene se omitía en
    silencio). Las mismas reglas del exportador: los giros y sus apoyos si
    algún nodo gira; la temperatura si algún nodo la tiene; las masas de nudo
    (y sus inercias, con giros) si se declaran; los esfuerzos suavizados si
    hay sólidos mecánicos con celda. Una prueba de propiedad compara los dos
    lados en un barrido de modelos."""
    nodes = list(domain.nodes.values())
    rotational = any(d in node.dofs for node in nodes for d in _ROTATIONAL_DOFS)
    names = ["Displacements"]
    if rotational:
        names.append("Rotations")
    if any(_TEMPERATURE_DOF in node.dofs for node in nodes):
        names.append("Temperature")
    names.append("Supports")
    if rotational:
        names.append("Supports_Rot")
    names.append("External_Forces")
    if getattr(domain, "nodal_masses", None):
        names.append("Nodal_Mass")
        if rotational:
            names.append("Nodal_Inertia")
    if has_strain_fields(domain.elements.values()):
        names += [f"{c}_nodal" for c in STRESS_COMPONENT_NAMES] + ["Von_Mises_nodal"]
    return names


def written_field_names(domain, nodal_vars=None, elem_vars=None) -> tuple[list[str], list[str]]:
    """``(nodales, por celda)``: los campos que escribe :meth:`VtkExporter.export`
    en este modelo con los filtros ``nodal_results`` y ``element_results``
    (``None``: todos; ``[]``: ninguno). La regla única de lo que tiene el VTK
    que dibuja una figura (ADR 0049, paso 5b): el ``field`` de una deformada
    se comprueba al leer con ella. ``Geometrically_Nonlinear`` se escribe
    siempre que el modelo tiene elementos de cinemática no lineal, aunque el
    filtro no lo pida. Una prueba de propiedad la compara con el exportador,
    con y sin filtros."""
    nodal = [n for n in nodal_field_names(domain) if nodal_vars is None or n in nodal_vars]
    cell = [c for c in cell_field_names(domain) if elem_vars is None or c in elem_vars]
    if any(getattr(e, "GEOMETRICALLY_NONLINEAR", False) for e in domain.elements.values()):
        cell.append(GEOMETRICALLY_NONLINEAR_FIELD)
    return nodal, cell


def _is_interface_cell(elem) -> bool:
    """Elemento de salto local con su registro por punto (ADR 0043 §2):
    ``JUMP`` implica ``LocalJumpElement`` (lo exige el barrido de elementos)."""
    return point_quantity(elem).kind == JUMP


# ---------------------------------------------------------------------------
# Esfuerzos por elemento
# ---------------------------------------------------------------------------

def von_mises(s: np.ndarray) -> float:
    """Esfuerzo equivalente de Von Mises de ``[σxx, σyy, σzz, τxy, τyz, τxz]``:
    :func:`von_mises_rows` de una fila. Con NumPy y no con los ``float`` de
    Python: un desbordamiento da ``inf``, que ve la comprobación de lo que se
    escribe, y no ``OverflowError`` (revisión del plan del paso 6a-ii del ADR
    0049, Y2)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return float(von_mises_rows(np.asarray(s, dtype=float).reshape(1, 6))[0])


def von_mises_rows(s: np.ndarray) -> np.ndarray:
    """:func:`von_mises` fila a fila sobre ``(n, 6)`` → ``(n,)``."""
    s = np.asarray(s, dtype=float).reshape(-1, 6)
    sxx, syy, szz = s[:, 0], s[:, 1], s[:, 2]
    txy, tyz, txz = s[:, 3], s[:, 4], s[:, 5]
    return np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (txy * txy + tyz * tyz + txz * txz)
    )


# ---------------------------------------------------------------------------
# Lo que se escribe: columnas con lo que aplica (ADR 0049, punto 12, paso 6a-ii)
# ---------------------------------------------------------------------------
#
# Cada campo escrito es una :class:`Column`: los valores y, por fila (celda,
# nodo o punto), si la fila tiene un valor que escribir. Lo que no aplica
# (una celda de otro tipo, una variable que el material no tiene, la ε_zz que
# el material no da, las fuerzas de un marco que no se conocen en un instante)
# lo declara quien lo produce y viaja así, fuera de banda, hasta aquí; se
# escribe ``NaN`` (ParaView lo muestra como hueco). Sólo lo que aplica se
# comprueba: un valor no finito ahí detiene el análisis
# (:class:`~solidum.core.nonfinite.NonFiniteOutputError`) en vez de escribir
# un archivo con infinitos. Nunca se decide qué aplica mirando ``isfinite``:
# un desbordamiento que da ``NaN`` se confundiría con el relleno (revisión del
# plan del paso 6, Z1: un marco con un apoyo de 1e308 escribe ``NaN``).


class Column(NamedTuple):
    """Un campo escrito: ``values`` ``(n,)`` o ``(n, k)`` y ``applies``
    ``(n,)`` booleano, la fila tiene un valor que escribir."""
    values: np.ndarray
    applies: np.ndarray

    @classmethod
    def everywhere(cls, values) -> "Column":
        """Todas las filas aplican."""
        values = np.asarray(values)
        return cls(values, np.ones(values.shape[0], dtype=bool))

    @classmethod
    def missing(cls, n: int, width: int | None = None) -> "Column":
        """Ninguna fila aplica (``NaN``)."""
        shape = (n,) if width is None else (n, width)
        return cls(np.full(shape, np.nan), np.zeros(n, dtype=bool))

    def written(self) -> np.ndarray:
        """Los valores que se escriben: ``NaN`` donde no aplica. Sin copiar si
        ya lo son."""
        values = np.asarray(self.values, dtype=float)
        if self.applies.all():
            return values
        off = values[~self.applies]
        if np.isnan(off).all():
            return values
        mask = self.applies.reshape((-1,) + (1,) * (values.ndim - 1))
        return np.where(mask, values, np.nan)


def concat_columns(columns) -> Column:
    """Las filas de varias :class:`Column` una tras otra."""
    columns = list(columns)
    return Column(np.concatenate([np.asarray(c.values) for c in columns]),
                  np.concatenate([np.asarray(c.applies, dtype=bool) for c in columns]))


class VtkData:
    """Lo que :class:`VtkExporter` va a escribir en un archivo VTK, antes de
    escribirlo: los puntos, las celdas y cada campo como :class:`Column`.

    Es el único constructor del ``meshio.Mesh`` del exportador (celdas y nube
    de puntos): un campo que no es una :class:`Column` es un error de
    programación, para que ningún campo N+1 se salte lo que no aplica ni la
    comprobación (revisión del plan del paso 6a-ii, Y8). :meth:`places` da lo
    no finito donde aplica; :meth:`write` escribe."""

    def __init__(self, points, cells, point_data: dict, cell_data: dict,
                 point_place, cell_place=None):
        for name, col in point_data.items():
            if not isinstance(col, Column) or col.applies.shape[0] != len(points):
                raise TypeError(  # clase C: un campo del VTK sin su máscara de lo que aplica (contrato de VtkData)
                    f"VtkData: el campo nodal {name!r} no es una Column con una fila por punto.")
        for name, cols in cell_data.items():
            if (not isinstance(cols, list) or len(cols) != len(cells)
                    or not all(isinstance(c, Column) and c.applies.shape[0] == len(conn)
                               for c, (_, conn) in zip(cols, cells))):
                raise TypeError(  # clase C: un campo del VTK sin su máscara de lo que aplica (contrato de VtkData)
                    f"VtkData: el campo por celda {name!r} no es una lista de Column, una por "
                    f"bloque de celdas y con una fila por celda.")
        self.points = points
        self.cells = cells
        self.point_data = point_data
        self.cell_data = cell_data
        self._point_place = point_place
        self._cell_place = cell_place

    def places(self, label: str) -> list:
        """``(campo, cuántos, de cuántos, primer lugar)`` de lo no finito donde
        aplica; ``label`` nombra el archivo en el campo («Sigma_XX en
        m_final.vtu»)."""
        found = written_places((f"{name} en {label}", col.values, col.applies, self._point_place)
                               for name, col in self.point_data.items())
        for name, cols in self.cell_data.items():
            n = total = offset = 0
            first = None
            for col in cols:
                block = written_places([(name, col.values, col.applies,
                                         lambda k, o=offset: self._cell_place(o + k))])
                if block:
                    _, nb, tb, fb = block[0]
                    n += nb
                    first = fb if first is None else first
                width = int(np.prod(np.shape(col.values)[1:], dtype=int))
                total += int(np.count_nonzero(col.applies)) * width
                offset += col.applies.shape[0]
            if n:
                found.append((f"{name} en {label}", n, total, first))
        return found

    def write(self, filepath) -> None:
        """Escribe ``filepath`` (``NaN`` donde no aplica)."""
        if meshio is None:
            _log.warning("La librería 'meshio' no está instalada. Omitiendo exportación VTK.")
            return
        point_data = {name: col.written() for name, col in self.point_data.items()}
        cell_data = {name: [c.written() for c in cols] for name, cols in self.cell_data.items()}
        meshio.Mesh(self.points, self.cells, point_data=point_data,
                    cell_data=cell_data or None).write(filepath)

    def checked_write(self, filepath) -> None:
        """Comprueba y escribe ``filepath``: el camino de quien exporta desde un
        guion, sin paso que citar (revisión del plan del paso 6a-ii, Y12)."""
        name = Path(filepath).name
        places = self.places(name)
        if places:
            raise NonFiniteOutputError(places, f"los resultados que se iban a escribir en {name}")
        self.write(filepath)


# ---------------------------------------------------------------------------
# Esfuerzo y deformación por punto (serie H3, 2026-12-17)
# ---------------------------------------------------------------------------
#
# Las reglas con que se forman las dos medidas de cada punto de un sólido (seis
# componentes; σ_zz y ε_zz del material en 2D; Cauchy y PK2, Almansi y
# Green-Lagrange de los TL; plano o no) son las de
# ``solidum/core/point_fields.py``. La nube de puntos las lee por el acceso
# único (``output_point_fields``: el estado con que el análisis equilibró el
# paso, con una sola evaluación del esfuerzo de salida); el VTK por celda,
# función pura de ``(dominio, U)``, las aplica a su propia reevaluación en
# ``U`` con las variables confirmadas (:func:`_element_cell_fields`,
# :func:`_family_cell_fields`, :func:`element_average_stress`).

def _strain_fields(e6, zz_known=None, names=STRAIN_COMPONENT_NAMES) -> dict:
    """Campos por punto de la nube: las seis componentes como :class:`Column`
    (la principal se calcula al final, sobre toda la nube). La ``zz`` aplica
    donde ``zz_known`` (``None``: en todos los puntos)."""
    e6 = np.asarray(e6, dtype=float)
    every = np.ones(e6.shape[0], dtype=bool)
    known = every if zz_known is None else np.asarray(zz_known, dtype=bool).reshape(-1)
    return {name: Column(e6[:, k], known if k == 2 else every) for k, name in enumerate(names)}


def _element_cell_fields(elem, U: np.ndarray):
    """``(σ medio (6,), ε medio (6,), plano, ε_zz conocida)`` de un sólido
    suelto de cinemática lineal en la celda VTK: una sola reevaluación en
    ``U`` desde el estado confirmado (``compute_gauss_state``) para el esfuerzo
    y la deformación, con la ``σ_zz`` y la ``ε_zz`` del material para la σ de
    esa misma evaluación y las variables confirmadas, también en una
    exportación de prueba (la celda es función pura de ``U``; revisiones del
    arquitecto del plan del acceso a la deformación, hallazgo 1, y del plan
    del gemelo del esfuerzo, hallazgo 3)."""
    from solidum.core.point_fields import element_point_strains, element_point_stresses
    gs = elem.compute_gauss_state(U)
    stresses = element_point_stresses(elem, gs["stress"])
    strains = element_point_strains(elem, gs["strain"], gs["stress"])
    known = strains.zz_known
    return (stresses.stress.mean(axis=0), strains.strain.mean(axis=0), strains.planar,
            True if known is None else bool(np.all(known)))


def _point_average(values: np.ndarray, n_elements: int, n_gp: int) -> np.ndarray:
    """``(n_elements, k)``: la media de los ``n_gp`` puntos de cada elemento."""
    return values.reshape(n_elements, n_gp, -1).mean(axis=1)


def _cells_known(known, n_elements: int, n_gp: int) -> np.ndarray:
    """``(n_elements,)``: la ε_zz de cada elemento se conoce en todos sus
    puntos (``known`` ``None``: en todos)."""
    if known is None:
        return np.ones(n_elements, dtype=bool)
    return np.asarray(known, dtype=bool).reshape(n_elements, n_gp).all(axis=1)


def element_average_stress(elem, U: np.ndarray | None, trial: bool = False) -> np.ndarray:
    """Esfuerzo promedio del elemento, shape ``(6,)`` en el orden de
    :data:`STRESS_COMPONENT_NAMES`. Camino por elemento.

    Evalúa ``compute_gauss_state(U)`` y promedia sobre los puntos de Gauss,
    con la regla única de las seis componentes (``element_point_stresses``:
    en 2D, ``σ_zz`` del material punto a punto con el estado confirmado de
    cada punto, como la propia reevaluación, también con ``trial``). Ceros si
    ``U`` es ``None`` o el elemento no es un sólido mecánico. Un elemento que
    convierte su propio estado lo lee del estado confirmado o, con ``trial``,
    del de prueba (el de los análisis lineales, ver :meth:`VtkExporter.export`).
    """
    out = np.zeros(6)
    if U is None or not _is_mechanical_solid(elem):
        return out
    if converts_own_state(elem):
        # Elemento que convierte su propio estado (cinemática no lineal, ADR
        # 0046 punto 5): Cauchy con σ_zz, desde el estado guardado.
        return point_stresses_from_output(elem.point_output(U, trial=trial)).stress.mean(axis=0)
    from solidum.core.point_fields import element_point_stresses
    return element_point_stresses(elem, elem.compute_gauss_state(U)["stress"]).stress.mean(axis=0)


def _element_average_flux(elem, U: np.ndarray | None) -> np.ndarray:
    out = np.zeros(3)
    if U is None:
        return out
    flux = np.asarray(elem.compute_gauss_state(U)["flux"], dtype=float)
    if flux.ndim == 2 and flux.shape[0] > 0:
        avg = flux.mean(axis=0)
        out[: avg.size] = avg
    return out


def _extract_state_scalar(sv: dict, primary_key=None) -> float:
    """Escalar representativo del dict de variables de estado de un punto.

    Prioriza ``primary_key`` (un nombre o una secuencia de nombres, en orden
    de preferencia); si no está, el primer escalar numérico.
    """
    if not isinstance(sv, dict):
        return 0.0
    keys = (primary_key,) if isinstance(primary_key, str) else tuple(primary_key or ())
    for key in keys:
        if key and key in sv:
            v = sv[key]
            if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
                return float(v)
    for v in sv.values():
        if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
            return float(v)
    return 0.0


def _flatten_states(entries):
    """Estados de punto material de ``state.vars``: los de un sólido son un
    dict por punto de Gauss; los de un marco con sección, una lista (un
    estado por fibra) por punto de Gauss."""
    for sv in entries:
        if isinstance(sv, (list, tuple)):
            yield from _flatten_states(sv)
        elif sv is not None:
            yield sv


def _state_var_avg(elem, trial: bool = False) -> float:
    """Promedio de la ``PRIMARY_STATE_VAR`` de los materiales del elemento
    sobre el estado committed (o el de prueba) de todos sus puntos
    materiales (puntos de Gauss; en un marco con sección, además, sus
    fibras)."""
    state_vars_list = getattr(getattr(elem, "state", None),
                              "vars_trial" if trial else "vars", None)
    if state_vars_list is None:
        return 0.0
    # Con sección, sólo los puntos materiales físicos: sin los estados
    # auxiliares (fibras de compensación de una FiberSection con displaces).
    section = getattr(elem, "section", None)
    if isinstance(section, Section):
        state_vars_list = [section.material_point_states(sv) for sv in state_vars_list]
    materials = elem.materials() if hasattr(elem, "materials") else []
    keys = [k for k in (getattr(m, "PRIMARY_STATE_VAR", None) for m in materials) if k]
    vals = [_extract_state_scalar(sv, keys) for sv in _flatten_states(state_vars_list)]
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def _is_number(v) -> bool:
    return isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool)


def _material_point_states(elem, trial: bool = False) -> list:
    """Estados (dicts) de los puntos materiales del elemento, committed o
    trial: uno por punto de Gauss en un sólido; en un marco con sección, sus
    fibras físicas (sin las de compensación)."""
    st = getattr(elem, "state", None)
    entries = getattr(st, "vars_trial" if trial else "vars", None)
    if entries is None:
        return []
    section = getattr(elem, "section", None)
    if isinstance(section, Section):
        entries = [section.material_point_states(sv) for sv in entries]
    return list(_flatten_states(entries))


def _unaveraged(material) -> set:
    """Variables internas escalares de ``material`` que el VTK por celda no
    promedia: ángulos (``STATE_ANGLES``) y códigos (``STATE_CODES``)."""
    return set(getattr(material, "STATE_ANGLES", ())) | set(getattr(material, "STATE_CODES", ()))


def _angle_names(elem) -> set:
    """Variables internas que el VTK por celda no promedia (ángulos y
    códigos) en los materiales del elemento."""
    materials = elem.materials() if hasattr(elem, "materials") else []
    return {n for m in materials for n in _unaveraged(m)}


def state_variable_names(elements) -> tuple[list[str], set]:
    """Variables internas escalares de los materiales de ``elements``, en el
    orden en que aparecen, y cuáles de ellas no se promedian por celda: los
    ángulos (``STATE_ANGLES``) y los códigos (``STATE_CODES``).

    Las escalares del ``STATE_SCHEMA`` de cada material (válidas antes del
    primer paso, cuando el estado de muchos materiales aún no existe) y,
    para los materiales sin esquema (interfaces), las que ya tenga el
    estado del elemento."""
    names: dict[str, None] = {}
    angles: set = set()
    seen: set = set()
    for elem in elements:
        if getattr(elem, "VTK_EXPORT", True) is False:
            continue
        materials = elem.materials() if hasattr(elem, "materials") else []
        key = (type(elem), tuple(id(m) for m in materials))
        if key in seen:
            continue
        seen.add(key)
        for m in materials:
            for k, shape in (getattr(m, "STATE_SCHEMA", None) or {}).items():
                if tuple(shape) == ():
                    names.setdefault(k, None)
        for sv in _material_point_states(elem):
            for k, v in sv.items():
                if _is_number(v):
                    names.setdefault(k, None)
        angles |= _angle_names(elem)
    return list(names), angles


def _state_cell_fields(elements, slot, conn_by_type: dict, groups: dict, loose: list,
                       names: list[str], angles: set, trial: bool = False) -> dict:
    """Promedio sobre los puntos materiales de cada variable interna escalar,
    por celda: ``{nombre: {tipo_de_celda: Column}}``, del estado confirmado (o
    del de prueba). No aplica (``NaN``) en las celdas cuyo material no tiene
    esa variable; los ángulos y los códigos no se promedian (no figuran)."""
    wanted = [n for n in names if n not in angles]
    if not wanted:
        return {}
    fields = {n: {ct: Column.missing(len(conn)) for ct, conn in conn_by_type.items()}
              for n in wanted}
    for fam, positions in groups.items():
        positions = [p for p in positions if slot[p] is not None]
        if not positions or fam.is_thermal:
            continue
        rows = {id(e): r for r, e in enumerate(fam.elements)}
        fam_rows = np.array([rows[id(elements[p])] for p in positions], dtype=np.int64)
        cell_type = slot[positions[0]][0]
        idx = np.array([slot[p][1] for p in positions], dtype=np.int64)
        fam_angles = _unaveraged(fam.material)
        schema = fam.schema
        S = (fam.state.S_trial if trial else fam.state.S_committed).reshape(
            fam.n_elements, fam.n_gp, -1)
        for k, (name, shape) in enumerate(zip(schema.names, schema.shapes)):
            if shape != () or name not in fields or name in fam_angles:
                continue
            col = fields[name][cell_type]
            col.values[idx] = S[fam_rows, :, schema.offsets[k]].mean(axis=1)
            col.applies[idx] = True
    for p in loose:
        if slot[p] is None:
            continue
        elem = elements[p]
        states = _material_point_states(elem, trial)
        if not states:
            continue
        cell_type, idx = slot[p]
        skip = _angle_names(elem)
        for name in wanted:
            if name in skip:
                continue
            vals = [float(sv[name]) for sv in states if name in sv and _is_number(sv[name])]
            if vals:
                col = fields[name][cell_type]
                col.values[idx] = sum(vals) / len(vals)
                col.applies[idx] = True
    return fields


def _internal_force_fields(elements, slot, conn_by_type: dict,
                           U: np.ndarray | None,
                           element_forces: dict | None,
                           unknown_forces=frozenset()) -> dict:
    """Fuerzas internas de extremo de los elementos estructurales 1D como
    campos por celda: ``{nombre: {tipo_de_celda: Column}}``.

    Por cada componente de :class:`~solidum.core.element_forces.ElementForces`
    (``N``, ``V``, ``M`` en los marcos 2D; ``N``, ``Vy``, ``Vz``, ``T``,
    ``My``, ``Mz`` en los 3D; ``N`` en barras y cables) hay dos campos,
    ``<comp>_i`` y ``<comp>_j``: el valor en el nodo i y en el j, en ejes
    locales y con la convención de Reglas.md §5. Las celdas que no tienen
    esa componente (sólidos, una barra en el campo ``M_i``…) no aplican
    (``NaN``), no valen cero: "no aplica" no es "vale cero".

    Fuente: ``element_forces`` (p. ej. ``SolveResult.element_forces``, que ya
    descuenta la carga distribuida) si se pasa; si no, ``internal_forces(U)``
    de cada elemento que lo implementa, sin carga equivalente (fuerzas
    nodales ``K·u``: exactas sin carga distribuida sobre el elemento). Los
    elementos de ``unknown_forces`` (ids) tienen sus campos, de las
    componentes que declaran (``INTERNAL_FORCE_NAMES``), sin valor que
    escribir: sus fuerzas no se conocen en el instante (en el tiempo, con
    carga distribuida; ADR 0036, 0044 §5).
    """
    from solidum.core.element import defines_element_forces

    if element_forces is None and U is None and not unknown_forces:
        return {}
    fields: dict[str, dict[str, Column]] = {}

    def column(name, cell_type):
        per_type = fields.setdefault(name, {})
        if cell_type not in per_type:
            per_type[cell_type] = Column.missing(len(conn_by_type[cell_type]))
        return per_type[cell_type]

    for p, elem in enumerate(elements):
        if slot[p] is None:
            continue
        cell_type, idx = slot[p]
        if elem.id in unknown_forces:
            if defines_element_forces(elem):
                for comp in type(elem).INTERNAL_FORCE_NAMES:
                    for end in ("i", "j"):
                        column(f"{comp}_{end}", cell_type)
            continue
        if element_forces is not None:
            forces = element_forces.get(elem.id)
        elif U is None or not defines_element_forces(elem):
            forces = None
        else:
            forces = elem.internal_forces(U)
        if forces is None:
            continue
        for comp, values in forces.components.items():
            values = np.asarray(values, dtype=float).reshape(-1)
            for k, end in enumerate(("i", "j")):
                col = column(f"{comp}_{end}", cell_type)
                col.values[idx] = values[k]
                col.applies[idx] = True
    return fields


def _interface_cell_fields(elements, slot, conn_by_type: dict, U: np.ndarray) -> dict:
    """Salto y tracción locales de los elementos de interfaz como campos por
    celda (ADR 0043 §7): ``{nombre: {tipo_de_celda: Column}}`` con los
    nombres ``Jump_<c>`` y ``Traction_<c>`` y ``<c>`` las componentes del
    elemento (``n``, ``s``; ``n``, ``s1``, ``s2``). Valor de la celda: la
    media de sus puntos de integración, del registro por punto
    (``interface_points``: salto de ``U``, tracción de la ley con el estado
    confirmado). No aplican en las celdas que no son de interfaz."""
    jump_fields: dict[str, dict[str, Column]] = {}
    traction_fields: dict[str, dict[str, Column]] = {}
    for p, elem in enumerate(elements):
        if slot[p] is None or not _is_interface_cell(elem):
            continue
        cell_type, idx = slot[p]
        pts = elem.interface_points(U)
        jump = np.mean([q.jump for q in pts], axis=0)
        traction = np.mean([q.traction for q in pts], axis=0)
        for k, comp in enumerate(elem.jump_components()):
            for fields, prefix, v in ((jump_fields, "Jump", jump),
                                      (traction_fields, "Traction", traction)):
                per_type = fields.setdefault(f"{prefix}_{comp}", {})
                if cell_type not in per_type:
                    per_type[cell_type] = Column.missing(len(conn_by_type[cell_type]))
                per_type[cell_type].values[idx] = v[k]
                per_type[cell_type].applies[idx] = True
    return {**jump_fields, **traction_fields}


def _family_cell_fields(fam, U: np.ndarray | None, trial: bool = False) -> dict:
    """Campos por celda de toda una familia, por arreglos, en el orden de
    ``fam.elements``: ``stress`` (esfuerzo medio ``(N, 6)``), ``flux`` (flujo
    medio ``(N, 3)``), ``state`` (``Internal_State`` ``(N,)``, del estado
    confirmado o del de prueba), ``pk2`` (PK2 medio ``(N, 6)``; ``None`` si la
    familia no convierte su estado), ``eps6`` (deformación media ``(N, 6)``:
    ε o Almansi; ``None`` en una familia térmica), ``gl6`` (Green-Lagrange
    medio ``(N, 6)``; ``None`` si no convierte su estado), ``planar`` (2D) y
    ``zz_known`` (``(N,)``: la ``ε_zz`` de la celda se conoce en todos sus
    puntos; ADR 0049, punto 12, paso 6a-ii).
    Con ``U = None`` los esfuerzos, las deformaciones y el flujo son ceros
    (como en el camino por elemento). Todo por trozos de
    ``Family.output_chunk`` elementos, dentro del presupuesto de memoria
    (revisión del arquitecto del plan del acceso a la deformación, hallazgo 2).

    Una familia que convierte su estado (TL; ADR 0046, paso 3) da Cauchy y
    PK2, Almansi y Green-Lagrange de :meth:`Family.point_output`, del estado
    guardado (o del modelo linealizado fuera de su registro). En las demás,
    una reevaluación por trozo en ``U`` desde el estado confirmado
    (:meth:`Family.gauss_state`) da el esfuerzo y la deformación, y en 2D su
    ``σ_zz`` y su ``ε_zz``, las del material para los esfuerzos de esa misma
    evaluación con las variables confirmadas, también con ``trial``: la celda
    es función pura de ``U`` (hallazgo 1). Las seis componentes, con las
    reglas únicas de ``core/point_fields.py``."""
    from solidum.core.point_fields import family_point_strains, family_point_stresses
    N = fam.n_elements
    primary = getattr(fam.material, "PRIMARY_STATE_VAR", None)
    out = {"stress": np.zeros((N, 6)), "flux": np.zeros((N, 3)),
           "state": np.zeros(N) if fam.is_thermal else fam.state_average(primary, trial),
           "pk2": None, "eps6": None if fam.is_thermal else np.zeros((N, 6)), "gl6": None,
           "planar": fam.n_sigma == 3, "zz_known": np.ones(N, dtype=bool)}
    n_gp = fam.n_gp
    step = fam.output_chunk
    if fam.converts_own_state:
        out["pk2"] = np.zeros((N, 6))
        out["gl6"] = np.zeros((N, 6))
        if U is None:
            return out
        for e0 in range(0, N, step):
            e1 = min(N, e0 + step)
            po = fam.point_output(U, np.arange(e0 * n_gp, e1 * n_gp), trial)
            st = point_stresses_from_output(po)
            out["stress"][e0:e1] = _point_average(st.stress, e1 - e0, n_gp)
            out["pk2"][e0:e1] = _point_average(st.pk2, e1 - e0, n_gp)
            ps = point_strains_from_output(po)
            out["eps6"][e0:e1] = _point_average(ps.strain, e1 - e0, n_gp)
            out["zz_known"][e0:e1] = _cells_known(ps.zz_known, e1 - e0, n_gp)
            out["gl6"][e0:e1] = _point_average(ps.green_lagrange, e1 - e0, n_gp)
        return out
    if U is None:
        return out
    for e0 in range(0, N, step):
        e1 = min(N, e0 + step)
        n = e1 - e0
        gs = fam.gauss_state(U, np.arange(e0, e1))
        if fam.is_thermal:
            avg = gs["flux"].mean(axis=1)
            out["flux"][e0:e1, : avg.shape[1]] = avg
            continue
        sig = gs["stress"]                       # (n, n_gp, n_sig)
        rows = np.arange(e0 * n_gp, e1 * n_gp)
        # Variables confirmadas (sin trial): la celda es función pura de U.
        st = family_point_stresses(fam, sig, rows)
        out["stress"][e0:e1] = _point_average(st.stress, n, n_gp)
        ps = family_point_strains(fam, gs["strain"], sig, rows)
        out["eps6"][e0:e1] = _point_average(ps.strain, n, n_gp)
        out["zz_known"][e0:e1] = _cells_known(ps.zz_known, n, n_gp)
    return out


# ---------------------------------------------------------------------------
# Exportador
# ---------------------------------------------------------------------------

class VtkExporter:
    """Exporta el dominio y los resultados a formato VTK para ParaView.

    Cada exportación se construye primero (:meth:`build`,
    :meth:`build_integration_points`: un :class:`VtkData` con cada campo y lo
    que aplica), se comprueba (lo que aplica, finito) y sólo entonces se
    escribe (ADR 0049, punto 12, paso 6a-ii). :meth:`export` y
    :meth:`export_integration_points` hacen las tres cosas; el escritor de
    resultados construye todo lo de un paso, lo comprueba junto y lo escribe
    al final."""

    def __init__(self, domain: Domain):
        self.domain = domain

    def export(self, filepath: str, U: np.ndarray | None = None,
               F_ext: np.ndarray | None = None,
               nodal_vars: list | None = None, elem_vars: list | None = None,
               element_forces: dict | None = None, trial: bool = False,
               unknown_forces=()):
        """Escribe ``filepath`` (``.vtu``, ``.vtk``… según extensión).

        Parameters
        ----------
        U, F_ext
            Campo global de la solución y de fuerzas aplicadas. ``None``
            exporta la malla sin deformar con campos nulos (pre-proceso).
        nodal_vars, elem_vars
            Filtro opcional de nombres de campos nodales / por celda. ``None``
            exporta todos los disponibles.
        element_forces
            ``{id de elemento: ElementForces}`` de los elementos
            estructurales 1D, p. ej. ``SolveResult.element_forces``, que
            descuenta la carga distribuida (peso propio, fuerza de cuerpo).
            ``None`` ⇒ se evalúa ``internal_forces(U)`` de cada elemento,
            exacto cuando no hay carga distribuida sobre él.
        trial
            Lo que se lee del estado guardado (las variables internas y el
            esfuerzo de los elementos que convierten su estado) viene del
            estado de prueba y no del confirmado: el de un integrador lineal
            en el tiempo, que evalúa los elementos en ``U`` sin confirmar
            (spec ``Quad4TL`` Q13). Lo que se reevalúa en ``U`` parte siempre
            del confirmado.
        unknown_forces
            Ids de los elementos cuyas fuerzas de extremo no se conocen (sus
            campos no aplican; ver :func:`_internal_force_fields`).

        Un valor no finito en lo que aplica lanza
        :class:`~solidum.core.nonfinite.NonFiniteOutputError` y no escribe el
        archivo.
        """
        data = self.build(U, F_ext, nodal_vars, elem_vars, element_forces, trial, unknown_forces)
        if data is not None:
            data.checked_write(filepath)

    def export_integration_points(self, filepath: str, U: np.ndarray,
                                  trial: bool = False) -> int:
        """Escribe la nube de puntos de integración (:meth:`build_integration_points`)
        tras comprobarla, y devuelve el número de puntos escritos (0: no
        escribe el archivo)."""
        data = self.build_integration_points(U, trial)
        if data is None:
            return 0
        data.checked_write(filepath)
        return len(data.points)

    def build(self, U: np.ndarray | None = None, F_ext: np.ndarray | None = None,
              nodal_vars: list | None = None, elem_vars: list | None = None,
              element_forces: dict | None = None, trial: bool = False,
              unknown_forces=()) -> VtkData | None:
        """Lo que escribe :meth:`export`, sin escribirlo (``None`` sin
        ``meshio``). La aritmética de la salida va sin avisos de NumPy: un
        desbordamiento queda en los valores y lo informa la comprobación."""
        if meshio is None:
            _log.warning("La librería 'meshio' no está instalada. Omitiendo exportación VTK.")
            return None
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return self._build(U, F_ext, nodal_vars, elem_vars, element_forces, trial,
                               frozenset(unknown_forces))

    def _build(self, U, F_ext, nodal_vars, elem_vars, element_forces, trial, unknown_forces):
        ndof = self.domain.total_dofs
        U_eval = None if U is None else np.asarray(U, dtype=float)
        if U is None:
            U = np.zeros(ndof)
        if F_ext is None:
            F_ext = np.zeros(ndof)

        def want_nodal(name):
            return nodal_vars is None or name in nodal_vars

        def want_cell(name):
            return elem_vars is None or name in elem_vars

        # --- Puntos y campos nodales directos ---------------------------------
        node_ids = list(self.domain.nodes.keys())
        node_map = {nid: i for i, nid in enumerate(node_ids)}
        n_nodes = len(node_ids)

        points = np.zeros((n_nodes, 3))
        displacements = np.zeros((n_nodes, 3))
        rotations = np.zeros((n_nodes, 3))
        temperature = np.zeros(n_nodes)
        supports = np.zeros((n_nodes, 3))
        supports_rot = np.zeros((n_nodes, 3))
        forces = np.zeros((n_nodes, 3))
        any_rotational = False
        any_temperature = False

        for nid, node in self.domain.nodes.items():
            idx = node_map[nid]
            coords = list(node.coordinates)[:3]
            points[idx, :len(coords)] = coords

            for axis, dof_name in enumerate(_TRANSLATIONAL_DOFS):
                if dof_name in node.dofs and node.dofs[dof_name] < len(U):
                    displacements[idx, axis] = U[node.dofs[dof_name]]
                    if node.dofs[dof_name] < len(F_ext):
                        forces[idx, axis] = F_ext[node.dofs[dof_name]]
                if dof_name in node.boundary_conditions:
                    supports[idx, axis] = 1.0

            for axis, dof_name in enumerate(_ROTATIONAL_DOFS):
                if dof_name in node.dofs:
                    any_rotational = True
                    if node.dofs[dof_name] < len(U):
                        rotations[idx, axis] = U[node.dofs[dof_name]]
                    if dof_name in node.boundary_conditions:
                        supports_rot[idx, axis] = 1.0

            if _TEMPERATURE_DOF in node.dofs:
                any_temperature = True
                if node.dofs[_TEMPERATURE_DOF] < len(U):
                    temperature[idx] = U[node.dofs[_TEMPERATURE_DOF]]

        # Masas de nudo (ADR 0024): masa por traslación e inercia por giro.
        nodal_masses = getattr(self.domain, "nodal_masses", None) or {}
        node_mass = np.zeros((n_nodes, 3))
        node_inertia = np.zeros((n_nodes, 3))
        for (nid, dof_name), value in nodal_masses.items():
            if nid not in node_map:
                continue
            if dof_name in _TRANSLATIONAL_DOFS:
                node_mass[node_map[nid], _TRANSLATIONAL_DOFS.index(dof_name)] = value
            elif dof_name in _ROTATIONAL_DOFS:
                node_inertia[node_map[nid], _ROTATIONAL_DOFS.index(dof_name)] = value

        # --- Celdas agrupadas por tipo -----------------------------------------
        elements = list(self.domain.elements.values())
        conn_by_type: dict[str, list[list[int]]] = {}
        ids_by_type: dict[str, list[int]] = {}
        # Por celda, si es un sólido mecánico: sólo esas celdas entran en el
        # suavizado nodal de σ (un térmico superpuesto comparte tipo de celda).
        solid_by_type: dict[str, list[bool]] = {}
        # Por celda, si es una interfaz (sin esfuerzo de sólido).
        interface_by_type: dict[str, list[bool]] = {}
        slot: list[tuple[str, int] | None] = []      # (tipo, índice en su bloque)
        for elem in elements:
            if getattr(elem, "VTK_EXPORT", True) is False:
                # Elementos sin celda propia por diseño (p. ej. la interfaz de
                # adherencia): se omiten sin aviso.
                slot.append(None)
                continue
            cell_type = cell_type_for(elem)
            if cell_type is None:
                _log.warning(
                    f"VtkExporter: elemento id={getattr(elem, 'id', '?')} de tipo "
                    f"{type(elem).__name__} con {len(elem.nodes)} nodos no tiene "
                    f"celda VTK soportada; se omite. Declare VTK_CELL_TYPE en la "
                    f"clase si corresponde a una celda válida de VTK."
                )
                slot.append(None)
                continue
            block = conn_by_type.setdefault(cell_type, [])
            block.append([node_map[n.id] for n in elem.nodes])
            ids_by_type.setdefault(cell_type, []).append(elem.id)
            solid_by_type.setdefault(cell_type, []).append(_is_mechanical_solid(elem))
            interface_by_type.setdefault(cell_type, []).append(_is_interface_cell(elem))
            slot.append((cell_type, len(block) - 1))

        if not conn_by_type:
            raise ValueError(
                "VtkExporter: ningún elemento del dominio tiene celda VTK "
                "soportada; no se escribe el archivo (meshio no puede releer "
                "una malla sin celdas)."
            )
        _check_meshio_cells(conn_by_type)

        sizes = {ct: len(c) for ct, c in conn_by_type.items()}
        state_by_type = {ct: np.zeros(n) for ct, n in sizes.items()}
        stress_by_type = {ct: np.zeros((n, 6)) for ct, n in sizes.items()}
        flux_by_type = {ct: np.zeros((n, 3)) for ct, n in sizes.items()}
        # Lo que aplica (ADR 0049, punto 12, paso 6a-ii), por la clase de cada
        # elemento y no por el camino que calcula su celda (revisión del diff,
        # J11): el esfuerzo de sólido no aplica en las interfaces; la
        # deformación, sólo en los sólidos; su ε_zz, donde el material la da
        # (deformación plana: siempre), que dice quien la calcula.
        stress_ok = {ct: ~np.asarray(interface_by_type[ct], dtype=bool) for ct in sizes}
        strain_by_type = {ct: np.full((n, 6), np.nan) for ct, n in sizes.items()}
        strain_ok = {ct: np.asarray(solid_by_type[ct], dtype=bool) for ct in sizes}
        zz_ok = {ct: np.zeros(n, dtype=bool) for ct, n in sizes.items()}
        planar_by_type = {ct: np.zeros(n, dtype=bool) for ct, n in sizes.items()}

        # --- Campos por celda: familias por arreglos, el resto por elemento ---
        groups, loose = group_by_output_family(elements)
        # PK2 y Green-Lagrange medios de las familias que convierten su estado,
        # con sus celdas (tipo e índices).
        family_converted: list[dict] = []
        for fam, positions in groups.items():
            positions = [p for p in positions if slot[p] is not None]
            if not positions:
                continue
            fields_f = _family_cell_fields(fam, U_eval, trial)
            rows = fam.member_index
            fam_rows = np.array([rows[id(elements[p])] for p in positions], dtype=np.int64)
            cell_type = slot[positions[0]][0]
            idx = np.array([slot[p][1] for p in positions], dtype=np.int64)
            stress_by_type[cell_type][idx] = fields_f["stress"][fam_rows]
            flux_by_type[cell_type][idx] = fields_f["flux"][fam_rows]
            state_by_type[cell_type][idx] = fields_f["state"][fam_rows]
            if fields_f["eps6"] is not None:
                strain_by_type[cell_type][idx] = fields_f["eps6"][fam_rows]
                zz_ok[cell_type][idx] = fields_f["zz_known"][fam_rows]
                planar_by_type[cell_type][idx] = fields_f["planar"]
            if fields_f["pk2"] is not None:
                family_converted.append({"cell_type": cell_type, "idx": idx,
                                         "pk2": fields_f["pk2"][fam_rows],
                                         "gl6": fields_f["gl6"][fam_rows],
                                         "zz": fields_f["zz_known"][fam_rows]})
        # Salida convertida de los elementos que convierten su estado (una
        # llamada por elemento para Cauchy y PK2, Almansi y Green-Lagrange, y
        # una sola conversión de cada medida; hallazgo 7 de H3).
        converted_stresses: dict = {}
        converted_strains: dict = {}
        for p in loose:
            if slot[p] is None:
                continue
            elem = elements[p]
            cell_type, idx = slot[p]
            state_by_type[cell_type][idx] = _state_var_avg(elem, trial)
            if U_eval is not None and converts_own_state(elem):
                po = elem.point_output(U_eval, trial=trial)
                converted_stresses[p] = st = point_stresses_from_output(po)
                converted_strains[p] = ps = point_strains_from_output(po)
                stress_by_type[cell_type][idx] = st.stress.mean(axis=0)
                strain_by_type[cell_type][idx] = ps.strain.mean(axis=0)
                zz_ok[cell_type][idx] = _cells_known(ps.zz_known, 1, ps.strain.shape[0])[0]
                planar_by_type[cell_type][idx] = ps.planar
            elif _is_thermal(elem):
                flux_by_type[cell_type][idx] = _element_average_flux(elem, U_eval)
            elif _is_interface_cell(elem):
                # Una interfaz no tiene esfuerzo de sólido: «no aplica», no
                # «vale cero» (comparte el tipo de celda con los sólidos).
                stress_by_type[cell_type][idx] = np.nan
            elif U_eval is not None and _is_mechanical_solid(elem):
                # Una sola evaluación para el esfuerzo y la deformación.
                (stress_by_type[cell_type][idx], strain_by_type[cell_type][idx],
                 planar_by_type[cell_type][idx], zz_ok[cell_type][idx]) = \
                    _element_cell_fields(elem, U_eval)
            else:
                stress_by_type[cell_type][idx] = element_average_stress(elem, U_eval)
                if _is_mechanical_solid(elem):
                    # Sin U (pre-proceso): deformación nula, como el esfuerzo.
                    strain_by_type[cell_type][idx] = 0.0
                    zz_ok[cell_type][idx] = True

        # PK2 (ADR 0046 punto 5): sólo si hay elementos que convierten su
        # estado; σ en los demás sólidos mecánicos; no aplica en las demás
        # celdas.
        pk2_by_type = pk2_ok = None
        if any(converts_own_state(e) for e in elements):
            solid_mask = {ct: np.asarray(solid_by_type[ct], dtype=bool) for ct in conn_by_type}
            pk2_by_type = {ct: np.where(solid_mask[ct][:, None], stress_by_type[ct], np.nan)
                           for ct in conn_by_type}
            pk2_ok = {ct: solid_mask[ct] & stress_ok[ct] for ct in conn_by_type}
            for p, elem in enumerate(elements):
                if slot[p] is None or not converts_own_state(elem):
                    continue
                cell_type, idx = slot[p]
                pk2_by_type[cell_type][idx] = (
                    converted_stresses[p].pk2.mean(axis=0) if p in converted_stresses
                    else 0.0)
                pk2_ok[cell_type][idx] = True
            # Los miembros de las familias, después (el bucle de arriba sólo
            # conoce los sueltos; revisión del arquitecto del plan del paso 3,
            # hallazgo 13).
            for fc in family_converted:
                pk2_by_type[fc["cell_type"]][fc["idx"]] = fc["pk2"]
                pk2_ok[fc["cell_type"]][fc["idx"]] = True
        # Green-Lagrange, con las reglas del PK2: ε en los demás sólidos (la
        # copia de su deformación; no aplica en las demás celdas), la de la
        # plantilla en los que convierten su estado.
        gl_by_type = gl_ok = gl_zz_ok = None
        if pk2_by_type is not None:
            gl_by_type = {ct: strain_by_type[ct].copy() for ct in conn_by_type}
            gl_ok = {ct: strain_ok[ct].copy() for ct in conn_by_type}
            gl_zz_ok = {ct: zz_ok[ct].copy() for ct in conn_by_type}
            for p, elem in enumerate(elements):
                if slot[p] is None or not converts_own_state(elem):
                    continue
                cell_type, idx = slot[p]
                if p in converted_strains:
                    ps = converted_strains[p]
                    gl_by_type[cell_type][idx] = ps.green_lagrange.mean(axis=0)
                    gl_zz_ok[cell_type][idx] = _cells_known(ps.zz_known, 1,
                                                            ps.strain.shape[0])[0]
                else:
                    gl_by_type[cell_type][idx] = 0.0
                    gl_zz_ok[cell_type][idx] = True
                gl_ok[cell_type][idx] = True
            for fc in family_converted:
                gl_by_type[fc["cell_type"]][fc["idx"]] = fc["gl6"]
                gl_ok[fc["cell_type"]][fc["idx"]] = True
                gl_zz_ok[fc["cell_type"]][fc["idx"]] = fc["zz"]

        # Las deformaciones se escriben sólo si el modelo tiene sólidos.
        has_solids = has_strain_fields(elements)

        def strain_columns(e6_by_type, ok, zz, names, principal, ct):
            """Las seis componentes y la principal mayor de la deformación
            media de las celdas de tipo ``ct`` (la principal, como
            Von_Mises, de la media de cada celda; en 2D, la del plano, que no
            usa la ε_zz)."""
            e6, rows_ok, rows_zz = e6_by_type[ct], ok[ct], zz[ct]
            planar = planar_by_type[ct]
            out = {name: Column(e6[:, k], rows_ok & rows_zz if k == 2 else rows_ok)
                   for k, name in enumerate(names)}
            out[principal] = Column(max_principal_strains(e6, planar),
                                    rows_ok & (planar | rows_zz))
            return out

        cells = []
        cell_data: dict[str, list[Column]] = {}

        def add(name, column):
            cell_data.setdefault(name, []).append(column)

        for cell_type, conn in conn_by_type.items():
            cells.append((cell_type, np.array(conn, dtype=int)))
            add("Internal_State", Column.everywhere(state_by_type[cell_type]))
            s = stress_by_type[cell_type]
            for k, name in enumerate(STRESS_COMPONENT_NAMES):
                add(name, Column(s[:, k], stress_ok[cell_type]))
            add("Von_Mises", Column(von_mises_rows(s), stress_ok[cell_type]))
            for name, column in strain_columns(strain_by_type, strain_ok, zz_ok,
                                               STRAIN_COMPONENT_NAMES, STRAIN_PRINCIPAL_NAME,
                                               cell_type).items():
                add(name, column)
            if pk2_by_type is not None:
                s2 = pk2_by_type[cell_type]
                for k, name in enumerate(PK2_COMPONENT_NAMES):
                    add(name, Column(s2[:, k], pk2_ok[cell_type]))
                add("Von_Mises_S", Column(von_mises_rows(s2), pk2_ok[cell_type]))
                for name, column in strain_columns(gl_by_type, gl_ok, gl_zz_ok,
                                                   GREEN_LAGRANGE_COMPONENT_NAMES,
                                                   GREEN_LAGRANGE_PRINCIPAL_NAME,
                                                   cell_type).items():
                    add(name, column)
            add("Flux", Column.everywhere(flux_by_type[cell_type]))

        # Lo que se escribe según el modelo y el filtro.
        keep = {"Internal_State", *STRESS_COMPONENT_NAMES, "Von_Mises"}
        if has_solids:
            keep |= {*STRAIN_COMPONENT_NAMES, STRAIN_PRINCIPAL_NAME}
        if pk2_by_type is not None:
            keep |= {*PK2_COMPONENT_NAMES, "Von_Mises_S", *GREEN_LAGRANGE_COMPONENT_NAMES,
                     GREEN_LAGRANGE_PRINCIPAL_NAME}
        if any_temperature:
            keep.add("Flux")
        cell_data = {name: cols for name, cols in cell_data.items()
                     if name in keep and want_cell(name)}

        # --- Campos nodales -------------------------------------------------
        point_data: dict[str, Column] = {}
        if want_nodal("Displacements"):
            point_data["Displacements"] = Column.everywhere(displacements)
        if any_rotational and want_nodal("Rotations"):
            point_data["Rotations"] = Column.everywhere(rotations)
        if any_temperature and want_nodal("Temperature"):
            point_data["Temperature"] = Column.everywhere(temperature)
        if want_nodal("Supports"):
            point_data["Supports"] = Column.everywhere(supports)
        if any_rotational and want_nodal("Supports_Rot"):
            point_data["Supports_Rot"] = Column.everywhere(supports_rot)
        if want_nodal("External_Forces"):
            point_data["External_Forces"] = Column.everywhere(forces)
        if nodal_masses and want_nodal("Nodal_Mass"):
            point_data["Nodal_Mass"] = Column.everywhere(node_mass)
        if nodal_masses and any_rotational and want_nodal("Nodal_Inertia"):
            point_data["Nodal_Inertia"] = Column.everywhere(node_inertia)

        # Suavizado nodal de orden 0: media simple de los sólidos mecánicos
        # adyacentes (0 en un nodo sin ninguno).
        nodal = _smooth_stress_to_nodes(n_nodes, conn_by_type, stress_by_type,
                                        solid_by_type)
        if nodal is not None:
            for k, name in enumerate(STRESS_COMPONENT_NAMES):
                if want_nodal(f"{name}_nodal"):
                    point_data[f"{name}_nodal"] = Column.everywhere(nodal[:, k])
            if want_nodal("Von_Mises_nodal"):
                point_data["Von_Mises_nodal"] = Column.everywhere(von_mises_rows(nodal))

        # --- Campos por celda de los elementos estructurales, las interfaces y
        # las variables internas -----------------------------------------------
        force_fields = _internal_force_fields(elements, slot, conn_by_type,
                                              U_eval, element_forces, unknown_forces)
        # Salto y tracción de las interfaces; sin U (pre-proceso), los de
        # U = 0: el salto normal es la holgura inicial.
        interface_fields = _interface_cell_fields(elements, slot, conn_by_type, U)
        for name, per_type in {**force_fields, **interface_fields}.items():
            if want_cell(name):
                cell_data[name] = [per_type.get(ct, Column.missing(len(conn)))
                                   for ct, conn in conn_by_type.items()]
        # Variables internas escalares de los materiales, por su nombre.
        state_names, angle_names = state_variable_names(elements)
        if any(want_cell(n) for n in state_names):
            state_fields = _state_cell_fields(elements, slot, conn_by_type, groups, loose,
                                              state_names, angle_names, trial)
            for name, per_type in state_fields.items():
                if want_cell(name) and name not in cell_data:
                    cell_data[name] = [per_type[ct] for ct in conn_by_type]

        # El dibujo lee sólo los archivos (ADR 0039): el VTK declara qué
        # elementos son de cinemática no lineal; con alguno, la deformada se
        # dibuja a escala real con ``scale: auto`` (decisión del usuario del
        # 2026-11-30, spec Quad4TL Q7). Se escribe aunque ``element_results``
        # no lo pida: es un dato del modelo para las figuras.
        if any(getattr(e, "GEOMETRICALLY_NONLINEAR", False) for e in elements):
            flags = {ct: np.zeros(len(conn)) for ct, conn in conn_by_type.items()}
            for p, elem in enumerate(elements):
                if slot[p] is not None and getattr(elem, "GEOMETRICALLY_NONLINEAR", False):
                    flags[slot[p][0]][slot[p][1]] = 1.0
            cell_data[GEOMETRICALLY_NONLINEAR_FIELD] = [Column.everywhere(flags[ct])
                                                        for ct in conn_by_type]
        cell_ids = np.concatenate([np.asarray(ids_by_type[ct]) for ct in conn_by_type])
        return VtkData(points, cells, point_data, cell_data,
                       lambda k: f"el nodo {node_ids[k]}",
                       lambda k: f"el elemento {cell_ids[k]}")

    def build_integration_points(self, U: np.ndarray, trial: bool = False) -> VtkData | None:
        """Los valores en cada punto de integración de los sólidos mecánicos y
        de las interfaces como una nube de puntos (celdas ``vertex``), sin
        escribirlos (``None``: ningún punto, o sin ``meshio``).

        Por punto: ``Displacements`` (``N(ξ)·u_e``, para deformar la nube en
        ParaView; en una interfaz, el de la cara A, donde está el punto),
        ``Element_Id``, ``Point`` (número del punto en su elemento, desde 1),
        las seis componentes de esfuerzo y ``Von_Mises`` (sólidos), las de
        la deformación y su principal mayor (sólidos; :data:`STRAIN_COMPONENT_NAMES`;
        en un modelo con elementos que convierten su estado, también PK2 y
        Green-Lagrange, con las reglas del VTK por celda), el salto
        y la tracción locales ``Jump_<c>`` y ``Traction_<c>`` (interfaces,
        ADR 0043 §7) y **todas** las variables internas escalares del
        material, también los ángulos (``STATE_ANGLES``) y los códigos
        (``STATE_CODES``), con su nombre; no aplican (``NaN``) donde el
        elemento no tiene esa magnitud. Las posiciones son las de la geometría
        de referencia. Los valores son los del estado con que el análisis
        equilibró el paso: el confirmado (``trial=True``: el de prueba, en un
        análisis lineal que no confirma estado), los mismos que lee la
        historia (ADR 0038); el salto sale de ``U``.
        """
        if meshio is None:
            _log.warning("La librería 'meshio' no está instalada. Omitiendo exportación VTK.")
            return None
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return self._build_points(np.asarray(U, dtype=float), trial)

    def _build_points(self, U, trial):
        exported = [e for e in self.domain.elements.values()
                    if getattr(e, "VTK_EXPORT", True) is not False]
        elements = [e for e in exported if _is_mechanical_solid(e)]
        interfaces = [e for e in exported if _is_interface_cell(e)]
        names, _ = state_variable_names(elements + interfaces)
        blocks: list[_PointBlock] = []
        groups, loose = group_by_output_family(elements)
        for fam, positions in groups.items():
            if fam.is_thermal:
                continue
            blk = _family_points(fam, [elements[p] for p in positions], U, trial, names)
            if blk is not None:
                blocks.append(blk)
        for p in loose:
            elem = elements[p]
            blk = _element_points(elem, U, trial, names)
            if blk is None:
                continue
            if converts_own_state(elem):
                blk = _converted_points(elem, blk, U, trial)
            blocks.append(blk)
        blocks.extend(_interface_points(el, U, trial, names) for el in interfaces)
        if not blocks:
            return None
        if any(PK2_COMPONENT_NAMES[0] in b.fields for b in blocks):
            # Modelo con elementos que convierten su estado (ADR 0046 punto 5):
            # PK2, Green-Lagrange y ángulos de la deformada también en los
            # demás puntos, donde coinciden con σ, con ε y con el ángulo del
            # material (no aplican en las interfaces, sin esfuerzo ni
            # deformación de sólido).
            angle_names = sorted({f for b in blocks for f in b.fields if f.endswith("_current")})
            for b in blocks:
                if PK2_COMPONENT_NAMES[0] in b.fields:
                    continue
                for k, comp in enumerate(PK2_COMPONENT_NAMES):
                    b.fields[comp] = Column(b.sig.values[:, k], b.sig.applies)
                b.fields["Von_Mises_S"] = Column(von_mises_rows(b.sig.values), b.sig.applies)
                if STRAIN_COMPONENT_NAMES[0] in b.fields:
                    for src, dst in zip(STRAIN_COMPONENT_NAMES, GREEN_LAGRANGE_COMPONENT_NAMES):
                        b.fields[dst] = b.fields[src]
                for f in angle_names:
                    base = f[: -len("_current")]
                    if base in b.values:
                        b.fields[f] = b.values[base]
        pos = np.vstack([_pad_columns(b.X) for b in blocks])
        n = pos.shape[0]
        sig = concat_columns(b.sig for b in blocks)
        ids = np.concatenate([b.ids for b in blocks])
        point = np.concatenate([b.point for b in blocks])
        point_data = {"Displacements": Column.everywhere(np.vstack([_pad_columns(b.disp)
                                                                    for b in blocks])),
                      "Element_Id": Column.everywhere(ids.astype(float)),
                      "Point": Column.everywhere(point.astype(float))}
        for k, comp in enumerate(STRESS_COMPONENT_NAMES):
            point_data[comp] = Column(sig.values[:, k], sig.applies)
        point_data["Von_Mises"] = Column(von_mises_rows(sig.values), sig.applies)
        extra = list(dict.fromkeys(f for b in blocks for f in b.fields))
        for field in extra:
            point_data[field] = concat_columns(b.fields.get(field, Column.missing(len(b.ids)))
                                               for b in blocks)
        # La principal mayor de cada deformación, sobre toda la nube en una
        # llamada (en 2D, la del plano, que no usa la ε_zz: la bandera de
        # PointStrains).
        planar = np.concatenate([np.full(len(b.ids), b.planar, dtype=bool) for b in blocks])
        for comps, principal in ((STRAIN_COMPONENT_NAMES, STRAIN_PRINCIPAL_NAME),
                                 (GREEN_LAGRANGE_COMPONENT_NAMES, GREEN_LAGRANGE_PRINCIPAL_NAME)):
            if comps[0] in point_data:
                e6 = np.column_stack([point_data[c].values for c in comps])
                applies = point_data[comps[0]].applies & (planar | point_data[comps[2]].applies)
                point_data[principal] = Column(max_principal_strains(e6, planar), applies)
        for name in names:
            point_data.setdefault(name, concat_columns(b.values[name] for b in blocks))
        cells = [("vertex", np.arange(n, dtype=int).reshape(-1, 1))]
        return VtkData(pos, cells, point_data, {},
                       lambda k: f"el punto {int(point[k])} del elemento {int(ids[k])}")


def _pad_columns(a: np.ndarray) -> np.ndarray:
    """``(n, d)`` → ``(n, 3)`` con ceros."""
    a = np.asarray(a, dtype=float)
    out = np.zeros((a.shape[0], 3))
    out[:, :a.shape[1]] = a
    return out


class _PointBlock(NamedTuple):
    """Los puntos de un elemento (o de los miembros de una familia) en la nube:
    posiciones, desplazamientos, esfuerzo ``(n, 6)``, ids, número del punto,
    variables internas y campos adicionales (:class:`Column`) y si la
    deformación es la del plano."""
    X: np.ndarray
    disp: np.ndarray
    sig: Column
    ids: np.ndarray
    point: np.ndarray
    values: dict
    fields: dict
    planar: bool


def _state_columns(states, n_gp: int, names: list[str]) -> dict:
    """``{variable: Column}`` de los estados (dicts) de ``n_gp`` puntos: aplica
    donde el estado del punto tiene esa variable escalar."""
    values = {}
    for name in names:
        col = Column.missing(n_gp)
        for g in range(n_gp):
            sv = states[g] if states is not None else None
            if isinstance(sv, dict) and name in sv and _is_number(sv[name]):
                col.values[g] = float(sv[name])
                col.applies[g] = True
        values[name] = col
    return values


def _interface_points(elem, U: np.ndarray, trial: bool, names: list[str]) -> _PointBlock:
    """Bloque de la nube de puntos de un elemento de interfaz: salto de
    ``U``, tracción y variables de la ley del estado confirmado (o de
    prueba), sin esfuerzo de sólido (no aplica)."""
    u_e = np.asarray(elem.get_local_displacements(U), dtype=float)
    X = np.asarray(elem.positions, dtype=float)
    n_gp = X.shape[0]
    side_a = getattr(elem, "side_a_displacements", None)
    disp = side_a(u_e) if side_a is not None else np.zeros_like(X)
    st = elem.state
    jumps = np.asarray(elem.jumps(u_e), dtype=float)
    # Acceso único (ADR 0048, paso C): fuera de una base capturada, la del
    # modelo linealizado en U.
    tractions = np.array(elem.output_point_stresses(U, trial))
    states = st.vars_trial if trial else st.vars
    fields = {}
    comps = elem.jump_components()
    for prefix, v in (("Jump", jumps), ("Traction", tractions)):
        for k, comp in enumerate(comps):
            fields[f"{prefix}_{comp}"] = Column.everywhere(v[:, k])
    return _PointBlock(X, disp, Column.missing(n_gp, 6), np.full(n_gp, elem.id),
                       np.arange(1, n_gp + 1), _state_columns(states, n_gp, names), fields,
                       False)


def _gauss_displacements(Nf: np.ndarray, u_nodes: np.ndarray) -> np.ndarray:
    """``u(ξ_g) = Σ_a N_a(ξ_g)·u_a``: ``(…, n_gp, n_dof_nodo)``."""
    return np.einsum("gn,...nd->...gd", Nf, u_nodes)


def _family_points(fam, members: list, U: np.ndarray, trial: bool,
                   names: list[str]) -> _PointBlock | None:
    """Bloque de la nube de puntos con los elementos ``members`` de una
    familia, por arreglos, con sus campos adicionales: en una familia que
    convierte su estado (TL; ADR 0046, paso 3), Cauchy en lugar del esfuerzo
    guardado, PK2 y los ángulos de la deformada, como
    :func:`_converted_points` por elemento."""
    Nf = fam.gauss_shape_functions()
    if Nf is None:
        return None
    index = fam.member_index
    rows_e = np.array([index[id(e)] for e in members], dtype=np.int64)
    n_gp = fam.n_gp
    X = fam.gauss_points_global(rows_e).reshape(-1, fam.spatial_dim)
    dof_names = tuple(fam.element_class.DOF_NAMES)
    n_per_node = len(dof_names)
    # Sólo las traslaciones (un elemento multicampo lleva también T).
    trans = [k for k, d in enumerate(dof_names) if d in _TRANSLATIONAL_DOFS]
    u_nodes = U[fam.dof_indices[rows_e]].reshape(len(rows_e), fam.n_nodes, n_per_node)
    disp = _gauss_displacements(Nf, u_nodes[:, :, trans]).reshape(-1, len(trans))
    st = fam.state
    rows = (rows_e[:, None] * n_gp + np.arange(n_gp)[None, :]).reshape(-1)
    S = (st.S_trial if trial else st.S_committed)[rows]
    converted = None
    if fam.converts_own_state:
        # La nube TL necesita F (ángulos de la deformada): su point_output, una
        # vez, y las conversiones de las dos medidas.
        converted = fam.point_output(U, rows, trial)
        stresses = point_stresses_from_output(converted)
    else:
        # Acceso único de las dos medidas por familias (serie H3), con una
        # evaluación del esfuerzo de salida, por trozos dentro del presupuesto
        # de memoria.
        fields_pf = fam.output_point_fields(U, rows, trial, stresses=True, strains=True)
        stresses, strains = fields_pf.stress_measures, fields_pf.strain_measures
    ids = np.repeat([e.id for e in members], n_gp)
    point = np.tile(np.arange(1, n_gp + 1), len(members))
    schema = fam.schema
    values = {}
    for name in names:
        col = Column.missing(len(rows))
        if name in schema.names:
            k = schema.names.index(name)
            if schema.shapes[k] == ():
                col = Column.everywhere(S[:, schema.offsets[k]].astype(float))
        values[name] = col
    if converted is None:
        fields, planar = _strain_fields(strains.strain, strains.zz_known), strains.planar
    else:
        fields, planar = _converted_fields(converted, stresses, values, members[0].materials())
    return _PointBlock(X, disp, Column.everywhere(stresses.stress), ids, point, values, fields,
                       planar)


def _converted_points(elem, blk: _PointBlock, U: np.ndarray, trial: bool) -> _PointBlock:
    """Bloque de un elemento que convierte su estado (ADR 0046 punto 5): Cauchy
    en lugar del esfuerzo guardado, y los campos de :func:`_converted_fields`."""
    out = elem.point_output(U, trial=trial)
    stresses = point_stresses_from_output(out)
    fields, planar = _converted_fields(out, stresses, blk.values, elem.materials())
    return blk._replace(sig=Column.everywhere(stresses.stress), fields=fields, planar=planar)


def _converted_fields(out: dict, stresses, values: dict, materials) -> tuple[dict, bool]:
    """``(campos, plano)`` de la nube de puntos de un elemento (o de los
    miembros de una familia) que convierte su estado, desde su ``point_output``
    ``out`` y su esfuerzo ya convertido ``stresses`` (``PointStresses``):
    Almansi (``Epsilon_*``, ``Gamma_*`` y su principal), PK2 (``S_*``,
    ``Von_Mises_S``), Green-Lagrange (``E_*`` y su principal) y el ángulo de
    cada ``STATE_ANGLES`` de sus materiales en la configuración deformada
    (``<ángulo>_current``; decisión del usuario del 2026-11-30, Q11), que
    aplica donde aplica el ángulo guardado."""
    strains = point_strains_from_output(out)
    fields = _strain_fields(strains.strain, strains.zz_known)
    pk2 = stresses.pk2
    fields.update({comp: Column.everywhere(pk2[:, k]) for k, comp in enumerate(PK2_COMPONENT_NAMES)})
    fields["Von_Mises_S"] = Column.everywhere(von_mises_rows(pk2))
    fields.update(_strain_fields(strains.green_lagrange, strains.zz_known,
                                 GREEN_LAGRANGE_COMPONENT_NAMES))
    for material in materials:
        kinds = getattr(material, "STATE_ANGLE_KINDS", {}) or {}
        for name in getattr(material, "STATE_ANGLES", ()):
            if name in values:
                # Cada ángulo declara su tipo (lo exige el barrido de materiales).
                fields[f"{name}_current"] = _current_angle_column(out["F"], values[name],
                                                                  kinds[name])
    return fields, strains.planar


def _current_angle_column(F, angle: Column, kind: str) -> Column:
    """El ángulo en la deformada de ``angle`` donde aplica; sólo en los
    puntos con ``F`` y ángulo finitos (un desbordamiento queda ``NaN`` donde
    aplica y lo informa la comprobación, sin invertir una ``F`` no finita)."""
    from solidum.math.finite_strain import current_angle
    F = np.asarray(F, dtype=float)
    theta = np.asarray(angle.values, dtype=float)
    out = np.full(theta.shape[0], np.nan)
    ok = (angle.applies & np.isfinite(theta)
          & np.isfinite(F.reshape(F.shape[0], -1)).all(axis=1))
    if ok.any():
        out[ok] = current_angle(F[ok], theta[ok], kind)
    return Column(out, angle.applies)


def _element_points(elem, U: np.ndarray, trial: bool, names: list[str]) -> _PointBlock | None:
    """Bloque de la nube de puntos de un elemento sin familia, con sus campos
    de deformación (los de un elemento que convierte su estado los pone
    :func:`_converted_points`)."""
    pts = getattr(elem, "points", None)
    if pts is None:
        return None
    pts = np.asarray(pts, dtype=float)
    pts = pts.reshape(pts.shape[0], -1)
    Nf = elem.batch_shape_functions(pts)
    st = getattr(elem, "state", None)
    if Nf is None or st is None:
        return None
    states = st.vars_trial if trial else st.vars
    n_gp = st.num_ip
    if n_gp != Nf.shape[0]:
        return None
    dim = pts.shape[1]
    coords = np.asarray(elem.get_coordinate_matrix(ndim=dim), dtype=float)
    X = Nf @ coords
    trans = [d for d in _TRANSLATIONAL_DOFS[:dim]]
    u_nodes = np.array([[U[nd.dofs[d]] if d in nd.dofs else 0.0 for d in trans]
                        for nd in elem.nodes])
    disp = Nf @ u_nodes
    sig = np.zeros((n_gp, 6))
    fields, planar = {}, False
    if not converts_own_state(elem):
        # Las medidas de quien convierte su estado las pone _converted_points
        # (revisión del plan del paso C, hallazgo 5); las de los demás, por el
        # acceso único de las dos medidas (serie H3), con una evaluación del
        # esfuerzo de salida: fuera de una base capturada, la del modelo
        # linealizado en U (ADR 0048, paso C).
        fields_pf = elem.output_point_fields(U, trial, stresses=True, strains=True)
        sig = fields_pf.stress_measures.stress
        strains = fields_pf.strain_measures
        fields, planar = _strain_fields(strains.strain, strains.zz_known), strains.planar
    return _PointBlock(X, disp, Column.everywhere(sig), np.full(n_gp, elem.id),
                       np.arange(1, n_gp + 1), _state_columns(states, n_gp, names), fields,
                       planar)


def _smooth_stress_to_nodes(n_nodes: int, conn_by_type: dict, stress_by_type: dict,
                            solid_by_type: dict):
    """Promedio nodal de las seis componentes de σ sobre las celdas de
    sólidos mecánicos adyacentes (``solid_by_type[tipo][k]`` verdadero).

    Devuelve ``(n_nodes, 6)``, o ``None`` si el dominio no tiene ninguna
    celda de sólido mecánico. Las líneas (barras, cables, marcos) y los
    elementos térmicos no participan, tampoco cuando un térmico comparte el
    tipo de celda y los nodos con un sólido mecánico (dominio multicampo
    ``(ux, uy, T)`` del ADR 0016): su ``σ`` es nulo por construcción y
    promediarlo dividiría el esfuerzo nodal por el número de capas. Un nodo
    sin ningún sólido mecánico adyacente vale cero.
    """
    acc = np.zeros((n_nodes, 6))
    cnt = np.zeros(n_nodes, dtype=np.int64)
    has_data = False
    for cell_type, conn_list in conn_by_type.items():
        solid = np.asarray(solid_by_type.get(cell_type, ()), dtype=bool)
        if not solid.any():
            continue
        has_data = True
        conn = np.asarray(conn_list, dtype=np.int64)          # (n_cells, n_por_celda)
        s = np.asarray(stress_by_type[cell_type], dtype=float)  # (n_cells, 6)
        if not solid.all():
            conn, s = conn[solid], s[solid]
        n_per = conn.shape[1]
        np.add.at(acc, conn.ravel(), np.repeat(s, n_per, axis=0))
        cnt += np.bincount(conn.ravel(), minlength=n_nodes)
    if not has_data:
        return None
    mask = cnt > 0
    acc[mask] /= cnt[mask][:, None]
    return acc
