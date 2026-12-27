# solidum_fem/solidum/core/dof_names.py
"""Nombres de los grados de libertad mecánicos: convención única del programa.

Los elementos declaran sus grados de libertad por nombre (``DOF_NAMES``) y el
resto del programa los reconoce por ese nombre: los modos de cuerpo rígido
(ADR 0018), la descripción de mecanismos (ADR 0019), la exportación VTK y las
masas de nudo (ADR 0024). Antes cada uno guardaba su propia copia de estas
tuplas; aquí viven una sola vez.

Cualquier otro nombre es un campo escalar sin significado mecánico; el del
problema térmico es :data:`TEMPERATURE`.
"""

#: Traslaciones según ``x``, ``y``, ``z``.
TRANSLATIONS: tuple[str, ...] = ("ux", "uy", "uz")
#: Giros alrededor de ``x``, ``y``, ``z`` (regla de la mano derecha).
ROTATIONS: tuple[str, ...] = ("rx", "ry", "rz")
#: Todos los grados de libertad mecánicos.
MECHANICAL: frozenset[str] = frozenset(TRANSLATIONS + ROTATIONS)
#: Orden de las seis componentes de un movimiento (o de una fuerza) en 3D:
#: traslaciones y giros según x, y, z.
MECHANICAL_ORDER: tuple[str, ...] = TRANSLATIONS + ROTATIONS
#: Grado de libertad del problema térmico (Etapa 8).
TEMPERATURE: str = "T"


def translation_dims(nodes) -> int:
    """Dimensión del espacio de traslaciones de un conjunto de nodos: 3 si
    alguno tiene ``uz``, 2 en otro caso."""
    return 3 if any(TRANSLATIONS[2] in n.dofs for n in nodes) else 2


# ---------------------------------------------------------------------------
# Campos de un modelo (ADR 0049, D13)
# ---------------------------------------------------------------------------
# Un modelo resuelve uno o varios campos, que dicen sus grados de libertad: el
# mecánico (desplazamientos y giros) y el térmico (temperatura). Es la regla
# única de la física de un modelo: la usan la comprobación de los solvers
# (``solidum.core.solver.solver_field_problem``), la base de los análisis de
# rigidez fija y la opción de cinemática de malla.

#: Campo del problema mecánico.
MECHANICAL_FIELD: str = "mechanical"
#: Campo del problema térmico.
THERMAL_FIELD: str = "thermal"

#: Los campos, con su nombre en los textos. Un campo nuevo (la presión de un
#: elemento mixto u-p, la deformación no local de un daño con gradiente) se
#: añade aquí y en :data:`DOF_FIELDS`; el solver que lo resuelva lo declara en
#: su ``FIELDS`` (revisión del diff del paso 6b-iii-b del ADR 0049, AD2).
FIELD_NAMES: dict[str, str] = {MECHANICAL_FIELD: "problema mecánico",
                               THERMAL_FIELD: "problema térmico"}

#: El campo de cada grado de libertad: la tabla única. Un elemento con un grado
#: de libertad que no está aquí no tendría ningún solver: lo rechaza el barrido
#: de contrato de elementos, con este lugar.
DOF_FIELDS: dict[str, str] = {**{d: MECHANICAL_FIELD for d in MECHANICAL_ORDER},
                              TEMPERATURE: THERMAL_FIELD}


def dof_field(dof: str) -> str:
    """Campo al que pertenece el grado de libertad ``dof`` (:data:`DOF_FIELDS`);
    uno que no está en la tabla es su propio campo, que ningún solver
    resuelve (el barrido de elementos lo rechaza antes)."""
    return DOF_FIELDS.get(dof, dof)


def element_fields(element) -> frozenset[str]:
    """Campos de un elemento (o de una clase de elemento), de sus
    ``DOF_NAMES``."""
    return frozenset(dof_field(d) for d in getattr(element, "DOF_NAMES", ()))


def model_fields(elements) -> frozenset[str]:
    """Campos de un conjunto de elementos (los de un modelo)."""
    out: set[str] = set()
    for element in elements:
        out |= element_fields(element)
    return frozenset(out)
