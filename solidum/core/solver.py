"""Base común de los solvers, tipos de análisis y contexto de un análisis.

**Tipos de análisis** (:data:`ANALYSIS_KINDS`): lo que Solidum sabe de cada
``PIPELINE_KIND`` que declara un solver, en una sola tabla (revisión del diff
del paso 5b-i del ADR 0049, X7): si avanza en el tiempo, si da pasos, qué
resultado deja para que otro análisis lo continúe y si es térmico. Un
``PIPELINE_KIND`` nuevo se añade aquí y en el despacho de ``solidum.entry``.

**Comprobaciones de un solver con el modelo** (ADR 0049, paso 5b): lo que un
solver comprueba de sus datos frente al modelo sin calcular (el tamaño de una
condición inicial frente a los grados de libertad, la ventana de tiempo desde
el instante en que empieza, un nodo de control prescrito, más modos que
grados de libertad libres…) lo declara él mismo en
:meth:`Solver.model_problems`, que recibe un :class:`AnalysisContext`. Lo
llaman la lectura del YAML (fase vi, con el contexto que deduce del plan de
etapas sin tocar el modelo) y la red al calcular (``solidum.run*``, con el
contexto del estado real, :meth:`AnalysisContext.of_model`): un solver nuevo
obtiene la comprobación al leer redefiniendo el método, sin tocar el lector.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AnalysisKind:
    """Propiedades de un tipo de análisis (``PIPELINE_KIND``)."""
    #: Avanza en el tiempo (transitorio mecánico o térmico).
    in_time: bool
    #: Da pasos que recibe ``step_callback`` (estático o en el tiempo).
    steps: bool
    #: Clase del resultado que otro análisis puede continuar (``SolveResult``,
    #: ``TransientResult``…), o ``None`` en las perturbaciones lineales
    #: alrededor de un estado mecánico (modal, armónico, espectral), que no
    #: cambian el estado (ADR 0031).
    result: str | None
    #: Análisis del problema térmico.
    thermal: bool = False

    @property
    def changes_state(self) -> bool:
        """¿Puede cambiar el estado del modelo (y dejarlo a otro análisis)?
        Una etapa de este tipo puede ser además una perturbación (ADR 0031,
        ADR 0048 punto 8): eso lo decide el plan de etapas."""
        return self.result is not None

    @property
    def linearized(self) -> bool:
        """¿Es una perturbación lineal alrededor de un estado mecánico
        (modal, armónico, espectral)?"""
        return self.result is None


#: Los tipos de análisis que Solidum despacha (``solidum.entry``).
ANALYSIS_KINDS = {
    "static": AnalysisKind(in_time=False, steps=True, result="SolveResult"),
    "transient": AnalysisKind(in_time=True, steps=True, result="TransientResult"),
    "thermal_transient": AnalysisKind(in_time=True, steps=True,
                                      result="ThermalTransientResult", thermal=True),
    "modal": AnalysisKind(in_time=False, steps=False, result=None),
    "harmonic": AnalysisKind(in_time=False, steps=False, result=None),
    "spectrum": AnalysisKind(in_time=False, steps=False, result=None),
}


def analysis_kind(kind: str, owner: str = "") -> AnalysisKind:
    """Las propiedades del tipo de análisis ``kind``. Un ``PIPELINE_KIND``
    que Solidum no despacha es un contrato del solver roto, no un dato."""
    try:
        return ANALYSIS_KINDS[kind]
    except KeyError:  # captura: la búsqueda en la tabla; el tipo desconocido sale como contrato roto (clase C)
        where = f" en {owner}" if owner else ""
        raise ValueError(  # clase C: contrato del solver (un PIPELINE_KIND que Solidum no despacha)
            f"PIPELINE_KIND={kind!r} no reconocido{where}. Valores válidos: "
            f"{sorted(ANALYSIS_KINDS)}.") from None


@dataclass(frozen=True)
class AnalysisContext:
    """Lo que un solver necesita saber del modelo y del análisis para
    comprobar sus datos sin calcular (:meth:`Solver.model_problems`).

    Lo construyen la lectura del YAML (fase vi: con los apoyos acumulados de
    las etapas, sin aplicarlos al dominio) y la red al calcular
    (:meth:`of_model`, desde el estado real), así que un solver comprueba lo
    mismo por los dos caminos.

    Attributes
    ----------
    domain
        El modelo, numerado. Sólo se lee.
    ndof
        Grados de libertad del modelo.
    prescribed
        Pares ``(id del nodo, grado de libertad)`` prescritos en el análisis:
        los apoyos del nivel raíz más los de las etapas hasta ésta (ADR 0026
        §7).
    slaves
        Pares ``(id del nodo, grado de libertad)`` esclavos de restricciones
        lineales (``linear_constraints`` y las que crean los generadores de
        ``constraints``, como el refuerzo embebido).
    continues
        ¿Continúa el análisis otro (una etapa anterior, o ``previous``)?
    t_start
        Instante en que empieza un análisis en el tiempo: 0 sin análisis
        anterior o tras un estático; el instante final del transitorio que
        continúa. ``None`` si no se conoce (aquél tiene un problema de
        ventana de tiempo): entonces no se comprueba nada que dependa de él.
    """
    domain: Any
    ndof: int
    prescribed: frozenset
    slaves: frozenset
    continues: bool = False
    t_start: float | None = 0.0

    @property
    def free_dof_count(self) -> int:
        """Grados de libertad libres: ``ndof − |prescritos ∪ esclavos|``, el
        tamaño del sistema reducido ``Tᵀ·K·T`` (ADR 0004)."""
        return self.ndof - len(self.prescribed | self.slaves)

    @classmethod
    def of_model(cls, domain, *, previous=None) -> "AnalysisContext":
        """El contexto del estado real de ``domain`` (la red al calcular): los
        apoyos que tiene ahora (los de la etapa ya aplicados), sus
        restricciones lineales y el análisis ``previous`` que se continúa
        (su último instante si es en el tiempo)."""
        t_history = getattr(previous, "t_history", None)
        t_start = 0.0 if t_history is None or len(t_history) == 0 else float(t_history[-1])
        return cls(domain=domain, ndof=int(domain.total_dofs),
                   prescribed=prescribed_pairs(domain), slaves=slave_pairs(domain),
                   continues=previous is not None, t_start=t_start)


def prescribed_pairs(domain) -> frozenset:
    """Pares ``(id del nodo, grado de libertad)`` con apoyo o desplazamiento
    impuesto en el dominio."""
    return frozenset((nid, dof) for nid, node in domain.nodes.items()
                     for dof in node.boundary_conditions)


def slave_pairs(domain) -> frozenset:
    """Pares ``(id del nodo, grado de libertad)`` esclavos de las
    restricciones lineales del dominio."""
    return frozenset((spec["slave"][0], spec["slave"][1])
                     for spec in getattr(domain, "linear_constraints", None) or [])


class Solver:
    """Base común de los solvers (ADR 0049, paso 5b). Todo solver registrado
    deriva de ella (``SolverRegistry.REQUIRED_BASE`` rechaza otra clase al
    registrarla; lo vigila también ``tests/test_solver_construction_contract.py``);
    cada uno declara su ``PIPELINE_KIND`` (:data:`ANALYSIS_KINDS`).

    Atributos de clase:

    ``ASSEMBLES_MASS``
        El análisis ensambla la matriz de masa (o la capacidad térmica):
        la lectura comprueba entonces, una vez por archivo, que el modelo la
        tenga (materiales con ``density``, elementos con
        ``compute_mass_matrix``), con la misma función que el ensamblaje.
    ``FIELDS``
        Los campos que el solver resuelve (``MECHANICAL_FIELD``,
        ``THERMAL_FIELD`` de :mod:`solidum.core.dof_names`; ADR 0049, D13).
        Un modelo con un campo que el solver no resuelve se rechaza al leer
        y al calcular (:func:`solver_field_problem`). **Todo solver
        registrado lo declara en su propio cuerpo** (lo exige
        ``tests/test_solver_contract_sweep.py``) y una subclase no lo hereda,
        como ``FOLLOWER_LOADS``: la que cambia el algoritmo (el arco de
        longitud sobre el Newton) no resuelve en silencio los campos de su
        padre. Sin declarar (un solver de guion), el de su
        ``PIPELINE_KIND``: el térmico o el mecánico.
    """

    ASSEMBLES_MASS = False
    FIELDS: frozenset[str] | None = None

    def model_problems(self, context: AnalysisContext) -> list[str]:
        """Los problemas de los datos de este solver frente al modelo y al
        análisis (``context``), sin calcular ni cambiar nada: cada uno un
        texto con el nombre del solver delante. Por omisión, ninguno.

        Un solver que rechaza al calcular un dato que se decide con el modelo
        (un tamaño frente a ``ndof``, un nodo, un grado de libertad
        prescrito…) lo devuelve aquí con la misma función que usa al
        calcular: así la lectura del YAML lo rechaza al leer, sin calcular
        las etapas anteriores, y con el mismo texto. Encadene con
        ``super().model_problems(context)``. No debe ensamblar ni cambiar el
        modelo (lo vigila ``tests/test_solver_construction_contract.py``)."""
        return []

    def end_time(self, t_start: float) -> float | None:
        """Instante en que termina el análisis si empieza en ``t_start``, sin
        calcular: lo da al análisis que lo continúa (su ``t_start``). ``None``
        si no avanza en el tiempo o si su ventana de tiempo no es válida."""
        return None


def solver_fields(cls) -> frozenset[str]:
    """Campos que resuelve la clase de solver ``cls``: el ``FIELDS`` de su
    propio cuerpo (no el de su padre), o el de su tipo de análisis si no lo
    declara (el térmico para uno térmico, el mecánico para los demás)."""
    from solidum.core.dof_names import MECHANICAL_FIELD, THERMAL_FIELD
    declared = cls.__dict__.get("FIELDS")
    if declared is not None:
        return frozenset(declared)
    kind = analysis_kind(getattr(cls, "PIPELINE_KIND", "static"), cls.__name__)
    return frozenset({THERMAL_FIELD if kind.thermal else MECHANICAL_FIELD})


def _fields_text(fields, article: str) -> str:
    """``el problema mecánico y el problema térmico`` (``article='el'``)."""
    from solidum.core.dof_names import FIELD_NAMES
    parts = [f"{article} {FIELD_NAMES.get(f, f'campo {f!r}')}" for f in sorted(fields)]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " y " + parts[-1]


def solver_field_problem(cls, domain) -> str | None:
    """Un modelo con elementos de un campo que el solver ``cls`` no resuelve
    (ADR 0049, D13): un solver del problema mecánico sobre un modelo con
    elementos térmicos, o uno térmico sobre un modelo con elementos del
    problema mecánico. Antes, un
    ``ThetaMethodSolver`` sobre un marco daba «temperaturas» con código 0 y
    un ``NewmarkSolver`` sobre una placa térmica, una traza al calcular.
    Texto, con los solvers que admite el modelo (del registro), o ``None``.
    Lo llaman la lectura del YAML (antes de construir los solvers) y la red
    al calcular (:func:`raise_model_problems`), no ``model_problems``, que
    cada solver redefine."""
    from solidum.core.dof_names import element_fields, model_fields
    from solidum.registry import SolverRegistry
    elements = list(domain.elements.values())
    model = model_fields(elements)
    missing = model - solver_fields(cls)
    if not missing:
        return None
    kinds = sorted({type(el).__name__ for el in elements if element_fields(el) & missing})
    admitted = [n for n in SolverRegistry.names()
                if model <= solver_fields(SolverRegistry.get(n))]
    admits = (f"este modelo admite {', '.join(admitted)}." if admitted else
              "ningún solver registrado resuelve todos sus campos.")
    return (f"{cls.__name__} resuelve {_fields_text(solver_fields(cls), 'el')} y el modelo "
            f"tiene elementos {_fields_text(missing, 'del')} ({', '.join(kinds)}): {admits}")


def raise_model_problems(solver, domain, previous=None) -> None:
    """La red al calcular de :meth:`Solver.model_problems`: con el contexto
    del estado real (:meth:`AnalysisContext.of_model`), lanza los problemas
    con la marca de entrada. La llaman los puntos de entrada ``solidum.run*``
    antes de resolver y antes de ``continue_from`` (que sustituye las
    condiciones iniciales del solver por el estado anterior): comprueba los
    datos del solver tal como se construyó, como la lectura. Un solver de
    guion que no deriva de :class:`Solver` no declara comprobaciones (los
    registrados derivan todos de ella)."""
    from solidum.core.errors import InvalidParameterError
    if not isinstance(solver, Solver):
        return
    problem = solver_field_problem(type(solver), domain)
    if problem is not None:
        raise InvalidParameterError(problem)
    problems = solver.model_problems(AnalysisContext.of_model(domain, previous=previous))
    if problems:
        raise InvalidParameterError.from_problems(list(problems))
