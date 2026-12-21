"""Marcas comunes de los errores con explicación para quien usa el modelo:
la entrada inválida (ADR 0049, punto 2) y el análisis detenido (ADR 0036,
punto 6); y la señal del iterado no admisible (ADR 0049, punto 11).

Módulo hoja, sin dependencias, para que cualquier capa (álgebra lineal,
cargas, solvers, materiales, elementos) marque sus errores sin ciclos de
importación.
"""
from __future__ import annotations


class ModelInputError(Exception):
    """El modelo tiene un dato inválido: lo que se decide con los datos, sin
    calcular (clase A de la regla del ADR 0049, punto 1). Llegue por el YAML
    o por un guion de Python, un valor inválido lleva esta marca; el mal uso
    del API (objetos del tipo equivocado, llamadas fuera de orden) no.

    ``python -m solidum`` explica estos errores sin traza de Python y termina
    con el código 2, sin lista de tipos que ampliar a mano. Si el error se
    descubre ya calculando (una etapa posterior), no se escriben los
    resultados parciales (``OutputWriter.finish_stopped``): con un dato
    inválido no hay resultado que conservar.

    Gemela de :class:`AnalysisStoppedError`: un error concreto la hereda
    **además** de la clase de Python que describe su naturaleza.
    """


class InvalidParameterError(ModelInputError, ValueError):
    """Dato inválido del constructor de un componente: un parámetro fuera de
    su dominio, de tipo equivocado, no finito, que falta o que el componente
    no admite (lo comprueba el gancho del registro a partir de la firma
    anotada, :mod:`solidum.core.parameters`), o una combinación que el
    constructor rechaza (parámetros que se cruzan o fuera de su rango,
    material incompatible con el elemento, número de nodos).

    Hereda de ``ValueError`` porque es lo que capturan los guiones y las
    pruebas de los constructores. ``problems`` es la lista de textos de la
    llamada (uno por parámetro); ``python -m solidum`` la muestra numerada.

    **El componente lo pone el registro, no el texto** (ADR 0049, punto 4):
    el envoltorio del constructor de una clase registrada (y de un primitivo
    validado, y su ``from_yaml``) ubica el error con :meth:`locate` y le
    antepone ``Quad4(id=12): ``. Quien lanza el error no escribe el nombre
    del objeto que se construye; sí nombra el objeto **ajeno** del que habla
    (un método del material llamado desde el constructor del elemento:
    ``Quad4(id=12): IsotropicDamageCrackBand2D: la longitud …``). Un
    componente construido dentro de otro queda encadenado:
    ``IsotropicDamage2D: Elastic2D: nu …``.
    """

    def __init__(self, message: str, problems: list[str] | None = None):
        self._raw = list(problems) if problems else [message]
        self._labels: list[str] = []     # del más externo al más interno
        # El objeto (o la clase) más externo, por su identidad y su tipo, no
        # por referencia: el error no retiene ni serializa un objeto a medio
        # construir (revisión del diff del paso 2b, Q4). Mientras el error
        # viaja, el objeto sigue vivo (lo retiene la traza): la identidad no
        # se reutiliza.
        self._owner_id: int | None = None
        self._owner_type_id: int | None = None
        self.problems = list(self._raw)
        super().__init__(message)

    @property
    def located(self) -> bool:
        """¿Lleva ya un componente o un contexto delante?"""
        return bool(self._labels)

    def locate(self, label: str, owner) -> "InvalidParameterError":
        """Antepone el componente ``label`` si el error no viene ya de
        ``owner`` (el objeto que se construye; en ``from_yaml``, la clase).
        Devuelve ``self`` para relanzarlo. Una cadena de ``super()`` en el
        mismo objeto no repite la etiqueta. El texto resultante es la unión
        de ``problems`` con las etiquetas delante (reemplaza el mensaje con
        que se creó el error)."""
        if self._owner_id is not None and (
                self._owner_id == id(owner)
                or (isinstance(owner, type) and self._owner_type_id == id(owner))):
            return self
        self._owner_id = id(owner)
        self._owner_type_id = id(owner if isinstance(owner, type) else type(owner))
        self._labels.insert(0, label)
        prefix = "".join(f"{x}: " for x in self._labels)
        self.problems = [prefix + p for p in self._raw]
        if len(self._raw) == 1:
            text = self.problems[0]
        else:
            text = prefix + "; ".join(p.rstrip(".") for p in self._raw) + "."
        self.args = (text,)
        return self


class UnknownComponentError(InvalidParameterError, KeyError):
    """Un nombre que no está registrado (elemento, material, solver,
    cuadratura…): un valor inválido llegue por donde llegue (ADR 0049,
    punto 1). Conserva ``KeyError``, la clase que prometía
    ``Registry.get``; el texto se muestra sin las comillas de ``KeyError``."""

    __str__ = BaseException.__str__


class AnalysisStoppedError(Exception):
    """El análisis se detiene por una causa del modelo o del análisis pedido,
    y el mensaje dice cuál y qué hacer: no converge, mecanismo, sistema mal
    planteado, grados de libertad sin masa, análisis que todavía no admite la
    carga o los componentes del modelo (presión seguidora, contacto, elementos
    con estado propio), control indirecto sin respuesta, solver iterativo sin
    convergencia. Los errores de uso del API desde un guion no la llevan.

    ``python -m solidum`` explica estos errores sin traza de Python y termina
    con el código 3 (ADR 0036, punto 6); un error sin la marca sale con su
    traza, como un fallo de Solidum. Por eso todo error con explicación para
    el usuario hereda esta clase **además** de la de Python que describe su
    naturaleza (``RuntimeError``, ``ValueError``, ``TypeError``), que es la
    que capturan los guiones: ``class XError(AnalysisStoppedError,
    RuntimeError)``. Así el comando no lleva una lista de tipos que haya que
    ampliar a mano (hasta el 2026-12-19 la llevaba, y los errores de la
    presión seguidora y de los grados de libertad sin masa salían con traza).
    """


class InadmissibleIterateError(Exception):
    """Un iterado de Newton no es admisible en un punto del modelo: no hay una
    respuesta válida del elemento o del material para esa configuración
    (ADR 0049, punto 11). Casos: elemento de cinemática no lineal invertido,
    ``det F ≤ 0`` (:class:`~solidum.core.element.ElementInversionError`,
    spec ``Quad4TL`` §13); longitud actual nula de un elemento corrotacional;
    tracción hidrostática más allá del ápice de Drucker-Prager con ψ = 0
    (Diálogo de las specs ``DruckerPrager2D`` y ``DruckerPrager3D``,
    2026-12-19).

    No es un error del modelo ni detiene el análisis por sí misma (no deriva
    de ``ValueError`` ni lleva la marca): el corrector abandona el intento y
    el solver repite el paso más corto. Si la bisección llega a su piso, el
    error tipado del solver, que sí lleva la marca, incluye ``str(self)``
    como causa del último intento. Sin corrector (diferencia central), el
    solver la convierte en ``ExplicitInadmissibleStateError`` (en
    ``diagnostics``, también ``InadmissibleIterateStopError``), no en su
    error de inestabilidad (decisión del usuario del 2026-12-20).

    ``cause`` es el texto de la causa; quien la lanza sin conocer el
    elemento (un material) la deja sin ubicar, y el ensamblaje la ubica con
    :meth:`locate`: el texto pasa a empezar por ``Tipo(id=N)``.
    """

    def __init__(self, cause: str, *, element_id=None, element_type: str | None = None):
        self.cause = cause
        self.element_id = element_id
        self.element_type = element_type
        super().__init__(self._text())

    def _text(self) -> str:
        if self.element_id is None:
            return self.cause
        return f"{self.element_type}(id={self.element_id}) {self.cause}"

    def locate(self, element_id, element_type: str) -> "InadmissibleIterateError":
        """Ubica la causa en un elemento si aún no lo está; devuelve ``self``
        para relanzarla."""
        if self.element_id is None:
            self.element_id = element_id
            self.element_type = element_type
            self.args = (self._text(),)
        return self
