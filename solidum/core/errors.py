"""Marca común de los errores que detienen un análisis con una explicación
para quien usa el modelo (ADR 0036, punto 6) y señal del iterado no
admisible (ADR 0049, punto 11).

Módulo hoja, sin dependencias, para que cualquier capa (álgebra lineal,
cargas, solvers, materiales, elementos) marque sus errores sin ciclos de
importación.
"""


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
