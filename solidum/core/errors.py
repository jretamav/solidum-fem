"""Marca común de los errores que detienen un análisis con una explicación
para quien usa el modelo (ADR 0036, punto 6).

Módulo hoja, sin dependencias, para que cualquier capa (álgebra lineal,
cargas, solvers) marque sus errores sin ciclos de importación.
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
