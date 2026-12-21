"""Dominios de parámetros que comparten varios materiales, con la
explicación de su rechazo (ADR 0049, punto 4): una sola fuente del texto
para todos los que lo usan.

Uso: ``H: Annotated[float, HARDENING] = 0.0``. El dominio es el del
marcador (``nonnegative`` en la spec); la nota sólo se añade al mensaje.
"""
from __future__ import annotations

from solidum.core.parameters import NonNegative

#: Módulo de endurecimiento de la plasticidad: H ≥ 0.
HARDENING = NonNegative.with_note(
    "El ablandamiento (H < 0) requiere una regularización no implementada")
