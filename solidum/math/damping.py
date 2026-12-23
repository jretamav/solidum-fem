"""Modelos de amortiguamiento para análisis dinámico (ADR 0009).

Fase 3: amortiguamiento Rayleigh proporcional ``C = α·M + β·K``. Los
coeficientes ``α`` y ``β`` se calibran a partir de dos pares modales
``(ξ_n, ω_n)`` — típicamente las dos primeras frecuencias propias
obtenidas de un análisis modal previo, lo que cierra el lazo con la
fase 1.

Esquemas más generales (amortiguamiento modal por modo, Caughey series,
amortiguamiento local elemento a elemento) se difieren a fases posteriores
del ADR 0009, justificados por casos concretos.
"""
from __future__ import annotations

import math
from typing import Annotated

from solidum.core.errors import InvalidParameterError
from solidum.core.parameters import NonNegative, Positive, check_keywords

#: Dominio de los coeficientes del bloque ``rayleigh`` (α, β, ξ₁, ξ₂):
#: decisión D5 del usuario (ADR 0049, 2026-12-23). El cero vale (sin ese
#: término); con ``ξ(ω) = α/(2ω) + β·ω/2``, un coeficiente negativo da
#: amortiguamiento negativo en algunos modos.
RAYLEIGH_COEFFICIENT = NonNegative.with_note(
    "Un coeficiente negativo da amortiguamiento negativo en algunos modos, que mete "
    "energía en vez de disiparla")

#: Las dos formas del bloque ``rayleigh``.
RAYLEIGH_DIRECT = ("alpha", "beta")
RAYLEIGH_TWO_MODES = ("xi1", "omega1", "xi2", "omega2")


def rayleigh_from_modes(
    xi1: float,
    omega1: float,
    xi2: float,
    omega2: float,
) -> tuple[float, float]:
    """Calibra ``(α, β)`` de ``C = α·M + β·K`` para reproducir las razones
    de amortiguamiento objetivo ``ξ₁, ξ₂`` en las frecuencias ``ω₁, ω₂``.

    Sistema lineal 2×2 derivado de
    ``ξ_n = (α / ω_n + β · ω_n) / 2`` evaluado en ``n = 1, 2``:

    .. math::
        \\alpha = \\frac{2\\,\\omega_1\\omega_2\\,(\\xi_1\\omega_2 - \\xi_2\\omega_1)}{\\omega_2^2 - \\omega_1^2},
        \\qquad
        \\beta  = \\frac{2\\,(\\xi_2\\omega_2 - \\xi_1\\omega_1)}{\\omega_2^2 - \\omega_1^2}.

    La elección de ``ω₁, ω₂`` determina el comportamiento fuera del rango:
    entre ellos ``ξ(ω) < max(ξ₁, ξ₂)``; fuera del rango (especialmente
    para ``ω > ω₂``) ``ξ(ω)`` crece rápido (modos altos sobreamortiguados),
    propiedad útil para suavizar respuestas espurias de alta frecuencia
    sin alterar significativamente los modos bajos relevantes.

    Parameters
    ----------
    xi1, xi2 : float
        Razones de amortiguamiento objetivo (típicamente 0.02–0.05 para
        estructura civil; 0.01 para acero estructural).
    omega1, omega2 : float
        Frecuencias en las que se imponen ``xi1`` y ``xi2``, en rad/s.
        Habitualmente las dos primeras frecuencias propias del análisis
        modal. Se requiere ``omega1 != omega2``.

    Returns
    -------
    alpha : float
        Coeficiente de masa.
    beta : float
        Coeficiente de rigidez.

    Raises
    ------
    InvalidParameterError
        (Un ``ValueError``.) Si ``omega1 == omega2`` (sistema indeterminado)
        o si alguna frecuencia es no positiva (Rayleigh no define
        amortiguamiento para modos rígidos).
    """
    if omega1 <= 0.0 or omega2 <= 0.0:
        raise InvalidParameterError(
            f"omega1 = {omega1:g} y omega2 = {omega2:g}: las frecuencias deben ser "
            "estrictamente positivas (Rayleigh no aplica a modos rígidos)."
        )
    if omega1 == omega2:
        raise InvalidParameterError(
            f"omega1 y omega2 coinciden ({omega1:g}): el sistema es indeterminado; "
            "el ajuste necesita dos frecuencias distintas."
        )
    denom = omega2 * omega2 - omega1 * omega1
    if denom != 0.0 and math.isfinite(denom):
        alpha = 2.0 * omega1 * omega2 * (xi1 * omega2 - xi2 * omega1) / denom
        beta = 2.0 * (xi2 * omega2 - xi1 * omega1) / denom
        if math.isfinite(alpha) and math.isfinite(beta):
            return alpha, beta
    # Frecuencias diminutas o enormes (ω² se anula o desborda): la misma
    # fórmula con r = ω₂/ω₁, sin elevar las frecuencias al cuadrado.
    r = omega2 / omega1
    d = r * r - 1.0
    if d == 0.0 or not math.isfinite(d):
        raise InvalidParameterError(
            f"omega1 = {omega1:g} y omega2 = {omega2:g}: su cociente no permite el ajuste "
            f"(el sistema es indeterminado a la precisión de la máquina).")
    return 2.0 * r * (xi1 * r - xi2) / d * omega1, 2.0 * (xi2 * r - xi1) / d / omega1


def _rayleigh_direct(alpha: Annotated[float, RAYLEIGH_COEFFICIENT],
                     beta: Annotated[float, RAYLEIGH_COEFFICIENT]) -> tuple[float, float]:
    """Forma directa del bloque ``rayleigh``; los tipos, la finitud y el
    signo los comprueba :func:`check_keywords` con esta firma."""
    return float(alpha), float(beta)


def _rayleigh_two_modes(xi1: Annotated[float, RAYLEIGH_COEFFICIENT],
                        omega1: Annotated[float, Positive],
                        xi2: Annotated[float, RAYLEIGH_COEFFICIENT],
                        omega2: Annotated[float, Positive]) -> tuple[float, float]:
    """Ajuste a dos modos del bloque ``rayleigh``. Con ξ₁ y ξ₂ no negativos
    el ajuste puede dar α < 0 (si ξ₂/ξ₁ > ω₂/ω₁) o β < 0 (si ξ₂/ξ₁ < ω₁/ω₂):
    la matriz C es la misma que con esos coeficientes declarados, y se
    rechaza igual (decisión D8 del usuario, ADR 0049, 2026-12-23). El texto
    nombra el coeficiente y la frecuencia ω₀ = √(−α/β) desde la que hay
    modos con amortiguamiento negativo, sin recomendar otros ξ."""
    alpha, beta = rayleigh_from_modes(float(xi1), float(omega1), float(xi2), float(omega2))
    if not (math.isfinite(alpha) and math.isfinite(beta)):
        raise InvalidParameterError(
            f"el ajuste con xi1 = {xi1:g} en omega1 = {omega1:g} rad/s y xi2 = {xi2:g} en "
            f"omega2 = {omega2:g} rad/s da coeficientes que no son números finitos "
            f"(alpha = {alpha:g}, beta = {beta:g}).")
    if alpha < 0.0 or beta < 0.0:
        name, value = ("alpha", alpha) if alpha < 0.0 else ("beta", beta)
        side = "por debajo" if alpha < 0.0 else "por encima"
        omega0 = math.sqrt(-alpha / beta)
        raise InvalidParameterError(
            f"el ajuste con xi1 = {xi1:g} en omega1 = {omega1:g} rad/s y xi2 = {xi2:g} en "
            f"omega2 = {omega2:g} rad/s da {name} = {value:.4g}, negativo: los modos con "
            f"frecuencia {side} de ω0 = √(−alpha/beta) = {omega0:.4g} rad/s quedan con "
            f"amortiguamiento negativo, que mete energía en vez de disiparla.")
    return alpha, beta


def resolve_rayleigh_config(cfg: dict | None) -> tuple[float, float]:
    """Traduce el bloque ``rayleigh`` del usuario a la tupla ``(α, β)``.

    Tres formas aceptadas:

    - ``None`` → ``(0.0, 0.0)`` (sin amortiguamiento).
    - ``{"alpha": ..., "beta": ...}`` → coeficientes directos.
    - ``{"xi1": ..., "omega1": ..., "xi2": ..., "omega2": ...}`` →
      calibración modal automática vía :func:`rayleigh_from_modes`.

    Es la conversión del bloque (ADR 0049, punto 4; paso 4): la llaman los
    constructores de los solvers que lo admiten, así que un bloque inválido
    se rechaza al construir el solver, por el YAML y por un guion, y
    ``solve`` la vuelve a llamar sin fallar. Se rechazan una clave que no es
    de ninguna de las dos formas, las dos formas mezcladas, un valor que no
    es un número finito, los coeficientes negativos (D5) y el ajuste a dos
    modos que da un coeficiente negativo (D8).

    Raises
    ------
    InvalidParameterError
        (Un ``ValueError``.) Con ``rayleigh:`` delante.
    """
    if cfg is None:
        return 0.0, 0.0
    keys = set(cfg) if isinstance(cfg, dict) else set()
    direct, modes = keys & set(RAYLEIGH_DIRECT), keys & set(RAYLEIGH_TWO_MODES)
    if not direct and not modes:
        raise InvalidParameterError(
            f"debe ser un mapa con alpha y beta, o con xi1, omega1, xi2 y omega2 "
            f"(se recibió {cfg!r}).").locate("rayleigh", cfg)
    if direct and modes:
        raise InvalidParameterError(
            f"se declara con alpha y beta, o con xi1, omega1, xi2 y omega2, no con las dos "
            f"formas a la vez (se recibió {sorted(keys)}).").locate("rayleigh", cfg)
    try:
        if modes:
            return _rayleigh_two_modes(**check_keywords(_rayleigh_two_modes, cfg))
        return _rayleigh_direct(**check_keywords(_rayleigh_direct, cfg))
    except InvalidParameterError as exc:
        raise exc.locate("rayleigh", cfg) from None


def rayleigh_xi(alpha: float, beta: float, omega: float) -> float:
    """Razón de amortiguamiento ``ξ(ω) = (α/ω + β·ω) / 2`` predicha por
    los coeficientes Rayleigh para un modo de frecuencia ``ω``.

    Útil para diagnosticar el amortiguamiento que cada modo del análisis
    modal recibirá efectivamente, dado un par ``(α, β)`` ya calibrado.
    """
    if omega <= 0.0:
        raise InvalidParameterError(
            f"rayleigh_xi: ω={omega}. La fórmula no aplica a modos rígidos."
        )
    return 0.5 * (alpha / omega + beta * omega)


def reject_stiffness_damping_with_large_rotations(domain, beta: float, source: str) -> None:
    """``InvalidParameterError`` (un ``ValueError``) si un análisis dinámico
    **no lineal** combina la parte
    ``β·K₀`` del amortiguamiento de Rayleigh (``β ≠ 0``) con elementos de
    cinemática no lineal (``GEOMETRICALLY_NONLINEAR``: los sólidos TL y los
    corrotacionales).

    ``K₀`` es la rigidez de la configuración inicial, constante: no anula la
    velocidad de un giro finito y frena los giros de cuerpo rígido (una barra
    que gira libre a una vuelta por segundo se detiene a los 17°; con 5 % de
    deriva, una columna recibe ξ = 3.8 % en vez de 2 %, *medido*). Decisiones
    del usuario del 2026-11-30 (spec ``Quad4TL`` Q5 y Diálogo; ADR 0046 punto
    8): es error hasta que exista la forma objetiva ``β·K_M(u)·v``. ``α·M`` se
    admite. Los integradores lineales no la llaman: son la linealización en
    ``u = 0``, con la que ``β·K₀`` es coherente."""
    problem = stiffness_damping_large_rotations_problem(domain, beta, source)
    if problem is not None:
        raise InvalidParameterError(problem)


def stiffness_damping_large_rotations_problem(domain, beta: float, source: str) -> str | None:
    """Texto de :func:`reject_stiffness_damping_with_large_rotations`, o
    ``None``: lo comparten la red al calcular y la lectura del YAML (ADR
    0049, paso 4b)."""
    if beta == 0.0:
        return None
    kinds = sorted({type(el).__name__ for el in domain.elements.values()
                    if getattr(el, "GEOMETRICALLY_NONLINEAR", False)})
    if not kinds:
        return None
    return (
        f"{source}: amortiguamiento de Rayleigh con β = {beta:.4g} y elementos de "
        f"desplazamientos grandes ({', '.join(kinds)}). La parte β·K usa la rigidez de la "
        f"configuración inicial, que no sigue los giros: frena los giros de cuerpo rígido "
        f"(una barra que gira libre se detiene a los 17°) y aumenta el amortiguamiento con "
        f"la deformada. Use sólo la parte proporcional a la masa (α), con β = 0.")
