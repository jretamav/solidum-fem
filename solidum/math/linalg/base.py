"""Interfaz común y propiedades declarativas de ``K`` (ADR 0003)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp

from solidum.core.errors import AnalysisStoppedError


@dataclass(frozen=True)
class StiffnessProperties:
    """Propiedades declarativas de la matriz de rigidez global.

    Las usa ``select_solver`` para escoger el backend algebraico adecuado.
    Todos los flags son derivables del modelo (materiales, elementos, tipo de
    análisis) y no se piden al usuario.

    ``near_nullspace`` es un **proveedor perezoso** del casi-núcleo del
    sistema reducido (los modos de cuerpo rígido restringidos a los DOF
    libres, ``Assembler.near_nullspace``). Sólo lo consulta el precondicionador
    AMG del backend iterativo (ADR 0018); el resto de backends lo ignoran y,
    al ser perezoso, no pagan su cálculo. No interviene en la igualdad.
    """

    is_symmetric: bool
    is_positive_definite: bool
    size: int
    near_nullspace: Callable[[], np.ndarray] | None = field(
        default=None, compare=False, repr=False,
    )


@runtime_checkable
class FactorizedSolver(Protocol):
    """Factorización numérica retenida; ``solve(b)`` puede llamarse N veces.

    Habilita Newton modificado (factorización congelada durante varias
    iteraciones), dinámica implícita con paso fijo, y eigensolvers tipo
    shift-invert. La factorización es cara; reusarla amortiza el coste.

    Atributos opcionales:

    - ``n_negative_eigenvalues`` (``int | None``): número de autovalores
      negativos de la matriz factorizada, **comprobado** por el backend, o
      ``None`` si no lo puede dar con garantía (ADR 0045). Sale de la ley de
      inercia de Sylvester sobre una factorización simétrica ``L·D·Lᵀ``
      (con pivotes 1×1 y 2×2, el número de autovalores negativos de ``D``,
      no el de sus entradas negativas). Lo da :class:`LDLTSolver`; un LU con
      pivoteo por filas no conserva la inercia y da ``None``, y Cholesky, 0
      por construcción. Un autovalor nulo o casi nulo puede contarse con
      cualquier signo: con ``n_small_pivots > 0`` el conteo es
      «indeterminado».
    - ``n_small_pivots`` (``int | None``): pivotes pequeños frente a la
      diagonal, ``< SUSPECT_PIVOT_RTOL`` (ver :func:`pivot_ratios`). Es el
      filtro barato de la red de seguridad del ADR 0019 (ampliación del
      2026-10-20): con alguno, el estático lineal y la tangente inicial de
      los no lineales buscan un mecanismo interno por la energía del modo de
      menor energía, que es lo que decide. Un pivote pequeño no basta para
      declarar un mecanismo: el de un mecanismo real es ruido de redondeo que
      crece con el tamaño del modelo, y un contraste de rigidez legítimo
      (zonas rígidas, ν cerca de 1/2) también da pivotes pequeños. Lo
      exponen SuperLU, Pardiso y Cholesky; ``None`` si el backend no tiene
      pivotes que inspeccionar (el iterativo).
    - ``is_current`` (``bool``): ``False`` si la factorización ya no se puede
      usar porque otra la reemplazó (Pardiso guarda una sola por proceso).
      Quien retiene un factor para reutilizarlo lo consulta antes de cada uso
      (ADR 0040); ausente equivale a ``True``.

    Quien obtiene un factor no debe modificar después la matriz que
    factorizó: el backend puede conservar una referencia a ella (Pardiso la
    usa en el refinamiento iterativo de cada resolución).
    """

    n_negative_eigenvalues: int | None

    def solve(self, b: np.ndarray) -> np.ndarray:
        ...


@runtime_checkable
class LinearAlgebraSolver(Protocol):
    """Contrato uniforme para los backends que resuelven ``K·x = b``.

    Cada backend (LU, Cholesky, ...) lo implementa con su propia mecánica.
    """

    name: str

    def solve(self, K: sp.spmatrix, b: np.ndarray) -> np.ndarray:
        """Resuelve ``K·x = b`` en una sola llamada.

        Equivalente a ``factorize(K).solve(b)`` pero sin retener la factorización.
        """
        ...

    def factorize(self, K: sp.spmatrix, *,
                  reuse_analysis_of: FactorizedSolver | None = None) -> FactorizedSolver:
        """Factoriza ``K`` y retorna un objeto reutilizable para ``solve(b)``.

        Separar la fase cara (factorización) de la barata (sustitución
        triangular) habilita Newton modificado y reuso entre pasos.

        ``reuse_analysis_of`` (ADR 0040): factor anterior de la misma cadena
        de factorizaciones del consumidor (típicamente, el corrector de
        Newton). Sólo lo reciben los backends que declaran el atributo de
        clase ``reuses_analysis = True`` (hoy Pardiso, cuyo análisis simbólico
        va aparte y se reutiliza si el patrón de ``K`` es el mismo); a los
        demás el corrector los llama sin él, así que un backend nuevo sólo
        tiene que aceptarlo si lo declara.
        """
        ...


def pivot_ratios(pivots: np.ndarray, diag: np.ndarray, rows: np.ndarray,
                 cols: np.ndarray | None = None) -> np.ndarray:
    """Cociente de cada pivote con la diagonal de su fila y su columna,
    ``|p_i| / √(|K_rr|·|K_cc|)`` con ``r = rows[i]``, ``c = cols[i]`` (en una
    factorización simétrica, ``cols = rows`` y el cociente es ``|d_i|/K_rr``).

    Un cambio de unidades de un tipo de grado de libertad multiplica su fila
    y su columna por el mismo factor, y el cociente no cambia: es el pivote
    de la matriz escalada por su diagonal. Un pivote cuya fila o columna
    tiene diagonal nula da cociente 0 (sospechoso), porque esa matriz no se
    puede escalar."""
    cols = rows if cols is None else cols
    # El módulo antes de pasar a real: la matriz puede ser compleja (V5).
    d = np.abs(np.asarray(diag)).astype(float)
    ref = np.sqrt(d[rows] * d[cols])
    p = np.abs(np.asarray(pivots)).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ref > 0.0, p / np.where(ref > 0.0, ref, 1.0), 0.0)


class OutOfMemoryError(AnalysisStoppedError, MemoryError):
    """Memoria insuficiente para factorizar el sistema con el solver directo:
    el análisis se detiene con la salida para el usuario (ADR 0019; marca
    del análisis detenido, ADR 0049 punto 11). Sigue siendo ``MemoryError``,
    que es lo que capturan los guiones y las comprobaciones del modelo."""


class SingularSystemError(AnalysisStoppedError, RuntimeError):
    """El solver directo no resolvió el sistema: la factorización falló o la
    solución no es finita (matriz singular o casi singular). Es
    ``RuntimeError``, la clase que capturan el Newton (tangente singular: el
    paso se abandona) y la red de seguridad del análisis estático (ADR 0011,
    0019); donde nadie la captura —un análisis de rigidez fija, una
    perturbación— detiene el análisis con el mensaje (marca del análisis
    detenido, ADR 0049 paso 4) en vez de salir con la traza de Python."""


def out_of_memory_error(n: int, backend: str) -> OutOfMemoryError:
    """Error de memoria del solver directo con la salida para el usuario
    (ADR 0019). La memoria de un directo crece más deprisa que el modelo
    (relleno de los factores: ×14 sobre ``K`` a 26k DOF, ×25 a 200k); la de
    un iterativo es un múltiplo fijo de ``K`` (ADR 0018)."""
    return OutOfMemoryError(
        f"Memoria insuficiente para factorizar el sistema de {n} incógnitas "
        f"con el solver directo ({backend}). La memoria de un solver directo "
        f"crece más deprisa que el tamaño del modelo. Para modelos grandes "
        f"usa `linear_algebra: iterative` en el bloque `solver` (solver "
        f"iterativo con AMG, memoria proporcional al modelo; ver el anexo de "
        f"la capa algebraica del manual)."
    )


def superlu_failure(exc: RuntimeError) -> str:
    """Clase del ``RuntimeError`` con que aborta SuperLU
    (``scipy.sparse.linalg.splu``), leída en su texto, el único dato que da:

    - ``"memory"``: sin memoria («memory», «Malloc fails…», «SUPERLU_MALLOC
      fails…»);
    - ``"singular"``: pivote exactamente nulo («Factor is exactly singular»);
    - ``"other"``: otro aborto («COLAMD failed»…), que no es del modelo: quien
      llama lo relanza tal cual.

    Una sola lectura para todos los consumidores (revisión de seguimiento del
    paso 6a-i del ADR 0049, V3): antes, un aborto sin «memory» pasaba por
    matriz singular."""
    text = str(exc).lower()
    if "memory" in text or "malloc" in text:
        return "memory"
    if "singular" in text:
        return "singular"
    return "other"



def backward_error_scaling(K) -> tuple[np.ndarray, float]:
    """``(s, ‖K̃‖∞)`` para :func:`backward_error`: la escala ``s = diag(K)^-½``
    (una diagonal nula cuenta como la mayor) y la norma infinito de
    ``K̃ = D^-½·K·D^-½``. Depende sólo de ``K``: se calcula una vez por
    factorización y vale para todas las cargas."""
    d = np.abs(np.asarray(K.diagonal(), dtype=float))
    d = np.where(d > 0.0, d, float(d.max()) if d.size and d.max() > 0.0 else 1.0)
    s = 1.0 / np.sqrt(d)
    K_norm = float(np.max(s * np.asarray(abs(K) @ s).ravel())) if d.size else 0.0
    return s, K_norm


def backward_error(K, u: np.ndarray, F: np.ndarray, scaling=None) -> float:
    """Error hacia atrás normado de ``u`` como solución de ``K·u = F``,
    escalado por la diagonal (Rigal y Gaches, 1967; Higham, *Accuracy and
    Stability of Numerical Algorithms*, cap. 7)::

        η = ‖r̃‖∞ / (‖K̃‖∞·‖ũ‖∞ + ‖F̃‖∞)
        K̃ = D^-½·K·D^-½,  ũ = D^½·u,  F̃ = D^-½·F,  r̃ = D^-½·(F − K·u),  D = diag(K)

    Es la menor perturbación relativa de ``K`` y ``F`` de la que ``u`` es la
    solución exacta: un solver estable da ``η`` del orden del redondeo sea
    cual sea el condicionamiento, y el escalado hace que no dependa de las
    unidades. ``scaling``: el de :func:`backward_error_scaling`, si ya se
    calculó para ``K``. Vive en la capa algebraica (ADR 0045): lo usan la red
    de seguridad del estático lineal (ADR 0019, capa 2) y la comprobación de
    la inercia de :class:`~solidum.math.linalg.ldlt.LDLTSolver`."""
    s, K_norm = backward_error_scaling(K) if scaling is None else scaling
    r = np.abs(s * (F - K @ u))
    num = float(r.max()) if r.size else 0.0
    den = K_norm * float(np.abs(u / s).max(initial=0.0)) + float(np.abs(s * F).max(initial=0.0))
    if den == 0.0:
        return 0.0 if num == 0.0 else np.inf
    return num / den


def normwise_backward_error(K, u: np.ndarray, F: np.ndarray) -> float:
    """Error hacia atrás normado **sin escalar** de ``u`` como solución de
    ``K·u = F`` (Rigal y Gaches, 1967)::

        η_N = ‖F − K·u‖∞ / (‖K‖∞·‖u‖∞ + ‖F‖∞)

    Una factorización estable da ``η_N`` del orden de ``ε·ρ`` con ``ρ`` el
    crecimiento de sus factores, así que comprueba la estabilidad de una
    eliminación sin pivoteo (ADR 0045). La versión escalada por la diagonal
    (:func:`backward_error`) no sirve para eso: con entradas diagonales
    diminutas el escalado la vuelve arbitrariamente pequeña (medido: 3e-149
    con un conteo de inercia falso). ``inf`` si ``u`` no es finita."""
    u = np.asarray(u, dtype=float)
    if not np.all(np.isfinite(u)):
        return np.inf
    r = F - K @ u
    num = float(np.abs(r).max(initial=0.0))
    K_norm = float(np.asarray(abs(K).sum(axis=1)).max(initial=0.0))
    den = K_norm * float(np.abs(u).max(initial=0.0)) + float(np.abs(F).max(initial=0.0))
    if den == 0.0:
        return 0.0 if num == 0.0 else np.inf
    return num / den
