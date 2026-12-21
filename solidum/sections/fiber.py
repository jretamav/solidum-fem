# solidum_fem/solidum/sections/fiber.py
"""Sección por fibras para los marcos Euler-Bernoulli (ADR 0021, spec
``docs/specs/FiberSection.md``).

La sección se discretiza en **fibras** ``(y_i, z_i, A_i, material_i)``,
con coordenadas en los ejes locales del elemento medidas desde el **eje del
elemento** (la línea de nodos), no desde el centroide. Cada fibra es un punto
material uniaxial con su propio material 1D del catálogo (``STRAIN_DIM = 1``)
y su propia historia, así que la plastificación o el daño avanzan fibra a
fibra. Una sección puede mezclar materiales (concreto y acero).

Cinemática (spec §2, Reglas.md §5: ``M_z > 0`` tracciona ``y < 0``;
``M_y > 0`` tracciona ``z > 0``)::

    2D:  ε_i = ε₀ − y_i·κ_z                 e = [ε₀, κ_z]
    3D:  ε_i = ε₀ − y_i·κ_z + z_i·κ_y       e = [ε₀, κ_y, κ_z]

Fuerzas internas y tangente (spec §4), regla del punto medio sobre las
fibras::

    s   = Σ σ_i A_i w_i          w_i = [1, −y_i]        (2D)
    k_s = Σ E_t,i A_i w_i w_iᵀ   w_i = [1, z_i, −y_i]   (3D)

``k_s = ∂s/∂e`` es exacta respecto de esa aproximación y simétrica para
cualquier ``E_t,i``. En forma matricial, con ``W`` la matriz de filas
``w_iᵀ``: ``ε = W·e``, ``s = Wᵀ(σ∘A)``, ``k_s = Wᵀ diag(E_t∘A) W``.

Primitivas de discretización (con la API de OpenSees: *patch*, *layer*,
*fiber*):

- :class:`RectangularPatch` — rejilla ``ny × nz`` de celdas; una fibra en
  el centro de cada celda con el área de la celda.
- :class:`CircularPatch` — corona circular (maciza con ``r_inner = 0``)
  dividida en ``n_rad × n_circ`` sectores anulares; una fibra en el
  centroide de cada sector con su área exacta. Los ángulos se miden desde
  el eje ``+y`` local hacia ``+z``; el primer sector empieza en el ángulo 0.
- :class:`BarLayer` — ``n`` barras de área ``area`` equiespaciadas de
  ``start`` a ``end`` inclusive (``n = 1``: una barra en ``start``).
- :class:`Fiber` — una fibra suelta.

Barras dentro de un parche (spec §3, decisión del usuario 2026-09-30): las
fibras de un parche cubren toda su área, también el sitio que ocupan las
barras, así que sin más en la posición de cada barra el área cuenta dos
veces, ``N_b = (σ_s(ε_b) + σ_c(ε_b))·A_b`` (práctica de OpenSees; es el
comportamiento por defecto). Una :class:`BarLayer` o una :class:`Fiber` puede
declarar el material que **desplaza** (``displaces``): la sección añade
entonces en la misma posición una **fibra de compensación** de área
``−A_b`` con el material desplazado, evaluada con su propia ley y su propia
historia. El descuento es exacto también en régimen inelástico, no sólo con
``E_s − E_c``. Las fibras de compensación van al final de los arreglos, tras
las fibras declaradas (``is_compensation`` las marca).

La sección evalúa sus fibras **agrupadas por material** (ADR 0021 §6): el
bucle sobre las fibras de un mismo material reutiliza el método ligado del
material y deja la puerta abierta a una evaluación vectorizada por grupo
cuando la medición lo justifique.
"""
from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from typing import Annotated, Tuple

import numpy as np

from solidum.core.material import Material
from solidum.core.parameters import NonNegative, Positive, validated_init
from solidum.core.section import Section
from solidum.registry import MaterialRegistry, SectionRegistry
from solidum.core.errors import InvalidParameterError


# ---------------------------------------------------------------------------
# Validación de datos de entrada (mensajes que nombran la primitiva)
# ---------------------------------------------------------------------------

def _check_material(material, name: str = "material") -> None:
    """Material de fibra: un objeto con ``compute_state`` y ``STRAIN_DIM = 1``.
    ``name`` es el parámetro que lo recibe (``material`` o ``displaces``)."""
    if material is None or not callable(getattr(material, "compute_state", None)):
        raise InvalidParameterError(
            f"'{name}' debe ser un material con compute_state; se "
            f"recibió {type(material).__name__}."
        )
    dim = getattr(material, "STRAIN_DIM", None)
    if dim != 1:
        raise InvalidParameterError(
            f"el material {type(material).__name__} ('{name}') declara "
            f"STRAIN_DIM={dim}; una fibra es uniaxial (sólo σ_xx) y requiere un "
            f"material 1D (STRAIN_DIM = 1), p. ej. Elastic1D, Elastoplastic1D o "
            f"IsotropicDamage1D."
        )


def _check_displaces(displaces, material):
    """Material desplazado por una barra o fibra (opcional, spec §3).

    ``None``: la barra no descuenta nada (el área cuenta dos veces, como en
    OpenSees). Si no, un material 1D distinto del de la propia barra: con el
    mismo material la fibra de compensación anularía la barra
    (``σ(ε)·A − σ(ε)·A = 0``)."""
    if displaces is None:
        return None
    _check_material(displaces, name="displaces")
    if displaces is material:
        raise InvalidParameterError(
            f"'displaces' es el mismo material de la barra "
            f"({type(material).__name__}); la fibra de compensación anularía su "
            f"área (σ·A − σ·A = 0). Declare en 'displaces' el material del parche "
            f"que contiene la barra (p. ej. el concreto)."
        )
    return displaces


def _as_count(value, name: str) -> int:
    """Número de divisiones: entero ≥ 1."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise InvalidParameterError(f"{name}={value!r} debe ser un entero ≥ 1.")
    if value < 1:
        raise InvalidParameterError(f"{name}={value} debe ser ≥ 1.")
    return int(value)


def _as_number(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise InvalidParameterError(f"{name}={value!r} debe ser un número.")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise InvalidParameterError(f"{name}={value!r} debe ser un número.") from None
    if not math.isfinite(v):
        raise InvalidParameterError(f"{name}={value!r} debe ser finito.")
    return v


def _as_positive(value, name: str) -> float:
    v = _as_number(value, name)
    if v <= 0.0:
        raise InvalidParameterError(f"{name}={value!r} debe ser > 0.")
    return v


def _as_point(value, name: str) -> Tuple[float, float]:
    """Par ``(y, z)`` de números finitos."""
    try:
        seq = list(value)
    except TypeError:
        raise InvalidParameterError(f"{name}={value!r} debe ser un par (y, z).") from None
    if len(seq) != 2:
        raise InvalidParameterError(f"{name}={value!r} debe ser un par (y, z).")
    return (_as_number(seq[0], f"{name}[0]"),
            _as_number(seq[1], f"{name}[1]"))


def _as_interval(value, name: str) -> Tuple[float, float]:
    """Par ``(mín, máx)`` con ``mín < máx``."""
    try:
        seq = list(value)
    except TypeError:
        raise InvalidParameterError(f"{name}={value!r} debe ser un par (mín, máx).") from None
    if len(seq) != 2:
        raise InvalidParameterError(f"{name}={value!r} debe ser un par (mín, máx).")
    lo = _as_number(seq[0], f"{name}[0]")
    hi = _as_number(seq[1], f"{name}[1]")
    if not hi > lo:
        raise InvalidParameterError(f"{name}=({lo}, {hi}) requiere {name}[1] > {name}[0].")
    return lo, hi


# ---------------------------------------------------------------------------
# Primitivas de discretización
# ---------------------------------------------------------------------------

@validated_init
class RectangularPatch:
    """Parche rectangular ``[y_min, y_max] × [z_min, z_max]`` dividido en una
    rejilla de ``ny × nz`` celdas iguales; una fibra en el centro de cada
    celda, con el área de la celda.

    Con ``nz = 1`` (o ``ny = 1``) el parche es una pila de capas: basta para
    la flexión en un solo plano. Una sección rectangular de ``n`` capas
    integra ``EI = E·b·h³/12·(1 − 1/n²)`` (regla del punto medio).
    """

    def __init__(self, material: Material, y: Sequence[float], z: Sequence[float],
                 ny: int, nz: int):
        _check_material(material)
        self.material = material
        self.y = _as_interval(y, "y")
        self.z = _as_interval(z, "z")
        self.ny = _as_count(ny, "ny")
        self.nz = _as_count(nz, "nz")

    def discretize(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(y, z, A)`` de las fibras del parche."""
        (y0, y1), (z0, z1) = self.y, self.z
        dy = (y1 - y0) / self.ny
        dz = (z1 - z0) / self.nz
        yc = y0 + (np.arange(self.ny) + 0.5) * dy
        zc = z0 + (np.arange(self.nz) + 0.5) * dz
        Y, Z = np.meshgrid(yc, zc, indexing="ij")
        n = self.ny * self.nz
        return Y.ravel(), Z.ravel(), np.full(n, dy * dz)


@validated_init
class CircularPatch:
    """Parche circular: corona ``r_inner ≤ r ≤ r_outer`` (maciza con
    ``r_inner = 0``) centrada en ``center``, dividida en ``n_rad`` anillos
    de igual espesor y ``n_circ`` sectores de igual ángulo.

    Una fibra por sector anular, en su **centroide** y con su **área
    exacta** ``A = Δθ/2·(r₂² − r₁²)``. El centroide dista del centro
    ``r_c = (2/3)·(sen α/α)·(r₂³ − r₁³)/(r₂² − r₁²)``, con ``α = Δθ/2``, a lo
    largo de la bisectriz del sector. Los ángulos se miden desde el eje
    ``+y`` local hacia ``+z``, y el primer sector empieza en el ángulo 0.
    """

    def __init__(self, material: Material, r_outer: Annotated[float, Positive],
                 r_inner: Annotated[float, NonNegative] = 0.0,
                 center: Sequence[float] = (0.0, 0.0),
                 n_rad: int | None = None, n_circ: int | None = None):
        _check_material(material)
        self.material = material
        # r_outer > 0 y r_inner ≥ 0 (0: sección maciza) los comprueba la firma.
        self.r_outer = float(r_outer)
        self.r_inner = float(r_inner)
        if not self.r_outer > self.r_inner:
            raise InvalidParameterError(
                f"se requiere r_outer > r_inner (r_outer="
                f"{self.r_outer}, r_inner={self.r_inner})."
            )
        self.center = _as_point(center, "center")
        if n_rad is None or n_circ is None:
            faltan = [k for k, v in (("n_rad", n_rad), ("n_circ", n_circ)) if v is None]
            raise InvalidParameterError(f"faltan las divisiones {faltan} (enteros ≥ 1).")
        self.n_rad = _as_count(n_rad, "n_rad")
        self.n_circ = _as_count(n_circ, "n_circ")

    def discretize(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(y, z, A)`` de las fibras del parche."""
        r = np.linspace(self.r_inner, self.r_outer, self.n_rad + 1)
        r1, r2 = r[:-1], r[1:]
        dtheta = 2.0 * math.pi / self.n_circ
        alpha = 0.5 * dtheta
        # sen α/α con α = π (n_circ = 1) vale 0: la corona entera tiene el
        # centroide en el centro, que es lo correcto.
        ratio = math.sin(alpha) / alpha
        r_c = (2.0 / 3.0) * ratio * (r2**3 - r1**3) / (r2**2 - r1**2)
        area = alpha * (r2**2 - r1**2)
        theta = (np.arange(self.n_circ) + 0.5) * dtheta
        RC, TH = np.meshgrid(r_c, theta, indexing="ij")
        A = np.repeat(area, self.n_circ)
        cy, cz = self.center
        return (cy + (RC * np.cos(TH)).ravel(),
                cz + (RC * np.sin(TH)).ravel(),
                A)


@validated_init
class BarLayer:
    """Capa de ``n`` barras iguales de área ``area`` equiespaciadas sobre el
    segmento de ``start`` a ``end``, ambos extremos incluidos. Con ``n = 1``
    hay una sola barra, en ``start``.

    ``displaces`` (opcional): material del parche que contiene las barras.
    La sección añade en la posición de cada barra una fibra de compensación
    de área ``−area`` con ese material, para no contar dos veces el área que
    ocupa la barra (spec §3). Por defecto ``None``: sin descuento."""

    def __init__(self, material: Material, start: Sequence[float], end: Sequence[float],
                 n: int, area: Annotated[float, Positive], displaces: Material | None = None):
        _check_material(material)
        self.material = material
        self.start = _as_point(start, "start")
        self.end = _as_point(end, "end")
        self.n = _as_count(n, "n")
        self.area = float(area)  # positiva: la comprueba la firma
        self.displaces = _check_displaces(displaces, material)

    def discretize(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(y, z, A)`` de las barras."""
        t = np.zeros(1) if self.n == 1 else np.linspace(0.0, 1.0, self.n)
        (y0, z0), (y1, z1) = self.start, self.end
        return y0 + t * (y1 - y0), z0 + t * (z1 - z0), np.full(self.n, self.area)


@validated_init
class Fiber:
    """Fibra suelta en ``(y, z)`` con área ``area``.

    ``displaces`` (opcional): material que la fibra desplaza, como en
    :class:`BarLayer`."""

    def __init__(self, y: float, z: float, area: Annotated[float, Positive], material: Material,
                 displaces: Material | None = None):
        _check_material(material)
        self.material = material
        self.y = _as_number(y, "y")
        self.z = _as_number(z, "z")
        self.area = float(area)  # positiva: la comprueba la firma
        self.displaces = _check_displaces(displaces, material)

    def discretize(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(y, z, A)`` de la fibra."""
        return np.array([self.y]), np.array([self.z]), np.array([self.area])


# Forma de cada parche en el YAML (clave ``shape``).
_PATCH_SHAPES = {
    "rectangle": RectangularPatch,
    "circle": CircularPatch,
    "layer": BarLayer,
}


def _accepted_kwargs(cls) -> set:
    """Parámetros del constructor de una primitiva, salvo ``material``."""
    params = inspect.signature(cls.__init__).parameters
    return {n for n in params if n not in ("self", "material")}


def _distinct(materials) -> list:
    """Materiales distintos (por identidad), en orden de aparición."""
    seen: dict[int, object] = {}
    for mat in materials:
        seen.setdefault(id(mat), mat)
    return list(seen.values())


# ---------------------------------------------------------------------------
# Sección por fibras
# ---------------------------------------------------------------------------

@SectionRegistry.register
class FiberSection(Section):
    """Sección por fibras (ADR 0021, spec ``FiberSection``).

    Parameters
    ----------
    patches : list, optional
        Primitivas de discretización (:class:`RectangularPatch`,
        :class:`CircularPatch`, :class:`BarLayer`).
    fibers : list, optional
        Fibras sueltas (:class:`Fiber`).
    GJ : float, optional
        Rigidez torsional elástica de la sección (> 0). Obligatoria sólo si
        la sección la usa un ``Frame3D``.

    Atributos
    ---------
    y, z, area : np.ndarray (n_fibers,)
        Coordenadas locales (desde el eje del elemento) y área de cada fibra.
        Primero las fibras declaradas, en el orden de declaración (los
        parches y después las fibras sueltas); al final, las fibras de
        compensación de las barras con ``displaces`` (área negativa), en el
        orden de las fibras que compensan.
    is_compensation : np.ndarray (n_fibers,) de bool
        ``True`` en las fibras de compensación.
    compensated_index : np.ndarray (n_compensation,) de int
        Índice de la fibra declarada que compensa cada fibra de compensación
        (misma posición ``(y, z)`` y área opuesta).
    n_fibers : int
        Todas las fibras, las de compensación incluidas.
    GJ : float | None

    Notes
    -----
    Sin estado (ADR 0021 §1): el estado de cada fibra en cada punto de
    Gauss lo guarda el elemento. ``initial_states()`` devuelve una lista de
    ``None`` (estado virgen de cada material) y ``response_*`` devuelve la
    lista de estados trial sin modificar la recibida. Cada fibra de
    compensación tiene su propio estado, como cualquier otra fibra.
    """

    def __init__(self, patches: list | None = None, fibers: list | None = None,
                 GJ: float | None = None):
        primitives = []
        for label, group in (("patches", patches), ("fibers", fibers)):
            if group is None:
                continue
            if not isinstance(group, (list, tuple)):
                raise InvalidParameterError(
                    f"'{label}' debe ser una lista; se recibió "
                    f"{type(group).__name__}."
                )
            for i, prim in enumerate(group):
                if not callable(getattr(prim, "discretize", None)):
                    raise InvalidParameterError(
                        f"{label}[{i}] no es una primitiva de "
                        f"fibras (RectangularPatch, CircularPatch, BarLayer o "
                        f"Fiber); se recibió {type(prim).__name__}."
                    )
                primitives.append(prim)

        ys, zs, areas, fiber_materials, displaced = [], [], [], [], []
        for prim in primitives:
            y, z, a = prim.discretize()
            ys.append(np.asarray(y, dtype=float))
            zs.append(np.asarray(z, dtype=float))
            areas.append(np.asarray(a, dtype=float))
            fiber_materials.extend([prim.material] * len(y))
            displaced.extend([getattr(prim, "displaces", None)] * len(y))
        if not fiber_materials:
            raise InvalidParameterError(
                "la sección no tiene fibras; declare al menos un "
                "parche ('patches') o una fibra ('fibers')."
            )

        y = np.concatenate(ys)
        z = np.concatenate(zs)
        area = np.concatenate(areas)
        # Sólo las fibras declaradas: las áreas negativas existen únicamente
        # en las fibras de compensación que se generan a continuación.
        if not np.all(area > 0.0):
            raise InvalidParameterError("todas las fibras deben tener área > 0.")
        declared_materials = _distinct(fiber_materials)

        # Fibras unilaterales (decisión del usuario, 2026-09-30): se admiten
        # mezcladas con fibras bilaterales (tirantes o tendones en una sección
        # de acero o concreto), pero no una sección hecha sólo de ellas: al
        # invertirse el signo de la deformación perdería toda la rigidez y la
        # matriz global quedaría singular, lo mismo que la base impide a un
        # marco con material unilateral (Element._validate_material_compatibility).
        # Cuentan sólo las fibras declaradas: una fibra de compensación resta
        # rigidez, no la aporta.
        if all(getattr(m, "IS_UNILATERAL", False) for m in declared_materials):
            nombres = sorted({type(m).__name__ for m in declared_materials})
            raise InvalidParameterError(
                f"todas las fibras son de material unilateral "
                f"({', '.join(nombres)}): la sección no tendría rigidez cuando la "
                f"deformación cambie de signo y la matriz global quedaría "
                f"singular. Combínelas con fibras de un material bilateral "
                f"(acero, concreto) o use un elemento que admita materiales "
                f"unilaterales (Cable2DCorot, Cable3DCorot)."
            )

        # Fibras de compensación (spec §3): una por cada fibra declarada con
        # 'displaces', en su misma posición, con área −A_i y el material
        # desplazado. Van al final, tras todas las fibras declaradas.
        comp = [i for i, d in enumerate(displaced) if d is not None]
        declared_ids = {id(m) for m in declared_materials}
        ausentes = sorted({type(displaced[i]).__name__ for i in comp
                           if id(displaced[i]) not in declared_ids})
        if ausentes:
            raise InvalidParameterError(
                f"el material desplazado ('displaces') "
                f"{', '.join(ausentes)} no es el de ninguna fibra declarada de la "
                f"sección: no hay área suya que descontar, y la fibra de "
                f"compensación restaría un área inexistente. 'displaces' debe ser "
                f"el mismo material del parche que contiene la barra (en el YAML, "
                f"el mismo id)."
            )
        # El área desplazada de cada material no puede superar el área
        # declarada de ese material: si la superara, la sección quedaría con
        # área neta negativa de ese material (p. ej. rigidez axial negativa).
        # Es una comprobación global, no de pertenencia de cada barra a su
        # parche (eso sigue siendo responsabilidad del modelo; spec §3).
        for m in _distinct([displaced[i] for i in comp]):
            a_decl = float(sum(area[j] for j, fm in enumerate(fiber_materials) if fm is m))
            a_desp = float(sum(area[i] for i in comp if displaced[i] is m))
            if a_desp > a_decl:
                raise InvalidParameterError(
                    f"las barras y fibras desplazan {a_desp:.6g} de área "
                    f"de {type(m).__name__}, más que los {a_decl:.6g} declarados de ese "
                    f"material: la sección quedaría con área neta negativa. Revise "
                    f"'displaces' o las áreas de las barras."
                )
        if comp:
            idx = np.array(comp, dtype=int)
            y = np.concatenate([y, y[idx]])
            z = np.concatenate([z, z[idx]])
            area = np.concatenate([area, -area[idx]])
            fiber_materials = fiber_materials + [displaced[i] for i in comp]
        self.y = np.ascontiguousarray(y)
        self.z = np.ascontiguousarray(z)
        self.area = np.ascontiguousarray(area)
        self._n_declared = self.area.shape[0] - len(comp)
        self.is_compensation = np.zeros(self.area.shape[0], dtype=bool)
        self.is_compensation[self._n_declared:] = True
        self.compensated_index = np.array(comp, dtype=int)
        self._fiber_materials = tuple(fiber_materials)

        # Grupos por material (identidad), en orden de aparición. El material
        # desplazado ya es el de alguna fibra declarada: sus fibras de
        # compensación entran en ese grupo.
        position: dict[int, int] = {}
        groups: list[tuple] = []
        for i, mat in enumerate(fiber_materials):
            key = id(mat)
            if key not in position:
                position[key] = len(groups)
                groups.append((mat, []))
            groups[position[key]][1].append(i)
        self._groups = [(mat, list(idx)) for mat, idx in groups]
        self._materials = [mat for mat, _ in groups]

        # Matrices W de la spec §4: ε = W·e, s = Wᵀ(σ∘A), k_s = Wᵀ diag(E_t∘A) W.
        ones = np.ones(self.n_fibers)
        self._W2 = np.ascontiguousarray(np.column_stack([ones, -self.y]))
        self._W3 = np.ascontiguousarray(np.column_stack([ones, self.z, -self.y]))

        if GJ is not None:
            GJ = _as_positive(GJ, "GJ")
        self.GJ = GJ

    # ------------------------------------------------------------------
    # Construcción desde el YAML (ADR 0021 §2)
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml(cls, data: dict, resolve) -> "FiberSection":
        """Construye la sección desde su entrada del bloque ``sections``.

        ``data`` son los campos de la entrada salvo ``id`` y ``type``;
        ``resolve(registro, id, contexto)`` devuelve el material de id dado
        (o lanza el error del lector, que nombra el contexto)::

            patches:
              - {shape: rectangle, material: 1, y: [-0.25, 0.25], z: [-0.15, 0.15], ny: 50, nz: 1}
              - {shape: circle, material: 1, r_outer: 0.2, r_inner: 0.0, center: [0.0, 0.0], n_rad: 20, n_circ: 32}
              - {shape: layer, material: 2, start: [-0.2, -0.1], end: [-0.2, 0.1], n: 3, area: 3.1e-4, displaces: 1}
            fibers:
              - {y: 0.1, z: 0.0, area: 1.0e-4, material: 2, displaces: 1}
            GJ: 1.0e6

        ``displaces`` (sólo en ``layer`` y en las fibras sueltas) es, como
        ``material``, un id de ``materials``.
        """
        data = dict(data)
        patches_data = data.pop("patches", None) or []
        fibers_data = data.pop("fibers", None) or []
        GJ = data.pop("GJ", None)
        if data:
            raise InvalidParameterError(
                f"parámetros no aceptados {sorted(data)}. "
                f"Admitidos: ['GJ', 'fibers', 'patches']."
            )
        if not isinstance(patches_data, list) or not isinstance(fibers_data, list):
            raise InvalidParameterError("'patches' y 'fibers' deben ser listas.")

        patches = []
        for i, entry in enumerate(patches_data):
            ctx = f"patches[{i}]"
            if not isinstance(entry, dict):
                raise InvalidParameterError(f"{ctx}: cada parche debe ser un diccionario.")
            entry = dict(entry)
            shape = entry.pop("shape", None)
            patch_cls = _PATCH_SHAPES.get(shape)
            if patch_cls is None:
                raise InvalidParameterError(
                    f"{ctx}: shape={shape!r} desconocida. Admitidas: "
                    f"{sorted(_PATCH_SHAPES)}."
                )
            patches.append(cls._build_primitive(patch_cls, entry, resolve, ctx))

        fibers = []
        for i, entry in enumerate(fibers_data):
            ctx = f"fibers[{i}]"
            if not isinstance(entry, dict):
                raise InvalidParameterError(f"{ctx}: cada fibra debe ser un diccionario.")
            fibers.append(cls._build_primitive(Fiber, dict(entry), resolve, ctx))

        return cls(patches=patches, fibers=fibers, GJ=GJ)

    @staticmethod
    def _build_primitive(prim_cls, entry: dict, resolve, ctx: str):
        if "material" not in entry:
            raise InvalidParameterError(f"{ctx}: falta el campo obligatorio 'material'.")
        material = resolve(MaterialRegistry, entry.pop("material"), f"{ctx}.material")
        accepted = _accepted_kwargs(prim_cls)
        unknown = sorted(set(entry) - accepted)
        if unknown:
            raise InvalidParameterError(
                f"{ctx}: parámetros {unknown} no aceptados por "
                f"{prim_cls.__name__}. Admitidos: {sorted(accepted | {'material'})}."
            )
        # El material desplazado es otra referencia a 'materials' (spec §3).
        if entry.get("displaces") is not None:
            entry["displaces"] = resolve(MaterialRegistry, entry["displaces"],
                                         f"{ctx}.displaces")
        try:
            return prim_cls(material=material, **entry)
        except InvalidParameterError as exc:
            # El primitivo ya se nombra (``validated_init``); se le antepone
            # su lugar en el YAML sin perder la lista de problemas.
            exc.locate(ctx, entry)
            raise
        except (TypeError, ValueError) as exc:  # el paso 3 del ADR 0049 retira esta captura (punto 5)
            # Sin la marca: un error sin marca de un primitivo es un fallo de
            # Solidum, no un dato inválido (revisión del diff del paso 2b, Q3).
            raise ValueError(f"{ctx}: {exc}") from exc  # clase C: re-envuelve un error sin marca; lo retira el paso 3

    # ------------------------------------------------------------------
    # Contrato de Section
    # ------------------------------------------------------------------

    @property
    def n_fibers(self) -> int:
        """Número de fibras, las de compensación incluidas."""
        return int(self.area.shape[0])

    def materials(self) -> list:
        """Materiales distintos de la sección, en orden de aparición."""
        return list(self._materials)

    def initial_states(self, characteristic_length: float | None = None) -> list:
        """Estado virgen de cada fibra, las de compensación incluidas
        (``None``: el material parte de su estado natural en la primera
        evaluación).

        Con ``characteristic_length`` (la longitud ``h`` del punto de Gauss
        del elemento), las fibras cuyo material la usa reciben su estado
        inicial de ``material.initial_point_state(h)``; las demás siguen en
        ``None``."""
        if characteristic_length is None:
            return [None] * self.n_fibers
        seeded = {}
        for material, _ in self._groups:
            if getattr(material, "uses_characteristic_length", False):
                seeded[id(material)] = material.initial_point_state(characteristic_length)
        return [dict(seeded[id(m)]) if id(m) in seeded else None
                for m in self._fiber_materials]

    def material_point_states(self, states) -> list:
        """Estados de las fibras declaradas: sin los de las fibras de
        compensación, que no son puntos materiales sino un descuento (van al
        final de la lista)."""
        return list(states[:self._n_declared])

    def total_area(self) -> float:
        """``Σ A_i`` sobre todas las fibras. Con ``displaces`` las fibras de
        compensación (``−A_b``) quitan el área que las barras cuentan dos
        veces, y el resultado es el área bruta de la sección."""
        return float(self.area.sum())

    def strains_2d(self, e) -> np.ndarray:
        """``ε_i = ε₀ − y_i·κ_z`` para ``e = [ε₀, κ_z]`` (todas las fibras; una
        fibra de compensación tiene la deformación de la que compensa)."""
        return self._W2 @ self._check_e(e, 2)

    def strains_3d(self, e) -> np.ndarray:
        """``ε_i = ε₀ − y_i·κ_z + z_i·κ_y`` para ``e = [ε₀, κ_y, κ_z]`` (todas
        las fibras)."""
        return self._W3 @ self._check_e(e, 3)

    def response_2d(self, e, states):
        """``s = [N, M_z]``, ``k_s`` (2×2) y estados trial para ``e = [ε₀, κ_z]``."""
        return self._response(self._W2, self._check_e(e, 2), states)

    def response_3d(self, e, states):
        """``s = [N, M_y, M_z]``, ``k_s`` (3×3) y estados trial para
        ``e = [ε₀, κ_y, κ_z]``."""
        return self._response(self._W3, self._check_e(e, 3), states)

    def mass_properties(self) -> dict:
        """``ρA = Σρ_i A_i``, ``ρI_y = Σρ_i z_i² A_i``, ``ρI_z = Σρ_i y_i² A_i``
        (spec §6), respecto del eje del elemento. Las sumas incluyen las
        fibras de compensación (``−ρ_c A_b``): con ``displaces`` la barra
        sustituye al concreto que desplaza en vez de sumarse a él."""
        missing = sorted({type(m).__name__ for m in self._materials
                          if getattr(m, "density", None) is None})
        if missing:
            raise ValueError(
                f"FiberSection.mass_properties: la masa de la sección no puede "
                f"calcularse; materiales de fibra sin `density` declarada (ADR "
                f"0008): {missing}. Declare `density` en cada uno (0.0 si el "
                f"material no tiene masa por diseño)."
            )
        rho_a = np.array([float(m.density) for m in self._fiber_materials]) * self.area
        return {
            "rhoA": float(rho_a.sum()),
            "rhoIy": float((rho_a * self.z * self.z).sum()),
            "rhoIz": float((rho_a * self.y * self.y).sum()),
        }

    # ------------------------------------------------------------------
    # Evaluación
    # ------------------------------------------------------------------

    @staticmethod
    def _check_e(e, dim: int) -> np.ndarray:
        e = np.asarray(e, dtype=float).reshape(-1)
        if e.shape[0] != dim:
            raise ValueError(
                f"FiberSection: se esperaban {dim} deformaciones generalizadas; "
                f"se recibieron {e.shape[0]}."
            )
        return e

    def _response(self, W: np.ndarray, e: np.ndarray, states):
        n = self.n_fibers
        if states is None:
            states = [None] * n
        elif len(states) != n:
            raise ValueError(
                f"FiberSection: {len(states)} estados de fibra para "
                f"{n} fibras."
            )
        eps = (W @ e).tolist()
        sigma = np.empty(n)
        tangent = np.empty(n)
        new_states = [None] * n
        for material, idx in self._groups:
            compute = material.compute_state
            for i in idx:
                s_i, et_i, st_i = compute(eps[i], states[i])
                sigma[i] = s_i
                tangent[i] = et_i
                new_states[i] = st_i
        s = W.T @ (sigma * self.area)
        k = W.T @ (W * (tangent * self.area)[:, None])
        # Simetría exacta (el producto matricial puede sumar en distinto orden
        # las entradas (i, j) y (j, i)).
        k = 0.5 * (k + k.T)
        return s, k, new_states

    def __repr__(self) -> str:
        n_comp = self.n_fibers - self._n_declared
        comp = f", compensation={n_comp}" if n_comp else ""
        return (f"FiberSection(n_fibers={self.n_fibers}{comp}, "
                f"materials={[type(m).__name__ for m in self._materials]}, GJ={self.GJ})")
