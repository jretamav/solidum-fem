"""Esfuerzo y deformación por punto de la salida de los sólidos (serie H3, 2026-12-17).

La regla única con que la salida forma las dos medidas de cada punto de un
sólido (revisiones del arquitecto del diff de H3, hallazgo 2; del plan del
acceso a la deformación, hallazgo 5; y del plan del gemelo del esfuerzo):

- :class:`PointStresses`: el esfuerzo ``stress`` (σ en los sólidos de
  cinemática lineal, Cauchy en los que convierten su estado) y ``pk2``
  (PK2; σ en los de cinemática lineal, el mismo arreglo), ``(n, 6)`` en el
  Voigt 3D del proyecto ``[xx, yy, zz, xy, yz, xz]``. Sin bandera de plano:
  la principal y Von Mises del esfuerzo son las del tensor completo, con la
  componente ``zz`` en 2D;
- :class:`PointStrains`: la deformación ``strain`` (ε, o Almansi en los que
  convierten su estado) y Green-Lagrange ``green_lagrange`` (ε en los de
  cinemática lineal), ``(n, 6)`` con cortante *engineering*, y ``planar``:
  la deformación del elemento es la del plano (Voigt de 3 componentes), la
  única forma de decidir la principal del plano;
- :class:`PointFields`: las dos medidas de una lectura (``None`` la que no se
  pidió) y :data:`POINT_FIELD_OF`, la tabla única de cada variable de salida
  con su medida y su campo (:func:`point_field`).

En 2D la componente ``zz`` la da el material para el esfuerzo del plano del
punto, por los accesos únicos de la componente fuera del plano
(``Element.point_out_of_plane_stress`` / ``_strain``,
``Family.points_out_of_plane_stress`` / ``_strain``): σ_zz la da todo
material plano (sin ella, error); ε_zz, la del material, o desconocida donde
no la da (esfuerzo plano con un material sin fórmula; en deformación plana
vale 0 con cualquiera), nunca un 0 falso. Lo desconocido viaja **fuera de
banda**, en ``PointStrains.zz_known`` (el valor lleva además ``NaN``, que no
se usa para decidirlo): la salida no confunde así un desconocido con un
desbordamiento (ADR 0049, punto 12, paso 6a-ii). En un elemento que convierte
su estado, Cauchy y PK2 ya vienen en seis componentes y las deformaciones 33,
con su máscara, en las claves de ``point_output``
(:data:`POINT_OUTPUT_OUT_OF_PLANE_KEYS`).

La regla **recibe la evaluación** (σ, ε y el esfuerzo del plano con que se
forman las ``zz``): el acceso ``Element.output_point_fields`` /
``Family.output_point_fields`` la llama con la ε de ``U`` y **una**
evaluación del esfuerzo de salida (``output_point_stresses``: el registro
donde vale, con las variables de ``trial``), la de la nube de puntos y la
historia; el VTK por celda, función pura de ``(dominio, U)``, con la σ y la ε
de su propia reevaluación en ``U`` (variables confirmadas). Un lector que ya
tiene la salida ``point_output`` de un elemento que convierte su estado la
convierte con :func:`point_stresses_from_output` y
:func:`point_strains_from_output` en vez de pedirla otra vez.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

#: Claves de ``point_output`` que da además, en 2D, todo elemento que convierte
#: su estado (H3, 2026-12-17): las componentes 33 de Almansi y de Green-Lagrange
#: ``(n_g,)`` (``NaN`` donde el material no la da) y la máscara booleana
#: ``(n_g,)`` de dónde la da (ADR 0049, punto 12, paso 6a-ii: lo desconocido,
#: fuera de banda). Las piden la plantilla por elemento, la de las familias y
#: :func:`point_strains_from_output`; lo exige un barrido (revisión del
#: arquitecto de H3, hallazgo 3). ``core/element.py`` la reexporta.
POINT_OUTPUT_OUT_OF_PLANE_KEYS = ("strain_zz", "green_lagrange_strain_zz", "strain_zz_known")

#: Cada variable de salida por punto de los sólidos con su medida de
#: :class:`PointFields` y su campo: la tabla única de los lectores (historia).
#: Una variable que no está es error, nunca otra medida en su lugar (revisión
#: del arquitecto del plan del gemelo del esfuerzo, hallazgo 2).
POINT_FIELD_OF = {
    "stress": ("stress_measures", "stress"),
    "pk2_stress": ("stress_measures", "pk2"),
    "strain": ("strain_measures", "strain"),
    "green_lagrange_strain": ("strain_measures", "green_lagrange"),
}


class PointStresses(NamedTuple):
    """El esfuerzo de los puntos de la salida de un sólido (arreglos de sólo
    lectura; en los de cinemática lineal ``pk2`` es el mismo arreglo que
    ``stress``). Su principal y su Von Mises son las del tensor completo."""
    #: ``(n, 6)``: σ o Cauchy, ``[xx, yy, zz, xy, yz, xz]``.
    stress: np.ndarray
    #: ``(n, 6)``: PK2 (σ en los sólidos de cinemática lineal).
    pk2: np.ndarray


class PointStrains(NamedTuple):
    """La deformación de los puntos de la salida de un sólido (arreglos de
    sólo lectura; en los de cinemática lineal ``green_lagrange`` es el mismo
    arreglo que ``strain``)."""
    #: ``(n, 6)``: ε o Almansi, ``[xx, yy, zz, xy, yz, xz]``, cortante *engineering*.
    strain: np.ndarray
    #: ``(n, 6)``: Green-Lagrange (ε en los sólidos de cinemática lineal).
    green_lagrange: np.ndarray
    #: La deformación del elemento es la del plano (Voigt de 3 componentes).
    planar: bool
    #: ``(n,)`` booleano: el material da ``ε_zz`` en el punto (en 2D; en 3D,
    #: siempre). ``None``: en todos. Lo desconocido viaja aquí, fuera de banda,
    #: no en el ``NaN`` del valor (ADR 0049, punto 12, paso 6a-ii).
    zz_known: np.ndarray | None = None


class PointFields(NamedTuple):
    """Las medidas de una lectura de la salida por punto de un sólido
    (``output_point_fields``): ``None`` la que no se pidió. Los nombres de los
    campos no son los del registro de esfuerzos (``ElementState.stresses``),
    que vigila otra prueba sintáctica."""
    stress_measures: PointStresses | None
    strain_measures: PointStrains | None


def point_field(fields: PointFields, var: str) -> np.ndarray:
    """El campo ``(n, 6)`` de la variable de salida ``var`` en ``fields``, por
    :data:`POINT_FIELD_OF`. Una variable desconocida, o una medida que no se
    pidió, es error."""
    entry = POINT_FIELD_OF.get(var)
    if entry is None:
        raise ValueError(f"Medida por punto {var!r} desconocida: se admiten "
                         f"{sorted(POINT_FIELD_OF)} (POINT_FIELD_OF de core/point_fields.py).")
    measure, field = entry
    value = getattr(fields, measure)
    if value is None:
        raise ValueError(f"La lectura no trae {measure}: pídala en output_point_fields "
                         f"(stresses=True o strains=True) para leer {var!r}.")
    return getattr(value, field)


def require_measures(stresses: bool, strains: bool) -> None:
    """Error si una lectura no pide ninguna medida."""
    if not (stresses or strains):
        raise ValueError("output_point_fields: pida al menos una medida (stresses=True o "
                         "strains=True).")


def solid_output_error(name: str) -> NotImplementedError:
    """El error de pedir las medidas de sólido de un elemento que no lo es."""
    return NotImplementedError(
        f"{name} no tiene esfuerzo ni deformación de sólido por punto (sólo los sólidos: "
        f"magnitud STRAIN de 3 o 6 componentes con compute_gauss_state; "
        f"has_solid_point_output). El esfuerzo por punto de barras e interfaces se lee con "
        f"output_point_stresses.")


def _voigt6(v: np.ndarray, zz: np.ndarray) -> np.ndarray:
    """``(n, 6)`` desde un Voigt ``(n, 6)`` (copia) o ``(n, 3)`` con la
    componente ``zz`` dada: la compleción única de las dos medidas."""
    if v.shape[1] == 6:
        return np.array(v, dtype=float)
    out = np.zeros((v.shape[0], 6))
    out[:, 0] = v[:, 0]
    out[:, 1] = v[:, 1]
    out[:, 2] = zz
    out[:, 3] = v[:, 2]
    return out


def _check_width(v: np.ndarray, what: str) -> None:
    if v.shape[1] not in (3, 6):
        raise ValueError(
            f"{what} por punto con {v.shape[1]} componentes; se esperaban 3 (Voigt 2D) ó 6 "
            f"(Voigt 3D).")


def strain_six(v, ezz=None) -> np.ndarray:
    """``(n, 6)`` desde una deformación en Voigt *engineering* ``(n, 6)`` o
    ``(n, 3)`` (2D, con ``ε_zz = ezz``; ``NaN`` si es ``None``: no se sabe,
    nunca un 0 falso). ``n = 0`` da ``(0, 6)``."""
    v = _plane_rows(v)
    _check_width(v, "Deformaciones")
    zz = np.nan if ezz is None else np.asarray(ezz, dtype=float).reshape(-1)
    return _voigt6(v, zz)


def stress_six(v, szz=None) -> np.ndarray:
    """``(n, 6)`` desde un esfuerzo en Voigt ``(n, 6)`` o ``(n, 3)`` (2D, con
    ``σ_zz = szz``, obligatoria: todo material plano la da, y sin ella sería
    un 0 falso). ``n = 0`` da ``(0, 6)``."""
    v = _plane_rows(v)
    _check_width(v, "Esfuerzos")
    if v.shape[1] == 3 and szz is None:
        raise ValueError("Esfuerzo del plano sin σ_zz: la componente fuera del plano la da el "
                         "material (point_out_of_plane_stress / points_out_of_plane_stress).")
    return _voigt6(v, None if szz is None else np.asarray(szz, dtype=float).reshape(-1))


def _frozen(*arrays):
    for a in arrays:
        a.setflags(write=False)


def _plane_rows(v) -> np.ndarray:
    """``(P, n_v)`` desde ``(…, n_v)``: el último eje son las componentes
    (también con cero puntos, donde ``reshape(0, -1)`` no sabe la anchura)."""
    v = np.asarray(v, dtype=float)
    if v.ndim < 2:
        raise ValueError(f"Medidas por punto con forma {v.shape}: se esperaba "
                         f"(puntos, componentes).")
    return v.reshape(-1, v.shape[-1])


# ---------------------------------------------------------------------------
# Esfuerzo
# ---------------------------------------------------------------------------

def _small_strain_stresses(sigma: np.ndarray, szz) -> PointStresses:
    s6 = stress_six(sigma, szz)
    _frozen(s6)
    return PointStresses(s6, s6)


def element_point_stresses(elem, sigma, trial: bool = False) -> PointStresses:
    """El esfuerzo de los puntos de un sólido de cinemática lineal desde una
    evaluación: ``sigma`` ``(n_g, n_v)`` y, en 2D, ``σ_zz`` del material para
    el esfuerzo del plano de cada punto con las variables confirmadas (o, con
    ``trial``, las de prueba), por el acceso único
    ``Element.point_out_of_plane_stress``."""
    sigma = _plane_rows(sigma)
    szz = None
    if sigma.shape[1] == 3:
        szz = np.array([float(elem.point_out_of_plane_stress(g, s, trial))
                        for g, s in enumerate(sigma)], dtype=float)
    return _small_strain_stresses(sigma, szz)


def family_point_stresses(fam, sigma, rows, trial: bool = False) -> PointStresses:
    """El gemelo por familias de :func:`element_point_stresses`: ``sigma`` de
    las filas ``rows`` (índices de fila de los arreglos de estado de la
    familia ``fam``), con ``Family.points_out_of_plane_stress``."""
    sigma = _plane_rows(sigma)
    szz = None
    if sigma.shape[1] == 3:
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        szz = (np.zeros(0) if rows.size == 0
               else np.asarray(fam.points_out_of_plane_stress(sigma, rows, trial),
                               dtype=float).reshape(rows.size))
    return _small_strain_stresses(sigma, szz)


def point_stresses_from_output(po: dict) -> PointStresses:
    """El esfuerzo de los puntos desde la salida ``point_output`` de un
    elemento (o de una familia) que convierte su estado: Cauchy y PK2, ya en
    seis componentes también en 2D (contrato de
    ``Element.compute_point_output``)."""
    cauchy = _plane_rows(po["stress"])
    pk2 = _plane_rows(po["pk2_stress"])
    for v, name in ((cauchy, "stress"), (pk2, "pk2_stress")):
        if v.shape[1] != 6:
            raise ValueError(
                f"La salida point_output de un sólido que convierte su estado trae {name!r} con "
                f"{v.shape[1]} componentes: el contrato de Element.compute_point_output pide "
                f"las seis, también en 2D.")
    s6, p6 = np.array(cauchy), np.array(pk2)
    _frozen(s6, p6)
    return PointStresses(s6, p6)


# ---------------------------------------------------------------------------
# Deformación
# ---------------------------------------------------------------------------

def _small_strain(eps: np.ndarray, ezz) -> PointStrains:
    e6 = strain_six(eps, ezz)
    known = np.full(e6.shape[0], ezz is not None or eps.shape[1] == 6)
    _frozen(e6, known)
    return PointStrains(e6, e6, eps.shape[1] == 3, known)


def element_point_strains(elem, eps, sigma, trial: bool = False) -> PointStrains:
    """La deformación de los puntos de un sólido de cinemática lineal desde
    una evaluación: ``eps`` ``(n_g, n_v)`` y, en 2D, ``ε_zz`` del material para
    el esfuerzo del plano ``sigma`` de cada punto con las variables
    confirmadas (o, con ``trial``, las de prueba), por el acceso único
    ``Element.point_out_of_plane_strain``."""
    from solidum.core.material import out_of_plane_strain_values
    eps = _plane_rows(eps)
    ezz = None
    if eps.shape[1] == 3:
        values = [elem.point_out_of_plane_strain(g, np.asarray(s, dtype=float), trial)
                  for g, s in enumerate(sigma)]
        ezz = out_of_plane_strain_values(getattr(elem, "material", elem), values)
    return _small_strain(eps, ezz)


def family_point_strains(fam, eps, sigma, rows, trial: bool = False) -> PointStrains:
    """El gemelo por familias de :func:`element_point_strains`: ``eps`` y
    ``sigma`` de las filas ``rows`` (índices de fila de los arreglos de estado
    de la familia ``fam``), con ``Family.points_out_of_plane_strain``."""
    eps = _plane_rows(eps)
    ezz = None
    if eps.shape[1] == 3:
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        if rows.size:
            ezz = fam.points_out_of_plane_strain(np.asarray(sigma, dtype=float).reshape(-1, 3),
                                                 rows, trial)
        if ezz is not None:
            ezz = np.asarray(ezz, dtype=float).reshape(rows.size)
    return _small_strain(eps, ezz)


def point_strains_from_output(po: dict) -> PointStrains:
    """La deformación de los puntos desde la salida ``point_output`` de un
    elemento (o de una familia) que convierte su estado: Almansi y
    Green-Lagrange, en 2D con las componentes 33 de la plantilla
    (:data:`POINT_OUTPUT_OUT_OF_PLANE_KEYS`). Si faltan en 2D, error que nombra
    el contrato."""
    strain_key, gl_key, known_key = POINT_OUTPUT_OUT_OF_PLANE_KEYS
    eps = _plane_rows(po["strain"])
    gl = _plane_rows(po["green_lagrange_strain"])
    planar = eps.shape[1] == 3
    missing = [k for k in POINT_OUTPUT_OUT_OF_PLANE_KEYS if k not in po]
    if missing and planar:
        raise ValueError(
            f"La salida point_output de un sólido 2D que convierte su estado no trae "
            f"{missing}: el contrato de Element.compute_point_output pide en 2D la componente 33 "
            f"de las deformaciones (NaN donde el material no la da) y la máscara de dónde la "
            f"da.")
    e6 = strain_six(eps, po.get(strain_key))
    gl6 = strain_six(gl, po.get(gl_key))
    known = (np.asarray(po[known_key], dtype=bool).reshape(e6.shape[0]).copy() if planar
             else np.ones(e6.shape[0], dtype=bool))
    _frozen(e6, gl6, known)
    return PointStrains(e6, gl6, planar, known)


def empty_point_strains(planar: bool) -> PointStrains:
    """Ningún punto: ``(0, 6)``."""
    e6 = np.zeros((0, 6))
    known = np.zeros(0, dtype=bool)
    _frozen(e6, known)
    return PointStrains(e6, e6, planar, known)
