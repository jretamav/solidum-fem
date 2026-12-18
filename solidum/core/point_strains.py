"""Deformación por punto de la salida de los sólidos (serie H3, 2026-12-17).

La regla única con que la salida forma la deformación de cada punto de un
sólido (revisión del arquitecto del diff de H3, hallazgo 2, y de su plan):

- :class:`PointStrains`: la deformación ``strain`` (ε en los sólidos de
  cinemática lineal, Almansi en los que convierten su estado) y Green-Lagrange
  ``green_lagrange`` (ε en los de cinemática lineal), las dos ``(n, 6)`` en el
  Voigt 3D del proyecto ``[xx, yy, zz, xy, yz, xz]`` con cortante
  *engineering*, y ``planar``: la deformación del elemento es la del plano
  (Voigt de 3 componentes), la única forma de decidir la principal del plano;
- en 2D la componente ``zz`` la da el material (``out_of_plane_strain``) para
  el esfuerzo del plano del punto, por el acceso único de la componente fuera
  del plano (``Element.point_out_of_plane_strain``,
  ``Family.points_out_of_plane_strain``): ``NaN`` donde no la da, nunca un 0
  falso; en un elemento que convierte su estado, las claves 33 de
  ``point_output`` (:data:`POINT_OUTPUT_OUT_OF_PLANE_KEYS`).

La regla **recibe la evaluación** (ε y el esfuerzo del plano con que se forma
la ``zz``): el acceso ``Element.output_point_strains`` /
``Family.output_point_strains`` la llama con la ε de ``U`` y el esfuerzo de
salida (``output_point_stresses``, el registro donde vale, con las variables de
``trial``), el de la nube de puntos y la historia; el VTK por celda, función
pura de ``(dominio, U)``, con la ε y la σ de su propia reevaluación en ``U``
(variables confirmadas). Un lector que ya tiene la salida ``point_output`` de
un elemento que convierte su estado la convierte con
:func:`point_strains_from_output` en vez de pedirla otra vez.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

#: Claves de ``point_output`` que da además, en 2D, todo elemento que convierte
#: su estado (H3, 2026-12-17): las componentes 33 de Almansi y de Green-Lagrange
#: ``(n_g,)``, ``NaN`` donde el material no la da. Las piden la plantilla por
#: elemento, la de las familias y :func:`point_strains_from_output`; lo exige un
#: barrido (revisión del arquitecto de H3, hallazgo 3). ``core/element.py`` la
#: reexporta.
POINT_OUTPUT_OUT_OF_PLANE_KEYS = ("strain_zz", "green_lagrange_strain_zz")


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


def strain_six(v, ezz=None) -> np.ndarray:
    """``(n, 6)`` desde una deformación en Voigt *engineering* ``(n, 6)`` o
    ``(n, 3)`` (2D, con ``ε_zz = ezz``; ``NaN`` si es ``None``: no se sabe,
    nunca un 0 falso). ``n = 0`` da ``(0, 6)``."""
    v = _plane_rows(v)
    if v.shape[1] == 6:
        return np.array(v, dtype=float)
    if v.shape[1] == 3:
        out = np.zeros((v.shape[0], 6))
        out[:, 0] = v[:, 0]
        out[:, 1] = v[:, 1]
        out[:, 2] = np.nan if ezz is None else np.asarray(ezz, dtype=float).reshape(-1)
        out[:, 3] = v[:, 2]
        return out
    raise ValueError(
        f"Deformaciones por punto con {v.shape[1]} componentes; se esperaban 3 (Voigt 2D) "
        f"ó 6 (Voigt 3D).")


def _frozen(*arrays):
    for a in arrays:
        a.setflags(write=False)


def _small_strain(eps: np.ndarray, ezz) -> PointStrains:
    e6 = strain_six(eps, ezz)
    _frozen(e6)
    return PointStrains(e6, e6, eps.shape[1] == 3)


def _plane_rows(eps) -> np.ndarray:
    """``(P, n_v)`` desde ``(…, n_v)``: el último eje son las componentes
    (también con cero puntos, donde ``reshape(0, -1)`` no sabe la anchura)."""
    eps = np.asarray(eps, dtype=float)
    if eps.ndim < 2:
        raise ValueError(f"Deformaciones por punto con forma {eps.shape}: se esperaba "
                         f"(puntos, componentes).")
    return eps.reshape(-1, eps.shape[-1])


def element_point_strains(elem, eps, sigma, trial: bool = False) -> PointStrains:
    """La deformación de los puntos de un sólido de cinemática lineal desde
    una evaluación: ``eps`` ``(n_g, n_v)`` y, en 2D, ``ε_zz`` del material para
    el esfuerzo del plano ``sigma`` de cada punto con las variables
    confirmadas (o, con ``trial``, las de prueba), por el acceso único
    ``Element.point_out_of_plane_strain``."""
    eps = _plane_rows(eps)
    ezz = None
    if eps.shape[1] == 3:
        values = (elem.point_out_of_plane_strain(g, np.asarray(s, dtype=float), trial)
                  for g, s in enumerate(sigma))
        ezz = np.array([np.nan if v is None else float(v) for v in values], dtype=float)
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
        ezz = (np.full(rows.size, np.nan) if ezz is None
               else np.asarray(ezz, dtype=float).reshape(rows.size))
    return _small_strain(eps, ezz)


def point_strains_from_output(po: dict) -> PointStrains:
    """La deformación de los puntos desde la salida ``point_output`` de un
    elemento (o de una familia) que convierte su estado: Almansi y
    Green-Lagrange, en 2D con las componentes 33 de la plantilla
    (:data:`POINT_OUTPUT_OUT_OF_PLANE_KEYS`). Si faltan en 2D, error que nombra
    el contrato."""
    strain_key, gl_key = POINT_OUTPUT_OUT_OF_PLANE_KEYS
    eps = _plane_rows(po["strain"])
    gl = _plane_rows(po["green_lagrange_strain"])
    planar = eps.shape[1] == 3
    missing = [k for k in POINT_OUTPUT_OUT_OF_PLANE_KEYS if k not in po]
    if missing and planar:
        raise ValueError(
            f"La salida point_output de un sólido 2D que convierte su estado no trae "
            f"{missing}: el contrato de Element.compute_point_output pide en 2D la componente 33 "
            f"de las deformaciones (NaN donde el material no la da).")
    e6 = strain_six(eps, po.get(strain_key))
    gl6 = strain_six(gl, po.get(gl_key))
    _frozen(e6, gl6)
    return PointStrains(e6, gl6, planar)


def empty_point_strains(planar: bool) -> PointStrains:
    """Ningún punto: ``(0, 6)``."""
    e6 = np.zeros((0, 6))
    _frozen(e6)
    return PointStrains(e6, e6, planar)
