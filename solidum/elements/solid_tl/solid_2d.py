"""Sólidos 2D en Lagrangiano total (ADR 0046; spec ``docs/specs/Quad4TL.md``).

Cada clase es su elemento padre con la cinemática de Lagrangiano total
(:class:`~solidum.elements.solid_tl._shared.TotalLagrangianSolid`): mismos
nodos, interpolación, cuadratura, cargas muertas, masa y celda de referencia.
Cada una declara en su propio cuerpo las cinco declaraciones del punto 1 del
ADR 0046 (lo exige un barrido). Parámetros los del padre (``thickness`` y,
salvo ``Tri3TL``, ``quadrature``); el material recibe ``E`` de Green-Lagrange y
devuelve ``S`` de Piola-Kirchhoff (spec §3).
"""
from solidum.elements.solid_2d._shared import (
    _batch_grad_quad4,
    _batch_grad_quad8,
    _batch_grad_quad9,
    _batch_grad_tri3,
    _batch_grad_tri6,
    _batch_kin_quad4,
    _batch_kin_quad8,
    _batch_kin_quad9,
    _batch_kin_tri3,
    _batch_kin_tri6,
)
from solidum.elements.solid_2d.quad4 import Quad4
from solidum.elements.solid_2d.quad8 import Quad8
from solidum.elements.solid_2d.quad9 import Quad9
from solidum.elements.solid_2d.tri3 import Tri3
from solidum.elements.solid_2d.tri6 import Tri6
from solidum.core.element import TOTAL_LAGRANGIAN
from solidum.elements.solid_tl._shared import TotalLagrangianSolid
from solidum.registry import ElementRegistry


@ElementRegistry.register
class Tri3TL(TotalLagrangianSolid, Tri3):
    """Triángulo lineal en Lagrangiano total (spec ``Tri3TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_tri3
    BATCH_GRADIENT = _batch_grad_tri3
    BATCH_FORMULATION = TOTAL_LAGRANGIAN


@ElementRegistry.register
class Tri6TL(TotalLagrangianSolid, Tri6):
    """Triángulo cuadrático en Lagrangiano total (spec ``Tri6TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_tri6
    BATCH_GRADIENT = _batch_grad_tri6
    BATCH_FORMULATION = TOTAL_LAGRANGIAN


@ElementRegistry.register
class Quad4TL(TotalLagrangianSolid, Quad4):
    """Cuadrilátero bilineal en Lagrangiano total: giros y desplazamientos
    grandes con deformaciones pequeñas (N1; spec ``Quad4TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_quad4
    BATCH_GRADIENT = _batch_grad_quad4
    BATCH_FORMULATION = TOTAL_LAGRANGIAN


@ElementRegistry.register
class Quad8TL(TotalLagrangianSolid, Quad8):
    """Cuadrilátero serendípito en Lagrangiano total (spec ``Quad8TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_quad8
    BATCH_GRADIENT = _batch_grad_quad8
    BATCH_FORMULATION = TOTAL_LAGRANGIAN


@ElementRegistry.register
class Quad9TL(TotalLagrangianSolid, Quad9):
    """Cuadrilátero de Lagrange de 9 nodos en Lagrangiano total (spec
    ``Quad9TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_quad9
    BATCH_GRADIENT = _batch_grad_quad9
    BATCH_FORMULATION = TOTAL_LAGRANGIAN
