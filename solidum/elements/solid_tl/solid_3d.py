"""Sólidos 3D en Lagrangiano total (ADR 0046; spec ``docs/specs/Quad4TL.md``).

Cada clase es su elemento padre con la cinemática de Lagrangiano total
(:class:`~solidum.elements.solid_tl._shared.TotalLagrangianSolid`): mismos
nodos, interpolación, cuadratura, cargas muertas, masa y celda de referencia.
Cada una declara en su propio cuerpo las cinco declaraciones del punto 1 del
ADR 0046 (lo exige un barrido). Parámetros los del padre; el material recibe
``E`` de Green-Lagrange y devuelve ``S`` de Piola-Kirchhoff (spec §3).
"""
from solidum.elements.solid_3d._shared import (
    _batch_grad_hex8,
    _batch_grad_hex20,
    _batch_grad_hex27,
    _batch_grad_tet4,
    _batch_grad_tet10,
    _batch_kin_hex8,
    _batch_kin_hex20,
    _batch_kin_hex27,
    _batch_kin_tet4,
    _batch_kin_tet10,
)
from solidum.elements.solid_3d.hex8 import Hex8
from solidum.elements.solid_3d.hex20 import Hex20
from solidum.elements.solid_3d.hex27 import Hex27
from solidum.elements.solid_3d.tet4 import Tet4
from solidum.elements.solid_3d.tet10 import Tet10
from solidum.core.element import TOTAL_LAGRANGIAN
from solidum.elements.solid_tl._shared import TotalLagrangianSolid
from solidum.registry import ElementRegistry


@ElementRegistry.register
class Tet4TL(TotalLagrangianSolid, Tet4):
    """Tetraedro lineal en Lagrangiano total (spec ``Tet4TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_tet4
    BATCH_GRADIENT = _batch_grad_tet4
    BATCH_FORMULATION = TOTAL_LAGRANGIAN


@ElementRegistry.register
class Tet10TL(TotalLagrangianSolid, Tet10):
    """Tetraedro cuadrático en Lagrangiano total (spec ``Tet10TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_tet10
    BATCH_GRADIENT = _batch_grad_tet10
    BATCH_FORMULATION = TOTAL_LAGRANGIAN


@ElementRegistry.register
class Hex8TL(TotalLagrangianSolid, Hex8):
    """Hexaedro trilineal en Lagrangiano total (spec ``Hex8TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_hex8
    BATCH_GRADIENT = _batch_grad_hex8
    BATCH_FORMULATION = TOTAL_LAGRANGIAN


@ElementRegistry.register
class Hex20TL(TotalLagrangianSolid, Hex20):
    """Hexaedro serendípito en Lagrangiano total (spec ``Hex20TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_hex20
    BATCH_GRADIENT = _batch_grad_hex20
    BATCH_FORMULATION = TOTAL_LAGRANGIAN


@ElementRegistry.register
class Hex27TL(TotalLagrangianSolid, Hex27):
    """Hexaedro de Lagrange de 27 nodos en Lagrangiano total (spec
    ``Hex27TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_hex27
    BATCH_GRADIENT = _batch_grad_hex27
    BATCH_FORMULATION = TOTAL_LAGRANGIAN
