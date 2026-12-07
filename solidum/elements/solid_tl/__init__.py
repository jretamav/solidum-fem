"""Sólidos en Lagrangiano total (N1: giros y desplazamientos grandes,
deformaciones pequeñas; ADR 0046, spec ``docs/specs/Quad4TL.md``).

- ``solid_2d`` — :class:`Tri3TL`, :class:`Tri6TL`, :class:`Quad4TL`,
  :class:`Quad8TL`, :class:`Quad9TL`.
- ``solid_3d`` — :class:`Tet4TL`, :class:`Tet10TL`, :class:`Hex8TL`,
  :class:`Hex20TL`, :class:`Hex27TL`.
- ``_shared`` — base :class:`TotalLagrangianSolid` y núcleos compilados.
"""
from solidum.elements.solid_tl.solid_2d import Quad4TL, Quad8TL, Quad9TL, Tri3TL, Tri6TL
from solidum.elements.solid_tl.solid_3d import Hex8TL, Hex20TL, Hex27TL, Tet4TL, Tet10TL

__all__ = [
    "Tri3TL", "Tri6TL", "Quad4TL", "Quad8TL", "Quad9TL",
    "Tet4TL", "Tet10TL", "Hex8TL", "Hex20TL", "Hex27TL",
]
