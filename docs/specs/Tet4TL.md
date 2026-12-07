# Tet4TL — tetraedro lineal de 4 nodos en Lagrangiano total (extensión de `Quad4TL`)

> Spec corta tipo extensión (Reglas §4): la formulación de la familia (cinemática, forma débil, $\mathbf B_L$, rigidez geométrica, presión seguidora, salida, rango, energía y dinámica) está en [`Quad4TL`](Quad4TL.md) y la arquitectura en el ADR 0046. Aquí sólo lo que cambia.

## Lo que cambia respecto de `Quad4TL`

- **Padre**: [`Tet4`](Tet4.md), tetraedro lineal de 4 nodos: mismos nodos y numeración, funciones de forma, celda de referencia, cargas muertas y masa.
- **Cuadratura**: 1 punto (baricentro), la del padre, con sus mismas opciones y avisos; §11 de la familia (al menos el orden de la integración lineal; sin estabilización de reloj de arena en N1).
- F, E y S son constantes en el elemento (un punto).
- Con $\mathbf u = \mathbf 0$ la rigidez es exactamente la del padre (familia, §9).

## Contrato de implementación

```yaml
name: Tet4TL
kind: element
status: draft

interface:
  dof_names: [ux, uy, uz]
  n_nodes: 4
  strain_dim: 6                 # Voigt de Green-Lagrange [E_11, E_22, E_33, 2E_12, 2E_23, 2E_13]
  n_integration_points: 1

admission:                # la de la familia (spec Quad4TL; criterio de Reglas.md §1)
  textbooks:
    - bathe: "§6.2.3, Tabla 6.2 (Lagrangiano total); §6.6.1, p. 584 (materiales de desplazamientos infinitesimales en (E, S))"
    - zienkiewicz_taylor: "vol. 2, 6.ª ed., §5.3.1 (Lagrangiano total)"
    - belytschko_liu_moran: "2.ª ed., §4.7–4.9 (Lagrangiano total)"
  general_codes:
    - diana: "análisis geométricamente no lineal TOTAL: Green-Lagrange y PK2 (Teoría §63.2)"
    - code_aster: "DEFORMATION = GROT_GDEP y GREEN_LAGRANGE (U4.51.11 §4.6)"

parameters: []

material_contract:
  signature: "compute_state(E, state) -> (S, ∂S/∂E, state')"
  strain_kind: "Voigt 3D de Green-Lagrange; el esfuerzo es PK2"

conventions:
  voigt: "[11, 22, 33, 12, 23, 13] con 2E_ij (engineering)"
  node_orientation: "la del padre"

acceptance:
  verification:
    - name: pruebas de la familia
      setup: "las de verificación de la spec Quad4TL con este elemento: giro rígido finito, fuerzas objetivas y derivadas de la energía, parche de F constante, tangente por diferencias finitas, reducción al padre, por lotes = por elemento"
      expect: "las de la spec Quad4TL"
      tol_rel: 1.0e-9

references:
  - "Spec Quad4TL (formulación de la familia); ADR 0046."
```

## Implementación

- Archivo: `solidum/elements/solid_tl/solid_3d.py`; base e integrador común en `solidum/elements/solid_tl/_shared.py`.
- Clase: `Tet4TL(TotalLagrangianSolid, Tet4)`.

## Diálogo

- *(vacío; las decisiones de la familia están en el Diálogo de `Quad4TL`)*
