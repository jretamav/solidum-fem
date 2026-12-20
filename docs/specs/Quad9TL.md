# Quad9TL — cuadrilátero de Lagrange de 9 nodos en Lagrangiano total (extensión de `Quad4TL`)

> Spec corta tipo extensión (Reglas §4): la formulación de la familia (cinemática, forma débil, $\mathbf B_L$, rigidez geométrica, presión seguidora, salida, rango, energía y dinámica) está en [`Quad4TL`](Quad4TL.md) y la arquitectura en el ADR 0046. Aquí sólo lo que cambia.

## Lo que cambia respecto de `Quad4TL`

- **Padre**: [`Quad9`](Quad9.md), cuadrilátero de Lagrange de 9 nodos: mismos nodos y numeración, funciones de forma, celda de referencia, cargas muertas y masa.
- **Cuadratura**: Gauss 3×3 por omisión, la del padre, con sus mismas opciones y avisos; §11 de la familia (al menos el orden de la integración lineal; sin estabilización de reloj de arena en N1).
- Deformación plana o esfuerzo plano según el material, con espesor constante $t_0$ (familia, §2 y §14).
- Con $\mathbf u = \mathbf 0$ la rigidez es exactamente la del padre (familia, §9).

## Contrato de implementación

```yaml
name: Quad9TL
kind: element
status: draft

interface:
  dof_names: [ux, uy]
  n_nodes: 9
  strain_dim: 3                 # Voigt de Green-Lagrange [E_11, E_22, 2E_12]
  n_integration_points: 9

admission:                # la de la familia (spec Quad4TL; criterio de Reglas.md §1)
  textbooks:
    - bathe: "§6.2.3, Tabla 6.2 (Lagrangiano total); §6.6.1, p. 584 (materiales de desplazamientos infinitesimales en (E, S))"
    - zienkiewicz_taylor: "vol. 2, 6.ª ed., §5.3.1 (Lagrangiano total)"
    - belytschko_liu_moran: "2.ª ed., §4.7–4.9 (Lagrangiano total)"
  general_codes:
    - diana: "análisis geométricamente no lineal TOTAL: Green-Lagrange y PK2 (Teoría §63.2)"
    - code_aster: "DEFORMATION = GROT_GDEP y GREEN_LAGRANGE (U4.51.11 §4.6)"

parameters:
  - { name: thickness, type: float, domain: positive, required: false, default: 1.0, desc: "espesor de referencia t₀; constante en N1" }
  - { name: quadrature, type: tuple, required: false, default: "3x3" }

material_contract:
  signature: "compute_state(E, state) -> (S, ∂S/∂E, state')"
  strain_kind: "Voigt 2D de Green-Lagrange; el esfuerzo es PK2"

conventions:
  voigt: "[11, 22, 12] con 2E_12 (engineering)"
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

- Archivo: `solidum/elements/solid_tl/solid_2d.py`; base e integrador común en `solidum/elements/solid_tl/_shared.py`.
- Clase: `Quad9TL(TotalLagrangianSolid, Quad9)`.

## Diálogo

- *(vacío; las decisiones de la familia están en el Diálogo de `Quad4TL`)*
