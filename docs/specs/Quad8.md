# Quad8 — cuadrilátero serendípito 2D de orden 2

> Elemento sólido 2D de orden cuadrático con interpolación serendípita.
> Reproduce exactamente campos hasta $Q_2^{seren}$ (todos los polinomios de grado total ≤ 2 más algunos de orden 3 sin el término $\xi^2\eta^2$). Mucho más preciso que `Quad4` en flexión y geometrías curvas con el mismo grado de malla.

---

## Especificación física

### 0. Descripción general
Cuadrilátero plano de 8 nodos: 4 vértices + 4 nodos en los puntos medios de los bordes. Pequeñas deformaciones, isoparamétrico.

### 1. Cinemática de desplazamientos
$$u_x(\xi, \eta) = \sum_{i=1}^{8} N_i(\xi, \eta)\, u_x^{(i)}, \qquad u_y(\xi, \eta) = \sum_{i=1}^{8} N_i(\xi, \eta)\, u_y^{(i)}.$$

### 2. Cinemática de deformaciones
Voigt 2D $[\varepsilon_{xx}, \varepsilon_{yy}, \gamma_{xy}]$, idéntica al `Quad4`.

### 3. Ecuación constitutiva
Material 2D (`STRAIN_DIM = 3`).

### 4-5. Equilibrio
Idénticas a `Quad4`.

---

## Formulación numérica

### 6. Discretización
Nodos en orden estándar: 0-3 vértices antihorarios desde $(-1, -1)$; 4 medio del borde 0-1, 5 medio del 1-2, 6 medio del 2-3, 7 medio del 3-0. Mapeo isoparamétrico.

### 7. Funciones de forma serendípitas
Vértices ($i = 0, 1, 2, 3$ con $(\xi_i, \eta_i) \in \{\pm 1\}^2$):
$$N_i = \tfrac{1}{4}(1 + \xi_i\xi)(1 + \eta_i\eta)(\xi_i\xi + \eta_i\eta - 1).$$

Medios de borde:
- Bordes con $\xi = 0$ (nodos 4, 6): $N_i = \tfrac{1}{2}(1 - \xi^2)(1 + \eta_i\eta)$ con $\eta_i = \mp 1$.
- Bordes con $\eta = 0$ (nodos 5, 7): $N_i = \tfrac{1}{2}(1 + \xi_i\xi)(1 - \eta^2)$ con $\xi_i = \pm 1$.

### 8. Matriz $\mathbf B$
Ensamblaje estándar a partir de $\partial N_i / \partial x = \mathbf J^{-1} \partial N_i / \partial \xi$. Tamaño $3 \times 16$.

### 9-10. Rigidez y fuerzas internas
$$\mathbf K_e = \int \mathbf B^\top \mathbf D\, \mathbf B\, t\, dA, \qquad \mathbf F_{\text{int}}^e = \int \mathbf B^\top \boldsymbol\sigma\, t\, dA.$$
Cuadratura Gauss $3 \times 3$ por defecto.

### 11. Cuadratura
Gauss–Legendre $3 \times 3$ (9 puntos) — exacta para polinomios hasta grado 5, suficiente para integrar $\mathbf B^\top \mathbf D \mathbf B$ del Quad8 sobre Jacobiano constante. La opción `2x2` queda disponible (reducida) pero introduce modos espurios; emite advertencia.

### 12. Cargas distribuidas consistentes
- **Body load**: $\int N^\top \mathbf b\, t\, dA$ con la regla 3×3 de la masa, también cuando la rigidez usa 2×2; $\mathbf b$ constante o campo $\mathbf b(\mathbf x)$ (ADR 0022).
- **Edge traction**: $\int_{\Gamma_e} N_k\, \bar{\mathbf t}(\mathbf x, \mathbf n)\, t\, ds$ sobre la geometría real del borde: interpolación cuadrática de sus tres nodos, Gauss de 3 puntos y jacobiano $|d\mathbf x/ds|$ (ADR 0022). Con $\bar{\mathbf t}$ constante sobre un borde recto con el nodo medio centrado reparte $L/6$, $4L/6$, $L/6$ (regla 1-4-1); con el nodo medio descentrado o el borde curvo el reparto es otro. Hasta el 2026-10-27 se aplicaba siempre el 1-4-1 sobre la cuerda (deuda #13). $\bar{\mathbf t}$ es constante o campo de la posición y de la normal exterior unitaria; una presión es $-p\,\mathbf n$. Bordes:

| Edge | Nodos extremos | Nodo medio |
|------|----------------|------------|
| 0    | (0, 1) | 4 |
| 1    | (1, 2) | 5 |
| 2    | (2, 3) | 6 |
| 3    | (3, 0) | 7 |

### 13. Salida por punto de Gauss
`compute_gauss_state(U)` con la misma estructura que `Quad4`: 9 puntos por defecto.

---

## Contrato de implementación

```yaml
name: Quad8
kind: element
status: validated

interface:
  dof_names: [ux, uy]
  n_nodes: 8
  strain_dim: 3
  n_integration_points: 9       # default Gauss 3×3

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - hughes: "cap. 3 (elementos serendípitos)"
    - zienkiewicz_taylor: "vol. 1 (6.ª ed.), cap. 4: familia serendípita"
  general_codes:
    - abaqus: "CPS8 / CPE8"

parameters:
  - { name: thickness, type: float, domain: positive, required: false, default: 1.0 }
  - { name: quadrature, type: tuple, required: false, default: "3x3" }

material_contract:
  signature: "compute_state(ε, state) -> (σ, C_tangent, state')"
  strain_kind: "Voigt 2D [ε_xx, ε_yy, γ_xy]"

conventions:
  sign: "tensión positiva = tracción"
  voigt: "[xx, yy, xy] con γ_xy = 2·ε_xy"
  node_orientation: "vértices antihorarios; medios en el orden de los bordes"

validity:
  - "pequeños desplazamientos y deformaciones"

out_of_scope:
  - "grandes deformaciones"
  - "estabilización contra modos espurios bajo integración reducida"

acceptance:
  verification:
    - name: soluciones manufacturadas (ADR 0022)                   # 2026-10-27
      setup: "u* suave no polinómico; cuadrado distorsionado (deformación plana, esfuerzo plano, ortótropo a 30°) y cuarto de corona con tracción sobre los arcos; mallas n×n, n = 2, 4, 8, 16"
      expect: "orden observado entre los dos últimos niveles ≥ 3 − 0.1 en L² y ≥ 2 − 0.1 en energía; error decreciente en cada nivel"
      tol_abs: 0.1
    - name: patch_lineal
      setup: "campo u = a₀ + a₁·x + a₂·y impuesto en el contorno"
      expect: "ε constante en todos los Gauss e igual al gradiente analítico"
      tol_rel: 1.0e-10
    - name: patch_cuadratico
      setup: "campo u_x = x²·1e-3 impuesto en los 8 nodos"
      expect: "ε_xx(x, y) = 2e-3·x exacto en todos los puntos de Gauss"
      tol_rel: 1.0e-10
  specific:
    - name: cargas consistentes — body load uniforme
      setup: "Σf = b·A·t (regular y distorsionado)"
      tol_rel: 1.0e-10
    - name: cargas consistentes — tracción uniforme en un borde
      setup: "Σf = t̄·L·t y reparto 1/6, 4/6, 1/6 en (vértice, medio, vértice) con el nodo medio centrado; con el nodo medio en a_m, (L/6 − (L − 2a_m)/3, 2L/3, L/6 + (L − 2a_m)/3)·t̄·t"
      tol_rel: 1.0e-12
    - name: Cook's membrane (Cook 1974)                              # 2026-05-19
      setup: "trapezoid (0,0)-(48,44)-(48,60)-(0,44), E=1, ν=1/3, plane stress, cortante total F=1 distribuido en borde derecho; malla 4×4 Q8"
      expect: "u_y en (48,52) ≈ 23.91 ± 0.5; refinamiento 2×2→4×4→6×6 reduce error monotónicamente"
      tol_abs: 0.5

references:
  - "Bathe K.-J., Finite Element Procedures, §5.3"
  - "Cook, Malkus, Plesha, Witt, Concepts and Applications of FEA, §6"
  - "Zienkiewicz O.C., The Finite Element Method, vol. 1, §8"
```

---

## Implementación

- **Archivo**: [solidum/elements/solid_2d/quad8.py](../../solidum/elements/solid_2d/quad8.py) · clase `Quad8` (subclase de la base interna `_HigherOrderSolid2D` en [_shared.py](../../solidum/elements/solid_2d/_shared.py), compartida con Quad9 y Tri6).
- **Tests**: [tests/test_higher_order_solid_2d.py](../../tests/test_higher_order_solid_2d.py), [tests/validation/test_mms_solid_2d.py](../../tests/validation/test_mms_solid_2d.py) (soluciones manufacturadas), [tests/test_distributed_loads_2d.py](../../tests/test_distributed_loads_2d.py) (cargas variables).

## Diálogo

- **2026-09-22** · Auditoría global: `quadrature` acepta clave del registro o tupla `(points, weights)` en todos los sólidos (`resolve_quadrature` valida la familia por medida de referencia y dimensión). `_MASS_QUADRATURE = "3x3"` explícita: la masa se integra con la regla completa aunque K use 2×2 (antes M de rango 8/16). tolerancia del jacobiano ahora **relativa** (`det J ≤ JACOBIAN_RTOL · Π‖fila_i(J)‖`, cota de Hadamard, adimensional): la absoluta `1e-10` sobre `det J` rechazaba mallas finas en metros sin distorsión.
- **2026-09-22** · Ensamblaje por lotes (ADR 0014): la cinemática del elemento pasa a un núcleo compilado compartido (`_kin2d_from_dN`) y se expone como `BATCH_KINEMATICS`; `compute_element_state` no cambia de formulación. El `Assembler` agrupa los elementos en familias y los evalúa en un kernel único; equivalencia con el camino por elemento verificada a 1e-14 en `K` y `F_int` sobre todos los materiales compatibles (`tests/test_batch_assembly.py`).
- **2026-09-22** · Cierre del ADR 0014 (§9): la cinemática por lotes (`BATCH_KINEMATICS`) ya **no lanza** con jacobiano degenerado —devuelve `det J ≤ 0` y el ensamblador lanza el `ValueError` con el id del elemento—, porque el kernel de familia tiene ahora variante paralela (`prange`, bit a bit igual a la serie) y una excepción dentro de la región paralela se pierde; el camino por elemento sigue lanzando como siempre. Declara las funciones de forma para el post-proceso por familia (`Family.gauss_state`, mismo resultado que `compute_gauss_state`, verificado en `tests/test_batch_postprocess.py`). Formulación sin cambios.
- **2026-10-27** · Cargas variables y verificación por soluciones manufacturadas (ADR 0022). `compute_body_load` acepta un campo `b(x)` y `compute_edge_traction` un campo `t(x, n)`, con `n` la normal exterior unitaria del borde (una presión es `−p·n`). La fuerza de cuerpo se integra con la regla de la masa (3×3, también con rigidez 2×2); la de borde, sobre la geometría real del borde con Gauss de 3 puntos, lo que salda la deuda #13 (1-4-1 sobre la cuerda; con él el orden L² del MMS caía de 3 a 2). Declara `REFERENCE_CELL` y `REFERENCE_NODES`. Nueva aceptación «soluciones manufacturadas»: orden 3 en L² y 2 en energía en el cuadrado distorsionado y en la corona.
