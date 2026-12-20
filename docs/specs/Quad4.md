# Quad4 — cuadrilátero bilineal isoparamétrico 2D

> Documentación retroactiva del elemento ya implementado. Cubre la formulación, el contrato de implementación y la trazabilidad con tests existentes.

---

## Especificación física

### 0. Descripción general
Elemento sólido bidimensional plano de primer orden, cuadrilátero de cuatro nodos. Aproximación bilineal $C^0$ del campo de desplazamientos en coordenadas naturales $(\xi, \eta) \in [-1, 1]^2$. Formulación isoparamétrica: la geometría y los desplazamientos comparten las mismas funciones de forma. Régimen de pequeños desplazamientos y deformaciones.

### 1. Cinemática de desplazamientos
$$u_x(\xi, \eta) = \sum_{i=1}^{4} N_i(\xi, \eta)\, u_x^{(i)}, \qquad u_y(\xi, \eta) = \sum_{i=1}^{4} N_i(\xi, \eta)\, u_y^{(i)}.$$

### 2. Cinemática de deformaciones
Tensor infinitesimal en notación Voigt 2D $[\varepsilon_{xx}, \varepsilon_{yy}, \gamma_{xy}]$:
$$\varepsilon_{xx} = \frac{\partial u_x}{\partial x}, \quad \varepsilon_{yy} = \frac{\partial u_y}{\partial y}, \quad \gamma_{xy} = \frac{\partial u_x}{\partial y} + \frac{\partial u_y}{\partial x}.$$

### 3. Ecuación constitutiva
Delegada al material 2D (`STRAIN_DIM = 3`). El elemento llama `material.compute_state(ε, state) → (σ, C_tangent, state')` por punto de Gauss, por el gancho `material_response(g, ε)` de la clase base (ADR 0048), y soporta cualquier ley constitutiva 2D (`Elastic2D`, `IsotropicDamage2D`, `VonMises2D`).

### 4. Equilibrio — forma fuerte
$$-\nabla \cdot \boldsymbol{\sigma} = \mathbf{b} \quad \text{en } \Omega, \qquad \boldsymbol{\sigma} \cdot \mathbf{n} = \bar{\mathbf{t}} \quad \text{en } \partial\Omega_N, \qquad \mathbf{u} = \bar{\mathbf{u}} \quad \text{en } \partial\Omega_D.$$

### 5. Equilibrio — forma débil
$$\int_\Omega \delta \boldsymbol{\varepsilon}^\top \boldsymbol{\sigma}\, dV = \int_\Omega \delta \mathbf{u}^\top \mathbf{b}\, dV + \int_{\partial\Omega_N} \delta \mathbf{u}^\top \bar{\mathbf{t}}\, dS, \qquad \forall\, \delta \mathbf{u} \in V_0.$$

---

## Formulación numérica (FEM)

### 6. Discretización
Cuatro nodos en orden antihorario sobre el plano $(x, y)$. Mapeo isoparamétrico desde el cuadrado de referencia $[-1, 1]^2$:
$$x(\xi, \eta) = \sum_{i=1}^{4} N_i(\xi, \eta)\, x^{(i)}, \qquad y(\xi, \eta) = \sum_{i=1}^{4} N_i(\xi, \eta)\, y^{(i)}.$$
Jacobiano $\mathbf{J} = \partial(x, y) / \partial(\xi, \eta)$ y su determinante $\det \mathbf{J}$ entran en el cambio de variable de la integración. El código aborta con error si $\det \mathbf{J} \le \text{tol}$ (elemento degenerado o nodos en orden invertido).

### 7. Funciones de forma
Producto tensorial bilineal:
$$N_i(\xi, \eta) = \tfrac{1}{4}(1 + \xi_i\,\xi)(1 + \eta_i\,\eta), \qquad (\xi_i, \eta_i) = (\pm 1, \pm 1).$$
Convención de numeración (antihorario): $(\xi_1, \eta_1) = (-1, -1)$, $(\xi_2, \eta_2) = (+1, -1)$, $(\xi_3, \eta_3) = (+1, +1)$, $(\xi_4, \eta_4) = (-1, +1)$.

### 8. Matriz deformación-desplazamiento
Las derivadas en globales se obtienen vía $\partial N_i / \partial x = \mathbf{J}^{-1}\, \partial N_i / \partial \xi$. La matriz $\mathbf{B}$ de tamaño $3 \times 8$ se ensambla por nodo:
$$\mathbf{B}_i = \begin{bmatrix} \partial N_i / \partial x & 0 \\ 0 & \partial N_i / \partial y \\ \partial N_i / \partial y & \partial N_i / \partial x \end{bmatrix}, \qquad \boldsymbol{\varepsilon} = \mathbf{B}\, \mathbf{u}_e.$$

### 9. Rigidez elemental
$$\mathbf{K}_e = \int_\Omega \mathbf{B}^\top\, \mathbf{D}\, \mathbf{B}\, t\, dA = \sum_{p=1}^{n_g} \mathbf{B}(\xi_p, \eta_p)^\top\, \mathbf{D}_p\, \mathbf{B}(\xi_p, \eta_p)\, \det \mathbf{J}_p\, w_p\, t,$$
donde $t$ es el espesor (`thickness`) y $\mathbf{D}_p$ es el tensor constitutivo tangente devuelto por el material en cada punto.

### 10. Fuerzas internas
$$\mathbf{F}_{\text{int}} = \sum_{p=1}^{n_g} \mathbf{B}(\xi_p, \eta_p)^\top\, \boldsymbol{\sigma}_p\, \det \mathbf{J}_p\, w_p\, t.$$

### 11. Cuadratura
Por defecto Gauss–Legendre $2 \times 2$ (cuatro puntos): orden de exactitud 3 — integra exactamente $\mathbf{K}_e$ para Jacobiano constante (geometría de paralelogramo) y captura el comportamiento dominante en geometrías irregulares moderadas. Soporta esquemas alternativos vía el parámetro `quadrature` (lista nombrada en `QuadratureRegistry`).

**Aviso sobre integración reducida**: el esquema $1 \times 1$ está disponible pero el código emite advertencia explícita; un único punto central no detecta los modos de hourglass (energía nula con desplazamientos de signo alternado), que pueden contaminar la respuesta sin estabilización adicional. No se implementa estabilización tipo Flanagan-Belytschko.

### 12. Cargas distribuidas consistentes

**Fuerza de cuerpo $\mathbf b$** (e.g. peso propio $\mathbf b = (0, -\rho g)$, fuerza centrífuga). Vector nodal equivalente:
$$\mathbf f_e^{b} = \int_{\Omega_e} \mathbf N^\top\, \mathbf b\, t\, dA = \sum_{p=1}^{n_g} \mathbf N(\xi_p, \eta_p)^\top\, \mathbf b\, \det\mathbf J_p\, w_p\, t,$$
donde $\mathbf N$ es la matriz $2 \times 8$ de funciones de forma. Se integra con la regla $2 \times 2$ de la masa consistente aunque la rigidez use $1 \times 1$ (ADR 0022). $\mathbf b$ es constante o un campo $\mathbf b(\mathbf x)$ evaluado en cada punto de Gauss.

**Tracción de superficie $\bar{\mathbf t}$** sobre un borde $\Gamma_e \subset \partial\Omega_N$:
$$\mathbf f_e^{t} = \int_{\Gamma_e} \mathbf N^\top\, \bar{\mathbf t}\, t\, dS.$$
Cada borde es una recta entre dos nodos; la integral se evalúa con Gauss de 3 puntos sobre el borde. Para $\bar{\mathbf t}$ constante da el reparto exacto $\tfrac{L}{2}\, \bar{\mathbf t}\, t$ a cada uno de los dos nodos del borde, donde $L$ es la longitud del segmento. Bordes numerados según la conectividad nodal:

| Edge | Nodos |
|------|-------|
| 0    | (0, 1) |
| 1    | (1, 2) |
| 2    | (2, 3) |
| 3    | (3, 0) |

$\bar{\mathbf t}$ se especifica en **coordenadas globales**: constante o campo $\bar{\mathbf t}(\mathbf x, \mathbf n)$ de la posición y de la normal exterior unitaria del borde (ADR 0022); una presión $p$ es $\bar{\mathbf t} = -p\,\mathbf n$.

### 13. Salida por punto de Gauss

`compute_gauss_state(U)` devuelve un dict con $\boldsymbol\varepsilon$ y $\boldsymbol\sigma$ en cada uno de los $n_g$ puntos de Gauss del elemento, junto con sus coordenadas naturales y globales. Habilita post-proceso fino (mapas no promediados, suavizado nodal, extrapolación tipo Barlow). `compute_internal_forces` queda como atajo de promedio.

---

## Contrato de implementación

```yaml
name: Quad4
kind: element
status: validated

interface:
  dof_names: [ux, uy]
  n_nodes: 4
  strain_dim: 3                 # Voigt 2D [ε_xx, ε_yy, γ_xy]
  n_integration_points: 4       # default Gauss 2×2

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - hughes: "cap. 3 (cuadrilátero bilineal isoparamétrico)"
    - bathe: "§5.3 (elementos continuos isoparamétricos)"
  general_codes:
    - abaqus: "CPS4 / CPE4 (integración completa)"

parameters:
  - { name: thickness, type: float, domain: positive, required: false, default: 1.0, desc: Espesor para estado plano }
  - { name: quadrature, type: tuple, required: false, default: "2x2", desc: Regla de cuadratura desde QuadratureRegistry }

material_contract:
  signature: "compute_state(ε, state) -> (σ, C_tangent, state')"
  strain_kind: "Voigt 2D [ε_xx, ε_yy, γ_xy]"

conventions:
  sign: "esfuerzo positivo = tracción"
  voigt: "[xx, yy, xy] con γ_xy = 2·ε_xy (engineering shear strain)"
  node_orientation: "antihorario (asegura det J > 0)"

validity:
  - "pequeños desplazamientos y deformaciones"
  - "geometría sin distorsión severa (det J > tol en todos los puntos de Gauss)"
  - "compatible con materiales Elastic2D, IsotropicDamage2D, VonMises2D (este último solo plane_strain)"

out_of_scope:
  - "grandes deformaciones, formulaciones corotacionales o totales lagrangianas"
  - "estabilización contra hourglass para integración reducida"
  - "elementos de alto orden (Q8, Q9)"

acceptance:
  verification:
    - name: soluciones manufacturadas (ADR 0022)                   # 2026-10-27
      setup: "u* suave no polinómico; cuadrado distorsionado (deformación plana, esfuerzo plano, ortótropo a 30°) y cuarto de corona con tracción sobre los arcos; mallas n×n, n = 4, 8, 16, 32"
      expect: "orden observado entre los dos últimos niveles ≥ 2 − 0.1 en L² y ≥ 1 − 0.1 en energía; error decreciente en cada nivel"
      tol_abs: 0.1
    - name: patch_test_macneal_harder
      setup: "5 Quad4 distorsionados (4 nodos exteriores + 4 interiores)
             con campo lineal u = 1e-3·(x + y/2), v = 1e-3·(y + x/2)
             impuesto en los 4 nodos del contorno"
      expect: "nodos interiores adoptan el campo lineal y ε = (1e-3, 1e-3,
              1e-3) en todos los puntos de Gauss; σ uniforme"
      tol_rel: 1.0e-10
  specific:
    - name: parche de tracción uniaxial sobre malla regular
      setup: "malla regular con campo de desplazamiento lineal y material Elastic2D"
      expect: "ε_xx constante en todos los puntos de Gauss"
      tol_rel: 1.0e-12
    - name: jacobiano degenerado abortado
      setup: "elemento con nodos colineales o en orden inverso"
      expect: "ValueError en _compute_kinematics"
    - name: cargas consistentes — body load uniforme
      setup: "Quad4 regular y distorsionado con b uniforme; sumar componentes nodales"
      expect: "Σf_x = b_x·A·t y Σf_y = b_y·A·t (invariante de geometría)"
      tol_rel: 1.0e-10
    - name: cargas consistentes — tracción uniforme en un borde
      setup: "Quad4 con tracción constante en un borde"
      expect: "Σf = t̄·L·t y reparto L/2 a cada nodo del borde, 0 en los demás"
      tol_rel: 1.0e-12
    - name: patch físico de tracción uniaxial
      setup: "Quad4 cuadrado L×H, borde izquierdo con ux=0 (n0,n3) + uy=0 (n0); borde derecho con tracción uniforme (p,0)"
      expect: "u reproduce ux=p·x/E, uy=-ν·p·y/E (plane stress); σ_xx=p, σ_yy=σ_xy=0"
      tol_rel: 1.0e-10

references:
  - "Bathe K.-J., Finite Element Procedures, §5.3 (isoparametric elements)"
  - "Cook, Malkus, Plesha, Witt, Concepts and Applications of FEA, §6 (plane stress/strain)"
```

---

## Implementación

- **Archivo**: [solidum/elements/solid_2d/quad4.py](../../solidum/elements/solid_2d/quad4.py)
- **Clase**: `Quad4` (registrada vía `@ElementRegistry.register`)
- **Funciones núcleo**: `_compute_kinematics(xi, eta, coords)` y `compute_integrands(B, C, σ, detJ, w, t)`, ambas decoradas con `@njit` (Numba) para evaluar $\mathbf{B}$, $\det \mathbf{J}$ y los integrandos a velocidad cercana a Fortran. Viven en [solidum/elements/solid_2d/_shared.py](../../solidum/elements/solid_2d/_shared.py). `_compute_kinematics` es interna del Quad4; `compute_integrands` se comparte con Tri3 y es API pública de cinemática (ADR 0020, P6), con ruta pública `solidum.elements.solid_2d`.
- **Tests**:
  - [tests/test_solid_2d.py](../../tests/test_solid_2d.py) — ensamblaje de $\mathbf{B}$, simetría de $\mathbf{K}_e$, modos de cuerpo rígido y tracción uniaxial sobre malla regular.
  - [tests/test_patch_solid_2d.py](../../tests/test_patch_solid_2d.py) — patch test de MacNeal-Harder sobre 5 Quad4 distorsionados (NAFEMS, V&V).
  - [tests/validation/test_mms_solid_2d.py](../../tests/validation/test_mms_solid_2d.py) (soluciones manufacturadas), [tests/test_distributed_loads_2d.py](../../tests/test_distributed_loads_2d.py) (cargas variables).

---

## Diálogo

- **2026-04-30** · Spec retroactiva. `Quad4` precedía al protocolo spec-first; la spec se creó documentando la formulación ya implementada y verificada. Promovido `status: validated`.
- **2026-04-30** · Añadido patch test de MacNeal-Harder (NAFEMS) en `acceptance.verification`. Cinco Quad4 distorsionados con cuatro nodos interiores libres reproducen exactamente un campo lineal impuesto en el contorno, con ε constante e igual al gradiente analítico en todos los puntos de Gauss.
- **2026-05-04** · Expuesta `compute_gauss_state(U)` con σ y ε por punto de Gauss y coordenadas naturales/globales. `compute_internal_forces` queda como promedio derivado. El `VtkExporter` añade campos nodales `Sigma_XX_nodal`, `Sigma_YY_nodal`, `Tau_XY_nodal` y `Von_Mises_nodal` por promedio simple sobre los elementos contiguos a cada nodo (suavizado de orden 0). *(Nota 2026-09-30: sólo promedian los sólidos mecánicos; un elemento térmico superpuesto en un dominio multicampo ya no divide el esfuerzo nodal. Ver el docstring del exportador y el manual de usuario, capítulo de post-proceso.)*
- **2026-05-04** · Añadidas cargas distribuidas consistentes (`compute_body_load`, `compute_edge_traction`). Para tracciones uniformes en bordes rectos el reparto es exacto (L/2 a cada nodo del borde) y se evita la cuadratura 1D; las fuerzas de cuerpo se integran con la cuadratura del elemento. Solo tracciones **constantes por borde** y en **coordenadas globales** en este paso; tracción variable y presión normal quedan para una iteración posterior.
- **2026-09-22** · Auditoría global: `quadrature` acepta clave del registro o tupla `(points, weights)` en todos los sólidos (`resolve_quadrature` valida la familia por medida de referencia y dimensión). La masa consistente se integra siempre con la regla completa 2×2 aunque K use integración reducida (con la regla del elemento y 1 punto, M quedaba de rango 2/8 y el problema modal era singular). tolerancia del jacobiano ahora **relativa** (`det J ≤ JACOBIAN_RTOL · Π‖fila_i(J)‖`, cota de Hadamard, adimensional): la absoluta `1e-10` sobre `det J` rechazaba mallas finas en metros sin distorsión.
- **2026-09-22** · Ensamblaje por lotes (ADR 0014): la cinemática del elemento pasa a un núcleo compilado compartido (`_kin2d_from_dN`) y se expone como `BATCH_KINEMATICS`; `compute_element_state` no cambia de formulación. El `Assembler` agrupa los elementos en familias y los evalúa en un kernel único; equivalencia con el camino por elemento verificada a 1e-14 en `K` y `F_int` sobre todos los materiales compatibles (`tests/test_batch_assembly.py`).
- **2026-09-22** · Cierre del ADR 0014 (§9): la cinemática por lotes (`BATCH_KINEMATICS`) ya **no lanza** con jacobiano degenerado —devuelve `det J ≤ 0` y el ensamblador lanza el `ValueError` con el id del elemento—, porque el kernel de familia tiene ahora variante paralela (`prange`, bit a bit igual a la serie) y una excepción dentro de la región paralela se pierde; el camino por elemento sigue lanzando como siempre. Declara las funciones de forma para el post-proceso por familia (`Family.gauss_state`, mismo resultado que `compute_gauss_state`, verificado en `tests/test_batch_postprocess.py`). Formulación sin cambios.
- **2026-09-29** · Cinemática pública para elementos de usuario (ADR 0020, P6): `_compute_integrands` pasa a llamarse `compute_integrands`, con ruta pública `solidum.elements.solid_2d`. Sólo cambia el nombre; formulación sin cambios.
- **2026-10-27** · Cargas variables y verificación por soluciones manufacturadas (ADR 0022). `compute_body_load` acepta un campo `b(x)` y `compute_edge_traction` un campo `t(x, n)`, con `n` la normal exterior unitaria del borde (una presión es `−p·n`). La fuerza de cuerpo se integra con la regla de la masa (2×2, también con rigidez 1×1); la de borde, sobre la geometría real del borde con Gauss de 3 puntos. Declara `REFERENCE_CELL` y `REFERENCE_NODES`. Nueva aceptación «soluciones manufacturadas»: orden 2 en L² y 1 en energía en el cuadrado distorsionado y en la corona.
