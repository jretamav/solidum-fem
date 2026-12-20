# ELEMENTO FINITO SÓLIDO UNIDIMENSIONAL

> Orden de trabajo. El usuario escribe la **especificación física**, la **formulación numérica** y el **contrato**. La IA rellena **implementación** y responde en **diálogo** durante el trabajo.

---

## Especificación física

### 0. Descripción general
Elemento sólido 1D de primer orden, inmerso en el plano. Dos nodos articulados; transmite únicamente fuerza axial. Aproximación $C^0$ del desplazamiento.

### 1. Cinemática de desplazamientos
Interpolación lineal del desplazamiento axial a lo largo del eje $s \in [0, L]$:
$$u(s) = a_0 + a_1 s$$

### 2. Cinemática de deformaciones
Única componente (axial, en el sistema local de la barra):
$$\varepsilon_{ss}(s) = \frac{du}{ds}$$

### 3. Ecuación constitutiva
$$\sigma_{ss} = E\, \varepsilon_{ss}$$

### 4. Equilibrio — forma fuerte
$$-\frac{d}{ds}\!\left(EA\,\frac{du}{ds}\right) = b(s), \quad s \in (0, L),$$
con condiciones de contorno Dirichlet o Neumann ($\sigma A = \bar F$) en los extremos.

### 5. Equilibrio — forma débil
$$\int_0^L \frac{d\,\delta u}{ds}\, EA\, \frac{du}{ds}\, ds \;=\; \int_0^L \delta u\, b\, ds \;+\; \bigl[\delta u\, \bar F\bigr]_{\partial \Omega}, \quad \forall\, \delta u \in V_0.$$

---

## Formulación numérica (FEM)

### 6. Discretización
Dos nodos en $s = 0$ y $s = L$. Cosenos directores del eje en globales:
$$c = \frac{x_2 - x_1}{L}, \qquad s_\theta = \frac{y_2 - y_1}{L}.$$

### 7. Funciones de forma
$$N_1(s) = 1 - \tfrac{s}{L}, \qquad N_2(s) = \tfrac{s}{L}.$$

### 8. Matriz deformación-desplazamiento
Local (1 DOF axial por nodo): $\mathbf B_{\text{loc}} = \tfrac{1}{L}[-1,\; 1]$.
Global ($\mathbf u_e = [u_x^{(1)}, u_y^{(1)}, u_x^{(2)}, u_y^{(2)}]^\top$):
$$\mathbf B = \tfrac{1}{L}\,[\,-c,\; -s_\theta,\; c,\; s_\theta\,], \qquad \varepsilon = \mathbf B\, \mathbf u_e.$$

### 9. Rigidez elemental
Integración analítica exacta ($EA$ constante):
$$\mathbf K_e = \int_0^L \mathbf B^\top EA\, \mathbf B\, ds = \frac{EA}{L}\, \mathbf d^\top \mathbf d, \qquad \mathbf d = [-c,\; -s_\theta,\; c,\; s_\theta].$$

### 10. Fuerzas internas
$$\mathbf F_{\text{int}} = \sigma A\, \mathbf d.$$

### 11. Cuadratura
No aplica (forma cerrada).

### 12. Carga por unidad de longitud y fuerza axial a lo largo del elemento
Carga muerta $\mathbf q(s)$ en ejes globales, locales o global proyectada, como en [Frame2DEuler](Frame2DEuler.md) §14 ([ADR 0044](../adr/0044-cargas-de-linea-y-diagramas-de-fuerzas-internas.md)). Se reparte como la fuerza de cuerpo: cada componente global con las funciones lineales, $\mathbf f_a = \int_0^L N_a\,\mathbf q\,ds$. La armadura sólo transmite fuerza axial; la componente transversal pasa a los nodos como fuerza nodal y la equilibra el resto del modelo. A lo largo del elemento sólo hay fuerza axial, por equilibrio del tramo en la dirección del eje: $N(s) = -P_1 - Q_{x'}(s)$, con $P_1 = \mathbf t\cdot(\mathbf F_{\text{int}} - \mathbf f)_i$ y $Q_{x'}$ la integral de la componente axial de $\tilde{\mathbf q}$. Lo mismo vale para `Truss3D` y las corotacionales (con el eje corriente, como `internal_forces`). El reparto lineal de la carga transversal da las reacciones de la barra biarticulada (uniforme: $qL/2$; triangular de $0$ a $q_0$: $q_0L/6$ y $q_0L/3$), estáticamente exacto, pero la flexión local de la barra bajo esa carga (la de una viga biarticulada entre nodos, $q_\perp L^2/8$ con carga uniforme) no se calcula; si importa, se modela con un marco.

---

## Contrato de implementación

```yaml
name: Truss2D
kind: element
status: validated        # draft → implemented → validated

interface:
  dof_names: [ux, uy]
  n_nodes: 2
  strain_dim: 1
  n_integration_points: 1

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - bathe: "cap. 4-5 (elemento de barra)"
  general_codes:
    - abaqus: "T2D2"
    - opensees: "element truss"

parameters:
  - { name: A, type: float, domain: positive, required: true, desc: Área de la sección transversal }

material_contract:
  signature: "compute_state(ε, state) -> (σ, E_tangent, state')"
  strain_kind: axial escalar

conventions:
  sign: "σ > 0 ⇔ ε > 0 (elongación)"
  voigt: "N/A (escalar)"
  node_orientation: "libre; K_e y F_int invariantes bajo permutación"

validity:
  - "|ε| ≲ 1e-2"
  - pequeños desplazamientos y rotaciones
  - cargas exclusivamente axiales

out_of_scope:
  - flexión, cortante, momentos en extremos
  - grandes desplazamientos
  - pandeo

acceptance:
  - name: soluciones manufacturadas (ADR 0022)                   # 2026-10-27
    setup: "línea recta inclinada; solución exacta impuesta en un extremo y sus fuerzas internas como cargas nodales en el otro; carga de línea como fuerza de cuerpo b(x); u* axial; nodos libres restringidos a moverse a lo largo del eje; n = 4, 8, 16, 32"
    expect: "con campos polinómicos (carga de grado ≤ 4), error nodal de redondeo con 1 y 3 elementos (exactitud nodal, Tong 1969); con u* suave, orden ≥ 2 − 0.1 en L² y ≥ 1 − 0.1 en energía entre los dos últimos niveles, error decreciente"
    tol_abs: 0.1
  - name: barra axial bajo carga puntual
    setup: "empotrada en s=0, carga F axial en s=L"
    expect: "u(L) = F·L / (E·A)"
    tol_rel: 1.0e-10

references:
  - "Bathe K.-J., Finite Element Procedures, §4.2.1"
```

---

## Implementación

- **Archivo**: [solidum/elements/truss.py](../../solidum/elements/truss.py)
- **Clase**: `Truss2D` (registrada vía `@ElementRegistry.register`)
- **Tests**:
  - [`tests/test_line_elements.py`](../../tests/test_line_elements.py) (campo interior, energía igual a la de la rigidez, carga como campo) y [`tests/validation/test_mms_frames.py`](../../tests/validation/test_mms_frames.py) (soluciones manufacturadas).
  - [tests/test_truss.py](../../tests/test_truss.py) · `TestTruss2D` — verifica `L0`, cosenos directores, entradas de $\mathbf K_e$ (incluyendo simetría), y evaluación de $\mathbf F_{\text{int}}$ sobre desplazamientos conocidos. Los valores numéricos esperados coinciden con $\mathbf K_e = (EA/L)\,\mathbf d\mathbf d^\top$ y $\mathbf F_{\text{int}} = N\mathbf d$ para geometría de prueba $L=5$, $c=0.6$, $s=0.8$.
  - [tests/test_integration.py](../../tests/test_integration.py) · `TestSolversIntegration` — resuelve end-to-end el caso de aceptación (barra empotrada en un extremo, carga axial en el otro) con `NonlinearSolver` y `ArcLengthSolver`; en régimen elástico precedente a la fluencia reproduce $u(L)=FL/(EA)$.
- **Notas de traducción**:
  - `L0`, `c`, `s` se calculan una vez en `__init__` sobre la configuración inicial y no se actualizan — coherente con el régimen infinitesimal declarado.
  - El contrato con el material es el estándar del proyecto: `material.compute_state(ε, state) → (σ, Eₜ, state')`.
  - Para grandes desplazamientos/rotaciones usar `Truss2DCorot`, que hereda de esta clase.

---

## Diálogo

- **2026-04-21** · Cierre de ciclo retroactivo. La clase `Truss2D` preexistía al flujo spec-first; la spec se creó documentando la formulación ya implementada. Los tests unitarios y de integración satisfacen el único criterio de `acceptance` declarado (analíticamente, vía los valores de $\mathbf K_e$ y end-to-end vía el solver). Promovido `status: validated`.
- **2026-09-22** · Auditoría global: `internal_forces(U, equivalent_load=None)`: cuando el `Assembler` ensambló peso propio o fuerza de cuerpo, `solidum.run` pasa el vector nodal equivalente del elemento (escalado por λ_final) y las fuerzas internas de extremo son `F_int − f_eq` en ejes locales. Antes se devolvía `K·u`, que con carga distribuida son fuerzas nodales, no fuerzas internas: un voladizo bajo peso propio daba V_i = qL/2 y M_i = −5qL²/12 en vez de qL y −qL²/2, contradiciendo a las reacciones. Para barras y cables se proyectan las fuerzas de extremo netas sobre el eje (`axial_end_forces`): con carga axial distribuida N_i ≠ N_j.
- **2026-10-27** · Cargas variables y verificación por soluciones manufacturadas (ADR 0022, fase 4). `compute_body_load` acepta un campo `b(x)`, integrado con Gauss de 4 puntos y repartido con las funciones lineales en cada componente global (la heredan `Truss2DCorot`). Declara `REFERENCE_CELL = "line"` y expone su campo interior (`line_field`: `u` axial y `ε`) con `section_rigidities` (`EA`). Nueva aceptación «soluciones manufacturadas»: exactitud nodal y órdenes 2 y 1.
- **2026-11-27** · **Q2 del usuario: sin aviso al cargar transversalmente una armadura** («si» a la recomendación). Una carga de línea con componente perpendicular al eje se reparte a los nodos (§12) y la flexión local de la barra no se calcula; Solidum no avisa, igual que con el peso propio: es la práctica clásica de llevar las cargas a los nudos y los resultados de la armadura son correctos. El manual de usuario (capítulo 3, `line_loads`) ya lo explica. Vale también para `Truss3D` y las armaduras cuadráticas.
