# ARMADURA 2D COROTACIONAL — grandes desplazamientos, pequeñas deformaciones

> Orden de trabajo. Usuario escribe **especificación física**, **formulación numérica** y **contrato**; la IA rellena **implementación** y responde en **diálogo**.

---

## Especificación física

### 0. Descripción general
Barra articulada 2D equivalente a `Truss2D` pero en régimen de **grandes desplazamientos y rotaciones** con **pequeña deformación axial**. La cinemática se actualiza en configuración corriente (corotacional / Updated Lagrangian): el eje de la barra gira con el movimiento y la deformación se mide sobre la longitud actual. Rigidez tangente = rigidez material + rigidez geométrica debida a la fuerza axial.

### 1. Cinemática
Configuraciones:
- Referencia: nodos $\mathbf X_1, \mathbf X_2$, longitud $L_0 = \|\mathbf X_2 - \mathbf X_1\|$.
- Corriente: $\mathbf x_i = \mathbf X_i + \mathbf u_i$, longitud $l = \|\mathbf x_2 - \mathbf x_1\|$.

Cosenos directores en configuración corriente:
$$c_\theta = \frac{x_2 - x_1}{l}, \qquad s_\theta = \frac{y_2 - y_1}{l}.$$

### 2. Medida de deformación
Ingenieril corotacional (válida para pequeña deformación aunque la rotación sea grande):
$$\varepsilon = \frac{l - L_0}{L_0}.$$

### 3. Ecuación constitutiva
Material 1D: $\sigma = E\,\varepsilon$ (elástico lineal); el contrato admite cualquier material con `STRAIN_DIM = 1`.

### 4. Equilibrio — forma débil incremental
Principio de trabajos virtuales completo:
$$\underbrace{\int_V \delta\varepsilon\, \sigma\, dV}_{\delta W_{\text{int}}} \;=\; \underbrace{\int_V \delta\mathbf u^\top \mathbf b\, dV + \int_{\partial V_t} \delta\mathbf u^\top \bar{\mathbf t}\, dA}_{\delta W_{\text{ext}}}.$$

El elemento calcula **solo el lado interno**:
$$\delta W_{\text{int}} = \delta\mathbf u_e^\top \mathbf F_{\text{int}},$$
con la rigidez tangente consistente separada en parte material y geométrica (ver §9). Las cargas externas (nodales y, si las hubiera, de cuerpo o tracción) las ensambla el solver a partir del input del usuario; el vector nodal de una fuerza de cuerpo lo hereda de `Truss2D` (`compute_body_load`, constante o campo `b(x)`), repartido en la geometría de referencia.

---

## Formulación numérica (FEM)

### 6. Discretización
Dos nodos, 2 DOFs por nodo ($u_x, u_y$). Vector elemental $\mathbf u_e = [u_x^{(1)}, u_y^{(1)}, u_x^{(2)}, u_y^{(2)}]^\top$.

### 7. Vector dirección actual
$$\mathbf d = [-c_\theta,\; -s_\theta,\; c_\theta,\; s_\theta]^\top, \qquad \mathbf n = [-s_\theta,\; c_\theta,\; s_\theta,\; -c_\theta]^\top,$$
con $c_\theta, s_\theta$ evaluados en la configuración corriente.

### 8. Matriz B corotacional
$$\mathbf B = \frac{1}{L_0}\,\mathbf d^\top, \qquad \varepsilon = \mathbf B\, \mathbf u_e.$$

### 9. Rigidez tangente
$$\mathbf K_T = \mathbf K_M + \mathbf K_G,$$
$$\mathbf K_M = \frac{E A}{L_0}\, \mathbf d\,\mathbf d^\top,$$
$$\mathbf K_G = \frac{N}{l}\, \mathbf n\,\mathbf n^\top, \qquad N = \sigma A.$$

### 10. Fuerzas internas
$$\mathbf F_{\text{int}} = N\, \mathbf d.$$

### 11. Cuadratura
No aplica (forma cerrada; un único punto conceptual en el eje).

---

## Contrato de implementación

```yaml
name: Truss2DCorot
kind: element
status: validated

interface:
  dof_names: [ux, uy]
  n_nodes: 2
  strain_dim: 1
  n_integration_points: 1

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - de_borst_crisfield: "§3.1, armadura corrotacional (1.ª ed.: Crisfield 1991, §3.3)"
  general_codes:
    - opensees: "element corotTruss"
    - abaqus: "T2D2 con NLGEOM"

parameters:
  - { name: A, type: float, domain: positive, required: true, desc: Área de la sección transversal }

material_contract:
  signature: "compute_state(ε, state) -> (σ, E_tangent, state')"
  strain_kind: axial escalar (deformación ingenieril corotacional)

conventions:
  sign: "σ > 0 ⇔ ε > 0 (elongación)"
  voigt: "N/A (escalar)"
  node_orientation: "libre; K_T y F_int invariantes bajo permutación"
  configuration: "Updated Lagrangian — c_θ, s_θ, l se recalculan en cada evaluación"

validity:
  - "|ε| ≲ 1e-2 (pequeña deformación axial)"
  - rotaciones y desplazamientos de cualquier magnitud
  - cargas exclusivamente axiales

out_of_scope:
  - flexión, cortante, momentos
  - pandeo por bifurcación (captura de snap-through requiere arc-length)
  - plasticidad con grandes deformaciones
  - "fuerzas de cuerpo sobre la geometría corriente (se reparten en la de referencia, heredado de Truss2D)"

acceptance:
  - name: equivalencia con Truss2D en régimen lineal
    setup: "barra axial empotrada, carga F pequeña (ε ~ 1e-6)"
    expect: "u(L) = F·L/(E·A) con tol_rel 1e-8"
    tol_rel: 1.0e-8

  - name: invariancia bajo rotación de cuerpo rígido
    setup: "aplicar rotación rígida de 45° a ambos nodos (sin deformar)"
    expect: "F_int = 0 y σ = 0"
    tol_abs: 1.0e-10

  - name: rigidez geométrica bajo tensión
    setup: "barra en tensión con N > 0; verificar autovalor transverso"
    expect: "autovalor de K_T en dirección n = N/l"
    tol_rel: 1.0e-10

references:
  - "Crisfield M.A., Non-linear Finite Element Analysis of Solids and Structures, vol.1, §3.3"
  - "Belytschko T., Nonlinear Finite Elements for Continua and Structures, §4.5"
```

---

## Implementación

- **Archivo**: [solidum/elements/truss.py](../../solidum/elements/truss.py)
- **Clase**: `Truss2DCorot` — hereda de `Truss2D` (reutiliza `__init__`, `ClassVar`s y metadatos de registro) y sobrescribe `compute_element_state` y `compute_legacy_output` (el diccionario de `compute_internal_forces`, método plantilla desde el paso B-0 del ADR 0048) para evaluar cosenos directores y longitud en configuración corriente.
- **Tests**: [tests/test_truss.py](../../tests/test_truss.py) · `TestTruss2DCorot` — tres tests, uno por cada `acceptance`:
  - `test_acceptance_linear_limit_matches_truss2d` (criterio 1).
  - `test_acceptance_rigid_body_rotation` (criterio 2).
  - `test_acceptance_geometric_stiffness_under_traction` (criterio 3).
- **Notas de traducción**:
  - La longitud corriente $l$ y los cosenos $c_\theta, s_\theta$ se recalculan en cada evaluación (no se cachean entre llamadas del solver, como exige Updated Lagrangian).
  - **Redondeo** (2026-11-28, ADR 0007): la cuerda corriente se forma con coordenadas relativas, $\mathbf d = (\mathbf X_2 - \mathbf X_1) + (\mathbf u_2 - \mathbf u_1)$, y el alargamiento sin cancelación, $l - L_0 = \Delta\mathbf u\cdot(2\,\Delta\mathbf X + \Delta\mathbf u)/(l + L_0)$ con $\Delta\mathbf X = \mathbf X_2 - \mathbf X_1$ y $\Delta\mathbf u = \mathbf u_2 - \mathbf u_1$ (`solidum.math.geometry.chord_stretch`). Es la misma $\varepsilon$ de §2; su error de redondeo es del orden del épsilon de máquina por $|\varepsilon| + |\Delta\mathbf u|/L_0$ y no crece con las coordenadas. Con $\mathbf x = \mathbf X + \mathbf u$ en cada nodo y $l - L_0$ crecía con $|\mathbf X|/L_0$, y una armadura trasladada sin fuerzas no convergía. `_current_geometry` devuelve $(l, c_\theta, s_\theta, l - L_0)$. Pruebas: [tests/test_corot_roundoff.py](../../tests/test_corot_roundoff.py).
  - El vector $\mathbf d$ de §7 se construye con signos $[-c_\theta, -s_\theta, c_\theta, s_\theta]$; el transverso $\mathbf n$ como $[-s_\theta, c_\theta, s_\theta, -c_\theta]$. Ambos con norma $\sqrt 2$ — el factor se absorbe en los coeficientes $EA/L_0$ y $N/l$.
  - La rigidez tangente se devuelve ya sumada $\mathbf K_M + \mathbf K_G$; el solver no distingue las dos contribuciones.
  - El test 3 confronta $\mathbf K_T$ con la descomposición esperada y además verifica $\mathbf K_G \mathbf n = (2N/l)\mathbf n$ (autovalor sobre el vector sin normalizar, que es $N/l$ sobre el versor — así queda la ambigüedad resuelta explícitamente).

---

## Diálogo

- **2026-04-21** · Implementación inicial tras validar el diseño spec-first. Se optó por herencia `Truss2DCorot(Truss2D)` para reutilizar el constructor (L0, cosenos iniciales) y los `ClassVar`s del registro; los métodos que dependen de configuración corriente se sobrescriben. La bandera `large_strains` que tenía `Truss2D` previamente se elimina en el mismo commit — el régimen corotacional vive ahora como elemento independiente.
- **2026-04-21** · Normalización del autovalor transverso (criterio 3): la fórmula del libro da $N/l$ sobre el **versor** $\hat{\mathbf n} = \mathbf n/\sqrt 2$; sobre el vector $\mathbf n$ directo (norma $\sqrt 2$) el autovalor es $2N/l$. El test verifica la segunda forma para evitar raíces cuadradas y la nota de traducción documenta la equivalencia.
- **2026-09-22** · Auditoría global: `internal_forces(U, equivalent_load=None)`: cuando el `Assembler` ensambló peso propio o fuerza de cuerpo, `solidum.run` pasa el vector nodal equivalente del elemento (escalado por λ_final) y las fuerzas internas de extremo son `F_int − f_eq` en ejes locales. Antes se devolvía `K·u`, que con carga distribuida son fuerzas nodales, no fuerzas internas: un voladizo bajo peso propio daba V_i = qL/2 y M_i = −5qL²/12 en vez de qL y −qL²/2, contradiciendo a las reacciones. Para barras y cables se proyectan las fuerzas de extremo netas sobre el eje (`axial_end_forces`): con carga axial distribuida N_i ≠ N_j.
- **2026-10-27** · Hereda de `Truss2D` la fuerza de cuerpo como campo `b(x)` (ADR 0022, fase 4), repartida en la geometría de referencia; se corrigen dos notas desactualizadas que decían que el elemento no calculaba el vector nodal de una fuerza de cuerpo.
- **2026-11-27** · Diagrama de una perturbación lineal (ADR 0031, ADR 0044 §2; decisión del usuario del 2026-11-27, spec Frame2DEulerCorot §11): N a lo largo del elemento sobre el eje y con la longitud del **estado base**, como las fuerzas de extremo de la perturbación; sin término geométrico (la componente sobre la cuerda del estado base es exacta al primer orden). Antes usaba el eje de u_b + ΔU y, con carga transversal, no cerraba (Truss2DCorot en V invertida con peso repartido: N(1) − N_j = −0.111 con un giro de la cuerda de −0.0109 rad, *medido* por el teórico).
- **2026-11-28** · Fuerzas internas de una perturbación lineal (decisión del usuario del 2026-11-28, opción B; spec Frame2DEulerCorot §11): N es la linealización de la que reporta el análisis no lineal, sobre el eje que gira, en vez de la componente sobre el eje del estado base. Con $\Delta\mathbf e = (\mathbf I - \mathbf e_b\mathbf e_b^\top)\,\Delta\mathbf d / l_b$ el cambio del versor del eje, en los extremos $\Delta N_i = -\mathbf F_{i,b}\cdot\Delta\mathbf e$ y $\Delta N_j = \mathbf F_{j,b}\cdot\Delta\mathbf e$, con las fuerzas nodales netas del estado base $\mathbf F_b = \mathbf F_\text{int}(u_b) - \mathbf f_{eq,b}$; a lo largo del elemento, además, $-L_0\int_0^\xi \tilde{\mathbf q}_b\cdot\Delta\mathbf e\,d\xi'$ (en 2D, $-\Delta\alpha\,Q_{y',b}$). Sólo cuenta la parte de $\mathbf F_b$ perpendicular al eje, la carga transversal que la barra pasa a los nodos (peso propio): sin ella nada cambia. *Medido*: error de N frente al no lineal de orden 2.0; con los ejes del estado base, 1.65 y 1.48 (prueba `test_line_loads.py::TestDiagramaDePerturbacion::test_n_y_v_son_la_linealizacion_de_los_del_no_lineal`, caso `armadura`). Código compartido con `Truss3DCorot` y los cables (`solidum/elements/_corot.py`).
- **2026-11-28** · Redondeo con coordenadas relativas (ADR 0007, «Limitaciones»; ver «Notas de traducción»): mismas ecuaciones, error de redondeo que ya no crece con las coordenadas. Mecanismo interno cargado, **decisión del usuario del 2026-11-28 («tu recomendación», confirmada con los datos del teórico)**: se mantiene el comportamiento, con el aviso de mecanismo en U = 0 (ADR 0019) como único mensaje. Caso: armadura Pratt del ejemplo 11 sin una diagonal, carga vertical. Con el código nuevo y las opciones por omisión converge a λ = 1 con el primer panel invertido, |U| máx 16.7 m en una armadura de 12 m y ε ≈ ±17 % (`informes/prototipos_2026-11-28/redondeo_corrotacional/mecanismo_pratt.py`); con el anterior se detenía con «tangente singular, mecanismo». **No es efecto del cambio de redondeo** (*medido* por el teórico, `informes/teorico/verificacion_teorica_2026-11-28_redondeo_corrotacional.md`; la IA lo había atribuido primero, sin medirlo, al ruido de N): K(U = 0) es singular exacta en los dos códigos, la primera corrección de Newton vale 9.2e12 m en los dos, y desde ahí el Newton es caótico. Con la carga perturbada 1e-10 relativo, converge 10 de 16 veces con el código anterior y 10 (LU) o 14 (PARDISO) de 16 con el nuevo, a equilibrios distintos. El equilibrio hallado es un punto de silla (2 autovalores negativos de K_T, energía potencial +6.07e7 J, mayor que en U = 0) sin significado físico; el estable del modelo es el primer panel colgando del pasador (|U| máx 8.41 m, |ε| ≤ 5e-4, K_T definida positiva), al que ninguna rama lleva desde U = 0. **Pendiente del usuario, sin prisa**: un aviso cuando el equilibrio aceptado sea inestable (autovalores negativos de K_T) o una barra o un marco corrotacional salga de su rango de pequeñas deformaciones (p. ej. |ε| > 1 %; el umbral lo fija el usuario). Vale también para `Truss3DCorot`, los cables y `Frame2DEulerCorot`.
- **2026-11-29** · Aviso de equilibrio inestable o fuera de rango (pedido del 2026-11-28, arriba). Decisiones del usuario del 2026-11-29: alcance general por la tangente (spec `NonlinearSolver`, Diálogo) y longitud de arco (spec `ArcLengthSolver`, Diálogo). **Medida del rango de pequeñas deformaciones («la 1»)**: cada elemento compara con el umbral una medida propia. Barras (`Truss2DCorot`, `Truss3DCorot`): |ε| axial. Cables (`Cable2DCorot`, `Cable3DCorot`): sólo ε > 0, porque un cable flojo puede acortarse cualquier cantidad con N = 0 y es legítimo. Marco (`Frame2DEulerCorot`): deformación de la fibra extrema, |ε₀| + |κ|·c, con las curvaturas de extremo κ₁ = (−4θ̄₁ − 2θ̄₂)/L₀ y κ₂ = (2θ̄₁ + 4θ̄₂)/L₀; c sale de las fibras con `FiberSection` y, con sólo A e I, se usa r = √(I/A), cota inferior (c = √3·r en un rectángulo, 2r en un círculo macizo, 1.1–1.2 r en perfiles I): el aviso llega tarde, nunca en falso. Razón (*medido* por el teórico): en una columna con imperfección L/1000 a 2·P_cr, |ε₀| = 0.05 % y la deformación de fibra 4.4 %, igual con 8 y 32 elementos. **Umbral por omisión («ok la 1»): 1 %**, el rango de validez que ya declaran las specs de los cuatro elementos (`|ε| ≲ 1e-2`); a esa deformación las medidas ingenieril, logarítmica y de Green difieren en 0.5 % (*calculado* por el teórico). El usuario lo cambia en el YAML; con 2 % (Bathe, *Finite Element Procedures*, 2.ª ed., Fig. 6.1) Solidum callaría entre 1 y 2 %, donde sus specs dicen que el modelo no está validado. Consecuencia aceptada: en el postpandeo moderado de una columna esbelta el aviso sale (con L/r = 182 e imperfección L/1000, la fibra pasa de 1 % desde 1.2·P_cr, *medido* por el teórico). Aviso de malla del marco (θ̄²/6, mismo umbral): spec `Frame2DEulerCorot`, Diálogo de la misma fecha.
- **2026-11-29** · **Cota de la fibra del marco con A e I, decisión del usuario del 2026-11-29 («la 1»)**, que corrige la medida de la entrada anterior: `fiber_lower_bound` = √(ε₀² + (κ·r)²), con r = √(I/A) y la mayor |κ| de los extremos, en vez de |ε₀| + |κ|·r. La verificación teórica (`informes/teorico/verificacion_teorica_2026-11-29_aviso_estabilidad.md`, hallazgo 3) mostró que |ε₀| + |κ|·r sólo es cota inferior en secciones simétricas respecto del eje de flexión: con ∫y dA = 0 vale I ≤ c_sup·c_inf·A, y en una T la fibra corta queda más cerca del eje que r (T 300×30 + alma 20×270 con ε₀ = 0.8 % y |κ|·r = 0.2 %: real 0.963 %, «cota» 1.000 %). Minimizando máx|ε₀ − y·κ| con c_sup·c_inf ≥ r² sale √(ε₀² + (κ·r)²), alcanzada por dos patines desiguales: cota inferior en toda sección, llega tarde y nunca en falso, el principio de la primera decisión. *Calculado* sobre 200 000 secciones aleatorias: la anterior pasaba del valor real en 12 % (hasta +41 %); la nueva, en ninguna. Precio: en una sección simétrica con axial y flexión parecidos avisa más tarde (rectángulo con ε₀ = κ·r: 52 % de la fibra real, antes 73 %); en columnas, donde domina la flexión, casi no cambia. Con `FiberSection` la medida es exacta (`fiber`).
- **2026-11-29** · **Energía almacenada, decisión del usuario del 2026-11-29 («la 1»)** (ADR 0038, «Enmienda del 2026-11-29»). La energía elástica de la historia tomaba $\tfrac12\,\mathbf u_e\cdot\mathbf f_e$, que con giros grandes cuenta el movimiento de cuerpo rígido de la barra (*medido*: con $\varepsilon = 10^{-3}$, 1.15 veces la energía con 1°, 16 con 10°, 1001 con 90°). El elemento entrega ahora $E_e = \tfrac12\,\sigma\,\varepsilon\,A\,L_0 = \tfrac12\,N\,(l - L_0)$ con la $\sigma$ del estado que equilibró el paso, y `nodal_forces(U, trial)` $= N\,[-\mathbf e;\ \mathbf e]$. Sin giro es la misma cifra que antes; la regla de admisión de las energías no cambia (materiales de la secante). Pruebas: `tests/test_corot_stored_energy.py`.
- **2026-11-30** · **Rayleigh con β en dinámica no lineal, decisión del usuario del 2026-11-30 («la 1»)**, para los cinco elementos corrotacionales. Los integradores dinámicos no lineales arman $\mathbf C = \alpha\mathbf M + \beta\mathbf K_0$ con la rigidez de $\mathbf u = \mathbf 0$, constante (*leído en el código*), y $\mathbf K_0$ no anula la velocidad de un giro rígido finito. *Medido*: esta barra, articulada y girando libre a una vuelta por segundo con β para ξ = 5 % en su frecuencia axial, se detiene a los 17.2° (17.16° analítico); en una columna de marcos corrotacionales con ξ = 2 % en el modo 1, β da 2.14 y 2.73 % con derivas de 2 y 5 % (L/r = 52) y 2.51 y 3.80 % (L/r = 104). Decisión: con elementos corrotacionales, β ≠ 0 en un análisis dinámico no lineal es error (el mensaje sugiere α), la misma regla que con los sólidos TL, hasta la forma objetiva $\beta\,\mathbf K_M(\mathbf u)\,\mathbf v$, pieza propia con su spec. Se programa con las guardas del paso 1 del ADR 0046; los integradores lineales no cambian (linealización en $\mathbf u = \mathbf 0$). Detalle y cifras: spec [Quad4TL](Quad4TL.md), Diálogo del 2026-11-30.
- **2026-12-16** · Paso C-i del ADR 0048 (plan `informes/analisis/plan_paso_c_adr0048_2026-12-16.md` §2.2, verificado por el teórico en la revisión del plan, hallazgo 1): sobre una base capturada (perturbación estática o integrador lineal que continúa una etapa no lineal), el esfuerzo del punto único fuera de la base es el del modelo linealizado, $\varepsilon_{\text{lin}} = \varepsilon_b + \mathbf e_b\cdot(\Delta\mathbf u_j - \Delta\mathbf u_i)/L_0$ (la derivada de $(l - L_0)/L_0$ en la base) y $\sigma_{\text{lin}} = \sigma_b + E_{t,b}\,\delta\varepsilon$ (`material_probe` con la respuesta afín del punto), `CorotAxialMixin.linearized_point_stresses`; variables internas, las de la base (Q16 (d) de [Quad4TL](Quad4TL.md)). Sin peso propio coincide con $N_{\text{lin}}/A$ de las fuerzas internas de Taylor (el giro del eje no cambia $N$); con peso propio uniforme, con la media de los dos extremos. Lo leen la nube de puntos y las sondas de la historia, que antes eran error en una rama. Pruebas: `tests/test_linearized_point_output.py`.
- **2026-12-20** · Longitud actual nula en un iterado (ADR 0049, punto 11; decidido por la IA aplicando la regla de `det F ≤ 0` de la spec `Quad4TL` §13; verificado por `teorico-solidum`, `informes/teorico/verificacion_paso1_adr0049_2026-12-20.md`): sin cuerda no hay marco corrotacional; es `det F = 0` del elemento de línea, así que el elemento lanza `InadmissibleIterateError` con su id (antes `ValueError`, traza y código 1), el corrector abandona el paso y lo repite más corto. *Medido*: dos `Truss2DCorot` con Fx = −EA₁ en 1 paso, cuyo primer iterado lleva un nodo exactamente sobre el otro, convergen con 1 bisección al estado de 2 pasos, u = (−1.92282, 0.00513). Con longitud casi nula nada cambia (el aviso de pequeñas deformaciones sigue saliendo). Texto del mensaje aprobado por el usuario el mismo día.
