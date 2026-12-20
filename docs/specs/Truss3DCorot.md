# ARMADURA 3D COROTACIONAL — grandes desplazamientos, pequeñas deformaciones

> Orden de trabajo. Usuario escribe **especificación física**, **formulación numérica** y **contrato**; la IA rellena **implementación** y responde en **diálogo**.

---

## Especificación física

### 0. Descripción general
Barra articulada 3D equivalente a `Truss3D` pero en régimen de **grandes desplazamientos y rotaciones** con **pequeña deformación axial**. Updated Lagrangian / corotacional: el eje de la barra se redefine en cada iteración sobre la configuración corriente y la deformación se mide sobre la longitud actual. La rigidez tangente suma material + geométrica.

### 1. Cinemática
Configuraciones:
- Referencia: $\mathbf X_1, \mathbf X_2 \in \mathbb{R}^3$, longitud $L_0 = \|\mathbf X_2 - \mathbf X_1\|$.
- Corriente: $\mathbf x_i = \mathbf X_i + \mathbf u_i$, longitud $l = \|\mathbf x_2 - \mathbf x_1\|$.

Vector unitario del eje corriente:
$$\hat{\mathbf e} = \frac{\mathbf x_2 - \mathbf x_1}{l} = (c_x, c_y, c_z), \qquad c_x^2 + c_y^2 + c_z^2 = 1.$$

### 2. Medida de deformación
Ingenieril corotacional:
$$\varepsilon = \frac{l - L_0}{L_0}.$$

### 3. Ecuación constitutiva
Material 1D con `STRAIN_DIM = 1`: $\sigma = \sigma(\varepsilon)$ (el elemento no hardcodea la ley; la provee el material).

### 4. Equilibrio — forma débil incremental
PTV estándar. El elemento calcula solo el lado interno:
$$\delta W_{\text{int}} = \delta\mathbf u_e^\top\,\mathbf F_{\text{int}}, \qquad \mathbf K_T = \frac{\partial\mathbf F_{\text{int}}}{\partial\mathbf u_e} = \mathbf K_M + \mathbf K_G.$$

---

## Formulación numérica (FEM)

### 6. Discretización
Dos nodos, 3 DOFs por nodo ($u_x, u_y, u_z$). Vector elemental de 6 componentes:
$$\mathbf u_e = [u_x^{(1)}, u_y^{(1)}, u_z^{(1)}, u_x^{(2)}, u_y^{(2)}, u_z^{(2)}]^\top.$$

### 7. Vector dirección actual
$$\mathbf d = [-c_x,\; -c_y,\; -c_z,\; c_x,\; c_y,\; c_z]^\top,$$
con los cosenos evaluados en configuración **corriente**. $\|\mathbf d\|^2 = 2$.

### 8. Matriz B corotacional
$$\mathbf B = \frac{1}{L_0}\,\mathbf d^\top, \qquad \varepsilon = \mathbf B\,\mathbf u_e.$$

### 9. Rigidez tangente
**Material**:
$$\mathbf K_M = \frac{E_t\,A}{L_0}\,\mathbf d\,\mathbf d^\top \quad (6\times 6,\ \text{rango 1}).$$

**Geométrica**: en 3D la dirección perpendicular al eje es un **plano** (no un vector único). Se usa el proyector perpendicular $\mathbf P_3 = \mathbf I_3 - \hat{\mathbf e}\hat{\mathbf e}^\top$ (matriz $3\times 3$, rango 2). La rigidez geométrica en el elemento de 6 DOFs:
$$\mathbf K_G = \frac{N}{l}\,\begin{bmatrix}\mathbf P_3 & -\mathbf P_3 \\ -\mathbf P_3 & \mathbf P_3\end{bmatrix} \quad (6\times 6,\ \text{rango 2}), \qquad N = \sigma A.$$

### 10. Fuerzas internas
$$\mathbf F_{\text{int}} = N\,\mathbf d.$$

### 11. Cuadratura
No aplica (forma cerrada).

---

## Contrato de implementación

```yaml
name: Truss3DCorot
kind: element
status: validated

interface:
  dof_names: [ux, uy, uz]
  n_nodes: 2
  strain_dim: 1
  n_integration_points: 1

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - de_borst_crisfield: "§3.1, armadura corrotacional (1.ª ed.: Crisfield 1991, §3.3)"
  general_codes:
    - opensees: "element corotTruss (ndm = 3)"
    - abaqus: "T3D2 con NLGEOM"

parameters:
  - { name: A, type: float, domain: positive, required: true, desc: Área de la sección transversal }

material_contract:
  signature: "compute_state(ε, state) -> (σ, E_tangent, state')"
  strain_kind: axial escalar (deformación ingenieril corotacional)

conventions:
  sign: "σ > 0 ⇔ ε > 0 (elongación)"
  voigt: "N/A (escalar)"
  node_orientation: "libre"
  configuration: "Updated Lagrangian — l, c_x, c_y, c_z se recalculan en cada evaluación"

validity:
  - "|ε| ≲ 1e-2"
  - rotaciones y desplazamientos de cualquier magnitud en el espacio
  - cargas exclusivamente axiales

out_of_scope:
  - flexión, cortante, momentos
  - pandeo por bifurcación
  - plasticidad con grandes deformaciones
  - "fuerzas de cuerpo sobre la geometría corriente (se reparten en la de referencia, heredado de Truss3D)"

acceptance:
  - name: equivalencia con Truss3D en régimen lineal
    setup: "barra 3D con orientación arbitraria, carga axial pequeña (ε ~ 1e-6)"
    expect: "K_T y F_int coinciden con Truss3D lineal a tolerancia rtol=1e-4"
    tol_rel: 1.0e-4

  - name: invariancia bajo rotación rígida 3D
    setup: "aplicar una rotación rígida arbitraria (p. ej. 30° sobre eje z, luego 45° sobre eje x)"
    expect: "F_int = 0 y σ = 0"
    tol_abs: 1.0e-10

  - name: rigidez geométrica transversa (plano perpendicular)
    setup: "barra en tensión con N > 0; aplicar K_G sobre dos vectores perpendiculares al eje linealmente independientes"
    expect: "K_G·v_perp = (N/l)·v_perp_struct, donde v_perp_struct es la extensión del vector transverso al espacio de 6 DOFs con signos opuestos en los dos nodos"
    tol_rel: 1.0e-10

references:
  - "Crisfield M.A., Non-linear Finite Element Analysis of Solids and Structures, vol.1, §3.3"
  - "Belytschko T., Nonlinear Finite Elements for Continua and Structures, §4.5"
```

---

## Implementación

- **Archivo**: [solidum/elements/truss.py](../../solidum/elements/truss.py)
- **Clase**: `Truss3DCorot` — hereda de `Truss3D` (reutiliza `__init__`, tolerancia a nodos 2D/3D, metadatos de registro) y sobrescribe `compute_element_state` y `compute_legacy_output` (el diccionario de `compute_internal_forces`, método plantilla desde el paso B-0 del ADR 0048) para evaluar longitud y cosenos directores en configuración corriente.
- **Tests**: [tests/test_truss.py](../../tests/test_truss.py) · `TestTruss3DCorot` — tres tests, uno por cada `acceptance`:
  - `test_acceptance_linear_limit_matches_truss3d` (criterio 1).
  - `test_acceptance_rigid_body_rotation` (criterio 2 — dos rotaciones rígidas distintas, verifica σ=0 y F_int=0 en ambas).
  - `test_acceptance_geometric_stiffness_transverse_plane` (criterio 3 — aplica $\mathbf K_G$ a **dos** direcciones linealmente independientes del plano perpendicular al eje).
- **Notas de traducción**:
  - La clave respecto a 2D es el proyector $\mathbf P_3 = \mathbf I - \hat{\mathbf e}\hat{\mathbf e}^\top$ (3×3, rango 2): el plano perpendicular al eje es bidimensional. $\mathbf K_G$ resulta entonces de rango 2, no rango 1.
  - El proyector se construye con `solidum.math.geometry.perpendicular_projector(ê)`, helper compartido con `Cable3DCorot` (operación geométrica pura, no específica de armaduras ni de cables).
  - La longitud corriente $l$ y los cosenos $c_x, c_y, c_z$ se recalculan en cada evaluación (Updated Lagrangian); no se cachean entre llamadas del solver.
  - **Redondeo** (2026-11-28, ADR 0007): como en `Truss2DCorot`, la cuerda se forma con coordenadas relativas, $\mathbf d = \Delta\mathbf X + \Delta\mathbf u$, y el alargamiento sin cancelación, $l - L_0 = \Delta\mathbf u\cdot(2\,\Delta\mathbf X + \Delta\mathbf u)/(l + L_0)$ (`solidum.math.geometry.chord_stretch`): la misma $\varepsilon$ de §2 con un error de redondeo que no crece con las coordenadas. $\Delta\mathbf X$ se guarda al construir (con $z = 0$ en los nodos 2D). `_current_geometry` devuelve $(l, c_x, c_y, c_z, l - L_0)$. Pruebas: [tests/test_corot_roundoff.py](../../tests/test_corot_roundoff.py).
  - Autovalores de $\mathbf K_G$ sobre modos transversos (rotación de la barra alrededor de su centro): $2N/l$ sobre el vector sin normalizar — igual que en 2D, el factor 2 viene de que el vector de 6 componentes tiene norma $\sqrt 2$. Sobre el versor el autovalor es $N/l$.

---

## Diálogo

- **2026-04-21** · Implementación tras validar el diseño spec-first. Se optó por herencia `Truss3DCorot(Truss3D)` por paralelismo con `Truss2DCorot(Truss2D)` y reutilización del constructor. La diferencia estructural con el caso 2D es el proyector $\mathbf P$: en 2D tenía rango 1 y generaba un $\mathbf K_G$ de rango 1 (vector $\mathbf n$ único); en 3D tiene rango 2 y $\mathbf K_G$ rango 2 (plano perpendicular al eje). Los tests del criterio 3 verifican explícitamente **dos** direcciones transversas linealmente independientes, capturando este cambio dimensional.
- **2026-04-21** · Test de invariancia bajo rotación rígida 3D: se verifican dos rotaciones distintas (plano x-y y plano x-z) para descartar coincidencias accidentales en ejes canónicos.
- **2026-09-22** · Auditoría global: `internal_forces(U, equivalent_load=None)`: cuando el `Assembler` ensambló peso propio o fuerza de cuerpo, `solidum.run` pasa el vector nodal equivalente del elemento (escalado por λ_final) y las fuerzas internas de extremo son `F_int − f_eq` en ejes locales. Antes se devolvía `K·u`, que con carga distribuida son fuerzas nodales, no fuerzas internas: un voladizo bajo peso propio daba V_i = qL/2 y M_i = −5qL²/12 en vez de qL y −qL²/2, contradiciendo a las reacciones. Para barras y cables se proyectan las fuerzas de extremo netas sobre el eje (`axial_end_forces`): con carga axial distribuida N_i ≠ N_j.
- **2026-10-27** · Hereda de `Truss3D` la fuerza de cuerpo como campo `b(x)` (ADR 0022, fase 4), repartida en la geometría de referencia; se corrige la nota desactualizada de `out_of_scope`.
- **2026-11-27** · Diagrama de una perturbación lineal (ADR 0031, ADR 0044 §2; decisión del usuario del 2026-11-27, spec Frame2DEulerCorot §11): N a lo largo del elemento sobre el eje y con la longitud del **estado base**, como las fuerzas de extremo de la perturbación; sin término geométrico (la componente sobre la cuerda del estado base es exacta al primer orden). Antes usaba el eje de u_b + ΔU y, con carga transversal, no cerraba (Truss2DCorot en V invertida con peso repartido: N(1) − N_j = −0.111 con un giro de la cuerda de −0.0109 rad, *medido* por el teórico). En 3D, trípode con carga transversal: cierre ≤ 3·10⁻¹⁶ y error de N frente al no lineal de orden 1.87 y 1.93 (*medido* por el teórico el 2026-11-28; prueba `test_line_loads.py::TestDiagramaDePerturbacion`, caso `tripode_3d`).
- **2026-11-28** · Fuerzas internas de una perturbación lineal (decisión del usuario del 2026-11-28, opción B): como en [Truss2DCorot](Truss2DCorot.md), N es la linealización de la que reporta el análisis no lineal, sobre el eje que gira. Con $\Delta\mathbf e = (\mathbf I - \mathbf e_b\mathbf e_b^\top)\,\Delta\mathbf d / l_b$ (en 3D, perpendicular al eje en cualquier dirección del plano normal), $\Delta N_i = -\mathbf F_{i,b}\cdot\Delta\mathbf e$, $\Delta N_j = \mathbf F_{j,b}\cdot\Delta\mathbf e$ y, a lo largo del elemento, $-L_0\int_0^\xi \tilde{\mathbf q}_b\cdot\Delta\mathbf e\,d\xi'$. *Medido* en el trípode: orden 2.0; con los ejes del estado base, 1.82 y 1.59 (la carga transversal de este caso es pequeña frente a N: la diferencia de primer orden apenas asoma sobre la de segundo).
- **2026-11-29** · **Energía almacenada, decisión del usuario del 2026-11-29 («la 1»)** (ADR 0038, «Enmienda del 2026-11-29»). La energía elástica de la historia tomaba $\tfrac12\,\mathbf u_e\cdot\mathbf f_e$, que con giros grandes cuenta el movimiento de cuerpo rígido de la barra (*medido*: con $\varepsilon = 10^{-3}$, 1.15 veces la energía con 1°, 16 con 10°, 1001 con 90°). El elemento entrega ahora $E_e = \tfrac12\,\sigma\,\varepsilon\,A\,L_0 = \tfrac12\,N\,(l - L_0)$ con la $\sigma$ del estado que equilibró el paso, y `nodal_forces(U, trial)` $= N\,[-\mathbf e;\ \mathbf e]$. Sin giro es la misma cifra que antes; la regla de admisión de las energías no cambia (materiales de la secante). Pruebas: `tests/test_corot_stored_energy.py`.
- **2026-11-30** · Como [Truss2DCorot](Truss2DCorot.md) (decisión del usuario del 2026-11-30, «la 1»): Rayleigh con β ≠ 0 en un análisis dinámico no lineal es error hasta la forma objetiva del amortiguamiento; se programa en el paso 1 del ADR 0046.
- **2026-12-16** · Como [Truss2DCorot](Truss2DCorot.md) (paso C-i del ADR 0048): fuera de una base capturada, el esfuerzo del punto es $\sigma_b + E_{t,b}\,\mathbf e_b\cdot(\Delta\mathbf u_j - \Delta\mathbf u_i)/L_0$.
- **2026-12-20** · Longitud actual nula en un iterado (ADR 0049, punto 11; decidido por la IA aplicando la regla de `det F ≤ 0` de la spec `Quad4TL` §13; verificado por `teorico-solidum`, `informes/teorico/verificacion_paso1_adr0049_2026-12-20.md`): sin cuerda no hay marco corrotacional; es `det F = 0` del elemento de línea, así que el elemento lanza `InadmissibleIterateError` con su id (antes `ValueError`, traza y código 1), el corrector abandona el paso y lo repite más corto. *Medido*: dos `Truss2DCorot` con Fx = −EA₁ en 1 paso, cuyo primer iterado lleva un nodo exactamente sobre el otro, convergen con 1 bisección al estado de 2 pasos, u = (−1.92282, 0.00513). Con longitud casi nula nada cambia (el aviso de pequeñas deformaciones sigue saliendo). Texto del mensaje aprobado por el usuario el mismo día.
