# CABLE 3D COROTACIONAL — tensión unilateral, grandes rotaciones en el espacio

> Orden de trabajo. El usuario escribe **especificación física**, **formulación numérica** y **contrato**; la IA rellena **implementación** y responde en **diálogo**.

---

## Especificación física

### 0. Descripción general
Elemento 1D inmerso en el espacio 3D que modela un **cable**: dos nodos articulados que solo transmiten **fuerza axial de tensión**. En compresión o estado sin tensar, el elemento no transmite nada. Cinemática **corotacional** (Updated Lagrangian): el eje rota libremente en el espacio, la longitud se mide sobre la configuración corriente.

La unilateralidad vive en el **material**; el elemento es la maquinaria cinemática 3D. Para obtener respuesta física de cable, emparejar con `CableMaterial1D`. Con un material elástico clásico, el elemento se comporta como una barra corotacional 3D.

### 1. Cinemática
- Referencia: $\mathbf X_1, \mathbf X_2 \in \mathbb{R}^3$, longitud geométrica $L = \|\mathbf X_2 - \mathbf X_1\|$.
- Sin tensión: longitud $L_0$ del cable descargado (parámetro opcional `L0`; por defecto $L_0 = L$).
- Corriente: $\mathbf x_i = \mathbf X_i + \mathbf u_i$, longitud $l = \|\mathbf x_2 - \mathbf x_1\|$.

Vector unitario del eje corriente:
$$\hat{\mathbf e} = \frac{\mathbf x_2 - \mathbf x_1}{l} = (c_x, c_y, c_z), \qquad c_x^2 + c_y^2 + c_z^2 = 1.$$

### 2. Medida de deformación
Ingenieril corotacional, respecto de la longitud sin tensión:
$$\varepsilon = \frac{l - L_0}{L_0}.$$

**Pretensión** (2026-10-01): igual que en `Cable2DCorot`. Con $L_0 < L$ el cable arranca con $\varepsilon_0 = (L - L_0)/L_0$ y, con material elástico en tracción, $N_0 = E\,A\,\varepsilon_0$; con $L_0 > L$ arranca flojo; con $L_0 = L$ (por defecto) nada cambia.

### 3. Ecuación constitutiva
Delegada al material con `STRAIN_DIM = 1`. El elemento llama `material.compute_state(ε, state)` por el gancho `material_response(g, ε)` de la clase base (ADR 0048) y recibe $(\sigma, E_t, \text{nuevo estado})$ sin inspeccionar su naturaleza. La unilateralidad (si la hay) es responsabilidad del material.

### 4. Equilibrio — forma débil incremental
PTV estándar; el elemento calcula solo el lado interno:
$$\delta W_{\text{int}} = \delta\mathbf u_e^\top\,\mathbf F_{\text{int}}, \qquad \mathbf K_T = \frac{\partial\mathbf F_{\text{int}}}{\partial\mathbf u_e} = \mathbf K_M + \mathbf K_G.$$

El vector nodal equivalente de una fuerza de cuerpo $\mathbf b$ es $\mathbf b\,A\,L_0/2$ por nodo (`compute_body_load`): $A\,L_0$ es el volumen de material del cable descargado.

---

## Formulación numérica (FEM)

### 6. Discretización
Dos nodos, 3 DOFs por nodo ($u_x, u_y, u_z$). Vector elemental de 6 componentes:
$$\mathbf u_e = [u_x^{(1)}, u_y^{(1)}, u_z^{(1)}, u_x^{(2)}, u_y^{(2)}, u_z^{(2)}]^\top.$$

### 7. Vector dirección actual
$$\mathbf d = [-c_x,\; -c_y,\; -c_z,\; c_x,\; c_y,\; c_z]^\top, \qquad \|\mathbf d\|^2 = 2,$$
con los cosenos evaluados en configuración **corriente**.

### 8. Matriz B corotacional
$$\mathbf B = \frac{1}{L_0}\,\mathbf d^\top, \qquad \varepsilon = \mathbf B\,\mathbf u_e.$$

### 9. Rigidez tangente
**Material**:
$$\mathbf K_M = \frac{E_t\,A}{L_0}\,\mathbf d\,\mathbf d^\top \quad (6\times 6,\ \text{rango 1}).$$

**Geométrica**: en 3D la dirección perpendicular al eje es un plano bidimensional. Se usa el proyector perpendicular $\mathbf P_3 = \mathbf I_3 - \hat{\mathbf e}\hat{\mathbf e}^\top$ ($3\times 3$, rango 2):
$$\mathbf K_G = \frac{N}{l}\,\begin{bmatrix}\mathbf P_3 & -\mathbf P_3 \\ -\mathbf P_3 & \mathbf P_3\end{bmatrix} \quad (6\times 6,\ \text{rango 2}), \qquad N = \sigma A.$$

**Caso destensado** (material unilateral con $\varepsilon \leq 0$): el material devuelve $\sigma = 0$, $E_t = 0$, luego $N = 0$ y **ambas contribuciones se anulan** — $\mathbf K_T = \mathbf 0$. El elemento aporta cero al sistema global.

**Caso pretensado** ($L_0 < L$): en la configuración de referencia $N = N_0 > 0$ y $\mathbf K_G$ aporta la rigidez $N_0/L$ en las dos direcciones perpendiculares al eje desde el primer paso.

### 10. Fuerzas internas
$$\mathbf F_{\text{int}} = N\,\mathbf d.$$

### 11. Cuadratura
No aplica (forma cerrada).

---

## Contrato de implementación

```yaml
name: Cable3DCorot
kind: element
status: validated

interface:
  dof_names: [ux, uy, uz]
  n_nodes: 2
  strain_dim: 1
  n_integration_points: 1

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - de_borst_crisfield: "§3.1, cinemática de la armadura corrotacional; la unilateralidad la aporta CableMaterial1D"
  general_codes:
    - ansys: "LINK180 con SECCONTROL de sólo tracción"
    - abaqus: "T3D2 + *NO COMPRESSION, NLGEOM"
    - opensees: "corotTruss (ndm = 3) + uniaxialMaterial Elastic con Eneg = 0"

parameters:
  - { name: A, type: float, domain: positive, required: true, desc: "Área de la sección transversal del cable" }
  - { name: L0, type: float, domain: positive, required: false, desc: "Longitud sin tensión (> 0). Por defecto, la longitud geométrica entre nodos; menor ⇒ cable pretensado, mayor ⇒ cable flojo" }

material_contract:
  signature: "compute_state(ε, state) -> (σ, E_tangent, state')"
  strain_kind: axial escalar (deformación ingenieril corotacional)
  expected_behaviour: "material unilateral (p. ej. CableMaterial1D) para obtener respuesta física de cable; cualquier material con STRAIN_DIM=1 es técnicamente aceptado pero producirá comportamiento de barra"

conventions:
  sign: "σ > 0 ⇔ ε > 0 (elongación); la responsabilidad de anular σ en compresión es del material"
  voigt: "N/A (escalar)"
  node_orientation: "libre; K_T y F_int invariantes bajo permutación"
  configuration: "Updated Lagrangian — l, c_x, c_y, c_z se recalculan en cada evaluación"

validity:
  - "|ε| ≲ 1e-2 en régimen tensado"
  - rotaciones y desplazamientos de cualquier magnitud en el espacio
  - cargas axiales (las transversales se transmiten por destensado-retensado del cable)

out_of_scope:
  - flexión, cortante, momentos, torsión
  - pandeo (irrelevante: el cable no transmite compresión)
  - "catenaria: el cable es recto entre nodos; el peso propio se reparte a los nodos y la flecha se obtiene discretizando en varios elementos"

numerical_caveats:
  - "Cable destensado ⇒ K_T = 0 en los DOFs del elemento. Si otros elementos no garantizan rigidez en esos DOFs, la matriz tangente global puede ser singular."
  - "En transiciones tensado ↔ destensado (ε cruza 0), Newton-Raphson puede oscilar. Usar arc-length o pasos finos si el problema atraviesa destensiones."

acceptance:
  - name: cable tensado coincide con barra corotacional 3D
    setup: "cable con orientación arbitraria, material lineal (Elastic1D), desplazamiento axial pequeño (ε ~ 1e-6)"
    expect: "K_T y F_int coinciden con Truss3DCorot a tolerancia rtol = 1e-4"
    tol_rel: 1.0e-4

  - name: cable destensado produce aportación nula
    setup: "cable sobre eje x con CableMaterial1D, u_x nodo 2 = -1e-3 ⇒ ε < 0"
    expect: "σ = 0, F_int = 0, K_T = matriz cero"
    tol_abs: 1.0e-12

  - name: invariancia bajo rotación rígida 3D
    setup: "cable inicial sobre eje x, rotación rígida de 45° en plano x-z"
    expect: "σ = 0 y F_int = 0 (independiente del material)"
    tol_abs: 1.0e-10

  - name: cruce por cero
    setup: "u_e = 0 con material unilateral"
    expect: "σ = 0, E_t = 0, F_int = 0, K_T = 0"
    tol_abs: 1.0e-12

  - name: pretensión inicial exacta en un cable oblicuo
    setup: "CableMaterial1D (E=2e11), A=3e-4, cable oblicuo en el espacio, L0 de la pretensión T0 = 25 kN; u_e = 0"
    expect: "N = T0, rigidez transversal vᵀ·K_T·v = T0/L para un desplazamiento unitario perpendicular al eje, F_int = T0·d"
    tol_rel: 1.0e-10

  - name: cuerda pretensada con carga central en 3D
    setup: "dos cables colineales sobre el eje x con extremos fijos, pretensión T0, carga P = 3 kN según −z en el nodo central; NonlinearSolver"
    expect: "misma solución analítica que el criterio 6 de Cable2DCorot; desplazamiento según y nulo"
    tol_rel: 1.0e-9

  - name: L0 inválida
    setup: "L0 ∈ {0, −1, ∞, NaN}"
    expect: "ValueError que nombra L0"

references:
  - "Crisfield M.A., Non-linear Finite Element Analysis of Solids and Structures, vol.1, §3.3"
  - "Belytschko T., Nonlinear Finite Elements for Continua and Structures, §4.5"
  - "Irvine H.M., Cable Structures, MIT Press, §1.2"
```

---

## Implementación

- **Archivo**: [solidum/elements/cable.py](../../solidum/elements/cable.py) — comparte archivo con `Cable2DCorot` por convención temática del proyecto; no comparte código.
- **Clase**: `Cable3DCorot` — hereda directamente de `Element` (no de `Cable2DCorot`, no de `Truss3DCorot`, no de ningún otro elemento). Maquinaria cinemática 3D autónoma.
- **Tests**: [tests/test_cable_elements.py](../../tests/test_cable_elements.py) · `TestCable3DCorot` — los 4 criterios de `acceptance` más un test de registro:
  - `test_acceptance_cable_tensado_como_barra_corot_3d` (criterio 1).
  - `test_acceptance_cable_destensado_aportacion_nula` (criterio 2).
  - `test_acceptance_rotacion_rigida_3d` (criterio 3).
  - `test_acceptance_cruce_por_cero` (criterio 4).
  - `test_registro_en_registry` — autodiscover.
  - `TestPretensionLongitudSinTension` (criterios compartidos con `Cable2DCorot`): `test_pretension_inicial_exacta_3d_oblicuo`, `test_cuerda_pretensada_carga_central_3d` y `test_L0_invalido_se_rechaza`.
- **Notas de traducción**:
  - La clase duplica la maquinaria corotacional 3D de `Truss3DCorot`. Duplicación deliberada por la misma razón que en 2D: desacoplar la evolución futura de armaduras y cables.
  - El proyector $\mathbf P_3 = \mathbf I_3 - \hat{\mathbf e}\hat{\mathbf e}^\top$ se construye con `solidum.math.geometry.perpendicular_projector(ê)`, helper compartido con `Truss3DCorot` (operación geométrica pura, ortogonal al hecho de que el material sea unilateral o no).
  - `_current_geometry` tolera nodos con 2 ó 3 coordenadas (completa con $z=0$ si falta), heredando la flexibilidad de `Truss3D` para problemas embebidos. Devuelve $(l, c_x, c_y, c_z, l - L_0)$.
  - **Redondeo** (2026-11-28, ADR 0007): cuerda con coordenadas relativas y alargamiento sin cancelación, como en `Cable2DCorot` (`solidum.math.geometry.chord_stretch` y $L_{geo} - L_0$ calculado al construir), con el mismo sesgo constante de ~1 épsilon de máquina en $\varepsilon$ cuando $L_0 \neq L_{geo}$. Pruebas: [tests/test_corot_roundoff.py](../../tests/test_corot_roundoff.py).
  - En estado destensado, $\mathbf K_M = \mathbf 0$ y $\mathbf K_G = \mathbf 0$ simultáneamente; el elemento aporta literalmente ceros al ensamblaje.
  - El test del criterio 1 compara directamente contra `Truss3DCorot` con material `Elastic1D`: si ambos producen $\mathbf K$ y $\mathbf F_{\text{int}}$ iguales a tolerancia, la cinemática del cable y de la barra son consistentes entre sí en el régimen tensado.

---

## Diálogo

- **2026-04-21** · Elemento creado como pieza totalmente autónoma por decisión del usuario: no hereda de `Cable2DCorot` ni de `Truss3DCorot`. Compartir archivo con `Cable2DCorot` (`solidum/elements/cable.py`) es convención temática del proyecto (elementos del mismo dominio conviven en un archivo, como las 4 armaduras y los 2 frames 2D en `structural.py`), no implica dependencia de código.
- **2026-04-21** · La única diferencia estructural con `Cable2DCorot` es el proyector 3D: en 2D la perpendicular es un vector único ($\mathbf n$); en 3D es un plano (dimensión 2). Esto se refleja en el rango de $\mathbf K_G$: 1 en 2D, 2 en 3D.
- **2026-09-22** · Auditoría global: `internal_forces(U, equivalent_load=None)`: cuando el `Assembler` ensambló peso propio o fuerza de cuerpo, `solidum.run` pasa el vector nodal equivalente del elemento (escalado por λ_final) y las fuerzas internas de extremo son `F_int − f_eq` en ejes locales. Antes se devolvía `K·u`, que con carga distribuida son fuerzas nodales, no fuerzas internas: un voladizo bajo peso propio daba V_i = qL/2 y M_i = −5qL²/12 en vez de qL y −qL²/2, contradiciendo a las reacciones. Para barras y cables se proyectan las fuerzas de extremo netas sobre el eje (`axial_end_forces`): con carga axial distribuida N_i ≠ N_j.
- **2026-10-01** · **Pretensión por longitud sin tensión** `L0`, con la misma formulación y justificación que en `Cable2DCorot` (ver su diálogo). La validación del validador es compartida (`_unstressed_length` en `cable.py`). La cuerda pretensada recta destapó un falso positivo de la red de seguridad del ADR 0019: con todos los nodos sobre una recta, el giro alrededor de ella no mueve ningún DOF y se denunciaba como mecanismo. Corregido en `model_checks.py`.
- **2026-10-27** · Como `Cable2DCorot`: una fuerza de cuerpo como campo `b(x)` se rechaza con un mensaje claro (ADR 0022, fase 4).
- **2026-11-28** · Como `Cable2DCorot` (decisión del usuario del 2026-11-28, opción B): N de una perturbación lineal es la linealización de la que reporta el análisis no lineal, con el giro del eje $\Delta\mathbf e = (\mathbf I - \mathbf e_b\mathbf e_b^\top)\,\Delta\mathbf d / l_b$ sobre las fuerzas nodales netas del estado base. La derivada se prueba frente a diferencias finitas (`test_linear_perturbation.py::TestGiroDeLaCuerda`); el caso con peso, en `Cable2DCorot`.
- **2026-11-29** · **Energía almacenada, decisión del usuario del 2026-11-29 («la 1»)** (ADR 0038, «Enmienda del 2026-11-29»). La energía elástica de la historia tomaba $\tfrac12\,\mathbf u_e\cdot\mathbf f_e$, que con giros grandes cuenta el movimiento de cuerpo rígido de la barra (*medido*: con $\varepsilon = 10^{-3}$, 1.15 veces la energía con 1°, 16 con 10°, 1001 con 90°). El elemento entrega ahora $E_e = \tfrac12\,\sigma\,\varepsilon\,A\,L_0 = \tfrac12\,N\,(l - L_0)$ con la $\sigma$ del estado que equilibró el paso; en un cable pretensado incluye el alargamiento inicial, y `nodal_forces(U, trial)` $= N\,[-\mathbf e;\ \mathbf e]$. Sin giro es la misma cifra que antes; la regla de admisión de las energías no cambia (materiales de la secante). Pruebas: `tests/test_corot_stored_energy.py`.
- **2026-11-30** · Como [Truss2DCorot](Truss2DCorot.md) (decisión del usuario del 2026-11-30, «la 1»): Rayleigh con β ≠ 0 en un análisis dinámico no lineal es error hasta la forma objetiva del amortiguamiento; se programa en el paso 1 del ADR 0046.
- **2026-12-16** · Como [Truss2DCorot](Truss2DCorot.md) (paso C-i del ADR 0048): fuera de una base capturada, el esfuerzo del punto es $\sigma_b + E_{t,b}\,\mathbf e_b\cdot(\Delta\mathbf u_j - \Delta\mathbf u_i)/L_0$. En un cable pretensado $L_0$ es la longitud sin esfuerzo; el flojo da $\sigma_{\text{lin}} = 0$.
- **2026-12-20** · Longitud actual nula en un iterado (ADR 0049, punto 11; decidido por la IA aplicando la regla de `det F ≤ 0` de la spec `Quad4TL` §13; verificado por `teorico-solidum`, `informes/teorico/verificacion_paso1_adr0049_2026-12-20.md`): sin cuerda no hay marco corrotacional; es `det F = 0` del elemento de línea, así que el elemento lanza `InadmissibleIterateError` con su id (antes `ValueError`, traza y código 1), el corrector abandona el paso y lo repite más corto. *Medido*: dos `Truss2DCorot` con Fx = −EA₁ en 1 paso, cuyo primer iterado lleva un nodo exactamente sobre el otro, convergen con 1 bisección al estado de 2 pasos, u = (−1.92282, 0.00513). Con longitud casi nula nada cambia (el aviso de pequeñas deformaciones sigue saliendo). Texto del mensaje aprobado por el usuario el mismo día.
