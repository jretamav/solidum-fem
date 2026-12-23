# ArcLengthSolver — Análisis estático no lineal por longitud de arco cilíndrico (Crisfield)

> Spec **retroactiva**: el solver existe desde la fase de daño/softening y está validado por tests de snap-through, snap-back y daño post-pico. Esta spec lo documenta sin cambiar comportamiento — H-5.3 de la auditoría 2026-05-18.

---

## Especificación física

### 0. Descripción general

Análisis estático **no lineal** que traza curvas de equilibrio $\mathbf U(\lambda)$ atravesando puntos límite (snap-through, snap-back) donde $d\lambda/dU$ cambia de signo. A diferencia de `NonlinearSolver` (control de carga, $\lambda$ creciente impuesto), el arc-length **trata $\lambda$ como incógnita adicional** y restringe el avance combinado en $(U, \lambda)$ a un arco fijo $dl$ en el espacio aumentado. Esto permite seguir la respuesta postcrítica de estructuras con softening, pandeo geométrico, y daño con rama descendente.

Algoritmo: **Crisfield cilíndrico** (1981) — restricción cuadrática $\lVert\Delta\mathbf U\rVert^2 = dl^2$, $\lambda$ libre.

### 1. Ecuación de equilibrio resuelta

Forma fuerte:

$$\mathbf F_{\text{int}}(\mathbf U) \;=\; \lambda\,\mathbf F_{\text{ext}}^{\text{ref}}$$

con $\lambda$ incógnita, sujeta a la restricción cilíndrica de Crisfield en cada paso:

$$\lVert\Delta\mathbf U^{\text{paso}}\rVert^2 \;=\; dl^2$$

(versión **cilíndrica**: no incluye $\Delta\lambda^2$, equivalente a tomar $\psi = 0$ en el parámetro de escala carga-desplazamiento; la versión esférica $\lVert\Delta\mathbf U\rVert^2 + \psi^2\Delta\lambda^2\lVert\mathbf F_{\text{ext}}^{\text{ref}}\rVert^2 = dl^2$ no está implementada).

La norma $\lVert\Delta\mathbf U\rVert$ se evalúa sobre el vector completo de desplazamientos: DOF libres, esclavos de las MPC y prescritos (estos con $\Delta\lambda\,\mathbf g$). Los puntos trazados dependen de esa métrica. Con MPC no coinciden paso a paso con los de un modelo equivalente sin ellas, aunque todos son de equilibrio; con materiales dependientes de la trayectoria la diferencia queda dentro del error de discretización de la trayectoria de carga (auditoría de las MPC, 2026-09-30). Un desplazamiento prescrito grande frente a la deformación acerca el paso a un control por carga.

### 2. Condiciones de contorno

Idénticas a `NonlinearSolver`: Dirichlet (homogéneo / no homogéneo) y MPC vía ADR 0004. Los desplazamientos prescritos no nulos (Dirichlet no homogéneo y término $g$ de las MPC) se aplican proporcionalmente a $\lambda$ y lo siguen también cuando la carga baja.

### 3. Salidas físicas

- $\mathbf U$ final en $\lambda \to \lambda_{\max}$ (o cuando se alcance `max_steps`).
- **Etapas de carga** (ADR 0026): `solve(F_ref, …, u0=…, constant_load=…)` parte del estado `u0` (desplazamientos de la etapa anterior; el estado interno de los elementos lo guarda el ensamblador) con la carga constante $\mathbf F_c$ ya aplicada. El residuo es $\mathbf F_c + \lambda\,\mathbf F_\text{ref} - \mathbf F_\text{int}(\mathbf U)$ con $\lambda = 0$ al empezar, y los valores impuestos crecen de los de partida a los del modelo, $\mathbf g(\lambda) = \mathbf g_0 + \lambda(\mathbf g - \mathbf g_0)$ con $\mathbf g_0 = \mathbf U_0 - \mathbf T\,\mathbf U_0[\text{libres}]$. La etapa comprueba que empieza en equilibrio (`initial_residual`) y avisa si no. `solidum.run(..., previous=resultado)` continúa la etapa anterior: `u0 = previous.U`, `constant_load = previous.F_applied`.
- **Parada en el valor de una magnitud** (ADR 0025, ampliado el 2026-11-09): con `control` (combinación $\mathbf c^\top\mathbf U$ de grados de libertad) y `control_target`, el trazado se detiene cuando la magnitud alcanza ese valor absoluto. `control` sólo mide; el paso que cruza el objetivo se repite desde el último estado convergido con la restricción $\mathbf c^\top\Delta\mathbf U$ = lo que falta (la del control indirecto), así que el último punto coincide con el objetivo a precisión de máquina. Si un paso cruza también `max_lambda`, se llega al que está antes en el tramo.
- Estado de terminación (ADR 0025): `termination` ∈ {`max_lambda`, `control_target`, `max_steps`, `diverged`}, `completed`, `lambda_final`, `steps_done`, `n_bisections`, `n_revisions` (repeticiones de paso por la revisión del paso convergido, ADR 0041) y `U_final` (último estado convergido). Se fijan también cuando `solve` termina con una excepción y se reinician al empezar. El fracaso lanza una `SolverDivergedError` tipada: `StepConstraintError` si la restricción del paso no tiene solución (raíces imaginarias), `StepRevisionError` si la revisión del paso convergido no termina, la clasificación del ADR 0011 en el resto.
- Historia disponible vía `step_callback(step, U, lambda)`.
- Trazas $\lambda(U_i)$ para visualizar snap-through/snap-back.

---

## Formulación numérica

### 4. Esquema operativo

```
λ = 0
dl = (sin fijar)
mientras λ < max_lambda y step < max_steps:
    # Predictor tangente
    K_t, F_int = assemble_non_linear_system(U_iter)
    δu_t = K_t^{-1} · F_ext^ref          # desplazamiento tangente unitario
    si dl sin fijar:                     # primer paso (§5)
        dl = Δl₁ = initial_dl  ó  initial_dlambda · ‖δu_t‖
    sign = sign(δU_prev · δu_t)          # evitar revertir dirección
    Δλ_pred = sign · dl / ‖δu_t‖
    ΔU_pred = Δλ_pred · δu_t

    # Corrector iterativo
    para iter en range(max_iter):
        K_t, F_int = assemble_non_linear_system(U_iter)
        R = (λ + Δλ)·F_ext^ref - F_int
        δu_R = K_t^{-1} · R               # corrección por residuo
        δu_t = K_t^{-1} · F_ext^ref       # tangente (refresh)

        # Restricción cuadrática de Crisfield
        # ‖ΔU_new + ddλ·δu_t‖² = dl²
        # ⇒ resolver ecuación cuadrática en ddλ, elegir raíz por menor ángulo
        ddλ = raiz_de_menor_angulo(...)
        ΔU += δu_R + ddλ · δu_t
        Δλ += ddλ
        U_iter = U_current + ΔU
        si converge (ADR 0007):
            si λ + Δλ > max_lambda:              # cruzó el objetivo (§10)
                no consolidar; llegada exacta:
                Newton puro con λ = max_lambda desde (U_current, λ),
                arrancando de la interpolación lineal del tramo recorrido
            commit_all_states()
            λ += Δλ
            ajustar_dl_adaptativamente(iter)
            break
    si no converge (o falla la llegada):
        dl /= 2                                  # WARNING con el motivo (ADR 0025)
        si dl < 1e-6·Δl₁: termination = diverged; lanzar SolverDivergedError tipada
termination = max_lambda | control_target | max_steps   # ADR 0025
```

### 5. Predictor / corrector

**Predictor tangente**: $\delta\mathbf u_t = \mathbf K_t^{-1}\,\mathbf F_{\text{ext}}^{\text{ref}}$ (vector que mide la pendiente local del camino de equilibrio). $\Delta\lambda_{\text{pred}} = \pm dl / \lVert\delta\mathbf u_t\rVert$ con signo determinado por el producto escalar contra el incremento previo $\Delta\mathbf U^{\text{paso prev}}$ — así no se retrocede en el camino tras pasar un punto límite.

**Primer paso (2026-09-23).** $dl$ es una longitud en unidades de desplazamiento, y quien plantea el modelo no conoce de antemano sus desplazamientos. El primer paso se declara, por omisión, como **fracción de la carga de referencia** $\Delta\lambda_1$ (`initial_dlambda`, 0.1 si no se declara) y la longitud de arco se deriva del predictor elástico del primer paso (Crisfield 1991, cap. 9):

$$\Delta l_1 = \Delta\lambda_1\,\lVert\mathbf K_0^{-1}\,\mathbf F_{\text{ext}}^{\text{ref}}\rVert .$$

En régimen elástico el primer paso lleva exactamente $\Delta\lambda_1$, en cualquier sistema de unidades. `initial_dl` fija $\Delta l_1$ directamente (longitud explícita) y es excluyente con `initial_dlambda`. $\Delta l_1$ queda en `dl_reference` y es la referencia de `dl_max_factor` y del umbral de aborto. Una carga de referencia que no produce desplazamiento ($\lVert\delta\mathbf u_t\rVert = 0$) no da escala al primer paso y es un error explícito. La norma mezcla todos los grados de libertad; en marcos, giros y desplazamientos, cuyo peso relativo depende de las unidades (deuda #22): el primer paso es invariante, los siguientes heredan esa mezcla.

**Corrector** (Newton modificado para arc-length, Crisfield): cada iteración resuelve dos sistemas (residuo y tangente), combina con $dd\lambda$ que satisface la restricción cuadrática:

$$\lVert\Delta\mathbf U + dd\lambda\,\delta\mathbf u_t\rVert^2 = dl^2$$

Ecuación cuadrática en $dd\lambda$ con dos raíces. **Selección de raíz**: la que produce **menor ángulo** con el incremento acumulado $\Delta\mathbf U$ (evita pivotear el sentido del arco).

### 6. Criterio de convergencia (ADR 0007)

Idéntico a `NonlinearSolver` — patrón dual fuerza + desplazamiento con escala autoderivada. Compartido vía `ConvergenceCriterion`. La calibración del solver usa $\lVert\mathbf F_{\text{ext}}^{\text{ref}}\rVert$ como referencia de fuerza (no $\lambda\,\mathbf F_{\text{ext}}^{\text{ref}}$, porque $\lambda$ varía).

### 7. Imposición de Dirichlet y MPC

Idéntico al `NonlinearSolver` — `Assembler.reduce(...)` con `U_current` y `load_factor=lambda_iter`.

### 8. Backend algebraico

Régimen **postcrítico**: $\mathbf K_t$ puede ser indefinida (autovalores negativos tras bifurcación). El solver fuerza `is_positive_definite=False` al construir el `linalg`, así el despachador ADR 0003 elige LU automáticamente. Si el usuario fuerza `linear_algebra="cholesky"` desde YAML y $\mathbf K_t$ se vuelve indefinida en algún paso, hay fallback automático a LU con warning.

**Tangente inicial (ADR 0019, 2026-09-30; decisión física del usuario)**: la primera factorización del análisis —la de la tangente en $\mathbf U = \mathbf 0$, que el predictor del primer paso factoriza de todos modos para calcular $\mathbf K_0^{-1}\mathbf F_{\text{ref}}$— se inspecciona antes de usarla (`model_checks.check_initial_tangent`; no se factoriza dos veces). Si tiene un mecanismo interno (el criterio del estático lineal: un pivote pequeño frente a la diagonal dispara el cálculo del modo de menor energía, y es un mecanismo si ese modo no deforma ninguno de los elementos que mueve; ADR 0019, ampliación del 2026-10-20) y ningún componente del modelo puede ganar rigidez al deformarse —ningún elemento con `GEOMETRICALLY_NONLINEAR = True` ni material con `IS_UNILATERAL = True`—, el análisis se rechaza con `IllPosedSystemError`: en pequeños desplazamientos la matriz $\mathbf B$ es constante y la no linealidad del material sólo reduce la rigidez, así que un mecanismo en $\mathbf U = \mathbf 0$ lo es durante todo el análisis, lo active la carga o no. Si hay elementos corrotacionales o materiales unilaterales (una red de cables sin pretensado se rigidiza al tensarse), sólo se avisa en el log. Con el backend iterativo, que no tiene pivotes, se avisa de que la comprobación no se hace. Las tangentes posteriores no se inspeccionan: cerca de un punto límite una tangente casi singular es legítima. La heredan las variantes que sólo cambian la restricción (`IndirectDisplacementSolver`); una variante que redefina `solve` debe llamar a `check_initial_tangent` justo después de `ensure_statically_restrained`, como hace `DissipationArcLengthSolver`.

### 9. Adaptatividad — ajuste de $dl$

Política de auto-ajuste basada en iteraciones del paso:

- Converge en $<$ `dl_grow_iter_threshold` iteraciones ⇒ $dl \to dl \cdot $ `dl_grow_factor` (cota: $\Delta l_1 \cdot$ `dl_max_factor`).
- Converge en $>$ `dl_shrink_iter_threshold` iteraciones ⇒ $dl \to dl \cdot $ `dl_shrink_factor`.
- No converge en `max_iter` ⇒ $dl /= 2$ y reintentar el paso.
- Cota inferior: $dl < $ `ARCLENGTH_MIN_DL_FACTOR` $\cdot\,\Delta l_1$ ⇒ aborto.

### 10. Caveats numéricos

- **Cancelación o bifurcación verdadera**: en bifurcaciones simétricas múltiples, la selección de raíz por menor ángulo puede saltar a un camino paralelo. Para análisis de bifurcación auténtica usar perturbación + post-procesado modal.
- **Raíces imaginarias**: si el discriminante de la cuadrática es negativo (paso demasiado grande, mal condicionamiento severo), el solver aborta el paso y bisecta $dl$.
- **Llegada a $\lambda_{\max}$ (2026-09-23)**: todos los pasos llevan la restricción cilíndrica. Si uno converge con $\lambda > \lambda_{\max}$, su estado no se consolida y el paso se repite desde el último estado convergido con $\lambda = \lambda_{\max}$ fijo (Newton puro), arrancando de la interpolación lineal del tramo recién recorrido; como ese tramo cruza $\lambda_{\max}$, el equilibrio existe y está cerca. Si la llegada no converge, se biseca $dl$. Sustituye al "último paso" anterior, que se decidía extrapolando la tangente ($\lambda + \Delta\lambda_{\text{pred}} \ge \lambda_{\max}$) e imponía $\lambda_{\max}$ en control de carga sin recorrer la curva: podía saltar un punto límite, y un paso de arco que convergía por encima de $\lambda_{\max}$ terminaba el trazado ahí (medido: arco de von Mises, $\lambda_{\text{final}} = 0.398$ con $\lambda_{\max} = 0.39$).
- **Softening con penalización cohesiva rígida** (elemento con discontinuidad embebida del módulo de usuario `discontinuities`, ADR 0020): se registró que no se atravesaba la transición elástico→softening por la casi-singularidad de $\mathbf K_t$ cerca de $\kappa_0$. El diagnóstico es anterior a la corrección de la tangente cohesiva del 2026-09-23 (`597f3d9`), que presentaba al solver una tangente de signo contrario en casi toda la rama, y no se ha vuelto a comprobar con este solver; con control por desplazamiento, `NonlinearSolver` sí recorre hoy esa rama (`tests/user/discontinuities/test_disc_embedded_uniaxial_softening.py`).
- **Diagnóstico de bifurcación por inercia** (Sturm sequence, ADR 0045, 2026-11-29; decisión del usuario en el Diálogo): en cada paso confirmado el monitor de estabilidad cuenta los autovalores negativos de la tangente aceptada y los pone en la línea INFO del paso; avisa si el conteo cambia sin que λ cambie de sentido a lo largo del camino (bifurcación) o si llega a 2 o más. El sentido de λ es el signo de $d\lambda/ds$ en el paso aceptado, con la tangente $\pm(\mathbf K^{-1}\mathbf F_\text{ref}, 1)$ orientada según el incremento del paso (`ArcProblem.path_direction`): tras un punto límite $\mathbf K^{-1}\mathbf F_\text{ref}$ se opone al avance aunque el paso que lo saltó tenga $\Delta\lambda > 0$ (medido en el arco de von Mises, paso 5: λ de 0.9436 a 0.9686, ya en la rama descendente). El predictor sigue orientándose por el producto escalar con el incremento previo (§5); orientarlo por la inercia queda para la deuda #4.

---

## Contrato de implementación

```yaml
name: ArcLengthSolver
kind: solver
status: validated

interface:
  yaml_type: arclength
  output: SolveResult
  pipeline_kind: static

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - de_borst_crisfield: "§4.2 (longitud de arco; 1.ª ed.: Crisfield 1991, cap. 9)"
    - bathe: "§8.4 (métodos con restricción carga-desplazamiento)"
  general_codes:
    - ansys: "ARCLEN"
    - opensees: "integrator ArcLength (α = 0: cilíndrico)"
    - abaqus: "*STATIC, RIKS"

parameters:
  - { name: convergence,              type: ConvergenceCriterion, required: false, default: "ConvergenceCriterion()",
      desc: "Política dual fuerza+desplazamiento (ADR 0007), compartida con NonlinearSolver" }
  - { name: max_iter,                 type: int,   required: false, default: 20,
      desc: "Iteraciones Newton (corrector) máximas por paso" }
  - { name: max_lambda,               type: float, required: false, default: 1.0,
      desc: "Factor de carga objetivo" }
  - { name: initial_dlambda,          type: float, required: false, default: 0.1,
      desc: "Fracción de la carga de referencia del primer paso (adimensional, keyword-only); Δl₁ = Δλ₁·‖K₀⁻¹F_ref‖. Excluyente con initial_dl" }
  - { name: initial_dl,               type: float, required: false, default: null,
      desc: "Longitud de arco del primer paso en unidades de desplazamiento; sólo si se conoce la escala del problema. Excluyente con initial_dlambda" }
  - { name: max_steps,                type: int,   required: false, default: 100,
      desc: "Cota dura sobre el número de pasos. Agotarla no lanza excepción: deja termination = 'max_steps' y completed = False (ADR 0025)" }
  - { name: dl_grow_factor,           type: float, domain: positive, required: false, default: 1.5 }
  - { name: dl_max_factor,            type: float, domain: positive, required: false, default: 5.0,
      desc: "dl máximo = Δl₁ · dl_max_factor" }
  - { name: dl_shrink_factor,         type: float, required: false, default: 0.6 }
  - { name: dl_grow_iter_threshold,   type: int,   required: false, default: 4 }
  - { name: dl_shrink_iter_threshold, type: int,   required: false, default: 8 }
  - { name: linear_algebra,           type: str,   required: false, default: "auto",
      desc: "'auto' (Pardiso si está instalado, si no LU: el solver declara la tangente potencialmente indefinida y no usa Cholesky), 'cholesky', 'pardiso', 'lu', 'iterative[:amg|jacobi|none]' (CG que pasa a MINRES al detectar curvatura negativa)" }
  - { name: control,                  type: list,  required: false, default: null,
      desc: "Magnitud vigilada Σ coef·u(nodo, dof): lista de (nodo, dof, coef) o {node, dof, coef} (keyword-only). Sólo mide; grados de libertad no prescritos" }
  - { name: control_target,           type: float, required: false, default: null,
      desc: "Valor absoluto de la magnitud vigilada en el que se detiene el trazado, con llegada exacta (requiere control; ADR 0025)" }
  - { name: small_strain_limit,       type: float, required: false, default: 0.01,
      desc: "Umbral del rango de pequeñas deformaciones de los elementos que lo vigilan (SMALL_STRAIN_MEASURES): una deformación, > 0. Decisión del usuario del 2026-11-29 (ADR 0045)" }

requirements:
  - "Modelo con potencial snap-through/snap-back (geometría inestable, softening del material)"
  - "Apoyos suficientes; sin modos rígidos"
  - "Carga de referencia que produzca desplazamiento (escala del primer paso)"

conventions:
  units: "heredadas del modelo (ADR 0008)"
  stability: "incondicional respecto a puntos límite; bifurcaciones complejas pueden saltar de rama"

out_of_scope:
  - "Variante esférica del arc-length (ψ ≠ 0) — sólo cilíndrica implementada"
  - "Análisis dinámico ⇒ usar NewmarkSolver y derivados"
  - "Continuación de bifurcaciones múltiples — requiere perturbación explícita por el usuario"
  - "Buckling lineal (eigenproblema) ⇒ futuro BucklingSolver"
  - "Orientación del predictor por la inercia de K_t (el conteo existe desde el ADR 0045; el predictor sigue con el producto escalar, deuda #4)"

acceptance:
  verification:
    - name: barra_traccion_elastica_reproduce_caso_lineal
      setup: "Truss2D elástica, carga axial; arc-length avanza hasta λ=1"
      expect: "U(λ=1) = U_lineal exacto; equilibrio en cada paso"
      tol_rel: 1.0e-10

    - name: snap_through_lee_frame
      setup: "frame Lee con dos barras corotacionales en V, carga vertical en el vértice"
      expect: "se atraviesa el punto límite; respuesta U-λ coincide con Crisfield 1991 Vol.1 Fig. 9.5"
      tol_rel: 1.0e-3

    - name: snap_back_truss_inestable
      setup: "armadura con elemento corotacional cuya rama descendente requiere d λ/dU < 0"
      expect: "se atraviesa el snap-back; signo de Δλ cambia coherentemente"
      tol_rel: 1.0e-3

    - name: damage_softening_post_pico
      setup: "Quad4 con IsotropicDamage2D, tracción monotónica que entra a rama descendente"
      expect: "rama post-pico trazada; convergencia paso a paso"
      tol_rel: 1.0e-3

    - name: ajuste_dl_adaptativo
      setup: "trayectoria con tramos elásticos rápidos y zona post-pico lenta"
      expect: "dl crece en tramos fáciles, se reduce cerca del pico; converge globalmente"

    - name: ultimo_paso_cierra_en_target
      setup: "max_lambda = 0.7 sobre estructura elástica"
      expect: "λ_final = 0.7 exacto (no por overshoot)"
      tol_abs: 1.0e-12

    - name: primer_paso_fraccion_de_carga
      setup: "placa elástica; sin declarar el primer paso, y con initial_dlambda = 0.25"
      expect: "λ del primer paso = 0.1 y 0.25 respectivamente"
      tol_abs: 1.0e-12

    - name: trazado_invariante_ante_unidades
      setup: "misma placa J2 en m y en mm (longitudes ×1000, módulos /10⁶), primer paso por omisión"
      expect: "misma secuencia de λ, U_mm = 1000·U_m, dl_reference ×1000; con una longitud explícita igual en ambos, primeros λ distintos"
      tol_rel: 1.0e-8

    - name: llegada_exacta_dentro_del_tramo
      setup: "arco de von Mises h/L = 0.1, max_lambda = 0.39 (sobre el pico, 0.385), initial_dl = 0.2 y 1.0"
      expect: "λ_final = 0.39 exacto y equilibrio en ese estado (antes: 0.398 y 0.440)"
      tol_abs: 1.0e-12

  specific:
    - name: seleccion_raiz_no_revierte
      setup: "paso tras un snap-back con dos raíces de signos opuestos"
      expect: "se elige la raíz que continúa el camino (menor ángulo con incremento previo)"

    - name: fallback_cholesky_lu_indefinitud
      setup: "linear_algebra='cholesky' forzado, modelo con punto límite"
      expect: "warning + LU al detectar no-PD; análisis continúa"

    - name: mecanismo_interno_en_la_tangente_inicial
      setup: "armadura Pratt del ejemplo 11 sin la diagonal del segundo panel, carga horizontal (ADR 0019, 2026-09-30)"
      expect: "Truss2D ⇒ IllPosedSystemError en el predictor del primer paso, sin bisecar; Truss2DCorot ⇒ un aviso; con la diagonal, nada"

    - name: terminacion_legible
      setup: "Un trazado que agota max_steps y otro que fracasa por longitud mínima de paso (barra de 10 Truss2D con daño localizado, elemento central un 5 % más débil, initial_dlambda = 0.02, max_lambda = 1.2) (ADR 0025)"
      expect: "termination = 'max_steps' y 'diverged', distinguibles sin interpretar mensajes; SolveResult.converged = False y SolveResult.termination = 'max_steps' en el primero"
      ref: "tests/test_trace_termination.py::TestEstadoYExcepcionDelArco::test_max_steps_y_fracaso_son_distinguibles"

    - name: fracaso_tipado_con_su_causa
      setup: "La barra con daño anterior: el arco cilíndrico no pasa el retroceso (ADR 0025)"
      expect: "StepConstraintError, subclase de SolverDivergedError (y de RuntimeError), con «Raíces imaginarias» en el diagnóstico"
      ref: "tests/test_trace_termination.py::TestEstadoYExcepcionDelArco::test_fracaso_del_arco_tipado_con_su_causa"

    - name: estado_reiniciado_en_cada_solve
      setup: "Solver reutilizado: una corrida que termina (max_lambda = 0.5) y otra que fracasa (max_lambda = 1.2); y otra que falla antes del primer paso (mecanismo) (ADR 0025)"
      expect: "Tras el fracaso, lambda_final, steps_done y U_final son los del último paso convergido de esa corrida, no de la anterior; tras el fallo previo, termination = None y contadores a cero"
      ref: "tests/test_trace_termination.py::TestEstadoYExcepcionDelArco"

    - name: etapas_interaccion_n_m
      setup: "Columna de 20 fibras de acero perfectamente plástico (Frame2DEuler, σ_y = 250 MPa, 0.30 × 0.50 m, L = 3 m) con n = P/P_y = 0.3 en la etapa 1 y empuje con IndirectDisplacementSolver hasta 0.09 m en la etapa 2, con 4, 8 y 16 elementos (ADR 0026)"
      expect: "La fuerza lateral máxima converge a M_p·(1 − n²)/L: exceso decreciente de primer orden (cociente 2 ± 0.15 al duplicar los elementos) y límite de Richardson a menos de 0.3 % de la carga límite; la reacción vertical suma P durante el empuje. Medido: +11.7 %, +5.9 %, +3.0 % (+1.5 % con 32); Richardson −0.04 %. Criterio decidido por el usuario (2026-11-09) en lugar del exceso ≤ 2 % con 16 elementos, que con n = 0.3 no se cumple por el error de malla del elemento en desplazamientos (el doble que sin carga axial)"
      ref: "tests/test_load_stages.py::TestInteraccionNM"
    - name: etapas_continuacion
      setup: "Voladizo de 20 fibras de acero con endurecimiento del 1 %: empuje hasta 0.03 m y continuación hasta 0.06 m con previous, frente al empuje directo hasta 0.06 m (ADR 0026)"
      expect: "La misma curva fuerza-desplazamiento en los desplazamientos comunes; el residuo al empezar la etapa tras plastificar es nulo, y empezar en U = 0 con el estado plástico se avisa"
      tol_rel: 1.0e-9
      ref: "tests/test_load_stages.py::TestContinuacion"
    - name: registro_por_omision
      setup: "Empuje de 30 pasos de un voladizo de fibras con IndirectDisplacementSolver (hereda el bucle); tangente singular inyectada en el corrector y en el predictor (ADR 0025)"
      expect: "INFO: una línea por paso y ninguna de iteración (DEBUG las recupera); la tangente singular recuperada es un WARNING con su motivo, sin ERROR; un único ERROR cuando el análisis se detiene"
      ref: "tests/test_solver_logging.py"

references:
  - "Crisfield M.A. (1981). A fast incremental/iterative solution procedure that handles snap-through. Computers and Structures 13, 55-62."
  - "Crisfield M.A. (1991). Non-linear Finite Element Analysis of Solids and Structures, Vol. 1. Wiley. §9 (arc-length cilíndrico)."
  - "Riks E. (1979). An incremental approach to the solution of snapping and buckling problems. Int. J. Solids and Structures 15, 529-551."
  - "de Borst R., Sluys L.J. (1999). Computational Methods in Non-linear Solid Mechanics. TU Delft. §3.5."
  - "ADR 0003, ADR 0007, ADR 0025 (terminación y registro), ADR 0026 (etapas de carga)."
```

---

## Implementación

- **Archivo**: [solidum/math/solvers/arclength.py](../../solidum/math/solvers/arclength.py).
- **Clase**: `ArcLengthSolver`, registrada vía `@SolverRegistry.register` con `PIPELINE_KIND = "static"`.
- **Restricción cuadrática y selección de raíz**: implementada en `solve`. Comparación de ángulos `theta1 = ΔU_iter · (ΔU_new + ddl1·δu_t)`, idem `theta2`, seleccionar el mayor → menor ángulo con la dirección previa.
- **`_make_linalg`**: fuerza `is_positive_definite=False` independientemente de la simetría del dominio (régimen postcrítico).
- **Problema de Newton por paso**: `ArcProblem`, exportado con nombre público en `solidum.math.solvers` (en el código de `arclength.py` sigue llamándose `_ArcProblem`). Lleva el iterado `(U, λ, ΔU)`, las dos resoluciones por iteración y la restricción que fija $dd\lambda$ como método `constraint`. Una variante de arco que sólo cambia la restricción del paso lo hereda y redefine ese método: así lo hacen `IndirectDisplacementSolver` en el programa principal y `DissipationArcLengthSolver` en el módulo de usuario `dissipation_control` (ADR 0020).
- **Entrypoint público**: `solidum.run(domain, solver=ArcLengthSolver(assembler, ...), F_applied=...)` o `solidum.run_yaml(path)`.
- **Tests**:
  - [tests/test_solver_robustness.py](../../tests/test_solver_robustness.py) (`TestArcLengthRobustness`: punto límite, snap-back, recuperación lineal), [tests/test_snap_through_corot.py](../../tests/test_snap_through_corot.py) (armadura de von Mises contra la solución cerrada) y [tests/test_integration.py](../../tests/test_integration.py) (`test_arclength_solver_elastoplastic`).
  - [tests/test_solver_robustness.py](../../tests/test_solver_robustness.py) · `test_arc_length_traverses_damage_softening`.
  - [tests/test_arclength_paso_inicial.py](../../tests/test_arclength_paso_inicial.py) — primer paso como fracción de carga, invariancia ante las unidades, declaración inválida, carga de referencia nula, clave YAML y llegada exacta a `max_lambda`.
  - [tests/test_safety_net_initial_tangent.py](../../tests/test_safety_net_initial_tangent.py) — tangente inicial y aviso del backend iterativo (ADR 0019, 2026-09-30).
- **Red de seguridad (ADR 0019)**: `ensure_statically_restrained` y `check_initial_tangent` al empezar `solve`. `_tangent_predictor` deja pasar `IllPosedSystemError` (el veredicto sobre la tangente inicial) en vez de tratarlo como tangente singular que bisecar.

---

## Diálogo

- **2026-05-19** · Spec creada retroactivamente para cerrar el hueco H-5.3. Solver anterior a la convención de specs. La spec recoge la implementación tal como está al cierre de la sesión de saneamiento post-auditoría.
- **2026-09-22** · Auditoría global: corrector con un ensamblaje por iteración y convergencia evaluada antes de resolver: el estado committed corresponde exactamente a `U_current` (antes se evaluaba R en U_k, se comiteaba el trial de U_k y se guardaba U_{k+1}: un iterado de desfase, del orden de la tolerancia). La parada por `max_steps` sin alcanzar `max_lambda` emite WARNING y se expone en `reached_max_lambda`, `lambda_final` y `steps_done`; `solidum.run` escala `F_applied` por λ_final (reacciones coherentes) y reporta `converged`/`num_steps` reales (antes siempre `True`/1).
- **2026-09-22** · ADR 0015: el bucle de Newton pasa al corrector compartido `NewtonCorrector`; este solver aporta su problema por paso (`_ArcProblem`: iterado `(U, λ, ΔU)`, dos resoluciones por iteración y restricción cilíndrica como método `constraint`; raíces imaginarias → `CorrectionAborted`; predictor tangente en `_tangent_predictor`; retirados `_solve` y `_make_linalg`) y conserva su control de paso. Sin cambio de formulación ni de resultados (suite completa sin tocar ningún valor esperado).
- **2026-09-23** · ADR 0017-0019: `linear_algebra` admite `pardiso` e `iterative` (CG → MINRES automático ante curvatura negativa, adecuado a la tangente indefinida del régimen postcrítico); al empezar `solve` se rechaza un mecanismo rígido (`MechanismError`). Dentro del trazado no se rechaza ningún sistema casi singular: cerca de un punto límite es parte del algoritmo.
- **2026-09-23** · Revisión documental: `tests/test_arclength.py` ya no existe; la cobertura está repartida en `test_solver_robustness.py`, `test_snap_through_corot.py` y `test_integration.py`.
- **2026-09-23** · **Cambio de formulación validado por el usuario** (deuda #26, destapada en el ejemplo 4 del manual de ejemplos). (1) Primer paso adimensional: `initial_dlambda` (0.1 por omisión) y $\Delta l_1 = \Delta\lambda_1\lVert\mathbf K_0^{-1}\mathbf F_{\text{ref}}\rVert$; `initial_dl` pasa a ser una longitud explícita opcional, excluyente, sin valor por omisión. Antes el valor por omisión era `initial_dl = 0.1`, una longitud: en el cilindro J2 del ejemplo 4 pedía $\Delta\lambda = 86$ en el primer paso, el predictor rebasaba `max_lambda` y el solver imponía $\lambda = 1.5$ en control de carga, por encima del colapso, sobre un equilibrio espurio del modelo discreto (0,98 m de desplazamiento). (2) Llegada exacta a `max_lambda` dentro del tramo recorrido, en lugar del paso final decidido por el predictor (§10). Los 84 tests existentes de los dos solvers de arco pasan sin cambiar ningún valor esperado; los nuevos fallan con el código anterior (9 de 11).
- **2026-09-29** · Frontera del programa principal (ADR 0020): el caveat del softening con penalización cohesiva rígida (§10) pasa a nombrar el módulo de usuario `discontinuities` y a declarar que su diagnóstico es anterior a la corrección de la tangente cohesiva (`597f3d9`) y no se ha vuelto a comprobar con este solver. Sin cambio de formulación ni de resultados.
- **2026-09-30** · Red de seguridad del ADR 0019 sobre la tangente inicial (decisión física del usuario; ver la entrada del mismo día en la spec de `NonlinearSolver`): el predictor del primer paso inspecciona sus pivotes nulos; error si el modelo es geométricamente lineal, aviso si tiene elementos geométricamente no lineales o materiales unilaterales; con el backend iterativo, aviso. Sin cambio de resultados en modelos bien planteados.
- **2026-09-29** · Retirado `_negative_pivots()`, el marcador del diagnóstico por inercia que devolvía `None` y que nadie llamaba; §10 y `out_of_scope` lo recogen: no hay diagnóstico por inercia hasta que exista LDLᵀ (deuda #7). El problema por paso (`_ArcProblem` en el código) se exporta con nombre público, `solidum.math.solvers.ArcProblem`, porque lo extienden `IndirectDisplacementSolver` y `DissipationArcLengthSolver`, este último trasladado hoy al módulo de usuario `dissipation_control`. Sin cambio de formulación ni de resultados.
- **2026-09-30** · Misma corrección que en `NonlinearSolver` (deuda #31, entrada del mismo día en su spec): el problema por paso mide `‖TᵀR‖` en vez de `‖R[libres]‖`, que con restricciones multipunto no se anulaba en la solución y hacía fallar todos los pasos. La heredan `IndirectDisplacementSolver` y, por `ArcProblem`, el solver del módulo `dissipation_control`. Sin cambio con sólo Dirichlet. La auditoría de las MPC del mismo día documentó en §1 y §2 que la métrica del arco incluye los DOF esclavos y prescritos y que el término `g` de las MPC sigue a λ; no se cambia la métrica, porque alteraría la secuencia de pasos de los modelos existentes sin corregir ningún error.
- **2026-11-09** · ADR 0025, sin cambio de formulación ni de resultados. Estado de terminación (`termination`, `completed`, `lambda_final`, `steps_done`, `n_bisections`, `U_final`), fijado también tras una excepción y reiniciado en cada `solve`; el fracaso es una `SolverDivergedError` tipada (`StepConstraintError` para las raíces imaginarias; antes, `RuntimeError("Arc-Length fracasó irreparablemente.")` con el diagnóstico sólo en el registro); una tangente singular en el predictor del estado inicial es `SingularTangentError` (antes el bucle repetía el mismo predictor hasta agotar `max_steps`). Registro: una línea `INFO` por paso, iteraciones en `DEBUG`, bisecciones en `WARNING` con su motivo y `ERROR` sólo al detenerse. Puntos de extensión para variantes con objetivo: `_target_reached`, `_limit_step`, `_step_summary`.
- **2026-11-09** · ADR 0026: etapas de carga, heredadas por `IndirectDisplacementSolver`; el problema del paso, el predictor y la llegada a `max_lambda` llevan la carga constante y los valores impuestos de partida. `DissipationArcLengthSolver` (módulo de usuario) las rechaza. Criterios nuevos: `etapas_interaccion_n_m`, `etapas_continuacion`.
- **2026-11-09** · **Decisión del usuario**: el criterio `etapas_interaccion_n_m` es la convergencia de primer orden a $M_p(1-n^2)/L$ con el límite de Richardson a menos de 0.3 %, no un exceso ≤ 2 % con 16 elementos. Con $n = 0.3$ el error de malla del elemento en desplazamientos es el doble que sin carga axial (3.0 % frente a 1.8 % con 16 elementos): lo que la etapa debe garantizar es que el empuje con la carga axial ya aplicada converge a la carga límite de interacción correcta. El dato queda como evidencia para la decisión sobre un elemento formulado en fuerzas.
- **2026-11-09** · **Etapas desde el YAML** (deuda #36 saldada): bloque `stages`, cada etapa con sus `loads` y su `solver`; la etapa estática continúa la anterior como `run(previous=…)` (ADR 0026). Test: `tests/test_yaml_stages.py`.
- **2026-11-09** · Parada en el valor de una magnitud (`control`, `control_target`; ampliación del ADR 0025): el arco cilíndrico se detiene, por ejemplo, en un desplazamiento de nodo, con llegada exacta repitiendo el paso que cruza el objetivo con la restricción del control indirecto. La magnitud y su estado pasan de `IndirectDisplacementSolver` a la base; `_ArcProblem` gana el modo `"indirect"` y la comprobación de cruce. Sin cambio en los trazados sin objetivo (lo comprueba la prueba de que `control` sin objetivo da los mismos pasos). Criterios: arco de von Mises más allá del salto hasta 1.5·h (objetivo a 8ε, mismo punto que el control indirecto, λ a 1e-8), voladizo con plasticidad en fibras (λ a 1e-7 del control indirecto), `max_lambda` antes que el objetivo, objetivo absoluto en una etapa, YAML y errores. Test: `tests/test_arclength_control_target.py`.
- **2026-11-29** · **Aviso de equilibrio inestable con longitud de arco, decisión del usuario del 2026-11-29 («ok la 1»)**; alcance general en la spec `NonlinearSolver` (Diálogo, misma fecha). El índice de inercia de la tangente aceptada es la estabilidad bajo carga muerta constante al λ del paso: tras un punto límite vale ≥ 1 en toda la rama descendente, y eso es lo esperado. Por eso el número de autovalores negativos va en la línea `INFO` de cada paso, sin aviso. `WARNING` sólo en dos casos: (1) el conteo cambia sin que Δλ cambie de signo (un punto límite simple cambia el conteo en ±1 e invierte λ; una bifurcación lo cambia sin invertirlo: la trayectoria cruzó una bifurcación y la rama seguida puede no ser la física; una imperfección permite seguir la rama postcrítica); (2) el conteo llega a 2 o más, con texto más fuerte (Crisfield, vol. 1, detiene su algoritmo con más de un pivote negativo, *leído* por el teórico). Frecuencia del caso (2) con ablandamiento, *medida* al implementar: viga de Petersson con banda de grieta, norma de energía e integración implícita (8 516 incógnitas), control indirecto de la flecha: 0 negativos en los 63 pasos hasta el pico (669.6 N, 0.32 mm) y 1 en los 22 de la rama descendente, ninguno con 2 o más y ningún aviso de estabilidad; el trazado se estancó por bisecciones a 0.36 mm, así que no cubre el postpico profundo (`informes/prototipos_2026-11-29/aviso_estabilidad/petersson_energia/pe_indirecto.py`). Si en otro caso resultara frecuente, vuelve al usuario con los datos. Sustituye, al implementarse, la nota de §10 «Diagnóstico de bifurcación por inercia: no implementado».
