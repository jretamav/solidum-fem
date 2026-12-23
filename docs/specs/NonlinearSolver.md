# NonlinearSolver — Análisis estático no lineal incremental-iterativo (Newton-Raphson con paso adaptativo)

> Spec **retroactiva**: el solver existe desde la primera fase del proyecto y está validado por tests de plasticidad, daño y corotacional. Esta spec lo documenta sin cambiar comportamiento — H-5.3 de la auditoría 2026-05-18.

---

## Especificación física

### 0. Descripción general

Análisis estático **no lineal** con **control de carga** (load-controlled) en una estructura discretizada por FEM. La no-linealidad puede provenir de la geometría (formulación corotacional, grandes desplazamientos pequeñas deformaciones) o del material (plasticidad, daño). Esquema **incremental-iterativo**: la carga objetivo se aplica por incrementos $\Delta\lambda$, y en cada incremento se resuelve el equilibrio por **Newton-Raphson** con tangente reensamblada y paso bisectado al fallar.

### 1. Ecuación de equilibrio resuelta

Forma fuerte semidiscreta, residuo:

$$\mathbf R(\mathbf U, \lambda) \;=\; \lambda\,\mathbf F_{\text{ext}}^{\text{ref}} - \mathbf F_{\text{int}}(\mathbf U) \;=\; \mathbf 0$$

con $\lambda \in [0, 1]$ factor de carga aplicado a la carga de referencia $\mathbf F_{\text{ext}}^{\text{ref}}$, y $\mathbf F_{\text{int}}(\mathbf U)$ fuerzas internas no lineales (dependientes del estado actual de los puntos de Gauss).

### 2. Condiciones de contorno

Idénticas a `LinearSolver`: Dirichlet (homogéneo / no homogéneo) y MPC vía ADR 0004. Los términos independientes no nulos —valores de Dirichlet no homogéneos y término $g$ de las MPC— se aplican proporcionalmente al factor de carga (incremento $\Delta\mathbf g = \mathbf g \cdot \Delta\lambda$).

### 3. Salidas físicas

- $\mathbf U$ final converged en $\lambda = 1$.
- Historia disponible vía `step_callback(step, U, load_factor)` que el usuario puede pasar al solver.
- Diagnóstico de divergencia con excepciones tipadas (ADR 0011): `OscillatingNewtonError`, `SingularTangentError`, `LoadExceedsCapacityError`, `UnknownDivergenceError`, todas subclases de `SolverDivergedError`.
- **Etapas de carga** (ADR 0026): `solve(F_ref, …, u0=…, constant_load=…)` parte del estado `u0` (desplazamientos de la etapa anterior; el estado interno de los elementos lo guarda el ensamblador) con la carga constante $\mathbf F_c$ ya aplicada. El residuo es $\mathbf F_c + \lambda\,\mathbf F_\text{ref} - \mathbf F_\text{int}(\mathbf U)$ con $\lambda = 0$ al empezar, y los valores impuestos crecen de los de partida a los del modelo, $\mathbf g(\lambda) = \mathbf g_0 + \lambda(\mathbf g - \mathbf g_0)$ con $\mathbf g_0 = \mathbf U_0 - \mathbf T\,\mathbf U_0[\text{libres}]$. La etapa comprueba que empieza en equilibrio (`initial_residual`) y avisa si no. `solidum.run(..., previous=resultado)` continúa la etapa anterior: `u0 = previous.U`, `constant_load = previous.F_applied`.
- Estado de terminación (ADR 0025): `termination` (`max_lambda` al completar la carga, `diverged` antes de lanzar), `completed`, `lambda_final`, `steps_done`, `n_bisections`, `n_revisions` (repeticiones de paso por la revisión del paso convergido, ADR 0041) y `U_final`, reiniciados en cada `solve`. Tras un fracaso, `lambda_final` y `U_final` son los del último paso convergido.

---

## Formulación numérica

### 4. Esquema operativo

```
λ = 0
Δλ = 1 / num_steps
mientras λ < 1:
    intentar avanzar λ → λ + Δλ:
        U_iter = U_current
        prepare_all_steps(U_current)              # gancho de inicio de paso (ADR 0020, P5)
        para iter en range(max_iter):
            K_t, F_int = assemble_non_linear_system(U_iter)
            R = (λ+Δλ)·F_ext - F_int
            δU = K_t^{-1} · R                     # reducido ADR 0004
            U_iter, ‖R‖, F_int = line_search(...) # ADR 0011, opt-in
            si converge (ADR 0007 dual):
                commit_all_states()
                λ += Δλ
                si iter < threshold y Δλ < base:
                    Δλ ← min(Δλ · growth, base)   # adaptativo: acelerar
                break
        si no converge:
            Δλ /= 2                               # bisección
            si Δλ < min_delta_lambda:
                clasificar divergencia y raise    # ADR 0011
```

### 5. Predictor / corrector

**Predictor**: $\Delta\mathbf U^{(0)} = \mathbf 0$ — el incremento empieza desde el estado convergido del paso anterior.

**Corrector** (Newton iter $k$): $\mathbf K_t^{(k)}\,\delta\mathbf U^{(k)} = \mathbf R^{(k)}$, $\mathbf U^{(k+1)} = \mathbf U^{(k)} + \alpha\,\delta\mathbf U^{(k)}$, con $\alpha$ del line search (default $\alpha = 1$).

### 6. Criterio de convergencia (ADR 0007)

Patrón dual fuerza + desplazamiento, con escalas autoderivadas:

$$\lVert\mathbf T^\top\mathbf R\rVert \le \text{atol}_F + \text{rtol}_F \cdot \max(\lVert\mathbf F_{\text{ext}}\rVert, \lVert\mathbf F_{\text{int}}\rVert) + c_r\,\varepsilon_m\,\bigl\lVert\,|\mathbf T|^\top|\mathbf K|\,|\mathbf U|\,\bigr\rVert$$

$$\lVert\Delta\mathbf U\rVert \le \text{atol}_d + \text{rtol}_d \cdot \lVert\mathbf U\rVert$$

con $\mathbf T$ el operador de restricciones $\mathbf u = \mathbf T\,\mathbf u_{\text{libre}} + \mathbf g$ (ADR 0004): $\mathbf T^\top\mathbf R = \mathbf 0$ es el equilibrio reducido que resuelve el corrector. Con sólo condiciones de Dirichlet, $\mathbf T^\top\mathbf R = \mathbf R[\text{libres}]$; con restricciones multipunto la fuerza de cada esclavo pasa a sus maestros. Semántica **AND** (ambos simultáneamente). El último término es el **piso de redondeo** (enmienda del ADR 0007, 2026-11-27, decisión del usuario): $\varepsilon_m$ es el épsilon de máquina, los valores absolutos se toman entrada a entrada y $c_r$ = `roundoff_factor` = 10. Calcular $\mathbf F_{\text{int}}$ en doble precisión deja en cada componente un error del orden de $\varepsilon_m(|\mathbf K||\mathbf U|)_i$ que ninguna iteración reduce (medido: el residuo no pasa de 0.5 veces la escala), así que un residuo por debajo del piso cuenta como cero. El piso está **anclado** al intento de paso (segunda enmienda del ADR 0007, 2026-11-27, decisión del usuario): se multiplica por $s_k = \min(1, G\,a/\lVert\mathbf U_k\rVert)$ con $a = \lVert\mathbf U_1\rVert + \lVert\delta\mathbf U_0\rVert$, fijada en la primera evaluación tras una corrección, y $G$ = `roundoff_anchor_factor` = 3, la cota de Newton–Kantorovich (un Newton que converge cuadráticamente desde el arranque no sale de $3a$; con plasticidad o daño uno que converge puede salir, y el piso se reduce sin efecto medido). Sin ancla, en el colapso de un voladizo perfectamente plástico los iterados llegaban a $10^{12}$ m y el piso cubría el desequilibrio (medido: 15 de 301 corridas con ruido de redondeo pasaban el colapso; con el ancla, 0). Calibración: en el primer ensamblaje del solve, `force_scale = max(‖F_ext‖, ‖F_int‖)` y `disp_scale = force_scale / max(|diag(K)|)`. Sin fuerzas (control en desplazamiento desde el reposo) `force_scale = 0` (`atol_F = 0`, el piso lo da el término de redondeo) y `disp_scale = ‖g‖`, la norma de los valores impuestos; hasta la enmienda se usaba `max(…, 1)`, una unidad de fuerza, y un bloque que bajaba sin fuerza por una holgura de contacto se detenía en N y convergía en kN.

### 7. Imposición de Dirichlet y MPC

Idéntica a `LinearSolver` — ADR 0004. El vector $\mathbf g$ (Dirichlet no homogéneo y término independiente de las MPC) se aplica proporcionalmente al factor de carga $\lambda$ a través del operador del Assembler (`U_current=U_iter, load_factor=next_load_factor` en la llamada a `reduce`).

### 8. Backend algebraico

Despacho automático idéntico a `LinearSolver` (Cholesky → Pardiso → LU; iterativo sólo a petición, ADR 0017-0018). Fallback Cholesky→LU activado.

**Red de seguridad (ADR 0019)**: antes del primer paso se rechaza un **mecanismo rígido** (`MechanismError`, con el movimiento libre descrito). Dentro del Newton no se rechaza ningún sistema —cerca de un punto límite resolver uno casi singular es legítimo—, pero el corrector registra el residuo relativo de cada resolución lineal y, si el paso fracasa con un sistema mal resuelto, la divergencia se clasifica como `SingularTangentError` con la causa.

**Tangente inicial (ADR 0019, 2026-09-30; decisión física del usuario)**: la primera factorización del análisis —la de la tangente en $\mathbf U = \mathbf 0$, que el Newton factoriza de todos modos en la primera iteración del primer paso— se inspecciona antes de usarla (`model_checks.check_initial_tangent`; no se factoriza dos veces). Si tiene un mecanismo interno (el criterio del estático lineal: un pivote pequeño frente a la diagonal dispara el cálculo del modo de menor energía, y es un mecanismo si ese modo no deforma ninguno de los elementos que mueve; ADR 0019, ampliación del 2026-10-20) y ningún componente del modelo puede ganar rigidez al deformarse —ningún elemento con `GEOMETRICALLY_NONLINEAR = True` ni material con `IS_UNILATERAL = True`—, el análisis se rechaza con `IllPosedSystemError`: en pequeños desplazamientos la matriz $\mathbf B$ es constante y la no linealidad del material sólo reduce la rigidez, así que un mecanismo en $\mathbf U = \mathbf 0$ lo es durante todo el análisis, lo active la carga o no. Si hay elementos corrotacionales o materiales unilaterales (una red de cables sin pretensado se rigidiza al tensarse), sólo se avisa en el log. Con el backend iterativo, que no tiene pivotes, se avisa de que la comprobación no se hace. Las tangentes posteriores no se inspeccionan: cerca de un punto límite una tangente casi singular es legítima.

**Newton modificado (ADR 0003 fase 2)**: parámetro opcional `freeze_tangent_after_iter`. Si es `int N`, el solver factoriza fresca durante las primeras $N$ iteraciones del paso y reutiliza la factorización en las siguientes iteraciones del mismo paso (no entre pasos — la tangente cambia con $\mathbf U$). Default `None` = Newton estándar (factoriza cada iter).

### 9. Adaptatividad / control de paso

**Acelerado**: si un paso converge en $< $ `NEWTON_ADAPTIVE_GROWTH_ITER_THRESHOLD` iteraciones y $\Delta\lambda < 1/$ `num_steps`, $\Delta\lambda$ se multiplica por `NEWTON_ADAPTIVE_GROWTH_FACTOR` (cota: $1/$`num_steps`).

**Bisección**: si un paso no converge en `max_iter`, $\Delta\lambda \to \Delta\lambda / 2$ y se reintenta. Aborto si $\Delta\lambda < $ `min_delta_lambda`.

**Line search ADR 0011** (opt-in, default `False`): variante GLL (Grippo-Lampariello-Lucidi) — backtracking simple por descenso no monótono. Justificación: line search Wolfe puro rechaza pasos Newton correctos en regímenes plásticos/dañados con residuo transitorio creciente. Documentado en ADR 0011.

### 10. Caveats numéricos

- **Snap-through / snap-back**: NO soportado — `NonlinearSolver` con control de carga falla en puntos límite con $dU/d\lambda \to \infty$ o $d\lambda/dU < 0$. Usar `ArcLengthSolver`. Excepción: el solver atraviesa puntos límite *suaves* (sin cambio de signo en $d\lambda$) con bisección + cinemática corotacional, hallazgo empírico de la auditoría 2026-05-18.
- **Plasticidad perfecta con line search off**: puede oscilar (residuo periódico, no diverge ni converge). Mitigación: activar `line_search=True`.
- **Tangente singular**: lanza `SingularTangentError` con el último estado. Un mecanismo interno de un modelo geométricamente lineal no llega hasta aquí: se rechaza en la tangente inicial (§8).
- **Newton modificado**: con `freeze_tangent_after_iter` no nulo, la convergencia cuadrática se degrada a lineal en las iteraciones congeladas. Útil cuando el coste de factorizar domina (`K_t` grande, materiales con tangente cara de evaluar).

---

## Contrato de implementación

```yaml
name: NonlinearSolver
kind: solver
status: validated

interface:
  yaml_type: nonlinear
  output: SolveResult
  pipeline_kind: static

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - de_borst_crisfield: "§2.4 (Newton-Raphson incremental-iterativo) y §4.1 (búsqueda lineal)"
    - bathe: "§8.4 (Newton-Raphson)"
  general_codes:
    - abaqus: "Abaqus/Standard (Newton con incremento automático)"
    - ansys: "NROPT,FULL con bisección"
    - opensees: "algorithm Newton / NewtonLineSearch"

parameters:
  - { name: convergence,                 type: ConvergenceCriterion, required: false, default: "ConvergenceCriterion()",
      desc: "Política dual fuerza+desplazamiento (ADR 0007)" }
  - { name: max_iter,                    type: int,   required: false, default: 20,
      desc: "Iteraciones Newton máximas por paso antes de bisectar (keyword-only)" }
  - { name: num_steps,                   type: int,   domain: positive, required: false, default: 10,
      desc: "Número base de incrementos para alcanzar λ=1 (keyword-only)" }
  - { name: adaptive,                    type: bool,  required: false, default: true,
      desc: "Habilita acelerado + bisección de Δλ (keyword-only)" }
  - { name: min_delta_lambda,            type: float, required: false, default: NEWTON_DEFAULT_MIN_DELTA_LAMBDA,
      desc: "Cota inferior para Δλ; por debajo se aborta con SolverDivergedError (keyword-only)" }
  - { name: linear_algebra,              type: str,   required: false, default: "auto",
      desc: "'auto' (Cholesky → Pardiso → LU según simetría y dependencias instaladas), 'cholesky', 'pardiso', 'lu', 'iterative[:amg|jacobi|none]' (ADR 0003, 0017, 0018) (keyword-only)" }
  - { name: freeze_tangent_after_iter,   type: int|None, required: false, default: null,
      desc: "Newton modificado: factoriza fresca primeras N iter, congela después (keyword-only)" }
  - { name: line_search,                 type: bool,  required: false, default: false,
      desc: "Line search GLL ADR 0011 (keyword-only)" }
  - { name: small_strain_limit,          type: float, required: false, default: 0.01,
      desc: "Umbral del rango de pequeñas deformaciones de los elementos que lo vigilan (SMALL_STRAIN_MEASURES): una deformación, > 0. Decisión del usuario del 2026-11-29 (ADR 0045)" }

primitives:                # mapa convergence: (clase ConvergenceCriterion, ADR 0007; ADR 0049 punto 4)
  ConvergenceCriterion:
    - { name: rtol_force, type: float, domain: nonnegative, required: false, default: CONVERGENCE_RTOL_FORCE }
    - { name: rtol_disp, type: float, domain: nonnegative, required: false, default: CONVERGENCE_RTOL_DISP }
    - { name: atol_force_factor, type: float, domain: nonnegative, required: false, default: CONVERGENCE_ATOL_FORCE_FACTOR }
    - { name: atol_disp_factor, type: float, domain: nonnegative, required: false, default: CONVERGENCE_ATOL_DISP_FACTOR }
    - { name: roundoff_factor, type: float, domain: nonnegative, required: false, default: CONVERGENCE_ROUNDOFF_FACTOR }
    - { name: roundoff_anchor_factor, type: float, domain: nonnegative, required: false, default: CONVERGENCE_ROUNDOFF_ANCHOR_FACTOR }

requirements:
  - "Modelo con no-linealidad bien definida (material con tangente válida en todo el rango de carga)"
  - "Desplazamientos prescritos (Dirichlet no homogéneo y término g de las MPC) constantes en magnitud (se aplican proporcionalmente a λ)"
  - "Apoyos suficientes para descartar modos rígidos"

conventions:
  units: "heredadas del modelo (ADR 0008)"
  stability: "no garantizada — los puntos límite con d λ/dU<0 abortan vía bisección"

out_of_scope:
  - "Snap-through / snap-back con d λ/dU<0 ⇒ usar ArcLengthSolver"
  - "Análisis dinámico ⇒ usar NewtonNewmarkSolver, NewtonHHTSolver, etc."
  - "Buckling lineal (eigenproblema generalizado) ⇒ futuro BucklingSolver"

acceptance:
  verification:
    - name: recuperacion_caso_lineal
      setup: "modelo enteramente lineal (Elastic2D + Quad4 + sin corotacional)"
      expect: "resultado idéntico a LinearSolver; Newton converge en 1 iteración por paso"
      tol_rel: 1.0e-12

    - name: plasticidad_uniaxial_truss
      setup: "Truss2D con Elastoplastic1D, carga axial creciente hasta plástico"
      expect: "respuesta bilineal exacta (E hasta yield, E_t = E·H/(E+H) después)"
      tol_rel: 1.0e-6

    - name: corotacional_voladizo_grande
      setup: "viga Frame2DEulerCorot, carga lateral grande (rotación >30°)"
      expect: "δ obtenido coincide con benchmark Bathe-Bolourchi 1979"
      tol_rel: 1.0e-3

    - name: damage_bulk_softening
      setup: "Quad4 con IsotropicDamage2D, tracción monotónica hasta post-pico"
      expect: "rama softening trazada; convergencia paso a paso con bisección"
      tol_rel: 1.0e-3

    - name: divergencia_clasificada
      setup: "carga que excede la capacidad última (plasticidad perfecta con mecanismo)"
      expect: "raise OscillatingNewtonError o LoadExceedsCapacityError con métricas estructuradas (ADR 0011)"

    - name: paso_adaptativo_acelera_y_bisecta
      setup: "trayectoria con tramos elásticos rápidos y zona plástica lenta"
      expect: "Δλ crece en tramos fáciles y bisecta en zonas duras; alcanza λ=1"

    - name: mecanismo_interno_en_la_tangente_inicial
      setup: "armadura Pratt del ejemplo 11 sin la diagonal del segundo panel, carga horizontal que no activa el mecanismo (ADR 0019, 2026-09-30)"
      expect: "Truss2D ⇒ IllPosedSystemError antes de iterar; Truss2DCorot ⇒ un aviso y convergencia; con la diagonal, o con material no lineal bien apoyado, ni aviso ni error; mismo número de factorizaciones con la comprobación que sin ella"

  specific:
    - name: newton_modificado_factoriza_menos
      setup: "freeze_tangent_after_iter=2, 5 iter típicas por paso"
      expect: "factorizaciones por paso ≤ 3 en lugar de 5; resultado dentro de tolerancia"
      tol_rel: 1.0e-8

    - name: line_search_corrige_oscilacion_DP
      setup: "Drucker-Prager 2D perfectamente plástico con carga que provoca oscilación"
      expect: "line_search=True converge; line_search=False oscila o requiere bisección extra"

    - name: etapas_p_delta
      setup: "Voladizo de Frame2DEulerCorot con sección de 20 fibras elásticas (L = 3 m, 0.30 × 0.50 m, E = 2e11 Pa), P = 0.3·P_cr en la cabeza en la etapa 1 (NonlinearSolver) y H = 1e4 N en la etapa 2 (NonlinearSolver o ArcLengthSolver), con previous (ADR 0026)"
      expect: "Flecha de la cabeza igual a la de una sola etapa con carga proporcional; contra la viga-columna con acortamiento axial (δ = 2.045488e-4 m) error < 5e-4 con 16 elementos y orden observado 2 ± 0.1"
      tol_rel: 1.0e-9
      ref: "tests/test_load_stages.py::TestPDeltaPorEtapas"
    - name: etapas_coherencia_elastica
      setup: "Columna elástica lineal de Frame2DEuler: gravedad (etapa 1) y empuje con IndirectDisplacementSolver (etapa 2) (ADR 0026)"
      expect: "Desplazamientos iguales a la suma de los dos casos lineales (ux = H·L³/(3EI), uy = −P·L/(EA)); la reacción vertical suma P al terminar la gravedad y en cada paso del empuje"
      tol_rel: 1.0e-10
      ref: "tests/test_load_stages.py::TestCoherenciaElastica"
    - name: etapas_compatibilidad
      setup: "Apoyo con desplazamiento impuesto en la etapa 1 (y cambiado en una etapa 3), columna partida y atada con restricciones multipunto, modelo sin apoyos en la etapa 2, peso propio constante con carga lateral puntual o distribuida que crece (ADR 0026)"
      expect: "El asentamiento se queda y el cambiado crece con λ; las restricciones multipunto dan el resultado del nodo fundido; MechanismError; las fuerzas internas restan la carga equivalente constante con factor 1 y la que crece con λ"
      ref: "tests/test_load_stages.py::TestCompatibilidad"
    - name: terminacion_y_ultimo_paso_convergido
      setup: "Voladizo de 20 fibras de acero perfectamente plástico con carga lateral 5 veces la de referencia, por encima de la capacidad de la sección (ADR 0025)"
      expect: "SolverDivergedError; termination = 'diverged'; lambda_final, steps_done y U_final iguales a los del último paso convergido; con carga admisible, termination = 'max_lambda' y SolveResult.termination = 'max_lambda'"
      ref: "tests/test_trace_termination.py::TestNonlinearSolver"

    - name: registro_por_omision
      setup: "Voladizo de fibras en 20 pasos; tangente singular inyectada en una corrección (ADR 0025)"
      expect: "INFO: una línea por paso y ninguna de iteración; la tangente singular recuperada por bisección es un WARNING con su motivo, sin ERROR"
      ref: "tests/test_solver_logging.py"

references:
  - "Crisfield M.A. (1991). Non-linear Finite Element Analysis of Solids and Structures, Vol. 1. Wiley. §1-§9."
  - "Bonet J., Wood R.D. (2008). Nonlinear Continuum Mechanics for Finite Element Analysis. Cambridge. §8-§9."
  - "de Borst R., Sluys L.J. (1999). Computational Methods in Non-linear Solid Mechanics. TU Delft. §3 (Newton-Raphson y variantes)."
  - "ADR 0003, ADR 0004, ADR 0006, ADR 0007, ADR 0011, ADR 0025, ADR 0026 (etapas de carga)."
```

---

## Implementación

- **Archivo**: [solidum/math/solvers/nonlinear.py](../../solidum/math/solvers/nonlinear.py).
- **Clase**: `NonlinearSolver`, registrada vía `@SolverRegistry.register` con `PIPELINE_KIND = "static"`.
- **Argumentos keyword-only**: todos menos `assembler` y `convergence` son keyword-only (auditoría H-1.5, sesión 2026-05-19, commit `4e4ed54`).
- **Bisección y clasificación**: en `solve`, al fallar `Δλ < min_delta_lambda` se llama a `classify_divergence(residual_history, delta_history, singular_tangent_detected)` que devuelve la subclase apropiada de `SolverDivergedError` con métricas tipadas.
- **Entrypoint público**: `solidum.run(domain, solver=NonlinearSolver(assembler, ...), F_applied=...)` o `solidum.run_yaml(path)`.
- **Red de seguridad (ADR 0019)**: `ensure_statically_restrained` y `check_initial_tangent(assembler, corrector, …)` al empezar `solve`; la segunda pide al corrector su próxima factorización fresca (`NewtonCorrector.inspect_next_factorization`), que es la de la tangente en $\mathbf U = \mathbf 0$.
- **Tests**: cobertura amplísima — todos los tests de plasticidad/daño/corotacional del pipeline estático lo ejercitan. Tests específicos del comportamiento adaptativo y de divergencia tipada en `tests/test_solver_robustness.py` y `tests/test_solver_diagnostics.py`; de la tangente inicial y del aviso del iterativo en [`tests/test_safety_net_initial_tangent.py`](../../tests/test_safety_net_initial_tangent.py).

---

## Diálogo

- **2026-10-20** · Ampliación del ADR 0019 (decisión del usuario): un mecanismo interno ya no se declara por el tamaño de un pivote (`|p| < 1e-13·max|K|`, que dependía de las unidades y dejaba pasar los mecanismos de modelos de unos miles de grados de libertad, cuyo pivote es ruido de redondeo que crece con el tamaño) sino por la energía del modo de menor energía de `K·v = λ·diag(K)·v`, calculado con la factorización existente cuando algún pivote es pequeño frente a la diagonal (`n_small_pivots`, filtro `SUSPECT_PIVOT_RTOL = 1e-8`): es un mecanismo si no deforma ninguno de los elementos que mueve (energía relativa `< MECHANISM_ENERGY_RTOL = 1e-12`). El mensaje nombra los elementos y describe el movimiento. Sin cambio de resultados en los modelos que se resolvían. Pruebas: [`test_internal_mechanisms.py`](../../tests/test_internal_mechanisms.py).
- **2026-05-19** · Spec creada retroactivamente para cerrar el hueco H-5.3. Solver anterior a la convención de specs. Comportamiento documenta el estado tras la sesión de saneamiento post-auditoría (commits `4e4ed54` para keyword-only, ADR 0011 ya integrado).
- **2026-09-22** · Auditoría global: un ensamblaje por iteración: la convergencia se evalúa al inicio de la iteración con (‖R(U_k)‖, ‖δU_{k−1}‖) y el estado trial que se comitea es el del propio ensamblaje en U_k (antes cada iteración ensamblaba dos veces para la misma secuencia de decisiones). `max_iter` es el número máximo de resoluciones por paso. La iteración 0 no evalúa convergencia porque el incremento de Dirichlet λ·g entra en la primera resolución (con control en desplazamiento el residuo en DOFs libres era nulo y declaraba convergencia sin mover el apoyo): todo paso hace al menos una resolución. Expone `steps_done` y `lambda_final`, que `solidum.run` vuelca en `SolveResult.num_steps` (antes siempre 1).
- **2026-09-22** · ADR 0015: el bucle de Newton pasa al corrector compartido `NewtonCorrector`; este solver aporta su problema por paso (`_IncrementalProblem`: residuo `λ·F_ext − F_int`, reducción con el incremento de Dirichlet del paso, sin evaluación en la iteración 0; retirados `_armijo_step` y `_solve_reduced`, ahora `corrector.line_search_step` y `corrector.solve`) y conserva su control de paso. Sin cambio de formulación ni de resultados (suite completa sin tocar ningún valor esperado).
- **2026-09-23** · ADR 0017-0019: despacho con Pardiso e iterativo a petición; comprobación de mecanismo rígido al empezar `solve`; diagnóstico de tangente singular a partir del residuo lineal (sólo diagnóstico, sin cambio del algoritmo).
- **2026-09-30** · **Decisión física del usuario** (red de seguridad, ADR 0019): un mecanismo interno que la carga no activa pasaba sin aviso (Pardiso perturba el pivote nulo y el Newton converge). Ahora se cuentan los pivotes nulos de la tangente inicial: error si el modelo es geométricamente lineal, aviso si tiene elementos geométricamente no lineales (contrato nuevo `Element.GEOMETRICALLY_NONLINEAR`) o materiales unilaterales —esto último, refinamiento de la IA sobre la decisión, confirmado por el usuario—. Reutiliza la primera factorización del Newton. Con el backend iterativo, aviso una vez por análisis. Sin cambio de resultados en modelos bien planteados (suite completa); el único test existente afectado modelaba de verdad un mecanismo interno (`test_model_safety_net.py`, bloques unidos por un nudo).
- **2026-09-29** · Frontera del programa principal (ADR 0020): la discontinuidad embebida es un módulo de usuario (`discontinuities`) y deja de figurar en la cobertura de esta spec. Retirado el caveat «softening severo con penalización cohesiva rígida»: lo desmiente `tests/user/discontinuities/test_disc_embedded_uniaxial_softening.py`, donde este solver, con control por desplazamiento y $K_e = 10^{15}$, recorre el ablandamiento hasta la separación completa frente a la solución exacta. El fallo antiguo venía de la tangente cohesiva de signo erróneo, corregida el 2026-09-23 (`597f3d9`). Sin cambio de formulación ni de resultados.
- **2026-09-30** · Corrección sin cambio de formulación (deuda #31): con restricciones multipunto el criterio medía `‖R[libres]‖`, que en la solución no se anula en los maestros —la fuerza del esclavo pasa a ellos—; el Newton, que ya resolvía el sistema reducido del ADR 0004, llegaba a la solución sin declarar convergencia y el solver acababa en `OscillatingNewtonError`. Ahora mide `‖TᵀR‖` (§6), como `NewtonNewmarkSolver`. Con sólo Dirichlet las dos normas coinciden exactamente: ningún resultado previo cambia. Test `tests/test_mpc_nonlinear_static.py` (apoyo oblicuo y placas atadas: reproduce `LinearSolver` y cumple la restricción).
- **2026-11-09** · ADR 0025, sin cambio de resultados: estado de terminación como en la familia del arco; registro con una línea `INFO` por paso convergido (el intento y la aceleración del incremento pasan a `DEBUG`), bisecciones en `WARNING` con su motivo y una línea `ERROR` antes de la excepción tipada.
- **2026-11-09** · ADR 0026: etapas de carga (`u0`, `constant_load`; `solidum.run(..., previous=...)`), sin cambio en una corrida sin ellas. Valores impuestos que crecen desde los de partida, comprobación del equilibrio inicial y aviso al empezar en U = 0 con estado de un análisis anterior. Criterios nuevos: `etapas_p_delta`, `etapas_coherencia_elastica`, `etapas_compatibilidad`.
- **2026-11-09** · **Etapas desde el YAML** (deuda #36 saldada): bloque `stages`, cada etapa con sus `loads` y su `solver`; la etapa estática continúa la anterior como `run(previous=…)` (ADR 0026). Test: `tests/test_yaml_stages.py`.
- **2026-11-29** · **Alcance del aviso de equilibrio inestable, decisión del usuario del 2026-11-29 («tu recomendación»)**, pedido del 2026-11-28 en la spec `Truss2DCorot` (Diálogo). Se evalúa la inercia de la tangente reducida aceptada ($\mathbf T^\top\mathbf K_T\mathbf T$ en el iterado convergido, antes de confirmar el paso) en **todo análisis estático no lineal cuya tangente sea simétrica y consistente**, no sólo en modelos con elementos corrotacionales: el criterio depende de la tangente, no del tipo de elemento (una barra con daño 1D y desplazamiento impuesto que salta un *snap-back* tiene un autovalor negativo, *calculado* por el teórico). Criterio: definida positiva ⇒ estable; ≥ 1 negativo ⇒ inestable; pivote casi nulo ⇒ crítico, no decide. Sin tangente simétrica y consistente (daño Rankine o Mazars, IMPL-EX, contacto con fricción) el conteo no se evalúa y el registro lo dice una vez. Implementación pendiente (ADR 0045; revisiones en `informes/teorico/` e `informes/arquitecto/`, 2026-11-29).
- **2026-11-29** · **Banda de pivote «crítico o indeterminado», decisión del usuario del 2026-11-29 («la 1»)**: si algún pivote de la factorización usada para el conteo cumple |pivote|/√(|K_rr|·|K_cc|) < `SUSPECT_PIVOT_RTOL` = 1e-8 (el filtro de mecanismos del ADR 0019), Solidum no da conteo y dice que el equilibrio está en un punto crítico (carga de pandeo o punto límite) o que la tangente es singular, y que su estabilidad no se puede decidir; con longitud de arco, en la línea del paso («indeterminado»). Datos: conteos erróneos sólo con pivotes ≤ 5e-17 de la escala (35 de 1 313 matrices banda indefinidas, *calculado* por el teórico); pivote de un mecanismo real hasta 2.4e-11 con 264 000 grados de libertad (*medido*, ADR 0019); modelos bien planteados de la suite ≥ 3.5e-8; equilibrios inestables de las pruebas 8e-4 a 1.3e-3 (*medido* por el arquitecto). Además, el conteo exige el control de error hacia atrás de la factorización (arquitecto).
- **2026-11-29** · **Textos de los avisos de estabilidad y rango, aprobados por el usuario el 2026-11-29 («los apruebo así»)**. Cada aviso sale cuando aparece o cambia, no en cada paso, y al final hay un resumen. (1) Control de carga o de desplazamiento: «el equilibrio aceptado es inestable (K_T tiene N autovalor(es) negativo(s)). Causas posibles: una bifurcación rebasada (p. ej. una columna perfecta más allá de su carga de pandeo: introduzca una imperfección), un snap-back saltado con desplazamiento impuesto (use longitud de arco) o un ablandamiento que no localizó». (2) Longitud de arco, bifurcación: «el número de autovalores negativos de K_T pasó de a a b sin que λ cambiara de sentido: la trayectoria cruzó un punto de bifurcación y la rama seguida puede no ser la física. Una imperfección permite seguir la rama postcrítica». (3) Longitud de arco, ≥ 2: «K_T tiene N autovalores negativos: la trayectoria pasó por más de un punto crítico y es probable que siga una rama sin significado físico». (4) Rango: «n elementos pasan del rango de pequeñas deformaciones (umbral x %): máximo y % en el elemento e (clase, medida). Sus resultados ya no son fiables; el umbral se cambia con …». (5) Malla del marco: «en n elementos Frame2DEulerCorot el giro de las secciones respecto de la cuerda es grande (máximo …°; límite …° con el umbral de x %): refine la malla». (6) Sin evaluación, `INFO`, una vez al empezar: «la estabilidad del equilibrio no se evalúa: la tangente de <clase> no es simétrica (…) / es secante (IMPL-EX)». (7) Resumen final, `INFO`: pasos con equilibrio inestable y su intervalo de λ; primer paso fuera de rango, máximo y elemento. (8) Pivote casi nulo (decisión anterior): «un autovalor de K_T es prácticamente nulo; el equilibrio está en un punto crítico (carga de pandeo o punto límite) o la tangente es singular, y su estabilidad no se puede decidir».
- **2026-11-29** · **«Indeterminado» en dos etapas, decisión del usuario del 2026-11-29 («tu recomendación»)**, que corrige la de la banda de pivote de esta misma fecha con las mediciones de la verificación teórica (`informes/teorico/verificacion_teorica_2026-11-29_aviso_estabilidad.md`, hallazgo 1). Con el 1e-8 como veredicto salían «indeterminados» falsos en modelos estables con el conteo correcto: vigas con mallas finas (el cociente pivote/diagonal de una viga es ≈ 2/n³: mide la malla, no la cercanía a la carga crítica; desde unos 600 elementos por tramo), Pardiso en milímetros (ya con 32 elementos; su `pardiso_getdiag` no es invariante ante el escalado) y contrastes de rigidez en serie de 1e8 (arquitecto); y el falso «indeterminado» ocultaba el aviso de inestable (columna a 1.5·P_cr). Ahora, como la red de seguridad de mecanismos del ADR 0019: **el 1e-8 es sólo un filtro**; si salta, se calcula con la misma factorización el autovalor más cercano a cero de la tangente escalada por su diagonal, $\tilde{\mathbf K} = \mathbf D^{-1/2}\mathbf K\mathbf D^{-1/2}$ (no depende de las unidades), y el paso es «indeterminado» sólo si $|\mu| \le n\,\varepsilon$ ($n$ incógnitas, $\varepsilon$ = 2.2e-16): su signo es redondeo. Si no, vale el conteo. *Medido*: viga de 1 024 elementos, μ = 2.6e-12 frente a n·ε = 6.8e-13 (conteo 0, correcto); mecanismo de la Pratt en U = 0, μ = 3e-17 («indeterminado»); costo de la segunda etapa 3–32 ms, sólo en los pasos en que salta el filtro (`informes/prototipos_2026-11-29/aviso_estabilidad/implementacion/p6_confirmacion.py`). Consecuencia: cerca de una carga crítica (0.9999·P_cr) Solidum da el conteo, porque su signo es fiable; «indeterminado» queda para el signo que no se puede decidir, como dice el texto (8) aprobado.
- **2026-11-29** · **Textos de «no se pudo saber», aprobados por el usuario el 2026-11-29 («lo apruebo así»)**, pedidos por la revisión del diff del arquitecto (`informes/arquitecto/revision_diff_aviso_estabilidad_2026-11-29.md`, hallazgo 1: el registro no debe afirmar lo que no calculó). (9) Factorización que no supera el control, una vez por análisis: «no se pudo comprobar el número de autovalores negativos de K_T (<motivo>); el paso queda sin evaluar». (10) Memoria insuficiente para la factorización de la inercia: «La estabilidad del equilibrio deja de evaluarse: <motivo>. El análisis sigue.» (11) En la línea INFO del paso del arco sin conteo: «autovalores negativos de K_T: no comprobado» o «sin evaluar». (12) En el resumen final, sólo los pasos con conteo determinado se llaman estables o inestables: «equilibrio estable en S de N pasos aceptados; M paso(s) sin evaluar» (y «K paso(s) indeterminado(s)»).
- **2026-11-29** · **Umbral de la segunda etapa del «indeterminado», decisión del usuario del 2026-11-29 («ok la 1»)**, que sustituye el n·ε de la entrada «Indeterminado en dos etapas» de esta misma fecha, tras la segunda verificación teórica (`informes/teorico/verificacion_teorica_2026-11-29_dos_etapas_y_cota_fibra.md`). El paso es «indeterminado» si $|\mu| \le 10\,\rho$, con $\rho = \lVert\tilde{\mathbf K}\mathbf x - \mu\mathbf x\rVert$ el residuo del par propio calculado con la $\tilde{\mathbf K}$ verdadera: la perturbación real de la factorización en esa dirección ($\tilde{\mathbf K}$ tiene un autovalor a distancia ≤ ρ de μ); el 10 es el margen de seguridad (`STABILITY_RESIDUAL_FACTOR`). Razón: n·ε crece con el modelo mientras μ baja con la malla, y el «indeterminado» falso volvía en vigas de más de unos 1 330 elementos por tramo (μ ≈ 2.84·(1 − P/P_cr)/(0.7·n_el⁴)) y en cuerpos rígidos sobre apoyos blandos de más de unas 5 000 incógnitas; además n·ε se quedaba corto cuando la eliminación pierde precisión (un conteo falso entre 1 120 matrices adversarias). *Medido* por el teórico en su réplica: con el residuo, vigas de 1 536 a 4 096 elementos y cadenas de 10⁴ a 10⁵ incógnitas dan su conteo (ρ ≈ 3e-16), el mecanismo sigue «indeterminado» y ningún conteo falso. Cuesta un producto matriz-vector. **Corrección** de la entrada anterior: «cerca de una carga crítica (0.9999·P_cr) Solidum da el conteo» no vale en general; la zona «indeterminada» alrededor de la carga crítica crece con la malla (con n·ε, |1 − P/P_cr| ≲ 1.64e-16·n_el⁵: 5.8e-3 con 512 elementos). Con el residuo se estrecha, pero existe: es donde el signo del autovalor no se distingue del redondeo.
