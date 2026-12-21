# NewtonNewmarkSolver — Análisis dinámico transitorio no lineal (Newmark-β + Newton)

> Variante de [`NewmarkSolver`](NewmarkSolver.md) según la regla de variantes
> (Reglas.md §4). Documenta **solo lo que cambia** respecto al padre. Implementa
> la **fase 4 del ADR 0009**; reusa todas las decisiones arquitecturales del
> ADR padre — sin ADR nuevo.

---

## Qué cambia respecto a `NewmarkSolver`

`NewmarkSolver` integra `M·ü + C·u̇ + K·u = F(t)` asumiendo **K constante**:
factoriza `A_eff = M + γΔt·C + βΔt²·K` una vez y cada paso temporal es una
resolución triangular barata.

`NewtonNewmarkSolver` resuelve el mismo problema cuando **la rigidez no es
constante**: hay materiales con historia (plasticidad, daño) o no linealidad
geométrica. En cada paso temporal se introduce un bucle de **Newton-Raphson**
sobre el residuo dinámico, hasta cumplir el criterio de convergencia.

### Residuo dinámico en cada paso

En el instante $t_{n+1}$ las incógnitas son $(\mathbf u_{n+1}, \dot{\mathbf u}_{n+1}, \ddot{\mathbf u}_{n+1})$
ligadas por los correctores Newmark:

$$\mathbf u_{n+1} = \tilde{\mathbf u}_{n+1} + \beta\Delta t^2\,\ddot{\mathbf u}_{n+1}, \qquad
  \dot{\mathbf u}_{n+1} = \tilde{\dot{\mathbf u}}_{n+1} + \gamma\Delta t\,\ddot{\mathbf u}_{n+1}$$

(con predictores idénticos a la fase 3). El residuo dinámico es:

$$\mathbf R(\ddot{\mathbf u}_{n+1}) \;=\; \mathbf F_\text{ext}(t_{n+1}) \;-\; \mathbf F_\text{int}(\mathbf u_{n+1}) \;-\; \mathbf C\,\dot{\mathbf u}_{n+1} \;-\; \mathbf M\,\ddot{\mathbf u}_{n+1} \;-\; \mathbf F_\text{dir}$$

donde $\mathbf F_\text{int}(\mathbf u)$ es el vector de fuerzas internas no lineales
(plástico, dañado, etc.) que el `Assembler.assemble_non_linear_system` ya
calcula para los solvers estáticos (ADR 0003 + ADR 0006 + ADR 0008).

### Jacobiano dinámico tangente

Derivando $\mathbf R$ respecto a $\ddot{\mathbf u}_{n+1}$ usando los correctores:

$$\mathbf J \;=\; -\frac{\partial \mathbf R}{\partial \ddot{\mathbf u}_{n+1}} \;=\; \mathbf M \;+\; \gamma\Delta t\,\mathbf C \;+\; \beta\Delta t^2\,\mathbf K_\text{t}$$

donde $\mathbf K_\text{t} = \partial \mathbf F_\text{int}/\partial \mathbf u$ es la
rigidez tangente del estado corriente. La iteración es:

$$\mathbf J\,\delta \ddot{\mathbf u} = \mathbf R, \qquad \ddot{\mathbf u}_{n+1}^{(k+1)} = \ddot{\mathbf u}_{n+1}^{(k)} + \delta \ddot{\mathbf u}$$

Los desplazamientos y velocidades se actualizan con los mismos correctores
Newmark tras cada update de $\ddot{\mathbf u}_{n+1}$.

### Amortiguamiento Rayleigh — heredado, constante en el tiempo

$\mathbf C = \alpha\,\mathbf M + \beta_R\,\mathbf K_0$ con $\mathbf K_0$ la
rigidez **elástica de referencia** (la primera ensamblada en $t = 0$, $\mathbf u = 0$).
No se actualiza con la plasticidad: el Rayleigh es modelo aproximado de
amortiguamiento estructural, no consecuencia de la cinemática elastoplástica.
Mantenerlo constante evita un acoplamiento ad-hoc que ningún código de
referencia (Abaqus, ANSYS, OpenSees) realiza por defecto.

### Reducción y commit de estado

- **Reducción por Dirichlet** heredada de la fase 3 (ADR 0004): mismo operador $\mathbf T$ y $\mathbf g$ constantes; el residuo y el jacobiano se proyectan a DOFs libres antes de cada solve.
- **Commit de variables internas**: al converger el paso, se llama `assembler.commit_all_states()` — los estados $(\boldsymbol\varepsilon^p, \alpha, \kappa, d, \ldots)$ pasan de *trial* a *committed*. Mismo patrón que `NonlinearSolver` y `ArcLengthSolver`. Si el paso no converge, los estados trial se descartan (no se llama commit) y se reporta error.

### Convergencia (ADR 0007)

Criterio dual fuerza + desplazamiento, calibrado al primer paso temporal con
la escala del ensamblaje inicial:

- $\|\mathbf T^\top\mathbf R\|/(\text{atol} + \text{rtol}\,\|\mathbf F\| + c_r\,\varepsilon_m\,\|\,|\mathbf T|^\top(|\mathbf K||\mathbf u| + |\mathbf C||\dot{\mathbf u}| + |\mathbf M||\ddot{\mathbf u}|)\|)\,\leq 1$
- $\|\delta \mathbf u\|/(\text{atol} + \text{rtol}\,\|\mathbf u\|)\,\leq 1$

Idéntico al `NonlinearSolver` estático, con el piso de redondeo de los tres términos del residuo dinámico $\mathbf F - \mathbf F_{\text{int}} - \mathbf C\dot{\mathbf u} - \mathbf M\ddot{\mathbf u}$ (enmienda del ADR 0007, 2026-11-27), anclado al intento como en el estático (segunda enmienda: el predictor se evalúa sin tope y el ancla la fija la primera corrección). En HHT-α los pesos del paso $n$ y del $n+1$ suman 1 para $\alpha\in[-1/3, 0]$, así que basta la suma sin pesos en $n+1$ (verificación teórica del 2026-11-27). La calibración se hace una vez al
inicio del análisis; las tolerancias son adimensionales (invariantes bajo
cambio de unidades) gracias a la calibración con `force_scale`/`disp_scale`.

### Factorización por iteración

A diferencia de `NewmarkSolver` (que factoriza $\mathbf J$ una sola vez al
inicio), aquí $\mathbf K_\text{t}$ cambia con cada iteración, así que $\mathbf J$
debe re-factorizarse. Se mantiene el patrón de **Newton modificado opcional**
(ADR 0003 fase 2): si `freeze_tangent_after_iter` es `int`, se factoriza fresco
las primeras N iteraciones del paso y se reusa la factorización en las
siguientes. `None` ⇒ Newton estándar (re-factoriza cada iteración).

### Recuperación del comportamiento lineal

Si todos los materiales del modelo son lineales, $\mathbf K_\text{t} \equiv \mathbf K_0$
constante y el residuo se anula en una iteración de Newton (Δx exacto en el
primer solve). Por tanto **`NewtonNewmarkSolver` con materiales lineales
reproduce exactamente `NewmarkSolver`** (sin discretización extra ni error
adicional). Esto se valida en los acceptance.

---

## Contrato de implementación

```yaml
name: NewtonNewmarkSolver
kind: solver
status: validated
extends: NewmarkSolver       # variante según Reglas §4

interface:
  type_yaml: NewtonNewmarkSolver
  pipeline_kind: transient    # mismo que NewmarkSolver

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - hughes: "cap. 9 (familia de Newmark)"
    - de_borst_crisfield: "§5.4 (integración implícita en dinámica no lineal)"
  general_codes:
    - opensees: "integrator Newmark + algorithm Newton"
    - ansys: "transitorio no lineal (Newmark + Newton-Raphson)"

parameters_extra_to_NewmarkSolver:
  - { name: convergence,                type: ConvergenceCriterion, required: false, desc: "Política ADR 0007. Default: ConvergenceCriterion() con rtols de solidum.constants." }
  - { name: max_iter,                   type: int,                 required: false, default: 20, desc: "Máximo iteraciones Newton por paso temporal." }
  - { name: freeze_tangent_after_iter,  type: int or None,          required: false, default: null, desc: "Si int, Newton modificado: factoriza fresco las primeras N iter y reusa después (ADR 0003 fase 2)." }
  - { name: max_subdivisions,           type: int, domain: nonnegative, required: false, default: 6, desc: "Paso adaptativo: el paso cuyo Newton no converge se repite en dos mitades hasta este número de niveles (Δt/64 por omisión); historial en la malla del usuario; 0 lo desactiva (decisión del usuario 2026-11-09)." }

parameters_inherited:
  # Idénticos a NewmarkSolver: t_end, dt, beta, gamma, rayleigh, u0, u0_dot,
  # F_func, linear_algebra, lumping. Ver docs/specs/NewmarkSolver.md.

state_handling:
  commit: "assembler.commit_all_states() tras converger cada paso"
  rollback: "estado trial descartado si el paso no converge → RuntimeError"

acceptance:
  recovery_linear:
    - name: linear_material_matches_NewmarkSolver
      setup: "Mismo modelo y carga que un caso analítico de NewmarkSolver (oscilador 1 GDL, viga), pero con NewtonNewmarkSolver"
      expect: "u_history idéntico (rtol 1e-10) al de NewmarkSolver — convergencia en 1-2 iter por paso"

  nonlinear:
    - name: oscilador_1gdl_elastoplastico_libre
      setup: "1 nodo, Truss2D con Elastoplastic1D, masa concentrada, condición inicial u_0 más allá del yield, vibración libre (F=0)"
      expect: "u(t) refleja decaimiento por disipación plástica; α (deformación plástica acumulada) > 0 al final"

    - name: viga_voladizo_elastoplastica_pulso
      setup: "Frame2DEuler con varios elementos, masa distribuida, pulso de carga concentrada en el extremo libre"
      expect: "respuesta no lineal con redistribución plástica; converge en pocas iter por paso (max ≤6 típicamente)"

  convergence:
    - name: newton_converges_in_few_iter
      setup: "paso plástico activo en un benchmark"
      expect: "número de iteraciones Newton por paso ≤ max_iter; raramente excede 8 con tangente algorítmica consistente"

references:
  - "ADR 0009 §Fase 4 — Transitorio no lineal Newmark + Newton"
  - "Hughes T.J.R. (2000). The Finite Element Method, cap. 7-9 (Newmark, Newton dentro de paso temporal)"
  - "Crisfield M.A. (1991). Non-Linear Finite Element Analysis of Solids and Structures, vol. 2 cap. 24 (dinámica no lineal)"
  - "Spec padre: [docs/specs/NewmarkSolver.md](NewmarkSolver.md)"
```

---

## Implementación

- **Archivo**: [solidum/math/solvers/newmark.py](../../solidum/math/solvers/newmark.py) — junto al padre.
- **Clase**: `NewtonNewmarkSolver(NewmarkSolver)`, registrada con `@SolverRegistry.register`. Hereda `__init__` con kwargs adicionales `convergence`, `max_iter`, `freeze_tangent_after_iter`. Sobrescribe `solve()`.
- **Flujo de `solve()`**:
  1. Ensamblar $\mathbf M$, ensamblar sistema no lineal inicial para obtener $\mathbf K_0$ y $\mathbf F_\text{int,0}$.
  2. Calibrar amortiguamiento Rayleigh con $\mathbf K_0$ (constante en el tiempo).
  3. Reducir por Dirichlet (mismo $\mathbf T$, $\mathbf g$, $\mathbf F_\text{dir}$ que la fase 3).
  4. Aceleración inicial consistente: $\mathbf M\,\ddot{\mathbf u}_0 = \mathbf F_\text{ext}(0) - \mathbf F_\text{int}(\mathbf u_0) - \mathbf C\,\dot{\mathbf u}_0 - \mathbf F_\text{dir}$.
  5. Bucle temporal con Newton interno: predictor → iteración $(\mathbf R, \mathbf J = \mathbf M + \gamma\Delta t\,\mathbf C + \beta\Delta t^2\,\mathbf K_\text{t})$, factoriza/solve, actualiza correctores; converger; commit.
  6. Volcar historial; reportar éxito.
- **Refactor del padre**: la fase 3 (`NewmarkSolver`) sigue intacta. La subclase no extrae métodos del padre por ahora (el flujo no lineal es lo suficientemente distinto como para que la herencia sea estructural, no compartición de pasos internos). Cuando emergió la variante HHT-α (2026-05-18, `NewtonHHTSolver` como subclase de `NewtonNewmarkSolver`) la herencia estructural funcionó tal cual — los métodos `solve()` se sobrescriben íntegramente en cada subclase sin compartir pasos internos. Si en el futuro entran generalized-α u otras variantes y se observa que comparten *este* flujo no lineal específico, entonces se refactorizará al patrón con `_solve_step` virtual.
- **Despacho YAML**: `solver: type: NewtonNewmarkSolver` activado vía `SolverRegistry` y `run_yaml`. Como en `NewmarkSolver`, `PIPELINE_KIND = "transient"` declarativo: si futura regla disparo C reemplaza el `isinstance` en `entry.run_yaml`, no se rompe.
- **Tests**:
  - [tests/test_newmark_nonlinear.py](../../tests/test_newmark_nonlinear.py) nuevo: acceptance.
  - Cobertura de regresión de los tests de `NewmarkSolver` permanece intacta (la subclase no toca el padre).

---

## Diálogo

- **2026-05-14** · Spec creada como **variante** de `NewmarkSolver` aplicando la nueva regla §4 (registrada en el mismo commit que esta spec). Sin ADR nuevo: reusa las decisiones de ADR 0009 fase 4 (residuo, jacobiano, conmutar Newton dentro del paso). Sin entrada propia en el manual estructural — la subclase es invisible al usuario API (excepto por el `type` en YAML y los parámetros extra).
- **2026-05-14** · Decisión: **subclase** sobre `NewmarkSolver` en lugar de bandera `nonlinear=True` en la misma clase. Razones: (i) más explícito en el código y en el YAML (`type` distinto para análisis distinto); (ii) evita condicionales que ensucian el flujo lineal de la fase 3; (iii) deja sitio para variantes adicionales (HHT-α no lineal, generalized-α) por composición. El ADR 0009 fila "Fase 4" decía "`NewmarkSolver` (mismo, con `nonlinear=True`)" — interpretación textualista vs. arquitectural: la regla §4 nueva legitima la elección de subclase, y el patrón conserva el espíritu (mismo análisis, mismas decisiones, mismo entrypoint) sin la implementación literal.
- **2026-05-14** · Amortiguamiento Rayleigh queda fijado con $\mathbf K_0$ (rigidez elástica de referencia) y constante en el tiempo. Alternativa rechazada: Rayleigh con $\mathbf K_\text{t}$ corriente — no es la convención estándar y crea coupling artificial entre la disipación viscosa y la plástica. Documentado en sección "Amortiguamiento Rayleigh — heredado".
- **2026-09-22** · Auditoría global: un ensamblaje por iteración: la convergencia se evalúa al inicio de la iteración con (‖R(U_k)‖, ‖δU_{k−1}‖) y el estado trial que se comitea es el del propio ensamblaje en U_k (antes cada iteración ensamblaba dos veces para la misma secuencia de decisiones). `max_iter` es el número máximo de resoluciones por paso. `g` se impone en u₀ **antes** de ensamblar F_int(u₀) (la aceleración inicial era inconsistente con apoyos prescritos no nulos: ü₀ = 0 en vez de K(g₀ − u₀)/M). La incógnita reducida se reconstruye con `T` (`ü = T·ü_free`), así que las restricciones lineales con maestros funcionan (antes el esclavo quedaba congelado y el Newton divergía). `prepare_all_steps` por paso (hook ADR 0010 §5, antes ausente en dinámica). Masa reducida singular → `ValueError` accionable.
- **2026-09-22** · `record_internal_forces=True` (deuda #15): registra `elem.internal_forces(u_k)` en cada paso con el estado interno de ese paso (`TransientResult.element_forces_history`; `internal_forces_history(domain)` lo devuelve). Opt-in por coste; sin él, reconstrucción lazy con el estado final y aviso. Verificado contra análisis truncados en `t_k` con plasticidad (`tests/test_transient_forces_history.py`). Además `assemble_system` ya no deja el estado trial evaluado en `u = 0` (deuda #18).
- **2026-09-22** · ADR 0015: el bucle de Newton pasa al corrector compartido `NewtonCorrector`; este solver aporta su problema por paso (`_DynamicNewtonProblem`: iterado `(u, u̇, ü, ü_libre)`, residuo dinámico inyectado, jacobiano `M + γΔt·C + βΔt²·K_t`, norma `‖TᵀR‖`; retirado `_armijo_step_dynamic`) y conserva su control de paso. Sin cambio de formulación ni de resultados (suite completa sin tocar ningún valor esperado).
- **2026-09-30** · Auditoría de las MPC (ADR 0004): el oráculo del nodo fundido se añade a la cobertura (u, u̇, ü y N, V, M, esclavo a cada lado; `tests/test_mpc_dynamic.py`), junto con una MPC con término independiente `g ≠ 0` que da la misma historia que `NewmarkSolver`. Si `u0` o `u0_dot` incumplen una MPC con maestros, el solver lo avisa en el log: el valor del esclavo se descarta y se reconstruye como `T·u0[libres] + g`, lo que ya hacía. Sin cambio de física.
- **2026-11-09** · Revisión de generalidad (ADR 0025, §6): el solver deja `termination` (`"t_end"` o `"diverged"`), `completed`, `steps_done`, `t_final` y `U_final`, también tras una excepción, y `TransientResult.termination`. Si el Newton de un paso no converge, registra una línea `ERROR` y lanza la `SolverDivergedError` tipada (ADR 0011) con el historial hasta el último paso convergido en `partial_result`; antes se perdía. Un grado de libertad libre sin masa da `MasslessDofsError` que lo nombra (`initial_acceleration`, deuda #34). Con `record_internal_forces=True`, el historial de fuerzas internas descuenta las cargas equivalentes que lleva `F(t)` (ADR 0027). Sin cambio de resultados numéricos; pruebas en `tests/test_transient_termination.py` y `tests/test_load_vector.py`.
- **2026-11-09** · **Continuación** ([ADR 0029](../adr/0029-continuidad-de-los-analisis-en-el-tiempo.md)): `continue_from(previous)` / `previous=` parte de un estático (en reposo, con su carga constante y sus cargas equivalentes; aviso si no está en equilibrio) o de un transitorio (estado final e instante final, tiempo absoluto, aceleración heredada). Test: `tests/test_transient_continuation.py` (parar y continuar es igual que no parar, también con plasticidad). Sin cambio de resultados sin `previous`.
- **2026-11-09** · Progreso paso a paso: `step_callback(step, U, t)` tras cada paso convergido (`run_transient`/`run_thermal_transient(..., step_callback=)`, también desde `run_yaml` y en las etapas), en `TransientTrace.converged`, común a los integradores. Sin cambio de física. Test: `tests/test_transient_progress.py`.
- **2026-11-09** · Grados de libertad sin masa (deuda #34, decisión del usuario; ADR 0024 §6 bis): la aceleración inicial se toma consistente, $\ddot{\mathbf u}_m = \mathbf M_{mm}^{-1}\mathbf r_m$ y $\ddot{\mathbf u}_0 = -\mathbf K_{00}^{-1}\mathbf K_{0m}\ddot{\mathbf u}_m$ (con la tangente en $\mathbf u_0$ en las variantes de Newton), en vez de detenerse con `MasslessDofsError`. Criterio: el edificio de cortante de tres pisos (18 de 21 grados de libertad sin masa) con carga desde $t = 0$ coincide con el problema 3×3 condensado integrado con el mismo esquema a 1e-9, sin y con Rayleigh, y las aceleraciones de los grados de libertad sin masa son las consistentes. Test: `tests/test_transient_massless_dofs.py`.
- **2026-11-09** · Reacciones de los apoyos ([ADR 0030](../adr/0030-reacciones-en-los-analisis-dinamicos.md), decisión del usuario): `R_history` = $\mathbf F_\text{int} + \mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} - \mathbf F$ en los apoyos en cada instante, con la parte $\mathbf C\dot{\mathbf u}$ en `R_damping_history`; `total_reaction("ux")` es el cortante basal (`damping=False`, sin Rayleigh). Test: `tests/test_dynamic_reactions.py`.
- **2026-11-09** · Paso adaptativo (decisión del usuario): si el Newton de un paso no converge, el paso se repite desde el último estado convergido en dos mitades, hasta `max_subdivisions` niveles (6 por omisión, Δt/64), y después se vuelve a Δt. El historial queda en la malla del usuario (los subpasos son internos; la carga se evalúa en sus instantes); cada subdivisión se avisa y `n_subdivisions` las cuenta. Si ni con el mínimo converge, el resultado parcial termina en el último subpaso convergido, el estado de los elementos, para continuarlo de forma coherente (ADR 0029). `0` desactiva la subdivisión. Medido: la columna con plasticidad en fibras bajo un pulso de 350 kN, que con Δt = 2 ms se detenía en t = 0.082 s, termina con 21 subdivisiones y su máximo difiere 0.2 % del de Δt = 1 ms uniforme. Test: `tests/test_adaptive_substepping.py`.
