# NewtonHHTSolver — Análisis dinámico transitorio no lineal por HHT-α + Newton

> Variante de [`NewtonNewmarkSolver`](NewtonNewmarkSolver.md) según la regla
> de variantes (Reglas.md §4). Aplica el esquema temporal HHT-α (Hilber-
> Hughes-Taylor 1977) al residuo dinámico no lineal: amortiguamiento numérico
> controlado en altas frecuencias dentro del bucle Newton de cada paso.
>
> Reusa todas las decisiones arquitecturales del ADR 0009 (esquema temporal,
> contrato `PIPELINE_KIND`, telemetría tipada, line search opt-in) y de
> [`HHTSolver`](HHTSolver.md) (formulación temporal, autoderivación de β/γ).
> **Sin ADR nuevo**. Documenta solo lo que cambia respecto a los dos padres.

---

## Qué cambia respecto a `NewtonNewmarkSolver`

`NewtonNewmarkSolver` integra `M·ü + C·u̇ + F_int(u) = F(t)` con Newmark-β
clásico (β=1/4, γ=1/2 default, sin amortiguamiento numérico). Cada paso
abre un bucle Newton porque `F_int(u)` es no lineal en `u` (plasticidad,
daño, corotacional).

`NewtonHHTSolver` reemplaza el residuo Newmark por el residuo HHT-α: las
**fuerzas internas, viscosas y externas** se evalúan en un instante
intermedio `t_{n+1-α}` mientras la **fuerza inercial** se mantiene en
`t_{n+1}`. El bucle Newton se ejecuta sobre este residuo modificado.

### Residuo dinámico HHT-α no lineal

$$\mathbf R(\ddot{\mathbf u}_{n+1}) \;=\; (1+\alpha)\,\mathbf F_{n+1} - \alpha\,\mathbf F_n
   - \big[(1+\alpha)\,\mathbf F_{\text{int}}(\mathbf u_{n+1}) - \alpha\,\mathbf F_{\text{int}}(\mathbf u_n)\big]
   - \big[(1+\alpha)\,\mathbf C\,\dot{\mathbf u}_{n+1} - \alpha\,\mathbf C\,\dot{\mathbf u}_n\big]
   - \mathbf M\,\ddot{\mathbf u}_{n+1}$$

El término no lineal $\mathbf F_{\text{int}}(\mathbf u_{n+1})$ depende del
estado actualizado por los correctores Newmark, así que el residuo es
implícito en $\ddot{\mathbf u}_{n+1}$ y requiere Newton.

### Jacobiano efectivo

$$\mathbf J \;=\; \mathbf M + (1+\alpha)\,\gamma\,\Delta t\,\mathbf C
                            + (1+\alpha)\,\beta\,\Delta t^2\,\mathbf K_t$$

donde $\mathbf K_t = \partial\mathbf F_{\text{int}}/\partial\mathbf u$ es
la tangente material/geométrica reensamblada en cada iteración Newton.

### Parámetros heredados de `HHTSolver`

- Rango admisible $\alpha \in [-1/3, 0]$. Valores fuera lanzan `ValueError`.
- $\beta$ y $\gamma$ auto-derivados desde $\alpha$:

$$\beta = \frac{(1-\alpha)^2}{4}, \qquad \gamma = \frac{1-2\alpha}{2}$$

- Override explícito de $\beta$/$\gamma$ permitido pero genera `RuntimeWarning`
  (combinaciones distintas pueden romper estabilidad incondicional u orden 2).
- Radio espectral en alta frecuencia: $\rho_\infty = (1+\alpha)/(1-\alpha)$.
  Disipación selectiva en modos con $\omega\Delta t > \pi$.

### Comportamiento que NO cambia

Todo lo heredado de `NewtonNewmarkSolver`:

- Convergencia dual fuerza + desplazamiento (ADR 0007) con autocalibración.
- Line search GLL opt-in (ADR 0011, default `False`).
- Diagnóstico tipado de divergencia (`SolverDivergedError` y subclases).
- Rayleigh con $\mathbf K_0$ constante (matriz de rigidez inicial).
- Commit/rollback del estado material por paso.
- Detección de oscilación por ventana móvil.
- Despacho algebraico ADR 0003 con fallback Cholesky→LU.
- Lumping de masa (consistent / lumped) ADR 0009 fase 2.

### Recuperación de `NewtonNewmark` con $\alpha = 0$

Con $\alpha = 0$: $\beta = 1/4$, $\gamma = 1/2$, el residuo HHT colapsa al
de Newmark estándar. Verificado en tests:
`tests/test_hht.py::TestNewtonHHT::test_alpha_zero_recovers_NewtonNewmark`.

### Recuperación de `HHTSolver` con materiales lineales

Con materiales lineales ($\mathbf F_{\text{int}}(\mathbf u) = \mathbf K\,\mathbf u$),
el residuo de Newton se anula en una iteración y el solver reproduce
exactamente `HHTSolver`. Tangente constante = rigidez secante. Verificado:
`tests/test_hht.py::TestNewtonHHT::test_linear_material_recovers_HHT_lineal`.

---

## Contrato de implementación

```yaml
name: NewtonHHTSolver
kind: solver
status: validated

extends: NewtonNewmarkSolver       # variante por Reglas §4
also_references: HHTSolver         # formulación temporal heredada

interface:
  yaml_type: newton_hht
  output: TransientResult
  pipeline_kind: transient

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - hughes: "cap. 9 (método α de Hilber-Hughes-Taylor)"
    - de_borst_crisfield: "§5.4 (integración implícita en dinámica no lineal)"
  general_codes:
    - abaqus: "*DYNAMIC no lineal (HHT-α + Newton)"
    - opensees: "integrator HHT + algorithm Newton"

parameters:
  # Solo se listan los parámetros propios o con default distinto al padre.
  # Resto heredados de NewtonNewmarkSolver.
  - { name: alpha, type: float, required: false, default: -0.05,
      desc: "Parámetro HHT-α ∈ [-1/3, 0]. α=0 recupera NewtonNewmark; α=-1/3 disipación máxima preservando orden 2" }
  - { name: beta,  type: float, domain: nonnegative, required: false, default: null,
      desc: "Override del β autoderivado (no recomendado — emite RuntimeWarning)" }
  - { name: gamma, type: float, required: false, default: null,
      desc: "Override del γ autoderivado (no recomendado — emite RuntimeWarning); γ ≥ 1/2 (D6, ADR 0049)" }
  # heredados de NewtonNewmarkSolver:
  #   t_end, dt, convergence, max_iter, freeze_tangent_after_iter,
  #   line_search, rayleigh, u0, u0_dot, F_func, linear_algebra, lumping,
  #   max_subdivisions (paso adaptativo, 2026-11-09)

requirements:
  - "Modelo dinámico con no-linealidad de material o geometría"
  - "M con density > 0 en todos los materiales activos (ADR 0008)"
  - "Δt razonable (incondicionalmente estable para sistemas lineales, no garantizado para fuertes no-linealidades)"

conventions:
  units: "heredadas del modelo (ADR 0008)"
  stability: "incondicionalmente estable en problemas lineales para α ∈ [-1/3, 0]; condicionalmente para no lineales severos"
  disipacion: "ρ_∞ = (1+α)/(1-α); selectiva en alta frecuencia"

out_of_scope:
  - "α fuera de [-1/3, 0] (pierde estabilidad u orden 2)"
  - "Generalized-α / Bossak (variantes con disipación distinta) — diferidos"
  - "Análisis estático ⇒ usar NonlinearSolver"

acceptance:
  verification:
    - name: alpha_cero_recupera_newton_newmark
      setup: "mismo problema con NewtonNewmarkSolver y NewtonHHTSolver(α=0)"
      expect: "respuesta idéntica paso a paso"
      tol_rel: 1.0e-12

    - name: material_lineal_recupera_hht
      setup: "mismo problema con HHTSolver y NewtonHHTSolver, ambos α=−0.1"
      expect: "respuesta idéntica; Newton converge en 1 iteración por paso"
      tol_rel: 1.0e-12

    - name: disipacion_modo_alta_frecuencia
      setup: "respuesta libre con modos altos espurios excitados; α=−0.1"
      expect: "amplitud de modos espurios decae ~ρ_∞ por periodo"
      tol_rel: 0.05

    - name: respuesta_plastica_dinamica
      setup: "barra Truss2D con Elastoplastic1D, carga dinámica que cruza el yield"
      expect: "estado plástico converged paso a paso; histéresis dinámica coherente"
      tol_rel: 1.0e-3

    - name: rechazo_alpha_fuera_de_rango
      setup: "NewtonHHTSolver(alpha=-0.5) o (alpha=0.1)"
      expect: "ValueError con mensaje claro"

    - name: warning_override_beta_gamma
      setup: "NewtonHHTSolver(alpha=-0.1, beta=0.3)"
      expect: "RuntimeWarning emitido al construir"

  specific:
    - name: tangente_singular_dispara_excepcion_tipada
      setup: "modelo con material que produce K_t singular en algún paso"
      expect: "raise SingularTangentError con métricas estructuradas"

references:
  - "Hilber H.M., Hughes T.J.R., Taylor R.L. (1977). Improved numerical dissipation for time integration algorithms in structural dynamics. Earthquake Eng. Struct. Dyn. 5, 283-292."
  - "Hughes T.J.R. (2000). The Finite Element Method. Dover. §9.3."
  - "Newmark N.M. (1959). A method of computation for structural dynamics. ASCE 85(EM3), 67-94."
  - "ADR 0009 (fase 4: HHT-α — formulación temporal en residuo no lineal)."
  - "ADR 0011 (excepciones tipadas, line search opt-in)."
  - "Spec padre: HHTSolver.md (formulación temporal lineal)."
  - "Spec padre: NewtonNewmarkSolver.md (Newton dentro de Newmark no lineal)."
```

---

## Implementación

- **Archivo**: [solidum/math/solvers/newmark.py](../../solidum/math/solvers/newmark.py) (clase `NewtonHHTSolver`).
- **Clase**: hereda de `NewtonNewmarkSolver`; añade el atributo `self.alpha` y reemplaza el cómputo del residuo y del jacobiano en `solve()`.
- **Auto-derivación** de β y γ vía `_hht_autoderive_beta_gamma(alpha)` (función helper compartida con `HHTSolver`).
- **Validación temprana** en `__init__`: `alpha ∈ [-1/3, 0]`, warning si override de β/γ.
- **Entrypoint público**: `solidum.run_transient(model, solver="newton_hht", ...)` (despacho por `PIPELINE_KIND = "transient"`).
- **Tests**:
  - [tests/test_hht.py](../../tests/test_hht.py) (clase `TestNewtonHHT`) — incluye recuperación de `NewtonNewmark` con α=0, recuperación de `HHTSolver` con materiales lineales, respuesta plástica dinámica.

---

## Diálogo

- **2026-05-19** · Spec corta tipo extensión creada para cerrar el hueco H-5.3 (variante de `HHTSolver`/`NewtonNewmarkSolver` por Reglas §4). Sin ADR nuevo: reúsa ADR 0009 (formulación temporal HHT) y ADR 0011 (Newton + diagnóstico). El comportamiento no se modifica.
- **2026-09-22** · Auditoría global: misma reestructuración que `NewtonNewmarkSolver` (un ensamblaje por iteración, `g` antes de ensamblar, MPC vía `T`, `prepare_all_steps`); el line search opcional evalúa ahora el residuo HHT-α propio, no el de Newmark.
- **2026-09-22** · `record_internal_forces=True` (deuda #15): registra `elem.internal_forces(u_k)` en cada paso con el estado interno de ese paso (`TransientResult.element_forces_history`; `internal_forces_history(domain)` lo devuelve). Opt-in por coste; sin él, reconstrucción lazy con el estado final y aviso. Verificado contra análisis truncados en `t_k` con plasticidad (`tests/test_transient_forces_history.py`). Además `assemble_system` ya no deja el estado trial evaluado en `u = 0` (deuda #18).
- **2026-09-22** · ADR 0015: el bucle de Newton pasa al corrector compartido `NewtonCorrector`; este solver aporta su problema por paso (`_DynamicNewtonProblem` con residuo HHT-α y factor `1+α` en el jacobiano; `F_int_n` se toma del estado del ensamblaje convergido) y conserva su control de paso. Sin cambio de formulación ni de resultados (suite completa sin tocar ningún valor esperado).
- **2026-09-23** · Revisión documental: las referencias a `tests/test_dynamic_nonlinear_hht.py` y a sus dos tests apuntaban a nombres que ya no existen; la cobertura vive en `tests/test_hht.py::TestNewtonHHT` (`test_alpha_zero_recovers_NewtonNewmark`, `test_linear_material_recovers_HHT_lineal`, `test_plastic_oscillator_converges_with_alpha_negative`).
- **2026-09-30** · Auditoría de las MPC (ADR 0004): oráculo del nodo fundido añadido a la cobertura (`tests/test_mpc_dynamic.py`) y aviso de log, como en `NewtonNewmarkSolver`, cuando `u0` o `u0_dot` incumplen una MPC con maestros (el esclavo se reconstruye como `T·u0[libres] + g`). Sin cambio de física.
- **2026-11-09** · Revisión de generalidad (ADR 0025, §6): el solver deja `termination` (`"t_end"` o `"diverged"`), `completed`, `steps_done`, `t_final` y `U_final`, también tras una excepción, y `TransientResult.termination`. Si el Newton de un paso no converge, registra una línea `ERROR` y lanza la `SolverDivergedError` tipada (ADR 0011) con el historial hasta el último paso convergido en `partial_result`; antes se perdía. Un grado de libertad libre sin masa da `MasslessDofsError` que lo nombra (`initial_acceleration`, deuda #34). Con `record_internal_forces=True`, el historial de fuerzas internas descuenta las cargas equivalentes que lleva `F(t)` (ADR 0027). Sin cambio de resultados numéricos; pruebas en `tests/test_transient_termination.py` y `tests/test_load_vector.py`.
- **2026-11-09** · **Continuación** ([ADR 0029](../adr/0029-continuidad-de-los-analisis-en-el-tiempo.md)): `continue_from(previous)` / `previous=` parte de un estático (en reposo, con su carga constante y sus cargas equivalentes; aviso si no está en equilibrio) o de un transitorio (estado final e instante final, tiempo absoluto, aceleración heredada). Test: `tests/test_transient_continuation.py` (parar y continuar es igual que no parar, también con plasticidad). Sin cambio de resultados sin `previous`.
- **2026-11-09** · Progreso paso a paso: `step_callback(step, U, t)` tras cada paso convergido (`run_transient`/`run_thermal_transient(..., step_callback=)`, también desde `run_yaml` y en las etapas), en `TransientTrace.converged`, común a los integradores. Sin cambio de física. Test: `tests/test_transient_progress.py`.
- **2026-11-09** · Grados de libertad sin masa (deuda #34, decisión del usuario; ADR 0024 §6 bis): la aceleración inicial se toma consistente, $\ddot{\mathbf u}_m = \mathbf M_{mm}^{-1}\mathbf r_m$ y $\ddot{\mathbf u}_0 = -\mathbf K_{00}^{-1}\mathbf K_{0m}\ddot{\mathbf u}_m$ (con la tangente en $\mathbf u_0$ en las variantes de Newton), en vez de detenerse con `MasslessDofsError`. Criterio: el edificio de cortante de tres pisos (18 de 21 grados de libertad sin masa) con carga desde $t = 0$ coincide con el problema 3×3 condensado integrado con el mismo esquema a 1e-9, sin y con Rayleigh, y las aceleraciones de los grados de libertad sin masa son las consistentes. Test: `tests/test_transient_massless_dofs.py`.
- **2026-11-09** · Reacciones de los apoyos ([ADR 0030](../adr/0030-reacciones-en-los-analisis-dinamicos.md), decisión del usuario): `R_history` = $\mathbf F_\text{int} + \mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} - \mathbf F$ en los apoyos en cada instante, con la parte $\mathbf C\dot{\mathbf u}$ en `R_damping_history`; `total_reaction("ux")` es el cortante basal (`damping=False`, sin Rayleigh). Test: `tests/test_dynamic_reactions.py`.
- **2026-11-09** · Paso adaptativo (decisión del usuario; los términos α·X_n son los del inicio de cada subpaso): si el Newton de un paso no converge, el paso se repite desde el último estado convergido en dos mitades, hasta `max_subdivisions` niveles (6 por omisión, Δt/64), y después se vuelve a Δt. El historial queda en la malla del usuario (los subpasos son internos; la carga se evalúa en sus instantes); cada subdivisión se avisa y `n_subdivisions` las cuenta. Si ni con el mínimo converge, el resultado parcial termina en el último subpaso convergido, el estado de los elementos, para continuarlo de forma coherente (ADR 0029). `0` desactiva la subdivisión. Medido: la columna con plasticidad en fibras bajo un pulso de 350 kN, que con Δt = 2 ms se detenía en t = 0.082 s, termina con 21 subdivisiones y su máximo difiere 0.2 % del de Δt = 1 ms uniforme. Test: `tests/test_adaptive_substepping.py`.
