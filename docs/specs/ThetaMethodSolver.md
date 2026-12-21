# ThetaMethodSolver — integración temporal de primer orden (θ-method)

> Spec pre-redactada por la IA (2026-08-25). **El usuario revisa la física; el plumbing está resuelto.**
>
> Cuarto y último componente de la Etapa 8 — C1 núcleo mínimo. Resuelve el transitorio de conducción sobre [`Quad4Thermal`](Quad4Thermal.md) y [`Hex8Thermal`](Hex8Thermal.md).

---

## Especificación física

### 0. Descripción general y por qué es un solver nuevo

Integrador temporal para sistemas semidiscretos de **primer orden**:

$$\mathbf C\,\dot{\mathbf T} + \mathbf K\,\mathbf T = \mathbf F(t)$$

**No es una variante de `NewmarkSolver`.** La familia Newmark integra la ecuación de **segundo orden** $\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf K\mathbf u = \mathbf F$ mediante hipótesis sobre la aceleración dentro del paso. En conducción no existe segunda derivada temporal: no hay aceleración, no hay inercia, y las hipótesis de Newmark no tienen sobre qué aplicarse. Forzar Newmark con $\mathbf M = \mathbf 0$ degenera el esquema.

Es, por tanto, un solver de familia propia, no una subclase — y no le corresponde spec corta de extensión sino spec completa (`Reglas.md §4`).

El **régimen estacionario** no lo usa: $\mathbf K\mathbf T = \mathbf F$ lo resuelve el `LinearSolver` existente sin modificación.

### 1. Esquema θ

Se aproxima la ecuación en un punto intermedio del paso, ponderando el estado con el parámetro $\theta \in [0,1]$:

$$\mathbf C\,\frac{\mathbf T_{n+1} - \mathbf T_n}{\Delta t} + \mathbf K\left[\theta\,\mathbf T_{n+1} + (1-\theta)\,\mathbf T_n\right] = \theta\,\mathbf F_{n+1} + (1-\theta)\,\mathbf F_n$$

Reordenando, el sistema a resolver por paso:

$$\underbrace{\left(\mathbf C + \theta\,\Delta t\,\mathbf K\right)}_{\mathbf A}\,\mathbf T_{n+1} = \left[\mathbf C - (1-\theta)\,\Delta t\,\mathbf K\right]\mathbf T_n + \Delta t\left[\theta\,\mathbf F_{n+1} + (1-\theta)\,\mathbf F_n\right]$$

$\mathbf A$ es **simétrica y definida positiva** para todo $\theta \in [0, 1]$ (suma de $\mathbf C$ definida positiva y $\mathbf K$ semidefinida, **con o sin Dirichlet**: el modo de temperatura uniforme anula $\mathbf K$ pero no $\mathbf C$), luego el despachador algebraico (ADR 0003) elige Cholesky. Con $\Delta t$ constante, $\mathbf A$ **se factoriza una sola vez** y se reutiliza en todos los pasos.

### 2. Casos particulares de θ

| $\theta$ | Nombre | Orden | Estabilidad |
|---|---|---|---|
| $0$ | Euler explícito (forward) | 1 | **Condicional**: $\Delta t \le 2/\lambda_{\max}$ |
| $1/2$ | Crank-Nicolson | **2** | Incondicional (A-estable) |
| $2/3$ | Galerkin | 1 | Incondicional |
| $1$ | Euler implícito (backward) | 1 | Incondicional, **L-estable** |

Con $\theta \ge 1/2$ el esquema es **incondicionalmente estable**: ningún $\Delta t$ produce divergencia. Es la propiedad que distingue este solver del `CentralDifferenceSolver` mecánico, cuya estabilidad es siempre condicional (CFL).

### 3. Estabilidad no es lo mismo que ausencia de oscilaciones

Punto físico central de esta spec, y la razón de la elección de default.

Crank-Nicolson ($\theta = 1/2$) es de **segundo orden** y por tanto el más preciso de la tabla, pero **A-estable y no L-estable**: su factor de amplificación tiende a $-1$ para los modos de frecuencia alta, en lugar de a $0$. Consecuencia práctica: ante un **cambio brusco** —un escalón de temperatura impuesto en la frontera, típico en el arranque de un análisis— produce **oscilaciones amortiguadas lentamente** en los primeros pasos, con temperaturas que pueden salirse del rango de los datos.

Euler implícito ($\theta = 1$) es sólo de primer orden, pero **L-estable**: amortigua los modos altos por completo en un paso. Nunca oscila.

Esto es el mismo fenómeno físico que motivó el default `lumped` en la matriz de capacidad, atacado desde el otro lado: **el principio del máximo** de la ecuación de difusión dice que la solución exacta nunca excede los extremos de los datos iniciales y de frontera. Un esquema que lo viola no es simplemente impreciso — produce un resultado cualitativamente imposible.

**Por eso el default propuesto es $\theta = 1$** (Euler implícito), robusto ante el arranque típico. Crank-Nicolson queda disponible para quien busque precisión de segundo orden y sepa que su problema es suave. Se documenta el criterio para que la elección sea informada y no una preferencia oculta.

### 4. Condición inicial

El campo $\mathbf T_0$ debe declararse. Dos formas admitidas:

- **Uniforme**: un escalar, el caso más frecuente (cuerpo inicialmente a temperatura ambiente).
- **Por nodo**: vector completo, para arrancar de un estado no uniforme (p. ej. el resultado de un análisis estacionario previo).

A diferencia del mecánico, **no hay velocidad inicial**: la ecuación es de primer orden y $\mathbf T_0$ la determina por completo.

**Consistencia con Dirichlet**: si $\mathbf T_0$ contradice una temperatura impuesta en un nodo con Dirichlet, existe una discontinuidad en $t=0$. Es físicamente legítimo (un choque térmico es exactamente eso) pero es la situación que más excita las oscilaciones descritas en §3. El solver **avisa** cuando lo detecta, sin abortar: es modelización válida, no error. La comparación se hace sólo en los DOF con Dirichlet declarado y contra el valor prescrito en $t=0$ (el de `dirichlet_func(0)` si se da); los esclavos de las restricciones multipunto (MPC) no entran, porque su término independiente no es una temperatura impuesta.

### 5. Selección del paso de tiempo

El paso no se elige por estabilidad —con $\theta \ge 1/2$ no hay límite— sino por **precisión**. La escala física la da la difusividad $\alpha = k/(\rho c)$ [m²/s] del material y el tamaño característico de elemento $h$:

$$\Delta t_{\text{car}} \sim \frac{h^2}{\alpha}$$

Es el tiempo que tarda el frente térmico en atravesar un elemento. Un $\Delta t \gg \Delta t_{\text{car}}$ es estable pero no resuelve el transitorio: salta por encima de la física que se quiere ver.

El solver **no calcula ni impone** este valor —igual que el `CentralDifferenceSolver` no calcula el $\Delta t$ crítico—, pero sí lo **reporta como diagnóstico** al arrancar, para que el usuario contraste su elección. Es información, no restricción.

### 6. Sin amortiguamiento de Rayleigh

El amortiguamiento de Rayleigh $\mathbf C = \alpha\mathbf M + \beta\mathbf K$ del subsistema dinámico **no aplica**: es un modelo de disipación de la ecuación de segundo orden. En conducción la "disipación" es la propia conducción, ya contenida en $\mathbf K$. El parámetro no existe en este solver.

---

## Formulación numérica

### 7. Algoritmo

```
A = C + θ·Δt·K                     # una vez, si Δt constante
factor = factorize(A)              # Cholesky (A es SPD); reutilizada
B = C − (1−θ)·Δt·K                 # una vez

T = T_0
para cada paso n:
    rhs = B·T_n + Δt·[θ·F_{n+1} + (1−θ)·F_n]
    aplicar Dirichlet (eliminación, ADR 0004)
    T_{n+1} = factor.solve(rhs_reducido)
    almacenar según output_every
```

**Coste por paso**: una sustitución hacia adelante/atrás. La factorización es única mientras $\Delta t$ y las matrices no cambien — el problema es lineal y sin historia, así que $\mathbf K$ y $\mathbf C$ se ensamblan una sola vez.

### 8. Dirichlet dependiente del tiempo

Una temperatura impuesta puede variar en el tiempo, $\bar T(t)$ — es un caso de uso central (una superficie sometida a un ciclo térmico). La eliminación del ADR 0004 se aplica en cada paso con el valor correspondiente; el término de acoplamiento $\mathbf K_{fp}\bar{\mathbf T}_p$ se recalcula, la factorización de $\mathbf A_{ff}$ **no**.

**Con restricciones multipunto.** El modelo afín del ADR 0004 es $\mathbf T = \mathbf T_{op}\,\mathbf T_{\text{libre}} + \mathbf g$, y $\mathbf g$ reúne dos cosas distintas: el valor prescrito $\bar T_d(t)$ en cada DOF con Dirichlet declarado y, en cada esclavo $s$ de una MPC, el término independiente que resulta del cierre transitivo,

$$g_s(t) = g_{\text{mpc},s} + \sum_d \alpha_{sd}\,\bar T_d(t),$$

con $g_{\text{mpc},s}$ la parte propia de las MPC de su cadena y $\alpha_{sd}$ el peso con que el Dirichlet $d$ le llega a través de ella (un esclavo atado a un maestro con Dirichlet hereda su valor). `dirichlet_func(t)` da sólo los $\bar T_d(t)$; el solver lee sus entradas en los DOF con Dirichlet declarado y reconstruye las filas esclavas con la MPC (`ConstraintSet.build_g`). El conjunto de DOF prescritos lo fija el modelo: un valor no nulo en un DOF libre se rechaza. La condición inicial almacenada en $t=0$ usa $\mathbf g(0)$.

### 9. Resultado

Devuelve un `ThermalTransientResult` con `t_history`, `T_history`, `n_steps`, `converged` y `termination`. Si la integración diverge (θ < 1/2 fuera de su límite), lanza `TimeIntegrationInstabilityError` con el historial parcial en `partial_result` (ADR 0025, §6).

**Decisión de zona gris que se señala**: no se reutiliza `TransientResult`, cuyos campos `udot_history`, `uddot_history`, `alpha_rayleigh` y `beta_rayleigh` no tienen significado térmico. Rellenarlos con `None` o ceros produciría un objeto que miente sobre su contenido. Se sigue el criterio ya aplicado en el proyecto con `ModalResult`, `HarmonicResult` y `ResponseSpectrumResult`: un tipo de análisis con semántica propia tiene su dataclass propia.

### 10. Caveats numéricos

- **Sin Dirichlet (cuerpo aislado)**: en el estacionario $\mathbf K$ es singular por el modo de temperatura uniforme y el `LinearSolver` lo rechaza nombrando el campo `T` sin valor prescrito (red de seguridad, ADR 0019). En el transitorio el problema está bien planteado y se admite (desde el 2026-10-20): $\mathbf A = \mathbf C + \theta\Delta t\,\mathbf K$ es definida positiva por $\mathbf C$, el nivel de temperatura lo fijan $\mathbf T_0$ y el calor aportado, y la energía almacenada $\mathbf 1^\top\mathbf C\,\mathbf T$ crece exactamente lo que aportan las fuentes. Con $\Delta t$ muy grande el condicionamiento de $\mathbf A$ empeora como $\theta\Delta t\,\lambda_{\max}(\mathbf K)/\lambda_{\min}(\mathbf C)$, sin perder la definición positiva.
- **Oscilaciones con Crank-Nicolson ante escalón**: descrito en §3. No es un error del solver; se documenta y se cuantifica con test.
- **$\theta = 0$ (explícito)**: se admite por completitud pero requiere $\Delta t \le 2/\lambda_{\max}$, y con capacidad consistente $\lambda_{\max}$ es grande. Sin masa lumped es prácticamente inutilizable; se avisa.
- **Contraste alto de conductividad**: mal condicionamiento heredado del problema, no del esquema.

---

## Contrato de implementación

```yaml
name: ThetaMethodSolver
kind: solver
status: validated        # draft → implemented → validated

interface:
  pipeline_kind: thermal_transient
  field: temperature
  equation_order: 1      # primer orden en el tiempo (Newmark integra segundo)

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - hughes: "cap. 8 (familia trapezoidal generalizada)"
    - zienkiewicz_taylor: "vol. 1: aproximación discreta en el tiempo, esquemas de un paso de primer orden"
  general_codes:
    - code_aster: "THER_LINEAIRE con PARM_THETA"
    - ansys: "TINTP con THETA (transitorio térmico)"

parameters:
  - { name: theta, type: float, required: false, default: 1.0,
      desc: "Peso del esquema ∈ [0,1]. 1.0 Euler implícito (L-estable, default);
             0.5 Crank-Nicolson (2º orden, A-estable, puede oscilar ante escalón);
             2/3 Galerkin; 0.0 explícito (condicionalmente estable)" }
  - { name: dt, type: float, domain: positive, required: true,
      desc: "Paso de tiempo [s]. No limitado por estabilidad si θ ≥ 0.5, sí por
             precisión: contrastar con el Δt característico h²/α reportado" }
  - { name: n_steps, type: int, domain: positive, required: true, desc: "Número de pasos" }
  - { name: T_initial, type: float | array-like, required: true,
      desc: "Condición inicial. Escalar ⇒ campo uniforme; vector ⇒ valor por nodo" }
  - { name: lumping, type: str, required: false, default: "lumped",
      desc: "Forma de la matriz de capacidad. Default lumped por el mismo criterio
             físico que en los elementos térmicos (Quad4Thermal §5)" }
  - { name: output_every, type: int, domain: positive, required: false, default: 1,
      desc: "Almacenar el campo cada N pasos; limita la memoria en corridas largas" }
  - { name: linear_algebra, type: str, required: false, default: "auto",
      desc: "Backend algebraico (ADR 0003). A es SPD ⇒ Cholesky por defecto" }
  # Sin `rayleigh`: el amortiguamiento de Rayleigh es de la ecuación de 2º orden.

conventions:
  stability: "θ ≥ 0.5 incondicionalmente estable; θ = 1 además L-estable
              (amortigua modos altos por completo, nunca oscila)"
  dt_guidance: "Δt característico ~ h²/α con α = k/(ρc). Reportado como
                diagnóstico al arrancar; no impuesto"
  order_reporting: "el solver reporta el orden efectivo del esquema según θ
                    (2 si θ=0.5, 1 en el resto), para que el coste en precisión
                    del default robusto sea visible y no silencioso"
  factorization: "A = C + θ·Δt·K se factoriza UNA vez si Δt es constante"

validity:
  - "sistema lineal de primer orden: C·Ṫ + K·T = F"
  - "θ ∈ [0, 1]; dt > 0; n_steps ≥ 1"
  - "no exige Dirichlet: sin temperatura impuesta el cuerpo está aislado y
     A = C + θΔt·K sigue siendo definida positiva (decisión del usuario,
     2026-10-20); el estacionario K·T = F sí lo exige"
  - "material con c y density declaradas (ThermalConduction §4)"

out_of_scope:
  - "no linealidad: k(T), cambio de fase, radiación ⇒ requerirían Newton por paso"
  - "paso de tiempo adaptativo ⇒ diferido hasta caso de uso real"
  - "amortiguamiento de Rayleigh (no aplica a 1er orden)"
  - "acoplamiento termomecánico"

acceptance:
  verification:
    - name: soluciones manufacturadas (ADR 0022)                   # 2026-10-27
      setup: "T*(x, t) con fuente Q*(x, t), flujo q̄*(x, n, t) y Dirichlet T*(x, t) variables en el tiempo; k anisótropa; en el tiempo, T* lineal en x sobre malla fija distorsionada (4×4 Quad4Thermal, 2×2×2 Hex8Thermal) con capacidad consistente, θ = 1, 2/3, 1/2 y 0, Δt halvado; en el espacio, Crank-Nicolson con Δt = h/2"
      expect: "orden temporal observado entre los dos últimos niveles ≥ orden del esquema − 0.1 (2 con θ = 1/2, 1 con los demás), en L² y en energía; con T* lineal en x y en t, error de redondeo para todo θ (parcela en el tiempo); por encima de su límite el explícito diverge y se detecta"
      tol_abs: 0.1
    - name: decaimiento_exponencial_1dof
      setup: "sistema de 1 DOF c·Ṫ + k·T = 0 con T(0) = T_0; comparar contra
             la solución analítica T(t) = T_0·exp(−k·t/c)"
      expect: "error < tol para θ=1 y θ=0.5; el error de Crank-Nicolson decrece
              como O(Δt²) y el de Euler implícito como O(Δt) — verificar AMBAS
              tasas por refinamiento sucesivo de Δt"
      tol_rel: 1.0e-3
    - name: orden_de_convergencia_temporal
      setup: "mismo problema, Δt sucesivamente halvado"
      expect: "pendiente log-log ≈ 1 para θ=1 y ≈ 2 para θ=0.5.
               Es el test que distingue realmente los dos esquemas"
      tol_abs: 0.15
    - name: estabilidad_incondicional
      setup: "θ = 1 con Δt tres órdenes de magnitud mayor que h²/α"
      expect: "la solución NO diverge; converge monótonamente al estacionario.
               Con θ = 0 y el mismo Δt sí diverge (contraste explícito): TimeIntegrationInstabilityError con el historial parcial"
    - name: convergencia_al_estacionario
      setup: "problema de pared plana con Dirichlet fijo en ambos extremos;
             integrar hasta t → ∞"
      expect: "el campo converge al perfil lineal que da el LinearSolver sobre
              el MISMO modelo; comparación nodo a nodo"
      tol_rel: 1.0e-8
  specific:
    - name: L_estabilidad_ante_escalon
      setup: "cuerpo a T_0 uniforme; escalón de Dirichlet en una cara;
             Δt grande; comparar θ=1 contra θ=0.5"
      expect: "θ=1 monótono, sin temperaturas fuera del rango [T_0, T_pared];
               θ=0.5 exhibe oscilación amortiguada en los primeros pasos.
               El test DOCUMENTA la diferencia, no la corrige"
    - name: principio_del_maximo
      setup: "θ=1, capacidad lumped, sin fuente; condiciones de frontera
             acotadas entre T_min y T_max"
      expect: "en TODO paso y TODO nodo, T ∈ [T_min, T_max]. Ningún valor
               fuera del rango de los datos"
      tol_abs: 1.0e-12
    - name: conduccion_transitoria_semi_infinita
      setup: "barra larga inicialmente a T_0, con la cara x=0 llevada
             súbitamente a T_s; comparar con la solución analítica de
             Carslaw-Jaeger T(x,t) = T_s + (T_0−T_s)·erf(x/(2√(αt)))"
      expect: "perfil coincidente en varios instantes mientras el frente no
              alcanza el extremo opuesto (hipótesis de medio semi-infinito)"
      tol_rel: 2.0e-2
    - name: balance_energetico_transitorio
      setup: "dominio aislado (todo Neumann homogéneo) con fuente Q constante;
             malla distorsionada y campo inicial no uniforme; 2D y 3D;
             θ ∈ {1, 2/3, 1/2, 0}, capacidad lumped y consistent"
      expect: "la energía acumulada 1ᵀ·C·(T_n − T_0) iguala a Q·V·t_n en cada
              paso — el esquema conserva la energía introducida"
      tol_rel: 1.0e-10
    - name: cuerpo_aislado_calentamiento_uniforme
      setup: "dominio aislado con fuente Q uniforme y T_0 uniforme, sin ninguna
             temperatura impuesta; 2D (espesor ≠ 1) y 3D; θ ∈ {1, 2/3, 1/2}
             con Δt ≫ h²/α y θ = 0 dentro de su límite; lumped y consistent"
      expect: "T(t) = T_0 + Q·t/(ρc) en todos los nodos. Es lineal en el
              tiempo, así que todo θ la reproduce sin error de truncación.
              El estacionario sobre el mismo modelo se rechaza (MechanismError)"
      tol_rel: 1.0e-12
    - name: dirichlet_variable_en_el_tiempo
      setup: "temperatura impuesta con variación sinusoidal en el tiempo"
      expect: "el campo sigue la excitación; la factorización de A_ff se reutiliza
               (verificado por contador de llamadas) mientras el acoplamiento
               K_fp·T_p se recalcula por paso"
      tol_rel: 1.0e-10
    - name: condicion_inicial_escalar_y_vectorial
      setup: "arrancar con T_initial escalar y con vector equivalente"
      expect: "resultados idénticos; el escalar se expande correctamente"
      tol_abs: 1.0e-14
    - name: aviso_incompatibilidad_inicial_dirichlet
      setup: "T_initial contradice un Dirichlet impuesto en un nodo"
      expect: "el solver AVISA identificando los nodos, y continúa: un choque
               térmico es modelización legítima, no un error"
    - name: restricciones_multipunto
      setup: "oráculo del nodo fundido: modelo atado con T_s = T_m en una
             columna interior frente a la malla conforme, 2D Quad4Thermal y
             3D Hex8Thermal; θ ∈ {1, 1/2, 0}, capacidad lumped y consistent;
             estacionario con LinearSolver; Dirichlet variable sobre un maestro
             de MPC y MPC con término independiente g"
      expect: "misma historia de temperaturas hasta el redondeo; el esclavo
               sigue al maestro con Dirichlet y conserva el salto g; el aviso de
               T_initial cuenta sólo el Dirichlet declarado; sin ningún
               Dirichlet, el modelo atado y el fundido coinciden"
      tol_abs: 1.0e-11
    - name: reporte_del_orden_efectivo
      setup: "construir el solver con θ = 1, 0.5 y 2/3"
      expect: "reporta orden 1, 2 y 1 respectivamente. Hace visible el coste en
               precisión del default robusto en vez de dejarlo implícito"
    - name: rechazo_inputs_invalidos
      setup: "θ fuera de [0,1]; dt ≤ 0; n_steps < 1; material sin c ni density"
      expect: "ValueError con mensaje accionable en cada caso"

references:
  - "Zienkiewicz O.C., Taylor R.L. (2000). The Finite Element Method, Vol. 1. Butterworth-Heinemann. §18 (esquemas de un paso para 1er orden; análisis de estabilidad)."
  - "Lewis R.W., Nithiarasu P., Seetharamu K.N. (2004). Fundamentals of the FEM for Heat and Fluid Flow. Wiley. §6 (θ-method, oscilaciones, criterios de Δt)."
  - "Hughes T.J.R. (2000). The Finite Element Method: Linear Static and Dynamic FEA. Dover. §8 (algoritmos para problemas parabólicos; A-estabilidad vs L-estabilidad)."
  - "Carslaw H.S., Jaeger J.C. (1959). Conduction of Heat in Solids. Oxford. §2.4 (sólido semi-infinito, solución con función error)."
  - "Wood W.L. (1990). Practical Time-Stepping Schemes. Oxford."
```

---

## Implementación

- **Archivo**: `solidum/math/solvers/theta_method.py`
- **Clase**: `ThetaMethodSolver` (`@SolverRegistry.register`, `PIPELINE_KIND = "thermal_transient"`)
- **Resultado**: `ThermalTransientResult` en `solidum/results.py`
- **Entrypoint**: `solidum.entry.run_thermal_transient`
- **Tests**: `tests/test_theta_method.py` (79 tests); restricciones multipunto en `tests/test_theta_method_mpc.py`

### Resultados medidos

| Criterio de `acceptance` | Predicción de la spec | Medido |
|---|---|---|
| `orden_de_convergencia_temporal`, θ=1 | pendiente ≈ 1 | **0.9944** |
| `orden_de_convergencia_temporal`, θ=1/2 | pendiente ≈ 2 | **2.0001** |
| Galerkin θ=2/3 | 1 (no gana orden) | **0.9933** |
| `convergencia_al_estacionario` | coincide con `LinearSolver` | **7.1e-14** |
| `conduccion_transitoria_semi_infinita` | error < 2 % | **3.0e-3** |
| `L_estabilidad_ante_escalon`, θ=1 | `T ∈ [0, 100]`, monótono | **exacto, monótono** |
| `L_estabilidad_ante_escalon`, θ=1/2 | sobrepasa el rango | **T_max = 151.27** |
| `estabilidad_incondicional`, θ=1 vs θ=0 | uno converge, el otro diverge | **confirmado** |
| `dirichlet_variable_en_el_tiempo` | 1 sola factorización | **1** |
| `soluciones manufacturadas` (2026-10-27), θ = 1 / 2/3 / 1/2 / 0 | orden 1 / 1 / 2 / 1 | **0.979 / 1.03 / 2.001 / 1.001** (L², últimos niveles) |
| Parcela en el tiempo, todo θ | redondeo | **4·10⁻¹⁶** |

### Notas de implementación

**Medir el orden contra el sistema semidiscreto, no contra el continuo.** El error total mezcla discretización espacial (fija) y temporal (la que se refina); el error espacial actúa como suelo y enmascara la tasa temporal en cuanto el paso se hace pequeño. Los tests comparan contra $\mathbf T(t) = \exp(-\mathbf C^{-1}\mathbf K\, t)\,\mathbf T_0$ — la solución exacta en el tiempo del **mismo** sistema de ODEs que el solver integra —, de modo que sólo queda el error temporal. Es lo que hace que la pendiente salga 2.0001 y no un valor contaminado por el suelo espacial.

**Término de capacidad en el Dirichlet variable en el tiempo.** El acoplamiento con los DOFs prescritos tiene *dos* contribuciones, no una:

$$-\Delta t\,\mathbf K_{fp}\left[\theta\,\bar{\mathbf g}_{n+1} + (1-\theta)\,\bar{\mathbf g}_n\right] \;-\; \mathbf C_{fp}\left(\bar{\mathbf g}_{n+1} - \bar{\mathbf g}_n\right)$$

El segundo término se anula cuando $\bar{\mathbf g}$ es constante —el caso habitual— y por eso es fácil de omitir; pero con un ciclo térmico impuesto representa la energía que entra al calentar el propio nodo prescrito, y sin él el resultado queda sesgado. Blindado por `test_dirichlet_constante_via_funcion_iguala_al_declarado`, que verifica que el camino con `dirichlet_func` constante reproduce exactamente el camino sin ella.

**El diagnóstico del paso característico funciona en los dos sentidos.** Durante la validación, un primer sondeo del criterio `convergencia_al_estacionario` dio error 0.12 en vez de ~1e-13. No era un defecto del esquema: el sondeo integraba hasta $t_\text{end} = 2 \times 10^5$ s con un tiempo de difusión global $L^2/\alpha = 3.2 \times 10^5$ s — el transitorio simplemente **no había terminado**. Al integrar más allá de $L^2/\alpha$ el error cae a 7.1e-14. El test conserva ambos lados: la convergencia y el contraste `test_transitorio_inacabado_no_ha_convergido_todavia`, para que un cambio futuro que hiciera "converger" antes de tiempo —lo que sí sería un error— quede detectado.

**Detección de divergencia.** El umbral (`_DIVERGENCE_FACTOR = 1e6` sobre el rango de los datos) es deliberadamente generoso: distingue una explosión numérica —$\theta < 1/2$ fuera de su límite de estabilidad, donde el campo crece órdenes de magnitud por paso— de una oscilación espuria acotada, que es un resultado malo pero no un fallo del bucle. Esta segunda se diagnostica con `ThermalTransientResult.extremes()` contra el principio del máximo, no con `converged`.

**Captura de avisos en los tests.** `caplog` de pytest no sirve sobre el logger del proyecto: declara `propagate = False` (ADR 0005) para no contaminar a la aplicación que embeba Solidum, así que sus registros nunca llegan al logger raíz que `caplog` intercepta. Los tests enganchan un handler propio (`capturar_avisos`).

**Notas de traducción**: ninguna. La formulación se implementó directamente en la convención del proyecto; no hay conflicto de signos con las referencias — Zienkiewicz §18, Lewis §6 y Hughes §8 usan todos $\mathbf C\,\dot{\mathbf T} + \mathbf K\,\mathbf T = \mathbf F$ con la misma orientación de flujo.

### Hallazgo colateral, resuelto

**Mensaje de error del `Assembler` para materiales de familias no mecánicas.** La validación de `Assembler.assemble_mass_matrix` aconsejaba *"usa `0.0` explícitamente si el material es sin masa por diseño (penalty, restricción)"* — consejo correcto en el dominio mecánico (ADR 0008), pero **físicamente incorrecto en térmico**: `density = 0` da $\rho c = 0$, es decir capacidad calorífica nula, que hace singular la matriz $\mathbf C$ y deja el transitorio irresoluble. Un usuario que siguiera el consejo llegaba a un fallo peor y más críptico.

El mensaje accionable correcto ya existía en `ThermalMaterial.volumetric_capacity` —orienta hacia el `LinearSolver` estacionario, que no necesita $\rho c$— pero era inalcanzable porque la validación del ensamblador cortaba antes.

**Resolución**: el ensamblador delega el mensaje al material cuando el material expone `volumetric_capacity`, y conserva el mensaje mecánico genérico cuando no. El ensamblador no necesita conocer las familias de material; sólo pregunta si el material sabe explicarse a sí mismo (Reglas.md §1, coste del componente N+1). Ningún material mecánico cambia de comportamiento, blindado por `test_un_material_mecanico_sin_density_conserva_su_mensaje`.

### Fuera de alcance confirmado

`out_of_scope` se cumplió sin excepciones: no hay `k(T)`, ni paso de tiempo adaptativo, ni amortiguamiento de Rayleigh (blindado por `test_no_acepta_rayleigh`), ni acoplamiento termomecánico.

---

## Diálogo

*Puntos abiertos para el usuario. Sólo física y alcance.*

**2026-08-25 — IA → usuario. Un punto:**

1. ~~**Valor por defecto de $\theta$.**~~ ✅ **Resuelto 2026-08-25 — $\theta = 1$ (Euler implícito)**. El usuario delegó la decisión en la IA por ser materia de criterio técnico; queda razonada aquí para que sea auditable.

   **La disyuntiva.** Crank-Nicolson ($\theta = 1/2$) es de orden 2 y más preciso para un mismo $\Delta t$; Euler implícito ($\theta = 1$) es de orden 1 pero **L-estable**. Ante el arranque típico —un escalón de temperatura en la frontera— Crank-Nicolson produce oscilaciones que pueden dar **temperaturas fuera del rango de los datos**, violando el principio del máximo.

   **El criterio que decide** no es el orden de convergencia sino qué debe hacer el programa cuando el usuario no elige: un **default protege a quien no eligió**. Los dos modos de fallo no son simétricos — un resultado impreciso se detecta refinando el paso y se corrige; un resultado *imposible* desconcierta, y quien no conozca la teoría de A-estabilidad frente a L-estabilidad no tiene forma de diagnosticarlo. La precisión perdida es recuperable por el usuario; la confianza en un resultado cualitativamente absurdo, no.

   **Coherencia interna**: es el mismo criterio que fijó `lumped` como default de la matriz de capacidad, aplicado ahora al eje temporal en vez del espacial. Ambos atacan el mismo fenómeno —oscilación espuria ante frente abrupto— y que apunten en la misma dirección hace el sistema predecible.

   **El default no encierra a nadie**: Crank-Nicolson queda a un parámetro de distancia para quien sepa que su problema es suave y busque orden 2.

   **Requisito añadido con la decisión**: el solver **reporta el orden efectivo del esquema** según el $\theta$ en uso, para que el coste en precisión del default sea visible y no una penalización silenciosa. Es la contrapartida honesta de elegir robustez.
- **2026-09-22** · Auditoría global: el aviso de estabilidad condicional (θ < 0.5) cita el límite correcto `Δt ≤ 2/((1 − 2θ)·λ_max)`, que sólo coincide con `2/λ_max` en θ = 0.
- **2026-09-30** · Auditoría de las restricciones multipunto (MPC). El solver trataba como Dirichlet todo DOF eliminado del sistema reducido, esclavos de MPC incluidos. Cuatro consecuencias, corregidas: (i) `dirichlet_func` sustituía el $\mathbf g$ completo, así que un esclavo atado a un maestro con Dirichlet quedaba a 0 y una MPC con término independiente perdía su salto, sin aviso; ahora `dirichlet_func` sólo da los valores de los DOF con Dirichlet declarado y las filas esclavas se reconstruyen con la MPC, $g_s(t) = g_{\text{mpc},s} + \sum_d \alpha_{sd}\bar T_d(t)$ (§8); (ii) el aviso de `T_initial` citaba los esclavos como Dirichlet contradichos; (iii) la guarda «sin Dirichlet» dejaba pasar un modelo con sólo MPC, que es tan indeterminado en el estacionario como el fundido; (iv) el instante inicial almacenado y el aviso de `T_initial` usaban el valor declarado y no `dirichlet_func(0)` (esto último también sin MPC). El aviso de choque inicial ya no llama «A-estable» a θ < 1/2: dice que la estabilidad es condicional. Sin MPC y sin `dirichlet_func` los resultados son idénticos; con `dirichlet_func` sin MPC también, salvo el instante inicial almacenado cuando `dirichlet_func(0)` difiere del valor declarado. Blindado por `tests/test_theta_method_mpc.py` (oráculo del nodo fundido en 2D y 3D, transitorio y estacionario). **Pregunta abierta para el usuario**: la guarda se mantiene en el transitorio, donde $\mathbf A = \mathbf C + \theta\Delta t\,\mathbf K$ es definida positiva sin Dirichlet (para $\theta \ge 0$ con $\mathbf C$ definida positiva) y un cuerpo aislado calentado por una fuente es un problema bien planteado (el del criterio `balance_energetico_transitorio`), que hoy se rechaza. Recomendación de la IA: levantarla en el transitorio y mantenerla en el estacionario, donde $\mathbf K$ sí es singular. ✅ **Resuelta el 2026-10-20** (entrada siguiente).
- **2026-10-20** · **Guarda «sin Dirichlet» retirada del transitorio, con aprobación del usuario.** El solver ya no rechaza un modelo sin temperatura impuesta: es un cuerpo aislado, bien planteado porque $\mathbf A = \mathbf C + \theta\Delta t\,\mathbf K$ es definida positiva por $\mathbf C$; deja una línea informativa en el registro para quien olvidó fijar una temperatura. El estacionario la mantiene, a cargo de la red de seguridad del `LinearSolver` (ADR 0019). Sin cambio de resultados en los modelos con Dirichlet. Esto permite por fin el criterio `balance_energetico_transitorio`, que la guarda hacía imposible y no tenía test, y añade `cuerpo_aislado_calentamiento_uniforme`: ambos en `TestCuerpoAislado` de `tests/test_theta_method.py` (2D y 3D, cuatro θ, las dos capacidades); el oráculo del nodo fundido sin Dirichlet en `tests/test_theta_method_mpc.py`. Con el código anterior fallan 34 de las 35 pruebas (la que pasa es el rechazo del estacionario).
- **2026-10-27** · Verificación por soluciones manufacturadas (ADR 0022, fase 3), sin cambios en el solver. Con fuente, flujo y Dirichlet variables en el tiempo sobre mallas distorsionadas y conductividad anisótropa, el orden temporal medido es el del esquema (1 con θ = 1, 2/3 y 0; 2 con Crank-Nicolson). Con `T*` lineal en `x` y en `t` el esquema es exacto para todo θ («parcela en el tiempo»): se comprobó que esa prueba detecta la falta del término `C_fp·(ḡ_{n+1} − ḡ_n)` (error 3.5·10⁻²) y una carga evaluada sólo al final del paso (5·10⁻³). Con Δt = h/2, Crank-Nicolson conserva los órdenes del espacio (2 y 1) con capacidad concentrada y consistente.
- **2026-11-09** · Revisión de generalidad (ADR 0025, §6): con `θ < 1/2` y un paso por encima del límite de estabilidad, `solve` **lanza** `TimeIntegrationInstabilityError` con el historial almacenado hasta el último paso estable en `partial_result` (y en el solver). Antes registraba `ERROR` pero devolvía un resultado con `converged = False`, `n_steps` igual al pedido y las columnas sin calcular en cero, que podía usarse sin notar el fallo. El solver deja `termination`, `completed`, `steps_done`, `t_final` y `U_final`; `ThermalTransientResult.termination`. El caso de aceptación `estabilidad_incondicional` (θ = 0 diverge) comprueba ahora la excepción y el historial parcial.
- **2026-11-09** · **Continuación** ([ADR 0029](../adr/0029-continuidad-de-los-analisis-en-el-tiempo.md)): `continue_from(previous)` / `previous=` parte del estacionario (su carga se mantiene) o de otro transitorio térmico (temperaturas e instante finales, tiempo absoluto); `T_initial` pasa a ser opcional (se exige si no hay `previous`). Test: `tests/test_transient_continuation.py`.
- **2026-11-09** · Progreso paso a paso: `step_callback(step, U, t)` tras cada paso convergido (`run_transient`/`run_thermal_transient(..., step_callback=)`, también desde `run_yaml` y en las etapas), en `TransientTrace.converged`, común a los integradores. Sin cambio de física. Test: `tests/test_transient_progress.py`.
