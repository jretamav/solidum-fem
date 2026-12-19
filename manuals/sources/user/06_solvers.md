# Esquemas de Solución

Este capítulo cubre los **solvers estáticos** del catálogo: lineal, no lineal (Newton-Raphson), arc-length (Crisfield cilíndrico) y control indirecto de desplazamiento; al final, el arc-length por disipación de energía del módulo de usuario `dissipation_control`. Los solvers de análisis modal, dinámico (Newmark, HHT-α, central differences) y de análisis en frecuencia / espectral (Harmonic, Response Spectrum) se documentan en el siguiente capítulo, "Análisis Dinámico".

## `LinearSolver` — solución directa lineal

Resuelve $\mathbf K \cdot \mathbf U = \mathbf F$ con una sola factorización del sistema (el backend lo elige Solidum: Cholesky, Pardiso o LU según la matriz y lo instalado). Las condiciones de Dirichlet se imponen por eliminación directa (ADR 0004): el sistema entregado al backend algebraico es ya el reducido $\mathbf K_{\text{red}} \cdot \mathbf U_{\text{libre}} = \mathbf F_{\text{red}}$.

- **Cuándo usarlo**: problemas estrictamente lineales (todos los materiales con tangente constante, sin grandes desplazamientos, sin contacto).
- **Parámetros**: `linear_algebra` (default `auto`; ver *Solver* en el capítulo del YAML).
- **Comprobaciones automáticas** (ADR 0019): antes de resolver, que el modelo esté suficientemente apoyado; después, que la solución cumpla el equilibrio y que la matriz no sea singular. Si algo falla, el análisis se detiene con una explicación en vez de devolver resultados absurdos (ver *Diagnóstico de Problemas*). Con `linear_algebra: iterative` la matriz no se factoriza y no se puede comprobar si es singular: Solidum lo avisa en el log, una vez por análisis.
- **Con materiales o cinemática no lineales** (daño, plasticidad, concreto, cables, corrotacionales, Lagrangiano total): el análisis es la **linealización completa** del modelo en el estado virgen $\mathbf u = \mathbf 0$ (ADR 0048). Cada material responde con su linealización, $\boldsymbol\sigma_0 + \mathbb D_0\,(\boldsymbol\varepsilon - \boldsymbol\varepsilon_0)$, y **no guarda daño ni plasticidad**: el análisis no cambia el estado del modelo. Es lo que supone un análisis lineal; para lo contrario, `NonlinearSolver`. Consecuencias que la salida no oculta:
    - un cable puede reportar compresión, y uno sin pretensión no aporta rigidez;
    - un material con resistencia puede dar esfuerzos por encima de ella;
    - el concreto sin resistencia a tracción (`ManderConcrete1D` con `ft = 0`, el valor por omisión, también en las fibras) conserva en tracción la rigidez de la sección no agrietada;
    - una interfaz cohesiva no se daña, y la energía disipada es cero.
- **Errores**: un `LinearSolver` sin `previous=` sobre un modelo que ya tiene historia (un análisis no lineal anterior con el mismo ensamblador): en $\mathbf u = \mathbf 0$ con esa historia el material daría una rigidez que nadie eligió; pase el resultado de la etapa como `previous=` o construya el modelo de nuevo. También, un elemento con estado propio fuera de los puntos de integración (el embebido del módulo `discontinuities`), cuya linealización no se puede formar.
- **Al continuarlo** (un modal, un armónico, un espectral, un integrador lineal o una perturbación con `previous=` del estático lineal): usan la misma linealización. Si el estático lineal tenía cargas o desplazamientos impuestos y el modelo no es elástico lineal, Solidum avisa de que su carga no cambió la rigidez (sin P-Δ, sin rigidización de cables, sin daño ni plasticidad): para incluir su efecto, resuelva esa etapa con `NonlinearSolver`.

```yaml
solver:
  type: LinearSolver
```

## `NonlinearSolver` — Newton-Raphson incremental con paso adaptativo

Bucle externo de incrementos del factor de carga $\lambda \in [0, 1]$; bucle interno Newton-Raphson sobre $\mathbf K_t \cdot \Delta\mathbf U = \mathbf R = \lambda\,\mathbf F_{\text{ext}} - \mathbf F_{\text{int}}$.

**Criterio de convergencia dual** (se exigen los dos a la vez):

$$\lVert\mathbf T^\top\mathbf R\rVert \le \texttt{atol\_force} + \texttt{rtol\_force}\cdot\max(\lVert\mathbf F_{\text{ext}}\rVert, \lVert\mathbf F_{\text{int}}\rVert), \qquad \lVert\Delta\mathbf U\rVert \le \texttt{atol\_disp} + \texttt{rtol\_disp}\cdot\lVert\mathbf U\rVert$$

donde $\mathbf T^\top\mathbf R$ es el residuo de equilibrio en los grados de libertad libres: las reacciones de los apoyos no cuentan y, con restricciones multipunto, el residuo de cada esclavo se suma a sus maestros multiplicado por su coeficiente. Las tolerancias se configuran en el bloque `convergence` (capítulo «Archivo de Entrada YAML»).

**Desplazamientos prescritos**: los valores de Dirichlet no nulos y el término independiente $g$ de las restricciones multipunto se aplican proporcionalmente al factor de carga, como $\lambda\,g$, igual que las cargas.

**Adaptatividad** (`adaptive: true`):

- Si converge en menos de 5 iteraciones, agranda el siguiente paso ($\times 1.5$).
- Si no converge, biseca el paso ($\div 2$). Falla definitivamente si $\Delta\lambda < \texttt{min\_delta\_lambda}$.

```yaml
solver:
  type: NonlinearSolver
  num_steps: 20
  max_iter: 15
  adaptive: true
  convergence:
    rtol_force: 1.0e-5
    rtol_disp: 1.0e-5
```

**Parámetros**: `convergence` (bloque con `rtol_force`, `rtol_disp`, `atol_force_factor`, `atol_disp_factor`, `roundoff_factor`, `roundoff_anchor_factor`; ver ADR 0007), `max_iter`, `num_steps`, `adaptive`, `min_delta_lambda`, `linear_algebra`, `freeze_tangent_after_iter`, `small_strain_limit`.

**Limitación**: no puede atravesar puntos límite (snap-through) ni recorrer ramas con derivada negativa de la curva carga-desplazamiento. Para esos casos → `ArcLengthSolver`.

### Estabilidad del equilibrio aceptado y rango de pequeñas deformaciones (ADR 0045)

Que el Newton converja no garantiza que el equilibrio sea el físico: una columna perfecta cargada por encima de su carga de pandeo sigue recta, y una armadura con un mecanismo puede converger a un punto de silla. En cada paso confirmado de un análisis estático no lineal (`NonlinearSolver`, la familia del arco y los solvers de los módulos de usuario) Solidum comprueba dos cosas:

- **Estabilidad**: cuenta los autovalores negativos de la tangente reducida aceptada. Definida positiva ⇒ estable; con algún autovalor negativo ⇒ inestable, con la carga al λ del paso (o con los desplazamientos impuestos fijos, si los hay): la carga de dirección fija se mantiene muerta y la presión seguidora sigue a la cara, con su rigidez de carga en la tangente. Se evalúa cuando la tangente es **simétrica y consistente**: con daño de Rankine o Mazars (no simétrica), IMPL-EX (tangente secante) o contacto con fricción, una línea INFO al empezar dice que no se evalúa y por qué.
- **Rango de pequeñas deformaciones** de los elementos corrotacionales, que declaran `|ε| ≲ 1 %`: |ε| en las barras, sólo el alargamiento en los cables (uno flojo puede acortarse cualquier cantidad con N = 0), y en el marco la deformación de la fibra extrema, con las fibras de su sección o, con sólo A e I, con la cota inferior $\sqrt{\varepsilon_0^2 + (\kappa\sqrt{I/A})^2}$, que no pasa del valor real en ninguna sección (llega tarde, nunca en falso). En los sólidos de desplazamientos grandes (`<Padre>TL`), cuyos materiales son de deformaciones pequeñas, la mayor deformación principal de Green-Lagrange en los puntos de integración (capítulo de elementos): también llega tarde, nunca en falso. El marco tiene además un aviso de malla: el acortamiento por flexión que desprecia equivale a una deformación axial espuria $\bar\theta^2/6$; con el umbral de 1 %, si el giro de las secciones respecto de la cuerda pasa de 14°, hay que refinar la malla.

El umbral es `small_strain_limit` (una deformación; por omisión 0.01):

```yaml
solver:
  type: NonlinearSolver
  num_steps: 20
  small_strain_limit: 0.02   # opcional; sin esta línea, 0.01
```

Los avisos salen cuando la situación aparece o cambia, no en cada paso: *el equilibrio aceptado es inestable (K_T tiene N autovalor(es) negativo(s))*, con sus causas posibles; *un autovalor de K_T es prácticamente nulo* (punto crítico o tangente singular); *N elemento(s) pasan del rango de pequeñas deformaciones*; *el giro de las secciones respecto de la cuerda es grande: refine la malla*. Al final, una línea INFO resume el análisis (*Estabilidad: equilibrio inestable en 12 de 40 pasos aceptados…*). El historial por paso queda en `SolveResult.stability` (`negative_eigenvalues`, `indeterminate`, `strain_ratio`, `worst_element`, `unstable_steps`, `first_unstable`). La comprobación no cambia el Newton ni sus resultados.

## `ArcLengthSolver` — longitud de arco cilíndrico (Crisfield)

Traza curvas de equilibrio con puntos límite de carga (snap-through, colapso), controlando simultáneamente desplazamientos y factor de carga $\lambda$. **No sigue los retrocesos (snap-back) por localización**, en los que el desplazamiento también disminuye tras el pico: para ellos, `IndirectDisplacementSolver`.

**Esquema**:

- **Predictor tangente**: $\Delta\mathbf U_t = \mathbf K_t^{-1} \cdot \mathbf F_{\text{ext}}^{\text{ref}}$; $\Delta\lambda = \pm\,dl / \lVert\Delta\mathbf U_t\rVert$. Signo elegido por proyección con el incremento previo.
- **Corrector iterativo**: en cada iteración resuelve dos sistemas ($\mathbf K \cdot \Delta\mathbf U_R = \mathbf R$ y $\mathbf K \cdot \Delta\mathbf U_t = \mathbf F_{\text{ext}}$) y aplica la restricción cuadrática cilíndrica $\lVert\delta\mathbf U\rVert^2 = dl^2$.
- **Primer paso**: se declara con `initial_dlambda`, como **fracción de la carga de referencia** (0.1 si no se declara, es decir, el 10 % de la carga). El solver lo convierte en longitud de arco con una resolución elástica, $dl_1 = \Delta\lambda_1\,\lVert\mathbf K^{-1}\mathbf F_{\text{ext}}^{\text{ref}}\rVert$, así que no hace falta conocer de antemano los desplazamientos del modelo y el valor significa lo mismo en cualquier sistema de unidades. La alternativa `initial_dl` fija la longitud de arco directamente, en unidades de desplazamiento; sólo tiene sentido si se conoce la escala del problema, y no puede declararse junto con `initial_dlambda`.
- **Métrica del arco**: $\lVert\delta\mathbf U\rVert$ se mide sobre todos los grados de libertad, también los esclavos de las restricciones multipunto y los prescritos. Un desplazamiento prescrito grande frente a la deformación consume casi toda la longitud de arco y el paso se comporta como un control por carga. Un modelo con nodos atados recorre una secuencia de pasos distinta de la del modelo con los nodos fundidos: todos los puntos son de equilibrio, y con plasticidad o daño los resultados difieren dentro del error de discretización de la trayectoria de carga, como al cambiar el tamaño de paso.
- **Auto-ajuste de `dl`**: se agranda en convergencias rápidas (hasta `dl_max_factor` veces la del primer paso), se reduce en lentas, biseca al fallar.
- **Llegada a `max_lambda`**: todos los pasos siguen la curva. Si uno la cruza, se repite desde el estado anterior hasta llegar exactamente a `max_lambda`. El solver nunca impone la carga máxima sin haber recorrido la curva hasta ella; si hay un colapso antes, el trazado se detiene por `max_steps` y lo avisa.

```yaml
solver:
  type: ArcLengthSolver
  max_iter: 15
  max_lambda: 1.0
  initial_dlambda: 0.05      # primer paso: 5 % de la carga de referencia
  max_steps: 200
  convergence:
    rtol_force: 1.0e-5
    rtol_disp: 1.0e-5
```

**Cuándo usarlo**: problemas con softening pronunciado (daño, post-pandeo, snap-through de cúpulas), o cuando `NonlinearSolver` diverge cerca de un punto límite. Más caro por paso (dos `spsolve` por iteración) pero indispensable en estos casos.

**Cómo terminó el trazado** (ADR 0025). Tras `solve()`, el atributo `termination` dice por qué se detuvo, sin leer el registro:

| `termination` | Significado |
|---|---|
| `"max_lambda"` | Llegó a `max_lambda`. |
| `"control_target"` | Llegó al valor objetivo de la magnitud vigilada (`control_target`). |
| `"max_steps"` | Agotó `max_steps` antes de terminar. `solve()` devuelve el último paso convergido sin lanzar, pero **no es el análisis pedido**: `completed` es `False` y `SolveResult.converged` también. |
| `"diverged"` | Un paso no convergió ni reduciendo la longitud al mínimo. `solve()` lanza una `SolverDivergedError` tipada con la causa; `StepConstraintError` si la restricción del paso no tiene solución (raíces imaginarias). |

**Parar en un desplazamiento.** Con `control` (la magnitud vigilada, la misma sintaxis que en `IndirectDisplacementSolver`) y `control_target`, el arco se detiene cuando la magnitud alcanza ese valor:

```yaml
solver:
  type: ArcLengthSolver
  control:
    - {node: 12, dof: ux, coef: 1.0}   # desplazamiento horizontal del nodo 12
  control_target: 0.15                # se detiene con 150 mm
  max_lambda: 1.0e9                   # holgado: la parada la decide el objetivo
```

En el arco, `control` sólo mide: la restricción del paso sigue siendo la longitud de arco, así que el trazado pasa puntos límite. El paso que cruza el objetivo se repite con llegada exacta: el último punto tiene exactamente el valor pedido. Si `max_lambda` llega antes, se detiene ahí.

`lambda_final`, `steps_done`, `n_bisections` y `U_final` dicen hasta dónde llegó (último paso convergido), también tras una excepción, y `solve()` los reinicia al empezar. `solidum.run` copia el motivo en `SolveResult.termination`. `NonlinearSolver` deja los mismos atributos (`"max_lambda"` al completar la carga, `"diverged"` antes de lanzar).

**Estabilidad en el arco** (ADR 0045; ver «Estabilidad del equilibrio aceptado» en `NonlinearSolver`): tras un punto límite la tangente tiene un autovalor negativo en toda la rama descendente, y eso es lo esperado: el arco recorre a propósito equilibrios que con la carga fija serían inestables. Por eso el número de autovalores negativos va en la línea INFO de cada paso (`| autovalores negativos de K_T: 1`) sin aviso, y sólo hay aviso en dos casos: si el conteo cambia **sin que λ cambie de sentido** a lo largo del camino, la trayectoria cruzó un punto de bifurcación y la rama seguida puede no ser la física (una imperfección permite seguir la rama postcrítica); y si llega a 2 o más, la trayectoria pasó por más de un punto crítico. El sentido de λ se toma de la tangente del camino en el paso aceptado, no de la diferencia entre dos pasos: un paso que salta el pico puede tener Δλ > 0 ya en la rama descendente.

**Referencia**: Crisfield, "A fast incremental/iterative solution procedure that handles snap-through" (*Computers & Structures*, 1981).

## Análisis por etapas: gravedad primero, empuje después

Un análisis de empuje lateral aplica primero la gravedad, que se queda, y después empuja con una carga que crece (ADR 0026). Cada etapa es una llamada a `solidum.run` con el mismo `Assembler` —guarda el estado interno de los elementos— y el resultado de la etapa anterior en `previous`:

```python
asm = Assembler(dom)
F_g = asm.assemble_self_weight([0.0, -9.81])      # o cargas puntuales de piso
gravedad = solidum.run(dom, assembler=asm, F_applied=F_g,
                       solver=NonlinearSolver(asm, num_steps=4))
empuje = solidum.run(dom, assembler=asm, F_applied=F_lateral, previous=gravedad,
                     solver=IndirectDisplacementSolver(
                         asm, control=[(12, "ux", 1.0)], initial_dl=2e-3,
                         max_lambda=1e9, control_target=0.09))
```

- La etapa parte de los desplazamientos de la anterior y mantiene **constante** su carga aplicada, también la distribuida. El residuo es $\mathbf F_c + \lambda\,\mathbf F - \mathbf F_\text{int}$, con $\lambda = 0$ al empezar; `max_lambda` y `control_target` se refieren a la etapa (`control_target` es la magnitud controlada total, así que continúa desde donde quedó).
- Un desplazamiento impuesto que no cambia entre etapas se queda; uno que se cambia antes de la etapa crece con $\lambda$ desde el valor que tenía.
- El resultado separa `F_constant` (lo ya aplicado) y `F_variable` (lo que creció, `load_factor`·F); las reacciones son las de la carga total.
- La etapa comprueba que empieza en equilibrio y lo avisa si no. Empezar en $U = 0$ un modelo que conserva el estado plástico de un análisis anterior también se avisa: para continuarlo se usa `previous`; para un análisis nuevo, se construye el modelo de nuevo.
- Lo admiten `NonlinearSolver`, `ArcLengthSolver` e `IndirectDisplacementSolver`; desde Python también directamente, `solver.solve(F, u0=U_anterior, constant_load=F_anterior)`. Desde el YAML, con el bloque `stages` (capítulo «Archivo de Entrada YAML»).
- Las cargas distribuidas de cada etapa (peso propio, fuerzas de cuerpo) llevan sus cargas equivalentes por elemento (`LoadVector`, ADR 0027), así que las fuerzas internas de extremo descuentan todas las que actúan, también combinadas en una misma etapa (sección «Cargas distribuidas y sus cargas equivalentes» del capítulo «Uso Avanzado: API Programática»).

### Casos lineales sobre una etapa (ADR 0031)

Un `LinearSolver` con `previous=` no avanza el estado: es una **perturbación lineal** con la rigidez tangente de la etapa, $\mathbf K_t(\mathbf u_b)\,\Delta\mathbf U = \Delta\mathbf F$. Sirve para los casos de carga lineales sobre el estado P-Δ de la gravedad:

```python
grav = solidum.run(dom, assembler=asm, F_applied=F_g, solver=NonlinearSolver(asm, num_steps=4))
viento = solidum.run(dom, assembler=asm, F_applied=F_v, solver=LinearSolver(asm), previous=grav)
sismo  = solidum.run(dom, assembler=asm, F_applied=F_s, solver=LinearSolver(asm), previous=grav)
```

- El resultado es el estado de la etapa más el incremento lineal; las reacciones y las fuerzas internas también son lineales, así que los casos se pueden **superponer**.
- No cambia el estado interno de los elementos: lo que sigue continúa `grav`. El resultado lleva `perturbation = True` y no se puede usar como `previous` (es un error).
- Con elementos corrotacionales incluye el efecto P-Δ; con materiales que fluyeron, la rigidez de descarga (elástica); con daño, la dañada.
- En los elementos corrotacionales (marco, armaduras y cables), $N$ y $V$ son la linealización de los que daría el análisis no lineal, que los da sobre la cuerda que gira: difieren de él en segundo orden en el incremento. Por eso van en los ejes de la cuerda girada (los de $\mathbf U = \mathbf u_b + \Delta\mathbf U$): para comprobar el equilibrio de un nudo con ellos hay que usar esos ejes, no los del estado base. `internal_forces_along` da también el diagrama de la perturbación (spec Frame2DEulerCorot §11).
- Sobre un **estático lineal** (`previous=` de un `LinearSolver`), la perturbación usa la misma linealización en $\mathbf u = \mathbf 0$, cuya cuerda no gira: lineal($F_1$) + perturbación($F_2$) es exactamente lineal($F_1 + F_2$), también en las fuerzas internas y a lo largo del elemento (`internal_forces_along`, con los ejes de la geometría de referencia). La nube de puntos y las sondas en el `U` de la perturbación dan sus esfuerzos, no los del estático lineal (desde el 2026-12-16).
- En un YAML con etapas, la salida de la perturbación va a archivos propios `<modelo>_<etapa>…` (capítulo del formato YAML, «Etapas»).
- **El modelo queda linealizado en el estado de la etapa** (ADR 0048, paso B): tras la perturbación (y tras un modal, un armónico, un espectral o un integrador lineal en el tiempo sobre una etapa no lineal), lo que vuelva a evaluar los elementos desde Python —`elem.internal_forces(U)`, `elem.compute_gauss_state(U)`, `VtkExporter.export(ruta, U)`, la energía— da el modelo linealizado en la etapa: cada material responde $\boldsymbol\sigma_b + \mathbb D_b(\boldsymbol\varepsilon - \boldsymbol\varepsilon_b)$ con sus variables de la etapa, sin fluir ni dañarse más, y en deformación plana $\sigma_{zz}$ es la linealización de la del material. Los elementos de cinemática no lineal dan el desarrollo de Taylor de su respuesta en la etapa: sus fuerzas internas son las de la perturbación, y su energía, $E_b + \mathbf f_b\cdot\Delta\mathbf u + \tfrac12\Delta\mathbf u^\top\mathbf K_b\Delta\mathbf u$. Hasta que lo retire el análisis siguiente que cambie el estado. Dos salidas todavía no están disponibles fuera del estado de la etapa, y son un error que lo dice: las de los sólidos de Lagrangiano total (esfuerzos, deformaciones; sus fuerzas nodales y su energía sí) y el diccionario `compute_internal_forces` de los corrotacionales; en el estado de la etapa, las dos funcionan. Un elemento con estado propio (la discontinuidad embebida) no se linealiza: el análisis usa la rigidez de la etapa, y evaluarlo fuera del estado de la etapa es un error.

## `IndirectDisplacementSolver` — control indirecto de desplazamiento

Variante de `ArcLengthSolver` que controla, en vez de la longitud de arco de todos los grados de libertad, el incremento de **una magnitud elegida**: el alargamiento de la zona que se ablanda o la apertura de una grieta (CMOD), como se controla en laboratorio un ensayo de fractura. La carga $\lambda$ queda libre y puede bajar, así que sigue los **retrocesos** (snap-back) por localización, que `ArcLengthSolver` no sigue (tampoco el arc-length por disipación del módulo de usuario `dissipation_control`).

$$\mathbf c^\top \Delta\mathbf U = \Delta l$$

- **`control`** (obligatorio): la magnitud, como lista de términos `{node, dof, coef}`. El alargamiento entre los nodos 6 y 7 en $x$ es `[{node: 7, dof: ux, coef: 1.0}, {node: 6, dof: ux, coef: -1.0}]`. Los grados de libertad no pueden estar prescritos: un apoyo, o el esclavo de una restricción multipunto cuyos maestros están todos apoyados, tiene un movimiento que no depende del equilibrio. El esclavo de una restricción multipunto con maestros libres sí vale, porque sus maestros fijan su incremento. La magnitud tiene que crecer al cargar; si no, el solver lo explica con un error.
- **Primer paso**: `initial_dlambda`, fracción de la carga de referencia, como en `ArcLengthSolver`.
- **Sin crecimiento del paso por omisión** (`dl_max_factor: 1.0`). Con ablandamiento local, un paso que sobrepasa el pico más que la imperfección que localiza el daño puede converger a otro equilibrio, con más zonas ablandadas de las que el camino físico produciría. Esto le pasa a cualquier solver, también al control por desplazamiento; la defensa es un paso pequeño cerca del pico.
- **`control_target`** (opcional): valor de la magnitud controlada en el que se detiene el trazado, en sus unidades. El paso que lo rebasaría se recorta a lo que falta, así que el último punto queda **exactamente** en el objetivo, con cualquier tamaño de paso. Es la parada natural de un análisis de empuje lateral o de un ensayo controlado: en la meseta plástica la carga casi no cambia y `max_lambda` no sirve para detenerse. Con un objetivo conviene un `max_lambda` holgado; el trazado se detiene en lo que llegue primero.

```yaml
solver:
  type: IndirectDisplacementSolver
  initial_dl: 2.0e-3          # 2 mm de la magnitud controlada por paso
  max_lambda: 1.0e9           # sin límite de carga
  max_steps: 200
  control_target: 0.09        # se detiene con el desplazamiento de control = 90 mm
  control:
    - {node: 12, dof: ux}
```

```yaml
solver:
  type: IndirectDisplacementSolver
  initial_dlambda: 0.02
  max_lambda: 1.2
  max_steps: 300
  control:
    - {node: 7, dof: ux, coef: 1.0}
    - {node: 6, dof: ux, coef: -1.0}
```

**Referencia**: R. de Borst, "Computation of post-bifurcation and post-failure behavior of strain-softening solids" (*Computers & Structures*, 1987).

## Módulo de usuario `dissipation_control`: arc-length por disipación de energía

No es un solver estándar según el criterio de admisión del proyecto: ningún código general establecido implementa esta restricción de forma nativa. Por eso no forma parte del programa principal: vive en el **módulo de usuario** `dissipation_control` (`solidum/user/dissipation_control/`, ADR 0020). `import solidum` no lo carga; el YAML que lo use debe declararlo:

```yaml
user_modules: [dissipation_control]
```

Sin esa línea, la lectura se detiene con un error que nombra el solver desconocido y lista los módulos de usuario disponibles. En Python, `solidum.load_user_module("dissipation_control")` o `from solidum.user.dissipation_control import DissipationArcLengthSolver`.

### `DissipationArcLengthSolver` — arc-length por disipación de energía

Variante de `ArcLengthSolver` que controla la **disipación incremental de energía** por paso en lugar de la longitud de arco euclídea. Es la herramienta indicada cuando la curva $\mathbf U$–$\lambda$ tiene tramos casi verticales, donde la restricción cilíndrica se vuelve mal condicionada.

**Diferencia esencial**: la restricción de paso

$$g(\Delta\mathbf U, \Delta\lambda) = \tfrac{1}{2}\left(\lambda_n \mathbf F \cdot \Delta\mathbf U - \Delta\lambda\, \mathbf F \cdot \mathbf U_n\right) = \tau$$

es **lineal** en $(\Delta\mathbf U, \Delta\lambda)$, frente a la cuadrática del cilíndrico. El corrector tiene por tanto una sola raíz: desaparecen la selección de raíz por menor ángulo y la patología de raíces imaginarias.

- **Switching automático**: arranca en modo cilíndrico (la restricción por disipación es idénticamente nula mientras $\lambda_n = \mathbf U_n = 0$) y conmuta a disipación en cuanto detecta disipación neta sobre el umbral. La conmutación es automática en ambos sentidos.
- **Parámetros**: todos los de `ArcLengthSolver`, más `initial_tau` (obligatorio) y la familia `tau_grow_factor`, `tau_max_factor`, `tau_shrink_factor`, `tau_grow_iter_threshold`, `tau_shrink_iter_threshold`, `dissipation_threshold`.
- **Cuándo usarlo**: softening de daño continuo (1D/2D) con rama post-pico pronunciada, donde el cilíndrico converge mal.
- **Limitación medida**: tampoco sigue el retroceso de una barra con daño localizado. Su predictor degenera en el régimen de descarga del material y el paso que cruza el pico puede saltar a otro equilibrio (deuda #27). Para retrocesos, `IndirectDisplacementSolver`.
- **Limitación conocida**: **no** resuelve el caso de discontinuidad embebida (`CST_Embedded2D`, módulo de usuario `discontinuities`) con penalty cohesivo rígido. La activación discreta del criterio de Rankine produce un salto en las fuerzas internas que la regla de signo del predictor (producto escalar con el paso anterior) no maneja. Es una limitación documentada del solver, no un error de configuración. El diagnóstico es anterior a la corrección de la tangente cohesiva del 2026-09-23 y no se ha vuelto a comprobar; con desplazamiento impuesto, `NonlinearSolver` sí recorre hoy esa rama. Un modelo que combine los dos módulos los declara juntos: `user_modules: [discontinuities, dissipation_control]`.
- **Puntos abiertos**: la spec del solver registra tres cuestiones físicas pendientes de decisión (el signo del predictor en modo de disipación, el piso de la escala del umbral de conmutación y el alcance en plasticidad). Mientras no se cierren, conviene limitar su uso al daño continuo validado.

```yaml
user_modules: [dissipation_control]
solver:
  type: DissipationArcLengthSolver
  max_lambda: 1.0
  initial_dlambda: 0.05
  initial_tau: 1.0e-4
  max_steps: 300
```

**Referencia**: Gutiérrez, "Energy release control for numerical simulations of failure in quasi-brittle solids" (*Communications in Numerical Methods in Engineering*, 2004); switching a la Verhoosel et al. (2009).

La formulación completa está en la spec del solver, en el apéndice «Módulos de usuario» del Manual de Referencia.
