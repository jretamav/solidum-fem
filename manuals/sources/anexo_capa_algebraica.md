# Anexo — Capa algebraica

> Esta sección es referencia técnica del subsistema interno que resuelve el sistema lineal `K·x = b` que aparece en el corazón de cada solver no lineal. La elección del backend es **automática**; el usuario no decide. Esta sección documenta cómo se decide y cuáles son los puntos de override para diagnóstico.
>
> Diseño completo: ver ADR 0003 en `docs/adr/0003-despachador-de-solver-algebraico.md`.

## Dos capas que se llaman ambas «solver»

Conviene distinguirlas:

- **Solver no lineal** — `LinearSolver`, `NonlinearSolver`, `ArcLengthSolver`. Orquesta la estrategia de paso, las iteraciones de Newton, el control de longitud de arco, los criterios de convergencia. Es lo que el usuario elige en el YAML con `solver.type`.
- **Capa algebraica** — `solidum.math.linalg`. Resuelve el sistema lineal `K·δU = R` que aparece dentro de cada iteración del solver no lineal. Tiene varios *backends* numéricos y un despachador interno que elige el adecuado según las propiedades de `K`. Es plumbing automático: el usuario no la ve salvo que pida diagnóstico.

## Backends disponibles y criterio de selección

El despachador (`solidum.math.linalg.dispatcher.select_solver`) elige el backend en función de tres flags declarativos sobre `K`: simetría, positividad y talla.

| Régimen de `K` | Backend elegido | Notas |
|---|---|---|
| Simétrica + positiva definida | **Cholesky** (CHOLMOD) | ~2× más rápido y ~2× menos memoria que LU. Requiere la dependencia opcional `scikit-sparse`. Si falta, se pasa al siguiente disponible. |
| Simétrica indefinida | **Pardiso** si está; si no, LU | El Newton se resuelve con el mismo backend que una no simétrica. El número de autovalores negativos de la tangente aceptada (pandeo, snap-through, bifurcación) lo cuenta aparte el monitor de estabilidad con `LDLTSolver` (ADR 0045; ver «Inercia de la tangente» abajo). |
| No simétrica | **Pardiso** si está; si no, **LU general** (SuperLU) | Backend universal. Cubre plasticidad no asociada, follower loads, contacto con fricción. |

El orden de preferencia es **Cholesky → Pardiso → LU**: Cholesky sólo aplica al caso SPD, pero ahí explota la simetría y es la mejor opción; Pardiso cubre el mismo terreno que LU —cualquier matriz real— y lo sustituye cuando está instalado (ADR 0017), porque es multihilo y reordena por disección anidada. LU (SuperLU, en SciPy) es el suelo que siempre está disponible.

**Origen de los flags**, todos derivables del modelo:
- `is_symmetric`: AND lógico de `material.IS_SYMMETRIC` y `element.PRESERVES_SYMMETRY` sobre todos los componentes del dominio. Defaults `True`.
- `is_positive_definite`: arranca en `True` para `LinearSolver` y `NonlinearSolver`; en `False` para `ArcLengthSolver`. Se degrada automáticamente si Cholesky reporta no-positividad.
- `size`: número total de DOFs.

Ningún flag se pide al usuario.

**`EigenSolver` (ADR 0009, problema generalizado)**. La capa algebraica incluye además `solidum.math.linalg.eigen.EigenSolver`, que resuelve el problema generalizado simétrico `K · φ = ω² · M · φ` envolviendo `scipy.sparse.linalg.eigsh` (ARPACK Lanczos con shift-invert centrado en `σ`). No comparte el `Protocol` `LinearAlgebraSolver` de los backends de `K·x = b` porque su firma natural es `solve(K, M, n_modes) → (λ, φ)`. El `ModalSolver` lo invoca para el análisis modal; los cálculos internos de shift-invert generan una factorización de `(K − σ · M)` reutilizada en cada iteración Lanczos, así que la palanca de optimización es la misma — Cholesky enchufado en lugar de SuperLU bajaría 2× el coste del modal en problemas SPD (pendiente, ver memoria de cierre).

**Grados de libertad sin masa (ADR 0024).** Si `M` tiene diagonal nula en algunos grados de libertad (masas concentradas sólo en ciertos nudos, elementos con densidad nula, giros sin inercia rotacional), `M` es semidefinida y ARPACK no construye su base. `EigenSolver` los detecta (`massless_dofs`) y los condensa estáticamente de forma exacta, $\boldsymbol\phi_0 = -\mathbf K_{00}^{-1}\mathbf K_{0m}\boldsymbol\phi_m$, sin formar la matriz condensada en los modelos grandes: el operador de desplazamiento e inversión del problema condensado es el bloque de $(\mathbf K - \sigma\mathbf M)^{-1}$ del modelo completo, de modo que se reutiliza la misma factorización dispersa. Si el problema no tiene solución (más modos pedidos que grados de libertad con masa, ninguno con masa, un mecanismo sin masa, masa singular o no semidefinida) lanza `SemidefiniteMassError` con su causa, que `ModalSolver` traduce a `MasslessDofsError` nombrando los grados de libertad por (nodo, dof). Los modelos con masa en todos los grados de libertad siguen el camino anterior sin cambio.

## Red de seguridad del análisis estático (ADR 0019)

Un solver directo ante una matriz singular no avisa: SuperLU devuelve desplazamientos absurdos y Pardiso perturba los pivotes nulos y continúa. Como el usuario no elige el solver ni tiene por qué conocer ese comportamiento, Solidum comprueba tres cosas en todo análisis estático:

1. **Antes de resolver**: que los apoyos impidan todo movimiento de sólido rígido. Si no, se detiene y dice qué movimiento queda libre (*"traslación en la dirección x"*, *"giro alrededor del eje z que pasa por (0, 0.5)"*).
2. **Después de factorizar** (estático lineal): que el modelo no tiene un **mecanismo interno**, una parte que se mueve sin deformar ningún elemento aunque los apoyos impidan el movimiento rígido del conjunto. Desde el 2026-10-20 se decide por la energía, no por el tamaño de un pivote: si algún pivote es pequeño frente a la diagonal de su fila y su columna (`< 10⁻⁸`; lo exponen SuperLU, Pardiso y Cholesky), se calcula con la misma factorización el modo de menor energía de `K·v = λ·diag(K)·v`, y es un mecanismo si no deforma ninguno de los elementos que mueve (energía relativa `< 10⁻¹²` en cada uno). El mensaje nombra esos elementos y, si se mueven como un sólido rígido, el movimiento. El tamaño del pivote no basta: el de un mecanismo real es ruido de redondeo que crece con el tamaño del modelo, y un contraste de rigidez legítimo (zonas rígidas, ν cerca de 1/2) también da pivotes pequeños. Una factorización que no llega a completarse (pivote exactamente nulo) también se explica.
3. **Después de resolver** (estático lineal): que el solver resolvió el sistema que se le dio, con el error hacia atrás normado de la solución, escalado por la diagonal, `η = ‖r̃‖/(‖K̃‖·‖ũ‖ + ‖F̃‖) ≤ 10⁻¹⁰` (`K̃ = D^-½·K·D^-½`, `D = diag(K)`). Es la menor perturbación relativa de `K` y `F` de la que `u` es la solución exacta: un solver estable la deja en el orden del redondeo por desproporcionadas que sean las rigideces, y el escalado la hace independiente de las unidades. Hasta el 2026-10-20 se exigía `‖F − K·u‖ ≤ 10⁻⁸·‖F‖`, que rechazaba modelos legítimos con zonas rígidas o materiales casi incompresibles.

En un análisis no lineal las dos últimas no se aplican a lo largo del trazado —cerca de un punto límite resolver un sistema casi singular es legítimo—; el Newton ya exige equilibrio real, y si el paso fracasa con un sistema tangente mal resuelto la causa se reporta como tangente singular. La excepción es la **tangente inicial** (`U = 0`, desde el 2026-09-30): su factorización, la primera que hace el solver, se inspecciona antes de usarla. Con un mecanismo interno y un modelo geométricamente lineal, el análisis se rechaza (un mecanismo en `U = 0` lo es durante todo el análisis); con elementos geométricamente no lineales o materiales unilaterales, que pueden ganar rigidez al deformarse, sólo se avisa. Detalle y mensajes en el capítulo de diagnóstico del manual de usuario.

**Con el backend iterativo** la segunda comprobación no es posible: un método de Krylov no factoriza y no tiene pivotes, y distinguir un autovalor nulo de uno muy pequeño exigiría una precisión que no da de forma fiable. El análisis estático lo avisa una vez, con la manera de comprobarlo (análisis modal con densidad, o el solver directo).

## Inercia de la tangente aceptada (ADR 0045)

En los análisis estáticos no lineales, Solidum cuenta en cada paso confirmado los autovalores negativos de la tangente reducida aceptada, $\mathbf T^\top\mathbf K_T\mathbf T$ (la del iterado convergido, antes de confirmar el paso). Por la ley de inercia de Sylvester es el número de pivotes negativos de una factorización simétrica $\mathbf L\mathbf D\mathbf L^\top$, que hace `LDLTSolver` con uno de dos motores, el de la familia del backend del Newton:

- **Pardiso** (`mtype = −2`, Bunch-Kaufman) en un handle propio, distinto del del Newton, sobre el triángulo superior con la diagonal completa;
- **SuperLU** en modo simétrico sin pivoteo, cuando el Newton usa LU o Cholesky.

El conteo es **comprobado o nada**: sólo se acepta si dos resoluciones de control con la factorización tienen un error hacia atrás normado sin escalar de 10⁻¹⁰ o menos (y, en Pardiso, si no perturbó ningún pivote; en SuperLU, si no pivotó por filas). «Indeterminado» (el equilibrio está en un punto crítico o la tangente es singular) se decide en dos etapas, como los mecanismos de la red de seguridad: un pivote menor que `10⁻⁸` de su diagonal es sólo un filtro; si salta, se calcula con la misma factorización el autovalor más cercano a cero de la tangente escalada por su diagonal (no depende de las unidades), y el paso es «indeterminado» sólo si ese autovalor no se distingue de cero frente al error real de la factorización en esa dirección: `|μ| ≤ 10·ρ`, con ρ el residuo del par propio, que se calcula con un producto matriz-vector y no depende del tamaño del modelo. Si no, vale el conteo. El filtro solo se disparaba en falso con mallas finas de vigas, con Pardiso en milímetros y con contrastes de rigidez grandes. Con el backend iterativo no se cuenta: su memoria debe seguir proporcional al modelo.

Esta factorización es aparte de la del Newton: el Newton y sus resultados no cambian. Cuesta una factorización por paso aceptado, sólo si la tangente es simétrica y consistente (medido: 20 ms por paso en una viga de 8 500 incógnitas con Pardiso, un 12 % del análisis), y ninguna si la tangente no cambió desde el paso anterior.

## Fallback automático SPD → LU

Si en algún paso `K` deja de ser positiva definida (paso a régimen postcrítico, daño con reblandecimiento), Cholesky lanza `CholeskyNotPositiveDefiniteError`. Los tres solvers no lineales lo capturan y reinstancian el backend con LU general para el resto del análisis. La transición es silenciosa — solo se imprime un mensaje informativo en stdout.

Esto significa que **forzar Cholesky desde YAML como diagnóstico nunca rompe el análisis**: si la matriz se vuelve incompatible, el sistema se autocorrige.

## Factorización reusable y Newton modificado

La interfaz expone `solver.factorize(K)` que retorna un objeto `FactorizedSolver` con `solve(b)` reutilizable. Habilita:

- **Factorización reutilizada con la matriz idéntica** (ADR 0040, automática): el corrector de Newton compara la matriz de cada iteración con la última que factorizó, bit a bit, y si es la misma reutiliza la factorización. Con IMPL-EX o con material elástico la tangente no cambia dentro del paso (ni entre pasos elásticos) y se factoriza una vez; con daño implícito, plasticidad o giros grandes la matriz cambia y se factoriza como siempre. Con los solvers directos los resultados no cambian (es la misma factorización); con `linear_algebra: iterative` el solver reutilizado conserva lo que aprendió de la matriz (si pasó de gradiente conjugado a MINRES), y la solución cambia dentro de su tolerancia.
- **Análisis simbólico reutilizado en Pardiso** (ADR 0040): dentro de un mismo análisis, Pardiso repite sólo la factorización numérica mientras el patrón de la matriz no cambie (factorizar pasa de 73 a 6 ms en el caso anterior). Como el análisis de Pardiso también reescala la matriz según sus valores, la solución cambia en el último dígito (≤ 4·10⁻¹⁵ relativo en los desplazamientos, sin acumularse con los pasos), lo mismo que varía entre dos corridas con varios hilos. Si la matriz resulta singular o casi (un mecanismo: Pardiso perturba algún pivote), el análisis deja de reutilizar el análisis simbólico hasta terminar, para que el diagnóstico de la red de seguridad sea el de siempre. Con las dos medidas y la reducción por submatriz, el paso de la viga de Petersson con Quad8 (25 108 incógnitas, IMPL-EX, Newton estándar) bajó de 0,26 a 0,08 s.
- **Newton modificado**: el `NonlinearSolver` admite el parámetro `freeze_tangent_after_iter: int` que congela la factorización tras N iteraciones del paso. Útil cuando la tangente cambia poco y el coste dominante es la factorización (con una tangente que no cambia ya no hace falta: la reutilización anterior es automática).
- **Dinámica implícita lineal** (ADR 0009 fase 3): el `NewmarkSolver` factoriza una sola vez la matriz efectiva `A_eff = M + γΔt · C + βΔt² · K` al inicio del análisis y reutiliza la factorización en cada paso temporal. Con `Δt` constante y problema lineal, los cientos o miles de pasos del análisis se reducen a sustituciones triangulares baratas. Es el mismo `FactorizedSolver` del despachador.
- **Análisis futuros** (pandeo lineal, dinámica implícita no lineal con factorización congelada entre pasos cuando la tangente cambia poco) reutilizan la misma interfaz sin extensiones adicionales.

Ejemplo YAML:

```yaml
solver:
  type: NonlinearSolver
  num_steps: 10
  tol: 1.0e-8
  freeze_tangent_after_iter: 2
```

## Override desde YAML — herramienta de diagnóstico

Solo en caso de necesidad de *diagnóstico* o *benchmarking*, el bloque `solver` admite el campo opcional `linear_algebra`:

```yaml
solver:
  type: LinearSolver
  linear_algebra: auto         # default; el despachador decide
  # linear_algebra: cholesky   # forzar Cholesky (requiere scikit-sparse)
  # linear_algebra: pardiso    # forzar Pardiso (requiere pypardiso)
  # linear_algebra: iterative  # solver iterativo; ver sección propia
  # linear_algebra: lu         # forzar LU (siempre disponible)
  # linear_algebra: ldlt       # el Newton se resuelve con LU, con un aviso (ADR 0045)
```

**Cuándo usar el override:**

- Comparar tiempos entre Cholesky y LU en un mismo problema.
- Forzar LU si se sospecha un bug en la auto-detección de simetría tras añadir un material nuevo.
- Reproducir un caso de regresión bit-a-bit con un backend específico.

**Cuándo NO usarlo**: como parte del setup habitual de un caso de análisis. No es decisión de modelado; el default `auto` cubre todos los regímenes correctamente.

## Backends opcionales: por qué importan

En un análisis grande, **la factorización del sistema es el cuello de botella**, no el ensamblaje. Medido sobre un análisis no lineal completo de `Hex8 15³` (12 288 grados de libertad): el 97 % del tiempo se va en factorizar y el 1 % en ensamblar (ADR 0017). La razón de fondo es el **relleno** (*fill-in*): al factorizar, `L+U` tiene muchos más no-ceros que `K`, y la proporción empeora con la talla — de ×10 a 4 000 grados de libertad a ×42 a 53 000 —, llevándose por delante tiempo y memoria.

Los backends opcionales atacan exactamente eso. Sin ellos Solidum funciona igual, con SuperLU; con ellos los modelos grandes dejan de ser inviables.

### Pardiso — recomendado (`pip install solidum-fem[fast]`)

```bash
pip install solidum-fem[fast]
```

Intel MKL Pardiso: factorización **multihilo** con reordenamiento por **disección anidada**. Trae binarios para Windows, Linux y macOS, así que no necesita compilador. Medido (16 hilos), resolviendo el sistema de `Hex8 n³`:

| Malla | Grados de libertad | SuperLU | Pardiso | Aceleración |
|---|---:|---:|---:|---:|
| Hex8 10³ | 3 993 | 0,47 s | 0,10 s | ×4,7 |
| Hex8 15³ | 12 288 | 3,24 s | 0,27 s | ×12 |
| Hex8 20³ | 27 783 | 18,32 s | 0,78 s | ×23,5 |
| Hex8 25³ | 52 728 | 110,10 s | 1,97 s | ×56 |

La aceleración **crece con el tamaño**, que es donde hace falta. Sobre el análisis no lineal completo de `Hex8 20³` (5 pasos): 212 s → 9,8 s. La solución es la misma a precisión de máquina (`1e-16` relativo en el campo de desplazamientos).

### Cholesky / CHOLMOD (`scikit-sparse`)

```bash
conda install -c conda-forge scikit-sparse
```

Sólo aplica a matrices simétricas y positivas definidas, pero ahí explota la simetría y es la mejor opción. En Windows requiere Visual Studio para compilar, de ahí que la vía práctica sea `conda` y no `pip`. En Linux, `pip install solidum-fem[cholmod]` lo compila contra la SuiteSparse del sistema (`apt-get install libsuitesparse-dev`; la versión 0.5 de scikit-sparse exige SuiteSparse 7.4 o posterior). El backend admite las dos generaciones de su API, la 0.4 y la 0.5, que cambió la interfaz de la factorización.

Instalado cualquiera de los dos, el despachador empieza a usarlo automáticamente — sin tocar YAML, sin recompilar, sin reescribir specs.

Sin ninguno, el despachador usa SuperLU y sólo avisa cuando cuesta: si una factorización tarda más de 1 s (`SLOW_FACTORIZATION_SECONDS`, decisión del usuario del 2026-11-24), recomienda una vez por proceso `pip install pypardiso`. Si el usuario pidió `linear_algebra: lu`, no. Antes avisaba en toda matriz simétrica definida positiva, también en un modelo de pocos nudos, y recomendaba CHOLMOD con `conda`.

## Solver iterativo — a petición (ADR 0018)

Los tres backends anteriores son **directos**: factorizan la matriz y resuelven por sustitución. El cuarto es **iterativo**: no factoriza, sino que aproxima la solución por iteraciones de Krylov hasta una tolerancia. Es la misma división que ofrecen ANSYS (`SPARSE` frente a `PCG`) y Abaqus (*direct* frente a *iterative*), y con el mismo criterio de uso: el directo por defecto, el iterativo como opción que se pide expresamente.

```yaml
solver:
  type: NonlinearSolver
  linear_algebra: iterative          # precondicionador automático (AMG si hay pyamg)
  # linear_algebra: iterative:amg    # multimalla algebraico (requiere pyamg)
  # linear_algebra: iterative:jacobi # diagonal (diagnóstico)
  # linear_algebra: iterative:none   # sin precondicionador
```

**Para qué sirve.** No para ir más rápido en modelos medianos: por debajo de ~10⁵ grados de libertad Pardiso gana. Sirve para que **quepan los modelos grandes**. Un directo guarda los factores de la matriz, que ocupan un múltiplo creciente de ella (×14 a 26 000 grados de libertad, ×25 a 200 000); el iterativo ocupa un múltiplo constante (×4,2). Medido sobre `Hex8 n³`:

| Grados de libertad | Pardiso | Iterativo (CG + AMG) | Memoria pico Pardiso | Memoria pico iterativo |
|---:|---:|---:|---:|---:|
| 26 460 | **0,70 s** | 1,43 s | 313 MB | ~92 MB |
| 86 490 | 4,29 s | 4,55 s | 1,46 GB | ~312 MB |
| 201 720 | 17,6 s | **10,2 s** | 4,43 GB | **~740 MB** |

**Cómo elige el método.** Automáticamente, según la matriz:

- **CG** (gradiente conjugado) si es simétrica y definida positiva — el caso habitual.
- **MINRES** si es simétrica pero indefinida (arc-length cerca de un punto límite, ablandamiento). El cambio es automático: CG detecta la curvatura negativa y cede el paso.
- **Solver directo** si no es simétrica (Drucker-Prager no asociado, cargas seguidoras), con un aviso. CG y MINRES exigen simetría, igual que en los programas comerciales.

**El precondicionador AMG** (multimalla algebraico) es lo que hace útil al iterativo: el número de iteraciones queda en 10-15 **sin importar el tamaño del modelo**. Para funcionar en elasticidad necesita los **modos de cuerpo rígido** del modelo (traslaciones y rotaciones), que Solidum calcula a partir de las coordenadas y los grados de libertad, sin que el usuario haga nada. Sin ellos AMG es peor que no precondicionar.

**Precisión.** El iterativo se detiene cuando el residuo verdadero `‖b − K·x‖` baja de `10⁻¹⁰·‖b‖`, cinco órdenes por debajo de la tolerancia del Newton. En un análisis no lineal el resultado coincide con el del directo; en uno lineal, la diferencia medida es del orden de 10⁻¹¹. Si no alcanza la tolerancia, **el análisis se detiene con un mensaje que dice por qué** (iteraciones, residuo alcanzado, qué hacer): nunca devuelve una solución a medias.

**Cuándo no usarlo.** Igual que advierten los manuales de ANSYS y Abaqus: en modelos mal condicionados —láminas, vigas muy esbeltas, elementos muy distorsionados, penalizaciones rígidas (discontinuidades embebidas como las del módulo de usuario `discontinuities`, cohesivos)— el iterativo converge mal o no converge. Ahí el directo es la herramienta.

### Instalar AMG (`pyamg`)

```bash
pip install solidum-fem[iterative]
```

Trae binarios para Python 3.10–3.14 (pyamg 5.4.1). En **Python 3.15 sobre Windows** todavía no hay binarios y pip lo compila, lo que requiere Visual Studio con el toolset de C++. Si aun teniéndolo pip responde *"Unable to find a compatible Visual Studio installation"*, la causa suele ser que la carpeta del instalador de Visual Studio no está en el `PATH`; añadirla durante la instalación lo resuelve:

```bash
PATH="/c/Program Files (x86)/Microsoft Visual Studio/Installer:$PATH" pip install pyamg
```

Sin `pyamg`, el iterativo funciona sin precondicionador (del orden de cientos de iteraciones por resolución en elasticidad) y avisa una vez.

