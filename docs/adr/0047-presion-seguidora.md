# ADR 0047 — Presión seguidora en los sólidos de Lagrangiano total

- **Estado**: aceptado (2026-12-18); pasos 0 y 1 implementados el mismo día (ver «Implementado: paso 1»), pasos 2 a 5 pendientes. Primer borrador revisado el mismo día por `arquitecto-solidum` («cambios antes de programar»: `informes/arquitecto/revision_plan_adr0047_2026-12-18.md`, G1–G4, M1–M8, B1–B6) y por `teorico-solidum` («consistente con observaciones»: `informes/teorico/revision_adr0047_2026-12-18.md`); reescrito, segunda lectura del arquitecto «cambios menores, sin otra revisión» (`informes/arquitecto/revision_adr0047_reescrito_2026-12-18.md`, N1–N10), atendidos en este texto. Decisiones del usuario del mismo día: Q1, U1 y U2. Es el paso 4 del ADR 0046.
- **Fecha**: 2026-12-18
- **Física**: spec `docs/specs/Quad4TL.md` §4, §5 y §12 (fórmulas de $\mathbf f$ y $\mathbf K_L$, cuadratura exacta, coordenadas relativas, criterio estructural de simetría), revisada por el teórico el 2026-11-29 y el 2026-12-18. Decisiones del usuario: seguidora por omisión en los TL, `follower: false` para la muerta y tangente completa (2026-11-29, decisión 6); campo $p$ evaluado en la posición de referencia (Q1, 2026-12-18); linealización en el estado base de los análisis de rigidez fija (Q4, Q6 y Q16; ADR 0048).
- **Alcance**: `core/load_vector.py`, `core/follower_load.py` (nuevo: el tipo de la carga con parte seguidora y su álgebra), `math/follower_pressure.py` (nuevo: la física; regla de reparto, tipo y álgebra en `core` y física en `math`), `math/distributed_loads.py` (la regla única de las caras), `elements/solid_tl/_shared.py` (datos de la cara), `math/assembly.py`, los problemas de `nonlinear.py`, `arclength.py`, `indirect_displacement.py`, `newmark.py`, `central_difference.py`, `corrector.py`, `stages.py`, `stability.py`, `_shared.py` (simetría, `continue_from`, `external_load`, `TransientTrace`), `math/solvers/linearization.py`, `linear.py`, `perturbation.py`, `modal.py`, `harmonic.py`, `response_spectrum.py`, `entry.py`, `results.py` (`SolveResult`, `TransientResult`), `utils/yaml_loads.py`, `utils/yaml_parser.py`, `utils/output_writer.py`, `utils/vtk_exporter.py`, el barrido de solvers y el módulo de usuario `dissipation_control` (su declaración).
- **Extiende**: ADR 0027 (`LoadVector`), ADR 0026 y 0029 (etapas y continuidad), ADR 0015 (corrector), ADR 0003 (despachador), ADR 0045 (inercia de la tangente), ADR 0048 (base de linealización), ADR 0023 (cargas del YAML), ADR 0038 (reacciones y trabajo), ADR 0040 (fuerzas del paso confirmado).
- **Inventario**: los 14 grupos de sitios del hallazgo G3 de la revisión del plan del ADR 0046 y 15 sitios nuevos, con `ruta:línea` al 2026-12-18: `informes/analisis/inventario_carga_fija_2026-12-18.md`.

## Contexto

Hoy toda carga mecánica es un vector fijo por factor: $\mathbf F_{\text{ext}} = \mathbf F_c + \lambda\,\mathbf F$. Lo suponen el residuo y la tangente de cada problema, el arco ($\partial\mathbf R/\partial\lambda = \mathbf F$), las etapas, el resultado (`SolveResult.F_applied`), las reacciones, `External_Forces`, el monitor de estabilidad, el despachador de simetría (que sólo mira elementos y materiales) y la base de linealización del ADR 0048. La presión seguidora actúa sobre la cara deformada: $\mathbf F_{\text{ext}}(\mathbf U) = \mathbf F_{\text{fija}} + c\,\mathbf f(\mathbf U)$, con su rigidez de carga $\mathbf K_L = -\partial\mathbf f/\partial\mathbf U$, no simétrica en general. Hasta este ADR, una presión sobre una cara TL es error salvo `follower: false` (ADR 0046, punto 8).

La revisión del primer borrador midió que guardar la parte seguidora como un canal más de un `LoadVector` (subclase de `ndarray`) la pierde sin aviso: `np.asarray(F)`, `np.array(F, dtype=float)` y `F.view(np.ndarray)` no pasan por ningún gancho de numpy, y hay al menos 11 sitios así; uno de ellos, el transitorio del YAML, correría en vibración libre con sólo presión (G1). Y que la carga entra por cinco vías, no por una (G2).

## Decisión

### 1. La carga con parte seguidora es un tipo propio, que no es un arreglo

- **`FollowerPressure`**: los datos de la parte seguidora. Su disposición (`FollowerLayout`, compartida, sin copias) guarda, por cada grupo de caras con el mismo número de nodos y la misma regla (bordes de 2 y 3 nodos; caras Tri3, Tri6, Quad4, Quad8, Quad9), el id del elemento, el índice de su cara, los ids de sus nodos, las coordenadas de referencia relativas al primer nodo de la cara, $N$, $\partial N$ y los pesos (por $t_0$ en 2D). La carga guarda **$p$ en cada punto de la regla**: como $p$ se evalúa en la posición de referencia (Q1), se calcula una vez al construirla, y combinar dos cargas es combinar sus valores de $p$ por punto, con la unión de disposiciones del ADR 0027 (clave: elemento y cara).
- **`FollowerLoad`**: parte fija (`LoadVector`, con sus cargas equivalentes) más parte seguidora (`FollowerPressure`). **No es un `ndarray`**: `__array__` y `__getitem__` lanzan, y `__array_ufunc__` implementa sólo el álgebra y lanza para todo lo demás, siempre con el texto «esta carga tiene presión seguidora: evalúela en un estado (`…`) o tome su parte fija (`F.fixed`)» (con `__array_ufunc__ = None` numpy daría un `TypeError` críptico; segunda lectura, N6). Tiene el álgebra del ADR 0027 con `FollowerLoad`, `LoadVector`, `ndarray` y escalares (`+`, `−`, `a·F`, `F/a`); copia, `deepcopy` y serialización conservan las dos partes. *Medido* por el arquitecto: con un objeto así lanzan las 13 operaciones de arreglo probadas y sólo pasa el álgebra.
- **Sin parte seguidora todo sigue siendo `LoadVector`**, bit a bit: los análisis de hoy no ven el tipo nuevo.
- **Predicados únicos** (N4, N7), en lugar de `isinstance(…, LoadVector)` y de `np.any(np.asarray(F))`: `is_load(F)` («es una carga»: `LoadVector` o `FollowerLoad`) y `has_load(F)` («¿hay carga?», con parte fija no nula o parte seguidora con algún $p \ne 0$). `equivalent_loads_of` y `as_load_vector` entienden el tipo nuevo (las cargas equivalentes de `F.fixed`): sin esto, un modelo con presión seguidora y marcos con peso propio o carga de línea descontaría cargas equivalentes equivocadas en las fuerzas de extremo, sin aviso, porque esos sitios no usan la carga como arreglo (`results.py:1259-1297`, `_shared.py:766-781`, `perturbation.py:85-87`, `output_writer.py:547, 574, 694-695`, `entry.py:198`). Los usan el filtro del transitorio del YAML (`yaml_parser.py:2200, 2237`) y el aviso (e1) (`linearization.py:303`).
- Por qué no un canal del `LoadVector` como las cargas equivalentes: allí el canal son metadatos con respaldo (si se pierden, se pierden las fuerzas internas de extremo, y hay aviso); aquí el canal **es** la carga.
- **Evaluación**: `f(U)` y los bloques de $\mathbf K_L$ por cara salen de una sola función vectorizada por grupo en `math/follower_pressure.py`, con las fórmulas de la spec §12 y los desplazamientos relativos $(\mathbf X_a - \mathbf X_1) + (\mathbf u_a - \mathbf u_1)$. La geometría de la cara se evalúa una vez por $\mathbf U$ y se contrae con la $p$ de cada término (B2). Los grados de libertad globales salen de la numeración vigente del ensamblador (clave completa de su topología, M3), no se guardan en la carga. Coste *medido* por el arquitecto con numpy: 0.35–0.54 µs por borde 2D (≈10 % del ensamblaje de 4096 `Quad4TL` con toda su frontera cargada) y 3.1 µs por cara Quad4 3D (+13 % a ×3.4 del ensamblaje de 10⁴ `Hex8TL` según cuánta superficie se cargue). No hace falta kernel compilado en el paso 1; el disparador es el primer caso 3D de pared delgada de la escalera de validación.

### 2. Contrato del elemento: datos de la cara, no fórmulas

- La base `TotalLagrangianSolid` ofrece `follower_surface_data(kind, index)` (`kind` ∈ {`edge`, `face`}): nodos locales, $N$, $\partial N$, pesos y factor de espesor, construidos con lo que el padre ya declara para las cargas muertas (`EDGE_NODES` y la interpolación de Lagrange del borde; `FACE_NODES`, `_FACE_N_FN`, `_FACE_DN_FN`, `_FACE_QUADRATURE`). Un elemento TL N+1 tiene presión seguidora sin escribir nada.
- `compute_edge_follower_pressure(edge, p, u_e)` y `compute_face_follower_pressure(face, p, u_e)` → `(f, K_L)`, para pruebas y para el API de Python, llaman a la misma función del punto 1 (contrato «misma función»).
- **Una sola función decide quién la admite**, `supports_follower_pressure(element)` (el elemento ofrece `follower_surface_data`), y la usan el YAML, el API y los barridos (B5). Un barrido exige que todo elemento `GEOMETRICALLY_NONLINEAR` con cargas de cara la admita y que ninguno de cinemática lineal la admita.
- Las reglas de borde (Gauss de 3 puntos) y de cara de hoy (`2x2`, `3x3`, `tri_3`, `tri_6`) integran exacto el grado $2p-1$, $3p-1$ y $3p-2$ (spec §12); un barrido lo comprueba para cada TL registrado.

### 3. Ensamblaje con cargas

- Método nuevo `Assembler.assemble_loaded_system(U, terms)`, con `terms = [(carga, coeficiente), …]`, que devuelve un resultado con nombres `(K, F_int, forces)`: `K = K_T + Σ c_i·K_L,i(U)`, sumada sobre el patrón COO en caché (cada cara es de un elemento: sus entradas caen en el bloque de ese elemento, sin patrón nuevo ni análisis simbólico nuevo; ADR 0040), y `forces[i]` la carga $i$ evaluada en $\mathbf U$. `assemble_non_linear_system` no cambia (B1: 187 usos en pruebas, ejemplos y manuales).
- `Assembler.load_stiffness(U, terms)` da sólo $\Sigma c_i\mathbf K_{L,i}$ sobre el mismo patrón, para la captura de la base (punto 7).
- Los índices de dispersión se guardan en caché con la clave completa de la topología del ensamblador (incluye `batch` y `parallel`; M3). **La carga evaluada no se guarda en caché por $\mathbf U$** (M7): cada consumidor evalúa la que le corresponde.
- Sin `FollowerLoad` entre los términos, el resultado es el de `assemble_non_linear_system` bit a bit.
- Con una base de linealización instalada (ADR 0048), `assemble_loaded_system` con parte seguidora es **error** (N9): mezclaría elementos linealizados con $\mathbf K_L(\mathbf U)$; los análisis de rigidez fija usan el operador de su base (punto 7).
- Queda anotado (B6): la localización de mecanismos de la red de seguridad (`model_checks.py`, ADR 0019) usa bloques de elemento sin $\mathbf K_L$, mientras la factorización que inspecciona sí lleva $\Delta\lambda\,\mathbf K_L$. Se atiende cuando un caso lo pida.

### 4. Los problemas de Newton

El estado del protocolo `NewtonProblem` pasa de `(K, F_int)` a `(K, F_int, F_ext(U))`; el monitor y el corrector siguen leyendo `state[0]` y `state[1]`. El coeficiente de cada término es su factor de carga; la ponderación $(1+\alpha)$ de HHT ya la aplica el jacobiano del problema a todo `state[0]` (`newmark.py:382-384`).

- **Newton incremental**: residuo `F_ext(U) − F_int`.
- **Arco y control indirecto**: dos términos, $\mathbf F_c$ y $\mathbf F$, porque $\partial\mathbf R/\partial\lambda = \mathbf F(\mathbf U)$ (con $\mathbf R = \mathbf F_{\text{ext}} - \mathbf F_{\text{int}}$): `du_t = K⁻¹·F(U)`, `path_direction`, el predictor y el primer Δl la usan evaluada en el estado del que parten (con $\mathbf F(\mathbf 0)$ el control de un desplazamiento no converge, *calculado* por el teórico). Si la restricción se escala con ‖F‖, con un valor fijo por paso.
- **Newton-Newmark**: carga del instante evaluada en $\mathbf U_{n+1}$; la tangente efectiva lleva $\mathbf K_T + \mathbf K_L$.
- **Newton-HHT**: $(1+\alpha)\,\mathbf F_{\text{ext}}(\mathbf U_{n+1}, t_{n+1}) - \alpha\,\mathbf F_{\text{ext}}(\mathbf U_n, t_n)$, con la segunda **evaluada y guardada en el paso confirmado** (con el vector sin evaluar el error se estanca en 1.2e-2 en lugar de bajar con orden 2, *calculado*); el término $-\alpha$ no entra en la tangente.
- **Aceleración inicial** (Newmark y HHT, `rhs0`): con $\mathbf F_{\text{ext}}(\mathbf U_0, t_0)$ evaluada.
- **Diferencias centrales**: la aceleración usa $\mathbf F_{\text{ext}}(\mathbf U_{n+1}, t_{n+1})$; no necesita $\mathbf K_L$.
- **Calibración y fuerza de referencia del criterio de convergencia**: la norma de la carga evaluada en el $\mathbf U$ con que empieza el análisis, una vez (‖f(U)‖/‖f(0)‖ = 0.9998 tras una vuelta completa en N1.1, *calculado*).

### 5. Simetría: una función, por término, rehecha cuando cambian la carga o los apoyos

- **Una sola función**, `asymmetric_component(domain, constraint_set, terms) → causa | None`, generaliza la de hoy (elementos y materiales) con las cargas. Aplica el criterio estructural de la spec §12 **a cada término con factor propio, ya combinado** ($\mathbf F_c$ entero y $\mathbf F$ entero; M1): así el veredicto no depende de $\lambda$. En 3D exige $p$ constante en cada cara y la regla por arista de las direcciones libres; MPC o apoyos en ejes no globales ⇒ no simétrica. Vive en `math/follower_pressure.py` (el criterio) y en `_shared.py` (la agregación), con caché en el ensamblador por (topología, huella de restricciones, términos de carga).
- **Clave de la caché** (N5): la de un término es su disposición (de vida larga) más un resumen de sus valores de $p$ y su coeficiente, o una referencia débil como la caché de uniones del ADR 0027; nunca el `id()` de un objeto efímero (`F_func(t)` y `F_c + λ·F` crean uno por paso y `id` se reutiliza).
- **El corrector** la consulta antes de cada factorización fresca; `set_symmetric(flag)` sólo actúa si el veredicto cambia (suelta el backend y las factorizaciones guardadas). `release` no la toca. Los términos le llegan por un método **obligatorio** del protocolo `NewtonProblem` (en `_PROTOCOL`), `load_terms()`, sin valor por omisión: un problema N+1 que no lo defina falla al construirse en lugar de declarar «sin cargas» en silencio (N5). Así no importa que en el YAML el solver se construya antes que las cargas, ni que los apoyos cambien por etapa o entre iteraciones.
- **El monitor de estabilidad** (ADR 0045) la lee en cada paso aceptado: con tangente no simétrica la inercia queda «sin evaluar», como hoy con un material no asociado.
- Los análisis de rigidez fija usan la misma función (punto 7).
- Una decisión por tolerancia sobre la matriz sería ciega: en la columna de Beck la asimetría es 4e-5 de ‖K‖ y cambia la física por completo (*calculado* por el teórico).

### 6. Declaración por solver y guardas en cada vía de entrada

- Cada solver declara **en su propio cuerpo** `FOLLOWER_LOADS` (booleano; `None` en el térmico). El barrido lo exige con `"FOLLOWER_LOADS" in cls.__dict__`, también en los solvers de módulos de usuario (M5): una subclase que no lo declare no hereda el `True` de su padre.
- Una función única, `follower_mode(solver)` → «sigue», «linealiza» o `None`, sale de la declaración y de `fixed_stiffness(solver)`: con `FIXED_STIFFNESS` falso la carga **sigue** a la cara (punto 4); con verdadero se **linealiza** en el estado base (punto 7).
- **Guardas, una por vía de entrada de la carga** (G2): (a) `solve(F, constant_load)` de los estáticos, en un sitio genérico (el envoltorio `releases_corrector` de los solvers con corrector, y `LinearSolver`, que no lo tiene), no dentro de cada `solve`, para que un solver N+1 o de módulo de usuario no tenga que acordarse (N8); (b) `external_load()`/`_external_load` de los transitorios, en cada llamada (cubre `F_func(t)` y la carga constante de `continue_from`); (c) la amplitud del armónico; (d) `start_analysis`/`resolve_linearization_base`, con la carga de la base (cubre modal y espectral, que no reciben carga). Con `follower_mode` `None`, error con el texto del ADR. Con el tipo del punto 1, además, cualquier sitio olvidado falla en voz alta.
- **Base capturada con presión seguidora, hasta el paso 4** (N1): su rechazo es una condición propia de `capture_base`/`resolve_linearization_base`, independiente de la declaración del solver. Sin ella, `LinearSolver` (que declara `True` desde el paso 2 por la base virgen) o un integrador lineal (desde el paso 3) sobre una etapa con presión resolverían con una base sin $\mathbf K_{\text{load}}$ y la carga sin linealizar, sin aviso.
- El arco por disipación del módulo de usuario declara `False` (hoy heredaría el `True` del arco); ya rechaza los elementos `GEOMETRICALLY_NONLINEAR`.
- Diferencias centrales: sus dos modos entran en el mismo commit (M5).

### 7. Análisis de rigidez fija: la carga se linealiza en el estado base

Es la regla de Q4, Q6 y Q16 (ADR 0048) aplicada a la carga, verificada por el teórico:

- **Base virgen** ($\mathbf u_b = \mathbf 0$, $\lambda_b = 0$): la presión actúa como muerta, $\mathbf f(\mathbf 0)$, porque $\lambda\,\mathbf K_L\,\mathbf u$ es de segundo orden (error ∝ λ frente al no lineal, igual que con $\mathbf K_0 + \lambda\mathbf K_L(\mathbf 0)$, *calculado*). En un análisis lineal la presión sobre un TL da lo mismo que sobre su padre.
- **Base capturada** tras una etapa no lineal (estática o transitoria) con carga $\mathbf F_b$ de coeficiente $c_b$ (en un transitorio, la definición del último instante con $a(t_\text{final})$): `LinearizationBase` guarda la $\mathbf K$ de los elementos **sin cambio** y aparte $\mathbf K_{\text{load}} = c_b\,\mathbf K_L(\mathbf u_b)$. El **operador** $\mathbf K + \mathbf K_{\text{load}}$ es el de **todo uso de sistema** (N2): factorización, autovalores, términos de Dirichlet (`F_dir = Tᵀ·K·g` en `linear.py`, `reduce(K_t, dF, g_start)` en `perturbation.py`, `base_constant` en `_shared.py`), `K_global` de `start_analysis` y el recuento del aviso (f); la base lo ofrece con un acceso propio y `perturbation.py` separa su variable `K_t` en los dos papeles. $\mathbf K$ sola sólo en la fuerza interna linealizada: $c_b\,\mathbf K_L\,\Delta\mathbf u$ es carga, no fuerza interna (no deriva de un potencial), así que $\mathbf F_{\text{int,lin}} = \mathbf F_{\text{int}}(\mathbf u_b) + \mathbf K\,\Delta\mathbf u$ y se conserva el invariante que hoy prueba `tests/test_linearization_time_branch.py` (G3). Sin esto, una perturbación con desplazamiento impuesto sobre una etapa con presión perdería $\mathbf K_{\text{load}}\,\Delta\mathbf g$.
- **Carga reportada** por un análisis de rigidez fija: la de la base, linealizada, $\mathbf F_b(\mathbf u_b) - \mathbf K_{\text{load}}\,\Delta\mathbf u$; una carga nueva (perturbación, armónico, integrador lineal) que sea presión seguidora, $\mathbf f(\mathbf u_b)$, sobre la cara deformada de la base; con base virgen, $\mathbf f(\mathbf 0)$. Nunca $\mathbf f(\mathbf U_\text{final})$. Las dos piezas son necesarias: sin $\mathbf K_{\text{load}}$ queda un 6 % de error que no baja con la carga, y con $\mathbf f(\mathbf 0)$ un error de orden 7 (*calculado*).
- La clave de reutilización de una base capturada incluye su carga (B4). El amortiguamiento de Rayleigh no lleva $\mathbf K_{\text{load}}$ (hoy β ≠ 0 es error con TL, Q5).
- **Modal y espectral con el operador no simétrico** (U1, decisión del usuario del 2026-12-18): error con mensaje claro; con el operador simétrico según el criterio del punto 5, funcionan como hoy. El armónico (LU compleja) y los integradores lineales resuelven el operador no simétrico.

### 8. Resultados y etapas: el nombre de siempre conserva la definición

- `SolveResult.F_applied` es **la definición** de la carga aplicada, `F_constant + λ·F`: un `FollowerLoad` si tiene parte seguidora y, si no, el `LoadVector` de hoy, bit a bit (G4). Así la receta documentada para etapas desde Python (`constant_load=F_anterior`, manual de usuario) sigue dando una presión seguidora en la etapa siguiente, y usar `F_applied` como arreglo en un modelo con presión seguidora falla en voz alta en lugar de cambiar la física.
- Campo nuevo **`applied_forces`**: la carga evaluada según el modo del solver (punto 7), con la que se calculan las reacciones, `R = F_int − applied_forces` (con MPC, la misma identidad de hoy con `constraint_forces`). Sin presión seguidora vale lo mismo que `F_applied`. `F_variable` es la diferencia de definiciones.
- `TransientResult` guarda la definición de la carga del último instante (M4), para la base de un análisis que lo continúe.
- `Stage.F_const` conserva la definición (hoy `make_stage` la copia como `ndarray` y pierde hasta las cargas equivalentes); el equilibrio inicial de la etapa evalúa $\mathbf F_c(\mathbf U_0)$.
- **Etapa no lineal que continúa un estático lineal con presión seguidora**: sin caso especial (recomendación del teórico). La etapa toma la carga con su definición, seguidora desde $\mathbf U_{\text{lin}}$; el primer paso reequilibra y avisa `check_initial_equilibrium`, como hoy cuando $\mathbf U_{\text{lin}}$ no es un equilibrio del modelo no lineal. El texto del aviso para este caso va con los textos de la implementación.

### 9. Reacciones, salida y energía

- Reacciones (`SolveResult`, historia, `TransientTrace`, armónico, perturbación) con `applied_forces`. La traza recibe del solver la definición y la evaluada. El escritor no cambia la firma pública de `step_callback(step, U, factor)` (N3): evalúa él mismo con la función única de evaluación, usando el modo (`follower_mode` del solver, que `entry` ya conoce, y su bandera `linearized`) y la base instalada (`assembler.linearization_base`).
- `External_Forces` del VTK: la carga evaluada según el modo en el instante escrito. El archivo de cargas de la figura `mesh` (preproceso): $\mathbf f(\mathbf 0)$ (B3; hoy, con `np.asarray`, no aparecería).
- El trabajo externo del ADR 0038 no cambia: se integra con `F_int`, que en equilibrio es la carga más las reacciones, también con una carga no conservativa (orden 2 del trapecio en N1.1, *calculado*).
- **Defecto anterior, aparte** (M8, *medido* por el arquitecto): en los transitorios del YAML, `External_Forces` sale multiplicado por t (10 N en escalón se escriben 1.25, 2.5, 3.75 y 5.0). Se corrige en su propio commit, con su prueba, antes de tocar esa salida.

### 10. YAML y API de Python

- `BoundaryLoad` gana `follower` y, si es presión, la `p` aparte (hoy se convierte enseguida en `t(x, n) = −p·n`). `get_external_forces()` devuelve un `FollowerLoad` si alguna presión es seguidora. El filtro del transitorio del YAML (`np.any(F_const)`, `yaml_parser.py:2199-2205`) pasa a «¿hay carga?», que entiende el tipo nuevo.
- `_follower_ok`: con un TL, la presión es seguidora salvo `follower: false` (deja de ser error); `follower: true` sobre cinemática lineal sigue siendo error. Errores nuevos, con texto para aprobar: una expresión de `p` con `nx`, `ny` o `nz` con presión seguidora (el término de $\partial p/\partial\mathbf n$ no está formulado; las dos lecturas, normal de referencia o actual, dan resultados distintos), y un grupo que mezcla caras TL y de cinemática lineal sin `follower` explícito.
- API de Python: la función pública `follower_pressure(...)` construye el `FollowerLoad` de una presión seguidora a partir de `(elemento, borde o cara, p)`, con `p` constante o campo de la posición de referencia. `compute_edge_traction`/`compute_face_traction` siguen siendo una tracción muerta también en los TL y su ayuda remite a `follower_pressure` (U2, decisión del usuario).

### 11. Pruebas de arquitectura

- **Barrido de «no silencio»** (G1, G2): para cada solver registrado y cada vía de entrada (`solve(F)`, `constant_load`/`previous`, `F_func`, `F_amplitude`, base), con presión seguidora, o se cumple el equilibrio con la evaluación de su modo (residuo, reacciones, `External_Forces`) o lanza con el texto del ADR. Por Python y por YAML, un modelo por `PIPELINE_KIND` (modal y espectral: comparar el operador con $\mathbf K_T + c\,\mathbf K_L$).
- El tipo nuevo: cada operación de arreglo lanza; el álgebra con `LoadVector` y `ndarray` conserva las dos partes y las cargas equivalentes; copia, `deepcopy` y serialización.
- `FOLLOWER_LOADS` en el cuerpo de cada solver; una subclase falsa del arco sin declaración propia falla el barrido.
- Sin presión seguidora, todo solver da lo de antes bit a bit; $\mathbf f(\mathbf 0)$ = `compute_*_traction(−p·n)` en cada TL.
- «Una carga seguidora sigue siéndolo en la etapa siguiente (por YAML y por la receta de Python) y en el transitorio que continúa un estático»; transitorio del YAML con sólo presión.
- Ensamblada = Σ por elemento, alternando `batch` y `parallel` (M3); tangente del sistema por diferencias finitas con dos cargas de factores distintos, **con el error relativo a ‖Σc K_L‖** (relativo a ‖K‖, la mutación «λ en las dos» pasaría: 1.9e-6 frente a 3.5e-2, *calculado*).
- Veredicto de simetría = ‖K_L − K_Lᵀ‖ medido en los grados de libertad libres (sobre $\mathbf K_L$, no sobre $\mathbf K$): los casos de las tablas del teórico, $p(\mathbf X)$ en una caja 3D, plano de simetría con desplazamiento impuesto igual y distinto, una sola dirección libre; independiente de $\lambda$ y rehecho al cambiar un apoyo.
- Base sobre una etapa con presión: rechazo hasta el paso 4 también con `LinearSolver` y los integradores lineales (N1); después, operador $\mathbf K + \mathbf K_{\text{load}}$ en todo uso de sistema (también Dirichlet: perturbación con desplazamiento impuesto, N2) con el invariante de la fuerza interna conservado.
- Caso mixto en el barrido de no silencio: presión seguidora más marcos con peso propio o carga de línea, con las fuerzas de extremo correctas (N4).
- Protocolo: un problema de Newton sin `load_terms()` falla al construirse (N5).
- Reacciones en caras cargadas apoyadas: equilibrio global con `applied_forces`.
- Piso de redondeo con X y X + 1e6 con presión seguidora.
- Mutaciones (Reglas §6): quitar la evaluación en cada consumidor y comprobar que alguna prueba falla.
- Las de aceptación de la spec que añadió el teórico (valor absoluto de la resultante y $\mathbf f = -p\,\partial V/\partial\mathbf x$ en superficie cerrada; Q1 con $p(\mathbf X)$ y traslación grande; arco por número de iteraciones; HHT por orden temporal; rigidez fija por el orden del error en la carga).
- Las pruebas de pureza no cambian.

## Orden de implementación

0. **Defecto M8** (`External_Forces` por t en los transitorios del YAML): su commit, con su prueba. **Hecho** (2026-12-18): el escritor toma la carga del instante del solver (`load_at(t)` de los solvers en el tiempo: la constante del análisis que continúa más `F_func(t)`); ahí añadirá el paso 3 la evaluación de la seguidora en el estado del instante. Daba además cero en las etapas en el tiempo y en sus ramas (*medido*). Prueba: `tests/test_output_external_forces_in_time.py`.
1. **Física y datos**: `math/follower_pressure.py`, `follower_surface_data`, `supports_follower_pressure`, `FollowerPressure`/`FollowerLoad` con su álgebra y su fallo en voz alta, el criterio de simetría; aceptación de la spec a nivel de elemento. Verificación del teórico antes del commit. **Hecho** (2026-12-18): ver «Implementado: paso 1».
2. **Estático**: `assemble_loaded_system`, Newton, arco, control indirecto, simetría en el corrector y en el monitor, etapas, `F_applied`/`applied_forces`, `run`, reacciones, salida, YAML (la guarda pasa a seguidora por omisión) y API. `LinearSolver` con base virgen ($\mathbf f(\mathbf 0)$). Las guardas de las cinco vías desde este paso: los solvers que aún no la admiten declaran `False`, y una base con presión se rechaza. Verificación del teórico; después, N1.1 y el anillo de N1.3 con `validador-solidum`.
3. **Transitorios**: Newton-Newmark, Newton-HHT, diferencias centrales (los dos modos), Newmark y HHT lineales con base virgen, y el transitorio que continúa un estático.
4. **Base capturada con presión**: $\mathbf K_{\text{load}}$, perturbación, armónico, modal y espectral (con la respuesta a U1) e integradores lineales sobre una etapa.
5. El resto de la escalera de validación.

Cada paso con sus pruebas y su commit; ningún commit intermedio deja una presión seguidora perdida, muerta o mal linealizada sin aviso.

## Implementado: paso 1 (2026-12-18)

Física y datos, sin solvers: todavía nadie construye una `FollowerLoad` fuera de las pruebas (el API público y el YAML son del paso 2), y cualquier uso como arreglo lanza.

- **Tipo** (`core/follower_load.py`): `FollowerGroup` (caras con la misma regla: elemento, cara, nodos, X absolutas y relativas, `N`, `∂N`, pesos, espesor y aristas), `FollowerLayout` (unión en caché débil, como el ADR 0027), `FollowerPressure` (p por punto) y `FollowerLoad`. Lanzan `FollowerLoadError(TypeError)` con el texto del punto 1: `__array__`, el indexado, `len`, `bool`, `@`, toda ufunc fuera del álgebra o con `out=`, los atributos públicos de un arreglo (`F.shape`, `F.copy()`, `F.view`…) y la comparación con un valor (`F == 0`). Entre cargas, `==` es identidad. Es inmutable por contrato. `F.evaluate(U, domain)` da la carga que **sigue** a la cara: es para el API de Python y las pruebas. Un análisis de rigidez fija evalúa según el punto 7.
- **Física** (`math/follower_pressure.py`):
  - `follower_group_kernel` es la única función de f y K_L. La usan el elemento (`compute_edge_follower_pressure`, `compute_face_follower_pressure`) y la evaluación global.
  - `evaluate_follower_pressure(pressure, U, dof_maps)` es la única evaluación global. Devuelve f y los bloques de K_L por grupo para que quien llama los disperse.
  - `follower_dof_maps(layout, domain)` es el único proveedor del mapa de grados de libertad, en caché en la disposición por dominio y numeración (`topology_version`, `total_dofs`, número de elementos y de nodos). El arquitecto midió que reunirlo cuesta 14.7 ms con 10⁴ caras, más que el ensamblaje (hallazgo H2). **El ensamblador del paso 2 usa estas dos funciones**: no se escribe otro camino de reunir y dispersar.
  - `build_follower_load` construye la carga; `supports_follower_pressure` decide quién la admite; `follower_asymmetry(pressure, prescribed)` aplica el criterio de §12.
- **Grupos de caras**: la clave es el contenido de la regla (`N`, `∂N`, pesos y aristas), no el nombre de sus funciones. Dos funciones de fábrica con el mismo nombre juntaban caras de reglas distintas (H1, *medido*). Las aristas de una cara se comprueban una vez contra sus funciones de forma (H6). Una cara N+1 con otra numeración es un error, no aristas equivocadas en silencio.
- **`math/distributed_loads.face_rule`**: el único lector de la regla de una cara (H7). Lo usan la tracción muerta 3D, el flujo térmico 3D y la presión seguidora.
- **`LoadVector`**: cede la operación (`NotImplemented`) a un operando con su propio `__array_ufunc__`; sin eso, `LoadVector + FollowerLoad` perdía las cargas equivalentes. Gana `is_load`/`has_load`. `equivalent_loads_of` y `as_load_vector` entienden el tipo nuevo.
- **Paso 0**: `load_at(t)` devuelve la definición de la carga, con sus cargas equivalentes (H9), y la convierte el escritor.
- **Para el paso 2 y siguientes** (revisión del arquitecto):
  - Las guardas deciden **por tipo**. Una `FollowerLoad` con p nula sigue siéndolo: con λ = 0 o a(0) = 0 el tipo no cambia a mitad del análisis.
  - Quien construye `prescribed` declara las MPC y los ejes no globales como «no simétrica». La clave del valor impuesto distingue dos nodos con el mismo valor y distinta función de carga (teórico).
  - El criterio es Python: 10.5 µs por cara, *medido* (H4). En un transitorio, el término debe conservar `(F, a(t))` para que la clave de la caché no cambie en cada paso, o hay que vectorizar el criterio.
  - El criterio se aplica a la definición del término, sin premultiplicar: el redondeo de a·p puede volver no nula una suma exacta (lado seguro, pero el veredicto dependería de λ).
  - El núcleo f + K_L de una placa de 10⁴ `Hex8TL` con la cara superior cargada tarda 30 ms, 2.1 veces el ensamblaje (*medido*): es el disparador del kernel compilado del punto 1 para la pared delgada 3D.
  - El texto de `FollowerLoadError` va con el lote de textos para el usuario.
- **Pruebas**: `tests/test_follower_load_type.py`, `tests/test_follower_pressure.py` y el barrido «admite» en `tests/test_element_contract_sweep.py`.
  - En los diez TL, *medido*: f(0) = carga muerta ≤ 8.4e-16; K_L frente a diferencias finitas ≤ 4.8e-10; regla exacta frente a una de orden alto; superficie cerrada (resultante, momento y simetría); signo y valor absoluto por Nanson; giro; escalado con t₀ y p; X + 1e6.
  - El criterio coincide con ‖K_L − K_Lᵀ‖ medida en los casos de las tablas del teórico, en caras cuadráticas, en dos sólidos pegados con ids desordenados y en mallas aleatorias.
  - Las 15 mutaciones de las dos revisiones se detectan (guiones en `informes/prototipos_2026-12-18/adr0047_paso1/` y `teorico_adr0047_paso1/`).
- **Revisiones**:
  - Teórico, «sí al commit, con cambios menores» (`informes/teorico/verificacion_teorica_2026-12-18_presion_seguidora_paso1.md`). f y K_L coinciden con su deducción independiente a 5e-15. En 3000 casos 3D y 4000 en 2D, el criterio no dio ningún «simétrica» falso. Corrigió en la spec §12 el signo del término de contorno 3D y acotó la cuadratura exacta a p constante.
  - Arquitecto, «cambios menores» (`informes/arquitecto/revision_diff_adr0047_paso1_2026-12-18.md`, H1–H9). Atendidos H1, H2, H3, H5, H6, H7, H8 y H9; H4 queda anotado arriba.

## Preguntas para el usuario (una a la vez)

- **U1. Modal y espectral sobre una etapa cuya tangente es no simétrica** por la presión seguidora (superficie abierta). **Decidida el 2026-12-18 (opción 1, «si»)**: error con mensaje claro que explica la causa (los autovalores pueden ser complejos: aleteo); con la tangente simétrica según el criterio, funciona normal; el espectral, error siempre que el operador no sea simétrico. Descartadas: la parte simétrica (en la columna de Beck da un «pandeo» en 9.86 EI/L² que no existe, frente al aleteo real en 19.97, *calculado*) y un análisis de autovalores complejos ya (pieza propia con su spec cuando un caso la pida).
- **U2. La presión en el API de Python sobre un TL**. **Decidida el 2026-12-18 (opción 1, «si»)**: `compute_edge_traction` y `compute_face_traction` son siempre una tracción muerta, también en los TL; su ayuda remite a `follower_pressure(...)`; Reglas §5 corregido. Descartado: avisar en cada llamada sobre un TL.
- **N1.1. Cómo se carga el voladizo con momento en el extremo** (validación): la presión lineal en la cara del extremo no es un momento puro (spec, `validation`): bloque rígido en el extremo con tolerancias declaradas, o sin bloque con la tolerancia θ²h/(2L) escrita en la spec.
- **Textos** de los mensajes nuevos con la implementación, como Q8: presión con `nx, ny, nz` y seguidora (los revisores recomiendan rechazarla ahora y, si se admite más adelante, con la normal de referencia), grupo mixto, solver o vía sin soporte, U1, y el aviso de la etapa no lineal que continúa un estático lineal con presión.

## Alternativas descartadas

- **Canal del `LoadVector` (subclase de `ndarray`)**, con los valores iguales a la parte fija o a $\mathbf f(\mathbf 0)$: los dos pierden la presión sin aviso en todo `np.asarray` (G1, *medido*); el primero la vuelve cero y el segundo muerta.
- **`F_applied` = la carga evaluada** y un campo nuevo para la definición (primer borrador): la receta de etapas desde Python pasaría una presión muerta a la etapa siguiente sin aviso (G4).
- **$\mathbf K_{\text{load}}$ dentro de la $\mathbf K$ de la base**: mezcla carga y fuerza interna, falsea el trabajo de la rama (+5.5 % en el caso del teórico) y rompe el invariante de la fuerza interna linealizada (G3).
- **Una fórmula por elemento**: diez copias de la misma física y sin camino vectorizado.
- **Sumar $\mathbf K_L$ fuera del ensamblador**, en cada problema: el monitor, `path_direction` y el predictor verían matrices distintas.
- **Simetrizar $\mathbf K_L$**, decidir la simetría con una tolerancia, o sobre la carga combinada $\mathbf F_c + \lambda\mathbf F$: contra la decisión del usuario (tangente completa), ciega (Beck) o dependiente de λ.
- **Simetría en el constructor** del solver: los apoyos cambian por etapa y en el YAML el solver nace antes que las cargas.
- **Caché de la carga evaluada por $\mathbf U$** en el ensamblador: no sabe qué definición evaluó (arco con dos términos, HHT en $\mathbf U_n$, escritor).
- **Evaluar la carga de HHT en $\mathbf U_{n+\alpha}$**: también de orden 2 y con la misma solución (*calculado*), pero distinta de cómo Solidum pondera la fuerza interna.

## Consecuencias

- Los análisis sin presión seguidora no cambian (bit a bit): sus cargas siguen siendo `LoadVector`.
- `pressure` sobre una cara TL deja de ser error y es seguidora por omisión, como decidió el usuario; `follower: false` sigue dando la muerta.
- Con presión seguidora, la carga no se puede usar como arreglo: hay que evaluarla en un estado o tomar su parte fija. Es el precio de que no se pierda en silencio.
- `SolveResult` gana `applied_forces`; `F_applied` conserva su significado de definición. `TransientResult` gana la definición de la carga del último instante (sus reacciones ya van en `R_history`; N10).
- Desbloquea N1.1 y el anillo de N1.3 ($q_\text{cr} = 3EI/R^3$; el teórico calculó 3.057 con un cuarto de anillo h/R = 0.04 y 32 Quad9, frente a 3.917 sin $\mathbf K_L$: el aviso de punto crítico es el que verifica $\mathbf K_L$).
