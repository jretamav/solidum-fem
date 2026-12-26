# Catálogo de solvers

> Referencia rápida de los métodos de solución implementados. Una entrada por solver. Para detalles del algoritmo → código fuente.
>
> **Corrector compartido (ADR 0015)**: los cinco solvers iterativos del programa principal (`NonlinearSolver`, `ArcLengthSolver` y su variante `IndirectDisplacementSolver`, `NewtonNewmarkSolver`, `NewtonHHTSolver`) ejecutan el mismo bucle de Newton, `NewtonCorrector` (`solidum/math/solvers/corrector.py`): un ensamblaje por iteración, criterio dual (ADR 0007), backend con preferencia Cholesky → Pardiso → LU (ADR 0003, ADR 0017), solver iterativo CG/MINRES + AMG a petición con `linear_algebra: iterative` (ADR 0018) y Newton modificado, line search y excepciones tipadas (ADR 0011). Cada uno aporta un `NewtonProblem` por paso con su residuo, su sistema tangente y su actualización, y conserva su control de paso. `solver.corrector` es la superficie de instrumentación. Las variantes de arco que sólo cambian la restricción del paso heredan su problema por paso, exportado como `solidum.math.solvers.ArcProblem`, y redefinen su método `constraint`.
>
> **Gancho de inicio de paso (ADR 0020, P5)**: los cinco solvers del programa principal que avanzan por pasos (`NonlinearSolver`, `ArcLengthSolver`, `IndirectDisplacementSolver`, `NewtonNewmarkSolver`, `NewtonHHTSolver`) invocan `Element.prepare_step(U_committed)` en cada elemento, una vez por intento de paso, con el campo convergido del paso anterior y antes del primer ensamblaje. Tras una bisección lo repiten con el mismo campo los solvers estáticos que bisecan (`NonlinearSolver`, `ArcLengthSolver` e `IndirectDisplacementSolver` en el programa principal, y `DissipationArcLengthSolver` en su módulo), así que el gancho debe ser idempotente; los dinámicos (`NewtonNewmarkSolver`, `NewtonHHTSolver`) no bisecan: un paso que no converge aborta el análisis con la excepción tipada. Es no-op salvo en los elementos que toman decisiones discretas entre pasos (hoy, la activación de la grieta en el módulo de usuario `discontinuities`). `LinearSolver` no lo invoca. Lo prueba [`test_prepare_step_hook.py`](../tests/test_prepare_step_hook.py). Un solver de un módulo de usuario que avance por pasos debe invocarlo igual (lo hace el de `dissipation_control`, al final de este catálogo).
>
> **Estabilidad del equilibrio aceptado (ADR 0045)**: en todo solver estático con rigidez actualizada (`NonlinearSolver`, la familia del arco y los de los módulos de usuario), el corrector entrega cada paso confirmado a un monitor que cuenta los autovalores negativos de la tangente reducida aceptada (si es simétrica y consistente) y compara con `small_strain_limit` las medidas de rango de los elementos corrotacionales. Avisos por transiciones; en el arco, el conteo va en la línea INFO y sólo avisa una bifurcación (el conteo cambia sin que λ cambie de sentido) o un conteo ≥ 2. Historial en `SolveResult.stability`. No cambia el Newton.
>
> **Revisión del paso convergido (ADR 0041, P9)**: los mismos solvers, a través del corrector compartido (`NewtonCorrector`), invocan `Element.revise_step(U_converged)` al converger cada intento de paso y antes de confirmarlo, sólo en puntos que se van a confirmar (en el arco, no en un paso que rebasa `max_lambda` o `control_target`). Si algún elemento cambió una decisión discreta, el intento se repite desde su iterado inicial, en cascada, hasta `MAX_STEP_REVISIONS` (después, `StepRevisionError`). La línea INFO del paso dice cuántas revisiones hubo; `n_revisions` acumula el total. `CentralDifferenceSolver` no revisa: con elementos que lo piden, el ensamblador rechaza el primer commit.
>
> **Red de seguridad de los solvers estáticos** ([ADR 0019](adr/0019-red-de-seguridad-analisis-estatico.md)): los cuatro estáticos (`LinearSolver`, `NonlinearSolver`, `ArcLengthSolver`, `IndirectDisplacementSolver`, y `DissipationArcLengthSolver` en su módulo) rechazan un mecanismo rígido antes de resolver (`MechanismError`). `LinearSolver` busca además **mecanismos internos** tras factorizar y comprueba tras resolver que la solución resuelve el sistema (error hacia atrás normado, desde el 2026-10-20; antes el residuo relativo, que rechazaba contrastes de rigidez legítimos). Desde el 2026-09-30 los no lineales buscan los mecanismos internos de la **tangente inicial** (`U = 0`), reutilizando su primera factorización: con el modelo geométricamente lineal un mecanismo interno es `IllPosedSystemError`; con elementos geométricamente no lineales (`Element.GEOMETRICALLY_NONLINEAR`) o materiales unilaterales, sólo un aviso. Desde el 2026-10-20 (decisión del usuario) un mecanismo interno no se declara por el tamaño de un pivote: un pivote pequeño frente a la diagonal (SuperLU, Pardiso y Cholesky) sólo dispara la búsqueda del modo de menor energía con la factorización existente, y es un mecanismo si ese modo no deforma ninguno de los elementos que mueve; el mensaje dice qué elementos son y, si se mueven como un sólido rígido, cómo. Con `linear_algebra: iterative`, que no tiene pivotes, se avisa una vez por análisis de que la comprobación no se hace. Los solvers dinámicos y el modal no comprueban nada de esto: ahí un modelo libre es legítimo.
>
> **Pseudo-tiempo del paso ([ADR 0034](adr/0034-pseudo-tiempo-de-los-solvers-incrementales.md), 2026-11-11)**: los solvers que avanzan por pasos declaran en cada intento el incremento de su parámetro de control, para los materiales integrados con IMPL-EX (`IsotropicDamageCrackBand2D/3D` con `integration: impl-ex`), que extrapolan su daño con la razón $r = \Delta\tau_{n+1}/\Delta\tau_n$ respecto del último paso confirmado: `NonlinearSolver`, $\Delta\lambda$; `ArcLengthSolver` e `IndirectDisplacementSolver`, la longitud de arco del paso (en el control indirecto, el incremento de la magnitud controlada), tras el predictor; `NewtonNewmarkSolver` y `NewtonHHTSolver`, el paso de tiempo del intento; `CentralDifferenceSolver`, $\Delta t$; `DissipationArcLengthSolver`, $dl$ o $\tau$ según el modo. Lo hacen con `assembler.prepare_all_steps(U, pseudo_time_increment=Δτ)` o `assembler.set_pseudo_time_increment(Δτ)`. Un solver que abre un intento sin declararlo se rechaza al confirmar el primer paso si el modelo tiene materiales IMPL-EX. `LinearSolver`, `ModalSolver`, `NewmarkSolver`, `HHTSolver` y los análisis de frecuencia no avanzan por pasos: el material ve su daño confirmado, congelado. Lo prueba [`test_damage_crack_band_implex.py`](../tests/test_damage_crack_band_implex.py).
>
> **Solvers de los módulos de usuario** ([ADR 0020](adr/0020-modulos-de-usuario.md)): van en la sección «Módulos de usuario — <módulo>» al final del catálogo. Hoy, `DissipationArcLengthSolver` (módulo `dissipation_control`).

---

## LinearSolver — solución lineal directa en un paso

- **Propósito**: resolver `K · U = F` con una sola factorización.
- **Esquema**: comprobación de mecanismo rígido (ADR 0019) → ensamblaje único → eliminación directa de DOFs prescritos (ADR 0004) → factorización por el despachador (Cholesky → Pardiso → LU; ADR 0003, 0017) → búsqueda de mecanismos internos por la energía del modo y comprobación de equilibrio (ADR 0019).
- **Parámetros**: `linear_algebra` (default `auto`; también `lu`, `ldlt` —el sistema se resuelve con LU, con un aviso; ADR 0045—, `pardiso` (con `pypardiso`), `cholesky` (con `scikit-sparse`), `iterative[:amg|jacobi|none]` (`amg` con `pyamg`), ADR 0018; sin su paquete opcional, el valor se rechaza al leer el YAML).
- **Como etapa** ([ADR 0031](adr/0031-analisis-lineales-sobre-el-estado-de-una-etapa.md) §5, decisión del usuario): con `previous=` es una perturbación lineal sobre el estado de la etapa, `K_t(u_b)·ΔU = ΔF`, con reacciones y fuerzas internas lineales; no cambia el estado (`SolveResult.perturbation`), así que varios casos sobre la misma etapa son superponibles (los casos de carga lineales sobre el estado P-Δ).
- **Errores de planteamiento**: `MechanismError` (apoyos insuficientes, con el movimiento libre descrito) e `IllPosedSystemError` (mecanismo interno, matriz singular o factorización imposible), en vez de devolver desplazamientos absurdos. Con `linear_algebra: iterative`, aviso de que un mecanismo interno que la carga no active no se comprueba.
- **Cuándo usarlo**: problemas estrictamente lineales (todos los materiales con tangente constante, sin grandes desplazamientos, sin contacto).
- **No converge / no aplica**: cualquier no-linealidad material (daño, plasticidad) o geométrica (corotacional).
- **Spec**: [docs/specs/LinearSolver.md](specs/LinearSolver.md)
- **Archivo**: [solidum/math/solvers/linear.py](../solidum/math/solvers/linear.py)

---

## NonlinearSolver — Newton-Raphson incremental con paso adaptativo

- **Propósito**: resolver problemas no lineales con control de carga, dividiendo la carga total en pasos y aplicando Newton-Raphson dentro de cada paso.
- **Esquema**:
  - Bucle externo: incrementar factor de carga `λ` desde 0 hasta 1 en `num_steps` pasos.
  - Bucle interno: Newton-Raphson con `K_t · ΔU = R = λ·F_ext − F_int`.
  - **Criterio de convergencia dual** (ADR 0007, los dos a la vez): `‖TᵀR‖ ≤ atol_force + rtol_force·max(‖F_ext‖, ‖F_int‖) + roundoff_factor·ε·‖|T|ᵀ|K||U|‖` y `‖ΔU‖ ≤ atol_disp + rtol_disp·‖U‖`, con `TᵀR` el residuo reducido del ADR 0004 (con sólo Dirichlet, el residuo en los DOF libres) y las tolerancias absolutas autoderivadas de las escalas del primer ensamblaje. El último término es el piso de redondeo (enmienda del 2026-11-27, `roundoff_factor = 10`): un residuo del orden del error con que se calculan las fuerzas internas cuenta como cero, en cualquier unidad; sin fuerzas (control en desplazamiento desde el reposo) es el único piso de fuerza. El piso está anclado al paso (segunda enmienda, `roundoff_anchor_factor = 3`): no crece con una iteración que se aleje más de 3 veces de `‖x_1‖ + ‖δx_0‖`, así que un Newton que diverge —el colapso de una estructura perfectamente plástica— no se acepta por el redondeo de sus propios desplazamientos.
  - **Adaptatividad** (`adaptive=True`): si converge en < 5 iteraciones, agranda el siguiente paso (×1.5); si no converge, biseca (÷2). Falla si `Δλ < min_delta_lambda`.
  - Tras converger un paso → `assembler.commit_all_states()` (trial → committed en todos los elementos).
  - El bucle interno es el `NewtonCorrector` compartido (ADR 0015) con el problema `_IncrementalProblem` (residuo `λ·F_ext − F_int`, reducción con el incremento de Dirichlet del paso); la convergencia no se evalúa en la iteración 0 (todo paso hace al menos una resolución).
- **Parámetros**: `convergence`, `max_iter`, `num_steps`, `adaptive`, `min_delta_lambda`, `linear_algebra`, `freeze_tangent_after_iter`, **`line_search`** (default `False`, ADR 0011), `small_strain_limit` (default 0.01, ADR 0045).
- **Cuándo usarlo**: la opción por defecto para no-linealidad material o geométrica suave (sin snap-back).
- **Cuándo activar `line_search=True`**: cuando se observe oscilación del residuo entre iteraciones (síntoma clásico: ratios alternados sin descenso monótono). Caso documentado: plasticidad perfecta con carga cerca/sobre la capacidad. **Default `False`** porque en problemas con tangente consistente cuasi-cuadrática (daño activo, plasticidad estándar) el line search rechaza pasos correctos del Newton donde el residuo sube transitoriamente — ver ADR 0011 §"Enmiendas".
- **Diagnóstico al diverger**: lanza una subclase tipada de `RuntimeError` (`OscillatingNewtonError`, `SingularTangentError`, `LoadExceedsCapacityError`, `UnknownDivergenceError`) con métricas (último ‖R‖, último ‖δU‖, factor de carga, bisecciones consumidas) y `hint` textual. Ver `solidum/math/solvers/diagnostics.py`.
- **Tangente inicial** (ADR 0019, 2026-09-30): un mecanismo interno de un modelo geométricamente lineal se rechaza antes de iterar (`IllPosedSystemError`), aunque la carga no lo active; con elementos corrotacionales o materiales unilaterales, aviso.
- **Etapas de carga** (ADR 0026): `solve(F, u0=…, constant_load=…)` o `solidum.run(..., previous=resultado)`: parte del estado de la etapa anterior con su carga constante ya aplicada; λ crece desde 0 sólo sobre `F`. Aplicar la gravedad antes de empujar.
- **Terminación y registro** (ADR 0025): `termination` (`"max_lambda"` o `"diverged"`), `completed`, `lambda_final`, `steps_done`, `n_bisections` y `U_final` (último paso convergido, también tras la excepción), reiniciados en cada `solve`; `SolveResult.termination`. Una línea `INFO` por paso convergido; iteraciones en `DEBUG`; bisecciones en `WARNING` con su motivo; `ERROR` sólo al detenerse.
- **Limitación**: con bisección adaptativa y cinemática no lineal (corotacional) puede atravesar puntos límite suaves; no atraviesa snap-back con `du/dλ < 0`. Para eso → `ArcLengthSolver`. Hallazgo de la auditoría fase A: el solver es más capaz de lo asumido históricamente (ver [`docs/auditorias/solvers_robustez_fase_A.md`](auditorias/solvers_robustez_fase_A.md)).
- **Referencia**: Crisfield, *Non-linear Finite Element Analysis of Solids and Structures*, vol. 1, cap. 9. Line search: Grippo-Lampariello-Lucidi 1986 (variante de descenso no monótono).
- **Spec**: [docs/specs/NonlinearSolver.md](specs/NonlinearSolver.md)
- **Archivo**: [solidum/math/solvers/nonlinear.py](../solidum/math/solvers/nonlinear.py)

---

## ArcLengthSolver — método de longitud de arco cilíndrico (Crisfield)

- **Propósito**: trazar curvas de equilibrio con snap-through, snap-back o pérdida de unicidad de carga, controlando simultáneamente desplazamientos y factor de carga.
- **Esquema**:
  - **Predictor tangente**: `du_t = K_t⁻¹ · F_ext_ref`; `dλ = sign · dl / ‖du_t‖`.
  - **Primer paso** (2026-09-23): se declara como fracción de la carga de referencia, `initial_dlambda` (0.1 por omisión), y el solver deriva la longitud de arco `Δl₁ = Δλ₁·‖K₀⁻¹·F_ref‖` con el predictor elástico: el primer paso lleva esa fracción de la carga en cualquier sistema de unidades. `initial_dl` fija `Δl₁` como longitud explícita (excluyente).
    El `sign` se elige por proyección con el incremento del paso anterior (evitar regresar).
  - **Corrector iterativo**: en cada iteración resuelve dos sistemas (`du_R = K⁻¹·R` y `du_t = K⁻¹·F_ext`) y aplica la restricción cuadrática cilíndrica de Crisfield: `‖dU‖² = dl²`.
  - De las dos raíces se elige la que mantiene el ángulo positivo con el incremento previo.
  - **Llegada a `max_lambda`** (2026-09-23): todos los pasos llevan la restricción; el que converge por encima de `max_lambda` no se consolida y se repite desde el estado anterior con λ = `max_lambda` fijo (Newton puro), dentro del tramo recién recorrido. Nunca impone `max_lambda` sin haber seguido la curva hasta él (antes el paso final se decidía extrapolando la tangente, en control de carga).
  - **Auto-ajuste de `dl`**: < 4 iter → ampliar (×1.5, tope `5·Δl₁`); > 8 iter → reducir (×0.6); no converge → biseca (÷2).
  - Convergencia: mismo criterio dual que `NonlinearSolver`.
- **Parámetros**: `convergence`, `max_iter`, `max_lambda`, `initial_dlambda`, `initial_dl`, `max_steps`, `dl_grow_factor`, `dl_max_factor`, `dl_shrink_factor`, `dl_grow_iter_threshold`, `dl_shrink_iter_threshold`, `linear_algebra`, `control`, `control_target`, `small_strain_limit` (default 0.01, ADR 0045).
- **Parada en el valor de una magnitud** (`control`, `control_target`; ADR 0025): se detiene cuando $\mathbf c^\top\mathbf U$ (p. ej. el desplazamiento de un nodo) alcanza el objetivo. `control` sólo mide; el paso que cruza el objetivo se repite con la restricción del control indirecto, con llegada exacta. Más allá de un salto (arco de von Mises) da el mismo punto que `IndirectDisplacementSolver` (`tests/test_arclength_control_target.py`).
- **Cuándo usarlo**: problemas con softening pronunciado (daño, post-pandeo, snap-through de cúpulas), o cuando `NonlinearSolver` diverge cerca de un punto límite.
- **Limitación**: más caro por paso (dos resoluciones del sistema por iteración). La norma de la restricción mezcla todos los grados de libertad (en marcos, giros y desplazamientos: deuda #22).
- **Tangente inicial** (ADR 0019, 2026-09-30): el predictor del primer paso busca mecanismos internos, como `NonlinearSolver`; lo heredan `IndirectDisplacementSolver` y `DissipationArcLengthSolver`.
- **Etapas de carga** (ADR 0026): `solve(F_ref, u0=…, constant_load=…)` o `solidum.run(..., previous=resultado)`: residuo `F_c + λ·F_ref − F_int` desde el estado de la etapa anterior; los valores impuestos crecen desde los de partida. Lo heredan las variantes del programa principal; `DissipationArcLengthSolver` (módulo de usuario) lo rechaza.
- **Terminación** (ADR 0025): `termination` ∈ {`"max_lambda"`, `"control_target"`, `"max_steps"`, `"diverged"`}, `completed`, `lambda_final`, `steps_done`, `n_bisections`, `U_final`, fijados también tras una excepción y reiniciados en cada `solve`. Agotar `max_steps` no lanza excepción, pero `completed = False` y `SolveResult.converged = False`. El fracaso es una `SolverDivergedError` tipada: `StepConstraintError` si la restricción no tiene solución (raíces imaginarias), con la causa en el diagnóstico. Registro: una línea `INFO` por paso, iteraciones en `DEBUG`, bisecciones en `WARNING` con su motivo, `ERROR` sólo al detenerse. Lo hereda la familia.
- **Referencia**: Crisfield, "A fast incremental/iterative solution procedure that handles snap-through" (Computers & Structures, 1981); Crisfield vol. 1, cap. 9.
- **Spec**: [docs/specs/ArcLengthSolver.md](specs/ArcLengthSolver.md)
- **Archivo**: [solidum/math/solvers/arclength.py](../solidum/math/solvers/arclength.py)

---

## IndirectDisplacementSolver — control indirecto de desplazamiento (de Borst 1987)

- **Propósito**: trazar ramas con **retroceso** (*snap-back*) por localización, controlando el incremento de una magnitud cinemática elegida —el alargamiento de la zona que se ablanda, la apertura de una grieta (CMOD)— en lugar de la longitud de arco de todos los grados de libertad. Es como se controla en laboratorio un ensayo de fractura.
- **Esquema**:
  - Subclase de `ArcLengthSolver`; sólo cambia la restricción del paso: `cᵀ·ΔU = Δl`, con `c` los coeficientes de la combinación controlada.
  - Predictor `Δλ = Δl/(cᵀ·du_t)` **sin regla de signo** (sale negativo en un retroceso) y corrector lineal `δλ = [Δl − cᵀ(ΔU + du_R)]/(cᵀ·du_t)`: sin selección de raíz.
  - Primer paso adimensional (`initial_dlambda`, Δl₁ = Δλ₁·cᵀK₀⁻¹F_ref) y **sin crecimiento del paso por omisión** (`dl_max_factor = 1.0`): con ablandamiento local el problema incremental admite varios equilibrios y un paso grande puede saltar a otro (spec §5).
- **Parámetros**: `control` (obligatorio; lista de `(nodo, dof, coef)` o `{node, dof, coef}`), `control_target` (opcional, ADR 0025), más todos los de `ArcLengthSolver`.
- **Parada en un desplazamiento objetivo** (`control_target`, ADR 0025): valor absoluto de la magnitud controlada; el sentido del trazado lo da el objetivo respecto del valor de partida (en una etapa, el de `u0`), así que también descarga hasta un valor menor, con λ < 0 (ADR 0025, §6). El trazado se detiene cuando `cᵀU` alcanza el valor dado, con el último paso recortado a lo que falta: llegada exacta a precisión de máquina con cualquier tamaño de paso. Deja `termination = "control_target"`, `reached_control_target = True` y `control_final`. Es la parada de un ensayo controlado o de un análisis de empuje lateral, donde en la meseta plástica `max_lambda` no sirve.
- **Cuándo usarlo**: retrocesos por localización (daño o cohesivo), ensayos controlados por CMOD/CTOD. Exige que la magnitud controlada crezca monótonamente; si decrece con la carga de referencia al empezar, el solver lo rechaza con un error explicativo.
- **Validación**: barra con daño localizado en un elemento, frente a la solución exacta: sigue el retroceso hasta el mínimo exacto (0.616·u_pico) con sólo el elemento débil dañado; el cilíndrico no. El arco por disipación del módulo de usuario `dissipation_control` lo sigue desde el 2026-09-30, con un primer paso pequeño (antes no, deuda #27).
- **Referencias**: de Borst (1987), *Computers & Structures* 25, 211-224; Crisfield (1991) vol. 1 cap. 9.
- **Spec**: [docs/specs/IndirectDisplacementSolver.md](specs/IndirectDisplacementSolver.md) (status `validated`).
- **Archivo**: [solidum/math/solvers/indirect_displacement.py](../solidum/math/solvers/indirect_displacement.py)

---

## ModalSolver — análisis modal por autovalores generalizados (ADR 0009)

- **Propósito**: calcular frecuencias naturales `ω_n` y modos `φ_n` de vibración no amortiguados resolviendo `K · φ = ω² · M · φ`.
- **Esquema**:
  - Ensamblaje de `K` (rigidez lineal en `u = 0`) y `M` (masa consistente, ADR 0009 §1) reusando la topología COO cacheada del `Assembler`. `M` incluye las **masas concentradas en nudos** (`Domain.add_nodal_mass`, bloque YAML `nodal_masses`, ADR 0024), sumadas a su diagonal con los dos esquemas.
  - Reducción simultánea por Dirichlet y restricciones multipunto (ADR 0004) `Assembler.reduce_pair(K, M)` → `K_red = TᵀKT, M_red = TᵀMT, T`.
  - `EigenSolver` envuelve `scipy.sparse.linalg.eigsh` con **shift-invert** en `sigma` (`sigma=0` → frecuencias más bajas) y `which="LM"`. ARPACK factoriza `(K_red − σ·M_red)` una sola vez y la reusa en todas las iteraciones Lanczos.
  - **Grados de libertad sin masa** (masas sólo en algunos nudos, elementos con `density = 0`): se condensan estáticamente de forma exacta (`φ₀ = −K₀₀⁻¹K₀ₘφₘ`, ADR 0024) y sus componentes de los modos se recuperan. Hay tantas frecuencias finitas como grados de libertad con masa; si el problema no tiene solución, `MasslessDofsError` (`solidum.math.solvers.diagnostics`) los nombra como (nodo, dof).
  - Expansión de modos al espacio completo: `φ = T · φ_red`. En DOFs prescritos por Dirichlet la componente es 0; en el esclavo de una MPC, la combinación de sus maestros (oráculo del nodo fundido en `tests/test_mpc_dynamic.py`). `ModalResult.free_vibration` proyecta las condiciones iniciales en norma M (`a = ΦᵀM·u0`), a diferencia de los transitorios, que reconstruyen los esclavos como `T·u0[libres] + g`: con condiciones iniciales incoherentes con las MPC ambos caminos difieren.
  - **Sobre el estado de una etapa** ([ADR 0031](adr/0031-analisis-lineales-sobre-el-estado-de-una-etapa.md), decisión del usuario): `run_modal(..., assembler=asm, previous=etapa)` usa la rigidez tangente del estado (P-Δ, agrietamiento) sin cambiarlo; los autovalores negativos (estado inestable) se reportan con signo en `eigenvalues` y `unstable_modes`. Lo mismo `run_harmonic` y `run_response_spectrum`, y las etapas `stages` del YAML.
  - Revisión de la masa del modelo: `solidum.math.mass_properties.mass_properties(asm)` da la masa total por traslación (`rᵀMr`) y el centro de masa (por dirección, la línea de acción de la resultante de inercia, exacta con los giros rígidos; `tests/test_mass_properties.py`). Las masas de nudo se exportan al VTK (`Nodal_Mass`, `Nodal_Inertia`).
  - Salida en `ModalResult`: `frequencies_rad`, `frequencies_hz`, `periods`, `modes` (M-ortonormales), `n_modes`, `converged`; `participation_factors` y `effective_masses`, diccionarios por traslación del modelo (`"ux"`, `"uy"`, `"uz"`) con `Γₙ = φₙᵀ·M·r` y `Γₙ²` para la traslación rígida unitaria `r` (la misma definición que el espectral); `condensed_dofs`, los grados de libertad sin masa condensados como (nodo, dof). Para un giro alrededor de un punto, `solidum.math.rigid_body.rigid_body_vector(domain, "rz", about=(x, y))` con `solidum.math.modal_response.participation_factors` (`tests/test_modal_participation.py`).
- **Parámetros**: `n_modes` (obligatorio), `sigma` (default 0.0), `which` (default `"LM"`), `tolerance` (default 1.0e-9), `lumping` (default `"consistent"`; también `"lumped"`, ADR 0009 fase 2), `linear_algebra` (reservado; ADR 0003).
- **Firma del solver**: `solve()` sin argumentos (no consume `F_applied`). El entrypoint público es `solidum.run_modal(domain, n_modes=N)` o YAML con `solver: type: ModalSolver`. `solidum.run_yaml` despacha automáticamente al detectar el tipo.
- **Cuándo usarlo**: caracterización dinámica de la estructura (frecuencias naturales, formas modales) antes de pasar a análisis transitorio o sísmico. Validación de la matriz de masa contra fórmulas analíticas (barra empotrada-libre, viga Bernoulli-Euler).
- **Limitaciones**: lineal: `K` evaluada en `u = 0` o, con `previous=`, la rigidez tangente del estado de una etapa sin cambiarlo ([ADR 0031](adr/0031-analisis-lineales-sobre-el-estado-de-una-etapa.md)); sin amortiguamiento; modos complejos no soportados. Cómputos derivados (factores de participación, masas efectivas, combinación espectral SRSS/CQC) viven en `solidum/math/modal_response.py` y los consumen `ModalSolver` y `ResponseSpectrumSolver` (ADR 0009 fase 7 cerrada). `ModalResult.cumulative_effective_mass_ratio("ux")` da la razón de masa acumulada contra la masa que puede participar (`participating_mass`, `bᵀM_LL⁻¹b`; ADR 0009 §8).
- **Referencia**: Bathe, *Finite Element Procedures*, cap. 9 (masa), §10.3.1 (condensación estática) y cap. 11 (algoritmos de autovalor); Chopra, *Dynamics of Structures*, §9.3; Hughes, *The Finite Element Method*, cap. 7; ARPACK Users' Guide (Lehoucq–Sorensen–Yang).
- **Spec**: [docs/specs/ModalSolver.md](specs/ModalSolver.md)
- **Archivos**: [solidum/math/solvers/modal.py](../solidum/math/solvers/modal.py) (clase `ModalSolver`), [solidum/math/linalg/eigen.py](../solidum/math/linalg/eigen.py) (clase `EigenSolver`), [solidum/results.py](../solidum/results.py) (`ModalResult`).

---

## NewmarkSolver — análisis dinámico transitorio lineal (ADR 0009 fase 3)

- **Propósito**: integrar en el tiempo la ecuación de movimiento semidiscreta `M·ü + C·u̇ + K·u = F(t)` con amortiguamiento Rayleigh `C = α·M + β·K`, apoyos Dirichlet constantes y restricciones multipunto (ADR 0004).
- **Esquema**:
  - Familia Newmark-β con `(β, γ)` parametrizables; default `(1/4, 1/2)` — average acceleration, incondicionalmente estable, sin amortiguamiento numérico, error `O(Δt²)`.
  - **Predictores**: `ũ = u_n + Δt·u̇_n + (Δt²/2)(1−2β)·ü_n`, `ũ̇ = u̇_n + Δt·(1−γ)·ü_n`.
  - **Sistema efectivo**: `A_eff·ü_{n+1} = F_{n+1} − C·ũ̇ − K·ũ` con `A_eff = M + γΔt·C + βΔt²·K`.
  - **Correctores**: `u_{n+1} = ũ + βΔt²·ü_{n+1}`, `u̇_{n+1} = ũ̇ + γΔt·ü_{n+1}`.
  - Reducción por Dirichlet y MPC (operador `T`, `u = T·u_libre + g`) aplicada a `(K, M, C)` simultáneamente; factorización única de `A_eff_red` reusada en todos los pasos.
  - Condiciones iniciales: se conservan las componentes libres de `u0`, `u0_dot` y los esclavos se reconstruyen como `T·u0[libres] + g` y `T·u0_dot[libres]`; si el valor dado en el esclavo de una MPC con maestros la incumple, se descarta con un aviso de log (común a los cinco transitorios).
  - Aceleración inicial consistente con la ecuación de movimiento en `t=0`.
- **Parámetros**: `t_end`, `dt` (obligatorios; `dt` no mayor que la duración), `beta` (default 0.25, ≥ 0), `gamma` (default 0.5, ≥ 1/2), `rayleigh` (None | `{alpha, beta}` directos | `{xi1, omega1, xi2, omega2}` para calibración modal; coeficientes y ajuste no negativos: decisiones D5–D8 del usuario, ADR 0049), `u0`, `u0_dot` (default ceros), `F_func` (callback Python `t → F(t)`; default vibración libre), `linear_algebra`, `lumping`.
- **Firma del solver**: `solve()` sin argumentos, retorna `TransientResult` con historiales `t_history`, `u_history`, `udot_history`, `uddot_history` (shape `(n_dof, n_steps + 1)`).
- **Terminación** (ADR 0025, §6): tras `solve()`, `termination` (`"t_end"` al llegar al instante final; `"diverged"` si se detiene), `completed`, `steps_done`, `t_final` y `U_final`, fijados también tras una excepción y reiniciados en cada `solve`; `TransientResult.termination`. Un análisis que se detiene registra una línea `ERROR` y lanza una `SolverDivergedError` tipada cuyo `partial_result` es el `TransientResult` hasta el último paso convergido. Grados de libertad libres sin masa: aceleración inicial consistente (ver abajo); sólo un mecanismo sin masa da `MasslessDofsError`, que los nombra. Lo heredan `HHTSolver`, `NewtonNewmarkSolver` y `NewtonHHTSolver`.
- **Continuación** ([ADR 0029](adr/0029-continuidad-de-los-analisis-en-el-tiempo.md)): `continue_from(previous)` o `run_transient(..., previous=)` parte de un estático (`SolveResult`: sus desplazamientos en reposo, su carga constante con sus cargas equivalentes, aviso si el estado no la equilibra) o de un transitorio (su estado final `u`, `u̇`, `ü` en su instante final; `t_end` absoluto). Parar y continuar es igual que no parar en los cinco integradores mecánicos. `TransientResult.F_constant` guarda la carga constante. Lo heredan `HHTSolver`, `NewtonNewmarkSolver`, `NewtonHHTSolver` y `CentralDifferenceSolver`. **Sobre una etapa no lineal** (ADR 0048, paso B-ii; spec §1): los tres integradores lineales son una perturbación en el tiempo sobre la base de la etapa ($\mathbf K_b$, $\mathbf F_{\text{int}}(\mathbf u_s)$, $\mathbf C = \alpha\mathbf M + \beta\mathbf K_b$), que no cambia el estado (`TransientResult.perturbation`); sólo otro integrador lineal la continúa, con la aceleración heredada si tiene la misma base, el mismo Rayleigh y la misma masa; avisan si $\mathbf K_b$ tiene autovalores negativos; en el YAML su salida va a archivos `<modelo>_<etapa>`.
- **Progreso**: `run_transient(..., step_callback=f)` llama `f(step, U, t)` tras cada paso convergido (`tests/test_transient_progress.py`). Lo heredan los cinco integradores mecánicos y el θ-método.
- **Reacciones** ([ADR 0030](adr/0030-reacciones-en-los-analisis-dinamicos.md), decisión del usuario): `R_history` = `F_int + M·ü + C·u̇ − F` en los apoyos en cada instante y su parte de amortiguamiento en `R_damping_history`; `total_reaction("ux")` es el cortante basal (`damping=False`, sin Rayleigh). Lo heredan los cinco integradores mecánicos. El armónico da `R_complex` y el espectral `R_per_mode` / `R_combined`, con `total_reaction` que suma antes de combinar.
- **Paso adaptativo** (Newton-Newmark y Newton-HHT, decisión del usuario del 2026-11-09): `max_subdivisions` (6 por omisión): el paso cuyo Newton no converge se repite en dos mitades, hasta Δt/64; el historial queda en la malla del usuario; si ni así converge, el resultado parcial termina en el último subpaso convergido (`tests/test_adaptive_substepping.py`).
- **Grados de libertad sin masa** (ADR 0024 §6 bis, decisión del usuario del 2026-11-09; salda la deuda #34): aceleración inicial consistente, `üₘ = Mₘₘ⁻¹·rₘ`, `ü₀ = −K₀₀⁻¹·K₀ₘ·üₘ`. El edificio de cortante con masas de piso y columnas sin masa coincide con el problema condensado a 1e-9 (`tests/test_transient_massless_dofs.py`). Lo heredan `HHTSolver`, `NewtonNewmarkSolver` y `NewtonHHTSolver`; `CentralDifferenceSolver`, explícito, sigue exigiendo masa en todos.
- **Cargas distribuidas en el historial de fuerzas internas** (ADR 0027): con `record_internal_forces=True`, los extremos descuentan en cada paso las cargas equivalentes que lleva `F(t)` cuando se construye combinando las cargas de `assemble_self_weight` / `assemble_body_load` (`F(t) = F_peso + a(t)·F_viento`).
- **Cuándo usarlo**: respuesta a cargas dependientes del tiempo (sísmica time-history, impacto, vibración forzada), evolución transitoria desde condiciones iniciales arbitrarias, validación de respuesta libre/forzada de estructuras lineales.
- **Limitaciones**:
  - Solo lineal (`K`, `M` constantes); la variante no lineal, con Newton dentro de cada paso, es `NewtonNewmarkSolver` (fase 4 del ADR 0009).
  - Apoyos Dirichlet constantes en el tiempo. Multi-support excitation sísmica diferida.
  - Paso `Δt` fijo (el paso adaptativo es de las variantes no lineales, Newton-Newmark y Newton-HHT).
  - HHT-α está en `HHTSolver`; generalized-α no incluido.
- **Referencia**: Newmark (1959), J. Eng. Mech. Div. ASCE; Bathe, *FEP* cap. 9.4; Hughes, *FEM* cap. 9; Chopra, *Dynamics of Structures* cap. 5 y 15.
- **Spec**: [docs/specs/NewmarkSolver.md](specs/NewmarkSolver.md)
- **Archivos**: [solidum/math/solvers/newmark.py](../solidum/math/solvers/newmark.py) (clase `NewmarkSolver`), [solidum/math/damping.py](../solidum/math/damping.py) (Rayleigh), [solidum/results.py](../solidum/results.py) (`TransientResult`).

---

## NewtonNewmarkSolver — análisis dinámico transitorio no lineal (ADR 0009 fase 4)

- **Propósito**: integrar en el tiempo `M·ü + C·u̇ + F_int(u) = F_ext(t)` con materiales no lineales (plasticidad, daño) o no linealidad geométrica. **Variante** de `NewmarkSolver` (Reglas §4): hereda predictores/correctores y reducción de Dirichlet; añade Newton-Raphson dentro de cada paso temporal.
- **Esquema**:
  - Predictores Newmark idénticos a la fase 3.
  - **Bucle interno de Newton-Raphson** sobre el residuo dinámico
    `R(ü_{n+1}) = F_ext(t_{n+1}) − F_int(u_{n+1}) − C·u̇_{n+1} − M·ü_{n+1}`,
    con jacobiano `J = M + γΔt·C + βΔt²·K_t` y `K_t` la rigidez tangente corriente.
  - **Convergencia dual** (ADR 0007): `R/(atol + rtol·F_ref) ≤ 1` y `δu/(atol + rtol·‖u‖) ≤ 1`.
  - **Commit de estado**: tras converger cada paso, `assembler.commit_all_states()` (trial → committed). Si no converge en `max_iter`, el paso se repite en dos mitades (paso adaptativo, hasta `max_subdivisions` niveles); si ni así converge, se descarta el trial y el análisis se detiene con una `SolverDivergedError` tipada cuyo `partial_result` llega al último subpaso convergido (ADR 0025 §6).
  - **Amortiguamiento Rayleigh constante en el tiempo**, calibrado con la **rigidez elástica de referencia** `K_0` (al inicio del análisis, `u = 0`). Convención estándar (Abaqus, ANSYS, OpenSees); evita acoplamiento ad-hoc entre disipación viscosa y plástica.
  - **Newton modificado opcional** (`freeze_tangent_after_iter`, ADR 0003 fase 2): factoriza fresco las primeras N iter de cada paso y reusa la factorización en las siguientes. Sin él, la factorización se reutiliza sola cuando el jacobiano es idéntico al anterior (ADR 0040).
  - **Recuperación del caso lineal**: con materiales lineales (`K_t ≡ K_0`), el residuo se anula en 1 iter y el resultado coincide exactamente con `NewmarkSolver`. Validado en tests.
- **Parámetros**: heredados de `NewmarkSolver` (`t_end`, `dt`, `beta`, `gamma`, `rayleigh`, `u0`, `u0_dot`, `F_func`, `linear_algebra`, `lumping`) más `convergence` (`ConvergenceCriterion`, ADR 0007), `max_iter` (default 20), `freeze_tangent_after_iter` (default `None`), **`line_search`** (default `False`, ADR 0011 — mismo criterio que `NonlinearSolver`), **`max_subdivisions`** (default 6: bisecciones del paso que no converge, hasta Δt/64).
- **Diagnóstico al diverger**: lanza una subclase tipada de `RuntimeError` con métricas y `hint` (mismo patrón que `NonlinearSolver`, ADR 0011).
- **Firma del solver**: `solve()` sin argumentos, retorna `TransientResult` (mismo formato que `NewmarkSolver`).
- **Cuándo usarlo**: respuesta dinámica de estructuras con plasticidad transitoria, fatiga de bajo ciclo, impacto en hormigón friccional, vibraciones de marcos con disipación plástica.
- **Limitaciones**: igual que `NewmarkSolver` en lo lineal (apoyos constantes); el paso sólo se adapta bisecando el que no converge, sin control del error de integración. Además: no resuelve snap-back en problemas con softening severo — combinar con `ArcLengthSolver` si emerge.
- **Despacho YAML**: `solver.type: NewtonNewmarkSolver`. Hereda `PIPELINE_KIND = "transient"` de `NewmarkSolver`; `entry.run_yaml` despacha por ese atributo declarativo (regla C del ADR 0009, aplicada 2026-05-18) — sin `isinstance` ni cadenas hardcoded.
- **Referencia**: ADR 0009 §Fase 4; Hughes, *FEM* cap. 7-9 (Newton dentro de paso temporal); Crisfield vol. 2 cap. 24 (dinámica no lineal).
- **Spec**: [docs/specs/NewtonNewmarkSolver.md](specs/NewtonNewmarkSolver.md)
- **Archivo**: [solidum/math/solvers/newmark.py](../solidum/math/solvers/newmark.py) (clase `NewtonNewmarkSolver`, junto al padre).

---

## HHTSolver — análisis dinámico transitorio lineal con disipación numérica (Hilber-Hughes-Taylor α)

- **Propósito**: integrar `M·ü + C·u̇ + K·u = F(t)` con **amortiguamiento numérico controlado** que disipa selectivamente los modos de alta frecuencia espurios sin afectar los modos resueltos. **Variante** de `NewmarkSolver` (Reglas §4): hereda predictores/correctores, reducción Dirichlet y factorización única de `A_eff`.
- **Esquema**:
  - Ecuación de equilibrio temporal: `M·ü_{n+1} + (1+α)·C·u̇_{n+1} − α·C·u̇_n + (1+α)·K·u_{n+1} − α·K·u_n = (1+α)·F_{n+1} − α·F_n`.
  - **Auto-derivación de β, γ desde α** (Hilber 1977): `β = (1−α)²/4`, `γ = (1−2α)/2`. Preserva orden 2 y estabilidad incondicional.
  - **Sistema efectivo**: `A_eff = M + (1+α)·γΔt·C + (1+α)·βΔt²·K`. Constante en el tiempo → factorización única reutilizable (como Newmark).
  - **Radio espectral en alta frecuencia**: `ρ_∞ = (1+α)/(1−α)`. Con `α=0` → `ρ_∞=1` (sin disipación, recupera Newmark trapezoidal). Con `α=−0.05` → `ρ_∞≈0.905`. Con `α=−1/3` → `ρ_∞=0.5` (disipación máxima manteniendo orden 2).
  - **Disipación selectiva**: modos con `ωΔt > π` se atenúan significativamente; modos con `ωΔt « 1` casi intactos. Es lo que distingue HHT-α de subir γ Newmark (que disipa en todas las frecuencias y baja a orden 1).
- **Parámetros**: `t_end`, `dt` obligatorios. **`alpha`** (default `-0.05`, rango `[−1/3, 0]`). `beta`, `gamma` autoderivados desde `alpha` salvo override explícito (no recomendado fuera de experimentación). Resto heredado de `NewmarkSolver`: `rayleigh`, `u0`, `u0_dot`, `F_func`, `linear_algebra`, `lumping`.
- **Cuándo usarlo**: cuando la respuesta transitoria contenga modos de alta frecuencia espurios (mallas con modos altos no de interés, impacto, contacto, propagación con `ωΔt` cerca o por encima de π) que enmascaren la señal. Si quieres exactamente Newmark trapezoidal sin disipación, usa `NewmarkSolver`.
- **Default de `alpha`**: `-0.05` es el valor canónico (Hilber 1977; Abaqus, OpenSees, ANSYS): disipación >9% por ciclo en altas frecuencias, <0.5% en modos de interés. Si pides `HHTSolver` con `alpha=0.0`, es funcionalmente idéntico a `NewmarkSolver(beta=0.25, gamma=0.5)`.
- **Despacho YAML**: `solver.type: HHTSolver`. Hereda `PIPELINE_KIND = "transient"` de `NewmarkSolver`; `entry.run_yaml` despacha por el atributo declarativo (regla C ADR 0009).
- **Referencia**: Hilber, Hughes & Taylor (1977), *Earthquake Eng. Struct. Dyn.* 5(3) 283-292; Hughes *FEM* §9.3; Chopra *Dynamics of Structures* §15.4.
- **Spec**: [docs/specs/HHTSolver.md](specs/HHTSolver.md)
- **Archivo**: [solidum/math/solvers/newmark.py](../solidum/math/solvers/newmark.py) (clase `HHTSolver`).

---

## NewtonHHTSolver — análisis dinámico transitorio no lineal HHT-α

- **Propósito**: combinar HHT-α (disipación numérica) con Newton-Raphson interno para problemas con materiales no lineales (plasticidad, daño) o no linealidad geométrica. **Variante** de `NewtonNewmarkSolver` (Reglas §4) que aplica el esquema temporal HHT-α al residuo dinámico no lineal.
- **Esquema**:
  - Residuo dinámico: `R(ü_{n+1}) = (1+α)·F_{n+1} − α·F_n − [(1+α)·F_int(u_{n+1}) − α·F_int(u_n)] − [(1+α)·C·u̇_{n+1} − α·C·u̇_n] − M·ü_{n+1}`.
  - Jacobiano: `J = M + (1+α)·γΔt·C + (1+α)·βΔt²·K_t`.
  - Todo lo demás idéntico a `NewtonNewmarkSolver`: convergencia dual (ADR 0007), commit/rollback, Rayleigh con K_0, Newton modificado opcional, **`line_search`** opt-in (ADR 0011), telemetría tipada al diverger.
  - **Recuperación**: con materiales lineales, el residuo de Newton se anula en una iteración y el resultado coincide con `HHTSolver`. Validado en tests.
- **Parámetros**: `alpha` (default `-0.05`) + heredados de `NewtonNewmarkSolver` (`convergence`, `max_iter`, `freeze_tangent_after_iter`, `line_search`, …).
- **Cuándo usarlo**: respuesta dinámica de estructuras con plasticidad transitoria + presencia de modos altos espurios que el Newmark trapezoidal no atenuaría.
- **Despacho YAML**: `solver.type: NewtonHHTSolver`. Vía atributo `PIPELINE_KIND="transient"` heredado de `NewmarkSolver` → `run_transient`.
- **Spec**: [docs/specs/NewtonHHTSolver.md](specs/NewtonHHTSolver.md) (variante corta sobre la spec padre [`HHTSolver.md`](specs/HHTSolver.md)).
- **Archivo**: [solidum/math/solvers/newmark.py](../solidum/math/solvers/newmark.py) (clase `NewtonHHTSolver`).

---

## CentralDifferenceSolver — integración explícita por diferencias centradas (ADR 0009 fase 5)

- **Propósito**: integrar `M·ü + C·u̇ + F_int(u) = F(t)` con esquema **explícito** de segundo orden — la aceleración se actualiza en cada paso por `M⁻¹·rhs` con `M` diagonal lumped, sin sistema lineal ni Newton interno. Cubre análisis lineal y no lineal con un solo solver (parámetro `nonlinear: bool`).
- **Esquema (leapfrog Belytschko-Liu-Moran)**:
  - Inicialización: `a_0 = M⁻¹·(F(0) − F_int(u_0) − C·v_0 − F_dir)`, `v_{1/2} = v_0 + (Δt/2)·a_0`.
  - Paso `n → n+1`: `u_{n+1} = u_n + Δt·v_{n+1/2}`; reevaluar `F_int(u_{n+1})`; `a_{n+1} = M⁻¹·(F_{n+1} − F_int − C·v_{n+1/2} − F_dir)`; `v_{n+1} = v_{n+1/2} + (Δt/2)·a_{n+1}`.
  - Modo lineal: `F_int = K·u` (K constante, ensamblada una vez). Modo no lineal: `Assembler.assemble_non_linear_system(u)` cada paso (descarta la tangente).
- **Estabilidad condicional CFL**: `Δt < 2/ω_max`. Para barras: `Δt < L_el/c_p = L_el·√(ρ/E)`. Si se excede, el solver detecta la explosión exponencial a posteriori y lanza `TimeIntegrationInstabilityError` (subclase de `SolverDivergedError` y de `RuntimeError`, ADR 0025 §6) con el historial hasta el último paso estable en `partial_result`. Un instante que llega a un estado que el modelo no admite (elemento invertido, corrotacional de longitud nula, ápice de Drucker-Prager con ψ = 0) no es una inestabilidad: se detiene con `ExplicitInadmissibleStateError` (también `InadmissibleIterateStopError`), con la causa y el historial (ADR 0049, H10). **El solver no calcula `Δt_crit` automáticamente** — responsabilidad del usuario en esta versión inicial (power iteration sobre `M⁻¹K` queda diferida).
- **Parámetros**: `t_end`, `dt`, `nonlinear` (default `False`), `rayleigh`, `u0`, `u0_dot`, `F_func`, `lumping` (default `"lumped"`; `"consistent"` rechazado), `divergence_threshold` (default `1e8`).
- **Cuándo usarlo**: wave propagation, impacto, dinámica de respuesta rápida — situaciones donde el `Δt` natural del problema cae por debajo del paso de estabilidad incondicional de Newmark. Para problemas con plasticidad transitoria de respuesta moderadamente rápida, sigue siendo competitivo frente a Newton-Newmark por evitar la factorización de la tangente cada iteración.
- **Restricciones multipunto**: admitidas mientras `M_red = TᵀMT` siga siendo diagonal, es decir, con un solo maestro por esclavo tras el cierre transitivo (atado de nodos, periodicidad, apoyo oblicuo `u_y = tanθ·u_x`) o con esclavo sin masa. Oráculo del nodo fundido en `tests/test_mpc_dynamic.py`.
- **Rechazos defensivos**: `lumping="consistent"` → `ValueError` (la inversión de M consistente cada paso anula la ventaja); `M_red` no estrictamente diagonal (umbral relativo `LUMPED_MASS_OFF_DIAGONAL_RTOL·max|diag|`, independiente de las unidades desde el 2026-09-30) → `ValueError` con dos diagnósticos: una MPC con varios maestros cuyo esclavo tiene masa (nodo colgante; el mensaje nombra los DOFs y recomienda `NewmarkSolver`/`HHTSolver` con masa concentrada) o Frame3D con eje oblicuo a globales (ADR 0009 fase 2 documenta la bloque-diagonalidad inherente).
- **Despacho YAML**: `solver.type: CentralDifferenceSolver`. Vía atributo `PIPELINE_KIND="transient"` → `run_transient`. **Primer solver fuera de la jerarquía de Newmark**, lo que disparó la regla C de refactor (atributo declarativo en lugar de cadena de isinstance).
- **Spec**: [docs/specs/CentralDifferenceSolver.md](specs/CentralDifferenceSolver.md).
- **Archivo**: [solidum/math/solvers/central_difference.py](../solidum/math/solvers/central_difference.py).

---

## HarmonicSolver — respuesta forzada armónica en el dominio de la frecuencia (ADR 0009 fase 6)

- **Propósito**: resolver `(−ω²M + iωC + K)·û = F̂` para un barrido de frecuencias y devolver la amplitud compleja `û(ω)` en cada frecuencia. Lineal, en estado estacionario — sin transitorio. Apropiado para FRFs, diagnóstico de resonancias y respuesta forzada periódica.
- **Esquema**: ensamble único de `K`, `M`, `C = α·M + β·K`; reducción de Dirichlet y MPC (`û = T·û_libre`; `g` no interviene, el problema es homogéneo); barrido `for ω in omega: LUSolver().factorize(Z(ω)).solve(F_red)` con `Z(ω) = -ω²M + iωC + K` compleja. Factorización LU compleja por frecuencia (no se cachea — `Z` cambia con `ω`).
- **Barrido configurable**: lineal (`scale="linear"`), logarítmico (`scale="log"`), o vector explícito (`omega=array`). Default `n_omega=100`.
- **Parámetros**: `omega` o (`omega_min`, `omega_max`, `n_omega`, `scale`); `F_amplitude` (default ceros; YAML inyecta automáticamente las `point_loads`); `rayleigh`; `lumping`.
- **Cuándo usarlo**: diagnóstico de resonancias, FRFs, respuesta forzada armónica de máquinas rotantes, viento turbulento descompuesto en armónicos. Si el problema requiere no linealidad (geométrica o material), usar `NewtonNewmarkSolver` con excitación armónica.
- **Caveats**: sin amortiguamiento alguno (α = β = 0), una ω que coincide con una frecuencia natural hace singular `Z(ω)`: la respuesta estacionaria no está definida, esa ω queda `NaN` (marcada en `singular_mask`) y Solidum avisa; el resto del barrido es válido. Un mecanismo sin masa (`Kφ = Mφ = 0`, singular en toda ω) detiene el análisis antes del barrido (`MasslessDofsError`). Cargas con fase compleja requieren construcción desde código — YAML no soporta tipos complejos nativos.
- **Despacho YAML**: `solver.type: HarmonicSolver`. Vía atributo `PIPELINE_KIND="harmonic"` → `run_harmonic`. Tercer valor del literal (después de `"static"`, `"modal"`, `"transient"`).
- **Spec**: [docs/specs/HarmonicSolver.md](specs/HarmonicSolver.md).
- **Archivo**: [solidum/math/solvers/harmonic.py](../solidum/math/solvers/harmonic.py).

---

## ResponseSpectrumSolver — análisis sísmico por combinación modal (ADR 0009 fase 7)

- **Propósito**: combinar las respuestas máximas de los primeros `n_modes` modos del sistema bajo un espectro de respuesta dado (`S_d(ω)` o `S_a(ω)`) en una envolvente máxima. Análisis estadístico, no temporal — apropiado para diseño sísmico normativo (ASCE 7, Eurocódigo 8, NCh 433, NTC-DS).
- **Clasificación (Reglas §1)**: estándar. El 2026-09-30 el criterio no decidía, porque la combinación modal SRSS/CQC no está en los textos de MEF de la lista; el usuario lo clasificó estándar y añadió Chopra (*Dynamics of Structures*, cap. 13) a la lista de textos. Está en Abaqus, ANSYS, OpenSees, Code_Aster y DIANA.
- **Esquema**:
  - Análisis modal interno vía `ModalSolver` para obtener `(modes, frequencies)`.
  - Factores de participación `Γ_n = φ_nᵀ·M·r` con `r` el vector de excitación rígida en la dirección sísmica.
  - Respuesta máxima por modo: `u_n^max = Γ_n · φ_n · S_d(ω_n)`.
  - Combinación SRSS (default) o CQC con coeficientes de correlación de Der Kiureghian.
- **Parámetros**: `n_modes`, `direction` (ndarray o `{"dof_name": "ux"}`), `spectrum` (callable o dict tabulado/constante), `combination` (`"SRSS"`/`"CQC"`), `damping` (sólo CQC, default 0.05), `sigma`, `lumping`.
- **Cuándo usarlo**: diseño sísmico contra espectro normativo; diagnóstico de modos dominantes en una dirección de excitación. Para no-linealidad usar transitorio (Newton-Newmark con acelerograma).
- **Masas de nudo y grados de libertad sin masa** (ADR 0024): heredados del `ModalSolver` interno. Con masas de piso y columnas sin masa propia, `total_mass` y `participating_mass` son la suma de las masas de piso y la suma de las masas efectivas de todos los modos finitos las alcanza (`tests/test_nodal_mass.py`, `tests/test_participating_mass.py`). `n_modes` no puede pasar del número de grados de libertad con masa.
- **Restricciones multipunto**: heredadas del `ModalSolver` interno (`φ = T·φ_red`); oráculo del nodo fundido en `tests/test_mpc_dynamic.py`. Si `r` no cumple una MPC (apoyo oblicuo excitado en otra dirección), esa parte de `rᵀMr` no participa, igual que la masa de los DOFs apoyados: la suma de masas efectivas no alcanza `total_mass`, pero sí `participating_mass` = `bᵀM_LL⁻¹b`, la referencia de `cumulative_effective_mass_ratio` desde el 2026-11-09 (decisión del usuario, ADR 0009 §8; antes se dividía entre `total_mass` y la razón no llegaba a 1 ni con todos los modos).
- **Caveats**: precisión depende del número de modos incluidos — verifica `cumulative_effective_mass_ratio` ≥ 0.9. CQC requerido con modos cercanos en frecuencia (cociente < 1.3). Excitación multi-direccional simultánea (CQC3, 100/30/30) requiere combinación adicional fuera del solver.
- **Despacho YAML**: `solver.type: ResponseSpectrumSolver`. Vía atributo `PIPELINE_KIND="spectrum"` → `run_response_spectrum`. Cuarto valor del literal (después de `"static"`, `"modal"`, `"transient"`, `"harmonic"`).
- **Algoritmos centralizados**: `solidum/math/modal_response.py` — `response_spectrum_srss`, `response_spectrum_cqc`, `participation_factors`, `spectrum_from_sa`, `spectrum_tabulated`. Compartido con `ModalResult.free_vibration` (wrapper delgado tras regla D 2026-05-18).
- **Spec**: [docs/specs/ResponseSpectrumSolver.md](specs/ResponseSpectrumSolver.md).
- **Archivo**: [solidum/math/solvers/response_spectrum.py](../solidum/math/solvers/response_spectrum.py).

---

## ThetaMethodSolver — conducción de calor transitoria por integración θ (Etapa 8)

- **Propósito**: integrar en el tiempo el sistema semidiscreto de **primer orden** `C·Ṫ + K·T = F(t)` de la conducción de calor. Es el único solver del proyecto que no integra la ecuación mecánica de segundo orden.
- **Por qué no es una variante de `NewmarkSolver`**: la familia Newmark integra `M·ü + C·u̇ + K·u = F` mediante hipótesis sobre la **aceleración** dentro del paso. En conducción no existe segunda derivada temporal — no hay aceleración ni inercia, y esas hipótesis no tienen sobre qué aplicarse. Forzar Newmark con `M = 0` degenera el esquema. Familia propia, no subclase.
- **El estacionario NO pasa por aquí**: `K·T = F` lo resuelve el `LinearSolver` existente sin modificación alguna.
- **Esquema**: `(C + θΔt·K)·T_{n+1} = [C − (1−θ)Δt·K]·T_n + Δt·[θ·F_{n+1} + (1−θ)·F_n]`. La matriz `A = C + θΔt·K` es SPD ⇒ Cholesky (ADR 0003), y con `Δt` constante **se factoriza una sola vez**: el problema es lineal y sin historia, así que `K` y `C` también se ensamblan una única vez. Coste por paso = una sustitución triangular.

| `θ` | Nombre | Orden | Estabilidad |
|---|---|---|---|
| `0` | Euler explícito | 1 | Condicional (`Δt ≤ 2/λ_max`) |
| `1/2` | Crank-Nicolson | **2** | Incondicional (A-estable) |
| `2/3` | Galerkin | 1 | Incondicional |
| `1` | Euler implícito | 1 | Incondicional, **L-estable** — *default* |

- **Estabilidad no es ausencia de oscilaciones** (la razón del default): Crank-Nicolson es el más preciso, pero A-estable y **no** L-estable — su factor de amplificación tiende a `−1` para los modos altos en vez de a `0`. Ante un escalón de temperatura en la frontera produce oscilación amortiguada con temperaturas **fuera del rango de los datos**, violando el principio del máximo de la ecuación de difusión: un resultado cualitativamente imposible, no sólo impreciso. Medido: `T_max = 151.27` con `T_pared = 100`. Euler implícito nunca oscila. El default protege a quien no eligió; Crank-Nicolson queda a un parámetro de distancia. Mismo criterio que fijó `lumped` como default de la capacidad, aplicado al eje temporal en vez del espacial.
- **Reporte del orden efectivo**: contrapartida honesta del default robusto. `solver.order` (antes de correr) y `result.order` (después) devuelven `2` sólo con `θ = 1/2`, `1` en el resto — el coste en precisión es consultable, no una penalización silenciosa. También `is_unconditionally_stable` e `is_l_stable`.
- **Parámetros**: `dt`, `n_steps`, `T_initial` (escalar ⇒ campo uniforme; vector ⇒ por nodo — **no hay velocidad inicial**, la ecuación es de primer orden y `T_0` la determina por completo); `theta` (default `1.0`), `lumping` (default `"lumped"`), `F_func`, `dirichlet_func`, `output_every`, `linear_algebra`. **Sin `rayleigh`**: es un modelo de disipación de la ecuación de segundo orden; en conducción la disipación es la conducción misma, ya contenida en `K`.
- **Continuación** ([ADR 0029](adr/0029-continuidad-de-los-analisis-en-el-tiempo.md)): `continue_from(previous)` o `run_thermal_transient(..., previous=)` parte del estacionario (`SolveResult`, su carga se mantiene) o de otro transitorio térmico (sus temperaturas finales en su instante final; `F_func` y `dirichlet_func` en tiempo absoluto); entonces `T_initial` no se da. Parar y continuar es igual que no parar.
- **Dirichlet variable en el tiempo**: `dirichlet_func(t)` da los valores prescritos en el instante `t` y permite un ciclo térmico sobre una superficie. Sólo se leen los DOF con Dirichlet declarado; las filas de los esclavos de las restricciones multipunto se reconstruyen con la propia restricción (`ConstraintSet.build_g`: un esclavo atado a un maestro apoyado sigue su valor y el salto `g` de la MPC se conserva), y un valor no nulo en un DOF libre se rechaza. El acoplamiento `K_fp·ḡ` **y** el término de capacidad `C_fp·(ḡ_{n+1} − ḡ_n)` se recalculan cada paso; la factorización de `A_ff` **no** (verificado por contador).
- **Diagnóstico de `Δt`**: reporta el paso característico `h²/α` con `α = k/(ρc)` — el tiempo que tarda el frente térmico en cruzar un elemento. Es **información, no restricción**: con `θ ≥ 1/2` ningún `Δt` diverge, pero uno `≫ h²/α` se salta el transitorio que se quiere observar. Avisa si la razón supera 10. Análogamente, el transitorio no ha *terminado* hasta `t ≫ L²/α`.
- **Cuándo usarlo**: arranque y enfriamiento de piezas, choque térmico, ciclos térmicos impuestos, calor de hidratación. Para el régimen permanente, `LinearSolver`.
- **Cuerpo aislado** (desde el 2026-10-20): **no exige Dirichlet**. Sin temperatura impuesta, `A = C + θΔt·K` sigue siendo definida positiva por `C`; el nivel de temperatura lo fijan `T_initial` y el calor aportado, y la energía almacenada `1ᵀ·C·T` crece exactamente `Q·V·t` (validado contra `T = T_0 + Q·t/(ρc)` a precisión de máquina, 2D y 3D, cuatro θ). El **estacionario** sí lo exige: `K` es singular por el modo de temperatura uniforme (análogo térmico del sólido rígido) y el `LinearSolver` lo rechaza nombrándolo.
- **Caveats**: `T_initial` incompatible con un Dirichlet impuesto **avisa sin abortar**: un choque térmico es modelización legítima. `θ < 1/2` con capacidad consistente es prácticamente inutilizable (`λ_max` grande) — se avisa. Requiere `density` y `c` declaradas en el material.
- **Despacho YAML**: `solver.type: ThetaMethodSolver`. Vía atributo `PIPELINE_KIND="thermal_transient"` → `run_thermal_transient`. Quinto valor del literal (tras `"static"`, `"modal"`, `"transient"`, `"harmonic"`, `"spectrum"`).
- **Terminación** (ADR 0025, §6): `termination`, `completed`, `steps_done`, `t_final`, `U_final` y `ThermalTransientResult.termination`. Con `θ < 1/2` y un paso por encima del límite de estabilidad, `solve` lanza `TimeIntegrationInstabilityError` con el historial almacenado hasta el último paso estable en `partial_result` (antes devolvía `converged = False` con las columnas sin calcular en cero).
- **Resultado**: `ThermalTransientResult` — `t_history`, `T_history`, `theta`, `dt`, `order`, más `T_final`, `temperature_at(dof)` y `extremes()` (diagnóstico del principio del máximo). Dataclass propia y no `TransientResult`: sus campos `udot_history`, `uddot_history` y los coeficientes de Rayleigh no tienen significado térmico, y rellenarlos con ceros produciría un objeto que miente sobre su contenido.
- **Validación**: orden temporal medido **0.9944** (θ=1) y **2.0001** (θ=1/2); convergencia al estacionario del `LinearSolver` con error **7.1e-14**; sólido semi-infinito de Carslaw-Jaeger con error **3.0e-3**; cross-check 2D↔3D paso a paso. **Soluciones manufacturadas** (ADR 0022, 2026-10-27), con fuente, flujo y Dirichlet variables en el tiempo sobre mallas distorsionadas y conductividad anisótropa: orden en el tiempo 0.98 (θ=1), 1.03 (θ=2/3), 1.00 (θ=0, dentro de su límite) y 2.00 (θ=1/2); con `T*` lineal en `x` y en `t`, exacto a redondeo para todo θ, prueba que detecta la falta del término `C_fp·(ḡ_{n+1} − ḡ_n)`.
- **Spec**: [docs/specs/ThetaMethodSolver.md](specs/ThetaMethodSolver.md).
- **Archivo**: [solidum/math/solvers/theta_method.py](../solidum/math/solvers/theta_method.py).

---

## Cómo añadir un solver nuevo

`/solidum-new solver <Name>` — genera archivo en `solidum/math/solvers/<snake>.py`, decorador `@SolverRegistry.register`, esqueleto de test.

Convenciones de interfaz:

- **Solvers estáticos** (lineales, no lineales, arc-length): `PIPELINE_KIND = "static"`. Constructor recibe `assembler` + parámetros; método `solve(F_ext_global, step_callback=None) → U_final`. Comprometen los estados internos vía `assembler.commit_all_states()` al converger cada paso. Retornan el campo de desplazamientos completo.
- **Solvers iterativos (Newton)**: no escribir el bucle. Construir un `NewtonCorrector(convergence, max_iter=…, is_symmetric=domain_is_symmetric(domain), is_positive_definite=…, linear_algebra=…, freeze_tangent_after_iter=…, line_search=…)` en el constructor y, por paso, un objeto con el protocolo `NewtonProblem` (`assemble`, `residual`, `residual_norm`, `calibration_scales`, `reference_force`, `roundoff_force`, `x_norm`, `correction`, `apply`, `on_converged`; el corrector rechaza al entrar en `run` un problema incompleto). `calibration_scales` devuelve `default_calibration_scales(F_ext, F_int, K, assembler)`; `roundoff_force` devuelve `roundoff_scale(...)` (`solidum.math.convergence`) con cada operador del residuo y el vector al que se aplica, y `T=` el operador de la reducción: `(K, U)` si el residuo es `F − F_int(U)`, más `(C, u̇)` y `(M, ü)` si es dinámico (enmienda del ADR 0007, 2026-11-27); `corrector.run(problem, x0)` devuelve un `CorrectorResult` con `converged`, `x`, `n_solves` y `divergence_error(...)` para lanzar la excepción tipada. Ver `nonlinear.py` (el caso más simple) y ADR 0015. Decorar `solve` con `@releases_corrector` (ADR 0040): suelta las factorizaciones que el corrector retiene para reutilizarlas, al empezar y al terminar el análisis (una prueba lo exige en todo solver registrado con corrector). Reducir matrices sólo con `reduce_matrix(K, T)` (o `Assembler.reduce`), nunca con `T.T @ K @ T` (otra prueba lo vigila).
- **Solvers modales / autovalor** (modal — ADR 0009 — y futuros pandeo lineal): `PIPELINE_KIND = "modal"`. Constructor recibe `assembler` + parámetros; método `solve() → ModalResult` (u otro tipo específico). No consumen vector de cargas. `run_yaml` despacha a `run_modal`.
- **Solvers transitorios** (Newmark, HHT, central differences): `PIPELINE_KIND = "transient"`. Constructor recibe `assembler`, `t_end`, `dt` + parámetros; método `solve() → TransientResult`. `run_yaml` despacha a `run_transient`.
- **Solvers térmicos transitorios** (θ-method): `PIPELINE_KIND = "thermal_transient"`. Constructor recibe `assembler`, `dt`, `n_steps`, `T_initial` + parámetros; método `solve() → ThermalTransientResult`. `run_yaml` despacha a `run_thermal_transient`. Integran la ecuación de **primer orden** `C·Ṫ + K·T = F`, no la de segundo orden mecánica: no admiten `rayleigh` ni condición inicial de velocidad.
- **Solvers en frecuencia / espectrales** (harmonic con `PIPELINE_KIND = "harmonic"`, response spectrum con `"spectrum"`). Constructor recibe `assembler` + parámetros del análisis; método `solve()` devuelve el resultado específico (`HarmonicResult`, `ResponseSpectrumResult`). `run_yaml` despacha a `run_harmonic` o `run_response_spectrum` según el atributo.

El **dispatch en `run_yaml`** se hace por el atributo de clase `PIPELINE_KIND` (regla C, 2026-05-18). Solvers nuevos no clásicos (que no hereden de los existentes) sólo declaran su `PIPELINE_KIND` y quedan automáticamente cableados — no requieren tocar `entry.py`.

Tras implementar, **añadir una entrada a este catálogo** siguiendo el formato de arriba y promover la spec a `status: validated`.

Un solver **no estándar** (una formulación que no cumple el criterio de admisión de Reglas.md §1: no aparece en los textos de referencia del área o ningún código general establecido la implementa) no entra en el programa principal: va a un **módulo de usuario** ([ADR 0020](adr/0020-modulos-de-usuario.md), Reglas.md §4), con código en `solidum/user/<módulo>/` (scaffolding con `/solidum-new solver <Nombre> --user <módulo>`), spec en `docs/user/<módulo>/specs/`, tests en `tests/user/<módulo>/` y entrada en una sección «Módulos de usuario — <módulo>» al final de este catálogo. Se conecta por la parte pública del programa principal: `@SolverRegistry.register`, `PIPELINE_KIND` y, si es una variante de arco que sólo cambia la restricción del paso, `ArcLengthSolver` y `solidum.math.solvers.ArcProblem` (modelo: `DissipationArcLengthSolver`). Si avanza por pasos, invoca el gancho `assembler.prepare_all_steps(U_committed)` al empezar cada intento de paso. y declara el incremento de su pseudo-tiempo (ADR 0034).

---

# Módulos de usuario — dissipation_control

> **Módulo de usuario** ([ADR 0020](adr/0020-modulos-de-usuario.md)): formulación no estándar, fuera del programa principal, en [`solidum/user/dissipation_control/`](../solidum/user/dissipation_control/), como un macro de usuario de FEAP. `import solidum` no la carga. Estuvo en el programa principal del 2026-05-19 al 2026-09-29.
>
> **Clasificación** (criterio de admisión, Reglas.md §1, 2026-09-29): **no estándar**, porque no cumple la condición (ii). Ningún código general establecido implementa de forma nativa el control por liberación de energía de Gutiérrez (2004) y Verhoosel, Remmers y Gutiérrez (2009): DIANA ofrece como restricciones del arco el *Spherical Path* y el *Updated Normal Plane*, y su método «energy based» es una regla de tamaño de paso, no esta restricción; el `PILOTAGE` de Code_Aster no la incluye entre sus tipos; en Abaqus sólo existen implementaciones de investigación mediante subrutinas de usuario.
>
> **Carga**: en YAML, `user_modules: [dissipation_control]` en el primer nivel (sin esa clave, `solver: {type: DissipationArcLengthSolver}` es un error que sugiere declararla y lista los módulos disponibles, también si el módulo ya está cargado en la sesión: la lectura sólo ve los módulos que declara el archivo); en Python, `solidum.load_user_module("dissipation_control")` o `from solidum.user.dissipation_control import DissipationArcLengthSolver`. `from solidum.math.solvers import DissipationArcLengthSolver` ya no funciona.
>
> Spec en [`docs/user/dissipation_control/specs/`](user/dissipation_control/specs/), tests en [`tests/user/dissipation_control/`](../tests/user/dissipation_control/). Los benchmarks cohesivos de su spec usan además el módulo de usuario `discontinuities` (`user_modules: [discontinuities, dissipation_control]`).

## DissipationArcLengthSolver — variante de arc-length por disipación (Gutiérrez 2004)

- **Propósito**: trazar la rama post-pico de problemas con **softening severo** controlando la disipación incremental de energía por paso en lugar de la longitud de arco euclídea. Pensado para curvas U-λ con tramos casi verticales en el plano (U, λ), incluidos los retrocesos (*snap-back*).
- **Alcance (2026-09-29)**: **daño con descarga secante** (continuo o cohesivo), la hipótesis de la que sale la expresión de `ΔE_d`, y **pequeñas deformaciones** (el criterio de arranque por la tangente de carga, desde el 2026-09-30, lo exige). **Plasticidad, fuera del alcance**: con deformación plástica la descarga no es secante; la variante para plasticidad de Verhoosel et al. (2009) queda como ampliación futura.
- **Esquema**:
  - Subclase de `ArcLengthSolver` (programa principal); reusa predictor tangente, corrector Newton, ajuste de paso, Dirichlet/MPC y backend algebraico. Su problema por paso hereda de `solidum.math.solvers.ArcProblem` y sólo redefine la restricción.
  - **Restricción de paso**: `g(ΔU, Δλ) = ½·(λ_n·F·ΔU − Δλ·F·U_n) = τ`. **Lineal** en `(ΔU, Δλ)` ⇒ corrector con una sola raíz en `ddλ`, sin selección por menor ángulo ni patología de raíces imaginarias.
  - **Tangente de carga** (desde 2026-09-30, decisión del usuario): el predictor del modo de disipación y el arranque de ese modo usan `K_L`, la tangente del último iterado convergido del paso anterior (la que tenía el Newton al converger), en lugar de la del estado consolidado, que con daño y descarga secante es la secante y anula el denominador de la restricción (`α = −½·F·K_s⁻¹·r_n ≈ 0`, sólo el residuo). Con `du_L = K_L⁻¹·F`, `α_L = ½·(λ_n·F·du_L − F·U_n) = ½·λ_n·F·(K_L⁻¹ − K_s⁻¹)·F` (más el ruido del residuo) mide el crecimiento del daño. Una resolución lineal más por paso.
  - **Switching automático cilíndrico↔disipación**: arranque del modo de disipación en el predictor cuando `|α_L| > 1e-3·½·|λ_n·F·du_L|` (la tangente de carga se separa de la secante), con `τ = initial_tau`; conmuta en el paso siguiente al inicio del daño. Sustituye desde 2026-09-30 al umbral de `ΔE_d` tras un paso cilíndrico, que en un pico anguloso no se alcanza. Vuelta a cilíndrico sin cambios: `α ≈ 0` en el predictor o `ΔE_d < dissipation_threshold·‖F_ref‖·‖U‖` tras el commit (umbral **relativo**, desde 2026-09-29 sin el piso `max(·, 1)`, que estaba en unidades de energía). Arranque obligado en cilíndrico (`α` es 0 cuando `λ_n = U_n = 0`).
  - **Predictor**: en modo cilíndrico, el del padre, orientado por el signo del producto escalar con el incremento del paso anterior. En modo de disipación, `ΔU = Δλ·du_L` con `Δλ = τ/α_L` (desde 2026-09-29 `τ/α`; con la tangente de carga desde 2026-09-30): la restricción lineal da `g = α·Δλ` y exigir `g = τ > 0` fija valor y signo; con `α < 0` el paso reduce la carga, como exige un retroceso. Antes del 2026-09-29, `sign·|τ/α|` con el signo del padre, que arrancaba en `g = −τ` cuando discrepaba de `sgn(α)`. **Sin seguimiento de inercia** de `K_t`: el diagnóstico por signo del determinante (`_negative_pivots`), que ningún solver llamaba, se retiró el 2026-09-29; un seguimiento exacto requiere LDLᵀ Bunch-Kaufman (deuda técnica #7 STATUS.md).
  - **Llegada a `max_lambda`**: la del padre (paso que cruza, no consolidado, repetido con λ fijo dentro del tramo). Sustituye desde 2026-09-23 a la salvaguarda contra el `final_step` prematuro.
  - **Detección de α≈0**: threshold relativo `|α| < 1e-6·escala`; revierte a cilíndrico. `α ≡ 0` en problemas lineales monótonos y cuando la tangente de carga vuelve a ser la secante (descarga, daño saturado). Con el arranque en `1e-3` forma una histéresis que evita oscilar entre pasos contiguos. La guarda contra la división por `α` nulo es también relativa desde 2026-09-30 (antes, `|α| < ZERO_TOL` en unidades de energía rompía el trazado con energías de ~1e-12): el trazado no depende del sistema de unidades.
- **Parámetros heredados**: todos los de `ArcLengthSolver` (`max_iter`, `max_lambda`, `initial_dlambda`, `initial_dl`, `max_steps`, factores `dl_*`, `linear_algebra`). **Nuevos**: `initial_tau` (obligatorio), `tau_grow_factor`, `tau_max_factor`, `tau_shrink_factor`, `tau_grow_iter_threshold`, `tau_shrink_iter_threshold`, `dissipation_threshold`.
- **YAML**:
  ```yaml
  user_modules: [dissipation_control]
  solver:
    type: DissipationArcLengthSolver
    initial_dlambda: 0.05
    initial_tau: 1.0e-4
    max_steps: 300
  ```
- **Cuándo usarlo**: daño con descarga secante (bulk 1D/2D o cohesivo) donde `ArcLengthSolver` cilíndrico bisecta excesivamente cerca del pico, y retrocesos por localización cuando no se quiere elegir una magnitud cinemática que controlar (la alternativa del programa principal es `IndirectDisplacementSolver`). Con un primer paso pequeño (ver el límite de abajo).
- **Cuándo NO usarlo (limitación documentada)**: cohesivo+embedded discontinuity (módulo de usuario `discontinuities`) con `K_e` stiff (`~1e13`). La activación discreta del Rankine introduce un salto en `F_int`/`K_t` que el `sign` por producto escalar no maneja graciosamente; el predictor del paso siguiente reorienta hacia descarga. Resolverlo requiere LDLᵀ Bunch-Kaufman real (item #7 deuda STATUS.md) o control por CMOD/CTOD del salto (spec separada). En problemas lineales puramente elásticos coincide con `ArcLengthSolver` cilíndrico a paridad de bits (regresión validada).
- **Retroceso (validado 2026-09-30; deuda #27)**: sigue el retroceso exacto de una barra de 10 elementos con daño localizado en uno (caso del test de `IndirectDisplacementSolver`, con sus tolerancias): 172 puntos post-pico sobre la curva exacta con distancia normalizada máxima 3.2·10⁻⁴, `u_min/u_pico = 0.616376` (el exacto) y sólo el elemento débil dañado, con `initial_dlambda = 0.02`. La rama de ablandamiento se resuelve entera en modo de disipación; al saturar el daño el solver vuelve a cilíndrico. Hasta el 2026-09-29 no lo seguía: el predictor, con la tangente secante del estado consolidado, devolvía cada paso a cilíndrico (en los tests del módulo ningún problema de Newton se construía en modo de disipación) y el arco cilíndrico se atascaba en el pico anguloso sin conmutar. Test: [`test_dctl_retroceso.py`](../tests/user/dissipation_control/test_dctl_retroceso.py). En 2D (franja de Quad4 con `IsotropicDamage2D`, medida energética, columna débil) arranca en disipación tras el inicio del daño, sigue el retroceso y la disipación de sus pasos coincide con la del material en los puntos de Gauss ([`test_dctl_dissipation_arclength.py`](../tests/user/dissipation_control/test_dctl_dissipation_arclength.py), test 6).
- **Límites conocidos (2026-09-30)**: (1) **primer paso grande**: el primer paso con daño es siempre cilíndrico, y con `initial_dlambda = 0.1` el que cruza el pico converge a otro equilibrio, con los diez elementos ablandándose, que el solver sigue después sin retroceso. Es la no unicidad del problema incremental con ablandamiento, no un defecto del método; queda fijado como caso conocido en un test. (2) **Alcance del arranque por `α_L`**: pequeñas deformaciones y descarga secante; con no linealidad geométrica o plasticidad `α_L ≠ 0` sin disipación. Supone además `rtol_force ≪ 1e-3`. (3) El paso de disipación que cruza la saturación del daño (`DAMAGE_MAX`) salta por la rama de rigidez residual (en la barra, de `ε_w ≈ 10.4·κ₀w` a `≈ 46.5·κ₀w`), sobre la curva exacta pero sin trazar el tramo intermedio.
- **Referencias**: Gutiérrez (2004), *Communications in Numerical Methods in Engineering* 20, 19-29; Verhoosel, Remmers, Gutiérrez (2009), *IJNME* 77, 1290-1321; Crisfield (1991) vol. 1 §9.4.
- **Spec**: [docs/user/dissipation_control/specs/DissipationArcLengthSolver.md](user/dissipation_control/specs/DissipationArcLengthSolver.md) (status `implemented`, validación parcial).
- **Archivo**: [solidum/user/dissipation_control/dissipation_arclength.py](../solidum/user/dissipation_control/dissipation_arclength.py).
- **Tests**: [`test_dctl_dissipation_arclength.py`](../tests/user/dissipation_control/test_dctl_dissipation_arclength.py) (con el modo de cada problema de Newton y, en la barra 1D, la disipación de los pasos de disipación frente a la analítica del material), el retroceso de la barra con daño localizado y el límite con un primer paso grande, [`test_dctl_retroceso.py`](../tests/user/dissipation_control/test_dctl_retroceso.py), el barrido de contrato del módulo (solver, gancho de inicio de paso, carga YAML), [`test_dctl_contratos.py`](../tests/user/dissipation_control/test_dctl_contratos.py), y la validación de la spec, [`test_dctl_specs.py`](../tests/user/dissipation_control/test_dctl_specs.py).
