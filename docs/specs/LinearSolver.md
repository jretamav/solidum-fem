# LinearSolver — Análisis estático lineal en un solo paso

> Spec **retroactiva**: el solver existe desde la primera fase del proyecto y está validado por la inmensa mayoría de tests del pipeline estático. Esta spec lo documenta sin cambiar comportamiento — H-5.3 de la auditoría 2026-05-18.

---

## Especificación física

### 0. Descripción general

Análisis estático **lineal** de una estructura discretizada por FEM: resolución directa del sistema algebraico `K·U = F`. Hipótesis: linealidad geométrica y material (tangente constante = rigidez secante), apoyos Dirichlet (homogéneos o no homogéneos), restricciones lineales multipunto opcionales (ADR 0004). Sin iteración. Sin historia de carga.

### 1. Ecuación de equilibrio resuelta

Forma fuerte semidiscreta:

$$\mathbf K\,\mathbf U \;=\; \mathbf F_{\text{ext}}$$

donde $\mathbf K$ es la matriz de rigidez global ensamblada, $\mathbf U$ los desplazamientos nodales (incluidos los Dirichlet) y $\mathbf F_{\text{ext}}$ las cargas externas (incluidas peso propio si está activado).

**Esfuerzos iniciales** (decisión del usuario del 2026-11-30, spec `Quad4TL` Q12). El análisis lineal es la linealización completa en $\mathbf u = \mathbf 0$: con fuerzas internas en $\mathbf u = \mathbf 0$ (cables pretensados), $\mathbf K_0\,\mathbf U = \mathbf F_{\text{ext}} - \mathbf F_{\text{int}}(\mathbf 0)$, la primera iteración de Newton desde $\mathbf u = \mathbf 0$. $\mathbf K_0$ y $\mathbf F_{\text{int}}(\mathbf 0)$ se evalúan con la cinemática linealizada de los elementos (`compute_linearized_state`) en una sola pasada, la que instala la base de linealización (`LinearizationBase`, ADR 0048), una vez al factorizar. Sin esfuerzos iniciales $\mathbf F_{\text{int}}(\mathbf 0) = \mathbf 0$ y la ecuación es la de arriba.

**Materiales no lineales: linealización también del material** (decisión del usuario del 2026-12-08, spec `Quad4TL` Q16; ADR 0048). Todo análisis de rigidez fija (este y los integradores lineales en el tiempo, spec `NewmarkSolver` §1) es la linealización completa del modelo, cinemática **y material**, en un **estado base** $(\mathbf u_b, \mathbf q_b)$, con $\mathbf q_b$ las variables internas confirmadas. En el estático lineal sin etapa, $\mathbf u_b = \mathbf 0$ con el estado virgen; si el modelo ya tiene historia confirmada (un análisis anterior sobre el mismo ensamblador) y no se indica la etapa que se continúa (`previous=`), es **error**, que pide `previous=` o un modelo nuevo (decisión del usuario del 2026-12-08, Q16 (c): en $\mathbf u = \mathbf 0$ con la historia guardada el material daría una rigidez que nadie eligió, p. ej. la de carga de una barra que fluiría en compresión); sobre una etapa, $\mathbf u_b = \mathbf u_s$ (la perturbación del ADR 0031 §5, que ya era esta linealización). En cada punto material (punto de integración o fibra) el material responde con su linealización en el estado base y **no actualiza ni confirma** variables internas:

$$\boldsymbol\sigma_{\text{lin}} = \boldsymbol\sigma_b + \mathbb D_b : (\boldsymbol\varepsilon - \boldsymbol\varepsilon_b),$$

con $\boldsymbol\varepsilon_b$, $\boldsymbol\sigma_b$ los del estado base y $\mathbb D_b$ la tangente que da el material desde $\mathbf q_b$ con incremento nulo, la misma rigidez del ADR 0031: la elástica de descarga en plasticidad, la secante dañada $(1-d_b)\,\mathbb C$ en daño con el daño confirmado (en IMPL-EX, el extrapolado), la secante de la grieta en la grieta fija, la de la rama vigente en un cable ($EA$ tenso, 0 flojo). El teórico midió que todo material σ–ε, cohesivo y de adherencia del registro da con incremento nulo la tangente de descarga (400 estados aleatorios por material, 0 fallos); la excepción, el contacto con fricción deslizando, depende del redondeo y está rechazado en los análisis lineales (`ensure_no_unilateral_interfaces`). Las **leyes tracción–salto** (interfaces cohesivas, adherencia barra–sólido) se linealizan igual: $\mathbf t_{\text{lin}} = \mathbf t_b + \mathbf T_b\,(\boldsymbol\delta - \boldsymbol\delta_b)$, con $\mathbf T_b$ la secante dañada en las cohesivas y $k_0$ en la adherencia, y energía $\psi_b + \mathbf t_b\cdot(\boldsymbol\delta - \boldsymbol\delta_b) + \tfrac12(\boldsymbol\delta - \boldsymbol\delta_b)^\top\mathbf T_b(\boldsymbol\delta - \boldsymbol\delta_b)$. En las **secciones por fibras** cada fibra es un punto material con su linealización; la sección se linealiza como un todo, $\mathbf s_{\text{lin}} = \mathbf s_b + \mathbf k_b(\mathbf e - \mathbf e_b)$, que coincide exactamente con la suma de las de sus fibras porque la deformación de cada fibra es lineal en $\mathbf e$. Desde el estado virgen, $\mathbb D_b = \mathbb C$ y $\boldsymbol\sigma_b$ es el esfuerzo inicial (cero salvo pretensión). La fuerza interna del modelo es entonces exactamente

$$\mathbf F_{\text{int,lin}}(\mathbf u) = \mathbf F_{\text{int}}(\mathbf u_b) + \mathbf K_b\,(\mathbf u - \mathbf u_b), \qquad \mathbf K_b\,\mathbf U = \mathbf F_{\text{ext}} - \mathbf F_{\text{int}}(\mathbf u_b) + \mathbf K_b\,\mathbf u_b,$$

que con $\mathbf u_b = \mathbf 0$ es la ecuación de Q12 y con $\mathbf u_b = \mathbf u_s$ en equilibrio ($\mathbf F_{\text{int}}(\mathbf u_s) = \mathbf F_s$) es $\mathbf K_b\,\Delta\mathbf U = \Delta\mathbf F$. Consecuencias que la salida no oculta (es lo que supone un análisis lineal; para lo contrario, `NonlinearSolver`): un cable puede reportar compresión, y uno sin pretensión no aporta rigidez; un concreto sin resistencia a tracción (`ManderConcrete1D` con `ft = 0`, el valor por omisión, también en las secciones por fibras) conserva en tracción la rigidez de la sección no agrietada, $E$ en cada fibra (la tangente con incremento nulo desde el estado virgen es la de la rama de compresión); un material con resistencia, esfuerzos por encima de ella; una grieta que se cierra no recupera rigidez y una cerrada que se abre no la pierde; una interfaz cohesiva dañada se interpenetra con la secante; en un vértice de la superficie de fluencia (ápice de Drucker-Prager) la rigidez elástica vale sólo hacia el interior del dominio elástico. La **perturbación estática** sobre una etapa se resuelve en incrementos, $\mathbf K_b\,\Delta\mathbf U = \Delta\mathbf F$, como hoy: con la forma completa, el residuo con que convergió la etapa entraría en la constante, $\mathbf U - \mathbf u_s = \mathbf K_b^{-1}(\mathbf F_s - \mathbf F_{\text{int}}(\mathbf u_s)) \neq \mathbf 0$ sin carga nueva, y dos casos dejarían de superponerse exactamente (*calculado* por el teórico). **Energías**: el modelo linealizado es conservativo, con potencial $\mathbf F_{\text{int}}(\mathbf u_b)\cdot\Delta\mathbf u + \tfrac12\Delta\mathbf u^\top\mathbf K_b\Delta\mathbf u$; `dissipated` = 0 con cualquier material; desde el estado virgen sin esfuerzos iniciales, `elastic` = ½·Uᵀ·K₀·U = `external_work`. Con pretensión, `elastic` = ½·U·F_int,lin difiere de la energía almacenada en ½·F_int(0)·U (error ya declarado en el ADR 0038) y `external_work` es el cambio de energía del modelo linealizado, no el trabajo de las cargas. La guarda de las energías con materiales sin descarga secante (`SECANT_UNLOADING`, ADR 0038) no cambia. Una etapa no lineal que continúe un estático lineal parte de $\mathbf U$ con las variables internas del estado base; si la respuesta lineal salió del rango en que el material es lineal, empieza fuera de equilibrio y avisa (comprobación de etapa del ADR 0026). Antes de esta decisión la salida evaluaba el material no lineal en $\boldsymbol\varepsilon_{\text{lin}}$ y lo confirmaba: con daño a dos veces el pico, $N/F$ = 0.48 y $d$ = 0.52 confirmado (*medido*, spec `Quad4TL`, Diálogo del 2026-12-08). **Salida de una perturbación** (decisión del usuario del 2026-12-09, Q16 (d)): esfuerzos y fuerzas internas **totales**, $\boldsymbol\sigma_{\text{lin}}$ en cada punto y, en los elementos 1D, las del estado base más $\mathbf K_{b,e}\,\Delta\mathbf u_e$ (ADR 0031 §5); von Mises y los principales sobre el total; las variables internas escritas, las de la base. Lo superponible entre casos sobre la misma etapa es el incremento (total menos base).

### 2. Condiciones de contorno

Apoyos Dirichlet (homogéneos $u_s = 0$ o no homogéneos $u_s = g$) eliminados directamente por ADR 0004 fase 1. Restricciones lineales multipunto admitidas vía transformación $\mathbf T$ + offset $\mathbf g$ (ADR 0004 fase 2). El sistema reducido se resuelve en DOFs libres:

$$\mathbf K_{\text{red}} = \mathbf T^\top \mathbf K\,\mathbf T, \qquad \mathbf F_{\text{red}} = \mathbf T^\top\,(\mathbf F - \mathbf K\,\mathbf g)$$

### 3. Salidas físicas

- Vector de desplazamientos global $\mathbf U \in \mathbb R^{n_{\text{dof}}}$ (libres + prescritos consistentes).
- Reacciones se recuperan a posteriori vía `domain.reactions(U)`.
- Esfuerzos en puntos de Gauss vía `domain.recompute_gauss_state(U)`.
- El resultado se envuelve en `SolveResult` por la capa pública (`solidum.run`).
- **Salida de la perturbación estática en un YAML con etapas** (Q16 (g) y (g2); ADR 0048 punto 10, paso C-ii): archivos propios `<modelo>_<etapa>…` (historia, VTK final, nube de puntos, texto, diagramas), con la fila del estado base (factor 0) y la perturbada (factor 1); la carga aplicada de la rama es la de la etapa base más la de la perturbación, y sus reacciones y fuerzas internas son las del resultado. La energía almacenada de la rama es la del modelo linealizado, $E = E_b + (W - W_b)$, con la disipada de la base. Los diagramas de los elementos 1D, los de `SolveResult.internal_forces_along`: sobre una etapa no lineal, con los ejes y la longitud del estado base y sus términos geométricos (spec `Frame2DEulerCorot` §11); sobre un estático lineal (base en $\mathbf u = \mathbf 0$), con los de la referencia y sin términos geométricos. La línea principal termina en el último estado que cambió (un estático lineal da su fila).

---

## Formulación numérica

### 4. Esquema operativo

Un solo paso:

1. Ensamblar $\mathbf K$ (sparse COO → CSR) con caché topológica del Assembler.
2. Aplicar la reducción ADR 0004: $\mathbf K_{\text{red}}$, $\mathbf F_{\text{red}}$, operadores $\mathbf T$ y $\mathbf g$.
3. Calcular $\mathbf F_{\text{dir}} = \mathbf T^\top\,(\mathbf K\,\mathbf g)$ (contribución de Dirichlet no homogéneo).
4. Factorizar $\mathbf K_{\text{red}}$ con el backend algebraico seleccionado.
5. Resolver $\mathbf U_{\text{red}} = \mathbf K_{\text{red}}^{-1}\,(\mathbf F_{\text{red}} - \mathbf F_{\text{dir}})$.
6. Expandir $\mathbf U = \mathbf T\,\mathbf U_{\text{red}} + \mathbf g$.

### 5. Predictor / corrector

No aplica — solver no iterativo.

### 6. Criterio de convergencia

No aplica — la solución directa es exacta (a precisión de máquina y condicionamiento de $\mathbf K$).

### 7. Imposición de Dirichlet y MPC

ADR 0004 fase 1 (eliminación directa de apoyos) y fase 2 (transformación $\mathbf T$ + offset $\mathbf g$ para MPC). Manejados uniformemente por `Assembler.reduce(...)`.

### 8. Backend algebraico

Despacho automático (ADR 0003, ampliado por ADR 0017):

- Si el dominio es **simétrico** (todos los materiales con tangente simétrica) ⇒ se asume PD y se factoriza con **Cholesky** (CHOLMOD) si `scikit-sparse` está instalado.
- Si no, o si el dominio declara material **no simétrico** ⇒ **Pardiso** (Intel MKL, multihilo) si `pypardiso` está instalado; si no, **LU** (SuperLU).
- Si Cholesky reporta no-positividad (casi-singular o mal condicionado) ⇒ **fallback automático** al siguiente backend.

Override manual: parámetro `linear_algebra ∈ {"auto", "cholesky", "pardiso", "lu", "iterative[:amg|jacobi|none]"}`. El iterativo (ADR 0018) nunca se elige de forma automática; sobre una matriz no simétrica cae al directo con aviso.

**Red de seguridad (ADR 0019)**. Antes de factorizar se comprueba que el modelo no es un **mecanismo rígido** (`MechanismError`, con el movimiento libre descrito). Tras factorizar se buscan **mecanismos internos** y tras resolver se exige que la solución **resuelva el sistema**: el error hacia atrás normado de la solución, escalado por la diagonal, `η = ‖r̃‖/(‖K̃‖·‖ũ‖ + ‖F̃‖) ≤ 10⁻¹⁰` (`K̃ = D^-½·K·D^-½`, `D = diag(K)`) (los dos con `IllPosedSystemError`). Hasta el 2026-10-20 se exigía `‖F − K·u‖ ≤ 1e-8·‖F‖`, que un solver directo estable no garantiza con rigideces muy desproporcionadas (su residuo es del orden de `ε·‖K‖·‖u‖`): rechazaba zonas rígidas ×1e6 en mm y ν = 0.4999999, y la propia suite llegaba a 5.7e-9. Antes de esta red, un modelo mal apoyado devolvía en silencio desplazamientos de miles de kilómetros.

Un mecanismo interno se reconoce por su energía (ampliación del 2026-10-20, decisión del usuario): los tres backends directos exponen sus pivotes pequeños frente a la diagonal, `|U_ii|/√(|K_rr|·|K_cc|) < 1e-8` (SuperLU con la diagonal de `U`, Cholesky con los pivotes de `LDLᵀ` y su permutación, Pardiso con `pardiso_getdiag` sobre su matriz escalada); con alguno, se calcula con la misma factorización el modo de menor energía de `K·v = λ·diag(K)·v` (iteración inversa en bloque), y es un mecanismo si no deforma ninguno de los elementos que mueve (energía relativa `< 1e-12`). El error nombra esos elementos y, si se mueven como un sólido rígido, el movimiento ("giro alrededor del eje z que pasa por (1, 1)"). Un contraste de rigidez legítimo (zonas rígidas, ν cerca de 1/2) da pivotes pequeños, pero su modo deforma algún elemento y pasa. Si la factorización no se completa (pivote exactamente nulo), el modo se calcula con la de `K + σ·diag(K)` (`σ = 1e-10`, mismos modos), así que también ese caso sale localizado. Una factorización directa que no llega a completarse (pivote exactamente nulo o fila vacía: un nudo o grado de libertad sin rigidez) da también `IllPosedSystemError`, y no el `RuntimeError` del backend. El backend iterativo no tiene pivotes que inspeccionar: el solver avisa en el log, una vez por análisis, de que un mecanismo interno que la carga no active no se comprueba, y de cómo comprobarlo (análisis modal con densidad, o el solver directo).

**Cache de factorización (ADR 0003 fase 2)**: la primera llamada a `solve` ensambla $\mathbf K$, reduce y factoriza; la factorización se guarda en el solver. Llamadas posteriores con un $\mathbf F$ distinto reutilizan el factor sin reensamblaje — el coste se reduce a una resolución triangular barata. Si el usuario modifica el modelo entre llamadas (nuevos elementos, BCs, materiales) debe invocar `invalidate_cache()` explícitamente.

### 9. Adaptatividad / control de paso

No aplica.

### 10. Caveats numéricos

- **Modelos mal planteados**: un mecanismo rígido se rechaza antes de resolver y uno interno tras resolver (ADR 0019). Queda sin detectar el mal condicionamiento sin singularidad (rigideces muy desproporcionadas): un directo es estable hacia atrás y el residuo sale pequeño aunque el error de la solución pueda no serlo. Con `linear_algebra: iterative`, un mecanismo interno que la carga no activa tampoco se detecta; se avisa.
- **Suposición de PD por simetría**: el despachador asume que un dominio con materiales simétricos tiene $\mathbf K$ positiva definida. Es cierto para elasticidad estándar con suficientes apoyos; falso para casos degenerados (apoyos insuficientes, modos rígidos no restringidos, casi-singularidad geométrica). El fallback Cholesky→LU cubre estos casos.
- **Cache desactualizado**: la factorización está ligada a la base de linealización (ADR 0048): un cambio de topología (elementos añadidos o sustituidos), un análisis que confirma estado o `Assembler.invalidate` la retiran, y el siguiente `solve` vuelve a factorizar (o da el error (c) de §1 si el modelo ya tiene historia). Un cambio que no deja huella (un material o un espesor cambiados dentro de un elemento existente) sigue sin detectarse: hay que llamar a `invalidate_cache`.
- **No es no lineal**: si el problema es no lineal (material plástico, geometría corotacional con cargas significativas) usar `NonlinearSolver`. Este solver da la respuesta del modelo linealizado en el estado base (§1), sin avisar de que el material o la geometría saldrían de su rango lineal.

---

## Contrato de implementación

```yaml
name: LinearSolver
kind: solver
status: validated

interface:
  yaml_type: linear
  output: SolveResult
  pipeline_kind: static

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - bathe: "cap. 8 (solución de K·U = R en análisis estático)"
  general_codes:
    - abaqus: "*STATIC (lineal)"
    - opensees: "integrator LoadControl + algorithm Linear"

parameters:
  - { name: linear_algebra, type: str, required: false, default: "auto",
      desc: "Selección del backend algebraico: 'auto' (Cholesky → Pardiso → LU según simetría y dependencias instaladas), 'cholesky', 'pardiso', 'lu', 'iterative[:amg|jacobi|none]' (ADR 0003, 0017, 0018)" }

requirements:
  - "Modelo lineal: materiales con tangente constante, geometría no corotacional o cargas suficientemente pequeñas"
  - "Apoyos suficientes para descartar modos rígidos (estructura cinemáticamente estable)"
  - "Compatibilidad ensamblaje-elemento-material verificada por Domain"

conventions:
  units: "heredadas del modelo (ADR 0008)"
  stability: "trivial — un solo paso"

out_of_scope:
  - "Análisis no lineal ⇒ usar NonlinearSolver"
  - "Snap-through / snap-back ⇒ usar ArcLengthSolver"
  - "Análisis dinámico ⇒ usar NewmarkSolver, HHTSolver, etc."
  - "Mal condicionamiento sin singularidad: no hay estimador de condición (ADR 0019)"
  - "Mecanismo interno que la carga no activa con el backend iterativo: sin pivotes que inspeccionar; sólo aviso (ADR 0019)"

acceptance:
  verification:
    - name: viga_en_voladizo_carga_puntual
      setup: "viga de Frame2DEuler en voladizo con carga puntual P en el extremo"
      expect: "δ = P·L³/(3·E·I) ± O(elementos)"
      tol_rel: 1.0e-8
    - name: barra_traccion_uniaxial
      setup: "Truss2D, longitud L, área A, carga axial F"
      expect: "δ = F·L/(E·A) exacto (sin discretización)"
      tol_rel: 1.0e-12
    - name: convergencia_h
      setup: "viga discretizada con N elementos, N ∈ {2, 4, 8, 16}"
      expect: "error decrece con orden teórico del elemento (4 para Hermite cúbicos)"
      tol_rel: 0.1
    - name: reactions_equilibrio
      setup: "estructura cargada en una dirección"
      expect: "Σ(reacciones) + Σ(cargas externas) ≈ 0 (Newton 3ª ley)"
      tol_abs: 1.0e-9
    - name: dirichlet_no_homogeneo
      setup: "barra con apoyo prescrito u_s = g ≠ 0 en un extremo"
      expect: "solución exacta esperada (translación rígida + alargamiento si carga)"
      tol_rel: 1.0e-12
    - name: cache_factorizacion
      setup: "dos llamadas consecutivas a solve con F distintos sin invalidar cache"
      expect: "segunda llamada reutiliza el factor (mensaje de log diferenciado); resultado igual al cómputo desde cero"
      tol_rel: 1.0e-12
    - name: fallback_cholesky_lu
      setup: "matriz simétrica pero casi-singular o no PD efectiva (mecanismo cinemático añadido y luego soltado)"
      expect: "Cholesky aborta, LU resuelve sin fallar"
    - name: mpc_simple
      setup: "Quad4 con MPC u_2 = u_1 (master/slave)"
      expect: "u_2 = u_1 en la solución, equilibrio respetado"
      tol_abs: 1.0e-12
    - name: mecanismo_interno_no_activado
      setup: "armadura Pratt del ejemplo 11 sin la diagonal del segundo panel, carga horizontal que no activa el mecanismo; backends lu, pardiso y cholesky"
      expect: "IllPosedSystemError por pivote nulo con los tres backends directos (ADR 0019, capa 3; Cholesky desde el 2026-09-30)"
    - name: aviso_backend_iterativo
      setup: "misma armadura con linear_algebra: iterative"
      expect: "solución con un único aviso por análisis de que el mecanismo interno no se comprueba"

references:
  - "Bathe K.J. (2014). Finite Element Procedures. Prentice Hall. §2."
  - "Cook R.D., Malkus D.S., Plesha M.E., Witt R.J. (2002). Concepts and Applications of FEA. Wiley. §2.4 (eliminación de DOFs Dirichlet)."
  - "ADR 0003 — selección automática de backend algebraico."
  - "ADR 0004 — manejo de Dirichlet y constraints lineales."
```

---

## Implementación

- **Archivo**: [solidum/math/solvers/linear.py](../../solidum/math/solvers/linear.py).
- **Clase**: `LinearSolver`, registrada vía `@SolverRegistry.register` con `PIPELINE_KIND = "static"`.
- **Cache**: atributos `_factor`, `_T`, `_g_full`, `_F_dir`, `_n_free` se rellenan lazy en la primera llamada a `solve`. Método público `invalidate_cache()` los pone a `None` para forzar reensamblaje.
- **Fallback Cholesky→LU**: capturado en `_build_cache` vía `CholeskyNotPositiveDefiniteError` (ADR 0003 §5); registra un warning y reintenta con LU.
- **Red de seguridad (ADR 0019)**: `ensure_statically_restrained` en `_build_cache` antes de factorizar; una factorización que falla se traduce a `IllPosedSystemError(factorization_error=...)`; `warn_if_pivots_unavailable` sobre el factor (aviso del backend iterativo, una vez por factorización); `ensure_no_internal_mechanisms` tras factorizar (mecanismos internos, una vez por factorización); `check_linear_solution` tras cada `solve` (error hacia atrás, con la escala de `backward_error_scaling` calculada una vez por factorización). Todas en `solidum/math/solvers/model_checks.py`. Pruebas: [`test_model_safety_net.py`](../../tests/test_model_safety_net.py), [`test_safety_net_initial_tangent.py`](../../tests/test_safety_net_initial_tangent.py) (aviso del iterativo, factorización imposible), [`test_linalg_cholesky.py`](../../tests/test_linalg_cholesky.py) (Cholesky) y [`test_internal_mechanisms.py`](../../tests/test_internal_mechanisms.py) (mecanismos internos por la energía del modo).
- **Entrypoint público**: `solidum.run(domain, solver=LinearSolver(assembler), F_applied=...)` o `solidum.run_yaml(path)`, que despacha por `PIPELINE_KIND` (regla C de la auditoría).
- **Tests**: cobertura masiva implícita — prácticamente todos los tests del pipeline estático lineal lo usan. Tests específicos del cache: `tests/test_solver_robustness.py::test_linear_solver_cache_reuse`.

---

## Diálogo

- **2026-10-20** · Capa 2 del ADR 0019 (decisión del usuario): el residuo relativo `‖F − K·u‖/‖F‖ ≤ 1e-8` se sustituye por el error hacia atrás normado escalado por la diagonal `≤ 1e-10`. Sin cambio de resultados; deja de rechazar contrastes de rigidez legítimos. Pruebas: [`test_backward_error.py`](../../tests/test_backward_error.py).
- **2026-10-20** · Ampliación del ADR 0019 (decisión del usuario): un mecanismo interno ya no se declara por el tamaño de un pivote (`|p| < 1e-13·max|K|`, que dependía de las unidades y dejaba pasar los mecanismos de modelos de unos miles de grados de libertad, cuyo pivote es ruido de redondeo que crece con el tamaño) sino por la energía del modo de menor energía de `K·v = λ·diag(K)·v`, calculado con la factorización existente cuando algún pivote es pequeño frente a la diagonal (`n_small_pivots`, filtro `SUSPECT_PIVOT_RTOL = 1e-8`): es un mecanismo si no deforma ninguno de los elementos que mueve (energía relativa `< MECHANISM_ENERGY_RTOL = 1e-12`). El mensaje nombra los elementos y describe el movimiento. Sin cambio de resultados en los modelos que se resolvían. Pruebas: [`test_internal_mechanisms.py`](../../tests/test_internal_mechanisms.py).
- **2026-05-19** · Spec creada retroactivamente para cerrar el hueco H-5.3. Solver anterior a la convención de specs validadas. La cache de factorización se añadió en la sesión de saneamiento post-auditoría (commit `b517718`, H-4.2); esta spec recoge ese comportamiento como parte del contrato actual.
- **2026-09-22** · Auditoría global: `invalidate_cache()` invalida también las cachés del `Assembler`; además el `ConstraintSet` se reconstruye solo por huella de las restricciones, así que un apoyo añadido tras el primer `solve` surte efecto (antes se ignoraba en silencio). `solidum.run` comitea el estado final.
- **2026-09-30** · Cierres del ADR 0019: el backend Cholesky cuenta sus pivotes nulos (deuda #28) y la capa 3 actúa con los tres directos; una factorización que no se completa da `IllPosedSystemError` en vez del error del backend; con el backend iterativo, aviso explícito una vez por análisis. Sin cambio de resultados en modelos bien planteados. Corregido en `out_of_scope` un punto obsoleto desde el 2026-09-23 (la detección de modos rígidos existe).
- **2026-09-23** · ADR 0017, 0018 y 0019: el despacho automático incluye Pardiso entre Cholesky y LU; `linear_algebra` admite `pardiso` e `iterative[:amg|jacobi|none]`; red de seguridad (mecanismo rígido antes de factorizar, equilibrio y pivotes nulos tras resolver). Corregidas dos inexactitudes previas de esta spec: Cholesky nunca se hizo con `splu` en modo simétrico (es CHOLMOD, opcional) y el entrypoint `solidum.run_static` no existe (es `solidum.run`).
- **2026-11-09** · Como etapa ([ADR 0031](../adr/0031-analisis-lineales-sobre-el-estado-de-una-etapa.md) §5, decisión del usuario): `solidum.run(..., previous=etapa)` es una perturbación lineal, $\mathbf K_t(\mathbf u_b)\Delta\mathbf U = \Delta\mathbf F$, con reacciones y fuerzas internas lineales; no cambia el estado (`perturbation = True`), así que los casos son superponibles y no se puede continuar. Test: `tests/test_linear_perturbation.py`.
- **2026-11-30** · Esfuerzos iniciales (spec `Quad4TL` Q12, decisión del usuario, «opcion 1»): $\mathbf K_0\,\mathbf U = \mathbf F - \mathbf F_{\text{int}}(\mathbf 0)$ (§1). Antes se omitía $\mathbf F_{\text{int}}(\mathbf 0)$: en dos cables pretensados en V el desplazamiento salía con el signo contrario y las reacciones no equilibraban la carga (*medido*). Prueba: `tests/test_corot_linear_analysis.py`. Esta entrada y §1 se añadieron el 2026-12-07: el cambio entró en `90db534` sin actualizar esta spec.
- **2026-12-08** · Materiales no lineales (spec `Quad4TL` Q16, decisión del usuario, «Tu recomendación»): linealización también del material en el estado base, sin actualizar ni confirmar variables internas (§1, §10; ADR 0048). Pendiente de la revisión del teórico antes de programar.
- **2026-12-08** · Q16 (c) (decisión del usuario, «Tu recomendación»): sin `previous=` sobre un modelo con historia confirmada, error (§1).
- **2026-12-09** · Q16 (d) (decisión del usuario, «La que tu recomiendes»; cierra Q6 de `Quad4TL`): la salida de una perturbación reporta esfuerzos y fuerzas internas totales (§1).
- **2026-12-09** · Retoques de la revisión del teórico (`informes/teorico/revision_spec_q16_2026-12-08.md`, hallazgos 3, 8, 10 y 11) aplicados en §1: leyes tracción–salto y fibras, lista de consecuencias, perturbación estática en incrementos, energías del modelo linealizado. ADR 0048 reescrito (2026-12-09).
- **2026-12-14** · Concreto sin resistencia a tracción en el análisis lineal (decisión del usuario, «tu recomendación»; consulta del teórico `informes/teorico/consulta_q16_paso_a_2026-12-14.md`, (b3)): se añade a la lista de consecuencias de §1 que `ManderConcrete1D` con `ft = 0` (valor por omisión) y las fibras que lo usan conservan en tracción la rigidez no agrietada. Sólo documentación: la regla del incremento nulo ya lo decidía y no cambia ningún resultado. Cifras del teórico (*medido*): sección de 0.30 × 0.50 m con 6 barras, rigidez de un lado en flexión pura 0.619·EI₀ y en tracción pura 0.140·EA₀; el análisis lineal usa EI₀ y EA₀. Descartado un aviso cuando alguna fibra quede en tracción: saldría en casi toda viga de concreto en flexión. Pasa al manual de usuario con el paso A.
- **2026-12-14** · Paso A del ADR 0048 implementado (§1): base virgen en $\mathbf u = \mathbf 0$ con cada punto linealizado (las familias por lotes con la ley afín $\boldsymbol\sigma_0 + \mathbb D_0\boldsymbol\varepsilon$ del material; el camino por elemento con la respuesta de cada punto capturada en $\mathbf u = \mathbf 0$, que conserva la pretensión de los cables), commit de salida sólo de los esfuerzos, error (c), perturbación con $\mathbf K_b$ y $\mathbf F_{\text{int}}$ de la base. La salida nueva de la perturbación (esfuerzos totales, historia de rama) llega en el paso C. Pruebas: `tests/test_linearization_base.py` (15 de ellas fallan con el código anterior, *medido*).
- **2026-12-16** · Paso C-ii del ADR 0048 implementado (§3): la perturbación estática escribe su salida en archivos propios, con la energía del modelo linealizado (Q16 (g2), decisión del usuario del 2026-12-16) y los diagramas de `SolveResult.internal_forces_along`. Sobre un estático lineal, el diagrama ya no suma términos geométricos (consulta del teórico del 2026-12-16): antes se apartaba de sus propios extremos en $\Delta l\cdot V_{i,b}$, 59 N·m en un marco corrotacional (*medido*). Tras el estático lineal, la salida por punto en otro $\mathbf U$ ya no lee el registro del estático (84.6 % *medido* en una perturbación). Cambio de salidas existentes: en `[lineal, LinearSolver]` la línea principal termina en el estado lineal. Pruebas: `tests/test_static_perturbation_output.py`.
