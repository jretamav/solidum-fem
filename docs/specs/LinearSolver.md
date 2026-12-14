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

**Esfuerzos iniciales** (decisión del usuario del 2026-11-30, spec `Quad4TL` Q12). El análisis lineal es la linealización completa en $\mathbf u = \mathbf 0$: con fuerzas internas en $\mathbf u = \mathbf 0$ (cables pretensados), $\mathbf K_0\,\mathbf U = \mathbf F_{\text{ext}} - \mathbf F_{\text{int}}(\mathbf 0)$, la primera iteración de Newton desde $\mathbf u = \mathbf 0$. $\mathbf K_0$ y $\mathbf F_{\text{int}}(\mathbf 0)$ se evalúan con la cinemática linealizada de los elementos (`compute_linearized_state`; `initial_internal_forces`, una vez al factorizar). Sin esfuerzos iniciales $\mathbf F_{\text{int}}(\mathbf 0) = \mathbf 0$ y la ecuación es la de arriba.

### 2. Condiciones de contorno

Apoyos Dirichlet (homogéneos $u_s = 0$ o no homogéneos $u_s = g$) eliminados directamente por ADR 0004 fase 1. Restricciones lineales multipunto admitidas vía transformación $\mathbf T$ + offset $\mathbf g$ (ADR 0004 fase 2). El sistema reducido se resuelve en DOFs libres:

$$\mathbf K_{\text{red}} = \mathbf T^\top \mathbf K\,\mathbf T, \qquad \mathbf F_{\text{red}} = \mathbf T^\top\,(\mathbf F - \mathbf K\,\mathbf g)$$

### 3. Salidas físicas

- Vector de desplazamientos global $\mathbf U \in \mathbb R^{n_{\text{dof}}}$ (libres + prescritos consistentes).
- Reacciones se recuperan a posteriori vía `domain.reactions(U)`.
- Esfuerzos en puntos de Gauss vía `domain.recompute_gauss_state(U)`.
- El resultado se envuelve en `SolveResult` por la capa pública (`solidum.run`).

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
- **Cache desactualizado**: si el modelo se modifica entre `solve` calls sin llamar a `invalidate_cache`, los resultados serán inconsistentes. La política deliberada es **cache silenciosa** (no se detectan modificaciones del modelo automáticamente) por velocidad — la responsabilidad de invalidar es del usuario.
- **No es no lineal**: si el problema es no lineal (material plástico, geometría corotacional con cargas significativas) usar `NonlinearSolver`. Este solver evaluará la tangente en estado virgen ($\mathbf U = 0$) y producirá una respuesta lineal incorrecta sin avisar.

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
