# HarmonicSolver — respuesta forzada armónica en el dominio de la frecuencia (ADR 0009 fase 6)

> Spec de **solver nuevo**. Resuelve `(−ω²M + iωC + K)·û = F̂` para un barrido de frecuencias y devuelve la amplitud compleja `û(ω)`. Análisis lineal en frecuencia, sin transitorio.

---

## Especificación física

### 0. Descripción general

Análisis **lineal** de respuesta forzada armónica en estado estacionario. La excitación `F(t) = Re{F̂·e^{iωt}}` produce una respuesta `u(t) = Re{û(ω)·e^{iωt}}` también armónica con la misma frecuencia. El solver calcula `û(ω)` para un barrido de frecuencias. Útil para:

- Funciones de transferencia (FRFs) entrada→salida.
- Diagnóstico de resonancias previo a análisis transitorio caro.
- Respuesta forzada en estructuras con cargas periódicas (maquinaria rotante, sismo armónico, viento turbulento descompuesto en armónicos).

Hipótesis cinemáticas y material: lineales (`K` y `M` constantes). No se modelan grandes desplazamientos, plasticidad ni daño — quien quiera no linealidad debe usar `NewtonNewmarkSolver` con excitación armónica.

### 1. Ecuación de equilibrio resuelta

$$\big(-\omega^2\mathbf{M} + i\omega\mathbf{C} + \mathbf{K}\big)\,\hat{\mathbf{u}}(\omega) = \hat{\mathbf{F}}$$

para cada `ω` del barrido. `C = α·M + β·K` Rayleigh.

### 2. Condiciones iniciales / de contorno

- Apoyos Dirichlet constantes y restricciones multipunto (eliminación directa, ADR 0004).
- `F̂` ∈ ℂ^ndof. Real puro si la carga lleva fase cero; complejo si lleva fase.
- **No** hay condiciones iniciales — el estado estacionario es independiente de ellas (el transitorio se descarta por definición).
- Restricciones multipunto por el mismo operador `T`: `û = T·û_libre`. El término independiente `g` no interviene (el problema armónico es homogéneo), igual que el valor de un apoyo.

### 3. Salidas físicas

`HarmonicResult` (inmutable):

- `omega[n_omega]` frecuencias evaluadas (rad/s).
- `frequencies_hz` propiedad derivada.
- `u_complex[ndof, n_omega]` amplitud compleja del desplazamiento.
- `F_complex[ndof]` amplitud compleja de la carga (informativa).
- `singular_mask[n_omega]` las ω en que `Z(ω)` es singular (resonancia exacta sin
  amortiguamiento, §10); `singular_omega`, sus valores en rad/s.
- Métodos auxiliares: `.amplitude()` → `|û|`, `.phase()` → `arg(û)`.

---

## Formulación numérica

### 4. Esquema operativo

```
Ensamblar K, M.
C = α·M + β·K (Rayleigh).
Reducir por Dirichlet: K_red, M_red, C_red, F_red.
Rechazar el mecanismo sin masa: K_red − σ·M_red singular (σ < 0) ⇒ MasslessDofsError.
Para cada ω en el barrido:
    Z(ω) = -ω²·M_red + iω·C_red + K_red   [matriz compleja]
    û_red(ω) = Z(ω)⁻¹ · F_red             [LU complejo, LUSolver]
    (Z(ω) finita, singular y α = β = 0 ⇒ û(ω) = NaN, marcada)
    û(ω) = T · û_red(ω) [expand a globales]
```

### 5. Predictor / corrector

No aplica — un solve directo por frecuencia.

### 6. Criterio de convergencia

No aplica — esquema no iterativo. La precisión depende del backend
algebraico (`LUSolver`, SuperLU, LU complejo).

### 7. Imposición de Dirichlet y MPC

Eliminación directa idéntica a `NewmarkSolver`. En DOFs prescritos
`û = 0` (el apoyo no oscila). Las restricciones multipunto entran por
el mismo operador: `Z_red(ω) = Tᵀ·Z(ω)·T`, `F̂_red = Tᵀ·F̂` y
`û = T·û_libre` (sin `g`). Verificado con el oráculo del nodo fundido
(`tests/test_mpc_dynamic.py`).

### 8. Backend algebraico

Factorización LU compleja por frecuencia vía
`LUSolver().factorize(Z).solve(F_red)` (SuperLU). **No hay caché**: `Z`
cambia con `ω`. Coste dominante del análisis es `O(n_omega ·
coste_factorizacion(Z))`.

Posible optimización futura (fuera de esta fase): superposición modal
— ortogonalizar la respuesta sobre los primeros `n_modes` modos del
problema generalizado, lo que reduce el barrido a `n_omega` operaciones
escalares. Justifica el dispositivo cuando `n_modes ≪ n_dof` y el
operador es simétrico.

### 9. Adaptatividad / control de paso

Espaciado del barrido controlado por el usuario:

- `scale="linear"`: `np.linspace(omega_min, omega_max, n_omega)`.
- `scale="log"`: `np.geomspace(omega_min, omega_max, n_omega)` —
  apropiado para FRFs sobre rangos de varias décadas.
- Vector explícito vía `omega=...` — usuarios con criterios
  específicos (densificar alrededor de resonancias conocidas, etc.).

No hay refinamiento adaptativo de la malla de frecuencia.

### 10. Caveats numéricos

- **Resonancia exacta sin amortiguamiento**: con `C` de Rayleigh y `M`
  semidefinida, también con `K` la tangente indefinida de una etapa,
  `Z(ω)` sólo es singular en dos casos (verificación teórica del
  2026-12-25): (a) sin amortiguamiento alguno (α = β = 0), una ω que
  coincide con una frecuencia natural; (b) un mecanismo sin masa,
  `Kφ = Mφ = 0`, singular en toda ω. En (a) la respuesta estacionaria no
  está definida (infinita si la carga excita ese modo); el barrido sigue:
  esa ω queda `NaN` en `u_complex` (grados de libertad libres) y en las
  reacciones que dependen de ellos, marcada en `singular_mask`, y Solidum
  avisa (decisión del usuario del 2026-12-25). (b) detiene el análisis
  antes del barrido con el error del modal y del transitorio
  (`MasslessDofsError`). Muy cerca de ω_n, sin coincidir, la respuesta es
  grande y finita.
- **Mal condicionamiento cerca de resonancia**: la factorización LU
  pierde precisión a medida que `Z` se aproxima a la singularidad. Es
  intrínseco al método directo; superposición modal es la alternativa
  estable.
- **Cargas con fase**: `F̂` compleja requiere construcción desde código
  Python; YAML no soporta tipos complejos nativos. Si el usuario YAML
  necesita fase, debe construir el dominio programáticamente.
- **No analiza estabilidad** del estado estacionario (no aplica al
  problema lineal — el estado estacionario siempre existe y es único
  para `C` definida positiva y `K` regular).

---

## Contrato de implementación

```yaml
name: HarmonicSolver
kind: solver
status: validated

interface:
  yaml_type: HarmonicSolver
  output: HarmonicResult

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - zienkiewicz_taylor: "vol. 1 (6.ª ed.), §16.7: respuesta periódica forzada"
  general_codes:
    - abaqus: "*STEADY STATE DYNAMICS, DIRECT"
    - ansys: "HROPT,FULL"

parameters:
  - { name: omega, type: array-like | null, required: false, desc: "vector explícito (rad/s); excluye omega_min/omega_max/n_omega/scale" }
  - { name: omega_min, type: float, required: false, desc: "límite inferior del barrido (rad/s)" }
  - { name: omega_max, type: float, required: false, desc: "límite superior del barrido (rad/s)" }
  - { name: n_omega, type: int, required: false, desc: "número de puntos del barrido, default 100" }
  - { name: scale, type: str, required: false, desc: "'linear' (default) o 'log'" }
  - { name: F_amplitude, type: ndarray | null, required: false, desc: "amplitud compleja shape (ndof,); default ceros; YAML inyecta desde point_loads como real" }
  - { name: rayleigh, type: dict | null, required: false, desc: "C = α·M + β·K; sin amortiguamiento ⇒ pico singular en resonancia" }
  - { name: lumping, type: str, required: false, desc: "'consistent' (default) o 'lumped'" }

requirements:
  - "Materiales con `density` declarada (ADR 0008)."
  - "Problema lineal — `K` y `M` constantes en el barrido."

conventions:
  units:    "heredadas del modelo (ADR 0008). ω en rad/s — coherente con frecuencias de ModalSolver."
  stability: "Lineal en frecuencia — estable para C definida positiva. Mal condicionado en ω → ω_n sin amortiguamiento."

out_of_scope:
  - "Superposición modal — diferida; el barrido directo es más simple y suficiente para los tamaños actuales del catálogo."
  - "No linealidad (geométrica o material) — usar NewtonNewmarkSolver con excitación armónica."
  - "Cargas con fase declaradas desde YAML — usar construcción desde código."

acceptance:
  verification:
    - name: transfer_function_no_damping
      setup: "1 GDL con K=25, M=1; barrido en ω lejos de resonancia"
      expect: "û_real(ω) = F̂/(K − ω²M); û_imag ≈ 0"
      tol_rel: 1.0e-10
    - name: transfer_function_rayleigh_damping
      setup: "1 GDL con α-mass Rayleigh"
      expect: "û = F̂/(K − ω²M + iωc) complejo"
      tol_rel: 1.0e-9
  specific:
    - name: resonance_peak_location
      setup: "1 GDL con ξ=2% Rayleigh; barrido fino alrededor de ω_n"
      expect: "pico en ω = ω_n·√(1 − 2ξ²)"
      tol_rel: 0.01
    - name: matches_newmark_steady_state
      setup: "Newmark con F(t)=F₀cos(ωt), suficiente t_end para descartar transitorio (8τ)"
      expect: "amplitud Newmark estacionaria = |û_harmonic|"
      tol_rel: 0.02
    - name: log_sweep_geometric_spacing
      setup: "scale='log', omega_min=1, omega_max=1000, n_omega=4"
      expect: "omega = geomspace(1, 1000, 4) = [1, 10, 100, 1000]"
      tol_rel: 1.0e-12
    - name: mpc_tie_matches_merged_node
      setup: "ménsula de Frame2DEuler inclinada 30° partida en su nodo central y atada con u_s = u_m en ux, uy y rz, con el esclavo a cada lado del corte; masa consistente y concentrada, con y sin Rayleigh"
      expect: "û del modelo atado (también en el nodo duplicado) = û del modelo de nodo fundido"
      tol_rel: 1.0e-10
      ref: "tests/test_mpc_dynamic.py::test_armonico_reproduce_el_nodo_fundido"

references:
  - "Bathe, K.-J. (2014). *Finite Element Procedures*, §9.5."
  - "Clough, R. W., Penzien, J. (1993). *Dynamics of Structures*, §4.6."
  - "Chopra, A. K. (2017). *Dynamics of Structures*, cap. 4."
```

---

## Implementación

- Archivo: [solidum/math/solvers/harmonic.py](../../solidum/math/solvers/harmonic.py)
- Clase: `HarmonicSolver` (registrada en `SolverRegistry`)
- Atributo de despacho: `PIPELINE_KIND = "harmonic"` → `solidum.entry.run_harmonic` → `HarmonicResult`.
- Tests: [tests/test_harmonic.py](../../tests/test_harmonic.py) (11 tests verdes).
- Resultado: [`HarmonicResult`](../../solidum/results.py) — dataclass inmutable con `omega`, `u_complex`, `F_complex`, propiedades `frequencies_hz`, `n_omega`, métodos `amplitude()` y `phase()`.

---

## Diálogo

- *2026-05-18*: nuevo `PIPELINE_KIND = "harmonic"` añadido al despacho declarativo de `run_yaml` (regla C, ya aplicada en D2). Tercer valor del literal junto a `"modal"`, `"transient"`, `"static"`. El parser YAML inyecta automáticamente las `point_loads` del bloque estándar como `F_amplitude` real cuando el usuario no la especifica explícitamente — convención coherente con el uso de `external_forces` en análisis estáticos.
- **2026-09-30** · Auditoría de las MPC (ADR 0004): la spec declaraba las restricciones multipunto «no soportadas» y «diferidas», pero el solver ya reduce con el `T` completo (`TᵀKT`, `TᵀMT`, `TᵀCT`, `TᵀF̂`, expansión con `T`) y reproduce el oráculo del nodo fundido hasta el redondeo, con masa consistente y concentrada y con y sin Rayleigh (`tests/test_mpc_dynamic.py`). Se documentan como admitidas; `g` no interviene, como el valor de un apoyo. Sin cambio de código ni de física.
- **2026-11-09** · Reacciones de los apoyos ([ADR 0030](../adr/0030-reacciones-en-los-analisis-dinamicos.md), decisión del usuario): `R_complex` = $(\mathbf K - \omega^2\mathbf M + i\omega\mathbf C)\hat{\mathbf u} - \hat{\mathbf F}$ en los apoyos, con la parte $i\omega\mathbf C\hat{\mathbf u}$ en `R_damping_complex`. Validado contra el oscilador con amortiguamiento de rigidez a 1e-10. Test: `tests/test_dynamic_reactions.py`.
- **2026-11-09** · Sobre el estado de una etapa ([ADR 0031](../adr/0031-analisis-lineales-sobre-el-estado-de-una-etapa.md), decisión del usuario): con `continue_from(previous)` o `previous=` usa la rigidez tangente del estado que dejó la etapa (P-Δ de los corrotacionales, descarga elástica de la plasticidad, rigidez dañada) en vez de $\mathbf K(\mathbf 0)$, sin cambiar el estado. Rayleigh con esa misma rigidez. Test: `tests/test_linearized_stage.py`.
- **2026-11-27** · **Q3 del usuario: el armónico avisa de las cargas distribuidas que no aplica** («si» a la recomendación; [ADR 0044](../adr/0044-cargas-de-linea-y-diagramas-de-fuerzas-internas.md) §4). Desde el YAML la amplitud $\hat{\mathbf F}$ son sólo las cargas nodales (`point_loads`); si el archivo, o la etapa del armónico, declara `body_force`, `gravity`, `tractions` o `line_loads`, Solidum avisa de que no se aplican (`YamlParser.declared_distributed_loads`). Antes se ignoraban en silencio: con sólo `line_loads` la respuesta era nula (*medido*). No avisan el modal ni el espectral: las cargas no forman parte de esos análisis, y en una etapa que sigue a una estática son de ésa (un modal tras una estática con peso propio es un uso correcto). Pruebas: `tests/test_line_loads.py` · `TestArmonicoAvisaDeLasCargasDistribuidas`.
- **2026-12-25** · **W1: la resonancia exacta sin amortiguamiento** (decisión del usuario, «tu recomendación»; [ADR 0049](../adr/0049-errores-de-entrada-al-leer-el-yaml.md), punto 12; verificación teórica `informes/teorico/verificacion_teorica_w1_armonico_2026-12-25.md`). Con $\mathbf C$ semidefinida, $\ker\mathbf Z(\omega) = \ker(\mathbf K - \omega^2\mathbf M)\cap\ker\mathbf C$ (parte imaginaria de $\boldsymbol\phi^H\mathbf Z\boldsymbol\phi$). Con $\mathbf C = \alpha\mathbf M + \beta\mathbf K$ (α, β ≥ 0) y $\mathbf M$ semidefinida, también con $\mathbf K$ la tangente indefinida de una etapa (por el haz $(\mathbf K, \mathbf M)$, cuyos valores propios finitos son reales si no es singular), $\mathbf Z(\omega)$ sólo es singular en dos casos: (a) α = β = 0 y ω es una frecuencia natural; (b) un mecanismo sin masa, $\mathbf K\boldsymbol\phi = \mathbf M\boldsymbol\phi = \mathbf 0$, singular en toda ω. En (a) la respuesta estacionaria no está definida: si $\boldsymbol\phi^T\hat{\mathbf F} \neq 0$ (para algún $\boldsymbol\phi$ real del subespacio propio, si la multiplicidad es mayor que 1) no hay solución y $|\hat{\mathbf u}|$ crece como $1/|\omega_n^2 - \omega^2|$; si $\boldsymbol\phi^T\hat{\mathbf F} = 0$ hay infinitas soluciones y el límite al acercarse a ω es finito, así que el `NaN` es conservador. El barrido sigue; esa ω queda `NaN` en `u_complex` (grados de libertad libres; en los prescritos sigue siendo 0) y en las reacciones que dependen de ellos (convención acotada a esa columna, `singular_mask`), y Solidum avisa sin recomendar cambiar el modelo. Se marca sólo con $\mathbf Z(\omega)$ finita (con datos fuera de rango la eliminación propaga `NaN` y SuperLU la declara singular: lo detiene la comprobación del resultado finito) y sin amortiguamiento; con amortiguamiento, una $\mathbf Z$ finita y singular sólo puede ser (b). (b) se rechaza antes del barrido con una factorización de $\mathbf K - \sigma\mathbf M$, σ < 0 (singular si y sólo si $\ker\mathbf K\cap\ker\mathbf M \neq \{\mathbf 0\}$, salvo que σ sea un valor propio del haz, un caso de medida nula; el bloque $\mathbf K_{00}$ de los grados de libertad sin masa daría falsos positivos con una tangente indefinida), con el error del modal y del transitorio (`MasslessDofsError`, `massless_mechanism`). Antes, la resonancia terminaba como completado con `NaN` en silencio (`spsolve`), y con la comprobación del resultado finito se habría detenido con una causa falsa («revise las unidades»); ahora cada ω se factoriza con `LUSolver`, que sólo declara singular un pivote exactamente nulo. Texto del aviso y del mecanismo aprobados por el usuario el 2026-12-25. Testigo: barra con $k = 4$, $m = 1$, barrido 1, 2, 3 rad/s: $\hat u = 1/3$ y $-0{,}2$ (exactos) y `NaN` en ω = 2. Pruebas: `tests/test_nonfinite_result.py` (resonancia y mecanismo), `tests/test_linalg_superlu_failures.py`, testigos de `p4_armonico` en `tests/test_yaml_mutations.py`.
