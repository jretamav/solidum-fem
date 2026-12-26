# Análisis Dinámico

Solidum FEM expone el subsistema modal/dinámico/espectral **completo** (ADR 0009 cerrado en su totalidad 2026-05-18). Cubre los siete regímenes canónicos de la mecánica computacional clásica:

1. **Modal**: autovalores generalizados $\mathbf K \boldsymbol\phi = \omega^2\mathbf M\boldsymbol\phi$ (`ModalSolver`).
2. **Mass lumping**: matriz de masa diagonal vía HRZ canónico (sólidos y marcos Euler-Bernoulli) o nodal directo (barras, cables y `Frame2DTimoshenko`). Disponible en todos los elementos vía `compute_mass_matrix(lumping="lumped")`.
3. **Transitorio implícito lineal**: Newmark-$\beta$ (`NewmarkSolver`) y variante HHT-$\alpha$ con disipación numérica (`HHTSolver`).
4. **Transitorio implícito no lineal**: Newton-Newmark (`NewtonNewmarkSolver`) y Newton-HHT (`NewtonHHTSolver`).
5. **Transitorio explícito**: diferencias centradas leapfrog (`CentralDifferenceSolver`).
6. **Frecuencia**: respuesta forzada armónica (`HarmonicSolver`).
7. **Espectral / sísmico**: combinación modal SRSS/CQC contra espectros normativos (`ResponseSpectrumSolver`).

Todos los solvers consumen la masa global que cada elemento devuelve por `compute_mass_matrix(lumping)` con `lumping ∈ {"consistent", "lumped"}` y la densidad declarada en el material (`density`; obligatoria para cualquier análisis dinámico, ADR 0008), más las **masas concentradas en nudos** (`nodal_masses` en el YAML, `Domain.add_nodal_mass` en Python, ADR 0024), que se suman a su diagonal con los dos esquemas.

**Restricciones multipunto.** Los ocho solvers admiten las restricciones lineales `linear_constraints` ($u_s = g_s + \sum_i \alpha_{si}\,u_{m_i}$, ADR 0004) por el mismo operador de eliminación directa que los apoyos: $\mathbf M_{\text{red}} = \mathbf T^\top\mathbf M\,\mathbf T$, $\mathbf C_{\text{red}} = \mathbf T^\top\mathbf C\,\mathbf T$, $\mathbf K_{\text{red}} = \mathbf T^\top\mathbf K\,\mathbf T$, y los resultados (historias, modos, amplitudes armónicas, respuesta espectral) se expanden con $\mathbf T$. En el armónico y el espectral el término $g$ no interviene, como el valor de un apoyo. Dos precisiones:

- En los transitorios, de `u0` y `u0_dot` sólo cuentan las componentes libres: los DOFs esclavos se reconstruyen como $\mathbf T\,\mathbf u_0[\text{libres}] + \mathbf g$ y $\mathbf T\,\dot{\mathbf u}_0[\text{libres}]$. Si el valor dado en un esclavo incumple su restricción, se descarta con un aviso en el log y la respuesta depende de qué DOF se declaró esclavo; `ModalResult.free_vibration`, que proyecta en norma $\mathbf M$, daría otra. Conviene dar condiciones iniciales coherentes con las restricciones.
- `CentralDifferenceSolver` exige $\mathbf T^\top\mathbf M\,\mathbf T$ diagonal: admite un solo maestro por esclavo (atado de nodos, periodicidad, apoyo oblicuo) y rechaza una restricción con varios maestros cuyo esclavo tiene masa (nodo colgante), con un mensaje que nombra los DOFs.

## `ModalSolver` — análisis modal por autovalores generalizados

Resuelve el problema generalizado $\mathbf K \boldsymbol\phi = \omega^2 \mathbf M \boldsymbol\phi$ con $\mathbf K$ evaluada en $\mathbf u = 0$ (régimen lineal) y $\mathbf M$ ensamblada por cuadratura consistente sobre todos los elementos. La capa algebraica (`EigenSolver`) envuelve `scipy.sparse.linalg.eigsh` con *shift-invert* en $\sigma$ (ARPACK Lanczos), de modo que basta una sola factorización de $\mathbf K - \sigma\mathbf M$ para extraer las $n$ frecuencias más bajas.

**Parámetros**: `n_modes` (obligatorio), `sigma` (default 0.0; `sigma=0` extrae las frecuencias más bajas), `which` (default `"LM"`; estrategia de ARPACK: `LM`, `SM`, `LA`, `SA` o `BE`; otro valor es un error del archivo), `tolerance` (default `1.0e-9`), `lumping` (default `"consistent"`; `"lumped"` para la masa concentrada, ver *Mass lumping* al final del capítulo).

**Salida**: instancia de `ModalResult` con `frequencies_rad`, `frequencies_hz`, `periods`, `modes` (M-ortonormales). El método `ModalResult.free_vibration(M, u0, u0_dot, t)` reconstruye analíticamente la respuesta libre no amortiguada por superposición modal.

**Participación modal**: para cada traslación del modelo, `participation_factors["ux"]` da los factores $\Gamma_n = \boldsymbol\phi_n^\top \mathbf M\,\mathbf r$ y `effective_masses["ux"]` las masas efectivas $\Gamma_n^2$ (en unidades de masa), con $\mathbf r$ la traslación rígida unitaria en esa dirección; igual con `"uy"` y, en 3D, `"uz"`. `condensed_dofs` lista los grados de libertad sin masa condensados, como `(nodo, dof)`. Para un giro del modelo alrededor de un punto (torsión de un edificio) o una dirección oblicua:

```python
from solidum.math.modal_response import participation_factors
from solidum.math.rigid_body import rigid_body_vector

r = rigid_body_vector(dom, "rz", about=(x_c, y_c, z_c))   # giro unitario alrededor de z
M = asm.assemble_mass_matrix()
gamma = participation_factors(res.modes, M, r)              # masas efectivas: gamma**2
```

**Masa efectiva acumulada** (el criterio del 90 %): `res.cumulative_effective_mass_ratio("ux")` da $\sum_{n\le k} M_n^*/M_\text{part}$ para cada modo, y el registro escribe el porcentaje alcanzado. La referencia es la masa que puede participar, $M_\text{part} = \mathbf b^\top\mathbf M_{LL}^{-1}\mathbf b$ con $\mathbf b = \mathbf T^\top\mathbf M\mathbf r$ (`res.participating_mass["ux"]`), la suma de las masas efectivas de todos los modos: la razón llega a 1 con todos ellos. Con masa concentrada es la masa de los nudos libres; la de los apoyos no participa en ningún modo y no cuenta (ADR 0009 §8). `res.total_mass["ux"]` es la masa total del modelo, apoyos incluidos, para revisar la entrada.

```yaml
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}

materials:
  - {id: 1, type: Elastic1D, E: 200.0e9, density: 7850.0}

elements:
  - {id: 1, type: Truss2D, material: 1, A: 0.01, nodes: [1, 2]}

boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0}
  - {node_id: 2, uy: 0.0}

solver:
  type: ModalSolver
  n_modes: 3
  sigma: 0.0
```

```callout Nota
La densidad es *obligatoria* para todo material involucrado en análisis modal o transitorio. La omisión lanza `ValueError` (ADR 0008) listando los materiales afectados por nombre antes de iniciar el cálculo.
```

### Modal sobre el estado de una etapa (ADR 0031)

Después de la gravedad o de un empuje, los periodos dependen del estado: la carga axial reduce la rigidez lateral (P-Δ) y el agrietamiento la reduce aún más. `run_modal` con `previous=` usa la **rigidez tangente del estado** de esa etapa:

```python
grav = solidum.run(dom, assembler=asm, solver=NonlinearSolver(asm, num_steps=4), F_applied=F_g)
modos = solidum.run_modal(dom, assembler=asm, n_modes=6, previous=grav)   # mismo assembler
```

- Incluye la rigidez geométrica de los elementos corrotacionales (`Frame2DEulerCorot`…), la rigidez dañada del daño y del concreto agrietado y, en la plasticidad, la de descarga, que es elástica (como la perturbación lineal de Abaqus). Con elementos de cinemática lineal (`Frame2DEuler`) no hay efecto P-Δ.
- No cambia el estado: lo que sigue continúa la etapa anterior.
- Un autovalor negativo indica que el estado es inestable en ese modo (por ejemplo, una carga axial por encima de la de pandeo): se reporta con su signo en `eigenvalues`, con frecuencia y periodo `NaN`, en `unstable_modes`, y con un aviso.
- `run_harmonic` y `run_response_spectrum` aceptan `previous=` con la misma regla; el espectral se rechaza si hay modos inestables.
- Hace falta el `assembler` de la etapa (guarda el estado interno de los elementos).

### Revisar las masas: masa total y centro de masa

Antes de un análisis dinámico conviene revisar la masa que entra al modelo (densidades y masas de nudo):

```python
from solidum.math.mass_properties import mass_properties

props = mass_properties(asm)              # o mass_properties(asm, lumping="lumped")
props.total_mass                          # {"ux": m, "uy": m[, "uz": m]}
props.center                              # centro de masa (None si la masa depende de la dirección)
props.center_of_mass["ux"]                # línea de acción de la inercia ante una aceleración en x
```

- La masa en cada dirección es $m_d = \mathbf r_d^\top\mathbf M\,\mathbf r_d$, con $\mathbf r_d$ la traslación rígida unitaria; incluye la masa de los nudos con apoyo.
- `center_of_mass["ux"]` es un punto de la línea de acción de la resultante de las fuerzas de inercia ante una aceleración rígida en $x$: da su altura y su posición en planta (la excentricidad respecto del centro de rigidez). La coordenada a lo largo de $x$ no la afecta y queda en `NaN`. Sale de los momentos de esas fuerzas con los giros rígidos del modelo, así que es exacta con masa consistente o concentrada, también en barras inclinadas.
- Si la masa es la misma en todas las direcciones, `center` es el centro de masa. Una masa de nudo distinta por dirección (sólo en `ux`, por ejemplo) hace que cada dirección tenga su centro, y `center` es `None`.
- Las masas de nudo se exportan al VTK (`Nodal_Mass`, `Nodal_Inertia`).

### Masas de nudo y grados de libertad sin masa (ADR 0024)

En un edificio la masa de cada nivel se concentra en sus nudos y las columnas y vigas pueden no aportar masa propia (`density: 0.0`). Entonces sólo los grados de libertad de los nudos de piso tienen masa: los nudos intermedios y los giros, no. La matriz de masa es semidefinida y el problema tiene tantas frecuencias finitas como grados de libertad con masa.

`ModalSolver` condensa estáticamente los grados de libertad sin masa (diagonal de $\mathbf M$ nula). Con $m$ los que tienen masa y $0$ los demás, la ecuación de los grados de libertad sin masa no tiene inercia, y entonces

$$\boldsymbol\phi_0 = -\mathbf K_{00}^{-1}\mathbf K_{0m}\,\boldsymbol\phi_m, \qquad \bigl(\mathbf K_{mm} - \mathbf K_{m0}\mathbf K_{00}^{-1}\mathbf K_{0m}\bigr)\boldsymbol\phi_m = \omega^2\,\mathbf M_{mm}\,\boldsymbol\phi_m .$$

La condensación es **exacta**, no una aproximación: da las mismas frecuencias que el problema completo. Los modos se devuelven completos, también en los grados de libertad sin masa, y $\mathbf M$-ortonormales. El registro lo anota en una línea.

```yaml
nodal_masses:
  - {node_id: 3, ux: 40.0e3}
  - {node_id: 4, ux: 40.0e3}

solver:
  type: ModalSolver
  n_modes: 2        # no más que grados de libertad con masa
```

`n_modes` no puede pasar del número de grados de libertad con masa. Si se piden más, o ninguno tiene masa, o los grados de libertad sin masa forman un mecanismo (pueden moverse sin rigidez ni inercia), el análisis se detiene con `MasslessDofsError`. El mensaje dice la causa y nombra los grados de libertad sin masa como `nodo <id> (<dof>)`. `ResponseSpectrumSolver` hereda todo esto: con masas de piso, `total_mass` es la suma de las masas de piso.

En los **transitorios implícitos** (Newmark, HHT y sus variantes de Newton) los grados de libertad sin masa también se admiten. La integración no necesita $\mathbf M$ definida; sólo la aceleración inicial queda indeterminada en ellos, y se toma **consistente**: $\ddot{\mathbf u}_m = \mathbf M_{mm}^{-1}\mathbf r_m$ en los que tienen masa y $\ddot{\mathbf u}_0 = -\mathbf K_{00}^{-1}\mathbf K_{0m}\ddot{\mathbf u}_m$ en los demás, que siguen de forma cuasiestática a los primeros (ADR 0024, §6 bis). Así las aceleraciones reportadas son correctas en todo el modelo, también con una carga aplicada desde $t = 0$. Si la carga inicial actúa directamente sobre un nudo sin masa, Solidum avisa: ese nudo no tiene inercia y se ajusta en el primer paso. `CentralDifferenceSolver`, por ser explícito, exige masa en todos.

## `NewmarkSolver` — transitorio lineal Newmark-$\beta$

Integra en el tiempo $\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf K\mathbf u = \mathbf F(t)$ por la familia Newmark-$\beta$. Con $(\beta, \gamma) = (1/4, 1/2)$ — *average acceleration*, default — es *incondicionalmente estable*, sin amortiguamiento numérico, con error $\mathcal O(\Delta t^2)$.

**Esquema operativo**:

- Predictor: $\tilde{\mathbf u} = \mathbf u_n + \Delta t\,\dot{\mathbf u}_n + (\Delta t^2/2)(1 - 2\beta)\ddot{\mathbf u}_n$ y análogo para $\tilde{\dot{\mathbf u}}$.
- Sistema efectivo en aceleración: $\mathbf A_{\text{eff}}\ddot{\mathbf u}_{n+1} = \mathbf F_{n+1} - \mathbf C\tilde{\dot{\mathbf u}} - \mathbf K\tilde{\mathbf u}$ con $\mathbf A_{\text{eff}} = \mathbf M + \gamma\Delta t\,\mathbf C + \beta\Delta t^2\,\mathbf K$. Factorización *única* al inicio del análisis y reusada en todos los pasos (`FactorizedSolver`, ADR 0003 fase 2).
- Corrector: $\mathbf u_{n+1} = \tilde{\mathbf u} + \beta\Delta t^2\,\ddot{\mathbf u}_{n+1}$, $\dot{\mathbf u}_{n+1} = \tilde{\dot{\mathbf u}} + \gamma\Delta t\,\ddot{\mathbf u}_{n+1}$.

**Amortiguamiento Rayleigh** $\mathbf C = \alpha\mathbf M + \beta\mathbf K$, declarado de dos formas:

- Directa: `rayleigh: {alpha: 0.1, beta: 1.0e-4}`.
- Calibración modal: `rayleigh: {xi1: 0.02, omega1: 50.0, xi2: 0.02, omega2: 200.0}` — Solidum resuelve los $(\alpha, \beta)$ que reproducen los amortiguamientos $\xi_1, \xi_2$ a las frecuencias $\omega_1, \omega_2$.

Los coeficientes no pueden ser negativos ($\alpha, \beta, \xi_1, \xi_2 \ge 0$; el cero vale y quita ese término): con $\xi(\omega) = \alpha/(2\omega) + \beta\omega/2$, un coeficiente negativo da amortiguamiento negativo en algunos modos, que mete energía en vez de disiparla. Por lo mismo se rechaza una calibración modal cuyo ajuste da $\alpha < 0$ (si $\xi_2/\xi_1 > \omega_2/\omega_1$) o $\beta < 0$ (si $\xi_2/\xi_1 < \omega_1/\omega_2$): el mensaje nombra el coeficiente y la frecuencia $\omega_0 = \sqrt{-\alpha/\beta}$ desde la que hay modos con amortiguamiento negativo. Una clave que no es de ninguna de las dos formas, o las dos formas mezcladas, también se rechazan (ADR 0049, decisiones D5 y D8 del usuario).

**Parámetros**: `t_end`, `dt` (obligatorios; `dt` no mayor que la duración del análisis; si la duración no es múltiplo de `dt`, el análisis termina en el primer instante que llega a `t_end` o lo pasa, y lo avisa en una línea); `beta` (default 0.25, $\beta \ge 0$), `gamma` (default 0.5, $\gamma \ge 1/2$: con $\gamma < 1/2$ el esquema es inestable con cualquier $\Delta t$; decisiones D6 y D7 del usuario, ADR 0049), `rayleigh` (opcional), `u0`, `u0_dot` (condiciones iniciales, default ceros), `F_func` (callback Python $t \to \mathbf F(t)$; default vibración libre). Desde YAML, las cargas del archivo (puntuales + peso propio / fuerza de cuerpo) se inyectan automáticamente como escalón constante en el tiempo; para una historia $\mathbf F(t)$ arbitraria, pasar `F_func` desde Python.

**Salida**: `TransientResult` con `t_history`, `u_history`, `udot_history`, `uddot_history` (forma $(n_{\text{dof}}, n_{\text{steps}} + 1)$) y los $\alpha_{\text{Rayleigh}}, \beta_{\text{Rayleigh}}$ efectivos. `result.internal_forces_history(domain)` da las fuerzas internas $(N, V, M, T)$ de los elementos estructurales 1D en cada paso: con `record_internal_forces: true` (parámetro común a los cinco solvers transitorios, también desde YAML) se registran **durante** el análisis con el estado interno de cada paso y quedan en `result.element_forces_history`; sin él se reconstruyen a posteriori desde `u_history` con el estado final, lo que sólo es exacto sin historia (materiales elásticos, elementos geométricamente lineales) y avisa por log en caso contrario.

```yaml
solver:
  type: NewmarkSolver
  t_end: 2.0
  dt: 0.005
  beta: 0.25
  gamma: 0.5
  rayleigh:
    xi1: 0.02
    omega1: 50.0
    xi2: 0.02
    omega2: 200.0
```

**Limitaciones**: lineal ($\mathbf K, \mathbf M$ constantes; para no-linealidad material o geométrica → `NewtonNewmarkSolver`). Con elementos de desplazamientos grandes (los sólidos `<Padre>TL` y los corrotacionales) el análisis es su linealización en $\mathbf u = \mathbf 0$, también en la salida: esfuerzos, deformaciones y fuerzas internas son los del elemento de cinemática lineal con los mismos desplazamientos. Como los pasos no evalúan los elementos, la salida los evalúa en cada instante que escribe (un ensamblaje por instante escrito); lo mismo en `HHTSolver` y en `CentralDifferenceSolver` lineal (decisión del usuario del 2026-11-30, spec `Quad4TL` Q13). Con esfuerzos iniciales (cables pretensados) la ecuación es $\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf K_0\mathbf u = \mathbf F(t) - \mathbf F_{\text{int}}(\mathbf 0)$, como el estático lineal, que resuelve $\mathbf K_0\mathbf U = \mathbf F - \mathbf F_{\text{int}}(\mathbf 0)$: partiendo en reposo de la solución del estático lineal, el modelo no se mueve, y desde $\mathbf u = \mathbf 0$ oscila alrededor de ella, como bajo una carga súbita (decisión del usuario del 2026-12-07, Q15). Los materiales también responden con su linealización en el estado virgen, como en el estático lineal (sección «`LinearSolver`»; ADR 0048, spec `Quad4TL` Q16): ni daño ni plasticidad, y un cable que se acorta más que su pretensión reporta compresión, así que la salida y la ecuación coinciden. **Sobre una etapa no lineal** (`previous=` de un estático no lineal, un arco o un transitorio no lineal; en el YAML, la etapa siguiente) el integrador es una **perturbación en el tiempo** (spec `NewmarkSolver` §1; ADR 0048): integra $\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf F_{\text{int}}(\mathbf u_s) + \mathbf K_b(\mathbf u - \mathbf u_s) = \mathbf F(t)$ desde el estado final de la etapa, con $\mathbf K_b$ la rigidez de esa etapa (la del modal sobre ella: P-Δ, descarga elástica en plasticidad, la dañada en daño) y $\mathbf C = \alpha\mathbf M + \beta\mathbf K_b$; sin carga nueva se queda en reposo. No cambia el estado de los elementos: la etapa siguiente continúa la etapa no lineal, salvo otro integrador lineal, que continúa el tramo en el tiempo (p. ej. para cambiar el paso); desde Python, sólo otro integrador lineal acepta su resultado como `previous=` (`result.perturbation` es verdadero). La aceleración inicial se recalcula con la ecuación linealizada, salvo entre tramos con la misma base, el mismo Rayleigh y la misma masa, que la heredan. Si $\mathbf K_b$ tiene autovalores negativos (la etapa terminó en un equilibrio inestable, p. ej. una columna por encima de su carga de pandeo), avisa y calcula: la respuesta crecerá sin límite en esas direcciones. En el YAML su salida va a archivos propios (sección «Etapas» del capítulo del YAML). La salida por punto de cada instante es la del modelo linealizado (los esfuerzos y deformaciones de la etapa más su incremento lineal; en los sólidos `<Padre>TL`, las medidas de grandes deformaciones linealizadas, spec `NewmarkSolver` §3; las variables internas, las de la etapa), también desde Python: la nube de puntos, las sondas, `point_output` y `output_point_stresses` la calculan desde `U` (ADR 0048, paso C), lo mismo tras una perturbación estática sobre una etapa no lineal. Sin etapa no lineal (desde el estado virgen), el estado guardado de los elementos tras el análisis es el de antes de empezar: para exportar los esfuerzos de un instante hay que evaluarlos antes (ver la documentación de `run_transient`). Apoyos Dirichlet constantes en el tiempo. Paso $\Delta t$ fijo (el paso adaptativo es de las variantes no lineales: sección «Paso adaptativo en los transitorios no lineales»). La disipación numérica controlada está en `HHTSolver` (sección «`HHTSolver` y `NewtonHHTSolver`»); generalized-$\alpha$ no está incluido.

## `NewtonNewmarkSolver` — transitorio no lineal Newton-Newmark

Subclase de `NewmarkSolver` (Reglas §4 — variante de componente existente) que añade un bucle Newton-Raphson dentro de cada paso temporal sobre el residuo dinámico:

$$\mathbf R = \mathbf F_{\text{ext}}(t) - \mathbf F_{\text{int}}(\mathbf u) - \mathbf C\dot{\mathbf u} - \mathbf M\ddot{\mathbf u}, \quad \mathbf J = \mathbf M + \gamma\Delta t\,\mathbf C + \beta\Delta t^2\,\mathbf K_t$$

**Convergencia dual** (ADR 0007): mismas tolerancias `rtol_force` / `rtol_disp` y factores `atol_*_factor` que los solvers no lineales estáticos. Tras converger cada paso se invoca `assembler.commit_all_states()` (trial → committed en todos los elementos); si agota `max_iter`, el paso se repite subdividido desde el último estado convergido (sección «Paso adaptativo en los transitorios no lineales») y, si ni así converge, el análisis se detiene con `SolverDivergedError` y un resultado parcial hasta el último estado convergido.

**Amortiguamiento Rayleigh constante en el tiempo**, $\mathbf C = \alpha\mathbf M + \beta\mathbf K_0$ con la rigidez $\mathbf K_0$ de $\mathbf u = \mathbf 0$ al inicio del análisis: no se acopla con la disipación plástica. Con elementos de desplazamientos grandes (los sólidos `<Padre>TL` y los corrotacionales) la parte $\beta\mathbf K_0$ es un error al construir el análisis: $\mathbf K_0$ no sigue los giros y frena los giros de cuerpo rígido (una barra que gira libre a una vuelta por segundo se detiene a los 17°; con 5 % de deriva una columna recibe ξ = 3.8 % en vez del 2 % calibrado). Se admite la parte $\alpha\mathbf M$. La forma objetiva $\beta\,\mathbf K_M(\mathbf u)\,\dot{\mathbf u}$ queda pendiente (decisión del usuario del 2026-11-30, spec `Quad4TL` §15). Los integradores lineales (`NewmarkSolver`, `HHTSolver`, diferencia central lineal) no cambian: son la linealización en $\mathbf u = \mathbf 0$.

**Newton modificado opcional** (`freeze_tangent_after_iter`, ADR 0003 fase 2): factoriza fresco las primeras $N$ iter y reusa la factorización en las siguientes para abaratar pasos largos. Sin él, la factorización también se reutiliza sola cuando el jacobiano es idéntico al anterior (materiales sin historia o sin plastificar, ADR 0040): un análisis lineal con este solver factoriza una sola vez.

**Recuperación del caso lineal**: con materiales sin historia o no plastificados, el residuo se anula en 1 iter y el resultado coincide *a paridad de bits* con `NewmarkSolver`. Validado en tests.

**Parámetros**: heredados de `NewmarkSolver` más `max_iter` (default 20), bloque `convergence` (`rtol_force`, `rtol_disp`, `atol_force_factor`, `atol_disp_factor`, `roundoff_factor`, `roundoff_anchor_factor`; ADR 0007), `freeze_tangent_after_iter` (default `None`), `line_search` (búsqueda lineal en el Newton de cada paso, ADR 0011; default `false`) y `max_subdivisions` (niveles de subdivisión del paso, default 6; `0` la desactiva). El despacho YAML es automático: como `NewtonNewmarkSolver` es subclase de `NewmarkSolver`, `solidum.run_yaml` lo detecta vía `isinstance` y enruta a `run_transient`.

```yaml
materials:
  - {id: 1, type: VonMises2D, E: 200.0e9, nu: 0.3, sigma_y: 250.0e6, H: 2.0e9, hypothesis: plane_strain, density: 7850.0}

solver:
  type: NewtonNewmarkSolver
  t_end: 0.5
  dt: 0.001
  beta: 0.25
  gamma: 0.5
  rayleigh:
    xi1: 0.02
    omega1: 100.0
    xi2: 0.02
    omega2: 500.0
  max_iter: 15
  convergence:
    rtol_force: 1.0e-6
    rtol_disp: 1.0e-6
```

**Cuándo usarlo**: respuesta dinámica de estructuras con plasticidad transitoria (sísmica con disipación plástica, impacto en hormigón friccional, fatiga de bajo ciclo), vibraciones de marcos elastoplásticos. Materiales con historia disponibles en dinámica: `Elastoplastic1D`, `VonMises2D` (*plane strain* y *plane stress*), `DruckerPrager2D`, `IsotropicDamage1D/2D`.

**Limitaciones**: apoyos Dirichlet constantes en el tiempo, como `NewmarkSolver`; el paso es el pedido salvo donde el Newton no converge, que se subdivide. No resuelve *snap-back* dinámico con softening severo — combinar con `ArcLengthSolver` si emerge.

## `HHTSolver` y `NewtonHHTSolver` — variantes Hilber-Hughes-Taylor

Variantes de Newmark con **disipación numérica controlada** en altas frecuencias (Hilber, Hughes & Taylor 1977). Útiles cuando modos altos espurios contaminan la respuesta y conviene atenuarlos preservando segundo orden y estabilidad incondicional.

El parámetro $\alpha \in [-1/3, 0]$ controla la disipación; los coeficientes $(\beta, \gamma)$ se auto-derivan canónicamente:

$$\beta = \frac{(1-\alpha)^2}{4}, \quad \gamma = \frac{1-2\alpha}{2}$$

con radio espectral $\rho_\infty = (1+\alpha)/(1-\alpha)$. Recuperación exacta a Newmark cuando $\alpha = 0$.

**Esquema operativo**: idéntico a Newmark pero con factor $(1+\alpha)$ en los términos elásticos y de amortiguamiento del residuo dinámico, y $-\alpha$ multiplicando los del paso anterior. Variantes lineal (`HHTSolver`) y no lineal (`NewtonHHTSolver`) heredan toda la maquinaria de `NewmarkSolver` / `NewtonNewmarkSolver` (Reglas §4 sobre variantes).

```yaml
solver:
  type: HHTSolver           # o NewtonHHTSolver para materiales con historia
  t_end: 2.0
  dt: 0.005
  alpha: -0.05              # default; disipación ligera de altas frecuencias
```

## `CentralDifferenceSolver` — explícito por diferencias centradas (ADR 0009 fase 5)

Integración **explícita** de segundo orden por leapfrog Belytschko-Liu-Moran. Sin sistema lineal en cada paso — la única "inversión" es $\mathbf M^{-1}$, trivial con masa lumped diagonal. Apropiado para wave propagation, impacto, dinámica de respuesta rápida.

**Esquema operativo** (forma predictor-corrector):

$$\mathbf a_0 = \mathbf M^{-1}(\mathbf F(0) - \mathbf F_{\text{int}}(\mathbf u_0) - \mathbf C\mathbf v_0); \quad \mathbf v_{1/2} = \mathbf v_0 + \tfrac{\Delta t}{2}\mathbf a_0$$

Paso $n \to n+1$:

$$\mathbf u_{n+1} = \mathbf u_n + \Delta t\,\mathbf v_{n+1/2}; \quad \mathbf a_{n+1} = \mathbf M^{-1}(\mathbf F_{n+1} - \mathbf F_{\text{int}}(\mathbf u_{n+1}) - \mathbf C\mathbf v_{n+1/2})$$

$$\mathbf v_{n+1} = \mathbf v_{n+1/2} + \tfrac{\Delta t}{2}\mathbf a_{n+1}$$

Una sola clase cubre lineal y no lineal con parámetro `nonlinear`: con `False` usa $\mathbf F_{\text{int}} = \mathbf K\mathbf u$ con $\mathbf K$ constante; con `True` recalcula $\mathbf F_{\text{int}}$ cada paso vía `Assembler.assemble_non_linear_system`.

**Condición de estabilidad CFL**: $\Delta t < 2/\omega_{\max}$. Para barras: $\Delta t < L_{el}\sqrt{\rho/E}$. El solver detecta la divergencia exponencial a posteriori y, si la condición se viola, lanza `TimeIntegrationInstabilityError` (una `SolverDivergedError`, y por tanto `RuntimeError`) con el historial hasta el último paso estable en `partial_result`.

**Requisitos**: `lumping="lumped"` obligatorio (`"consistent"` rechazado con `ValueError` — el coste de invertir $\mathbf M$ consistente cada paso anula la ventaja del explícito). La masa reducida $\mathbf T^\top\mathbf M\,\mathbf T$ debe ser estrictamente diagonal (umbral relativo a su mayor término diagonal, independiente de las unidades); se rechazan con `ValueError` dos casos: Frame3D con eje oblicuo a los ejes globales (la rotación rompe la diagonalidad estricta — limitación documentada estándar, Cook-Malkus-Plesha §11.4) y una restricción multipunto con varios maestros cuyo esclavo tiene masa (el nodo colgante $u_h = \tfrac12 u_a + \tfrac12 u_b$ acopla a sus maestros; usar `NewmarkSolver` o `HHTSolver` con `lumping: lumped`).

```yaml
solver:
  type: CentralDifferenceSolver
  t_end: 2.5
  dt: 0.005                  # debe respetar CFL: Δt < L_el·√(ρ/E)
  lumping: lumped            # obligatorio
  nonlinear: false           # true para materiales con historia
  u0: [0.0, 0.0, 1.0, 0.0]
```

## Cómo termina un análisis en el tiempo (ADR 0025)

Todos los integradores (`NewmarkSolver`, `HHTSolver`, sus variantes de Newton, `CentralDifferenceSolver` y el `ThetaMethodSolver` térmico) dejan tras `solve()`:

| Atributo | Significado |
|---|---|
| `termination` | `"t_end"` si llegó al instante final; `"diverged"` si se detuvo |
| `completed` | `True` si llegó al instante final |
| `steps_done`, `t_final`, `U_final` | último paso convergido, su instante y su campo |
| `partial_result` | si se detuvo, el resultado hasta el último paso convergido |

Un análisis que se detiene registra una línea `ERROR` y lanza una `SolverDivergedError` tipada: la clasificación del Newton (ADR 0011) en los no lineales, o `TimeIntegrationInstabilityError` si el paso supera el límite de estabilidad (diferencia central, θ < 1/2). Si un instante de la diferencia central llega a un estado que el modelo no admite (elemento invertido, barra de longitud nula, ápice de Drucker-Prager con ψ = 0), el error es `InadmissibleIterateStopError`, con la causa en su «Detalle». El historial calculado no se pierde:

```python
try:
    res = solver.solve()
except SolverDivergedError as exc:
    res = exc.partial_result          # hasta el último paso convergido
    print(solver.t_final, res.termination)   # ..., 'diverged'
```

**Fuerzas internas con carga distribuida.** Con `record_internal_forces=True`, el historial descuenta en cada paso las cargas equivalentes de la carga del instante si `F_func` combina las cargas que devuelven `assemble_self_weight` / `assemble_body_load` (ADR 0027): `F_func=lambda t: F_peso + a(t) * F_viento`.

**Grados de libertad sin masa.** Los integradores implícitos los admiten con la aceleración inicial consistente (ADR 0024 §6 bis); sólo un mecanismo sin masa (grados de libertad sin masa ni rigidez) da `MasslessDofsError`. La diferencia central exige masa en todos: `MasslessDofsError` los nombra.

## Reacciones y cortante basal (ADR 0030)

Los análisis dinámicos dan las reacciones de los apoyos: la ecuación de movimiento en esas filas,

$$\mathbf R = \mathbf F_\text{int}(\mathbf u) + \mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} - \mathbf F ,$$

con la fuerza de los elementos, la inercia de la masa del apoyo (o acoplada a él con masa consistente) y el amortiguamiento. Así cumplen el equilibrio de la estructura entera. La parte de amortiguamiento se da aparte, para quitarla si se quiere la reacción sin Rayleigh (en análisis inelásticos con Rayleigh proporcional a la rigidez inicial puede ser grande).

```python
res = solidum.run_transient(dom, solver=NewmarkSolver(asm, t_end=10.0, dt=0.01, F_func=F))
V = res.total_reaction("ux")                       # cortante basal en cada instante
V_sin_rayleigh = res.total_reaction("ux", damping=False)
res.reactions_by_node(step=-1)                     # {nodo: {dof: valor}} en el último instante
res.R_history, res.R_damping_history, res.reaction_labels   # (n_apoyos, n_t) y ((nodo, dof), …)
```

- **Armónico**: `R_complex` (amplitudes complejas, $(\mathbf K - \omega^2\mathbf M + i\omega\mathbf C)\hat{\mathbf u} - \hat{\mathbf F}$) y `R_damping_complex`; `total_reaction("ux")` para cada frecuencia.
- **Espectral**: `R_per_mode` (la reacción de cada modo) y `R_combined` (cada apoyo, combinado). El cortante basal es `total_reaction("ux")`, que suma las reacciones en cada modo **antes** de combinar; sumar las reacciones ya combinadas daría una cota superior, no el cortante basal.

## Paso adaptativo en los transitorios no lineales

En `NewtonNewmarkSolver` y `NewtonHHTSolver`, un paso cuyo Newton no converge no detiene el análisis: se repite desde el último estado convergido en dos mitades, y así sucesivamente hasta `max_subdivisions` niveles (6 por omisión, es decir, hasta Δt/64). Superado el paso difícil se vuelve al Δt pedido.

- El historial queda en los instantes que se pidieron: los subpasos son internos, y la carga se evalúa en sus instantes.
- Cada subdivisión se avisa en el registro; `solver.n_subdivisions` las cuenta.
- Si ni con el mínimo converge, el análisis se detiene como siempre (`SolverDivergedError`); el resultado parcial termina entonces en el último subpaso convergido, que es el estado de los elementos, así que se puede continuar desde él con otro Δt (`previous=exc.partial_result`).
- `max_subdivisions: 0` lo desactiva.

Newmark y HHT son métodos de un paso: cambiar Δt entre pasos no les quita la estabilidad incondicional.

## Progreso paso a paso

`run_transient(..., step_callback=f)` y `run_thermal_transient(..., step_callback=f)` llaman `f(step, U, t)` tras cada paso convergido, con el número de paso, el campo global (desplazamientos o temperaturas) y el instante: la misma forma que el `step_callback(step, U, λ)` de los solvers estáticos, con el instante en lugar del factor de carga. Sirve para mostrar el avance, vigilar una magnitud o exportar mientras se integra. `run_yaml(path, step_callback=f)` lo pasa a los análisis estáticos y en el tiempo, también en las etapas; en el modal, el armónico y el espectral, que no tienen pasos, avisa de que lo ignora.

## Continuar un análisis (ADR 0029)

Un análisis en el tiempo puede partir del estado final de otro, con el mismo `assembler` (guarda el estado interno de los elementos):

- **Desde un estático** (`SolveResult`): parte en reposo de sus desplazamientos, en $t = 0$, y su carga se mantiene constante, con sus cargas distribuidas; `F_func` añade la que varía. Es el caso de la gravedad aplicada de forma estática y, después, una excitación dinámica. Si el estado no equilibra esa carga (el estático no convergió, o el modelo cambió), Solidum avisa: la diferencia actuaría como una fuerza súbita.
- **Desde un transitorio**: parte de su estado final (desplazamientos, velocidades y aceleraciones) en su instante final. `F_func` se evalúa en tiempo absoluto y `t_end` es el instante final absoluto. Sirve para cambiar el paso de tiempo o para seguir desde el último paso convergido de un análisis que se detuvo (`exc.partial_result`).

Parar y continuar da lo mismo que no parar.

```python
from solidum.math.solvers import NewtonNewmarkSolver

asm = solidum.Assembler(dom)
F_g = asm.assemble_self_weight(np.array([0.0, -9.81]))
r0 = solidum.run(dom, assembler=asm, F_applied=F_g)              # gravedad estática
solver = NewtonNewmarkSolver(asm, t_end=10.0, dt=0.01, F_func=F_dinamica)
r1 = solidum.run_transient(dom, assembler=asm, solver=solver, previous=r0)
```

`u0`, `u0_dot` y `previous` se excluyen. Con amortiguamiento de Rayleigh proporcional a la rigidez, $\mathbf C$ se forma con la tangente del instante inicial de cada análisis.

## `HarmonicSolver` — respuesta forzada armónica en frecuencia (ADR 0009 fase 6)

Análisis **lineal en estado estacionario**: dada una excitación armónica $\mathbf F(t) = \text{Re}\{\hat{\mathbf F}\,e^{i\omega t}\}$, calcula la amplitud compleja $\hat{\mathbf u}(\omega)$ de la respuesta estacionaria $\mathbf u(t) = \text{Re}\{\hat{\mathbf u}(\omega)\,e^{i\omega t}\}$ para un barrido de frecuencias.

**Ecuación resuelta** por frecuencia:

$$(-\omega^2\mathbf M + i\omega\mathbf C + \mathbf K)\,\hat{\mathbf u}(\omega) = \hat{\mathbf F}$$

Aritmética compleja directa con `LUSolver` (SuperLU). Factorización LU compleja por frecuencia (no se cachea — la matriz cambia con $\omega$). Coste dominante: $O(n_\omega \cdot \text{coste\_factorizacion})$.

**Barrido configurable**:

- Vector explícito vía `omega` (lista de rad/s).
- Lineal: `omega_min`, `omega_max`, `n_omega`, `scale: linear`.
- Logarítmico: `scale: log` con `np.geomspace`.

**Cargas**: las `point_loads` del bloque YAML estándar se inyectan automáticamente como `F_amplitude` real con fase cero. Las cargas distribuidas (`body_force`, `gravity`, `tractions`, `line_loads`) no entran en la excitación: si el archivo, o la etapa del armónico, las declara, Solidum avisa de que no se aplican (decisión del usuario del 2026-11-27). Cargas con fase compleja requieren construcción desde código Python (YAML no soporta tipos complejos nativos).

**Salida**: `HarmonicResult` con `omega`, `u_complex` (shape $(n_{\text{dof}}, n_\omega)$), `F_complex`, `singular_mask` (máscara de las ω en que $\mathbf Z(\omega)$ es singular, ver *Caveats*; sus valores, en `singular_omega`), y métodos `.amplitude()` ($|\hat{\mathbf u}|$) y `.phase()` ($\arg \hat{\mathbf u}$). Propiedad derivada `frequencies_hz`.

```yaml
point_loads:
  - {node_id: 2, ux: 1.0}    # amplitud real (fase 0)

solver:
  type: HarmonicSolver
  omega_min: 1.0
  omega_max: 10.0
  n_omega: 91
  scale: linear              # o "log" para FRFs sobre rangos amplios
  rayleigh:
    alpha: 0.5
    beta: 0.0
```

**Cuándo usarlo**: funciones de transferencia (FRFs), diagnóstico de resonancias antes de un transitorio caro, respuesta forzada por maquinaria rotante o cargas armónicas descompuestas.

**Caveats**: si el modelo no tiene amortiguamiento ($\alpha = \beta = 0$) y una ω del barrido coincide con una frecuencia natural, $\mathbf Z(\omega)$ es singular y la respuesta estacionaria no está definida (infinita si la carga excita ese modo). El barrido sigue: esa ω queda `NaN` en el resultado, marcada en `singular_mask`, y Solidum lo avisa. Un mecanismo sin masa ($\mathbf K\boldsymbol\phi = \mathbf M\boldsymbol\phi = \mathbf 0$) hace singular $\mathbf Z$ en toda ω: el análisis se detiene antes del barrido con `MasslessDofsError`, como el modal y el transitorio. Muy cerca de $\omega_n$, sin coincidir, la respuesta es grande y finita.

## `ResponseSpectrumSolver` — análisis sísmico por combinación modal (ADR 0009 fase 7)

Análisis **sísmico clásico**: el suelo se caracteriza por un espectro de respuesta (en aceleración $S_a(T)$ o desplazamiento $S_d(T)$ vs período), no por un acelerograma temporal. El solver combina las respuestas máximas modales en una envolvente máxima — pierde la fase temporal entre modos por construcción, sólo conserva amplitudes envolventes.

**Esquema operativo**:

1. Análisis modal interno vía `ModalSolver(n_modes, sigma, lumping)`.
2. Factores de participación $\Gamma_n = \boldsymbol\phi_n^T\mathbf M\,\mathbf r$ con $\mathbf r$ el vector de excitación rígida (dirección sísmica).
3. Respuesta máxima por modo: $\mathbf u_n^{\max} = \Gamma_n\,\boldsymbol\phi_n\,S_d(\omega_n)$.
4. **Combinación SRSS** (Square Root of Sum of Squares, modos bien separados):

$$u^{\max}_k = \sqrt{\sum_n (u_{k,n}^{\max})^2}$$

5. **Combinación CQC** (Complete Quadratic Combination, Der Kiureghian 1980, para modos cercanos):

$$u^{\max}_k = \sqrt{\sum_i \sum_j \rho_{ij}\,u_{k,i}^{\max}\,u_{k,j}^{\max}}, \quad \rho_{ij} = \frac{8\xi^2(1+r) r^{3/2}}{(1-r^2)^2 + 4\xi^2 r(1+r)^2}$$

con $r = \omega_i/\omega_j$. Cuando $\xi \to 0$ o $r \to 0$: $\rho_{ij} \to \delta_{ij}$ y CQC degenera a SRSS.

**Interfaz del espectro**:

- Callable directo `spectrum(omega) -> S_d`.
- Dict tabulado: `{type: tabulated, kind: Sd|Sa, periods: [...], values: [...]}`. Interpolación lineal en período; clamp fuera de rango.
- Constante: `{type: constant_acceleration, Sa: ...}`.

**Dirección de excitación**:

- Vector explícito (`np.ndarray` shape $(n_{\text{dof}},)$).
- Atajo por DOF: `{dof_name: ux}` — el solver construye el vector unitario en ese DOF de todos los nodos.

```yaml
solver:
  type: ResponseSpectrumSolver
  n_modes: 5
  direction:
    dof_name: ux
  spectrum:
    type: tabulated
    kind: Sa                 # aceleración espectral; el solver convierte a Sd
    periods: [0.1, 0.5, 1.0, 2.0, 5.0]
    values:  [10.0, 10.0, 5.0, 1.0, 0.25]
  combination: SRSS          # o "CQC" para modos cercanos
  damping: 0.05              # ξ en [0, 1) — sólo usado por CQC
```

Un `damping` de 1 o más se rechaza al leer el archivo (la correlación CQC supone modos que oscilan; un valor así suele ser un error de captura, `5` por `0.05`).

**Salida**: `ResponseSpectrumResult` con `u_combined` (envolvente, positiva), `u_per_mode` (contribución modal con signo), `participation_factors` ($\Gamma_n$), `effective_masses` ($\Gamma_n^2$), `frequencies_rad`, `combination`, `damping`, `direction`, `total_mass` (masa total del modelo en la dirección, apoyos incluidos) y `participating_mass` (la que puede participar). Método `.cumulative_effective_mass_ratio()` para verificar que la masa modal acumulada alcanza el objetivo normativo ($\geq 0.9$): se divide entre `participating_mass`, así que vale 1 con todos los modos (ADR 0009 §8).

**Cuándo usarlo**: diseño sísmico contra espectros normativos (ASCE 7, Eurocódigo 8, NCh 433, NTC-DS México). Diagnóstico de qué modos dominan la respuesta en una dirección de excitación.

**Caveats**: precisión depende del número de modos incluidos (verifica `cumulative_effective_mass_ratio` ≥ 0.9). Excitación multi-direccional simultánea (CQC3, regla 100/30/30) requiere combinar varios análisis fuera del solver.

## Mass lumping (ADR 0009 fase 2)

Independiente de cualquier solver: todos los elementos del catálogo soportan `compute_mass_matrix(lumping="lumped")`. El esquema se elige por familia:

- **Sólidos isoparamétricos** (Tri3, Quad4, Tri6, Quad8, Quad9): **HRZ canónico** (Hinton-Rock-Zienkiewicz 1976) centralizado en `solidum.math.mass_lumping.lump_hrz`. Preserva masa total y proporcionalidad diagonal; evita masas negativas en elementos de orden superior. Un elemento sin masa propia (`density: 0.0`) tiene la matriz concentrada nula, como la consistente.
- **Barras y cables de dos nodos** (Truss, Cable): $\rho AL/2$ por grado de libertad traslacional y nodo.
- **Barras de tres nodos** (`Truss2D3`, `Truss3D3`): $\rho AL\cdot(1/6,\ 1/6,\ 2/3)$ en los extremos y el nodo intermedio, por componente (la cuadratura de Lobatto de 3 puntos y HRZ coinciden).
- **Marcos Euler-Bernoulli** (`Frame2DEuler`, `Frame2DEulerCorot`, `Frame3D`): **HRZ** de la masa consistente — $\rho AL/2$ traslacional y $\rho AL^3/78$ en cada giro de flexión por nodo; en `Frame3D`, además, $\rho J_p L/2$ en el giro de torsión ($J_p = I_y + I_z$). Como la hipótesis de Euler-Bernoulli desprecia la inercia rotatoria de la sección, ni la masa consistente ni la concentrada dependen de $I$ (salvo la torsión de `Frame3D`).
- **`Frame2DTimoshenko`**: $\rho AL/2$ traslacional y $\rho I L/2$ rotacional por nodo — conserva la inercia rotatoria, porque en Timoshenko el giro es independiente de la pendiente.

En los marcos 2D el bloque traslacional por nodo es $m\,\mathbf I_2$, así que la matriz sigue siendo diagonal tras la rotación local→global.

**Diagonalidad en globales**: garantizada en todos los elementos excepto Frame3D con eje oblicuo (queda **bloque-diagonal** por nodo — limitación documentada estándar; `CentralDifferenceSolver` rechaza este caso explícitamente).
