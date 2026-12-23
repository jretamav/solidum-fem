# NewmarkSolver — Análisis dinámico transitorio lineal (Newmark-β)

> Orden de trabajo. La especificación física y la formulación numérica son patrimonio del usuario (revisa con detalle). La IA implementa y rellena las secciones marcadas.

---

## Especificación física

### 0. Descripción general
Análisis dinámico transitorio **lineal** de una estructura discretizada por FEM: integración temporal directa de la ecuación semidiscreta de movimiento bajo cargas dependientes del tiempo. Hipótesis: linealidad geométrica y material (K constante), masa M constante (lagrangeano total), amortiguamiento Rayleigh proporcional `C = α·M + β·K`. Apoyos Dirichlet constantes en el tiempo. La no-linealidad (Newton dentro de cada paso) se difiere a la fase 4 del ADR 0009.

### 1. Ecuación de movimiento semidiscreta
Tras la discretización espacial por FEM, el problema continuo
$$\rho\,\ddot{\mathbf u} - \operatorname{div}\boldsymbol\sigma = \mathbf b(\mathbf x, t)$$
se reduce al sistema acoplado de ODEs:
$$\mathbf M\,\ddot{\mathbf u}(t) + \mathbf C\,\dot{\mathbf u}(t) + \mathbf K\,\mathbf u(t) = \mathbf F(t),$$
con condiciones iniciales $\mathbf u(0) = \mathbf u_0$, $\dot{\mathbf u}(0) = \dot{\mathbf u}_0$ y condiciones de contorno Dirichlet $\mathbf u_s(t) = \mathbf g$ constantes. Las restricciones multipunto $u_s = g_s + \sum_i \alpha_{si}\,u_{m_i}$ (ADR 0004) entran por el mismo operador $\mathbf T$ (§7).

**Esfuerzos iniciales** (decisión del usuario del 2026-12-07, spec `Quad4TL` Q15). Como el estático lineal (Q12), el análisis es la linealización completa en $\mathbf u = \mathbf 0$: con fuerzas internas en $\mathbf u = \mathbf 0$ (cables pretensados), la fuerza interna es $\mathbf F_{\text{int}}(\mathbf 0) + \mathbf K_0\,\mathbf u$ y se integra $\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf K_0\mathbf u = \mathbf F(t) - \mathbf F_{\text{int}}(\mathbf 0)$. En los libres entra en el término constante, con los apoyos prescritos, $\mathbf T^\top(\mathbf K\,\mathbf g + \mathbf F_{\text{int}}(\mathbf 0))$; también en la comprobación de equilibrio al continuar un estático y en las reacciones. Con el estado inicial virgen y sin esfuerzos iniciales es cero y nada cambia; tras una etapa no lineal, el estado base es el de la etapa (párrafo siguiente).

**Estado base y linealización del material** (decisión del usuario del 2026-12-08, spec `Quad4TL` Q16 con sus subdecisiones (a) y (b); ADR 0048). Como el estático lineal (spec `LinearSolver` §1), el integrador es la linealización completa del modelo, cinemática y material, en un estado base $(\mathbf u_b, \mathbf q_b)$; el material de cada punto responde con $\boldsymbol\sigma_{\text{lin}} = \boldsymbol\sigma_b + \mathbb D_b : (\boldsymbol\varepsilon - \boldsymbol\varepsilon_b)$ y no actualiza ni confirma variables internas. El estado base es:

- **sin etapa**: $\mathbf u_b = \mathbf 0$ con el estado virgen, la linealización de Q13 y Q15; las condiciones iniciales $\mathbf u_0$, $\dot{\mathbf u}_0$ no cambian la base. Con historia confirmada en el modelo y sin `previous=`, error (Q16 (c), como en el estático lineal);
- **continuando un análisis de rigidez fija** (un estático lineal o un tramo de un integrador lineal): la misma base que el análisis continuado ($\mathbf u = \mathbf 0$ tras un estático lineal o un tramo desde $\mathbf u = \mathbf 0$; $\mathbf u_s$ tras un tramo de perturbación);
- **continuando una etapa no lineal** (estático no lineal, arco o transitorio no lineal): $\mathbf u_b = \mathbf u_s$, el estado final de la etapa, con sus variables internas; $\mathbb D_b$ y $\mathbf K_b$ son la rigidez del ADR 0031, la misma del modal, el armónico y el estático lineal sobre esa etapa (subdecisión (a): elástica de descarga en plasticidad, dañada en daño, con la rigidez geométrica en los elementos de cinemática no lineal). Implementado en el paso B del ADR 0048 (2026-12-16); antes era error.

Se integra

$$\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf K_b\,\mathbf u = \mathbf F(t) - \mathbf F_{\text{int}}(\mathbf u_b) + \mathbf K_b\,\mathbf u_b, \qquad \mathbf C = \alpha\,\mathbf M + \beta\,\mathbf K_b,$$

con la fuerza interna $\mathbf F_{\text{int,lin}}(\mathbf u) = \mathbf F_{\text{int}}(\mathbf u_b) + \mathbf K_b(\mathbf u - \mathbf u_b)$. El amortiguamiento de Rayleigh se forma con $\mathbf K_b$, como en el armónico sobre una etapa (ADR 0031 §1). Al continuar una etapa en equilibrio y sin carga nueva, el integrador se queda en reposo en $\mathbf u_s$ (antes, una barra que fluyó a 8 mm se iba 120 mm sin ninguna carga nueva, *medido*). Si $\mathbf K_b$ tiene autovalores negativos (la etapa terminó en un equilibrio inestable), el integrador **avisa**, como el modal sobre la misma etapa (ADR 0031 §3), con el número de autovalores negativos y que la respuesta crecerá, y calcula: el crecimiento es la respuesta del modelo linealizado (decisión del usuario del 2026-12-09, spec `Quad4TL` Q16 (f)).

**Un integrador lineal sobre una etapa no lineal es una perturbación** (subdecisión (b)): no cambia el estado. Otro tramo de un integrador lineal en el tiempo lo continúa en el tiempo (misma base: $\mathbf u$, $\dot{\mathbf u}$, $t$ finales, p. ej. para cambiar el paso); cualquier otra etapa continúa la etapa no lineal base (en el YAML, como tras la perturbación estática del ADR 0031 §5); continuarlo con otro análisis en Python (`previous=`) es error, con el mensaje de la perturbación.

De las condiciones iniciales sólo se conservan las componentes libres: los DOFs esclavos se reconstruyen como $\mathbf u_0 \leftarrow \mathbf T\,\mathbf u_0[\text{libres}] + \mathbf g$ y $\dot{\mathbf u}_0 \leftarrow \mathbf T\,\dot{\mathbf u}_0[\text{libres}]$. En un apoyo eso impone el valor prescrito; en el esclavo de una MPC, la combinación de sus maestros. Si el valor dado en un esclavo incumple su MPC, se descarta con un aviso de log y la respuesta depende de qué DOF se declaró esclavo; `ModalResult.free_vibration`, que proyecta en norma M, daría otra.

### 2. Amortiguamiento Rayleigh
$$\mathbf C = \alpha\,\mathbf M + \beta\,\mathbf K,$$
con coeficientes calibrados a partir de dos pares modales $(\xi_1, \omega_1)$ y $(\xi_2, \omega_2)$:
$$\alpha = \frac{2\,\omega_1\omega_2\,(\xi_1\omega_2 - \xi_2\omega_1)}{\omega_2^2 - \omega_1^2}, \qquad
  \beta = \frac{2\,(\xi_2\omega_2 - \xi_1\omega_1)}{\omega_2^2 - \omega_1^2}.$$
La razón de amortiguamiento del modo $n$-ésimo resulta $\xi_n = \tfrac{1}{2}(\alpha/\omega_n + \beta\omega_n)$ — exacta en $\omega_1, \omega_2$ y suavemente sobreamortiguada fuera del rango. El usuario también puede pasar `(α, β)` directos. $\mathbf K$ es la rigidez de la base, $\mathbf K_b$ (§1; $\mathbf K_0$ sin etapa), como en el armónico sobre una etapa (ADR 0031 §1).

### 3. Salidas
- $\mathbf u(t_k)$, $\dot{\mathbf u}(t_k)$, $\ddot{\mathbf u}(t_k)$ para cada paso temporal $k = 0, 1, \ldots, N_t$.
- Vector de instantes $t_k = k\,\Delta t$.
- Diagnósticos: $\alpha, \beta$ Rayleigh efectivos; número de pasos; tiempo de factorización vs tiempo de pasos.
- Salida de los elementos (decisión del usuario del 2026-12-08, Q16): la del modelo linealizado en el estado base, en cada instante escrito. Esfuerzos $\boldsymbol\sigma_{\text{lin}}$ en cada punto (totales: el del estado base más el incremento linealizado; decisión del usuario del 2026-12-09, Q16 (d); von Mises y principales sobre el total; variables internas escritas, las de la base); fuerzas internas de los elementos 1D a partir de $\mathbf f_{b,e} + \mathbf K_{b,e}(\mathbf u_e - \mathbf u_{b,e})$, con el giro de los ejes en los corrotacionales (como la perturbación estática, ADR 0031 §5); reacciones con $\mathbf F_{\text{int,lin}}$. En los sólidos de Lagrangiano total sobre una base $\mathbf u_s \neq \mathbf 0$, la linealización de sus medidas en $\mathbf u_s$: $\delta\mathbf E = \mathbf B_L(\mathbf u_s)\,\delta\mathbf u$, $\delta\mathbf S = \mathbb D_b:\delta\mathbf E$ y $\delta\boldsymbol\sigma = J^{-1}(\delta\mathbf F\,\mathbf S\,\mathbf F^\top + \mathbf F\,\delta\mathbf S\,\mathbf F^\top + \mathbf F\,\mathbf S\,\delta\mathbf F^\top) - \operatorname{tr}(\delta\mathbf F\,\mathbf F^{-1})\,\boldsymbol\sigma_b$, con $\mathbf F$, $\mathbf S$, $J$ de la base y $\delta\mathbf F = \nabla_0\delta\mathbf u$; con $\mathbf l = \delta\mathbf F\,\mathbf F^{-1}$, equivale a $J^{-1}\mathbf F\,\delta\mathbf S\,\mathbf F^\top + \mathbf l\,\boldsymbol\sigma_b + \boldsymbol\sigma_b\,\mathbf l^\top - \operatorname{tr}(\mathbf l)\,\boldsymbol\sigma_b$ (*calculado* por el teórico, 2·10⁻¹¹ frente a diferencias centradas con giro grande; un giro rígido da $\delta\mathbf E = \mathbf 0$ y $\delta\boldsymbol\sigma = \mathbf W\boldsymbol\sigma_b - \boldsymbol\sigma_b\mathbf W$). Las medidas totales son base más incremento linealizado (no $\mathbf E(\mathbf u)$ completo): Green-Lagrange $\mathbf E_b + \delta\mathbf E$, PK2 $\mathbf S_b + \delta\mathbf S$, Cauchy $\boldsymbol\sigma_b + \delta\boldsymbol\sigma$ y **Almansi** $\mathbf e_b + \delta\mathbf e$ con $\delta\mathbf e = \mathbf F^{-\top}\delta\mathbf E\,\mathbf F^{-1} - \mathbf l^\top\mathbf e_b - \mathbf e_b\,\mathbf l$. **Esfuerzo plano**: las mismas fórmulas con tensores 2×2 y $J = \det\mathbf F_{2\times2}$ (Q9), $\delta\sigma_{33} = 0$. **Deformación plana**: el plano igual; fuera del plano $\sigma_{33} = S_{33}/J$, luego $\delta\sigma_{33} = \delta S_{33}/J - \operatorname{tr}(\mathbf l)\,\sigma_{33,b}$, con $S_{33}$ la fórmula del material aplicada a $\mathbf S_{\text{lin}}$ con las variables de la base (afín y exacta en J2 y Drucker-Prager, con $\varepsilon^p_{zz}$ congelada; con aplastamiento en el daño de dos mecanismos y la grieta fija, una evaluación coherente, no una linealización estricta). Los ángulos de grieta en ejes deformados (`theta_current`) se transforman con la $\mathbf F$ de la base. El $E_{33}$ del esfuerzo plano (Q10) sólo alimenta el aviso de rango de los análisis no lineales; aquí no interviene.

---

## Formulación numérica

### 4. Método de Newmark-β (a-form)
Familia paramétrica con $(\beta, \gamma)$. Predictores:
$$\tilde{\mathbf u}_{n+1} = \mathbf u_n + \Delta t\,\dot{\mathbf u}_n + \tfrac{\Delta t^2}{2}(1 - 2\beta)\,\ddot{\mathbf u}_n,$$
$$\tilde{\dot{\mathbf u}}_{n+1} = \dot{\mathbf u}_n + \Delta t\,(1 - \gamma)\,\ddot{\mathbf u}_n.$$

Sistema efectivo en aceleraciones:
$$\bigl(\mathbf M + \gamma\Delta t\,\mathbf C + \beta\Delta t^2\,\mathbf K\bigr)\,\ddot{\mathbf u}_{n+1} \;=\; \mathbf F_{n+1} - \mathbf C\,\tilde{\dot{\mathbf u}}_{n+1} - \mathbf K\,\tilde{\mathbf u}_{n+1}.$$

Correctores:
$$\mathbf u_{n+1} = \tilde{\mathbf u}_{n+1} + \beta\Delta t^2\,\ddot{\mathbf u}_{n+1}, \qquad
  \dot{\mathbf u}_{n+1} = \tilde{\dot{\mathbf u}}_{n+1} + \gamma\Delta t\,\ddot{\mathbf u}_{n+1}.$$

### 5. Aceleración inicial
$\ddot{\mathbf u}_0$ se calcula consistentemente con la ecuación de movimiento linealizada (§1) en $t_0$:
$$\mathbf M\,\ddot{\mathbf u}_0 = \mathbf F(t_0) - \mathbf C\,\dot{\mathbf u}_0 - \mathbf F_{\text{int}}(\mathbf u_b) - \mathbf K_b\,(\mathbf u_0 - \mathbf u_b),$$
con $\mathbf u_0$ completo (apoyos incluidos); en libres, el término constante es $\mathbf F_\text{dir} = \mathbf T^\top(\mathbf K_b\,\mathbf g + \mathbf F_{\text{int}}(\mathbf u_b) - \mathbf K_b\,\mathbf u_b)$ (§7). Con base $\mathbf u_b = \mathbf 0$ es la forma de Q15. **Al continuar** otro análisis, la aceleración sólo se hereda entre tramos lineales de la misma base, el mismo Rayleigh y la misma masa (2026-12-16, verificación del teórico de B-ii, hallazgo 2: con otra discretización de la masa la heredada tampoco cumple esta ecuación, 73 % de error en $\ddot{\mathbf u}_0$, *medido*); en cualquier otro caso (en particular al continuar un transitorio no lineal) se recalcula con esta ecuación. Al continuar un transitorio no lineal el amortiguamiento pasa de $\beta\mathbf K_0$ (el de los integradores de Newton) a $\beta\mathbf K_b$, y la aceleración heredada incumpliría la ecuación linealizada en $\mathbf M^{-1}\beta(\mathbf K_0 - \mathbf K_b)\dot{\mathbf u}_s$ (con $\mathbf K_b = 0.3\,\mathbf K_0$, 2.3 veces la aceleración de amortiguamiento del propio modelo lineal, y reacciones del instante inicial que no equilibran; *calculado* por el teórico, revisión del 2026-12-08, hallazgo 5).

### 6. Parámetros canónicos
| Esquema | β | γ | Propiedades |
|---|---|---|---|
| **Average acceleration (default)** | 1/4 | 1/2 | Incondicionalmente estable, sin amortiguamiento numérico, exactitud $O(\Delta t^2)$ |
| Linear acceleration | 1/6 | 1/2 | Condicionalmente estable ($\Delta t \le 2\sqrt{3}/\omega_{\max}$), $O(\Delta t^2)$ |
| Fox-Goodwin | 1/12 | 1/2 | Condicionalmente estable, $O(\Delta t^4)$ |
| Diferencias centradas | 0 | 1/2 | Explícito; condicionalmente estable ($\Delta t \le 2/\omega_{\max}$), $O(\Delta t^2)$ |

### 7. Imposición de Dirichlet con apoyos constantes
Mismo mecanismo que estática (ADR 0004 fase 1) con operador $\mathbf T$ que selecciona DOFs libres y $\mathbf g$ que recoge los valores prescritos: $\mathbf u = \mathbf T\,\mathbf u_\text{free} + \mathbf g$. Como $\mathbf g$ es constante, $\dot{\mathbf u} = \mathbf T\,\dot{\mathbf u}_\text{free}$ y $\ddot{\mathbf u} = \mathbf T\,\ddot{\mathbf u}_\text{free}$. El sistema efectivo se proyecta a DOFs libres:
$$\mathbf A_\text{eff,red}\,\ddot{\mathbf u}_{\text{free},n+1} = \mathbf T^\top\mathbf F_{n+1} - \mathbf F_\text{dir} - \mathbf C_\text{red}\,\tilde{\dot{\mathbf u}}_\text{free} - \mathbf K_\text{red}\,\tilde{\mathbf u}_\text{free}, \qquad \mathbf F_\text{dir} = \mathbf T^\top\bigl(\mathbf K_b\,\mathbf g + \mathbf F_{\text{int}}(\mathbf u_b) - \mathbf K_b\,\mathbf u_b\bigr),$$
donde $\mathbf A_\text{eff,red} = \mathbf M_\text{red} + \gamma\Delta t\,\mathbf C_\text{red} + \beta\Delta t^2\,\mathbf K_\text{red}$, con $\mathbf K_\text{red} = \mathbf T^\top\mathbf K_b\,\mathbf T$. El término constante $\mathbf F_\text{dir}$ (apoyos prescritos y fuerzas internas de la base, §1; con $\mathbf u_b = \mathbf 0$, $\mathbf T^\top(\mathbf K_0\,\mathbf g + \mathbf F_{\text{int}}(\mathbf 0))$ de Q15) se precalcula una vez; en HHT entra una sola vez (sus pesos $1+\alpha$ y $-\alpha$ suman 1; con α ≠ 0 una constante ponderada sólo con $1+\alpha$ daría 11 % de error a α = −0.1, *calculado* por el teórico). La expansión final a globales es $\mathbf u_n = \mathbf T\,\mathbf u_{\text{free},n} + \mathbf g$.

Con restricciones multipunto las filas esclavas de $\mathbf T$ llevan los coeficientes $\alpha_{si}$ de sus maestros y el mismo esquema vale sin cambios ($\mathbf M_\text{red} = \mathbf T^\top\mathbf M\,\mathbf T$, $\mathbf C_\text{red} = \mathbf T^\top\mathbf C\,\mathbf T$); verificado con el oráculo del nodo fundido en `tests/test_mpc_dynamic.py`.

### 8. Factorización reutilizable
Con $\Delta t$ constante y problema lineal, $\mathbf A_\text{eff,red}$ es constante. Se factoriza una vez al inicio (ADR 0003 — `FactorizedSolver`) y cada paso es una resolución triangular barata. Para $N_t$ pasos sobre $N_\text{libre}$ DOFs: coste $\sim O(\text{factor})_\text{una vez} + N_t \cdot O(N_\text{libre})_\text{por paso}$.

---

## Contrato de implementación

```yaml
name: NewmarkSolver
kind: solver
status: validated       # draft → implemented → validated

interface:
  yaml_type: NewmarkSolver
  output: TransientResult   # campos: t_history, u_history, udot_history, uddot_history

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - hughes: "cap. 9 (familia de Newmark)"
    - bathe: "§9.2 (método de Newmark)"
  general_codes:
    - opensees: "integrator Newmark"
    - ansys: "TRNOPT,FULL (Newmark)"

parameters:
  - { name: t_end,     type: float, domain: positive, required: true,                desc: "Tiempo final del análisis (s)" }
  - { name: dt,        type: float, domain: positive, required: true,                desc: "Paso temporal constante (s)" }
  - { name: beta,      type: float, domain: nonnegative, required: false, default: 0.25, desc: "Parámetro β de Newmark (default: average acceleration). β ≥ 0 (decisión D6 del usuario, ADR 0049): con β < 0 el límite de estabilidad queda por debajo del de la diferencia central" }
  - { name: gamma,     type: float, required: false, default: 0.5,  desc: "Parámetro γ de Newmark. γ ≥ 1/2 (D6, ADR 0049; rango comprobado por el constructor): con γ < 1/2 el esquema es inestable con cualquier Δt" }
  - { name: rayleigh,  type: dict,  required: false, default: null, desc: "Amortiguamiento Rayleigh: {alpha, beta} directos o {xi1, omega1, xi2, omega2} para calibración modal" }
  - { name: u0,        type: ndarray, required: false, default: null, desc: "Desplazamiento inicial (ndof,); cero por defecto" }
  - { name: u0_dot,    type: ndarray, required: false, default: null, desc: "Velocidad inicial (ndof,); cero por defecto" }
  - { name: F_func,    type: callable, required: false, default: null, desc: "Callback Python F_func(t) -> ndarray (ndof,); cero por defecto" }
  - { name: linear_algebra, type: str, required: false, default: "auto", desc: "Backend para factorizar A_eff (ADR 0003)" }
  - { name: lumping,   type: str, required: false, default: "consistent", desc: "Discretización de masa; solo 'consistent' en esta fase" }

requirements:
  - "Todos los materiales del modelo declaran `density > 0` (ADR 0008)."
  - "K lineal y constante (hipótesis de pequeñas deformaciones, material elástico)."
  - "Apoyos Dirichlet constantes en el tiempo."

conventions:
  units:   "heredadas del modelo (ADR 0008); t en s, ω en rad/s, F en N consistente con kg/N/m."
  damping: "Rayleigh proporcional: C = α·M + β·K. Si se pasan (ξ₁,ω₁),(ξ₂,ω₂), (α,β) se derivan automáticamente."
  stability: |
    Default (β=1/4, γ=1/2) es incondicionalmente estable. Para β=0 (diferencias
    centradas) o β=1/6 (lineal) el usuario es responsable de que Δt ≤ 2/ω_max;
    el solver no comprueba esta cota automáticamente.

out_of_scope:
  - "Apoyos dependientes del tiempo (multi-support excitation sísmica) — diferido."
  - "Δt adaptativo — diferido."
  - "Generalized-α, Bossak-α — diferidos (variantes adicionales de la familia con amortiguamiento numérico)."
  - "No-linealidad y disipación numérica controlada — implementados como variantes en clases hermanas (`NewtonNewmarkSolver`, `HHTSolver`, `NewtonHHTSolver`); fases 4 y 3-bis del ADR 0009, cerradas."

acceptance:
  verification:
    - name: oscilador_1gdl_no_amortiguado
      setup: |
        Sistema 1 GDL: M=1, K=ω²=25 (ω=5 rad/s), C=0. Condiciones iniciales
        u₀=1, u̇₀=0. F(t)=0. Δt=ω·T/100 (100 pasos por período). Integrar
        durante 4 períodos.
      expect: |
        u(t) = cos(ω·t) exacto. Error máximo en u durante el intervalo
        < 1% (β=1/4 tiene error de período O(Δt²) bajo control con 100
        pasos por período).
      tol_rel: 0.01
    - name: oscilador_1gdl_amortiguado_rayleigh
      setup: |
        Sistema 1 GDL: M=1, K=25, C=2·ξ·ω·M con ξ=0.05 (sub-amortiguado).
        u₀=1, u̇₀=0, F=0. Δt = T/100, t_end = 4·T. Construir C vía
        Rayleigh con un único par (ξ, ω).
      expect: |
        u(t) = e^(-ξωt)·(cos(ω_d·t) + (ξω/ω_d)·sin(ω_d·t)) con
        ω_d = ω·√(1-ξ²). Error máximo < 2 %.
      tol_rel: 0.02
    - name: viga_voladizo_carga_subita_modal_vs_newmark
      setup: |
        Voladizo Frame2DEuler (20 elementos) con carga puntual aplicada en
        el extremo en t=0 como step function. Δt = T₁/40 (T₁ período del
        primer modo), t_end = 2·T₁. Sin amortiguamiento.
      expect: |
        La reconstrucción modal de la respuesta (superposición de primeros
        5 modos forzados por F(t)=H(t)·F₀ con solución analítica conocida)
        coincide con Newmark a < 5 %.
      tol_rel: 0.05
    - name: orden_de_convergencia
      setup: |
        Oscilador 1 GDL no amortiguado integrado con β=1/4, γ=1/2 a
        Δt, Δt/2, Δt/4. Calcular el error máximo en u contra solución
        analítica.
      expect: |
        El cociente de errores e(Δt)/e(Δt/2) tiende a 4 (orden 2 exacto).
      tol_rel: 0.5  # tolerancia sobre el cociente: 4 ± 2
  specific:
    - name: rayleigh_calibration
      setup: "Dados (ξ₁=0.02, ω₁=10), (ξ₂=0.05, ω₂=100), calibrar (α, β)."
      expect: |
        α = 2·ω₁·ω₂·(ξ₁·ω₂ − ξ₂·ω₁)/(ω₂² − ω₁²) ≈ 0.303,
        β = 2·(ξ₂·ω₂ − ξ₁·ω₁)/(ω₂² − ω₁²) ≈ 9.6e-4.
        Y verificar ξ(ω_n) = (α/ω_n + β·ω_n)/2 reproduce ξ₁ en ω₁ y ξ₂ en ω₂.
      tol_rel: 1.0e-10

references:
  - "Newmark N. M. (1959), A method of computation for structural dynamics, J. Eng. Mech. Div. ASCE."
  - "Bathe K.-J., Finite Element Procedures (2014), cap. 9 (matriz de masa) y cap. 9.4 (Newmark)."
  - "Hughes T. J. R., The Finite Element Method, cap. 9 (algoritmos de integración temporal)."
  - "Chopra A. K., Dynamics of Structures, cap. 5 (1 GDL) y cap. 15 (MDOF Newmark)."
  - "ADR 0003 — Capa algebraica (factorización reutilizable de A_eff)."
  - "ADR 0007 — Convergencia y tolerancias."
  - "ADR 0009 — Análisis modal y dinámico (este solver es la fase 3)."
```

---

## Implementación

- **Archivo**: [solidum/math/solvers/newmark.py](../../solidum/math/solvers/newmark.py) (clase `NewmarkSolver`, registrada vía `@SolverRegistry.register`).
- **Amortiguamiento**: [solidum/math/damping.py](../../solidum/math/damping.py) (`rayleigh_from_modes`, `rayleigh_xi`).
- **Tipo de resultado**: [`TransientResult`](../../solidum/results.py) — dataclass frozen con `t_history`, `u_history`, `udot_history`, `uddot_history`, `n_steps`, `alpha_rayleigh`, `beta_rayleigh`, `converged`.
- **Entrypoint público**: [`solidum.run_transient`](../../solidum/entry.py) para uso programático; [`solidum.run_yaml`](../../solidum/entry.py) despacha automáticamente cuando el YAML declara `solver: type: NewmarkSolver`.
- **Pipeline**: base de linealización (`start_analysis` → `resolve_linearization_base`, ADR 0048: virgen, la del análisis de rigidez fija que continúa o la captura sobre una etapa no lineal) → `Assembler.assemble_mass_matrix()` → `C = α·M + β·K_b` → reducción simultánea por Dirichlet (operador `T`) → constante `F_dir` (`_shared.base_constant`) → aviso (f) (`linearization.warn_unstable_base`) → cálculo de `ü₀` (o la heredada de un tramo con la misma base, el mismo Rayleigh y la misma masa) → factorización única de `A_eff_red = M_red + γΔt·C_red + βΔt²·K_red` → bucle de pasos con resolución triangular reutilizada → reacciones con `F_int,lin` (`LinearizationBase.internal_forces_at`).
- **Tests**:
  - [tests/test_newmark.py](../../tests/test_newmark.py) — 14 tests:
    - `TestRayleighCalibration`: `(α, β)` reproduce ξ objetivo en ω₁, ω₂; errores agregados (ω iguales, no positivos).
    - `TestNewmark1DofUndamped`: vibración libre `u(t) = cos(ωt)` a 1 %; estado inicial preservado.
    - `TestNewmark1DofDamped`: respuesta sub-amortiguada `e^(-ξωt)·(cos(ω_d·t) + ...)` a 2 %; coeficientes Rayleigh propagados al `TransientResult`.
    - `TestNewmark1DofStepResponse`: `u(t) = (F₀/K)(1 − cos(ωt))` a 0.1 %.
    - `TestNewmarkConvergenceOrder`: cociente de errores al refinar Δt ∈ {T/40, T/80, T/160} cae en `[3.5, 4.5]` → orden 2 confirmado.
    - `TestNewmarkContract`: validaciones de constructor y `run_transient`.
    - `TestNewmarkYamlPipeline`: end-to-end desde YAML.
- **Notas de traducción**:
  - **Factorización única**: con `Δt` constante y problema lineal, `A_eff_red` es invariante; se factoriza al inicio (`A_solver.factorize(A_eff)`) y cada paso es una sustitución triangular barata (ADR 0003 — `FactorizedSolver`).
  - **`reduce_pair` vs `reduce` triple**: en el problema modal `reduce_pair(K, M)` basta porque `g` no entra en autovalores. En Newmark se manejan tres matrices (`K, M, C`) y un término constante `F_dir = Tᵀ(K_b·g + F_int(u_b) − K_b·u_b)` (§7); desde el paso B del ADR 0048 lo da una sola función, `_shared.base_constant`, que usan los tres integradores lineales (antes estaba repetido en tres sitios).
  - **Aceleración inicial consistente**: `M·ü₀ = F(0) − F_int(0) − C·u̇₀ − K·u₀` (§5) resuelve un sistema lineal aparte; se usa el dispatcher de la capa algebraica sobre `M_red` (siempre SPD si la masa es consistente y la densidad estrictamente positiva).
  - **`F_func` opcional**: si es `None`, se trata como vector cero (vibración libre). El callback se invoca una vez por paso con `t_{n+1}`; el usuario es responsable de la coherencia temporal (no se reusan valores entre pasos).
  - **El bloque `convergence:` del YAML** (ADR 0007) se omite para `NewmarkSolver` igual que para `LinearSolver` y `ModalSolver`: la fase 3 es lineal y no hay iteración Newton interna; cuando entre la fase 4 (Newton dentro de cada paso), el bloque se reincorporará.

---

## Diálogo

- **2026-05-13** · Validado. Los 14 tests de `tests/test_newmark.py` cubren `acceptance.verification` (osciladores 1 GDL no amortiguado / amortiguado / step / orden de convergencia) y `acceptance.specific` (calibración Rayleigh). Promovido `status: validated`.
- **2026-09-22** · Auditoría global: masa reducida singular (DOF libre sin masa, `density = 0.0`) → `ValueError` que nombra la causa, en vez de un historial de `NaN` con un simple warning de scipy. `number_of_steps` evita el paso espurio cuando `t_end = n·dt` acumula redondeo (t_final = t_end + dt en el 5 % de los pares).
- **2026-09-22** · `record_internal_forces=True` (deuda #15): registra `elem.internal_forces(u_k)` en cada paso con el estado interno de ese paso (`TransientResult.element_forces_history`; `internal_forces_history(domain)` lo devuelve). Opt-in por coste; sin él, reconstrucción lazy con el estado final y aviso. Verificado contra análisis truncados en `t_k` con plasticidad (`tests/test_transient_forces_history.py`). Además `assemble_system` ya no deja el estado trial evaluado en `u = 0` (deuda #18).
- **2026-09-30** · Auditoría de las MPC (ADR 0004): primer test propio con restricciones multipunto (antes Newmark sólo servía de referencia en el test de periodicidad de los solvers de Newton). El oráculo del nodo fundido —ménsula de Frame2DEuler inclinada 30° partida y atada con u_s = u_m, esclavo a cada lado, masa consistente y concentrada con Rayleigh— se cumple hasta el redondeo en u, u̇, ü y en la historia de N, V, M, también con la carga aplicada en el esclavo; con un nodo colgante de dos maestros y masa concentrada se conserva Σm·ü = ΣF a escala de 1 m y de 10 µm (`tests/test_mpc_dynamic.py`). Documentada la proyección de las condiciones iniciales (§1): los esclavos se reconstruyen como `T·u0[libres] + g` y, si el valor dado incumple una MPC con maestros, el solver lo avisa en el log (las filas Dirichlet no avisan; su proyección tiene test propio). Sin cambio de física.
- **2026-11-09** · Revisión de generalidad (ADR 0025, §6): el solver deja `termination` (`"t_end"` o `"diverged"`), `completed`, `steps_done`, `t_final` y `U_final`, también tras una excepción, y `TransientResult.termination`. El integrador lineal implícito no se detiene por divergencia. Un grado de libertad libre sin masa da `MasslessDofsError` que lo nombra (`initial_acceleration`, deuda #34). Con `record_internal_forces=True`, el historial de fuerzas internas descuenta las cargas equivalentes que lleva `F(t)` (ADR 0027). Sin cambio de resultados numéricos; pruebas en `tests/test_transient_termination.py` y `tests/test_load_vector.py`.
- **2026-11-09** · **Continuación** ([ADR 0029](../adr/0029-continuidad-de-los-analisis-en-el-tiempo.md)): `continue_from(previous)` / `previous=` parte de un estático (en reposo, con su carga constante y sus cargas equivalentes; aviso si no está en equilibrio) o de un transitorio (estado final e instante final, tiempo absoluto, aceleración heredada). Test: `tests/test_transient_continuation.py` (parar y continuar es igual que no parar, también con plasticidad). Sin cambio de resultados sin `previous`.
- **2026-11-09** · Progreso paso a paso: `step_callback(step, U, t)` tras cada paso convergido (`run_transient`/`run_thermal_transient(..., step_callback=)`, también desde `run_yaml` y en las etapas), en `TransientTrace.converged`, común a los integradores. Sin cambio de física. Test: `tests/test_transient_progress.py`.
- **2026-11-09** · Grados de libertad sin masa (deuda #34, decisión del usuario; ADR 0024 §6 bis): la aceleración inicial se toma consistente, $\ddot{\mathbf u}_m = \mathbf M_{mm}^{-1}\mathbf r_m$ y $\ddot{\mathbf u}_0 = -\mathbf K_{00}^{-1}\mathbf K_{0m}\ddot{\mathbf u}_m$ (con la tangente en $\mathbf u_0$ en las variantes de Newton), en vez de detenerse con `MasslessDofsError`. Criterio: el edificio de cortante de tres pisos (18 de 21 grados de libertad sin masa) con carga desde $t = 0$ coincide con el problema 3×3 condensado integrado con el mismo esquema a 1e-9, sin y con Rayleigh, y las aceleraciones de los grados de libertad sin masa son las consistentes. Test: `tests/test_transient_massless_dofs.py`.
- **2026-11-09** · Reacciones de los apoyos ([ADR 0030](../adr/0030-reacciones-en-los-analisis-dinamicos.md), decisión del usuario): `R_history` = $\mathbf F_\text{int} + \mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} - \mathbf F$ en los apoyos en cada instante, con la parte $\mathbf C\dot{\mathbf u}$ en `R_damping_history`; `total_reaction("ux")` es el cortante basal (`damping=False`, sin Rayleigh). Test: `tests/test_dynamic_reactions.py`.
- **2026-11-30 / 2026-12-07** · Linealización en $\mathbf u = \mathbf 0$ (spec `Quad4TL`, decisiones del usuario): la salida evalúa los elementos con su linealización en cada instante escrito, sin confirmar el estado (Q13); y la ecuación incluye las fuerzas internas en $\mathbf u = \mathbf 0$ (Q15, «la 1»; §1). *Medido*: dos cables pretensados en V con masa y sin carga quedaban quietos; ahora, en reposo en la solución del estático lineal, no se mueven, y desde $\mathbf u = \mathbf 0$ oscilan alrededor de ella con la solución discreta exacta $u_s(1 - \cos n\theta)$. Pruebas: `tests/test_linear_time_integrators_output.py`, `tests/test_linear_dynamics_initial_forces.py`.
- **2026-12-08** · Estado base y linealización del material (spec `Quad4TL` Q16, (a) y (b), decisiones del usuario, «Tu recomendación»): §1 y §3; vale igual para `HHTSolver` y la diferencia central lineal. ADR 0048. Pendiente de la revisión del teórico antes de programar.
- **2026-12-08** · Q16 (c) (decisión del usuario): sin `previous=` sobre un modelo con historia confirmada, error; al continuar un análisis de rigidez fija, su misma base (§1; R5 de la revisión del arquitecto).
- **2026-12-09** · Q16 (d) (decisión del usuario; cierra Q6 de `Quad4TL`): la salida de un integrador lineal sobre una etapa reporta esfuerzos y fuerzas internas totales (§3).
- **2026-12-09** · Q16 (f) (decisión del usuario): si $\mathbf K_b$ tiene autovalores negativos, el integrador lineal avisa, como el modal sobre la misma etapa (ADR 0031 §3), y calcula (§1).
- **2026-12-09** · Retoques de la revisión del teórico (hallazgos 4, 5 y 7) aplicados: §5 y §7 con la base ($\mathbf K_b$, $\mathbf F_{\text{int}}(\mathbf u_b)$), aceleración inicial recalculada salvo entre tramos lineales de la misma base y el mismo Rayleigh, §3 completo para los TL (Almansi, esfuerzo y deformación plana, ángulos), §2 con $\mathbf K_b$. ADR 0048 reescrito (2026-12-09).
- **2026-12-14** · Paso A del ADR 0048 implementado: sin etapa y continuando un estático lineal o un tramo de un integrador lineal, la base virgen en $\mathbf u = \mathbf 0$ ($\mathbf K_b$ y $\mathbf F_{\text{int}}(\mathbf 0)$ de `LinearizationBase`, materiales sustituidos por su linealización, sin variables internas confirmadas); con historia y sin `previous=`, error (c); sobre una etapa no lineal, error hasta el paso B (§1). Pruebas: `tests/test_linearization_base.py`.
- **2026-12-14** · Texto del aviso (f) (decisión del usuario, «si» a la opción 1; Reglas §3, segunda pregunta): «El análisis "<etapa>" parte del estado de la etapa "<base>", y su rigidez tiene <n> autovalores negativos: ese estado es inestable (p. ej. una carga axial por encima de la de pandeo) y la respuesta lineal crecerá sin límite en esas direcciones. Se calcula igual. Para seguir la respuesta real más allá de la inestabilidad, use un integrador no lineal (NewtonNewmarkSolver o NewtonHHTSolver).» Desde Python, sin nombres de etapa, nombra el solver y «el análisis de previous=», como el aviso (e1); los integradores no lineales se nombran desde el registro (`nonlinear_alternatives`). Vale para `HHTSolver` y la diferencia central lineal.
- **2026-12-16** · Paso B-ii del ADR 0048 implementado: continuar una etapa no lineal con un integrador lineal ya no es error; es la perturbación en el tiempo de §1, con la constante de §7 (una sola vez en HHT-α), la aceleración inicial de §5 (heredada sólo entre tramos de la misma base, el mismo Rayleigh y la misma masa: entre tramos lineales con otro Rayleigh u otra masa ya no se hereda) y el aviso (f) con el texto aprobado (con 1 autovalor, en singular). **Adaptación del texto pendiente de confirmar por el usuario**: con la base en $\mathbf u = \mathbf 0$ y elementos de cinemática no lineal con fuerzas internas iniciales (p. ej. un puntal precomprimido), donde no hay etapa base, el texto que propone el teórico (verificación de B-ii, hallazgo 1): «El análisis "<etapa>" se linealiza en la configuración inicial (u = 0, con las fuerzas internas iniciales del modelo), y esa rigidez tiene <n> autovalores negativos (p. ej. un elemento precomprimido por encima de su carga de pandeo): la respuesta lineal crecerá sin límite en esas direcciones.» seguido de «Se calcula igual. Para seguir la respuesta real…», como el aprobado. Hoy no lo alcanza ningún elemento del programa principal (los únicos con fuerza interna en u = 0 son los cables, sólo a tracción; *medido* por el teórico). Desde el YAML, la salida de la rama va a archivos `<modelo>_<etapa>` (ADR 0048 punto 10). Verificado con `tests/test_linearization_time_branch.py`: reposo sobre etapas con plasticidad, daño y corrotacional; escalón con amortiguamiento supercrítico = perturbación estática; frecuencia = modal sobre la etapa; aceleración inicial; reacciones; aviso.
