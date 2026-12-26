# Catálogo de elementos

> Referencia rápida de los elementos implementados. Una entrada por elemento y, tras los marcos, la familia de **secciones de marco** que estos consumen (`FiberSection`, [ADR 0021](adr/0021-secciones-de-marco-y-seccion-por-fibras.md)). Para detalles físicos/numéricos → código fuente.
>
> **Ensamblaje por lotes (ADR 0014)**: los sólidos isoparamétricos 2D/3D y los térmicos declaran `BATCH_KINEMATICS` (la misma cinemática compilada que usa `compute_element_state`; **no lanza**: devuelve `det J ≤ 0` si el jacobiano degenera y el ensamblador lanza el `ValueError` con el id), los planos `BATCH_SCALE = "thickness"` y, para el post-proceso por familia, las funciones de forma (`BATCH_SHAPE_FUNCTIONS` en los lineales; las bases de orden superior y térmica las toman de `_SHAPE_FN` / `_shape_functions`); el `Assembler` los agrupa en familias y los evalúa en un único kernel, serie o paralelo. Los estructurales 1D siguen el camino por elemento, igual que todo elemento con estado propio (`element_is_batchable` lo excluye, ADR 0020) y el elemento del módulo de usuario `discontinuities` (al final del catálogo).
>
> **Convenciones**: `STRAIN_DIM` = dimensión Voigt esperada del material asociado (1 = axial escalar, 3 = 2D `[ε_xx, ε_yy, γ_xy]`, 6 = 3D). DOFs por nodo = `DOF_NAMES`.
>
> **Cargas de línea y fuerzas internas a lo largo del elemento (ADR 0044)**: los elementos de línea (`LineElementMixin`: armaduras y marcos, no los cables) declaran sus capacidades `LINE_LOADS`, `LINE_LOAD_LOCAL_AXES` (no en `Truss3D` ni `Truss3D3`) e `INTERNAL_FORCES_ALONG` (no en `Truss2D3` ni `Truss3D3`), y reciben el bloque YAML `line_loads` (`q` global, `q_local`, `projected`). Las fuerzas internas a lo largo del elemento salen por estática del tramo a partir de las de extremo y de la carga (`SolveResult.internal_forces_along`, historia con `at`, archivo de diagramas); formulación en las specs Frame2DEuler §14–§15, Frame3D §13–§14, Frame2DTimoshenko §14, Frame2DEulerCorot §11 y Truss2D/Truss3D §12. Pruebas: [tests/test_line_loads.py](../tests/test_line_loads.py). Validado como usuario en 2D el 2026-11-27 (marco portal, viga continua, faldón con nieve proyectada; error relativo ≤ 4.4·10⁻¹⁰ frente a la solución cerrada; spec Frame2DEuler, Diálogo), y el mismo día en 3D (parrilla en L y miembro oblicuo con `q_local` y `projected`, error ≤ 4.2·10⁻¹⁰; spec Frame3D, Diálogo) y en el marco corrotacional (voladizo con gran flecha frente a la elástica, orden 2 y < 0.1 % desde 16 elementos; `q_local` muerta; spec Frame2DEulerCorot, Diálogo). Sin validar como usuario: las armaduras corrotacionales. En una perturbación lineal (ADR 0031) las fuerzas internas de los elementos corrotacionales (marco, armaduras y cables) son la linealización de las del análisis no lineal, con el giro de la cuerda (decisión del usuario del 2026-11-28), y el diagrama es la linealización de la estática del tramo alrededor del estado base: ejes y longitud de la cuerda del estado base más los términos del cambio de la cuerda sobre la carga del estado base (decisión del usuario del 2026-11-27; spec Frame2DEulerCorot §11); es superponible y cierra con las fuerzas de extremo, exactamente con carga uniforme en el estado base (con carga variable queda el cierre de segundo orden de la spec §11). Por ahora sólo desde Python: la salida del YAML no escribe las etapas de perturbación.

---

## Truss2D — barra axial 2D

Elemento sólido 1D de primer orden, inmerso en el plano. Dos nodos; transmite exclusivamente fuerza axial.

### Cinemática
- Interpolación lineal del desplazamiento entre los dos nodos.
- Deformación axial uniforme en el elemento.

### Formulación
Cosenos directores del eje: `c = (x₂−x₁)/L`, `s = (y₂−y₁)/L`.

```
ε     = B · u_e,          B = (1/L) · [−c, −s, c, s]
K_e   = (E·A / L) · dᵀd,  d = [−c, −s, c, s]
F_int = σ·A · d
```

### Convenciones
- Convención de signos: `σ > 0 ⇔ ε > 0 (elongación)`.
- `STRAIN_DIM = 1`: la deformación que recibe el material es un escalar (no Voigt).
- La orientación de los nodos no afecta el resultado (`K_e` y `F_int` son invariantes bajo su permutación).

### Parámetros
- `A` — área de la sección transversal.

### Cargas distribuidas
- `compute_body_load(b)` reparte `b · A · L₀ / 2` por nodo en cada componente global (forma cerrada exacta para `b` uniforme). Útil para peso propio: `b = (0, -ρ·g)`. Acepta también un campo `b(x)` (ADR 0022), integrado con Gauss de 4 puntos, cada componente global con las funciones lineales.

### Régimen de validez
- Pequeñas deformaciones (`|ε| ≲ 10⁻²`) y pequeños desplazamientos.
- Cargas exclusivamente axiales. Si la carga transversal sobre la barra no es despreciable → `Frame2DEuler` / `Frame2DTimoshenko`.

### Validación
- Tests: [tests/test_truss.py](../tests/test_truss.py) · `TestTruss2D`; [tests/validation/test_mms_frames.py](../tests/validation/test_mms_frames.py) (soluciones manufacturadas, ADR 0022) y [tests/test_line_elements.py](../tests/test_line_elements.py) (campo interior y carga como campo): con `u*` polinómico el error nodal es de redondeo (exactitud nodal, Tong 1969) y con `u*` suave, orden 2 en L² y 1 en energía.
- Archivo fuente: [solidum/elements/truss.py](../solidum/elements/truss.py) · clase `Truss2D`.
- Spec: [docs/specs/Truss2D.md](specs/Truss2D.md).
- Referencia: Bathe, *Finite Element Procedures*, §4.2.1.

---

## Truss2DCorot — armadura 2D corotacional

Barra axial 2D en régimen de **grandes desplazamientos y rotaciones con pequeña deformación** (Updated Lagrangian). Hereda de `Truss2D`; comparte DOFs, parámetros y contrato con el material.

### Cinemática
- Longitud y cosenos directores se recalculan en configuración **corriente** en cada evaluación.
- Deformación ingenieril corotacional: `ε = (l − L₀)/L₀`.

### Formulación
```
d = [−c_θ, −s_θ, c_θ, s_θ]      (dirección corriente del eje)
n = [−s_θ,  c_θ, s_θ, −c_θ]     (perpendicular al eje)
K_M   = (E·A / L₀) · d·dᵀ
K_G   = (N / l) · n·nᵀ           (rigidez geométrica)
K_T   = K_M + K_G
F_int = N · d
```

### Cargas distribuidas
- Heredado de `Truss2D`: `compute_body_load(b)` reparte `b · A · L₀ / 2` por nodo, evaluado en geometría de referencia (aproximación estándar para cargas conservadoras en formulaciones corotacionales).

### Régimen de validez
- `|ε| ≲ 10⁻²` (pequeña deformación axial).
- Desplazamientos y rotaciones de cualquier magnitud.
- Cargas exclusivamente axiales.
- **Fuera de alcance**: pandeo por bifurcación (se capta ablandamiento precrítico pero no el punto crítico; para snap-through usar arc-length).

### Validación
- Tests: [tests/test_truss.py](../tests/test_truss.py) · `TestTruss2DCorot` (3 tests, uno por criterio de aceptación).
- Archivo fuente: [solidum/elements/truss.py](../solidum/elements/truss.py) · clase `Truss2DCorot`.
- Spec: [docs/specs/Truss2DCorot.md](specs/Truss2DCorot.md).
- Referencias: Crisfield §3.3, Belytschko §4.5.

---

## Truss3D — barra axial 3D

Elemento sólido 1D de primer orden, inmerso en el espacio tridimensional. Dos nodos articulados; transmite exclusivamente fuerza axial. Régimen estrictamente de **linealidad geométrica**.

### Cinemática
- Interpolación lineal del desplazamiento entre los dos nodos.
- Deformación axial uniforme en el elemento.
- Configuración inicial fija: `L₀`, `cₓ`, `c_y`, `c_z` no se actualizan con los desplazamientos.

### Formulación
Cosenos directores del eje: `cₓ = (x₂−x₁)/L`, `c_y = (y₂−y₁)/L`, `c_z = (z₂−z₁)/L`.

```
ε     = B · u_e,          B = (1/L) · [−cₓ, −c_y, −c_z, cₓ, c_y, c_z]
K_e   = (E·A / L) · d·dᵀ,  d = [−cₓ, −c_y, −c_z, cₓ, c_y, c_z]    (6×6, rango 1)
F_int = σ·A · d
```

### Convenciones
- Convención de signos: `σ > 0 ⇔ ε > 0 (elongación)`.
- `STRAIN_DIM = 1`: la deformación que recibe el material es un escalar (no Voigt).
- La orientación de los nodos no afecta el resultado (`K_e` y `F_int` son invariantes bajo su permutación).
- Acepta nodos con 2 ó 3 coordenadas (completa con `z = 0` si la tercera falta).

### Parámetros
- `A` — área de la sección transversal.

### Cargas distribuidas
- `compute_body_load(b)` reparte `b · A · L₀ / 2` por nodo en cada componente global (forma cerrada exacta). Útil para peso propio: `b = (0, 0, -ρ·g)`. Acepta también un campo `b(x)` (ADR 0022), integrado con Gauss de 4 puntos, cada componente global con las funciones lineales.

### Régimen de validez
- Pequeñas deformaciones (`|ε| ≲ 10⁻²`), pequeños desplazamientos y pequeñas rotaciones.
- Cargas exclusivamente axiales.
- Para grandes rotaciones en 3D → `Truss3DCorot`.

### Validación
- Tests: [tests/test_truss.py](../tests/test_truss.py) · `TestTruss3D`; [tests/validation/test_mms_frames.py](../tests/validation/test_mms_frames.py) (soluciones manufacturadas, ADR 0022) y [tests/test_line_elements.py](../tests/test_line_elements.py) (campo interior y carga como campo), con la línea orientada al azar.
- Archivo fuente: [solidum/elements/truss.py](../solidum/elements/truss.py) · clase `Truss3D`.
- Spec: [docs/specs/Truss3D.md](specs/Truss3D.md).
- Referencias: Bathe §4.2.1; Cook §2.3.

---

## Truss3DCorot — barra axial 3D corotacional

Barra axial 3D en régimen de **grandes desplazamientos y rotaciones con pequeña deformación** (Updated Lagrangian). Hereda de `Truss3D`; comparte DOFs, parámetros y contrato con el material.

### Cinemática
- Longitud y cosenos directores se recalculan en configuración **corriente** en cada evaluación.
- Deformación ingenieril corotacional: `ε = (l − L₀)/L₀`.
- La dirección perpendicular al eje es un **plano** (dimensión 2), no un vector único.

### Formulación
```
d = [−cₓ, −c_y, −c_z, cₓ, c_y, c_z]       (dirección corriente del eje)
ê = (cₓ, c_y, c_z),  P = I₃ − ê·êᵀ        (proyector 3×3 al plano perpendicular)

K_M   = (E·A / L₀) · d·dᵀ                  (6×6, rango 1)
K_G   = (N / l) · [[P, −P], [−P, P]]       (6×6, rango 2)
K_T   = K_M + K_G
F_int = N · d
```

### Cargas distribuidas
- Heredado de `Truss3D`: `compute_body_load(b)` reparte `b · A · L₀ / 2` por nodo, evaluado en geometría de referencia.

### Régimen de validez
- `|ε| ≲ 10⁻²` (pequeña deformación axial).
- Desplazamientos y rotaciones de cualquier magnitud en el espacio.
- Cargas exclusivamente axiales.

### Validación
- Tests: [tests/test_truss.py](../tests/test_truss.py) · `TestTruss3DCorot` (3 tests, uno por criterio de aceptación; el de rigidez geométrica verifica dos direcciones transversas independientes del plano perpendicular).
- Archivo fuente: [solidum/elements/truss.py](../solidum/elements/truss.py) · clase `Truss3DCorot`.
- Spec: [docs/specs/Truss3DCorot.md](specs/Truss3DCorot.md).
- Referencias: Crisfield §3.3; Belytschko §4.5.

---

## Truss2D3 / Truss3D3 — barra axial de segundo orden

Elemento sólido 1D **recto de tres nodos** `[i, j, m]` (extremos y nodo intermedio en el punto medio), en el plano (`Truss2D3`) o en el espacio (`Truss3D3`). Transmite sólo fuerza axial, con desplazamiento axial **cuadrático** y deformación lineal. Linealidad geométrica. Clasificación: **estándar** (Bathe 2014 §6.3.3, fig. 6.3; Abaqus T2D3/T3D3).

Motivo: la barra de refuerzo con adherencia-deslizamiento. Con los mismos nodos de barra, la cuadrática con integración nodal de la interfaz da un deslizamiento entre 10 y 50 veces más exacto que la lineal sin oscilar (datos en la spec). Es un elemento general.

### Formulación
Con `ξ = s/L ∈ [0, 1]`, `e` = cosenos directores del eje `i → j`:

```
N     = [(1−ξ)(1−2ξ), ξ(2ξ−1), 4ξ(1−ξ)]          orden [i, j, m]
B     = (1/L)·[4ξ−3, 4ξ−1, 4−8ξ] ⊗ eᵀ
K_e   = Σ_g w_g·L·Bᵀ·E_t·A·B   (Gauss 2 puntos)  = (EA/3L)·[[7,1,−8],[1,7,−8],[−8,−8,16]] ⊗ e·eᵀ
M_e   = (ρAL/30)·[[4,−1,2],[−1,4,2],[2,2,16]] ⊗ I;   concentrada ρAL·(1/6, 1/6, 2/3)
```

### Convenciones y salida
- `STRAIN_DIM = 1`, dos puntos de Gauss con su estado y longitud característica `L/2` (ADR 0028).
- `internal_forces`: `N_i`, `N_j` por **extrapolación lineal** desde los puntos de Gauss (el axial del elemento es lineal); no son las fuerzas nodales de extremo (`F_i·e = −(5N_i + N_j)/6`).
- VTK: celda `line3`.

### Parámetros
- `A` — área de la sección transversal.

### Cargas distribuidas
- `compute_body_load(b)`: uniforme, `b·A·L·(1/6, 1/6, 2/3)` por componente global; campo `b(x)` con Gauss de 4 puntos.

### Régimen de validez
- Pequeñas deformaciones, desplazamientos y rotaciones. Elemento recto con `m` en el punto medio (`ValueError` si no); las barras curvas y la variante corotacional quedan fuera.

### Validación
- Tests: [tests/test_truss_quadratic.py](../tests/test_truss_quadratic.py) (matrices cerradas, carga puntual y uniforme, Tong en los extremos y nodo intermedio superconvergente de orden 4, primera frecuencia axial a 1.6e-5 con 4 elementos, fluencia con endurecimiento); [tests/validation/test_mms_frames.py](../tests/validation/test_mms_frames.py) (órdenes 3 en L² y 2 en energía); [tests/test_line_elements.py](../tests/test_line_elements.py); barrido de contrato.
- Archivo fuente: [solidum/elements/truss_quadratic.py](../solidum/elements/truss_quadratic.py) · clases `Truss2D3`, `Truss3D3`.
- Specs: [docs/specs/Truss2D3.md](specs/Truss2D3.md), [docs/specs/Truss3D3.md](specs/Truss3D3.md).

---

## Cable2DCorot — cable 2D corotacional

Elemento 1D inmerso en el plano que modela un cable: dos nodos, transmite sólo fuerza axial de tracción. Cinemática corotacional; la unilateralidad la aporta el material (típicamente `CableMaterial1D`).

### Cinemática
- Idéntica a una barra corotacional: longitud y cosenos directores se recalculan en configuración corriente en cada evaluación.
- Deformación ingenieril corotacional: `ε = (l − L₀)/L₀`, con `L₀` la longitud sin tensión.
- La respuesta física de cable aparece **solo** si el material devuelve `σ = 0` en compresión.

### Pretensión
- Parámetro opcional `L0` (longitud sin tensión, > 0); por defecto, la longitud geométrica `L` entre nodos.
- `L0 < L` ⇒ el cable arranca pretensado con `N₀ = E·A·(L − L₀)/L₀` y rigidez geométrica `N₀/L` desde el primer paso; para una pretensión `N₀` dada, `L₀ = L/(1 + N₀/(E·A))`. `L0 > L` ⇒ arranca flojo.
- Masa y carga de cuerpo usan `ρ·A·L₀`: el material del cable descargado.

### Formulación
```
d = [−c_θ, −s_θ, c_θ, s_θ]
n = [−s_θ,  c_θ, s_θ, −c_θ]

K_M   = (E_t · A / L₀) · d·dᵀ        (0 si material destensado)
K_G   = (N / l) · n·nᵀ                (0 si N = 0)
K_T   = K_M + K_G
F_int = N · d                         (0 si N = 0)
```

### Cargas distribuidas
- `compute_body_load(b)` reparte `b · A · L₀ / 2` por nodo en cada componente global, evaluado en geometría de referencia. Útil para peso propio.

### Régimen de validez
- `|ε| ≲ 10⁻²` en régimen tensado.
- Grandes desplazamientos y rotaciones en el plano.
- Cables completamente destensados aportan `K_T = 0` al sistema global: otros elementos deben garantizar la estabilidad numérica.

### Independencia del diseño
El elemento **no hereda** de `Truss2DCorot`. La cinemática corotacional se implementa dentro de la clase para que futuras modificaciones de las armaduras no afecten a los cables, y viceversa.

### Validación
- Tests: [tests/test_cable_elements.py](../tests/test_cable_elements.py) · `TestCable2DCorot` (4 tests de aceptación: tensado, destensado, rotación rígida, cruce por cero) y `TestPretensionLongitudSinTension` (pretensión exacta, cuerda pretensada frente a la solución analítica no lineal, cable flojo, `L0` por defecto e inválida, masa y carga de cuerpo, lectura desde YAML).
- Archivo fuente: [solidum/elements/cable.py](../solidum/elements/cable.py) · clase `Cable2DCorot`.
- Spec: [docs/specs/Cable2DCorot.md](specs/Cable2DCorot.md).
- Referencias: Crisfield §3.3; Irvine §1.2.

---

## Cable3DCorot — cable 3D corotacional

Elemento 1D inmerso en el espacio que modela un cable: dos nodos, transmite sólo fuerza axial de tracción, puede rotar libremente en el espacio. Cinemática corotacional 3D; unilateralidad aportada por el material (típicamente `CableMaterial1D`).

### Cinemática
- Idéntica en filosofía a una barra corotacional 3D: longitud y cosenos directores se recalculan en configuración corriente.
- Deformación ingenieril corotacional: `ε = (l − L₀)/L₀`, con `L₀` la longitud sin tensión.
- La dirección perpendicular al eje es un **plano** (dimensión 2).

### Pretensión
- Parámetro opcional `L0`, con la misma semántica que en `Cable2DCorot`: con `L0 < L` la rigidez geométrica inicial `N₀/L` actúa en las dos direcciones perpendiculares al eje.

### Formulación
```
d = [−cₓ, −c_y, −c_z, cₓ, c_y, c_z]
ê = (cₓ, c_y, c_z),  P = I₃ − ê·êᵀ      (proyector 3×3)

K_M   = (E_t · A / L₀) · d·dᵀ            (0 si material destensado)
K_G   = (N / l) · [[P, −P], [−P, P]]     (0 si N = 0)
K_T   = K_M + K_G
F_int = N · d                            (0 si N = 0)
```

### Cargas distribuidas
- `compute_body_load(b)` reparte `b · A · L₀ / 2` por nodo en cada componente global, evaluado en geometría de referencia.

### Régimen de validez
- `|ε| ≲ 10⁻²` en régimen tensado.
- Grandes desplazamientos y rotaciones en el espacio.
- Cables completamente destensados aportan `K_T = 0` al sistema global.

### Independencia del diseño
No hereda de `Cable2DCorot` ni de `Truss3DCorot`. La maquinaria cinemática 3D se implementa íntegra dentro de la clase.

### Validación
- Tests: [tests/test_cable_elements.py](../tests/test_cable_elements.py) · `TestCable3DCorot` (4 tests de aceptación) y la parte 3D de `TestPretensionLongitudSinTension` (pretensión exacta en un cable oblicuo, cuerda pretensada con carga según −z).
- Archivo fuente: [solidum/elements/cable.py](../solidum/elements/cable.py) · clase `Cable3DCorot`.
- Spec: [docs/specs/Cable3DCorot.md](specs/Cable3DCorot.md).
- Referencias: Crisfield §3.3; Belytschko §4.5; Irvine §1.2.

---

## Frame2DEuler — marco/viga 2D Euler-Bernoulli

Viga esbelta 2D con hipótesis de Euler-Bernoulli: secciones planas perpendiculares al eje neutro deformado. Dos nodos rígidamente conectados; transmite axial + cortante + momento flector.

### Cinemática
- Interpolación lineal del desplazamiento axial, Hermite cúbica del desplazamiento transverso.
- Pequeños desplazamientos y rotaciones (régimen geométricamente lineal).
- Configuración inicial fija: `L₀, c, s, T` se calculan una vez y no se actualizan.

### Formulación
Matriz de transformación global→local $\mathbf T$ ($6\times 6$) con cosenos directores del eje. Matriz local analítica:
```
K_local = [[ EA/L,       0,       0, -EA/L,       0,       0 ],
           [    0, 12EI/L³,  6EI/L²,     0,-12EI/L³,  6EI/L²],
           [    0,  6EI/L²,   4EI/L,     0, -6EI/L²,   2EI/L],
           [-EA/L,       0,       0,  EA/L,       0,       0 ],
           [    0,-12EI/L³, -6EI/L²,     0, 12EI/L³, -6EI/L²],
           [    0,  6EI/L²,   2EI/L,     0, -6EI/L²,   4EI/L]]
K_global = Tᵀ · K_local · T
F_int    = Tᵀ · F_int_local    (componente axial con σ·A del material)
```

### Constitutiva: dos caminos ([ADR 0021](adr/0021-secciones-de-marco-y-seccion-por-fibras.md))
- **`material` + `A`, `I`**: la forma cerrada de arriba. Sólo materiales elásticos lineales (`IS_LINEAR_ELASTIC = True`: `Elastic1D`); un material inelástico se rechaza al construir con un mensaje que remite a la sección por fibras.
- **`section` + `n_ip`** (3 por defecto, ≥ 2): elemento en desplazamientos que integra la sección ([`FiberSection`](#fibersection--sección-por-fibras-de-los-marcos-euler-bernoulli)) en `n_ip` puntos de Gauss-Legendre: `K_local = Σ w_g L B_gᵀ k_s B_g`, `F_local = Σ w_g L B_gᵀ s_g` (pesos sobre `(0, 1)`), con `e_g = [ε₀, κ_z(x_g)]` de la interpolación de Hermite. Plasticidad y daño distribuidos fibra a fibra, con cualquier material 1D. Con fibras elásticas y `n_ip ≥ 2` reproduce la forma cerrada exactamente.

### Cargas distribuidas
- `compute_body_load(b)` distribuye `q = A · b` (carga por unidad de longitud; con sección, `A = Σ A_i`) con la fórmula consistente Hermite cúbica: axial mitad-mitad por nodo, transversal `q·L/2` en fuerza y `±q·L²/12` en momento (signo positivo en nodo i, negativo en j). Transformación local↔global vía la misma `T` del elemento. El peso propio usa `ρA` (con sección, `Σ ρ_i A_i`). Acepta también un campo `b(x)` (ADR 0022), integrado con Gauss de 4 puntos, proyectado a ejes locales y repartido con las funciones de la rigidez (axial lineal, flexión de Hermite); lo comparte `Frame2DEulerCorot`, en la geometría de referencia.

### Masa
**Sin inercia rotatoria** de la sección (Euler-Bernoulli la desprecia por hipótesis): sólo depende de `ρA` (`ρ·A`; con sección, `Σ ρ_i A_i`), no de `I`.
```
Consistente:  axial  ρAL/6 · [[2,1],[1,2]]                         en (u₁, u₂)
              flexión ρAL/420 · [[ 156,  22L,   54, −13L],
                                 [ 22L,  4L²,  13L, −3L²],
                                 [  54,  13L,  156, −22L],
                                 [−13L, −3L², −22L,  4L²]]           en (v₁, θ₁, v₂, θ₂)
Concentrada (HRZ): ρAL/2 en ux y uy, ρAL³/78 en rz, por nodo (diagonal también en globales)
M_global = Tᵀ · M_local · T
```
La consistente reproduce exactamente la energía cinética de la traslación y del giro rígidos. Hasta el 2026-09-29 sumaba la inercia rotatoria `ρIL/6·[[2,1],[1,2]]` en los giros y la concentrada usaba `ρIL/2` (cinemática de Timoshenko; cambio aprobado por el usuario, spec §13).

### Régimen de validez
- Vigas esbeltas (`L/h ≳ 10`); peraltadas → `Frame2DTimoshenko`.
- Pequeños desplazamientos, pequeñas rotaciones.
- Con sección, la curvatura es lineal y `ε₀` constante en el elemento: una rótula plástica se reparte sobre el elemento y la carga de colapso converge por arriba, en primer orden del tamaño del elemento (hacen falta varios elementos por miembro cerca de las rótulas; ver `FiberSection`).

### Independencia del diseño
Vive en el paquete `solidum/elements/frame/` junto a `Frame2DTimoshenko` y `Frame2DEulerCorot`, sin herencia entre ellas. La construcción de longitud, cosenos directores y matriz de transformación 6×6 se delega a `build_geometry_2d` en `solidum/elements/frame/_shared.py`, compartida con `Frame2DTimoshenko` (la versión corotacional reconstruye T desde `alpha0` por su lógica propia).

### Validación
- Tests: [tests/test_frame.py](../tests/test_frame.py) · `TestFrame2DEulerAcceptance` (3 tests de aceptación + registro, incluye flecha analítica del voladizo $PL^3/(3EI)$). Camino con sección y guarda: [tests/validation/test_fiber_section_validation.py](../tests/validation/test_fiber_section_validation.py) (reproducción elástica, M–κ, interacción N–M, colapso del voladizo y de la viga biempotrada) y [tests/test_fiber_section.py](../tests/test_fiber_section.py). Masa: [tests/test_frame_mass.py](../tests/test_frame_mass.py) (matrices frente a las fórmulas, energía cinética de movimientos rígidos, frecuencias como cotas superiores de Euler-Bernoulli; también `Frame2DEulerCorot` y `Frame2DTimoshenko`). [tests/validation/test_mms_frames.py](../tests/validation/test_mms_frames.py) (soluciones manufacturadas, ADR 0022) y [tests/test_line_elements.py](../tests/test_line_elements.py) (campo interior y carga como campo): exactitud nodal con campos polinómicos y, con campos suaves, órdenes 2 (`u`), 4 (`v`), 3 (`θ`) en L² y 1 (`ε`), 2 (`κ`) en energía.
- Archivo fuente: [solidum/elements/frame/euler.py](../solidum/elements/frame/euler.py) · clase `Frame2DEuler`; constitutiva común de los marcos en [solidum/elements/frame/_section.py](../solidum/elements/frame/_section.py) (`FrameSectionMixin`).
- Spec: [docs/specs/Frame2DEuler.md](specs/Frame2DEuler.md).
- Referencias: Bathe cap. 5; Cook §2.7.

---

## Frame2DTimoshenko — marco/viga 2D Timoshenko

Viga 2D con deformación por cortante transversal explícita. Dos nodos rígidamente conectados; transmite axial + cortante + momento flector. Apropiado para vigas peraltadas o cortas (`L/h ≲ 10`).

### Cinemática
- Secciones planas, **no** perpendiculares al eje neutro deformado (rotación independiente de la pendiente de la elástica).
- Distorsión angular $\gamma = dv/ds - \theta$ tratada como campo independiente.
- Configuración inicial fija (régimen geométricamente lineal).

### Formulación
Factor de corrección contra shear locking:
```
Φ = 12 · E · I / (G · A_s · L²),      G = E / [2(1 + ν)]
```
Matriz local con coeficientes ajustados:
```
a = 12·EI / [L³(1+Φ)],   b = 6·EI / [L²(1+Φ)]
c = (4+Φ)·EI / [L(1+Φ)], d = (2-Φ)·EI / [L(1+Φ)]

K_local = [[ EA/L,  0,  0, -EA/L,  0,  0],
           [    0,  a,  b,     0, -a,  b],
           [    0,  b,  c,     0, -b,  d],
           [-EA/L,  0,  0,  EA/L,  0,  0],
           [    0, -a, -b,     0,  a, -b],
           [    0,  b,  d,     0, -b,  c]]
```
Para `Φ → 0` (viga esbelta) se recupera la matriz Euler-Bernoulli.

### Parámetros
- `A`, `I`, `As` (área efectiva de cortante).
- `nu` (opcional): se toma de `material.nu` si está disponible; en su defecto, del parámetro del elemento con default 0.3 y aviso por consola.

### Cargas distribuidas
- `compute_body_load(b)` con `b` constante usa la misma fórmula que `Frame2DEuler` (`qL/2`, `±qL²/12`), que es también la de sus propias funciones de forma. Un campo `b(x)` (ADR 0022) se reparte con las funciones de interdependencia del elemento (Friedman y Kosmatka 1993), que dependen de `Φ` y dan exactamente su rigidez (**decisión del usuario**, 2026-10-27): conservan la exactitud nodal, que con Hermite se perdería (error nodal de 12 % con 2 elementos en la prueba).

### Masa
**Con inercia rotatoria** de la sección (el giro es independiente de la pendiente): la consistente de `Frame2DEuler` más `ρIL/6·[[2,1],[1,2]]` en `(rz_i, rz_j)`; la concentrada, `ρAL/2` traslacional y `ρIL/2` rotacional por nodo. Se conserva hasta la etapa 2 de las fibras (ADR 0021).

### Régimen de validez
- Vigas gruesas/peraltadas (`L/h ≲ 10`); para esbeltas → `Frame2DEuler` (más simple y sin shear locking).
- Pequeños desplazamientos, pequeñas rotaciones.
- **Sólo material elástico lineal** (`IS_LINEAR_ELASTIC = True`, [ADR 0021](adr/0021-secciones-de-marco-y-seccion-por-fibras.md)): un material inelástico se rechaza al construir. La sección por fibras con cortante es la etapa 2 del ADR 0021, pendiente; para plasticidad distribuida, los marcos Euler-Bernoulli con `section`.

### Independencia del diseño
Vive en el paquete `solidum/elements/frame/`, sin herencia con las otras vigas 2D. Comparte `build_geometry_2d` con `Frame2DEuler` en `solidum/elements/frame/_shared.py` — la construcción de la matriz de transformación 6×6 ya no se duplica.

### Validación
- Tests: [tests/test_frame.py](../tests/test_frame.py) · `TestFrame2DTimoshenkoAcceptance` (convergencia a Euler en viga esbelta, axial puro, simetría); [tests/validation/test_mms_frames.py](../tests/validation/test_mms_frames.py) (soluciones manufacturadas, ADR 0022) y [tests/test_line_elements.py](../tests/test_line_elements.py) (campo interior y carga como campo): exactitud nodal y órdenes `u` 2, `θ` 3, `v` 2 en L² y `ε` 1, `κ` 2, `γ` 1 en energía. La `v` da orden 2 y no 4 porque al refinar `Φ ∝ 1/h²` crece y el elemento aproxima `v''` con `θ'`, que difieren en `γ'`; con `Φ ≪ 1` da 4.
- Archivo fuente: [solidum/elements/frame/timoshenko.py](../solidum/elements/frame/timoshenko.py) · clase `Frame2DTimoshenko`.
- Spec: [docs/specs/Frame2DTimoshenko.md](specs/Frame2DTimoshenko.md).
- Referencias: Reddy cap. 5; Bathe §5.4.

---

## Frame2DEulerCorot — viga 2D Euler-Bernoulli corotacional

Viga 2D esbelta Euler-Bernoulli en formulación **corotacional** (Updated Lagrangian). Grandes desplazamientos y grandes rotaciones rígidas del elemento; deformaciones axiales pequeñas y rotaciones nodales deformacionales moderadas.

### Cinemática corotacional
- Rotación rígida $\alpha_e$ del eje separada de las rotaciones deformacionales de las secciones $\bar\theta_1, \bar\theta_2$.
- DOFs deformacionales locales: $[u_l = l - L_0, \bar\theta_1, \bar\theta_2]$.
- Todo en configuración corriente: $c, s, l, \alpha$ se recalculan por evaluación.

### Formulación
```
Rigidez local (3×3) en DOFs deformacionales:
  K_ll = diag-block([EA/L₀], [[4EI/L₀, 2EI/L₀], [2EI/L₀, 4EI/L₀]])

Matriz B (3×6) en configuración corriente acopla DOFs locales y globales.

Rigidez tangente:
  K_T = B ᵀ · K_ll · B + K_σ
  K_σ = (N/l)·z·zᵀ − ((M₁+M₂)/l²)·(r·zᵀ + z·rᵀ)

con r = [−c,−s,0,c,s,0], z = [−s,c,0,s,−c,0].
```

### Constitutiva: dos caminos ([ADR 0021](adr/0021-secciones-de-marco-y-seccion-por-fibras.md))
- **`material` + `A`, `I`**: `K_ll` y fuerzas básicas `[N, M₁, M₂]` en forma cerrada. Sólo materiales elásticos lineales; un material inelástico se rechaza al construir.
- **`section` + `n_ip`**: la sección ([`FiberSection`](#fibersection--sección-por-fibras-de-los-marcos-euler-bernoulli)) se integra en el sistema básico corrotado, con `ε₀ = Δl/L₀` y `κ_z(x) = [(6x/L₀ − 4)·θ̄₁ + (6x/L₀ − 2)·θ̄₂]/L₀`; `[N, M₁, M₂]` y `K_ll` integrados entran en la misma cinemática corrotacional, `K_σ` incluida. Verificado a 1e-10 contra la forma cerrada con giros de sólido rígido de hasta 150° y en el arco de Bathe-Bolourchi.

### Cargas distribuidas
- `compute_body_load(b)` evalúa la integral consistente en la configuración de referencia (misma fórmula Hermite cúbica que `Frame2DEuler`). Para grandes rotaciones con cargas conservadoras (gravedad) la diferencia frente a la integración sobre la geometría corriente es de segundo orden y se asume aceptable.

### Masa
La de `Frame2DEuler` en la configuración de referencia (`L₀`, `α₀`): sin inercia rotatoria, consistente axial + hermítica y concentrada HRZ (`ρAL₀/2`, `ρAL₀³/78`).

### Régimen de validez
- `|ε_axial| ≲ 10⁻²`.
- Rotaciones rígidas del elemento ilimitadas entre commits (hasta $|\alpha_e| < \pi$ por paso).
- Rotaciones deformacionales de las secciones moderadas (`|θ̄| ≲ 30°`).
- Rotaciones continuas > π requerirían tracking de vueltas (fuera de alcance).

### Dominios que abre
Pandeo por flexión de columnas esbeltas, post-pandeo, snap-through de arcos, brazos flexibles, cables con rigidez a flexión. Problemas que la viga lineal `Frame2DEuler` no puede atacar.

### Independencia del diseño
Vive en el paquete `solidum/elements/frame/` junto a las otras vigas 2D, **sin herencia**: la cinemática corotacional se implementa íntegra dentro de la clase (reconstruye `T` desde `alpha0` en lugar de usar `build_geometry_2d` compartido). Sí comparte con `Frame2DEuler` y `Frame2DTimoshenko` los helpers libres de `_shared.py` para carga de cuerpo (`_frame2d_consistent_body_load`), masa (`_frame2d_consistent_mass_local`) y traducción a `ElementForces` (`_frame2d_forces_from_local`).

### Validación
- Tests: [tests/test_frame.py](../tests/test_frame.py) · `TestFrame2DEulerCorotAcceptance` (4 criterios físicos + **chequeo por diferencias finitas de $\mathbf K_T$ contra $\mathbf F_{\text{int}}$** + registro). Camino con sección: caso 8 de [tests/validation/test_fiber_section_validation.py](../tests/validation/test_fiber_section_validation.py) y tangente con plasticidad y giro grande en [tests/test_fiber_section.py](../tests/test_fiber_section.py).
- Archivo fuente: [solidum/elements/frame/euler_corot.py](../solidum/elements/frame/euler_corot.py) · clase `Frame2DEulerCorot`.
- Spec: [docs/specs/Frame2DEulerCorot.md](specs/Frame2DEulerCorot.md).
- Referencias: Crisfield §7.3; Belytschko §4.11; Wriggers cap. 4.

---

## Frame3D — marco/viga 3D Euler-Bernoulli

Viga 3D esbelta con 6 DOFs por nodo (`ux, uy, uz, rx, ry, rz`). Transmite axial + cortante en dos planos + flexión en dos planos + torsión. Régimen geométricamente lineal.

### Cinemática
- Secciones planas perpendiculares al eje neutro deformado (Euler-Bernoulli).
- Torsión de Saint-Venant pura (sin alabeo).
- Flexiones en ejes principales desacopladas.
- Configuración inicial fija (no hay variante corotacional 3D por ahora).

### Ejes locales y orientación de la sección
El eje $\hat{\mathbf x}$ local va del nodo 1 al nodo 2. Los ejes $\hat{\mathbf y}, \hat{\mathbf z}$ de la sección se definen proyectando un **vector de referencia** (`ref_vector`) sobre el plano perpendicular al eje. Default: `[0, 0, 1]` (eje z global); fallback a `[1, 0, 0]` con advertencia si la barra es casi vertical.

### Formulación
Matriz de transformación $\mathbf T$ 12×12 en bloques de $\boldsymbol{\lambda}$ (3×3). Matriz local 12×12 desacoplada:
```
Axial      (2×2) : EA/L
Torsión    (2×2) : GJ/L       con G = E/[2(1+ν)]
Flexión xy (4×4) : 12EIz/L³, 6EIz/L², 4EIz/L, 2EIz/L
Flexión xz (4×4) : 12EIy/L³, 6EIy/L², 4EIy/L, 2EIy/L  (signos invertidos)

K_global = Tᵀ K_local T
```

### Constitutiva: dos caminos ([ADR 0021](adr/0021-secciones-de-marco-y-seccion-por-fibras.md))
- **`material` + `A`, `Iy`, `Iz`, `J`** (+ `nu`): la forma cerrada de arriba. Sólo materiales elásticos lineales; un material inelástico se rechaza al construir.
- **`section` + `n_ip`**: la sección ([`FiberSection`](#fibersection--sección-por-fibras-de-los-marcos-euler-bernoulli)) se integra en `n_ip` puntos de Gauss-Legendre con `e = [ε₀, κ_y, κ_z]`, `κ_y = −w''` (`w' = −θ_y` por la regla de la mano derecha); la torsión es elástica y desacoplada, `T = GJ·θₓ'` con el `GJ` de la sección, obligatorio. Flexión biaxial y acoplamiento `N`–`My`–`Mz` salen de las fibras.

### Parámetros
- Camino con material: `A`, `Iy`, `Iz` (área y momentos de inercia respecto a ejes locales y, z), `J` (constante torsional de Saint-Venant) y `nu` (opcional, del material si lo expone, sino del elemento con default 0.3).
- Camino con sección: `section` (id del bloque `sections`, con `GJ`) y `n_ip` (default 3, ≥ 2).
- `ref_vector` (opcional, default `[0, 0, 1]`), en los dos caminos: fija también la orientación de los ejes `y`, `z` en que se declaran las fibras.

### Cargas distribuidas
- `compute_body_load(b)` proyecta `q = A · b` (con sección, `A = Σ A_i`; el peso propio usa `Σ ρ_i A_i`) sobre los ejes locales y reparte con la fórmula Hermite cúbica en ambos planos de flexión: `q · L / 2` en fuerzas, `±q · L² / 12` en momentos (con signos `+` en nodo i y `−` en nodo j para `Mz`, y signos opuestos para `My` por la regla de la mano derecha). No genera torsión (carga uniforme sin excentricidad respecto al centro de cortadura). Útil para peso propio: `b = (0, 0, -ρ·g)`. Acepta también un campo `b(x)` (ADR 0022), integrado con Gauss de 4 puntos, proyectado a ejes locales y repartido con las funciones de la rigidez.

### Régimen de validez
- Vigas esbeltas (`L/h ≳ 10`).
- Pequeños desplazamientos, pequeñas rotaciones.
- Sin alabeo (secciones macizas o cerradas).
- Para grandes rotaciones en 3D: pendiente `Frame3DCorot`.

### Masa
Bloques desacoplados en ejes locales. La flexión **no lleva inercia rotatoria** (Euler-Bernoulli); la torsión sí, con el momento polar geométrico `J_p = I_y + I_z` (no la `J` de Saint-Venant). Con sección, `ρA = Σ ρ_i A_i` y `ρJ_p = ρI_y + ρI_z`.
```
Consistente:  axial      ρAL/6  · [[2,1],[1,2]]            en (u₁, u₂)
              torsión    ρJ_pL/6 · [[2,1],[1,2]]           en (θx₁, θx₂)
              flexión xy ρAL/420 · H                       en (v₁, θz₁, v₂, θz₂)   (H de Frame2DEuler)
              flexión xz ρAL/420 · S·H·S, S = diag(1,−1,1,−1)  en (w₁, θy₁, w₂, θy₂)
Concentrada:  ρAL/2 en ux, uy, uz; ρJ_pL/2 en rx; ρAL³/78 (HRZ) en ry y rz, por nodo
```
En el plano `xz`, por `w' = −θ_y`, los términos de acoplamiento traslación-giro tienen el signo opuesto al del plano `xy`, como en la rigidez. Hasta el 2026-09-29 la flexión sumaba la inercia rotatoria `ρI_yL/6`, `ρI_zL/6` (concentrada `ρI_yL/2`, `ρI_zL/2`); la torsión no cambió.

### Masa lumped: limitación en orientación oblicua
La masa concentrada es estrictamente diagonal en ejes locales. Tras la rotación `T^T·M·T` a globales, el bloque traslacional 3×3 por nodo permanece diagonal porque `m_t·I₃` es invariante bajo SO(3), pero el bloque rotacional 3×3 queda **lleno** porque `diag(ρJ_pL/2, ρAL³/78, ρAL³/78)` no es escalar (los dos valores sólo coincidirían con `J_p/A = L²/39`, imposible en una barra esbelta). `M_global` resulta entonces **bloque-diagonal por nodo** (no estrictamente diagonal). Es la limitación estándar del lumping en frames 3D (Cook-Malkus-Plesha §11.4); aceptable para Newmark/HHT pero `CentralDifferenceSolver` rechaza con `ValueError` y orienta al usuario hacia Newmark o hacia un eje del elemento alineado con un eje global.

### Independencia del diseño
Archivo propio. No hereda de `Frame2DEuler`, `Frame2DTimoshenko` ni de los trusses 3D. Comparte con los marcos planos la constitutiva genérica de `solidum/elements/frame/_section.py` (ADR 0021) y los bloques de masa de la flexión de `solidum/elements/frame/_shared.py` (`hermite_consistent_mass`, `hrz_rotational_mass`).

### Validación
- Tests: [tests/test_frame3d.py](../tests/test_frame3d.py) · `TestFrame3DAcceptance` (5 criterios físicos + validación de `ref_vector` + registro). Camino con sección: [tests/validation/test_fiber_section_validation.py](../tests/validation/test_fiber_section_validation.py) (reproducción elástica en elemento oblicuo, M–κ en los dos ejes, interacción N–M, sección circular a 45°) y [tests/test_fiber_section.py](../tests/test_fiber_section.py) (tangente con torsión frente a diferencias finitas, torsión desacoplada, `GJ` desde el YAML). Masa: [tests/test_frame_mass.py](../tests/test_frame_mass.py) · `TestFrame3D` y energía cinética del giro rígido oblicuo. [tests/validation/test_mms_frames.py](../tests/validation/test_mms_frames.py) (soluciones manufacturadas, ADR 0022) y [tests/test_line_elements.py](../tests/test_line_elements.py) (campo interior y carga como campo): exactitud nodal y órdenes `u` 2, `v` y `w` 4, `θy` y `θz` 3 en L² y `ε` 1, `κy` y `κz` 2 en energía; torsión exacta (lineal, sin torsor distribuido).
- Archivo fuente: [solidum/elements/frame3d.py](../solidum/elements/frame3d.py) · clase `Frame3D`.
- Spec: [docs/specs/Frame3D.md](specs/Frame3D.md).
- Referencias: Przemieniecki Tabla 11.3; Cook §2.8; Bathe cap. 5.

---

# Secciones de marco (ADR 0021)

Familia propia, **no** de elementos: una sección es la ley constitutiva de un marco a nivel de sección transversal. Recibe las deformaciones generalizadas del eje en un punto de Gauss, `e = [ε₀, κ_z]` (2D) o `[ε₀, κ_y, κ_z]` (3D), y devuelve las fuerzas internas `s = [N, M_z]` o `[N, M_y, M_z]` y su tangente `k_s = ∂s/∂e`. Es a un marco lo que un material es a un sólido, con otro contrato. Registro `SectionRegistry`, sección YAML `sections`, base abstracta `Section` ([solidum/core/section.py](../solidum/core/section.py)); las specs declaran `kind: section` y el manual de referencia las reúne en el capítulo «Secciones de marco». Se declara una vez y la comparten muchos elementos; **no guarda estado**: la historia de cada punto de la sección en cada punto de Gauss vive en el elemento, con la semántica trial/commit de siempre.

La consumen `Frame2DEuler`, `Frame2DEulerCorot` y `Frame3D` con su parámetro `section`. `Frame2DTimoshenko` no la admite todavía (etapa 2 del ADR 0021).

## FiberSection — sección por fibras de los marcos Euler-Bernoulli

- **Propósito**: plasticidad y daño **distribuidos en la sección**: cada fibra es un punto material uniaxial con su propio material 1D del catálogo y su propia historia, y la fluencia o el daño avanzan fibra a fibra desde las fibras extremas hacia el eje neutro. Secciones mixtas (concreto y acero) en una misma sección.
- **Cinemática** (Reglas.md §5): `ε_i = ε₀ − y_i·κ_z` (2D), `ε_i = ε₀ − y_i·κ_z + z_i·κ_y` (3D). `M_z > 0` tracciona `y < 0`; `M_y > 0` tracciona `z > 0`. Coordenadas `(y, z)` en los ejes locales del elemento, medidas **desde el eje del elemento** (la línea de nodos), no desde el centroide: una sección excéntrica acopla `N` y `M`.
- **Fuerzas internas y tangente**: `s = Σ σ_i A_i w_i`, `k_s = Σ E_t,i A_i w_i w_iᵀ` con `w_i = [1, −y_i]` o `[1, z_i, −y_i]` (regla del punto medio sobre las fibras). `k_s` es exacta respecto de esa aproximación y simétrica para cualquier `E_t,i`, también negativa.
- **Materiales de fibra**: cualquiera con `STRAIN_DIM = 1` (`Elastic1D`, `Elastoplastic1D`, `IsotropicDamage1D`, `CableMaterial1D`); un material 2D o 3D se rechaza al construir. Las fibras unilaterales (`CableMaterial1D`: tirantes, tendones) se admiten mezcladas con fibras bilaterales, pero una sección hecha **sólo** de fibras unilaterales se rechaza al construir, porque perdería toda la rigidez al invertirse la deformación (decisión del usuario, 2026-09-30).
- **Discretización** (primitivas con la API de OpenSees): `RectangularPatch` (rejilla `ny × nz`, fibra en el centro de cada celda; `n` capas integran `EI = E·b·h³/12·(1 − 1/n²)`), `CircularPatch` (corona maciza o hueca en `n_rad × n_circ` sectores, fibra en el centroide del sector con su área exacta; ángulos desde `+y` hacia `+z`, primer sector en 0), `BarLayer` (`n` barras equiespaciadas de `start` a `end` inclusive), `Fiber` (fibra suelta).
- **Barras dentro de un parche** (spec §3, decisión del usuario 2026-09-30): por defecto el parche cubre también el sitio de las barras y el área cuenta dos veces, `N_b = (σ_s + σ_c)·A_b`, como en OpenSees. Con `displaces: <id del material del parche>` en una `layer` o en una fibra suelta, la sección añade en cada barra una **fibra de compensación** de área `−A_b` con el material desplazado, con su propia ley e historia: el concreto queda con su área neta `A_c − ΣA_b` en rigidez, fuerzas internas, masa y área bruta, también en régimen inelástico. `displaces` debe ser el material de alguna fibra declarada y distinto del de la barra.
- **Torsión** (3D): elástica y desacoplada, `T = GJ·θₓ'` con `GJ` declarado en la sección; obligatorio sólo si la usa un `Frame3D`. No se degrada cuando las fibras fluyen.
- **Masa y peso propio**: `ρA = Σ ρ_i A_i`, `ρI_z = Σ ρ_i y_i² A_i`, `ρI_y = Σ ρ_i z_i² A_i`, con las fórmulas de masa consistente y concentrada de los marcos elásticos. Sin inercia rotatoria de flexión (Euler-Bernoulli), la masa sólo usa `ρA`; `ρI_y + ρI_z` entra en la inercia torsional de `Frame3D`. Una fibra sin `density` da el error agregado de siempre.
- **Elemento**: en desplazamientos, Gauss-Legendre con `n_ip` puntos (3 por defecto, mínimo 2; con 2 se reproduce exactamente el marco elástico en forma cerrada).
- **YAML**:
  ```yaml
  sections:
    - id: 1
      type: FiberSection
      GJ: 1.0e6                  # sólo si la usa un Frame3D
      patches:
        - {shape: rectangle, material: 1, y: [-0.25, 0.25], z: [-0.15, 0.15], ny: 50, nz: 1}
        - {shape: layer, material: 2, start: [-0.2, -0.1], end: [-0.2, 0.1], n: 3, area: 3.1e-4, displaces: 1}
      fibers:
        - {y: 0.1, z: 0.0, area: 1.0e-4, material: 2}   # sin displaces: se suma al concreto
  elements:
    - {id: 1, type: Frame2DEuler, nodes: [1, 2], section: 1, n_ip: 3}
  ```
- **Limitaciones declaradas** (spec §7-§8):
  - Curvatura lineal y `ε₀` constante en el elemento: una rótula plástica se reparte sobre el elemento, y la carga de colapso converge **por arriba y en primer orden del tamaño del elemento** (medido: voladizo +7.1 % con 4 elementos y +0.9 % con 32; biempotrada +35 % con 4 y +3.5 % con 32). Hacen falta varios elementos por miembro cerca de las rótulas.
  - Sin deformación por cortante (etapa 2, `Frame2DTimoshenko`) y torsión no degradada.
  - **Ablandamiento sin regularizar**: con fibras en ablandamiento (`IsotropicDamage1D`) el daño se localiza en uno o dos puntos de Gauss y la respuesta posterior al pico depende de la malla y de `n_ip`; deuda #29 de [STATUS.md](STATUS.md) (regularización genérica).
  - Rendimiento: evaluación agrupada por material con un bucle escalar sobre las fibras; los marcos no van por el camino por lotes del ADR 0014.
- **Validación**: los ocho casos del contrato en [tests/validation/test_fiber_section_validation.py](../tests/validation/test_fiber_section_validation.py) — reproducción elástica a 1e-10 en los tres marcos; M–κ de la sección rectangular elastoplástica frente a Neal (error 1.7e-5 `M_p` con 200 capas, cota `(5/3)/n²`); interacción `M → M_p[1 − (N/N_p)²]`; colapso del voladizo (`P_c = M_p/L`) y de la biempotrada (`P_c = 8M_p/L`) con mallas de 4 a 32 elementos, decreciente y dentro de la cota de análisis de límite del modelo discreto; sección circular a 45° idéntica a la uniaxial; signos de Reglas.md §5; corrotacional elástico a 1e-10 con giros grandes. Pruebas unitarias en [tests/test_fiber_section.py](../tests/test_fiber_section.py) (tangentes frente a diferencias finitas con daño en ablandamiento y plasticidad, YAML, masa, VTK; `displaces` frente a la suma a mano fibra a fibra sin doble conteo en carga, descarga y recarga, y bit a bit sin él).
- **Spec**: [docs/specs/FiberSection.md](specs/FiberSection.md). **ADR**: [0021](adr/0021-secciones-de-marco-y-seccion-por-fibras.md).
- **Archivo**: [solidum/sections/fiber.py](../solidum/sections/fiber.py); constitutiva de los marcos en [solidum/elements/frame/_section.py](../solidum/elements/frame/_section.py).
- **Referencias**: Spacone, Filippou y Taucer (1996); Bathe (2014) cap. 6; Neal (1977).

---

# Elementos sólidos 2D

Continuo plano isoparamétrico, lineal y cuadrático, con convención Voigt 2D del proyecto (`Reglas.md §5`) y `STRAIN_DIM = 3`.

## Quad4 — cuadrilátero bilineal 2D

- **Propósito**: continuo 2D isoparamétrico; problema mecánico plano.
- **DOFs por nodo**: `['ux', 'uy']` · 4 nodos (antihorario) · `STRAIN_DIM = 3`.
- **Cinemática**: matriz `B(ξ, η)` calculada por mapeo isoparamétrico estándar; deformación Voigt `[ε_xx, ε_yy, γ_xy]`.
- **Integración**: por defecto Gauss 2×2 (4 puntos). Configurable vía `quadrature` desde `QuadratureRegistry`. **Aviso**: integración reducida 1×1 → riesgo de hourglassing.
- **Parámetros**: `thickness` (espesor para estado plano), `quadrature` (opcional).
- **Cargas distribuidas**: `compute_body_load(b)` integra $\int \mathbf N^\top \mathbf b\, dV$ con la regla 2×2 de la masa (también con rigidez 1×1); `compute_edge_traction(edge, t̄)` integra sobre la geometría real del borde con Gauss de 3 puntos. Las dos aceptan una constante o un campo (`b(x)`, `t(x, n)` con `n` la normal exterior; una presión es `−p·n`; ADR 0022). Tracción en globales. Bordes 0..3 según la conectividad.
- **Verificación por soluciones manufacturadas** ([ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)): orden 2 en L² y 1 en energía en un cuadrado distorsionado y en una corona, con deformación plana, esfuerzo plano y ortótropo girado ([`test_mms_solid_2d.py`](../tests/validation/test_mms_solid_2d.py)).
- **Salida por Gauss**: `compute_gauss_state(U)` devuelve σ, ε y coordenadas (naturales y globales) en cada punto de Gauss. Habilita el suavizado nodal del exporter VTK (`Sigma_*_nodal`).
- **Implementación**: kernels `_compute_kinematics` (interno del Quad4) y `compute_integrands` (compartido con Tri3) con `@njit` (Numba) — JIT en primera llamada. Viven en `solidum/elements/solid_2d/_shared.py`; `compute_integrands` es API pública de cinemática para elementos de usuario (ADR 0020, P6) y se importa desde `solidum.elements.solid_2d`.
- **Limitaciones**: bloqueo volumétrico con materiales casi-incompresibles (ν → 0.5); en ese régimen usar formulación mixta (no implementada).
- **Archivo**: [solidum/elements/solid_2d/quad4.py](../solidum/elements/solid_2d/quad4.py)

---

## Tri3 — triángulo lineal 2D (CST)

- **Propósito**: triángulo de deformación constante; útil para transiciones de malla.
- **DOFs por nodo**: `['ux', 'uy']` · 3 nodos · `STRAIN_DIM = 3`.
- **Cinemática**: matriz `B` constante (deformación uniforme dentro del elemento).
- **Integración**: 1 punto central, peso 0.5 (área triángulo en coordenadas naturales).
- **Parámetros**: `thickness`.
- **Cargas distribuidas**: `compute_body_load(b)` integra con la regla `tri_3` (1/3 a cada nodo con b uniforme, exacta también con b lineal); `compute_edge_traction(edge, t̄)` integra sobre la geometría real del borde con Gauss de 3 puntos. Las dos aceptan una constante o un campo (`b(x)`, `t(x, n)` con `n` la normal exterior; una presión es `−p·n`; ADR 0022). Tracción en globales. Bordes 0..2.
- **Verificación por soluciones manufacturadas** ([ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)): orden 2 en L² y 1 en energía en un cuadrado distorsionado y en una corona, con deformación plana, esfuerzo plano y ortótropo girado ([`test_mms_solid_2d.py`](../tests/validation/test_mms_solid_2d.py)).
- **Salida por Gauss**: `compute_gauss_state(U)` devuelve el único σ, ε y centroide del elemento (mismo formato que Quad4).
- **Limitaciones**: shear locking severo; convergencia lenta. **Preferir `Quad4`** salvo en transiciones donde Quad4 no encaja geométricamente.
- **Implementación**: kernels `compute_kinematics_tri3` y `compute_integrands` con `@njit` en `solidum/elements/solid_2d/_shared.py`. Son API pública de cinemática para elementos de usuario (ADR 0020, P6): se importan desde `solidum.elements.solid_2d`, no desde `_shared`, que es interno.
- **Archivo**: [solidum/elements/solid_2d/tri3.py](../solidum/elements/solid_2d/tri3.py)

---

## Quad8 — cuadrilátero serendípito 2D de orden 2

- **Propósito**: continuo 2D cuadrático sin shear locking severo en flexión; reproduce campos cuadráticos exactamente.
- **DOFs por nodo**: `['ux', 'uy']` · 8 nodos (4 vértices antihorarios + 4 medios de borde) · `STRAIN_DIM = 3`.
- **Funciones de forma**: serendípitas (sin término ξ²η²).
- **Integración**: Gauss 3×3 (9 puntos) por defecto. Reducida 2×2 disponible vía `quadrature` (con riesgo de modos espurios).
- **Cargas**: body load con la regla 3×3 de la masa; `compute_edge_traction(edge, t̄)` integra sobre la geometría real del borde con Gauss de 3 puntos. Las dos aceptan una constante o un campo (`b(x)`, `t(x, n)` con `n` la normal exterior; una presión es `−p·n`; ADR 0022). Tracción en globales. Con tracción uniforme sobre un borde recto con el nodo medio centrado reparte 1/6, 4/6, 1/6; con el nodo descentrado o el borde curvo, lo que da la geometría (hasta el 2026-10-27 se aplicaba siempre el 1-4-1 sobre la cuerda, deuda #13).
- **Verificación por soluciones manufacturadas** ([ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)): orden 3 en L² y 2 en energía, también con la regla 2×2, en un cuadrado distorsionado y en una corona, con deformación plana, esfuerzo plano y ortótropo girado ([`test_mms_solid_2d.py`](../tests/validation/test_mms_solid_2d.py)).
- **Salida por Gauss**: `compute_gauss_state(U)` con 9 puntos por defecto.
- **Spec**: [docs/specs/Quad8.md](specs/Quad8.md).
- **Archivo**: [solidum/elements/solid_2d/quad8.py](../solidum/elements/solid_2d/quad8.py) (subclase de la base interna `_HigherOrderSolid2D` definida en `_shared.py`, compartida con Quad9 y Tri6).

---

## Quad9 — cuadrilátero Lagrangiano 2D de orden 2

- **Propósito**: continuo 2D cuadrático con espacio polinómico completo $Q_2$; añade un noveno nodo central interior al Quad8.
- **DOFs por nodo**: `['ux', 'uy']` · 9 nodos · `STRAIN_DIM = 3`.
- **Funciones de forma**: producto tensorial Lagrange 1D-1D.
- **Integración**: Gauss 3×3.
- **Cargas y salida por Gauss**: idénticas a Quad8 (el nodo 8 es interior y no participa en bordes).
- **Verificación por soluciones manufacturadas** ([ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)): orden 3 en L² y 2 en energía en un cuadrado distorsionado y en una corona, con deformación plana, esfuerzo plano y ortótropo girado ([`test_mms_solid_2d.py`](../tests/validation/test_mms_solid_2d.py)).
- **Spec**: [docs/specs/Quad9.md](specs/Quad9.md).
- **Archivo**: [solidum/elements/solid_2d/quad9.py](../solidum/elements/solid_2d/quad9.py) (subclase de la base interna `_HigherOrderSolid2D`, compartida con Quad8 y Tri6).

---

## Tri6 — triángulo 2D cuadrático completo P₂

- **Propósito**: triángulo isoparamétrico cuadrático que cura el shear locking del Tri3; reproduce campos cuadráticos exactamente.
- **DOFs por nodo**: `['ux', 'uy']` · 6 nodos (3 vértices + 3 medios de borde) · `STRAIN_DIM = 3`.
- **Integración**: 3 puntos en los puntos medios (cuadratura `tri_3`).
- **Cargas**: body load con la regla `tri_6` de la masa; `compute_edge_traction(edge, t̄)` integra sobre la geometría real del borde con Gauss de 3 puntos. Las dos aceptan una constante o un campo (`b(x)`, `t(x, n)` con `n` la normal exterior; una presión es `−p·n`; ADR 0022). Tracción en globales.
- **Verificación por soluciones manufacturadas** ([ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)): orden 3 en L² y 2 en energía en un cuadrado distorsionado y en una corona, con deformación plana, esfuerzo plano y ortótropo girado ([`test_mms_solid_2d.py`](../tests/validation/test_mms_solid_2d.py)).
- **Spec**: [docs/specs/Tri6.md](specs/Tri6.md).
- **Archivo**: [solidum/elements/solid_2d/tri6.py](../solidum/elements/solid_2d/tri6.py) (subclase de la base interna `_HigherOrderSolid2D` en `_shared.py`, compartida con Quad8 y Quad9; declara `_MASS_QUADRATURE = "tri_6"` para integrar exactamente la masa consistente, que la cuadratura del elemento subintegraría).

---

# Elementos sólidos 3D (ADR 0012, Etapa 7)

Sólidos tridimensionales con convención Voigt 6D del proyecto (`Reglas.md §5`):
``[ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_xz]`` con ``γ_ij = 2·ε_ij``. Esta familia
**no expone `internal_forces`** — la primitiva natural de salida en sólidos
es ``compute_gauss_state(U)``, que devuelve ``{stress, strain, points_*}``
por punto de integración (ADR 0012: cierre del contrato `internal_forces`
por dominio explícito).

## Hex8 — hexaedro trilineal 3D

- **Propósito**: sólido 3D isoparamétrico de primer orden, espejo natural de Quad4.
- **DOFs por nodo**: `['ux', 'uy', 'uz']` · 8 nodos (orden VTK_HEXAHEDRON) · `STRAIN_DIM = 6` · `N_INTEGRATION_POINTS = 8` (default Gauss 2×2×2).
- **Cinemática**: matriz `B(ξ, η, ζ)` 6×24 por mapeo isoparamétrico estándar; deformación Voigt 3D.
- **Integración**: por defecto Gauss 2×2×2 (8 puntos). Configurable vía `quadrature` (`hex_3x3x3` para no-lineales severos, `hex_1x1x1` reducido con riesgo de hourglass).
- **Caras (ADR 0012)**: 6 caras numeradas con normal saliente — 0 (−ζ), 1 (+ζ), 2 (−η), 3 (+ξ), 4 (+η), 5 (−ξ). Ver `Hex8.FACE_NODES`.
- **Cargas distribuidas**: `compute_body_load(b)` integra `∫ Nᵀb dV` con la regla 2×2×2 de la masa (también con rigidez 1×1×1); `compute_face_traction(face, t̄)` integra sobre la cara bilineal real con Gauss 2×2. Las dos aceptan una constante o un campo (`b(x)`, `t(x, n)` con `n` la normal exterior de la cara; una presión es `−p·n`; [ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)); `t̄` en globales.
- **Verificación por soluciones manufacturadas** ([ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)): orden 2 en L² y 1 en energía en un cubo distorsionado y en un sector de cilindro hueco ([`test_mms_solid_3d.py`](../tests/validation/test_mms_solid_3d.py)).
- **Salida por Gauss**: `compute_gauss_state(U)` devuelve `{points_natural, points_global, strain (n_g, 6), stress (n_g, 6)}`. Sin `internal_forces` (ADR 0012).
- **Implementación**: kernels `_compute_kinematics_hex8`, `_det_jacobian_hex8`, `_shape_functions_hex8` con `@njit` en `solidum/elements/solid_3d/_shared.py`. Mass lumping vía `lump_hrz` con `n_translational_dirs=3` y `_expand_scalar_mass_3d`.
- **Limitaciones declaradas**:
  - **Locking volumétrico** con ν → 0.5 — sin mitigación (política idéntica al Quad4 2D). Blindado por `tests/test_volumetric_locking_3d.py`.
  - **Hourglass** con integración reducida `hex_1x1x1`: 12 modos espurios; sin estabilización Flanagan-Belytschko.
  - **Shear locking** con malla coarse 1 capa en sección: documentado en `tests/validation/test_macneal_beam_3d.py`.
- **Spec**: [docs/specs/Hex8.md](specs/Hex8.md).
- **Archivo**: [solidum/elements/solid_3d/hex8.py](../solidum/elements/solid_3d/hex8.py).

---

## Hex20 — hexaedro serendípito 3D de orden 2 (20 nodos)

- **Propósito**: sólido 3D isoparamétrico de orden cuadrático con interpolación serendípita; análogo 3D natural del `Quad8`. Reproduce campos cuadráticos completos en 3D y mitiga drásticamente el shear locking del `Hex8` en problemas de flexión y geometrías curvas.
- **DOFs por nodo**: `['ux', 'uy', 'uz']` · 20 nodos (orden VTK_QUADRATIC_HEXAHEDRON: 8 vértices + 12 medios de arista, sin nodos de cara ni centroide) · `STRAIN_DIM = 6` · `N_INTEGRATION_POINTS = 27` (default Gauss 3×3×3).
- **Cinemática**: matriz `B(ξ, η, ζ)` 6×60 sobre Voigt 6D del proyecto (ADR 0012). Funciones de forma serendípitas: vértices con multiplicador `(ξ_i ξ + η_i η + ζ_i ζ - 2)` que anula la función en todos los demás nodos; medios `(1 - α²)` con `α` el eje del cual son punto medio.
- **Integración**: por defecto Gauss 3×3×3 (27 puntos, exacta para K con Jacobiano constante y para masa consistente cuadrática). Configurable vía `quadrature` (`hex_2x2x2` reducida con 6 modos de hourglass espurios por elemento aislado — sin estabilización implementada).
- **Caras (ADR 0012)**: 6 caras numeradas con normal saliente, **8 nodos por cara** (4 vértices + 4 medios). Numeración paritaria con `Hex8` en los vértices; cada cara añade los 4 medios en el mismo orden cíclico (medio entre vértice k y k+1). Ver `Hex20.FACE_NODES`.
- **Cargas distribuidas**: `compute_body_load(b)` integra `∫ Nᵀb dV` con la regla 3×3×3 de la masa (reparto **no uniforme** entre vértices y medios serendípitos, suma global `b·V_e` exacta). `compute_face_traction(face, t̄)` integra sobre la cara serendípita Quad8 real con Gauss 3×3: con tracción uniforme sobre cara plana, cada vértice recibe `-A·t̄/12` y cada medio `4·A·t̄/12` (fenómeno serendípito conocido, Cook-Malkus-Plesha-Witt §6.5). Las dos aceptan una constante o un campo (`b(x)`, `t(x, n)` con `n` la normal exterior de la cara; una presión es `−p·n`; [ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)); `t̄` en globales.
- **Verificación por soluciones manufacturadas** ([ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)): orden 3 en L² y 2 en energía en un cubo distorsionado y en un sector de cilindro hueco ([`test_mms_solid_3d.py`](../tests/validation/test_mms_solid_3d.py)), también con 2×2×2 (que, con lados curvos, no pasa la prueba de la parcela exactamente; sin efecto en el orden).
- **Salida por Gauss**: `compute_gauss_state(U)` devuelve `{points_natural, points_global, strain (n_g, 6), stress (n_g, 6)}`. Sin `internal_forces` (ADR 0012).
- **Masa**: consistente con cuadratura `hex_3x3x3` **fija** (independiente de la cuadratura elegida para K, para que la masa siempre quede exacta). Lumped por HRZ canónico — para Hex20, row-sum produciría masas negativas en vértices serendípitos (Bathe FEP §9.2.4); HRZ es la única opción razonable.
- **Implementación**: funciones de forma y derivadas en `_N_hex20`/`_dN_hex20` (numpy puro, no `@njit` por la complejidad de la rama por tipo de nodo) en `solidum/elements/solid_3d/_shared.py`. Kinematics genérico de orden superior 3D en `_kinematics_higher_order_3d` (también `_shared.py`), reutilizable por Hex27 y Tet10 en sub-fases siguientes. Cara serendípita integrada con `_N_quad8`/`_dN_quad8` importados del paquete 2D.
- **Limitaciones declaradas**:
  - **Locking volumétrico** con ν → 0.5 **atenuado** respecto al `Hex8` pero aún presente — sin mitigación implementada (política idéntica a `Quad8`/`Hex8`). Blindado por `tests/test_volumetric_locking_3d.py::TestHex20VolumetricLocking` (ratio u(0.4999)/u(0.3) ≈ 0.80 vs < 0.6 en `Hex8`).
  - **Hourglass** con integración reducida `hex_2x2x2`: 6 modos espurios por elemento aislado; en mallas ensambladas con BC razonable los modos no propagan, pero un elemento aislado o capa pobre los mostraría. Sin estabilización.
  - **Shear locking** **drásticamente mitigado** respecto al `Hex8` en problemas de flexión: cuantificado en `tests/validation/test_macneal_beam_3d.py` (Hex20 6×1×1 alcanza 97% de u_EB, vs < 55% de Hex8 12×1×1).
- **Validación externa**: NAFEMS LE10 thick plate pressure ([`tests/validation/test_nafems_le10.py`](../tests/validation/test_nafems_le10.py), 6×6×2 → σ_yy(D) ≈ −5.38 MPa canónico dentro de banda 10%). **Lamé thick cylinder 3D** ([`tests/validation/test_lame_cylinder_3d.py`](../tests/validation/test_lame_cylinder_3d.py), 4×4×1 → error L²-rel < 4% en σ y < 2% en u_r contra solución cerrada de Timoshenko-Goodier §28; convergencia h monótona del error L²(σ_θθ) verificada). Es la primera demostración cuantitativa del proyecto de **capacidad isoparamétrica curva** — los mid-edges quedan automáticamente sobre la superficie cilíndrica por la no-linealidad cos/sin del mapeo angular.
- **Spec**: [docs/specs/Hex20.md](specs/Hex20.md).
- **Archivo**: [solidum/elements/solid_3d/hex20.py](../solidum/elements/solid_3d/hex20.py).

---

## Hex27 — hexaedro Lagrangiano 3D triquadrático (27 nodos)

- **Propósito**: sólido 3D isoparamétrico Lagrangiano completo de orden cuadrático; análogo 3D del `Quad9`. Reproduce **todos** los polinomios triquadráticos ``ξ^a η^b ζ^c`` con ``a, b, c ∈ {0, 1, 2}``, incluyendo los términos puramente triquadráticos (``ξ²η²ζ²`` y combinaciones) que faltan en el `Hex20` serendípito. Se prefiere sobre `Hex20` cuando la geometría tiene curvatura severa y se busca convergencia óptima en problemas donde el contenido espectral cubre el espacio completo; en flexión simple con geometría rectilínea `Hex27` y `Hex20` dan resultados prácticamente idénticos a un coste mayor para el primero (Bathe FEP §5.3.2).
- **DOFs por nodo**: `['ux', 'uy', 'uz']` · 27 nodos (orden VTK_TRIQUADRATIC_HEXAHEDRON: 0-7 vértices, 8-19 medios de arista (paritarios con Hex20), 20-25 centros de cara en orden ``(-x, +x, -y, +y, -z, +z)``, 26 centro de cuerpo) · `STRAIN_DIM = 6` · `N_INTEGRATION_POINTS = 27` (default Gauss 3×3×3).
- **Cinemática**: matriz `B(ξ, η, ζ)` 6×81 sobre Voigt 6D del proyecto (ADR 0012). Funciones de forma como producto tensorial de Lagrange cuadrático 1D: ``N_n = L_{i_n}(ξ)·L_{j_n}(η)·L_{k_n}(ζ)`` con ``i_n, j_n, k_n ∈ {-1, 0, +1}``.
- **Integración**: por defecto Gauss 3×3×3 (27 puntos, exacta para K y masa consistente sobre Jacobiano constante). Reducida `hex_2x2x2` disponible pero **introduce 27 modos de hourglass espurios por elemento aislado** — la combinación más problemática del catálogo 3D. Recomendación operativa estricta: usar 3×3×3.
- **Caras (ADR 0012)**: 6 caras numeradas con normal saliente, **9 nodos por cara** (4 vértices + 4 medios + 1 centro de cara). Numeración paritaria con `Hex8`/`Hex20` en los vértices y medios; el centro de cara correspondiente se añade al final (índice 20-25 según la cara). Las funciones de forma 2D de cara son las del `Quad9` Lagrangiano (`_N_quad9`/`_dN_quad9` del paquete 2D).
- **Cargas distribuidas**: en la base `_SolidLoads3D`, común a los cinco sólidos 3D. `compute_body_load(b)` integra `∫ Nᵀb dV` con la regla 3×3×3 de la masa; `compute_face_traction(face, t̄)` integra sobre la cara Quad9 real con Gauss 3×3. Las dos aceptan una constante o un campo (`b(x)`, `t(x, n)` con `n` la normal exterior de la cara; una presión es `−p·n`; [ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)); `t̄` en globales.
- **Verificación por soluciones manufacturadas** ([ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)): orden 3 en L² y 2 en energía en un cubo distorsionado y en un sector de cilindro hueco ([`test_mms_solid_3d.py`](../tests/validation/test_mms_solid_3d.py)).
- **Salida por Gauss**: `compute_gauss_state(U)` con 27 puntos. Sin `internal_forces` (ADR 0012).
- **Masa**: consistente con cuadratura `hex_3x3x3` fija (independiente de la cuadratura de K). Lumped HRZ canónico — row-sum produciría masas negativas en nodos interiores (Bathe FEP §9.2.4).
- **Implementación**: funciones de forma y derivadas en `_N_hex27`/`_dN_hex27` (numpy puro, vía productos tensoriales de los polinomios Lagrange 1D `_L_lagrange_quad`/`_dL_lagrange_quad`). Subclase de la base `_HigherOrderSolid3D` introducida con la entrada del `Hex27` (regla de los dos casos reales aplicada). El cuerpo de `hex27.py` queda como declaración de atributos.
- **Limitaciones declaradas**:
  - **Coste computacional**: 81 DOFs/elemento vs 60 del `Hex20` (35% más). Para flexión simple `Hex20` da resultados equivalentes a menor coste.
  - **Locking volumétrico** con ν → 0.5 comparable al `Hex20` (ratio ≈ 0.80 vs < 0.6 del `Hex8`). Sin mitigación implementada.
  - **Hourglass** con integración reducida `hex_2x2x2`: 27 modos espurios por elemento aislado (peor del catálogo 3D); en mallas estructuradas la mayoría no propaga tras ensamblar.
- **Validación externa**: NAFEMS LE10 thick plate pressure ([`tests/validation/test_nafems_le10.py`](../tests/validation/test_nafems_le10.py), 5×5×2 → σ_yy(D) ≈ −5.38 MPa canónico dentro de banda 10%). **Lamé thick cylinder 3D** ([`tests/validation/test_lame_cylinder_3d.py`](../tests/validation/test_lame_cylinder_3d.py), 4×4×1 → error L²-rel < 4% en σ y < 2% en u_r contra Timoshenko-Goodier §28; convergencia h monótona). Mid-edges automáticos sobre superficie cilíndrica por la no-linealidad del mapeo angular.
- **Spec**: [docs/specs/Hex27.md](specs/Hex27.md).
- **Archivo**: [solidum/elements/solid_3d/hex27.py](../solidum/elements/solid_3d/hex27.py).

---

## Tet10 — tetraedro cuadrático 3D (10 nodos)

- **Propósito**: sólido 3D isoparamétrico cuadrático sobre simplex tetraédrico. Análogo 3D del `Tri6` 2D. Mitiga drásticamente el shear locking y el locking volumétrico del `Tet4` (CST 3D). Adecuado para mallas no estructuradas y geometrías complejas donde el `Hex20`/`Hex27` requeriría mapeo estructurado.
- **DOFs por nodo**: `['ux', 'uy', 'uz']` · 10 nodos (orden VTK_QUADRATIC_TETRA: 0-3 vértices idénticos al `Tet4`, 4-9 medios de arista en orden `(0-1, 1-2, 2-0, 0-3, 1-3, 2-3)`) · `STRAIN_DIM = 6` · `N_INTEGRATION_POINTS = 4` (default Stroud `tet_4`).
- **Cinemática**: matriz `B(ξ, η, ζ)` 6×30 sobre Voigt 6D del proyecto (ADR 0012). Funciones de forma en coordenadas baricéntricas `L_i`: vértices `N_i = L_i(2L_i - 1)`; medios `N_ij = 4·L_i·L_j`. Reproduce todos los polinomios cuadráticos completos en `(ξ, η, ζ)`.
- **Integración**: por defecto Stroud `tet_4` (4 puntos, orden 2 — exacta para K con Jacobiano constante, pues B es lineal en barycentric). Alternativa `tet_15` (Keast 15 puntos, orden 5) para geometrías distorsionadas. **La masa consistente usa `tet_15` fijo** (independiente de la cuadratura de K) para integrar exactamente el producto cuadrático×cuadrático y garantizar correctitud en análisis modal/transitorio.
- **Caras (ADR 0012)**: 4 caras triangulares con normal saliente, paritarias con `Tet4` en los vértices. Cada cara añade los 3 medios de arista correspondientes en orden Tri6 (vértices antihorarios, medios entre 0-1, 1-2, 2-0). Cara i opuesta al vértice i. Las funciones de forma 2D de cara son las del `Tri6` (`_N_tri6`/`_dN_tri6` del paquete 2D).
- **Cargas distribuidas**: `compute_body_load(b)` integra `∫ Nᵀb dV` con la regla `tet_15` de la masa; reparto no uniforme entre vértices y medios, suma global `b·V_e` exacta. `compute_face_traction(face, t̄)` integra sobre la cara Tri6 real con `tri_6`. Las dos aceptan una constante o un campo (`b(x)`, `t(x, n)` con `n` la normal exterior de la cara; una presión es `−p·n`; [ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)); `t̄` en globales.
- **Verificación por soluciones manufacturadas** ([ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)): orden 3 en L² y 2 en energía en un cubo distorsionado y en un sector de cilindro hueco ([`test_mms_solid_3d.py`](../tests/validation/test_mms_solid_3d.py)). Con `tet_4` (por omisión) y lados curvos la prueba de la parcela no es exacta (error de consistencia ~h^3.3, sin efecto en el orden); con `tet_15` sí.
- **Salida por Gauss**: `compute_gauss_state(U)` con 4 puntos por defecto.
- **Implementación**: funciones de forma y derivadas en `_N_tet10`/`_dN_tet10` (numpy puro, vía coordenadas baricéntricas) en `solidum/elements/solid_3d/_shared.py`. Subclase de la base `_HigherOrderSolid3D`. Las nuevas cuadraturas `tet_4` y `tet_15` viven en `solidum/math/integration.py`.
- **Limitaciones declaradas**:
  - **Locking volumétrico** con ν → 0.5 atenuado respecto al `Tet4` pero presente; sin mitigación implementada.
  - **Distorsión severa**: para Tet10 con mid-edges curvos, el Jacobiano varía espacialmente; el usuario debería seleccionar `tet_15` vía el parámetro `quadrature`.
  - **Superficie curva con descomposición ingenua hex→5tets**: no converge. La cara del tet que toca una superficie curva tiene 3 mid-edges; con descomposición genérica de cada hex en 5 tets, sólo 1 de los 3 mid-edges está sobre una arista del grid paramétrico (curva), los otros 2 corresponden a aristas diagonales del hex que se vuelven aristas del tet con mid-edges rectos. La representación isoparamétrica se pierde y el error σ_rr **crece con refinamiento h** (ver `tests/validation/test_lame_cylinder_3d.py` — tests Tet10 con `@pytest.mark.skip` y motivo). Para validar Tet10 sobre superficie curva se requiere mesher tetraédrico nativo (gmsh API) o descomposición específica del dominio en tets cuyas aristas estén todas sobre el grid paramétrico. Deuda técnica #8 en STATUS. La capacidad del Tet10 sobre geometría plana está validada en `test_cube_lame_3d.py` (cubo Lamé exacto a precisión máquina), así que NO es fallo del elemento.
- **Validación externa**: cubo Lamé 3D tracción uniaxial sobre malla 5-Tet (exacto a precisión máquina, `test_cube_lame_3d.py`). Superficie curva diferida — ver limitación arriba.
- **Spec**: [docs/specs/Tet10.md](specs/Tet10.md).
- **Archivo**: [solidum/elements/solid_3d/tet10.py](../solidum/elements/solid_3d/tet10.py).

---

## Tet4 — tetraedro lineal 3D (CST 3D)

- **Propósito**: sólido 3D isoparamétrico de primer orden, espejo natural de Tri3. Útil para mallas no estructuradas y transiciones.
- **DOFs por nodo**: `['ux', 'uy', 'uz']` · 4 nodos (orden VTK_TETRA, volumen positivo) · `STRAIN_DIM = 6` · `N_INTEGRATION_POINTS = 1`.
- **Cinemática**: `B` constante 6×12 (deformación uniforme dentro del elemento — CST 3D). Reproduce campos lineales exactamente.
- **Integración**: 1 punto baricéntrico con peso 1/6 (exacto por linealidad de B).
- **Caras (ADR 0012)**: 4 caras triangulares numeradas con normal saliente; cara `i` opuesta al nodo `i`. Ver `Tet4.FACE_NODES`.
- **Cargas distribuidas**: `compute_body_load(b)` integra con la regla `tet_4` (`b·V_e/4` a cada nodo con b uniforme, exacta también con b lineal); `compute_face_traction(face, t̄)` integra con `tri_3` (`A_cara·t̄/3` a cada nodo de la cara con t̄ uniforme, cero al opuesto). Las dos aceptan una constante o un campo (`b(x)`, `t(x, n)` con `n` la normal exterior de la cara; una presión es `−p·n`; [ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)); `t̄` en globales.
- **Verificación por soluciones manufacturadas** ([ADR 0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md)): orden 2 en L² y 1 en energía en un cubo distorsionado y en un sector de cilindro hueco ([`test_mms_solid_3d.py`](../tests/validation/test_mms_solid_3d.py)); converge al orden asintótico desde abajo y despacio, por eso sus niveles son n = 4, 8, 16.
- **Salida por Gauss**: `compute_gauss_state(U)` con 1 punto (centroide); σ y ε constantes sobre el elemento.
- **Implementación**: kernel `_compute_kinematics_tet4` con `@njit` en `_shared.py`. Masa consistente analítica `M_ij = ρ·V_e·(1+δ_ij)/20`; lumped HRZ canónico (= row-sum por simetría).
- **Limitaciones declaradas**:
  - **Shear locking severo** en flexión — peor que Hex8 por la pobreza del espacio lineal. Recomendación: usar Hex8 en mallas hexaédricas; Tet4 para transiciones de malla no estructurada o cuando geometría compleja impide hexaedros.
  - **Locking volumétrico** con ν → 0.5 — aún peor que en Hex8.
- **Spec**: [docs/specs/Tet4.md](specs/Tet4.md).
- **Archivo**: [solidum/elements/solid_3d/tet4.py](../solidum/elements/solid_3d/tet4.py).

---

# Elementos térmicos (Etapa 8)

Familia de **conducción de calor**: un DOF escalar `T` por nodo, matriz de conductividad `K_e = ∫ Bᵀ k B dΩ` en vez de rigidez, y capacidad calorífica `C_e = ∫ ρc Nᵀ N dΩ` en vez de masa. La ecuación semidiscreta `C·Ṫ + K·T = F` es de **primer orden** en el tiempo — por eso el transitorio no usa Newmark sino un θ-method propio; el estacionario `K·T = F` lo resuelve el `LinearSolver` existente sin modificación.

Comparten los kernels de forma y jacobiano de sus gemelos mecánicos: la `B` térmica es literalmente el gradiente `∂N/∂x`, la misma materia prima que el mecánico reordena en la matriz de Voigt. Consumen materiales de `ThermalMaterialRegistry` (ver [catálogo de materiales](catalogo_materiales.md)); un material mecánico pasado por error se rechaza al construir con `TypeError` explícito.

**Base compartida `_ThermalSolid`** ([solidum/elements/thermal/_shared.py](../solidum/elements/thermal/_shared.py)): centraliza validación del material, bucles de Gauss, capacidad en ambos modos, fuente volumétrica y post-proceso. Las subclases sólo declaran geometría.

**Modo nulo**: `K_e` es **semidefinida positiva** — el campo de temperatura uniforme no produce gradiente ni flujo. Es el análogo térmico de los modos de sólido rígido: el **estacionario** `K·T = F` sólo es resoluble con al menos un Dirichlet de temperatura, y sin ninguno el `LinearSolver` lo rechaza nombrando el modo, igual que un modelo mecánico sin apoyos. El **transitorio** sí admite el cuerpo aislado: `C + θΔt·K` es definida positiva por la capacidad (ver `ThetaMethodSolver` en el [catálogo de solvers](catalogo_solvers.md)).

## Quad4Thermal — cuadrilátero bilineal de conducción 2D

- **Propósito**: sólido térmico 2D de primer orden; hermano del `Quad4` mecánico en geometría, cuadratura y numeración de bordes.
- **DOFs por nodo**: `['T']` · 4 nodos antihorarios · `FLUX_DIM = 2` · `N_INTEGRATION_POINTS = 4` (default Gauss 2×2).
- **Cinemática**: `B(ξ,η)` de 2×4 — el gradiente `∇T = B·T_e`, **sin notación Voigt**. El gradiente resulta bilineal por elemento.
- **Parámetros**: `thickness` (espesor de la rebanada plana [m], default 1.0 que reproduce el "por unidad de profundidad" de la literatura térmica), `quadrature` (default `"2x2"`).
- **Bordes**: `EDGE_NODES = ((0,1),(1,2),(2,3),(3,0))`, paritaria con el `Quad4` mecánico.
- **Cargas**: `compute_body_source(Q)` integra `∫ Q Nᵀ t dΩ` con la regla de la capacidad (suma exacta `Q·A_e·t`, invariante ante distorsión); `compute_edge_flux(edge, q̄)` integra `−∫ q̄ Nᵀ t ds` con Gauss de 3 puntos (con `q̄` constante, `−q̄·L·t/2` a cada nodo del borde). Las dos aceptan una constante o un campo: `Q(x)` y `q̄(x, n)`, con `n` la normal exterior del borde, así que un flujo de Fourier conocido es `q̄ = q·n` (ADR 0022). **Convención: `q̄ > 0` es flujo SALIENTE** del dominio (enfriamiento), coherente con la normal exterior y con `q = -k·∇T`; el signo negativo del vector viene de la forma débil, donde el término de frontera aparece como `−∫ w q̄ dΓ`. Un borde sin condición declarada queda **adiabático** (`q̄ = 0`), el default natural de Neumann homogéneo.
- **Capacidad**: `compute_capacity_matrix(lumping)` con **`"lumped"` por DEFAULT** — al revés que en dinámica estructural. Razón física: la capacidad consistente produce oscilaciones espurias ante un frente térmico abrupto, con temperaturas que pueden salirse del rango de los datos, violando el **principio del máximo** de la ecuación de difusión. Ambas conservan la capacidad total `ρc·A_e·t`.
- **Salida por Gauss**: `compute_gauss_state(T)` devuelve `{points_natural, points_global, grad_T (n_g,2), flux (n_g,2)}`. Sin `internal_forces` (cierre por dominio del ADR 0012).
- **Sin estado interno**: la conducción de Fourier es lineal y sin memoria; no se crea `ElementState`.
- **Limitaciones declaradas**:
  - **Hourglass** con cuadratura reducida `"1x1"`: rango 2 frente a los 3 debidos, un modo espurio de temperatura. Sin estabilización; usar el default 2×2.
  - **Sin locking de ningún tipo**: el problema escalar no tiene análogo de la incompresibilidad ni del bloqueo por cortante, así que **no hereda ninguna** de las limitaciones del `Quad4` mecánico.
- **Validación**: patch test de campo lineal (exacto en todos los Gauss), modo nulo y rango, capacidad conservada en ambos modos, cargas invariantes ante distorsión, y **pared plana end-to-end** contra el perfil lineal analítico con error 1.1e-13. **Cilindro hueco** (perfil logarítmico, Carslaw-Jaeger §7.2): error nodal 4.4e-4 relativo a `|T_b − T_a|` con 4 elementos por dirección, orden 2. **Soluciones manufacturadas** (ADR 0022) con conductividad anisótropa de tensor lleno: orden 2 en L² y 1 en energía en el estacionario y en el transitorio (Crank-Nicolson con `Δt = h/2`, capacidad concentrada y consistente), y el orden del esquema θ en el tiempo.
- **Spec**: [docs/specs/Quad4Thermal.md](specs/Quad4Thermal.md).
- **Archivo**: [solidum/elements/thermal/quad4_thermal.py](../solidum/elements/thermal/quad4_thermal.py).

## Hex8Thermal — hexaedro trilineal de conducción 3D

- **Propósito**: sólido térmico 3D de primer orden; hermano del `Hex8` mecánico en geometría, cuadratura y numeración de caras.
- **DOFs por nodo**: `['T']` · 8 nodos en orden VTK_HEXAHEDRON · `FLUX_DIM = 3` · `N_INTEGRATION_POINTS = 8` (default Gauss 2×2×2).
- **Cinemática**: `B(ξ,η,ζ)` de 3×8 — el gradiente `∇T`, sin Voigt. Matrices elementales 8×8.
- **Parámetros**: `quadrature` (default `"hex_2x2x2"`). **Sin `thickness`**: el volumen sale de la geometría, igual que en los sólidos 3D mecánicos. Es la diferencia visible más inmediata respecto al hermano 2D.
- **Caras**: `FACE_NODES` **paritaria con el `Hex8` mecánico** (ADR 0012) — 0(−ζ), 1(+ζ), 2(−η), 3(+ξ), 4(+η), 5(−ξ).
- **Cargas**: `compute_body_source(Q)` (suma exacta `Q·V_e`); `compute_face_flux(face, q̄)` integra `−∫ q̄ Nᵀ dΓ` con Gauss 2×2 sobre la geometría real de la cara, alabeada o no (con `q̄` constante en una cara plana, `−q̄·A/4` a cada uno de los 4 nodos). Las dos aceptan un campo, `Q(x)` y `q̄(x, n)`, como en 2D (ADR 0022). Misma convención de signo que en 2D: **`q̄ > 0` es saliente**.
- **Modo nulo**: `rango(K_e) = 7` de 8 — un único autovalor nulo, la temperatura uniforme.
- **Limitaciones declaradas**:
  - **Hourglass** con `"hex_1x1x1"`: rango 3 frente a los 7 debidos ⇒ **4 modos espurios** de temperatura, frente al único del `Quad4Thermal` reducido. Sin estabilización; usar el default 2×2×2.
  - Sin locking de ningún tipo (problema escalar).
- **Validación**: patch test lineal 3D exacto (también distorsionado), modo nulo y rango, conteo de hourglass en la reducida, flujo verificado en las 6 caras, fuente invariante ante distorsión, y **cross-check 2D↔3D**: la misma pared plana resuelta con `Quad4Thermal` y con una capa de `Hex8Thermal` con caras `z` adiabáticas da campos idénticos nodo a nodo (error 9.9e-14) y ambos coinciden con el analítico. Es el análogo térmico del cross-check 3D↔2D `plane_strain` de A.bis. **Cilindro hueco 3D** con las caras planas adiabáticas: el mismo error nodal que el 2D. **Soluciones manufacturadas** (ADR 0022) con conductividad anisótropa 3×3: orden 2 en L² y 1 en energía en el cubo distorsionado y en el cilindro hueco, estacionario y transitorio, y el orden del esquema θ en el tiempo.
- **Spec**: [docs/specs/Hex8Thermal.md](specs/Hex8Thermal.md).
- **Archivo**: [solidum/elements/thermal/hex8_thermal.py](../solidum/elements/thermal/hex8_thermal.py).

---

# Elementos de interfaz de espesor nulo ([ADR 0043](adr/0043-elementos-de-interfaz-de-espesor-nulo.md))

Familia que une dos caras A y B de sólidos vecinos por pares de nodos y entrega a un **material de interfaz de superficie** ([ADR 0033](adr/0033-materiales-de-interfaz.md); [catálogo de materiales](catalogo_materiales.md)) el desplazamiento relativo en ejes locales. Usos: contacto con pares conocidos y desplazamientos pequeños (`ContactPenalty`) y grietas discretas con trayectoria conocida (`CohesiveDamageIsotropic`, `CohesiveDamageMixedMode`). No se declaran a mano: los crea el bloque YAML `interfaces` (`pair` entre dos grupos de contorno, `split` sobre un grupo interior cuyos nodos se duplican) o `solidum.mesh.pair_interfaces` / `split_interfaces`, con el tipo que corresponde a las caras.

**Admisión (Reglas §1)**: estándar. Zienkiewicz-Taylor-Fox vol. 2 §4.11.2 y cap. 8, Belytschko-Liu-Moran cap. 10, de Borst et al. §7.1 y §13.1 (p. 434, interfaz cuadrática); Abaqus COH2D4/COH3D6/COH3D8, ANSYS CONTA178/INTER202/INTER203, DIANA cap. 33 (CL12I), Code_Aster (PLAN_JOINT), OpenSees `zeroLength`. Evidencia: `informes/bibliotecario/busqueda_contacto_2026-11-26.md` y `busqueda_interfaz_cuadratica_2026-11-26.md` (fuera del repositorio).

**Contrato común** (base pública `InterfaceElement` en [solidum/elements/interface/_shared.py](../solidum/elements/interface/_shared.py), sobre `LocalJumpElement`, compartida con `BondSlipInterface`):

- `STRAIN_DIM = None` y `JUMP_DIM` (2 o 3): la clasificación por punto (`solidum.core.point_quantity`) los trata como salto de interfaz, no como sólido. DOFs `ux, uy` (2D) o `ux, uy, uz` (3D). Sin masa ni rigidez propias.
- Salto `g = g_0·e₁ + R·[−N ⊗ I | N ⊗ I]·u_e`, con `R` los ejes locales de la cara A en la referencia (`n, s` en 2D con `n` de A hacia B; `n, s1, s2` dextrógiros en 3D) y `g_0 = n·(x_B − x_A)` la holgura inicial (|g_0| ≤ 10⁻⁶·h → 0; interpenetración mayor, error; `g_0 ≠ 0` sólo con leyes `ACCEPTS_INITIAL_GAP`).
- `f_e = Σ w_g J_g e Bᵀ t`, `K_e = Σ w_g J_g e Bᵀ T B`; `e` el espesor de los sólidos vecinos en 2D (iguales a los dos lados), 1 en 3D. Simétrica si la ley lo es.
- Integración `nodal` (por omisión; pesos = área tributaria consistente `∫N_i J`, no acopla pares: contacto nodo a nodo, sin oscilación de la tracción, Schellekens y de Borst 1993) o `gauss`.
- Energía almacenada `E_e = Σ w_g J_g e ψ_g` de la ley (`stored_energy`, ADR 0043 §5): la historia la usa en lugar de `½u_e·f_e`.
- Salida: celda VTK propia, `Jump_<c>` / `Traction_<c>` y variables escalares de la ley por celda (media de los puntos; los códigos `STATE_CODES` no se promedian) y por punto; historia `var: jump | traction`, selector `interface: <nombre>`.
- Con una ley unilateral (`IS_UNILATERAL`), sólo análisis no lineales: los de rigidez fija lo rechazan (`ensure_no_unilateral_interfaces`).
- **Limitaciones**: desplazamientos y deslizamientos pequeños (pares, normal y ejes fijos); con holgura y fricción, un giro rígido `ω` da un deslizamiento espurio `−ω·g_0` de primer orden; con caras separadas, cara cuadrilátera muy alabeada (el par deja de estar sobre la normal); sin camino por lotes (18.7 µs por `BondSlipInterface`, medido en el plan); caras cuadráticas 3D sin elemento (sus pesos nodales consistentes en las esquinas son ≤ 0).
- **Estado**: implementado y verificado (`teorico-solidum`, 2026-11-26: sin errores de física; ley, medidas, `g_0`, `f_e`, `K_e` y energía frente a una referencia independiente ≤ 1.2e-15). **`Interface2D4` validado** (2026-11-27) con la escalera de la spec §7b: parcela, despegue, fricción y Hertz, con etapas y la viga SEN con la placa apoyada (sin fricción; con fricción, abierto). `Interface3D8` corrido en la fricción 3D con trayectoria en L; sigue `implemented` hasta confirmar su clasificación (COH3D8). `Interface2D6` e `Interface3D6`, sin validación.

## Interface2D4 — interfaz 2D lineal (4 nodos)

- Caras de 2 nodos: A = (1, 2), B = (3, 4), 4 frente a 1 y 3 frente a 2 (orden de COH2D4; celda VTK `quad`). Lados de `Quad4` y `Tri3`.
- Nodal: `ξ = ±1`, pesos `L/2`; Gauss: 2 puntos.
- Tests: [test_interface_elements.py](../tests/test_interface_elements.py) (parcela de contacto 2D con dos materiales, `g_0 = 0` y `g_0 > 0`, nodal y Gauss), [test_interface_generation.py](../tests/test_interface_generation.py), [test_interface_output.py](../tests/test_interface_output.py), [test_interface_energy.py](../tests/test_interface_energy.py).
- Spec: [docs/specs/Interface2D4.md](specs/Interface2D4.md) (formulación de la familia). Archivo: [solidum/elements/interface/interface_2d.py](../solidum/elements/interface/interface_2d.py).

## Interface2D6 — interfaz 2D cuadrática (6 nodos)

- Caras de 3 nodos, rectas o curvas, con el orden «esquinas primero» de ANSYS INTER203 y Code_Aster: A = (1, 2, 5), B = (3, 4, 6); celda VTK 30 (`quad6`, que meshio 5.3.5 no escribe por sí solo: `ensure_meshio_cells`). Lados de `Quad8`, `Quad9` y `Tri6`.
- Nodal: Simpson con el jacobiano del nodo, `e·w_i·J(ξ_i)` con `w = (1/3, 1/3, 4/3)` (en un lado recto, igual a `∫N_i J`; decisión del usuario del 2026-11-26); Gauss: 3 puntos. Cara degenerada (tangente invertida o peso nulo): error.
- Tests: [test_interface_2d6.py](../tests/test_interface_2d6.py) (parcela exacta a 1e-9 con `Quad8`, `Quad9` y `Tri6`, nodal y Gauss, desde el YAML y con `pair`); [test_interface_patch.py](../tests/test_interface_patch.py) (interfaz parabólica bajo presión hidrostática: error ∝ 1/K_n).
- Spec: [docs/specs/Interface2D6.md](specs/Interface2D6.md). Archivo: [solidum/elements/interface/interface_2d.py](../solidum/elements/interface/interface_2d.py).

## Interface3D6 / Interface3D8 — interfaces 3D lineales (6 y 8 nodos)

- `Interface3D6`: caras triangulares, A = (1, 2, 3), B = (4, 5, 6) (COH3D6, celda `wedge`); nodal en los vértices con `A/3` por nodo, Gauss de 3 puntos. Caras de `Tet4`.
- `Interface3D8`: caras cuadriláteras, A = (1…4), B = (5…8) (COH3D8, celda `hexahedron`); nodal en las esquinas con el vector de área tributaria consistente `∫N_i n J = (a_ξ × a_η)(ξ_i/3, η_i/3)` como normal y medida de cada nodo (en cara plana, el área `∫N_i J`, exacta en caras no paralelogramo, a diferencia de Newton–Cotes; en cara alabeada, la normal que equilibra a los sólidos: decisión del usuario del 2026-11-26), Gauss 2×2 con los ejes en cada punto. Caras de `Hex8`.
- Tests: [test_interface_patch.py](../tests/test_interface_patch.py) (parcela de contacto 3D con Hex8 y Tet4, nodal y Gauss, con y sin holgura; presión hidrostática a través de una cara alabeada de 7.2°), [test_interface_elements.py](../tests/test_interface_elements.py), [test_interface_generation.py](../tests/test_interface_generation.py).
- Specs: [docs/specs/Interface3D6.md](specs/Interface3D6.md), [docs/specs/Interface3D8.md](specs/Interface3D8.md). Archivo: [solidum/elements/interface/interface_3d.py](../solidum/elements/interface/interface_3d.py).

---

## Cómo añadir un elemento nuevo

1. **Spec primero** — el usuario crea `docs/specs/<Nombre>.md` a partir de `docs/specs/_template_element.md` (especificación física + formulación + contrato YAML). Sin spec, la IA no escribe código.
2. **Scaffolding** — `/solidum-new element <Nombre>` genera archivo en `solidum/elements/`, decorador `@ElementRegistry.register` y esqueleto de test.
3. **Implementación + validación** — la IA codifica contra la spec; los tests cubren los casos de `acceptance` declarados.
4. **Catálogo** — cuando la spec pasa a `status: validated`, se añade aquí una entrada breve siguiendo el formato de arriba (la spec sigue siendo la referencia detallada).

Un elemento **no estándar** (formulación de investigación que no es FEM clásico) no entra en el programa principal: va a un **módulo de usuario** ([ADR 0020](adr/0020-modulos-de-usuario.md), Reglas.md §4), con código en `solidum/user/<módulo>/` (scaffolding con `/solidum-new element <Nombre> --user <módulo>`), spec en `docs/user/<módulo>/specs/`, tests en `tests/user/<módulo>/` y entrada en una sección «Módulos de usuario — <módulo>» al final de este catálogo. Si guarda historia fuera de `ElementState`, es un elemento con estado propio: sobrescribe `commit_state` y `compute_global_stiffness` y no va por el camino por lotes (modelo: `CST_Embedded2D`).

---

**Nota 2026-09-22 (auditoría global).** En todos los sólidos el argumento `quadrature` acepta la clave del registro (`"2x2"`, `"hex_3x3x3"`, …) o una tupla `(points, weights)`; la regla se valida contra la familia del elemento (`resolve_quadrature`). La masa consistente y la capacidad térmica se integran siempre con la regla completa aunque `K` use integración reducida. La tolerancia del jacobiano es relativa y adimensional (`JACOBIAN_RTOL`). Los elementos estructurales 1D devuelven en `internal_forces` las fuerzas internas de extremo `F_int − f_eq` cuando hay carga distribuida (`solidum.run` pasa la carga nodal equivalente).

---

# Módulos de usuario — discontinuities

> **Módulo de usuario** ([ADR 0020](adr/0020-modulos-de-usuario.md)): formulación no estándar, fuera del programa principal, en [`solidum/user/discontinuities/`](../solidum/user/discontinuities/), como un elemento de usuario de FEAP. Formulación: [ADR 0010](adr/0010-discontinuidades-interiores-embebidas.md), Retama (2010). `import solidum` no la carga.
>
> **Carga**: en YAML, `user_modules: [discontinuities]` en el primer nivel (sin esa clave, `CST_Embedded2D` es un error que sugiere declararla, también si el módulo ya está cargado en la sesión: la lectura sólo ve los módulos que declara el archivo); en Python, `solidum.load_user_module("discontinuities")` o `from solidum.user.discontinuities import CST_Embedded2D`. `from solidum import CST_Embedded2D` ya no funciona.
>
> Specs en [`docs/user/discontinuities/specs/`](user/discontinuities/specs/), tests en [`tests/user/discontinuities/`](../tests/user/discontinuities/). Las leyes cohesivas que consume son materiales de interfaz del programa principal ([ADR 0033](adr/0033-materiales-de-interfaz.md)): [catálogo de materiales](catalogo_materiales.md), sección «Materiales de interfaz (ADR 0033)».

Subfamilia de elementos con **DOFs enriquecidos elementales** y **condensación estática local**: el ensamblador no ve los grados de libertad del salto. Cuando se cumple un criterio de activación (Rankine en fase 1), el elemento materializa una discontinuidad interna `Γ_d` y enriquece su cinemática con un salto `[[u]]` gobernado por un material cohesivo (material de interfaz de superficie del programa principal, `InterfaceMaterial`, ADR 0033; hasta el 2026-11-10 la familia `CohesiveMaterial` era propia del módulo). La activación se evalúa en el gancho de inicio de paso `Element.prepare_step(U_committed)`, que los solvers que avanzan por pasos invocan **una vez por paso**, antes del Newton (anti-chattering, ADR 0010 §5); es un contrato genérico del programa principal (ADR 0020, P5).

## CST_Embedded2D — triángulo CST con discontinuidad interior embebida (KOS)

- **Propósito**: introducir fractura computacional en aproximación discreta sobre el CST padre. Fiel a Retama (2010), Caps. 2, 5, 6 y 7: cinemática KOS, condensación estática local, longitud efectiva `l_d = (A_e/h)·cos(θ−α)`.
- **DOFs por nodo**: `['ux', 'uy']` · 3 nodos · `STRAIN_DIM = 3` · `N_INTEGRATION_POINTS = 1`.
- **DOFs enriquecidos (elementales, no globales)**: `[[u]] ∈ ℝ²` en frame local `(n, s)` de `Γ_d`. Se condensan dentro de `compute_element_state` y nunca llegan al ensamblador.
- **Estado intacto**: bit-exact con [Tri3](#tri3--triángulo-lineal-2d-cst) (mismo `B`, mismo material, misma cuadratura); la cinemática del CST es la pública del programa principal (`compute_kinematics_tri3` y `compute_integrands`, importadas de `solidum.elements.solid_2d`; ADR 0020, P6).
- **Estado agrietado**: Newton local sobre `[[u]]` hasta `R^{[[u]]} = 0`; después la condensación `K_cond = K_dd − K_du · K_{[[u]][[u]]}⁻¹ · K_du^T` se devuelve al ensamblador. El bulk descarga elásticamente conforme `[[u]]` crece (discrete approach); la disipación va al cohesivo en `Γ_d`. Tolerancias del Newton local: `LOCAL_JUMP_RTOL` y `LOCAL_JUMP_MAX_ITER` en el [`constants.py`](../solidum/user/discontinuities/constants.py) del módulo.
- **Activación**: criterio Rankine (`σ_I > σ_t0` del cohesivo) en el centroide del CST, con el campo convergido de cada paso antes de confirmarlo: si activa algún elemento, el paso se repite con las grietas nuevas, en cascada, hasta que no entra ninguno (2026-11-18, gancho P9, [ADR 0041](adr/0041-revision-del-paso-convergido.md); antes se evaluaba al inicio del paso siguiente y el paso que cruzaba σ_t0 se confirmaba intacto). **Irreversible**: una vez activada, la discontinuidad persiste aunque el siguiente paso descargue. **El nodo solitario lo dicta la trayectoria** (2026-11-10): un seguimiento de grieta compartido por la región (`crack_tracker`) decide qué elementos se agrietan y con qué partición, coherente entre vecinos, con la regla del vértice (`cos ψ > 0`, `l_d > 0`; un `cos ψ` de tamaño de redondeo, ≤ 1e-10, cuenta como cero, para que la trayectoria no dependa del procesador: decisión del usuario del 2026-11-28). `CrackTracking` (por omisión, uno por región conexa de elementos embebidos) decide el lado del nodo de la punta por la **prolongación recta** del último tramo de la grieta y la hace salir por el borde libre del dominio cuando puede y se dirige a él con más de ≈ 3° de inclinación (decisiones del usuario del 2026-11-19 y, la dirección y su umbral, del 2026-11-20; sustituye al seguimiento global `GlobalCrackTracking`, que resolvía un problema escalar auxiliar por grieta y se atascaba en mallas con lados casi paralelos a la grieta); `PrescribedCrackPath` toma una trayectoria dada (grieta prescrita, Van Vliet). `CrackTracking` admite `max_cracks` (sin límite por omisión; con 1, una sola grieta que sólo crece por sus puntas, como en la viga SEN de la tesis). **Limitación conocida** (spec §6): en mallas Delaunay con elementos obtusos, o con trayectorias claramente curvas, la grieta puede desviarse más de un elemento (rectas en campo uniforme: 10 de 280 mallas; arcos: 12 de 15 completas). **Validado** con la viga SEN (2026-11-20, carga como presión, `K_e` = 1e15, mallas de 10, 5 y 2.5 mm): picos 41.00 / 43.38 / 41.01 kN, diferencia máxima entre mallas 6.0 % cerca del pico y 1.2 % en la cola, energía disipada igual a la de la ley; con 2.5 mm la punta se detiene a 3.3 mm de la cara cargada (cola 1.5 % del pico; causa medida el 2026-11-21: junto a la cara el ligamento es una articulación comprimida con tracción vertical al lado, la grieta de Rankine gira paralela a la cara hasta la zona comprimida y el ligamento no es punta; limitación conocida, spec §6). Con la carga por una placa apoyada por contacto (2026-11-27), la punta llega a 0.7 mm de la cara sin fricción (0.8 mm con μ = 0.5) y la curva coincide con la de presión a 1.1 % del pico: la detención depende de cómo entra la carga (spec §6). En el ensayo de Schlangen (1993) la grieta llega casi vertical al borde de la placa, en modo I y sin aplastamiento descrito: la zona no exige falla en compresión, y el giro de los últimos ~4 mm no aparece en el ensayo (hipótesis en §6: dirección leída en un elemento más pequeño que el agregado; 2026-11-23). Specs [`CrackTracking`](user/discontinuities/specs/CrackTracking.md) y [`PrescribedCrackPath`](user/discontinuities/specs/PrescribedCrackPath.md); archivo [`crack_tracking.py`](../solidum/user/discontinuities/crack_tracking.py).
- **Materiales aceptados**: bulk **solo `Elastic2D`** en fase 1 (la discrete approach presupone bulk elástico, ADR 0010); cohesivo cualquier material de interfaz de superficie con dos componentes (`InterfaceMaterial` con `GEOMETRY = "surface"`, ADR 0033; hoy `CohesiveDamageIsotropic`, de modo I, y `CohesiveDamageMixedMode`, de modo mixto, 2026-11-10; con una ley que transmite cortante rige además la condición de tamaño en cortante `β²·|T'|·h < G`, spec de la ley §12). Las referencias las declara `REFERENCE_KWARGS = {"material": MaterialRegistry, "cohesive_material": InterfaceMaterialRegistry, "crack_tracker": CrackTrackerRegistry}`: el lector YAML busca `material` en `materials`, `cohesive_material` en `interface_materials` y el opcional `crack_tracker` en `crack_trackers`.
- **Cargas de borde** (2026-11-20): `compute_edge_traction(edge, t̄)` da el vector nodal del `Tri3` padre, esté o no agrietado el elemento; la carga actúa sólo sobre los DOFs regulares, el salto no la recibe (spec §5). En YAML, `tractions` y `tractions_by_group` con `t` o `pressure`, como en los sólidos del programa principal.
- **Estado de la discontinuidad**: `DiscontinuityState` (en [solidum/user/discontinuities/discontinuity_state.py](../solidum/user/discontinuities/discontinuity_state.py)) — paralela a `ElementState`, semántica trial/commit. Es un **elemento con estado propio**: sobrescribe `commit_state` y `compute_global_stiffness`, y no declara `BATCH_KINEMATICS`, así que va siempre por el camino por elemento.
- **YAML**:
  ```yaml
  user_modules: [discontinuities]
  interface_materials:
    - {id: 1, type: CohesiveDamageIsotropic, sigma_t0: 2.5e6, G_f: 100.0,
       K_e: 1.0e13, softening: linear}
  elements:
    - {id: 1, type: CST_Embedded2D, nodes: [1, 2, 3],
       material: 1, cohesive_material: 1}
  ```
- **Post-procesamiento**: `compute_gauss_state(U)` añade clave `'discontinuity'` con `{normal, tangent, centroid, solitary_node, l_d, jump, traction, damage}` cuando el elemento está agrietado.
- **Limitaciones declaradas** (`out_of_scope` en la spec): una cinemática que transmita cortante sin bloqueo de esfuerzos (SKON): con la ley de modo mixto el elemento sigue siendo KOS, que con la grieta muy abierta y esfuerzo paralelo grande puede bloquear esfuerzos (la elección se decide con un ensayo de referencia de modo mixto, decisión del usuario del 2026-11-10), reorientación de `n` tras activación, unión y ramificación de grietas, múltiples discontinuidades por elemento, contacto unilateral en compresión, bulks no elásticos, orden superior (`Tri6_Embedded`), 3D (`Tet4_Embedded`).
- **Solvers** (2026-09-29): con desplazamiento impuesto, `NonlinearSolver` atraviesa el ablandamiento hasta la separación con penalización cohesiva rígida (`test_disc_embedded_uniaxial_softening.py`, y el ensayo de Van Vliet de `test_disc_van_vliet.py`). El fallo registrado de `ArcLengthSolver` con esa penalización es anterior a la corrección de la tangente cohesiva (`597f3d9`) y no se ha vuelto a comprobar.
- **Spec**: [docs/user/discontinuities/specs/CST_Embedded2D.md](user/discontinuities/specs/CST_Embedded2D.md).
- **Archivo**: [solidum/user/discontinuities/embedded_cst.py](../solidum/user/discontinuities/embedded_cst.py).
- **Tests**: [`test_disc_cst_embedded.py`](../tests/user/discontinuities/test_disc_cst_embedded.py), [`test_disc_cst_embedded_integration.py`](../tests/user/discontinuities/test_disc_cst_embedded_integration.py), [`test_disc_ld_chapter_6_validation.py`](../tests/user/discontinuities/test_disc_ld_chapter_6_validation.py), [`test_disc_embedded_uniaxial_softening.py`](../tests/user/discontinuities/test_disc_embedded_uniaxial_softening.py), el seguimiento de grieta [`test_disc_crack_tracking.py`](../tests/user/discontinuities/test_disc_crack_tracking.py) y su regresión en la viga SEN de 5 mm [`test_disc_crack_tracking_sen.py`](../tests/user/discontinuities/test_disc_crack_tracking_sen.py), la ley de modo mixto en el elemento [`test_disc_mixed_mode.py`](../tests/user/discontinuities/test_disc_mixed_mode.py) y el barrido de contrato del módulo, [`test_disc_contratos.py`](../tests/user/discontinuities/test_disc_contratos.py).
