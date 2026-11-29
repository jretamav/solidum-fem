# ADR 0007 — Tolerancias de convergencia en solvers no lineales

- **Estado**: aceptado; enmendado dos veces el 2026-11-27 (piso de redondeo y calibración sin fuerzas; ancla del piso, ver «Enmienda» y «Segunda enmienda» al final; el mismo día se aclaró que el residuo aceptado en el límite de la doble precisión no es un error del resultado y que el criterio no avisa, decisión del usuario, en «Limitaciones» de la primera enmienda)
- **Fecha**: 2026-05-13
- **Alcance**: `NonlinearSolver` y `ArcLengthSolver` en `solidum/math/solvers.py` (hoy `solidum/math/solvers/`, con Newmark, HHT y el corrector compartido del ADR 0015); constantes en `solidum/constants.py`; tests de convergencia en `tests/`.

## Contexto

Los dos solvers no lineales (`NonlinearSolver` con Newton-Raphson incremental y `ArcLengthSolver` con longitud de arco cilíndrica de Crisfield) usan hoy un criterio puramente relativo:

```
err_disp  = ‖δU‖     / (‖U_iter‖ + ZERO_TOL)
ref_force = max(‖F_ext_step‖, ‖F_int‖, ZERO_TOL)
err_force = ‖R[free]‖ / ref_force
error     = max(err_disp, err_force)
converged ↔ error < self.tol
```

con `self.tol = CONVERGENCE_TOL = 1e-5` y `ZERO_TOL = 1e-12`. El esquema funciona en los problemas actuales, pero arrastra **tres limitaciones estructurales** análogas a las que motivaron el ADR 0006:

1. **No hay tolerancia absoluta real.** `ZERO_TOL` solo actúa como piso del denominador (`ref_force`), no como término absoluto sobre la comparación. En regímenes donde la carga característica colapsa transitoriamente — primer sub-incremento con `delta_lambda·F_ext ≈ 0`, fases de carga balanceada, problemas con cargas que se cancelan — el ruido numérico hace que `err_force` salte erráticamente entre cero y valores grandes sin reflejar fallo real de equilibrio. La cura conceptual es exactamente la del ADR 0006: `‖R‖ ≤ atol + rtol · escala`, con `atol` en unidades físicas (fuerza para residuo, longitud para corrección de desplazamiento).

2. **Una sola `tol` para dos criterios físicamente distintos.** `err_disp` y `err_force` son ambos adimensionales pero miden cosas diferentes: ratio de "incrementabilidad" del iterado vs ratio de "equilibrio". En problemas casi-rígidos `err_disp` baja vertiginosamente y `err_force` baja despacio; en plástico perfecto puede ser al revés. Forzar el mismo umbral hace que el criterio fácil sature trivialmente y el difícil mande siempre. Los códigos comerciales lo separan: Abaqus `RTOL`/`CTOL`, OpenSees `tolForce`/`tolDispl`, Code_Aster `RESI_GLOB_RELA` con criterios independientes.

3. **Fórmula replicada en dos solvers.** `NonlinearSolver` y `ArcLengthSolver` repiten el cómputo del criterio a mano. Mismo problema que tenía `VonMises2D` antes del centralizado de `admissibility_tol`: la política vive en dos sitios, cambiarla obliga a recordar tocar ambos.

## Decisión

Se adopta el patrón **`atol + rtol · escala(estado)`** del ADR 0006, separado por criterio y centralizado en un único punto de la base de los solvers no lineales.

### Política del criterio

Convergencia simultánea de los dos criterios (AND, como hoy — no OR):

```
‖R[free_dofs]‖ ≤ atol_force + rtol_force · ref_force(U_iter, F_ext, F_int)
‖δU‖          ≤ atol_disp  + rtol_disp  · ref_disp(U_iter)
```

> **Nota 2026-09-30 (deuda #31).** `R[free_dofs]` se escribió pensando en condiciones de Dirichlet. La norma que entra al criterio es la del equilibrio reducido del ADR 0004, `‖TᵀR‖`, que con sólo Dirichlet coincide con `‖R[free_dofs]‖`; con restricciones multipunto la fuerza de cada esclavo pasa a sus maestros y `R[free_dofs]` no se anula en la solución. Los solvers estáticos la usan desde esta fecha, como ya hacía `NewtonNewmarkSolver`. La escala `max(‖F_ext‖, ‖F_int‖)` sigue usando `F_int` completo, que incluye las fuerzas de las restricciones —reacciones de Dirichlet y fuerzas de las MPC sobre esclavos y maestros—, igual que aquí se decidió para las reacciones; sólo afecta a la tolerancia (auditoría de las MPC del mismo día).

con las escalas evaluadas en el estado corriente de la iteración:

- `ref_force = max(‖F_ext_step‖, ‖F_int‖)`. Sin `ZERO_TOL` añadido — `atol_force` ya es el piso absoluto.
- `ref_disp  = ‖U_iter‖`. Sin `ZERO_TOL` añadido — `atol_disp` ya es el piso absoluto.

Las normas son L2 sobre DOFs libres (igual que hoy: prescritos contienen reacciones, no fallos de equilibrio).

### Constantes nuevas en `solidum/constants.py`

Todas adimensionales: las tolerancias relativas se aplican directamente al ratio, y las "absolutas" entran como **factores** que se multiplican por escalas autoderivadas del problema en su primera evaluación. Esto evita codificar valores con unidades en una constante global — el código deja de presuponer que el usuario trabaja en N/m vs MPa/mm.

```python
# Tolerancias relativas (rtol del patrón atol + rtol · escala):
CONVERGENCE_RTOL_FORCE = 1.0e-5
CONVERGENCE_RTOL_DISP  = 1.0e-5

# Factores absolutos adimensionales. El atol efectivo se autoderiva como
# `atol = factor · escala_inicial`, donde escala_inicial se computa una vez
# al iniciar solve() a partir del primer ensamblaje. Funcionan como piso
# de la comparación cuando ref(estado) colapsa transitoriamente.
CONVERGENCE_ATOL_FORCE_FACTOR = 1.0e-9
CONVERGENCE_ATOL_DISP_FACTOR  = 1.0e-9
```

`CONVERGENCE_TOL = 1e-5` y `ZERO_TOL` (en su rol de piso del denominador) se retiran del módulo `solvers.py` en el mismo commit que introduce el nuevo criterio. `ZERO_TOL` se conserva en `constants.py` por otros usos legítimos del proyecto (arc-length sign, etc.) pero deja de tener semántica de tolerancia de convergencia.

### Escalas autoderivadas

- `escala_force_inicial = ‖F_ext_global‖`, evaluada una sola vez al iniciar `solve()` antes del primer paso. En análisis con carga nula al inicio (control en desplazamiento puro), se autoderiva de la reacción del primer ensamblaje: `escala_force_inicial = max(‖F_ext‖, ‖F_int_initial‖)`.
- `escala_disp_inicial = escala_force_inicial / ‖K_initial‖_∞`, aproximación de orden 1 del desplazamiento característico esperado. Se computa también una vez tras el primer ensamblaje.

Estas escalas iniciales producen los `atol` efectivos:

```
atol_force = CONVERGENCE_ATOL_FORCE_FACTOR · escala_force_inicial
atol_disp  = CONVERGENCE_ATOL_DISP_FACTOR  · escala_disp_inicial
```

Ventaja: el código es **completamente invariante bajo cambio de unidades**, no solo en el término relativo. El usuario no tiene que ajustar nada al pasar de N/m a kN/mm.

> **Enmienda 2026-11-27.** La invariancia no se cumplía con control en desplazamiento desde el reposo: en el primer ensamblaje aún no se ha impuesto el desplazamiento, `F_int` es nula y la implementación usaba una unidad de fuerza (`max(‖F_ext‖, ‖F_int‖, 1)`). Ver «Enmienda» al final: la escala nula es ahora válida y el piso lo da un término de redondeo calculado con el modelo.

### Semántica de convergencia: AND, no OR

Convergencia simultánea de los dos criterios (AND). Es la elección canónica en código de investigación (Bathe, Crisfield, Owen-Hinton). OR es más permisivo y se ve en algunos códigos comerciales donde el vendor relajó el default para reducir tickets de soporte — incompatible con el rigor declarado en Reglas.md §0.

### API del solver: ruptura limpia, sin atajo legacy

Los constructores de `NonlinearSolver` y `ArcLengthSolver` reemplazan el parámetro `tol=` por uno solo de configuración:

```python
def __init__(self, assembler,
             convergence: Optional[ConvergenceCriterion] = None,
             ...)
```

Si `convergence` es `None`, se instancia con los defaults del proyecto. No se acepta `tol=` como atajo: la presencia de un único número escondería la separación entre fuerza y desplazamiento y entre `atol` y `rtol`, que es justamente lo que el ADR introduce. Los YAML y tests existentes se actualizan en el mismo commit. Coste de migración bajo (proyecto de un solo usuario).

### Punto único de la política: clase `ConvergenceCriterion`

Se introduce un módulo nuevo `solidum/math/convergence.py` con una clase pequeña que encapsula configuración + estado calibrado + evaluación:

```python
@dataclass
class ConvergenceState:
    converged: bool
    ratio_force: float   # ‖R‖ / tol_force, < 1 ⇒ ok
    ratio_disp: float    # ‖δU‖ / tol_disp,  < 1 ⇒ ok

class ConvergenceCriterion:
    def __init__(self,
                 rtol_force=CONVERGENCE_RTOL_FORCE,
                 rtol_disp =CONVERGENCE_RTOL_DISP,
                 atol_force_factor=CONVERGENCE_ATOL_FORCE_FACTOR,
                 atol_disp_factor =CONVERGENCE_ATOL_DISP_FACTOR):
        ...

    def calibrate(self, F_ext_global: np.ndarray,
                  F_int_initial: np.ndarray,
                  K_norm: float) -> None:
        """Computa atol_force y atol_disp a partir de las escalas
        del problema. Se invoca una vez al inicio de solve()."""
        ...

    def evaluate(self, residual_norm: float, ref_force: float,
                 delta_u_norm: float, u_norm: float) -> ConvergenceState:
        """Aplica la política atol + rtol · escala separada por criterio.
        Devuelve estado + ratios normalizados para logging."""
        ...
```

Razón para usar clase pequeña en lugar de función libre: la configuración (cuatro tolerancias) es estable durante toda la corrida pero los `atol` requieren una fase de calibración tras el primer ensamblaje. Una clase encapsula configuración + estado calibrado naturalmente; una función libre obligaría a pasar 6-8 argumentos en cada llamada y a externalizar la lógica de calibración.

Razón para no crear `NonlinearSolverBase`: los dos solvers comparten *solo* el criterio de convergencia. NR y arc-length tienen estructuras radicalmente distintas (incremental-iterativo vs predictor-corrector con ecuación cuadrática de restricción). Una clase base forzada sería abstracción especulativa, contraria a Reglas.md §1. Cuando aparezca un tercer solver no lineal y se vea qué comparten realmente, se evalúa extraer una base.

## Consecuencias

**Inmediatas**:

- Misma física en N, kN o MN converge con la misma precisión efectiva. Cubierto por test `TestConvergenceUnitInvariance` (a escribir).
- Régimen degenerado de carga inicial casi nula deja de oscilar espuriamente: el piso absoluto `atol_force` define cuándo se da por convergido un residuo numéricamente cero.
- Problemas casi-rígidos y plásticos perfectos se afinan independientemente vía `rtol_disp` vs `rtol_force` sin compromisos.
- `ArcLengthSolver` consume la misma función → cambiar la política llega automáticamente a ambos.

**Hacia adelante**:

- Solvers futuros (Newton-Krylov, Riks generalizado, predictor-corrector dinámico) heredan el patrón sin reescribir el criterio.
- Variantes del criterio (energético, residuo escalado por la diagonal de `K`, etc.) se introducen como implementaciones alternativas de `is_converged` en un dispatcher análogo al de `linalg`.
- Telemetría más rica: el ratio `residual/tol_force` por iteración da al usuario una métrica de "qué tan cerca del umbral" que no era visible con un único `err < tol`.

**Migración**:

- Ruptura limpia: tests existentes y configuraciones YAML que pasan `tol=` se actualizan en el mismo commit que introduce `ConvergenceCriterion`. No queda código legacy.
- Tests nuevos: invariancia bajo unidades (mismo problema en N/m, kN/mm, MN/m converge en el mismo número de iteraciones hasta paridad de bits gracias a `atol` autoderivado), comportamiento en régimen degenerado (control en desplazamiento con `F_ext = 0`), separación de criterios (problema casi-rígido donde solo `err_disp` baja debe converger; problema postcrítico donde solo `err_force` baja también).
- Manual de usuario y especificaciones YAML actualizadas con la nueva forma de pasar tolerancias.

## Alternativas consideradas

- **Mantener el esquema actual con un atol añadido al denominador** (`ref + atol`). Mejora marginal: protege del `0/0` pero sigue siendo conceptualmente "relativo con piso de referencia", no atol+rtol genuino. Rechazada por coherencia con ADR 0006.
- **Una sola tolerancia con criterio energético** (`δUᵀ·R ≤ tol·|F_ext·U_iter|`). Más elegante teóricamente, una sola escala. Descartada como default: oculta diagnósticos útiles (cuando δU es chico y R es grande, dice algo el operador; el energético los mezcla). Queda como variante futura introducible en `is_converged`.
- **Convergencia con OR semántica** (basta uno de los dos criterios). Más permisiva, estilo Code_Aster. Rechazada como default: en régimen postcrítico el desplazamiento puede ser microscópico aunque haya residuo grande, y viceversa; AND es la red de seguridad.
- **Tolerancias por DOF** (`atol` como vector de tamaño `n_free` con piso diferenciado para grados traslacionales vs rotacionales). Justificable físicamente (un giro de `1e-9 rad` y un desplazamiento de `1e-9 m` son cosas distintas), pero complica la API. Difere hasta que entre el primer problema donde la mezcla rotación-traslación cause un falso convergido visible.

## Deuda heredada

- **Sin enforcement** de que un solver no lineal futuro consuma `ConvergenceCriterion`. Si alguien escribe su propio criterio en un `RiksSolver` o variante, la convención no se puede imponer en construcción (idéntico a la deuda del ADR 0006).
- **`escala_disp_inicial` depende de `‖K_initial‖_∞`**, que requiere una norma matricial del primer ensamblaje. Para mallas grandes con `K` sparse esto es barato (norma del máximo absoluto por fila), pero queda como deuda evaluarlo cuidadosamente cuando lleguen problemas de varios millones de DOFs. Una aproximación más rápida si fuera necesario: tomar la diagonal máxima de `K_initial`. (2026-11-27: es lo que se hace, `stiffness_diag_scale`; el coste por iteración del piso de redondeo, medido, está en la enmienda.)

## Enmienda 2026-11-27 — piso de redondeo y calibración sin fuerzas

**Decisión del usuario** (Reglas §3: criterio de convergencia), tomada sobre la medición siguiente: un residuo del orden del error de redondeo cuenta como cero, en cualquier unidad. Verificación de `teorico-solidum` y revisión de `arquitecto-solidum` del 2026-11-27 (informes fuera del repositorio).

**Hallazgo** (al programar el contacto, ADR 0043). La escala de fuerza de la calibración era `max(‖F_ext‖, ‖F_int(U₀)‖, 1)`. Con control en desplazamiento desde el reposo las dos normas son nulas —el desplazamiento impuesto todavía no se ha aplicado en el primer ensamblaje— y el piso absoluto quedaba en `1e-9` *unidades de fuerza* del modelo. Medido:

- Un bloque que baja por una holgura de contacto (sin ninguna fuerza hasta tocar) se detiene en N con 30 y 100 pasos: su residuo de redondeo (1e-10 a 2e-9 N) no baja de 1e-9 N. Con el mismo problema en kN o en MN converge.
- Un voladizo con flecha impuesta acepta en MN un residuo 13 veces mayor que en N (tolerancia/fuerza en la punta: 2.2e-4 frente a 1.7e-5).
- Un voladizo de 3000 elementos se detiene en N: el residuo no baja del redondeo.
- Al continuar un estático con desplazamiento impuesto con un dinámico, la comprobación de equilibrio inicial avisaba de un desequilibrio inexistente (residuo relativo 1.0: el propio ruido frente a sí mismo).

**Decisión.** El criterio de fuerza queda

```
‖TᵀR‖ ≤ atol_force + rtol_force · max(‖F_ext‖, ‖F_int‖) + c_r · ε · ‖ |T|ᵀ · Σ |A|·|x| ‖
```

con los términos `(A, x)` del residuo de cada solver: `(K, U)` en Newton y en longitud de arco; `(K, u)`, `(C, u̇)` y `(M, ü)` en Newmark y HHT. Los valores absolutos se toman entrada a entrada, `T` es el operador de la reducción `u = T·u_libre + g` (ADR 0004), `ε` el épsilon de máquina y `c_r = roundoff_factor = 10` (`CONVERGENCE_ROUNDOFF_FACTOR`; clave YAML `convergence.roundoff_factor`). Calcular `A·x` en doble precisión deja en cada componente un error del orden de `ε·(|A||x|)_i` que ninguna iteración de Newton reduce (la resolución lineal sólo afecta a la velocidad de convergencia: el residuo se reevalúa en cada iteración); un residuo por debajo de ese piso no es un desequilibrio que el cálculo pueda resolver. Cada componente de la escala tiene las unidades de la componente del residuo —fuerza o momento—, así que el piso es tan invariante ante las unidades como el propio residuo, giros incluidos. En HHT-α los pesos de los términos del paso `n` y del `n+1` suman 1 para `α ∈ [−1/3, 0]`: basta la suma sin pesos en `n+1`. En la calibración se quita el `1`: sin fuerzas, `atol_force = 0` y la escala de desplazamiento es la norma de los valores impuestos `‖g‖` (`Assembler.imposed_values`). Las escalas nulas son válidas; con tolerancia nula (problema sin fuerzas ni desplazamientos) el paso converge si la magnitud es exactamente nula. La comprobación de equilibrio al continuar un estático con un dinámico descuenta el mismo piso, componente a componente, sin cambiar su umbral relativo (1e-6).

**Ruido medido** (`‖R‖` tras converger, iteraciones forzadas, frente a la escala; dos muestreos independientes, del autor y del teórico): 0.2–0.5 en voladizos y marcos con giros en m, mm y km (máximo 0.48), 0.07–0.13 en Hex8 elástico y plástico, hasta 0.31 en Newton-Newmark y Newton-HHT, 0.13–0.33 en contacto y hasta 0.45 en el bloque con holgura; en pasos sin fuerza cuyo residuo sale casi exacto, mucho menos. Con `ε·max|diag K|·‖U‖` (la primera versión de esta enmienda) el cociente bajaba a 1e-3 en m y a 1e-6 en km en el voladizo: la diagonal mayor mezcla rigideces de giro y de traslación, y el piso sobrestimaba el ruido hasta un millón de veces.

**Por qué `c_r = 10`.** Es empírico, no una cota rigurosa: el peor caso teórico es `c·m·ε·max|diag K|·‖U‖`, con `m` las entradas por fila (18 en Quad4, 81 en Hex8). Queda unas 20 veces por encima del mayor ruido medido (0.48). En los problemas cuyas fuerzas se resuelven bien es despreciable: en un voladizo de 10 elementos vale 3e-6 de la tolerancia, que es la misma relativa a la fuerza en N y en MN (1.7e-5).

**Coste del piso** (medido): un producto `|A|·|x|` por término y por iteración, sin copiar la matriz (núcleo de Numba sobre CSR): 29 ms con 31 millones de entradas, frente a 15 ms de leer la diagonal y 24 ms de un producto `K·x` de SciPy. Es del orden del 3 % de una iteración que reutiliza la factorización a 4e5 grados de libertad, y del 0.1 % de una que factoriza. En dinámica son hasta tres productos (`C` no tiene entradas sin amortiguamiento de Rayleigh).

**Contrato** (ruptura limpia, como en la decisión original; versión 0.1.0). El protocolo `NewtonProblem` (ADR 0015) gana el método obligatorio `roundoff_force(x, state)`, que el corrector pasa a `ConvergenceCriterion.evaluate(..., roundoff_force=)`, argumento de palabra clave también obligatorio, para que ningún solver vuelva en silencio a un piso que dependa de las unidades. `default_calibration_scales(F_ext, F_int, K, assembler)` recibe el ensamblador. Quién se rompe y cómo, todo ruidoso: un `NewtonProblem` externo sin el método → `TypeError` al entrar en `NewtonCorrector.run`, antes del primer ensamblaje, con los métodos que faltan; una subclase de `ConvergenceCriterion` con la firma anterior de `evaluate` → `TypeError`; quien llame a `default_calibration_scales` sin el ensamblador → `TypeError`. Las subclases de `ArcProblem` (módulos de usuario) heredan el método y no se rompen. `ConvergenceCriterion` valida que los cinco factores sean números finitos no negativos (el mensaje nombra la clave) y `ConvergenceState.floor_force` dice qué parte de la tolerancia aporta el piso.

**Alternativas descartadas.** (1) Escala de fuerza `‖K·g‖` (hipótesis inicial de la IA), la reacción de los desplazamientos impuestos con los nodos libres quietos: afloja 330 veces el criterio de un voladizo esbelto de 100 elementos (tolerancia/fuerza 5.7e-3 frente a 1.7e-5), porque la rigidez local del elemento de la punta es mucho mayor que la de la estructura. (2) `ε·max|diag K|·‖U‖`: barata, pero no invariante con giros (arriba). (3) `ε·‖diag(K)∘U‖`: el ruido llega a 10 veces esa escala en mm.

**Limitaciones.**

- *Límite de la doble precisión.* En un problema muy mal condicionado el piso supera a `rtol·fuerza` y se acepta el residuo en ese límite; el criterio de desplazamiento (AND) sigue exigiendo `rtol_disp`. En el voladizo de acero de 1 m y sección 10 × 10 mm con flecha impuesta (N-m): piso/(atol + rtol·ref) = 0.01 con 100 elementos, 0.47 con 300, 31 con 1000 y 1470 con 3000; con 3000 la tolerancia vale el 2.6 % de la fuerza en la punta y el residuo que queda, el 0.05 %; con 10 000, el 170 % y el 4 %. **Ese residuo no es un error del resultado** (aclaración del 2026-11-27; decisión del usuario: el criterio no avisa). Es el menor que admite la doble precisión: la solución exacta (los nodos exactos de Euler-Bernoulli con carga en la punta), redondeada al número de doble precisión más cercano, deja un residuo, calculado sin redondeo (productos exactos con `fma` y suma exacta), del 0.08 % de la carga con 3000 elementos y del 5.7 % con 10 000, del orden de `ε·‖|K||U|‖`; el `U` que acepta el Newton deja el 0.05 % y el 3.3 %. El error de la flecha de la punta frente a la solución exacta es 2e-8 con 3000 elementos y 4e-6 con 10 000 (el del giro con flecha impuesta, 3e-8 y 9e-8), *medido*: la cota `c_r·ε·max|diag K|/λ_min(K)` del error relativo en desplazamiento que el piso admite (2.9e-3 con 1000 elementos y 0.23 con 3000, *calculado*) es muy pesimista. El `LinearSolver` del mismo modelo da peor flecha (7.6e-4 con 3000 elementos y 2.2e-2 con 10 000) y lo avisa por su número de condición (ADR 0019, capa 4): resuelve una sola vez, y en un problema lineal el Newton con el residuo reevaluado es el refinamiento iterativo en precisión fija (Higham, *Accuracy and Stability of Numerical Algorithms*, cap. 12). Un aviso del criterio en estos casos avisaría de resultados correctos y enseñaría a ignorar los avisos, el argumento del umbral de la capa 4. Guiones: `informes/prototipos_2026-11-27/aviso_residuo/` (fuera del repositorio).
- *Norma con unidades mezcladas.* El piso sigue al ruido en cualquier unidad, pero la tolerancia `rtol·max(‖F_ext‖, ‖F_int‖)` con la que se compara mezcla fuerzas y momentos en una sola norma (ver «Tolerancias por DOF» en las alternativas): en el voladizo, el cociente piso/tolerancia cambia 17 veces entre m y mm con 10 elementos y 206 veces con 100, porque en mm domina el momento del empotramiento (tolerancia/fuerza en la punta 1.0e-2 en mm frente a 1.7e-5 en m con 100 elementos).
- *Elementos geométricamente no lineales* (**resuelto el 2026-11-28**, sin cambiar el criterio). Los corrotacionales (`Truss2DCorot`, `Truss3DCorot`, `Cable2DCorot`, `Cable3DCorot`, `Frame2DEulerCorot`) formaban `x = X + u` en cada nodo, luego `x₂ − x₁`, el alargamiento como `l − L₀` y, en el marco, el giro de la cuerda como `atan2(dy, dx) − α₀`: su error de redondeo escalaba con las coordenadas `‖X‖` (y, aun en el origen, con `L₀`), no con `‖U‖`, y el piso no lo cubría. Medido por el teórico el 2026-11-27: ruido de 64 a 2.8e3 veces la escala en el origen (m, mm y km) y hasta 2.3e7 a 1e5 m de él; una armadura corrotacional trasladada sin fuerzas se detenía (con este criterio y con el anterior), y un marco con cargas reales, a 1e5–1e6 m del origen (coordenadas UTM). Ahora forman la cuerda con coordenadas relativas, `d = (X₂ − X₁) + (u₂ − u₁)`, el alargamiento sin cancelación, `l − L = du·(2·dX + du)/(l + L)` (`solidum.math.geometry.chord_stretch`), y el giro de la cuerda como `atan2(dX × du, dX · d)`: las mismas ecuaciones con otro redondeo. *Medido* (`informes/prototipos_2026-11-28/redondeo_corrotacional/`): el error de la deformación axial y del giro de la cuerda es del orden de `ε·(|ε| + |du|/L₀)` hasta 1e6 m del origen (cota calculada por el teórico: `2·ε·(|Δl| + |du|)` en el alargamiento; medido hasta 1.47 y 0.81 veces la escala en 39 600 estados; antes, hasta 2.5e15 veces, y 2e6 veces ya en el origen con ε = 1e-7). En los cables con `L₀ ≠ L_geo` queda además un sesgo constante de ~ε en la deformación, de `fl(L_geo) − L₀`: equivale a perturbar `L₀` en ε/2 relativo, un dato de entrada, no ruido. El ruido del residuo estancado queda entre 0.10 y 0.21 veces la escala del piso sin pretensado (marco en el origen y a 1e4–1e5 m; armaduras y cables 2D y 3D girados rígidamente de 1e-6 a 1.2 rad sin fuerzas, también con un eje 3D general, en el origen, a 1e5 y a 2.2e6 m), el mismo rango que los elementos de cinemática lineal. La armadura trasladada sin fuerzas converge sin fuerzas internas y el marco con cargas converge hasta 2.2e6 m del origen. El término propio del piso que se había previsto (`ε·D·L_e`) **no hace falta**. El único ruido que no escala con `‖U‖` es el del pretensado de los cables, `ε·N₀`: en una red plana regular pretensada con carga transversal pequeña llega a 4.8e7 veces la escala del piso, pero lo cubre `rtol·max(‖F_ext‖, ‖F_int‖)`, porque las reacciones del pretensado entran en `‖F_int‖` (ruido/tolerancia ≤ 4e-8; *medido* por el teórico, sólo con `NonlinearSolver`). Verificación: `informes/teorico/verificacion_teorica_2026-11-28_redondeo_corrotacional.md`. Pruebas: `tests/test_corot_roundoff.py`.
- Los umbrales de detección de divergencia del θ-método y de las diferencias centrales también tienen un `max(…, 1.0)`, pero no son criterios de convergencia y quedan fuera de esta enmienda.

**Pruebas.** `tests/test_convergence_criterion.py` (`TestRoundoffFloorUnit`, `TestForceFreeConvergence`): el bloque con holgura en N, kN y MN, la tolerancia del voladizo igual en N y en MN, el ruido frente a la escala en m, mm y km con giros, el voladizo de 3000 elementos, la etapa que parte de una traslación sin fuerzas, la continuación dinámica sin aviso falso, la fórmula del piso de cada problema de Newton, el rechazo de un problema incompleto y la validación de los factores. Las mutaciones están en `informes/prototipos_2026-11-27/convergencia/mutar_convergencia.py` (fuera del repositorio).

## Segunda enmienda 2026-11-27 — ancla del piso de redondeo

**Decisión del usuario** (Reglas §3: criterio de convergencia; «G = 3», la recomendación del teórico), tomada sobre la medición siguiente. Consulta de `teorico-solidum` del 2026-11-27 (informe fuera del repositorio).

**Hallazgo** (CI de la primera enmienda, rojo en Windows con Python 3.14 y en Linux con 3.10, sin Pardiso). `test_trace_termination.py::TestNonlinearSolver::test_fracaso_deja_el_ultimo_paso_convergido` —voladizo de acero perfectamente plástico con 5 veces su capacidad lateral (≈ 1.68 MN), que debe detenerse en el colapso— terminaba sin excepción. Medido: tras el colapso, los intentos de Newton llegan a `‖U‖` de 1e10–1e13 m; el piso `c_r·ε·‖|K_t||U|‖` sube a 1e5–1e9 N y supera al residuo (1e4–1e7 N) hasta 190 veces. Sólo el criterio de desplazamiento impedía aceptar, y como `tol_d = rtol_d·‖U‖` también crece con `U`, en otra CPU alguna iteración lo cumplía: con ruido relativo 1e-15 en `K_t`, el colapso se pasaba en 15 de 301 corridas (13 llegaban a λ = 1 con 5 veces la capacidad), también en MN-m y en N-mm.

**Causa raíz** (teórico, *medido*). El modelo de ruido es correcto también ahí: el ruido real del residuo en esos iterados es 0.16–0.74 veces la escala (los elementos que siguen elásticos se arrastran como sólido rígido con `‖U‖` enorme y la cancelación al formar la deformación es real). El defecto es la regla de aceptación: «residuo ≤ ruido *en este iterado*» equivale a aceptar `U` como solución exacta de un problema con la rigidez perturbada en `c_r·ε`, y en un estado límite perfectamente plástico una rigidez espuria de tamaño `ε·K` basta para que exista «equilibrio» por encima de la carga de colapso, a `U ~ ΔF/(ε·K)`. El residuo límite de Newton en coma flotante es el de la solución, no el de un iterado cualquiera.

**Decisión.** El piso de un iterado se multiplica por

```
s_k = min(1, G·a/‖x_k‖)        (s_k = 1 si ‖x_k‖ = 0),     a = ‖x_1‖ + ‖δx_0‖
```

con `a`, el **ancla**, la norma del primer iterado corregido del intento más la de su corrección, que fija `NewtonCorrector.run` en la primera evaluación tras una corrección y reinicia en cada intento (paso nuevo, bisección, repetición por revisión del ADR 0041). El iterado 0 de los solvers con predictor (longitud de arco, Newmark) se evalúa sin ancla (`roundoff_anchor=None`), igual que el estado inicial de una etapa: sin tope, con cualquier `G`. `G = roundoff_anchor_factor = 3` (`CONVERGENCE_ROUNDOFF_ANCHOR_FACTOR`; clave YAML `convergence.roundoff_anchor_factor`), la cota de Newton–Kantorovich: cuando se cumple su hipótesis, los iterados no salen de la bola de radio `2‖δx_0‖` del punto de partida, así que `‖x_k‖ ≤ ‖x_0‖ + 2‖δx_0‖ ≤ 3a` y el ancla no actúa (*calculado*; la cota 3 se alcanza con `x_0 = −δx_0`). Fuera de esa hipótesis un Newton que converge sí puede salir de `3a`: en la suite, 158 evaluaciones con el ancla activa pertenecen a intentos que convergen (33 aceptadas), con `‖U‖/a` hasta 667 en daño 2D y excursiones de 4.8e14 en Drucker-Prager; el piso se reduce sin efecto (el piso sin ancla es como mucho 1.2e-3 de la tolerancia, que cambia como mucho 8e-4 relativo; ningún veredicto cambia; *medido*). Fuera de la bola el intento no se aborta: deja de ganar tolerancia con el tamaño de su iterado y el criterio de fuerza vuelve a estar anclado a las fuerzas, como antes de la primera enmienda. El criterio de desplazamiento no cambia. `G = 0` quita el piso en cuanto el iterado no es nulo, salvo en las evaluaciones sin ancla.

**Comprobaciones** (*medido*, teórico y autor). Colapso: 0 de 301 corridas pasan del colapso con ruido 1e-15 y 0 de 301 con 1e-13 (antes 15 y 13), en el entorno sin Pardiso y en el completo (0/101), y en MN-m y N-mm (antes 6/41 y 3/41); con el código definitivo, 0/301 frente a 15/301 con `G = 1e300`. Casos que motivaron la primera enmienda (voladizos de 100 a 10000 elementos en N y MN, con flecha impuesta y con carga; holgura de 4 a 300 pasos en N, kN y MN; 31 casos): ningún cambio de resultado y tolerancia idéntica bit a bit. Tres casos plásticos con `‖U_k‖/a` de 6, 10 y 328: la tolerancia cambia como mucho 3.6e-5 relativo y `U` final es idéntico bit a bit. En el colapso, los 2552 iterados que cumplían la fuerza sólo por el piso tienen `‖U_k‖/a ≥ 7e6`. Verificación del teórico sobre el código definitivo: en toda la suite (530 334 evaluaciones en 215 592 intentos) el ancla y el piso son los de la fórmula sin excepción; longitud de arco (snap-through de von Mises y voladizo plástico con arco cilíndrico y control indirecto, con y sin ruido de redondeo) y Newton-Newmark / HHT (84 casos: carga súbita de 0.5 a 5 veces la capacidad, Δt de 1e-4 a 1 s, con y sin line search, velocidad inicial de 1 y 100 m/s): historias idénticas con y sin ancla, ningún paso aceptado con el ancla activa, máximo `‖u_k‖/a` aceptado 1.09. Las comparaciones «bit a bit» valen en la instalación sin Pardiso: con Pardiso, la misma corrida de los voladizos de 3000 y 10000 elementos difiere entre ejecuciones (2e-8 a 8e-6 relativo en `U`), con o sin ancla.

**Alternativas descartadas** (*medido*). (1) Topes relativos a la fuerza, `piso ≤ κ·max(‖F_ext‖, ‖F_int‖)` o un veto si lo supera: los rangos se solapan —el voladizo honesto de 10000 elementos deja un residuo relativo (2.3e-2) mayor que el que esconde el colapso (1.9e-3), y en la holgura sin fuerzas la referencia es el propio ruido (piso/ref 1e2–3e4)—; ningún κ separa los casos. (2) Estimar el ruido con las fuerzas internas absolutas de los elementos: el término dominante es el propio `|K_t||U|`, real; sólo subiría el piso. (3) `G = 1000`: tolerancias idénticas bit a bit en todo lo probado, pero en una malla mal condicionada (3000 elementos, piso honesto 1.5e-2 de la referencia) un iterado divergente podría ganar hasta 15 veces la carga (*calculado*), frente a 4.4e-2 con `G = 3`. Ningún código general usa un piso proporcional a `ε|K||U|` evaluado en el iterado: anclan la referencia fuera de él (ANSYS `NCNV, DLIM` detiene si un desplazamiento pasa de 1e6; Code_Aster pasa de `RESI_GLOB_RELA` a `RESI_GLOB_MAXI` con carga nula).

**Contrato.** `ConvergenceCriterion.evaluate(..., roundoff_anchor=)`, argumento de palabra clave obligatorio como `roundoff_force`; `None` declara una evaluación sin iterados de Newton que anclar. Una subclase o un llamador con la firma anterior → `TypeError`. Los solvers no cambian: el ancla la lleva el corrector compartido (ADR 0015), y la comprobación del estado inicial de una etapa pasa `None`. El protocolo `NewtonProblem` no cambia. `ConvergenceCriterion` valida `roundoff_anchor_factor` como los otros cinco factores.

**Limitaciones** (verificación del teórico, 2026-11-27).

- *La primera corrección se da por buena.* Si la primera corrección de un intento ya lleva al mecanismo, el ancla es absurda y en ese intento el criterio vuelve al de la primera enmienda (reproducido por construcción: con el salto en la primera corrección el paso se acepta con un residuo de 14 veces la carga). No apareció en ningún caso real: colapso con ruido de redondeo (5700 intentos, ancla máxima 0.30 m) y barra plástica en serie con 1 y 5 barras elásticas (301 corridas cada una, ancla máxima 2.8e-2 m, todas terminan en tangente singular).
- *Line search.* El ancla usa la corrección aplicada `‖α·δx_0‖`: queda menor que la de la fórmula y la cota 3 deja de estar garantizada (desde `x_0 = 0`, `‖x*‖/a = 1/(2α)`). Va del lado seguro (menos piso); medido, `‖U‖/a` sube de 5.99 a 8.29 y de 328 a 492 en voladizos plásticos con `U` final idéntico.
- *Longitud de arco.* Kantorovich se aplica al sistema aumentado `(U, λ)` y el ancla mide sólo `‖U‖`: la cota 3 no es un teorema ahí; medida, se cumple (máximo 2.44 en intentos que convergen).
- *Dinámica.* El ancla mide `‖u‖`, pero el piso dinámico lleva además `(C, u̇)` y `(M, ü)`. Esos términos no tienen la cancelación que causó el defecto (`‖|M||ü|‖` es del orden de la fuerza de inercia real) y no necesitan ancla propia (razonado, no medido).
- No se encontró un caso honesto con el tope activo y el piso crítico a la vez (donde el piso domina, `‖U‖/a ≤ 0.997`): por cálculo, con `G = 3` el margen `c_r = 10` cubre el ruido hasta un crecimiento de unas 40 veces (23 con el ruido máximo medido); más allá el intento no converge y el solver biseca.

**Pruebas.** `tests/test_convergence_criterion.py::TestRoundoffFloorAnchor`: regresión determinista sin depender de la CPU (el Newton del voladizo plástico llevado al mecanismo con giro `2**50`: el criterio sin ancla lo aceptaba con un residuo de 14 veces la carga; la prueba comprueba además que el piso sin ancla cubriría el residuo), la fórmula del tope, la evaluación sin ancla sin tope con cualquier `G`, `G = 3` por omisión, la validación y la clave YAML, el ancla fija en el intento y nueva en cada intento y tras una revisión. Mutaciones 12/12 en `informes/prototipos_2026-11-27/convergencia_colapso/mutar_ancla.py` (fuera del repositorio).

## Referencias

- ADR 0006 — Tolerancias del criterio de admisibilidad constitutiva (patrón base atol+rtol).
- Bathe, K.-J. (2014), *Finite Element Procedures*, §8.4.4 — criterios de convergencia en análisis incremental.
- Crisfield, M. A. (1991), *Non-linear Finite Element Analysis of Solids and Structures*, vol. 1, cap. 9.
- Abaqus Analysis User's Guide — *Convergence criteria for nonlinear problems* (`RTOL`, `CTOL`, `RTOLA`, `CTOLA`).
- ANSYS Mechanical APDL — `CNVTOL` (control de `MINREF` como piso absoluto).
- Code_Aster — `STAT_NON_LINE` / `CRITERE` (`RESI_GLOB_RELA`, `RESI_GLOB_MAXI`).
- SUNDIALS, *CVODES User Guide*, tolerancias mixtas atol+rtol.
