# Catálogo de materiales

> Referencia rápida de los modelos constitutivos implementados. Una entrada por material. Para detalles del algoritmo → código fuente.
>
> **Convenciones**: `STRAIN_DIM` = dimensión Voigt de la deformación de entrada (1 = escalar, 3 = 2D `[ε_xx, ε_yy, γ_xy]`, 6 = 3D). `PRIMARY_STATE_VAR` = variable interna que el `VtkExporter` lleva al output.
>
> **Estado interno (ADR 0014)**: todo material declara `STATE_SCHEMA = {nombre: forma}` con sus variables internas (`{}` sin historia); de ahí se deriva el almacenamiento por arreglos del ensamblaje por lotes. Los materiales de sólidos y el térmico declaran además un kernel puntual `@njit` (`BATCH_KERNEL`) que llama a su propio return mapping, de modo que el camino por lotes y el camino por elemento son la misma física. Los materiales 2D con plane strain aportan además `batch_out_of_plane_stress(sigma, S)`, la versión por arreglos de `out_of_plane_stress` que usa el post-proceso por familia (el default de la base evalúa punto a punto).
>
> **Densidad (ADR 0008)**: todos los materiales aceptan un parámetro opcional `density` (kg/m³ en las unidades del problema). No requerido al construir — análisis estáticos sin peso propio funcionan sin declararla. Cuando un consumidor que requiere masa la pide (`Assembler.assemble_self_weight(g)` y futuras `assemble_mass_matrix`, etc.) y la encuentra como `None`, **falla con `ValueError`** listando los materiales sin densidad. Valor `0.0` declarado explícitamente cubre el caso legítimo de material sin masa física (penalty, restricción) y emite warning informativo.

---

## Elastic1D — elástico lineal 1D

- **Ley**: `σ = E · ε` (Hooke 1D).
- **STRAIN_DIM**: 1.
- **Parámetros**: `E` (módulo de Young).
- **Variables internas**: ninguna (sin historia).
- **Tangente**: constante = `E`.
- **Compatible con**: `Truss2D`, `Truss3D` (y sus corotacionales), los cuatro marcos con `material` + propiedades geométricas (declara `IS_LINEAR_ELASTIC = True`, [ADR 0021](adr/0021-secciones-de-marco-y-seccion-por-fibras.md)) y como material de fibra de `FiberSection`.
- **Spec**: [docs/specs/Elastic1D.md](specs/Elastic1D.md)
- **Archivo**: [solidum/materials/elastic.py](../solidum/materials/elastic.py)

---

## Elastic2D — elástico lineal 2D

- **Ley**: `σ = C · ε`, con `C` el tensor constitutivo isótropo en notación Voigt `[xx, yy, xy]`.
- **STRAIN_DIM**: 3.
- **Parámetros**: `E`, `nu`, `hypothesis ∈ {'plane_stress', 'plane_strain'}`.
- **Variables internas**: ninguna.
- **Tangente**: constante = `C`.
- **Compatible con**: `Quad4`, `Tri3`, `Tri6`, `Quad8`, `Quad9` (todos los sólidos 2D con `STRAIN_DIM = 3`). Compatibilidad **verificada en los cinco**: patch test con constitutiva llena y constantes aparentes de Jones medidas sobre modelo FEM.
- **Validación**: constantes aparentes contra Jones (1999) §2.8 sobre los cinco elementos; patch test de MacNeal-Harder a θ ∈ {0°, 30°, 45°, 90°} con σ verificado en cada punto de Gauss; regresión del ejemplo publicado vía YAML. 78 tests + 370 subtests.
- **Spec**: [docs/specs/Elastic2D.md](specs/Elastic2D.md)
- **Archivo**: [solidum/materials/elastic_2d.py](../solidum/materials/elastic_2d.py)

---

## Orthotropic2D — elástico lineal **ortótropo** 2D (plane stress)

- **Ley**: `σ = C_glob · ε` con `C_glob = Tᵀ·C_mat·T`. Primer material **anisótropo** del catálogo.
- **STRAIN_DIM**: 3.
- **Parámetros**: `E1`, `E2`, `G12`, `nu12`, `theta` (grados, default 0.0), `density` (opcional).
- **Constantes independientes**: cuatro. `nu21` se deriva por reciprocidad `ν₁₂/E₁ = ν₂₁/E₂`. **`G12` no se deriva** de E y ν como en isótropo — debe medirse.
- **Convención de Poisson** (Jones/Tsai, fijada en ADR 0013 §5): `nu12 = −ε₂₂/ε₁₁` bajo carga uniaxial en **1**. Primer índice = dirección de carga. La convención opuesta existe en la literatura y **invierte E1 y E2 sin fallo ruidoso**.
- **Orientación**: `theta` vive **en el material** — atajo consciente y desechable del ADR 0013. Válido con fibra uniforme (probetas, tiras a ángulo constante); migrará al elemento cuando aparezca un caso con orientación variable en la malla.
- **Acoplamiento tracción–cortante**: nulo en ejes principales (`theta ∈ {0°, 90°}`), máximo cerca de 45°. Una tracción pura genera distorsión angular — no ocurre en ningún isótropo.
- **Admisibilidad**: `E1, E2, G12 > 0` y `|nu12| < √(E1/E2)`. **NO es el criterio isótropo**: con `E1/E2 = 20` el límite es 4.47, así que `nu12 > 0.5` es legítimo.
- **Variables internas**: ninguna.
- **Tangente**: constante = `C_glob`, simétrica y definida positiva para todo `theta`.
- **Caveat**: `plane_strain` **fuera de alcance** — requiere `E3`, `nu13`, `nu23`; el problema plano no cierra sin datos 3D.
- **Compatible con**: `Quad4`, `Tri3`, `Tri6`, `Quad8`, `Quad9` (todos los sólidos 2D con `STRAIN_DIM = 3`). Compatibilidad **verificada en los cinco**: patch test con constitutiva llena y constantes aparentes de Jones medidas sobre modelo FEM.
- **Validación**: constantes aparentes contra Jones (1999) §2.8 sobre los cinco elementos; patch test de MacNeal-Harder a θ ∈ {0°, 30°, 45°, 90°} con σ verificado en cada punto de Gauss; regresión del ejemplo publicado vía YAML. 78 tests + 370 subtests.
- **ADR**: [docs/adr/0013-orientacion-material-y-ortotropia.md](adr/0013-orientacion-material-y-ortotropia.md)
- **Spec**: [docs/specs/Orthotropic2D.md](specs/Orthotropic2D.md)
- **Archivo**: [solidum/materials/orthotropic_2d.py](../solidum/materials/orthotropic_2d.py)

---

## Elastic3D — elástico lineal isótropo 3D

- **Ley**: `σ = C · ε`, con `C` el tensor constitutivo isótropo 6×6 en notación Voigt 3D del proyecto `[xx, yy, zz, xy, yz, xz]` (ADR 0012, `Reglas.md §5`).
- **STRAIN_DIM**: 6.
- **Parámetros**: `E` (>0), `nu ∈ (-1, 0.5)`, `density` (opcional, ADR 0008).
- **Variables internas**: ninguna.
- **Tangente**: constante = `C`.
- **Hipótesis**: no aplican `plane_stress`/`plane_strain` en 3D — toda la deformación es activa.
- **Compatible con**: `Hex8`, `Tet4` (todos los sólidos 3D con `STRAIN_DIM = 6`).
- **Caveat de compatibilidad**: ABAQUS usa orden Voigt `[11, 22, 33, 12, 13, 23]` (permutación `yz ↔ xz` respecto al proyecto). Importar datos de ABAQUS requiere intercambiar los componentes 5↔6 una vez en el preprocesador.
- **Spec**: [docs/specs/Elastic3D.md](specs/Elastic3D.md)
- **Archivo**: [solidum/materials/elastic_3d.py](../solidum/materials/elastic_3d.py)

---

## IsotropicDamage1D — daño isótropo 1D con softening exponencial

- **Modelo**: daño escalar `d ∈ [0, DAMAGE_MAX]`, esfuerzo `σ = (1 − d) · E · ε`. Versión 1D de [`IsotropicDamage2D`](#isotropicdamage2d--daño-isótropo-2d-con-softening-exponencial).
- **Evolución del daño** (Kuhn-Tucker):
  - Deformación equivalente: `ε_eq = |ε|`.
  - Variable histórica: `κ = max(κ_old, ε_eq)`.
  - Si `κ ≤ κ_0` → `d = 0`. Si no: `d = 1 − (κ_0/κ) · exp(−α·(κ − κ_0))`, saturado en `DAMAGE_MAX`.
- **Tangente**: **algorítmica consistente** en carga activa con daño no saturado; **secante** `(1-d)·E` en descarga, sin daño activo o al saturar.
  - Fórmula consistente: `E_tan = -(1-d)·E·α·κ` — **negativa** durante toda la fase de softening (refleja la pendiente descendente σ-ε post-pico).
  - Derivación: de `(1-d)·E - E·ε·(∂d/∂κ)·sign(ε)` con `∂d/∂κ = (1-d)(1/κ + α)` y `sign(ε)·ε = |ε| = κ` en carga.
- **STRAIN_DIM**: 1 · **PRIMARY_STATE_VAR**: `'damage'` · **IS_SYMMETRIC**: `True` (la tangente escalar produce contribución elemental simétrica aunque pueda ser indefinida; el despachador algebraico ADR 0003 detecta no-PD y degrada Cholesky→LU automáticamente).
- **Parámetros**: `E`, `kappa_0` (umbral elástico), `alpha` (velocidad de degradación), `density` (opcional, ADR 0008).
- **Variables internas**: `kappa`, `damage`.
- **Admisibilidad (ADR 0006)**: `admissibility_scale = E · κ_0` — esfuerzo umbral inicial. Garantiza invariancia bajo cambio de unidades del check `f ≤ atol + rtol · escala`.
- **Limitaciones**: no distingue tracción/compresión en la activación del daño; control de carga global puede ser inestable tras el pico (requiere `ArcLengthSolver` para seguir la rama de softening).
- **Compatible con**: `Truss2D`, `Truss3D`, y como material de fibra de `FiberSection` (marcos Euler-Bernoulli con `section`, [ADR 0021](adr/0021-secciones-de-marco-y-seccion-por-fibras.md); en fibras, el ablandamiento se localiza en los puntos de Gauss sin regularizar, deuda #29 de STATUS). Los marcos con `material` + propiedades geométricas lo rechazan al construir (`IS_LINEAR_ELASTIC = False`).
- **Referencia**: ver `docs/specs/IsotropicDamage1D.md` y la hermana 2D para derivación detallada. Lemaitre & Chaboche, *Mechanics of Solid Materials*. Simó & Ju (1987, IJSS 23) marco de tangente consistente.
- **Archivo**: [solidum/materials/damage_1d.py](../solidum/materials/damage_1d.py)

---

## IsotropicDamage3D — daño isótropo 3D con softening exponencial

- **Modelo**: extensión 3D de `IsotropicDamage2D`. Esfuerzo nominal `σ = (1 − d) · C_e · ε` con `C_e` 6×6 isótropa 3D; daño escalar `d ∈ [0, DAMAGE_MAX]`. **Sin variantes de hipótesis** — en 3D todas las componentes son activas.
- **Deformación equivalente** (parámetro `equivalent_strain`, desde el 2026-09-29; Voigt 6D del proyecto). Las tres medidas dan `ε_eq = ε` en tracción uniaxial de esfuerzo, así que `κ_0 = f_t/E`:
  - `energy` (por defecto; Simó y Ju 1987): `ε_eq = √(εᵀ·C_e·ε / E)`. No distingue tracción de compresión.
  - `mazars` (Mazars 1986): `ε_eq = √(Σ⟨ε_i⟩₊²)` sobre las deformaciones principales. Sólo dañan las extensiones: compresión uniaxial de esfuerzo `ε_eq = √2·ν·|ε|`; compresión hidrostática, sin daño.
  - `modified_von_mises` (de Vree, Brekelmans y van Gils 1995), con `k = f_c/f_t ≥ 1` obligatorio (con k < 1 no dañaría en tracción triaxial): `ε_eq = (k−1)/(2k(1−2ν))·I₁ + 1/(2k)·√(((k−1)/(1−2ν))²·I₁² + 12k/(1+ν)²·J₂)`. Compresión uniaxial de esfuerzo `ε_eq = |ε|/k`.
  - Hasta el 2026-09-29 era la norma del tensor `√(ε:ε)`, retirada por no estándar y mal calibrada (`ε_eq = ε·√(1+2ν²)` en tracción uniaxial).
- **Evolución**: κ máxima histórica (Kuhn-Tucker `κ_{n+1} = max(κ_n, ε_eq)`); ley exponencial centralizada en `solidum.materials._softening.evaluate_exponential_damage` (compartida con `IsotropicDamage1D` e `IsotropicDamage2D`); saturación a `DAMAGE_MAX`.
- **Tangente**: **algorítmica consistente** en carga activa con daño no saturado; **secante** `(1-d)·C_e` en descarga, sin daño activo (`κ ≤ κ_0`) o al saturar.
  - Fórmula consistente: `C_alg = (1-d)·C_e − (1-d)·(1/κ + α) · (C_e·ε) ⊗ ∂ε_eq/∂ε`.
  - `∂ε_eq/∂ε`: energética `C_e·ε/(E·ε_eq)`; Mazars `ε₊/ε_eq` (parte positiva del tensor, `Σ⟨ε_i⟩₊·n_i⊗n_i`, en Voigt con componentes tensoriales; bien definida con principales repetidas); von Mises modificado por `∂I₁/∂ε` y `∂J₂/∂ε` (ver spec §7).
  - **Simétrica con `energy`** (`∂ε_eq/∂ε ∥ C_e·ε`, bit a bit en la implementación); no simétrica en general con `mazars` y `modified_von_mises`.
- **Relación con `IsotropicDamage2D`**: con cualquiera de las tres medidas, Damage2D es la **restricción exacta** de Damage3D — en deformación plana bajo `ε_zz = γ_yz = γ_xz = 0` y en tensión plana con `ε_zz = −ν/(1−ν)·(ε_xx + ε_yy)`: mismo `d`, mismo `κ`, mismas componentes en el plano y `σ_zz = 0` en tensión plana, en toda una historia de carga, descarga y recarga ([`test_damage_2d_3d_consistency.py`](../tests/test_damage_2d_3d_consistency.py)). Test cruzado `TestIsotropicDamage3DvsPlaneStrain` a **14 decimales en `d` y `κ`**, 10 decimales en σ.
- **STRAIN_DIM**: 6 · **PRIMARY_STATE_VAR**: `'damage'` · **IS_SYMMETRIC**: `False` en la clase (cota conservadora); la **instancia** lo pone a `True` con `energy` (el despachador algebraico ADR 0003 lo lee de la instancia; con `mazars` y `modified_von_mises` elige LU/Pardiso).
- **Parámetros**: `E` (>0), `nu` ∈ (-1, 0.5), `kappa_0` (>0), `alpha` (>0), `equivalent_strain` ∈ {`energy` (default), `mazars`, `modified_von_mises`}, `k` (>0, sólo y obligatorio con `modified_von_mises`), `density` (opcional, ADR 0008).
- **Variables internas**: `kappa`, `damage`. **Sin variables tensoriales** (a diferencia de los modelos plásticos): el daño es escalar, el historial es escalar.
- **Admisibilidad (ADR 0006)**: `admissibility_scale = E · κ_0` — idéntica al caso 1D/2D, constante respecto al estado.
- **Validación**: curva σ-ε analítica bajo confinamiento con las tres medidas ([`tests/validation/test_uniaxial_softening_damage_3d.py`](../tests/validation/test_uniaxial_softening_damage_3d.py)); valores de `ε_eq` frente a una referencia independiente, tangente por diferencias finitas y camino por lotes bit a bit ([`test_damage_equivalent_strain.py`](../tests/test_damage_equivalent_strain.py)).
- **Limitaciones**: un único daño escalar (el modelo de Mazars completo, con daños de tracción y compresión ponderados, queda fuera; aquí sólo su medida); sin restitución de rigidez al cerrar fisuras; sin regularización por longitud característica → mesh-dependency en régimen de ablandamiento (localización en una banda de elementos); la regularizada es `IsotropicDamageCrackBand3D`. Locking volumétrico en `Hex8`/`Tet4` con `ν` cercano a 0.5 → mismo régimen ya documentado para los demás materiales 3D, blindado por test del elemento.
- **Compatible con**: `Hex8`, `Tet4`.
- **Referencia**: ver `docs/specs/IsotropicDamage3D.md`. Simó & Ju (1987, IJSS 23) medida energética y tangente consistente; Mazars (1986, Eng. Fract. Mech. 25); de Vree, Brekelmans & van Gils (1995, Comput. Struct. 55); Lemaitre & Chaboche (1990); de Souza Neto, Perić & Owen (2008) §12.
- **Archivo**: [solidum/materials/damage_3d.py](../solidum/materials/damage_3d.py) (medidas en [solidum/materials/_equivalent_strain.py](../solidum/materials/_equivalent_strain.py))

---

## IsotropicDamage2D — daño isótropo 2D con softening exponencial

- **Modelo**: extensión 2D de `IsotropicDamage1D`. Esfuerzo nominal `σ = (1 − d) · C_e · ε`; daño escalar `d ∈ [0, DAMAGE_MAX]`.
- **Deformación equivalente** (parámetro `equivalent_strain`, desde el 2026-09-29): las mismas tres medidas que `IsotropicDamage3D`, evaluadas sobre el estado 3D asociado `[ε_xx, ε_yy, ε_zz, γ_xy, 0, 0]` con `ε_zz = −ν/(1−ν)·(ε_xx + ε_yy)` en tensión plana y `ε_zz = 0` en deformación plana:
  - `energy` (por defecto): `ε_eq = √(εᵀ·C_e·ε / E)` con la `C_e` plana del material (en tensión plana es `σ:ε` del 3D con `σ_zz = 0`).
  - `mazars`: `√(Σ⟨ε_i⟩₊²)` sobre las dos principales del plano (forma cerrada) y `ε_zz`.
  - `modified_von_mises` (con `k = f_c/f_t`): función de `I₁` y `J₂` del estado 3D asociado.
  - Las tres dan `ε_eq = ε` en tracción uniaxial de esfuerzo (`κ_0 = f_t/E`) y el 2D es la restricción exacta de `IsotropicDamage3D` en ambas hipótesis. Hasta el 2026-09-29 era la norma del tensor `√(ε:ε)` (retirada).
- **Evolución**: κ máxima histórica (Kuhn-Tucker `κ_n+1 = max(κ_n, ε_eq)`), ley exponencial `d(κ) = 1 - (κ_0/κ)·exp(-α(κ-κ_0))` para `κ > κ_0`, saturado a `DAMAGE_MAX`.
- **Tangente**: **algorítmica consistente** en carga activa con daño no saturado; **secante** `(1-d)·C_e` en descarga, sin daño activo (`κ ≤ κ_0`) o al saturar.
  - Fórmula consistente: `C_alg = (1-d)·C_e − (1-d)·(1/κ + α) · (C_e·ε) ⊗ ∂ε_eq/∂ε`; en Mazars y von Mises modificado la regla de la cadena por `ε_zz` añade `c_zz·∂ε_eq/∂ε_zz` a las componentes `xx` e `yy` (`c_zz = −ν/(1−ν)` o `0`).
  - **Simétrica con `energy`**; no simétrica en general con `mazars` y `modified_von_mises`. Recupera convergencia cuadrática del Newton global frente a la secante (que daba convergencia lineal).
- **STRAIN_DIM**: 3 · **PRIMARY_STATE_VAR**: `'damage'` · **IS_SYMMETRIC**: `False` en la clase; `True` en la instancia con `energy` (ADR 0003).
- **Parámetros**: `E`, `nu`, `kappa_0`, `alpha`, `hypothesis ∈ {'plane_stress' (default), 'plane_strain'}`, `equivalent_strain` ∈ {`energy` (default), `mazars`, `modified_von_mises`}, `k` (>0, sólo y obligatorio con `modified_von_mises`), `density` (opcional, ADR 0008).
- **Variables internas**: `kappa`, `damage`.
- **Admisibilidad (ADR 0006)**: `admissibility_scale = E · κ_0` — idéntica al caso 1D, el criterio de daño tiene el mismo umbral característico independientemente de la dimensión.
- **Limitación**: un único daño escalar (sin los daños separados de tracción y compresión del modelo de Mazars completo) y sin restitución de rigidez al cerrar fisuras. Sin regularización por longitud característica → mesh-dependency en régimen de ablandamiento (banda localizada en una fila de elementos); la regularizada es `IsotropicDamageCrackBand2D`.
- **Compatible con**: `Quad4`, `Tri3`, `Tri6`, `Quad8`, `Quad9`.
- **Referencia**: ver `docs/specs/IsotropicDamage2D.md`. Simó & Ju (1987, IJSS 23) medida energética y tangente consistente; Mazars (1986); de Vree, Brekelmans & van Gils (1995); Lemaitre & Chaboche (1990).
- **Archivo**: [solidum/materials/damage_2d.py](../solidum/materials/damage_2d.py) (medidas en [solidum/materials/_equivalent_strain.py](../solidum/materials/_equivalent_strain.py))

---

## IsotropicDamageCrackBand2D / IsotropicDamageCrackBand3D — daño isótropo con banda de grieta (fisuración distribuida del concreto)

- **Modelo**: variantes de `IsotropicDamage2D` e `IsotropicDamage3D` (que no cambian) para agrietamiento de concreto con fisuración distribuida. La velocidad de ablandamiento no es un dato: en cada punto de integración $\alpha(h) = 1/\bigl(G_f/(h\,f_t) - \kappa_0/2\bigr)$, con $\kappa_0 = f_t/E$ y $h$ la longitud característica que siembra el elemento, para que el punto disipe $G_f/h$ por unidad de volumen y la energía por unidad de área de grieta sea $G_f$ con cualquier malla (banda de grieta, Bažant y Oh 1983). Límite $h < h_\text{max} = 2EG_f/f_t^2$ (0.67 m en concreto usual); por encima, `ValueError` al construir el elemento.
- **Deformación equivalente**: `rankine` por omisión (nueva, $\varepsilon_\text{eq} = \langle\bar\sigma_I\rangle_+/E$ con el esfuerzo efectivo; nunca daña en compresión) o las tres del padre (`energy`, `mazars`, `modified_von_mises`, que con banda de grieta dañan en compresión con la $G_f$ de tracción). Los padres no admiten `rankine`.
- **Tope del daño**: `damage_max` propio, $1 - 10^{-6}$ por omisión (con el `DAMAGE_MAX = 0.999` del padre se perdía hasta el 27 % de $G_f$ en elementos de 5 mm).
- **Longitud característica**: la siembra el elemento sólido al construirse (`CHARACTERISTIC_LENGTH_FACTOR`, `CRACK_BAND_LOCALIZATION`): $h = \alpha\,c\,\Omega_e^{1/d}$ con $\Omega_e$ el área o el volumen. $c$ es el ancho de una banda de un elemento: 1 en cuadriláteros y hexaedros (`Quad4`, `Quad8`, `Quad9`, `Hex8`, `Hex20`, `Hex27`), $\sqrt2$ en triángulos (`Tri3`, `Tri6`; Rots 1988) y $6^{1/3}$ en tetraedros (`Tet4`, `Tet10`), fijados con la prueba de objetividad de la barra (con el $\sqrt A$ de Abaqus los triángulos disipaban $1.41\,G_fA$; usuario, 2026-11-11). $\alpha$ es la fracción del elemento que se ablanda (usuario, 2026-11-12): 1 en los lineales; en los cuadráticos, con gradiente, sólo se ablanda una parte de sus puntos de Gauss (Jirásek y Bauer 2012): $13/18$ en `Quad8` y `Quad9` con Gauss 3×3 (½ con 2×2); `Tri6` y los cuadráticos 3D sin factor establecido ($\alpha = 1$). Con un cuadrático Solidum avisa una vez y describe la limitación, sin recomendar un orden de elemento (usuario, 2026-11-12): la corrección sólo es fiable con la banda alineada con la malla, y con esfuerzo uniforme en el elemento, que se ablanda entero, sobrestima la energía ($G_f/\alpha$). Sin $\alpha$, `Quad8` y `Tri6` disipaban $0.69$–$0.80\,G_fA$ en la viga de Petersson (spec 2D §4). Un elemento que no la proporciona rechaza el material.
- **Integración** (`integration`): `implicit` (por omisión), con la tangente consistente del padre (simétrica sólo con `energy`), o `impl-ex` (Oliver, Huespe y Cante 2008): el daño del paso se extrapola de los dos últimos pasos confirmados, $\tilde\kappa = \kappa_n + r(\kappa_n - \kappa_{n-1})$ y $\tilde d = \max(\tilde d_n, d(\tilde\kappa))$, con tangente secante $(1-\tilde d)\mathbf C_e$, simétrica y definida positiva: el Newton converge en una iteración (más la de comprobación) y no se detiene en el ablandamiento. $r = \Delta\tau_{n+1}/\Delta\tau_n$ lo da el ensamblador con el pseudo-tiempo que declara el solver ([ADR 0034](adr/0034-pseudo-tiempo-de-los-solvers-incrementales.md)); fuera de un paso el daño queda congelado. Precio: el daño entra un paso tarde y el pico se sobrepasa si el paso es grueso (Van Vliet: +7.7 % con 0.5 µm, +0.8 % con 0.0625 µm).
- **STRAIN_DIM**: 3 / 6 · **PRIMARY_STATE_VAR**: `'damage'` · **STATE_SCHEMA**: `{kappa, damage, h, kappa_prev, damage_error}` (`damage_error` = indicador $|d(\kappa) - \tilde d|$ de IMPL-EX) · kernel por lotes con $h$ en la fila de estado y la razón de pseudo-tiempo en `batch_params` · `IS_SYMMETRIC` de la instancia: `True` con `energy` o con `impl-ex` · `uses_pseudo_time` con `impl-ex`.
- **Ley de ablandamiento** (`softening`, bloque 3b, 2026-11-24): `exponential` por omisión (en la deformación total, con $\alpha(h)$; usuario, Q13) u `hordijk` (Cornelissen, Hordijk y Reinhardt 1986; Hordijk 1991), escrita en la apertura de grieta: $\sigma/f_t = g(w/w_c)$ con $w = h\,d\,\kappa$, $w_c = 5.136\,G_f/f_t$ (el inverso exacto del área, el valor de DIANA; ATENA redondea a 5.14; usuario, Q12) y $d$ por un Newton local monótono. Límite más estricto, $h < 0.7382\,EG_f/f_t^2$ (0.25 m en concreto usual), por encima `ValueError` al construir el elemento (usuario, Q14). La exponencial no cambió (comparación bit a bit de 162 series antes y después).
- **Parámetros**: `E`, `nu`, `f_t`, `G_f`, `hypothesis` (2D), `equivalent_strain`, `k` (sólo con `modified_von_mises`), `damage_max`, `integration`, `softening`, `density`.
- **Clasificación (Reglas §1)**: estándar (variante de un material admitido; Abaqus *Concrete Damaged Plasticity* y *Brittle Cracking*, DIANA *Total Strain Crack Model*, Code_Aster `ENDO_ISOT_BETON`, OpenSees `ASDConcrete3D`, todos con regularización por energía de fractura y la longitud del elemento). Spec aprobada por el usuario el 2026-11-11; IMPL-EX en el programa principal por decisión del usuario (Code_Aster `METHODE='IMPLEX'`, OpenSees `ASDConcrete3D -implex`; no consta en los textos de la lista). Ley de Hordijk en el programa principal por decisión del usuario (2026-11-24, Q16): criterio (ii) por DIANA (`HORDYK`, en la grieta fija multidireccional, la Total Strain Crack y las interfaces); criterio (i) sólo por la familia (de Borst et al. 2012, pp. 187–189: banda de grieta con una ley esfuerzo–apertura cualquiera; ningún texto de la lista trae la ecuación).
- **Validación**: energía exacta en el punto material; barra en tracción con una columna debilitada: $D/(G_fA) = 0.996$–$0.999$ con 5 a 40 elementos (`Quad4`, `Tri3`, `Hex8`, `Tet4`) y la misma rama posterior al pico, también con IMPL-EX y paso de 0.125 µm. Con $\nu = 0.2$ la banda, confinada lateralmente por los vecinos que se descargan, disipa $(1-\nu^2)G_fA$ en todas las mallas. IMPL-EX: primer orden en el paso en el quiebre del inicio del daño y segundo donde $\kappa$ es suave ([`test_damage_crack_band_implex.py`](../tests/test_damage_crack_band_implex.py)). Ensayo de tracción de Van Vliet con todo el concreto agrietable ([`test_crack_band_van_vliet.py`](../tests/validation/test_crack_band_van_vliet.py)): pico 26.5 / 26.9 kN con dos mallas, energía final $0.98\,(1-\nu^2)G_fA$, IMPL-EX a 0.9 % de la implícita con paso fino. Ley de Hordijk (bloque 3b, 2026-11-24): punto material exacto y tangente a diferencias finitas en los cuatro materiales ([`test_crack_band_hordijk.py`](../tests/test_crack_band_hordijk.py)); barra con 0.9985–0.9993·$G_fA$ y la misma curva en tres mallas; viga de Petersson con los modelos 1 y 2 validada (pico a 0.66 % entre mallas, curva a ≤ 1.3 % del pico; pico 6.5–6.7 % más bajo que con la exponencial y más carga en la cola; `informes/reportes/reporte_hordijk_petersson_2026-11-24.pdf`).
- **Limitaciones medidas** (spec 2D §10): (1) daño escalar, sin cierre unilateral: en estructuras con cortante degrada la biela comprimida que cruza la banda; en la viga SEN de Schlangen con mallas finas la banda baja vertical y disipa 1.54 y 1.98·$G_f t L$ ($h/4$, $h/8$): no objetiva (2026-11-11); (2) sesgo de malla: la banda sigue las líneas de la malla; en una viga entallada a flexión con mallas no estructuradas, $D/(G_fA)$ = 0.92–1.45 (error medio 16 %, máximo 45 %; alineada, 1.015–1.038); el ancho según la orientación de la grieta se estudió y se cerró sin programar (bloque 3, 2026-11-23: no quita la dependencia, que es cinemática); (3) modo mixto (panel en L, 2026-11-18): pico objetivo (2.7 %), carga del ablandamiento a 26 % entre mallas; (4) la banda confinada lateralmente por sus vecinos disipa $(1-\nu^2)\,G_f$ por unidad de área (0.96 con ν = 0.2, igual en todas las mallas), aceptado y documentado sin corregir por decisión del usuario (spec, Diálogo 2026-11-11); con integración implícita el Newton puede necesitar bisecciones o detenerse en el ablandamiento (IMPL-EX lo evita a cambio de pasos pequeños cerca del pico); el control adaptativo del paso con el indicador de IMPL-EX queda fuera.
- **Compatible con**: `Tri3`, `Quad4`, `Tri6`, `Quad8`, `Quad9` (2D); `Hex8`, `Tet4`, `Hex20`, `Hex27`, `Tet10` (3D).
- **Referencia**: `docs/specs/IsotropicDamageCrackBand2D.md` y `IsotropicDamageCrackBand3D.md`. Bažant y Oh (1983); Hillerborg, Modéer y Petersson (1976); Rots (1988); Oliver (1989); Oliver, Huespe y Cante (2008, IMPL-EX).
- **Archivo**: [solidum/materials/damage_crack_band_2d.py](../solidum/materials/damage_crack_band_2d.py), [solidum/materials/damage_crack_band_3d.py](../solidum/materials/damage_crack_band_3d.py) (común en [solidum/materials/_crack_band.py](../solidum/materials/_crack_band.py))

---

## TensionCompressionDamage2D / TensionCompressionDamage3D — daño de tracción y de compresión con cierre de grieta (modelo 2 del concreto)

- **Modelo**: dos daños escalares sobre la partición espectral del esfuerzo efectivo (Faria, Oliver y Cervera 1998): $\boldsymbol\sigma = (1-d^+)\,\bar{\boldsymbol\sigma}^+ + (1-d^-)\,\bar{\boldsymbol\sigma}^-$, $\bar{\boldsymbol\sigma} = \mathbf C_e:\boldsymbol\varepsilon$, sin deformaciones plásticas (descarga secante). Una grieta cerrada recupera toda la rigidez en compresión. En 2D, partición del estado 3D asociado (esfuerzo plano: $\bar\sigma_{zz} = 0$; deformación plana: $\bar\sigma_{zz}$ entra en la partición); los dos casos son la restricción exacta del 3D.
- **Tracción**: Rankine sobre el esfuerzo efectivo con la banda de grieta, la siembra de $h$, el $h_\text{max}$ y el tope de `IsotropicDamageCrackBand2D/3D`; en tracción uniaxial (esfuerzo plano y 3D) la respuesta es exactamente la del modelo 1.
- **Compresión (opcional, `f_c` y `G_c`)**: Drucker-Prager sobre $\bar{\boldsymbol\sigma}^-$ normalizado a la compresión uniaxial ($\beta = f_{bc}/f_c$, 1.16 por omisión, $\beta \ge 1$) y parábola de Feenstra (DIANA) con la rama descendente de área $G_c/h$, sin el límite de DIANA para elementos grandes (usuario, 2026-11-17). Compresión hidrostática sin daño. Sin `f_c`, compresión elástica.
- **Integración** (`integration`): `implicit` o `impl-ex` (los dos daños extrapolados, ADR 0034); con `impl-ex` el material no es lineal dentro del paso y el Newton itera con la tangente de daño fijo (2–3 resoluciones por paso). Tangente no simétrica con $\nu \ne 0$ (`IS_SYMMETRIC = False`).
- **STRAIN_DIM**: 3 / 6 · **PRIMARY_STATE_VAR**: `'damage_t'` · **STATE_SCHEMA**: `{kappa_t, kappa_c, damage_t, damage_c, h, kappa_t_prev, kappa_c_prev, damage_error}` · kernel por lotes · `uses_pseudo_time` con `impl-ex`.
- **Parámetros**: `E`, `nu` ($0 \le \nu < 0.5$), `f_t`, `G_f`, `f_c`, `G_c`, `beta`, `hypothesis` (2D), `integration`, `softening` (ley de $d^+$, como el modelo 1), `damage_max`, `density`.
- **Clasificación (Reglas §1)**: programa principal (usuario, 2026-11-18, Q5). Criterio (ii): OpenSees `ASDConcrete3D` usa la misma partición del esfuerzo efectivo (con otros criterios de daño). Criterio (i) cumplido **por la familia, no por la forma (a)**: de Souza Neto, Perić y Owen (2008, §12.6) tratan el cierre de grieta con partición espectral del esfuerzo, con un solo daño y un factor de cierre (Ladevèze y Lemaitre); la forma (a) no aparece en los ocho textos.
- **Validación** (escalera con `validador-solidum`; spec 2D, §Implementación): punto material exacto y tangente a diferencias finitas; barra en tracción en los diez sólidos y en compresión ($1.0000\,G_c A$ desde el pico de la banda con $\nu = 0$; Quad8/Quad9, $G_c A/\alpha$); viga de Petersson en modo I (pico a 0.70 % entre mallas, curva a ≤ 0.9 % del pico, $W/(G_FA)$ = 0.997–1.002); ensayo de Van Vliet (pico 26.49 / 26.53 kN entre mallas, $D = 0.981\,(1-\nu^2)\,G_fA$); viga SEN de Schlangen (banda diagonal; entre $h/4$ y $h/8$, criterio del usuario: pico 39.8 / 39.2 kN, $D/(G_ftL)$ = 0.845 / 0.858, residuo del balance ≤ 0.91 %; con las mallas gruesas, pico a 5.4 % y residuo 5.6 %); panel en L de Winkler, a medias (abajo). Spec `validated` el 2026-11-23.
- **Limitaciones medidas** (spec 2D §10): (1) **modo mixto, ablandamiento no objetivo**: con $d^+ = 1$ la ley no transmite nada mientras el deslizamiento de la banda sea menor que $2\sqrt\nu/(1-\nu)$ veces su apertura; por encima transmite cortante y compresión, también normal a la grieta abierta (bloqueo de esfuerzos; la ley (a) lo desplaza, no lo quita). Panel en L: pico a 2.8 % entre mallas, carga en $\delta$ = 1 mm a 76 % (modelo 1: 26 %); (2) sin potencial con $\nu \ne 0$: trabajo de los dos signos en ciclos cerrados con daño fijo (mediana 2–6 %), balance a < 1 % en carga monótona; (3) la compresión paralela a una grieta abierta se pierde con un umbral que depende de $h$; (4) compresión: el trabajo total incluye el daño antes del pico (1.064–1.116·$G_c A$ en la barra; tiende a 1.046); con $\nu = 0.2$ y malla fina el aplastamiento de una barra no localiza; el factor 13/18 de Quad8/Quad9 se aplica también a la compresión (H1, pendiente de decisión del usuario; hoy se aplica); (5) la compresión no se ha puesto a prueba en una estructura (Petersson y panel en L no la activan); (6) **viga SEN: la bajada queda por debajo del ensayo** (CMSD 0.10 mm: 3.7 kN frente a 11.6; los tres ensayos, 9.0–15.2), como las simulaciones publicadas sin cortante a través de la grieta (ninguna reproduce la cola más allá de 0.1 mm; `informes/bibliotecario/busqueda_sen_cola_2026-11-23.md`); la carga y los datos del material no lo explican (medido); el cortante a través de la grieta es del modelo 3; (7) sin plasticidad, sin acoplamiento entre los daños, sin recuperación parcial del cortante al cerrar.
- **Compatible con**: `Tri3`, `Quad4`, `Tri6`, `Quad8`, `Quad9` (2D); `Hex8`, `Tet4`, `Hex20`, `Hex27`, `Tet10` (3D).
- **Referencia**: `docs/specs/TensionCompressionDamage2D.md` y `TensionCompressionDamage3D.md`. Faria, Oliver y Cervera (1998); Feenstra (1993); Carol y Willam (1996); de Souza Neto, Perić y Owen (2008, §12.6).
- **Archivo**: [solidum/materials/damage_tension_compression_2d.py](../solidum/materials/damage_tension_compression_2d.py), [solidum/materials/damage_tension_compression_3d.py](../solidum/materials/damage_tension_compression_3d.py) (común en [solidum/materials/_tension_compression.py](../solidum/materials/_tension_compression.py) y [solidum/materials/_spectral_split.py](../solidum/materials/_spectral_split.py))

---

## FixedSmearedCrack2D — grieta distribuida fija con retención de cortante (modelo 3 del concreto)

> **No validado: sobrestima vigas con entalla en modo I** (limitación documentada por decisión del usuario, 2026-11-25; abajo).

- **Modelo**: descomposición de la deformación en la del concreto entre grietas (elástico isótropo, Poisson entero) y la de la grieta, $\boldsymbol\varepsilon = \boldsymbol\varepsilon^{co} + \mathbf N\,\mathbf e^{cr}$ (Rots 1988; de Borst et al. 2012, §6.8.1). La grieta se forma cuando el esfuerzo principal mayor alcanza $f_t$ y su dirección queda **fija**; después puede formarse una segunda grieta perpendicular. Banda de grieta: apertura $w = h\,e_{nn}$ y deslizamiento $s = h\,\gamma_{nt}$ con la $h$ sembrada por el elemento (la de los modelos 1 y 2).
- **Ley normal**: exponencial en $w$ (por omisión) o Hordijk (`softening`); descarga secante hacia el origen; grieta cerrada con $w = 0$. Límite de $h$: $h < \ell_{ch}/(1+\nu)$ (exponencial) o $0.738\,\ell_{ch}/(1+\nu)$ (Hordijk), `ValueError` por encima.
- **Cortante de la grieta**: $\tau_{nt} = k_s\,s$ con $k_s = f(w_\text{max})/(2\,w_\text{max})$, ligada a la apertura y sin parámetro; con una grieta es exactamente la retención «por daño» de DIANA (Slobbe 2015, ec. 2.14); objetiva por construcción. Dos grietas: flexibilidades en serie.
- **Compresión (opcional, `f_c` y `G_c`)**: el daño de compresión del modelo 2 sobre el concreto entre grietas (Drucker-Prager, parábola de Feenstra con $G_c/h$); la compresión paralela a una grieta abierta se conserva completa. Sin `f_c`, compresión elástica.
- **Integración** (`integration`): `implicit` (tangente consistente no simétrica) o `impl-ex` (aperturas máximas y $\kappa^-$ extrapolados, ADR 0034; tangente secante, simétrica sin aplastamiento).
- **STRAIN_DIM**: 3 · **PRIMARY_STATE_VAR**: `'damage_n'` · **STATE_SCHEMA**: `{cracked, theta, w_max_n, w_max_t, w_n, w_t, slip, damage_n, damage_t, kappa_c, damage_c, h, w_max_n_prev, w_max_t_prev, kappa_c_prev, damage_error}` · kernel por lotes · `uses_pseudo_time` con `impl-ex`.
- **Parámetros**: `E`, `nu`, `f_t`, `G_f`, `hypothesis` (`plane_stress` por omisión o `plane_strain`), `softening`, `f_c`, `G_c`, `beta`, `damage_max`, `integration`, `density`.
- **Clasificación (Reglas §1)**: programa principal. Criterio (i): de Borst, Crisfield, Remmers y Verhoosel (2012), §6.8.1. Criterio (ii): DIANA (Total Strain Crack Model fijo), Abaqus (concrete smeared cracking, brittle cracking), ANSYS (SOLID65).
- **Verificación**: `teorico-solidum`, bloques 1 y 2 (sí al commit): σ y tangente al redondeo frente a un prototipo independiente; mutaciones 20/20 y 34/37 (las 3 restantes, cubiertas por pruebas nuevas). Barra en tracción en los cinco sólidos 2D: $D = G_f A$ a ±1 %, también con $\nu = 0.2$ en deformación plana (sin el factor $1-\nu^2$ del modelo 1); barra en compresión igual al modelo 2.
- **Limitación medida — sobrestimación en modo I** (spec §10, 2026-11-25): junto a la punta de la banda el estado de esfuerzos al nacer la grieta es casi equibiaxial y la dirección principal está mal condicionada; las grietas fijas nacen inclinadas (|θ| medio 17–33°), y con la retención de cortante y la segunda grieta disipan de más. No depende del elemento ni de la integración y no se quita al refinar. Viga de Petersson: pico 868.6 / 928.4 / 908.0 N (6.6 % entre mallas) frente a 746–750 N de los modelos 1 y 2; $D(8\text{ mm}) = 2.4$–$2.9\,G_F A$. Viga de Slobbe (2015): +11.5 % (Quad8 3×3) y +15 % (Quad4) en el pico, +39 % en la carga a 0.3 mm con Quad8; el modelo 1 coincide con Slobbe. Van Vliet: objetivo entre mallas, $D = 1.14\,G_f A$ a 1.2 mm. Publicado: Rots et al. 1985 (misma viga; usan β ≈ 0), Rots 1988 p. 81, Rots y Blaauwendraad 1989 §5.2. Panel en L y viga SEN sin correr.
- **Otras limitaciones** (spec §10): reconstrucción del esfuerzo en direcciones inclinadas sin grieta nueva; bloqueo por compatibilidad entre elementos; sesgo direccional de la malla; con aplastamiento, sin unicidad garantizada del problema local sobre concreto aplastado con grietas inclinadas; heredadas del modelo 2 en compresión.
- **Compatible con**: `Tri3`, `Quad4`, `Tri6`, `Quad8`, `Quad9`.
- **Referencia**: `docs/specs/FixedSmearedCrack2D.md`. Rots (1988); Rots, Nauta, Kusters y Blaauwendraad (1985); de Borst y Nauta (1985); de Borst et al. (2012, §6.8.1); Slobbe (2015); DIANA Theory 10.4 §46.5.
- **Archivo**: [solidum/materials/fixed_smeared_crack_2d.py](../solidum/materials/fixed_smeared_crack_2d.py)

---

## Elastoplastic1D — plasticidad J2 1D con endurecimiento isótropo lineal

- **Modelo**: plasticidad asociativa con criterio `f = |σ_trial| − (σ_y + H·α) ≤ 0`.
- **Algoritmo**: return mapping clásico 1D.
  - Predictor elástico: `σ_trial = E · (ε − ε_p_old)`.
  - Corrector: `Δγ = f / (E + H)`, `σ = σ_trial − Δγ·E·sign(σ_trial)`.
  - Tangente algorítmica consistente: `E_t = E·H / (E + H)`.
- **STRAIN_DIM**: 1 · **PRIMARY_STATE_VAR**: `'alpha'`.
- **Parámetros**: `E`, `sigma_y` (fluencia inicial), `H` (módulo de endurecimiento; 0 = perfectamente plástico).
- **Variables internas**: `eps_p` (deformación plástica), `alpha` (acumulada equivalente).
- **Admisibilidad (ADR 0006)**: `admissibility_scale = σ_y + H · α` — fluencia corriente (adaptativa al endurecimiento). El check `f ≤ atol + rtol · escala` se hace contra la superficie de fluencia *en el estado de entrada del paso*.
- **Compatible con**: `Truss2D`, `Truss3D` (y sus corotacionales), y como material de fibra de `FiberSection`: plasticidad distribuida en la sección de los marcos Euler-Bernoulli con `section` ([ADR 0021](adr/0021-secciones-de-marco-y-seccion-por-fibras.md)). Los marcos con `material` + propiedades geométricas lo rechazan al construir (`IS_LINEAR_ELASTIC = False`); hasta el 2026-09-29 lo aceptaban y su `E_t` axial escalaba toda la rigidez local, con flectores incorrectos.
- **Referencia**: Simo & Hughes, *Computational Inelasticity*, cap. 1.
- **Spec**: [docs/specs/Elastoplastic1D.md](specs/Elastoplastic1D.md)
- **Archivo**: [solidum/materials/plastic_1d.py](../solidum/materials/plastic_1d.py)

---

## CableMaterial1D — cable axial 1D con elasticidad unilateral

- **Ley**: `σ = E·ε` si `ε > 0`; `σ = 0` si `ε ≤ 0` (sin rigidez en compresión).
- **Clasificación (Reglas §1)**: estándar, por decisión del usuario del 2026-09-30. El criterio no decidía: los textos de la lista sólo cubren la barra elástica base, pero el material de sólo tracción está en ANSYS (`LINK180`), Abaqus (`*NO COMPRESSION`) y OpenSees (`Elastic` con `Eneg = 0`).
- **STRAIN_DIM**: 1.
- **Parámetros**: `E` (módulo de Young en tracción, estrictamente positivo).
- **Variables internas**: ninguna (respuesta memoryless: la rigidez depende solo del signo instantáneo de `ε`).
- **Tangente**: `E_t = E` en tracción (`ε > 0`), `E_t = 0` en compresión o con el cable flojo (`ε ≤ 0`).
- **Implicación numérica**: la rigidez tangente colapsa a cero cuando el cable se afloja, lo que requiere precondicionamiento o regularización en el solver para no degenerar la matriz global. El uso típico es a través del elemento `Cable2DCorot`/`Cable3DCorot`, que detecta la situación y la maneja correctamente.
- **Compatible con**: `Cable2DCorot`, `Cable3DCorot`.
- **Referencia**: ver `docs/specs/CableMaterial1D.md`.
- **Archivo**: [solidum/materials/cable_1d.py](../solidum/materials/cable_1d.py)

---

## ManderConcrete1D — concreto uniaxial de daño-plasticidad con datos de Mander

- **Clase de modelo**: fenomenológico, con estructura de daño-plasticidad 1D; nivel material. Los datos son de Mander, Priestley y Park (1988); la descarga y la recarga las da el marco de daño-plasticidad, no las reglas curvas de Mander.
- **Compresión**: envolvente de Popovics con la resistencia y la deformación de pico del material (`fc`, `eps_c`), hasta `eps_cu`; después, una recta hasta cero en `eps_sp` (recubrimiento) o caída a cero (núcleo, `eps_sp = eps_cu`).
- **Descarga y recarga**: rectas con rigidez `(1 − d)·E` hacia la deformación plástica del punto focal de Mander (ecs. 31–34); sin lazos en los ciclos parciales. Por construcción, `0 ≤ e_p ≤ e_m` y la rigidez de descarga no supera `E`.
- **Tracción**: lineal hasta `ft` y recta hasta cero en `eps_tu` (o con `G_f`), medida desde la deformación plástica de compresión; descarga secante; al cerrarse la grieta, la rigidez de compresión se recupera por completo; la compresión previa degrada la tracción por el factor de Mander `φ = max(0, 1 − e_p/eps_c)` (ecs. 42–45, con la errata de la condición corregida).
- **Regularización opcional** ([ADR 0028](adr/0028-longitud-caracteristica-del-punto-de-integracion.md)): con `G_f` (tracción, `ε_tu = 2·G_f/(ft·h)`) o `G_fc` (compresión: la rama posterior al pico se estira para que su área valga `G_fc/h`), con la longitud característica `h` del punto: `L` en barras, `w_g·L` en marcos con sección. `h ≥ 2·G_f·E/ft²` se rechaza al construir el elemento.
- **Confinamiento**: `solidum.materials.concrete_confinement` — `mander_confined_concrete` (sección circular con la ec. 29 de Mander; rectangular con la aproximación de Chang y Mander 1994, presiones iguales o distintas), `confinement_effectiveness_circular/rectangular` (`k_e`, ecs. 14, 15, 22), `mander_elastic_modulus` (`5000·√f'c` MPa) y `fib_fracture_energy` (`G_F = 73·f_cm^0.18` N/m). El material acepta `confinement={...}` (también en el YAML).
- **STRAIN_DIM**: 1 · **PRIMARY_STATE_VAR**: `'eps_cmax'`.
- **Parámetros**: `fc`, `eps_c`, `E`, `eps_cu` (o `confinement`); opcionales `eps_sp`, `ft` (0: sin tracción), `eps_tu` o `G_f`, `G_fc`, `density`.
- **Variables internas**: `eps_cmax` (máxima compresión), `eps_tmax` (máxima tracción desde el origen desplazado), `h` (longitud característica, fija).
- **Uso**:
  - En concreto reforzado, la rama de tracción representa la rigidez del concreto entre grietas, que fija el refuerzo y no el tamaño del elemento: conviene darla con `eps_tu` (de 5 a 20 veces `ft/E`) y regularizar sólo la compresión con `G_fc`. Con `G_f` la respuesta antes del pico dependería de la malla (medido: 5 % con 4 elementos frente a 16).
  - `G_f` es para concreto simple o con cuantía menor que la mínima: la barra a tracción regularizada da la misma curva con 2, 4, 8 y 16 elementos, a precisión de máquina.
  - Con acero de poco endurecimiento, la pérdida de la rigidez entre grietas tras la fluencia puede hacer bajar el momento de la sección y localizar: con elementos cortos, la curva global retrocede y el control de desplazamiento no la sigue.
  - En transitorios, `line_search=True`: el cierre de una grieta es un quiebre de la rigidez y el Newton puro puede rebotar entre las dos ramas.
- **Validación**: momento–curvatura contra una integración independiente (< 0.1 %); voladizo de concreto reforzado hasta el pico (≤ 2 % con 16 elementos); objetividad de malla (barra a tracción con `G_f`: exacta; voladizo después del pico con `eps_tu` + `G_fc`: 1.9 % entre 8 y 16 elementos, 7.1 % con 4, malla más gruesa que la rótula plástica); ciclos de amplitud creciente; transitorio con disipación del material no negativa y no decreciente; YAML idéntico a Python. Prueba común de la familia uniaxial (`tests/test_uniaxial_family.py`): energía y tangente de todo material 1D.
- **Compatible con**: `Truss2D`, `Truss3D` (y sus corrotacionales) y como material de fibra de `FiberSection`.
- **Clasificación (Reglas §1)**: estándar (usuario, 2026-11-09): Paulay y Priestley (1992, §3.2.2); OpenSees `Concrete04`/`Concrete02`, Abaqus *Concrete Damaged Plasticity*.
- **Spec**: [docs/specs/ManderConcrete1D.md](specs/ManderConcrete1D.md)
- **Archivo**: [solidum/materials/concrete_1d.py](../solidum/materials/concrete_1d.py), [solidum/materials/concrete_confinement.py](../solidum/materials/concrete_confinement.py)

---

## DruckerPrager3D — plasticidad friccional cohesivo-friccional 3D

- **Modelo**: cono circular suave de Mohr-Coulomb 3D con cohesión y fricción interna. Criterio `f = √J₂ + η_f·I₁ − k(α) ≤ 0` con `k(α) = k_0 + H·α` (endurecimiento isótropo lineal del radio del cono `k`, con `α` el multiplicador plástico acumulado `γ`; no de la cohesión `c`). **Sin variantes de hipótesis** — en 3D todas las componentes son activas.
- **Calibraciones disponibles** (3D):
  - `outer_cone` (default): η_f = 2·sin(φ)/[√3·(3 - sin(φ))], k_0 = 6·c_0·cos(φ)/[√3·(3 - sin(φ))]. Circunscribe Mohr-Coulomb en el meridiano de compresión triaxial.
  - `inner_cone`: η_f = 2·sin(φ)/[√3·(3 + sin(φ))], k_0 = 6·c_0·cos(φ)/[√3·(3 + sin(φ))]. Inscribe MC en el meridiano de extensión triaxial.
  - **No incluye `plane_strain_matched`** (existente en DP2D): esa calibración es 2D-only por construcción — MC en 3D depende del ángulo de Lode y no admite coincidencia circular global. El constructor rechaza explícitamente esa variante con mensaje claro.
- **Plasticidad no asociada por defecto**: ángulo de dilatancia `ψ` parámetro independiente, default `ψ = φ` (asociada). Para `ψ ≠ φ` la tangente algorítmica es **asimétrica** → el despachador algebraico ADR 0003 elige LU.
- **Algoritmo — dos ramas cerradas con detección automática**:
  - **Return regular** (cone surface): `Δγ = f_trial / (G + 9K·η_f·η_g + H_k)`, dirección desviadora invariante bajo carga radial. Tangente algorítmica `C_alg = K·v⊗v + 2G·(1-β)·I_dev + 4G·β·n̂⊗n̂ - (1/A)·b_g⊗b_f` con `n̂` y `b_f, b_g` en Voigt 6D tensorial. Idéntica estructura algebraica al kernel 2D, solo extendida a 6 componentes activas.
  - **Return al ápice** (vértice hidrostático): `Δγ_apex = (I_1_trial·η_f - k(α))/(9K·η_f·η_g + H_k)`, σ_n+1 = (k/(3η_f))·I puramente hidrostático en las tres componentes diagonales. Tangente reducida `(K·H_k/(9K·η_f·η_g + H_k))·v⊗v` (sin rigidez desviadora). Piso de la tangente `K·1e-6·v⊗v` cuando `H_k/(9K·η_f·η_g + H_k) < 1e-6`, es decir, en todo retorno al ápice con `H_k = 0` (perfectamente plástico): regularización de la tangente, no cambia σ ni el estado. Con `ψ = 0`, un punto más allá del ápice que el retorno regular no alcanza no tiene esfuerzo admisible (con `H > 0`, sólo una solución formal con desviador nulo, que no se adopta): el iterado no es admisible y el paso se repite más corto; si la bisección llega a su piso, el análisis se detiene con la causa (ADR 0049 punto 11).
  - Detección regular ↔ apex: si tras `Δγ_regular` resulta `√J₂_new < 0` → cae en apex; cambia a la fórmula apex.
- **Relación con `DruckerPrager2D` plane_strain**: DP2D plane_strain con `variant='outer_cone'` (o `'inner_cone'`) es la restricción de DP3D bajo `ε_zz = γ_yz = γ_xz = 0`. Test cruzado `TestDruckerPrager3DvsPlaneStrain` blindado a 10 decimales sobre `σ_xx, σ_yy, σ_xy, α` y componentes plásticas planas; las componentes 3D ausentes en plane strain (`ε^p_yz, ε^p_xz`) permanecen nulas en DP3D.
- **STRAIN_DIM**: 6 · **PRIMARY_STATE_VAR**: `'alpha'` · **IS_SYMMETRIC**: `False` declarativo (override por instancia a `True` cuando `ψ = φ`, asociada).
- **Parámetros** (físicos):
  - `E`, `nu`: elásticos (`ν ∈ (-1, 0.5)` estricto).
  - `cohesion`: cohesión inicial `c_0` (esfuerzo, >0).
  - `phi_deg`: ángulo de fricción interna (grados, `0 ≤ φ < 90`).
  - `psi_deg`: ángulo de dilatancia (grados, `0 ≤ ψ ≤ φ`; default `φ` ⇒ asociada).
  - `H` (≥0, default 0): módulo de endurecimiento `dk/dγ` del radio del cono respecto del multiplicador plástico acumulado. No es `dc/dε̄ᵖ`: desde la parametrización `c(ε̄ᵖ)` de de Souza Neto et al. (2008, §8.3), `H = ξ²·H_c` con `ξ = k_0/c_0` de la calibración.
  - `variant`: `'outer_cone'` (default) o `'inner_cone'`.
  - `density` (opcional, ADR 0008).
- **Variables internas**: `eps_p` (6 componentes Voigt 6D con cortantes tensoriales `[xx, yy, zz, xy, yz, xz]`), `alpha` (multiplicador plástico acumulado, adimensional). **Invariante cinemático**: `tr(ε^p) = 3·η_g·α` en cualquier estado plástico (distinto de J2 donde `tr(ε^p) = 0`).
- **Admisibilidad (ADR 0006)**: `admissibility_scale = k(α) = k_0 + H·α`.
- **Limitaciones declaradas** (`out_of_scope` en spec): MC con aristas (pirámide hexagonal — DP no captura efectos de Lode angle, diferencia hasta 15-20% en frontera fuera de los meridianos puros), variantes con dependencia explícita del Lode angle (Matsuoka-Nakai, Lade-Duncan), endurecimiento por fricción/dilatancia, endurecimiento cinemático, cap-cone, ablandamiento (`H<0` requiere regularización), grandes deformaciones. Locking volumétrico en `Hex8`/`Tet4` cuando `ψ > 0` (flujo dilatante) + `ν` moderado-alto — mismo régimen ya documentado para `Elastic3D`/`VonMises3D`, sin mitigación implementada.
- **Compatible con**: `Hex8`, `Tet4`.
- **Referencia**: ver `docs/specs/DruckerPrager3D.md`. Drucker & Prager (1952). Simó & Hughes (1998) §6 (cone plasticity, apex return). de Souza Neto, Perić & Owen (2008) §8 (calibraciones outer/inner 3D, tangentes algorítmicas detalladas).
- **Archivo**: [solidum/materials/drucker_prager_3d.py](../solidum/materials/drucker_prager_3d.py)

---

## DruckerPrager2D — plasticidad friccional cohesivo-friccional 2D plane strain

- **Modelo**: cono circular suave de Mohr-Coulomb con cohesión y fricción interna. Criterio `f = √J₂ + η_f·I₁ − k(α) ≤ 0` con `k(α) = k_0 + H·α` (endurecimiento isótropo lineal del radio del cono `k`, con `α` el multiplicador plástico acumulado `γ`; no de la cohesión `c`).
- **Hipótesis**: solo `plane_strain` en esta entrega. `plane_stress` declarado *out-of-scope* (proyección con σ_zz=0 acoplada a flujo dilatante es notoriamente delicada).
- **Plasticidad no asociada por defecto**: ángulo de dilatancia `ψ` parámetro independiente, default `ψ = φ` (asociada). Para `ψ ≠ φ` la tangente algorítmica es **asimétrica** → `IS_SYMMETRIC = False`.
- **Calibración con Mohr-Coulomb** (variant):
  - `plane_strain_matched` (default): η_f = tan(φ)/√(9 + 12tan²(φ)), k_0 = 3c_0/√(9 + 12tan²(φ)). Coincide exactamente con MC en plane strain.
  - `outer_cone`: η_f = 2·sin(φ)/[√3·(3 - sin(φ))]. Circunscribe MC.
  - `inner_cone`: η_f = 2·sin(φ)/[√3·(3 + sin(φ))]. Inscribe MC.
- **Algoritmo — dos ramas cerradas con detección automática**:
  - **Return regular** (cone surface): `Δγ = f_trial / (G + 9K·η_f·η_g + H)`, dirección desviadora preservada. Tangente algorítmica `C_alg = K·v⊗v + 2G·(1-β)·I_dev + 4G·β·n̂⊗n̂ - (1/A)·b_g⊗b_f` con `β = G·Δγ/√J₂_trial`, `b_g = 2G·n̂ + 3K·η_g·v`, `b_f = 2G·n̂ + 3K·η_f·v`.
  - **Return al ápice** (vértice del cono, zona puramente hidrostática): `Δγ_apex = (I₁_trial·η_f - k(α))/(9K·η_f·η_g + H)`, σ_n+1 = (k/3η_f)·I puramente hidrostático. Tangente reducida a `K·H/(9K·η_f·η_g + H) · v⊗v` (simétrica, sin rigidez desviadora). Piso de la tangente `K·1e-6·v⊗v` cuando `H/(9K·η_f·η_g + H) < 1e-6`, es decir, en todo retorno al ápice con `H = 0` (perfectamente plástico): regularización de la tangente, no cambia σ ni el estado. Con `ψ = 0`, un punto más allá del ápice que el retorno regular no alcanza no tiene esfuerzo admisible (con `H > 0`, sólo una solución formal con desviador nulo, que no se adopta): el iterado no es admisible y el paso se repite más corto; si la bisección llega a su piso, el análisis se detiene con la causa (ADR 0049 punto 11).
  - Detección regular ↔ apex: si tras `Δγ_regular` resulta `√J₂_new < 0` → cae en apex; cambia a la fórmula apex.
- **STRAIN_DIM**: 3 · **PRIMARY_STATE_VAR**: `'alpha'` · **IS_SYMMETRIC**: `False` (declarativo, conservador; el despachador algebraico ADR 0003 elige LU).
- **Parámetros** (físicos):
  - `E`, `nu`: elásticos.
  - `cohesion`: cohesión inicial `c_0` (esfuerzo).
  - `phi_deg`: ángulo de fricción interna (grados, `0 ≤ φ < 90`).
  - `psi_deg`: ángulo de dilatancia (grados, `0 ≤ ψ ≤ φ`; default `φ` ⇒ asociada).
  - `H` (≥0, default 0): módulo de endurecimiento `dk/dγ` del radio del cono respecto del multiplicador plástico acumulado. No es `dc/dε̄ᵖ`: desde la parametrización `c(ε̄ᵖ)` de de Souza Neto et al. (2008, §8.3), `H = ξ²·H_c` con `ξ = k_0/c_0` de la calibración.
  - `variant`: calibración con MC (default `'plane_strain_matched'`).
  - `density` (opcional, ADR 0008).
- **Variables internas**: `eps_p` (tensorial 4 componentes `[xx, yy, zz, xy_tensorial]`), `alpha` (multiplicador plástico acumulado, adimensional).
- **Admisibilidad (ADR 0006)**: `admissibility_scale = k(α) = k_0 + H·α` (radio corriente del cono, unidades de esfuerzo igual que `f`).
- **Limitaciones** (out-of-scope):
  - Sin `plane_stress`, endurecimiento por fricción/dilatancia, endurecimiento cinemático, cap (modelo cap-cone), ablandamiento (`H<0` requiere regularización), grandes deformaciones.
  - Validación inicial cubierta por tests unitarios (incluyendo FD numérica de la tangente) y un benchmark de pipeline Quad4 (rama elástica + rama apex + caso asociado). El régimen "rama regular pura" en geometría confinada es difícil de calibrar sin caer en apex; se cubre por los tests unitarios de cortante puro.
- **Compatible con**: `Quad4`, `Tri3`, `Tri6`, `Quad8`, `Quad9` (todos con material 2D plane strain).
- **Referencia**: ver `docs/specs/DruckerPrager2D.md`. Drucker & Prager (1952). de Souza Neto, Perić & Owen (2008) cap. 8 (Drucker-Prager, tangentes algorítmicas).
- **Archivo**: [solidum/materials/drucker_prager_2d.py](../solidum/materials/drucker_prager_2d.py)

---

## VonMises3D — plasticidad J2 3D con endurecimiento isótropo lineal

- **Modelo**: J2 (Von Mises) con regla de flujo asociada y endurecimiento isótropo lineal, formulado íntegramente en Voigt 6D del proyecto (ADR 0012). **Sin variantes de hipótesis** — en 3D todas las componentes de `ε` y `σ` son activas.
- **Algoritmo** (Simó-Hughes §3.3): return mapping radial cerrado único sobre la parte desviadora 6D. Predictor elástico `s_trial = 2G·(e_dev − e_p)` con presión `p = K·tr(ε)`; criterio `f = ‖s‖ − √(2/3)·(σ_y + H·α) ≤ 0` con norma Frobenius tensorial `‖s‖² = Σ_diag s_ii² + 2·Σ_off s_ij²`; corrector radial `Δγ = f_trial / (2G + ⅔·H)` con `N = s_trial/‖s_trial‖`; actualización `α_new = α + √(2/3)·Δγ`. Tangente algorítmica consistente cerrada `C_alg = K·v⊗v + 2G(1-β)·I_dev - 2G·γ̄·N⊗N`. Idéntica estructura al kernel `plane_strain` de `VonMises2D` ampliada a 6 componentes activas; comparte el principio físico pero el código kernel se mantiene separado por simplicidad (zero-padding sistemático en Numba sería contraproducente).
- **Relación con `VonMises2D` plane strain**: VM2D plane strain es la restricción de este modelo bajo `ε_zz = γ_yz = γ_xz = 0` (deformación total impuesta) con `ε^p_zz, ε^p_yz, ε^p_xz` libres por incompresibilidad/isotropía. Test cruzado `TestVonMises3DvsPlaneStrain` blindado a 10 decimales sobre `σ_xx, σ_yy, σ_xy, α` y componentes plásticas planas.
- **STRAIN_DIM**: 6 · **PRIMARY_STATE_VAR**: `'alpha'` · **IS_SYMMETRIC**: `True` (J2 asociado).
- **Parámetros**: `E` (>0), `nu ∈ (-1, 0.5)`, `sigma_y` (>0), `H` (≥0, default 0), `density` (opcional, ADR 0008).
- **Variables internas**: `eps_p` (6 componentes Voigt 6D con cortantes tensoriales `[xx, yy, zz, xy, yz, xz]`), `alpha` (acumulada equivalente, adimensional). La parte plástica es **incompresible exacta**: `tr(ε^p) = 0` por construcción del flujo desviador.
- **Admisibilidad (ADR 0006)**: `admissibility_scale = √(2/3)·(σ_y + H·α)` — idéntica a plane strain (misma norma desviadora en la frontera J2).
- **Limitaciones declaradas** (`out_of_scope` en spec): no endurecimiento cinemático/Voce, no ablandamiento (`H<0` requiere regularización), no regla de flujo no asociada, no daño acoplado, no viscoplasticidad, no grandes deformaciones, no anisotropía. Locking volumétrico en `Hex8`/`Tet4` cuando la plasticidad domina + `ν` moderado-alto — mismo régimen ya documentado para `Elastic3D`, blindado por tests, sin mitigación implementada (B-bar/F-bar diferidas).
- **Implementación**: kernel `_compute_j2_3d` con `@njit`. Sin despacho por hipótesis (no aplica en 3D).
- **Compatible con**: `Hex8`, `Tet4` (todos los sólidos 3D con `STRAIN_DIM = 6`).
- **Referencia**: ver `docs/specs/VonMises3D.md`. Simó & Hughes, *Computational Inelasticity* (1998), §3.3 (3D J2 return mapping radial cerrado). de Souza Neto, Perić & Owen, *Computational Methods for Plasticity* (2008), §7.
- **Archivo**: [solidum/materials/von_mises_3d.py](../solidum/materials/von_mises_3d.py)

---

## VonMises2D — plasticidad J2 2D con endurecimiento isótropo lineal

- **Modelo**: J2 (Von Mises) con regla de flujo asociada y endurecimiento isótropo lineal. Soporta **dos hipótesis cinemáticas** mutuamente excluyentes (selección por kwarg `hypothesis` al construir): `plane_strain` (`ε_zz = 0`) y `plane_stress` (`σ_zz = 0`). Cada hipótesis usa un kernel Numba especializado.
- **Algoritmo plane strain** (Simó-Hughes §3.3): return mapping radial cerrado sobre la parte desviadora 3D extendida. Predictor elástico desviador `s_trial = 2G·(e_dev − e_p)` con presión `p = K·tr(ε)`; criterio `f = ‖s_trial‖ − √(2/3)·(σ_y + H·α) ≤ 0`; corrector radial `Δγ = f_trial / (2G + ⅔·H)` con `N = s_trial/‖s_trial‖`; actualización `α_new = α + √(2/3)·Δγ`. Tangente algorítmica consistente cerrada.
- **Algoritmo plane stress** (Simó-Hughes §3.4.1, "plane stress projected algorithm"): predictor `σ_trial = C_e_ps · (ε − e_p)` en subespacio plane stress; función de fluencia proyectada `f̄ = ½·σ·P·σ − R²/3` con operador `P = (1/3)·[[2,-1,0],[-1,2,0],[0,0,6]]`. Newton local escalar sobre `Δγ` en base de autovectores ortonormales `v_1=[1,1,0]/√2`, `v_2=[1,-1,0]/√2`, `v_3=[0,0,1]` de `C_e_ps·P` con autovalores `μ_1=E/(3(1-ν))`, `μ_2=μ_3=2G`. Converge en 3-6 iteraciones (tangente cerrada). Actualización de `α` con la regla físicamente correcta `α_new = α + Δγ·√(2σPσ/3)` (la heurística `√(2/3)·Δγ` válida en plane strain rompe la invariancia bajo cambio de unidades en plane stress, donde `Δγ` tiene unidades `[1/esfuerzo]`). Incompresibilidad plástica cierra `e_p_zz = -(e_p_xx + e_p_yy)`. Tangente algorítmica consistente cerrada con corrección por `dα/dΔγ ≠ √(2/3)`.
- **STRAIN_DIM**: 3 · **PRIMARY_STATE_VAR**: `'alpha'`.
- **Parámetros**: `E`, `nu`, `sigma_y`, `H` (≥0, default 0), `hypothesis ∈ {'plane_strain' (default), 'plane_stress'}`, `density` (opcional, ADR 0008).
- **Variables internas**: `eps_p` (tensorial 4 componentes `[xx, yy, zz, xy_tensorial]`), `alpha` (acumulada equivalente, adimensional en ambas hipótesis).
- **Admisibilidad (ADR 0006)**:
  - plane_strain: `admissibility_scale = √(2/3)·(σ_y + H·α)` — radio desviador de la superficie J2.
  - plane_stress: `admissibility_scale = (σ_y + H·α)²/3` — escala de `f̄` proyectada.
  - En ambos, la tolerancia se precomputa fuera del kernel `@njit` y se pasa como `float`.
- **Limitaciones declaradas** (ver `out_of_scope` en spec): no endurecimiento cinemático/Voce, no ablandamiento (`H<0` requiere regularización), no regla de flujo no asociada, no daño acoplado, no viscoplasticidad, no grandes deformaciones, no anisotropía. Locking volumétrico en plane strain con elementos de bajo orden cuando `ν → 0.5` o dominio plástico (mitigaciones B-bar/F-bar diferidas).
- **Implementación**: kernels `_compute_j2_plane_strain` y `_compute_j2_plane_stress` con `@njit`. Despacho por `hypothesis` en construcción (sin coste runtime).
- **Compatible con**: `Quad4`, `Tri3`, `Tri6`, `Quad8`, `Quad9` (configurados en cualquiera de las dos hipótesis).
- **Referencia**: ver `docs/specs/VonMises2D.md`. Simó & Hughes, *Computational Inelasticity* (1998), §3.3 (plane strain), §3.4 (plane stress projected, Box 3.1). de Souza Neto, Perić & Owen, *Computational Methods for Plasticity* (2008), §9.4.
- **Archivo**: [solidum/materials/von_mises_2d.py](../solidum/materials/von_mises_2d.py)

---

# Materiales térmicos (Etapa 8)

Familia paralela a los constitutivos mecánicos: relacionan el **flujo de calor** `q` con el **gradiente de temperatura** `∇T`, no `σ` con `ε`. Ni el gradiente ni el flujo son tensores simétricos, así que **no usan notación Voigt**. Viven en `ThermalMaterialRegistry` y sólo los consumen elementos térmicos; se declaran en el bloque `thermal_materials` del YAML (la sección de su familia, paralela a `materials`) con su `type` propio. El programa principal tiene tres familias de material: mecánica, térmica y de interfaz (abajo).

## ThermalConduction — conducción de calor de Fourier con conductividad tensorial

- **Ley**: `q = -k·∇T`. Lineal y **sin variables internas** — el análogo térmico de `Elastic2D`/`Elastic3D`. El signo negativo es física (segunda ley), no convención elegible.
- **FLUX_DIM**: 2 ó 3 · **PRIMARY_STATE_VAR**: `None` · **IS_SYMMETRIC**: `True`.
  - A diferencia de `STRAIN_DIM`/`JUMP_DIM`, **no es `ClassVar`**: la dimensión la fija el tensor con que se construye, así que la misma clase sirve en 2D y en 3D.
- **Conductividad tensorial**: `k` se guarda siempre como matriz. El constructor acepta **escalar** (isótropo, se expande a `k·I` con la dimensión de `dim`) o **matriz** 2×2 / 3×3 (ortótropo/anisótropo), en cuyo caso el tamaño del tensor manda sobre `dim`.
  - Validada **simétrica** (relaciones recíprocas de Onsager) con tolerancia escalada `1e-12·max|k|`, adimensional respecto a las unidades del usuario (ADR 0006).
  - Validada **definida positiva** por autovalores (`eigvalsh`), no por determinante: en dimensión ≥ 2 un determinante positivo no implica definición positiva.
- **Parámetros**: `k` (conductividad, W/(m·K); escalar o matriz), `c` (calor específico, J/(kg·K), opcional), `density` (kg/m³, opcional), `dim` (2 ó 3, sólo para expandir un `k` escalar).
- **`c` y `density` opcionales** siguiendo el criterio del ADR 0008: un análisis **estacionario** sólo usa `k`, y exigir propiedades que no entran en ninguna ecuación obligaría a inventar valores. Si un consumidor transitorio las encuentra ausentes, `ValueError` **accionable** — nombra el material, los parámetros que faltan y la salida (declararlos o usar un solver estacionario).
- **Magnitud derivada**: `thermal_diffusivity` = `α = k/(ρc)` [m²/s], que gobierna la velocidad del frente térmico y sirve para estimar `Δt ~ h²/α`. **Rechaza el caso anisótropo** en vez de devolver un escalar plausible: con `k` tensorial la difusividad es un tensor.
- **Escala de temperatura**: la conducción pura sólo involucra **diferencias** de `T`, luego K y °C son equivalentes. La distinción importará al entrar radiación (`T⁴` exige escala absoluta).
- **Caveat de interoperabilidad**: no aplica el caveat de Voigt de ABAQUS — `k` es un tensor de orden 2 en ejes físicos, sin reordenamiento.
- **Limitaciones declaradas** (`out_of_scope` en la spec): conductividad dependiente de la temperatura `k(T)` (introduciría no linealidad), convección y radiación (son condiciones de frontera, no del material), cambio de fase / calor latente, acoplamiento termomecánico.
- **Compatible con**: `Quad4Thermal`, `Hex8Thermal` (elementos térmicos con `field='temperature'`).
- **Referencia**: ver [`docs/specs/ThermalConduction.md`](specs/ThermalConduction.md). Incropera & DeWitt (2007) §2; Carslaw & Jaeger (1959) §1; Lewis, Nithiarasu & Seetharamu (2004) §3.
- **Archivo**: [solidum/materials/thermal_conduction.py](../solidum/materials/thermal_conduction.py) · clase base en [solidum/core/thermal_material.py](../solidum/core/thermal_material.py)

---

# Materiales de interfaz (ADR 0033)

Familia paralela a los constitutivos mecánicos: relacionan la **tracción** `t` sobre una interfaz con el **desplazamiento relativo** `Δu` entre sus dos lados, en el sistema local de la interfaz; no `σ` con `ε`. Clase base `InterfaceMaterial` ([`solidum/core/interface_material.py`](../solidum/core/interface_material.py)), registro `InterfaceMaterialRegistry`, sección YAML **`interface_materials`**; viven en [`solidum/materials/interface/`](../solidum/materials/interface/).

> **Convenciones de la familia**: `GEOMETRY` = `"surface"` (superficie de discontinuidad: grieta, junta; componentes `(n, s)` en 2D, `(n, s1, s2)` en 3D) o `"line"` (línea de una barra embebida en un sólido; `(n, s)` en 2D, `(n1, n2, s)` en 3D): normales primero, tangenciales después. `JUMP_DIM` = número de componentes que admite (`None` si las de 2D y 3D). `PRIMARY_STATE_VAR` = variable interna que se exporta; `IS_SYMMETRIC` = simetría de la tangente. Unidades: tracción en Pa, rigideces en Pa/m. Sin densidad: la inercia es de los elementos que la rodean. El paso a ejes globales y el ancho sobre el que actúa cada componente son del elemento.

## CohesiveDamageIsotropic — daño cohesivo isótropo Modo-I con softening lineal/exponencial

- **Modelo**: daño escalar `ω ∈ [0, 1]` sobre el salto. Tracción `t_n = (1 − ω)·K_e·[[u_n]]` en dirección normal, `t_s = 0` en tangencial (Modo-I puro). Activación tipo Rankine (`f = ⟨[[u_n]]⟩ − κ`); historial monótono `κ_{n+1} = max(κ_n, ⟨[[u_n]]⟩)` con `κ_0 = σ_t0/K_e`. Energía de fractura `G_f` cierra la curva analíticamente:
  - **Lineal**: `T_soft(κ) = σ_t0·(w_c − κ)/(w_c − κ_0)` con apertura crítica `w_c = 2·G_f/σ_t0`. `ω(κ) = 1 − σ_t0·(w_c − κ)/[K_e·κ·(w_c − κ_0)]`. `ω = 1` en `κ ≥ w_c`.
  - **Exponencial**: `T_soft(κ) = σ_t0·exp[−σ_t0·(κ − κ_0)/H]` con `H = G_f − σ_t0·κ_0/2`. `ω(κ) = 1 − T_soft(κ)/(K_e·κ)`. Asintótica a 1.
- **Tangente**: simétrica por construcción (rank-1 sobre `n⊗n`). Algorítmica consistente en carga activa: `T_tan = K_e·[(1−ω) − [[u_n]]·dω/dκ]·(n⊗n)`. Se evalúa como la pendiente de la envolvente, `dT_soft/dκ`, negativa en todo el ablandamiento y nula con la grieta totalmente abierta; sin tope `DAMAGE_MAX` (hasta el 2026-09-23 el tope le cambiaba el signo en casi toda la rama). Secante reducida `(1−ω)·K_e·(n⊗n)` en descarga y sin daño. En compresión (`[[u_n]] < 0`) se recupera la rigidez inicial: `t_n = K_e·[[u_n]]`, sin daño. `ω` y la tracción usan el valor físico (puede llegar a 1.0 exacto).
- **GEOMETRY**: `"surface"` · **JUMP_DIM**: 2 · **PRIMARY_STATE_VAR**: `'damage'` · **IS_SYMMETRIC**: `True`.
- **Parámetros**: `sigma_t0` (resistencia a tracción, Pa), `G_f` (energía de fractura, N/m), `K_e` (rigidez del salto / penalty, Pa/m; sin default automático, ver §12 de la spec para guía `K_e ≈ 10·E_bulk/ℓ_c`), `softening ∈ {'linear', 'exponential'}`.
- **Variables internas**: `kappa` (historial del salto equivalente, [m]), `damage` (ω).
- **Validación energética**: por construcción `∫_0^{w_c} t·d[[u_n]] = G_f` (lineal) o `∫_0^∞ ≈ G_f` (exponencial); cubierto por tests con cuadratura trapezoidal.
- **Limitaciones declaradas** (`out_of_scope` en la spec): sólo Modo-I (mixto I–II diferido a fase G del ADR 0010), contacto en compresión sólo por la penalización normal `K_e` (sin fricción), sin anisotropía del daño, sin acoplamiento viscoso/cíclico, sin regularización para mesh-objectivity (se aborda a nivel del elemento `CST_Embedded2D`, no del material).
- **Origen**: modelo de daño isótropo con penalización de Alfaiate, Wells y Sluys (2002, ecs. 8-17), que Retama (2010) adopta en las ecs. 3.2-3.16.
- **Compatible con**: elementos con una superficie de discontinuidad 2D (`GEOMETRY = "surface"`, dos componentes): el elemento con discontinuidad embebida del módulo de usuario del ADR 0010, donde está validada hasta la separación completa, y `Interface2D4`/`Interface2D6` del bloque `interfaces` (ADR 0043; sólo con caras coincidentes, `ACCEPTS_INITIAL_GAP = False`).
- **Tests**: [`test_cohesive_damage_isotropic.py`](../tests/test_cohesive_damage_isotropic.py); tangente frente a diferencias finitas, monotonía de κ y ω y validación de la rama lineal en [`test_disc_contratos.py`](../tests/user/discontinuities/test_disc_contratos.py).
- **Referencia**: ver [`docs/specs/CohesiveDamageIsotropic.md`](specs/CohesiveDamageIsotropic.md). Retama (2010) Cap. 3; Hillerborg, Modéer & Petersson (1976); Simó & Ju (1987).
- **Archivo**: [solidum/materials/interface/cohesive_damage_isotropic.py](../solidum/materials/interface/cohesive_damage_isotropic.py)
- **Clasificación**: estándar (de Borst et al. 2012, cap. 6, modelos de zona cohesiva; Abaqus, elementos cohesivos con daño). Hasta el 2026-11-10 vivía en el módulo de usuario `discontinuities`; pasó al programa principal con la familia (ADR 0033).

## CohesiveDamageMixedMode — daño cohesivo de modo mixto I–II con apertura efectiva

- **Modelo**: daño escalar con la apertura efectiva de Camacho y Ortiz (1996), `δ_eff = √(⟨δ_n⟩² + β²‖δ_s‖²)`, `κ = máx δ_eff`. Tracciones `t_n = S(κ)·δ_n` (con `δ_n < 0`: `K_e·δ_n`, sin daño) y `t_s = β²·S(κ)·δ_s`, con la secante `S = T(κ)/κ`. Iniciación cuadrática `(t_n/σ_t0)² + (t_s/(β·σ_t0))² = 1`: resistencia a cortante `τ_c = β·σ_t0`. **Energía independiente del modo**: toda trayectoria proporcional disipa `G_f` (decisión del usuario, 2026-11-10: la energía de modo II mayor, con fricción y dilatancia, corresponde a la ley elastoplástica normal–tangencial posterior). Con `β = 0` es `CohesiveDamageIsotropic`.
- **Ablandamiento**: `linear`, `exponential` (iguales a las de `CohesiveDamageIsotropic`) o `bilinear` (fib Model Code 2010, §5.1.5.2: quiebre en `0.2·σ_t0` y fin en `5·G_F/σ_t0`; forma general con `knee_stress_ratio` `r` y `final_opening_factor` `c`; Petersson 1981: `r = 1/3`, `c = 3.6`). Todas medidas desde `κ_0` con `H = G_f − σ_t0·κ_0/2`, de modo que el área total es exactamente `G_f`.
- **Tangente**: consistente y simétrica en todas las ramas (la ley deriva de un potencial secante): `D = S·(W − u⊗u) + T'·u⊗u` en carga, `S·W` en descarga, con `W = diag(1, β²[, β²])` y `u = (⟨δ_n⟩, β²δ_s)/δ_eff`.
- **GEOMETRY**: `"surface"` · **JUMP_DIM**: `None` (2 o 3 componentes) · **PRIMARY_STATE_VAR**: `'damage'` · **IS_SYMMETRIC**: `True`.
- **Parámetros**: `sigma_t0` (Pa), `G_f` (N/m), `K_e` (Pa/m, penalización normal; la tangencial es `β²·K_e`), `beta` (obligatorio, sin valor por omisión; las calibraciones publicadas para concreto dan `τ_c/σ_t0` entre 1.0 y 2.6), `softening`, y con la bilineal `knee_stress_ratio` (0.2) y `final_opening_factor` (5.0).
- **Variables internas**: `kappa`, `damage` (las mismas que la ley de modo I).
- **Limitaciones**: sin fricción ni dilatancia (con la grieta comprimida subestima el cortante transmitido); `G_II = G_I` (sin criterio BK ni ley de potencia). **Condición de tamaño en cortante** en el elemento embebido: `β²·|T'|·h < G`, `β²·2(1+ν)` veces más estricta que la de tracción (con la bilineal, `h < ℓ_ch/(1.6·β²·(1+ν))`; spec §12).
- **Compatible con**: elementos con una superficie de discontinuidad: el elemento embebido del módulo de usuario `discontinuities` y los elementos de interfaz del bloque `interfaces` en 2D y 3D (ADR 0043; sólo con caras coincidentes).
- **Tests**: [`test_cohesive_damage_mixed_mode.py`](../tests/test_cohesive_damage_mixed_mode.py) (superficie de iniciación, energía `G_f` en cuatro direcciones y las tres formas en 2D y 3D, valores del Model Code 2010 y de Petersson, límite `β = 0` frente a la ley de modo I en 200 historias, tangente por diferencias finitas con `K_e = 1e15`, disipación no negativa en 1000 historias); [`test_disc_mixed_mode.py`](../tests/user/discontinuities/test_disc_mixed_mode.py) (tangente condensada del elemento embebido, límite de modo I en la probeta uniaxial, YAML, condición de tamaño).
- **Referencia**: [`docs/specs/CohesiveDamageMixedMode.md`](specs/CohesiveDamageMixedMode.md). Camacho y Ortiz (1996); Ortiz y Pandolfi (1999); Camanho y Dávila (2002); fib Model Code 2010 §5.1.5.2; Gálvez, Cendón y Planas (2002).
- **Archivo**: [solidum/materials/interface/cohesive_damage_mixed_mode.py](../solidum/materials/interface/cohesive_damage_mixed_mode.py)
- **Clasificación**: estándar (de Borst et al. 2012, caps. 6 y 13; Abaqus, elementos cohesivos con desplazamiento efectivo y energía independiente del modo; ANSYS, CZM de modo mixto con salto efectivo ponderado por β; Code_Aster, CZM_TAC_MIX).

## ContactPenalty — contacto unilateral por penalización con fricción de Coulomb opcional

- **Modelo**: ley de **superficie** para el contacto con pares conocidos y desplazamientos pequeños. Recibe la holgura normal actual `g_n = g_0 + Δu_n` (la holgura inicial `g_0` la mide el elemento; `ACCEPTS_INITIAL_GAP = True`). Normal de Signorini por penalización: `t_n = K_n·min(g_n, 0)`, presión `p_N = −t_n ≥ 0`, sin adhesión. Tangencial: sin `mu`, sin fricción (`t_s = 0`); con `mu > 0`, Coulomb con adherencia elástica `t_s = K_t·(g_s − g_s^p)`, `‖t_s‖ ≤ μ·p_N`, sin dilatancia, isótropa en 3D. Retorno radial de Euler implícito con solución cerrada (sin Newton local). Al abrir, `g_s^p = g_s` (el punto de adherencia se reinicia al volver a cerrar).
- **Tangente**: consistente por ramas: abierta 0; adherida `diag(K_n, K_t·I)`; deslizando `∂t_s/∂g_n = −μK_n·m`, `∂t_s/∂g_s = μ·p_N·K_t/‖t_s^tr‖·(I − m⊗m)`. **No simétrica con `μ > 0`** (ley no asociada; `IS_SYMMETRIC` por instancia: el despachador del ADR 0003 elige LU). En `g_n = 0`, rama cerrada (rigidez de arranque).
- **GEOMETRY**: `"surface"` · **JUMP_DIM**: `None` (2 o 3) · **PRIMARY_STATE_VAR**: `'contact_pressure'` · **IS_UNILATERAL**: `True` (sólo análisis no lineales; los de rigidez fija lo rechazan) · **STATE_CODES**: `status`.
- **Parámetros**: `K_n` (Pa/m, obligatorio), `mu` (opcional, ≥ 0), `K_t` (Pa/m; obligatorio con `mu > 0`, rechazado con `mu = 0`). Sin valores por omisión; guía del manual: `K_n ≈ 10·E/h`, `K_t = K_n` para empezar (decisiones del usuario del 2026-11-26, Diálogo Q1–Q5 de la spec).
- **Variables internas**: `slip` (vector `g_s^p`), `slip_accumulated`, `contact_pressure`, `status` (0 abierta, 1 adherida, 2 deslizando).
- **Energía**: `stored_energy = ½K_n·min(g_n,0)² + ½K_t‖g_s − g_s^p‖²`; disipación por fricción `μ·p_N·‖ġ_s^p‖` (`D = W − E` en la historia).
- **Limitaciones**: penalización (interpenetración `p_N/K_n`, que no baja al refinar con `K_n` fijo); un solo coeficiente de fricción, sin dependencia de la velocidad ni de la presión; desplazamientos pequeños; sin Lagrange ni Lagrangiano aumentado; sin contacto térmico.
- **Compatible con**: `Interface2D4`, `Interface2D6`, `Interface3D6`, `Interface3D8` (bloque `interfaces`, ADR 0043).
- **Tests**: [`test_contact_penalty.py`](../tests/test_contact_penalty.py) (las pruebas de `acceptance` de la spec: unilateral, umbral de Coulomb, ciclo de fricción `4μp_N(a − μp_N/K_t)`, paso que cruza ramas, presión que baja hasta abrir, energía, recontacto, isotropía 3D, sin fricción, tangente por diferencias finitas, cambio de dirección de orden 1, prueba y confirmación, escalado); [`test_contact_requires_nonlinear.py`](../tests/test_contact_requires_nonlinear.py); [`test_interface_material_contract.py`](../tests/test_interface_material_contract.py).
- **Referencia**: [`docs/specs/ContactPenalty.md`](specs/ContactPenalty.md). Zienkiewicz-Taylor-Fox vol. 2 cap. 8; Belytschko-Liu-Moran cap. 10; de Borst et al. §7.1; Wriggers (2006); Curnier (1984).
- **Archivo**: [solidum/materials/interface/contact_penalty.py](../solidum/materials/interface/contact_penalty.py)
- **Clasificación**: estándar (los tres textos citados; Abaqus GAPUNI, ANSYS CONTA178, Code_Aster DEFI_CONTACT por penalización, OpenSees `zeroLengthContact`). **Estado**: **validado** (2026-11-27, escalera de la spec `Interface2D4` §7b en 2D y con etapas, incluida la fricción 3D con trayectoria en L; viga SEN con la placa apoyada: funciona sin fricción, con fricción y la placa libre en horizontal se detiene en la cola, abierto). Verificado por `teorico-solidum` (2026-11-26: frente a una referencia independiente en 16 000 puntos, diferencia 0).

## BondSlipModelCode — adherencia-deslizamiento de barras corrugadas (Model Code 2010 / Eligehausen et al. 1983)

- **Modelo**: ley de interfaz de **línea** (`GEOMETRY = "line"`, componentes `(n, s)` / `(n1, n2, s)`). Envolvente τ_env(|s|): tramo lineal `k0·a` hasta `s0 = s1·(k0·s1/τ_max)^(1/(α−1))`, `τ_max·(a/s1)^α` hasta `s1`, meseta hasta `s2`, descenso lineal hasta `τ_f` en `s3` y residual `τ_f`; igual al jalar y al empujar. Normal elástica desacoplada `t_n = k_n·Δu_n`. Descarga y recarga **R1**: geometría de la Fig. 5.3b de Eligehausen, Popov y Bertero (1983) sin degradación, con fricción constante `τ_f` (regla de DIANA).
- **Parámetros**: `tau_max` (Pa), `s1`, `s2`, `s3` (m), `alpha`, `tau_f` (Pa), `k0` (Pa/m, rigidez inicial y de descarga, `> τ_max/s1`), `k_n` (Pa/m). Función auxiliar `BondSlipModelCode.model_code_2010(fcm, bond, failure, stirrups, clear_rib_spacing, diameter, E_c, k0, k_n)` con las seis columnas de la Tabla 6.1-1 (arrancamiento/hendimiento, buena/otras, con o sin estribos), `k0 = 180 N/mm³` y `k_n = 2·E_c/d_b` por omisión; en YAML, el bloque `model_code_2010`.
- **Tangente**: diagonal y simétrica; `k0` en descarga y recarga, la pendiente de la envolvente sobre ella, 0 en la fricción.
- **Variables internas**: `s_pos`, `tau_pos`, `s_neg`, `tau_neg`, `s`, `tau`, `slip_max` (`PRIMARY_STATE_VAR`).
- **Limitaciones**: sin degradación cíclica (Eligehausen completo, R3: módulo de usuario futuro), sin efecto de la fluencia de la barra ni de la presión transversal sobre τ, sin dilatancia. La Tabla 6.1-1 se leyó por fuentes secundarias (s2 = 2.0 mm adoptado; una fuente da 3.0).
- **Clasificación**: el criterio de admisión no decide la adherencia por los textos (de Borst et al. 2012 sólo la menciona); está en DIANA (BONDSL 6) y Code_Aster; programa principal por decisión del usuario (2026-11-10).
- **Compatible con**: `EmbeddedReinforcement` con `bond`.
- **Tests**: [`test_bond_slip_laws.py`](../tests/test_bond_slip_laws.py) (ciclo de la Fig. 5.3b exacto, tangente por diferencias finitas, disipación no negativa en 1000 historias, Model Code 2010); [`test_embedded_bond_slip.py`](../tests/test_embedded_bond_slip.py).
- **Referencia**: [`docs/specs/BondSlipModelCode.md`](specs/BondSlipModelCode.md). Eligehausen, Popov y Bertero (1983), UCB/EERC-83/23, §5.3; fib Model Code 2010, §6.1.1.
- **Archivo**: [solidum/materials/interface/bond_slip.py](../solidum/materials/interface/bond_slip.py)

## BondSlipMultilinear — adherencia-deslizamiento con envolvente por puntos

- **Modelo**: como `BondSlipModelCode` con la envolvente dada por puntos `(s_k, τ_k)` desde el origen y `τ_m` más allá; `k0` = pendiente del primer tramo; `τ_f` por omisión `τ_m`. Para una curva de ensayo o de otro código.
- **Parámetros**: `points`, `k_n`, `tau_f` (opcional).
- **Clasificación**: como `BondSlipModelCode` (DIANA, BONDSL 3).
- **Tests**: [`test_bond_slip_laws.py`](../tests/test_bond_slip_laws.py) (igual a `BondSlipModelCode` con 400 puntos de su rama potencial, a 1e-3).
- **Referencia**: [`docs/specs/BondSlipMultilinear.md`](specs/BondSlipMultilinear.md).
- **Archivo**: [solidum/materials/interface/bond_slip.py](../solidum/materials/interface/bond_slip.py)

---

## Cómo añadir un material nuevo

`/solidum-new material <Name>` — genera archivo en `solidum/materials/`, decorador `@MaterialRegistry.register`, esqueleto de test.
Declarar **`STRAIN_DIM`** y, si tiene historia, **`PRIMARY_STATE_VAR`** (la variable que aparecerá en el VTK).
Tras implementar el modelo constitutivo, **añadir una entrada a este catálogo** siguiendo el formato de arriba.

Para un material **térmico** nuevo: la clase hereda de `ThermalMaterial` (en `solidum/core/thermal_material.py`) y se registra con `@ThermalMaterialRegistry.register`. El método a implementar es `compute_flux(∇T) -> (q, k)`, no `compute_state`. Declarar `FLUX_DIM` (2 ó 3 — como propiedad de instancia si la clase sirve en ambas dimensiones), `PRIMARY_STATE_VAR` e `IS_SYMMETRIC`. La validación de `c`/`density` con mensaje accionable ya la aporta `volumetric_capacity()` de la clase base; no reimplementarla. En la spec, el contrato lleva `kind: thermal_material` e `interface.field: temperature`. Añadir la entrada en la sección "Materiales térmicos" de este mismo catálogo.

Un material **no estándar** (una ley de investigación que no es un modelo constitutivo clásico de elementos finitos) no entra en el programa principal: va a un **módulo de usuario** ([ADR 0020](adr/0020-modulos-de-usuario.md), Reglas.md §4), con `/solidum-new material <Name> --user <módulo>`. Si no relaciona `σ` con `ε`, el módulo declara su propia familia de material: una subclase de `solidum.registry.Registry` con `YAML_SECTION` en el `registry.py` del módulo, que el lector YAML recorre sin conocerla.

Para un material **de interfaz** nuevo (ley tracción–desplazamiento relativo): hereda de `InterfaceMaterial`, se registra con `@InterfaceMaterialRegistry.register`, declara `GEOMETRY`, `JUMP_DIM` (o `None`), `PRIMARY_STATE_VAR`, `IS_SYMMETRIC` y `STATE_SCHEMA` (variables internas; `STATE_CODES` para las que son un código), y si aplica `ACCEPTS_INITIAL_GAP` (admite caras separadas al inicio), `IS_UNILATERAL` (sin rigidez abierta) y `stored_energy(Δu, estado)` (obligatoria si no descarga por la secante, ADR 0043 §4); implementa `compute_traction(Δu, estado) -> (t, ∂t/∂Δu, estado')`. `tests/test_interface_material_contract.py` exige una fábrica para cada ley registrada y comprueba su `STATE_SCHEMA` frente al estado que crea. Su spec usa la plantilla [`_template_interface_material.md`](specs/_template_interface_material.md), con el bloque `admission` (una ley tracción-salto genérica es estándar: de Borst et al. 2012; Abaqus, DIANA). Una ley de investigación que no cumpla el criterio va a un módulo de usuario y se registra igualmente en `InterfaceMaterialRegistry`.
