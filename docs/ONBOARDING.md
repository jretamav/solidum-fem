# Onboarding — primer día en Solidum FEM

> Documento de entrada para agente IA o desarrollador humano que arranca sesión sin contexto previo. Lo lees una vez, te orientas, y vas a la fuente concreta para profundizar.
>
> **No duplica contenido**: apunta a `Reglas.md`, `CLAUDE.md`, ADRs, specs, catálogos y memoria. Si entran en conflicto, **`Reglas.md` manda** (es el contrato firmado entre usuario y agente).

---

## 0. Cinco minutos para situarse

Solidum FEM es un programa de elementos finitos en aproximación de desplazamientos para **investigación en mecánica de sólidos** (mecánico ± térmico, acoplado o desacoplado). Hoy resuelve:

- Estática lineal y no lineal (material y geométrica) sobre **1D estructural**, **sólidos 2D** y **sólidos 3D** (Hex8, Tet4 — Etapa 7 cerrada 2026-05-19 con ADR 0012; sub-etapa **A.bis cerrada 2026-05-21** con materiales 3D no lineales; sub-etapa **A.ter cerrada 2026-05-27** con Hex20, Hex27 y Tet10 cuadráticos sobre base centralizada `_HigherOrderSolid3D`).
- **Subsistema modal/dinámico/espectral completo** (ADR 0009 cerrado 2026-05-18): modal por autovalores generalizados, transitorio implícito Newmark/HHT-α (lineal y no lineal con Newton), transitorio explícito por diferencias centradas, respuesta forzada armónica en frecuencia y análisis sísmico por combinación modal espectral (SRSS/CQC).
- Catálogo de materiales con plasticidad J2 en 1D/2D/3D, Drucker-Prager en 2D/3D y daño isótropo en 1D/2D/3D, con su variante de **fisuración distribuida del concreto** regularizada por banda de grieta en 2D y 3D (`IsotropicDamageCrackBand2D/3D`, 2026-11-11: los sólidos siembran la longitud característica de sus puntos; integración implícita o IMPL-EX, con el pseudo-tiempo que declaran los solvers, [ADR 0034](adr/0034-pseudo-tiempo-de-los-solvers-incrementales.md)). Elásticos en 1D, 2D y 3D, y ortótropo en 2D (`Orthotropic2D`). **Paridad funcional 3D↔2D en materiales no lineales tras A.bis.**
- **Plasticidad y daño distribuidos en la sección de los marcos** (sección por fibras `FiberSection`, [ADR 0021](adr/0021-secciones-de-marco-y-seccion-por-fibras.md), etapa 1 cerrada 2026-09-29): `Frame2DEuler`, `Frame2DEulerCorot` y `Frame3D` aceptan `section` (bloque YAML `sections`) y la integran en puntos de Gauss; cada fibra lleva su material 1D. Con `material` + propiedades geométricas, los cuatro marcos sólo admiten material elástico lineal.
- **Concreto uniaxial** `ManderConcrete1D` (2026-11-09, [ADR 0028](adr/0028-longitud-caracteristica-del-punto-de-integracion.md)) para barras y fibras, con regularización opcional por energía de fractura.
- **Materiales de interfaz** ([ADR 0033](adr/0033-materiales-de-interfaz.md), 2026-11-10, sección YAML `interface_materials`): leyes cohesivas de modo I (`CohesiveDamageIsotropic`) y de modo mixto (`CohesiveDamageMixedMode`), de adherencia-deslizamiento barra–concreto (`BondSlipModelCode`, `BondSlipMultilinear`) y de **contacto** por penalización con fricción de Coulomb opcional (`ContactPenalty`, 2026-11-26). Las consumen, además, los **elementos de interfaz de espesor nulo** (`Interface2D4`, `Interface2D6`, `Interface3D6`, `Interface3D8`, [ADR 0043](adr/0043-elementos-de-interfaz-de-espesor-nulo.md)), que crea el bloque YAML `interfaces` (`pair` entre dos grupos de contorno, `split` de un grupo interior).
- **Refuerzo embebido** (`EmbeddedReinforcement`, [ADR 0032](adr/0032-restricciones-generadas-y-refuerzo-embebido.md), 2026-11-10): barras de 2 o 3 nodos (`Truss2D3`, `Truss3D3`) dentro de mallas de sólidos sin nodos coincidentes, con adherencia perfecta o con adherencia-deslizamiento.
- **Etapas, continuidad y masas** (ADR 0024–0031, 2026-11-09): etapas de carga y parada en un desplazamiento objetivo, continuidad de los transitorios, modal/armónico/espectral sobre el estado de una etapa, masas de nudo con grados de libertad sin masa y reacciones en los análisis dinámicos.
- Fractura computacional vía discontinuidades embebidas (`CST_Embedded2D` con condensación local y seguimiento de grieta, `CrackTracking` y `PrescribedCrackPath`) como **módulo de usuario** `discontinuities`, fuera del programa principal ([ADR 0020](adr/0020-modulos-de-usuario.md)): se carga con `user_modules: [discontinuities]` en el YAML o `solidum.load_user_module("discontinuities")`; `import solidum` no lo carga. Su ley cohesiva es un material de interfaz del programa principal (ADR 0033).
- Trazado de la rama de ablandamiento con control del paso por **disipación de energía** (`DissipationArcLengthSolver`, Gutiérrez 2004) como **módulo de usuario** `dissipation_control` desde el 2026-09-29 (no cumple el criterio de admisión de Reglas.md §1: ningún código general establecido lo implementa de forma nativa); se carga con `user_modules: [dissipation_control]`.
- **Conducción de calor** estacionaria y transitoria, 2D y 3D (**Etapa 8 cerrada 2026-08-25**): elementos `Quad4Thermal`/`Hex8Thermal`, material `ThermalConduction` (Fourier con conductividad tensorial) y `ThetaMethodSolver` para el transitorio. **Sin acoplamiento con el campo mecánico** — es el núcleo mínimo C1 que el usuario acotó explícitamente.

Recuento (autoridad: [STATUS.md](STATUS.md) §Métricas): el programa principal tiene 28 elementos (4 de interfaz de espesor nulo), 14 materiales mecánicos, **5 materiales de interfaz**, 1 material térmico, **1 sección de marco** (`FiberSection`), **1 restricción generada** (`EmbeddedReinforcement`) y **13 solvers**; hay **2 módulos de usuario**, `discontinuities` (1 elemento y 2 seguimientos de grieta) y `dissipation_control` (1 solver).

Lo que **no** resuelve aún: placas/láminas, contacto con deslizamiento grande o por multiplicadores (el contacto con pares fijos por penalización sí, ADR 0043), Mohr-Coulomb, la **sección por fibras de `Frame2DTimoshenko`** (etapa 2 del ADR 0021: hoy ese marco sólo admite material elástico), la regularización del ablandamiento fuera de `ManderConcrete1D` (deuda #29, parcialmente saldada por el ADR 0028), y —dentro de la línea térmica— convección (Robin), radiación, `k(T)`, cambio de fase y **acoplamiento termomecánico**. Ver [STATUS.md](STATUS.md) §"Limitaciones declaradas".

### Estado de publicación (2026-05-20, segunda sesión)

El repo es **público en GitHub** bajo `https://github.com/jretamav/solidum-fem` con licencia **LGPL-3.0** (ver `LICENSE` y `LICENSE.GPL`). Apertura efectiva: primer commit el **2026-04-08**.

- **Papers**: los manuscritos (JOSS, SoftwareX y posteriores) viven **fuera de este repositorio**, cada uno en un proyecto local propio; nunca se suben aquí (`paper/` sigue en `.gitignore` y el candado de Git lo bloquea, como salvaguarda). Plan de publicaciones y ubicación de cada manuscrito en la memoria local del agente (`[[project-estrategia-publicaciones]]`).
- **Licencia y apertura**: decisiones cerradas. Dependencias nuevas: compatibles con LGPL-3.0 (nada GPL-only sin excepción de enlace ni propietario); avisar al usuario antes de añadirlas.

---

## 1. Orden de lectura recomendado

Para arrancar sin contexto previo, lee en este orden — **no necesitas más para empezar**:

1. **[Reglas.md](../Reglas.md)** (~5 min): contrato Usuario ↔ IA. Identidad del proyecto, división de dominios, convenciones de signos (Voigt 2D y 3D), salvaguardas. **Volver siempre que dudes sobre qué decisión te toca**.
2. **[STATUS.md](STATUS.md)** (~2 min): foto del estado actual. Métricas, capacidades, deuda técnica, próximo hito.
3. **[ROADMAP.md](ROADMAP.md)** (~5 min): etapas cerradas y bifurcación pendiente. Hoy: Etapas 1-8 cerradas + sub-etapas A.bis y A.ter. La **Etapa 8** cerró la opción C (térmico) en su núcleo mínimo; la Etapa 9 queda abierta entre **B** (placas/láminas), **E** (Mohr-Coulomb; su otra mitad, la sección por fibras, se hizo el 2026-09-29 con el ADR 0021 y queda su etapa 2, Timoshenko) y la continuación de la línea térmica (convección, acoplamiento o no linealidad).
4. **[MATRIZ.md](MATRIZ.md)** (~3 min): qué combinaciones elemento × material son válidas y testeadas.
5. **Último ADR aceptado** ([ADR 0043 — Elementos de interfaz de espesor nulo y su generación desde la malla](adr/0043-elementos-de-interfaz-de-espesor-nulo.md), 2026-11-26): familia de interfaz de espesor nulo, contrato ampliado de los materiales de interfaz, energía almacenada por elemento, `pair`/`split` y `FIXED_STIFFNESS` de los solvers. Anterior ([ADR 0042 — El elemento conoce su dominio y el contorno libre](adr/0042-elemento-conoce-su-dominio-y-contorno-libre.md), 2026-11-19): pieza P10 `Element.domain` (sólo `add_element` y `replace_element` cambian `domain.elements`), `solidum.mesh.free_boundary` y `Domain.topology_version`; lo usa el seguimiento de grieta `CrackTracking` para la salida por el borde libre. Anterior: [ADR 0041 — Revisión del paso convergido](adr/0041-revision-del-paso-convergido.md), 2026-11-18: gancho P9 `Element.revise_step(U_converged)`; el corrector compartido lo consulta al converger cada intento, antes de confirmarlo, y repite el intento en cascada si un elemento cambió una decisión discreta (primer consumidor: la activación dentro del paso de la embebida). Anterior: [ADR 0040 — Rendimiento de los pasos incrementales](adr/0040-rendimiento-de-los-pasos-incrementales.md), 2026-11-17: Pardiso por llamada directa con análisis simbólico reutilizado en la cadena de factorizaciones de un análisis, factorización reutilizada con la matriz idéntica en el corrector, una sola reducción de matrices (`reduce_matrix`) y fuerzas internas del paso confirmado; los ADR 0034 a 0039 (pseudo-tiempo, mallado con Gmsh, salida, mallas por bloques, energías, figuras) son del 2026-11-11. Anterior de los materiales: [ADR 0033 — Materiales de interfaz](adr/0033-materiales-de-interfaz.md), 2026-11-10: familia `InterfaceMaterial` del programa principal (`InterfaceMaterialRegistry`, sección YAML `interface_materials`) para las leyes tracción–desplazamiento relativo de superficie (grietas) y de línea (barras embebidas); la familia cohesiva del módulo `discontinuities` pasó a ella sin cambio de física. Anteriores del 2026-11-09 y 2026-11-10: [0032](adr/0032-restricciones-generadas-y-refuerzo-embebido.md) (restricciones generadas por geometría y refuerzo embebido), [0031](adr/0031-analisis-lineales-sobre-el-estado-de-una-etapa.md) (análisis lineales sobre el estado de una etapa), [0030](adr/0030-reacciones-en-los-analisis-dinamicos.md) (reacciones en los análisis dinámicos), [0029](adr/0029-continuidad-de-los-analisis-en-el-tiempo.md) (continuidad en el tiempo), [0028](adr/0028-longitud-caracteristica-del-punto-de-integracion.md) (longitud característica del punto), [0027](adr/0027-cargas-con-sus-cargas-equivalentes.md) (cargas con sus cargas equivalentes, `LoadVector`), [0026](adr/0026-etapas-de-carga-en-los-solvers-estaticos.md) (etapas de carga), [0025](adr/0025-terminacion-de-los-solvers-incrementales-y-registro.md) (terminación y registro), [0024](adr/0024-masas-de-nudo-y-modal-con-dof-sin-masa.md) (masas de nudo y modal con grados de libertad sin masa); y del 2026-10-27, [0023](adr/0023-cargas-distribuidas-y-expresiones-en-el-yaml.md) y [0022](adr/0022-cargas-variables-mallas-estructuradas-y-mms.md) (cargas distribuidas, expresiones en el YAML, mallas estructuradas y soluciones manufacturadas). Anterior: [ADR 0021 — Secciones de marco y sección por fibras](adr/0021-secciones-de-marco-y-seccion-por-fibras.md): familia nueva `SectionRegistry` (sección YAML `sections`) con la base sin estado `Section` y `FiberSection`; los tres marcos Euler-Bernoulli tienen dos caminos excluyentes, `material` + propiedades geométricas (forma cerrada, sólo elástico lineal por la guarda `IS_LINEAR_ELASTIC`, que también aplica a `Frame2DTimoshenko`) o `section` + `n_ip` (elemento en desplazamientos integrado en Gauss-Legendre); `Element.materials()` para las comprobaciones agregadas y el gancho `from_yaml(data, resolve)` del lector para objetos de familia con referencias anidadas. La física es del usuario y está en [`docs/specs/FiberSection.md`](specs/FiberSection.md). Anterior: [ADR 0020 — Módulos de usuario](adr/0020-modulos-de-usuario.md): dos términos, los de FEAP — **programa principal** (Solidum estándar: elementos, materiales y solvers de elementos finitos clásicos) y **módulo de usuario** (una formulación no estándar en `solidum/user/<nombre>/`, que el programa principal no importa ni nombra y que el modelo carga explícitamente). La discontinuidad embebida es el primero, `discontinuities`; el segundo, `dissipation_control` (2026-09-29), el arco por disipación de Gutiérrez. El programa principal sólo ofrece piezas genéricas (familias de material con sección YAML, `REFERENCE_KWARGS`, gancho `prepare_step`, carga atómica de módulos que sólo añade entradas a los registros, cinemática pública en `solidum.elements.solid_2d`, problema por paso del arco `solidum.math.solvers.ArcProblem`); `tests/test_main_program_purity.py` vigila con tres controles (estructural, léxico con nombres derivados y en ejecución) que no importe ni nombre ningún módulo, y `tests/test_user_module_public_imports.py` que los módulos usen sólo su contrato público. Anterior: [ADR 0019 — Red de seguridad del análisis estático](adr/0019-red-de-seguridad-analisis-estatico.md): un modelo mal apoyado ya no devuelve basura en silencio — mecanismos rígidos detectados y descritos antes de resolver, equilibrio y pivotes nulos verificados tras resolver en el estático lineal, diagnóstico de tangente singular en el no lineal. Anterior: [ADR 0018 — Solver iterativo](adr/0018-solver-iterativo-krylov-amg.md): CG / MINRES con AMG a petición (`linear_algebra: iterative`), con los modos de cuerpo rígido derivados del nombre de los DOF como casi-núcleo; nunca automático, nunca falla en silencio; útil por memoria por encima de ~10⁵ DOF. Anterior: [ADR 0017 — Backend algebraico multihilo](adr/0017-backend-algebraico-pardiso.md): medido que **la factorización se lleva el 97 % del tiempo de un análisis y el ensamblaje el 1 %** (el ADR 0014 ya está amortizado); `PardisoSolver` opcional (`pip install solidum-fem[fast]`) con preferencia Cholesky → Pardiso → LU, ×4,7 a ×56 según talla y misma solución a 1e-16. Anterior: [ADR 0016 — Acoplamiento termomecánico](adr/0016-acoplamiento-termomecanico.md): estudio de viabilidad **sin código**. Verifica que la infraestructura ya admite nodos con `u` y `T` simultáneos (numeración por nombre de DOF, una sola `K`, BCs mixtas, masa y capacidad por el mismo operador, pipeline estático completo, VTK) y decide **acoplamiento débil unidireccional primero**, **deformación propia genérica `ε₀`** (`σ = C:(ε − ε₀)`, térmica como caso particular) almacenada **por punto de Gauss**, y **sin familia de elementos acoplados**. Anterior: [ADR 0015 — Corrector de Newton compartido](adr/0015-corrector-de-newton-compartido.md): un solo bucle de corrección (`NewtonCorrector`, con backend algebraico, Newton modificado, line search y telemetría) para los cinco solvers iterativos, que aportan su física en un `NewtonProblem` por paso; sin cambio de resultados. Anterior: [ADR 0014 — Ensamblaje por lotes](adr/0014-vectorizacion-por-lotes.md): familias derivadas de los contratos, estado interno por arreglos (`STATE_SCHEMA`) y un único kernel Numba cacheado (serie o paralelo con `prange`, bit a bit iguales) que recibe la cinemática y la constitutiva como funciones tipadas; el camino por elemento sigue siendo el contrato obligatorio y ambos coinciden a precisión de máquina; el post-proceso (`gauss_state`, VTK) también va por familia. Anteriores: [ADR 0013](adr/0013-orientacion-material-y-ortotropia.md) (orientación material), [ADR 0012 — Sólidos 3D y Voigt 6D](adr/0012-solidos-3d-y-voigt-6d.md) (convención Voigt 3D, cierre del contrato `internal_forces` por dominio explícito, API de caras 3D), [ADR 0011](adr/0011-robustez-newton-line-search.md) (robustez Newton), [ADR 0010](adr/0010-discontinuidades-interiores-embebidas.md) (embedded discontinuities; formulación del módulo de usuario `discontinuities`), [ADR 0009](adr/0009-analisis-modal-y-dinamico.md) (subsistema dinámico).

Si la sesión va sobre un componente concreto: ir directo a su spec en `docs/specs/<Nombre>.md` (o `docs/user/<módulo>/specs/<Nombre>.md` si es de un módulo de usuario) y su entrada en `docs/catalogo_<elementos|materiales|solvers|restricciones>.md` (las secciones de marco, en su propia sección del catálogo de elementos tras los marcos; los módulos de usuario, en la sección «Módulos de usuario — <módulo>» al final de cada catálogo).

---

## 2. Estructura del repositorio

```
solidum_fem/
├── Reglas.md, CLAUDE.md          ← Contrato y guía operativa
├── solidum/                        ← Código fuente (todo es programa principal salvo solidum/user/)
│   ├── core/                     ← Domain, Node, Element base, Material base, ThermalMaterial base, InterfaceMaterial base, Section base, LoadVector
│   ├── elements/                 ← truss, truss_quadratic (Truss2D3/Truss3D3), cable, frame/ (+ _section.py, constitutiva común de los marcos), frame3d, solid_2d/, solid_3d/ (hex8/hex20/hex27/tet4/tet10 + base _HigherOrderSolid3D), thermal/
│   ├── sections/                 ← secciones de marco (ADR 0021): fiber (FiberSection y sus primitivas)
│   ├── materials/                ← elastic, elastic_2d, elastic_3d, orthotropic_2d, plastic_1d, von_mises_{2d,3d}, drucker_prager_{2d,3d}, damage_{1d,2d,3d}, cable_1d, concrete_1d (+ concrete_confinement), thermal_conduction,
│   │                                interface/ (materiales de interfaz, ADR 0033: cohesivos y de adherencia-deslizamiento)
│   ├── bc/                       ← restricciones generadas (ADR 0032): EmbeddedReinforcement, interfaces de adherencia generadas
│   ├── mesh/                     ← mallas estructuradas (ADR 0022) y localización de puntos (ADR 0032)
│   ├── user/                     ← módulos de usuario (ADR 0020), carga explícita; hoy dos:
│   │                                discontinuities/ (CST_Embedded2D, seguimiento de grieta con su registro,
│   │                                DiscontinuityState, constantes) y dissipation_control/ (DissipationArcLengthSolver)
│   ├── math/
│   │   ├── solvers/              ← corrector (bucle de Newton compartido, ADR 0015), linear, nonlinear,
│   │   │                            arclength (+ArcProblem), indirect_displacement, modal, newmark (+HHT),
│   │   │                            central_difference, harmonic, response_spectrum, theta_method
│   │   ├── linalg/               ← dispatcher, eigen
│   │   ├── mass_lumping.py       ← HRZ canónico (ADR 0009 fase 2)
│   │   ├── modal_response.py     ← free_vibration + SRSS/CQC + helpers de espectros
│   │   ├── integration.py        ← QuadratureRegistry
│   │   ├── batch/                ← ensamblaje por lotes (ADR 0014): firmas, esquema de estado, FamilyState, kernels de familia (serie/paralelo, post-proceso, COO→CSR), postprocess
│   │   └── geometry.py, damping.py, convergence.py
│   ├── results.py                ← SolveResult, ModalResult, TransientResult,
│   │                                HarmonicResult, ResponseSpectrumResult
│   ├── registry.py, constants.py, logging.py
│   └── utils/                    ← YAML parser, gmsh parser, VTK exporter
├── tests/                        ← pytest, recuento vigente en STATUS.md; tests/user/<módulo>/ para cada módulo de usuario
│                                    (hoy tests/user/discontinuities/test_disc_* y tests/user/dissipation_control/test_dctl_*); tests/validation/ contra benchmarks publicados o analítico cerrado: 2D (Lamé, NAFEMS LE1, MacNeal-Harder, Bathe wave, Hill J2) + 3D lineales (cubo Lamé 3D, MacNeal 3D) + 3D no lineales A.bis (DP3D vs cono, Damage3D uniaxial, VM3D cilindro Hill 3D) + 3D cuadráticos A.ter (cubo Lamé Hex20/Hex27/Tet10 exacto, MacNeal Hex20 6×1×1 → 97% u_EB, patch triquadrático Hex27 exacto, cross-check 9 smoke tests elemento × material 3D no lineal)
├── docs/
│   ├── adr/                      ← 0001-0043: decisiones arquitecturales
│   ├── specs/                    ← una por componente del programa principal: contrato + acceptance
│   ├── user/<módulo>/specs/      ← specs de cada módulo de usuario (hoy user/discontinuities/specs/ y
│   │                                user/dissipation_control/specs/)
│   ├── referencias/              ← PDFs/papers citados desde ADRs y specs (tesis Retama 2010, etc.)
│   ├── catalogo_*.md             ← índices navegables por dominio
│   ├── ROADMAP.md, STATUS.md,
│   ├── MATRIZ.md, ONBOARDING.md  ← documentos navegacionales (este set)
├── manuals/
│   ├── sources/{reference,user,architecture,examples}/  ← markdown fuente
│   ├── build_*_manual.py         ← un builder por manual (Reference, User, Architecture, Example); salida en LaTeX/PDF
│   └── glossary.md               ← (pendiente) glosario ES↔EN para regenerar manuales en inglés
├── examples/                     ← YAMLs de ejemplo (estático, modal, transitorio) y, en carpetas propias,
│                                    los ejemplos del manual de ejemplos (run.py → resultados.json + figuras)
├── README.md, CONTRIBUTING.md, CITATION.cff, LICENSE, LICENSE.GPL
└── pyproject.toml
```

---

## 3. Comandos esenciales

```bash
# Tests
python -m pytest tests/ -q                # suite completa, incluidos tests/user/ (~11 min en Windows, ver STATUS.md)
python -m pytest tests/test_modal.py -q   # un solo módulo

# Manuales (regenerar tras cambios en sources/)
python manuals/build_reference_manual.py
python manuals/build_user_manual.py
python manuals/build_architecture_manual.py
python manuals/build_example_manual.py              # usa los resultados guardados
python manuals/build_example_manual.py --recalcular  # re-ejecuta antes los ejemplos

# Pipeline YAML end-to-end
python -c "import solidum; print(solidum.run_yaml('examples/<archivo>.yaml'))"
```

---

## 4. Memoria del proyecto

Hay dos memorias que persisten entre sesiones:

- **`.claude/memory/MEMORY.md`** (dentro del repo) y los `*.md` que indexa: feedback del usuario, estado de proyecto, referencias externas. **Cárgalas al arranque siguiendo el índice**. Tipos: `user`, `feedback`, `project`, `reference`. Vive en el repo —sincronizada por OneDrive entre las varias PCs del usuario— y está excluida de git por `.gitignore`. **No crear memoria del agente en `~/.claude/projects/.../memory/`**: ese directorio existe pero está vacío y no se sincroniza. Protocolo en [CLAUDE.md](../CLAUDE.md).
- **`docs/specs/<Nombre>.md`** (y `docs/user/<módulo>/specs/<Nombre>.md` en los módulos de usuario): memoria *física* y *numérica* de cada componente. Donde se guarda la formulación rigurosa.

**Antes de actuar**: si la memoria menciona una decisión, **verificar que sigue vigente** consultando el código (los memos envejecen).

---

## 5. División de dominios — qué decide el agente vs el usuario

Resumen ágil de Reglas.md §3 (no la sustituye; léela entera al menos una vez).

- **Decide el agente, reporta una frase**: plumbing y arquitectura — registry, decoradores, scaffolding, type hints, refactor zonal, vectorización, caché, manejo sparse, clases base, semántica trial/commit, API pública (`SolveResult`, `solidum.run*`), contrato de los módulos de usuario. Desde el 2026-09-29 el usuario delega por completo la arquitectura: **no se le presenta ninguna decisión de software** y sólo se le explica si lo pide.
- **Decide el usuario, el agente propone con ecuaciones + test analítico**: formulación física-matemática — matriz `B`, return mapping, criterios de convergencia, constantes con significado físico, traducción de convenciones bibliográficas.
- **Estándar o módulo de usuario**: el agente aplica el criterio de admisión de Reglas.md §1; sólo si no decide, pregunta al usuario.
- **Prueba para clasificar**: ¿cambia alguna ecuación o algún resultado físico? Sí → usuario. No → agente, salvo la clasificación estándar / no estándar que el criterio de Reglas.md §1 no resuelve, que es del usuario.

---

## 6. Protocolo de cambios — qué tipo de cambio merece qué artefacto

Resumen ágil de Reglas.md §4 (la fuente es ese párrafo).

| Tipo de cambio                                          | Artefacto                                                       |
|---------------------------------------------------------|-----------------------------------------------------------------|
| Plumbing pequeño                                        | Una frase en el commit.                                         |
| Refactor zonal (centralización, renombre estructural)   | Diff + rationale en commit + actualización de specs/manuales.   |
| Cambio físico sobre componente existente                | Ecuaciones + diff + test analítico. Visto bueno antes de commit si toca formulación. |
| Componente nuevo estándar (elemento / material / solver) | Spec primero (`docs/specs/<Nombre>.md`), cuyo primer paso es el criterio de admisión (Reglas.md §1): bloque `admission` con `textbooks` y `general_codes` de las listas cerradas, escritos con sus identificadores canónicos (`ADMISSION_TEXTBOOKS` y `ADMISSION_GENERAL_CODES` en `solidum/tools/spec.py`) → implementación → catálogo. |
| Componente no estándar (formulación que no es FEM clásico) | Módulo de usuario (ADR 0020): código en `solidum/user/<nombre>/`, spec en `docs/user/<nombre>/specs/`, tests en `tests/user/<nombre>/`, sección «Módulos de usuario — <nombre>» al final del catálogo; scaffolding con `/solidum-new <kind> <Name> --user <nombre>`. El programa principal sólo gana piezas genéricas. Si es estándar lo decide el criterio de admisión (Reglas.md §1); si no decide, preguntar. |
| Variante de componente existente                        | Spec corta (solo lo que cambia) + nota en catálogo si es seleccionable por YAML. Sin ADR. |
| Cambio arquitectural grande                             | ADR en `docs/adr/000N-titulo.md` antes o junto al commit.       |

---

## 7. Convenciones críticas a no olvidar

- **Signos**: convención única del proyecto (Reglas.md §5). 2D interno = stress-resultant; 2D público (`internal_forces`) = sagging-positivo de vigas. La traducción B↔A vive dentro de las fuerzas internas de cada elemento 2D (`compute_element_forces`, que pide el método plantilla `internal_forces()`).
- **Idioma**: política híbrida por capa (Reglas.md §6 — política revisada 2026-05-20 al abrir el repo al público). Externa pública (README, CITATION, CONTRIBUTING, paper.md, manuscritos) en **inglés**; manuales **bilingües ES+EN** (español canónico, inglés generado por la IA con glosario terminológico — glosario pendiente en `manuals/glossary.md`); documental navegacional (STATUS, ROADMAP, ONBOARDING, MATRIZ, catálogos) en **español**; interna técnica (specs, ADRs, docstrings, commits) en **español**; identificadores de código en **inglés**. Detalle en `Reglas.md` §6.
- **Térmico** (Reglas.md §5): `q̄ > 0` ⇔ flujo **saliente** del dominio (enfriamiento); borde sin condición ⇒ adiabático. El problema térmico **no usa notación Voigt** — `∇T` es un vector genuino, así que la matriz `B` es el gradiente crudo `∂N/∂x` y los elementos declaran `FLUX_DIM`, no `STRAIN_DIM`. Defaults **invertidos** respecto a la dinámica estructural: capacidad `lumped` y `θ = 1`, ambos por el principio del máximo de la ecuación de difusión.
- **Unidades**: el sistema no convierte. El usuario es responsable de la consistencia (Reglas.md §5 + ADR 0008).
- **Tolerancias**: patrón `f ≤ atol + rtol · escala` con escala adimensional autoderivada (ADR 0006 / 0007). No introducir constantes hardcoded.

---

## 8. Antes de commitear

1. `python -m pytest tests/ -q` verde (recuento vigente en [STATUS.md](STATUS.md), medido con los extras `fast` e `iterative` instalados; sin ellos, los tests de Pardiso y AMG se saltan solos). Si el cambio toca un módulo de usuario o una pieza genérica que usa, incluir `tests/test_main_program_purity.py` (el programa principal no importa ni nombra ningún módulo; los nombres vigilados se derivan solos, no hay que dar de alta el módulo) y `tests/test_user_module_public_imports.py` (el módulo sólo usa el contrato público del programa principal).
2. Si el cambio afecta a un componente con spec: actualizar la spec en el mismo commit si la formulación cambió, o subir `status: validated` si el componente se acaba de validar.
3. Si el cambio renombra/elimina símbolos públicos: barrer specs, catálogos y manuales que los mencionen, en el mismo commit.
4. **Hooks**: el repo no define hooks de pre-commit; la puerta de calidad es la suite completa del punto 1 más el CI de GitHub Actions. Si en el futuro se añaden hooks, no usar `--no-verify`.
5. **Commit message**: en español, descriptivo, una línea + cuerpo si hace falta. Co-autoría con Claude al pie es opcional.

---

## 9. Si te bloqueas

- **Falta contexto sobre un componente**: ir a su spec, no a chat con el usuario.
- **Falta contexto histórico sobre una decisión**: buscar en `docs/adr/`. Si no está, es señal de que la decisión no se ha tomado formalmente: si es de arquitectura, tomarla y registrarla; si toca física, preguntar al usuario.
- **El usuario delega "decide tú"**: **responsabilidad amplificada, no descarga**. Aplicar reglas + memoria + juicio arquitectural. Saltarse cualquiera produce decisiones plausibles pero mal alineadas. Ver `Reglas.md` §2-§3.
- **Una decisión sale del catálogo de los tipos del §6**: aplicar la prueba del §5 (¿cambia alguna ecuación o algún resultado físico?). Si no, decidir, documentar y reportar en una frase, salvo que sea una clasificación estándar / no estándar que el criterio de admisión no resuelve: esa la decide el usuario.

---

## 10. Lo que este documento NO es

- **No es un tutorial de FEM**: presupone formación del lector (el usuario tiene doctorado en mecánica del medio continuo).
- **No es la documentación del API**: el manual de referencia (`manuals/Reference_manual.pdf`) cumple ese rol.
- **No es un changelog**: para eso está `git log` y los ADRs.
- **No reemplaza Reglas.md**: si discrepan, manda Reglas.md.

---

*Última actualización: 2026-11-10 — §0 añade el concreto de Mander, los materiales de interfaz (ADR 0033), el refuerzo embebido (ADR 0032), las etapas, la continuidad y las masas de nudo (ADR 0024–0031) y el seguimiento de grieta del módulo `discontinuities`, cuya ley cohesiva pasa al programa principal; recuento al día. §1 apunta al ADR 0033 como último aceptado y enumera los del 0022 al 0032. §2 añade `materials/interface/`, `concrete_1d`, `truss_quadratic`, `bc/`, `mesh/`, `InterfaceMaterial` y `LoadVector`, y la carpeta de ADR llega al 0033.*

*Anterior 2026-09-29 (tercera entrada del día) — **Sección por fibras de los marcos, etapa 1 (ADR 0021).** §0 añade la plasticidad distribuida en la sección de los tres marcos Euler-Bernoulli, la restricción del camino con material a materiales elásticos lineales y la sección de marco en el recuento; `FiberSection` sale de «lo que no resuelve aún» y entran la sección por fibras de `Frame2DTimoshenko` (etapa 2) y la regularización del ablandamiento. §1 apunta al ADR 0021 como último aceptado y dice dónde están las secciones en el catálogo. §2 añade `solidum/sections/`, la base `Section` y `frame/_section.py`.*

*Anterior 2026-09-29 (segunda entrada del día) — **Segundo módulo de usuario y frontera endurecida.** §0 añade el módulo `dissipation_control` (`DissipationArcLengthSolver`, fuera del programa principal por el criterio de admisión) y el recuento de componentes: 13 solvers en el programa principal y 2 módulos de usuario. §1 describe los tres controles del test de pureza, la carga atómica de sólo añadir, las rutas públicas (`solidum.elements.solid_2d`, `ArcProblem`) y el test de imports públicos. §2 añade `dissipation_control/` en código, specs y tests, y retira `dissipation_arclength` de `solidum/math/solvers/`. §6: el bloque `admission` se escribe con los identificadores canónicos de `solidum/tools/spec.py`. §8 incluye el test de imports públicos.*

*Anterior 2026-09-29 — **Criterio de admisión en el protocolo.** §5 y §9: la prueba para clasificar una decisión deja al usuario la clasificación estándar / no estándar que el criterio de Reglas.md §1 no resuelve. §6: el componente nuevo estándar empieza por el criterio de admisión, declarado en el bloque `admission` de la spec.*

*Anterior 2026-09-24 — **ADR 0020: módulos de usuario.** §0 presenta la discontinuidad embebida como módulo de usuario `discontinuities`, con su carga explícita, y el catálogo de materiales del programa principal sin el cohesivo; §1 apunta al ADR 0020 como último aceptado y a las specs de los módulos; §2 añade `solidum/user/`, `docs/user/<módulo>/specs/` y `tests/user/`, y completa las listas de materiales y solvers; §6 añade el componente no estándar como destino propio; §3 y §8 dejan de copiar recuentos de tests (autoridad: STATUS) y §8 incorpora el test de pureza del programa principal.*

*Anterior 2026-08-25 — **Etapa 8 cerrada: análisis térmico (núcleo mínimo C1)**. §0 recoge la nueva capacidad —conducción estacionaria y transitoria, 2D y 3D— y acota lo que sigue fuera de alcance dentro de esa línea (convección, radiación, `k(T)`, cambio de fase, acoplamiento). §7 añade las convenciones térmicas críticas: signo del flujo saliente, ausencia de notación Voigt (`∇T` es un vector, no un tensor comprimido) y los dos defaults invertidos respecto a la dinámica estructural —capacidad `lumped` y `θ = 1`—, ambos por el principio del máximo de la ecuación de difusión. Recuentos actualizados a 1148 tests.*

*Anterior 2026-08-25 — **Saneamiento de la capa de manuales**. Los tres PDFs llevaban desde el 20-mayo sin regenerarse, anteriores a A.bis y A.ter. Causa raíz: `build_reference_manual.py` enumeraba a mano las specs que entraban al PDF, y esa lista dejaba fuera 23 de 46 specs (todo el subsistema 3D, la fractura embebida y 8 solvers) **sin producir error alguno**, mientras la portada afirmaba estar generada automáticamente desde `docs/specs/`. Ahora la agrupación se deriva del contrato de cada spec (`kind`, `strain_dim`, `dof_names`, `material_contract`) vía `collect_specs()`, y una spec no clasificable **aborta el build nombrándola**; [`tests/test_manual_coverage.py`](../tests/test_manual_coverage.py) blinda el invariante. Reference manual 175 → 340 páginas con 46/46 specs. En el User manual se escribieron desde cero las secciones de **elementos 3D** (Hex8, Tet4, Hex20, Hex27, Tet10), **materiales 3D** y **cohesivos**, **discontinuidades embebidas** y `DissipationArcLengthSolver`. Corregidas dos afirmaciones falsas por antigüedad: "3D no implementado todavía" (02_arquitectura) y "análisis dinámicos transitorios no implementados" (manual de arquitectura). Suite 970 → 973. Fuera de alcance deliberado: `manuals/glossary.md` y la generación en inglés, que merecen sesión propia.*

*Anterior 2026-05-27 — **Sub-etapa A.ter cerrada por completo (sub-fases 1, 2, 3, 4, 5)**: sólidos 3D cuadráticos con validación externa NAFEMS publicada. **Sub-fase 4 entregada esta sesión**: dos archivos de validación nuevos. [`tests/validation/test_nafems_le10.py`](../tests/validation/test_nafems_le10.py) — NAFEMS LE10 thick plate pressure (5 tests verdes Hex20+Hex27, σ_yy(D) ≈ −5.38 MPa contra canónico; hallazgo: el "thickness = 0.6 m" canónico es half-thickness, espesor total = 1.2 m, documentado). [`tests/validation/test_lame_cylinder_3d.py`](../tests/validation/test_lame_cylinder_3d.py) — Lamé thick cylinder 3D (6 tests verdes Hex20+Hex27, solución analítica cerrada Timoshenko-Goodier §28 vs cada Gauss, error L²-rel < 4% en σ y < 2% en u_r). **Primera demostración cuantitativa de la capacidad isoparamétrica curva** del proyecto: mid-edges automáticos sobre la superficie cilíndrica. LE2 estricto descartado por ser benchmark shell, reemplazado conceptualmente por Lamé 3D (extensión natural del 2D del proyecto, citable como Timoshenko §28). Tet10 sobre superficie curva con descomposición hex→5tets diverge: 2 tests skip con motivo arquitectural, nueva deuda técnica #8. Suite 959 → 970 (+11 tests).

Anterior 2026-05-27 — **Sub-etapa A.ter sub-fases 1, 2, 3, 5**: sólidos 3D cuadráticos sobre base centralizada `_HigherOrderSolid3D`. Tres elementos nuevos entregados con sus specs validadas: **Hex20** serendípito 20 nodos (60 DOFs, default `hex_3x3x3`, cara Quad8), **Hex27** Lagrangiano triquadrático 27 nodos (81 DOFs, default `hex_3x3x3`, cara Quad9), **Tet10** cuadrático 10 nodos (30 DOFs, default `tet_4` Stroud orden 2 + masa `tet_15` Keast orden 5 fija, cara Tri6). Suite 877 → 959.

Anterior 2026-05-21 — Sub-etapa A.bis cerrada: materiales 3D no lineales (VonMises3D, DruckerPrager3D, IsotropicDamage3D) con tangente algorítmica consistente sobre Voigt 6D y campaña de validación 3D consolidada (3 benchmarks publicados, 11 tests).*
