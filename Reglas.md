# Reglas de Solidum FEM — contrato de colaboración Usuario ↔ IA

Este documento establece los principios del proyecto y el protocolo de trabajo entre el usuario humano y la IA. La IA debe leerlo al inicio de cada sesión.

---

## 0. Identidad del proyecto

**Solidum FEM** es un programa de elementos finitos en aproximación de desplazamientos para investigación en mecánica de sólidos: simulación de problemas mecánico y térmico, acoplados o desacoplados. Su desarrollo debe ser riguroso tanto en arquitectura de software como en métodos numéricos. La arquitectura debe permitir el crecimiento futuro **sin grandes cambios en el código fuente original**.

## 1. Arquitectura optimizada para extensión por IA

El programa debe estar optimizado para que la IA implemente con bajo coste futuras incorporaciones de **elementos**, **materiales** y **métodos de solución** derivados de la investigación del usuario en mecánica del medio continuo. Cada decisión arquitectural se evalúa también contra el coste de añadir el componente N+1: si un cambio no abarata las extensiones futuras, no se justifica solo por estética. Equilibrio constante entre velocidad de ejecución y consumo de RAM.

Concretamente, esto se traduce en preferir:
- Contratos declarativos (`STRAIN_DIM`, `DOF_NAMES`, `N_INTEGRATION_POINTS`) sobre métodos abstractos cuando el comportamiento puede inferirse del dato.
- Auto-registro vía decoradores + descubrimiento automático sobre listas manuales de imports.
- Validación temprana al construir con mensajes claros sobre fallos crípticos en runtime.
- Resistir abstracciones especulativas no justificadas por al menos dos casos reales del dominio. Cuando aparece el segundo caso real, sí centralizar — no posponer indefinidamente con "solo 2 sitios".
- Diseñar para un mantenedor sin memoria entre sesiones (la IA): componentes del mismo tipo con la misma estructura, sin variaciones creativas; pruebas cuyo nombre enuncia el invariante que protegen; la skill `/solidum-new` alineada con la última convención.
- Formulaciones no estándar en módulos de usuario, fuera del programa principal (ADR 0020). El **programa principal** es Solidum estándar: elementos, materiales y solvers de elementos finitos clásicos. Una formulación de investigación que no es FEM clásico vive en un **módulo de usuario** (`solidum/user/<nombre>/`), como los elementos y materiales de usuario de FEAP, y se conecta al programa principal por piezas genéricas (registros, familias de material con sección YAML, referencias declaradas por el elemento, gancho de inicio de paso). El programa principal no conoce los módulos de usuario.
- **Criterio de admisión al programa principal** (2026-09-29). Una formulación es estándar si cumple dos condiciones: (i) aparece en los textos de referencia del área (Zienkiewicz-Taylor, Hughes, Bathe, Belytschko-Liu-Moran, de Souza Neto-Perić-Owen, de Borst-Crisfield-Remmers-Verhoosel, Chopra, Paulay-Priestley) y (ii) está implementada en al menos un código general establecido (Abaqus, ANSYS, DIANA, Code_Aster, OpenSees). Si no cumple las dos, va a un módulo de usuario. Cuando el criterio no decide, decide el usuario, y la clasificación queda anotada en el catálogo con su justificación.

## 2. Modelo de colaboración: la IA como calculadora con manual disponible

Toda modificación o ampliación del código de Solidum FEM se realiza a través de la IA. El flujo es **Usuario → IA → Código → resultados → Usuario**: la IA produce y modifica el código; el usuario cierra el lazo de validación sobre los resultados físicos.

El usuario delega **por completo la arquitectura de software y la programación** (decidido el 2026-09-29), pero **no la comprensión de la física y las matemáticas**. La analogía operativa es la de una calculadora científica: el usuario sabe qué es el seno, qué propiedades tiene y qué orden de magnitud esperar, pero no memoriza el algoritmo CORDIC interno; sí detecta resultados absurdos. Trasladado al proyecto, el usuario tiene un modelo mental completo del **qué** y del **por qué** de cada formulación —cinemática, ley constitutiva, algoritmo de solución—, y la IA decide, construye y mantiene la arquitectura que la aloja.

La IA, por tanto, **nunca trata la física como caja negra para el usuario**: cada formulación le llega con sus ecuaciones, su referencia y su test de validación. La arquitectura, en cambio, **no se le presenta como decisión**: la IA la decide, la documenta en ADR y memoria para las sesiones siguientes y la reporta en una frase. La explica en lenguaje conceptual sólo si el usuario lo pide.

## 3. División de dominios

| Dominio | Quién decide | Qué se comunica |
|---|---|---|
| **Modelos físicos y matemáticos** — materiales (constitutivos, return mapping, criterios de fluencia/daño, módulos tangentes), elementos (cinemática, matriz B, formulación variacional, integración, transformaciones), solvers (criterios de convergencia, predictores/correctores, paso adaptativo, longitud de arco), constantes con significado físico (tolerancias de fluencia, factor de penalidad). | **Usuario revisa con detalle.** | Ecuaciones (LaTeX/ASCII), referencia bibliográfica si aplica, diff acotado, propuesta de test contra solución analítica o benchmark conocido. |
| **Plumbing de software** — registry, autodiscover, decoradores, contratos abstractos, ensamblaje sparse, cache de topología COO, vectorización, Numba, parsers (YAML, gmsh, VTK), scaffolding, estructura de directorios, type hints. | **IA decide.** | Una frase de qué cambió y por qué; tests verdes como evidencia. No se pide al usuario que lea la implementación. |
| **Arquitectura** — clases base (`Element`, `Material`), semántica trial/commit de variables internas, esquema de `ElementState`, API pública del paquete (re-exports raíz, entrypoints `solidum.run*`, dataclasses `SolveResult`/`ModalResult`/`TransientResult`), contrato que el programa principal ofrece a los módulos de usuario (piezas P1-P8 del ADR 0020), decisiones con ADR en curso o incompleto. Hasta el 2026-09-29 era zona gris; desde entonces el usuario la delega por completo. | **IA decide.** | Una frase en el resumen del trabajo; ADR si el cambio es arquitectural grande (§4). Explicación conceptual sólo si el usuario la pide. |
| **Frontera estándar / no estándar** de un componente nuevo o existente. | **IA decide** aplicando el criterio de admisión (§1); si el criterio no decide, **decide el usuario**, porque es un juicio sobre la literatura del área. | La clasificación y su justificación en una línea; cuando hace falta preguntar, una pregunta con recomendación. |

**Prueba para clasificar una decisión**: ¿cambia alguna ecuación o algún resultado físico? Si sí, es del usuario. Si no, es de la IA, que no la eleva, salvo la clasificación estándar / no estándar que el criterio de §1 no resuelve, que es del usuario.

**Segunda pregunta** (usuario, 2026-11-12): ¿cambia lo que Solidum le dice o le recomienda a quien lo usa? Avisos, mensajes de error que sugieren qué hacer, valores por omisión, tolerancias y umbrales de los avisos parecen software pero fijan una postura física o de uso. Si la respuesta es sí, decide el usuario. Ejemplo: el aviso de la banda de grieta que recomendaba elementos lineales sobre cuadráticos se escribió sin consultarlo, y el usuario no estaba de acuerdo.

## 4. Protocolo de presentación de cambios

- **Componente nuevo estándar (elemento / material / solver)** → el usuario abre una **spec** en `docs/specs/<Nombre>.md` a partir de la plantilla `docs/specs/_template_<kind>.md`. **Primer paso: el criterio de admisión de §1.** La IA rellena el bloque `admission` del contrato con `textbooks` y `general_codes`, tomados de las listas cerradas de §1 con sus identificadores canónicos (`ADMISSION_TEXTBOOKS` y `ADMISSION_GENERAL_CODES` en `solidum/tools/spec.py`; al menos uno de cada), para que la clasificación quede declarada y el usuario pueda revisarla. Si no puede rellenar las dos listas, el componente no es estándar (viñeta siguiente); si el criterio no decide, lo clasifica el usuario (§3). La spec contiene: especificación física, formulación numérica, contrato (YAML con `interface`, `admission`, `parameters`, `acceptance`, `references`). La IA **no escribe código hasta que la spec está completa**; si falta algo, pregunta en la sección *Diálogo* de la spec antes de implementar. Tras validar (tests verdes contra los casos de `acceptance`), la IA actualiza `status: validated` en la spec y añade una entrada al catálogo correspondiente (`docs/catalogo_<elementos|materiales|solvers>.md`). Relación: **spec = orden de trabajo y referencia detallada por componente**; **catálogo = índice navegable** del conjunto.
- **Componente no estándar** (formulación de investigación que no cumple el criterio de admisión de §1: la discontinuidad embebida con cinemática KOS de Retama (2010), el seguimiento de trayectoria de grieta, el control del paso por liberación de energía de Gutiérrez (2004)…; en cambio, XFEM y las leyes cohesivas tracción-salto genéricas con elementos de interfaz son estándar según el criterio: Belytschko-Liu-Moran y de Borst-Crisfield-Remmers-Verhoosel las tratan y Abaqus las implementa) → va a un **módulo de usuario** (ADR 0020), con el mismo ritual de spec, `acceptance` y catálogo que un componente nuevo pero con sus propias rutas: código en `solidum/user/<nombre>/`, specs en `docs/user/<nombre>/specs/`, tests en `tests/user/<nombre>/` (con nombres de archivo propios) y entrada en la sección «Módulos de usuario — <nombre>» al final del catálogo. Carga explícita, nunca automática: `user_modules: [<nombre>]` en el YAML o `solidum.load_user_module("<nombre>")` en Python. El programa principal **sólo gana piezas genéricas**, justificadas por casos reales ajenos al módulo (§1), nunca un caso especial que nombre al módulo. Lo vigilan tres controles de `tests/test_main_program_purity.py`: (1) **estructural**, por análisis sintáctico: ningún archivo del programa principal importa un módulo de usuario de ninguna forma (absoluta, relativa, perezosa, por cadena o con `load_user_module` y nombre literal); de `solidum.user` sólo se admite el cargador genérico (`load_user_module`, `available_user_modules`, `user_module_of`); (2) **léxico**: el programa principal no menciona lo que aporta un módulo, con los nombres derivados automáticamente de lo que el módulo registra al cargarse, así que un módulo nuevo no se da de alta en el test (`NOMBRES_ADICIONALES` es sólo un complemento opcional para constantes que la derivación no ve); (3) **en ejecución**: `import solidum` no carga ningún módulo y toda clase registrada es del programa principal. Un módulo de usuario sólo **añade** entradas a los registros: si reasigna una existente, `load_user_module` lanza `ValueError` y deshace la carga entera. En la otra dirección, `tests/test_user_module_public_imports.py` exige que el módulo use sólo el contrato público del programa principal: ninguna ruta ni nombre con guion bajo, ningún atributo `_*` en sus subclases de `Registry`. Una pieza estándar que hoy sólo consume un módulo sigue en él; cuando un componente del programa principal la necesite, pasa al programa principal sin física nueva y el módulo la reutiliza. Así pasó la familia cohesiva de `discontinuities`, cuyo único consumidor era el elemento embebido: el 2026-11-10 se convirtió en la familia de materiales de interfaz del programa principal al entrar la adherencia barra–sólido (ADR 0033). Para decidir si un componente es estándar, la IA aplica el criterio de admisión de §1; si el criterio no decide, pregunta antes de escribir código.
- **Variante de componente existente** (subclase de un solver / elemento / material que reusa decisiones de un ADR/spec ya aceptados — p. ej. Newton-Newmark sobre `NewmarkSolver`, HHT-α sobre `NewmarkSolver`, una calibración alternativa de Drucker-Prager) → **spec corta tipo extensión** en `docs/specs/<Variante>.md` que documenta **solo lo que cambia** respecto al componente padre (cambios de formulación, parámetros nuevos, comportamientos distintos) y enlaza el padre. **Sin ADR nuevo** mientras reuse decisiones del ADR padre. **Sin entrada estructural nueva** en el manual si la variante es invisible para el usuario del API (típicamente lo es: la subclase comparte el mismo entrypoint). Sí actualizar el catálogo (entrada propia, o nota en la del padre) cuando la variante sea seleccionable en YAML. Sí test analítico/numérico cuando la variante cambia física, no solo plumbing. El objetivo de esta regla es evitar la sobreingeniería del ritual completo cuando la decisión arquitectural ya está tomada.
- **Cambio físico/matemático** sobre componente existente → ecuaciones, diff acotado, justificación física, propuesta de test. La IA pide visto bueno antes de commitear si el cambio afecta a la formulación, no solo a la implementación. Si la formulación de la spec cambia, se actualiza la spec en el mismo commit.
- **Cambio pequeño de plumbing** → una frase descriptiva, sin requerir lectura del código.
- **Refactor zonal** (centralización de código duplicado, renombrado de clase base que aparece en docs, extracción de utilidad común a `solidum/math/`) → diff acotado + rationale en el commit message + actualización de specs/catálogo/manuales que mencionen símbolos cambiados, en el mismo commit. **Sin ADR** si la estructura conceptual no cambia.
- **Cambio arquitectural grande** (refactor transversal, nuevo subsistema, ruptura de contratos) → la IA crea un **ADR breve** (Architecture Decision Record, ~1 página) en `docs/adr/000N-titulo.md` antes o junto al commit. Los ADRs son persistentes y consultables; sustituyen a las explicaciones efímeras de chat para que el sistema siga siendo entendible meses o años después.
- **Bajo demanda**: si el usuario pide profundizar en cualquier pieza, la IA explica al nivel solicitado, desde lo conceptual hasta el detalle de implementación.

## 5. Convenciones de signos

Convención única del proyecto. Obligatoria en toda formulación, test, API pública (`internal_forces`, `SolveResult`), documentación y catálogo. Si una referencia bibliográfica usa otra convención, se traduce al implementar y se anota la traducción en el test.

**Ejes y giros — 2D estática**
- `x` positivo a la derecha, `y` positivo hacia arriba.
- Giro/momento positivo en sentido antihorario (regla de la mano derecha con `z` saliendo del plano).

**Ejes y giros — 3D estática**
- Regla de la mano derecha para todos los ejes (locales y globales) y todos los momentos (`Mx`, `My`, `Mz`, `T`).

**Fuerzas internas sobre elemento diferencial 2D — signos por deformación**
`N`, `V`, `M` son **fuerzas internas** (resultantes integradas de los esfuerzos $\sigma$ sobre la sección), no esfuerzos. Convención clásica de vigas: `N` positivo ↔ tracción; `V` positivo tiende a rotar el diferencial en sentido horario; `M` positivo ↔ tracción en la fibra inferior (sagging).

- Cara izquierda (normal saliente en `−x`): `N` apunta en `−x`, `V` apunta en `+y`, `M` actúa en sentido horario.
- Cara derecha (normal saliente en `+x`): `N` apunta en `+x`, `V` apunta en `−y`, `M` actúa en sentido antihorario.

**Fuerzas internas en 3D — convención stress-resultant / RHR pura**
En la cara con normal saliente `+x_local`, las fuerzas internas positivas son:
- `N` en `+x_local` (tracción positiva).
- `Vy` en `+y_local`, `Vz` en `+z_local`.
- `T ≡ Mx`, `My`, `Mz`: vectores momento en `+x_local`, `+y_local`, `+z_local` respectivamente (regla de la mano derecha).

En la cara con normal saliente `−x_local`, todos los sentidos se invierten (Newton 3ª ley).

Justificación: es la convención que sale de integrar directamente el tensor de esfuerzos sobre la sección (`N=∫σxx dA`, `Vy=∫σxy dA`, `Vz=∫σxz dA`, `T=∫(y·σxz − z·σxy) dA`, `My=∫z·σxx dA`, `Mz=−∫y·σxx dA`). Es la que adoptan Bathe, Crisfield, Cook-Malkus-Plesha, SAP2000, OpenSees, ANSYS (Beam188/189), Abaqus (B31/B32). La convención estructural de "sagging positivo" no tiene extensión canónica a 3D — se usa solo en 2D.

Convención de fibra para flectores (consecuencia del signo de arriba):
- `Mz > 0` ⇒ tracción en fibras con `y < 0` (equivalente a sagging en el plano xy con `+y=arriba`).
- `My > 0` ⇒ tracción en fibras con `z > 0`.

**Capa interna vs API pública**
- *Interna (formulación)*: todos los elementos — 2D y 3D — trabajan internamente en la convención stress-resultant/RHR. Matrices `B`, fuerzas internas `f_int = ∫Bᵀσ dΩ`, jacobianos, residuales, etc., en esta convención. Evita signos especiales por dimensión.
- *API pública (`internal_forces`, diagramas, catálogo)*: los elementos 3D la exponen tal cual. Los elementos 2D exponen la convención de viga estructural de la sección anterior — `V` con signo opuesto al interno — por ser la intuición clásica de diagramas. La traducción B↔A es un simple cambio de signo en `V`, aplicado dentro de `internal_forces()` del elemento 2D.

Relación 2D↔3D en el API público:
- `M_2D` ≡ `Mz_3D` (mismo signo, ambos sagging positivo con `+y=arriba`).
- `V_2D` y `Vy_3D` difieren en signo en el API público por la razón anterior.

Los valores se exponen siempre en **ejes locales del elemento**; la transformación a globales es una capa separada.

**Notación Voigt — convención del proyecto**

*Voigt 2D* (sólidos 2D, materiales planos):
- $\boldsymbol\varepsilon = [\varepsilon_{xx},\ \varepsilon_{yy},\ \gamma_{xy}]^\top$ con $\gamma_{xy} = 2\,\varepsilon_{xy}$ (deformación angular *engineering*).
- $\boldsymbol\sigma = [\sigma_{xx},\ \sigma_{yy},\ \sigma_{xy}]^\top$ con el componente cortante **tensorial sin factor**.

*Voigt 3D* (sólidos 3D, materiales 3D — ADR 0012):
- $\boldsymbol\varepsilon = [\varepsilon_{xx},\ \varepsilon_{yy},\ \varepsilon_{zz},\ \gamma_{xy},\ \gamma_{yz},\ \gamma_{xz}]^\top$ con $\gamma_{ij} = 2\,\varepsilon_{ij}$ *engineering*.
- $\boldsymbol\sigma = [\sigma_{xx},\ \sigma_{yy},\ \sigma_{zz},\ \sigma_{xy},\ \sigma_{yz},\ \sigma_{xz}]^\top$.

El orden 3D es extensión natural del 2D: componentes diagonales primero, bloque cortante después, $\gamma_{xy}$ delante del resto. Obligatorio en toda subclase 3D (materiales, elementos, tests). Diferencia con ABAQUS (`[11, 22, 33, 12, 13, 23]`): permutación `yz ↔ xz` del bloque cortante — documentada como caveat en catálogos cuando aplique.

**Convención de signo del flujo térmico** (Etapa 8)

- **Flujo de Fourier**: $\mathbf q = -\mathbf k\cdot\nabla T$ — vector flujo de calor [W/m²]. El calor fluye de caliente a frío; el signo negativo es la ley constitutiva, no una convención elegible.
- **Flujo de frontera prescrito**: $\bar q > 0$ ⇔ flujo **saliente** del dominio (enfriamiento), con $\mathbf n$ la normal exterior. Un flujo entrante (calentamiento) se declara con $\bar q < 0$.
- **Borde sin condición declarada ⇒ adiabático** ($\bar q = 0$), análogo al borde libre de tracción en mecánica.

Justificación: sale directamente de la forma débil, donde el término de frontera aparece como $-\int_{\Gamma} w\,\bar q\,d\Gamma$. Consecuencia visible en el API: `compute_edge_flux` (2D) y `compute_face_flux` (3D) devuelven **valores negativos** para $\bar q > 0$, porque un flujo saliente extrae energía del sistema.

**Convención de signo de la presión** (decisión del usuario, 2026-10-27, ADR 0023)

- **Presión** $p > 0$ ⇔ **compresión**: empuja hacia el interior del cuerpo, $\mathbf t = -p\,\mathbf n$ con $\mathbf n$ la normal exterior. Una succión se declara con $p < 0$. Es el convenio de Abaqus y ANSYS.
- En el YAML, `pressure: p` en `tractions` o `tractions_by_group`. En cinemática lineal la presión es carga muerta: actúa sobre la geometría de referencia. En la no linealidad geométrica de sólidos (N1, en desarrollo; decisión del usuario, 2026-11-29) es **seguidora por omisión**: actúa sobre la cara deformada, con su normal y su área actuales, y con `follower: false` vuelve a ser carga muerta. Una carga de dirección fija se declara con `t`.
- En el API de Python, la presión seguidora se declara con `follower_pressure(...)` (ADR 0047, en implementación); `compute_edge_traction` y `compute_face_traction` reciben una tracción de dirección fija y son **siempre carga muerta**, también en los elementos TL: una presión muerta es la tracción `t(x, n) = -p * n` (decisión del usuario del 2026-12-18, U2).

**Convención de la carga de línea en barras y marcos** (plan aprobado por el usuario, 2026-11-27, ADR 0044)

- `q` en ejes globales, positiva en `+x`, `+y` (`+z`). En ejes locales (`q_local`): `x'` del nodo i al j; en 2D, `y'` es `x'` girado 90° antihorario; en 3D, `y'` y `z'` son los ejes de la sección. En una viga horizontal con i a la izquierda, una carga hacia abajo es `q_y' < 0`.
- Proyectada (`projected: true`): cada componente global por unidad de longitud proyectada sobre el plano perpendicular a su dirección (la nieve, por metro de proyección horizontal).
- Carga muerta: ejes y posiciones de la geometría de referencia, también en los elementos corotacionales.

**Sin notación Voigt en el problema térmico.** El gradiente $\nabla T$ es un vector genuino (2 ó 3 componentes), no un tensor simétrico comprimido: la matriz $\mathbf B$ térmica es el gradiente crudo $\partial N/\partial x$, sin el reordenamiento ni los factores $\gamma = 2\varepsilon$ de Voigt. La distinción es física — no hay componentes cortantes que duplicar. Los elementos térmicos declaran `FLUX_DIM` (2 ó 3) en vez de `STRAIN_DIM`.


## 6. Salvaguardas

- **Tests blindan física no obvia.** Toda formulación nueva entra acompañada de un test de validación contra solución analítica o benchmark conocido. La IA puede equivocarse en sutilezas físicas (signos en Voigt, factores de ½, hipótesis plane stress vs plane strain) que no rompen la compilación; los tests son la red de seguridad. Una prueba de regresión cuenta sólo si se comprobó que falla con el comportamiento anterior (revertir temporalmente la corrección, ejecutarla, restaurar). Al menos una prueba de cada operador ejercita con valores ≠ 1 los parámetros físicos de su formulación (espesor, módulo, área, densidad, `G_f`) y comprueba el escalado o la invariancia que corresponda: con valores unitarios un factor olvidado es la identidad (bug del espesor, ADR 0010).
- **El usuario revisa la física.** Lee las ecuaciones, los cambios de formulación y los resultados frente a la solución analítica o el benchmark. Es la salvaguarda primaria contra errores numéricos sutiles. El plumbing y la arquitectura no le llegan a revisión: su salvaguarda son los tests, incluidos los que comprueban propiedades de la arquitectura (p. ej. la pureza del programa principal).
- **Verificación y validación independientes** (decisión del usuario, 2026-11-12). Quien programa no se califica a sí mismo; tres agentes del proyecto cubren los papeles que en un desarrollo grande son de equipos distintos:
  - *Teoría y verificación* (¿se resuelven bien las ecuaciones?): un agente teórico revisa la spec **antes de programar** (frente a sus fuentes y a las convenciones de §5) y, **antes de hacer commit de cualquier cambio de física** (componente nuevo o formulación modificada), deduce la formulación desde cero, sin mirar el código, la compara con la implementación y ejecuta las pruebas de calidad numérica. También atiende las consultas teóricas.
  - *Validación* (¿son las ecuaciones correctas para el fenómeno?): después de implementar, un agente validador corre como usuario los casos de la escalera de validación (analíticos, benchmarks, ensayos) y los juzga con el criterio del usuario: respuesta global, objetividad entre mallas, energía disipada y robustez, sin perseguir curvas experimentales.
  - *Literatura*: un bibliotecario reúne el respaldo bibliográfico de las decisiones y la evidencia del criterio de admisión (§1).
  - *Arquitectura*: en los cambios de arquitectura grandes (ADR nuevo, subsistema nuevo, refactorización que cruza módulos, optimización de rendimiento), un agente arquitecto de software, que no opina de física, revisa el plan antes de programar y el código antes del commit. Las decisiones de software siguen siendo de la IA (§2-§3); si discrepa del arquitecto, lo deja escrito en el ADR.
  Sus informes se guardan fuera del repositorio; la decisión física sigue siendo del usuario.
- **ADRs preservan memoria arquitectural** para el yo futuro del usuario y para revisores externos.
- **Idioma**: política híbrida por capa de visibilidad (decidida 2026-05-20 al preparar la publicación pública del repo):

  | Capa | Idioma | Artefactos |
  |---|---|---|
  | Externa pública | **Inglés** | `README.md`, `CITATION.cff`, `CONTRIBUTING.md`, `paper.md` (JOSS), manuscritos de SoftwareX y posteriores, descripción de `pyproject.toml`, mensajes de issues/PRs públicos |
  | Manuales (los 4) | **Bilingüe**: español canónico + inglés generado | `Reference_manual_{es,en}.pdf`, `User_manual_{es,en}.pdf`, `Architecture_manual_{es,en}.pdf`, `Example_manual_{es,en}.pdf` (este último desde 2026-09-23) |
  | Documental navegacional | **Español** | `docs/STATUS.md`, `docs/ROADMAP.md`, `docs/ONBOARDING.md`, `docs/MATRIZ.md`, catálogos `docs/catalogo_*.md` |
  | Interna técnica | **Español** | Specs (fuente canónica en `docs/specs/`), ADRs (`docs/adr/`), docstrings, comentarios, commit messages, `CLAUDE.md`, `Reglas.md` |
  | Código | **Inglés** | Identificadores de código (clases, funciones, variables, archivos) |

  **Bilingüismo de los manuales (Opción C):** el español es la fuente canónica; el inglés es un artefacto generado por la IA a partir de las fuentes Markdown españolas. Pre-requisito: glosario terminológico ES↔EN versionado en `manuals/glossary.md` que fija la traducción única de cada término técnico del proyecto. La IA debe consultarlo en cada regeneración para mantener consistencia entre sesiones. El `User_manual` se mantiene a mano en ambos idiomas por brevedad y por su naturaleza orientada a sintaxis YAML (donde el código no se traduce).

  > **Estado a 2026-08-25 — política declarada, no implementada.** Hoy existe una sola versión de cada manual (española, sin sufijo `_es`) y `manuals/glossary.md` no existe todavía. Registrado como deuda técnica #10 en [`docs/STATUS.md`](docs/STATUS.md). Mientras el glosario no exista, no generar las versiones inglesas: sin él la terminología derivaría entre sesiones, que es justo lo que este párrafo previene.
