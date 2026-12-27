# ADR 0020 — Módulos de usuario: las formulaciones no estándar fuera del programa principal

- **Estado**: aceptado (2026-09-24)
- **Fecha**: 2026-09-24
- **Alcance**: nueva carpeta `solidum/user/`; la discontinuidad interior embebida (ADR 0010) pasa a `solidum/user/discontinuities/`; registros (`solidum/registry.py`), lector YAML (`solidum/utils/yaml_parser.py`), ruta gmsh (`solidum/utils/gmsh_parser.py`), autodescubrimiento, herramienta de specs (`solidum/tools/spec.py`), camino por lotes (`element_is_batchable`), reexports de `solidum/__init__.py`, CI, Reglas.md §4, CLAUDE.md, skill `solidum-new`, manual de referencia, `paper.md`. **No cambia** ninguna formulación ni ningún resultado.

## Vocabulario

Dos términos, los de FEAP:

- **Programa principal**: Solidum estándar. Elementos, materiales y solvers de elementos finitos clásicos. Es todo `solidum/` salvo `solidum/user/`.
- **Módulo de usuario**: una formulación no estándar, en su propia carpeta `solidum/user/<nombre>/`. El programa principal no la conoce hasta que un modelo la pide. Es la analogía de los elementos de usuario (`elmtNN`), materiales de usuario (`umati`) y macros de usuario (`umacr`) de FEAP.

## Contexto

El usuario, al decidir completar su formulación de discontinuidades interiores (2026-09-24): *"este elemento no es un elemento finito estándar por lo que su implementación en solidum no debería contaminar su kernel principal. Velo como algo parecido a lo que hacen otros programas, por ejemplo FEAP, en el que se tienen formulaciones FEM estándar pero si el usuario necesita implementar algo nuevo, esto lo hace de tal forma que no contamina el programa principal"*.

Hoy la contamina. Inventario (2026-09-24):

- Fuera de su propio archivo: `core/discontinuity_state.py` y `core/cohesive_material.py` (150 líneas), `CohesiveMaterialRegistry` en `registry.py`, 22 referencias en `yaml_parser.py` (una sección `cohesive_materials` y una clave `cohesive_material` como casos especiales), las constantes `EMBEDDED_LOCAL_JUMP_*`, reexports en la raíz, `autodiscover.py`, `tools/spec.py` y dos capítulos cableados en el manual de referencia.
- El registro por decorador ya permite registrar clases sin tocar el programa principal. Lo que no permite es que un módulo declare su propia **familia de material con sección YAML**, sus **referencias cruzadas**, su **tipo de spec** o su **capítulo de manual**: ahí están todos los casos especiales.
- Lo mismo le pasa hoy a la familia **térmica**: el lector YAML repite tres veces el mismo bloque (mecánica, térmica, cohesiva), los elementos térmicos resuelven su material con una heurística y no pueden salir de gmsh. Ese segundo caso real justifica las piezas genéricas de abajo con independencia de la embebida (Reglas §1).

## Decisión

### 1. Ubicación y carga

- La formulación completa (elemento `CST_Embedded2D`, familia cohesiva y su registro, `DiscontinuityState`, sus constantes y, en adelante, el seguimiento de trayectoria) vive en `solidum/user/discontinuities/`. Una sola instalación: viaja con Solidum.
- **Carga explícita, nunca automática.** `import solidum` no importa nada de `solidum/user/`. Un modelo la pide:
  - YAML: `user_modules: [discontinuities]`, procesado al principio de la lectura, antes de validar.
  - Python: `solidum.load_user_module("discontinuities")`, o importar el módulo directamente.
  - Si un YAML usa un tipo del módulo sin declararlo, el error lo dice y lista los módulos disponibles. Así un modelo no funciona en una PC y falla en otra según lo que se haya importado antes.

### 2. Lo que el programa principal ofrece a un módulo de usuario

Cada pieza se justifica por casos reales ajenos a la embebida.

| # | Pieza | Casos reales que la justifican |
|---|---|---|
| P1 | `Registry` público (hoy `_BaseRegistry`) con metadatos de familia: `YAML_SECTION`, `YAML_LABEL`, `SPEC_KIND`; `Registry.families()`. `__init_subclass__` crea `_items` (hoy olvidarlo comparte el dict de la base en silencio) y rechaza secciones o tipos de spec duplicados. *Precisado el 2026-09-29*: `YAML_LABEL` es la etiqueta de los mensajes de **todo** registro, no sólo de las familias; el atributo privado `_kind` desapareció | Familias mecánica y térmica |
| P2 | Lector YAML genérico: un solo bucle sobre `Registry.families()` en vez de tres copias. Claves de primer nivel desconocidas pasan a ser error (hoy se ignoran en silencio) | Mecánica y térmica; la térmica gana la validación de parámetros que hoy sólo tiene la mecánica |
| P3 | `Element.REFERENCE_KWARGS`: qué parámetros del elemento son referencias a otra familia, p. ej. `{"material": MaterialRegistry}`. El lector valida y resuelve las referencias sin heurística | Elementos térmicos (`{"material": ThermalMaterialRegistry}`) |
| P4 | `solidum.load_user_module(nombre)` y la clave YAML `user_modules`. *Precisado el 2026-09-29*: la carga es **atómica** y **sólo añade** entradas a los registros; si el módulo reasigna una entrada existente (p. ej. registra otra clase como `Elastic2D`), lanza `ValueError` y deshace la carga entera (registros, familias, tipos de spec y `sys.modules`) | Carga de cualquier módulo |
| P5 | Gancho de inicio de paso `Element.prepare_step(U_committed)`, **ya existe**. Se documenta como contrato genérico: idempotente para el mismo `U_committed`, porque tras una bisección el solver lo repite. Un test del programa principal, con una subclase de `Element` sin registrar, comprueba que lo llaman los cinco solvers que deben | Equivale a la tarea de inicio de paso de un elemento de usuario de FEAP |
| P6 | Funciones de cinemática públicas (`compute_kinematics_tri3`, `compute_integrands`). *Precisado el 2026-09-29*: su ruta pública es `solidum.elements.solid_2d` (`from solidum.elements.solid_2d import compute_kinematics_tri3, compute_integrands`), sin guion bajo; el módulo interno `solid_2d/_shared.py` no forma parte del contrato | API para elementos de usuario; hoy las usan Tri3 y Quad4 |
| P7 | Ruta gmsh con tipo de elemento, referencias y parámetros por grupo físico | Los elementos térmicos tampoco pueden salir de gmsh hoy |
| P8 | Contrato del **elemento con estado propio** (historia fuera de `ElementState`): sobrescribe `commit_state` y `compute_global_stiffness`, y no va por el camino por lotes. `element_is_batchable` lo garantiza: devuelve `False` si la clase sobrescribe, respecto de la que declaró `BATCH_KINEMATICS`, un método de **evaluación** (`_OWN_STATE_METHODS` de `math/batch/family.py`: `compute_element_state`, `compute_linearized_state`, `commit_state`, `prepare_step`, `revise_step`). Desde el paso 3 del ADR 0046, una segunda lista, la de **salida** (`_OWN_OUTPUT_METHODS`: `compute_point_output`, `linearized_point_stresses`, `linearized_point_output`, `compute_gauss_state`, `compute_stored_energy`, `compute_nodal_forces`, `small_strain_measures`, `green_lagrange_strains`): quien redefine uno de ellos sigue ensamblando por lotes, pero su salida se lee elemento a elemento (`Family.reads_output_by_arrays` falso), en vez de calcularse en silencio como la de la clase base | Hoy es una trampa silenciosa para cualquier elemento que herede de un sólido por lotes |

**Queda fuera, a propósito:**

- El servicio a nivel de modelo para el seguimiento de trayectoria (Cervera et al. 2010). Se diseña con su spec en la fase 3 del plan de la embebida. Diseñarlo ahora sería especulativo; la forma candidata es un método de instancia `Element.step_services()`, con el servicio declarado y configurado en YAML como una familia (P1-P3).
- Una marca `REQUIRES_STEP_PREPARATION` validada por los solvers: el módulo puede protegerse solo (rechaza una evaluación con desplazamientos sin haber pasado por `prepare_step`).
- Un bus de eventos, la carga automática por *entry points* y un estado declarado por tamaño al estilo `nh1/nh3` de FEAP: sin un segundo caso real.

### 3. API pública, YAML y tests

- `from solidum import CST_Embedded2D` (y la ley cohesiva y su registro) **deja de funcionar, sin periodo de transición**: la versión es beta y ningún ejemplo lo usa. El nuevo import es `from solidum.user.discontinuities import CST_Embedded2D`.
- Los YAML que usan la embebida añaden `user_modules: [discontinuities]`.
- Los tests del módulo pasan a `tests/user/discontinuities/`, con nombres de archivo propios (los tests se importan entre hermanos por nombre). Los barridos de contrato del programa principal recorren sólo las clases del programa principal: el módulo se carga en la misma sesión de pytest y sus clases quedan registradas.
- Specs del módulo en `docs/user/discontinuities/specs/`; entrada propia «Módulos de usuario» en los catálogos; apéndice «Módulos de usuario» en el manual de referencia.
- El ADR 0010 se conserva como registro histórico de la formulación, con una nota que remite a éste para su ubicación.
- Reglas.md §4, CLAUDE.md y la skill `solidum-new` incorporan el módulo de usuario como destino, para que el siguiente componente no estándar no acabe en el programa principal.
- `paper.md` (en inglés; desde el 2026-09-24 sólo en local, fuera del repositorio) deja de presentar la embebida como parte del programa y presenta Solidum como extensible por módulos de usuario, con la embebida como primero. El texto lo valida el usuario.

### 4. Verificación de que el programa principal queda limpio

`tests/test_main_program_purity.py`, con tres controles (redacción al día del 2026-09-29; la original tenía dos y listaba a mano los nombres de `discontinuities`):

1. **Estructural** (análisis sintáctico con `ast`): ningún archivo del programa principal —todo `solidum/` salvo los subpaquetes `solidum/user/<nombre>/`— importa un módulo de usuario de ninguna forma: absoluta (`import solidum.user.<x>`, `from solidum.user.<x> import …`, `from solidum.user import <x>`), relativa (`from ..user import x`), perezosa (dentro de una función), por cadena (`importlib.import_module("solidum.user." + n)`, `__import__`, `sys.modules[...]`) o con `load_user_module` y nombre literal. De `solidum.user` sólo se admite el cargador genérico (`load_user_module`, `available_user_modules` y, desde el ADR 0043, `user_module_of`, que dice a qué módulo de usuario pertenece una clase sin nombrar ninguno). Cada forma de escape se prueba contra el detector, para que el control no quede en verde por un detector ciego.
2. **Léxico con nombres derivados**: ningún archivo del programa principal menciona lo que aporta un módulo. Los nombres no se mantienen a mano: se derivan cargando cada módulo instalado en un proceso limpio (las entradas que añade a los registros, las familias que declara con su `YAML_SECTION` y su `SPEC_KIND`, las referencias nuevas de sus elementos, su `__all__` y su ruta de importación). Un módulo nuevo no se da de alta en el test; `NOMBRES_ADICIONALES` es sólo un complemento opcional para constantes que la derivación no ve.
3. **En ejecución**: en un subproceso limpio, tras `import solidum`, ningún `solidum.user.*` en `sys.modules`, toda clase registrada pertenece al programa principal y sólo existen las familias `materials` y `thermal_materials`.

La otra dirección la vigila, desde el 2026-09-29, `tests/test_user_module_public_imports.py`: un módulo de usuario (y sus tests) sólo importa rutas y nombres públicos del programa principal —nada con guion bajo— y sus subclases de `Registry` no declaran atributos `_*` (`_items` lo crea la base). Así el programa principal puede reorganizar sus internos sin romper un módulo.

## Migración

Siete pasos, con la suite en verde en cada uno. Los pasos 1 a 5 generalizan el programa principal **con la embebida todavía dentro**, así que el paso 6 se reduce a mover archivos.

| Paso | Contenido |
|---|---|
| 1 | P1 y P2: familias genéricas; la cohesiva sigue en su sitio como tercera familia |
| 2 | P3: desaparece el caso especial `cohesive_material` del lector |
| 3 | P6, P8 y `tools/spec.py` por `SPEC_KIND` |
| 4 | P4, con un módulo de juguete probado en subproceso |
| 5 | P7, ruta gmsh |
| 6 | Test de P5 en el programa principal; mover los tests y después el código a `solidum/user/discontinuities/`; retirar reexports y la línea de autodescubrimiento |
| 7 | Test de pureza, documentos, protocolo, manuales y `paper.md` |

Estimación: dos o tres sesiones.

## Alternativas descartadas

- **Dejarla donde está**: contradice la directiva del usuario y hace que cada componente no estándar siguiente (seguimiento de trayectoria, otra ley cohesiva, XFEM) entre también al programa principal.
  > *Nota 2026-09-29*: desde el **criterio de admisión** de Reglas.md §1 (una formulación es estándar si aparece en los textos de referencia del área y está implementada en un código general establecido), XFEM y las leyes cohesivas tracción-salto genéricas con elementos de interfaz son **estándar**: Belytschko-Liu-Moran y de Borst-Crisfield-Remmers-Verhoosel las tratan y Abaqus las implementa. Ejemplos correctos de no estándar son la discontinuidad embebida con cinemática KOS de Retama (2010), el seguimiento de trayectoria de grieta y el control por liberación de energía de Gutiérrez (2004). La familia cohesiva sigue en `discontinuities` porque su único consumidor es el elemento embebido; pasará al programa principal, sin física nueva, cuando entre un elemento de interfaz estándar.
- **Paquete Python aparte** (`solidum_embedded`, instalado por separado): obliga a instalar dos paquetes en cada PC y su nombre sugiere un programa distinto de Solidum. El usuario lo rechazó.
- **Repositorio aparte**: dos historias que sincronizar por Drive, sin beneficio con un solo autor.
- **Carga automática al importar Solidum**: haría depender el comportamiento de lo instalado o importado antes y el YAML no diría qué formulación necesita.

## Consecuencias

- **A favor**: el programa principal no conoce la embebida; un módulo de usuario nuevo no toca el lector YAML, gmsh ni la herramienta de specs; desaparecen tres copias de código; la familia térmica gana validación de parámetros y referencias, y puede salir de gmsh; la embebida se convierte en el primer ejemplo real de cómo se escribe un módulo de usuario.
- **En contra**: `from solidum import CST_Embedded2D` deja de funcionar; los YAML de la embebida necesitan `user_modules`; P1-P8 pasan a ser contrato estable del programa principal y cambiarlos afecta a todo módulo de usuario.

## Resultado

Migración hecha el 2026-09-24, con la suite en verde en cada paso y sin cambio de formulación ni de resultados. Los pasos 6 y 7 se partieron en dos commits.

| Paso | Commit | Contenido | Suite (pasan / skipped) |
|---|---|---|---|
| 1 | `9f49c6e` | P1 y P2: `Registry` público con familias; un solo bucle en el lector YAML; sección de primer nivel desconocida = error | 1568 / 9 |
| 2 | `47565a1` | P3: `Element.REFERENCE_KWARGS`; fuera la heurística de material y el caso especial `cohesive_material` | 1570 / 9 |
| 3 | `1f69c47` | P6 (cinemática pública), P8 (`element_is_batchable`) y specs localizadas por `SPEC_KIND` | 1572 / 9 |
| 4 | `953e211` | P4: `solidum/user/`, `load_user_module`, `available_user_modules` y clave `user_modules`, probados con un módulo de juguete en subproceso | 1574 / 9 |
| 5 | `ad95ad4` | P7: ruta gmsh con `mesh_element` y `element` por grupo físico | 1581 / 9 |
| 6a | `cdd8125` | Test de P5 (`tests/test_prepare_step_hook.py`); barridos de contrato restringidos a las clases del programa principal | 1589 / 9 |
| 6b | `67fcef7` | La embebida pasa a `solidum/user/discontinuities/`; fuera reexports, autodescubrimiento, registro y constantes del programa principal; tests a `tests/user/discontinuities/test_disc_*.py`, specs a `docs/user/discontinuities/specs/` | 1610 / 10 |
| 7a | `eca7ec9` | Test de pureza `tests/test_main_program_purity.py`; docstrings del programa principal sin nombrar la embebida | 1613 / 10 |

El resto del paso 7 (Reglas.md, CLAUDE.md, skill `solidum-new`, catálogos, manuales y `paper.md`) acompaña a esta sección.

Diferencias con el texto de la decisión, sin cambiarla:

- **P5**: el gancho lo invocan **seis** solvers, no cinco: `NonlinearSolver`, `ArcLengthSolver`, `IndirectDisplacementSolver`, `DissipationArcLengthSolver`, `NewtonNewmarkSolver` y `NewtonHHTSolver`. `LinearSolver` no lo invoca.
- **§4, test de pureza**: además de los nombres listados, vigila la ruta `solidum.user.discontinuities` y la palabra «embebida»/«embedded», y comprueba que tras `import solidum` sólo existen las familias `materials` y `thermal_materials`.

Recuento tras la migración. Programa principal: 22 elementos, 13 materiales mecánicos, 1 material térmico y 14 solvers. Módulo de usuario `discontinuities`: 1 elemento (`CST_Embedded2D`) y 1 material cohesivo (`CohesiveDamageIsotropic`, familia `cohesive_materials`). Suite completa: 1613 pasan / 10 skipped.

### 2026-09-29 — segundo módulo y endurecimiento de la frontera

Auditoría de pureza del programa principal, tras fijar el usuario el **criterio de admisión** (Reglas.md §1) y delegar por completo la arquitectura (Reglas.md §2-§3). Sin cambio de formulación ni de resultados.

- **Segundo módulo de usuario, `dissipation_control`**: `DissipationArcLengthSolver` (Gutiérrez 2004, con conmutación cilíndrico↔disipación a la manera de Verhoosel, Remmers y Gutiérrez 2009) sale del programa principal por el criterio de admisión: no cumple la condición (ii), porque ningún código general establecido implementa esa restricción del arco de forma nativa. Código en `solidum/user/dissipation_control/`, spec en `docs/user/dissipation_control/specs/`, tests en `tests/user/dissipation_control/` (`test_dctl_*`), entrada en la sección «Módulos de usuario — dissipation_control» del catálogo de solvers. Se carga con `user_modules: [dissipation_control]`; `from solidum.math.solvers import DissipationArcLengthSolver` deja de funcionar. Es el primer módulo que aporta un solver, como un macro de usuario (`umacr`) de FEAP.
- **Pieza genérica nueva, `solidum.math.solvers.ArcProblem`**: el problema de Newton por paso del arc-length, exportado con nombre público. Una variante de arco que sólo cambia la restricción del paso lo extiende y redefine su método `constraint`; hay dos casos reales, `IndirectDisplacementSolver` en el programa principal y `DissipationArcLengthSolver` en su módulo.
- **Pista de `user_modules` también para solvers**: un tipo de solver desconocido en el YAML sugiere declarar `user_modules` y lista los módulos disponibles, como ya hacían los tipos de elemento y las secciones de familia.
- **Retirada de `_negative_pivots`**: la aproximación por signo del determinante de `DissipationArcLengthSolver` y el marcador vacío de `ArcLengthSolver`; ningún `solve` los llamaba. El seguimiento de la inercia de `K_t` sigue esperando a un LDLᵀ verdadero (deuda #7 de STATUS).
- **Endurecimiento de la frontera**: P4 atómica y de sólo añadir (ver §2); test de pureza con tres controles y nombres derivados en vez de la lista a mano (ver §4; la palabra «embebida»/«embedded» ya no se vigila: los nombres vigilados son los derivados más `NOMBRES_ADICIONALES`); test nuevo `tests/test_user_module_public_imports.py` para la dirección contraria; ruta pública de P6 (`solidum.elements.solid_2d`); `YAML_LABEL` como etiqueta de todo registro, sin `_kind`.
- **Specs del programa principal con bloque `admission`**: cada spec declara en su contrato los textos (`textbooks`) y códigos (`general_codes`) que la admiten, con los identificadores canónicos de `solidum/tools/spec.py` (`ADMISSION_TEXTBOOKS`, `ADMISSION_GENERAL_CODES`).

Cifras al día, sin reescribir las de arriba (históricas): el gancho P5 lo invocan **cinco** solvers del programa principal (`NonlinearSolver`, `ArcLengthSolver`, `IndirectDisplacementSolver`, `NewtonNewmarkSolver`, `NewtonHHTSolver`) más `DissipationArcLengthSolver` en su módulo; tras una bisección lo repiten los estáticos que bisecan (los tres primeros y el del módulo), mientras que los dos dinámicos abortan el paso que no converge. Programa principal: 22 elementos, 13 materiales mecánicos, 1 material térmico y **13 solvers**. Módulos de usuario: **2**, `discontinuities` (1 elemento, 1 material cohesivo) y `dissipation_control` (1 solver).

## Actualización (2026-11-10)

La familia cohesiva del módulo `discontinuities` volvió al programa principal (ADR 0033), como preveía Reglas.md §4, al entrar el primer elemento de interfaz del programa principal (la adherencia barra–sólido). El módulo conserva el elemento, el estado de la discontinuidad y el seguimiento de grieta.

## Actualización (2026-11-18): pieza P9

| # | Pieza | Casos reales que la justifican |
|---|---|---|
| P9 | Gancho de **revisión del paso convergido** `Element.revise_step(U_converged) -> bool` ([ADR 0041](0041-revision-del-paso-convergido.md)): tras converger un intento de paso y antes de confirmarlo, el elemento puede cambiar una decisión discreta con el campo del propio paso; si alguno cambia, el corrector compartido repite el intento desde su iterado inicial, en cascada, con el tope `MAX_STEP_REVISIONS`. Idempotente; no cambia restricciones ni topología (el ensamblador lo comprueba). Lo invocan, a través del corrector, los mismos solvers que P5; un solver que confirme sin revisión lo rechaza `commit_all_states`. Con P5 y P9 el elemento no va por lotes (P8) | La comprobación de fin de paso de un elemento de usuario de FEAP. Primer consumidor: la activación dentro del paso de la embebida (decisión del usuario del 2026-11-18); segundo previsto: el contacto |

El servicio a nivel de modelo para el seguimiento (arriba, «Queda fuera») sigue fuera: el seguimiento de grieta se cuelga ahora de P5 y P9 con «la primera llamada de cada ronda decide»; se revisará con el contacto (ADR 0041, Alternativas).

## Actualización (2026-11-19): pieza P10

| # | Pieza | Casos reales que la justifican |
|---|---|---|
| P10 | **El elemento conoce su dominio**: `Element.domain` ([ADR 0042](0042-elemento-conoce-su-dominio-y-contorno-libre.md)), referencia débil que ponen sólo `Domain.add_element` y `Domain.replace_element` (un solo camino de mutación, vigilado por una prueba sintáctica); `None` si el dominio ya no existe o el elemento ya no es el suyo con ese id. No se serializa: `Domain.__setstate__` vuelve a enlazar tras `pickle` o `deepcopy`. Va con `solidum.mesh.free_boundary` (contorno libre, filtrado por grados de libertad) y `Domain.topology_version` (huella para cachés derivados de los elementos) | El seguimiento de grieta, que hace salir la grieta por el borde libre del dominio entero (decisión del usuario del 2026-11-19); segundo previsto: el contacto (superficies libres) |

## Actualización (2026-11-29): obligaciones del [ADR 0045](0045-inercia-de-la-tangente-y-aviso-de-estabilidad.md)

Un módulo de usuario las cumple como el programa principal, con el contrato público:

- todo elemento que registre declara `SMALL_STRAIN_MEASURES` en su cuerpo (`()` si no vigila un rango; lo exige el barrido de elementos, que carga los módulos disponibles);
- un material con tangente no consistente (secante, elástica inicial) declara `has_consistent_tangent = False`; IMPL-EX ya lo hace por `uses_pseudo_time`;
- un solver estático con su propio problema de Newton le da `reduced_tangent`, `load_factor_of`, `displacements_of` y, si λ es incógnita, `PATH_FOLLOWING = True` y `path_direction` (el corrector lo valida al empezar el paso). El arco por disipación (`dissipation_control`) los hereda de `ArcProblem` y sólo añade la nota del conteo a su línea INFO (`stability_note()`) y el parámetro `small_strain_limit`.

## Actualización (2026-12-14): pieza P11

| # | Pieza | Casos reales que la justifican |
|---|---|---|
| P11 | **Respuesta constitutiva por los ganchos de la clase base** ([ADR 0048](0048-linealizacion-completa-en-los-analisis-de-rigidez-fija.md) punto 4): todo elemento llega a su material, sección o ley de interfaz sólo por `material_response(g, strain)`, `section_response(g, e)`, `interface_response(g, jump)`, `interface_energy(g, jump, trial=False)`, `material_probe(g, strain)` y `section_probe(g, e)`, con el índice del punto explícito y el estado del punto leído por el gancho (`state.vars[g]`), nunca pasado por el llamador. Sin linealización instalada, cada gancho es la ley real; con ella (paso A del ADR 0048), la respuesta afín del punto en su estado base. Invariante: en cada evaluación del elemento, cada punto recibe exactamente una respuesta; las demás consultas, por las sondas. Contrato obligatorio, también para un elemento de usuario, vigilado en `tests/test_constitutive_hooks.py` con los módulos cargados: un espía que cuenta las respuestas por punto en todo elemento del arnés de contrato (el de un módulo, con su propio arnés) y una prueba sintáctica sobre `solidum/elements/` y sobre los archivos de las clases de elemento de fuera de esa carpeta. Un elemento con estado constitutivo fuera de `ElementState` lo declara con `OWN_STATE = True` (lo exige un barrido a toda clase con ley mecánica que redefine `commit_state`, `prepare_step` o `revise_step`); fuera de `solidum/elements/` queda exento de la prueba sintáctica y, desde el paso A del ADR 0048, fuera de los análisis de rigidez fija. Los seis ganchos y `linearized_response(u_e)` son métodos plantilla que ninguna subclase redefine, tampoco desde un mixin (`Element.__init_subclass__`, por resolución). Desde el paso B-0 del ADR 0048 también lo son las salidas del elemento: `internal_forces`, `stored_energy`, `nodal_forces` y `compute_internal_forces`, que el elemento implementa en `compute_element_forces`, `compute_stored_energy`, `compute_nodal_forces` y `compute_legacy_output`; y la componente fuera del plano de la salida se lee sólo por `point_out_of_plane_stress(g, σ, trial)` y `point_out_of_plane_strain(g, σ, trial)` (en las familias, `Family.points_out_of_plane_stress`), nunca llamando al material (prueba sintáctica en la misma prueba). Desde el paso B-i, con una base capturada sobre una etapa no lineal, los ganchos dan la linealización de cada punto en la etapa y un elemento con `OWN_STATE` recibe una vista de guarda: la base pone, al definir su clase, una guarda en su `compute_element_state` y su `compute_gauss_state` (también heredados) que hace error toda evaluación fuera del estado de la etapa (también las auxiliares en u = 0 mientras la base esté instalada); el elemento de usuario no tiene que hacer nada, salvo que otra salida propia que evalúe su ley llame a `ensure_output_at_base(U, qué)`. Un material de usuario que redefine `out_of_plane_stress` o `out_of_plane_strain` declara `OUT_OF_PLANE_AFFINE = True` (fórmula afín en σ con las variables fijas) o implementa su tangente (`out_of_plane_<stress|strain>_tangent`), en la clase que define la fórmula o por debajo (una declaración heredada de un padre con otra fórmula no cuenta); lo exige un barrido con los módulos cargados. Un elemento de cinemática no lineal con fuerzas internas que implemente `internal_forces_axes_rate` recibe el incremento local del elemento | Los análisis de rigidez fija con materiales no lineales (spec `Quad4TL`, Q16): la linealización se instala una vez en los ganchos, no en cada elemento; vale para los elementos del programa principal y para los de usuario. `CST_Embedded2D` (módulo `discontinuities`) declara `OWN_STATE` |

## Actualización (2026-12-20): pieza P12

| # | Pieza | Casos reales que la justifican |
|---|---|---|
| P12 | **Comprobación de la firma del constructor** ([ADR 0049](0049-errores-de-entrada-al-leer-el-yaml.md) punto 4): al registrar una clase, el registro envuelve su `__init__` efectivo con `solidum.core.parameters.install`, que antes de construir comprueba los escalares anotados (tipo, finitud, marcadores `Positive`/`NonNegative` en `Annotated`, enteros escritos con decimales entregados como `int`), la falta de obligatorios y las claves desconocidas, con `InvalidParameterError` (marca de entrada, código 2). Un primitivo sin registro se decora con `validated_init`. Sólo se comprueban clases con `__init__` de Python (o sin parámetros, con el `__init__` y el `__new__` de `object`); una fábrica registrada o una clase que construye en `__new__` no se envuelven, y el barrido las señala. Contrato obligatorio también para los componentes de un módulo de usuario: firma anotada y sin `**kwargs`, y los dominios en el bloque `parameters` de su spec; lo exige `tests/test_parameter_sweep.py` con los módulos cargados. **Desde el paso 2b del ADR 0049**: el envoltorio (también el de `from_yaml`) antepone el componente a todo `InvalidParameterError` que lance el constructor (`InvalidParameterError.locate`, encadenado si uno se construye dentro de otro); todo `raise` alcanzable desde el constructor de un componente (también por métodos de otros objetos y funciones importadas) lleva la marca de entrada o la etiqueta `# clase C: <razón>`, lo exige `tests/test_constructor_errors_are_marked.py` con los módulos cargados; un nombre que no está en un registro sale como `UnknownComponentError` | Los cinco caminos que construyen elementos desde el YAML y el API de guion rechazan igual el mismo dato; `CST_Embedded2D` (módulo `discontinuities`) marca su espesor y `PrescribedCrackPath` anota sus puntos; `CrackTracking` y `DissipationArcLengthSolver` declaran sus signos con marcadores |

## Actualización (2026-12-23): pieza P13

| # | Pieza | Casos reales que la justifican |
|---|---|---|
| P13 | **Contrato de construcción de los solvers** ([ADR 0049](0049-errores-de-entrada-al-leer-el-yaml.md) punto 6, paso 4): construir un solver no cambia el ensamblador ni el dominio y su constructor no lee los apoyos ni los grados de libertad libres; convierte y comprueba sus datos y deja para `solve` lo que depende del modelo. Lo que un solver no admite se infiere de su clase (las etapas, de la firma de `solve`). Escrito en el docstring de `SolverRegistry` y vigilado por `tests/test_solver_construction_contract.py` con la tabla `tests/_solvers_minimos.py` (también para los solvers de los módulos de usuario) | El lector construye cada solver, de la raíz y de las etapas, sólo para validarlo al leer (fase vi del ADR 0049); un constructor que ensamblara cargas cambiaba las fuerzas internas de la etapa anterior (*medido*, H1 del ADR 0049). Primer consumidor de módulo: `DissipationArcLengthSolver`, cuya firma de `solve` dejó de declarar las etapas que no admite |

## Actualización (2026-12-24): pieza P14

| # | Pieza | Casos reales que la justifican |
|---|---|---|
| P14 | **Base común de los solvers y sus comprobaciones con el modelo** ([ADR 0049](0049-errores-de-entrada-al-leer-el-yaml.md), paso 5b-ii): todo solver deriva de `solidum.core.solver.Solver` (`SolverRegistry.REQUIRED_BASE` rechaza otra clase al registrarla). Lo que comprueba de sus datos frente al modelo sin calcular lo declara en `model_problems(context) -> list[str]`, encadenando `super()`, con la función que lanza el mismo problema en `solve`; el contexto (`AnalysisContext`: `domain`, `ndof`, `prescribed`, `slaves`, `free_dof_count`, `continues`, `t_start`) lo arman la lectura del YAML (fase vi) y la red de `solidum.run*` (antes de `continue_from`). `ASSEMBLES_MASS` declara que ensambla la masa (la lectura comprueba la del modelo, una vez); `end_time(t_start)` da su instante final al análisis que lo continúa; un análisis que no es estático sin `continue_from` sólo puede ser la primera etapa. Lo que un elemento no admite como fuerza de cuerpo de campo lo declara `BODY_FORCE_FIELD_UNSUPPORTED`. Un módulo de usuario lo hereda sin tocar el lector. Vigilado por `tests/test_solver_construction_contract.py` (pureza, cadena `super()`, `ASSEMBLES_MASS` y `end_time` frente a lo que hace el solver) y `tests/test_model_phase_checks.py` (lectura = red) | Las comprobaciones de `u0`, `T_initial`, la ventana de tiempo, `control`, la dirección del espectral y `n_modes` las hacía el lector leyendo atributos de los solvers por su nombre (revisión del diff del paso 4b, M2): un solver N+1 quedaba sin comprobar al leer, y uno con otro atributo `control` daba traza. `DissipationArcLengthSolver` (módulo `dissipation_control`) hereda la de `control` de `ArcLengthSolver` |

## Actualización (2026-12-25): P4, el lector sólo ve los módulos que declara el archivo

[ADR 0049](0049-errores-de-entrada-al-leer-el-yaml.md), paso 6b-i (revisión del plan del paso 6, Z6). El principio de la sección 1 («un modelo no funciona en una sesión y falla en otra según lo que se haya importado antes») no se cumplía al revés: el lector admitía los tipos y las secciones de **cualquier** módulo cargado en la sesión, así que un YAML que usa `DissipationArcLengthSolver` sin declarar `dissipation_control` daba código 2 en un proceso nuevo y código 0 en un cuaderno con el módulo ya cargado (*medido*, `informes/prototipos_2026-12-25/paso6b_i/`).

- **Alcance de los registros**: `Registry.user_module_scope(nombres)`, un gestor de contexto sobre una variable de contexto (una colección de nombres; un texto suelto es clase C). Dentro, `get`, `create`, `names`, `has` y `families` tratan como no registrado lo de un módulo de usuario que no está en `nombres`; fuera (el uso desde Python), ven todo lo cargado. El lector lo abre en `parse` y en `check_model` con los `user_modules` del archivo (`YamlParser.declared_user_modules`); la carga de los declarados ocurre dentro, y también las secciones de familia del lector (`parser.<sección>`). `solidum-post`, que forma el plan de las etapas sin construir el modelo, carga los módulos declarados y abre el mismo alcance. Un solo punto: ningún método del lector ni de los componentes filtra por su cuenta. `has(nombre)` es `nombre in names()` sin recorrer el registro (se llama por cada celda al leer una malla). La variable de contexto no pasa a un hilo nuevo: el trabajo que una lectura reparta a otros hilos debe correr en `contextvars.copy_context()`.
- **Atribución por la clase**: una entrada es de un módulo si su clase se define en él (`user_module_of`, pieza ya admitida). Para que la regla sea exacta, `load_user_module` rechaza y deshace la carga de un módulo que registra lo que no es suyo: lo que añade la carga y no es de un módulo de usuario importado por ella, es decir, un alias de una clase del programa principal o de un módulo cargado antes, una familia definida fuera, o una regla de cuadratura (el registro de cuadraturas guarda tuplas, sin módulo al que atribuirlas). Ningún módulo actual lo hacía (*medido*). Si un módulo necesita una regla de cuadratura propia, ese caso real justificará la atribución de las cuadraturas.
- **Dependencias entre módulos: admitidas** (revisión del diff, AA1). Un módulo puede importar otro y registrar subclases de sus clases o entradas en su familia: lo que registra el importado es del importado, y la carga funciona en cualquier orden (solo, antes o después del otro, y en los dos órdenes de `user_modules`). Un YAML declara cada módulo cuyos nombres usa: usar la familia del importado sin declararlo es el error de siempre. La primera regla (sólo el módulo que se carga) dependía de la sesión y del orden (*medido* por el revisor), lo contrario de lo que este paso busca.
- **Límite conocido** (AA5): las reglas del cargador (no reasignar, no registrar lo ajeno) valen por `load_user_module`. Importar un módulo directamente (`import solidum.user.<m>`), o restaurar con `pickle` un dominio con elementos de un módulo, las salta: un alias de una clase ajena quedaría atribuido a su dueño y lo vería todo YAML. Los módulos del repositorio están cubiertos porque `tests/test_main_program_purity.py` los carga por el cargador en un proceso limpio.
- **Costo** (*medido*): una búsqueda pasa de 78 a 138 ns dentro del alcance. Leer una malla de Gmsh de 20 000 Quad4 (dos búsquedas por celda): de 0,70 a 0,77 s en pequeños desplazamientos y de 0,77 a 0,84 s con `total_lagrangian` (`informes/prototipos_2026-12-25/paso6b_i/costo_gmsh_tras_AA3.txt`; antes de `has`, +17 % con `total_lagrangian`). La malla estructurada hace 16 búsquedas en total.
- **Pruebas**: el testigo con los módulos reales cargados en el proceso (base del barrido con `crack_trackers` y `user_modules: []`, la misma sin la clave, otra que declara el otro módulo y `marco_lineas` con el solver de `dissipation_control`: código 2 con el texto de un proceso nuevo; con el lector viejo, 0), el alcance en los registros (dentro, fuera, anidado, tras una excepción, en la fase vi con un espía, `has` frente a `names`, un texto suelto), las secciones del lector, el módulo de juguete cargado antes de leer, uno que registra lo ajeno, dos que dependen uno de otro en todos los órdenes y `solidum-post` en un proceso nuevo y en uno con el módulo cargado. La batería de contrato de elementos exige ahora que todo elemento colapsado se rechace al leer (constructor o fase iii), también los de los módulos por su arnés. Rojo de cada corrección revertida (12) en `informes/prototipos_2026-12-25/paso6b_i/rojo.txt`. Con esto, la fixture del barrido de mutaciones que carga todos los módulos es correcta por construcción. Sólo una prueba existente dependía de lo contrario (un modelo con el solver de un módulo sin declararlo); se corrigió el modelo. Revisión del diff: `informes/arquitecto/revision_diff_paso6b_i_adr0049_2026-12-25.md` (AA1–AA12, incorporados; de AA11, las bases de un módulo en `tests/user/<m>/data/barrido/`; derivar de las familias lo cubierto del barrido queda para 6b-ii, que quita `COVERED`).

## Actualización (2026-12-27): obligaciones del paso 6b-iii-b del [ADR 0049](0049-errores-de-entrada-al-leer-el-yaml.md) (D11 y D13)

Un módulo de usuario las cumple como el programa principal, con el contrato público:

- todo elemento que registre declara `SPATIAL_DIM` (2 ó 3), la dimensión del espacio en que vive, junto a `DOF_NAMES` (puede heredarlo de su familia); la base rechaza al construirlo un nodo con otra cantidad de coordenadas, y los vectores que recibe (gravedad, fuerza de cuerpo, tracciones, cargas de línea) tienen esas componentes. El registro rechaza al registrarlo un elemento que no la declara, y el barrido de elementos, que carga los módulos disponibles, comprueba que concuerde con sus traslaciones, sus giros, `FLUX_DIM`, `JUMP_DIM`, `REFERENCE_NODES` y `LINEARIZATION`. Un elemento que fija su dimensión al construirse (la adherencia que genera el refuerzo embebido) la pone en la instancia, como sus `DOF_NAMES`;
- todo solver que registre declara `FIELDS` en su cuerpo (`frozenset` de `MECHANICAL_FIELD` y `THERMAL_FIELD`, de `solidum.core.dof_names`): los campos que resuelve. No se hereda, como `FOLLOWER_LOADS`; sin declararlo, el de su `PIPELINE_KIND`. Un modelo con elementos de un campo que el solver no resuelve se rechaza al leer y al calcular (`solver_field_problem`). El arco por disipación (`dissipation_control`) declara el mecánico;
- el campo de cada grado de libertad está en una sola tabla del programa principal (`DOF_FIELDS`, con su nombre en `FIELD_NAMES`); un elemento con un grado de libertad que no está en ella (la presión de un elemento mixto, la deformación no local de un daño con gradiente) lo rechaza el barrido de elementos. Un campo nuevo entra en la tabla como pieza genérica, sin física, cuando lo necesite un componente (Reglas §1), y el solver que lo resuelva lo declara en su `FIELDS`.
