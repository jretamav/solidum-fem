# Crecimiento del sistema

Los capítulos anteriores describen el estado actual del programa. Este capítulo describe el procedimiento por el que se incorporan piezas nuevas — el aspecto del proyecto que la arquitectura optimiza explícitamente.

## Puntos de extensión canónicos

| Componente a incorporar | Ubicación | Mecanismo de registro | Modifica otros archivos |
|---|---|---|---|
| Material | `solidum/materials/<snake>.py` | `@MaterialRegistry.register` | No |
| Material térmico | `solidum/materials/<snake>.py` | `@ThermalMaterialRegistry.register` | No |
| Material de interfaz | `solidum/materials/interface/<snake>.py` | `@InterfaceMaterialRegistry.register` | No |
| Sección de marco | `solidum/sections/<snake>.py` | `@SectionRegistry.register` | No |
| Elemento | `solidum/elements/<familia>/<snake>.py` | `@ElementRegistry.register` | No |
| Solver | `solidum/math/solvers/<snake>.py` | `@SolverRegistry.register` | No |
| Generador de restricciones | `solidum/bc/<snake>.py` | `@ConstraintRegistry.register` | No |

Los tres primeros más frecuentes son el material, el elemento y el solver, los que cubre la *skill* de plantillas; los demás siguen el mismo patrón con su propia clase base (`InterfaceMaterial`, `Section`, el generador de restricciones del ADR 0032) y su tipo de spec.

La columna "modifica otros archivos" es deliberadamente "No". Si la incorporación de un componente exigiera la modificación del intérprete, el ensamblador o la inicialización, dicha situación constituiría un síntoma de degradación de la arquitectura y procedería un refactor con su correspondiente Architecture Decision Record (ADR).

La tabla vale para los componentes **estándar**, que van al programa principal. El **criterio de admisión** (Reglas.md §1) decide la frontera: una formulación es estándar si aparece en los textos de referencia del área y está implementada en al menos un código general establecido; la spec lo declara en su bloque `admission` (`textbooks`, `general_codes`, con los identificadores canónicos de `solidum/tools/spec.py`). Un componente **no estándar** (una formulación de investigación que no cumple el criterio: la discontinuidad embebida con cinemática KOS de Retama (2010), el seguimiento de trayectoria de grieta, el control del paso por liberación de energía de Gutiérrez (2004)) va a un **módulo de usuario** (ADR 0020). XFEM y las leyes cohesivas tracción-salto genéricas con elementos de interfaz, en cambio, son estándar según el criterio. El módulo tiene su código en `solidum/user/<nombre>/`, con los mismos decoradores y, si lo necesita, una familia de material propia declarada con una subclase de `Registry`; specs en `docs/user/<nombre>/specs/` y pruebas en `tests/user/<nombre>/`. No modifica ningún archivo del programa principal ni se carga solo: el caso lo pide con `user_modules: [<nombre>]`. Sólo añade entradas a los registros: si reasigna una existente, la carga falla y se deshace. Si le hace falta una pieza que el programa principal no ofrece, esa pieza entra en el programa principal como mecanismo genérico, justificado por casos reales ajenos al módulo, nunca como un caso especial que lo nombre. Lo vigilan el test de pureza (`tests/test_main_program_purity.py`, con sus controles estructural, léxico y en ejecución; el módulo nuevo no se da de alta en él) y, en sentido inverso, `tests/test_user_module_public_imports.py`, que exige al módulo usar sólo el contrato público del programa principal (ver «Programa principal y módulos de usuario»).

**Parámetros de un componente nuevo.** La firma del constructor es su contrato de entrada (ADR 0049, punto 4): cada parámetro anotado; los escalares (`float`, `int`, `bool`, `str` y sus uniones con `None`) los comprueba el registro antes de construir (tipo, finitud, obligatorios, claves desconocidas; un `int` acepta `3.0` y lo entrega como 3), y una magnitud que debe ser positiva se declara `Annotated[float, Positive]` (`NonNegative` si el cero tiene significado propio), con su `domain` en el bloque `parameters` de la spec. El constructor no repite esas comprobaciones: conserva sólo las que cruzan parámetros, los rangos y lo que no es escalar. Un primitivo que el componente construye sin registrarlo se decora con `validated_init` y declara sus dominios en el bloque `primitives` de la spec. `tests/test_parameter_sweep.py` lo recorre todo sin darlo de alta: firma envuelta, anotada y sin `**kwargs`; cada escalar inválido rechazado con el nombre del parámetro; dominios de la firma iguales a los de la spec.

**Un punto sin respuesta admisible.** Si un material o un elemento nuevo puede encontrarse, en un iterado de Newton, con una configuración para la que no tiene respuesta válida (un elemento invertido, una cuerda de longitud nula, un estado de esfuerzos que la ley no alcanza), no lanza `ValueError` sino `InadmissibleIterateError` (`solidum/core/errors.py`): el material, desde `compute_state` con `self.inadmissible_iterate_error()`, que sobreescribe con el texto de su causa (una prueba de barrido lo exige a todo material del programa principal cuyo módulo contiene la señal; el texto por omisión dice «El material no describe la causa» y sólo lo verá quien use un material de un módulo de usuario); su kernel por lotes, marcando el punto con `flag = 2` (`FLAG_INADMISSIBLE`) sin lanzar; el elemento, con su id. El ensamblaje la ubica en el elemento y el corrector repite el paso más corto (ADR 0049, punto 11). Un `ValueError` queda para los datos inválidos, que se rechazan al construir.

**Cuándo partir un módulo en paquete.** Un archivo con tres o más clases públicas independientes (o con herencia plana base → especialización) y código común que deduplicar se parte en paquete: un módulo por clase registrada, lo común en `_shared.py` (privado) y el `__init__.py` reexporta los nombres públicos (así `math/solvers/`, `elements/frame/`, `solid_2d/`, `solid_3d/`). No se parte por una sola clase grande con estado compartido (`Assembler` y su caché de topología, el lector YAML) ni cuando la herencia ya organiza el código (`truss.py`).

## Skill `/solidum-new`

Para reducir también la fricción ergonómica de la incorporación, el repositorio incluye una *skill* versionada (`.claude/skills/solidum-new/`) que el asistente invoca cuando el usuario solicita un material, elemento o solver nuevo. La invocación es `/solidum-new material|element|solver <Name>`, con `--user <modulo>` para generar el componente dentro de un módulo de usuario, y produce automáticamente:

- El archivo en su carpeta canónica con la plantilla del tipo correspondiente.
- El decorador `@register` correctamente posicionado.
- Una prueba esqueleto en `tests/` con la estructura habitual (configuración, expectativas, validación contra solución analítica si aplica).

La *skill* no sustituye al razonamiento físico ni a la formulación; constituye estrictamente un mecanismo de generación de plantillas. Cierra el ciclo entre la arquitectura (optimizada para extensión) y la herramienta operativa que la materializa.

## Ciclo especificación → código → catálogo

Cuando el componente a incorporar es físico (no infraestructura), el flujo es:

1. *Apertura de la especificación.* El usuario abre una especificación en `docs/specs/<Nombre>.md` a partir de la plantilla `_template_<kind>.md`. La especificación contiene: especificación física, formulación numérica y contrato YAML (`interface`, `parameters`, `acceptance`, `references`).
2. *Bloqueo en ausencia de especificación completa.* El asistente no escribe código hasta que la especificación esté completa. Si falta información, formula consultas en la sección *Diálogo* de la propia especificación. Esto convierte la especificación, sucesivamente, en orden de trabajo y en referencia detallada del componente.
3. *Implementación.* El asistente implementa el componente y añade pruebas conforme a los criterios de `acceptance`.
4. *Cierre.* Tras la validación (todas las pruebas verdes contra los criterios), el asistente actualiza `status: validated` en la especificación e inserta una entrada en el catálogo correspondiente (`docs/catalogo_<elementos|materiales|solvers|restricciones>.md`; los materiales térmicos y de interfaz tienen su apartado en el de materiales, y las secciones de marco en el de elementos).

La relación es: la especificación constituye la orden de trabajo y la referencia detallada por componente; el catálogo constituye el índice navegable del conjunto. El manual de referencia (`Reference_manual.pdf`) se genera de forma automática a partir de las especificaciones. Un componente de un módulo de usuario sigue el mismo ciclo con su spec en `docs/user/<nombre>/specs/`, su entrada en la sección «Módulos de usuario» del catálogo y su capítulo en el apéndice «Módulos de usuario» del manual de referencia.

## Architecture Decision Records: memoria de arquitectura persistente

Para los cambios que afectan al diseño del programa (no a la implementación interna de un módulo), el asistente crea un Architecture Decision Record en `docs/adr/000N-titulo.md` antes del *commit* o de forma simultánea al mismo. Los ADR son persistentes y consultables; sustituyen a las explicaciones efímeras del *chat* a fin de que el sistema permanezca comprensible meses o años después. Los ADR vigentes se enumeran en el siguiente capítulo.

## Mantenimiento de los documentos vivos

Los archivos `docs/arquitectura.md`, `docs/conceptos_clave.md` y este manual se mantienen sincronizados con el estado del código. El asistente los actualiza cuando se modifica la topología del sistema (introducción de una capa nueva, una carpeta canónica nueva o una responsabilidad transversal nueva), no cuando se modifica la implementación interna de un módulo. Si tras un refactor de tamaño medio cualquiera de estos documentos no refleja la realidad del código, dicha discrepancia constituye un defecto del propio refactor.
