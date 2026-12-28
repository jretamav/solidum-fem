---
name: solidum-new
description: Genera scaffolding para nuevos materiales, elementos o solvers de Solidum FEM (archivo + decorador de registro + test esqueleto), en el programa principal o dentro de un módulo de usuario (solidum/user/<nombre>/). Úsalo cuando el usuario pida añadir/crear un material, elemento o solver derivado de su investigación.
---

# solidum-new

Skill de scaffolding para Solidum FEM. Reduce el coste de incorporar nuevos componentes a la arquitectura: la física la fija el usuario (en la spec), esta skill se encarga del boilerplate, del registro y del test esqueleto.

**Reparto de decisiones** (Reglas.md §2 y §3, desde el 2026-09-29): la arquitectura y la programación las decide la IA por completo. Al usuario sólo se le pregunta lo que cambia una ecuación o un resultado físico. No le presentes decisiones de software (carpeta, registro, estado propio, piezas genéricas): tómalas, documéntalas y repórtalas en una frase.

## Cuándo invocar

Activar siempre que el usuario pida añadir un nuevo:
- **Material** (constitutivo): elasticidad alternativa, plasticidad, daño, viscoelasticidad, hiperelasticidad, etc.
- **Elemento**: nueva formulación 1D/2D/3D (sólido, viga, cáscara, contacto…).
- **Solver**: lineal, no-lineal, path-following, dinámico, etc.

Disparadores típicos: "añade un material …", "crea un elemento …", "implementa un solver …", "/solidum-new …".

## Destino: programa principal o módulo de usuario

Lo decide la IA aplicando el **criterio de admisión** de Reglas.md §1 (ADR 0020). Una formulación es **estándar** si cumple las dos condiciones:

1. aparece en los textos de referencia del área: Zienkiewicz-Taylor, Hughes, Bathe, Belytschko-Liu-Moran, de Souza Neto-Perić-Owen, de Borst-Crisfield-Remmers-Verhoosel, Chopra;
2. está implementada en al menos un código general establecido: Abaqus, ANSYS, DIANA, Code_Aster, OpenSees.

Estándar → **programa principal** (sin `--user`). Si no cumple las dos → **módulo de usuario** (`--user <modulo>`, ver *Dentro de un módulo de usuario*). Sólo si el criterio no decide, pregunta al usuario antes de generar nada, con una pregunta y tu recomendación justificada: es un juicio sobre la literatura del área (Reglas.md §3). La clasificación queda anotada con su justificación en la entrada del catálogo (Reglas.md §1) y en la spec: en un componente estándar, en el bloque `admission` del contrato (`textbooks` y `general_codes`, al menos una entrada en cada uno; Reglas.md §4); en uno de módulo, con la condición que no cumple.

Las entradas de `admission` se escriben con los **identificadores canónicos** de `solidum/tools/spec.py`, no con los nombres de arriba: `textbooks` ∈ `ADMISSION_TEXTBOOKS` (`zienkiewicz_taylor`, `hughes`, `bathe`, `belytschko_liu_moran`, `de_souza_neto`, `de_borst_crisfield`, `chopra`) y `general_codes` ∈ `ADMISSION_GENERAL_CODES` (`abaqus`, `ansys`, `diana`, `code_aster`, `opensees`). Cada entrada es el identificador solo o `identificador: "nota breve"` (capítulo o apartado del texto; comando, elemento u opción en el código). La plantilla de spec lo recuerda y el validador rechaza un nombre que no esté en la lista, enumerando los válidos.

Ejemplos según el criterio:

- **Estándar**: XFEM (Belytschko-Liu-Moran, 2.ª ed.; Abaqus); leyes cohesivas tracción-salto genéricas con elementos de interfaz (de Borst-Crisfield-Remmers-Verhoosel; elementos cohesivos de Abaqus).
- **No estándar**: la discontinuidad embebida con cinemática KOS de Retama (2010) (módulo `discontinuities`); el seguimiento de trayectoria de grieta; el control del paso por liberación de energía de Gutiérrez (2004) (módulo `dissipation_control`: ningún código general lo implementa de forma nativa).

Una pieza estándar que hoy sólo consume un módulo sigue en él; cuando un componente del programa principal la necesita, pasa al programa principal sin física nueva y el módulo la reutiliza. Así pasó la familia cohesiva de `discontinuities` el 2026-11-10: hoy es la familia de **materiales de interfaz** del programa principal (`InterfaceMaterial`, `InterfaceMaterialRegistry`, sección YAML `interface_materials`, ADR 0033), en `solidum/materials/interface/`. Una ley tracción–desplazamiento relativo nueva (cohesiva, de adherencia) va allí si es estándar, con la plantilla `docs/specs/_template_interface_material.md`, declarando `GEOMETRY` (`"surface"` o `"line"`) y `JUMP_DIM`.

## Argumentos

`/solidum-new <kind> <Name> [--user <modulo>]`

- `kind` ∈ {`material`, `element`, `solver`}
- `Name`: PascalCase (`HyperelasticOgden`, `Shell4`, `DynamicNewmark`).
- `--user <modulo>`: genera el componente dentro del módulo de usuario `solidum/user/<modulo>/` (lo crea si no existe). `<modulo>` en snake_case y sin `_` inicial (`available_user_modules()` ignora esos subpaquetes). Lo decides tú con el criterio de admisión (sección *Destino*), aunque el usuario no lo escriba.

Si faltan `kind` o `Name`, dedúcelos de la petición o de la spec; pregunta sólo si no se deducen.

## Flujo

0. **Clasifica** el componente con el criterio de admisión (sección *Destino*) y localiza su spec, que es la orden de trabajo (Reglas.md §4): `docs/specs/<Name>.md` en el programa principal, `docs/user/<modulo>/specs/<Name>.md` en un módulo. El esqueleto puede generarse antes, pero la física no se escribe hasta que la spec está completa.
1. **Recoge los datos físicos** de la spec y pregunta al usuario sólo lo que falte, y sólo física (no satures):
   - **material**: dimensión de la deformación (1, 3 ó 6 componentes en Voigt) · parámetros físicos del constructor, con unidades · variables internas con significado físico (κ, ω, εᵖ…), y cuál gobierna el estado si hay una principal.
   - **element**: grados de libertad por nodo · número de nodos · dimensión de la deformación · regla de integración · parámetros geométricos (`A`, `I`, `thickness`…).
   - **solver**: algoritmo (lineal, Newton, control de carga o de desplazamiento, longitud de arco, dinámico…) · parámetros con significado físico y sus valores por omisión (tolerancias, incrementos).

   Los atributos declarativos los deduce la IA de esos datos, sin preguntarlos: `STRAIN_DIM`, `DOF_NAMES`, `SPATIAL_DIM` (elementos: 2 ó 3, la dimensión del espacio en que vive, junto a `DOF_NAMES`; ADR 0049, D11), `FIELDS` (solvers: los campos que resuelve, en su propio cuerpo; ADR 0049, D13), `N_INTEGRATION_POINTS`, `GEOMETRICALLY_NONLINEAR` (elementos: `True` sólo si la cinemática es corrotacional o de grandes desplazamientos; la red de seguridad del ADR 0019 lo usa y el barrido de contrato lo contrasta con la rigidez tras un giro rígido), `PRIMARY_STATE_VAR`, `STATE_SCHEMA` (`{nombre: forma}` de las variables internas, `{}` sin historia — obligatorio, ADR 0014). Un material cuya tangente no es la consistente (secante, elástica inicial) sobrescribe `has_consistent_tangent` → `False` (ADR 0045: el monitor de estabilidad no cuenta la inercia con ella); IMPL-EX ya lo hace por `uses_pseudo_time`. Todo elemento declara `SMALL_STRAIN_MEASURES` en su cuerpo (ADR 0045, barrido). Lo mismo con el carácter del elemento: si la formulación guarda historia fuera de los puntos de Gauss (un salto, una grieta, un contacto) es un **elemento con estado propio**, y si activa algo entre pasos toma **decisiones discretas** (ver Convenciones).
2. **Genera el archivo** en su carpeta canónica (ver Templates; con `--user`, en `solidum/user/<modulo>/`) usando `snake_case(Name)` como nombre de archivo.
3. **Genera el test esqueleto** en `tests/test_<snake>.py` (con `--user`, en `tests/user/<modulo>/test_<pref>_<snake>.py`) con un test mínimo de "se construye + compute_state/compute_element_state/solve devuelve shapes correctas".
4. **Verifica**: ejecuta `pytest tests/test_<snake>.py -x` (con `--user`: `pytest tests/user/<modulo>/ tests/test_main_program_purity.py tests/test_user_module_public_imports.py -x`) y confirma que el esqueleto pasa.
5. **Comunica al usuario**: la clasificación (estándar / módulo de usuario) con su justificación en una línea, los archivos creados, dónde queda el `# TODO: implementar la física aquí`, y el ejemplo YAML mínimo para usarlo (si aplica a material/element; con `--user`, incluye `user_modules: [<modulo>]`).

**No hace falta** tocar `__init__.py`, `registry.py` ni `yaml_parser.py` del programa principal: el decorador y el autodescubrimiento (o `load_user_module`, en un módulo de usuario) hacen el resto.

## Convenciones del proyecto

- **Firma del constructor anotada** (ADR 0049, punto 4): anota cada parámetro; el registro comprueba con la firma, antes de construir, el tipo y la finitud de los escalares (`float`, `int`, `bool`, `str` y sus uniones con `None`), la falta de obligatorios y las claves desconocidas, y entrega como `int` un entero escrito `3.0`. El **signo de un solo parámetro** es un marcador, no un `if`: `Annotated[float, Positive]` (`NonNegative` si el cero vale; también en un `int`: `Annotated[int, Positive]` es «≥ 1»; `from solidum.core.parameters import Positive`), con su `domain: positive` en `parameters` de la spec; si el rechazo merece una explicación, `Positive.with_note("Frase completa")` (una constante de módulo si la comparten varias clases, como `HARDENING` de `solidum/materials/_domains.py`). Un marcador sólo actúa en un `__init__` que el registro envuelve (o en un primitivo con `validated_init`): nunca en un ayudante (función, método o `staticmethod`; lo rechaza una prueba). Sin `**kwargs`. Lo exige `tests/test_parameter_sweep.py`, que recorre todo componente registrado sin darlo de alta.
- **Errores del constructor** (ADR 0049, punto 4, paso 2b): lo que no es el signo de un parámetro (rangos como ν ∈ (−1, 0.5), opciones de una lista, parámetros que se cruzan, datos no escalares, un material incompatible) se comprueba en el constructor y lanza `InvalidParameterError` (`from solidum.core.errors import InvalidParameterError`; es `ValueError`). **El mensaje no lleva el nombre del componente**: el registro antepone `Nombre(id=N): ` (también en `from_yaml`); sí nombra el objeto **ajeno** del que habla (un método del material llamado desde el constructor del elemento: `f"{type(self).__name__}: la longitud …"` en el material). Un error que el YAML no puede producir (mal uso del API, contrato de quien programa) lleva al lado `# clase C: <razón>`. Un nombre que no está en un registro ya sale marcado (`UnknownComponentError`). Lo exige `tests/test_constructor_errors_are_marked.py`, que recorre todo lo que ejecuta un constructor (también por métodos de otros objetos y funciones importadas dentro). Un método con nombre de contenedor (`add`, `get`, `update`…) de un objeto auxiliar sólo lo sigue si el receptor tiene tipo deducible: guarda el auxiliar como `self.t = Clase(...)` o en un parámetro anotado, no en una lista o un diccionario.
- Material: hereda de `solidum.core.material.Material`. Decora con `@MaterialRegistry.register`. Implementa `compute_state(strain, state_vars=None) -> (stress, tangent, new_state_vars)` y declara `STATE_SCHEMA` (el barrido de contratos comprueba que coincide con el estado devuelto). El kernel por lotes (`BATCH_KERNEL`, `batch_params`, `batch_matrix`) es opcional; ver ADR 0014. Un material 2D (`STRAIN_DIM = 3`) declara su `hypothesis` (`'plane_stress'` o `'plane_strain'`; atributo de la clase o de la instancia, o propiedad): con ella la base da ε_zz = 0 en deformación plana (decisión del usuario del 2026-12-25; lo exige `tests/test_nonfinite_output.py`). Si da ε_zz en esfuerzo plano, la da en todos sus puntos: `None` en unos y un número en otros es un error de programación (ADR 0049, punto 12). Un material 2D que redefine `out_of_plane_stress` o `out_of_plane_strain` (σ_zz, ε_zz de la salida) declara cómo se linealiza en el estado de una etapa (ADR 0048 punto 4): `OUT_OF_PLANE_AFFINE = True` si la fórmula es afín en σ con las variables internas fijas (`ν·(σ_xx + σ_yy)`, la de `sigma_zz_plane_strain`), o `out_of_plane_<stress|strain>_tangent(σ, variables)` con su derivada respecto de σ (y `batch_out_of_plane_<stress|strain>_tangent` si tiene la versión por arreglos) si no lo es (p. ej. lineal a trozos por el signo de los principales). La declaración va en la clase que define la fórmula (una subclase que la redefine no hereda la del padre). Si el material es batchable y redefine `out_of_plane_strain` (el `E₃₃` del aviso de rango de los sólidos TL por familias; ADR 0046, paso 3), su versión por arreglos `batch_out_of_plane_strain(σ, S)` (o `None` si no la da) va en la misma clase o por debajo: la de `Material` recorre los puntos con la fórmula; una vectorizada heredada de un padre con otra fórmula sería falsa (lo exige un barrido de `tests/test_solid_tl_batch_output.py`). Lo exige un barrido de `tests/test_constitutive_hooks.py`, y `tests/test_material_contract_sweep.py` comprueba la afinidad y la tangente declaradas.
- Element: hereda de `solidum.core.element.Element`. Decora con `@ElementRegistry.register`. Implementa `compute_element_state(u_e) -> (K_e, F_int_e)`. La base se encarga de `state_vars`, validación STRAIN_DIM, registro de DOFs, creación de `ElementState` y del `commit_state` **de lo que vive en `ElementState`** (variables internas y esfuerzos por punto de Gauss).
  - **Respuesta del material: sólo por los ganchos de la base** (ADR 0048, pieza P11): `self.material_response(g, strain)` → `(σ, D, estado de prueba)`, `self.section_response(g, e)` en marcos con sección, `self.interface_response(g, jump)` y `self.interface_energy(g, jump, trial)` en interfaces, y `self.material_probe(g, strain)` / `self.section_probe(g, e)` para consultas auxiliares fuera de la evaluación (p. ej. el esfuerzo en `u = 0`). El gancho lee `self.state.vars[g]`; no se le pasa el estado. **Exactamente una respuesta por punto en cada evaluación** (`compute_element_state` y la linealización): una tangente numérica o cualquier otra consulta al punto va por las sondas. Nunca `self.material.compute_state(...)`, `compute_traction`, `stored_energy` de la ley ni `getattr(self.section, ...)`, ni siquiera como alias: los rechaza `tests/test_constitutive_hooks.py` (un espía sobre la fábrica del elemento en el arnés de contrato y una prueba sintáctica; también en módulos de usuario). Tampoco redefinir los ganchos ni `linearized_response`, ni en la clase ni en un mixin (lo rechaza la base al definir la clase): una deformación transformada (sin la térmica) se calcula antes de llamar al gancho; la linealización en `u = 0` de un elemento de cinemática no lineal va en `compute_linearized_state`.
  - **Esfuerzo por punto de la salida: por el acceso único** (ADR 0048, paso C): la nube de puntos y las sondas lo piden con las plantillas `output_point_stresses(U, trial)` y `point_output(U, trial)`, que no se redefinen. Un sólido de cinemática lineal con `compute_gauss_state` no tiene que hacer nada (la plantilla lo reevalúa por los ganchos). Una barra de cinemática lineal sin `compute_gauss_state` redefine `linearized_point_stresses(U)` (su σ reevaluado en `U` por el gancho, como `_TrussLine`); un elemento de cinemática no lineal, la linealización de sus medidas en la base; uno que convierte su estado (Cauchy/PK2, como los `<Padre>TL`) implementa `compute_point_output` y `linearized_point_output`. Ningún lector fuera de los archivos de elementos lee `state.stresses` (prueba sintáctica). Las dos medidas de un sólido en seis componentes (esfuerzo con σ_zz, deformación) las leen la nube y la historia por la plantilla `output_point_fields(U, trial, stresses=…, strains=…)` (serie H3), con las reglas de `core/point_fields.py`: un sólido nuevo con `compute_gauss_state` (o con `compute_point_output` si convierte su estado) no tiene que hacer nada; un elemento de 3 o 6 componentes con esfuerzo por punto y sin `compute_gauss_state` no es un sólido de la salida (`has_solid_point_output`) y la historia lo rechaza con un mensaje. **Redefinir una salida en una subclase de un elemento por lotes** (`compute_point_output`, `linearized_point_stresses`, `linearized_point_output`, `compute_gauss_state`, `compute_stored_energy`, `compute_nodal_forces`, `small_strain_measures`, `green_lagrange_strains`; `_OWN_OUTPUT_METHODS` de `math/batch/family.py`, ADR 0020 P8): la subclase sigue ensamblando por lotes, pero su salida se lee elemento a elemento (no por los arreglos de la familia, que la calcularían como la clase base). Redefinir la evaluación (`compute_element_state`, `compute_linearized_state`, `commit_state`, `prepare_step`, `revise_step`) la saca del camino por lotes. Un elemento con giros y deformación por punto declara `POINT_STRESS_OUTPUT` (falso si guarda resultantes de sección, como los marcos en `FrameSectionMixin`; un barrido lo exige).
  - **Salidas del elemento: por sus implementaciones, nunca redefiniendo las plantillas** (ADR 0048, paso B-0): las fuerzas internas de un elemento 1D van en `compute_element_forces(U, equivalent_load)`, la energía almacenada en `compute_stored_energy(U, trial)` con su pareja obligatoria `compute_nodal_forces(U, trial)` (ADR 0043 §5) y el diccionario legado, si hiciera falta, en `compute_legacy_output(U)`. `internal_forces`, `stored_energy`, `nodal_forces` y `compute_internal_forces` son métodos plantilla de la base (los rechaza el guardián si se redefinen). La componente fuera del plano de un sólido 2D se lee con `self.point_out_of_plane_stress(g, σ, trial)` / `self.point_out_of_plane_strain(g, σ, trial)`, nunca con `self.material.out_of_plane_*` (prueba sintáctica en `tests/test_constitutive_hooks.py`).
  - **Elemento con estado propio** (historia fuera de `ElementState`: un salto, una grieta, un contacto; ADR 0020, P8): la base no lo conoce. Declara `OWN_STATE = True` en su cuerpo (ADR 0048; un barrido lo exige a toda clase que redefine `commit_state`, `prepare_step` o `revise_step`): queda exento de la prueba de los ganchos (y, desde el paso A del ADR 0048, fuera de los análisis de rigidez fija desde el estado virgen; sobre una etapa no lineal, la base pone sola una guarda en `compute_element_state` y `compute_gauss_state`: fuera del estado de la etapa son error, paso B-i; otra salida propia que evalúe la ley llama al principio a `self.ensure_output_at_base(U, "qué")`). El elemento sobrescribe `commit_state` (llama a `super().commit_state()` y confirma su propio estado) y `compute_global_stiffness` (la evaluación auxiliar en `u = 0` no debe dejar huella en su trial propio: lo guarda y lo restaura al salir). No va por el camino por lotes: `element_is_batchable` lo excluye si la clase redefine `compute_element_state` o `commit_state` por debajo de la que declaró `BATCH_KINEMATICS`, así que **no declares `BATCH_KINEMATICS` en la propia clase con estado propio** (la protección dejaría de verla). Modelo: `solidum/user/discontinuities/embedded_cst.py`.
  - **Fuerza de cuerpo como campo b(x)**: si el elemento tiene `compute_body_load` pero no admite un campo, declara la razón a media frase en `BODY_FORCE_FIELD_UNSUPPORTED` (como los cables) y la usa en su `InvalidParameterError`; la lectura del YAML lo rechaza al leer (ADR 0049, paso 5b; lo vigila `TestFuerzaDeCuerpo` del barrido de elementos). Todo campo de carga se evalúa en el punto con las coordenadas del elemento (`SPATIAL_DIM`), y la normal con las mismas, sin completarlas con ceros: así una expresión con `z` en un elemento 2D es un error y no un 0 (ADR 0049, D15; lo vigila `TestCampoDeCargaConLasCoordenadasDelElemento`). En un módulo de usuario, añade esa batería y las de cargas al arnés del módulo.
  - **Decisiones discretas entre pasos** (activar una grieta o un contacto): sobrescribe `prepare_step(U_committed)` en vez de decidir dentro del Newton; debe ser idempotente para el mismo `U_committed` (tras una bisección, los solvers estáticos que bisecan repiten la llamada con el mismo campo). ADR 0020, P5. Para decidir con el campo convergido del **propio** paso (sin llegar un paso tarde), sobrescribe además `revise_step(U_converged) -> bool`: el corrector lo consulta antes de confirmar y, si devuelve `True`, repite el intento; idempotente, sin cambiar restricciones ni topología (ADR 0041, P9). Con cualquiera de los dos ganchos el elemento no va por lotes (P8).
  - **Vista del modelo entero desde un elemento** (p. ej. el borde libre del dominio): `self.domain` (ADR 0042, P10) da el dominio que contiene el elemento, o `None` si no está en ninguno; con `solidum.mesh.free_boundary(domain.elements.values(), dim, dofs=...)` se obtiene el contorno libre, y `domain.topology_version` sirve de huella para guardarlo. Nunca escribir en `domain.elements` directamente: `Domain.add_element` o `Domain.replace_element`. Un elemento 2D o 3D declara sus lados o caras (`EDGE_NODES`/`FACE_NODES`) para que el contorno libre lo cuente.
  - **Referencias a otras familias**: `REFERENCE_KWARGS` declara qué parámetros del constructor son el `id` de un objeto de una familia de material (por omisión `{"material": MaterialRegistry}`; un elemento térmico declara `ThermalMaterialRegistry`; uno con dos materiales declara las dos). El lector YAML valida y resuelve la referencia. ADR 0020, P3.
- Solver: deriva de `Solver` (`solidum.core.solver`; los mixins `TransientTerminationMixin` y `LinearizedStateMixin` ya derivan de ella) y declara su `PIPELINE_KIND`. Decora con `@SolverRegistry.register`. Constructor recibe `assembler` como primer arg. Implementa `solve(F_ext_global, step_callback=None) -> U_global`.
  - **Comprobaciones con el modelo** (ADR 0049, paso 5b): lo que se decide con sus datos y el modelo sin calcular (un tamaño frente a `ndof`, un nodo que existe, un grado de libertad prescrito, más modos que libres) va en `model_problems(self, context) -> list[str]`, con la misma función que usa `solve` para lanzarlo y encadenando `super()`: así lo rechaza la lectura del YAML, sin calcular las etapas anteriores, y la red de `solidum.run*`. No ensambla ni cambia nada (`tests/test_solver_construction_contract.py`). Si ensambla la masa o la capacidad, `ASSEMBLES_MASS = True` (la lectura comprueba entonces la masa del modelo; la prueba compara la declaración con lo que hace). Si avanza en el tiempo, `end_time(t_start)` da su instante final al análisis que lo continúe. Si no es estático y continúa otras etapas, define `continue_from(previous)`; sin él, sólo puede ser la primera etapa.
  - **Contrato de construcción** (ADR 0049, punto 6; docstring de `SolverRegistry`): el constructor sólo guarda, convierte y comprueba sus datos (con `InvalidParameterError`; los bloques del YAML con `float_array` o `check_keywords`, como `rayleigh`); no ensambla, no numera, no lee los apoyos ni los grados de libertad libres y no cambia el ensamblador ni el dominio. Lo que depende del modelo (el tamaño de un vector, un nodo que existe), al resolver. Lo vigila `tests/test_solver_construction_contract.py`: añade los parámetros mínimos del solver a `tests/_solvers_minimos.py` (`PARAMS`, o `PARAMS_MODULOS` en un módulo de usuario).
  - Las etapas (`u0`, `constant_load`) se infieren de la firma de `solve`: decláralas sólo si el solver las admite (ADR 0049, punto 7).
  - Todo `raise` del módulo lleva una marca (`InvalidParameterError` para un dato; una subclase de `AnalysisStoppedError` para un análisis que se detiene) o, en el programa principal, la etiqueta `# clase C: <razón>` (`tests/test_solver_errors_are_marked.py`).
  - Si avanza por pasos, invoca `self.assembler.prepare_all_steps(U_committed)` al empezar cada intento de paso, con el campo convergido del paso anterior y antes del primer ensamblaje, también al repetir un paso tras una bisección (ADR 0020, P5).
  - Si avanza por pasos, declara también el incremento de su parámetro de control (pseudo-tiempo: Δλ, longitud de arco, Δt…) en cada intento, con `prepare_all_steps(U, pseudo_time_increment=Δτ)` o, si lo conoce después del predictor, con `self.assembler.set_pseudo_time_increment(Δτ)` antes del corrector (ADR 0034). Sin eso, un modelo con materiales IMPL-EX se rechaza en el primer commit.
  - Si es una variante de arco que sólo cambia la restricción del paso, hereda de `ArcLengthSolver` y extiende `ArcProblem` redefiniendo `constraint` (`from solidum.math.solvers import ArcLengthSolver, ArcProblem`), como `IndirectDisplacementSolver`.
  - Si construye `StiffnessProperties` a mano (en vez de usar el corrector), pasa `near_nullspace=assembler.near_nullspace` (ADR 0018). Si resuelve un estático lineal sin corrector, verifica la solución con `check_linear_solution` de `solidum/math/solvers/model_checks.py` (ADR 0019).
- Comentarios: solo cuando el "por qué" no sea obvio (sigue las reglas del proyecto). No documentar el "qué" — los nombres ya lo dicen.
- Idioma: docstrings y mensajes al usuario en español; código en inglés.

## Templates

Con `--user <modulo>`, cada plantilla va en `solidum/user/<modulo>/<snake>.py` con dos diferencias:

- Un material de una familia propia del módulo hereda de la clase base de esa familia (no de `Material`) y se decora con su registro (ver *Dentro de un módulo de usuario*).
- Del programa principal sólo se importan rutas y nombres públicos, sin guion bajo; `tests/test_user_module_public_imports.py` lo comprueba. La plantilla de solver importa de `solidum.math.solvers._shared`, que sólo vale dentro del programa principal: en un módulo, el logger sale de `solidum.logging.get_logger("user.<modulo>")`, y una utilidad que sólo exista en un módulo privado (hoy `domain_is_symmetric`) se hace pública en el programa principal antes de usarla (reexport en el `__init__.py` del paquete y en su `__all__`), como pieza genérica.

### material — `solidum/materials/<snake>.py`

```python
from typing import Annotated

import numpy as np
from solidum.core.errors import InvalidParameterError
from solidum.core.material import Material
from solidum.core.parameters import NonNegative, Positive
from solidum.registry import MaterialRegistry


@MaterialRegistry.register
class {{Name}}(Material):
    """{{Descripción de una línea de la ley constitutiva}}.

    Parameters
    ----------
    {{param}} : {{tipo}}
        {{descripción}}
    """
    STRAIN_DIM = {{1|3|6}}
    PRIMARY_STATE_VAR = {{'kappa' o None}}
    # Variables internas como {nombre: forma}, en el orden en que se guardan por
    # filas en el ensamblaje por lotes (ADR 0014). {} si no hay historia.
    STATE_SCHEMA = {{{'kappa': (), 'damage': ()} o {}}}
    # Opcional: kernel puntual @njit con firma MAT_SIG (solidum/math/batch/signatures.py)
    # que llame al return mapping; sin él el material sigue el camino por elemento.
    # BATCH_KERNEL = _{{snake}}_batch

    def __init__(self, E: Annotated[float, Positive], {{params}},
                 density: Annotated[float, NonNegative] | None = None):
        # Tipo, finitud y signo de cada parámetro: el gancho de la firma (ADR
        # 0049, punto 4), con su `domain` en la spec. Aquí sólo los rangos y
        # los cruces, sin el nombre del material en el mensaje, p. ej.:
        #     if not -1.0 < nu < 0.5:
        #         raise InvalidParameterError(f"nu={nu} fuera del rango (-1, 0.5).")
        # density es opcional (ADR 0008): el material la declara solo si el
        # análisis la requiere. Consumidores que la necesitan (peso propio,
        # matriz de masa) fallan con ValueError si la encuentran como None.
        # TODO: almacenar parámetros físicos como atributos.
        self.density = density

    def compute_state(self, strain, state_vars=None):
        # TODO: implementar la física
        # 1) Recuperar variables internas del state_vars (con defaults si es None).
        # 2) Calcular trial elástico.
        # 3) Aplicar criterio (fluencia, daño, etc.) y corregir si toca.
        #    Si para este strain no hay respuesta válida (p. ej. un ápice sin
        #    retorno), raise self.inadmissible_iterate_error() —sobreescrito
        #    con el texto de la causa, que exige tests/test_inadmissible_iterate.py—,
        #    nunca ValueError; el kernel por lotes
        #    marca flag[0] = 2 sin lanzar (ADR 0049, punto 11).
        # 4) Devolver (stress, tangent, new_state_vars).
        raise NotImplementedError
```

### element — `solidum/elements/<familia>/<snake>.py`

`<familia>` es la subcarpeta existente que le corresponda (`solid_2d`, `solid_3d`, `frame`, `thermal`); los elementos sueltos (`truss.py`, `cable.py`, `frame3d.py`) viven en `solidum/elements/`.

```python
import numpy as np
from typing import List
from solidum.core.element import Element
from solidum.core.errors import InvalidParameterError
from solidum.core.node import Node
from solidum.core.material import Material
from solidum.registry import ElementRegistry


@ElementRegistry.register
class {{Name}}(Element):
    """{{Descripción de una línea}}."""
    DOF_NAMES = {{['ux', 'uy', ...]}}
    # Dimensión del espacio (ADR 0049, D11): coordenadas de cada nodo y componentes de
    # los vectores que recibe. Obligatoria (la exige el barrido de elementos); la base
    # rechaza al construir un nodo con otra cantidad de coordenadas.
    SPATIAL_DIM = {{2|3}}
    STRAIN_DIM = {{1|3|6}}
    N_INTEGRATION_POINTS = {{int}}
    # Número de nodos (ADR 0049, paso 3b): la base lo deriva de REFERENCE_NODES; sin
    # nodos de referencia (barras, cables, marcos), declararlo. El registro rechaza al
    # construir otra longitud de `nodes` y el lector del YAML, al leer: el constructor
    # NO lo comprueba a mano. Todo elemento registrado lo declara (lo exige un barrido).
    N_NODES = {{n_nodes}}
    # GEOMETRICALLY_NONLINEAR = True   # sólo si la cinemática es corrotacional o de grandes
    #                                  # desplazamientos (ADR 0019): su rigidez puede crecer al deformarse
    # Rango de pequeñas deformaciones que vigila el monitor de estabilidad (ADR 0045):
    # OBLIGATORIO en el cuerpo de la clase (lo exige un barrido). () si no hay rango que
    # vigilar (pequeños desplazamientos, deformaciones finitas); si no, los nombres de
    # solidum.math.solvers.stability.MEASURES y un small_strain_measures(U) puro.
    SMALL_STRAIN_MEASURES = ()
    # Opcional (ADR 0014): cinemática compilada `detJ = kin(pt, coords, B)` con firma
    # KIN_SIG, la misma que use compute_element_state, para entrar en el camino por lotes.
    # BATCH_KINEMATICS = _batch_kin_{{snake}}      # firma KIN_SIG; NO lanza: devuelve det J <= 0 si degenera
    # BATCH_SHAPE_FUNCTIONS = staticmethod(_N_{{snake}})   # N(xi, eta[, zeta]) para points_global del post-proceso

    def __init__(self, element_id: int, nodes: List[Node], material: Material,
                 {{params_extra}}):
        # Errores del dato: InvalidParameterError, sin el nombre del componente
        # (el registro antepone "{{Name}}(id=N): ", ADR 0049, punto 4).
        # Asignar atributos extra ANTES de super() para que estén disponibles
        # si la subclase necesita usarlos durante init.
        # TODO: self.{{param}} = {{param}}
        super().__init__(element_id, nodes, material)
        # TODO: precalcular geometría inicial (L0, c, s, T, etc.)

    def compute_element_state(self, u_e: np.ndarray):
        # TODO: implementar la cinemática y la rigidez tangente.
        # 1) Calcular strain a partir de u_e (matriz B, transformación T, etc.).
        # 2) Pedir la respuesta del punto por el gancho de la clase base (ADR 0048, P11):
        #    sigma, D, new_state = self.material_response(ip, strain)
        #    NUNCA self.material.compute_state(...) directo: lo rechaza
        #    tests/test_constitutive_hooks.py. Sección de marco: self.section_response(ip, e);
        #    ley de interfaz: self.interface_response(ip, jump) y self.interface_energy(ip, jump, trial);
        #    consultas auxiliares fuera de la evaluación: self.material_probe / self.section_probe.
        # 3) Guardar en self.state.vars_trial[ip] y self.state.stresses_trial[ip].
        # 4) Ensamblar K_e y F_int_e con dV = detJ * weight * thickness.
        raise NotImplementedError

    # Sólo si el elemento guarda estado propio fuera de ElementState (ADR 0020, P8):
    # declararlo en el cuerpo de la clase (ADR 0048; lo exige un barrido a toda clase que
    # redefine commit_state, prepare_step o revise_step); desde el paso A del ADR 0048, fuera de los lineales:
    # OWN_STATE = True
    # def commit_state(self) -> None:
    #     super().commit_state()
    #     # TODO: confirmar el estado propio (trial -> convergido).
    #
    # def compute_global_stiffness(self) -> np.ndarray:
    #     # TODO: guardar el trial propio, llamar a super() y restaurarlo al salir.
    #
    # Sólo si toma decisiones discretas entre pasos (ADR 0020, P5):
    # def prepare_step(self, U_committed: np.ndarray) -> None:
    # Y/o, para decidir con el campo convergido del propio paso (ADR 0041, P9):
    # def revise_step(self, U_converged: np.ndarray) -> bool:
    #     # TODO: True sólo si cambió una decisión; idempotente; sin tocar restricciones.
    #     # TODO: decidir con el estado convergido; idempotente para el mismo U_committed.
```

**Su variante de desplazamientos grandes** (Lagrangiano total, ADR 0046): todo sólido isoparamétrico nuevo del programa principal lleva su `<Nombre>TL` en `solidum/elements/solid_tl/solid_2d.py` o `solid_3d.py`, sin código propio salvo las cinco declaraciones en su cuerpo (lo exige `tests/test_solid_tl.py`), más una spec corta de extensión de `Quad4TL` (`docs/specs/<Nombre>TL.md`) y su entrada en `__all__` del paquete. El padre debe declarar `BATCH_KINEMATICS` y tener su gradiente `_batch_grad_<snake>` (firma `KIN_SIG`, `dN/dX` de `(d, n)`) junto a su `_batch_kin_<snake>`:

```python
@ElementRegistry.register
class {{Name}}TL(TotalLagrangianSolid, {{Name}}):
    """{{descripción}} en Lagrangiano total (spec ``{{Name}}TL``)."""
    GEOMETRICALLY_NONLINEAR = True
    SMALL_STRAIN_MEASURES = ("green_lagrange",)
    BATCH_KINEMATICS = _batch_kin_{{snake}}
    BATCH_GRADIENT = _batch_grad_{{snake}}
    BATCH_FORMULATION = "total_lagrangian"
```

`TotalLagrangianSolid` no define `__init__` (el lector valida los argumentos por la firma del padre). La opción de malla `mesh_kinematics: total_lagrangian` encuentra la variante por la clase, sin tablas.

### element de línea (barra o marco) — `solidum/elements/<snake>.py` o `solidum/elements/frame/<snake>.py`

Una barra o un marco de dos nodos hereda `LineElementMixin` (`solidum/elements/_line.py`; ADR 0022 fase 4 y ADR 0044) antes de `Element`: con eso recibe la fuerza de cuerpo como campo, el bloque YAML `line_loads` y las fuerzas internas a lo largo del elemento (historia con `at`, archivo de diagramas, figura `diagram`) **sin tocar el lector ni la salida**. Lo que declara:

```python
from solidum.elements._line import LineElementMixin


@ElementRegistry.register
class {{Name}}(LineElementMixin, Element):
    DOF_NAMES = [...]
    SPATIAL_DIM = {{2|3}}          # obligatorio (ADR 0049, D11)
    SMALL_STRAIN_MEASURES = ()     # obligatorio (ADR 0045); ("axial",) en una barra corrotacional
    LINE_FIELDS = (...)            # "u", "v", "w", "theta_x", ... (desplazamientos primero)
    LINE_STRAINS = (...)           # "eps", "twist", "kappa_y", "kappa_z", "gamma_y"
    # Capacidades (ADR 0044 §1), las lee el lector y la salida; por omisión True, True, True, False:
    LINE_LOADS = True              # recibe line_loads
    LINE_LOAD_LOCAL_AXES = True    # False si no hay ejes de sección (armadura 3D)
    INTERNAL_FORCES_ALONG = True   # False si un nodo interior aplica fuerza dentro del tramo
    LINE_LOAD_BY_COMPONENT = False # True en las armaduras (reparto por componente global)
    INTERNAL_FORCE_NAMES = COMPONENTS_OF_KIND["frame2d"]  # las de su familia (core/element_forces.py)

    def _line_interpolation(self, xi):   # (N (n,k,m), B (n,s,m)) en ejes locales, ξ ∈ [0, 1]
        ...
    def _to_local(self, u_e): ...        # DOF globales → locales
    def _to_global(self, f_local): ...   # (marcos) fuerzas locales → globales
    def _load_axes(self): ...            # ejes locales (filas, en globales) de la geometría de referencia
    def _load_area(self) -> float: ...   # área de la fuerza de cuerpo (Σ A_i con sección)
    def _linear_density(self) -> float: ...  # ρA del peso propio
    def internal_force_axes(self, U):    # sólo si es corrotacional: ejes de la cuerda corriente y su l
        ...
```

- `compute_body_load` y `compute_self_weight` siguen con su forma cerrada; las muestras (`body_load_samples`, `self_weight_samples`) salen de `_load_area` y `_linear_density` en el mixin y **no se redefinen**. La prueba de `tests/test_line_loads.py` exige `compute_body_load(b) = line_load_vector(body_load_samples(b))`.
- `compute_element_forces` (lo pide la plantilla `internal_forces`) devuelve un `ElementForces` de una familia de `_ALONG_TERMS` (`truss`, `frame2d`, `frame3d`, en `solidum/core/element_forces.py`): ahí viven los signos de las fuerzas internas a lo largo del elemento; una familia nueva es una fila de esa tabla y es física (spec y `teorico-solidum`).
- `INTERNAL_FORCE_NAMES` declara esas fuerzas internas en su orden (`COMPONENTS_OF_KIND[<familia>]`): la salida las lee de la clase para comprobar al leer el archivo las columnas de la historia, los campos del VTK y la figura del diagrama, sin evaluar el elemento (ADR 0049, paso 5b). La exige el barrido de `tests/test_element_contract_sweep.py`, que la compara con `internal_forces`.
- `internal_forces_from_nodal` usa los ejes de `internal_force_axes` (un solo lugar para los ejes). Con cinemática no lineal, `internal_forces_axes_rate(F_e, U_global, du_e, f_eq)` recibe el incremento **local** del elemento (ADR 0048, paso B-i).
- Hoy el mixin es capacidad del programa principal (ruta privada): un elemento de línea en un módulo de usuario necesita antes publicarlo como pieza del ADR 0020 (ADR 0044 §1).

**Si es corrotacional** (`GEOMETRICALLY_NONLINEAR = True`): hereda primero `CorotLinearizationMixin` (o `CorotAxialMixin`, de `solidum/elements/_corot.py`), pone su evaluación en `_evaluate_state(u_e)` y su geometría corriente en `_corotational_geometry(u_e)`, y define `_reference_geometry(u_e)` (la misma tupla linealizada en `u = 0`) y `_geometric_stiffness_pair(f, u_e)` (`K_σ(q₀)`, `K_σ(q_lin)`, o `(None, None)` sin fuerzas iniciales). Así un análisis lineal lo evalúa como su linealización (ADR 0046 punto 10, `tests/test_corot_linear_analysis.py`). Toda salida pasa por `_current_geometry`. Si existe el elemento de pequeños desplazamientos del que es versión (mismos argumentos y misma rigidez en `u = 0`), lo declara en `LINEARIZATION = "<Lineal>"`: la opción `kinematics: total_lagrangian` lo propone cuando alguien declara el lineal (spec `Quad4TL` Q14; un barrido compara las dos rigideces). **Salida por punto sobre una etapa no lineal** (paso C del ADR 0048): si el elemento tiene esfuerzo por punto que lee la salida (barra o cable: `point_quantity.has_point_stress_output`), redefine `linearized_point_stresses(U)`: el esfuerzo de cada punto en el modelo linealizado en la base capturada, desde `self._base_increment(U)` y `material_probe`, sin evaluar el elemento ni tocar el estado (modelo: `CorotAxialMixin`). Sin él, su lectura fuera de la base es error; lo exige un barrido de `tests/test_linearized_point_output.py`.

### element de interfaz de espesor nulo — `solidum/elements/interface/<snake>.py`

Un elemento que une dos caras por pares de nodos y entrega a una ley de `interface_materials` el salto en ejes locales (ADR 0043). **No escribe `compute_element_state`**: hereda la base pública `InterfaceElement` (bucle por punto, ejes, holgura inicial, reglas `nodal`/`gauss`, salida, energía almacenada) y declara sólo su cara y sus nodos. El tipo de cara debe estar en `FACE_CELLS` de `solidum/elements/interface/_shared.py` (`line`, `line3`, `tri`, `quad`); una cara nueva es una fila de esa tabla (`FaceCell`: funciones de forma, reglas de Gauss y nodal, dónde se evalúan ejes y medidas nodales) y es física: spec y `teorico-solidum`. `__init_subclass__` comprueba al definir la clase que los nodos casan con la cara y que `N_INTEGRATION_POINTS` es el de las dos reglas. El generador (`pair`/`split`) la encuentra en el registro por `(JUMP_DIM, N_FACE_NODES)`; si hay más de una para la misma cara, se elige con `element:`.

```python
from solidum.elements.interface import InterfaceElement
from solidum.registry import ElementRegistry


@ElementRegistry.register
class {{Name}}(InterfaceElement):
    """{{Descripción}}: cara A = (...), cara B = (...), con ... frente a ...."""
    DOF_NAMES = {{['ux', 'uy'] | ['ux', 'uy', 'uz']}}
    SPATIAL_DIM = {{2|3}}              # obligatorio (ADR 0049, D11); igual a JUMP_DIM
    SMALL_STRAIN_MEASURES = ()         # obligatorio (ADR 0045)
    JUMP_DIM = {{2|3}}                 # componentes del salto (n, s) o (n, s1, s2)
    FACE_CELL = "{{line|line3|tri|quad}}"
    N_FACE_NODES = {{n}}
    A_NODES = ({{posiciones de la cara A en el orden de sus funciones de forma}})
    B_NODES = ({{posición del par en B de cada nodo de A}})
    N_INTEGRATION_POINTS = {{n_g}}     # el de las dos reglas de la cara
    VTK_CELL_TYPE = "{{quad|quad6|wedge|hexahedron|...}}"
```

En la spec: `interface.field: interface` y `jump_dim`. En `tests/test_element_contract_sweep.py`: su fábrica en `FABRICAS` (geometría de caras coincidentes, `MAT_INTERFAZ`). Un módulo de usuario la hereda por la misma ruta pública (modelo: `tests/test_user_module_interface_element.py`).

### solver — `solidum/math/solvers/<snake>.py`

```python
from typing import Optional

import numpy as np
import scipy.sparse.linalg as spla

from solidum.constants import ZERO_TOL
from solidum.core.dof_names import MECHANICAL_FIELD
from solidum.core.solver import Solver
from solidum.math.convergence import ConvergenceCriterion
from solidum.math.solvers._shared import _log, domain_is_symmetric
from solidum.math.solvers.corrector import (
    NewtonCorrector,
    default_calibration_scales,
    releases_corrector,
)
from solidum.math.solvers.model_checks import ensure_statically_restrained
from solidum.registry import SolverRegistry


@SolverRegistry.register
class {{Name}}(Solver):
    """{{Descripción de una línea}}."""

    #: Familia del entrypoint (ADR 0002): "static", "transient", "modal"...
    PIPELINE_KIND = "{{familia}}"
    #: Rigidez fija (ADR 0043, ADR 0048): True si no se actualiza con el estado.
    FIXED_STIFFNESS = {{True|False}}
    #: Presión seguidora (ADR 0047, punto 6), en el cuerpo de la clase (no se
    #: hereda: lo exige el barrido): True si el solver la admite (la carga
    #: entra por los términos de su problema, ``load_terms``); False si no
    #: (las guardas la rechazan con su texto).
    FOLLOWER_LOADS = {{True|False}}
    #: Campos que resuelve (ADR 0049, D13), en el cuerpo de la clase (no se
    #: hereda: lo exige el barrido): frozenset de MECHANICAL_FIELD y/o
    #: THERMAL_FIELD (solidum.core.dof_names). Un modelo con elementos de otro
    #: campo se rechaza al leer y al calcular.
    FIELDS = frozenset({MECHANICAL_FIELD})

    def __init__(self, assembler, convergence: Optional[ConvergenceCriterion] = None,
                 {{otros_params}}, linear_algebra: str = "auto"):
        self.assembler = assembler
        # Política de convergencia (ADR 0007). Si es None, defaults del proyecto.
        self.convergence = convergence if convergence is not None else ConvergenceCriterion()
        self.linear_algebra = linear_algebra
        # Corrector de Newton compartido (ADR 0015): bucle, backend con
        # degradacion a LU, Newton modificado, line search y telemetria.
        self.corrector = NewtonCorrector(
            self.convergence, max_iter=20,
            is_symmetric=domain_is_symmetric(assembler.domain),
            is_positive_definite=True, linear_algebra=linear_algebra,
            # Modos de cuerpo rígido para el AMG del solver iterativo
            # (ADR 0018); perezoso: sólo se calcula si se pide 'iterative'.
            near_nullspace=assembler.near_nullspace,
            # Veredicto de simetría antes de cada factorización fresca, con
            # las cargas del paso (ADR 0047, punto 5).
            symmetry=assembler.tangent_symmetry,
        )
        # TODO: parámetros adicionales. Imposición de Dirichlet: usa
        # assembler.reduce(K, F, U_current=..., load_factor=...) y
        # assembler.expand(u_red, T, g) — eliminación directa (ADR 0004).
        # Una matriz propia (masa, amortiguamiento) se reduce con
        # solidum.bc.constraints.reduce_matrix(M, T), nunca con T.T @ M @ T
        # (ADR 0040; una prueba lo vigila).

    def model_problems(self, context) -> list[str]:
        """Lo que se decide con estos datos y el modelo sin calcular (ADR
        0049, paso 5b): ``context`` (``AnalysisContext``) da ``domain``,
        ``ndof``, ``prescribed``, ``slaves``, ``free_dof_count``,
        ``continues`` y ``t_start``. Cada problema, un texto con el nombre del
        solver delante; la misma función que lanza ``solve`` con
        ``InvalidParameterError``. Lo llaman la lectura del YAML y
        ``solidum.run*``. Sin datos así, borrar el método."""
        problems = list(super().model_problems(context))
        # TODO: p. ej. un nodo de control que existe y no está prescrito.
        return problems

    # Suelta las factorizaciones que el corrector retiene para reutilizarlas
    # (ADR 0040); obligatorio en todo solver con corrector (lo exige una prueba).
    @releases_corrector
    def solve(self, F_ext_global: np.ndarray, step_callback=None) -> np.ndarray:
        domain = self.assembler.domain
        ndof = domain.total_dofs
        U = np.zeros(ndof)
        # Red de seguridad (ADR 0019) — SÓLO si el solver es ESTÁTICO: un
        # mecanismo rígido no tiene equilibrio y se rechaza aquí con el
        # movimiento libre descrito. En un solver dinámico o modal NO se
        # llama: un modelo libre es legítimo cuando hay masa o capacidad.
        ensure_statically_restrained(self.assembler, type(self).__name__)
        # Antes de la primera factorización (red de seguridad, predictor):
        #   self.corrector.set_load_terms(((F_ext_global, 0.0),), None)
        # Por paso: construir un objeto con el protocolo NewtonProblem
        # (assemble, load_terms, residual, residual_norm, calibration_scales,
        # reference_force, roundoff_force, x_norm, correction, apply,
        # on_converged; ADR 0047: load_terms(x=None) da las cargas
        # ((carga, coeficiente), …) y assemble(x) ensambla exactamente ésas con
        # self.assembler.assemble_loaded_system(U, self.load_terms(x)), cuyo
        # estado es (K, F_int, forces): el residuo usa forces, la carga
        # evaluada en U, nunca la definición como arreglo; y
        # revise(x) -> self.assembler.revise_all_steps(U): revisión del paso
        # convergido, ADR 0041; sin ella el ensamblador rechaza el commit si
        # hay elementos que la piden). Si el solver es estático con rigidez
        # actualizada, el monitor de estabilidad (ADR 0045) pide además
        # reduced_tangent(x, state), load_factor_of(x), displacements_of(x)
        # y, con λ incógnita, PATH_FOLLOWING = True y path_direction (copiar
        # de _IncrementalProblem / ArcProblem); on_converged devuelve False si
        # no confirma el paso. Constructor con small_strain_limit. Y
        #   res = self.corrector.run(problem, U, check_initial=False)
        #   if not res.converged: raise res.divergence_error(last_load_factor=...)
        #   U = res.x
        # Ver solidum/math/solvers/nonlinear.py (_IncrementalProblem) como
        # caso minimo; el corrector calibra el criterio (ADR 0007) con
        # calibration_scales -> default_calibration_scales(F_ext, F_int, K,
        # self.assembler), y su piso de redondeo con roundoff_force ->
        # roundoff_scale((K, U), T=T) de solidum.math.convergence: un par
        # (operador, vector) por termino del residuo, (C, u_dot) y
        # (M, u_ddot) ademas si es dinamico (enmienda del ADR 0007). El
        # corrector rechaza al entrar en run un problema incompleto.
        # TODO: implementar el control de paso
        raise NotImplementedError
```

### test esqueleto — `tests/test_<snake>.py`

Para **material**:
```python
import numpy as np
from solidum.materials.{{snake}} import {{Name}}


def test_{{snake}}_construye_y_responde():
    mat = {{Name}}({{params_minimos}})
    assert mat.STRAIN_DIM in (1, 3, 6)
    strain = 0.0 if mat.STRAIN_DIM == 1 else np.zeros(mat.STRAIN_DIM)
    stress, tangent, new_state = mat.compute_state(strain)
    # TODO: aserción de física esperada en el caso trivial
```

Para **element**:
```python
import numpy as np
from solidum.core.domain import Domain
from solidum.elements.{{familia}}.{{snake}} import {{Name}}  # sin {{familia}} si vive en solidum/elements/
from solidum.materials.elastic import Elastic1D  # ajustar al material correcto


def test_{{snake}}_construye_y_calcula_K():
    d = Domain()
    nodes = [d.add_node(i+1, [float(i), 0.0]) for i in range({{n_nodes}})]
    mat = Elastic1D(E=1.0)  # o el material adecuado a STRAIN_DIM
    el = {{Name}}(1, nodes, mat, {{params_minimos}})
    d.add_element(el)
    d.generate_equation_numbers()

    n_dof = len(el.DOF_NAMES) * len(nodes)
    K, F = el.compute_element_state(np.zeros(n_dof))
    assert K.shape == (n_dof, n_dof)
    assert F.shape == (n_dof,)
```

Para **solver**:
```python
import numpy as np
from solidum.core.domain import Domain
from solidum.math.assembly import Assembler
from solidum.math.solvers.{{snake}} import {{Name}}


def test_{{snake}}_resuelve_caso_trivial():
    # TODO: construir un dominio mínimo (1 elemento, condiciones de frontera)
    # y verificar que solve() devuelve un vector de la dimensión correcta.
    pass
```

## Dentro de un módulo de usuario (`--user <modulo>`)

Un módulo de usuario es una formulación no estándar (no cumple el criterio de admisión, sección *Destino*) en su propia carpeta, que el programa principal no importa ni nombra, como los elementos, materiales y macros de usuario de FEAP (ADR 0020). Modelos: `discontinuities` (`solidum/user/discontinuities/`: elemento con estado propio y familia de material propia) y `dissipation_control` (`solidum/user/dissipation_control/`: un solver, variante de arco).

**Rutas**

| | Programa principal | Módulo de usuario `<modulo>` |
|---|---|---|
| Código | `solidum/materials/`, `solidum/elements/<familia>/`, `solidum/math/solvers/` | `solidum/user/<modulo>/<snake>.py` |
| Test | `tests/test_<snake>.py` | `tests/user/<modulo>/test_<pref>_<snake>.py` |
| Spec | `docs/specs/<Name>.md` | `docs/user/<modulo>/specs/<Name>.md` |
| Catálogo | `docs/catalogo_<elementos\|materiales\|solvers>.md` | sección con H1 exacto «# Módulos de usuario — <modulo>» al final del mismo catálogo (el build del manual de referencia la lleva al apéndice del módulo; sin el nombre del módulo, el build aborta) |

`<pref>` es un prefijo propio del módulo (`disc` en `discontinuities`): los nombres de archivo de test deben ser únicos en toda la suite, porque pytest los importa por nombre de archivo y los tests se importan entre sí por ese nombre.

**Carga explícita, nunca automática.** `import solidum` no carga nada de `solidum/user/`. El modelo que lo necesita lo pide:
- YAML: `user_modules: [<modulo>]` en el primer nivel. Sin esa clave, un tipo de elemento, un tipo de solver o una sección YAML del módulo son un error que sugiere declararla, también si el módulo ya está cargado en la sesión: la lectura sólo ve los módulos que declara el archivo (`Registry.user_module_scope`, ADR 0020).
- Python y tests: `solidum.load_user_module("<modulo>")` (importa recursivamente el módulo para que sus decoradores registren) o importar desde `solidum.user.<modulo>`. Cargarlo en Python no lo pone a disposición de los YAML: una prueba que lee un YAML con tipos del módulo lo declara en `user_modules`.

**Pasos propios del módulo**
1. Si el módulo no existe, crea `solidum/user/<modulo>/__init__.py` (docstring con la formulación, la referencia bibliográfica, el contenido y el uso; reexports con `__all__`), `docs/user/<modulo>/specs/` y `tests/user/<modulo>/`.
2. **Registro.** Los registros del programa principal (`MaterialRegistry`, `InterfaceMaterialRegistry` para leyes tracción–desplazamiento relativo, `ElementRegistry`, `SolverRegistry`) valen tal cual. Si el módulo necesita una **familia propia** (objetos que no caben en ninguna familia del programa principal, como los seguimientos de grieta de `discontinuities`), la declara en `solidum/user/<modulo>/registry.py` como subclase de `solidum.registry.Registry` con sólo atributos públicos: `SPEC_KIND`, `YAML_SECTION` y `YAML_LABEL` (ADR 0020, P1). El almacén `_items` lo crea la base; no declares atributos con guion bajo. El lector YAML recorre su sección sin conocerla, `tools/spec.py` acepta su `kind` y los mensajes de error la nombran por su `YAML_LABEL`. Sus materiales se decoran con ese registro, y su plantilla de spec va en `docs/user/<modulo>/specs/_template_<SPEC_KIND>.md`. Modelo: `solidum/user/discontinuities/registry.py`.
3. **Constantes** del módulo en `solidum/user/<modulo>/constants.py`, no en `solidum/constants.py`.
4. **Del programa principal, sólo su contrato público**: `Element`, `Material` y `Node` (`solidum.core`), `Registry` y los registros (`solidum.registry`), `prepare_step`, `REFERENCE_KWARGS`, la cinemática `compute_kinematics_tri3` / `compute_integrands` (`from solidum.elements.solid_2d import …`), `ArcLengthSolver` y su problema por paso `ArcProblem` para una variante de arco que sólo cambia la restricción (`from solidum.math.solvers import …`; modelo: `solidum/user/dissipation_control/dissipation_arclength.py`), `get_logger` (`solidum.logging`)… Nunca una ruta ni un nombre con guion bajo (`_shared`, `_kind`): `tests/test_user_module_public_imports.py` lo rechaza. **No edites el programa principal para nombrar el módulo.** Si falta una pieza genérica, la IA la decide y la añade al programa principal, justificada por casos reales ajenos al módulo (Reglas.md §1 y §4), y la documenta (en el ADR 0020, o en un ADR nuevo si el cambio es grande). No se le presenta al usuario como decisión. Nunca un caso especial.
5. **Tests.** Empiezan con `solidum.load_user_module("<modulo>")`. Los barridos de contrato del programa principal sólo recorren sus propias clases: el módulo trae el suyo y valida sus specs (modelo: `test_disc_specs.py`). Para los elementos, reutiliza la batería de `tests/test_element_contract_sweep.py` con un arnés propio, `arnes(nombres, fabricas, …)`, puesto delante en la herencia de cada clase `Test*` (modelo: `tests/user/discontinuities/test_disc_contratos.py`). No parchees variables globales de aquel archivo ni uses sus nombres con guion bajo.
6. **Pureza.** `tests/test_main_program_purity.py` aplica tres controles: (1) estructural, por análisis sintáctico: el programa principal no importa el módulo de ninguna forma (absoluta, relativa, perezosa, por cadena ni con `load_user_module` y nombre literal); de `solidum.user` sólo usa el cargador genérico; (2) léxico: no menciona lo que aporta el módulo, con los nombres derivados al cargarlo (lo que añade a los registros, sus familias con su `YAML_SECTION` y `SPEC_KIND`, sus referencias nuevas, su `__all__` y su ruta); (3) en ejecución: `import solidum` no lo carga y toda clase registrada es del programa principal. No hay que dar de alta el módulo. Un nombre característico que la derivación no vea (p. ej. una constante que no reexporta) va, si se quiere, a `NOMBRES_ADICIONALES` de ese archivo.
7. **Sólo añadir, y sólo lo suyo.** Un módulo añade entradas a los registros; nunca reasigna una existente (p. ej. otra clase como `Elastic2D` o un solver con el nombre de uno del programa principal). Y sólo registra clases definidas en él (o en otro módulo de usuario que importa): nunca un alias de una clase del programa principal o de un módulo cargado antes (define una subclase en el módulo) ni una regla de cuadratura (`QuadratureRegistry` no lleva módulo al que atribuirla). El lector atribuye cada entrada a su módulo por el módulo de su clase. Si no, `load_user_module` lanza `ValueError` y deshace la carga entera. Da a sus clases nombres propios.

Test esqueleto en un módulo de usuario (cabecera; el cuerpo, como en las plantillas de arriba):
```python
import numpy as np
import solidum

solidum.load_user_module("{{modulo}}")
from solidum.user.{{modulo}}.{{snake}} import {{Name}}  # noqa: E402
```

## Recordatorios al cerrar

Tras generar y validar el esqueleto, comunica al usuario:
- La clasificación (estándar / módulo de usuario) y su justificación en una línea.
- Lista de archivos creados con paths clickables.
- Que el componente ya está **automáticamente registrado y disponible en YAML** sin tocar otros archivos (en un módulo de usuario, en cuanto el YAML declara `user_modules: [<modulo>]`).
- Dónde está el `TODO: implementar la física`.
- (Opcional) Snippet YAML mínimo de cómo invocar el nuevo tipo desde `examples/*.yaml`.

## Actualizar el catálogo

Una vez implementada la física de la spec y en verde los tests de `acceptance`, **añadir una entrada** al catálogo correspondiente (un componente de módulo de usuario, en su sección «Módulos de usuario — <modulo>»), con la clasificación del criterio de admisión y su justificación (Reglas.md §1):
- material → [docs/catalogo_materiales.md](../../../docs/catalogo_materiales.md)
- element → [docs/catalogo_elementos.md](../../../docs/catalogo_elementos.md)
- solver → [docs/catalogo_solvers.md](../../../docs/catalogo_solvers.md)

Seguir el formato de las entradas existentes (terso: propósito, DOFs/STRAIN_DIM, integración, parámetros, hipótesis/limitaciones, referencia bibliográfica si aplica, link al archivo). Esto cierra el ciclo extensión → documentación y mantiene el catálogo como índice navegable de las primitivas físicas del programa.
