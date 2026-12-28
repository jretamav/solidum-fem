# Archivo de Entrada YAML

La interacción exclusiva con el motor de Solidum FEM se realiza mediante el archivo de entrada `.yaml`. Un archivo válido contiene los bloques siguientes (algunos opcionales según el caso de uso):

- `nodes` *o* `mesh` — geometría.
- `materials` — catálogo de leyes constitutivas instanciadas.
- `interface_materials` — leyes tracción–desplazamiento relativo de una interfaz (leyes cohesivas de grieta, adherencia de barras), sólo si algún elemento o restricción las usa.
- `sections` — secciones de marco (sección por fibras), sólo si algún marco usa `section`; sus fibras referencian materiales de `materials`.
- `elements` — conectividad (omisible si se importa malla Gmsh).
- `boundary_conditions_by_node` / `_by_coord` / `_by_group` — restricciones de Dirichlet.
- `linear_constraints` — restricciones multipunto (MPC) escritas a mano.
- `constraints` — generadores de restricciones (refuerzo embebido, ADR 0032).
- `point_loads_by_node` / `_by_coord` / `_by_group` — cargas de Neumann puntuales.
- `nodal_masses` / `nodal_masses_by_group` / `nodal_masses_by_coord` — masas concentradas en nudos (ADR 0024).
- `gravity`, `body_force`, `tractions` / `tractions_by_group`, `thermal_loads` — cargas distribuidas y térmicas.
- `solver` — tipo de solver y sus parámetros.
- `stages` — análisis por etapas (ADR 0026, 0029 y 0031); con etapas, el `solver` y las cargas van dentro de cada etapa y no en el nivel raíz.
- `output` — frecuencia y formato de exportación de resultados.
- `user_modules` — módulos de usuario que el modelo necesita (sólo si usa una formulación no estándar). Un módulo puede añadir su propia sección (`crack_trackers` del módulo `discontinuities`).

Una sección de primer nivel que el lector no conoce es un error, no se ignora: una errata en el nombre de un bloque detiene la lectura en vez de dejar el modelo sin ese bloque. Tampoco se admite una clave escrita dos veces en el mismo bloque (dos `materials:` en el archivo, `E` dos veces en un material): el YAML tomaría sólo una de las dos sin avisar; el error da la línea de las dos.

## Geometría: `nodes` y `elements`

Para modelos pequeños o estructuras reticulares (armaduras, marcos, cables), la geometría se escribe directamente en el YAML:

```yaml
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [2.0, 0.0]}
  - {id: 3, coords: [4.0, 0.0]}

elements:
  - id: 1
    type: Frame2DEuler
    material: 1
    nodes: [1, 2]
    A: 0.01
    I: 8.33e-6
```

Cada nodo tiene tantas coordenadas como la dimensión de sus elementos: dos en un modelo 2D y tres en uno 3D (`Truss3D`, `Cable3DCorot`, `Frame3D`, los sólidos 3D). Otra cantidad es un error al leer, con el elemento y el nodo: en 2D no se admite una tercera coordenada, ni siquiera nula, y en 3D no se completan dos con z = 0.

## Importación de Malla Gmsh: `mesh`

Para problemas continuos 2D o 3D, se sustituye el bloque `nodes`/`elements` por una referencia al archivo `.msh`:

```yaml
mesh: "geometria_placa.msh"
mesh_material: 1
mesh_thickness: 0.1
mesh_quadrature: "2x2"
```

| Parámetro | Descripción |
|---|---|
| `mesh` | Ruta al archivo `.msh` de Gmsh, relativa al YAML. |
| `mesh_material` | ID del material por defecto que se asocia a toda la malla. |
| `mesh_thickness` | Espesor por defecto (estado plano 2D). |
| `mesh_quadrature` | Opcional. Regla de Gauss de toda la malla, p. ej. `"2x2"` o `"1x1"` (reducida; produce *hourglassing*) para `Quad4`. Sin ella, cada elemento usa su regla por omisión (`Quad4` 2x2, `Quad8`/`Quad9` 3x3, `Tri6` `tri_3`, los sólidos 3D la suya). La masa consistente y la capacidad térmica se integran siempre con la regla completa, con independencia de la de `K`. Los elementos sin cuadratura (`Tri3`) la ignoran. |
| `mesh_element` | Opcional. Tipo de elemento de toda la malla, p. ej. `Quad4Thermal` para un modelo térmico. Sin él, cada celda gmsh da el elemento estándar (tabla siguiente). El número de nodos del elemento debe coincidir con el de la celda. |
| `mesh_kinematics` | Opcional. `small_strain` (por omisión) o `total_lagrangian`: cambia cada sólido de la malla por su versión de desplazamientos grandes (`Quad4` → `Quad4TL`, `Hex20` → `Hex20TL`...; capítulo de elementos), también el elemento por omisión de cada celda. Los elementos que ya son de desplazamientos grandes (corrotacionales) y los térmicos no cambian. Una barra o un marco de desplazamientos pequeños sin esa versión es error: el mensaje propone su corrotacional (`Truss2D` → `Truss2DCorot`, `Truss3D` → `Truss3DCorot`, `Frame2DEuler` → `Frame2DEulerCorot`) o `kinematics: small_strain` en su grupo para dejarlo en desplazamientos pequeños. En un grupo de `mesh_physical_groups`, `kinematics`. |

Celdas de Gmsh que se importan y elemento por omisión:

| Celda | Elemento | Celda | Elemento |
|---|---|---|---|
| `triangle` | `Tri3` | `tetra` | `Tet4` |
| `triangle6` | `Tri6` | `tetra10` | `Tet10` |
| `quad` | `Quad4` | `hexahedron` | `Hex8` |
| `quad8` | `Quad8` | `hexahedron20` | `Hex20` |
| `quad9` | `Quad9` | `hexahedron27` | `Hex27` |

Las celdas de la dimensión de la malla (superficies en 2D, volúmenes en 3D) son los elementos. Los nodos tienen las coordenadas de la dimensión de esos elementos: tres si son 3D (también los marcos 3D de una malla de líneas) y dos si son 2D, en cuyo caso la malla debe estar en el plano xy (un nodo con z distinta de cero, más allá del redondeo, es un error, también si toda la malla está en un plano z = constante: hay que trasladarla a z = 0; una malla de elementos 2D y 3D a la vez, también). Las de dimensión menor (líneas en 2D, caras en 3D) son contorno: sirven para las cargas y condiciones por grupo físico. Para obtener elementos de orden 2 en Gmsh se usa `Mesh.ElementOrder = 2` (con `Mesh.SecondOrderIncomplete = 1`, cuadriláteros de 8 nodos). Solidum lleva los nodos de cada celda al orden de su elemento y, si una celda viene en sentido horario (2D) o invertida (3D), la reorienta.

`mesh_material` se busca en la familia de material del elemento: en `materials` para los mecánicos, en `thermal_materials` para los térmicos.

### Mallar desde la geometría: `mesh.geometry`

En lugar del `.msh`, el YAML puede declarar la geometría de Gmsh (`.geo`) y las opciones de la malla; Solidum llama a Gmsh, escribe el `.msh` junto al YAML y lo lee:

```yaml
mesh:
  geometry: viga.geo        # archivo de geometría de Gmsh, relativo al YAML
  parameters: {h: 2.5}      # valores de los parámetros del .geo
  order: 2                  # 1 (por omisión) o 2
  element_shape: quad       # tri (por omisión) o quad
  serendipity: true         # con order 2: Quad8/Hex20 (true, por omisión) o Quad9/Hex27
  output: viga_h2.5.msh     # opcional; por omisión, el nombre del .geo con .msh
```

`mesh: viga.geo` (sólo la ruta) malla con los valores por omisión. Cada parámetro se declara en el `.geo` con su valor por omisión, `DefineConstant[ h = 10 ];`, y se usa como cualquier variable de Gmsh (`Point(1) = {0, 0, 0, h};`). Un parámetro del YAML que no aparece en el `.geo` es un error. Un estudio de malla consiste en repetir el análisis cambiando `parameters`, y el paso a elementos cuadráticos, en `order: 2`. Los hexaedros 3D los define el propio `.geo` (mallas transfinitas con `Recombine`). Requiere Gmsh (`pip install gmsh`); sin él, se genera el `.msh` aparte y se declara con `mesh: archivo.msh`. Solidum no lee la configuración personal de Gmsh (`gmshrc`, `gmsh-options`, la que guarda su interfaz gráfica): la malla depende sólo del `.geo` y del YAML.

### Mapeo Avanzado: `mesh_physical_groups`

Si la geometría tiene zonas con materiales, espesores o elementos distintos definidos como *Physical Groups* en Gmsh, se mapean explícitamente:

```yaml
mesh_physical_groups:
  "Zona_Hormigon":
    material: 1
    thickness: 0.20
    quadrature: "2x2"
  "Zona_Acero":
    material: 2
    thickness: 0.05
```

Un grupo también puede elegir su propio `element`, con cualquier parámetro que acepte ese elemento. Sin `element`, un grupo sólo admite `material`, `thickness` y `quadrature`: cualquier otra clave es un error, no se ignora.

Un grupo de **líneas** (o de caras en 3D) con `element` escrito en el propio grupo se convierte en elementos que comparten los nodos del sólido; así entran, por ejemplo, barras de refuerzo incrustadas en la malla (en Gmsh, la línea se incrusta en la superficie con `Line{...} In Surface{...}`):

```yaml
mesh_physical_groups:
  "Barra":
    element: Truss2D
    material: 2
    A: 2.0e-4
```

El `element` heredado de `mesh_element` no convierte el contorno en elementos.

Una receta de un grupo que la malla no tiene es un error, aunque esté vacía (`"Zona_Acero":` sin nada): el mensaje lista los grupos de la malla. Así una errata en el nombre no deja la zona con la receta por omisión. También lo es la receta de un grupo que existe pero no tiene celdas: en Gmsh, una superficie (o un volumen) en dos grupos físicos queda sólo en uno de ellos al leer la malla; dé a cada entidad un solo grupo físico. Con `nodes` y `elements` en el archivo no hay grupos físicos: `mesh_physical_groups` es un error y la receta de cada elemento va en `elements`.

### Malla estructurada por bloques: `mesh.structured`

Para geometrías de bloques rectos (vigas, paneles, probetas con entalla), Solidum genera la malla sin Gmsh. Cada eje se describe por tramos consecutivos, cada uno con su longitud `length`, su número de celdas `n` y, opcionalmente, una gradación `ratio`: el último elemento del tramo mide `ratio` veces el primero (progresión geométrica; `ratio < 1` afina hacia el final del tramo, `ratio > 1` hacia el principio). La viga de tres puntos con una ranura central de 2 mm × 100 mm, afinada hacia el centro:

```yaml
mesh_element: Quad4
mesh:
  structured:
    x: [{length: 950, n: 19, ratio: 0.1}, {length: 49, n: 20},
        {length: 2, n: 2}, {length: 49, n: 20}, {length: 950, n: 19, ratio: 10}]
    y: [{length: 100, n: 40}, {length: 100, n: 20, ratio: 4}]
    exclude: "x > 999 and x < 1001 and y < 100"
    groups:
      ApoyoIzq: "near(x, 0) and near(y, 0)"
      ApoyoDer: "near(x, 2000) and near(y, 0)"
      Carga: "near(x, 1000) and near(y, 200)"
```

Los tramos se eligen para que haya una línea de la malla en cada borde de la ranura, en su punta y en el punto de carga. Las claves de un bloque:

| Clave | Descripción |
|---|---|
| `x`, `y`, `z` | Tramos de cada eje: `{length, n[, ratio]}` o una lista de ellos. Tantos ejes como dimensiones tenga el elemento (1, 2 ó 3). |
| `origin` | Coordenadas del primer vértice; por omisión, el origen. |
| `exclude` | Condición sobre el centro de cada celda: si se cumple, la celda no se malla (entallas, ranuras, huecos). |
| `diagonal` | Sólo triángulos: `right` (por omisión, de abajo a la izquierda a arriba a la derecha), `left`, `alternate` (una y otra en tablero de ajedrez) o `crossed` (cuatro triángulos por celda alrededor de su centro). |
| `mapping` | Transformación del bloque: una expresión de las coordenadas del bloque por coordenada (`x` en un bloque de líneas; `x`, `y` en uno 2D; `x`, `y`, `z` en uno 3D: un eje que el bloque no tiene es un error), p. ej. `["(1 + x)*cos(pi/2*y)", "(1 + x)*sin(pi/2*y)"]` para un cuarto de corona. Tantas expresiones como la dimensión del elemento (dos en 2D, tres en 3D, también para un bloque de líneas de barras o marcos 3D); otra cantidad es un error. Sin `mapping`, un bloque de líneas de un elemento 3D queda sobre el eje x. |
| `name` | Nombre del bloque, para sus grupos de lado. |
| `element`, `material`, `thickness`, `quadrature`, ... | Receta del elemento, como en `mesh_physical_groups`; por omisión, `mesh_element`, `mesh_material`, `mesh_thickness` y `mesh_quadrature`. |

Con varios bloques, se listan en `blocks`, y `groups` y `merge_tol` van al nivel de `structured`. Los nodos de dos bloques que coinciden (a menos de `merge_tol`, por omisión 10⁻⁶ veces la celda más pequeña) se funden; para que la malla sea conforme, los bloques deben tener los mismos tramos en su lado común:

```yaml
mesh:
  structured:
    blocks:
      - {name: alma, element: Quad8, material: 1, x: {length: 1.0, n: 10},
         y: {length: 0.4, n: 8}}
      - {name: ala, element: Quad8, material: 2, origin: [0.0, 0.4],
         x: {length: 1.0, n: 10}, y: {length: 0.1, n: 2}}
```

**Grupos.** La malla trae los mismos grupos que una de Gmsh, así que sirven para `boundary_conditions_by_group`, `point_loads_by_group`, `tractions_by_group` y la historia de la salida:

- los lados de cada bloque: `xmin`, `xmax`, `ymin`, `ymax` (`zmin`, `zmax` en 3D) con un solo bloque sin nombre, `alma.xmin`... con nombre, `block1.xmin`... si hay varios bloques sin nombre;
- los de `groups`: los nodos cuya posición cumple la condición y los bordes (caras en 3D) del contorno con todos sus nodos en el grupo; con ellos se aplica, p. ej., una presión sobre parte de un lado.

Las condiciones de `exclude` y `groups` son expresiones como las de las cargas (sección *Valores variables*) más las comparaciones `<`, `<=`, `>`, `>=` y `and`, `or`, `not`. La igualdad exacta entre reales no se admite: `near(a, b)` es verdadera si `|a − b|` no pasa de 10⁻⁶ veces la diagonal de la caja que envuelve la malla, y `near(a, b, tol)` usa la tolerancia dada. Un grupo sin nodos es un error. Una condición se evalúa con las coordenadas que tiene el punto: en un modelo 2D no hay `z`, y una condición que la usa es un error.

### Calidad de la malla

Al leer una malla de Gmsh o generar una por bloques, el registro resume su calidad y avisa de los elementos fuera de los límites habituales (los de aviso de ANSYS):

| Medida | Qué es | Aviso |
|---|---|---|
| Razón de jacobianos | `det J` máximo entre mínimo en los nodos del elemento: 1 en un paralelogramo o un paralelepípedo, crece con la distorsión y con los nodos intermedios fuera del centro de sus bordes | > 30 |
| Razón de aspecto | Arista más larga entre la más corta | > 20 |
| Ángulos (2D) | Ángulos de los vértices | > 165° en triángulos, > 155° en cuadriláteros |
| `det J ≤ 0` sólo en algún nodo | `det J` nulo o negativo en un nodo pero positivo en los puntos de integración, como en los elementos de cuarto de punto de la punta de una grieta | siempre |

Es un diagnóstico: no detiene el análisis. Un elemento **invertido o degenerado** (`det J ≤ 0` en un punto de integración) no llega aquí: se rechaza al leer el modelo (sección *Datos inválidos*). Desde Python, `solidum.mesh.mesh_quality(dominio)` devuelve las medidas por elemento.

## Materiales

Cada material se declara con un `id` único y un `type` registrado en el catálogo:

```yaml
materials:
  - id: 1
    type: Elastic1D
    E: 200.0e9
    density: 7850.0
  - id: 2
    type: VonMises2D
    E: 210.0e9
    nu: 0.3
    sigma_y: 250.0e6
    H: 2.0e9
    hypothesis: plane_strain
    density: 7850.0
```

Los parámetros aceptados dependen del material; consulte el capítulo *Catálogo de Modelos Constitutivos* para el catálogo completo.

Las leyes de una **interfaz** (tracción frente a desplazamiento relativo: la ley cohesiva de una grieta, la adherencia de una barra) no van en `materials` sino en su propia sección, `interface_materials`, con la misma forma (`id`, `type` y parámetros); los elementos y restricciones que las usan las citan por `id`.

## Secciones de marco: `sections`

Una **sección de marco** es la ley constitutiva de un marco a nivel de sección transversal: recibe la deformación axial y las curvaturas del eje en cada punto de Gauss y devuelve las fuerzas internas de la sección ($N$, $M_z$ en 2D; $N$, $M_y$, $M_z$ en 3D). Hoy existe un tipo, `FiberSection` (ADR 0021): la sección se discretiza en **fibras**, cada una con su propio material 1D y su propia historia, de modo que la fluencia o el daño avanzan fibra a fibra. Es la forma de modelar **plasticidad o daño en un marco**: con `material` + `A`, `I`, los marcos sólo admiten un material elástico lineal.

Una sección se declara una vez en el bloque `sections` y la comparten los marcos que la citan con `section: <id>` (`Frame2DEuler`, `Frame2DEulerCorot` y `Frame3D`; ver el capítulo *Catálogo de Elementos Finitos*). Las fibras se generan con **parches** y **fibras sueltas**:

[TABLA: Primitivas de una FiberSection.]
| Primitiva | Claves | Fibras que genera |
|---|---|---|
| `shape: rectangle` | `material`, `y: [y_min, y_max]`, `z: [z_min, z_max]`, `ny`, `nz` | Rejilla de `ny × nz` celdas iguales, una fibra en el centro de cada celda con el área de la celda. |
| `shape: circle` | `material`, `r_outer`, `r_inner` (default `0.0`, maciza), `center: [y, z]` (default `[0.0, 0.0]`), `n_rad`, `n_circ` | Corona dividida en `n_rad` anillos y `n_circ` sectores; una fibra en el centroide de cada sector, con su área exacta. Ángulos desde `+y` hacia `+z`; el primer sector empieza en 0. |
| `shape: layer` | `material`, `start: [y, z]`, `end: [y, z]`, `n`, `area`, `displaces` (opcional) | `n` barras de área `area` equiespaciadas de `start` a `end`, extremos incluidos (`n: 1`: una barra en `start`). |
| fibra suelta (en `fibers`) | `y`, `z`, `area`, `material`, `displaces` (opcional) | Una fibra. |

Además, `GJ` (opcional): rigidez torsional elástica $G J$ de la sección, **obligatoria si la usa un `Frame3D`**. La torsión es elástica y no interactúa con la flexión ni se degrada cuando las fibras fluyen.

**Coordenadas y signos.** `y`, `z` son coordenadas en los **ejes locales del elemento**, medidas desde el **eje del elemento** (la línea que une sus nodos), no desde el centroide: una sección excéntrica acopla axial y flexión. En 2D, $y$ es la dirección transversal del plano ($z$ sólo da el ancho); en 3D los ejes locales los fija `ref_vector`. $M_z > 0$ tracciona las fibras con $y < 0$ y $M_y > 0$ las fibras con $z > 0$. Materiales de fibra admitidos: cualquiera de `STRAIN_DIM = 1` (`Elastic1D`, `Elastoplastic1D`, `IsotropicDamage1D`…); una misma sección puede mezclarlos (concreto y acero).

**Ejemplo 2D mínimo** — voladizo de acero elastoplástico, sección rectangular de 0.3 m × 0.5 m en 20 capas, llevado más allá de la primera fluencia ($M(0) = 3.9$ MN·m entre $M_y = 3.125$ MN·m y $M_p = 4.6875$ MN·m):

```yaml
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
  - {id: 4, coords: [3.0, 0.0]}

materials:
  - {id: 1, type: Elastoplastic1D, E: 2.0e11, sigma_y: 2.5e8, H: 2.0e9, density: 7850.0}

sections:
  - id: 1
    type: FiberSection
    patches:
      - {shape: rectangle, material: 1, y: [-0.25, 0.25], z: [-0.15, 0.15], ny: 20, nz: 1}

elements:
  - {id: 1, type: Frame2DEuler, nodes: [1, 2], section: 1}
  - {id: 2, type: Frame2DEuler, nodes: [2, 3], section: 1}
  - {id: 3, type: Frame2DEuler, nodes: [3, 4], section: 1, n_ip: 4}

boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}

point_loads_by_node:
  - {node_id: 4, uy: -1.3e6}

solver:
  type: NonlinearSolver
  num_steps: 10
```

Con `nz: 1` el parche es una pila de capas: basta para la flexión en el plano. `n_ip` (puntos de Gauss a lo largo del elemento) vale 3 si no se declara.

**Ejemplo 3D con `GJ`** — voladizo de un tubo de acero (radios 0.15 m y 0.13 m) con carga transversal en $z$ y un momento torsor en la punta; `ref_vector: [0, 1, 0]` hace coincidir los ejes locales con los globales:

```yaml
nodes:
  - {id: 1, coords: [0.0, 0.0, 0.0]}
  - {id: 2, coords: [1.5, 0.0, 0.0]}
  - {id: 3, coords: [3.0, 0.0, 0.0]}

materials:
  - {id: 1, type: Elastoplastic1D, E: 2.0e11, sigma_y: 2.5e8, H: 2.0e9}

sections:
  - id: 1
    type: FiberSection
    GJ: 2.67e7                  # obligatoria con Frame3D
    patches:
      - {shape: circle, material: 1, r_outer: 0.15, r_inner: 0.13, n_rad: 2, n_circ: 32}

elements:
  - {id: 1, type: Frame3D, nodes: [1, 2], section: 1, ref_vector: [0.0, 1.0, 0.0]}
  - {id: 2, type: Frame3D, nodes: [2, 3], section: 1, ref_vector: [0.0, 1.0, 0.0]}

boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, uz: 0.0, rx: 0.0, ry: 0.0, rz: 0.0}

point_loads_by_node:
  - {node_id: 3, uz: -1.0e5, rx: 1.0e4}

solver:
  type: NonlinearSolver
  num_steps: 10
```

En el empotramiento resultan $M_y = +P L = 3.0\times 10^5$ N·m (tracción en las fibras con $z > 0$, por encima del momento de primera fluencia del tubo, $2.89\times 10^5$ N·m) y $T = 10^4$ N·m.

**Concreto armado: barras que desplazan el concreto.** Una sección de concreto armado combina un parche de concreto y capas de barras de acero dentro de él. Las fibras del parche cubren toda la sección, también el sitio que ocupan las barras, así que, si no se indica otra cosa, en la posición de cada barra el área cuenta dos veces: la fuerza axial de la barra es $(\sigma_s + \sigma_c)\,A_b$ en lugar de $\sigma_s A_b$, y lo mismo la rigidez, la masa y el peso propio. Es la práctica de OpenSees y el comportamiento por defecto. El error suele ser pequeño (cuantía de acero del 1 al 3 %), pero es sistemático. Para descontarlo, cada capa de barras o fibra suelta declara con `displaces` el material que desplaza, el del parche que la contiene:

```yaml
materials:
  - {id: 1, type: IsotropicDamage1D, E: 3.0e10, kappa_0: 1.0e-4, alpha: 0.99, density: 2400.0}   # concreto
  - {id: 2, type: Elastoplastic1D, E: 2.0e11, sigma_y: 4.2e8, H: 2.0e9, density: 7850.0}        # acero

sections:
  - id: 2
    type: FiberSection
    patches:
      - {shape: rectangle, material: 1, y: [-0.25, 0.25], z: [-0.15, 0.15], ny: 40, nz: 1}
      - {shape: layer, material: 2, start: [-0.21, -0.11], end: [-0.21, 0.11], n: 3, area: 5.1e-4, displaces: 1}
      - {shape: layer, material: 2, start: [0.21, -0.11], end: [0.21, 0.11], n: 2, area: 3.1e-4, displaces: 1}
```

En la posición de cada barra con `displaces`, la sección añade una **fibra de compensación** de área $-A_b$ con el material desplazado. Esta fibra se evalúa con la ley de ese material y con su propia historia (daño, fluencia), así que el concreto queda con su área neta $A_c - \sum A_b$ en las fuerzas internas, en la rigidez, en la masa y en el área bruta, también en régimen inelástico. `displaces` es opcional en cada primitiva (sólo `layer` y las fibras sueltas lo admiten) y es un id de `materials`: el del material de alguna fibra declarada de la sección, distinto del de la propia barra. Sin `displaces`, las barras se suman al concreto.

**Validación al leer el archivo.** Son errores, con el contexto de la entrada (p. ej. `sections[0] (id=7), patches[0].material: referencia a material inexistente (9)`): una clave desconocida en un parche, una `shape` inexistente, un material de fibra inexistente o de dimensión distinta de 1, y una sección sin fibras. También lo son un `displaces` que nombre un material inexistente, de dimensión distinta de 1, igual al de la barra o que no sea el de ninguna fibra de la sección, y un `displaces: true`: no es una bandera sino el id del material desplazado. Un marco que declara a la vez `section` y `material` (o `A`, `I`…) también es un error.

**Masa y peso propio.** Salen de las fibras: $\rho A = \sum \rho_i A_i$ y los momentos de inercia másicos $\sum \rho_i y_i^2 A_i$, $\sum \rho_i z_i^2 A_i$, con las fibras de compensación incluidas (con `displaces`, $\rho A = \rho_c (A_c - \sum A_b) + \rho_s \sum A_b$). Los marcos Euler-Bernoulli desprecian la inercia rotatoria de flexión, así que su masa sólo usa $\rho A$; los momentos de inercia másicos entran únicamente en la inercia torsional de `Frame3D` ($\sum \rho_i (y_i^2 + z_i^2) A_i$). Cada material de fibra necesita `density` si el análisis usa `gravity` o la matriz de masa.

```callout Advertencia
**Límites de la sección por fibras.** (1) La curvatura es lineal dentro del elemento: una rótula plástica se reparte sobre el elemento y la carga de colapso **converge por arriba** al refinar (en una viga biempotrada, +35 % con 4 elementos en el vano y +3.5 % con 32). Use varios elementos por miembro cerca de las rótulas. (2) Con fibras en **ablandamiento** (`IsotropicDamage1D`) el daño se localiza en uno o dos puntos de Gauss y la respuesta posterior al pico depende de la malla y de `n_ip`: no hay regularización. (3) Sin deformación por cortante: `Frame2DTimoshenko` no admite sección todavía.
```

## Módulos de usuario: `user_modules`

El **programa principal** de Solidum contiene los elementos, materiales y solvers de elementos finitos estándar. Las formulaciones no estándar viven aparte, en **módulos de usuario** (`solidum/user/<nombre>/`), a la manera de los elementos, materiales y macros de usuario de FEAP (ADR 0020). Un módulo de usuario puede aportar tipos de elemento, materiales, solvers y secciones de primer nivel propias, pero el programa principal no lo carga por sí solo: el modelo que lo necesita lo declara.

```yaml
user_modules: [discontinuities]
```

Los módulos declarados se cargan al principio de la lectura, antes de validar el resto del archivo, de modo que sus tipos y secciones se validan como los del programa principal. La carga es explícita a propósito: el archivo dice qué formulación necesita, y el mismo modelo no funciona en una sesión y falla en otra según lo que se haya importado antes. Si el YAML usa un tipo o una sección de un módulo sin declararlo, el error lo dice y lista los módulos disponibles; un nombre de módulo inexistente también es un error. El error es el mismo aunque el módulo ya esté cargado en la sesión de Python (por otro modelo o por `solidum.load_user_module`): la lectura sólo ve los módulos que declara el archivo.

Hoy existen dos módulos de usuario:

- `discontinuities`: el elemento con discontinuidad embebida `CST_Embedded2D` y sus seguimientos de grieta, con la sección `crack_trackers` (capítulo *Catálogo de Elementos Finitos*). Su ley cohesiva es un material de interfaz del programa principal, en `interface_materials`.
- `dissipation_control`: el solver de arco por disipación de energía `DissipationArcLengthSolver` (capítulo *Esquemas de Solución*).

Un modelo puede declarar varios: `user_modules: [discontinuities, dissipation_control]`.

## Interfaces entre sólidos: `interfaces`

El bloque `interfaces` crea **elementos de interfaz de espesor nulo** entre dos superficies de la malla (ADR 0043; elementos en el capítulo *Catálogo de Elementos Finitos*): el contacto entre dos cuerpos con una ley `ContactPenalty`, o una grieta con trayectoria conocida con una ley cohesiva. Cada elemento une los nodos de una cara del lado A con los de su par en el lado B y entrega a la ley de `interface_materials` el desplazamiento relativo en ejes locales: normal primero, tangencial después. Hay dos maneras de crearlos:

```yaml
interface_materials:
  - {id: 1, type: ContactPenalty, K_n: 3.0e12, mu: 0.4, K_t: 3.0e12}
  - {id: 2, type: CohesiveDamageMixedMode, sigma_t0: 3.0e6, G_f: 100.0,
     K_e: 1.0e15, beta: 1.5, softening: bilinear}
interfaces:
  # Contacto entre dos cuerpos: dos grupos de contorno, coincidentes o separados.
  - {name: apoyo, pair: [Bloque_cara_inf, Base_cara_sup], material: 1}
  # Grieta con trayectoria conocida: un grupo interior; Solidum duplica sus nodos.
  - {name: grieta, split: Linea_grieta, material: 2, integration: gauss}
```

- `pair: [a, b]`: dos grupos físicos del contorno de dos cuerpos, frente a frente. Pueden coincidir (nodos en la misma posición) o estar separados (holgura inicial, sólo con `ContactPenalty`). Cada nodo de `b` debe estar sobre la normal de la cara de `a` de su nodo par, a 10⁻⁶·h, y el emparejamiento debe ser uno a uno. La normal $\mathbf n$ apunta de `a` hacia `b`. Con caras separadas, `a` debe ser la plana o la más regular (en un cilindro sobre un plano, el plano): si `a` fuera la cara curva facetada, el par no quedaría sobre su normal y Solidum lo rechaza.
- `split: grupo` (o una lista de grupos): una curva (2D) o superficie (3D) **interior** de la malla. Solidum duplica sus nodos y pone un elemento en cada lado del grupo. La punta de una grieta que termina dentro del sólido no se duplica, y en la unión de varias ramas cada rama recibe su copia; las grietas que se cruzan se declaran juntas en una lista. Como lado A se toma el sólido cuya normal exterior tiene positiva su componente mayor; el salto y la tracción locales son los mismos con cualquier elección. En Gmsh, la curva debe estar incrustada en la superficie (`Curve{…} In Surface{…}`).
- `name` (obligatorio): nombre de la interfaz. Crea los grupos de nodos `<name>_a` y `<name>_b` (los dos lados) y sirve para elegir sus elementos en la historia y en las energías por zona.
- `material`: id de una ley **de superficie** de `interface_materials`.
- `integration`: `nodal` (por omisión) o `gauss`. La nodal pone los puntos en los nodos: cada punto ve un solo par (contacto nodo a nodo) y la tracción no oscila con rigideces grandes. Sus pesos son el área tributaria de cada nodo, $\int N_i\,J$; en un lado curvo de 3 nodos, $e\,w_i\,J(\xi_i)$ con $w = (1/3, 1/3, 4/3)$; en una cara de 4 nodos alabeada, la normal y el área del nodo son las de su vector de área tributaria $\int N_i\,\mathbf n\,J$, de modo que el alabeo no desvía una presión uniforme (si la superficie además se curva, queda un residuo pequeño que baja con el cuadrado del tamaño de los elementos). La de Gauss integra exactamente la rigidez elástica, pero con una penalización grande la tracción oscila entre puntos.

- `element` (opcional): el elemento de interfaz, por su nombre. Sólo hace falta para uno de un módulo de usuario o si hay varios para el mismo tipo de cara; por omisión, Solidum elige el del programa principal.

El tipo de elemento sale de la malla: en 2D, `Interface2D4` en lados de 2 nodos y `Interface2D6` en lados de 3 nodos (sólidos `Quad8`, `Quad9`, `Tri6`); en 3D, `Interface3D6` en caras triangulares y `Interface3D8` en cuadriláteras. Las caras cuadráticas 3D no tienen elemento de interfaz todavía. En 2D el espesor es el de los sólidos vecinos, que deben tener el mismo a los dos lados.

**Holgura inicial.** El elemento mide en cada punto la holgura $g_0 = \mathbf n\cdot(\mathbf x_B - \mathbf x_A)$ sobre la geometría. Por debajo de 10⁻⁶·h se toma como 0; una interpenetración mayor es un error. Una holgura distinta de cero sólo se admite con `ContactPenalty`.

**Cargas, apoyos y referencias a nodos duplicados.** El bloque se aplica justo después de la malla y antes de `constraints`, de modo que un refuerzo embebido ata sus restricciones a los nodos ya separados. Tras `split`:

- un apoyo por grupo o por coordenada toma todas las copias de un nodo;
- un apoyo, una carga, una masa, una restricción multipunto o una columna de la historia **por id** de un nodo duplicado es un error que nombra las copias;
- una carga o una masa por grupo o por coordenada que tomaría dos copias del mismo nodo también es un error (cada copia la recibiría entera);
- una presión sobre el grupo de la grieta actúa sobre los dos labios.

Una barra o un marco que toca un nodo que se duplicaría es un error, y también lo es `split` con elementos térmicos sobre los mismos nodos (el contacto térmico no está implementado). Los elementos de interfaz no se declaran como `element:` de un grupo de la malla: sólo los crea este bloque.

**Análisis.** Con `ContactPenalty`, sólo los análisis no lineales (capítulo *Catálogo de Materiales*); con las cohesivas, cualquiera. Una interfaz abierta no aporta rigidez: un cuerpo sostenido sólo por contactos abiertos es un mecanismo.

Con la API de Python: `solidum.mesh.pair_interfaces(domain, a, b, ley, name=..., integration=...)` y `solidum.mesh.split_interfaces(domain, grupo, ley, ...)`, que devuelven los elementos y las copias creadas (`InterfaceInsertion`). Lo creado con el YAML queda en `model.parser.applied_interfaces`.

## Condiciones de Frontera

Solidum FEM ofrece tres mecanismos para imponer restricciones cinemáticas (Dirichlet), elegibles según la facilidad operativa:

### Por nodo: `boundary_conditions_by_node`

```yaml
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
  - {node_id: 4, ux: 0.0, uy: 0.0}
```

### Por coordenada: `boundary_conditions_by_coord`

Escanea todos los nodos y aplica la restricción a aquellos cuya coordenada coincide (dentro de `tol`):

```yaml
boundary_conditions_by_coord:
  x_min: {ux: 0.0, uy: 0.0, tol: 1.0e-5}      # empotrar lado izquierdo
  rodillos: {coord: 'y', val: 10.0, uy: 0.0, tol: 1.0e-4}
```

Las claves predefinidas `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max` usan los extremos detectados automáticamente del dominio; `coord` admite `'x'`, `'y'` o `'z'`. Los selectores funcionan igual con nodos 2D y 3D, pero en un modelo 2D no hay eje z: `z_min`, `z_max` y `coord: z` son un error al leer. Un selector que no casa con **ningún** nodo es un error del archivo (no se ignora en silencio): sale al leer, con los demás errores, y `python -m solidum` termina con el código 2. La forma de diccionario admite como clave un extremo (`x_min: {...}`, que es `loc`) o cualquier otro nombre, con `coord` y `val` dentro (`rodillos: {coord: y, val: 10.0, ...}`); una entrada no puede llevar a la vez `loc` y el par `coord`/`val`.

### Por grupo físico: `boundary_conditions_by_group`

Aplica restricciones a todos los nodos de un *Physical Group* de Gmsh (un grupo sin nodos es un error, como un selector por coordenada que no selecciona ninguno):

```yaml
boundary_conditions_by_group:
  "Borde_Empotrado": {ux: 0.0, uy: 0.0}
```

**Un grado de libertad, un valor.** Los tres bloques pueden seleccionar el mismo nodo: el mismo valor dos veces vale (una esquina de dos bordes empotrados), pero dos valores distintos para el mismo grado de libertad son un error, con el nodo y los dos lugares; antes se tomaba uno en silencio. En la esquina que comparten dos selecciones (por coordenada o por grupo) con valores distintos, como dos bordes con temperaturas distintas, una entrada por nodo decide el valor, y el registro dice cuál quedó (`[INFO] Apoyo decidido por nodo: …`):

```yaml
boundary_conditions_by_group:
  - {group_name: izq, T: 100.0}
boundary_conditions_by_coord:
  abajo: {coord: y, val: 0.0, T: 50.0, tol: 1.0e-6}
boundary_conditions_by_node:
  - {node_id: 1, T: 100.0}        # la esquina (0, 0)
```

Una entrada por nodo no decide contra una sola selección: un empotramiento por grupo y otro valor del mismo grado de libertad en un nodo del grupo siguen siendo un error. La regla vale dentro de un análisis (el nivel raíz o una misma etapa); una etapa sí cambia el valor que impuso otra anterior.

### Restricciones multipunto (MPC): `linear_constraints`

Para apoyos en plano oblicuo, periodicidad de celda unitaria, uniones rígidas master-slave y simetrías no alineadas con los ejes globales, Solidum FEM admite restricciones afines lineales de la forma $u_s = g_s + \sum_i \alpha_{si} u_{m_i}$ (ADR 0004 fase 2). Se declaran en el bloque `linear_constraints`:

```yaml
linear_constraints:
  # Apoyo a 45 grados en el nodo 4: u_y = u_x.
  - slave: {node: 4, dof: uy}
    masters:
      - {node: 4, dof: ux}
    coefficients: [1.0]

  # Periodicidad: u_x del nodo 7 igual al del nodo 3.
  - slave: {node: 7, dof: ux}
    masters:
      - {node: 3, dof: ux}
    coefficients: [1.0]

  # Union rigida: u_x del satelite N9 sigue al maestro N5 con offset r_y=0.5.
  - slave: {node: 9, dof: ux}
    masters:
      - {node: 5, dof: ux}
      - {node: 5, dof: rz}
    coefficients: [1.0, -0.5]
    g: 0.0
```

Las restricciones se imponen por eliminación directa (no por penalización), de modo que la imposición es exacta a redondeo y preserva la simetría y la positividad definida del sistema. Las cadenas master-slave se resuelven automáticamente por cierre transitivo: un maestro puede ser a su vez esclavo de otra restricción, o tener un apoyo, y entonces el esclavo hereda su valor prescrito.

Cada entrada admite sólo las claves `slave`, `masters`, `coefficients` y `g`, y cada referencia sólo `node` y `dof`; una clave con errata (`G: 5` por `g: 5`) es un error, no se ignora. Los coeficientes y `g` deben ser números. Al leer el archivo, antes de ensamblar nada y también con malla gmsh, se comprueba además que:

- cada nodo existe y tiene el grado de libertad nombrado (`ux` no existe en un nodo térmico);
- el esclavo no tiene además un apoyo: un grado de libertad no puede ser esclavo de dos restricciones. Si el apoyo es coherente con la restricción (por ejemplo, los dos nodos coincidentes de una interfaz atada tomados por un mismo apoyo por coordenada o por grupo), basta con quitarlo del esclavo, porque la restricción le transmite el valor del maestro;
- el esclavo no figura entre sus propios maestros ni se declara dos veces con restricciones distintas (declarar dos veces la misma es inofensivo);
- las cadenas master-slave no forman ciclos ($a \leftarrow b$, $b \leftarrow a$).

Todos los problemas se informan juntos, cada uno con su entrada (`linear_constraints[i]`) y el par (nodo, dof) afectado. Con la API Python (`Domain.add_linear_constraint`) el ensamblador detecta los mismos errores al construir las restricciones, de uno en uno, y su mensaje también nombra el esclavo y los maestros por (nodo, dof).

En los solvers estáticos no lineales (`NonlinearSolver`, `ArcLengthSolver`, `IndirectDisplacementSolver`) el término independiente `g` se aplica proporcionalmente al factor de carga, como $\lambda\,g$, igual que un desplazamiento prescrito: en un trazado de arco sigue a $\lambda$ también cuando la carga baja.

**Reacciones y fuerzas de restricción.** Una restricción multipunto ejerce una fuerza sobre la estructura en los grados de libertad de su esclavo y de sus maestros. Solidum distingue dos papeles:

- **Apoyo**: la restricción impide un movimiento de sólido rígido. Es el caso del apoyo a 45 grados del ejemplo ($u_y = u_x$ en un mismo nodo): su fuerza es una **reacción**, normal al plano de rodadura, y aparece en `R` y en `reactions_by_node` con las componentes `ux` y `uy` del nodo. Una relación con coeficiente distinto de uno entre nodos distintos ($u_s = 2\,u_m$) también cuenta como apoyo.
- **Unión**: una traslación rígida de toda la estructura (o una temperatura uniforme, en el problema térmico) la cumple. Son uniones el atado de mallas, la periodicidad (también con `g` distinto de cero) y la unión rígida del ejemplo. Su fuerza es una **fuerza de restricción**, que transmite fuerza entre partes de la estructura y no la toma del exterior: aparece en `constraint_forces` y `constraint_forces_by_node` del resultado, con valores iguales y opuestos en los nodos atados, y no en las reacciones.

Un apoyo con valor prescrito reporta su reacción completa, incluida la fuerza que le llega por los nodos atados a él: atar dos nodos coincidentes con $u_s = u_m$ en todos sus grados de libertad da las mismas reacciones que fundirlos en uno. Con esta convención se cumple el equilibrio global $\sum R + \sum F = 0$ por dirección.

### Refuerzo embebido: `constraints`

El bloque `constraints` declara **generadores de restricciones** (ADR 0032): objetos que, sobre los elementos ya creados, generan a partir de su geometría los nodos, los elementos y las restricciones multipunto que necesitan. Se aplica después de los elementos y antes de los apoyos. Hoy hay un tipo, `EmbeddedReinforcement`: una barra de refuerzo dentro de los sólidos 2D o 3D, con adherencia perfecta o, con la opción `bond`, con adherencia-deslizamiento (spec `EmbeddedReinforcement`).

```yaml
materials:
  - {id: 1, type: Elastic2D, E: 30.0e9, nu: 0.2, hypothesis: plane_stress}
  - {id: 2, type: Elastoplastic1D, E: 200.0e9, sigma_y: 420.0e6}
constraints:
  - type: EmbeddedReinforcement
    points: [[0.0, 0.05], [4.0, 0.05]]   # polilínea de la barra
    area: 1.6e-3                         # área de la barra
    material: 2                          # material 1D
    element: Truss2D                     # opcional (Truss3D por omisión en 3D)
    hosts: [1, 2, 3]                     # opcional: ids de los anfitriones
    subdivisions: 1                      # opcional: partes por tramo
```

La barra tiene su propia malla. Solidum la corta en los bordes de los elementos que atraviesa y ata cada nodo al desplazamiento interpolado del elemento que lo contiene, $u(\mathbf X_b) = \sum_i N_i(\boldsymbol\xi_b)\,u_i$. El área de concreto que ocupa la barra no se descuenta: el sobrante de rigidez elástica es $\rho/[(1-\rho)+n\rho]$, con $n = E_s/E_c$ (+1.8 % con una cuantía del 2 %), y es cero con el concreto agrietado en tracción.

**Adherencia-deslizamiento** (`bond`, spec `EmbeddedReinforcement` §12): en lugar de atar los nodos, cada tramo de la barra se une a su anfitrión con una interfaz distribuida gobernada por una ley τ–s de la sección `interface_materials` (`BondSlipModelCode`, `BondSlipMultilinear`). La tracción de adherencia actúa sobre el perímetro π·d_b y la normal sobre el ancho d_b. Se recomienda la barra de tres nodos con la integración nodal (por omisión):

```yaml
interface_materials:
  - id: 1
    type: BondSlipModelCode
    model_code_2010:                     # parámetros de la Tabla 6.1-1 del Model Code 2010
      fcm: 30.0e6                        # Pa
      bond: good                         # good | other
      failure: pullout                   # pullout | splitting (con stirrups: true|false)
      clear_rib_spacing: 0.0105          # c, m
      diameter: 0.016                    # d_b, m (para k_n = 2·E_c/d_b)
      E_c: 30.0e9                        # Pa
      # k0: 1.8e11                       # Pa/m (180 N/mm³ por omisión)
constraints:
  - type: EmbeddedReinforcement
    points: [[0.0, 0.05], [4.0, 0.05]]
    area: 2.01e-4
    material: 2
    element: Truss2D3                    # barra cuadrática (recomendada)
    bond:
      law: 1                             # id en interface_materials
      diameter: 0.016                    # d_b
      # perimeter: ...                   # por omisión π·d_b (paquetes de barras: el suyo)
      # integration: nodal               # nodal (por omisión) | gauss
```

La ley también puede darse con sus parámetros explícitos (`tau_max`, `s1`, `s2`, `s3`, `alpha`, `tau_f`, `k0`, `k_n`) o por puntos (`BondSlipMultilinear`: `points: [[s, τ], ...]`, `k_n`, `tau_f` opcional). Sin `bond`, la adherencia es perfecta.


Los nodos de la barra no los toman los selectores por coordenada (`boundary_conditions_by_coord`, `point_loads_by_coord`, `nodal_masses_by_coord`): un apoyo o una carga por coordenada es del sólido. Las fuerzas de esas restricciones salen en `constraint_forces`, no en las reacciones: son las **fuerzas de adherencia** concentradas en los nodos de la barra. Lo que creó cada entrada queda en `model.parser.applied_constraints`, que con `load_yaml` es una lista de `EmbeddedBar`.

## Cargas Puntuales

Misma estructura que las condiciones de frontera, en bloques `point_loads_by_node`, `point_loads_by_coord` y `point_loads_by_group`. Los valores son fuerzas nodales (en las unidades del modelo, típicamente Newtons):

```yaml
point_loads_by_node:
  - {node_id: 3, uy: -15000.0}

point_loads_by_group:
  "Borde_Carga": {ux: 1500000.0}
```

Las cargas son **estrictas** y se comprueban al leer el archivo, también las de las etapas: un `node_id` inexistente, un nombre de DOF que el nodo no tiene (`fy` en vez de `uy`, `rz` sobre una armadura), un grupo inexistente o una coordenada que no selecciona ningún nodo salen juntos, con su entrada (`point_loads_by_group['Arriba']: no existe el grupo 'Arriba'; …`), antes de calcular nada. Los valores son números: una carga puntual no admite expresiones, y un número entre comillas (`uy: '-1.5'`) es un texto. Lo mismo vale para los apoyos y las masas de nudo: cada entrada lleva la clave del selector de su bloque (`node_id`, `group_name`, o `loc` o `coord`/`val`) y ninguna de otro tipo, y al menos un grado de libertad.

En los **solvers transitorios mecánicos** (`NewmarkSolver`, `HHTSolver`, `NewtonNewmarkSolver`, `NewtonHHTSolver`, `CentralDifferenceSolver`) las cargas del archivo —puntuales más peso propio o fuerza de cuerpo— se aplican como **escalón constante en el tiempo** desde $t = 0$ (`F_func = cte`). Una historia $\mathbf F(t)$ arbitraria requiere construir el solver desde Python con su propio `F_func` (§10).

## Masas Concentradas en Nudos: `nodal_masses`

La masa que no sale de la densidad de los elementos —en un edificio, la de la losa, los acabados y la fracción de la carga viva de cada nivel— se concentra en los nudos (ADR 0024):

```yaml
nodal_masses:
  - {node_id: 5, ux: 12.0e3, uy: 12.0e3}            # masa [kg]
  - {node_id: 9, ux: 12.0e3, uy: 12.0e3, rz: 4.0e3} # rz: inercia rotacional [kg·m²]
```

- Cada clave, salvo `node_id`, es un grado de libertad mecánico del nodo: `ux`, `uy`, `uz` llevan una masa; `rx`, `ry`, `rz`, una inercia rotacional (masa·longitud²). Las rotacionales son opcionales.
- Varias entradas sobre el mismo grado de libertad se suman.
- La masa entra en la diagonal de la matriz de masa, igual con `lumping: consistent` que con `lumped`, así que la usan el análisis modal, el espectral y los dinámicos.
- Es **sólo inercia**: `gravity` no genera su peso. Si su peso actúa, declárelo como carga en `point_loads`.
- Los elementos siguen necesitando `density` en sus materiales (ADR 0008). Un elemento sin masa propia se declara con `density: 0.0`.
- El bloque se valida al leer: valores finitos no negativos, grados de libertad mecánicos que el nodo tenga y nodos existentes. Todos los errores se informan juntos.

Con una malla gmsh, los nodos se seleccionan también por grupo físico o por coordenada, como las cargas puntuales:

```yaml
nodal_masses_by_group:
  - {group_name: Piso_1, ux: 1.5e3, uy: 1.5e3}   # o la forma dict:  Piso_1: {ux: 1.5e3, uy: 1.5e3}
nodal_masses_by_coord:
  - {loc: y_max, ux: 800.0}                     # o {coord: y, val: 3.0, ux: 800.0}; forma dict: y_max: {ux: 800.0}
```

- **Cada** nodo seleccionado recibe la masa indicada, no una parte de ella. Para repartir la masa de un nivel entre sus nodos, divídala entre su número.
- Un grupo inexistente, una coordenada que no selecciona ningún nodo o un grado de libertad que los nodos no tienen se informan junto con los demás errores.

Con masas sólo en algunos nudos, casi todos los grados de libertad quedan sin masa. El análisis modal los condensa de forma exacta (capítulo de dinámica).

## Fuerzas de Cuerpo

Una *fuerza de cuerpo* es una fuerza por unidad de volumen $\mathbf b$ que actúa sobre todo el dominio material del elemento, no solo sobre su frontera. Cada elemento del catálogo (armaduras, cables, marcos 2D/3D, sólidos 2D) integra la contribución consistente $\int \mathbf{N}^\top \mathbf{b}\,A\,dx$ y la acumula al vector global de fuerzas. Para vigas Hermite cúbicas el reparto incluye fuerza nodal $qL/2$ y momento $\pm qL^2/12$; para barras axiales es mitad-mitad por nodo.

Casos típicos en mecánica estructural: peso propio (un caso particular con $\mathbf b = \rho\,\mathbf g$), fuerzas centrífugas en cuerpos rotatorios ($\mathbf b = \rho\,\omega^2\,\mathbf r$), fuerzas electromagnéticas sobre materiales conductores, expansión térmica modelada como pseudocarga. Solidum expone dos formas declarativas en YAML que cubren todos estos casos.

### Forma general: `body_force`

Aplica un vector $\mathbf b$ uniforme (fuerza por unidad de volumen, en ejes globales) a todos los elementos del modelo. Tiene tantas componentes como la dimensión de los elementos (dos en 2D, tres en 3D; lo mismo `gravity`): otra cantidad es un error al leer, sin recortar ni completar.

```yaml
body_force: [0.0, -77008.5]          # 2D: bx, by en N/m^3
```

o, para problemas 3D:

```yaml
body_force: [0.0, 0.0, -77008.5]     # 3D: bx, by, bz
```

Es la forma genérica y la única necesaria para fuerzas de cuerpo que no son peso propio (campos electromagnéticos precalculados, centrífuga estática, etc.). También sirve para peso propio cuando todo el modelo es monomaterial y el usuario prefiere precalcular $\rho\cdot g$.

Cada componente puede ser también una expresión de la posición (ver «Valores Variables: Expresiones»), por ejemplo una fuerza centrífuga $\mathbf b = \rho\,\omega^2\,\mathbf r$:

```yaml
body_force: ["7850*100*x", "7850*100*y"]   # ρ·ω²·r con ω = 10 rad/s
```

La admiten los sólidos, las armaduras y los marcos; los cables, no (reparten la carga con su longitud sin tensión).

### Caso particular — peso propio: `gravity` + `density`

El peso propio es el caso especial $\mathbf b = \rho\,\mathbf g$. Para problemas multimaterial — donde cada elemento debe ver *su propio* $\rho$ — Solidum expone un atajo declarativo: la densidad como propiedad del material, y un vector global de gravedad.

```yaml
materials:
  - {id: 1, type: Elastic1D, E: 210.0e9, density: 7850.0}     # acero
  - {id: 2, type: Elastic1D, E:  30.0e9, density: 2500.0}     # hormigón

gravity: [0.0, -9.81]                # m/s^2, +y hacia arriba
```

**Qué hace Solidum**. Para cada elemento computa $\mathbf b_e = \rho_e\cdot\mathbf g$, donde $\rho_e$ es la densidad del material asignado, e integra la contribución consistente con la misma maquinaria de `body_force`. Resultado: estructuras multimaterial dan peso propio físicamente correcto, cada elemento con su propio $\rho$.

**Densidad solo cuando se usa**. El campo `density` es **opcional** al declarar un material (ADR 0008): los análisis estáticos puros que no invocan peso propio ni matriz de masa no necesitan declararla. Pero al invocar `gravity` (o, en su día, análisis modal/dinámico), Solidum exige la densidad de cada material involucrado: si algún material no la trae declarada, el cálculo falla con `ValueError` listando los materiales afectados por nombre. Imposible propagar masa cero silenciosa. Si un material legítimamente carece de masa física (penalty, restricción), declararlo explícitamente como `density: 0.0` — caso en el cual `gravity` emite un `WARNING` informativo y su contribución al peso propio es nula.

### Detalles transversales

**Exclusividad**. `body_force` y `gravity` son dos formas declarativas para expresar fuerzas de cuerpo; declarar ambas en el mismo archivo lanza error de validación. La forma general (`body_force`) es la subyacente; `gravity` es atajo para su caso particular más común.

**Padding 2D↔3D**. Si el modelo mezcla elementos 2D y 3D, declarar el vector con tres componentes; el ensamblador pasa el slice apropiado a cada elemento según la dimensionalidad declarada por su `DOF_NAMES`. Un campo con expresiones no se recorta: tiene tantas componentes como la dimensión de los elementos que lo reciben, y si no, es un error al leer el archivo.

**Reservado para análisis dinámico**. El atributo `density` introducido aquí es la misma magnitud que consume la matriz de masa $\mathbf M_e = \int \rho\,\mathbf N^\top\mathbf N\,dV$ en análisis modales y dinámicos. Declararlo prepara el modelo para esas extensiones sin coste adicional (ADR 0008).

## Cargas Distribuidas de Contorno: `tractions` y `tractions_by_group`

Una *tracción* $\mathbf t$ es una fuerza por unidad de superficie sobre la frontera del sólido (en 2D, por unidad de longitud de borde y de espesor). Se integra con la geometría real del borde o de la cara, $\int_\Gamma \mathbf N^\top\,\mathbf t\;d\Gamma$, también sobre bordes curvos de elementos cuadráticos. La admiten los sólidos 2D y 3D.

**Por grupo físico** (mallas gmsh): las celdas de contorno del grupo (las líneas de gmsh en 2D) son los bordes exactos que se cargan.

```yaml
tractions_by_group:
  Borde_Carga: {t: [1.0e6, 0.0]}        # tracción en ejes globales [Pa]
  Agujero:     {pressure: 2.0e6}         # presión normal [Pa]
```

**Por elemento** (cualquier malla, también 3D): el borde (`edge`, 2D) o la cara (`face`, 3D) con la numeración local del elemento.

```yaml
tractions:
  - {element: 12, edge: 1, t: [1.0e6, 0.0]}
  - {element: 40, face: 3, pressure: 2.5e3}
```

Cada entrada lleva **una** de dos formas:

- `t`: el vector de tracción en ejes globales, con 2 ó 3 componentes según la dimensión del elemento.
- `pressure`: la presión $p$, normal al contorno. **Convención de signo** (Reglas §5): $p > 0$ es **compresión**, la presión empuja hacia el interior del cuerpo, $\mathbf t = -p\,\mathbf n$ con $\mathbf n$ la normal exterior. Una succión se declara con $p < 0$. Es el convenio de Abaqus y ANSYS.

La tracción `t` es siempre **muerta**: actúa sobre la geometría de referencia y no sigue la deformación. La presión también lo es en los elementos de cinemática lineal; en los de desplazamientos grandes, ver «Presión seguidora» más abajo. Un grupo que no sea de contorno (por ejemplo, una superficie de la malla) o un borde compartido por dos elementos se rechazan al leer el archivo.

**Presión seguidora.** Sobre las caras de los sólidos de desplazamientos grandes (`<Padre>TL`) la presión es **seguidora por omisión** (Reglas §5, ADR 0047): actúa sobre la cara **deformada**, con su normal y su área actuales, como el agua sobre una pared que se inclina o el gas dentro de un recipiente que se infla.

```yaml
mesh_kinematics: total_lagrangian
tractions_by_group:
  techo: {pressure: 6.0}                  # sigue a la cara deformada
  muro: {pressure: "9.81e3*(10 - y)"}     # p de la posición inicial (x, y, z)
  tapa: {pressure: 2.0, follower: false}  # presión muerta
```

- `follower: false` la declara **muerta**: sobre la cara sin deformar, con su normal inicial. Una carga de dirección fija se declara con `t`.
- La expresión de una presión seguidora es de la **posición inicial** del punto (`x`, `y`, `z`): la presión de cada punto material no cambia al moverse. No admite la normal (`nx`, `ny`, `nz`): la normal cambia al deformarse la cara, y no está definido si sería la inicial o la actual; el error lo dice y propone una expresión de la posición o `follower: false`.
- La presión seguidora tiene su propia rigidez (la **rigidez de carga**), que Newton incluye en la tangente: con una cara abierta la tangente deja de ser simétrica, y Solidum cambia solo a la factorización no simétrica; con una superficie cerrada presurizada sigue siendo simétrica.
- **Qué análisis la admiten**: los estáticos no lineales (`NonlinearSolver`, `ArcLengthSolver`, `IndirectDisplacementSolver`) la siguen a la cara; el análisis lineal (`LinearSolver`) la aplica sobre la geometría inicial, como presión muerta (su linealización). Los demás todavía no: un transitorio, un armónico con presión seguidora, o un análisis de rigidez fija (lineal, modal, espectral, armónico, integrador lineal) que continúe una etapa no lineal con presión seguidora son un error que lo explica.
- En las etapas, la presión de una etapa sigue siendo seguidora en las siguientes. Una etapa no lineal que continúa una lineal con presión seguidora avisa que su primer paso reequilibra: la presión actuó sobre la geometría inicial y ahora sigue a la cara.
- En la salida, `External_Forces` y las reacciones de la historia usan la presión sobre la cara deformada de cada paso (sobre la inicial en el análisis lineal); el preproceso y el archivo de cargas de la figura `mesh`, sobre la geometría inicial.
- `follower: true` sobre un elemento de cinemática lineal es un error: ahí la presión es siempre muerta. Un grupo con caras de los dos tipos de elemento (TL y de cinemática lineal) necesita `follower: false`, o separarse en dos grupos: si no, es un error.

## Cargas por Unidad de Longitud en Barras y Marcos: `line_loads`

Una carga repartida sobre una viga, una columna o una barra se declara por unidad de longitud (N/m en SI), sobre el eje del elemento (ADR 0044):

```yaml
line_loads:
  - {elements: {group: Viga}, q: [0.0, -20.0e3]}                    # ejes globales
  - {elements: {group: Faldon}, q: [0.0, -1.5e3], projected: true}  # por proyección
  - {elements: {ids: [4, 5]}, q_local: [0.0, "-0.6e3*(1 + 0.1*y)"]} # ejes locales
```

- `elements` (obligatorio): los elementos cargados. Con `id` o `ids`, por número; con `where`, los que tienen el centro donde se cumple una condición, como en la historia; con `group`, los elementos que coinciden con las celdas de un grupo físico de la malla (las líneas de Gmsh de una barra).
- `q`: la carga en **ejes globales**, por unidad de longitud del elemento, positiva en `+x`, `+y` (`+z`).
- `q_local`: la carga en los **ejes locales** del elemento. `x'` va del nodo i al j. En 2D, `y'` es `x'` girado 90° en sentido antihorario: en una viga horizontal con i a la izquierda, una carga hacia abajo es `q_local: [0, -q]`. En 3D, `y'` y `z'` son los ejes de la sección.
- `projected: true` (sólo con `q`): cada componente se da por unidad de longitud **proyectada** sobre el plano perpendicular a su dirección. La nieve sobre un faldón inclinado se da por metro de proyección horizontal: actúa `q_y·cos α` por metro de faldón. Un elemento paralelo a la carga no recibe esa componente.
- Cada componente es un número o una expresión de `x`, `y`, `z` (sección «Valores Variables»): una carga trapecial es una expresión lineal de la posición.

Solidum reparte la carga a los nodos con las funciones de forma del elemento: en una viga uniforme, $qL/2$ en cada nodo y $\pm qL^2/12$ de momento; en `Frame2DTimoshenko`, con las funciones que dan su rigidez, que dependen de $\Phi$ cuando la carga no es uniforme. Las fuerzas internas de extremo descuentan esa carga, y las fuerzas internas **a lo largo del elemento** (historia con `at`, archivo de diagramas) salen por equilibrio del tramo, exactas también dentro del claro: en una viga simplemente apoyada de un solo elemento, el flector máximo $qL^2/8$ en el centro.

Detalles:

- La admiten los marcos (`Frame2DEuler`, `Frame2DTimoshenko`, `Frame2DEulerCorot`, `Frame3D`) y las armaduras. Una armadura sólo transmite fuerza axial: la componente perpendicular a su eje pasa a los nodos, y la flexión local de la barra entre sus nodos no se calcula. `Truss3D` y `Truss3D3` no admiten `q_local` (no tienen ejes de sección). Los cables y los sólidos no admiten cargas de línea.
- La carga es **muerta**, también en los elementos corotacionales: sus ejes locales son los de la geometría inicial y no giran con el elemento.
- La carga entra en el elemento por sus valores en 4 puntos: es exacta si su variación a lo largo del elemento es un polinomio de grado ≤ 3 (uniforme, trapecial, parabólica). Una carga con un salto o un quiebre dentro de un elemento se integra con error: el cambio debe caer en un nodo, y un tramo cargado en parte se declara como un grupo propio en el `.geo`.
- Se aplica como la fuerza de cuerpo: crece con el factor de carga en los análisis estáticos, se declara en `stages[i].loads` en las etapas y actúa como escalón desde $t = 0$ en los dinámicos. El armónico, el modal y el espectral no la toman.
- Los errores se informan todos juntos al leer el archivo, también los de las etapas: elementos que no la admiten, `q` y `q_local` a la vez, `projected` con `q_local`, número de componentes distinto de la dimensión.

## Valores Variables: Expresiones

Cualquier valor de `body_force`, `tractions`, `tractions_by_group`, `line_loads` y de las cargas térmicas (`body_source`, `boundary_flux`, `boundary_flux_by_group`) puede ser, en vez de un número, una expresión entre comillas de la posición `x`, `y`, `z`; en las cargas de contorno, también de la normal exterior `nx`, `ny`, `nz`. En un modelo 2D sólo existen `x`, `y` (y `nx`, `ny`): una expresión con `z` o `nz` es un error, no una z que vale 0:

```yaml
body_force: [0.0, "-78.5e3*(1 + 0.1*y)"]          # campo b(x)
tractions_by_group:
  Agujero: {pressure: "1.0e6*(1 - y/0.2)"}         # presión variable
  Borde:   {t: ["1.0e6*nx", 0.0]}                  # con la normal
```

Se admiten números, `+ - * / **`, paréntesis, la constante `pi` y las funciones `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `exp`, `log`, `log10`, `sqrt`, `abs`, `min` y `max`. Nada más: la expresión no se ejecuta como código Python, así que un archivo ajeno no puede hacer otra cosa que calcular una carga, y una errata (`w` en lugar de `y`, una función que no existe) se detecta al leer el archivo, con la entrada y lo que no se admite. Una expresión que no se puede evaluar en algún punto (`log` de un negativo) se informa con el punto. Las cargas que varían en el tiempo no se declaran en el YAML (ADR 0023). Las condiciones de una malla por bloques (`exclude`, `groups`) admiten además comparaciones, `and`, `or`, `not` y `near` (sección *Malla estructurada por bloques*).

## Solver

```yaml
solver:
  type: NonlinearSolver
  num_steps: 20
  max_iter: 15
  adaptive: true
  convergence:
    rtol_force: 1.0e-5
    rtol_disp: 1.0e-5
```

Los solvers disponibles y sus parámetros se documentan en los capítulos *Esquemas de Solución* y *Análisis Dinámico*.

El solver del sistema lineal que cada uno resuelve internamente **lo elige Solidum** según las propiedades de la matriz; no hace falta declararlo. El campo opcional `linear_algebra` sirve para diagnóstico o para pedir el solver iterativo en modelos muy grandes:

```yaml
solver:
  type: LinearSolver
  linear_algebra: iterative    # auto (default), lu, ldlt, pardiso, cholesky, iterative[:amg|jacobi|none]
```

Un valor desconocido se rechaza al leer el archivo, y también uno que necesita un paquete opcional que no está instalado: `pardiso` (`pypardiso`), `cholesky` (`scikit-sparse`) e `iterative:amg` (`pyamg`). Con `ldlt`, el sistema del Newton se sigue resolviendo con LU, con un aviso (ADR 0045). Cada opción se explica en el anexo de la capa algebraica del manual de referencia.

### Bloque `convergence`

Los solvers no lineales (`NonlinearSolver`, `ArcLengthSolver`) aceptan un bloque `convergence` que configura el criterio de parada de las iteraciones de Newton. La política sigue el patrón estándar de tolerancias mixtas absoluta + relativa, separado por dos criterios físicos: *fuerza* (residuo de equilibrio) y *desplazamiento* (incremento del iterado). La forma exacta de la comparación es:

```
||R_red|| <= atol_force + rtol_force * max(||F_ext||, ||F_int||)
             + roundoff_factor * s * eps * || |K| |U| ||
||dU||    <= atol_disp  + rtol_disp  * ||U||
s          = min(1, roundoff_anchor_factor * a / ||U||)
```

El último término es el **piso de redondeo**: `eps` es el épsilon de máquina ($2.2\times10^{-16}$), `|K| |U|` es el producto de la rigidez por los desplazamientos con los valores absolutos de cada entrada (en los grados de libertad libres) y `eps * || |K| |U| ||` es el error con que la computadora calcula las fuerzas internas en doble precisión. Ninguna iteración de Newton baja el residuo de ese nivel, así que un residuo menor cuenta como cero. Cada componente tiene las unidades de la suya en el residuo (fuerza o momento), así que el piso no depende de las unidades. En los análisis dinámicos se suman además los términos de la masa y del amortiguamiento.

El factor `s` **ancla** el piso al paso: `a` es la norma del primer iterado corregido del paso más la de su corrección. Mientras las iteraciones no se alejan más de 3 veces de ese tamaño, `s = 1` y el piso es el de arriba. Un Newton que converge rápido desde el principio del paso no pasa de ese límite (cota de Newton–Kantorovich); en los pasos con plasticidad o daño que sí lo pasan aunque converjan, el piso se reduce sin cambiar ningún resultado (medido en toda la suite de pruebas de Solidum). Si Newton diverge, como al pasar la carga de colapso de una estructura perfectamente plástica, los desplazamientos de las iteraciones se disparan y su error de redondeo con ellos; sin el ancla, ese error llegaba a cubrir el desequilibrio y Solidum aceptaba un estado sin equilibrio con desplazamientos de $10^{12}$ m (segunda enmienda del ADR 0007). Con el ancla, el análisis se detiene en el colapso.

`R_red` es el residuo de equilibrio en los grados de libertad libres: las reacciones de los apoyos no cuentan y, con restricciones multipunto, el residuo de cada grado de libertad esclavo se suma a sus maestros multiplicado por su coeficiente ($\mathbf T^\top\mathbf R$, ADR 0004).

Ambos criterios deben cumplirse **simultáneamente** (semántica AND) para dar el paso por convergido.

**Parámetros disponibles** (todos opcionales, con defaults razonables):

- `rtol_force` (default `1.0e-5`): tolerancia relativa del residuo de fuerza. Es el parámetro que normalmente ajustarás: bajarlo a `1.0e-7` para análisis de precisión, subirlo a `1.0e-3` para exploración rápida.
- `rtol_disp` (default `1.0e-5`): tolerancia relativa de la corrección de desplazamiento. En problemas casi-rígidos puede afinarse independientemente del de fuerza.
- `atol_force_factor` (default `1.0e-9`): factor adimensional que define el piso absoluto de fuerza. La tolerancia absoluta efectiva se autoderiva como `atol_force_factor · escala_inicial`, donde la escala se calcula en el primer ensamblaje. Solo conviene ajustarlo si el análisis tiene tramos donde la carga característica colapsa transitoriamente y aparece falsa no-convergencia.
- `atol_disp_factor` (default `1.0e-9`): análogo para desplazamiento.
- `roundoff_factor` (default `10`): cuántas veces el error de redondeo del residuo se da por cero. El residuo de un sistema resuelto no pasa de 0.5 veces esa escala (medido), así que 10 deja margen sin aflojar el criterio: en los problemas cuyas fuerzas se resuelven bien, el piso es una fracción despreciable de la tolerancia. Con `0` no hay piso, y un análisis sin fuerzas sólo converge si el residuo es exactamente nulo.
- `roundoff_anchor_factor` (default `3`): cuántas veces puede alejarse una iteración del ancla del paso antes de que su piso deje de crecer. `3` es la cota de Newton–Kantorovich: un Newton que converge rápido desde el principio del paso no la supera. Con plasticidad o daño puede superarla aunque converja; entonces el piso se reduce sin cambiar ningún resultado. Un valor mayor protege menos; con `0` el piso desaparece en cuanto los desplazamientos no son nulos.

**Por qué los `atol` se autoderivan.** El término absoluto vive en las unidades del problema (newtons para fuerza, metros para desplazamiento). Codificarlo como constante global obligaría a ajustarlo al cambiar de unidades (N/m, kN/mm, MPa/mm…). En su lugar, Solidum calcula la escala característica del problema en el primer ensamblaje y multiplica por el factor adimensional. El resultado: **el mismo análisis planteado en distintos sistemas de unidades converge en el mismo número de iteraciones hasta paridad de bits**, sin tocar las tolerancias. La justificación arquitectural está en el ADR 0007.

**Sin fuerzas.** Con control en desplazamiento desde el reposo no hay fuerzas en el primer ensamblaje: entonces la escala de fuerza es nula y el piso lo pone sólo el término de redondeo, que también se calcula con el modelo. Así converge en cualquier unidad un cuerpo que se mueve sin fuerza hasta tocar otro, como en un contacto con holgura (enmienda del ADR 0007).

**Límites del piso.** En un modelo muy mal condicionado —una viga muy esbelta con cientos de elementos— el redondeo supera a `rtol_force` por la fuerza, y el paso se acepta en el límite de la doble precisión; el criterio de desplazamiento sigue exigiendo `rtol_disp`. El resultado no pierde precisión por ello: es el menor residuo que puede dejar un desplazamiento escrito en doble precisión. En un voladizo de 10 000 elementos el residuo aceptado vale el 4 % de la carga, menos que el de la solución exacta redondeada (5.7 %), y la flecha sale con un error de 4e-6. El redondeo no depende de dónde está el origen de coordenadas, tampoco en los elementos corrotacionales (armaduras, cables y marcos con grandes giros): un modelo en coordenadas UTM converge igual que el mismo modelo en el origen.

**Cuándo afinar**. Para la inmensa mayoría de análisis los defaults son suficientes. Considera ajustar:

- `rtol_force` y `rtol_disp` más estrictos cuando publiques resultados o compares contra solución analítica (`1.0e-7` a `1.0e-9`).
- `rtol_disp` más laxo que `rtol_force` en problemas casi-rígidos donde el incremento de desplazamiento es naturalmente pequeño y baja muy rápido, dejando que el criterio de fuerza domine.
- Los factores `atol_*` prácticamente nunca; solo si encuentras un análisis específico donde la escala colapsa y los logs muestran iteraciones oscilando cerca del umbral.

**Nota sobre el solver algebraico interno.** El sistema lineal $\mathbf{K}\,\delta\mathbf{U}=\mathbf{R}$ que aparece dentro de cada iteración se resuelve con un backend algebraico (Cholesky, LU…) seleccionado *automáticamente* según las propiedades de $\mathbf{K}$. Esta elección **no** es decisión de modelado y no requiere configuración. Si por motivos de diagnóstico necesitas forzar un backend específico, consulta el capítulo *Anexos técnicos — Capa algebraica* del Manual de Referencia.

## Etapas: `stages`

Un análisis por etapas encadena análisis que continúan el anterior: la gravedad y después un empuje, una secuencia de cargas, un estático y después una carga dinámica. Cada etapa declara sus cargas (`loads`, con los mismos bloques del nivel raíz: `point_loads…`, `gravity`, `body_force`, `tractions…`, `thermal_loads`) y su `solver`:

```yaml
stages:
  - name: gravedad
    loads:
      gravity: [0.0, -9.81]
    solver: {type: NonlinearSolver, num_steps: 4}
  - name: empuje
    loads:
      point_loads:
        - {node_id: 4, ux: 1.0e5}
    solver:
      type: IndirectDisplacementSolver
      control:
        - {node: 4, dof: ux, coef: 1.0}
      control_target: 0.06
      initial_dl: 0.004
      max_lambda: 1.0e9
```

- **Etapa estática**: parte de los desplazamientos y del estado interno de la anterior; la carga ya aplicada se mantiene constante y la de la etapa crece con λ (ADR 0026).
- **Apoyos y desplazamientos impuestos de una etapa estática**: los bloques `boundary_conditions_by_node`, `boundary_conditions_by_coord` y `boundary_conditions_by_group` (con la sintaxis del nivel raíz) van en la etapa, al nivel de `loads` y `solver`. El valor es el **total** al final de la etapa: crece en línea recta con λ desde el que tenía al empezarla, y un grado de libertad libre que la etapa prescribe parte de su valor actual, sin salto. Lo que impone una etapa sigue en las siguientes mientras otra no lo cambie. Así se escriben la carga y la descarga con desplazamiento impuesto, o una trayectoria en L:

  ```yaml
  boundary_conditions_by_group:
    "Placa_sup": {ux: 0.0, uy: 0.0}
  stages:
    - name: baja                       # uy de 0 a −2 mm; ux sigue en 0
      boundary_conditions_by_group: {"Placa_sup": {uy: -0.002}}
      solver: {type: NonlinearSolver, num_steps: 20}
    - name: empuja                     # ux de 0 a 1 mm; uy sigue en −2 mm
      boundary_conditions_by_group: {"Placa_sup": {ux: 0.001}}
      solver: {type: NonlinearSolver, num_steps: 20}
    - name: sube                       # uy de −2 mm a 0
      boundary_conditions_by_group: {"Placa_sup": {uy: 0.0}}
      solver: {type: NonlinearSolver, num_steps: 20}
  ```

  En una etapa en el tiempo, modal, armónica, espectral o de perturbación lineal (`LinearSolver` sobre una etapa) cambiar los apoyos es una decisión física pendiente y se rechaza al leer el archivo, como un nodo, grupo o grado de libertad inexistente o un grado de libertad esclavo de una restricción lineal. Cada `solve()` empieza con los apoyos del nivel raíz; al terminar, el modelo queda con los de la última etapa. Liberar un apoyo en una etapa aún no se admite.
- **Etapa en el tiempo** (`NewmarkSolver`, `NewtonNewmarkSolver`, HHT, diferencia central, `ThetaMethodSolver`): parte del estado final de la anterior (ADR 0029); sus cargas se aplican como escalón desde su instante inicial, sobre la carga constante de las anteriores. Tras otra etapa en el tiempo, `t_end` es el instante final absoluto.
- Con `stages`, el `solver` y las cargas van en cada etapa: declararlos también en el nivel raíz es un error.
- `run_yaml` devuelve un `StagedResult`: `res["empuje"]` o `res[1]` da el resultado de una etapa, `res.final` el de la última y `res.names` los nombres.
- **Etapa modal, armónica o espectral**: linealiza alrededor del estado de la anterior con su rigidez tangente (P-Δ, agrietamiento; ADR 0031) y no lo cambia: la etapa siguiente continúa la última estática o en el tiempo.
- **Etapa con `LinearSolver`**: perturbación lineal sobre la anterior (casos de carga superponibles sobre el estado P-Δ, ADR 0031); tampoco cambia el estado. Su salida va a **archivos propios** `<modelo>_<etapa>…`, con las mismas reglas que la de un integrador lineal sobre una etapa no lineal (punto siguiente, también para el nombre de la etapa): la historia `<modelo>_<etapa>_historia.csv`, con la fila del estado de la etapa que continúa (factor 0) y la perturbada (factor 1); el VTK final `<modelo>_<etapa>_final.vtu`, la nube de puntos, el texto y los diagramas, éstos sólo del instante final (y en los instantes que pida una figura `diagram` de la rama, sección «Salida»). Si `results.frequency` pide instantes (cualquier valor salvo `last_step`) o una figura de la rama los pide, escribe además los VTK de sus dos instantes, el de la etapa que continúa (factor 0) y el perturbado (factor 1), con su `.pvd`. La carga de la rama es la de la etapa que continúa más la suya, así que las reacciones y las fuerzas internas son las del resultado (`res["<etapa>"]`), y sus diagramas, los de `internal_forces_along`. La energía almacenada de la rama es la del modelo linealizado ($E = E_b + (W - W_b)$) y la disipada no cambia: una perturbación lineal no disipa. Sobre un estático lineal, los diagramas usan los ejes de la geometría de referencia, sin el giro de la cuerda.
- **Línea principal**: la historia principal tiene las filas de cada etapa que cambia el estado; un `LinearSolver` que no es perturbación (la primera etapa, o la que sigue sólo a etapas modales, armónicas o espectrales) da una fila con su estado, y `<modelo>_final.vtu` es el último estado de la línea principal (desde el 2026-12-16; antes, en `[lineal, LinearSolver]`, era el de la perturbación).
- **Integrador lineal en el tiempo después de una etapa no lineal** (`NewmarkSolver`, `HHTSolver`, `CentralDifferenceSolver` sin `nonlinear`): una perturbación en el tiempo sobre el estado final de esa etapa (sección «`NewmarkSolver`» del capítulo de dinámica); no cambia el estado. Otro integrador lineal inmediatamente después lo continúa en el tiempo (la misma rama); cualquier otra etapa continúa la etapa no lineal. Por ejemplo, en `[carga (no lineal), vibra (Newmark), sigue (Newmark), modos (modal), mas (no lineal), vibra2 (Newmark)]`, `sigue` continúa `vibra`, `modos` y `mas` continúan `carga` y `vibra2` es una rama nueva de `mas`. Su salida va a **archivos propios** con el prefijo `<modelo>_<etapa>`: la historia `<modelo>_<etapa>_historia.csv` (con `history.file: h.csv`, `h_<etapa>.csv`), con las mismas columnas y el estado de la etapa no lineal como primera fila; el `.pvd`, los VTK de cada instante y `<modelo>_<etapa>_final.vtu`. La historia principal no ve la rama, y `<modelo>_final.vtu` es el último estado de la línea principal. El nombre de la etapa se usa en esos archivos (los caracteres que no sean letras, dígitos, `-` o `_` se cambian por `_`): no puede quedar vacío, repetirse entre ramas (sin distinguir mayúsculas, como el sistema de archivos) ni empezar por `puntos`, `final`, `cargas`, `pre_proceso`, `historia`, `diagramas` o `text_export`, y se comprueba al leer el archivo. La salida por punto de cada instante (VTK, nube de puntos, sondas de la historia, texto) es la del modelo linealizado: las medidas de la etapa no lineal más su incremento lineal (Diálogo de `Quad4TL`, Q16 (d)); en los sólidos de Lagrangiano total, Cauchy, PK2, Almansi y Green-Lagrange linealizados (spec `NewmarkSolver` §3), con los ángulos de la deformada en la configuración de la etapa; en las barras y cables corrotacionales, el esfuerzo de su alargamiento linealizado. Las variables internas (daño, deformación plástica) son las de la etapa no lineal. Con elementos con estado propio en el modelo (los de la discontinuidad embebida), la salida de una perturbación (en el tiempo o estática) no está disponible: es un error antes de calcular ninguna etapa.
- Pendiente de una decisión física, y por eso rechazada con un error claro: una etapa estática después de una en el tiempo que cambió el estado (tras un integrador lineal sobre una etapa no lineal, la estática continúa esa etapa y se admite).

## Salida: `output`

Configura qué se exporta y cuándo:

```yaml
output:
  file_name: "resultados_placa"
  log_level: WARNING              # opcional: DEBUG, INFO (por omisión), WARNING o ERROR
  pre_process: {export: true}     # exporta el modelo sin deformar (paso 0)
  results:
    frequency: "all_steps"        # "last_step" o "all_steps"
    nodal_results: ["Displacements"]
    element_results: ["Von_Mises", "Internal_State", "Sigma_XX"]
    integration_points: true      # opcional: archivo con los valores en cada punto
  text_export:                     # opcional: salida estilo FEAP en .txt
    export: true
    nodes: all
    elements: all
```

`frequency` admite:

| Valor | VTK que se escriben |
|---|---|
| `"last_step"` (por omisión) | sólo `<file_name>_final.vtu` |
| `"all_steps"` | uno por paso convergido |
| `{every: N}` | cada N pasos convergidos |
| `{at: [f1, f2, ...]}` | el primer paso convergido con factor de carga (o tiempo) ≥ cada valor |

Con al menos un instante escrito se genera además un archivo maestro `.pvd` (el índice de factores e instantes, que ParaView interpreta como animación y que usan las figuras); `<file_name>_final.vtu` se escribe siempre.

`nodal_results` y `element_results` filtran los campos del VTK (sin ellos, se escriben todos). Los campos por celda incluyen, además de los esfuerzos, las deformaciones (`Epsilon_*`, `Gamma_*`) e `Internal_State`, **todas las variables internas escalares** de los materiales con su nombre (`damage_c`, `w_max_n`, `cracked`...; capítulo «Post-Procesamiento»). Un nombre que no es un campo del modelo es un error que lista los disponibles; también uno nodal que este modelo no tiene (`Rotations` sin giros, `Temperature` sin temperaturas, `Nodal_Mass` sin masas de nudo).

Si la carpeta de `file_name` (`resultados/placa`) no existe, Solidum la crea y lo dice en el registro (`[INFO] Carpeta creada: resultados`); lo mismo con la de la historia (`history.file`), la de las figuras (`plots[i].file`) y la de la malla generada (`mesh.output`). Una carpeta que no se puede crear porque su ruta pasa por un archivo es un error del archivo, al leer y con su clave (`output.plots[0].file: no se puede crear la carpeta de 'estorbo.txt/fig': 'estorbo.txt' es un archivo, no una carpeta.`).

`output` admite sólo las claves `file_name`, `log_level`, `pre_process`, `results`, `history`, `text_export` y `plots`, y cada bloque las suyas (`results`: `frequency`, `nodal_results`, `element_results`, `integration_points`, `diagrams`; `pre_process`: `export`; `text_export`: `export`, `nodes`, `elements`, `nodal_results`, `element_results`). Una clave con errata (`histroy`, `frecuency`) es un error, no se ignora.

`integration_points: true` escribe también, en los mismos instantes, `<file_name>_puntos_NNNN.vtu`, `<file_name>_puntos_final.vtu` y `<file_name>_puntos.pvd`: los valores en cada punto de integración, sin promediar (incluido el ángulo de una grieta fija).

**Datos inválidos.** Cada componente comprueba, al construirse, los parámetros que declara su firma, y rechaza con un mensaje que nombra el componente (y el elemento, por su id) y el parámetro: un valor del tipo equivocado (`E: abc`; un número entre comillas, `L0: '0.999'`, es un texto), no finito (`.nan`, `.inf`), un entero con decimales distintos de cero (`n_modes: 3.5`; `3.0` vale 3), una magnitud geométrica nula o negativa (área, espesor, `mesh_thickness`, inercias, constante de torsión, área de cortante, `L0` de un cable, `diameter` y `perimeter` de la adherencia, `area` y `r_outer` de las fibras; `r_inner: 0` sí vale: sección maciza), un parámetro obligatorio que falta o uno que el componente no admite (`parámetro desconocido espesor (admitidos: material, thickness, quadrature)`). Lo mismo las demás comprobaciones de cada componente: el signo de un módulo o de una densidad, los rangos (como el del coeficiente de Poisson), las opciones (`hypothesis`), las combinaciones de parámetros (ψ ≤ φ), un material que el elemento no admite, una malla demasiado gruesa para la banda de grieta de su material y un nombre que no existe (de elemento, de cuadratura). El mensaje empieza por el componente; si uno está dentro de otro, los nombra a los dos (`Truss2D(id=1): ManderConcrete1D: la longitud característica h = 1 supera el límite …`), y algunos rechazos explican su razón (`H no puede ser negativo (se recibió -1.0). El ablandamiento (H < 0) requiere una regularización no implementada.`). **Antes de construir nada**, el lector revisa la forma del archivo. Primero, que no haya un número no finito en ninguna parte: si lo hay, sólo se informan ésos, cada uno con su ruta (`nodes[0].coords[1]: .nan no es un número finito.`). Después, todo junto: los ids son enteros (`1.0` vale 1; `3.5`, `true` o un texto, no); las coordenadas de un nodo son 2 o 3 números (tantos como la dimensión de sus elementos, lo que se comprueba al construirlos), y un nodo no admite otras claves que `id` y `coords`; cada elemento tiene los nodos que pide su tipo (`requiere exactamente 4 nodos (se recibieron 5)`) y sus ids existen; las claves de la malla (`mesh_element`, `mesh_material`, `mesh_thickness`, `mesh_quadrature`, `mesh_kinematics`) tienen su tipo aunque ningún grupo las use (`null` vale como no declarada); las recetas de los grupos de Gmsh y de los bloques; el archivo de la malla (`mesh: no existe el archivo 'placa.msh' …`; uno cortado, vacío o de otro formato: `no se puede leer la malla 'placa.msh': el archivo está incompleto o dañado, o no es del formato esperado.`; una geometría que Gmsh no puede leer o mallar, con el texto de Gmsh); y los parámetros de los materiales, los elementos y los solvers, con el mismo texto que daría el componente al construirse. Sin `mesh_material`, el material de una receta es el id 1 sólo si la receta se usa: una malla de Gmsh cuyos grupos declaran cada uno su material no necesita un material 1. **Con la malla construida**, comprueba que las coordenadas de todos los nodos sean números finitos (de un `.msh`, de un `mapping`) y que det J sea positivo en los puntos de integración de cada sólido, con el mismo criterio que el cálculo: un elemento invertido (nodos en sentido horario) o degenerado sale al leer (`Jacobiano negativo o cero en Quad4 id=[3, 7]. …`); un elemento de cuarto de punto, con det J nulo en un vértice pero positivo en los puntos de integración, se acepta. Los errores de los nodos, los materiales y las secciones, los elementos, la malla (en línea, por bloques o de Gmsh), las interfaces y el refuerzo salen juntos, cada uno con su lugar en el archivo delante: `materials[2] (id=3): VonMises2D: …`, `elements[3]: Quad4(id=4): …`, `mesh.structured.blocks[0]: …`, `mesh_physical_groups['Dominio']: …`, `interfaces[0] (g): …`, `constraints[0]: EmbeddedReinforcement: …`. En una malla, el primer elemento que no se puede construir detiene su bloque o su grupo y el mensaje dice cuántos quedan sin construir (`… Quedan 16 de 16 elementos sin construir.`): un error de la receta no se repite por cada elemento. Una sección que usa un material inválido no añade otro error: basta corregir el material. Una expresión (de `mapping`, `exclude`, `groups` o de una carga) que no se puede evaluar en un punto (`sqrt` de un negativo, una división entre cero) o cuyo valor no es finito es también un error del archivo, con la expresión y el punto. Las de las cargas de la segunda etapa y las siguientes se evalúan al leer, aunque la etapa no use sus cargas (un modal), sin calcular las anteriores; las del nivel raíz y de la primera etapa, al empezar el cálculo, antes de calcular nada. Con el modelo construido revisa también, juntos y cada uno con su entrada, los apoyos, las cargas y las masas de nudo del nivel raíz y de cada etapa: un nodo, un grupo o un grado de libertad que no existen, una coordenada que no selecciona ningún nodo, un borde o una cara cargados sin longitud o sin área (nodos coincidentes), los elementos de una carga de línea o de una fuente térmica que no existen. Un archivo que no existe, que no está en UTF-8 o que no es un YAML válido es también un error del archivo, con la línea y la columna (`modelo.yaml, línea 3, columna 1: no es un YAML válido: …`; el detalle lo da la biblioteca de YAML, en inglés). **Con el modelo construido**, también antes de calcular, construye el solver de cada análisis (el del nivel raíz o el de cada etapa) para comprobar sus datos, y revisa la secuencia de etapas: una etapa que su solver no admite (una estática tras un transitorio, un modal tras un transitorio térmico, una etapa que continúa con un solver que no admite etapas), `u0` o `T_initial` en una etapa que continúa otra, el contacto o los elementos con estado propio en un análisis de rigidez fija, la presión seguidora que un análisis no admite, la densidad de un análisis dinámico (o la capacidad calorífica de uno térmico) y la del peso propio, el tamaño de `u0` y de `T_initial`, un `t_end` que no es posterior al instante en que termina la etapa anterior, Rayleigh con β junto con elementos de desplazamientos grandes en un análisis dinámico no lineal, la dirección del espectral, un `n_modes` del modal o del espectral mayor que los grados de libertad libres (sin los apoyos, también los de las etapas anteriores, ni los esclavos de las restricciones lineales) y los nodos de `control` (también si una etapa anterior les puso un apoyo). También la salida, con las mismas reglas que al escribirla: las columnas de la historia (sus nodos, grupos o puntos y el grado de libertad, con el mismo texto que los apoyos; la reacción sobre un grado de libertad prescrito; las magnitudes que tienen los elementos del selector; reacciones, energías y diagramas sólo en análisis estáticos), los campos de `nodal_results` y `element_results`, los ids de `text_export` y las figuras (abajo). Cada problema sale con su lugar: `stages[1] ('descarga'): NewmarkSolver: …`, `output.history.columns[0] (u).displacement: no hay ningún nodo 99 en el modelo.`, `output.plots[0].y: 'P_kN' no es una columna de la historia (…)`. `python -m solidum` lo explica sin traza de Python, no escribe los resultados finales y devuelve el código 2, como un error del archivo. Sólo se descubre calculando lo que necesita el cálculo: una carga de referencia del arco que no produce desplazamiento, unos términos de `control` que se anulan tras aplicar las restricciones multipunto, un grado de libertad de `control` prescrito por ellas, las energías `elastic` o `dissipated` de un modelo con fuerzas internas en U = 0 (cables pretensados); entonces el mensaje lleva la etapa delante y tampoco se escriben los resultados finales, aunque pueden quedar junto al YAML los archivos que se escribieron paso a paso y los de una corrida anterior.

**Análisis detenido.** Si el análisis se detiene con una explicación (no converge, mecanismo, grados de libertad sin masa, el solver iterativo no converge, una matriz de rigidez o de masa con valores no finitos en el modal, un resultado con valores que no son números finitos), `python -m solidum` explica la causa sin traza de Python y devuelve el código 3. Lo que el análisis pedido no admite del modelo y se decide con los datos (un modal sobre una etapa con presión seguidora, un estático lineal con contacto) ya no llega aquí: se rechaza al leer, con el código 2. Si ya había algún paso convergido, escribe además el VTK final, el `.pvd`, la salida de texto y las figuras con el último paso convergido (la historia ya está escrita fila a fila). Lo mismo si el análisis termina pero lo que se iba a escribir tiene un valor que no es un número finito donde debería haber un número (un esfuerzo infinito por un dato de 1e308): código 3, el campo, el archivo y el primer lugar, y no se escribe nada de ese paso; quedan los resultados hasta el último paso escrito completo, y el VTK final es una copia del de ese paso (si no hay VTK de ese paso, no queda ninguno, tampoco el de una corrida anterior). `NaN` donde la magnitud no aplica (una celda de otro tipo, una variable que el material no tiene) no es un error.

### Historia de la respuesta: `history`

Registra, en cada paso convergido, las magnitudes que se declaran, en un archivo CSV (`<file_name>_historia.csv`, o el de `file`) con las columnas `step`, `factor` y las declaradas. Sirve para la curva carga–desplazamiento de un análisis no lineal:

```yaml
output:
  file_name: viga
  results:
    frequency: {at: [0.05, 0.125, 0.25, 1.0]}
  history:
    columns:
      - {name: flecha, displacement: {group: Carga, dof: uy}, scale: -1}
      - {name: P, reaction: {group: Carga, dof: uy}, scale: -1}
```

| Magnitud | Qué registra |
|---|---|
| `displacement` | el desplazamiento `dof` de los nodos del selector; `reduce`: `mean` (por omisión), `min` o `max` |
| `reaction` | la suma de las reacciones `dof` de los nodos del selector, que deben tener ese grado de libertad prescrito (apoyo o desplazamiento impuesto; con etapas, en el nivel raíz o en alguna etapa); sólo en análisis estáticos, también por etapas si ninguna es en el tiempo |
| `energy` | `external_work`, `elastic` o `dissipated` (abajo); sólo en análisis estáticos, también por etapas si ninguna es en el tiempo |
| `element` | esfuerzo, deformación, variable interna o fuerza interna de un elemento o conjunto de elementos (abajo) |

El selector de nodos es uno de `node: id`, `nodes: [ids]`, `group: nombre` (grupo físico de Gmsh) o `at: [x, y]` (los nodos a una distancia ≤ `tol`, 1e-6 por omisión). `scale` multiplica el valor (p. ej. −1 para dar positiva una carga hacia abajo). El archivo se escribe fila a fila: un análisis interrumpido conserva lo calculado.

**Con etapas** (`stages`), la historia lleva además la columna `stage`, el número de la etapa (desde 1), y `factor` es el λ de cada etapa, que vuelve a empezar en 0. La reacción usa la carga aplicada del paso, la constante de las etapas anteriores más λ veces la de la etapa; en una etapa en la que el grado de libertad todavía está libre, la celda queda vacía (no hay apoyo; las figuras dejan un hueco). El trabajo externo se acumula de una etapa a otra. Si alguna etapa es en el tiempo, las reacciones, las energías y las fuerzas internas de marco con carga distribuida en alguna etapa son un error al crear la salida. `step`, `stage` y `factor` no pueden ser nombres de columna.

**Energías.** En equilibrio, la fuerza que las cargas y los apoyos ejercen sobre la estructura es la fuerza interna $\mathbf F_{int}(\mathbf U)$, así que:

- trabajo externo, `external_work`: $W_n = W_{n-1} + \tfrac12(\mathbf F_{int,n} + \mathbf F_{int,n-1})\cdot(\mathbf U_n - \mathbf U_{n-1})$, por la regla del trapecio entre pasos convergidos. Incluye el trabajo de los desplazamientos impuestos;
- energía elástica recuperable, `elastic`: $E_n = \tfrac12\,\mathbf U_n\cdot\mathbf F_{int,n}$;
- energía disipada, `dissipated`: $D_n = W_n - E_n$.

$E = \tfrac12\,\mathbf U\cdot\mathbf F_{int}$ es la energía que se recupera al descargar hasta el origen sólo si todos los materiales descargan por la secante: los elásticos, los de daño (también la banda de grieta) y las cohesivas de daño. Con plasticidad, concreto con deformación residual o secciones por fibras, `elastic` y `dissipated` son un error; `external_work` sí está disponible. En la banda de grieta, $D$ al final de la separación es $G_f$ por el área de la grieta: es la comprobación de su objetividad.

Los elementos de interfaz del bloque `interfaces` entregan su propia energía almacenada, la de su ley integrada sobre la cara ($\sum_g w_g\,\psi_g$), en lugar de $\tfrac12\,\mathbf u_e\cdot\mathbf f_e$: con contacto, la holgura inicial y la fricción no cumplen la condición de la secante. Así $E$ es la energía de penalización y de adherencia, y $D$ incluye la disipada por fricción.

Los elementos de desplazamientos grandes (`Truss2DCorot`, `Truss3DCorot`, `Cable2DCorot`, `Cable3DCorot` y `Frame2DEulerCorot`) también entregan la suya, la de su deformación en sus propios ejes: $\tfrac12\,\sigma\,\varepsilon\,A\,L_0$ en barras y cables, $\tfrac12\,(N\,\Delta l + M_1\,\bar\theta_1 + M_2\,\bar\theta_2)$ en el marco. $\tfrac12\,\mathbf u_e\cdot\mathbf f_e$ contaría además su movimiento de cuerpo rígido: en una barra con $\varepsilon = 10^{-3}$ girada 90° daría 1001 veces su energía. Sin giro las dos cifras coinciden. Un modelo con fuerzas internas en $\mathbf U = \mathbf 0$ (cables pretensados, también si se equilibran entre sí con puntales comprimidos, como en una tensegridad) no admite `elastic` ni `dissipated`: el trabajo externo empieza en cero y la energía almacenada no.

**Error del trapecio en un cambio brusco.** $W$ se integra con la regla del trapecio entre pasos convergidos. Un paso en el que la rigidez cambia de golpe (una interfaz que se cierra o empieza a deslizar dentro del paso) añade a $W$ un error que aparece como disipación, aunque no la haya: si un contacto sin fricción se cierra a mitad del paso, el paso entero cuenta la rigidez del contacto. El error baja con el tamaño del paso y es nulo si el cambio cae justo en un paso. Para leer $D$ cerca de esos cambios, use pasos pequeños.

**Error del trapecio con giros grandes.** Con elementos que giran, la fuerza cambia de dirección dentro de cada paso y el error del trapecio también aparece como disipación. En una barra elástica que gira $\Delta\theta$ por paso mientras se estira hasta $\varepsilon$, la disipación espuria es $\Delta\theta^2/(2\varepsilon)$ veces la energía almacenada: con 1.8° por paso y $\varepsilon = 10^{-3}$, el 49 %; con $\varepsilon = 10^{-2}$, el 4.9 %. Baja con el cuadrado del paso. Para leer $D$ con giros grandes, use pasos con $\Delta\theta^2$ mucho menor que $2\varepsilon$.

**Energías por zona.** Con `elements` (un selector de elementos como los de abajo: `id`, `ids`, `group` o `where`), la energía se restringe a esos elementos:

```yaml
history:
  columns:
    - {name: D, energy: dissipated}
    - {name: D_banda, energy: dissipated, elements: {where: "abs(x - 250) < 20"}}
    - {name: D_carga, energy: dissipated, elements: {group: Apoyo_carga}}
```

Con la fuerza interna de cada elemento $\mathbf f_e = \int_{\Omega_e}\mathbf B^\top\boldsymbol\sigma\,d\Omega$, $W$ suma $\tfrac12(\mathbf f_{e,n} + \mathbf f_{e,n-1})\cdot(\mathbf u_{e,n} - \mathbf u_{e,n-1})$ sobre los elementos de la zona (el trabajo que recibe su material, $\int\!\!\int\boldsymbol\sigma : d\boldsymbol\varepsilon\,dV$), $E = \tfrac12\sum_e \mathbf u_e\cdot\mathbf f_e$ y $D = W - E$. Las zonas de una partición del modelo suman sus energías. Sirve para comprobar la energía de la banda ($G_f$ por el área) por separado de la disipada bajo la carga. Con sólidos de desplazamientos grandes (los `<Padre>TL`, Lagrangiano total), la fuerza interna es $\mathbf f_e = \int_{\Omega_0}\mathbf B_L(\mathbf F)^\top\mathbf S\,d\Omega_0$ y la energía almacenada de cada elemento $E_e = \sum_g \tfrac12\,\mathbf S:\mathbf E\,dV_0$ (segundo esfuerzo de Piola-Kirchhoff y deformación de Green-Lagrange): un giro rígido no le da trabajo ni energía a la zona. El trabajo se integra con la regla del trapecio en cada paso: si la zona gira y se deforma en un mismo paso, su energía disipada tiene un error que crece con el cuadrado del giro por paso (en un voladizo que gira 71,5° en la punta, el 18 % de la energía de la zona con 4 pasos, el 1,1 % con 16 y el 0,07 % con 64). Con giros grandes, use pasos pequeños si lee la energía disipada por zona. Sólo sólidos isoparamétricos y elementos de interfaz (con `elements: {interface: <nombre>}`, la energía de una interfaz: la disipada por fricción en un contacto, la de fractura en una grieta cohesiva); con `elastic` y `dissipated`, materiales que descargan por la secante o interfaces. Separa por zona, no por mecanismo dentro de un mismo punto (agrietamiento frente a aplastamiento).

**Magnitudes de elemento.** `element` declara la magnitud en `var` y, opcionalmente, un selector:

```yaml
history:
  columns:
    - {name: D, energy: dissipated}
    - {name: d_max, element: {where: "abs(x - 1000) < 50", var: damage, reduce: max}}
    - {name: sxx, element: {id: 1234, var: stress, component: xx}}
    - {name: M_emp, element: {id: 1, var: M, end: i}}
```

| `var` | Qué registra |
|---|---|
| `stress`, `strain` | con `component`: `xx`, `yy`, `zz`, `xy`, `yz`, `xz` (Voigt del proyecto; la deformación angular es $\gamma$), `mises` (sólo esfuerzo) o `max_principal`; en cada punto de integración. En 2D, `zz` del esfuerzo es el fuera del plano (no nulo en deformación plana). En los sólidos de desplazamientos grandes (`<Padre>TL`) son el esfuerzo de Cauchy y la deformación de Almansi, en ejes globales de la configuración deformada |
| `pk2_stress`, `green_lagrange_strain` | como `stress` y `strain`: el segundo esfuerzo de Piola-Kirchhoff y la deformación de Green-Lagrange, en ejes de la configuración inicial, en los sólidos `<Padre>TL`; en los demás, iguales a `stress` y `strain` |
| una variable interna | una variable escalar del material (`damage`, `kappa`, `alpha`...), en cada punto de integración |
| `N`, `V`, `M` (2D); `N`, `Vy`, `Vz`, `T`, `My`, `Mz` (3D) | la fuerza interna de un elemento de marco o barra en el extremo `end: i` o `j`, o en un punto del elemento `at:` (fracción de la longitud desde el nodo i, entre 0 y 1; por equilibrio del tramo con la carga a lo largo del elemento), con la convención de signos de las fuerzas internas y descontada la carga distribuida. `at` sólo en análisis estáticos y no en las armaduras cuadráticas |
| `jump`, `traction` | el desplazamiento relativo o la tracción de un elemento de interfaz, en ejes locales, con `component`: `n`, `s` (2D) o `n`, `s1`, `s2` (3D); en la adherencia de una barra, `s` (deslizamiento y esfuerzo de adherencia). `jump` con `component: n` es la holgura actual, $g_0 + \Delta u_n$ (positiva abierta). La tracción es la que actúa sobre la cara A: en contacto, $t_n = -p_N \le 0$ |

Las variables internas de una ley de interfaz (`contact_pressure`, `slip_accumulated`, `status`, `damage`…) se piden con su nombre, como las de un material.

```yaml
history:
  columns:
    - {name: p_max, element: {interface: apoyo, var: contact_pressure, reduce: max}}
    - {name: abre, element: {interface: grieta, var: jump, component: n, reduce: max}}
```

El selector es `id`, `ids: [...]`, `group` (los elementos con todos sus nodos en el grupo físico), `where` (una condición sobre el centro del elemento, como las de las mallas por bloques) o `interface: <nombre>` (los elementos de una interfaz del bloque `interfaces`); sin selector, todos los elementos que tienen esa magnitud. `reduce` combina los valores de todos los puntos de integración (o elementos) seleccionados: `mean` (por omisión), `min` o `max`. Los valores son los del estado con que el análisis equilibró el paso.

### Figuras: `plots`

Solidum dibuja las figuras de un reporte con los resultados que acaba de escribir: la malla, las deformadas coloreadas por un campo y las curvas de la historia. Se declaran en `output.plots` y se escriben al terminar el análisis, junto al YAML:

```yaml
output:
  file_name: viga
  results:
    frequency: {at: [0.1, 0.25, 1.0]}
  history:
    columns:
      - {name: flecha_mm, displacement: {group: Carga, dof: uy}, scale: -1}
      - {name: P_N, reaction: {group: Carga, dof: uy}, scale: -1}
  plots:
    - {type: mesh, file: viga_malla}
    - {type: mesh, file: viga_entalla, zoom: [900, 1100, 0, 200]}
    - {type: deformed, file: viga_deformada, at: [0.1, 0.25, 1.0], field: Internal_State,
       field_label: daño, label_column: flecha_mm}
    - {type: curve, file: viga_curva, x: flecha_mm, y: P_N,
       xlabel: "flecha (mm)", ylabel: "carga (N)"}
```

| `type` | Figura | Claves |
|---|---|---|
| `mesh` | la malla sin deformar, con los apoyos, los desplazamientos impuestos, las fuerzas nodales y las cargas a lo largo de las barras y los marcos | `zoom`, `markers` (por omisión `true`) |
| `deformed` | la deformada, un panel por instante | `at` (factores de carga, o `final`; por omisión `[final]`), `field`, `field_label`, `scale` (`auto` o un número), `limits` ([mín, máx] de la escala de color), `edges` (`auto`, `true` o `false`), `zoom`, `label_column`, `show_undeformed` |
| `curve` | columnas de la historia | `x`, `y` (una columna o una lista), `compare` (otros YAML), `labels`, `xlabel`, `ylabel`, `reference` (curvas o bandas externas), `xlim`, `ylim` ([mín, máx]), `xscale`, `yscale` (`linear` o `log`) |
| `diagram` | el diagrama de una fuerza interna de barras y marcos 2D sobre la estructura sin deformar, un panel por instante | `var` (`M`, `V` o `N`, obligatorio), `at` (factores de carga, o `final`; por omisión `[final]`), `scale` (`auto` o la longitud del dibujo por unidad de la fuerza interna), `zoom`, `reference` (valores externos a lo largo de los elementos) |

Todas admiten `file` (`.png` por omisión, `.pdf` o `.svg`) y `title`; `deformed`, `curve` y `diagram` admiten además `stage` (abajo). Detalles:

- **Figuras de una perturbación.** Con `stage: <etapa>`, la figura es de la rama de esa etapa, la que escribe sus archivos propios `<modelo>_<etapa>…` (sección «Análisis por etapas»): lee sus instantes, su historia y sus diagramas, y `at` da los factores de la rama (0, el estado de la etapa que continúa; 1, el perturbado; en una perturbación estática no hay otros) o sus tiempos, en una rama en el tiempo. La figura pide esos instantes a la rama, que los escribe aunque `results.frequency` no los incluya: la frecuencia está en los factores de la línea principal. Sin `stage`, la figura es de la línea principal. La etapa se comprueba al leer el archivo (y en `solidum-post`): tiene que ser una perturbación con archivos propios, y estática si la figura es un `diagram`. Con `compare`, cada modelo aporta la historia de su etapa del mismo nombre. Por ejemplo, la deformada y el flector de una carga lateral sobre el estado P-Δ:

  ```yaml
  stages:
    - {name: carga, loads: {...}, solver: {type: NonlinearSolver, num_steps: 10}}
    - {name: lateral, loads: {...}, solver: {type: LinearSolver}}
  output:
    results: {frequency: {at: [1.0]}}
    plots:
      - {type: deformed, file: marco_lateral, stage: lateral, at: [0, 1]}
      - {type: diagram, file: marco_lateral_M, var: M, stage: lateral}
  ```

- `mesh` dibuja las cargas a lo largo de las barras y los marcos (cargas de línea, peso propio, fuerza de cuerpo) con flechas que llegan al elemento y su valor máximo por unidad de longitud **del elemento** (una carga proyectada de 2 kN/m sobre un faldón a 30° se rotula 1.732), y como «fuerzas nodales» lo que queda en los nodos: las cargas puntuales y, en los sólidos, las fuerzas nodales de las tracciones y del peso propio (los momentos nodales no se dibujan todavía). Son las cargas nominales (factor 1; con etapas, las de la última etapa estática, que incluyen las de las anteriores). Para ello Solidum escribe `<nombre>_cargas.csv` cuando el YAML pide una figura `mesh` (capítulo de post-proceso); con resultados escritos antes de esa versión, la figura dibuja la fuerza nodal aplicada del VTK, que incluye las equivalentes de las cargas repartidas.
- `diagram` dibuja cada elemento con su diagrama perpendicular al eje, a partir del archivo de diagramas (capítulo de post-proceso), que Solidum escribe en los instantes que pide la figura aunque `results.diagrams` no lo declare; sólo en análisis estáticos. El **flector se dibuja del lado de la fibra en tracción** (decisión del usuario del 2026-11-27): en una viga apoyada con carga hacia abajo, la parábola queda debajo de la viga; en un marco, por fuera de los nudos que se traccionan por fuera. Por eso sus valores se rotulan sin signo: el lado lo da. `N` y `V` se rotulan con su signo y sus positivos se dibujan hacia arriba en las barras horizontales y hacia la izquierda en las verticales. Nada depende de cómo se numeren los nodos de cada elemento. Se rotulan los valores en los extremos de cada elemento y sus extremos interiores (el flector máximo o mínimo del claro, donde el cortante se anula, aunque sea menor que el de los apoyos), de mayor a menor y sin encimarse: un rótulo que tocaría a otro ya puesto se omite; con muchos elementos, sólo los tres mayores. Cada rótulo sale del diagrama hacia afuera (en los extremos, también hacia el interior del elemento), así que no lo cruza ninguna barra; el mismo valor en el nudo común de dos elementos colineales se rotula una vez. `scale: auto` dibuja el mayor valor como el 12 % del tamaño del modelo.
- `diagram` con `reference` superpone valores externos (abajo).
- `deformed` toma, para cada factor de `at`, el instante escrito más cercano: los instantes se piden en `results.frequency`. `field` es un campo del VTK por celda (`Internal_State`, la variable interna principal del material —el daño en los de daño—; `Von_Mises`; `Sigma_XX`...) o `displacement` (magnitud del desplazamiento); los campos con signo usan una escala de color divergente centrada en cero. `scale: auto` dibuja el mayor desplazamiento como el 5 % del tamaño del modelo, salvo en los modelos con elementos de desplazamientos grandes (los `<Padre>TL` y los corrotacionales), que se dibujan a escala real: amplificar dibujaría un giro como un estiramiento inexistente. `label_column` rotula cada panel con el valor de esa columna de la historia en ese instante (p. ej. la flecha). `edges: auto` dibuja los bordes de los elementos hasta 3000 elementos. Las barras y los marcos se colorean por el campo como los sólidos, con un borde oscuro, y `show_undeformed: true` dibuja su configuración inicial en línea discontinua. Cada elemento de línea se dibuja recto entre sus nodos (la cuerda), con un color por elemento.
- `curve` con `compare` añade las mismas columnas de otros modelos ya resueltos (sus historias se buscan con su propio `output.file_name`): es la figura de un estudio de malla.
- `curve` con `reference` superpone datos externos (abajo).
- En `deformed`, las celdas cuyo material no tiene el campo (p. ej. el acero elástico en un campo de daño) se dibujan en gris.
- **Se comprueban al leer el archivo**, antes de calcular, y una figura mal declarada es un error con el código 2: una columna de `x`, `y` o `label_column` que no está en la historia (las declaradas, `step`, `factor` y, con etapas, `stage`), un número de `labels` que no es el de curvas, más de 8 curvas, un archivo de `reference` que no existe, no es un CSV numérico o no tiene las columnas pedidas, un `field` que no es un campo del VTK de este modelo, instantes numéricos en `at` con `frequency: last_step` (sólo se escribe el final), una deformada sin `Displacements` en `nodal_results`, una malla 3D, un diagrama de una fuerza interna que los elementos del modelo no dan, de elementos que no están en el archivo de diagramas o con posiciones fuera de ellos, o en un análisis que no es estático. Se comprueban al dibujar, después de calcular, sólo los modelos de `compare`: sus resultados son de otra corrida.
- Las figuras se regeneran sin volver a calcular con `solidum-post modelo.yaml` (o `python -m solidum.post modelo.yaml`; por ejemplo, tras cambiar una ventana o un rótulo). `solidum-post` comprueba lo que no necesita el modelo (columnas, referencias, rótulos e instantes) con las mismas reglas y el código 2; lo que sólo falla al dibujar da el código 3. Si una figura falla al terminar el análisis, el error se registra y los resultados quedan escritos.
- Mallas 2D; las 3D, todavía no. Requiere matplotlib (`pip install matplotlib`).

**Referencias externas en `curve`.** `reference` superpone datos que no salen de Solidum (un ensayo, la curva de otra publicación) en tinta neutra, debajo de las curvas de Solidum, que conservan sus colores:

```yaml
- type: curve
  x: delta_mm
  y: P_N
  xlim: [0, 1.0]
  reference:
    - {file: petersson_ensayo.csv, x: d, y: P, scale: [1, 1000], label: "Ensayo", style: markers}
    - {file: envolvente.csv, x: d, y: [P_min, P_max], label: "Envolvente experimental"}
    - {points: [[0.0, 0.0], [0.05, 750.0]], label: "Pico publicado"}
```

`file` es un CSV con encabezado (separador coma, punto y coma o tabulador; ruta relativa al YAML; una celda vacía deja un hueco). `y` es una columna (curva) o `[mínimo, máximo]` (banda gris). `points` da los puntos en el propio YAML: `[x, y]` para una curva, `[x, y_min, y_max]` para una banda. `scale: [sx, sy]` convierte las unidades (en el ejemplo, kN a N); `style` es `line` (por omisión) o `markers`.

**Referencias externas en `diagram`.** `reference` superpone valores a lo largo de los elementos que no salen de Solidum (una solución cerrada, otro programa), con la escala y del lado del diagrama, en tinta neutra:

```yaml
- type: diagram
  var: M
  reference:
    - {file: momentos_analiticos.csv, label: "Estática"}   # element, s, M
    - {file: otro_programa.csv, value: Mz, position: xi, scale: [1, 1000], style: markers}
    - {points: [[2, 0.0, -48750.0], [2, 2.5, 11628.1]], label: "Tres momentos"}
```

El CSV lleva la columna `element`, la posición a lo largo del elemento y el valor: la posición es `s` (por omisión: la distancia desde el nodo i, como en el archivo de diagramas) o `xi` (`position: xi`, fracción de la longitud); el valor, la columna de `value` (por omisión, la de `var`). `points` da `[elemento, posición, valor]` en el propio YAML. `scale: [factor de la posición, factor del valor]`. Un elemento que no está en el archivo de diagramas, o una posición fuera del elemento, es un error. El archivo de diagramas de otro modelo sirve directamente como referencia.

`log_level` fija el nivel del registro durante el análisis (`run_yaml`, `load_yaml(...).solve()` y `examples/ejecutar_yaml.py`): `WARNING` deja sólo avisos y errores. Al terminar, `run_yaml` vuelve al nivel que tenía la aplicación. Un nivel desconocido es un error de validación.
