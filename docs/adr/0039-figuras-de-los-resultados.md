# ADR 0039 — Figuras de los resultados desde el YAML

- **Estado**: aceptado (2026-11-11)
- **Fecha**: 2026-11-11
- **Alcance**:
  - `solidum/post/` (nuevo): `plots.py` (`make_plots`, `validate_plots_block`, `ResultFiles`) y `__main__.py` (`python -m solidum.post modelo.yaml`);
  - `solidum/utils/output_writer.py`: valida `output.plots`, dibuja las figuras al terminar y escribe siempre el `.pvd` cuando hay VTK por instante;
  - `pyproject.toml`: grupo opcional `plot` (matplotlib), también en `dev`.

## Contexto

Con los ADR 0035 a 0038, un estudio de validación se declara entero en el YAML: la geometría o la malla, el análisis y la salida (curva de respuesta, energías, daño, VTK en los instantes elegidos). Faltaban las **figuras**: la malla, la deformada coloreada por un campo y las curvas. Se hacían con scripts propios de la IA fuera de Solidum, lo que el usuario no quiere (2026-11-11): Solidum debe usarse como lo usaría un usuario final, y el código externo sólo debe cubrir lo que Solidum no hace. Los programas generales traen su propio post-proceso gráfico (Abaqus/Viewer, el visor de ANSYS, las gráficas de FEAP).

## Decisión

1. **Las figuras se dibujan con los archivos que escribe Solidum**: el `.pvd` como índice de factor → VTK por instante, `<nombre>_final.vtu` y la historia CSV. No se usa el estado en memoria, así que las mismas figuras salen al terminar `python -m solidum modelo.yaml` o, sin volver a calcular, con `python -m solidum.post modelo.yaml`. El `.pvd` se escribe siempre que haya al menos un VTK por instante (antes, sólo con dos o más).
2. **`output.plots`**, una lista de figuras:
   - `mesh`: la malla sin deformar, con los apoyos y los desplazamientos impuestos (un grado de libertad restringido que se movió) y las cargas nodales;
   - `deformed`: la deformada en los instantes escritos más cercanos a los factores pedidos (`final`, el último), coloreada por un campo del VTK (por celda, por nodo, o `displacement`), un panel por instante con la misma escala de color; escala de la deformada automática (el mayor desplazamiento dibujado mide el 5 % del tamaño) o dada; ventana `zoom`; rótulo de cada panel con una columna de la historia;
   - `curve`: columnas de la historia, también de otros modelos (`compare`), para los estudios de malla.
3. **Colores** de la guía de visualización del proyecto, que es la paleta validada para daltonismo: curvas en el orden categórico fijo, con leyenda desde dos series; campos positivos (daño) con una rampa azul de un solo tono cuyo cero se funde con el fondo; campos con signo con la divergente azul–gris–rojo centrada en cero.
4. **Un fallo al dibujar no invalida el análisis**: al terminar `python -m solidum`, el error se registra y los resultados quedan escritos; las figuras se regeneran con `python -m solidum.post` tras corregir el YAML.
5. **Alcance**: mallas 2D (sólidos planos y elementos de línea en el plano), en PNG, PDF o SVG. Las 3D, no todavía (error claro).

## Alternativas descartadas

- **Dibujar desde el estado en memoria al terminar.** Obligaría a resolver de nuevo para cambiar una figura.
- **Delegar en ParaView.** El usuario no maneja ParaView; las figuras de un reporte deben salir del mismo flujo que el cálculo.
- **Dibujar en cada paso.** Las figuras se piden en unos pocos instantes; los VTK ya se escriben sólo en esos instantes (ADR 0036).

## Consecuencias

- Un reporte de validación sale de Solidum: geometría, malla, deformadas, curvas y comparación entre mallas. Fuera de Solidum queda redactar e interpretar.
- matplotlib pasa a ser dependencia opcional (`plot`) y de desarrollo; sin ella, `output.plots` da un error claro y el análisis no se ve afectado.
- Pendiente: figuras 3D, campos nodales suavizados (hoy cada celda lleva un valor) y figuras por etapa.

## Ampliación (2026-11-25): referencias externas y ejes de las curvas

6. **`curve` con `reference`**: curvas o bandas externas (un ensayo, otra publicación) superpuestas a la historia, de un CSV con encabezado (`file`, `x`, `y`: una columna para una curva o `[mínimo, máximo]` para una banda; separador `,`, `;` o tabulador; celda vacía = hueco) o en línea (`points: [[x, y], ...]` o `[[x, y_min, y_max], ...]`), con `label`, `style` (`line` o `markers`) y `scale: [sx, sy]` para las unidades. Se dibujan debajo y en tinta neutra (trazos distintos; bandas en gris claro): la paleta categórica queda para las curvas de Solidum y su orden no cambia. Ejes: `xlim`, `ylim` y `xscale`, `yscale` (`linear` o `log`).
7. **Celdas sin el campo** (`NaN` en el VTK: un campo que sólo tiene un material, ADR 0036 §7) en gris, distinto del cero de la rampa.

## Ampliación (2026-11-28): barras y marcos

Huecos de los reportes de validación de las cargas de línea (2026-11-27, 2D y 3D/corrotacional).

8. **Archivo de cargas y figura `mesh`.** La figura dibujaba como «cargas nodales» el vector `External_Forces` del VTK, que incluye las fuerzas nodales equivalentes de las cargas repartidas, y no dibujaba la carga repartida. Ningún archivo de la salida llevaba la carga a lo largo del elemento. Cuando el YAML pide una figura `mesh`, la salida escribe `<nombre>_cargas.csv` con las cargas nominales (factor 1; con etapas, las de la última etapa estática: la constante de las anteriores más la suya, porque una etapa en el tiempo no recibe su carga), una fila por dato y una columna por magnitud y unidad:
   - `kind: node`: `id` del nodo, `x, y, z`, `Fx, Fy, Fz`, `Mx, My, Mz`: la fuerza y el momento aplicados menos las equivalentes de las cargas a lo largo de los elementos de línea (cargas puntuales y fuerzas nodales de tracciones y fuerzas de cuerpo de los sólidos). La resta deja residuos de redondeo (1e-12 en un arco de siete barras, *medido*), que se anulan por debajo de `1e-10` veces la suma de los valores absolutos restados en ese grado de libertad: es el piso del redondeo de la resta, no una tolerancia física.
   - `kind: line`: `id` del elemento, `xi` (11 estaciones uniformes), `x, y, z` sobre la geometría de referencia, `qx, qy, qz`: la carga por unidad de longitud del elemento en globales, del polinomio de sus muestras (ADR 0044 §3): cargas de línea, peso propio y fuerza de cuerpo de barras y marcos. Un análisis en el tiempo recibe sólo las cargas nodales y no tiene filas `line`.

   La figura dibuja las filas `line` con flechas que llegan al elemento, la envolvente por sus colas y el valor máximo de cada elemento (en la estación más cercana al centro; un mismo texto no se repite a menos del 30 % del tamaño del modelo), y las filas `node` como «fuerzas nodales» (los momentos nodales, todavía no). Sin el archivo (resultados escritos antes), o con uno anterior al VTK final (de otra corrida: la salida sólo lo reescribe con la figura `mesh`), dibuja `External_Forces` como antes, con un aviso en el segundo caso. El encuadre se amplía para que los rótulos queden dentro de los ejes y, como eso achica la escala y acerca rótulos vecinos, una última pasada quita los que hayan quedado encimados, conservando los de mayor valor (el CI de Linux con Python 3.10 encimaba dos rótulos del flector de una viga continua, 2026-11-28; también en `diagram`). Se eligió un CSV y no un campo del VTK porque la carga varía a lo largo del elemento y un campo por celda la reduciría a un valor; y se escribe sólo con la figura, como el archivo de diagramas (ADR 0044 §5).
9. **Deformada de barras y marcos.** El segmento se colorea por el campo (antes, el color fijo dado al crear la colección no se sustituía por el del mapa) con un borde oscuro debajo, porque los valores bajos de la rampa son casi blancos; `show_undeformed` dibuja también la configuración inicial de los segmentos, en tinta neutra discontinua.
10. **`diagram` con `reference`**: valores externos a lo largo de los elementos (una solución cerrada, otro programa), de un CSV con `element`, la posición y el valor (`value`, por omisión la fuerza interna dibujada) o en línea (`points: [[elemento, posición, valor], ...]`), con la posición en `s` (como el archivo de diagramas) o `xi` (`position`), `scale: [factor de la posición, factor del valor]`, `label` y `style`. Se dibujan con la escala y la dirección del diagrama, en tinta neutra; la escala automática sigue saliendo sólo de los valores de Solidum. La posición se lleva a la geometría con las estaciones del archivo de diagramas, así que sirve también en los corrotacionales, donde `s` se mide sobre la cuerda deformada.
11. **Rótulos del diagrama hacia afuera**: cada rótulo sale del diagrama en la dirección de su valor y, en los extremos del elemento, además hacia su interior; así no cruza la barra ni la que llega al mismo nudo (antes, la viga tapaba el signo de un cortante de la columna). El mismo valor en el mismo punto del dibujo (dos elementos colineales en su nudo común) se rotula una vez.
