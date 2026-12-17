# ADR 0038 — Energías y magnitudes de elemento en la historia de la salida

- **Estado**: aceptado (2026-11-11)
- **Fecha**: 2026-11-11
- **Alcance**:
  - `solidum/utils/output_writer.py`: columnas `energy` y `element` de `output.history`;
  - `solidum/core/material.py`, `solidum/core/interface_material.py`: contrato `SECANT_UNLOADING`, declarado por los materiales elásticos, de daño y las cohesivas de daño;
  - `solidum/entry.py`: el escritor recibe la carga aplicada sin convertir (con sus cargas equivalentes por elemento).

## Contexto

La historia de la respuesta (ADR 0036) registraba desplazamientos y reacciones. La validación de los modelos de concreto necesita además la **energía disipada**, cuya comprobación central en la banda de grieta es `D = G_f·A`, y el **estado de los elementos** a lo largo del análisis: el daño en la zona de fisuración, el esfuerzo en una sección, las fuerzas internas de un marco. Hasta ahora esas cantidades se calculaban aparte, con scripts sobre la curva carga–desplazamiento. Los programas generales las dan como salida de historia: las energías `ALLWK`, `ALLSE` y `ALLDMD` y las variables de elemento de Abaqus.

## Decisión

1. **Energías** (`energy: external_work | elastic | dissipated`), sólo en análisis estáticos sin etapas (los mismos en que se registra la reacción). *Ampliado el 2026-11-27 (ADR 0036, «Ampliación del 2026-11-27»): también por etapas si ninguna es en el tiempo; el trabajo externo se acumula de una etapa a otra.* En equilibrio, la fuerza que el exterior (cargas y apoyos) ejerce sobre la estructura es `F_int(U)`, así que:
   - trabajo externo `W_n = W_{n−1} + ½ (F_int,n + F_int,n−1)·(U_n − U_{n−1})` (trapecio entre pasos convergidos; incluye el trabajo de los desplazamientos impuestos);
   - energía elástica recuperable `E_n = ½ U_n·F_int,n`; *ampliado por el ADR 0043 §5 (2026-11-26)*: `E_n = Σ_e E_e`, con `½ u_e·f_e` salvo en los elementos que entregan su energía almacenada (`Element.stored_energy`: las interfaces, `Σ_g m_g·ψ_g` de su ley, que cubre la fricción y la holgura inicial); sin interfaces es la misma cifra;
   - energía disipada `D_n = W_n − E_n`.

   `E = ½ U·F_int` es la energía que se recupera al descargar hasta el origen sólo si **todos** los materiales descargan por la secante (`σ = C_s·ε`): elásticos, daño, cohesivas de daño. Lo declaran con `SECANT_UNLOADING = True`; si algún material no lo declara (plasticidad, concreto con deformación residual, secciones por fibras) o hay fuerzas internas en `U = 0` (cables pretensados), pedir `elastic` o `dissipated` es un error al crear el escritor, y `external_work` sigue disponible.
2. **Magnitudes de elemento** (`element: {var, ...}`), en cualquier análisis:
   - `var: stress` o `strain` con `component`: una componente Voigt del proyecto (`xx`, `yy`, `zz`, `xy`, `yz`, `xz`; `zz` del esfuerzo en 2D es el fuera del plano del material), `mises` (esfuerzo) o `max_principal`; por punto de integración;
   - una variable interna escalar del `STATE_SCHEMA` del material (`damage`, `kappa`, `alpha`...), por punto de integración;
   - una fuerza interna de un elemento estructural 1D (`N`, `V`, `M`, `Vy`, `Vz`, `T`, `My`, `Mz`) en el extremo `end: i | j`, con la convención de Reglas §5 y la carga equivalente de la carga distribuida descontada (escalada por el factor de carga; sólo en análisis estáticos si hay carga distribuida).

   Selector: `id`, `ids`, `group` (elementos con todos sus nodos en el grupo físico) o `where` (condición sobre el centro del elemento, con el compilador de condiciones del ADR 0037); sin selector, todos los elementos que tienen esa magnitud. `reduce`: `mean` (por omisión; media de los puntos de integración o de los elementos), `min` o `max`.
3. **Estado leído, no recalculado.** El esfuerzo y las variables internas se leen del estado confirmado del paso (el que usó el análisis), por arreglos en los elementos del ensamblaje por lotes; no se vuelve a evaluar el material, lo que con IMPL-EX daría otro esfuerzo. En el análisis lineal, que no confirma el estado, se leen del de prueba que deja el ensamblaje en `U`. La deformación se calcula como `B·u`.

## Alternativas descartadas

- **Energía elástica por punto de integración** (`½ σ:ε^e` con la deformación elástica de cada material). Exige que cada material exponga su deformación recuperable; para los materiales de la secante coincide con `½ U·F_int`. Se adoptará cuando una validación con plasticidad lo pida, extendiendo el contrato.
- **Recalcular el estado en el callback.** Con IMPL-EX y con el estado ya confirmado, el material extrapolaría de nuevo; el estado guardado es el que equilibró el paso.
- **Variables de elemento por número de punto de integración.** El orden de los puntos depende de la regla; la reducción (media, mínimo, máximo) sobre un selector cubre los casos de validación sin depender de él.

## Consecuencias

- La comprobación `D/(G_f·A)` de la banda de grieta sale de la salida estándar: en la barra de objetividad por el YAML (Quad4, Δ = 10 mm), `D/(G_f·A) = 0.998`.
- Un material nuevo que descargue por la secante debe declarar `SECANT_UNLOADING = True` para admitir las energías elástica y disipada; por omisión no las admite.
- Las energías en etapas y en dinámica (cinética, amortiguamiento) quedan para cuando se necesiten. *Las de las etapas estáticas, hechas el 2026-11-27 (ADR 0036); las de dinámica siguen pendientes.*

## Ampliación (2026-11-25): energías por zona

4. **`energy` con `elements: {id | ids | group | where}`**: las mismas tres energías restringidas a un conjunto de elementos, con la fuerza interna de cada elemento `f_e = Σ_g w_g·detJ_g·s·B_gᵀσ_g` (`s`, el espesor en 2D) evaluada con los esfuerzos del estado que equilibró el paso (§3): `W_n = W_{n−1} + ½ Σ_e (f_e,n + f_e,n−1)·(u_e,n − u_e,n−1)` (el trabajo que recibe el material de la zona, `∫∫σ:dε dV`; para todo el modelo, el trabajo externo), `E_n = ½ Σ_e u_e,n·f_e,n` y `D_n = W_n − E_n`. Las energías de las zonas de una partición suman las del modelo (prueba con espesor ≠ 1). Sólo sólidos isoparamétricos (cinemática compilada, fuerza interna `∫Bᵀσ`; los marcos y los elementos con estado propio son un error) y, para `elastic` y `dissipated`, materiales de la zona con `SECANT_UNLOADING`. *Ampliado por el ADR 0043 §5 (2026-11-26)*: también elementos de interfaz (`f_e = G_e·t_e` con `G_e = [m_g·(W·R·B)_gᵀ]`), cuya energía almacenada es la de su ley. *Ampliado por el ADR 0046, punto 7 (paso 3, 2026-12-17)*: la `G_e` fija sólo vale con cinemática lineal; los sólidos de cinemática no lineal (Lagrangiano total) toman `f_e = Σ_g B_L(F)ᵀ·S·dV₀` y `E_e = Σ_g ½·S:E·dV₀` de su `nodal_forces` y su `stored_energy`.

Separa la energía por **zona** (la banda de grieta frente al concreto bajo la carga), no por **mecanismo** en un mismo punto (agrietamiento frente a aplastamiento con d⁺ y d⁻ a la vez): esa separación exige definir la disipación de cada mecanismo en cada material, que es una decisión física (con ν ≠ 0 el modelo 2 no deriva de un potencial; Reglas §3) y queda para el usuario.

## Enmienda (2026-11-29): energía de los elementos geométricamente no lineales

**Defecto corregido** (hallado por `arquitecto-solidum` en el inventario de la no linealidad geométrica, `informes/arquitecto/inventario_pequenas_deformaciones_2026-11-29.md`). `E = ½·U·F_int` suma `½·u_e·f_e` por elemento, y en un elemento corrotacional `u_e` incluye su movimiento de cuerpo rígido: con giros grandes ya no es su energía. *Medido*: en una `Truss2DCorot` elástica con ε = 1e-3, `½·u_e·f_e` vale 1.15 veces la energía `½·EA·L₀·ε²` con 1° de giro, 16 con 10°, 1001 con 90° y 2001 con 180°; en un voladizo de 10 `Frame2DEulerCorot` con carga en la punta hasta `PL²/EI = 10` (la punta gira 82°), la energía disipada salía −1.25 veces el trabajo externo (negativa: la «elástica» era ½·P·v, 2.26 veces la almacenada), y en una armadura elástica de dos barras con giros de 4.9°, +6.4 %. La salida lo aceptaba sin aviso.

**Decisión** (usuario, 2026-11-29, «la 1»: corregirlo antes de la no linealidad geométrica de los sólidos). Se conserva la definición de §1, `E_e = ½∫σ:ε dV`, pero con la deformación del propio elemento: cada elemento con `GEOMETRICALLY_NONLINEAR` entrega su energía por `Element.stored_energy` como `½·q·v`, sus fuerzas por sus deformaciones en sus propios ejes:

- barras y cables corrotacionales (`Truss2DCorot`, `Truss3DCorot`, `Cable2DCorot`, `Cable3DCorot`): `½·σ·ε·A·L₀ = ½·N·(l − L₀)`; en un cable pretensado incluye el alargamiento inicial;
- `Frame2DEulerCorot`: `½·(N·Δl + M₁·θ̄₁ + M₂·θ̄₂)` en el sistema básico; con sección, `½·Σ_g w_g·L₀·s_g·e_g`.

`σ`, `N`, `M` y `s_g` se leen del estado que equilibró el paso (§3), sin evaluar el material. Con cinemática lineal (sin giro) `½·q·v = ½·u_e·f_e`: los modelos sin desplazamientos grandes dan la misma cifra que antes. La regla de admisión de §1 no cambia: fuera de las interfaces, `elastic` y `dissipated` siguen exigiendo materiales con `SECANT_UNLOADING`, y las secciones por fibras y las fuerzas internas en `U = 0` (cables pretensados) siguen siendo un error, ahora comprobadas también por elemento (abajo).

**Contrato** (ADR 0043 §5): la pareja pasa a ser `stored_energy(U_global, trial)` y `nodal_forces(U_global, trial)`; `nodal_forces` recibe ahora `U_global`, porque en un elemento que gira `f_e` depende del eje corriente (las interfaces lo ignoran: su `G_e` es fija).

**Fuerzas internas en `U = 0`, por elemento.** La regla de §1 se comprobaba con `F_int(0)`, el total. En una tensegridad (cables pretensados y puntales comprimidos que se equilibran entre sí) `F_int(0) = 0`, pero cada elemento guarda energía: con `½·q·v` la disipada salía `−E(0)` desde el primer paso (hallazgo 1 del teórico: `D = −120.24 = −E₀`; con `½·U·F_int` salía 0 porque no veía `E₀`). La salida comprueba ahora también la mayor `|f_e(0)|` de los elementos geométricamente no lineales que entregan su energía, con el mismo umbral; es la misma regla aplicada a cada elemento. Medir las energías desde el estado pretensado (`D = W − (E − E(0))`) sería una definición nueva y la decide el usuario si la pide.

**Error del trapecio con giros grandes** (hallazgo 3 del teórico, *calculado* y *medido*): `W` integra `F_int·dU` con el trapecio, cuyo error es `O(ΔU²)` pero con una constante grande cuando la fuerza gira: en una barra elástica que gira `Δθ` por paso mientras se estira hasta ε, `(W − E)/E = Δθ²/(2ε)` (con 1.8° por paso y ε = 1e-3, un 49 % de disipación espuria; con ε = 1e-2, 4.9 %). No es de esta enmienda sino de `W`; está en el manual de usuario junto a la nota del trapecio.

**Abierto, para el usuario** (hallazgo 2 del teórico): con `LinearSolver` y elementos corrotacionales la salida evalúa la `F_int` no lineal en la U lineal, que no está en equilibrio; en una armadura de dos barras con desplazamientos grandes, `D = −5 %` de `W` (antes 0 por construcción, pero ninguna de las dos cifras es la energía del modelo lineal). Con desplazamientos pequeños no se nota. Avisar o documentar es una decisión de uso (Reglas §3, segunda pregunta).

**Pruebas**: `tests/test_corot_stored_energy.py` (los cinco elementos estirados y girados hasta 180° frente a la forma cerrada, el camino con sección, estado de prueba frente a confirmado en barras y marco, el cable pretensado, el voladizo de Mattiasson y una armadura de dos barras elásticas sin disipación desde el YAML, el rechazo del cable pretensado anclado y de la tensegridad; 36 de las 37 primeras fallaban con la fórmula anterior, y la que pasa es la que comprueba que la plasticidad sigue siendo un error; 12/12 mutaciones en `informes/prototipos_2026-11-29/energia_corot/`). Verificación: `informes/teorico/verificacion_teorica_2026-11-29_energia_corot.md` («sí al commit, con cambios menores»; hallazgos 1, 3, 4 y 5 atendidos). Las energías por zona (§4) no cambian: ya sólo admiten sólidos isoparamétricos e interfaces.
