# Quad4TL — sólidos en Lagrangiano total (N1: giros y desplazamientos grandes, deformaciones pequeñas)

> Spec principal de la **familia** de sólidos en Lagrangiano total: la formulación (cinemática, forma débil, matrices, presión seguidora, salida) vale para los diez elementos `Tri3TL`, `Tri6TL`, `Quad4TL`, `Quad8TL`, `Quad9TL`, `Tet4TL`, `Tet10TL`, `Hex8TL`, `Hex20TL` y `Hex27TL`. Las otras nueve specs serán extensiones cortas de ésta (sólo lo que cambia: nodos, funciones de forma y cuadratura del elemento padre), como `Interface3D6` e `Interface3D8` frente a `Interface2D4`. Arquitectura: ADR 0046 (elementos, salida, energía, rango) y ADR 0047 (presión seguidora, por escribir antes del paso 4).
>
> Base: `informes/analisis/alcance_no_linealidad_geometrica_2026-11-29.md`, `informes/bibliotecario/busqueda_no_linealidad_geometrica_2026-11-29.md` y `informes/arquitecto/inventario_pequenas_deformaciones_2026-11-29.md`.

---

## Especificación física

### 0. Descripción general

- **Nivel N1** (decisión del usuario del 2026-11-29): giros y desplazamientos arbitrariamente grandes con **deformaciones pequeñas**. Referencias del orden de magnitud (*leído* por el bibliotecario): Abaqus AUG §22.1.1 limita la elasticidad lineal a deformaciones elásticas de menos del 5 %; Code_Aster U2.04.01 §5 da «menos de ≈ 5 %» para su formulación de pequeñas deformaciones. Ninguna de las dos es un límite de una formulación TL. Las deformaciones grandes (N2: hiperelásticos, plasticidad finita) quedan para un bloque aparte.
- **Formulación: Lagrangiano total en (E, S)** (decisión del usuario del 2026-11-29). Todo se escribe en la configuración de referencia $\Omega_0$, que no se actualiza nunca. El material recibe la deformación de Green-Lagrange $\mathbf E$ y devuelve el segundo esfuerzo de Piola-Kirchhoff $\mathbf S$ con la **misma firma** de pequeñas deformaciones (Bathe §6.6.1, p. 584: «cualquier descripción de material desarrollada para desplazamientos infinitesimales puede emplearse directamente… si se usan S y E», *leído*). Los 19 materiales de Solidum se reutilizan sin cambio.
- Cada elemento TL es el elemento padre (`Quad4`, …) con la misma interpolación, los mismos nodos y la misma cuadratura; sólo cambia la cinemática. Se elige en la malla con el nombre del elemento (`element: Quad8TL`), como `Truss2DCorot` frente a `Truss2D`.
- Con desplazamientos pequeños los resultados coinciden con los del padre a primer orden en $\lVert\nabla_0\mathbf u\rVert$; en $\mathbf u = \mathbf 0$ la rigidez es **exactamente** la del padre (§9).

### 1. Cinemática de desplazamientos

Interpolación isoparamétrica del padre, en la referencia:
$$\mathbf X(\boldsymbol\xi) = \sum_a N_a(\boldsymbol\xi)\,\mathbf X_a,\qquad \mathbf u(\boldsymbol\xi) = \sum_a N_a(\boldsymbol\xi)\,\mathbf u_a,\qquad \mathbf x = \mathbf X + \mathbf u.$$
Las coordenadas de los nodos son siempre las de referencia; la posición actual no se guarda.

### 2. Cinemática de deformaciones

Con $\nabla_0$ el gradiente respecto de $\mathbf X$:
$$\mathbf H = \nabla_0\mathbf u = \sum_a \mathbf u_a\otimes\nabla_0 N_a,\qquad \mathbf F = \mathbf I + \mathbf H,\qquad J = \det\mathbf F,$$
$$\mathbf E = \tfrac12(\mathbf F^\top\mathbf F - \mathbf I) = \tfrac12\,(\mathbf H + \mathbf H^\top + \mathbf H^\top\mathbf H).$$

- **Forma numérica obligatoria**: $\mathbf H$ se forma con $\nabla_0 N_a$ y $\mathbf u_a$, nunca como $\nabla_0\mathbf x - \mathbf I$ ni restando posiciones (lección del ADR 0007: el redondeo de restar coordenadas grandes crecía con $\lVert\mathbf X\rVert$ en los corrotacionales).
- **Voigt** (Reglas §5), con cortante *engineering*: 2D $[E_{11}, E_{22}, 2E_{12}]$; 3D $[E_{11}, E_{22}, E_{33}, 2E_{12}, 2E_{23}, 2E_{13}]$.
- **Deformación plana**: $F_{33} = 1$, $E_{33} = 0$, $J = \det\mathbf F_{2\times2}$.
- **Esfuerzo plano**: el material impone $S_{33} = 0$ como hoy impone $\sigma_{33} = 0$. El espesor se mantiene el de referencia, $t = t_0$: la variación de espesor es $O(\varepsilon)$ y se desprecia en N1 (hipótesis de nivel, *leído*: Code_Aster declara GREEN_LAGRANGE incompatible con esfuerzo plano en deformaciones grandes; dSN §13.3 pide iteración anidada para ellas).
- **Giro rígido**: si $\mathbf F = \mathbf R$ ortogonal, $\mathbf E = \mathbf 0$; si $\mathbf F = \mathbf R\mathbf U$, $\mathbf E = \tfrac12(\mathbf U^2 - \mathbf I)$ no depende de $\mathbf R$ (*calculado*).

### 3. Ecuación constitutiva

- $\mathbf S = \mathbf S(\mathbf E, \text{estado})$ y $\mathbb C_t = \partial\mathbf S/\partial\mathbf E$ con `compute_state(strain, state_vars)` sin cambios: `strain` es $\mathbf E$ en Voigt y el esfuerzo devuelto es $\mathbf S$.
- **Los parámetros de esfuerzo** (fluencia, resistencia a tracción y compresión, cohesión) **se interpretan sobre $\mathbf S$**, como en DIANA (Teoría §63.2, «Diana interpreta todos los parámetros de esfuerzo, como el de fluencia, como PK2», *leído*). Decisión del usuario del 2026-11-29.
- **Direcciones guardadas** (ángulo de la grieta fija, ejes de ortotropía, `STATE_ANGLES`): quedan en el marco material de la referencia y giran solas con el cuerpo. No hace falta girar ninguna variable interna.
- **Elástico lineal en (E, S)** = material de St. Venant-Kirchhoff (SVK). Inestable en compresión fuerte (máximo de la fuerza con un estiramiento de $1/\sqrt3 \approx 0.577$, *calculado* por el bibliotecario), lejos del rango de N1; el aviso de rango (§14) avisa mucho antes.
- **Plasticidad y daño** con la descomposición aditiva de pequeñas deformaciones aplicada a $\mathbf E$: válida en N1 (deformaciones pequeñas, giros grandes), objetiva por construcción porque $\mathbf E$ y $\mathbf S$ no ven el giro.
- Consecuencia de la fluencia sobre $\mathbf S$: la fluencia uniaxial en esfuerzo de Cauchy es $\sigma_y\lambda^2/J \approx \sigma_y(1 \pm 2\varepsilon)$, una asimetría aparente tracción/compresión de ±2 % con ε = 1 % (*calculado* por el teórico). Está dentro de N1; va una línea en el manual de usuario.

### 4. Equilibrio — forma fuerte (referencia)

$$\nabla_0\cdot\mathbf P + \rho_0\,\mathbf b_0 = \rho_0\,\ddot{\mathbf u}\ \text{en}\ \Omega_0,\qquad \mathbf P = \mathbf F\mathbf S,$$
- $\mathbf u = \bar{\mathbf u}$ en $\Gamma_0^u$;
- **tracción muerta** (dirección fija, por unidad de área de referencia): $\mathbf P\mathbf N = \bar{\mathbf t}_0$ en $\Gamma_0^t$;
- **presión seguidora** (por omisión en N1, decisión del usuario del 2026-11-29): $\boldsymbol\sigma\mathbf n = -p\,\mathbf n$ sobre la cara deformada $\gamma^p$, con $\mathbf n$ la normal exterior actual y $p > 0$ compresión (Reglas §5, ADR 0023);
- **presión muerta** (`follower: false`): $\mathbf P\mathbf N = -p\,\mathbf N$ en $\Gamma_0^p$ (lo de hoy).

$\mathbf b_0$ es la fuerza de cuerpo por unidad de masa de referencia, en ejes globales y de dirección fija (peso propio): carga muerta, como hoy.

### 5. Equilibrio — forma débil (Lagrangiano total)

Para todo $\delta\mathbf u$ admisible:
$$\int_{\Omega_0}\rho_0\,\ddot{\mathbf u}\cdot\delta\mathbf u\,dV_0 + \int_{\Omega_0}\mathbf S:\delta\mathbf E\,dV_0 = \int_{\Omega_0}\rho_0\mathbf b_0\cdot\delta\mathbf u\,dV_0 + \int_{\Gamma_0^t}\bar{\mathbf t}_0\cdot\delta\mathbf u\,dA_0 - \int_{\gamma^p} p\,\mathbf n\cdot\delta\mathbf u\,da,$$
con $\delta\mathbf E = \tfrac12(\mathbf F^\top\nabla_0\delta\mathbf u + \nabla_0\delta\mathbf u^\top\mathbf F)$. El último término se lleva a la referencia con la fórmula de Nanson, $\mathbf n\,da = J\,\mathbf F^{-\top}\mathbf N\,dA_0$, pero se calcula directamente sobre la cara actual (§12).

Referencias: Bathe §6.2.3 (Tabla 6.2); ZT vol. 2 §5.3.1; BLM §4.7–4.9; dBCRV §3.4.1.

---

## Formulación numérica (FEM)

### 6. Discretización

$\nabla_0 N_a = \mathbf J_0^{-\top}\,\partial N_a/\partial\boldsymbol\xi$ con $\mathbf J_0 = \partial\mathbf X/\partial\boldsymbol\xi$ el jacobiano de la **referencia**, calculado como hoy (mismos núcleos y misma tolerancia relativa de jacobiano degenerado). $dV_0 = \det\mathbf J_0\,w_g$ (por el espesor $t_0$ en 2D).

### 7. Funciones de forma

Las del elemento padre, sin cambio.

### 8. Matriz deformación-desplazamiento $\mathbf B_L(\mathbf F)$

De $\delta E_{IJ} = \tfrac12\sum_a\sum_k (F_{kI}\,N_{a,J} + F_{kJ}\,N_{a,I})\,\delta u_{ka}$, con $N_{a,I} = \partial N_a/\partial X_I$: la columna del grado de libertad $k$ del nodo $a$ tiene, en las filas normales, $F_{kI}\,N_{a,I}$ (sin suma) y, en las de cortante $(IJ)$, $F_{kI}\,N_{a,J} + F_{kJ}\,N_{a,I}$.

En 2D, bloque del nodo $a$ ($3\times2$):
$$\mathbf B_{L,a} = \begin{bmatrix} F_{11}N_{a,1} & F_{21}N_{a,1}\\ F_{12}N_{a,2} & F_{22}N_{a,2}\\ F_{11}N_{a,2} + F_{12}N_{a,1} & F_{21}N_{a,2} + F_{22}N_{a,1}\end{bmatrix}.$$
En 3D el bloque es $6\times3$ con las filas en el orden de Voigt de §2. Con $\mathbf F = \mathbf I$ se reduce a la $\mathbf B$ del padre (Bathe: $\mathbf B_L = \mathbf B_{L0} + \mathbf B_{L1}$).

### 9. Rigidez tangente

$$\mathbf K_e = \underbrace{\int_{\Omega_0^e}\mathbf B_L^\top\,\mathbb C_t\,\mathbf B_L\,dV_0}_{\mathbf K_M} + \underbrace{\int_{\Omega_0^e}\mathbf G^\top\,\hat{\mathbf S}\,\mathbf G\,dV_0}_{\mathbf K_\sigma},\qquad (\mathbf K_\sigma)_{ak,bl} = \delta_{kl}\int_{\Omega_0^e}\nabla_0N_a\cdot\mathbf S\,\nabla_0N_b\,dV_0,$$
con $\mathbf S$ el tensor completo ($2\times2$ en el plano: $S_{33}$ no entra porque $N_{a,3} = 0$). $\mathbb C_t$ es la tangente consistente del material, en la misma convención de Voigt que hoy.

- $\mathbf K_e$ es simétrica si $\mathbb C_t$ lo es.
- En $\mathbf u = \mathbf 0$ sin esfuerzo inicial: $\mathbf F = \mathbf I$, $\mathbf S = \mathbf 0$, $\mathbf B_L = \mathbf B$ y $\mathbf K_\sigma = \mathbf 0$: $\mathbf K_e(\mathbf 0)$ es **exactamente** la del padre.
- **Análisis lineal** (decisión del usuario del 2026-11-30, Q4): en un paso lineal el elemento se comporta como su linealización en el estado base $\mathbf u_0$: rigidez $\mathbf K_e(\mathbf u_0)$, deformación $\delta\mathbf E = \mathbf B_L(\mathbf u_0)\,\delta\mathbf u$ y esfuerzo $\delta\mathbf S = \mathbb C_t:\delta\mathbf E$. Con $\mathbf u_0 = \mathbf 0$ los resultados son idénticos a los del padre ($\boldsymbol\varepsilon = \mathbf B\mathbf u$, $\boldsymbol\sigma = \mathbf S$, energía $\tfrac12\mathbf u^\top\mathbf K\mathbf u$, balance exacto). La misma regla vale para los elementos corrotacionales. Ningún análisis lineal avisa hoy cuando los giros son grandes, tampoco con el padre: el aviso de rango del ADR 0045 es de los análisis no lineales (*leído en el código*). Con base $\mathbf u_0 \neq \mathbf 0$ (perturbación lineal sobre una etapa) ver Q6 en el Diálogo.

### 10. Fuerzas internas

$$\mathbf f^e_{\text{int}} = \int_{\Omega_0^e}\mathbf B_L^\top\,\mathbf S\,dV_0,\qquad \text{es decir}\quad \mathbf f^e_{\text{int},a} = \int_{\Omega_0^e}\mathbf P\,\nabla_0N_a\,dV_0.$$
Con un giro rígido de un cuerpo sin esfuerzo, $\mathbf f_{\text{int}} = \mathbf 0$ para cualquier ángulo; con $\mathbf F = \mathbf R\mathbf U$ homogéneo, $\mathbf f_{\text{int}}$ es la del estado $\mathbf U$ girada por $\mathbf R$ (*calculado*).

### 11. Cuadratura

La del padre y sus opciones (`quadrature`), con los mismos avisos de las reglas reducidas. En no linealidad geométrica hay que usar al menos el orden de la integración lineal (Bathe §6.8.4, p. 637, *leído*). Con las reglas reducidas los modos de reloj de arena pueden crecer con giros grandes (ANSYS SOLID186, *leído*): no se añade estabilización en N1.

### 12. Cargas

**Fuerza de cuerpo, tracción `t` y presión muerta**: sin cambio, integradas en la referencia ($\int N_a\rho_0\mathbf b_0\,dV_0$, $\int N_a\bar{\mathbf t}_0\,dA_0$, $-\int N_a p\,\mathbf N\,dA_0$). En Lagrangiano total son exactamente las cargas muertas.

**Presión seguidora** (por omisión en los elementos TL, decisión del usuario del 2026-11-29). Actúa sobre la cara **deformada**, con su normal y su área actuales; $p$ es fuerza por unidad de área actual. El vector nodal y su rigidez de carga $\mathbf K_L = -\partial\mathbf f_{\text{ext}}/\partial\mathbf u$ (se suma a la tangente; su signo deja $\mathbf K_T = \partial(\mathbf f_{\text{int}} - \mathbf f_{\text{ext}})/\partial\mathbf u$):

- **2D** (borde de parámetro $\xi$, recorrido antihorario como `EDGE_NODES`, espesor $t_0$): $\mathbf n\,da = t_0\,\mathbf Q\,\mathbf x_{,\xi}\,d\xi$ con $\mathbf Q = \begin{bmatrix}0 & 1\\ -1 & 0\end{bmatrix}$ (tangente girada −90°, la convención de `edge_load`).
$$\mathbf f_a = -t_0\int p\,N_a\,\mathbf Q\,\mathbf x_{,\xi}\,d\xi,\qquad \mathbf K_{L,ab} = t_0\left(\int p\,N_a\,N_{b,\xi}\,d\xi\right)\mathbf Q.$$
- **3D** (cara de parámetros $(s, r)$, antihoraria vista desde fuera como `FACE_NODES`): $\mathbf n\,da = \mathbf x_{,s}\times\mathbf x_{,r}\,ds\,dr$.
$$\mathbf f_a = -\int p\,N_a\,(\mathbf x_{,s}\times\mathbf x_{,r})\,ds\,dr,\qquad \mathbf K_{L,ab} = \int p\,N_a\left(N_{b,r}\,[\mathbf x_{,s}]_\times - N_{b,s}\,[\mathbf x_{,r}]_\times\right)ds\,dr,$$
con $[\mathbf v]_\times\mathbf w = \mathbf v\times\mathbf w$.
- Las dos se escalan con el factor de carga $\lambda$: $\mathbf f_{\text{ext}} = \lambda\,\mathbf f(\mathbf U)$ y $\lambda\,\mathbf K_L$. En la longitud de arco, $\partial\mathbf R/\partial\lambda = -\mathbf f(\mathbf U)$ en la configuración actual. Las reacciones usan $\mathbf f(\mathbf U)$ final.
- **Cuadratura exacta obligatoria** (*calculado* por el teórico): el integrando de $\mathbf f_a$ y de $\mathbf K_L$ es de grado $2p-1$ en un borde, $3p-1$ por variable en una cara cuadrilátera y $3p-2$ en una triangular ($p$ el grado de la interpolación). Las reglas de borde y de cara de hoy (`2x2`, `3x3`, `tri_3`, `tri_6`) lo integran exacto. Una regla más baja rompe la simetría de §12 aunque la superficie sea cerrada (asimetría relativa 0.24 con Quad9 y 2×2; 1.14 con Tri6 y 3 puntos), así que la presión seguidora no admite bajar la regla.
- **Forma numérica**: $\mathbf x_{,\xi} = \sum_a N_{a,\xi}(\mathbf X_a + \mathbf u_a)$ resta coordenadas grandes; se forma con coordenadas relativas a un nodo de la cara, $\sum_a N_{a,\xi}\,[(\mathbf X_a - \mathbf X_1) + \mathbf u_a]$, que da lo mismo porque $\sum_a N_{a,\xi} = 0$ (lección del ADR 0007).
- **Signo**: ZT (5.129) escribe $\mathbf t = \bar p\,\mathbf n$ con $\bar p > 0$ tracción, contrario a Reglas §5; BLM (6.4.26) coincide con Solidum (*leído* por el bibliotecario). Las fórmulas de arriba están en la convención de Solidum ($p > 0$ empuja hacia el sólido; signos comprobados por el teórico).
- **Tangente completa** (decisión del usuario del 2026-11-29): $\mathbf K_L$ se usa tal cual, no simétrica en general.
- **Parte antisimétrica** (*deducido* por el teórico, consecuencias *calculadas*). En 2D, $\mathbf K_{L,ab} - \mathbf K_{L,ba}^\top = t_0\,p\,[N_aN_b]_{\text{extremos}}\,\mathbf Q$: sólo queda un bloque $2\times2$ en cada nodo, proporcional a la suma orientada de $p\,t_0$ de los bordes cargados que llegan a él menos la de los que salen; no depende de la geometría. En 3D, $\mathbf K_{L,ab} - \mathbf K_{L,ba}^\top = p\oint_{\partial\text{cara}}N_aN_b\,[\mathbf x_{,\ell}]_\times\,d\ell$: en cada arista queda la suma orientada de $p$ de las caras que la comparten, por una integral de línea que sí depende de la geometría.
- **Cuándo es simétrica** la $\mathbf K_L$ reducida a los grados de libertad libres (condición estructural, sin tolerancia):
  - 2D: en cada nodo de la curva cargada, la suma orientada de $\lambda\,p\,t_0$ (bordes entrantes menos salientes) es cero, o el nodo tiene menos de dos grados de libertad libres; y $p$ es constante en cada borde.
  - 3D (suficiente): en cada arista de las caras cargadas, la suma orientada de $\lambda\,p$ es cero; o todos los nodos de la arista están fijos; o la arista está en un plano con el desplazamiento normal a ese plano fijo en todos sus nodos (plano de simetría).
  - Con restricciones multipunto o desplazamientos impuestos en ejes no globales: no simétrica (lado seguro).
  - Incluye la superficie cerrada con $p$ uniforme (ZT p. 155, *leído* por el bibliotecario) y los modelos con planos de simetría y rodillos (un cuarto de anillo, un medio cilindro). Excluye, aunque «parezcan cerrados», el espesor escalonado entre elementos en 2D, dos elementos que se tocan en un vértice con los dos bordes salientes, $p$ constante por tramos, un campo $p(\mathbf X)$ y presiones de etapas distintas en caras vecinas (*calculado* por el teórico: asimetrías de 0.07 a 2.0).
  - Si se cumple, el aviso de estabilidad del ADR 0045 se evalúa; si no, queda «sin evaluar».
- **Campo de presión** $p(\cdot)$: en este borrador se evalúa en la posición de **referencia** del punto (la presión viaja con el punto material) y $\mathbf K_L$ no tiene término de $\partial p/\partial\mathbf x$. Es la forma que necesita el momento puro que sigue a la sección del voladizo de N1.1. Una presión hidrostática con la profundidad actual es otra carga (pregunta Q1 del Diálogo).
- La presión seguidora sólo existe en las caras de los elementos TL. En cinemática lineal la presión es siempre muerta (Reglas §5).

### 13. Elemento invertido

Si $J = \det\mathbf F \le 0$ en algún punto de integración, la configuración no es admisible: la evaluación falla y el paso se trata como no convergido (bisección del corrector, ADR 0015), con un mensaje que nombra el elemento. El $\det\mathbf J_0$ de la referencia no lo detecta.

### 14. Salida (decisiones del usuario del 2026-11-29)

- **Cauchy** $\boldsymbol\sigma = J^{-1}\mathbf F\,\mathbf S\,\mathbf F^\top$, en ejes globales y en la configuración deformada: `Sigma_*` en el VTK y `var: stress` en la historia. Deformación plana: $\sigma_{33} = S_{33}/J$ ($F_{33} = 1$), con $S_{33}$ dado por el material con su fórmula de fuera del plano aplicada a su propia medida, $\mathbf S$ (no al Cauchy del plano: con la fórmula aplicada a $\boldsymbol\sigma$ el error es 1.4 % con 1 % de estiramiento girado 90°, *calculado* por el arquitecto); esfuerzo plano: $\sigma_{33} = 0$. **En esfuerzo plano, $J = \det\mathbf F_{2\times2}$** (decisión del usuario del 2026-11-30, Q9, opción (a)); las dos opciones que se compararon: (a) $J = \det\mathbf F_{2\times2}$, coherente con el espesor constante de §2 y con la presión seguidora, que usa $t_0$ (las resultantes $\sigma\cdot$longitud actual$\cdot t_0$ son exactas); o (b) $J = \det\mathbf F_{2\times2}\,\lambda_3$ con $\lambda_3 = \sqrt{1 + 2E_{33}}$ del material. Difieren $O(\varepsilon)$ (*calculado* por el teórico, tracción uniaxial con $S_{11} = 250$ y 2 % de alargamiento isócoro: 3D o deformación plana 260.10; esfuerzo plano (a) 257.54, (b) 260.10).
- **PK2** $\mathbf S$, en los ejes de la referencia: `S_*` en el VTK y `var: pk2_stress` en la historia.
- **Von Mises de cada uno**: `Von_Mises` de $\boldsymbol\sigma$ (con $\sigma_{33}$) y `Von_Mises_S` de $\mathbf S$ (con $S_{33}$). El segundo es el que el material compara con la fluencia. Difieren $O(\varepsilon)$ (*calculado*: 2 % de alargamiento plástico, 250 frente a 260 MPa en 3D y en deformación plana; en esfuerzo plano, con el $J$ de Q9 (a), 250 frente a 257.5).
- **Deformación reportada** (decisión del usuario del 2026-11-30, Q3): las dos medidas, cada una con su esfuerzo. **Almansi** $\mathbf e = \tfrac12(\mathbf I - \mathbf F^{-\top}\mathbf F^{-1}) = \mathbf F^{-\top}\mathbf E\,\mathbf F^{-1}$, en ejes globales y en la configuración deformada, pareja de Cauchy: `var: strain` en la historia, junto a `var: stress`. **Green-Lagrange** $\mathbf E$, en los ejes de la referencia, pareja de PK2: `var: green_lagrange_strain`, junto a `var: pk2_stress`. Las dos en el Voigt del proyecto ($\gamma = 2\varepsilon$), con `max_principal`; en los elementos de cinemática lineal las dos son la $\boldsymbol\varepsilon$ de hoy. Deformación plana: $E_{33} = e_{33} = 0$; esfuerzo plano: la componente 33 sigue a Q9 y Q10. Como hoy, la deformación no se escribe en el VTK. Con giros grandes y deformación pequeña $\mathbf e \approx \mathbf R\,\mathbf E\,\mathbf R^\top$: la diferencia práctica son los ejes; en valor difieren en una fracción $\approx 2\varepsilon$ (en tracción uniaxial $\mathbf e = \mathbf E/\lambda^2$: 2 % con 1 % de alargamiento, *calculado*).
- **Posiciones de los puntos** (selectores `at`, archivo por puntos): las de referencia, el punto material, como hoy.
- **Ángulos guardados** (`STATE_ANGLES`; decisión del usuario del 2026-11-30, Q11): los dos. El que guarda el material, en la referencia (`theta` de la grieta fija, pareja de $\mathbf S$ y $\mathbf E$), y el de la deformada (pareja de $\boldsymbol\sigma$ y $\mathbf e$), que es el ángulo de $\mathbf F^{-\top}\mathbf n_0$ si el ángulo es el de una normal, como el de la grieta (fórmula de Nanson), o de $\mathbf F\,\mathbf d_0$ si es el de una línea material; con deformación pequeña, θ más el giro de la pieza. En los elementos de cinemática lineal coinciden.
- **Figura de la deformada** (decisión del usuario del 2026-11-30, Q7): en un modelo con elementos de cinemática no lineal (TL y corrotacionales), `scale: auto` es la escala real (1); en los demás sigue la regla de hoy (el mayor desplazamiento dibujado mide el 5 % del tamaño). Con giros grandes, amplificar dibuja un giro como un estiramiento inexistente, y encoger esconde la deformada (flecha de 80 % de L dibujada como 5 %, 16 veces menor, *calculado*).
- **Rango de pequeñas deformaciones** (ADR 0045): medida `green_lagrange` $= \max_g\max_i|\lambda_i(\mathbf E_g)|$, la mayor deformación principal de Green-Lagrange en valor absoluto en los puntos del elemento; en 2D, los valores principales del tensor del plano ($E_{33} = 0$ en deformación plana). En esfuerzo plano $E_{33}$ no es cinemático y **entra en la medida cuando el material lo da** (decisión del usuario del 2026-11-30, Q10): el aviso es el que dice cuándo deja de valer el espesor constante de N1 (Q9). Sin él: la cota $\max|E_{33}| \le$ la mayor del plano sólo vale para un elástico con $\nu \le 1/3$ (el cociente máximo es $2\nu/(1-\nu)$: 1.33 con ν = 0.4, 1.92 con ν = 0.49); con flujo plástico isócoro $E_{33} \approx -(E_{11} + E_{22})$ llega a 2 veces la mayor del plano en estado biaxial (*calculado* por el teórico). Se compara con el mismo `small_strain_limit` de los corrotacionales, 1 % por omisión (decisión del usuario del 2026-11-29).
- **Energía almacenada** (ADR 0038): $\mathcal E_e = \int_{\Omega_0^e}\tfrac12\,\mathbf S:\mathbf E\,dV_0$, con la misma regla de admisión de la enmienda del 2026-11-29 (materiales de descarga secante; con plasticidad la columna no se admite). Para el elástico es la energía de SVK, $\tfrac12\mathbf E:\mathbb C:\mathbf E$, exacta.

### 15. Masa y dinámica

$\mathbf M = \int\rho_0\,\mathbf N^\top\mathbf N\,dV_0$ en la referencia, constante y exacta en Lagrangiano total (la del padre). El amortiguamiento de Rayleigh con $\beta\,\mathbf K_0$ fija produce fuerzas de amortiguamiento con un giro rígido grande: $\mathbf K_0$ anula las rotaciones infinitesimales de la referencia, no la velocidad $\boldsymbol\omega\times\mathbf x$ de un giro finito. Precisión del teórico (*calculado*): con un giro θ, $\mathbf K_0\mathbf v = -\omega\,\mathrm{sen}\,\theta\,\mathbf K_0\mathbf X$ (las fuerzas de una dilatación uniforme) y la potencia disipada es $\omega^2\mathrm{sen}^2\theta\,\mathbf X^\top\mathbf K_0\mathbf X$; con E = 3e10, ν = 0.2, ρ = 2400, radio de giro 1 m, β = 1e-4 s y θ = 90°, el giro se frena a razón de 3125 s⁻¹. La forma objetiva es el amortiguamiento de tasa de deformación, $\mathbf S_v = \beta\,\mathbb C:\dot{\mathbf E}$ ($\mathbf f_d = \beta\,\mathbf K_M(\mathbf u)\,\mathbf v$), que anula el giro rígido y coincide con $\beta\mathbf K_0$ en $\mathbf u = \mathbf 0$; $\beta\,\mathbf K_T$ completa tampoco sirve. $\alpha\,\mathbf M$ no cambia. **Decisión del usuario del 2026-11-30 (Q5)**: con elementos TL, β ≠ 0 es error hasta que exista la forma objetiva, como pieza propia con su spec; α se admite. Los corrotacionales tienen el mismo defecto (*medido*) y la misma regla en los análisis dinámicos no lineales (decisión del usuario del 2026-11-30, Diálogo); la forma objetiva levantará las dos.

---

## Contrato de implementación

```yaml
name: Quad4TL
kind: element
status: draft

interface:
  dof_names: [ux, uy]
  n_nodes: 4
  strain_dim: 3                 # Voigt de Green-Lagrange [E_11, E_22, 2E_12]
  n_integration_points: 4       # 2×2, la del padre

admission:                # criterio de admisión al programa principal (Reglas.md §1)
  textbooks:
    - bathe: "§6.2.3, Tabla 6.2 (Lagrangiano total); §6.6.1, p. 584 (materiales de desplazamientos infinitesimales en (E, S)); (6.83)–(6.84), p. 527 (presión seguidora)"
    - zienkiewicz_taylor: "vol. 2, 6.ª ed., §5.3.1 (Lagrangiano total); §5.7, pp. 154–155 (presión seguidora y su rigidez de carga)"
    - belytschko_liu_moran: "2.ª ed., §4.7–4.9 (Lagrangiano total); §5.4.1, p. 237 (pequeñas deformaciones con giros grandes en (E, S)); §6.4.5 (rigidez de carga)"
    - de_borst_crisfield: "§3.4.1 (Lagrangiano total)"
    - de_souza_neto: "§4.3.6 (presión seguidora)"
  general_codes:
    - diana: "análisis geométricamente no lineal TOTAL: Green-Lagrange y PK2, parámetros de esfuerzo sobre PK2 (Teoría §63.2)"
    - code_aster: "DEFORMATION = GROT_GDEP y GREEN_LAGRANGE (U4.51.11 §4.6); presión seguidora con rigidez de carga (R3.03.04)"
    - abaqus: "presión seguidora con rigidez de carga no simétrica (AUG §34.4.3)"
    - ansys: "SOLID185/PLANE182: rigidez de carga de la presión; matriz no simétrica con NROPT,UNSYM"

parameters:
  - { name: thickness, type: float, required: false, default: 1.0, desc: "espesor de referencia t₀; constante en N1" }
  - { name: quadrature, type: tuple, required: false, default: "2x2" }

material_contract:
  signature: "compute_state(E, state) -> (S, ∂S/∂E, state')"
  strain_kind: "Voigt 2D de Green-Lagrange [E_11, E_22, 2E_12]; el esfuerzo es PK2"

conventions:
  sign: "presión p > 0 compresión (t = −p·n, Reglas §5); presión seguidora sobre la cara deformada"
  voigt: "[11, 22, 12] con 2E_12 (engineering); 3D [11, 22, 33, 12, 23, 13]"
  node_orientation: "la del padre (antihoraria)"

validity:
  - "giros y desplazamientos arbitrarios; deformaciones pequeñas (aviso con small_strain_limit, 1 % por omisión; ≈ 5 % según los manuales)"
  - "esfuerzo plano con espesor constante (error O(ε))"
  - "cargas de cuerpo y tracciones muertas; presión seguidora o muerta"

out_of_scope:
  - "deformaciones grandes (N2): hiperelásticos, plasticidad multiplicativa o logarítmica, cambio de espesor"
  - "casi incompresibilidad: formulaciones mixtas u/p, B-bar o F-bar"
  - "estabilización de reloj de arena con integración reducida"
  - "presión hidrostática con la profundidad actual (Q1) y fuerzas de cuerpo seguidoras"
  - "elementos de interfaz, adherencia barra–sólido y contacto con ejes actuales (Q2)"
  - "reconstrucción de la malla"

acceptance:
  verification:
    - name: giro rígido finito (N1.0; Bathe Ej. 6.13)
      setup: "los diez elementos, sin esfuerzo inicial, u = (R(θ) − I)·X con θ ∈ {10°, 90°, 180°, 300°}; elástico, VonMises2D/3D con deformación plástica previa y un daño con daño previo"
      expect: "f_int = 0 y E = S = 0 (sin estado previo), con escala absoluta tol·E·t₀·L; con estado previo, S y las variables internas iguales a las de antes del giro y σ = R·σ₀·Rᵀ"
      tol_rel: 1.0e-12
    - name: fuerzas internas objetivas y derivadas de la energía
      setup: "los diez elementos, F = R·U con U ≠ I, R = 60° (en 3D sobre un eje oblicuo); elástico"
      expect: "f_int(R·U) = R·f_int(U), K(R·U) = T·K(U)·Tᵀ y f_int = ∂(∫½S:E dV₀)/∂u por diferencias centradas"
      tol_rel: 1.0e-9
    - name: parche de F constante (Jetteur–Cescotto)
      setup: "malla distorsionada con nodos interiores; campo exacto u = (F − I)·X impuesto en todos los nodos; 2D F = R(60°)·diag(1.02, 0.99); 3D F general (tres estiramientos distintos, cortantes y giro sobre un eje oblicuo); elástico y un material ortótropo"
      expect: "residuo nulo en los nodos interiores; E = ½(FᵀF − I) en todos los puntos (con F general detecta una permutación 23↔13 hecha a la vez en B_L y en E)"
      tol_rel: 1.0e-10
    - name: tangente consistente por diferencias finitas
      setup: "los diez elementos en un estado con giro de 45° y 1 % de deformación; elástico y un material no lineal; presión seguidora en una cara (2D recta y curva, 3D triangular y cuadrilátera)"
      expect: "‖K − K_DF‖/‖K‖ y ‖K_L − K_L,DF‖/‖K_L‖ al nivel del error de las diferencias centradas"
      tol_rel: 1.0e-6
    - name: reducción al padre
      setup: "u = 0 y u pequeño escalado por 1/2 sucesivamente"
      expect: "K(0) = K del padre; f_int − f_int,padre = O(‖∇₀u‖²) (el cociente al reducir u a la mitad tiende a 1/4)"
      tol_rel: 1.0e-13
    - name: por lotes = por elemento (ADR 0014)
      setup: "barrido de tests/test_batch_assembly.py con los diez elementos TL en estados con giro grande"
      expect: "K, f_int y estado por punto iguales"
      tol_rel: 1.0e-13
  specific:
    - name: presión seguidora sobre superficie cerrada
      setup: "anillo 2D (lineal y cuadrático) y caja 3D (Quad4, Quad9, Tri3, Tri6) cerrados con p uniforme, deformados y girados"
      expect: "resultante y momento de las fuerzas de presión nulos (escala tol·Σ|f|); K_L ensamblada simétrica; con la superficie abierta, no simétrica"
      tol_rel: 1.0e-12
    - name: criterio estructural de simetría de K_L
      setup: "casos de las dos tablas del hallazgo 2 del teórico: espesor escalonado, vértice con dos bordes salientes, p por tramos, campo p(X), etapas distintas (no simétricos); plano de simetría, rodillos, lazos con un nodo común, saltos de p con nodos fijos (simétricos); mallas aleatorias"
      expect: "el veredicto estructural coincide con ‖K_L − K_Lᵀ‖ medido en los grados de libertad libres"
      tol_rel: 1.0e-12
    - name: presión seguidora girada
      setup: "cuerpo presurizado en equilibrio y después girado rígidamente"
      expect: "las fuerzas de presión giran con el cuerpo (siguen a la cara)"
      tol_rel: 1.0e-12
    - name: escalado con parámetros ≠ 1 (Reglas §6)
      setup: "espesor t₀ = 0.3, E = 3e10, p = 2.5e5; en 2D, espesores distintos en bordes vecinos"
      expect: "f_int, f y K_L proporcionales a t₀ (borde a borde); f y K_L proporcionales a p"
      tol_rel: 1.0e-12
    - name: elemento invertido
      setup: "un elemento comprimido hasta det F < 0 en un punto"
      expect: "el paso falla con el mensaje del elemento y el corrector biseca"
    - name: salida en un estado homogéneo
      setup: "estiramiento uniaxial λ girado θ"
      expect: "Sigma_* = J⁻¹·F·S·Fᵀ, S_*, Von_Mises y Von_Mises_S con sus valores cerrados"
      tol_rel: 1.0e-12
    - name: energía almacenada
      setup: "elástico con cargas muertas, estado homogéneo y voladizo"
      expect: "elastic = ∫½S:E dV₀ en forma cerrada; W = E a la tolerancia del trapecio"
      tol_rel: 1.0e-10
    - name: aviso de rango
      setup: "estado homogéneo con E principal 1.2 % y 0.8 %"
      expect: "aviso con la medida green_lagrange sólo en el primero"
    - name: piso de redondeo con coordenadas desplazadas (ADR 0007)
      setup: "el mismo problema con X y con X + 1e6, sin y con presión seguidora"
      expect: "el mismo número de iteraciones y la misma solución a la tolerancia del criterio"
  validation:
    # Escalera N1 del bibliotecario; la corre validador-solidum después de implementar.
    - "N1.1 voladizo con momento en el extremo (presión seguidora lineal en la cara del extremo): punta en (L·senθ/θ, L(1−cosθ)/θ); con θ = 2π cierra el círculo; diferencia O((h/L)²); con ν = 0 (la cara cambia de longitud O(νε) y con ella el momento)"
    - "N1.2 voladizo con carga de dirección fija (Mattiasson 1981): PL²/EI = 10 → u/L = −0.55500, v/L = 0.81061 (calculado por el bibliotecario)"
    - "N1.3 anillo con presión exterior seguidora: q_cr = 3EI/R³ (Timoshenko–Gere §7.4, Ec. 7-13, p. 291, leído; supone presión normal a la forma deformada, deducido por el teórico de la Ec. (a), p. 290); q por unidad de longitud de la línea media (con p en la cara exterior, q = p·R_ext/R); tubo largo con E/(1−ν²) e I = h³/12. Contraprueba, calculada por el teórico: presión dirigida al centro 4.5·EI/R³ y muerta 4.0·EI/R³ (esta última con el giro rígido impedido). Un cuarto de anillo con simetrías da K_L simétrica (§12)"
    - "N1.4 puntos límite con longitud de arco (arcos, marco de Lee), cifras por verificar"

references:
  - "Bathe K.-J., Finite Element Procedures, 2.ª ed. (2014), §6.2.3, §6.6.1, §6.8.3–6.8.4"
  - "Zienkiewicz O.C., Taylor R.L., Fox D.D., The Finite Element Method for Solid and Structural Mechanics, 6.ª ed. (2005), §5.3.1, §5.7, §6.2.1"
  - "Belytschko T., Liu W.K., Moran B., Elkhodary K., Nonlinear Finite Elements for Continua and Structures, 2.ª ed. (2014), §4.7–4.9, §5.4.1, §6.4.5"
  - "de Borst R., Crisfield M.A., Remmers J.J.C., Verhoosel C.V., Nonlinear Finite Element Analysis of Solids and Structures, 2.ª ed. (2012), §3.4.1"
  - "de Souza Neto E.A., Perić D., Owen D.R.J., Computational Methods for Plasticity (2008), §4.3.6"
  - "Schweizerhof K., Ramm E. (1984), Displacement dependent pressure loads in nonlinear finite element analyses, Comput. Struct. 18(6), 1099–1114, doi:10.1016/0045-7949(84)90154-8"
  - "Hibbitt H.D. (1979), Some follower forces and load stiffness, IJNME 14(6), 937–941, doi:10.1002/nme.1620140613"
  - "Mattiasson K. (1981), Numerical results from large deflection beam and frame problems analysed by means of elliptic integrals, IJNME 17(1), 145–153, doi:10.1002/nme.1620170113"
  - "Timoshenko S.P., Gere J.M., Theory of Elastic Stability, 2.ª ed., §7.4"
  - "DIANA, Theory Manual, §63.2; Code_Aster U4.51.11 §4.6 y R3.03.04; Abaqus Analysis User's Guide §34.4.3"
```

---

## Implementación

- **Paso 1 implementado (2026-11-30)**, sin presión seguidora ni kernel por lotes (ADR 0046, «Implementado: paso 1»). Código: `solidum/elements/solid_tl/` (`_shared.py`: núcleos y base `TotalLagrangianSolid`; `solid_2d.py`, `solid_3d.py`), `solidum/math/finite_strain.py` (salida), `core/element.py` (`ElementInversionError`, `compute_linearized_state`), corrector, salida VTK e historia, guardas.
- Pruebas: `tests/test_solid_tl.py` (los diez elementos: K(0) = padre bit a bit, giro rígido finito con y sin estado previo plástico o de daño, objetividad y derivada de la energía, parche de F constante con aristas rectas, tangente por diferencias finitas, reducción al padre, elemento invertido, salida en un estado homogéneo, energía, rango con E₃₃, análisis lineal = padre, voladizo de Mattiasson corto, redondeo lejos del origen), `tests/test_solid_tl_guards.py`, `tests/test_corot_linear_analysis.py`.
- Verificación: `informes/teorico/verificacion_teorica_2026-11-30_quad4tl_paso1.md` («sí al commit»).
- Pendiente: pasos 2–4 del ADR 0046; escalera de validación N1 con `validador-solidum`.

---

## Diálogo

- **2026-11-29** · Decisiones del usuario que fijan esta spec (alcance: `informes/analisis/alcance_no_linealidad_geometrica_2026-11-29.md`):
  1. **N1 primero**, N2 después como bloque aparte («Ok tu recomendación»).
  2. **Lagrangiano total en (E, S)** («tu recomendación, la 1»): los materiales reciben $\mathbf E$ y devuelven $\mathbf S$; los parámetros de esfuerzo se interpretan sobre $\mathbf S$, como en DIANA; las direcciones guardadas quedan en el marco material. Descartado el Lagrangiano actualizado hipoelástico (obliga a girar el estado de cada material; DIANA lo prohíbe con grieta, anisotropía y refuerzo embebido).
  3. Energía de los corrotacionales corregida antes de N1 («la 1»; ADR 0038, enmienda del 2026-11-29).
  4. **Esfuerzo reportado: los dos** («ok la 1»): Cauchy como `Sigma_*`/`var: stress`, PK2 como `S_*`/`var: pk2_stress`. **Von Mises de cada uno** («tu recomendación»): `Von_Mises` de Cauchy, `Von_Mises_S` de PK2.
  5. **Umbral del aviso de rango** («la 1»): el mismo `small_strain_limit` para todos los elementos, 1 % por omisión, con la mayor deformación principal de Green-Lagrange en valor absoluto en los sólidos.
  6. **Presión seguidora en N1**, como último paso («la 1»); **tangente completa**, no simétrica en general («la 1»); **seguidora por omisión en N1**, `follower: false` para la muerta, `t` para una carga de dirección fija («la 1»; Reglas §5 actualizado).
- **2026-11-29** · Nota de admisión. El elástico en (E, S) es el material de St. Venant-Kirchhoff, que el bibliotecario clasificó como caso límite (los textos lo tratan; ningún código lo ofrece **con ese nombre** para sólidos). Lo usa DIANA en su análisis TOTAL con elasticidad lineal (*deducido* por el bibliotecario) y queda cubierto por la decisión 2: no se pregunta aparte. Si el usuario quiere revisarlo, se reabre aquí.
- **2026-11-29** · **Revisión del teórico antes de programar** (`informes/teorico/revision_spec_quad4tl_2026-11-29.md`; guiones en `informes/prototipos_2026-11-29/quad4tl_teorico/`). Veredicto: «sí, programar los pasos 1–3 con retoques menores; cambios antes del paso 4». Verificado por cálculo: $\mathbf B_L$ 2D y 3D, $\mathbf f_{\text{int}}$, $\mathbf K_\sigma$, la tangente (4e-11 por diferencias finitas), $\mathbf K(\mathbf 0)$ = padre, el giro rígido (≤ 4e-16), la objetividad, la conversión a Cauchy, $\mathbf f$ y $\mathbf K_L$ de la presión seguidora en 2D y 3D con sus signos, y que el 3EI/R³ del anillo supone presión seguidora (con 4.5 para la dirigida al centro y 4.0 para la muerta). Aplicado en esta spec: la condición de simetría de $\mathbf K_L$ (la primera versión, «superficie cerrada o contorno fijo», no era exacta: la cumplían casos no simétricos y la incumplían los planos de simetría y los rodillos, §12), la cuadratura exacta obligatoria y las coordenadas relativas de la presión seguidora (§12), el signo de ZT, la redacción del 5 % (§0), la asimetría aparente de la fluencia (§3), la precisión de Rayleigh (§15), el signo del contrato y las pruebas de aceptación (escala de los ceros, objetividad de $\mathbf f_{\text{int}}$ y derivada de la energía, F general en 3D con ortótropo, residuo del parche, criterio de simetría, espesores distintos, redondeo con presión seguidora, contraprueba del anillo).
- **2026-11-29** · **Revisión del plan por el arquitecto** (`informes/arquitecto/revision_plan_adr0046_2026-11-29.md`): «cambios antes de programar». Adoptado en el ADR 0046: conversión de salida desde el almacén para las tres rutas (VTK por celda, nube de puntos, historia) con $S_{33}$ del material aplicado a $\mathbf S$ (§14); energías por zona por `nodal_forces`; guardas desde el paso 1 para que ningún commit intermedio dé resultados falsos sin aviso; elemento invertido capturado en el corrector; opción de malla para mallas mixtas; la presión seguidora a un ADR propio (0047), porque 14 grupos de sitios suponen una carga fija. Pregunta nueva Q11 y textos nuevos en Q8.
- **2026-11-29** · **Preguntas para el usuario**, una a la vez (recomendación entre paréntesis; las de Q4–Q6 son del teórico). Orden propuesto: las que condicionan los pasos 1–3 primero (Q4, Q5, Q2, Q6, Q3, Q9, Q10, Q11, Q7), Q1 antes del paso 4 y los textos de Q8 con la implementación:
  - **Q1. Campo de presión**: ¿$p(\cdot)$ se evalúa en la posición de referencia del punto (la presión viaja con el material) o en la actual (presión hidrostática con la profundidad actual, con un término más en $\mathbf K_L$)? (Referencia en N1: es la que da el momento que sigue a la sección del voladizo de N1.1; la hidrostática actual, como carga aparte cuando haya un caso. El teórico está de acuerdo; con $p(\mathbf X)$ no uniforme $\mathbf K_L$ no es simétrica y el aviso de estabilidad queda «sin evaluar».)
  - **Q2. Interfaces, adherencia y contacto con elementos TL**: sus ejes son fijos en la referencia y con giros grandes darían salto normal y tangencial en ejes equivocados. ¿Error al combinarlos o se admiten? (Error con un mensaje claro hasta que exista su variante con ejes actuales.)
  - **Q3. Deformación reportada**: ¿$\mathbf E$ de Green-Lagrange, la que recibe el material y la del aviso de rango, u otra? ($\mathbf E$.)
  - **Q4. Análisis lineal con elementos de cinemática no lineal** (TL y corrotacionales; incluye el pendiente de los corrotacionales, energía disipada ≈ −5 % con `LinearSolver` y desplazamientos grandes). Hoy se resuelve lineal y se reporta con cinemática no lineal: en un voladizo de sólidos L/h = 20 da −18.5 % de «energía disipada» con una flecha del 1 % de L y −1854 % con el 10 %, y el residuo es 130 veces la carga (*calculado* por el teórico). (El elemento se comporta en un paso lineal como su linealización en el estado base: con base u = 0, resultados idénticos a los del padre, balance de energía exacto; el aviso de rango dice cuándo el lineal no es creíble. Alternativa: rechazar la combinación.)
  - **Q5. Amortiguamiento de Rayleigh** $\beta\mathbf K_0$ con elementos TL: frena un giro rígido a razón de miles por segundo con valores corrientes (§15). (No admitirlo en silencio: rechazar β ≠ 0 con TL hasta que exista la forma objetiva $\beta\,\mathbf K_M(\mathbf u)$, con su spec; un aviso no basta.)
  - **Q6. Perturbación lineal sobre una etapa TL**: ¿qué esfuerzo reporta? (Incrementos linealizados en el estado base: $\delta\mathbf E = \mathbf B_L(\mathbf u_0)\delta\mathbf u$, $\delta\mathbf S = \mathbb C_t:\delta\mathbf E$ y $\delta\boldsymbol\sigma$ linealizado; superponibles entre sí, no se suman al estado base como esfuerzo total; modal y pandeo con $\mathbf K_M + \mathbf K_\sigma + \lambda\mathbf K_L$ del estado base. Es la misma regla de Q4 con base $\mathbf u_0 \neq \mathbf 0$.)
  - **Q9. Cauchy en esfuerzo plano**: ¿$J = \det\mathbf F_{2\times2}$ (a) o $J = \det\mathbf F_{2\times2}\,\lambda_3$ con el $E_{33}$ del material (b)? (La (a), del teórico: coherente con el espesor constante de N1 y con la presión seguidora.)
  - **Q10. Aviso de rango en esfuerzo plano**: ¿la medida incluye el $E_{33}$ del material cuando lo expone? Sin él, con plasticidad el espesor puede deformarse 2 % sin aviso con el umbral de 1 % (§14). (Incluirlo.)
  - **Q7. Escala de la deformada** en las figuras: hoy «auto» = 5 % del tamaño, que encoge la deformada con desplazamientos grandes. ¿Escala real (1) por omisión en los modelos con elementos TL? (Sí.)
  - **Q8. Textos** del elemento invertido, de `follower: true` en un elemento de cinemática lineal (error), de la presión sobre una cara TL antes del paso 4 (error salvo `follower: false`), de las combinaciones que se rechacen (Q2, Q4, Q5, Q6), de la zona de energía con elementos de cinemática no lineal antes del paso 3, del arco por disipación con TL o corrotacionales y de la herramienta de soluciones manufacturadas con TL: se presentan con la implementación, como los del ADR 0045.
  - **Q11. Ejes de los ángulos guardados** (`STATE_ANGLES`; hoy sólo el ángulo θ de la normal de la grieta fija, `FixedSmearedCrack2D`, que se escribe en el archivo por puntos de integración; los ejes de ortotropía son datos de entrada, no salida): hoy se reportan en los ejes de la referencia; con giros grandes no coinciden con lo que se ve en la deformada. ¿Se reportan en la referencia, girados a la configuración deformada, o ambos? (Por decidir; el material los usa en la referencia.)
- **2026-11-30** · **Respuestas del usuario**:
  - **Q4 → opción 1**: en un análisis lineal, los elementos de cinemática no lineal (TL y corrotacionales) se comportan como su linealización en el estado base; con base u = 0, idénticos al padre (§9; ADR 0046, punto 10). Corrección dada al usuario después de su respuesta: la recomendación decía que el aviso de rango existente avisaría con giros grandes, y no es así: ese aviso sólo está en los análisis no lineales. La recomendación se mantiene (con el padre pasa lo mismo); un aviso de giros grandes en el análisis lineal queda como mejora posible, a decidir por el usuario.
  - **Q5 → opción 1**: con elementos TL, Rayleigh con β ≠ 0 es error (el mensaje sugiere α) hasta que exista la forma objetiva $\beta\,\mathbf K_M(\mathbf u)\,\mathbf v$, como pieza propia con su spec (§15). Los corrotacionales en dinámica usan hoy la misma $\beta\,\mathbf K_0$: el efecto es una *hipótesis* por el mismo razonamiento; se mide antes de tocarlos y, si se confirma, va al usuario como pregunta aparte.
  - **Q2 → opción 1**: un modelo que combina elementos TL con interfaces (cohesivas o de contacto con fricción) o con adherencia barra–sólido es error, hasta que exista la variante con ejes que giran con la junta, como pieza propia con su spec. Razón: con ejes fijos de la referencia, una junta girada 30° con abertura δ lee 0.87δ de abertura y 0.5δ de deslizamiento, y a 90° todo deslizamiento (*calculado*); con fricción, activa una fricción inexistente. La adherencia con barras corrotacionales tendría hoy el mismo defecto (*hipótesis*): se mide con la de Rayleigh y, si se confirma, va al usuario aparte.
  - **Q6 → aplazada** (orden de trabajo, 2026-11-30): una perturbación lineal sobre sólidos no reporta esfuerzos por ninguna ruta (*medido*, `informes/prototipos_2026-11-30/perturbacion_solidos/`): en Python, su `SolveResult` sólo lleva fuerzas internas de elementos 1D; desde el YAML, la etapa de perturbación no escribe nada (historia, VTK y diagramas tienen sólo la etapa base, también con marcos), aunque el programa dice «resultados en <carpeta>». Lo que sí da sobre una etapa TL ya sigue la regla de Q4 con base $\mathbf u_0 \neq \mathbf 0$: desplazamientos y reacciones con $\mathbf K_T(\mathbf u_0) = \mathbf K_M + \mathbf K_\sigma$ (ADR 0031), y el modal y el pandeo sobre una etapa usan esa misma tangente ($\lambda\mathbf K_L$ con la presión seguidora, paso 4). El esfuerzo de la perturbación (la recomendación del teórico de arriba) se decide cuando la etapa de perturbación escriba sus resultados, con el frente de la salida de los análisis dinámicos.
  - **Q3 → opción 2** (contra la recomendación del teórico, que era sólo $\mathbf E$; la de la IA era la 2): se reportan las dos deformaciones, Almansi con Cauchy en ejes actuales (`var: strain`) y Green-Lagrange con PK2 en ejes de la referencia (`var: green_lagrange_strain`) (§14). Razón: el usuario eligió los dos esfuerzos, y con sólo $\mathbf E$ la deformación y el esfuerzo de Cauchy de una misma fibra saldrían en componentes distintas tras un giro grande. Corrección dada al usuario: se le dijo que con deformaciones pequeñas las dos medidas difieren menos del 1 %; difieren en una fracción ≈ 2ε, 2 % con 1 % de alargamiento (*calculado*).
  - **Q9 → opción (a)**: en esfuerzo plano, $J = \det\mathbf F_{2\times2}$ con espesor constante (§14): coherente con la cinemática de N1 (§2) y con la presión seguidora, que usa $t_0$; σ × longitud actual × $t_0$ da la fuerza exacta. No es el Cauchy de la pieza adelgazada: difiere $O(\varepsilon)$ (257.54 frente a 260.10 con 2 % de alargamiento isócoro, *calculado* por el teórico). El espesor variable corresponde a N2, donde entra en la cinemática.
  - **Q10 → opción 1**: en esfuerzo plano, la medida del aviso de rango incluye el $E_{33}$ del material cuando lo da (§14). Razón: sin él, con flujo plástico isócoro la placa puede adelgazarse 2 % con 1 % en el plano sin aviso (*calculado* por el teórico), y el aviso es el que vigila el espesor constante que fija Q9.
  - **Q11 → opción 3**: el ángulo de la grieta fija se reporta en los dos ejes, el de la referencia (el que usa el material) y el de la deformada ($\mathbf F^{-\top}\mathbf n_0$), por coherencia con Q3 (§14). Ejemplo: grieta vertical en la punta de un voladizo girado 90°: 0° en la referencia, 90° en la deformada.
  - **Q7 → opción 1**: `scale: auto` de la figura de la deformada es la escala real en los modelos con elementos de cinemática no lineal (TL y corrotacionales; también cambia la figura de los corrotacionales de hoy); los demás, la regla del 5 % (§14). Con esto quedan respondidas todas las preguntas antes de programar, salvo Q1 (antes del paso 4) y los textos de Q8 (con la implementación).
- **2026-11-30** · **Las dos hipótesis de Q5 y Q2 sobre los elementos de hoy, medidas** (guiones en `informes/prototipos_2026-11-30/giro_rigido_rayleigh/` y `informes/prototipos_2026-11-30/adherencia_corot/`):
  - **Rayleigh β con corrotacionales: confirmado.** `NewtonNewmarkSolver`, `NewtonHHTSolver` y `CentralDifferenceSolver` con `nonlinear: true` arman $\mathbf C = \alpha\mathbf M + \beta\mathbf K_0$ con la rigidez de $\mathbf u = \mathbf 0$, constante (*leído en el código*). *Medido*: una barra (`Truss2DCorot`) o un marco (`Frame2DEulerCorot`) articulado que gira libre a una vuelta por segundo, con β para ξ = 5 % en su frecuencia axial, se detiene a los 17.2° (17.16° con la fórmula $\dot\theta(\theta) = \omega_0 - (c/m)(\theta/2 - \mathrm{sen}\,2\theta/4)$, *calculado*); sin amortiguamiento da la vuelta (360.0°) y con α se frena lo que corresponde a α. Con giros pequeños también pesa: una columna en voladizo de 8 marcos con β para ξ = 2 % en el modo 1 mide 1.99 / 2.14 / 2.73 % con derivas de 0.5 / 2 / 5 % y L/r = 52, y 2.02 / 2.51 / 3.80 % con L/r = 104, frente a 1.98 % con marcos lineales; sin amortiguamiento los dos modelos coinciden. Ninguna prueba ni ejemplo combina corrotacionales con β en dinámica (*medido*).
  - **Respuesta del usuario («la 1»)**: con elementos corrotacionales, Rayleigh con β ≠ 0 en un análisis dinámico no lineal es error (el mensaje sugiere α; su texto, con Q8), la misma regla que con TL, hasta la forma objetiva $\beta\,\mathbf K_M(\mathbf u)\,\mathbf v$, pieza propia con su spec, que levantará las dos. Se programa con las guardas del paso 1. Los integradores lineales (`NewmarkSolver`, `HHTSolver`, diferencia central lineal) no cambian: son la linealización en $\mathbf u = \mathbf 0$ (Q4), con la que $\beta\mathbf K_0$ es coherente. Alternativas que el usuario descartó: un aviso en lugar del error, o programar ya la forma objetiva.
  - **Adherencia con barras corrotacionales: el defecto existe, sin decisión nueva.** La interfaz de adherencia mide con los ejes de la referencia (*leído*: `bond_interface.py`, `R` fija al construir). *Medido* con un campo impuesto (giro rígido θ más 1 mm de deslizamiento real a lo largo del eje girado): deslizamiento leído s·cos θ y apertura normal espuria s·sen θ (0.017 mm con 1°, 0.17 mm con 10°). Pero el anfitrión de pequeñas deformaciones ya recibe con 1° de giro rígido un esfuerzo espurio de 5.7 MPa en concreto de 30 GPa (*calculado*, $\varepsilon = \cos\theta - 1$), por encima de su resistencia a tracción: el defecto de la adherencia sólo importaría con anfitriones TL, que Q2 ya hace error.
- **2026-11-30** · **Q8, textos de los mensajes del paso 1: aprobados tal cual por el usuario** («los apruebo tal cual»). Elemento invertido (`ElementInversionError`: «<Elemento>(id=…) invertido: det F = … ≤ 0 en su punto de integración …»; el paso se repite más corto); presión sobre cara TL sin `follower` (seguidora por omisión, todavía no disponible; `follower: false` o `t`); `follower: true` en un elemento de cinemática lineal (la presión es siempre muerta; quitar `follower`); Rayleigh con β y elementos de desplazamientos grandes (frena los giros de cuerpo rígido; usar sólo α); TL con interfaces o adherencia (ejes fijos de la configuración inicial; «use los sólidos de cinemática lineal o quite las interfaces»); energía por zona con elementos de cinemática no lineal (no disponible; las del modelo completo sí); arco por disipación (supone cinemática lineal; «Use ArcLengthSolver»); soluciones manufacturadas (cinemática lineal; usar los padres). Quedan pendientes los textos de la presión seguidora (paso 4) y los de la linealización de los corrotacionales si los hubiera.
- **2026-11-30** · **Verificación del paso 1 por el teórico** (`informes/teorico/verificacion_teorica_2026-11-30_quad4tl_paso1.md`; guiones en `informes/prototipos_2026-11-30/quad4tl_paso1_teorico/`): «sí al commit». Referencia tensorial independiente; K, f, E, S, energía y fuerzas nodales al redondeo en los 10 elementos; roturas a propósito detectadas (permutación 23↔13, K_σ, Fᵀ en B_L). Hallazgos menores: (1) ampliar las pruebas a los 10 elementos y al daño; (2) en el análisis lineal TL = padre al redondeo (3e-14 a 5e-12), no bit a bit, porque el padre va por lotes; (3) det F = 0 exacto puede no lanzar en Tri3TL (det F = +4.4e-16): se deja el criterio J > 0 de §13 (el teórico recomienda no añadir tolerancia); (4) sólo `Elastic2D` y `VonMises2D` dan E₃₃ (Q10): con los demás de esfuerzo plano el aviso usa el plano; (5) preexistente: Tet10 con aristas curvas no pasa el parche con `tet_4` (2e-3, igual el padre).
- **2026-11-30** · **Verificación de la linealización de los corrotacionales en el análisis lineal** (`informes/teorico/verificacion_teorica_2026-11-30_corot_lineal.md`; guiones en `informes/prototipos_2026-11-30/corot_lineal_teorico/`): «sí al commit, con cambios menores». Con base sin esfuerzos cada corrotacional da lo de su elemento lineal (U, R, N/V/M y diagramas ≤ 1.7e-14; balance de energía exacto) y los análisis no lineales, la perturbación y el modal no cambiaron ni un bit frente a `3fed784` (152 arreglos, *medido*). Atendidos en el código: la rigidez linealizada es siempre K_M + K_σ(q₀); la energía de un cable pretensado incluye ½·uᵀK_σ(q₀)·u; el marco no envuelve θ̄ en modo linealizado; la perturbación lineal sobre un análisis lineal sigue su cinemática (superponible); el marco suma K_σ(q₀)·u en `nodal_forces`. **Abiertas para el usuario** (no son regresiones; en orden):
  - **Q12. Fuerzas internas en u = 0 no equilibradas en un análisis lineal** (p. ej. cables pretensados en V): `LinearSolver` resuelve K₀·U = F y omite F_int(0); el desplazamiento sale con el signo contrario (*medido*: u_y = −2.8e-4 frente a +0.0140 de la linealización y +0.0143 del no lineal) y las reacciones no equilibran la carga (ΣR + F = 1.0e6 con F = 2e4). Opciones: (a) resolver K₀·U = F − F_int(0), la primera iteración de Newton desde u = 0 (recomendación del teórico y de la IA); (b) error o aviso cuando F_int(0) no se equilibra en los grados de libertad libres.
  - **Q13. Integradores dinámicos lineales** (`NewmarkSolver`, `HHTSolver`, diferencia central lineal): reportan las fuerzas y esfuerzos con la cinemática no lineal (N 6.4 % distinto del de `Truss2D` con los mismos desplazamientos, *medido*). La decisión del 2026-11-30 dice que «son la linealización en u = 0»; ¿se aplica también a su salida (como en `LinearSolver`)? Hoy, pendiente explícito.
- **2026-11-30** · **Q12 → opción 1** («opcion 1»): el análisis lineal resuelve K₀·U = F − F_int(0), la linealización completa en u = 0 (la primera iteración de Newton desde u = 0); sin fuerzas iniciales no cambia nada. Programado en `LinearSolver` (F_int(0) se evalúa una vez, linealizada, al factorizar). *Medido*: en los cables pretensados en V el nudo sube y el equilibrio en el nudo libre y el global son exactos (`tests/test_corot_linear_analysis.py`). Descartada: error o aviso cuando F_int(0) no se equilibra.
- **2026-11-30** · **Revisión del diff por el arquitecto** (`informes/arquitecto/revision_diff_adr0046_paso1_2026-11-30.md`): «cambios antes del commit». Su A1 es Q13 con más alcance: los integradores lineales en el tiempo nunca evalúan los elementos, así que un TL reporta σ = 0 en todas las rutas de salida y el padre en la nube de puntos y la historia (defecto anterior, *medido*). B5, para el usuario: con `kinematics: total_lagrangian`, las barras y marcos sin variante TL siguen en pequeños desplazamientos sin aviso.
- **2026-11-30** · **Q13 → opción 1** («opcion 1»): los integradores lineales en el tiempo (`NewmarkSolver`, `HHTSolver`, diferencia central lineal) son la linealización en u = 0 también en su salida. Al empezar evalúan los elementos en $\mathbf u_0$ con `compute_linearized_state` y confirman sólo su cinemática, sin variables internas ni esfuerzos (lo que reevalúa desde el estado confirmado, las fuerzas internas de los corrotacionales y `element_forces_history`, usa así la cinemática linealizada; corrección tras la revisión del arquitecto, entrada siguiente); la salida del YAML evalúa los elementos linealizados en cada instante que escribe y lee el estado de prueba, sin confirmarlo, porque confirmar en cada instante escrito haría depender la salida de un material con historia de la frecuencia de escritura. Coste: un ensamblaje por instante escrito. Corrige también el defecto anterior del padre (σ = 0 en la nube de puntos y la historia). *Medido* (`tests/test_linear_time_integrators_output.py`): TL = padre en celda VTK, nube de puntos, historia y archivo final con los tres integradores y en etapas; barra corrotacional = lineal en `element_forces_history`, su reconstrucción, la historia y las celdas VTK; con daño, la salida del instante 16 y del 24 es la misma escribiendo en cada paso o cada 8. Cada prueba falla al quitar la pieza que protege (cinco mutaciones).
  - **Q15. Fuerzas iniciales no equilibradas en los integradores lineales en el tiempo** (hallazgo al programar Q13): resuelven $\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf K_0\mathbf u = \mathbf F$ sin $\mathbf F_{\text{int}}(\mathbf 0)$, como `LinearSolver` antes de Q12. *Medido* (`informes/prototipos_2026-11-30/q15_newmark_fuerzas_iniciales/`): cables pretensados en V con masa en el nudo y sin carga: `LinearSolver` sube el nudo 1.43 cm, `NewtonNewmarkSolver` lo sube 22.4 cm en 0.02 s y `NewmarkSolver` lo deja quieto. **Decidida el 2026-12-07 (opción 1; entrada de esa fecha).**
- **2026-11-30** · **Revisión del arquitecto del arreglo de Q13** (`informes/arquitecto/revision_a1_q13_2026-11-30.md`; guiones en `informes/prototipos_2026-11-30/arquitecto_a1/`): «cambios antes del commit», atendidos. (A1) Confirmar el estado entero en $\mathbf u_0$ hacía depender la salida de un material con historia de dónde se parte el análisis en etapas (hasta 70 % del σ con daño, *medido*) y, tras un estático no lineal con TL y plasticidad, escribía deformación plástica que nadie calculó (α 0.064 → 0.121, *medido*): ahora se confirma sólo la cinemática (`Assembler.commit_linearized_kinematics`). Es la implementación de la opción 1 que aprobó el usuario («la salida evalúa con la linealización»), no una decisión nueva: confirmar las variables internas fue un detalle de la IA que no se le presentó. (A2) El archivo final vuelve a evaluar (una etapa modal posterior dejaba otra cinemática: 2358 %). (M1) La confirmación de la cinemática está en un solo sitio, el instante 0 de la traza de todo solver de rigidez fija, con un barrido derivado del registro. (M2) La API de Python lo documenta en `run_transient`. Pruebas: 13 en `tests/test_linear_time_integrators_output.py`, entre ellas «partir en etapas no cambia la salida» y «el archivo final es el último instante aunque siga una etapa modal»; cada arreglo, con su mutación detectada.
  - **Q16. Materiales con historia en los análisis de rigidez fija** (remitido por el arquitecto al teórico; comportamiento anterior, no lo introduce Q13): el estático lineal y los integradores lineales resuelven con la rigidez de $\mathbf u = \mathbf 0$, pero la salida evalúa el material (daño, plasticidad) en la deformación linealizada desde el estado inicial: el daño reportado sube y baja en el tiempo (0.60, 0.54, 0, 0, 0.31 a 8, 12, 16, 20 y 24 ms, *medido*), y los esfuerzos y $\mathbf F_{\text{int}}$ reportados no equilibran $\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf K_0\mathbf u$ (son el material evaluado en $\boldsymbol\varepsilon_{\text{lin}}$, no $\mathbb C_0:\boldsymbol\varepsilon$). Opciones a estudiar: reportar $\mathbb C_0:\boldsymbol\varepsilon$, rechazar materiales con historia en esos análisis, o dejarlo. Caso más (2026-12-07, *medido* al programar Q15): un material unilateral (cable) en un análisis de rigidez fija. Los cables en V sin carga oscilan hasta el doble del estático lineal; desde los pasos 21–22 su alargamiento linealizado cae por debajo de la pretensión (−5.25 mm frente a +5.385 mm), el material deja de dar fuerza y la salida de los elementos se separa de $\mathbf F_{\text{int}}(\mathbf 0) + \mathbf K_0\mathbf u$, que sigue resolviendo el integrador (8·10⁴ N frente a −2.4·10³ N en una reacción). Otro caso (2026-12-07, *medido* por el teórico, `informes/prototipos_2026-12-07/q15_teorico/v3_historia.py`): un integrador lineal que continúa un estático no lineal con plasticidad. `initial_internal_forces` evalúa $\mathbf F_{\text{int}}(\mathbf 0)$ con el estado confirmado, que no es cero (barra `Elastoplastic1D` cargada a 1.2·σ_y·A: −9.55·10⁵ N), y la rigidez del análisis es la tangente elastoplástica; la respuesta cambia 78 % respecto a la de antes de Q15, y ninguna de las dos es una linealización coherente: la constante coherente alrededor del estado de la etapa sería $\mathbf F_{\text{int}}(\mathbf u_s) - \mathbf K\mathbf u_s$. Pendiente de presentar al usuario.
- **2026-12-07** · **Q14 (= B5 del arquitecto) → opción 1** («Ok la 1»): con `mesh_kinematics: total_lagrangian` o `kinematics: total_lagrangian` en un grupo, una barra o un marco de pequeños desplazamientos sin variante de Lagrangiano total es **error** al leer la malla, para que ninguna parte del modelo quede en desplazamientos pequeños sin que se note (antes se quedaba así sin aviso, *leído en el código*). El mensaje nombra el elemento y propone su corrotacional, si existe (`Truss2D` → `Truss2DCorot`, `Truss3D` → `Truss3DCorot`, `Frame2DEuler` → `Frame2DEulerCorot`; no lo hay para `Frame2DTimoshenko`, `Frame3D` ni las barras cuadráticas), o `kinematics: small_strain` en su grupo; en la malla entera, `mesh_element` y `mesh_kinematics`. Los corrotacionales y las variantes TL no cambian; los térmicos quedan fuera de la regla (no tienen cinemática). Descartadas: un aviso, y la sustitución automática por el corrotacional (cambiaría la formulación sin que el usuario la elija, y no vale para todos). La alternativa se deriva del contrato `Element.LINEARIZATION` del corrotacional, y un barrido comprueba que su rigidez en u = 0 es la del elemento lineal. *Medido*: `tests/test_solid_tl_guards.py` (error con y sin alternativa, las dos salidas del mensaje construyen el modelo, barrido del registro) y `tests/test_element_contract_sweep.py`; tres mutaciones detectadas.
- **2026-12-07** · **Q15 → opción 1** («la 1»): los integradores lineales en el tiempo (`NewmarkSolver`, `HHTSolver`, `CentralDifferenceSolver` lineal) son la linealización completa en $\mathbf u = \mathbf 0$ también con esfuerzos iniciales: $\mathbf M\ddot{\mathbf u} + \mathbf C\dot{\mathbf u} + \mathbf K_0\mathbf u = \mathbf F(t) - \mathbf F_{\text{int}}(\mathbf 0)$, la misma regla que Q12 para el estático. $\mathbf F_{\text{int}}(\mathbf 0)$ se evalúa una vez con la cinemática linealizada (`initial_internal_forces`, compartida con `LinearSolver`) y entra en el término constante con los apoyos prescritos (en HHT una sola vez: sus pesos $1+\alpha$ y $-\alpha$ suman 1), en la comprobación de equilibrio al continuar un estático y en las reacciones. Con el estado inicial virgen y sin esfuerzos iniciales nada cambia (bit a bit frente a `f2ef9db`, *medido* por el teórico). Descartadas: error o aviso cuando $\mathbf F_{\text{int}}(\mathbf 0)$ no se equilibra; dejarlo. *Medido* (`tests/test_linear_dynamics_initial_forces.py`, cables en V con masa): en reposo en la solución del estático lineal el nudo no se mueve con los tres integradores (antes caía); desde $\mathbf u = \mathbf 0$, Newmark da la solución discreta exacta $u_s(1 - \cos n\theta)$, $\theta = 2\arctan(\omega\Delta t/2)$, hasta el doble del estático (la *hipótesis* de la pregunta, confirmada); las reacciones son las fuerzas de los cables linealizados sobre los apoyos y, en Newmark y diferencia central, equilibran la inercia. Siete mutaciones detectadas (`informes/prototipos_2026-12-07/q15_mutaciones/`, con la comprobación de equilibrio al continuar el estático lineal). Verificación del teórico (`informes/teorico/verificacion_teorica_2026-12-07_q15.md`): «sí al commit, con cambios menores», atendidos (prueba de continuación, specs con $\mathbf F_\text{dir}$ completo, frase acotada); coincide con su referencia independiente a 2·10⁻¹³ con pretensión, apoyo prescrito, Rayleigh α y β y carga variable. Corrección de paso: la spec `LinearSolver` no recogía Q12; se añadió con esta entrada.
