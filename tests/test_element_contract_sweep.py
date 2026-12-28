"""Barrido del contrato `Element` sobre **todo** el registro.

Contraparte de `tests/test_material_contract_sweep.py` para la otra mitad del
catálogo. Misma motivación: ningún test del proyecto itera `ElementRegistry`,
así que los barridos genéricos enumeran elementos a mano y un elemento nuevo
sólo entra donde alguien lo añada explícitamente.

Este archivo recorre el registro completo y exige a cada elemento el contrato
declarado en `solidum/core/element.py`, más las propiedades que todo elemento
finito debe cumplir con independencia de su formulación. El elemento número 24
queda cubierto el día que se registra.

Qué se verifica y por qué
-------------------------
1. **Contrato declarativo**: `DOF_NAMES`, `STRAIN_DIM`/`FLUX_DIM`,
   `N_INTEGRATION_POINTS`, `PRESERVES_SYMMETRY`, `ACCEPTS_UNILATERAL`,
   `GEOMETRICALLY_NONLINEAR`. Es lo que consumen el registro de DOFs, la
   validación material/elemento, el despachador algebraico (ADR 0003) y la
   red de seguridad de los solvers estáticos no lineales (ADR 0019). La
   última se contrasta además con la cinemática: con material elástico
   lineal, la rigidez de un elemento geométricamente lineal no depende del
   desplazamiento, y la de uno corrotacional sí.

2. **Simetría de la rigidez**: todo elemento derivado de un funcional de
   energía con cargas conservativas la tiene. Una `K` asimétrica con
   `PRESERVES_SYMMETRY = True` haría que el despachador eligiera Cholesky sobre
   una matriz inválida.

3. **Modos de sólido rígido**: `K·t = 0` para una traslación uniforme `t`. Es
   la propiedad más barata de comprobar y la que caza errores de signo en `B`,
   de ensamblaje local y de transformación a ejes globales. Un elemento que la
   incumple genera fuerzas espurias al mover la estructura sin deformarla.

4. **Masa**: total igual a `ρ·V` en consistente y en lumped. El lumping
   redistribuye masa entre DOFs pero **no puede crearla ni destruirla**, y esa
   conservación es lo que hace comparables los dos esquemas (ADR 0009).

5. **Validación defensiva**: `lumping` no soportado debe dar
   `NotImplementedError` con mensaje claro, y un material de dimensión
   incompatible debe rechazarse **al construir** y no como un `matmul` críptico
   tras varias iteraciones del solver.

Alcance
-------
Contrato estructural, no la física de cada formulación — eso lo cubren los
tests dedicados y los benchmarks de `tests/validation/`. Aquí se comprueba que
lo declarado y lo que ocurre en runtime concuerdan.

Los elementos térmicos (`Quad4Thermal`, `Hex8Thermal`) participan en lo que les
aplica: tienen `FLUX_DIM` en vez de `STRAIN_DIM` y su "masa" es la matriz de
capacidad, con unidades distintas. Se les exime de las comprobaciones que
presuponen DOFs de desplazamiento, no de las estructurales.

Los elementos de interfaz (`Interface2D4`, `Interface3D6`, `Interface3D8`)
tienen su rama, no una exención (ADR 0043): declaran `JUMP_DIM` y no
`STRAIN_DIM`, no tienen masa, y rechazan al construirse una ley que no sea de
interfaz de superficie. El tipo de cada elemento (deformación, flujo o salto)
sale de la clasificación única de `solidum.core.point_quantity`, la misma que
usan la salida, la calidad de malla y la herramienta de specs.

Arnés público para módulos de usuario
-------------------------------------
La batería recorre sólo las clases del programa principal; cada módulo de
usuario (ADR 0020) trae su barrido y la reutiliza sin tocar este archivo. Las
clases ``Test*`` no leen variables globales: piden los nombres, las fábricas y
las exenciones a un arnés, que se construye con :func:`arnes` y se pone delante
en la herencia. Piezas públicas: :func:`arnes`, :func:`nombres_de_paquete`,
:func:`rechazo_dimensional`, :func:`nodos`, las geometrías de referencia
(``TRI``, ``QUAD``, ``HEX_VERTICES``…), los materiales ``MAT_*`` y ``ESPESOR``
/ ``AREA``. Modelo: ``tests/user/discontinuities/test_disc_contratos.py``.
"""
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import solidum  # noqa: F401  — dispara el autodiscover que puebla el registro
from solidum.core.element import SUPPORTED_LUMPING, TOTAL_LAGRANGIAN, Element
from solidum.core.node import Node
from solidum.core.point_quantity import FLUX, JUMP, has_solid_point_output, point_quantity
from solidum.materials.cable_1d import CableMaterial1D
from solidum.materials.elastic import Elastic1D
from solidum.materials.elastic_2d import Elastic2D
from solidum.materials.elastic_3d import Elastic3D
from solidum.materials.interface import BondSlipMultilinear, CohesiveDamageMixedMode
from solidum.materials.thermal_conduction import ThermalConduction
from solidum.registry import ElementRegistry

from _programa_principal import nombres_programa_principal  # noqa: F401 — público para los arneses

RHO = 7850.0
MAT_1D = Elastic1D(E=2.0e11, density=RHO)
MAT_2D = Elastic2D(E=2.0e11, nu=0.3, density=RHO)
MAT_3D = Elastic3D(E=2.0e11, nu=0.3, density=RHO)
MAT_CABLE = CableMaterial1D(E=2.0e11, density=RHO)
MAT_TERM_2D = ThermalConduction(k=50.0, c=460.0, density=RHO, dim=2)
MAT_TERM_3D = ThermalConduction(k=50.0, c=460.0, density=RHO, dim=3)
# Ley de interfaz de superficie, elástica mientras el salto no pase el umbral
# (las comprobaciones usan saltos nulos o de 1e-6): tangente diag(K_e, β²K_e
# [, β²K_e]) simétrica y de rango completo, en 2D y en 3D.
MAT_INTERFAZ = CohesiveDamageMixedMode(sigma_t0=3.0e6, G_f=100.0, K_e=1.0e13, beta=1.0,
                                       softening="linear")
# Ley de interfaz de línea (barra–sólido): un elemento de superficie la rechaza.
MAT_INTERFAZ_LINEA = BondSlipMultilinear(points=[[1.0e-3, 5.0e6]], k_n=1.0e12)

ESPESOR = 0.01
AREA = 0.01


def nodos(coords):
    """Nodos numerados desde 1 con las coordenadas dadas."""
    return [Node(i + 1, list(p)) for i, p in enumerate(coords)]


# --- Geometrías de referencia -------------------------------------------
# Elementos rectos y bien formados: el barrido comprueba contrato, no
# robustez ante distorsión (eso es competencia de los patch tests).

LINEA_2D = ((0.0, 0.0), (1.0, 0.0))
LINEA_3D = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
# Línea cuadrática: extremos y nodo intermedio (orden [i, j, m]).
LINEA3_2D = LINEA_2D + ((0.5, 0.0),)
LINEA3_3D = LINEA_3D + ((0.5, 0.0, 0.0),)
TRI = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
QUAD = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
QUAD8 = ((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0),
         (1.0, 0.0), (2.0, 1.0), (1.0, 2.0), (0.0, 1.0))
QUAD9 = QUAD8 + ((1.0, 1.0),)
TRI6 = ((0.0, 0.0), (2.0, 0.0), (0.0, 2.0),
        (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))

HEX_VERTICES = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
                (1.0, 1.0, 1.0), (0.0, 1.0, 1.0))
HEX_ARISTAS = ((0.5, 0.0, 0.0), (1.0, 0.5, 0.0), (0.5, 1.0, 0.0),
               (0.0, 0.5, 0.0), (0.5, 0.0, 1.0), (1.0, 0.5, 1.0),
               (0.5, 1.0, 1.0), (0.0, 0.5, 1.0), (0.0, 0.0, 0.5),
               (1.0, 0.0, 0.5), (1.0, 1.0, 0.5), (0.0, 1.0, 0.5))
# Centros de cara en orden VTK_TRIQUADRATIC_HEXAHEDRON: (-x, +x, -y, +y, -z, +z).
HEX_CARAS = ((0.0, 0.5, 0.5), (1.0, 0.5, 0.5), (0.5, 0.0, 0.5),
             (0.5, 1.0, 0.5), (0.5, 0.5, 0.0), (0.5, 0.5, 1.0))
HEX20 = HEX_VERTICES + HEX_ARISTAS
HEX27 = HEX20 + HEX_CARAS + ((0.5, 0.5, 0.5),)

TET = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
TET10 = TET + ((0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.0),
               (0.0, 0.0, 0.5), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))

# Interfaces de espesor nulo con nodos coincidentes (holgura inicial nula),
# en el orden de los cohesivos de Abaqus: cara A y después cara B, cada nodo
# de B frente a su par de A (en 2D, 4 frente a 1 y 3 frente a 2).
INTERFAZ_2D = ((0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0))
# Cuadrática: esquinas primero (las de Interface2D4) y después los intermedios.
INTERFAZ_2D6 = INTERFAZ_2D + ((0.5, 0.0), (0.5, 0.0))
_CARA_TRI = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
_CARA_QUAD = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0))
INTERFAZ_3D6 = _CARA_TRI + _CARA_TRI
INTERFAZ_3D8 = _CARA_QUAD + _CARA_QUAD

# Volumen (o área×espesor, o longitud×área) de cada geometría, para contrastar
# la masa total contra ρ·V sin depender de la implementación del elemento.
V_LINEA = 1.0 * AREA
V_TRI = 0.5 * ESPESOR
V_QUAD = 1.0 * ESPESOR
V_QUAD8 = 4.0 * ESPESOR
V_TRI6 = 2.0 * ESPESOR
V_HEX = 1.0
V_TET = 1.0 / 6.0

# Fábrica por elemento: (constructor, volumen esperado). El constructor recibe
# la clase y pasa el material como tercer argumento posicional (lo exige
# `TestValidacionDefensiva`). El volumen es None cuando la comprobación de
# masa total no aplica: en los elementos térmicos la "masa" es la matriz de
# capacidad, ρ·c·V, otra magnitud.
FABRICAS = {
    'Quad4':        (lambda c: c(1, nodos(QUAD), MAT_2D, thickness=ESPESOR), V_QUAD),
    'Tri3':         (lambda c: c(1, nodos(TRI), MAT_2D, thickness=ESPESOR), V_TRI),
    'Quad8':        (lambda c: c(1, nodos(QUAD8), MAT_2D, thickness=ESPESOR), V_QUAD8),
    'Quad9':        (lambda c: c(1, nodos(QUAD9), MAT_2D, thickness=ESPESOR), V_QUAD8),
    'Tri6':         (lambda c: c(1, nodos(TRI6), MAT_2D, thickness=ESPESOR), V_TRI6),
    'Hex8':         (lambda c: c(1, nodos(HEX_VERTICES), MAT_3D), V_HEX),
    'Hex20':        (lambda c: c(1, nodos(HEX20), MAT_3D), V_HEX),
    'Hex27':        (lambda c: c(1, nodos(HEX27), MAT_3D), V_HEX),
    'Tet4':         (lambda c: c(1, nodos(TET), MAT_3D), V_TET),
    'Tet10':        (lambda c: c(1, nodos(TET10), MAT_3D), V_TET),
    'Truss2D':      (lambda c: c(1, nodos(LINEA_2D), MAT_1D, A=AREA), V_LINEA),
    'Truss2DCorot': (lambda c: c(1, nodos(LINEA_2D), MAT_1D, A=AREA), V_LINEA),
    'Truss3D':      (lambda c: c(1, nodos(LINEA_3D), MAT_1D, A=AREA), V_LINEA),
    'Truss3DCorot': (lambda c: c(1, nodos(LINEA_3D), MAT_1D, A=AREA), V_LINEA),
    'Truss2D3':     (lambda c: c(1, nodos(LINEA3_2D), MAT_1D, A=AREA), V_LINEA),
    'Truss3D3':     (lambda c: c(1, nodos(LINEA3_3D), MAT_1D, A=AREA), V_LINEA),
    'Cable2DCorot': (lambda c: c(1, nodos(LINEA_2D), MAT_CABLE, A=AREA), V_LINEA),
    'Cable3DCorot': (lambda c: c(1, nodos(LINEA_3D), MAT_CABLE, A=AREA), V_LINEA),
    'Frame2DEuler': (lambda c: c(1, nodos(LINEA_2D), MAT_1D, A=AREA, I=1.0e-5), V_LINEA),
    'Frame2DEulerCorot': (
        lambda c: c(1, nodos(LINEA_2D), MAT_1D, A=AREA, I=1.0e-5), V_LINEA),
    'Frame2DTimoshenko': (
        lambda c: c(1, nodos(LINEA_2D), MAT_1D, A=AREA, I=1.0e-5, As=0.008,
                    nu=0.3), V_LINEA),
    'Frame3D':      (lambda c: c(1, nodos(LINEA_3D), MAT_1D, A=AREA, Iy=1.0e-5,
                                 Iz=1.0e-5, J=2.0e-5, nu=0.3), V_LINEA),
    'Quad4Thermal': (lambda c: c(1, nodos(QUAD), MAT_TERM_2D,
                                 thickness=ESPESOR), None),
    'Hex8Thermal':  (lambda c: c(1, nodos(HEX_VERTICES), MAT_TERM_3D), None),
    # Interfaces: sin masa (volumen None).
    'Interface2D4': (lambda c: c(1, nodos(INTERFAZ_2D), MAT_INTERFAZ, thickness=ESPESOR), None),
    'Interface2D6': (lambda c: c(1, nodos(INTERFAZ_2D6), MAT_INTERFAZ, thickness=ESPESOR), None),
    'Interface3D6': (lambda c: c(1, nodos(INTERFAZ_3D6), MAT_INTERFAZ), None),
    'Interface3D8': (lambda c: c(1, nodos(INTERFAZ_3D8), MAT_INTERFAZ), None),
}
# Sólidos en Lagrangiano total (ADR 0046): los construye la fábrica de su
# padre (mismos nodos, parámetros y volumen). Se derivan del registro: la
# clase declara la formulación y hereda directamente del padre.
FABRICAS.update({
    nombre: FABRICAS[ElementRegistry.get(nombre).__bases__[-1].__name__]
    for nombre in ElementRegistry.names()
    if ElementRegistry.get(nombre).BATCH_FORMULATION == TOTAL_LAGRANGIAN
    and not ElementRegistry.get(nombre).__module__.startswith("solidum.user.")})


# --- Arnés de la batería --------------------------------------------------


def nombres_de_paquete(registry, paquete: str) -> list:
    """Nombres registrados cuya clase vive en ``paquete`` o en un subpaquete
    suyo (p. ej. ``'solidum.user.discontinuities'``)."""
    return [n for n in registry.names()
            if (registry.get(n).__module__ + ".").startswith(paquete + ".")]


def rechazo_dimensional(mensaje: str, material) -> bool:
    """El ``ValueError`` viene de la validación dimensional de la base
    (``Element._validate_material_compatibility``), que nombra ``STRAIN_DIM``."""
    return 'STRAIN_DIM' in mensaje


def rechazo_de_interfaz(mensaje: str, material) -> bool:
    """El ``ValueError`` viene de la validación de la ley de un elemento de
    interfaz (``InterfaceElement``), que exige un material de interfaz de
    superficie con ``JUMP_DIM`` componentes."""
    return 'material de interfaz de superficie' in mensaje


def arnes(nombres, fabricas, minimo=1, rechazo_de_material=rechazo_dimensional):
    """Mixin que fija qué elementos recorre la batería de contrato y cómo los
    construye.

    Las clases ``Test*`` de este archivo no leen variables globales: piden al
    arnés los nombres, las fábricas y las exenciones. El programa principal
    usa :data:`ARNES_PROGRAMA_PRINCIPAL`. Un módulo de usuario reutiliza la
    batería con su propio arnés, puesto delante en la herencia::

        ArnesModulo = arnes(lambda: nombres_de_paquete(ElementRegistry, 'solidum.user.<m>'),
                            {'MiElemento': (fabrica, volumen)})

        class TestMiContratoDeclarativo(ArnesModulo, TestContratoDeclarativo):
            pass

    Parameters
    ----------
    nombres : callable sin argumentos, o secuencia
        Nombres registrados que recorre la batería. Si es invocable, se evalúa
        en cada prueba: el registro puede crecer durante la sesión de pytest.
    fabricas : dict
        ``{nombre: (constructor, volumen)}``, como :data:`FABRICAS`. El
        constructor recibe la clase y le pasa el material como tercer
        argumento posicional; ``volumen`` es ``None`` si la comprobación de
        masa total no aplica.
    minimo : int
        Número mínimo de nombres; protege contra un barrido que pase por
        vacuidad si el registro no se poblara.
    rechazo_de_material : callable ``(mensaje, material) -> bool``
        Reconoce el ``ValueError`` legítimo al construir con un material de
        dimensión incompatible. Por omisión, el de la validación dimensional
        de la base.

    El tipo de cada elemento (térmico, de interfaz o de desplazamientos) no se
    declara en el arnés: lo da la clasificación única
    :func:`solidum.core.point_quantity.point_quantity` (ADR 0043 §3).
    """
    class Arnes:
        def nombres_barrido(self):
            return list(nombres() if callable(nombres) else nombres)

        def fabricas_barrido(self):
            return fabricas

        def minimo_barrido(self):
            return minimo

        def es_termico(self, nombre):
            """DOFs de temperatura (``FLUX_DIM``)."""
            return point_quantity(ElementRegistry.get(nombre)).kind == FLUX

        def es_interfaz(self, nombre):
            """Salto en ejes locales (``JUMP_DIM``)."""
            return point_quantity(ElementRegistry.get(nombre)).kind == JUMP

        def construir(self, nombre, clase=None):
            fabrica, _ = fabricas[nombre]
            return fabrica(clase if clase is not None else ElementRegistry.get(nombre))

        def volumen(self, nombre):
            return fabricas[nombre][1]

        def rechaza_por_el_material(self, mensaje, material):
            return rechazo_de_material(mensaje, material)

    return Arnes


ARNES_PROGRAMA_PRINCIPAL = arnes(
    lambda: nombres_programa_principal(ElementRegistry), FABRICAS, minimo=25)


def _rigidez(elemento):
    K = np.asarray(elemento.compute_global_stiffness(), dtype=float)
    return K


class TestRegistroCompleto(ARNES_PROGRAMA_PRINCIPAL, unittest.TestCase):
    """El barrido se mantiene sincronizado con el registro por construcción."""

    def test_todo_elemento_registrado_tiene_fabrica(self):
        """Guardián del andamiaje: registrar un elemento obliga a cubrirlo.

        Si este test falla, el arreglo NO es borrarlo: es añadir la fábrica que
        falta. Es lo que impide que el elemento N+1 quede fuera del barrido,
        que es exactamente lo que le pasó a `Orthotropic2D` entre los
        materiales.
        """
        registrados = set(self.nombres_barrido())
        cubiertos = set(self.fabricas_barrido())

        sin_cubrir = registrados - cubiertos
        self.assertFalse(
            sin_cubrir,
            f"Elementos registrados sin fábrica: {sorted(sin_cubrir)}. "
            f"Añádelos a las fábricas del arnés (FABRICAS en el programa "
            f"principal) para que entren en el barrido.")

        sobrantes = cubiertos - registrados
        self.assertFalse(
            sobrantes,
            f"Las fábricas del arnés tienen entradas de elementos que ya no se "
            f"registran: {sorted(sobrantes)}. Elimínalas.")

    def test_el_registro_no_esta_vacio(self):
        """Si el autodiscover se rompiera, el barrido pasaría por vacuidad."""
        self.assertGreaterEqual(len(self.nombres_barrido()), self.minimo_barrido())

    def test_todos_construyen(self):
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                self.assertEqual(elemento.id, 1)


class TestContratoDeclarativo(ARNES_PROGRAMA_PRINCIPAL, unittest.TestCase):
    """Atributos de clase exigidos por `solidum/core/element.py`."""

    def test_hereda_de_element(self):
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                self.assertTrue(issubclass(ElementRegistry.get(nombre), Element))

    def test_dof_names_no_vacio_y_sin_duplicados(self):
        """`DOF_NAMES` gobierna el registro de grados de libertad por nodo.

        Un duplicado produciría dos ecuaciones para el mismo DOF y una matriz
        singular mucho más adelante, sin señal en el punto de origen.
        """
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                clase = ElementRegistry.get(nombre)
                dofs = clase.DOF_NAMES
                self.assertTrue(dofs, f"{nombre}: DOF_NAMES vacío")
                self.assertEqual(
                    len(dofs), len(set(dofs)),
                    f"{nombre}: DOF_NAMES con duplicados: {dofs}")
                for d in dofs:
                    self.assertIsInstance(d, str)

    def test_dimension_del_material_declarada(self):
        """De desplazamientos declaran `STRAIN_DIM`; térmicos, `FLUX_DIM`; de
        interfaz, `JUMP_DIM`, y ninguno declara dos.

        La distinción es física (Reglas.md §5): el gradiente de temperatura es
        un vector genuino, no un tensor simétrico comprimido en Voigt, así que
        el elemento térmico no tiene `STRAIN_DIM` que declarar; el salto de una
        interfaz tampoco es una deformación. Un `STRAIN_DIM` en una interfaz la
        haría pasar por sólido en la salida y en la validación de materiales
        (ADR 0043 §3).
        """
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                clase = ElementRegistry.get(nombre)
                strain = getattr(clase, 'STRAIN_DIM', None)
                flux = getattr(clase, 'FLUX_DIM', None)
                jump = getattr(clase, 'JUMP_DIM', None)

                if self.es_termico(nombre):
                    self.assertIn(flux, (2, 3),
                                  f"{nombre}: FLUX_DIM debe ser 2 ó 3")
                    self.assertIsNone(strain, f"{nombre}: térmico con STRAIN_DIM")
                elif self.es_interfaz(nombre):
                    self.assertIn(jump, (2, 3),
                                  f"{nombre}: JUMP_DIM debe ser 2 ó 3")
                    self.assertIsNone(strain, f"{nombre}: interfaz con STRAIN_DIM")
                    self.assertIsNone(flux, f"{nombre}: interfaz con FLUX_DIM")
                else:
                    self.assertIn(strain, (1, 3, 6),
                                  f"{nombre}: STRAIN_DIM inválido")

    def test_n_integration_points_positivo_y_coherente(self):
        """`N_INTEGRATION_POINTS` dimensiona el `ElementState`.

        Si no coincidiera con los puntos que el elemento recorre de verdad, el
        estado interno se desalinearía silenciosamente entre iteraciones.
        """
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                n = elemento.N_INTEGRATION_POINTS
                self.assertIsInstance(n, int)
                self.assertGreaterEqual(n, 1)

                puntos = getattr(elemento, 'points', None)
                if puntos is not None:
                    self.assertEqual(
                        len(puntos), n,
                        f"{nombre}: N_INTEGRATION_POINTS={n} pero "
                        f"len(points)={len(puntos)}")

    def test_banderas_son_booleanas(self):
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                clase = ElementRegistry.get(nombre)
                self.assertIsInstance(clase.PRESERVES_SYMMETRY, bool)
                self.assertIsInstance(clase.ACCEPTS_UNILATERAL, bool)
                self.assertIsInstance(clase.GEOMETRICALLY_NONLINEAR, bool)

    def test_las_fuerzas_internas_declaradas_son_las_que_da_el_elemento(self):
        """``INTERNAL_FORCE_NAMES`` (ADR 0049, paso 5b): la salida la lee de la
        clase para comprobar al leer las columnas de la historia, los campos
        del VTK y la figura del diagrama, sin evaluar el elemento. Tiene que
        ser exactamente lo que da ``internal_forces`` (nombres y orden), y
        vacía en un elemento sin fuerzas internas."""
        from solidum.core.element import defines_element_forces
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                declaradas = type(elemento).INTERNAL_FORCE_NAMES
                self.assertIsInstance(declaradas, tuple)
                if not defines_element_forces(elemento):
                    self.assertEqual(declaradas, ())
                    continue
                U = np.zeros(len(elemento.get_global_dof_indices()))
                fuerzas = elemento.internal_forces(U)
                self.assertEqual(declaradas, tuple(fuerzas.components))

    def test_quien_conoce_su_energia_almacenada_la_da_como_un_numero(self):
        """La salida decide al leer el archivo, por la clase del elemento y de
        sus materiales (``_stored_energy_verdict``), si una energía de la
        historia está disponible, sin evaluarla (ADR 0049, paso 5b; revisión
        del diff, X3): el elemento que la conoce la da como un número finito,
        nunca ``None``."""
        from solidum.core.element import defines_stored_energy
        from solidum.utils.output_writer import _stored_energy_verdict
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                if not defines_stored_energy(elemento):
                    continue
                veredicto, _ = _stored_energy_verdict(elemento)
                U = np.zeros(len(elemento.get_global_dof_indices()))
                if veredicto == "known":
                    energia = elemento.stored_energy(U)
                    self.assertIsInstance(energia, float)
                    self.assertTrue(np.isfinite(energia))

    def test_no_linealidad_geometrica_declarada_dice_la_verdad(self):
        """`GEOMETRICALLY_NONLINEAR` decide si un pivote nulo de la tangente
        inicial es un error o un aviso (ADR 0019, 2026-09-30): un elemento
        corrotacional que olvidara declararlo convertiría en error un modelo
        que la rigidez geométrica puede estabilizar.

        Se evalúa la rigidez en ``u = 0`` y tras un giro rígido pequeño con un
        alargamiento uniforme (θ = 1e-3 rad, 1e-6; el alargamiento tensa los
        cables, que sin deformar no tienen rigidez). Con los materiales
        elásticos de las fábricas, la de un elemento geométricamente lineal
        no cambia: su matriz ``B`` es constante. La de uno corrotacional sí:
        gira con el elemento y suma la rigidez geométrica. Las deformaciones
        son del orden de 1e-6, bajo cualquier umbral de daño o fluencia.
        """
        theta, stretch = 1.0e-3, 1.0e-6
        c, s = np.cos(theta), np.sin(theta)
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                u = []
                for nodo in elemento.nodes:
                    x = np.zeros(3)
                    coords = np.asarray(nodo.coordinates, dtype=float)
                    x[:coords.size] = coords
                    giro = (1.0 + stretch) * np.array([c * x[0] - s * x[1],
                                                       s * x[0] + c * x[1], x[2]])
                    d = giro - x
                    valores = {'ux': d[0], 'uy': d[1], 'uz': d[2], 'rz': theta,
                               'rx': 0.0, 'ry': 0.0, 'T': 1.0}
                    u.extend(valores[dof] for dof in elemento.DOF_NAMES)
                u = np.asarray(u)
                K0 = np.asarray(elemento.compute_element_state(np.zeros_like(u))[0], float)
                K1 = np.asarray(elemento.compute_element_state(u)[0], float)
                escala = max(np.abs(K0).max(), np.abs(K1).max())
                cambia = not np.allclose(K1, K0, rtol=0.0, atol=1e-9 * escala)
                self.assertEqual(
                    elemento.GEOMETRICALLY_NONLINEAR, cambia,
                    f"{nombre}: GEOMETRICALLY_NONLINEAR="
                    f"{elemento.GEOMETRICALLY_NONLINEAR}, pero su rigidez "
                    f"{'cambia' if cambia else 'no cambia'} con un giro rígido")

    def test_linealizacion_declarada_dice_la_verdad(self):
        """``LINEARIZATION`` decide qué elemento sugiere el error de
        ``kinematics: total_lagrangian`` a quien declaró una barra o un marco
        sin variante (spec Quad4TL Q14): el sugerido debe ser la versión de
        desplazamientos grandes del declarado. Se comprueba que el elemento
        nombrado existe, es de pequeños desplazamientos con los mismos grados
        de libertad, y que su rigidez es la linealizada en ``u = 0`` del que
        lo declara, construidos con los mismos argumentos."""
        for nombre in self.nombres_barrido():
            lineal = ElementRegistry.get(nombre).LINEARIZATION
            if lineal is None:
                continue
            with self.subTest(elemento=nombre):
                clase_lineal = ElementRegistry.get(lineal)
                self.assertTrue(ElementRegistry.get(nombre).GEOMETRICALLY_NONLINEAR)
                self.assertFalse(clase_lineal.GEOMETRICALLY_NONLINEAR)
                self.assertEqual(ElementRegistry.get(nombre).DOF_NAMES, clase_lineal.DOF_NAMES)
                elemento = self.construir(nombre)
                referencia = self.fabricas_barrido()[nombre][0](clase_lineal)
                u0 = np.zeros(len(elemento.DOF_NAMES) * len(elemento.nodes))
                K = np.asarray(elemento.compute_linearized_state(u0)[0], float)
                K_ref = np.asarray(referencia.compute_element_state(u0)[0], float)
                np.testing.assert_allclose(K, K_ref, rtol=0.0, atol=1e-12 * np.abs(K_ref).max())

    def test_solo_los_preparados_aceptan_material_unilateral(self):
        """Un material unilateral (cable) en un elemento no preparado degenera
        la matriz global cuando la rigidez colapsa a cero. La base lo valida al
        construir; aquí se comprueba que la bandera dice la verdad.
        """
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                material = getattr(elemento, 'material', None)
                if material is None or not getattr(material, 'IS_UNILATERAL',
                                                   False):
                    continue
                self.assertTrue(
                    elemento.ACCEPTS_UNILATERAL,
                    f"{nombre} recibió un material unilateral sin declarar "
                    f"ACCEPTS_UNILATERAL")

    def test_admiten_la_presion_seguidora_los_de_cinematica_no_lineal_con_cargas_de_cara(self):
        """ADR 0047, punto 2 (B5): admite la presión seguidora todo elemento
        ``GEOMETRICALLY_NONLINEAR`` con cargas de borde o de cara, y ninguno de
        cinemática lineal (en ella la presión es siempre muerta, Reglas §5).
        Lo decide la función única ``supports_follower_pressure``."""
        from solidum.math.follower_pressure import supports_follower_pressure
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                clase = ElementRegistry.get(nombre)
                cargas_de_cara = (callable(getattr(clase, "compute_edge_traction", None))
                                  or callable(getattr(clase, "compute_face_traction", None)))
                if not getattr(clase, "GEOMETRICALLY_NONLINEAR", False):
                    self.assertFalse(supports_follower_pressure(clase),
                                     f"{nombre}: cinemática lineal con presión seguidora")
                elif cargas_de_cara:
                    self.assertTrue(supports_follower_pressure(clase),
                                    f"{nombre}: cinemática no lineal con cargas de cara y sin "
                                    f"presión seguidora")


class TestRigidezElemental(ARNES_PROGRAMA_PRINCIPAL, unittest.TestCase):
    """Propiedades que toda `K` elemental debe cumplir."""

    def test_forma_coherente_con_dofs(self):
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                esperado = len(elemento.nodes) * len(elemento.DOF_NAMES)
                K = _rigidez(elemento)
                self.assertEqual(K.shape, (esperado, esperado))

    def test_valores_finitos(self):
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                self.assertTrue(np.all(np.isfinite(_rigidez(self.construir(nombre)))))

    def test_simetria_cuando_se_declara(self):
        """`PRESERVES_SYMMETRY = True` es una promesa que el despachador cree.

        La capa algebraica (ADR 0003) la agrega con `material.IS_SYMMETRIC`
        para elegir backend: declararla con una `K` asimétrica llevaría a
        factorizar por Cholesky una matriz que no lo admite.
        """
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                if not elemento.PRESERVES_SYMMETRY:
                    continue
                material = getattr(elemento, 'material', None)
                if material is not None and not getattr(material,
                                                        'IS_SYMMETRIC', True):
                    continue    # la asimetría vendría del material, no del elemento

                K = _rigidez(elemento)
                escala = np.abs(K).max()
                np.testing.assert_allclose(
                    K, K.T, rtol=0.0, atol=1e-9 * escala,
                    err_msg=f"{nombre} declara PRESERVES_SYMMETRY pero su K "
                            f"no es simétrica")

    def test_traslacion_de_solido_rigido_no_genera_fuerzas(self):
        """`K · t = 0` para una traslación uniforme.

        Es la comprobación más barata con más poder de detección: caza errores
        de signo en `B`, de ensamblaje local y de transformación a ejes
        globales. Un elemento que la incumple genera fuerzas espurias al
        trasladar la estructura sin deformarla — y eso contamina cualquier
        análisis, lineal o no.

        Sólo se traslada; la rotación de sólido rígido es exacta en elementos
        lineales pero sólo infinitesimalmente en formulaciones corotacionales,
        así que exigirla aquí mezclaría contrato con formulación.
        """
        for nombre in self.nombres_barrido():
            if self.es_termico(nombre):
                continue    # sus DOFs son temperaturas: no hay traslación
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                dofs = elemento.DOF_NAMES
                K = _rigidez(elemento)
                # Un cable sin pretensión tiene K idénticamente nula (no
                # resiste compresión ni tiene rigidez geométrica sin tensión):
                # ahí la escala relativa degenera y el criterio correcto es
                # que el residuo sea nulo, que es justamente lo que ocurre.
                escala = max(np.abs(K).max(), 1.0)

                for eje, nombre_dof in enumerate(dofs):
                    if not nombre_dof.startswith('u'):
                        continue    # rotaciones: no son traslación
                    with self.subTest(dof=nombre_dof):
                        t = np.zeros(K.shape[0])
                        t[eje::len(dofs)] = 1.0
                        residuo = np.abs(K @ t).max()
                        self.assertLess(
                            residuo, 1e-9 * escala,
                            f"{nombre}: trasladar en {nombre_dof} genera "
                            f"fuerzas internas (residuo {residuo:.3e})")

    def test_semidefinida_positiva(self):
        """Sin material en régimen degradante, la energía de deformación no
        puede ser negativa: `K` es semidefinida positiva."""
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                K = _rigidez(self.construir(nombre))
                K_sim = 0.5 * (K + K.T)
                autovalores = np.linalg.eigvalsh(K_sim)
                escala = max(np.abs(autovalores).max(), 1.0)
                self.assertGreater(
                    autovalores.min(), -1e-9 * escala,
                    f"{nombre}: K tiene un autovalor negativo")


def _campo_afin_con_cortantes(el, k):
    """``(u, d, H)``: el campo afín ``u = H·(X − X₀)`` de los ``k`` grados de
    libertad de ``el`` (numerados en orden), con los cortantes distintos para
    que se vea el orden de Voigt; ``d``, la dimensión de la deformación (2 en
    los de Voigt de 3 componentes)."""
    d = 2 if el.STRAIN_DIM == 3 else 3
    H = 1.0e-3 * np.array([[1.0, 0.3, -0.2], [0.8, -0.4, 0.7], [0.1, 0.9, 0.6]])[:d, :d]
    X = el.get_coordinate_matrix(ndim=3)[:, :d]
    u = np.zeros(k)
    for a, node in enumerate(el.nodes):
        disp = H @ (X[a] - X[0])
        for j, dof in enumerate(("ux", "uy", "uz")[:d]):
            u[node.dofs[dof]] = disp[j]
    return u, d, H


class TestDeformacionDeSalida(ARNES_PROGRAMA_PRINCIPAL, unittest.TestCase):
    """Acceso único a las medidas por punto de la salida,
    ``Element.output_point_fields`` (serie H3; revisiones del arquitecto del
    plan del acceso a la deformación, hallazgo 4, y del plan del gemelo del
    esfuerzo, hallazgo 4): el guardián del sólido N+1, también en los módulos
    de usuario (que heredan esta batería con su arnés)."""

    def test_deformacion_de_salida_de_un_movimiento_rigido(self):
        """En todo sólido (``has_solid_point_output``): ``PointStrains`` de
        forma ``(n_gp, 6)``, ``planar`` si y sólo si ``STRAIN_DIM == 3``, nula
        en una traslación rígida (con cinemática no lineal, también con un giro
        rígido finito: Almansi = Green-Lagrange = 0) y, con cinemática lineal,
        Green-Lagrange = ε (el mismo arreglo). En los demás elementos,
        ``NotImplementedError`` (también al pedir el esfuerzo). En 2D la ``zz``
        puede ser ``NaN`` (el material no la da), nunca otra cosa que 0."""
        from solidum.core.element import converts_own_state
        vistos = 0
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                el = self.construir(nombre)
                k = 0
                for node in el.nodes:
                    for dof in node.dofs:
                        node.dofs[dof] = k
                        k += 1
                if not has_solid_point_output(el):
                    for medidas in ({"stresses": True, "strains": False},
                                    {"stresses": False, "strains": True}):
                        with self.assertRaises(NotImplementedError):
                            el.output_point_fields(np.zeros(k), **medidas)
                    continue
                vistos += 1
                X = el.get_coordinate_matrix(ndim=3)
                t = np.radians(35.0) if el.GEOMETRICALLY_NONLINEAR else 0.0
                R = np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0],
                              [0.0, 0.0, 1.0]])
                u = np.zeros(k)
                for a, node in enumerate(el.nodes):
                    disp = (R - np.eye(3)) @ (X[a] - X[0]) + np.array([0.3, -0.2, 0.1])
                    for j, dof in enumerate(("ux", "uy", "uz")):
                        if dof in node.dofs:
                            u[node.dofs[dof]] = disp[j]
                ps = el.output_point_fields(u, stresses=False, strains=True).strain_measures
                n_g = el.state.num_ip
                self.assertEqual(ps.strain.shape, (n_g, 6))
                self.assertEqual(ps.green_lagrange.shape, (n_g, 6))
                self.assertEqual(ps.planar, el.STRAIN_DIM == 3)
                for valores in (ps.strain, ps.green_lagrange):
                    zz_nan = np.isnan(valores[:, 2])
                    self.assertTrue(ps.planar or not zz_nan.any())
                    resto = np.delete(valores, 2, axis=1)
                    self.assertTrue(np.all(np.isfinite(resto)))
                    np.testing.assert_allclose(resto, 0.0, atol=1e-12)
                    np.testing.assert_allclose(valores[~zz_nan, 2], 0.0, atol=1e-12)
                if not converts_own_state(el):
                    self.assertIs(ps.green_lagrange, ps.strain)
                self._campo_afin(el, k)
        self.assertGreaterEqual(vistos, 1)

    def _campo_afin(self, el, k):
        """Un campo afín ``u = H·(X − X₀)`` con los cortantes distintos (revisión
        del arquitecto del diff del acceso, hallazgo 3: un movimiento rígido no
        distingue el orden de las columnas). Cinemática lineal: ε = Voigt(sym H)
        en el orden del proyecto ``[xx, yy, zz, xy, yz, xz]``, cortante
        *engineering*; no lineal: Green-Lagrange ``E = ½(FᵀF − I)`` y Almansi
        ``F⁻ᵀ·E·F⁻¹`` con ``F = I + H``, exactos en un campo afín. En 2D, ``H``
        del plano y sin mirar la ``zz`` (la da el material)."""
        from solidum.core.element import converts_own_state
        u, d, H = _campo_afin_con_cortantes(el, k)

        def voigt(T):
            T3 = np.zeros((3, 3))
            T3[:d, :d] = T
            return np.array([T3[0, 0], T3[1, 1], T3[2, 2], 2 * T3[0, 1], 2 * T3[1, 2],
                             2 * T3[0, 2]])

        if converts_own_state(el):
            F = np.eye(d) + H
            E = 0.5 * (F.T @ F - np.eye(d))
            Finv = np.linalg.inv(F)
            esperado = {"strain": voigt(Finv.T @ E @ Finv), "green_lagrange": voigt(E)}
        else:
            esperado = {"strain": voigt(0.5 * (H + H.T))}
        ps = el.output_point_fields(u, stresses=False, strains=True).strain_measures
        columnas = [0, 1, 3, 4, 5] if d == 2 else list(range(6))
        for campo, valor in esperado.items():
            obtenido = getattr(ps, campo)[:, columnas]
            np.testing.assert_allclose(
                obtenido, np.broadcast_to(valor[columnas], obtenido.shape), rtol=0.0,
                atol=1e-12, err_msg=f"{type(el).__name__}: {campo} (orden de Voigt)")

    def test_esfuerzo_de_salida_en_un_campo_afin(self):
        """En todo sólido (``has_solid_point_output``), el esfuerzo de salida
        de ``output_point_fields`` tras evaluar y confirmar un campo afín con los
        cortantes distintos: forma, PK2 = σ en cinemática lineal y el orden de
        las columnas frente al registro y a ``point_output`` (revisiones del
        arquitecto del plan del gemelo del esfuerzo, hallazgo 4, y de su diff,
        hallazgo 6: una prueba con el nombre de su invariante)."""
        vistos = 0
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                el = self.construir(nombre)
                k = 0
                for node in el.nodes:
                    for dof in node.dofs:
                        node.dofs[dof] = k
                        k += 1
                if not has_solid_point_output(el):
                    continue
                vistos += 1
                u, d, _ = _campo_afin_con_cortantes(el, k)
                self._esfuerzo_del_campo_afin(el, u, d)
        self.assertGreaterEqual(vistos, 1)

    def _esfuerzo_del_campo_afin(self, el, u, d):
        """El esfuerzo de salida tras evaluar y confirmar el campo afín
        (revisión del arquitecto del plan del gemelo del esfuerzo, hallazgo 4):
        ``(n_gp, 6)`` finito (también la ``zz`` en 2D, que da todo material
        plano); en cinemática lineal, PK2 = σ (el mismo arreglo) y las columnas
        del proyecto son las del registro (``[xx, yy, xy]`` → ``[0, 1, 3]`` en
        2D, con la ``zz`` del acceso fuera del plano y ``yz``, ``xz`` nulas);
        si convierte su estado, Cauchy y PK2 son los de ``point_output``."""
        from solidum.core.element import converts_own_state
        el.compute_element_state(el.get_local_displacements(u))
        el.commit_state()
        st = el.output_point_fields(u, stresses=True, strains=False).stress_measures
        n_g = el.state.num_ip
        nombre = type(el).__name__
        for valores in (st.stress, st.pk2):
            self.assertEqual(valores.shape, (n_g, 6), nombre)
            self.assertTrue(np.all(np.isfinite(valores)), nombre)
        if converts_own_state(el):
            po = el.point_output(u)
            np.testing.assert_array_equal(st.stress, po["stress"], err_msg=nombre)
            np.testing.assert_array_equal(st.pk2, po["pk2_stress"], err_msg=nombre)
            return
        self.assertIs(st.pk2, st.stress)
        registro = np.array([np.asarray(s, dtype=float) for s in el.state.stresses])
        self.assertGreater(np.abs(registro).max(), 0.0, nombre)
        if d == 2:
            np.testing.assert_array_equal(st.stress[:, [0, 1, 3]], registro, err_msg=nombre)
            np.testing.assert_array_equal(st.stress[:, [4, 5]], 0.0, err_msg=nombre)
            zz = [el.point_out_of_plane_stress(g, registro[g]) for g in range(n_g)]
            np.testing.assert_array_equal(st.stress[:, 2], zz, err_msg=nombre)
        else:
            np.testing.assert_array_equal(st.stress, registro, err_msg=nombre)


class TestMasa(ARNES_PROGRAMA_PRINCIPAL, unittest.TestCase):
    """Contrato de `compute_mass_matrix` (ADR 0009)."""

    def _masa_total(self, elemento, M):
        """Suma la masa de una sola dirección traslacional.

        En una matriz de masa, cada DOF traslacional lleva la masa completa del
        elemento en su dirección; sumar todas las direcciones la contaría
        varias veces.
        """
        n_dof = len(elemento.DOF_NAMES)
        eje = next(i for i, d in enumerate(elemento.DOF_NAMES)
                   if d.startswith('u'))
        bloque = M[eje::n_dof, eje::n_dof]
        return bloque.sum()

    def test_masa_total_consistente(self):
        for nombre in self.nombres_barrido():
            volumen = self.volumen(nombre)
            if volumen is None or self.es_termico(nombre):
                continue
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                try:
                    M = elemento.compute_mass_matrix('consistent')
                except NotImplementedError:
                    continue    # masa opcional en el contrato

                esperada = RHO * volumen
                self.assertAlmostEqual(
                    self._masa_total(elemento, M) / esperada, 1.0, places=10,
                    msg=f"{nombre}: masa consistente ≠ ρ·V")

    def test_lumped_conserva_la_masa_total(self):
        """El lumping redistribuye masa entre DOFs; no la crea ni la destruye.

        Es lo que hace comparables los dos esquemas: si el total no coincidiera,
        una misma estructura tendría frecuencias propias distintas por un
        detalle de implementación de la masa.
        """
        for nombre in self.nombres_barrido():
            volumen = self.volumen(nombre)
            if volumen is None or self.es_termico(nombre):
                continue
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                try:
                    M_c = elemento.compute_mass_matrix('consistent')
                    M_l = elemento.compute_mass_matrix('lumped')
                except NotImplementedError:
                    continue

                total_c = self._masa_total(elemento, M_c)
                total_l = self._masa_total(elemento, M_l)
                self.assertAlmostEqual(
                    total_l / total_c, 1.0, places=10,
                    msg=f"{nombre}: lumped no conserva la masa total")

    def test_lumped_es_diagonal(self):
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                try:
                    M = np.asarray(elemento.compute_mass_matrix('lumped'),
                                   dtype=float)
                except NotImplementedError:
                    continue
                fuera = M - np.diag(np.diag(M))
                escala = max(np.abs(np.diag(M)).max(), 1.0)
                self.assertLess(
                    np.abs(fuera).max(), 1e-12 * escala,
                    f"{nombre}: la masa lumped no es diagonal")

    def test_las_interfaces_no_tienen_masa(self):
        """La inercia es de los sólidos de cada lado (ADR 0043): una masa no
        nula en la interfaz la contaría dos veces."""
        for nombre in self.nombres_barrido():
            if not self.es_interfaz(nombre):
                continue
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                for esquema in sorted(SUPPORTED_LUMPING):
                    M = np.asarray(elemento.compute_mass_matrix(esquema), dtype=float)
                    self.assertFalse(np.any(M), f"{nombre}: masa {esquema} no nula")

    def test_masa_simetrica_y_definida_no_negativa(self):
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                try:
                    M = np.asarray(elemento.compute_mass_matrix('consistent'),
                                   dtype=float)
                except NotImplementedError:
                    continue
                if not np.any(M):
                    continue    # sin masa por diseño (interfaces): nada que comprobar

                escala = np.abs(M).max()
                np.testing.assert_allclose(
                    M, M.T, rtol=0.0, atol=1e-12 * escala,
                    err_msg=f"{nombre}: matriz de masa no simétrica")
                autovalores = np.linalg.eigvalsh(0.5 * (M + M.T))
                self.assertGreater(
                    autovalores.min(), -1e-10 * escala,
                    f"{nombre}: masa con autovalor negativo")


class TestValidacionDefensiva(ARNES_PROGRAMA_PRINCIPAL, unittest.TestCase):
    """Errores del usuario atrapados al construir, no en runtime."""

    def test_lumping_no_soportado_es_rechazado(self):
        """El mensaje debe nombrar la clase y los valores admitidos.

        `validate_lumping_kwarg` centraliza esto en la base (auditoría H-1.6);
        el barrido comprueba que ninguna subclase se lo salte con una
        implementación propia.
        """
        for nombre in self.nombres_barrido():
            with self.subTest(elemento=nombre):
                elemento = self.construir(nombre)
                with self.assertRaises(
                        NotImplementedError,
                        msg=f"{nombre} acepta un lumping inexistente"):
                    elemento.compute_mass_matrix('esquema_inexistente')

    def test_los_valores_de_lumping_del_contrato_funcionan(self):
        """Lo contrario del test anterior: los soportados no deben fallar.

        Un elemento que declare soportar `lumped` y lance al pedirlo dejaría el
        análisis dinámico roto sólo para él, sin señal hasta ejecutarlo.
        """
        for nombre in self.nombres_barrido():
            elemento = self.construir(nombre)
            for esquema in sorted(SUPPORTED_LUMPING):
                with self.subTest(elemento=nombre, lumping=esquema):
                    try:
                        M = elemento.compute_mass_matrix(esquema)
                    except NotImplementedError:
                        continue    # el elemento no implementa masa: legítimo
                    self.assertTrue(np.all(np.isfinite(np.asarray(M, float))))

    def test_material_de_dimension_incompatible_se_rechaza_al_construir(self):
        """Un material 3D en un elemento 2D debe fallar de inmediato.

        Sin esta validación el error aparece como un `matmul` críptico tras
        varias iteraciones del solver, lejos de su causa. Es el ejemplo que la
        propia base cita al documentar `_validate_material_compatibility`.
        """
        for nombre in self.nombres_barrido():
            if self.es_termico(nombre) or self.es_interfaz(nombre):
                continue    # validan contra FLUX_DIM o la ley de interfaz (prueba siguiente)
            with self.subTest(elemento=nombre):
                clase = ElementRegistry.get(nombre)
                dim = getattr(clase, 'STRAIN_DIM', None)
                if dim is None:
                    continue

                # Un material de dimensión distinta a la que el elemento pide.
                incompatible = MAT_3D if dim in (1, 3) else MAT_1D

                with self.assertRaises(ValueError) as ctx:
                    self._reconstruir_con_material(nombre, incompatible)

                # Debe fallar por el material, no por un error casual de la
                # reconstrucción: sin esto el test pasaría por accidente. En
                # el programa principal, la validación dimensional de la base,
                # que nombra STRAIN_DIM; un módulo de usuario con una
                # validación propia más estricta la declara en su arnés.
                mensaje = str(ctx.exception)
                self.assertTrue(
                    self.rechaza_por_el_material(mensaje, incompatible),
                    f"{nombre}: el ValueError no viene de la validación del "
                    f"material incompatible: {mensaje}")

    def test_interfaz_rechaza_una_ley_que_no_es_de_superficie(self):
        """Un elemento de interfaz sólo admite una ley de interfaz de
        superficie con ``JUMP_DIM`` componentes: un material de sólido (Voigt)
        o una ley de línea (barra–sólido) se rechazan al construir, con un
        mensaje que lo dice (ADR 0043 §1)."""
        for nombre in self.nombres_barrido():
            if not self.es_interfaz(nombre):
                continue
            for incompatible in (MAT_2D, MAT_3D, MAT_INTERFAZ_LINEA):
                with self.subTest(elemento=nombre, material=type(incompatible).__name__):
                    with self.assertRaises(ValueError) as ctx:
                        self._reconstruir_con_material(nombre, incompatible)
                    self.assertTrue(rechazo_de_interfaz(str(ctx.exception), incompatible),
                                    f"{nombre}: el ValueError no viene de la validación de la "
                                    f"ley: {ctx.exception}")

    def _reconstruir_con_material(self, nombre, material):
        """Reconstruye el elemento cambiando sólo el material.

        Se apoya en que todas las fábricas pasan el material como tercer
        argumento posicional, así que basta con envolver la clase para
        interceptarlo.
        """
        clase = ElementRegistry.get(nombre)

        class _ConMaterialCambiado(clase):
            def __init__(self, element_id, nodes, _material_original,
                         *args, **kwargs):
                super().__init__(element_id, nodes, material, *args, **kwargs)

        return self.construir(nombre, clase=_ConMaterialCambiado)

    def test_un_elemento_colapsado_se_rechaza_al_leer(self):
        """Con todos sus nodos en un punto, cada elemento lo rechaza al leer:
        su constructor con ``InvalidParameterError`` (los que no tienen
        cinemática compilada: barras, cables, marcos, interfaces y los de
        estado propio) o la fase (iii) con ``nonpositive_jacobian_ids`` (los
        que la tienen). Es el contrato escrito en
        ``solidum.mesh.quality.nonpositive_jacobian_ids``; sin esta prueba, un
        elemento N+1 sin cinemática compilada que no comprobara su geometría
        daba traza al calcular (``CST_Embedded2D``, hasta el paso 6b-i del
        ADR 0049; revisión del diff, AA10)."""
        from solidum.core.errors import InvalidParameterError
        from solidum.mesh.quality import nonpositive_jacobian_ids

        def colapsado(clase):
            def construir(i, nodes, *args, **kwargs):
                punto = list(nodes[0].coordinates)
                for n in nodes:
                    n.coordinates = list(punto)
                return clase(i, nodes, *args, **kwargs)
            return construir

        nadie = []
        for nombre in self.nombres_barrido():
            # Las interfaces dividen por su medida nula antes de rechazarla.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                try:
                    el = self.construir(nombre, colapsado(ElementRegistry.get(nombre)))
                except InvalidParameterError:
                    continue
                if not nonpositive_jacobian_ids([el]):
                    nadie.append(nombre)
        self.assertEqual(nadie, [], "Elementos colapsados que nadie rechaza al leer: el "
                         "constructor de un elemento sin cinemática compilada debe "
                         "comprobar su geometría (InvalidParameterError).")

    def test_un_nodo_con_una_coordenada_de_mas_o_de_menos_se_rechaza_al_construir(self):
        """Un nodo con una coordenada de más (no nula) o de menos que la
        dimensión del elemento (``SPATIAL_DIM``) se rechaza al construirlo,
        con la marca de entrada (ADR 0049, D11). Antes se recortaba o se
        completaba con z = 0 en silencio: un nodo ``[1.5, 0, 5]`` de un marco
        2D quedaba en ``[1.5, 0]`` (paso 6b-iii, e02)."""
        from solidum.core.errors import InvalidParameterError

        def cambiado(clase, cambio):
            def construir(i, nodes, *args, **kwargs):
                nodes[0].coordinates = cambio(list(nodes[0].coordinates))
                return clase(i, nodes, *args, **kwargs)
            return construir

        cambios = {"una de más": lambda c: c + [0.37], "una de menos": lambda c: c[:-1]}
        aceptados = []
        for nombre in self.nombres_barrido():
            for etiqueta, cambio in cambios.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    try:
                        self.construir(nombre, cambiado(ElementRegistry.get(nombre), cambio))
                    except InvalidParameterError as exc:
                        self.assertIn("coordenadas", str(exc), f"{nombre}, {etiqueta}")
                        continue
                aceptados.append(f"{nombre} ({etiqueta})")
        self.assertEqual(aceptados, [], "Nodos con otra cantidad de coordenadas que la "
                         "dimensión del elemento, aceptados al construir.")


class TestCargasDeContorno(ARNES_PROGRAMA_PRINCIPAL, unittest.TestCase):
    """El método de una carga de contorno (``compute_edge_traction``,
    ``compute_face_traction``, ``compute_edge_flux``, ``compute_face_flux``)
    es el que usa la lectura del YAML para comprobar la geometría de cada
    borde o cara cargados, con una carga nula de las componentes del elemento
    (``yaml_loads.degenerate_entities``; ADR 0049, paso 5a): con ella devuelve
    ceros, y un borde o una cara colapsados son un dato inválido con la marca
    de entrada, no una traza."""

    def _metodos(self, el):
        from solidum.core.element import element_dimension
        from solidum.utils.yaml_loads import _ENTITIES, _FAMILIES
        for family, fam in _FAMILIES.items():
            for kind, method in fam["methods"].items():
                if hasattr(el, method):
                    zero = 0.0 if family == "thermal" else np.zeros(element_dimension(el))
                    yield method, len(getattr(el, _ENTITIES[kind], None) or ()), zero

    def test_con_carga_nula_devuelve_ceros(self):
        vistos = 0
        for nombre in self.nombres_barrido():
            el = self.construir(nombre)
            for method, n, zero in self._metodos(el):
                for k in range(n):
                    vistos += 1
                    f = np.asarray(getattr(el, method)(k, zero), dtype=float)
                    self.assertTrue(np.all(f == 0.0), f"{nombre}.{method}({k})")
        self.assertGreater(vistos, 0)

    def test_una_entidad_colapsada_es_un_dato_invalido(self):
        from solidum.core.errors import InvalidParameterError
        from solidum.utils.yaml_loads import _ENTITIES
        vistos = 0
        for nombre in self.nombres_barrido():
            el = self.construir(nombre)
            for method, n, zero in self._metodos(el):
                if not n:
                    continue
                kind = "edge" if "edge" in method else "face"
                local = getattr(el, _ENTITIES[kind])[0]
                punto = list(el.nodes[local[0]].coordinates)
                guardadas = [list(el.nodes[j].coordinates) for j in local]
                for j in local:
                    el.nodes[j].coordinates = list(punto)
                try:
                    with self.assertRaises(InvalidParameterError, msg=f"{nombre}.{method}"):
                        getattr(el, method)(0, zero)
                    vistos += 1
                finally:
                    for j, c in zip(local, guardadas):
                        el.nodes[j].coordinates = c
        self.assertGreater(vistos, 0)


class TestFuerzaDeCuerpo(ARNES_PROGRAMA_PRINCIPAL, unittest.TestCase):
    """``BODY_FORCE_FIELD_UNSUPPORTED`` dice la verdad (ADR 0049, paso 5b;
    revisión del diff del paso 5b-ii, Y1): la lectura del YAML rechaza con
    ella un campo b(x) sin evaluarlo. Un elemento con ``compute_body_load``
    que la deja en ``None`` integra un campo (nulo: ceros); uno que da una
    razón lo rechaza con la marca de entrada."""

    def test_el_campo_de_cuerpo_que_declara_el_elemento_es_el_que_admite(self):
        from solidum.core.element import element_dimension
        from solidum.core.errors import InvalidParameterError
        vistos = 0
        for nombre in self.nombres_barrido():
            el = self.construir(nombre)
            if getattr(el, "compute_body_load", None) is None:
                continue
            vistos += 1
            n = element_dimension(el)
            campo = lambda x, _n=n: np.zeros(_n)      # noqa: E731
            if type(el).BODY_FORCE_FIELD_UNSUPPORTED is None:
                f = np.asarray(el.compute_body_load(campo), dtype=float)
                self.assertTrue(np.all(f == 0.0), nombre)
            else:
                with self.assertRaises(InvalidParameterError, msg=nombre):
                    el.compute_body_load(campo)
        if not vistos:
            # Un registro sin elementos con fuerza de cuerpo (el de un módulo
            # de usuario) no tiene nada que comprobar aquí; el del programa
            # principal los tiene (revisión del diff del paso 6b-iii-c, AE3).
            self.skipTest("ningún elemento del registro declara compute_body_load")


class TestCampoDeCargaConLasCoordenadasDelElemento(ARNES_PROGRAMA_PRINCIPAL, unittest.TestCase):
    """Un campo de carga (``b(x)``, ``q(x)`` de línea, ``Q(x)``, ``t(x, n)``,
    ``q̄(x, n)``) recibe el punto, y la normal, con las coordenadas del
    elemento, su ``SPATIAL_DIM`` (ADR 0049, D15): una expresión del YAML con
    una variable que el punto no tiene (``z`` en 2D) es un error al
    evaluarla, y un elemento que completara el punto con ceros la dejaría
    valer 0 en silencio."""

    def test_un_campo_de_carga_recibe_el_punto_con_las_coordenadas_del_elemento(self):
        from solidum.core.element import element_dimension
        from solidum.utils.yaml_loads import _ENTITIES, _FAMILIES
        tamanos: list = []

        def campo(k):
            def f(x, n=None):
                tamanos.append((np.size(x), None if n is None else np.size(n)))
                return np.zeros(k) if k > 1 else 0.0
            return f

        # Sin un umbral fijo (revisión del diff del paso 6b-iii-c, AE3): todo
        # elemento que declara una carga de campo debe evaluar el campo, y
        # con su dimensión; así la batería vale también para un módulo de
        # usuario con un solo elemento.
        declaran, sin_evaluar, mal = 0, [], []
        for nombre in self.nombres_barrido():
            el = self.construir(nombre)
            d = element_dimension(el)
            tamanos.clear()
            llamadas = 0
            if (getattr(el, "compute_body_load", None) is not None
                    and type(el).BODY_FORCE_FIELD_UNSUPPORTED is None):
                el.compute_body_load(campo(d))
                llamadas += 1
            if getattr(el, "LINE_LOADS", False):
                el.line_load_samples(campo(d))
                llamadas += 1
            if callable(getattr(el, "compute_body_source", None)):
                el.compute_body_source(campo(1))
                llamadas += 1
            for family, fam in _FAMILIES.items():
                for kind, method in fam["methods"].items():
                    if hasattr(el, method):
                        for k in range(len(getattr(el, _ENTITIES[kind], None) or ())):
                            getattr(el, method)(k, campo(1 if family == "thermal" else d))
                            llamadas += 1
            if not llamadas:
                continue
            declaran += 1
            if not tamanos:
                sin_evaluar.append(nombre)
            otros = sorted({t for t in tamanos if t[0] != d or t[1] not in (None, d)}, key=str)
            if otros:
                mal.append(f"{nombre} ({d}D): (punto, normal) = {otros}")
        if not declaran:
            self.skipTest("ningún elemento del registro declara una carga de campo")
        self.assertEqual(sin_evaluar, [], "Elementos que declaran una carga de campo y no "
                         "evaluaron el campo.")
        self.assertEqual(mal, [], "Campos de carga evaluados con otra cantidad de coordenadas "
                         "que la dimensión del elemento.")


if __name__ == '__main__':
    unittest.main()


def test_todo_elemento_registrado_declara_su_numero_de_nodos():
    """``N_NODES`` es un dato de cada elemento registrado (ADR 0049, paso 3b),
    también de los módulos de usuario: lo comprueban el registro al
    construir y el lector al leer, sin comprobaciones a mano."""
    from solidum.user import available_user_modules, load_user_module
    for name in available_user_modules():
        load_user_module(name)
    sin = [n for n in ElementRegistry.names()
           if not isinstance(ElementRegistry.get(n).N_NODES, int)]
    assert not sin, sin


def test_todo_elemento_registrado_declara_su_dimension_espacial():
    """``SPATIAL_DIM`` (2 ó 3) es la regla única de la dimensión (ADR 0049,
    D11), también en los módulos de usuario, y concuerda con los datos que la
    implican: un elemento no se mueve según un eje que su espacio no tiene
    (sus traslaciones son de las primeras ``SPATIAL_DIM``) y el gradiente de
    un térmico tiene sus componentes (``FLUX_DIM``). Antes la dimensión se
    deducía de ``'uz' in DOF_NAMES``, que da 2 para ``Hex8Thermal``."""
    from solidum.core.dof_names import ROTATIONS, TRANSLATIONS
    from solidum.user import available_user_modules, load_user_module
    for name in available_user_modules():
        load_user_module(name)
    mal = []
    for n in ElementRegistry.names():
        cls = ElementRegistry.get(n)
        d = cls.SPATIAL_DIM
        if d not in (2, 3):
            mal.append(f"{n}: SPATIAL_DIM = {d!r}")
            continue
        fuera = [g for g in cls.DOF_NAMES if g in TRANSLATIONS and g not in TRANSLATIONS[:d]]
        if fuera:
            mal.append(f"{n}: SPATIAL_DIM = {d} y traslaciones {fuera}")
        flux = getattr(cls, "FLUX_DIM", None)
        if isinstance(flux, int) and flux != d:
            mal.append(f"{n}: SPATIAL_DIM = {d} y FLUX_DIM = {flux}")
        # Las demás coincidencias que dan por hecho los consumidores (revisión
        # del diff del paso 6b-iii-b, AD4): el salto de una interfaz tiene las
        # componentes del espacio; en 2D el único giro es rz; la celda de
        # referencia no tiene más dimensiones que el espacio (una barra 3D es
        # una línea); la linealización de un corrotacional vive en el mismo.
        jump = getattr(cls, "JUMP_DIM", None)
        if isinstance(jump, int) and jump != d:
            mal.append(f"{n}: SPATIAL_DIM = {d} y JUMP_DIM = {jump}")
        giros = [g for g in cls.DOF_NAMES if g in ROTATIONS]
        if d == 2 and set(giros) - {"rz"}:
            mal.append(f"{n}: SPATIAL_DIM = 2 y giros {giros}")
        ref = getattr(cls, "REFERENCE_NODES", None)
        if ref is not None and len(ref[0]) > d:
            mal.append(f"{n}: SPATIAL_DIM = {d} y nodos de referencia de {len(ref[0])} "
                       f"coordenadas")
        lin = getattr(cls, "LINEARIZATION", None)
        if lin is not None and ElementRegistry.get(lin).SPATIAL_DIM != d:
            mal.append(f"{n}: SPATIAL_DIM = {d} y su linealización {lin}, "
                       f"{ElementRegistry.get(lin).SPATIAL_DIM}")
    assert not mal, mal


def test_todo_grado_de_libertad_de_un_elemento_tiene_su_campo():
    """La física de un modelo sale de los ``DOF_NAMES`` de sus elementos con
    una sola tabla (``DOF_FIELDS``; ADR 0049, D13): un grado de libertad que
    no está en ella sería un campo que ningún solver puede declarar, y todos
    rechazarían el modelo (revisión del diff del paso 6b-iii-b, AD2)."""
    from solidum.core.dof_names import DOF_FIELDS
    from solidum.user import available_user_modules, load_user_module
    for name in available_user_modules():
        load_user_module(name)
    sin = {n: sorted(set(ElementRegistry.get(n).DOF_NAMES) - set(DOF_FIELDS))
           for n in ElementRegistry.names()}
    sin = {n: g for n, g in sin.items() if g}
    assert not sin, (f"Grados de libertad sin campo: {sin}. Declare su campo en DOF_FIELDS y "
                     f"FIELD_NAMES (solidum/core/dof_names.py), y el solver que lo resuelve, en "
                     f"su FIELDS.")
