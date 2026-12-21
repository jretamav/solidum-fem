"""Barrido del contrato `Material` sobre **todo** el registro.

Por qué existe
--------------
Los tests genéricos del proyecto enumeran materiales **a mano**: listas de
imports hardcoded (`test_materials_unit.py`, `test_material_deep_coverage.py`,
`test_defensive_validations.py`) o materiales *ad hoc* definidos dentro del
propio test (`test_patch_solid_2d.py`, `test_rigid_body_modes.py`). Ninguno
itera `MaterialRegistry`.

La consecuencia es que **un material nuevo no entra solo en ningún barrido**.
Entra sólo si alguien recuerda añadirlo a cada lista, y con 13 materiales
registrados eso ya dejó de ocurrir: el docstring de `test_materials_unit.py`
todavía habla de "los seis materiales registrados". `Orthotropic2D` estuvo
ausente de doce barridos genéricos hasta que se auditó explícitamente.

Este archivo invierte la carga de la prueba. Recorre `nombres_programa_principal(MaterialRegistry)`
y exige a cada material cumplir el contrato de `solidum/core/material.py`. El
material número 14 queda cubierto el día que se registra, sin que nadie tenga
que acordarse — que es exactamente el criterio de `Reglas.md §1`: cada decisión
se evalúa contra el coste de añadir el componente N+1.

El mecanismo autodefensivo
--------------------------
`MUESTRAS` mapea cada material a un juego de parámetros válidos, necesario
porque las firmas de constructor son legítimamente heterogéneas (un `Elastic1D`
pide `E`; un `DruckerPrager2D` pide cuatro parámetros). Esa tabla es el único
punto de mantenimiento manual, y `test_toda_clase_registrada_tiene_muestra`
falla en cuanto se registra un material que no figura en ella. Así el olvido es
imposible: o se añade la entrada, o la suite se pone roja.

Alcance
-------
Se verifica el contrato **estructural y declarativo**, no la física de cada
material — eso es competencia de sus tests dedicados y de los benchmarks de
`tests/validation/`. Aquí se comprueba que lo declarado y lo que ocurre en
runtime concuerdan, que es donde se cuelan las incoherencias silenciosas.

Piezas hermanas
---------------
`tests/test_element_contract_sweep.py` y `tests/test_solver_contract_sweep.py`
aplican la misma idea a `ElementRegistry` y `SolverRegistry`. Las tres cubren
los tres registros principales del proyecto, de modo que ningún componente
nuevo —material, elemento o solver— puede quedarse fuera de los barridos
genéricos por olvido.

Registros paralelos
-------------------
Las demás familias de material (`ThermalMaterialRegistry`, las de los
módulos de usuario) son deliberadamente
distintos (ADR 0010 y Etapa 8): un cohesivo relaciona tracción con salto de
desplazamiento y un térmico flujo con gradiente, ninguno σ con ε en Voigt. No
comparten este contrato y por eso no se barren aquí; sí se comprueba que no
haya materiales traspapelados entre registros.
"""
import inspect
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import solidum  # noqa: F401  — dispara el autodiscover que puebla el registro
from solidum.core.errors import InvalidParameterError
from solidum.core.material import Material
from solidum.registry import MaterialRegistry, Registry

from _programa_principal import nombres_programa_principal

# Parámetros válidos y físicamente razonables para construir cada material.
# Sólo los obligatorios: los opcionales se dejan en su default a propósito,
# porque el contrato debe cumplirse también en la construcción mínima.
MUESTRAS = {
    'CableMaterial1D':   dict(E=2.0e11),
    'DruckerPrager2D':   dict(E=2.0e10, nu=0.2, cohesion=1.0e6, phi_deg=30.0),
    'DruckerPrager3D':   dict(E=2.0e10, nu=0.2, cohesion=1.0e6, phi_deg=30.0),
    'Elastic1D':         dict(E=2.0e11),
    'Elastic2D':         dict(E=2.0e11, nu=0.3),
    'Elastic3D':         dict(E=2.0e11, nu=0.3),
    'Elastoplastic1D':   dict(E=2.0e11, sigma_y=2.5e8),
    'IsotropicDamage1D': dict(E=2.0e10, kappa_0=1.0e-4, alpha=0.99),
    'IsotropicDamage2D': dict(E=2.0e10, nu=0.2, kappa_0=1.0e-4, alpha=0.99),
    'IsotropicDamage3D': dict(E=2.0e10, nu=0.2, kappa_0=1.0e-4, alpha=0.99),
    'IsotropicDamageCrackBand2D': dict(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0),
    'IsotropicDamageCrackBand3D': dict(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0),
    'TensionCompressionDamage2D': dict(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0),
    'TensionCompressionDamage3D': dict(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0),
    'FixedSmearedCrack2D': dict(E=2.0e10, nu=0.2, f_t=2.0e6, G_f=100.0),
    # Con tracción: con ft = 0 (sin tracción, el default) el material no tiene
    # rigidez para ε > 0, y la sonda del régimen elástico, que usa ε > 0, no
    # estaría en régimen elástico. El caso ft = 0 lo cubren sus tests propios.
    'ManderConcrete1D':  dict(fc=3.0e7, eps_c=0.002, E=2.74e10, eps_cu=0.004,
                              ft=3.0e6, eps_tu=1.0e-3),
    'Orthotropic2D':     dict(E1=15.0e9, E2=0.8e9, G12=0.7e9, nu12=0.35),
    'VonMises2D':        dict(E=2.0e11, nu=0.3, sigma_y=2.5e8),
    'VonMises3D':        dict(E=2.0e11, nu=0.3, sigma_y=2.5e8),
}

# Longitud característica de muestra para los materiales que la exigen en cuanto
# hay daño (banda de grieta, ADR 0028): en un análisis el elemento la siembra al
# construirse, antes del primer ``compute_state``.
H_MUESTRA = 0.01


def estado_inicial(material):
    """Estado con el que el material recibe su primer ``compute_state`` en un
    análisis: ``None`` (sin historia) o, si usa longitud característica, el
    que siembra el elemento con ``initial_point_state(h)``."""
    if getattr(material, "uses_characteristic_length", False):
        return material.initial_point_state(H_MUESTRA)
    return None


# Dimensiones de deformación admitidas por el contrato (docstring de Material).
STRAIN_DIMS_VALIDAS = (1, 3, 6)


def _construir(nombre):
    return MaterialRegistry.create(nombre, **MUESTRAS[nombre])


def _deformacion_pequena(dim, escala=1.0e-8):
    """Deformación en régimen indudablemente elástico.

    Se mantiene muy por debajo de cualquier umbral de fluencia o daño de las
    muestras, de modo que las comprobaciones estructurales no dependan del
    régimen constitutivo en que caiga cada material.
    """
    eps = np.zeros(dim)
    eps[0] = escala
    return eps


class TestRegistroCompleto(unittest.TestCase):
    """El barrido se mantiene sincronizado con el registro por construcción."""

    def test_toda_clase_registrada_tiene_muestra(self):
        """Guardián del andamiaje: registrar un material obliga a cubrirlo.

        Si este test falla, el arreglo NO es borrarlo: es añadir la entrada
        que falta en `MUESTRAS`. Ese es todo el mecanismo que impide que el
        material N+1 vuelva a quedarse fuera de los barridos genéricos.
        """
        registrados = set(nombres_programa_principal(MaterialRegistry))
        cubiertos = set(MUESTRAS)

        sin_cubrir = registrados - cubiertos
        self.assertFalse(
            sin_cubrir,
            f"Materiales registrados sin entrada en MUESTRAS: "
            f"{sorted(sin_cubrir)}. Añádelos a la tabla para que entren en el "
            f"barrido del contrato.")

        sobrantes = cubiertos - registrados
        self.assertFalse(
            sobrantes,
            f"MUESTRAS tiene entradas de materiales que ya no se registran: "
            f"{sorted(sobrantes)}. Elimínalas.")

    def test_el_registro_no_esta_vacio(self):
        """Si el autodiscover se rompiera, el barrido pasaría por vacuidad."""
        self.assertGreaterEqual(len(nombres_programa_principal(MaterialRegistry)), 13)

    def test_los_registros_paralelos_no_se_mezclan(self):
        """Cada familia de material vive en su registro (ADR 0020): la
        térmica y las de los módulos de usuario que estén cargados.

        Un material traspapelado al registro principal llegaría al parser YAML
        como si fuera un material de bulk y fallaría de forma críptica al
        construir un elemento sólido.
        """
        principal = set(nombres_programa_principal(MaterialRegistry))
        for otro_registro in Registry.families():
            if otro_registro is MaterialRegistry:
                continue
            etiqueta = otro_registro.YAML_LABEL
            solapamiento = principal & set(otro_registro.names())
            self.assertFalse(
                solapamiento,
                f"Materiales en el registro principal y en el {etiqueta} a la "
                f"vez: {sorted(solapamiento)}")


class TestContratoDeclarativo(unittest.TestCase):
    """Atributos de clase exigidos por `solidum/core/material.py`."""

    def test_hereda_de_material(self):
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                clase = MaterialRegistry.get(nombre)
                self.assertTrue(
                    issubclass(clase, Material),
                    f"{nombre} no hereda de Material: los elementos validan "
                    f"STRAIN_DIM asumiendo el contrato de la base.")

    def test_strain_dim_declarado_y_valido(self):
        """`STRAIN_DIM` es lo que los elementos validan al construirse.

        No tiene default en la base a propósito: declararlo es obligatorio, y
        omitirlo debe romper aquí y no en un `matmul` críptico en runtime.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                clase = MaterialRegistry.get(nombre)
                self.assertTrue(
                    hasattr(clase, 'STRAIN_DIM'),
                    f"{nombre} no declara STRAIN_DIM")
                self.assertIn(clase.STRAIN_DIM, STRAIN_DIMS_VALIDAS)

    def test_primary_state_var_coherente_con_el_estado(self):
        """`PRIMARY_STATE_VAR` nombra una clave real del dict de estado.

        Lo consume `VtkExporter` para exportar la variable interna sin
        hardcodear nombres: un nombre que no exista produce una exportación
        vacía sin error visible.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = _construir(nombre)
                clave = material.PRIMARY_STATE_VAR

                if clave is None:
                    continue    # material sin variables internas

                self.assertIsInstance(clave, str)
                _, _, estado = material.compute_state(
                    _deformacion_pequena(material.STRAIN_DIM), None)
                self.assertIsInstance(
                    estado, dict,
                    f"{nombre} declara PRIMARY_STATE_VAR='{clave}' pero no "
                    f"devuelve un dict de estado")
                self.assertIn(
                    clave, estado,
                    f"{nombre} declara PRIMARY_STATE_VAR='{clave}', ausente "
                    f"del estado devuelto: {sorted(estado)}")

    def test_banderas_son_booleanas(self):
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                clase = MaterialRegistry.get(nombre)
                self.assertIsInstance(clase.IS_SYMMETRIC, bool)
                self.assertIsInstance(clase.IS_UNILATERAL, bool)
                self.assertIsInstance(clase.IS_LINEAR_ELASTIC, bool)

    def test_is_linear_elastic_no_sobredeclara(self):
        """`IS_LINEAR_ELASTIC = True` es una promesa que los marcos creen.

        Con ella admiten el material en su forma cerrada elástica (ADR 0021),
        que escala toda la rigidez local con el módulo del material: un
        material con historia, unilateral o no lineal que la declarase daría
        flectores incorrectos en silencio. Se exige lo que la promesa
        implica: sin variables internas (`PRIMARY_STATE_VAR` y
        `STATE_SCHEMA` vacíos), bilateral, σ homogénea de grado 1 y tangente
        constante e igual a la secante. Declarar `False` siendo elástico sólo
        cierra una puerta, así que no se comprueba esa dirección.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            material = _construir(nombre)
            if not material.IS_LINEAR_ELASTIC:
                continue
            with self.subTest(material=nombre):
                self.assertIsNone(material.PRIMARY_STATE_VAR)
                self.assertEqual(material.STATE_SCHEMA, {})
                self.assertFalse(material.IS_UNILATERAL)
                dim = material.STRAIN_DIM
                rng = np.random.default_rng(7)
                _, C0, _ = material.compute_state(np.zeros(dim), None)
                C0 = np.atleast_2d(np.asarray(C0, dtype=float))
                for escala in (1.0e-6, 1.0e-3, -2.0e-2):
                    eps = escala * rng.standard_normal(dim)
                    eps_in = eps[0] if dim == 1 else eps
                    sigma, C, _ = material.compute_state(eps_in, None)
                    sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
                    np.testing.assert_allclose(
                        np.atleast_2d(np.asarray(C, float)), C0, rtol=1e-12,
                        err_msg=f"{nombre}: tangente no constante pese a "
                                f"declarar IS_LINEAR_ELASTIC")
                    np.testing.assert_allclose(
                        sigma, C0 @ np.atleast_1d(eps), rtol=1e-12,
                        atol=1e-12 * np.abs(C0).max() * np.abs(eps).max(),
                        err_msg=f"{nombre}: σ ≠ C·ε pese a declarar "
                                f"IS_LINEAR_ELASTIC")

    def test_secant_unloading_es_veraz(self):
        """`SECANT_UNLOADING = True` es la promesa de la que depende la energía
        elástica de la historia, `½·U·F_int` (ADR 0038): tras cargar más allá
        del umbral de daño, la descarga va por la recta al origen (a media
        deformación, medio esfuerzo; en cero, esfuerzo nulo)."""
        for nombre in nombres_programa_principal(MaterialRegistry):
            material = _construir(nombre)
            if not material.SECANT_UNLOADING:
                continue
            with self.subTest(material=nombre):
                dim = material.STRAIN_DIM
                eps1 = np.zeros(dim)
                eps1[0] = 5.0e-4          # > κ₀, f_t/E de las muestras: con daño
                if dim > 1:
                    eps1[1] = -1.0e-4
                arg = (lambda e: e[0]) if dim == 1 else (lambda e: e)
                sig1, _, st1 = material.compute_state(arg(eps1), estado_inicial(material))
                sig1 = np.atleast_1d(np.asarray(sig1, dtype=float))
                for frac in (0.5, 0.0):
                    sig, _, _ = material.compute_state(arg(frac * eps1), st1)
                    np.testing.assert_allclose(
                        np.atleast_1d(np.asarray(sig, dtype=float)), frac * sig1,
                        rtol=1e-9, atol=1e-12 * np.abs(sig1).max(),
                        err_msg=f"{nombre}: la descarga no es secante pese a declarar "
                                f"SECANT_UNLOADING")

    def test_los_elasticos_del_catalogo_declaran_is_linear_elastic(self):
        """Los cuatro elásticos lineales del catálogo lo declaran (ADR 0021
        §4): si uno lo perdiera, dejaría de poder usarse en los marcos con
        propiedades geométricas."""
        for nombre in ('Elastic1D', 'Elastic2D', 'Elastic3D', 'Orthotropic2D'):
            with self.subTest(material=nombre):
                self.assertTrue(MaterialRegistry.get(nombre).IS_LINEAR_ELASTIC)

    def test_density_es_opcional_en_el_constructor(self):
        """ADR 0008: sólo peso propio y masa la exigen.

        Un material que la hiciera obligatoria rompería todo análisis estático
        que no la declara.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = _construir(nombre)
                self.assertIsNone(
                    material.density,
                    f"{nombre} asigna densidad sin que se la pidan; el default "
                    f"debe ser None para que el fallo por masa ausente sea "
                    f"explícito (ADR 0008)")

    def test_density_se_acepta_cuando_se_declara(self):
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                firma = inspect.signature(MaterialRegistry.get(nombre).__init__)
                self.assertIn(
                    'density', firma.parameters,
                    f"{nombre} no admite `density`: quedaría excluido de peso "
                    f"propio y análisis dinámico")
                material = MaterialRegistry.create(
                    nombre, **MUESTRAS[nombre], density=2400.0)
                self.assertEqual(material.density, 2400.0)


class TestContratoDeComputeState(unittest.TestCase):
    """Firma y valores de retorno de `compute_state`, el único método del
    contrato que los elementos invocan."""

    def test_firma_acepta_estado_opcional(self):
        """`compute_state(strain, state_vars=None)`.

        ADR 0013 §2 planea ampliarla con `orientation=None` para migrar la
        orientación material al elemento. Que el segundo parámetro tenga
        default es lo que hace esa migración aditiva y no ruptura.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                firma = inspect.signature(
                    MaterialRegistry.get(nombre).compute_state)
                params = [p for p in firma.parameters if p != 'self']
                self.assertGreaterEqual(len(params), 2)
                segundo = firma.parameters[params[1]]
                self.assertIsNot(
                    segundo.default, inspect.Parameter.empty,
                    f"{nombre}: el estado debe ser opcional")

    def test_devuelve_terna_con_formas_correctas(self):
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = _construir(nombre)
                dim = material.STRAIN_DIM
                resultado = material.compute_state(
                    _deformacion_pequena(dim), None)

                self.assertEqual(len(resultado), 3,
                                 f"{nombre}: se esperan (sigma, C, state_vars)")
                sigma, C, _ = resultado
                sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
                C = np.atleast_2d(np.asarray(C, dtype=float))

                self.assertEqual(sigma.shape, (dim,),
                                 f"{nombre}: σ incompatible con STRAIN_DIM")
                self.assertEqual(C.shape, (dim, dim),
                                 f"{nombre}: C incompatible con STRAIN_DIM")

    def test_valores_finitos(self):
        """Ni NaN ni inf: un valor no finito envenena el ensamblaje entero y
        aparece mucho después como una factorización fallida."""
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = _construir(nombre)
                sigma, C, _ = material.compute_state(
                    _deformacion_pequena(material.STRAIN_DIM), None)
                self.assertTrue(np.all(np.isfinite(np.asarray(sigma, float))))
                self.assertTrue(np.all(np.isfinite(np.asarray(C, float))))

    def test_deformacion_nula_no_produce_esfuerzo(self):
        """Estado natural sin esfuerzos iniciales: σ(0) = 0.

        Todos los materiales del catálogo parten de un estado libre de
        esfuerzos. Un pretensado o una deformación térmica inicial romperían
        esto legítimamente — y entonces este test es el sitio donde documentar
        la excepción, no un obstáculo que sortear.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = _construir(nombre)
                dim = material.STRAIN_DIM
                sigma, C, _ = material.compute_state(np.zeros(dim), None)
                sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
                escala = np.abs(np.atleast_2d(np.asarray(C, float))).max()
                np.testing.assert_allclose(
                    sigma, np.zeros(dim), rtol=0.0, atol=1e-12 * escala,
                    err_msg=f"{nombre}: σ(ε=0) ≠ 0")

    def test_no_muta_la_deformacion_recibida(self):
        """El elemento reutiliza el array de deformación entre puntos de Gauss;
        mutarlo in situ corrompería los siguientes de forma difícil de rastrear.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = _construir(nombre)
                eps = _deformacion_pequena(material.STRAIN_DIM)
                copia = eps.copy()
                material.compute_state(eps, None)
                np.testing.assert_array_equal(
                    eps, copia, err_msg=f"{nombre} mutó el strain recibido")

    def test_tangente_elastica_es_simetrica_y_definida_positiva(self):
        """En régimen elástico toda tangente del catálogo es SPD.

        Los materiales con `IS_SYMMETRIC = False` (daño isótropo, Drucker-Prager
        no asociado) lo son por su tangente **en carga activa**: la bandera es
        una cota superior conservadora que informa al despachador algebraico
        (ADR 0003) de que no puede asumir Cholesky, no una promesa de asimetría
        punto a punto. Aquí se sondea el régimen elástico, donde todas
        coinciden, y por eso la comprobación es incondicional.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = _construir(nombre)
                _, C, _ = material.compute_state(
                    _deformacion_pequena(material.STRAIN_DIM), None)
                C = np.atleast_2d(np.asarray(C, dtype=float))

                escala = np.abs(C).max()
                np.testing.assert_allclose(
                    C, C.T, rtol=0.0, atol=1e-12 * escala,
                    err_msg=f"{nombre}: tangente elástica no simétrica")
                self.assertGreater(
                    np.linalg.eigvalsh(0.5 * (C + C.T)).min(), 0.0,
                    f"{nombre}: tangente elástica no definida positiva")

    def test_is_symmetric_no_subdeclara(self):
        """`IS_SYMMETRIC = True` sí es una promesa firme, y se verifica.

        La bandera gobierna la elección de Cholesky en el despachador (ADR
        0003): declararla `True` con una tangente asimétrica produciría una
        factorización inválida. Al revés no es defecto —declarar `False` y ser
        simétrico sólo renuncia a una optimización—, así que sólo se exige la
        dirección que puede romper algo.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = _construir(nombre)
                if not material.IS_SYMMETRIC:
                    continue

                _, C, _ = material.compute_state(
                    _deformacion_pequena(material.STRAIN_DIM), None)
                C = np.atleast_2d(np.asarray(C, dtype=float))
                escala = np.abs(C).max()
                np.testing.assert_allclose(
                    C, C.T, rtol=0.0, atol=1e-12 * escala,
                    err_msg=f"{nombre} declara IS_SYMMETRIC=True pero su "
                            f"tangente no es simétrica: el despachador "
                            f"elegiría Cholesky sobre una matriz inválida")

    def test_estado_none_es_aceptable_en_el_primer_paso(self):
        """El primer `compute_state` de un análisis llega con `state_vars=None`
        porque aún no hay historia. Ningún material puede exigir estado previo.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = _construir(nombre)
                material.compute_state(
                    _deformacion_pequena(material.STRAIN_DIM), None)

    def test_estado_devuelto_se_readmite(self):
        """El estado que un material produce debe poder realimentarlo.

        Es el ciclo que el solver ejecuta en cada iteración de Newton: el
        `state_vars` trial de una iteración entra como estado de la siguiente.
        """
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = _construir(nombre)
                eps = _deformacion_pequena(material.STRAIN_DIM)
                _, _, estado = material.compute_state(eps, None)
                sigma, C, _ = material.compute_state(eps, estado)
                self.assertTrue(np.all(np.isfinite(np.asarray(sigma, float))))
                self.assertTrue(np.all(np.isfinite(np.asarray(C, float))))


class TestLinealidadDeLosElasticos(unittest.TestCase):
    """Los materiales sin variables internas son lineales: σ(k·ε) = k·σ(ε).

    Se identifican por `PRIMARY_STATE_VAR is None`, que es precisamente la
    declaración de "sin historia". Comprobarlo cierra el círculo entre lo
    declarado y el comportamiento: un material con historia real que declarase
    `None` fallaría aquí.

    `CableMaterial1D` queda excluido por ser unilateral —sin rigidez en
    compresión—, lo que rompe la homogeneidad para escalares negativos por
    diseño, no por defecto. La bandera `IS_UNILATERAL` es justamente lo que lo
    hace detectable sin nombrarlo a mano.
    """

    def test_homogeneidad(self):
        for nombre in nombres_programa_principal(MaterialRegistry):
            material = _construir(nombre)
            if material.PRIMARY_STATE_VAR is not None:
                continue
            if material.IS_UNILATERAL:
                continue

            with self.subTest(material=nombre):
                eps = _deformacion_pequena(material.STRAIN_DIM)
                sigma_1, _, _ = material.compute_state(eps, None)
                for k in (2.0, -3.5, 100.0):
                    sigma_k, _, _ = material.compute_state(k * eps, None)
                    escala = np.abs(np.asarray(sigma_1, float)).max()
                    np.testing.assert_allclose(
                        np.asarray(sigma_k, float),
                        k * np.asarray(sigma_1, float),
                        rtol=1e-12, atol=1e-12 * escala,
                        err_msg=f"{nombre} no es lineal pese a declararse sin "
                                f"variables internas (factor {k})")

    def test_tangente_constante(self):
        for nombre in nombres_programa_principal(MaterialRegistry):
            material = _construir(nombre)
            if material.PRIMARY_STATE_VAR is not None:
                continue
            if material.IS_UNILATERAL:
                continue

            with self.subTest(material=nombre):
                dim = material.STRAIN_DIM
                _, C_ref, _ = material.compute_state(np.zeros(dim), None)
                C_ref = np.atleast_2d(np.asarray(C_ref, dtype=float))
                for factor in (1.0e-8, 1.0e-4, 1.0e-2):
                    _, C, _ = material.compute_state(
                        _deformacion_pequena(dim, factor), None)
                    np.testing.assert_allclose(
                        np.atleast_2d(np.asarray(C, float)), C_ref,
                        rtol=1e-12,
                        err_msg=f"{nombre}: tangente no constante pese a "
                                f"declararse sin variables internas")


class TestValidacionDefensiva(unittest.TestCase):
    """Validación mínima común a todo material del catálogo.

    Un módulo elástico no positivo produce rigidez singular o negativa; una
    densidad negativa, masa negativa. Sin validación al construir, ambos
    aparecen mucho más tarde como una factorización imposible o un modo de
    vibración imaginario, lejos de su causa.

    `Reglas.md §1` lo pide explícitamente: validación temprana al construir con
    mensajes claros, sobre fallos crípticos en runtime.

    Historia
    --------
    La primera pasada de este barrido (2026-09-10) encontró la exigencia
    incumplida por siete materiales: seis no rechazaban densidad negativa y
    `Elastoplastic1D` tampoco un módulo no positivo. No era criterio deliberado
    sino inconsistencia histórica —cada material se escribió con el criterio de
    su momento—, y se delataba en que los pares 2D/3D discrepaban entre sí:
    `DruckerPrager3D`, `IsotropicDamage3D` y `VonMises3D` validaban la densidad;
    sus gemelos 2D no.

    Saldada en el mismo commit que este test deja de tolerarla, de modo que la
    exigencia vale ahora para **todo** material registrado, sin excepciones ni
    listas de dispensa. Un material nuevo la hereda automáticamente.
    """

    def test_rechaza_modulo_no_positivo(self):
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                muestra = dict(MUESTRAS[nombre])
                clave = 'E' if 'E' in muestra else 'E1'
                muestra[clave] = -1.0
                with self.assertRaises(
                        ValueError,
                        msg=f"{nombre} acepta {clave} negativo sin protestar"):
                    MaterialRegistry.create(nombre, **muestra)

    def test_rechaza_densidad_negativa(self):
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                with self.assertRaises(
                        ValueError,
                        msg=f"{nombre} acepta densidad negativa"):
                    MaterialRegistry.create(nombre, **MUESTRAS[nombre],
                                            density=-1.0)

    def test_el_mensaje_nombra_el_material_y_el_parametro(self):
        """Un `ValueError` que no diga qué material ni qué parámetro obliga a
        rastrear el modelo entero. `Reglas.md §1` pide mensajes claros, no sólo
        el rechazo."""
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                with self.assertRaises(ValueError) as ctx:
                    MaterialRegistry.create(nombre, **MUESTRAS[nombre],
                                            density=-1.0)
                mensaje = str(ctx.exception)
                self.assertIn(nombre, mensaje)
                self.assertIn('density', mensaje)

    def test_densidad_cero_es_admisible(self):
        """Cero no es negativo: un material sin peso es un modelo legítimo
        (análisis estático donde la masa no interviene). La guarda debe
        rechazar lo negativo, no lo nulo."""
        for nombre in nombres_programa_principal(MaterialRegistry):
            with self.subTest(material=nombre):
                material = MaterialRegistry.create(
                    nombre, **MUESTRAS[nombre], density=0.0)
                self.assertEqual(material.density, 0.0)




# ---------------------------------------------------------------------------
# Componente fuera del plano: la afinidad declarada es cierta (ADR 0048 punto 4)
# ---------------------------------------------------------------------------


def _variantes(nombre):
    """El material de muestra y, si admite ``hypothesis``, sus dos hipótesis
    planas (la componente fuera del plano depende de ella)."""
    cls = MaterialRegistry.get(nombre)
    params = inspect.signature(cls.__init__).parameters
    if "hypothesis" not in params:
        return [_construir(nombre)]
    out = []
    for h in ("plane_stress", "plane_strain"):
        try:
            out.append(MaterialRegistry.create(nombre, **MUESTRAS[nombre], hypothesis=h))
        except InvalidParameterError as exc:
            if "hypothesis" not in str(exc):
                raise
            continue          # una hipótesis que el material no admite
    return out


def _estados_recorridos(material):
    """Variables internas que alcanza el material en un recorrido de carga y
    descarga en tres direcciones, hasta varias veces la deformación de su
    umbral (fluencia, daño de tracción y de compresión)."""
    dim = material.STRAIN_DIM
    estado = estado_inicial(material)
    estados = [estado]
    escala = 1.0e-4
    direcciones = ([np.array([1.0, -0.3, 0.5]), np.array([-1.0, -0.8, 0.2]),
                    np.array([0.4, 1.0, -0.7])] if dim == 3 else
                   [np.array([1.0]), np.array([-1.0])])
    for d in direcciones:
        for t in (0.5, 1.0, 2.0, 5.0, 12.0, 30.0, -10.0, -40.0):
            try:
                _, _, nuevo = material.compute_state(t * escala * d, estado)
            except Exception:
                continue
            estado = nuevo
            estados.append(estado)
    return estados


def violaciones_de_afinidad(material, cual, estados, rng) -> list[str]:
    """Estados en que ``out_of_plane_<cual>`` no es afín en σ:
    ``g(a·σ₁ + (1 − a)·σ₂) ≠ a·g(σ₁) + (1 − a)·g(σ₂)``."""
    g = getattr(material, f"out_of_plane_{cual}")
    malas = []
    for k, estado in enumerate(estados):
        for _ in range(6):
            s1, s2 = rng.standard_normal((2, 3)) * 3.0e6
            for a in (-1.5, 0.3, 2.5):
                izq = g(a * s1 + (1 - a) * s2, estado)
                der1, der2 = g(s1, estado), g(s2, estado)
                if izq is None or der1 is None:
                    if not (izq is None and der1 is None and der2 is None):
                        malas.append(f"estado {k}: None sólo en parte")
                    continue
                der = a * der1 + (1 - a) * der2
                ref = max(abs(izq), abs(der1), abs(der2), 1e-12)
                if abs(izq - der) > 1e-9 * ref:
                    malas.append(f"estado {k}: {izq:.6g} frente a {der:.6g}")
    return malas


def violaciones_de_tangente(material, cual, estados, rng) -> list[str]:
    """Estados en que ``out_of_plane_<cual>_tangent`` no es la derivada de la
    fórmula (diferencias centrales con un paso relativo de 10⁻⁷: la
    probabilidad de caer sobre un cambio de rama es despreciable) o en que la
    versión por arreglos (``batch_out_of_plane_<cual>_tangent``) difiere de la
    puntual (también la de la deformación desde el paso 3 del ADR 0046;
    revisión del arquitecto del diff, hallazgo 8)."""
    from solidum.math.batch.schema import StateSchema
    g = getattr(material, f"out_of_plane_{cual}")
    J = getattr(material, f"out_of_plane_{cual}_tangent")
    malas = []
    sigmas, filas = [], []
    schema = StateSchema(material.STATE_SCHEMA or {})
    for k, estado in enumerate(estados):
        for _ in range(6):
            s = rng.standard_normal(3) * 3.0e6
            if g(s, estado) is None:
                continue
            h = 1.0e-7 * float(np.max(np.abs(s)))
            fd = np.array([(g(s + h * e, estado) - g(s - h * e, estado)) / (2.0 * h)
                           for e in np.eye(3)])
            dado = np.asarray(J(s, estado), dtype=float).reshape(-1)
            if not np.allclose(dado, fd, rtol=1e-5, atol=1e-7):
                malas.append(f"estado {k}: {dado} frente a {fd}")
            fila = np.zeros(schema.n_state)
            if estado is not None:
                schema.pack(estado, fila)
            sigmas.append(s)
            filas.append(fila)
    if sigmas:
        S = np.array(filas).reshape(len(filas), schema.n_state)
        por_lotes = getattr(material, f"batch_out_of_plane_{cual}_tangent")(np.array(sigmas), S)
        puntual = np.array([np.asarray(J(s, schema.unpack(f)), dtype=float).reshape(-1)
                            for s, f in zip(sigmas, S)])
        if not np.allclose(por_lotes, puntual, rtol=1e-13, atol=0.0):
            malas.append("la tangente por arreglos difiere de la puntual")
    return malas


class TestComponenteFueraDelPlano(unittest.TestCase):
    """Con una base capturada sobre una etapa no lineal, la salida fuera del
    plano de un material declarado afín es su fórmula aplicada al esfuerzo
    linealizado: la declaración tiene que ser cierta en los estados que el
    material alcanza (revisión del plan del paso B, hallazgo 6)."""

    def test_la_afinidad_declarada_es_cierta(self):
        from solidum.core.linearization import out_of_plane_linearization
        rng = np.random.default_rng(5)
        probados = 0
        for nombre in nombres_programa_principal(MaterialRegistry):
            for material in _variantes(nombre):
                for cual in ("stress", "strain"):
                    metodo = f"out_of_plane_{cual}"
                    if getattr(type(material), metodo) is getattr(Material, metodo):
                        continue
                    if out_of_plane_linearization(material, cual) != "affine":
                        continue
                    estados = _estados_recorridos(material)
                    with self.subTest(material=nombre, componente=cual,
                                      hipotesis=getattr(material, "hypothesis", None)):
                        self.assertEqual(
                            violaciones_de_afinidad(material, cual, estados, rng), [])
                    probados += 1
        self.assertGreaterEqual(probados, 6)

    def test_la_tangente_declarada_es_la_derivada_de_la_formula(self):
        """Todo material que da la tangente de su componente fuera del plano
        (revisión del diff de B-i, hallazgo 3): frente a diferencias centrales
        en los estados de su recorrido de carga, y la versión por arreglos igual
        a la puntual."""
        from solidum.core.linearization import out_of_plane_linearization
        rng = np.random.default_rng(9)
        probados = 0
        for nombre in nombres_programa_principal(MaterialRegistry):
            for material in _variantes(nombre):
                for cual in ("stress", "strain"):
                    if out_of_plane_linearization(material, cual) != "tangent":
                        continue
                    estados = _estados_recorridos(material)
                    with self.subTest(material=nombre, componente=cual,
                                      hipotesis=getattr(material, "hypothesis", None)):
                        self.assertEqual(
                            violaciones_de_tangente(material, cual, estados, rng), [])
                    probados += 1
        self.assertGreaterEqual(probados, 2)

    def test_la_comprobacion_de_la_tangente_discrimina(self):
        """Una tangente con el término desviador cambiado de signo no pasa."""
        material = MaterialRegistry.create("TensionCompressionDamage2D",
                                           **MUESTRAS["TensionCompressionDamage2D"],
                                           hypothesis="plane_strain")
        original = type(material).out_of_plane_stress_tangent

        class Mal(type(material)):
            def out_of_plane_stress_tangent(self, sigma, state_vars=None):
                J = np.array(original(self, sigma, state_vars), dtype=float)
                J[2] = -J[2]
                return J

        mal = Mal.__new__(Mal)
        mal.__dict__.update(material.__dict__)
        estados = _estados_recorridos(material)
        self.assertTrue(violaciones_de_tangente(mal, "stress", estados,
                                                np.random.default_rng(9)))

    def test_la_comprobacion_de_afinidad_discrimina(self):
        """Declarar afín el daño de tracción y compresión (no lo es con daño)
        no pasa la comprobación."""
        material = MaterialRegistry.create("TensionCompressionDamage2D",
                                           **MUESTRAS["TensionCompressionDamage2D"],
                                           hypothesis="plane_strain")
        estados = _estados_recorridos(material)
        self.assertTrue(any(e and e.get("damage_t", 0.0) > 0.0 for e in estados))
        self.assertTrue(violaciones_de_afinidad(material, "stress", estados,
                                                np.random.default_rng(5)))


if __name__ == '__main__':
    unittest.main()

