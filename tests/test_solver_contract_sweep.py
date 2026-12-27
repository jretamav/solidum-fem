"""Barrido del contrato de solvers sobre **todo** el registro.

Tercera pieza, junto a `tests/test_material_contract_sweep.py` y
`tests/test_element_contract_sweep.py`, de la misma idea: ningún test del
proyecto iteraba los registros, así que cada componente nuevo entraba en los
barridos genéricos sólo si alguien lo añadía a mano.

Qué gobierna `PIPELINE_KIND`
----------------------------
Es el atributo declarativo que decide **por qué entrypoint** se despacha un
solver (regla C del ADR 0009). `solidum/entry.py` mantiene el conjunto canónico
`_KNOWN_PIPELINE_KINDS` y rechaza en `run_yaml` cualquier solver con un valor
fuera de él. Un solver nuevo que lo declare mal —o que no lo declare— no es
alcanzable desde YAML: no falla al importarse, simplemente queda inaccesible
para el usuario. Este barrido convierte eso en un fallo ruidoso al registrarlo.

Qué se verifica
---------------
Contrato estructural, no la convergencia ni la física de cada esquema temporal
— eso lo cubren los tests dedicados de cada solver y los benchmarks de
`tests/validation/`. Aquí: que el `PIPELINE_KIND` declarado sea despachable,
que la firma de construcción y de `solve` sea la que el entrypoint espera, y
que la clasificación estática/transitoria concuerde con los parámetros que el
solver realmente pide.

Por qué no se ejecuta cada solver
---------------------------------
Resolver un problema con los trece exigiría un modelo válido por familia
(estático, modal, transitorio, armónico, espectral, térmico), con condiciones
de contorno y parámetros de paso ajustados a cada esquema. Eso ya existe,
repartido en los tests dedicados, y duplicarlo aquí sería frágil sin añadir
cobertura. El valor de este archivo está en lo que ningún test dedicado mira:
el contrato **transversal** que hace despachable a un solver.
"""
import inspect
import os
import sys
import unittest

import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import solidum  # noqa: F401  — dispara el autodiscover que puebla el registro
from solidum.entry import _KNOWN_PIPELINE_KINDS
from solidum.registry import SolverRegistry

# Sólo los solvers del programa principal: los de un módulo de usuario (ADR
# 0020) quedan registrados si sus tests corren en la misma sesión, y cada
# módulo trae su propio barrido.
from _programa_principal import nombres_programa_principal

# Parámetros que cada familia de pipeline exige más allá del assembler.
# Es la clasificación que `entry.py` presupone al despachar: un solver
# transitorio sin `dt` no podría invocarse desde `run_transient`.
PARAMETROS_ESPERADOS = {
    'static': set(),
    'modal': {'n_modes'},
    'transient': {'t_end', 'dt'},
    'harmonic': set(),
    'spectrum': {'n_modes', 'direction', 'spectrum'},
    # T_initial es opcional desde el ADR 0029: puede venir del análisis
    # anterior (previous); sin él, el solver lo exige al resolver.
    'thermal_transient': {'dt', 'n_steps'},
}


def _firma_init(nombre):
    return inspect.signature(SolverRegistry.get(nombre).__init__)


def _parametros_requeridos(nombre):
    """Parámetros obligatorios del constructor, sin `self` ni `assembler`."""
    firma = _firma_init(nombre)
    return {
        p for p, v in firma.parameters.items()
        if p not in ('self', 'assembler')
        and v.default is inspect.Parameter.empty
        and v.kind not in (v.VAR_POSITIONAL, v.VAR_KEYWORD)
    }


class TestRegistroCompleto(unittest.TestCase):

    def test_el_registro_no_esta_vacio(self):
        """Si el autodiscover se rompiera, el barrido pasaría por vacuidad."""
        self.assertGreaterEqual(len(nombres_programa_principal(SolverRegistry)), 13)

    def test_toda_familia_de_pipeline_tiene_al_menos_un_solver(self):
        """Un `PIPELINE_KIND` canónico sin solver que lo implemente señala un
        entrypoint muerto en `entry.py`, o un solver que se dejó de registrar.
        """
        declarados = {
            getattr(SolverRegistry.get(n), 'PIPELINE_KIND', None)
            for n in nombres_programa_principal(SolverRegistry)
        }
        huerfanas = _KNOWN_PIPELINE_KINDS - declarados
        self.assertFalse(
            huerfanas,
            f"Familias de pipeline sin ningún solver registrado: "
            f"{sorted(huerfanas)}")


class TestContratoDeclarativo(unittest.TestCase):
    """`PIPELINE_KIND` y la firma que el entrypoint presupone."""

    def test_pipeline_kind_declarado(self):
        """Sin él, `run_yaml` no sabe por qué entrypoint despachar el solver."""
        for nombre in nombres_programa_principal(SolverRegistry):
            with self.subTest(solver=nombre):
                clase = SolverRegistry.get(nombre)
                self.assertTrue(
                    hasattr(clase, 'PIPELINE_KIND'),
                    f"{nombre} no declara PIPELINE_KIND: quedaría inalcanzable "
                    f"desde YAML sin error visible al importarlo")

    def test_pipeline_kind_es_despachable(self):
        """El valor debe estar en el conjunto canónico de `entry.py`.

        Un typo (`'estatic'`, `'transiente'`) no rompe nada al registrar el
        solver — lo deja inaccesible, que es un fallo mucho más difícil de
        diagnosticar que una excepción.
        """
        for nombre in nombres_programa_principal(SolverRegistry):
            with self.subTest(solver=nombre):
                kind = SolverRegistry.get(nombre).PIPELINE_KIND
                self.assertIn(
                    kind, _KNOWN_PIPELINE_KINDS,
                    f"{nombre}: PIPELINE_KIND={kind!r} no está entre los "
                    f"despachables {sorted(_KNOWN_PIPELINE_KINDS)}")

    def test_primer_parametro_es_el_assembler(self):
        """Todos los entrypoints construyen `Solver(assembler, ...)`."""
        for nombre in nombres_programa_principal(SolverRegistry):
            with self.subTest(solver=nombre):
                params = [p for p in _firma_init(nombre).parameters
                          if p != 'self']
                self.assertTrue(params, f"{nombre}: constructor sin parámetros")
                self.assertEqual(
                    params[0], 'assembler',
                    f"{nombre}: el primer parámetro debe ser `assembler`")

    def test_parametros_coherentes_con_la_familia(self):
        """Lo declarado y lo que el constructor pide deben concordar.

        Un solver marcado como `transient` que no acepte `dt` no es invocable
        por `run_transient`; uno marcado `static` que exija `t_end` tampoco lo
        es por `run`. La discrepancia sólo aparecería al ejecutar el YAML.
        """
        for nombre in nombres_programa_principal(SolverRegistry):
            with self.subTest(solver=nombre):
                clase = SolverRegistry.get(nombre)
                # Un PIPELINE_KIND fuera del canon ya lo caza el test anterior;
                # aquí se salta para que el fallo salga con su mensaje propio y
                # no como un KeyError crudo de esta tabla.
                if clase.PIPELINE_KIND not in PARAMETROS_ESPERADOS:
                    continue
                esperados = PARAMETROS_ESPERADOS[clase.PIPELINE_KIND]
                requeridos = _parametros_requeridos(nombre)

                faltantes = esperados - requeridos
                self.assertFalse(
                    faltantes,
                    f"{nombre} ({clase.PIPELINE_KIND}) no pide {sorted(faltantes)}, "
                    f"que su entrypoint le pasa")

    def test_los_estaticos_no_piden_parametros_temporales(self):
        """Un solver estático que exigiera `dt` revelaría una clasificación
        equivocada — y quedaría inconstruible desde el entrypoint estático."""
        temporales = {'dt', 't_end', 'n_steps'}
        for nombre in nombres_programa_principal(SolverRegistry):
            clase = SolverRegistry.get(nombre)
            if clase.PIPELINE_KIND != 'static':
                continue
            with self.subTest(solver=nombre):
                intrusos = _parametros_requeridos(nombre) & temporales
                self.assertFalse(
                    intrusos,
                    f"{nombre} se declara `static` pero exige {sorted(intrusos)}")


class TestRigidezFija(unittest.TestCase):
    """``FIXED_STIFFNESS`` (ADR 0043, «Consecuencias»): todo solver declara si
    usa una rigidez fija. Los de rigidez fija rechazan el contacto
    (``tests/test_contact_requires_nonlinear.py`` los recorre todos); un
    solver nuevo que no lo declare falla aquí, en vez de aceptar el contacto
    en silencio."""

    def test_todo_solver_declara_si_su_rigidez_es_fija(self):
        for nombre in nombres_programa_principal(SolverRegistry):
            cls = SolverRegistry.get(nombre)
            with self.subTest(solver=nombre):
                flag = inspect.getattr_static(cls, "FIXED_STIFFNESS", "falta")
                self.assertNotEqual(flag, "falta", f"{nombre} no declara FIXED_STIFFNESS")
                if flag is None:
                    self.assertEqual(cls.PIPELINE_KIND, "thermal_transient",
                                     "sólo un análisis térmico puede declarar que no aplica")
                else:
                    self.assertTrue(isinstance(flag, (bool, property)))


def check_follower_loads_declared(testcase, names, registry=None):
    """``FOLLOWER_LOADS`` (ADR 0047, punto 6) declarado **en el cuerpo** de
    cada solver de ``names``: una subclase no hereda el ``True`` de su padre
    (M5). La usan este barrido y el de los módulos de usuario."""
    from solidum.registry import SolverRegistry as _Registry
    registry = registry or _Registry
    for nombre in names:
        cls = registry.get(nombre)
        with testcase.subTest(solver=nombre):
            testcase.assertIn("FOLLOWER_LOADS", cls.__dict__,
                              f"{nombre} no declara FOLLOWER_LOADS en su propio cuerpo")
            flag = cls.__dict__["FOLLOWER_LOADS"]
            if flag is None:
                testcase.assertEqual(cls.PIPELINE_KIND, "thermal_transient",
                                     "sólo un análisis térmico puede declarar que no aplica")
            else:
                testcase.assertIsInstance(flag, bool)


class TestPresionSeguidora(unittest.TestCase):
    """``FOLLOWER_LOADS`` (ADR 0047, punto 6): todo solver declara en su
    cuerpo si admite la presión seguidora; uno que no lo declare la rechaza
    con el texto de la guarda, en vez de heredar el ``True`` de su padre."""

    def test_todo_solver_declara_la_presion_seguidora_en_su_cuerpo(self):
        check_follower_loads_declared(self, nombres_programa_principal(SolverRegistry))

    def test_una_subclase_sin_declaracion_no_hereda_el_si_de_su_padre(self):
        from solidum.math.solvers import ArcLengthSolver
        from solidum.math.solvers._shared import follower_mode

        class Variante(ArcLengthSolver):
            pass

        self.assertNotIn("FOLLOWER_LOADS", Variante.__dict__)
        solver = Variante.__new__(Variante)
        self.assertIsNone(follower_mode(solver))


def check_fields_declared(testcase, names, registry=None):
    """``FIELDS`` (ADR 0049, D13) declarado **en el cuerpo** de cada solver
    de ``names``, con campos conocidos: una subclase no hereda los de su
    padre. La usan este barrido y el de los módulos de usuario."""
    from solidum.core.dof_names import FIELD_NAMES
    from solidum.registry import SolverRegistry as _Registry
    registry = registry or _Registry
    for nombre in names:
        cls = registry.get(nombre)
        with testcase.subTest(solver=nombre):
            testcase.assertIn("FIELDS", cls.__dict__,
                              f"{nombre} no declara FIELDS en su propio cuerpo")
            fields = cls.__dict__["FIELDS"]
            testcase.assertIsInstance(fields, frozenset)
            testcase.assertTrue(fields and fields <= set(FIELD_NAMES),
                                f"{nombre}: {fields}; los campos están en FIELD_NAMES "
                                f"(solidum/core/dof_names.py)")


class TestCamposQueResuelve(unittest.TestCase):
    """``FIELDS`` (ADR 0049, D13): todo solver declara en su cuerpo qué
    campos resuelve; uno que no lo declare resuelve el de su tipo de
    análisis, no los de su padre."""

    def test_todo_solver_declara_sus_campos_en_su_cuerpo(self):
        check_fields_declared(self, nombres_programa_principal(SolverRegistry))

    def test_una_subclase_sin_declaracion_no_hereda_los_campos_de_su_padre(self):
        from solidum.core.dof_names import MECHANICAL_FIELD, THERMAL_FIELD
        from solidum.core.solver import solver_fields
        from solidum.math.solvers import LinearSolver

        class Variante(LinearSolver):
            pass

        self.assertEqual(solver_fields(LinearSolver), {MECHANICAL_FIELD, THERMAL_FIELD})
        self.assertEqual(solver_fields(Variante), {MECHANICAL_FIELD})


class TestContratoDeSolve(unittest.TestCase):
    """`solve` es el método que todos los entrypoints invocan."""

    def test_expone_solve(self):
        for nombre in nombres_programa_principal(SolverRegistry):
            with self.subTest(solver=nombre):
                clase = SolverRegistry.get(nombre)
                self.assertTrue(
                    callable(getattr(clase, 'solve', None)),
                    f"{nombre} no expone un `solve` invocable")

    def test_los_estaticos_reciben_las_cargas_en_solve(self):
        """`static` es la única familia que pasa el vector de fuerzas a `solve`.

        El resto lo recibe en el constructor —una historia temporal, un
        espectro, una excitación armónica no son un vector de cargas puntual—
        y `solve()` se invoca sin argumentos. La división es la que `entry.py`
        presupone al despachar; romperla dejaría el solver inalcanzable desde
        su entrypoint.
        """
        for nombre in nombres_programa_principal(SolverRegistry):
            clase = SolverRegistry.get(nombre)
            if clase.PIPELINE_KIND != 'static':
                continue
            with self.subTest(solver=nombre):
                params = [p for p in inspect.signature(clase.solve).parameters
                          if p != 'self']
                self.assertTrue(
                    params,
                    f"{nombre}.solve no acepta las cargas aplicadas")
                primero = inspect.signature(clase.solve).parameters[params[0]]
                self.assertIs(
                    primero.default, inspect.Parameter.empty,
                    f"{nombre}.solve: las cargas deben ser obligatorias")

    def test_los_no_estaticos_resuelven_sin_argumentos(self):
        """Transitorios, modales, armónicos y espectrales: `solve()` a secas.

        Sus datos de entrada llegan por el constructor, así que cualquier
        parámetro adicional de `solve` debe tener default; si no, el
        entrypoint —que lo llama sin argumentos— fallaría.
        """
        for nombre in nombres_programa_principal(SolverRegistry):
            clase = SolverRegistry.get(nombre)
            if clase.PIPELINE_KIND == 'static':
                continue
            with self.subTest(solver=nombre):
                firma = inspect.signature(clase.solve)
                obligatorios = [
                    p for p, v in firma.parameters.items()
                    if p != 'self'
                    and v.default is inspect.Parameter.empty
                    and v.kind not in (v.VAR_POSITIONAL, v.VAR_KEYWORD)
                ]
                self.assertFalse(
                    obligatorios,
                    f"{nombre}.solve exige {obligatorios}, pero su entrypoint "
                    f"lo invoca sin argumentos")

    def test_los_no_estaticos_devuelven_un_resultado_tipado(self):
        """Las dataclasses de `solidum.results` son la API pública del análisis.

        `run_yaml` valida el tipo devuelto; un solver que retornase un array
        crudo rompería a los consumidores del resultado sin fallar al
        registrarse.
        """
        import solidum.results as resultados

        tipos = tuple(
            obj for obj in vars(resultados).values()
            if isinstance(obj, type) and obj.__name__.endswith('Result')
        )
        self.assertTrue(tipos, "no se encontraron dataclasses de resultado")

        nombres_validos = {t.__name__ for t in tipos}
        for nombre in nombres_programa_principal(SolverRegistry):
            clase = SolverRegistry.get(nombre)
            if clase.PIPELINE_KIND == 'static':
                continue
            with self.subTest(solver=nombre):
                anotacion = inspect.signature(clase.solve).return_annotation
                self.assertIsNot(
                    anotacion, inspect.Signature.empty,
                    f"{nombre}.solve no anota su tipo de retorno")
                texto = (anotacion if isinstance(anotacion, str)
                         else getattr(anotacion, '__name__', str(anotacion)))
                self.assertTrue(
                    any(v in texto for v in nombres_validos),
                    f"{nombre}.solve devuelve {texto!r}, que no es una "
                    f"dataclass de resultado de `solidum.results`")

    def test_los_solvers_en_el_tiempo_dan_la_carga_de_cada_instante(self):
        """La salida del YAML lee `load_at(t)` del solver en el tiempo: su
        callback de paso recibe `t`, no un factor de carga, y sin ella
        `External_Forces` sería `t·F` (defecto M8 del ADR 0047). Un solver en
        el tiempo nuevo sin `load_at` fallaría al escribir resultados, no al
        registrarse."""
        for nombre in nombres_programa_principal(SolverRegistry):
            clase = SolverRegistry.get(nombre)
            if clase.PIPELINE_KIND not in ('transient', 'thermal_transient'):
                continue
            with self.subTest(solver=nombre):
                self.assertTrue(
                    callable(getattr(clase, 'load_at', None)),
                    f"{nombre} no expone `load_at(t)`, la carga del instante que "
                    f"lee la salida del YAML")

    def test_step_callback_es_opcional_donde_existe(self):
        """`_invoke_solve` en `entry.py` detecta por firma si pasar el callback.

        Un solver que lo declarase obligatorio rompería ese despacho: el
        entrypoint lo llama sin él cuando no hay callback que pasar.
        """
        for nombre in nombres_programa_principal(SolverRegistry):
            with self.subTest(solver=nombre):
                firma = inspect.signature(SolverRegistry.get(nombre).solve)
                if 'step_callback' not in firma.parameters:
                    continue
                self.assertIsNot(
                    firma.parameters['step_callback'].default,
                    inspect.Parameter.empty,
                    f"{nombre}.solve exige `step_callback`; debe ser opcional")


class TestCoberturaDeLaTabla(unittest.TestCase):
    """La tabla de familias se mantiene sincronizada con `entry.py`."""

    def test_la_tabla_cubre_todas_las_familias_canonicas(self):
        """Si `entry.py` añade una familia y esta tabla no, el test de
        coherencia de parámetros lanzaría `KeyError` en vez de fallar con un
        mensaje útil. Este test lo convierte en un fallo explícito.
        """
        sin_entrada = _KNOWN_PIPELINE_KINDS - set(PARAMETROS_ESPERADOS)
        self.assertFalse(
            sin_entrada,
            f"Familias de pipeline sin entrada en PARAMETROS_ESPERADOS: "
            f"{sorted(sin_entrada)}. Añádelas.")

        sobrantes = set(PARAMETROS_ESPERADOS) - _KNOWN_PIPELINE_KINDS
        self.assertFalse(
            sobrantes,
            f"PARAMETROS_ESPERADOS nombra familias que `entry.py` ya no "
            f"reconoce: {sorted(sobrantes)}")


# ---------------------------------------------------------------------------
# Campos declarados frente a lo que hace cada solver (ADR 0049, D13; revisión
# del plan del paso 6b-iii, B5)
# ---------------------------------------------------------------------------
#: Un modelo de cada campo: un voladizo de marcos con masa y carga en la punta
#: (nodo 4, el ``TIP`` de los parámetros mínimos) y la pared térmica de la
#: base del barrido del paso 4.
BASES_POR_CAMPO = {
    "mechanical": """
nodes:
  - {id: 1, coords: [0.0, 0.0]}
  - {id: 2, coords: [1.0, 0.0]}
  - {id: 3, coords: [2.0, 0.0]}
  - {id: 4, coords: [3.0, 0.0]}
materials:
  - {id: 1, type: Elastic1D, E: 2.0e11, density: 7850.0}
elements:
  - {id: 1, type: Frame2DEuler, material: 1, nodes: [1, 2], A: 1.0e-2, I: 8.33e-6}
  - {id: 2, type: Frame2DEuler, material: 1, nodes: [2, 3], A: 1.0e-2, I: 8.33e-6}
  - {id: 3, type: Frame2DEuler, material: 1, nodes: [3, 4], A: 1.0e-2, I: 8.33e-6}
boundary_conditions_by_node:
  - {node_id: 1, ux: 0.0, uy: 0.0, rz: 0.0}
point_loads:
  - {node_id: 4, uy: -1000.0}
output: {file_name: m, log_level: ERROR}
""",
    "thermal": os.path.join(os.path.dirname(__file__), "data", "barrido_paso4",
                            "theta_termico.yaml"),
}


def _campos_params():
    """``(nombre, campo)`` de cada solver de la tabla mínima, también los de
    los módulos de usuario (revisión del diff del paso 6b-iii-b, AD10)."""
    from _solvers_minimos import PARAMS, PARAMS_MODULOS
    nombres = list(PARAMS) + [n for bloques in PARAMS_MODULOS.values() for n in bloques]
    return [(nombre, campo) for nombre in nombres for campo in BASES_POR_CAMPO]



@pytest.mark.parametrize("nombre,campo", _campos_params())
def test_cada_solver_resuelve_los_campos_que_declara_y_rechaza_los_demas(
        nombre, campo, tmp_path, capsys):
    """Declarado frente a hecho: con el campo en su ``FIELDS``, el solver
    resuelve el modelo de ese campo (código 0); sin él, la lectura lo rechaza
    (código 2) con el texto de :func:`solver_field_problem`. Antes, cinco
    solvers del problema mecánico daban traza sobre el modelo térmico y
    otros cinco, código 0; ``ThetaMethodSolver`` sobre un marco, código 0."""
    import yaml
    from _solvers_minimos import PARAMS, PARAMS_MODULOS
    from solidum.__main__ import main
    from solidum.core.solver import solver_fields
    base = BASES_POR_CAMPO[campo]
    texto = open(base, encoding="utf-8").read() if base.endswith(".yaml") else base
    data = yaml.safe_load(texto)
    modulo = next((m for m, bloques in PARAMS_MODULOS.items() if nombre in bloques), None)
    bloque = PARAMS[nombre] if modulo is None else PARAMS_MODULOS[modulo][nombre]
    data["solver"] = yaml.safe_load(bloque.replace("TIP", "4"))
    if modulo is not None:
        data["user_modules"] = [modulo]
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    code = main([str(path)])
    salida = capsys.readouterr()
    from solidum.user import load_user_module
    if modulo is not None:
        load_user_module(modulo)
    cls = SolverRegistry.get(data["solver"]["type"])
    if campo in solver_fields(cls):
        assert code == 0, salida.out + salida.err
    else:
        assert code == 2, salida.out + salida.err
        assert f"{cls.__name__} resuelve el problema" in salida.out + salida.err


if __name__ == '__main__':
    unittest.main()
