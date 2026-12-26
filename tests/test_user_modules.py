"""Carga de módulos de usuario (ADR 0020, P4).

Un módulo de usuario es un subpaquete de ``solidum/user/`` que el programa
principal no importa: lo carga el modelo que lo pide (``user_modules`` en el
YAML, ``solidum.load_user_module`` en Python). Sólo puede añadir entradas a los
registros, nunca sustituir las existentes. Se prueba con módulos de juguete
escritos en un directorio temporal y añadidos a ``solidum.user.__path__`` en
un subproceso: sus registros no deben contaminar la sesión de pytest.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_JUGUETE = {
    "__init__.py": '"""Módulo de usuario de juguete para las pruebas."""\n',
    "resortes.py": textwrap.dedent('''\
        from solidum.registry import Registry


        class ResorteRegistry(Registry):
            SPEC_KIND = "resorte_juguete"
            YAML_SECTION = "resortes_juguete"
            YAML_LABEL = "resorte"


        @ResorteRegistry.register
        class ResorteLineal:
            def __init__(self, k: float):
                self.k = k
        '''),
}

_BARRA = textwrap.dedent("""\
    nodes:
      - {id: 1, coords: [0.0, 0.0]}
      - {id: 2, coords: [1.0, 0.0]}
    materials:
      - {id: 1, type: Elastic1D, E: 200.0e9}
    elements:
      - {id: 1, type: Truss2D, nodes: [1, 2], material: 1, A: 1.0e-3}
    """)
_MODELO = _BARRA + "resortes_juguete:\n  - {id: 1, type: ResorteLineal, k: 2.0}\n"

_SCRIPT = textwrap.dedent('''\
    import sys
    from pathlib import Path

    import solidum
    import solidum.user

    solidum.user.__path__.append(sys.argv[1])
    carpeta = Path(sys.argv[2])
    from solidum.utils.yaml_parser import YamlParser, YamlValidationError

    def parsear(texto):
        ruta = carpeta / "modelo.yaml"
        ruta.write_text(texto, encoding="utf-8")
        parser = YamlParser(str(ruta))
        parser.parse()
        return parser

    modelo = Path(sys.argv[3]).read_text(encoding="utf-8")
    assert "juguete" in solidum.available_user_modules()
    assert not any(m.startswith("solidum.user.juguete") for m in sys.modules), \\
        "import solidum cargó el módulo de usuario"

    try:
        parsear(modelo)
        raise AssertionError("sin user_modules la sección del módulo debía fallar")
    except YamlValidationError as exc:
        assert "Secciones desconocidas: ['resortes_juguete']" in str(exc), exc
        assert "decláralo en 'user_modules'" in str(exc), exc
        assert "juguete" in str(exc), exc

    try:
        parsear(modelo + "user_modules: [inexistente]\\n")
        raise AssertionError("un módulo inexistente debía fallar")
    except YamlValidationError as exc:
        assert "Módulo de usuario 'inexistente' desconocido" in str(exc), exc

    parser = parsear(modelo + "user_modules: [juguete]\\n")
    assert parser.resortes_juguete[1].k == 2.0
    assert "solidum.user.juguete.resortes" in sys.modules

    solidum.load_user_module("juguete")        # dos veces: no hace nada
    parser = parsear(modelo + "user_modules: juguete\\n")
    assert parser.resortes_juguete[1].k == 2.0

    # Con el módulo ya cargado en la sesión, el archivo que no lo declara
    # falla igual que en un proceso nuevo: el lector sólo ve los módulos que
    # declara el archivo (ADR 0020, P4).
    try:
        parsear(modelo)
        raise AssertionError("con el módulo cargado, sin user_modules debía fallar igual")
    except YamlValidationError as exc:
        assert "Secciones desconocidas: ['resortes_juguete']" in str(exc), exc
        assert "decláralo en 'user_modules'" in str(exc), exc
    # Fuera de la lectura, los registros ven lo cargado (el uso desde Python).
    from solidum.registry import Registry
    assert "resortes_juguete" in [f.YAML_SECTION for f in Registry.families()]
    assert Registry.families()[-1].get("ResorteLineal")(k=1.0).k == 1.0
    print("OK")
    ''')


def _ejecutar(tmp_path, nombre: str, archivos: dict, script: str, modelo: str) -> None:
    """Escribe el módulo de juguete ``nombre`` y ejecuta ``script`` en un
    subproceso con argumentos ``(carpeta de módulos, carpeta de trabajo,
    YAML base)``; el script termina imprimiendo ``OK``."""
    raiz = tmp_path / "modulos"
    paquete = raiz / nombre
    paquete.mkdir(parents=True)
    for archivo, texto in archivos.items():
        (paquete / archivo).write_text(texto, encoding="utf-8")
    ruta_script = tmp_path / "prueba.py"
    ruta_script.write_text(script, encoding="utf-8")
    ruta_modelo = tmp_path / "modelo_base.yaml"
    ruta_modelo.write_text(modelo, encoding="utf-8")

    r = subprocess.run(
        [sys.executable, str(ruta_script), str(raiz), str(tmp_path), str(ruta_modelo)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().endswith("OK")


def test_modulo_de_usuario_se_carga_solo_cuando_el_modelo_lo_pide(tmp_path):
    _ejecutar(tmp_path, "juguete", _JUGUETE, _SCRIPT, _MODELO)


# Módulo de juguete que intenta sustituir una clase del programa principal
# (además de añadir una familia y un material propios, para comprobar que la
# carga fallida se deshace entera).
_SOMBRA = {
    "__init__.py": '"""Módulo de usuario de juguete que reasigna Elastic2D."""\n',
    "sombra.py": textwrap.dedent('''\
        from solidum.materials.elastic_2d import Elastic2D
        from solidum.registry import MaterialRegistry, Registry


        class SombraRegistry(Registry):
            SPEC_KIND = "sombra_juguete"
            YAML_SECTION = "sombras_juguete"


        @MaterialRegistry.register
        class MaterialNuevoDeSombra(Elastic2D):
            pass


        @MaterialRegistry.register("Elastic2D")
        class ElasticoSombra(Elastic2D):
            pass
        '''),
}

_SCRIPT_SOMBRA = textwrap.dedent('''\
    import sys
    from pathlib import Path

    import solidum
    import solidum.user
    from solidum.materials.elastic_2d import Elastic2D
    from solidum.registry import MaterialRegistry, Registry

    solidum.user.__path__.append(sys.argv[1])
    carpeta = Path(sys.argv[2])
    from solidum.utils.yaml_parser import YamlParser, YamlValidationError

    def intacto():
        assert MaterialRegistry.get("Elastic2D") is Elastic2D
        assert "MaterialNuevoDeSombra" not in MaterialRegistry.names()
        assert "sombras_juguete" not in [f.YAML_SECTION for f in Registry.families()]
        assert Registry.for_spec_kind("sombra_juguete") is None
        assert not any(m.startswith("solidum.user.sombra") for m in sys.modules)

    for _ in range(2):             # el segundo intento vuelve a fallar
        try:
            solidum.load_user_module("sombra")
            raise AssertionError("reasignar Elastic2D debía fallar")
        except ValueError as exc:
            texto = str(exc)
            assert "Módulo de usuario 'sombra': reasigna entradas ya registradas" in texto, texto
            assert ("MaterialRegistry 'Elastic2D': solidum.materials.elastic_2d.Elastic2D "
                    "→ solidum.user.sombra.sombra.ElasticoSombra") in texto, texto
            assert "sólo puede añadir entradas" in texto, texto
        intacto()

    ruta = carpeta / "modelo.yaml"
    ruta.write_text(Path(sys.argv[3]).read_text(encoding="utf-8")
                    + "user_modules: [sombra]\\n", encoding="utf-8")
    try:
        YamlParser(str(ruta)).parse()
        raise AssertionError("el YAML con el módulo que reasigna debía fallar")
    except YamlValidationError as exc:
        assert "user_modules: Módulo de usuario 'sombra': reasigna" in str(exc), exc
    intacto()
    print("OK")
    ''')


def test_un_modulo_no_puede_reasignar_una_entrada_existente(tmp_path):
    """Un módulo de usuario sólo añade entradas a los registros. Si pudiera
    sustituir ``Elastic2D``, cambiaría en silencio el programa principal para
    todos los modelos posteriores de la sesión. La carga fallida se deshace
    entera, y un segundo intento vuelve a fallar."""
    _ejecutar(tmp_path, "sombra", _SOMBRA, _SCRIPT_SOMBRA, _BARRA)


# Módulo de juguete que registra lo que no define: un alias de una clase del
# programa principal y una regla de cuadratura (sin módulo al que atribuirla).
# Además añade un material propio, para comprobar que la carga se deshace.
_AJENO = {
    "__init__.py": '"""Módulo de usuario de juguete que registra lo ajeno."""\n',
    "ajeno.py": textwrap.dedent('''\
        from solidum.materials.elastic_2d import Elastic2D
        from solidum.registry import MaterialRegistry, QuadratureRegistry


        @MaterialRegistry.register
        class MaterialPropioDeAjeno(Elastic2D):
            pass


        MaterialRegistry.register("AliasDeElastic2D", Elastic2D)
        QuadratureRegistry.register("regla_de_ajeno", [(0.0, 0.0)], [1.0])
        '''),
}

_SCRIPT_AJENO = textwrap.dedent('''\
    import sys

    import solidum
    import solidum.user
    from solidum.registry import MaterialRegistry, QuadratureRegistry

    solidum.user.__path__.append(sys.argv[1])
    for _ in range(2):             # el segundo intento vuelve a fallar
        try:
            solidum.load_user_module("ajeno")
            raise AssertionError("registrar lo ajeno debía fallar")
        except ValueError as exc:
            texto = str(exc)
            assert "Módulo de usuario 'ajeno': registra lo que no es suyo" in texto, texto
            assert ("MaterialRegistry 'AliasDeElastic2D': "
                    "solidum.materials.elastic_2d.Elastic2D") in texto, texto
            assert "QuadratureRegistry 'regla_de_ajeno'" in texto, texto
            assert "MaterialPropioDeAjeno" not in texto, texto
        for nombre in ("AliasDeElastic2D", "MaterialPropioDeAjeno"):
            assert nombre not in MaterialRegistry.names(), nombre
        assert "regla_de_ajeno" not in QuadratureRegistry.names()
        assert not any(m.startswith("solidum.user.ajeno") for m in sys.modules)
    print("OK")
    ''')


def test_un_modulo_solo_registra_lo_que_define(tmp_path):
    """El lector atribuye cada entrada a su módulo por el módulo de su clase,
    para ver sólo los módulos que declara el YAML. Un alias de una clase del
    programa principal, o una regla de cuadratura (que no lleva módulo), se
    verían aunque el archivo no declare el módulo: la carga lo rechaza y se
    deshace entera."""
    _ejecutar(tmp_path, "ajeno", _AJENO, _SCRIPT_AJENO, _BARRA)


# Dos módulos de juguete: ``dep_a`` reutiliza ``base_b`` (importa su familia y
# registra en ella una subclase propia).
_BASE_B = {
    "__init__.py": '"""Módulo de usuario de juguete que otro reutiliza."""\n',
    "resortes.py": textwrap.dedent('''\
        from solidum.registry import Registry


        class ResorteBRegistry(Registry):
            SPEC_KIND = "resorte_b_juguete"
            YAML_SECTION = "resortes_b"
            YAML_LABEL = "resorte"


        @ResorteBRegistry.register
        class ResorteB:
            def __init__(self, k: float):
                self.k = k
        '''),
}
_DEP_A = {
    "__init__.py": '"""Módulo de usuario de juguete que reutiliza base_b."""\n',
    "resortes.py": textwrap.dedent('''\
        from solidum.user.base_b.resortes import ResorteB, ResorteBRegistry


        @ResorteBRegistry.register
        class ResorteA(ResorteB):
            pass
        '''),
}

_SCRIPT_DEPENDENCIA = textwrap.dedent('''\
    import sys
    from pathlib import Path

    import solidum
    import solidum.user
    from solidum.registry import Registry
    from solidum.utils.yaml_parser import YamlParser, YamlValidationError

    solidum.user.__path__.append(sys.argv[1])
    carpeta, escenario = Path(sys.argv[2]), sys.argv[3]
    modelo = Path(sys.argv[4]).read_text(encoding="utf-8") + (
        "resortes_b:\\n  - {id: 1, type: ResorteA, k: 2.0}\\n")

    def familia():
        return next(f for f in Registry.families() if f.YAML_SECTION == "resortes_b")

    tipo, nombres = escenario.split(":")
    if tipo == "carga":                 # load_user_module en ese orden
        for nombre in nombres.split(","):
            solidum.load_user_module(nombre)
        assert familia().names() == ["ResorteA", "ResorteB"], familia().names()
    else:                               # un YAML con esos user_modules
        ruta = carpeta / "modelo.yaml"
        ruta.write_text(modelo + f"user_modules: [{nombres}]\\n", encoding="utf-8")
        parser = YamlParser(str(ruta))
        if "base_b" in nombres:
            parser.parse()
            assert parser.resortes_b[1].k == 2.0
        else:                           # la familia es de base_b: hay que declararlo
            try:
                parser.parse()
                raise AssertionError("sin declarar base_b, su sección debía fallar")
            except YamlValidationError as exc:
                assert "Secciones desconocidas: ['resortes_b']" in str(exc), exc
    print("OK")
    ''')


@pytest.mark.parametrize("escenario", [
    "carga:dep_a", "carga:base_b,dep_a", "carga:dep_a,base_b",
    "yaml:dep_a, base_b", "yaml:base_b, dep_a", "yaml:dep_a"])
def test_un_modulo_que_reutiliza_otro_se_carga_en_cualquier_orden(tmp_path, escenario):
    """Lo que registra un módulo de usuario importado por otro es del
    importado, no algo ajeno: la carga de ``dep_a`` funciona sola, antes o
    después de ``base_b`` y en los dos órdenes de ``user_modules`` (la regla
    de lo ajeno no depende de la sesión ni del orden). El YAML que usa la
    familia de ``base_b`` lo declara, como todo módulo cuyos nombres usa
    (revisión del diff del paso 6b-i, AA1)."""
    raiz = tmp_path / "modulos"
    for nombre, archivos in (("base_b", _BASE_B), ("dep_a", _DEP_A)):
        (raiz / nombre).mkdir(parents=True)
        for archivo, texto in archivos.items():
            (raiz / nombre / archivo).write_text(texto, encoding="utf-8")
    script = tmp_path / "prueba.py"
    script.write_text(_SCRIPT_DEPENDENCIA, encoding="utf-8")
    modelo = tmp_path / "modelo_base.yaml"
    modelo.write_text(_BARRA, encoding="utf-8")
    r = subprocess.run(
        [sys.executable, str(script), str(raiz), str(tmp_path), escenario, str(modelo)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().endswith("OK")


def test_modulo_inexistente_desde_python():
    import pytest
    import solidum
    with pytest.raises(ValueError, match="Módulo de usuario 'no_existe' desconocido"):
        solidum.load_user_module("no_existe")
