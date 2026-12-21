"""Comprobación genérica de los parámetros de un componente a partir de su
firma anotada (``solidum.core.parameters``, ADR 0049 punto 4).

Las reglas se prueban sobre clases propias registradas en un registro de
prueba, para que no dependan de ningún componente concreto; el barrido
sobre todos los componentes de Solidum está en
``test_parameter_sweep.py``."""
from __future__ import annotations

import dataclasses
import inspect
import math
import pickle
import copy
from typing import Annotated, Optional

import numpy as np
import pytest

from solidum.core.errors import InvalidParameterError, ModelInputError
from solidum.core.parameters import (
    NonNegative, Positive, check_call, float_array, install, parameter_plan, validated_classes,
    validated_init,
)
from solidum.registry import Registry


class _Prueba(Registry):
    YAML_LABEL = "componente de prueba"


@_Prueba.register("Viga")
class _Viga:
    def __init__(self, element_id: int, nodes: list, material: object,
                 A: Annotated[float, Positive], n_ip: int = 3, lumping: str = "consistent",
                 symmetric: bool = True, r: Annotated[float, NonNegative] = 0.0,
                 L0: Annotated[float, Positive] | None = None, quadrature: str | tuple | None = None,
                 tol: float = 1e-8):
        self.A, self.n_ip, self.lumping, self.symmetric = A, n_ip, lumping, symmetric
        self.r, self.L0, self.quadrature, self.tol = r, L0, quadrature, tol


def _viga(**kw):
    datos = dict(element_id=7, nodes=[1, 2], material=object(), A=2.0)
    datos.update(kw)
    return _Prueba.create("Viga", **datos)


class TestEscalares:
    def test_un_valor_valido_construye_y_llega_tal_cual(self):
        v = _viga(A=np.float64(2.5), tol=1)
        assert v.A == 2.5 and v.tol == 1

    @pytest.mark.parametrize("valor, texto", [
        (-1.0, "A debe ser positivo (se recibió -1.0)"),
        (0, "A debe ser positivo (se recibió 0)"),
        (math.nan, "A debe ser un número finito (se recibió nan)"),
        (math.inf, "A debe ser un número finito (se recibió inf)"),
        ("abc", "A debe ser un número (se recibió 'abc')"),
        (True, "A debe ser un número (se recibió true)"),
        (None, "A debe ser un número (se recibió nada (None))"),
        ([1.0], "A debe ser un número (se recibió [1.0])"),
    ])
    def test_un_float_marcado_rechaza_lo_que_no_es_un_numero_finito_positivo(self, valor, texto):
        with pytest.raises(InvalidParameterError) as info:
            _viga(A=valor)
        assert str(info.value) == f"_Viga(id=7): {texto}."
        assert isinstance(info.value, ModelInputError) and isinstance(info.value, ValueError)

    def test_nonnegative_admite_el_cero_y_rechaza_el_negativo(self):
        assert _viga(r=0.0).r == 0.0
        with pytest.raises(InvalidParameterError, match="r no puede ser negativo"):
            _viga(r=-1e-12)

    def test_un_entero_de_valor_entero_llega_como_int(self):
        """H12: ``n_ip: 3.0`` es 3, y el constructor recibe un ``int``."""
        v = _viga(n_ip=3.0)
        assert v.n_ip == 3 and type(v.n_ip) is int

    def test_un_entero_posicional_tambien_se_normaliza(self):
        v = _Viga(7, [1, 2], object(), 2.0, 4.0)
        assert v.n_ip == 4 and type(v.n_ip) is int

    @pytest.mark.parametrize("valor", [3.5, True, "3", math.nan])
    def test_un_entero_rechaza_lo_que_no_tiene_valor_entero(self, valor):
        with pytest.raises(InvalidParameterError, match="n_ip debe ser"):
            _viga(n_ip=valor)

    @pytest.mark.parametrize("valor, texto", [
        (1e308, "n_ip es un entero demasiado grande (se recibió 1e+308)"),
        (10 ** 20, "n_ip es un entero demasiado grande (se recibió 100000000000000000000)"),
        (1e16, "n_ip escrito con decimales no es un entero exacto: escríbalo sin decimales "
               "(se recibió 1e+16)"),
    ], ids=["flotante_enorme", "entero_enorme", "flotante_inexacto"])
    def test_un_entero_que_no_cabe_o_no_es_exacto_se_rechaza(self, valor, texto):
        """Revisión del plan del paso 3 del ADR 0049: ``ny: 1e308``
        llegaba al constructor como un ``int`` enorme y acababa en un error
        de NumPy con traza. Por la vía rápida (un ``int`` de Python) y por la
        lenta (un ``float``)."""
        with pytest.raises(InvalidParameterError) as info:
            _viga(n_ip=valor)
        assert str(info.value) == f"_Viga(id=7): {texto}."

    def test_los_enteros_del_limite_se_aceptan(self):
        assert _viga(n_ip=2 ** 63 - 1).n_ip == 2 ** 63 - 1
        assert _viga(n_ip=2.0 ** 53).n_ip == 2 ** 53

    def test_bool_y_str(self):
        with pytest.raises(InvalidParameterError, match="symmetric debe ser true o false"):
            _viga(symmetric=1)
        with pytest.raises(InvalidParameterError, match="lumping debe ser un texto"):
            _viga(lumping=3)

    def test_none_se_admite_si_la_anotacion_o_el_valor_por_omision_lo_dicen(self):
        assert _viga(L0=None).L0 is None
        assert _viga(quadrature=None).quadrature is None

    def test_una_union_con_un_tipo_no_escalar_no_se_comprueba(self):
        """``str | tuple | None`` es documentación: no se rechaza aquí (lo
        hace, si toca, el propio constructor)."""
        assert _viga(quadrature=3.5).quadrature == 3.5

    def test_los_marcadores_actuan_dentro_de_optional(self):
        with pytest.raises(InvalidParameterError, match="L0 debe ser positivo"):
            _viga(L0=0.0)


class TestFirma:
    def test_falta_un_obligatorio(self):
        with pytest.raises(InvalidParameterError, match=r"falta el parámetro obligatorio A"):
            _Prueba.create("Viga", element_id=1, nodes=[], material=None)

    def test_una_clave_desconocida_nombra_las_admitidas(self):
        with pytest.raises(InvalidParameterError) as info:
            _viga(AA=1.0)
        assert "parámetro desconocido AA (admitidos: material, A, n_ip" in str(info.value)

    def test_un_excluido_que_falta_es_un_typeerror_de_python(self):
        """``nodes``, ``element_id`` y las referencias sólo los omite un guion
        (mal uso del API): siguen siendo el ``TypeError`` de Python."""
        with pytest.raises(TypeError):
            _Prueba.create("Viga", element_id=1, material=None, A=1.0)

    def test_demasiados_posicionales_es_un_typeerror_de_python(self):
        with pytest.raises(TypeError):
            _Viga(*range(20))

    def test_todos_los_problemas_de_la_llamada_juntos(self):
        with pytest.raises(InvalidParameterError) as info:
            _viga(A=-1, n_ip=2.5, tol=math.nan)
        assert info.value.problems == [
            "_Viga(id=7): A debe ser positivo (se recibió -1).",
            "_Viga(id=7): n_ip debe ser un entero (se recibió 2.5).",
            "_Viga(id=7): tol debe ser un número finito (se recibió nan).",
        ]


class TestGancho:
    def test_la_firma_publica_no_cambia(self):
        assert list(inspect.signature(_Viga).parameters)[:4] == [
            "element_id", "nodes", "material", "A"]

    def test_envolver_dos_veces_no_duplica(self):
        antes = _Viga.__init__
        install(_Viga)
        _Prueba.register("OtraVez", _Viga)
        assert _Viga.__init__ is antes

    def test_un_init_heredado_de_una_base_no_registrada_se_envuelve_en_la_registrada(self):
        class Base:
            def __init__(self, k: Annotated[float, Positive]):
                self.k = k

        @_Prueba.register("Hija")
        class Hija(Base):
            pass

        assert "__init__" in Hija.__dict__
        assert not getattr(Base.__dict__["__init__"], "__solidum_validated__", False)
        with pytest.raises(InvalidParameterError, match="Hija: k debe ser positivo"):
            Hija(k=-1)
        assert Base(k=-1).k == -1  # la base sin registrar no cambia

    def test_una_subclase_con_init_propio_se_compara_con_su_firma_y_la_base_con_la_suya(self):
        @_Prueba.register("Padre")
        class Padre:
            def __init__(self, a: Annotated[float, Positive]):
                self.a = a

        @_Prueba.register("Nieta")
        class Nieta(Padre):
            def __init__(self, b: int, a: float = 1.0):
                super().__init__(a=a)
                self.b = b

        assert Nieta(b=2.0).b == 2
        with pytest.raises(InvalidParameterError, match="Nieta: a debe ser positivo"):
            Nieta(b=1, a=-1.0)  # la firma de la nieta lo deja pasar; la del padre no

    def test_una_clase_sin_init_no_admite_claves(self):
        @_Prueba.register("SinParametros")
        class SinParametros:
            pass

        SinParametros()
        assert str(inspect.signature(SinParametros)) == "()"
        with pytest.raises(InvalidParameterError,
                           match=r"parámetro desconocido x \(admitidos: ninguno\)"):
            SinParametros(x=1)
        with pytest.raises(TypeError):
            SinParametros(1)

    def test_una_clase_que_construye_en_new_no_se_envuelve(self):
        """Un ``NamedTuple`` construye en ``__new__``: envolverle un
        ``__init__`` «sin parámetros» lo rompería en todo el proceso."""
        from typing import NamedTuple

        class Regla(NamedTuple):
            n: int
            w: float

        _Prueba.register("Regla", Regla)
        assert "__init__" not in Regla.__dict__
        assert Regla(3, 2.0) == (3, 2.0) and _Prueba.create("Regla", n=3, w=2.0).n == 3

    def test_una_fabrica_registrada_no_se_envuelve(self):
        def fabrica(k: float):
            return ("hecho", k)

        _Prueba.register("fabrica", fabrica)
        hecho, k = _Prueba.create("fabrica", k=math.nan)  # sin comprobar: no es una clase
        assert hecho == "hecho" and math.isnan(k)
        assert not getattr(fabrica, "__solidum_validated__", False)

    def test_un_tipo_inmutable_se_registra_sin_envolver(self):
        _Prueba.register("Entero", int)
        assert _Prueba.create("Entero") == 0

    def test_pickle_y_deepcopy_no_pasan_por_el_gancho(self):
        v = _viga()
        assert pickle.loads(pickle.dumps(v)).A == 2.0
        assert copy.deepcopy(v).A == 2.0


@validated_init
@dataclasses.dataclass(frozen=True)
class _Primitivo:
    d: Annotated[float, Positive]
    p: Optional[Annotated[float, Positive]] = None


@_Prueba.register("ConReferencia")
class _ConReferencia:
    REFERENCE_KWARGS = {"ley": None}

    def __init__(self, ley: object, k: Annotated[int, Positive], x: float = None):
        self.ley, self.k, self.x = ley, k, x


class TestReglasDocumentadas:
    """Reglas del módulo que ningún componente de hoy ejercita (revisión del
    diff del paso 2a, Q4)."""

    def test_la_falta_de_una_referencia_es_un_typeerror_de_python(self):
        with pytest.raises(TypeError):
            _ConReferencia(k=1)

    def test_un_none_por_omision_admite_none_aunque_la_anotacion_no_lo_diga(self):
        assert _ConReferencia(ley=None, k=1, x=None).x is None

    def test_un_entero_con_marcador_comprueba_el_dominio(self):
        with pytest.raises(InvalidParameterError, match="k debe ser positivo"):
            _ConReferencia(ley=None, k=0)

    def test_un_entero_de_numpy_llega_como_int(self):
        v = _ConReferencia(ley=None, k=np.int64(2))
        assert v.k == 2 and type(v.k) is int

    def test_un_arreglo_de_dimension_cero_llega_como_escalar_de_python(self):
        v = _viga(A=np.array(0.5), n_ip=np.array(3.0))
        assert v.A == 0.5 and type(v.A) is float and v.n_ip == 3 and type(v.n_ip) is int
        with pytest.raises(InvalidParameterError, match="A debe ser positivo"):
            _viga(A=np.array(-1.0))

    @pytest.mark.parametrize("valor", [10**400, -10**400])
    def test_un_entero_fuera_del_rango_de_float_no_es_un_numero_finito(self, valor):
        with pytest.raises(InvalidParameterError, match="A debe ser un número finito"):
            _viga(A=valor)


class TestPrimitivos:
    def test_validated_init_en_una_dataclass(self):
        assert _Primitivo(d=1.0).d == 1.0
        with pytest.raises(InvalidParameterError, match="_Primitivo: d debe ser positivo"):
            _Primitivo(d=0.0)
        with pytest.raises(InvalidParameterError, match="p debe ser positivo"):
            _Primitivo(d=1.0, p=-2.0)

    def test_validated_init_deja_la_clase_en_la_lista_de_los_barridos(self):
        assert _Primitivo in validated_classes()


def test_check_call_devuelve_los_argumentos_normalizados():
    init = _Viga.__init__.__wrapped__
    args, kwargs = check_call(init, frozenset({"material"}), object(), (7, [], None, 1.0),
                              {"n_ip": 5.0})
    assert args == (7, [], None, 1.0) and kwargs == {"n_ip": 5} and type(kwargs["n_ip"]) is int


def test_el_plan_se_arma_una_vez_por_funcion():
    init = _Viga.__init__.__wrapped__
    assert parameter_plan(init, frozenset()) is parameter_plan(init, frozenset())


# ---------------------------------------------------------------------------
# Vía rápida ≡ vía lenta (revisión del diff del paso 2a, Q3)
# ---------------------------------------------------------------------------

def _rejilla_de_specs():
    from itertools import combinations
    from solidum.core.parameters import ScalarSpec
    tipos = (float, int, bool, str)
    dominios = [(), (Positive,), (NonNegative,), (Positive, NonNegative)]
    for r in range(1, 5):
        for kinds in combinations(tipos, r):
            for d in dominios:
                for allow_none in (False, True):
                    yield ScalarSpec(frozenset(kinds), allow_none, d)


_VALORES = [0, 1, -1, 3, 2**60, 10**400, -10**400, 0.0, -0.0, 1.0, -1.0, 2.5, 3.0, 1e308,
            math.nan, math.inf, -math.inf, True, False, None, "x", "3", "",
            np.float64(2.0), np.float64(-1.0), np.float64(math.nan), np.float32(0.5),
            np.int64(2), np.int64(-3), np.uint8(4), np.bool_(True), np.str_("a"),
            np.array(2.0), np.array(3), np.array(True), np.array([1.0]),
            __import__("fractions").Fraction(1, 2), __import__("decimal").Decimal("2"),
            [1.0], (1.0,), {"a": 1}, object()]


def _igual(a, b):
    from solidum.core.parameters import VALID
    if a is VALID or b is VALID:
        return a is b
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return type(a) is type(b) and a == b


def test_la_via_rapida_decide_igual_que_la_lenta():
    from solidum.core.parameters import _checker, check_value
    distintos = []
    for spec in _rejilla_de_specs():
        for por_omision_none in (False, True):
            rapida = _checker(spec, por_omision_none)
            for v in _VALORES:
                a, b = rapida(v), check_value(spec, v, por_omision_none)
                if not _igual(a, b):
                    distintos.append((sorted(k.__name__ for k in spec.kinds), spec.domains,
                                      spec.allow_none, por_omision_none, repr(v), a, b))
    assert not distintos, distintos[:5]


# ---------------------------------------------------------------------------
# Paso 2b: nota del marcador, componente en el mensaje, nombre desconocido
# ---------------------------------------------------------------------------

class TestNotaDelMarcador:
    """``with_note`` es el mismo dominio con una explicación del rechazo
    (revisión del plan del paso 2b, R5)."""

    def test_el_mensaje_lleva_la_nota_y_el_dominio_es_el_mismo(self):
        from solidum.core.parameters import NonNegative, check_value, scalar_spec
        nota = NonNegative.with_note("El cero desactiva la opción.")
        assert nota.name == NonNegative.name and nota is not NonNegative
        assert nota.accepts(0.0) and not nota.accepts(-1.0)
        texto = check_value(scalar_spec(Annotated[float, nota]), -2.0, False)
        assert texto == "no puede ser negativo (se recibió -2.0). El cero desactiva la opción"
        assert "with_note" in repr(nota)

    def test_un_material_con_nota_la_muestra_al_rechazar(self):
        from solidum.materials.von_mises_2d import VonMises2D
        with pytest.raises(InvalidParameterError,
                           match=r"^VonMises2D: H no puede ser negativo \(se recibió -1\.0\)\. "
                                 r"El ablandamiento \(H < 0\) requiere una regularización"):
            VonMises2D(E=1.0, nu=0.3, sigma_y=1.0, H=-1.0)


class TestComponenteEnElMensaje:
    """El envoltorio del registro pone el componente a todo
    ``InvalidParameterError`` del constructor; uno construido dentro de otro
    queda encadenado; la cadena de ``super()`` no repite la etiqueta
    (revisión del plan del paso 2b, R2)."""

    def test_el_error_del_constructor_lleva_el_componente(self):
        from solidum.materials.elastic_2d import Elastic2D
        with pytest.raises(InvalidParameterError, match=r"^Elastic2D: nu=0\.6 fuera del rango"):
            Elastic2D(E=1.0, nu=0.6)

    def test_un_componente_construido_dentro_de_otro_queda_encadenado(self):
        from solidum.materials.damage_2d import IsotropicDamage2D
        with pytest.raises(InvalidParameterError) as exc:
            IsotropicDamage2D(E=1.0, nu=0.6, kappa_0=1e-4, alpha=100.0)
        assert str(exc.value).startswith("IsotropicDamage2D: Elastic2D: nu=0.6 fuera del rango")
        assert exc.value.problems == [str(exc.value)]

    def test_la_cadena_de_super_no_repite_la_etiqueta(self):
        from solidum.core.node import Node
        from solidum.elements.truss import Truss2DCorot
        from solidum.materials.elastic import Elastic1D
        nodos = [Node(1, [0.0, 0.0]), Node(2, [0.0, 0.0])]   # longitud nula
        with pytest.raises(InvalidParameterError) as exc:
            Truss2DCorot(7, nodos, Elastic1D(E=1.0), A=1.0)
        assert str(exc.value).count("Truss2DCorot") == 1
        assert str(exc.value).startswith("Truss2DCorot(id=7): ")

    def test_el_metodo_de_otro_objeto_lo_nombra_y_el_elemento_se_antepone(self):
        from solidum.core.node import Node
        from solidum.elements.truss import Truss2D
        from solidum.materials.concrete_1d import ManderConcrete1D
        mat = ManderConcrete1D(fc=30e6, eps_c=0.002, E=30e9, eps_cu=0.0035, ft=3e6, G_f=100.0)
        with pytest.raises(InvalidParameterError,
                           match=r"^Truss2D\(id=3\): ManderConcrete1D: la longitud característica"):
            Truss2D(3, [Node(1, [0.0, 0.0]), Node(2, [1.0, 0.0])], mat, A=0.01)

    def test_from_yaml_lleva_el_componente(self):
        from solidum.materials.interface.bond_slip import BondSlipModelCode
        with pytest.raises(InvalidParameterError, match=r"^BondSlipModelCode: model_code_2010 necesita fcm"):
            BondSlipModelCode.from_yaml({"model_code_2010": {}}, resolve=None)

    def test_locate_es_idempotente_con_el_mismo_objeto(self):
        e = InvalidParameterError("a mal.")
        dueno = object()
        e.locate("X", dueno)
        e.locate("X", dueno)
        assert str(e) == "X: a mal."
        e.locate("Y", object())
        assert str(e) == "Y: X: a mal." and e.problems == ["Y: X: a mal."]


class TestNombreDesconocido:
    """Un nombre que no está registrado es un dato inválido (marca de
    entrada) y conserva ``KeyError``, lo que prometía ``Registry.get``
    (revisión del plan del paso 2b, R7)."""

    def test_las_tres_consultas_lanzan_la_misma_clase(self):
        from solidum.core.errors import UnknownComponentError
        from solidum.registry import ElementRegistry, QuadratureRegistry
        for llamada in (lambda: ElementRegistry.get("NoExiste"),
                        lambda: ElementRegistry.create("NoExiste"),
                        lambda: QuadratureRegistry.get("9x9")):
            with pytest.raises(UnknownComponentError) as exc:
                llamada()
            e = exc.value
            assert isinstance(e, KeyError) and isinstance(e, ValueError)
            assert isinstance(e, ModelInputError) and isinstance(e, InvalidParameterError)
            assert not str(e).startswith(("'", '"')), "el texto sin las comillas de KeyError"
            assert pickle.loads(pickle.dumps(e)).problems == e.problems


class TestContextoDeLosBloques:
    """Lo que rechaza una receta que el YAML da en un bloque propio lleva el
    nombre del bloque (revisión del diff del paso 2b, Q9)."""

    def test_model_code_2010(self):
        from solidum.materials.interface.bond_slip import BondSlipModelCode
        with pytest.raises(InvalidParameterError,
                           match=r"^BondSlipModelCode: model_code_2010: fcm debe ser > 0"):
            BondSlipModelCode.from_yaml({"model_code_2010": {"fcm": -1.0}}, resolve=None)

    def test_el_error_del_propio_constructor_no_repite_el_bloque(self):
        from solidum.materials.interface.bond_slip import BondSlipModelCode
        with pytest.raises(InvalidParameterError) as exc:
            BondSlipModelCode.from_yaml({"model_code_2010": {"fcm": 30e6, "bond": "x"}},
                                        resolve=None)
        assert str(exc.value).startswith("BondSlipModelCode: model_code_2010: bond debe ser")

    def test_confinamiento_de_mander(self):
        from solidum.materials.concrete_1d import ManderConcrete1D
        with pytest.raises(InvalidParameterError, match=r"^ManderConcrete1D: confinement: rho_s"):
            ManderConcrete1D(confinement={"fc0": 30e6, "f_yh": 400e6, "eps_su": 0.1,
                                          "eps_c0": 0.002, "k_e": 0.95, "rho_s": -0.01})

    def test_el_error_no_retiene_el_objeto_a_medio_construir(self):
        """Q4: el error guarda la identidad del dueño, no el objeto, y se
        serializa aunque el dueño no se pueda serializar."""
        import threading

        class _NoSerializable:
            def __init__(self):
                self.candado = threading.Lock()

        e = InvalidParameterError("a mal.")
        e.locate("X", _NoSerializable())
        copia = pickle.loads(pickle.dumps(e))
        assert str(copia) == "X: a mal." and copia.problems == ["X: a mal."]


class TestConversionExplicita:
    """``float_array``: la conversión explícita de un parámetro no escalar
    (ADR 0049, punto 4). NumPy convertiría en silencio un booleano, un texto
    o ``None`` (``True`` → 1.0, ``'1.5'`` → 1.5, ``None`` → nan)."""

    def test_una_lista_de_numeros_es_un_arreglo(self):
        a = float_array([[0, 1.5], [2, 3]], "points")
        assert a.dtype == float and a.shape == (2, 2)

    @pytest.mark.parametrize("valor", ["abc", "1.5", ["1", "2"], [True, 1.0], [None, 1.0],
                                       {"a": 1}, [[1.0, 2.0], [3.0]], np.array(["1"])],
                             ids=["texto", "numero_texto", "lista_textos", "booleano", "none",
                                  "dict", "irregular", "arreglo_textos"])
    def test_lo_que_no_es_una_lista_de_numeros_se_rechaza(self, valor):
        with pytest.raises(InvalidParameterError, match="points debe ser una lista de números"):
            float_array(valor, "points")

    @pytest.mark.parametrize("valor", [[0.0, math.nan], [math.inf, 1.0]], ids=["nan", "inf"])
    def test_un_valor_no_finito_se_rechaza(self, valor):
        with pytest.raises(InvalidParameterError, match="points debe tener sólo números finitos"):
            float_array(valor, "points")
