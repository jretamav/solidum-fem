"""Los elementos llegan a su material, sección o ley de interfaz sólo por los
ganchos de ``Element`` (ADR 0048 punto 4; pieza P11 del ADR 0020).

Los ganchos (``material_response``, ``section_response``, ``interface_response``,
``interface_energy``, ``material_probe``, ``section_probe``) son el único
punto donde un análisis de rigidez fija podrá sustituir la respuesta de cada
punto por su linealización. Un elemento N+1 que llame directamente al material
quedaría fuera de esa sustitución sin que nada lo dijera. Tres controles, que
no se dan de alta por elemento:

1. **Espía** (la garantía de fondo): en todo elemento del arnés de contrato,
   cada punto recibe exactamente una respuesta por evaluación
   (``compute_element_state`` y ``linearized_response``) y las sondas no
   cuentan como respuesta. Detecta cualquier forma de saltarse los ganchos
   (un alias, un ayudante de módulo) y una segunda llamada por punto, que
   pisaría la captura de la base del paso A.
2. **Sintáctico**: en ``solidum/elements/`` y en los archivos completos de las
   demás clases de elemento del paquete (``solidum/bc``, módulos de usuario
   cargados; sin ``OWN_STATE``), ninguna referencia a ``compute_state``,
   ``compute_traction``, ``response_*`` ni a ``stored_energy`` de otro objeto,
   ni ``getattr`` con esos nombres (también en una cadena formateada) o con
   ``SECTION_RESPONSE``. Cubre los elementos sin fábrica en el arnés.
3. **Métodos plantilla**: ninguna subclase de ``Element`` cargada redefine los
   ganchos ni ``linearized_response`` (por resolución: también desde un mixin).

También aquí: el barrido de ``OWN_STATE`` (toda clase con material mecánico
que redefine los ganchos de estado lo declara).
"""
import ast
import collections
import copy
import inspect
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

import solidum  # noqa: E402  — autodiscover
from solidum.core.element import _FINAL_METHODS, Element  # noqa: E402
from solidum.core.node import Node  # noqa: E402
from solidum.core.point_quantity import FLUX, point_quantity  # noqa: E402
from solidum.registry import (ElementRegistry, InterfaceMaterialRegistry,  # noqa: E402
                              MaterialRegistry, SectionRegistry)
from test_element_contract_sweep import FABRICAS, MAT_INTERFAZ  # noqa: E402

PAQUETE = Path(solidum.__file__).resolve().parent
ELEMENTOS = PAQUETE / "elements"
#: Métodos de las leyes que sólo los ganchos llaman.
RESPUESTAS = frozenset({"compute_state", "compute_traction"})
#: Ganchos que dan la respuesta del punto (una por punto y por evaluación).
GANCHOS_DE_RESPUESTA = ("material_response", "section_response", "interface_response")
#: Ganchos de consulta: no cuentan como respuesta.
SONDAS = ("material_probe", "section_probe", "interface_energy")
#: Ganchos de estado: una clase que los redefine guarda estado propio.
GANCHOS_DE_ESTADO = ("commit_state", "prepare_step", "revise_step")
#: Registros de las leyes mecánicas que un elemento puede referir.
REGISTROS_MECANICOS = (MaterialRegistry, InterfaceMaterialRegistry, SectionRegistry)


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _cargar_modulos_de_usuario():
    from solidum.user import available_user_modules, load_user_module
    for nombre in available_user_modules():
        load_user_module(nombre)


def _subclases(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclases(sub)


def _elementos_del_paquete():
    """Toda subclase de ``Element`` del paquete (registrada o no), con los
    módulos de usuario cargados."""
    _cargar_modulos_de_usuario()
    return sorted({k for k in _subclases(Element) if k.__module__.startswith("solidum.")},
                  key=lambda k: (k.__module__, k.__qualname__))


# --- 1. Espía: una respuesta por punto y por evaluación ----------------------


def _espiar(elemento) -> collections.Counter:
    """Envuelve los ganchos de la instancia y cuenta ``(gancho, g)``."""
    cuenta = collections.Counter()
    for nombre in GANCHOS_DE_RESPUESTA + SONDAS:
        original = getattr(elemento, nombre)

        def envoltura(g, *args, _nombre=nombre, _original=original, **kwargs):
            cuenta[(_nombre, g)] += 1
            return _original(g, *args, **kwargs)
        setattr(elemento, nombre, envoltura)
    return cuenta


def respuestas_fuera_de_regla(elemento, u_e) -> list[str]:
    """Puntos que no reciben exactamente una respuesta en cada evaluación."""
    malas = []
    cuenta = _espiar(elemento)
    for evaluacion in ("compute_element_state", "linearized_response"):
        cuenta.clear()
        snap = elemento.state.snapshot_trial()
        try:
            getattr(elemento, evaluacion)(u_e)
        finally:
            elemento.state.restore_trial(snap)
        for g in range(elemento.state.num_ip):
            n = sum(cuenta[(h, g)] for h in GANCHOS_DE_RESPUESTA)
            if n != 1:
                malas.append(f"{type(elemento).__name__}.{evaluacion}: punto {g} recibe {n} "
                             f"respuestas")
        fuera = sorted({g for (_, g) in cuenta if not 0 <= g < elemento.state.num_ip})
        if fuera:
            malas.append(f"{type(elemento).__name__}.{evaluacion}: puntos inexistentes {fuera}")
    return malas


def _seccion_por_fibras():
    from solidum.sections.fiber import FiberSection, RectangularPatch
    acero = MaterialRegistry.get("Elastoplastic1D")(E=2.0e11, sigma_y=2.0e8, H=1.0e9)
    return FiberSection(patches=[RectangularPatch(acero, y=(-0.05, 0.05), z=(-0.05, 0.05),
                                                  ny=4, nz=2)], GJ=1.0e5)


def _casos_del_arnes():
    """Todo elemento del arnés con desplazamientos, y los marcos también con
    sección por fibras (``section_response``)."""
    casos = []
    for nombre in sorted(FABRICAS):
        clase = ElementRegistry.get(nombre)
        if point_quantity(clase).kind == FLUX:
            continue
        casos.append((nombre, "fabrica"))
        if "section" in clase.REFERENCE_KWARGS:
            casos.append((nombre, "fibras"))
    return casos


def _construir_caso(nombre, variante):
    clase = ElementRegistry.get(nombre)
    plantilla = FABRICAS[nombre][0](clase)
    if variante == "fabrica":
        return plantilla
    nodos = [Node(n.id, list(n.coordinates)) for n in plantilla.nodes]
    return clase(1, nodos, section=_seccion_por_fibras(), n_ip=3)


@pytest.mark.parametrize("nombre,variante", _casos_del_arnes())
def test_cada_punto_recibe_una_respuesta_por_evaluacion(nombre, variante):
    el = _construir_caso(nombre, variante)
    n = len(el.nodes) * len(el.DOF_NAMES)
    u_e = 1.0e-4 * np.random.default_rng(7).standard_normal(n)
    assert not respuestas_fuera_de_regla(el, u_e)


def test_el_espia_detecta_un_acceso_directo_y_una_segunda_respuesta():
    """El espía actúa: un elemento que llama a la ley con un alias (no lo ve la
    prueba sintáctica) y uno que pide dos respuestas por punto."""
    from solidum.elements.solid_2d import compute_integrands, compute_kinematics_tri3

    class ConAlias(ElementRegistry.get("Tri3")):
        def compute_element_state(self, u_e):
            B, detJ = compute_kinematics_tri3(self.get_coordinate_matrix(ndim=2))
            ley = self.material.compute_state
            sigma, C, q = ley(B @ u_e, self.state.vars[0])
            self.state.vars_trial[0], self.state.stresses_trial[0] = q, sigma
            return compute_integrands(B, C, sigma, detJ, 0.5, self.thickness)

    class DosVeces(ElementRegistry.get("Tri3")):
        def compute_element_state(self, u_e):
            self.material_response(0, np.zeros(3))
            return super().compute_element_state(u_e)

    from test_element_contract_sweep import MAT_2D, TRI, nodos
    u = 1.0e-4 * np.arange(6.0)
    for cls, esperado in ((ConAlias, "recibe 0"), (DosVeces, "recibe 2")):
        el = cls(1, nodos(TRI), MAT_2D, thickness=0.01)
        malas = respuestas_fuera_de_regla(el, u)
        assert malas and all(esperado in m for m in malas), malas


# --- 2. Prueba sintáctica ----------------------------------------------------


def _es_propio(receptor: ast.AST) -> bool:
    """``self`` o ``super()``: el propio elemento."""
    if isinstance(receptor, ast.Name):
        return receptor.id == "self"
    return (isinstance(receptor, ast.Call) and isinstance(receptor.func, ast.Name)
            and receptor.func.id == "super")


def _es_respuesta(nombre: str) -> bool:
    return nombre in RESPUESTAS or nombre.startswith("response_")


def _nombra_respuesta(arg: ast.AST, receptor: ast.AST) -> bool:
    """El segundo argumento de ``getattr`` nombra una respuesta de ley."""
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return _es_respuesta(arg.value) or (arg.value == "stored_energy"
                                           and not _es_propio(receptor))
    if isinstance(arg, ast.JoinedStr):
        partes = [v.value for v in arg.values
                  if isinstance(v, ast.Constant) and isinstance(v.value, str)]
        return any(_es_respuesta(p) or p.startswith("response") for p in partes)
    if isinstance(arg, ast.Attribute):
        return arg.attr == "SECTION_RESPONSE"
    if isinstance(arg, ast.Name):
        return arg.id == "SECTION_RESPONSE"
    return False


def accesos_directos(arbol: ast.AST, origen: str) -> list[str]:
    """Accesos a la respuesta de un material, una sección o una ley de interfaz
    que no pasan por los ganchos de ``Element``, como ``origen:línea``: toda
    referencia al atributo (llamada, alias, ``functools.partial``) y ``getattr``
    con su nombre."""
    malos = []
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Attribute) and isinstance(nodo.ctx, ast.Load):
            if _es_respuesta(nodo.attr):
                malos.append(f"{origen}:{nodo.lineno} usa {nodo.attr}")
            elif nodo.attr == "stored_energy" and not _es_propio(nodo.value):
                malos.append(f"{origen}:{nodo.lineno} usa stored_energy de otro objeto")
        elif (isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name)
              and nodo.func.id == "getattr" and len(nodo.args) >= 2
              and _nombra_respuesta(nodo.args[1], nodo.args[0])):
            malos.append(f"{origen}:{nodo.lineno} toma una respuesta con getattr")
    return malos


def _archivos_de_elementos_fuera_de_elements() -> list[Path]:
    """Archivos completos que definen una clase del MRO de una subclase de
    ``Element`` del paquete sin ``OWN_STATE``, fuera de ``solidum/elements/``
    (allí se leen todos)."""
    archivos = set()
    for elemento in _elementos_del_paquete():
        if elemento.OWN_STATE:
            continue
        for k in elemento.__mro__:
            if k is Element or not k.__module__.startswith("solidum."):
                continue
            archivo = Path(inspect.getsourcefile(k)).resolve()
            if ELEMENTOS not in archivo.parents:
                archivos.add(archivo)
    return sorted(archivos)


def _revisar(archivos) -> list[str]:
    malos = []
    for archivo in archivos:
        arbol = ast.parse(archivo.read_text(encoding="utf-8"))
        malos += accesos_directos(arbol, str(archivo.relative_to(PAQUETE)))
    return malos


def test_ningun_archivo_de_solidum_elements_accede_directamente_al_material():
    malos = _revisar(sorted(ELEMENTOS.rglob("*.py")))
    assert not malos, ("Accesos al material fuera de los ganchos de Element (ADR 0048 "
                       "punto 4):\n  " + "\n  ".join(malos))


def test_ningun_archivo_de_elementos_fuera_de_elements_accede_directamente_al_material():
    archivos = _archivos_de_elementos_fuera_de_elements()
    # No vacuidad: la adherencia barra–sólido vive en solidum/bc y no está en el registro.
    assert any(a.name == "bond_interface.py" for a in archivos)
    malos = _revisar(archivos)
    assert not malos, ("Accesos al material fuera de los ganchos de Element (ADR 0048 "
                       "punto 4):\n  " + "\n  ".join(malos))


@pytest.mark.parametrize("codigo", [
    "sigma, D, q = self.material.compute_state(eps, self.state.vars[g])",
    "t, T, q = self.material.compute_traction(jump, self.state.vars[g])",
    "s, k, q = self.section.response_2d(e, self.state.vars[g])",
    "psi = self.material.stored_energy(jump, self.state.vars[g])",
    "r = getattr(self.section, self.SECTION_RESPONSE)",
    "r = getattr(self.material, 'compute_state')",
    "ley = self.material.compute_state",
    "f = functools.partial(self.material.compute_state)",
    "r = self.section.response_3d",
    "r = getattr(self.section, f'response_{d}d')",
])
def test_la_prueba_sintactica_detecta_cada_acceso_directo(codigo):
    """La prueba actúa: cada forma de saltarse los ganchos se detecta."""
    assert accesos_directos(ast.parse(codigo), "x")


@pytest.mark.parametrize("codigo", [
    "sigma, D, q = self.material_response(g, eps)",
    "s, k, q = self.section_response(g, e)",
    "e = self.stored_energy(U, trial)",
    "e = super().stored_energy(U, trial)",
    "f = getattr(self, 'point_output', None)",
    "def compute_state(self, strain, state_vars=None): pass",
])
def test_la_prueba_sintactica_admite_los_ganchos(codigo):
    assert not accesos_directos(ast.parse(codigo), "x")


# --- Los ganchos sin linealización instalada: la ley real -------------------


def _construir(nombre, material=None):
    clase = ElementRegistry.get(nombre)
    fabrica, _ = FABRICAS[nombre]
    if material is None:
        return fabrica(clase)

    class Envoltorio:
        def __call__(self, eid, nodes, _material, **kw):
            return clase(eid, nodes, material, **kw)
    return fabrica(Envoltorio())


def _iguales(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_iguales(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_iguales(x, y) for x, y in zip(a, b))
    return np.array_equal(np.asarray(a), np.asarray(b))


def test_los_ganchos_de_material_dan_la_ley_con_el_estado_confirmado_del_punto():
    """Sin linealización, ``material_response`` y ``material_probe`` son
    ``compute_state(ε, state.vars[g])`` con el estado del punto ``g``, no el de
    prueba ni el de otro punto."""
    mat = MaterialRegistry.get("VonMises2D")(E=2.0e11, nu=0.3, sigma_y=2.0e8, H=1.0e9)
    el = _construir("Quad4", mat)
    rng = np.random.default_rng(3)
    el.compute_element_state(4.0e-3 * rng.standard_normal(8))
    el.commit_state()
    el.compute_element_state(6.0e-3 * rng.standard_normal(8))   # prueba ≠ confirmado
    assert not _iguales(el.state.vars, el.state.vars_trial)
    eps = 1.0e-3 * np.array([1.0, -0.5, 0.3])
    for g in range(el.state.num_ip):
        esperado = mat.compute_state(eps, copy.deepcopy(el.state.vars[g]))
        assert _iguales(el.material_response(g, eps), esperado)
        assert _iguales(el.material_probe(g, eps), esperado)


def test_los_ganchos_de_interfaz_dan_la_ley_y_su_energia_con_el_estado_pedido():
    el = _construir("Interface2D4")
    u = 1.0e-5 * np.array([0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 0.2, 0.8])
    el.compute_element_state(u)
    el.commit_state()
    el.compute_element_state(2.0 * u)
    jump = np.array([2.0e-6, 1.0e-6])
    for g in range(el.state.num_ip):
        assert _iguales(el.interface_response(g, jump),
                        MAT_INTERFAZ.compute_traction(jump, el.state.vars[g]))
        assert el.interface_energy(g, jump) == MAT_INTERFAZ.stored_energy(jump, el.state.vars[g])
        assert el.interface_energy(g, jump, trial=True) == MAT_INTERFAZ.stored_energy(
            jump, el.state.vars_trial[g])


def test_los_ganchos_de_seccion_dan_la_respuesta_que_nombra_el_elemento():
    seccion = _seccion_por_fibras()
    plantilla = _construir("Frame2DEuler")
    el = ElementRegistry.get("Frame2DEuler")(1, plantilla.nodes, section=seccion, n_ip=3)
    el.compute_element_state(np.array([0.0, 0.0, 0.0, 3.0e-3, 1.0e-3, 2.0e-2]))
    el.commit_state()
    e = np.array([1.0e-3, 2.0e-2])
    for g in range(el.state.num_ip):
        esperado = seccion.response_2d(e, el.state.vars[g])
        assert _iguales(el.section_response(g, e), esperado)
        assert _iguales(el.section_probe(g, e), esperado)


def test_section_response_sin_seccion_es_error_claro():
    el = _construir("Quad4")
    with pytest.raises(TypeError, match="no tiene sección"):
        el.section_response(0, np.zeros(2))


# --- 3. Métodos plantilla ---------------------------------------------------


def test_ninguna_subclase_cargada_redefine_un_metodo_plantilla():
    """Por resolución, sobre toda subclase de ``Element`` del paquete: cubre un
    mixin, un ``__init_subclass__`` intermedio sin ``super()`` y un parche al
    importar."""
    malas = [f"{k.__qualname__}.{n}" for k in _elementos_del_paquete() for n in _FINAL_METHODS
             if getattr(k, n) is not getattr(Element, n)]
    assert not malas, malas


@pytest.mark.parametrize("metodo", sorted(_FINAL_METHODS))
def test_el_guardian_rechaza_redefinir_un_metodo_plantilla(metodo):
    with pytest.raises(TypeError, match=metodo):
        type("Rebelde", (ElementRegistry.get("Tri3"),), {metodo: lambda self, *a: None})


def test_el_guardian_ve_la_redefinicion_en_un_mixin():
    class Mixin:
        def linearized_response(self, u_e):
            return None

    with pytest.raises(TypeError, match="linearized_response"):
        class ConMixin(Mixin, ElementRegistry.get("Tri3")):   # noqa: F841
            pass


def test_linearized_response_es_la_linealizacion_del_elemento():
    """Hoy, la linealización en ``u = 0``: idéntica a ``compute_linearized_state``
    en un corrotacional (donde difiere de ``compute_element_state``)."""
    a, b = _construir("Truss2DCorot"), _construir("Truss2DCorot")
    u = np.array([0.0, 0.0, -0.2, 0.3])
    assert _iguales(a.linearized_response(u), b.compute_linearized_state(u))
    assert not _iguales(a.linearized_response(u), b.compute_element_state(u))


# --- Elementos con estado propio --------------------------------------------


def redefine_estado(cls) -> list[str]:
    """Ganchos de estado que la clase redefine respecto de ``Element``."""
    return [m for m in GANCHOS_DE_ESTADO if getattr(cls, m) is not getattr(Element, m)]


def tiene_ley_mecanica(cls) -> bool:
    """La clase refiere un material, una sección o una ley de interfaz (no sólo
    un material térmico, que no tiene ``ElementState`` ni ganchos)."""
    return any(r in REGISTROS_MECANICOS for r in cls.REFERENCE_KWARGS.values())


def clases_sin_declarar_estado_propio(clases) -> list[str]:
    """Clases con ley mecánica que redefinen un gancho de estado y no declaran
    ``OWN_STATE``."""
    return [f"{cls.__name__} redefine {', '.join(redefine_estado(cls))}"
            for cls in clases
            if tiene_ley_mecanica(cls) and redefine_estado(cls) and not cls.OWN_STATE]


def test_todo_elemento_con_estado_propio_lo_declara():
    clases = _elementos_del_paquete()
    malas = clases_sin_declarar_estado_propio(clases)
    assert not malas, ("Declare OWN_STATE = True en el cuerpo de la clase (ADR 0048 "
                       "punto 4):\n  " + "\n  ".join(malas))
    # No vacuidad: el barrido ve a la adherencia (fuera del registro) y a los
    # térmicos los excluye por no tener ley mecánica.
    nombres = {k.__name__ for k in clases}
    assert "BondSlipInterface" in nombres
    assert not tiene_ley_mecanica(ElementRegistry.get("Quad4Thermal"))


def test_el_barrido_de_estado_propio_detecta_una_clase_sin_declarar():
    class ConEstado(ElementRegistry.get("Tri3")):
        def commit_state(self):
            super().commit_state()

    class Declarada(ConEstado):
        OWN_STATE = True

    assert clases_sin_declarar_estado_propio([ConEstado]) == ["ConEstado redefine commit_state"]
    assert clases_sin_declarar_estado_propio([Declarada]) == []
