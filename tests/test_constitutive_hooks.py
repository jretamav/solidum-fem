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


# --- 4. Plantillas de las salidas (paso B-0 del ADR 0048) -------------------
#
# ``internal_forces``, ``stored_energy``, ``nodal_forces`` y
# ``compute_internal_forces`` son métodos plantilla (están en
# ``_FINAL_METHODS``: el guardián y el barrido de arriba los cubren); el
# elemento implementa ``compute_element_forces``, ``compute_stored_energy``,
# ``compute_nodal_forces`` y ``compute_legacy_output``. El paso B elige ahí el
# camino de Taylor con una base capturada; sin base, nada cambia.

#: (plantilla, implementación del elemento, argumentos tras U).
PLANTILLAS_DE_SALIDA = (("internal_forces", "compute_element_forces", ()),
                        ("stored_energy", "compute_stored_energy", (False,)),
                        ("stored_energy", "compute_stored_energy", (True,)),
                        ("nodal_forces", "compute_nodal_forces", (False,)),
                        ("nodal_forces", "compute_nodal_forces", (True,)),
                        ("compute_internal_forces", "compute_legacy_output", ()))


def _resultado(fn, *args):
    try:
        return ("ok", fn(*args))
    except Exception as exc:  # noqa: BLE001 — el error es parte del resultado
        return ("error", type(exc).__name__, str(exc))


def _mismo(a, b):
    if a[0] != b[0]:
        return False
    if a[0] == "error":
        return a == b
    x, y = a[1], b[1]
    if x is None or y is None:
        return x is y
    if hasattr(x, "components"):
        return _iguales(x.components, y.components)
    return _iguales(x, y)


@pytest.mark.parametrize("nombre,variante", _casos_del_arnes())
def test_sin_base_cada_plantilla_de_salida_da_la_implementacion_del_elemento(nombre, variante):
    elemento = _construir_caso(nombre, variante)
    n = 0
    for nodo in elemento.nodes:
        for gdl in elemento.DOF_NAMES:
            nodo.dofs[gdl] = n
            n += 1
    rng = np.random.default_rng(11)
    escala = 1.0e-5 if nombre.startswith("Interface") else 2.0e-3
    U = escala * rng.standard_normal(n)
    elemento.compute_element_state(elemento.get_local_displacements(U))
    elemento.commit_state()
    # Estado de prueba distinto del confirmado, para que ``trial`` cuente
    # (revisión del diff de B-0, hallazgo 7).
    elemento.compute_element_state(elemento.get_local_displacements(
        U + escala * rng.standard_normal(n)))
    assert elemento.linearization is None
    f_eq = 1.0e3 * rng.standard_normal(n)
    for plantilla, implementacion, extra in PLANTILLAS_DE_SALIDA:
        if plantilla == "internal_forces":
            extra = (f_eq,)
        a = _resultado(getattr(elemento, plantilla), U, *extra)
        b = _resultado(getattr(elemento, implementacion), U, *extra)
        assert _mismo(a, b), f"{nombre}.{plantilla}"


def test_quien_da_su_energia_da_sus_fuerzas_nodales():
    """ADR 0043 §5: la salida sustituye ``½·u_e·f_e`` por la energía del
    elemento sólo con el ``f_e`` del mismo estado. Barrido sobre toda subclase
    cargada (módulos de usuario incluidos), con su detector."""
    from solidum.core.element import defines_nodal_forces

    def sin_pareja(clases):
        return [k.__qualname__ for k in clases
                if k.compute_stored_energy is not Element.compute_stored_energy
                and not defines_nodal_forces(object.__new__(k))]

    clases = _elementos_del_paquete()
    assert not sin_pareja(clases)
    assert any(k.compute_stored_energy is not Element.compute_stored_energy for k in clases)

    class SoloEnergia(ElementRegistry.get("Tri3")):
        def compute_stored_energy(self, U_global, trial=False):
            return 0.0
    assert sin_pareja([SoloEnergia]) == ["test_quien_da_su_energia_da_sus_fuerzas_nodales."
                                         "<locals>.SoloEnergia"]


def test_las_fuerzas_internas_de_un_elemento_tienen_su_conversion_y_su_giro_de_ejes():
    """Revisión del diff de B-0, hallazgo 8: quien implementa sus fuerzas
    internas (``compute_element_forces``) da también su conversión desde
    unas fuerzas nodales (``internal_forces_from_nodal``), que usan la
    perturbación y el camino de Taylor; y un elemento de cinemática no lineal,
    el giro de sus ejes (``internal_forces_axes_rate``). Sin ellas, la rama
    lineal perdería sus N/V/M sin aviso."""
    def faltan(clases):
        malas = []
        for k in clases:
            if k.compute_element_forces is Element.compute_element_forces:
                continue
            if k.internal_forces_from_nodal is Element.internal_forces_from_nodal:
                malas.append(f"{k.__qualname__}: internal_forces_from_nodal")
            if (k.GEOMETRICALLY_NONLINEAR
                    and k.internal_forces_axes_rate is Element.internal_forces_axes_rate):
                malas.append(f"{k.__qualname__}: internal_forces_axes_rate")
        return malas

    clases = _elementos_del_paquete()
    assert not faltan(clases)
    assert any(k.GEOMETRICALLY_NONLINEAR and k.compute_element_forces
               is not Element.compute_element_forces for k in clases)

    class SinConversion(ElementRegistry.get("Truss2DCorot")):
        internal_forces_from_nodal = Element.internal_forces_from_nodal
        internal_forces_axes_rate = Element.internal_forces_axes_rate
    assert len(faltan([SinConversion])) == 2


# Las plantillas son la única entrada a las salidas del elemento (revisión del
# diff de B-0, hallazgos 1 y 2): fuera de ``core/element.py`` nadie pide una
# implementación de otro objeto, y ningún elemento llama a una plantilla desde
# dentro (dos despachos anidados).

#: Implementaciones de las salidas (las pide sólo su plantilla).
IMPLEMENTACIONES_DE_SALIDA = frozenset({"compute_element_forces", "compute_stored_energy",
                                        "compute_nodal_forces", "compute_legacy_output"})
#: Plantillas de las salidas (no se llaman desde un elemento).
PLANTILLAS = frozenset({"internal_forces", "stored_energy", "nodal_forces",
                        "compute_internal_forces"})


def implementaciones_pedidas(arbol: ast.AST, origen: str) -> list[str]:
    """Referencias a una implementación de salida de un receptor que no es el
    propio elemento (``self``/``super()``), o tomadas con ``getattr``."""
    malas = []
    for nodo in ast.walk(arbol):
        if (isinstance(nodo, ast.Attribute) and isinstance(nodo.ctx, ast.Load)
                and nodo.attr in IMPLEMENTACIONES_DE_SALIDA and not _es_propio(nodo.value)):
            malas.append(f"{origen}:{nodo.lineno} pide {nodo.attr} de otro objeto")
        elif (isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name)
              and nodo.func.id == "getattr" and len(nodo.args) >= 2
              and isinstance(nodo.args[1], ast.Constant)
              and nodo.args[1].value in IMPLEMENTACIONES_DE_SALIDA):
            malas.append(f"{origen}:{nodo.lineno} toma {nodo.args[1].value} con getattr")
    return malas


def plantillas_desde_el_elemento(arbol: ast.AST, origen: str) -> list[str]:
    """Llamadas ``self.<plantilla>(…)`` o ``super().<plantilla>(…)`` dentro de
    un archivo de elementos."""
    return [f"{origen}:{nodo.lineno} llama a la plantilla {nodo.func.attr}"
            for nodo in ast.walk(arbol)
            if isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Attribute)
            and nodo.func.attr in PLANTILLAS and _es_propio(nodo.func.value)]


def _archivos_de_clases_de_elemento() -> set[Path]:
    """``solidum/elements/`` entero y los archivos de toda clase del MRO de una
    subclase de ``Element`` del paquete (``OWN_STATE`` incluido), salvo la
    propia clase base."""
    archivos = {a.resolve() for a in ELEMENTOS.rglob("*.py")}
    for elemento in _elementos_del_paquete():
        for k in elemento.__mro__:
            if k is not Element and k.__module__.startswith("solidum."):
                archivos.add(Path(inspect.getsourcefile(k)).resolve())
    return archivos


def test_nadie_pide_una_salida_del_elemento_sin_su_plantilla():
    base = (PAQUETE / "core" / "element.py").resolve()
    malas = []
    for archivo in sorted(PAQUETE.rglob("*.py")):
        archivo = archivo.resolve()
        if archivo != base:
            malas += implementaciones_pedidas(ast.parse(archivo.read_text(encoding="utf-8")),
                                              archivo.relative_to(PAQUETE).as_posix())
    assert not malas, ("Pida las salidas por internal_forces, stored_energy, nodal_forces o "
                       "compute_internal_forces (ADR 0048 punto 6):\n  " + "\n  ".join(malas))
    for archivo in sorted(_archivos_de_clases_de_elemento()):
        malas += plantillas_desde_el_elemento(ast.parse(archivo.read_text(encoding="utf-8")),
                                              archivo.relative_to(PAQUETE).as_posix())
    assert not malas, ("Dentro de un elemento, llame a la implementación (compute_*), no a la "
                       "plantilla:\n  " + "\n  ".join(malas))
    # No vacuidad: el detector ve una implementación pedida y el barrido
    # recorre los archivos de los elementos.
    assert implementaciones_pedidas(ast.parse("x = el.compute_stored_energy(U, t)"), "x")
    assert len(_archivos_de_clases_de_elemento()) > 20


@pytest.mark.parametrize("codigo", [
    "e = el.compute_stored_energy(U, trial)",
    "f = elem.compute_element_forces(U)",
    "g = getattr(el, 'compute_nodal_forces')",
    "h = otro.compute_legacy_output",
])
def test_la_prueba_de_plantillas_detecta_cada_implementacion_pedida(codigo):
    assert implementaciones_pedidas(ast.parse(codigo), "x")


@pytest.mark.parametrize("codigo", [
    "N = self.compute_internal_forces(U)['axial_force']",
    "f = self.nodal_forces(U, trial)",
    "e = super().stored_energy(U, trial)",
])
def test_la_prueba_de_plantillas_detecta_una_plantilla_llamada_desde_el_elemento(codigo):
    assert plantillas_desde_el_elemento(ast.parse(codigo), "x")


@pytest.mark.parametrize("codigo", [
    "N = self.compute_legacy_output(U)['axial_force']",
    "e = super().compute_stored_energy(U, trial)",
    "f = el.internal_forces(U, equivalent_load=f_eq)",
])
def test_la_prueba_de_plantillas_admite_las_entradas(codigo):
    arbol = ast.parse(codigo)
    assert not implementaciones_pedidas(arbol, "x")
    assert not plantillas_desde_el_elemento(arbol, "x")


# --- 5. Componente fuera del plano: acceso único (paso B-0 del ADR 0048) -----
#
# Toda lectura de ``σ_zz`` o ``ε_zz`` de la salida pasa por
# ``Element.point_out_of_plane_stress``/``point_out_of_plane_strain`` o por
# ``Family.points_out_of_plane_stress``/``points_out_of_plane_strain`` (su
# auxiliar único, ``Family._points_out_of_plane``; ADR 0046, paso 3): el paso
# B da ahí, con una base no virgen, la linealización de la fórmula del
# material en la base (revisión del plan del paso B, hallazgo 6). Prueba
# sintáctica sobre todo ``solidum/``, salvo los archivos de los materiales
# (que se llaman entre sí) y el cuerpo de los puntos de acceso.

FUERA_DEL_PLANO = frozenset({"out_of_plane_stress", "out_of_plane_strain",
                             "batch_out_of_plane_stress", "batch_out_of_plane_strain",
                             "out_of_plane_stress_tangent", "out_of_plane_strain_tangent",
                             "batch_out_of_plane_stress_tangent",
                             "batch_out_of_plane_strain_tangent"})
#: ``(archivo relativo a solidum/, función)`` que pueden llamar al material:
#: los accesos y, en el de un elemento con una base capturada, su
#: linealización en la vista (paso B del ADR 0048).
ACCESOS_FUERA_DEL_PLANO = {("core/element.py", "point_out_of_plane_stress"),
                           ("core/element.py", "point_out_of_plane_strain"),
                           ("math/batch/family.py", "_points_out_of_plane"),
                           ("core/linearization.py", "out_of_plane"),
                           ("core/linearization.py", "out_of_plane_linearization"),
                           ("core/linearization.py", "undeclared_out_of_plane_error")}


def _nombra_fuera_del_plano(texto: str) -> bool:
    """Una cadena del código que nombra el método del material (o empieza su
    nombre: f-string, concatenación): sin espacios, para no ver los textos."""
    return (not any(c.isspace() for c in texto)
            and (texto in FUERA_DEL_PLANO or texto.startswith(("out_of_plane_",
                                                               "batch_out_of_plane_"))))


def _docstrings(arbol: ast.AST) -> set[int]:
    """``id`` de las constantes que son docstrings."""
    ids = set()
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            cuerpo = nodo.body
            if (cuerpo and isinstance(cuerpo[0], ast.Expr)
                    and isinstance(cuerpo[0].value, ast.Constant)
                    and isinstance(cuerpo[0].value.value, str)):
                ids.add(id(cuerpo[0].value))
    return ids


def lecturas_fuera_del_plano(arbol: ast.AST, origen: str, permitidas=frozenset()) -> list[str]:
    """Referencias a ``out_of_plane_*`` fuera de las funciones ``permitidas``,
    como ``origen:línea``: el atributo leído y toda cadena del código que nombre
    el método (``getattr`` con el nombre, con una f-string o una concatenación,
    el nombre en una variable, ``methodcaller``, ``__dict__``…; revisión del
    diff de B-0, hallazgo 6). Los docstrings y los textos con espacios no
    cuentan."""
    excluidos = _docstrings(arbol)
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.FunctionDef, ast.AsyncFunctionDef)) and nodo.name in permitidas:
            excluidos.update(id(n) for n in ast.walk(nodo))
    malas = []
    for nodo in ast.walk(arbol):
        if id(nodo) in excluidos:
            continue
        if (isinstance(nodo, ast.Attribute) and isinstance(nodo.ctx, ast.Load)
                and nodo.attr in FUERA_DEL_PLANO):
            malas.append(f"{origen}:{nodo.lineno} usa {nodo.attr}")
        elif (isinstance(nodo, ast.Constant) and isinstance(nodo.value, str)
              and _nombra_fuera_del_plano(nodo.value)):
            malas.append(f"{origen}:{nodo.lineno} nombra {nodo.value!r}")
    return malas


def _archivos_de_materiales() -> set[Path]:
    """Archivos que definen una clase del MRO de un material cargado (los del
    paquete y los de los módulos de usuario)."""
    from solidum.core.material import Material
    _cargar_modulos_de_usuario()
    archivos = {PAQUETE / "core" / "material.py"}
    for material in _subclases(Material):
        for k in material.__mro__:
            if k.__module__.startswith("solidum."):
                archivos.add(Path(inspect.getsourcefile(k)).resolve())
    return archivos


def test_nadie_lee_la_componente_fuera_del_plano_sin_el_acceso_unico():
    materiales = _archivos_de_materiales()
    malas = []
    for archivo in sorted(PAQUETE.rglob("*.py")):
        archivo = archivo.resolve()
        if archivo in materiales:
            continue
        rel = archivo.relative_to(PAQUETE).as_posix()
        permitidas = {f for a, f in ACCESOS_FUERA_DEL_PLANO if a == rel}
        malas += lecturas_fuera_del_plano(ast.parse(archivo.read_text(encoding="utf-8")),
                                          rel, permitidas)
    assert not malas, ("Lea σ_zz/ε_zz por Element.point_out_of_plane_stress/strain o "
                       "Family.points_out_of_plane_stress/strain (ADR 0048 punto 4):\n  "
                       + "\n  ".join(malas))
    # No vacuidad: los accesos existen y llaman al material.
    for rel, funcion in ACCESOS_FUERA_DEL_PLANO:
        arbol = ast.parse((PAQUETE / rel).read_text(encoding="utf-8"))
        assert lecturas_fuera_del_plano(arbol, rel), rel


@pytest.mark.parametrize("codigo", [
    "s = el.material.out_of_plane_stress(sig, v)",
    "e = self.material.out_of_plane_strain(S[g], vars_[g])",
    "z = fam.material.batch_out_of_plane_stress(sig, S)",
    "f = el.material.out_of_plane_stress",
    "f = getattr(m, 'out_of_plane_stress')",
    "f = getattr(m, f'out_of_plane_{q}')",
    "f = getattr(m, 'out_of_plane_' + q)",
    "nombre = 'out_of_plane_strain'",
    "f = operator.methodcaller('out_of_plane_stress', s, v)",
    "f = type(m).__dict__['batch_out_of_plane_stress']",
    "f = inspect.getattr_static(m, 'out_of_plane_stress')",
])
def test_la_prueba_fuera_del_plano_detecta_cada_lectura_directa(codigo):
    assert lecturas_fuera_del_plano(ast.parse(codigo), "x")


@pytest.mark.parametrize("codigo", [
    "s = el.point_out_of_plane_stress(g, sig, trial)",
    "e = self.point_out_of_plane_strain(g, S[g])",
    "z = fam.points_out_of_plane_stress(sig, rows, trial)",
    "def f():\n    '''Lee ``out_of_plane_stress`` por el acceso.'''",
    "raise ValueError('el material no da out_of_plane_strain')",
])
def test_la_prueba_fuera_del_plano_admite_los_accesos(codigo):
    assert not lecturas_fuera_del_plano(ast.parse(codigo), "x")


def test_el_acceso_fuera_del_plano_da_la_formula_del_material_con_el_estado_pedido():
    """Por elemento y por familia: la fórmula del material con las variables
    confirmadas (o de prueba) del punto pedido, en deformación plana con
    plasticidad (``σ_zz`` depende de la deformación plástica)."""
    from solidum.core.domain import Domain
    from solidum.math.assembly import Assembler
    mat = MaterialRegistry.get("VonMises2D")(E=2.0e11, nu=0.3, sigma_y=2.0e8, H=1.0e9,
                                              hypothesis="plane_strain")
    el = _construir("Quad4", mat)
    rng = np.random.default_rng(5)
    el.compute_element_state(4.0e-3 * rng.standard_normal(8))
    el.commit_state()
    el.compute_element_state(6.0e-3 * rng.standard_normal(8))
    assert not _iguales(el.state.vars, el.state.vars_trial)
    sig = 1.0e8 * np.array([1.0, -0.5, 0.3])
    for g in range(el.state.num_ip):
        for trial, vars_ in ((False, el.state.vars), (True, el.state.vars_trial)):
            esperado = float(mat.out_of_plane_stress(sig, vars_[g]))
            assert el.point_out_of_plane_stress(g, sig, trial) == esperado
            assert el.point_out_of_plane_strain(g, sig, trial) == mat.out_of_plane_strain(
                sig, vars_[g])
    # Familia: los puntos pedidos, en el orden pedido, con sus filas de estado.
    dom = Domain()
    nodos = [dom.add_node(i + 1, c) for i, c in enumerate(
        ([0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]))]
    Quad4 = ElementRegistry.get("Quad4")
    dom.add_element(Quad4(1, [nodos[0], nodos[1], nodos[4], nodos[3]], mat))
    dom.add_element(Quad4(2, [nodos[1], nodos[2], nodos[5], nodos[4]], mat))
    for k in (0, 3):
        nodos[k].fix_dof("ux", 0.0)
        nodos[k].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom, batch=True)
    asm.assemble_non_linear_system(np.zeros(dom.total_dofs))
    (fam,) = asm.families
    P = fam.n_elements * fam.n_gp
    st = fam.state
    st.S_committed[:] = rng.standard_normal(st.S_committed.shape) * 1.0e-3
    st.S_trial[:] = rng.standard_normal(st.S_trial.shape) * 1.0e-3
    sigmas = 1.0e8 * rng.standard_normal((P, 3))
    filas = np.array([5, 0, 3], dtype=np.int64)
    for trial, S in ((False, st.S_committed), (True, st.S_trial)):
        np.testing.assert_array_equal(fam.points_out_of_plane_stress(sigmas[filas], filas, trial),
                                      mat.batch_out_of_plane_stress(sigmas[filas], S[filas]))
        np.testing.assert_array_equal(fam.points_out_of_plane_stress(sigmas, None, trial),
                                      mat.batch_out_of_plane_stress(sigmas, S))


def test_el_acceso_fuera_del_plano_de_la_deformacion_por_familia_usa_el_estado_pedido():
    """El gemelo de la prueba anterior para ``ε_zz`` (``points_out_of_plane_strain``,
    ADR 0046, paso 3; revisión del arquitecto del diff, hallazgo 8), en esfuerzo
    plano con plasticidad (``ε_zz`` lleva la deformación plástica): los puntos
    pedidos, en el orden pedido, con sus filas de estado confirmadas o de
    prueba, igual que la fórmula puntual del material."""
    from solidum.core.domain import Domain
    from solidum.math.assembly import Assembler
    from solidum.math.batch.schema import StateSchema
    mat = MaterialRegistry.get("VonMises2D")(E=2.0e11, nu=0.3, sigma_y=2.0e8, H=1.0e9,
                                              hypothesis="plane_stress")
    dom = Domain()
    nodos = [dom.add_node(i + 1, c) for i, c in enumerate(
        ([0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]))]
    Quad4 = ElementRegistry.get("Quad4")
    dom.add_element(Quad4(1, [nodos[0], nodos[1], nodos[4], nodos[3]], mat))
    dom.add_element(Quad4(2, [nodos[1], nodos[2], nodos[5], nodos[4]], mat))
    for k in (0, 3):
        nodos[k].fix_dof("ux", 0.0)
        nodos[k].fix_dof("uy", 0.0)
    dom.generate_equation_numbers()
    asm = Assembler(dom, batch=True)
    asm.assemble_non_linear_system(np.zeros(dom.total_dofs))
    (fam,) = asm.families
    rng = np.random.default_rng(6)
    P = fam.n_elements * fam.n_gp
    st = fam.state
    st.S_committed[:] = rng.standard_normal(st.S_committed.shape) * 1.0e-3
    st.S_trial[:] = rng.standard_normal(st.S_trial.shape) * 1.0e-3
    sigmas = 1.0e8 * rng.standard_normal((P, 3))
    filas = np.array([5, 0, 3], dtype=np.int64)
    schema = StateSchema(mat.STATE_SCHEMA)
    for trial, S in ((False, st.S_committed), (True, st.S_trial)):
        puntual = np.array([mat.out_of_plane_strain(sigmas[r], schema.unpack(S[r]))
                            for r in filas])
        assert np.abs(puntual).max() > 0
        np.testing.assert_allclose(fam.points_out_of_plane_strain(sigmas[filas], filas, trial),
                                   puntual, rtol=1e-15, atol=0.0)
        np.testing.assert_array_equal(fam.points_out_of_plane_strain(sigmas, None, trial),
                                      mat.batch_out_of_plane_strain(sigmas, S))


# ---------------------------------------------------------------------------
# Declaración de la linealización de la componente fuera del plano (ADR 0048
# punto 4; revisión del plan del paso B, hallazgo 6 y pregunta 4)
# ---------------------------------------------------------------------------
#
# Con una base capturada sobre una etapa no lineal, ``σ_zz`` (y ``ε_zz``) de la
# salida es la linealización de la fórmula del material en la base. Afín en
# ``σ`` (con las variables fijas), la fórmula aplicada al esfuerzo linealizado
# ya lo es; si no, hace falta su tangente. «Sin declaración = afín» no:
# depende de que unos estados aleatorios caigan en la rama no afín. Todo
# material que redefina la fórmula declara ``OUT_OF_PLANE_AFFINE = True`` o
# implementa la tangente; la afinidad declarada se comprueba numéricamente en
# ``tests/test_material_contract_sweep.py``.


def _materiales_sin_declaracion_fuera_del_plano(clases) -> list[str]:
    from solidum.core.linearization import out_of_plane_linearization
    from solidum.core.material import Material
    malas = []
    for cls in clases:
        if inspect.isabstract(cls):
            continue
        muestra = cls.__new__(cls)
        for cual in ("stress", "strain"):
            nombre = f"out_of_plane_{cual}"
            if getattr(cls, nombre) is getattr(Material, nombre):
                continue
            if out_of_plane_linearization(muestra, cual) is None:
                malas.append(f"{cls.__module__}.{cls.__qualname__}.{nombre}")
    return malas


def test_todo_material_que_redefine_la_componente_fuera_del_plano_declara_su_linealizacion():
    from solidum.core.material import Material
    _cargar_modulos_de_usuario()
    clases = sorted(set(_subclases(Material)), key=lambda k: (k.__module__, k.__qualname__))
    assert any(k.__name__ == "TensionCompressionDamage2D" for k in clases)
    malas = _materiales_sin_declaracion_fuera_del_plano(
        [k for k in clases if k.__module__.startswith("solidum.")])
    assert not malas, ("Declare OUT_OF_PLANE_AFFINE = True o implemente "
                       "out_of_plane_<stress|strain>_tangent (ADR 0048 punto 4):\n  "
                       + "\n  ".join(malas))


def test_el_barrido_de_la_declaracion_fuera_del_plano_discrimina():
    from solidum.core.material import Material
    from solidum.materials.elastic_2d import Elastic2D

    class SinDeclarar(Elastic2D):
        # Redefine las dos fórmulas sin declarar nada: la declaración de
        # Elastic2D, por encima, no cuenta para ellas.
        def out_of_plane_stress(self, sigma, state_vars=None):
            return super().out_of_plane_stress(sigma, state_vars)

        def out_of_plane_strain(self, sigma, state_vars=None):
            return super().out_of_plane_strain(sigma, state_vars)

    class ConTangente(SinDeclarar):
        def out_of_plane_stress_tangent(self, sigma, state_vars=None):
            return np.array([self.nu, self.nu, 0.0])

    class SoloEsfuerzo(Material):
        STRAIN_DIM = 3

        def compute_state(self, strain, state_vars=None):
            return np.zeros(3), np.eye(3), None

        def out_of_plane_stress(self, sigma, state_vars=None):
            return 0.0

    # Revisión del diff de B-i, hallazgo 2: una subclase que redefine la
    # fórmula no hereda la declaración afín de su padre.
    from solidum.materials.damage_2d import IsotropicDamage2D

    class DanoUnilateral(IsotropicDamage2D):
        def out_of_plane_stress(self, sigma, state_vars=None):
            return max(float(sigma[0]), 0.0)

    class ElasticoRaro(Elastic2D):
        def out_of_plane_strain(self, sigma, state_vars=None):
            return abs(float(sigma[0]))

    class DanoUnilateralDeclarado(DanoUnilateral):
        OUT_OF_PLANE_AFFINE = True        # por debajo de la fórmula: cuenta

    malas = _materiales_sin_declaracion_fuera_del_plano(
        [SinDeclarar, ConTangente, SoloEsfuerzo, DanoUnilateral, ElasticoRaro,
         DanoUnilateralDeclarado])
    assert any("SinDeclarar.out_of_plane_stress" in m for m in malas)
    assert any("SinDeclarar.out_of_plane_strain" in m for m in malas)
    # La tangente del esfuerzo no declara la de la deformación.
    assert any("ConTangente.out_of_plane_strain" in m for m in malas)
    assert not any("ConTangente.out_of_plane_stress" in m for m in malas)
    assert any("SoloEsfuerzo.out_of_plane_stress" in m for m in malas)
    assert any("DanoUnilateral.out_of_plane_stress" in m for m in malas)
    assert any("ElasticoRaro.out_of_plane_strain" in m for m in malas)
    # La declaración de Elastic2D sigue valiendo para la fórmula que hereda.
    assert not any("ElasticoRaro.out_of_plane_stress" in m for m in malas)
    assert not any("DanoUnilateralDeclarado" in m for m in malas)
