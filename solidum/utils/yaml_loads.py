"""Cargas distribuidas del YAML: tracción, presión, fuente y flujo (ADR 0023).

Resuelve, una vez construida la malla, las entradas del YAML en cargas de
elemento listas para ensamblar, y acumula todos los errores para mostrarlos
juntos:

- de contorno, sobre un borde (2D) o una cara (3D): la tracción mecánica
  ``t`` o la presión ``p`` (``t = −p·n``, ``p > 0`` comprime) y el flujo
  térmico ``q`` (``q > 0`` saliente). Se declaran por elemento
  (``{element, edge | face, ...}``) o por grupo físico de una malla gmsh, cuyas
  celdas de contorno son los bordes exactos que se cargan;
- de volumen: la fuente térmica ``Q`` sobre todos los elementos o una lista.

Los valores son números o expresiones (:mod:`solidum.utils.expressions`) de
``x``, ``y``, ``z`` y, en las de contorno, de la normal exterior ``nx``,
``ny``, ``nz``. La presión sobre las caras de los sólidos de desplazamientos
grandes (TL) es **seguidora** por omisión (actúa sobre la cara deformada;
ADR 0047): su expresión es de la posición de referencia ``x``, ``y``, ``z``,
sin la normal.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from solidum.core.dof_names import element_dimension
from solidum.core.errors import try_build
from solidum.utils.expressions import ExpressionError, load_field
from solidum.utils.element_selection import element_ids
from solidum.utils.node_selection import missing_group_problem


class BoundaryLoad(NamedTuple):
    """Carga sobre la entidad ``index`` (borde o cara, ``kind``) de
    ``element``. Muerta (``follower`` falso): se aplica con
    ``getattr(element, method)(index, value)``, con ``value`` la tracción
    ``t(x, n)``. Presión seguidora (ADR 0047): ``value`` es la presión
    ``p(X)`` de la posición de referencia (o constante), que reúne
    ``build_follower_load``."""
    element: object
    method: str
    index: int
    value: object
    kind: str = ""
    follower: bool = False


# Por familia: métodos del elemento por tipo de entidad, claves del valor y
# nombre de la carga en los mensajes.
_FAMILIES = {
    "mechanical": dict(methods={"edge": "compute_edge_traction", "face": "compute_face_traction"},
                       keys=("t", "pressure"), what="tracciones"),
    "thermal": dict(methods={"edge": "compute_edge_flux", "face": "compute_face_flux"},
                    keys=("q", "value"), what="flujos de frontera"),
}
_ENTITIES = {"edge": "EDGE_NODES", "face": "FACE_NODES"}
#: Claves de opción (no de valor) por familia: ``follower`` elige entre la
#: presión seguidora y la muerta (Reglas §5, decisión del usuario del
#: 2026-11-29).
_OPTION_KEYS = {"mechanical": frozenset({"follower"}), "thermal": frozenset()}


def _follower_value(spec: dict, context: str):
    """Presión seguidora de ``spec``: constante o campo ``p(X)`` de la
    posición de referencia (Q1 del ADR 0047). La normal no se admite: cambia
    al deformarse la cara, y no está definido si sería la inicial o la actual
    (texto E1)."""
    try:
        return load_field(spec["pressure"], 1, normal=False, context=context)
    except ExpressionError as exc:
        without_normal = str(exc)
    try:
        load_field(spec["pressure"], 1, normal=True, context=context)
    except ExpressionError:
        # Tampoco con la normal: el error de la expresión, con los nombres
        # que admite la presión seguidora.
        raise ExpressionError(without_normal) from None
    raise ExpressionError(
        f"{context}: la presión seguidora no admite 'nx', 'ny' ni 'nz' en su expresión: la "
        "normal cambia al deformarse la cara, y no está definido si se refiere a la inicial "
        "o a la actual. Use una expresión de 'x', 'y', 'z' (posición inicial) o declare "
        "follower: false para una presión muerta.")


def _value(spec: dict, family: str, element, context: str):
    """Campo de la carga de contorno muerta de ``spec`` para ``element``."""
    if family == "thermal":
        q = spec["q"] if "q" in spec else spec["value"]
        return load_field(q, 1, normal=True, context=context)
    if "t" in spec:
        return load_field(spec["t"], element_dimension(element), normal=True, context=context)
    p = load_field(spec["pressure"], 1, normal=True, context=context)
    if callable(p):
        return lambda x, n: -p(x, n) * np.asarray(n, dtype=np.float64)
    return lambda x, n: -p * np.asarray(n, dtype=np.float64)


def _value_keys_ok(spec: dict, family: str, context: str, errors: list) -> bool:
    keys = _FAMILIES[family]["keys"]
    present = [k for k in keys if k in spec]
    if family == "mechanical" and len(present) != 1:
        errors.append(f"{context}: declare exactamente uno de 't' (tracción en ejes globales) "
                      "o 'pressure' (presión normal, positiva si comprime).")
        return False
    if "follower" in spec:
        if "pressure" not in spec:
            errors.append(f"{context}: 'follower' sólo se admite con 'pressure'; una tracción "
                          "'t' tiene dirección fija.")
            return False
        if not isinstance(spec["follower"], bool):
            errors.append(f"{context}.follower: se esperaba true o false.")
            return False
    if family == "thermal" and not present:
        errors.append(f"{context}: falta el flujo 'q'.")
        return False
    return True


def _pressure_follows(spec: dict, elements, context: str, errors: list, group=None):
    """¿Sigue a la cara deformada la presión de ``spec`` sobre ``elements``
    (los de una entrada, o los de las caras de un grupo)? Única regla del
    YAML (ADR 0047, punto 10; quién la admite lo decide
    ``supports_follower_pressure``, P12): sobre los sólidos de
    desplazamientos grandes (TL) es seguidora por omisión (Reglas §5) y
    ``follower: false`` da la muerta; en cinemática lineal es siempre muerta,
    y ``follower: true`` es error. Un elemento de desplazamientos grandes que
    no ofrece la presión seguidora (uno N+1 sin datos de cara) es error salvo
    ``follower: false``, nunca una presión muerta sin aviso (revisión del diff
    del paso 2b, H2). Sin ``follower``, un grupo con caras TL y de cinemática
    lineal es error (texto E2): una sola declaración no puede ser seguidora en
    unas y muerta en otras sin que se note.

    Devuelve ``True`` (seguidora), ``False`` (muerta o sin presión) o
    ``None`` (error, añadido a ``errors``)."""
    if "pressure" not in spec:
        return False
    from solidum.math.follower_pressure import supports_follower_pressure
    follower = spec.get("follower")
    if follower is False:
        return False
    admits = [supports_follower_pressure(el) for el in elements]
    for el, ok in zip(elements, admits):
        if not ok and getattr(el, "GEOMETRICALLY_NONLINEAR", False):
            errors.append(f"{context}: la presión sobre el elemento {el.id} "
                          f"({type(el).__name__}), de desplazamientos grandes, es seguidora por "
                          "omisión (actúa sobre la cara deformada), y este elemento no ofrece la "
                          "presión seguidora. Declare follower: false para una presión muerta "
                          "(sobre la cara sin deformar, con su normal inicial) o una tracción "
                          "'t' de dirección fija.")
            return None
    if follower is True:
        for el, ok in zip(elements, admits):
            if not ok:
                errors.append(f"{context}: follower: true sobre el elemento {el.id} "
                              f"({type(el).__name__}), de cinemática lineal: la presión que "
                              "sigue a la cara deformada sólo existe en los elementos de "
                              "desplazamientos grandes (los TL). En cinemática lineal la "
                              "presión es siempre muerta; quite 'follower'.")
                return None
        return True
    if all(admits):
        return bool(admits)
    if not any(admits):
        return False
    errors.append(f"{context}: el grupo {group!r} tiene caras de elementos de desplazamientos "
                  "grandes (TL), donde la presión sigue a la cara deformada, y de cinemática "
                  "lineal, donde no la sigue. Declare follower: false (presión muerta en todo el "
                  "grupo) o separe el grupo.")
    return None


def _entity_index(domain, family: str) -> dict:
    """``frozenset(ids de nodo)`` → [(elemento, tipo, índice local)] de los
    bordes y caras de los elementos que admiten la carga de ``family``."""
    methods = _FAMILIES[family]["methods"]
    index: dict = {}
    for el in domain.elements.values():
        for kind, attr in _ENTITIES.items():
            if not hasattr(el, methods[kind]):
                continue
            for k, local in enumerate(getattr(el, attr, None) or ()):
                key = frozenset(el.nodes[j].id for j in local)
                index.setdefault(key, []).append((el, kind, k))
    return index


def _group_entities(domain, group, family: str, context: str, errors: list) -> list:
    """Bordes o caras de contorno que forman el grupo físico ``group``: las
    celdas del grupo que coinciden, por sus nodos, con la entidad de un único
    elemento."""
    cells = getattr(domain, "physical_group_cells", None) or {}
    if group not in cells:
        errors.append(missing_group_problem(context, group, cells))
        return []
    index = _entity_index(domain, family)
    found, missing, interior = [], 0, 0
    for cell in cells[group]:
        hits = index.get(frozenset(cell), [])
        if len(hits) == 1:
            found.append(hits[0])
        elif hits:
            interior += 1
        else:
            missing += 1
    if interior:
        errors.append(f"{context}: {interior} celda(s) del grupo {group!r} son bordes o caras "
                      "compartidos por dos elementos, no del contorno.")
    if missing:
        errors.append(f"{context}: {missing} celda(s) del grupo {group!r} no son un borde ni una "
                      f"cara de un elemento que admita {_FAMILIES[family]['what']} (¿es un grupo "
                      "de superficie o de volumen?).")
    return found


def _group_specs(raw, context: str, errors: list) -> list:
    """Forma dict ``{grupo: {...}}`` o lista ``[{group_name: ..., ...}]``."""
    if not raw:
        return []
    if isinstance(raw, dict):
        out = []
        for name, spec in raw.items():
            if not isinstance(spec, dict):
                errors.append(f"{context}[{name!r}]: se esperaba un diccionario con el valor de "
                              "la carga.")
                continue
            out.append({"group_name": name, **spec})
        return out
    if isinstance(raw, list) and all(isinstance(s, dict) for s in raw):
        return raw
    errors.append(f"{context}: se esperaba un diccionario {{grupo: carga}} o una lista de "
                  "diccionarios con 'group_name'.")
    return []


def resolve_boundary_loads(domain, entries, by_group, family: str, names: tuple) -> tuple:
    """Cargas de contorno de ``family`` ("mechanical" o "thermal") a partir de
    las entradas por elemento (``names[0]``) y por grupo (``names[1]``).
    Devuelve ``(cargas, errores)``."""
    errors: list = []
    loads: list = []
    fam = _FAMILIES[family]
    value_keys = set(fam["keys"])
    if entries and not isinstance(entries, list):
        entries = [entries] if isinstance(entries, dict) else None
        if entries is None:
            return [], [f"{names[0]}: se esperaba una lista de entradas."]
    for i, spec in enumerate(entries or []):
        ctx = f"{names[0]}[{i}]"
        if not isinstance(spec, dict):
            errors.append(f"{ctx}: cada entrada debe ser un diccionario.")
            continue
        unknown = set(spec) - {"element", "edge", "face"} - value_keys - _OPTION_KEYS[family]
        if unknown:
            errors.append(f"{ctx}: claves no admitidas {sorted(unknown)}; se admiten 'element', "
                          f"'edge' o 'face' y {sorted(value_keys | _OPTION_KEYS[family])}.")
            continue
        ids, problems = element_ids(spec.get("element"), f"{ctx}.element", many=False)
        if problems:
            errors += problems
            continue
        el = domain.elements.get(ids[0])
        if el is None:
            errors.append(f"{ctx}: elemento {spec.get('element')!r} inexistente.")
            continue
        kinds = [k for k in ("edge", "face") if k in spec]
        if len(kinds) != 1:
            errors.append(f"{ctx}: declare 'edge' (elementos 2D) o 'face' (elementos 3D).")
            continue
        kind = kinds[0]
        method = fam["methods"][kind]
        if not hasattr(el, method):
            errors.append(f"{ctx}: el elemento {el.id} ({type(el).__name__}) no admite "
                          f"{fam['what']} por '{kind}'.")
            continue
        n_ent = len(getattr(el, _ENTITIES[kind], None) or ())
        k = spec[kind]
        if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < n_ent:
            errors.append(f"{ctx}: {kind}={k!r} fuera de rango para {type(el).__name__} "
                          f"(0..{n_ent - 1}).")
            continue
        if not _value_keys_ok(spec, family, ctx, errors):
            continue
        follows = _pressure_follows(spec, [el], ctx, errors)
        if follows is None:
            continue
        try:
            value = _follower_value(spec, ctx) if follows else _value(spec, family, el, ctx)
            loads.append(BoundaryLoad(el, method, k, value, kind, follows))
        except ExpressionError as exc:
            errors.append(str(exc))
            continue
        errors += degenerate_entities([(el, kind, k)], family, ctx)
    for spec in _group_specs(by_group, names[1], errors):
        group = spec.get("group_name")
        ctx = f"{names[1]}[{group!r}]"
        unknown = set(spec) - {"group_name"} - value_keys - _OPTION_KEYS[family]
        if unknown:
            errors.append(f"{ctx}: claves no admitidas {sorted(unknown)}; se admiten "
                          f"{sorted(value_keys | _OPTION_KEYS[family])}.")
            continue
        if not _value_keys_ok(spec, family, ctx, errors):
            continue
        entities = _group_entities(domain, group, family, ctx, errors)
        # Una sola vez por grupo: la regla mira todas sus caras.
        follows = _pressure_follows(spec, [el for el, _, _ in entities], ctx, errors, group)
        if follows is None:
            continue
        try:
            if follows:
                p = _follower_value(spec, ctx)
            for el, kind, k in entities:
                value = p if follows else _value(spec, family, el, ctx)
                loads.append(BoundaryLoad(el, fam["methods"][kind], k, value, kind, follows))
        except ExpressionError as exc:
            errors.append(str(exc))
            continue
        errors += degenerate_entities(entities, family, ctx)
    return loads, errors


def degenerate_entities(entities, family: str, context: str) -> list:
    """Bordes o caras cargados que están degenerados (nodos coincidentes o
    alineados), al leer (ADR 0049, paso 5): con la integración del cálculo
    (``compute_edge_traction``, ``compute_face_flux``…) y una carga nula, así
    que lo que la lectura acepta el cálculo lo integra. La malla puede pasar
    la comprobación del Jacobiano en los puntos de integración del elemento y
    tener colapsado un borde. Un problema por entrada, con el primer borde o
    cara y cuántos más."""
    methods = _FAMILIES[family]["methods"]
    bad = []
    for el, kind, k in entities:
        # La carga nula con las componentes de la carga del elemento (las de
        # ``_value``), no las del tipo de entidad: un borde de un elemento 3D
        # recibe una tracción de 3 componentes.
        zero = 0.0 if family == "thermal" else np.zeros(element_dimension(el))
        _, problems = try_build(None, getattr(el, methods[kind]), k, zero)
        if problems:
            bad.append((el, kind, k, problems[0]))
    if not bad:
        return []
    el, kind, k, text = bad[0]
    what = "el borde" if kind == "edge" else "la cara"
    more = f" También en {len(bad) - 1} más." if len(bad) > 1 else ""
    return [f"{context}: {what} {k} del elemento {el.id}: {text}{more}"]


_LINE_LOAD_KEYS = frozenset({"elements", "q", "q_local", "projected"})
_LINE_SELECTORS = ("id", "ids", "group", "where")


def resolve_line_loads(domain, entries, name: str = "line_loads") -> tuple:
    """Cargas por unidad de longitud de barras y marcos (ADR 0044 §4):
    ``[{elements: selector, q | q_local: [...], projected?}]`` →
    ``[(elemento, q, local, projected)]`` con ``q`` constante o campo
    ``q(x)``. Devuelve ``(cargas, errores)``."""
    from solidum.utils.element_selection import select_by_cells, select_elements
    if not entries:
        return [], []
    if not isinstance(entries, list):
        return [], [f"{name}: se esperaba una lista de entradas "
                    "({elements: {...}, q: [...]} o q_local)."]
    loads: list = []
    errors: list = []
    for i, spec in enumerate(entries):
        ctx = f"{name}[{i}]"
        if not isinstance(spec, dict):
            errors.append(f"{ctx}: cada entrada debe ser un diccionario.")
            continue
        unknown = set(spec) - _LINE_LOAD_KEYS
        if unknown:
            errors.append(f"{ctx}: claves no admitidas {sorted(unknown)}; se admiten "
                          f"{sorted(_LINE_LOAD_KEYS)}.")
            continue
        sel = spec.get("elements")
        if (not isinstance(sel, dict) or set(sel) - set(_LINE_SELECTORS)
                or sum(k in sel for k in _LINE_SELECTORS) != 1):
            errors.append(f"{ctx}.elements: se esperaba un selector con una sola de las claves "
                          f"{list(_LINE_SELECTORS)} (obligatorio).")
            continue
        present = [k for k in ("q", "q_local") if k in spec]
        if len(present) != 1:
            errors.append(f"{ctx}: declare exactamente uno de 'q' (ejes globales) o 'q_local' "
                          "(ejes locales del elemento).")
            continue
        key = present[0]
        local = key == "q_local"
        projected = spec.get("projected", False)
        if not isinstance(projected, bool):
            errors.append(f"{ctx}.projected: se esperaba true o false.")
            continue
        if projected and local:
            errors.append(f"{ctx}: 'projected' sólo se admite con 'q' (ejes globales).")
            continue
        if "group" in sel:
            elements, problems = select_by_cells(domain, sel["group"],
                                                 lambda el: getattr(el, "LINE_LOADS", False),
                                                 f"{ctx}.elements")
        else:
            elements, problems = select_elements(domain, sel, f"{ctx}.elements")
        if problems:
            errors += problems
            continue
        bad = [el for el in elements if not getattr(el, "LINE_LOADS", False)]
        if bad:
            kinds = sorted({type(el).__name__ for el in bad})
            errors.append(f"{ctx}: los elementos {[el.id for el in bad][:10]} ({', '.join(kinds)}) "
                          "no admiten cargas de línea.")
            continue
        if local:
            bad = [el for el in elements if not el.LINE_LOAD_LOCAL_AXES]
            if bad:
                kinds = sorted({type(el).__name__ for el in bad})
                errors.append(f"{ctx}: los elementos {[el.id for el in bad][:10]} "
                              f"({', '.join(kinds)}) no admiten la carga en ejes locales: no "
                              "definen ejes transversales.")
                continue
        fields: dict = {}
        try:
            for el in elements:
                d = element_dimension(el)
                if d not in fields:
                    fields[d] = load_field(spec[key], d, normal=False, context=f"{ctx}.{key}")
                loads.append((el, fields[d], local, projected))
        except ExpressionError as exc:
            errors.append(str(exc))
    return loads, errors


def resolve_body_sources(domain, sources, label: str = "thermal_loads.body_source") -> tuple:
    """Fuentes térmicas ``[{Q | value, elements?}]`` → ``[(elementos, Q)]``,
    con ``Q`` constante o campo ``Q(x)``. ``label`` es su lugar en el archivo
    (el de una etapa lleva la etapa delante, como las demás cargas). Devuelve
    ``(fuentes, errores)``."""
    errors: list = []
    out: list = []
    if sources and not isinstance(sources, list):
        return [], [f"{label}: se esperaba una lista de fuentes {{Q, elements?}} "
                    f"(se recibió {sources!r})."]
    for i, src in enumerate(sources or []):
        ctx = f"{label}[{i}]"
        if not isinstance(src, dict):
            errors.append(f"{ctx}: cada fuente debe ser un diccionario.")
            continue
        unknown = set(src) - {"Q", "value", "elements"}
        if unknown:
            errors.append(f"{ctx}: claves no admitidas {sorted(unknown)}; se admiten 'Q' y "
                          "'elements'.")
            continue
        ids = src.get("elements")
        if ids is None:
            elements = list(domain.elements.values())
        else:
            ids, problems = element_ids(ids, f"{ctx}.elements", many=True)
            if problems:
                errors += problems
                continue
            missing = [e for e in ids if e not in domain.elements]
            if missing:
                errors.append(f"{ctx}: elementos inexistentes {missing}.")
                continue
            elements = [domain.elements[e] for e in ids]
        try:
            out.append((elements, load_field(src.get("Q", src.get("value", 0.0)), 1,
                                             normal=False, context=ctx)))
        except ExpressionError as exc:
            errors.append(str(exc))
    return out, errors
