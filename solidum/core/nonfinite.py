"""Resultado y salida finitos (ADR 0049, punto 12; deuda 37 de ``docs/STATUS.md``).

Dos errores hermanos bajo :class:`NonFiniteError`: :class:`NonFiniteResultError`,
el del resultado (paso 6a-i, abajo), y :class:`NonFiniteOutputError`, el de lo
que se va a escribir (paso 6a-ii): un valor no finito **donde aplica**
(:func:`written_places`; lo que no aplica lo declara quien lo produce, nunca
``isfinite``) detiene el análisis y no se escribe nada de ese paso.

Un análisis cuyo resultado tiene un valor que no es un número finito (``inf``
o ``NaN``) y que no es una convención declarada se detiene con la marca de
análisis detenido (código 3 de ``python -m solidum``), con la magnitud, el
lugar y la causa probable: datos que llevan el cálculo fuera del rango de los
números de coma flotante. Antes terminaba como «completado» con reacciones o
frecuencias infinitas.

**Recorrido sin lista de campos** (revisión del plan del paso 6, Z5): baja por
las dataclasses del resultado, los mapas, las listas y tuplas, los arreglos
reales y complejos (también ``LoadVector``: sus valores; las cargas
equivalentes que lleva colgadas están también en el campo ``equivalent_loads``
del resultado) y los escalares. Los enteros, los booleanos, los textos,
``None`` y los ``Enum`` no llevan números de coma flotante. Cualquier otro
tipo declara sus atributos con números (``FINITE_FIELDS``, y los que omite a
propósito con su razón en ``FINITE_FIELDS_SKIPPED``; una prueba exige que entre
los dos nombren todos sus ``__slots__``) o lo declara opaco la clase que lo
contiene (``NONFINITE_OPAQUE``, con su razón); un tipo que no hace ninguna de
las dos cosas es un error de programación (clase C): una clase de resultado
N+1, o un campo N+1, no queda sin comprobar en silencio. Un objeto compartido
por dos campos se comprueba una vez. No hay protección contra ciclos: un campo
que apunta a otro resultado se declara opaco.

**Lo que declara cada clase de resultado** (atributos de clase, no campos):

- ``NONFINITE_CONVENTIONS``: ``{campo: predicado(resultado, valores)}``, la
  máscara de los valores no finitos que son una convención del resultado (el
  periodo infinito de un modo de cuerpo rígido). Acotada: dice dónde se admite,
  no sólo que el campo puede tenerlos. Sólo en campos que son un arreglo.
- ``NONFINITE_OPAQUE``: ``{campo: razón}``, lo que no se recorre.
- ``NONFINITE_AXES``: ``{campo: (eje, ...)}``, qué indexa cada eje de un
  arreglo, para decir el lugar: ``"dof"`` (nodo y grado de libertad),
  ``"time"`` (``t_history`` del resultado), ``"mode"``, ``"frequency"``
  (``omega``), ``"reaction"`` (``reaction_labels``) y ``"end"`` (los extremos
  i y j de las fuerzas de un elemento de línea). Vale también para los
  arreglos dentro de un mapa del campo. Una prueba comprueba la longitud de
  cada eje contra su fuente en los resultados de un análisis real.

**El mensaje** lista una línea por campo del resultado (cuántos valores de
cuántos y el primero, con la ruta interior si el campo es un mapa o una
lista); «el primero» lo es en el tiempo o en la frecuencia si el arreglo tiene
ese eje. ``exc.result`` es el resultado tal como salió del análisis.

**Costo**: una pasada rápida por columnas (los valores de un mismo campo de
todo un grupo de objetos se leen con una comprensión, no con una llamada por
objeto), con la suma como filtro (un valor no finito hace no finita la suma;
Z11) y los arreglos pequeños sumados juntos por tramos (memoria extra proporcional a la del resultado);
las convenciones se aplican en ella. Sólo si algo no es finito se recorre en
detalle, con las rutas y los lugares.
"""
from __future__ import annotations

import dataclasses
import enum
from collections.abc import Mapping

import numpy as np

from solidum.core.errors import AnalysisStoppedError

#: La causa probable y qué revisar (texto aprobado por el usuario el
#: 2026-12-25, tabla de textos del paso 6a-i del ADR 0049): probable, no
#: afirmada, porque un resultado no finito puede tener otra causa (la
#: resonancia exacta del armónico lo mostró, W1).
CAUSE = ("Causa probable: los datos del modelo llevan el cálculo fuera del rango de "
         "los números de coma flotante (unos 1,8e308). Revise las unidades y la "
         "magnitud de las cargas, los apoyos impuestos, las masas y los parámetros "
         "de los materiales.")

#: Cuántas magnitudes se listan; el resto se cuenta.
_MAX_LISTED = 8

#: Tipos que no llevan números de coma flotante.
_NO_FLOATS = (bool, int, str, bytes, type(None), enum.Enum, np.integer, np.bool_,
              np.str_, np.bytes_)
_SCALARS = (float, complex, np.floating, np.complexfloating)

#: Ejes que ordenan «el primero»: el primer instante o la primera frecuencia.
_ORDERING_AXES = ("time", "frequency")


class NonFiniteError(AnalysisStoppedError, RuntimeError):
    """Base de los análisis detenidos por valores que no son números finitos
    (ADR 0049, punto 12): en el resultado (:class:`NonFiniteResultError`) o
    en lo que se escribe (:class:`NonFiniteOutputError`). Hermanas, no una
    subclase de la otra: ``exc.result`` es el resultado sólo en la primera
    (revisión del plan del paso 6a-ii, Y10).

    ``places`` son las magnitudes afectadas, ``(campo, cuántos, de cuántos,
    primer lugar o None)``; ``where``, la etapa (``stages[1] ('carga')``) o
    ``None``."""

    def __init__(self, places, where: str | None = None):
        self.places = list(places)
        self.where = where
        super().__init__(self._text())

    def located(self, where: str) -> "NonFiniteError":
        """Antepone la etapa ``where``; devuelve ``self`` para relanzarlo."""
        if self.where is None:
            self.where = where
            self.args = (self._text(),)
        return self

    def _head(self) -> str:  # pragma: no cover - cada subclase la define
        raise NotImplementedError

    def _text(self) -> str:
        head = self._head()
        if self.where is not None:
            head = f"{self.where}: {head[0].lower()}{head[1:]}"
        lines = [head]
        for field, n, total, first in self.places[:_MAX_LISTED]:
            text = field if total <= 1 else f"{field}: {n} de {total} valores"
            if first is not None:
                text += (f", en {first}" if total <= 1 or n == 1
                         else f"; el primero, en {first}")
            lines.append(f"  - {text}.")
        if len(self.places) > _MAX_LISTED:
            lines.append(f"  - y {len(self.places) - _MAX_LISTED} magnitudes más.")
        lines.append(CAUSE)
        return "\n".join(lines)


class NonFiniteResultError(NonFiniteError):
    """El resultado de un análisis tiene valores que no son números finitos y
    que no son una convención declarada (ADR 0049, punto 12). ``result`` es el
    resultado tal como salió del análisis (sin copiar; ``None`` tras
    ``pickle``)."""

    def __init__(self, places, where: str | None = None, result=None):
        self.result = result
        super().__init__(places, where)

    def __reduce__(self):
        # Los argumentos del constructor, no el texto (revisión del diff del
        # paso 6a-i, W10); el resultado no viaja.
        return (type(self), (self.places, self.where))

    def _head(self) -> str:
        return "El resultado tiene valores que no son números finitos:"


class NonFiniteOutputError(NonFiniteError):
    """Lo que se iba a escribir tiene valores que no son números finitos en
    lo que aplica (ADR 0049, punto 12, paso 6a-ii): no se escribe nada de ese
    paso. ``what`` dice qué se iba a escribir, en plural («los resultados del
    paso 3 (factor 0.5)», «los campos del modelo sin deformar (pre-proceso)»,
    «los resultados que se iban a escribir en m.vtu»)."""

    def __init__(self, places, what: str, where: str | None = None):
        self.what = what
        super().__init__(places, where)

    def __reduce__(self):
        return (type(self), (self.places, self.what, self.where))

    def _head(self) -> str:
        what = self.what[0].upper() + self.what[1:]
        return (f"{what} tienen valores que no son números finitos donde debería haber un "
                f"número, y no se escriben:")


def written_places(fields) -> list[tuple[str, int, int, str | None]]:
    """``(campo, cuántos, de cuántos, primer lugar)`` de cada campo escrito
    con valores no finitos **donde aplica** (ADR 0049, punto 12, paso 6a-ii).

    ``fields``: ``(nombre, valores, aplica, lugar)`` por campo, con
    ``valores`` ``(n,)`` o ``(n, k)``, ``aplica`` ``(n,)`` booleano (la fila
    tiene un valor que escribir; lo demás es «no aplica / desconocido», que
    declara quien lo produce, nunca se deduce de ``isfinite``) y ``lugar(i)``
    el texto de la fila ``i`` («el elemento 5»). Filtro con la suma sobre lo
    que aplica, sin copiar (revisión del plan del paso 6a-ii, Y16); el primero
    se busca sólo si el filtro falla."""
    places = []
    with np.errstate(all="ignore"):
        for name, values, applies, place in fields:
            values = np.asarray(values)
            applies = np.asarray(applies, dtype=bool).reshape(-1)
            if values.shape[0] != applies.shape[0]:
                raise ValueError(  # clase C: una columna escrita con una máscara de otro tamaño (contrato de la salida)
                    f"written_places: el campo {name!r} tiene {values.shape[0]} filas y su "
                    f"máscara de lo que aplica {applies.shape[0]}.")
            if values.dtype.kind not in "fc" or not applies.any():
                continue
            mask = applies.reshape((-1,) + (1,) * (values.ndim - 1))
            if np.isfinite(np.sum(values, where=mask)):
                continue
            rows = values.reshape(values.shape[0], -1)
            bad = ~np.isfinite(rows) & applies[:, None]
            n = int(np.count_nonzero(bad))
            if n == 0:  # la suma desbordó con todos finitos
                continue
            total = int(np.count_nonzero(applies)) * rows.shape[1]
            first = int(np.flatnonzero(bad.any(axis=1))[0])
            places.append((name, n, total, place(first)))
    return places


def raise_if_nonfinite(result, domain=None) -> None:
    """Lanza :class:`NonFiniteResultError` si ``result`` tiene valores no
    finitos fuera de sus convenciones. ``domain`` (opcional) nombra los grados
    de libertad del lugar."""
    places = nonfinite_places(result, domain)
    if places:
        raise NonFiniteResultError(places, result=result)


def nonfinite_places(result, domain=None) -> list[tuple[str, int, int, str | None]]:
    """``(campo, cuántos, de cuántos, primer lugar)`` de cada campo de
    ``result`` con valores no finitos fuera de sus convenciones.

    Dos pasadas: una rápida, por columnas, que sólo dice si todo es finito
    (la de casi siempre), y el recorrido detallado, con las rutas y los
    lugares, sólo si la rápida halla algo o un tipo que no conoce (que el
    detallado rechaza)."""
    with np.errstate(all="ignore"):
        if _all_finite(result):
            return []
        walk = _Walk(domain)
        walk.visit(result, "", None, None, None, None)
        return walk.places()


# --- Pasada rápida -------------------------------------------------------------
#
# Recorre por columnas, no por objetos: los valores de un mismo campo (o de un
# mismo mapa) de todo un grupo de objetos, casi siempre de un solo tipo. Una
# lista de miles de ``ElementForces`` (la historia de fuerzas internas de un
# transitorio) cuesta así una comprensión por campo, no una llamada por objeto
# (*medido*: 300 300 objetos, de 2,2 s a 0,5 s;
# ``informes/prototipos_2026-12-24/paso6a_i/costo/``).

_KINDS: dict = {}
#: Un arreglo con menos valores se suma junto con los demás pequeños.
_SMALL = 64
#: Arreglos pequeños por tramo: a lo sumo ~260 000 valores unidos a la vez.
_CHUNK = 4096


def _kind(t: type) -> str | None:
    if t not in _KINDS:
        kind = None
        if issubclass(t, _NO_FLOATS):
            kind = "skip"
        elif issubclass(t, np.ndarray):
            kind = "array"
        elif issubclass(t, _SCALARS):
            kind = "scalar"
        elif dataclasses.is_dataclass(t):
            kind = "dataclass"
        elif issubclass(t, Mapping):
            kind = "map"
        elif issubclass(t, (list, tuple)):
            kind = "seq"
        elif getattr(t, "FINITE_FIELDS", None) is not None:
            kind = "fields"
        _KINDS[t] = kind
    return _KINDS[t]


def _fields_of(t: type) -> tuple:
    """Campos de la dataclass ``t`` que se recorren sin convención (sin los
    opacos)."""
    skip = {**getattr(t, "NONFINITE_OPAQUE", {}), **getattr(t, "NONFINITE_CONVENTIONS", {})}
    return tuple(f.name for f in dataclasses.fields(t) if f.name not in skip)


def _within_conventions(t: type, group: list) -> bool:
    """¿Los valores no finitos de los campos con convención de los objetos de
    ``group`` son todos convención? Un campo con convención que no es un
    arreglo, o que es un arreglo que puede llevar números de coma flotante
    sin ser real ni complejo (de objetos), vuelve al recorrido detallado
    (revisión de seguimiento de 6a-i, V7a)."""
    for name, convention in getattr(t, "NONFINITE_CONVENTIONS", {}).items():
        for x in group:
            v = getattr(x, name)
            if v is None:
                continue
            if not isinstance(v, np.ndarray) or v.dtype.kind not in "biufc":
                return False
            if v.dtype.kind in "fc" and not np.isfinite(v.sum()):
                bad = ~np.isfinite(v)
                if (bad & ~np.asarray(convention(x, v), dtype=bool)).any():
                    return False
    return True


def _small_finite(small: list) -> bool:
    """¿Son finitos los arreglos pequeños? Unidos por tramos de
    :data:`_CHUNK`; un tramo que no se puede unir en un arreglo numérico (con
    textos u objetos) se separa por tipo de dato."""
    for i in range(0, len(small), _CHUNK):
        chunk = small[i:i + _CHUNK]
        try:
            joined = np.concatenate(chunk, axis=None)
        except (TypeError, ValueError):  # captura: arreglos de tipos que no se unen (textos con números): se separan por tipo de dato abajo
            joined = None
        if joined is None or joined.dtype.kind not in "biufc":
            objects = [x for a in chunk if a.dtype.kind == "O" for x in a.ravel()]
            if objects and not _all_finite(objects):
                return False
            numbers = [a for a in chunk if a.dtype.kind in "fc"]
            joined = np.concatenate(numbers, axis=None) if numbers else None
        # Los enteros y los booleanos que se unen con los reales son finitos.
        if joined is not None and not np.isfinite(joined.sum()):
            return False
    return True


def _all_finite(result) -> bool:
    """¿Son finitos todos los números de ``result`` fuera de las convenciones?
    ``False`` también ante un tipo que no se sabe recorrer."""
    small: list = []
    columns = [[result]]
    while columns:
        column = columns.pop()
        types = set(map(type, column))
        if len(types) == 1:
            groups = {types.pop(): column}
        else:
            groups = {t: [] for t in types}
            for v in column:
                groups[type(v)].append(v)
        for t, group in groups.items():
            kind = _kind(t)
            if kind == "skip":
                continue
            if kind is None:
                return False
            if kind == "array":
                big = [a for a in group if a.size >= _SMALL]
                if big:
                    group = [a for a in group if a.size < _SMALL]
                    for a in big:
                        k = a.dtype.kind
                        if k == "O":
                            columns.append(list(a.ravel()))
                        elif k in "fc" and not np.isfinite(a.sum()):
                            return False
                small.extend(group)
            elif kind == "scalar":
                small.append(np.asarray(group))
            elif kind == "dataclass":
                if not _within_conventions(t, group):
                    return False
                columns.extend([getattr(x, name) for x in group] for name in _fields_of(t))
            elif kind == "map":
                columns.append([v for d in group for v in d.values()])
            elif kind == "seq":
                columns.append([v for s in group for v in s])
            else:
                columns.extend([getattr(x, name) for x in group] for name in t.FINITE_FIELDS)
    return _small_finite(small)


# --- Recorrido detallado (sólo si la rápida halló algo) ------------------------

class _Walk:
    """El recorrido con rutas y lugares. Acumula, por campo del resultado,
    cuántos valores hay, cuántos no son finitos y el primero."""

    def __init__(self, domain):
        self.domain = domain
        self._dofs = None
        self._seen: set = set()
        # campo -> [no finitos, valores, primer lugar]
        self._fields: dict = {}

    def places(self) -> list:
        return [(field, n, total, first) for field, (n, total, first) in self._fields.items()
                if n]

    def visit(self, obj, path, field, owner, convention, axes):
        if isinstance(obj, _NO_FLOATS):
            return
        if not isinstance(obj, _SCALARS):
            if id(obj) in self._seen:
                return
            self._seen.add(id(obj))
        if isinstance(obj, np.ndarray):
            if obj.dtype.kind == "O":
                for k, item in enumerate(obj.ravel()):
                    self.visit(item, f"{path}[{k}]", field, owner, convention, None)
            elif obj.dtype.kind in "fc":
                self._check(obj, path, field, owner, convention, axes)
            return
        if isinstance(obj, _SCALARS):
            self._check(np.asarray(obj), path, field, owner, convention, None)
            return
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            cls = type(obj)
            opaque = getattr(cls, "NONFINITE_OPAQUE", {})
            conventions = getattr(cls, "NONFINITE_CONVENTIONS", {})
            declared_axes = getattr(cls, "NONFINITE_AXES", {})
            for f in dataclasses.fields(obj):
                if f.name in opaque:
                    continue
                self.visit(getattr(obj, f.name), _join(path, f.name),
                           f.name if field is None else field, obj,
                           conventions.get(f.name), declared_axes.get(f.name))
            return
        if isinstance(obj, Mapping):
            for key, value in obj.items():
                self.visit(value, _join(path, key), field, owner, convention, axes)
            return
        if isinstance(obj, (list, tuple)):
            for k, value in enumerate(obj):
                self.visit(value, f"{path}[{k}]", field, owner, convention, None)
            return
        names = getattr(type(obj), "FINITE_FIELDS", None)
        if names is not None:
            for name in names:
                self.visit(getattr(obj, name), _join(path, name), field, owner, None, axes)
            return
        raise TypeError(  # clase C: un tipo del resultado que no declara sus números (contrato de las clases de resultado)
            f"nonfinite: el resultado lleva en {path or 'su raíz'} un "
            f"{type(obj).__name__}, que no es un tipo que se recorre: declare en él "
            f"FINITE_FIELDS (sus atributos con números) o el campo en NONFINITE_OPAQUE "
            f"de la clase de resultado, con su razón (ADR 0049, punto 12).")

    def _check(self, a, path, field, owner, convention, axes):
        record = self._fields.setdefault(field if field is not None else path, [0, 0, None])
        record[1] += int(a.size)
        if np.isfinite(a.sum()):
            return
        bad = ~np.isfinite(a)
        if convention is not None:
            bad &= ~np.asarray(convention(owner, a), dtype=bool)
        n = int(np.count_nonzero(bad))
        if n == 0:
            return
        record[0] += n
        if record[2] is not None:
            return
        place = None
        if a.ndim > 0:
            place = self._place(_first_index(bad, axes), axes, owner)
        if path == field or field is None:
            record[2] = place
        else:
            record[2] = path if place is None else f"{path}, {place}"

    def _place(self, index: tuple, axes, owner) -> str:
        if axes is None or len(axes) != len(index):
            return f"la posición {index[0] if len(index) == 1 else index}"
        return "; ".join(self._axis_label(kind, k, owner) for kind, k in zip(axes, index))

    def _dof(self, k: int) -> str:
        if self.domain is None:
            return f"el grado de libertad {k}"
        if self._dofs is None:
            self._dofs = {int(i): (node.id, name)
                          for node in self.domain.nodes.values()
                          for name, i in node.dofs.items()}
        found = self._dofs.get(int(k))
        return f"el grado de libertad {k}" if found is None else f"el nodo {found[0]}, {found[1]}"

    def _axis_label(self, kind: str, k: int, owner) -> str:
        if kind == "dof":
            return self._dof(k)
        if kind == "reaction":
            labels = getattr(owner, "reaction_labels", ())
            if k < len(labels):
                node, dof = labels[k]
                return f"la reacción del nodo {node}, {dof}"
            return f"la reacción {k}"
        if kind == "time":
            t = getattr(owner, "t_history", None)
            return f"t = {float(t[k]):.6g}" if t is not None and k < len(t) else f"el instante {k}"
        if kind == "frequency":
            w = getattr(owner, "omega", None)
            return (f"ω = {float(w[k]):.6g} rad/s" if w is not None and k < len(w)
                    else f"la frecuencia {k + 1}")
        if kind == "mode":
            return f"el modo {k + 1}"
        if kind == "end":
            return "el extremo i" if k == 0 else "el extremo j"
        raise ValueError(f"nonfinite: eje {kind!r} desconocido.")  # clase C: NONFINITE_AXES con un eje que no existe (contrato de las clases de resultado)


def _join(path: str, key) -> str:
    if isinstance(key, str) and key.isidentifier():
        return f"{path}.{key}" if path else key
    return f"{path}[{key!r}]"


def _first_index(bad: np.ndarray, axes) -> tuple:
    """Índice del primer valor no finito: el del primer instante o la primera
    frecuencia si el arreglo tiene ese eje (revisión del diff del paso 6a-i,
    W5); si no, el primero en memoria."""
    found = np.argwhere(bad)
    if axes is not None and len(axes) == bad.ndim:
        first_axes = [k for k, kind in enumerate(axes) if kind in _ORDERING_AXES]
        if first_axes:
            order = first_axes + [k for k in range(bad.ndim) if k not in first_axes]
            # lexsort: la última clave manda.
            found = found[np.lexsort([found[:, k] for k in reversed(order)])]
    return tuple(int(i) for i in found[0])
