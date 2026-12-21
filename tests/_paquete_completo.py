"""El paquete ``solidum`` entero importado, para las pruebas que recorren sus
clases o sus funciones (la guarda de los constructores y la de los
marcadores, ADR 0049 punto 4).

Sin esto su resultado dependería de qué módulos importaron antes otras
pruebas del mismo proceso (*medido* en el paso 2b: la guarda fallaba o no
según el reparto de xdist; 16 módulos no los importa ``import solidum``).
Carga también los módulos de usuario.
"""
from __future__ import annotations

import importlib
from functools import lru_cache
from pathlib import Path

import solidum
from solidum.user import available_user_modules, load_user_module


@lru_cache(maxsize=None)
def importar_todo_solidum() -> tuple:
    """Importa todos los módulos de ``solidum`` (salvo los que necesitan una
    dependencia opcional que no está instalada) y carga los módulos de
    usuario. Devuelve los nombres de los módulos que no se pudieron
    importar. Por archivos y no con ``pkgutil``: ``solidum/utils`` es un
    paquete de espacio de nombres (sin ``__init__.py``) y ``pkgutil`` no
    entra en él."""
    modulos = available_user_modules()
    for m in modulos:
        load_user_module(m)
    base = Path(solidum.__file__).resolve().parent
    omitidos = []
    for ruta in sorted(base.rglob("*.py")):
        partes = ruta.relative_to(base.parent).with_suffix("").parts
        if "__pycache__" in partes:
            continue
        nombre = ".".join(partes[:-1] if partes[-1] == "__init__" else partes)
        if nombre.startswith("solidum.user.") and not any(
                nombre.startswith(f"solidum.user.{m}") for m in modulos):
            continue
        try:
            importlib.import_module(nombre)
        except ImportError:   # dependencia opcional que no está instalada
            omitidos.append(nombre)
    return tuple(omitidos)
