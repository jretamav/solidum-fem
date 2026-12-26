"""Inventario de errores de entrada del ADR 0049 (criterio de parada (ii)).

Los errores que un usuario comete al escribir el YAML (los 66 del inventario
del 2026-12-19 que da origen al ADR 0049, más los añadidos después) son
archivos de ``tests/data/inventario_adr0049/``; los que usan un módulo de
usuario viven con sus pruebas, en ``tests/user/<módulo>/data/inventario_adr0049/``,
y se recogen sin tocar este archivo. Cada uno empieza por una cabecera de
comentarios con lo esperado::

    # código: 2                       el código de salida de ``python -m solidum``
    # texto: <fragmento>              cada línea, en la salida de errores
    # archivos: examples/placa.msh    copiados junto al caso (si faltan, se salta)
    # requiere: gmsh                  módulos de Python (si faltan, se salta)
    # codificación: latin-1           con la que se escribe el caso (por omisión, UTF-8)

La prueba quita la cabecera (los números de línea de los textos son los del
resto), escribe el caso en una carpeta vacía con su nombre y lo corre como un
usuario, ``python -m solidum <archivo>`` desde esa carpeta, por
``solidum.__main__.main`` en el proceso. Un error nuevo del inventario es un
archivo nuevo; sus textos, los que el usuario aprobó.
"""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CASOS = sorted((ROOT / "tests" / "data" / "inventario_adr0049").glob("*.yaml")) + sorted(
    (ROOT / "tests" / "user").glob("*/data/inventario_adr0049/*.yaml"))
CLAVES = {"código", "texto", "archivos", "requiere", "codificación"}


def _caso(ruta: Path) -> tuple[dict, str]:
    """``(cabecera, cuerpo)``: la cabecera, ``{clave: [valores]}`` de las
    líneas ``# clave: valor`` del principio; el cuerpo, el resto."""
    lineas = ruta.read_text(encoding="utf-8").splitlines(keepends=True)
    n = next((i for i, linea in enumerate(lineas) if not linea.startswith("#")), len(lineas))
    cabecera: dict = {}
    for linea in lineas[:n]:
        clave, sep, valor = linea[1:].strip().partition(":")
        if sep and clave in CLAVES:
            cabecera.setdefault(clave, []).append(valor.strip())
    return cabecera, "".join(lineas[n:])


def _marcas(ruta: Path) -> tuple:
    cabecera, _ = _caso(ruta)
    faltan = [a for a in cabecera.get("archivos", []) if not (ROOT / a).is_file()]
    faltan += [m for m in cabecera.get("requiere", []) if importlib.util.find_spec(m) is None]
    return (pytest.mark.skip(reason=f"no disponible: {faltan}"),) if faltan else ()


def test_el_inventario_tiene_al_menos_los_67_casos_y_cada_uno_su_codigo_y_su_texto():
    # Un piso, no el número: un caso nuevo es sólo un archivo nuevo.
    assert len(CASOS) >= 67, [c.name for c in CASOS]
    assert len({c.name for c in CASOS}) == len(CASOS)
    for ruta in CASOS:
        cabecera, cuerpo = _caso(ruta)
        assert len(cabecera.get("código", [])) == 1, ruta.name
        assert cabecera.get("texto"), ruta.name
        assert cuerpo.strip(), ruta.name


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("ruta", [pytest.param(r, id=r.stem, marks=_marcas(r)) for r in CASOS])
def test_cada_error_del_inventario_termina_con_su_codigo_y_su_texto(
        ruta, tmp_path, monkeypatch, capsys):
    from solidum.__main__ import main
    cabecera, cuerpo = _caso(ruta)
    codificacion = (cabecera.get("codificación") or ["utf-8"])[0]
    (tmp_path / ruta.name).write_bytes(cuerpo.encode(codificacion))
    for archivo in cabecera.get("archivos", []):
        shutil.copy(ROOT / archivo, tmp_path / Path(archivo).name)
    monkeypatch.chdir(tmp_path)
    code = main([ruta.name])
    err = capsys.readouterr().err
    assert code == int(cabecera["código"][0]), err
    for texto in cabecera["texto"]:
        assert texto in err, f"falta {texto!r} en:\n{err}"
