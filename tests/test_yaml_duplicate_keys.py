"""Claves repetidas en un bloque del YAML (ADR 0049, paso 6b-iii, F1).

YAML 1.2 exige claves únicas en un mapa; PyYAML conservaba en silencio la
última de dos iguales (dos secciones ``materials:``: valía la segunda). El
cargador de Solidum lo rechaza con las dos líneas. Las claves que trae una
fusión ``<<`` se pueden redefinir (YAML 1.1), también cuando el mapa con
ancla está anidado y otro lo fusiona antes de construirse (revisión del diff
del paso 6b-iii-a, AB3: la construcción diferida de PyYAML aplana el nodo del
ancla en su sitio).
"""
from __future__ import annotations

import pytest

from solidum.utils.files import read_mesh_file
from solidum.core.errors import InvalidParameterError
from solidum.utils.yaml_parser import YamlValidationError, read_yaml_file


def _read(tmp_path, text: str):
    path = tmp_path / "m.yaml"
    path.write_text(text, encoding="utf-8")
    return read_yaml_file(str(path))


@pytest.mark.parametrize("text,key,line,first", [
    ("a: {E: 1, E: 2}\n", "E", 1, 1),
    ("a:\n  E: 1\n  nu: 0.3\n  E: 2\n", "E", 4, 2),
    ("materials: []\nnodes: []\nmaterials: []\n", "materials", 3, 1),
    ("p:\n  q: {x: 1, x: 2}\n", "x", 2, 2),
    ("b: &B {x: 1, x: 2}\nc: {<<: *B}\n", "x", 1, 1),
    # Dos fusiones en un bloque: PyYAML descartaba la primera sin avisar
    # (paso 6b-iii-b).
    ("a: &A {x: 1}\nb: &B {y: 2}\nc:\n  <<: *A\n  <<: *B\n", "<<", 5, 4),
])
def test_una_clave_repetida_en_un_bloque_es_un_dato_invalido_con_las_dos_lineas(
        tmp_path, text, key, line, first):
    with pytest.raises(YamlValidationError) as info:
        _read(tmp_path, text)
    message = info.value.errors[0]
    assert f"m.yaml, línea {line}," in message
    assert f"la clave '{key}' está repetida en el mismo bloque (la primera, en la línea {first})" \
        in message
    assert ("<<: [*a, *b]" in message) == (key == "<<")


@pytest.mark.parametrize("text,expected", [
    ("base: &B {x: 1, y: 2}\nc: {<<: *B, x: 5}\n", {"x": 5, "y": 2}),
    # El mapa con ancla, anidado, se aplana al fusionarlo antes de construirse.
    # La clave escrita en A (x: 2) gana a la que A trae de B (x: 1), y c recibe
    # A ya fusionado: x = 2. PyYAML 6.0.4 daba x = 1 (descartaba la clave de A
    # por tener el mismo texto que la de B); de ahí la mínima 6.0.5.
    ("b: &B {x: 1}\np:\n  q: &A {<<: *B, x: 2}\nc: {<<: *A, y: 3}\n", {"x": 2, "y": 3}),
    ("b: &B {x: 1}\na: &A {<<: *B, x: 2}\nc: {<<: *A, y: 3}\n", {"x": 2, "y": 3}),
    # Varias fusiones, con una sola clave y la lista (la forma de YAML 1.1).
    ("a: &A {x: 1}\nb: &B {y: 2}\nc: {<<: [*A, *B], z: 3}\n", {"x": 1, "y": 2, "z": 3}),
])
def test_una_clave_que_trae_una_fusion_se_puede_redefinir(tmp_path, text, expected):
    assert _read(tmp_path, text)["c"] == expected


def test_la_clave_se_nombra_como_esta_escrita(tmp_path):
    """``1`` y ``true`` son la misma clave para Python: el texto dice las dos
    como están escritas, no ``True`` (AB6f)."""
    with pytest.raises(YamlValidationError) as info:
        _read(tmp_path, "a: {1: x, true: y}\n")
    assert "la clave 'true' está repetida en el mismo bloque (la primera, '1', en la línea 1)" \
        in info.value.errors[0]


def test_una_clave_no_hashable_es_un_yaml_invalido(tmp_path):
    with pytest.raises(YamlValidationError, match="no es un YAML válido: found unhashable key"):
        _read(tmp_path, "? [1, 2]\n: 3\n")


def test_meshio_no_escribe_en_la_consola_al_fallar(tmp_path, capfd):
    """meshio escribía su propia línea («Error: Couldn't read file …»)
    antes del mensaje de Solidum (revisión del diff del paso 6b-iii-a, AB6a)."""
    (tmp_path / "v.msh").write_text("", encoding="utf-8")
    with pytest.raises(InvalidParameterError, match="no se puede leer la malla 'v.msh'"):
        read_mesh_file(tmp_path / "v.msh", file_format="gmsh")
    out, err = capfd.readouterr()
    assert "Couldn't read" not in out + err
