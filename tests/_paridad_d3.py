"""Paridad de la lectura y la red en lo que decide D3 (ADR 0049, paso 4b;
revisión del diff, M1): el contacto y los elementos con estado propio en un
análisis de rigidez fija.

La lectura (fase vi) decide sin calcular cuándo aplica cada comprobación (la
base de cada análisis, en qué tipos de análisis); la red, al calcular, con
el estado real. Para cada solver registrado, en la raíz, tras una etapa no
lineal y tras una lineal:

- si la lectura acepta el archivo, el cálculo no lo rechaza por D3;
- si la lectura lo rechaza por D3, el cálculo (con la fase vi desactivada)
  lo rechaza con el mismo texto.

Lo usan ``tests/test_model_phase_checks.py`` (contacto) y la prueba del
módulo de usuario ``discontinuities`` (estado propio).
"""
from __future__ import annotations

import solidum
from solidum.utils.yaml_parser import YamlParser, YamlValidationError

CONTEXTOS = ("raiz", "tras_no_lineal", "tras_lineal")


def archivo(modelo: str, solver: str, contexto: str, cargas: str) -> str:
    """El YAML de ``modelo`` con el bloque ``solver`` en la raíz o como
    segunda etapa, tras una no lineal o una lineal; ``cargas`` es un mapa
    de bloques de carga en estilo de flujo."""
    if contexto == "raiz":
        lineas = [f"{k}: {v}" for k, v in _bloques(cargas)]
        return modelo + "\n".join(lineas) + f"\nsolver: {solver}\n"
    primera = ("{type: NonlinearSolver, num_steps: 1}" if contexto == "tras_no_lineal"
               else "{type: LinearSolver}")
    return (modelo + "stages:\n"
            f"  - name: base\n    loads: {cargas}\n    solver: {primera}\n"
            f"  - name: otra\n    loads: {cargas}\n    solver: {solver}\n")


def _bloques(cargas: str):
    import yaml
    return [(k, yaml.safe_dump(v, default_flow_style=True).strip())
            for k, v in yaml.safe_load(cargas).items()]


def comprobar(tmp_path, texto: str, monkeypatch, marca: str) -> None:
    """La paridad de D3 para el texto ``marca`` (el comienzo del problema:
    «el contacto requiere», «elementos con estado propio»)."""
    ruta = tmp_path / "m.yaml"
    ruta.write_text(texto, encoding="utf-8")
    try:
        solidum.load_yaml(str(ruta))
        lectura = None
    except YamlValidationError as exc:
        lectura = list(exc.problems)
    with monkeypatch.context() as m:
        m.setattr(YamlParser, "check_model", lambda self, assembler: None)
        try:
            solidum.run_yaml(str(ruta))
            red = None
        except Exception as exc:  # noqa: BLE001 — lo que mide la paridad
            red = exc
    red_d3 = red is not None and marca in str(red)
    if lectura is None:
        assert not red_d3, f"la lectura aceptó el archivo y el cálculo lo rechazó: {red}"
    elif any(marca in p for p in lectura):
        assert red_d3, f"la lectura lo rechazó ({lectura}) y el cálculo no ({red!r})"
        textos = getattr(red, "problems", None) or [str(red)]
        assert any(p.endswith(q) for p in lectura for q in textos), (lectura, textos)
