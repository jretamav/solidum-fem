"""Ejecuta un modelo YAML y escribe sus resultados: ``solidum modelo.yaml``
(comando que crea la instalación) o, lo mismo, ``python -m solidum modelo.yaml``.

Lee y valida el archivo (todos los errores juntos), resuelve el análisis
declarado y escribe junto al YAML lo que pide su bloque ``output`` (ADR 0036):
VTK según ``results.frequency``, la historia ``history`` en CSV y la salida de
texto. Equivale a ``solidum.run_yaml(ruta, write_output=True)``.

Códigos de salida (ADR 0036 punto 6, ADR 0049 punto 2): 0 si el análisis
termina; 2 si el modelo tiene datos inválidos (todo ``ModelInputError``: los
errores del archivo, juntos, y el parámetro inválido de un componente), sin
escribir los resultados finales; 3 si el análisis se detiene con una explicación para el
usuario (no converge, mecanismo, sistema mal planteado, grados de libertad
sin masa, análisis que todavía no admite la carga o los componentes del
modelo, control indirecto sin respuesta, solver iterativo sin convergencia:
todo ``AnalysisStoppedError``), con los resultados del último paso
convergido. Un error sin ninguna de las dos marcas es un fallo de Solidum y
sale con su traza (código 1).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    from solidum.logging import utf8_output_when_redirected
    utf8_output_when_redirected()
    ap = argparse.ArgumentParser(prog="solidum",
                                 description="Resuelve un modelo YAML de Solidum FEM y escribe sus resultados.")
    ap.add_argument("modelo", help="archivo YAML del modelo")
    args = ap.parse_args(argv)
    ruta = Path(args.modelo)
    if not ruta.is_file():
        print(f"[!] No se encontró el archivo {ruta}", file=sys.stderr)
        return 1
    import solidum
    from solidum.core.errors import AnalysisStoppedError, ModelInputError
    try:
        resultado = solidum.run_yaml(ruta, write_output=True)
    except ModelInputError as exc:
        print(f"[!] El modelo tiene errores:\n{_input_errors_text(exc)}", file=sys.stderr)
        return 2
    except AnalysisStoppedError as exc:
        # La nota la añade la salida sólo si escribió los resultados.
        notas = "".join(f"\n{n}" for n in getattr(exc, "__notes__", ()))
        print(f"[!] El análisis se detuvo:\n{exc}{notas}", file=sys.stderr)
        return 3
    print(f"Análisis completado ({type(resultado).__name__}); resultados en {ruta.resolve().parent}")
    return 0


def _input_errors_text(exc) -> str:
    """Texto de un error de entrada: el de ``YamlValidationError`` ya trae su
    lista numerada; los demás (``InvalidParameterError`` de un constructor)
    se numeran igual, uno por problema."""
    from solidum.utils.yaml_parser import YamlValidationError
    if isinstance(exc, YamlValidationError):
        return str(exc)
    problems = getattr(exc, "problems", None) or [str(exc)]
    return "\n".join(f"  [{i}] {p}" for i, p in enumerate(problems, start=1))


if __name__ == "__main__":
    sys.exit(main())
