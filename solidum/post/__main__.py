"""Regenera las figuras de un modelo sin volver a calcular:
``solidum-post modelo.yaml`` (comando que crea la instalación) o, lo mismo,
``python -m solidum.post modelo.yaml``.

Lee ``output.plots`` del YAML y dibuja con los resultados que escribió
``solidum modelo.yaml`` (ADR 0039).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    from solidum.logging import utf8_output_when_redirected
    utf8_output_when_redirected()
    ap = argparse.ArgumentParser(prog="solidum-post",
                                 description="Dibuja las figuras de output.plots con los resultados "
                                             "ya escritos de un modelo YAML.")
    ap.add_argument("modelo", help="archivo YAML del modelo (ya resuelto)")
    args = ap.parse_args(argv)
    ruta = Path(args.modelo)
    from solidum.core.errors import ModelInputError
    from solidum.post import ResultFiles, make_plots, validate_plots_block
    from solidum.utils.yaml_parser import read_yaml_file
    # El mismo lector que ``solidum`` (ADR 0049, punto 10): un archivo que no
    # existe o que no es un YAML válido es un dato inválido, con código 2.
    try:
        data = read_yaml_file(ruta) or {}
    except ModelInputError as exc:
        print("[!] " + "\n  ".join(exc.problems), file=sys.stderr)
        return 2
    if not isinstance(data, dict):
        print(f"[!] {ruta.name} no tiene formato de mapa clave-valor.", file=sys.stderr)
        return 2
    output = data.get("output") or {}
    if not isinstance(output, dict):
        print(f"[!] {ruta.name}: output debe ser un diccionario.", file=sys.stderr)
        return 2
    plots = output.get("plots")
    if not plots:
        print(f"[!] {ruta.name} no declara output.plots.", file=sys.stderr)
        return 2
    errores = validate_plots_block(plots) or _stage_errors(data, plots)
    if not errores:
        # Las comprobaciones de las figuras que no necesitan el modelo, las
        # mismas que al leerlo (ADR 0049, paso 5b): columnas de la historia,
        # referencias, etiquetas e instantes.
        from solidum.post.plots import plot_problems
        from solidum.utils.output_writer import validate_output_block
        errores = validate_output_block(output) or plot_problems(
            output, ruta.resolve().parent, bool(data.get("stages")))
    if errores:
        print("[!] output.plots tiene errores:\n  " + "\n  ".join(errores), file=sys.stderr)
        return 2
    try:
        escritas = make_plots(ResultFiles.of_yaml(ruta), plots)
    except (FileNotFoundError, ValueError, ModelInputError) as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 3
    for p in escritas:
        print(p)
    return 0


def _stage_errors(data: dict, plots: list) -> list[str]:
    """Las figuras que nombran una etapa (``stage``) con la misma regla que
    al leer el modelo (``plot_stage_errors``), con el plan de las etapas del
    YAML sin construir el modelo. Como al leer el modelo, los solvers se
    buscan entre el programa principal y los módulos de usuario que declara
    el archivo (``user_modules``, que se cargan), aunque haya otros cargados
    en la sesión. Si el plan no se puede formar (un solver desconocido, un
    módulo que no existe), no se comprueba aquí: una etapa equivocada da
    después el error del archivo que falta."""
    from solidum.post.plots import figure_stage, plot_stage_errors
    if not any(figure_stage(p) is not None for p in plots):
        return []
    stages = data.get("stages") or []
    if not isinstance(stages, list) or not all(isinstance(s, dict) for s in stages):
        return []
    from solidum.registry import Registry
    from solidum.user import load_user_module
    from solidum.utils.yaml_parser import YamlParser, branch_stage_kinds
    declared = YamlParser.declared_user_modules(data)
    try:
        for name in sorted(declared):
            load_user_module(name)
        with Registry.user_module_scope(declared):
            branches = branch_stage_kinds(stages)
    except (KeyError, ValueError, TypeError):  # captura: el plan no se puede formar (ver arriba)
        return []
    return plot_stage_errors(plots, branches)


if __name__ == "__main__":
    sys.exit(main())
