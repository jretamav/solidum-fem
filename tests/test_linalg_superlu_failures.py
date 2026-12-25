"""Los abortos de SuperLU se clasifican por su texto en un solo lugar
(``solidum.math.linalg.base.superlu_failure``; revisión de seguimiento del
paso 6a-i del ADR 0049, V3 y V5).

Antes, ``LUSolver`` tomaba por matriz singular todo aborto cuyo texto no
dijera «memory»: un «COLAMD failed» o un «Malloc fails…» pasaban por
singularidad, y el armónico los habría marcado como resonancia.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from solidum.core.errors import AnalysisStoppedError
from solidum.math.linalg import LUSolver
from solidum.math.linalg.base import OutOfMemoryError, SingularSystemError, superlu_failure
from solidum.math.linalg.ldlt import LDLTSolver

#: Textos de SuperLU (leídos en el binario de SciPy 1.18.1 por el arquitecto).
ABORTOS = [
    ("Factor is exactly singular", "singular"),
    ("Not enough memory to perform factorization.", "memory"),
    ("Malloc fails for local work[].", "memory"),
    ("SUPERLU_MALLOC fails for perm_r[].", "memory"),
    ("COLAMD failed", "other"),
]


@pytest.mark.parametrize("texto,clase", ABORTOS, ids=[c for _, c in ABORTOS])
def test_cada_aborto_de_superlu_tiene_su_clase(texto, clase):
    assert superlu_failure(RuntimeError(texto)) == clase


def _abortar(texto):
    def falso(*args, **kwargs):
        raise RuntimeError(texto)
    return falso


ESPERADO = {"singular": SingularSystemError, "memory": OutOfMemoryError}


@pytest.mark.parametrize("texto,clase", ABORTOS, ids=[c for _, c in ABORTOS])
def test_lu_solo_declara_singular_un_pivote_exactamente_nulo(texto, clase, monkeypatch):
    monkeypatch.setattr(spla, "splu", _abortar(texto))
    with pytest.raises(RuntimeError if clase == "other" else ESPERADO[clase]) as info:
        LUSolver().factorize(sp.identity(3, format="csc"))
    if clase == "other":
        # Otro aborto no es del modelo: se relanza tal cual, sin la marca
        # del análisis detenido (sale con la traza, código 1).
        assert type(info.value) is RuntimeError
        assert not isinstance(info.value, AnalysisStoppedError)


@pytest.mark.parametrize("texto,clase", ABORTOS, ids=[c for _, c in ABORTOS])
def test_ldlt_clasifica_los_abortos_igual(texto, clase, monkeypatch):
    monkeypatch.setattr(spla, "splu", _abortar(texto))
    if clase == "singular":
        fac = LDLTSolver()._superlu(sp.identity(3, format="csc"))
        assert fac.uncertified_reason          # pivote nulo: no certificado
        return
    with pytest.raises(RuntimeError if clase == "other" else ESPERADO[clase]) as info:
        LDLTSolver()._superlu(sp.identity(3, format="csc"))
    if clase == "other":
        assert type(info.value) is RuntimeError


def test_un_aborto_de_superlu_no_se_toma_por_resonancia_en_el_armonico(monkeypatch, tmp_path):
    """El armónico no marca ninguna ω ni termina con código 0 ante un aborto
    que no es una matriz singular (V3)."""
    import solidum
    from test_nonfinite_result import RESONANCIA
    ruta = tmp_path / "m.yaml"
    ruta.write_text(RESONANCIA, encoding="utf-8")
    monkeypatch.setattr(spla, "splu", _abortar("COLAMD failed"))
    with pytest.raises(RuntimeError) as info:
        solidum.run_yaml(ruta)
    assert type(info.value) is RuntimeError


def test_los_pivotes_de_una_matriz_compleja_se_miden_por_su_modulo():
    """``n_small_pivots`` toma el módulo de los pivotes y de la diagonal antes
    de pasar a real: con Z = diag(5i, 3i) no hay pivotes pequeños (antes, 2,
    con un ``ComplexWarning``; V5)."""
    Z = sp.diags([5j, 3j], format="csc")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert LUSolver().factorize(Z).n_small_pivots == 0
