"""El problema de autovalores denso distingue sus dos causas de fallo
(revisión del diff del paso 5a del ADR 0049, V2): una masa singular es un
error de modelado (``SemidefiniteMassError``, que el modal traduce a
``MasslessDofsError``), y LAPACK sin converger con la masa definida positiva
detiene el análisis (``EigenNotConvergedError``, con la marca). Antes, el
camino del modelo entero daba traza y el condensado llamaba «masa singular» a
todo fallo."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from solidum.core.errors import AnalysisStoppedError
from solidum.math.linalg.eigen import (EigenNotConvergedError, EigenSolver,
                                       SemidefiniteMassError)

# Diagonal positiva y singular: ningún grado de libertad sin masa.
M_SINGULAR = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def test_una_masa_singular_sin_grados_de_libertad_sin_masa_es_masa_singular():
    with pytest.raises(SemidefiniteMassError) as info:
        EigenSolver().solve(sp.csr_matrix(np.diag([2.0, 3.0, 4.0])), sp.csr_matrix(M_SINGULAR), 2)
    assert info.value.cause == "singular_mass"
    assert not isinstance(info.value, AnalysisStoppedError)


def test_la_misma_masa_por_el_camino_condensado_tambien_es_masa_singular():
    M = np.zeros((4, 4))
    M[:3, :3] = M_SINGULAR
    with pytest.raises(SemidefiniteMassError) as info:
        EigenSolver().solve(sp.csr_matrix(np.diag([2.0, 3.0, 4.0, 5.0])), sp.csr_matrix(M), 2)
    assert info.value.cause == "singular_mass"


@pytest.mark.parametrize("camino", ["entero", "condensado"])
def test_lapack_sin_converger_con_la_masa_definida_detiene_el_analisis(camino, monkeypatch):
    """Con ``M`` definida positiva, un fallo de ``eigh`` es de convergencia
    (análisis detenido), por los dos caminos densos."""
    def falla(*_a, **_k):
        raise np.linalg.LinAlgError("no converge")
    monkeypatch.setattr(sla, "eigh", falla)
    K = np.diag([2.0, 3.0, 4.0])
    M = np.eye(3)
    if camino == "condensado":
        K = np.diag([2.0, 3.0, 4.0, 5.0])
        M = np.diag([1.0, 1.0, 1.0, 0.0])
    with pytest.raises(EigenNotConvergedError) as info:
        EigenSolver().solve(sp.csr_matrix(K), sp.csr_matrix(M), 2)
    assert isinstance(info.value, AnalysisStoppedError)
