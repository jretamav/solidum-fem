"""Capa algebraica de Solidum FEM (ADR 0003).

Resolución del sistema lineal ``K·x = b`` detrás de una interfaz uniforme con
varios backends (LU, Cholesky, ...). El despachador interno selecciona el
backend adecuado a partir de propiedades declarativas de ``K``; el usuario no
elige solver algebraico desde el YAML como decisión obligatoria.
"""
from solidum.math.linalg.base import (
    FactorizedSolver,
    LinearAlgebraSolver,
    OutOfMemoryError,
    SingularSystemError,
    StiffnessProperties,
)
from solidum.math.linalg.dispatcher import select_solver
from solidum.math.linalg.eigen import EigenNotConvergedError, EigenSolver
from solidum.math.linalg.iterative import IterativeNotConvergedError, IterativeSolver
from solidum.math.linalg.nullspace import rigid_body_modes
from solidum.math.linalg.ldlt import LDLTFactorized, LDLTSolver
from solidum.math.linalg.lu import LUFactorized, LUSolver

# Cholesky es opcional: depende de scikit-sparse.
try:
    from solidum.math.linalg.cholesky import (  # noqa: F401
        CholeskyFactorized,
        CholeskyNotPositiveDefiniteError,
        CholeskySolver,
    )
    _HAS_CHOLESKY = True
except ImportError:
    _HAS_CHOLESKY = False

# Pardiso (Intel MKL) es opcional: depende de pypardiso.
try:
    from solidum.math.linalg.pardiso import (  # noqa: F401
        PardisoFactorized,
        PardisoSolver,
    )
    _HAS_PARDISO = True
except ImportError:
    _HAS_PARDISO = False

__all__ = [
    "FactorizedSolver",
    "LinearAlgebraSolver",
    "StiffnessProperties",
    "select_solver",
    "LUSolver",
    "LUFactorized",
    "LDLTSolver",
    "LDLTFactorized",
    "EigenSolver",
    "EigenNotConvergedError",
    "IterativeSolver",
    "IterativeNotConvergedError",
    "OutOfMemoryError",
    "SingularSystemError",
    "rigid_body_modes",
]
if _HAS_CHOLESKY:
    __all__ += ["CholeskySolver", "CholeskyFactorized", "CholeskyNotPositiveDefiniteError"]
if _HAS_PARDISO:
    __all__ += ["PardisoSolver", "PardisoFactorized"]
