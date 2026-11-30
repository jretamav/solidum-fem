# solidum_fem/solidum/__init__.py

# 0. Logging configurable (ADR 0005). Inicializa el logger raíz "solidum" antes
#    de cualquier otro import, para que los módulos pidan sus loggers hijos
#    sobre una configuración ya consistente.
from solidum.logging import get_logger, set_log_level

# 1. Auto-descubrimiento: importa todos los materiales/elementos/solvers/cuadraturas,
#    activando los decoradores @Registry.register que los inscriben automáticamente.
#    Añadir un archivo nuevo en solidum/materials/ o solidum/elements/ es suficiente:
#    NO hace falta tocar este archivo ni mantener listas de imports manuales.
from solidum.autodiscover import initialize as _initialize_registries
_initialize_registries()

# Módulos de usuario (ADR 0020): formulaciones no estándar en solidum/user/,
# que el programa principal no importa. Se cargan sólo si un modelo lo pide.
from solidum.user import available_user_modules, load_user_module

from solidum.registry import (
    MaterialRegistry,
    SectionRegistry,
    ElementRegistry,
    SolverRegistry,
    ConstraintRegistry,
    QuadratureRegistry,
)

# 2. Re-exports de API pública (conveniencia para `from solidum import Foo`).
#    El registro YAML funciona aunque un material/elemento nuevo NO se exporte aquí;
#    esta lista es solo azúcar para uso programático directo.
from solidum.core.domain import Domain
from solidum.core.node import Node
from solidum.core.load_vector import LoadVector
from solidum.results import (
    ElementForces,
    HarmonicResult,
    ModalResult,
    ResponseSpectrumResult,
    SolveResult,
    StabilityHistory,
    StagedResult,
    ThermalTransientResult,
    TransientResult,
    build_solve_result,
)
from solidum.entry import (
    YamlModel,
    load_yaml,
    run,
    run_harmonic,
    run_modal,
    run_response_spectrum,
    run_thermal_transient,
    run_transient,
    run_yaml,
)

from solidum.materials.elastic import Elastic1D
from solidum.materials.elastic_2d import Elastic2D
from solidum.materials.von_mises_2d import VonMises2D
from solidum.materials.plastic_1d import Elastoplastic1D
from solidum.materials.damage_1d import IsotropicDamage1D
from solidum.materials.damage_2d import IsotropicDamage2D
from solidum.materials.damage_crack_band_2d import IsotropicDamageCrackBand2D
from solidum.materials.damage_tension_compression_2d import TensionCompressionDamage2D
from solidum.materials.fixed_smeared_crack_2d import FixedSmearedCrack2D
from solidum.materials.cable_1d import CableMaterial1D

from solidum.materials.thermal_conduction import ThermalConduction
from solidum.materials.interface import (
    BondSlipModelCode,
    BondSlipMultilinear,
    CohesiveDamageIsotropic,
    CohesiveDamageMixedMode,
    ContactPenalty,
)

from solidum.sections import FiberSection

from solidum.elements.solid_2d import Quad4, Quad8, Quad9, Tri3, Tri6
from solidum.elements.truss import Truss2D, Truss2DCorot, Truss3D, Truss3DCorot
from solidum.elements.truss_quadratic import Truss2D3, Truss3D3
from solidum.elements.cable import Cable2DCorot, Cable3DCorot
from solidum.elements.frame import Frame2DEuler, Frame2DEulerCorot, Frame2DTimoshenko
from solidum.elements.frame3d import Frame3D
from solidum.elements.thermal import Hex8Thermal, Quad4Thermal
from solidum.elements.interface import Interface2D4, Interface2D6, Interface3D6, Interface3D8

from solidum.bc.embedded import Bond, EmbeddedBar, EmbeddedReinforcement, embed_reinforcement
from solidum.math.assembly import Assembler
from solidum.math.solvers import (
    ArcLengthSolver,
    LinearSolver,
    NonlinearSolver,
    ThetaMethodSolver,
)

from solidum.utils.yaml_parser import YamlParser
from solidum.utils.vtk_exporter import VtkExporter
from solidum.utils.gmsh_parser import GmshParser
