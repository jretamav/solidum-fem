# solidum_fem/solidum/materials/elastic.py
from typing import Annotated

from solidum.core.material import Material
from solidum.core.parameters import NonNegative, Positive
from solidum.registry import MaterialRegistry


@MaterialRegistry.register
class Elastic1D(Material):
    # Descarga por la secante hasta el origen: ½·σ·ε es la energía elástica
    # recuperable (energías de la historia de la salida, ADR 0038).
    SECANT_UNLOADING = True
    STRAIN_DIM = 1
    IS_LINEAR_ELASTIC = True
    STATE_SCHEMA = {}

    def __init__(self, E: Annotated[float, Positive],
                 density: Annotated[float, NonNegative] | None = None):
        # Tipo, finitud y signo: el gancho de la firma (ADR 0049, punto 4).
        self.E = float(E)
        self.density = density

    def compute_state(self, strain, state_vars=None, **kwargs):
        """
        Calcula el esfuerzo y la rigidez tangente.
        Se aceptan state_vars y **kwargs para mantener la compatibilidad 
        con elementos no lineales que envían variables históricas.
        """
        stress = self.E * strain
        tangent = self.E
        
        # Retorna el esfuerzo, la tangente y las variables de estado intactas
        return stress, tangent, state_vars
