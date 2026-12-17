# solidum_fem/solidum/materials/elastic_2d.py
import numpy as np
from solidum.core.material import Material
from solidum.materials._batch import linear_material_kernel
from solidum.registry import MaterialRegistry


@MaterialRegistry.register
class Elastic2D(Material):
    # Descarga por la secante hasta el origen: ½·σ·ε es la energía elástica
    # recuperable (energías de la historia de la salida, ADR 0038).
    SECANT_UNLOADING = True
    STRAIN_DIM = 3
    IS_LINEAR_ELASTIC = True
    STATE_SCHEMA = {}
    BATCH_KERNEL = linear_material_kernel

    _VALID_HYPOTHESES = frozenset({"plane_stress", "plane_strain"})

    def __init__(self, E: float, nu: float, hypothesis: str = 'plane_stress',
                 density: float | None = None):
        if E <= 0.0:
            raise ValueError(
                f"Elastic2D: E={E} debe ser estrictamente positivo."
            )
        # ν ∈ (−1, 0.5) por restricción termodinámica (módulo de Poisson
        # admisible para un sólido isótropo elástico). En el límite ν → 0.5
        # plane_strain diverge (incompresible).
        if not (-1.0 < nu < 0.5):
            raise ValueError(
                f"Elastic2D: nu={nu} fuera del rango admisible (-1, 0.5). "
                "El límite ν → 0.5 (incompresible) requiere formulación mixta "
                "(no implementada)."
            )
        if hypothesis not in self._VALID_HYPOTHESES:
            raise ValueError(
                f"Elastic2D: hypothesis={hypothesis!r} no reconocida. "
                f"Valores válidos: {sorted(self._VALID_HYPOTHESES)}."
            )
        if density is not None and density < 0.0:
            raise ValueError(
                f"Elastic2D: density={density} no puede ser negativa."
            )
        self.E, self.nu, self.hypothesis = float(E), float(nu), hypothesis
        self.density = density
        coef = self.E / (1.0 - self.nu**2) if hypothesis == 'plane_stress' else self.E / ((1.0 + self.nu)*(1.0 - 2.0*self.nu))
        if hypothesis == 'plane_stress':
            self.C = coef * np.array([[1.0, self.nu, 0.0], [self.nu, 1.0, 0.0], [0.0, 0.0, (1.0 - self.nu)/2.0]])
        else:
            self.C = coef * np.array([[1.0-self.nu, self.nu, 0.0], [self.nu, 1.0-self.nu, 0.0], [0.0, 0.0, (1.0-2.0*self.nu)/2.0]])

    def compute_state(self, strain: np.ndarray, state_vars=None):
        return self.C @ strain, self.C, state_vars

    def batch_matrix(self) -> np.ndarray:
        return self.C

    # Componente fuera del plano en un estado base (ADR 0048 punto 4):
    # Afines en σ: ν·(σ_xx + σ_yy) y −ν/E·(σ_xx + σ_yy).
    OUT_OF_PLANE_AFFINE = True

    def out_of_plane_strain(self, sigma, state_vars=None) -> float:
        """``ε_zz = −ν/E·(σ_xx + σ_yy)`` en plane stress; ``0`` en plane strain."""
        if self.hypothesis != 'plane_stress':
            return 0.0
        return float(-self.nu / self.E * (sigma[0] + sigma[1]))

    def out_of_plane_stress(self, sigma, state_vars=None) -> float:
        """``σ_zz = ν·(σ_xx + σ_yy)`` en plane strain; ``0`` en plane stress."""
        if self.hypothesis != 'plane_strain':
            return 0.0
        return float(self.nu * (sigma[0] + sigma[1]))

    def batch_out_of_plane_strain(self, sigma, S):
        if self.hypothesis != 'plane_stress':
            return np.zeros(sigma.shape[0])
        return -self.nu / self.E * (sigma[:, 0] + sigma[:, 1])

    def batch_out_of_plane_stress(self, sigma, S):
        if self.hypothesis != 'plane_strain':
            return np.zeros(sigma.shape[0])
        return self.nu * (sigma[:, 0] + sigma[:, 1])
