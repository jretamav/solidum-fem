import copy
import numpy as np

class ElementState:
    """
    Gestiona las variables históricas y de estado interno en los puntos de integración
    de un elemento finito, resolviendo violaciones al SRP.
    """
    # Valores de clase para los estados que no pasan por ``__init__`` (las
    # vistas por lotes, ``BatchedElementState``, de familias de pequeñas
    # deformaciones, cuya evaluación es su linealización). Una familia de otra
    # formulación guardará la bandera en su ``FamilyState`` (ADR 0046, paso 2).
    linearized = False
    linearized_trial = False

    def __init__(self, num_ip: int, init_stress=None):
        self.num_ip = num_ip
        self.vars = [None] * num_ip
        self.vars_trial = [None] * num_ip

        self.stresses = [np.copy(init_stress) if init_stress is not None else None for _ in range(num_ip)]
        self.stresses_trial = [np.copy(init_stress) if init_stress is not None else None for _ in range(num_ip)]

        # Los esfuerzos guardados vienen de la linealización del elemento en
        # u = 0 (análisis lineal de un elemento de cinemática no lineal; spec
        # Quad4TL Q4, ADR 0046 punto 10): la salida no les aplica la
        # cinemática no lineal. Lo escribe el elemento al evaluarse.
        self.linearized = False
        self.linearized_trial = False

    def commit(self):
        """Fija las variables de estado trial cuando el paso de carga converge.

        Usa copia profunda para que el estado comprometido y el trial sean
        completamente independientes, evitando corrupción por modificaciones in-place.
        """
        self.vars = copy.deepcopy(self.vars_trial)
        self.stresses = [np.copy(s) if s is not None else None for s in self.stresses_trial]
        self.linearized = self.linearized_trial

    # ------------------------------------------------------------------
    # Aislamiento del trial: evaluaciones que no deben dejar huella
    # ------------------------------------------------------------------

    def snapshot_trial(self):
        """Copia independiente del estado trial (variables y esfuerzos),
        para restaurarlo con :meth:`restore_trial` tras una evaluación
        auxiliar (p. ej. ``compute_global_stiffness`` en ``u = 0``) que no
        forma parte del paso en curso."""
        return (copy.deepcopy(self.vars_trial),
                [np.copy(s) if s is not None else None for s in self.stresses_trial],
                self.linearized_trial)

    def restore_trial(self, snapshot) -> None:
        vars_trial, stresses_trial, linearized_trial = snapshot
        self.vars_trial = vars_trial
        self.stresses_trial = stresses_trial
        self.linearized_trial = linearized_trial