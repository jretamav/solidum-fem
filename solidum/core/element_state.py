import copy
import numpy as np

class ElementState:
    """
    Gestiona las variables históricas y de estado interno en los puntos de integración
    de un elemento finito, resolviendo violaciones al SRP.
    """
    # Valor de clase para los estados que no pasan por ``__init__`` (las
    # vistas por lotes, ``BatchedElementState``, de familias de pequeñas
    # deformaciones, cuya evaluación es su linealización). Una familia de otra
    # formulación guardará la bandera en su ``FamilyState`` (ADR 0046, paso 2).
    linearized_trial = False

    def __init__(self, num_ip: int, init_stress=None):
        self.num_ip = num_ip
        self.vars = [None] * num_ip
        self.vars_trial = [None] * num_ip

        self.stresses = [np.copy(init_stress) if init_stress is not None else None for _ in range(num_ip)]
        self.stresses_trial = [np.copy(init_stress) if init_stress is not None else None for _ in range(num_ip)]

        # Con qué cinemática se calcularon los esfuerzos de prueba (análisis
        # lineal de un elemento de cinemática no lineal; spec Quad4TL Q4, ADR
        # 0046 punto 10): lo anota el elemento al evaluarse. La de los
        # confirmados no se guarda: se deriva de la base instalada
        # (``Element.linearized_kinematics``, ADR 0048 punto 7).
        self.linearized_trial = False

    def commit(self):
        """Fija las variables de estado trial cuando el paso de carga converge.

        Usa copia profunda para que el estado comprometido y el trial sean
        completamente independientes, evitando corrupción por modificaciones in-place.
        """
        self.vars = copy.deepcopy(self.vars_trial)
        self.commit_stresses()

    def commit_stresses(self):
        """Confirma sólo los esfuerzos de prueba, no las variables internas:
        el commit de salida de un estático lineal, que escribe ``σ_lin`` en el
        registro de esfuerzos confirmados (ADR 0048 punto 7)."""
        self.stresses = [np.copy(s) if s is not None else None for s in self.stresses_trial]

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

    def reset_trial(self) -> None:
        """Estado de prueba ← confirmado (variables y esfuerzos): tras capturar
        la base de un análisis de rigidez fija, el de prueba es exactamente el
        de la base (ADR 0048, paso B)."""
        self.vars_trial = copy.deepcopy(self.vars)
        self.stresses_trial = [np.copy(s) if s is not None else None for s in self.stresses]