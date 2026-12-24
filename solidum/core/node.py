# solidum_fem/solidum/core/node.py
from solidum.core.errors import InvalidParameterError

class Node:
    # Al usar slots reducimos drásticamente la huella de memoria RAM 
    # en mallas con cientos de miles de nodos.
    __slots__ = ['id', 'coordinates', 'dofs', 'boundary_conditions']

    def __init__(self, node_id: int, coordinates: list[float]):
        self.id = node_id
        self.coordinates = coordinates
        self.dofs = {}
        self.boundary_conditions = {}

    def add_dof(self, dof_name: str):
        if dof_name not in self.dofs:
            self.dofs[dof_name] = -1

    def fix_dof(self, dof_name: str, value: float = 0.0):
        if dof_name in self.dofs:
            self.boundary_conditions[dof_name] = value
        else:
            # Un valor inválido lleva la marca de entrada, llegue del YAML o de
            # un guion (ADR 0049, punto 1).
            raise InvalidParameterError(f"El DoF '{dof_name}' no existe en el nodo {self.id}.")
