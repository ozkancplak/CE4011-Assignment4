"""
CE 4011 - Structural Analysis Software Development
Assignment #4

structural_model.py
--------------------
Object-Oriented data model for 2D structural analysis.
Supports Frame elements (with optional moment releases / internal hinges),
Truss elements, nodal loads, uniformly distributed member loads,
thermal loads, and support settlements.

New in Assignment #4:
  - Node.prescribed_displacements : store known (non-zero) displacements at
    restrained DOFs (support settlements, imposed rotations, etc.)
  - Node.set_settlement()         : convenience method to assign settlements
    The solver reads these values to apply the partitioned stiffness
    correction:  K_ff * u_f = F_f - K_fs * u_s

Design Principles:
  - Relational: all cross-references are handled by integer IDs (not object refs)
  - Normalized: each class has a single clear responsibility
  - Extensible: adding new element types requires only subclassing Element
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Tuple


# =============================================================================
# 1. MATERIAL & SECTION PROPERTIES
# =============================================================================

class Material:
    """
    Represents isotropic material properties.

    Attributes:
        id    : Unique integer identifier
        name  : Human-readable label (e.g. "Steel", "Concrete")
        E     : Modulus of Elasticity  [kN/m²]
        G     : Shear Modulus          [kN/m²]
        alpha : Coefficient of thermal expansion  [1/°C]
    """
    def __init__(self, id: int, name: str, E: float, G: float, alpha: float = 1.0e-5):
        self.id    = id
        self.name  = name
        self.E     = E
        self.G     = G
        self.alpha = alpha

    def __repr__(self):
        return (f"Material(id={self.id}, name='{self.name}', "
                f"E={self.E:.3e}, G={self.G:.3e}, alpha={self.alpha:.3e})")


class Section:
    """
    Represents a cross-section's geometric properties.

    Attributes:
        id   : Unique integer identifier
        name : Human-readable label (e.g. "W14x90", "HEA200")
        A    : Cross-sectional area         [m²]
        I    : Second moment of area (Iz)   [m⁴]
        h    : Section depth                [m]  (used for thermal gradient)
    """
    def __init__(self, id: int, name: str, A: float, I: float, h: float = 0.1):
        self.id   = id
        self.name = name
        self.A    = A
        self.I    = I
        self.h    = h

    def __repr__(self):
        return f"Section(id={self.id}, name='{self.name}', A={self.A}, I={self.I}, h={self.h})"


# =============================================================================
# 2. NODES & BOUNDARY CONDITIONS
# =============================================================================

class Node:
    """
    Represents a structural node (joint) in 2D space.

    DOF convention (per node): [ux, uy, rz]
        ux : horizontal translation
        uy : vertical translation
        rz : rotation about the z-axis

    Attributes:
        id                      : Unique integer identifier
        name                    : Optional human-readable label
        xyz                     : Coordinates as (x, y, z=0) tuple  [m]
        restraints              : List[bool] - True = DOF is fixed/restrained
        prescribed_displacements: List - Non-zero prescribed values at restrained
                                  DOFs (support settlements). None = no prescription.
                                  [ux_s, uy_s, rz_s]  [m, m, rad]
        dof_numbers             : Global DOF indices assigned by the solver (-1 = restrained)
        displacements           : Analysis results [ux, uy, rz]  [m, m, rad]
        reactions               : Support reaction forces [Fx, Fy, Mz]  [kN, kN, kN.m]
    """
    def __init__(self, id: int, xyz: Tuple[float, float, float], name: str = ""):
        self.id   = id
        self.name = name
        self.xyz  = xyz

        # Boundary conditions: True = Fixed/Restrained, False = Free
        self.restraints: List[bool] = [False, False, False]

        # Support settlements / prescribed displacements at restrained DOFs.
        # None means no prescription (zero if restrained, computed if free).
        # float means a known non-zero value [m or rad].
        self.prescribed_displacements: List = [None, None, None]

        # Assigned by MatrixSolver.number_dofs(); -1 means "constrained"
        self.dof_numbers: Tuple[int, int, int] = (-1, -1, -1)

        # Analysis results (populated after solve)
        self.displacements: List[float] = [0.0, 0.0, 0.0]  # ux, uy, rz
        self.reactions:     List[float] = [0.0, 0.0, 0.0]  # Fx, Fy, Mz

    def set_restraints(self, ux: bool, uy: bool, rz: bool):
        """Set support boundary conditions in one call."""
        self.restraints = [ux, uy, rz]

    def set_settlement(self, ux=None, uy=None, rz=None):
        """
        Assign prescribed (non-zero) displacements to restrained DOFs.

        Design Decision:
            Support settlements are treated as prescribed displacements at
            restrained DOFs. The Direct Stiffness Method handles them via the
            partitioned equation:

                K_ff * u_f = F_f - K_fs * u_s

            where u_s is the vector of known non-zero support displacements.
            This implementation stores u_s here in the Node, and the solver
            reads and applies the correction during assemble_F().

        Must be called AFTER set_restraints(). Only DOFs that are truly
        restrained (set to True) should have a prescribed displacement.

        Args:
            ux  : Prescribed horizontal displacement [m], or None
            uy  : Prescribed vertical displacement   [m], or None
            rz  : Prescribed rotation                [rad], or None

        Example:
            # Node with 2 mm downward settlement at a pin support:
            n = Node(5, (0.0, 0.0, 0.0))
            n.set_restraints(True, True, False)
            n.set_settlement(uy=-0.002)
        """
        import warnings
        new_pds = [ux, uy, rz]
        for i, (pd, label) in enumerate(zip(new_pds, ["ux", "uy", "rz"])):
            if pd is not None and not self.restraints[i]:
                warnings.warn(
                    f"Node {self.id} ('{self.name}'): prescribed displacement "
                    f"'{label}={pd}' is set but that DOF is NOT restrained. "
                    f"Call set_restraints() first. The settlement will be ignored.",
                    UserWarning,
                    stacklevel=2,
                )
        self.prescribed_displacements = new_pds

    def __repr__(self):
        return f"Node(id={self.id}, xyz={self.xyz}, restraints={self.restraints})"


# =============================================================================
# 3. ELEMENTS
# =============================================================================

class Element(ABC):
    """
    Abstract base class for all structural members.

    Stores node and property IDs (not the objects themselves) to keep the
    data model normalized and free of circular references.
    """
    def __init__(
        self,
        id: int,
        name: str,
        node_i_id: int,
        node_j_id: int,
        section_id: int,
        material_id: int,
    ):
        self.id          = id
        self.name        = name
        self.node_i_id   = node_i_id
        self.node_j_id   = node_j_id
        self.section_id  = section_id
        self.material_id = material_id

        # Member-end forces in LOCAL coordinates [N, V, M] at i and j
        # Populated after analysis by MatrixSolver.calculate_reactions()
        self.end_forces: Dict[str, float] = {
            "Ni": 0.0, "Vi": 0.0, "Mi": 0.0,
            "Nj": 0.0, "Vj": 0.0, "Mj": 0.0,
        }

    @abstractmethod
    def isA(self) -> str:
        """Return a string tag identifying the element type."""
        pass

    def __repr__(self):
        return (f"{self.__class__.__name__}(id={self.id}, name='{self.name}', "
                f"i={self.node_i_id}, j={self.node_j_id})")


class Frame(Element):
    """
    2D Frame element: carries axial force, shear, and bending moment.

    Moment releases (internal hinges) can be applied at either end:
        release_i = True  ->  pinned connection at start node (node i)
        release_j = True  ->  pinned connection at end   node (node j)
    """
    def __init__(
        self,
        id: int,
        name: str,
        node_i_id: int,
        node_j_id: int,
        section_id: int,
        material_id: int,
        release_i: bool = False,
        release_j: bool = False,
    ):
        super().__init__(id, name, node_i_id, node_j_id, section_id, material_id)
        self.release_i = release_i
        self.release_j = release_j

    def isA(self) -> str:
        return "Frame"


class Truss(Element):
    """
    2D Truss (pin-jointed bar) element: carries axial force only.

    Shear and bending stiffness terms are zero. Rotational DOF
    at truss-only nodes must be constrained (rz=True) to avoid singularity.
    """
    def isA(self) -> str:
        return "Truss"


# =============================================================================
# 4. LOADS
# =============================================================================

class NodalLoad:
    """
    Concentrated force/moment applied directly at a node.

    Attributes:
        node_id : Target node ID
        Fx      : Force in global X direction  [kN]
        Fy      : Force in global Y direction  [kN]
        Mz      : Moment about Z axis          [kN.m]
    """
    def __init__(self, node_id: int, Fx: float = 0.0, Fy: float = 0.0, Mz: float = 0.0):
        self.node_id = node_id
        self.Fx = Fx
        self.Fy = Fy
        self.Mz = Mz


class MemberLoad(ABC):
    """Abstract base class for loads distributed along a member."""
    def __init__(self, element_id: int):
        self.element_id = element_id


class UniformlyDistributedLoad(MemberLoad):
    """
    Uniform transverse load over the full length of a member.

    Convention: wy is in the LOCAL y-direction of the element.
    Positive wy points upward in local coordinates.
    For gravity loads use negative wy (e.g. wy = -10 kN/m).

    Attributes:
        element_id : Target element ID
        wy         : Load intensity  [kN/m]
    """
    def __init__(self, element_id: int, wy: float):
        super().__init__(element_id)
        self.wy = wy


class PointLoad(MemberLoad):
    """
    Concentrated point load at an arbitrary position along a member.

    Attributes:
        element_id : Target element ID
        Px         : Force component in local X direction  [kN]
        Py         : Force component in local Y direction  [kN]
        distance   : Distance from start node i           [m]
    """
    def __init__(self, element_id: int, Px: float = 0.0, Py: float = 0.0, distance: float = 0.0):
        super().__init__(element_id)
        self.Px       = Px
        self.Py       = Py
        self.distance = distance


class ThermalLoad(MemberLoad):
    """
    Thermal load applied to a member, causing axial expansion and/or bending.

    Attributes:
        element_id  : Target element ID
        dT_axial    : Uniform temperature change [°C] (causes axial expansion)
                      = (T_bottom + T_top) / 2 for a linear gradient
        dT_gradient : Temperature difference (T_bottom - T_top) [°C]
                      Positive gradient bows the beam upward (thermal hogging).
    """
    def __init__(self, element_id: int, dT_axial: float = 0.0, dT_gradient: float = 0.0):
        super().__init__(element_id)
        self.dT_axial    = dT_axial
        self.dT_gradient = dT_gradient


# =============================================================================
# 5. LOAD PATTERN
# =============================================================================

class LoadPattern:
    """
    Named collection of nodal and member loads (e.g. "Dead", "Live", "Thermal").

    Multiple patterns can coexist in a model. The solver superimposes
    all active patterns into a single load vector.
    """
    def __init__(self, id: int, name: str):
        self.id           = id
        self.name         = name
        self.nodal_loads:  List[NodalLoad]  = []
        self.member_loads: List[MemberLoad] = []

    def add_nodal_load(self, load: NodalLoad):
        self.nodal_loads.append(load)

    def add_member_load(self, load: MemberLoad):
        self.member_loads.append(load)


# =============================================================================
# 6. STRUCTURAL MODEL (the central database)
# =============================================================================

class StructuralModel:
    """
    Central object-oriented database for a 2D structural model.

    Holds all components (nodes, elements, materials, sections, loads)
    and delegates the numerical solution to MatrixSolver.

    Usage Example:
        model = StructuralModel()
        model.add_material(Material(1, "Steel", E=200e6, G=77e6))
        model.add_section(Section(1, "HEA200", A=0.0053, I=3.69e-5))
        n1 = Node(1, (0.0, 0.0, 0.0)); n1.set_restraints(True, True, True)
        n2 = Node(2, (5.0, 0.0, 0.0))
        model.add_node(n1); model.add_node(n2)
        model.add_element(Frame(1, "Beam", 1, 2, 1, 1))
        pat = LoadPattern(1, "Live")
        pat.add_nodal_load(NodalLoad(2, Fy=-10.0))
        model.add_load_pattern(pat)
        model.analyze()
    """
    def __init__(self):
        self.nodes:         Dict[int, Node]          = {}
        self.elements:      Dict[int, Element]       = {}
        self.materials:     Dict[int, Material]      = {}
        self.sections:      Dict[int, Section]       = {}
        self.load_patterns: Dict[int, LoadPattern]   = {}

    # ── registry helpers ──────────────────────────────────────────────────────
    def add_node(self,         node: Node)           -> None: self.nodes[node.id]           = node
    def add_element(self,      element: Element)     -> None: self.elements[element.id]     = element
    def add_material(self,     material: Material)   -> None: self.materials[material.id]   = material
    def add_section(self,      section: Section)     -> None: self.sections[section.id]     = section
    def add_load_pattern(self, pattern: LoadPattern) -> None: self.load_patterns[pattern.id] = pattern

    # ── analysis entry point ──────────────────────────────────────────────────
    def analyze(self) -> None:
        """
        Run the full Direct Stiffness Method analysis pipeline:
            1. Number the free DOFs
            2. Assemble the global stiffness matrix K
            3. Assemble the global load vector F (including settlement correction)
            4. Solve K_ff * u_f = F_f - K_fs * u_s for displacements
            5. Back-calculate member-end forces and support reactions
        """
        from matrix_solver import MatrixSolver
        solver = MatrixSolver(self)
        solver.number_dofs()
        solver.assemble_K()
        solver.assemble_F()
        solver.solve_for_u()
        solver.calculate_reactions()

    # ── convenience reporters ─────────────────────────────────────────────────
    def print_results(self) -> None:
        """Print a formatted summary of analysis results to stdout."""
        print("\n" + "=" * 60)
        print("  ANALYSIS RESULTS")
        print("=" * 60)

        print("\n--- Nodal Displacements ---")
        print(f"{'Node':>6}  {'Name':>8}  {'ux [m]':>14}  {'uy [m]':>14}  {'rz [rad]':>14}")
        for nid in sorted(self.nodes):
            n = self.nodes[nid]
            d = n.displacements
            print(f"{nid:>6}  {n.name:>8}  {d[0]:>14.6f}  {d[1]:>14.6f}  {d[2]:>14.6f}")

        print("\n--- Support Reactions ---")
        print(f"{'Node':>6}  {'Name':>8}  {'Fx [kN]':>12}  {'Fy [kN]':>12}  {'Mz [kN.m]':>12}")
        for nid in sorted(self.nodes):
            n = self.nodes[nid]
            if any(n.restraints):
                r = n.reactions
                settle_note = ""
                if any(pd is not None for pd in n.prescribed_displacements):
                    settle_note = " (*settlement)"
                print(f"{nid:>6}  {n.name:>8}  {r[0]:>12.4f}  {r[1]:>12.4f}  {r[2]:>12.4f}{settle_note}")

        print("\n--- Member-End Forces (Local Coordinates) ---")
        print(f"{'Elem':>6}  {'Name':>8}  {'Ni [kN]':>10}  {'Vi [kN]':>10}  {'Mi [kN.m]':>10}"
              f"  {'Nj [kN]':>10}  {'Vj [kN]':>10}  {'Mj [kN.m]':>10}")
        for eid in sorted(self.elements):
            e = self.elements[eid]
            f = e.end_forces
            print(f"{eid:>6}  {e.name:>8}  {f['Ni']:>10.4f}  {f['Vi']:>10.4f}  {f['Mi']:>10.4f}"
                  f"  {f['Nj']:>10.4f}  {f['Vj']:>10.4f}  {f['Mj']:>10.4f}")
        print("=" * 60 + "\n")
