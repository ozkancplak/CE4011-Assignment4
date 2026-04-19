"""
CE 4011 – Assignment #4
Structure A Analysis
====================

Geometry  (E = origin at (0,0) per problem statement)
-----------------------------------------------------
  Node 1 : A = (-4,  4)  Pin support
  Node 2 : B = ( 0,  4)  Free
  Node 3 : C = ( 8,  4)  Free
  Node 4 : D = (11,  4)  Free end
  Node 5 : E = ( 0,  0)  Pin support  +  2 mm downward settlement
  Node 6 : F = ( 5,  0)  Fixed support

Elements
--------
  1 : Frame A→B   Concrete  50 × 50 cm²
  2 : Frame B→C   Concrete  50 × 50 cm²
  3 : Frame C→D   Concrete  50 × 50 cm²
  4 : Frame B→E   Concrete  50 × 50 cm²
  5 : Truss F→C   Steel pipe  ∅30 mm × t 1 mm

Material properties
-------------------
  Concrete : E = 30 000 MPa = 3.0 × 10⁷ kPa
  Steel    : E = 200 000 MPa = 2.0 × 10⁸ kPa
"""

import sys
import os
import math

# Ensure imports work when run directly from the Assignment4 folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from structural_model import (
    StructuralModel, Material, Section, Node,
    Frame, Truss, LoadPattern,
)


def solve_structure_a() -> StructuralModel:
    """Build and return the analysed Structure A model."""
    model = StructuralModel()

    # ── Materials ─────────────────────────────────────────────────────────────
    # Concrete: E = 30 GPa = 3e7 kPa,  G ≈ 12.5 GPa (ν ≈ 0.20)
    # No thermal loading on concrete in this structure → alpha is a placeholder.
    mat_conc = Material(1, "Concrete_30GPa", E=3.0e7, G=1.25e7, alpha=1.0e-5)

    # Steel pipe: E = 200 GPa = 2e8 kPa
    mat_steel = Material(2, "Steel_200GPa", E=2.0e8, G=7.7e7, alpha=1.2e-5)

    model.add_material(mat_conc)
    model.add_material(mat_steel)

    # ── Cross-Sections ────────────────────────────────────────────────────────
    # Concrete 50 × 50 cm²
    #   A = 0.50 × 0.50 = 0.25 m²
    #   I = (0.50)^4 / 12 = 5.208 × 10⁻³ m⁴
    A_conc = 0.50 * 0.50
    I_conc = 0.50**4 / 12.0
    sec_conc = Section(1, "Concrete_50x50", A=A_conc, I=I_conc, h=0.50)

    # Steel pipe  ∅_o = 30 mm, t = 1 mm  →  ∅_i = 28 mm
    #   A = π/4 × (0.03² − 0.028²) ≈ 9.111 × 10⁻⁵ m²
    #   I is irrelevant for a Truss element (set to 0)
    d_o = 0.030
    d_i = 0.028
    A_pipe = math.pi / 4.0 * (d_o**2 - d_i**2)
    sec_pipe = Section(2, "SteelPipe_30x1", A=A_pipe, I=0.0, h=d_o)

    model.add_section(sec_conc)
    model.add_section(sec_pipe)

    # ── Nodes ─────────────────────────────────────────────────────────────────
    nA = Node(1, (-4.0, 4.0, 0.0), name="A")
    nA.set_restraints(True, True, False)    # Pin: Ux, Uy fixed; Rz free

    nB = Node(2, (0.0, 4.0, 0.0), name="B")   # Completely free

    nC = Node(3, (8.0, 4.0, 0.0), name="C")   # Completely free

    nD = Node(4, (11.0, 4.0, 0.0), name="D")  # Free end (no support)

    nE = Node(5, (0.0, 0.0, 0.0), name="E")
    nE.set_restraints(True, True, False)        # Pin: Ux, Uy fixed; Rz free
    nE.set_settlement(uy=-0.002)                # 2 mm downward settlement

    nF = Node(6, (5.0, 0.0, 0.0), name="F")
    nF.set_restraints(True, True, True)         # Fixed: all DOFs restrained

    for n in (nA, nB, nC, nD, nE, nF):
        model.add_node(n)

    # ── Elements ──────────────────────────────────────────────────────────────
    # Concrete frame members: ABCD and BE
    e_AB = Frame(1, "AB", 1, 2, 1, 1)   # A → B, concrete section
    e_BC = Frame(2, "BC", 2, 3, 1, 1)   # B → C, concrete section
    e_CD = Frame(3, "CD", 3, 4, 1, 1)   # C → D, concrete section
    e_BE = Frame(4, "BE", 2, 5, 1, 1)   # B → E, concrete section

    # Steel truss member: FC (from F to C)
    e_FC = Truss(5, "FC", 6, 3, 2, 2)   # F → C, steel pipe (Truss element)

    for e in (e_AB, e_BC, e_CD, e_BE, e_FC):
        model.add_element(e)

    # ── Load Pattern ──────────────────────────────────────────────────────────
    # No mechanical loads are applied. The only loading is the 2 mm settlement
    # at node E, which is handled via Node.set_settlement() above and applied
    # automatically by the solver's K_fs correction in assemble_F().
    pat = LoadPattern(1, "Settlement_2mm_at_E")
    model.add_load_pattern(pat)   # empty pattern (required so solver runs)

    return model


if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    model = solve_structure_a()
    model.analyze()

    # ── Print results ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  CE 4011 – Assignment #4  |  Structure A")
    print("  Concrete Frame (ABCD + BE) + Steel Truss (FC) + Support Settlement")
    print("=" * 70)
    print(f"\n  Settlement at E  : uy = -2 mm")
    print(f"\n  Concrete section : 50 × 50 cm²")
    print(f"    A = {0.50**2:.4f} m²    I = {0.50**4/12:.6f} m⁴")
    print(f"\n  Steel pipe section : ∅30 mm × t 1 mm")
    A_pipe = math.pi / 4.0 * (0.030**2 - 0.028**2)
    print(f"    A = {A_pipe:.6e} m²")
    model.print_results()

    # ── Equilibrium check ─────────────────────────────────────────────────────
    Fx_sum = sum(model.nodes[nid].reactions[0]
                 for nid in model.nodes if any(model.nodes[nid].restraints))
    Fy_sum = sum(model.nodes[nid].reactions[1]
                 for nid in model.nodes if any(model.nodes[nid].restraints))
    print(f"Global equilibrium check (should be ≈ 0):")
    print(f"  ΣFx = {Fx_sum:.4f} kN")
    print(f"  ΣFy = {Fy_sum:.4f} kN")
