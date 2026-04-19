"""
CE 4011 – Assignment #4
Structure B Analysis
====================

Geometry  (A = origin at (0, 0) per problem statement)
-------------------------------------------------------
  Node 1 : A = ( 0,  0)   Fixed support
  Node 2 : B = ( 7,  0)   Free junction
  Node 3 : C = (16,  0)   Pin support
  Node 4 : D = ( 3, -8)   Fixed support (truss-only node -> rz = True)
  Node 5 : E = (13, -8)   Fixed support (truss-only node -> rz = True)

Elements
--------
  1 : Frame A→B   Concrete, 40 × 80 cm²,  α = 8 × 10⁻⁶ /°C
  2 : Frame B→C   Concrete, 40 × 80 cm²,  α = 8 × 10⁻⁶ /°C
  3 : Truss B→D   Steel pipe ∅30 × t1 mm, α = 1.2 × 10⁻⁵ /°C
  4 : Truss B→E   Steel pipe ∅30 × t1 mm, α = 1.2 × 10⁻⁵ /°C

Thermal Loading
---------------
  The bottom of ABC and the truss members are heated.
  Temperature difference (T_bottom − T_top) = +50 °C everywhere.

  Concrete beam ABC:
    • T_bottom = +50 °C,  T_top = 0 °C
    • dT_axial    = (T_bottom + T_top)/2 = +25 °C  (average → axial expansion)
    • dT_gradient = T_bottom − T_top     = +50 °C  (gradient → thermal bending)

  Steel trusses BD and BE (uniform cross-section, no bending):
    • The whole cross-section is at +50 °C
    • dT_axial    = +50 °C
    • dT_gradient =   0 °C  (trusses cannot carry moment)

Material properties
-------------------
  Concrete : E = 30 000 MPa = 3.0 × 10⁷ kPa,  α = 8.0 × 10⁻⁶ /°C
  Steel    : E = 200 000 MPa = 2.0 × 10⁸ kPa,  α = 1.2 × 10⁻⁵ /°C
"""

import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from structural_model import (
    StructuralModel, Material, Section, Node,
    Frame, Truss, LoadPattern, ThermalLoad,
)


def solve_structure_b() -> StructuralModel:
    """Build and return the analysed Structure B model."""
    model = StructuralModel()

    # ── Materials ─────────────────────────────────────────────────────────────
    # Concrete: E = 30 GPa,  α = 8 × 10⁻⁶ /°C,  G ≈ 12.5 GPa (ν ≈ 0.20)
    mat_conc = Material(1, "Concrete_30GPa", E=3.0e7, G=1.25e7, alpha=8.0e-6)

    # Steel: E = 200 GPa,  α = 1.2 × 10⁻⁵ /°C
    mat_steel = Material(2, "Steel_200GPa", E=2.0e8, G=7.7e7, alpha=1.2e-5)

    model.add_material(mat_conc)
    model.add_material(mat_steel)

    # ── Cross-Sections ────────────────────────────────────────────────────────
    # Concrete 40 × 80 cm²  (width = 0.40 m, depth = 0.80 m)
    #   A = 0.40 × 0.80 = 0.32 m²
    #   I = 0.40 × (0.80)³ / 12 = 0.017067 m⁴
    #   h = 0.80 m  (section depth in bending direction for thermal gradient)
    A_conc = 0.40 * 0.80
    I_conc = 0.40 * 0.80**3 / 12.0
    sec_conc = Section(1, "Concrete_40x80", A=A_conc, I=I_conc, h=0.80)

    # Steel pipe  ∅_o = 30 mm, t = 1 mm  →  ∅_i = 28 mm
    #   A = π/4 × (0.03² − 0.028²) ≈ 9.111 × 10⁻⁵ m²
    d_o = 0.030
    d_i = 0.028
    A_pipe = math.pi / 4.0 * (d_o**2 - d_i**2)
    sec_pipe = Section(2, "SteelPipe_30x1", A=A_pipe, I=0.0, h=d_o)

    model.add_section(sec_conc)
    model.add_section(sec_pipe)

    # ── Nodes ─────────────────────────────────────────────────────────────────
    # A: fixed support (left end of concrete beam)
    nA = Node(1, (0.0,  0.0, 0.0), name="A")
    nA.set_restraints(True, True, True)   # Fixed: Ux, Uy, Rz fixed

    nB = Node(2, (7.0,  0.0, 0.0), name="B")   # Junction: frame + trusses (free)

    # C: pin support (right end of concrete beam)
    nC = Node(3, (16.0, 0.0, 0.0), name="C")
    nC.set_restraints(True, True, False)   # Pin: Ux, Uy fixed; Rz free

    # Truss-only nodes (D, E): fixed supports.
    # The rz=True restraint is required because truss members carry no moment,
    # which would otherwise leave the rotational stiffness at D and E as zero
    # and cause a singular stiffness matrix.
    nD = Node(4, (3.0, -8.0, 0.0), name="D")
    nD.set_restraints(True, True, True)   # Fixed

    nE = Node(5, (13.0, -8.0, 0.0), name="E")
    nE.set_restraints(True, True, True)   # Fixed

    for n in (nA, nB, nC, nD, nE):
        model.add_node(n)

    # ── Elements ──────────────────────────────────────────────────────────────
    # Concrete frame: A → B → C
    e_AB = Frame(1, "AB", 1, 2, 1, 1)   # A → B, concrete
    e_BC = Frame(2, "BC", 2, 3, 1, 1)   # B → C, concrete

    # Steel trusses: B → D and B → E
    e_BD = Truss(3, "BD", 2, 4, 2, 2)   # B → D, steel pipe
    e_BE = Truss(4, "BE", 2, 5, 2, 2)   # B → E, steel pipe

    for e in (e_AB, e_BC, e_BD, e_BE):
        model.add_element(e)

    # ── Thermal Load Pattern ──────────────────────────────────────────────────
    pat = LoadPattern(1, "Thermal_50C")

    # Concrete beam AB (element 1):
    pat.add_member_load(ThermalLoad(1, dT_axial=25.0, dT_gradient=50.0))

    # Concrete beam BC (element 2):
    pat.add_member_load(ThermalLoad(2, dT_axial=25.0, dT_gradient=50.0))

    # Steel truss BD (element 3): uniform heating, no bending gradient
    pat.add_member_load(ThermalLoad(3, dT_axial=50.0, dT_gradient=0.0))

    # Steel truss BE (element 4): uniform heating, no bending gradient
    pat.add_member_load(ThermalLoad(4, dT_axial=50.0, dT_gradient=0.0))

    model.add_load_pattern(pat)

    return model


if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    model = solve_structure_b()
    model.analyze()

    # ── Geometry details ──────────────────────────────────────────────────────
    A_pipe = math.pi / 4.0 * (0.030**2 - 0.028**2)
    L_BD = math.hypot(7.0 - 3.0,  0.0 - (-8.0))
    L_BE = math.hypot(7.0 - 13.0, 0.0 - (-8.0))

    print("\n" + "=" * 70)
    print("  CE 4011 – Assignment #4  |  Structure B")
    print("  Concrete Frame (ABC) + Steel Trusses (BD, BE) + Thermal Loading")
    print("=" * 70)
    print(f"\n  Thermal loading :")
    print(f"    ABC beam  : dT_axial = +25 °C,  dT_gradient = +50 °C")
    print(f"    BD truss  : dT_axial = +50 °C  (L = {L_BD:.4f} m)")
    print(f"    BE truss  : dT_axial = +50 °C  (L = {L_BE:.4f} m)")
    print(f"\n  Concrete section (40 × 80 cm²):")
    print(f"    A = {0.40*0.80:.4f} m²    I = {0.40*0.80**3/12:.6f} m⁴    h = 0.80 m")
    print(f"\n  Steel pipe section (∅30 mm × t 1 mm):")
    print(f"    A = {A_pipe:.6e} m²")
    model.print_results()

    # ── Equilibrium check ─────────────────────────────────────────────────────
    Fx_sum = sum(model.nodes[nid].reactions[0]
                 for nid in model.nodes if any(model.nodes[nid].restraints))
    Fy_sum = sum(model.nodes[nid].reactions[1]
                 for nid in model.nodes if any(model.nodes[nid].restraints))
    print(f"Global equilibrium check (should be ~0 for self-equilibrating thermal):")
    print(f"  Sum_Fx = {Fx_sum:.4f} kN")
    print(f"  Sum_Fy = {Fy_sum:.4f} kN")
