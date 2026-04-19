"""
CE 4011 – Assignment #4
Test Suite
==========
Q1 requires: at least 2 unit tests + 2 integration/interface tests
demonstrating that the newly added capabilities work correctly.

Newly Added Capabilities:
  a) Thermal loading  (uniform ΔT + gradient)  — extended from Assignment #3
  b) Support settlements                        — added in Assignment #4

Unit Tests
----------
  1. test_thermal_axial_restrained_bar
       A bar fixed at both ends is heated uniformly by ΔT.
       Analytical result: N = EA·α·ΔT.

  2. test_settlement_fixed_fixed_beam
       A fixed-fixed beam with a prescribed downward settlement δ at the
       right end (no mechanical loads).
       Analytical results (classical mechanics):
           V = 12EI·δ/L³  and  M = 6EI·δ/L²

Integration / Interface Tests
------------------------------
  3. test_thermal_gradient_roller_beam
       A beam fixed at left, roller at right, subjected to a thermal
       gradient ΔTg (T_bottom − T_top).
       Analytical roller reaction: R = 3·EI·α·ΔTg / (2·h·L)

  4. test_structure_a_global_equilibrium
       Run the full Structure A model (settlement problem).
       Verify global equilibrium: ΣFx ≈ 0 and ΣFy ≈ 0.
       Since no external loads are applied, the support reactions must
       be self-equilibrating (produced entirely by the induced settlement
       forces within the indeterminate structure).

Run with:
    cd Assignment4
    python -m pytest test_assignment4.py -v
"""

import math
import sys
import os

# Allow running from any working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from structural_model import (
    StructuralModel, Material, Section, Node,
    Frame, LoadPattern, ThermalLoad,
)


# =============================================================================
# UNIT TEST 1 – Thermal axial force in a fully restrained bar
# =============================================================================

def test_thermal_axial_restrained_bar():
    """
    Unit test – Thermal Load (axial component).

    A single Frame member clamped at both ends is given a uniform temperature
    rise ΔT.  Because both ends are fully fixed, no deformation can occur.
    The axial stress is entirely thermal:

        N = EA · α · ΔT  (compression)

    Test checks:
        |N_member| ≈ EA · α · ΔT  within 0.1 kN.
    """
    E     = 200.0e6   # kPa
    A     = 0.01      # m²
    alpha = 1.2e-5    # /°C
    L     = 5.0       # m
    dT    = 30.0      # °C

    model = StructuralModel()
    model.add_material(Material(1, "Steel", E=E, G=77.0e6, alpha=alpha))
    model.add_section(Section(1, "Bar", A=A, I=1.0e-6, h=0.1))

    n1 = Node(1, (0.0, 0.0, 0.0))
    n1.set_restraints(True, True, True)
    n2 = Node(2, (L, 0.0, 0.0))
    n2.set_restraints(True, True, True)

    model.add_node(n1)
    model.add_node(n2)
    model.add_element(Frame(1, "Bar", 1, 2, 1, 1))

    pat = LoadPattern(1, "Thermal")
    pat.add_member_load(ThermalLoad(1, dT_axial=dT, dT_gradient=0.0))
    model.add_load_pattern(pat)

    model.analyze()

    N_expected = E * A * alpha * dT   # kN
    Ni = model.elements[1].end_forces["Ni"]

    assert abs(abs(Ni) - N_expected) < 0.1, (
        f"Axial force |Ni| = {abs(Ni):.4f} kN, expected {N_expected:.4f} kN "
        f"(EA·α·ΔT)"
    )
    print(f"  [PASS] test_thermal_axial_restrained_bar:  |N| = {abs(Ni):.2f} kN "
          f"(expected {N_expected:.2f} kN)")


# =============================================================================
# UNIT TEST 2 – Support settlement in a fixed-fixed beam
# =============================================================================

def test_settlement_fixed_fixed_beam():
    """
    Unit test – Support Settlement.

    A horizontal Frame element is clamped at both ends.  The right end
    is given a prescribed downward displacement δ (no external loads).

    Classical mechanics gives:
        Shear  V = 12EI·δ / L³
        Moment M =  6EI·δ / L²

    Both reactions at the left support are checked:
        |Fy at node 1| ≈ V  within 0.5 kN
        |Mz at node 1| ≈ M  within 0.5 kN.m
    """
    E     = 200.0e6   # kPa
    I     = 1.0e-4    # m⁴
    L     = 4.0       # m
    delta = 0.012     # m (12 mm downward settlement)

    model = StructuralModel()
    model.add_material(Material(1, "Steel", E=E, G=77.0e6))
    model.add_section(Section(1, "Beam", A=0.01, I=I, h=0.2))

    n1 = Node(1, (0.0, 0.0, 0.0))
    n1.set_restraints(True, True, True)        # Fixed at left

    n2 = Node(2, (L, 0.0, 0.0))
    n2.set_restraints(True, True, True)        # Fixed at right
    n2.set_settlement(uy=-delta)               # 12 mm downward

    model.add_node(n1)
    model.add_node(n2)
    model.add_element(Frame(1, "Beam", 1, 2, 1, 1))

    # Empty load pattern (no mechanical loads)
    model.add_load_pattern(LoadPattern(1, "Settlement"))

    model.analyze()

    V_expected = 12.0 * E * I * delta / L**3
    M_expected =  6.0 * E * I * delta / L**2

    Fy_left = model.nodes[1].reactions[1]   # kN
    Mz_left = model.nodes[1].reactions[2]   # kN.m

    assert abs(abs(Fy_left) - V_expected) < 0.5, (
        f"Shear at left: {Fy_left:.4f} kN, expected ±{V_expected:.4f} kN"
    )
    assert abs(abs(Mz_left) - M_expected) < 0.5, (
        f"Moment at left: {Mz_left:.4f} kN.m, expected ±{M_expected:.4f} kN.m"
    )
    print(f"  [PASS] test_settlement_fixed_fixed_beam:  "
          f"V = {abs(Fy_left):.2f} kN (exp. {V_expected:.2f}),  "
          f"M = {abs(Mz_left):.2f} kN.m (exp. {M_expected:.2f})")


# =============================================================================
# INTEGRATION TEST 3 – Thermal gradient on a fixed-roller beam
# =============================================================================

def test_thermal_gradient_roller_beam():
    """
    Integration test – Thermal Loading (gradient component) end-to-end.

    A horizontal Frame member:
        Node 1 (i) : Fixed   (Ux=T, Uy=T, Rz=T)
        Node 2 (j) : Roller  (Ux=F, Uy=T, Rz=F)

    Under thermal gradient ΔTg = T_bottom − T_top the beam tends to arch.
    The roller at j provides a vertical support reaction.

    Analytical result (from the partitioned stiffness method):
        R_roller = 3 · EI · α · ΔTg / (2 · h · L)

    Test checks:
        |Fy at roller| ≈ R_analytical  within 1.0 kN.

    This test validates the complete analysis pipeline (model setup,
    FEF computation, stiffness assembly, solve, reaction extraction)
    for thermal gradient loading.
    """
    E     = 30.0e6    # kPa (concrete)
    I     = 0.005208  # m⁴  (50×50 cm²)
    alpha = 1.0e-5    # /°C
    h     = 0.50      # m   (section depth)
    L     = 6.0       # m
    dTg   = 20.0      # °C  (T_bottom − T_top)

    model = StructuralModel()
    model.add_material(Material(1, "Concrete", E=E, G=12.5e6, alpha=alpha))
    model.add_section(Section(1, "50x50", A=0.25, I=I, h=h))

    n1 = Node(1, (0.0, 0.0, 0.0))
    n1.set_restraints(True, True, True)     # Fixed

    n2 = Node(2, (L, 0.0, 0.0))
    n2.set_restraints(False, True, False)   # Roller (Uy only restrained)

    model.add_node(n1)
    model.add_node(n2)
    model.add_element(Frame(1, "Beam", 1, 2, 1, 1))

    pat = LoadPattern(1, "Thermal")
    pat.add_member_load(ThermalLoad(1, dT_axial=0.0, dT_gradient=dTg))
    model.add_load_pattern(pat)

    model.analyze()

    # Analytical: R = 3·M_T / (2L)  where  M_T = EI·α·ΔTg / h
    M_T          = E * I * alpha * dTg / h
    R_analytical = 3.0 * M_T / (2.0 * L)

    R_computed = model.nodes[2].reactions[1]   # Fy at roller

    assert abs(abs(R_computed) - R_analytical) < 1.0, (
        f"Roller reaction {R_computed:.4f} kN, expected ±{R_analytical:.4f} kN"
    )
    print(f"  [PASS] test_thermal_gradient_roller_beam:  "
          f"|R_roller| = {abs(R_computed):.4f} kN (exp. {R_analytical:.4f} kN)")


# =============================================================================
# INTEGRATION TEST 4 – Structure A global equilibrium
# =============================================================================

def test_structure_a_global_equilibrium():
    """
    Integration test – Structure A full pipeline + global equilibrium.

    Imports and analyses the complete Structure A model (frame + truss +
    support settlement).  Because no external mechanical loads are applied,
    the sum of all support reactions must satisfy equilibrium:

        ΣFx ≈ 0    ΣFy ≈ 0

    This validates that the settlement correction (K_fs · u_s) is correctly
    propagated through the full analysis pipeline.
    """
    from structure_a4 import solve_structure_a

    model = solve_structure_a()
    model.analyze()

    support_nodes = [nid for nid in model.nodes if any(model.nodes[nid].restraints)]
    Fx_sum = sum(model.nodes[nid].reactions[0] for nid in support_nodes)
    Fy_sum = sum(model.nodes[nid].reactions[1] for nid in support_nodes)

    assert abs(Fx_sum) < 0.5, (
        f"Global ΣFx = {Fx_sum:.4f} kN ≠ 0  (equilibrium violated)"
    )
    assert abs(Fy_sum) < 0.5, (
        f"Global ΣFy = {Fy_sum:.4f} kN ≠ 0  (equilibrium violated)"
    )
    print(f"  [PASS] test_structure_a_global_equilibrium:  "
          f"SumFx = {Fx_sum:.4f} kN,  SumFy = {Fy_sum:.4f} kN  (~0 OK)")


# =============================================================================
# Manual runner (no pytest needed)
# =============================================================================

if __name__ == "__main__":
    tests = [
        test_thermal_axial_restrained_bar,
        test_settlement_fixed_fixed_beam,
        test_thermal_gradient_roller_beam,
        test_structure_a_global_equilibrium,
    ]

    print("\n" + "=" * 60)
    print("  CE 4011 – Assignment #4  |  Test Suite")
    print("=" * 60)

    passed = 0
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except AssertionError as err:
            print(f"  [FAIL] {test_fn.__name__}: {err}")
        except Exception as err:
            print(f"  [ERROR] {test_fn.__name__}: {type(err).__name__}: {err}")

    print("=" * 60)
    print(f"  Results: {passed}/{len(tests)} tests passed")
    print("=" * 60)
