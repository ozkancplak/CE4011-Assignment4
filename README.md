# CE 4011 - Assignment #4
**Structural Analysis Software Development**

This directory contains the Python-based structural analysis program developed for Assignment #4. The software uses the Direct Stiffness Method to analyze 2D Frame and Truss structures, with extended support for:

- **Thermal Loading** (axial expansion and thermal gradients causing bending)
- **Support Settlements** (prescribed displacements at restrained nodes)
- Internal moment releases (hinges)
- Point loads and uniformly distributed loads

## Included Files

- `structural_model.py`: The object-oriented data model (Node, Element, Material, Load Pattern classes). Contains the logic for the `Node.set_settlement()` method.
- `matrix_solver.py`: The numerical solver engine. It assembles the global stiffness matrix and equivalent nodal loads, and includes the $K_{fs} \cdot u_s$ correction for support settlements.
- `structure_a4.py`: The script that defines and analyzes **Structure A** (Concrete frame + steel truss + 2mm support settlement).
- `structure_b4.py`: The script that defines and analyzes **Structure B** (Concrete frame + steel trusses + +50°C thermal loading and gradient).
- `test_assignment4.py`: An automated test suite demonstrating component and integration testing.

---

## How to Run the Code

### Requirements
- Python 3.7 or higher
- `numpy` library (`pip install numpy`)
- *(Optional)* `pytest` library for running the test suite via CLI.

### Running the Structural Analyses

Open your terminal or command prompt in this directory, and run the following commands:

**For Structure A (Support Settlement Analysis):**
```bash
python -X utf8 structure_a4.py
```
*(Note: The `-X utf8` flag ensures Windows correctly renders special Unicode characters used in the terminal printouts e.g. "Σ")*

**For Structure B (Thermal Load Analysis):**
```bash
python -X utf8 structure_b4.py
```

### Running the Automated Tests

The code comes with 4 automated tests ensuring robustness of the thermal and settlement implementations. 

Run them natively via Python:
```bash
python -X utf8 test_assignment4.py
```

Or, if you have `pytest` installed, run:
```bash
python -m pytest test_assignment4.py -v
```

---

## Technical Highlights

### Support Settlement Implementation
Support settlements are modeled as non-zero prescribed displacements at restrained DOFs. Rather than adding extra DOFs into the stiffness matrix, the Direct Stiffness Method solves the partitioned equation:
$K_{ff} \cdot u_f = F_f - K_{fs} \cdot u_s$

The calculation $F_{eff} = F_{applied} - K_{fs} \cdot u_s$ is automatically handled directly in `matrix_solver.py` via the `assemble_F()` method. The results accurately produce self-equilibrating internal forces strictly from the imposed settlement.
