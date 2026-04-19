"""
CE 4011 - Structural Analysis Software Development
Assignment #4

matrix_solver.py
-----------------
Direct Stiffness Method (DSM) numerical engine.

Key capabilities (improvements over Assignment #3):
  1. Moment releases (internal hinges) at either element end
  2. Uniformly Distributed Load (UDL) via Fixed-End Forces (FEF) superposition
  3. Point loads on members via FEF superposition
  4. Thermal loading: axial (uniform ΔT) and gradient (T_bottom - T_top)
  5. Support settlements via K_fs * u_s correction
     -> The partitioned equation  K_ff * u_f = F_f - K_fs * u_s  is solved,
        where u_s contains the prescribed non-zero displacements at restrained
        DOFs (set via Node.set_settlement()).

Design Decision - Support Settlement Implementation:
  Rather than expanding K to include all DOFs (which would require a major
  refactor), we keep the existing free-DOF-only K_global (= K_ff) and add a
  pre-processing correction to the load vector:
      F_eff = F_applied - K_fs @ u_s
  This is equivalent to the standard partitioned DSM and requires only two
  extra loops: one in assemble_F() and one in calculate_reactions().

Coordinate convention:
    Global : X right, Y up
    Local  : x along member axis (i->j), y perpendicular (90 deg CCW)

Units (assumed consistent throughout):
    Length [m],  Force [kN],  Moment [kN.m]
"""

import numpy as np
import math


class MatrixSolver:
    """
    Implements the Direct Stiffness Method for 2D frame/truss structures.

    Workflow (called by StructuralModel.analyze()):
        solver = MatrixSolver(model)
        solver.number_dofs()
        solver.assemble_K()
        solver.assemble_F()
        solver.solve_for_u()
        solver.calculate_reactions()
    """

    def __init__(self, model):
        self.model      = model
        self.total_dofs = 0
        self.K_global   = None   # (n×n) global stiffness matrix (free DOFs only)
        self.F_global   = None   # (n,)  global load vector
        self.u_global   = None   # (n,)  global displacement vector

        # Fixed-end force cache: {element_id: np.array(6,) in LOCAL coords}
        self._fef_local: dict = {}

    # =========================================================================
    # STEP 1 - DOF numbering
    # =========================================================================

    def number_dofs(self) -> int:
        """
        Assign a unique sequential index to every *free* DOF in the model.
        Restrained DOFs receive index -1.

        Returns:
            total_dofs : Number of free (active) DOFs
        """
        counter = 0
        for node_id in sorted(self.model.nodes):
            node = self.model.nodes[node_id]
            dofs = [-1, -1, -1]
            for i in range(3):
                if not node.restraints[i]:   # free -> assign
                    dofs[i] = counter
                    counter += 1
            node.dof_numbers = tuple(dofs)

        self.total_dofs = counter
        self.K_global   = np.zeros((counter, counter))
        self.F_global   = np.zeros(counter)
        self.u_global   = np.zeros(counter)
        return counter

    # =========================================================================
    # STEP 2 - Element geometry & material helpers
    # =========================================================================

    def _element_geometry(self, element):
        """
        Compute length, direction cosines, and stiffness products for an element.

        Returns:
            L   : Member length  [m]
            c   : cos(theta) - direction cosine in X
            s   : sin(theta) - direction cosine in Y
            EA  : Axial stiffness  [kN]
            EI  : Bending stiffness [kN.m²]
        """
        ni  = self.model.nodes[element.node_i_id]
        nj  = self.model.nodes[element.node_j_id]
        sec = self.model.sections[element.section_id]
        mat = self.model.materials[element.material_id]

        dx = nj.xyz[0] - ni.xyz[0]
        dy = nj.xyz[1] - ni.xyz[1]
        L  = math.hypot(dx, dy)

        if L < 1e-12:
            raise ValueError(
                f"Element {element.id} ('{element.name}') has zero length. "
                "Check node coordinates."
            )

        c  = dx / L
        s  = dy / L
        EA = mat.E * sec.A
        EI = mat.E * sec.I
        return L, c, s, EA, EI

    def _transformation_matrix(self, c: float, s: float) -> np.ndarray:
        """
        Build the 6×6 coordinate transformation matrix T.

        {u_local} = T . {u_global}    (local = T * global)
        {k_global} = T^T . k_local . T
        """
        return np.array([
            [ c,  s,  0,  0,  0,  0],
            [-s,  c,  0,  0,  0,  0],
            [ 0,  0,  1,  0,  0,  0],
            [ 0,  0,  0,  c,  s,  0],
            [ 0,  0,  0, -s,  c,  0],
            [ 0,  0,  0,  0,  0,  1],
        ])

    # =========================================================================
    # STEP 2b - Local stiffness matrix (with moment release support)
    # =========================================================================

    def _local_stiffness(self, element) -> np.ndarray:
        """
        Return the 6×6 local stiffness matrix for an element.

        Frame element types:
            Type 0  Both ends rigid (standard frame member)
            Type 1  Hinge at node i  (release_i = True)
            Type 2  Hinge at node j  (release_j = True)
            Type 3  Hinges at both ends -> effectively pin-jointed (truss-like)

        Truss elements only have the axial EA/L block; all other entries = 0.

        DOF order: [u_i, v_i, theta_i, u_j, v_j, theta_j]
        """
        L, c, s, EA, EI = self._element_geometry(element)
        k = np.zeros((6, 6))

        # --- Axial terms (common to Frame and Truss) ---
        k[0, 0] =  EA / L;  k[0, 3] = -EA / L
        k[3, 0] = -EA / L;  k[3, 3] =  EA / L

        if element.isA() == "Truss":
            return k          # no bending contribution

        # --- Frame bending terms ---
        ri = getattr(element, "release_i", False)
        rj = getattr(element, "release_j", False)

        if not ri and not rj:
            # Standard (rigid both ends)
            k[1, 1] =  12 * EI / L**3;  k[1, 4] = -12 * EI / L**3
            k[4, 1] = -12 * EI / L**3;  k[4, 4] =  12 * EI / L**3

            k[1, 2] =   6 * EI / L**2;  k[2, 1] =   6 * EI / L**2
            k[1, 5] =   6 * EI / L**2;  k[5, 1] =   6 * EI / L**2

            k[2, 4] =  -6 * EI / L**2;  k[4, 2] =  -6 * EI / L**2
            k[4, 5] =  -6 * EI / L**2;  k[5, 4] =  -6 * EI / L**2

            k[2, 2] =   4 * EI / L;     k[5, 5] =   4 * EI / L
            k[2, 5] =   2 * EI / L;     k[5, 2] =   2 * EI / L

        elif ri and not rj:
            # Hinge at start node i (3EI formulation)
            k[1, 1] =  3 * EI / L**3;  k[1, 4] = -3 * EI / L**3
            k[4, 1] = -3 * EI / L**3;  k[4, 4] =  3 * EI / L**3

            k[1, 5] =  3 * EI / L**2;  k[5, 1] =  3 * EI / L**2
            k[4, 5] = -3 * EI / L**2;  k[5, 4] = -3 * EI / L**2

            k[5, 5] =  3 * EI / L

        elif not ri and rj:
            # Hinge at end node j (3EI formulation)
            k[1, 1] =  3 * EI / L**3;  k[1, 4] = -3 * EI / L**3
            k[4, 1] = -3 * EI / L**3;  k[4, 4] =  3 * EI / L**3

            k[1, 2] =  3 * EI / L**2;  k[2, 1] =  3 * EI / L**2
            k[2, 4] = -3 * EI / L**2;  k[4, 2] = -3 * EI / L**2

            k[2, 2] =  3 * EI / L

        else:
            # Hinges at both ends -> pin-pin beam (only axial stiffness)
            pass

        return k

    # =========================================================================
    # STEP 2c - Fixed-End Forces for member loads
    # =========================================================================

    def _compute_fixed_end_forces(self, element) -> np.ndarray:
        """
        Compute combined fixed-end forces (FEF) for all member loads on
        this element, in LOCAL coordinates.

        Returns:
            fef : np.array of shape (6,) in local DOF order
                  [N_i, V_i, M_i, N_j, V_j, M_j]
        """
        L, c, s, EA, EI = self._element_geometry(element)
        fef = np.zeros(6)

        for pat in self.model.load_patterns.values():
            for mload in pat.member_loads:
                if mload.element_id != element.id:
                    continue

                cls_name = type(mload).__name__

                if cls_name == "UniformlyDistributedLoad":
                    wy = mload.wy
                    ri = getattr(element, "release_i", False)
                    rj = getattr(element, "release_j", False)

                    if not ri and not rj:
                        fef[1] += wy * L / 2
                        fef[2] += wy * L**2 / 12
                        fef[4] += wy * L / 2
                        fef[5] -= wy * L**2 / 12

                    elif ri and not rj:
                        fef[1] += 3 * wy * L / 8
                        fef[2]  = 0.0
                        fef[4] += 5 * wy * L / 8
                        fef[5] += wy * L**2 / 8

                    elif not ri and rj:
                        fef[1] += 5 * wy * L / 8
                        fef[2] += wy * L**2 / 8
                        fef[4] += 3 * wy * L / 8
                        fef[5]  = 0.0

                    else:
                        fef[1] += wy * L / 2
                        fef[4] += wy * L / 2

                elif cls_name == "PointLoad":
                    a  = mload.distance
                    Py = mload.Py
                    Px = mload.Px
                    b  = L - a

                    if abs(Px) > 1e-15:
                        fef[0] += Px * b / L
                        fef[3] += Px * a / L

                    if abs(Py) > 1e-15:
                        ri = getattr(element, "release_i", False)
                        rj = getattr(element, "release_j", False)

                        if not ri and not rj:
                            fef[1] += Py * b**2 * (3*a + b) / L**3
                            fef[2] += Py * a    * b**2 / L**2
                            fef[4] += Py * a**2 * (a + 3*b) / L**3
                            fef[5] -= Py * a**2 * b    / L**2
                        else:
                            fef[1] += Py * b / L
                            fef[4] += Py * a / L

                elif cls_name == "ThermalLoad":
                    mat   = self.model.materials[element.material_id]
                    sec   = self.model.sections[element.section_id]
                    alpha = getattr(mat, 'alpha', 1.0e-5)
                    h     = getattr(sec, 'h', 0.1)

                    # 1. Axial FEF from uniform temperature change
                    if abs(mload.dT_axial) > 1e-15:
                        F_axial = EA * alpha * mload.dT_axial
                        fef[0] -= F_axial   # ENL pushes node i outward (-x local)
                        fef[3] += F_axial   # ENL pushes node j outward (+x local)

                    # 2. Thermal bending FEF from temperature gradient
                    # dT_gradient = T_bottom - T_top > 0 -> beam bows upward
                    if abs(mload.dT_gradient) > 1e-15 and element.isA() == "Frame":
                        if h > 1e-6:
                            M_thermal = EI * alpha * mload.dT_gradient / h

                            ri = getattr(element, "release_i", False)
                            rj = getattr(element, "release_j", False)

                            if not ri and not rj:
                                # Fixed-Fixed
                                fef[2] -= M_thermal
                                fef[5] += M_thermal
                            elif ri and not rj:
                                # Hinge at i (pinned-fixed)
                                fef[1] += 1.5 * M_thermal / L
                                fef[2]  = 0.0
                                fef[4] -= 1.5 * M_thermal / L
                                fef[5] += 1.5 * M_thermal
                            elif not ri and rj:
                                # Hinge at j (fixed-pinned)
                                fef[1] -= 1.5 * M_thermal / L
                                fef[2] -= 1.5 * M_thermal
                                fef[4] += 1.5 * M_thermal / L
                                fef[5]  = 0.0
                            else:
                                # Pin-Pin: no bending restraint -> no thermal moments
                                pass

        return fef

    # =========================================================================
    # STEP 3 - Assemble global stiffness matrix
    # =========================================================================

    def _pre_flight_checks(self):
        """
        Detect model problems that would make K singular BEFORE attempting solve().

        Checks:
            - Truss-only nodes without rotational restraint (rz must be fixed)

        Raises:
            RuntimeError with a descriptive message if issues are found.
        """
        node_elem_types: dict = {nid: set() for nid in self.model.nodes}

        for elem in self.model.elements.values():
            node_elem_types[elem.node_i_id].add(elem.isA())
            node_elem_types[elem.node_j_id].add(elem.isA())

        problem_nodes = []
        for nid, types in node_elem_types.items():
            node = self.model.nodes[nid]
            if types == {"Truss"} and not node.restraints[2]:
                problem_nodes.append(nid)

        if problem_nodes:
            sep = "=" * 65
            raise RuntimeError(
                f"\n{sep}\n"
                f"ERROR: TRUSS-ONLY NODE WITHOUT ROTATIONAL RESTRAINT\n"
                f"{sep}\n"
                f"The following nodes are connected ONLY to Truss elements\n"
                f"but have a FREE rotational DOF (rz). Since truss members\n"
                f"carry no moment, the rotational stiffness at these nodes is\n"
                f"zero, making the stiffness matrix SINGULAR.\n\n"
                f"Problem nodes: {problem_nodes}\n\n"
                f"Fix: add  node.set_restraints(..., rz=True)  for each node\n"
                f"listed above, or connect at least one Frame element.\n"
                f"{sep}"
            )

    def assemble_K(self):
        """
        Pre-check the model, then loop over elements to build K_global.
        Also caches each element's fixed-end forces for use in assemble_F()
        and calculate_reactions().
        """
        self._pre_flight_checks()
        self._fef_local.clear()

        for elem in self.model.elements.values():
            k_local = self._local_stiffness(elem)
            L, c, s, _, _ = self._element_geometry(elem)
            T = self._transformation_matrix(c, s)
            K_ele = T.T @ k_local @ T              # global element stiffness

            ni = self.model.nodes[elem.node_i_id]
            nj = self.model.nodes[elem.node_j_id]
            dofs = ni.dof_numbers + nj.dof_numbers  # 6-tuple of global DOF indices

            for i in range(6):
                gi = dofs[i]
                if gi == -1:
                    continue
                for j in range(6):
                    gj = dofs[j]
                    if gj == -1:
                        continue
                    self.K_global[gi, gj] += K_ele[i, j]

            # Cache FEFs (local) for later use
            self._fef_local[elem.id] = self._compute_fixed_end_forces(elem)

    # =========================================================================
    # STEP 4 - Assemble global load vector
    # =========================================================================

    def assemble_F(self):
        """
        Build F_global from:
            a) Nodal loads  (applied directly to free DOFs)
            b) Member loads (converted to equivalent nodal loads via FEF)
            c) Support settlement correction: F_eff -= K_fs @ u_s

        Design: The partitioned DSM equation is
                    K_ff * u_f = F_f - K_fs * u_s
        We absorb the  -K_fs @ u_s  term into F_global before solving so
        that the existing  np.linalg.solve(K_global, F_global)  remains valid.
        """
        # a) Nodal loads
        for pat in self.model.load_patterns.values():
            for nl in pat.nodal_loads:
                node   = self.model.nodes[nl.node_id]
                forces = [nl.Fx, nl.Fy, nl.Mz]
                for i in range(3):
                    gi = node.dof_numbers[i]
                    if gi != -1:
                        self.F_global[gi] += forces[i]

        # b) Member loads -> Equivalent Nodal Loads (ENL) via FEF
        for elem in self.model.elements.values():
            fef = self._fef_local.get(elem.id, np.zeros(6))
            if np.allclose(fef, 0.0):
                continue

            L, c, s, _, _ = self._element_geometry(elem)
            T              = self._transformation_matrix(c, s)
            fef_global     = T.T @ fef          # transform to global

            ni   = self.model.nodes[elem.node_i_id]
            nj   = self.model.nodes[elem.node_j_id]
            dofs = ni.dof_numbers + nj.dof_numbers

            for i in range(6):
                gi = dofs[i]
                if gi != -1:
                    self.F_global[gi] += fef_global[i]

        # c) Support settlement correction: F_eff -= K_fs @ u_s
        #
        # For each element, find pairs where row i is a FREE DOF and
        # column j is a RESTRAINED DOF with a prescribed (non-zero) value.
        # Contribution: F_global[gi] -= K_ele_global[i, j] * u_s[j]
        if self.total_dofs == 0:
            return   # nothing to correct

        for elem in self.model.elements.values():
            k_local  = self._local_stiffness(elem)
            L, c, s, _, _ = self._element_geometry(elem)
            T        = self._transformation_matrix(c, s)
            K_ele    = T.T @ k_local @ T   # 6×6 global element stiffness

            ni   = self.model.nodes[elem.node_i_id]
            nj   = self.model.nodes[elem.node_j_id]
            dofs = ni.dof_numbers + nj.dof_numbers   # 6-tuple

            # Map local 6-DOF indices to their Node and local-DOF index
            node_list  = (ni, ni, ni, nj, nj, nj)
            local_dofs = (0,  1,  2,  0,  1,  2 )

            for i in range(6):
                gi = dofs[i]
                if gi == -1:
                    continue   # skip restrained DOFs (row)
                for j in range(6):
                    if dofs[j] != -1:
                        continue   # only restrained DOFs contribute (column)
                    nd  = node_list[j]
                    ld  = local_dofs[j]
                    pds = nd.prescribed_displacements
                    pd  = pds[ld] if pds else None
                    if pd is not None and abs(pd) > 1e-15:
                        self.F_global[gi] -= K_ele[i, j] * pd

    # =========================================================================
    # STEP 5 - Solve K.u = F
    # =========================================================================

    def solve_for_u(self):
        """
        Solve the partitioned system of equations for free-DOF displacements,
        then distribute results (including prescribed settlements) to nodes.

        For settlement nodes, the prescribed displacement is applied directly
        to node.displacements even though those DOFs are restrained.

        Raises:
            RuntimeError : If K_global is singular (unstable structure).
        """
        if self.total_dofs > 0:
            try:
                cond_num = np.linalg.cond(self.K_global)
                if cond_num > 1e12:
                    raise np.linalg.LinAlgError(
                        "Matrix is computationally singular (condition number > 1e12)"
                    )
                self.u_global = np.linalg.solve(self.K_global, self.F_global)
            except np.linalg.LinAlgError:
                sep = "=" * 65
                raise RuntimeError(
                    f"\n{sep}\n"
                    f"ERROR: SINGULAR STIFFNESS MATRIX (UNSTABLE STRUCTURE)\n"
                    f"{sep}\n"
                    f"The global stiffness matrix K is singular and cannot be\n"
                    f"inverted. This means the structure has at least one\n"
                    f"rigid-body motion (mechanism) mode.\n\n"
                    f"Common causes:\n"
                    f"  1. Insufficient support conditions (not enough restraints)\n"
                    f"  2. Two or more disconnected sub-structures\n"
                    f"  3. Pure truss node lacking a rotational restraint (rz)\n"
                    f"  4. Two collinear truss bars meeting at an unrestrained node\n"
                    f"  5. All member releases create a mechanism\n\n"
                    f"{sep}"
                )

        # Distribute displacements to nodes.
        # For FREE DOFs   : take from u_global.
        # For RESTRAINED  : apply prescribed settlement (if any), else 0.
        for node in self.model.nodes.values():
            for i in range(3):
                gi = node.dof_numbers[i]
                if gi != -1:
                    node.displacements[i] = self.u_global[gi]
                else:
                    pds = node.prescribed_displacements
                    pd  = pds[i] if pds else None
                    node.displacements[i] = pd if pd is not None else 0.0

    # =========================================================================
    # STEP 6 - Member-end forces & support reactions
    # =========================================================================

    def calculate_reactions(self):
        """
        Back-calculate member-end forces in local coordinates, then
        accumulate restrained-node reactions.

        Settlement handling:
            For restrained DOFs that have a prescribed displacement (settlement),
            the known displacement is included in u_ele_global so that member
            forces reflect the correct deformed state.

        Member-end forces:
            f_local = k_local . (T . u_ele_global) - fef_local

        Reactions:
            Accumulated from element contributions at restrained nodes.
        """
        for elem in self.model.elements.values():
            k_local = self._local_stiffness(elem)
            L, c, s, _, _ = self._element_geometry(elem)
            T = self._transformation_matrix(c, s)

            ni   = self.model.nodes[elem.node_i_id]
            nj   = self.model.nodes[elem.node_j_id]
            dofs = ni.dof_numbers + nj.dof_numbers

            # Map local 6-DOF indices to their Node and local-DOF index
            node_list  = (ni, ni, ni, nj, nj, nj)
            local_dofs = (0,  1,  2,  0,  1,  2 )

            # Gather global displacements for this element's 6 DOFs.
            # For free DOFs: from solver result (u_global).
            # For restrained DOFs: use prescribed settlement if set, else 0.
            u_ele_global = np.zeros(6)
            for i in range(6):
                gi = dofs[i]
                if gi != -1:
                    u_ele_global[i] = self.u_global[gi]
                else:
                    nd  = node_list[i]
                    ld  = local_dofs[i]
                    pds = nd.prescribed_displacements
                    pd  = pds[ld] if pds else None
                    if pd is not None:
                        u_ele_global[i] = pd

            u_local = T @ u_ele_global
            f_local = k_local @ u_local

            # Subtract fixed-end forces -> TRUE member-end forces
            fef = self._fef_local.get(elem.id, np.zeros(6))
            f_local = f_local - fef

            if hasattr(elem, "end_forces"):
                elem.end_forces = {
                    "Ni": f_local[0], "Vi": f_local[1], "Mi": f_local[2],
                    "Nj": f_local[3], "Vj": f_local[4], "Mj": f_local[5],
                }

            # Accumulate reactions at restrained nodes
            f_global = T.T @ f_local
            for i in range(3):
                if ni.restraints[i]:
                    ni.reactions[i] += f_global[i]
            for i in range(3, 6):
                if nj.restraints[i - 3]:
                    nj.reactions[i - 3] += f_global[i]
