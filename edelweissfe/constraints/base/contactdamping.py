#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#  ---------------------------------------------------------------------
#
#  _____    _      _              _         _____ _____
# | ____|__| | ___| |_      _____(_)___ ___|  ___| ____|
# |  _| / _` |/ _ \ \ \ /\ / / _ \ / __/ __| |_  |  _|
# | |__| (_| |  __/ |\ V  V /  __/ \__ \__ \  _| | |___
# |_____\__,_|\___|_| \_/\_/ \___|_|___/___/_|   |_____|
#
#
#  Unit of Strength of Materials and Structural Analysis
#  University of Innsbruck,
#  2017 - today
#
#  Manuel Hradsky manuel.hradsky@uibk.ac.at
#
#  This file is part of EdelweissFE.
#
#  This library is free software; you can redistribute it and/or
#  modify it under the terms of the GNU Lesser General Public
#  License as published by the Free Software Foundation; either
#  version 2.1 of the License, or (at your option) any later version.
#
#  The full text of the license can be found in the file LICENSE.md at
#  the top level directory of EdelweissFE.
#  ---------------------------------------------------------------------
"""
Viscous contact damping of the penalty contact constraints under explicit time integration.

A penalty contact point is a spring between the slave and the master surface. Integrated explicitly
it is an undamped oscillator whose period is a few time increments, and every disturbance of the
contact -- a slave node crossing master facets of a non-conforming mesh, an impact, a lift-off --
leaves it ringing. The ringing pressure is then averaged down by the Coulomb cone, which clips the
traction whenever the pressure dips. A small viscous damper in parallel to the normal spring removes
this high-frequency content, as Abaqus/Explicit and LS-DYNA do by default:

* Abaqus Interactions Guide 2026x, "Contact Damping": the damping force is
  ``f_vd = mu_0 sqrt(4 m k_c) v_rel`` with ``mu_0`` the fraction of critical damping, ``m`` the nodal
  mass, ``k_c`` the nodal contact stiffness and ``v_rel`` the rate of relative motion of the surfaces;
  it acts only while the surfaces are in contact, and "softened kinematic contact and all penalty
  contact will have default damping in the form of a critical damping fraction with mu_0 = 0.03".
* LS-DYNA Theory Manual R16, Section 30.11, Eq. 30.47: the damping is given "as a percentage of
  critical, 2 m omega", with ``omega = sqrt(k (m_t + m_r) / (m_t m_r))`` and ``m = min(m_t, m_r)``,
  ``m_t`` the mass of the tracked (slave) node and ``m_r`` the mass of the reference segment
  "interpolated from the reference nodes ... using the basis functions evaluated at the contact
  point".

Implemented is the LS-DYNA form, which contains the Abaqus one as the limit of a heavy master
(``m_r >> m_t`` gives ``2 m_t omega = sqrt(4 m_t k)``); Abaqus only names "the nodal mass", so this
reading of its ``m`` as the slave mass is this implementation's. Unlike Abaqus/Explicit, whose default
tangent fraction 1.0 damps the elastic slip rate as well, the damper here acts in the normal direction
only. The damping coefficient of a contact point is

    c = zeta * 2 min(m_t, m_r) sqrt(k (m_t + m_r) / (m_t m_r)) * s

with ``zeta`` the ``contactDamping`` option, ``k`` the current normal stiffness of the point
``d f_n / d g``, and ``s`` the share of its slave node(s) the point stands for: 1 for a node-based
point (node-to-surface, mortar), ``J_q / A_t`` for a quadrature point of the integrated
formulation, whose stiffness is the fraction ``J_q / A_t`` of the stiffness of the slave node it is
interpolated from (``A_t`` the interpolated slave nodal area). With ``a`` the gradient of the point's
gap -- ``u_rel,n = a . u``, the normal relative displacement -- the residual contribution of the damping
force is

    P += c (a . dU / dt) a

i.e. the force on the nodes opposes the normal relative velocity ``v_rel = a . dU / dt`` of the increment. It acts only
on closed points and only under explicit integration: the implicit solvers here are quasi-static,
where a velocity has no meaning.

The nodal masses are the unfolded lumped masses the explicit solver hands the constraints at every
build of its equation system
(:meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.setLumpedMassForExplicitDynamics`).
"""

import numpy as np

from edelweissfe.utils.schema import schemaField

#: The default fraction of critical damping under explicit integration: Abaqus Interactions Guide
#: 2026x, "Contact Damping", for all penalty contact in Abaqus/Explicit.
DEFAULT_CONTACT_DAMPING = 0.03


def contactDampingField():
    """The schema field ``contactDamping``, documented once."""

    return schemaField(
        description=(
            "The viscous damping of the normal contact spring under explicit time integration, as a fraction "
            "of critical damping (see edelweissfe.constraints.base.contactdamping): a damper in parallel to the "
            "penalty spring of every closed contact point, with the critical damping of LS-DYNA Theory Manual R16, "
            "Eq. 30.47 from the slave and the interpolated master nodal masses. It removes the ringing of "
            "the undamped penalty spring, which the Coulomb cone otherwise averages into a too-low frictional "
            "resistance. Not given: 0.03 under explicit integration, the default of Abaqus/Explicit for "
            'penalty contact (Abaqus Interactions Guide 2026x, "Contact Damping"). 0 switches it off. The '
            "implicit solvers are quasi-static and refuse a positive value."
        ),
        dtype=float,
        default=None,
    )


def criticalDampingCoefficient(
    stiffness: np.ndarray | float,
    trackedMass: np.ndarray | float,
    referenceMass: np.ndarray | float,
) -> np.ndarray:
    """The critical damping ``2 min(m_t, m_r) omega`` of a contact spring of stiffness ``k`` between a
    tracked mass ``m_t`` and a reference mass ``m_r``, ``omega = sqrt(k (m_t + m_r) / (m_t m_r))``
    (LS-DYNA Theory Manual R16, Eq. 30.47). Zero where the stiffness or either mass is not positive.
    Works element-wise on arrays."""

    k = np.asarray(stiffness, dtype=float)
    mT = np.asarray(trackedMass, dtype=float)
    mR = np.asarray(referenceMass, dtype=float)
    valid = (k > 0.0) & (mT > 0.0) & (mR > 0.0)
    result = np.zeros(np.broadcast(k, mT, mR).shape)
    if np.any(valid):
        kv, tv, rv = np.broadcast_arrays(k, mT, mR)
        kv, tv, rv = kv[valid], tv[valid], rv[valid]
        result[valid] = 2.0 * np.minimum(tv, rv) * np.sqrt(kv * (tv + rv) / (tv * rv))
    return result


class ExplicitContactDamping:
    """Mixin for a penalty contact constraint with the ``contactDamping`` option.

    The constraint calls :meth:`_initContactDamping` with the option value in its constructor, asks
    :meth:`_dampingRatio` for the fraction of critical damping of the current evaluation, and looks up
    nodal masses with :meth:`_nodalMass`. It must provide ``self.name`` and ``self.nodes``, and its
    degrees of freedom must be the displacement components of ``self.nodes`` in order.
    """

    def _initContactDamping(self, contactDamping: float | None, default: float = DEFAULT_CONTACT_DAMPING):
        """Keep the option ``contactDamping``, and the fraction of critical damping under explicit integration where it
        is not given: :data:`DEFAULT_CONTACT_DAMPING` by default, as Abaqus/Explicit."""

        if contactDamping is not None and contactDamping < 0.0:
            raise ValueError(f"Constraint '{self.name}': contactDamping must not be negative.")
        self._contactDamping = contactDamping
        self._defaultContactDamping = default
        #: The unfolded lumped mass of each node of the constraint, from the explicit solver.
        self._massOfNode = {}

    def setLumpedMassForExplicitDynamics(self, lumpedMass: np.ndarray):
        """Keep the lumped mass of every node of the current footprint, for the damping coefficient.

        Kept per node rather than per degree of freedom: the footprint follows the contact search, and
        a node keeps its mass however the constraint's degrees of freedom are laid out."""

        nodes = self.nodes
        if not len(nodes):
            return
        masses = np.asarray(lumpedMass, dtype=float).reshape((len(nodes), -1))
        for node, mass in zip(nodes, masses[:, 0]):
            self._massOfNode[node] = float(mass)

    def _dampingRatio(self, explicit: bool) -> float:
        """The fraction of critical damping of the current evaluation: the option, or its explicit
        default; a positive value under implicit integration is refused."""

        if not explicit:
            if self._contactDamping is not None and self._contactDamping > 0.0:
                raise ValueError(
                    f"Constraint '{self.name}': contactDamping acts on the velocity of an explicit time "
                    "increment and is not available under the (quasi-static) implicit solvers. Remove it, or "
                    "set it to 0."
                )
            return 0.0
        if not self._massOfNode:
            return 0.0
        return self._defaultContactDamping if self._contactDamping is None else self._contactDamping

    def _nodalMass(self, node) -> float:
        """The lumped mass of ``node``, 0 if the explicit solver has not reported it."""

        return self._massOfNode.get(node, 0.0)
