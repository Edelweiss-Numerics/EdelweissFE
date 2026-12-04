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
#  Paul Hofer Paul.Hofer@uibk.ac.at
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
The preload of a bolt, without a cut through its mesh: an axial eigenstrain in the shaft, whose magnitude is an unknown
of the system, determined such that the mean axial stress of the shaft reaches a target.

The shaft is an element set with its axis :math:`\\boldsymbol{n}`. The eigenstrain is a uniform shortening along the
axis, :math:`\\boldsymbol{\\varepsilon}^* = -\\kappa\\, \\boldsymbol{n} \\otimes \\boldsymbol{n}`, so that the stress of
the shaft is

.. math::

    \\boldsymbol{\\sigma} = \\mathbb{C} : (\\boldsymbol{\\varepsilon} - \\boldsymbol{\\varepsilon}^*)
        = \\boldsymbol{\\sigma}_\\mathrm{mat} + \\kappa\\, \\mathbb{C} : (\\boldsymbol{n} \\otimes \\boldsymbol{n}) ,

with the material stress :math:`\\boldsymbol{\\sigma}_\\mathrm{mat} = \\mathbb{C} : \\boldsymbol{\\varepsilon}`. The
unknown of the constraint is the shortening :math:`s = \\kappa L` the free shaft would undergo, with the length
:math:`L` of the shaft along its axis. The mean axial stress over the volume :math:`V` of the shaft,

.. math::

    \\bar{\\sigma} = \\frac{1}{V} \\int_V \\boldsymbol{n} \\cdot \\boldsymbol{\\sigma} \\cdot \\boldsymbol{n} \\,
        \\mathrm{d}V = \\frac{1}{V} \\left( \\boldsymbol{h}^T \\boldsymbol{u} + \\frac{c}{L}\\, s \\right) ,
    \\qquad
    \\boldsymbol{h} = \\int_V \\boldsymbol{B}^T \\mathbb{C} : (\\boldsymbol{n} \\otimes \\boldsymbol{n}) \\, \\mathrm{d}V ,
    \\qquad
    c = \\int_V (\\boldsymbol{n} \\otimes \\boldsymbol{n}) : \\mathbb{C} : (\\boldsymbol{n} \\otimes \\boldsymbol{n})
        \\, \\mathrm{d}V ,

is linear in the displacements :math:`\\boldsymbol{u}` of the shaft and in :math:`s`. For a prismatic shaft whose
lateral surface is free of tractions, it is the axial force divided by the cross section :math:`A = V / L`, in every
cross section.

The constraint integrates nothing itself: the elements of the shaft compute :math:`\\boldsymbol{h}`, :math:`c` and
:math:`V`, with their own formulation. Each is evaluated once, with the displacements :math:`\\boldsymbol{u}^* =
(\\boldsymbol{n} \\cdot \\boldsymbol{x})\\, \\boldsymbol{n}`, the uniform strain :math:`\\boldsymbol{n} \\otimes
\\boldsymbol{n}`: its internal forces are its share of :math:`\\boldsymbol{h}`, their product with
:math:`\\boldsymbol{u}^*` its share of :math:`c`, and the stress of its quadrature points :math:`\\mathbb{C} :
(\\boldsymbol{n} \\otimes \\boldsymbol{n})`, from which its volume follows. A second evaluation at twice the strain
checks that the material is linear. The probe runs at the start of the first increment, before the elements are
evaluated, and leaves their state as it was.

While a ``>>boltpreload`` step action of the step drives the constraint, its equation is

.. math::

    A\\, \\bar{\\sigma} - A\\, \\sigma_\\mathrm{target}(t) + \\beta\\, \\Delta s = 0 ,

a force, with the target reached over the step by an amplitude. The last term stabilizes the preload of a bolt that does
not bear yet, e.g. a bolt head with a clearance to its seat: then the shaft shortens freely, the mean axial stress does
not depend on the shortening, and the equation alone would leave the shortening undetermined. With the term, the
shortening of an increment :math:`\\Delta s` is determined, and the bolt is drawn in increment by increment until it
bears. Its factor, :math:`\\beta = \\epsilon_s\\, (c / L^2)\\, (1 - p)` with the option ``stabilization``
:math:`\\epsilon_s` (relative to the axial stiffness :math:`c / L^2` of the shaft) and the step progress :math:`p`,
vanishes at the end of the step, where the target is met exactly; within the step, the mean axial stress lags the target
by :math:`\\beta\\, \\Delta s / A`. In the other steps, the shortening is held, :math:`\\Delta
s = 0`, so that the force of the bolt changes with the external load, as in a bolted joint. The eigenstress of the
shortening exerts the nodal forces :math:`\\boldsymbol{h}\\, s / L` on the shaft. The tangent couples the displacements of
the shaft with the shortening only, and is symmetric while the target is driven.

The eigenstress is kept in the material state, not in the constraint: once an increment is accepted, the constraint
adds the stress of the shortening of the increment, :math:`\\Delta s / L \\; \\mathbb{C} : (\\boldsymbol{n} \\otimes
\\boldsymbol{n})`, to the converged stress of every quadrature point of the shaft, which the elements start from in the
next increment. The stress output of the shaft is then the true stress, whose mean is the target at the end of the step.

.. code-block:: edelweiss
    :caption: Example

    *constraint, type=boltPreload, name=bolt
    elSet=boltShaft, normal='0, 1, 0'

    *step, solver=theSolver
    >>boltpreload, constraint=bolt, stress=300.0

Requirements and limitations:

* a 3D model; elements with the displacements as their only field, of a linear elastic material that adds stress
  increments to its stored stress (hypoelastic), e.g. the ``linearelastic`` materials of Marmot and of EdelweissFE;
* small strains: the axis and :math:`\\mathbb{C}` are fixed, and the shaft starts free of stress, as
  :math:`\\boldsymbol{h}^T \\boldsymbol{u}` measures the material stress from the reference configuration;
* the implicit solvers; neither the explicit solvers nor a refinement of the shaft (h-adaptivity) are supported;
* the strain energy of the eigenstrain is added to the energies of elements that carry them (Marmot: ``elastic strain
  energy``, ``total strain energy``), so that their output is the true strain energy of the shaft; the elements of
  EdelweissFE carry no energy.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from edelweissfe.constraints.base.constraintbase import ConstraintBase
from edelweissfe.models.femodel import FEModel
from edelweissfe.numerics.systemmatrixcontributor import localEntriesOfSubBlocks
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.schema import buildSchemaFromOptions, schemaField

#: The axial strain the elements of the shaft are probed with: large enough to leave the elastic range of a plastic or
#: damaging material, whose response is then not linear.
_PROBE_STRAIN = 1e-2

#: The relative deviation from a linear response at twice the probe strain above which a material is not linear: far
#: above the round-off of an element evaluation.
_LINEARITY_TOLERANCE = 1e-8

#: The energies an element may carry per quadrature point, as the energy density times the volume of the point; the
#: eigenstrain changes both by the same amount, as it dissipates nothing.
_ENERGIES = ("elastic strain energy", "total strain energy")


def _offsetsOfTheEnergies(element) -> list:
    """The offsets of the energies an element carries within a per-quadrature-point block, see :data:`_ENERGIES`.

    Parameters
    ----------
    element
        The element.

    Returns
    -------
    list
        The offsets; empty for an element that carries none, e.g. an element of EdelweissFE.
    """

    offsets = []
    for name in _ENERGIES:
        try:
            offsets.append(element.getStateVarSlice(name)[0])
        except (ValueError, NotImplementedError):
            # the element does not carry this state variable, or exposes no named state variables
            continue
    return offsets


@dataclass(frozen=True)
class BoltPreloadSchema:
    """The options this constraint accepts, owned by this module and never mutated from outside it."""

    elSet: str | None = schemaField(
        description="The element set of the bolt shaft.", dtype=str, default=None, required=True
    )
    normal: str | None = schemaField(
        description="The direction of the bolt axis, three comma separated components; normalized.",
        dtype=str,
        default=None,
        required=True,
    )
    stabilization: float = schemaField(
        description="The stabilization of a preload of a bolt that does not bear yet, relative to the axial stiffness "
        "of the shaft; vanishes at the end of the preload step. 0: none.",
        dtype=float,
        default=1e-2,
    )


def strainOfAxis(normal: np.ndarray) -> np.ndarray:
    """The engineering strain of :math:`\\boldsymbol{n} \\otimes \\boldsymbol{n}` in Voigt notation (11, 22, 33, 12,
    13, 23); its product with a stress vector is :math:`\\boldsymbol{n} \\cdot \\boldsymbol{\\sigma} \\cdot
    \\boldsymbol{n}`.

    Parameters
    ----------
    normal
        The unit axis.

    Returns
    -------
    np.ndarray
        The six components.
    """

    n1, n2, n3 = normal
    return np.array([n1 * n1, n2 * n2, n3 * n3, 2.0 * n1 * n2, 2.0 * n1 * n3, 2.0 * n2 * n3])


class Constraint(ConstraintBase):
    """The preload of a bolt shaft, see the module documentation.

    Parameters
    ----------
    name
        The name of the constraint.
    model
        The model tree.
    shaft
        The element set of the bolt shaft.
    configuration
        The options, see :class:`BoltPreloadSchema`.
    """

    #: Option schema for this constraint, per OptionSchemaProvider.
    schema = BoltPreloadSchema

    #: Carries nothing from one increment to the next: the shortening is a scalar variable, its eigenstress is in the
    #: material state, and the target is installed anew in every increment by the step action that drives it.
    checkpointedState = {}

    def __init__(
        self,
        name: str,
        model: FEModel,
        shaft: ElementSet,
        *,
        configuration: BoltPreloadSchema = BoltPreloadSchema(),
    ):
        super().__init__(name, model)

        self.name = name
        if model.domainSize != 3:
            raise ValueError("Constraint '{:}' (boltPreload) needs a 3D model.".format(name))
        if not len(shaft):
            raise ValueError("Constraint '{:}' (boltPreload): the element set of the shaft is empty.".format(name))

        normal = np.array([float(v) for v in configuration.normal.split(",")])
        if normal.shape != (3,) or not np.linalg.norm(normal) > 0.0:
            raise ValueError(
                "Constraint '{:}' (boltPreload): normal='{:}' is not a direction with three components.".format(
                    name, configuration.normal
                )
            )
        #: The unit axis of the bolt.
        self.normal = normal / np.linalg.norm(normal)
        if not configuration.stabilization >= 0.0:
            raise ValueError(
                "Constraint '{:}' (boltPreload): stabilization={:} is not a non-negative factor.".format(
                    name, configuration.stabilization
                )
            )
        self._stabilization = configuration.stabilization

        self._elements = list(shaft)
        self._nodes = list(dict.fromkeys(node for element in self._elements for node in element.nodes))
        self._fields = [["displacement"]] * len(self._nodes)
        self._nNodeDofs = 3 * len(self._nodes)
        self._nDof = self._nNodeDofs + 1
        self._indexOfNode = {node: i for i, node in enumerate(self._nodes)}

        coordinates = np.array([node.coordinates for node in self._nodes])
        axialCoordinates = coordinates @ self.normal
        #: The length of the shaft along its axis.
        self.length = axialCoordinates.max() - axialCoordinates.min()

        # the response of the shaft to a unit eigenstrain, from the elements once they have their material (see
        # _probeTheShaft)
        self._probed = False

        # the target of the mean axial stress, as a function of the step progress, while a step action drives it;
        # None: the shortening is held
        self._targetAt = None
        self._lastShortening = 0.0
        self._lastShorteningIncrement = 0.0
        self._lastMeanAxialStress = 0.0
        self._lastStabilizationForce = 0.0

    @classmethod
    def fromConstraintDefinition(cls, name: str, definition: dict, model: FEModel, journal=None) -> "Constraint":
        """Build this constraint from a parsed ``*constraint`` definition. See
        :class:`~edelweissfe.constraints.base.constraintbase.ConstraintBase` for why this is separate from
        ``__init__``."""

        configuration = buildSchemaFromOptions(cls.schema, definition)
        return cls(name, model, model.elementSets[configuration.elSet], configuration=configuration)

    def _probeTheShaft(self):
        """Let the elements of the shaft compute its response to a unit eigenstrain: evaluated with the displacements of
        the uniform strain n x n, the internal forces of an element are its share of h, their product with these
        displacements its share of c, and the stress of its quadrature points C : (n x n), from which its volume
        follows. Each element is evaluated at twice the strain as well, to check that it responds linearly, and its
        state is restored.

        Raises
        ------
        ValueError
            If an element of the shaft has other fields than the displacements, or does not respond linearly.
        """

        strain = strainOfAxis(self.normal)
        h = np.zeros(self._nNodeDofs)
        self.volume = 0.0
        c = 0.0
        #: Per element and quadrature point, the stress of a unit shortening per unit length, C : (n x n).
        self._stressOfUnitEigenstrain = []
        #: Per element and quadrature point, the strain energy of a unit eigenstrain, in the element's own measure (the
        #: energy density times the volume of the point); None for an element that carries no energy.
        self._energyOfUnitEigenstrain = []

        for element in self._elements:
            if any(fields != ["displacement"] for fields in element.fields):
                raise ValueError(
                    "Constraint '{:}' (boltPreload): element {:} of the shaft has other fields than the displacements.".format(
                        self.name, element.elNumber
                    )
                )

            # the displacements of the unit strain, node after node, in the element's own order of its dofs
            nodewise = np.concatenate(
                [(np.asarray(node.coordinates) @ self.normal) * self.normal for node in element.nodes]
            )
            permutation = element.dofIndicesPermutation
            local = nodewise if permutation is None else nodewise[permutation]

            stateVars = element.getStateVars()
            forces = []
            for scale in (_PROBE_STRAIN, 2.0 * _PROBE_STRAIN):
                P = np.zeros(element.nDof)
                element.computeKernels(np.zeros(element.nDof**2), P, scale * local, scale * local, 0.0, 1.0)
                forces.append(P / scale)
            if np.abs(forces[1] - forces[0]).max() > _LINEARITY_TOLERANCE * np.abs(forces[0]).max():
                raise ValueError(
                    "Constraint '{:}' (boltPreload): element {:} of the shaft does not respond linearly; the eigenstrain "
                    "needs a linear elastic material.".format(self.name, element.elNumber)
                )

            # the stress of the last evaluation, read from the state once accepted; the state is restored after
            element.acceptLastState()
            offset, size = element.getStateVarSlice("stress")
            perPoint = element.getStateVars().reshape((element.getNumberOfQuadraturePoints(), -1))
            stress = perPoint[:, offset : offset + size] / (2.0 * _PROBE_STRAIN)
            energyOffsets = _offsetsOfTheEnergies(element)
            energy = perPoint[:, energyOffsets[0]] / (2.0 * _PROBE_STRAIN) ** 2 if energyOffsets else None
            element.setStateVars(stateVars)

            nodewiseForces = forces[0].copy()
            if permutation is not None:
                nodewiseForces[permutation] = forces[0]
            dofs = (3 * np.array([self._indexOfNode[node] for node in element.nodes])[:, None] + np.arange(3)).ravel()
            h[dofs] += nodewiseForces
            cOfElement = local @ forces[0]
            c += cOfElement
            self.volume += cOfElement / (stress @ strain).mean()
            self._stressOfUnitEigenstrain.append(stress)
            self._energyOfUnitEigenstrain.append(energy)

        #: The cross section of the shaft, V / L.
        self.area = self.volume / self.length
        self._h_L = h / self.length
        self._c_LL = c / self.length**2
        self._probed = True

    def updateConnectivity(self, model: FEModel) -> bool:
        """Probe the shaft at the start of the first increment, when the elements have their material and their
        accepted state, and are not evaluated yet (see :meth:`_probeTheShaft`); the nodes never change.

        Parameters
        ----------
        model
            The model.

        Returns
        -------
        bool
            False: the nodes of the constraint never change.
        """

        if not self._probed:
            self._probeTheShaft()
        return False

    @property
    def nodes(self) -> list:
        return self._nodes

    @property
    def fields(self) -> list:
        return self._fields

    @property
    def nDof(self) -> int:
        return self._nDof

    def getNumberOfAdditionalNeededScalarVariables(self) -> int:
        """One: the shortening of the shaft."""

        return 1

    def localEntriesOfBlock(self) -> tuple[np.ndarray, np.ndarray]:
        """The tangent couples the displacements of the shaft with the shortening, both ways, and the shortening with
        itself; the displacements are coupled with each other by the elements alone."""

        nodeDofs = np.arange(self._nNodeDofs)
        shortening = np.array([self._nNodeDofs])
        return localEntriesOfSubBlocks([(nodeDofs, shortening), (shortening, nodeDofs), (shortening, shortening)])

    def drive(self, targetAt: Callable[[float], float]):
        """Drive the shortening such that the mean axial stress follows a target, in the increments to come.

        Parameters
        ----------
        targetAt
            The target of the mean axial stress as a function of the step progress.
        """

        self._targetAt = targetAt

    def hold(self):
        """Hold the shortening in the increments to come."""

        self._targetAt = None

    @property
    def shortening(self) -> float:
        """The shortening of the free shaft at the last evaluation, the unknown of the constraint."""

        return self._lastShortening

    @property
    def meanAxialStress(self) -> float:
        """The mean axial stress of the shaft at the last evaluation."""

        return self._lastMeanAxialStress

    @property
    def stabilizationForce(self) -> float:
        """The force of the stabilization at the last evaluation, :math:`\\beta\\, \\Delta s`; zero while the
        shortening is held, and at the end of the preload step."""

        return self._lastStabilizationForce

    @property
    def axialForce(self) -> float:
        """The mean axial stress times the cross section V / L, the force of a prismatic shaft."""

        return self._lastMeanAxialStress * self.area

    def computeKernels(self, U_np: np.ndarray, dU: np.ndarray, P: np.ndarray, K: np.ndarray, timeStep: TimeStep):
        # a solver has probed at the start of the increment; an evaluation outside of one probes first
        if not self._probed:
            self._probeTheShaft()

        n = self._nNodeDofs
        u, shortening, shorteningIncrement = U_np[:n], U_np[n], dU[n]

        meanAxialForce = self._h_L @ u + self._c_LL * shortening

        # the eigenstress of the shortening of the increment on the shaft; that of the increments before is in the
        # material state of the elements
        P[:n] += self._h_L * shorteningIncrement
        K[:n] += self._h_L

        stabilizationForce = 0.0
        if self._targetAt is not None:
            stabilization = self._stabilization * self._c_LL * (1.0 - timeStep.stepProgress)
            stabilizationForce = stabilization * shorteningIncrement
            P[n] += meanAxialForce - self.area * self._targetAt(timeStep.stepProgress) + stabilizationForce
            K[n : 2 * n] += self._h_L
            K[2 * n] += self._c_LL + stabilization
        else:
            P[n] += self._c_LL * shorteningIncrement
            K[2 * n] += self._c_LL

        self._lastShortening = shortening
        self._lastShorteningIncrement = shorteningIncrement
        self._lastMeanAxialStress = meanAxialForce / self.area
        self._lastStabilizationForce = stabilizationForce

    def acceptLastState(self):
        """Add the eigenstress of the shortening of the accepted increment to the converged stress of every quadrature
        point of the shaft, and, in an element that carries them, its strain energy to the energies; the elements have
        accepted their state before (see :meth:`~edelweissfe.models.femodel.FEModel.advanceToTime`).

        At a point with the stress :math:`\\boldsymbol{\\sigma}`, the eigenstrain :math:`e = \\Delta s / L` changes the
        strain energy by :math:`(e\\, \\boldsymbol{n} \\cdot \\boldsymbol{\\sigma} \\cdot \\boldsymbol{n} +
        \\tfrac{1}{2} e^2\\, \\boldsymbol{n} \\cdot \\boldsymbol{\\sigma}^* \\cdot \\boldsymbol{n})\\, V_q`, with the
        stress of a unit eigenstrain :math:`\\boldsymbol{\\sigma}^*` and the volume of the point :math:`V_q`. The probe
        gave the energy of a unit eigenstrain, :math:`E^*_q = \\tfrac{1}{2}\\, \\boldsymbol{n} \\cdot
        \\boldsymbol{\\sigma}^* \\cdot \\boldsymbol{n}\\, V_q`, in the element's own measure, so that the change is
        :math:`(2 e\\, \\boldsymbol{n} \\cdot \\boldsymbol{\\sigma} \\cdot \\boldsymbol{n} / \\boldsymbol{n} \\cdot
        \\boldsymbol{\\sigma}^* \\cdot \\boldsymbol{n} + e^2)\\, E^*_q`."""

        if self._lastShorteningIncrement == 0.0:
            return

        eigenstrain = self._lastShorteningIncrement / self.length
        strain = strainOfAxis(self.normal)
        for element, stressOfUnit, energyOfUnit in zip(
            self._elements, self._stressOfUnitEigenstrain, self._energyOfUnitEigenstrain
        ):
            stateVars = element.getStateVars()
            offset, size = element.getStateVarSlice("stress")
            perPoint = stateVars.reshape((element.getNumberOfQuadraturePoints(), -1))
            stress = perPoint[:, offset : offset + size]
            if energyOfUnit is not None:
                energy = (
                    2.0 * eigenstrain * (stress @ strain) / (stressOfUnit @ strain) + eigenstrain**2
                ) * energyOfUnit
                for energyOffset in _offsetsOfTheEnergies(element):
                    perPoint[:, energyOffset] += energy
            stress += eigenstrain * stressOfUnit
            element.setStateVars(perPoint.ravel())

        self._lastShorteningIncrement = 0.0
