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
#  Matthias Neuner matthias.neuner@uibk.ac.at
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
"""The critical time step of an explicit analysis, estimated part by part.

The central difference method is stable for :math:`\\Delta t \\le 2/\\omega_\\mathrm{max}`, the critical time step,
with :math:`\\omega_\\mathrm{max}^2` the largest eigenvalue of :math:`\\boldsymbol{M}^{-1}\\boldsymbol{K}`. The explicit
dynamic solver ``NED`` never solves that eigenvalue problem. It asks the parts of the model for an estimate of their
own critical time step -- a lower bound of it, from an upper bound of :math:`\\omega_\\mathrm{max}^2` --, takes the
smallest, and runs at the fraction ``courant-number`` of it. The parts have disjoint degrees of freedom, so the
smallest of their critical time steps is the model's.

A part gives its estimate as a :class:`CriticalTimeStepEstimate`. A penalty constraint -- a contact, a support, a tie
held by a penalty -- owns no degrees of freedom: it adds stiffness to the ones of the parts it couples. It has no
critical time step of its own to take the minimum with; it adds to the parts' estimates at the degrees of freedom it
couples: a part gives its estimate for them as a :class:`CriticalTimeStepEstimateOfTheDofs`, to which the row sums of
the constraints' mass-scaled stiffness are added.

An estimate costs something, and how much its value can change while the analysis runs depends on the part, so every
part (:class:`CriticalTimeStepOfAPart`) comes with its own policy of when its estimate is taken anew:

* :class:`CriticalTimeStepOfTheElements`: the finite elements, estimated **once per mesh**;
* :class:`CriticalTimeStepOfEntitiesWithOwnInertia`: the entities that carry their own inertia (the particles of a
  meshfree model), estimated anew **when the margin of the last estimate over the time increment in use may be used
  up**;
* :class:`CriticalTimeStepWithThePenaltyConstraints`: the parts with the penalty constraints, estimated **after every
  evaluation of the net force**, from the stiffness the constraints had in it, and, where the time increment follows
  the critical time step, also over the states the next increment can reach (:class:`NextIncrement`). The row sums of
  the constraints come from :class:`PenaltyConstraintsAtAState`. This third value is not the constraints' own critical
  time step (see the class).

The theory, and what the estimates do not see, are explained in :doc:`/theory/criticaltimestep`.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

import edelweissfe.utils.performancetiming as performancetiming
from edelweissfe.numerics.dofvector import DofVector
from edelweissfe.timesteppers.timestep import TimeStep


@dataclass
class CriticalTimeStepEstimate:
    """A part's estimate of its own critical time step, as the part gives it. A derived class also holds what the
    estimate was made from, so that what is added to the part's stiffness can be added to the estimate
    (:class:`CriticalTimeStepEstimateOfTheDofs`).

    Its one field, ``value``, is the critical time step of the part alone, not scaled by a courant number: a lower
    bound of :math:`2/\\omega_\\mathrm{max}` of the part's degrees of freedom; infinite for a part without stiffness.
    """

    value: float

    @property
    def includesADampingOfTheInternalForce(self) -> bool:
        """Whether a damping inside the internal force of the part lowers the estimate, as the stabilization of V-NSNI
        particles does (theory page on the critical time step, "The damping in the internal force of the
        particles")."""

        return False

    @property
    def weightsOfTheRows(self) -> np.ndarray | None:
        """The weights the estimate takes its own row sums with. The row sums of the penalty constraints that are added
        to it are to be taken with the same weights (:doc:`/theory/criticaltimestep`, "With carried weights").

        Returns
        -------
        numpy.ndarray | None
            The weights, positive, one per degree of freedom of the numbering; None for weights of one.
        """

        return None

    def weightsForTheNextEstimate(self, rowSumsOfThePenaltyConstraints: np.ndarray | None) -> np.ndarray | None:
        """The weights an estimate with carried weights leaves for the next one
        (:class:`CriticalTimeStepOfEntitiesWithOwnInertia`, "Carried weights"): one step of the power iteration of the
        part and its penalty constraints together.

        Parameters
        ----------
        rowSumsOfThePenaltyConstraints
            The row sums of the penalty constraints, taken with :attr:`weightsOfTheRows`; None without constraints.

        Returns
        -------
        numpy.ndarray | None
            The weights, one per degree of freedom of the numbering, zero where the estimate leaves none; None for an
            estimate that takes no weights.
        """

        return None


@dataclass(eq=False)
class CriticalTimeStepEstimateOfTheDofs(CriticalTimeStepEstimate, ABC):
    """A part's estimate in a form the penalty constraints can be added to: made from upper bounds of the squared
    frequencies :math:`\\omega^2` of the part's degrees of freedom. A penalty constraint adds, at every degree of
    freedom :math:`i` it couples, the row sum :math:`r_i` of the absolute value of its stiffness scaled by the lumped
    mass on both sides, :math:`r_i = \\sum_j |K_{ij}| / \\sqrt{M_i M_j}`; the part's estimate with these additions is a
    lower bound of the critical time step of the part and the constraints together (see :doc:`/theory/criticaltimestep`,
    "Penalty constraints").

    Besides ``value``, its field ``dofs`` holds the degrees of freedom of the part, indices into the numbering it was
    estimated on.
    """

    dofs: np.ndarray

    @abstractmethod
    def criticalTimeStep(self, rowSumsOfThePenaltyConstraints: np.ndarray) -> float:
        """The critical time step of the part with the penalty constraints at its degrees of freedom: ``value`` where
        no constraint couples them.

        Parameters
        ----------
        rowSumsOfThePenaltyConstraints
            The row sums :math:`r_i` of the penalty constraints, one per degree of freedom of the numbering; zero where
            no constraint acts. Taken with the weights of the estimate
            (:attr:`CriticalTimeStepEstimate.weightsOfTheRows`), if it has any.

        Returns
        -------
        float
            The critical time step, at most ``value``.
        """


@dataclass(eq=False)
class CriticalTimeStepEstimateFromTheBoundOfEachDof(CriticalTimeStepEstimateOfTheDofs):
    """A part's estimate from one upper bound of the squared frequency per degree of freedom, :math:`\\omega_i^2`: the
    critical time step with the penalty constraints is :math:`2 / \\sqrt{\\max_i (\\omega_i^2 + r_i)}` over the degrees
    of freedom integrated by central differences the constraints couple, or the part's own where that is smaller. The
    finite elements give it, with the largest squared frequency of the elements at each degree of freedom
    (:meth:`CriticalTimeStepOfTheElements.estimateFromTheBoundOfEachDof`).

    At a degree of freedom integrated by forward Euler (a field with a damping and no inertia), the row :math:`r_i` is
    scaled by the damping and adds to a rate, :math:`\\Delta t \\le 2 / \\max_i (\\lambda_i + r_i)`. The part bounds no
    rate of such a field (Marmot's elements leave the forward Euler limit of a first-order nonlocal field unbounded), so
    :math:`\\lambda_i = 0` there: the rows of the constraints are bounded alone, the part's own rate stays outside the
    estimate, as it is without them (see :doc:`/theory/criticaltimestep`, "A penalty on a field integrated by forward
    Euler").

    Besides ``value`` and ``dofs``, its field ``squaredFrequencies`` holds the upper bound of the squared frequency of
    each degree of freedom, and ``integratedByCentralDifferences`` whether it is integrated by central differences
    (True) or by forward Euler (False, its squared frequency unused), both in the order of ``dofs``.
    """

    squaredFrequencies: np.ndarray
    integratedByCentralDifferences: np.ndarray

    def criticalTimeStep(self, rowSumsOfThePenaltyConstraints: np.ndarray) -> float:
        rowSums = rowSumsOfThePenaltyConstraints[self.dofs]
        coupled = rowSums > 0.0
        criticalTimeStep = self.value
        coupledOfSecondOrder = coupled & self.integratedByCentralDifferences
        if coupledOfSecondOrder.any():
            largestSquaredFrequency = np.max(
                self.squaredFrequencies[coupledOfSecondOrder] + rowSums[coupledOfSecondOrder]
            )
            criticalTimeStep = min(criticalTimeStep, 2.0 / np.sqrt(largestSquaredFrequency))
        coupledOfFirstOrder = coupled & ~self.integratedByCentralDifferences
        if coupledOfFirstOrder.any():
            criticalTimeStep = min(criticalTimeStep, 2.0 / np.max(rowSums[coupledOfFirstOrder]))
        return criticalTimeStep


@dataclass(frozen=True, eq=False)
class EstimateWithThePenaltyConstraints:
    """The critical time step of the parts with the penalty constraints, for one estimate of the entities that carry
    their own inertia, and the row sums of the constraints it was made with: what an estimate with carried weights is
    compared by and continued with (:meth:`CriticalTimeStepOfEntitiesWithOwnInertia.estimate`)."""

    #: The critical time step of the parts with the penalty constraints that would set the time increment: at the state,
    #: and where the time increment follows the critical time step also over the next increment.
    criticalTimeStep: float
    #: The row sums of the constraints at the state, taken with the weights of the estimate; None without constraints.
    rowSums: np.ndarray | None


class CriticalTimeStepOfAPart:
    """The critical time step of one part of a model as last estimated (:attr:`lastEstimate`). A derived class says how
    the part is estimated, and when its estimate is taken anew (its policy).

    Parameters
    ----------
    part
        What the part is, for the journal.
    """

    def __init__(self, part: str):
        self.part = part
        self.reset()

    def reset(self):
        """Forget the estimate, at the start of every step: a material property may have changed with the step. The next
        estimate is due at once."""

        self.forget()
        #: How often the part was estimated in the step.
        self.numberOfEstimates = 0

    def forget(self):
        """Forget the last estimate, without counting an estimate: the model has no such part any more, e.g. the
        discrete system has lost its last penalty constraint. Its critical time step is infinite until it is estimated
        again."""

        #: The last estimate; None before the first one, and for a model without such a part.
        self.lastEstimate = None

    @property
    def value(self) -> float:
        """The critical time step of the part as last estimated, not scaled by a courant number; infinite before the
        first estimate, and for a model without such a part."""

        return np.inf if self.lastEstimate is None else self.lastEstimate.value

    def _take(self, estimate: CriticalTimeStepEstimate | None):
        """Take a new estimate.

        Parameters
        ----------
        estimate
            The estimate of the part; None if the model has no such part.
        """

        self.lastEstimate = estimate
        self.numberOfEstimates += 1


class CriticalTimeStepOfTheElements(CriticalTimeStepOfAPart):
    """The critical time step of the finite elements, the smallest of the elements' own estimates
    (``computeCriticalTimeStepForExplicitDynamics``): the largest eigenfrequency of an assembled mesh is bounded by the
    largest of its elements, so the smallest critical time step of an element is an estimate of the mesh's.

    **Policy: once per mesh, and at the start of every step.** An element's estimate depends on the mesh, on its lumped
    mass and on the wave speed of its material at the state of the estimate; a finite-strain element of Marmot takes its
    reference geometry with the wave speed at its current deformation. The policy assumes that within a step neither
    the geometry nor the wave speed changes enough to use up the margin that the courant number leaves. A softening
    material only raises the true limit; the assumption fails where elements are compressed far at finite strain, or
    where their material stiffens with the deformation (a hyperelastic solid in compression, a compacting material).
    There, take a lower ``courant-number``, or shorter steps, since every step estimates anew. So the elements are
    estimated anew when the mesh changes (a refinement) and at the start of every step, since a material property may
    have changed with the step; not for a new numbering of the same mesh, and never within an increment loop that does
    not change the mesh. A step resumed from a checkpoint is no new step: it continues with the estimate of its checkpoint
    (:meth:`continueWithTheEstimateOfTheCheckpoint`), since the deformation it resumes at would give another one.
    """

    #: The elements' own critical time steps as last estimated, with the numbers of the elements.
    checkpointedState = {"_numbersOfTheElements": np.ndarray, "_criticalTimeStepOfElement": np.ndarray}

    def __init__(self):
        super().__init__("the finite elements")

    def reset(self):
        super().reset()
        #: The version of the mesh the estimate is of (:attr:`~edelweissfe.models.topologypipeline.TopologyPipeline.version`).
        self._mesh = None
        #: The elements, their numbers and their critical time steps, as last estimated.
        self._elements = []
        self._numbersOfTheElements = np.zeros(0, dtype=int)
        self._criticalTimeStepOfElement = np.zeros(0)
        #: The estimate from the bound of each degree of freedom (:meth:`estimateFromTheBoundOfEachDof`), and the
        #: numbering, the order of integration of the degrees of freedom and the multi-point constraints it is of.
        self._estimateFromTheBoundOfEachDof = None
        self._numberingOfThatEstimate = None
        self._integratedByCentralDifferencesOfThatEstimate = None
        self._mpcTransformationOfThatEstimate = None

    def isDue(self, system) -> bool:
        """Whether the mesh is not the one of the last estimate.

        Parameters
        ----------
        system
            The discrete system.

        Returns
        -------
        bool
            True if the elements are to be estimated anew.
        """

        return self._mesh != system.model.topology.version

    def estimate(self, system, U: DofVector):
        """Estimate the critical time step of the elements of the discrete system
        (:attr:`~edelweissfe.models.discretesystem.DiscreteSystem.elementsWithNodalInertia`): the smallest of the
        elements' own. Each element's is kept, for the bound of each degree of freedom the penalty constraints add to
        (:meth:`estimateFromTheBoundOfEachDof`).

        Parameters
        ----------
        system
            The discrete system.
        U
            The solution, which an element may need for its current deformation.
        """

        elements = list(system.elementsWithNodalInertia)
        self._takeTheEstimateOfEachElement(
            system, elements, [element.computeCriticalTimeStepForExplicitDynamics(U[element]) for element in elements]
        )

    @property
    def holdsTheEstimateOfACheckpoint(self) -> bool:
        """Whether a checkpoint gave the elements' critical time steps, and no discrete system has taken them up yet."""

        return self._mesh is None and self._criticalTimeStepOfElement.size > 0

    def continueWithTheEstimateOfTheCheckpoint(self, system):
        """Take up the estimate of the checkpoint a step is resumed from, for its elements in the discrete system.

        Parameters
        ----------
        system
            The first discrete system of the resumed step, of the mesh of the checkpoint.
        """

        criticalTimeStepOfNumber = dict(zip(self._numbersOfTheElements, self._criticalTimeStepOfElement))
        elements = list(system.elementsWithNodalInertia)
        self._takeTheEstimateOfEachElement(
            system, elements, [criticalTimeStepOfNumber[element.elNumber] for element in elements]
        )

    def _takeTheEstimateOfEachElement(self, system, elements: list, criticalTimeSteps: list):
        """Take a new estimate from the critical time step of each element.

        Parameters
        ----------
        system
            The discrete system.
        elements
            Its elements.
        criticalTimeSteps
            Their critical time steps.
        """

        self._elements = elements
        self._numbersOfTheElements = np.array([element.elNumber for element in elements], dtype=int)
        self._criticalTimeStepOfElement = np.array(criticalTimeSteps, dtype=float)
        self._mesh = system.model.topology.version
        self._estimateFromTheBoundOfEachDof = None
        self._take(CriticalTimeStepEstimate(np.min(self._criticalTimeStepOfElement, initial=np.inf)))

    def estimateFromTheBoundOfEachDof(
        self, system, integratedByCentralDifferences: np.ndarray, mpcTransformation=None
    ) -> CriticalTimeStepEstimateFromTheBoundOfEachDof:
        """The last estimate in the form the penalty constraints add to: at each degree of freedom of the elements, the
        bound of its squared frequency, the largest squared frequency of the elements there, :math:`\\omega_i^2 =
        \\max_{e \\ni i} (2 / \\Delta t_e)^2`, and whether it is integrated by central differences: the elements bound
        no rate of a degree of freedom integrated by forward Euler
        (:class:`CriticalTimeStepEstimateFromTheBoundOfEachDof`). The bounds are formed anew for every numbering, from
        the elements' critical time steps of the last estimate; its ``value`` is the smallest of them. The order of
        integration is taken anew for every vector given (a model with particles derives it in every increment), at the
        cost of an index into it.

        With multi-point constraints, a slave moves with its masters, and an element at the slave acts on the masters
        (through :math:`T^T K T`): a master takes the largest squared frequency of the elements at it and at its slaves
        (:meth:`~edelweissfe.numerics.mpctransformation.MultiPointConstraintTransformation.foldLargestOntoMasters`),
        where the row sums of the penalty constraints, folded onto the masters as well, meet it (see
        :doc:`/theory/criticaltimestep`, "With multi-point constraints").

        Parameters
        ----------
        system
            The discrete system, whose numbering the estimate is of.
        integratedByCentralDifferences
            One where a degree of freedom of the numbering is integrated by central differences, zero where by forward
            Euler or not at all.
        mpcTransformation
            The condensation of the multi-point constraints of the discrete system; None if it has none.

        Returns
        -------
        CriticalTimeStepEstimateFromTheBoundOfEachDof
            The estimate.
        """

        if (
            self._estimateFromTheBoundOfEachDof is None
            or self._numberingOfThatEstimate is not system.numbering
            or self._mpcTransformationOfThatEstimate is not mpcTransformation
        ):
            dofsOfElement = [np.asarray(system.locations[element]) for element in self._elements]
            dofs = np.concatenate([np.zeros(0, dtype=np.intp)] + dofsOfElement)
            squaredFrequencyOfElement = (2.0 / self._criticalTimeStepOfElement) ** 2
            squaredFrequencies = np.zeros(system.numbering.nDof)
            np.maximum.at(
                squaredFrequencies, dofs, np.repeat(squaredFrequencyOfElement, [len(d) for d in dofsOfElement])
            )
            dofs = np.unique(dofs)
            if mpcTransformation is not None:
                ofTheElements = np.zeros(system.numbering.nDof)
                ofTheElements[dofs] = 1.0
                dofs = np.flatnonzero(mpcTransformation.foldLargestOntoMasters(ofTheElements))
                squaredFrequencies = mpcTransformation.foldLargestOntoMasters(squaredFrequencies)
            # Of the central differences everywhere until the order is taken, below.
            self._estimateFromTheBoundOfEachDof = CriticalTimeStepEstimateFromTheBoundOfEachDof(
                np.min(self._criticalTimeStepOfElement, initial=np.inf),
                dofs,
                squaredFrequencies[dofs],
                np.ones(len(dofs), dtype=bool),
            )
            self._numberingOfThatEstimate = system.numbering
            self._mpcTransformationOfThatEstimate = mpcTransformation
            self._integratedByCentralDifferencesOfThatEstimate = None
        if self._integratedByCentralDifferencesOfThatEstimate is not integratedByCentralDifferences:
            estimate = self._estimateFromTheBoundOfEachDof
            self._estimateFromTheBoundOfEachDof = replace(
                estimate,
                integratedByCentralDifferences=np.asarray(integratedByCentralDifferences)[estimate.dofs] != 0.0,
            )
            self._integratedByCentralDifferencesOfThatEstimate = integratedByCentralDifferences
        return self._estimateFromTheBoundOfEachDof


class CriticalTimeStepOfEntitiesWithOwnInertia(CriticalTimeStepOfAPart):
    """The critical time step of the entities that carry their own inertia (the particles of a meshfree model), a property
    of their assembled system at their current configuration
    (:meth:`~edelweissfe.models.discretesystem.DiscreteSystem.criticalTimeStepOfEntitiesWithOwnInertia`).

    **Policy: when the margin may be used up.** It depends on the state of the entities -- their stiffness, their
    positions, their lumped inertia and damping -- and changes from increment to increment, but an estimate costs a pass
    over all of them. After an estimate :math:`v`, the solver therefore keeps, in every increment, the critical time
    step at worst, :math:`L`: a lower bound of the entities' critical time step now, :math:`n` increments after the
    estimate,

    .. math::

        L = v \\, \\min\\left(1, \\sqrt{\\alpha}, \\beta\\right) (1 - \\delta)^n ,

    and estimates anew as soon as the increment in use is no longer a ``courant-number`` fraction of it.

    * :math:`\\alpha = \\min_i M_i / M_i^0 \\le 1` is the smallest ratio of a lumped inertia now to the same inertia at
      the estimate (1 if none fell), over the degrees of freedom that had one then and have one now, and
      :math:`\\beta` the same for the damping of the degrees of freedom integrated by forward Euler (a damping, no
      inertia). This part is exact: the estimate scales the stiffness with :math:`\\boldsymbol{M}^{-1/2}` on both
      sides, so with the stiffness held, a fall of the masses to :math:`\\alpha` times raises the bound of
      :math:`\\omega_\\mathrm{max}^2` at most :math:`1/\\alpha` times and lowers :math:`2/\\omega_\\mathrm{max}` at most
      to :math:`\\sqrt{\\alpha}` times; the forward Euler limit :math:`2/\\lambda_\\mathrm{max}(\\boldsymbol{C}^{-1}
      \\boldsymbol{K})` is linear in the damping, so it falls at most to :math:`\\beta` times. The masses are known in
      every increment: the solver assembles them anyway.
    * :math:`\\delta` (option ``critical-time-step-decrease-per-increment``) is the largest relative fall of the estimate
      per increment that its stiffness may cause. This part is an assumption, not a theorem: the tangent of a material
      can change abruptly, and the stiffness of a particle changes with its deformation. It rests on what an increment
      is -- a fraction of the time a wave needs to cross an entity, so the configuration moves by a fraction of an entity
      -- and on measurements, and it is documented with them in :doc:`/theory/criticaltimestep`.

    The estimate is also taken anew when a degree of freedom has an inertia, or a damping alone, that it did not have at
    the last estimate (a node that a particle reaches for the first time: a new row whose mass starts from zero), after
    a new numbering, and in the first evaluation of a step. A degree of freedom that loses its inertia leaves the system
    and can only raise its critical time step.

    Entities with a damping inside their internal force (the stabilization of V-NSNI particles,
    :attr:`CriticalTimeStepEstimate.includesADampingOfTheInternalForce`) are estimated in every increment: the bound
    :math:`L` is one for a stiffness, while such a damping can grow within a few increments by orders of magnitude,
    where particles lose their cover of kernel functions.

    Where the entities set the time increment, the margin is used up after one increment, and they are estimated in
    every increment; where another part sets it, they are estimated only every so many increments, as many as their
    margin allows at the rate :math:`\\delta`.

    **Carried weights** (option ``carry-critical-time-step-weights``).

    - *What is carried.* Every estimate takes the weights the last one left and leaves the next ones
      (:meth:`CriticalTimeStepEstimate.weightsForTheNextEstimate`): one step of the power iteration towards the Perron
      vector, where the Collatz-Wielandt bound is exact. Without the option, the weights are constant per field.
    - *The penalty constraints take part.* Their row sums are taken with the weights of the estimate
      (:attr:`CriticalTimeStepEstimate.weightsOfTheRows`), and the weights it leaves are the image of the entities and
      the constraints together (:doc:`/theory/criticaltimestep`, "With carried weights").
    - *When the weights start anew.* Any positive weights give a bound, but weights refined at another configuration can
      give a less tight one than weights constant per field, e.g. where a contact closes at nodes whose weights have
      become small. So every estimate is compared with the last one from weights constant per field, by the critical
      time step with the constraints. If it is below, a fresh estimate from weights constant per field follows at the
      same configuration, and the larger of the two is kept with the weights it leaves: the weights start anew only if
      that is the fresh one. The next estimates are compared with the fresh one, whether it is kept or not.
    - *Between two estimates,* the constraints are taken with the weights of the last one. If that would lower the time
      increment below the last estimate from weights constant per field, the next estimate is due at once
      (:meth:`isDueWithThePenaltyConstraints`).
    - *The critical time step with the constraints* is the one that would set the time increment: with
      ``follow-critical-time-step``, also over the states the next increment can reach.
    - *What this guarantees.* With the time increment lowered only, it never falls below the smallest estimate with
      weights constant per field of the step. Followed, it can fall below the estimate without carried weights of the
      same configuration, down to the last one from weights constant per field.
    - *Also started anew:* with every numbering, with every step, and after a resume, since the weights are not part of
      the checkpoint.

    Parameters
    ----------
    decreasePerIncrement
        :math:`\\delta`, in :math:`(0, 1]`; 1 estimates in every increment.
    carryWeights
        Whether the weights of the estimate are carried from one estimate to the next.
    """

    def __init__(self, decreasePerIncrement: float, carryWeights: bool = False):
        if not 0.0 < decreasePerIncrement <= 1.0:
            raise ValueError(
                "The decrease of the critical time step per increment must lie in (0, 1], not {:}.".format(
                    decreasePerIncrement
                )
            )
        self.decreasePerIncrement = decreasePerIncrement
        self.carryWeights = carryWeights
        super().__init__("the entities that carry their own inertia")

    def reset(self):
        super().reset()
        #: The numbering, the number of the increment, and the lumped inertia and damping of the last estimate.
        self._numbering = None
        self._increment = None
        self._inertia = None
        self._damping = None
        #: The weights the last estimate left for the next one, a vector of its numbering, zero where a degree of
        #: freedom has none yet; None without carried weights, and before the first estimate on a numbering.
        self._carriedWeights = None
        #: With carried weights, the critical time step with the penalty constraints of the last estimate from weights
        #: constant per field: what an estimate from carried weights is compared with.
        self._valueWithWeightsConstantPerField = np.inf
        #: How often an estimate from carried weights was followed by a fresh one, from weights constant per field, in
        #: the step.
        self.numberOfEstimatesFromFreshWeights = 0

    def estimate(
        self,
        system,
        lumpedInertia: DofVector,
        lumpedDamping: DofVector,
        forEachChunk,
        increment: int,
        boundThePenaltyConstraints: (
            Callable[[CriticalTimeStepEstimateOfTheDofs | None], EstimateWithThePenaltyConstraints] | None
        ) = None,
    ) -> EstimateWithThePenaltyConstraints:
        """Estimate the critical time step of the entities at their current configuration; with carried weights, from
        the weights the last estimate left, followed by a fresh estimate where the weights no longer suit the
        configuration (see the class documentation, "When the weights start anew").

        Parameters
        ----------
        system
            The discrete system.
        lumpedInertia
            The lumped inertia of the entities at their current configuration, as the solver has just assembled it.
        lumpedDamping
            Their lumped damping, likewise.
        forEachChunk
            The solver's loop over chunks of independent entities.
        increment
            The number of the increment just accepted.
        boundThePenaltyConstraints
            Bounds the penalty constraints with the weights of an estimate, and takes the two together. A function, not
            a value: a fresh estimate has other weights, so the constraints are bounded once per estimate. None for a
            model without penalty constraints.

        Returns
        -------
        EstimateWithThePenaltyConstraints
            The estimate taken, together with the penalty constraints.
        """

        if self.carryWeights and self._numbering is not system.numbering:
            self._carriedWeights = np.zeros(system.numbering.nDof)
        weights = self._carriedWeights

        estimate = system.criticalTimeStepOfEntitiesWithOwnInertia(lumpedInertia, lumpedDamping, forEachChunk, weights)
        withTheConstraints = self._withThePenaltyConstraints(estimate, boundThePenaltyConstraints)
        if estimate is not None and weights is not None:
            if not weights.any():
                self._valueWithWeightsConstantPerField = withTheConstraints.criticalTimeStep
            elif withTheConstraints.criticalTimeStep < self._valueWithWeightsConstantPerField:
                fresh = system.criticalTimeStepOfEntitiesWithOwnInertia(
                    lumpedInertia, lumpedDamping, forEachChunk, np.zeros_like(weights)
                )
                freshWithTheConstraints = self._withThePenaltyConstraints(fresh, boundThePenaltyConstraints)
                self._valueWithWeightsConstantPerField = freshWithTheConstraints.criticalTimeStep
                self.numberOfEstimatesFromFreshWeights += 1
                if freshWithTheConstraints.criticalTimeStep > withTheConstraints.criticalTimeStep:
                    estimate, withTheConstraints = fresh, freshWithTheConstraints
            self._carriedWeights = estimate.weightsForTheNextEstimate(withTheConstraints.rowSums)
        self._take(estimate)
        self._numbering = system.numbering
        self._increment = increment
        self._inertia = np.array(lumpedInertia)
        self._damping = np.array(lumpedDamping)
        return withTheConstraints

    @staticmethod
    def _withThePenaltyConstraints(
        estimate: CriticalTimeStepEstimateOfTheDofs | None,
        boundThePenaltyConstraints: Callable | None,
    ) -> EstimateWithThePenaltyConstraints:
        """An estimate together with the penalty constraints; the estimate alone in a model without them (see
        :meth:`estimate`)."""

        if boundThePenaltyConstraints is None:
            return EstimateWithThePenaltyConstraints(np.inf if estimate is None else estimate.value, None)
        return boundThePenaltyConstraints(estimate)

    def criticalTimeStepAtWorst(self, increment: int, lumpedInertia: DofVector, lumpedDamping: DofVector) -> float:
        """The critical time step at worst, :math:`L`, after the increment ``increment``, :math:`n` increments after the
        last estimate: a lower bound of the entities' critical time step now (see the class documentation). It holds
        for the degrees of freedom that had an inertia (or a damping alone) at the last estimate; whether there are
        others, :meth:`isDue` asks first.

        Parameters
        ----------
        increment
            The number of the increment just accepted.
        lumpedInertia
            The lumped inertia of the entities now.
        lumpedDamping
            Their lumped damping now.

        Returns
        -------
        float
            The critical time step at worst.
        """

        massFactor, stiffnessFactor = self._fallSinceTheEstimate(increment, lumpedInertia, lumpedDamping)
        return self.value * massFactor * stiffnessFactor

    def _fallSinceTheEstimate(
        self, increment: int, lumpedInertia: DofVector, lumpedDamping: DofVector
    ) -> tuple[float, float]:
        """The factors :math:`\\min(1, \\sqrt{\\alpha}, \\beta)` and :math:`(1 - \\delta)^n` by which the critical time
        step of the entities may have fallen since the last estimate, from their masses and from their stiffness (see
        the class documentation).

        Parameters
        ----------
        increment
            The number of the increment just accepted.
        lumpedInertia
            The lumped inertia of the entities now.
        lumpedDamping
            Their lumped damping now.

        Returns
        -------
        tuple[float, float]
            The two factors, each in (0, 1].
        """

        inertia, damping = np.asarray(lumpedInertia), np.asarray(lumpedDamping)
        withInertia = (inertia > 0.0) & (self._inertia > 0.0)
        withDampingAlone = ~(inertia > 0.0) & (damping > 0.0) & ~(self._inertia > 0.0) & (self._damping > 0.0)
        alpha = np.min(inertia[withInertia] / self._inertia[withInertia], initial=1.0)
        beta = np.min(damping[withDampingAlone] / self._damping[withDampingAlone], initial=1.0)
        return min(1.0, np.sqrt(alpha), beta), (1.0 - self.decreasePerIncrement) ** (increment - self._increment)

    def isDue(
        self,
        system,
        increment: int,
        lumpedInertia: DofVector,
        lumpedDamping: DofVector,
        criticalTimeStepInUse: float,
    ) -> bool:
        """Whether the entities are to be estimated anew after the increment ``increment``, whatever the penalty
        constraints add (:meth:`isDueWithThePenaltyConstraints`).

        Parameters
        ----------
        system
            The discrete system.
        increment
            The number of the increment just accepted.
        lumpedInertia
            The lumped inertia of the entities now.
        lumpedDamping
            Their lumped damping now.
        criticalTimeStepInUse
            The critical time step the time increment in use is the ``courant-number`` fraction of.

        Returns
        -------
        bool
            True in the first evaluation of a step, after a new numbering, when the last estimate includes a damping of
            the internal force, when a degree of freedom has an inertia (or a damping alone) it did not have at the last
            estimate, and when the critical time step at worst (:meth:`criticalTimeStepAtWorst`) has fallen below the
            one in use.
        """

        if self._numbering is not system.numbering:
            return True
        if self.lastEstimate is not None and self.lastEstimate.includesADampingOfTheInternalForce:
            return True
        inertia, damping = np.asarray(lumpedInertia), np.asarray(lumpedDamping)
        hadInertia = self._inertia > 0.0
        hadDampingAlone = ~hadInertia & (self._damping > 0.0)
        hasInertia = inertia > 0.0
        hasDampingAlone = ~hasInertia & (damping > 0.0)
        if np.any(hasInertia & ~hadInertia) or np.any(hasDampingAlone & ~hadDampingAlone):
            return True
        return bool(self.criticalTimeStepAtWorst(increment, lumpedInertia, lumpedDamping) < criticalTimeStepInUse)

    def isDueWithThePenaltyConstraints(
        self,
        increment: int,
        lumpedInertia: DofVector,
        lumpedDamping: DofVector,
        criticalTimeStepInUse: float,
        withTheConstraints: EstimateWithThePenaltyConstraints,
    ) -> bool:
        """Whether the entities, not due alone (:meth:`isDue`), are to be estimated anew because of the penalty
        constraints that couple their degrees of freedom: whether their critical time step at worst with the row sums of
        the constraints of now is below the one in use.

        With carried weights, also whether the last estimate with the constraints of now would lower the critical time
        step in use below the last estimate from weights constant per field: the weights may no longer suit the
        constraints, and only an estimate starts them anew (see the class documentation, "Carried weights"). The
        entities' own margin does not tell: the constraints may lower the critical time step at the degrees of freedom
        of the finite elements they couple as well, or only over the next increment, where a contact is about to close.

        Parameters
        ----------
        increment
            The number of the increment just accepted.
        lumpedInertia
            The lumped inertia of the entities now.
        lumpedDamping
            Their lumped damping now.
        criticalTimeStepInUse
            The critical time step the time increment in use is the ``courant-number`` fraction of.
        withTheConstraints
            The last estimate together with the penalty constraints of now.

        Returns
        -------
        bool
            True if they are due; never where the last estimate is none (a discrete system whose entities give no
            estimate).
        """

        if self.lastEstimate is None:
            return False
        if self._carriedWeights is not None and withTheConstraints.criticalTimeStep < min(
            self._valueWithWeightsConstantPerField, criticalTimeStepInUse
        ):
            return True
        rowSums = withTheConstraints.rowSums
        if not np.any(rowSums[self.lastEstimate.dofs] > 0.0):
            return False
        # With the entities' critical time step fallen to fall times, their squared frequencies have grown by at most
        # 1/fall^2 and their rates (of the degrees of freedom integrated by forward Euler) by at most 1/fall; so their
        # critical time step with the constraints is at least fall times the one with the constraints' row sums scaled
        # by fall^2 at the degrees of freedom with an inertia, by fall at those with a damping alone.
        massFactor, stiffnessFactor = self._fallSinceTheEstimate(increment, lumpedInertia, lumpedDamping)
        fall = massFactor * stiffnessFactor
        scalingOfTheRows = np.where(np.asarray(lumpedInertia) > 0.0, fall**2, fall)
        return bool(fall * self.lastEstimate.criticalTimeStep(scalingOfTheRows * rowSums) < criticalTimeStepInUse)


@dataclass(frozen=True)
class NextIncrement:
    """The states the next increment of an explicit solver can reach, over which a constraint bounds its stiffness
    (:meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.addBoundOfAbsoluteStiffnessTimes`) when the
    time increment is set before that increment has evaluated its force: ``NED`` with ``follow-critical-time-step``
    (:class:`CriticalTimeStepWithThePenaltyConstraints`, "Over the next increment").

    The central difference method takes the next increment, of a length :math:`s` up to the largest time increment
    the solver could take next, :math:`\\Delta t_\\mathrm{max}`, from the state now as

    .. math::

        \\Delta\\boldsymbol{U}(s) = s\\, \\dot{\\boldsymbol{U}} + \\tfrac{1}{2} s (\\Delta t_\\mathrm{last} + s)\\,
        \\ddot{\\boldsymbol{U}} = \\alpha\\, \\Delta\\boldsymbol{U}_v + \\beta\\, \\Delta\\boldsymbol{U}_a ,

    with the velocity :math:`\\dot{\\boldsymbol{U}}` of the last increment, its length :math:`\\Delta
    t_\\mathrm{last}`, and the acceleration :math:`\\ddot{\\boldsymbol{U}}` at its end. The two parts at
    :math:`\\Delta t_\\mathrm{max}`, :math:`\\Delta\\boldsymbol{U}_v` and :math:`\\Delta\\boldsymbol{U}_a`, are taken
    with the coefficients :math:`\\alpha = s / \\Delta t_\\mathrm{max}` and :math:`\\beta = s (\\Delta t_\\mathrm{last}
    + s) / (\\Delta t_\\mathrm{max} (\\Delta t_\\mathrm{last} + \\Delta t_\\mathrm{max}))`, both between 0 and 1. So
    every state the increment can reach, whatever its length, lies in the parallelogram spanned by the two parts, whose
    corners are the states :meth:`statesWithin` gives. The time grows with :math:`s` as the velocity part does, so the
    corners moved by the velocity part are at the time at the end of the increment (:attr:`timeStep`).
    """

    #: The part from the velocity, :math:`\\Delta\\boldsymbol{U}_v = \\Delta t_\\mathrm{max}\\, \\dot{\\boldsymbol{U}}`,
    #: a vector of the discrete system or restricted to an entity (:meth:`restrictedTo`).
    byTheVelocity: np.ndarray
    #: The part from the acceleration, :math:`\\Delta\\boldsymbol{U}_a = \\tfrac{1}{2} \\Delta t_\\mathrm{max}
    #: (\\Delta t_\\mathrm{last} + \\Delta t_\\mathrm{max})\\, \\ddot{\\boldsymbol{U}}`, likewise.
    byTheAcceleration: np.ndarray
    #: The time step at the end of the increment, of length :math:`\\Delta t_\\mathrm{max}`.
    timeStep: TimeStep

    def restrictedTo(self, entity) -> "NextIncrement":
        """The next increment at the degrees of freedom of an entity.

        Parameters
        ----------
        entity
            The entity, e.g. a constraint, by which the vectors of the discrete system are indexed.

        Returns
        -------
        NextIncrement
            The next increment, restricted.
        """

        return NextIncrement(self.byTheVelocity[entity], self.byTheAcceleration[entity], self.timeStep)

    def statesWithin(self, U_np: np.ndarray, dU: np.ndarray, timeStep: TimeStep) -> list[tuple]:
        """The corners of the parallelogram of the states the next increment can reach: the state now, and moved on by
        either part of the increment or by both, those moved by the velocity part at the time step at the end of the
        increment. A quantity affine in the solution and the time takes its smallest and its largest value within the
        increment at one of them, and so does a monotone function of such a quantity.

        Parameters
        ----------
        U_np
            The solution now, restricted as the parts are.
        dU
            The increment now, likewise.
        timeStep
            The time step now.

        Returns
        -------
        list[tuple]
            The four states, each the solution, the increment and the time step; the state now first.
        """

        states = []
        for byTheVelocity, timeStepOfTheState in ((0.0, timeStep), (self.byTheVelocity, self.timeStep)):
            for byTheAcceleration in (0.0, self.byTheAcceleration):
                move = byTheVelocity + byTheAcceleration
                states.append((U_np + move, dU + move, timeStepOfTheState))
        return states


class PenaltyConstraintsAtAState:
    """The penalty constraints at a state the solver evaluates them in, and what they add there to the squared
    frequencies of the degrees of freedom they couple: the row sums of the absolute value of their stiffness
    (:meth:`rowSums`).

    Parameters
    ----------
    dofsOfConstraint
        The constraints, each with the indices of its degrees of freedom in the numbering.
    massScaling
        :math:`1/\\sqrt{M_i}` per degree of freedom, with the lumped coefficient the increment divides by: the inertia
        where it is integrated by central differences, the damping where by forward Euler. Zero at a degree of freedom
        with a prescribed motion, which neither oscillates nor lets a spring oscillate it, and at a slave of a
        multi-point constraint.
    mpcTransformation
        The condensation of the multi-point constraints of the discrete system; None if it has none.
    U
        The solution the constraints are evaluated with.
    dU
        The increment they are evaluated with.
    timeStep
        The time step they are evaluated with.

    ``U`` and ``dU`` are kept, not copied: the row sums are to be taken before the solution moves on.
    """

    def __init__(
        self,
        dofsOfConstraint: dict,
        massScaling: np.ndarray,
        mpcTransformation,
        U: DofVector,
        dU: DofVector,
        timeStep: TimeStep,
    ):
        self._dofsOfConstraint = dofsOfConstraint
        self._massScaling = massScaling
        self._mpcTransformation = mpcTransformation
        self._U = U
        self._dU = dU
        self.timeStep = timeStep

    def rowSums(self, weightsOfTheRows: np.ndarray | None, nextIncrement: NextIncrement | None = None) -> np.ndarray:
        """The row sums of the absolute value of the constraints' stiffness, scaled by the lumped mass on both sides,
        with weights :math:`w_i` of the rows,

        .. math::

            r_i = \\frac{1}{w_i \\sqrt{M_i}} \\sum_j |K^\\mathrm{c}_{ij}| \\frac{w_j}{\\sqrt{M_j}}

        (:doc:`/theory/criticaltimestep`, "Penalty constraints" and "With carried weights"). Every constraint bounds its
        own, at the state or over the next increment
        (:meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.addBoundOfAbsoluteStiffnessTimes`). A
        penalty couples one field with itself, so a row holds the columns of its own order of integration only. A
        multi-point-constraint slave moves with its masters: its column is scaled by the sum of theirs, by the absolute
        value of its coefficients, and its row is folded onto them likewise.

        Parameters
        ----------
        weightsOfTheRows
            The weights :math:`w_i`, positive, one per degree of freedom; None for weights of one.
        nextIncrement
            The states the next increment can reach; None for the state alone.

        Returns
        -------
        numpy.ndarray
            The row sums, one per degree of freedom.
        """

        scalingOfTheColumns = scalingOfTheRows = self._massScaling
        if weightsOfTheRows is not None:
            scalingOfTheColumns = self._massScaling * weightsOfTheRows
            scalingOfTheRows = self._massScaling / weightsOfTheRows
        if self._mpcTransformation is not None:
            scalingOfTheColumns = self._mpcTransformation.slaveWeightsOfAbsoluteCoefficients(scalingOfTheColumns)

        rowSums = np.zeros_like(self._massScaling)
        with performancetiming.timeit("critical time step of penalty constraints"):
            for constraint, dofs in self._dofsOfConstraint.items():
                bound = np.zeros(constraint.nDof)
                constraint.addBoundOfAbsoluteStiffnessTimes(
                    self._U[constraint],
                    self._dU[constraint],
                    scalingOfTheColumns[dofs],
                    bound,
                    self.timeStep,
                    None if nextIncrement is None else nextIncrement.restrictedTo(constraint),
                )
                np.add.at(rowSums, dofs, bound)

        if self._mpcTransformation is not None:
            rowSums = self._mpcTransformation.foldRowSumsOfAbsoluteCoefficients(rowSums)
        return scalingOfTheRows * rowSums


class CriticalTimeStepWithThePenaltyConstraints(CriticalTimeStepOfAPart):
    """The critical time step of the parts with the penalty constraints -- contacts, supports and ties held by a
    penalty: the estimate of each part (:class:`CriticalTimeStepEstimateOfTheDofs`) with the row sums of the
    constraints added at the degrees of freedom they couple,

    .. math::

        \\omega_\\mathrm{max}^2 \\le \\max_i \\left(\\omega_i^2 + r_i\\right), \\qquad
        r_i = \\frac{1}{\\sqrt{M_i}} \\sum_j |K^\\mathrm{c}_{ij}| \\frac{1}{\\sqrt{M_j}} ,

    with :math:`\\omega_i^2` the part's bound of the squared frequency at the degree of freedom :math:`i` and
    :math:`\\boldsymbol{K}^\\mathrm{c}` the stiffness of the constraints
    (:meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.addBoundOfAbsoluteStiffnessTimes`). A constraint
    has no critical time step of its own: it raises the frequencies of the degrees of freedom it couples, so it lowers
    the critical time step only where it acts, and only by what it adds there.

    On a field integrated by forward Euler (a first-order nonlocal field, with a damping and no inertia), :math:`M` is
    the lumped damping and :math:`r_i` adds to the rate the part bounds, :math:`\\Delta t \\le 2/\\max_i(\\lambda_i +
    r_i)` -- a tie of a nonlocal field (:ref:`a nonlocal field across the tie <contact-tie-fields>`). The entities that
    carry their own inertia bound the fields of either order, each in its own block, and take the rows there; the
    finite elements bound no rate of such a field (Marmot's elements leave a first-order nonlocal field unbounded), so
    their bound takes the rows of those fields with :math:`\\lambda_i = 0`
    (:class:`CriticalTimeStepEstimateFromTheBoundOfEachDof`): the constraints' rate is bounded, the elements' own is
    not, as without the constraints.

    **With the weights of the entities.** Where the estimate of the entities takes its own row sums with weights
    (:attr:`CriticalTimeStepEstimate.weightsOfTheRows`), the rows of the constraints are taken with the same ones, at
    every degree of freedom the constraints couple, those outside the entities included: the two are then rows of one
    weighted matrix, whose largest row bounds the two together (:doc:`/theory/criticaltimestep`, "With carried
    weights").

    **The value is not the constraints' own.** It is the critical time step of the parts *with* the constraints' rows
    added at the degrees of freedom they couple, so it is never above the parts' own estimates as they were when it was
    taken; and a part estimated anew is estimated before it (the elements of a new mesh, the entities right before it),
    so it is never above their current ones either. The model's critical time step is nevertheless the minimum of all
    three (``NED._criticalTimeStepOfTheModel``), so that it needs no knowledge of which part has constraints: without
    constraints this value is infinite -- before their first estimate in a step, and from the estimate that finds the
    discrete system without any (:meth:`~CriticalTimeStepOfAPart.forget`), e.g. once the last particle has left a wall,
    so that the time increment it lowered can follow the parts again.

    **Policy: after every evaluation of the net force.** Increment :math:`n+1` integrates the net force
    :math:`\\boldsymbol{f}_n`, evaluated at the end of increment :math:`n`, over the average of its own time
    increment and the one before, :math:`\\tfrac{1}{2}(\\Delta t_n + \\Delta t_{n+1})`. :math:`\\Delta t_{n+1}` is set
    right after :math:`\\boldsymbol{f}_n`, so it has to be within the critical time step of the stiffness that force
    was evaluated with. The stiffness of a constraint follows the state of the contact -- which of its points are
    closed, and how deep --, which changes from increment to increment, and bounding it costs about as much as
    evaluating its force. So it is estimated right after the net force is, at the same state and on the same
    connectivity: at the start of a step and after every increment; and after a refinement, at the state on the new
    mesh, before the first increment on it. :math:`\\Delta t_n` was set with :math:`\\boldsymbol{f}_{n-1}`: stiffness
    that is new in :math:`\\boldsymbol{f}_n` -- a point that closed in increment :math:`n`, a point a contact search
    paired at its start -- is half an increment late, since the average still holds an increment taken without it
    (:doc:`/theory/criticaltimestep`, "What the estimate does not see").

    **Over the next increment, where the time increment follows the critical time step.** Lowered only, the time
    increment keeps the margin of a stiff state once met. Followed (``NED``'s ``follow-critical-time-step``), it is
    raised as soon as the stiffness falls, and stiffness that is new in :math:`\\boldsymbol{f}_{n+1}` would meet the
    raised increment. So the estimate at the state is followed by one over the states the next increment can reach
    (:class:`NextIncrement`, up to the largest time increment the estimate at the state allows), and the smaller of the
    two is kept: :math:`\\Delta t_{n+1}` is then within the critical time step of
    both forces it is averaged in, :math:`\\boldsymbol{f}_n` and :math:`\\boldsymbol{f}_{n+1}`, as far as the bound over
    the states holds (:doc:`/theory/criticaltimestep`, "Over the next increment"). Where the connectivity changes
    between the force and the next increment -- after a contact search --, the bound over the next increment is taken
    again on the new one.
    """

    def __init__(self):
        super().__init__("the parts with the penalty constraints")

    def take(self, criticalTimeStep: float):
        """Take a new critical time step of the parts with the penalty constraints.

        Parameters
        ----------
        criticalTimeStep
            The critical time step (:meth:`criticalTimeStepOfThePartsWith`).
        """

        self._take(CriticalTimeStepEstimate(criticalTimeStep))

    def lowerTo(self, criticalTimeStep: float):
        """Lower the last critical time step, if the one given is smaller: the same net force bounded over the next
        increment on a new pairing of the constraints. Not counted as an estimate of its own.

        Parameters
        ----------
        criticalTimeStep
            The critical time step (:meth:`criticalTimeStepOfThePartsWith`).
        """

        if criticalTimeStep < self.value:
            self.lastEstimate = CriticalTimeStepEstimate(criticalTimeStep)

    @staticmethod
    def criticalTimeStepOfThePartsWith(
        rowSumsOfThePenaltyConstraints: np.ndarray,
        system,
        elements: CriticalTimeStepOfTheElements,
        estimateOfTheEntities: CriticalTimeStepEstimateOfTheDofs | None,
        integratedByCentralDifferences: np.ndarray,
        mpcTransformation=None,
    ) -> float:
        """The critical time step of the parts with the row sums of the penalty constraints added.

        Parameters
        ----------
        rowSumsOfThePenaltyConstraints
            The row sums :math:`r_i` of the penalty constraints, one per degree of freedom of the numbering, taken with
            the weights of the estimate of the entities (:meth:`PenaltyConstraintsAtAState.rowSums`).
        system
            The discrete system.
        elements
            The critical time step of the finite elements, as last estimated.
        estimateOfTheEntities
            The estimate of the entities that carry their own inertia: the last one, or one that is being taken. None in
            a model without them.
        integratedByCentralDifferences
            One where a degree of freedom of the numbering is integrated by central differences, zero where by forward
            Euler or not at all: whether the elements add its row to a squared frequency or to a rate. The entities know
            the order of their own blocks.
        mpcTransformation
            The condensation of the multi-point constraints of the discrete system; None if it has none
            (:meth:`CriticalTimeStepOfTheElements.estimateFromTheBoundOfEachDof`).

        Returns
        -------
        float
            The critical time step.
        """

        estimates = [elements.estimateFromTheBoundOfEachDof(system, integratedByCentralDifferences, mpcTransformation)]
        if estimateOfTheEntities is not None:
            estimates.append(estimateOfTheEntities)
        return min(estimate.criticalTimeStep(rowSumsOfThePenaltyConstraints) for estimate in estimates)
