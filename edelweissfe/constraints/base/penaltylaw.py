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
"""
The laws of the penalty springs of the contact constraints: which springs a contact point gets, and how hard they pull.

A contact constraint is made of three pieces: its *contact points* (where the slave surface is, see
:mod:`~edelweissfe.constraints.base.contactpoints`), the *geometry* that pairs each of them with a point of the master
surface and measures where it is relative to that point, and the *law* that turns this into penalty springs
(:class:`~edelweissfe.constraints.base.penaltysprings.PenaltySprings`). The law is a separate object, held by the
constraint. It owns what differs from one law to the next, and nothing else:

- **its springs** (:meth:`PenaltyLaw.springs`): given, for the paired points, the area of each point, their gaps along
  the frozen normals, the normals and the displacement of each point from where it rests, the springs the law puts
  there -- their points, directions, forces, stiffnesses and stored energies;
- **how stiff they are**: its moduli, per unit area, such as the penalty modulus :math:`k` of the linear law, which the
  law is made with;
- **how it pairs** (:attr:`PenaltyLaw.pairsOnce`): anew in every search of the connectivity, or once, for good.

The constraint owns what every law shares: the contact points and where they are, the search and the pairing, the
relative position and the gap, the force and the tangent of the springs on the nodes, the bound of their stiffness for
the critical time step (:mod:`~edelweissfe.constraints.base.penaltysprings`), the state of the points in a checkpoint,
and the outputs, which it derives from the springs alone. So a new law takes its place without touching the
constraint.

Three kinds of law exist:

- :class:`ContactPenaltyLaw`: *contact*, a unilateral normal spring at every point whose gap is closed. Its normal
  force follows from the gap alone (:meth:`ContactPenaltyLaw.normalForce`), which is also what the node-based contacts
  (one gap per slave node) ask of it, and so does the augmented Lagrange of the node-to-surface contact
  (:meth:`ContactPenaltyLaw.augmentedNormalForce`, :meth:`ContactPenaltyLaw.updatedMultiplier`).
  :class:`LinearPenaltyLaw` and :class:`QuadraticPenaltyLaw`.
- :class:`TiedPenaltyLaw`: a *tie*, paired once and held in every direction by a linear spring along every axis.
- :class:`CoulombFrictionPenaltyLaw`: contact with *Coulomb friction*, the normal spring of a contact law and, at the
  closed points, tangential springs that stick up to the friction cone and slip on it. It has a history, the *stick
  point* of every point, which the constraint keeps for it (:attr:`PenaltyLaw.keepsStickPoints`).

Sign convention: the gap :math:`g` is negative when the surfaces penetrate, and the force :math:`f` of a spring
carries the sign of its stretch, i.e. :math:`f_n \\le 0` in contact. The stiffness :math:`\\mathrm{d}f/\\mathrm{d}g` is
then positive for :math:`g < 0`. The area :math:`A` is the one the contact point represents: a nodal tributary area in
node-based formulations, a quadrature weight times the facet measure in integrated ones, each times the out-of-plane
extent :math:`b` (1 in 3D, the thickness of a plane model, :math:`2 \\pi r` in an axisymmetric one;
:ref:`contact-out-of-plane`).
"""

from abc import ABC, abstractmethod

import numpy as np

from edelweissfe.constraints.base.penaltysprings import PenaltySprings
from edelweissfe.utils.facetcontactgeometry import rowDot, tangentDirections


class PenaltyLaw(ABC):
    """The law of the penalty springs of a contact constraint: the springs it puts at the paired contact points, and
    whether it pairs them once or anew in every search. See the module documentation for what a law owns and what the
    constraint owns."""

    #: The name of the law, as the input file spells it (the ``type`` option of the contact constraints).
    name: str

    #: How the constraint pairs the contact points for this law. False: anew in every search of the connectivity, with
    #: the closest point of the closest facet of the master, as the point slides along it (contact, friction). True:
    #: once, at the first search, with the closest point of its closest facet, mapped onto the facet's parent face: that
    #: *material* point of the master, for good, and the gap or overlap it has then is where it rests (a tie).
    pairsOnce: bool = False

    #: Whether every contact point has a *stick point*, a history (friction, :ref:`contact-friction`): the resting
    #: offset :math:`\boldsymbol{r}_0` of a point then leads to where it sticks. The constraint moves the stick point by
    #: the slip of the law (:meth:`springsAndSlips`) when an increment is accepted, and keeps it when it pairs the point
    #: anew.
    keepsStickPoints: bool = False

    @abstractmethod
    def springs(
        self,
        areas: np.ndarray,
        gaps: np.ndarray,
        normals: np.ndarray,
        displacementsFromRest: np.ndarray | None = None,
    ) -> list[PenaltySprings]:
        """The penalty springs at the paired contact points.

        Parameters
        ----------
        areas
            The area of each point.
        gaps
            The gap of each point along its normal, negative in contact, as the law sees it (beyond an initial overlap
            the constraint does not count).
        normals
            The unit normal of the master at each point, frozen at the pairing, (nPoints, nDim).
        displacementsFromRest
            The vector from where each point rests to where it is, (nPoints, nDim): from its master point, less the
            resting offset of a point paired once. None from a constraint that measures gaps only (the contact with a
            rigid body), which takes contact laws only.

        Returns
        -------
        list[PenaltySprings]
            The springs, each set along one direction per point; empty if there is none.
        """

    def springsAndSlips(
        self, areas: np.ndarray, gaps: np.ndarray, normals: np.ndarray, displacementsFromRest: np.ndarray
    ) -> tuple[list[PenaltySprings], np.ndarray]:
        """The springs (:meth:`springs`) and the slips, how far the stick point of each point moves at this state: one
        rule gives both for a law that keeps stick points. Without stick points, the slips are zero.

        Parameters
        ----------
        areas
            The area of each point.
        gaps
            The gap of each point along its normal, as the law sees it.
        normals
            The unit normal of the master at each point, (nPoints, nDim).
        displacementsFromRest
            The vector from where each point rests to where it is, (nPoints, nDim).

        Returns
        -------
        tuple[list[PenaltySprings], numpy.ndarray]
            The springs, and the slip of each point, (nPoints, nDim).
        """

        springs = self.springs(areas, gaps, normals, displacementsFromRest)
        return springs, np.zeros_like(displacementsFromRest)


class ContactPenaltyLaw(PenaltyLaw):
    """Contact: a unilateral normal spring. A point gets one spring, along its normal, while its gap is closed
    (negative); its normal force follows from the gap alone. Every method works element-wise on arrays of points as
    well as on single points."""

    def isClosed(self, gap: float | np.ndarray) -> bool | np.ndarray:
        """Whether the contact points with these gaps transmit a force: while they penetrate.

        Parameters
        ----------
        gap
            The gap(s), negative in contact.

        Returns
        -------
        bool or numpy.ndarray
            True where the gap is closed.
        """

        return gap < 0.0

    @abstractmethod
    def normalForce(
        self, area: float | np.ndarray, gap: float | np.ndarray
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        """The normal force at closed contact points and its derivative with respect to the gap.

        Parameters
        ----------
        area
            The area of the contact point(s).
        gap
            The gap(s), negative in contact.

        Returns
        -------
        tuple
            The normal force(s) :math:`f_n` and the stiffness :math:`\\mathrm{d}f_n/\\mathrm{d}g`.
        """

    @abstractmethod
    def storedEnergy(self, area: float | np.ndarray, gap: float | np.ndarray) -> float | np.ndarray:
        """The energy stored in the penalty springs of closed contact points, :math:`\\Pi(g)` with
        :math:`\\mathrm{d}\\Pi/\\mathrm{d}g = f_n`: the potential whose gradient is the contact force.

        Parameters
        ----------
        area
            The area of the contact point(s).
        gap
            The gap(s), negative in contact.

        Returns
        -------
        float or numpy.ndarray
            The stored energy, non-negative.
        """

    def augmentedNormalForce(
        self,
        area: float | np.ndarray,
        gap: float | np.ndarray,
        multiplier: float | np.ndarray,
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        """The normal force of an augmented Lagrange with the multiplier :math:`\\lambda \\le 0`, for a gap of either
        sign, and its derivative with respect to the gap: the Macaulay bracket of the augmented trial force,

        .. math::

            f_n = \\min\\big(0,\\; \\lambda + \\hat f(g)\\big),

        where :math:`\\hat f` is :meth:`normalForce` continued to open gaps as an odd function,
        :math:`\\hat f(g) = -f(-g)` for :math:`g \\ge 0`, so that the force and its stiffness are continuous at
        :math:`g = 0`. For the linear law, :math:`\\hat f(g) = k A\\, g`, this is the augmented Lagrange of Simo and
        Laursen (1992); for the quadratic law, :math:`\\hat f(g) = -\\tfrac{1}{2} k A\\, g |g|`. A point presses while
        the trial force is compressive, at an open gap as long as its multiplier is not used up; without a multiplier
        this is :meth:`normalForce` at a closed gap and no force at an open one. See the theory,
        :ref:`augmented-lagrange`.

        Parameters
        ----------
        area
            The area of the contact point(s).
        gap
            The gap(s), negative in contact.
        multiplier
            The multiplier(s) :math:`\\lambda`, a force, non-positive.

        Returns
        -------
        tuple
            The normal force(s) :math:`f_n`, zero where the point does not press, and the stiffness
            :math:`\\mathrm{d}f_n/\\mathrm{d}g`, zero there as well.
        """

        closed = gap < 0.0
        force, stiffness = self.normalForce(area, np.where(closed, gap, -gap))
        trialForce = multiplier + np.where(closed, force, -force)
        presses = trialForce < 0.0
        # [()] makes a scalar of the 0-d result for a single point, and leaves an array of points as it is
        return np.where(presses, trialForce, 0.0)[()], np.where(presses, stiffness, 0.0)[()]

    def updatedMultiplier(
        self,
        area: float | np.ndarray,
        gap: float | np.ndarray,
        multiplier: float | np.ndarray,
    ) -> float | np.ndarray:
        """The Uzawa update of the multiplier of an augmented Lagrange at an accepted state: the augmented normal
        force there, :math:`\\lambda \\leftarrow \\min(0, \\lambda + \\hat f(g))` (:meth:`augmentedNormalForce`). It
        transfers the force of the penalty spring to the multiplier, and releases a multiplier at an open gap by
        the same continued law, in the unit of a force for every law.

        Parameters
        ----------
        area
            The area of the contact point(s).
        gap
            The converged gap(s), negative in contact.
        multiplier
            The multiplier(s) of the increment, a force, non-positive.

        Returns
        -------
        float or numpy.ndarray
            The multiplier(s) of the next increment, non-positive.
        """

        return self.augmentedNormalForce(area, gap, multiplier)[0]

    def springs(self, areas, gaps, normals, displacementsFromRest=None):
        """One spring along the normal at every closed point, its force and stiffness :meth:`normalForce`, its
        energy :meth:`storedEnergy`; see :meth:`PenaltyLaw.springs`. The displacements from rest are not needed: a
        contact point rests on its master point."""

        closed = np.flatnonzero(self.isClosed(gaps))
        if not len(closed):
            return []
        areasOfClosed, gapsOfClosed = areas[closed], gaps[closed]
        forces, stiffness = self.normalForce(areasOfClosed, gapsOfClosed)
        return [
            PenaltySprings(closed, normals[closed], forces, stiffness, self.storedEnergy(areasOfClosed, gapsOfClosed))
        ]


class LinearPenaltyLaw(ContactPenaltyLaw):
    """:math:`f_n = k A \\, g`: a linear spring with the constant stiffness :math:`k A`, which jumps from zero when the
    gap closes.

    Parameters
    ----------
    penalty
        The penalty modulus :math:`k`: traction per penetration.
    """

    name = "linear"

    def __init__(self, penalty: float):
        self.penalty = penalty

    def normalForce(self, area, gap):
        stiffness = self.penalty * area
        return stiffness * gap, stiffness

    def storedEnergy(self, area, gap):
        return 0.5 * (self.penalty * area) * gap**2


class QuadraticPenaltyLaw(ContactPenaltyLaw):
    """:math:`f_n = -\\tfrac{1}{2} k A \\, g^2`: a spring that stiffens with the penetration, its stiffness
    :math:`-k A \\, g` rising continuously from zero when the gap closes.

    Parameters
    ----------
    penalty
        The penalty modulus :math:`k`: traction per penetration squared.
    """

    name = "quadratic"

    def __init__(self, penalty: float):
        self.penalty = penalty

    def normalForce(self, area, gap):
        return -0.5 * (self.penalty * area) * gap**2, -(self.penalty * area) * gap

    def storedEnergy(self, area, gap):
        return -(self.penalty * area) * gap**3 / 6.0


class TiedPenaltyLaw(PenaltyLaw):
    """A tie: each point is paired once, and held where it rests by a linear spring along every axis, in tension and
    in compression.

    The constraint pairs each point once, and the vector from its master point to it at the pairing is where it rests
    (:ref:`contact-tie`). Along every axis :math:`\\boldsymbol{e}_i`, the
    stretch of the spring is the displacement of the point from rest in that direction, :math:`d_i`, its force
    :math:`f_i = k A\\, d_i`, its stiffness :math:`k A`, its energy :math:`\\tfrac{1}{2} k A\\, d_i^2`. Together the
    springs pull the point back along its whole displacement from rest with the stiffness :math:`k A`, whichever way it
    moves.

    It is a contact that never opens and never slides, the stick of a friction law that never slips.

    Parameters
    ----------
    penalty
        The penalty modulus :math:`k` along every axis, per unit area.
    """

    name = "tied"

    pairsOnce = True

    def __init__(self, penalty: float):
        self.penalty = penalty

    def springs(self, areas, gaps, normals, displacementsFromRest=None):
        """One spring along every axis at every point; see :meth:`PenaltyLaw.springs`."""

        everyPoint = np.arange(len(displacementsFromRest))
        springs = []
        for axis, direction in enumerate(np.eye(displacementsFromRest.shape[1])):
            springs.append(
                PenaltySprings.linear(
                    everyPoint,
                    np.broadcast_to(direction, displacementsFromRest.shape),
                    self.penalty * areas,
                    displacementsFromRest[:, axis],
                )
            )
        return springs


class CoulombFrictionPenaltyLaw(PenaltyLaw):
    """Contact with Coulomb friction (:ref:`contact-friction`): at every closed point the normal spring of a contact
    law, and tangential springs of the penalty :math:`k_t` per unit area that hold the point at its stick point. The
    point sticks while their force is within the friction cone :math:`\\mu |f_n|`. Beyond it, the point slips: the force
    returns to the cone, and the stick point follows the point by the slip (the radial return).

    Parameters
    ----------
    contactLaw
        The law of the normal springs.
    frictionCoefficient
        The Coulomb coefficient :math:`\\mu`, positive.
    tangentPenalty
        The tangential penalty :math:`k_t` per unit area, positive.
    """

    keepsStickPoints = True

    def __init__(self, contactLaw: ContactPenaltyLaw, frictionCoefficient: float, tangentPenalty: float):
        if not frictionCoefficient > 0.0:
            raise ValueError("The friction coefficient must be positive; without friction, use the contact law alone.")
        if not tangentPenalty > 0.0:
            raise ValueError("The tangential penalty must be positive: without it, nothing holds a point that sticks.")
        self.contactLaw = contactLaw
        self.frictionCoefficient = frictionCoefficient
        self.tangentPenalty = tangentPenalty
        self.name = f"{contactLaw.name}, Coulomb friction mu={frictionCoefficient:g}"

    def springs(self, areas, gaps, normals, displacementsFromRest):
        """The springs of :meth:`springsAndSlips`; see :meth:`PenaltyLaw.springs`. The displacements from rest are
        needed here."""

        return self.springsAndSlips(areas, gaps, normals, displacementsFromRest)[0]

    def springsAndSlips(self, areas, gaps, normals, displacementsFromRest):
        """The normal spring of the contact law at every closed point, with the tangential springs and the slip of
        Coulomb's rule (:meth:`tangentialSprings`). The stick point of an open point follows it: its slip is the whole
        tangential part of its displacement from rest. See :meth:`PenaltyLaw.springsAndSlips`."""

        slips = displacementsFromRest - rowDot(normals, displacementsFromRest)[:, None] * normals
        normalSprings = self.contactLaw.springs(areas, gaps, normals)
        if not normalSprings:
            return [], slips
        (normal,) = normalSprings
        tangential, slips[normal.points] = self.tangentialSprings(
            normal.points,
            areas[normal.points],
            normal.forces,
            normal.stiffness,
            normals[normal.points],
            displacementsFromRest[normal.points],
        )
        return [normal] + tangential, slips

    def tangentialSprings(
        self,
        points: np.ndarray,
        areas: np.ndarray,
        normalForces: np.ndarray,
        normalStiffness: np.ndarray,
        normals: np.ndarray,
        displacementsFromRest: np.ndarray,
    ) -> tuple[list[PenaltySprings], np.ndarray]:
        """Coulomb's rule at closed points: their tangential springs, and their slips (:ref:`contact-friction`).

        With the length :math:`d` and the direction :math:`\\boldsymbol{s}` of the tangential part of the displacement
        from rest, each point gets

        - a spring along :math:`\\boldsymbol{s}`: sticking, of the force :math:`k_t A\\, d` and the stiffness
          :math:`k_t A`; slipping, of the force :math:`\\mu |f_n|`, no stiffness, and the coupling :math:`-\\mu\\,
          \\mathrm{d}f_n/\\mathrm{d}g` to the gap;
        - in 3D, a spring along :math:`\\bar{\\boldsymbol{n}} \\times \\boldsymbol{s}` without force: of the stiffness
          :math:`k_t A` sticking, :math:`\\mu |f_n| / d` slipping, as the direction of the force turns with the stretch.

        Together they are the consistent tangent of the radial return. The slip is :math:`(d - \\mu |f_n| / (k_t A))\\,
        \\boldsymbol{s}`.

        Parameters
        ----------
        points
            The points the springs are at (indices the springs carry).
        areas
            The area of each point.
        normalForces
            The normal force :math:`f_n` of each point, negative in contact.
        normalStiffness
            Its stiffness :math:`\\mathrm{d}f_n/\\mathrm{d}g`.
        normals
            The unit normal of each point, (nPoints, nDim).
        displacementsFromRest
            The displacement of each point from its stick point, (nPoints, nDim).

        Returns
        -------
        tuple[list[PenaltySprings], numpy.ndarray]
            The springs, and the slip of each point, (nPoints, nDim).
        """

        nPoints, nDim = displacementsFromRest.shape
        tangentialStiffness = self.tangentPenalty * areas
        tangentialStretches = displacementsFromRest - rowDot(normals, displacementsFromRest)[:, None] * normals
        lengths = np.linalg.norm(tangentialStretches, axis=1)
        slipLimits = -self.frictionCoefficient * normalForces
        slipping = tangentialStiffness * lengths > slipLimits
        forces = np.where(slipping, slipLimits, tangentialStiffness * lengths)

        stretched = lengths > 0.0
        directions = np.zeros((nPoints, nDim))
        directions[stretched] = tangentialStretches[stretched] / lengths[stretched, None]
        for point in np.flatnonzero(~stretched):
            directions[point] = tangentDirections(normals[point])[0]

        # f^2 / (2 k_t A): sticking, k_t A d^2 / 2; a point without area has neither force nor energy, and never slips
        energies = 0.5 * forces * np.divide(forces, tangentialStiffness, out=np.zeros(nPoints), where=forces > 0.0)
        slipsAlong = np.zeros(nPoints)
        slipsAlong[slipping] = lengths[slipping] - slipLimits[slipping] / tangentialStiffness[slipping]

        couplingOfSlipping = -self.frictionCoefficient * normalStiffness
        springs = [
            PenaltySprings(
                points,
                directions,
                forces,
                np.where(slipping, 0.0, tangentialStiffness),
                energies,
                coupledDirections=normals,
                couplingStiffness=np.where(slipping, couplingOfSlipping, 0.0) if slipping.any() else None,
                largestStiffness=tangentialStiffness,
                largestCouplingStiffness=couplingOfSlipping,
            )
        ]
        if nDim == 3:
            transverseStiffness = tangentialStiffness.copy()
            transverseStiffness[slipping] = slipLimits[slipping] / lengths[slipping]
            springs.append(
                PenaltySprings(
                    points,
                    np.cross(normals, directions),
                    np.zeros(nPoints),
                    transverseStiffness,
                    np.zeros(nPoints),
                    largestStiffness=tangentialStiffness,
                )
            )
        return springs, slipsAlong[:, None] * directions


#: The penalty laws of contact, by the name the input file gives them.
penaltyLaws = {law.name: law for law in (LinearPenaltyLaw, QuadraticPenaltyLaw)}

#: The penalty laws of a constraint that can also tie its points to the master surface
#: (:mod:`~edelweissfe.constraints.surfacetodeformablesurfacepenalty`): those of contact, and the tie.
penaltyLawsAndTheTie = penaltyLaws | {TiedPenaltyLaw.name: TiedPenaltyLaw}


def penaltyLaw(contactType: str, penalty: float, laws: dict = penaltyLaws) -> PenaltyLaw:
    """The penalty law an input file names, case-insensitively, with its penalty modulus.

    Parameters
    ----------
    contactType
        The ``type`` option of a contact constraint: 'linear' or 'quadratic', or 'tied' where a constraint can tie.
    penalty
        The ``penalty`` option, the modulus of the law.
    laws
        The laws the constraint accepts, by name: :data:`penaltyLaws`, or :data:`penaltyLawsAndTheTie`.

    Returns
    -------
    PenaltyLaw
        The law.
    """

    law = laws.get(contactType.lower())
    if law is None:
        raise ValueError(
            f"Constraint type '{contactType.lower()}' is not supported. Use "
            + " or ".join(f"'{name}'" for name in laws)
            + "."
        )
    return law(penalty)
