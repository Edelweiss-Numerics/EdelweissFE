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

- **its springs** (:meth:`PenaltyLaw.springs`): given, for the paired points, their gaps along the frozen normals, the
  normals, the penalty times the area of each point and the displacement of each point from where it rests, the
  springs the law puts there -- their points, directions, forces, stiffnesses and stored energies;
- **how it pairs** (:attr:`PenaltyLaw.pairsOnce`): anew in every search of the connectivity, or once, for good.

The constraint owns what every law shares: the contact points and where they are, the search and the pairing, the
relative position and the gap, the force and the tangent of the springs on the nodes, the bound of their stiffness for
the critical time step (:mod:`~edelweissfe.constraints.base.penaltysprings`), the state of the points in a checkpoint,
and the outputs, which it derives from the springs alone. So a new law takes its place without touching the
constraint.

Three kinds of law exist:

- :class:`ContactPenaltyLaw`: *contact*, a unilateral normal spring at every point whose gap is closed. Its normal
  force follows from the gap alone (:meth:`ContactPenaltyLaw.normalForce`), which is also what the node-based contacts
  (one gap per slave node) ask of it. :class:`LinearPenaltyLaw` and :class:`QuadraticPenaltyLaw`.
- :class:`TiedPenaltyLaw`: a *tie*, paired once and held in every direction by a linear spring along every axis.
- :class:`CoulombFrictionPenaltyLaw`: contact with *Coulomb friction*, the normal spring of a contact law and, at the
  closed points, tangential springs that stick up to the friction cone and slip on it. It pairs anew and keeps a
  *stick point* for every point (:attr:`PenaltyLaw.keepsStickPoints`): where the point rests, its history, which it
  moves where the point slips (:meth:`PenaltyLaw.springsAndSlips`). The constraint keeps the stick points: it moves them
  by the slips when an increment is accepted, and carries them to the new master points when it pairs the points anew
  (:ref:`contact-friction`). The node-based contact takes its tangential springs too
  (:meth:`CoulombFrictionPenaltyLaw.tangentialSprings`), so Coulomb's rule is written once.

Sign convention: the gap :math:`g` is negative when the surfaces penetrate, and the force :math:`f` of a spring
carries the sign of its stretch, i.e. :math:`f_n \\le 0` in contact. The stiffness :math:`\\mathrm{d}f/\\mathrm{d}g` is
then positive for :math:`g < 0`. ``penaltyTimesArea`` is the penalty modulus times the area the contact point
represents: a nodal tributary area in node-based formulations, a quadrature weight times the facet measure in integrated
ones, each times the out-of-plane extent :math:`b` (1 in 3D, the thickness of a plane model, :math:`2 \\pi r` in an
axisymmetric one; :ref:`contact-out-of-plane`).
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

    #: Whether the law keeps a *stick point* for every contact point, its history: the resting offset
    #: :math:`\boldsymbol{r}_0` of a point paired anew is then where the point sticks, and moves where it slips
    #: (friction). The constraint moves the stick points by the slips of the law (:meth:`springsAndSlips`) at the
    #: evaluation of an accepted increment, and carries a stick point to the new master point of a point it pairs anew,
    #: so that it stays where it is (:ref:`contact-friction`). False: a point rests on its master point (contact), or
    #: where it was paired, for good (the tie).
    keepsStickPoints: bool = False

    @abstractmethod
    def springs(
        self,
        penaltyTimesArea: np.ndarray,
        gaps: np.ndarray,
        normals: np.ndarray,
        displacementsFromRest: np.ndarray | None = None,
    ) -> list[PenaltySprings]:
        """The penalty springs at the paired contact points.

        Parameters
        ----------
        penaltyTimesArea
            The penalty modulus times the area of each point.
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
        self, penaltyTimesArea: np.ndarray, gaps: np.ndarray, normals: np.ndarray, displacementsFromRest: np.ndarray
    ) -> tuple[list[PenaltySprings], np.ndarray]:
        """The springs (:meth:`springs`), and how far the stick point of each paired point moves at this state, from
        one evaluation of the law: for a law that keeps stick points (:attr:`keepsStickPoints`), whose rule gives both
        at once. The arguments are those of :meth:`springs`.

        Parameters
        ----------
        penaltyTimesArea
            The penalty modulus times the area of each point.
        gaps
            The gap of each point along its normal, as the law sees it.
        normals
            The unit normal of the master at each point, (nPoints, nDim).
        displacementsFromRest
            The vector from where each point rests, its stick point, to where it is, (nPoints, nDim).

        Returns
        -------
        tuple[list[PenaltySprings], numpy.ndarray]
            The springs, and the move of each stick point, (nPoints, nDim): zero here, a law without stick points moves
            none.
        """

        return self.springs(penaltyTimesArea, gaps, normals, displacementsFromRest), np.zeros_like(
            displacementsFromRest
        )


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
        self, penaltyTimesArea: float | np.ndarray, gap: float | np.ndarray
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        """The normal force at closed contact points and its derivative with respect to the gap.

        Parameters
        ----------
        penaltyTimesArea
            The penalty modulus times the area of the contact point(s).
        gap
            The gap(s), negative in contact.

        Returns
        -------
        tuple
            The normal force(s) :math:`f_n` and the stiffness :math:`\\mathrm{d}f_n/\\mathrm{d}g`.
        """

    @abstractmethod
    def storedEnergy(self, penaltyTimesArea: float | np.ndarray, gap: float | np.ndarray) -> float | np.ndarray:
        """The energy stored in the penalty springs of closed contact points, :math:`\\Pi(g)` with
        :math:`\\mathrm{d}\\Pi/\\mathrm{d}g = f_n`: the potential whose gradient is the contact force.

        Parameters
        ----------
        penaltyTimesArea
            The penalty modulus times the area of the contact point(s).
        gap
            The gap(s), negative in contact.

        Returns
        -------
        float or numpy.ndarray
            The stored energy, non-negative.
        """

    def springs(self, penaltyTimesArea, gaps, normals, displacementsFromRest=None):
        """One spring along the normal at every closed point, its force and stiffness :meth:`normalForce`, its
        energy :meth:`storedEnergy`; see :meth:`PenaltyLaw.springs`. The displacements from rest are not needed: a
        contact point rests on its master point."""

        closed = np.flatnonzero(self.isClosed(gaps))
        if not len(closed):
            return []
        penaltyTimesAreaOfClosed, gapsOfClosed = penaltyTimesArea[closed], gaps[closed]
        forces, stiffness = self.normalForce(penaltyTimesAreaOfClosed, gapsOfClosed)
        return [
            PenaltySprings(
                closed, normals[closed], forces, stiffness, self.storedEnergy(penaltyTimesAreaOfClosed, gapsOfClosed)
            )
        ]


class LinearPenaltyLaw(ContactPenaltyLaw):
    """:math:`f_n = k A \\, g`: a linear spring with the constant stiffness :math:`k A`, which jumps from zero when the
    gap closes."""

    name = "linear"

    def normalForce(self, penaltyTimesArea, gap):
        return penaltyTimesArea * gap, penaltyTimesArea

    def storedEnergy(self, penaltyTimesArea, gap):
        return 0.5 * penaltyTimesArea * gap**2


class QuadraticPenaltyLaw(ContactPenaltyLaw):
    """:math:`f_n = -\\tfrac{1}{2} k A \\, g^2`: a spring that stiffens with the penetration, its stiffness
    :math:`-k A \\, g` rising continuously from zero when the gap closes."""

    name = "quadratic"

    def normalForce(self, penaltyTimesArea, gap):
        return -0.5 * penaltyTimesArea * gap**2, -penaltyTimesArea * gap

    def storedEnergy(self, penaltyTimesArea, gap):
        return -penaltyTimesArea * gap**3 / 6.0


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

    A tie of a scalar field (the nonlocal field of gradient-enhanced bodies) takes the same springs, with the jump of
    the field across the tie as the one component of the displacement from rest: one spring at every point, of the
    stiffness :math:`\\kappa A`, that holds the two sides at the same value (see :ref:`a nonlocal field across the tie
    <contact-tie-fields>`).
    """

    name = "tied"

    pairsOnce = True

    def springs(self, penaltyTimesArea, gaps, normals, displacementsFromRest=None):
        """One spring along every axis at every point; see :meth:`PenaltyLaw.springs`."""

        everyPoint = np.arange(len(displacementsFromRest))
        springs = []
        for axis, direction in enumerate(np.eye(displacementsFromRest.shape[1])):
            springs.append(
                PenaltySprings.linear(
                    everyPoint,
                    np.broadcast_to(direction, displacementsFromRest.shape),
                    penaltyTimesArea,
                    displacementsFromRest[:, axis],
                )
            )
        return springs


class CoulombFrictionPenaltyLaw(PenaltyLaw):
    """Contact with Coulomb friction: at every closed point the normal spring of a contact law, and tangential springs
    that hold the point at its stick point up to the friction cone :math:`\\mu |f_n|` and slip on it (the theory:
    :ref:`contact-friction`).

    Every point rests at its stick point, the resting offset :math:`\\boldsymbol{r}_0`, which the constraint keeps
    (:attr:`~PenaltyLaw.keepsStickPoints`). The tangential part of its displacement from rest,
    :math:`\\boldsymbol{d}_t = (\\boldsymbol{I} - \\bar{\\boldsymbol{n}} \\otimes \\bar{\\boldsymbol{n}})\\,
    \\boldsymbol{d}`, stretches a spring of the tangential penalty :math:`k_t A` along its direction
    :math:`\\boldsymbol{s}`: the elastic predictor of its force is :math:`k_t A |\\boldsymbol{d}_t|`. Within the cone,
    the point sticks; beyond it, it slips, its force returns to the cone, :math:`\\mu |f_n|`, and its stick point moves
    after it by the slip (:meth:`slips`), so that the force at the moved stick point is on the cone (the radial return).
    It pairs anew in every search, as the point slides along the master.

    Parameters
    ----------
    contactLaw
        The law of the normal springs.
    frictionCoefficient
        The Coulomb coefficient :math:`\\mu`, positive.
    tangentialPenaltyFactor
        The tangential penalty over the normal one, :math:`k_t / k`, positive.
    """

    keepsStickPoints = True

    def __init__(self, contactLaw: ContactPenaltyLaw, frictionCoefficient: float, tangentialPenaltyFactor: float = 1.0):
        if not frictionCoefficient > 0.0:
            raise ValueError("The friction coefficient must be positive; without friction, use the contact law alone.")
        if not tangentialPenaltyFactor > 0.0:
            raise ValueError("The tangential penalty must be positive: without it, nothing holds a point that sticks.")
        self.contactLaw = contactLaw
        self.frictionCoefficient = frictionCoefficient
        self.tangentialPenaltyFactor = tangentialPenaltyFactor
        self.name = f"{contactLaw.name}, Coulomb friction mu={frictionCoefficient:g}"

    def springs(self, penaltyTimesArea, gaps, normals, displacementsFromRest):
        """The springs of :meth:`springsAndSlips`; see :meth:`PenaltyLaw.springs`. The displacements from rest are
        needed: the tangential springs hold a point at its stick point."""

        return self.springsAndSlips(penaltyTimesArea, gaps, normals, displacementsFromRest)[0]

    def springsAndSlips(self, penaltyTimesArea, gaps, normals, displacementsFromRest):
        """The normal spring of the contact law at every closed point, and there the tangential springs and the slips
        of Coulomb's rule (:meth:`tangentialSprings`): a closed point that slips moves its stick point, one that
        sticks does not. An open point carries no force, and its stick point follows it: it slips by the whole
        tangential part of its displacement from rest. See :meth:`PenaltyLaw.springsAndSlips`."""

        slips = displacementsFromRest - rowDot(normals, displacementsFromRest)[:, None] * normals
        normalSprings = self.contactLaw.springs(penaltyTimesArea, gaps, normals)
        if not normalSprings:
            return [], slips
        (normal,) = normalSprings
        tangential, slips[normal.points] = self.tangentialSprings(
            normal.points,
            self.tangentialPenaltyFactor * penaltyTimesArea[normal.points],
            normal.forces,
            normal.stiffness,
            normals[normal.points],
            displacementsFromRest[normal.points],
        )
        return [normal] + tangential, slips

    def tangentialSprings(
        self,
        points: np.ndarray,
        tangentialStiffness: np.ndarray,
        normalForces: np.ndarray,
        normalStiffness: np.ndarray,
        normals: np.ndarray,
        displacementsFromRest: np.ndarray,
    ) -> tuple[list[PenaltySprings], np.ndarray]:
        """Coulomb's rule at closed points: their tangential springs, and their slips.

        The tangential stretch :math:`\\boldsymbol{d}_t` (the part of the displacement from rest normal to
        :math:`\\bar{\\boldsymbol{n}}`) of length :math:`d` and direction :math:`\\boldsymbol{s}` (any direction of the
        tangent plane where it is zero) gives the elastic predictor :math:`k_t A\\, d`. Each point gets

        - a spring along :math:`\\boldsymbol{s}`, of the stretch :math:`d`: sticking, the force :math:`k_t A\\, d` and
          the stiffness :math:`k_t A`; slipping (:math:`k_t A\\, d > \\mu |f_n|`), the force on the cone,
          :math:`\\mu |f_n|`, the stiffness zero, and the coupling :math:`-\\mu\\, \\mathrm{d}f_n/\\mathrm{d}g` to the
          gap (:attr:`~edelweissfe.constraints.base.penaltysprings.PenaltySprings.couplingStiffness`); its energy is
          that of the force at the stick point, :math:`f^2 / (2 k_t A)`;
        - in 3D, a spring along :math:`\\boldsymbol{q} = \\bar{\\boldsymbol{n}} \\times \\boldsymbol{s}`, of the
          stretch zero, without force: the stiffness :math:`k_t A` sticking, :math:`\\mu |f_n| / d` slipping, as the
          direction of the force turns with the stretch.

        Together they are the consistent tangent of the radial return. A point may switch between stick and slip
        within the next increment: the critical time step takes the stiffness of sticking, :math:`k_t A`, along both
        also while it slips (:attr:`~edelweissfe.constraints.base.penaltysprings.PenaltySprings.largestStiffness`), and
        the coupling of slipping also while it sticks
        (:attr:`~edelweissfe.constraints.base.penaltysprings.PenaltySprings.largestCouplingStiffness`). The slip of a
        point that slips is :math:`(d - \\mu |f_n| / (k_t A))\\, \\boldsymbol{s}`: the move of its stick point that
        puts it on the cone.

        Parameters
        ----------
        points
            The points the springs are at (indices the springs carry).
        tangentialStiffness
            The tangential penalty times the area of each point, :math:`k_t A`.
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


def penaltyLaw(contactType: str, laws: dict = penaltyLaws) -> PenaltyLaw:
    """The penalty law an input file names, case-insensitively.

    Parameters
    ----------
    contactType
        The ``type`` option of a contact constraint: 'linear' or 'quadratic', or 'tied' where a constraint can tie.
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
    return law()
