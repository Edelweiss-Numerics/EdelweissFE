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
  (one gap per slave node) ask of it. :class:`LinearPenaltyLaw` and :class:`QuadraticPenaltyLaw`; either shifted by a
  clearance, :class:`ClearancePenaltyLaw`; and a table of pressures, :class:`TabularPenaltyLaw`. The last two are the
  pressure-overclosure relationships of Abaqus' ``*SURFACE BEHAVIOR`` (Abaqus Interactions Guide 2026x, "Contact
  Pressure-Overclosure Relationships").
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

    #: The gap below which a point paired anew carries a force (:meth:`ContactPenaltyLaw.isClosed`), which the search
    #: must reach (``searchDistance``): 0 for a contact that closes once a point penetrates, Abaqus' clearance
    #: :math:`c_0` for one that closes before (:class:`ClearancePenaltyLaw`, :class:`TabularPenaltyLaw`); 0 for a law
    #: that pairs once.
    clearance: float = 0.0

    @classmethod
    def fromOptions(
        cls, penalty: float | None, clearance: float = 0.0, pressureOverclosureTable: str | None = None
    ) -> "PenaltyLaw":
        """The law of the options of a constraint: the law with its penalty modulus alone, which takes neither a
        clearance nor a table.

        Parameters
        ----------
        penalty
            The option ``penalty``, None if not given.
        clearance
            The option ``clearance``, 0 if not given.
        pressureOverclosureTable
            The option ``pressureOverclosureTable``, None if not given.

        Returns
        -------
        PenaltyLaw
            The law.
        """

        if clearance != 0.0 or pressureOverclosureTable is not None:
            raise ValueError(f"type={cls.name} takes neither a clearance nor a pressureOverclosureTable.")
        if penalty is None:
            raise ValueError(f"type={cls.name} requires a penalty.")
        return cls(penalty)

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

    @classmethod
    def fromOptions(cls, penalty, clearance=0.0, pressureOverclosureTable=None):
        """The law, shifted by the clearance :math:`c_0` if one is given (:class:`ClearancePenaltyLaw`); see
        :meth:`PenaltyLaw.fromOptions`. A table of pressures is the law ``tabular``."""

        if pressureOverclosureTable is not None:
            raise ValueError(f"A pressureOverclosureTable is for type={TabularPenaltyLaw.name}, not type={cls.name}.")
        if clearance < 0.0:
            raise ValueError("The clearance must not be negative.")
        law = super().fromOptions(penalty)
        return ClearancePenaltyLaw(law, clearance) if clearance > 0.0 else law

    def isClosed(self, gap: float | np.ndarray) -> bool | np.ndarray:
        """Whether the contact points with these gaps transmit a force: while their gap is below the
        :attr:`~PenaltyLaw.clearance`, i.e. while they penetrate unless the law has one.

        Parameters
        ----------
        gap
            The gap(s), negative in contact.

        Returns
        -------
        bool or numpy.ndarray
            True where the gap is closed.
        """

        return gap < self.clearance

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


class ClearancePenaltyLaw(ContactPenaltyLaw):
    """A contact law shifted by Abaqus' clearance :math:`c_0 > 0` (``clearance``; ``*SURFACE BEHAVIOR``, the
    clearance at which the contact pressure is zero): a point closes while its gap is below :math:`c_0`, and its
    force and energy are those of the unshifted law at :math:`g - c_0`,

    .. math::
        f_n(g) = f_n^0(g - c_0) , \\qquad \\Pi(g) = \\Pi^0(g - c_0) .

    Surfaces that touch (:math:`g = 0`) so carry the force of the law at the penetration :math:`c_0`, and separated
    ones settle at gaps up to :math:`c_0`.

    Parameters
    ----------
    law
        The unshifted law, :class:`LinearPenaltyLaw` or :class:`QuadraticPenaltyLaw`.
    clearance
        The clearance :math:`c_0`.
    """

    def __init__(self, law: ContactPenaltyLaw, clearance: float):
        self.law = law
        self.name = law.name
        self.clearance = float(clearance)

    def normalForce(self, area, gap):
        return self.law.normalForce(area, gap - self.clearance)

    def storedEnergy(self, area, gap):
        return self.law.storedEnergy(area, gap - self.clearance)


class TabularPenaltyLaw(ContactPenaltyLaw):
    """A table of contact pressures over the overclosure :math:`h = -g` (``type=tabular``): Abaqus'
    ``*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=TABULAR``.

    The table points :math:`(p_i, h_i)`, :math:`i = 1 \\dots n`, start at the pressure :math:`p_1 = 0`; the
    overclosures increase strictly, the pressures do not decrease, and the last segment rises, so that the contact
    keeps stiffening beyond the table. The pressure is linear between the table points, zero for :math:`h \\le h_1`,
    and continued with the slope of the last segment beyond :math:`h_n`. A negative :math:`h_1` is a clearance, as in
    Abaqus: the contact closes at the gap :math:`c_0 = -h_1` (the :attr:`~PenaltyLaw.clearance`), and a positive one
    closes it only once a point penetrates by :math:`h_1`.

    Its stiffness is its own, so it takes no penalty modulus. The force of a closed point is :math:`f_n = -A\\, p(-g)`,
    its stiffness :math:`\\mathrm{d}f_n/\\mathrm{d}g = A\\, p'(-g)`, piecewise constant, and its energy :math:`A
    \\int_{h_1}^{-g} p(h) \\, \\mathrm{d}h`, exact for the piecewise linear :math:`p`: the trapezoids of the segments up
    to the overclosure.

    Parameters
    ----------
    pressures
        The pressures :math:`p_i` of the table points.
    overclosures
        The overclosures :math:`h_i` of the table points.
    """

    name = "tabular"

    def __init__(self, pressures: np.ndarray, overclosures: np.ndarray):
        pressures = np.asarray(pressures, dtype=float)
        overclosures = np.asarray(overclosures, dtype=float)
        if pressures.ndim != 1 or pressures.shape != overclosures.shape or len(pressures) < 2:
            raise ValueError("A pressure-overclosure table needs at least two (pressure, overclosure) points.")
        if pressures[0] != 0.0:
            raise ValueError("A pressure-overclosure table must start at the pressure 0.")
        if np.any(np.diff(overclosures) <= 0.0):
            raise ValueError("The overclosures of a pressure-overclosure table must increase strictly.")
        if np.any(np.diff(pressures) < 0.0):
            raise ValueError("The pressures of a pressure-overclosure table must not decrease.")
        #: The slope :math:`p'` of each segment of the table.
        self.slopes = np.diff(pressures) / np.diff(overclosures)
        if self.slopes[-1] <= 0.0:
            raise ValueError(
                "The last segment of a pressure-overclosure table must rise: beyond the table its slope is the "
                "stiffness of the contact."
            )
        self.pressures = pressures
        self.overclosures = overclosures
        self.clearance = -float(overclosures[0])
        # the energy per area at each table point: the trapezoids of the segments below it
        self._energiesAtThePoints = np.concatenate(
            ([0.0], np.cumsum(0.5 * (pressures[1:] + pressures[:-1]) * np.diff(overclosures)))
        )

    @classmethod
    def fromFile(cls, fileName: str) -> "TabularPenaltyLaw":
        """The law of a table in a text file: one ``pressure, overclosure`` pair per line (the order of Abaqus' data
        lines), separated by a comma or white space; empty lines and lines starting with ``#`` or ``**`` are
        comments.

        Parameters
        ----------
        fileName
            The name of the file.

        Returns
        -------
        TabularPenaltyLaw
            The law.
        """

        rows = []
        with open(fileName) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith(("#", "**")):
                    rows.append([float(value) for value in line.replace(",", " ").split()])
        if any(len(row) != 2 for row in rows):
            raise ValueError(
                f"The pressure-overclosure table '{fileName}' must have two columns: pressure, overclosure."
            )
        table = np.array(rows).reshape(-1, 2)
        return cls(table[:, 0], table[:, 1])

    @classmethod
    def fromOptions(cls, penalty, clearance=0.0, pressureOverclosureTable=None):
        """The law of the table in the file ``pressureOverclosureTable`` (:meth:`fromFile`); see
        :meth:`PenaltyLaw.fromOptions`. Its clearance is that of the table."""

        if pressureOverclosureTable is None:
            raise ValueError(f"type={cls.name} requires a pressureOverclosureTable.")
        if penalty is not None:
            raise ValueError(f"type={cls.name} takes its stiffness from its table; do not give a penalty.")
        if clearance != 0.0:
            raise ValueError(
                f"With type={cls.name} the clearance is the negative first overclosure of the pressure-overclosure "
                "table; do not give a clearance."
            )
        return cls.fromFile(pressureOverclosureTable)

    def _segment(self, overclosure: np.ndarray) -> np.ndarray:
        """The segment of the table each overclosure lies in, the first below it and the last beyond it."""

        return np.clip(np.searchsorted(self.overclosures, overclosure, side="right") - 1, 0, len(self.slopes) - 1)

    def pressure(self, overclosure: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The contact pressure :math:`p(h)` of the table and its derivative :math:`p'(h)`, element-wise; both zero
        for :math:`h \\le h_1`.

        Parameters
        ----------
        overclosure
            The overclosure(s) :math:`h = -g`.

        Returns
        -------
        tuple
            :math:`p(h)` and :math:`p'(h)`.
        """

        h = np.asarray(overclosure, dtype=float)
        segment = self._segment(h)
        slope = self.slopes[segment]
        closed = h > self.overclosures[0]
        return (
            np.where(closed, self.pressures[segment] + slope * (h - self.overclosures[segment]), 0.0),
            np.where(closed, slope, 0.0),
        )

    def normalForce(self, area, gap):
        p, dp_dh = self.pressure(-np.asarray(gap, dtype=float))
        return -area * p, area * dp_dh

    def storedEnergy(self, area, gap):
        h = -np.asarray(gap, dtype=float)
        segment = self._segment(h)
        p, _ = self.pressure(h)
        energyPerArea = self._energiesAtThePoints[segment] + 0.5 * (self.pressures[segment] + p) * (
            h - self.overclosures[segment]
        )
        return area * np.where(h > self.overclosures[0], energyPerArea, 0.0)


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
        self.clearance = contactLaw.clearance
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


#: The penalty laws of contact given by a penalty modulus alone, by the name the input file gives them: those of the
#: node-based contacts, which close a point once it penetrates.
penaltyLaws = {law.name: law for law in (LinearPenaltyLaw, QuadraticPenaltyLaw)}

#: The penalty laws of the integrated contacts, whose points close as the law says
#: (:mod:`~edelweissfe.constraints.base.surfacecontactpenaltyschema`): those of :data:`penaltyLaws`, which also take a
#: clearance, and the table of pressures.
penaltyLawsOfTheIntegratedContacts = penaltyLaws | {TabularPenaltyLaw.name: TabularPenaltyLaw}

#: The penalty laws of a constraint that can also tie its points to the master surface
#: (:mod:`~edelweissfe.constraints.surfacetodeformablesurfacepenalty`): those of contact, and the tie.
penaltyLawsAndTheTie = penaltyLawsOfTheIntegratedContacts | {TiedPenaltyLaw.name: TiedPenaltyLaw}


def penaltyLaw(
    contactType: str,
    penalty: float | None,
    laws: dict = penaltyLaws,
    clearance: float = 0.0,
    pressureOverclosureTable: str | None = None,
) -> PenaltyLaw:
    """The penalty law an input file names, case-insensitively, made from the options that go with it
    (:meth:`PenaltyLaw.fromOptions`).

    Parameters
    ----------
    contactType
        The ``type`` option of a contact constraint: a name of ``laws``.
    penalty
        The ``penalty`` option, the modulus of the law; None for ``type=tabular``, whose stiffness is that of its table.
    laws
        The laws the constraint accepts, by name: :data:`penaltyLaws`, :data:`penaltyLawsOfTheIntegratedContacts` or
        :data:`penaltyLawsAndTheTie`.
    clearance
        The option ``clearance`` of a constraint that has one: Abaqus' clearance :math:`c_0` of a law given by a
        penalty modulus.
    pressureOverclosureTable
        The option ``pressureOverclosureTable`` of a constraint that has one: the file of the table of
        ``type=tabular``.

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
    return law.fromOptions(penalty, clearance, pressureOverclosureTable)
