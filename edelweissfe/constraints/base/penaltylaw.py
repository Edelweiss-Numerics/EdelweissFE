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
The laws of the penalty springs of the contact constraints: which springs a contact point gets, and how hard they pull.

A contact constraint is made of three pieces: its *contact points* (where the slave surface is, see
:mod:`~edelweissfe.constraints.base.contactpoints`), the *geometry* that pairs each of them with a point of the master
surface and measures where it is relative to that point, and the *law* that turns this into penalty springs
(:class:`~edelweissfe.constraints.base.penaltysprings.PenaltySprings`). The law is a separate object, held by the
constraint. It owns what differs from one law to the next, and nothing else:

- **its springs** (:meth:`PenaltyLaw.springs`): given, for the paired points, their gaps along the frozen normals, the
  normals, the penalty times the area of each point and the displacement of each point from where it rests, the
  springs the law puts there -- their points, directions, forces, stiffnesses and stored energies;
- **how it pairs** (:attr:`PenaltyLaw.pairsOnce`): anew in every search of the connectivity, or once, for good;
- for a law with a history (friction), its **forces at the points** beside the springs
  (:meth:`PenaltyLaw.pointForces`, :class:`~edelweissfe.constraints.base.penaltysprings.PointForces`): a force vector
  per point and its Jacobian with respect to the displacement of the point from rest, which the constraint
  assembles with the gradient :math:`G = [c, -N^m] \\otimes I` of that displacement as it does the springs; and its
  **state per point**, which the constraint keeps with the points through the hooks of :class:`PenaltyLaw` (see
  "A law with a history" below).

The constraint owns what every law shares: the contact points and where they are, the search and the pairing, the
relative position and the gap, the force and the tangent of the springs on the nodes, the bound of their stiffness for
the critical time step (:mod:`~edelweissfe.constraints.base.penaltysprings`), the state of the points in a checkpoint,
and the outputs, which it derives from the springs alone. So a new law takes its place without touching the
constraint.

Two kinds of law exist:

- :class:`ContactPenaltyLaw`: *contact*, a unilateral normal spring at every point whose gap is closed. Its normal
  force follows from the gap alone (:meth:`ContactPenaltyLaw.normalForce`), which is also what the node-based contacts
  (one gap per slave node) ask of it. :class:`LinearPenaltyLaw` and :class:`QuadraticPenaltyLaw`.
- :class:`TiedPenaltyLaw`: a *tie*, paired once and held in every direction by a linear spring along every axis.

- :class:`CoulombFrictionLaw`: *Coulomb friction*, the normal springs of a contact law and, at the closed points,
  the tangential forces of :class:`~edelweissfe.utils.contactfriction.CoulombFriction`, as :class:`PointForces
  <edelweissfe.constraints.base.penaltysprings.PointForces>`.

**A law with a history.** A law whose force depends on the path, not on the displacement from rest alone, keeps a
state per contact point. The constraint calls, besides :meth:`PenaltyLaw.springs`, the hooks of :class:`PenaltyLaw`,
which do nothing for a law without a history: :meth:`~PenaltyLaw.resize` when the points are made,
:meth:`~PenaltyLaw.beginEvaluation` and :meth:`~PenaltyLaw.endEvaluation` around an evaluation,
:meth:`~PenaltyLaw.pointForces` in it, with the increments of the displacements from rest over the increment,
:meth:`~PenaltyLaw.accept` when the increment is accepted, :meth:`~PenaltyLaw.carry` when the points are paired anew
(the frozen normals change), :meth:`~PenaltyLaw.restartData` and :meth:`~PenaltyLaw.setRestartData` with the
checkpoint, and :meth:`~PenaltyLaw.remap` when a new mesh regenerates the points. Coulomb friction keeps the
tangential traction of the accepted state as its history (not the stick point :math:`\\boldsymbol{r}_0` of
:ref:`contact-law`; the two are equivalent in a fixed tangent plane for a constant tangential penalty,
:math:`\\boldsymbol{t} = -k_t (\\boldsymbol{I} - \\bar{n} \\otimes \\bar{n}) (\\boldsymbol{d} -
\\boldsymbol{r}_0)`, and the traction carries over to a new tangent plane and to a pressure-dependent tangential
modulus without a stick point).

Sign convention: the gap :math:`g` is negative when the surfaces penetrate, and the force :math:`f` of a spring
carries the sign of its stretch, i.e. :math:`f_n \\le 0` in contact. The stiffness :math:`\\mathrm{d}f/\\mathrm{d}g` is
then positive for :math:`g < 0`. ``penaltyTimesArea`` is the penalty modulus times the area the contact point
represents: a nodal tributary area in node-based formulations, a quadrature weight times the facet measure in integrated
ones, each times the out-of-plane extent :math:`b` (1 in 3D, the thickness of a plane model, :math:`2 \\pi r` in an
axisymmetric one; :ref:`contact-out-of-plane`).

Two more contact laws take the relations of Abaqus' ``*Surface Behavior`` (Abaqus Keywords Guide 2027x,
``*SURFACE BEHAVIOR``; Abaqus Interactions Guide 2027x, "Contact Pressure-Overclosure Relationships"):
:class:`ClearancePenaltyLaw`, a linear or quadratic law shifted so that the contact closes at the gap :math:`c_0`
(``clearance``), and :class:`TabularPenaltyLaw`, a piecewise linear pressure-overclosure table (``type=tabular``);
:func:`contactPenaltyLaw` makes the law of a constraint's options, :func:`resolvePressureOverclosure` checks them
against each other.

The same laws as functions of a single point (:func:`normalPenaltyForce` and the pressure form
:func:`penetrationPressure`) serve the formulations that do not pair points with springs: the node-to-surface
contact and the mortar contact, whose point is a non-mortar node with the weighted gap of
:func:`weightedScale`. For augmented Lagrange the law is continued to an open gap (:math:`\\delta < 0`) as an odd
function, :func:`continuedPressure`, so that the trial pressure of a not yet released multiplier stays continuous at
:math:`\\delta = 0`; the Uzawa increment (:func:`uzawaPressure`) is the penalty pressure at a closed point and a
linear release measure at an open one. The pressure form takes the penetration :math:`\\delta = -g` positive and
the pressure positive in compression (the convention of the mortar constraint and of the friction law); the force
form is the pressure form with :math:`f_n = -p`, and negation is exact in floating point, so both give bit-identical
numbers. The laws of the spring classes and these functions are the same formulas.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from edelweissfe.constraints.base.penaltysprings import PenaltySprings, PointForces
from edelweissfe.utils.contactfriction import CoulombFriction
from edelweissfe.utils.schema import schemaField


@dataclass(frozen=True)
class PairedContactPoints:
    """What a constraint gives a law with a history about its paired (located) contact points at an evaluation, for
    :meth:`PenaltyLaw.pointForces`.

    Attributes
    ----------
    indices
        The index of each located point among all contact points of the constraint, where the law keeps its state.
    penaltyTimesArea
        The penalty modulus times the area of each point.
    areas
        The area of each point.
    gaps
        The gap of each point as the law sees it, see :meth:`PenaltyLaw.springs`.
    normals
        The frozen unit normal at each point, (nPoints, nDim).
    displacementsFromRest
        The displacement of each point from rest, (nPoints, nDim).
    incrementsOfDisplacementsFromRest
        How much it changed over the increment, :math:`G\\, \\Delta\\boldsymbol{u}` with the frozen pairing,
        (nPoints, nDim).
    """

    indices: np.ndarray
    penaltyTimesArea: np.ndarray
    areas: np.ndarray
    gaps: np.ndarray
    normals: np.ndarray
    displacementsFromRest: np.ndarray
    incrementsOfDisplacementsFromRest: np.ndarray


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

    # --- A law with a history: its forces at the points, and the hooks of its state. Nothing for a law without. ---

    def pointForces(
        self, points: PairedContactPoints, springs: list[PenaltySprings], computeTangent: bool
    ) -> PointForces | None:
        """The forces of the law at the paired points beside its springs, and their Jacobians with respect to the
        displacements from rest (see :class:`~edelweissfe.constraints.base.penaltysprings.PointForces`). None, the
        default: the springs are all.

        Parameters
        ----------
        points
            The paired points.
        springs
            The springs :meth:`springs` put at them in this evaluation.
        computeTangent
            Whether the Jacobians are needed.

        Returns
        -------
        PointForces | None
            The forces.
        """

        return None

    def pointForcesForTheBound(self, points: PairedContactPoints, springs: list[PenaltySprings]) -> PointForces | None:
        """The forces at the points with their Jacobians, for the bound of the stiffness in the critical time step,
        without changing the state of the law: by default :meth:`pointForces` with the tangent.

        Parameters
        ----------
        points
            The paired points.
        springs
            The springs at them, those of the bound.

        Returns
        -------
        PointForces | None
            The forces.
        """

        return self.pointForces(points, springs, True)

    def resize(self, nPoints: int):
        """Make the state of ``nPoints`` new points, at rest.

        Parameters
        ----------
        nPoints
            The number of contact points.
        """

    def remap(self, oldKeys: list, newKeys: list, interpolation: dict | None):
        """Hand the state of the points on to new points after a new mesh: a point whose key is old keeps its state,
        a new one takes it interpolated, see :func:`~edelweissfe.utils.contactfriction.historyInterpolation`. By
        default the new points are at rest.

        Parameters
        ----------
        oldKeys
            The keys of the old points.
        newKeys
            The keys of the new points.
        interpolation
            How the state of a new point is interpolated from the old ones; None for none.
        """

        self.resize(len(newKeys))

    #: Whether :meth:`remap` interpolates, so that the constraint gives it the interpolation.
    interpolatesItsStateOntoANewMesh: bool = False

    def beginEvaluation(self, timeStep):
        """Before an evaluation of the paired points.

        Parameters
        ----------
        timeStep
            The time step of the evaluation; None in a test.
        """

    def endEvaluation(self):
        """After an evaluation of the paired points."""

    def accept(self) -> str | None:
        """Promote the state of the last evaluation, the one at the accepted configuration.

        Returns
        -------
        str | None
            What the constraint reports in its journal, if anything.
        """

        return None

    def carry(self, normals: np.ndarray, previousNormals: np.ndarray, paired: np.ndarray) -> str | None:
        """Carry the state of the points over to a new pairing, at an update of the connectivity.

        Parameters
        ----------
        normals
            The new frozen normal of every point, (nPoints, nDim); rows of points not paired are ignored.
        previousNormals
            The frozen normal of every point before, NaN where there was none.
        paired
            Which points are paired now.

        Returns
        -------
        str | None
            What the constraint reports in its journal, if anything.
        """

        return None

    def restartData(self) -> dict[str, np.ndarray]:
        """The state of the points, for a checkpoint.

        Returns
        -------
        dict[str, numpy.ndarray]
            The state; empty without one.
        """

        return {}

    def setRestartData(self, data: dict[str, np.ndarray]):
        """Restore the state of the points from :meth:`restartData`.

        Parameters
        ----------
        data
            The checkpoint of the constraint.
        """

    def checkExplicitIntegrability(self):
        """Refuse what an explicit integration cannot honour."""

    def setCharacteristicLength(self, h: float) -> str | None:
        """Tell the law the characteristic size of the faces of the slave surface.

        Parameters
        ----------
        h
            The size.

        Returns
        -------
        str | None
            What the constraint reports in its journal, if anything.
        """

        return None

    def tangentialTractions(self, nPoints: int) -> np.ndarray:
        """The magnitude of the tangential traction at every point at the last evaluation; zero without friction.

        Parameters
        ----------
        nPoints
            The number of contact points.

        Returns
        -------
        numpy.ndarray
            The magnitudes.
        """

        return np.zeros(nPoints)

    def slipStates(self, nPoints: int) -> np.ndarray:
        """The stick/slip state of every point at the last accepted state (0 open, 1 stick, 2 slip); zero without
        friction.

        Parameters
        ----------
        nPoints
            The number of contact points.

        Returns
        -------
        numpy.ndarray
            The states.
        """

        return np.zeros(nPoints)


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


#: The supported penalty force laws.
contactTypes = ("linear", "quadratic")


def validatedContactType(contactType: str, allowTabular: bool = False) -> str:
    """Normalize a contact type option to lower case, and reject unsupported laws.

    Parameters
    ----------
    contactType
        The contact type as given in the input file.
    allowTabular
        Whether the calling constraint supports the ``tabular`` law (:class:`TabularPressureOverclosure`).

    Returns
    -------
    str
        The lower-case contact type.
    """
    contactType = contactType.lower()
    supported = contactTypes + (("tabular",) if allowTabular else ())
    if contactType not in supported:
        raise ValueError(f"Constraint type '{contactType}' is not supported. Use one of {', '.join(supported)}.")
    return contactType


class TabularPressureOverclosure:
    """A tabular pressure-overclosure law, as Abaqus' ``*Surface Behavior, pressure-overclosure=TABULAR``.

    The contact pressure :math:`p` is piecewise linear in the overclosure :math:`h = -g` between the table
    points, zero for :math:`h \\le h_1` (the overclosure of the first point, whose pressure is 0) and
    extrapolated with the slope of the last segment beyond the table. A negative :math:`h_1` is a clearance,
    as in Abaqus: the contact closes at the gap :math:`-h_1`. The normal force of a contact point of area
    :math:`A` is :math:`f_n = -A \\, p(-g)`, with the stiffness :math:`\\mathrm{d}f_n/\\mathrm{d}g = A \\, p'(-g)`,
    which is piecewise constant.

    Parameters
    ----------
    pressures
        The pressures of the table points, starting with 0 and non-decreasing.
    overclosures
        The overclosures of the table points, strictly increasing; the first, :math:`h_1`, may be negative
        (a clearance) or positive.
    """

    def __init__(self, pressures: np.ndarray, overclosures: np.ndarray):
        pressures = np.asarray(pressures, dtype=float)
        overclosures = np.asarray(overclosures, dtype=float)
        if pressures.ndim != 1 or pressures.shape != overclosures.shape or len(pressures) < 2:
            raise ValueError("A pressure-overclosure table needs at least two (pressure, overclosure) points.")
        if pressures[0] != 0.0:
            raise ValueError("A pressure-overclosure table must start at the pressure 0.")
        if np.any(np.diff(overclosures) <= 0.0) or np.any(np.diff(pressures) < 0.0):
            raise ValueError(
                "The overclosures of a pressure-overclosure table must increase strictly, the pressures must not "
                "decrease."
            )
        if pressures[-1] <= 0.0:
            raise ValueError("A pressure-overclosure table must reach a positive pressure.")
        self.pressures = pressures
        self.overclosures = overclosures
        self.slopes = np.diff(pressures) / np.diff(overclosures)

    @classmethod
    def fromFile(cls, fileName: str) -> "TabularPressureOverclosure":
        """Read a table from a text file with one ``pressure, overclosure`` pair per line (Abaqus' order);
        commas or whitespace separate the columns, and lines starting with ``#`` or ``**`` are comments."""
        rows = []
        with open(fileName) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("**"):
                    continue
                rows.append([float(v) for v in line.replace(",", " ").split()[:2]])
        table = np.array(rows)
        return cls(table[:, 0], table[:, 1])

    @property
    def clearance(self) -> float:
        """The gap at which the contact closes, :math:`-h_1`."""
        return -float(self.overclosures[0])

    def pressure(self, overclosure: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pressure and its derivative with respect to the overclosure, element-wise.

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
        segment = np.clip(np.searchsorted(self.overclosures, h, side="right") - 1, 0, len(self.slopes) - 1)
        slope = self.slopes[segment]
        p = self.pressures[segment] + slope * (h - self.overclosures[segment])
        closed = h > self.overclosures[0]
        return np.where(closed, p, 0.0), np.where(closed, slope, 0.0)

    def energy(self, overclosure: float | np.ndarray) -> np.ndarray:
        """The integral of the pressure from the first overclosure of the table to ``overclosure``, element-wise:
        the energy per area stored at that overclosure, zero below the first."""

        h = np.asarray(overclosure, dtype=float)
        # the energy at each table point, then the trapezoid of the segment the overclosure lies in
        atPoints = np.concatenate(
            ([0.0], np.cumsum(0.5 * (self.pressures[1:] + self.pressures[:-1]) * np.diff(self.overclosures)))
        )
        segment = np.clip(np.searchsorted(self.overclosures, h, side="right") - 1, 0, len(self.slopes) - 1)
        p, _ = self.pressure(h)
        e = atPoints[segment] + 0.5 * (self.pressures[segment] + p) * (h - self.overclosures[segment])
        return np.where(h > self.overclosures[0], e, 0.0)


def pressureOverclosureTableField():
    """The schema field ``pressureOverclosureTable`` of the penalty contacts with ``type=tabular``, documented
    once."""

    return schemaField(
        description="For type=tabular: a text file with the pressure-overclosure table, one 'pressure, overclosure' "
        "pair per line (the order of Abaqus' *Surface Behavior, pressure-overclosure=TABULAR), starting at the "
        "pressure 0; a negative first overclosure is a clearance, as in Abaqus. The pressure is interpolated "
        "linearly and extrapolated with the last slope; see "
        "edelweissfe.constraints.base.penaltylaw.TabularPressureOverclosure. No penalty is given then.",
        dtype=str,
        default=None,
    )


def clearanceField():
    """The schema field ``clearance`` of the penalty contacts, documented once."""

    return schemaField(
        description="Abaqus' clearance c0 at which the contact pressure is zero (*Surface Behavior, penalty=linear, "
        "second field): the linear or quadratic law is shifted so that the contact closes at the gap c0 instead of "
        "at 0, and surfaces that start out touching (gap 0) are closed and carry the pressure penalty * c0 (linear) "
        "from the first iteration. Separated surfaces settle at gaps up to c0. For type=tabular, the clearance is "
        "the negative first overclosure of the table instead. Not with augmentedLagrange. The default 0 closes a "
        "point only once it penetrates.",
        dtype=float,
        default=0.0,
    )


def resolvePressureOverclosure(
    owner: str,
    contactType: str,
    tableFile: str | None,
    clearance: float,
    penaltyGiven: bool,
    penaltyOption: str = "penalty",
    augmentedLagrange: bool = False,
) -> tuple[TabularPressureOverclosure | None, float]:
    """Check the options of the normal law against each other and read the pressure-overclosure table.

    Parameters
    ----------
    owner
        The name of the constraint, for the error messages.
    contactType
        The validated contact type, see :func:`validatedContactType`.
    tableFile
        The option ``pressureOverclosureTable``, None if not given.
    clearance
        The option ``clearance``.
    penaltyGiven
        Whether the penalty modulus was given.
    penaltyOption
        The name of the penalty option of the constraint.
    augmentedLagrange
        Whether the constraint enforces the contact with an augmented Lagrangian, which drives the
        penetration to zero and is defined without clearance (as Abaqus' augmented Lagrange method, which is
        an enforcement method of its own, not a pressure-overclosure relationship).

    Returns
    -------
    tuple
        The table (None unless ``type=tabular``) and the gap :math:`c_0` at which the contact closes: the option
        ``clearance`` (>= 0), or the negative first overclosure of the table, which is negative for a table that
        starts at a positive overclosure.
    """
    table = None
    if contactType == "tabular":
        if tableFile is None:
            raise ValueError(f"Constraint '{owner}': type=tabular requires a pressureOverclosureTable.")
        if penaltyGiven:
            raise ValueError(
                f"Constraint '{owner}': type=tabular takes its pressures from the table; do not give {penaltyOption}."
            )
        table = TabularPressureOverclosure.fromFile(tableFile)
    elif tableFile is not None:
        raise ValueError(f"Constraint '{owner}': a pressureOverclosureTable requires type=tabular.")

    if clearance < 0.0:
        raise ValueError(f"Constraint '{owner}': the clearance must not be negative.")
    if table is not None and clearance != 0.0:
        raise ValueError(
            f"Constraint '{owner}': with type=tabular the clearance is the negative first overclosure of the "
            "pressure-overclosure table; do not give a clearance."
        )
    if table is not None:
        clearance = table.clearance
    if augmentedLagrange and (table is not None or clearance != 0.0):
        raise ValueError(
            f"Constraint '{owner}': augmentedLagrange drives the penetration to zero and is not combined with a "
            "clearance or a pressure-overclosure table; use the plain penalty law."
        )
    return table, float(clearance)


def normalPenaltyForce(
    contactType: str,
    penaltyTimesArea: float | np.ndarray,
    gap: float | np.ndarray,
    table: TabularPressureOverclosure | None = None,
    clearance: float = 0.0,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """The normal penalty force and its derivative with respect to the gap, at a closed contact point.

    Works element-wise on arrays of points as well as on single points.

    - ``linear``: :math:`f_n = k A \\, (g - c_0)`, with constant stiffness :math:`k A`.
    - ``quadratic``: :math:`f_n = -\\tfrac{1}{2} k A \\, (g - c_0)^2`, with stiffness :math:`-k A \\, (g - c_0)`.
    - ``tabular``: :math:`f_n = -A \\, p(-g)`, see :class:`TabularPressureOverclosure`; its clearance is the
      first overclosure of the table.

    The clearance :math:`c_0` (Abaqus' clearance at which the contact pressure is zero) shifts the law, so
    that the contact closes at the gap :math:`c_0` instead of at 0; the stiffness jumps there as at 0.

    Parameters
    ----------
    contactType
        'linear', 'quadratic' or 'tabular', see :func:`validatedContactType`.
    penaltyTimesArea
        The penalty modulus times the area of the contact point(s); the area alone for 'tabular'.
    gap
        The gap(s), negative in contact.
    table
        The pressure-overclosure table, for 'tabular' only.
    clearance
        The clearance :math:`c_0`, for 'linear' and 'quadratic' only.

    Returns
    -------
    tuple
        The normal force(s) :math:`f_n` and the stiffness :math:`\\mathrm{d}f_n/\\mathrm{d}g`.
    """
    if contactType == "tabular":
        p, dp = table.pressure(-np.asarray(gap, dtype=float))
        normalForce, dNormalForce_dGap = -penaltyTimesArea * p, penaltyTimesArea * dp
        if np.ndim(normalForce) == 0:
            return float(normalForce), float(dNormalForce_dGap)
        return normalForce, dNormalForce_dGap
    pressure, dPressure_dPenetration = penetrationPressure(contactType, penaltyTimesArea, clearance - gap)
    return -pressure, dPressure_dPenetration


def contactTypeField(remark: str = "", allowTabular: bool = False):
    """The schema field ``type`` (stored as ``contactType``) every penalty contact constraint declares,
    documented once; ``allowTabular`` for the constraints that support ``type=tabular``."""

    laws = "'linear' (linear force, constant stiffness with jump)"
    if allowTabular:
        laws += (
            ", 'quadratic' (quadratic force, linear stiffness) or 'tabular' (the pressure-overclosure table of "
            "pressureOverclosureTable, as Abaqus' *Surface Behavior, pressure-overclosure=TABULAR)"
        )
    else:
        laws += " or 'quadratic' (quadratic force, linear stiffness)"
    return schemaField(
        description="The formulation type: " + laws + "." + remark,
        dtype=str,
        default="linear",
        optionName="type",
    )


def penetrationPressure(
    contactType: str, scale: float | np.ndarray, penetration: float | np.ndarray
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """The contact pressure and its derivative at a closed point (penetration >= 0), pressure form.

    - ``linear``: :math:`p = s\\,\\delta`, :math:`\\mathrm{d}p/\\mathrm{d}\\delta = s`.
    - ``quadratic``: :math:`p = \\tfrac{1}{2} s\\,\\delta^2`, :math:`\\mathrm{d}p/\\mathrm{d}\\delta = s\\,\\delta`.

    Works element-wise on arrays as well as on single points.

    Parameters
    ----------
    contactType
        'linear' or 'quadratic', see :func:`validatedContactType`.
    scale
        The scale :math:`s` of the point (see the module documentation).
    penetration
        The penetration(s) :math:`\\delta`, positive in contact.

    Returns
    -------
    tuple
        The pressure(s) and their derivative with respect to the penetration.
    """
    if contactType == "linear":
        return scale * penetration, scale
    return 0.5 * scale * penetration**2, scale * penetration


def continuedPressure(
    contactType: str, scale: float | np.ndarray, penetration: float | np.ndarray
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """The penalty law continued to an open gap as an odd function, pressure form: for penetration >= 0
    it is :func:`penetrationPressure`, for penetration < 0 its point reflection.

    - ``linear``: :math:`s\\,\\delta`, derivative :math:`s`.
    - ``quadratic``: :math:`\\tfrac{1}{2} s\\,\\delta\\,|\\delta|`, derivative :math:`s\\,|\\delta|`.

    Used for the augmented-Lagrange trial pressure of a not yet released multiplier at an open gap (Simo &
    Laursen 1992, Eq. 3.16, p. 105; the case distinction of the functional of Wriggers 2006, Eq. 6.58, p. 126):
    the value and, for the quadratic law, its derivative stay continuous at the contact point.
    """
    if contactType == "linear":
        return scale * penetration, scale
    magnitude = np.abs(penetration)
    return 0.5 * scale * penetration * magnitude, scale * magnitude


def continuedPenaltyForce(
    contactType: str, penaltyTimesArea: float | np.ndarray, gap: float | np.ndarray
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """:func:`continuedPressure` in the force form of :func:`normalPenaltyForce`: the normal force and
    its derivative with respect to the gap, for a gap of either sign."""
    pressure, dPressure_dPenetration = continuedPressure(contactType, penaltyTimesArea, -gap)
    return -pressure, dPressure_dPenetration


def uzawaPressure(contactType: str, scale: float | np.ndarray, penetration: float | np.ndarray) -> float | np.ndarray:
    """The increment of a normal pressure multiplier at an accepted state (incremental Uzawa), pressure form.

    - Closed point (penetration > 0): the converged penalty pressure, :func:`penetrationPressure`. Updating
      by the penalty PRESSURE (not by scale x penetration) is what transfers the spring force to the
      multiplier in one step under both laws; see the augmented-Lagrange section of the contact theory
      documentation.
    - Open point (penetration <= 0): the linear release measure ``scale x penetration`` (negative), for both
      laws. Under the quadratic law this is not the law continued to the open gap -- its unit is that of the
      linear law -- but a deliberately fast release: with the odd continuation ``scale delta |delta| / 2``
      the release is quadratically slow near the contact point, and a multiplier lingers and presses across
      an opened gap for many increments (observed: most of the normal force carried across open gaps when a
      block slides off an edge). The release only empties a multiplier; it never makes one tensile.
    """
    if np.ndim(penetration) == 0:
        if penetration > 0.0:
            return penetrationPressure(contactType, scale, penetration)[0]
        return scale * penetration
    penetration = np.asarray(penetration)
    return np.where(penetration > 0.0, penetrationPressure(contactType, scale, penetration)[0], scale * penetration)


def uzawaPenaltyForce(
    contactType: str, penaltyTimesArea: float | np.ndarray, gap: float | np.ndarray
) -> float | np.ndarray:
    """:func:`uzawaPressure` in the force form of :func:`normalPenaltyForce`: the converged penalty force at
    a closed gap, the linear release ``penaltyTimesArea x gap`` at an open one."""
    return -uzawaPressure(contactType, penaltyTimesArea, -gap)


def activationThreshold(contactType: str, scale: float | np.ndarray, gapTolerance: float) -> float | np.ndarray:
    """The pressure below which a trial pressure counts as no contact, for a point whose gap lies within
    the noise floor ``gapTolerance`` of contact: the magnitude of :func:`continuedPressure` at a
    penetration of ``-gapTolerance``. A point is closed if its trial pressure is ``>= -threshold``;
    without a multiplier that is ``penetration >= -gapTolerance`` for both laws.

    - ``linear``: :math:`s\\,\\mathrm{tol}`; ``quadratic``: :math:`\\tfrac{1}{2} s\\,\\mathrm{tol}^2`.
    """
    if contactType == "linear":
        return scale * gapTolerance
    return 0.5 * scale * gapTolerance**2


def weightedScale(contactType: str, modulus: float, weights: float | np.ndarray) -> float | np.ndarray:
    """The scale of a point whose penetration is measured as a weighted integral, ``g_pen = |w| delta``
    (the mortar weighted gap, with the nodal weight ``w = |D_II|``): ``modulus / |w|`` (linear) and
    ``modulus / |w|^2`` (quadratic), so that the pressure is the law of the pointwise penetration
    ``g_pen / |w|`` with the given modulus.

    Parameters
    ----------
    contactType
        'linear' or 'quadratic'.
    modulus
        The penalty modulus (force / length^3 linear, force / length^4 quadratic).
    weights
        The positive weight(s) ``|w|``.
    """
    if contactType == "linear":
        return modulus / weights
    return modulus / weights**2


def checkPenaltyModulus(contactType: str, modulus: float, owner: str, optionName: str = "penalty"):
    """Refuse a quadratic law without a given penalty modulus. A default modulus is derived from a Young's
    modulus and a length (force / length^3), which is the unit of the linear law only; the quadratic one
    needs force / length^4 and is to be given.

    Parameters
    ----------
    contactType
        'linear' or 'quadratic'.
    modulus
        The modulus as given (<= 0: not given, to be derived).
    owner
        The name of the constraint, for the error message.
    optionName
        The name of the modulus option of the constraint.
    """
    if contactType == "quadratic" and not modulus > 0.0:
        raise ValueError(
            f"Constraint '{owner}': type=quadratic needs {optionName} > 0. Its modulus is a pressure per "
            "length^2 of penetration (force / length^4) and cannot be derived from a Young's modulus and a "
            "length like the linear one."
        )


class ClearancePenaltyLaw(ContactPenaltyLaw):
    """A linear or quadratic contact law shifted by Abaqus' clearance :math:`c_0` (``*Surface Behavior``, the pressure
    is zero at the gap :math:`c_0`): a point is closed while :math:`g < c_0`, and its force is that of the law at
    :math:`g - c_0`, see :func:`normalPenaltyForce`.

    Parameters
    ----------
    law
        The unshifted law, :class:`LinearPenaltyLaw` or :class:`QuadraticPenaltyLaw`.
    clearance
        The clearance :math:`c_0 \\ge 0`.
    """

    def __init__(self, law: ContactPenaltyLaw, clearance: float):
        self.law = law
        self.name = law.name
        self.clearance = float(clearance)

    def isClosed(self, gap):
        return gap < self.clearance

    def normalForce(self, penaltyTimesArea, gap):
        return normalPenaltyForce(self.name, penaltyTimesArea, gap, clearance=self.clearance)

    def storedEnergy(self, penaltyTimesArea, gap):
        return self.law.storedEnergy(penaltyTimesArea, gap - self.clearance)


class TabularPenaltyLaw(ContactPenaltyLaw):
    """Abaqus' tabular pressure-overclosure relationship (``type=tabular``): the force of a point of area :math:`A` is
    :math:`f_n = -A \\, p(-g)` with the piecewise linear :math:`p` of a :class:`TabularPressureOverclosure`; a point
    is closed while :math:`g` is below the table's clearance. ``penaltyTimesArea`` is the area alone.

    Parameters
    ----------
    table
        The pressure-overclosure table.
    """

    name = "tabular"

    def __init__(self, table: "TabularPressureOverclosure"):
        self.table = table

    def isClosed(self, gap):
        return gap < self.table.clearance

    def normalForce(self, penaltyTimesArea, gap):
        return normalPenaltyForce("tabular", penaltyTimesArea, gap, table=self.table)

    def storedEnergy(self, penaltyTimesArea, gap):
        """:math:`A \\int_{h_1}^{-g} p(h) \\, \\mathrm{d}h`, exactly for the piecewise linear :math:`p`."""

        return penaltyTimesArea * self.table.energy(-np.asarray(gap, dtype=float))


def contactPenaltyLaw(
    contactType: str, table: "TabularPressureOverclosure | None" = None, clearance: float = 0.0
) -> ContactPenaltyLaw:
    """The contact law of a constraint's options: :func:`penaltyLaw` for 'linear' and 'quadratic', shifted by a
    clearance if one is given (:class:`ClearancePenaltyLaw`), or the :class:`TabularPenaltyLaw` of a table.

    Parameters
    ----------
    contactType
        'linear', 'quadratic' or 'tabular', see :func:`validatedContactType`.
    table
        The pressure-overclosure table, for 'tabular' only.
    clearance
        The clearance :math:`c_0`, for 'linear' and 'quadratic' only.

    Returns
    -------
    ContactPenaltyLaw
        The law.
    """

    if contactType == "tabular":
        return TabularPenaltyLaw(table)
    law = penaltyLaw(contactType)
    return ClearancePenaltyLaw(law, clearance) if clearance != 0.0 else law


class CoulombFrictionLaw(PenaltyLaw):
    """Coulomb friction: the normal springs of a contact law, and at its closed points the tangential forces of the
    penalty-regularised Coulomb law :class:`~edelweissfe.utils.contactfriction.CoulombFriction`, which keeps the
    tangential traction of the accepted state as the history of every contact point.

    A closed point with the normal force :math:`f_n` and the stiffness :math:`k = \\mathrm{d}f_n/\\mathrm{d}g` of its
    spring, the area :math:`A` and the frozen normal :math:`\\bar{n}` is a contact point of the shared law with the
    coefficient :math:`[1]` over its displacement from rest: the pressure :math:`p = -f_n / A`, its gradient
    :math:`\\partial p / \\partial \\boldsymbol{d} = -k \\bar{n} / A`, the slip increment the tangential part of
    the increment of :math:`\\boldsymbol{d}` over the increment. The law returns the residual contribution
    :math:`\\boldsymbol{F} = -A\\, \\boldsymbol{t}` and its Jacobian with respect to :math:`\\boldsymbol{d}` (non
    symmetric in slip), which the constraint distributes with :math:`G = [c, -N^m] \\otimes I`, as the pressure is
    distributed: the tangential traction is integrated and distributed exactly as the pressure is.

    Parameters
    ----------
    normalLaw
        The contact law of the normal springs.
    friction
        The Coulomb law and the state of the points.
    normalPenalty
        The normal penalty modulus, which the tangential modulus follows by default.
    """

    interpolatesItsStateOntoANewMesh = True

    def __init__(self, normalLaw: ContactPenaltyLaw, friction: CoulombFriction, normalPenalty: float):
        self.normalLaw = normalLaw
        self.friction = friction
        self.normalPenalty = normalPenalty
        self.name = normalLaw.name

    @property
    def mu(self) -> float:
        """The friction coefficient."""
        return self.friction.mu

    def springs(self, penaltyTimesArea, gaps, normals, displacementsFromRest=None):
        """The normal springs of the contact law; see :meth:`PenaltyLaw.springs`."""

        return self.normalLaw.springs(penaltyTimesArea, gaps, normals, displacementsFromRest)

    def _frictionOfTheClosedPoints(self, points: PairedContactPoints, springs: list[PenaltySprings], computeTangent):
        """The friction at the points with a normal spring and an area, see the class documentation."""

        if not springs:
            return None
        (normalSprings,) = springs
        withArea = points.areas[normalSprings.points] > 0.0
        closed = normalSprings.points[withArea]
        if not len(closed):
            return None
        area = points.areas[closed]
        normals = points.normals[closed]
        stiffness = normalSprings.stiffness[withArea]
        forces, jacobians = self.friction.evaluate(
            points.indices[closed],
            np.ones((len(closed), 1)),
            area,
            normals,
            -normalSprings.forces[withArea] / area,
            (-stiffness / area)[:, None] * normals,
            points.incrementsOfDisplacementsFromRest[closed],
            self.normalPenalty,
            computeTangent=computeTangent,
        )
        return PointForces(closed, forces, jacobians)

    def pointForces(self, points, springs, computeTangent):
        """The tangential forces at the closed points; see :meth:`PenaltyLaw.pointForces`."""

        return self._frictionOfTheClosedPoints(points, springs, computeTangent)

    #: The arrays of the current iterate that an evaluation of :class:`CoulombFriction` writes.
    _currentState = ("tractionCurrent", "slipState", "pressureCurrent", "trialMagnitude", "slipLimit", "trialAlignment")

    def pointForcesForTheBound(self, points, springs):
        """The tangential forces with their Jacobians, the state of the current iterate kept as it was."""

        kept = {name: getattr(self.friction, name).copy() for name in self._currentState}
        try:
            return self._frictionOfTheClosedPoints(points, springs, True)
        finally:
            for name, values in kept.items():
                getattr(self.friction, name)[:] = values

    def resize(self, nPoints):
        self.friction.resize(nPoints)

    def remap(self, oldKeys, newKeys, interpolation):
        self.friction.remap(oldKeys, newKeys, interpolation)

    def beginEvaluation(self, timeStep):
        """Count the Newton iteration (anti-chattering) and open every point, before the closed ones are
        evaluated."""

        self.friction.beginEvaluation(timeStep)
        self.friction.markOpen(slice(None))

    def endEvaluation(self):
        """Apply the anti-chattering rule, see
        :meth:`~edelweissfe.utils.contactfriction.CoulombFriction.freezeIfChattering`."""

        self.friction.freezeIfChattering(self.friction.iteration)

    def accept(self):
        return self.friction.acceptAndReport("contact point")

    def carry(self, normals, previousNormals, paired):
        """Rotate the history into the new tangent planes, discard it across a crease, see
        :meth:`~edelweissfe.utils.contactfriction.CoulombFriction.carry`."""

        nDiscarded = self.friction.carry(normals, previousNormals, paired, normalPenalty=self.normalPenalty)
        return f"{nDiscarded} point(s) crossed a crease, frictional history reset" if nDiscarded else None

    def restartData(self):
        return self.friction.restartData()

    def setRestartData(self, data):
        self.friction.setRestartData(data)

    def checkExplicitIntegrability(self):
        self.friction.checkExplicitIntegrability()

    def setCharacteristicLength(self, h):
        report = self.friction.setCharacteristicLength(h)
        return f"mu = {self.friction.mu:.4g}, {report}" if report else None

    def tangentialTractions(self, nPoints):
        return self.friction.tractionMagnitudes()

    def slipStates(self, nPoints):
        return self.friction.slipStates()


def frictionLaw(
    normalLaw: ContactPenaltyLaw,
    contactType: str,
    mu: float,
    tangentPenalty: float,
    slipTolerance: float | None,
    normalPenalty: float,
    nDim: int,
    owner: str,
) -> PenaltyLaw:
    """The law of a contact with the friction coefficient ``mu``: the contact law itself without friction (``mu`` 0),
    else :class:`CoulombFrictionLaw` around it.

    Parameters
    ----------
    normalLaw
        The contact law, see :func:`contactPenaltyLaw`.
    contactType
        Its type, 'linear', 'quadratic' or 'tabular': the default tangential modulus is the normal penalty of the
        linear law only.
    mu
        The friction coefficient.
    tangentPenalty
        The option ``tangentPenalty``.
    slipTolerance
        The option ``slipTolerance``.
    normalPenalty
        The normal penalty modulus.
    nDim
        The spatial dimension.
    owner
        The name of the constraint, for the error messages.

    Returns
    -------
    PenaltyLaw
        The law.
    """

    friction = CoulombFriction(0, nDim, mu, tangentPenalty, slipTolerance, owner=owner)
    if not friction.enabled:
        return normalLaw
    friction.setNormalLaw(contactType)
    return CoulombFrictionLaw(normalLaw, friction, normalPenalty)
