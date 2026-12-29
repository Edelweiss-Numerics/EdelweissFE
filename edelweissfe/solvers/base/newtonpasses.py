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
"""The passes of Newton's method through an increment, for entities that hold tangents: see the section *Passes of
Newton's method* of the documentation page of the solvers."""

import numpy as np

from edelweissfe.models.discretesystem import DiscreteSystem
from edelweissfe.numerics.dofvector import DofVector


class NewtonPasses:
    """Counts the passes of one attempt of an increment and their iterations, and renews the tangents between them.
    Without entities that hold tangents, there is one pass, and nothing is renewed.

    Parameters
    ----------
    system
        The discrete system, which knows the entities that hold tangents.
    maxPasses
        The largest number of passes.
    """

    def __init__(self, system: DiscreteSystem, maxPasses: int):
        self.system = system
        self.maxPasses = maxPasses
        #: The number of the current pass, from 1.
        self.number = 1
        #: The iterations of the current pass.
        self.iteration = 0
        #: The iterations of all passes.
        self.iterationsInTotal = 0
        #: The iterations of the longest pass so far.
        self.iterationsOfLongestPass = 0
        #: True from the renewal of the tangents until the next pass starts. The residual checked then is the first one
        #: with the tangents of the state itself.
        self.tangentsAreRenewed = False

    @property
    def stateHasItsOwnTangents(self) -> bool:
        """Whether the current state was evaluated with its own tangents. A converged one is then the solution.

        Returns
        -------
        bool
            True if the tangents were just renewed, or if no entity holds any.
        """

        return self.tangentsAreRenewed or not self.system.holdsTangents

    @property
    def isLast(self) -> bool:
        """Whether no further pass is allowed.

        Returns
        -------
        bool
            True in the last pass.
        """

        return self.number >= self.maxPasses

    def countIteration(self):
        """Count an iteration of the current pass."""

        self.iteration += 1
        self.iterationsInTotal += 1
        self.iterationsOfLongestPass = max(self.iterationsOfLongestPass, self.iteration)

    def renewTangents(self):
        """Let the entities hold the tangents of the state they were evaluated at last."""

        self.system.holdTangentsOfCurrentState()
        self.tangentsAreRenewed = True

    def beginNextPass(self):
        """Start the next pass, with the tangents that were just renewed."""

        self.number += 1
        self.iteration = 0
        self.tangentsAreRenewed = False


def loadOfField(P: DofVector, fieldSize: int) -> float:
    """The load that a field carries: half the sum of the magnitudes of the nodal internal forces, in the direction in
    which it is largest. In equilibrium, the internal force is zero at a node without a load or a support, so the sum
    counts what enters the body and what leaves it, whether the load is applied by a force, a displacement or a
    constraint.

    Parameters
    ----------
    P
        The internal forces of the field, node by node.
    fieldSize
        The number of components of the field at a node.

    Returns
    -------
    float
        The load.
    """

    return 0.5 * float(np.abs(np.asarray(P)).reshape(-1, fieldSize).sum(axis=0).max())
