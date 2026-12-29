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
# Created on Fri May 12 11:02:12 2017

# @author: Matthias Neuner
"""
This module contains a collection of commonly used exceptions.
"""


class WrongDomain(Exception):
    """Is thrown when a required module does not fit the spatial domain."""


class ModuleNotBuilt(NotImplementedError):
    """A compiled part that this environment does not have: a Cython extension that was not built, or an element,
    material, particle, material point or cell whose module is not part of the Marmot build.

    The wrappers raise it only for that. A test runner may skip a test that raises it (EdelweissMeshfree's does), and
    only such a test: every other exception fails the test, including the ``NotImplementedError`` with which a solver
    refuses a model.
    """


class StepFailed(Exception):
    """Is thrown when the computation of a step fails."""


class CutbackRequest(Exception):
    """The evaluation of the residuel fails due to a too large time increment."""

    def __init__(self, message, cutbackSize):
        super().__init__(message)
        self.cutbackSize = float(cutbackSize)


class IncrementFailed(Exception):
    """An increment could not be solved; it is retried smaller by ``cutbackFactor``.

    Parameters
    ----------
    message
        Why the increment failed.
    cutbackFactor
        The factor the time stepper scales the increment size by for the retry.
    """

    def __init__(self, message, cutbackFactor):
        super().__init__(message)
        self.cutbackFactor = float(cutbackFactor)


class ReachedMaxIterations(Exception):
    """The maximum number of nonlinear iterations as attained."""


class ReachedMaxPasses(ReachedMaxIterations):
    """The maximum number of passes of Newton's method was attained, without a state that is close enough to an
    equilibrium with its own tangents."""


class ReachedMaxIncrements(Exception):
    """The maximum number of incremeents within a step as attained."""


class ReachedMinIncrementSize(Exception):
    """The minimum size of a incremeent within a step as attained."""


class DivergingSolution(Exception):
    """The solutions seems to be diverging within the nonlinear solving scheme."""


class RestartError(Exception):
    """A checkpoint cannot be restored into this model: an unsupported format version, or a replayed
    topology that does not match the one the checkpoint was written from."""


class MeshChangedSinceCheckpoint(RestartError):
    """The model's mesh has changed since the checkpoint was written, and a mesh change cannot be
    undone: the model cannot go back to the checkpoint.

    Parameters
    ----------
    firstChange
        The first topology decision the model applied after the checkpoint was written, a
        :class:`~edelweissfe.models.modelchange.TopologyRecord`.
    """

    def __init__(self, firstChange):
        super().__init__(
            "the mesh has changed since the checkpoint was written (model modifier {:} at time {:}), and a mesh "
            "change cannot be undone".format(firstChange.modifier, firstChange.time)
        )
        self.firstChange = firstChange


class TopologyError(Exception):
    """An illegal attempt to change the model topology: creating or deleting an entity outside a
    :meth:`~edelweissfe.models.topologypipeline.TopologyPipeline.changes` window, or claiming an element
    number that is already in use."""


class ConditionalStop(Exception):
    """Simulation stops sucessfully."""


class InputExecption(Exception):
    """Invalid input file parameters."""
