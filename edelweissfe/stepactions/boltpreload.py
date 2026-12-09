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
Preload a bolt in a step: the mean axial stress of the shaft of a ``boltPreload`` constraint follows a target over the
step, from its value at the start of the step to ``stress`` at its end, by an amplitude (linear by default). In the
steps without this action, the constraint holds the shortening of the shaft. See
:mod:`~edelweissfe.constraints.boltpreload`.

.. code-block:: edelweiss
    :caption: Example

    >>boltpreload, name=preload, constraint=bolt, stress=300.0
"""

from collections.abc import Callable
from dataclasses import dataclass

from edelweissfe.constraints.boltpreload import Constraint as BoltPreloadConstraint
from edelweissfe.models.femodel import FEModel
from edelweissfe.stepactions.base.amplitude import (
    amplitudeFromExpression,
    linearAmplitude,
)
from edelweissfe.stepactions.base.stepactionbase import StepActionBase
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.caseinsensitivedict import CaseInsensitiveDict
from edelweissfe.utils.misc import withoutParserBookkeepingKeys
from edelweissfe.utils.schema import buildSchemaFromOptions, schemaField


@dataclass(frozen=True)
class BoltPreloadSchema:
    """The scalar options of the ``boltpreload`` keyword, owned by this module and never mutated from outside it.

    ``name`` and ``constraint`` are ``structuralOnly`` fields: ``constraint`` names an existing model object, resolved
    by :meth:`StepAction.fromStepActionDefinition` before the schema is built, and ``name`` is popped even earlier, by
    ``helpers/inputfilehelpers.py``. Both are declared here only to document the grammar.
    """

    name: str | None = schemaField(
        description="Name of the step action.", dtype=str, default=None, required=True, structuralOnly=True
    )
    constraint: str | None = schemaField(
        description="The boltPreload constraint to drive.", dtype=str, default=None, required=True, structuralOnly=True
    )
    stress: float | None = schemaField(
        description="The target of the mean axial stress of the shaft at the end of the step.",
        dtype=float,
        default=None,
        required=True,
    )
    f_t: str | None = schemaField(
        description="Define an amplitude in the step progress interval [0...1]",
        dtype=str,
        default=None,
        optionName="f(t)",
    )


class StepAction(StepActionBase):
    """Drive a ``boltPreload`` constraint to a target of the mean axial stress of its shaft over the step.

    The target starts from the mean axial stress of the shaft at the start of the step, and the constraint is driven
    anew at the start of every increment, so that a step resumed from a checkpoint is driven as well. At the end of the
    step, the constraint holds the shortening it reached. One action drives a constraint in a step: the constraint
    refuses a second.

    Parameters
    ----------
    name
        The name of this step action.
    constraint
        The ``boltPreload`` constraint.
    stress
        The target of the mean axial stress at the end of the step.
    f_t
        The amplitude over the step progress interval ``[0...1]``; linear if None.
    """

    #: Option schema for this step action, consumed by OptionSchemaProvider's registry.
    schema = BoltPreloadSchema

    #: Whether this action still acts, and the mean axial stress the target starts from at the start of its step.
    checkpointedState = {"active": bool, "stressAtStepStart": float}

    def __init__(self, name: str, constraint, stress: float, f_t: Callable[[float], float] = None):
        self.name = name
        self.constraint = constraint
        self.stressAtStepStart = 0.0
        self.updateStepAction(stress, f_t)

    @classmethod
    def fromStepActionDefinition(cls, name, definition, jobInfo, model, fieldOutputController, journal):
        """Build this step action from a parsed ``>>boltpreload`` definition. See :class:`StepActionBase` for why this
        is separate from ``__init__``."""

        definition = CaseInsensitiveDict(withoutParserBookkeepingKeys(definition))
        definition.pop("name", None)
        constraintName = definition.pop("constraint")
        constraint = model.constraints[constraintName]
        if not isinstance(constraint, BoltPreloadConstraint):
            raise ValueError(
                "Step action '{:}' (boltpreload): constraint '{:}' is not a boltPreload constraint.".format(
                    name, constraintName
                )
            )
        configuration = buildSchemaFromOptions(cls.schema, definition)
        return cls(name, constraint, configuration.stress, amplitudeFromExpression(configuration.f_t))

    def updateStepActionFromDefinition(self, definition, jobInfo, model, fieldOutputController, journal):
        """Update from a parsed ``>>boltpreload`` definition re-declared in a later step."""

        definition = CaseInsensitiveDict(withoutParserBookkeepingKeys(definition))
        definition.pop("name", None)
        definition.pop("constraint", None)
        configuration = buildSchemaFromOptions(self.schema, definition)
        self.updateStepAction(configuration.stress, amplitudeFromExpression(configuration.f_t))

    def updateStepAction(self, stress: float, f_t: Callable[[float], float] = None):
        """Prescribe a new target, and set the action active again.

        Parameters
        ----------
        stress
            The target of the mean axial stress at the end of the step.
        f_t
            The amplitude over the step progress interval ``[0...1]``; linear if None.
        """

        self.stress = stress
        self.amplitude = f_t if f_t is not None else linearAmplitude
        self.active = True

    def applyAtStepStart(self, model: FEModel):
        if self.active:
            self.stressAtStepStart = self.constraint.meanAxialStress

    def applyAtIncrementStart(self, model: FEModel, timeStep: TimeStep):
        if self.active:
            self.constraint.drive(self.targetAt, self.name)

    def applyAtStepEnd(self, model: FEModel):
        if self.active:
            self.constraint.hold()
        self.active = False

    def targetAt(self, stepProgress: float) -> float:
        """The target of the mean axial stress at a progress of the step.

        Parameters
        ----------
        stepProgress
            The progress of the step, in ``[0...1]``.

        Returns
        -------
        float
            The target.
        """

        return self.stressAtStepStart + (self.stress - self.stressAtStepStart) * self.amplitude(stepProgress)
