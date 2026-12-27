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
# Created on Thu Nov 15 13:15:14 2018

# @author: Matthias Neuner

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from edelweissfe.stepactions.base.amplitude import (
    amplitudeFromExpression,
    linearAmplitude,
)
from edelweissfe.stepactions.base.bodyloadbase import BodyLoadBase
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.caseinsensitivedict import CaseInsensitiveDict
from edelweissfe.utils.schema import buildSchemaFromOptions, schemaField

"""
Simple body force load.
If not modified in subsequent steps, the load held constant.
"""


@dataclass(frozen=True)
class BodyForceSchema:
    """The scalar options of the ``bodyforce`` keyword, owned by this module and never mutated from
    outside it.

    ``name`` and ``elSet`` are ``structuralOnly`` fields: ``elSet`` names an existing model object,
    resolved by :meth:`fromStepActionDefinition` before the schema is even built, exactly like
    every other category's structural names, and ``name`` is popped even earlier, by
    ``helpers/inputfilehelpers.py``. Both are declared here purely so the rendered grammar surface
    documents them -- :func:`~edelweissfe.utils.schema.buildSchemaFromOptions` never actually sees
    either key, since both are already gone from the definition mapping by the time it runs; see
    :attr:`~edelweissfe.utils.schema.SchemaFieldMeta.structuralOnly`. ``forceVector`` is declared
    ``required=True`` explicitly, but is still given a ``default=None`` so the schema remains
    constructible for the constructor's default argument.
    """

    name: str | None = schemaField(
        description="Name of the step action.", dtype=str, default=None, required=True, structuralOnly=True
    )
    elSet: str | None = schemaField(
        description="The element set for application of the boundary condition.",
        dtype=str,
        default=None,
        required=True,
        structuralOnly=True,
    )
    forceVector: str | None = schemaField(description="The force vector.", dtype=str, default=None, required=True)
    f_t: str | None = schemaField(
        description="Define an amplitude in the step progress interval [0...1]",
        dtype=str,
        default=None,
        optionName="f(t)",
    )
    delta: str | None = schemaField(
        description="In subsequent steps only: define the updated force vector incrementally",
        dtype=str,
        default=None,
        # Documented as `0`; the runtime default `None` is the sentinel `updateStepActionFromDefinition`
        # checks for. See SchemaFieldMeta.documentedDefault.
        documentedDefault=0,
    )


class StepAction(BodyLoadBase):
    """Body force load, based on an element set.

    The constructor is typed: it takes the element set itself, the force vector as an
    ``np.ndarray`` and the amplitude as a callable. Nothing here parses an input file -- turning
    ``elSet=all``, ``forceVector='0.0, 10.0'`` and ``f(t)='t**2'`` into those arguments is the job of
    :meth:`fromStepActionDefinition` below, which is the only part of this module the ``.inp``
    front-end needs.

    The load accumulates *over steps*: the force reached at the end of a step is remembered, and the
    next step's declaration prescribes either a new total (``forceVector``) or an increment on top of
    that total (``delta``). See :meth:`updateStepAction` for the exact convention.

    Parameters
    ----------
    name
        The name of this step action.
    elSet
        The element set the body force is applied to.
    forceVector
        The force vector, with one entry per spatial dimension; for elements transporting scalar fields (e.g. the
        heat conduction elements) the volumetric source, with one entry per field.
    model
        The model tree.
    journal
        The journal object for logging.
    f_t
        The amplitude over the step progress interval ``[0...1]``. Defaults to the identity, i.e. the
        force vector is reached linearly at the end of the step.
    """

    #: Option schema for this step action, consumed by OptionSchemaProvider's registry.
    schema = BodyForceSchema

    #: The force accumulated by the steps before, this step's increment, and whether it is idle.
    checkpointedState = {"_forceAtStepStart": np.ndarray, "_delta": np.ndarray, "_idle": bool}

    def __init__(
        self,
        name,
        elSet,
        forceVector: np.ndarray,
        model,
        journal,
        f_t: Callable[[float], float] = None,
    ):
        self._name = name
        self._elSet = elSet

        self._journal = journal
        self._model = model

        self._requiredSize = self._requiredForceVectorSize(elSet, model.domainSize)
        if len(forceVector) < self._requiredSize:
            raise Exception(
                "BodyForce {:}: force vector has wrong dimension! It has {:} entries, but the elements of its set "
                "need {:}.".format(self._name, len(forceVector), self._requiredSize)
            )

        self._forceAtStepStart = np.zeros_like(forceVector, dtype=float)

        self.updateStepAction(forceVector=forceVector, f_t=f_t)

    @staticmethod
    def _requiredForceVectorSize(elSet, domainSize: int) -> int:
        """The number of entries a force vector needs for the elements of a set.

        A force on an element carrying a displacement field has one entry per spatial dimension, a volumetric source
        on an element transporting scalar fields (e.g. the heat source of a heat conduction element) one per field of
        its nodes. Elements that do not report their fields count as displacement elements.

        Parameters
        ----------
        elSet
            The element set the body force is applied to.
        domainSize
            The spatial dimension of the model.

        Returns
        -------
        int
            The largest size any element of the set needs; ``domainSize`` for an empty set.
        """

        required = 0
        for el in elSet:
            fields = getattr(el, "fields", None)
            if not fields or "displacement" in fields[0]:
                required = max(required, domainSize)
            else:
                required = max(required, len(fields[0]))
        return required if required > 0 else domainSize

    @classmethod
    def fromStepActionDefinition(cls, name, definition, jobInfo, model, fieldOutputController, journal):
        """Build this body force from a parsed ``>>bodyforce`` definition. See
        :class:`StepActionBase` for why this is separate from ``__init__``.

        ``elSet`` is structural (it names a model object), so it is resolved directly and popped
        before the remaining options are validated against :class:`BodyForceSchema`."""

        definition = CaseInsensitiveDict(definition)
        elSetName = definition.pop("elSet")
        configuration = buildSchemaFromOptions(cls.schema, definition)

        return cls(
            name,
            model.elementSets[elSetName],
            np.fromstring(configuration.forceVector, sep=",", dtype=np.double),
            model,
            journal,
            f_t=amplitudeFromExpression(configuration.f_t),
        )

    def updateStepActionFromDefinition(self, definition, jobInfo, model, fieldOutputController, journal):
        """Update from a parsed ``>>bodyforce`` definition re-declared in a later step.

        ``forceVector`` is a new *total*, ``delta`` an *increment*; the two are mutually exclusive
        and ``forceVector`` wins.

        A partial re-declaration supplying only ``delta`` is rejected at parse time: there is no
        ``updatebodyforce`` keyword, so a re-declaration is always validated against the full
        ``bodyforce`` keyword, which requires ``forceVector``. The ``delta`` branch below is
        therefore unreachable in practice; it is kept for a future partial-redeclaration path.
        """

        definition = CaseInsensitiveDict(definition)
        definition.pop("elSet")
        configuration = buildSchemaFromOptions(self.schema, definition)

        forceVector = None
        delta = None

        if configuration.forceVector is not None:
            forceVector = np.fromstring(configuration.forceVector, sep=",", dtype=np.double)
        elif configuration.delta is not None:
            delta = np.fromstring(configuration.delta, sep=",", dtype=np.double)

        self.updateStepAction(
            forceVector=forceVector,
            delta=delta,
            f_t=amplitudeFromExpression(configuration.f_t),
        )

    def updateStepAction(
        self,
        forceVector: np.ndarray = None,
        delta: np.ndarray = None,
        f_t: Callable[[float], float] = None,
    ):
        """Prescribe a new force vector and amplitude on the same element set.

        The load accumulated up to the start of this step stays untouched; what is prescribed here is
        the increment applied on top of it during this step. ``forceVector`` and ``delta`` are two
        ways of expressing that increment and ``forceVector`` takes precedence; supplying neither
        leaves the increment as it is, which after a completed step means zero -- i.e. the load is
        held constant at its accumulated level.

        Parameters
        ----------
        forceVector
            The new *total* force vector, i.e. the value to be reached at the end of this step. The
            increment applied during the step is the difference to the accumulated force.
        delta
            The *increment* of the force vector to be applied during this step. Only consulted if
            ``forceVector`` is omitted.
        f_t
            The amplitude over the step progress interval ``[0...1]``; the identity if omitted.
        """

        if forceVector is not None:
            self._delta = forceVector - self._forceAtStepStart
        elif delta is not None:
            self._delta = delta

        self._amplitude = f_t if f_t is not None else linearAmplitude

        self._idle = False

    def applyAtStepEnd(self, model, loadParameter: float | None = None):
        """Fold the part of this step's increment that the step applied into the accumulated force, and go idle; see
        :meth:`~edelweissfe.stepactions.base.loadbase.LoadBase.applyAtStepEnd`.

        Idle means "no increment pending": until a later step re-declares this load, it stays at the
        accumulated level.

        Parameters
        ----------
        model
            The current state of the model.
        loadParameter
            The load parameter an arc length step ended at; None for a step that follows the amplitudes.
        """

        if not self._idle:
            self._forceAtStepStart += self._delta * self.amplitudeAtStepEnd(self._amplitude, loadParameter)

            self._delta = np.zeros_like(self._forceAtStepStart)
            self._idle = True

    def getCurrentLoad(self, timeStep: TimeStep) -> np.ndarray:
        """The force vector at the current point of the step.

        Parameters
        ----------
        timeStep
            The current time step.

        Returns
        -------
        np.ndarray
            The accumulated force plus the amplitude-scaled increment of this step.
        """

        if self._idle is True:
            t = 1.0
        else:
            t = timeStep.stepProgress

        return self._forceAtStepStart + self._delta * self._amplitude(t)

    @property
    def elementSet(self) -> list:
        """The elements this body force is acting on.

        Returns
        -------
        list
            The element set.
        """

        return self._elSet
