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
The batched evaluation of the node-to-surface contact computes what the node-by-node one computes, bit for
bit: forces, tangent, the gaps and normal forces it reports, and the frictional state.
"""

import unittest
from unittest import mock

import numpy as np
from _hexa20cube import twoBlockModel  # noqa: E402  (tests/ is on sys.path)

from edelweissfe.constraints.nodetodeformablesurfacepenalty import (
    Constraint as NodeToSurfaceContact,
)
from edelweissfe.constraints.nodetodeformablesurfacepenalty import (
    NodeToDeformableSurfacePenaltySchema,
)
from edelweissfe.journal.journal import Journal
from edelweissfe.numerics.systemmatrixcontributor import countEntriesOfBlock
from edelweissfe.utils.contactfriction import SLIP, STICK


class TestBatchedNodeToSurface(unittest.TestCase):
    """Every evaluation once batched and once node by node (the batch withheld), on two hexa20 blocks with
    triangulated facets, and on two CPE8 squares with Line2 facets."""

    def _constraint(self, dimension, mapping=None, **options):
        journal = Journal(verbose=False)
        model, slaveSurface, masterSurface = twoBlockModel(
            journal, penetration=0.05, dimension=dimension, mapping=mapping
        )
        configuration = NodeToDeformableSurfacePenaltySchema(
            penalty=1.0e4, searchDistance=1.0, sliding="small", **options
        )
        constraint = NodeToSurfaceContact(
            "theContact", model, slaveSurface, masterSurface, journal, configuration=configuration
        )
        constraint.updateConnectivity(model)
        return constraint

    @staticmethod
    def _evaluate(constraint, U, dU, tangent):
        P = np.zeros(constraint.nDof)
        flat = np.zeros(countEntriesOfBlock(constraint)) if tangent else None
        view = constraint.shapeBlock(flat) if tangent else None
        constraint.computeKernels(U, dU, P, view, None)
        friction = constraint._friction
        state = (
            [friction.tractionCurrent.copy(), friction.slipState.copy(), friction.pressureCurrent.copy()]
            if friction.enabled
            else []
        )
        return [P, flat, constraint._gapCurrent.copy(), constraint._normalForceCurrent.copy()] + state, (
            constraint.totalNormalForce
        )

    def _states(self, dimension, mapping, options, slides, tangent, batched):
        constraint = self._constraint(dimension, mapping, **options)
        if batched:
            self.assertIsNotNone(constraint._batch(), "the batched evaluation does not apply -- test is vacuous")
        rng = np.random.default_rng(11)
        noise = 1e-3 * rng.standard_normal(constraint.nDof)
        # The x DOF of every slave node: the slave side slides along the master side.
        slaveDofs, offset = [], 0
        for f in constraint._assignedFacetIdx:
            slaveDofs.append(offset)
            offset += constraint.nDim * (1 + (len(constraint.facetElements[f].nodes) if f is not None else 0))
        results = []
        with mock.patch.object(constraint, "_batch", return_value=None) if not batched else _nothing():
            for k, slide in enumerate(slides):
                U = noise.copy()
                U[slaveDofs] += slide
                results.append(self._evaluate(constraint, U, U, tangent))
                if k == 1:
                    constraint.acceptLastState()
        return results

    def check(self, dimension, mapping=None, tangent=True, **options):
        slides = (0.0, 1e-4, 3e-3, 2e-2, 0.3)
        batched = self._states(dimension, mapping, options, slides, tangent, True)
        nodeByNode = self._states(dimension, mapping, options, slides, tangent, False)
        if options.get("mu"):
            states = set(np.concatenate([result[0][5] for result in batched]).tolist())
            self.assertTrue({STICK, SLIP} <= states, "not both stick and slip -- test is vacuous")
        for (a, totalA), (b, totalB) in zip(batched, nodeByNode):
            self.assertEqual(totalA, totalB)
            self.assertNotEqual(totalA, 0.0, "no node in contact -- test is vacuous")
            for x, y in zip(a, b):
                if x is None:
                    self.assertIsNone(y)
                else:
                    np.testing.assert_array_equal(x, y)

    def test_frictionless(self):
        for dimension in (2, 3):
            for contactType in ("linear", "quadratic"):
                with self.subTest(dimension=dimension, contactType=contactType):
                    self.check(dimension, contactType=contactType)

    def test_friction(self):
        for dimension in (2, 3):
            for law in (dict(slipTolerance=0.0, tangentPenalty=1e3), dict(slipTolerance=0.005)):
                with self.subTest(dimension=dimension, **law):
                    self.check(dimension, contactType="linear", mu=0.3, **law)

    def test_friction_curved_without_tangent(self):
        def bulge(x):
            x = np.array(x, dtype=float)
            x[1] += 0.03 * np.sin(np.pi * x[0]) * (np.sin(np.pi * x[2]) if len(x) > 2 else 1.0)
            return x

        for dimension in (2, 3):
            with self.subTest(dimension=dimension):
                self.check(dimension, mapping=bulge, tangent=False, contactType="linear", mu=0.3)
                self.check(dimension, mapping=bulge, tangent=True, contactType="linear", mu=0.3)


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exception):
        return False


if __name__ == "__main__":
    unittest.main()
