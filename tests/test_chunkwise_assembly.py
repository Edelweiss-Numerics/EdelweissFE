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
"""The chunk-wise assembly of the contributions of many independent entities to vectors of the degrees of freedom."""

from types import SimpleNamespace

import numpy as np
import pytest

from edelweissfe.numerics.addatdofs import addAtDofs
from edelweissfe.numerics.chunkwiseassembly import DOFS_PER_PART, assembleChunkByChunk
from edelweissfe.numerics.dofvector import DofVector


def locationsOf(entities, nDof, dtype, nDofsPerEntity, rng):
    """Locations of entities that share degrees of freedom, some of them twice within one entity."""

    locations = SimpleNamespace(
        numbering=SimpleNamespace(nDof=nDof),
        ofEntity={entity: rng.integers(0, nDof, size=nDofsPerEntity(entity)).astype(dtype) for entity in entities},
    )
    locations.constructDofVector = lambda: DofVector(nDof, locations)
    return locations


def loopOver(nChunks):
    """A solver's loop over ``nChunks`` consecutive chunks."""

    def forEachChunk(entities, work):
        return [work(list(chunk)) for chunk in np.array_split(np.array(entities, dtype=object), nChunks)]

    return forEachChunk


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("nChunks", [1, 3, 50])
def test_the_vectors_are_the_sums_over_the_entities(dtype, nChunks):
    """Against the sum entity by entity, for more degrees of freedom than one part of the final sum holds, entities of
    different sizes, and more chunks than entities (some chunks are empty)."""

    rng = np.random.default_rng(1)
    entities = [f"entity {i}" for i in range(40)]
    nDof = 2 * DOFS_PER_PART + 17
    locations = locationsOf(entities, nDof, dtype, lambda entity: 5 + len(entity) * 300, rng)
    values = {entity: rng.standard_normal((2, len(locations.ofEntity[entity]))) for entity in entities}

    def contribute(entity, first, second):
        assert not first.any() and not second.any(), "the contributions of another entity were handed on"
        first += values[entity][0]
        second += values[entity][1]

    vectors = assembleChunkByChunk(entities, locations, 2, contribute, loopOver(nChunks))

    expected = np.zeros((2, nDof))
    for entity in entities:
        for row in range(2):
            np.add.at(expected[row], locations.ofEntity[entity], values[entity][row])
    for vector, expectedVector in zip(vectors, expected):
        assert isinstance(vector, DofVector) and vector.locations is locations
        np.testing.assert_allclose(vector.asPlainArray(), expectedVector, rtol=0.0, atol=1e-12)


def test_the_range_of_the_degrees_of_freedom_is_widened():
    vectors, rangeOfDofs = np.zeros((1, 9)), np.array([9, 0])
    addAtDofs(vectors, np.array([4, 2, 4]), np.array([[1.0, 2.0, 3.0]]), rangeOfDofs)
    addAtDofs(vectors, np.array([6]), np.array([[5.0]]), rangeOfDofs)
    np.testing.assert_array_equal(vectors, [[0.0, 0.0, 2.0, 0.0, 4.0, 0.0, 5.0, 0.0, 0.0]])
    assert rangeOfDofs.tolist() == [2, 7]


def test_rows_shorter_than_the_degrees_of_freedom_are_refused():
    vectors, rangeOfDofs = np.zeros((1, 4)), np.array([4, 0])
    with pytest.raises(ValueError, match="one row of values per vector"):
        addAtDofs(vectors, np.array([0, 1, 2]), np.zeros((1, 2)), rangeOfDofs)
    with pytest.raises(ValueError, match="one row of values per vector"):
        addAtDofs(vectors, np.array([0, 1]), np.zeros((2, 2)), rangeOfDofs)
    with pytest.raises(TypeError, match="32 or 64 bit integers"):
        addAtDofs(vectors, np.array([0.0, 1.0]), np.zeros((1, 2)), rangeOfDofs)
    with pytest.raises(TypeError, match="contiguous arrays of doubles"):
        addAtDofs(vectors, np.array([0, 1]), np.zeros((1, 2), dtype=np.float32), rangeOfDofs)
