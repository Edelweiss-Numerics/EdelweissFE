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


def locationsOf(entities, nDof, nDofsPerEntity, rng):
    """Locations of entities that share degrees of freedom, some of them twice within one entity."""

    locations = SimpleNamespace(
        numbering=SimpleNamespace(nDof=nDof),
        ofEntity={entity: rng.integers(0, nDof, size=nDofsPerEntity(entity)).astype(np.int32) for entity in entities},
    )
    locations.ofEntities = lambda entities: [locations.ofEntity[entity] for entity in entities]
    locations.constructDofVector = lambda: DofVector(nDof, locations)
    return locations


def loopOver(nChunks):
    """A solver's loop over ``nChunks`` consecutive chunks."""

    def forEachChunk(entities, work):
        edges = [len(entities) * i // nChunks for i in range(nChunks + 1)]
        return [work(entities[first:end]) for first, end in zip(edges[:-1], edges[1:])]

    return forEachChunk


@pytest.mark.parametrize("nChunks", [1, 3, 50])
def test_the_vectors_are_the_sums_over_the_entities(nChunks):
    """Against the sum entity by entity, for more degrees of freedom than one part of the final sum holds, entities of
    different sizes, and more chunks than entities (some chunks are empty)."""

    rng = np.random.default_rng(1)
    entities = [f"entity {i}" for i in range(40)]
    nDof = 2 * DOFS_PER_PART + 17
    locations = locationsOf(entities, nDof, lambda entity: 5 + len(entity) * 300, rng)
    values = {entity: rng.standard_normal((2, len(locations.ofEntity[entity]))) for entity in entities}

    def contribute(entitiesOfChunk):
        for entity, dofs, (first, second) in entitiesOfChunk:
            assert dofs is locations.ofEntity[entity]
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


def test_the_last_entity_is_assembled_also_if_the_loop_does_not_ask_for_another_one():
    """``zip`` with the entities as its last argument stops at the end of the first one."""

    entities = [0, 1, 2]
    locations = locationsOf(entities, 10, lambda entity: 4, np.random.default_rng(1))

    def contribute(entitiesOfChunk):
        for _, (_, _, (force,)) in zip(entities, entitiesOfChunk):
            force += 1.0

    (vector,) = assembleChunkByChunk(entities, locations, 1, contribute, loopOver(1))
    assert vector.asPlainArray().sum() == 12.0


def test_a_loop_that_is_left_before_the_last_entity_is_refused():
    entities = [0, 1, 2]
    locations = locationsOf(entities, 10, lambda entity: 4, np.random.default_rng(1))

    def contribute(entitiesOfChunk):
        for entity, _, _ in entitiesOfChunk:
            if entity == 1:
                break

    with pytest.raises(RuntimeError, match="before the last entity"):
        assembleChunkByChunk(entities, locations, 1, contribute, loopOver(1))


def test_the_values_are_added_at_the_degrees_of_freedom_and_their_parts_are_marked():
    vectors, isPartReached = np.zeros((2, 5)), np.zeros(3, dtype=bool)
    addAtDofs(vectors, np.array([4, 0, 4], np.int32), np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]), isPartReached, 2)
    np.testing.assert_array_equal(isPartReached, [True, False, True])
    addAtDofs(vectors, np.array([3], np.int32), np.array([[5.0], [50.0]]), isPartReached, 2)
    np.testing.assert_array_equal(isPartReached, [True, True, True])
    np.testing.assert_array_equal(vectors, [[2.0, 0.0, 0.0, 5.0, 4.0], [20.0, 0.0, 0.0, 50.0, 40.0]])


def test_arrays_that_do_not_fit_are_refused():
    vectors, dofs, isPartReached = np.zeros((1, 4)), np.array([0, 1], dtype=np.int32), np.zeros(2, dtype=bool)
    with pytest.raises(ValueError, match="one column per degree of freedom"):
        addAtDofs(vectors, dofs, np.zeros((1, 3)), isPartReached, 2)
    with pytest.raises(ValueError, match="one row of values per vector"):
        addAtDofs(vectors, dofs, np.zeros((2, 2)), isPartReached, 2)
    with pytest.raises(ValueError, match="do not cover the vectors"):
        addAtDofs(vectors, dofs, np.zeros((1, 2)), isPartReached, 1)
    with pytest.raises(TypeError, match="32 bit integers"):
        addAtDofs(vectors, dofs.astype(np.int64), np.zeros((1, 2)), isPartReached, 2)
    with pytest.raises(TypeError, match="contiguous arrays of doubles"):
        addAtDofs(vectors, dofs, np.zeros((1, 2), dtype=np.float32), isPartReached, 2)
