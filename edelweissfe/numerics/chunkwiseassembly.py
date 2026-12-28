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
r"""Assemble what many independent entities contribute to vectors of the degrees of freedom, chunk by chunk.

The assembly of a vector is the sum over the entities

.. math::

    \boldsymbol{P} = \sum_e \boldsymbol{A}_e^T \boldsymbol{p}_e ,

in which :math:`\boldsymbol{A}_e^T` adds the contribution :math:`\boldsymbol{p}_e` of entity :math:`e` at its degrees of
freedom. Two threads must not add to the same vector at the same time. So the entities are cut into chunks (a chunk:
consecutive entities one thread handles in one go), and the sum is taken in two steps:

1. Every chunk sums its entities into vectors of its own.
2. The sums of the chunks are added. Here the threads share the work by parts of the vectors: each thread adds the sums
   of all chunks for its part.

This is made for entities that couple many nodes, such as the particles of a meshfree model: in 3D, a particle reaches
some hundred kernel functions. A :class:`~edelweissfe.numerics.scatterdofvector.ScatterDofVector`, which keeps the
contribution of every entity until all are computed, then holds a hundred times the numbers of the vector it is summed
into. Here the contribution of an entity only passes through a buffer of the size of one entity.

The chunks are consecutive and their sums are added in their order, so the result is the same in every run with the same
number of threads; with another number of threads, the sums are formed in another order, and differ by round-off.
"""

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import numpy as np

from edelweissfe.numerics.addatdofs import addAtDofs

if TYPE_CHECKING:
    from edelweissfe.numerics.doflocations import DofLocations
    from edelweissfe.numerics.dofvector import DofVector


#: The vectors are divided into parts of this many degrees of freedom: a chunk records which parts it has reached, and
#: the threads share the final sum part by part.
DOFS_PER_PART = 1024


def assembleChunkByChunk(
    entities: list,
    locations: "DofLocations",
    nVectors: int,
    computeContributions: Callable[[Iterator], None],
    forEachChunk: Callable[[list, Callable], list],
) -> list["DofVector"]:
    """Assemble ``nVectors`` vectors of the degrees of freedom from the contributions of the entities.

    Parameters
    ----------
    entities
        The entities, independent of each other.
    locations
        The locations of the entities in the numbering of the degrees of freedom.
    nVectors
        How many vectors the entities contribute to, e.g. two for a force and a momentum.
    computeContributions
        The loop over the entities of one chunk, called once per chunk. It is given what it loops over: every entity
        with its degrees of freedom and an array of zeros, one row per vector and one column per degree of freedom of
        the entity, to which it adds the contributions of the entity. They are assembled when the loop asks for the next
        entity; a loop that is left before the last entity (``break``) is refused::

            def computeContributions(entitiesOfChunk):
                for entity, dofs, (force, momentum) in entitiesOfChunk:
                    entity.computeForce(force)
                    entity.computeMomentum(momentum)

    forEachChunk
        The solver's loop over chunks of independent entities
        (:meth:`~edelweissfe.solvers.base.nonlinearsolverbase.NonlinearSolverBase.forEachChunk`).

    Returns
    -------
    list[DofVector]
        The vectors, wrapped with the locations.
    """

    nDof = locations.numbering.nDof
    nParts = nDof // DOFS_PER_PART + 1

    def assembleChunk(entitiesOfChunk) -> tuple[np.ndarray, np.ndarray]:
        dofsOfEntities = locations.ofEntities(entitiesOfChunk)
        # A chunk reaches a few parts of the vectors only. The others cost nothing: the operating system hands out the
        # memory of np.zeros where it is first used.
        vectorsOfChunk = np.zeros((nVectors, nDof))
        isPartReached = np.zeros(nParts, dtype=bool)
        entitiesWithContributions = _entitiesWithTheirContributions(
            entitiesOfChunk, dofsOfEntities, vectorsOfChunk, isPartReached
        )
        computeContributions(entitiesWithContributions)
        # Ask for the entity after the last one: this assembles the last one, if the loop has not asked itself.
        if next(entitiesWithContributions, None) is not None:
            raise RuntimeError("assembleChunkByChunk: computeContributions left its loop before the last entity.")
        return isPartReached, vectorsOfChunk

    resultsOfChunks = forEachChunk(entities, assembleChunk)

    vectors = [locations.constructDofVector() for _ in range(nVectors)]
    # one row per part, one column per chunk (also without any chunk)
    isPartReachedByChunk = np.array([isPartReached for isPartReached, _ in resultsOfChunks]).T.reshape((nParts, -1))

    def addVectorsOfChunks(parts):
        # array objects of this thread on the memory all threads share (see "What all threads share" on the
        # documentation page "Parallelization")
        targets = [vector.view(np.ndarray) for vector in vectors]
        vectorsOfChunks = [vectorsOfChunk.view() for _, vectorsOfChunk in resultsOfChunks]
        for part in parts:
            first, end = part * DOFS_PER_PART, (part + 1) * DOFS_PER_PART
            for chunkNumber in np.flatnonzero(isPartReachedByChunk[part]):
                for target, partOfVector in zip(targets, vectorsOfChunks[chunkNumber][:, first:end]):
                    target[first:end] += partOfVector

    # now the parallel loop runs over the parts of the vectors, not over the entities
    forEachChunk(range(nParts), addVectorsOfChunks)

    return vectors


def _entitiesWithTheirContributions(
    entities: list, dofsOfEntities: list[np.ndarray], vectorsOfChunk: np.ndarray, isPartReached: np.ndarray
) -> Iterator[tuple[object, np.ndarray, np.ndarray]]:
    """Loop over the entities of a chunk: hand out each with its degrees of freedom and an array of zeros for its
    contributions, and add what the loop wrote into this array to the vectors of the chunk before the next entity.

    Parameters
    ----------
    entities
        The entities of the chunk.
    dofsOfEntities
        The degrees of freedom of each.
    vectorsOfChunk
        The vectors the chunk sums into, one per row.
    isPartReached
        For each part of the vectors, whether an entity has a degree of freedom in it; set here.

    Yields
    ------
    tuple[object, numpy.ndarray, numpy.ndarray]
        The entity, its degrees of freedom and the array for its contributions, one row per vector. The next entity uses
        the memory of this array again.
    """

    nVectors = len(vectorsOfChunk)
    buffer = np.empty(nVectors * max((len(dofs) for dofs in dofsOfEntities), default=0))

    for entity, dofs in zip(entities, dofsOfEntities):
        contributions = buffer[: nVectors * len(dofs)].reshape((nVectors, len(dofs)))
        contributions.fill(0.0)
        yield entity, dofs, contributions  # here the body of the loop in computeContributions runs
        # the assembly, P[dofs] += p_e, for each of the vectors
        addAtDofs(vectorsOfChunk, dofs, contributions, isPartReached, DOFS_PER_PART)
