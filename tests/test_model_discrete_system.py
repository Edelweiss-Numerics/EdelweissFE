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
"""What the implicit solvers ask the model (see the documentation section ``model-discrete-system``): whether the
coupling changed (``FEModel.updateConnectivity``), what the discrete system is made of (``FEModel.buildDiscreteSystem``
and its ``DiscreteSystem``), and what to update before the elements are computed
(``DiscreteSystem.updateMaterialPoints``).

The end-to-end test solves a strip of four elements whose model answers that only its first two elements form the
discrete system, as the active domain of a meshfree model does: its node sets reach beyond the discrete system, its
nodes outside of it carry no solution, and it reports a change of the coupling in every increment. It must give, bit for
bit, the solution of a model that consists of these two elements only -- with ``NIST``, and with the threaded element
loop of ``NISTParallel``.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from edelweissfe.config.configurator import loadConfiguration
from edelweissfe.config.elementlibrary import getElementClass
from edelweissfe.config.materiallibrary import getMaterialClass
from edelweissfe.fields.nodefield import NodeField
from edelweissfe.journal.journal import Journal
from edelweissfe.models.change import Change
from edelweissfe.models.discretesystem import DiscreteSystem
from edelweissfe.models.femodel import FEModel
from edelweissfe.numerics.doflocations import DofLocations
from edelweissfe.numerics.dofnumbering import DofNumbering
from edelweissfe.points.node import Node
from edelweissfe.sections.plane import PlaneSectionSchema, Section
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.sets.nodeset import NodeSet
from edelweissfe.solvers.nonlinearimplicitstatic import NIST
from edelweissfe.solvers.nonlinearimplicitstaticparallel import NISTParallel
from edelweissfe.stepactions.base.dirichletbase import DirichletBase
from edelweissfe.stepactions.dirichlet import StepAction as DirichletStepAction
from edelweissfe.stepactions.nodeforces import StepAction as NodeForcesStepAction
from edelweissfe.steps.adaptivestep import AdaptiveStep
from edelweissfe.steps.stepmanager import StepActionCollection
from edelweissfe.timesteppers.timestep import TimeStep
from edelweissfe.utils.fieldoutput import FieldOutputController
from edelweissfe.variables.fieldvariable import FieldVariable

_FIELD = "displacement"


def _nodesWithDisplacement(labels):
    nodes = [Node(label, np.array([float(label), 0.0])) for label in labels]
    for node in nodes:
        node.fields[_FIELD] = FieldVariable(node, _FIELD)
    return nodes


def test_a_node_set_is_located_on_its_nodes_in_the_discrete_system():
    """Nodes 1..5 carry the field, the discrete system numbers 1, 3 and 5: a node set of all five, in a mixed order,
    is located on these three, in the order of the set, with their positions in it."""
    nodes = _nodesWithDisplacement(range(1, 6))
    byLabel = {node.label: node for node in nodes}
    numbered = NodeField(_FIELD, 2, NodeSet("numbered", [byLabel[1], byLabel[3], byLabel[5]]))
    numbering = DofNumbering([numbered])

    nodeSet = NodeSet("mixed", [byLabel[label] for label in (5, 2, 1, 4, 3)])
    dofIndices, nodePositions = numbering.locateFieldOnNodeSet(_FIELD, nodeSet)

    # node 1 is numbered first (dofs 0, 1), node 3 second (2, 3), node 5 third (4, 5)
    np.testing.assert_array_equal(dofIndices, [4, 5, 0, 1, 2, 3])
    np.testing.assert_array_equal(nodePositions, [0, 2, 4])

    # a set of nodes outside the discrete system only
    dofIndices, nodePositions = numbering.locateFieldOnNodeSet(_FIELD, NodeSet("outside", [byLabel[2]]))
    assert dofIndices.size == 0 and nodePositions.size == 0


def test_a_dirichlet_boundary_condition_prescribes_its_nodes_in_the_discrete_system():
    """The prescribed increment of a boundary condition is given per node of its set; the solver takes the rows of the
    nodes in the discrete system, in the order of the constrained degrees of freedom."""

    nodes = _nodesWithDisplacement(range(1, 5))
    numbered = NodeField(_FIELD, 2, NodeSet("numbered", [nodes[1], nodes[3]]))

    class _DistinctPerNode(DirichletBase):
        field = _FIELD
        fieldSize = 2
        components = [1]
        nSet = NodeSet("all", nodes)

        def __init__(self):
            pass

        def getPrescribedIncrement(self, timeStep):
            # the label of each node of the set, so that a wrong row shows
            return np.array([[float(node.label)] for node in self.nSet])

    solver = NIST(loadConfiguration({}), Journal(verbose=False))
    solver.system = SimpleNamespace(numbering=DofNumbering([numbered]))
    dirichlet = _DistinctPerNode()
    solver.locateConstrainedDofs([dirichlet])

    # the second component of nodes 2 and 4, numbered first and second
    np.testing.assert_array_equal(dirichlet.constrainedDofIndices, [1, 3])
    np.testing.assert_array_equal(dirichlet.getPrescribedIncrementOfConstrainedDofs(None), [2.0, 4.0])

    R = solver.applyDirichletToResidual(None, np.zeros(4), [dirichlet])
    np.testing.assert_array_equal(R, [0.0, 2.0, 0.0, 4.0])


def test_a_node_force_loads_its_nodes_in_the_discrete_system():
    nodes = _nodesWithDisplacement(range(1, 5))
    model = FEModel(2)
    numbered = NodeField(_FIELD, 2, NodeSet("numbered", [nodes[0], nodes[2]]))
    locations = DofLocations(DofNumbering([numbered]))

    nodeForce = NodeForcesStepAction("pull", NodeSet("all", nodes), _FIELD, np.array([0.0, 1.5]), model, None)
    P = locations.constructDofVector()
    nodeForce.assembleLoad(P, None, None, None, TimeStep(1, 1.0, 1.0, 1.0, 1.0, 1.0), locations)

    # a load enters the residual with the negative sign, at the nodes 1 and 3 only
    np.testing.assert_array_equal(P, [0.0, -1.5, 0.0, -1.5])


def _twoFieldModel() -> tuple[FEModel, DofLocations]:
    """A model of two nodes with two fields, displacement and rotation, and the numbering of both."""
    nodes = _nodesWithDisplacement((1, 2))
    for node in nodes:
        node.fields["rotation"] = FieldVariable(node, "rotation")
    model = FEModel(2)
    model.nodeFields[_FIELD] = NodeField(_FIELD, 2, NodeSet("all", nodes))
    model.nodeFields["rotation"] = NodeField("rotation", 1, NodeSet("all", nodes))
    return model, DofLocations(DofNumbering(model.nodeFields.values()))


def test_the_discrete_system_of_a_finite_element_model_reads_the_state_of_every_node():
    model, locations = _twoFieldModel()
    for value, entry in enumerate(NodeField.ENTRIES, start=1):
        for nodeField in model.nodeFields.values():
            nodeField[entry][:] = value
    system = DiscreteSystem(model, locations)

    U, V, A = (locations.constructDofVector() for _ in range(3))
    system.readStateFromModel(U, V, A, dynamicFields=[_FIELD])

    displacement, rotation = (locations.numbering.idcsOfFieldsInDofVector[name] for name in (_FIELD, "rotation"))
    np.testing.assert_array_equal(U, 1.0)
    # the velocity and the acceleration of the fields given only; the results dU and P are not read
    np.testing.assert_array_equal(V[displacement], 4.0)
    np.testing.assert_array_equal(A[displacement], 5.0)
    np.testing.assert_array_equal(V[rotation], 0.0)
    np.testing.assert_array_equal(A[rotation], 0.0)


def test_the_discrete_system_of_a_finite_element_model_writes_the_results_to_every_node():
    model, locations = _twoFieldModel()
    for nodeField in model.nodeFields.values():
        nodeField["V"][:] = nodeField["A"][:] = -1.0
    system = DiscreteSystem(model, locations)

    U = locations.constructDofVector()
    U[:] = np.arange(locations.numbering.nDof)
    # every node carries its total solution: nothing is incremental
    system.zeroIncrementalCoefficients(U)
    np.testing.assert_array_equal(U, np.arange(locations.numbering.nDof))

    system.writeResultsToModel(U, 2 * U, 3 * U)
    for nodeField in model.nodeFields.values():
        rows = np.asarray(U)[locations.numbering.idcsOfFieldsInDofVector[nodeField.name]].reshape(
            -1, nodeField.dimension
        )
        for entry, factor in (("U", 1), ("dU", 2), ("P", 3)):
            np.testing.assert_array_equal(nodeField[entry], factor * rows)
        # passed no velocity and no acceleration, the system leaves them as they are
        np.testing.assert_array_equal(nodeField["V"], -1.0)
        np.testing.assert_array_equal(nodeField["A"], -1.0)

    # the velocity and the acceleration, the state of a solver that integrates in time, go their own way, to every field
    system.writeVelocityAndAccelerationToModel(4 * U, 5 * U)
    for nodeField in model.nodeFields.values():
        rows = np.asarray(U)[locations.numbering.idcsOfFieldsInDofVector[nodeField.name]].reshape(
            -1, nodeField.dimension
        )
        np.testing.assert_array_equal(nodeField["V"], 4 * rows)
        np.testing.assert_array_equal(nodeField["A"], 5 * rows)
    system.writeVelocityAndAccelerationToModel(None, 6 * U)
    for nodeField in model.nodeFields.values():
        rows = np.asarray(U)[locations.numbering.idcsOfFieldsInDofVector[nodeField.name]].reshape(
            -1, nodeField.dimension
        )
        np.testing.assert_array_equal(nodeField["V"], 4 * rows)
        np.testing.assert_array_equal(nodeField["A"], 6 * rows)


class _SystemListingItsWrites(DiscreteSystem):
    """The discrete system of a finite element model that lists every entry written through its hook."""

    def __init__(self, model, locations):
        super().__init__(model, locations)
        self.writes = []

    def writeEntryOfNodeField(self, dofVector, nodeField, entry):
        self.writes.append((nodeField.name, entry))
        super().writeEntryOfNodeField(dofVector, nodeField, entry)


def test_the_discrete_system_writes_the_state_of_a_quasi_static_solver_at_rest():
    model, locations = _twoFieldModel()
    for nodeField in model.nodeFields.values():
        for entry in NodeField.ENTRIES:
            nodeField[entry][:] = -1.0
    system = _SystemListingItsWrites(model, locations)

    system.writeZeroVelocityAndAccelerationToModel()
    for nodeField in model.nodeFields.values():
        np.testing.assert_array_equal(nodeField["V"], 0.0)
        np.testing.assert_array_equal(nodeField["A"], 0.0)
        # the state U and the results are not touched
        for entry in ("U", "dU", "P"):
            np.testing.assert_array_equal(nodeField[entry], -1.0)
    # the zeros go the one way every entry is written, through the hook a system covering a part of the nodes overrides
    assert sorted(system.writes) == sorted((name, entry) for name in model.nodeFields for entry in ("V", "A"))


def test_the_discrete_system_of_a_finite_element_model_has_the_inertia_at_the_nodes():
    model, locations = _twoFieldModel()
    system = DiscreteSystem(model, locations)

    # every node carries the mass the elements assemble
    displacement = locations.numbering.idcsOfFieldsInDofVector[_FIELD]
    np.testing.assert_array_equal(
        system.dofsWithNodalInertia([_FIELD]), np.arange(displacement.start, displacement.stop)
    )
    np.testing.assert_array_equal(
        system.dofsWithNodalInertia([_FIELD, "rotation"]), np.arange(locations.numbering.nDof)
    )
    # no entity with an inertia of its own, so no lumped mass of such entities, and no material points
    assert system.assembleLumpedMassOfEntitiesWithOwnInertia(lambda entities, work: [work(entities)]) is None
    assert system.materialPoints == []


def test_the_discrete_system_writes_the_results_in_two_parts():
    model, locations = _twoFieldModel()
    system = DiscreteSystem(model, locations)
    U = locations.constructDofVector()
    U[:] = np.arange(locations.numbering.nDof)

    # the increment on the system it was taken on, then the force on the system it is evaluated on
    system.writeResultsToModel(U, 2 * U, None)
    system.writeResultsToModel(U, None, 3 * U)
    for nodeField in model.nodeFields.values():
        rows = np.asarray(U)[locations.numbering.idcsOfFieldsInDofVector[nodeField.name]].reshape(
            -1, nodeField.dimension
        )
        np.testing.assert_array_equal(nodeField["dU"], 2 * rows)
        np.testing.assert_array_equal(nodeField["P"], 3 * rows)


# --- a model whose discrete system covers a part of it -------------------------------------------------------------


class _FirstElementsSystem(DiscreteSystem):
    """The discrete system of the first elements of the strip: only their nodes are numbered, carry a
    solution from increment to increment, and receive results; the other nodes of the model are left as they are, at
    zero."""

    def __init__(self, model, locations, nodesInSystem, nodeFieldsInSystem):
        super().__init__(model, locations)
        self.nodesInSystem = nodesInSystem
        self.nodeFieldsInSystem = nodeFieldsInSystem

    def readEntryOfNodeField(self, dofVector, nodeField, entry):
        # straight from the model's node fields, at the nodes in the system
        self.numbering.writeNodeFieldToDofVector(dofVector, nodeField, entry, self.nodesInSystem)

    def writeEntryOfNodeField(self, dofVector, nodeField, entry):
        # straight into the model's node fields, at the nodes in the system: the other nodes keep their values
        self.numbering.writeDofVectorToNodeField(dofVector, nodeField, entry, self.nodesInSystem)

    def updateMaterialPoints(self, dU, timeStep, forEachChunk):
        self.model.materialPointUpdates += 1

    def withNewLocations(self):
        self.model.newLocationsMade += 1
        return super().withNewLocations()


class _StripWithDiscreteSystemOnFirstElements(FEModel):
    """A model whose discrete system holds its first elements only, and which reports a change of the coupling in every
    increment: the shape of the active domain of a meshfree model."""

    def __init__(self, dimension, nElementsInSystem):
        super().__init__(dimension)
        self.nElementsInSystem = nElementsInSystem
        self.connectivityUpdates = 0
        self.discreteSystemBuilds = 0
        self.newLocationsMade = 0
        self.materialPointUpdates = 0

    def updateConnectivity(self):
        self.connectivityUpdates += 1
        super().updateConnectivity()
        return Change.LOCATIONS

    def buildDiscreteSystem(self):
        self.discreteSystemBuilds += 1
        elements = list(self.elements.values())[: self.nElementsInSystem]
        nodesInSystem = NodeSet("in system", sorted({n for el in elements for n in el.nodes}, key=lambda n: n.label))
        nodeFieldsInSystem = {
            name: NodeField(name, nodeField.dimension, nodesInSystem) for name, nodeField in self.nodeFields.items()
        }
        numbering = DofNumbering(nodeFieldsInSystem.values(), nodeSets=self.nodeSets.values())
        locations = DofLocations(numbering, elements)
        return _FirstElementsSystem(self, locations, nodesInSystem, nodeFieldsInSystem)


def _strip(model: FEModel, nElements: int) -> FEModel:
    """A strip of plane strain quadrilaterals along x, one element high: nodes 1..nElements+1 at the bottom, the ones
    above them numbered on from there, clamped vertically at the bottom and horizontally at the left end, and pressed
    down at the top by node forces that reach beyond the strip's first elements."""

    nNodesPerRow = nElements + 1
    nodes = {}
    for row in range(2):
        for i in range(nNodesPerRow):
            label = 1 + i + row * nNodesPerRow
            nodes[label] = Node(label, np.array([float(i), float(row)]))

    ElementClass = getElementClass("CPE4", "edelweiss")
    elements = {}
    for i in range(nElements):
        element = ElementClass("CPE4", i + 1)
        bottom, top = 1 + i, 1 + i + nNodesPerRow
        element.setNodes([nodes[bottom], nodes[bottom + 1], nodes[top + 1], nodes[top]])
        elements[i + 1] = element

    model.nodes.update(nodes)
    model.elements.update(elements)
    model.elementSets["all"] = ElementSet("all", list(elements.values()))
    model.nodeSets["all"] = NodeSet("all", list(nodes.values()))
    model.nodeSets["bottom"] = NodeSet("bottom", [nodes[1 + i] for i in range(nNodesPerRow)])
    model.nodeSets["top"] = NodeSet("top", [nodes[1 + i + nNodesPerRow] for i in range(nNodesPerRow)])
    model.nodeSets["left"] = NodeSet("left", [nodes[1], nodes[1 + nNodesPerRow]])

    material = getMaterialClass("linearelastic", "edelweiss")(np.array([1000.0, 0.3]))
    model.materials["linearelastic"] = material
    section = Section(
        "section", model, material, [model.elementSets["all"]], configuration=PlaneSectionSchema(thickness=1.0)
    )
    model.sections["section"] = section
    for element in elements.values():
        section.assignSectionPropertiesToElement(element)

    return model


def _solve(model: FEModel, solverClass, journal: Journal) -> FEModel:
    model.prepareYourself(journal)
    model.advanceToTime(0.0)
    jobInfo = loadConfiguration(dict())
    model._linkFieldVariableObjects(model.nodeSets["all"])

    fieldOutputController = FieldOutputController(model, journal)
    model.fieldOutputController = fieldOutputController
    fieldOutputController.initializeJob()

    stepActions = StepActionCollection()
    stepActions["dirichlet"]["bottom"] = DirichletStepAction(
        "bottom", model.nodeSets["bottom"], _FIELD, {1: 0.0}, model, journal
    )
    stepActions["dirichlet"]["left"] = DirichletStepAction(
        "left", model.nodeSets["left"], _FIELD, {0: 0.0}, model, journal
    )
    stepActions["nodeforces"]["press"] = NodeForcesStepAction(
        "press", model.nodeSets["top"], _FIELD, np.array([0.0, -5.0]), model, journal
    )

    # the rebuilt systems number the degrees of freedom as before: the prediction survives them
    solver = solverClass(jobInfo, journal, extrapolateAcrossConnectivityChange="True")
    step = AdaptiveStep(
        0, model, fieldOutputController, journal, jobInfo, solver, [], stepActions, startInc=0.25, maxInc=0.25
    )
    step.solve()
    fieldOutputController.finalizeJob()
    return model


@pytest.mark.parametrize("solverClass", [NIST, NISTParallel])
@pytest.mark.parametrize("numThreads", [1, 2])
def test_a_discrete_system_on_a_part_of_the_model(solverClass, numThreads, workerThreads):
    workerThreads(numThreads)
    journal = Journal(verbose=False)

    reference = _solve(_strip(FEModel(2), 2), solverClass, journal)
    partial = _solve(_strip(_StripWithDiscreteSystemOnFirstElements(2, nElementsInSystem=2), 4), solverClass, journal)

    # the nodes of the first two elements: the bottom nodes 1-3 and the top nodes 6-8 of the four-element strip
    inSystem = [1, 2, 3, 6, 7, 8]
    referenceField = reference.nodeFields[_FIELD]
    partialField = partial.nodeFields[_FIELD]
    rows = [partialField.indexOfNode(partial.nodes[label]) for label in inSystem]
    outside = [partialField.indexOfNode(partial.nodes[label]) for label in (4, 5, 9, 10)]

    for entry in ("U", "P"):
        np.testing.assert_array_equal(partialField[entry][rows], referenceField[entry])
        np.testing.assert_array_equal(partialField[entry][outside], 0.0)
    assert np.abs(referenceField["U"]).max() > 0.0

    # asked at every attempt of an increment; built once, and given new locations on its numbering every time it
    # reported a change of the locations
    assert partial.connectivityUpdates == 5
    assert partial.discreteSystemBuilds == 1 and partial.newLocationsMade == 4
    assert partial.materialPointUpdates > partial.connectivityUpdates
