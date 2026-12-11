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
# Created on Fri Jan 27 19:53:45 2017

# @author: Matthias Neuner

import itertools
import textwrap
from operator import attrgetter

import h5py
import numpy as np

from edelweissfe.config.phenomena import getFieldSize, phenomena
from edelweissfe.fields.nodefield import NodeField
from edelweissfe.journal.journal import Journal
from edelweissfe.models.change import Change
from edelweissfe.models.discretesystem import DiscreteSystem
from edelweissfe.models.modelchange import TopologyRecord
from edelweissfe.models.topologypipeline import TopologyPipeline
from edelweissfe.numerics.doflocations import DofLocations
from edelweissfe.numerics.dofnumbering import DofNumbering
from edelweissfe.numerics.parallelizationutilities import (
    getNumberOfWorkerThreads,
    mapChunksInParallel,
)
from edelweissfe.utils.checkpoint import readRestartDataInto, writeRestartDataOf
from edelweissfe.utils.exceptions import (
    MeshChangedSinceCheckpoint,
    RestartError,
    TopologyError,
)
from edelweissfe.variables.fieldvariable import FieldVariable
from edelweissfe.variables.scalarvariable import ScalarVariable


class FEModel:
    """This is is a standard finite element model tree.
    It takes care of the correct number of variables,
    for nodes and scalar degrees of freedem, and it manages the fields.


    Parameters
    ----------
    dimension
        The dimension of the model.
    axisymmetric
        True if the model is the section of a body of revolution (``*job, domain=axisymmetric``), see
        :attr:`axisymmetric`.
    """

    identification = "FEModel"

    def __init__(self, dimension: int, axisymmetric: bool = False):
        self.time = 0.0  #: Current time of the model.
        self.nodes = {}  #: Nodes in the model.
        self.elements = {}  #: Elements in the model.
        self.nodeSets = {}  #: NodeSets in the model.
        self.nodeFields = {}  #: NodeFields in the model.
        self.elementSets = {}  #: ElementSets in the model.
        self.sections = {}  #: Sections in the model.
        self.surfaces = {}  #: Surface definitions in the model.
        self.constraints = {}  #: Constraints in the model.
        self.constraintSets = {}  #: ConstraintsSets in the model.
        self.multiPointConstraints = {}  #: Multi-point (DOF-elimination) constraints in the model.
        self.modelModifiers = {}  #: Model modifiers (dynamic topology / mesh mutation entities) in the model.
        self.contactFacetRecipes = {}  #: facet elSet name -> (surfaceName, prefix, triangulation, nodalWeights).
        self.materials = {}  #: Materials in the model.
        self.analyticalFields = {}  #: AnalyticalFields in the model.
        self.scalarVariables = {}  #: ScalarVariables in the model.
        self.additionalParameters = {}  #: Additional information.
        self.rigidBodies = {}  #: RigidBodies in the model.
        self.elementProperties = []  #: Element properties.
        self.domainSize = dimension  #: Spatial dimension of the model
        if axisymmetric and dimension != 2:
            raise ValueError(f"An axisymmetric model is two-dimensional, the section r-z; got dimension {dimension}.")
        #: True if the model is the section r-z of a body of revolution about the axis r = 0: the first coordinate
        #: is the radius r, the second the axial coordinate z, and every point of the section stands for the ring it
        #: sweeps about the axis. What the model integrates is then integrated over the rings, with the circumference
        #: :math:`2 \pi r` -- the axisymmetric elements their volumes, the contact points their areas (see
        #: :func:`~edelweissfe.constraints.base.contactpoints.outOfPlaneExtentAt`) --, so that the forces and the
        #: masses at the nodes are those of the full rings. Set by ``*job, domain=axisymmetric``. The elements must
        #: then be axisymmetric ones (``CAX4``, ``CAX8``, ``CAX8R``, ``GCAX4``, ``GCAX8``, ``GCAX8R``, ``CX8UL``,
        #: ``CX8RUL``), and a model of plane elements a ``2d`` job: nothing checks this yet, since an element does not
        #: tell whether it integrates over rings. Axisymmetric elements in a ``2d`` job make every contact point stand
        #: for :math:`t L_p` instead of :math:`2 \pi r L_p`, the contact too soft by :math:`2 \pi r / t`; plane
        #: elements in an axisymmetric job make it too stiff by the same factor.
        self.axisymmetric = axisymmetric
        self.fieldOutputController = None  #: Set once by the driver; lets in-model entities (e.g. AMR markers) look up a named *fieldOutput by value, not just by declaration.
        #: How the mesh may change during a run; see :class:`~edelweissfe.models.topologypipeline.TopologyPipeline`.
        self.topology = TopologyPipeline(self)

    def __copy__(self):
        """A shallow copy of the model, with a topology pipeline that acts on the copy.

        A shallow copy shares every attribute with the original, which would include the pipeline --
        and a pipeline changes the model it was created for. The copy therefore gets its own pipeline
        bound to it (see :meth:`~edelweissfe.models.topologypipeline.TopologyPipeline.boundTo`), which
        is what a reduced model needs, e.g. EdelweissMeshfree's active sub-model.
        """

        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone.topology = self.topology.boundTo(clone)
        return clone

    def createNode(self, node):
        """Add a freshly created node to the model.

        Parameters
        ----------
        node
            The node, already carrying a label obtained from :meth:`~edelweissfe.models.topologypipeline.TopologyPipeline.reserveNodeNumbers`.
        """

        if not self.topology.isOpen:
            raise TopologyError(
                "node {:} was created outside a topology change: only model modifiers may create "
                "or delete nodes, inside TopologyPipeline.changes()".format(node.label)
            )
        if node.label in self.nodes:
            raise TopologyError(
                "node label {:} is already taken -- node labels are reserved via "
                "TopologyPipeline.reserveNodeNumbers() and never recycled".format(node.label)
            )

        self.nodes[node.label] = node

    def createElement(self, element):
        """Add a freshly created element to the model.

        Parameters
        ----------
        element
            The element, already carrying a number obtained from :meth:`~edelweissfe.models.topologypipeline.TopologyPipeline.reserveElementNumbers`.
        """

        if not self.topology.isOpen:
            raise TopologyError(
                "element {:} was created outside a topology change: only model modifiers may create "
                "or delete elements, inside TopologyPipeline.changes()".format(element.elNumber)
            )
        if element.elNumber in self.elements:
            raise TopologyError(
                "element number {:} is already taken -- element numbers are reserved via "
                "TopologyPipeline.reserveElementNumbers() and never recycled".format(element.elNumber)
            )

        self.elements[element.elNumber] = element

    def removeElement(self, elNumber: int):
        """Remove an element from the model. Its number is retired, never reissued.

        Parameters
        ----------
        elNumber
            The number of the element to remove.
        """

        if not self.topology.isOpen:
            raise TopologyError(
                "element {:} was deleted outside a topology change: only model modifiers may create "
                "or delete elements, inside TopologyPipeline.changes()".format(elNumber)
            )

        del self.elements[elNumber]

    def removeNodes(self, labels):
        """Remove nodes from the model and from every node set. Their labels are retired, never reissued:
        :meth:`~edelweissfe.models.topologypipeline.TopologyPipeline.reserveNodeNumbers` is monotonic.

        Like :meth:`removeElement`, this is allowed only inside a topology change. A node is refused while an element
        or a constraint still references it -- remove or re-mesh those first. The check is one pass over the elements
        and constraints for all ``labels``, so removing many nodes at once costs no more than removing one. As for
        :meth:`removeElement`, the node fields are not touched: a caller removing nodes after the model is prepared
        resizes them (:meth:`_resizeNodeFieldsForNodes`).

        Parameters
        ----------
        labels
            The labels of the nodes to remove.
        """

        if not self.topology.isOpen:
            raise TopologyError(
                "node(s) {:} were deleted outside a topology change: only model modifiers may create "
                "or delete nodes, inside TopologyPipeline.changes()".format(sorted(labels))
            )

        nodes = {self.nodes[label] for label in labels}
        if not nodes:
            return

        users = itertools.chain(self.elements.values(), self.constraints.values(), self.multiPointConstraints.values())
        for user in users:
            used = nodes.intersection(user.nodes)
            if used:
                raise TopologyError(
                    "node(s) {:} cannot be removed: still used by {:}".format(sorted(n.label for n in used), user)
                )

        for node in nodes:
            del self.nodes[node.label]
        for nodeSet in self.nodeSets.values():
            if any(node in nodeSet for node in nodes):
                nodeSet.replaceMembers([n for n in nodeSet if n not in nodes])

    def _populateNodeFieldVariablesFromElements(
        self,
    ):
        """Creates FieldVariables on Nodes depending on the all
        elements.
        """
        for element in self.elements.values():
            for node, elementNodeFields in zip(element.nodes, element.fields):
                for field in elementNodeFields:
                    if field not in node.fields:
                        node.fields[field] = FieldVariable(node, field)

    def _populateNodeFieldVariablesFromConstraints(
        self,
    ):
        """Creates FieldVariables on Nodes depending on the all
        constraints.
        """

        for constraint in itertools.chain(self.constraints.values(), self.multiPointConstraints.values()):
            for node, nodeFields in zip(constraint.nodes, constraint.fields):
                for field in nodeFields:
                    if field not in node.fields:
                        node.fields[field] = FieldVariable(node, field)

    def _createNodeFieldsFromNodes(self, nodes: list, nodeSets: list) -> dict[str, NodeField]:
        """Bundle nodal FieldVariables together in contiguous NodeFields.

        Parameters
        ----------
        nodes
            The list of Nodes from which the NodeFields should be created.
        nodeSets
            The list of NodeSets, which should be considered in the index map of the NodeFields.

        Returns
        -------
        dict[str,NodeField]
            The dictionary containing the NodeField instances for every active field."""

        domainSize = self.domainSize

        theNodeFields = dict()
        for field in phenomena.keys():
            theNodeField = NodeField(field, getFieldSize(field, domainSize), nodes)

            if theNodeField.nodes:
                theNodeFields[field] = theNodeField

        return theNodeFields

    def _linkFieldVariableObjects(self, nodes):
        """Link NodeFields to individual FieldVariable objects.

        Parameters
        ----------
        nodes
            Nodes to be linked

        Inside a deferring :meth:`~edelweissfe.models.topologypipeline.TopologyPipeline.changes` window this only notes the request; the link is
        made once, for these nodes as they are then, when the window closes.
        """

        if self.topology.isDeferringFieldBookkeeping:
            self.topology.deferFieldVariableLink(nodes)
            return

        for node in nodes:
            for field, fieldVariable in node.fields.items():
                nodeField = self.nodeFields[field]
                idx = nodeField._indicesOfNodesInArray[node]
                fieldVariable.values = self.nodeFields[field]["U"][idx, :]

        return

    def _requestAdditionalScalarVariable(self, name: str):
        """Create a new scalar variables

        Parameters
        ----------
        name
            The name of the variable.

        Returns
        -------
        ScalarVariable
            The instance of the variable.
        """
        if name in self.scalarVariables:
            raise Exception("ScalarVariable with name {:} already exists!".format(name))

        self.scalarVariables[name] = ScalarVariable(name)
        return self.scalarVariables[name]

    def _createAndAssignScalarVariableForConstraints(self, journal: Journal):
        """Create ScalarVariables for constraints.

        Parameters
        ----------
        journal
            The journal intance.
        """
        # we may have additional scalar degrees of freedom, not associated with any node (e.g, lagrangian multipliers of constraints)

        for constraintName, constraint in self.constraints.items():
            nAdditionalScalarVariables = constraint.getNumberOfAdditionalNeededScalarVariables()
            if nAdditionalScalarVariables > 0:
                journal.message(
                    "Constraint {:} requests {:} additional ScalarVariables".format(
                        constraintName, nAdditionalScalarVariables
                    ),
                    self.identification,
                    2,
                )

                scalarVariables = [
                    self._requestAdditionalScalarVariable("{:}_{:}".format(constraintName, i))
                    for i in range(nAdditionalScalarVariables)
                ]

                constraint.assignAdditionalScalarVariables(scalarVariables)

    def reassignScalarVariablesOfConstraint(self, constraint) -> list:
        """Re-create the ScalarVariables of one constraint, for a constraint whose number of
        additional unknowns changed with the mesh (e.g. the Lagrange multipliers of a mortar contact
        after an AMR refinement of its non-mortar surface). Called from the constraint's own
        :meth:`~edelweissfe.models.meshdependent.MeshDependent.refresh`.

        The constraint's previous variables are removed and ``{name}_{i}`` is requested anew for
        ``i < constraint.getNumberOfAdditionalNeededScalarVariables()``, all cold-started at 0;
        mapping the converged values onto the new variables is the constraint's business, since only
        it knows which unknown belongs to which entity. The solver picks the new set up at its next
        equation-system rebuild, which the refresh triggers by returning True.

        Parameters
        ----------
        constraint
            The constraint, registered in :attr:`constraints`.

        Returns
        -------
        list
            The new ScalarVariables, also assigned to the constraint.
        """

        name = next(key for key, value in self.constraints.items() if value is constraint)
        for variable in list(constraint.scalarVariables):
            for key in [key for key, value in self.scalarVariables.items() if value is variable]:
                del self.scalarVariables[key]
        # a variable of this constraint that it no longer holds a reference to (e.g. created by a
        # concurrent rebuild with a stale count) must not block the name either
        prefix = f"{name}_"
        for key in [key for key in self.scalarVariables if key.startswith(prefix) and key[len(prefix) :].isdigit()]:
            del self.scalarVariables[key]

        scalarVariables = [
            self._requestAdditionalScalarVariable(f"{name}_{i}")
            for i in range(constraint.getNumberOfAdditionalNeededScalarVariables())
        ]
        constraint.assignAdditionalScalarVariables(scalarVariables)
        return scalarVariables

    def _prepareVariablesAndFields(self, journal):
        """Prepare all variables and fields for a simulation.

        Parameters
        ----------
        journal
            The journal instance.
        """
        journal.message(
            "Activating fields on nodes from Elements and Constraints",
            self.identification,
        )
        self._populateNodeFieldVariablesFromElements()
        self._populateNodeFieldVariablesFromConstraints()

        journal.message("Bundling fields on nodes to NodeFields", self.identification)
        self.nodeFields = self._createNodeFieldsFromNodes(self.nodeSets["all"], self.nodeFields.values())

        journal.message("Assembling ScalarVariables", self.identification)
        self.scalarVariables = dict()
        self._createAndAssignScalarVariableForConstraints(journal)

    def _resizeNodeFieldsForNodes(self, journal: Journal):
        """Resize the existing NodeFields in place for the current ``self.nodeSets["all"]``,
        instead of rebuilding :attr:`nodeFields` from scratch as :meth:`_prepareVariablesAndFields`
        does. Used by mesh mutators (e.g. AMR's ``hadaptivity._materialize``) so that NodeField
        identity -- and hence any :class:`~edelweissfe.fields.nodefield.NodeFieldSubset` or
        reference a consumer cached -- survives a topology change. ScalarVariables (e.g. Lagrange
        multipliers of constraints) are rebuilt, but values are preserved by name for constraints
        that still exist, so their converged state survives the refinement too.

        Everything here is recomputed from the current elements, constraints and ``nodeSets["all"]``
        -- the node order of the resized fields is the model's node creation order, which is why one
        call after several mutations yields the same layout as one call per mutation. Inside a
        deferring :meth:`~edelweissfe.models.topologypipeline.TopologyPipeline.changes` window the call is therefore only noted, and made once when
        the window closes.

        Parameters
        ----------
        journal
            The journal instance.
        """
        if self.topology.isDeferringFieldBookkeeping:
            self.topology.deferNodeFieldResize(journal)
            return

        journal.message(
            "Activating fields on nodes from Elements and Constraints",
            self.identification,
        )
        self._populateNodeFieldVariablesFromElements()
        self._populateNodeFieldVariablesFromConstraints()

        journal.message("Resizing NodeFields", self.identification)
        nodes = self.nodeSets["all"]
        for nodeField in self.nodeFields.values():
            nodeField.resize(nodes)

        # a phenomenon activated for the first time (e.g. by a newly materialized constraint) has
        # no NodeField yet -- create it exactly as _prepareVariablesAndFields would
        for field in phenomena.keys():
            if field not in self.nodeFields:
                newNodeField = NodeField(field, getFieldSize(field, self.domainSize), nodes)
                if newNodeField.nodes:
                    self.nodeFields[field] = newNodeField

        journal.message("Assembling ScalarVariables", self.identification)
        # Rebuilding cold-starts every value: restore the converged Lagrange multipliers of unchanged
        # constraints by name, so that only new ones start at zero.
        previousScalarVariableValues = {name: v.value for name, v in self.scalarVariables.items()}
        self.scalarVariables = dict()
        self._createAndAssignScalarVariableForConstraints(journal)
        for name, v in self.scalarVariables.items():
            if name in previousScalarVariableValues:
                v.value = previousScalarVariableValues[name]

    def _prepareElements(self, journal: Journal):
        """Prepare elements for a simulation.
        In detail, sections are assigned.


        Parameters
        ----------
        journal
            The journal instance.
        """
        for section in self.sections.values():
            section.assignSectionPropertiesToModel(self)

        for elementProperty in self.elementProperties:
            elementProperty.assignElementPropertiesToModel(self)

        # check if all elements are assigned a material
        materialAssigned = np.fromiter(map(attrgetter("hasMaterial"), self.elements.values()), dtype=bool)
        if not materialAssigned.all():
            elementIds = np.array([str(elId) for elId in self.elements.keys()])[np.logical_not(materialAssigned)]
            raise Exception(f"No material was assigned to element(s) with id(s) {', '.join(elementIds)}.")

    def prepareYourself(self, journal: Journal):
        """Prepare the model for a simulation.
        Creates the variables, bundles the fields,
        and initializes elements.


        Parameters
        ----------
        journal
            The journal instance.
        """

        self.topology.adoptSetupElementNumbers()
        self.topology.ensureSurfaceFacetModifier(journal)
        self.topology.checkModelModifierDomains()
        self._prepareVariablesAndFields(journal)
        self._prepareElements(journal)
        self.topology.recordSetupFingerprint()

    def thicknessOf(self, element) -> float:
        """The thickness of a plane model at one of its elements: the thickness of the plane section the element
        belongs to (``*section, type=plane, thickness=...``), by which the element multiplies what it integrates over
        its area. What else integrates over the area of the slice -- e.g. the contact points, see
        :func:`~edelweissfe.constraints.base.contactpoints.outOfPlaneExtentAt` -- takes it from here, so that the
        forces balance at the nodes.

        Parameters
        ----------
        element
            The element.

        Returns
        -------
        float
            The thickness.

        Raises
        ------
        ValueError
            If no section with a thickness holds the element.
        """

        for section in self.sections.values():
            if section.thickness is not None and any(element in elementSet for elementSet in section.elSets):
                return section.thickness
        raise ValueError(
            f"Element {element.elNumber} is in no section with a thickness (type=plane); a plane model is a slice of "
            "the thickness of its sections."
        )

    def activeConstraints(self) -> list:
        """The constraints that take part in the discrete system: all constraints, in their order, that are active,
        i.e. switched on and within reach (see
        :attr:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.active`).

        Returns
        -------
        list[ConstraintBase]
            The active constraints.
        """

        return [constraint for constraint in self.constraints.values() if constraint.active]

    def activeScalarVariables(self) -> list:
        """The scalar variables (e.g. Lagrange multipliers) of the active constraints, constraint by constraint: the
        scalar variables that are numbered in the discrete system (see :meth:`activeConstraints`).

        Returns
        -------
        list[ScalarVariable]
            The scalar variables.
        """

        return [
            scalarVariable for constraint in self.activeConstraints() for scalarVariable in constraint.scalarVariables
        ]

    def updateConnectivity(self) -> Change:
        """Bring the connectivity up to date with the converged state, before an increment, and say what that changed
        in the discrete system: which nodes the entities couple, and which entities take part. Called by the solvers'
        topology update at the start of every increment and of every retry after a cutback, before the increment is
        proposed (see
        :meth:`~edelweissfe.solvers.base.nonlinearsolverbase.NonlinearSolverBase.updateTopologyAndConnectivity`), and by
        an explicit solver at its ``contact-update-frequency``.

        In a finite element model, the elements keep their nodes, and only a constraint may change what it couples: a
        contact constraint searches for the surface it touches. A meshfree model of EdelweissMeshfree moves its
        material points through a background grid, and its particles carry their kernel functions along: it reassigns
        them here first, then lets its constraints follow.

        Only the constraints that are switched on are updated
        (:attr:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.switchedOn`), those out of reach included,
        so that they can find themselves within reach again. A constraint switched off from outside rests until it is
        switched on again, and is updated at the start of the next increment then. The comparison of which constraints
        take part starts with this call, so it holds only if ``active`` is switched from outside between steps, never
        between two calls within a step (a ``modelupdate`` takes effect before the step begins, which starts from a new
        discrete system). A constraint reports only that its
        nodes changed (:meth:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.updateConnectivity`), and sets
        :attr:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.withinReach`; the model compares which
        constraints take part, and which scalar variables they bring, before and after, and classifies the change:

        * a constraint took part or does not any more, or couples other nodes, and the scalar variables of the active
          constraints are the same: :attr:`~edelweissfe.models.change.Change.LOCATIONS`;
        * the scalar variables of the active constraints changed: :attr:`~edelweissfe.models.change.Change.NUMBERING`;
        * neither: :attr:`~edelweissfe.models.change.Change.NONE`.

        A constraint that is switched on but out of reach is updated too, and a change of its nodes is reported
        whether or not it takes part: the answer is then :attr:`~edelweissfe.models.change.Change.LOCATIONS`, so a
        solver rebuilds for a constraint that has no rows.

        A change of the connectivity is not a change of the mesh: it neither moves nodes nor creates them
        (:attr:`~edelweissfe.models.change.Change.MESH` is the topology update's to report), so a solver does not
        re-equilibrate after it (``equilibrateAfterModelChange``).

        Returns
        -------
        Change
            What changed.
        """

        scalarVariablesBefore = self.activeScalarVariables()
        activeBefore = self.activeConstraints()

        # A list, not a generator in any(): every constraint must update, not just those up to the first change.
        nodesChanged = any(
            [constraint.updateConnectivity(self) for constraint in self.constraints.values() if constraint.switchedOn]
        )

        if self.activeScalarVariables() != scalarVariablesBefore:
            return Change.NUMBERING
        if nodesChanged or self.activeConstraints() != activeBefore:
            return Change.LOCATIONS
        return Change.NONE

    def setNewmarkParametersOfEntities(self, beta: float, gamma: float):
        """Give the entities that integrate their own inertia in time the Newmark parameters of the solver: called by
        ``NIST`` and every solver derived from it -- the implicit solvers and ``NEST`` -- and by ``NED`` at the start
        of every step, so that the solver is the one source of the parameters. With :math:`\\beta = \\gamma = 0`,
        which every quasi-static solver passes, and ``NED``, which integrates the inertia at the nodes, such an entity
        carries no inertia.

        In a finite element model, no entity integrates its own inertia: the elements report their mass, and a
        dynamic solver integrates the nodes. An entity that carries its state in itself, velocity and acceleration
        included, integrates the Newmark scheme at its own evaluation points; a model with such entities passes the
        parameters on to them.

        Parameters
        ----------
        beta
            The Newmark parameter :math:`\\beta`; 0 for no inertia.
        gamma
            The Newmark parameter :math:`\\gamma`; 0 for no inertia.
        """

    def elementsWithKernels(self) -> list:
        """The elements of the model that take part in a discrete system: those that carry kernels (see
        :attr:`~edelweissfe.elements.base.baseelement.BaseElement.hasKernels`). An entity of the element container that
        carries geometry only, e.g. a contact facet, has no block in the system matrix and takes no part; its nodes
        have rows only if an element that carries kernels couples them, see :meth:`buildDiscreteSystem`.

        Returns
        -------
        list
            The elements, in the order of the element container.
        """

        return [element for element in self.elements.values() if element.hasKernels]

    def indicesRelatedByMultiPointConstraints(self, numbering: DofNumbering) -> np.ndarray:
        """The indices of the degrees of freedom that the multi-point constraints of the model relate, as slaves and as
        masters, in the given numbering.

        Parameters
        ----------
        numbering
            The numbering of the degrees of freedom.

        Returns
        -------
        np.ndarray
            The indices, in no particular order, with repetitions.
        """

        return np.fromiter(
            (
                index
                for constraint in self.multiPointConstraints.values()
                for slave, masters in constraint.getMultiPointConstraints(numbering)
                for index in (slave, *(master for master, _ in masters))
            ),
            dtype=int,
        )

    def buildDiscreteSystem(self) -> DiscreteSystem:
        """Build the discrete system of the model as it is now: number its degrees of freedom, and say which elements
        and which constraints contribute to it, see :class:`~edelweissfe.models.discretesystem.DiscreteSystem`. Called
        by a solver whenever it (re)builds its discrete system: at the start of a step, and after the topology update
        reported a change that needs one (:class:`~edelweissfe.models.change.Change`).

        The discrete system of a finite element model holds the node fields, the elements that carry kernels, and the
        active constraints with their scalar variables (e.g. Lagrange multipliers); the elements are those of
        :meth:`elementsWithKernels`. A constraint that is not active (see
        :attr:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.active`) is left out together with its
        scalar variables, which would otherwise be unknowns without an equation.

        Every degree of freedom that is numbered must be in the location of an entity, or related by a multi-point
        constraint, or it would have no row in the system matrix: a node that only an entity without kernels touches
        (e.g. a contact facet) has none, and the discrete system is not built.

        Returns
        -------
        DiscreteSystem
            The discrete system.

        Raises
        ------
        ValueError
            If a numbered degree of freedom is in no location; the error names the node and the field.
        """

        numbering = DofNumbering(self.nodeFields.values(), self.activeScalarVariables(), self.nodeSets.values())
        locations = DofLocations(numbering, self.elementsWithKernels(), self.activeConstraints())
        locations.checkEveryDofIsLocated(self.indicesRelatedByMultiPointConstraints(numbering))

        return DiscreteSystem(self, locations)

    def advanceToTime(self, time: float):
        """Accept the current state of the model at the end of an increment, and set the new time: the state of its
        entities (:meth:`acceptTheStateOfTheEntities`), then that of its constraints
        (:meth:`acceptTheStateOfTheConstraints`).

        Both accept the state of their last evaluation, which must be the one at the configuration accepted. That is
        what every solver evaluates last, except ``NED`` in a model with entities that carry their own inertia: there
        the constraints are evaluated at the accepted configuration only after the entities are reconnected, so ``NED``
        calls the two parts itself, with the reconnection and the evaluation between them (see
        :meth:`~edelweissfe.solvers.nonlinearexplicitdynamic.NED.acceptIncrement`).

        Parameters
        ----------
        time
            The new time.
        """

        self.acceptTheStateOfTheEntities(time)
        self.acceptTheStateOfTheConstraints()

    def acceptTheStateOfTheEntities(self, time: float):
        """Let every element accept its computed state, and set the new time. A model with other entities that carry a
        state accepts theirs here as well.

        Parameters
        ----------
        time
            The new time.
        """

        self.time = time
        self._acceptElementStates()

    def acceptTheStateOfTheConstraints(self):
        """Let the constraints and the multi-point constraints accept the state of their last evaluation
        (``acceptLastState``).

        Of the constraints, only the active ones accept their state (see :meth:`activeConstraints`): a constraint that
        took no part in the increment has no new state, and keeps its history as it was, e.g. the multipliers and the
        frictional history of a contact switched off for a step.
        """

        # Serial: negligible next to the element loop.
        for constraint in self.activeConstraints():
            constraint.acceptLastState()

        for mpc in self.multiPointConstraints.values():
            mpc.acceptLastState()

    def advanceVelocity(self, timeIncrement: float):
        """Advance the velocity of the model by its acceleration over a time increment, :math:`\\boldsymbol{V}
        \\leftarrow \\boldsymbol{V} + \\Delta t \\, \\boldsymbol{A}`, in every node field, on every node.

        An explicit solver integrates the velocity staggered half an increment behind the solution within its step,
        and publishes the acceleration at the end of every increment. At the end of its step, it advances the velocity
        by the half increment it lags behind, so that the step leaves the velocity at its end time, as every solver
        does (see the documentation page *Node field results*). Where the acceleration is zero, the velocity stays as
        it is. The model does this itself, without a discrete system: a step resumed at its very end has built none.

        Parameters
        ----------
        timeIncrement
            The time increment.
        """

        for nodeField in self.nodeFields.values():
            velocity = nodeField["V"]
            velocity += timeIncrement * nodeField["A"]

    def _acceptElementStates(self):
        """Let every element accept its computed state, across the available threads.

        An element's ``acceptLastState`` touches only that element's own state buffers -- for a
        Marmot element it is the single ``self._stateVars[:] = self._stateVarsTemp`` copy -- so the
        elements are independent of one another and this loop parallelizes without any coordination.

        It is worth parallelizing because of how the explicit solver uses it, not because of how the
        implicit ones do. An implicit analysis calls this once per *converged* increment, amortised
        over a Newton loop and a linear solve, where 19 ms disappears into the noise. Explicit
        dynamics calls it on every one of millions of increments: on the anchor pry-out model it was
        15.6 % of the whole step, the single largest cost outside the element kernels themselves, and
        every millisecond of it was serial Python holding 31 of 32 threads idle.
        """

        elements = self.elements

        def acceptChunk(chunk):
            for element in chunk:
                element.acceptLastState()

        if len(elements) < getNumberOfWorkerThreads():  # too few to be worth handing to the pool
            acceptChunk(elements.values())
        else:
            mapChunksInParallel(elements.values(), acceptChunk)

    def writeRestart(self, restartFile: h5py.File):
        """Write the current (converged) state of the model to a restart checkpoint.

        Does not serialize model topology (nodes/elements/sets/sections/materials) -- only state
        that a rebuild from the original ``.inp`` file cannot reproduce: node field values, element
        quadrature-point history, scalar variables (e.g. Lagrange multipliers), stateful
        constraints' internal history (e.g. frictional contact), and the additional parameters
        (e.g. the load parameter of the arc length method).

        Parameters
        ----------
        restartFile
            An open, writable :class:`h5py.File` (or group) to write the checkpoint into.
        """

        f = restartFile

        f.attrs["time"] = self.time

        nodeFieldsGroup = f.create_group("nodeFields")
        for nf in self.nodeFields.values():
            nodeFieldGroup = nodeFieldsGroup.create_group(nf.name)
            for entryName in NodeField.ENTRIES:
                nodeFieldGroup.create_dataset(entryName, data=nf[entryName])

        scalarVariablesGroup = f.create_group("scalarVariables")
        for name, scalarVariable in self.scalarVariables.items():
            scalarVariablesGroup.attrs[name] = scalarVariable.value

        additionalParametersGroup = f.create_group("additionalParameters")
        for name, value in self.additionalParameters.items():
            additionalParametersGroup.attrs[name] = value

        writeRestartDataOf(f.create_group("modelModifiers"), self.modelModifiers)

        elementsGroup = f.create_group("elements")
        for elNumber, element in self.elements.items():
            elementsGroup.create_dataset(str(elNumber), data=element.getStateVars())

        writeRestartDataOf(f.create_group("constraints"), self.constraints)

        # The ordered record of every applied model-modifier decision (e.g. AMR refinements). A resumed run
        # replays these (see readRestart), so that a single code path mutates topology, live or replayed.
        historyGroup = f.create_group("topologyHistory")
        historyGroup.attrs["setupFingerprint"] = self.topology.setupFingerprint()
        historyGroup.attrs["count"] = len(self.topology.history)
        for index, record in enumerate(self.topology.history):
            recordGroup = historyGroup.create_group("{:06d}".format(index))
            recordGroup.attrs["modifier"] = record.modifier
            recordGroup.attrs["roundNumber"] = record.roundNumber
            recordGroup.attrs["time"] = record.time
            recordGroup.attrs["fingerprint"] = record.fingerprint
            for entryName, entryValues in record.plan.items():
                recordGroup.create_dataset(entryName, data=entryValues)

    def readRestart(self, restartFile: h5py.File, journal: Journal = None):
        """Read the state of the model from a restart checkpoint written by :meth:`writeRestart`.

        Either the model has been rebuilt from the original ``.inp`` file and :meth:`prepareYourself`
        called -- a resumed run -- or it is the very model the checkpoint was written from, going back
        to it within the run (see :meth:`~edelweissfe.steps.base.stepbase.StepBase.fallBackToCheckpoint`).
        Of the recorded topology decisions, those the model has not applied yet are replayed: all of
        them for a rebuilt model, none for a model going back. A model whose mesh has changed since
        the checkpoint cannot go back to it, since a mesh change cannot be undone.

        Parameters
        ----------
        restartFile
            An open, readable :class:`h5py.File` (or group) to read the checkpoint from.
        journal
            Optional Journal for the progress messages of the topology replay.

        Raises
        ------
        RestartError
            If the model is not the one the checkpoint was written from, before anything is restored, or
            if the checkpoint does not hold every entry of a node field (see
            :attr:`~edelweissfe.fields.nodefield.NodeField.ENTRIES`).
        MeshChangedSinceCheckpoint
            If the model's mesh has changed since the checkpoint was written, before anything is restored.
        """

        f = restartFile

        # Checked before anything is restored, so that a refused checkpoint leaves the model as it is.
        historyGroup = f["topologyHistory"]
        if self.topology.setupFingerprint() != historyGroup.attrs["setupFingerprint"]:
            raise RestartError(
                "the model rebuilt from the input file is not the one the checkpoint was written from: "
                "its mesh (nodes, elements, coordinates, numbering) differs"
            )
        recordGroups = [historyGroup["{:06d}".format(index)] for index in range(int(historyGroup.attrs["count"]))]
        appliedRecords = self.topology.history
        if any(
            (applied.modifier, applied.roundNumber, applied.fingerprint)
            != (str(group.attrs["modifier"]), int(group.attrs["roundNumber"]), str(group.attrs["fingerprint"]))
            for applied, group in zip(appliedRecords, recordGroups)
        ):
            raise RestartError("the topology decisions of the model differ from those the checkpoint records")
        if len(appliedRecords) > len(recordGroups):
            raise MeshChangedSinceCheckpoint(appliedRecords[len(recordGroups)])
        for fieldName, storedField in f["nodeFields"].items():
            if set(storedField.keys()) != set(NodeField.ENTRIES):
                raise RestartError(
                    "the checkpoint holds the entries {:} of node field {:}, not {:}".format(
                        ", ".join(sorted(storedField.keys())), fieldName, ", ".join(NodeField.ENTRIES)
                    )
                )

        self.time = f.attrs["time"]

        # Must run before every restore below: the replay materializes elements/nodes (e.g. AMR-refined
        # children) which those restores address by label.
        records = [
            TopologyRecord(
                modifier=str(recordGroup.attrs["modifier"]),
                roundNumber=int(recordGroup.attrs["roundNumber"]),
                time=float(recordGroup.attrs["time"]),
                plan={entryName: values[:] for entryName, values in recordGroup.items()},
                fingerprint=str(recordGroup.attrs["fingerprint"]),
            )
            for recordGroup in recordGroups[len(appliedRecords) :]
        ]
        self.topology.replayHistory(records, journal)
        readRestartDataInto(f["modelModifiers"], self.modelModifiers)
        # Bring the mesh-dependent consumers (ties, contact surfaces) up to date with the replayed mesh, as
        # they were when the checkpoint was written.
        self.topology.refreshMeshDependents()

        for nf in self.nodeFields.values():
            storedField = f["nodeFields"].get(nf.name)
            if storedField is None:
                raise RestartError("the checkpoint holds no node field {:}".format(nf.name))

            for entryName in NodeField.ENTRIES:
                storedField[entryName].read_direct(nf[entryName])

        # A variable the checkpoint does not hold is left as it is: a constraint whose number of
        # unknowns follows the mesh (a mortar contact's multipliers) holds its setup count until its
        # own refresh, which then restores its values from its own restart data by entity.
        storedScalarVariables = f["scalarVariables"].attrs
        for name, scalarVariable in self.scalarVariables.items():
            if name in storedScalarVariables:
                scalarVariable.value = storedScalarVariables[name]

        self.additionalParameters = dict(f["additionalParameters"].attrs)

        # Sound only because the replay reproduces the original numbering exactly (verified by fingerprint):
        # a missing element means a mismatched model and must be reported.
        for elementKey, stateVars in f["elements"].items():
            elNumber = int(elementKey)
            element = self.elements.get(elNumber)
            if element is None:
                raise RestartError(
                    "the checkpoint holds state for element {:}, which does not exist after the "
                    "topology replay -- the replayed model does not match the one checkpointed".format(elNumber)
                )
            element.setStateVars(stateVars[:])

        # A rigid body moves its surface nodes into the current configuration, a pure function of
        # its reference point's restored DOFs: put them where the uninterrupted run had them.
        for rigidBody in self.rigidBodies.values():
            rigidBody.updateKinematics()

        readRestartDataInto(f["constraints"], self.constraints)


def printPrettyModelSummary(model: FEModel, journal: Journal):
    identification = "PrettyModelSummary"

    def wrapList(theList):
        for line in textwrap.wrap("[" + ", ".join(theList) + "]"):
            journal.message(
                "  {:<20} ".format(line),
                identification,
                0,
            )

    journal.message(
        "Finite element model with spatial dimension {:}{:} has".format(
            model.domainSize, " (axisymmetric)" if model.axisymmetric else ""
        ),
        identification,
        0,
    )
    journal.message(
        " {:<20}{:<15} ".format("nodes:", len(model.nodes)),
        identification,
        0,
    )
    journal.message(
        " {:<20}{:<15} ".format("node sets:", len(model.nodeSets)),
        identification,
        0,
    )
    wrapList(model.nodeSets.keys())
    journal.message(
        " {:<20}{:<15} ".format("node fields:", len(model.nodeFields)),
        identification,
        0,
    )
    wrapList(["{:} ({:})".format(k, len(v.nodes)) for k, v in model.nodeFields.items()])
    journal.message(
        " {:<20}{:<15}".format("elements: ", len(model.elements)),
        identification,
        0,
    )
    journal.message(
        " {:<20}{:<15}".format("element sets: ", len(model.elementSets)),
        identification,
        0,
    )
    wrapList(model.elementSets.keys())
    if model.constraints:
        journal.message(
            " {:<20}{:<15}".format("constraints: ", len(model.constraints)),
            identification,
            0,
        )
    if model.multiPointConstraints:
        journal.message(
            " {:<20}{:<15}".format("multi-point constraints: ", len(model.multiPointConstraints)),
            identification,
            0,
        )
    if model.scalarVariables:
        journal.message(
            " {:<20}{:<15}".format("scalar variables: ", len(model.scalarVariables)),
            identification,
            0,
        )
    journal.message(
        " {:<20}{:<15}".format("materials: ", len(model.materials)),
        identification,
        0,
    )
    wrapList(model.materials.keys())

    if model.analyticalFields:
        journal.message(
            " {:<20}{:<15}".format("analytical fields: ", len(model.analyticalFields)),
            identification,
            0,
        )
        wrapList(model.analyticalFields.keys())
