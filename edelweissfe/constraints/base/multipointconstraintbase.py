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

from abc import ABC, abstractmethod

from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.utils.schema import OptionSchemaProvider


class MultiPointConstraintBase(OptionSchemaProvider, ABC):
    """Base class for linear multi-point constraints (MPCs) enforced by degree-of-freedom
    elimination (master-slave condensation), Abaqus-style.

    Unlike :class:`~edelweissfe.constraints.base.constraintbase.ConstraintBase`, a multi-point
    constraint contributes nothing to the load vector or the system matrix, owns no degrees of
    freedom, and needs no VIJ block. Instead, it declares linear dependencies

    .. math::
        u_s = \\sum_a N_a \\, u_{m_a}

    between a slave degree of freedom :math:`u_s` and master degrees of freedom :math:`u_{m_a}`.
    The solver collects these records from all multi-point constraints in the model, condenses
    the slave degrees of freedom out of the system of equations (implicit solvers), or folds slave
    masses/forces onto the masters and slaves the kinematics directly (explicit dynamics). See
    :class:`~edelweissfe.numerics.mpctransformation.MultiPointConstraintTransformation`.

    Multi-point constraints are defined via the ``*constraint`` keyword like ordinary constraints,
    but live in :attr:`~edelweissfe.models.femodel.FEModel.multiPointConstraints` and stay outside
    the numbering of the degrees of freedom and the constraint assembly loop entirely.

    A degree of freedom may be claimed as slave by at most one multi-point constraint of a model --
    the condensation operator rejects duplicate claims. Constraints that build their slave set
    dynamically (e.g. a tie re-projecting its surface after adaptive refinement) therefore query
    :meth:`claimedSlaveNodes` on their peers to stay out of each other's way.
    """

    #: The constraint's own records, ``(slaveNode, ...)`` tuples with the slave node first. Declared
    #: here so :meth:`claimedSlaveNodes` has a meaningful default for every subclass; subclasses
    #: storing their records elsewhere override :meth:`claimedSlaveNodes` instead.
    _records: list = []

    #: Whether a slave DOF of this constraint may be left to an earlier constraint that claims it too
    #: (its record is then dropped). If False (e.g. hanging nodes), a dropped record is an error.
    mayYieldSlaveToEarlierClaim: bool = True

    #: Whether a slave DOF of this constraint that a Dirichlet boundary condition prescribes is expected, so that the
    #: solver drops its record (the boundary condition wins, the DOF stays independent) and reports it quietly. True
    #: for a constraint that stabilizes the free DOFs only, e.g. the aggregation of ill-conditioned DOFs, where
    #: dropping the record is the intended behaviour, not a sign of an inconsistent model. If False (the default), a
    #: dropped record that changes the model is reported as a warning, see
    #: :meth:`~edelweissfe.solvers.base.nonlinearsolverbase.NonlinearSolverBase._reconcileMPCDirichletConflicts`.
    slavesYieldToDirichlet: bool = False

    @classmethod
    def fromConstraintDefinition(
        cls,
        name: str,
        definition: dict,
        model: FEModel,
        journal: "Journal" = None,
        subKeywordOptions: dict[str, list[dict]] | None = None,
    ) -> "MultiPointConstraintBase":
        """Create this constraint from a parsed ``.inp`` constraint definition.

        See :meth:`edelweissfe.constraints.base.constraintbase.ConstraintBase.fromConstraintDefinition`
        for the rationale and the ``>>`` blocks; this is the same seam for the multi-point-constraint hierarchy.

        Parameters
        ----------
        name
            The name of the constraint.
        definition
            The parsed option mapping for this constraint (the datalines-derived ``kwargs``).
        model
            The model tree.
        journal
            The journal instance.
        subKeywordOptions
            The ``>>`` blocks of the definition, by sub-keyword name.

        Returns
        -------
        MultiPointConstraintBase
            The constructed constraint.
        """
        return cls(name, model, **definition)

    @abstractmethod
    def __init__(self, name: str, model: FEModel, *args, **kwargs):
        """The multi-point constraint base class.

        Parameters
        ----------
        name
            The name of the constraint.
        model
            The model tree.
        kwargs
            Key value pairs of options.
        """

    @abstractmethod
    def getMultiPointConstraints(self, numbering) -> list[tuple[int, list[tuple[int, float]]]]:
        """Return the linear dependency records of this constraint in global degree-of-freedom
        indices of the given numbering.

        Parameters
        ----------
        numbering
            The current :class:`~edelweissfe.numerics.dofnumbering.DofNumbering`, used to resolve
            (node, field, component) to global degree-of-freedom indices.

        Returns
        -------
        list[tuple[int, list[tuple[int, float]]]]
            One record per slave degree of freedom:
            ``(slaveDofIndex, [(masterDofIndex, coefficient), ...])``.
        """

    @staticmethod
    def nodalDofRecords(fieldVariableIndices, field: str, slaveNode, masters: list) -> list:
        """The degree-of-freedom records of one nodal dependency :math:`\\boldsymbol{u}_s = \\sum_a w_a
        \\boldsymbol{u}_a`, component by component: each record becomes one row :math:`s` of the transformation
        :math:`\\mathbf{T}` of :class:`~edelweissfe.numerics.mpctransformation.MultiPointConstraintTransformation`,
        which condenses the system matrix to :math:`\\mathbf{T}^\\mathsf{T} \\mathbf{K} \\mathbf{T}`.

        Parameters
        ----------
        fieldVariableIndices
            The global indices of the field variables, ``numbering.idcsOfFieldVariablesInDofVector``.
        field
            The field of the slave and the masters.
        slaveNode
            The slave node.
        masters
            ``[(masterNode, weight), ...]``.

        Returns
        -------
        list[tuple[int, list[tuple[int, float]]]]
            One record per component of the field.
        """
        slaveDofs = fieldVariableIndices[slaveNode.fields[field]]
        masterDofs = [(fieldVariableIndices[mNode.fields[field]], w) for mNode, w in masters]
        return [
            (slaveDofs[component], [(mDofs[component], w) for mDofs, w in masterDofs if w != 0.0])
            for component in range(len(slaveDofs))
        ]

    def claimedSlaveNodes(self) -> set:
        """Return the nodes this constraint claims as multi-point-constraint slaves.

        Peer constraints use this to avoid claiming the same slave twice, which the condensation
        operator would reject. The default derives the set from :attr:`_records`, whose entries are
        expected to carry the slave node as their first item.

        Returns
        -------
        set
            The slave nodes of this constraint.
        """

        return {record[0] for record in self._records}

    def acceptLastState(self):
        """Called by :meth:`~edelweissfe.models.femodel.FEModel.acceptTheStateOfTheConstraints` when an increment
        is accepted, so a stateful multi-point constraint can promote the state of the last
        (converged) iterate to its history.

        The default implementation does nothing, which is correct for every stateless constraint
        (i.e. every constraint that does not override this method)."""

    @property
    def nodes(self) -> list:
        """The nodes this constraint needs fields on, as for
        :attr:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.nodes`.

        The default is none: the slaves and masters of most multi-point constraints are element
        nodes, which already carry their fields.
        """
        return []

    @property
    def fields(self) -> list:
        """The fields this constraint needs on each of :attr:`nodes`, as for
        :attr:`~edelweissfe.constraints.base.constraintbase.ConstraintBase.fields`."""
        return []
