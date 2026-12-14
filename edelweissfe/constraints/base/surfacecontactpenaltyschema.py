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
"""
The options shared by the integrated (surface-to-surface) penalty contact constraints, the contact points of the
slave surface and the penalty law they choose.
"""

from dataclasses import dataclass

from edelweissfe.constraints.base.contactpoints import ContactPoints
from edelweissfe.constraints.base.contactpointsatslavenodes import (
    ContactPointsAtSlaveNodes,
)
from edelweissfe.constraints.base.contactpointsonslavesurface import (
    ContactPointsOnSlaveSurface,
)
from edelweissfe.constraints.base.penaltylaw import PenaltyLaw, penaltyLaw
from edelweissfe.models.femodel import FEModel
from edelweissfe.sets.elementset import ElementSet
from edelweissfe.utils.schema import schemaField


@dataclass(frozen=True)
class SurfaceContactPenaltySchema:
    """The options of the slave side and the penalty law, shared by
    :mod:`~edelweissfe.constraints.surfacetodeformablesurfacepenalty` and
    :mod:`~edelweissfe.constraints.surfacetodiscreterigidbodypenalty`, which add their master side. The slave side
    is a :class:`~edelweissfe.constraints.base.contactpoints.ContactPoints`, built from these options by
    :func:`contactPointsOfTheSlaveSurface`.

    The law option is spelled ``type`` in the input file but the field is named
    ``contactType`` here -- a dataclass field literally called ``type`` would shadow the builtin,
    which this project's conventions avoid. ``penalty`` is an interface stiffness modulus per unit
    area, multiplied by the area each contact point stands for (its quadrature weight times the facet measure, or the
    tributary area of a node, each times the out-of-plane extent: :ref:`contact-out-of-plane`). The law of
    ``type=tabular`` takes its stiffness from its table instead, and no ``penalty`` (:func:`penaltyLawOfTheOptions`).
    """

    slaveSurface: str | None = schemaField(
        description="The element set of contact facet elements (Tria3ContactFacet/Line2ContactFacet) "
        "forming the slave surface; the contact points lie on these facets, by default at quadrature points. "
        "The facets must come from the surface element generator, which stamps their parent faces.",
        dtype=str,
        default=None,
        required=True,
    )
    penalty: float | None = schemaField(
        description="The numerical penalty value, an interface stiffness modulus per unit slave surface area. "
        "Required, except with type=tabular, which takes its stiffness from its table and no penalty.",
        dtype=float,
        default=None,
    )
    contactType: str = schemaField(
        description="The formulation type: 'linear' (linear force, constant stiffness with jump), "
        "'quadratic' (quadratic force, linear stiffness) or 'tabular' (the pressures of pressureOverclosureTable).",
        dtype=str,
        default="linear",
        optionName="type",
    )
    clearance: float = schemaField(
        description="With type=linear or quadratic: Abaqus' clearance c0 at which the contact pressure is zero "
        "(*SURFACE BEHAVIOR). A point closes while its gap is below c0, with the force of the law at the gap less c0: "
        "surfaces that touch carry the force of the penetration c0, separated ones settle at gaps up to c0. "
        "searchDistance must reach it. 0: a point closes once it penetrates.",
        dtype=float,
        default=0.0,
    )
    pressureOverclosureTable: str | None = schemaField(
        description="With type=tabular: a text file of the contact pressure over the overclosure (the negative gap), "
        "one 'pressure, overclosure' pair per line (the order of Abaqus' *SURFACE BEHAVIOR, "
        "PRESSURE-OVERCLOSURE=TABULAR), starting at the pressure 0, the overclosures increasing, the pressures not "
        "decreasing, the last segment rising. The pressure is linear in between and continued with the last slope "
        "beyond the table. A negative first overclosure is a clearance, as in Abaqus.",
        dtype=str,
        default=None,
    )
    nQuadraturePoints: int = schemaField(
        description="The number of quadrature points per slave facet: 1, 3 or 6 for a Tria3 facet "
        "(3D), 1, 2 or 3 for a Line2 facet (2D). The default of 3 integrates the parent face's "
        "shape functions exactly over a facet, which is what makes the consistent nodal loads -- "
        "including the negative corner loads of a serendipity face -- come out exactly.",
        dtype=int,
        default=3,
    )
    searchDistance: float | None = schemaField(
        description="An optional broadphase distance for the per-increment candidate-facet search. "
        "If not given, no distance gate: every contact point is paired with the master (see the constraint for the "
        "rules of the pairing).",
        dtype=float,
        default=None,
    )
    contactPoints: str = schemaField(
        description="The contact points of the slave surface: 'quadraturePoints' (nQuadraturePoints quadrature "
        "points on each slave facet, distributed with the slave parent face's shape functions) or 'nodes' (the "
        "slave nodes, each standing for its tributary area).",
        dtype=str,
        default="quadraturePoints",
    )
    sliding: str = schemaField(
        description="The kinematic treatment of the contact geometry. Only 'small' (Abaqus-style "
        "small sliding: the closest-point projection -- master facet, parametric location and "
        "normal -- is frozen at every contact search from the last converged configuration, making the "
        "gap linear in the displacement DOFs) is implemented; 'finite' is rejected.",
        dtype=str,
        default="small",
    )


def penaltyLawOfTheOptions(
    configuration: SurfaceContactPenaltySchema, laws: dict, constraintName: str
) -> tuple[PenaltyLaw, float]:
    """The penalty law of the options of an integrated contact constraint (``type``, ``clearance``,
    ``pressureOverclosureTable``, :func:`~edelweissfe.constraints.base.penaltylaw.penaltyLaw`), and the penalty
    modulus the constraint multiplies the area of each point with: the option ``penalty``, or 1 for a law whose
    stiffness is its own (:attr:`~edelweissfe.constraints.base.penaltylaw.PenaltyLaw.takesAPenaltyModulus`), which
    so sees the area alone.

    Parameters
    ----------
    configuration
        The options of the constraint.
    laws
        The laws the constraint accepts, by name.
    constraintName
        The name of the constraint, for error messages.

    Returns
    -------
    tuple
        The law, and the penalty modulus.
    """

    law = penaltyLaw(configuration.contactType, laws, configuration.clearance, configuration.pressureOverclosureTable)
    if law.takesAPenaltyModulus:
        if configuration.penalty is None:
            raise ValueError(f"Constraint '{constraintName}': type={law.name} requires a penalty.")
        if configuration.penalty <= 0.0:
            raise ValueError("The penalty must be positive: a non-positive penalty silently disables contact.")
        penalty = configuration.penalty
    else:
        if configuration.penalty is not None:
            raise ValueError(
                f"Constraint '{constraintName}': type={law.name} takes its stiffness from its table; do not give a "
                "penalty."
            )
        penalty = 1.0
    if configuration.searchDistance is not None and configuration.searchDistance < law.clearance:
        raise ValueError(
            f"Constraint '{constraintName}': the searchDistance {configuration.searchDistance} is smaller than the "
            f"clearance {law.clearance}, the gap below which a point closes: points that close would not be paired."
        )
    return law, penalty


#: The kinds of contact points an input file can choose, by the value of the ``contactPoints`` option.
_contactPointsFromInput = {
    "quadraturepoints": lambda facets, nQuadraturePoints, model, name: ContactPointsOnSlaveSurface(
        facets, nQuadraturePoints, model, name
    ),
    "nodes": lambda facets, nQuadraturePoints, model, name: ContactPointsAtSlaveNodes(facets, model, name),
}


def contactPointsOnFacets(
    kind: str, facets: ElementSet, nQuadraturePoints: int, model: FEModel, constraintName: str
) -> ContactPoints:
    """The contact points an input file chooses on a set of contact facets: their quadrature points or their nodes
    (option ``contactPoints``), with their areas measured from the model
    (:func:`~edelweissfe.constraints.base.contactpoints.outOfPlaneExtentAt`).

    Parameters
    ----------
    kind
        The value of the option ``contactPoints``: 'quadraturePoints' or 'nodes'.
    facets
        The element set of the contact facets.
    nQuadraturePoints
        The number of quadrature points per facet; unused for nodes.
    model
        The model, holding the elements the areas are measured as.
    constraintName
        The name of the constraint, for error messages.

    Returns
    -------
    ContactPoints
        The contact points.
    """

    contactPointsOfSurface = _contactPointsFromInput.get(kind.lower())
    if contactPointsOfSurface is None:
        raise ValueError(
            f"Constraint '{constraintName}': contactPoints '{kind}' is not supported. Use 'quadraturePoints' or 'nodes'."
        )
    return contactPointsOfSurface(facets, nQuadraturePoints, model, constraintName)


def contactPointsOfTheSlaveSurface(
    configuration: SurfaceContactPenaltySchema, model: FEModel, constraintName: str
) -> ContactPoints:
    """The contact points an input file chooses on the slave surface of a contact constraint
    (:func:`contactPointsOnFacets`). A kind of point of another library is given to a constraint in code, not chosen
    in an input file.

    Parameters
    ----------
    configuration
        The options of the constraint.
    model
        The model, holding the slave surface's element set and the elements the areas are measured as.
    constraintName
        The name of the constraint, for error messages.

    Returns
    -------
    ContactPoints
        The contact points.
    """

    return contactPointsOnFacets(
        configuration.contactPoints,
        model.elementSets[configuration.slaveSurface],
        configuration.nQuadraturePoints,
        model,
        constraintName,
    )
