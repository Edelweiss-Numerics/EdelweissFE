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
"""A single hexa20 cube fixture, and two cubes in contact, shared by the contact tests."""

import numpy as np

from edelweissfe.elements.displacementelement.element import DisplacementElement
from edelweissfe.generators.surfaceelementgenerator import buildContactFacets
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.points.node import Node
from edelweissfe.sections.plane import PlaneSectionSchema
from edelweissfe.sections.plane import Section as PlaneSection
from edelweissfe.sets.elementset import ElementSet

_HEXA20_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)

_SIDE = 2.0

#: Face numbers of the hexa20 node ordering, per the generator's face tables.
_YMIN, _YMAX = 1, 2


def _hexa20Coordinates(yOffset: float) -> list:
    """The 20 node coordinates of a side-``_SIDE`` cube whose y span starts at ``yOffset``.

    The corner ring order is boxGen's own -- (0,0), (0,S), (S,S), (S,0) in the (x, z) plane -- which
    is what the generator's face tables were verified against. Transposing two corners still yields
    a geometrically valid cube whose face areas and shape-function integrals are unchanged, but it
    reverses the face normals, so a contact fixture built that way reports penetration where there
    is separation. Hence the orientation assertion in the tests below.
    """

    corners = [
        np.array([0.0, yOffset, 0.0]),
        np.array([0.0, yOffset, _SIDE]),
        np.array([_SIDE, yOffset, _SIDE]),
        np.array([_SIDE, yOffset, 0.0]),
        np.array([0.0, yOffset + _SIDE, 0.0]),
        np.array([0.0, yOffset + _SIDE, _SIDE]),
        np.array([_SIDE, yOffset + _SIDE, _SIDE]),
        np.array([_SIDE, yOffset + _SIDE, 0.0]),
    ]
    return corners + [0.5 * (corners[a] + corners[b]) for a, b in _HEXA20_EDGES]


#: Edge numbers of the quad8 node ordering, per the generator's face tables: (0, 1) and (2, 3).
_QUAD8_YMIN, _QUAD8_YMAX = 1, 3


def _quad8Coordinates(yOffset: float) -> list:
    """The 8 node coordinates of a side-``_SIDE`` square whose y span starts at ``yOffset``: the corners
    counter-clockwise, then the midside nodes of the edges (0, 1), (1, 2), (2, 3), (3, 0)."""

    corners = [
        np.array([0.0, yOffset]),
        np.array([_SIDE, yOffset]),
        np.array([_SIDE, yOffset + _SIDE]),
        np.array([0.0, yOffset + _SIDE]),
    ]
    return corners + [0.5 * (corners[a] + corners[(a + 1) % 4]) for a in range(4)]


def twoBlockModel(
    journal: Journal,
    penetration: float,
    nodalWeights: str = "facetConsistent",
    mapping=None,
    origin: np.ndarray | None = None,
    facets: str = "triangulated",
    dimension: int = 3,
) -> tuple:
    """Two hexa20 cubes meeting at y = 0, the lower one overlapping the upper by ``penetration``,
    with the lower block's Ymax face as slave and the upper block's Ymin face as master, both as
    contact facet sets. Shared by the tests of the facet-based contact formulations. ``mapping``, if
    given, maps every node coordinate after the blocks are placed -- to curve or distort the
    interface; ``origin``, if given, moves the corner of the two cubes at the origin there (after ``mapping``), e.g.
    far from the origin of the coordinates. ``facets`` is the surface element generator's discretization of both surfaces:
    'triangulated' (midside triangulation) or 'wholeFace'. With ``dimension=2`` the blocks are two
    CPE8 squares of the same side, meeting along the line y = 0, in a plane section of unit thickness, and the
    surfaces are their edges.

    Returns
    -------
    tuple
        ``(model, slaveSurface, masterSurface)``.
    """

    model = FEModel(dimension)
    coordinates, elementType = (_hexa20Coordinates, "C3D20") if dimension == 3 else (_quad8Coordinates, "CPE8")
    yMin, yMax = (_YMIN, _YMAX) if dimension == 3 else (_QUAD8_YMIN, _QUAD8_YMAX)
    label = 1
    elements = {}
    with model.topology.changes():
        for key, yOffset in (("upper", 0.0), ("lower", -_SIDE + penetration)):
            nodes = []
            for x in coordinates(yOffset):
                x = x if mapping is None else mapping(x)
                node = Node(label, x if origin is None else x + origin)
                model.nodes[label] = node
                nodes.append(node)
                label += 1
            (elNumber,) = model.topology.reserveElementNumbers(1)
            element = DisplacementElement(elementType, elNumber)
            element.setNodes(nodes)
            model.createElement(element)
            elements[key] = element

        if dimension == 2:
            # a plane model is a slice of the thickness of its sections, which the contact points stand for
            model.sections["blocks"] = PlaneSection(
                "blocks",
                model,
                {},
                [ElementSet("blocks", list(elements.values()))],
                configuration=PlaneSectionSchema(thickness=1.0),
            )

        model.surfaces["masterFace"] = {yMin: ElementSet("m", [elements["upper"]])}
        model.surfaces["slaveFace"] = {yMax: ElementSet("s", [elements["lower"]])}

        # A face kept whole is not triangulated, so the triangulation is only given for facets.
        triangulation = "midside" if facets == "triangulated" else "corner"
        masterSetName, _ = buildContactFacets(
            model, "masterFace", "mst", triangulation, nodalWeights, journal, facets=facets
        )
        slaveSetName, _ = buildContactFacets(
            model, "slaveFace", "slv", triangulation, nodalWeights, journal, facets=facets
        )

    return model, model.elementSets[slaveSetName], model.elementSets[masterSetName]
