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
#  Paul Hofer paul.hofer@uibk.ac.at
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
"""Every named surface of the structured generators lies on the side its name says.

A surface is a set of element faces, given by the Abaqus face number. The face numbers are defined by the element's
natural coordinates (S1 of a hexahedron is the face zeta = -1, ...), not by the global axes, so a generator that
orders its element nodes differently from another one also needs different face numbers. This test checks, for each
named surface, that all corner nodes of every face lie on the named plane or cylinder.
"""

import numpy as np
import pytest

from edelweissfe.generators.boxgen import BoxgenSchema
from edelweissfe.generators.boxgen import Generator as BoxGenerator
from edelweissfe.generators.cylindergenerator import CylinderGeneratorSchema
from edelweissfe.generators.cylindergenerator import Generator as CylinderGenerator
from edelweissfe.generators.pipegen import Generator as PipeGenerator
from edelweissfe.generators.pipegen import PipegenSchema
from edelweissfe.generators.planerectquad import Generator as PlaneRectQuadGenerator
from edelweissfe.generators.planerectquad import PlaneRectQuadSchema
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel

TOL = 1e-9

# natural coordinates of the corner nodes of the Abaqus quadrilateral and hexahedron
QUAD_CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
HEX_CORNERS = np.array(
    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float
)

# the Abaqus faces in natural coordinates: face number -> (natural coordinate index, its value on the face)
QUAD_FACES = {1: (1, -1), 2: (0, 1), 3: (1, 1), 4: (0, -1)}
HEX_FACES = {1: (2, -1), 2: (2, 1), 3: (1, -1), 4: (0, 1), 5: (1, 1), 6: (0, -1)}


def faceCornerCoordinates(element, face):
    """The coordinates of the corner nodes of one face of an element."""
    corners, faces = (QUAD_CORNERS, QUAD_FACES) if element.nSpatialDimensions == 2 else (HEX_CORNERS, HEX_FACES)
    coordinateIndex, value = faces[face]
    onFace = np.flatnonzero(corners[:, coordinateIndex] == value)
    return np.array([element.nodes[i].coordinates for i in onFace])


def generate(generatorClass, schemaClass, domainSize, **options):
    """Run a generator into a fresh model."""
    model = FEModel(domainSize)
    with model.topology.changes():
        generatorClass(
            "gen", model, Journal(verbose=False), configuration=schemaClass(elProvider="edelweiss", **options)
        )
    return model


def plane(axis, value):
    """The signed distance of points from the plane x[axis] = value."""
    return lambda x: x[:, axis] - value


def radius(value):
    """The signed distance of points from the cylinder of radius value about the y axis through the origin."""
    return lambda x: np.hypot(x[:, 0], x[:, 2]) - value


CASES = {
    "boxGen": (
        BoxGenerator,
        BoxgenSchema,
        3,
        dict(lX=1.0, lY=2.0, lZ=3.0, nX=2, nY=3, nZ=2),
        {
            "bottom": plane(1, 0.0),
            "top": plane(1, 2.0),
            "left": plane(0, 0.0),
            "right": plane(0, 1.0),
            "back": plane(2, 0.0),
            "front": plane(2, 3.0),
        },
    ),
    "pipeGen": (
        PipeGenerator,
        PipegenSchema,
        3,
        dict(Ro_y="2.0", lT=0.5, lY=3.0, phi=90.0, nT=2, nC=3, nY=3),
        {
            "inner": radius(1.5),
            "outer": radius(2.0),
            "bottom": plane(1, 0.0),
            "top": plane(1, 3.0),
            "begin": plane(0, 0.0),
            "end": plane(2, 0.0),
        },
    ),
    "cylinderGen": (
        CylinderGenerator,
        CylinderGeneratorSchema,
        3,
        dict(axis="y", radius=2.0, lY=3.0, nR=2, nY=3),
        {
            "outer": radius(2.0),
            "bottom": plane(1, 0.0),
            "top": plane(1, 3.0),
        },
    ),
    "planeRectQuad": (
        PlaneRectQuadGenerator,
        PlaneRectQuadSchema,
        2,
        dict(length=2.0, h=3.0, nX=2, nY=3),
        {
            "bottom": plane(1, 0.0),
            "top": plane(1, 3.0),
            "left": plane(0, 0.0),
            "right": plane(0, 2.0),
        },
    ),
}

ELEMENT_TYPES = {
    "boxGen": ["C3D8", "C3D20"],
    "pipeGen": ["C3D8", "C3D20"],
    "cylinderGen": ["C3D8", "C3D20"],
    "planeRectQuad": ["CPE4", "CPE8"],
}


@pytest.mark.parametrize(
    "generatorName, elType", [(name, elType) for name, elTypes in ELEMENT_TYPES.items() for elType in elTypes]
)
def test_named_surfaces_lie_on_their_side(generatorName, elType):
    generatorClass, schemaClass, domainSize, options, sides = CASES[generatorName]
    model = generate(generatorClass, schemaClass, domainSize, elType=elType, **options)

    for side, distance in sides.items():
        surface = model.surfaces["gen_" + side]
        assert len(surface) > 0
        for face, elements in surface.items():
            assert len(elements) > 0
            for element in elements:
                assert np.all(
                    np.abs(distance(faceCornerCoordinates(element, face))) < TOL
                ), f"{generatorName} surface '{side}': face {face} of element {element.elNumber} is not on that side"
