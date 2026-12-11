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
"""A whole-face contact surface read from a mesh knows no solid element; in a 2D model the contact finds it by the
nodes, for the thickness of its tributary areas."""

import numpy as np
from _hexa20cube import twoBlockModel  # noqa: E402  (tests/ is on sys.path)

from edelweissfe.constraints.base.contactpointsatslavenodes import (
    tributaryAreasOfSlaveNodes,
)
from edelweissfe.generators.surfaceelementgenerator import asFacets
from edelweissfe.journal.journal import Journal


def test_a_surface_without_its_solid_elements_has_the_same_tributary_areas():
    model, slaveSurface, _ = twoBlockModel(Journal(), penetration=0.0, facets="wholeFace", dimension=2)
    facets = asFacets(list(slaveSurface), slaveSurface.name)
    nodes, areas = tributaryAreasOfSlaveNodes(facets, model)

    for element in slaveSurface:
        element.setParentElement(None)
    facetsFromMesh = asFacets(list(slaveSurface), slaveSurface.name)
    nodesFromMesh, areasFromMesh = tributaryAreasOfSlaveNodes(facetsFromMesh, model)

    assert nodesFromMesh == nodes
    np.testing.assert_array_equal(areasFromMesh, areas)
    assert areas.sum() > 0.0
