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
"""An element-based ``*surface`` whose datalines name the same face number for several element sets
holds the union of these sets on that face, as in Abaqus; a later dataline must not replace an earlier
one."""

from collections import defaultdict

import pytest

from edelweissfe.generators.abqmodelconstructor import AbqModelConstructor
from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel

nElements = 6


def stripOfQuads(surfaceDatalines: list, extraElSets: dict | None = None) -> dict:
    """The input file of a strip of CPE4 elements 1-6 with the element sets 'nose' (1-3) and 'shank'
    (4-6), and a surface 'outer' with the given datalines."""

    inputFile = defaultdict(list)
    inputFile["node"] = [
        {"nSet": None, "datalines": ["{:}, {:}, 0.0".format(i, float(i)) for i in range(1, 2 * nElements + 3)]}
    ]
    inputFile["element"] = [
        {
            "type": "CPE4",
            "provider": "edelweiss",
            "elSet": None,
            "elset": None,
            "datalines": [
                "{:}, {:}, {:}, {:}, {:}".format(e, e, e + 1, e + nElements + 2, e + nElements + 1)
                for e in range(1, nElements + 1)
            ],
        }
    ]
    elSets = {"nose": [1, 2, 3], "shank": [4, 5, 6], **(extraElSets or {})}
    inputFile["elSet"] = [
        {"elSet": name, "datalines": [", ".join(str(e) for e in members)]} for name, members in elSets.items()
    ]
    inputFile["surface"] = [{"name": "outer", "type": "element", "datalines": surfaceDatalines}]
    return inputFile


def surfaceOf(inputFile: dict):
    model = AbqModelConstructor(Journal(verbose=False)).createGeometryFromInputFile(FEModel(2), inputFile)
    return model, model.surfaces["outer"]


def elementNumbers(elements) -> list:
    return [el.elNumber for el in elements]


def test_a_face_number_named_twice_holds_both_element_sets():
    model, surface = surfaceOf(stripOfQuads(["nose, S2", "shank, S2"]))

    assert list(surface.keys()) == [2]
    assert elementNumbers(surface[2]) == [1, 2, 3, 4, 5, 6]
    assert surface[2] is model.elementSets["outer_S2"]


def test_a_face_number_named_once_keeps_its_element_set():
    model, surface = surfaceOf(stripOfQuads(["nose, S2", "shank, S3"]))

    assert surface[2] is model.elementSets["nose"]
    assert surface[3] is model.elementSets["shank"]


def test_overlapping_element_sets_give_each_face_once():
    _, surface = surfaceOf(stripOfQuads(["nose, S1", "shank, S1", "middle, S1"], {"middle": [3, 4]}))

    assert elementNumbers(surface[1]) == [1, 2, 3, 4, 5, 6]


def test_the_union_does_not_replace_an_existing_element_set():
    with pytest.raises(ValueError, match="outer_S2"):
        surfaceOf(stripOfQuads(["nose, S2", "shank, S2"], {"outer_S2": [1]}))
