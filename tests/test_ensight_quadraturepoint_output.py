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
The Ensight export of quadrature point results (``>>perQuadraturePoint``), read back from the
written files: each element is split into one linear sub-element per quadrature point of its
Gauss rule, in proportion to the weights, which carries the result of the quadrature point it
contains.

The decks prescribe the displacement ``u_i = A_i x_i x_j`` (``j`` the next direction) at all nodes
of a regular mesh, which bilinear and serendipity elements represent exactly. With a Poisson's
ratio of zero the normal stress ``sigma_ii = E A_i x_j`` hence tells where it was evaluated,
whatever order an element numbers its quadrature points in.
"""

import glob
import itertools

import numpy as np
import pytest

from edelweissfe.drivers.inputfiledrivensimulation import finiteElementSimulation
from edelweissfe.elements._hexa3dnodeordering import (
    hexa8DNdXi,
    hexa8N,
    hexa8NodeXi,
    hexa20N,
    hexa20NodeXi,
)
from edelweissfe.elements._quad2dnodeordering import (
    quad4N,
    quad4NodeXi,
    quad8N,
    quad8NodeXi,
)
from edelweissfe.journal.journal import Journal
from edelweissfe.outputmanagers.ensight import (
    EnsightConfigurationSchema,
    EnsightSchema,
    OutputManager,
    createQuadraturePointPartFromElementSet,
    createUnstructuredPartFromElementSet,
)
from edelweissfe.points.node import Node
from edelweissfe.utils.inputfileparser import parseInputFile

E = 1000.0
AMPLITUDES = (1e-3, 2e-3, 3e-3)
LENGTHS = (3.0, 1.0, 2.0)
DIVISIONS = (3, 2, 2)

NODES_PER_SHAPE = {"point": 1, "bar2": 2, "quad4": 4, "quad8": 8, "hexa8": 8, "hexa20": 20}

DECK = """
*material, name={material}, id=mat{materialProvider}
{E}, 0.0

*section, name=section1, material=mat, {section}
all

*job, name=job, domain={dim}d
*solver, solver=NIST, name=theSolver

*modelGenerator, generator={generator}, name=gen
{mesh}, elType={elType}, elProvider={provider}

*fieldOutput
>>perNode, name=displacement, elSet=all, field=displacement, result=U
>>perElement, name=stress, elSet=all, result=stress, quadraturePoint={quadraturePoints}{function}
>>perElement, name=strain, elSet=all, result=strain, quadraturePoint={quadraturePoints}
{fieldOutputs}

*output, type=ensight, name=ensight
{ensight}
>>configuration, overwrite=yes

{analyticalFields}

*step, solver=theSolver
maxInc=1.0, minInc=1.0, maxNumInc=10, maxIter=10, stepLength=1
{dirichlets}
"""

MATERIALS = {
    "edelweiss": dict(material="linearelastic", materialProvider=", provider=edelweiss"),
    "marmot": dict(material="LINEARELASTIC", materialProvider=""),
}

# per number of Gauss points in a direction: the points, and the natural coordinates which split
# the element in proportion to the weights
GAUSS = {
    2: ((-1 / np.sqrt(3), 1 / np.sqrt(3)), (-1.0, 0.0, 1.0)),
    3: ((-np.sqrt(0.6), 0.0, np.sqrt(0.6)), (-1.0, -4 / 9, 4 / 9, 1.0)),
}

# (provider, element type, spatial dimensions, Gauss points per direction): 2D quadrilaterals and
# 3D hexahedra, linear and quadratic, the latter with reduced and with full integration
CASES = [
    (provider, elType, dim, n)
    for provider in ("edelweiss", "marmot")
    for elType, dim, n in (
        ("CPE4", 2, 2),
        ("CPS4", 2, 2),
        ("CPE8R", 2, 2),
        ("CPE8", 2, 3),
        ("C3D8", 3, 2),
        ("C3D20R", 3, 2),
        ("C3D20", 3, 3),
    )
]


ENSIGHT = """>>perNode, fieldOutput=displacement
>>perQuadraturePoint, fieldOutput=stress
>>perQuadraturePoint, fieldOutput=strain"""


def _run(
    tmp_path,
    monkeypatch,
    provider: str,
    elType: str,
    dim: int,
    quadraturePoints: str = None,
    function: str = None,
    fieldOutputs: str = "",
    ensight: str = ENSIGHT,
):
    """Run the deck in a temporary directory, which then holds the Ensight export; `function` is
    the f(x) of the stress field output, `fieldOutputs` are further field outputs, and `ensight`
    the definitions of the Ensight output manager."""

    if provider == "marmot":
        pytest.importorskip("edelweissfe.elements.marmotelement.element")
        pytest.importorskip("edelweissfe.materials.marmot.marmothypoelastic")

    axes = "xyz"[:dim]
    if dim == 2:
        mesh = "x0=0, l={:}, y0=0, h={:}, nX={:}, nY={:}".format(*LENGTHS[:2], *DIVISIONS[:2])
    else:
        mesh = "x0=0, lX={:}, y0=0, lY={:}, z0=0, lZ={:}, nX={:}, nY={:}, nZ={:}".format(*LENGTHS, *DIVISIONS)

    deck = DECK.format(
        **MATERIALS[provider],
        E=E,
        section="thickness=1.0, type=plane" if dim == 2 else "type=solid",
        dim=dim,
        generator="planeRectQuad" if dim == 2 else "boxGen",
        mesh=mesh,
        elType=elType,
        provider=provider,
        quadraturePoints=quadraturePoints or "0:{:}".format(2**dim),
        function=", f(x)='{:}'".format(function) if function else "",
        fieldOutputs=fieldOutputs,
        ensight=ensight,
        analyticalFields="\n".join(
            '*analyticalField, name=f{:}, type=scalarExpression\n"f(x,y,z)"="{:}*{:}"'.format(
                i, axes[i], axes[(i + 1) % dim]
            )
            for i in range(dim)
        ),
        dirichlets="\n".join(
            ">>dirichlet, name=u{0:}, nSet=all, field=displacement, {1:}={2:}, analyticalField=f{0:}".format(
                i, i + 1, AMPLITUDES[i]
            )
            for i in range(dim)
        ),
    )

    monkeypatch.chdir(tmp_path)
    (tmp_path / "test.inp").write_text(deck)
    return finiteElementSimulation(parseInputFile("test.inp"), verbose=False, suppressPlots=True)


class _EnsightFile:
    """Sequential reader of the records of an Ensight Gold C binary file."""

    def __init__(self, fileName: str):
        with open(fileName, "rb") as f:
            self._data = f.read()
        self._offset = 0

    def atEnd(self) -> bool:
        return self._offset >= len(self._data)

    def string(self, peek: bool = False) -> str:
        raw = self._data[self._offset : self._offset + 80]
        if not peek:
            self._offset += 80
        return raw.rstrip(b"\x00 ").decode()

    def array(self, dtype, size: int) -> np.ndarray:
        values = np.frombuffer(self._data, dtype, size, self._offset)
        self._offset += 4 * size
        return values


def _readGeometry(fileName: str) -> dict:
    """The parts of a geometry file by name: number, node coordinates, connectivity per shape."""

    f = _EnsightFile(fileName)
    assert f.string() == "C Binary"
    f.string(), f.string()
    assert f.string() == "node id given"
    assert f.string() == "element id given"

    parts = {}
    while not f.atEnd():
        assert f.string() == "part"
        number = int(f.array(np.int32, 1)[0])
        name = f.string()
        assert f.string() == "coordinates"
        nNodes = int(f.array(np.int32, 1)[0])
        f.array(np.int32, nNodes)
        coordinates = f.array(np.float32, 3 * nNodes).reshape(3, nNodes).T.astype(float)
        elements, labels = {}, {}
        while not f.atEnd() and f.string(peek=True) != "part":
            shape = f.string()
            nElements = int(f.array(np.int32, 1)[0])
            labels[shape] = f.array(np.int32, nElements)
            elements[shape] = f.array(np.int32, nElements * NODES_PER_SHAPE[shape]).reshape(nElements, -1) - 1
        parts[name] = dict(number=number, coordinates=coordinates, elements=elements, labels=labels)

    return parts


def _readVariable(fileName: str, parts: dict, size: int) -> dict:
    """The values of a variable file with `size` components by part name: an array per node, or an
    array per element shape."""

    partsByNumber = {part["number"]: (name, part) for name, part in parts.items()}

    f = _EnsightFile(fileName)
    f.string()
    values = {}
    while not f.atEnd():
        assert f.string() == "part"
        name, part = partsByNumber[int(f.array(np.int32, 1)[0])]
        if f.string(peek=True) == "coordinates":
            f.string()
            n = len(part["coordinates"])
            values[name] = f.array(np.float32, size * n).reshape(size, n).T.astype(float)
            continue
        values[name] = {}
        while not f.atEnd() and f.string(peek=True) != "part":
            shape = f.string()
            n = len(part["elements"][shape])
            values[name][shape] = f.array(np.float32, size * n).reshape(size, n).T.astype(float)

    return values


def _lastFile(pattern: str) -> str:
    return sorted(glob.glob(pattern))[-1]


def _cellsOfSubElements(part: dict, subShape: str, dim: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """For each sub-element of the regular mesh the Gauss point it contains and its extents, from
    where its centroid lies in its element."""

    spacing = np.array(LENGTHS[:dim]) / np.array(DIVISIONS[:dim])
    points, breakpoints = (np.array(values) for values in GAUSS[n])
    cellCenters = (breakpoints[:-1] + breakpoints[1:]) / 2

    centroids = part["coordinates"][:, :dim][part["elements"][subShape]].mean(axis=1)
    elementCenters = (np.floor(centroids / spacing) + 0.5) * spacing
    natural = (centroids - elementCenters) / (spacing / 2)
    cells = np.abs(natural[:, :, None] - cellCenters).argmin(axis=2)
    assert np.allclose(natural, cellCenters[cells], atol=1e-6)

    return elementCenters + points[cells] * spacing / 2, np.diff(breakpoints)[cells] * spacing / 2


@pytest.mark.parametrize("provider, elType, dim, n", CASES, ids=lambda v: str(v))
def test_quadrature_point_results_on_sub_elements(tmp_path, monkeypatch, provider, elType, dim, n):
    nQp = n**dim
    model, _ = _run(tmp_path, monkeypatch, provider, elType, dim, "0:{:}".format(nQp))

    nElements = len(model.elementSets["all"])
    divisions = np.array(DIVISIONS[:dim])
    spacing = np.array(LENGTHS[:dim]) / divisions
    amplitudes = np.array(AMPLITUDES[:dim])
    following = [(i + 1) % dim for i in range(dim)]

    parts = _readGeometry("ensight/geometry.geo_0000")
    base, part = parts["all"], parts["all_QP"]
    subShape = "quad4" if dim == 2 else "hexa8"

    # one linear sub-element per quadrature point
    assert list(part["elements"]) == [subShape]
    connectivity = part["elements"][subShape]
    assert len(connectivity) == nQp * nElements
    assert len(np.unique(part["labels"][subShape])) == nQp * nElements

    # the nodes are those of the lattice of n cells per element and direction: nodes shared by neighboring
    # elements are not duplicated, and nodes of the element set off that lattice are left out
    coordinates = part["coordinates"][:, :dim]
    assert len(coordinates) == np.prod(n * divisions + 1)
    assert len(np.unique(np.round(coordinates / spacing, 5), axis=0)) == len(coordinates)

    # the nodes of the element set come first; all of them, unless edge midpoints are off the lattice
    nBase = len(base["coordinates"])
    allBaseNodesKept = n % 2 == 0 or nBase == np.prod(divisions + 1)
    if allBaseNodesKept:
        assert np.array_equal(part["coordinates"][:nBase], base["coordinates"])
    else:
        nCorners = np.prod(divisions + 1)
        assert all((row == base["coordinates"]).all(axis=1).any() for row in part["coordinates"][:nCorners])

    # the sub-elements are the cells of that lattice, each one exactly once and none inverted
    quadraturePoints, extents = _cellsOfSubElements(part, subShape, dim, n)
    X = coordinates[connectivity]
    assert np.allclose(np.ptp(X, axis=1), extents)
    assert len(np.unique(np.round(X.mean(axis=1) / spacing, 5), axis=0)) == nQp * nElements
    if dim == 2:
        x, y = X[:, :, 0], X[:, :, 1]
        volumes = 0.5 * np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)
    else:
        volumes = 8 * np.linalg.det(np.einsum("in,enj->eij", hexa8DNdXi(0.0, 0.0, 0.0), X))
    assert np.allclose(volumes, np.prod(extents, axis=1))

    # each sub-element carries the stress at the Gauss point it contains
    stress = _readVariable(_lastFile("ensight/stress.var_*"), parts, 6)
    assert list(stress) == ["all_QP"]
    assert np.allclose(stress["all_QP"][subShape][:, :dim], E * amplitudes * quadraturePoints[:, following], rtol=1e-5)

    # a second result of the element set is written on the same part
    strain = _readVariable(_lastFile("ensight/strain.var_*"), parts, 6)
    assert list(strain) == ["all_QP"]
    assert np.allclose(strain["all_QP"][subShape][:, :dim], amplitudes * quadraturePoints[:, following], rtol=1e-5)

    # node results are written on the sub-element part as well, interpolated to the added nodes
    displacement = _readVariable(_lastFile("ensight/displacement.var_*"), parts, 3)
    assert set(displacement) == {"all", "all_QP"}
    if allBaseNodesKept:
        assert np.array_equal(displacement["all"], displacement["all_QP"][:nBase])
    expected = amplitudes * coordinates * coordinates[:, following]
    assert np.allclose(displacement["all_QP"][:, :dim], expected, rtol=1e-5, atol=1e-9)
    assert not np.any(displacement["all_QP"][:, dim:])


@pytest.mark.parametrize("elType, nQp", [("CPE8R", 4), ("CPE8", 9)])
def test_sub_element_of_each_quadrature_point_of_the_element(tmp_path, monkeypatch, elType, nQp):
    """Sub-element g of an element contains the element's quadrature point g."""

    model, _ = _run(tmp_path, monkeypatch, "edelweiss", elType, 2, "0:{:}".format(nQp))

    part = _readGeometry("ensight/geometry.geo_0000")["all_QP"]
    X = part["coordinates"][:, :2][part["elements"]["quad4"]].reshape(-1, nQp, 4, 2)
    for element, subElements in zip(model.elementSets["all"], X):
        quadraturePoints = element.getCoordinatesAtQuadraturePoints()
        assert np.all(subElements.min(axis=1) < quadraturePoints)
        assert np.all(quadraturePoints < subElements.max(axis=1))


@pytest.mark.parametrize(
    "elType, dim, quadraturePoints, message",
    [
        ("CPE4", 2, "0:2", "quadraturePoint=0:4"),
        ("CPE8", 2, "0:4", "quadraturePoint=0:9"),
        ("C3D8", 3, "0", "quadraturePoint=0:8"),
        ("C3D20", 3, "0:8", "quadraturePoint=0:27"),
    ],
)
def test_incomplete_quadrature_point_range_is_refused(tmp_path, monkeypatch, elType, dim, quadraturePoints, message):
    with pytest.raises(Exception, match=message):
        _run(tmp_path, monkeypatch, "edelweiss", elType, dim, quadraturePoints)


_UNIT_SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
_UNIT_CUBE = [(*x, 0.0) for x in _UNIT_SQUARE] + [(*x, 1.0) for x in _UNIT_SQUARE]


class _StubElement:
    """Just what the sub-element part needs of an element: by default a unit square, with given
    quadrature points."""

    def __init__(self, elNumber: int, ensightType: str, quadraturePoints: list, corners: list = _UNIT_SQUARE):
        self.elNumber = elNumber
        self.ensightType = ensightType
        self.visualizationNodes = [Node(8 * elNumber + i, np.array(x)) for i, x in enumerate(corners)]
        self._quadraturePoints = np.array(quadraturePoints)

    def getNumberOfQuadraturePoints(self) -> int:
        return len(self._quadraturePoints)

    def getCoordinatesAtQuadraturePoints(self) -> np.ndarray:
        return self._quadraturePoints


_GAUSS_2X2 = [(0.5 + 0.5 * a / np.sqrt(3), 0.5 + 0.5 * b / np.sqrt(3)) for a in (-1, 1) for b in (-1, 1)]


@pytest.mark.parametrize(
    "elements, message",
    [
        ([], "requires a non-empty element set"),
        # no quadrature points at all
        ([_StubElement(1, "quad4", np.empty((0, 2)))], "requires a Gauss rule"),
        # not a quadrilateral or hexahedron
        ([_StubElement(1, "tria3", _GAUSS_2X2)], "requires Quad4, Quad8, Hexa8 or Hexa20 elements"),
        # not as many quadrature points as a rule with n points per direction has
        ([_StubElement(1, "quad4", _GAUSS_2X2[:3])], "requires a Gauss rule"),
        # as many, but elsewhere
        ([_StubElement(1, "quad4", [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])], "requires a Gauss rule"),
        # as many, but with coordinates of another dimension than the nodes
        ([_StubElement(1, "quad4", [(*x, 0.0) for x in _GAUSS_2X2])], "quadrature points of another dimension"),
        # as many, but two of them at the same Gauss point
        ([_StubElement(1, "quad4", _GAUSS_2X2[:3] + _GAUSS_2X2[:1])], "requires a Gauss rule"),
        # two rules in one element set
        (
            [_StubElement(1, "quad4", _GAUSS_2X2), _StubElement(2, "quad4", [(0.5, 0.5)])],
            "requires the same number of quadrature points in all elements",
        ),
        # quadrilaterals and hexahedra in one element set
        (
            [
                _StubElement(1, "quad4", [(0.5, 0.5, 0.0)], _UNIT_CUBE[:4]),
                _StubElement(2, "hexa8", [(0.5, 0.5, 0.5)], _UNIT_CUBE),
            ],
            "requires an element set of quadrilaterals only or of hexahedra only",
        ),
    ],
)
def test_elements_without_a_sub_element_per_quadrature_point_are_refused(elements, message):
    basePart = createUnstructuredPartFromElementSet("set", elements, 1)
    with pytest.raises(Exception, match=message):
        createQuadraturePointPartFromElementSet("set", elements, basePart, 2)


def test_quadratic_neighbor_lends_its_edge_midpoint():
    """A Quad4 next to a Quad8 uses the Quad8's node at the midpoint of their common edge."""

    # the unit squares [0, 1] and [1, 2] x [0, 1]; the Quad8 has its midside nodes after its corners
    quad8 = [(1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.5, 0.0), (2.0, 0.5), (1.5, 1.0), (1.0, 0.5)]
    gauss = [(1 + x, y) for x, y in _GAUSS_2X2]
    left = _StubElement(1, "quad4", _GAUSS_2X2)
    right = _StubElement(2, "quad8", gauss, quad8)
    right.visualizationNodes[:4:3] = left.visualizationNodes[1:3]

    elements = [left, right]
    basePart = createUnstructuredPartFromElementSet("set", elements, 1)
    part, mapping = createQuadraturePointPartFromElementSet("set", elements, basePart, 2)

    # the lattice of half the element size, 5 x 3 points, holds every node once
    assert len(part.nodes) == 15
    assert len(np.unique(part.nodeCoordinateArray, axis=0)) == 15
    midpoint = right.visualizationNodes[7]
    assert midpoint in part.nodes
    baseNodes = list(basePart.nodes)
    assert np.array_equal(
        mapping.toarray()[part.nodes.index(midpoint)], np.eye(len(baseNodes))[baseNodes.index(midpoint)]
    )


# Ensight shape -> natural coordinates of the nodes, shape functions
_SHAPES = {
    "quad4": (quad4NodeXi, quad4N),
    "quad8": (quad8NodeXi, quad8N),
    "hexa8": (hexa8NodeXi, hexa8N),
    "hexa20": (hexa20NodeXi, hexa20N),
}


def _rotations(dim: int) -> list[np.ndarray]:
    """The rotations of the reference square or cube onto itself: 4 in 2D, 24 in 3D."""

    rotations = []
    for permutation in itertools.permutations(range(dim)):
        for signs in itertools.product((-1, 1), repeat=dim):
            R = np.zeros((dim, dim))
            R[range(dim), permutation] = signs
            if np.linalg.det(R) > 0:
                rotations.append(R)
    return rotations


def _warp(x: np.ndarray) -> np.ndarray:
    """A smooth map of the straight mesh, which curves the edges of the quadratic elements."""
    return x + 0.1 * np.sin(1.7 * x[..., ::-1] + 0.3)


def _neighbors(shapes: tuple[str, str], rotation: np.ndarray, n: int) -> tuple[list, list]:
    """Two elements in [0, 1] and [1, 2] x [0, 1] (x [0, 1]), the second one with its nodes numbered in a rotated
    orientation, both with the points of the Gauss rule with n points per direction in random order. Also returns the
    natural coordinates of the quadrature points of each element. Two elements of the same shape are warped; a linear
    element only matches a quadratic one on straight edges."""

    dim = rotation.shape[0]
    warp = _warp if shapes[0] == shapes[1] else (lambda x: x)
    rng = np.random.default_rng(0)
    gaussPoints = np.array(list(itertools.product(np.polynomial.legendre.leggauss(n)[0], repeat=dim)))
    nodes, elements, quadraturePointXi = {}, [], []
    for elNumber, (shape, R) in enumerate(zip(shapes, (np.eye(dim), rotation)), start=1):
        nodeXi, N = _SHAPES[shape]
        center = np.array([elNumber - 0.5] + (dim - 1) * [0.5])
        elementNodes = []
        for x in center + 0.5 * nodeXi @ R.T:
            key = tuple(np.round(2 * x).astype(int))
            if key not in nodes:
                nodes[key] = Node(len(nodes) + 1, warp(x))
            elementNodes.append(nodes[key])

        xi = gaussPoints[rng.permutation(len(gaussPoints))]
        X = np.array([node.coordinates for node in elementNodes])
        element = _StubElement(elNumber, shape, np.asarray(N(*xi.T)).T @ X)
        element.visualizationNodes = elementNodes
        elements.append(element)
        quadraturePointXi.append(xi)
    return elements, quadraturePointXi


def _assertSubElementOfEachQuadraturePoint(elements: list, quadraturePointXi: list, n: int):
    """Sub-element g of each element is the cell of the lattice of the Gauss weights around its quadrature point g,
    with its corners in the element's corner order; no node is held twice."""

    dim = quadraturePointXi[0].shape[1]
    basePart = createUnstructuredPartFromElementSet("set", elements, 1)
    part, mapping = createQuadraturePointPartFromElementSet("set", elements, basePart, 2)
    X = np.reshape(part.nodeCoordinateArray, (len(part.nodes), dim))

    # the lattice points of both elements, those on the common face (edge) once
    assert len(X) == len(np.unique(np.round(X, 9), axis=0)) == 2 * (n + 1) ** dim - (n + 1) ** (dim - 1)
    # the added nodes are interpolated like the per-node results
    assert np.allclose(mapping @ np.reshape(basePart.nodeCoordinateArray, (-1, dim)), X)

    breakpoints = np.concatenate([[-1.0], -1.0 + np.cumsum(np.polynomial.legendre.leggauss(n)[1])])
    ((subShape, subElements),) = part.elementTree.items()
    subElements = np.reshape(list(subElements.values()), (len(elements), n**dim, 2**dim))
    for element, xi, nodesOfSubElements in zip(elements, quadraturePointXi, subElements):
        nodeXi, N = _SHAPES[element.ensightType]
        elementX = np.array([node.coordinates for node in element.visualizationNodes])
        cornerOffsets = (nodeXi[: 2**dim] + 1) // 2
        for g, nodesOfSubElement in enumerate(nodesOfSubElements):
            cell = np.searchsorted(breakpoints, xi[g]) - 1
            cornerXi = breakpoints[cell + cornerOffsets]
            assert np.allclose(X[nodesOfSubElement], np.asarray(N(*cornerXi.T)).T @ elementX)

    # and none is inverted
    cornersOfSubElements = X[subElements.reshape(-1, 2**dim)]
    if dim == 2:
        x, y = cornersOfSubElements[..., 0], cornersOfSubElements[..., 1]
        assert np.all(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1) > 0)
    else:
        assert np.all(np.linalg.det(np.einsum("in,enj->eij", hexa8DNdXi(0.0, 0.0, 0.0), cornersOfSubElements)) > 0)


@pytest.mark.parametrize("rotation", range(24))
@pytest.mark.parametrize("shapes, n", [(("hexa20", "hexa20"), 3), (("hexa20", "hexa20"), 2), (("hexa8", "hexa20"), 2)])
def test_neighbor_in_any_orientation(shapes, n, rotation):
    """The common face of two hexahedra holds each lattice point once, whatever the orientation of the second."""

    _assertSubElementOfEachQuadraturePoint(*_neighbors(shapes, _rotations(3)[rotation], n), n)


@pytest.mark.parametrize("rotation", range(4))
@pytest.mark.parametrize("shapes, n", [(("quad8", "quad8"), 3), (("quad8", "quad8"), 2), (("quad4", "quad8"), 2)])
def test_warped_quadrilateral_neighbor_in_any_orientation(shapes, n, rotation):
    """The common edge of two curved quadrilaterals holds each lattice point once, whatever the orientation of the
    second."""

    _assertSubElementOfEachQuadraturePoint(*_neighbors(shapes, _rotations(2)[rotation], n), n)


def test_single_quadrature_point():
    """An element with one quadrature point is its own sub-element."""

    element = _StubElement(1, "quad4", [(0.5, 0.5)])
    basePart = createUnstructuredPartFromElementSet("set", [element], 1)
    part, mapping = createQuadraturePointPartFromElementSet("set", [element], basePart, 2)

    assert part.nodes == element.visualizationNodes
    assert [list(nodes) for nodes in part.elementTree["quad4"].values()] == [[0, 1, 2, 3]]
    assert np.array_equal(mapping.toarray(), np.eye(4))


def test_function_of_the_result_per_quadrature_point(tmp_path, monkeypatch):
    """An f(x) of the field output which keeps one entry per quadrature point: a stress component."""

    _run(tmp_path, monkeypatch, "edelweiss", "C3D8", 3, function="x[:, :, 1]")

    parts = _readGeometry("ensight/geometry.geo_0000")
    quadraturePoints, _ = _cellsOfSubElements(parts["all_QP"], "hexa8", 3, 2)

    stress = _readVariable(_lastFile("ensight/stress.var_*"), parts, 1)["all_QP"]["hexa8"]
    assert np.allclose(stress[:, 0], E * AMPLITUDES[1] * quadraturePoints[:, 2], rtol=1e-5)


def test_vector_result_in_2d_gets_a_third_component(tmp_path, monkeypatch):
    """Ensight takes vectors with 3 components: two components per quadrature point in 2D get a zero."""

    _run(tmp_path, monkeypatch, "edelweiss", "CPE4", 2, function="x[:, :, :2]")

    parts = _readGeometry("ensight/geometry.geo_0000")
    quadraturePoints, _ = _cellsOfSubElements(parts["all_QP"], "quad4", 2, 2)

    stress = _readVariable(_lastFile("ensight/stress.var_*"), parts, 3)["all_QP"]["quad4"]
    assert np.allclose(stress[:, :2], E * np.array(AMPLITUDES[:2]) * quadraturePoints[:, ::-1], rtol=1e-5)
    assert not np.any(stress[:, 2])


def test_node_results_of_a_node_set_stay_off_the_sub_element_part(tmp_path, monkeypatch):
    """Only node results of the element set itself are written on its sub-element part."""

    _run(
        tmp_path,
        monkeypatch,
        "edelweiss",
        "CPE8R",
        2,
        fieldOutputs=">>perNode, name=displacementLeft, nSet=gen_left, field=displacement, result=U",
        ensight=ENSIGHT + "\n>>perNode, fieldOutput=displacementLeft",
    )

    parts = _readGeometry("ensight/geometry.geo_0000")
    assert set(_readVariable(_lastFile("ensight/displacement.var_*"), parts, 3)) == {"all", "all_QP"}
    (partOfNodeSet,) = _readVariable(_lastFile("ensight/displacementLeft.var_*"), parts, 3)
    assert partOfNodeSet not in ("all", "all_QP")


@pytest.mark.parametrize(
    "ensight, message",
    [
        (">>perQuadraturePoint, fieldOutput=stress\n>>perQuadraturePoint, fieldOutput=stress", "more than once"),
        (">>perElement, fieldOutput=stress\n>>perQuadraturePoint, fieldOutput=stress", "has 6 component"),
        (">>perQuadraturePoint, fieldOutput=displacement", "requires an element field output"),
    ],
)
def test_unsuitable_definition_is_refused(tmp_path, monkeypatch, ensight, message):
    with pytest.raises(Exception, match=message):
        _run(tmp_path, monkeypatch, "edelweiss", "CPE4", 2, ensight=ensight)


def test_programmatic_quadrature_point_output(tmp_path, monkeypatch):
    """A job created on an output manager set up in code, named after the field output by default."""

    model, fieldOutputController = _run(tmp_path, monkeypatch, "edelweiss", "C3D8", 3)
    stress = fieldOutputController.fieldOutputs["stress"]

    configuration = EnsightSchema(configurations=(EnsightConfigurationSchema(overwrite=True),))
    manager = OutputManager(
        "programmatic", model, fieldOutputController, Journal(verbose=False), None, configuration=configuration
    )
    manager.createPerQuadraturePointOutput(stress)
    with pytest.raises(Exception, match="more than once"):
        manager.createPerQuadraturePointOutput(stress)

    manager.initializeJob()
    manager.writeOutput(model)

    written = _readVariable("programmatic/stress.var_0000", _readGeometry("programmatic/geometry.geo_0000"), 6)
    reference = _readVariable(_lastFile("ensight/stress.var_*"), _readGeometry("ensight/geometry.geo_0000"), 6)
    assert np.array_equal(written["all_QP"]["hexa8"], reference["all_QP"]["hexa8"])


@pytest.mark.parametrize(
    "elType, dim, function",
    [
        # reduced over the quadrature points
        ("C3D8", 3, "np.mean(x, axis=1)"),
        ("CPE4", 2, "np.max(x, axis=1)"),
        # the same number of values in another layout
        ("C3D8", 3, "np.swapaxes(x, 1, 2)"),
        ("CPE4", 2, "x.reshape(len(x), -1)"),
    ],
)
def test_result_not_laid_out_per_quadrature_point_is_refused(tmp_path, monkeypatch, elType, dim, function):
    with pytest.raises(Exception, match="does not start with .* elements and .* quadrature points"):
        _run(tmp_path, monkeypatch, "edelweiss", elType, dim, function=function)


AMR_DECK = """
*material, name=LINEARELASTIC, id=mat
1000.0, 0.0

*section, name=section1, material=mat, type=solid
gen_all

*modelGenerator, generator=boxGen, name=gen
nX=2, nY=1, nZ=1, lX=2, lY=1, lZ=1, elType=C3D20R

*modelModifier, type=hAdaptivity, name=amr
>>marker, type=nodeSet, nSet=gen_right, initialOnly=True
maxLevel=1

*job, name=job, domain=3d
*solver, solver=NIST, name=theSolver

*fieldOutput
>>perNode, name=displacement, elSet=gen_all, field=displacement, result=U
>>perElement, name=stress, elSet=gen_all, result=stress, quadraturePoint=0:8

*output, type=ensight, name=ensight
>>perNode, fieldOutput=displacement
>>perQuadraturePoint, fieldOutput=stress
>>configuration, overwrite=yes

*step, solver=theSolver
maxInc=1.0, minInc=1.0, maxNumInc=1, maxIter=25, stepLength=1
>>dirichlet, name=fix, nSet=gen_left, field=displacement, 1=0.0, 2=0.0, 3=0.0
>>dirichlet, name=move, nSet=gen_right, field=displacement, 1=0.1, 2=0.05
"""


def test_sub_elements_follow_a_mesh_refinement(tmp_path, monkeypatch):
    """The sub-element part is rebuilt for a mesh refined after the output manager was set up."""

    pytest.importorskip("edelweissfe.elements.marmotelement.element")
    pytest.importorskip("edelweissfe.materials.marmot.marmothypoelastic")

    monkeypatch.chdir(tmp_path)
    (tmp_path / "test.inp").write_text(AMR_DECK)
    model, fieldOutputController = finiteElementSimulation(
        parseInputFile("test.inp"), verbose=False, suppressPlots=True
    )

    # one of the two elements is refined into 8
    elements = list(model.elementSets["gen_all"])
    assert len(elements) == 9

    parts = _readGeometry("ensight/geometry.geo_0000")
    part = parts["gen_all_QP"]
    X = part["coordinates"][part["elements"]["hexa8"]].reshape(9, 8, 8, 3)
    for element, subElements in zip(elements, X):
        quadraturePoints = np.asarray(element.getCoordinatesAtQuadraturePoints())
        assert np.all(subElements.min(axis=1) < quadraturePoints)
        assert np.all(quadraturePoints < subElements.max(axis=1))

    stress = _readVariable(_lastFile("ensight/stress.var_*"), parts, 6)["gen_all_QP"]["hexa8"]
    expected = np.reshape(fieldOutputController.fieldOutputs["stress"].getLastResult(), (9 * 8, 6))
    assert np.any(expected)
    assert np.allclose(stress, expected, rtol=1e-5, atol=1e-5 * np.abs(expected).max())

    displacement = _readVariable(_lastFile("ensight/displacement.var_*"), parts, 3)
    nBase = len(parts["gen_all"]["coordinates"])
    assert np.array_equal(displacement["gen_all"], displacement["gen_all_QP"][:nBase])
    assert len(displacement["gen_all_QP"]) == len(part["coordinates"]) > nBase
