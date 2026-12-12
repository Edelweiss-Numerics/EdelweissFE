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
Writes the integration segments of mortar contacts (``*constraint, type=mortarcontact``) for
ParaView: the clip polygons of the segmentation in 3D, the overlaps of slave and master elements in
2D, with the contact results on them, after every increment.

.. code-block:: edelweiss

    *output, type=mortarsegments, name=mortar

writes, in the directory ``mortar``,

``segments.pvd``
    The segments of all mortar contacts, one cell each, placed on the non-mortar surface. Cell data:
    ``pair`` (the index of the contact, see ``pairs.txt``), ``slaveElement``, ``masterElement`` and
    ``size`` (the clip polygon's area in the auxiliary plane in 3D, the segment's length in 2D). Point
    data, interpolated from the non-mortar nodes with the shape functions of the slave facet:
    ``pressure``, ``gap``, ``active``, ``slipState``, ``kappa``, ``tangentialTraction`` (see
    :meth:`~edelweissfe.constraints.mortarcontact.Constraint.getVisualizationData`).
``nodes.pvd``
    The non-mortar nodes as points, with the nodal values and the nodal normal.
``pairs.txt``
    The index and name of every contact written.

With ``integration=true`` also

``triangles.pvd``
    The triangles each clip polygon is integrated on (3D, the fan triangulation of
    :mod:`~edelweissfe.utils.mortarcoupling`), with ``segment`` (the cell of ``segments.pvd`` they
    belong to), ``slaveElement``, ``masterElement``, ``area`` and the interpolated nodal results.
``gausspoints.pvd``
    The Gauss points of the coupling (seven per triangle in 3D, those of each segment in 2D), on the
    slave surface: ``segment``, ``triangle`` (-1 in 2D), the ``slaveElement`` and ``masterElement`` the
    point is attributed to and ``reattributed`` (1 where these differ from its segment's), its
    integration ``weight``, ``gaussPointGap`` and ``gaussPointNormal``, and the interpolated nodal
    results.

Each ``.pvd`` is a time series of ``.vtu`` files at the job's times, so that ParaView plays it in
step with an Ensight export of the same job. The segments change with every geometry build and are
placed at the configuration the geometry was built at: in ParaView they must **not** be displaced
by ``Warp By Vector``, unlike the undeformed Ensight geometry.

Options, one per line below ``*output``: ``constraints`` (comma-separated names; default: every
mortar contact), ``minDTForOutput``, ``integration`` (default false), for example

.. code-block:: edelweiss

    *output, type=mortarsegments, name=mortar
    integration=true
"""

import os
from dataclasses import dataclass

import numpy as np

from edelweissfe.journal.journal import Journal
from edelweissfe.models.femodel import FEModel
from edelweissfe.outputmanagers.base.outputmanagerbase import OutputManagerBase
from edelweissfe.utils.fieldoutput import FieldOutputController
from edelweissfe.utils.plotter import Plotter
from edelweissfe.utils.schema import schemaField

#: VTK cell types.
VTK_VERTEX, VTK_POLY_LINE, VTK_TRIANGLE, VTK_POLYGON = 1, 4, 5, 7


@dataclass(frozen=True)
class MortarSegmentsSchema:
    """The options this output manager accepts, owned by this module and never mutated from
    outside it.
    """

    constraints: str | None = schemaField(
        description="Comma-separated names of the mortar contacts to write; all of them if not given.",
        dtype=str,
        default=None,
    )
    minDTForOutput: float = schemaField(description="The minimum time between two outputs.", dtype=float, default=0.0)
    integration: bool = schemaField(
        description="Also write the integration triangles of the clip polygons and the Gauss points "
        "(triangles.pvd, gausspoints.pvd); about seven to fourteen times the data of the segments.",
        dtype=bool,
        default=False,
    )


def _formatArray(values: np.ndarray, isInteger: bool) -> str:
    flat = np.asarray(values).ravel()
    if isInteger:
        return " ".join(str(int(v)) for v in flat)
    return " ".join(f"{v:.9g}" for v in flat)


def _dataArray(name: str, values: np.ndarray) -> str:
    values = np.asarray(values)
    isInteger = np.issubdtype(values.dtype, np.integer)
    vtkType = "Int64" if isInteger else "Float64"
    components = 1 if values.ndim == 1 else values.shape[1]
    return (
        f'<DataArray type="{vtkType}" Name="{name}" NumberOfComponents="{components}" format="ascii">\n'
        f"{_formatArray(values, isInteger)}\n</DataArray>\n"
    )


def writeUnstructuredGrid(
    fileName: str,
    points: np.ndarray,
    connectivity: list[np.ndarray],
    cellTypes: list[int],
    pointData: dict[str, np.ndarray],
    cellData: dict[str, np.ndarray],
):
    """Write a VTK XML unstructured grid (``.vtu``, ASCII).

    Parameters
    ----------
    fileName
        The file to write.
    points
        ``(nPoints, 3)`` the coordinates.
    connectivity
        Per cell, the indices of its points.
    cellTypes
        Per cell, its VTK cell type.
    pointData, cellData
        Name -> ``(nPoints, ...)`` / ``(nCells, ...)`` arrays.
    """

    offsets = np.cumsum([len(c) for c in connectivity], dtype=np.int64)
    flat = np.concatenate(connectivity).astype(np.int64) if connectivity else np.zeros(0, dtype=np.int64)
    with open(fileName, "w") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n')
        f.write("<UnstructuredGrid>\n")
        f.write(f'<Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(connectivity)}">\n')
        f.write("<PointData>\n")
        for name, values in pointData.items():
            f.write(_dataArray(name, values))
        f.write("</PointData>\n<CellData>\n")
        for name, values in cellData.items():
            f.write(_dataArray(name, values))
        f.write("</CellData>\n<Points>\n")
        f.write(_dataArray("Points", np.asarray(points, dtype=float).reshape(-1, 3)))
        f.write("</Points>\n<Cells>\n")
        f.write(_dataArray("connectivity", flat))
        f.write(_dataArray("offsets", offsets))
        f.write(
            '<DataArray type="UInt8" Name="types" format="ascii">\n'
            + " ".join(str(t) for t in cellTypes)
            + "\n</DataArray>\n"
        )
        f.write("</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")


def writeCollection(fileName: str, frames: list[tuple[float, str]]):
    """Write a ParaView collection (``.pvd``) of ``(time, file)`` frames."""

    with open(fileName, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n')
        for time, frame in frames:
            f.write(f'<DataSet timestep="{time:.12g}" part="0" file="{frame}"/>\n')
        f.write("</Collection>\n</VTKFile>\n")


def _to3D(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if x.shape[1] == 3:
        return x
    return np.hstack([x, np.zeros((x.shape[0], 3 - x.shape[1]))])


class OutputManager(OutputManagerBase):
    """Writes the mortar integration segments and the non-mortar nodes as VTK time series."""

    identification = "MortarSegments"

    #: Option schema for this output manager, per OptionSchemaProvider.
    schema = MortarSegmentsSchema

    #: The time of the last output and the times of all frames written, so that a resumed job extends
    #: the series.
    checkpointedState = {"timeAtLastOutput": float, "frameTimes": list}

    def __init__(
        self,
        name: str,
        model: FEModel,
        fieldOutputController: FieldOutputController,
        journal: Journal,
        plotter: Plotter,
        *,
        configuration: MortarSegmentsSchema = MortarSegmentsSchema(),
    ):
        """Constructible standalone, with no parser involvement. Options arrive as an
        already-validated, already-typed schema instance.

        Parameters
        ----------
        name
            The name of this output manager, also the directory it writes to.
        model
            The model tree.
        fieldOutputController
            The field output controller instance.
        journal
            The journal instance for logging.
        plotter
            The plotter instance.
        configuration
            The options this output manager accepts; defaults to all-defaults.
        """
        self.name = name
        self.model = model
        self.journal = journal
        self.directory = name
        self.minDTForOutput = configuration.minDTForOutput
        self.integration = configuration.integration
        self.timeAtLastOutput = -1e16
        self.frameTimes = []

        if configuration.constraints is None:
            names = [n for n, c in model.constraints.items() if hasattr(c, "getVisualizationData")]
        else:
            names = [n.strip() for n in configuration.constraints.split(",") if n.strip()]
            for n in names:
                if n not in model.constraints or not hasattr(model.constraints[n], "getVisualizationData"):
                    raise ValueError(f"{self.identification} '{name}': '{n}' is not a mortar contact")
        if not names:
            raise ValueError(f"{self.identification} '{name}': the model has no mortar contact")
        self.constraintNames = names
        # Before the first geometry build, so that it keeps its segments.
        for n in names:
            model.constraints[n].recordSegments = True
            model.constraints[n].recordIntegration = self.integration

    def initializeJob(self):
        os.makedirs(self.directory, exist_ok=True)
        with open(os.path.join(self.directory, "pairs.txt"), "w") as f:
            for i, n in enumerate(self.constraintNames):
                f.write(f"{i} {n}\n")

    def initializeStep(self, step):
        pass

    def finalizeIncrement(self, **kwargs):
        timeSinceLastOutput = self.model.time - self.timeAtLastOutput
        if timeSinceLastOutput <= 0.0 or self.minDTForOutput - timeSinceLastOutput > 1e-16:
            return
        self.writeOutput()

    def finalizeFailedIncrement(self, **kwargs):
        pass

    def finalizeStep(self):
        pass

    def finalizeJob(self):
        pass

    def writeOutput(self):
        """Write one frame of every series at the current time and extend the collections."""

        self.timeAtLastOutput = self.model.time
        frame = len(self.frameTimes)

        segments, triangles = _Cells(), _Cells()
        nodes, gaussPoints = _Points(), _Points()
        segmentOffset = triangleOffset = 0
        for pair, n in enumerate(self.constraintNames):
            data = self.model.constraints[n].getVisualizationData()
            if data is None:
                continue
            for k, segment in enumerate(data["segments"]):
                segments.add(
                    segment.x,
                    VTK_POLYGON if segment.xi.shape[1] == 2 else VTK_POLY_LINE,
                    {name: values[k] for name, values in data["segmentPointData"].items()},
                    {
                        "pair": pair,
                        "slaveElement": segment.slave,
                        "masterElement": segment.master,
                        "size": segment.size,
                    },
                )
            nodes.add(
                data["nodeCoordinates"],
                {
                    "pair": np.full(len(data["nodeLabels"]), pair),
                    "nodeLabel": data["nodeLabels"],
                    **data["nodePointData"],
                },
            )
            if self.integration and "gaussPoints" in data:
                for k, cell in enumerate(data["integrationCells"]):
                    triangles.add(
                        cell.x,
                        VTK_TRIANGLE,
                        {name: values[k] for name, values in data["integrationCellPointData"].items()},
                        {
                            "pair": pair,
                            "segment": segmentOffset + cell.segment,
                            "slaveElement": cell.slave,
                            "masterElement": cell.master,
                            "area": cell.area,
                        },
                    )
                points = data["gaussPoints"]
                if points:
                    gaussPoints.add(
                        np.array([gp.x for gp in points]),
                        {
                            "pair": np.full(len(points), pair),
                            "segment": np.array([segmentOffset + gp.segment for gp in points]),
                            "triangle": np.array([triangleOffset + gp.cell if gp.cell >= 0 else -1 for gp in points]),
                            "slaveElement": np.array([gp.slave for gp in points]),
                            "masterElement": np.array([gp.master for gp in points]),
                            "reattributed": np.array(
                                [
                                    int(
                                        gp.slave != data["segments"][gp.segment].slave
                                        or gp.master != data["segments"][gp.segment].master
                                    )
                                    for gp in points
                                ]
                            ),
                            "weight": np.array([gp.weight for gp in points]),
                            "gaussPointGap": np.array([gp.gap for gp in points]),
                            "gaussPointNormal": np.array([gp.normal for gp in points]),
                            **data["gaussPointData"],
                        },
                    )
                triangleOffset += len(data["integrationCells"])
            segmentOffset += len(data["segments"])

        series = {"segments": segments, "nodes": nodes}
        if self.integration:
            series.update({"triangles": triangles, "gausspoints": gaussPoints})
        self.frameTimes.append(float(self.model.time))
        for prefix, content in series.items():
            content.write(os.path.join(self.directory, f"{prefix}_{frame:04d}.vtu"))
            writeCollection(
                os.path.join(self.directory, f"{prefix}.pvd"),
                [(t, f"{prefix}_{i:04d}.vtu") for i, t in enumerate(self.frameTimes)],
            )


def _vectors3D(values: np.ndarray) -> np.ndarray:
    """2D vectors as 3D, so that ParaView shows them as vectors."""
    values = np.asarray(values)
    return _to3D(values) if values.ndim == 2 and values.shape[1] == 2 else values


class _Cells:
    """The cells of one frame, each with its own points (one per vertex), point and cell data."""

    def __init__(self):
        self.points, self.connectivity, self.types = [], [], []
        self.pointData, self.cellData = {}, {}
        self.nPoints = 0

    def add(self, x, cellType, pointData, cellData):
        x = _to3D(x)
        self.points.append(x)
        self.connectivity.append(np.arange(self.nPoints, self.nPoints + len(x)))
        self.types.append(cellType)
        self.nPoints += len(x)
        for name, values in pointData.items():
            self.pointData.setdefault(name, []).append(np.asarray(values))
        for name, value in cellData.items():
            self.cellData.setdefault(name, []).append(value)

    def write(self, fileName):
        writeUnstructuredGrid(
            fileName,
            np.concatenate(self.points) if self.points else np.zeros((0, 3)),
            self.connectivity,
            self.types,
            {name: _vectors3D(np.concatenate(v, axis=0)) for name, v in self.pointData.items()},
            {
                name: np.asarray(v, dtype=np.int64 if isinstance(v[0], (int, np.integer)) else float)
                for name, v in self.cellData.items()
            },
        )


class _Points:
    """Points of one frame as vertex cells, with point data."""

    def __init__(self):
        self.points, self.pointData = [], {}

    def add(self, x, pointData):
        self.points.append(_to3D(x))
        for name, values in pointData.items():
            self.pointData.setdefault(name, []).append(np.asarray(values))

    def write(self, fileName):
        points = np.concatenate(self.points) if self.points else np.zeros((0, 3))
        writeUnstructuredGrid(
            fileName,
            points,
            [np.array([i]) for i in range(len(points))],
            [VTK_VERTEX] * len(points),
            {name: _vectors3D(np.concatenate(v, axis=0)) for name, v in self.pointData.items()},
            {},
        )
