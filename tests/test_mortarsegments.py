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
"""The integration segments a mortar contact keeps for output, and the ``mortarsegments`` output
manager that writes them: the segments cover exactly the integrated part of the non-mortar surface
(their sizes sum to the trace of D), recording them changes nothing in the coupling, and the files
are VTK files ParaView reads."""

import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from test_mortarcontact import _frozenTimeStep, _LinePair, _TwoBlockModel

from edelweissfe.constraints.mortarcontact import Constraint as MortarContact
from edelweissfe.journal.journal import Journal
from edelweissfe.outputmanagers.mortarsegments import (
    MortarSegmentsSchema,
    OutputManager,
)


def _assembled(constraint):
    nDof = constraint.nDof
    constraint.computeKernels(np.zeros(nDof), np.zeros(nDof), np.zeros(nDof), np.zeros((nDof, nDof)), _frozenTimeStep())
    return constraint


def _blocks(shift, record, **options):
    model = _TwoBlockModel.build(masterShift=shift)
    constraint = _TwoBlockModel.constraint(model, **options)
    constraint.recordSegments = record
    return model, _assembled(constraint)


@pytest.mark.parametrize("shift", [0.0, 0.3])
def test_the_segments_cover_the_integrated_area_in_3d(shift):
    """The clip polygons of a unit face against a face shifted by ``shift`` cover ``1 - shift``, the
    trace of D, and lie on the non-mortar face (y = 1) within the overlap."""

    _, constraint = _blocks(shift, True)
    data = constraint.getVisualizationData()
    segments = data["segments"]
    assert segments, "no segment recorded"
    assert sum(s.size for s in segments) == pytest.approx(float(constraint.currentD.diagonal().sum()), rel=1e-12)
    assert sum(s.size for s in segments) == pytest.approx(1.0 - shift, rel=1e-12)
    for s in segments:
        assert s.x.shape[1] == 3 and len(s.x) >= 3
        np.testing.assert_allclose(s.x[:, 1], 1.0, atol=1e-12)
        assert np.all(s.x[:, 0] >= shift - 1e-12) and np.all(s.x[:, 0] <= 1.0 + 1e-12)
        assert np.all(s.x[:, 2] >= -1e-12) and np.all(s.x[:, 2] <= 1.0 + 1e-12)
    for name, values in data["segmentPointData"].items():
        assert len(values) == len(segments), name


def test_recording_the_segments_leaves_the_coupling_unchanged():
    _, plain = _blocks(0.3, False)
    _, recorded = _blocks(0.3, True)
    assert plain.getVisualizationData() is None
    for attribute in ("currentD", "currentC"):
        np.testing.assert_array_equal(getattr(plain, attribute).toarray(), getattr(recorded, attribute).toarray())
    np.testing.assert_array_equal(plain.currentNodalScale, recorded.currentNodalScale)


@pytest.mark.parametrize("elType", ["CONLINE2", "CONLINE3"])
def test_the_segments_cover_the_integrated_length_in_2d(elType):
    """Three non-mortar against two mortar elements, the mortar line shifted by 0.25: the segments are
    the overlaps of element pairs and cover the shifted length 0.75."""

    model = _LinePair.build(elType, 3, 2, shift=0.25)
    constraint = MortarContact(
        "contact",
        model,
        Journal(verbose=False),
        nonMortarSurface="nonMortar_facets",
        mortarSurface="mortar_facets",
        cn=1000.0,
    )
    constraint.recordSegments = True
    _assembled(constraint)
    segments = constraint.getVisualizationData()["segments"]
    assert len(segments) == 4
    assert sum(s.size for s in segments) == pytest.approx(0.75, rel=1e-12)
    for s in segments:
        np.testing.assert_allclose(s.x[:, 1], 0.0, atol=1e-12)


def test_the_output_manager_writes_a_time_series_paraview_reads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = _TwoBlockModel.build(masterShift=0.3)
    constraint = _TwoBlockModel.constraint(model)
    model.constraints["contact"] = constraint
    manager = OutputManager("mortar", model, None, Journal(verbose=False), None, configuration=MortarSegmentsSchema())
    assert constraint.recordSegments
    manager.initializeJob()
    _assembled(constraint)
    nSegments = len(constraint.getVisualizationData()["segments"])
    for time in (0.5, 1.0):
        model.time = time
        manager.finalizeIncrement()
    manager.finalizeIncrement()  # no time has passed: no frame

    frames = ET.parse(os.path.join("mortar", "segments.pvd")).getroot().find("Collection")
    assert [float(d.get("timestep")) for d in frames] == [0.5, 1.0]
    assert open(os.path.join("mortar", "pairs.txt")).read() == "0 contact\n"

    vtk = pytest.importorskip("vtk")
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(os.path.join("mortar", "segments_0001.vtu"))
    reader.Update()
    grid = reader.GetOutput()
    assert grid.GetNumberOfCells() == nSegments
    assert grid.GetCellType(0) == 7
    assert grid.GetPointData().GetArray("pressure") is not None
    assert grid.GetCellData().GetArray("size").GetNumberOfTuples() == nSegments

    reader.SetFileName(os.path.join("mortar", "nodes_0001.vtu"))
    reader.Update()
    assert reader.GetOutput().GetNumberOfPoints() == constraint.nNonMortarNodes


def _withIntegration(shift=0.3, gap=0.0, **options):
    model = _TwoBlockModel.build(masterShift=shift, gap=gap)
    constraint = _TwoBlockModel.constraint(model, **options)
    constraint.recordIntegration = True
    return model, _assembled(constraint)


def test_the_triangles_and_gauss_points_carry_the_whole_integration_in_3d():
    """Each clip polygon is split into n - 2 triangles of the same total area, each triangle carries
    seven Gauss points, and the weights of all points sum to the trace of D, the integrated area."""

    _, constraint = _withIntegration(0.3)
    data = constraint.getVisualizationData()
    segments, cells, points = data["segments"], data["integrationCells"], data["gaussPoints"]
    for k, segment in enumerate(segments):
        own = [c for c in cells if c.segment == k]
        assert len(own) == len(segment.x) - 2
        assert sum(c.area for c in own) == pytest.approx(segment.size, rel=1e-12)
    assert len(points) == 7 * len(cells)
    assert sum(gp.weight for gp in points) == pytest.approx(float(constraint.currentD.diagonal().sum()), rel=1e-12)
    for name, values in data["gaussPointData"].items():
        assert len(values) == len(points), name


def test_the_gauss_point_gap_is_the_distance_to_the_mortar_surface():
    """The blocks 0.05 apart: every Gauss point sees the gap 0.05 along the upward non-mortar normal."""

    _, constraint = _withIntegration(0.3, gap=0.05)
    points = constraint.getVisualizationData()["gaussPoints"]
    np.testing.assert_allclose([gp.gap for gp in points], 0.05, rtol=1e-10)
    np.testing.assert_allclose([gp.normal for gp in points], [[0.0, 1.0, 0.0]] * len(points), atol=1e-12)


def test_recording_the_integration_leaves_the_coupling_unchanged():
    _, plain = _blocks(0.3, False)
    _, recorded = _withIntegration(0.3)
    for attribute in ("currentD", "currentC"):
        np.testing.assert_array_equal(getattr(plain, attribute).toarray(), getattr(recorded, attribute).toarray())
    np.testing.assert_array_equal(plain.currentNodalScale, recorded.currentNodalScale)


@pytest.mark.parametrize("elType", ["CONLINE2", "CONLINE3"])
def test_the_gauss_point_weights_sum_to_the_integrated_length_in_2d(elType):
    model = _LinePair.build(elType, 3, 2, shift=0.25)
    constraint = MortarContact(
        "contact",
        model,
        Journal(verbose=False),
        nonMortarSurface="nonMortar_facets",
        mortarSurface="mortar_facets",
        cn=1000.0,
    )
    constraint.recordIntegration = True
    _assembled(constraint)
    data = constraint.getVisualizationData()
    assert data["integrationCells"] == []
    assert sum(gp.weight for gp in data["gaussPoints"]) == pytest.approx(0.75, rel=1e-12)
    assert all(gp.cell == -1 for gp in data["gaussPoints"])


def test_the_output_manager_writes_triangles_and_gauss_points_on_request(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = _TwoBlockModel.build(masterShift=0.3)
    constraint = _TwoBlockModel.constraint(model)
    model.constraints["contact"] = constraint
    manager = OutputManager(
        "mortar", model, None, Journal(verbose=False), None, configuration=MortarSegmentsSchema(integration=True)
    )
    assert constraint.recordIntegration
    manager.initializeJob()
    _assembled(constraint)
    data = constraint.getVisualizationData()
    model.time = 1.0
    manager.finalizeIncrement()
    for prefix in ("segments", "nodes", "triangles", "gausspoints"):
        assert os.path.exists(os.path.join("mortar", f"{prefix}.pvd")), prefix

    vtk = pytest.importorskip("vtk")
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(os.path.join("mortar", "triangles_0000.vtu"))
    reader.Update()
    grid = reader.GetOutput()
    assert grid.GetNumberOfCells() == len(data["integrationCells"])
    assert grid.GetCellType(0) == 5
    reader.SetFileName(os.path.join("mortar", "gausspoints_0000.vtu"))
    reader.Update()
    grid = reader.GetOutput()
    assert grid.GetNumberOfPoints() == len(data["gaussPoints"])
    weights = grid.GetPointData().GetArray("weight")
    assert sum(weights.GetValue(i) for i in range(weights.GetNumberOfTuples())) == pytest.approx(0.7, rel=1e-8)
