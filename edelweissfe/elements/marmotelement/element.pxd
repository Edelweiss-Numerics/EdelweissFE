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
Created on Thu Apr 27 08:35:06 2017

@author: matthias
"""
cimport numpy as np
from libcpp.string cimport string
from libcpp.vector cimport vector

import numpy as np


# Marmot's warning channel, discarded until pointed somewhere; see setMSGOutputDirection in element.pyx.
cdef extern from "<ostream>" namespace "std":
    cdef cppclass ostream


cdef extern from "<iostream>" namespace "std":
    ostream cout


cdef extern from "Marmot/MarmotJournal.h":
    cdef cppclass MarmotJournal "Marmot::Utilities::Journal":
        @staticmethod
        void setMSGOutputDirection(ostream&)


cdef extern from "Marmot/MarmotElement.h" namespace "Marmot::Discretizations::Elements::Element":
    cdef enum StateTypes:
        Sigma11,
        Sigma22,
        Sigma33,
        HydrostaticStress,
        GeostaticStress,
        MarmotMaterialStateVars,
        MarmotMaterialInitialization

    cdef enum DistributedLoadTypes:
        Pressure
        SurfaceTraction
        SurfaceTorsion
        HeatFlux
        HeatFilm
        HeatRadiation
        MoistureFlux
        MoistureFilm
        LatentHeatFilm

cdef extern from "Marmot/MarmotElementFactory.h" nogil:
    cdef cppclass MarmotElementFactory "Marmot::Registry::ElementFactory":
        @staticmethod
        MarmotElement* createElement(const string& elementName, int noEl, ) except +ValueError

cdef extern from "Marmot/MarmotElementProperty.h":
    cdef cppclass MarmotMaterialSection "Marmot::Discretizations::MaterialSection" nogil:
        MarmotMaterialSection(const string& materialName, const double* _materialProperties, int nMaterialProperties)

    cdef cppclass ElementProperties "Marmot::Discretizations::ElementProperties" nogil:
        ElementProperties(const double* _elementProperties, int nElementProperties)

cdef extern from "Marmot/MarmotUtils.h":
    cdef struct StateView "Marmot::Utilities::StateView":
        double *stateLocation
        int stateSize


cdef extern from "Marmot/MarmotElement.h":
    # Every call that may throw is declared `except +`: an untranslated C++ exception reaches
    # std::terminate and aborts the Python process (e.g. a misspelled result name in getStateView).
    cdef cppclass MarmotElement "Marmot::Discretizations::Elements::Element" nogil:

        int getNumberOfRequiredStateVars()

        void assignStateVars(double *_stateVars, int nStateVars)

        void assignProperty(const ElementProperties& property) except +ValueError

        void assignProperty(const MarmotMaterialSection& property) except +ValueError

        void assignProperty(const string& propertyName, const double* properties, int nProperties) except +ValueError

        vector[string] getPropertyNames() const

        void assignNodeCoordinates(const double* elementCoordinates) except +ValueError

        void initializeYourself() except +ValueError

        void computeKernels(const double* QTotal,
                            const double* dQ,
                            double* Pe,
                            double* Ke,
                            double time,
                            double dT) except +

        void computeKernelsExplicit(const double* QTotal,
                                    const double* dQ,
                                    double* Pe,
                                    double time,
                                    double dT) except +

        void setInitialConditions(StateTypes state,
                                  const double* values) except +ValueError

        void computeDistributedLoad(
                                DistributedLoadTypes loadType,
                                double* P,
                                double* K,
                                int faceID,
                                const double* load,
                                const double* QTotal,
                                double time,
                                double dT) except +ValueError

        void computeBodyForce(
                        double* P,
                        double* K,
                        const double* load,
                        const double* QTotal,
                        double time,
                        double dT) except +ValueError

        # `except +`: the material may throw when asked for its coefficients (too few properties, or a
        # micro-inertia above the eta^2/4 its viscosity admits); unhandled, that would reach std::terminate.
        void computeLumpedInertia(double* M) except +ValueError
        void computeLumpedDamping(double* C) except +ValueError

        # The full (nDof x nDof) mass matrix, in the same flat layout as the stiffness of computeKernels.
        void computeConsistentInertia(double* M) except +ValueError

        void computeCriticalTimeStepForExplicitDynamics(
                        double& criticalTimeStep,
                        const double* QTotal) except +ValueError

        # Marmot's default throws: an element without an internal energy -> ValueError
        void computeInternalEnergy(double& internalEnergy) except +ValueError

        StateView getStateView(const string& stateName, int gaussPt) except +ValueError

        vector[vector[string]] getNodeFields()

        vector[int] getDofIndicesPermutationPattern()

        string getElementShape()

        int getNNodes()

        int getNSpatialDimensions()

        int getNDofPerElement()

        vector[double] getCoordinatesAtCenter()

        vector[vector[double]] getCoordinatesAtQuadraturePoints()

        int getNumberOfQuadraturePoints()

# Optional capability of a Marmot element: the gradients of its elastic energy and dissipation, written in every
# computeKernels call to the assigned arrays.
cdef extern from "Marmot/MarmotEnergyGradientProvider.h":
    cdef cppclass MarmotEnergyGradientProvider "Marmot::Discretizations::Elements::EnergyGradientProvider" nogil:
        # invalid_argument if the section or the material cannot provide them -> ValueError
        void assignEnergyGradientOutput(double* dElasticEnergy_dQ, double* dDissipation_dQ) except +ValueError

ctypedef MarmotEnergyGradientProvider* MarmotEnergyGradientProviderPtr

cdef class MarmotElementWrapper:

    cdef MarmotElement* marmotElement
    # the element's energy gradient capability (NULL if it has none), and the arrays it writes to
    cdef MarmotEnergyGradientProvider* energyGradientProvider
    cdef object _energyGradientOutput
    cdef list _nodes,
    cdef int _elNumber,
    cdef str _elType,
    cdef int _nNodes, _nDof, _nSpatialDimensions
    cdef list _fields
    cdef str _ensightType
    cdef int _hasMaterial
    cdef str _materialName
    cdef np.ndarray _dofIndicesPermutation

    cdef public double[::1] _stateVars, nodeCoordinates
    cdef public double[::1] _elementProperties, _stateVarsTemp , _materialProperties
    cdef int nStateVars

    cdef double[::1] getStateView(self, string stateName, int gaussPt)

    # nogil methods are already declared here:

    cpdef void _initializeStateVarsTemp(self, ) noexcept  nogil

    cpdef void computeKernels(self,
                              double[::1] Ke,
                              double[::1] Pe,
                              const double[::1] U,
                              const double[::1] dU,
                              double time,
                              double dTime) except *

    cpdef void computeKernelsExplicit(self,
                                      double[::1] Pe,
                                      const double[::1] U,
                                      const double[::1] dU,
                                      double time,
                                      double dTime) except *
