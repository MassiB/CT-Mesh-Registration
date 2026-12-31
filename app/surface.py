"""Build a VTK image and extract its outer isosurface."""

from __future__ import annotations

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from app.io_mesh import _clone
from app.io_volume import Volume


def volume_to_vtk_image(volume: Volume) -> vtk.vtkImageData:
    depth, height, width = volume.array.shape
    image = vtk.vtkImageData()
    image.SetDimensions(width, height, depth)
    image.SetSpacing(*volume.spacing)
    image.SetOrigin(*volume.origin)
    direction = vtk.vtkMatrix3x3()
    for row in range(3):
        for column in range(3):
            direction.SetElement(row, column, float(volume.direction[row, column]))
    image.SetDirectionMatrix(direction)
    scalars = numpy_to_vtk(
        np.ascontiguousarray(volume.array, dtype=np.float32).ravel(order="C"),
        deep=True,
        array_type=vtk.VTK_FLOAT,
    )
    scalars.SetName("Scalar")
    image.GetPointData().SetScalars(scalars)
    return image


def extract_isosurface(volume: Volume, isovalue: float) -> vtk.vtkPolyData:
    """Marching-cubes / flying-edges surface at ``isovalue``, largest component only."""

    image = volume_to_vtk_image(volume)
    flying = vtk.vtkFlyingEdges3D()
    flying.SetInputData(image)
    flying.ComputeNormalsOff()
    flying.SetValue(0, float(isovalue))
    flying.Update()
    extracted = flying.GetOutput()
    if extracted is None or extracted.GetNumberOfPoints() == 0:
        empty = vtk.vtkPolyData()
        return empty

    connectivity = vtk.vtkPolyDataConnectivityFilter()
    connectivity.SetInputData(extracted)
    connectivity.SetExtractionModeToLargestRegion()
    connectivity.Update()

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(connectivity.GetOutputPort())
    normals.SetComputePointNormals(True)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.Update()
    return _clone(normals.GetOutput())
