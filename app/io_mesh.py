"""Read and write surface meshes, and apply a 4×4 transform."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

READERS = {
    ".stl": vtk.vtkSTLReader,
    ".ply": vtk.vtkPLYReader,
    ".obj": vtk.vtkOBJReader,
    ".vtp": vtk.vtkXMLPolyDataReader,
    ".vtk": vtk.vtkPolyDataReader,
}


def load_mesh(path: str) -> vtk.vtkPolyData:
    suffix = _suffix(path)
    reader_type = READERS.get(suffix)
    if reader_type is None:
        supported = ", ".join(sorted(READERS))
        raise ValueError(f"Unsupported mesh type '{suffix}'. Supported: {supported}.")
    reader = reader_type()
    reader.SetFileName(str(path))
    reader.Update()
    output = reader.GetOutput()
    if output is None or output.GetNumberOfPoints() == 0:
        raise ValueError(f"No points could be read from {path}.")
    return prepare_surface(output)


def save_mesh(polydata: vtk.vtkPolyData, path: str) -> None:
    suffix = _suffix(path)
    if suffix == ".stl":
        writer = vtk.vtkSTLWriter()
        writer.SetFileTypeToBinary()
    elif suffix == ".ply":
        writer = vtk.vtkPLYWriter()
        writer.SetFileTypeToBinary()
    else:
        raise ValueError("Save the mesh as .stl or .ply.")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer.SetFileName(str(destination))
    writer.SetInputData(polydata)
    if writer.Write() == 0:
        raise IOError(f"Could not write {destination}.")


def prepare_surface(polydata: vtk.vtkPolyData) -> vtk.vtkPolyData:
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputData(polydata)
    cleaner.Update()
    cleaned = cleaner.GetOutput()
    if cleaned.GetNumberOfPolys() == 0 and cleaned.GetNumberOfStrips() == 0:
        return _clone(cleaned)
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(cleaned)
    triangles.Update()
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(triangles.GetOutputPort())
    normals.SetComputePointNormals(True)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.Update()
    return _clone(normals.GetOutput())


def transform_polydata(polydata: vtk.vtkPolyData, matrix: np.ndarray) -> vtk.vtkPolyData:
    vtk_matrix = vtk.vtkMatrix4x4()
    for row in range(4):
        for column in range(4):
            vtk_matrix.SetElement(row, column, float(matrix[row, column]))
    transform = vtk.vtkTransform()
    transform.SetMatrix(vtk_matrix)
    filter_ = vtk.vtkTransformFilter()
    filter_.SetInputData(polydata)
    filter_.SetTransform(transform)
    filter_.Update()
    output = filter_.GetOutput()
    if not isinstance(output, vtk.vtkPolyData):
        geometry = vtk.vtkGeometryFilter()
        geometry.SetInputData(output)
        geometry.Update()
        output = geometry.GetOutput()
    return _clone(output)


def points_and_normals(polydata: vtk.vtkPolyData) -> tuple[np.ndarray, np.ndarray | None]:
    if polydata.GetNumberOfPoints() == 0:
        return np.zeros((0, 3), dtype=np.float64), None
    points = np.array(vtk_to_numpy(polydata.GetPoints().GetData()), dtype=np.float64, copy=True)
    normals_array = polydata.GetPointData().GetNormals()
    normals = None
    if normals_array is not None and normals_array.GetNumberOfTuples() == len(points):
        normals = np.array(vtk_to_numpy(normals_array), dtype=np.float64, copy=True)
    return points, normals


def format_matrix(matrix: np.ndarray) -> str:
    rows = []
    for row in np.asarray(matrix, dtype=np.float64):
        rows.append(" ".join(f"{value: .8f}" for value in row))
    return "\n".join(rows)


def save_matrix(matrix: np.ndarray, path: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# 4x4 homogeneous transform. Row-major.\n"
        "# Maps a point on the loaded mesh (millimeters) onto the CT.\n"
    )
    destination.write_text(header + format_matrix(matrix) + "\n", encoding="utf-8")


def _suffix(path: str) -> str:
    name = Path(path).name.lower()
    if name.endswith(".nii.gz"):
        return ".nii.gz"
    return Path(name).suffix.lower()


def _clone(polydata: vtk.vtkPolyData) -> vtk.vtkPolyData:
    clone = vtk.vtkPolyData()
    clone.DeepCopy(polydata)
    return clone
