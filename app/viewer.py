"""3D overlay and three orthogonal CT slices."""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
import vtk
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QSplitter, QVBoxLayout, QWidget
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

AXIAL = vtk.vtkImageViewer2.SLICE_ORIENTATION_XY
CORONAL = vtk.vtkImageViewer2.SLICE_ORIENTATION_XZ
SAGITTAL = vtk.vtkImageViewer2.SLICE_ORIENTATION_YZ

MESH_COLOR = (0.86, 0.84, 0.78)
MESH_EDGE_COLOR = (0.96, 0.72, 0.18)
CT_COLOR = (0.86, 0.75, 0.55)
PENDING_COLOR = (0.95, 0.72, 0.15)
MESH_LANDMARK_COLOR = (0.85, 0.18, 0.18)
CT_LANDMARK_COLOR = (0.12, 0.65, 0.28)

# Opacity at each Hounsfield value, before the volume slider scales it.
# Air stays clear. CSF, white matter, and gray matter stay visible.
# Bone stays faint so the skull mesh is what draws the bone.
_OPACITY_STOPS = (
    (-3024.0, 0.0),
    (-500.0, 0.0),
    (-80.0, 0.0),
    (8.0, 0.035),
    (24.0, 0.10),
    (42.0, 0.16),
    (80.0, 0.07),
    (220.0, 0.02),
    (500.0, 0.045),
    (1600.0, 0.09),
)


def brain_color_transfer() -> vtk.vtkColorTransferFunction:
    """VTK color map from Hounsfield units to brain tissues."""

    color = vtk.vtkColorTransferFunction()
    color.AddRGBPoint(-1024, 0.0, 0.0, 0.0)
    color.AddRGBPoint(-700, 0.12, 0.12, 0.18)
    color.AddRGBPoint(-100, 0.62, 0.40, 0.16)
    color.AddRGBPoint(0, 0.20, 0.55, 0.75)
    color.AddRGBPoint(22, 0.94, 0.86, 0.76)
    color.AddRGBPoint(40, 0.84, 0.40, 0.38)
    color.AddRGBPoint(75, 0.70, 0.20, 0.18)
    color.AddRGBPoint(250, 0.96, 0.93, 0.86)
    color.AddRGBPoint(800, 1.0, 1.0, 0.96)
    color.AddRGBPoint(2000, 1.0, 1.0, 1.0)
    return color


def lookup_for_window(window: float, level: float) -> vtk.vtkLookupTable:
    """Color the slice pixels with the same tissue map, inside the window."""

    color = brain_color_transfer()
    low = level - window / 2.0
    high = level + window / 2.0
    if high <= low:
        high = low + 1.0
    table = vtk.vtkLookupTable()
    table.SetNumberOfTableValues(256)
    table.SetRange(low, high)
    for index in range(256):
        hu = low + (high - low) * index / 255.0
        red, green, blue = color.GetColor(hu)
        table.SetTableValue(index, red, green, blue, 1.0)
    table.Build()
    return table


def fill_opacity(function: vtk.vtkPiecewiseFunction, gain: float) -> None:
    function.RemoveAllPoints()
    gain = float(np.clip(gain, 0.0, 2.0))
    for hu, alpha in _OPACITY_STOPS:
        function.AddPoint(hu, alpha * gain)


class RegistrationViewer(QWidget):
    """Emits ``("mesh"|"ct", xyz)`` when the user Shift-clicks a surface."""

    surface_picked = Signal(str, object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.landmark_mode = False
        self._overlay = None
        self.view3d = View3D(self)
        self.view3d.surface_picked.connect(self.surface_picked.emit)
        self.axial = SlicePane("Axial", AXIAL)
        self.coronal = SlicePane("Coronal", CORONAL)
        self.sagittal = SlicePane("Sagittal", SAGITTAL)
        self._panes = (self.axial, self.coronal, self.sagittal)

        slices = QWidget()
        slice_row = QHBoxLayout(slices)
        slice_row.setContentsMargins(0, 0, 0, 0)
        for pane in self._panes:
            slice_row.addWidget(pane)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.view3d)
        splitter.addWidget(slices)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

    def set_volume(self, image: vtk.vtkImageData, window: float, level: float) -> None:
        self.view3d.set_ct_volume(image)
        for pane in self._panes:
            pane.set_image(image, window, level)

    def set_volume_gain(self, gain: float) -> None:
        self.view3d.set_volume_gain(gain)

    def set_clip_fraction(self, fraction: float) -> None:
        self.view3d.set_clip_fraction(fraction)

    def set_window_level(self, window: float, level: float) -> None:
        for pane in self._panes:
            pane.set_window_level(window, level)

    def set_ct_surface(self, polydata: vtk.vtkPolyData, opacity: float) -> None:
        self.view3d.set_ct_surface(polydata, opacity)

    def set_ct_opacity(self, opacity: float) -> None:
        self.view3d.set_ct_opacity(opacity)

    def set_mesh(self, polydata: vtk.vtkPolyData | None) -> None:
        self._overlay = polydata
        self.view3d.set_mesh(polydata)
        for pane in self._panes:
            pane.set_overlay(polydata)

    def set_landmarks(
        self,
        mesh_points: list[np.ndarray],
        ct_points: list[np.ndarray],
        pending: np.ndarray | None,
    ) -> None:
        self.view3d.set_landmarks(mesh_points, ct_points, pending)

    def set_landmark_mode(self, enabled: bool) -> None:
        self.landmark_mode = enabled
        self.view3d.landmark_mode = enabled
        self.view3d.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def reset_camera(self) -> None:
        self.view3d.reset_camera()
        for pane in self._panes:
            pane.reset_camera()

    def render(self) -> None:
        self.view3d.render()
        for pane in self._panes:
            pane.render()


class View3D(QWidget):
    surface_picked = Signal(str, object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.landmark_mode = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.widget = QVTKRenderWindowInteractor(self)
        layout.addWidget(self.widget)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.04, 0.045, 0.05)
        self.renderer.SetBackground2(0.10, 0.11, 0.13)
        self.renderer.GradientBackgroundOn()
        self.renderer.SetAutomaticLightCreation(False)
        self.renderer.SetUseSSAO(False)
        self.renderer.SetUseFXAA(True)
        _add_studio_lights(self.renderer)
        render_window = self.widget.GetRenderWindow()
        render_window.SetMultiSamples(0)
        render_window.AddRenderer(self.renderer)
        self.interactor = self.widget.GetRenderWindow().GetInteractor()
        self.interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(0.005)
        self.interactor.AddObserver("LeftButtonPressEvent", self._on_left_press, 1.0)

        self.volume_mapper = vtk.vtkSmartVolumeMapper()
        self.volume_mapper.SetRequestedRenderModeToGPU()
        self.volume_mapper.SetBlendModeToComposite()
        self.volume_mapper.SetAutoAdjustSampleDistances(True)
        self.volume_mapper.SetUseJittering(True)
        self.volume_mapper.SetGlobalIlluminationReach(0.0)
        self.volume_mapper.SetVolumetricScatteringBlending(0.0)
        self.clip_plane = vtk.vtkPlane()
        self.clip_plane.SetNormal(1.0, 0.0, 0.0)
        self.clip_plane.SetOrigin(0.0, 0.0, 0.0)
        self._clip_fraction = 0.0
        self._volume_bounds = None
        self.color_tf = brain_color_transfer()
        self.opacity_tf = vtk.vtkPiecewiseFunction()
        self.gradient_tf = vtk.vtkPiecewiseFunction()
        self.gradient_tf.AddPoint(0.0, 0.35)
        self.gradient_tf.AddPoint(18.0, 0.65)
        self.gradient_tf.AddPoint(70.0, 1.0)
        self._volume_gain = 0.85
        fill_opacity(self.opacity_tf, self._volume_gain)
        self.volume_property = vtk.vtkVolumeProperty()
        self.volume_property.ShadeOn()
        self.volume_property.SetInterpolationTypeToLinear()
        self.volume_property.SetAmbient(0.28)
        self.volume_property.SetDiffuse(0.72)
        self.volume_property.SetSpecular(0.12)
        self.volume_property.SetSpecularPower(10.0)
        self.volume_property.SetColor(self.color_tf)
        self.volume_property.SetScalarOpacity(self.opacity_tf)
        self.volume_property.SetGradientOpacity(self.gradient_tf)
        self.volume = vtk.vtkVolume()
        self.volume.SetMapper(self.volume_mapper)
        self.volume.SetProperty(self.volume_property)
        self.volume.PickableOff()
        self.volume.SetVisibility(False)
        self.renderer.AddViewProp(self.volume)

        self.scalar_bar = vtk.vtkScalarBarActor()
        self.scalar_bar.SetLookupTable(self.color_tf)
        self.scalar_bar.SetTitle("HU")
        self.scalar_bar.SetNumberOfLabels(5)
        self.scalar_bar.SetOrientationToVertical()
        self.scalar_bar.SetPosition(0.90, 0.18)
        self.scalar_bar.SetWidth(0.08)
        self.scalar_bar.SetHeight(0.64)
        self.scalar_bar.SetVisibility(False)
        for text_property in (self.scalar_bar.GetTitleTextProperty(), self.scalar_bar.GetLabelTextProperty()):
            text_property.SetColor(0.9, 0.9, 0.9)
            text_property.SetFontSize(12)
        self.renderer.AddViewProp(self.scalar_bar)

        self.ct_mapper = vtk.vtkPolyDataMapper()
        self.ct_actor = vtk.vtkActor()
        self.ct_actor.SetMapper(self.ct_mapper)
        self.ct_actor.GetProperty().SetColor(*CT_COLOR)
        self.ct_actor.GetProperty().SetOpacity(0.12)
        self.ct_actor.GetProperty().SetInterpolationToPhong()
        self.ct_mapper.ScalarVisibilityOff()
        self.renderer.AddActor(self.ct_actor)

        self.mesh_mapper = vtk.vtkPolyDataMapper()
        self.mesh_actor = vtk.vtkActor()
        self.mesh_actor.SetMapper(self.mesh_mapper)
        _style_skull_mesh(self.mesh_actor.GetProperty())
        self.mesh_mapper.ScalarVisibilityOff()
        self.renderer.AddActor(self.mesh_actor)
        self.edge_mapper = vtk.vtkPolyDataMapper()
        self.edge_actor = vtk.vtkActor()
        self.edge_actor.SetMapper(self.edge_mapper)
        self.edge_actor.PickableOff()
        edge_property = self.edge_actor.GetProperty()
        edge_property.SetRepresentationToWireframe()
        edge_property.SetColor(*MESH_EDGE_COLOR)
        edge_property.SetLineWidth(1.3)
        edge_property.LightingOff()
        self.edge_mapper.ScalarVisibilityOff()
        self.renderer.AddActor(self.edge_actor)

        self._landmark_actors: list[vtk.vtkActor] = []
        axes = vtk.vtkAxesActor()
        self.marker = vtk.vtkOrientationMarkerWidget()
        self.marker.SetOrientationMarker(axes)
        self.marker.SetInteractor(self.interactor)
        self.marker.SetViewport(0.0, 0.0, 0.18, 0.18)
        self.marker.SetEnabled(1)
        self.marker.InteractiveOff()
        self.widget.Initialize()

    def set_ct_volume(self, image: vtk.vtkImageData | None) -> None:
        if image is None or image.GetNumberOfPoints() == 0:
            self.volume.SetVisibility(False)
            self.scalar_bar.SetVisibility(False)
            self.render()
            return
        display = _coarse_volume(image)
        self.volume_mapper.SetInputData(display)
        spacing = display.GetSpacing()
        step = max(float(min(spacing)), 0.15)
        self.volume_property.SetScalarOpacityUnitDistance(step)
        self._volume_bounds = image.GetBounds()
        self.volume.SetVisibility(True)
        self.scalar_bar.SetVisibility(True)
        self._update_clip()
        self.render()

    def set_volume_gain(self, gain: float) -> None:
        self._volume_gain = float(gain)
        fill_opacity(self.opacity_tf, self._volume_gain)
        self.render()

    def set_clip_fraction(self, fraction: float) -> None:
        self._clip_fraction = float(np.clip(fraction, 0.0, 1.0))
        self._update_clip()
        self.render()

    def _update_clip(self) -> None:
        mappers = (self.volume_mapper, self.mesh_mapper, self.edge_mapper, self.ct_mapper)
        for mapper in mappers:
            mapper.RemoveAllClippingPlanes()
        if self._volume_bounds is None or self._clip_fraction <= 0.001:
            return
        xmin, xmax, ymin, ymax, zmin, zmax = self._volume_bounds
        span = max(xmax - xmin, 1.0)
        origin_x = xmin - 0.01 * span + self._clip_fraction * span
        self.clip_plane.SetNormal(1.0, 0.0, 0.0)
        self.clip_plane.SetOrigin(origin_x, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5)
        for mapper in mappers:
            mapper.AddClippingPlane(self.clip_plane)

    def set_ct_surface(self, polydata: vtk.vtkPolyData, opacity: float) -> None:
        self.ct_mapper.SetInputData(polydata)
        self.ct_actor.SetVisibility(polydata is not None and polydata.GetNumberOfPoints() > 0)
        self.set_ct_opacity(opacity)
        self.render()

    def set_ct_opacity(self, opacity: float) -> None:
        self.ct_actor.GetProperty().SetOpacity(float(np.clip(opacity, 0.0, 1.0)))
        self.render()

    def set_mesh(self, polydata: vtk.vtkPolyData | None) -> None:
        if polydata is None or polydata.GetNumberOfPoints() == 0:
            self.mesh_actor.SetVisibility(False)
            self.edge_actor.SetVisibility(False)
        else:
            surface, edges = _prepare_display_mesh(polydata)
            self.mesh_mapper.SetInputData(surface)
            self.edge_mapper.SetInputData(edges)
            _style_skull_mesh(self.mesh_actor.GetProperty())
            self.mesh_actor.SetVisibility(True)
            self.edge_actor.SetVisibility(edges.GetNumberOfCells() > 0)
        self.render()

    def set_landmarks(self, mesh_points, ct_points, pending) -> None:
        for actor in self._landmark_actors:
            self.renderer.RemoveActor(actor)
        self._landmark_actors = []
        radius = self._marker_radius()
        for point in mesh_points:
            self._add_sphere(point, MESH_LANDMARK_COLOR, radius)
        for point in ct_points:
            self._add_sphere(point, CT_LANDMARK_COLOR, radius)
        if pending is not None:
            self._add_sphere(pending, PENDING_COLOR, radius * 1.15)
        self.render()

    def reset_camera(self) -> None:
        self.renderer.ResetCamera()
        self.render()

    def render(self) -> None:
        self.widget.GetRenderWindow().Render()

    def _on_left_press(self, caller, _event) -> None:
        if not self.landmark_mode or caller.GetShiftKey() == 0:
            return
        x, y = caller.GetEventPosition()
        if self.picker.Pick(x, y, 0, self.renderer) == 0:
            return
        actor = self.picker.GetActor()
        if actor is self.mesh_actor:
            kind = "mesh"
        elif actor is self.ct_actor:
            kind = "ct"
        else:
            return
        caller.SetAbortFlag(1)
        self.surface_picked.emit(kind, np.array(self.picker.GetPickPosition(), dtype=np.float64))

    def _marker_radius(self) -> float:
        bounds = np.array(self.renderer.ComputeVisiblePropBounds(), dtype=np.float64)
        if not np.isfinite(bounds).all():
            return 1.5
        diagonal = float(np.linalg.norm(bounds[1::2] - bounds[::2]))
        return max(diagonal * 0.012, 0.8)

    def _add_sphere(self, center, color, radius: float) -> None:
        sphere = vtk.vtkSphereSource()
        sphere.SetCenter(float(center[0]), float(center[1]), float(center[2]))
        sphere.SetRadius(radius)
        sphere.SetThetaResolution(18)
        sphere.SetPhiResolution(18)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(sphere.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.PickableOff()
        self.renderer.AddActor(actor)
        self._landmark_actors.append(actor)


class SlicePane(QWidget):
    def __init__(self, title: str, orientation: int) -> None:
        super().__init__()
        self.orientation = orientation
        self._window = 1600.0
        self._level = -200.0
        self._image = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        label = QLabel(title)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.widget = QVTKRenderWindowInteractor(self)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._on_slice)
        layout.addWidget(label)
        layout.addWidget(self.widget, stretch=1)
        layout.addWidget(self.slider)

        self.viewer = vtk.vtkImageViewer2()
        self.viewer.SetRenderWindow(self.widget.GetRenderWindow())
        self.viewer.SetupInteractor(self.widget.GetRenderWindow().GetInteractor())
        self.cutter = vtk.vtkCutter()
        self.plane = vtk.vtkPlane()
        self.cutter.SetCutFunction(self.plane)
        self.contour_mapper = vtk.vtkPolyDataMapper()
        self.contour_mapper.SetInputConnection(self.cutter.GetOutputPort())
        self.contour_mapper.ScalarVisibilityOff()
        self.contour_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, -4)
        self.contour_actor = vtk.vtkActor()
        self.contour_actor.SetMapper(self.contour_mapper)
        self.contour_actor.GetProperty().SetColor(*MESH_EDGE_COLOR)
        self.contour_actor.GetProperty().SetLineWidth(2.0)
        self.contour_actor.GetProperty().SetRepresentationToWireframe()
        self.contour_actor.SetVisibility(False)
        self.viewer.GetRenderer().AddActor(self.contour_actor)
        self.widget.Initialize()

    def set_image(self, image: vtk.vtkImageData, window: float, level: float) -> None:
        self._image = image
        self._window = window
        self._level = level
        self.viewer.SetInputData(self._colored())
        self.viewer.SetSliceOrientation(self.orientation)
        self.viewer.SetColorWindow(255.0)
        self.viewer.SetColorLevel(127.5)
        low = int(self.viewer.GetSliceMin())
        high = int(self.viewer.GetSliceMax())
        middle = (low + high) // 2
        self.slider.blockSignals(True)
        self.slider.setEnabled(True)
        self.slider.setRange(low, high)
        self.slider.setValue(middle)
        self.slider.blockSignals(False)
        self.viewer.SetSlice(middle)
        renderer = self.viewer.GetRenderer()
        if renderer is not None and not renderer.HasViewProp(self.contour_actor):
            renderer.AddActor(self.contour_actor)
        self._update_plane()
        renderer.ResetCamera()
        self.render()

    def set_window_level(self, window: float, level: float) -> None:
        self._window = float(window)
        self._level = float(level)
        if self._image is None:
            return
        current = int(self.slider.value()) if self.slider.isEnabled() else None
        self.viewer.SetInputData(self._colored())
        self.viewer.SetColorWindow(255.0)
        self.viewer.SetColorLevel(127.5)
        if current is not None:
            self.viewer.SetSlice(current)
        self.render()

    def _colored(self) -> vtk.vtkImageData:
        colors = vtk.vtkImageMapToColors()
        colors.SetInputData(self._image)
        colors.SetLookupTable(lookup_for_window(self._window, self._level))
        colors.SetOutputFormatToRGB()
        colors.Update()
        return colors.GetOutput()

    def set_overlay(self, polydata: vtk.vtkPolyData | None) -> None:
        if polydata is None or polydata.GetNumberOfPoints() == 0:
            self.contour_actor.SetVisibility(False)
            self.render()
            return
        self.cutter.SetInputData(polydata)
        self.contour_actor.SetVisibility(True)
        self._update_plane()
        self.render()

    def reset_camera(self) -> None:
        self.viewer.GetRenderer().ResetCamera()
        self.render()

    def render(self) -> None:
        self.widget.GetRenderWindow().Render()

    def _on_slice(self, value: int) -> None:
        self.viewer.SetSlice(int(value))
        self._update_plane()
        self.render()

    def _update_plane(self) -> None:
        if self._image is None:
            return
        origin, normal = _slice_plane(self._image, self.orientation, int(self.viewer.GetSlice()))
        self.plane.SetOrigin(*origin)
        self.plane.SetNormal(*normal)
        if self.contour_actor.GetVisibility():
            self.cutter.Update()


def _style_skull_mesh(prop: vtk.vtkProperty) -> None:
    """Physically based bone: a smooth skull, with crease lines drawn by a second actor."""

    prop.SetRepresentationToSurface()
    prop.SetInterpolationToPBR()
    prop.SetColor(*MESH_COLOR)
    prop.SetMetallic(0.04)
    prop.SetRoughness(0.38)
    prop.SetOpacity(0.62)
    prop.EdgeVisibilityOff()


def _coarse_volume(image: vtk.vtkImageData) -> vtk.vtkImageData:
    """Ray-cast a coarser copy. Slices keep the original voxels."""

    width, height, depth = image.GetDimensions()
    longest = max(width, height, depth)
    if longest <= 256:
        return image
    factor = 256.0 / float(longest)
    resample = vtk.vtkImageResample()
    resample.SetInputData(image)
    resample.SetAxisMagnificationFactor(0, factor)
    resample.SetAxisMagnificationFactor(1, factor)
    resample.SetAxisMagnificationFactor(2, factor)
    resample.SetInterpolationModeToLinear()
    resample.Update()
    return resample.GetOutput()


def _prepare_display_mesh(polydata: vtk.vtkPolyData) -> tuple[vtk.vtkPolyData, vtk.vtkPolyData]:
    """Keep the registered surface as-is and draw only its creases."""

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(polydata)
    normals.SetFeatureAngle(55.0)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.Update()
    surface = normals.GetOutput()
    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(surface)
    edges.BoundaryEdgesOn()
    edges.FeatureEdgesOn()
    edges.SetFeatureAngle(50.0)
    edges.ManifoldEdgesOff()
    edges.NonManifoldEdgesOn()
    edges.ColoringOff()
    edges.Update()
    return surface, edges.GetOutput()


def _add_studio_lights(renderer: vtk.vtkRenderer) -> None:
    key = vtk.vtkLight()
    key.SetLightTypeToSceneLight()
    key.SetPosition(-0.6, -0.4, 1.0)
    key.SetFocalPoint(0.0, 0.0, 0.0)
    key.SetColor(1.0, 0.97, 0.92)
    key.SetIntensity(0.85)
    fill = vtk.vtkLight()
    fill.SetLightTypeToHeadlight()
    fill.SetColor(0.75, 0.84, 1.0)
    fill.SetIntensity(0.45)
    renderer.AddLight(key)
    renderer.AddLight(fill)


def _slice_plane(image: vtk.vtkImageData, orientation: int, slice_index: int) -> tuple[np.ndarray, np.ndarray]:
    spacing = np.array(image.GetSpacing(), dtype=np.float64)
    origin = np.array(image.GetOrigin(), dtype=np.float64)
    direction_matrix = image.GetDirectionMatrix()
    direction = np.eye(3)
    if direction_matrix is not None:
        direction = np.array(
            [[direction_matrix.GetElement(row, column) for column in range(3)] for row in range(3)]
        )
    dims = image.GetDimensions()
    ijk = [dims[0] // 2, dims[1] // 2, dims[2] // 2]
    axis = {SAGITTAL: 0, CORONAL: 1, AXIAL: 2}[orientation]
    ijk[axis] = int(np.clip(slice_index, 0, dims[axis] - 1))
    point = origin + direction @ (np.array(ijk, dtype=np.float64) * spacing)
    normal = direction[:, axis]
    return point, normal
