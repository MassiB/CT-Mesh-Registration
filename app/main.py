"""Desktop window: load a CT and a mesh, align the mesh, and show them together."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_API", "pyside6")

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.io_mesh import (
    format_matrix,
    load_mesh,
    points_and_normals,
    save_matrix,
    save_mesh,
    transform_polydata,
)
from app.io_volume import (
    default_isovalue,
    default_window_level,
    downsample_volume,
    load_volume,
)
from app.phantom import ground_truth_matrix, make_phantom
from app.plot import ResidualPlot
from app.register import RegistrationResult, apply_points, composition_error, register_points, rms_radius, umeyama
from app.surface import extract_isosurface, volume_to_vtk_image
from app.viewer import RegistrationViewer


class _RegistrationWorker(QThread):
    progressed = Signal(int, float)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, payload: dict) -> None:
        super().__init__()
        self.payload = payload

    def run(self) -> None:
        try:
            result = register_points(
                **self.payload,
                on_iteration=lambda index, value: self.progressed.emit(index, value),
                should_stop=self.isInterruptionRequested,
            )
            self.succeeded.emit(result)
        except InterruptedError:
            self.failed.emit("Registration cancelled.")
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("CT–Mesh Registration")
        self.resize(1480, 920)
        self._alive = True
        self.volume = None
        self.surface_volume = None
        self.downsample_factor = 1
        self.ct_image = None
        self.ct_surface = None
        self.mesh_poly = None
        self.displayed_mesh = None
        self.matrix = np.eye(4)
        self.phantom_truth = None
        self.pairs: list[tuple[np.ndarray, np.ndarray]] = []
        self.pending: np.ndarray | None = None
        self.worker: _RegistrationWorker | None = None
        self._last_result: RegistrationResult | None = None

        self.viewer = RegistrationViewer()
        self.viewer.surface_picked.connect(self._on_pick)
        self._build_controls()
        splitter = QSplitter()
        splitter.addWidget(self._controls_scroll)
        splitter.addWidget(self.viewer)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 1100])
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Research viewer — not a clinical device. Load a CT and a mesh, or open the phantom.")
        self._build_menu()

    def load_phantom(self) -> None:
        volume, mesh, truth, _surface = make_phantom()
        self.phantom_truth = truth
        self._set_volume(volume, "Phantom CT")
        self._set_iso(default_isovalue(volume.array), rebuild=True)
        self._set_mesh(mesh, "Phantom mesh")
        self.statusBar().showMessage(
            "Phantom loaded. The blue mesh is a known rigid move of the CT skin. Press Register."
        )

    def register_blocking(self) -> RegistrationResult:
        result = register_points(**self._payload(), on_iteration=self._on_progress)
        self._show_result(result)
        return result

    def closeEvent(self, event) -> None:
        self._alive = False
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait(8000)
        event.accept()

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction("Open DICOM folder…", self._open_dicom)
        file_menu.addAction("Open CT file…", self._open_ct_file)
        file_menu.addAction("Open mesh…", self._open_mesh)
        file_menu.addSeparator()
        file_menu.addAction("Load phantom", self.load_phantom)
        file_menu.addSeparator()
        file_menu.addAction("Save registered mesh…", self._save_mesh)
        file_menu.addAction("Save transform…", self._save_matrix)
        file_menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

    def _build_controls(self) -> None:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)

        data_box = QGroupBox("Data")
        data_layout = QVBoxLayout(data_box)
        data_layout.addWidget(self._button("Open DICOM folder", self._open_dicom))
        data_layout.addWidget(self._button("Open CT file", self._open_ct_file))
        data_layout.addWidget(self._button("Open mesh", self._open_mesh))
        data_layout.addWidget(self._button("Load phantom", self.load_phantom))
        self.ct_label = QLabel("CT: none")
        self.ct_label.setWordWrap(True)
        self.mesh_label = QLabel("Mesh: none")
        self.mesh_label.setWordWrap(True)
        data_layout.addWidget(self.ct_label)
        data_layout.addWidget(self.mesh_label)
        layout.addWidget(data_box)

        surface_box = QGroupBox("CT surface")
        surface_form = QFormLayout(surface_box)
        self.iso_slider = QSlider(Qt.Orientation.Horizontal)
        self.iso_slider.setRange(0, 1000)
        self.iso_spin = QDoubleSpinBox()
        self.iso_spin.setDecimals(1)
        self.iso_spin.setRange(-4000, 4000)
        self.iso_spin.setValue(-300)
        self.iso_lo = -1000.0
        self.iso_hi = 1000.0
        self.iso_slider.sliderReleased.connect(self._iso_slider_released)
        self.iso_slider.valueChanged.connect(self._iso_slider_moved)
        self.iso_spin.editingFinished.connect(self._iso_spin_finished)
        iso_row = QWidget()
        iso_layout = QHBoxLayout(iso_row)
        iso_layout.setContentsMargins(0, 0, 0, 0)
        iso_layout.addWidget(self.iso_slider)
        iso_layout.addWidget(self.iso_spin)
        surface_form.addRow("Isovalue", iso_row)

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(12)
        self.opacity_slider.valueChanged.connect(self._opacity_changed)
        surface_form.addRow("Bone shell", self.opacity_slider)
        layout.addWidget(surface_box)

        display_box = QGroupBox("Display")
        display_form = QFormLayout(display_box)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(85)
        self.volume_slider.valueChanged.connect(self._volume_gain_changed)
        display_form.addRow("Brain volume", self.volume_slider)
        self.clip_slider = QSlider(Qt.Orientation.Horizontal)
        self.clip_slider.setRange(0, 100)
        self.clip_slider.setValue(0)
        self.clip_slider.setToolTip("Cut the 3D head from the side so the brain inside the skull is visible.")
        self.clip_slider.valueChanged.connect(self._clip_changed)
        display_form.addRow("Sagittal cut", self.clip_slider)
        self.window_spin = self._double_spin(1, 20000, 90, 10)
        self.level_spin = self._double_spin(-4000, 4000, 40, 10)
        self.window_spin.valueChanged.connect(self._window_level_changed)
        self.level_spin.valueChanged.connect(self._window_level_changed)
        display_form.addRow("Window", self.window_spin)
        display_form.addRow("Level", self.level_spin)
        presets = QWidget()
        preset_row = QHBoxLayout(presets)
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.addWidget(self._button("Brain", self._preset_brain))
        preset_row.addWidget(self._button("Bone", self._preset_bone))
        preset_row.addWidget(self._button("Wide", self._preset_wide))
        display_form.addRow("Slice color", presets)
        layout.addWidget(display_box)

        landmark_box = QGroupBox("Landmarks")
        landmark_layout = QVBoxLayout(landmark_box)
        self.landmark_check = QCheckBox("Place landmarks")
        self.landmark_check.toggled.connect(self.viewer.set_landmark_mode)
        hint = QLabel("Shift-click the mesh, then Shift-click the same place on the CT surface. Three pairs initialize the alignment. Left-drag still orbits.")
        hint.setWordWrap(True)
        self.landmark_list = QListWidget()
        self.landmark_list.setMaximumHeight(110)
        buttons = QHBoxLayout()
        buttons.addWidget(self._button("Undo", self._undo_landmark))
        buttons.addWidget(self._button("Clear", self._clear_landmarks))
        landmark_layout.addWidget(self.landmark_check)
        landmark_layout.addWidget(hint)
        landmark_layout.addWidget(self.landmark_list)
        landmark_layout.addLayout(buttons)
        layout.addWidget(landmark_box)

        register_box = QGroupBox("Registration")
        register_form = QFormLayout(register_box)
        self.iteration_spin = QSpinBox()
        self.iteration_spin.setRange(1, 200)
        self.iteration_spin.setValue(25)
        self.distance_spin = self._double_spin(0.5, 200, 20, 0.5)
        self.distance_spin.setToolTip("Point pairs farther than this are ignored. Raise it when the mesh starts far from the CT.")
        self.scale_check = QCheckBox("Allow uniform scale")
        self.scale_check.setToolTip("Use this when the mesh is not in millimeters.")
        register_form.addRow("Iterations", self.iteration_spin)
        register_form.addRow("Trim (mm)", self.distance_spin)
        register_form.addRow("", self.scale_check)
        self.register_button = self._button("Register", self._register)
        self.register_button.setObjectName("registerButton")
        register_form.addRow(self.register_button)
        bone_button = self._button("Register skull", self._register_skull)
        bone_button.setToolTip("Set the CT surface to bone (500 HU), then move the skull mesh onto it.")
        register_form.addRow(bone_button)
        reset = self._button("Reset alignment", self._reset_alignment)
        register_form.addRow(reset)
        self.plot = ResidualPlot()
        register_form.addRow(self.plot)
        self.matrix_text = QTextEdit()
        self.matrix_text.setReadOnly(True)
        self.matrix_text.setFontFamily("Consolas")
        self.matrix_text.setMinimumHeight(110)
        self.matrix_text.setPlaceholderText("4×4 transform")
        register_form.addRow(self.matrix_text)
        save_row = QHBoxLayout()
        save_row.addWidget(self._button("Copy", self._copy_matrix))
        save_row.addWidget(self._button("Save matrix", self._save_matrix))
        save_row.addWidget(self._button("Save mesh", self._save_mesh))
        register_form.addRow(save_row)
        layout.addWidget(register_box)

        note = QLabel(
            "Brain tissues use a VTK color map. The skull is drawn as a mesh. Not for clinical use."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)

        self._controls_scroll = QScrollArea()
        self._controls_scroll.setWidgetResizable(True)
        self._controls_scroll.setWidget(panel)
        self._controls_scroll.setMinimumWidth(320)
        self.setStyleSheet(
            "QGroupBox { font-weight: 600; } "
            "QPushButton#registerButton { font-weight: 600; padding: 6px; }"
        )

    def _open_dicom(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open DICOM folder")
        if folder:
            self._load_ct(folder, Path(folder).name)

    def _open_ct_file(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(
            self,
            "Open CT file",
            "",
            "Volumes (*.nii *.nii.gz *.mha *.mhd *.nrrd *.nhdr);;All files (*)",
        )
        if path:
            self._load_ct(path, Path(path).name)

    def _open_mesh(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(
            self,
            "Open mesh",
            "",
            "Meshes (*.stl *.ply *.obj *.vtp *.vtk);;All files (*)",
        )
        if path:
            self._load_mesh_path(path)

    def _load_ct(self, path: str, label: str) -> None:
        try:
            volume = load_volume(path)
        except Exception as exc:
            QMessageBox.warning(self, "Could not read the CT", str(exc))
            return
        self.phantom_truth = None
        self._set_volume(volume, label)
        self._set_iso(default_isovalue(volume.array), rebuild=True)

    def _load_mesh_path(self, path: str) -> None:
        try:
            mesh = load_mesh(path)
        except Exception as exc:
            QMessageBox.warning(self, "Could not read the mesh", str(exc))
            return
        self.phantom_truth = None
        self._set_mesh(mesh, Path(path).name)

    def _set_volume(self, volume, label: str) -> None:
        self.volume = volume
        self.surface_volume, self.downsample_factor = downsample_volume(volume)
        self.ct_image = volume_to_vtk_image(volume)
        window, level = default_window_level(volume.array)
        self.window_spin.blockSignals(True)
        self.level_spin.blockSignals(True)
        self.window_spin.setValue(window)
        self.level_spin.setValue(level)
        self.window_spin.blockSignals(False)
        self.level_spin.blockSignals(False)
        low = float(np.min(volume.array))
        high = float(np.max(volume.array))
        if high <= low:
            high = low + 1.0
        self.iso_lo, self.iso_hi = low, high
        span = high - low
        self.iso_spin.setRange(low, high)
        self.iso_spin.setDecimals(1 if span > 20 else 4)
        width, height, depth = volume.size_xyz
        spacing = " × ".join(f"{value:.3g}" for value in volume.spacing)
        extra = ""
        if self.downsample_factor > 1:
            extra = f" — isosurface uses every {self.downsample_factor} voxels"
        self.ct_label.setText(f"CT: {label}\n{width}×{height}×{depth}, spacing {spacing} mm{extra}")
        self.viewer.set_volume(self.ct_image, window, level)
        self._clear_landmarks()
        self._reset_alignment(refit=False)

    def _set_mesh(self, mesh, label: str) -> None:
        self.mesh_poly = mesh
        self.mesh_label.setText(f"Mesh: {label}\n{mesh.GetNumberOfPoints()} points")
        self._clear_landmarks()
        self._reset_alignment(refit=True)

    def _set_iso(self, value: float, rebuild: bool) -> None:
        self.iso_spin.blockSignals(True)
        self.iso_slider.blockSignals(True)
        self.iso_spin.setValue(value)
        self.iso_slider.setValue(self._iso_to_slider(value))
        self.iso_spin.blockSignals(False)
        self.iso_slider.blockSignals(False)
        if rebuild:
            self._rebuild_surface()

    def _iso_to_slider(self, iso: float) -> int:
        span = self.iso_hi - self.iso_lo
        if span <= 0:
            return 0
        fraction = (iso - self.iso_lo) / span
        return int(round(float(np.clip(fraction, 0.0, 1.0)) * 1000))

    def _slider_to_iso(self, value: int) -> float:
        return self.iso_lo + (self.iso_hi - self.iso_lo) * (value / 1000.0)

    def _iso_slider_moved(self, value: int) -> None:
        if self.iso_slider.signalsBlocked():
            return
        self.iso_spin.blockSignals(True)
        self.iso_spin.setValue(self._slider_to_iso(value))
        self.iso_spin.blockSignals(False)

    def _iso_slider_released(self) -> None:
        self._rebuild_surface()

    def _iso_spin_finished(self) -> None:
        self._set_iso(float(self.iso_spin.value()), rebuild=True)

    def _rebuild_surface(self) -> None:
        if self.surface_volume is None:
            return
        isovalue = float(self.iso_spin.value())
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            surface = extract_isosurface(self.surface_volume, isovalue)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Surface extraction failed", str(exc))
            return
        QApplication.restoreOverrideCursor()
        self.ct_surface = surface
        count = surface.GetNumberOfPoints()
        self.viewer.set_ct_surface(surface, self.opacity_slider.value() / 100.0)
        self.viewer.reset_camera()
        if count == 0:
            self.statusBar().showMessage(f"No CT surface at isovalue {isovalue:.4g}. Move the slider.")
        else:
            self.statusBar().showMessage(f"CT surface: {count} points at isovalue {isovalue:.4g}.")

    def _opacity_changed(self, value: int) -> None:
        self.viewer.set_ct_opacity(value / 100.0)

    def _volume_gain_changed(self, value: int) -> None:
        self.viewer.set_volume_gain(value / 100.0)

    def _clip_changed(self, value: int) -> None:
        self.viewer.set_clip_fraction(value / 100.0)

    def _preset_brain(self) -> None:
        self._apply_window(90.0, 40.0)

    def _preset_bone(self) -> None:
        self._apply_window(2000.0, 400.0)

    def _preset_wide(self) -> None:
        self._apply_window(1600.0, -200.0)

    def _apply_window(self, window: float, level: float) -> None:
        self.window_spin.setValue(window)
        self.level_spin.setValue(level)

    def _window_level_changed(self) -> None:
        self.viewer.set_window_level(float(self.window_spin.value()), float(self.level_spin.value()))

    def _on_pick(self, kind: str, point) -> None:
        if not self._alive:
            return
        picked = np.asarray(point, dtype=np.float64)
        if self.pending is None:
            if kind != "mesh":
                self.statusBar().showMessage("Shift-click a point on the blue mesh first.")
                return
            self.pending = self._to_mesh_coordinates(picked)
            self.statusBar().showMessage("Now Shift-click the matching point on the CT surface.")
        else:
            if kind != "ct":
                self.statusBar().showMessage("Shift-click the matching point on the CT surface.")
                return
            self.pairs.append((self.pending, picked))
            self.pending = None
            self.statusBar().showMessage(
                f"{len(self.pairs)} landmark pair(s). Three are enough to initialize. Shift-click the mesh for another."
            )
        self._refresh_landmarks()

    def _undo_landmark(self) -> None:
        if self.pending is not None:
            self.pending = None
        elif self.pairs:
            self.pairs.pop()
        self._refresh_landmarks()

    def _clear_landmarks(self) -> None:
        self.pairs.clear()
        self.pending = None
        self._refresh_landmarks()

    def _refresh_landmarks(self) -> None:
        self.landmark_list.clear()
        for index, (mesh_point, ct_point) in enumerate(self.pairs, start=1):
            shown = apply_points(self.matrix, mesh_point)
            self.landmark_list.addItem(
                f"{index}: mesh ({shown[0]:.1f}, {shown[1]:.1f}, {shown[2]:.1f})"
                f" → CT ({ct_point[0]:.1f}, {ct_point[1]:.1f}, {ct_point[2]:.1f})"
            )
        displayed_mesh = [apply_points(self.matrix, mesh_point) for mesh_point, _ct in self.pairs]
        ct_points = [ct_point for _mesh, ct_point in self.pairs]
        pending = None if self.pending is None else apply_points(self.matrix, self.pending)
        self.viewer.set_landmarks(displayed_mesh, ct_points, pending)

    def _to_mesh_coordinates(self, displayed_point: np.ndarray) -> np.ndarray:
        inverse = np.linalg.inv(self.matrix)
        return apply_points(inverse, displayed_point)

    def _register_skull(self) -> None:
        if self.volume is None or self.mesh_poly is None:
            QMessageBox.warning(self, "Cannot register", "Load a CT and the skull mesh first.")
            return
        self._set_iso(500.0, rebuild=True)
        self.opacity_slider.setValue(35)
        self._register()

    def _register(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            payload = self._payload()
        except Exception as exc:
            QMessageBox.warning(self, "Cannot register", str(exc))
            return
        if 0 < len(self.pairs) < 3:
            self.statusBar().showMessage("Fewer than 3 landmark pairs — they are ignored. Using automatic initialization.")
        iso = float(self.iso_spin.value())
        notice = f"Registering the mesh onto the CT surface at {iso:.0f} HU."
        if iso < 150.0:
            notice += " That is the skin. For the skull file, use Register skull."
        self.statusBar().showMessage(notice)
        self.register_button.setEnabled(False)
        self.plot.set_values([])
        self.worker = _RegistrationWorker(payload)
        self.worker.progressed.connect(self._on_progress)
        self.worker.succeeded.connect(self._on_worker_success)
        self.worker.failed.connect(self._on_worker_failure)
        self.worker.finished.connect(lambda: self.register_button.setEnabled(True))
        self.worker.start()

    def _payload(self) -> dict:
        if self.mesh_poly is None or self.ct_surface is None:
            raise ValueError("Load a CT and a mesh first.")
        if self.ct_surface.GetNumberOfPoints() < 6:
            raise ValueError("The CT isosurface is empty. Change the isovalue.")
        source, source_normals = points_and_normals(self.mesh_poly)
        target, target_normals = points_and_normals(self.ct_surface)
        init = None
        if len(self.pairs) >= 3:
            mesh_points = np.vstack([pair[0] for pair in self.pairs])
            ct_points = np.vstack([pair[1] for pair in self.pairs])
            init = umeyama(mesh_points, ct_points, with_scale=self.scale_check.isChecked())
        elif not self.scale_check.isChecked():
            source_radius = rms_radius(source)
            target_radius = rms_radius(target)
            if source_radius > 0 and (source_radius > 1.25 * target_radius or target_radius > 1.25 * source_radius):
                self.statusBar().showMessage(
                    "The mesh and the CT surface differ in size. Turn on uniform scale if the mesh is not in millimeters."
                )
        return {
            "source": source,
            "target": target,
            "source_normals": source_normals,
            "target_normals": target_normals,
            "init": init,
            "max_iteration": int(self.iteration_spin.value()),
            "max_distance": float(self.distance_spin.value()),
            "with_scale": self.scale_check.isChecked(),
        }

    def _on_progress(self, index: int, value: float) -> None:
        if not self._alive:
            return
        values = [] if index == 0 else list(self.plot.values)
        if index == len(values):
            values.append(value)
        elif index < len(values):
            values[index] = value
        else:
            values.append(value)
        self.plot.set_values(values)
        self.statusBar().showMessage(f"Iteration {index}: mean point distance {value:.3f} mm")

    def _on_worker_success(self, result: RegistrationResult) -> None:
        if self._alive:
            self._show_result(result)

    def _on_worker_failure(self, message: str) -> None:
        if not self._alive:
            return
        self.register_button.setEnabled(True)
        QMessageBox.warning(self, "Registration failed", message)

    def _show_result(self, result: RegistrationResult) -> None:
        self._last_result = result
        self.matrix = np.array(result.matrix, dtype=np.float64, copy=True)
        self.displayed_mesh = transform_polydata(self.mesh_poly, self.matrix)
        self.viewer.set_mesh(self.displayed_mesh)
        self.plot.set_values(result.residuals)
        self.matrix_text.setPlainText(format_matrix(self.matrix))
        self._refresh_landmarks()
        final = result.residuals[-1] if result.residuals else result.inlier_rmse
        iso = float(self.iso_spin.value())
        message = (
            f"Mesh moved onto the CT surface at {iso:.0f} HU. "
            f"Mean point distance {final:.3f} mm. "
            f"Inliers {result.fitness * 100:.0f}% within {self.distance_spin.value():.1f} mm."
        )
        if iso < 150.0:
            message += " That surface is skin, not bone."
        if result.fitness < 0.3:
            message += " Few points matched. Place 3 landmarks or raise the trim distance."
        if self.phantom_truth is not None:
            angle, shift = composition_error(self.matrix, self.phantom_truth)
            message += f" Phantom error: {angle:.3f}° and {shift:.3f} mm."
        self.statusBar().showMessage(message)

    def _reset_alignment(self, refit: bool = True) -> None:
        self.matrix = np.eye(4)
        self._last_result = None
        self.matrix_text.clear()
        self.plot.set_values([])
        self.displayed_mesh = self.mesh_poly
        self.viewer.set_mesh(self.mesh_poly)
        self._refresh_landmarks()
        if refit and self.mesh_poly is not None:
            self.viewer.reset_camera()

    def _copy_matrix(self) -> None:
        if self._last_result is None:
            self.statusBar().showMessage("Register first, then copy the matrix.")
            return
        QApplication.clipboard().setText(format_matrix(self.matrix))
        self.statusBar().showMessage("Transform copied.")

    def _save_matrix(self) -> None:
        if self._last_result is None:
            QMessageBox.information(self, "No transform", "Register before saving the matrix.")
            return
        path, _selected = QFileDialog.getSaveFileName(self, "Save transform", "transform.txt", "Text (*.txt)")
        if not path:
            return
        try:
            save_matrix(self.matrix, path)
        except Exception as exc:
            QMessageBox.warning(self, "Could not save the transform", str(exc))
            return
        self.statusBar().showMessage(f"Saved {path}")

    def _save_mesh(self) -> None:
        if self.displayed_mesh is None:
            QMessageBox.information(self, "No mesh", "Load a mesh first.")
            return
        path, _selected = QFileDialog.getSaveFileName(
            self, "Save registered mesh", "registered.ply", "PLY (*.ply);;STL (*.stl)"
        )
        if not path:
            return
        try:
            save_mesh(self.displayed_mesh, path)
        except Exception as exc:
            QMessageBox.warning(self, "Could not save the mesh", str(exc))
            return
        self.statusBar().showMessage(f"Saved {path}")

    def _button(self, text: str, slot) -> QPushButton:
        button = QPushButton(text)
        button.clicked.connect(slot)
        return button

    def _double_spin(self, low: float, high: float, value: float, step: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        spin.setSingleStep(step)
        spin.setDecimals(1)
        return spin


def main() -> None:
    try:
        app = QApplication(sys.argv)
        app.setStyle("Fusion")
        window = MainWindow()
        window.show()
        sys.exit(app.exec())
    except Exception:
        import traceback

        log_path = Path(__file__).resolve().parents[1] / "error.log"
        log_path.write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
