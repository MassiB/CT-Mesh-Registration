# CT–Mesh Registration

Desktop viewer that aligns a surface mesh with a CT volume and draws them together.

This follows the surface-to-tomography path in *Recalage d'images tomographiques* (Bandou, M.Sc.A., Université de Sherbrooke, 2014, TomOptUS). The 2014 program extracted an isosurface with Marching Cubes, placed landmarks, and refined the pose with Iterative Closest Point. Mutual information was a separate path, used only when both inputs were images (PET against CT). A mesh has no intensities, so it is not used here.

## Algorithm

1. Read the CT in millimeters (DICOM series, NIfTI, MetaImage, NRRD).
2. Extract the body surface with Flying Edges at an isovalue. For Hounsfield data the default is **−300 HU** (air / skin). The largest connected component is kept. Volumes larger than 256 voxels on a side are strided for this step only; the slices stay full resolution.
3. Initialize with three or more landmark pairs (Umeyama), or automatically by matching centroids and principal axes.
4. Refine with **trimmed point-to-plane ICP** (rigid). Pairs farther than the trim distance are ignored, which is what a partial laser scan needs. Uniform scale is optional when the mesh is not in millimeters.

The result is a 4×4 matrix that moves the mesh onto the CT, shown on the isosurface and as a cut line on the axial, coronal, and sagittal slices.

This is a research viewer. It is not a clinical device.

## Run

Double-click `run.bat`, or:

```bat
cd %USERPROFILE%\Desktop\CT-Mesh-Registration
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m app
```

**Load phantom** builds an ellipsoid CT and a rigidly moved copy of its skin, so the window can be tried with no files. After Register, the status line reports how far the recovered pose is from that known move.

## Using your own data

1. Open a DICOM folder or a `.nii` / `.nii.gz` / `.mha` / `.nrrd` volume.
2. Open a mesh: `.stl`, `.ply`, `.obj`, `.vtp`, or legacy `.vtk`. Coordinates are millimeters.
3. Move the isovalue until the tan surface is the skin (or whatever should match the mesh).
4. If the mesh is only part of the body, or it starts far from the CT: turn on **Place landmarks**, Shift-click a point on the blue mesh, then Shift-click the same place on the tan surface. Repeat for three pairs. Left-drag still orbits.
5. Press **Register**. Raise **Trim (mm)** if too few points match.
6. Save the aligned mesh (PLY or STL) and the matrix (text).

Window and level affect only the slice display.

## Tests

```bat
.venv\Scripts\python -m unittest tests.test_registration
```

The phantom test checks that the recovered rotation is within 2 degrees and the translation within 2 mm.
