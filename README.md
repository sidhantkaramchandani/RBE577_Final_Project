# LAZ to 2DGS height map

The script streams a Hawaii point cloud, crops a 500 m square ROI, and renders
a top-down elevation map using ordinary PyTorch operations. No CUDA extension
or `gsplat` dependency is needed.

## Input data

Place `Hawaii_points.laz` in the project directory before running the script.
The dataset is approximately 391 MB and is excluded from Git because it exceeds
GitHub's 100 MB per-file limit. It must be obtained separately; it is not
included in this repository. The generated `height_map.png` is also excluded.

## Dependencies

The current environment uses Python 3.12.1. Install the pinned libraries from
[requirements.txt](./requirements.txt) in the environment used to run the script:

```sh
python -m pip install -r requirements.txt
```

The requirements pin the direct dependencies to the versions in the working
Python 3.12.1 environment. They include `lazrs` for LAZ decompression and
PyTorch for CPU rendering; no NVIDIA GPU or Metal backend is needed.
Python's version is recorded as a comment; Python must be installed separately.

## Running

```sh
python laz_to_2dgs_heightmap.py
python -m unittest discover -s tests
```

Rendering runs one pixel at a time on CPU. There are no device, tile-size, or
batch-size settings. Each pixel covers 1 m x 1 m, so the 500 m square ROI
produces a 500 x 500 elevation grid. There is no separate image-resolution
setting; `crop_size` must be a positive whole number of metres.

Input XY coordinates must be projected in metres, and Z must be elevation in
metres. The supplied cloud uses EPSG:32605 (UTM zone 5N). Each run samples an
ROI center uniformly from the header's XY bounds, keeping the entire square
inside those bounds. Use `load_crop(LAZ_PATH, seed=42)` to repeat a location.
Bounding boxes can contain gaps: an empty crop raises an explicit error rather
than silently choosing another location. Only cropped points are retained in
memory. Adjust `CROP_SIZE` and `DISK_RADIUS` at the top of the script.

| Setting | Current value | Meaning |
| --- | --- | --- |
| `CROP_SIZE` | 500 m | Square ROI width and height; also the grid's row/column count |
| `DISK_RADIUS` | 0.5 m | Gaussian standard deviation, with a 1.5 m three-sigma cutoff |

These are chosen defaults, not values inferred from the cloud's point spacing.
To render the same random ROI repeatedly:

```python
from laz_to_2dgs_heightmap import LAZ_PATH, load_crop, render_height_map, plot_height_map

points, center = load_crop(LAZ_PATH, seed=42)
height_map = render_height_map(points)
plot_height_map(height_map)
```

LiDAR points are XYZ samples, not square-metre cells. The 500 m square covers
250,000 square metres, but its point count depends on sampling density and
multiple returns. `load_crop`'s `chunk_size` controls the number of file records
read at once, not the ROI area or output resolution. A smaller chunk lowers
temporary loading memory but does not reduce the retained crop or renderer
memory. Points in a file chunk need not be spatially contiguous.

## Output

`render_height_map` returns a 2D NumPy elevation array in metres, with NaN for
pixels below the 0.1 opacity threshold. `plot_height_map` saves its visualization
as `height_map.png` beside the input file. The script does not currently save
the numerical array or georeferencing metadata to disk. Image rows run from
north to south, and plot coordinates are relative to the sampled ROI center.

## Renderer

The rendering math follows the authors'
[PyTorch reference notebook](https://colab.research.google.com/drive/1qoclD7HJ3-o0O1R8cvV3PxLhoDCMsH8W?usp=sharing)
for [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting)
(Huang et al., SIGGRAPH 2024, DOI: 10.1145/3641519.3657428).

This implementation specializes their ray-surface intersections to horizontal,
isotropic disks and an exactly orthographic, top-down camera. This removes
quaternions, camera matrices, RGB channels, and depth-to-elevation conversion.
It retains Gaussian evaluation, front-to-back alpha compositing, and
coverage-normalized elevation. It uses a three-sigma cutoff rather than
the notebook's one-sigma visualization cutoff. For a minimal interpretation,
it omits the notebook's low-pass filter: `DISK_RADIUS` directly controls the
Gaussian standard deviation, with no minimum pixel footprint. Small disks
can consequently leave gaps or alias at coarse resolutions.

Elevation is accumulated directly as weighted Z, without a reference-height
offset. Float32 rendering introduces rounding error; focused tests check
agreement with a float64 reference within 1 mm at terrain-scale elevations.

Each row first selects nearby surfels, then each pixel selects candidates by X.
Gaussian evaluation and compositing run separately for that pixel, avoiding an
all-pixels-by-all-points tensor. Candidate surfels retain their depth ordering.
The renderer returns only the height array. Coverage is a temporary scalar
per pixel, used for normalization and the 0.1 opacity threshold; no separate
coverage map is stored. Uncovered pixels are NaN; image rows run north to south.
This is a fixed-surfel height-map renderer, not the complete trained 2DGS
pipeline or a bit-for-bit replacement for `gsplat`. Alpha compositing favors
upper surfaces, including vegetation, rather than identifying bare terrain.
