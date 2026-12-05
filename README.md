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

The requirements include `lazrs` for LAZ decompression. Python's version is
recorded as a comment; Python must be installed separately.

## Running

```sh
python laz_to_2dgs_heightmap.py
python -m unittest discover -s tests
```

Device selection prefers Apple Metal/MPS, then CUDA, then CPU. To explicitly
render on CPU, pass `device="cpu"` to `render_height_map`.

Input XY coordinates must be projected in metres, and Z must be elevation in
metres. The supplied cloud uses EPSG:32605 (UTM zone 5N). Each run samples an
ROI center uniformly from the header's XY bounds, keeping the entire square
inside those bounds. Use `load_crop(LAZ_PATH, seed=42)` to repeat a location.
Bounding boxes can contain gaps: an empty crop raises an explicit error rather
than silently choosing another location. Only cropped points are retained in
memory. Adjust `CROP_SIZE`,
`IMG_RES`, and `DISK_RADIUS` at the top of the script.

LiDAR points are XYZ samples, not square-metre cells. The 500 m square covers
250,000 square metres, but its point count depends on sampling density and
multiple returns. `load_crop`'s `chunk_size` controls the number of file records
read at once, not the ROI area or output resolution. A smaller chunk lowers
temporary loading memory but does not reduce the retained crop or renderer
memory. Points in a file chunk need not be spatially contiguous.

## Renderer

The rendering math follows the authors'
[PyTorch reference notebook](https://colab.research.google.com/drive/1qoclD7HJ3-o0O1R8cvV3PxLhoDCMsH8W?usp=sharing)
for [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting)
(Huang et al., SIGGRAPH 2024, DOI: 10.1145/3641519.3657428).

This implementation specializes their ray-surface intersections to horizontal,
isotropic disks and an exactly orthographic, top-down camera. This removes
quaternions, camera matrices, RGB channels, and depth-to-elevation conversion.
It retains the low-pass footprint filter, front-to-back alpha compositing,
and coverage-normalized elevation. It uses a three-sigma cutoff rather than
the notebook's one-sigma visualization cutoff.

Tiles and depth-sorted point batches bound intermediate tensor memory.
Transparency carries across batches, so batching preserves occlusion.
Uncovered pixels are NaN; image rows run from north to south.
This is a fixed-surfel height-map renderer, not the complete trained 2DGS
pipeline or a bit-for-bit replacement for `gsplat`. Alpha compositing favors
upper surfaces, including vegetation, rather than identifying bare terrain.
