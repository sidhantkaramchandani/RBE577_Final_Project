# LiDAR height mapping and landing-zone screening

The project has two parts:

1. **Generate an elevation map.** Select a 500 m x 500 m region of interest
   (ROI) from a much larger Hawaii LiDAR point cloud. Render the crop as a
   500 x 500 height map using simplified 2D Gaussian splatting on CPU.
2. **Screen potential landing zones.** Test 30 m radius (60 m diameter) circles,
   with candidate centers spaced 10 m apart along each axis. Reject circles
   that extend beyond the map, contain missing elevations, or fail the
   elevation, slope, RMS roughness, or maximum-residual limits. For each
   retained circle, report the original LiDAR point count and average density.

These are exploratory geometric checks, not a guarantee of landing safety.
See the final report for implementation details, limitations, and experimental
evidence.

## Setup and run

Use Python 3.12.1. Place `Hawaii_points.laz` in this directory; the dataset
is not included in Git due to size. Input coordinates must be in metres.

```sh
python -m pip install -r requirements.txt
python main.py
```

Running the command above is a quicker, summarized run.
The main pipeline saves `height_map.png` and prints how many candidate centers were
kept and rejected, followed by each retained center's LiDAR point count and
density in points/m^2. The numerical height map, retained centers, and geometric
metrics remain in memory; they are not saved to disk. Uncovered pixels are NaN.

```sh
python make_figures.py
```

This second command is more useful for a comprehensive report:
It runs the same pipeline from above, but generates the report figures and tables for four
regions (seeds 42, 151, 49, 117). It saves the point clouds, height maps, slope,
roughness and obstacle maps, landing-zone overlays, per-landing-zone CSVs and
threshold comparisons to `figures/`.

Figures are saved as PNGs; no plot windows open. The first run can take a few
minutes per region. Crops and numerical height maps are cached in
`figures/cache/` for faster reruns. Delete that cache directory before rerunning
if you change the input dataset, crop size, Gaussian radius, or region seeds.

## Settings

Edit `global_params.py` to change the shared pipeline settings.
`main.py` handles running and plotting; `laz_to_2dgs_heightmap.py` contains
`load_crop` and `render_height_map`.

- `LIDAR_CROP_SIZE = 500.0`: ROI size in metres; pixels are always 1 m x 1 m.
- `GAUSS_DISK_RADIUS = 0.5`: Gaussian standard deviation in metres.
- `LZ_RADIUS_METRES = 30`: landing-zone radius, shared by
  candidate sampling and filtering. Must be a positive integer in metres.
- `MAX_SLOPE_DEGREES = 2.0`: maximum candidate plane slope.
- `MAX_ROUGHNESS_METRES = 0.10`: current RMS roughness limit.
- `MAX_RESIDUAL_METRES = 0.30`: exploratory obstacle/depression limit.
- `MIN_ELEVATION_METRES = 0.0` and `MAX_ELEVATION_METRES = 3000.0`: allowed
  range for a candidate circle's mean elevation.
- `main.py` currently uses `load_crop(LAZ_PATH, seed=42)` for a repeatable ROI.

## Method

Adapted from the authors' [2DGS PyTorch reference](https://colab.research.google.com/drive/1qoclD7HJ3-o0O1R8cvV3PxLhoDCMsH8W?usp=sharing).
Uses fixed horizontal disks, top-down alpha compositing, and no low-pass filter.
This is not the full trained 2DGS pipeline; upper surfaces may include vegetation.
No GPU or `gsplat` is required.
