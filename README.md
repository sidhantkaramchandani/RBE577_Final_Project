## Setup and run

Use Python 3.12.1. Place `Hawaii_points.laz` in this directory; the dataset
is not included in Git. Input coordinates must be in metres.

```sh
python -m pip install -r requirements.txt
python main.py
```

Output: `height_map.png`. The numerical height array is returned by
`render_height_map`, but is not saved to disk. Uncovered pixels are NaN.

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
- `main.py` currently uses `load_crop(LAZ_PATH, seed=42)` for a repeatable ROI.

# LAZ to 2DGS height map

The input Hawaii LiDAR point cloud covers an area much larger than the crop
region of interest (ROI). The pipeline selects a random 500 m x 500 m crop from
that cloud and renders it as a 500 x 500 elevation grid using pixel-by-pixel
PyTorch Gaussian splatting on CPU.

## Candidate landing-zone centers

With the current settings, the pipeline samples 30 m radius (60 m diameter)
circles. Circle centers are sampled every 10m from the ROI (height map). 
Each circle must fit within the height map and pass slope, RMS roughness, 
and maximum-residual checks. Circles with missing elevations are rejected.

`landing_zone_search.py` returns the retained `(row, column)` centers and their
measured metrics. `main.py` prints how many candidates were kept and rejected.
For each retained circle, it also reports the original LiDAR point count inside
the circle and its average density in points/m^2.

These are exploratory geometric checks, not a guarantee of landing safety.
See the final report for implementation details, limitations, and experimental evidence.

## Method

Adapted from the authors' [2DGS PyTorch reference](https://colab.research.google.com/drive/1qoclD7HJ3-o0O1R8cvV3PxLhoDCMsH8W?usp=sharing).
Uses fixed horizontal disks, top-down alpha compositing, and no low-pass filter.
This is not the full trained 2DGS pipeline; upper surfaces may include vegetation.
No GPU or `gsplat` is required.
