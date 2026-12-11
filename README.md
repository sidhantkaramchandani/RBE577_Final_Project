# LAZ to 2DGS height map

Randomly crops a 500 m x 500 m Hawaii LiDAR region and renders a 500 x 500
elevation grid using pixel-by-pixel PyTorch Gaussian splatting on CPU.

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
- In `main.py`, use `load_crop(LAZ_PATH, seed=42)` for a repeatable random ROI.

## Candidate landing-zone centers

`landing_zone_search.py` provides `sample_candidate_centers(height_map,
radius=30, spacing=10)`. It returns an `(N, 2)` array of `(row, column)`
pixel indices on a regular 10 m grid where a 30 m radius (60 m diameter)
circle fits within the map. The default 500 x 500 map yields 1,936 candidates.
It assumes 1 m pixels and checks boundaries only, not missing data or landing
suitability. No fitting pixel centers produces an empty `(0, 2)` array.
Radius must be a positive integer (not a float); spacing must be a positive
whole number of metres.

`filter_landing_zone_centers(height_map, centers, max_roughness, max_residual, radius,
max_slope)`
fits `z = a*x + b*y + c` to the pixel centers inside each circle using NumPy
least squares. Each center uses a vectorized distance mask over the full map.
All parameters are required. The pipeline explicitly passes `LZ_RADIUS_METRES`
and the screening limits defined in `global_params.py`.
It returns `(valid_centers, slopes_degrees, roughness_metres, max_residuals_metres)`:
aligned arrays containing only centers passing all three limits and their
measured metrics. Centers have shape `(N, 2)` and each metric has shape `(N,)`,
including empty results.
`filter_by_slope` checks `degrees(arctan(hypot(a, b)))`.
`filter_by_roughness` checks `sqrt(SSE / N)`, in metres, using the sum of squared
residuals (SSE) returned by the same least-squares fit and the sample count N.
`filter_by_max_residual` checks `max(abs(z - data_points @ coefficients))`,
in metres, against `max_residual` using `<=`. This bounds individual protrusions
and depressions relative to the same plane, which RMS alone can dilute.
The maximum-residual threshold must be finite and nonnegative.
Circles containing any nonfinite elevation are rejected.
The pipeline fits once per circle and prints kept/total rejection counts.
The RMS and maximum-residual thresholds are exploratory, not validated safety
limits. The maximum check only detects deviations preserved in the 1 m height
map; noise can reject circles and broad obstacles can bias the plane.
Passing these checks does not establish obstacle clearance or landing safety.

## Method

Adapted from the authors' [2DGS PyTorch reference](https://colab.research.google.com/drive/1qoclD7HJ3-o0O1R8cvV3PxLhoDCMsH8W?usp=sharing).
Uses fixed horizontal disks, top-down alpha compositing, and no low-pass filter.
This is not the full trained 2DGS pipeline; upper surfaces may include vegetation.
No GPU or `gsplat` is required.
