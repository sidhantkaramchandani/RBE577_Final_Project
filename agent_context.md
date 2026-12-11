# Project handoff

**Updated:** 2026-12-11

**Repository:** sidhantkaramchandani/RBE577_Final_Project

This file is tracked in Git and serves as a handoff for the project. It explains
what currently works, how the methods work, and which questions remain open.
It is updated manually, so inspect the current code before making changes.

## 1. Project at a glance

The project has two main goals:

1. Crop a 500 m x 500 m region from a large Hawaii LAZ point cloud and use
   2D Gaussian splatting to produce an elevation map.
2. Screen 30 m **radius** circles (60 m diameter) for potential helicopter or
   quadrotor landing zones, with Black Hawk-scale assessment in mind.

2DGS is a project requirement, even though conventional LiDAR gridding could
produce a height map more simply.

**Working now:** the pipeline can load a random crop, render its elevation map
on CPU, and save a plot. It then samples potential landing-zone centers and
fits a plane inside each circle. Candidates are screened for slope, RMS
roughness, and maximum absolute residual.

**Current screening limits:** the fitted plane may have at most 2 degrees of
slope, and RMS roughness may be at most 0.10 m. The user chose the roughness
limit after comparing 0.05, 0.10, and 0.20 m on one real crop. Section 5 records
that comparison.

**Obstacle/depression screening:** each elevation sample must also be within
0.30 m of the same fitted plane. This maximum-absolute-residual check catches
individual deviations that could be diluted in the RMS average. The user chose
0.30 m as a starting point alongside the 0.10 m RMS limit.

The residual thresholds are exploratory, not validated safety limits. They can
currently be changed by editing constants in `global_params.py`; a separate configuration
interface is deferred.

**Still to design:** absolute elevation criteria and overall suitability scoring.
Passing the current checks does not certify a landing zone. Terrain material
and disallowed-location assessment are project-wide limitations deferred to
future projects, not part of the geometric obstacle check.

## 2. Running the project and finding the code

### Setup and execution

Use Python 3.12.1 and place `Hawaii_points.laz` beside `main.py`. The dataset is
not tracked in Git.

```sh
python -m pip install -r requirements.txt
python main.py
```

The interpreter used for validation was `/usr/local/bin/python3`; do not assume
another environment has the same installed versions.

[requirements.txt](./requirements.txt) records Python 3.12.1 in a comment; pip
does not install Python itself. Its direct dependency pins were verified in the
working interpreter:

```text
laspy==2.7.0
lazrs==0.9.0
numpy==1.26.4
torch==2.15.0
matplotlib==3.8.2
```

These are direct pins, not a complete transitive dependency lock.

### File responsibilities

| File | Responsibility |
| --- | --- |
| [global_params.py](./global_params.py) | Defines the shared crop, Gaussian, circle, and screening settings. |
| [main.py](./main.py) | Runs the pipeline and plots the map. |
| [laz_to_2dgs_heightmap.py](./laz_to_2dgs_heightmap.py) | Loads crops and renders elevations; has no executable entry point. |
| [landing_zone_search.py](./landing_zone_search.py) | Samples and filters centers, then measures their LiDAR point support. |
| [README.md](./README.md) | Concise setup, settings, output, filtering, and method caveats. |

### Settings and pipeline flow

Edit `global_params.py` to change the shared settings:

- `LIDAR_CROP_SIZE = 500.0` metres.
- `GAUSS_DISK_RADIUS = 0.5` metres, the Gaussian standard deviation.

- `LZ_RADIUS_METRES = 30`, shared by candidate sampling and filtering.
  This must be a positive integer in metres.
- `MAX_SLOPE_DEGREES = 2.0`.
- `MAX_ROUGHNESS_METRES = 0.10`.
- `MAX_RESIDUAL_METRES = 0.30`.

The landing-zone radius and screening limits are checked inline when
`global_params.py` is imported. Height-map and center-array checks remain in the
filter. Custom radius or threshold arguments passed directly to the filter are
the caller's responsibility; only the configured globals receive these checks.

Both processing modules import the settings they use from this file. Crop size
and Gaussian radius are captured in the loader and renderer's function defaults
when the module is imported. Restart the program after editing settings, or
pass explicit arguments when calling these functions with different values.

`LAZ_PATH` remains in `main.py`. It locates `Hawaii_points.laz` beside the entry
point, independently of the shell's working directory.

The pipeline currently loads the reproducible `seed=42` crop and prints its
center and point count. It renders the elevation map and saves the plot before
screening any landing zones.

Next, it samples candidate centers and calls `filter_landing_zone_centers`,
passing `LZ_RADIUS_METRES` to both functions so their circles use the same
radius. All three screening limits are also passed explicitly. The returned arrays are unpacked
as `landing_zones, slopes_degrees, roughness_metres, max_residuals_metres`.

The final summary reports how many centers were kept and how many were rejected
for missing data or a failed geometric check. It then prints each retained
center's LiDAR point count and average point density. Geometric metrics and
separate rejection counts for each criterion are not printed.

`plot_height_map()` handles all plotting, saving, and cleanup. It uses a terrain
colormap, an elevation colorbar, relative easting/northing axes, an 8 x 8 inch
figure, tight layout, and 200 dpi output to `height_map.png`. The current plot
shows the elevation map only; it does not overlay candidate circles.

## 3. How the algorithms work

### 3.1 Input data and crop loading

The input file is approximately 391 MB. Its header reported:

| Property | Value |
| --- | --- |
| Point count | 135,850,568 |
| XYZ minimum | `[258000, 2145964, 425.77]` |
| XYZ maximum | `[264034.99, 2151460.55, 1760.76]` |
| CRS | EPSG:32605, WGS 84 / UTM zone 5N |

XY units were checked as metres. Z is treated as real-world elevation in metres,
but its vertical datum has not been independently validated.

Stored raw coordinates are `int32` with scale 0.01. Laspy's scaled x/y/z values
are `float64` and include fractional metres. A LiDAR point is an XYZ sample,
not a one-square-metre cell; density and multiple returns vary by location.

**Function:** `load_crop(path, crop_size=LIDAR_CROP_SIZE, chunk_size=1_000_000, seed=None)`

The loader checks for positive crop and chunk sizes, then finds the range of
crop centers that fits inside the point cloud's XY bounding box:

```text
lower = header XY minima + crop_size / 2
upper = header XY maxima - crop_size / 2
```

If the crop cannot fit within those bounds, the loader raises an error.
Otherwise, `np.random.default_rng(seed).uniform(lower, upper)` chooses a center.
The loader's default `seed=None` gives a fresh location on each call.
For now, `main.py` explicitly passes `seed=42` to revisit the crop used in the
reproducible experiments.

The file is streamed in chunks. Every chunk's X/Y values are shifted by the same
ROI center for numerical stability, while Z is left unchanged. Points are kept
when both `abs(x) <= crop_size/2` and `abs(y) <= crop_size/2`, including the crop
boundary. The result is an `(N, 3)` float64 XYZ array and the real-world XY center.

An empty crop raises an error containing its center; there is no silent retry.
Chunk size controls records read at once, not the crop's spatial dimensions.

### 3.2 Gaussian height-map rendering

**Function:** `render_height_map(cropped_lidar_points, crop_size=LIDAR_CROP_SIZE, radius=GAUSS_DISK_RADIUS)`

The renderer specializes the authors' reference ray-surface and
alpha-compositing math to fixed, horizontal, isotropic disks under an exactly
orthographic top-down camera. This removes the need for quaternion/rotation
matrices, camera matrices, RGB channels, and depth-to-elevation conversion.
Section 7 explains the platform choice and lists sources.

#### Grid and input preparation

Rendering uses `@torch.no_grad()` and runs on CPU without training or gradients.
Input points are converted to `float32`, regardless of their NumPy precision.
The function validates a positive whole-metre crop size, a finite positive
Gaussian radius, a nonempty `(N, 3)` array, and finite coordinates.

Points are sorted by descending Z so higher surfaces, which are closer to the
camera, are composited first. The output starts as an all-NaN array.

Each pixel represents 1 m x 1 m:

```python
grid_size = int(crop_size)
xs = arange(grid_size) + 0.5 - crop_size / 2
ys = -xs
```

Thus a 500 m crop produces a 500 x 500 map. Coordinates refer to pixel centers;
rows run north to south.

#### Selecting nearby Gaussians

The chosen cutoff is three standard deviations:

```python
cutoff_sigma = 3
cutoff = cutoff_sigma * radius
```

For each row, the renderer first selects points satisfying
`abs(point_y - row_y) <= cutoff`. For each pixel in that row, it further selects
points satisfying `abs(point_x - pixel_x) <= cutoff`. Both steps preserve the
descending-Z order.

With radius 0.5 m, this selects a 3 m x 3 m square of candidate centers around
the pixel. The radial test below restricts actual contributions to a 1.5 m
circle. Only nearby Gaussians are evaluated, not the entire cloud, and one
Gaussian may contribute to several neighboring pixels.

#### Computing opacity and elevation

For each candidate:

```python
d2 = ((candidate_xy - pixel_xy) / radius).square().sum(-1)
alpha = 0.95 * exp(-0.5*d2) * (d2 < cutoff_sigma**2)
```

`d2` is dimensionless squared distance in standard-deviation units. Comparing it
with `3**2` avoids a square root. Comparing it with `cutoff**2` instead would mix
units, because cutoff is measured in metres. Peak opacity 0.95 and the
three-sigma cutoff are chosen settings.

Depth-ordered alpha compositing determines each candidate's visible weight:

```python
remaining = cat([1], 1-alpha).cumprod(0)
weights = remaining[:-1] * alpha
pixel_coverage = 1 - remaining[-1]
```

`remaining[:-1]` is visibility before each surface; the final entry is
transparency after all surfaces. If `pixel_coverage >= 0.1`, elevation is:

```python
height = sum(candidate_z * weights) / pixel_coverage
```

Otherwise the pixel stays NaN. Dividing by coverage prevents a downward bias in
elevation.

For example, `Z=[20,10]` and `alpha=[0.8,0.5]` give weights
`[0.8,0.1]`, coverage 0.9, and elevation 18.8889 m. This is neither a simple
average nor a maximum.

Coverage is only a temporary scalar; no coverage array is stored or returned.
The function returns only the NumPy height array.

There is no low-pass/minimum-footprint filter or automatic Gaussian widening.
Radius directly controls standard deviation. Our cutoff is three sigma, while
the notebook's demo uses one sigma for visualization. Z is accumulated directly,
without subtracting a reference elevation.

### 3.3 Sampling candidate centers

**Function:** `sample_candidate_centers(height_map, radius, spacing=10)`

The sampler assumes 1 m pixels and places centers on a regular 10 m grid.
Circles must fit within the map; touching its boundary is allowed.

It returns an `(N, 2)` integer array of `(row, column)` indices, or `(0, 2)` when
no centers fit. The default 500 x 500 map gives 1,936 centers at indices
30, 40, ..., 460 along each axis.

The map must be nonempty and two-dimensional. Radius must be a positive
integer, and spacing a positive whole number of metres. Sampling checks bounds,
not terrain metrics or obstacles.

### 3.4 Fitting each circle's plane and checking slope

**Function:**

```python
filter_landing_zone_centers(
    height_map, centers, max_roughness, max_residual, radius, max_slope
)
```

All parameters must be supplied explicitly. The function expects centers from
the sampler with the same radius. It returns
four aligned arrays:

```python
valid_centers, slopes_degrees, roughness_metres, max_residuals_metres
```

Only centers passing all three metric limits are retained. Their measured
angles, RMS values, and maximum absolute residuals are returned in the same
order as the centers, so each array entry describes the same circle.

The center array has shape `(N, 2)`, and each metric array has shape `(N,)`.
These shapes also apply when no centers pass. The metrics are physical
measurements, not normalized suitability scores.

#### Selecting the circle

`rows, cols = np.indices(height_map.shape)` is created once. Each center then
uses a vectorized distance mask over the full map.

For a point $(x,y)$, center $(h,k)$, and radius $r$:

$$
d^2 = (x-h)^2 + (y-k)^2
$$

A point is inside when $d^2 < r^2$, on the boundary when $d^2 = r^2$, and outside
when $d^2 > r^2$. Both the interior and boundary are included:

$$
(x-h)^2 + (y-k)^2 \leq r^2
$$

```python
inside = (cols - col)**2 + (rows - row)**2 <= radius**2
```

Here `(x, y)` corresponds to `(cols, rows)`, and `(h, k)` to `(col, row)`.
The selected inputs are:

```python
x = cols[inside]
y = rows[inside]
z = height_map[inside]
```

#### Least-squares plane

Fit the plane:

$$
\hat z_i = ax_i + by_i + c
$$

by minimizing the sum of squared vertical errors:

$$
\sum_{i=1}^{N}[z_i - (ax_i + by_i + c)]^2
$$

The design matrix has rows $[x_i,y_i,1]$. The third column contains ones so that
the fit can solve for the intercept $c$, as well as the rise/run coefficients
$a$ and $b$. In code, it is constructed as:

```python
data_points = np.column_stack((x, y, np.ones(len(z))))
```

`np.linalg.lstsq(data_points, z, rcond=None)` then fits the plane. Multiplying a
row `[x_i, y_i, 1]` by the coefficients `[a, b, c]` gives $ax_i + by_i + c$,
which is the predicted elevation at that sample.

X/Y are absolute column/row indices at 1 m spacing, not center-relative
coordinates. Consequently, $c$ is the plane height at the coordinate origin,
not at the candidate center.

#### Slope check

The plane's steepest rise/run and angle are:

$$
S = \sqrt{a^2+b^2}
$$

$$
\theta_{\mathrm{deg}} = \frac{180}{\pi}\arctan(S)
$$

`filter_by_slope(coefficients, max_slope)` returns `(passes, slope_degrees)`.
A center passes when its angle is at most `max_slope`. The entry point uses the
assignment's 2-degree limit. This formula accounts for tilt in any direction:
swapping X/Y only swaps $a$ and $b$, leaving the slope magnitude unchanged.

Each plane is fitted once. If slope passes, the same fit is used for roughness
and then maximum absolute residual. A failure skips the remaining checks for
that circle. All three checks use `<=` with no numerical tolerance.

### 3.5 Checking RMS roughness

Roughness measures departure from the fitted plane, separating overall tilt
from unevenness. For $N$ samples, define the vertical error:

$$
r_i = z_i - \hat z_i
$$

Its root-mean-square value is:

$$
R = \sqrt{\frac{1}{N}\sum_{i=1}^{N}r_i^2}
$$

$R$ is in metres. A perfectly planar surface has zero roughness regardless of
tilt. Squaring prevents positive and negative errors from cancelling and gives
larger deviations more weight.

`filter_by_roughness(residuals, num_points, max_roughness)` returns
`(passes, RMS_metres)`. It accepts a center when $R \leq R_{\max}$.
A lower limit requires a more planar surface; a higher limit permits more
unevenness. The current limit is 0.10 m, chosen after the experiment in Section 5.

#### Using NumPy's returned residual sum

`lstsq` returns `(coefficients, residuals, rank, singular_values)`. For a 1D
height vector and a full-rank, overdetermined plane fit, `residuals` is a
one-element array containing the **sum of squared residuals (SSE)**.
The implementation uses this directly:

```python
roughness = np.sqrt(residuals[0] / num_points)
```

NumPy returns an empty residual array if rank is below 3 or $N \leq 3$.
The helper raises `ValueError` if SSE is not a one-element array or the sample
count is not positive; an empty result must not become zero roughness.
`max_roughness` must be finite and nonnegative.

Reference: [NumPy lstsq](https://numpy.org/doc/1.26/reference/generated/numpy.linalg.lstsq.html).

### 3.6 Maximum absolute residual

Reuse each circle's existing least-squares plane. For every sample, calculate
the signed vertical residual:

$$
r_i = z_i - (ax_i + by_i + c)
$$

A positive residual is a protrusion above the plane; a negative residual is a
depression below it. Take the largest absolute residual:

$$
M = \max_{i=1,\ldots,N}|r_i|
$$

The check passes when:

$$
M \leq M_{\max}
$$

Both $M$ and its threshold $M_{\max}$ are measured in metres. The threshold must
be finite and nonnegative. Set `MAX_RESIDUAL_METRES` in `global_params.py` to change the
current exploratory limit of 0.30 m.

A lower threshold rejects smaller protrusions and depressions, while a higher
threshold tolerates larger ones. Taking the absolute value applies the same
limit above and below the plane.

Unlike RMS, this maximum cannot dilute an individual large deviation by
averaging over other samples. Slope measures overall tilt, RMS measures
aggregate departure from the plane, and this check bounds each sample's
departure. It does not measure height above independently identified ground.

After slope and RMS pass, the implementation calculates each sample's residual:

```python
point_residuals = z - data_points @ coefficients
```

The matrix multiplication predicts one elevation per sample using the existing
plane. Subtracting those predictions from `z` gives the signed vertical errors.
There is no second plane fit.

`filter_by_max_residual(point_residuals, max_residual)` returns
`(passes, maximum_absolute_metres)`. This helper needs the individual errors,
because NumPy's returned SSE alone cannot tell us the largest absolute error.

### 3.7 LiDAR support for retained circles

After geometric filtering, `measure_lidar_support(cropped_lidar_points,
landing_zone_centers, crop_size, radius)` counts the original LiDAR samples
inside each retained circle. It
returns two aligned arrays: integer point counts and densities in points/m^2.
This is a measurement of support, not another filter.

The point cloud uses XY coordinates relative to the crop center, while the
height map uses row and column indices. The circle center is converted back
to the renderer's pixel-center coordinates:

```python
x = col + 0.5 - crop_size / 2
y = crop_size / 2 - row - 0.5
```

The half-pixel offset locates the center of the selected pixel. The reversed
Y direction accounts for image rows running from north to south. Points are
counted when their squared XY distance from this center is at most `radius**2`,
including the boundary. Average density is the count divided by the circle's
physical area, `pi * radius**2`.

For a 500 m crop, the left edge is at X = -250 m and the top edge is at
Y = +250 m. A center at row 240, column 400 is therefore at
`x = -250 + 400 + 0.5 = 150.5 m` and
`y = 250 - 240 - 0.5 = 9.5 m`. These are two ways of describing the same
location: image indices versus metres relative to the crop center.

The renderer uses this same direction of conversion. It starts with pixel
indices and places those pixels in physical XY coordinates before evaluating
nearby LiDAR points. It does not use this formula to convert LiDAR coordinates
into image indices. The inverse X conversion would be
`col = x - 0.5 + crop_size / 2`, but that is not the direction needed here.
Pixel centers span -249.5 to +249.5 m; the original cropped LiDAR coordinates
can extend to the crop edges at -250 and +250 m.

All stored returns count, including multiple returns at the same XY position.
Points outside the circle do not count even if their Gaussians contribute to
its rendered pixels. Density is not Gaussian opacity, a count of independent
laser pulses, or a ground-only measurement. A high average also does not
guarantee that points are distributed evenly throughout the circle.

Complete height-map coverage does not imply equal LiDAR density. The map has
regular 1 m pixels, but the original measurements are irregularly distributed.
Two equal-area circles can therefore have valid elevations throughout and
still contain different numbers of LiDAR returns.

This helper assumes valid cropped points and retained centers from the
pipeline; it does not perform its own input validation.

### 3.8 Decisions still open

- The exploratory maximum-absolute-residual threshold still needs empirical evaluation.
- Absolute elevation criteria and overall suitability scoring are not designed.
- Neighboring-residual differences were mentioned as a possible extension if
  RMS proves insufficient, but are not chosen or implemented.

Explicit geometric checks are preferred initially because they need no training
data and make threshold effects easy to explain.

## 4. Limitations and report follow-up

Preserve these caveats in the final report.

### Screening is not landing-safety certification

Retained centers pass slope, roughness, and maximum-absolute-residual limits
only. Full obstacle clearance, aircraft footprint, and other criteria remain.
Neither a height map nor high Gaussian opacity establishes landing safety.

The assignment specifies 0-2 degrees of slope. Raising this to 10-15 degrees
changes the criterion; it is not simply noise tolerance. Aircraft-safe limits
have not been established, and there is no measured count of fully qualified
landing zones in the real terrain.

### Project-wide scope: terrain material and disallowed locations

Terrain material, load-bearing capacity, and location permissions/restrictions
are limitations of the entire project, not just the obstacle algorithm.
A flat rooftop or another disallowed site could pass every geometric check.
Height-map geometry alone cannot establish that a surface is suitable or
permitted for landing.

These assessments are outside the current project's scope and should be
explored in future projects, potentially using surface/semantic classification,
additional sensor data, and land-use or exclusion maps.

### Sampling and incomplete coverage

Random crops are uniform within the cloud's XY bounding box, not among points
or guaranteed surveyed terrain. Past renders ranged from about 19% to
effectively full coverage. Entirely nonfinite maps fail at the map level;
candidate screening rejects a circle if any elevation inside or on its
boundary is nonfinite (NaN or infinity), before fitting a plane.

A regular 10 m center grid is not exhaustive and can miss viable locations
between sampled positions.

### Reconstruction and obstacle visibility

This is a simplified fixed-surfel renderer, not the full trained 2DGS
reconstruction pipeline, an exact copy of the reference notebook, or a gsplat
replica.

Gaussian interpolation and compositing add no measurements. They can spread,
attenuate, or obscure sampled obstacle detail. Small or narrow hazards may be
missed on the 1 m grid, and a smooth-looking map is not proof of obstacle
clearance. Upper surfaces may be vegetation, roofs, or obstacles rather than
ground. No classification filtering or ground extraction exists.

`GAUSS_DISK_RADIUS=0.5` came from the starter, not dataset calibration or the authors.
It is a standard deviation, not a hard disk radius: strength relative to peak
is approximately 61% at 0.5 m and 14% at 1 m; contributions stop at 1.5 m.
Fixed horizontal disks differ from trained 2DGS's optimized scales,
orientations, positions, and opacity. Small disks may alias or leave gaps
without a minimum-footprint filter.

The 0.5 m Gaussian scale and 1 m grid are coarse-screening starting points, not
validated safety settings. Reducing scale alone cannot resolve sub-metre
hazards on a 1 m grid. Unmeasured rocks, stumps, and wires cannot be recovered
by rasterization, and sub-metre hazards can matter even for large aircraft.
Gaussian coverage is opacity, not point density or calibrated confidence.

### What plane slope and RMS do not measure

Plane slope measures overall tilt, not the maximum local steepness. Steep
patches can average out, and large obstacles or outliers can bias the plane.
A maximum-neighbor slope check was discussed but not chosen: at 1 m spacing,
2 degrees allows only about 3.5 cm of height change and mixes tilt, noise,
bumps, and obstacles. Plane fitting separates tilt from deviations.

RMS measures departure from a plane, not specifically fine-scale texture.
A broad, gently curved mound can score rough even without a sharp obstacle.
It also does not describe where the deviations occur: rearranging the same
residual values spatially leaves RMS unchanged.

Squared residuals emphasize outliers. Measurement noise and reconstruction
artifacts also affect roughness. Thresholds need evaluation on actual candidate
regions; exploratory values are not safety recommendations.

### Limitations of the maximum-absolute-residual check

The same limit is applied to protrusions and depressions, although their
physical effects on an aircraft can differ. There are also several reasons
that passing or failing this check may not reflect a real obstacle:

- One noisy sample or reconstruction artifact can reject an entire circle.
- The reference plane can be biased by large or widespread obstacles.
- The maximum does not describe the shape, spatial extent, or arrangement of
  deviations. Broad curvature can also exceed the threshold.
- Only hazards preserved in the sampled height map can be detected. The
  reconstruction and resolution limitations above still apply.

### Numerical precision, output, and runtime

- Verify the input vertical datum before interpreting absolute elevation
  limits operationally.
- Rendering converts data to float32 and accumulates Z directly, introducing
  rounding. Strict slope comparisons can reject mathematically exact-threshold
  planes because of numerical roundoff.
- Synthetic renderer agreement within 1 mm is not measured real-terrain
  accuracy. Synthetic or sampled timings are not full-pipeline guarantees.
- Output is a PNG plus an in-memory elevation array, not a saved numerical
  grid, GeoTIFF/georeferenced output, or coverage array. Plot extent uses the
  default `LIDAR_CROP_SIZE`, not arbitrary input-array dimensions.
- LAZ loading scans the full file without a spatial index. Chunk records need
  not be spatially contiguous. Smaller chunks reduce temporary memory, not
  retained crop size, and do not necessarily improve speed.
- Full-map circle masks trade speed for readability. Evaluating all 250,000
  pixels against 2 million points simultaneously would need about 2 TB for
  just one float32 pair-distance array; do not introduce dense all-pairs work.

### Why not start with a DNN?

A DNN is feasible but likely unnecessary for initial geometric screening.
The main difficulty is obtaining trustworthy labels spanning terrain types,
hazards, missing data, and reconstruction artifacts.

Training on labels produced by the geometric checks would mostly approximate
rules already available directly, with less transparency. A DNN could later
help with semantic recognition using imagery or richer point-cloud features,
while explicit geometric constraints remain in place.

### Deferred improvements

These are not requests for immediate implementation:

- Evaluate RMS and the exploratory 0.30 m maximum-absolute-residual threshold
  across more real terrain, and discuss elevation criteria.
- Refine promising regions with finer grids, Gaussian scales informed by
  sampling density, and raw-point/local-maximum checks. Possible experiments
  include 0.25 m pixels and 0.1-0.25 m Gaussian scales; these are illustrative
  research settings, not validated safety recommendations.
- Compare against conventional LiDAR gridding for accuracy, geometry
  preservation, missing coverage, runtime, and memory.

The report should explain nearby Gaussian neighborhoods, two-stage XY
selection, overlap across pixels, descending-Z compositing, coverage
normalization, plane slope, RMS roughness, and maximum absolute
residual, together with the caveats above. Distinguish implemented methods
from plans.

## 5. Validation and experimental evidence

### Full-pipeline runs: 2026-12-11

The first two attempts did not produce candidates: the first random crop
contained no LiDAR points, and none of the second crop's centers survived the
filters. A subsequent full run with `seed=42` retained 44 of 1,936 candidates.
All printed output was preserved, and the current PNG is from the seeded run.

### Threshold experiments and validation

Three RMS limits were compared on the same reproducible `seed=42` crop.
The crop contained 1,530,094 points and produced a fully covered height map.
Of its 1,936 candidate centers, 1,872 passed the slope check before RMS was
applied.

| RMS limit | Centers retained after slope and RMS |
| --- | ---: |
| 0.05 m | 0 |
| 0.10 m | 245 |
| 0.20 m | 801 |

After reviewing this comparison, the user chose **0.10 m for now**. Only that
limit is used by the program; the others were experimental comparison values.

A couple of maximum-residual limits were also considered for obstacle and
depression screening. The user chose **0.30 m** as a starting point alongside
the 0.10 m RMS limit. On the same crop, this check rejected another 201 centers,
leaving 44 candidates. These choices remain exploratory: results from one crop
do not establish safe limits for other terrain or for an aircraft.

Temporary checks covered crop loading, rendering, sampling, and the three
geometric filters. They exercised synthetic planes, circle boundaries, missing
data, and invalid inputs. Renderer results agreed with a float64 reference
within 1 mm on constructed cases, and the reported terrain metrics matched
independent calculations.

The obstacle implementation passed nine focused tests. In particular, isolated
protrusions and depressions could pass RMS but fail the maximum check. The
tests also confirmed inclusive threshold comparisons, aligned output arrays,
one plane fit per finite circle, and correct entry-point wiring. No persistent
test suite was added.

LiDAR support passed eight focused checks, including coordinate conversion,
boundary inclusion, multiple returns, and per-circle reporting. A full
`seed=42` run still retained 44 circles. Their counts were independently
verified and ranged from 15,367 to 26,197 points, or 5.43-9.27 points/m^2.

### Sampled performance measurements

One full-map-mask run processed 1,936 synthetic candidates in 2.298 s.

A separate renderer benchmark used three rows from a 1.53-million-point ROI:

| Device | Rows together | Pixel by pixel | Relative slowdown |
| --- | ---: | ---: | ---: |
| CPU | 0.076 s | 0.134 s | About 1.8x |
| MPS | 0.032 s | 1.026 s | About 32x |

These sampled measurements are not full-pipeline performance guarantees.

## 6. Project working preferences

- Favor simple, readable code with minimal unnecessary parameters or
  calculations. Explanatory comments were requested for the renderer.
- Keep the README short.
- Explain units, array shapes, Gaussian opacity versus final compositing
  weights, and algorithm assumptions clearly. The user is reviewing and
  learning the code step by step.
- Use `$` and `$$` delimiters for math in explanations.
- Do not remove necessary mathematical normalization just to shorten code.
- No persistent test suite exists. Use focused temporary/in-memory checks and
  real pipeline runs when changing behavior.
- Keep this handoff focused on current state, methodology, rationale,
  limitations, and report-relevant evidence rather than routine development
  history.
- Favor natural paragraphs and step-by-step explanations in this handoff.
  Remove repetition when it adds nothing, but do not pack explanations into
  dense sentences or replace readable prose with shorthand to reduce length.
- Do not implement deferred improvements without a new request.

These are project-local preferences, not rules for unrelated repositories.

## 7. Platform rationale and references

On Mac, MPS was available, but the installed gsplat 2DGS renderer used compiled
CUDA kernels and could not run on MPS or CPU. A Python API does not guarantee
kernel portability. This motivated a portable PyTorch renderer based on the
authors' math rather than the compiled CUDA rasterizer.

The authors' reference notebook implements PyTorch rendering math, not gsplat
calls, although it credits gsplat. It hard-codes CUDA allocations and evaluates
dense pixel/surfel pairs. Our specialized implementation instead runs pixel by
pixel on CPU for simplicity.

Trained 2DGS initializes scales from neighbor distances, then optimizes two
in-plane scales, orientations, positions, and opacity. The educational notebook
ties synthetic scales to point spacing. Our fixed horizontal disks and single
scale are deliberate simplifications, not equivalent training.

- Huang et al., "2D Gaussian Splatting for Geometrically Accurate Radiance
  Fields", SIGGRAPH 2024,
  [DOI 10.1145/3641519.3657428](https://doi.org/10.1145/3641519.3657428).
- [CUDA surfel rasterizer](https://github.com/hbb1/diff-surfel-rasterization).
- [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting).
- [Authors' PyTorch reference notebook](https://colab.research.google.com/drive/1qoclD7HJ3-o0O1R8cvV3PxLhoDCMsH8W?usp=sharing).
