# Project handoff

**Updated:** 2026-12-10

**Repository:** sidhantkaramchandani/RBE577_Final_Project

This file is tracked in Git. It describes the project at this date; it is not
automatically synchronized with the code. Inspect current files before editing.

## 1. Project at a glance

The project has two main goals:

1. Crop a 500 m x 500 m region from a large Hawaii LAZ point cloud and use
   2D Gaussian splatting to produce an elevation map.
2. Screen 30 m **radius** circles (60 m diameter) for potential helicopter or
   quadrotor landing zones, with Black Hawk-scale assessment in mind.

2DGS is a project requirement, even though conventional LiDAR gridding could
produce a height map more simply.

**Working now:** random crop loading, CPU rendering, plotting, regularly sampled
candidate centers, least-squares plane fitting, slope filtering, RMS
roughness filtering, and maximum-absolute-residual obstacle/depression screening.

**Current screening limits:** 2 degrees of plane slope and 0.10 m RMS roughness.
The roughness limit was chosen after comparing 0.05, 0.10, and 0.20 m on one real
crop; see Section 5. It is an exploratory choice, not a validated safety limit.
Making it configurable is deferred.

**Obstacle/depression screening:** maximum absolute residual from the same
fitted plane, with an exploratory 0.30 m limit selected by the user as a starting
point alongside 0.10 m RMS. This is not a validated safety limit.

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
| [main.py](./main.py) | Runs the pipeline, holds screening settings, and plots the map. |
| [laz_to_2dgs_heightmap.py](./laz_to_2dgs_heightmap.py) | Loads crops and renders elevations; has no executable entry point. |
| [landing_zone_search.py](./landing_zone_search.py) | Samples centers, fits planes, and applies slope, roughness, and maximum-residual checks. |
| [README.md](./README.md) | Concise setup, settings, output, filtering, and method caveats. |

### Settings and pipeline flow

The processing module defines:

- `CROP_SIZE = 500.0` metres.
- `DISK_RADIUS = 0.5` metres, the Gaussian standard deviation.

These constants are captured in function defaults. Pass explicit arguments when
using different crop sizes or Gaussian scales. The module imports laspy, NumPy,
and PyTorch, but neither gsplat nor plotting dependencies.

The entry point defines:

- `LAZ_PATH`: `Hawaii_points.laz` beside `main.py`, independent of the shell's
  working directory.
- `MAX_SLOPE_DEGREES = 2.0`.
- `MAX_ROUGHNESS_METRES = 0.10`.
- `MAX_RESIDUAL_METRES = 0.30`.

The pipeline loads a random crop, prints its center and point count, renders the
map, and saves a plot. It then samples centers and calls
`filter_landing_zone_centers`, passing the three screening limits explicitly.
The returned arrays are unpacked as
`landing_zones, slopes_degrees, roughness_metres, max_residuals_metres`.

The summary reports how many centers were kept and the total rejected for
missing data, slope, roughness, or maximum residual. The three experimental RMS limits are not
three settings to keep in the program.

`plot_height_map()` handles all plotting, saving, and cleanup. It uses a terrain
colormap, an elevation colorbar, relative easting/northing axes, an 8 x 8 inch
figure, tight layout, and 200 dpi output to `height_map.png`.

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

**Function:** `load_crop(path, crop_size=CROP_SIZE, chunk_size=1_000_000, seed=None)`

The loader checks for positive crop and chunk sizes, then finds the range of
crop centers that fits inside the point cloud's XY bounding box:

```text
lower = header XY minima + crop_size / 2
upper = header XY maxima - crop_size / 2
```

It rejects a crop that cannot fit. Otherwise,
`np.random.default_rng(seed).uniform(lower, upper)` chooses a center.
The default `seed=None` gives a fresh location; `seed=42` is reproducible.

The file is streamed in chunks. Every chunk's X/Y values are shifted by the same
ROI center for numerical stability, while Z is left unchanged. Points are kept
when both `abs(x) <= crop_size/2` and `abs(y) <= crop_size/2`, including the crop
boundary. The result is an `(N, 3)` float64 XYZ array and the real-world XY center.

An empty crop raises an error containing its center; there is no silent retry.
Chunk size controls records read at once, not the crop's spatial dimensions.

### 3.2 Gaussian height-map rendering

**Function:** `render_height_map(points, crop_size=CROP_SIZE, radius=DISK_RADIUS)`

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
elevation. For example, `Z=[20,10]` and `alpha=[0.8,0.5]` give weights
`[0.8,0.1]`, coverage 0.9, and elevation 18.8889 m. This is neither a simple
average nor a maximum.

Coverage is only a temporary scalar; no coverage array is stored or returned.
The function returns only the NumPy height array.

There is no low-pass/minimum-footprint filter or automatic Gaussian widening.
Radius directly controls standard deviation. Our cutoff is three sigma, while
the notebook's demo uses one sigma for visualization. Z is accumulated directly,
without subtracting a reference elevation.

### 3.3 Sampling candidate centers

**Function:** `sample_candidate_centers(height_map, radius=30, spacing=10)`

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
    height_map, centers, max_roughness, max_residual, radius=30, max_slope=2.0
)
```

The function expects centers from the sampler with the same radius. It returns
four aligned arrays:

```python
valid_centers, slopes_degrees, roughness_metres, max_residuals_metres
```

Only centers passing all three metric limits are retained. Centers have shape
`(N, 2)` and each metric has shape `(N,)`, including empty results. The metric
arrays contain actual angles, RMS values, and maximum absolute residuals, not
normalized suitability scores.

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

The design matrix has rows $[x_i,y_i,1]$. The column of ones lets the fit solve
for intercept $c$ alongside the two rise/run coefficients, $a$ and $b$.
`np.linalg.lstsq(data_points, z, rcond=None)` fits the plane.

X/Y are absolute column/row indices at 1 m spacing, not center-relative
coordinates. Consequently, $c$ is the plane height at the coordinate origin,
not at the candidate center. Tilt direction is irrelevant here; swapping X/Y
only swaps $a$ and $b$, leaving slope magnitude unchanged.

#### Slope check

The plane's steepest rise/run and angle are:

$$
S = \sqrt{a^2+b^2}
$$

$$
\theta_{\mathrm{deg}} = \frac{180}{\pi}\arctan(S)
$$

`filter_by_slope(coefficients, max_slope)` returns `(passes, slope_degrees)`.
A center passes when its angle is at most `max_slope`; main uses the assignment's
2-degree limit.

Each plane is fitted once. If slope passes, the same fit is used for roughness.
All three checks use `<=` with no numerical tolerance.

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
Circles with invalid heights are excluded from screening.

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

Both $M$ and the finite, nonnegative threshold $M_{\max}$ are in
metres. The user selected 0.30 m as an exploratory starting point; it is not
validated. Set `MAX_RESIDUAL_METRES` in `main.py` to change it.
A lower threshold rejects
smaller protrusions/depressions; a higher threshold tolerates larger ones.
Using absolute values applies the same limit upward and downward.

Unlike RMS, this maximum cannot dilute an individual large deviation by
averaging over other samples. Slope measures overall tilt, RMS measures
aggregate departure from the plane, and this check bounds each sample's
departure. It does not measure height above independently identified ground.

The implementation calculates pointwise residuals as
`z - data_points @ coefficients` after slope and RMS pass, reusing the same
plane rather than fitting again. NumPy's returned SSE alone cannot give
the maximum absolute residual. `filter_by_max_residual(point_residuals,
max_residual)` returns `(passes, maximum_absolute_metres)`. Circles with invalid
heights are still rejected before fitting.

### 3.7 Decisions still open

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
Neither a height map nor high
Gaussian opacity establishes landing safety.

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
additional sensor data, and land-use or exclusion maps. They are not part of the current implementation.

### Sampling and incomplete coverage

Random crops are uniform within the cloud's XY bounding box, not among points
or guaranteed surveyed terrain. Past renders ranged from about 19% to
effectively full coverage. Entirely nonfinite maps fail at the map level;
candidate screening handles incomplete circles separately.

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
ground. No classification filtering or ground extraction exists; material and
location suitability are project-wide limitations described above.

`DISK_RADIUS=0.5` came from the starter, not dataset calibration or the authors.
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

RMS is an aggregate, not a bound on each sample. An isolated obstacle can be
diluted among thousands of samples, so separate obstacle checks matter.
It measures departure from a plane, not specifically fine-scale texture:
a broad, gently curved mound can score rough, while rearranging the same
residual values spatially leaves RMS unchanged.

Squared residuals emphasize outliers. Measurement noise and reconstruction
artifacts also affect roughness. Thresholds need evaluation on actual candidate
regions; exploratory values are not safety recommendations.

### Limitations of the maximum-absolute-residual check

- One noisy sample or reconstruction artifact can reject an entire circle.
- The reference plane can be biased by large or widespread obstacles.
- The maximum does not describe the shape, spatial extent, or arrangement of
  deviations; broad curvature can also exceed the threshold. Absolute values
  treat protrusions and depressions equally, although their physical effects
  can differ.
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
  default `CROP_SIZE`, not arbitrary input-array dimensions.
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

### Maximum-residual first pass: 2026-12-10

The user selected 0.30 m as an exploratory obstacle/depression limit alongside
the existing 0.10 m RMS limit. A `seed=42` crop was loaded, rendered, and
screened without overwriting the existing PNG:

| Property | Measured value |
| --- | --- |
| Sampled centers | 1,936 |
| Centers passing missing-data, slope, and RMS checks | 245 |
| Additional rejections by maximum absolute residual | 201 |
| Centers passing all checks at 0.30 m | 44 |
| Maximum residual range before the new check | 0.233378-1.507209 m |
| Maximum residual range among retained centers | 0.233378-0.299956 m |

The ROI, point count, and finite coverage matched the roughness experiment
below. The numerical run took 37.6 s. Returned arrays exactly matched the
slope/RMS baseline restricted to maximum residuals at or below 0.30 m.
These results describe one crop, not validated obstacle clearance.

Nine focused in-memory tests passed: inclusive threshold comparisons for both
signs; isolated protrusions/depressions that pass RMS but fail the maximum;
independently recomputed metrics on tilted terrain; retained-array alignment
and one fit per finite circle; circular boundary inclusion; preserved rejection
of missing data, slope, and RMS; empty output shapes; invalid residual limits;
and mocked main-pipeline threshold wiring/reporting. Pylance syntax checks
passed for both Python files changed, and its signature check confirmed the
updated caller is compatible. No persistent test suite was added.

### Real-terrain roughness comparison: 2026-12-10

The pipeline was run with `load_crop(seed=42)` for a reproducible experiment,
without changing the program's normal random-crop default.

| Property | Measured value |
| --- | --- |
| ROI center | `[262533.8389892, 2148406.87806814]` |
| Crop points | 1,530,094 |
| Finite map pixels | 250,000 of 250,000 |
| Sampled centers | 1,936 |
| Centers passing missing-data and slope checks | 1,872 |
| Slope rejections | 64 |
| Missing-data rejections | 0 |

All three RMS limits were compared on the same fitted circles:

| RMS limit | Kept | Rejected by roughness alone | Total rejected |
| --- | ---: | ---: | ---: |
| 0.05 m | 0 | 1,872 | 1,936 |
| 0.10 m | 245 | 1,627 | 1,691 |
| 0.20 m | 801 | 1,071 | 1,135 |

RMS among slope-qualified centers ranged from 0.068888 to 0.497294 m.
The end-to-end run took 37.1 s and saved `height_map.png`.
Experimental wrappers existed only in memory; no experiment script was added.

These results describe one crop, not all terrain or landing safety. After
reviewing them, the user chose **0.10 m for now**, with configurability deferred.

### Focused checks

Crop and renderer checks covered bounds, reproducibility, boundary inclusion,
invalid and empty inputs, Gaussian cutoff, depth ordering, and float64
dense-reference agreement. Constructed renderer cases agreed within 1 mm.
A separate random crop of 1,257,170 points also rendered successfully to
`height_map.png`.

Candidate and slope checks covered sampling bounds, integer output, flat and
sloped synthetic terrain, circular boundaries, invalid heights, empty results,
and aligned center/angle outputs. Gradients included positive, negative, and
combined X/Y directions. Direct-coordinate fits showed roundoff up to about
6.6e-10 degrees at exactly 2 degrees.

Roughness checks on 2026-12-10 covered:

- Known RMS values of 0.03, 0.075, 0.15, and 0.25 m.
- Rejection by slope and missing data, and alignment of retained metrics.
- Empty results, invalid thresholds, and helper equality boundaries.
- One plane fit per finite circle.
- Agreement between the three-limit comparison and separate threshold runs.
- Mocked main-function reporting.
- Agreement of SSE-based RMS with independently calculated RMS.
- Explicit errors for empty or invalid SSE output.

Initial slope integration checks used mocked pipeline inputs rather than
rerendering LAZ data. The later real-terrain run above exercised the combined
slope and RMS pipeline.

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
