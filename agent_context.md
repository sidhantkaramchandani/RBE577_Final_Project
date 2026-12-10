# Project handoff

**Updated:** 2026-12-10.
**Repository:** sidhantkaramchandani/RBE577_Final_Project.

This file is tracked in Git. It is a handoff snapshot, not
automatically synchronized documentation; inspect current files before editing.

## 1. Goals and current status

1. Use 2D Gaussian splatting to generate a 2D elevation map from a large Hawaii
   LAZ point cloud, after cropping to a 500 m x 500 m region of interest.
2. Screen 30 m RADIUS (60 m diameter) areas for potential helicopter/quadrotor
   landing zones. The user is thinking about Black Hawk-scale assessment.

2DGS is a project requirement, even though conventional LiDAR gridding could
generate a height map more simply.

- **Implemented:** random crop loading, CPU rendering, plotting, regular candidate
  sampling, least-squares plane-slope filtering, and RMS roughness filtering.
- **Pending discussion:** obstacle detection, elevation criteria, and overall scoring.

User authorized RMS implementation on 2026-12-10 and requested comparing
0.05, 0.10, and 0.20 m exploratory thresholds on the next pipeline run.

## 2. Files, settings, and execution

### [main.py](./main.py)

  Entry point and orchestration. `LAZ_PATH` is `Hawaii_points.laz` beside this
  file, independent of shell cwd. Loads a random crop, prints its center and
  point count, renders, rejects an entirely nonfinite map, and saves the plot.

  Samples centers, then unpacks `landing_zones, slopes_degrees, roughness_metres`
  from `filter_landing_zone_centers`. `MAX_SLOPE_DEGREES = 2.0` is passed as
  `max_slope`. `MAX_ROUGHNESS_METRES = 0.10` is the current exploratory
  setting chosen by the user after the experiment. Configurability is deferred
  to later; do not add configuration machinery yet. Prints kept/total
  rejection counts combining missing data, slope, and roughness.
  User clarified the three thresholds were for a one-off experiment, NOT
  three settings/comparisons to keep in the program.

  `plot_height_map()` owns plotting, saving, and cleanup: terrain colormap,
  elevation colorbar, relative easting/northing axes, 8 x 8 inch figure,
  tight layout, 200 dpi `height_map.png`.

### [laz_to_2dgs_heightmap.py](./laz_to_2dgs_heightmap.py)

  `load_crop()` and `render_height_map()`; no executable entry point.
  `CROP_SIZE = 500.0` metres; `DISK_RADIUS = 0.5` metres (Gaussian standard
  deviation). Defaults are captured in function signatures; pass explicit
  arguments for alternative settings. Imports laspy, NumPy, and PyTorch,
  not gsplat or plotting dependencies.

### [landing_zone_search.py](./landing_zone_search.py)

  `sample_candidate_centers()` and `filter_landing_zone_centers()`, with
  `filter_by_slope()` and `filter_by_roughness()` helpers.
  Defaults: `radius=30` m, `spacing=10` m, `max_slope=2.0` degrees.
  Implementation contracts and chosen/planned algorithms are in Section 3.

### [README.md](./README.md)

  Intentionally concise: setup/run, settings, output, candidate filtering,
  and brief method caveat.

### [requirements.txt](./requirements.txt)

  Python 3.12.1 is recorded in a comment, not installed by pip.
  Direct pins previously verified in the working interpreter:

```text
laspy==2.7.0
lazrs==0.9.0
numpy==1.26.4
torch==2.15.0
matplotlib==3.8.2
```

  This is not a complete transitive dependency lock.

### Run

```sh
python -m pip install -r requirements.txt
python main.py
```

Working interpreter used during validation: `/usr/local/bin/python3`.
Do not assume another environment has the same dependency pins.

## 3. Methodology

### 3.1 Input data and crop loading (implemented)

- `Hawaii_points.laz` is approximately 391 MB and not tracked by Git.
- Header reported 135,850,568 points.
- Header XYZ minimum: `[258000, 2145964, 425.77]`.
- Header XYZ maximum: `[264034.99, 2151460.55, 1760.76]`.

CRS was checked as EPSG:32605, WGS 84 / UTM zone 5N, with XY units in metres.
Input Z is treated as real-world elevation in metres.
Stored raw coordinates are `int32` with scale 0.01; laspy's scaled x/y/z are
`float64` and contain fractional metres. A LiDAR point is an XYZ sample, NOT
a one-square-metre cell. Density and multiple returns vary by location.

**`load_crop(path, crop_size=CROP_SIZE, chunk_size=1_000_000, seed=None)`**

  Checks positive crop and chunk sizes.
  Computes valid random-center bounds as:

```text
lower = header XY minima + crop_size / 2
upper = header XY maxima - crop_size / 2
```

  Rejects crop dimensions that cannot fit inside the XY bounding box.
  `np.random.default_rng(seed).uniform(lower, upper)` chooses the center.
  Default `seed=None` gives a fresh random location; `seed=42` is reproducible.

  Streams LAZ records in chunks and keeps only points whose centered XY
  satisfy `abs(x) <= crop_size/2` AND `abs(y) <= crop_size/2`.
  Includes crop boundaries.
  Subtracts the same ROI center from every chunk's X/Y for numerical stability.
  Does NOT subtract anything from Z.
  Returns an `(N, 3)` float64 XYZ array and the real-world XY center.

  Empty random crops raise an explicit error containing their center;
  there is no automatic silent retry.
  Chunk size controls records read at once, not crop dimensions.

### 3.2 Gaussian height-map rendering (implemented)

Specializes the authors' reference ray-surface/alpha-compositing math to fixed,
horizontal, isotropic disks and an exactly orthographic top-down camera.
No quaternion/rotation matrices, camera matrices, RGB channels, or
depth-to-elevation conversion are needed. See Section 7 for platform rationale
and sources.

**`render_height_map(points, crop_size=CROP_SIZE, radius=DISK_RADIUS)`**

  `@torch.no_grad()`: no training or gradients.
  Converts input to `float32` on CPU regardless of NumPy input precision.
  Validates positive whole-metre `crop_size`, finite positive `radius`,
  nonempty `(N, 3)` shape, and finite coordinates.
  Sorts points by descending Z: higher surfaces are closer to the camera.
  `grid_size = int(crop_size)`.
  One pixel per metre: default 500 m crop gives exactly 500 x 500 pixels.
  Pixel centers use `arange(grid_size) + 0.5 - crop_size/2`.
  Y coordinates are the negative of X coordinates so rows run north to south.
  Output starts entirely `NaN`.

  `cutoff_sigma = 3`; `cutoff = cutoff_sigma * radius`.
  Each row first selects points with `abs(point_y - row_y) <= cutoff`.
  Each pixel then selects those with `abs(point_x - pixel_x) <= cutoff`.
  Filtering preserves descending Z order.
  With radius 0.5, the candidate centers occupy a 3 m x 3 m square around
  the pixel; the radial cutoff further restricts contributions to a 1.5 m
  circle. Candidates are nearby Gaussians, not every Gaussian in the cloud.
  A Gaussian may contribute to several neighboring pixels.

  For each candidate:

```python
d2 = ((candidate_xy - pixel_xy) / radius).square().sum(-1)
alpha = 0.95 * exp(-0.5*d2) * (d2 < cutoff_sigma**2)
```

  `d2` is dimensionless squared distance in standard-deviation units.
  Comparing it to `3**2` avoids computing a square root; comparing it directly
  to `cutoff**2` would be a units error because cutoff is measured in metres.
  Peak opacity 0.95 and three-sigma cutoff are chosen settings.

```python
remaining = cat([1], 1-alpha).cumprod(0)
weights = remaining[:-1] * alpha
pixel_coverage = 1 - remaining[-1]
```

  If `pixel_coverage >= 0.1`:

```python
height = sum(candidate_z * weights) / pixel_coverage
```

  Otherwise the pixel remains `NaN`.
  `remaining[:-1]` gives visibility BEFORE each surface; the last remaining
  entry gives transparency AFTER all surfaces.
  This is depth-ordered alpha compositing, not a simple average or a maximum.
  For `Z=[20,10]` and `alpha=[0.8,0.5]`, `weights=[0.8,0.1]`, coverage=0.9,
  and elevation=18.8889 m.
  Coverage normalization is required to avoid biased low elevations.
  Only a temporary scalar is used; no full coverage array is stored/returned.
  Returns ONLY the NumPy height array.

  No low-pass/minimum-footprint filter: radius directly controls standard
  deviation, with no automatic widening.
  The notebook's demo uses a one-sigma visualization cutoff; our cutoff is
  three sigma.
  Z is accumulated directly, without subtracting a reference elevation.

### 3.3 Part 2: candidate-center sampling (implemented)

**`sample_candidate_centers(height_map, radius=30, spacing=10)`**

  Uses a regular 10 m grid and assumes 1 m pixels.
  Validates nonempty 2D map, positive integer radius, and positive
  whole-metre spacing. Circles may touch, but not extend past, map boundaries.
  Returns an `(N, 2)` integer array of `(row, column)` indices; empty is `(0, 2)`.
  Default 500 x 500 map yields 1,936 centers at indices 30, 40, ..., 460.
  Checks bounds only, not NaNs, slope, roughness, or obstacles.

### 3.4 Part 2: least-squares plane slope (implemented)

Fit a plane to the height-map samples inside each circle:

$$
\hat z_i = ax_i + by_i + c
$$

Choose a, b, and c to minimize the sum of squared VERTICAL residuals:

$$
\sum_{i=1}^{N}[z_i - (ax_i + by_i + c)]^2
$$

The design matrix has rows $[x_i, y_i, 1]$; the ones multiply the intercept $c$.
$a$ and $b$ are rise/run in perpendicular horizontal directions. $c$ is the plane
height at the coordinate origin, NOT the candidate center unless X/Y are
center-relative. Current code uses absolute column/row indices at 1 m spacing.
The plane's steepest rise/run and angle are:

$$
S = \sqrt{a^2 + b^2}
$$

$$
\theta_{\mathrm{deg}} = \frac{180}{\pi}\arctan(S)
$$

Keep angles <= configurable `max_slope`; main uses 2 degrees for the assignment.

**`filter_landing_zone_centers(height_map, centers, max_roughness, radius=30,
max_slope=2.0)`**

  Builds `rows, cols = np.indices(height_map.shape)` once.

Next is the check to see what points are in the circle with each chosen center.
Let $(x, y)$ be the point coordinates, $(h, k)$ the circle center, and $r$
the radius. Calculate the squared distance:

$$
d^2 = (x-h)^2 + (y-k)^2
$$

Compare $d^2$ to $r^2$: a point is inside the circle when $d^2 < r^2$,
on the boundary when $d^2 = r^2$, and outside when $d^2 > r^2$.
The mask includes both the interior and boundary:

$$
(x-h)^2 + (y-k)^2 \leq r^2
$$

In the code, $(x, y)$ corresponds to `(cols, rows)`, $(h, k)$ to
`(col, row)`, and $r$ to `radius`. Each center uses a full-map vectorized circular mask:

```python
(cols - col)**2 + (rows - row)**2 <= radius**2
```

  `x = cols[inside]`, `y = rows[inside]`, `z = height_map[inside]`.
  `np.linalg.lstsq(column_stack(x, y, ones), z, rcond=None)[0]` gives a, b, c.
  Tilt direction is irrelevant; swapping X/Y preserves the slope magnitude.
  Fits once and calls `filter_by_slope(coefficients, max_slope)` and, if slope
  passes, `filter_by_roughness(residuals, len(z), max_roughness)`, using the
  second return value from `lstsq` (SSE, not pointwise residuals).
  Each helper returns `(passes, measured_metric)`.
  Returns `(valid_centers, slopes_degrees, roughness_metres)`: aligned arrays
  for centers passing both limits, NOT normalized metric scores.
  Uses strict `<=` with no numerical tolerance.
  Expects centers from the sampler with matching radius.

### 3.5 Part 2: RMS roughness (implemented)

Reuse the same fitted plane to separate overall tilt from unevenness.
For $N$ samples in the circle, calculate vertical residuals:

$$
r_i = z_i - \hat z_i
$$

Then calculate root-mean-square deviation from the plane:

$$
R = \sqrt{\frac{1}{N}\sum_{i=1}^{N}r_i^2}
$$

$R$ is in metres. A perfectly planar surface has zero roughness regardless of
tilt. Squaring prevents signed errors from cancelling and weights larger
deviations more strongly. Accept the roughness check when $R \leq R_{\max}$.
Lower $R_{\max}$ requires a more planar surface; higher $R_{\max}$ permits more
unevenness. User chose to compare 0.05, 0.10, and 0.20 m on the next pipeline
run; these remain exploratory comparisons, not accepted safety limits.
Continue rejecting circles with invalid heights, as in slope filtering.

**NumPy detail:** `lstsq` returns `(coefficients, residuals, rank, singular_values)`.
For a 1D height vector and a full-rank, overdetermined plane fit, its
"residuals" is a one-element array containing the **SUM OF SQUARED residuals**
(SSE), not the individual signed $r_i$ values. RMS is $\sqrt{\mathrm{SSE}/N}$, using
the number of samples $N$.
The returned residuals array is empty if the matrix rank is below 3 or
$N \leq 3$; empty must not be interpreted as zero roughness.
The implementation uses the second return value from `lstsq` and computes
`sqrt(residuals[0] / N)`.
The helper raises ValueError if SSE is not a one-element array or N is not
positive; an empty residual array must never become zero roughness.
`max_roughness` must be finite and nonnegative. Both metric limits use `<=`
without a numerical tolerance.

API reference: [NumPy lstsq](https://numpy.org/doc/1.26/reference/generated/numpy.linalg.lstsq.html).

### 3.6 Part 2: decisions still pending

- Obstacle detection: needs further discussion; no algorithm chosen.
- Absolute elevation criteria and overall suitability scoring: not yet designed.
- Neighboring-residual differences were mentioned only as a possible later
  extension if RMS proves insufficient; not chosen or implemented.

Explicit geometric checks are preferred initially: no training data needed,
and threshold effects are directly explainable. See DNN caveats below.

### 3.7 Limitations (preserve for the final report)

#### Scope and safety

  Results are potential-zone screening, NOT landing-safety certification.
  Current retained centers pass slope and RMS roughness limits;
  obstacles, clearance, aircraft footprint, and other criteria remain.
  Neither the map nor high Gaussian opacity establishes landing safety.
  The assignment specifies 0-2 degree slope; raising it to 10-15 degrees
  changes that criterion, not merely noise tolerance. Aircraft-safe limits
  have not been established. There is no measured count of fully qualified
  zones from the current real terrain.

#### Sampling and missing data

  Random crops are uniform in the XY bounding box, not among points or
  guaranteed surveyed terrain. Gaps can produce sparse coverage; past real
  renders varied from about 19% to effectively full coverage.
  Only entirely nonfinite renders fail at the map level; candidate slope
  filtering separately rejects any circle containing a nonfinite height.
  Regular 10 m center sampling is not an exhaustive search of all centers
  and can miss viable locations between grid positions.

#### Reconstruction and obstacle visibility

  This is a simplified fixed-surfel renderer, NOT the full trained 2DGS
  reconstruction pipeline, an exact notebook copy, or a gsplat replica.
  Gaussian interpolation/compositing adds no measurements and can spread,
  attenuate, or obscure sampled obstacle detail. Small/narrow hazards can
  be missed on the 1 m grid; a smooth-looking map is not obstacle-free proof.
  Upper surfaces may be vegetation, roofs, or obstacles rather than ground.
  No classification filtering or ground extraction has been implemented;
  geometric flatness alone cannot identify material or load-bearing ability.
  `DISK_RADIUS=0.5` came from the starter, not dataset calibration or the authors.
  It is a standard deviation, not a hard disk radius: relative strength is
  ~61% at 0.5 m, ~14% at 1 m, with contributions cut off at 1.5 m.
  Fixed horizontal disks differ from trained 2DGS's optimized scales,
  orientations, positions, and opacity. Small disks may alias or leave gaps
  without a minimum-footprint filter. The 0.5 m scale/1 m grid is only a
  coarse-screening starting point, not a validated safety setting.
  Reducing Gaussian scale alone cannot resolve sub-metre hazards on a 1 m
  grid. Unmeasured rocks/stumps/wires cannot be recovered by rasterization;
  sub-metre hazards can matter even for large aircraft.
  Gaussian coverage is opacity, NOT point density or calibrated confidence.

#### Plane slope and RMS roughness

  Plane slope measures overall tilt, not maximum local steepness. Steep
  patches can average out; large obstacles/outliers can bias the plane.
  A maximum-neighbor slope check was discussed but not chosen: at 1 m
  spacing, 2 degrees permits only ~3.5 cm height change and mixes tilt,
  noise, bumps, and obstacles. Plane fitting separates tilt from deviations.
  RMS is an aggregate, not a bound on each sample. An isolated obstacle
  can be diluted among thousands of samples; separate obstacle checks matter.
  RMS measures departure from a plane, not specifically fine-scale texture:
  a broad, gently curved mound can score rough, and rearranging the same
  residual values spatially leaves RMS unchanged.
  Squared residuals emphasize outliers; measurement noise and reconstruction
  artifacts also affect roughness. Thresholds need evaluation on actual
  candidate regions; exploratory values are not safety recommendations.

#### Numerical, output, and runtime constraints

  The input vertical datum has not been independently validated; verify it
  before interpreting absolute elevation limits operationally.
  Rendering converts to float32 and accumulates Z directly, with rounding.
  Strict slope comparisons can reject mathematically exact-threshold planes
  due to numerical roundoff.
  Dense-reference synthetic agreement within 1 mm is not measured real-data
  reconstruction accuracy. Synthetic/sampled timings are not full-pipeline
  performance guarantees. No new full real-LAZ run validated the slope work.
  Output is PNG plus an in-memory elevation array: no persisted numerical
  grid, GeoTIFF/georeferenced output, or coverage array. Plot extent uses
  default `CROP_SIZE` rather than arbitrary input-array dimensions.
  LAZ loading scans the full file without a spatial index. Chunk records
  need not be spatially contiguous; smaller chunks reduce temporary memory,
  not retained crop size, and do not necessarily accelerate loading.
  Full-map circular masks trade speed for readability. Evaluating 250,000
  pixels against 2 million points simultaneously would need about 2 TB for
  just one float32 pair-distance array; do not reintroduce dense all-pairs.

#### DNN feasibility and tradeoff

  A DNN is feasible but likely overkill for initial geometric screening.
  The main difficulty is obtaining trustworthy labeled examples covering
  terrain types, hazards, missing data, and reconstruction artifacts.
  Training on labels generated by geometric checks would mostly approximate
  rules that can already be calculated directly, with less transparency.
  A DNN might help later with semantic recognition using imagery or richer
  point-cloud features, while retaining explicit geometric constraints.

## 4. Deferred improvements / report follow-up

Not implemented or requested for immediate implementation:

- Evaluate implemented RMS design on real terrain and discuss obstacle/elevation criteria.
- Refine promising candidate regions using finer grids, Gaussian scales
  informed by actual sampling density, and raw-point/local-maximum checks.
  Example experiments: 0.25 m pixels and 0.1-0.25 m Gaussian scales; these
  are illustrative research settings, not validated safety recommendations.
- Consider conventional LiDAR gridding as a baseline for accuracy,
  geometry preservation, missing coverage, runtime, and memory.

For the report, explain nearby Gaussian neighborhoods, two-stage XY selection,
overlap across neighboring pixels, descending-Z compositing, coverage
normalization, plane slope, and the RMS measure. Include Section 3.7.

## 5. Validation and experimental evidence

2026-12-10 real pipeline experiment used load_crop(seed=42), without changing
the program's normal random-crop default. ROI center was
[262533.8389892, 2148406.87806814], with 1,530,094 points and all 250,000 map
pixels finite. Of 1,936 sampled centers, 1,872 passed the missing-data/slope
checks (64 slope rejections, no missing-data rejections).
One-off comparison on the same fitted circles:

| RMS limit | Kept | Rejected by roughness alone | Total rejected |
| --- | ---: | ---: | ---: |
| 0.05 m | 0 | 1,872 | 1,936 |
| 0.10 m | 245 | 1,627 | 1,691 |
| 0.20 m | 801 | 1,071 | 1,135 |

RMS among slope-qualified centers ranged from 0.068888 to 0.497294 m.
End-to-end run took 37.1 s and saved height_map.png. Results describe one
crop, not all terrain or safety suitability. After reviewing these results,
the user chose 0.10 m for now, with configurability deferred to later.
The experimental wrappers were in-memory only; no experiment script was added.

2026-12-10 focused checks validated known residual RMS values (0.03, 0.075,
0.15, 0.25 m), rejection by slope and missing data, aligned returned metrics,
empty results, invalid thresholds, helper equality boundaries, one fit per
finite circle, equivalence of three comparisons to separate threshold runs,
and mocked main reporting. SSE-based RMS was verified against pointwise RMS;
empty/invalid residual output raises explicitly rather than passing as zero.

Focused checks covered crop bounds/reproducibility, boundary inclusion,
invalid/empty inputs, Gaussian cutoff, depth ordering, and float64
dense-reference agreement. Constructed renderer cases agreed within 1 mm.
A real random crop of 1,257,170 points rendered successfully to `height_map.png`.

Candidate/slope checks covered sampling bounds and integer output, flat and
sloped synthetic terrain, circular boundaries, nonfinite rejection, empty
results, and aligned center/angle outputs. Slope checks included positive,
negative, and combined X/Y gradients. Direct-coordinate fits showed roundoff
up to about 6.6e-10 degrees at exactly 2 degrees.
One full-map-mask run processed 1,936 synthetic candidates in 2.298 s.
Integration was checked without rerendering the LAZ; no new full real-LAZ
run validated the slope work. RMS roughness is not yet implemented or tested.

Sampled renderer benchmark: three rows from a 1.53-million-point ROI:

- **CPU:** rows together 0.076 s, pixel-by-pixel 0.134 s (~1.8x slower).
- **MPS:** rows together 0.032 s, pixel-by-pixel 1.026 s (~32x slower).

## 6. Project working preferences

The user prefers a simple, readable implementation with minimal unnecessary
parameters/calculations, and asked for explanatory comments in the renderer.
They asked to keep the README short. These are project-local working choices,
not a request to enforce them across unrelated repositories.
Do not remove necessary mathematical normalization just to reduce lines.
They have been learning the code step by step; distinguish units, shapes,
Gaussian opacity versus final compositing weight, and algorithm assumptions.
Use `$` and `$$` delimiters for math in explanations.
No persistent test suite exists; use focused temporary/in-memory checks and
real pipeline runs when changing behavior.
Keep this handoff focused on current state, methodology, design rationale,
limitations, and report-relevant evidence, not routine development history.
Do not implement deferred improvements without a new request.

## 7. Platform rationale and references

On Mac, MPS was available but installed gsplat 2DGS used CUDA kernels and
could not run on MPS/CPU. A Python API does not guarantee kernel portability.
This motivated a portable PyTorch renderer based on the authors' reference
math rather than the compiled CUDA rasterizer.

The authors' reference notebook implements PyTorch rendering math, not
gsplat calls; it credits gsplat, hard-codes CUDA allocations, and evaluates
dense pixel/surfel pairs. Our specialized implementation runs pixel by pixel
on CPU for simplicity.

Trained 2DGS initializes scales with neighbor distances, then optimizes two
in-plane scales, orientations, positions, and opacity. The educational
notebook ties synthetic scales to point spacing. Our fixed horizontal disks
and single scale are deliberate simplifications, not equivalent training.

- Huang et al., "2D Gaussian Splatting for Geometrically Accurate Radiance
  Fields", SIGGRAPH 2024, [DOI 10.1145/3641519.3657428](https://doi.org/10.1145/3641519.3657428).
- [CUDA surfel rasterizer](https://github.com/hbb1/diff-surfel-rasterization).
- [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting).
- [Authors' PyTorch reference notebook](https://colab.research.google.com/drive/1qoclD7HJ3-o0O1R8cvV3PxLhoDCMsH8W?usp=sharing).
