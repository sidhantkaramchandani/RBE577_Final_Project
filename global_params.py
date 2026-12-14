"""Shared pipeline settings. Distances are in metres; slope is in degrees."""

import numpy as np

LIDAR_CROP_SIZE = 500.0
GAUSS_DISK_RADIUS = 0.5  # Gaussian standard deviation in metres.

LZ_RADIUS_METRES = 30
MAX_SLOPE_DEGREES = 2.0
MAX_ROUGHNESS_METRES = 0.10
MAX_RESIDUAL_METRES = 0.30
MIN_ELEVATION_METRES = 0.0
MAX_ELEVATION_METRES = 3000.0


if not isinstance(LZ_RADIUS_METRES, (int, np.integer)) or LZ_RADIUS_METRES <= 0:
    raise ValueError("Circle radius must be a positive integer in metres.")
if not np.isfinite(MAX_SLOPE_DEGREES) or not 0 <= MAX_SLOPE_DEGREES < 90:
    raise ValueError("Maximum slope must be finite and between 0 and 90 degrees (exclusive of 90).")
if not np.isfinite(MAX_ROUGHNESS_METRES) or MAX_ROUGHNESS_METRES < 0:
    raise ValueError("Maximum RMS roughness must be finite and nonnegative.")
if not np.isfinite(MAX_RESIDUAL_METRES) or MAX_RESIDUAL_METRES < 0:
    raise ValueError("Maximum absolute residual must be finite and nonnegative.")
if not np.isfinite(MIN_ELEVATION_METRES) or not np.isfinite(MAX_ELEVATION_METRES) or MIN_ELEVATION_METRES > MAX_ELEVATION_METRES:
    raise ValueError("Elevation limits must be finite, and the minimum cannot exceed the maximum.")
