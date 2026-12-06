from pathlib import Path

import laspy
import matplotlib.pyplot as plt
import numpy as np
import torch

LAZ_PATH = Path(__file__).with_name("Hawaii_points.laz")
CROP_SIZE = 500.0
DISK_RADIUS = 0.5  # Gaussian standard deviation in metres.


def load_crop(path, crop_size=CROP_SIZE, chunk_size=1_000_000, seed=None):
    if crop_size <= 0 or chunk_size <= 0:
        raise ValueError("Crop size and chunk size must be positive.")
    crops = []

    with laspy.open(path) as reader:
        # For a valid crop center, the crop must fit within the XY bounds of the point cloud.
        # For example, if the crop size is 500 m, the center must be at least 250 m away from the XY min and max.
        min_x, min_y = reader.header.mins[:2]
        max_x, max_y = reader.header.maxs[:2]
        lower_bounds = np.array([min_x, min_y]) + crop_size / 2
        upper_bounds = np.array([max_x, max_y]) - crop_size / 2
        if np.any(lower_bounds > upper_bounds):
            raise ValueError("The crop does not fit inside the cloud's XY bounds.")

        # The random center we will use for our ROI, in real-world coordinates.
        center = np.random.default_rng(seed).uniform(lower_bounds, upper_bounds)

        for chunk in reader.chunk_iterator(chunk_size):
            # How far the current chunk's points are from the crop center in XY.
            # For example, if crop center = (1000, 1000), a point at (1001, 1002) would have x = 1, y = 2.
            x = np.asarray(chunk.x) - center[0]
            y = np.asarray(chunk.y) - center[1]

            # Only include points that are within half the crop size from our center in both X and Y.
            mask = (np.abs(x) <= crop_size / 2) & (np.abs(y) <= crop_size / 2)
            if mask.any():
                crops.append(np.column_stack((x[mask], y[mask], chunk.z[mask])))  # Note: Z remains in real-world coordinates.

    if not crops:
        raise ValueError(f"The random ROI centered at {center} contains no points.")

    return np.concatenate(crops), center


@torch.no_grad()
def render_height_map(points, crop_size=CROP_SIZE, radius=DISK_RADIUS):
    """Render horizontal Gaussian disks using simplified 2DGS alpha compositing.

    Points contain ROI-relative X/Y and real-world Z elevation.
    Radius is the Gaussian standard deviation in metres, not a hard boundary.
    Each pixel covers one square metre; a 500 m crop gives a 500 x 500 grid.
    Rendering runs one pixel at a time on CPU.
    """
    points = torch.as_tensor(points, dtype=torch.float32, device="cpu")

    # Check inputs for validity
    if not np.isfinite(crop_size) or crop_size <= 0 or crop_size != int(crop_size):
        raise ValueError("Crop size must be a positive whole number of metres.")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Gaussian radius must be positive and finite.")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("Points must be a nonempty (N, 3) array.")
    if not torch.isfinite(points).all().item():
        raise ValueError("Point coordinates must be finite.")

    # From above, higher surfaces are closer and must obscure lower surfaces.
    points = points[torch.argsort(points[:, 2], descending=True)]

    grid_size = int(crop_size)
    
    # Truncate Gaussian tails at three standard deviations of our chosen Gaussian radius.
    cutoff_sigma = 3
    cutoff = cutoff_sigma * radius
    # Sample pixel centers (+0.5), with the ROI center at X=Y=0.
    xs = torch.arange(grid_size, dtype=torch.float32) + 0.5 - crop_size / 2
    # Image rows increase downward, so Y runs from north to south.
    ys = -xs
    height = torch.full((grid_size, grid_size), float("nan"))

    for row, y in enumerate(ys):
        # Select nearby surfels once per row; no pixels are rendered together.
        row_points = points[(points[:, 1] - y).abs() <= cutoff]
        if len(row_points) == 0:
            continue
        for col, x in enumerate(xs):
            # Filtering preserves the existing highest-to-lowest point order.
            candidates = row_points[(row_points[:, 0] - x).abs() <= cutoff]
            if len(candidates) == 0:
                continue
            pixel = torch.stack((x, y))
            # Vertical rays meet horizontal disks at this pixel's XY position.
            distance_squared = ((candidates[:, :2] - pixel) / radius).square().sum(-1)
            # Chosen peak opacity is 0.95; squared distance 9 is three sigma.
            alpha = 0.95 * torch.exp(-0.5 * distance_squared) * (distance_squared < cutoff_sigma**2)
            # Leading 1 means remaining[:-1] is visibility BEFORE each surfel.
            remaining = torch.cat((torch.ones_like(alpha[:1]), 1 - alpha)).cumprod(0)
            weights = remaining[:-1] * alpha
            # Total opacity equals one minus the final remaining transparency.
            pixel_coverage = 1 - remaining[-1]
            # Ignore weakly covered pixels - only assign a height when accumulated opacity is at least 10%
            if pixel_coverage >= 0.1:
                # Assign the normalized (weighted average) height to this pixel.
                height[row, col] = (candidates[:, 2] * weights).sum() / pixel_coverage
    
    return height.numpy()


def plot_height_map(height_map):
    plt.figure(figsize=(8, 8))
    plt.imshow(
        height_map, cmap="terrain",
        extent=(-CROP_SIZE / 2, CROP_SIZE / 2, -CROP_SIZE / 2, CROP_SIZE / 2),
    )
    plt.colorbar(label="Elevation (m)")
    plt.title("2DGS Orthographic Height Map")
    plt.xlabel("Easting relative to ROI center (m)")
    plt.ylabel("Northing relative to ROI center (m)")
    plt.tight_layout()
    output = LAZ_PATH.with_name("height_map.png")
    plt.savefig(output, dpi=200)
    plt.close()
    print(f"Saved {output.name}")


def main():
    print(f"Loading a random {CROP_SIZE:g} m square ROI from {LAZ_PATH.name}...")
    points, center = load_crop(LAZ_PATH)
    print(f"ROI center: {center}; points after crop: {len(points):,}")

    height_map = render_height_map(points)
    if not np.isfinite(height_map).any():
        raise RuntimeError("Rendering produced no sufficiently covered pixels.")
    plot_height_map(height_map)


if __name__ == "__main__":
    main()
