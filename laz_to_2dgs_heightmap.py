from pathlib import Path

import laspy
import matplotlib.pyplot as plt
import numpy as np
import torch

LAZ_PATH = Path(__file__).with_name("Hawaii_points.laz")
CROP_SIZE = 500.0
IMG_RES = 512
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
def render_height_map(
    points, crop_size=CROP_SIZE, resolution=IMG_RES, radius=DISK_RADIUS,
    device="cpu", tile_size=16, batch_size=1024,
):
    """Rasterize horizontal surfels with the authors' 2DGS compositing math."""
    if min(crop_size, resolution, radius, tile_size, batch_size) <= 0:
        raise ValueError("Crop, resolution, radius, tile, and batch sizes must be positive.")
    points = torch.as_tensor(points, dtype=torch.float32, device=device)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("Points must be a nonempty (N, 3) array.")
    if not torch.isfinite(points).all().item():
        raise ValueError("Point coordinates must be finite.")

    points = points[torch.argsort(points[:, 2], descending=True)]
    pixel_size = crop_size / resolution
    # Eq. 11's low-pass filter reduces to a minimum footprint for these disks.
    sigma = max(radius, pixel_size / np.sqrt(2))
    support = 3 * sigma
    xs = (torch.arange(resolution, device=device) + 0.5) * pixel_size - crop_size / 2
    ys = -xs
    height = torch.full((resolution, resolution), float("nan"), device=device)
    coverage = torch.zeros_like(height)

    for row in range(0, resolution, tile_size):
        tile_y = ys[row:row + tile_size]
        row_points = points[
            (points[:, 1] >= tile_y[-1] - support)
            & (points[:, 1] <= tile_y[0] + support)
        ]
        for col in range(0, resolution, tile_size):
            tile_x = xs[col:col + tile_size]
            candidates = row_points[
                (row_points[:, 0] >= tile_x[0] - support)
                & (row_points[:, 0] <= tile_x[-1] + support)
            ]
            if len(candidates) == 0:
                continue
            yy, xx = torch.meshgrid(tile_y, tile_x, indexing="ij")
            pixels = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
            transparency = torch.ones(len(pixels), device=device)
            elevation_sum = torch.zeros_like(transparency)
            reference_z = candidates[0, 2]

            for batch in candidates.split(batch_size):
                # Orthographic rays meet horizontal disks at each pixel's XY.
                distance_squared = ((pixels[None] - batch[:, None, :2]) / sigma).square().sum(-1)
                alpha = 0.95 * torch.exp(-0.5 * distance_squared) * (distance_squared < 9)
                remaining = torch.cat((torch.ones_like(alpha[:1]), 1 - alpha)).cumprod(0)
                weights = transparency[None] * remaining[:-1] * alpha
                elevation_sum += ((batch[:, 2] - reference_z)[:, None] * weights).sum(0)
                transparency *= remaining[-1]

            alpha_sum = 1 - transparency
            tile_height = reference_z + elevation_sum / alpha_sum.clamp_min(1e-8)
            tile_height[alpha_sum < 0.1] = float("nan")
            height[row:row + tile_size, col:col + tile_size] = tile_height.reshape(xx.shape)
            coverage[row:row + tile_size, col:col + tile_size] = alpha_sum.reshape(xx.shape)
    return height.cpu().numpy(), coverage.cpu().numpy()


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
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    print(f"Loading a random {CROP_SIZE:g} m square ROI from {LAZ_PATH.name}...")
    points, center = load_crop(LAZ_PATH)
    print(f"ROI center: {center}; points after crop: {len(points):,}")

    height_map, _ = render_height_map(points, device=device)
    covered = np.isfinite(height_map).mean()
    if covered == 0:
        raise RuntimeError("Rendering produced no sufficiently covered pixels.")
    print(f"Covered pixels: {covered:.1%}")
    plot_height_map(height_map)


if __name__ == "__main__":
    main()
