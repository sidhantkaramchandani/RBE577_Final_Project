# LAZ to 2DGS height map

The starter script crops a Hawaii point cloud and renders a top-down elevation
map with `gsplat`. Its current crop is 100 m square; the project target is
500 m square.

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

## GPU support

Device selection prefers CUDA, then Apple Metal through PyTorch's `mps`
device, then CPU. However, `gsplat.rasterization_2dgs` requires CUDA kernels:
selecting MPS does not port those kernels to Metal. The script fails early
on MPS or CPU rather than loading the large cloud for an unsupported render.
Rendering on a Mac requires a separate Metal/MPS-compatible rasterizer;
this starter does not yet implement one.
