"""Compare the four-point and dual-space shadow scanner on a calibrated sweep."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cp_hw6 import pixel2ray
from main import (
    FLOOR_ROI,
    FLOOR_ROWS,
    OBJECT_ROI,
    WALL_ROI,
    WALL_ROWS,
    estimate_four_point_planes,
    read_images,
    reconstruction_samples,
)


def fit_shadow_edges(frames, roi, mtx, dist):
    """Fit a normalized image line to each frame's subpixel edge samples."""
    y1, x1, y2, x2 = roi
    lines = np.full((len(frames), 3), np.nan)
    for frame_idx, frame in enumerate(frames):
        crop = frame[y1:y2 + 1, x1:x2 + 1]
        # Use the right edge of a confirmed dark region, as in the baseline.
        dark_seen = np.logical_or.accumulate(crop < -15, axis=1)
        crossings = dark_seen[:, :-1] & (crop[:, :-1] <= 0) & (crop[:, 1:] > 0)
        rows = np.flatnonzero(crossings.any(axis=1))
        if len(rows) < 2:
            continue
        cols = crossings[rows].argmax(axis=1)
        dark = crop[rows, cols]
        lit = crop[rows, cols + 1]
        xs = x1 + cols - dark / (lit - dark)
        pixels = np.column_stack((xs, y1 + rows)).astype(np.float64)
        rays = pixel2ray(pixels, mtx, dist).squeeze(1)
        normalized = rays / rays[:, 2, None]
        _, _, vh = np.linalg.svd(normalized, full_matrices=len(rows) == 2)
        lines[frame_idx] = vh[-1]
    return lines


def dual_reference_plane(tvec, rmat):
    normal = rmat[:, 2]
    offset = normal @ tvec.ravel()
    if np.isclose(offset, 0):
        raise ValueError("A reference plane passes through the camera center")
    return normal / offset


def estimate_dual_planes(h_lines, v_lines, omega_h, omega_v):
    """Use the midpoint of the closest points on each pair of dual lines."""
    omegas = np.full_like(h_lines, np.nan)
    delta = omega_v - omega_h
    for frame_idx, (lh, lv) in enumerate(zip(h_lines, v_lines)):
        if not np.isfinite([lh, lv]).all():
            continue
        matrix = np.column_stack((lh, -lv))
        # Solving the original least-squares system avoids forming M.T @ M.
        (s, t), _, rank, _ = np.linalg.lstsq(matrix, delta, rcond=1e-3)
        if rank == 2:
            omegas[frame_idx] = (omega_h + s * lh + omega_v + t * lv) / 2
    return omegas


def interpolate_planes(planes, times):
    left = np.floor(times).astype(int)
    right = np.ceil(times).astype(int)
    weight = (times - left)[:, None]
    return (1 - weight) * planes[left] + weight * planes[right]


def intersect_rays(rays, normals, offsets):
    """Return camera-space points in pixel order, with NaNs for invalid intersections."""
    denom = np.sum(rays * normals, axis=1)
    valid = np.isfinite(denom) & np.isfinite(offsets)
    valid &= (offsets > 0) & (denom > 1e-3)
    points = np.full_like(rays, np.nan)
    points[valid] = rays[valid] * (offsets[valid] / denom[valid])[:, None]
    return points


def plot_comparison(baseline, dual, pixels, intensities, roi, output):
    shared = np.isfinite(baseline[:, 2]) & np.isfinite(dual[:, 2])
    if not shared.any():
        raise ValueError("The two methods have no shared valid pixels")
    baseline, dual = baseline[shared], dual[shared]
    pixels, intensities = pixels[shared], intensities[shared]
    depth_delta = dual[:, 2] - baseline[:, 2]
    print(f"Shared valid pixels: {len(depth_delta):,}")
    print(f"Median camera Z: four-point {np.median(baseline[:, 2]):.1f} mm, "
          f"dual-space {np.median(dual[:, 2]):.1f} mm")
    print(f"Dual-space minus four-point camera Z: median {np.median(depth_delta):+.1f} mm, "
          f"median absolute {np.median(np.abs(depth_delta)):.1f} mm, "
          f"95th percentile absolute {np.percentile(np.abs(depth_delta), 95):.1f} mm")

    # Plot the same pixels with shared 3D limits in both panels.
    z_bounds = np.percentile(np.r_[baseline[:, 2], dual[:, 2]], [0.5, 99.5], method="nearest")
    visible = (np.minimum(baseline[:, 2], dual[:, 2]) >= z_bounds[0]) & (
        np.maximum(baseline[:, 2], dual[:, 2]) <= z_bounds[1]
    )
    if not visible.any():
        visible = np.ones(len(pixels), dtype=bool)
    print(f"Shared pixels shown in both 3D panels: {visible.sum():,}")
    clouds = (baseline[visible], dual[visible])
    both = np.concatenate(clouds)
    lower, upper = both.min(axis=0), both.max(axis=0)
    spans = np.maximum(upper - lower, 1e-6)
    limits = np.column_stack((lower - 0.02 * spans, upper + 0.02 * spans))

    fig = plt.figure(figsize=(14, 4.5), layout="constrained")
    for col, (title, cloud) in enumerate(zip(("Four-point baseline", "Dual-space reconstruction"), clouds), 1):
        ax = fig.add_subplot(1, 3, col, projection="3d")
        ax.scatter(*cloud.T, c=intensities[visible], cmap="gray", vmin=0, vmax=255,
                   s=1, depthshade=False)
        ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2], title=title,
               xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
        ax.set_box_aspect(spans.copy())
        ax.view_init(elev=-65, azim=-80)

    y1, x1, y2, x2 = roi
    delta_map = np.full((y2 - y1 + 1, x2 - x1 + 1), np.nan)
    delta_map[pixels[:, 1] - y1, pixels[:, 0] - x1] = depth_delta
    color_limit = max(1.0, np.percentile(np.abs(depth_delta), 95))
    ax = fig.add_subplot(1, 3, 3)
    ax.set_facecolor("0.90")
    image = ax.imshow(delta_map, cmap="coolwarm", vmin=-color_limit, vmax=color_limit,
                      extent=(x1 - 0.5, x2 + 0.5, y2 + 0.5, y1 - 0.5), interpolation="nearest")
    ax.set(title="Dual-space minus four-point depth", xlabel="Image column", ylabel="Image row")
    fig.colorbar(image, ax=ax, location="bottom", label="Camera Z difference (mm)")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, default=root / "data/frog/v1",
                        help="Directory of consecutive six-digit JPG frame names")
    parser.add_argument("--intrinsics", type=Path, default=root / "data/calib/intrinsic_calib.npz")
    parser.add_argument("--extrinsics", type=Path, help="Defaults to extrinsic_calib.npz in the sequence")
    parser.add_argument("--frame-range", nargs=2, type=int, default=(57, 139), metavar=("START", "END"),
                        help="Inclusive, zero-based indices into the sequence")
    for name, default in (("wall", WALL_ROI), ("floor", FLOOR_ROI), ("object", OBJECT_ROI)):
        parser.add_argument(f"--{name}-roi", nargs=4, type=int, default=default,
                            metavar=("Y1", "X1", "Y2", "X2"), help="Inclusive pixel bounds")
    parser.add_argument("--wall-rows", nargs=2, type=int, default=WALL_ROWS,
                        help="Baseline sample rows on the wall edge")
    parser.add_argument("--floor-rows", nargs=2, type=int, default=FLOOR_ROWS,
                        help="Baseline sample rows on the floor edge")
    parser.add_argument("--output", type=Path, default=root / "bonus3_comparison.png")
    args = parser.parse_args()

    frame_numbers = sorted(int(p.stem) for p in args.sequence.glob("[0-9]" * 6 + ".jpg"))
    if not frame_numbers or len(frame_numbers) != frame_numbers[-1] - frame_numbers[0] + 1:
        parser.error("--sequence must contain a consecutive sequence of six-digit JPG frames")
    start, end = args.frame_range
    if not 0 <= start <= end < len(frame_numbers):
        parser.error("--frame-range must fall within the sequence")

    images = read_images(f"{args.sequence}/", frame_numbers[0], frame_numbers[-1]).astype(np.float32)
    height, width = images.shape[1:]
    for name, (y1, x1, y2, x2) in (("wall", args.wall_roi), ("floor", args.floor_roi),
                                    ("object", args.object_roi)):
        if not (0 <= y1 < y2 < height and 0 <= x1 < x2 < width):
            parser.error(f"--{name}-roi must be inside the image and span at least two rows and columns")
    with np.load(args.intrinsics) as calibration:
        mtx, dist = calibration["mtx"], calibration["dist"]
    with np.load(args.extrinsics or args.sequence / "extrinsic_calib.npz") as calibration:
        tvec_h, rmat_h, tvec_v, rmat_v = (calibration[key] for key in ("tvec_h", "rmat_h", "tvec_v", "rmat_v"))

    i_max = images.max(axis=0, keepdims=True)
    i_min = images.min(axis=0, keepdims=True)
    images -= (i_max + i_min) / 2
    frames = images[start:end + 1]
    pixels, times, intensities = reconstruction_samples(images, i_max, i_min, start, end, args.object_roi)
    rays = pixel2ray(pixels.astype(np.float64), mtx, dist).squeeze(1)

    normals, offsets = estimate_four_point_planes(
        frames, mtx, dist, tvec_h, rmat_h, tvec_v, rmat_v,
        args.wall_roi, args.floor_roi, args.wall_rows, args.floor_rows,
    )
    baseline = intersect_rays(rays, interpolate_planes(normals, times),
                              interpolate_planes(offsets[:, None], times)[:, 0])

    h_lines = fit_shadow_edges(frames, args.floor_roi, mtx, dist)
    v_lines = fit_shadow_edges(frames, args.wall_roi, mtx, dist)
    omega_h = dual_reference_plane(tvec_h, rmat_h)
    omega_v = dual_reference_plane(tvec_v, rmat_v)
    omegas = estimate_dual_planes(h_lines, v_lines, omega_h, omega_v)
    omega_at_time = interpolate_planes(omegas, times)
    # The original ray/omega dot product has inverse-length units. Apply the
    # near-parallel threshold to the corresponding unit normals.
    lengths = np.linalg.norm(omega_at_time, axis=1)
    valid_lengths = lengths > 0
    dual_normals = np.divide(omega_at_time, lengths[:, None],
                             out=np.full_like(omega_at_time, np.nan), where=valid_lengths[:, None])
    dual_offsets = np.divide(1, lengths, out=np.full_like(lengths, np.nan), where=valid_lengths)
    dual = intersect_rays(rays, dual_normals, dual_offsets)

    print(f"Valid dual shadow planes: {np.isfinite(omegas).all(axis=1).sum()}/{len(omegas)}")
    print(f"Valid points: four-point {np.isfinite(baseline[:, 2]).sum():,}, "
          f"dual-space {np.isfinite(dual[:, 2]).sum():,}")
    plot_comparison(baseline, dual, pixels, intensities, args.object_roi, args.output)
    print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()
