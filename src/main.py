import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from cp_hw6 import pixel2ray

import matplotlib.pyplot as plt

WALL_ROI = (0, 259, 330, 791)
FLOOR_ROI = (655, 191, 767, 831)
OBJECT_ROI = (311, 299, 637, 816)
WALL_ROWS = (100, 200)
FLOOR_ROWS = (690, 730)


def read_images(path, start_idx=1, end_idx=166):
    imgs = []
    for i in range(start_idx, end_idx+1):
        imgs.append(np.array(Image.open(f"{path}{i:06d}.jpg").convert("L")))

    return np.stack(imgs)

def solve_line(xs, ys):
    if len(xs) < 2:
        return np.full(3, np.nan)
    A = np.stack([np.array(xs), np.array(ys), np.ones(len(xs))])
    # print(A.shape)
    U, s, Vh = np.linalg.svd(A.T)
    return Vh[-1]

def find_line_v(d_I, roi=WALL_ROI):
    y1, x1, y2, x2 = roi

    lines = []

    x_coords = np.arange(x1, x2 + 1)
    y_coords = np.arange(y1, y2 + 1)

    for i in range(len(d_I)):
        values = d_I[i, y1:y2 + 1, x1:x2 + 1]  # shape: (rows, cols)

        negative = values < -15

        # Whether a negative value appeared at an earlier x in this row
        seen_negative_before = np.zeros_like(negative, dtype=bool)
        seen_negative_before[:, 1:] = np.maximum.accumulate(
            negative[:, :-1], axis=1
        )

        candidates = (values > 0) & seen_negative_before
        found = candidates.any(axis=1)

        # First qualifying x for each row
        first_col = candidates.argmax(axis=1)

        xs = x_coords[first_col[found]].tolist()
        ys = y_coords[found].tolist()

        lines.append(solve_line(xs, ys))

    return np.stack(lines)

def find_line_h(d_I, roi=FLOOR_ROI):
    y1, x1, y2, x2 = roi

    lines = []

    x_coords = np.arange(x1, x2 + 1)
    y_coords = np.arange(y1, y2 + 1)

    for i in range(len(d_I)):
        values = d_I[i, y1:y2 + 1, x1:x2 + 1]  # shape: (rows, cols)

        negative = values < -15

        # Whether a negative value appeared at an earlier x in this row
        seen_negative_before = np.zeros_like(negative, dtype=bool)
        seen_negative_before[:, 1:] = np.maximum.accumulate(
            negative[:, :-1], axis=1
        )

        candidates = (values > 0) & seen_negative_before
        found = candidates.any(axis=1)

        # First qualifying x for each row
        first_col = candidates.argmax(axis=1)

        xs = x_coords[first_col[found]].tolist()
        ys = y_coords[found].tolist()

        lines.append(solve_line(xs, ys))

    return np.stack(lines)

def find_time(d_I):
    """Find the fractional-frame crossing leading into the first confirmed shadow."""
    first_dark = (d_I < -15).argmax(axis=0)
    last_lit = np.full(first_dark.shape, -1, dtype=np.int32)
    for t, frame in enumerate(d_I):
        last_lit[(t < first_dark) & (frame > 0)] = t

    # If argmax returned zero, there is no earlier lit sample to use.
    ys, xs = np.nonzero(last_lit >= 0)
    t0 = last_lit[ys, xs]
    lit = d_I[t0, ys, xs]
    shadow = d_I[t0 + 1, ys, xs]
    times = np.full(first_dark.shape, np.nan)
    times[ys, xs] = t0 + lit / (lit - shadow)
    return times

def intersection(rays, tvec, rmat):
    alpha  = tvec.T @ rmat[:, 2:] / (rays @ rmat)[:, 2:]

    return rays * alpha

def estimate_four_point_planes(
    scan_frames, mtx, dist, tvec_h, rmat_h, tvec_v, rmat_v,
    wall_roi=WALL_ROI, floor_roi=FLOOR_ROI,
    wall_rows=WALL_ROWS, floor_rows=FLOOR_ROWS,
):
    wall_lines = find_line_v(scan_frames, wall_roi)
    floor_lines = find_line_h(scan_frames, floor_roi)
    normals, offsets, _ = four_point_geometry(
        wall_lines, floor_lines, mtx, dist, tvec_h, rmat_h, tvec_v, rmat_v,
        wall_rows, floor_rows,
    )
    return normals, offsets


def four_point_geometry(
    wall_lines, floor_lines, mtx, dist, tvec_h, rmat_h, tvec_v, rmat_v,
    wall_rows, floor_rows,
):
    samples = []
    for lines, rows, translation, rotation in (
        (wall_lines, wall_rows, tvec_v, rmat_v),
        (floor_lines, floor_rows, tvec_h, rmat_h),
    ):
        a, b, c = lines.T
        for y in rows:
            valid = np.isfinite(lines).all(axis=1) & (a != 0)
            x = -(b[valid] * y + c[valid]) / a[valid]
            points = np.full((len(lines), 3), np.nan)
            if valid.any():
                pixels = np.column_stack((x, np.full(len(x), y)))
                rays = pixel2ray(pixels, mtx, dist).squeeze(1)
                points[valid] = intersection(rays, translation, rotation)
            samples.append(points)

    P1, P2, P3, P4 = samples
    n = np.cross(P2 - P1, P4 - P3)
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, lengths, out=np.full_like(n, np.nan), where=lengths > 0)
    # Keep plane coefficients oriented consistently for interpolation.
    n[np.sum(P1 * n, axis=-1) < 0] *= -1
    rhs = np.sum(P1 * n, axis=-1)
    return n, rhs, np.stack(samples, axis=1)


def save_shadow_calibration(directory, frame_numbers, samples, normals, offsets):
    """Export camera-space shadow geometry with one row per input frame."""
    directory.mkdir(parents=True, exist_ok=True)
    valid = np.isfinite(samples).all(axis=(1, 2)) & np.isfinite(normals).all(axis=1)
    valid &= np.isfinite(offsets)
    samples = np.where(valid[:, None, None], samples, np.nan)
    normals = np.where(valid[:, None], normals, np.nan)
    offsets = np.where(valid, offsets, np.nan)
    np.savez_compressed(directory / "shadow_lines.npz", frame_numbers=frame_numbers,
                        valid=valid, points_camera_mm=samples)
    np.savez_compressed(directory / "shadow_planes.npz", frame_numbers=frame_numbers,
                        valid=valid, P1=samples[:, 0], normals=normals, offsets_mm=offsets)


def reconstruction_samples(d_I, I_max, I_min, start_idx, end_idx, roi=OBJECT_ROI):
    y1, x1, y2, x2 = roi
    rows = slice(y1, y2 + 1)
    cols = slice(x1, x2 + 1)
    time = find_time(d_I[:, rows, cols])
    contrast = (I_max - I_min)[0, rows, cols]
    usable = (time >= start_idx) & (time <= end_idx) & (contrast >= 40)
    ys, xs = np.nonzero(usable)
    if xs.size == 0:
        raise ValueError("No reliable shadow crossings in the reconstruction crop")

    pixels = np.column_stack((xs + x1, ys + y1))
    return pixels, time[ys, xs] - start_idx, I_max[0, ys + y1, xs + x1]


def main():
    parser = argparse.ArgumentParser(description="Reconstruct the supplied frog sweep.")
    parser.add_argument("--output", type=Path,
                        help="Save the plot, cloud and calibration arrays without opening a window")
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[1] / "data"
    sequence = data / "frog/v1"
    imgs = read_images(f"{sequence}/").astype(np.float32)
    I_max = np.max(imgs, axis=0, keepdims=True)
    I_min = np.min(imgs, axis=0, keepdims=True)
    I_shadow = (I_max + I_min) / 2.0
    d_I = imgs - I_shadow

    # Zero-based frame indices for which both reference planes are visible.
    start_idx = 57
    end_idx = 139
    scan_frames = d_I[start_idx:end_idx + 1]
    with np.load(data / "calib/intrinsic_calib.npz") as X:
        mtx, dist = [X[i] for i in ('mtx', 'dist')]
    with np.load(sequence / "extrinsic_calib.npz") as X:
        tvec_h, rmat_h, tvec_v, rmat_v = [X[i] for i in ('tvec_h', 'rmat_h', 'tvec_v', 'rmat_v')]
    wall_lines = find_line_v(scan_frames)
    floor_lines = find_line_h(scan_frames)
    n, rhs, samples = four_point_geometry(
        wall_lines, floor_lines, mtx, dist, tvec_h, rmat_h, tvec_v, rmat_v,
        WALL_ROWS, FLOOR_ROWS,
    )
    pixels, t, intensities = reconstruction_samples(d_I, I_max, I_min, start_idx, end_idx)

    i = np.floor(t).astype(int)
    j = np.ceil(t).astype(int)
    weight = t - i
    normals = (1 - weight[:, None]) * n[i] + weight[:, None] * n[j]
    offsets = (1 - weight) * rhs[i] + weight * rhs[j]

    rays = pixel2ray(pixels.astype(np.float64), mtx, dist).squeeze(1)
    denom = np.sum(rays * normals, axis=1)
    valid = np.isfinite(denom) & np.isfinite(offsets) & (denom > 1e-3) & (offsets > 0)
    points = rays[valid] * (offsets[valid] / denom[valid])[:, None]
    intensities = intensities[valid]
    if len(points) == 0:
        raise ValueError("No forward ray–shadow-plane intersections")
    print(f"Reconstructed {len(points):,} points")

    # Keep isolated extreme depths from setting the scale of the plot.
    low, high = np.percentile(points[:, 2], [0.5, 99.5], method="nearest")
    visible = (points[:, 2] >= low) & (points[:, 2] <= high)
    plot_points = points[visible]

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.scatter(
        plot_points[:, 0], plot_points[:, 1], plot_points[:, 2],
        c=intensities[visible],
        cmap="gray",
        vmin=0, vmax=255,
        s=1,
        depthshade=False,
    )
    ax.set_box_aspect(np.maximum(np.ptp(plot_points, axis=0), 1e-6))
    ax.set(xlabel="Camera X (mm)", ylabel="Camera Y (mm)", zlabel="Camera Z (mm)")
    ax.view_init(elev=-70, azim=-90)
    if args.output is None:
        plt.show()
        return
    frame_count = len(imgs)
    scan = slice(start_idx, end_idx + 1)
    all_samples = np.full((frame_count, 4, 3), np.nan)
    all_normals = np.full((frame_count, 3), np.nan)
    all_offsets = np.full(frame_count, np.nan)
    all_samples[scan], all_normals[scan], all_offsets[scan] = samples, n, rhs
    save_shadow_calibration(args.output, np.arange(1, frame_count + 1),
                            all_samples, all_normals, all_offsets)
    np.savez_compressed(args.output / "point_cloud.npz", points_camera_mm=points,
                        pixels_xy=pixels[valid], gray=intensities, shadow_frame=t[valid] + start_idx + 1)
    fig.savefig(args.output / "frog_reconstruction.png", dpi=160)


if __name__ == "__main__":
    main()
