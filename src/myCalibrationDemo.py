"""Calibrate the personal checkerboard and the reference planes for obj1/obj2."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from cp_hw6 import computeExtrinsic


DATA = Path(__file__).resolve().parents[1] / "data"
CHECKERBOARD = (6, 8)  # Inner corners, in OpenCV's (columns, rows) order.
SQUARE_MM = 29.0
# PDF marker-center distances with the four Letter pages joined edge to edge.
PRINTED_PLANE_MM = (498.8, 371.8)


def fit_intrinsics(directory, video_size):
    images = sorted(
        path for path in directory.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg"}
    )
    grid = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), dtype=np.float32)
    grid[:, :2] = SQUARE_MM * np.mgrid[
        0:CHECKERBOARD[0], 0:CHECKERBOARD[1]
    ].T.reshape(-1, 2)
    corners = []
    native_size = None
    for path in images:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Could not read {path}")
        size = gray.shape[::-1]
        if native_size is not None and size != native_size:
            raise ValueError("All calibration JPEGs must have the same dimensions and orientation")
        native_size = size

        # Detect on a smaller image, then refine in the original pixel grid.
        preview = cv2.resize(gray, (size[0] // 4, size[1] // 4), interpolation=cv2.INTER_AREA)
        found, points = cv2.findChessboardCorners(preview, CHECKERBOARD)
        if not found:
            print(f"Checkerboard not detected in {path.name}")
            continue
        points = (points + 0.5) * (np.array(size) / preview.shape[::-1]) - 0.5
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 80, 0.001)
        refined = cv2.cornerSubPix(
            gray, points.astype(np.float32), (11, 11), (-1, -1), criteria
        )
        corners.append(refined)

    if len(corners) < 10:
        raise ValueError(f"Detected the checkerboard in {len(corners)} photos. Need at least 10.")

    # The board covers a limited region in each photo. A centered camera
    # with square pixels and one radial term keeps the fit from extrapolating
    # large higher-order distortion at the frame edges.
    flags = (
        cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
    )
    rms, still_mtx, dist, _, _ = cv2.calibrateCamera(
        [grid] * len(corners), corners, native_size, np.eye(3), None, flags=flags
    )

    # The 16:9 scan frames match a center crop of the 3:2 still image.
    # Use one scale on both axes and align the image centers in pixel coordinates.
    still_extent = np.array(native_size)
    video_extent = np.array(video_size)
    scale = np.max(video_extent / still_extent)
    dx, dy = ((video_extent - 1) - scale * (still_extent - 1)) / 2
    still_to_video = np.array([[scale, 0, dx], [0, scale, dy], [0, 0, 1]])
    print(f"Checkerboard detected in {len(corners)}/{len(images)} photos")
    print(f"Checkerboard RMS: {rms:.3f} still pixels ({rms * scale:.3f} at video scale)")
    return still_to_video @ still_mtx, dist, still_mtx, still_to_video, rms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", nargs="+", choices=("obj1", "obj2"),
                        default=("obj1", "obj2"), help="Frame directories to calibrate")
    parser.add_argument("--frame", type=int, default=1,
                        help="One-based reference frame with all target corners visible")
    parser.add_argument("--floor-mm", type=float, nargs=2, metavar=("DX", "DY"),
                        default=PRINTED_PLANE_MM, help="Floor marker-center width and height")
    parser.add_argument("--wall-mm", type=float, nargs=2, metavar=("DX", "DY"),
                        default=PRINTED_PLANE_MM, help="Wall marker-center width and height")
    parser.add_argument("--intrinsics-only", action="store_true",
                        help="Save the video intrinsics without opening the corner picker")
    args = parser.parse_args()
    if args.frame < 1:
        parser.error("--frame starts at 1")
    if not all(np.isfinite(d) and d > 0 for d in (*args.floor_mm, *args.wall_mm)):
        parser.error("Marker-center dimensions must be finite and positive")

    frames = [DATA / name / f"{args.frame:06d}.jpg" for name in args.sequence]
    sizes = []
    for frame in frames:
        image = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        if image is None:
            parser.error(f"Could not read reference frame {frame}")
        sizes.append(image.shape[::-1])
    if len(set(sizes)) != 1:
        parser.error("The selected sequences must have the same frame dimensions")

    directory = DATA / "my_calib"
    try:
        mtx, dist, still_mtx, still_to_video, rms = fit_intrinsics(directory, sizes[0])
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Intrinsic calibration failed. {error}\n")
    intrinsic_path = directory / "intrinsic_calib.npz"
    np.savez(intrinsic_path, mtx=mtx, dist=dist, image_size=sizes[0],
             still_mtx=still_mtx, still_to_video=still_to_video, rms_still_px=rms)
    print(f"Saved {sizes[0][0]}x{sizes[0][1]} intrinsics to {intrinsic_path}")
    if args.intrinsics_only:
        return

    for frame in frames:
        print(f"Calibrating {frame.parent.name} from {frame.name}. Click the inner "
              "checker junction on each marker in this order: bottom-left, "
              "bottom-right, top-right, top-left.")
        poses = {}
        for key, name, dimensions in (("h", "floor", args.floor_mm), ("v", "wall", args.wall_mm)):
            print(f"Select the {name} markers ({dimensions[0]:g} × {dimensions[1]:g} mm).")
            try:
                tvec, rmat = computeExtrinsic(str(frame), mtx, dist, *dimensions)
            except cv2.error as error:
                parser.exit(1, f"Could not fit the {name} pose. Select all four corners.\n{error}\n")
            finally:
                cv2.destroyAllWindows()
            poses.update({f"tvec_{key}": tvec, f"rmat_{key}": rmat})
        destination = frame.parent / "extrinsic_calib.npz"
        np.savez(destination, **poses, floor_mm=args.floor_mm, wall_mm=args.wall_mm)
        print(f"Saved {destination}")


if __name__ == "__main__":
    main()
