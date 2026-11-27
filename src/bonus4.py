"""Separate direct and indirect illumination from a fixed-exposure shadow sweep."""

import argparse
import csv
import re
from collections import deque
from fractions import Fraction
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def calibrate_response(manifest):
    """Fit an inverse response LUT from a CSV with filename and seconds columns."""
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"filename", "seconds"}.issubset(reader.fieldnames or []):
            raise ValueError("The bracket CSV needs filename and seconds columns")
        exposures = sorted(
            (float(Fraction(row["seconds"].strip())), manifest.parent / row["filename"].strip())
            for row in reader
        )
    times = np.array([seconds for seconds, _ in exposures], dtype=np.float32)
    if len(np.unique(times)) < 3 or not np.isfinite(times).all() or np.any(times <= 0):
        raise ValueError("Use at least three distinct, positive exposure times")

    images = [read_rgb(path) for _, path in exposures]
    if any(image.shape != images[0].shape for image in images):
        raise ValueError("The exposure images must all have the same shape")
    # OpenCV solves the response independently for each input channel, here RGB.
    response = cv2.createCalibrateDebevec().process(images, times).reshape(256, 3)
    if not np.isfinite(response).all() or np.any(response <= 0):
        raise ValueError("Response calibration failed. Check exposure times and bracket coverage")
    return response, images, times


def srgb_response():
    """Use a nominal sRGB response for a demonstration without a measured bracket."""
    encoded = np.arange(256, dtype=np.float32) / 255
    linear = np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)
    return np.repeat(linear[:, None], 3, axis=1)


def linearize(image, response):
    return response[image, np.arange(3)]


def iter_frames(path):
    """Yield RGB frames from a video or a naturally sorted image directory."""
    if path.is_dir():
        files = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        files.sort(key=lambda p: [int(part) if part.isdecimal() else part.lower()
                                  for part in re.split(r"(\d+)", p.name)])
        for file in files:
            yield read_rgb(file)
        return

    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Could not open video: {path}")
        while True:
            ok, frame = video.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        video.release()


def separate(frames, response, lit_index=0, shadow_index=None, *, lit_range=None, shadow_average=1):
    """Estimate illumination in linear RGB, optionally averaging noise temporally."""
    if lit_range is not None and not 0 <= lit_range[0] < lit_range[1]:
        raise ValueError("The lit range must be nonempty and start at a nonnegative frame index")
    if shadow_average < 1:
        raise ValueError("Shadow averaging needs at least one frame")
    lit = shadow = brightest = darkest = None
    shape = None
    lit_sum = rolling_sum = None
    shadow_window = deque()
    strongest_shadow = -np.inf
    count = 0
    for index, frame in enumerate(frames):
        linear = linearize(frame, response)
        if shape is None:
            shape = linear.shape
        elif linear.shape != shape:
            raise ValueError("All sweep frames must have the same shape")

        if lit_range is None:
            if brightest is None:
                brightest = linear.copy()
            np.maximum(brightest, linear, out=brightest)
        elif lit_range[0] <= index < lit_range[1]:
            if lit_sum is None:
                lit_sum = np.zeros_like(linear)
            lit_sum += linear

        shadow_sample = linear
        if shadow_average > 1:
            # Take the minimum over short means so one noisy dark sample cannot dominate.
            if rolling_sum is None:
                rolling_sum = np.zeros_like(linear)
            if len(shadow_window) == shadow_average:
                rolling_sum -= shadow_window.popleft()
            shadow_window.append(linear)
            rolling_sum += linear
            shadow_sample = rolling_sum if len(shadow_window) == shadow_average else None
        if shadow_sample is not None:
            if darkest is None:
                darkest = shadow_sample.copy()
            else:
                np.minimum(darkest, shadow_sample, out=darkest)

        if index == lit_index:
            lit = frame
            lit_mean = linear.mean()
        if shadow_index is None and lit is not None and index > lit_index:
            # Pick a visibly shadowed frame after the fully lit reference.
            shadow_strength = lit_mean - linear.mean()
            if shadow_strength > strongest_shadow:
                shadow, strongest_shadow = frame, shadow_strength
        elif index == shadow_index:
            shadow = frame
        count += 1

    if count < 2:
        raise ValueError("The sweep needs at least two readable frames")
    if lit is None or shadow is None:
        raise ValueError("Choose valid lit and shadow frames within the sweep")
    if darkest is None:
        raise ValueError("The shadow averaging window is longer than the sweep")
    darkest /= shadow_average
    if lit_range is not None:
        if count < lit_range[1]:
            raise ValueError("The lit averaging range extends past the last frame")
        brightest = lit_sum / (lit_range[1] - lit_range[0])
        np.minimum(darkest, brightest, out=darkest)
    return lit, shadow, brightest - darkest, darkest, brightest, count


def display_rgb(linear, white):
    scaled = np.clip(linear / white, 0, 1)
    return np.where(scaled <= 0.0031308, scaled * 12.92, 1.055 * scaled ** (1 / 2.4) - 0.055)


def save_calibration(response, images, times, output):
    fig, ax = plt.subplots(figsize=(6.2, 3.8), layout="constrained")
    for index, (channel, color) in enumerate(zip("RGB", ("#be3838", "#31804c", "#2857ad"))):
        ax.plot(response[:, index], label=channel, color=color)
    ax.set(xlabel="Encoded intensity", ylabel="Relative linear exposure", yscale="log",
           title="Estimated inverse camera response")
    ax.legend()
    fig.savefig(output / "camera_response.png", dpi=150)
    plt.close(fig)

    columns = min(len(images), 5)
    groups = (len(images) + columns - 1) // columns
    white = float(response.max())
    fig, axes = plt.subplots(2 * groups, columns, figsize=(2.6 * columns, 3.7 * groups),
                             squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for index, (image, seconds) in enumerate(zip(images, times)):
        group, col = divmod(index, columns)
        before, after = axes[2 * group:2 * group + 2, col]
        before.imshow(image)
        before.set_title(f"Encoded · {seconds:.4g} s")
        after.imshow(np.clip(linearize(image, response) / white, 0, 1))
        after.set_title("Linear samples")
    fig.savefig(output / "exposure_bracket.png", dpi=145)
    plt.close(fig)


def save_scene(destination, lit, shadow, direct, indirect, brightest, assumption, *, lit_averaged=False):
    # Use one display scale for the two components so brightness is comparable.
    white = max(float(np.percentile(brightest, 99.5)), np.finfo(np.float32).eps)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), layout="constrained")
    suffix = " · assumed sRGB" if assumption else ""
    fig.suptitle(f"Direct and indirect illumination{suffix}")
    lit_panel = display_rgb(brightest, white) if lit_averaged else lit
    lit_title = "Fully lit (temporal mean)" if lit_averaged else "Fully lit"
    panels = (lit_panel, shadow, display_rgb(direct, white), display_rgb(indirect, white))
    for ax, title, image in zip(axes.flat, (lit_title, "Stick shadow", "Direct", "Indirect"), panels):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(destination, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path, nargs="+", help="Sweep videos or directories of RGB frames")
    calibration = parser.add_mutually_exclusive_group(required=True)
    calibration.add_argument("--bracket", type=Path, help="CSV with filename and seconds columns")
    calibration.add_argument("--assume-srgb", action="store_true", help="Run a demo without a measured response")
    parser.add_argument("--lit-frame", type=int, default=0, help="Zero-based unshadowed reference index")
    parser.add_argument("--shadow-frame", type=int, help="Zero-based shadow reference index")
    parser.add_argument("--average-lit", type=int, nargs=2, metavar=("START", "STOP"),
                        help="Average linear RGB over a shadow-free interval, zero-based with STOP exclusive")
    parser.add_argument("--shadow-average", type=int, default=1, metavar="FRAMES",
                        help="Average this many consecutive frames before taking the temporal minimum")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the report figures")
    args = parser.parse_args()
    if args.lit_frame < 0 or args.shadow_frame is not None and (
        args.shadow_frame < 0 or args.shadow_frame == args.lit_frame
    ):
        parser.error("Reference frame indices must be nonnegative and distinct")

    try:
        args.output.mkdir(parents=True, exist_ok=True)
        if args.bracket:
            response, images, times = calibrate_response(args.bracket)
            save_calibration(response, images, times, args.output)
        else:
            response = srgb_response()

        for index, scene in enumerate(args.scenes, 1):
            lit, shadow, direct, indirect, brightest, count = separate(
                iter_frames(scene), response, args.lit_frame, args.shadow_frame,
                lit_range=args.average_lit, shadow_average=args.shadow_average,
            )
            destination = args.output / f"{index:02d}_{scene.stem}_separation.png"
            save_scene(destination, lit, shadow, direct, indirect, brightest, args.assume_srgb,
                       lit_averaged=args.average_lit is not None)
            print(f"{scene.name}: {count} frames, {lit.shape[1]} × {lit.shape[0]} pixels. Saved {destination}")
    except (OSError, ValueError, ZeroDivisionError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
