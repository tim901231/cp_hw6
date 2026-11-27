"""Decode the two personal MOV files into numbered JPEG frames."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2


DATA = Path(__file__).resolve().parents[1] / "data"


def extract(name):
    source = DATA / f"{name}.mov"
    output = DATA / name
    output.mkdir(exist_ok=True)
    if any(output.glob("[0-9]" * 6 + ".jpg")):
        raise FileExistsError(f"{output} already contains numbered JPEGs")

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Could not open {source}")

    count = 0
    try:
        with TemporaryDirectory(dir=output) as staging:
            staging = Path(staging)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                count += 1
                target = staging / f"{count:06d}.jpg"
                if not cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 97]):
                    raise OSError(f"Could not write {target}")
            if count == 0:
                raise ValueError(f"No frames decoded from {source}")
            for frame in staging.iterdir():
                frame.rename(output / frame.name)
    finally:
        capture.release()
    print(f"{name}: extracted {count} JPEGs to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", nargs="*", default=["obj1", "obj2"],
                        metavar="SEQUENCE", help="obj1 or obj2 (default: both)")
    args = parser.parse_args()
    if any(name not in {"obj1", "obj2"} for name in args.sequences):
        parser.error("Available sequences: obj1 and obj2")
    for name in args.sequences:
        extract(name)


if __name__ == "__main__":
    main()
