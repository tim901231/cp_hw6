# CP HW6 · Weakly Structured Light

15-663 Computational Photography, Homework 6. A moving stick shadow
reconstructs the supplied frog and my boot and cap. The two bonus experiments
compare four-point and dual-space geometry and separate direct from indirect
illumination.

The [report](report.pdf) includes the calibration photographs, shadow-edge
diagnostics, point clouds, and comparisons. The editable LaTeX and its
standalone figures are in [report/](report/). The selected reconstruction and
illumination results are in [results/](results/), and reproducible runs write
to the ignored `output/` directory.

## Setup

Tested with Python 3.12, NumPy 2.2.1, OpenCV 4.13, Matplotlib 3.10.6,
and Pillow 11.0.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the following commands from the repository root. Prefix a reconstruction
command with `MPLBACKEND=Agg` to force headless rendering.

## Part 1 · Supplied frog

Merge the full-resolution course JPEGs into `data/calib/` and
`data/frog/v1/`, keeping the committed calibration arrays. The frog sequence
uses `000001.jpg` through `000166.jpg`. The four-point reconstruction uses
frames 58–140, where both reference surfaces are visible.

```bash
python src/main.py --output output/frog
```

This writes the reconstruction plot, point cloud, and shadow-line and
shadow-plane arrays. The committed intrinsics and extrinsics are in
`data/calib/intrinsic_calib.npz` and `data/frog/v1/extrinsic_calib.npz`.
To repeat the interactive course calibration, run
`(cd src && python calibrationDemo.py)` after adding the course JPEGs.

## Part 2 · Boot and cap

The trimmed personal videos `data/obj1.mov` and `data/obj2.mov` are included.
Extract the JPEGs and reconstruct both objects using the committed calibration.

```bash
python src/extract_frames.py
python src/personal_reconstruction.py --output output/personal
```

The reconstruction compares unfiltered frames with a bilateral spatial filter
and a three-frame temporal median. It uses separate wall and floor regions,
manual object outlines, a contrast check, and a floor-height tolerance. It
writes depth comparisons, color point clouds, and shadow geometry per sequence.

To recalibrate, place the ten original checkerboard JPEGs in `data/my_calib/`
and run `python src/myCalibrationDemo.py`. Select the marker junctions in
bottom-left, bottom-right, top-right, top-left order for the floor and wall.
Use `--floor-mm DX DY` and `--wall-mm DX DY` for measured marker-center
dimensions, or `--intrinsics-only` to skip the interactive pose fit. The
Letter print targets are in [data/targets/](data/targets/). The report includes
all ten views.

## Bonus experiments

### Dual-space geometry

```bash
python src/bonu3.py --output output/bonus3_comparison.png
```

This compares dual-space and four-point reconstruction on the frog using the
same fractional crossing times. The Part 2 command above gives the
corresponding comparison for the boot and cap.

### Direct and indirect illumination

Supply the exposure-bracket JPEGs listed in
[`data/exposure_stack/bracket.csv`](data/exposure_stack/bracket.csv), along with
the capture videos. The report uses `DSC_0083.MOV`, `DSC_0084.MOV`, and
`new_video.mov` from `data/exposure_stack/`.

```bash
python src/bonus4.py --bracket data/exposure_stack/bracket.csv \
  --average-lit 0 96 --shadow-average 3 --output output/bonus4 \
  data/exposure_stack/DSC_0083.MOV data/exposure_stack/DSC_0084.MOV \
  data/exposure_stack/new_video.mov
```

The script saves the inverse response, exposure-stack comparison, and
separated components. The report's mirror panel additionally shows a
three-times-brightened display of the indirect image. The response was fit
from ISO 200 stills and applied approximately to ISO 12800 videos.

## Submitted arrays

| Array | Location and contents |
|---|---|
| `intrinsic_calib.npz` | `data/calib/` for the frog and `data/my_calib/` for the personal videos. Includes `mtx` and `dist`. |
| `extrinsic_calib.npz` | In `data/frog/v1/`, `data/obj1/`, and `data/obj2/`. Contains the wall and floor translations and rotations. |
| `shadow_lines.npz` | In each sequence directory. `points_camera_mm` has shape `(frames, 4, 3)` and contains P1 and P2 on the wall, followed by P3 and P4 on the floor. |
| `shadow_planes.npz` | In each sequence directory. Contains the plane point `P1`, unit `normals`, and `offsets_mm` for the plane equation `normals · X = offsets_mm`. |
| Personal point clouds | `results/personal/obj1_point_cloud.npz` and `obj2_point_cloud.npz` include camera-space points in mm, RGB colors, source pixels, and paired four-point reconstructions. |

The shadow arrays use one-based `frame_numbers` and include a Boolean
`valid` mask. Frames outside the usable sweep or without sufficient edge
support are represented by NaNs. Untrimmed videos, extracted JPEGs, original
calibration and exposure photos, and the course handout are outside the
commit.

## Build the report

The committed PDF and report source both use the selected figures in this
repository. From the root, run the following with a TeX distribution installed.

```bash
(cd report && pdflatex -interaction=nonstopmode -halt-on-error report.tex && \
  pdflatex -interaction=nonstopmode -halt-on-error report.tex)
cp report/report.pdf report.pdf
```
