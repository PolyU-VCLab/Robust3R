#!/usr/bin/env python3
"""Generate fixed-seed simulated degradations for the paper benchmarks."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from robust3r.evaluation.degradation import (
    PRESET, apply_sequence_video_compression, degrade_image, stable_seed,
)
from robust3r.evaluation.scannet_data import SCANNET_TEST_SCENES, extract_scannet


# Dataset-specific RGB layout and seed namespace used by the evaluation scripts.
LAYOUTS = {
    "scannet": ("*/color_90", "", ".jpg"),
    "sintel": ("final/*", "sintel:", ".png"),
    "kitti-pose": ("sequences/*/image_2", "kitti_windows32_v1:", ".png"),
    "kitti-depth": ("image_gathered/*", "kitti:", ".png"),
    "tum-dynamics": ("*/rgb_official90", "tum_official:", ".png"),
}


def write_image(path, image):
    options = [cv2.IMWRITE_JPEG_QUALITY, 95] if path.suffix.lower() == ".jpg" else []
    if not cv2.imwrite(str(path), image, options):
        raise OSError(f"Cannot write image: {path}")


def degrade_sequence(frames, output, seed):
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True)
    targets = []
    source_hw = None
    for path in frames:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read RGB frame: {path}")
        height, width = image.shape[:2]
        if source_hw is None:
            source_hw = height, width
        if source_hw != (height, width):
            raise ValueError(f"Image dimensions change within sequence: {path}")
        target = output / path.name
        degraded = degrade_image(image, rng)
        if height % 2 or width % 2:
            # H.264 yuv420p requires even dimensions. Restore the RGB grid below.
            degraded = cv2.copyMakeBorder(
                degraded, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE,
            )
        write_image(target, degraded)
        targets.append(target)
    apply_sequence_video_compression([str(path) for path in targets], rng)
    if height % 2 or width % 2:
        for path in targets:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            write_image(path, image[:height, :width])


def link_annotation(source, destination):
    if source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def link_annotations(dataset, source, destination, name):
    if dataset == "scannet":
        paths = [Path(name, "depth_90"), Path(name, "pose_90.txt")]
    elif dataset == "sintel":
        paths = [Path("depth", name), Path("camdata_left", name)]
    elif dataset == "kitti-pose":
        paths = [Path("poses", name + ".txt"), Path("sequences", name, "calib.txt")]
    elif dataset == "kitti-depth":
        paths = [Path(part, name) for part in ("groundtruth_depth_gathered", "intrinsics_gathered")]
    else:
        paths = [Path(name, "depth"), Path(name, "groundtruth_official90.txt")]
    for path in paths:
        link_annotation(source / path, destination / path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=LAYOUTS, required=True)
    parser.add_argument("--input-root", type=Path, required=True, help="HQ frames or a ScanNet scans_test directory")
    parser.add_argument("--output-root", type=Path, required=True, help="A new output directory")
    parser.add_argument("--scenes", nargs="+", help="Optional list of sequence names")
    args = parser.parse_args()

    source, destination = args.input_root.resolve(), args.output_root.resolve()
    if destination.exists() or args.output_root.is_symlink():
        parser.error(f"Output already exists: {destination}")
    if not source.is_dir() or source in destination.parents:
        parser.error("Use an existing HQ input root and an output outside it")
    if shutil.which("ffmpeg") is None:
        parser.error("Install FFmpeg with libx264 and put ffmpeg on PATH")
    pattern, prefix, suffix = LAYOUTS[args.dataset]
    suffix_folder = args.dataset in {"scannet", "kitti-pose", "tum-dynamics"}
    sequences = {
        folder.parent.name if suffix_folder else folder.name: folder
        for folder in sorted(source.glob(pattern)) if folder.is_dir()
    }
    raw_scannet = args.dataset == "scannet" and not sequences
    if raw_scannet:
        sequences = {name: source / name / f"{name}.sens" for name in SCANNET_TEST_SCENES}
    selected = args.scenes or list(sequences)
    if not selected or len(set(selected)) != len(selected) or set(selected) - sequences.keys():
        parser.error(f"Expected unique benchmark sequences under {source}")
    if raw_scannet:
        missing = [sequences[name] for name in selected if not sequences[name].is_file()]
        if missing:
            parser.error(f"ScanNet sensor file not found: {missing[0]}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with TemporaryDirectory(prefix="robust3r-lq-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "dataset"
        records = []
        for name in selected:
            folder = sequences[name]
            seed = stable_seed(prefix + name, PRESET)
            if raw_scannet:
                location = Path(name, "color_90")
                with TemporaryDirectory(dir=temporary) as hq:
                    rgb_dir = Path(hq) / "color_90"
                    extract_scannet(folder, rgb_dir, staging / name)
                    frames = sorted(rgb_dir.glob("*.jpg"))
                    degrade_sequence(frames, staging / location, seed)
            else:
                frames = sorted(path for path in folder.glob(f"*{suffix}") if path.is_file())
                if not frames:
                    parser.error(f"No {suffix} frames in {folder}")
                location = folder.relative_to(source)
                degrade_sequence(frames, staging / location, seed)
                link_annotations(args.dataset, source, staging, name)
            records.append({"sequence": name, "rgb_dir": location.as_posix(),
                            "frames": [path.name for path in frames], "seed": seed})
            print(f"{name}: {len(frames)} frames", flush=True)
        manifest = {"dataset": args.dataset, "degradation": PRESET, "sequences": records}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(destination)
    print(f"Saved LQ inputs to {destination}")


if __name__ == "__main__":
    main()
