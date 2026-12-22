#!/usr/bin/env python3
"""Run Robust3R on a nine-frame RGB sequence and save geometry and restored RGB."""

import argparse
import json
from pathlib import Path

from robust3r.checkpoints import HF_REPO_ID, resolve_stage_checkpoints

CLIP_FRAMES = 9
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def add_checkpoint_arguments(parser, *, include_ggar=True, require_backbones=True):
    parser.add_argument("--cqcd-checkpoint", type=Path, help="Local Stage I checkpoint")
    parser.add_argument("--rgdd-checkpoint", type=Path, help="Local Stage II checkpoint")
    if include_ggar:
        parser.add_argument("--ggar-checkpoint", type=Path, help=f"Local Stage III checkpoint (default: {HF_REPO_ID})")
    parser.add_argument("--pi3-pretrained", required=require_backbones, help="Pi3 weights directory or model ID")
    parser.add_argument("--spark-checkpoint", type=Path, required=require_backbones, help="SparkVSR weights directory")
    parser.add_argument("--spark-repo", type=Path, default=Path(__file__).resolve().parent / "third_party/SparkVSR")
    parser.add_argument("--seed", type=int, default=20260812)


def ordered_images(directory):
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def load_geometry_model(args, *, exact_s1_camera=False):
    from omegaconf import OmegaConf
    from robust3r.evaluation.model_loader import build_model

    model_config = OmegaConf.create({
        "device": "cuda",
        "pi3": {"pretrained_model_name_or_path": args.pi3_pretrained},
        "model": {
            "name": "pi3_spark_taskdual",
            "pi3_lora_path": str(args.cqcd_checkpoint),
            "pi3_full_spark_parallel_path": str(args.rgdd_checkpoint),
            "spark_checkpoint": str(args.spark_checkpoint),
            "spark_repo": str(args.spark_repo),
            "pi3_spark_eval_seed": args.seed,
            "taskdual_exact_s1_camera": exact_s1_camera,
        },
    })
    return build_model(model_config)


def reconstruct_clip(images, args):
    """Save the geometry, frame transforms and GGAR colors for one clip."""
    if len(images) != CLIP_FRAMES:
        raise ValueError(f"Expected {CLIP_FRAMES} ordered images, found {len(images)}")
    import numpy as np
    from PIL import Image
    import torch
    from robust3r.evaluation.image_canvas import load_letterboxed_images
    from robust3r.evaluation.model_loader import _sha256
    from robust3r.stages.ggar_inference import extract, RGBHead, decode

    if not torch.cuda.is_available():
        raise ValueError("Inference requires a CUDA GPU")
    stage3 = torch.load(args.ggar_checkpoint, map_location="cpu", weights_only=False)
    for stage, checkpoint in (("p1", args.cqcd_checkpoint), ("s2", args.rgdd_checkpoint)):
        expected = stage3.get(f"{stage}_sha256")
        if expected and expected != _sha256(checkpoint):
            raise ValueError(f"{stage.upper()} checkpoint does not match the GGAR checkpoint")
    config = stage3["config"]
    if config["gate"] != "confidence" or config["source"] not in {"camera", "point"}:
        raise ValueError("The GGAR checkpoint must use confidence-gated geometry features")

    frames, transforms = load_letterboxed_images(images, device="cuda")
    if len({(t.top, t.left, t.resized_hw) for t in transforms}) != 1:
        raise ValueError("All nine frames must have the same aspect ratio for confidence gating")
    transform = transforms[0]
    rect = {
        "top": transform.top,
        "left": transform.left,
        "height": transform.resized_hw[0],
        "width": transform.resized_hw[1],
    }
    with torch.inference_mode():
        wrapper = load_geometry_model(args)
        head = RGBHead(config["dim"], config["hidden"]).to("cuda").eval()
        head.load_state_dict(stage3["head"], strict=True)
        base, features, grid, gate, gate_stats, geometry = extract(
            wrapper, frames, config, args.seed, rect,
        )
        restored = decode(wrapper, head(base, features, grid, gate), frames=len(images))[0]

    args.output.mkdir(parents=True, exist_ok=True)
    restored_dir = args.output / "restored"
    restored_dir.mkdir(exist_ok=True)
    for path, image, mapping in zip(images, restored, transforms):
        cropped = mapping.crop(image.float().cpu())
        resized = torch.nn.functional.interpolate(
            cropped[None], size=mapping.original_hw, mode="bilinear", align_corners=False,
        )[0]
        rgb = (resized.permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8)
        Image.fromarray(rgb).save(restored_dir / f"{path.stem}.png")

    def cpu_numpy(key):
        return geometry[key][0].float().cpu().numpy()

    local_points = cpu_numpy("local_points")
    np.savez_compressed(
        args.output / "geometry.npz",
        camera_poses=cpu_numpy("camera_poses"),
        local_points=local_points,
        depth=local_points[..., 2],
        confidence=torch.sigmoid(geometry["conf"][0].float()).cpu().numpy(),
    )
    (args.output / "frames.json").write_text(json.dumps({
        "images": [str(path) for path in images],
        "canvas_hw": list(transform.canvas_hw),
        "transforms": [vars(mapping) for mapping in transforms],
        "gate": gate_stats,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Folder with nine ordered RGB frames")
    parser.add_argument("--output", type=Path, required=True)
    add_checkpoint_arguments(parser)
    args = parser.parse_args()
    try:
        images = ordered_images(args.images)
        if len(images) != CLIP_FRAMES:
            parser.error(f"Expected {CLIP_FRAMES} ordered images, found {len(images)}")
        resolve_stage_checkpoints(args)
        reconstruct_clip(images, args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
