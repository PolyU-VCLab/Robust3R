#!/usr/bin/env python3
"""Evaluate Stage II camera motion and video depth on prepared ScanNet sequences."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from robust3r.checkpoints import resolve_stage_checkpoints
from test import add_checkpoint_arguments, load_geometry_model, ordered_images


def pose_metrics(pred, reference):
    """Align camera centers once with Sim(3), then score adjacent relative poses."""
    pred = pred.astype(np.float64, copy=True)
    reference = reference.astype(np.float64, copy=False)
    if not np.isfinite(pred).all() or not np.isfinite(reference).all():
        raise ValueError("Camera poses must be finite")
    x, y = pred[:, :3, 3], reference[:, :3, 3]
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    x_centered, y_centered = x - x_mean, y - y_mean
    variance = np.sum(x_centered ** 2)
    if variance <= 1e-15:
        raise ValueError("Cannot align a constant predicted camera trajectory")
    u, singular, vh = np.linalg.svd(y_centered.T @ x_centered)
    parity = np.diag([1., 1., np.linalg.det(u @ vh)])
    rotation = u @ parity @ vh
    scale = np.sum(singular * parity.diagonal()) / variance
    pred[:, :3, 3] = scale * (x_centered @ rotation.T) + y_mean
    pred[:, :3, :3] = rotation @ pred[:, :3, :3]
    ate = np.sqrt(np.mean(np.sum((pred[:, :3, 3] - y) ** 2, axis=1)))
    pred_motion = np.linalg.solve(pred[:-1], pred[1:])
    ref_motion = np.linalg.solve(reference[:-1], reference[1:])
    residual = np.linalg.solve(ref_motion, pred_motion)
    translation = np.linalg.norm(residual[:, :3, 3], axis=1)
    cosine = (np.trace(residual[:, :3, :3], axis1=1, axis2=2) - 1) / 2
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return {"ate_m": float(ate), "rpe_translation_m": float(np.sqrt(np.mean(translation ** 2))),
            "rpe_rotation_deg": float(np.sqrt(np.mean(angle ** 2)))}


def depth_metrics(pred, reference):
    """Fit one scale and shift over all valid pixels in the sequence."""
    valid = np.isfinite(pred) & np.isfinite(reference) & (reference > 0)
    x, y = pred[valid].astype(np.float64), reference[valid].astype(np.float64)
    if len(y) < 2:
        raise ValueError("Expected at least two valid depth pixels")
    x_mean, y_mean = x.mean(), y.mean()
    x_centered = x - x_mean
    variance = np.dot(x_centered, x_centered)
    scale = np.dot(x_centered, y - y_mean) / variance if variance else 0.0
    aligned = scale * x_centered + y_mean
    error = aligned - y
    ratio = np.full_like(y, np.inf)
    positive = aligned > 0
    ratio[positive] = np.maximum(aligned[positive] / y[positive], y[positive] / aligned[positive])
    return {"valid_pixels": len(y), "abs_rel": float(np.mean(np.abs(error) / y)),
            "rmse_m": float(np.sqrt(np.mean(error ** 2))),
            **{f"delta_{t}": float(np.mean(ratio < t)) for t in (1.05, 1.15, 1.25)}}


def evaluate_sequence(model, folder, args):
    import torch
    from robust3r.evaluation.image_canvas import load_letterboxed_images, restore_dense_predictions

    images = ordered_images(folder / "color_90")
    reference_poses = np.loadtxt(folder / "pose_90.txt", ndmin=2).reshape(-1, 4, 4)
    if len(images) != 90 or len(reference_poses) != len(images):
        raise ValueError(f"Expected 90 paired RGB frames and poses in {folder}")
    indices = np.arange(0, len(images), args.frame_step)[:args.frame_count]
    if len(indices) < 3:
        raise ValueError("At least three frames are required for geometry evaluation")
    selected = [images[i] for i in indices]
    inputs, transforms = load_letterboxed_images(selected, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(inputs)
        poses = output["camera_poses"][0].float().cpu().numpy()
        depth = restore_dense_predictions(output["local_points"][0, ..., 2].float().unsqueeze(1),
                                          transforms)[:, 0].cpu().numpy()
    ground_truth = []
    for image in selected:
        path = folder / "depth_90" / (image.stem + ".png")
        reference = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if reference is None or reference.ndim != 2:
            raise ValueError(f"Invalid depth map: {path}")
        ground_truth.append(reference.astype(np.float32) / 1000.0)
    sizes = {value.shape for value in ground_truth}
    if len(sizes) != 1:
        raise ValueError(f"Depth dimensions change within {folder}")
    height, width = ground_truth[0].shape
    depth = np.stack([cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                      for frame in depth])
    return {"sequence": folder.name, "frames": len(selected),
            **pose_metrics(poses, reference_poses[indices]),
            **depth_metrics(depth, np.stack(ground_truth))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prepared HQ or LQ ScanNet tree")
    parser.add_argument("--scene", action="append", help="Repeat to select a subset of sequences")
    parser.add_argument("--frame-step", type=int, default=1, help="Use a larger step for a short check")
    parser.add_argument("--frame-count", type=int, default=90, help="Maximum frames per sequence")
    parser.add_argument("--output", type=Path, required=True, help="Output metrics JSON")
    add_checkpoint_arguments(parser, include_ggar=False)
    args = parser.parse_args()
    if args.frame_step < 1 or args.frame_count < 3:
        parser.error("Expected --frame-step >= 1 and --frame-count >= 3")
    folders = {path.parent.name: path.parent for path in sorted(args.root.glob("*/color_90")) if path.is_dir()}
    selected = args.scene or list(folders)
    if not selected or len(set(selected)) != len(selected) or set(selected) - folders.keys():
        parser.error(f"Expected unique prepared ScanNet sequences under {args.root}")
    try:
        resolve_stage_checkpoints(args, include_ggar=False)
        model = load_geometry_model(args)
        results = []
        for name in selected:
            record = evaluate_sequence(model, folders[name], args)
            results.append(record)
            print(json.dumps(record), flush=True)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    pose_keys = ("ate_m", "rpe_translation_m", "rpe_rotation_deg")
    depth_keys = ("abs_rel", "rmse_m", "delta_1.05", "delta_1.15", "delta_1.25")
    summary = {key: float(np.mean([row[key] for row in results])) for key in pose_keys}
    summary.update({key: float(np.average([row[key] for row in results],
                                         weights=[row["valid_pixels"] for row in results]))
                    for key in depth_keys})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"sequences": results, "mean": summary}, indent=2) + "\n")
    print(f"Saved metrics to {args.output}")


if __name__ == "__main__":
    main()
