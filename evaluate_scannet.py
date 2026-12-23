#!/usr/bin/env python3
"""Evaluate Stage II camera motion and video depth on prepared ScanNet sequences."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from robust3r.checkpoints import resolve_demo_backbones, resolve_stage_checkpoints
from robust3r.inference import add_checkpoint_arguments, load_geometry_model, ordered_images


def pose_metrics(pred, reference):
    """Align camera centers once with Sim(3), then score adjacent relative poses."""
    pred = pred.astype(np.float64, copy=True)
    reference = reference.astype(np.float64, copy=True)
    if not np.isfinite(pred).all() or not np.isfinite(reference).all():
        raise ValueError("Camera poses must be finite")
    # The original evaluator converted both trajectories to quaternions.
    pred[:, :3, :3] = Rotation.from_matrix(pred[:, :3, :3]).as_matrix()
    reference[:, :3, :3] = Rotation.from_matrix(reference[:, :3, :3]).as_matrix()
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


def fit_archived_depth(pred, reference):
    """Fit one scale and shift with Adam using the L1 objective in Appendix B.2."""
    import torch

    scale = (reference.median() / pred.median()).detach().reshape(1).requires_grad_()
    shift = torch.zeros_like(scale, requires_grad=True)
    optimizer = torch.optim.Adam([scale, shift], lr=1e-4)
    previous_loss = None
    for _ in range(1000):
        optimizer.zero_grad()
        loss = (scale * pred + shift - reference).abs().sum()
        loss.backward()
        optimizer.step()
        if previous_loss is not None and abs(loss.item() - previous_loss) < 1e-6:
            break
        previous_loss = loss.item()
    return scale.detach() * pred + shift.detach()


def depth_metrics(pred, reference, *, alignment):
    """Fit one scale and shift per sequence and score valid depth pixels."""
    if alignment == "archived":
        import torch

        pred = torch.from_numpy(pred).to("cuda")
        reference = torch.from_numpy(reference).to("cuda")
        valid = torch.isfinite(pred) & torch.isfinite(reference) & (reference > 0) & (reference < 10)
        x, y = pred[valid], reference[valid]
        if y.numel() < 2:
            raise ValueError("Expected at least two valid depth pixels")
        aligned = fit_archived_depth(x, y)
        error = aligned - y
        positive = aligned.clamp_min(1e-5)
        ratio = torch.maximum(positive / y, y / positive)
        return {"valid_pixels": y.numel(), "abs_rel": (error.abs() / y).mean().item(),
                "rmse_m": error.square().mean().sqrt().item(),
                **{f"delta_{t}": (ratio < t).float().mean().item() for t in (1.05, 1.15, 1.25)}}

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


def load_scannet_images(paths):
    """Resize at width 448 on the Pi3 patch grid, then map to the model canvas."""
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    frames = []
    with Image.open(paths[0]) as first:
        height = max(1, round(first.height * 448 / first.width / 14)) * 14
    for path in paths:
        with Image.open(path) as image:
            frames.append(to_tensor(image.convert("RGB").resize((448, height), Image.Resampling.LANCZOS)))
    inputs = torch.stack(frames).to("cuda")
    return torch.nn.functional.interpolate(
        inputs, (336, 448), mode="bilinear", align_corners=False, antialias=True
    ).unsqueeze(0)


def evaluate_sequence(model, folder, args):
    import torch

    images = ordered_images(folder / "color_90")
    reference_poses = np.loadtxt(folder / "pose_90.txt", ndmin=2).reshape(-1, 4, 4)
    if len(images) != 90 or len(reference_poses) != len(images):
        raise ValueError(f"Expected 90 paired RGB frames and poses in {folder}")
    indices = np.arange(0, len(images), args.frame_step)[:args.frame_count]
    if len(indices) < 3:
        raise ValueError("At least three frames are required for geometry evaluation")
    selected = [images[i] for i in indices]
    inputs = load_scannet_images(selected)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        output = model(inputs)
        poses = output["camera_poses"][0].float().cpu().numpy()
        depth = output["local_points"][0, ..., 2].float().cpu().numpy()
    del output, inputs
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
    depth = np.stack([cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)
                      for frame in depth])
    return {"sequence": folder.name, "frames": len(selected),
            **pose_metrics(poses, reference_poses[indices]),
            **depth_metrics(depth, np.stack(ground_truth), alignment=args.depth_alignment)}


def add_evaluation_arguments(parser):
    parser.add_argument("--scene", action="append", help="Repeat to select a subset of sequences")
    parser.add_argument("--frame-step", type=int, default=1, help="Use a larger step for a short check")
    parser.add_argument("--frame-count", type=int, default=90, help="Maximum frames per sequence")
    parser.add_argument("--depth-alignment", choices=("archived", "least-squares"), default="archived",
                        help="Fit one scale and shift per sequence. 'archived' uses L1 with Adam "
                             "for reference depths in (0, 10 m) (default, Tables F.18–F.19). "
                             "'least-squares' uses L2 for all positive finite reference depths.")


def evaluate(root, args):
    if args.frame_step < 1 or args.frame_count < 3:
        raise ValueError("Expected --frame-step >= 1 and --frame-count >= 3")
    folders = {path.parent.name: path.parent for path in sorted(root.glob("*/color_90")) if path.is_dir()}
    selected = args.scene or list(folders)
    if not selected or len(set(selected)) != len(selected) or set(selected) - folders.keys():
        raise ValueError(f"Expected unique prepared ScanNet sequences under {root}")
    resolve_stage_checkpoints(args, include_ggar=False)
    resolve_demo_backbones(args)
    model = load_geometry_model(args)
    results = []
    for name in selected:
        record = evaluate_sequence(model, folders[name], args)
        results.append(record)
        print(json.dumps(record), flush=True)
    pose_keys = ("ate_m", "rpe_translation_m", "rpe_rotation_deg")
    depth_keys = ("abs_rel", "rmse_m", "delta_1.05", "delta_1.15", "delta_1.25")
    summary = {key: float(np.mean([row[key] for row in results])) for key in pose_keys}
    summary.update({key: float(np.average([row[key] for row in results],
                                         weights=[row["valid_pixels"] for row in results]))
                    for key in depth_keys})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"depth_alignment": args.depth_alignment,
                                      "sequences": results, "mean": summary}, indent=2) + "\n")
    print(f"Saved metrics to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prepared HQ or LQ ScanNet tree")
    parser.add_argument("--output", type=Path, required=True, help="Output metrics JSON")
    add_evaluation_arguments(parser)
    add_checkpoint_arguments(parser, include_ggar=False, require_backbones=False)
    args = parser.parse_args()
    try:
        evaluate(args.root, args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
