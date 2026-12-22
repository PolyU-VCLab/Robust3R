#!/usr/bin/env python3
"""Download weights, reconstruct an RGB clip, or run the ScanNet benchmark."""

import argparse
from pathlib import Path

from evaluate_scannet import add_evaluation_arguments, evaluate
from robust3r.checkpoints import resolve_demo_backbones, resolve_stage_checkpoints
from robust3r.inference import CLIP_FRAMES, add_checkpoint_arguments, ordered_images, reconstruct_clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download-weights", action="store_true", help="Cache the paper weights for inference")
    mode.add_argument("--images", type=Path, help=f"Folder with {CLIP_FRAMES} ordered RGB frames")
    mode.add_argument("--input-root", type=Path, help="Prepared benchmark root")
    parser.add_argument("--dataset", choices=("scannet",), default="scannet")
    parser.add_argument("--output", type=Path, help="Clip output directory or benchmark metrics JSON")
    add_evaluation_arguments(parser)
    add_checkpoint_arguments(parser, require_backbones=False)
    args = parser.parse_args()

    if not args.download_weights and args.output is None:
        parser.error("--output is required for inference")
    try:
        if args.download_weights:
            resolve_stage_checkpoints(args)
            resolve_demo_backbones(args)
        elif args.input_root is not None:
            evaluate(args.input_root, args)
        else:
            images = ordered_images(args.images)
            if len(images) != CLIP_FRAMES:
                raise ValueError(f"Expected {CLIP_FRAMES} ordered images, found {len(images)}")
            resolve_stage_checkpoints(args)
            resolve_demo_backbones(args)
            reconstruct_clip(images, args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
