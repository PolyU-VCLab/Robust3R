#!/usr/bin/env python3
"""Reconstruct a degraded video clip and open the colored point cloud in Viser."""

import argparse
import json
from pathlib import Path
from threading import Event

from test import CLIP_FRAMES, add_checkpoint_arguments, ordered_images, reconstruct_clip

from robust3r.checkpoints import HF_REPO_ID, resolve_stage_checkpoints


def extract_video_frames(video, output, start_frame, frame_step):
    import av

    frames = []
    with av.open(str(video)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {video}")
        for index, frame in enumerate(container.decode(video=0)):
            if index < start_frame or (index - start_frame) % frame_step:
                continue
            frames.append((index, frame.to_image()))
            if len(frames) == CLIP_FRAMES:
                break
    if len(frames) != CLIP_FRAMES:
        raise ValueError(
            f"Found {len(frames)} of {CLIP_FRAMES} requested frames in {video}. "
            "Choose an earlier --start-frame or a smaller --frame-step."
        )

    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, rgb in frames:
        path = output / f"{index:08d}.png"
        rgb.save(path)
        paths.append(path)
    return paths


def load_point_cloud(directory):
    """Map valid canvas pixels and their restored colors into world coordinates."""
    import numpy as np
    from PIL import Image

    metadata = json.loads((directory / "frames.json").read_text())
    with np.load(directory / "geometry.npz", allow_pickle=False) as geometry:
        points = geometry["local_points"]
        confidence = geometry["confidence"]
        poses = geometry["camera_poses"]

    frame_count = len(metadata["images"])
    height, width = metadata["canvas_hw"]
    if confidence.shape == (frame_count, height, width, 1):
        confidence = confidence[..., 0]
    if (
        frame_count == 0
        or points.shape != (frame_count, height, width, 3)
        or confidence.shape != points.shape[:-1]
        or poses.shape != (frame_count, 4, 4)
        or len(metadata["transforms"]) != frame_count
        or not np.isfinite(poses).all()
    ):
        raise ValueError(f"Inconsistent geometry or frame metadata in {directory}")

    all_points, all_colors, all_confidence, all_frames = [], [], [], []
    for index, (image_path, transform) in enumerate(zip(metadata["images"], metadata["transforms"])):
        top, left = transform["top"], transform["left"]
        content_h, content_w = transform["resized_hw"]
        if not (0 <= top < top + content_h <= height and 0 <= left < left + content_w <= width):
            raise ValueError(f"Invalid content rectangle for frame {index + 1}")
        content = (index, slice(top, top + content_h), slice(left, left + content_w))
        xyz = points[content]
        scores = confidence[content]
        valid = np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0) & np.isfinite(scores)
        restored = directory / "restored" / f"{Path(image_path).stem}.png"
        with Image.open(restored) as image:
            rgb = np.asarray(image.convert("RGB").resize((content_w, content_h), Image.Resampling.BILINEAR))
        pose = poses[index]
        all_points.append(xyz[valid] @ pose[:3, :3].T + pose[:3, 3])
        all_colors.append(rgb[valid])
        all_confidence.append(scores[valid])
        all_frames.append(np.full(valid.sum(), index, dtype=np.int32))

    world_points = np.concatenate(all_points)
    if not len(world_points):
        raise ValueError("Reconstruction contains no valid points")
    return (world_points, np.concatenate(all_colors), np.concatenate(all_confidence),
            np.concatenate(all_frames), poses)


def show_reconstruction(directory, args):
    import numpy as np
    import viser

    points, colors, confidence, frame_ids, poses = load_point_cloud(directory)
    confident_points = points[confidence >= args.confidence]
    if not len(confident_points):
        raise ValueError("No points meet --confidence. Try a lower threshold.")
    center = np.median(confident_points, axis=0)
    points -= center
    cameras = poses[:, :3, 3] - center
    radius = max(float(np.quantile(np.linalg.norm(confident_points - center, axis=1), 0.95)), 1e-3)
    point_size = radius * 0.004
    up = -poses[0, :3, 1]
    position = cameras[0] - 1.4 * radius * poses[0, :3, 2] + 0.35 * radius * up
    sample_order = np.random.default_rng(args.seed).permutation(len(points))
    points, colors, confidence, frame_ids = (
        values[sample_order] for values in (points, colors, confidence, frame_ids)
    )

    # Reuse the bundled viewer if the installed wheel has an older build timestamp.
    if (Path(viser.__file__).parent / "client/build/index.html").is_file():
        from viser import _client_autobuild
        _client_autobuild.ensure_client_is_built = lambda: None

    server = viser.ViserServer(host=args.host, port=args.port, label="Robust3R")
    server.scene.set_up_direction(up)
    server.initial_camera.position = position
    server.initial_camera.look_at = (0.0, 0.0, 0.0)
    server.initial_camera.up = up
    server.initial_camera.near = max(radius * 0.001, 1e-4)
    server.initial_camera.far = max(float(np.linalg.norm(position)) + 20 * radius, 1.0)

    frame = server.gui.add_dropdown(
        "Frame", options=("All", *(str(i + 1) for i in range(len(poses)))), initial_value="All"
    )
    threshold = server.gui.add_slider("Confidence", min=0.0, max=1.0, step=0.01, initial_value=args.confidence)
    size = server.gui.add_slider(
        "Point size", min=point_size / 4, max=4 * point_size, step=point_size / 20, initial_value=point_size
    )

    def visible_indices():
        mask = confidence >= threshold.value
        if frame.value != "All":
            mask &= frame_ids == int(frame.value) - 1
        return np.flatnonzero(mask)[:args.max_points]

    indices = visible_indices()
    cloud = server.scene.add_point_cloud(
        "/reconstruction", points=points[indices], colors=colors[indices],
        point_size=point_size, point_shape="circle", precision="float32",
    )
    if len(cameras) > 1:
        trajectory = server.scene.add_line_segments(
            "/camera_trajectory", points=np.stack((cameras[:-1], cameras[1:]), axis=1),
            colors=(255, 186, 60), line_width=3,
        )
        show_cameras = server.gui.add_checkbox("Camera trajectory", initial_value=True)

        @show_cameras.on_update
        async def toggle_trajectory(event):
            trajectory.visible = event.target.value

    @threshold.on_update
    @frame.on_update
    async def update_cloud(_event):
        indices = visible_indices()
        with server.atomic():
            cloud.points = points[indices]
            cloud.colors = colors[indices]

    @size.on_update
    async def update_point_size(event):
        cloud.point_size = event.target.value

    try:
        Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"Stage checkpoints default to {HF_REPO_ID}. Pass local paths to override them.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Degraded video file")
    source.add_argument("--images", type=Path, help=f"Folder of {CLIP_FRAMES} ordered RGB frames")
    source.add_argument("--predictions", type=Path, help="Existing output directory from test.py or demo.py")
    parser.add_argument("--output", type=Path, help="Output directory for a new reconstruction")
    parser.add_argument("--start-frame", type=int, default=0, help="Zero-based starting frame in --video")
    parser.add_argument("--frame-step", type=int, default=1, help="Frame interval in --video")
    parser.add_argument("--no-viewer", action="store_true", help="Save predictions and exit")
    parser.add_argument("--host", default="127.0.0.1", help="Viser bind address")
    parser.add_argument("--port", type=int, default=8080, help="Viser HTTP port")
    parser.add_argument("--confidence", type=float, default=0.1, help="Minimum point confidence in the viewer")
    parser.add_argument("--max-points", type=int, default=250_000, help="Maximum points displayed at once")
    add_checkpoint_arguments(parser, require_backbones=False)
    args = parser.parse_args()

    if args.start_frame < 0 or args.frame_step < 1:
        parser.error("--start-frame must be nonnegative and --frame-step must be positive")
    if not 0 <= args.confidence <= 1 or args.max_points < 1 or not 1 <= args.port <= 65535:
        parser.error("Expected --confidence in [0, 1], a positive --max-points and a valid TCP port")
    try:
        if args.predictions:
            if args.no_viewer:
                parser.error("--predictions opens an existing reconstruction and requires the viewer")
            directory = args.predictions
        else:
            for name in ("output", "pi3_pretrained", "spark_checkpoint"):
                if getattr(args, name) is None:
                    parser.error(f"--{name.replace('_', '-')} is required for reconstruction")
            if not args.spark_checkpoint.is_dir():
                parser.error(f"SparkVSR weights directory does not exist: {args.spark_checkpoint}")
            directory = args.output
            if args.video:
                images = extract_video_frames(args.video, directory / "input", args.start_frame, args.frame_step)
            else:
                images = ordered_images(args.images)
            if len(images) != CLIP_FRAMES:
                parser.error(f"Expected {CLIP_FRAMES} ordered images, found {len(images)}")
            resolve_stage_checkpoints(args)
            print(f"Reconstructing {len(images)} frames", flush=True)
            reconstruct_clip(images, args)
            print(f"Saved reconstruction to {directory.resolve()}", flush=True)
        if not args.no_viewer:
            show_reconstruction(directory, args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
