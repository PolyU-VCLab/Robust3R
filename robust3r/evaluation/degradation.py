"""RealBasicVSR-style test degradation from the Robust3R evaluation pipeline."""

import hashlib
import os
import os.path as osp
import subprocess
import tempfile

import cv2
import numpy as np

PRESET = "vsr_realbasicvsr_original"
STAGES = [
        {
            "kernel_range": (7, 21),
            "sigma_range": (0.2, 3.0),
            "sinc_prob": 0.10,
            "resize_mode_prob": (0.2, 0.7, 0.1),
            "resize_scale_range": (0.15, 1.5),
            "noise_type_prob": (0.5, 0.5),
            "gaussian_sigma_range": (1.0, 30.0),
            "gaussian_gray_noise_prob": 0.4,
            "poisson_scale_range": (0.05, 3.0),
            "poisson_gray_noise_prob": 0.4,
            "jpeg_quality_range": (30, 95),
            "video_bitrate_range": (1e4, 1e5),
        },
        {
            "kernel_range": (7, 21),
            "sigma_range": (0.2, 1.5),
            "sinc_prob": 0.10,
            "resize_mode_prob": (0.3, 0.4, 0.3),
            "resize_scale_range": (0.3, 1.2),
            "noise_type_prob": (0.5, 0.5),
            "gaussian_sigma_range": (1.0, 25.0),
            "gaussian_gray_noise_prob": 0.4,
            "poisson_scale_range": (0.05, 2.5),
            "poisson_gray_noise_prob": 0.4,
            "jpeg_quality_range": (30, 95),
            "blur_prob": 0.80,
            "video_bitrate_range": (1e4, 1e5),
        },
        {
            "kernel_range": (7, 21),
            "sinc_prob": 1.0,
            "target_size": (64, 64),
            "blur_prob": 0.80,
        },
    ]


def motion_blur_kernel(size: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    angle = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    for t in np.linspace(-center, center, size):
        x = int(round(center + t * cos_a))
        y = int(round(center + t * sin_a))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    kernel_sum = kernel.sum()
    if kernel_sum == 0:
        kernel[center, :] = 1.0
        kernel_sum = kernel.sum()
    return kernel / kernel_sum


def gaussian_blur_kernel(size: int, sigma_x: float, sigma_y: float, angle_deg: float) -> np.ndarray:
    center = size // 2
    axis = np.arange(size, dtype=np.float32) - center
    xx, yy = np.meshgrid(axis, axis)
    angle = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    x_rot = cos_a * xx + sin_a * yy
    y_rot = -sin_a * xx + cos_a * yy
    kernel = np.exp(-0.5 * ((x_rot / sigma_x) ** 2 + (y_rot / sigma_y) ** 2))
    kernel_sum = kernel.sum()
    if kernel_sum <= 0:
        kernel[center, center] = 1.0
        kernel_sum = kernel.sum()
    return (kernel / kernel_sum).astype(np.float32)


def sinc_blur_kernel(size: int, cutoff: float) -> np.ndarray:
    center = size // 2
    axis = np.arange(size, dtype=np.float32) - center
    xx, yy = np.meshgrid(axis, axis)
    radius = np.sqrt(xx * xx + yy * yy)
    kernel = cutoff * cutoff * np.sinc(cutoff * radius / np.pi)
    kernel[center, center] = cutoff * cutoff
    kernel_sum = kernel.sum()
    if abs(float(kernel_sum)) < 1e-8:
        kernel = np.zeros((size, size), dtype=np.float32)
        kernel[center, center] = 1.0
        return kernel
    return (kernel / kernel_sum).astype(np.float32)


def apply_jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg) failed")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def random_resize(img: np.ndarray, rng: np.random.Generator, scale_range: tuple[float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))
    interpolation = int(rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    return cv2.resize(img, (out_w, out_h), interpolation=interpolation)


def random_resize_vsr(img: np.ndarray, rng: np.random.Generator, stage: dict) -> np.ndarray:
    if "resize_mode_prob" not in stage:
        return random_resize(img, rng, stage["resize_range"])
    mode = rng.choice(["up", "down", "keep"], p=np.array(stage["resize_mode_prob"], dtype=np.float64))
    if mode == "keep":
        scale = 1.0
    else:
        low, high = stage["resize_scale_range"]
        if mode == "up":
            scale = float(rng.uniform(max(1.0, low), max(1.0, high)))
        else:
            scale = float(rng.uniform(min(1.0, low), min(1.0, high)))
    h, w = img.shape[:2]
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))
    interpolation = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC]))
    return cv2.resize(img, (out_w, out_h), interpolation=interpolation)


def resize_to_shape(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    if img.shape[:2] == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


def add_vsr_training_noise(img: np.ndarray, rng: np.random.Generator, stage: dict) -> np.ndarray:
    noise_prob = np.array(stage.get("noise_type_prob", (0.5, 0.5)), dtype=np.float64)
    noise_prob = noise_prob / noise_prob.sum()
    noise_type = rng.choice(["gaussian", "poisson"], p=noise_prob)
    img_f = img.astype(np.float32) / 255.0
    if noise_type == "gaussian":
        sigma = float(rng.uniform(*stage["gaussian_sigma_range"])) / 255.0
        if float(rng.random()) < stage.get("gaussian_gray_noise_prob", 0.0):
            noise = rng.normal(0.0, sigma, img_f.shape[:2]).astype(np.float32)[..., None]
        else:
            noise = rng.normal(0.0, sigma, img_f.shape).astype(np.float32)
        out = img_f + noise
    else:
        scale = float(rng.uniform(*stage["poisson_scale_range"]))
        if float(rng.random()) < stage.get("poisson_gray_noise_prob", 0.0):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            noisy = rng.poisson(np.clip(gray * scale * 255.0, 0.0, None)).astype(np.float32) / (scale * 255.0)
            delta = noisy[..., None] - gray[..., None]
            out = img_f + delta
        else:
            out = rng.poisson(np.clip(img_f * scale * 255.0, 0.0, None)).astype(np.float32) / (scale * 255.0)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def random_vsr_blur_kernel(stage: dict, rng: np.random.Generator) -> np.ndarray:
    min_size, max_size = stage["kernel_range"]
    sizes = np.arange(min_size, max_size + 1, 2)
    size = int(rng.choice(sizes))
    if float(rng.random()) < stage.get("sinc_prob", 0.0):
        cutoff = float(rng.uniform(np.pi / 3.0, np.pi))
        return sinc_blur_kernel(size=size, cutoff=cutoff)
    if float(rng.random()) < stage.get("motion_prob", 0.0):
        return motion_blur_kernel(size=size, angle_deg=float(rng.uniform(0, 180)))
    sigma_x = float(rng.uniform(stage["sigma_range"][0], stage["sigma_range"][1]))
    if float(rng.random()) < 0.5:
        sigma_y = sigma_x
        angle_deg = 0.0
    else:
        sigma_y = float(rng.uniform(stage["sigma_range"][0], stage["sigma_range"][1]))
        angle_deg = float(rng.uniform(0, 180))
    return gaussian_blur_kernel(size=size, sigma_x=sigma_x, sigma_y=sigma_y, angle_deg=angle_deg)


def apply_sequence_video_compression(
    image_paths: list[str],
    rng: np.random.Generator,
    bitrate_range: tuple[float, float] = (1e4, 1e5),
    fps: int = 8,
) -> None:
    if not image_paths:
        return
    bitrate = int(rng.uniform(bitrate_range[0], bitrate_range[1]))
    with tempfile.TemporaryDirectory(prefix="pi3_vsr_video_") as tmpdir:
        in_dir = osp.join(tmpdir, "in")
        out_dir = osp.join(tmpdir, "out")
        os.makedirs(in_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)
        for idx, src_path in enumerate(image_paths):
            img = cv2.imread(src_path, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read image for video compression: {src_path}")
            if not cv2.imwrite(osp.join(in_dir, f"{idx:06d}.png"), img):
                raise RuntimeError(f"Failed to write temporary frame for video compression: {src_path}")

        video_path = osp.join(tmpdir, "compressed.mp4")
        encode_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            osp.join(in_dir, "%06d.png"),
            "-an",
            "-c:v",
            "libx264",
            "-b:v",
            str(bitrate),
            "-pix_fmt",
            "yuv420p",
            video_path,
        ]
        decode_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            video_path,
            "-q:v",
            "2",
            osp.join(out_dir, "%06d.jpg"),
        ]
        try:
            subprocess.run(encode_cmd, check=True)
            subprocess.run(decode_cmd, check=True)
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg is required for vsr_realbasicvsr_original video compression") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"ffmpeg video compression failed with exit code {exc.returncode}") from exc

        for idx, dst_path in enumerate(image_paths):
            decoded_path = osp.join(out_dir, f"{idx + 1:06d}.jpg")
            decoded = cv2.imread(decoded_path, cv2.IMREAD_COLOR)
            if decoded is None:
                raise RuntimeError(f"Failed to decode compressed frame: {decoded_path}")
            if not cv2.imwrite(dst_path, decoded, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise RuntimeError(f"Failed to overwrite compressed frame: {dst_path}")


def stable_seed(scene: str, degradation: str) -> int:
    digest = hashlib.blake2b(f"{scene}:{degradation}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def degrade_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img
    original_shape = img.shape[:2]
    for stage in STAGES:
        if float(rng.random()) < stage.get("blur_prob", 1.0):
            kernel = random_vsr_blur_kernel(stage, rng)
            out = cv2.filter2D(out, -1, kernel, borderType=cv2.BORDER_REFLECT101)
        if "target_size" in stage:
            out = cv2.resize(out, stage["target_size"], interpolation=int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC])))
        elif "resize_range" in stage or "resize_mode_prob" in stage:
            out = random_resize_vsr(out, rng, stage)
        if "gaussian_sigma_range" in stage:
            out = add_vsr_training_noise(out, rng, stage)
        if "jpeg_quality_range" in stage:
            quality = int(rng.integers(stage["jpeg_quality_range"][0], stage["jpeg_quality_range"][1] + 1))
            out = apply_jpeg(out, quality=quality)
    out = resize_to_shape(out, original_shape)
    return apply_jpeg(out, quality=int(rng.integers(30, 96)))
