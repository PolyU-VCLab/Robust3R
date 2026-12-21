"""Restore the pretrained SparkVSR pipeline for inference."""

from pathlib import Path
import sys

import torch


def configure_pipeline(
    repo_root: Path,
    checkpoint: Path,
    cpu_offload: bool,
    torch_dtype: torch.dtype | None = None,
):
    required = (
        checkpoint / "model_index.json",
        checkpoint / "transformer" / "diffusion_pytorch_model.safetensors.index.json",
        checkpoint / "vae" / "diffusion_pytorch_model.safetensors",
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing SparkVSR checkpoint: {missing[0]}")
    if not (repo_root / "sparkvsr_inference_script.py").is_file():
        raise FileNotFoundError(f"SparkVSR checkout is missing: {repo_root}")

    sys.path.insert(0, str(repo_root))
    from diffusers import CogVideoXDPMScheduler, CogVideoXImageToVideoPipeline
    from sparkvsr_inference_script import prepare_rotary_positional_embeddings

    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        checkpoint,
        torch_dtype=torch_dtype or torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    pipe.scheduler = CogVideoXDPMScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing"
    )
    if cpu_offload:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe, prepare_rotary_positional_embeddings
