"""Load the Pi3 and SparkVSR components used by Robust3R."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for source_root in (PROJECT_ROOT, PROJECT_ROOT / "third_party/SparkVSR"):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from robust3r.geometry.models.scene import Robust3RGeometry


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Linear(base.in_features, self.rank, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        self.lora_B = nn.Linear(self.rank, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        nn.init.zeros_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)
        for param in self.base.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling


def _inject_lora_into_pi3_encoder(model: Robust3RGeometry, lora_config: dict) -> dict:
    rank = int(lora_config.get("rank", 8))
    alpha = float(lora_config.get("alpha", 16.0))
    dropout = float(lora_config.get("dropout", 0.0))
    last_n_blocks = int(lora_config.get("last_n_blocks", 12))
    targets = tuple(lora_config.get("targets", ("qkv",)))

    blocks = getattr(model.encoder, "blocks", None)
    if blocks is None:
        raise ValueError("Pi3 encoder does not expose transformer blocks.")

    injected = 0
    for block in list(blocks)[-last_n_blocks:]:
        attn = getattr(block, "attn", None)
        if attn is None:
            continue
        for name in targets:
            module = getattr(attn, name, None)
            if isinstance(module, nn.Linear):
                setattr(attn, name, LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout))
                injected += 1

    if injected == 0:
        raise ValueError(f"No Pi3 encoder LoRA modules were injected for targets={targets}.")
    return {"injected": injected, "targets": targets, "last_n_blocks": last_n_blocks}


def _load_pi3_robust3r_lora(model: Robust3RGeometry, lora_path: str):
    checkpoint = torch.load(lora_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "lora_state_dict" not in checkpoint:
        raise ValueError(f"Expected Robust3R CQCD LoRA checkpoint with lora_state_dict: {lora_path}")

    lora_config = checkpoint.get("lora_config", {})
    info = _inject_lora_into_pi3_encoder(model, lora_config)
    missing, unexpected = model.load_state_dict(checkpoint["lora_state_dict"], strict=False)
    missing_lora = [name for name in missing if ".lora_" in name]
    unexpected_lora = [name for name in unexpected if ".lora_" in name]
    if missing_lora or unexpected_lora:
        raise RuntimeError(
            f"Failed to load Pi3 Robust3R LoRA from {lora_path}: "
            f"missing_lora={missing_lora[:8]}, unexpected_lora={unexpected_lora[:8]}"
        )
    print(
        f"[Pi3 Robust3R LoRA] loaded {lora_path}; "
        f"injected={info['injected']} targets={','.join(info['targets'])} "
        f"last_n_blocks={info['last_n_blocks']}"
    )


class _FullSparkPi3Inference(nn.Module):
    """Expose the full raw-RGB Spark-latent/Pi3 path through Pi3's API."""

    def __init__(self, model: nn.Module, empty_prompt: torch.Tensor, seed: int):
        super().__init__()
        self.model = model
        self.register_buffer("empty_prompt", empty_prompt.detach(), persistent=False)
        self.seed = int(seed)

    def forward(self, imgs: torch.Tensor):
        # Spark's official VAE path samples a latent. Forking the RNG makes each
        # scene repeatable and keeps relpose/depth evaluations on the same sample.
        devices = [imgs.device.index] if imgs.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            if imgs.is_cuda:
                torch.cuda.manual_seed_all(self.seed)
            output = self.model(
                imgs,
                self.empty_prompt,
                include_depth=True,
            )
        return output


def _load_full_spark_pi3_parallel(
    model: Robust3RGeometry,
    checkpoint_path: str,
    base_lora_path: str,
    *,
    spark_checkpoint_override: str | None = None,
    spark_repo_override: str | None = None,
    eval_seed: int = 20260812,
    taskdual_camera_bypass: bool = False,
    taskdual_exact_s1_camera: bool = False,
):
    if taskdual_camera_bypass and taskdual_exact_s1_camera:
        raise ValueError(
            "taskdual_camera_bypass and taskdual_exact_s1_camera are mutually exclusive"
        )
    from robust3r.modules.spark_pipeline import configure_pipeline
    from robust3r.modules.spark_pi3_shared_encoder import (
        configure_spark_transformer_lora,
        encode_spark_empty_prompt,
    )
    from robust3r.modules.rgdd_model import FullSparkPi3

    checkpoint_path = str(Path(checkpoint_path).expanduser().resolve())
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("model_kind") != "full_spark_pi3_parallel":
        raise ValueError(f"Invalid full Spark/Pi3 checkpoint: {checkpoint_path}")
    expected_p1_hash = payload.get("p1_sha256")
    actual_p1_hash = _sha256(base_lora_path)
    if expected_p1_hash != actual_p1_hash:
        raise ValueError(
            f"P1 hash mismatch for {checkpoint_path}: "
            f"{expected_p1_hash} != {actual_p1_hash}"
        )

    checkpoint_args = dict(payload.get("args") or {})
    required_args = {"ablation", "fusion_mode", "feature_source", "spark_block"}
    missing_args = sorted(required_args - checkpoint_args.keys())
    if missing_args:
        raise ValueError(
            f"Full Spark/Pi3 checkpoint is missing args: {', '.join(missing_args)}"
        )
    spark_checkpoint = Path(
        spark_checkpoint_override or checkpoint_args["spark_checkpoint"]
    ).expanduser().resolve()
    spark_repo = Path(
        spark_repo_override or checkpoint_args["spark_repo"]
    ).expanduser().resolve()
    pipe, prepare_rotary = configure_pipeline(spark_repo, spark_checkpoint, False)
    empty_prompt = encode_spark_empty_prompt(pipe).detach()
    del pipe.text_encoder
    pipe.text_encoder = None
    pipe.tokenizer = None
    pipe.vae.requires_grad_(False).eval()
    pipe.transformer.requires_grad_(False).eval()
    if checkpoint_args["ablation"] == "bidirectional_lora":
        configure_spark_transformer_lora(
            pipe.transformer,
            rank=int(checkpoint_args["spark_lora_rank"]),
            alpha=float(checkpoint_args["spark_lora_alpha"]),
            block_indices=range(
                int(checkpoint_args["spark_lora_first_block"]),
                int(checkpoint_args["spark_block"]) + 1,
            ),
        )

    full_model = FullSparkPi3(pipe, model, SimpleNamespace(**checkpoint_args), prepare_rotary)
    if full_model.depth_only:
        required = {
            name for name, _ in full_model.named_parameters()
            if name.startswith(("point_input_residual.", "geometry.point_injection_adapters."))
            or name == "hidden_block_logits"
        }
        missing = required - payload["trainable_state_dict"].keys()
        if missing:
            raise RuntimeError("Incomplete depth-only adapter checkpoint: " + ", ".join(sorted(missing)))
    incompatible = full_model.load_state_dict(
        payload["trainable_state_dict"], strict=False
    )
    if incompatible.unexpected_keys:
        raise RuntimeError(
            "Unexpected full Spark/Pi3 checkpoint keys: "
            + ", ".join(incompatible.unexpected_keys[:20])
        )
    full_model.taskdual_camera_bypass = bool(taskdual_camera_bypass)
    full_model.taskdual_exact_s1_camera = bool(taskdual_exact_s1_camera)
    full_model.requires_grad_(False).eval()
    wrapped = _FullSparkPi3Inference(full_model, empty_prompt, eval_seed).eval()
    print(
        f"[Full Spark/Pi3] loaded {checkpoint_path}; "
        f"step={payload.get('global_step')} "
        f"ablation={checkpoint_args['ablation']} "
        f"feature={checkpoint_args['feature_source']} "
        f"fusion={checkpoint_args['fusion_mode']} seed={eval_seed} "
        f"camera_bypass={bool(taskdual_camera_bypass)} "
        f"exact_s1_camera={bool(taskdual_exact_s1_camera)}"
    )
    return wrapped


def build_model(config):
    """Restore the frozen CQCD + RGDD backbone from its two checkpoints."""
    if config.model.name != "pi3_spark_taskdual":
        raise ValueError(f"Unsupported Robust3R model: {config.model.name}")
    stage1 = Path(config.model.pi3_lora_path).expanduser().resolve()
    stage2 = Path(config.model.pi3_full_spark_parallel_path).expanduser().resolve()
    pi3 = Robust3RGeometry.from_pretrained(config.pi3.pretrained_model_name_or_path)
    _load_pi3_robust3r_lora(pi3, str(stage1))
    model = _load_full_spark_pi3_parallel(
        pi3,
        str(stage2),
        str(stage1),
        spark_checkpoint_override=str(getattr(config.model, "spark_checkpoint", PROJECT_ROOT / "checkpoints/SparkVSR")),
        spark_repo_override=str(getattr(config.model, "spark_repo", PROJECT_ROOT / "third_party/SparkVSR")),
        eval_seed=int(getattr(config.model, "pi3_spark_eval_seed", 20260812)),
        taskdual_camera_bypass=bool(getattr(config.model, "taskdual_camera_bypass", False)),
        taskdual_exact_s1_camera=bool(getattr(config.model, "taskdual_exact_s1_camera", False)),
    )
    return model.to(config.device).eval()
