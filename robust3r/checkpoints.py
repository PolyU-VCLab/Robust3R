"""Download the matching Robust3R inference checkpoints."""

from pathlib import Path

HF_REPO_ID = "VCLab-PolyU/Robust3R"
# Pin the matching Stage I–III release independently of later model-card edits.
HF_REVISION = "paper-v1"
PI3_REPO_ID = "yyfz233/Pi3"
PI3_REVISION = "ae722e7039287d0c8fde9f11f197f804f44b510c"
SPARK_REPO_ID = "JiongzeYu/SparkVSR"
SPARK_REVISION = "ec23be78e9f28c4433f61ec737ce6e17559cda90"
SPARK_COMPONENTS = ("model_index.json", "scheduler/*", "text_encoder/*",
                    "tokenizer/*", "transformer/*", "vae/*")
STAGE_CHECKPOINTS = {
    "cqcd_checkpoint": "S1_cqcd.pth",
    "rgdd_checkpoint": "S2_rgdd.pth",
    "ggar_checkpoint": "S3_ggar.pth",
}


def resolve_demo_backbones(args):
    """Fill in omitted backbone paths with the paper versions from the Hub."""
    if args.spark_checkpoint is not None and not args.spark_checkpoint.is_dir():
        raise FileNotFoundError(f"SparkVSR weights directory does not exist: {args.spark_checkpoint}")
    if args.pi3_pretrained is None:
        args.pi3_pretrained = str(_download_backbone(
            PI3_REPO_ID, PI3_REVISION, ("config.json", "model.safetensors")
        ))
    if args.spark_checkpoint is None:
        args.spark_checkpoint = _download_backbone(SPARK_REPO_ID, SPARK_REVISION, SPARK_COMPONENTS)


def _download_backbone(repo_id, revision, patterns):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    print(f"Resolving pretrained weights from {repo_id}", flush=True)
    try:
        return Path(snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=patterns))
    except (HfHubHTTPError, LocalEntryNotFoundError) as error:
        raise ValueError(f"Could not download {repo_id}@{revision}. Check your network or pass a local weights path.") from error


def resolve_stage_checkpoints(args, *, include_ggar=True):
    """Use explicit overrides and fetch any remaining files from the Hub cache."""
    checkpoints = dict(STAGE_CHECKPOINTS)
    if not include_ggar:
        del checkpoints["ggar_checkpoint"]
    missing = {
        name: filename for name, filename in checkpoints.items()
        if getattr(args, name) is None
    }
    for name in checkpoints.keys() - missing.keys():
        path = getattr(args, name)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file does not exist: {path}")
    if not missing:
        return

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    print(f"Loading stage checkpoints from {HF_REPO_ID}", flush=True)
    try:
        snapshot = Path(snapshot_download(
            repo_id=HF_REPO_ID,
            revision=HF_REVISION,
            allow_patterns=list(missing.values()),
        ))
    except (HfHubHTTPError, LocalEntryNotFoundError) as error:
        raise ValueError(
            f"Could not download checkpoints from {HF_REPO_ID}. "
            "Check your network and repository access. For a private repository, "
            "run `hf auth login` with a token that can read it."
        ) from error

    for name, filename in missing.items():
        path = snapshot / filename
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint {filename} is missing from {HF_REPO_ID}@{HF_REVISION}")
        setattr(args, name, path)
