"""Download the matching Robust3R inference checkpoints."""

from pathlib import Path

HF_REPO_ID = "VCLab-PolyU/Robust3R"
# Pin the matching Stage I–III release independently of later model-card edits.
HF_REVISION = "d9762c9afe5e1fa2a0499d893768cbfd7766e222"
STAGE_CHECKPOINTS = {
    "cqcd_checkpoint": "S1_cqcd.pth",
    "rgdd_checkpoint": "S2_rgdd.pth",
    "ggar_checkpoint": "S3_ggar.pth",
}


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
