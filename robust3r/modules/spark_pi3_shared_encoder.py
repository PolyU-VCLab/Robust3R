from __future__ import annotations

from contextlib import AbstractContextManager, ExitStack
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _validate_grid(grid: Sequence[int], *, name: str) -> tuple[int, int, int]:
    if len(grid) != 3:
        raise ValueError(f"{name} must contain (frames, height, width), got {grid}")
    result = tuple(int(value) for value in grid)
    if any(value <= 0 for value in result):
        raise ValueError(f"{name} entries must be positive, got {result}")
    return result  # type: ignore[return-value]


def spark_transformer_grid(
    latent_shape: Sequence[int],
    *,
    patch_size: int,
    patch_size_t: int | None,
) -> tuple[int, int, int]:
    """Return the token grid produced by CogVideoX's spatiotemporal patch embed."""

    if len(latent_shape) != 5:
        raise ValueError(f"Expected Spark latent [B,C,T,H,W], got {tuple(latent_shape)}")
    _, _, frames, height, width = (int(value) for value in latent_shape)
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"Spark latent spatial size {(height, width)} is not divisible by {patch_size}"
        )
    temporal_patch = 1 if patch_size_t is None else int(patch_size_t)
    padded_frames = ((frames + temporal_patch - 1) // temporal_patch) * temporal_patch
    return padded_frames // temporal_patch, height // patch_size, width // patch_size


def spark_vae_frames(pixel_frames: int, *, temporal_compression_ratio: int = 4) -> int:
    """CogVideoX VAE temporal length for a pixel-frame sequence."""

    if pixel_frames <= 0 or temporal_compression_ratio <= 0:
        raise ValueError("Pixel frames and temporal compression ratio must be positive")
    return (int(pixel_frames) - 1) // int(temporal_compression_ratio) + 1


def encode_spark_vae_latent(
    vae: nn.Module,
    degraded_video: torch.Tensor,
    *,
    scaling_factor: float | None = None,
    sample: bool = False,
) -> torch.Tensor:
    """Encode raw degraded RGB as Spark's shared latent.

    The input follows SparkVSR's ``[B,3,T,H,W]`` and ``[-1,1]`` contract. Mode
    is deterministic and preferable for geometry; sampling matches the official
    Spark inference implementation. This helper deliberately has no ``no_grad``
    wrapper so geometry losses can reach a trainable VAE adapter if one is used.
    """

    if degraded_video.ndim != 5 or degraded_video.shape[1] != 3:
        raise ValueError(
            f"Expected degraded RGB [B,3,T,H,W], got {tuple(degraded_video.shape)}"
        )
    encoded = vae.encode(degraded_video)
    latent_dist = encoded.latent_dist
    latent = latent_dist.sample() if sample else latent_dist.mode()
    scale = (
        float(scaling_factor)
        if scaling_factor is not None
        else float(vae.config.scaling_factor)
    )
    return latent * scale


class SparkFeatureAdapter(nn.Module):
    """Map Spark VAE latents or transformer tokens to Pi3 patch tokens.

    Five-dimensional features use ``[B,C,T,H,W]``. Transformer block features
    use ``[B,T*H*W,C]`` together with ``source_grid``. Both are resampled to the
    per-frame Pi3 patch grid and returned as ``[B*T,H*W,D]``.
    """

    def __init__(
        self,
        *,
        source_channels: int,
        token_dim: int = 1024,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.source_channels = int(source_channels)
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim)
        self.input_norm = nn.LayerNorm(self.source_channels)
        self.input_projection = nn.Linear(self.source_channels, self.hidden_dim)
        self.activation = nn.GELU()
        self.output_projection = nn.Linear(self.hidden_dim, self.token_dim)
        self.output_norm = nn.LayerNorm(self.token_dim)

    def _to_feature_volume(
        self,
        feature: torch.Tensor,
        source_grid: Sequence[int] | None,
    ) -> torch.Tensor:
        if feature.ndim == 5:
            if feature.shape[1] != self.source_channels:
                raise ValueError(
                    f"Expected {self.source_channels} Spark channels, got {feature.shape[1]}"
                )
            if source_grid is not None and tuple(feature.shape[2:]) != _validate_grid(
                source_grid, name="source_grid"
            ):
                raise ValueError(
                    f"Spark feature volume {tuple(feature.shape[2:])} does not match "
                    f"source_grid {tuple(source_grid)}"
                )
            return feature

        if feature.ndim != 3:
            raise ValueError(
                "Spark features must be [B,C,T,H,W] or [B,T*H*W,C], got "
                f"{tuple(feature.shape)}"
            )
        if feature.shape[-1] != self.source_channels:
            raise ValueError(
                f"Expected {self.source_channels} Spark channels, got {feature.shape[-1]}"
            )
        if source_grid is None:
            raise ValueError("source_grid is required for flattened transformer tokens")
        frames, height, width = _validate_grid(source_grid, name="source_grid")
        if feature.shape[1] != frames * height * width:
            raise ValueError(
                f"Spark transformer token count {feature.shape[1]} does not match "
                f"grid {(frames, height, width)}"
            )
        return feature.reshape(
            feature.shape[0], frames, height, width, self.source_channels
        ).permute(0, 4, 1, 2, 3)

    def forward(
        self,
        feature: torch.Tensor,
        *,
        num_frames: int,
        patch_height: int,
        patch_width: int,
        source_grid: Sequence[int] | None = None,
        valid_source_frames: int | None = None,
    ) -> torch.Tensor:
        target_grid = _validate_grid(
            (num_frames, patch_height, patch_width), name="Pi3 target grid"
        )
        volume = self._to_feature_volume(feature, source_grid)
        if valid_source_frames is not None:
            valid_source_frames = int(valid_source_frames)
            if valid_source_frames <= 0 or valid_source_frames > volume.shape[2]:
                raise ValueError(
                    f"valid_source_frames must be in [1,{volume.shape[2]}], got "
                    f"{valid_source_frames}"
                )
            volume = volume[:, :, :valid_source_frames]
        volume = F.interpolate(
            volume.float(), size=target_grid, mode="trilinear", align_corners=False
        ).to(dtype=feature.dtype)
        tokens = volume.permute(0, 2, 3, 4, 1)
        tokens = self.output_projection(
            self.activation(self.input_projection(self.input_norm(tokens)))
        )
        tokens = self.output_norm(tokens)
        batch = tokens.shape[0]
        return tokens.reshape(
            batch * target_grid[0], target_grid[1] * target_grid[2], self.token_dim
        )

    def config(self) -> dict[str, int]:
        return {
            "source_channels": self.source_channels,
            "token_dim": self.token_dim,
            "hidden_dim": self.hidden_dim,
        }


class SparkLatentTokenResidual(nn.Module):
    """Zero-init Spark latent residual on an existing P1 patch-token stream."""

    def __init__(
        self,
        *,
        latent_channels: int = 16,
        token_dim: int = 1024,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.token_dim = int(token_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_norm = nn.LayerNorm(self.latent_channels)
        self.token_norm = nn.LayerNorm(self.token_dim)
        self.input_projection = nn.Linear(
            self.latent_channels + self.token_dim, self.hidden_dim
        )
        self.activation = nn.GELU()
        self.output_projection = nn.Linear(self.hidden_dim, self.token_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        p1_patch_tokens: torch.Tensor,
        spark_latent: torch.Tensor,
        *,
        num_frames: int,
        patch_height: int,
        patch_width: int,
        valid_source_frames: int | None = None,
    ) -> torch.Tensor:
        if spark_latent.ndim != 5 or spark_latent.shape[1] != self.latent_channels:
            raise ValueError(
                f"Expected Spark latent [B,{self.latent_channels},T,H,W], got "
                f"{tuple(spark_latent.shape)}"
            )
        expected = (spark_latent.shape[0] * num_frames, patch_height * patch_width)
        if p1_patch_tokens.ndim != 3 or tuple(p1_patch_tokens.shape[:2]) != expected:
            raise ValueError(
                f"Expected P1 patch tokens [{expected[0]},{expected[1]},D], got "
                f"{tuple(p1_patch_tokens.shape)}"
            )
        if p1_patch_tokens.shape[-1] != self.token_dim:
            raise ValueError(
                f"Expected P1 token dim {self.token_dim}, got {p1_patch_tokens.shape[-1]}"
            )
        volume = spark_latent
        if valid_source_frames is not None:
            valid_source_frames = int(valid_source_frames)
            if valid_source_frames <= 0 or valid_source_frames > volume.shape[2]:
                raise ValueError("Invalid valid_source_frames for Spark latent")
            volume = volume[:, :, :valid_source_frames]
        volume = F.interpolate(
            volume.float(),
            size=(num_frames, patch_height, patch_width),
            mode="trilinear",
            align_corners=False,
        ).to(dtype=spark_latent.dtype)
        latent_tokens = volume.permute(0, 2, 3, 4, 1).reshape(
            expected[0], expected[1], self.latent_channels
        )
        combined = torch.cat(
            [self.token_norm(p1_patch_tokens), self.latent_norm(latent_tokens)], dim=-1
        )
        residual = self.output_projection(
            self.activation(self.input_projection(combined))
        )
        return p1_patch_tokens + residual

    def config(self) -> dict[str, int]:
        return {
            "latent_channels": self.latent_channels,
            "token_dim": self.token_dim,
            "hidden_dim": self.hidden_dim,
        }


class SparkFeatureTokenResidual(nn.Module):
    """Zero-init residual from Spark transformer hidden to P1 patch tokens."""

    def __init__(
        self,
        *,
        source_channels: int = 3072,
        token_dim: int = 1024,
        source_dim: int = 256,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.source_adapter = SparkFeatureAdapter(
            source_channels=source_channels,
            token_dim=source_dim,
            hidden_dim=hidden_dim,
        )
        self.token_dim = int(token_dim)
        self.source_dim = int(source_dim)
        self.norm = nn.LayerNorm(self.token_dim + self.source_dim)
        self.input_projection = nn.Linear(
            self.token_dim + self.source_dim, hidden_dim
        )
        self.activation = nn.GELU()
        self.output_projection = nn.Linear(hidden_dim, self.token_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        p1_patch_tokens: torch.Tensor,
        spark_feature: torch.Tensor,
        *,
        source_grid: Sequence[int],
        num_frames: int,
        patch_height: int,
        patch_width: int,
        valid_source_frames: int | None = None,
    ) -> torch.Tensor:
        source = self.source_adapter(
            spark_feature,
            source_grid=source_grid,
            valid_source_frames=valid_source_frames,
            num_frames=num_frames,
            patch_height=patch_height,
            patch_width=patch_width,
        )
        if p1_patch_tokens.shape[:2] != source.shape[:2]:
            raise ValueError("P1 and Spark token grids differ")
        if p1_patch_tokens.shape[-1] != self.token_dim:
            raise ValueError(f"Expected P1 token dim {self.token_dim}")
        combined = self.norm(torch.cat([p1_patch_tokens, source], dim=-1))
        residual = self.output_projection(
            self.activation(self.input_projection(combined))
        )
        return p1_patch_tokens + residual

    def config(self) -> dict[str, Any]:
        return {
            "source_adapter": self.source_adapter.config(),
            "token_dim": self.token_dim,
            "source_dim": self.source_dim,
            "hidden_dim": self.input_projection.out_features,
        }


class SparkTransformerFeatureTap(AbstractContextManager["SparkTransformerFeatureTap"]):
    """Capture an image-token hidden state without modifying diffusers internals."""

    def __init__(
        self,
        transformer: nn.Module,
        *,
        block_index: int = -1,
        retain_grad: bool = False,
    ) -> None:
        blocks = getattr(transformer, "transformer_blocks", None)
        if blocks is None or not len(blocks):
            raise ValueError("Spark transformer has no transformer_blocks")
        index = int(block_index)
        if index < 0:
            index += len(blocks)
        if index < 0 or index >= len(blocks):
            raise IndexError(f"Spark transformer block index is out of range: {block_index}")
        self.block_index = index
        self._block = blocks[index]
        self._retain_grad = bool(retain_grad)
        self._handle: Any | None = None
        self.feature: torch.Tensor | None = None

    def _capture(self, _module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        feature = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(feature, torch.Tensor) or feature.ndim != 3:
            raise RuntimeError(
                "Spark transformer block did not return image tokens [B,L,C]"
            )
        self.feature = feature
        if self._retain_grad and feature.requires_grad:
            feature.retain_grad()

    def __enter__(self) -> "SparkTransformerFeatureTap":
        if self._handle is not None:
            raise RuntimeError("Spark transformer feature tap is already installed")
        self.feature = None
        self._handle = self._block.register_forward_hook(self._capture)
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def require_feature(self) -> torch.Tensor:
        if self.feature is None:
            raise RuntimeError("Spark transformer block did not run while the tap was active")
        return self.feature


class SparkPi3DecoderResidual(nn.Module):
    """Zero-init Spark-hidden residual for an internal Pi3 decoder block."""

    def __init__(
        self,
        *,
        source_channels: int = 3072,
        decoder_dim: int = 1024,
        source_dim: int = 512,
        hidden_dim: int = 256,
        residual_scale: float = 1.0,
        gate_mode: str = "fixed",
        gate_init: float = 0.5,
    ) -> None:
        super().__init__()
        self.decoder_dim = int(decoder_dim)
        self.source_dim = int(source_dim)
        self.hidden_dim = int(hidden_dim)
        self.residual_scale = float(residual_scale)
        self.gate_mode = str(gate_mode)
        if self.residual_scale < 0:
            raise ValueError("Pi3 decoder residual scale must be non-negative")
        if self.gate_mode not in {"fixed", "learned_scalar", "token"}:
            raise ValueError(f"Unknown Pi3 decoder gate mode: {gate_mode}")
        if not 0.0 < float(gate_init) < 1.0:
            raise ValueError("Pi3 decoder gate init must be strictly between 0 and 1")
        self.source_adapter = SparkFeatureAdapter(
            source_channels=source_channels,
            token_dim=self.source_dim,
            hidden_dim=hidden_dim,
        )
        self.norm = nn.LayerNorm(self.decoder_dim + self.source_dim)
        self.input_projection = nn.Linear(
            self.decoder_dim + self.source_dim, self.hidden_dim
        )
        self.activation = nn.GELU()
        self.output_projection = nn.Linear(self.hidden_dim, self.decoder_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        gate_logit = torch.logit(torch.tensor(float(gate_init)))
        self.gate_logit = (
            nn.Parameter(gate_logit.clone())
            if self.gate_mode == "learned_scalar"
            else None
        )
        self.token_gate = (
            nn.Linear(self.hidden_dim, 1)
            if self.gate_mode == "token"
            else None
        )
        if self.token_gate is not None:
            nn.init.zeros_(self.token_gate.weight)
            nn.init.constant_(self.token_gate.bias, float(gate_logit))

    def _fuse(self, patch_hidden: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        features = self.activation(
            self.input_projection(
                self.norm(torch.cat([patch_hidden.float(), source], dim=-1))
            )
        )
        residual = self.output_projection(features)
        if self.gate_logit is not None:
            residual = residual * self.gate_logit.float().sigmoid()
        elif self.token_gate is not None:
            residual = residual * self.token_gate(features).float().sigmoid()
        residual = residual * self.residual_scale
        return patch_hidden + residual.to(dtype=patch_hidden.dtype)

    def forward(
        self,
        hidden: torch.Tensor,
        spark_feature: torch.Tensor,
        *,
        source_grid: Sequence[int],
        batch_size: int,
        num_frames: int,
        patch_height: int,
        patch_width: int,
        patch_start_idx: int,
        valid_source_frames: int | None = None,
    ) -> torch.Tensor:
        source = self.source_adapter(
            spark_feature,
            source_grid=source_grid,
            num_frames=num_frames,
            patch_height=patch_height,
            patch_width=patch_width,
            valid_source_frames=valid_source_frames,
        ).float()
        expected_patches = int(patch_height) * int(patch_width)
        expected_batch_frames = int(batch_size) * int(num_frames)
        if hidden.ndim != 3 or hidden.shape[-1] != self.decoder_dim:
            raise ValueError(
                f"Expected Pi3 decoder hidden [*,*,{self.decoder_dim}], got {tuple(hidden.shape)}"
            )
        if tuple(source.shape[:2]) != (expected_batch_frames, expected_patches):
            raise ValueError(
                f"Expected Spark decoder source {(expected_batch_frames, expected_patches)}, "
                f"got {tuple(source.shape[:2])}"
            )
        if hidden.shape[0] == expected_batch_frames:
            if hidden.shape[1] != patch_start_idx + expected_patches:
                raise ValueError("Unexpected per-frame Pi3 decoder token count")
            special = hidden[:, :patch_start_idx]
            patch_hidden = hidden[:, patch_start_idx:]
            return torch.cat([special, self._fuse(patch_hidden, source)], dim=1)
        if hidden.shape[0] == int(batch_size):
            tokens_per_frame = patch_start_idx + expected_patches
            if hidden.shape[1] != int(num_frames) * tokens_per_frame:
                raise ValueError("Unexpected cross-frame Pi3 decoder token count")
            grouped = hidden.reshape(batch_size, num_frames, tokens_per_frame, self.decoder_dim)
            patch_hidden = grouped[:, :, patch_start_idx:, :].reshape(
                expected_batch_frames, expected_patches, self.decoder_dim
            )
            patched = self._fuse(patch_hidden, source).reshape(
                batch_size, num_frames, expected_patches, self.decoder_dim
            )
            grouped = grouped.clone()
            grouped[:, :, patch_start_idx:, :] = patched
            return grouped.reshape_as(hidden)
        raise ValueError(
            f"Unexpected Pi3 decoder batch shape {tuple(hidden.shape)} for "
            f"B={batch_size}, N={num_frames}"
        )

    def config(self) -> dict[str, Any]:
        return {
            "decoder_dim": self.decoder_dim,
            "source_dim": self.source_dim,
            "hidden_dim": self.hidden_dim,
            "residual_scale": self.residual_scale,
            "gate_mode": self.gate_mode,
            "source_adapter": self.source_adapter.config(),
        }


class Pi3DecoderFromTokens(nn.Module):
    """Run Pi3's geometry stack from externally supplied patch tokens."""

    def __init__(
        self,
        pi3: nn.Module,
        *,
        freeze_pi3: bool = True,
        decoder_injection_layers: Sequence[int] = (),
        decoder_injection_mode: str = "shared",
        decoder_injection_route: str = "all",
        point_injection_layers: Sequence[int] = (),
        source_channels: int = 3072,
        source_dim: int = 512,
        adapter_hidden_dim: int = 256,
        residual_scale: float = 1.0,
        gate_mode: str = "fixed",
        gate_init: float = 0.5,
    ) -> None:
        super().__init__()
        self.pi3 = pi3
        self.point_injection_layers = tuple(int(i) for i in point_injection_layers)
        if len(set(self.point_injection_layers)) != len(self.point_injection_layers):
            raise ValueError("Duplicate point decoder injection layers")
        if self.point_injection_layers and any(
            i < 0 or i >= len(pi3.point_decoder.blocks) for i in self.point_injection_layers
        ):
            raise ValueError("Point injection index exceeds the point decoder's block count")
        self.point_injection_adapters = nn.ModuleList(
            SparkPi3DecoderResidual(
                source_channels=source_channels,
                decoder_dim=int(pi3.point_decoder.projects.out_features),
                source_dim=source_dim,
                hidden_dim=adapter_hidden_dim,
                residual_scale=residual_scale,
                gate_mode=gate_mode,
                gate_init=gate_init,
            )
            for _ in self.point_injection_layers
        )
        self.decoder_injection_layers = tuple(int(index) for index in decoder_injection_layers)
        if len(set(self.decoder_injection_layers)) != len(self.decoder_injection_layers):
            raise ValueError("Duplicate Pi3 decoder injection layers")
        if any(index < 0 or index >= len(self.pi3.decoder) for index in self.decoder_injection_layers):
            raise ValueError(
                f"Pi3 decoder injection layers must be in [0,{len(self.pi3.decoder) - 1}]"
            )
        self.decoder_injection_mode = str(decoder_injection_mode)
        if self.decoder_injection_mode not in {"shared", "independent"}:
            raise ValueError(f"Unknown Pi3 decoder injection mode: {decoder_injection_mode}")
        self.decoder_injection_route = str(decoder_injection_route)
        if self.decoder_injection_route not in {"all", "depth"}:
            raise ValueError(
                f"Unknown Pi3 decoder injection route: {decoder_injection_route}"
            )
        if self.decoder_injection_layers and self.decoder_injection_mode == "shared":
            self.decoder_injection_shared = SparkPi3DecoderResidual(
                source_channels=source_channels,
                decoder_dim=int(pi3.dec_embed_dim),
                source_dim=source_dim,
                hidden_dim=adapter_hidden_dim,
                residual_scale=residual_scale,
                gate_mode=gate_mode,
                gate_init=gate_init,
            )
            self.decoder_injection_adapters = nn.ModuleList()
        else:
            self.decoder_injection_shared = None
            self.decoder_injection_adapters = nn.ModuleList(
                SparkPi3DecoderResidual(
                    source_channels=source_channels,
                    decoder_dim=int(pi3.dec_embed_dim),
                    source_dim=source_dim,
                    hidden_dim=adapter_hidden_dim,
                    residual_scale=residual_scale,
                    gate_mode=gate_mode,
                    gate_init=gate_init,
                )
                for _ in self.decoder_injection_layers
            )
        if freeze_pi3:
            self.pi3.requires_grad_(False)
            self.pi3.eval()

    def train(self, mode: bool = True) -> "Pi3DecoderFromTokens":
        super().train(mode)
        self.pi3.eval()
        return self

    def forward(
        self,
        patch_tokens: torch.Tensor,
        *,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
        include_full_geometry: bool = True,
        decoder_source: torch.Tensor | None = None,
        decoder_source_grid: Sequence[int] | None = None,
        decoder_valid_source_frames: int | None = None,
        point_patch_tokens: torch.Tensor | None = None,
        s3_features_only: bool = False,
        depth_only: bool = False,
        point_input_adapter: nn.Module | None = None,
        include_camera: bool = True,
    ) -> dict[str, torch.Tensor]:
        patch_size = int(self.pi3.patch_size)
        if height % patch_size or width % patch_size:
            raise ValueError(
                f"Pi3 output size {(height, width)} must be divisible by {patch_size}"
            )
        patch_height, patch_width = height // patch_size, width // patch_size
        expected = (batch_size * num_frames, patch_height * patch_width)
        if patch_tokens.ndim != 3 or tuple(patch_tokens.shape[:2]) != expected:
            raise ValueError(
                f"Expected Pi3 patch tokens [{expected[0]},{expected[1]},D], got "
                f"{tuple(patch_tokens.shape)}"
            )
        if patch_tokens.shape[-1] != int(self.pi3.dec_embed_dim):
            raise ValueError(
                f"Pi3 token dim must be {self.pi3.dec_embed_dim}, got "
                f"{patch_tokens.shape[-1]}"
            )

        if depth_only and (self.decoder_injection_layers or point_patch_tokens is not None):
            raise ValueError("Depth-only fusion must leave the shared Pi3 decoder untouched")
        if self.point_injection_layers and (not depth_only or point_input_adapter is None):
            raise ValueError("Point block injection requires depth-only input fusion")
        injection_context = None
        if self.decoder_injection_layers:
            if decoder_source is None or decoder_source_grid is None:
                raise ValueError("Pi3 decoder injection requires Spark source features and grid")
            layer_to_adapter = {
                layer: index for index, layer in enumerate(self.decoder_injection_layers)
            }

            def injection_context(layer: int, hidden: torch.Tensor, B: int, N: int, _hw: int) -> torch.Tensor:
                adapter_index = layer_to_adapter.get(int(layer))
                if adapter_index is None:
                    return hidden
                adapter = (
                    self.decoder_injection_shared
                    if self.decoder_injection_shared is not None
                    else self.decoder_injection_adapters[adapter_index]
                )
                return adapter(
                    hidden,
                    decoder_source,
                    source_grid=decoder_source_grid,
                    batch_size=B,
                    num_frames=N,
                    patch_height=patch_height,
                    patch_width=patch_width,
                    patch_start_idx=int(self.pi3.patch_start_idx),
                    valid_source_frames=decoder_valid_source_frames,
                )

        if point_patch_tokens is not None:
            if point_patch_tokens.shape != patch_tokens.shape:
                raise ValueError("Point and camera Pi3 patch tokens must have identical shapes")
            camera_decoder_hidden, pos = self.pi3.decode(
                patch_tokens, num_frames, height, width,
                decoder_injection=None,
            )
            point_decoder_hidden, point_pos = self.pi3.decode(
                point_patch_tokens, num_frames, height, width,
                decoder_injection=injection_context,
            )
        elif self.decoder_injection_route == "depth" and injection_context is not None:
            camera_decoder_hidden, pos = self.pi3.decode(
                patch_tokens, num_frames, height, width,
                decoder_injection=None,
            )
            if include_full_geometry:
                point_decoder_hidden, point_pos = self.pi3.decode(
                    patch_tokens, num_frames, height, width,
                    decoder_injection=injection_context,
                )
            else:
                point_decoder_hidden, point_pos = camera_decoder_hidden, pos
        else:
            camera_decoder_hidden, pos = self.pi3.decode(
                patch_tokens, num_frames, height, width,
                decoder_injection=injection_context,
            )
            point_decoder_hidden, point_pos = camera_decoder_hidden, pos

        output = {
            "patch": patch_tokens,
            "decoder_hidden": camera_decoder_hidden,
            "point_decoder_hidden": point_decoder_hidden,
            "position": pos,
        }
        if point_input_adapter is not None:
            if not depth_only or decoder_source is None or decoder_source_grid is None:
                raise ValueError("Point-input adapter requires depth-only mode and Spark hidden")
            point_decoder_hidden = point_input_adapter(
                point_decoder_hidden,
                decoder_source,
                source_grid=decoder_source_grid,
                batch_size=batch_size,
                num_frames=num_frames,
                patch_height=patch_height,
                patch_width=patch_width,
                patch_start_idx=int(self.pi3.patch_start_idx),
                valid_source_frames=decoder_valid_source_frames,
            )
            output["point_decoder_hidden"] = point_decoder_hidden
        if s3_features_only:
            if not include_full_geometry:
                raise ValueError("S3 feature-only mode requires confidence output")
            conf_hidden = self.pi3.conf_decoder(point_decoder_hidden, xpos=point_pos)
            with torch.amp.autocast(device_type=patch_tokens.device.type, enabled=False):
                conf = self.pi3.conf_head(
                    [conf_hidden.float()[:, self.pi3.patch_start_idx :]],
                    (height, width),
                ).reshape(batch_size, num_frames, height, width, -1)
            output["conf"] = conf
            return output

        if include_camera:
            camera_hidden = self.pi3.camera_decoder(camera_decoder_hidden, xpos=pos)
            with torch.amp.autocast(device_type=patch_tokens.device.type, enabled=False):
                camera_poses = self.pi3.camera_head(
                    camera_hidden.float()[:, self.pi3.patch_start_idx :],
                    patch_height,
                    patch_width,
                ).reshape(batch_size, num_frames, 4, 4)
            output.update(camera_hidden=camera_hidden, camera_poses=camera_poses)
        if not include_full_geometry:
            return output

        point_injection = None
        if self.point_injection_layers:
            layer_to_point_adapter = dict(zip(self.point_injection_layers, self.point_injection_adapters))

            def point_injection(layer: int, hidden: torch.Tensor) -> torch.Tensor:
                adapter = layer_to_point_adapter.get(layer)
                if adapter is None:
                    return hidden
                return adapter(
                    hidden, decoder_source,
                    source_grid=decoder_source_grid,
                    batch_size=batch_size, num_frames=num_frames,
                    patch_height=patch_height, patch_width=patch_width,
                    patch_start_idx=int(self.pi3.patch_start_idx),
                    valid_source_frames=decoder_valid_source_frames,
                )

        if point_injection is None:
            point_hidden = self.pi3.point_decoder(point_decoder_hidden, xpos=point_pos)
        else:
            point_hidden = self.pi3.point_decoder(
                point_decoder_hidden, xpos=point_pos, block_injection=point_injection,
            )
        conf_hidden = self.pi3.conf_decoder(point_decoder_hidden, xpos=point_pos)
        with torch.amp.autocast(device_type=patch_tokens.device.type, enabled=False):
            point_ret = self.pi3.point_head(
                [point_hidden.float()[:, self.pi3.patch_start_idx :]],
                (height, width),
            ).reshape(batch_size, num_frames, height, width, -1)
            xy, z = point_ret.split([2, 1], dim=-1)
            z = torch.exp(z)
            local_points = torch.cat([xy * z, z], dim=-1)
            conf = self.pi3.conf_head(
                [conf_hidden.float()[:, self.pi3.patch_start_idx :]],
                (height, width),
            ).reshape(batch_size, num_frames, height, width, -1)
            if not include_camera:
                points = local_points
            else:
                homogeneous = torch.cat(
                    [local_points, torch.ones_like(local_points[..., :1])], dim=-1
                )
                points = torch.einsum(
                    "bnij,bnhwj->bnhwi", camera_poses, homogeneous
                )[..., :3]
        output.update(
            {
                "local_points": local_points,
                "points": points,
                "conf": conf,
            }
        )
        return output


class Pi3ToSparkLatentFeedback(nn.Module):
    """Zero-initialized geometry feedback applied before Spark VAE decoding."""

    def __init__(
        self,
        *,
        geometry_dim: int = 2048,
        latent_channels: int = 16,
        hidden_dim: int = 128,
        gate_mode: str = "fixed",
        gate_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.geometry_dim = int(geometry_dim)
        self.latent_channels = int(latent_channels)
        self.hidden_dim = int(hidden_dim)
        self.gate_mode = str(gate_mode)
        if self.gate_mode not in {"fixed", "learned_scalar"}:
            raise ValueError(f"Unknown feedback gate mode: {gate_mode}")
        self.gate_init = float(gate_init)
        if not 0.0 < self.gate_init <= 1.0:
            raise ValueError("Feedback gate init must be in (0, 1]")
        self.norm = nn.LayerNorm(self.geometry_dim)
        self.input_projection = nn.Linear(self.geometry_dim, self.hidden_dim)
        self.activation = nn.GELU()
        self.output_projection = nn.Linear(self.hidden_dim, self.latent_channels)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        if self.gate_mode == "learned_scalar":
            # Store the inverse-sigmoid so the configured initial multiplier is
            # represented exactly while keeping the gate bounded during training.
            init = min(max(self.gate_init, 1e-5), 1.0 - 1e-5)
            self.gate_logit = nn.Parameter(torch.logit(torch.tensor(init)))
        else:
            self.register_parameter("gate_logit", None)

    def forward(
        self,
        base_restored_latent: torch.Tensor,
        decoder_hidden: torch.Tensor,
        *,
        batch_size: int,
        num_frames: int,
        patch_height: int,
        patch_width: int,
        patch_start_idx: int,
    ) -> torch.Tensor:
        if base_restored_latent.ndim != 5:
            raise ValueError(
                "Expected restored Spark latent [B,C,T,H,W], got "
                f"{tuple(base_restored_latent.shape)}"
            )
        if base_restored_latent.shape[0] != batch_size:
            raise ValueError("Spark latent and Pi3 batch sizes differ")
        patch_hidden = decoder_hidden[:, int(patch_start_idx) :]
        expected = (batch_size * num_frames, patch_height * patch_width)
        if tuple(patch_hidden.shape[:2]) != expected:
            raise ValueError(
                f"Expected Pi3 decoder patches {expected}, got {tuple(patch_hidden.shape[:2])}"
            )
        if patch_hidden.shape[-1] != self.geometry_dim:
            raise ValueError(
                f"Expected Pi3 geometry dim {self.geometry_dim}, got {patch_hidden.shape[-1]}"
            )

        feedback = self.output_projection(
            self.activation(self.input_projection(self.norm(patch_hidden)))
        )
        feedback = feedback.reshape(
            batch_size,
            num_frames,
            patch_height,
            patch_width,
            self.latent_channels,
        ).permute(0, 4, 1, 2, 3)
        feedback = F.interpolate(
            feedback.float(),
            size=base_restored_latent.shape[2:],
            mode="trilinear",
            align_corners=False,
        ).to(dtype=base_restored_latent.dtype)
        if self.gate_mode == "learned_scalar":
            gate = self.gate_logit.sigmoid().to(dtype=feedback.dtype)
        else:
            gate = feedback.new_tensor(self.gate_init)
        return base_restored_latent + gate * feedback

    def config(self) -> dict[str, int]:
        return {
            "geometry_dim": self.geometry_dim,
            "latent_channels": self.latent_channels,
            "hidden_dim": self.hidden_dim,
            "gate_mode": self.gate_mode,
            "gate_init": self.gate_init,
        }


def decode_spark_latent(
    vae: nn.Module,
    latent: torch.Tensor,
    *,
    scaling_factor: float | None = None,
) -> torch.Tensor:
    """Decode a Spark latent while preserving gradients for joint training."""

    scale = (
        float(scaling_factor)
        if scaling_factor is not None
        else float(vae.config.scaling_factor)
    )
    decoded = vae.decode(latent / scale)
    sample = decoded.sample if hasattr(decoded, "sample") else decoded[0]
    return (sample * 0.5 + 0.5).clamp(0.0, 1.0)


def encode_spark_empty_prompt(pipe: Any, *, batch_size: int = 1) -> torch.Tensor:
    """Encode Spark's empty prompt once for reuse in no-reference training."""

    with torch.no_grad():
        token_ids = pipe.tokenizer(
            "",
            padding="max_length",
            max_length=int(pipe.transformer.config.max_text_seq_length),
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        ).input_ids.to(pipe.device)
        embedding = pipe.text_encoder(token_ids)[0].to(dtype=pipe.dtype)
    if batch_size != embedding.shape[0]:
        embedding = embedding.expand(batch_size, -1, -1).contiguous()
    return embedding


def spark_no_ref_forward_with_features(
    pipe: Any,
    degraded_video: torch.Tensor,
    *,
    empty_prompt_embedding: torch.Tensor,
    block_index: int,
    block_indices: Sequence[int] | None = None,
    block_weights: torch.Tensor | None = None,
    prepare_rotary: Any,
    sr_noise_step: int = 399,
    decode_rgb: bool = True,
) -> dict[str, torch.Tensor | tuple[int, int, int]]:
    """Differentiable no-ref Spark forward that exposes a transformer hidden.

    This mirrors the official one-step ``process_video_ref_i2v`` path for
    ``noise_step=0`` and no reference frames. The VAE encoder stays frozen; the
    transformer forward is intentionally grad-enabled for geometry LoRA.
    """

    video = degraded_video.to(pipe.device, dtype=pipe.dtype)
    with torch.no_grad():
        lq_latent = encode_spark_vae_latent(pipe.vae, video, sample=True).detach()
    full_ref_latent = torch.zeros_like(lq_latent)
    input_latent = torch.cat([lq_latent, full_ref_latent], dim=1)
    latent_height, latent_width = input_latent.shape[-2:]
    patch_size_t = pipe.transformer.config.patch_size_t
    temporal_padding = 0
    if patch_size_t is not None:
        temporal_padding = input_latent.shape[2] % int(patch_size_t)
        if temporal_padding:
            input_latent = torch.cat(
                [
                    input_latent[:, :, :1].expand(
                        -1, -1, temporal_padding, -1, -1
                    ),
                    input_latent,
                ],
                dim=2,
            )
    latents = input_latent.permute(0, 2, 1, 3, 4)
    batch_size, latent_frames, _, latent_height, latent_width = latents.shape
    spatial_patch = int(pipe.transformer.config.patch_size)
    spatial_pad_h = (-latent_height) % spatial_patch
    spatial_pad_w = (-latent_width) % spatial_patch
    if spatial_pad_h or spatial_pad_w:
        # Pi3's 512-wide loader can produce odd VAE latent dimensions (e.g.
        # 47x63). Extend only the partial edge patch for Spark's patch embed.
        latents = F.pad(
            latents, (0, spatial_pad_w, 0, spatial_pad_h, 0, 0), mode="replicate"
        )
        latent_height += spatial_pad_h
        latent_width += spatial_pad_w
    temporal_patch = (
        1
        if pipe.transformer.config.patch_size_t is None
        else int(pipe.transformer.config.patch_size_t)
    )
    if latent_frames % temporal_patch:
        raise ValueError(
            "Spark transformer temporal grid is not patch-aligned after padding: "
            f"video={tuple(video.shape)}, latent={tuple(latents.shape)}, "
            f"patch_size_t={temporal_patch}"
        )
    if latent_height % spatial_patch or latent_width % spatial_patch:
        raise ValueError(
            "Spark transformer spatial grid must be divisible by patch_size: "
            f"video={tuple(video.shape)}, latent={tuple(latents.shape)}, "
            f"patch_size={spatial_patch}. Use the trained 448x336 RGB scale."
        )
    prompt = empty_prompt_embedding.to(latents.device, dtype=latents.dtype)
    if prompt.shape[0] != batch_size:
        prompt = prompt.expand(batch_size, -1, -1).contiguous()
    timesteps = torch.full(
        (batch_size,),
        fill_value=int(sr_noise_step),
        dtype=torch.long,
        device=latents.device,
    )
    vae_scale = 2 ** (len(pipe.vae.config.block_out_channels) - 1)
    rotary = (
        prepare_rotary(
            height=latent_height * vae_scale,
            width=latent_width * vae_scale,
            num_frames=latent_frames,
            transformer_config=pipe.transformer.config,
            vae_scale_factor_spatial=vae_scale,
            device=latents.device,
        )
        if pipe.transformer.config.use_rotary_positional_embeddings
        else None
    )
    ofs = None
    if pipe.transformer.config.ofs_embed_dim is not None:
        ofs = torch.full(
            (batch_size,), fill_value=2.0, device=latents.device, dtype=latents.dtype
        )

    selected_blocks = (
        tuple(int(index) for index in block_indices)
        if block_indices is not None
        else (int(block_index),)
    )
    if not selected_blocks:
        raise ValueError("At least one Spark transformer block must be selected")
    if len(set(selected_blocks)) != len(selected_blocks):
        raise ValueError(f"Duplicate Spark transformer blocks: {selected_blocks}")
    with ExitStack() as stack:
        taps = [
            stack.enter_context(
                SparkTransformerFeatureTap(
                    pipe.transformer, block_index=index, retain_grad=True
                )
            )
            for index in selected_blocks
        ]
        predicted_noise = pipe.transformer(
            hidden_states=latents,
            encoder_hidden_states=prompt,
            timestep=timesteps,
            image_rotary_emb=rotary,
            ofs=ofs,
            return_dict=False,
        )[0]
        transformer_features = [tap.require_feature() for tap in taps]
    transformer_feature_stack = torch.stack(transformer_features, dim=0)
    if len(transformer_features) == 1:
        transformer_feature = transformer_features[0]
    else:
        if block_weights is None:
            weights = torch.full(
                (len(transformer_features),),
                1.0 / len(transformer_features),
                device=transformer_features[0].device,
                dtype=transformer_features[0].dtype,
            )
        else:
            if block_weights.ndim != 1 or block_weights.numel() != len(
                transformer_features
            ):
                raise ValueError(
                    "Spark block weights must match selected blocks: "
                    f"weights={tuple(block_weights.shape)} blocks={selected_blocks}"
                )
            weights = block_weights.softmax(dim=0).to(
                device=transformer_features[0].device,
                dtype=transformer_features[0].dtype,
            )
        transformer_feature = transformer_feature_stack.mul(
            weights[:, None, None, None]
        ).sum(dim=0)
    predicted_noise = predicted_noise[:, :, :16].transpose(1, 2)
    lq_sample = latents[:, :, :16].transpose(1, 2)
    restored_latent = pipe.scheduler.get_velocity(
        predicted_noise, lq_sample, timesteps
    )
    if temporal_padding:
        restored_latent = restored_latent[:, :, temporal_padding:]
    restored_latent = restored_latent[..., : input_latent.shape[-2], : input_latent.shape[-1]]
    feature_grid = spark_transformer_grid(
        (batch_size, 16, latent_frames, latent_height, latent_width),
        patch_size=int(pipe.transformer.config.patch_size),
        patch_size_t=(
            int(pipe.transformer.config.patch_size_t)
            if pipe.transformer.config.patch_size_t is not None
            else None
        ),
    )
    output: dict[str, torch.Tensor | tuple[int, int, int]] = {
        "lq_latent": lq_latent,
        "transformer_feature": transformer_feature,
        "transformer_feature_stack": transformer_feature_stack,
        "feature_grid": feature_grid,
        "restored_latent": restored_latent,
    }
    if decode_rgb:
        output["restored_rgb"] = decode_spark_latent(pipe.vae, restored_latent)
    return output


def configure_spark_transformer_lora(
    transformer: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 8.0,
    target_modules: Sequence[str] = ("to_q", "to_k", "to_v", "to_out.0"),
    block_indices: Sequence[int] | None = None,
    adapter_name: str = "geometry",
) -> dict[str, Any]:
    """Install a geometry LoRA using SparkVSR's official PEFT integration.

    ``block_indices`` can limit training to blocks at or before the tapped hidden
    state. Existing Spark weights remain frozen. The function imports PEFT only
    when requested so the shared adapter itself stays dependency-light.
    """

    if rank <= 0 or alpha <= 0:
        raise ValueError("Spark LoRA rank and alpha must be positive")
    try:
        from peft import LoraConfig
    except ImportError as error:
        raise RuntimeError("PEFT is required to train Spark transformer LoRA") from error
    add_adapter = getattr(transformer, "add_adapter", None)
    if add_adapter is None:
        raise TypeError("Spark transformer does not expose diffusers PEFT add_adapter")

    transformer.requires_grad_(False)
    config = LoraConfig(
        r=int(rank),
        lora_alpha=float(alpha),
        init_lora_weights=True,
        target_modules=list(target_modules),
    )
    try:
        add_adapter(config, adapter_name=adapter_name)
    except TypeError:
        add_adapter(config, adapter_name)

    selected = None if block_indices is None else {int(index) for index in block_indices}
    trainable_names = []
    for name, parameter in transformer.named_parameters():
        is_lora = "lora_" in name and adapter_name in name
        if is_lora and selected is not None:
            parts = name.split(".")
            try:
                block_index = int(parts[parts.index("transformer_blocks") + 1])
            except (ValueError, IndexError):
                block_index = -1
            is_lora = block_index in selected
        parameter.requires_grad_(is_lora)
        if is_lora:
            trainable_names.append(name)
    if not trainable_names:
        raise RuntimeError("No Spark transformer LoRA parameters were enabled")
    return {
        "adapter_name": adapter_name,
        "rank": int(rank),
        "alpha": float(alpha),
        "target_modules": list(target_modules),
        "block_indices": sorted(selected) if selected is not None else None,
        "trainable_tensors": len(trainable_names),
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in transformer.parameters()
            if parameter.requires_grad
        ),
    }
