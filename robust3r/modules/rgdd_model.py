"""Shared geometry and restoration forward pass for Robust3R inference."""

from __future__ import annotations

import argparse
from typing import Any

import torch

from robust3r.geometry.models.scene import Robust3RGeometry
from robust3r.geometry.utils.geometry import homogenize_points
from robust3r.modules.spark_pi3_shared_encoder import (
    Pi3DecoderFromTokens,
    Pi3ToSparkLatentFeedback,
    SparkFeatureAdapter,
    SparkFeatureTokenResidual,
    SparkLatentTokenResidual,
    SparkPi3DecoderResidual,
    spark_no_ref_forward_with_features,
    spark_vae_frames,
)


def pad_spark_video(rgb: torch.Tensor) -> torch.Tensor:
    video = rgb.mul(2).sub(1).permute(0, 2, 1, 3, 4)
    frames = video.shape[2]
    padded = 1 if frames == 1 else ((frames - 1 + 7) // 8) * 8 + 1
    if padded > frames:
        video = torch.cat(
            [video, video[:, :, -1:].expand(-1, -1, padded - frames, -1, -1)], dim=2
        )
    return video


class FullSparkPi3(torch.nn.Module):
    def __init__(self, pipe: Any, p1: Robust3RGeometry, args: argparse.Namespace, prepare_rotary) -> None:
        super().__init__()
        self.pipe = pipe
        self.prepare_rotary = prepare_rotary
        self.spark_transformer = pipe.transformer
        self.s2_depth_architecture = str(getattr(args, "s2_depth_architecture", "none"))
        if self.s2_depth_architecture not in {
            "none", "point_input", "point_multilevel", "shared_depth"
        }:
            raise ValueError(
                "Unsupported S2 architecture; predecoder is retired. "
                "Use point_input, point_multilevel, or shared_depth."
            )
        self.depth_only = self.s2_depth_architecture in {"point_input", "point_multilevel"}
        self.shared_depth = self.s2_depth_architecture == "shared_depth"
        raw_decoder_layers = str(getattr(args, "pi3_decoder_layers", "")).strip()
        self.pi3_decoder_layers = (
            tuple(int(value.strip()) for value in raw_decoder_layers.split(",") if value.strip())
            if raw_decoder_layers
            else ()
        )
        if len(set(self.pi3_decoder_layers)) != len(self.pi3_decoder_layers):
            raise ValueError(f"Invalid Pi3 decoder layer selection: {self.pi3_decoder_layers}")
        if self.depth_only and (
            self.pi3_decoder_layers or args.feature_source != "task_dual"
            or args.fusion_mode != "residual" or args.ablation != "latent_to_pi3"
        ):
            raise ValueError("Depth-only S2 requires frozen backbones and no shared decoder injection")
        self.point_decoder_layers = (
            tuple(int(i.strip()) for i in str(getattr(args, "point_decoder_layers", "0,2,4")).split(",") if i.strip())
            if self.s2_depth_architecture == "point_multilevel" else ()
        )
        if self.s2_depth_architecture == "point_multilevel" and not self.point_decoder_layers:
            raise ValueError("point_multilevel requires at least one point decoder injection")
        self.pi3_decoder_injection_mode = str(
            getattr(args, "pi3_decoder_injection_mode", "shared")
        )
        self.pi3_decoder_injection_route = str(
            getattr(args, "pi3_decoder_injection_route", "all")
        )
        self.geometry = Pi3DecoderFromTokens(
            p1,
            decoder_injection_layers=self.pi3_decoder_layers,
            decoder_injection_mode=self.pi3_decoder_injection_mode,
            decoder_injection_route=self.pi3_decoder_injection_route,
            point_injection_layers=self.point_decoder_layers,
            source_channels=(
                int(pipe.transformer.config.num_attention_heads)
                * int(pipe.transformer.config.attention_head_dim)
            ),
            source_dim=int(getattr(args, "pi3_decoder_source_dim", 512)),
            adapter_hidden_dim=int(getattr(args, "pi3_decoder_adapter_hidden_dim", 256)),
            residual_scale=float(getattr(args, "pi3_decoder_residual_scale", 1.0)),
            gate_mode=str(getattr(args, "pi3_decoder_gate_mode", "fixed")),
            gate_init=float(getattr(args, "pi3_decoder_gate_init", 0.5)),
        )
        hidden_channels = (
            int(pipe.transformer.config.num_attention_heads)
            * int(pipe.transformer.config.attention_head_dim)
        )
        self.point_input_residual = SparkPi3DecoderResidual(
            source_channels=hidden_channels,
            decoder_dim=2 * int(p1.dec_embed_dim),
            source_dim=int(getattr(args, "pi3_decoder_source_dim", 512)),
            hidden_dim=int(getattr(args, "pi3_decoder_adapter_hidden_dim", 256)),
            residual_scale=float(getattr(args, "pi3_decoder_residual_scale", 1.0)),
            gate_mode=str(getattr(args, "pi3_decoder_gate_mode", "fixed")),
            gate_init=float(getattr(args, "pi3_decoder_gate_init", 0.5)),
        )
        self.fusion_mode = args.fusion_mode
        self.input_fusion = str(getattr(args, "input_fusion", "on"))
        self.block = int(args.spark_block)
        raw_blocks = str(getattr(args, "spark_blocks", "")).strip()
        self.blocks = (
            tuple(int(value.strip()) for value in raw_blocks.split(",") if value.strip())
            if raw_blocks
            else (self.block,)
        )
        if not self.blocks or len(set(self.blocks)) != len(self.blocks):
            raise ValueError(f"Invalid Spark hidden block selection: {self.blocks}")
        self.hidden_fusion = str(getattr(args, "hidden_fusion", "feature_sum"))
        self.hidden_residual = SparkFeatureTokenResidual(
            source_channels=hidden_channels,
            token_dim=int(p1.dec_embed_dim),
            source_dim=int(getattr(args, "adapter_source_dim", 256)),
            hidden_dim=int(
                getattr(args, "hidden_adapter_hidden_dim", None)
                or getattr(args, "adapter_hidden_dim", 256)
            ),
        )
        self.hidden_residuals = torch.nn.ModuleList(
            SparkFeatureTokenResidual(
                source_channels=hidden_channels,
                token_dim=int(p1.dec_embed_dim),
                source_dim=int(getattr(args, "adapter_source_dim", 256)),
                hidden_dim=int(
                    getattr(args, "hidden_adapter_hidden_dim", None)
                    or getattr(args, "adapter_hidden_dim", 256)
                ),
            )
            for _ in self.blocks
        ) if self.hidden_fusion == "residual_sum" else torch.nn.ModuleList()
        self.hidden_replacement = SparkFeatureAdapter(
            source_channels=hidden_channels,
            token_dim=int(p1.dec_embed_dim),
            hidden_dim=int(getattr(args, "adapter_hidden_dim", 256)),
        )
        self.latent_residual = SparkLatentTokenResidual(
            latent_channels=16,
            token_dim=int(p1.dec_embed_dim),
            hidden_dim=int(
                getattr(args, "latent_adapter_hidden_dim", None)
                or getattr(args, "adapter_hidden_dim", 256)
            ),
        )
        self.latent_replacement = SparkFeatureAdapter(
            source_channels=16,
            token_dim=int(p1.dec_embed_dim),
            hidden_dim=int(getattr(args, "adapter_hidden_dim", 256)),
        )
        self.feedback_hidden_dim = int(getattr(args, "feedback_hidden_dim", 128))
        self.closed_loop_steps = int(getattr(args, "closed_loop_steps", 0))
        self.feedback_detach_geometry = bool(
            getattr(args, "feedback_detach_geometry", False)
        )
        self.feedback_gate_mode = str(getattr(args, "feedback_gate_mode", "fixed"))
        self.feedback_gate_init = float(getattr(args, "feedback_gate_init", 1.0))
        self.confidence_reentry = bool(getattr(args, "confidence_reentry", False))
        self.confidence_reentry_threshold = float(
            getattr(args, "confidence_reentry_threshold", 0.5)
        )
        self.confidence_reentry_temperature = float(
            getattr(args, "confidence_reentry_temperature", 10.0)
        )
        if self.feedback_hidden_dim <= 0:
            raise ValueError("feedback_hidden_dim must be positive")
        if self.closed_loop_steps < 0:
            raise ValueError("closed_loop_steps must be non-negative")
        if self.closed_loop_steps and args.ablation not in {"bidirectional", "bidirectional_lora"}:
            raise ValueError("closed_loop_steps requires a bidirectional ablation")
        if self.closed_loop_steps and args.feature_source not in {"task_dual", "denoised_latent"}:
            raise ValueError("closed_loop_steps currently requires task_dual or denoised_latent features")
        self.feedback = (
            Pi3ToSparkLatentFeedback(
                geometry_dim=2 * int(p1.dec_embed_dim),
                latent_channels=16,
                hidden_dim=self.feedback_hidden_dim,
                gate_mode=self.feedback_gate_mode,
                gate_init=self.feedback_gate_init,
            )
            if args.ablation in {"bidirectional", "bidirectional_lora"}
            else None
        )
        self.hidden_block_logits = (
            torch.nn.Parameter(torch.zeros(len(self.blocks)))
            if len(self.blocks) > 1
            else None
        )
        self.feature_source = args.feature_source
        self.fusion_gate = getattr(args, "fusion_gate", "sum")
        self.feature_gate_logits = (
            torch.nn.Parameter(torch.zeros(2))
            if self.feature_source == "dual" and self.fusion_gate == "learned"
            else None
        )
        if self.feature_source in {"dual", "task_dual"} and self.fusion_mode != "residual":
            raise ValueError("Dual feature fusion currently supports residual mode only")
        if self.hidden_fusion == "residual_sum" and (
            self.feature_source != "hidden" or self.fusion_mode != "residual"
        ):
            raise ValueError(
                "Per-block hidden adapters require hidden feature source and residual fusion"
            )
        if self.pi3_decoder_layers and self.feature_source not in {"hidden", "task_dual"}:
            raise ValueError("Pi3 decoder hidden injection requires hidden or task_dual features")
        self.geometry_grad_to_spark = args.ablation == "bidirectional_lora"

    def forward(
        self,
        degraded_rgb: torch.Tensor,
        empty_prompt: torch.Tensor,
        *,
        include_depth: bool,
        return_rgb_features: bool = False,
        s3_features_only: bool = False,
        include_camera: bool = True,
    ) -> dict[str, torch.Tensor]:
        batch, frames, channels, height, width = degraded_rgb.shape
        spark_video = pad_spark_video(degraded_rgb)
        spark = spark_no_ref_forward_with_features(
            self.pipe,
            spark_video,
            empty_prompt_embedding=empty_prompt,
            block_index=self.block,
            block_indices=self.blocks,
            block_weights=self.hidden_block_logits,
            prepare_rotary=self.prepare_rotary,
            decode_rgb=False,
        )
        restored_latent = spark["restored_latent"]
        spark_hidden = spark["transformer_feature"]
        spark_hidden_stack = spark["transformer_feature_stack"]
        source_grid = spark["feature_grid"]
        assert isinstance(restored_latent, torch.Tensor)
        assert isinstance(spark_hidden, torch.Tensor)
        assert isinstance(spark_hidden_stack, torch.Tensor)
        assert isinstance(source_grid, tuple)
        temporal_patch = self.pipe.transformer.config.patch_size_t
        temporal_patch = 1 if temporal_patch is None else int(temporal_patch)
        padded_vae_frames = spark_vae_frames(int(spark_video.shape[2]))
        transformer_prepend = (
            padded_vae_frames % temporal_patch if temporal_patch > 1 else 0
        )
        valid_hidden_frames = (
            spark_vae_frames(frames) + transformer_prepend + temporal_patch - 1
        ) // temporal_patch
        if valid_hidden_frames > int(source_grid[0]):
            raise RuntimeError(
                f"Valid Spark hidden frames {valid_hidden_frames} exceed grid {source_grid}"
            )
        selected_feature = (
            spark_hidden if self.feature_source == "hidden" else restored_latent
        )
        feature_for_geometry = (
            selected_feature
            if self.geometry_grad_to_spark or self.hidden_block_logits is not None
            else selected_feature.detach()
        )
        hidden_for_geometry = (
            spark_hidden
            if self.geometry_grad_to_spark or self.hidden_block_logits is not None
            else spark_hidden.detach()
        )
        latent_for_geometry = (
            restored_latent if self.geometry_grad_to_spark else restored_latent.detach()
        )
        pi3 = self.geometry.pi3
        patch_h, patch_w = height // int(pi3.patch_size), width // int(pi3.patch_size)
        if self.depth_only:
            # Preserve standalone S1's encoder precision. The shared decoder
            # below also inherits the caller's autocast state and runs once.
            with torch.no_grad():
                normalized = ((degraded_rgb - pi3.image_mean) / pi3.image_std).reshape(
                    batch * frames, channels, height, width
                )
                p1_patch = pi3.encoder(normalized, is_training=True)
                if isinstance(p1_patch, dict):
                    p1_patch = p1_patch["x_norm_patchtokens"]
        with torch.autocast(device_type=degraded_rgb.device.type, enabled=False):
            if self.fusion_mode == "residual":
                if not self.depth_only:
                    with (nullcontext() if getattr(self, "joint_s1_s2", False) else torch.no_grad()):
                        flat = ((degraded_rgb - pi3.image_mean) / pi3.image_std).reshape(
                            batch * frames, channels, height, width
                        )
                        p1_patch = pi3.encoder(flat, is_training=True)["x_norm_patchtokens"]
                        if not getattr(self, "joint_s1_s2", False):
                            p1_patch = p1_patch.detach()
                if self.feature_source == "task_dual":
                    if self.depth_only:
                        camera_patch = p1_patch
                        patch = p1_patch
                    else:
                        hidden_patch = (
                            p1_patch.float()
                            if self.input_fusion == "off"
                            else self.hidden_residual(
                                p1_patch.float(), hidden_for_geometry.float(),
                                source_grid=source_grid, num_frames=frames,
                                patch_height=patch_h, patch_width=patch_w,
                                valid_source_frames=valid_hidden_frames,
                            )
                        )
                        patch = hidden_patch
                        if self.shared_depth:
                            # Single-route S2: remove the task-dual latent/camera
                            # adapter. Camera and point heads consume the same
                            # hidden/depth tokens through one shared Pi3 decode.
                            camera_patch = hidden_patch
                        else:
                            latent_patch = self.latent_residual(
                                p1_patch.float(), latent_for_geometry.float(),
                                valid_source_frames=spark_vae_frames(frames),
                                num_frames=frames, patch_height=patch_h, patch_width=patch_w,
                            )
                            camera_patch = latent_patch
                elif self.feature_source == "hidden":
                    if self.input_fusion == "off":
                        patch = p1_patch.float()
                    elif self.hidden_fusion == "residual_sum":
                        if spark_hidden_stack.shape[0] != len(self.hidden_residuals):
                            raise RuntimeError("Spark hidden stack and adapter count differ")
                        weights = self.hidden_block_logits.float().softmax(dim=0).to(
                            device=p1_patch.device, dtype=p1_patch.dtype
                        )
                        deltas = []
                        for adapter, hidden_feature in zip(
                            self.hidden_residuals, spark_hidden_stack.unbind(dim=0)
                        ):
                            adapted = adapter(
                                p1_patch.float(), hidden_feature.detach().float(),
                                source_grid=source_grid, num_frames=frames,
                                patch_height=patch_h, patch_width=patch_w,
                                valid_source_frames=valid_hidden_frames,
                            )
                            deltas.append(adapted - p1_patch.float())
                        patch = p1_patch.float() + torch.stack(deltas, dim=0).mul(
                            weights[:, None, None, None]
                        ).sum(dim=0)
                    else:
                        patch = self.hidden_residual(
                            p1_patch.float(), feature_for_geometry.float(),
                            source_grid=source_grid, num_frames=frames,
                            patch_height=patch_h, patch_width=patch_w,
                            valid_source_frames=valid_hidden_frames,
                        )
                elif self.feature_source == "denoised_latent":
                    patch = self.latent_residual(
                        p1_patch.float(), feature_for_geometry.float(),
                        valid_source_frames=spark_vae_frames(frames),
                        num_frames=frames, patch_height=patch_h, patch_width=patch_w,
                    )
                else:
                    hidden_patch = self.hidden_residual(
                        p1_patch.float(), hidden_for_geometry.float(),
                        source_grid=source_grid, num_frames=frames,
                        patch_height=patch_h, patch_width=patch_w,
                        valid_source_frames=valid_hidden_frames,
                    )
                    latent_patch = self.latent_residual(
                        p1_patch.float(), latent_for_geometry.float(),
                        valid_source_frames=spark_vae_frames(frames),
                        num_frames=frames, patch_height=patch_h, patch_width=patch_w,
                    )
                    hidden_delta = hidden_patch - p1_patch.float()
                    latent_delta = latent_patch - p1_patch.float()
                    if self.feature_gate_logits is None:
                        weights = hidden_delta.new_tensor([1.0, 1.0])
                    else:
                        weights = self.feature_gate_logits.float().softmax(dim=0).to(
                            device=hidden_delta.device, dtype=hidden_delta.dtype
                        )
                    patch = p1_patch.float() + weights[0] * hidden_delta + weights[1] * latent_delta
                geometry_residual_rms = (patch - p1_patch.float()).square().mean().sqrt()
            else:
                if self.feature_source == "hidden":
                    patch = self.hidden_replacement(
                        feature_for_geometry.float(), source_grid=source_grid,
                        num_frames=frames, patch_height=patch_h, patch_width=patch_w,
                        valid_source_frames=valid_hidden_frames,
                    )
                else:
                    patch = self.latent_replacement(
                        feature_for_geometry.float(),
                        valid_source_frames=spark_vae_frames(frames),
                        num_frames=frames, patch_height=patch_h, patch_width=patch_w,
                    )
                geometry_residual_rms = patch.square().mean().sqrt()
        if self.feature_source == "task_dual" and self.s2_depth_architecture == "none":
            camera_patch = latent_patch
        elif self.feature_source != "task_dual":
            camera_patch = patch
        point_patch = (
            patch
            if self.feature_source == "task_dual"
            and not self.depth_only
            and not self.shared_depth
            else None
        )
        # Inference-only ablation: retain the trained task-dual point/depth
        # path while restoring the frozen S1 patch tokens for camera decoding.
        # The attribute is intentionally absent during training and defaults
        # to False so existing checkpoints and training semantics are unchanged.
        if getattr(self, "taskdual_camera_bypass", False):
            if self.feature_source != "task_dual":
                raise RuntimeError(
                    "taskdual_camera_bypass requires feature_source=task_dual"
                )
            camera_patch = p1_patch if self.depth_only else p1_patch.float()

        def run_geometry(
            camera_tokens: torch.Tensor,
            point_tokens: torch.Tensor | None,
        ) -> dict[str, torch.Tensor]:
            return self.geometry(
                camera_tokens,
                batch_size=batch,
                num_frames=frames,
                height=height,
                width=width,
                include_full_geometry=include_depth,
                decoder_source=(
                    hidden_for_geometry.float()
                    if self.feature_source in {"hidden", "task_dual"}
                    and (self.pi3_decoder_layers or self.depth_only)
                    else None
                ),
                decoder_source_grid=(
                    source_grid
                    if self.pi3_decoder_layers or self.depth_only
                    else None
                ),
                decoder_valid_source_frames=(
                    valid_hidden_frames
                    if self.pi3_decoder_layers or self.depth_only
                    else None
                ),
                point_patch_tokens=point_tokens,
                s3_features_only=s3_features_only,
                depth_only=self.depth_only,
                include_camera=include_camera,
                point_input_adapter=(
                    self.point_input_residual
                    if self.depth_only
                    else None
                ),
            )

        output = run_geometry(camera_patch, point_patch)

        # Strict final geometry mode: S1 owns camera estimation and S2 owns
        # point/depth estimation.  Re-run the frozen P1 camera path with the
        # caller's native autocast state instead of reusing ``p1_patch`` above,
        # which is intentionally computed in FP32 for S2 fusion.  This mirrors
        # Pi3.forward exactly through the camera head, so camera predictions are
        # identical to standalone S1 for the same input tensor.
        if (
            getattr(self, "taskdual_exact_s1_camera", False)
            and not s3_features_only and include_camera and not self.depth_only
        ):
            if self.feature_source != "task_dual":
                raise RuntimeError(
                    "taskdual_exact_s1_camera requires feature_source=task_dual"
                )
            normalized = ((degraded_rgb - pi3.image_mean) / pi3.image_std).reshape(
                batch * frames, channels, height, width
            )
            exact_patch = pi3.encoder(normalized, is_training=True)
            if isinstance(exact_patch, dict):
                exact_patch = exact_patch["x_norm_patchtokens"]
            exact_decoder_hidden, exact_pos = pi3.decode(
                exact_patch, frames, height, width
            )
            exact_camera_hidden = pi3.camera_decoder(
                exact_decoder_hidden, xpos=exact_pos
            )
            with torch.amp.autocast(
                device_type=degraded_rgb.device.type, enabled=False
            ):
                exact_camera_poses = pi3.camera_head(
                    exact_camera_hidden.float()[:, pi3.patch_start_idx :],
                    patch_h,
                    patch_w,
                ).reshape(batch, frames, 4, 4)
                output["camera_poses"] = exact_camera_poses
                if "local_points" in output:
                    output["points"] = torch.einsum(
                        "bnij,bnhwj->bnhwi",
                        exact_camera_poses,
                        homogenize_points(output["local_points"].float()),
                    )[..., :3]
        rgb_latent = restored_latent
        reentry_gate = restored_latent.new_tensor(1.0)
        if self.feedback is not None:
            for loop_index in range(self.closed_loop_steps + 1):
                rgb_latent = self.feedback(
                    rgb_latent,
                    (
                        output["decoder_hidden"].detach()
                        if self.feedback_detach_geometry
                        else output["decoder_hidden"]
                    ),
                    batch_size=batch,
                    num_frames=frames,
                    patch_height=patch_h,
                    patch_width=patch_w,
                    patch_start_idx=int(pi3.patch_start_idx),
                )
                if loop_index >= self.closed_loop_steps:
                    break
                # Re-enter Pi3 with the updated Spark latent. Hidden decoder
                # injection remains shared with the first pass; the point
                # branch keeps its task-specific hidden tokens.
                updated_camera_patch = self.latent_residual(
                    p1_patch.float(),
                    rgb_latent.float(),
                    valid_source_frames=spark_vae_frames(frames),
                    num_frames=frames,
                    patch_height=patch_h,
                    patch_width=patch_w,
                )
                if self.confidence_reentry:
                    confidence = output.get("conf")
                    if confidence is not None:
                        # The confidence controller selects whether to re-enter;
                        # do not retain the first Pi3 graph through this scalar.
                        confidence_mean = confidence.float().sigmoid().mean().detach()
                        reentry_gate = torch.sigmoid(
                            (self.confidence_reentry_threshold - confidence_mean)
                            * self.confidence_reentry_temperature
                        ).to(dtype=updated_camera_patch.dtype)
                    else:
                        reentry_gate = updated_camera_patch.new_tensor(1.0)
                camera_patch = p1_patch.float() + reentry_gate * (
                    updated_camera_patch - p1_patch.float()
                )
                output = run_geometry(camera_patch, point_patch)
        geometry_residual_rms = (
            (output["point_decoder_hidden"] - output["decoder_hidden"]).float().square().mean().sqrt()
            if self.depth_only else (camera_patch - p1_patch.float()).square().mean().sqrt()
        )
        output["base_restored_latent"] = restored_latent
        output["restored_latent"] = rgb_latent
        output["geometry_residual_rms"] = geometry_residual_rms.detach()
        output["feedback_latent_rms"] = (
            (rgb_latent - restored_latent).float().square().mean().sqrt().detach()
        )
        output["reentry_gate"] = reentry_gate.detach()
        if return_rgb_features:
            # Expose existing first-pass tensors without another backbone call.
            output["spark_transformer_feature"] = spark_hidden.detach()
            output["spark_feature_grid"] = source_grid
            output["spark_valid_hidden_frames"] = valid_hidden_frames
        return output
