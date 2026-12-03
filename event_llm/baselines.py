from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from event_llm.data import load_event_stream, make_event_windows
from event_llm.models import (
    EventAdapter, F3FeatureExtractor, FeatureExtractor, GroundedEventAdapter, ResamplerEventAdapter,
)


DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14-336"


class VoxelFeatureExtractor:
    def __init__(self, window_ms: int, max_windows: int, pool_size: int) -> None:
        self.window_ms = window_ms
        self.max_windows = max_windows
        self.pool_size = pool_size
        self.model_name = "voxel-64-5bins-polarity-v1"

    def extract(self, event_file: Path) -> tuple[torch.Tensor, torch.Tensor]:
        windows = make_event_windows(
            load_event_stream(event_file), self.window_ms, self.max_windows
        )
        voxels = np.zeros((self.max_windows, 64, 64, 10), dtype=np.float32)
        mask = torch.tensor([window.has_events for window in windows], dtype=torch.bool)
        for i, window in enumerate(windows):
            if not window.has_events:
                continue
            points = window.points
            x = np.minimum((points[:, 0] * 64).astype(np.int64), 63)
            y = np.minimum((points[:, 1] * 64).astype(np.int64), 63)
            bins = np.minimum((points[:, 2] * 5).astype(np.int64), 4)
            channels = bins * 2 + points[:, 3].astype(np.int64)
            np.add.at(voxels[i], (y, x, channels), 1)
        return torch.from_numpy(np.log1p(voxels)), mask


class VoxelAdapter(nn.Module):
    def __init__(self, **adapter_config: int) -> None:
        super().__init__()
        self.pool_size = adapter_config["pool_size"]
        self.encoder = nn.Sequential(
            nn.Conv2d(10, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(self.pool_size),
        )
        self.adapter = EventAdapter(**{**adapter_config, "feature_dim": 64})

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        batch, windows, height, width, channels = features.shape
        image = features.reshape(batch * windows, height, width, channels).permute(0, 3, 1, 2)
        encoded = self.encoder(image.float()).permute(0, 2, 3, 1)
        return encoded.reshape(batch, windows, self.pool_size, self.pool_size, 64)

    def forward(
        self, features: torch.Tensor, window_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.shape[-1] == 10:
            features = self.encode(features)
        return self.adapter(features, window_mask)


class CLIPFeatureExtractor:
    def __init__(
        self, device: torch.device, model_name: str, window_ms: int,
        max_windows: int, pool_size: int,
    ) -> None:
        from transformers import CLIPImageProcessor, CLIPVisionModel

        self.device = device
        self.model_name = model_name
        self.window_ms = window_ms
        self.max_windows = max_windows
        self.pool_size = pool_size
        self.dtype = (
            torch.bfloat16
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        self.model = CLIPVisionModel.from_pretrained(model_name, dtype=self.dtype).to(device)
        self.model.requires_grad_(False).eval()

    def extract(self, event_file: Path) -> tuple[torch.Tensor, torch.Tensor]:
        events = load_event_stream(event_file)
        if (float(events["t"].max()) - float(events["t"].min())) >= 100_000:
            raise ValueError(f"EventGPT supports streams shorter than 100 ms: {event_file}")
        count = len(events["t"])
        images = []
        valid = []
        for i in range(self.max_windows):
            start = i * (count // self.max_windows)
            end = (i + 1) * (count // self.max_windows) if i < self.max_windows - 1 else count
            if start == end:
                valid.append(False)
                continue
            x = events["x"][start:end].astype(np.int64)
            y = events["y"][start:end].astype(np.int64)
            p = events["p"][start:end]
            width, height = int(x.max()) + 1, int(y.max()) + 1
            image = np.full((height, width, 3), 255, dtype=np.uint8)
            indices = y * width + x
            _, reverse_indices = np.unique(indices[::-1], return_index=True)
            last = len(indices) - 1 - reverse_indices
            image[y[last], x[last]] = np.where(
                p[last, None] == 0,
                np.array([0, 0, 255], dtype=np.uint8),
                np.array([255, 0, 0], dtype=np.uint8),
            )
            images.append(image)
            valid.append(True)
        inputs = self.processor(images=images, return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            output = self.model(pixel_values=inputs.to(self.device, dtype=self.dtype))
            encoded = output.last_hidden_state.cpu().to(torch.float16)
        features = torch.zeros(
            self.max_windows, encoded.shape[1], encoded.shape[2], dtype=torch.float16
        )
        mask = torch.tensor(valid, dtype=torch.bool)
        features[mask] = encoded
        return features, mask


class CLIPAdapter(nn.Module):
    def __init__(self, feature_dim: int, lm_hidden_size: int, adapter_hidden_size: int) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, adapter_hidden_size),
            nn.GELU(),
            nn.Linear(adapter_hidden_size, lm_hidden_size),
            nn.Linear(lm_hidden_size, lm_hidden_size),
        )

    def forward(
        self, features: torch.Tensor, window_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 4 or window_mask.shape != features.shape[:2]:
            raise ValueError("CLIP features must be (batch, windows, patches, channels)")
        projected = self.projector(features.float())
        temporal = projected.mean(dim=2)
        weights = window_mask[:, :, None, None].to(projected.dtype)
        spatial = (projected * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        token_mask = torch.cat(
            (window_mask.bool(), window_mask.any(dim=1, keepdim=True).expand(-1, spatial.shape[1])),
            dim=1,
        )
        return torch.cat((temporal, spatial), dim=1), token_mask


def build_extractor(config: dict[str, Any], device: torch.device) -> FeatureExtractor:
    backend = config.get("backend", "f3")
    window_ms = config["window_ms"]
    max_windows = config["max_windows"]
    pool_size = config["pool_size"]
    if backend == "f3":
        return F3FeatureExtractor(
            device, config["f3_model"], window_ms, max_windows, pool_size,
            preserve_aspect_ratio=config.get("f3_preserve_aspect_ratio", False),
            polarity_features=config.get("f3_polarity_features", False),
            reverse_time=config.get("f3_reverse_time", False),
            center_sensor=config.get("f3_center_sensor", False),
            sensor_size=tuple(config["f3_sensor_size"]) if config.get("f3_sensor_size") is not None else None,
            crop_sensor=config.get("f3_crop_sensor", False),
            pool_mode=config.get("f3_pool_mode", "avg"),
            raw_features=config.get("f3_raw_features", False),
            compile_model=config.get("f3_compile", False),
            gradient_checkpointing=config.get("gradient_checkpointing", False),
        )
    if backend == "voxel":
        return VoxelFeatureExtractor(window_ms, max_windows, pool_size)
    if backend == "clip":
        return CLIPFeatureExtractor(
            device, config["clip_model"], window_ms, max_windows, pool_size
        )
    raise ValueError(f"Unknown event encoder: {backend!r}")


def load_finetuned_f3(
    extractor: FeatureExtractor, config: dict[str, Any], checkpoint: Path
) -> None:
    if not (config.get("f3_finetuned", False) or config.get("f3_adapted", False)):
        return
    if not isinstance(extractor, F3FeatureExtractor):
        raise ValueError("A fine-tuned F3 checkpoint requires the F3 backend")
    state_file = checkpoint / "f3.pt"
    identity = hashlib.sha256(state_file.read_bytes()).hexdigest()
    expected = config.get("f3_checkpoint_sha256")
    if expected and identity != expected:
        raise ValueError("F3 checkpoint SHA-256 does not match configuration")
    if config.get("f3_adapted", False) and not expected:
        raise ValueError("Adapted F3 checkpoint is missing its SHA-256 identity")
    state = torch.load(state_file, map_location=extractor.device, weights_only=True)
    extractor.model.load_state_dict(state, strict=True)
    extractor.checkpoint_identity = identity


def build_adapter(config: dict[str, Any]) -> nn.Module:
    backend = config.get("backend", "f3")
    keys = (
        "feature_dim", "lm_hidden_size", "max_windows", "pool_size",
        "adapter_hidden_size", "attention_heads", "transformer_layers",
    )
    adapter_config = {key: config[key] for key in keys}
    if backend == "f3":
        variant = config.get("adapter_variant", "standard")
        if variant == "standard":
            return EventAdapter(**adapter_config)
        if variant == "grounded":
            return GroundedEventAdapter(
                **adapter_config, num_event_classes=len(config.get("event_class_names", [])),
                polarity_channels=2 if config.get("f3_polarity_features", False) else 0,
            )
        if variant == "resampler":
            return ResamplerEventAdapter(
                **adapter_config, num_queries=config.get("resampler_queries", 128),
                num_event_classes=len(config.get("event_class_names", [])),
                architecture=config.get("resampler_architecture", "legacy"),
                classifier_input=config.get("resampler_classifier_input", "projected"),
                cls_token=config.get("resampler_cls_token", False),
                cls_to_lm=config.get("resampler_cls_to_lm", False),
                input_size=tuple(config["f3_input_size"]) if config.get("f3_input_size") else None,
                gradient_checkpointing=config.get("gradient_checkpointing", False),
            )
        raise ValueError(f"Unknown F3 adapter variant: {variant!r}")
    if backend == "voxel":
        return VoxelAdapter(**adapter_config)
    if backend == "clip":
        return CLIPAdapter(
            config["feature_dim"], config["lm_hidden_size"], config["adapter_hidden_size"]
        )
    raise ValueError(f"Unknown event encoder: {backend!r}")
