from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from event_llm.data import (
    DEFAULT_F3_SENSOR_SIZE, Example, event_sensor_size, f3_sensor_geometry,
    load_event_stream, make_event_windows, resolve_event_path,
)


LEGACY_F3_MODEL = "1280x720x20_patchff_ds1_small"
DEFAULT_F3_MODEL = "640x480x20_patchff_ds1_small"
VGA_F3_CHECKPOINT = "https://richeek-penn.s3.amazonaws.com/prolev/ff/patchff_fulldsec_small_20ms.pth"
DEFAULT_LM_MODEL = "nvidia/Nemotron-Labs-Diffusion-3B"
PreparedWindows = list[tuple[int, np.ndarray, tuple[float, float, float, float] | None]]
FeatureTensor = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


def _diffusion_padding_sdpa(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    diffusion_padding_mask: torch.Tensor,
    diffusion_attention_mask: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    # NVIDIA drops attention_mask in diffusion mode but forwards extra kwargs.
    return sdpa_attention_forward(
        module, query, key, value,
        diffusion_padding_mask[:, None, None, :] if diffusion_attention_mask is None
        else diffusion_attention_mask,
        **kwargs,
    )


def stack_feature_tensors(values: list[FeatureTensor]) -> FeatureTensor:
    if isinstance(values[0], tuple):
        first, second = [], []
        for value in values:
            if not isinstance(value, tuple) or len(value) != 2:
                raise ValueError("Inconsistent feature structures in batch")
            first.append(value[0])
            second.append(value[1])
        return torch.stack(first), torch.stack(second)
    if not all(isinstance(value, torch.Tensor) for value in values):
        raise ValueError("Inconsistent feature structures in batch")
    return torch.stack(values)


def move_feature_tensor(value: FeatureTensor, device: torch.device, *, floating: bool = False,
                        batch: bool = False) -> FeatureTensor:
    def move(tensor: torch.Tensor) -> torch.Tensor:
        if batch:
            tensor = tensor.unsqueeze(0)
        return tensor.to(device, dtype=torch.float32 if floating else None)

    return (move(value[0]), move(value[1])) if isinstance(value, tuple) else move(value)


class FeatureExtractor(Protocol):
    model_name: str
    window_ms: int
    max_windows: int
    pool_size: int

    def extract(self, event_file: Path) -> tuple[FeatureTensor, FeatureTensor]: ...


def f3_batched_spatial_features(
    model: nn.Module, points: torch.Tensor, counts: torch.Tensor,
) -> torch.Tensor:
    if (not model.variable_mode or model.use_upsampling or model.run_downsampled is not None
            or getattr(model, "hashed_feats", None) is not None):
        raise ValueError("F3 window batching requires the published variable, non-upsampling architecture")
    encoded = model.multi_hash_encoder(points.unsqueeze(0))[0]
    x = (points[:, 0] * model.w).round().long().clamp(0, model.w - 1)
    y = (points[:, 1] * model.h).round().long().clamp(0, model.h - 1)
    batch = torch.repeat_interleave(
        torch.arange(counts.numel(), device=points.device), counts, output_size=len(points),
    )
    field = encoded.new_zeros(counts.numel(), model.w, model.h, encoded.shape[-1])
    field.index_put_((batch, x, y), encoded, accumulate=True)
    spatial = field.permute(0, 3, 1, 2)
    for downsample, stage in zip(model.downsample_layers, model.stages, strict=True):
        spatial = stage(downsample(spatial))
    return spatial


class F3FeatureExtractor:
    def __init__(
        self,
        device: torch.device,
        model_name: str = DEFAULT_F3_MODEL,
        window_ms: int = 20,
        max_windows: int = 5,
        pool_size: int = 24,
        preserve_aspect_ratio: bool | None = None,
        polarity_features: bool = False,
        reverse_time: bool = True,
        center_sensor: bool = False,
        sensor_size: tuple[int, int] | None = DEFAULT_F3_SENSOR_SIZE,
        crop_sensor: bool = True,
        pool_mode: str = "avgmax",
        raw_features: bool = True,
        compile_model: bool = True,
        gradient_checkpointing: bool = False,
    ) -> None:
        self.device = device
        self.model_name = model_name
        self.window_ms = window_ms
        self.max_windows = max_windows
        self.pool_size = pool_size
        self.preserve_aspect_ratio = (
            not center_sensor and model_name != DEFAULT_F3_MODEL
            if preserve_aspect_ratio is None else preserve_aspect_ratio
        )
        self.polarity_features = polarity_features
        self.reverse_time = reverse_time
        self.center_sensor = center_sensor
        self.sensor_size = sensor_size
        self.crop_sensor = crop_sensor
        self.pool_mode = pool_mode
        self.raw_features = raw_features
        self.keep_features_on_device = True
        self.checkpoint_identity = ""
        self.gradient_checkpointing = gradient_checkpointing
        self.compile_enabled = compile_model and device.type == "cuda"
        if center_sensor and self.preserve_aspect_ratio:
            raise ValueError("Sensor centering and aspect-ratio scaling are mutually exclusive")
        if pool_mode not in ("avg", "avgmax") and not (raw_features and pool_mode == "none"):
            raise ValueError("F3 pool mode must be avg or avgmax")
        if raw_features and (model_name != DEFAULT_F3_MODEL or polarity_features
                             or sensor_size != (640, 480) or self.preserve_aspect_ratio):
            raise ValueError("Raw F3 features require native 640x480 VGA input without polarity maps or resizing")
        self.trainable = False
        # F3 creates unregistered tensors on the current CUDA device at initialization.
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            model = torch.hub.load(
                "grasp-lyrl/fast-feature-fields",
                "f3",
                name=model_name,
                pretrained=model_name != DEFAULT_F3_MODEL,
                compile=True,
                return_feat=True,
                return_logits=False,
                single_batch_mode=True,
            )
            if model_name == DEFAULT_F3_MODEL:
                weights = torch.hub.load_state_dict_from_url(
                    VGA_F3_CHECKPOINT, map_location="cpu", weights_only=True,
                )
                model.load_state_dict(weights["model"], strict=True)
        # The published checkpoint has torch.compile's _orig_mod prefix.
        self.model = model._orig_mod.to(device)
        self.model.multi_hash_encoder.resolutions = (
            self.model.multi_hash_encoder.resolutions.to(device)
        )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        # Keep the canonical module for optimizer access and unprefixed checkpoints.
        self._forward_model = torch.compile(self.model) if self.compile_enabled else self.model
        self._batch_forward = (
            torch.compile(f3_batched_spatial_features) if self.compile_enabled else None
        )

    def enable_training(self) -> None:
        self.trainable = True
        self.model.requires_grad_(True)
        # The future-event prediction head is not used when returning features.
        self.model.pred.requires_grad_(False)
        if hasattr(self.model, "decoder"):
            self.model.decoder.requires_grad_(False)

    def _window_features(
        self, points: torch.Tensor, event_counts: torch.Tensor,
        region: tuple[float, float, float, float] | None,
    ) -> tuple[torch.Tensor, tuple[float, float, float, float]]:
        features = getattr(self, "_forward_model", self.model)(points, event_counts)
        if isinstance(features, (tuple, list)):
            features = features[-1]
        if not isinstance(features, torch.Tensor) or features.ndim != 4:
            raise RuntimeError(
                "F3 must return a rank-4 feature tensor when return_feat=True; "
                f"received {type(features).__name__}"
            )
        if getattr(self, "raw_features", False):
            if tuple(features.shape[1:3]) != (640, 480):
                raise ValueError("Raw F3 features must have spatial dimensions 640x480")
            return features[0], (0.0, 0.0, 1.0, 1.0)
        return self._pool_field(features, region)

    def _pool_field(
        self, features: torch.Tensor, region: tuple[float, float, float, float] | None,
    ) -> tuple[torch.Tensor, tuple[float, float, float, float]]:
        size_x, size_y = features.shape[1:3]
        left, top, right, bottom = 0, 0, size_x, size_y
        if region is not None:
            left = max(0, math.floor(region[0] * size_x))
            top = max(0, math.floor(region[1] * size_y))
            right = min(size_x, math.ceil(region[2] * size_x))
            bottom = min(size_y, math.ceil(region[3] * size_y))
            if left >= right or top >= bottom:
                raise ValueError("F3 sensor region does not overlap the feature field")
        spatial = features[:, left:right, top:bottom].permute(0, 3, 1, 2).float()
        pooled = F.adaptive_avg_pool2d(spatial, (self.pool_size, self.pool_size))
        if getattr(self, "pool_mode", "avg") == "avgmax":
            pooled = torch.cat(
                (pooled, F.adaptive_max_pool2d(spatial, (self.pool_size, self.pool_size))), dim=1,
            )
        return pooled[0].permute(1, 2, 0), (left / size_x, top / size_y, right / size_x, bottom / size_y)

    def _prepare_windows(
        self, event_file: Path,
    ) -> PreparedWindows:
        event_data = load_event_stream(event_file)
        sensor_size = getattr(self, "sensor_size", None)
        width, height = event_sensor_size(event_data, sensor_size)
        if (getattr(self, "model_name", None) == DEFAULT_F3_MODEL
                and not self.preserve_aspect_ratio and not self.center_sensor
                and (width, height) != (self.model.w, self.model.h)):
            raise ValueError("Native VGA F3 input requires a 640x480 sensor")
        windows = make_event_windows(
            event_data,
            window_ms=self.window_ms,
            max_windows=self.max_windows,
            f3_reverse_time=self.reverse_time,
            sensor_size=sensor_size,
        )
        prepared = []
        for index, window in enumerate(windows):
            if not window.has_events:
                continue
            centered = getattr(self, "center_sensor", False)
            points_array = window.points.copy() if self.preserve_aspect_ratio or centered else window.points
            region = (0.0, 0.0, 1.0, 1.0)
            if centered:
                width, height, x, y = f3_sensor_geometry(
                    event_data, self.model.w, self.model.h, sensor_size,
                )
                points_array[:, 0] = (points_array[:, 0] * width + x) / self.model.w
                points_array[:, 1] = (points_array[:, 1] * height + y) / self.model.h
                region = (x / self.model.w, y / self.model.h,
                          (x + width) / self.model.w, (y + height) / self.model.h)
            if self.preserve_aspect_ratio:
                ratio = (width / height) / (self.model.w / self.model.h)
                axis, scale = (0, ratio) if ratio <= 1 else (1, 1 / ratio)
                points_array[:, axis] = points_array[:, axis] * scale + (1 - scale) / 2
                if axis == 0:
                    region = ((1 - scale) / 2, 0.0, (1 + scale) / 2, 1.0)
                else:
                    region = (0.0, (1 - scale) / 2, 1.0, (1 + scale) / 2)
            prepared.append((index, points_array, region if getattr(self, "crop_sensor", False) else None))
        if not prepared:
            raise RuntimeError(f"No non-empty event windows found in {event_file}")
        return prepared

    def _add_polarity(
        self, pooled: torch.Tensor, points_array: np.ndarray,
        bounds: tuple[float, float, float, float],
    ) -> torch.Tensor:
        if not self.polarity_features:
            return pooled
        x = np.clip(
            ((points_array[:, 0] - bounds[0]) / (bounds[2] - bounds[0]) * self.pool_size).astype(np.int64),
            0, self.pool_size - 1,
        )
        y = np.clip(
            ((points_array[:, 1] - bounds[1]) / (bounds[3] - bounds[1]) * self.pool_size).astype(np.int64),
            0, self.pool_size - 1,
        )
        polarity = points_array[:, 3].astype(np.int64)
        indices = (x * self.pool_size + y) * 2 + polarity
        counts = np.bincount(indices, minlength=self.pool_size * self.pool_size * 2)
        counts = counts.reshape(self.pool_size, self.pool_size, 2)
        counts = np.log1p(counts) / np.log1p(len(points_array))
        polarity_grid = torch.from_numpy(counts).to(device=pooled.device, dtype=pooled.dtype)
        return torch.cat((pooled, polarity_grid), dim=-1)

    def extract(self, event_file: Path) -> tuple[torch.Tensor, torch.Tensor]:
        return self.extract_prepared(self._prepare_windows(event_file))

    def extract_prepared(self, windows: PreparedWindows) -> tuple[torch.Tensor, torch.Tensor]:
        feature_rows: list[torch.Tensor | None] = [None] * self.max_windows
        feature_dim: int | None = None

        trainable = getattr(self, "trainable", False)
        keep_device = trainable or getattr(self, "keep_features_on_device", True)
        with nullcontext() if trainable else torch.inference_mode():
            for index, points_array, region in windows:
                points = torch.from_numpy(points_array).to(self.device)
                event_counts = torch.tensor(
                    [points.shape[0]],
                    dtype=torch.long,
                    device=self.device,
                )
                if trainable and torch.is_grad_enabled() and getattr(self, "gradient_checkpointing", False):
                    field, bounds = checkpoint(
                        self._window_features, points, event_counts, region,
                        use_reentrant=False,
                    )
                else:
                    field, bounds = self._window_features(points, event_counts, region)
                field = self._add_polarity(field, points_array, bounds)
                feature_dim = field.shape[-1]
                feature_rows[index] = field.to(torch.float16) if keep_device else field.cpu().to(torch.float16)

        if feature_dim is None:
            raise RuntimeError("No non-empty prepared event windows")
        valid_row = next(row for row in feature_rows if row is not None)
        if any(row is not None and row.shape[-1] != feature_dim for row in feature_rows):
            raise RuntimeError("F3 returned inconsistent feature dimensions")
        features = torch.stack([
            row if row is not None else torch.zeros_like(valid_row) for row in feature_rows
        ])
        window_mask = torch.tensor(
            [row is not None for row in feature_rows], dtype=torch.bool, device=features.device
        )
        return features, window_mask

    def _window_features_batch(
        self, points: torch.Tensor, counts: torch.Tensor,
        regions: list[tuple[float, float, float, float] | None],
    ) -> tuple[torch.Tensor, list[tuple[float, float, float, float]]]:
        if counts.numel() == 1:
            field, bounds = self._window_features(points, counts, regions[0])
            return field.unsqueeze(0), [bounds]
        forward = getattr(self, "_batch_forward", None)
        if forward is not None:
            # Hub loads hubconf without registering it; Dynamo needs an importable
            # module when tracing its encoder from our batched entry point.
            module_name = type(self.model).__module__
            source = self.model.forward.__globals__["__file__"]
            if module_name not in sys.modules:
                spec = importlib.util.spec_from_file_location(module_name, source)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Cannot import F3 module from {source}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                try:
                    spec.loader.exec_module(module)
                except Exception:
                    del sys.modules[module_name]
                    raise
            elif getattr(sys.modules[module_name], "__file__", None) != source:
                raise ImportError(f"F3 module name {module_name!r} is already used by another source")
        fields = (
            forward(self.model, points, counts) if forward is not None
            else f3_batched_spatial_features(self.model, points, counts)
        ).permute(0, 2, 3, 1)
        if getattr(self, "raw_features", False):
            if tuple(fields.shape[1:3]) != (640, 480):
                raise ValueError("Raw F3 features must have spatial dimensions 640x480")
            return fields, [(0.0, 0.0, 1.0, 1.0)] * len(regions)
        outputs = [self._pool_field(fields[i:i + 1], region) for i, region in enumerate(regions)]
        return torch.stack([item[0] for item in outputs]), [item[1] for item in outputs]

    def extract_batch(
        self, event_files: list[Path], window_batch_size: int,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if window_batch_size <= 0:
            raise ValueError("F3 window batch size must be positive")
        prepared = [self._prepare_windows(path) for path in event_files]
        return self.extract_prepared_batch(prepared, window_batch_size)

    def extract_prepared_batch(
        self, prepared: list[PreparedWindows], window_batch_size: int,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if window_batch_size <= 0:
            raise ValueError("F3 window batch size must be positive")
        windows = [
            (example, index, points, region)
            for example, sample in enumerate(prepared)
            for index, points, region in sample
        ]
        rows: list[list[torch.Tensor | None]] = [
            [None] * self.max_windows for _ in prepared
        ]
        trainable = getattr(self, "trainable", False)
        keep_device = trainable or getattr(self, "keep_features_on_device", True)
        with nullcontext() if trainable else torch.inference_mode():
            for start in range(0, len(windows), window_batch_size):
                group = windows[start:start + window_batch_size]
                points = torch.from_numpy(np.concatenate([item[2] for item in group])).to(self.device)
                counts = torch.tensor([len(item[2]) for item in group], dtype=torch.long, device=self.device)
                regions = [item[3] for item in group]
                if trainable and torch.is_grad_enabled() and getattr(self, "gradient_checkpointing", False):
                    fields, bounds = checkpoint(self._window_features_batch, points, counts, regions, use_reentrant=False)
                else:
                    fields, bounds = self._window_features_batch(points, counts, regions)
                for i, (example, index, points_array, _) in enumerate(group):
                    result = self._add_polarity(fields[i], points_array, bounds[i])
                    rows[example][index] = (
                        result.to(torch.float16) if keep_device else result.cpu().to(torch.float16)
                    )
        results = []
        for sample in rows:
            valid = next(row for row in sample if row is not None)
            features = torch.stack([row if row is not None else torch.zeros_like(valid) for row in sample])
            mask = torch.tensor([row is not None for row in sample], dtype=torch.bool, device=features.device)
            results.append((features, mask))
        return results


def _supports_prepared_windows(extractor: object) -> bool:
    return isinstance(extractor, F3FeatureExtractor) or getattr(extractor, "supports_prefetch", False)


class FeatureCache:
    def __init__(
        self,
        extractor: FeatureExtractor,
        data_root: Path,
        cache_dir: Path,
        enabled: bool = True,
    ) -> None:
        self.extractor = extractor
        self.data_root = data_root
        self.cache_dir = cache_dir
        self.enabled = enabled
        self.window_batch_size = 1
        self._pending: deque[tuple[Path, Future[PreparedWindows]]] | None = None
        self._submit_next: Callable[[], None] | None = None
        if enabled and getattr(extractor, "trainable", False):
            raise ValueError("Feature caching cannot be used while F3 is trainable")

    @contextmanager
    def prefetch(self, examples: Iterable[Example], workers: int = 2) -> Iterator[None]:
        if workers < 0:
            raise ValueError("Data workers must be non-negative")
        if workers == 0 or self.enabled or not _supports_prepared_windows(self.extractor):
            yield
            return
        if self._pending is not None:
            raise RuntimeError("Feature prefetch is already active")
        iterator = iter(examples)
        extractor = self.extractor
        pending: deque[tuple[Path, Future[PreparedWindows]]] = deque()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="event-loader") as executor:
            def submit_next() -> None:
                example = next(iterator, None)
                if example is not None:
                    path = resolve_event_path(self.data_root, example.event_data)
                    pending.append((path, executor.submit(extractor._prepare_windows, path)))

            self._pending = pending
            self._submit_next = submit_next
            try:
                for _ in range(2 * workers):
                    submit_next()
                yield
            finally:
                for _, future in pending:
                    future.cancel()
                self._pending = None
                self._submit_next = None

    def _prepared(self, path: Path) -> PreparedWindows:
        if not _supports_prepared_windows(self.extractor):
            raise TypeError("Prepared windows require F3 or raw event voxels")
        if self._pending is None:
            return self.extractor._prepare_windows(path)
        if not self._pending:
            raise RuntimeError("Prefetch input exhausted before feature requests")
        expected, future = self._pending.popleft()
        if expected != path:
            raise RuntimeError(f"Prefetch order mismatch: expected {expected}, requested {path}")
        windows = future.result()
        assert self._submit_next is not None
        self._submit_next()
        return windows

    def _cache_path(self, example: Example, event_file: Path) -> Path:
        stat = event_file.stat()
        identity = [
            "single-window-clamped-v1",
            example.event_data,
            self.extractor.model_name,
            str(self.extractor.window_ms),
            str(self.extractor.max_windows),
            str(getattr(self.extractor, "cache_pool_size", self.extractor.pool_size)),
            str(stat.st_size),
            str(stat.st_mtime_ns),
        ]
        if getattr(self.extractor, "raw_features", False):
            identity.append("f3-native-raw-features-v1")
        if getattr(self.extractor, "preserve_aspect_ratio", False):
            identity.append("preserve-aspect-ratio-v1")
        if getattr(self.extractor, "polarity_features", False):
            identity.append("polarity-counts-v1")
        if getattr(self.extractor, "reverse_time", False):
            identity.append("f3-reverse-time-1ms-v1")
        if getattr(self.extractor, "center_sensor", False):
            identity.append("f3-center-sensor-v1")
        sensor_size = getattr(self.extractor, "sensor_size", None)
        if sensor_size is not None:
            identity.append(f"f3-sensor-size-{sensor_size[0]}x{sensor_size[1]}-v1")
        if getattr(self.extractor, "crop_sensor", False):
            identity.append("f3-crop-sensor-v1")
        if getattr(self.extractor, "pool_mode", "avg") == "avgmax":
            identity.append("f3-pool-avgmax-v1")
        checkpoint_identity = getattr(self.extractor, "checkpoint_identity", "")
        if checkpoint_identity:
            identity.append(checkpoint_identity)
        cache_identity = "|".join(identity)
        digest = hashlib.sha256(cache_identity.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.pt"

    def get(self, example: Example) -> tuple[FeatureTensor, FeatureTensor]:
        event_file = resolve_event_path(self.data_root, example.event_data)
        if not event_file.is_file():
            raise FileNotFoundError(f"Event data is missing: {event_file}")
        cache_file = self._cache_path(example, event_file) if self.enabled else None
        if cache_file is not None and cache_file.is_file():
            payload = torch.load(
                cache_file, map_location=getattr(self.extractor, "device", "cpu"), weights_only=True,
            )
            return payload["features"], payload["window_mask"]

        if self._pending is not None and _supports_prepared_windows(self.extractor):
            features, window_mask = self.extractor.extract_prepared(self._prepared(event_file))
        else:
            features, window_mask = self.extractor.extract(event_file)
        if cache_file is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            temporary_file = cache_file.with_suffix(f".{os.getpid()}.tmp")
            torch.save(
                {
                    "features": move_feature_tensor(features, torch.device("cpu")),
                    "window_mask": move_feature_tensor(window_mask, torch.device("cpu")),
                },
                temporary_file,
            )
            os.replace(temporary_file, cache_file)
        return features, window_mask

    def get_many(self, examples: list[Example]) -> list[tuple[FeatureTensor, FeatureTensor]]:
        if self.window_batch_size == 1 or not isinstance(self.extractor, F3FeatureExtractor):
            return [self.get(example) for example in examples]
        if self.enabled or not self.extractor.trainable:
            raise ValueError("F3 window batching requires uncached, trainable F3")
        event_files = [resolve_event_path(self.data_root, example.event_data) for example in examples]
        for event_file in event_files:
            if not event_file.is_file():
                raise FileNotFoundError(f"Event data is missing: {event_file}")
        prepared = [self._prepared(path) for path in event_files]
        return self.extractor.extract_prepared_batch(prepared, self.window_batch_size)


class EventAdapter(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        lm_hidden_size: int,
        max_windows: int = 5,
        pool_size: int = 8,
        adapter_hidden_size: int = 512,
        attention_heads: int = 8,
        transformer_layers: int = 2,
    ) -> None:
        super().__init__()
        token_count = max_windows * pool_size * pool_size
        if adapter_hidden_size % attention_heads:
            raise ValueError("adapter_hidden_size must be divisible by attention_heads")
        self.max_windows = max_windows
        self.pool_size = pool_size
        self.input_projection = nn.Linear(feature_dim, adapter_hidden_size)
        self.window_embedding = nn.Embedding(max_windows, adapter_hidden_size)
        self.spatial_embedding = nn.Parameter(
            torch.zeros(1, pool_size * pool_size, adapter_hidden_size)
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, token_count, adapter_hidden_size))
        layer = nn.TransformerEncoderLayer(
            d_model=adapter_hidden_size,
            nhead=attention_heads,
            dim_feedforward=adapter_hidden_size * 2,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.temporal_aggregator = nn.TransformerEncoder(
            layer,
            num_layers=transformer_layers,
            enable_nested_tensor=False,
        )
        self.output_projection = nn.Linear(adapter_hidden_size, lm_hidden_size)
        nn.init.trunc_normal_(self.spatial_embedding, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(
        self,
        features: torch.Tensor,
        window_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 5:
            raise ValueError("features must have shape (batch, windows, grid, grid, channels)")
        batch, windows, height, width, channels = features.shape
        if (windows, height, width) != (
            self.max_windows,
            self.pool_size,
            self.pool_size,
        ):
            raise ValueError("feature tensor dimensions do not match this adapter")
        if window_mask.shape != (batch, self.max_windows):
            raise ValueError("window_mask must have shape (batch, max_windows)")

        tokens_per_window = self.pool_size * self.pool_size
        tokens = features.reshape(batch, -1, channels).float()
        tokens = self.input_projection(tokens)
        window_ids = torch.arange(self.max_windows, device=features.device)
        window_ids = window_ids.repeat_interleave(tokens_per_window)
        tokens = tokens + self.window_embedding(window_ids).unsqueeze(0)
        tokens = tokens + self.spatial_embedding.repeat(1, self.max_windows, 1)
        tokens = tokens + self.position_embedding

        token_mask = window_mask.bool().repeat_interleave(tokens_per_window, dim=1)
        tokens = self.temporal_aggregator(
            tokens,
            src_key_padding_mask=~token_mask,
        )
        projected = self.output_projection(tokens)
        projected = projected.masked_fill(~token_mask.unsqueeze(-1), 0)
        return projected, token_mask


def _classify_event_embeddings(
    classifier: nn.Linear | None,
    embeddings: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if classifier is None:
        raise ValueError("This adapter has no event classifier")
    weights = mask.unsqueeze(-1).to(embeddings.dtype)
    pooled = (embeddings * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
    return classifier(pooled)


class ResamplerEventAdapter(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        lm_hidden_size: int,
        max_windows: int = 5,
        pool_size: int = 24,
        adapter_hidden_size: int = 512,
        attention_heads: int = 8,
        transformer_layers: int = 2,
        num_queries: int = 128,
        num_event_classes: int = 0,
        architecture: str = "conv_mlp",
        classifier_input: str = "latent",
        cls_token: bool = False,
        cls_to_lm: bool = False,
        input_size: tuple[int, int] | None = None,
        gradient_checkpointing: bool = False,
        clip_feature_dim: int = 0,
        clip_num_patches: int = 49,
    ) -> None:
        super().__init__()
        if num_queries <= 0 or transformer_layers <= 0:
            raise ValueError("num_queries and transformer_layers must be positive")
        if num_event_classes < 0:
            raise ValueError("num_event_classes must be non-negative")
        if attention_heads <= 0 or adapter_hidden_size % attention_heads:
            raise ValueError("adapter_hidden_size must be divisible by positive attention_heads")
        if architecture not in ("legacy", "conv_mlp", "spatial_downsample"):
            raise ValueError(f"Unknown resampler architecture: {architecture!r}")
        if classifier_input not in ("latent", "projected"):
            raise ValueError(f"Unknown resampler classifier input: {classifier_input!r}")
        if cls_to_lm and not cls_token:
            raise ValueError("cls_to_lm requires cls_token")
        self.max_windows = max_windows
        self.pool_size = pool_size
        self.num_queries = num_queries
        self.architecture = architecture
        self.classifier_input = classifier_input
        self.cls_token = cls_token
        self.cls_to_lm = cls_to_lm
        self.gradient_checkpointing = gradient_checkpointing
        self.has_f3 = feature_dim > 0
        if not self.has_f3 and not clip_feature_dim:
            raise ValueError("Resampler requires F3 or CLIP features")
        if clip_feature_dim and clip_num_patches <= 0:
            raise ValueError("CLIP patch count must be positive")
        self.clip_num_patches = clip_num_patches
        self.clip_projection = (
            nn.Linear(clip_feature_dim, adapter_hidden_size) if clip_feature_dim else None
        )
        self.clip_norm = nn.LayerNorm(adapter_hidden_size) if clip_feature_dim else None
        self.clip_spatial_embedding = (
            nn.Parameter(torch.empty(1, clip_num_patches, adapter_hidden_size))
            if clip_feature_dim else None
        )
        self.clip_window_embedding = nn.Embedding(max_windows, adapter_hidden_size) if clip_feature_dim else None
        self.clip_type_embedding = nn.Parameter(torch.zeros(1, 1, adapter_hidden_size)) if clip_feature_dim else None
        if architecture == "spatial_downsample":
            if self.has_f3 and input_size != (640, 480):
                raise ValueError("Spatial downsampling requires 640x480 F3 or event-voxel features")
            self.input_size = input_size
            self.grid_size = (20, 15)
        else:
            self.input_size = (pool_size, pool_size)
            self.grid_size = (pool_size, pool_size)
        if self.has_f3 and architecture == "legacy":
            self.input_projection = nn.Sequential(
                nn.Linear(feature_dim, adapter_hidden_size),
                nn.LayerNorm(adapter_hidden_size),
            )
        elif self.has_f3:
            self.spatial_encoder = nn.Sequential(
                nn.Conv2d(feature_dim, 128, 4, stride=4) if architecture == "spatial_downsample"
                else nn.Conv2d(feature_dim, 128, 3, padding=1),
                nn.GroupNorm(8, 128),
                nn.GELU(),
                nn.Conv2d(128, 256, 4, stride=4) if architecture == "spatial_downsample"
                else nn.Conv2d(128, 256, 3, padding=1),
                nn.GroupNorm(8, 256),
                nn.GELU(),
                nn.Conv2d(256, adapter_hidden_size, 3, stride=2 if architecture == "spatial_downsample" else 1, padding=1),
            )
        self.spatial_embedding = nn.Parameter(
            torch.empty(1, self.grid_size[0] * self.grid_size[1], adapter_hidden_size)
        ) if self.has_f3 else None
        self.window_embedding = nn.Embedding(max_windows, adapter_hidden_size) if self.has_f3 else None
        self.f3_norm = nn.LayerNorm(adapter_hidden_size) if self.has_f3 else None
        self.f3_type_embedding = nn.Parameter(torch.zeros(1, 1, adapter_hidden_size)) if self.has_f3 else None
        self.queries = nn.Parameter(torch.empty(1, num_queries, adapter_hidden_size))
        self.cls_query = (
            nn.Parameter(torch.empty(1, 1, adapter_hidden_size)) if cls_token else None
        )
        if self.spatial_embedding is not None:
            nn.init.trunc_normal_(self.spatial_embedding, std=0.02)
        if self.clip_spatial_embedding is not None:
            nn.init.trunc_normal_(self.clip_spatial_embedding, std=0.02)
        nn.init.trunc_normal_(self.queries, std=0.02)
        if self.cls_query is not None:
            nn.init.trunc_normal_(self.cls_query, std=0.02)
        self.query_norm = nn.LayerNorm(adapter_hidden_size)
        self.context_norm = nn.LayerNorm(adapter_hidden_size)
        self.cross_attention = nn.MultiheadAttention(
            adapter_hidden_size, attention_heads, batch_first=True,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=adapter_hidden_size,
            nhead=attention_heads,
            dim_feedforward=adapter_hidden_size * 2,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.latent_aggregator = nn.TransformerEncoder(
            layer, num_layers=transformer_layers, enable_nested_tensor=False,
        )
        if architecture == "legacy":
            self.output_projection = nn.Linear(adapter_hidden_size, lm_hidden_size)
        else:
            self.output_projection = nn.Sequential(
                nn.LayerNorm(adapter_hidden_size),
                nn.Linear(adapter_hidden_size, adapter_hidden_size),
                nn.GELU(),
                nn.Linear(adapter_hidden_size, lm_hidden_size),
            )
        self.classifier_norm = nn.LayerNorm(adapter_hidden_size) if cls_token and num_event_classes else None
        classifier_dim = (
            adapter_hidden_size if cls_token or classifier_input == "latent" else lm_hidden_size
        )
        self.event_classifier = (
            nn.Linear(classifier_dim, num_event_classes) if num_event_classes else None
        )

    def _encode(
        self, features: FeatureTensor, window_mask: FeatureTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clip_features = clip_mask = None
        if isinstance(features, tuple) and isinstance(window_mask, tuple):
            f3_features, clip_features = features
            f3_mask, clip_mask = window_mask
        elif isinstance(features, tuple) or isinstance(window_mask, tuple):
            raise ValueError("Features and window masks must have matching structures")
        elif self.has_f3:
            f3_features, f3_mask = features, window_mask
        else:
            f3_features = f3_mask = None
            clip_features, clip_mask = features, window_mask
        if (f3_features is None) == self.has_f3:
            raise ValueError("F3 features must match the configured resampler")
        if (clip_features is None) != (self.clip_projection is None):
            raise ValueError("CLIP features must match the configured resampler")
        reference = f3_features if f3_features is not None else clip_features
        assert reference is not None
        batch, windows = reference.shape[:2]
        token_parts, mask_parts = [], []
        if f3_features is not None and f3_mask is not None:
            if f3_features.ndim != 5:
                raise ValueError("features must have shape (batch, windows, width, height, channels)")
            _, _, height, width, channels = f3_features.shape
            if (windows, height, width) != (self.max_windows, *self.input_size):
                raise ValueError("feature tensor dimensions do not match this adapter")
            if f3_mask.shape != (batch, self.max_windows):
                raise ValueError("window_mask must have shape (batch, max_windows)")
            tokens_per_window = self.grid_size[0] * self.grid_size[1]
            if self.architecture == "legacy":
                tokens = self.input_projection(f3_features.reshape(batch, -1, channels).float())
            else:
                spatial = f3_features.reshape(batch * windows, height, width, channels).permute(0, 3, 1, 2)
                if self.gradient_checkpointing and torch.is_grad_enabled():
                    spatial = checkpoint(self.spatial_encoder, spatial.float(), use_reentrant=False)
                else:
                    spatial = self.spatial_encoder(spatial.float())
                tokens = spatial.permute(0, 2, 3, 1).reshape(batch, -1, spatial.shape[1])
            assert self.f3_norm is not None and self.window_embedding is not None
            assert self.spatial_embedding is not None and self.f3_type_embedding is not None
            window_ids = torch.arange(windows, device=f3_features.device).repeat_interleave(tokens_per_window)
            tokens = self.f3_norm(tokens) + self.window_embedding(window_ids).unsqueeze(0)
            tokens = tokens + self.spatial_embedding.repeat(1, windows, 1) + self.f3_type_embedding
            token_parts.append(tokens)
            mask_parts.append(f3_mask.bool().repeat_interleave(tokens_per_window, dim=1))
        if clip_features is not None and clip_mask is not None and self.clip_projection is not None:
            if (clip_features.ndim != 4 or clip_features.shape[:2] != (batch, windows)
                    or windows != self.max_windows or clip_mask.shape != (batch, windows)
                    or clip_features.shape[2] != self.clip_num_patches):
                raise ValueError("CLIP features and masks must match the batch and window dimensions")
            assert self.clip_norm is not None and self.clip_window_embedding is not None
            assert self.clip_spatial_embedding is not None and self.clip_type_embedding is not None
            clip_tokens = self.clip_norm(self.clip_projection(clip_features.float()))
            clip_tokens = clip_tokens + self.clip_window_embedding(
                torch.arange(windows, device=clip_features.device)
            )[None, :, None, :]
            clip_tokens = clip_tokens + self.clip_spatial_embedding[:, None, :, :]
            clip_tokens = clip_tokens.reshape(batch, -1, clip_tokens.shape[-1]) + self.clip_type_embedding
            token_parts.append(clip_tokens)
            mask_parts.append(clip_mask.bool().repeat_interleave(self.clip_num_patches, dim=1))
        tokens = torch.cat(token_parts, dim=1)
        token_mask = torch.cat(mask_parts, dim=1)
        tokens = self.context_norm(tokens).masked_fill(~token_mask.unsqueeze(-1), 0)
        valid = token_mask.any(dim=1)
        safe_mask = token_mask.clone()
        safe_mask[:, 0] |= ~valid
        queries = self.queries.expand(batch, -1, -1)
        if self.cls_query is not None:
            queries = torch.cat((self.cls_query.expand(batch, -1, -1), queries), dim=1)
        attended, _ = self.cross_attention(
            self.query_norm(queries), tokens, tokens, key_padding_mask=~safe_mask, need_weights=False,
        )
        latent = self.latent_aggregator(queries + attended)
        output_mask = valid.unsqueeze(1).expand(-1, self.num_queries)
        return latent, output_mask

    def forward(
        self, features: FeatureTensor, window_mask: FeatureTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latent, output_mask = self._encode(features, window_mask)
        language_latent = latent[:, 1:] if self.cls_token and not self.cls_to_lm else latent
        if self.cls_to_lm:
            output_mask = torch.cat((output_mask[:, :1], output_mask), dim=1)
        output = self.output_projection(language_latent).masked_fill(~output_mask.unsqueeze(-1), 0)
        return output, output_mask

    def forward_with_classification(
        self, features: FeatureTensor, window_mask: FeatureTensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.event_classifier is None:
            raise ValueError("This adapter has no event classifier")
        latent, output_mask = self._encode(features, window_mask)
        language_latent = latent[:, 1:] if self.cls_token and not self.cls_to_lm else latent
        if self.cls_to_lm:
            output_mask = torch.cat((output_mask[:, :1], output_mask), dim=1)
        output = self.output_projection(language_latent).masked_fill(~output_mask.unsqueeze(-1), 0)
        if self.cls_token:
            logits = self.event_classifier(self.classifier_norm(latent[:, 0]))
        else:
            classifier_features = latent if self.classifier_input == "latent" else output
            logits = _classify_event_embeddings(self.event_classifier, classifier_features, output_mask)
        return output, output_mask, logits

    def classify(self, features: FeatureTensor, window_mask: FeatureTensor) -> torch.Tensor:
        if self.event_classifier is None:
            raise ValueError("This adapter has no event classifier")
        if self.cls_token:
            latent, _ = self._encode(features, window_mask)
            return self.event_classifier(self.classifier_norm(latent[:, 0]))
        if self.classifier_input == "latent":
            embeddings, mask = self._encode(features, window_mask)
        else:
            embeddings, mask = self(features, window_mask)
        return _classify_event_embeddings(self.event_classifier, embeddings, mask)


class GroundedEventAdapter(EventAdapter):
    def __init__(
        self, feature_dim: int, lm_hidden_size: int, num_event_classes: int = 0,
        polarity_channels: int = 0, **kwargs: int
    ) -> None:
        super().__init__(feature_dim=feature_dim, lm_hidden_size=lm_hidden_size, **kwargs)
        if polarity_channels not in (0, 2) or feature_dim <= polarity_channels:
            raise ValueError("Invalid polarity feature dimensions")
        self.polarity_channels = polarity_channels
        self.visual_skip = nn.Linear(feature_dim, lm_hidden_size, bias=False)
        nn.init.zeros_(self.visual_skip.weight)
        self.event_classifier = (
            nn.Linear(lm_hidden_size, num_event_classes) if num_event_classes else None
        )

    def forward(
        self, features: torch.Tensor, window_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        projected, token_mask = super().forward(features, window_mask)
        f3_dim = features.shape[-1] - self.polarity_channels
        normalized = F.layer_norm(features[..., :f3_dim].float(), (f3_dim,))
        if self.polarity_channels:
            normalized = torch.cat((normalized, features[..., f3_dim:].float()), dim=-1)
        visual_skip = self.visual_skip(normalized.reshape(features.shape[0], -1, features.shape[-1]))
        return (projected + visual_skip).masked_fill(~token_mask.unsqueeze(-1), 0), token_mask

    def classify(self, features: torch.Tensor, window_mask: torch.Tensor) -> torch.Tensor:
        if self.event_classifier is None:
            raise ValueError("This adapter has no event classifier")
        embeddings, mask = self(features, window_mask)
        return _classify_event_embeddings(self.event_classifier, embeddings, mask)

    def forward_with_classification(
        self, features: torch.Tensor, window_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.event_classifier is None:
            raise ValueError("This adapter has no event classifier")
        embeddings, mask = self(features, window_mask)
        return embeddings, mask, _classify_event_embeddings(self.event_classifier, embeddings, mask)


class NemotronLanguageModel:
    def __init__(
        self,
        model_name: str = DEFAULT_LM_MODEL,
        device: torch.device | None = None,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.dtype = (
            torch.bfloat16
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=self.dtype,
            attn_implementation="sdpa",
        ).to(device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self._use_causal_attention()

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    def _use_causal_attention(self) -> None:
        self._set_diffusion_attention(False)

    def _set_diffusion_attention(self, enabled: bool) -> None:
        for layer in self.model.encoder.layers:
            attention = getattr(layer, "self_attn", None)
            if attention is not None and hasattr(attention, "diffusion_lm"):
                attention.diffusion_lm = enabled

    def _prompt_ids(self, question: str) -> torch.Tensor:
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if isinstance(ids, Mapping):
            ids = ids["input_ids"]
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        return ids.to(self.device)

    @torch.inference_mode()
    def embedding_rms(
        self, adapter: nn.Module, features: FeatureTensor, window_mask: FeatureTensor, question: str,
    ) -> tuple[float, float]:
        event_embeddings, event_mask = adapter(
            move_feature_tensor(features, self.device, floating=True, batch=True),
            move_feature_tensor(window_mask, self.device, batch=True),
        )
        valid_events = event_embeddings[event_mask.bool()]
        if valid_events.numel() == 0:
            raise ValueError("Cannot measure embedding RMS without valid event tokens")
        prompt = self.model.get_input_embeddings()(self._prompt_ids(question))
        event_rms = valid_events.float().square().mean().sqrt().item()
        text_rms = prompt.float().square().mean().sqrt().item()
        if not math.isfinite(event_rms) or not math.isfinite(text_rms) or text_rms == 0:
            raise ValueError("Event or text embeddings have invalid RMS")
        return event_rms, text_rms

    def _answer_ids(self, answer: str) -> torch.Tensor:
        ids = self.tokenizer(
            answer,
            add_special_tokens=False,
            return_tensors="pt",
        ).input_ids
        eos_token_id = self.tokenizer.eos_token_id or self.model.config.eos_token_id
        if eos_token_id is None:
            raise RuntimeError("Nemotron tokenizer/model does not define an EOS token")
        if ids.shape[1] == 0:
            raise ValueError("Reference answer tokenized to an empty sequence")
        ids = ids.to(self.device)
        if int(ids[0, -1]) != int(eos_token_id):
            ids = torch.cat(
                (
                    ids,
                    torch.tensor([[eos_token_id]], device=self.device, dtype=ids.dtype),
                ),
                dim=1,
            )
        return ids

    def _embeddings(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        question: str,
        answer: str | None = None,
        event_encoding: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        self._use_causal_attention()
        if event_encoding is None:
            features = move_feature_tensor(features, self.device, floating=True, batch=True)
            window_mask = move_feature_tensor(window_mask, self.device, batch=True)
            event_embeddings, event_mask = adapter(features, window_mask)
        else:
            event_embeddings, event_mask = event_encoding
        event_embeddings = event_embeddings.to(self.dtype)

        prompt_ids = self._prompt_ids(question)
        embedding_layer = self.model.get_input_embeddings()
        prompt_embeddings = embedding_layer(prompt_ids)
        embeddings = torch.cat((event_embeddings, prompt_embeddings), dim=1)
        attention_mask = torch.cat(
            (event_mask.long(), torch.ones_like(prompt_ids)),
            dim=1,
        )

        labels: torch.Tensor | None = None
        if answer is not None:
            answer_ids = self._answer_ids(answer)
            answer_embeddings = embedding_layer(answer_ids)
            embeddings = torch.cat((embeddings, answer_embeddings), dim=1)
            attention_mask = torch.cat((attention_mask, torch.ones_like(answer_ids)), dim=1)
            labels = torch.full(
                (1, embeddings.shape[1]),
                -100,
                dtype=torch.long,
                device=self.device,
            )
            labels[:, -answer_ids.shape[1] :] = answer_ids
        return embeddings, attention_mask, labels

    def loss(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        question: str,
        answer: str,
        event_encoding: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        embeddings, attention_mask, labels = self._embeddings(
            adapter,
            features,
            window_mask,
            question,
            answer,
            **({"event_encoding": event_encoding} if event_encoding is not None else {}),
        )
        if labels is None:
            raise RuntimeError("Reference-answer labels were not constructed")
        outputs = self.model.encoder(
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            use_cache=False,
            use_causal_mask=True,
        )
        shift_labels = labels[:, 1:].contiguous()
        answer_positions = shift_labels != -100
        if not answer_positions.any():
            raise RuntimeError("No answer tokens are available for the language-model loss")
        answer_hidden_states = outputs.last_hidden_state[:, :-1, :][answer_positions]
        logits = self.model.diffusion_head(answer_hidden_states).float()
        return F.cross_entropy(
            logits,
            shift_labels[answer_positions],
        )

    def batch_loss(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        questions: list[str],
        answers: list[str],
        event_encoding: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.batch_losses(
            adapter, features, window_mask, questions, answers, event_encoding=event_encoding,
        ).mean()

    def batch_losses(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        questions: list[str],
        answers: list[str],
        pair_event_roll: bool = False,
        event_encoding: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        feature_batch = features[0] if isinstance(features, tuple) else features
        mask_batch = window_mask[0] if isinstance(window_mask, tuple) else window_mask
        if not questions or len(questions) != len(answers) or feature_batch.shape[0] != len(questions):
            raise ValueError("Batch features, questions, and answers must have the same nonzero length")
        if mask_batch.shape[0] != len(questions):
            raise ValueError("Batch window masks must match the number of questions")
        if len(questions) == 1 and pair_event_roll:
            raise ValueError("Paired event losses require at least two examples")
        if len(questions) == 1:
            return self.loss(
                adapter,
                (features[0][0], features[1][0]) if isinstance(features, tuple) else features[0],
                (window_mask[0][0], window_mask[1][0]) if isinstance(window_mask, tuple) else window_mask[0],
                questions[0], answers[0],
                event_encoding=event_encoding,
            ).unsqueeze(0)

        self._use_causal_attention()
        if event_encoding is None:
            event_embeddings, event_mask = adapter(
                move_feature_tensor(features, self.device, floating=True),
                move_feature_tensor(window_mask, self.device),
            )
        else:
            event_embeddings, event_mask = event_encoding
        if pair_event_roll:
            event_embeddings = torch.cat((event_embeddings, event_embeddings.roll(1, dims=0)))
            event_mask = torch.cat((event_mask, event_mask.roll(1, dims=0)))
            questions = questions + questions
            answers = answers + answers
        event_embeddings = event_embeddings.to(self.dtype)
        embedding_layer = self.model.get_input_embeddings()
        embeddings, masks, labels = [], [], []
        for i, (question, answer) in enumerate(zip(questions, answers, strict=True)):
            prompt_ids, answer_ids = self._prompt_ids(question), self._answer_ids(answer)
            tokens = torch.cat((prompt_ids, answer_ids), dim=1)
            text_embeddings = embedding_layer(tokens)[0]
            embeddings.append(torch.cat((event_embeddings[i], text_embeddings), dim=0))
            masks.append(torch.cat((event_mask[i].long(), torch.ones_like(tokens[0]))))
            labels.append(torch.cat((
                torch.full((event_mask.shape[1] + prompt_ids.shape[1],), -100,
                           dtype=torch.long, device=self.device),
                answer_ids[0],
            )))
        embeddings_batch = nn.utils.rnn.pad_sequence(embeddings, batch_first=True)
        attention_mask = nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=0)
        labels_batch = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
        outputs = self.model.encoder(
            inputs_embeds=embeddings_batch,
            attention_mask=attention_mask,
            use_cache=False,
            use_causal_mask=True,
        )
        shift_labels = labels_batch[:, 1:]
        answer_positions = shift_labels != -100
        if not answer_positions.any(dim=1).all():
            raise RuntimeError("No answer tokens are available for a language-model loss")
        hidden = outputs.last_hidden_state[:, :-1, :][answer_positions]
        logits = self.model.diffusion_head(hidden).float()
        token_losses = F.cross_entropy(logits, shift_labels[answer_positions], reduction="none")
        sample_ids = answer_positions.nonzero(as_tuple=True)[0]
        sample_losses = torch.zeros(len(questions), device=self.device, dtype=token_losses.dtype)
        sample_losses = sample_losses.scatter_add(0, sample_ids, token_losses)
        return sample_losses / answer_positions.sum(dim=1)

    def sample_diffusion_noise(
        self, answer: str, eps: float = 1e-3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._diffusion_noise(self._answer_ids(answer), eps)

    def _diffusion_noise(
        self,
        answer_ids: torch.Tensor,
        eps: float,
        noise: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not math.isfinite(eps) or not 0 < eps < 1:
            raise ValueError("diffusion eps must be finite and in (0, 1)")
        if noise is None:
            p_mask = (1 - eps) * torch.rand((), device=self.device) + eps
            masked = torch.rand(answer_ids.shape, device=self.device) < p_mask
        else:
            p_mask, masked = noise
            p_mask = p_mask.to(self.device)
            masked = masked.to(self.device)
            if (p_mask.numel() != 1 or not torch.isfinite(p_mask).all()
                    or not 0 < p_mask.item() <= 1):
                raise ValueError("diffusion masking probability must be a finite scalar in (0, 1]")
            if masked.dtype != torch.bool or masked.shape != answer_ids.shape:
                raise ValueError("diffusion token mask must be boolean and match the answer tokens")
        return p_mask, masked

    def batch_diffusion_loss(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        questions: list[str],
        answers: list[str],
        event_encoding: tuple[torch.Tensor, torch.Tensor] | None = None,
        eps: float = 1e-3,
        block_size: int | None = None,
    ) -> torch.Tensor:
        return self.batch_diffusion_losses(
            adapter, features, window_mask, questions, answers,
            event_encoding=event_encoding, eps=eps, block_size=block_size,
        ).mean()

    def batch_diffusion_losses(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        questions: list[str],
        answers: list[str],
        event_encoding: tuple[torch.Tensor, torch.Tensor] | None = None,
        eps: float = 1e-3,
        noises: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        block_size: int | None = None,
        block_indices: list[int] | None = None,
    ) -> torch.Tensor:
        loss_sums, loss_lengths, _, _ = self._batch_diffusion_loss_components(
            adapter, features, window_mask, questions, answers,
            event_encoding=event_encoding, eps=eps, noises=noises,
            block_size=block_size, block_indices=block_indices,
        )
        return loss_sums / loss_lengths

    def batch_diffusion_loss_stats(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        questions: list[str],
        answers: list[str],
        event_encoding: tuple[torch.Tensor, torch.Tensor] | None = None,
        eps: float = 1e-3,
        noises: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        block_size: int | None = None,
        block_indices: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        loss_sums, _, answer_lengths, block_counts = self._batch_diffusion_loss_components(
            adapter, features, window_mask, questions, answers,
            event_encoding=event_encoding, eps=eps, noises=noises,
            block_size=block_size, block_indices=block_indices,
        )
        return loss_sums * block_counts, answer_lengths

    def _batch_diffusion_loss_components(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        questions: list[str],
        answers: list[str],
        event_encoding: tuple[torch.Tensor, torch.Tensor] | None = None,
        eps: float = 1e-3,
        noises: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        block_size: int | None = None,
        block_indices: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feature_batch = features[0] if isinstance(features, tuple) else features
        mask_batch = window_mask[0] if isinstance(window_mask, tuple) else window_mask
        batch_size = len(questions)
        if not batch_size or len(answers) != batch_size or feature_batch.shape[0] != batch_size:
            raise ValueError("Batch features, questions, and answers must have the same nonzero length")
        if mask_batch.shape[0] != batch_size:
            raise ValueError("Batch window masks must match the number of questions")
        if noises is not None and len(noises) != batch_size:
            raise ValueError("Diffusion noise draws must match the batch size")
        if block_size is not None and block_size <= 0:
            raise ValueError("Diffusion training block size must be positive")
        if block_indices is not None and (block_size is None or len(block_indices) != batch_size):
            raise ValueError("Block indices require a block size and must match the batch size")
        mask_id = self.model.config.mask_token_id
        if mask_id is None:
            raise RuntimeError("Nemotron does not define a diffusion mask token")
        self._use_causal_attention()
        if event_encoding is None:
            event_embeddings, event_mask = adapter(
                move_feature_tensor(features, self.device, floating=True),
                move_feature_tensor(window_mask, self.device),
            )
        else:
            event_embeddings, event_mask = event_encoding
        event_embeddings = event_embeddings.to(self.dtype)
        embedding_layer = self.model.get_input_embeddings()
        embeddings, labels, masked_positions, probabilities = [], [], [], []
        answer_lengths, full_answer_lengths, block_counts, active_starts = [], [], [], []
        for i, (question, answer) in enumerate(zip(questions, answers, strict=True)):
            prompt_ids, answer_ids = self._prompt_ids(question), self._answer_ids(answer)
            probability, masked = self._diffusion_noise(
                answer_ids, eps, None if noises is None else noises[i],
            )
            prefix = torch.cat((
                event_embeddings[i][event_mask[i].bool()], embedding_layer(prompt_ids)[0],
            ))
            if block_size is None:
                noisy_ids = answer_ids.masked_fill(masked, mask_id)
                selected_labels = answer_ids
                selected_mask = masked
                blocks = 1
            else:
                blocks = (answer_ids.shape[1] + block_size - 1) // block_size
                block_index = (
                    int(torch.randint(blocks, ()).item())
                    if block_indices is None else block_indices[i]
                )
                if not 0 <= block_index < blocks:
                    raise ValueError("Diffusion block index is outside the answer")
                start = block_index * block_size
                active_ids = answer_ids[:, start:start + block_size]
                selected_mask = masked[:, start:start + block_size]
                noisy_active = active_ids.masked_fill(selected_mask, mask_id)
                pad = block_size - active_ids.shape[1]
                noisy_active = F.pad(noisy_active, (0, pad), value=mask_id)
                selected_labels = F.pad(active_ids, (0, pad), value=-100)
                selected_mask = F.pad(selected_mask, (0, pad), value=False)
                prefix = torch.cat((prefix, embedding_layer(answer_ids[:, :start])[0]))
                noisy_ids = noisy_active
                active_starts.append(prefix.shape[0])
            embeddings.append(torch.cat((prefix, embedding_layer(noisy_ids)[0])))
            labels.append(torch.cat((
                torch.full((prefix.shape[0],), -100, dtype=torch.long, device=self.device),
                selected_labels[0],
            )))
            masked_positions.append(torch.cat((
                torch.zeros(prefix.shape[0], dtype=torch.bool, device=self.device), selected_mask[0],
            )))
            probabilities.append(probability)
            answer_lengths.append(answer_ids.numel() if block_size is None else active_ids.numel())
            full_answer_lengths.append(answer_ids.numel())
            block_counts.append(blocks)
        inputs = nn.utils.rnn.pad_sequence(embeddings, batch_first=True)
        labels_batch = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
        masked_batch = nn.utils.rnn.pad_sequence(masked_positions, batch_first=True)
        if not masked_batch.any():
            zero_sums = inputs.float().sum(dim=(1, 2)) * 0
            return (
                zero_sums,
                torch.tensor(answer_lengths, device=self.device),
                torch.tensor(full_answer_lengths, device=self.device),
                torch.tensor(block_counts, device=self.device),
            )
        lengths = torch.tensor([item.shape[0] for item in embeddings], device=self.device)
        padding_mask = torch.arange(inputs.shape[1], device=self.device)[None, :] < lengths[:, None]
        attention_args = {}
        if block_size is not None:
            positions = torch.arange(inputs.shape[1], device=self.device)
            query, key = positions[None, :, None], positions[None, None, :]
            starts = torch.tensor(active_starts, device=self.device)[:, None, None]
            allowed = (key <= query) | ((query >= starts) & (key < lengths[:, None, None]))
            attention_args["diffusion_attention_mask"] = (
                allowed & padding_mask[:, None, :]
            )[:, None, :, :]
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register("event_llm_diffusion_padding_sdpa", _diffusion_padding_sdpa)
        encoder_config = self.model.encoder.config
        original_attention = encoder_config._attn_implementation
        self._set_diffusion_attention(True)
        encoder_config._attn_implementation = "event_llm_diffusion_padding_sdpa"
        try:
            outputs = self.model.encoder(
                inputs_embeds=inputs,
                attention_mask=padding_mask,
                diffusion_padding_mask=padding_mask,
                **attention_args,
                use_cache=False,
            )
        finally:
            encoder_config._attn_implementation = original_attention
            self._use_causal_attention()
        logits = self.model.diffusion_head(outputs.last_hidden_state[masked_batch]).float()
        token_loss = F.cross_entropy(logits, labels_batch[masked_batch], reduction="none")
        sample_ids = masked_batch.nonzero(as_tuple=True)[0]
        p_mask = torch.stack(probabilities).reshape(batch_size)
        loss_sums = torch.zeros(batch_size, dtype=token_loss.dtype, device=self.device)
        loss_sums = loss_sums.scatter_add(0, sample_ids, token_loss / p_mask[sample_ids])
        return (
            loss_sums,
            torch.tensor(answer_lengths, device=self.device),
            torch.tensor(full_answer_lengths, device=self.device),
            torch.tensor(block_counts, device=self.device),
        )

    def diffusion_loss(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        question: str,
        answer: str,
        event_encoding: tuple[torch.Tensor, torch.Tensor] | None = None,
        eps: float = 1e-3,
        noise: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        embedding_args = (
            {"event_encoding": event_encoding} if event_encoding is not None else {}
        )
        embeddings, attention_mask, labels = self._embeddings(
            adapter, features, window_mask, question, answer, **embedding_args
        )
        if labels is None:
            raise RuntimeError("Reference-answer labels were not constructed")
        answer_ids = labels[labels != -100].unsqueeze(0)
        mask_id = self.model.config.mask_token_id
        if mask_id is None:
            raise RuntimeError("Nemotron does not define a diffusion mask token")
        p_mask, masked = self._diffusion_noise(answer_ids, eps, noise)
        if not masked.any():
            return embeddings.float().sum() * 0
        noisy_ids = answer_ids.masked_fill(masked, mask_id)
        answer_length = answer_ids.shape[1]
        prefix = embeddings[:, :-answer_length, :]
        prefix_mask = attention_mask[:, :-answer_length].bool()
        # Nemotron's bidirectional attention ignores padding masks.
        prefix = prefix[prefix_mask].unsqueeze(0)
        inputs = torch.cat((prefix, self.model.get_input_embeddings()(noisy_ids)), dim=1)
        self._set_diffusion_attention(True)
        outputs = self.model.encoder(inputs_embeds=inputs, use_cache=False)
        answer_hidden = outputs.last_hidden_state[:, -answer_length:, :]
        logits = self.model.diffusion_head(answer_hidden[masked]).float()
        token_loss = F.cross_entropy(logits, answer_ids[masked], reduction="none")
        return (token_loss / p_mask).sum() / answer_ids.numel()

    @torch.inference_mode()
    def generate_diffusion(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        question: str,
        max_new_tokens: int = 128,
        block_size: int = 32,
        steps: int | None = None,
        threshold: float | None = 0.9,
        temperature: float = 0.0,
        ar_seed: bool = True,
    ) -> tuple[str, int, int]:
        if max_new_tokens <= 0 or block_size <= 0:
            raise ValueError("max_new_tokens and block_size must be positive")
        if steps is not None and steps <= 0:
            raise ValueError("steps must be positive")
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        mask_id = self.model.config.mask_token_id
        if mask_id is None:
            raise RuntimeError("Nemotron does not define a diffusion mask token")
        embeddings, attention_mask, _ = self._embeddings(
            adapter, features, window_mask, question
        )
        prefix = embeddings[attention_mask.bool()].unsqueeze(0)
        embedding_layer = self.model.get_input_embeddings()
        generated = torch.full(
            (1, max_new_tokens), mask_id, dtype=torch.long, device=self.device,
        )
        generated_length = 0
        block_positions = torch.arange(block_size, device=self.device)
        eos_id = self.tokenizer.eos_token_id
        if eos_id is None:
            eos_id = self.model.config.eos_token_id

        from transformers.cache_utils import DynamicCache

        cache = DynamicCache()
        prefix_length = prefix.shape[1]
        generation_positions = torch.arange(
            prefix_length, prefix_length + max_new_tokens, device=self.device,
        )
        self._set_diffusion_attention(False)
        prefill_mask = torch.ones((1, prefix.shape[1]), dtype=torch.long, device=self.device)
        cache_position = torch.arange(prefix_length, device=self.device)
        prefill = self.model.encoder(
            inputs_embeds=prefix,
            attention_mask=prefill_mask,
            position_ids=cache_position.unsqueeze(0),
            cache_position=cache_position,
            past_key_values=cache,
            use_causal_mask=True,
            use_cache=True,
        )
        if ar_seed:
            seed_logits = self.model.diffusion_head(prefill.last_hidden_state[:, -1:, :]).squeeze(1)
            seed_logits[:, mask_id] = -torch.inf
            if temperature > 0:
                next_token = torch.multinomial(
                    torch.softmax(seed_logits / temperature, dim=-1), num_samples=1
                )
            else:
                next_token = seed_logits.argmax(dim=-1, keepdim=True)
        self._set_diffusion_attention(True)
        nfe = 1
        while generated_length < max_new_tokens:
            length = min(block_size, max_new_tokens - generated_length)
            block = generated[:, generated_length:generated_length + length]
            if ar_seed:
                block[:, 0] = next_token[:, 0]
                if eos_id is not None and int(next_token[0, 0]) == eos_id:
                    generated_length += 1
                    break
            denoise_steps = length if steps is None else min(steps, length)
            masked_count = length - int(ar_seed)
            transfer_base = masked_count // denoise_steps
            transfer_remainder = masked_count % denoise_steps
            cache_position = generation_positions[generated_length:generated_length + length]
            positions = block_positions[:length]
            control = 0
            for step in range(denoise_steps if masked_count else 0):
                unresolved = block[0] == mask_id
                outputs = self.model.encoder(
                    inputs_embeds=embedding_layer(block),
                    past_key_values=cache,
                    cache_position=cache_position,
                    position_ids=cache_position.unsqueeze(0),
                    use_cache=False,
                )
                nfe += 1
                hidden = outputs.last_hidden_state[:, -length:, :].reshape(length, -1)
                logits = self.model.diffusion_head(hidden).float()
                logits[:, mask_id] = -torch.inf
                if temperature > 0:
                    logits64 = logits.to(torch.float64)
                    noise = torch.rand_like(logits64)
                    gumbel_logits = logits64 - temperature * torch.log(
                        -torch.log(noise.clamp_min(torch.finfo(torch.float64).tiny))
                    )
                    token_ids = gumbel_logits.argmax(dim=-1)
                    confidence = F.softmax(logits64.float(), dim=-1).gather(
                        -1, token_ids.unsqueeze(-1)
                    ).squeeze(-1)
                else:
                    probabilities = logits.softmax(dim=-1)
                    confidence, token_ids = probabilities.max(dim=-1)
                scores = confidence.masked_fill(~unresolved, -torch.inf)
                if step == denoise_steps - 1:
                    selected = unresolved
                elif threshold is not None:
                    selected = unresolved & (confidence >= threshold)
                    selected.scatter_(0, scores.argmax().reshape(1), True)
                else:
                    count = transfer_base + (step < transfer_remainder)
                    selected = torch.zeros_like(unresolved)
                    selected.scatter_(0, scores.topk(count).indices, True)
                block[0].copy_(torch.where(selected, token_ids, block[0]))
                unresolved = block[0] == mask_id
                if eos_id is not None:
                    first_eos = torch.where(block[0] == eos_id, positions, length).amin()
                    pending = (unresolved & (positions < first_eos)).any()
                    stop = torch.where(first_eos < length, first_eos + 1, 0)
                    state = torch.where(pending, -1, stop)
                else:
                    state = -unresolved.any().long()
                # One sampler-side host decision retains adaptive completion and early EOS.
                control = int(state.item())
                if control >= 0:
                    break
            if control < 0:
                raise RuntimeError("Diffusion decoding left unresolved mask tokens in the completed block")
            generated_length += control if control > 0 else length
            if control > 0 or generated_length >= max_new_tokens:
                break
            self._set_diffusion_attention(False)
            post_attention_mask = torch.ones(
                (1, prefix_length + generated_length), dtype=torch.long, device=self.device
            )
            post = self.model.encoder(
                inputs_embeds=embedding_layer(block),
                attention_mask=post_attention_mask,
                past_key_values=cache,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_causal_mask=True,
                use_cache=True,
            )
            nfe += 1
            if ar_seed:
                next_seed_logits = self.model.diffusion_head(post.last_hidden_state[:, -1:, :]).squeeze(1)
                next_seed_logits[:, mask_id] = -torch.inf
                if temperature > 0:
                    next_token = torch.multinomial(
                        torch.softmax(next_seed_logits / temperature, dim=-1), num_samples=1
                    )
                else:
                    next_token = next_seed_logits.argmax(dim=-1, keepdim=True)
            self._set_diffusion_attention(True)
        self._use_causal_attention()
        output_ids = generated[0, :generated_length].tolist()
        return self.tokenizer.decode(output_ids, skip_special_tokens=True).strip(), len(output_ids), nfe

    @torch.inference_mode()
    def generate(
        self,
        adapter: nn.Module,
        features: FeatureTensor,
        window_mask: FeatureTensor,
        question: str,
        max_new_tokens: int = 128,
    ) -> tuple[str, int, int]:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        embeddings, attention_mask, _ = self._embeddings(
            adapter,
            features,
            window_mask,
            question,
        )
        from transformers.cache_utils import DynamicCache

        batch_size, prompt_length, _ = embeddings.shape
        cache = DynamicCache()
        cache_position = torch.arange(prompt_length, device=self.device)
        position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)
        output = self.model.encoder(
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_position,
            use_causal_mask=True,
        )
        next_logits = self.model.diffusion_head(output.last_hidden_state[:, -1:, :]).squeeze(1)
        eos_token_id = self.tokenizer.eos_token_id or self.model.config.eos_token_id
        generated: list[torch.Tensor] = []
        nfe = 1

        for step in range(max_new_tokens):
            next_token = next_logits.argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            if eos_token_id is not None and int(next_token[0, 0]) == int(eos_token_id):
                break
            if step == max_new_tokens - 1:
                break

            next_position = prompt_length + step
            cache_position = torch.tensor([next_position], device=self.device)
            position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)
            step_attention_mask = torch.cat(
                (
                    attention_mask,
                    torch.ones(
                        (batch_size, step + 1),
                        dtype=attention_mask.dtype,
                        device=self.device,
                    ),
                ),
                dim=1,
            )
            output = self.model.encoder(
                input_ids=next_token,
                attention_mask=step_attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                cache_position=cache_position,
                use_causal_mask=True,
            )
            next_logits = self.model.diffusion_head(output.last_hidden_state[:, -1:, :]).squeeze(1)
            nfe += 1

        output_ids = torch.cat(generated, dim=1)[0].tolist()
        text = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        return text, len(output_ids), nfe

