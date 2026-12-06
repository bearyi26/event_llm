from __future__ import annotations

import hashlib
import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import tee
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from event_llm.data import (
    DEFAULT_F3_SENSOR_SIZE, Example, event_sensor_size, load_event_stream, make_event_windows,
    resolve_event_path,
)
from event_llm.models import (
    EventAdapter, F3FeatureExtractor, FeatureCache, FeatureExtractor, FeatureTensor, GroundedEventAdapter,
    ResamplerEventAdapter,
)


DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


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


class EventVoxelExtractor:
    """Unsigned raw event voxels in the F3 field layout: (windows, 640, 480, time_bins) log1p counts.

    Windows match ``make_event_windows``: window ``k`` covers ``[t0 + k*W, t0 + (k+1)*W)`` with
    ``t0`` the first timestamp. Within a window, bin ``b`` covers the start-inclusive interval
    ``[start + b*W/B, start + (b+1)*W/B)``, computed from raw float64 microseconds (20 bins of
    20 ms = 1 ms). F3's reverse-time encoding instead floors ``(window_end - t)`` to 1 ms, so its
    buckets are end-inclusive; the resolution matches but bucket edges are not identical.
    Polarity is ignored, so positive and negative events add instead of cancelling.
    CPU workers compute sparse cell indices; the dense grid is built on ``device`` like F3 fields.
    """

    supports_prefetch = True
    grid_size = DEFAULT_F3_SENSOR_SIZE
    bin_convention = "forward-start-inclusive-float64-us-v1"

    def __init__(
        self, device: torch.device, window_ms: int, max_windows: int, pool_size: int,
        time_bins: int = 20,
    ) -> None:
        if time_bins <= 0:
            raise ValueError("Event voxel time bins must be positive")
        self.device = device
        self.window_ms = window_ms
        self.max_windows = max_windows
        self.pool_size = pool_size
        self.time_bins = time_bins
        self.channels = time_bins
        width, height = self.grid_size
        self.model_name = (
            f"event-voxel-{width}x{height}-{time_bins}bins-unsigned-log1p-{self.bin_convention}"
        )

    def _prepare_windows(self, event_file: Path) -> list[np.ndarray | None]:
        events = load_event_stream(event_file)
        width, height = event_sensor_size(events, self.grid_size)
        times = events["t"].astype(np.float64)
        relative = times - times.min()
        window_us = float(self.window_ms * 1000)
        window = np.floor(relative / window_us).astype(np.int64)
        if window.max() >= self.max_windows:
            span_ms = (relative.max() + 1) / 1000
            raise ValueError(
                f"Event stream spans {span_ms:.1f} ms, exceeding the "
                f"{self.max_windows * self.window_ms} ms configured maximum"
            )
        offset = relative - window * window_us
        bins = np.minimum(np.floor(offset * self.time_bins / window_us).astype(np.int64), self.time_bins - 1)
        x = events["x"].astype(np.int64)
        y = events["y"].astype(np.int64)
        flat = (x * height + y) * self.channels + bins
        return [
            flat[window == index] if np.any(window == index) else None
            for index in range(self.max_windows)
        ]

    def extract_prepared(self, prepared: list[np.ndarray | None]) -> tuple[torch.Tensor, torch.Tensor]:
        width, height = self.grid_size
        cells = width * height * self.channels
        features = torch.zeros(self.max_windows, cells, dtype=torch.float32, device=self.device)
        for index, indices in enumerate(prepared):
            if indices is not None:
                features[index] = torch.bincount(
                    torch.from_numpy(indices).to(self.device), minlength=cells,
                ).float()
        features = torch.log1p(features).reshape(
            self.max_windows, width, height, self.channels,
        ).to(torch.float16)
        mask = torch.tensor([indices is not None for indices in prepared], dtype=torch.bool, device=self.device)
        return features, mask

    def extract(self, event_file: Path) -> tuple[torch.Tensor, torch.Tensor]:
        return self.extract_prepared(self._prepare_windows(event_file))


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
        self.model_name = f"time-window-patch-tokens-v2:{model_name}"
        self.window_ms = window_ms
        self.max_windows = max_windows
        self.pool_size = pool_size
        self.cache_pool_size = 0
        self.dtype = (
            torch.bfloat16
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        self.model = CLIPVisionModel.from_pretrained(model_name, dtype=self.dtype).to(device)
        self.model.requires_grad_(False).eval()

    def prepare(self, event_file: Path) -> tuple[torch.Tensor, torch.Tensor]:
        events = load_event_stream(event_file)
        windows = make_event_windows(
            events, self.window_ms, self.max_windows, sensor_size=DEFAULT_F3_SENSOR_SIZE,
        )
        images = []
        valid = []
        width, height = DEFAULT_F3_SENSOR_SIZE
        for window in windows:
            if not window.has_events:
                valid.append(False)
                continue
            x = np.rint(window.points[:, 0] * width).astype(np.int64)
            y = np.rint(window.points[:, 1] * height).astype(np.int64)
            p = window.points[:, 3]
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
        return inputs, torch.tensor(valid, dtype=torch.bool)

    def extract_prepared_batch(
        self, prepared: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if not prepared:
            return []
        inputs = torch.cat([pixels for pixels, _ in prepared])
        with torch.inference_mode():
            output = self.model(pixel_values=inputs.to(self.device, dtype=self.dtype))
            encoded = output.last_hidden_state[:, 1:, :].to(torch.float16)
        results = []
        offset = 0
        for pixels, mask in prepared:
            count = pixels.shape[0]
            features = torch.zeros(
                self.max_windows, encoded.shape[1], encoded.shape[2],
                dtype=torch.float16, device=encoded.device,
            )
            mask = mask.to(encoded.device)
            features[mask] = encoded[offset:offset + count]
            results.append((features, mask))
            offset += count
        return results

    def extract(self, event_file: Path) -> tuple[torch.Tensor, torch.Tensor]:
        return self.extract_prepared_batch([self.prepare(event_file)])[0]


class CLIPFeatureCache(FeatureCache):
    def __init__(
        self, extractor: CLIPFeatureExtractor, data_root: Path, cache_dir: Path,
        enabled: bool = True,
    ) -> None:
        super().__init__(extractor, data_root, cache_dir, enabled)
        self.clip_extractor = extractor
        self._clip_pending: deque[
            tuple[Path, Future[tuple[bool, torch.Tensor, torch.Tensor]]]
        ] | None = None
        self._clip_submit_next: Callable[[], None] | None = None

    @staticmethod
    def _read_cache(cache_file: Path) -> tuple[bool, torch.Tensor, torch.Tensor]:
        payload = torch.load(cache_file, map_location="cpu", weights_only=True)
        return True, payload["features"], payload["window_mask"]

    def _load(self, example: Example, event_file: Path) -> tuple[bool, torch.Tensor, torch.Tensor]:
        if not event_file.is_file():
            raise FileNotFoundError(f"Event data is missing: {event_file}")
        cache_file = self._cache_path(example, event_file) if self.enabled else None
        if cache_file is not None and cache_file.is_file():
            return self._read_cache(cache_file)
        pixels, mask = self.clip_extractor.prepare(event_file)
        return False, pixels, mask

    @contextmanager
    def prefetch(self, examples: Iterable[Example], workers: int = 2) -> Iterator[None]:
        if workers < 0:
            raise ValueError("Data workers must be non-negative")
        if workers == 0:
            yield
            return
        if self._clip_pending is not None:
            raise RuntimeError("CLIP feature prefetch is already active")
        iterator = iter(examples)
        pending: deque[tuple[Path, Future[tuple[bool, torch.Tensor, torch.Tensor]]]] = deque()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clip-loader") as executor:
            def submit_next() -> None:
                example = next(iterator, None)
                if example is not None:
                    path = resolve_event_path(self.data_root, example.event_data)
                    pending.append((path, executor.submit(self._load, example, path)))

            self._clip_pending = pending
            self._clip_submit_next = submit_next
            try:
                for _ in range(2 * workers):
                    submit_next()
                yield
            finally:
                for _, future in pending:
                    future.cancel()
                self._clip_pending = None
                self._clip_submit_next = None

    def get(self, example: Example) -> tuple[torch.Tensor, torch.Tensor]:
        return self.get_many([example])[0]

    def get_many(self, examples: list[Example]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        results: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(examples)
        misses: dict[Path, tuple[Path | None, tuple[torch.Tensor, torch.Tensor], list[int]]] = {}
        for index, example in enumerate(examples):
            event_file = resolve_event_path(self.data_root, example.event_data)
            if self._clip_pending is None:
                loaded = self._load(example, event_file)
            else:
                if not self._clip_pending:
                    raise RuntimeError("CLIP prefetch input exhausted before feature requests")
                expected, future = self._clip_pending.popleft()
                if expected != event_file:
                    raise RuntimeError(f"CLIP prefetch order mismatch: expected {expected}, requested {event_file}")
                loaded = future.result()
                assert self._clip_submit_next is not None
                self._clip_submit_next()
            cached, features, mask = loaded
            cache_file = self._cache_path(example, event_file) if self.enabled else None
            if not cached and cache_file is not None and cache_file.is_file():
                cached, features, mask = self._read_cache(cache_file)
            if cached:
                device = getattr(self.clip_extractor, "device", torch.device("cpu"))
                results[index] = (features.to(device), mask.to(device))
                continue
            key = cache_file if cache_file is not None else event_file
            if key in misses:
                misses[key][2].append(index)
            else:
                misses[key] = (cache_file, (features, mask), [index])

        encoded = (
            self.clip_extractor.extract_prepared_batch([entry[1] for entry in misses.values()])
            if misses else []
        )
        for (cache_file, _, indices), result in zip(misses.values(), encoded, strict=True):
            if cache_file is not None:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                temporary_file = cache_file.with_suffix(f".{os.getpid()}.tmp")
                torch.save({"features": result[0].cpu(), "window_mask": result[1].cpu()}, temporary_file)
                os.replace(temporary_file, cache_file)
            for index in indices:
                results[index] = result
        if any(result is None for result in results):
            raise RuntimeError("Missing CLIP features after batched extraction")
        return [result for result in results if result is not None]


class F3CLIPFeatureExtractor:
    def __init__(self, f3: F3FeatureExtractor, clip: CLIPFeatureExtractor) -> None:
        self.f3 = f3
        self.clip = clip
        self.model_name = f"{f3.model_name}|clip={clip.model_name}"
        self.window_ms = f3.window_ms
        self.max_windows = f3.max_windows
        self.pool_size = f3.pool_size

    def __getattr__(self, name: str):
        return getattr(self.f3, name)

    def extract(self, event_file: Path) -> tuple[FeatureTensor, FeatureTensor]:
        f3_features, f3_mask = self.f3.extract(event_file)
        clip_features, clip_mask = self.clip.extract(event_file)
        return (f3_features, clip_features), (f3_mask, clip_mask)


class EventCLIPFeatureExtractor(F3CLIPFeatureExtractor):
    """Raw event voxels + frozen CLIP; the voxel branch occupies the fused F3 slot."""

    def __init__(self, events: EventVoxelExtractor, clip: CLIPFeatureExtractor) -> None:
        self.f3 = events
        self.clip = clip
        self.model_name = f"{events.model_name}|clip={clip.model_name}"
        self.window_ms = events.window_ms
        self.max_windows = events.max_windows
        self.pool_size = events.pool_size


class F3CLIPFeatureCache:
    def __init__(
        self, extractor: F3CLIPFeatureExtractor, data_root: Path, cache_dir: Path,
        enabled: bool = True,
    ) -> None:
        self.f3_cache = FeatureCache(extractor.f3, data_root, cache_dir, enabled=False)
        self.clip_cache = (
            CLIPFeatureCache(extractor.clip, data_root, cache_dir, enabled=enabled)
            if isinstance(extractor.clip, CLIPFeatureExtractor)
            else FeatureCache(extractor.clip, data_root, cache_dir, enabled=enabled)
        )

    @property
    def window_batch_size(self) -> int:
        return self.f3_cache.window_batch_size

    @window_batch_size.setter
    def window_batch_size(self, value: int) -> None:
        self.f3_cache.window_batch_size = value

    @contextmanager
    def prefetch(self, examples: Iterable[Example], workers: int = 2) -> Iterator[None]:
        if not isinstance(self.clip_cache, CLIPFeatureCache):
            with self.f3_cache.prefetch(examples, workers):
                yield
            return
        f3_examples, clip_examples = tee(examples)
        with ExitStack() as stack:
            stack.enter_context(self.f3_cache.prefetch(f3_examples, workers))
            stack.enter_context(self.clip_cache.prefetch(clip_examples, workers))
            yield

    def get(self, example: Example) -> tuple[FeatureTensor, FeatureTensor]:
        return self.get_many([example])[0]

    def get_many(self, examples: list[Example]) -> list[tuple[FeatureTensor, FeatureTensor]]:
        f3_items = self.f3_cache.get_many(examples)
        clip_items = self.clip_cache.get_many(examples)
        results = []
        for (f3, f3_mask), (clip, clip_mask) in zip(f3_items, clip_items, strict=True):
            if not isinstance(f3, torch.Tensor) or not isinstance(clip, torch.Tensor):
                raise TypeError("F3 and CLIP caches must contain tensors")
            if not isinstance(f3_mask, torch.Tensor) or not isinstance(clip_mask, torch.Tensor):
                raise TypeError("F3 and CLIP caches must contain tensor masks")
            results.append(((f3, clip), (f3_mask, clip_mask)))
        return results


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
    if backend in ("f3", "f3-clip"):
        f3 = F3FeatureExtractor(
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
        if backend == "f3-clip":
            clip = CLIPFeatureExtractor(device, config["clip_model"], window_ms, max_windows, pool_size)
            return F3CLIPFeatureExtractor(f3, clip)
        return f3
    if backend == "voxel":
        return VoxelFeatureExtractor(window_ms, max_windows, pool_size)
    if backend == "event-clip":
        events = EventVoxelExtractor(
            device, window_ms, max_windows, pool_size, config.get("event_time_bins", 20),
        )
        clip = CLIPFeatureExtractor(device, config["clip_model"], window_ms, max_windows, pool_size)
        return EventCLIPFeatureExtractor(events, clip)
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
    if isinstance(extractor, F3CLIPFeatureExtractor):
        extractor = extractor.f3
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
    if backend in ("f3-clip", "event-clip") and not config.get("clip_feature_dim"):
        raise ValueError("Fused CLIP adapters require clip_feature_dim")
    keys = (
        "feature_dim", "lm_hidden_size", "max_windows", "pool_size",
        "adapter_hidden_size", "attention_heads", "transformer_layers",
    )
    adapter_config = {key: config[key] for key in keys}
    if backend == "event-clip" and (
        config.get("adapter_variant") != "resampler"
        or config.get("resampler_architecture") != "spatial_downsample"
    ):
        raise ValueError("Event-CLIP requires the spatial_downsample resampler")
    if backend in ("f3", "f3-clip", "clip", "event-clip"):
        variant = config.get("adapter_variant", "standard")
        if backend == "clip" and variant == "resampler":
            adapter_config["feature_dim"] = 0
        elif backend == "clip":
            return CLIPAdapter(
                config["feature_dim"], config["lm_hidden_size"], config["adapter_hidden_size"]
            )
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
                input_size=(
                    tuple(config["f3_input_size"]) if config.get("f3_input_size")
                    else tuple(config["event_voxel_size"]) if config.get("event_voxel_size") else None
                ),
                gradient_checkpointing=config.get("gradient_checkpointing", False),
                clip_feature_dim=(config["feature_dim"] if backend == "clip"
                                  else config.get("clip_feature_dim", 0)),
                clip_num_patches=config.get("clip_num_patches", 49),
            )
        raise ValueError(f"Unknown F3 adapter variant: {variant!r}")
    if backend == "voxel":
        return VoxelAdapter(**adapter_config)
    raise ValueError(f"Unknown event encoder: {backend!r}")
