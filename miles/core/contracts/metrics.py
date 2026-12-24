"""Pure-stdlib metric reduction enum and key formatters (zero heavy imports)."""

from __future__ import annotations

from collections.abc import Collection
from enum import Enum
from typing import Any


class MetricReduce(Enum):
    MEAN = "mean"
    MAX = "max"
    REPLICATED = "replicated"


def step_metric_key(key: str, step_index: int) -> str:
    return f"{key}_step{step_index}"


def sigma_bucket_key(stream_name: str, bucket: int, num_buckets: int) -> str:
    """Deterministic per-stream sigma bucket key (works for any stream name)."""
    def edge(value: float) -> str:
        text = f"{value:g}"
        return text if "." in text else f"{value:.1f}"

    return f"loss_{stream_name}_sigma_{edge(bucket / num_buckets)}_{edge((bucket + 1) / num_buckets)}"


def resolution_metric_key(prefix: str, resolution: tuple[int, int]) -> str:
    height, width = resolution
    return f"{prefix}_res_{height}x{width}"


def num_frames_metric_key(prefix: str, num_frames: int) -> str:
    return f"{prefix}_frames_{num_frames}"


def shape_metric_keys(
    prefix: str,
    pair: dict[str, Any],
    *,
    resolutions: Collection[tuple[int, int]],
    num_frames: Collection[int],
) -> list[str]:
    keys = []
    if pair.get("resolution") in resolutions:
        keys.append(resolution_metric_key(prefix, pair["resolution"]))
    if pair.get("num_frames") in num_frames:
        keys.append(num_frames_metric_key(prefix, pair["num_frames"]))
    return keys
