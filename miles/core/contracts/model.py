"""Model family, encoder, and per-stream media artifact/layout contracts."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

# Mutable dict so output_store._map_stored_tensors can materialize StoredTensor entries in place.
CondPayload = dict[str, Any]


@dataclass
class MediaArtifact:
    """One stream's decoded media payload and metadata.

    Deliberately mutable (frozen=False) so output_store._map_stored_tensors can
    materialize StoredTensor entries in place.
    """

    data: Any
    metadata: dict[str, Any] = field(default_factory=dict)


class StreamLayoutSpec(abc.ABC):
    """Per-stream decoded-output layout normalization, shape validation, and renderability contract."""

    def normalize(self, tensor: Any) -> Any:
        return tensor

    def validate_shape(self, sample: Any, tensor: Any) -> None:
        return None

    def is_renderable_media(self) -> bool:
        return False


class EncoderPlugin(abc.ABC):
    """Frozen SFT encoder contract for a (model_family, task) pair."""

    @classmethod
    def validate_args(cls, args: Any) -> None:
        return None

    @classmethod
    def read_target_media(cls, sample: Any, args: Any) -> Any:
        raise NotImplementedError

    @classmethod
    @abc.abstractmethod
    def load_encoder(cls, args: Any, device: Any) -> Any:
        raise NotImplementedError

    @classmethod
    @abc.abstractmethod
    def encode_sample(cls, encoder: Any, sample: Any, media_clip: Any, generator: Any, args: Any) -> dict[str, Any]:
        raise NotImplementedError


class ModelFamilyPlugin(abc.ABC):
    """Self-contained registration contract for one model family."""

    family: str
    config_cls_path: str
    hf_ckpt_name_patterns: tuple[str, ...] = ()
    primary_stream: str = ""
    forward_extra_streams: tuple[str, ...] = ()
    hf_atomic_update_groups: tuple[Any, ...] = ()
    rollout_patch_groups: tuple[str, ...] = ()

    @classmethod
    def add_arguments(cls, group: Any) -> None:
        return None

    @classmethod
    def get_config_cls(cls) -> type:
        raise NotImplementedError

    @classmethod
    def get_fsdp_parallel_plan(cls) -> Any | None:
        return None

    @classmethod
    def get_stream_layout_specs(cls) -> dict[str, StreamLayoutSpec]:
        return {}

    @classmethod
    def render_sample_media(cls, artifacts: dict[str, MediaArtifact], stem: str, *, fps: float) -> str | None:
        return None

    @classmethod
    def get_sft_encoder(cls, task: str | None) -> Any | None:
        return None

    @classmethod
    def get_rollout_patch_appliers(cls) -> dict[str, Any]:
        return {}
