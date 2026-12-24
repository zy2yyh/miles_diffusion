"""Reward plugin contract for arbitrary modality streams."""

from __future__ import annotations

import abc
from collections.abc import Sequence
from typing import Any


class RewardPlugin(abc.ABC):
    """Self-contained registration contract for one reward model."""

    name: str
    required_media: frozenset[str] = frozenset()
    supports_colocate: bool = True

    @classmethod
    def add_arguments(cls, group: Any) -> None:
        return None

    @classmethod
    def validate_args(cls, args: Any) -> None:
        return None

    @classmethod
    def is_colocated(cls, args: Any) -> bool:
        return False

    @classmethod
    def num_colocated_workers(cls, args: Any) -> int:
        return 0

    @classmethod
    def create_colocated_pool(cls, args: Any, placement_group: Any, slots: Any) -> Any | None:
        return None

    @classmethod
    @abc.abstractmethod
    async def score_batch(cls, args: Any, samples: Sequence[Any]) -> Sequence[float | dict[str, float]]:
        raise NotImplementedError
