"""Stream topology, grouping, and reward-routing contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class RewardRoute:
    """How a rewarded StreamGroup obtains its per-sample scalar reward."""

    rm_type: str | None = None
    custom_rm_path: str | None = None
    reward_key: str | None = None
    terms: tuple[tuple[str, float], ...] = ()
    group_name: str = ""


@dataclass(frozen=True)
class StreamGroup:
    """One optimization unit: a singleton physical stream (separate) or concatenated streams (flatten)."""

    name: str
    streams: tuple[str, ...]
    objective_name: str
    loss_weight: float = 1.0
    reward_route: RewardRoute = field(default_factory=RewardRoute)
    uses_rewards: bool = True
    element_weights: dict[str, float] | None = None


def extract_group_reward(
    reward: Any,
    group: StreamGroup,
    *,
    fallback_reward_key: str | None = None,
    multi_group: bool = False,
) -> float:
    """Extract the scalar reward for ``group`` from a sample's ``reward``."""
    if isinstance(reward, dict):
        if group.name in reward:
            return float(reward[group.name])
        if group.reward_route.reward_key and group.reward_route.reward_key in reward:
            return float(reward[group.reward_route.reward_key])
        if fallback_reward_key and fallback_reward_key in reward:
            return float(reward[fallback_reward_key])
        raise KeyError(
            f"Reward dict {sorted(reward)} has no score for stream group {group.name!r}"
        )
    if reward is None:
        raise ValueError(f"Sample has reward=None for stream group {group.name!r}")
    if multi_group:
        raise TypeError(
            f"Multi-group stream plan requires dict rewards, got scalar {type(reward).__name__} "
            f"for group {group.name!r}"
        )
    return float(reward)


@dataclass(frozen=True)
class StreamPlan:
    """Single-point resolved multi-stream plan separating forward input, supervision, reward routing, and KL."""

    mode: Literal["separate", "flatten"]
    all_streams: tuple[str, ...]
    supervised_streams: tuple[str, ...]
    groups: tuple[StreamGroup, ...]
    multi_group_filter_policy: str = "any_nonzero"
    requires_decoded_media: bool = False

    @property
    def primary_stream(self) -> str:
        return self.all_streams[0] if self.all_streams else ""

    @property
    def forward_extra_streams(self) -> tuple[str, ...]:
        return self.all_streams[1:] if len(self.all_streams) > 1 else ()

    @property
    def rewarded_groups(self) -> tuple[StreamGroup, ...]:
        return tuple(g for g in self.groups if g.uses_rewards)

    @property
    def group_by_name(self) -> dict[str, StreamGroup]:
        return {g.name: g for g in self.groups}

    def extract_group_reward(
        self, sample: Any, group_name: str, *, fallback_reward_key: str | None = None
    ) -> float:
        group = self.group_by_name[group_name]
        return extract_group_reward(
            sample.reward,
            group,
            fallback_reward_key=fallback_reward_key,
            multi_group=len(self.rewarded_groups) > 1,
        )
