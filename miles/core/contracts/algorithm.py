"""Algorithm, StreamObjective, RoleHooks, and multi-role trainer contracts."""

from __future__ import annotations

import abc
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .stream import StreamGroup, StreamPlan


@dataclass(frozen=True)
class TrainerConfig:
    """One trainer group's role, argument overrides, and weight-sync ownership."""

    role: str
    overrides: dict[str, Any] = field(default_factory=dict)
    syncs_weights_to_rollout: bool = True


@dataclass(frozen=True)
class RoleCapabilities:
    """Declarative stage and loop capabilities consumed by the FSDP trunk."""

    needs_ema_pred: bool = False
    allows_ref_pred: bool = True
    needs_pre_update_pass: bool = False
    requires_sample_aligned_windows: bool = False
    allows_missing_stream_pred: bool = False

    def union(self, other: RoleCapabilities) -> RoleCapabilities:
        """Combine two active objectives' capabilities (strictest intersection on permissive flags)."""
        return RoleCapabilities(
            needs_ema_pred=self.needs_ema_pred or other.needs_ema_pred,
            allows_ref_pred=self.allows_ref_pred and other.allows_ref_pred,
            needs_pre_update_pass=self.needs_pre_update_pass or other.needs_pre_update_pass,
            requires_sample_aligned_windows=self.requires_sample_aligned_windows
            or other.requires_sample_aligned_windows,
            allows_missing_stream_pred=self.allows_missing_stream_pred and other.allows_missing_stream_pred,
        )

    @classmethod
    def combine(cls, caps: tuple[RoleCapabilities, ...] | list[RoleCapabilities]) -> RoleCapabilities:
        """Combine one or more active objectives' capabilities without a mismatched default identity."""
        items = tuple(caps)
        if not items:
            return cls()
        result = items[0]
        for cap in items[1:]:
            result = result.union(cap)
        return result


@dataclass(frozen=True)
class StagePredictions:
    """Flat stage predictions produced by the FSDP trunk."""

    new_pred: dict[str, Any]
    old_pred: dict[str, Any] | None = None
    ref_pred: dict[str, Any] | None = None
    teacher_pred: dict[str, Any] | None = None
    teacher_batch: Any | None = None
    actor_forward_pred: dict[str, Any] | None = None
    actor_forward_batch: Any | None = None


@dataclass(frozen=True)
class GroupLossOutput:
    """Return contract of one StreamObjective.compute_group_loss call."""

    loss_sum: Any
    per_pair_loss: Any


class RolloutProducerPool(abc.ABC):
    """Lifecycle contract for optional rollout-side producer pools (e.g. SftEncodePool)."""

    train_in_flight: list[Any] | None = None


@dataclass(frozen=True)
class RolloutSpec:
    """Algorithm's rollout-side conversion and optional producer pool."""

    convert_pairs_fn: Callable[..., dict[str, Any]] | None = None
    full_convert_fn: Callable[..., dict[str, Any]] | None = None
    default_rollout_fn_path: str | None = None
    producer_pool_cls: type | None = None
    labels_rollout_shape: bool = False
    known_pairs_per_sample: Callable[[Any], int | None] | None = None


class StreamObjective(abc.ABC):
    """Pure single-logical-stream objective kernel.

    Implementing compute_group_loss once automatically supports both separate
    per-stream RL and flattened single-stream RL via LogicalStreamView.
    """

    name: str
    batch_signature: str
    uses_rewards: bool = True
    required_capabilities: RoleCapabilities = RoleCapabilities()

    @classmethod
    @abc.abstractmethod
    def compute_group_loss(
        cls,
        ctx: Any,
        group: StreamGroup,
        view: Any,
        physical_state: dict[str, Any],
        advantage: Any | None,
        metrics: Any,
        *,
        metric_suffix: str,
    ) -> GroupLossOutput:
        raise NotImplementedError

    @classmethod
    def metric_schema(cls, args: Any, group: StreamGroup, *, multi_group: bool) -> dict[str, Any]:
        return {}


@dataclass(frozen=True)
class RoleHooks:
    """Hooks executed by one trainer role across a rollout."""

    prepare: Callable[..., Any]
    capabilities: RoleCapabilities = field(default_factory=RoleCapabilities)
    resolve_group_objective: Callable[[StreamGroup], type[StreamObjective]] | None = None
    prepare_physical_state: Callable[..., dict[str, Any]] | None = None
    compute_kl_loss: Callable[..., dict[str, Any]] | None = None
    finalize_loss_and_metrics: Callable[..., Any] | None = None
    after_groups: Callable[..., None] | None = None
    on_pre_update_batch: Callable[..., None] | None = None
    train_input: Callable[[Any, list], list] | None = None
    train_output: Callable[[Any, list, list], Any] | None = None
    # Legacy/custom_loss full-formula escape hatch.
    formula: Callable[..., Any] | None = None


class AlgorithmPlugin(abc.ABC):
    """Self-contained registration contract for one training algorithm."""

    name: str
    batch_signature: str
    default_objective_name: str
    supports_async_overlap: bool = False
    supports_length_balanced_microbatches: bool = False

    @classmethod
    def add_arguments(cls, group: Any) -> None:
        return None

    @classmethod
    def set_defaults(cls, args: Any) -> None:
        return None

    @classmethod
    def validate_args(cls, args: Any, stream_plan: StreamPlan) -> None:
        return None

    @classmethod
    def trainer_configs(cls, args: Any) -> list[TrainerConfig]:
        return [TrainerConfig(role="actor", syncs_weights_to_rollout=True)]

    @classmethod
    def rollout_spec(cls, args: Any) -> RolloutSpec:
        return RolloutSpec()

    @classmethod
    @abc.abstractmethod
    def role_hooks(cls, args: Any, role: str, stream_plan: StreamPlan) -> RoleHooks:
        raise NotImplementedError

    @classmethod
    def metric_schema(cls, args: Any, role: str, stream_plan: StreamPlan) -> dict[str, Any]:
        return {}
