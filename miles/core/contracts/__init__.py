"""Pure data contracts and plugin protocols for miles_diffusion.

This package must import only stdlib and typing (never ray, sglang, diffusers,
peft, or torch.distributed) so plugin discovery is safe in CPU actors and
spawned sglang scheduler grandchildren.
"""

from .algorithm import (
    AlgorithmPlugin,
    GroupLossOutput,
    RoleCapabilities,
    RoleHooks,
    RolloutProducerPool,
    RolloutSpec,
    StagePredictions,
    StreamObjective,
    TrainerConfig,
)
from .metrics import (
    MetricReduce,
    num_frames_metric_key,
    resolution_metric_key,
    shape_metric_keys,
    sigma_bucket_key,
    step_metric_key,
)
from .model import CondPayload, EncoderPlugin, MediaArtifact, ModelFamilyPlugin, StreamLayoutSpec
from .reward import RewardPlugin
from .stream import RewardRoute, StreamGroup, StreamPlan, extract_group_reward

__all__ = [
    "AlgorithmPlugin",
    "CondPayload",
    "EncoderPlugin",
    "GroupLossOutput",
    "MediaArtifact",
    "MetricReduce",
    "ModelFamilyPlugin",
    "RewardPlugin",
    "RewardRoute",
    "RoleCapabilities",
    "RoleHooks",
    "RolloutProducerPool",
    "RolloutSpec",
    "StagePredictions",
    "StreamGroup",
    "StreamLayoutSpec",
    "StreamObjective",
    "StreamPlan",
    "TrainerConfig",
    "extract_group_reward",
    "num_frames_metric_key",
    "resolution_metric_key",
    "shape_metric_keys",
    "sigma_bucket_key",
    "step_metric_key",
]
