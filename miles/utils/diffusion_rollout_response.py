"""Parse sglang-diffusion ``POST /rollout/generate`` JSON into :class:`~miles.utils.types.Sample`."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import msgpack
import ray
import torch

from miles.core.contracts.model import MediaArtifact, StreamLayoutSpec
from miles.plugins.media.layouts import (
    RawTensorLayout,
    VisualCFHWLayout,
    generated_output_hw,
    generated_output_num_frames,
    normalize_visual_cfhw,
)
from miles.utils.output_store import StoredTensor, StoredTensorReader
from miles.utils.types import (
    CondKwargs,
    DenoisingEnv,
    DiTTrajectory,
    RolloutDebugTensors,
    RolloutStreamData,
    Sample,
    decode_tensor,
)

__all__ = [
    "apply_rollout_image_response",
    "generated_output_hw",
    "generated_output_num_frames",
    "check_generated_resolution",
    "RolloutImageResponseParserActor",
]

def _default_deserialize_func(value: Any) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, dict) and value.get("__tensor__"):
        return decode_tensor(value["data"]).detach().cpu()
    raise TypeError(f"Cannot deserialize {type(value)}")


def _is_serialized_tensor(value: Any) -> bool:
    return isinstance(value, dict) and ("__tensor__" in value or "__store__" in value)


def _store_deserialize_func(ref, deserialize_func: Callable[[Any], torch.Tensor | None]):
    def deserialize(value: Any) -> torch.Tensor | StoredTensor | list[StoredTensor] | None:
        # A tensor with a step axis is stored one field per step
        if isinstance(value, list):
            return [deserialize(item) for item in value]
        if isinstance(value, dict) and "__store__" in value:
            return StoredTensor(ref, value["__store__"])
        return deserialize_func(value)

    return deserialize


def _deserialize_tree(value: Any, *, deserialize_func: Callable[[Any], Any]) -> Any:
    """Recursively deserialize arbitrary serialized tensor trees for extensible model CondPayload extras."""
    if _is_serialized_tensor(value):
        return deserialize_func(value)
    if isinstance(value, dict):
        return {k: _deserialize_tree(v, deserialize_func=deserialize_func) for k, v in value.items()}
    if isinstance(value, list):
        return [_deserialize_tree(v, deserialize_func=deserialize_func) for v in value]
    return value


def _normalize_generated_output(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Normalize a per-sample image/video to ``[C, F, H, W]``."""
    return normalize_visual_cfhw(tensor)


def read_generated_outputs(reader: StoredTensorReader, stored_outputs: list[StoredTensor]) -> list[torch.Tensor]:
    """Read stored outputs in one store read, in the ``[C, F, H, W]`` layout an inline output is parsed to."""
    return [_normalize_generated_output(tensor) for tensor in reader.read(stored_outputs)]


def _parse_tensor_or_list(
    value: Any,
    *,
    deserialize_func: Callable[[Any], torch.Tensor | None],
) -> list[torch.Tensor] | None:
    """Deserialize a field that may be a single serialized tensor or a list of them.

    sglang-diffusion models differ in what they put in cond_kwargs:
    - Qwen-Image etc.: ``encoder_hidden_states`` is a **list** of serialized tensors.
    - SD3: ``encoder_hidden_states`` / ``pooled_projections`` is a **single** serialized
      tensor (dict with ``__tensor__`` key), not a list.
    Both cases are normalised to ``list[Tensor]`` to match ``CondKwargs`` field types.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        # Single serialized tensor (SD3 and similar)
        return [deserialize_func(value)]
    # List of serialized tensors (Qwen-Image etc.)
    return [deserialize_func(x) for x in value]


_KNOWN_COND_KEYS = frozenset(
    {
        "txt_seq_lens",
        "freqs_cis",
        "img_shapes",
        "encoder_hidden_states",
        "context",
        "audio_encoder_hidden_states",
        "encoder_attention_mask",
        "encoder_hidden_states_mask",
        "audio_encoder_attention_mask",
        "pooled_projections",
        "h3_packed_layout",
        "h3_token_tags",
        "h3_reference_visual",
        "h3_reference_audio",
        "h3_reference_visual_timestep",
        "h3_reference_audio_timestep",
        "pos",
        "mask",
        "text_ids",
        "text_mask",
        "fps",
    }
)


def _parse_cond_kwargs(
    data: dict[str, Any] | None,
    *,
    deserialize_func: Callable[[Any], torch.Tensor | None],
) -> CondKwargs | None:
    if not data:
        return None
    extra = {
        key: _deserialize_tree(val, deserialize_func=deserialize_func)
        for key, val in data.items()
        if key not in _KNOWN_COND_KEYS
    }
    return CondKwargs(
        txt_seq_lens=data.get("txt_seq_lens"),
        freqs_cis=[deserialize_func(x) for x in data.get("freqs_cis", [])],
        img_shapes=data.get("img_shapes"),
        encoder_hidden_states=_parse_tensor_or_list(
            data.get("encoder_hidden_states") or data.get("context"),
            deserialize_func=deserialize_func,
        ),
        audio_encoder_hidden_states=_parse_tensor_or_list(
            data.get("audio_encoder_hidden_states"),
            deserialize_func=deserialize_func,
        ),
        # LTX-2 and Qwen-Image 2.1 emit the text key-padding mask under the generic encoder_hidden_states_mask key.
        encoder_attention_mask=_parse_tensor_or_list(
            data.get("encoder_attention_mask") or data.get("encoder_hidden_states_mask"),
            deserialize_func=deserialize_func,
        ),
        audio_encoder_attention_mask=_parse_tensor_or_list(
            data.get("audio_encoder_attention_mask"), deserialize_func=deserialize_func
        ),
        pooled_projections=_parse_tensor_or_list(data.get("pooled_projections"), deserialize_func=deserialize_func),
        h3_packed_layout=_parse_h3_packed_layout(data.get("h3_packed_layout"), deserialize_func=deserialize_func),
        h3_token_tags=_deserialize_optional_tensor(data.get("h3_token_tags"), deserialize_func=deserialize_func),
        h3_reference_visual=_deserialize_optional_tensor(
            data.get("h3_reference_visual"), deserialize_func=deserialize_func
        ),
        h3_reference_audio=_deserialize_optional_tensor(
            data.get("h3_reference_audio"), deserialize_func=deserialize_func
        ),
        h3_reference_visual_timestep=data.get("h3_reference_visual_timestep"),
        h3_reference_audio_timestep=data.get("h3_reference_audio_timestep"),
        pos=deserialize_func(data.get("pos")),
        mask=deserialize_func(data.get("mask")),
        text_ids=deserialize_func(data.get("text_ids")),
        text_mask=deserialize_func(data.get("text_mask")),
        fps=data.get("fps"),
        extra=extra,
    )


def _deserialize_optional_tensor(value, *, deserialize_func):
    if value is None:
        return None
    if _is_serialized_tensor(value):
        return deserialize_func(value)
    if isinstance(value, torch.Tensor):
        return value
    return value


def _parse_h3_packed_layout(value, *, deserialize_func):
    if value is None:
        return None
    if not isinstance(value, dict):
        return value
    out = {}
    for key, item in value.items():
        if _is_serialized_tensor(item):
            out[key] = deserialize_func(item)
        else:
            out[key] = item
    return out


def _parse_denoising_env(
    data: dict[str, Any] | None,
    *,
    deserialize_func: Callable[[Any], torch.Tensor | None],
) -> DenoisingEnv | None:
    if not data:
        return None
    return DenoisingEnv(
        image_kwargs=data.get("image_kwargs"),
        pos_cond_kwargs=_parse_cond_kwargs(data.get("pos_cond_kwargs"), deserialize_func=deserialize_func),
        neg_cond_kwargs=_parse_cond_kwargs(data.get("neg_cond_kwargs"), deserialize_func=deserialize_func),
        guidance=data.get("guidance"),
    )


def _parse_dit_trajectory(
    data: dict[str, Any] | None,
    *,
    deserialize_func: Callable[[Any], torch.Tensor | None],
) -> DiTTrajectory | None:
    if not data:
        return None
    return DiTTrajectory(
        latents=deserialize_func(data.get("latents")),
        timesteps=deserialize_func(data.get("timesteps")),
        sigmas=deserialize_func(data.get("sigmas")),
        latent_step_indices=deserialize_func(data.get("latent_step_indices")),
    )


def _parse_rollout_debug_tensors(
    data: dict[str, Any] | None,
    *,
    deserialize_func: Callable[[Any], torch.Tensor | None],
) -> RolloutDebugTensors | None:
    if not data:
        return None
    return RolloutDebugTensors(
        rollout_variance_noises=deserialize_func(data.get("rollout_variance_noises")),
        rollout_prev_sample_means=deserialize_func(data.get("rollout_prev_sample_means")),
        rollout_noise_std_devs=deserialize_func(data.get("rollout_noise_std_devs")),
        rollout_model_outputs=deserialize_func(data.get("rollout_model_outputs")),
    )


def check_generated_resolution(sample: Sample) -> None:
    """Fail if the rendered output shape disagrees with a strategy-drawn ``sample.height`` / ``width``."""
    VisualCFHWLayout().validate_shape(sample, sample.generated_output)


def _parse_extra_streams(
    data: dict[str, dict[str, Any]] | None,
    *,
    deserialize_func: Callable[[Any], torch.Tensor | None],
) -> dict[str, RolloutStreamData]:
    """The extra streams the engine rolled out; one that only carries its decoded output is left out."""
    # An engine without per-stream rollout settings echoes no rollout_sde_kernel.
    return {
        stream_name: RolloutStreamData(
            rollout_log_probs=deserialize_func(stream["rollout_log_probs"]),
            rollout_debug_tensors=_parse_rollout_debug_tensors(
                stream["rollout_debug_tensors"],
                deserialize_func=deserialize_func,
            ),
            dit_trajectory=_parse_dit_trajectory(stream["dit_trajectory"], deserialize_func=deserialize_func),
            rollout_sde_kernel=stream.get("rollout_sde_kernel"),
        )
        for stream_name, stream in (data or {}).items()
        if stream.get("rollout_log_probs") is not None
    }


def apply_rollout_image_response(
    sample: Sample,
    body: dict[str, Any],
    *,
    deserialize_func: Callable[[Any], torch.Tensor | None] = _default_deserialize_func,
    primary_stream: str = "visual",
    stream_layout_specs: dict[str, StreamLayoutSpec] | None = None,
) -> Sample:
    """Fill ``sample`` fields from one ``RolloutImageResponse``-shaped dict (per-sample tensors, no batch dim)."""
    sample.request_id = body.get("request_id") or sample.request_id
    if "prompt" in body:
        sample.prompt = str(body["prompt"])
    if "seed" in body:
        sample.seed = int(body["seed"])
    if (ref := body.get("output_store_ref")) is not None:
        from radix_transfer_plugins import StoreRef

        sample.rollout_store_ref = StoreRef.from_builtins(ref)
        deserialize_func = _store_deserialize_func(sample.rollout_store_ref, deserialize_func)

    layouts = stream_layout_specs or {}
    primary_layout = layouts.get(primary_stream)
    if primary_layout is None:
        primary_layout = VisualCFHWLayout() if primary_stream == "visual" else RawTensorLayout()

    generated_output = deserialize_func(body.get("generated_output"))
    # A stored output gets normalized where it is read (reward actor / media logging);
    # shape validation runs on both torch.Tensor and StoredTensor via .shape metadata.
    normalized_primary = (
        generated_output if isinstance(generated_output, StoredTensor) else primary_layout.normalize(generated_output)
    )
    sample.generated_output = normalized_primary if primary_stream == "visual" else None
    if normalized_primary is not None:
        sample.generated_media_by_stream[primary_stream] = MediaArtifact(data=normalized_primary)
    primary_layout.validate_shape(sample, normalized_primary)

    # Parse decoded media for every extra stream generically (audio, action, depth, ...).
    extra_streams_raw = body.get("extra_streams") or {}
    for stream_name, stream_body in extra_streams_raw.items():
        if not isinstance(stream_body, dict):
            continue
        raw_out = deserialize_func(stream_body.get("generated_output"))
        if raw_out is None:
            continue
        layout = layouts.get(stream_name, RawTensorLayout())
        norm_out = raw_out if isinstance(raw_out, StoredTensor) else layout.normalize(raw_out)
        meta = {
            k: v
            for k, v in stream_body.items()
            if k
            not in (
                "generated_output",
                "rollout_log_probs",
                "rollout_debug_tensors",
                "dit_trajectory",
                "rollout_sde_kernel",
            )
        }
        sample.generated_media_by_stream[stream_name] = MediaArtifact(data=norm_out, metadata=meta)

    audio_stream = extra_streams_raw.get("audio") or {}
    if "audio" in sample.generated_media_by_stream:
        sample.generated_audio = sample.generated_media_by_stream["audio"].data
        sample.audio_sample_rate = audio_stream.get("sample_rate")
    else:
        sample.generated_audio = None
        sample.audio_sample_rate = audio_stream.get("sample_rate")

    # Eval-mode rollout (rollout=False) sends no log_probs; train-mode always does.
    sample.rollout_log_probs = deserialize_func(body.get("rollout_log_probs"))
    sample.rollout_debug_tensors = _parse_rollout_debug_tensors(
        body.get("rollout_debug_tensors"),
        deserialize_func=deserialize_func,
    )
    sample.denoising_env = _parse_denoising_env(body.get("denoising_env"), deserialize_func=deserialize_func)
    sample.dit_trajectory = _parse_dit_trajectory(body.get("dit_trajectory"), deserialize_func=deserialize_func)
    sample.extra_streams = _parse_extra_streams(body.get("extra_streams"), deserialize_func=deserialize_func)

    if "inference_time_s" in body and body["inference_time_s"] is not None:
        sample.inference_time_s = float(body["inference_time_s"])
    if "peak_memory_mb" in body and body["peak_memory_mb"] is not None:
        sample.peak_memory_mb = float(body["peak_memory_mb"])
    return sample


@ray.remote(num_cpus=1)
class RolloutImageResponseParserActor:
    def __init__(
        self,
        primary_stream: str = "visual",
        stream_layout_specs: dict[str, StreamLayoutSpec] | None = None,
    ) -> None:
        import httpx

        self._primary_stream = primary_stream
        self._stream_layout_specs = stream_layout_specs
        # Keep-alive off: a pooled connection reused as the server's 5s idle timeout fires dies mid-read
        self._client = httpx.Client(limits=httpx.Limits(max_keepalive_connections=0), timeout=httpx.Timeout(None))

    def apply_raw(self, samples: list[Sample], raw: bytes) -> list[Sample]:
        bodies = msgpack.unpackb(raw, raw=False)
        return [
            apply_rollout_image_response(
                s,
                b,
                primary_stream=self._primary_stream,
                stream_layout_specs=self._stream_layout_specs,
            )
            for s, b in zip(samples, bodies, strict=True)
        ]

    def fetch_and_apply(
        self, samples: list[Sample], router_url: str, payload: dict, max_retries: int = 60
    ) -> list[Sample]:
        """Fetch the rollout response straight from an engine and parse it in this process."""
        for attempt in range(max_retries):
            try:
                picked = self._client.get(f"{router_url}/pick_worker_for_request")
                picked.raise_for_status()
                worker = picked.json()["url"]
                try:
                    response = self._client.post(f"{worker}/rollout/generate", json=payload)
                    response.raise_for_status()
                finally:
                    try:
                        self._client.post(f"{router_url}/worker_finish_request", params={"url": worker})
                    except Exception:
                        pass  # a lost ack costs one count; failing the request costs the sample
                break
            except Exception:
                if attempt + 1 >= max_retries:
                    raise
                time.sleep(1)
        bodies = msgpack.unpackb(response.content, raw=False)
        return [
            apply_rollout_image_response(
                s,
                b,
                primary_stream=self._primary_stream,
                stream_layout_specs=self._stream_layout_specs,
            )
            for s, b in zip(samples, bodies, strict=True)
        ]
