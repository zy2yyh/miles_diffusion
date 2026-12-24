"""Unit tests for PR 2 core contracts: generic stream layout specs and Sample v1->v2 migration."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

import asyncio
import subprocess
import sys
import types
from dataclasses import dataclass

import pytest
import torch

from miles.core.contracts import (
    MediaArtifact,
    MetricReduce,
    RewardRoute,
    RoleCapabilities,
    StreamGroup,
    StreamPlan,
    extract_group_reward,
)
from miles.plugins.media.layouts import RawTensorLayout, RawWaveformLayout, VisualCFHWLayout, render_sample_media
from miles.rollout.rm_hub.core import AsyncRewardActorPool
from miles.rollout.rm_hub.pickscore import pickscore_rm
from miles.rollout.sglang_diffusion_rollout import release_generated_outputs
from miles.utils.diffusion_rollout_response import apply_rollout_image_response
from miles.utils.output_store import StoredTensor
from miles.utils.types import Sample


def _wire_tensor(t: torch.Tensor) -> dict:
    return {"__tensor__": True, "tensor": t}


def _wire_deserialize(value):
    if value is None:
        return None
    if isinstance(value, dict) and value.get("__tensor__"):
        return value["tensor"]
    raise TypeError(f"Cannot deserialize {type(value)}")


def test_sample_v1_to_v2_migration_and_round_trip():
    visual = torch.randn(3, 2, 4, 4)
    audio = torch.randn(2, 16)
    base = Sample(prompt="a dog barking").to_dict()
    base.pop("schema_version", None)
    base["generated_media_by_stream"] = None
    base["generated_output"] = visual
    base["generated_audio"] = audio
    base["audio_sample_rate"] = 24000

    migrated = Sample.from_dict(base)
    assert migrated.generated_media_by_stream["visual"].data is visual
    assert migrated.generated_media_by_stream["audio"].data is audio
    assert migrated.generated_media_by_stream["audio"].metadata["sample_rate"] == 24000
    gm = migrated.generated_media
    assert gm.get_stream("visual").data is visual
    assert gm.get_stream("audio").data is audio
    # GeneratedMedia must not alias mutable MediaArtifact instances on Sample.
    assert gm.streams["visual"] is not migrated.generated_media_by_stream["visual"]

    action = torch.randn(10, 7)
    migrated.generated_media_by_stream["action"] = MediaArtifact(data=action, metadata={"hz": 50})
    dumped = migrated.to_dict()
    assert dumped["schema_version"] == 2
    assert "action" in dumped["generated_media_by_stream"]

    reloaded = Sample.from_dict(dumped)
    assert reloaded.generated_media_by_stream["action"].data is action
    assert reloaded.generated_media_by_stream["action"].metadata == {"hz": 50}


def test_apply_rollout_response_parses_3rd_stream_action_and_cond_extra():
    action_tensor = torch.randn(8, 7)
    proprio_tensor = torch.randn(1, 14)
    nested_tensor = torch.ones(2, 3)
    sample = Sample(prompt="pick up the cup")
    response = {
        "generated_output": _wire_tensor(torch.zeros(3, 1, 8, 8)),
        "extra_streams": {
            "action": {
                "generated_output": _wire_tensor(action_tensor),
                "hz": 50,
            }
        },
        "denoising_env": {
            "pos_cond_kwargs": {
                "proprio": _wire_tensor(proprio_tensor),
                "nested": [_wire_tensor(nested_tensor), {"scalar": 42}],
            }
        },
    }
    layouts = {
        "visual": VisualCFHWLayout(),
        "audio": RawWaveformLayout(),
        "action": RawTensorLayout(),
    }
    apply_rollout_image_response(
        sample, response, deserialize_func=_wire_deserialize, stream_layout_specs=layouts
    )

    assert "action" in sample.generated_media_by_stream
    assert torch.equal(sample.generated_media_by_stream["action"].data, action_tensor)
    assert sample.generated_media_by_stream["action"].metadata == {"hz": 50}
    assert sample.generated_media.get_stream("action").data.shape == (8, 7)
    extra = sample.denoising_env.pos_cond_kwargs.extra
    assert torch.equal(extra["proprio"], proprio_tensor)
    assert torch.equal(extra["nested"][0], nested_tensor)
    assert extra["nested"][1]["scalar"] == 42


def test_apply_rollout_response_non_visual_primary_is_not_aliased_as_visual():
    action = torch.randn(12, 7)
    sample = Sample(prompt="grasp")
    apply_rollout_image_response(
        sample,
        {"generated_output": _wire_tensor(action)},
        deserialize_func=_wire_deserialize,
        primary_stream="action",
    )
    assert sample.generated_output is None
    assert "action" in sample.generated_media_by_stream
    assert sample.generated_media.visual is None
    assert "visual" not in sample.generated_media.streams
    assert torch.equal(sample.generated_media.get_stream("action").data, action)


def test_apply_rollout_response_validates_stored_tensor_resolution():
    @dataclass
    class _FieldSpec:
        name: str
        shape: tuple[int, ...]

    @dataclass
    class _Ref:
        key: str
        fields: tuple[_FieldSpec, ...]

    stored = StoredTensor(
        ref=_Ref(key="k0", fields=(_FieldSpec("generated_output.0", (3, 1, 672, 384)),)),
        field="generated_output.0",
    )
    sample = Sample(prompt="mismatch", height=384, width=672)
    with pytest.raises(ValueError, match="rollout returned a 672x384 sample for a 384x672 request"):
        apply_rollout_image_response(
            sample,
            {"generated_output": stored},
            deserialize_func=lambda v: v,
        )


def test_pickscore_inline_slicing_syncs_streams_visual(monkeypatch):
    full_video = torch.randn(3, 81, 16, 16)
    sample = Sample(prompt="cat")
    apply_rollout_image_response(
        sample,
        {"generated_output": _wire_tensor(full_video)},
        deserialize_func=_wire_deserialize,
    )
    sent_outputs = []

    class _FakePool:
        def __init__(self, args):
            self._required_media = frozenset({"visual"})
            self._requires_visual = True
            self._requires_audio = False
            self._name = "pickscore"

        async def score(self, outputs, prompts):
            for out in outputs:
                sent_outputs.append(AsyncRewardActorPool._only_required_fields(self, out))
            return [1.0] * len(outputs), 1

    monkeypatch.setattr("miles.rollout.rm_hub.pickscore.AsyncPickScorePool", _FakePool)
    args = types.SimpleNamespace(pickscore_num_frames=3)
    scores = asyncio.run(pickscore_rm(args, [sample]))
    assert scores == [1.0]
    assert sent_outputs[0].visual.shape == (3, 3, 16, 16)
    assert sent_outputs[0].streams["visual"].data.shape == (3, 3, 16, 16)
    assert sent_outputs[0].streams["visual"].data is sent_outputs[0].visual


def test_release_generated_outputs_deletes_3rd_stream_and_restores_media_streams(monkeypatch):
    @dataclass(frozen=True)
    class _FieldSpec:
        name: str
        shape: tuple[int, ...]

    @dataclass(frozen=True)
    class _Ref:
        key: str
        fields: tuple[_FieldSpec, ...]

    deleted_refs = []

    class _FakeStore:
        def delete_many(self, refs):
            deleted_refs.extend(refs)

    class _FakeReader:
        def read(self, items):
            return [torch.zeros(3, 1, 8, 8) for _ in items]

    def _fake_msgspec_replace(ref, *, fields):
        return _Ref(key=ref.key, fields=fields)

    monkeypatch.setattr(
        "miles.rollout.sglang_diffusion_rollout.msgspec.structs.replace", _fake_msgspec_replace
    )

    ref0 = _Ref(
        key="k0",
        fields=(
            _FieldSpec("generated_output.0", (3, 1, 8, 8)),
            _FieldSpec("action.0", (10, 7)),
        ),
    )
    ref1 = _Ref(key="k1", fields=(_FieldSpec("action.1", (10, 7)),))

    s0 = Sample(prompt="p0")
    s0.generated_output = StoredTensor(ref0, "generated_output.0")
    s0.generated_media_by_stream["visual"] = MediaArtifact(data=s0.generated_output)
    s0.generated_media_by_stream["action"] = MediaArtifact(data=StoredTensor(ref0, "action.0"))

    s1 = Sample(prompt="p1")
    s1.generated_media_by_stream["action"] = MediaArtifact(data=StoredTensor(ref1, "action.1"))

    state = types.SimpleNamespace(
        media_outputs_left=1,
        output_reader=_FakeReader(),
        output_store=_FakeStore(),
    )
    asyncio.run(release_generated_outputs(state, [s0, s1]))

    deleted_fields = {r.key: {f.name for f in r.fields} for r in deleted_refs}
    assert deleted_fields == {"k0": {"generated_output.0", "action.0"}, "k1": {"action.1"}}
    # s0 was kept for media logging: both legacy field and generated_media_by_stream["visual"] restored.
    assert isinstance(s0.generated_output, torch.Tensor)
    assert s0.generated_media_by_stream["visual"].data is s0.generated_output
    assert "action" not in s0.generated_media_by_stream
    # Round-trip through v2 to_dict/from_dict preserves generated_media_by_stream.
    reloaded = Sample.from_dict(s0.to_dict())
    assert reloaded.generated_media_by_stream["visual"].data is s0.generated_output
    # s1's 3rd-stream stored ref was cleared.
    assert s1.generated_media_by_stream == {}


def test_render_sample_media_rejects_audio_without_sample_rate(tmp_path):
    artifacts = {
        "visual": MediaArtifact(data=torch.zeros(3, 2, 8, 8)),
        "audio": MediaArtifact(data=torch.zeros(1, 16), metadata={}),
    }
    with pytest.raises(ValueError, match="sample_rate"):
        render_sample_media(artifacts, str(tmp_path / "clip"), fps=8.0)


def test_core_contracts_stdlib_only_and_semantics():
    code = (
        "import sys; "
        "import miles.core.contracts; "
        "heavy = [m for m in ('torch', 'ray', 'sglang', 'diffusers', 'peft', 'numpy') if m in sys.modules]; "
        "assert not heavy, f'Heavy imports found in miles.core: {heavy}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # RoleCapabilities.combine preserves permissive flags when every active objective allows them.
    allow = RoleCapabilities(allows_missing_stream_pred=True, needs_ema_pred=True)
    assert RoleCapabilities.combine([allow]).allows_missing_stream_pred is True
    assert RoleCapabilities.combine([allow, RoleCapabilities()]).allows_missing_stream_pred is False
    assert RoleCapabilities.combine([allow, RoleCapabilities()]).needs_ema_pred is True

    # StreamPlan & extract_group_reward.
    g_vis = StreamGroup(name="visual", streams=("visual",), objective_name="flow_grpo", reward_route=RewardRoute())
    g_aud = StreamGroup(name="audio", streams=("audio",), objective_name="flow_grpo", reward_route=RewardRoute())
    plan = StreamPlan(mode="separate", all_streams=("visual", "audio"), supervised_streams=("visual", "audio"), groups=(g_vis, g_aud))
    s = Sample(prompt="p", reward={"visual": 1.5, "audio": 0.25})
    assert plan.extract_group_reward(s, "visual") == 1.5
    assert plan.extract_group_reward(s, "audio") == 0.25
    assert extract_group_reward(2.0, g_vis, multi_group=False) == 2.0
    assert MetricReduce.MEAN.value == "mean"
