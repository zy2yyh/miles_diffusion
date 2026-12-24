"""Concrete per-stream layout specs and video/audio muxing helpers.

Placed under miles/plugins/media/ so miles/core/** carries zero modality literals
("visual", "audio") and zero ffmpeg/image-layout assumptions.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from miles.core.contracts.model import MediaArtifact, StreamLayoutSpec
from miles.utils.processing_utils import fhwc_to_cfhw

_IMAGE_CHANNEL_COUNTS = (1, 3, 4)


def _channel_ends(shape: Sequence[int]) -> tuple[bool, bool]:
    if len(shape) not in (3, 4):
        raise ValueError(f"generated_output must be CHW/HWC or CFHW/FHWC, got shape {tuple(shape)}")
    first_is_channel = shape[0] in _IMAGE_CHANNEL_COUNTS
    last_is_channel = shape[-1] in _IMAGE_CHANNEL_COUNTS
    if first_is_channel and last_is_channel:
        raise ValueError(
            "generated_output layout is ambiguous because both the first and last "
            f"dimensions look like channels: {tuple(shape)}"
        )
    if not (first_is_channel or last_is_channel):
        raise ValueError(
            "generated_output has no recognizable channel dimension; expected "
            f"1, 3, or 4 channels, got shape {tuple(shape)}"
        )
    return first_is_channel, last_is_channel


def generated_output_num_frames(shape: Sequence[int]) -> int:
    """Return the frame count of a CHW/HWC (one frame) or CFHW/FHWC output shape."""
    first_is_channel, _ = _channel_ends(shape)
    if len(shape) == 3:
        return 1
    return int(shape[1] if first_is_channel else shape[0])


def generated_output_hw(shape: Sequence[int]) -> tuple[int, int]:
    """Return ``(height, width)`` for a CHW/HWC or CFHW/FHWC output shape."""
    _, last_is_channel = _channel_ends(shape)
    height, width = shape[-3:-1] if last_is_channel else shape[-2:]
    return int(height), int(width)


def normalize_visual_cfhw(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Normalize a per-sample image/video tensor to ``[C, F, H, W]``."""
    if tensor is None:
        return None
    first_is_channel, _ = _channel_ends(tensor.shape)
    if first_is_channel:
        canonical = tensor.unsqueeze(1) if tensor.ndim == 3 else tensor
    else:
        fhwc = tensor.unsqueeze(0) if tensor.ndim == 3 else tensor
        canonical = fhwc_to_cfhw(fhwc)
    return canonical.contiguous()


class VisualCFHWLayout(StreamLayoutSpec):
    """Image/video layout spec normalizing CHW/HWC/CFHW/FHWC tensors to [C, F, H, W]."""

    def normalize(self, tensor: torch.Tensor | None) -> torch.Tensor | None:
        return normalize_visual_cfhw(tensor)

    def validate_shape(self, sample, tensor: torch.Tensor | None) -> None:
        if sample.height is None or sample.width is None or tensor is None:
            return
        height, width = generated_output_hw(tensor.shape)
        if (height, width) != (sample.height, sample.width):
            raise ValueError(
                f"rollout returned a {height}x{width} sample for a {sample.height}x{sample.width} "
                f"request (prompt {str(sample.prompt)[:60]!r}); the shape strategy and the engine disagree"
            )

    def is_renderable_media(self) -> bool:
        return True


class RawWaveformLayout(StreamLayoutSpec):
    """Audio waveform layout spec: passthrough tensor without spatial layout assumptions."""

    def normalize(self, tensor: torch.Tensor | None) -> torch.Tensor | None:
        return tensor


class RawTensorLayout(StreamLayoutSpec):
    """Generic tensor layout spec for non-visual/non-audio modalities (e.g. robotics actions, depth)."""

    def normalize(self, tensor: torch.Tensor | None) -> torch.Tensor | None:
        return tensor


def default_av_layouts(primary_stream: str = "visual") -> dict[str, StreamLayoutSpec]:
    """Default layout spec mapping for visual + audio diffusion families."""
    return {
        primary_stream: VisualCFHWLayout() if primary_stream == "visual" else RawTensorLayout(),
        "audio": RawWaveformLayout(),
    }


def _mux_audio(video_path: str, audio: torch.Tensor, sample_rate: int, path: str) -> None:
    import imageio_ffmpeg

    pcm = audio.float().clamp(-1, 1).t().contiguous().numpy().tobytes()
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-i",
            video_path,
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(audio.shape[0]),
            "-i",
            "pipe:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            path,
        ],
        input=pcm,
        check=True,
    )


def render_sample_media(artifacts: dict[str, MediaArtifact], stem: str, *, fps: float) -> str | None:
    """Render visual (with optional audio soundtrack) artifacts to ``stem.png`` or ``stem.mp4``."""
    import imageio

    visual_artifact = artifacts.get("visual")
    if visual_artifact is None or not isinstance(visual_artifact.data, torch.Tensor):
        return None
    tensor = visual_artifact.data
    if tensor.ndim != 4:
        return None

    arr = tensor.float().cpu().numpy()
    if arr.max() <= 1.0 + 1e-3:
        arr = arr * 255.0
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[1] == 1:
        path = f"{stem}.png"
        imageio.imwrite(path, arr[:, 0, :, :].transpose(1, 2, 0))
        return path

    path = f"{stem}.mp4"
    frames = [arr[:, f, :, :].transpose(1, 2, 0) for f in range(arr.shape[1])]
    audio_artifact = artifacts.get("audio")
    audio_tensor = audio_artifact.data if audio_artifact is not None and isinstance(audio_artifact.data, torch.Tensor) else None
    sample_rate = audio_artifact.metadata.get("sample_rate") if audio_artifact is not None else None
    if audio_tensor is not None and sample_rate is None:
        raise ValueError("audio artifact requires metadata['sample_rate'] to mux with video")
    video_path = path if audio_tensor is None else f"{stem}.video.mp4"
    imageio.mimsave(video_path, frames, fps=fps, codec="libx264", format="FFMPEG")
    if audio_tensor is not None:
        _mux_audio(video_path, audio_tensor, sample_rate, path)
        Path(video_path).unlink()
    return path
