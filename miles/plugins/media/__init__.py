"""Concrete per-stream layout specs and sample rendering helpers outside miles/core/."""

from .layouts import (
    RawTensorLayout,
    RawWaveformLayout,
    VisualCFHWLayout,
    default_av_layouts,
    generated_output_hw,
    generated_output_num_frames,
    normalize_visual_cfhw,
    render_sample_media,
)

__all__ = [
    "RawTensorLayout",
    "RawWaveformLayout",
    "VisualCFHWLayout",
    "default_av_layouts",
    "generated_output_hw",
    "generated_output_num_frames",
    "normalize_visual_cfhw",
    "render_sample_media",
]
