"""Minimal decord stub for image-only inference on environments without decord.

This module only satisfies import-time checks used by LocateAnything's processor.
Video decoding is intentionally unsupported in this stub.
"""

__version__ = "0.0.0-stub"


class VideoReader:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "decord is not installed in this environment. "
            "Video input is unsupported in stub mode; use image inputs only."
        )
