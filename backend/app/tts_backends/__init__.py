"""Factory for selecting the appropriate Qwen3-TTS inference backend."""

import os
import platform
from typing import Optional

from .base import BaseQwenTTSBackend


def create_tts_backend(backend_override: Optional[str] = None) -> BaseQwenTTSBackend:
    """Select TTS backend based on override, TTS_BACKEND env var, or host platform.

    - TTS_BACKEND=mlx  -> macOS Apple Silicon (mlx-audio)
    - TTS_BACKEND=cuda -> Windows / Linux NVIDIA CUDA (qwen-tts PyTorch)
    - TTS_BACKEND=api  -> Cloud TTS API (OpenAI /v1/audio/speech or DashScope Qwen-TTS)
    - TTS_BACKEND=auto -> macOS arm64 uses mlx, otherwise cuda
    """
    raw = backend_override if backend_override is not None else os.getenv("TTS_BACKEND", "auto")
    choice = (raw or "auto").strip().lower()
    if choice == "auto":
        is_apple_silicon = platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
        choice = "mlx" if is_apple_silicon else "cuda"

    if choice == "mlx":
        from .mlx_backend import MLXQwenTTSBackend
        return MLXQwenTTSBackend()
    if choice == "cuda":
        from .cuda_backend import CudaQwenTTSBackend
        return CudaQwenTTSBackend()
    if choice == "api":
        from .api_backend import ApiQwenTTSBackend
        return ApiQwenTTSBackend()

    raise ValueError(f"Unsupported TTS_BACKEND={choice!r}. Expected 'auto', 'mlx', 'cuda', or 'api'.")
