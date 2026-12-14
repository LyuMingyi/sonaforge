"""Cloud TTS API inference backend (OpenAI-compatible /v1/audio/speech & DashScope Qwen-TTS).

Activated when TTS_BACKEND=api (or via runtime settings override).
Allows running SONAFORGE with zero local GPU/VRAM usage and improved handling of
rare Chinese characters and polyphones via cloud TTS models.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import tempfile
import time
from math import gcd
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .base import BaseQwenTTSBackend

TARGET_SAMPLE_RATE = 24000

_DEFAULT_OPENAI_VOICES: dict[str, str] = {
    "narrator_yunjian": "onyx",
    "narrator_classic": "onyx",
    "narrator_suspense": "ash",
    "narrator_warm_female": "sage",
    "male_young_hero": "echo",
    "male_lively": "fable",
    "male_mature": "onyx",
    "male_sunny": "ballad",
    "male_cold_scholar": "echo",
    "male_villain": "ash",
    "female_gentle": "shimmer",
    "female_bright": "nova",
    "female_playful": "coral",
    "female_warm": "sage",
    "fallback_male": "alloy",
    "fallback_male_mature": "onyx",
    "fallback_female": "shimmer",
    "fallback_elder": "ash",
    "fallback_elder_female": "sage",
    "Uncle_Fu": "onyx",
    "Serena": "shimmer",
    "Vivian": "nova",
    "VoiceDesign": "echo",
}

_DEFAULT_DASHSCOPE_VOICES: dict[str, str] = {
    "narrator_yunjian": "Ethan",
    "narrator_classic": "Uncle_Fu",
    "narrator_suspense": "Marcus",
    "narrator_warm_female": "Serena",
    "male_young_hero": "Ryan",
    "male_lively": "Dylan",
    "male_mature": "Ethan",
    "male_sunny": "Dylan",
    "male_cold_scholar": "Ryan",
    "male_villain": "Marcus",
    "female_gentle": "Serena",
    "female_bright": "Vivian",
    "female_playful": "Sunny",
    "female_warm": "Chelsie",
    "fallback_male": "Ethan",
    "fallback_male_mature": "Marcus",
    "fallback_female": "Cherry",
    "fallback_elder": "Uncle_Fu",
    "fallback_elder_female": "Katerina",
    "Uncle_Fu": "Uncle_Fu",
    "Serena": "Serena",
    "Vivian": "Vivian",
    "VoiceDesign": "Ethan",
}


def _decode_audio_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV/FLAC/OGG in memory or fall back to ffmpeg (e.g. MP3/AAC), returning 24kHz mono float32."""
    if not data:
        raise RuntimeError("TTS API returned empty audio payload")

    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32")
    except Exception:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = Path(tmpdir) / "api_audio.bin"
            wav_path = Path(tmpdir) / "decoded.wav"
            raw_path.write_bytes(data)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(raw_path),
                    "-ar",
                    str(TARGET_SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            wav, sr = sf.read(str(wav_path), dtype="float32")

    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.flatten()

    sr = int(sr)
    if sr != TARGET_SAMPLE_RATE:
        g = gcd(TARGET_SAMPLE_RATE, sr)
        wav = resample_poly(wav, TARGET_SAMPLE_RATE // g, sr // g).astype(np.float32)
        sr = TARGET_SAMPLE_RATE

    return wav, sr


class ApiQwenTTSBackend(BaseQwenTTSBackend):
    """Cloud TTS adapter supporting OpenAI /v1/audio/speech and DashScope Qwen-TTS."""

    name = "api"

    def __init__(self):
        self.provider = (os.getenv("TTS_API_PROVIDER", "openai") or "openai").strip().lower()
        if self.provider not in ("openai", "dashscope"):
            raise ValueError(
                f"Unsupported TTS_API_PROVIDER={self.provider!r}. Expected 'openai' or 'dashscope'."
            )

        if self.provider == "dashscope":
            self.api_key = (
                os.getenv("TTS_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or ""
            ).strip()
            self.base_url = (
                os.getenv("TTS_API_BASE_URL")
                or "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
            ).strip()
            self.model = (os.getenv("TTS_API_MODEL") or "qwen3-tts-flash").strip()
        else:
            self.api_key = (
                os.getenv("TTS_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
            ).strip()
            self.base_url = (
                os.getenv("TTS_API_BASE_URL") or "https://api.openai.com/v1"
            ).strip()
            self.model = (os.getenv("TTS_API_MODEL") or "gpt-4o-mini-tts").strip()

        self.response_format = (os.getenv("TTS_API_RESPONSE_FORMAT", "wav") or "wav").strip().lower()
        self.timeout = float(os.getenv("TTS_API_TIMEOUT", "60") or "60")
        self.voice_map = self._load_voice_map()
        self._client = httpx.Client(timeout=self.timeout)

    @staticmethod
    def _load_voice_map() -> dict[str, str]:
        raw = (os.getenv("TTS_API_VOICE_MAP", "") or "").strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items() if v}
        except Exception as e:
            print(f"[TTS-API] Invalid TTS_API_VOICE_MAP JSON ignored: {e}")
        return {}

    def _resolve_voice(self, voice_id: Optional[str], speaker: str, instruct: str) -> str:
        if voice_id and voice_id in self.voice_map:
            return self.voice_map[voice_id]
        if speaker and speaker in self.voice_map:
            return self.voice_map[speaker]

        defaults = (
            _DEFAULT_DASHSCOPE_VOICES if self.provider == "dashscope" else _DEFAULT_OPENAI_VOICES
        )
        if voice_id and voice_id in defaults:
            return defaults[voice_id]
        if speaker and speaker in defaults:
            return defaults[speaker]

        is_female = any(k in (instruct or "") for k in ("女", "少女", "姑娘", "御姐", "慈祥"))
        if self.provider == "dashscope":
            return "Cherry" if is_female else "Ethan"
        return "nova" if is_female else "onyx"

    def _call_openai_speech(self, text: str, voice: str, instruct: str) -> bytes:
        endpoint = self.base_url.rstrip("/")
        if not endpoint.endswith("/audio/speech"):
            endpoint = f"{endpoint}/audio/speech"

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, object] = {
            "model": self.model,
            "input": text,
            "voice": voice,
            "response_format": self.response_format,
        }
        if instruct:
            payload["instructions"] = instruct

        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                if attempt > 0:
                    time.sleep(1.0 * attempt)
                resp = self._client.post(endpoint, headers=headers, json=payload)
                if resp.status_code in (400, 422) and "instructions" in payload and "instruction" in resp.text.lower():
                    payload.pop("instructions", None)
                    resp = self._client.post(endpoint, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                resp.raise_for_status()
                return resp.content
            except Exception as e:
                last_err = e
                print(f"[TTS-API:OpenAI] attempt {attempt + 1}/3 failed: {e}")
        raise RuntimeError(f"OpenAI TTS API failed after 3 attempts: {last_err}")

    def _call_dashscope_tts(self, text: str, voice: str, language: str) -> bytes:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "input": {
                "text": text,
                "voice": voice,
                "language_type": language or "Chinese",
            },
        }

        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                if attempt > 0:
                    time.sleep(1.0 * attempt)
                resp = self._client.post(self.base_url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                resp.raise_for_status()
                body = resp.json()
                audio_info = (body.get("output") or {}).get("audio") or {}
                if audio_info.get("data"):
                    return base64.b64decode(audio_info["data"])
                if audio_info.get("url"):
                    dl = self._client.get(audio_info["url"])
                    dl.raise_for_status()
                    return dl.content
                raise RuntimeError(f"Unexpected DashScope TTS response: {body}")
            except Exception as e:
                last_err = e
                print(f"[TTS-API:DashScope] attempt {attempt + 1}/3 failed: {e}")
        raise RuntimeError(f"DashScope TTS API failed after 3 attempts: {last_err}")

    def synthesize_for_preset(
        self,
        text: str,
        voice_id: Optional[str],
        speaker: str,
        language: str,
        instruct: str,
        seed: Optional[int] = None,
    ) -> tuple[np.ndarray, int]:
        del seed  # Cloud TTS endpoints do not expose deterministic RNG seeds
        if not self.api_key:
            raise RuntimeError(
                "TTS_BACKEND=api requires TTS_API_KEY (or OPENAI_API_KEY / DASHSCOPE_API_KEY)"
            )
        voice = self._resolve_voice(voice_id=voice_id, speaker=speaker, instruct=instruct)
        if self.provider == "dashscope":
            raw = self._call_dashscope_tts(text=text, voice=voice, language=language)
        else:
            raw = self._call_openai_speech(text=text, voice=voice, instruct=instruct)
        return _decode_audio_bytes(raw)

    def generate_custom_voice(
        self,
        text: str,
        speaker: str,
        language: str,
        instruct: str,
        seed: Optional[int] = None,
    ) -> tuple[np.ndarray, int]:
        return self.synthesize_for_preset(
            text=text,
            voice_id=None,
            speaker=speaker,
            language=language,
            instruct=instruct,
            seed=seed,
        )

    def generate_voice_design(
        self,
        text: str,
        language: str,
        instruct: str,
        seed: Optional[int] = None,
    ) -> tuple[np.ndarray, int]:
        return self.synthesize_for_preset(
            text=text,
            voice_id=None,
            speaker="VoiceDesign",
            language=language,
            instruct=instruct,
            seed=seed,
        )
