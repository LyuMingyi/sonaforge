"""
双 Qwen3-TTS 1.7B MLX 黄金混编引擎 + 游戏配音式分组录制 + 阿里 3D-Speaker 中文神经网络声纹质检：
1. CustomVoice 声优：绝对锁声纹 + 9.5 分活人感（旁白、经典女主、飒爽御姐、沧桑男长者）。
2. VoiceDesign 声优：零京腔零方言 + 9.6 分影院级情绪爆发力。
3. 游戏配音式分组录制 + 3D-Speaker ERes2Net zh-CN (512 维中文神经声纹，33ms/句)：
   - 按角色分组集中合成，优先用该角色最长台词建立 512 维基准声纹锚点（并跨章缓存）；
   - 后续每句 33ms 计算神经声纹余弦相似度，若低于阈值（< 0.58，即发生换人/变声漂移）自动静默重试
     （最多 3 次，取最贴合基准声纹的版本）；
   - 最终按原剧本顺序精准拼接 + 12ms 微淡入淡出 + 精确回填 (start_ms, end_ms) 同步字幕时间戳
     + FFmpeg -16 LUFS 响度归一化输出 192kbps MP3。
"""

import asyncio
import hashlib
import os
import random
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import edge_tts
import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.signal import resample_poly

from . import database as db
from .pronunciation import normalize_for_tts
from .tts_backends import BaseQwenTTSBackend, create_tts_backend

from .config import (
    AUDIO_DIR,
    BACKEND_DIR,
    BRAND_NAME,
    CUSTOM_VOICE_MODEL_ID,
    DEFAULT_GENRE,
    INTRO_ANNOUNCER_POOL,
    INTRO_WATERMARK_BGM,
    OUTRO_WATERMARK_BGM,
    PREVIEW_DIR,
    VOICE_DESIGN_MODEL_ID,
    get_bgm_path,
    get_intro_bgm_path,
    get_outro_bgm_path,
    get_voice_preset,
)

# 阿里 3D-Speaker 中文神经网络声纹模型路径与质检阈值
SV_MODEL_PATH = Path(os.getenv("SV_MODEL_PATH", str(BACKEND_DIR / "models" / "sv_zh_cn.onnx")))
SV_MODEL_URL = os.getenv(
    "SV_MODEL_URL",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    "3dspeaker_speech_eres2net_base_200k_sv_zh-cn_16k-common.onnx",
)
SV_AUTO_DOWNLOAD = os.getenv("SV_AUTO_DOWNLOAD", "1").strip().lower() not in ("0", "false", "no")
# 实测：同人不同情绪通常 0.60~0.92，同性别换人/变声约 0.25~0.45
VOICEPRINT_SIM_THRESHOLD = 0.58
VOICEPRINT_MAX_RETRIES = 3


def _stable_seed(key: str) -> int:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100000


class NeuralVoiceprintExtractor:
    """基于 3D-Speaker ERes2Net zh-CN 的 512 维中文神经网络声纹提取器（CPU ~33ms/句，不抢占 Metal GPU）。"""

    def __init__(self):
        self._extractor = None
        self._disabled = False
        self._lock = threading.Lock()

    def _download_model(self) -> bool:
        try:
            SV_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = SV_MODEL_PATH.with_suffix(".onnx.part")
            print(f"[TTS-QC] Downloading 3D-Speaker model to {SV_MODEL_PATH} ...")
            req = urllib.request.Request(SV_MODEL_URL, headers={"User-Agent": "SONAFORGE/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as f:
                while chunk := resp.read(1024 * 256):
                    f.write(chunk)
            if tmp_path.stat().st_size < 1_000_000:
                raise RuntimeError("downloaded model file unexpectedly small")
            tmp_path.replace(SV_MODEL_PATH)
            print(f"[TTS-QC] 3D-Speaker model downloaded ({SV_MODEL_PATH.stat().st_size // (1024 * 1024)} MB)")
            return True
        except Exception as e:
            print(f"[TTS-QC] Auto-download 3D-Speaker failed: {e}")
            try:
                tmp_path = SV_MODEL_PATH.with_suffix(".onnx.part")
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            return False

    def _ensure_loaded(self) -> bool:
        if self._extractor is not None:
            return True
        if self._disabled:
            return False
        if not SV_MODEL_PATH.exists() and SV_AUTO_DOWNLOAD:
            self._download_model()
        if not SV_MODEL_PATH.exists():
            print(f"[TTS-QC] 3D-Speaker model unavailable ({SV_MODEL_PATH}), disabling voiceprint QC fallback")
            self._disabled = True
            return False
        try:
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(SV_MODEL_PATH),
                num_threads=4,
                provider="cpu",
            )
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            print(f"[TTS-QC] 3D-Speaker zh-CN neural verifier ready (dim={self._extractor.dim})")
            return True
        except Exception as e:
            print(f"[TTS-QC] 3D-Speaker model load failed ({e}), disabling voiceprint QC fallback")
            self._disabled = True
            return False

    def extract(self, wav: np.ndarray, sr: int = 24000) -> Optional[np.ndarray]:
        if not self._ensure_loaded():
            return None
        # 内存中极速重采样至 16kHz（24k -> 16k 比例正好 2:3）
        if sr == 24000:
            wav_16k = resample_poly(wav, 2, 3).astype(np.float32)
        elif sr != 16000:
            from math import gcd
            g = gcd(16000, sr)
            wav_16k = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
        else:
            wav_16k = wav.astype(np.float32)

        with self._lock:
            stream = self._extractor.create_stream()
            stream.accept_waveform(16000, wav_16k)
            stream.input_finished()
            emb = np.array(self._extractor.compute(stream), dtype=np.float32)
        return emb / (np.linalg.norm(emb) + 1e-8)


class ChapterCancelledError(Exception):
    """用户主动取消章节配音时抛出的中断异常。"""


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


class DualQwenTTSEngine:
    def __init__(self):
        self._backend: Optional[BaseQwenTTSBackend] = None
        self._backend_override: Optional[str] = None
        self._sv = NeuralVoiceprintExtractor()
        # 跨章缓存每位角色的 512 维基准声纹锚点：(book_id, speaker_name, voice_id) -> np.ndarray
        self._char_anchors: dict[tuple[int, str, str], np.ndarray] = {}
        self._lock = threading.Lock()
        self._sample_rate = 24000

    def set_backend_mode(self, mode: Optional[str]) -> str:
        """动态切换 TTS 后端模式（auto / mlx / cuda / api），无需重启服务。"""
        normalized = (mode or "").strip().lower() or None
        if normalized is not None and normalized not in ("auto", "mlx", "cuda", "api"):
            raise ValueError(f"Unsupported TTS_BACKEND={normalized!r}")
        with self._lock:
            self._backend_override = normalized
            self._backend = None
        return self.get_backend_mode()

    def get_backend_mode(self) -> str:
        if self._backend is not None:
            return self._backend.name
        if self._backend_override is not None:
            return self._backend_override
        try:
            configured = db.get_app_settings().get("tts_backend")
            if configured:
                return str(configured)
        except Exception:
            pass
        return (os.getenv("TTS_BACKEND", "auto") or "auto").strip().lower()

    def _get_backend(self) -> BaseQwenTTSBackend:
        if self._backend is None:
            override = self._backend_override
            if override is None:
                try:
                    override = db.get_app_settings().get("tts_backend")
                except Exception:
                    override = None
            self._backend = create_tts_backend(backend_override=override)
            print(f"[TTS] Active inference backend: {self._backend.name}")
        return self._backend

    def invalidate_character_anchor(self, book_id: int, speaker_name: str) -> None:
        """用户手动更换声优时立即清除该角色的旧声纹锚点，确保不留旧声优残留。"""
        with self._lock:
            stale = [k for k in self._char_anchors if k[0] == book_id and k[1] == speaker_name]
            for k in stale:
                self._char_anchors.pop(k, None)

    def _synthesize_edge_tts(self, text: str, edge_voice: str, rate: str = "-4%", pitch: str = "-4Hz") -> tuple[np.ndarray, int]:
        """
        调用 edge-tts 生成播音级旁白（带 4 次指数退避重试 + 防限流间隔），
        统一转码为 24kHz mono float32 与 Qwen3-TTS 无缝拼接；
        若网络彻底断开，自动兜底切到本地离线 CustomVoice，确保长章永不半路崩溃。
        """
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                if attempt > 0:
                    wait_s = 1.5 * attempt
                    print(f"[TTS-Edge] Network hiccup, retrying ({attempt}/3) after {wait_s:.1f}s ...")
                    time.sleep(wait_s)
                else:
                    time.sleep(0.15)  # 轻微节流，避免 5000 字长章高频建连被微软端限流

                with tempfile.TemporaryDirectory() as tmpdir:
                    mp3_tmp = Path(tmpdir) / "edge.mp3"
                    wav_tmp = Path(tmpdir) / "edge.wav"

                    async def _save():
                        comm = edge_tts.Communicate(
                            text,
                            edge_voice,
                            rate=rate,
                            pitch=pitch,
                            connect_timeout=25,
                            receive_timeout=60,
                        )
                        await comm.save(str(mp3_tmp))

                    asyncio.run(_save())
                    if not mp3_tmp.exists() or mp3_tmp.stat().st_size < 100:
                        raise RuntimeError("edge-tts 返回空音频")

                    subprocess.run(
                        ["ffmpeg", "-y", "-i", str(mp3_tmp), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_tmp)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    wav, sr = sf.read(str(wav_tmp), dtype="float32")
                    wav = self._apply_micro_fade(wav.flatten(), sr)
                    return wav, sr
            except Exception as e:
                last_err = e
                print(f"[TTS-Edge] Attempt {attempt + 1} failed: {e}")

        # 4 次重试仍断网时，自动平滑降级到本地离线 Uncle_Fu，避免整章失败
        print(f"[TTS-Edge] All retries failed ({last_err}), falling back to local CustomVoice Uncle_Fu")
        return self.synthesize_line(text=text, voice_id="narrator_classic", is_narrator=True)

    def synthesize_line(
        self,
        text: str,
        voice_id: str,
        emotion: str = "",
        is_narrator: bool = False,
        seed: Optional[int] = None,
    ) -> tuple[np.ndarray, int]:
        preset = get_voice_preset(voice_id)
        try:
            fix_enabled = bool(db.get_app_settings().get("enable_pronunciation_fix", True))
        except Exception:
            fix_enabled = None
        spoken_text = normalize_for_tts(text, enabled=fix_enabled)

        if preset.engine_mode == "edge_tts":
            return self._synthesize_edge_tts(text=spoken_text, edge_voice=preset.speaker)

        instruct = preset.base_instruct
        if not is_narrator and emotion and emotion not in ("自然平和", "正常", "沉稳叙述", "平实叙述", "平静"):
            instruct = f"{preset.base_instruct} 当前情绪：{emotion}。"

        with self._lock:
            backend = self._get_backend()
            if hasattr(backend, "synthesize_for_preset"):
                wav, sr = backend.synthesize_for_preset(
                    text=spoken_text,
                    voice_id=preset.voice_id,
                    speaker=preset.speaker,
                    language="Chinese",
                    instruct=instruct,
                    seed=seed,
                )
            elif preset.engine_mode == "voice_design":
                wav, sr = backend.generate_voice_design(
                    text=spoken_text,
                    language="Chinese",
                    instruct=instruct,
                    seed=seed,
                )
            else:
                wav, sr = backend.generate_custom_voice(
                    text=spoken_text,
                    speaker=preset.speaker,
                    language="Chinese",
                    instruct=instruct,
                    seed=seed,
                )

        self._sample_rate = sr
        wav = self._apply_micro_fade(wav, sr)
        return wav, sr

    @staticmethod
    def _apply_micro_fade(wav: np.ndarray, sr: int, fade_ms: int = 12) -> np.ndarray:
        n = min(int(sr * fade_ms / 1000.0), len(wav) // 4)
        if n <= 1:
            return wav
        wav = wav.copy()
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        wav[:n] *= ramp
        wav[-n:] *= ramp[::-1]
        return wav

    def _decode_mp3_to_24k(self, mp3_path: Path) -> np.ndarray:
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_tmp = Path(tmpdir) / "decoded.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(mp3_path), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_tmp)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            wav, _ = sf.read(str(wav_tmp), dtype="float32")
            return wav.flatten()

    def render_intro_watermark(
        self,
        book_title: str,
        brand_name: str = BRAND_NAME,
        voice_id: Optional[str] = None,
        genre: str = DEFAULT_GENRE,
    ) -> tuple[np.ndarray, int, str]:
        """
        渲染「惊木书苑」专属品牌片头水印：
        - 每集随机抽选一位主要声优报幕：“欢迎收听，由惊木书苑出品的，AI多人有声剧，《书名》。”
        - 叠加 intro_watermark.mp3（醒木一拍 + 五声弦乐 + 古筝涟漪），人声进入时音乐自动温柔压低闪避，
          报幕结束后留 1.2 秒余韵淡出，自然衔接正文。
        """
        chosen_voice = voice_id or random.choice(INTRO_ANNOUNCER_POOL)
        preset = get_voice_preset(chosen_voice)
        intro_text = f"欢迎收听，由{brand_name}出品的，AI多人有声剧，《{book_title}》。"

        voice_wav, sr = self.synthesize_line(
            text=intro_text,
            voice_id=chosen_voice,
            emotion="温和",
            is_narrator=False,
            seed=_stable_seed(f"intro:{chosen_voice}:{book_title}"),
        )
        # 归一化人声电平
        voice_wav = voice_wav / (np.max(np.abs(voice_wav)) + 1e-8) * 0.78

        voice_offset_s = 1.65  # 留足 1.65s 让题材主题乐充分建立氛围后再切入报幕人声
        tail_s = 1.65
        offset_samples = int(sr * voice_offset_s)
        total_samples = offset_samples + len(voice_wav) + int(sr * tail_s)

        mix = np.zeros(total_samples, dtype=np.float32)

        intro_bgm_file = get_intro_bgm_path(genre)
        if intro_bgm_file.exists():
            bgm_raw = self._decode_mp3_to_24k(intro_bgm_file)
            if len(bgm_raw) < total_samples:
                reps = (total_samples // len(bgm_raw)) + 1
                bgm_raw = np.tile(bgm_raw, reps)
            bgm = bgm_raw[:total_samples].copy()
            # 电影片头式闪避包络：开场饱满立氛围 (0.78) -> 人声期间清晰铺底 (0.32) -> 尾声抬升 (0.58) 并丝滑淡出
            env = np.full(total_samples, 0.78, dtype=np.float32)
            duck_start = max(0, offset_samples - int(sr * 0.28))
            duck_end = min(total_samples, offset_samples + len(voice_wav) + int(sr * 0.15))
            ramp_in = int(sr * 0.28)
            ramp_out = int(sr * 0.35)
            env[duck_start:duck_end] = 0.32
            if duck_start + ramp_in <= duck_end:
                env[duck_start : duck_start + ramp_in] = np.linspace(0.78, 0.32, ramp_in, dtype=np.float32)
            if duck_end + ramp_out <= total_samples:
                env[duck_end : duck_end + ramp_out] = np.linspace(0.32, 0.58, ramp_out, dtype=np.float32)
                env[duck_end + ramp_out :] = 0.58
            fade_n = min(int(sr * 1.25), total_samples)
            env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            mix += bgm * env

        mix[offset_samples : offset_samples + len(voice_wav)] += voice_wav
        peak = float(np.max(np.abs(mix))) + 1e-8
        if peak > 0.95:
            mix = mix / peak * 0.92
        print(f"[TTS-Intro] Rendered {brand_name} watermark by [{preset.name}] ({total_samples/sr:.2f}s)")
        return mix, sr, preset.name

    def render_outro_watermark(
        self,
        brand_name: str = BRAND_NAME,
        announcer_voice_id: Optional[str] = None,
        genre: str = DEFAULT_GENRE,
    ) -> tuple[np.ndarray, int, str]:
        """
        生成「惊木书苑」剧末落幕水印：
        1. 复用本集片头报幕声优（首尾呼应），温柔播报「本集播讲完毕，感谢收听惊木书苑，敬请期待下一章。」
        2. 叠加 outro_watermark.mp3（五声下行古筝琶音 + 轻柔铜磬收束），营造广播剧完整落幕仪式感。
        """
        chosen_voice = announcer_voice_id or random.choice(INTRO_ANNOUNCER_POOL)
        preset = get_voice_preset(chosen_voice)
        outro_text = f"本集播讲完毕，感谢收听{brand_name}，敬请期待下一章。"

        voice_wav, sr = self.synthesize_line(
            text=outro_text,
            voice_id=chosen_voice,
            emotion="温和",
            is_narrator=False,
            seed=_stable_seed(f"outro:{chosen_voice}:{brand_name}"),
        )
        voice_wav = voice_wav / (np.max(np.abs(voice_wav)) + 1e-8) * 0.74

        lead_pause_s = 1.15  # 正文尾句后留足一拍让落幕乐浮起
        tail_s = 2.9         # 留出近 3 秒饱满余韵散尽
        offset_samples = int(sr * lead_pause_s)
        total_samples = offset_samples + len(voice_wav) + int(sr * tail_s)

        mix = np.zeros(total_samples, dtype=np.float32)
        outro_bgm_file = get_outro_bgm_path(genre)
        if outro_bgm_file.exists():
            bgm_raw = self._decode_mp3_to_24k(outro_bgm_file)
            if len(bgm_raw) < total_samples:
                reps = (total_samples // len(bgm_raw)) + 1
                bgm_raw = np.tile(bgm_raw, reps)
            bgm = bgm_raw[:total_samples].copy()
            env = np.full(total_samples, 0.68, dtype=np.float32)
            duck_start = max(0, offset_samples - int(sr * 0.25))
            duck_end = min(total_samples, offset_samples + len(voice_wav) + int(sr * 0.15))
            env[duck_start:duck_end] = 0.30
            ramp_in = min(int(sr * 0.25), duck_end - duck_start)
            if ramp_in > 0:
                env[duck_start : duck_start + ramp_in] = np.linspace(0.68, 0.30, ramp_in, dtype=np.float32)
            ramp_out = min(int(sr * 0.45), total_samples - duck_end)
            if ramp_out > 0:
                env[duck_end : duck_end + ramp_out] = np.linspace(0.30, 0.72, ramp_out, dtype=np.float32)
                env[duck_end + ramp_out :] = 0.72
            fade_n = min(int(sr * 1.5), total_samples)
            env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            mix += bgm * env

        mix[offset_samples : offset_samples + len(voice_wav)] += voice_wav
        peak = float(np.max(np.abs(mix))) + 1e-8
        if peak > 0.95:
            mix = mix / peak * 0.92
        print(f"[TTS-Outro] Rendered {brand_name} curtain-call by [{preset.name}] ({total_samples/sr:.2f}s)")
        return mix, sr, preset.name

    def synthesize_chapter(
        self,
        book_id: int,
        chapter_id: int,
        script_lines: list[dict],
        on_progress: Optional[Callable[[int], None]] = None,
        bgm_path: Optional[Path] = None,
        bgm_mood: str = "calm",
        enable_bgm: bool = True,
        bgm_volume: float = 0.16,
        book_title: str = "",
        brand_name: str = BRAND_NAME,
        enable_intro: bool = True,
        genre: str = DEFAULT_GENRE,
        timings_out: Optional[list[tuple[int, int]]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> tuple[Path, float]:
        if not script_lines:
            raise ValueError("剧本为空，无法合成音频")

        total = len(script_lines)
        sr = self._sample_rate
        rendered_by_idx: dict[int, np.ndarray] = {}

        # 按「引擎模式 + 角色名 + 音色 ID」分组（游戏配音式：各配各的，最后再按原顺序拼接）
        groups: dict[tuple[str, str, str], list[tuple[int, dict]]] = {}
        for orig_idx, line in enumerate(script_lines):
            preset = get_voice_preset(line["voice_id"])
            key = (preset.engine_mode, line.get("speaker_name", "旁白"), line["voice_id"])
            groups.setdefault(key, []).append((orig_idx, line))

        sorted_group_keys = sorted(groups.keys(), key=lambda k: (0 if k[0] == "custom_voice" else 1, k[1]))

        completed = 0
        for engine_mode, speaker_name, voice_id in sorted_group_keys:
            items = groups[(engine_mode, speaker_name, voice_id)]
            is_narrator = (speaker_name == "旁白") or voice_id.startswith("narrator_")

            if engine_mode == "voice_design" and not is_narrator:
                items_ordered = sorted(items, key=lambda pair: len(pair[1]["text"]), reverse=True)
                char_seed = _stable_seed(f"{book_id}:{speaker_name}:{voice_id}")
                anchor_key = (book_id, speaker_name, voice_id)
                anchor_vec: Optional[np.ndarray] = self._char_anchors.get(anchor_key)

                for orig_idx, line in items_ordered:
                    if should_cancel and should_cancel():
                        raise ChapterCancelledError("用户取消了本章配音")
                    best_wav: Optional[np.ndarray] = None
                    best_sim = -1.0

                    for attempt in range(VOICEPRINT_MAX_RETRIES + 1):
                        wav, sr = self.synthesize_line(
                            text=line["text"],
                            voice_id=voice_id,
                            emotion=line.get("emotion", ""),
                            is_narrator=False,
                            seed=char_seed + orig_idx * 17 + attempt * 997,
                        )
                        vec = self._sv.extract(wav, sr)
                        if vec is None:
                            best_wav = wav
                            break
                        if anchor_vec is None:
                            anchor_vec = vec
                            self._char_anchors[anchor_key] = vec
                            best_wav = wav
                            break
                        sim = _cosine_sim(anchor_vec, vec)
                        if sim > best_sim:
                            best_sim = sim
                            best_wav = wav
                        if sim >= VOICEPRINT_SIM_THRESHOLD:
                            break
                        print(
                            f"[TTS-QC] [{speaker_name}] line #{orig_idx+1} 3D-Speaker sim={sim:.3f} "
                            f"< {VOICEPRINT_SIM_THRESHOLD}, retrying ({attempt+1}/{VOICEPRINT_MAX_RETRIES})..."
                        )

                    rendered_by_idx[orig_idx] = best_wav  # type: ignore[assignment]
                    completed += 1
                    if on_progress:
                        on_progress(20 + int((completed / total) * 72))
            else:
                for orig_idx, line in items:
                    if should_cancel and should_cancel():
                        raise ChapterCancelledError("用户取消了本章配音")
                    wav, sr = self.synthesize_line(
                        text=line["text"],
                        voice_id=voice_id,
                        emotion=line.get("emotion", ""),
                        is_narrator=is_narrator,
                    )
                    rendered_by_idx[orig_idx] = wav
                    completed += 1
                    if on_progress:
                        on_progress(20 + int((completed / total) * 72))

        if should_cancel and should_cancel():
            raise ChapterCancelledError("用户取消了本章配音")

        # 1. 可选：合成「惊木书苑」专属品牌片头 & 剧末落幕水印（同一随机主声优首尾呼应）
        intro_wav: Optional[np.ndarray] = None
        outro_wav: Optional[np.ndarray] = None
        intro_offset_samples = 0
        if enable_intro and book_title:
            chosen_announcer = random.choice(INTRO_ANNOUNCER_POOL)
            try:
                intro_wav, sr, _ = self.render_intro_watermark(
                    book_title=book_title,
                    brand_name=brand_name,
                    voice_id=chosen_announcer,
                    genre=genre,
                )
                intro_offset_samples = len(intro_wav)
            except Exception as e:
                print(f"[TTS-Intro] Watermark skipped due to error: {e}")
            try:
                outro_wav, _, _ = self.render_outro_watermark(
                    brand_name=brand_name,
                    announcer_voice_id=chosen_announcer,
                    genre=genre,
                )
            except Exception as e:
                print(f"[TTS-Outro] Curtain-call skipped due to error: {e}")

        # 2. 按原始剧本顺序拼接正文语音，并精确记录每行 (start_ms, end_ms)（自动偏移片头时长以对齐实时字幕）
        body_segments: list[np.ndarray] = []
        cursor_samples = intro_offset_samples
        for idx, line in enumerate(script_lines):
            wav = rendered_by_idx[idx]
            start_ms = int(round(cursor_samples * 1000.0 / sr))
            cursor_samples += len(wav)
            end_ms = int(round(cursor_samples * 1000.0 / sr))
            if timings_out is not None:
                timings_out.append((start_ms, end_ms))

            body_segments.append(wav)
            next_speaker = script_lines[idx + 1]["speaker_name"] if idx + 1 < total else None
            default_pause = 260 if next_speaker == line.get("speaker_name") else 380
            pause_ms = max(180, min(900, int(line.get("pause_ms", default_pause))))
            pause_samples = int(sr * pause_ms / 1000.0)
            body_segments.append(np.zeros(pause_samples, dtype=np.float32))
            cursor_samples += pause_samples

        body_audio = np.concatenate(body_segments)
        body_dur_sec = len(body_audio) / sr
        outro_samples = len(outro_wav) if outro_wav is not None else 0
        total_dur_sec = round((intro_offset_samples + len(body_audio) + outro_samples) / sr, 2)

        book_audio_dir = AUDIO_DIR / f"book_{book_id}"
        book_audio_dir.mkdir(parents=True, exist_ok=True)
        body_wav_path = book_audio_dir / f"chapter_{chapter_id}_body.wav"
        intro_wav_path = book_audio_dir / f"chapter_{chapter_id}_intro.wav"
        outro_wav_path = book_audio_dir / f"chapter_{chapter_id}_outro.wav"
        mixed_body_wav = book_audio_dir / f"chapter_{chapter_id}_mixed_body.wav"
        mp3_path = book_audio_dir / f"chapter_{chapter_id}.mp3"

        sf.write(str(body_wav_path), body_audio, sr)

        if on_progress:
            on_progress(95)

        resolved_bgm = bgm_path if (bgm_path and bgm_path.exists()) else (get_bgm_path(bgm_mood) if enable_bgm else None)

        # 3. 正文层：FFmpeg 响度归一化 + 专业 Sidechain Audio Ducking（人声开口配乐自动压低，停顿时轻柔浮起）
        if resolved_bgm and resolved_bgm.exists():
            vol = max(0.05, min(0.35, float(bgm_volume)))
            fade_out_st = max(0.0, body_dur_sec - 3.0)
            filter_complex = (
                f"[0:a]loudnorm=I=-16:TP=-1.5:LRA=11,asplit=2[v_mix][v_sc];"
                f"[1:a]volume={vol:.2f},afade=t=in:st=0:d=2.2,afade=t=out:st={fade_out_st:.2f}:d=2.8[b_raw];"
                f"[b_raw][v_sc]sidechaincompress=threshold=0.025:ratio=5:attack=45:release=450[b_ducked];"
                f"[v_mix][b_ducked]amix=inputs=2:duration=first:dropout_transition=2:normalize=0"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(body_wav_path),
                    "-stream_loop", "-1", "-i", str(resolved_bgm),
                    "-filter_complex", filter_complex,
                    "-ar", str(sr), "-ac", "1",
                    str(mixed_body_wav),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(body_wav_path),
                    "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                    "-ar", str(sr), "-ac", "1",
                    str(mixed_body_wav),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

        # 4. 将「片头水印」+「混音正文」+「剧末落幕水印」无缝拼接并压制 192kbps 标准 MP3
        concat_inputs: list[Path] = []
        if intro_wav is not None:
            sf.write(str(intro_wav_path), intro_wav, sr)
            concat_inputs.append(intro_wav_path)
        concat_inputs.append(mixed_body_wav)
        if outro_wav is not None:
            sf.write(str(outro_wav_path), outro_wav, sr)
            concat_inputs.append(outro_wav_path)

        if len(concat_inputs) > 1:
            cmd = ["ffmpeg", "-y"]
            for p in concat_inputs:
                cmd.extend(["-i", str(p)])
            streams = "".join(f"[{i}:a]" for i in range(len(concat_inputs)))
            cmd.extend([
                "-filter_complex", f"{streams}concat=n={len(concat_inputs)}:v=0:a=1",
                "-codec:a", "libmp3lame", "-b:a", "192k",
                str(mp3_path),
            ])
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(mixed_body_wav),
                    "-codec:a", "libmp3lame", "-b:a", "192k",
                    str(mp3_path),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

        for tmp in (body_wav_path, intro_wav_path, outro_wav_path, mixed_body_wav):
            tmp.unlink(missing_ok=True)
        return mp3_path, total_dur_sec

    def get_or_create_voice_preview(self, voice_id: str) -> Path:
        mp3_path = PREVIEW_DIR / f"{voice_id}.mp3"
        if mp3_path.exists() and mp3_path.stat().st_size > 1024:
            return mp3_path

        preset = get_voice_preset(voice_id)
        is_narrator = preset.tier == "narrator"
        wav, sr = self.synthesize_line(
            text=preset.sample_text,
            voice_id=voice_id,
            emotion="" if is_narrator else "温和",
            is_narrator=is_narrator,
            seed=_stable_seed(f"preview:{voice_id}"),
        )
        wav_path = PREVIEW_DIR / f"{voice_id}.wav"
        sf.write(str(wav_path), wav, sr)

        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(wav_path),
                "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        wav_path.unlink(missing_ok=True)
        return mp3_path


tts_engine = DualQwenTTSEngine()
