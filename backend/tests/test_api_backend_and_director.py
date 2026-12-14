"""Unit & local mock-server tests for director compatibility, TTS API backend, runtime switching, pronunciation fix, and SV fallback."""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app import database as db
from app import director, pronunciation, tts_engine as tts_mod
from app.tts_backends import create_tts_backend
from app.tts_backends.api_backend import ApiQwenTTSBackend


def _make_wav_bytes(sr: int = 16000, channels: int = 2, duration_sec: float = 0.25) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    mono = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    audio = np.stack([mono, mono], axis=1) if channels > 1 else mono
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue()


class _MockServerState:
    def __init__(self):
        self.speech_requests: list[dict] = []
        self.dashscope_requests: list[dict] = []
        self.chat_requests: list[dict] = []
        self.reject_instructions_once = True
        self.reject_response_format_once = True
        self.dashscope_mode = "url"
        self.wav_bytes = _make_wav_bytes(sr=16000, channels=2)
        self.base_url = ""


def _make_handler(state: _MockServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/audio/mock.wav":
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(state.wav_bytes)))
                self.end_headers()
                self.wfile.write(state.wav_bytes)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw) if raw else {}

            if self.path == "/v1/audio/speech":
                state.speech_requests.append(body)
                if state.reject_instructions_once and "instructions" in body:
                    state.reject_instructions_once = False
                    err = json.dumps({"error": {"message": "instructions is not supported"}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(state.wav_bytes)))
                self.end_headers()
                self.wfile.write(state.wav_bytes)
                return

            if self.path == "/dashscope/tts":
                state.dashscope_requests.append(body)
                if state.dashscope_mode == "data":
                    audio_obj = {"data": base64.b64encode(state.wav_bytes).decode("ascii")}
                else:
                    audio_obj = {"url": f"{state.base_url}/audio/mock.wav"}
                resp = json.dumps({"output": {"audio": audio_obj}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            if self.path == "/v1/chat/completions":
                state.chat_requests.append(body)
                if state.reject_response_format_once and "response_format" in body:
                    state.reject_response_format_once = False
                    err = json.dumps({"error": {"message": "response_format unsupported"}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                content = "<think>reasoning</think>\n```json\n{\"genre\": \"history_war\",}\n```"
                resp = json.dumps(
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            self.send_response(404)
            self.end_headers()

    return Handler


class SonaforgeApiCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = _MockServerState()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(cls.state))
        cls.port = cls.server.server_address[1]
        cls.state.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_director_extract_json_think_and_trailing_comma(self):
        raw = "<think>internal thought</think>\n```json\n{\"bgm_mood\": \"epic\", \"lines\": [{\"speaker\": \"旁白\", \"text\": \"hello\",},],}\n```"
        parsed = director._extract_json(raw)
        self.assertEqual(parsed["bgm_mood"], "epic")
        self.assertEqual(len(parsed["lines"]), 1)

    def test_director_api_mode_routing_and_chat_fallback(self):
        with patch.object(director, "ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3"), patch.dict(
            os.environ, {"LLM_API_MODE": "auto"}
        ):
            self.assertTrue(director._use_responses_api())

        with patch.object(director, "ARK_BASE_URL", "https://api.deepseek.com/v1"), patch.dict(
            os.environ, {"LLM_API_MODE": "auto"}
        ):
            self.assertFalse(director._use_responses_api())

        with patch.object(director, "ARK_BASE_URL", f"{self.state.base_url}/v1"), patch.object(
            director, "ARK_API_KEY", "test-key"
        ), patch.object(director, "ARK_MODEL", "deepseek-chat"), patch.object(
            director, "_client", None
        ), patch.dict(os.environ, {"LLM_API_MODE": "chat"}):
            self.state.chat_requests.clear()
            self.state.reject_response_format_once = True
            res = director._call_ark_llm("classify test")
            self.assertEqual(res["genre"], "history_war")
            self.assertEqual(len(self.state.chat_requests), 2)
            self.assertIn("response_format", self.state.chat_requests[0])
            self.assertNotIn("response_format", self.state.chat_requests[1])

    def test_api_backend_openai_and_dashscope(self):
        # 1) OpenAI /v1/audio/speech with instructions fallback + custom voice map + 16k stereo -> 24k mono
        env_openai = {
            "TTS_BACKEND": "api",
            "TTS_API_PROVIDER": "openai",
            "TTS_API_KEY": "sk-test",
            "TTS_API_BASE_URL": f"{self.state.base_url}/v1",
            "TTS_API_MODEL": "gpt-4o-mini-tts",
            "TTS_API_VOICE_MAP": json.dumps({"male_young_hero": "custom_hero"}),
        }
        with patch.dict(os.environ, env_openai, clear=False):
            self.state.speech_requests.clear()
            self.state.reject_instructions_once = True
            backend = create_tts_backend()
            self.assertIsInstance(backend, ApiQwenTTSBackend)
            wav, sr = backend.synthesize_for_preset(
                text="剑在手，心不移。",
                voice_id="male_young_hero",
                speaker="VoiceDesign",
                language="Chinese",
                instruct="年轻男主，严肃",
            )
            self.assertEqual(sr, 24000)
            self.assertEqual(wav.ndim, 1)
            self.assertGreater(len(wav), 5000)
            self.assertEqual(self.state.speech_requests[-1]["voice"], "custom_hero")
            self.assertNotIn("instructions", self.state.speech_requests[-1])

        # 2) DashScope URL & base64 data modes
        env_ds = {
            "TTS_BACKEND": "api",
            "TTS_API_PROVIDER": "dashscope",
            "TTS_API_KEY": "ds-test",
            "TTS_API_BASE_URL": f"{self.state.base_url}/dashscope/tts",
            "TTS_API_MODEL": "qwen3-tts-flash",
        }
        with patch.dict(os.environ, env_ds, clear=False):
            backend_ds = ApiQwenTTSBackend()
            self.state.dashscope_mode = "url"
            wav_url, sr_url = backend_ds.generate_custom_voice("你好", "Uncle_Fu", "Chinese", "")
            self.assertEqual(sr_url, 24000)
            self.assertGreater(len(wav_url), 5000)

            self.state.dashscope_mode = "data"
            wav_data, sr_data = backend_ds.generate_voice_design("你好", "Chinese", "年轻女声")
            self.assertEqual(sr_data, 24000)
            self.assertGreater(len(wav_data), 5000)

    def test_pronunciation_lexicon(self):
        sample = "李傕、郭汜与封谞同谋，刘备贩屦织席。"
        fixed = pronunciation.normalize_for_tts(sample, enabled=True)
        self.assertEqual(fixed, "李觉、郭四与封须同谋，刘备贩具织席。")
        self.assertEqual(pronunciation.normalize_for_tts(sample, enabled=False), sample)

        with tempfile.TemporaryDirectory() as tmpdir:
            custom_file = Path(tmpdir) / "custom_lex.json"
            custom_file.write_text(json.dumps({"李傕": "李确"}, ensure_ascii=False), encoding="utf-8")
            pronunciation._load_custom_map.cache_clear()
            with patch.dict(os.environ, {"TTS_PRONUNCIATION_DICT": str(custom_file)}):
                self.assertIn("李确", pronunciation.normalize_for_tts("李傕", enabled=True))

    def test_engine_hot_switch_and_pronunciation_and_sv_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "test.db"
            missing_sv = Path(tmpdir) / "missing_sv.onnx"
            env = {
                "TTS_API_PROVIDER": "openai",
                "TTS_API_KEY": "sk-test",
                "TTS_API_BASE_URL": f"{self.state.base_url}/v1",
                "SV_AUTO_DOWNLOAD": "0",
            }
            with patch.object(db, "DB_PATH", tmp_db), patch.object(
                tts_mod, "SV_MODEL_PATH", missing_sv
            ), patch.object(tts_mod, "SV_AUTO_DOWNLOAD", False), patch.dict(
                os.environ, env, clear=False
            ):
                db.init_db()
                engine = tts_mod.DualQwenTTSEngine()
                self.assertEqual(engine.set_backend_mode("api"), "api")
                self.state.speech_requests.clear()
                self.state.reject_instructions_once = False

                wav, sr = engine.synthesize_line("封谞与李傕密谋。", voice_id="male_villain", emotion="严肃")
                self.assertEqual(sr, 24000)
                self.assertGreater(len(wav), 5000)
                self.assertEqual(self.state.speech_requests[-1]["input"], "封须与李觉密谋。")

                # SV missing + auto-download off should degrade to None without raising
                self.assertIsNone(engine._sv.extract(wav, sr))
                self.assertTrue(engine._sv._disabled)

    def test_fastapi_settings_runtime_backend_switch(self):
        from fastapi.testclient import TestClient
        from app import main as main_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "api_test.db"
            fresh_engine = tts_mod.DualQwenTTSEngine()
            with patch.object(db, "DB_PATH", tmp_db), patch.object(
                main_mod, "tts_engine", fresh_engine
            ):
                db.init_db()
                client = TestClient(main_mod.app)

                r = client.put("/api/settings", json={"tts_backend": "api", "enable_pronunciation_fix": False})
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["tts_backend"], "api")
                self.assertFalse(r.json()["enable_pronunciation_fix"])

                h = client.get("/api/health")
                self.assertEqual(h.status_code, 200)
                self.assertEqual(h.json()["tts_backend"], "api")

                bad = client.put("/api/settings", json={"tts_backend": "invalid_mode"})
                self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
