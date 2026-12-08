"""TTS-only pronunciation normalization for classical texts and rare characters.

Only applied to text sent to speech synthesis; stored/displayed subtitle text remains untouched.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

# Curated multi-character compounds & proper nouns commonly misread by TTS models
DEFAULT_PRONUNCIATION_MAP: dict[str, str] = {
    "李傕": "李觉",
    "郭汜": "郭四",
    "封谞": "封须",
    "蹇硕": "简硕",
    "刘繇": "刘由",
    "笮融": "责融",
    "荀彧": "荀郁",
    "荀攸": "荀优",
    "沮授": "举授",
    "蒯越": "快越",
    "蒯良": "快良",
    "阚泽": "看泽",
    "步骘": "步至",
    "审配": "审佩",
    "桥蕤": "桥瑞",
    "张郃": "张合",
    "曹丕": "曹批",
    "贩屦": "贩具",
    "蜺堕": "尼堕",
    "中涓": "中捐",
    "何颙": "何荣",
    "许劭": "许少",
    "夏恽": "夏运",
    "皇甫嵩": "皇甫松",
    "朱儁": "朱俊",
}


@lru_cache(maxsize=8)
def _load_custom_map(dict_path: str) -> tuple[tuple[str, str], ...]:
    if not dict_path:
        return ()
    p = Path(dict_path)
    if not p.exists():
        return ()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return tuple((str(k), str(v)) for k, v in data.items() if k and v)
    except Exception as e:
        print(f"[TTS-Pronunciation] Failed to load custom lexicon {dict_path}: {e}")
    return ()


def normalize_for_tts(text: str, enabled: Optional[bool] = None) -> str:
    """Replace rare/polyphonic classical terms with homophonic hints for TTS input only."""
    if not text:
        return text

    if enabled is None:
        enabled = os.getenv("ENABLE_PRONUNCIATION_FIX", "1").strip().lower() not in (
            "0",
            "false",
            "no",
        )
    if not enabled:
        return text

    merged = dict(DEFAULT_PRONUNCIATION_MAP)
    custom_path = (os.getenv("TTS_PRONUNCIATION_DICT", "") or "").strip()
    for k, v in _load_custom_map(custom_path):
        merged[k] = v

    # Replace longer phrases first to avoid partial overlap
    out = text
    for src in sorted(merged.keys(), key=len, reverse=True):
        if src in out:
            out = out.replace(src, merged[src])
    return out
