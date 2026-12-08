"""
SQLite 数据库层：管理书籍、章节、跨章角色音色档案、台词剧本与播放进度。
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Optional

from .config import (
    DB_PATH,
    DEFAULT_GENRE,
    DEFAULT_NARRATOR_VOICE_ID,
    GENRE_PACKS,
    get_default_narrator_for_genre,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS books (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                author TEXT DEFAULT '未知作者',
                source_format TEXT NOT NULL,
                file_path TEXT NOT NULL,
                total_chapters INTEGER DEFAULT 0,
                last_chapter_id INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chapters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
                chapter_index INTEGER NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                char_count INTEGER DEFAULT 0,
                status TEXT DEFAULT 'pending', -- pending / analyzing / synthesizing / ready / failed
                progress INTEGER DEFAULT 0,    -- 0..100
                error_message TEXT,
                bgm_mood TEXT DEFAULT 'calm',  -- 预留给 Phase 6 配乐系统
                audio_path TEXT,
                duration_sec REAL DEFAULT 0.0,
                last_position_sec REAL DEFAULT 0.0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS characters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                aliases_json TEXT DEFAULT '[]',
                gender TEXT DEFAULT 'unknown',     -- male / female / unknown
                age_group TEXT DEFAULT 'young_adult', -- youth / young_adult / middle_aged / elder
                role_tier TEXT DEFAULT 'minor',    -- narrator / major / minor
                voice_id TEXT NOT NULL,
                description TEXT DEFAULT '',
                appearance_count INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                UNIQUE(book_id, name)
            );

            CREATE TABLE IF NOT EXISTS script_lines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chapter_id INTEGER NOT NULL REFERENCES chapters(id) ON DELETE CASCADE,
                line_index INTEGER NOT NULL,
                speaker_name TEXT NOT NULL,
                voice_id TEXT NOT NULL,
                text TEXT NOT NULL,
                emotion TEXT DEFAULT '自然平和',
                pause_ms INTEGER DEFAULT 350
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chapters_book ON chapters(book_id, chapter_index);
            CREATE INDEX IF NOT EXISTS idx_characters_book ON characters(book_id);
            CREATE INDEX IF NOT EXISTS idx_script_chapter ON script_lines(chapter_id, line_index);
            """
        )
        # 增量迁移：逐行精确时间轴（毫秒），供 iOS 端活字剧本 / 声纹刻度轴 / 书签同步使用
        existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(script_lines)").fetchall()}
        for col in ("start_ms", "end_ms"):
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE script_lines ADD COLUMN {col} INTEGER")

        # 增量迁移：角色声优锁定标记（用户手动指定声优后置 1，删章清理与自动防撞音均绝不覆盖/删除）
        char_cols = {r["name"] for r in conn.execute("PRAGMA table_info(characters)").fetchall()}
        if "voice_locked" not in char_cols:
            conn.execute("ALTER TABLE characters ADD COLUMN voice_locked INTEGER NOT NULL DEFAULT 0")

        # 增量迁移：书籍题材分类与原书封面路径
        book_cols = {r["name"] for r in conn.execute("PRAGMA table_info(books)").fetchall()}
        if "genre" not in book_cols:
            conn.execute(f"ALTER TABLE books ADD COLUMN genre TEXT NOT NULL DEFAULT '{DEFAULT_GENRE}'")
        if "cover_path" not in book_cols:
            conn.execute("ALTER TABLE books ADD COLUMN cover_path TEXT")


# ---- Books ----

def create_book(
    title: str,
    author: str,
    source_format: str,
    file_path: str,
    chapters: list[dict[str, str]],
    genre: str = DEFAULT_GENRE,
    cover_path: Optional[str] = None,
) -> int:
    now = _now_iso()
    valid_genre = genre if genre in GENRE_PACKS else DEFAULT_GENRE
    default_narrator = get_default_narrator_for_genre(valid_genre)
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO books (title, author, source_format, file_path, total_chapters, genre, cover_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (title, author, source_format, file_path, len(chapters), valid_genre, cover_path, now, now),
        )
        book_id = cur.lastrowid

        # 为每本书自动创建题材匹配的「旁白」角色（恐怖->夜阑、女性向->知秋、其余->云健）
        conn.execute(
            """
            INSERT INTO characters (book_id, name, aliases_json, gender, age_group, role_tier, voice_id, description, appearance_count, created_at)
            VALUES (?, '旁白', '["叙述者", "Narrator"]', 'male', 'narrator', 'narrator', ?, '全书固定说书旁白', 9999, ?)
            """,
            (book_id, default_narrator, now),
        )

        for idx, ch in enumerate(chapters, start=1):
            content = ch["content"].strip()
            conn.execute(
                """
                INSERT INTO chapters (book_id, chapter_index, title, content, char_count, status, progress, updated_at)
                VALUES (?, ?, ?, ?, ?, 'pending', 0, ?)
                """,
                (book_id, idx, ch["title"], content, len(content), now),
            )
        return book_id


def _enrich_book(row: Any) -> dict[str, Any]:
    d = dict(row)
    cp = d.get("cover_path")
    d["has_cover"] = bool(cp)
    return d


def list_books() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT b.*,
                   (SELECT COUNT(*) FROM chapters c WHERE c.book_id = b.id AND c.status = 'ready') AS ready_chapters
            FROM books b
            ORDER BY b.updated_at DESC
            """
        ).fetchall()
        return [_enrich_book(r) for r in rows]


def get_book(book_id: int) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
        return _enrich_book(row) if row else None


def update_book_cover(book_id: int, cover_path: Optional[str]) -> None:
    with get_conn() as conn:
        conn.execute("UPDATE books SET cover_path = ? WHERE id = ?", (cover_path, book_id))


def delete_book(book_id: int) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM books WHERE id = ?", (book_id,))
        return cur.rowcount > 0


def update_book_genre(book_id: int, genre: str, sync_default_narrator: bool = True) -> Optional[dict[str, Any]]:
    """
    更新书籍题材分类；若该书「旁白」未被用户手动锁定（voice_locked=0），
    自动将旁白切为新题材的推荐旁白（恐怖->夜阑、言情->知秋、其余->云健）。
    """
    if genre not in GENRE_PACKS:
        return None
    now = _now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            "UPDATE books SET genre = ?, updated_at = ? WHERE id = ?",
            (genre, now, book_id),
        )
        if cur.rowcount == 0:
            return None
        if sync_default_narrator:
            new_narrator = get_default_narrator_for_genre(genre)
            conn.execute(
                """
                UPDATE characters
                SET voice_id = ?
                WHERE book_id = ? AND role_tier = 'narrator' AND COALESCE(voice_locked, 0) = 0
                """,
                (new_narrator, book_id),
            )
    return get_book(book_id)


# ---- Chapters ----

def list_chapters(book_id: int, include_content: bool = False) -> list[dict[str, Any]]:
    cols = (
        "id, book_id, chapter_index, title, char_count, status, progress, "
        "error_message, bgm_mood, audio_path, duration_sec, last_position_sec, updated_at"
    )
    if include_content:
        cols += ", content"
    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT {cols} FROM chapters WHERE book_id = ? ORDER BY chapter_index ASC",
            (book_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_chapter(chapter_id: int) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM chapters WHERE id = ?", (chapter_id,)).fetchone()
        return dict(row) if row else None


def update_chapter_status(
    chapter_id: int,
    status: str,
    progress: int,
    error_message: Optional[str] = None,
    bgm_mood: Optional[str] = None,
    audio_path: Optional[str] = None,
    duration_sec: Optional[float] = None,
):
    now = _now_iso()
    fields = ["status = ?", "progress = ?", "updated_at = ?"]
    values: list[Any] = [status, progress, now]
    if error_message is not None:
        fields.append("error_message = ?")
        values.append(error_message)
    if bgm_mood is not None:
        fields.append("bgm_mood = ?")
        values.append(bgm_mood)
    if audio_path is not None:
        fields.append("audio_path = ?")
        values.append(audio_path)
    if duration_sec is not None:
        fields.append("duration_sec = ?")
        values.append(duration_sec)
    values.append(chapter_id)
    with get_conn() as conn:
        conn.execute(f"UPDATE chapters SET {', '.join(fields)} WHERE id = ?", values)


def update_chapter_progress(chapter_id: int, position_sec: float) -> Optional[dict[str, Any]]:
    now = _now_iso()
    with get_conn() as conn:
        row = conn.execute("SELECT book_id FROM chapters WHERE id = ?", (chapter_id,)).fetchone()
        if not row:
            return None
        book_id = row["book_id"]
        conn.execute(
            "UPDATE chapters SET last_position_sec = ?, updated_at = ? WHERE id = ?",
            (max(0.0, position_sec), now, chapter_id),
        )
        conn.execute(
            "UPDATE books SET last_chapter_id = ?, updated_at = ? WHERE id = ?",
            (chapter_id, now, book_id),
        )
        return {"chapter_id": chapter_id, "book_id": book_id, "last_position_sec": position_sec}


def reset_chapter_audio(chapter_id: int, prune_orphaned_characters: bool = True) -> Optional[dict[str, Any]]:
    """
    删除单章已生成的配音与台词剧本，恢复为未配音（pending）状态。
    依赖联动处理：
    - 若本书 last_chapter_id 指向本章，自动切到其他已就绪章节或置空；
    - 若某角色（非旁白）在删除本章后不再出现在本书任何其余已解析章节的剧本中，
      自动清理该孤立角色档案，确保重新配音时可干净地按新声优库重新选角。
    """
    now = _now_iso()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, book_id, audio_path FROM chapters WHERE id = ?", (chapter_id,)
        ).fetchone()
        if not row:
            return None

        book_id = row["book_id"]
        old_audio_path = row["audio_path"]

        conn.execute("DELETE FROM script_lines WHERE chapter_id = ?", (chapter_id,))
        conn.execute(
            """
            UPDATE chapters
            SET status = 'pending', progress = 0, error_message = '',
                audio_path = NULL, duration_sec = 0.0, last_position_sec = 0.0,
                updated_at = ?
            WHERE id = ?
            """,
            (now, chapter_id),
        )

        # 修复 books.last_chapter_id 悬挂引用
        book_row = conn.execute("SELECT last_chapter_id FROM books WHERE id = ?", (book_id,)).fetchone()
        if book_row and book_row["last_chapter_id"] == chapter_id:
            fallback_ch = conn.execute(
                "SELECT id FROM chapters WHERE book_id = ? AND status = 'ready' ORDER BY chapter_index ASC LIMIT 1",
                (book_id,),
            ).fetchone()
            conn.execute(
                "UPDATE books SET last_chapter_id = ?, updated_at = ? WHERE id = ?",
                (fallback_ch["id"] if fallback_ch else None, now, book_id),
            )

        pruned_characters = 0
        if prune_orphaned_characters:
            # 清理不再被本书任何残留剧本引用的非旁白、非用户锁定角色
            # （用户手动锁定的声优档案 voice_locked=1 永久保留，删章重跑绝不丢失选角！）
            cur = conn.execute(
                """
                DELETE FROM characters
                WHERE book_id = ?
                  AND role_tier != 'narrator'
                  AND COALESCE(voice_locked, 0) = 0
                  AND name NOT IN (
                      SELECT DISTINCT sl.speaker_name
                      FROM script_lines sl
                      JOIN chapters c ON c.id = sl.chapter_id
                      WHERE c.book_id = ?
                  )
                """,
                (book_id, book_id),
            )
            pruned_characters = cur.rowcount

        return {
            "chapter_id": chapter_id,
            "book_id": book_id,
            "old_audio_path": old_audio_path,
            "pruned_characters": pruned_characters,
        }


# ---- Characters ----

def list_characters(book_id: int) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM characters
            WHERE book_id = ?
            ORDER BY CASE role_tier WHEN 'narrator' THEN 0 WHEN 'major' THEN 1 ELSE 2 END,
                     appearance_count DESC, id ASC
            """,
            (book_id,),
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["aliases"] = json.loads(d.pop("aliases_json") or "[]")
            result.append(d)
        return result


def upsert_character(
    book_id: int,
    name: str,
    aliases: list[str],
    gender: str,
    age_group: str,
    role_tier: str,
    voice_id: str,
    description: str = "",
) -> int:
    now = _now_iso()
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id, aliases_json, appearance_count FROM characters WHERE book_id = ? AND name = ?",
            (book_id, name),
        ).fetchone()
        if existing:
            old_aliases = json.loads(existing["aliases_json"] or "[]")
            merged_aliases = sorted(set(old_aliases) | set(aliases) - {name})
            conn.execute(
                """
                UPDATE characters
                SET aliases_json = ?,
                    appearance_count = appearance_count + 1,
                    gender = CASE WHEN gender = 'unknown' AND ? IN ('male', 'female') THEN ? ELSE gender END,
                    description = CASE WHEN ? != '' THEN ? ELSE description END
                WHERE id = ?
                """,
                (
                    json.dumps(merged_aliases, ensure_ascii=False),
                    gender,
                    gender,
                    description,
                    description,
                    existing["id"],
                ),
            )
            return existing["id"]
        else:
            cur = conn.execute(
                """
                INSERT INTO characters (book_id, name, aliases_json, gender, age_group, role_tier, voice_id, description, appearance_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    book_id,
                    name,
                    json.dumps(sorted(set(aliases) - {name}), ensure_ascii=False),
                    gender,
                    age_group,
                    role_tier,
                    voice_id,
                    description,
                    now,
                ),
            )
            return cur.lastrowid


def update_character_voice(
    character_id: int, voice_id: str, locked: bool = True
) -> Optional[dict[str, Any]]:
    """
    更新角色声优；当 locked=True（用户手动选角）时永久置 voice_locked=1，
    并同步刷新本书已有剧本中该角色的 voice_id，防止旧声优残留。
    """
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, book_id, name, role_tier, voice_locked FROM characters WHERE id = ?",
            (character_id,),
        ).fetchone()
        if not row:
            return None
        new_locked = 1 if locked else int(row["voice_locked"] or 0)
        conn.execute(
            "UPDATE characters SET voice_id = ?, voice_locked = ? WHERE id = ?",
            (voice_id, new_locked, character_id),
        )
        if locked:
            conn.execute(
                """
                UPDATE script_lines
                SET voice_id = ?
                WHERE speaker_name = ?
                  AND chapter_id IN (SELECT id FROM chapters WHERE book_id = ?)
                """,
                (voice_id, row["name"], row["book_id"]),
            )
        return {
            "id": row["id"],
            "book_id": row["book_id"],
            "name": row["name"],
            "voice_id": voice_id,
            "voice_locked": bool(new_locked),
        }


# ---- Script Lines ----

def save_script_lines(chapter_id: int, lines: list[dict[str, Any]]):
    with get_conn() as conn:
        conn.execute("DELETE FROM script_lines WHERE chapter_id = ?", (chapter_id,))
        for idx, line in enumerate(lines, start=1):
            conn.execute(
                """
                INSERT INTO script_lines (chapter_id, line_index, speaker_name, voice_id, text, emotion, pause_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chapter_id,
                    idx,
                    line["speaker_name"],
                    line["voice_id"],
                    line["text"],
                    line.get("emotion", "自然平和"),
                    int(line.get("pause_ms", 350)),
                ),
            )


def update_script_line_timings(chapter_id: int, timings: list[tuple[int, int]]):
    """按 line_index（从 1 开始，与 save_script_lines 顺序一致）写回每行 (start_ms, end_ms)。"""
    with get_conn() as conn:
        for idx, (start_ms, end_ms) in enumerate(timings, start=1):
            conn.execute(
                "UPDATE script_lines SET start_ms = ?, end_ms = ? WHERE chapter_id = ? AND line_index = ?",
                (int(start_ms), int(end_ms), chapter_id, idx),
            )


def get_script_lines(chapter_id: int) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM script_lines WHERE chapter_id = ? ORDER BY line_index ASC",
            (chapter_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_previous_chapter_tail_lines(book_id: int, chapter_id: int, limit: int = 4) -> list[dict[str, Any]]:
    """获取紧邻上一章的末尾若干句台词，用于切分后的（上）→（下）及相邻章节无缝衔接人物与对话轮次。"""
    with get_conn() as conn:
        cur_row = conn.execute(
            "SELECT chapter_index FROM chapters WHERE id = ? AND book_id = ?",
            (chapter_id, book_id),
        ).fetchone()
        if not cur_row or cur_row["chapter_index"] <= 1:
            return []
        prev_row = conn.execute(
            "SELECT id FROM chapters WHERE book_id = ? AND chapter_index = ?",
            (book_id, cur_row["chapter_index"] - 1),
        ).fetchone()
        if not prev_row:
            return []
        rows = conn.execute(
            """
            SELECT speaker_name, text FROM script_lines
            WHERE chapter_id = ?
            ORDER BY line_index DESC
            LIMIT ?
            """,
            (prev_row["id"], limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]


# ---- App Settings ----

DEFAULT_SETTINGS: dict[str, Any] = {
    "brand_name": "惊木书苑",
    "enable_intro_watermark": True,
    "enable_bgm": True,
    "bgm_volume": 0.24,
    "tts_backend": (os.getenv("TTS_BACKEND", "auto") or "auto").strip().lower(),
    "enable_pronunciation_fix": True,
}


def get_app_settings() -> dict[str, Any]:
    result = dict(DEFAULT_SETTINGS)
    with get_conn() as conn:
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
        for r in rows:
            try:
                result[r["key"]] = json.loads(r["value"])
            except Exception:
                result[r["key"]] = r["value"]
    return result


def update_app_settings(updates: dict[str, Any]) -> dict[str, Any]:
    with get_conn() as conn:
        for k, v in updates.items():
            if k in DEFAULT_SETTINGS:
                conn.execute(
                    "INSERT INTO app_settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (k, json.dumps(v, ensure_ascii=False)),
                )
    return get_app_settings()
