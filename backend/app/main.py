"""
AI Voicebook FastAPI 后端服务入口。
提供书库管理、TXT/EPUB 导入分章、按章按需配音、MP3 音频流（支持 Range 拖动）、
角色音色管理与听书进度记忆等完整 REST API。
"""

import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import database as db
from .config import BOOKS_DIR, COVERS_DIR, GENRE_PACKS, VOICE_PRESETS, list_voice_presets
from .director import classify_book_genre
from .parser import extract_epub_cover, parse_ebook
from .tts_engine import tts_engine
from .worker import chapter_worker


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    chapter_worker.start()
    yield


app = FastAPI(
    title="AI Voicebook Engine API",
    description="本地 AI 多角色有声书引擎（GLM-5.3 Flash 导演 + Qwen3-TTS MLX 本地配音）",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ProgressPayload(BaseModel):
    position_sec: float


class VoiceOverridePayload(BaseModel):
    voice_id: str


class SettingsPayload(BaseModel):
    brand_name: str | None = None
    enable_intro_watermark: bool | None = None
    enable_bgm: bool | None = None
    bgm_volume: float | None = None
    tts_backend: str | None = None
    enable_pronunciation_fix: bool | None = None


class GenrePayload(BaseModel):
    genre: str


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "brand": "惊木书苑",
        "engine": "Dual Qwen3-TTS + Yunjian + 3D-Speaker QC + BGM",
        "tts_backend": tts_engine.get_backend_mode(),
    }


@app.get("/api/settings")
def get_settings():
    return db.get_app_settings()


@app.put("/api/settings")
def update_settings(payload: SettingsPayload):
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    if "tts_backend" in updates:
        mode = str(updates["tts_backend"]).strip().lower()
        if mode not in ("auto", "mlx", "cuda", "api"):
            raise HTTPException(status_code=400, detail=f"无效的 TTS 后端模式: {mode}")
        updates["tts_backend"] = mode
    saved = db.update_app_settings(updates)
    if "tts_backend" in updates:
        tts_engine.set_backend_mode(updates["tts_backend"])
    return saved


@app.get("/api/voices")
def get_voices():
    return {"voices": list_voice_presets()}


@app.get("/api/genres")
def get_genres():
    return {"genres": list(GENRE_PACKS.values())}


@app.get("/api/voices/{voice_id}/preview")
def get_voice_preview(voice_id: str):
    if voice_id not in VOICE_PRESETS:
        raise HTTPException(status_code=404, detail=f"音色不存在: {voice_id}")
    mp3_path = tts_engine.get_or_create_voice_preview(voice_id)
    return FileResponse(
        path=str(mp3_path),
        media_type="audio/mpeg",
        filename=f"preview_{voice_id}.mp3",
    )


@app.post("/api/books/import")
async def import_book(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".txt", ".epub"):
        raise HTTPException(status_code=400, detail="目前仅支持 .txt 和 .epub 格式电子书")

    saved_name = f"{uuid.uuid4().hex}{ext}"
    saved_path = BOOKS_DIR / saved_name
    with saved_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        title, author, fmt, chapters = parse_ebook(saved_path, file.filename)
    except Exception as e:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"解析电子书失败: {e}")

    sample_text = "\n".join(c["content"][:600] for c in chapters[:2])
    detected_genre = classify_book_genre(title=title, author=author, sample_text=sample_text)
    cover_file = extract_epub_cover(saved_path, saved_path.stem, COVERS_DIR) if fmt == "epub" else None

    book_id = db.create_book(
        title=title,
        author=author,
        source_format=fmt,
        file_path=str(saved_path),
        chapters=chapters,
        genre=detected_genre,
        cover_path=str(cover_file) if cover_file else None,
    )
    return {
        "book": db.get_book(book_id),
        "chapters_count": len(chapters),
        "chapters_preview": db.list_chapters(book_id)[:5],
    }


@app.put("/api/books/{book_id}/genre")
def set_book_genre(book_id: int, payload: GenrePayload):
    if payload.genre not in GENRE_PACKS:
        raise HTTPException(status_code=400, detail=f"无效的题材 ID: {payload.genre}")
    book = db.update_book_genre(book_id, payload.genre, sync_default_narrator=True)
    if not book:
        raise HTTPException(status_code=404, detail="书籍不存在")
    return {
        "book": book,
        "characters": db.list_characters(book_id),
    }


@app.get("/api/books")
def get_books():
    return {"books": db.list_books()}


@app.get("/api/books/{book_id}")
def get_book_detail(book_id: int):
    book = db.get_book(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="书籍不存在")
    return {
        "book": book,
        "chapters": db.list_chapters(book_id, include_content=False),
        "characters": db.list_characters(book_id),
    }


@app.delete("/api/books/{book_id}")
def remove_book(book_id: int):
    book = db.get_book(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="书籍不存在")
    db.delete_book(book_id)
    Path(book["file_path"]).unlink(missing_ok=True)
    return {"deleted": True, "book_id": book_id}


@app.get("/api/books/{book_id}/cover")
def get_book_cover(book_id: int):
    book = db.get_book(book_id)
    if not book or not book.get("cover_path"):
        raise HTTPException(status_code=404, detail="该书无原书封面")
    p = Path(book["cover_path"])
    if not p.exists():
        raise HTTPException(status_code=404, detail="封面文件缺失")
    return FileResponse(path=str(p))


@app.post("/api/chapters/{chapter_id}/generate")
def generate_chapter(chapter_id: int, force: bool = False):
    chapter = db.get_chapter(chapter_id)
    if not chapter:
        raise HTTPException(status_code=404, detail="章节不存在")
    if chapter["status"] == "ready" and not force:
        return {"chapter_id": chapter_id, "status": "ready", "message": "本章音频已就绪"}

    queued = chapter_worker.enqueue(chapter_id)
    return {
        "chapter_id": chapter_id,
        "status": "analyzing",
        "queued": queued,
        "message": "已加入本地配音队列" if queued else "本章已在配音队列中",
    }


@app.post("/api/chapters/{chapter_id}/cancel")
def cancel_chapter(chapter_id: int):
    chapter = db.get_chapter(chapter_id)
    if not chapter:
        raise HTTPException(status_code=404, detail="章节不存在")
    chapter_worker.cancel(chapter_id)
    return {"chapter_id": chapter_id, "status": "pending", "cancelled": True}


@app.get("/api/chapters/{chapter_id}/status")
def get_chapter_status(chapter_id: int, include_script: bool = False):
    chapter = db.get_chapter(chapter_id)
    if not chapter:
        raise HTTPException(status_code=404, detail="章节不存在")
    resp = {
        "chapter_id": chapter["id"],
        "book_id": chapter["book_id"],
        "chapter_index": chapter["chapter_index"],
        "title": chapter["title"],
        "status": chapter["status"],
        "progress": chapter["progress"],
        "bgm_mood": chapter["bgm_mood"],
        "duration_sec": chapter["duration_sec"],
        "last_position_sec": chapter["last_position_sec"],
        "error_message": chapter["error_message"],
        "audio_url": f"/api/chapters/{chapter_id}/audio" if chapter["status"] == "ready" else None,
    }
    if include_script:
        resp["script_lines"] = db.get_script_lines(chapter_id)
    return resp


@app.get("/api/chapters/{chapter_id}/audio")
def get_chapter_audio(chapter_id: int):
    chapter = db.get_chapter(chapter_id)
    if not chapter:
        raise HTTPException(status_code=404, detail="章节不存在")
    if chapter["status"] != "ready" or not chapter["audio_path"]:
        raise HTTPException(status_code=404, detail="本章音频尚未生成")
    audio_file = Path(chapter["audio_path"])
    if not audio_file.exists():
        raise HTTPException(status_code=404, detail="音频文件缺失")
    return FileResponse(
        path=str(audio_file),
        media_type="audio/mpeg",
        filename=f"chapter_{chapter['chapter_index']}.mp3",
    )


@app.delete("/api/chapters/{chapter_id}/audio")
def delete_chapter_audio(chapter_id: int, prune_orphaned_characters: bool = True):
    res = db.reset_chapter_audio(chapter_id, prune_orphaned_characters=prune_orphaned_characters)
    if not res:
        raise HTTPException(status_code=404, detail="章节不存在")
    if res.get("old_audio_path"):
        Path(res["old_audio_path"]).unlink(missing_ok=True)
    return {
        "deleted": True,
        "chapter_id": chapter_id,
        "pruned_characters": res["pruned_characters"],
    }


@app.put("/api/chapters/{chapter_id}/progress")
def save_progress(chapter_id: int, payload: ProgressPayload):
    res = db.update_chapter_progress(chapter_id, payload.position_sec)
    if not res:
        raise HTTPException(status_code=404, detail="章节不存在")
    return res


@app.put("/api/characters/{character_id}/voice")
def override_character_voice(character_id: int, payload: VoiceOverridePayload):
    if payload.voice_id not in VOICE_PRESETS:
        raise HTTPException(status_code=400, detail=f"无效的音色 ID: {payload.voice_id}")
    updated = db.update_character_voice(character_id, payload.voice_id, locked=True)
    if not updated:
        raise HTTPException(status_code=404, detail="角色不存在")
    # 立即清除该角色旧声优的 3D-Speaker 声纹锚点缓存，防止换声优后质检错拿旧声纹比对
    tts_engine.invalidate_character_anchor(updated["book_id"], updated["name"])
    return {
        "character_id": character_id,
        "voice_id": payload.voice_id,
        "voice_locked": True,
        "updated": True,
    }


# 托管开源网页工作台（编译后的静态产物 web/dist，零 Node.js 运行时依赖）
_WEB_DIST_DIR = Path(__file__).resolve().parent.parent.parent / "web" / "dist"
if _WEB_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_WEB_DIST_DIR), html=True), name="web_studio")
