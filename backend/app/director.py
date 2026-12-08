"""
GLM-5.3 Flash 导演引擎：
- 将小说章节切块并调用火山方舟 GLM-5.3 Flash，抽取台词、旁白、情绪与场景配乐氛围（bgm_mood）。
- 维护跨章角色档案与别名合并，基于「分层角色音色池」为新角色分配稳定音色。
"""

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import OpenAI

from . import database as db
from .config import (
    ARK_API_KEY,
    ARK_BASE_URL,
    ARK_MODEL,
    DATA_DIR,
    DEFAULT_GENRE,
    DEFAULT_NARRATOR_VOICE_ID,
    GENRE_PACKS,
    MAX_MAJOR_CHARACTERS,
    VOICE_PRESETS,
)

LOGS_DIR = DATA_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)


def _write_chapter_trace(chapter_id: int, lines_log: list[str]) -> Path:
    """将本章完整的导演选角与纠错溯源日志写入 backend/data/logs/chapter_<id>.log"""
    log_path = LOGS_DIR / f"chapter_{chapter_id}.log"
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = f"===== Chapter {chapter_id} Director Trace ({stamp}) =====\n"
    content = header + "\n".join(lines_log) + "\n"
    log_path.write_text(content, encoding="utf-8")
    for line in lines_log:
        print(f"[Director-Ch{chapter_id}] {line}")
    return log_path

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=ARK_BASE_URL, api_key=ARK_API_KEY)
    return _client


def _chunk_chapter_text(text: str, max_chars: int = 3800) -> list[str]:
    """按段落将长章节切分为适合 LLM 一次性精准标注的文本块（默认 3800 字，常规章节整章一次分析，确保前后文角色身份完全统一）。"""
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for p in paragraphs:
        if buf and buf_len + len(p) > max_chars:
            chunks.append("\n".join(buf))
            buf = [p]
            buf_len = len(p)
        else:
            buf.append(p)
            buf_len += len(p)
    if buf:
        chunks.append("\n".join(buf))
    return chunks


def _extract_json(raw: str) -> dict[str, Any]:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # 去除 ```json ... ``` 包裹
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.DOTALL)
    if fenced:
        raw = fenced.group(1)
    else:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            raw = raw[start : end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r",(\s*[}\]])", r"\1", raw)
        return json.loads(cleaned)


LLM_API_MODE = os.getenv("LLM_API_MODE", "auto").strip().lower()


def _use_responses_api() -> bool:
    mode = os.getenv("LLM_API_MODE", LLM_API_MODE).strip().lower()
    if mode == "responses":
        return True
    if mode == "chat":
        return False
    return "volces.com" in (ARK_BASE_URL or "").lower()


def _call_ark_llm(prompt: str) -> dict[str, Any]:
    client = _get_client()
    last_err: Exception | None = None
    use_responses = _use_responses_api()
    for attempt in range(3):
        try:
            if attempt > 0:
                time.sleep(1.5 * attempt)
            if use_responses:
                response = client.responses.create(
                    model=ARK_MODEL,
                    input=[{"role": "user", "content": prompt}],
                    extra_body={"thinking": {"type": "disabled"}},
                )
                text = getattr(response, "output_text", None)
                if not text:
                    parts = []
                    for item in getattr(response, "output", []) or []:
                        for content in getattr(item, "content", []) or []:
                            t = getattr(content, "text", None)
                            if t:
                                parts.append(t)
                    text = "\n".join(parts)
            else:
                kwargs = {
                    "model": ARK_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": min(0.7, 0.2 + 0.15 * attempt),
                    "response_format": {"type": "json_object"},
                }
                try:
                    response = client.chat.completions.create(**kwargs)
                except Exception as req_err:
                    if "response_format" in str(req_err).lower():
                        kwargs.pop("response_format", None)
                        response = client.chat.completions.create(**kwargs)
                    else:
                        raise
                text = response.choices[0].message.content if response.choices else None
            if not text:
                raise RuntimeError(f"LLM 返回内容为空: {response}")
            return _extract_json(text)
        except Exception as e:
            last_err = e
            print(f"[Director] LLM attempt {attempt + 1}/3 failed: {e}")
    raise RuntimeError(f"LLM 连续 3 次调用失败: {last_err}")


# TTS 响应最稳定、无怪异腔调的 8 个标准演播情绪枚举
STANDARD_EMOTIONS = ("平静", "温和", "严肃", "焦急", "愤怒", "悲伤", "嘲讽", "惊讶")

# 严格年龄段兼容矩阵：严禁把少年声线分给中年/老年角色，或把老年声线分给少年
COMPATIBLE_AGES: dict[str, tuple[str, ...]] = {
    "youth": ("youth", "young_adult"),
    "young_adult": ("young_adult",),
    "middle_aged": ("middle_aged",),
    "elder": ("elder",),
}


def _normalize_emotion(raw_emotion: str, is_narrator: bool) -> str:
    if is_narrator:
        return "沉稳叙述"
    e = (raw_emotion or "").strip()
    if e in STANDARD_EMOTIONS:
        return e
    # 兜底映射常见近义词到 8 个标准枚举
    mapping = [
        (("怒", "斥", "吼", "恨", "愤", "暴"), "愤怒"),
        (("悲", "痛", "哭", "泣", "哽", "哀", "惨", "叹", "落寞", "伤"), "悲伤"),
        (("急", "慌", "恐", "怕", "惊慌", "催", "紧张"), "焦急"),
        (("讽", "嘲", "嗤", "冷笑", "不屑", "戏谑", "挑衅"), "嘲讽"),
        (("惊", "愕", "愣", "诧", "骇"), "惊讶"),
        (("严", "冷", "威", "沉", "果断", "果决", "郑重", "质问", "肃", "厉"), "严肃"),
        (("温", "柔", "笑", "欣", "慰", "劝", "慈", "关怀", "亲切"), "温和"),
    ]
    for keywords, target in mapping:
        if any(k in e for k in keywords):
            return target
    return "平静"


def _pick_voice_for_character(
    gender: str,
    age_group: str,
    role_tier: str,
    existing_characters: list[dict[str, Any]],
    chapter_used_voices: set[str] | None = None,
) -> tuple[str, str]:
    """
    严格性别 + 年龄段硬门控 + 同章防撞音选角策略：
    - 统计全书各音色使用次数，以及本章已占用音色 `chapter_used_voices`。
    - 绝不因为超过 8 个主角就把后续所有角色一股脑塞进同一个兜底音色导致「两人对戏同一声优」！
    - 优先挑选「性别完全一致 + 年龄段匹配 + 本章尚未使用 + 全书使用次数最少」的专属音色。
    """
    gender = (gender or "unknown").lower()
    age_group = (age_group or "young_adult").lower()
    role_tier = (role_tier or "minor").lower()
    chapter_used = chapter_used_voices or set()

    # 统计全书非旁白角色的音色使用频次
    usage_count: dict[str, int] = {}
    for c in existing_characters:
        if c.get("role_tier") != "narrator":
            vid = c.get("voice_id", "")
            usage_count[vid] = usage_count.get(vid, 0) + 1

    # 候选非旁白声优池
    pool = [v for v in VOICE_PRESETS.values() if v.tier != "narrator"]
    gender_matched = [v for v in pool if gender == "unknown" or v.gender == gender]
    if not gender_matched:
        gender_matched = pool

    allowed_ages = COMPATIBLE_AGES.get(age_group, ("young_adult",))

    def _select_best(candidates: list[Any]) -> str | None:
        if not candidates:
            return None
        # 第一优先级：本章未占用；第二优先级：全书使用次数最少；第三优先级：major 声优优先于 fallback
        candidates_sorted = sorted(
            candidates,
            key=lambda v: (
                1 if v.voice_id in chapter_used else 0,
                usage_count.get(v.voice_id, 0),
                0 if v.tier == "major" else 1,
            ),
        )
        return candidates_sorted[0].voice_id

    # 1. 老年角色优先老年男女声线；若同章已出现同性别长者，则退一步借用成熟声线防撞音
    if age_group == "elder":
        elder_pool = [v for v in gender_matched if v.age_group == "elder"]
        pick = _select_best([v for v in elder_pool if v.voice_id not in chapter_used])
        if pick:
            return pick, role_tier
        mature_pool = [v for v in gender_matched if v.age_group == "middle_aged" and v.voice_id not in chapter_used]
        pick = _select_best(mature_pool)
        if pick:
            return pick, role_tier
        return ("fallback_elder_female" if gender == "female" else "fallback_elder"), role_tier

    # 2. 精确同龄 + 本章未使用
    exact_free = [v for v in gender_matched if v.age_group == age_group and v.voice_id not in chapter_used]
    if pick := _select_best(exact_free):
        return pick, role_tier

    # 3. 兼容年龄段 + 本章未使用（如 youth↔young_adult，或中年同章撞音时可借用 young_adult 沉稳/侠客声线，但绝不借用 youth 少年声线）
    compat_ages = set(allowed_ages)
    if age_group == "middle_aged":
        compat_ages.add("young_adult")
    compat_free = [v for v in gender_matched if v.age_group in compat_ages and v.voice_id not in chapter_used]
    if pick := _select_best(compat_free):
        return pick, role_tier

    # 4. 实在全部被同章占满时，按精确同龄选全书最少用的
    exact_all = [v for v in gender_matched if v.age_group == age_group]
    if pick := _select_best(exact_all):
        return pick, role_tier

    if gender == "female":
        return ("female_warm" if age_group == "middle_aged" else "fallback_female"), role_tier
    return ("fallback_male_mature" if age_group == "middle_aged" else "fallback_male"), role_tier


def _build_name_lookup(characters: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for c in characters:
        lookup[c["name"]] = c
        for alias in c.get("aliases", []):
            if alias:
                lookup[alias] = c
    return lookup


def _find_existing_character(
    name: str,
    aliases: list[str],
    gender: str,
    lookup: dict[str, dict[str, Any]],
    existing_chars: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """
    三层身份归并匹配，防止跨章出现重复角色（例如第1章「苏清雪」与第2章「苏姑娘」）：
    1. 标准名精确命中
    2. 任意别名精确命中
    3. 「单字姓 + 常见称谓（姑娘/公子/小姐/夫人/先生/将军/大夫）」唯一同性别姓氏命中
    """
    if name in lookup:
        return lookup[name]
    for a in aliases:
        if a in lookup:
            return lookup[a]

    honorific_match = re.match(r"^([\u4e00-\u9fa5])(姑娘|小姐|公子|先生|夫人|大夫|将军|少爷|长老)$", name)
    if honorific_match:
        surname, title = honorific_match.group(1), honorific_match.group(2)
        expected_gender = "female" if title in ("姑娘", "小姐", "夫人") else "male"
        if gender in ("male", "female"):
            expected_gender = gender
        candidates = [
            c
            for c in existing_chars
            if c.get("role_tier") != "narrator"
            and len(c["name"]) >= 2
            and c["name"].startswith(surname)
            and c.get("gender") in (expected_gender, "unknown")
        ]
        if len(candidates) == 1:
            return candidates[0]
    return None


def analyze_chapter(book_id: int, chapter_id: int, chapter_title: str, content: str) -> tuple[str, list[dict[str, Any]]]:
    """
    调用 GLM-5.3 Flash 分析整章内容，返回 (bgm_mood, script_lines)。
    同时增量更新本书的 SQLite `characters` 档案，确保跨章音色绝对一致。
    """
    chunks = _chunk_chapter_text(content, max_chars=3800)
    all_lines: list[dict[str, Any]] = []
    bgm_moods: list[str] = []
    chapter_used_voices: set[str] = set()
    # 自动衔接上一章（尤其是切分后的「上→下」子章）结尾 4 句上下文，确保跨章人物与对话轮次无缝连贯
    prev_tail = db.get_previous_chapter_tail_lines(book_id, chapter_id, limit=4)
    prev_context_summary = (
        "\n".join(f"{l['speaker_name']}：{l['text'][:80]}" for l in prev_tail) if prev_tail else ""
    )
    trace: list[str] = [
        f"book_id={book_id}, chapter_id={chapter_id}, title={chapter_title}, chars={len(content)}, chunks={len(chunks)}, inherited_prev_lines={len(prev_tail)}"
    ]

    # 动态读取本书当前绑定的旁白音色（支持用户在角色表随时切换云健/青云/夜阑/知秋）
    init_chars = db.list_characters(book_id)
    narrator_row = next((c for c in init_chars if c["name"] == "旁白" or c["role_tier"] == "narrator"), None)
    narrator_voice_id = narrator_row["voice_id"] if narrator_row else DEFAULT_NARRATOR_VOICE_ID

    # 章节标题本身作为第一句旁白
    if chapter_title:
        all_lines.append(
            {
                "speaker_name": "旁白",
                "voice_id": narrator_voice_id,
                "text": chapter_title,
                "emotion": "沉稳庄重，引出章节",
                "pause_ms": 650,
            }
        )

    for chunk_idx, chunk in enumerate(chunks, start=1):
        existing_chars = db.list_characters(book_id)
        existing_summary = [
            {
                "name": c["name"],
                "aliases": c["aliases"],
                "gender": c["gender"],
                "age_group": c["age_group"],
                "description": c.get("description", ""),
            }
            for c in existing_chars
            if c["role_tier"] != "narrator"
        ]

        prev_ctx_block = (
            f"\n【上一段结尾上下文（仅供衔接对话轮次，不要重复输出上一段内容）】：\n{prev_context_summary}\n"
            if prev_context_summary
            else ""
        )

        prompt = f"""你是一位顶级的有声书配音导演。请将下面的中文小说片段拆解为严格 JSON 格式的配音剧本，并精准识别每一句对话的真实说话人。

【本书已建档的角色表（请仔细核对姓名、别名与人设描述 `description`，仅在确定是同一人物时才沿用已有标准名）】：
{json.dumps(existing_summary, ensure_ascii=False)}
{prev_ctx_block}
【铁律（务必逐条核对）】：
1. **严禁张冠李戴**：绝不可仅仅因为同属某地域或泛称（例如同为「东陆」「蛮族」「年轻人」）就把一个新出场角色（如东陆年轻武士）错误归并给已有角色（如年长的东陆大夫）！必须核对身份与 `description`。
2. **全章身份统一**：如果某角色在前文被称为「年轻人」「东陆武士」等无名代称，但在后文揭晓了真实姓名（如「谢圭」），请将**整段所有属于他的台词统一标注为真实姓名**，并把前文代称写入 `aliases`！
3. **逐句核对自我指称与对话轮次**：如果台词中出现「我姓X」「我是X」（例如「我姓龙格」「我是他们的首领」），说话人**必须**是对应姓氏/身份的角色，严禁把 A、B 两人对话顺序搞反！
4. 完整保留原文意思与每一句话，不要遗漏正文，也不要自行编造剧情；将对话（引号内人物说话）与旁白（环境/动作/心理描写）准确切分。
5. **保持旁白流畅连贯**：连续的旁白段落请**保持为一个完整的旁白条目**（每条约 40~150 字），**绝对不要把同一段旁白拆成一个个零碎的单句**！所有旁白的 `emotion` 统一填 "沉稳叙述"。
6. 对话行直接去掉外层引号，speaker 填说话人的标准名；非对话行 speaker 严格填 "旁白"。若原文开头重复出现了与章节标题相同的纯标题行（如单个“一”），请省略不要重复输出。
7. **绝不遗漏建档**：`lines` 中出现的每一位非「旁白」说话人，只要不在上方「已建档角色表」中，就**必须全部列入 `new_characters`**（准确填写 `gender` 与 `age_group`，严禁漏写）：
   - `name`：标准姓名（如“林风”、“谢圭”、“阿苏勒”）
   - `aliases`：本段中该角色的其他称呼/简称数组（如 ["东陆年轻人", "年轻人"]）
   - `gender`：只能是 "male" / "female" / "unknown"（请根据上下文「她/女子/姑娘/夫人」或「他/公子/武士」准确判断，绝不乱填 unknown）
   - `age_group`：只能是 "youth"（少年/少女）/ "young_adult"（青年）/ "middle_aged"（中年）/ "elder"（老年，如「老掌柜」「老妇」「长老」）
   - `role_tier`：主角或有姓名的重要配角填 "major"，无名路人/守卫/斥候等填 "minor"
   - `description`：一句简短人设特征（写明职业/身份，避免混淆）
8. 仅对**角色对话**标注情绪 `emotion`，**必须且只能**从这 8 个标准演播枚举中选一个：["平静", "温和", "严肃", "焦急", "愤怒", "悲伤", "嘲讽", "惊讶"]，严禁自造四字文学情绪词！停顿 `pause_ms`（240~450）。
9. 评估本段整体配乐氛围 `bgm_mood`：只能从 ["calm", "tense", "epic", "romantic", "melancholy", "mysterious"] 选一个。

【输出格式（只输出纯 JSON，不要有任何额外解释文字）】：
{{
  "bgm_mood": "mysterious",
  "new_characters": [
    {{
      "name": "沈青舟",
      "aliases": ["年轻人"],
      "gender": "male",
      "age_group": "young_adult",
      "role_tier": "major",
      "description": "沉着冷静的年轻剑客"
    }}
  ],
  "lines": [
    {{"speaker": "旁白", "text": "夜色如墨。", "emotion": "沉稳叙述", "pause_ms": 400}},
    {{"speaker": "沈青舟", "text": "谁在外面？", "emotion": "严肃", "pause_ms": 350}}
  ]
}}

【小说正文（第 {chunk_idx}/{len(chunks)} 段）】：
{chunk}
"""

        data = _call_ark_llm(prompt)
        if data.get("bgm_mood"):
            bgm_moods.append(str(data["bgm_mood"]))

        raw_new_chars = data.get("new_characters", []) or []
        raw_lines = data.get("lines", []) or []
        trace.append(
            f"chunk {chunk_idx}/{len(chunks)}: bgm_mood={data.get('bgm_mood')}, "
            f"raw_new_characters={[c.get('name') for c in raw_new_chars]}, raw_lines={len(raw_lines)}"
        )

        # 1. 注册或更新 LLM 明确返回的 new_characters
        lookup = _build_name_lookup(existing_chars)
        for nc in raw_new_chars:
            cname = str(nc.get("name", "")).strip()
            if not cname or cname in ("旁白", "叙述者", "Narrator"):
                continue
            aliases = [str(a).strip() for a in (nc.get("aliases") or []) if str(a).strip()]

            matched = _find_existing_character(
                cname, aliases, str(nc.get("gender", "unknown")), lookup, existing_chars
            )
            if matched:
                trace.append(f"  merge existing: {cname} (aliases={aliases}) -> {matched['name']} ({matched['voice_id']}, locked={matched.get('voice_locked', 0)})")
                db.upsert_character(
                    book_id=book_id,
                    name=matched["name"],
                    aliases=aliases + [cname],
                    gender=str(nc.get("gender", matched["gender"])),
                    age_group=matched["age_group"],
                    role_tier=matched["role_tier"],
                    voice_id=matched["voice_id"],
                    description=str(nc.get("description", "")),
                )
            else:
                voice_id, final_tier = _pick_voice_for_character(
                    gender=str(nc.get("gender", "unknown")),
                    age_group=str(nc.get("age_group", "young_adult")),
                    role_tier=str(nc.get("role_tier", "minor")),
                    existing_characters=existing_chars,
                    chapter_used_voices=chapter_used_voices,
                )
                chapter_used_voices.add(voice_id)
                trace.append(
                    f"  new char: {cname} (gender={nc.get('gender')}, age={nc.get('age_group')}, tier={final_tier}) -> {voice_id}"
                )
                db.upsert_character(
                    book_id=book_id,
                    name=cname,
                    aliases=aliases,
                    gender=str(nc.get("gender", "unknown")),
                    age_group=str(nc.get("age_group", "young_adult")),
                    role_tier=final_tier,
                    voice_id=voice_id,
                    description=str(nc.get("description", "")),
                )
                existing_chars = db.list_characters(book_id)
                lookup = _build_name_lookup(existing_chars)

        # 1.5 通用根治：检查 lines 中是否有被 LLM 漏掉未建档的说话人，统一做精准 LLM 补建档（绝不靠脆弱正则乱猜性别！）
        existing_chars = db.list_characters(book_id)
        lookup = _build_name_lookup(existing_chars)
        missing_speakers: list[str] = []
        for item in raw_lines:
            sp = str(item.get("speaker", "旁白")).strip() or "旁白"
            if sp in ("旁白", "叙述者", "Narrator") or sp in lookup or sp in missing_speakers:
                continue
            matched = _find_existing_character(sp, [], "unknown", lookup, existing_chars)
            if matched:
                lookup[sp] = matched
                trace.append(f"  line speaker matched by honorific/alias: {sp} -> {matched['name']} ({matched['voice_id']})")
            else:
                missing_speakers.append(sp)

        if missing_speakers:
            trace.append(f"  [BACKFILL] LLM omitted {missing_speakers} from new_characters -> running targeted backfill")
            backfilled = _backfill_missing_characters(missing_speakers, chunk)
            for bc in backfilled:
                cname = bc["name"]
                if cname in lookup:
                    continue
                voice_id, final_tier = _pick_voice_for_character(
                    gender=bc["gender"],
                    age_group=bc["age_group"],
                    role_tier=bc["role_tier"],
                    existing_characters=existing_chars,
                    chapter_used_voices=chapter_used_voices,
                )
                chapter_used_voices.add(voice_id)
                trace.append(
                    f"  [BACKFILL] {cname} (gender={bc['gender']}, age={bc['age_group']}, desc={bc['description']}) -> {voice_id}"
                )
                db.upsert_character(
                    book_id=book_id,
                    name=cname,
                    aliases=[],
                    gender=bc["gender"],
                    age_group=bc["age_group"],
                    role_tier=final_tier,
                    voice_id=voice_id,
                    description=bc["description"],
                )
                existing_chars = db.list_characters(book_id)
                lookup = _build_name_lookup(existing_chars)

        # 2. 解析台词并绑定最终 voice_id
        for item in raw_lines:
            line_text = str(item.get("text", "")).strip()
            if not line_text:
                continue
            raw_speaker = str(item.get("speaker", "旁白")).strip() or "旁白"
            if raw_speaker in ("旁白", "叙述者", "Narrator"):
                speaker_name = "旁白"
                voice_id = narrator_voice_id
            elif raw_speaker in lookup:
                char = lookup[raw_speaker]
                speaker_name = char["name"]
                voice_id = char["voice_id"]
                chapter_used_voices.add(voice_id)
            else:
                # 若 LLM 在 lines 里提到了未放进 new_characters 的角色，结合称呼与正文上下文智能推断性别与年龄，绝不盲目硬塞 unknown
                inferred_gender, inferred_age = _infer_character_traits(raw_speaker, chunk)
                voice_id, final_tier = _pick_voice_for_character(
                    gender=inferred_gender,
                    age_group=inferred_age,
                    role_tier="minor",
                    existing_characters=existing_chars,
                    chapter_used_voices=chapter_used_voices,
                )
                chapter_used_voices.add(voice_id)
                db.upsert_character(
                    book_id=book_id,
                    name=raw_speaker,
                    aliases=[],
                    gender=inferred_gender,
                    age_group=inferred_age,
                    role_tier=final_tier,
                    voice_id=voice_id,
                    description="章节中自动识别的角色",
                )
                existing_chars = db.list_characters(book_id)
                lookup = _build_name_lookup(existing_chars)
                speaker_name = raw_speaker

            all_lines.append(
                {
                    "speaker_name": speaker_name,
                    "voice_id": voice_id,
                    "text": line_text,
                    "emotion": _normalize_emotion(str(item.get("emotion", "平静")), is_narrator=(speaker_name == "旁白")),
                    "pause_ms": int(item.get("pause_ms", 350)),
                }
            )

        # 为下一段准备滚动尾部上下文（保留最后 4 句对话/旁白）
        tail_lines = all_lines[-4:]
        prev_context_summary = "\n".join(f"{l['speaker_name']}：{l['text'][:80]}" for l in tail_lines)

    # 3. 确定性纠错：自我指称（如「我姓龙格」）核对 + 同章角色防撞音自动分流
    latest_chars = db.list_characters(book_id)
    all_lines = _fix_self_identification_speakers(all_lines, latest_chars)
    all_lines = _resolve_chapter_voice_collisions(book_id, all_lines, latest_chars)

    # 合并连续碎裂的旁白行（避免逐句切分导致语调跳变），并去重开头重复标题
    all_lines = _post_process_lines(all_lines, chapter_title)

    # 选出本章主情绪氛围
    final_mood = max(set(bgm_moods), key=bgm_moods.count) if bgm_moods else "calm"
    db.save_script_lines(chapter_id, all_lines)

    # 汇总本章最终卡司与每角色台词数，落盘溯源日志
    cast_summary: dict[str, tuple[str, int]] = {}
    for l in all_lines:
        sp = l["speaker_name"]
        if sp != "旁白":
            vid, cnt = cast_summary.get(sp, (l["voice_id"], 0))
            cast_summary[sp] = (l["voice_id"], cnt + 1)
    trace.append(f"FINAL mood={final_mood}, total_lines={len(all_lines)}, cast={cast_summary}")
    _write_chapter_trace(chapter_id, trace)
    return final_mood, all_lines


def _post_process_lines(lines: list[dict[str, Any]], chapter_title: str) -> list[dict[str, Any]]:
    """
    1. 过滤紧跟章节标题之后的重复标题行（如正文第一行又写了“一”或“第一章 xxx”）。
    2. 将连续的旁白行合并为 150 字以内的自然连贯段落，确保语音语调平稳流畅。
    """
    if not lines:
        return lines

    cleaned: list[dict[str, Any]] = []
    norm_title = re.sub(r"\s+", "", chapter_title or "")

    for idx, line in enumerate(lines):
        # 跳过紧跟标题后的重复标题
        if idx == 1 and norm_title:
            norm_text = re.sub(r"\s+", "", line["text"])
            if norm_text == norm_title or (len(norm_text) <= 4 and norm_title.endswith(norm_text)):
                continue

        is_same_narrator = (
            cleaned
            and idx > 1  # 不把正文和章节标题合并在一起
            and line["speaker_name"] == "旁白"
            and cleaned[-1]["speaker_name"] == "旁白"
            and len(cleaned[-1]["text"]) + len(line["text"]) <= 155
        )
        is_same_character_dialogue = (
            cleaned
            and idx > 1
            and line["speaker_name"] != "旁白"
            and cleaned[-1]["speaker_name"] == line["speaker_name"]
            and cleaned[-1]["voice_id"] == line["voice_id"]
            and len(cleaned[-1]["text"]) + len(line["text"]) <= 130
        )

        if is_same_narrator:
            sep = "" if cleaned[-1]["text"].endswith(("。", "！", "？", "…", "”", "：", "；")) else "。"
            cleaned[-1]["text"] = cleaned[-1]["text"] + sep + line["text"]
            cleaned[-1]["emotion"] = "沉稳叙述"
            cleaned[-1]["pause_ms"] = 320
        elif is_same_character_dialogue:
            sep = "" if cleaned[-1]["text"].endswith(("。", "！", "？", "…", "”", "：", "；")) else "，"
            cleaned[-1]["text"] = cleaned[-1]["text"] + sep + line["text"]
            # 若两条连续台词情绪不同，优先保留非“平静”的强情绪
            if cleaned[-1]["emotion"] == "平静" and line.get("emotion") != "平静":
                cleaned[-1]["emotion"] = line["emotion"]
            cleaned[-1]["pause_ms"] = max(int(cleaned[-1].get("pause_ms", 320)), int(line.get("pause_ms", 320)))
        else:
            item = dict(line)
            if item["speaker_name"] == "旁白" and idx > 0:
                item["emotion"] = "沉稳叙述"
            cleaned.append(item)

    return cleaned


def _fix_self_identification_speakers(
    lines: list[dict[str, Any]],
    characters: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    确定性自指纠错：
    若某句对话明确出现「我姓X」「我叫X」（例如「我姓龙格」），但当前标注的说话人姓名并不包含该姓氏，
    且本章出场角色中存在唯一以该姓氏开头的角色（如「龙格真煌」），则自动纠正说话人与音色。
    """
    char_by_name = {c["name"]: c for c in characters if c.get("role_tier") != "narrator"}
    chapter_speakers = {l["speaker_name"] for l in lines if l["speaker_name"] != "旁白"}
    surname_pattern = re.compile(r"我姓([\u4e00-\u9fa5]{1,2})")

    for line in lines:
        if line["speaker_name"] == "旁白":
            continue
        m = surname_pattern.search(line["text"])
        if not m:
            continue
        surname = m.group(1)
        cur_name = line["speaker_name"]
        if cur_name.startswith(surname):
            continue
        # 在本章已出场角色里找以该姓氏开头的人物
        candidates = [name for name in chapter_speakers if name.startswith(surname) and name in char_by_name]
        if len(candidates) == 1:
            target = char_by_name[candidates[0]]
            print(
                f"[Director] Self-ID fix: '{line['text'][:24]}...' "
                f"reassigned from {cur_name} -> {target['name']} ({target['voice_id']})"
            )
            line["speaker_name"] = target["name"]
            line["voice_id"] = target["voice_id"]
    return lines


def _resolve_chapter_voice_collisions(
    book_id: int,
    lines: list[dict[str, Any]],
    characters: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    同章防撞音兜底：
    如果同一章内有两个不同角色共享了同一个 voice_id（例如旧档案里多个中年男都被塞进了雷震），
    保留本章台词更多的那位，为另一位自动分配一个同性别、同年龄段且本章未使用的声优并写回档案。
    """
    char_by_name = {c["name"]: c for c in characters if c.get("role_tier") != "narrator"}
    line_counts: dict[str, int] = {}
    for l in lines:
        sp = l["speaker_name"]
        if sp != "旁白":
            line_counts[sp] = line_counts.get(sp, 0) + 1

    # 按优先级排序：用户手动锁定（voice_locked=1）绝对优先保住原声优，其次按本章台词数降序
    sorted_speakers = sorted(
        line_counts.keys(),
        key=lambda n: (
            0 if (char_by_name.get(n) or {}).get("voice_locked") else 1,
            -line_counts[n],
        ),
    )
    claimed_voices: set[str] = set()
    reassigned: dict[str, str] = {}

    for sp in sorted_speakers:
        char = char_by_name.get(sp)
        if not char:
            continue
        vid = char["voice_id"]
        # 用户手动锁定的声优永远不被自动改写
        if char.get("voice_locked"):
            claimed_voices.add(vid)
            continue
        if vid not in claimed_voices:
            claimed_voices.add(vid)
            continue

        # 发生同章撞音！为未锁定的次要角色挑选一个本章尚未被占用的性别+年龄兼容声优
        new_vid, _ = _pick_voice_for_character(
            gender=char.get("gender", "unknown"),
            age_group=char.get("age_group", "young_adult"),
            role_tier=char.get("role_tier", "minor"),
            existing_characters=characters,
            chapter_used_voices=claimed_voices,
        )
        if new_vid != vid:
            print(f"[Director] Same-chapter voice collision resolved: {sp} {vid} -> {new_vid}")
            db.update_character_voice(char["id"], new_vid, locked=False)
            char["voice_id"] = new_vid
            claimed_voices.add(new_vid)
            reassigned[sp] = new_vid

    if reassigned:
        for l in lines:
            if l["speaker_name"] in reassigned:
                l["voice_id"] = reassigned[l["speaker_name"]]
    return lines


def _infer_character_traits(name: str, chunk_text: str) -> tuple[str, str]:
    """
    当 LLM 遗漏在 new_characters 中建档时，结合角色称呼与正文中该角色前后 100 字上下文，
    智能推断 (gender, age_group)，避免把「苏清雪」分给男声或把「老掌柜」分给少年声。
    """
    n = (name or "").strip()

    # 1. 强特征称呼判断年龄段
    age_group = "young_adult"
    if any(k in n for k in ("老", "婆", "姥", "爷", "翁", "长老", "太君", "老汉", "老妇")):
        age_group = "elder"
    elif any(k in n for k in ("大叔", "大伯", "叔", "婶", "伯", "掌柜", "将军", "大君", "王")):
        age_group = "middle_aged"
    elif any(k in n for k in ("少年", "少女", "孩", "童", "小丫")):
        age_group = "youth"

    # 2. 强特征称呼判断性别
    if any(k in n for k in ("姑娘", "女子", "夫人", "小姐", "婆婆", "姥", "婆", "娘", "妈", "姐", "妹", "公主", "王妃", "丫鬟", "女奴", "老妇", "婶", "姑")):
        return "female", age_group
    if any(k in n for k in ("公子", "爷", "汉", "大叔", "大伯", "兄", "弟", "王", "将军", "掌柜", "小二", "武士", "侠")):
        return "male", age_group

    # 3. 结合正文中该名字周围 100 字的代词与描写打分
    female_score = 0
    male_score = 0
    for m in re.finditer(re.escape(n), chunk_text):
        window = chunk_text[max(0, m.start() - 80) : min(len(chunk_text), m.end() + 80)]
        for kw in ("她", "女子", "少女", "姑娘", "眉目如画", "夫人", "佳人", "素衣女子", "裙", "红唇", "柔声"):
            if kw in window:
                female_score += 2
        for kw in ("他", "男子", "少年", "公子", "大汉", "胡须", "汉子", "剑眉"):
            if kw in window:
                male_score += 2

    if female_score > male_score:
        return "female", age_group
    if male_score > female_score:
        return "male", age_group

    # 4. 常见女性用字弱兜底
    if any(ch in n for ch in "雪瑶婉嫣莲荷蓉晴柔萱薇兰梅莺燕灵彤芷"):
        return "female", age_group
    return "male", age_group


def _backfill_missing_characters(missing_names: list[str], chunk_text: str) -> list[dict[str, Any]]:
    """
    当主导演 Prompt 偶发漏掉把某些 lines 里的说话人放进 new_characters 时，
    发起一次极轻量（~0.8s）的定向建档补全调用，由 GLM-5.3 Flash 基于正文语义精准判断每个漏网角色的
    gender / age_group / role_tier / description，彻底杜绝脆弱正则误判性别（如把「林风」误判为女声）。
    """
    prompt = f"""请根据下面的中文小说正文，准确判断以下角色的性别、年龄段和人设，只输出纯 JSON：
待建档角色列表：{json.dumps(missing_names, ensure_ascii=False)}

要求：
- `gender` 只能是 "male" 或 "female"（请严格依据上下文中该角色自身的描写与称谓判断，切勿把对话对象性别搞混！）
- `age_group` 只能是 "youth" / "young_adult" / "middle_aged" / "elder"
- `role_tier` 只能是 "major" / "minor"
- `description` 一句简短人设

输出格式：
{{"characters": [{{"name": "角色名", "gender": "male", "age_group": "young_adult", "role_tier": "major", "description": "简短人设"}}]}}

【正文】：
{chunk_text[:2500]}
"""
    results: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    try:
        data = _call_ark_llm(prompt)
        for item in data.get("characters", []) or []:
            nm = str(item.get("name", "")).strip()
            if nm:
                by_name[nm] = item
    except Exception as e:
        print(f"[Director] Backfill LLM failed ({e}), falling back to local heuristic")

    for name in missing_names:
        if name in by_name:
            item = by_name[name]
            g = str(item.get("gender", "male")).lower()
            if g not in ("male", "female"):
                g, _ = _infer_character_traits(name, chunk_text)
            a = str(item.get("age_group", "young_adult")).lower()
            if a not in ("youth", "young_adult", "middle_aged", "elder"):
                _, a = _infer_character_traits(name, chunk_text)
            t = str(item.get("role_tier", "minor")).lower()
            if t not in ("major", "minor"):
                t = "minor"
            results.append(
                {
                    "name": name,
                    "gender": g,
                    "age_group": a,
                    "role_tier": t,
                    "description": str(item.get("description", "正文补全识别角色")).strip(),
                }
            )
        else:
            g, a = _infer_character_traits(name, chunk_text)
            results.append(
                {
                    "name": name,
                    "gender": g,
                    "age_group": a,
                    "role_tier": "minor",
                    "description": "正文补全识别角色",
                }
            )
    return results


def classify_book_genre(title: str, author: str, sample_text: str) -> str:
    """
    导入新书时调用 GLM-5.3 Flash（~0.8s）自动识别小说题材，
    返回 7 大题材 ID 之一，自动挂载专属真人音乐包与题材推荐旁白。
    """
    options = "\n".join(
        f'- "{gid}": {info["name"]}（{info["description"]}）'
        for gid, info in GENRE_PACKS.items()
    )
    prompt = f"""请根据下面这部小说的书名、作者与开篇节选，判断它最适合以下 7 种有声书题材音乐包中的哪一种，只输出纯 JSON：
{options}

书名：{title}
作者：{author}
开篇节选：
{(sample_text or "")[:1200]}

输出格式：{{"genre": "wuxia_xianxia", "reason": "简短理由"}}
"""
    try:
        data = _call_ark_llm(prompt)
        g = str(data.get("genre", "")).strip()
        if g in GENRE_PACKS:
            print(f"[Director-Genre] 《{title}》 -> {g} ({data.get('reason', '')})")
            return g
    except Exception as e:
        print(f"[Director-Genre] Classification failed for 《{title}》: {e}")
    return DEFAULT_GENRE
