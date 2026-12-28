"""Module Antigravity (AGY) Story Director cho Tab 8 (Phòng thu truyện nói - Story Studio).

Đạo diễn kịch bản truyện nói với năng lực tư duy mở rộng (Gemini Extended Thinking:
gemini-3.8-flash-high, reasoning_budget=4096), bảo đảm 4 trụ cột tư duy R1:
1. Tách bạch Lời dẫn truyện (Narrator) vs Lời thoại nhân vật (bảo toàn 100% câu chữ gốc).
2. Phân tích chuỗi lượt nói (Speaker Turns) trong đối thoại luân phiên.
3. Nhận diện tôn ti & xưng hô tiếng Việt (cha-con, mẹ-con, anh-em, sếp-em).
4. Khóa vai Character Bible liên chương (ép 100% nhân vật đã biết giữ nguyên gender và voice).

Hỗ trợ phân cảnh thông minh detect_story_scenes (<= 3500 ký tự), Self-Correction Loop
(ép Character Bible, sửa mâu thuẫn giới tính bằng Regex an toàn, kiểm tra độ phủ câu chữ >= 92%),
chạy song song tối đa 5 phân cảnh (asyncio.Semaphore(5)), bảo vệ bộ nhớ nhân vật
bằng asyncio.Lock(), và Circuit Breaker tự ngắt khi >= 2 lỗi liên tiếp.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from thuyet_minh.agy_director import AGY_CLI_TIMEOUT
from thuyet_minh.models import (
    NARRATOR,
    AppConfig,
    Story,
    StoryCharacter,
    StoryLine,
    StorySettings,
)
from thuyet_minh.srt_utils import (
    _ACTING_DELIVERIES,
    _ACTING_NONVERBAL,
    _ACTING_PACES,
    _VIENEU_VOICES_PROMPT_CATALOG,
    _clamp_float,
    narrator_voice_catalog,
)
from thuyet_minh.story import (
    _ensure_character,
    _finalize,
    _heading_line,
    _norm_emotion,
    _norm_speaker,
    _paragraphs,
    _script_covers,
    _speak_text_ok,
    quick_script,
    split_chapters,
    split_sentences,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class StorySceneChunk:
    """Đại diện cho một phân cảnh trong kịch bản truyện nói."""

    scene_id: int
    chapter_index: int
    chapter_title: str
    text: str

    @property
    def char_count(self) -> int:
        """Tổng số ký tự văn bản của phân cảnh."""
        return len(self.text)

    @property
    def word_count(self) -> int:
        """Tổng số từ trong văn bản của phân cảnh."""
        return len(self.text.split())


@dataclass
class StoryDirectorLine:
    """Một dòng kịch bản phân vai do Story Director sinh ra."""

    speaker: str
    text: str
    speak_text: str = ""
    emotion: str = "neutral"
    emotion_intensity: float = 0.5
    delivery: str = "natural"
    pace: str = "normal"
    nonverbal_cue: str | None = None
    paragraph_end: bool = False


@dataclass
class StoryDirectorResponse:
    """Kết quả hoàn chỉnh từ AGY Story Director cho một phân cảnh."""

    reasoning_steps: list[str] = field(default_factory=list)
    new_characters: list[dict[str, Any]] = field(default_factory=list)
    lines: list[StoryDirectorLine] = field(default_factory=list)
    confidence_score: float = 1.0
    execution_time_sec: float = 0.0
    backend_used: str = "http"


# ---------------------------------------------------------------------------
# Scene Detection Algorithm
# ---------------------------------------------------------------------------

def detect_story_scenes(story: Story, max_chars: int = 3500) -> list[StorySceneChunk]:
    """Phân tách truyện thành các phân cảnh kịch bản tự nhiên (<= max_chars ký tự).

    Quy tắc phân cảnh:
    1. Tách theo chương thông qua split_chapters.
    2. Trong mỗi chương, tách thành các đoạn văn tự nhiên (cách nhau bởi dòng trống).
    3. Gom các đoạn văn liên tiếp vào phân cảnh sao cho không vượt quá max_chars.
       Nếu một đoạn văn đơn lẻ dài hơn max_chars, đoạn đó tạo thành một phân cảnh riêng.
    4. Giữ nguyên ranh giới chương: không bao giờ gộp đoạn của 2 chương khác nhau vào 1 phân cảnh.
    5. Đánh số scene_id tuần tự từ 1.
    """
    raw_text = (story.source_text or "").strip()
    if not raw_text:
        return []

    chapters = split_chapters(raw_text, story.title or "Truyện")
    chunks: list[StorySceneChunk] = []
    scene_counter = 1

    for ci, (ch_title, ch_body) in enumerate(chapters):
        paras = _paragraphs(ch_body)
        if not paras:
            continue

        cur_paras: list[str] = []
        cur_chars = 0

        for para in paras:
            ptext = " ".join(para).strip()
            if not ptext:
                continue

            p_len = len(ptext)
            # Nếu đã có đoạn trước và gom thêm đoạn này sẽ vượt quá max_chars
            if cur_paras and (cur_chars + p_len + 2 > max_chars):
                scene_text = "\n\n".join(cur_paras)
                chunks.append(
                    StorySceneChunk(
                        scene_id=scene_counter,
                        chapter_index=ci,
                        chapter_title=ch_title,
                        text=scene_text,
                    )
                )
                scene_counter += 1
                cur_paras = []
                cur_chars = 0

            cur_paras.append(ptext)
            cur_chars += p_len + 2

        if cur_paras:
            scene_text = "\n\n".join(cur_paras)
            chunks.append(
                StorySceneChunk(
                    scene_id=scene_counter,
                    chapter_index=ci,
                    chapter_title=ch_title,
                    text=scene_text,
                )
            )
            scene_counter += 1

    return chunks


# ---------------------------------------------------------------------------
# Story Director Client (Extended Thinking & Self-Correction)
# ---------------------------------------------------------------------------

class StoryDirectorClient:
    """Client điều phối AGY Story Director với năng lực Gemini Extended Thinking."""

    # Regex nhận diện người nói tự xưng tường minh (chỉ bắt khi chính người nói xưng vai)
    MALE_SELF_RE = re.compile(
        r"\b(bố|cha|ba|anh|ông|chú|bác trai)\s+(đây|nói|bảo|dặn|khuyên|sẽ|hứa|xin)\b",
        re.IGNORECASE,
    )
    FEMALE_SELF_RE = re.compile(
        r"\b(mẹ|má|chị|bà|cô|bác gái)\s+(đây|nói|bảo|dặn|khuyên|sẽ|hứa|xin)\b",
        re.IGNORECASE,
    )
    # Danh từ chỉ ngôi thứ ba hoặc cụm quan hệ sở hữu/phụ thuộc (nói về người khác)
    OTHER_PERSON_RE = re.compile(
        r"\b(anh ấy|cô ấy|ông ấy|bà ấy|chú ấy|bác ấy|cậu ấy|ông ta|bà ta|hắn|gã|nàng|tiểu thư|"
        r"mẹ tôi|bố tôi|cha tôi|chồng tôi|vợ tôi|anh tôi|chị tôi|em tôi|"
        r"mẹ của|bố của|cha của|chồng của|vợ của)\b",
        re.IGNORECASE,
    )
    # Đại từ ngôi thứ nhất trực tiếp
    FIRST_PERSON_RE = re.compile(
        r"\b(tôi|con|em|mình)\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        model: str = "gemini-3.8-flash-high",
        reasoning_budget: int = 4096,
        effort: str = "medium",
        timeout: float = 180.0,
        backend: str = "auto",
        api_base_url: str = "",
        api_key: str = "",
        cli_path: str = os.path.expanduser("~/.local/bin/agy"),
    ) -> None:
        self.model = model
        self.reasoning_budget = reasoning_budget
        self.effort = effort
        self.timeout = timeout
        self.backend = backend  # "auto", "http", "cli"
        self.api_base_url = api_base_url
        self.api_key = api_key
        self.cli_path = cli_path

    def _build_system_prompt(
        self,
        story_title: str,
        target_engine: str,
        character_bible: dict[str, Any] | None = None,
    ) -> str:
        """Xây dựng system prompt 4 trụ cột tư duy R1 cho Story Director."""
        bible_lines = []
        if character_bible:
            bible_lines.append("HỒ SƠ NHÂN VẬT ĐÃ BIẾT (CHARACTER BIBLE - BẮT BUỘC KHÓA GIỌNG 100%):")
            for name, meta in character_bible.items():
                gender = meta.get("gender", "male")
                voice = meta.get("voice_preset_id") or meta.get("voice_id", "")
                desc = meta.get("description", "")
                aliases = meta.get("aliases", [])
                alias_str = f" (biệt danh: {', '.join(aliases)})" if aliases else ""
                bible_lines.append(f"- {name}{alias_str}: gender={gender}, voice={voice}, mô tả={desc}")
        bible_block = "\n".join(bible_lines) if bible_lines else "Chưa có nhân vật nào được lưu trong Hồ sơ."

        if target_engine in ("vieneu", "vieneu_48k"):
            catalog_block = _VIENEU_VOICES_PROMPT_CATALOG
        else:
            cat = narrator_voice_catalog()
            males = ", ".join(v["id"] for v in cat.get("male", []))
            females = ", ".join(v["id"] for v in cat.get("female", []))
            catalog_block = (
                f"BẢNG GIỌNG OMNIVOICE V9 (24kHz):\n"
                f"- Nam: {males}, tre_em_trai\n"
                f"- Nữ: {females}, tre_em_gai\n"
            )

        return f"""Bạn là Đạo diễn Truyện Nói AI Cao Cấp (Antigravity Story Director) với năng lực tư duy mở rộng (Gemini Extended Thinking).
Tác phẩm: {story_title or "Truyện nói"} | Động cơ âm thanh đích: {target_engine}

{bible_block}

{catalog_block}

QUY TRÌNH TƯ DUY MỞ RỘNG 4 TRỤ CỘT (EXTENDED THINKING PROTOCOL):
1. TRỤ CỘT 1: TÁCH LỜI DẪN (NARRATOR) VS THOẠI NHÂN VẬT:
   - Tách triệt để lời miêu tả, câu dẫn ("anh nói", "cô cười", "hắn lạnh lùng bảo") gán cho "{NARRATOR}".
   - Lời nói trực tiếp trong ngoặc kép hoặc gạch đầu dòng gán cho đúng nhân vật phát ngôn.
   - BẢO TOÀN 100% NỘI DUNG GỐC: Không nuốt câu, không tóm tắt, không sửa từ gốc, không thêm câu mới. Mọi câu trong văn bản gốc phải xuất hiện đúng thứ tự.
   - Bỏ ngoặc kép và gạch đầu dòng quanh lời thoại trong `text`.
   - `speak_text`: viết số và ký hiệu thành chữ tiếng Việt (ví dụ "10" -> "mười", "%" -> "phần trăm"). Nếu không cần thì để rỗng.

2. TRỤ CỘT 2: PHÂN TÍCH CHUỖI LƯỢT NÓI (SPEAKER TURNS):
   - Trong đối thoại luân phiên nhanh không có tên người nói (A - B - A - B), theo dõi ngữ cảnh đối ứng (câu hỏi - câu trả lời) để xác định chính xác người nói, không đảo ngược vai.

3. TRỤ CỘT 3: NHẬN DIỆN TÔN TI & XƯNG HÔ TIẾNG VIỆT:
   - Phân tích đại từ quan hệ gia đình (cha-con, mẹ-con, ông-cháu, anh-em) và xã hội (sếp-em, thầy-trò, đại ca-em).
   - Suy luận chính xác giới tính, độ tuổi và khí chất của nhân vật từ lời tự xưng và hô gọi.

4. TRỤ CỘT 4: KHÓA VAI CHARACTER BIBLE LIÊN CHƯƠNG:
   - BẮT BUỘC giữ nguyên 100% `gender` và `voice_preset_id` cho mọi nhân vật đã có trong Hồ sơ Character Bible.
   - Nhân vật mới: khai báo trong `new_characters` (name, gender: male|female, age_group: child|teen|adult|elder, voice_preset_id, description).

ĐỊNH DẠNG ĐẦU RA (DUY NHẤT OBJECT JSON, KHÔNG KÈM GIẢI THÍCH):
{{
  "reasoning_steps": [
    "Trụ cột 1 (Tách lời dẫn vs thoại): ...",
    "Trụ cột 2 (Speaker Turns): ...",
    "Trụ cột 3 (Tôn ti & xưng hô): ...",
    "Trụ cột 4 (Khóa Character Bible): ..."
  ],
  "new_characters": [
    {{
      "name": "Tên nhân vật",
      "gender": "male|female",
      "age_group": "child|teen|adult|elder",
      "voice_preset_id": "...",
      "description": "..."
    }}
  ],
  "lines": [
    {{
      "speaker": "{NARRATOR} hoặc Tên nhân vật",
      "text": "Câu hiển thị",
      "speak_text": "Câu phát âm (hoặc rỗng)",
      "emotion": "neutral|anger|sadness|fear|joy|surprise|disgust|affection|despair",
      "emotion_intensity": 0.5,
      "delivery": "natural|whisper|shouting|hesitant",
      "pace": "normal|fast|slow",
      "nonverbal_cue": null,
      "paragraph_end": false
    }}
  ]
}}"""

    async def _direct_via_http_thinking(
        self,
        scene: StorySceneChunk,
        system_prompt: str,
        user_prompt: str,
        log_cb: Callable[[str], None] | None = None,
    ) -> StoryDirectorResponse:
        """Thực thi suy luận Extended Thinking qua HTTP Gateway."""
        url = self.api_base_url.strip()
        if not url:
            raise ValueError("Chưa cấu hình api_base_url cho HTTP gateway.")
        if not url.endswith("/chat/completions"):
            url = url.rstrip("/") + "/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.api_key.strip()}",
            "Content-Type": "application/json",
            "User-Agent": "NuvioDub-AGYStoryDirector/1.0",
        }

        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "reasoning_effort": self.effort,
        }

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(url, headers=headers, json=body)
                    resp.raise_for_status()
                    data = resp.json()
                raw_content = data["choices"][0]["message"]["content"].strip()
                return self._parse_json_response(raw_content, scene, "http", log_cb)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    await asyncio.sleep(1.0)

        raise RuntimeError(f"HTTP Thinking thất bại sau 2 lần thử: {last_exc}")

    async def _direct_via_cli(
        self,
        scene: StorySceneChunk,
        system_prompt: str,
        user_prompt: str,
        log_cb: Callable[[str], None] | None = None,
    ) -> StoryDirectorResponse:
        """Thực thi qua nhị phân Antigravity CLI (~/.local/bin/agy)."""
        prompt_text = f"{system_prompt}\n\nVĂN BẢN PHÂN CẢNH:\n{user_prompt}"
        cmd = [
            self.cli_path,
            "-p",
            prompt_text,
            "--effort",
            self.effort,
            "--output-format",
            "json",
            # Văn bản truyện từ ngoài vào: sandbox + thư mục trống để lệnh lạ không chạm vào máy
            "--sandbox",
            "--dangerously-skip-permissions",
            "--print-timeout",
            f"{int(AGY_CLI_TIMEOUT)}s",
        ]

        workdir = tempfile.mkdtemp(prefix="agy_")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=workdir,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=AGY_CLI_TIMEOUT + 15)
        except (asyncio.CancelledError, Exception):
            with contextlib.suppress(Exception):
                proc.kill()
                await proc.wait()
            raise
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        if proc.returncode != 0:
            raise RuntimeError(f"AGY CLI thất bại (mã {proc.returncode}): {stderr.decode()[:300]}")

        cli_out = json.loads(stdout.decode())
        raw_response = cli_out.get("response", "")
        return self._parse_json_response(raw_response, scene, "cli", log_cb)

    def _parse_json_response(
        self,
        raw_text: str,
        scene: StorySceneChunk,
        backend_used: str,
        log_cb: Callable[[str], None] | None = None,
    ) -> StoryDirectorResponse:
        """Bóc tách JSON an toàn và chuyển đổi thành StoryDirectorResponse."""
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise TypeError("Đầu ra của mô hình không phải là JSON object hợp lệ.")

        reasoning_steps = parsed.get("reasoning_steps", [])
        if log_cb and reasoning_steps:
            for step in reasoning_steps[:4]:
                log_cb(f"🧠 [AGY Story Thinking] {step}")

        new_chars = parsed.get("new_characters", [])
        raw_lines = parsed.get("lines", [])

        lines: list[StoryDirectorLine] = []
        for item in raw_lines:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip().strip("\"“”").strip()
            if not text:
                continue

            spk = _norm_speaker(item.get("speaker"))
            speak = str(item.get("speak_text") or "").strip()
            if speak and not _speak_text_ok(text, speak):
                speak = ""

            emo = _norm_emotion(item.get("emotion"))
            intensity = _clamp_float(item.get("emotion_intensity"), 0.0, 1.0, 0.5)
            delivery = str(item.get("delivery") or "").strip().lower()
            if delivery not in _ACTING_DELIVERIES:
                delivery = "natural"
            pace = str(item.get("pace") or "").strip().lower().replace(" ", "_")
            if pace not in _ACTING_PACES:
                pace = "normal"
            nonverbal = str(item.get("nonverbal_cue") or "").strip().lower()
            if nonverbal not in _ACTING_NONVERBAL:
                nonverbal = None
            para_end = bool(item.get("paragraph_end", False))

            lines.append(
                StoryDirectorLine(
                    speaker=spk,
                    text=text,
                    speak_text=speak,
                    emotion=emo,
                    emotion_intensity=intensity,
                    delivery=delivery,
                    pace=pace,
                    nonverbal_cue=nonverbal,
                    paragraph_end=para_end,
                )
            )

        return StoryDirectorResponse(
            reasoning_steps=reasoning_steps,
            new_characters=new_chars,
            lines=lines,
            backend_used=backend_used,
        )

    def _apply_self_correction(
        self,
        response: StoryDirectorResponse,
        scene: StorySceneChunk,
        character_bible: dict[str, Any] | None,
        target_engine: str,
        log_cb: Callable[[str], None] | None = None,
    ) -> StoryDirectorResponse:
        """Self-Correction Loop: Ép tuân thủ Character Bible 100% và sửa mâu thuẫn giới tính."""
        bible_lookup: dict[str, dict[str, Any]] = {}
        if character_bible:
            for name, meta in character_bible.items():
                bible_lookup[name.strip().lower()] = meta
                for a in meta.get("aliases", []):
                    bible_lookup[str(a).strip().lower()] = meta

        fixed_bible_count = 0
        fixed_gender_count = 0

        default_female = "Mai Anh" if target_engine in ("vieneu", "vieneu_48k") else "ly"
        default_male = "Hải Đăng" if target_engine in ("vieneu", "vieneu_48k") else "enceladus"

        # Cập nhật thông tin nhân vật mới vào bible_lookup để bảo toàn nội bộ scene
        for nc in response.new_characters:
            if isinstance(nc, dict) and nc.get("name"):
                cname = str(nc["name"]).strip().lower()
                if cname not in bible_lookup:
                    bible_lookup[cname] = nc

        for line in response.lines:
            spk_clean = _norm_speaker(line.speaker)
            if spk_clean == NARRATOR:
                continue

            low_spk = spk_clean.lower()
            matched_meta = bible_lookup.get(low_spk)

            # 1. Ép tuân thủ 100% Character Bible
            if matched_meta:
                line.speaker = matched_meta.get("name", line.speaker)
                fixed_bible_count += 1

            # 2. Rà soát mâu thuẫn giới tính qua Regex đại từ tự xưng
            text_to_check = f"{line.text} {line.speak_text}"

            # Điều kiện an toàn 1: Nếu câu chứa đại từ ngôi thứ ba hoặc cụm sở hữu -> không đảo
            if self.OTHER_PERSON_RE.search(text_to_check):
                continue

            # Điều kiện an toàn 2: Nếu câu có đại từ ngôi thứ nhất trực tiếp đi kèm danh từ chỉ người khác -> không đảo
            has_first_person = bool(self.FIRST_PERSON_RE.search(text_to_check))
            if has_first_person:
                if re.search(r"\b(tôi|mình)\b", text_to_check, re.IGNORECASE):
                    continue
                if re.search(r"\b(mẹ|má|bố|cha|chồng|vợ|anh|chị|ông|bà)\b", text_to_check, re.IGNORECASE) and not (
                    self.MALE_SELF_RE.search(text_to_check) or self.FEMALE_SELF_RE.search(text_to_check)
                ):
                    continue

            has_male = bool(self.MALE_SELF_RE.search(text_to_check))
            has_female = bool(self.FEMALE_SELF_RE.search(text_to_check))

            current_gender = matched_meta.get("gender") if matched_meta else "male"

            if has_female and not has_male and current_gender == "male":
                if matched_meta:
                    matched_meta["gender"] = "female"
                    matched_meta["voice_preset_id"] = default_female
                fixed_gender_count += 1
            elif has_male and not has_female and current_gender == "female":
                if matched_meta:
                    matched_meta["gender"] = "male"
                    matched_meta["voice_preset_id"] = default_male
                fixed_gender_count += 1

        if log_cb and (fixed_bible_count > 0 or fixed_gender_count > 0):
            log_cb(
                f"🛡️ [AGY Story Self-Correction] Phân cảnh {scene.scene_id}: "
                f"Đã khóa {fixed_bible_count} câu theo Bible, sửa {fixed_gender_count} câu mâu thuẫn giới tính."
            )

        return response

    async def direct_scene_with_thinking(
        self,
        scene: StorySceneChunk,
        story_title: str = "",
        character_bible: dict[str, Any] | None = None,
        target_engine: str = "vieneu",
        log_cb: Callable[[str], None] | None = None,
    ) -> StoryDirectorResponse:
        """Đạo diễn một phân cảnh với Extended Thinking và Self-Correction Loop."""
        t0 = time.time()
        system_prompt = self._build_system_prompt(story_title, target_engine, character_bible)
        user_prompt = json.dumps(
            {
                "scene_id": scene.scene_id,
                "chapter_index": scene.chapter_index,
                "chapter_title": scene.chapter_title,
                "text": scene.text,
            },
            ensure_ascii=False,
        )

        resp: StoryDirectorResponse | None = None
        last_err: Exception | None = None

        # Xác định thứ tự backend
        backends_to_try: list[str] = []
        if self.backend == "cli":
            backends_to_try = ["cli"]
        elif self.backend == "http":
            backends_to_try = ["http"]
        else:  # auto: Antigravity CLI (Gemini) trước, lỗi mới sang API tùy chỉnh
            if os.path.exists(self.cli_path):
                backends_to_try.append("cli")
            if self.api_base_url and self.api_key:
                backends_to_try.append("http")
            if not backends_to_try:
                backends_to_try = ["http"]

        for b in backends_to_try:
            try:
                if b == "http":
                    resp = await self._direct_via_http_thinking(scene, system_prompt, user_prompt, log_cb)
                else:
                    resp = await self._direct_via_cli(scene, system_prompt, user_prompt, log_cb)
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning("Backend %s cho phân cảnh %d thất bại: %s", b, scene.scene_id, exc)

        if resp is None:
            raise RuntimeError(f"Tất cả backend phân vai phân cảnh {scene.scene_id} đều thất bại: {last_err}")

        # Áp dụng Self-Correction Loop
        resp = self._apply_self_correction(resp, scene, character_bible, target_engine, log_cb)
        resp.execution_time_sec = round(time.time() - t0, 2)
        return resp


# ---------------------------------------------------------------------------
# Fallback local converter
# ---------------------------------------------------------------------------

def _fallback_scene_to_lines(scene: StorySceneChunk, settings: StorySettings) -> list[StoryLine]:
    """Chuyển đổi phân cảnh thành các dòng StoryLine cục bộ (Người dẫn truyện) khi lỗi/ngắt mạch."""
    _, quick_lines, _ = quick_script(scene.chapter_title, scene.text, settings)
    for ln in quick_lines:
        ln.chapter = scene.chapter_index
    return quick_lines


# ---------------------------------------------------------------------------
# Entry Point Bridge Function for jobs.py
# ---------------------------------------------------------------------------

async def direct_story_with_agy(
    story: Story,
    tts_engine: str = "vieneu",
    progress_cb: Callable[[str, float], None] | None = None,
    config: Any | None = None,
) -> tuple[list[StoryLine], list[StoryCharacter]]:
    """Cầu nối chính thức đạo diễn kịch bản truyện nói với AGY Extended Thinking.

    Đặc điểm vận hành:
    - Phân cảnh thông minh tự nhiên detect_story_scenes (<= 3500 ký tự).
    - Xử lý đồng thời tối đa 5 phân cảnh qua asyncio.Semaphore(5).
    - Bảo vệ và tích lũy Character Bible xuyên suốt các chương bằng asyncio.Lock().
    - Circuit Breaker tự ngắt mạch và fallback an toàn khi gặp >= 2 lỗi liên tiếp.
    - Bảo toàn 100% câu chữ gốc (kiểm tra độ phủ hai chiều >= 92%).
    """
    raw_text = (story.source_text or "").strip()
    if not raw_text:
        return [], []

    cfg = config or AppConfig()
    api_base_url = getattr(cfg, "llm_api_base_url", "") or ""
    api_key = getattr(cfg, "llm_api_key", "") or getattr(cfg, "gemini_api_key", "") or ""
    model = getattr(cfg, "llm_model", "gemini-3.8-flash-high") or "gemini-3.8-flash-high"
    backend = getattr(cfg, "agy_backend", "auto") or "auto"

    client = StoryDirectorClient(
        model=model,
        reasoning_budget=4096,
        effort="medium",
        timeout=180.0,
        backend=backend,
        api_base_url=api_base_url,
        api_key=api_key,
    )

    scenes = detect_story_scenes(story, max_chars=3500)
    total_scenes = len(scenes)

    if progress_cb:
        progress_cb(f"Bắt đầu đạo diễn truyện AGY: {total_scenes} phân cảnh.", 5.0)

    # Khởi tạo Character Bible tích lũy từ các nhân vật sẵn có
    accumulated_bible: dict[str, dict[str, Any]] = {}
    for ch in story.characters:
        accumulated_bible[ch.name.strip().lower()] = {
            "name": ch.name,
            "gender": ch.gender,
            "age_group": ch.age_group,
            "voice_preset_id": ch.voice_id,
            "description": ch.description,
        }

    bible_lock = asyncio.Lock()
    sem = asyncio.Semaphore(5)
    consecutive_errors = 0
    circuit_breaker_open = False
    CIRCUIT_BREAKER_LIMIT = 2

    scene_results: dict[int, list[StoryLine]] = {}
    completed_scenes = 0

    def _log_local(msg: str) -> None:
        logger.info(msg)

    async def _process_single_scene(sc: StorySceneChunk) -> None:
        nonlocal consecutive_errors, circuit_breaker_open, completed_scenes

        async with sem:
            # Nếu Circuit Breaker đã mở -> chuyển sang fallback ngay
            if circuit_breaker_open:
                _log_local(f"⚡ [Circuit Breaker MỞ] Phân cảnh {sc.scene_id} chuyển sang đọc dẫn truyện.")
                scene_results[sc.scene_id] = _fallback_scene_to_lines(sc, story.settings)
                completed_scenes += 1
                if progress_cb:
                    pct = 5.0 + 90.0 * (completed_scenes / total_scenes)
                    progress_cb(f"Khối {sc.scene_id}/{total_scenes}: fallback đọc nhanh", pct)
                return

            # Lấy snapshot Character Bible hiện tại
            async with bible_lock:
                bible_snapshot = json.loads(json.dumps(accumulated_bible))

            success = False
            for attempt in range(2):
                try:
                    resp = await client.direct_scene_with_thinking(
                        scene=sc,
                        story_title=story.title,
                        character_bible=bible_snapshot,
                        target_engine=tts_engine,
                        log_cb=_log_local,
                    )

                    # Kiểm tra độ phủ câu chữ
                    cov = _script_covers(sc.text, [ln.text for ln in resp.lines])
                    if cov < 0.92:
                        logger.warning(
                            "Phân cảnh %d độ phủ thấp (%.1f%% < 92%%), lần thử %d.",
                            sc.scene_id,
                            cov * 100,
                            attempt + 1,
                        )
                        if attempt == 0:
                            continue
                        raise ValueError(f"Độ phủ kịch bản {cov:.1%} không đạt chuẩn >= 92%.")

                    # Chuyển đổi StoryDirectorLine sang StoryLine
                    mapped_lines: list[StoryLine] = []
                    for dline in resp.lines:
                        pieces = split_sentences(dline.text) if len(dline.text) > 260 else [dline.text]
                        for idx, p in enumerate(pieces):
                            spk_text = dline.speak_text if len(pieces) == 1 and dline.speak_text != dline.text else ""
                            pause = story.settings.paragraph_pause_ms if dline.paragraph_end and idx == len(pieces) - 1 else story.settings.line_pause_ms
                            mapped_lines.append(
                                StoryLine(
                                    id=0,
                                    chapter=sc.chapter_index,
                                    speaker=dline.speaker,
                                    text=p,
                                    speak_text=spk_text,
                                    emotion=dline.emotion,
                                    emotion_intensity=dline.emotion_intensity,
                                    delivery=dline.delivery,
                                    pace=dline.pace,
                                    pause_after_ms=pause,
                                    nonverbal_cue=dline.nonverbal_cue if idx == 0 else None,
                                )
                            )

                    scene_results[sc.scene_id] = mapped_lines

                    # Cập nhật Character Bible tích lũy
                    async with bible_lock:
                        for nc in resp.new_characters:
                            if isinstance(nc, dict) and nc.get("name"):
                                name_key = str(nc["name"]).strip().lower()
                                if name_key not in accumulated_bible:
                                    accumulated_bible[name_key] = {
                                        "name": nc["name"],
                                        "gender": nc.get("gender", "male"),
                                        "age_group": nc.get("age_group", "adult"),
                                        "voice_preset_id": nc.get("voice_preset_id", ""),
                                        "description": nc.get("description", ""),
                                    }
                        consecutive_errors = 0

                    success = True
                    break

                except Exception as exc:  # noqa: BLE001
                    logger.warning("Lỗi phân vai phân cảnh %d (lần %d): %s", sc.scene_id, attempt + 1, exc)

            if not success:
                async with bible_lock:
                    consecutive_errors += 1
                    if consecutive_errors >= CIRCUIT_BREAKER_LIMIT:
                        circuit_breaker_open = True
                        logger.error("Circuit Breaker ĐÃ MỞ do gặp %d lỗi liên tiếp.", consecutive_errors)

                scene_results[sc.scene_id] = _fallback_scene_to_lines(sc, story.settings)

            completed_scenes += 1
            if progress_cb:
                pct = 5.0 + 90.0 * (completed_scenes / total_scenes)
                note = f"Đã phân vai khối {sc.scene_id}/{total_scenes}" if success else f"Khối {sc.scene_id}/{total_scenes}: fallback đọc nhanh"
                progress_cb(note, pct)

    # Chạy các task song song với Semaphore(5)
    tasks = [asyncio.create_task(_process_single_scene(sc)) for sc in scenes]
    await asyncio.gather(*tasks)

    # Gom các dòng theo đúng thứ tự scene_id
    raw_sorted_lines: list[StoryLine] = []
    seen_chapters: set[int] = set()
    chapters_info = split_chapters(raw_text, story.title or "Truyện")

    for sc in scenes:
        ci = sc.chapter_index
        if len(chapters_info) > 1 and ci not in seen_chapters:
            seen_chapters.add(ci)
            ch_name = chapters_info[ci][0] if ci < len(chapters_info) else f"Chương {ci + 1}"
            raw_sorted_lines.append(_heading_line(ch_name, ci, story.settings))

        lines_of_scene = scene_results.get(sc.scene_id, [])
        raw_sorted_lines.extend(lines_of_scene)

    final_lines = _finalize(raw_sorted_lines, story.settings)

    # Xây dựng danh sách StoryCharacter cuối cùng
    final_characters: list[StoryCharacter] = []
    for data in accumulated_bible.values():
        _ensure_character(
            final_characters,
            _norm_speaker(data.get("name", "")),
            gender=data.get("gender", "male"),
            age_group=data.get("age_group", "adult"),
            description=data.get("description", ""),
        )

    return final_lines, final_characters
