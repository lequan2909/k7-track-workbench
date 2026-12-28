"""Module Antigravity (AGY) Intelligent Voice Director & Deep Thinking Casting.

Tích hợp Agentic Voice Director chạy trên Local CPU với năng lực Extended Thinking (suy luận chuỗi
lượt nói, đại từ xưng hô, khóa vai Character Bible), Autonomous Tool Use (tra cứu diễn viên/cốt truyện),
và Autonomous Self-Correction (rà soát 0 mâu thuẫn giới tính, ép nhất quán Character Bible 100%).
Bảo toàn tiến trình bằng cơ chế 3-Tier Fallback và Circuit Breaker.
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
from pathlib import Path
from typing import Any

import httpx

# Giới hạn luồng song song cho Gemini API chính thức để tránh 429 Too Many Requests
_GEMINI_FALLBACK_SEM = asyncio.Semaphore(2)

from thuyet_minh.models import SubtitleCue
from thuyet_minh.srt_utils import (
    _VIENEU_VOICES_PROMPT_CATALOG,
    _VOICE_PRESETS_PROMPT_CATALOG,
    _match_bible_lock,
    _reliable_sdh_tags,
    clean_dialogue_turn_text,
    direct_script_auto,
    normalize_for_f5tts,
    normalize_for_vieneu,
    serialize_srt,
)

logger = logging.getLogger(__name__)

AGY_CLI = os.path.expanduser("~/.local/bin/agy")
AGY_CLI_TIMEOUT = 180.0  # đủ cho 1 lô tối đa 500 câu qua agy -p
AGY_FILE_MODEL_DEFAULT = "gemini-4-hydrogen-medium"
AGY_FILE_TIMEOUT = 300.0  # đủ cho agy đọc toàn bộ tập/phim và ghi casting_result_agy.json
FCC_CLAUDE_CLI = os.path.expanduser("~/.local/bin/fcc-claude")
FCC_CLAUDE_TIMEOUT = 360.0  # fcc-claude --model sonnet xử lý ~200 câu mất ~245s


# ---------------------------------------------------------------------------
# Data Models & Schemas
# ---------------------------------------------------------------------------

@dataclass
class SceneChunk:
    """Đại diện cho một phân cảnh kịch bản điện ảnh đã được phân đoạn tự nhiên."""

    scene_id: int
    cues: list[SubtitleCue]
    start_ms: int
    end_ms: int
    boundary_gap_ms: int = 0

    @property
    def num_cues(self) -> int:
        """Số lượng câu thoại trong phân cảnh."""
        return len(self.cues)

    @property
    def duration_ms(self) -> int:
        """Thời lượng của phân cảnh tính bằng mili-giây."""
        return max(0, self.end_ms - self.start_ms)

    @property
    def duration_sec(self) -> float:
        """Thời lượng của phân cảnh tính bằng giây."""
        return self.duration_ms / 1000.0


@dataclass
class AGYDirectorResponse:
    """Kết quả hoàn chỉnh từ AGY Voice Director sau quá trình tư duy mở rộng."""

    reasoning_steps: list[str] = field(default_factory=list)
    character_bible: dict[str, Any] = field(default_factory=dict)
    directed_cues: list[SubtitleCue] = field(default_factory=list)
    confidence_score: float = 1.0
    execution_time_sec: float = 0.0
    backend_used: str = "auto"
    tool_calls_made: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Scene Boundary Detection Algorithm
# ---------------------------------------------------------------------------

def detect_scene_boundaries(
    cues: list[SubtitleCue],
    min_cues: int = 30,
    max_cues: int = 40,
    min_gap_ms: int = 2000,
) -> list[SceneChunk]:
    """Phân tách danh sách câu thoại thành các phân cảnh điện ảnh dựa trên khoảng lặng hội thoại.

    Quy tắc phân đoạn:
    1. Trả về mảng rỗng nếu cues rỗng.
    2. Nếu tổng số câu thoại <= max_cues, gom toàn bộ vào đúng 1 Scene duy nhất.
    3. Với mỗi phân cảnh, tìm kiếm điểm cắt tối ưu trong cửa sổ [current_idx + min_cues, current_idx + max_cues].
    4. Ưu tiên điểm cắt tại vị trí có khoảng cách (gap) >= min_gap_ms (mặc định 3000ms).
    5. Nếu không có gap nào đạt min_gap_ms, chọn điểm có khoảng cách lớn nhất (max_gap) trong cửa sổ.
    6. Nếu số câu còn lại của phim <= max_cues, gom toàn bộ phần còn lại vào phân cảnh cuối cùng.
    """
    if not cues:
        return []

    total = len(cues)
    if total <= max_cues:
        return [
            SceneChunk(
                scene_id=1,
                cues=cues,
                start_ms=cues[0].start_ms,
                end_ms=cues[-1].end_ms,
                boundary_gap_ms=0,
            )
        ]

    chunks: list[SceneChunk] = []
    current_idx = 0
    scene_counter = 1

    while current_idx < total:
        remaining = total - current_idx
        if remaining <= max_cues:
            sub = cues[current_idx:]
            chunks.append(
                SceneChunk(
                    scene_id=scene_counter,
                    cues=sub,
                    start_ms=sub[0].start_ms,
                    end_ms=sub[-1].end_ms,
                    boundary_gap_ms=0,
                )
            )
            break

        # Xác định cửa sổ tìm kiếm [search_start, search_end]
        search_start = current_idx + min_cues
        search_end = min(current_idx + max_cues, total - 1)

        best_cut = -1
        max_gap = float("-inf")

        # Duyệt tìm điểm cắt tối ưu
        for i in range(search_start, search_end + 1):
            gap = cues[i].start_ms - cues[i - 1].end_ms
            if gap >= min_gap_ms:
                max_gap = gap
                best_cut = i
                break
            if gap > max_gap:
                max_gap = gap
                best_cut = i

        cut = best_cut if best_cut != -1 else search_end

        sub = cues[current_idx:cut]
        actual_gap = cues[cut].start_ms - cues[cut - 1].end_ms if cut < total else 0

        chunks.append(
            SceneChunk(
                scene_id=scene_counter,
                cues=sub,
                start_ms=sub[0].start_ms,
                end_ms=sub[-1].end_ms,
                boundary_gap_ms=actual_gap,
            )
        )
        scene_counter += 1
        current_idx = cut

    return chunks


# ---------------------------------------------------------------------------
# Integrity Validation Function
# ---------------------------------------------------------------------------

def _validate_cues_integrity(
    result: list[SubtitleCue],
    original: list[SubtitleCue],
) -> bool:
    """Kiểm tra tính toàn vẹn 4 yếu tố của kết quả phân vai kịch bản.

    Các tiêu chí:
    1. Số lượng câu thoại phải khớp chính xác tuyệt đối.
    2. Thứ tự chỉ mục (index) của từng câu thoại phải giữ nguyên.
    3. Mốc thời gian (start_ms, end_ms) không được sai lệch so với phụ đề gốc.
    4. Nội dung text hoặc speak_text không được để rỗng.
    5. Giới tính (gender) phải thuộc tập hợp {'male', 'female'}.
    """
    if not isinstance(result, list) or not isinstance(original, list):
        return False
    if len(result) != len(original):
        return False
    if not original:
        return True

    for res, orig in zip(result, original, strict=False):
        if not isinstance(res, SubtitleCue):
            return False
        if res.index != orig.index:
            return False
        if res.start_ms != orig.start_ms or res.end_ms != orig.end_ms:
            return False
        raw_text = (getattr(res, "text", "") or "").strip()
        raw_spk = (getattr(res, "speak_text", "") or "").strip()
        if not raw_text and not raw_spk:
            return False
        gender = (getattr(res, "gender", "") or "").strip().lower()
        if gender not in ("male", "female"):
            return False

    return True


# ---------------------------------------------------------------------------
# AGY Voice Director Client Class
# ---------------------------------------------------------------------------

class AGYVoiceDirectorClient:
    """Client điều phối đạo diễn kịch bản thông minh Antigravity (AGY).

    Hỗ trợ Extended Thinking (Deep Reasoning), Autonomous Tool Use, và Self-Correction.
    """

    # Regex nhận diện người nói tự xưng tường minh (chỉ bắt khi chính người nói xưng vai)
    MALE_SELF_RE = re.compile(
        r"\b(bố|cha|ba|anh|ông|chú|bác trai)\s+(đây|nói|bảo|dặn|khuyên|sẽ|hứa|xin)\b",
        re.IGNORECASE,
    )
    FEMALE_SELF_RE = re.compile(
        r"\b(mẹ|má|chị|bà|cô|bác gái)\s+(đây|nói|bảo|dặn|khuyên|sẽ|hứa|xin)\b",
        re.IGNORECASE,
    )
    # Danh từ/cụm từ chỉ ngôi thứ ba hoặc quan hệ phụ thuộc/sở hữu (nói về người khác)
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
    # Tương thích ngược
    MALE_PRONOUNS_RE = MALE_SELF_RE
    FEMALE_PRONOUNS_RE = FEMALE_SELF_RE

    def __init__(
        self,
        model: str = "gemini-3.8-flash-high",
        reasoning_budget: int = 4096,
        effort: str = "medium",
        timeout: float = 180.0,
        backend: str = "auto",
        enable_tools: bool = True,
        api_base_url: str = "",
        api_key: str = "",
        fallback_api_key: str = "",
        fallback_model: str = "gemini-3-flash-preview",
        cli_model: str = "",
        claude_model: str = "sonnet",
    ):
        self.model = model
        self.reasoning_budget = reasoning_budget
        self.effort = effort
        self.timeout = timeout
        self.backend = backend
        self.enable_tools = enable_tools
        self.api_base_url = api_base_url
        self.api_key = api_key
        self.fallback_api_key = fallback_api_key
        self.fallback_model = fallback_model
        self.cli_model = cli_model
        self.claude_model = claude_model

    async def direct_scene_with_thinking(
        self,
        scene: SceneChunk,
        movie_title: str = "",
        detected_sdh_names: list[str] | None = None,
        english_cues: list[SubtitleCue] | None = None,
        sdh_cues: list[SubtitleCue] | None = None,
        target_engine: str = "v8_vieneu",
        character_bible: dict[str, Any] | None = None,
        movie_metadata: dict[str, Any] | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> AGYDirectorResponse:
        """Đạo diễn một phân cảnh 120-180 câu với chuỗi tư duy đa bước."""
        t0 = time.time()
        names = detected_sdh_names or []

        if log_cb:
            log_cb(
                f"🧠 [AGY Voice Director] Bắt đầu phân cảnh {scene.scene_id} "
                f"({len(scene.cues)} câu, {scene.start_ms // 1000}s -> {scene.end_ms // 1000}s)..."
            )

        # 1. Kích hoạt Autonomous Tool Use nếu cần làm rõ nhân vật
        tool_results: list[dict[str, Any]] = []
        if self.enable_tools and movie_metadata:
            tool_res = await self._execute_cast_lookup_tool(movie_metadata, names, log_cb)
            if tool_res:
                tool_results.append(tool_res)

        # 2. Xây dựng Prompt Extended Thinking
        system_prompt = self._build_extended_thinking_prompt(
            movie_title=movie_title,
            detected_sdh_names=names,
            target_engine=target_engine,
            character_bible=character_bible,
            tool_results=tool_results,
        )

        # 3. Chuẩn bị payload câu thoại
        payload_items = self._prepare_payload_items(
            cues=scene.cues,
            english_cues=english_cues or [],
            sdh_cues=sdh_cues or [],
        )

        # 4. Backend: auto = fcc-claude (--model sonnet) trước, lỗi mới sang HTTP API / Antigravity CLI
        if self.backend in ("claude", "cli", "http"):
            order = [self.backend]
        else:
            order = [
                b
                for b, ok in (
                    ("claude", os.path.exists(FCC_CLAUDE_CLI)),
                    ("http", bool(self.api_base_url or self.fallback_api_key)),
                    ("cli", os.path.exists(AGY_CLI)),
                )
                if ok
            ] or ["http"]
        for i, b in enumerate(order):
            try:
                if b == "claude":
                    response = await self._direct_via_claude(scene, system_prompt, payload_items, log_cb)
                elif b == "cli":
                    response = await self._direct_via_cli(scene, system_prompt, payload_items, log_cb)
                else:
                    response = await self._direct_via_http_thinking(scene, system_prompt, payload_items, log_cb)
                break
            except Exception as exc:
                if i == len(order) - 1:
                    raise
                if log_cb:
                    label = {"claude": "fcc-claude", "cli": "Antigravity CLI"}.get(b, b)
                    log_cb(f"⚠️ [AGY] Phân cảnh {scene.scene_id}: {label} lỗi ({str(exc)[:150]}), chuyển backend dự phòng...")

        response.execution_time_sec = round(time.time() - t0, 2)
        response.tool_calls_made = tool_results

        # 5. Autonomous Self-Correction: Kiểm tra và tự sửa lỗi
        response = self._apply_self_correction(
            response=response,
            original_cues=scene.cues,
            character_bible=character_bible,
            target_engine=target_engine,
            log_cb=log_cb,
        )

        return response

    async def _execute_cast_lookup_tool(
        self,
        movie_metadata: dict[str, Any],
        detected_sdh_names: list[str],
        log_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any] | None:
        """Autonomous Tool Use: Tra cứu dữ liệu diễn viên/cốt truyện từ Stremio metadata."""
        imdb_id = (
            movie_metadata.get("imdb_id")
            or movie_metadata.get("stremio_id")
            or movie_metadata.get("resolved_imdb_id")
        )
        if not imdb_id:
            return None

        if log_cb:
            log_cb(f"🔍 [AGY Tool] Tra cứu dữ liệu nhân vật cho `{imdb_id}` để đối chiếu kịch bản...")

        try:
            from thuyet_minh.stremio_client import fetch_meta

            addon_url = movie_metadata.get("aiometadata_url", "") or "https://aiometadata.armkai.xyz"
            media_type = movie_metadata.get("media_type", "movie")
            meta = await fetch_meta(addon_url=addon_url, media_type=media_type, item_id=str(imdb_id))
            if meta:
                cast_info = meta.get("cast", [])[:10]
                description = str(meta.get("description", ""))[:300]
                if log_cb and cast_info:
                    log_cb(f"🔍 [AGY Tool] Đã lấy danh sách diễn viên: {', '.join(cast_info[:5])}")
                return {
                    "type": "cast_and_synopsis_lookup",
                    "imdb_id": str(imdb_id),
                    "cast": cast_info,
                    "synopsis": description,
                    "detected_sdh_names": detected_sdh_names,
                }
        except Exception as exc:  # noqa: BLE001
            logger.debug("Lỗi tra cứu Stremio tool: %s", exc)
        return None

    def _build_extended_thinking_prompt(
        self,
        movie_title: str,
        detected_sdh_names: list[str],
        target_engine: str,
        character_bible: dict[str, Any] | None,
        tool_results: list[dict[str, Any]],
    ) -> str:
        """Xây dựng System Prompt chuyên sâu với 4 trụ cột Extended Thinking."""
        is_vieneu = target_engine in ("vieneu", "v8_vieneu", "v8_dynamic")
        catalog = _VIENEU_VOICES_PROMPT_CATALOG if is_vieneu else _VOICE_PRESETS_PROMPT_CATALOG

        bible_lines = []
        if character_bible and "characters" in character_bible:
            bible_lines.append(
                "BẢNG HỒ SƠ NHÂN VẬT ĐÃ KHÓA GIỌNG (BẮT BUỘC TUÂN THỦ 100% - KHÔNG ĐƯỢC ĐỔI GIỌNG):"
            )
            for ch in character_bible.get("characters", []):
                name = str(ch.get("name") or "").strip()
                gender = str(ch.get("gender") or "male").strip().lower()
                preset = str(
                    ch.get("voice_preset_id") or ch.get("voice_actor") or "Hải Đăng"
                ).strip()
                desc = str(ch.get("description") or "").strip()
                aliases = [str(a) for a in ch.get("aliases", []) if str(a).strip()]
                alias_str = f" (Biệt danh: {', '.join(aliases)})" if aliases else ""
                bible_lines.append(
                    f"- [{name}]{alias_str}: Giới tính {gender.upper()} -> BẮT BUỘC gán gender='{gender}', "
                    f"voice_preset_id='{preset}'. ({desc})"
                )
        bible_block = "\n".join(bible_lines) + "\n\n" if bible_lines else ""

        tool_block = ""
        if tool_results:
            tool_lines = ["DỮ LIỆU BỔ TRỢ TỪ CÔNG CỤ TRA CỨU METADATA (TOOL USE):"]
            for tr in tool_results:
                if tr.get("cast"):
                    tool_lines.append(f"- Diễn viên chính: {', '.join(tr['cast'])}")
                if tr.get("synopsis"):
                    tool_lines.append(f"- Cốt truyện: {tr['synopsis']}")
            tool_block = "\n".join(tool_lines) + "\n\n"

        prompt = (
            "Bạn là Đạo diễn Lồng tiếng AI Điện ảnh Cao cấp (Antigravity Voice Director) với năng lực tư duy mở rộng (Extended Thinking).\n"
            f"Phim: {movie_title or 'Chưa rõ'}\n"
            f"Nhân vật SDH ghi nhận: {', '.join(detected_sdh_names) if detected_sdh_names else 'Chưa rõ'}\n\n"
            + bible_block
            + tool_block
            + catalog
            + "\n"
            "QUY TRÌNH TƯ DUY MỞ RỘNG (EXTENDED THINKING PROTOCOL):\n"
            "1. Phân tích chuỗi lượt nói (Speaker Turns Analysis):\n"
            "   - Quan sát trật tự hội thoại liên tục: câu hỏi - câu trả lời, tranh cãi, thán từ xen kẽ.\n"
            "   - Khi câu A do Nhân vật 1 nói, câu B kế tiếp thường là câu đáp lại của Nhân vật 2.\n"
            "   - Tự động gán đúng người nói cho câu không có tên trong SDH dựa trên luồng đối thoại.\n\n"
            "2. Phân tích đại từ nhân xưng & tôn ti quan hệ (Pronoun & Kinship Hierarchy):\n"
            "   - Quan hệ gia đình: 'con' - 'mẹ' (mẹ là nữ trung niên -> Mai Anh/Thùy Dung), 'ông' - 'cháu' (ông là nam già -> Thái Sơn / Thiền Tâm Đức; cháu thiếu niên -> Quốc Tuấn / Phạm Tuyên).\n"
            "   - Quan hệ cấp bậc: 'sếp' - 'em', 'thủ trưởng' - 'đồng chí', 'đại ca' - 'đệ tử'.\n"
            "   - Đại từ ngôi thứ ba: 'cô ấy', 'bà ấy' -> nữ; 'hắn', 'ông ta' -> nam.\n\n"
            "3. Khóa giọng Character Bible:\n"
            "   - Mọi nhân vật trong Hồ sơ BẮT BUỘC giữ đúng gender và voice_preset_id đã khóa.\n"
            "   - Nhân vật mới: suy luận tuổi tác, giới tính, tính cách và gán giọng trong Catalog.\n\n"
            "4. Chuẩn hóa thoại speak_text cho VieNeu-TTS (48kHz):\n"
            "   - Giữ nguyên 100% tên riêng tiếng Anh viết đúng chuẩn (Percy, Sally, Grover, Martha, Burton).\n"
            "   - Chuyển 100% số và đơn vị thành chữ tiếng Việt.\n"
            "   - Giữ nguyên dấu câu tự nhiên (., ?, !, ...). Đối thoại kép chèn '...' giữa 2 lượt.\n\n"
            "5. Tự phản biện & sửa lỗi (Self-Correction):\n"
            "   - Trước khi trả lời, tự rà soát xem có câu nào xưng 'mẹ/cô/chị' mà gán nam, hoặc xưng 'anh/bố/ông' mà gán nữ không. Sửa ngay lập tức.\n\n"
            "QUY TẮC ĐẦU RA MẢNG SIÊU GỌN (TIẾT KIỆM TOKEN):\n"
            "   - TUYỆT ĐỐI KHÔNG gọi bất kỳ công cụ/lệnh nào (bash, pwd, đọc file...); trả lời thẳng JSON thuần.\n"
            "   - KHÔNG lặp lại lời thoại (`display_text`, `speak_text`) vì hệ thống tự chuẩn hóa âm thanh ở local.\n"
            "   - Dùng `m` cho nam (`male`), `f` cho nữ (`female`).\n"
            "   - Trả đủ 100% số `id` trong dữ liệu đầu vào.\n\n"
            "ĐỊNH DẠNG ĐẦU RA (DUY NHẤT JSON HỢP LỆ):\n"
            "{\n"
            '  "summary": "tóm tắt ngắn 1 câu bối cảnh",\n'
            '  "bible": [["Tên nhân vật", "m|f", "Giọng gốc"], ...],\n'
            '  "cues": [[id, "Nhân vật", "m|f", "Giọng gốc", "cảm xúc"], ...]\n'
            "}"
        )
        return prompt

    def _prepare_payload_items(
        self,
        cues: list[SubtitleCue],
        english_cues: list[SubtitleCue],
        sdh_cues: list[SubtitleCue],
    ) -> list[dict[str, Any]]:
        """Đóng gói dữ liệu câu thoại kèm ngữ cảnh đối chiếu tiếng Anh và SDH."""
        sdh_tags = _reliable_sdh_tags(cues, sdh_cues)
        items = []
        for c in cues:
            c_st = c.start_ms
            en_match = next((e.text for e in english_cues if abs(e.start_ms - c_st) < 1500), "")
            sdh_matches = [
                s for s in sdh_cues
                if (max(s.start_ms, c_st - 600) <= min(s.end_ms, c.end_ms + 600))
                or abs(s.start_ms - c_st) < 1500
            ]
            sdh_ctx_parts: list[str] = []
            for s in sdh_matches:
                spk = getattr(s, "character", "") or getattr(s, "speaker_tag", "") or ""
                part = f"[{spk}]: {s.text}" if spk else s.text
                if part not in sdh_ctx_parts:
                    sdh_ctx_parts.append(part)
            sdh_ctx = " | ".join(sdh_ctx_parts)

            item: dict[str, Any] = {
                "id": c.index,
                "vi": c.text,
            }
            if en_match:
                item["en"] = en_match
            if sdh_ctx:
                item["sdh"] = sdh_ctx
            if sdh_tags.get(c.index):
                item["spk"] = sdh_tags[c.index]
            items.append(item)
        return items

    async def _direct_via_http_thinking(
        self,
        scene: SceneChunk,
        system_prompt: str,
        payload_items: list[dict[str, Any]],
        log_cb: Callable[[str], None] | None = None,
    ) -> AGYDirectorResponse:
        """Thực thi suy luận Extended Thinking qua HTTP Gateway."""
        url = self.api_base_url.strip()
        if not url:
            raise ValueError("Không có api_base_url cho HTTP backend.")
        if not url.endswith("/chat/completions"):
            url = url.rstrip("/") + "/chat/completions"

        headers = {
            "Authorization": f"Bearer {self.api_key.strip()}",
            "Content-Type": "application/json",
            "User-Agent": "NuvioDub-AGYVoiceDirector/1.0",
        }

        request_body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload_items, ensure_ascii=False)},
            ],
            "temperature": 0.2,
            "reasoning_effort": self.effort,
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                resp = await client.post(url, headers=headers, json=request_body)
                resp.raise_for_status()
                data = resp.json()
            except Exception as primary_exc:
                fb_key = self.fallback_api_key.strip()
                if not fb_key:
                    raise
                if log_cb:
                    log_cb(f"⚠️ [AGY HTTP] Gateway chính lỗi ({primary_exc}), chuyển sang Gemini API chính thức...")
                fb_url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
                fb_headers = {
                    "Authorization": f"Bearer {fb_key}",
                    "Content-Type": "application/json",
                }
                fb_body = {
                    "model": self.fallback_model or "gemini-3-flash-preview",
                    "messages": request_body["messages"],
                    "temperature": 0.2,
                }
                async with _GEMINI_FALLBACK_SEM:
                    for attempt in range(4):
                        fb_resp = await client.post(fb_url, headers=fb_headers, json=fb_body)
                        if fb_resp.status_code in (429, 503) and attempt < 3:
                            await asyncio.sleep(4.0 * (attempt + 1))
                            continue
                        fb_resp.raise_for_status()
                        data = fb_resp.json()
                        break

        raw_content = data["choices"][0]["message"]["content"].strip()
        return self._parse_json_response(raw_content, scene.cues, "http", log_cb)

    async def _direct_via_cli(
        self,
        scene: SceneChunk,
        system_prompt: str,
        payload_items: list[dict[str, Any]],
        log_cb: Callable[[str], None] | None = None,
    ) -> AGYDirectorResponse:
        """Thực thi qua nhị phân Antigravity CLI (~/.local/bin/agy)."""
        prompt_text = f"{system_prompt}\n\nDỮ LIỆU CÂU THOẠI CẦN PHÂN VAI:\n{json.dumps(payload_items, ensure_ascii=False)}"
        cmd = [AGY_CLI]
        if self.cli_model.strip():
            cmd.extend(["--model", self.cli_model.strip()])
        elif self.effort:
            cmd.extend(["--effort", self.effort])
        cmd.extend([
            "--disable-slash-commands",
            "--output-format",
            "json",
            "--print-timeout",
            f"{int(AGY_CLI_TIMEOUT)}s",
            "-p",
            prompt_text,
        ])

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
        return self._parse_json_response(raw_response, scene.cues, "cli", log_cb)

    async def _direct_via_claude(
        self,
        scene: SceneChunk,
        system_prompt: str,
        payload_items: list[dict[str, Any]],
        log_cb: Callable[[str], None] | None = None,
    ) -> AGYDirectorResponse:
        """Thực thi qua fcc-claude (--tools '' --disable-slash-commands --output-format json --print)."""
        prompt_text = f"{system_prompt}\n\nDỮ LIỆU CÂU THOẠI CẦN PHÂN VAI:\n{json.dumps(payload_items, ensure_ascii=False)}"
        cmd = [
            FCC_CLAUDE_CLI,
            "--model",
            (self.claude_model or "sonnet").strip(),
            "--tools",
            "",
            "--disable-slash-commands",
            "--system-prompt",
            "Bạn là Đạo diễn Lồng tiếng AI. Chỉ trả về duy nhất JSON hợp lệ, không giải thích.",
            "--output-format",
            "json",
            "--print",
        ]

        workdir = tempfile.mkdtemp(prefix="fcc_claude_")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=workdir,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=prompt_text.encode("utf-8")),
                timeout=FCC_CLAUDE_TIMEOUT + 15,
            )
        except (asyncio.CancelledError, Exception):
            with contextlib.suppress(Exception):
                proc.kill()
                await proc.wait()
            raise
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

        if proc.returncode != 0:
            raise RuntimeError(f"fcc-claude thất bại (mã {proc.returncode}): {stderr.decode()[:300]}")

        cli_out = json.loads(stdout.decode())
        raw_response = cli_out.get("result") or cli_out.get("response") or ""
        return self._parse_json_response(raw_response, scene.cues, "claude", log_cb)

    def _parse_json_response(
        self,
        raw_text: str,
        original_cues: list[SubtitleCue],
        backend_used: str,
        log_cb: Callable[[str], None] | None = None,
    ) -> AGYDirectorResponse:
        """Bóc tách và ánh xạ kết quả JSON thành AGYDirectorResponse."""
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        parsed = json.loads(cleaned)
        reasoning_steps = list(parsed.get("reasoning_steps") or [])
        if not reasoning_steps and parsed.get("summary"):
            reasoning_steps = [str(parsed["summary"])]
        if log_cb and reasoning_steps:
            for step in reasoning_steps[:3]:
                log_cb(f"🧠 [AGY Thinking] {step}")

        def _norm_gender(val: object) -> str:
            g = str(val or "male").strip().lower()
            if g in ("f", "female", "nữ", "nu"):
                return "female"
            return "male"

        # Hỗ trợ cả định dạng mảng siêu gọn ("cues": [[id, char, m|f, voice, style]]) lẫn định dạng cũ ("directed_cues": [{...}])
        by_id: dict[int, dict[str, Any]] = {}
        compact_cues = parsed.get("cues")
        if isinstance(compact_cues, list):
            for row in compact_cues:
                if isinstance(row, list) and len(row) >= 4:
                    cid = int(row[0])
                    by_id[cid] = {
                        "id": cid,
                        "character": row[1],
                        "gender": _norm_gender(row[2]),
                        "voice_preset_id": row[3],
                        "style": row[4] if len(row) > 4 else "",
                    }
        for item in parsed.get("directed_cues") or []:
            if isinstance(item, dict) and "id" in item:
                by_id[int(item["id"])] = item

        # Hỗ trợ cả "bible": [[name, m|f, voice]] lẫn "character_bible"
        char_bible = parsed.get("character_bible") or {}
        if not char_bible and isinstance(parsed.get("bible"), list):
            char_bible = {
                "characters": [
                    {
                        "name": str(b[0]).strip(),
                        "gender": _norm_gender(b[1]),
                        "voice_preset_id": str(b[2]).strip(),
                    }
                    for b in parsed["bible"]
                    if isinstance(b, list) and len(b) >= 3
                ]
            }

        directed: list[SubtitleCue] = []
        for orig in original_cues:
            cp = orig.model_copy()
            entry = by_id.get(orig.index)
            if entry:
                cp.text = clean_dialogue_turn_text(str(entry.get("display_text") or cp.text))
                raw_spk = str(entry.get("speak_text") or cp.text)
                cp.speak_text = normalize_for_vieneu(raw_spk)
                cp.character = str(entry.get("character") or "UNKNOWN").strip()
                cp.gender = _norm_gender(entry.get("gender"))
                cp.voice_preset_id = str(entry.get("voice_preset_id") or "Hải Đăng").strip()
                cp.style = str(entry.get("style") or "").strip()
                if entry.get("bass_boost") is not None:
                    try:
                        cp.bass_boost = float(entry["bass_boost"])
                    except (ValueError, TypeError):
                        pass
                if entry.get("speed") is not None:
                    try:
                        cp.speed = float(entry["speed"])
                    except (ValueError, TypeError):
                        pass
            else:
                cp.speak_text = normalize_for_vieneu(cp.text)
                if cp.gender not in ("male", "female"):
                    cp.gender = "male"
                if not cp.voice_preset_id:
                    cp.voice_preset_id = "Hải Đăng" if cp.gender == "male" else "Mai Anh"

            directed.append(cp)

        return AGYDirectorResponse(
            reasoning_steps=reasoning_steps,
            character_bible=char_bible,
            directed_cues=directed,
            backend_used=backend_used,
        )

    def _apply_self_correction(
        self,
        response: AGYDirectorResponse,
        original_cues: list[SubtitleCue],
        character_bible: dict[str, Any] | None,
        target_engine: str,
        log_cb: Callable[[str], None] | None = None,
    ) -> AGYDirectorResponse:
        """Autonomous Self-Correction: Rà soát 0 mâu thuẫn giới tính và bảo đảm 100% Character Bible."""
        char_lookup: dict[str, dict[str, Any]] = {}
        if character_bible and "characters" in character_bible:
            for ch in character_bible["characters"]:
                name = str(ch.get("name") or "").strip().lower()
                char_lookup[name] = ch
                for a in ch.get("aliases", []):
                    char_lookup[str(a).strip().lower()] = ch

        fixed_gender_count = 0
        fixed_bible_count = 0

        if target_engine == "omnivoice":
            female_preset = "ly"
            male_preset = "enceladus"
        else:
            female_preset = "Mai Anh"
            male_preset = "Hải Đăng"

        for cue in response.directed_cues:
            # 1. Ép tuân thủ 100% Character Bible
            matched = _match_bible_lock(cue.character, char_lookup)
            if matched:
                cue.gender = matched["gender"]
                cue.voice_preset_id = matched["voice_preset_id"]
                if matched.get("name"):
                    cue.character = matched["name"]
                fixed_bible_count += 1
                continue

            # 2. Rà soát mâu thuẫn giới tính dựa vào đại từ nhân xưng tự xưng tường minh
            text_to_check = f"{cue.text} {cue.speak_text}"

            # Điều kiện an toàn 1: Nếu câu có đại từ ngôi thứ ba hoặc cụm quan hệ phụ thuộc/sở hữu -> không đảo giới tính
            if self.OTHER_PERSON_RE.search(text_to_check):
                continue

            # Điều kiện an toàn 2: Nếu câu có đại từ ngôi thứ nhất trực tiếp ("tôi", "em", "con", "mình")
            # đi kèm danh từ chỉ người khác thì tuyệt đối KHÔNG đảo giới tính của người nói.
            has_first_person = bool(self.FIRST_PERSON_RE.search(text_to_check))
            if has_first_person:
                if re.search(r"\b(tôi|mình)\b", text_to_check, re.IGNORECASE):
                    continue
                if re.search(r"\b(mẹ|má|bố|cha|chồng|vợ|anh|chị|ông|bà)\b", text_to_check, re.IGNORECASE) and not (
                    self.MALE_SELF_RE.search(text_to_check) or self.FEMALE_SELF_RE.search(text_to_check)
                ):
                    continue

            # Chỉ áp dụng tự sửa khi có dấu hiệu tự xưng tường minh từ chính người nói
            has_male = bool(self.MALE_SELF_RE.search(text_to_check))
            has_female = bool(self.FEMALE_SELF_RE.search(text_to_check))

            if has_female and not has_male and cue.gender == "male":
                cue.gender = "female"
                cue.voice_preset_id = female_preset
                fixed_gender_count += 1
            elif has_male and not has_female and cue.gender == "female":
                cue.gender = "male"
                cue.voice_preset_id = male_preset
                fixed_gender_count += 1

        if log_cb and (fixed_gender_count > 0 or fixed_bible_count > 0):
            log_cb(
                f"🛡️ [AGY Self-Correction] Tự động rà soát: Khóa {fixed_bible_count} câu theo Character Bible, "
                f"hiệu chỉnh {fixed_gender_count} câu mâu thuẫn giới tính."
            )

        return response


# ---------------------------------------------------------------------------
# File-First AGY CLI Voice Director + Single-Voice Fallback
# ---------------------------------------------------------------------------

# 23 giọng gốc thật của VieNeu-TTS v3 Turbo (Bắc/Nam) + 2 preset trẻ em
_ALLOWED_AGY_VOICES: set[str] = {
    # Nam Bắc (ưu tiên chủ đạo)
    "Hải Đăng", "Quốc Tuấn", "Phạm Tuyên", "Xuân Vĩnh", "Adam bựa",
    "Minh Đức", "Thiện Minh", "Thiền Tâm Đức", "Thanh Bình",
    # Nam Nam
    "Adam", "Minh Triết", "Thái Sơn", "Đức Trí",
    # Nữ Bắc (ưu tiên chủ đạo)
    "Trúc Ly", "Ngọc Huyền", "Đoan Trang", "Mai Anh", "Ngọc Linh", "Quỳnh Anh",
    # Nữ Nam
    "Thùy Dung", "Thục Đoan", "Mỹ Duyên", "Kim Thanh",
    # Trẻ em (<10 tuổi)
    "preset_vi_child_boy", "preset_vi_child_girl",
}

_LEGACY_V8_VOICE_ALIAS: dict[str, str] = {
    "Anh Khôi": "Minh Đức",
    "Minh Quân": "Quốc Tuấn",
    "Mạnh Dũng": "Hải Đăng",
}


def _build_clean_agy_env() -> dict[str, str]:
    """Loại bỏ biến môi trường harness làm lệch cấu hình đăng nhập của agy CLI."""
    env = dict(os.environ)
    for key in ("GEMINI_HOME", "AGY_ACP_FORCE_FILE_STORAGE", "ANTIGRAVITY_SOURCE_METADATA"):
        env.pop(key, None)
    return env


def apply_default_single_voice(
    cues: list[SubtitleCue],
    default_voice_id: str = "",
    default_gender: str = "male",
) -> list[SubtitleCue]:
    """Fallback an toàn: gán đồng nhất 1 giọng mặc định cho toàn bộ cue khi phân vai lỗi."""
    raw_voice = (default_voice_id or "").strip()
    if raw_voice in _ALLOWED_AGY_VOICES:
        chosen_voice = raw_voice
    else:
        chosen_voice = "Hải Đăng" if default_gender == "male" else "Mai Anh"
    out: list[SubtitleCue] = []
    for c in cues:
        cp = c.model_copy()
        cp.text = clean_dialogue_turn_text(cp.text)
        cp.speak_text = normalize_for_vieneu(cp.text)
        cp.character = "Người dẫn truyện"
        cp.gender = default_gender if default_gender in ("male", "female") else "male"
        cp.voice_preset_id = chosen_voice
        cp.style = ""
        out.append(cp)
    return out


_SDH_NONVERBAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[\[\(][^\]\)\n]*\b(?:laughs?|laughing|chuckles?|chuckle|giggles?)\b[^\]\)\n]*[\]\)]", re.IGNORECASE), "[cười]"),
    (re.compile(r"[\[\(][^\]\)\n]*\b(?:sighs?|sighing)\b[^\]\)\n]*[\]\)]", re.IGNORECASE), "[thở dài]"),
    (re.compile(r"[\[\(][^\]\)\n]*\b(?:clears?\s+throat|coughs?|coughing)\b[^\]\)\n]*[\]\)]", re.IGNORECASE), "[hắng giọng]"),
]

_SDH_WHISPER_RE = re.compile(
    r"[\[\(][^\]\)\n]*\b(?:whispers?|whispering|softly|hushed|murmurs?|under\s+(?:his|her|their)\s+breath)\b[^\]\)\n]*[\]\)]",
    re.IGNORECASE,
)
_SDH_PHONE_RE = re.compile(
    r"[\[\(][^\]\)\n]*\b(?:on\s+phone|over\s+(?:the\s+)?phone|via\s+phone|phone|telephone|over\s+(?:the\s+)?(?:radio|intercom|pa|speaker)|speakerphone)\b[^\]\)\n]*[\]\)]",
    re.IGNORECASE,
)
_SDH_SHOUT_RE = re.compile(
    r"[\[\(][^\]\)\n]*\b(?:shouts?|shouting|yells?|yelling|screams?|screaming)\b[^\]\)\n]*[\]\)]",
    re.IGNORECASE,
)


def _infer_cue_delivery(sdh_text: str, emotion_tag: str) -> str:
    """Suy ra sắc thái delivery ('whisper', 'phone', 'shouting', 'natural') từ SDH và tag AGY."""
    emo = (emotion_tag or "").strip().lower()
    src = sdh_text or ""
    if _SDH_WHISPER_RE.search(src) or any(
        k in emo for k in ("whisper", "hushed", "thì thầm", "nói khẽ", "nói nhỏ")
    ):
        return "whisper"
    if _SDH_PHONE_RE.search(src) or any(
        k in emo for k in ("on phone", "phone", "telephone", "radio", "intercom", "điện thoại", "bộ đàm")
    ):
        return "phone"
    if _SDH_SHOUT_RE.search(src) or any(
        k in emo for k in ("shout", "yell", "scream", "hét", "quát")
    ):
        return "shouting"
    return "natural"


def _extract_sdh_nonverbal_tag(sdh_text: str) -> str | None:
    """Trích xuất thẻ biểu cảm VieNeu hợp lệ từ mô tả SDH (cười, thở dài, hắng giọng)."""
    if not sdh_text:
        return None
    for pat, tag in _SDH_NONVERBAL_PATTERNS:
        if pat.search(sdh_text):
            return tag
    return None


def _norm_agy_gender(val: object) -> str:
    g = str(val or "").strip().lower()
    if g in ("f", "female", "nữ", "nu"):
        return "female"
    if g in ("u", "unknown", "sfx"):
        return "unknown"
    return "male"


def _build_agy_file_prompt(
    input_srt_path: Path,
    output_json_path: Path,
    total_cues: int,
    movie_title: str = "",
    character_bible: dict[str, Any] | None = None,
    pyannote_summaries: list[dict[str, Any]] | None = None,
    target_engine: str = "v8_vieneu",
) -> str:
    locked_lines: list[str] = []
    if character_bible and isinstance(character_bible.get("characters"), list):
        for ch in character_bible["characters"]:
            if not isinstance(ch, dict):
                continue
            name = str(ch.get("name") or "").strip()
            raw_v = str(ch.get("voice_actor") or ch.get("voice_preset_id") or "").strip()
            voice = _LEGACY_V8_VOICE_ALIAS.get(raw_v, raw_v)
            if name and voice in _ALLOWED_AGY_VOICES:
                locked_lines.append(f'- "{name}" -> MUST use "{voice}"')
    locked_section = ""
    if locked_lines:
        locked_section = (
            "\nPRE-LOCKED CHARACTER VOICES (MUST HONOR EXACTLY):\n"
            + "\n".join(locked_lines[:30])
            + "\n"
        )
    pyannote_section = ""
    if pyannote_summaries:
        lines = []
        for s in pyannote_summaries[:25]:
            sample_preview = " | ".join(str(x)[:60] for x in (s.get("samples") or [])[:2])
            lines.append(
                f'- {s["speaker"]}: {s["lines"]} cues | F0={s.get("median_f0_hz", 0)}Hz | samples: "{sample_preview}"'
            )
        pyannote_section = (
            "\nPYANNOTE 3.1 ACOUSTIC SPEAKER CLUSTERS (ORDERED BY LINE COUNT - MOST ACTIVE FIRST):\n"
            "Every cue in the SRT starts with its acoustic cluster tag `[SPEAKER_XX]` extracted from the real vocal track.\n"
            + "\n".join(lines)
            + "\nHYBRID DIARIZATION RULES:\n"
            "- Trust `[SPEAKER_XX]` turn boundaries when acoustic and scene context agree, BUT OVERRIDE `[SPEAKER_XX]` if short, quiet, or whispered lines (e.g. calling someone's name, brief reactions) clearly belong to a different speaker or gender in the current scene (never keep a male voice from the previous scene inside an all-female scene).\n"
            "- If a cue also includes `| SDH: Name`, use BOTH acoustic cluster and SDH character name; if Pyannote merged two speakers into one `[SPEAKER_XX]`, split by SDH names and context.\n"
            "- Determine TRUE character name, TRUE gender, and TRUE age from dialogue context (F0 is only a soft hint: deep-voiced women ~155-170Hz are still female; young boys ~220-280Hz are still male children).\n"
            "- MERGE clusters that belong to the same character (e.g. normal voice vs shouting) into ONE character name and ONE locked voice.\n"
        )
    title_hint = f"Title: {movie_title}\n" if movie_title else ""
    acting_note = ""
    if target_engine == "voxcpm2":
        acting_note = (
            "6. VOXCPM2 ACTING TAGS (`short_emotion_tag`, 5th column in `cues`): "
            "Write concise English delivery style cues for expressive Controllable Cloning when the line clearly has emotion/action "
            "(e.g. \"excited, lively\", \"angry, shouting\", \"soft whisper, tense\", \"playful, teasing\", \"sad, gentle\", \"panicked, urgent\"). "
            "Use \"natural\" for normal everyday dialogue. Never use parentheses inside `short_emotion_tag`.\n"
        )
    else:
        acting_note = (
            "6. DELIVERY TAGS (`short_emotion_tag`, 5th column in `cues`): "
            "Use \"whisper\" when whispering/speaking softly under breath, \"on phone\" when speaking over phone/radio/intercom, "
            "and \"shouting\" when yelling/screaming; otherwise use \"natural\" or a brief mood tag (e.g. \"angry\", \"sad\", \"playful\").\n"
        )

    return f"""You are a senior ADR Voice Director and Script Analyst for Vietnamese dubbing.
{title_hint}Read the entire subtitle file `{input_srt_path}` and write the casting result directly to `{output_json_path}`.

OUTPUT DELIVERY RULE:
- Save ONE valid JSON file at `{output_json_path}` (UTF-8, double quotes, no trailing commas).
- DO NOT print the full JSON in your reply. Only report the output file path, total cues processed, and the bible summary.

ANTI-HALLUCINATION & CONTEXT-GROUNDING RULES:
1. ZERO GUESSWORK: Never invent or guess a speaker. Every speaker assignment MUST be backed by script/acoustic evidence.
2. SDH / PYANNOTE TAGS: Treat explicit `[SPEAKER_XX]` acoustic clusters and `[Speaker]:` SDH tags as primary evidence; use non-speech tags (`[ Groans ]`, `[ Sighs ]`) as scene/character evidence.
3. CONTINUITY: Read the full SRT first. Track scene boundaries, direct name calls, Q&A turn-taking, interruptions (`--`), and dashed multi-speaker cues (`- Line A\\n- Line B`).
4. AMBIGUITY: Use consistent role labels (`Guard 1`, `Announcer`, `Villager 1`) for minor roles. If genuinely indeterminate, use `"UNKNOWN"` (gender `"u"`).
5. CUE INTEGRITY: Cover EVERY cue ID in ascending order (1..{total_cues}). Pure sound-effect cues use speaker `"SFX"`, gender `"u"`, voice `""`, emotion `"sfx"`.
{pyannote_section}
VOICE CASTING CATALOG (REAL VIENEU-TTS v3 VOICES + 2 CHILD PRESETS):

[TIER S - TOP PRIORITY FOR MOST-ACTIVE MAIN CHARACTERS] (Natural Northern Dialogue - BEST acting quality):
- Male Tier S:
  * "Hải Đăng" (North, young/adult, clear & versatile - top male lead)
  * "Adam bựa" (North, witty, lively/comic - charismatic, humorous or eccentric lead)
  * "Quốc Tuấn" (North, youth/teen 13-22yo, bright & energetic - teen hero, best friend)
  * "Phạm Tuyên" (North, adult, natural & grounded - father, warm adult male)
  * "Xuân Vĩnh" (North, adult, calm & steady - mature/upright male lead)
- Female Tier S:
  * "Trúc Ly" (North, young/expressive - top female lead, lively woman/teen girl)
  * "Đoan Trang" (North, mature & sharp - strong female lead, mother, decisive woman)
  * "Ngọc Huyền" (North, light & gentle - sweet girl, young female, soft-spoken lead)

[TIER A - SUPPORTING, STORYTELLING, ELDERS & VILLAINS] (Use for supporting roles, narrators, elders, villains, or after Tier S is taken):
- Male Tier A:
  * "Adam" (South, relaxed & natural - easygoing supporting male)
  * "Thiện Minh" (North, warm storytelling - narrator, voice-over, gentle supporting male)
  * "Thái Sơn" (South, deep & commanding - older man, boss, authority figure, grandfather)
  * "Đức Trí" (South, dark & dramatic - villain, mysterious leader)
  * "Thiền Tâm Đức" (North, deep & slow - wise elder, master, old man)
  * "Thanh Bình" (North, soft & emotional - nostalgic narrator, gentle adult)
- Female Tier A:
  * "Ngọc Linh" (North, soft & expressive - female narrator, tender supporting female)
  * "Quỳnh Anh" (North, warm & reflective - emotional monologue, mature female)
  * "Thục Đoan" (South, poised & mature - mother, mature supporting female)
  * "Mỹ Duyên" (South, sweet & melodic - gentle supporting female)
  * "Kim Thanh" (South, deep & seasoned - experienced woman, older female)

[BROADCAST / ANNOUNCER ONLY] (DO NOT assign to main dialogue characters - ONLY for TV/Radio/PA/System/Police):
- Male: "Minh Đức" (North), "Minh Triết" (South)
- Female: "Thùy Dung" (South)
- NEVER assign "Mai Anh" to conversational characters (newsreader tone sounds flat in dialogue; only use if explicitly pre-locked).

[CHILDREN (<=12yo MANDATORY)]:
- "preset_vi_child_boy" (REQUIRED for boys aged <=12yo, e.g. Luke, Manny, Nico)
- "preset_vi_child_girl" (REQUIRED for girls aged <=12yo)
{locked_section}
CASTING RULES (STRICT):
1. LINE-COUNT PRIORITY: Rank characters by number of lines in this episode. The characters with the MOST lines MUST get [TIER S] voices first.
2. STRICT AGE MATCHING:
   - Children <=12yo MUST use `preset_vi_child_boy` or `preset_vi_child_girl`. NEVER give an adult/elder voice to a child!
   - NEVER give a child voice to teenagers (>=14yo) or adults.
   - Elders / Grandfathers / Deep Villains use `Thái Sơn`, `Thiền Tâm Đức`, `Đức Trí`, `Kim Thanh`.
3. REGION PRIORITY: Prefer NORTHERN voices for main cast; use SOUTHERN voices for contrast or supporting roles.
4. ANTI-COLLISION: Every main/recurring character conversing in the same scene MUST have a DISTINCT voice ID.
5. LOCKED CONSISTENCY: Lock ONE exact voice per character across both "bible" and "cues". Honor PRE-LOCKED CHARACTER VOICES exactly.
{acting_note}
JSON SCHEMA:
{{
  "summary": "1-2 sentence plot summary in English.",
  "bible": [["CharacterName", "m|f|u", "LockedVoiceName", "Brief note"]],
  "cues": [[1, "CharacterName", "m|f|u", "LockedVoiceName", "short_emotion_tag"]]
}}"""


def _map_agy_json_to_cues(
    vi_cues: list[SubtitleCue],
    ref_cues: list[SubtitleCue],
    parsed: dict[str, Any],
    default_voice_id: str = "Hải Đăng",
    target_engine: str = "v8_vieneu",
    pyannote_cue_speakers: dict[int, str] | None = None,
) -> tuple[list[SubtitleCue], dict[str, Any]]:
    """Ánh xạ kết quả JSON từ agy (trên ref_cues) sang danh sách vi_cues."""
    raw_cues = parsed.get("cues")
    if not isinstance(raw_cues, list) or not raw_cues:
        raise ValueError("JSON từ agy thiếu danh sách 'cues'.")

    by_id: dict[int, tuple[str, str, str, str]] = {}
    for row in raw_cues:
        if not isinstance(row, list) or len(row) < 4:
            continue
        try:
            cid = int(row[0])
        except (TypeError, ValueError):
            continue
        spk = str(row[1] or "UNKNOWN").strip()
        gender = _norm_agy_gender(row[2])
        raw_voice = str(row[3] or "").strip()
        voice = _LEGACY_V8_VOICE_ALIAS.get(raw_voice, raw_voice)
        emo = str(row[4] or "").strip() if len(row) > 4 else ""
        if voice and voice not in _ALLOWED_AGY_VOICES:
            voice = ""
        by_id[cid] = (spk, gender, voice, emo)

    if len(by_id) < max(1, int(len(ref_cues) * 0.5)):
        raise ValueError(f"JSON từ agy chỉ có {len(by_id)}/{len(ref_cues)} cues, không đạt ngưỡng an toàn.")

    # Xây dựng character_bible chuẩn hệ thống
    char_bible: dict[str, Any] = {"characters": []}
    if isinstance(parsed.get("bible"), list):
        for b in parsed["bible"]:
            if not isinstance(b, list) or len(b) < 3:
                continue
            b_name = str(b[0] or "").strip()
            b_gender = _norm_agy_gender(b[1])
            raw_b_voice = str(b[2] or "").strip()
            b_voice = _LEGACY_V8_VOICE_ALIAS.get(raw_b_voice, raw_b_voice)
            if not b_name or b_name == "SFX":
                continue
            if b_voice not in _ALLOWED_AGY_VOICES:
                b_voice = default_voice_id if b_gender != "female" else "Mai Anh"
            char_bible["characters"].append({
                "name": b_name,
                "gender": "female" if b_gender == "female" else "male",
                "voice_preset_id": b_voice,
                "voice_actor": b_voice,
                "notes": str(b[3]).strip() if len(b) > 3 else "",
            })

    same_timeline = ref_cues is vi_cues or len(ref_cues) == len(vi_cues) and all(
        v.start_ms == r.start_ms and v.end_ms == r.end_ms for v, r in zip(vi_cues, ref_cues)
    )

    directed: list[SubtitleCue] = []
    max_nonverbal = max(1, int(len(vi_cues) * 0.05)) if vi_cues else 0
    nonverbal_used = 0
    last_nv_idx = -10
    last_nv_ms = -999_999

    for idx, orig in enumerate(vi_cues, 1):
        cp = orig.model_copy()
        cp.text = clean_dialogue_turn_text(cp.text)
        chosen_pos: int | None = None

        if same_timeline:
            chosen_pos = idx if idx <= len(ref_cues) else None
            entry = by_id.get(orig.index) or by_id.get(idx)
        else:
            # Time-overlap mapping từ ref_cues (SDH tiếng Anh) sang vi_cues
            best_speech: tuple[int, int] | None = None  # (overlap_ms, ref_pos)
            best_any: tuple[int, int] | None = None
            for r_pos, rc in enumerate(ref_cues, 1):
                ov = min(orig.end_ms, rc.end_ms) - max(orig.start_ms, rc.start_ms)
                if ov <= 0:
                    continue
                r_entry = by_id.get(rc.index) or by_id.get(r_pos)
                if r_entry and r_entry[0] != "SFX" and (best_speech is None or ov > best_speech[0]):
                    best_speech = (ov, r_pos)
                if best_any is None or ov > best_any[0]:
                    best_any = (ov, r_pos)

            chosen_pos = best_speech[1] if best_speech else (best_any[1] if best_any else None)
            if chosen_pos is None:
                v_mid = (orig.start_ms + orig.end_ms) / 2
                chosen_pos = min(
                    range(1, len(ref_cues) + 1),
                    key=lambda p: abs(((ref_cues[p - 1].start_ms + ref_cues[p - 1].end_ms) / 2) - v_mid),
                )
            rc_chosen = ref_cues[chosen_pos - 1]
            entry = by_id.get(rc_chosen.index) or by_id.get(chosen_pos)

        if entry:
            spk, gender, voice, emo = entry
            if spk == "SFX" and not cp.text.strip():
                cp.character = "SFX"
                cp.gender = "male"
                cp.voice_preset_id = ""
                cp.speak_text = ""
                cp.style = "sfx"
            else:
                cp.character = spk if spk != "SFX" else "Người dẫn truyện"
                cp.gender = "female" if gender == "female" else "male"
                cp.voice_preset_id = voice or (default_voice_id if cp.gender == "male" else "Mai Anh")
                cp.style = emo
                ref_src_text = ref_cues[chosen_pos - 1].text if chosen_pos is not None else orig.text
                cp.delivery = _infer_cue_delivery(ref_src_text, emo)
                if pyannote_cue_speakers and not cp.speaker_id:
                    spk_pos = chosen_pos if chosen_pos is not None else idx
                    if pyannote_cue_speakers.get(spk_pos):
                        cp.speaker_id = str(pyannote_cue_speakers[spk_pos])
                cp.speak_text = normalize_for_vieneu(cp.text)
        else:
            cp.character = "Người dẫn truyện"
            cp.gender = "male"
            cp.voice_preset_id = default_voice_id or "Hải Đăng"
            cp.speak_text = normalize_for_vieneu(cp.text)

        # Phương án A: Gắn tiết chế nonverbal_cue từ thẻ SDH gốc (tối đa 5%, giãn cách >= 4 câu & 10s)
        cp.nonverbal_cue = None
        if (
            chosen_pos is not None
            and cp.speak_text
            and len(cp.speak_text.split()) >= 2
            and nonverbal_used < max_nonverbal
            and (idx - last_nv_idx) >= 4
            and (cp.start_ms - last_nv_ms) >= 10_000
        ):
            rc_cur = ref_cues[chosen_pos - 1]
            nv_tag = _extract_sdh_nonverbal_tag(rc_cur.text)
            if not nv_tag and chosen_pos >= 2:
                rc_prev = ref_cues[chosen_pos - 2]
                if (rc_cur.start_ms - rc_prev.end_ms) <= 600:
                    nv_tag = _extract_sdh_nonverbal_tag(rc_prev.text)
            if nv_tag:
                if target_engine == "voxcpm2":
                    vox_nv = {"[cười]": "laughing lightly", "[thở dài]": "sighing softly", "[hắng giọng]": "clearing throat"}.get(nv_tag, "")
                    if vox_nv and vox_nv not in (cp.style or "").lower():
                        cp.style = f"{cp.style}, {vox_nv}".strip(", ") if cp.style else vox_nv
                else:
                    cp.nonverbal_cue = nv_tag
                nonverbal_used += 1
                last_nv_idx = idx
                last_nv_ms = cp.start_ms

        directed.append(cp)

    return directed, char_bible


async def direct_script_with_agy_file(
    cues: list[SubtitleCue],
    work_dir: Path,
    sdh_cues: list[SubtitleCue] | None = None,
    movie_title: str = "",
    character_bible: dict[str, Any] | None = None,
    model: str = AGY_FILE_MODEL_DEFAULT,
    timeout: float = AGY_FILE_TIMEOUT,
    default_voice_id: str = "Hải Đăng",
    log_cb: Callable[[str], None] | None = None,
    pyannote_cue_speakers: dict[int, str] | None = None,
    pyannote_summaries: list[dict[str, Any]] | None = None,
    target_engine: str = "v8_vieneu",
) -> tuple[list[SubtitleCue], dict[str, Any] | None]:
    """Phân vai bằng agy CLI (ghi trực tiếp JSON), fallback về 1 giọng mặc định nếu lỗi."""
    if not cues:
        return [], character_bible

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    use_pyannote = bool(pyannote_cue_speakers and pyannote_summaries)
    if use_pyannote:
        ref_cues = cues
    else:
        ref_cues = sdh_cues if (sdh_cues and len(sdh_cues) >= max(10, int(len(cues) * 0.3))) else cues
    input_srt_path = work_dir / "agy_input_sub.srt"
    output_json_path = work_dir / "casting_result_agy.json"

    # Đánh lại số thứ tự 1..N liên tục và chuẩn hóa sang SubtitleCue (hỗ trợ cả SDHCue dataclass)
    numbered_ref: list[SubtitleCue] = []
    for idx, rc in enumerate(ref_cues, 1):
        rc_text = getattr(rc, "text", "") or ""
        rc_char = str(getattr(rc, "character", "") or "").strip()
        has_sdh_char = bool(rc_char and rc_char not in {"UNKNOWN", "Người dẫn truyện", "SFX"})
        if use_pyannote and pyannote_cue_speakers:
            spk_tag = pyannote_cue_speakers.get(idx)
            if spk_tag and has_sdh_char:
                rc_text = f"[{spk_tag} | SDH: {rc_char}] {rc_text}"
            elif spk_tag:
                rc_text = f"[{spk_tag}] {rc_text}"
            elif has_sdh_char and not rc_text.lstrip().startswith("["):
                rc_text = f"[{rc_char}]: {rc_text}"
        elif has_sdh_char and not rc_text.lstrip().startswith("["):
            rc_text = f"[{rc_char}]: {rc_text}"
        numbered_ref.append(
            SubtitleCue(
                index=idx,
                start_ms=int(rc.start_ms),
                end_ms=int(rc.end_ms),
                text=rc_text,
            )
        )
    input_srt_path.write_text(serialize_srt(numbered_ref), encoding="utf-8")
    if output_json_path.exists():
        output_json_path.unlink()

    chosen_model = (model or "").strip() or AGY_FILE_MODEL_DEFAULT
    prompt = _build_agy_file_prompt(
        input_srt_path=input_srt_path,
        output_json_path=output_json_path,
        total_cues=len(numbered_ref),
        movie_title=movie_title,
        character_bible=character_bible,
        pyannote_summaries=pyannote_summaries if use_pyannote else None,
        target_engine=target_engine,
    )

    if log_cb:
        if use_pyannote:
            src_label = f"Hybrid Pyannote {len(pyannote_summaries or [])} speakers + Việt"
        else:
            src_label = "SDH tiếng Anh" if ref_cues is sdh_cues else "phụ đề tiếng Việt"
        log_cb(f"🎭 [AGY File Director] Đang phân vai {len(numbered_ref)} câu ({src_label}) bằng {chosen_model}...")

    cmd = [
        AGY_CLI,
        "--model", chosen_model,
        "--add-dir", str(work_dir),
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--output-format", "json",
        "--print-timeout", f"{int(timeout)}s",
        "-p", prompt,
    ]

    t0 = time.monotonic()
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(work_dir),
            env=_build_clean_agy_env(),
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout + 20.0)
        except (asyncio.CancelledError, Exception):
            with contextlib.suppress(Exception):
                proc.kill()
                await proc.wait()
            raise

        if proc.returncode != 0:
            err_msg = (stderr.decode(errors="replace") or stdout.decode(errors="replace"))[:300]
            raise RuntimeError(f"agy CLI lỗi (code {proc.returncode}): {err_msg}")

        if not output_json_path.is_file():
            raise FileNotFoundError(f"agy không tạo file {output_json_path.name}")

        parsed = json.loads(output_json_path.read_text(encoding="utf-8"))
        directed, parsed_bible = _map_agy_json_to_cues(
            vi_cues=cues,
            ref_cues=numbered_ref,
            parsed=parsed,
            default_voice_id=default_voice_id or "Hải Đăng",
            target_engine=target_engine,
            pyannote_cue_speakers=pyannote_cue_speakers if use_pyannote else None,
        )
        dt = time.monotonic() - t0
        if log_cb:
            n_chars = len(parsed_bible.get("characters", []))
            n_nv = sum(1 for c in directed if getattr(c, "nonverbal_cue", None))
            nv_note = f" | gắn tiết chế {n_nv} thẻ biểu cảm" if n_nv else ""
            log_cb(f"✅ [AGY File Director] Phân vai xong {len(directed)} câu ({n_chars} nhân vật{nv_note}) trong {dt:.1f}s.")
        return directed, parsed_bible
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        fallback_voice = (default_voice_id or "").strip() or "Hải Đăng"
        if log_cb:
            log_cb(f"⚠️ [AGY File Director] Lỗi ({exc}) -> Chuyển về 1 giọng mặc định ({fallback_voice}).")
        logger.warning("AGY File Director lỗi, fallback 1 giọng mặc định (%s): %s", fallback_voice, exc)
        return apply_default_single_voice(cues, default_voice_id=fallback_voice), None


def _build_agy_translate_prompt(
    input_srt_path: Path,
    output_json_path: Path,
    total_cues: int,
    movie_title: str = "",
) -> str:
    title_hint = f"Movie/Series Title: {movie_title}\n" if movie_title else ""
    return f"""You are a senior Vietnamese Film Dubbing Translator (Biên dịch phim lồng tiếng chuyên nghiệp).
{title_hint}Read the entire English subtitle file `{input_srt_path}` and write the Vietnamese dubbing translation JSON directly to `{output_json_path}`.

OUTPUT DELIVERY RULE:
- Save ONE valid UTF-8 JSON file at `{output_json_path}` (double quotes, no trailing commas).
- DO NOT print the full JSON in your reply. Only report the output file path and total cues translated.

TRANSLATION RULES FOR VIETNAMESE DUBBING:
1. FULL-CONTEXT PRONOUNS (XƯNG HÔ CHUẨN): Read the whole episode first so character relationships, hierarchy, and Vietnamese pronouns (tớ/cậu, anh/em, cháu/ông, tôi/ngài, ta/ngươi...) stay 100% consistent throughout the episode.
2. NATURAL & CONCISE FOR VOICE ACTING: Translate into smooth, spoken Vietnamese suitable for voice-over/dubbing (not stiff literal translation). Keep lines concise so voice actors can deliver them naturally within each cue's duration. Place natural breathing commas `,` and hesitation ellipses `...` where actors pause; avoid long run-on sentences (>15 words) without a comma.
3. CLEAN SDH & SOUND EFFECTS:
   - Strip speaker labels like `[Zoë]`, `PERCY:` and inline non-speech cues like `(sighs)`, `[chuckles]` from the Vietnamese text (translate only the spoken dialogue).
   - For PURE sound-effect / music / credit cues (e.g. `[rustling, growling]`, `♪ ... ♪`, `[dramatic music]`), output an empty string `""`.
4. PROPER NOUNS: Keep Western character names, places, and mythological terms natural (e.g. Percy, Annabeth, Grover, Thalia, Mount Othrys, Zeus, Artemis...).
5. CUE INTEGRITY: Cover EVERY cue ID from 1 to {total_cues} in ascending order.

JSON SCHEMA:
{{
  "translations": [
    [1, "Lời thoại tiếng Việt tự nhiên cho câu 1"],
    [2, ""]
  ]
}}"""


async def translate_cues_with_agy_file(
    cues: list[SubtitleCue],
    work_dir: Path,
    *,
    movie_title: str = "",
    model: str = AGY_FILE_MODEL_DEFAULT,
    timeout: float = 420.0,
    log_cb: Callable[[str], None] | None = None,
) -> list[SubtitleCue]:
    """Dịch toàn bộ phụ đề tiếng Anh sang tiếng Việt chuẩn lồng tiếng bằng agy CLI (File-First)."""
    if not cues:
        return []
    work_dir.mkdir(parents=True, exist_ok=True)
    input_srt_path = work_dir / "agy_translate_in.srt"
    output_json_path = work_dir / "agy_translate_out.json"

    numbered = [
        SubtitleCue(index=i, start_ms=int(c.start_ms), end_ms=int(c.end_ms), text=c.text)
        for i, c in enumerate(cues, 1)
    ]
    input_srt_path.write_text(serialize_srt(numbered), encoding="utf-8")
    if output_json_path.exists():
        output_json_path.unlink()

    chosen_model = (model or "").strip() or AGY_FILE_MODEL_DEFAULT
    if chosen_model == "gemini-4-hydrogen-low":
        chosen_model = AGY_FILE_MODEL_DEFAULT

    prompt = _build_agy_translate_prompt(
        input_srt_path=input_srt_path,
        output_json_path=output_json_path,
        total_cues=len(numbered),
        movie_title=movie_title,
    )
    if log_cb:
        log_cb(f"🌐 [AGY Translator] Đang dịch toàn tập {len(numbered)} câu sang Tiếng Việt bằng {chosen_model}...")

    cmd = [
        AGY_CLI,
        "--model", chosen_model,
        "--add-dir", str(work_dir),
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--output-format", "json",
        "--print-timeout", f"{int(timeout)}s",
        "-p", prompt,
    ]
    t0 = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(work_dir),
        env=_build_clean_agy_env(),
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout + 20.0)
    except (asyncio.CancelledError, Exception):
        with contextlib.suppress(Exception):
            proc.kill()
            await proc.wait()
        raise

    if proc.returncode != 0:
        err_msg = (stderr.decode(errors="replace") or stdout.decode(errors="replace"))[:300]
        raise RuntimeError(f"agy translate lỗi (code {proc.returncode}): {err_msg}")
    if not output_json_path.is_file():
        raise FileNotFoundError(f"agy không tạo file {output_json_path.name}")

    parsed = json.loads(output_json_path.read_text(encoding="utf-8"))
    raw_items = parsed.get("translations") if isinstance(parsed, dict) else parsed
    trans_map: dict[int, str] = {}
    if isinstance(raw_items, list):
        for row in raw_items:
            if isinstance(row, list) and len(row) >= 2:
                try:
                    trans_map[int(row[0])] = str(row[1] or "").strip()
                except (TypeError, ValueError):
                    continue
    elif isinstance(raw_items, dict):
        for k, v in raw_items.items():
            try:
                trans_map[int(k)] = str(v or "").strip()
            except (TypeError, ValueError):
                continue

    if len(trans_map) < max(1, int(len(numbered) * 0.7)):
        raise RuntimeError(f"AGY Translator chỉ trả về {len(trans_map)}/{len(numbered)} câu.")

    out: list[SubtitleCue] = []
    skipped_sfx = 0
    for idx, orig in enumerate(cues, 1):
        vi_text = trans_map.get(idx, "").strip()
        if not vi_text:
            skipped_sfx += 1
            continue
        cp = orig.model_copy()
        cp.index = len(out) + 1
        cp.text = vi_text
        out.append(cp)

    if not out:
        raise RuntimeError("AGY Translator trả về danh sách rỗng sau khi lọc SFX.")

    dt = time.monotonic() - t0
    if log_cb:
        log_cb(
            f"✅ [AGY Translator] Dịch xong {len(out)} câu thoại (bỏ qua {skipped_sfx} câu hiệu ứng SFX) trong {dt:.1f}s."
        )
    return out


# ---------------------------------------------------------------------------
# Entry Point Bridge Function for jobs.py
# ---------------------------------------------------------------------------

async def direct_script_with_agy(
    cues: list[SubtitleCue],
    config: Any,
    english_cues: list[SubtitleCue] | None = None,
    sdh_cues: list[SubtitleCue] | None = None,
    target_engine: str = "v8_vieneu",
    character_bible: dict[str, Any] | None = None,
    sdh_reliable: bool = True,
    movie_title: str = "",
    detected_sdh_names: list[str] | None = None,
    movie_metadata: dict[str, Any] | None = None,
    log_cb: Callable[[str], None] | None = None,
    work_dir: Path | None = None,
    default_voice_id: str = "",
    pyannote_cue_speakers: dict[int, str] | None = None,
    pyannote_summaries: list[dict[str, Any]] | None = None,
) -> list[SubtitleCue]:
    """Cầu nối chính thức thay thế direct_script_auto trong jobs.py."""
    if not cues:
        return []

    if (
        work_dir is not None
        and getattr(AGYVoiceDirectorClient.direct_scene_with_thinking, "__module__", "") == __name__
    ):
        agy_model = getattr(config, "agy_model", "") or AGY_FILE_MODEL_DEFAULT
        if agy_model == "gemini-4-hydrogen-low":
            agy_model = AGY_FILE_MODEL_DEFAULT
        directed, parsed_bible = await direct_script_with_agy_file(
            cues=cues,
            work_dir=work_dir,
            sdh_cues=sdh_cues,
            movie_title=movie_title,
            character_bible=character_bible,
            model=agy_model,
            default_voice_id=default_voice_id or "Hải Đăng",
            log_cb=log_cb,
            pyannote_cue_speakers=pyannote_cue_speakers,
            pyannote_summaries=pyannote_summaries,
            target_engine=target_engine,
        )
        if parsed_bible and character_bible is not None:
            _merge_character_bible(character_bible, parsed_bible)
        return directed

    model = getattr(config, "llm_model", "gemini-3.8-flash-high") or "gemini-3.8-flash-high"
    api_base_url = getattr(config, "llm_api_base_url", "") or ""
    api_key = getattr(config, "llm_api_key", "") or getattr(config, "gemini_api_key", "") or ""
    backend = getattr(config, "agy_backend", "auto") or "auto"

    client = AGYVoiceDirectorClient(
        model=model,
        reasoning_budget=2048,
        effort="medium",
        timeout=180.0,
        backend=backend,
        enable_tools=True,
        api_base_url=api_base_url,
        api_key=api_key,
        fallback_api_key=getattr(config, "gemini_api_key", "") or "",
        fallback_model=getattr(config, "gemini_model", "gemini-3-flash-preview") or "gemini-3-flash-preview",
        cli_model=getattr(config, "agy_model", "") or "gemini-4-hydrogen-low",
        claude_model=getattr(config, "claude_model", "") or "sonnet",
    )

    scenes = detect_scene_boundaries(cues, min_cues=140, max_cues=160, min_gap_ms=2000)
    total_scenes = len(scenes)

    if log_cb:
        log_cb(
            f"🎭 [AGY Voice Director] Bắt đầu đạo diễn kịch bản: {total_scenes} phân cảnh điện ảnh ({len(cues)} câu thoại)."
        )

    accumulated_bible: dict[str, Any] = dict(character_bible) if character_bible is not None else {}
    bible_lock = asyncio.Lock()
    sem = asyncio.Semaphore(2)
    consecutive_errors = 0
    circuit_breaker_open = False
    CIRCUIT_BREAKER_LIMIT = 2
    SCENE_TIMEOUT = FCC_CLAUDE_TIMEOUT + 180.0  # đủ cho fcc-claude + dự phòng HTTP API

    async def _process_single_scene(sc: SceneChunk) -> list[SubtitleCue]:
        nonlocal consecutive_errors, circuit_breaker_open
        pad_ms = 4000
        sc_start = max(0, sc.start_ms - pad_ms)
        sc_end = sc.end_ms + pad_ms
        sc_eng = [e for e in (english_cues or []) if e.start_ms <= sc_end and e.end_ms >= sc_start]
        sc_sdh = [s for s in (sdh_cues or []) if s.start_ms <= sc_end and s.end_ms >= sc_start]

        async with sem:
            if circuit_breaker_open:
                async with bible_lock:
                    current_bible_snapshot = json.loads(json.dumps(accumulated_bible))
                return await _execute_tier2_fallback(
                    sc=sc,
                    config=config,
                    english_cues=sc_eng,
                    sdh_cues=sc_sdh,
                    target_engine=target_engine,
                    character_bible=current_bible_snapshot,
                    sdh_reliable=sdh_reliable,
                    log_cb=log_cb,
                )

            async with bible_lock:
                current_bible_snapshot = json.loads(json.dumps(accumulated_bible))

            try:
                if log_cb:
                    log_cb(
                        f"🎬 [AGY Voice Director] Phân cảnh {sc.scene_id}/{total_scenes}: "
                        f"Đang phân tích song song {len(sc.cues)} câu thoại ({sc.start_ms // 1000}s -> {sc.end_ms // 1000}s)..."
                    )

                agy_resp: AGYDirectorResponse = await asyncio.wait_for(
                    client.direct_scene_with_thinking(
                        scene=sc,
                        movie_title=movie_title,
                        detected_sdh_names=detected_sdh_names or [],
                        english_cues=sc_eng,
                        sdh_cues=sc_sdh,
                        target_engine=target_engine,
                        character_bible=current_bible_snapshot,
                        movie_metadata=movie_metadata,
                        log_cb=log_cb,
                    ),
                    timeout=SCENE_TIMEOUT,
                )

                if _validate_cues_integrity(agy_resp.directed_cues, sc.cues):
                    async with bible_lock:
                        if agy_resp.character_bible:
                            _merge_character_bible(accumulated_bible, agy_resp.character_bible)
                            if character_bible is not None:
                                _merge_character_bible(character_bible, agy_resp.character_bible)
                        consecutive_errors = 0

                    n_m = sum(1 for c in agy_resp.directed_cues if c.gender == "male")
                    n_f = sum(1 for c in agy_resp.directed_cues if c.gender == "female")
                    if log_cb:
                        log_cb(
                            f"✅ [AGY Voice Director] Phân cảnh {sc.scene_id}/{total_scenes} hoàn tất: "
                            f"Nam ({n_m}) | Nữ ({n_f}) | Tự tin {round(agy_resp.confidence_score * 100)}%"
                        )
                    return agy_resp.directed_cues
                else:
                    raise ValueError("Kết quả phân vai không khớp tính toàn vẹn kịch bản.")

            except Exception as exc:  # noqa: BLE001
                async with bible_lock:
                    consecutive_errors += 1
                    if consecutive_errors >= CIRCUIT_BREAKER_LIMIT:
                        circuit_breaker_open = True
                        if log_cb:
                            log_cb(
                                f"⚠️ [AGY Circuit Breaker] Đã gặp {consecutive_errors} lỗi liên tiếp. "
                                f"Tự động chuyển toàn bộ các phân cảnh còn lại sang direct_script_auto để tiết kiệm thời gian."
                            )

                err_desc = f"Timeout quá {SCENE_TIMEOUT}s" if isinstance(exc, asyncio.TimeoutError) else str(exc)
                if log_cb:
                    log_cb(
                        f"⚠️ [AGY Fallback] Phân cảnh {sc.scene_id}/{total_scenes} gặp sự cố ({err_desc}). "
                        f"Kích hoạt direct_script_auto để bảo toàn tiến trình."
                    )

                async with bible_lock:
                    current_bible_snapshot = json.loads(json.dumps(accumulated_bible))

                return await _execute_tier2_fallback(
                    sc=sc,
                    config=config,
                    english_cues=sc_eng,
                    sdh_cues=sc_sdh,
                    target_engine=target_engine,
                    character_bible=current_bible_snapshot,
                    sdh_reliable=sdh_reliable,
                    log_cb=log_cb,
                )

    tasks = [_process_single_scene(sc) for sc in scenes]
    scene_results = await asyncio.gather(*tasks)
    all_directed_cues: list[SubtitleCue] = []
    for res in scene_results:
        all_directed_cues.extend(res)

    if len(all_directed_cues) != len(cues):
        if log_cb:
            log_cb(
                f"⚠️ [AGY Cảnh báo] Số lượng câu thoại cuối cùng lệch ({len(all_directed_cues)} != {len(cues)}). "
                f"Kích hoạt chuẩn hóa an toàn toàn bộ kịch bản."
            )
        return _fallback_local_normalizer(cues, target_engine)

    return all_directed_cues


async def _execute_tier2_fallback(
    sc: SceneChunk,
    config: Any,
    english_cues: list[SubtitleCue],
    sdh_cues: list[SubtitleCue],
    target_engine: str,
    character_bible: dict[str, Any] | None,
    sdh_reliable: bool,
    log_cb: Callable[[str], None] | None = None,
) -> list[SubtitleCue]:
    """Thực thi Tier 2 Fallback (direct_script_auto), có bọc sẵn Tier 3 nếu gặp sự cố."""
    try:
        fallback_res = await direct_script_auto(
            cues=sc.cues,
            config=config,
            english_cues=english_cues,
            sdh_cues=sdh_cues,
            target_engine=target_engine,
            character_bible=character_bible,
            sdh_reliable=sdh_reliable,
        )
        if len(fallback_res) == len(sc.cues):
            return fallback_res
        raise ValueError(f"direct_script_auto trả về lệch số lượng câu ({len(fallback_res)} != {len(sc.cues)})")
    except Exception as exc:  # noqa: BLE001
        if log_cb:
            log_cb(
                f"⚠️ [AGY Fallback Tier 3] direct_script_auto cũng gặp sự cố ({exc}). "
                f"Áp dụng chuẩn hóa cục bộ Local Normalizer (100% offline)."
            )
        return _fallback_local_normalizer(sc.cues, target_engine)


def _fallback_local_normalizer(
    cues: list[SubtitleCue],
    target_engine: str = "v8_vieneu",
) -> list[SubtitleCue]:
    """Tier 3 Fallback: Chuẩn hóa ngữ âm và gán vai cục bộ 100% offline không cần gọi mạng/LLM."""
    result: list[SubtitleCue] = []
    for c in cues:
        cp = c.model_copy()
        if not getattr(cp, "speak_text", ""):
            if target_engine == "omnivoice":
                cp.speak_text = cp.text
            elif target_engine in ("vieneu", "v8_vieneu", "v8_dynamic"):
                cp.speak_text = normalize_for_vieneu(cp.text)
            else:
                cp.speak_text = normalize_for_f5tts(cp.text)

        g = (getattr(cp, "gender", "") or "").strip().lower()
        if g not in ("male", "female"):
            cp.gender = "male"
        else:
            cp.gender = g

        if not getattr(cp, "voice_preset_id", ""):
            if target_engine == "omnivoice":
                cp.voice_preset_id = "enceladus" if cp.gender == "male" else "ly"
            else:
                cp.voice_preset_id = "Hải Đăng" if cp.gender == "male" else "Mai Anh"

        result.append(cp)
    return result


def _merge_character_bible(
    current_bible: dict[str, Any],
    new_bible: dict[str, Any],
) -> None:
    """Hợp nhất danh sách nhân vật đã khóa giọng từ phân cảnh mới vào Hồ sơ nhân vật tích lũy."""
    if not new_bible or "characters" not in new_bible:
        return

    current_chars = current_bible.setdefault("characters", [])
    existing_names = {
        str(c.get("name", "")).strip().lower()
        for c in current_chars
        if str(c.get("name", "")).strip()
    }

    for new_ch in new_bible.get("characters", []):
        name = str(new_ch.get("name", "")).strip()
        if not name:
            continue
        if name.lower() not in existing_names:
            current_chars.append(new_ch)
            existing_names.add(name.lower())
