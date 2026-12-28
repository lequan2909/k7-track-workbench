"""Bộ kiểm thử thực nghiệm độc lập (Empirical Challenge Suite) cho module agy_director.py.

Được thiết kế bởi Challenger 2 (Fallback & Self-Correction Challenger) để kiểm chứng:
1. Thiếu cue / sai lệch tính toàn vẹn -> _validate_cues_integrity trả về False & kích hoạt fallback.
2. Timeout > 90s -> Bắt asyncio.TimeoutError và fallback trơn tru.
3. Circuit Breaker -> 2 lỗi liên tiếp ngắt mạch, các phân cảnh kế tiếp không gọi AGY.
4. Tự sửa lỗi (_apply_self_correction) -> Khảo sát đại từ nhân xưng và Character Bible.
5. Zero Crash -> Không bao giờ quăng ngoại lệ ra ngoài dưới mọi hình thức injection lỗi.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from thuyet_minh.agy_director import (
    AGYDirectorResponse,
    AGYVoiceDirectorClient,
    _validate_cues_integrity,
    detect_scene_boundaries,
    direct_script_with_agy,
)
from thuyet_minh.models import SubtitleCue


def _make_cues(count: int, gap_ms: int = 1000, duration_ms: int = 800) -> list[SubtitleCue]:
    """Hàm tạo danh sách câu thoại mẫu chuẩn SubtitleCue."""
    cues: list[SubtitleCue] = []
    t = 1000
    for i in range(1, count + 1):
        cues.append(
            SubtitleCue(
                index=i,
                start_ms=t,
                end_ms=t + duration_ms,
                text=f"Câu thoại số {i}",
                gender="male",
                voice_preset_id="Hải Đăng",
                speak_text=f"Câu thoại số {i}",
            )
        )
        t += duration_ms + gap_ms
    return cues


# ===========================================================================
# 1. EMPIRICAL TEST: Cue Integrity & Fallback upon Missing Cues
# ===========================================================================

class TestCueIntegrityAndFallback:
    """Kiểm chứng tính toàn vẹn câu thoại và cơ chế kích hoạt fallback khi AGY thiếu/lệch cue."""

    def test_validate_cues_integrity_missing_cue(self):
        """Xác minh _validate_cues_integrity trả về False khi AGY trả về thiếu cue."""
        orig = _make_cues(10)
        # Giả lập AGY chỉ trả về 9 câu (thiếu câu cuối)
        truncated_result = [c.model_copy() for c in orig[:9]]
        assert _validate_cues_integrity(truncated_result, orig) is False

    def test_validate_cues_integrity_extra_cue(self):
        """Xác minh _validate_cues_integrity trả về False khi AGY sinh thêm cue lạ."""
        orig = _make_cues(5)
        extra_result = [c.model_copy() for c in orig]
        extra_result.append(
            SubtitleCue(
                index=6,
                start_ms=10000,
                end_ms=11000,
                text="Cue phát sinh ngoài ý muốn",
                gender="male",
                speak_text="Cue phát sinh",
            )
        )
        assert _validate_cues_integrity(extra_result, orig) is False

    def test_validate_cues_integrity_shuffled_index(self):
        """Xác minh _validate_cues_integrity trả về False khi chỉ mục bị tráo đổi."""
        orig = _make_cues(4)
        shuffled = [c.model_copy() for c in orig]
        shuffled[0].index = 2
        shuffled[1].index = 1
        assert _validate_cues_integrity(shuffled, orig) is False

    def test_validate_cues_integrity_altered_timestamps(self):
        """Xác minh _validate_cues_integrity trả về False khi mốc thời gian bị lệch."""
        orig = _make_cues(3)
        altered_start = [c.model_copy() for c in orig]
        altered_start[0].start_ms += 50
        assert _validate_cues_integrity(altered_start, orig) is False

        altered_end = [c.model_copy() for c in orig]
        altered_end[1].end_ms -= 50
        assert _validate_cues_integrity(altered_end, orig) is False

    def test_validate_cues_integrity_empty_text(self):
        """Xác minh _validate_cues_integrity trả về False khi text và speak_text rỗng."""
        orig = _make_cues(3)
        blanked = [c.model_copy() for c in orig]
        blanked[0].text = "   "
        blanked[0].speak_text = ""
        assert _validate_cues_integrity(blanked, orig) is False

    def test_validate_cues_integrity_invalid_gender(self):
        """Xác minh _validate_cues_integrity trả về False khi giới tính không phải male/female."""
        orig = _make_cues(2)
        bad_gender = [c.model_copy() for c in orig]
        bad_gender[0].gender = "other"
        assert _validate_cues_integrity(bad_gender, orig) is False

        bad_gender[0].gender = ""
        assert _validate_cues_integrity(bad_gender, orig) is False

    @pytest.mark.asyncio
    async def test_direct_script_fallback_triggered_on_missing_cues(self):
        """Thực nghiệm: Khi AGY trả về thiếu cue, kích hoạt fallback direct_script_auto thành công."""
        cues = _make_cues(20)
        config = MagicMock()
        config.llm_model = "gemini-3.8-flash-high"

        # AGY trả về thiếu: chỉ 15 câu thay vì 20 câu
        agy_cues_incomplete = [c.model_copy() for c in cues[:15]]
        agy_resp = AGYDirectorResponse(
            reasoning_steps=["Đã phân vai nhưng thiếu 5 câu"],
            directed_cues=agy_cues_incomplete,
        )

        fallback_cues = [c.model_copy() for c in cues]
        for c in fallback_cues:
            c.voice_preset_id = "FallbackVoice"

        with patch.object(
            AGYVoiceDirectorClient,
            "direct_scene_with_thinking",
            new_callable=AsyncMock,
        ) as mock_agy, patch(
            "thuyet_minh.agy_director.direct_script_auto",
            new_callable=AsyncMock,
        ) as mock_auto:
            mock_agy.return_value = agy_resp
            mock_auto.return_value = fallback_cues

            logs: list[str] = []
            result = await direct_script_with_agy(cues=cues, config=config, log_cb=logs.append)

            # Xác minh:
            # 1. Kết quả cuối cùng đủ 20 câu
            assert len(result) == 20
            # 2. direct_script_auto được gọi để cứu vãn
            assert mock_auto.call_count == 1
            # 3. Log thông báo fallback do tính toàn vẹn thất bại
            assert any("gặp sự cố" in log or "Kích hoạt direct_script_auto" in log for log in logs)
            # 4. Voice preset của kết quả lấy từ fallback
            assert result[0].voice_preset_id == "FallbackVoice"


# ===========================================================================
# 2. EMPIRICAL TEST: Timeout Handling & Graceful Recovery
# ===========================================================================

class TestTimeoutHandling:
    """Kiểm chứng khả năng bắt timeout trong asyncio.wait_for và fallback trơn tru."""

    @pytest.mark.asyncio
    async def test_direct_script_timeout_mocked(self):
        """Thực nghiệm: Khi asyncio.wait_for ném TimeoutError, bắt lỗi và fallback trơn tru."""
        cues = _make_cues(30)
        config = MagicMock()
        config.llm_model = "gemini-3.8-flash-high"

        fallback_cues = [c.model_copy() for c in cues]
        for c in fallback_cues:
            c.voice_preset_id = "AutoRecoverVoice"

        with patch("thuyet_minh.agy_director.asyncio.wait_for", side_effect=TimeoutError()), patch(
            "thuyet_minh.agy_director.direct_script_auto",
            new_callable=AsyncMock,
        ) as mock_auto:
            mock_auto.return_value = fallback_cues

            logs: list[str] = []
            result = await direct_script_with_agy(cues=cues, config=config, log_cb=logs.append)

            assert len(result) == 30
            assert mock_auto.call_count == 1
            assert any("Timeout quá" in log for log in logs)
            assert result[0].voice_preset_id == "AutoRecoverVoice"

    @pytest.mark.asyncio
    async def test_direct_script_real_asyncio_wait_for_timeout(self):
        """Thực nghiệm: Kích hoạt timeout thật của asyncio.wait_for khi tác vụ chạy chậm hơn hạn mức."""
        cues = _make_cues(10)
        config = MagicMock()

        async def _slow_agent(*args, **kwargs):
            await asyncio.sleep(0.3)  # Chậm 300ms
            return AGYDirectorResponse()

        orig_wait_for = asyncio.wait_for

        async def _fast_timeout_wait_for(fut, timeout):
            # Ép timeout 0.05s để kiểm chứng cơ chế ngắt thời gian thực
            return await orig_wait_for(fut, timeout=0.05)

        with patch.object(
            AGYVoiceDirectorClient,
            "direct_scene_with_thinking",
            side_effect=_slow_agent,
        ), patch(
            "thuyet_minh.agy_director.asyncio.wait_for",
            side_effect=_fast_timeout_wait_for,
        ), patch(
            "thuyet_minh.agy_director.direct_script_auto",
            new_callable=AsyncMock,
        ) as mock_auto:
            mock_auto.return_value = [c.model_copy() for c in cues]

            logs: list[str] = []
            res = await direct_script_with_agy(cues=cues, config=config, log_cb=logs.append)

            assert len(res) == 10
            assert mock_auto.call_count == 1
            assert any("Timeout" in log for log in logs)


# ===========================================================================
# 3. EMPIRICAL TEST: Circuit Breaker State Transition & Fast Path
# ===========================================================================

class TestCircuitBreaker:
    """Kiểm chứng Circuit Breaker: 2 phân cảnh lỗi liên tiếp chuyển trạng thái ngắt mạch."""

    def _make_multi_scene_cues(self, scene_count: int, cues_per_scene: int = 130) -> list[SubtitleCue]:
        """Tạo cues với khoảng cách >= 3000ms ở biên phân cảnh để chia đúng số scene."""
        cues: list[SubtitleCue] = []
        t = 0
        idx = 1
        for s in range(scene_count):
            for c in range(cues_per_scene):
                cues.append(
                    SubtitleCue(
                        index=idx,
                        start_ms=t,
                        end_ms=t + 800,
                        text=f"Scene {s+1} - Cue {c+1}",
                        gender="male",
                        voice_preset_id="Hải Đăng",
                        speak_text=f"Scene {s+1} - Cue {c+1}",
                    )
                )
                t += 1000
                idx += 1
            # Khoảng lặng 5000ms giữa các phân cảnh
            t += 4000
        return cues

    @pytest.mark.asyncio
    async def test_circuit_breaker_trips_after_2_consecutive_failures(self):
        """Thực nghiệm: 4 phân cảnh. Scene 1 và 2 lỗi -> Scene 3 và 4 KHÔNG gọi AGY nữa."""
        cues = self._make_multi_scene_cues(scene_count=4, cues_per_scene=130)
        # Tổng cộng 520 cues, chia thành 4 scenes
        scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180, min_gap_ms=3000)
        assert len(scenes) == 4, f"Mong đợi 4 scenes, nhưng có {len(scenes)}"

        config = MagicMock()
        config.llm_model = "gemini-3.8-flash-high"

        agy_call_count = 0

        async def _mock_agy_scene(*args, **kwargs):
            nonlocal agy_call_count
            agy_call_count += 1
            raise RuntimeError(f"AGY Scene Failure #{agy_call_count}")

        async def _mock_fallback_auto(cues_arg, **kwargs):
            return [c.model_copy() for c in cues_arg]

        with patch.object(
            AGYVoiceDirectorClient,
            "direct_scene_with_thinking",
            side_effect=_mock_agy_scene,
        ), patch(
            "thuyet_minh.agy_director.direct_script_auto",
            side_effect=_mock_fallback_auto,
        ) as mock_auto:
            logs: list[str] = []
            res = await direct_script_with_agy(cues=cues, config=config, log_cb=logs.append)

            # Xác minh:
            # 1. Đủ 520 cues
            assert len(res) == 520

            # 2. AGY chỉ được gọi đúng 2 lần (Scene 1 và Scene 2)!
            # Scene 3 và Scene 4 bị Circuit Breaker chặn trước, KHÔNG được gọi vào direct_scene_with_thinking!
            assert agy_call_count == 2, f"AGY được gọi {agy_call_count} lần (kỳ vọng chỉ đúng 2 lần)"

            # 3. direct_script_auto được gọi cho mọi phân cảnh mà Director tự chia (140-160 câu/lô)
            assert mock_auto.call_count == len(detect_scene_boundaries(cues, min_cues=140, max_cues=160, min_gap_ms=2000))

            # 4. Log Circuit Breaker xuất hiện
            assert any("AGY Circuit Breaker" in log for log in logs)
            assert any("Đã gặp 2 lỗi liên tiếp" in log for log in logs)

    @pytest.mark.asyncio
    async def test_circuit_breaker_does_not_trip_if_failure_not_consecutive(self):
        """Thực nghiệm: Lỗi không liên tiếp (Scene 1 lỗi, Scene 2 thành công, Scene 3 lỗi) -> không ngắt mạch."""
        cues = self._make_multi_scene_cues(scene_count=3, cues_per_scene=130)
        scenes = detect_scene_boundaries(cues, min_cues=120, max_cues=180, min_gap_ms=3000)
        assert len(scenes) == 3

        config = MagicMock()
        call_tracker = 0

        async def _mock_agy_scene(scene, *args, **kwargs):
            nonlocal call_tracker
            call_tracker += 1
            if call_tracker in (1, 3):
                raise RuntimeError(f"Error on call {call_tracker}")
            # Call 2 thành công
            return AGYDirectorResponse(
                directed_cues=[c.model_copy() for c in scene.cues],
            )

        async def _mock_fallback_auto(cues_arg, **kwargs):
            return [c.model_copy() for c in cues_arg]

        with patch.object(
            AGYVoiceDirectorClient,
            "direct_scene_with_thinking",
            side_effect=_mock_agy_scene,
        ), patch(
            "thuyet_minh.agy_director.direct_script_auto",
            side_effect=_mock_fallback_auto,
        ):
            logs: list[str] = []
            res = await direct_script_with_agy(cues=cues, config=config, log_cb=logs.append)

            assert len(res) == 390
            # Mọi phân cảnh Director tự chia đều gọi AGY vì không có 2 lỗi liên tiếp
            assert call_tracker == len(detect_scene_boundaries(cues, min_cues=140, max_cues=160, min_gap_ms=2000))
            # Không có log Circuit Breaker ngắt
            assert not any("Circuit Breaker" in log for log in logs)


# ===========================================================================
# 4. EMPIRICAL TEST: Self-Correction & Gender Conflict Analysis
# ===========================================================================

class TestSelfCorrectionAndPronouns:
    """Kiểm chứng thực nghiệm hàm _apply_self_correction đối với các đại từ nhân xưng và Character Bible."""

    def test_apply_self_correction_mom_greeting(self):
        """'Con chào mẹ': người nói là con, chỉ nhắc tới mẹ nên KHÔNG được đổi sang giọng nữ."""
        client = AGYVoiceDirectorClient()
        cues = [
            SubtitleCue(
                index=1,
                start_ms=1000,
                end_ms=2000,
                text="Con chào mẹ",
                speak_text="Con chào mẹ",
                character="UNKNOWN",
                gender="male",  # Giả sử ban đầu gán nam
                voice_preset_id="Hải Đăng",
            )
        ]
        resp = AGYDirectorResponse(directed_cues=cues)
        corrected = client._apply_self_correction(
            response=resp,
            original_cues=cues,
            character_bible=None,
            target_engine="v8_vieneu",
        )
        cue_result = corrected.directed_cues[0]
        assert cue_result.gender == "male"
        assert cue_result.voice_preset_id == "Hải Đăng"

    def test_apply_self_correction_sisterhood_phrase_empirical_limitation(self):
        """Thực nghiệm: Xác minh giới hạn regex hiện tại của FEMALE_PRONOUNS_RE đối với cụm 'chị em mình'.

        FEMALE_PRONOUNS_RE hiện tại là:
        r"\\b(cô ấy|bà ấy|chị ấy|mẹ|má|vợ|chị gái|bác gái|nàng|tiểu thư)\\b"
        Nó chỉ chứa 'chị ấy' và 'chị gái', KHÔNG chứa 'chị em' hay 'chị em mình'.
        Do đó, has_female=False và không tự động đổi male sang female được.
        """
        client = AGYVoiceDirectorClient()
        cues = [
            SubtitleCue(
                index=1,
                start_ms=1000,
                end_ms=2000,
                text="Chị em mình cùng cố gắng nhé",
                speak_text="Chị em mình cùng cố gắng nhé",
                character="UNKNOWN",
                gender="male",  # Gán nhầm nam
                voice_preset_id="Hải Đăng",
            )
        ]
        resp = AGYDirectorResponse(directed_cues=cues)
        corrected = client._apply_self_correction(
            response=resp,
            original_cues=cues,
            character_bible=None,
            target_engine="v8_vieneu",
        )
        cue_result = corrected.directed_cues[0]
        # Bằng chứng thực nghiệm: has_female là False
        has_female = bool(client.FEMALE_PRONOUNS_RE.search(cue_result.text))
        assert has_female is False, "FEMALE_PRONOUNS_RE không bắt được cụm 'chị em mình'"
        # Do đó gender vẫn giữ nguyên là 'male'
        assert cue_result.gender == "male"

    def test_apply_self_correction_brotherhood_phrase_empirical_limitation(self):
        """Thực nghiệm: Xác minh giới hạn regex hiện tại của MALE_PRONOUNS_RE đối với cụm 'anh em ta'.

        MALE_PRONOUNS_RE hiện tại là:
        r"\\b(anh ấy|ông ấy|chú ấy|cậu ấy|ông ta|gã|bố|cha|chồng|anh trai|bác trai)\\b"
        Nó chỉ chứa 'anh ấy' và 'anh trai', KHÔNG chứa 'anh em' hay 'anh em ta'.
        Do đó, has_male=False và không tự động đổi female sang male được.
        """
        client = AGYVoiceDirectorClient()
        cues = [
            SubtitleCue(
                index=1,
                start_ms=1000,
                end_ms=2000,
                text="Anh em ta cùng xông lên!",
                speak_text="Anh em ta cùng xông lên!",
                character="UNKNOWN",
                gender="female",  # Gán nhầm nữ
                voice_preset_id="Mai Anh",
            )
        ]
        resp = AGYDirectorResponse(directed_cues=cues)
        corrected = client._apply_self_correction(
            response=resp,
            original_cues=cues,
            character_bible=None,
            target_engine="v8_vieneu",
        )
        cue_result = corrected.directed_cues[0]
        # Bằng chứng thực nghiệm: has_male là False
        has_male = bool(client.MALE_PRONOUNS_RE.search(cue_result.text))
        assert has_male is False, "MALE_PRONOUNS_RE không bắt được cụm 'anh em ta'"
        # Do đó gender vẫn giữ nguyên là 'female'
        assert cue_result.gender == "female"

    def test_apply_self_correction_supported_female_pronouns(self):
        """Người nói tự xưng nữ ('mẹ đây', 'chị nói') -> sửa sang giọng nữ."""
        client = AGYVoiceDirectorClient()
        cues = [
            SubtitleCue(
                index=1,
                start_ms=1000,
                end_ms=2000,
                text="Mẹ đây, con đừng sợ.",
                speak_text="Mẹ đây, con đừng sợ.",
                gender="male",
                voice_preset_id="Hải Đăng",
            ),
            SubtitleCue(
                index=2,
                start_ms=2500,
                end_ms=3500,
                text="Chị nói rồi mà.",
                speak_text="Chị nói rồi mà.",
                gender="male",
                voice_preset_id="Hải Đăng",
            ),
        ]
        resp = AGYDirectorResponse(directed_cues=cues)
        corrected = client._apply_self_correction(
            response=resp,
            original_cues=cues,
            character_bible=None,
            target_engine="v8_vieneu",
        )
        assert corrected.directed_cues[0].gender == "female"
        assert corrected.directed_cues[0].voice_preset_id == "Mai Anh"
        assert corrected.directed_cues[1].gender == "female"
        assert corrected.directed_cues[1].voice_preset_id == "Mai Anh"

    def test_apply_self_correction_supported_male_pronouns(self):
        """Người nói tự xưng nam ('bố đây', 'anh hứa') -> sửa sang giọng nam."""
        client = AGYVoiceDirectorClient()
        cues = [
            SubtitleCue(
                index=1,
                start_ms=1000,
                end_ms=2000,
                text="Bố đây, con ra mở cửa đi.",
                speak_text="Bố đây, con ra mở cửa đi.",
                gender="female",
                voice_preset_id="Mai Anh",
            ),
            SubtitleCue(
                index=2,
                start_ms=2500,
                end_ms=3500,
                text="Anh hứa sẽ quay lại.",
                speak_text="Anh hứa sẽ quay lại.",
                gender="female",
                voice_preset_id="Mai Anh",
            ),
        ]
        resp = AGYDirectorResponse(directed_cues=cues)
        corrected = client._apply_self_correction(
            response=resp,
            original_cues=cues,
            character_bible=None,
            target_engine="v8_vieneu",
        )
        assert corrected.directed_cues[0].gender == "male"
        assert corrected.directed_cues[0].voice_preset_id == "Hải Đăng"
        assert corrected.directed_cues[1].gender == "male"
        assert corrected.directed_cues[1].voice_preset_id == "Hải Đăng"

    def test_character_bible_strict_override_over_pronouns(self):
        """Thực nghiệm: Character Bible đã khóa thì TUYỆT ĐỐI không bị đại từ ghi đè sai lệch."""
        client = AGYVoiceDirectorClient()
        bible = {
            "characters": [
                {
                    "name": "Percy Jackson",
                    "gender": "male",
                    "voice_preset_id": "Minh Quân",
                    "aliases": ["Percy"],
                }
            ]
        }
        # Percy nói "Con chào mẹ" -> dù câu có 'mẹ' (từ khóa nữ) nhưng người nói là Percy (nam)
        cues = [
            SubtitleCue(
                index=1,
                start_ms=1000,
                end_ms=2000,
                text="Con chào mẹ, con mới đi học về.",
                speak_text="Con chào mẹ, con mới đi học về.",
                character="Percy",
                gender="female",  # Mô hình lỡ gán nữ vì thấy chữ mẹ
                voice_preset_id="Mai Anh",
            )
        ]
        resp = AGYDirectorResponse(directed_cues=cues)
        corrected = client._apply_self_correction(
            response=resp,
            original_cues=cues,
            character_bible=bible,
            target_engine="v8_vieneu",
        )
        # Character Bible lock BẮT BUỘC ép lại thành male / Minh Quân
        cue_res = corrected.directed_cues[0]
        assert cue_res.gender == "male"
        assert cue_res.voice_preset_id == "Minh Quân"
        assert cue_res.character == "Percy Jackson"


# ===========================================================================
# 5. EMPIRICAL TEST: Zero Crash Under All Fault Injections
# ===========================================================================

class TestZeroCrashUnderFaultInjections:
    """Kiểm chứng thực nghiệm: direct_script_with_agy KHÔNG BAO GIỜ quăng ngoại lệ ra ngoài."""

    @pytest.mark.parametrize(
        "fault_exception",
        [
            RuntimeError("Fatal Colab/AGY Core Dump"),
            ValueError("Malformed Schema Structure"),
            TypeError("Cannot unpack non-iterable NoneType"),
            KeyError("choices"),
            IndexError("list index out of range"),
            json.JSONDecodeError("Expecting value", "doc", 0),
            ConnectionResetError("Socket reset by peer"),
            MemoryError("Out of memory in subagent"),
        ],
    )
    @pytest.mark.asyncio
    async def test_zero_crash_on_any_agy_exception(self, fault_exception: Exception):
        """Thực nghiệm: Mọi loại Exception từ AGY đều được bắt trọn vẹn và fallback thành công."""
        cues = _make_cues(25)
        config = MagicMock()
        config.llm_model = "gemini-3.8-flash-high"

        fallback_cues = [c.model_copy() for c in cues]
        for c in fallback_cues:
            c.voice_preset_id = "SafeFallback"

        with patch.object(
            AGYVoiceDirectorClient,
            "direct_scene_with_thinking",
            side_effect=fault_exception,
        ), patch(
            "thuyet_minh.agy_director.direct_script_auto",
            new_callable=AsyncMock,
        ) as mock_auto:
            mock_auto.return_value = fallback_cues

            logs: list[str] = []
            # Lệnh gọi này TUYỆT ĐỐI không được raise bất kỳ exception nào
            result = await direct_script_with_agy(cues=cues, config=config, log_cb=logs.append)

            assert len(result) == 25
            assert mock_auto.call_count == 1
            assert result[0].voice_preset_id == "SafeFallback"

    @pytest.mark.asyncio
    async def test_zero_crash_when_direct_script_auto_also_crashes(self):
        """Thực nghiệm: Cả AGY (Tier 1) VÀ direct_script_auto (Tier 2) đều sập -> Tier 3 cứu vãn."""
        cues = _make_cues(40)
        config = MagicMock()

        with patch.object(
            AGYVoiceDirectorClient,
            "direct_scene_with_thinking",
            side_effect=RuntimeError("Tier 1 AGY Down"),
        ), patch(
            "thuyet_minh.agy_director.direct_script_auto",
            side_effect=RuntimeError("Tier 2 Gemini API Quota Exceeded"),
        ):
            logs: list[str] = []
            # Cả 2 tầng mạng đều sập, Tier 3 _fallback_local_normalizer phải tiếp quản 100% offline
            result = await direct_script_with_agy(cues=cues, config=config, log_cb=logs.append)

            assert len(result) == 40
            assert any("Tier 3" in log for log in logs)
            for c in result:
                assert c.gender in ("male", "female")
                assert bool(c.voice_preset_id)
                assert bool(c.speak_text)

    @pytest.mark.asyncio
    async def test_zero_crash_on_empty_and_single_cue(self):
        """Thực nghiệm: Đầu vào biên (rỗng, 1 câu) không gây crash."""
        config = MagicMock()

        # 1. Rỗng
        empty_res = await direct_script_with_agy(cues=[], config=config)
        assert empty_res == []

        # 2. Đúng 1 câu thoại
        single = _make_cues(1)
        with patch.object(
            AGYVoiceDirectorClient,
            "direct_scene_with_thinking",
            side_effect=RuntimeError("AGY Fail"),
        ), patch(
            "thuyet_minh.agy_director.direct_script_auto",
            new_callable=AsyncMock,
        ) as mock_auto:
            mock_auto.return_value = [c.model_copy() for c in single]
            res = await direct_script_with_agy(cues=single, config=config)
            assert len(res) == 1

    @pytest.mark.asyncio
    async def test_zero_crash_on_none_config(self):
        """Thực nghiệm: config=None không gây AttributeError."""
        cues = _make_cues(5)
        with patch.object(
            AGYVoiceDirectorClient,
            "direct_scene_with_thinking",
            side_effect=RuntimeError("Fail"),
        ), patch(
            "thuyet_minh.agy_director.direct_script_auto",
            new_callable=AsyncMock,
        ) as mock_auto:
            mock_auto.return_value = [c.model_copy() for c in cues]
            res = await direct_script_with_agy(cues=cues, config=None)
            assert len(res) == 5
