"""Unit tests for sdh_matcher module."""

from thuyet_minh.models import SubtitleCue
from thuyet_minh.sdh_matcher import (
    _classify_gender_from_tag,
    match_sdh_to_vietnamese_cues,
    parse_sdh_cues,
)

SAMPLE_SDH_SRT = """1
00:00:08,208 --> 00:00:10,458
[theme music playing]

2
00:00:33,875 --> 00:00:35,875
[man panting]

3
00:00:58,166 --> 00:00:59,791
I'm gonna die here.

4
00:03:08,750 --> 00:03:11,000
[computer] Life Hutch, activated.

5
00:03:11,083 --> 00:03:13,208
Warning, damage detected.

6
00:04:59,500 --> 00:05:00,791
[male pilot] Nova 6, en route.

7
00:05:00,875 --> 00:05:02,291
[female pilot] Nova 9, en route.
"""


def test_classify_gender_from_tag():
    assert _classify_gender_from_tag("man") == "male"
    assert _classify_gender_from_tag("male worker 1") == "male"
    assert _classify_gender_from_tag("male pilot") == "male"
    assert _classify_gender_from_tag("father") == "male"
    assert _classify_gender_from_tag("Terence") == "male"

    assert _classify_gender_from_tag("woman") == "female"
    assert _classify_gender_from_tag("female worker") == "female"
    assert _classify_gender_from_tag("female pilot") == "female"
    assert _classify_gender_from_tag("mother") == "female"
    assert _classify_gender_from_tag("computer") == "female"
    assert _classify_gender_from_tag("Claire") == "female"

    # Three Robots / Sci-fi characters
    assert _classify_gender_from_tag("robot 1") == "female"
    assert _classify_gender_from_tag("robot 2") == "male"
    assert _classify_gender_from_tag("X-Bot 4000") == "male"
    assert _classify_gender_from_tag("cat") == "male"
    assert _classify_gender_from_tag("narrator") == "male"
    assert _classify_gender_from_tag("voiceover") == "male"


def test_parse_sdh_cues():
    sdh_cues = parse_sdh_cues(SAMPLE_SDH_SRT)
    assert len(sdh_cues) == 7

    # Cue 1: Music sound effect
    assert sdh_cues[0].is_sound_effect is True

    # Cue 4: Computer
    assert sdh_cues[3].character == "computer"
    assert sdh_cues[3].gender == "female"

    # Cue 6: Male pilot
    assert sdh_cues[5].gender == "male"

    # Cue 7: Female pilot
    assert sdh_cues[6].gender == "female"


def test_match_sdh_to_vietnamese_cues():
    sdh_cues = parse_sdh_cues(SAMPLE_SDH_SRT)

    vi_cues = [
        SubtitleCue(index=1, start_ms=58166, end_ms=59791, text="Tôi sẽ chết ở đây."),
        SubtitleCue(index=2, start_ms=188750, end_ms=191000, text="Trạm Cứu Nạn, đã kích hoạt."),
        SubtitleCue(index=3, start_ms=191083, end_ms=193208, text="Cảnh báo, phát hiện hư hại."),
        SubtitleCue(index=4, start_ms=299500, end_ms=300791, text="Nova Sáu, đang đến."),
        SubtitleCue(index=5, start_ms=300875, end_ms=302291, text="Nova Chín, đang đến."),
    ]

    matched = match_sdh_to_vietnamese_cues(vi_cues, sdh_cues, default_lead_gender="male")

    assert len(matched) == 5

    # Cue 1: Terence (fallback default lead male)
    assert matched[0].gender == "male"

    # Cue 2: Computer (female)
    assert matched[1].gender == "female"
    assert matched[1].character == "computer"

    # Cue 3: Follows computer closely (< 2.5s) -> continuity keeps computer/female
    assert matched[2].gender == "female"
    assert matched[2].character == "computer"

    # Cue 4: Male pilot
    assert matched[3].gender == "male"

    # Cue 5: Female pilot
    assert matched[4].gender == "female"


def test_is_sound_effect_tag_and_no_narrator_leak():
    from thuyet_minh.sdh_matcher import is_sound_effect_tag

    # Hiệu ứng âm thanh phải bị loại bỏ
    assert is_sound_effect_tag("[clicking]") is True
    assert is_sound_effect_tag("[mine clicking]") is True
    assert is_sound_effect_tag("[explosion]") is True
    assert is_sound_effect_tag("[camera shutter clicking]") is True
    assert is_sound_effect_tag("[screaming, gasping]") is True
    assert is_sound_effect_tag("[jazzy music playing]") is True

    # Tên nhân vật hợp lệ không được coi là sound effect
    assert is_sound_effect_tag("[robot 1]") is False
    assert is_sound_effect_tag("[robot 2]") is False
    assert is_sound_effect_tag("[X-Bot 4000]") is False
    assert is_sound_effect_tag("[K-VRC]") is False
    assert is_sound_effect_tag("[11-45-G]") is False
    assert is_sound_effect_tag("[Terence]") is False

    # Kiểm tra không rò rỉ "Người dẫn truyện" cho câu đối thoại
    sdh_raw = """1\n00:01:00,000 --> 00:01:05,000\n[robot 1] Hello world\n\n2\n00:01:10,000 --> 00:01:15,000\n[clicking]\n"""
    sdh_parsed = parse_sdh_cues(sdh_raw)
    assert sdh_parsed[1].is_sound_effect is True
    assert sdh_parsed[1].character == ""

    vi_cues = [
        SubtitleCue(index=1, start_ms=60000, end_ms=65000, text="Xin chào thế giới"),
        SubtitleCue(index=2, start_ms=70000, end_ms=75000, text="Câu này không có tag tên"),
    ]
    res = match_sdh_to_vietnamese_cues(vi_cues, sdh_parsed)
    assert res[0].character == "robot 1"
    assert res[1].character == ""  # Không được gán là "Người dẫn truyện"



def test_score_sdh_quality_counts_real_named_tags_only():
    from thuyet_minh.sdh_matcher import parse_sdh_cues, score_sdh_quality

    srt = "\n".join(
        f"{i + 1}\n00:00:{i * 2 + 1:02d},000 --> 00:00:{i * 2 + 2:02d},000\n{t}\n"
        for i, t in enumerate([
            "[RICK] Morty!", "[MORTY] Yeah?", "<i>Still Morty talking</i>", "[laughs] Ha ha.",
            "[MAN] Hey!", "[blows raspberry]", "Plain line.", "[RICK] Let's go.",
        ])
    )
    q = score_sdh_quality(parse_sdh_cues(srt))
    assert (q.named_cues, q.tagged_cues, q.distinct_names) == (3, 4, 2)
    assert not q.is_excellent


def _random_cues(n, seed, min_gap=1500, max_gap=6000):
    import random

    from thuyet_minh.models import SubtitleCue

    rng = random.Random(seed)
    t, out = 0, []
    for i in range(n):
        t += rng.randint(min_gap, max_gap)
        out.append(SubtitleCue(index=i + 1, start_ms=t, end_ms=t + 1200, text="x"))
    return out


def test_measure_sync_quality_detects_offset():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import measure_sync_quality

    ref = _random_cues(300, seed=1)
    good = [SubtitleCue(index=c.index, start_ms=c.start_ms + 150, end_ms=c.end_ms, text="x") for c in ref[::2]]
    shifted = [SubtitleCue(index=c.index, start_ms=c.start_ms + 2500, end_ms=c.end_ms + 2500, text="x") for c in ref[::2]]
    assert measure_sync_quality(good, ref).ok
    assert not measure_sync_quality(shifted, ref).ok
    assert measure_sync_quality(good[:5], ref) is None  # quá ít câu thì không đo


def test_names_ending_in_ly_or_ing_are_not_truncated_or_dropped():
    from thuyet_minh.sdh_matcher import parse_sdh_cues, score_sdh_quality
    from thuyet_minh.srt_utils import _is_delivery_tag, _norm_speaker_tag

    assert _norm_speaker_tag("Jack Kelly") == "jack kelly"
    assert _norm_speaker_tag("Captain Kelly") == "captain kelly"
    assert _norm_speaker_tag("Agent Sterling") == "agent sterling"
    assert _norm_speaker_tag("X-Bot 4000 grunting, groaning") == "x-bot 4000"
    for name in ("kelly", "billy", "emily", "king", "sterling"):
        assert not _is_delivery_tag(name), name
    for tag in ("softly", "whispering", "in spanish", "laughs"):
        assert _is_delivery_tag(tag), tag

    srt = "\n".join(
        f"{i + 1}\n00:00:{i * 2 + 1:02d},000 --> 00:00:{i * 2 + 2:02d},000\n{t}\n"
        for i, t in enumerate(["[Kelly] Hi.", "[Billy] Yo.", "DR. JONES: Sit down.", "[Kelly] Again."])
    )
    q = score_sdh_quality(parse_sdh_cues(srt))
    assert (q.named_cues, q.distinct_names) == (4, 3)


def test_measure_sync_quality_rejects_shift_on_dense_reference():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.srt_utils import measure_sync_quality

    # Phụ đề mốc dày (SDH có cả câu hiệu ứng, 0.6-2.5s một câu): lệch 2.5s vẫn "trúng" nhiều câu do ngẫu nhiên
    ref = _random_cues(900, seed=2, min_gap=600, max_gap=2500)
    vi = [SubtitleCue(index=c.index, start_ms=c.start_ms + 100, end_ms=c.end_ms, text="x") for c in ref[::3]]
    shifted = [SubtitleCue(index=c.index, start_ms=c.start_ms + 2500, end_ms=c.end_ms + 2500, text="x") for c in vi]
    assert measure_sync_quality(vi, ref).ok
    assert not measure_sync_quality(shifted, ref).ok


def test_filter_junk_subtitles_strips_ass_music_styles_and_extended_symbols():
    from thuyet_minh.srt_utils import filter_junk_subtitles

    ass_content = """[Script Info]
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1
Style: OP_Romaji,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1
Style: ED1,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:04.00,OP_Romaji,,0,0,0,,Yappa paa yappa paa
Dialogue: 0,0:00:05.00,0:00:08.00,Default,,0,0,0,,Chào buổi sáng Ranma!
Dialogue: 0,0:00:09.00,0:00:12.00,Default,,0,0,0,,♬ Giai điệu ngân vang ♬
Dialogue: 0,0:00:13.00,0:00:16.00,Default,,0,0,0,,[singing]
Dialogue: 0,0:00:17.00,0:00:20.00,Default,,0,0,0,,Hôm nay chúng ta đi tập võ.
Dialogue: 0,0:00:21.00,0:00:24.00,ED1,,0,0,0,,Lời kết thúc bài hát
"""
    cleaned, removed = filter_junk_subtitles(ass_content)
    assert "Chào buổi sáng Ranma!" in cleaned
    assert "Hôm nay chúng ta đi tập võ." in cleaned
    assert "Yappa paa" not in cleaned
    assert "Giai điệu ngân vang" not in cleaned
    assert "[singing]" not in cleaned
    assert "Lời kết thúc bài hát" not in cleaned
    assert len(removed) == 4


def test_filter_singing_cues_from_reference_with_safety_guard():
    from thuyet_minh.models import SubtitleCue
    from thuyet_minh.sdh_matcher import (
        filter_singing_cues_from_reference,
        is_singing_cue_text,
    )

    assert is_singing_cue_text("♪ La la la ♪")
    assert is_singing_cue_text("[singing] Happy birthday to you")
    assert not is_singing_cue_text("Ranma, mau chạy đi!")

    vi_cues = [
        SubtitleCue(index=1, start_ms=1000, end_ms=4000, text="Một ngày mới nắng lên rồi"),
        SubtitleCue(index=2, start_ms=5000, end_ms=8000, text="Chào cậu buổi sáng!"),
        SubtitleCue(index=3, start_ms=9000, end_ms=12000, text="Chúng ta đi ăn sáng nhé."),
        SubtitleCue(index=4, start_ms=13000, end_ms=16000, text="Được thôi, đi nào!"),
        SubtitleCue(index=5, start_ms=17000, end_ms=20000, text="Hôm nay trời đẹp quá."),
    ]
    ref_cues = [
        SubtitleCue(index=1, start_ms=900, end_ms=4100, text="♪ A brand new sunny day ♪"),
        SubtitleCue(index=2, start_ms=5000, end_ms=8000, text="Good morning!"),
    ]
    kept, dropped = filter_singing_cues_from_reference(vi_cues, ref_cues)
    assert dropped == 1
    assert len(kept) == 4
    assert all("nắng lên" not in c.text for c in kept)

    # Chốt an toàn: nếu > 40% câu bị đánh dấu hát thì hủy lọc, giữ nguyên toàn bộ
    all_sing_ref = [SubtitleCue(index=i + 1, start_ms=c.start_ms, end_ms=c.end_ms, text="♪ Song ♪") for i, c in enumerate(vi_cues)]
    kept_safe, dropped_safe = filter_singing_cues_from_reference(vi_cues, all_sing_ref)
    assert dropped_safe == 0
    assert len(kept_safe) == len(vi_cues)


def test_parse_sdh_cues_ignores_ranma_sfx_and_extracts_speaker_after_sfx():
    from thuyet_minh.sdh_matcher import is_sound_effect_tag, parse_sdh_cues

    for fx in ("whimpers", "skeleton rattles", "knocks", "clanks", "weight clangs", "thunderclap", "growls"):
        assert is_sound_effect_tag(fx), fx

    srt = """1
00:03:50,000 --> 00:03:51,500
{\\an8}[whimpers]

2
00:03:58,000 --> 00:04:00,000
- [Tofu chuckles] - [Kasumi] Oh, Akane.

3
00:04:02,000 --> 00:04:04,000
- Oh! I... - [skeleton rattles]

4
00:12:48,000 --> 00:12:50,000
- [weight clangs] - [metallic ringing]
"""
    parsed = parse_sdh_cues(srt)
    assert parsed[0].character == ""
    assert parsed[1].character == "Kasumi"
    assert parsed[2].character == ""
    assert parsed[3].character == ""
    sarah = parse_sdh_cues("1\n00:00:01,000 --> 00:00:03,000\n- [chuckles] - [Sarah] Hello.\n")[0]
    assert sarah.character == "Sarah" and sarah.gender == "female"
