# Project: Nâng Cấp Tab 8 Story Studio với AGY Director & Đa Động Cơ TTS

## Architecture
- **Mục tiêu**: Nâng cấp toàn diện Phòng thu truyện nói (Tab 8) trong Nuvio Dub với Động cơ AGY Antigravity Story Director (Gemini 3.8 Flash High Extended Thinking) và Đa động cơ TTS (VieNeu-TTS 48kHz Studio 51 giọng + OmniVoice v9 24kHz Qwen3 Diffusion), cùng tính năng xuất sách nói M4B có Bookmark chương và ảnh bìa đính kèm.
- **Ranh giới module**:
  - `src/thuyet_minh/story_director.py`: Module mới độc lập chịu trách nhiệm đạo diễn truyện bằng Extended Thinking, 4 trụ cột tư duy, phân cảnh và chạy song song 5 cảnh qua Semaphore.
  - `src/thuyet_minh/models.py`: Bổ sung `tts_engine` vào `StorySettings` (`"vieneu"` hoặc `"omnivoice"`).
  - `src/thuyet_minh/story.py`: Nâng cấp `clip_hash` phân tách theo engine, `build_cues` ánh xạ 51 giọng VieNeu hoặc 12 ensemble OmniVoice, kết nối `direct_story_with_agy`.
  - `src/thuyet_minh/colab_worker_v8_vieneu.py`: Thêm chế độ `timing == "clips"` và xuất tar clip 48kHz.
  - `src/thuyet_minh/colab_runner.py`: Nới lỏng điều kiện `is_v9` để cho phép worker v8 chạy `clips_mode`.
  - `src/thuyet_minh/jobs.py`: Đọc `tts_engine` từ `story.settings`, truyền `worker_version` tương ứng ("v8_vieneu" hoặc "v9_omnivoice"), master sample rate 48kHz / 24kHz.
  - `src/thuyet_minh/story_audio.py`: Hoàn thiện xuất file M4B có bookmark chương FFMETADATA1 và ảnh bìa đính kèm (`attached_pic`).
  - `src/thuyet_minh/app.py` & `src/thuyet_minh/static/index.html`: Cập nhật API `story-options`, thêm dropdown chọn động cơ TTS, hiển thị tiến trình tư duy AGY trên UI Tab 8.

## Code Layout
- `src/thuyet_minh/story_director.py`: Module đạo diễn truyện nói AGY.
- `src/thuyet_minh/models.py`: Khai báo Pydantic models.
- `src/thuyet_minh/story.py`: Quản lý nghiệp vụ truyện, chia câu, băm hash câu, build cues.
- `src/thuyet_minh/story_audio.py`: Xử lý âm thanh, ghép câu sample-accurate, master EBU R128, xuất M4B/MP3/FLAC/SRT/MKV.
- `src/thuyet_minh/colab_worker_v8_vieneu.py`: Worker VieNeu-TTS 48kHz trên GPU Colab.
- `src/thuyet_minh/colab_runner.py`: Điều phối phiên Colab và nạp worker script.
- `src/thuyet_minh/jobs.py`: Quản lý vòng đời Job điều phối phân vai và đọc truyện.
- `src/thuyet_minh/app.py`: FastAPI routes cho Story Studio.
- `src/thuyet_minh/static/index.html`: Giao diện Web UI Tab 8.
- `tests/test_story_director.py`: Test suite mới cho AGY Story Director.
- `tests/test_story_audio.py`: Test suite xử lý âm thanh và xuất M4B.
- `tests/test_story_job.py`: Test suite điều phối Job đọc truyện.
- `tests/test_story_api.py`: Test suite API Story Studio.

## Feature Inventory
| # | Feature | Description | Milestone | Source |
|---|---|---|---|---|
| 1 | AGY Story Director Client | Khởi tạo client Gemini 3.8 Flash High với Extended Thinking (reasoning_budget=4096) | M1 | ORIGINAL_REQUEST R1 |
| 2 | 4 Trụ Cột Tư Duy Kịch Bản | Tách bạch Lời dẫn vs Thoại, Lượt nói, Nhận diện tôn ti, Khóa Character Bible | M1 | ORIGINAL_REQUEST R1 |
| 3 | Phân cảnh tự nhiên & Semaphore(5) | Phân đoạn theo cảnh và xử lý đồng thời 5 phân cảnh với asyncio.Semaphore(5) | M1 | ORIGINAL_REQUEST R1 |
| 4 | Self-Correction & Bible Lock | Tự sửa lỗi giới tính/xưng hô, ép 100% Character Bible và bảo toàn câu chữ >= 92% | M1 | ORIGINAL_REQUEST R1 |
| 5 | Worker v8 Clips Mode | Bổ sung timing == "clips" và export_story_clips vào colab_worker_v8_vieneu.py | M2 | ORIGINAL_REQUEST R2 |
| 6 | Đa Động Cơ TTS Configuration | Bổ sung tts_engine vào StorySettings và cập nhật colab_runner.py / jobs.py | M2 | ORIGINAL_REQUEST R2 |
| 7 | Cache clip_hash theo Engine | Phân tách độc lập cache giữa VieNeu 48kHz và OmniVoice 24kHz | M2 | ORIGINAL_REQUEST R2 |
| 8 | Mapping 51 Voice Presets VieNeu | Ánh xạ danh mục 51 giọng VieNeu và 12 ensemble OmniVoice trong build_cues | M2 | ORIGINAL_REQUEST R2 |
| 9 | Xuất Sách Nói M4B Có Cover Art | FFmpeg nhúng metadata chương và ảnh bìa attached_pic vào container M4B | M3 | ORIGINAL_REQUEST R3 |
| 10 | Đóng Gói MKV / MP3 / FLAC / SRT | Duy trì đầy đủ các định dạng xuất bản vào Kho phim Nuvio TV | M3 | ORIGINAL_REQUEST R3 |
| 11 | Web UI Tab 8 Đa Động Cơ & AGY | Thêm dropdown chọn TTS Engine, danh sách 51 giọng và hiển thị tiến trình tư duy AGY | M3 | ORIGINAL_REQUEST R3 |
| 12 | Test Suite 100% Pass | Toàn bộ unit tests và integration tests đạt 100% pass với uv run pytest | M4 | ORIGINAL_REQUEST R4 |
| 13 | Linter Ruff Sạch 0 Lỗi | Đạt chuẩn linting uv run ruff check . không có warning hay error | M4 | ORIGINAL_REQUEST R4 |
| 14 | Ổn Định Dịch Vụ Systemd | Dịch vụ thuyet-minh.service chạy ổn định cổng 8787 | M4 | ORIGINAL_REQUEST R4 |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|---|---|---|---|
| M1 | AGY Story Director Engine | Xây dựng module story_director.py, 4 trụ cột tư duy, Semaphore(5), Self-Correction, tích hợp vào jobs.py | none | DONE |
| M2 | Đa Động Cơ TTS (VieNeu 48k & OmniVoice v9) | Nâng cấp worker v8 clips mode, colab_runner.py, clip_hash theo engine, models.py, jobs.py 48kHz | M1 | IN_PROGRESS |
| M3 | Xuất Sách Nói M4B & Giao Diện Web UI | story_audio.py nhúng cover art vào M4B, app.py /api/story-options, index.html Tab 8 | M2 | PLANNED |
| M4 | E2E Testing, Ruff Lint & Nghiệm Thu | Test suite hoàn chỉnh, ruff check, kiểm tra M4B ffprobe chapters, verify service 8787 | M3 | PLANNED |

## Interface Contracts
### `story_director.py` ↔ `jobs.py` & `story.py`
- `direct_story_with_agy(story: Story, tts_engine: str = "vieneu", progress_cb: Callable[[str, float], None] | None = None) -> tuple[list[StoryLine], list[StoryCharacter]]`:
  - Input: Đối tượng `Story`, động cơ TTS mục tiêu (`"vieneu"` hoặc `"omnivoice"`), callback cập nhật tiến trình kịch bản.
  - Output: Danh sách `StoryLine` đã phân vai và chuẩn hóa ngữ âm, danh sách `StoryCharacter` đã khóa hồ sơ.
  - Exception handling: Tự động fallback về `quick_script` nếu Circuit Breaker ngắt mạch.

### `story.py` ↔ `story_audio.py` & `jobs.py`
- `clip_hash(speak_text: str, voice: str, emotion: str, intensity: float, delivery: str, pace: str, speed: float, nonverbal: str | None, engine: str = "vieneu") -> str`:
  - Input: Các thuộc tính câu đọc + tên động cơ (`"vieneu"` hoặc `"omnivoice"`).
  - Output: 16 ký tự hex SHA-1.
- `build_cues(story: Story, line_ids: set[str] | None = None) -> list[tuple[StoryLine, SubtitleCue, str]]`:
  - Trả về danh sách bộ ba: Dòng kịch bản, SubtitleCue cho Colab, mã clip_hash tương ứng.

### `story_audio.py` ↔ `jobs.py`
- `export_audio(master_flac: Path, fmt: str, out_path: Path, title: str = "", chapters: list[tuple[int, int, str]] | None = None, cover: Path | None = None) -> Path`:
  - Hỗ trợ `fmt == "m4b"`: nhúng FFMETADATA1 và ảnh bìa đính kèm nếu `cover` tồn tại.
- `assemble_voice(clips_dir: Path, entries: list[tuple[StoryLine, SubtitleCue, str]], sample_rate: int = 48000) -> tuple[Path, list[tuple[int, int, str]]]`:
  - Hỗ trợ `sample_rate = 48000` (VieNeu) hoặc `24000` (OmniVoice), trả về đường dẫn file WAV và danh sách mốc thời gian cue.
