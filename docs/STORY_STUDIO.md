# Phòng thu truyện nói (tab 8): Đặc tả kỹ thuật

Mục tiêu: biến văn bản (dán, tải TXT/MD/DOCX/EPUB, văn bản gắn thẻ `[Tên]`, hoặc do LLM "Gemini custom" sáng tác) thành truyện nói tiếng Việt nhiều giọng, có phân vai và cảm xúc từng câu, đọc bằng OmniVoice v9 trên Colab T4, ghép và hậu kỳ ở máy local, xuất MP3/M4B/FLAC + SRT, và (tùy chọn) đưa vào Kho phim dạng MKV ảnh bìa để nghe trên Nuvio TV.

Ý tưởng mượn: Alexandria (kịch bản JSON + duyệt trên web + lượt sửa lỗi), audiobook-creator (LLM nhận diện nhân vật, gắn cảm xúc), TTS-Story (cú pháp `[Tên] lời`), AB Audiobooker (chia chương EPUB), Podcastfy/NotebookLM (podcast 2 người dẫn).

## 1. Nguyên tắc

* Không phá job thuyết minh cũ: mọi thay đổi model đều thêm trường có mặc định; worker v9 chỉ đổi hành vi khi `cfg["timing"] == "clips"`.
* Một GPU tại một thời điểm: job truyện dùng chung hàng đợi `JobManager._run_slot`, phiên Colab tên `tm-<job_id>`, luôn `colab stop`.
* Đọc lại từng câu và chạy tiếp khi bị ngắt nhờ **bộ nhớ đệm clip theo hash**: mỗi câu có `clip_hash` (văn bản đọc + giọng + cảm xúc + tốc độ...). Clip đã có thì không đọc lại.
* Ghép audio ở local (CPU, stdlib `wave`, cộng dồn theo **chỉ số mẫu** để 0 drift, Gotcha 5).
* Không lộ secret: cấu hình Colab của job truyện không chứa khóa LLM/R2; lỗi được che link.

## 2. Model (src/thuyet_minh/models.py, thêm mới)

```python
NARRATOR = "Người dẫn truyện"

class StoryCharacter(BaseModel):
    name: str
    gender: Literal["male", "female"] = "male"
    age_group: Literal["child", "teen", "adult", "elder"] = "adult"
    description: str = ""
    voice_id: str = ""            # "" = tự chọn khi đọc

class StoryLine(BaseModel):
    id: int                       # duy nhất trong truyện, tăng dần
    chapter: int = 0              # chỉ số trong Story.chapters
    speaker: str = NARRATOR
    text: str                     # chữ hiển thị (SRT)
    speak_text: str = ""          # chữ để đọc; rỗng => text
    emotion: str = "neutral"      # neutral|anger|joy|sadness|fear|surprise|affection|despair|disgust
    emotion_intensity: float = 0.5
    delivery: str = "natural"     # tập _ACTING_DELIVERIES của srt_utils
    pace: str = "normal"          # very_slow|slow|normal|fast|very_fast
    pause_after_ms: int = 350     # 0..5000; cuối đoạn ~900, cuối chương ~2000
    nonverbal_cue: str | None = None

class StorySettings(BaseModel):
    narrator_voice: str = "ly"
    emotion_mode: Literal["off", "light", "full"] = "full"
    speed: float = 1.0            # 0.8..1.3
    line_pause_ms: int = 350
    paragraph_pause_ms: int = 900
    chapter_pause_ms: int = 2000
    pronunciations: dict[str, str] = {}   # "Harry" -> "Ha-ri" (khớp nguyên từ, không phân biệt hoa thường)
    bgm_volume: float = 0.15      # 0 = tắt nhạc nền
    export_formats: list[Literal["mp3", "m4b", "flac"]] = ["mp3"]
    publish_to_library: bool = True

class Story(BaseModel):
    id: str
    title: str
    kind: Literal["story", "podcast", "quick"] = "story"
    summary: str = ""
    chapters: list[str] = []      # tên chương
    source_text: str = ""
    characters: list[StoryCharacter] = []
    lines: list[StoryLine] = []
    settings: StorySettings = StorySettings()
    has_cover: bool = False
    has_bgm: bool = False
    outputs: dict[str, str] = {}  # "mp3"/"m4b"/"flac"/"srt"/"mkv" -> tên file trong thư mục truyện
    duration_sec: float = 0.0
    library_item_id: str = ""
    last_job_id: str = ""
    created_at: str
    updated_at: str
```

Thay đổi không phá vỡ:
* `JobState`: thêm `kind: Literal["dub", "story"] = "dub"`, `story_id: str = ""`; Literal `status` thêm `"mixing"`, `"exporting"` (sửa luôn lỗi cũ: jobs.py đặt "mixing" ngoài Literal).
* `LibraryItem`: thêm `kind: Literal["dub", "story"] = "dub"`. Giữ `pipeline_used="local_mux"` cho truyện.

## 3. Lưu trữ

`data/stories/<story_id>/`:
* `story.json` (Story), `cover.jpg`, `bgm.<ext>`
* `clips/<clip_hash>.wav` (24 kHz mono int16 từ worker)
* `out/`: `voice_24k.wav` (tạm), `master.flac`, `<safe_title>.mp3|.m4b|.flac|.srt`
* MKV xuất bản nằm ở `library_dir/<safe_title>_story_<id>.mkv` (Kho phim quản lý).

`StoryStore` (src/thuyet_minh/story.py): `list() -> list[dict tóm tắt]`, `get(id) -> Story | None`, `save(story) -> Story` (cập nhật updated_at, ghi atomically qua file tạm + replace), `delete(id)` (xóa thư mục; không xóa mục Kho phim), `dir(id) -> Path`. `story_id` = `uuid4().hex[:10]`, luôn kiểm `re.fullmatch(r"[0-9a-f]{10}", id)` trước khi chạm đĩa (chống path traversal).

## 4. Xử lý văn bản và LLM (src/thuyet_minh/story.py)

Không sửa các hàm LLM cũ (Type B). Thêm helper riêng:

* `async chat_json(cfg: AppConfig, system: str, user: str, temperature=0.4, timeout=180, attempts=2) -> Any`: chép mẫu `direct_narration_with_gemini.run_batch` (sửa URL `/chat/completions`, header Bearer, bỏ code fence, `json.loads`, thử lại 1 lần). Thiếu cấu hình LLM thì `RuntimeError("Chưa cấu hình LLM API ...")`.
* `extract_text(filename: str, data: bytes) -> tuple[str, list[str]]`: trả (văn bản, tên chương). TXT/MD (utf-8, fallback utf-16/cp1258), SRT (bỏ số và mốc giờ), DOCX (`zipfile` + `word/document.xml`, đoạn theo `<w:p>`), EPUB (`zipfile`, đọc OPF spine theo thứ tự, mỗi tài liệu XHTML là 1 chương, tên chương = `<h1|h2|title>`). Giới hạn 20 MB, file lạ báo lỗi tiếng Việt.
* `split_chapters(text) -> list[tuple[str, str]]`: tách theo dòng tiêu đề (`^#{1,3} `, `^(Chương|Chapter|Phần|Hồi)\s+[\w\dIVXLC]+`); không có thì 1 chương tên = tiêu đề truyện.
* `split_sentences(paragraph, max_chars=220) -> list[str]`: tách câu theo `.!?…` (giữ dấu), gộp câu ngắn, cắt câu quá dài theo dấu phẩy/chấm phẩy.
* `quick_script(title, text, settings) -> (characters, lines, chapters)`: không LLM. Mỗi câu là 1 dòng người dẫn truyện, `pause_after_ms` = line/paragraph/chapter pause theo vị trí. Dùng cho chế độ "Đọc nhanh".
* `tagged_script(title, text, settings) -> (...)`: cú pháp TTS-Story. Dòng `[Tên] lời`, `[Tên|vui] lời` (cảm xúc tiếng Việt hoặc nhãn chuẩn), hoặc `Tên: lời` (Tên ≤ 30 ký tự, viết hoa chữ đầu). Dòng không thẻ = người dẫn truyện. Nhân vật mới được thêm vào `characters` (giới tính đoán theo danh sách tên/đại từ, mặc định male).
* `async llm_script(cfg, title, text, settings, on_progress=None) -> (characters, lines, chapters)`: chế độ "Truyện phân vai".
  * Chia văn bản thành khối ~3500 ký tự theo ranh giới đoạn (giữ chương).
  * **Tuần tự** từng khối (để giữ nhất quán), mỗi khối gửi kèm danh sách nhân vật đã biết (tên, giới tính, tuổi, mô tả) và 6 dòng cuối khối trước làm ngữ cảnh.
  * Đầu ra mỗi khối: `{"new_characters":[{name,gender,age_group,description}], "lines":[{speaker, text, speak_text, emotion, emotion_intensity, delivery, pace, nonverbal_cue, paragraph_end: bool}]}`.
  * Quy tắc prompt (mượn Alexandria + Voice Director): GIỮ NGUYÊN lời văn, không tóm tắt; tách lời thoại khỏi lời dẫn ("anh nói" thuộc người dẫn truyện); bỏ ngoặc kép quanh lời thoại; `speak_text` viết số/ký hiệu thành chữ, giữ dấu câu để diễn cảm; cảm xúc theo ngữ cảnh, người dẫn truyện cảm xúc nhẹ; nhãn cảm xúc chỉ trong tập chuẩn.
  * **Lượt kiểm tra** (giống Alexandria): code xác minh độ phủ bằng cách so ký tự chữ-số đã chuẩn hóa của `text` các dòng với khối gốc; nếu mất > 8% thì gọi lại khối đó 1 lần với cảnh báo; vẫn thiếu thì dùng `quick_script` cho khối đó và ghi chú.
  * Chuẩn hóa: cảm xúc qua `normalize_acting_emotion` + map v9, `delivery/pace/nonverbal` theo tập hợp lệ của `srt_utils`, intensity kẹp 0..1, speaker không có trong danh sách => thêm nhân vật mới.
* `async generate_story(cfg, brief: StoryBrief) -> dict{title, summary, text}`: sáng tác.
  * `StoryBrief`: `premise`, `genre`, `audience` (thiếu nhi/thiếu niên/người lớn), `minutes` (1..60, ~180 từ/phút), `num_characters`, `style`, `moral`, `chapters` (1..10).
  * 2 bước: (1) dàn ý JSON `{title, summary, characters[{name,gender,age_group,description}], chapters[{title, beats[]}]}`; (2) viết từng chương (tuần tự, kèm tóm tắt chương trước) thành văn xuôi có lời thoại trong ngoặc kép. Trả văn bản đầy đủ với tiêu đề chương `## <tên chương>`.
* `async podcast_script(cfg, title, source_text, minutes, host_male, host_female) -> (characters, lines, chapters)`: 2 người dẫn ("Minh" nam, "Lan" nữ), mở đầu, thảo luận ý chính, kết; câu ngắn tự nhiên, có xen `[laughter]` vừa phải.
* `suggest_voices(characters, narrator_voice) -> list[StoryCharacter]`: chỉ điền nhân vật `voice_id == ""`. Trẻ em => `tre_em_trai/tre_em_gai`; người già => ưu tiên `charon`/`leda`; còn lại xoay vòng theo `narrator_voice_catalog()` cùng giới tính, tránh trùng nhau và tránh giọng người dẫn truyện khi còn giọng khác.
* `build_cues(story) -> list[tuple[StoryLine, SubtitleCue, str]]`: (dòng, cue cho worker, clip_hash).
  * Giọng: người dẫn truyện = `settings.narrator_voice`; nhân vật = `voice_id` hoặc gợi ý; giọng lạ => `_resolve_omnivoice_voice`.
  * `speak_text` = `speak_text or text`, áp `pronunciations` (regex `\b` không phân biệt hoa thường, từ dài trước).
  * Cảm xúc: `off` => recipe trung tính (`neutral`, 0.2, natural, không nonverbal); `light` => intensity = min(intensity, 0.45), anger/disgust chỉ giữ khi intensity gốc ≥ 0.7; người dẫn truyện luôn tối đa 0.35 trừ `full`; `full` => giữ nguyên.
  * `cue.speed = settings.speed`, `cue.index = line.id`, `start_ms = end_ms = 0`, `gender` theo `omnivoice_voice_gender(voice)`.
  * `clip_hash = sha1(json(speak_text, voice, emotion, intensity, delivery, pace, speed, nonverbal, "v9"))[:16]`.

## 5. Worker Colab v9 (src/thuyet_minh/colab_worker_v9_omnivoice.py)

Nhánh thêm mới khi `cfg.get("timing") == "clips"`:
* Không tính khung phụ đề, không sinh lại câu tràn khung, không atempo, không dựng timeline.
* Sau khi tổng hợp và `store()` từng clip (giữ nguyên trim + chuẩn hóa mức): ghi `/content/job/omnivoice_clips/manifest.json` = `{"<idx>": {"file": "clip_00012.wav", "ms": 1830}}` cho câu thành công; nén `tar -cf /content/job/story_clips.tar -C /content/job/omnivoice_clips .`.
* `emit("done_audio_only", {"audio_remote_path": "/content/job/story_clips.tar", "total_cues": n, "size_bytes": ..., "failed": [idx...]})`.
* Một phần câu lỗi => vẫn trả (local báo câu nào thiếu); tất cả lỗi => `error` như cũ.

## 6. Runner (src/thuyet_minh/colab_runner.py)

* `run_job(..., extra_cfg: dict | None = None)`: trộn vào `job_cfg` sau cùng (mặc định None => không đổi gì).
* Không cần đổi phần tải: runner tải `audio_remote_path` về `output_target` (file .tar).
* Job truyện gọi `run_job(mode="audio_only", video_url="", expected_video_bytes=0, base_audio_index=-1, base_channels=2, base_lang="vie", output_format="flac", worker_version="v9_omnivoice", extra_cfg={"timing": "clips"}, ...)`.

## 7. Ghép và hậu kỳ local (src/thuyet_minh/story_audio.py, mới)

* `assemble_voice(segments: list[tuple[Path | None, int]], out_wav: Path, lead_in_ms=600, tail_ms=1500, sample_rate=24000) -> list[tuple[int, int]]`: ghi tuần tự bằng `wave` (đọc từng clip, kiểm 24 kHz mono 16-bit, khác thì đổi bằng ffmpeg), chèn im lặng theo **số mẫu** `int(sr * ms / 1000)`, trả (start_ms, end_ms) mỗi đoạn (clip None => (start, start), chỉ có pause). Không nạp toàn bộ vào RAM.
* `master_audio(voice_wav, out_flac, bgm: Path | None, bgm_volume: float) -> Path`: 48 kHz stereo, `loudnorm=I=-16:TP=-1.5:LRA=11`; có nhạc nền thì `-stream_loop -1` cho nhạc, nén sidechain theo giọng, `amix=duration=first` với **giọng là input 0** (giọng quyết định độ dài), fade-out nhạc 3 s cuối, `alimiter`.
* `export_audio(master, fmt, out, title, chapters: list[tuple[str, int, int]]) -> Path`: mp3 (`libmp3lame -q:a 2`, tag title/artist "Nuvio Dub"), flac, m4b (AAC 128k, ffmetadata chương `TIMEBASE=1/1000`, `+faststart`).
* `write_story_srt(lines_with_times, out_srt)`: dùng `serialize_srt` (bỏ qua dòng không có clip).
* `make_cover(title, out_jpg)`: ảnh 1280x720 nền gradient (ffmpeg `gradients` hoặc `color`), chữ tiêu đề bằng `drawtext` nếu có font (`fc-match`), lỗi font thì bỏ chữ.
* `mux_story_mkv(cover_jpg, master_flac, srt, out_mkv, title) -> Path`: video ảnh tĩnh H.264 (`-loop 1 -framerate 1`, `-tune stillimage`, `yuv420p`, `scale=1280:-2`, `-r 1`, `-g 2` để tua nhanh), audio AAC 192k 48 kHz stereo (chuẩn Tizen), SRT tiếng Việt, `-shortest`, tag ngôn ngữ `vie`.
* `audio_duration_sec(path)` qua `probe_media` hoặc `ffprobe`.

## 8. Job truyện (src/thuyet_minh/jobs.py)

* `_run_in_turn(job, run)` nhận coroutine factory; caller cũ đổi thành `lambda: self.execute_job(job, req)` (Type B nhỏ).
* `start_story_job(story_id, force=False, source="web") -> JobState` (`force=True` xóa cache clip, đọc lại tất cả, dùng khi kho giọng đổi): từ chối nếu truyện đang có job chưa xong (`stremio_id == f"story:{id}"`). `JobState(kind="story", story_id=id, title=f"[Truyện] {title}", stremio_type="movie", stremio_id=f"story:{id}", colab_session=f"tm-{job_id}")`, lưu đĩa, tạo task qua `_run_in_turn`.
* `execute_story_job(job, story_id)`:
  1. `preparing_sub` 5%: nạp truyện, `build_cues`, tìm câu thiếu clip (theo hash). Ghi log "Cần đọc N/M câu (đã có sẵn K câu)".
  2. Nếu thiếu: `running_colab`; chia lô ≤ 600 câu (đa số truyện chỉ 1 lô = 1 lần nạp model); mỗi lô 1 lần `run_job` (phiên riêng `tm-<job_id>` mở/tắt mỗi lô) → tải `.tar` → giải nén an toàn (chỉ tên `clip_\d+\.wav` và `manifest.json`, chặn path traversal) → đổi tên `clip_<idx>.wav` thành `clips/<hash>.wav`. Lô xong là đã lưu (chạy tiếp được nếu lô sau lỗi). Tiến độ 10..75%.
  3. Câu vẫn thiếu clip => cảnh báo, ghép bằng khoảng lặng ngắn.
  4. `mixing` 80%: `assemble_voice` → `master_audio`.
  5. `exporting` 88%: xuất định dạng chọn + SRT; cập nhật `story.outputs`, `duration_sec`, `last_job_id`.
  6. `muxing` 94% nếu `publish_to_library`: ảnh bìa (có hoặc tự tạo) → `mux_story_mkv` vào `library_dir` → `store.add_library_item(LibraryItem(id=f"story-{id}", kind="story", stremio_type="movie", stremio_id=f"story:{id}", title=title, poster=f"/stories/{id}/cover", filename, file_path, size_bytes, duration_sec, pipeline_used="local_mux", mix_mode="story", voice_name="Truyện nói", dub_audio_path="", audio_output_format="aac_20"))` (upsert theo id, xóa file MKV cũ nếu tên đổi).
  7. `completed` 100%. Job chụp bản truyện lúc bắt đầu; khi ghi kết quả (outputs, duration, library_item_id, last_job_id) phải **nạp lại story.json mới nhất rồi chỉ cập nhật các trường đó** để không ghi đè chỉnh sửa của người dùng trong lúc job chạy. Lỗi: như `execute_job` (che link), dọn `work_dir`.
* Hủy job, nạp lại khi khởi động, một GPU: dùng chung cơ chế hiện có.

## 9. API (src/thuyet_minh/app.py)

| Method | Path | Body | Trả về |
|---|---|---|---|
| GET | `/api/stories` | | `{"stories":[{id,title,kind,lines,characters,duration_sec,updated_at,has_outputs}]}` |
| POST | `/api/stories` | `{title, mode: "quick"\|"tagged"\|"llm"\|"podcast", text, settings?, podcast_minutes?}` | `{"story": Story}` (llm/podcast gọi LLM, có thể 1-3 phút) |
| GET | `/api/stories/{id}` | | `{"story": Story, "clips": {line_id: bool}}` |
| PUT | `/api/stories/{id}` | Story (title, chapters, characters, lines, settings) | `{"story": Story}` (validate: id dòng duy nhất, chapter trong phạm vi, voice hợp lệ hoặc rỗng) |
| DELETE | `/api/stories/{id}` | | `{"ok": true}` |
| POST | `/api/stories/extract` | multipart `file` | `{"text", "chapters"}` |
| POST | `/api/stories/generate` | StoryBrief | `{"title","summary","text"}` |
| POST | `/api/stories/{id}/script` | `{"mode": "llm"\|"tagged"\|"quick"}` | `{"story"}` (làm lại kịch bản từ `source_text`) |
| POST | `/api/stories/{id}/suggest-voices` | | `{"story"}` |
| POST | `/api/stories/{id}/cover` | multipart `file` (jpg/png/webp ≤ 10 MB, đổi thành jpg 1280x720) | `{"ok": true}` |
| POST/DELETE | `/api/stories/{id}/bgm` | multipart `file` (mp3/wav/flac/m4a/ogg ≤ 50 MB) | `{"ok": true}` |
| POST | `/api/stories/{id}/render` | `{"force": false}` | `{"job": JobState}` (409 nếu đang chạy) |
| GET | `/api/stories/{id}/files/{fmt}` | | FileResponse tải về (mp3/m4b/flac/srt) |
| GET | `/api/stories/{id}/lines/{line_id}/audio` | | WAV clip đã đọc (404 nếu chưa) |
| GET | `/stories/{id}/cover` | | ảnh bìa (công khai cho TV, 404 nếu không có) |
| GET | `/api/story-options` | | `{"emotions":[{id,label}], "deliveries", "paces", "voices":[{id,name,gender}], "narrator": NARRATOR}` |

Mọi `{id}` kiểm định dạng; lỗi LLM => 502 với thông điệp tiếng Việt; thiếu LLM => 400.

## 10. Addon Nuvio (src/thuyet_minh/addon.py)

* Manifest thêm catalog `{type: "movie", id: "thuyetminh_stories", name: "Truyện Nói"}`.
* `catalog`: `thuyetminh_stories` chỉ lấy `kind == "story"`; 2 catalog cũ loại `kind == "story"`.
* `poster` bắt đầu bằng `/` => nối `base_url`. Tên hiển thị truyện: `"[Truyện Nói] <title>"`.

## 11. Giao diện tab 8 "8. Phòng thu truyện" (static/index.html)

Thêm nút điều hướng thứ 8 (không đổi thứ tự nút cũ) và `<section id="tab-story">`.

1. **Danh sách truyện**: chọn để mở, "Truyện mới", xóa.
2. **Nguồn** (5 chế độ, dạng nút chọn):
   * *Sáng tác bằng Gemini*: form StoryBrief → "Viết truyện" → văn bản vào ô soạn thảo (sửa được) → "Phân vai bằng Gemini".
   * *Văn bản có sẵn*: dán hoặc tải file (TXT/MD/DOCX/EPUB/SRT) → chọn "Phân vai bằng Gemini" hoặc "Đọc nhanh 1 giọng".
   * *Văn bản gắn thẻ*: hướng dẫn cú pháp `[Tên] lời`, `[Tên|vui] lời`, `Tên: lời`.
   * *Podcast 2 người dẫn*: dán bài viết, chọn số phút.
   * *Đọc nhanh*: 1 giọng, không LLM.
3. **Nhân vật và giọng**: bảng tên, giới tính, tuổi, mô tả, chọn giọng (nhóm Nam/Nữ/Trẻ em), nút ▶ nghe theo cảm xúc (normal/angry/happy/sad), "Gợi ý giọng tự động". Giọng người dẫn truyện ở đầu bảng.
4. **Kịch bản**: bảng dòng (#, chương, người nói select, cảm xúc select, cường độ, nhịp, lời đọc sửa được, nghỉ sau (ms), ▶ nghe clip đã đọc nếu có, trạng thái "đã đọc/cần đọc"), lọc theo chương/nhân vật, thêm/xóa/tách dòng, phân trang 200 dòng.
5. **Tùy chọn đọc**: chế độ cảm xúc (tắt/nhẹ/đầy đủ), tốc độ, 3 mức nghỉ, từ điển phát âm (textarea `từ = cách đọc` mỗi dòng).
6. **Hậu kỳ và xuất bản**: ảnh bìa (tải lên, xem trước), nhạc nền (tải lên, âm lượng), định dạng xuất (MP3/M4B/FLAC), đưa vào Kho phim (Nuvio TV).
7. **Nút chính**: "Lưu", "Tạo audio" (chỉ đọc câu mới/đã sửa; job hiện ở tab 2), link tải các file đã xuất, trình phát `<audio>` bản MP3/M4B gần nhất.

Mọi chuỗi người dùng nhập đều qua `escapeHtml`. Tự lưu nháp (debounce 1.5 s) khi sửa bảng.

## 12. Kiểm thử

* `tests/test_story_text.py`: extract TXT/DOCX/EPUB (tạo zip giả), split_chapters, split_sentences, quick_script, tagged_script, pronunciations, build_cues (emotion modes, hash ổn định/đổi khi sửa), suggest_voices, llm_script với LLM giả (độ phủ + gọi lại), generate_story/podcast với LLM giả.
* `tests/test_story_audio.py`: assemble_voice (độ dài theo mẫu chính xác, thời điểm), master/export/mux bằng ffmpeg thật trên audio sine ngắn, SRT.
* `tests/test_colab_worker_v9.py`: thêm ca `timing=clips` với `_FakeModel` (manifest, tar, không refit).
* `tests/test_story_job.py`: job truyện với runner giả (ghi tar clip giả), cache hash (chạy lần 2 không gọi runner), lô, xuất bản Kho phim, catalog addon tách truyện.
* `tests/test_story_api.py`: các route chính, chặn id sai, 409.

## 13. Giọng của tôi: nhân bản và tạo giọng từ mô tả (giai đoạn 2)

### 13.1 Quy tắc mô tả giọng của OmniVoice (đã đối chiếu mã nguồn omnivoice 0.2.1, `omnivoice/utils/voice_design.py`)

`instruct` là chuỗi các mục cách nhau bởi `", "`, mỗi nhóm tối đa 1 mục, sai từ thì OmniVoice báo `ValueError: Unsupported instruct items`:
* Giới tính: `male`, `female`
* Tuổi: `child`, `teenager`, `young adult`, `middle-aged`, `elderly`
* Cao độ: `very low pitch`, `low pitch`, `moderate pitch`, `high pitch`, `very high pitch`
* Phong cách: `whisper` (tùy chọn)
* Accent tiếng Anh / phương ngữ tiếng Trung: KHÔNG dùng (vô nghĩa với tiếng Việt).
Không có seed: mỗi lần sinh từ cùng `instruct` ra một giọng ngẫu nhiên khác, nên phải **sinh nhiều ứng viên rồi khóa** giọng được chọn thành clip mẫu cố định.

### 13.2 Kho "Giọng của tôi"

* Clip: `omnivoice_bank/<voice_id>/<emotion>.wav` (+ `.txt` transcript), đúng chỗ `build_omnivoice_bank_archive` và `omnivoice_bank_clip` đã đọc, nên worker dùng được ngay, không đổi cách đóng gói.
* Metadata: `voices/custom_voices.json` = danh sách `CustomVoice{id, name, gender, age_group, kind: "clone"|"design", instruct: str="", description: str="", created_at}`.
* `voice_id` = `"my_" + 8 hex` (chữ thường, khớp `re.fullmatch(r"my_[0-9a-f]{8}")`), tránh trùng id diễn viên.
* Danh mục giọng (`narrator_voice_catalog`, `omnivoice_voice_gender`, `_resolve_omnivoice_voice`) phải nhận giọng của tôi: xuất hiện trong mọi danh sách chọn giọng (tab 1, 6, 7, 8), giữ nguyên id (không bị đổi về diễn viên mặc định), giới tính lấy từ metadata. Đổi theo kiểu thêm vào: 12 diễn viên cũ giữ nguyên thứ tự.
* `/api/voice-bank` liệt kê cả giọng của tôi (cờ `custom: true`), clip nghe thử qua route cũ.

### 13.3 Nhân bản giọng (local chuẩn bị, Colab đọc)

* `POST /api/custom-voices/clone` multipart: `name`, `gender`, `age_group`, `file` (wav/mp3/m4a/flac/ogg ≤ 30 MB), `ref_text` (tùy chọn), `start_sec`/`end_sec` (tùy chọn). Local ffmpeg: cắt đoạn (mặc định 15 s đầu, tối thiểu 3 s, tối đa 20 s), 24 kHz mono, chuẩn hóa âm lượng, bỏ lặng đầu cuối, lưu `normal.wav` (+ `.txt` nếu có ref_text).
* `POST /api/custom-voices/{id}/clips/{emotion}` (angry/happy/sad/normal): thêm clip theo cảm xúc, cùng xử lý.
* `PATCH /api/custom-voices/{id}` (đổi tên, giới tính, tuổi, ref_text của clip), `DELETE /api/custom-voices/{id}` (409 nếu đang có job chạy; truyện/nhân vật đang dùng giọng này sẽ rơi về giọng tự chọn khi đọc).
* Worker v9: nếu một clip mẫu cần dùng không có transcript thì gọi `model.load_asr_model()` (Whisper large-v3-turbo) một lần, nhận dạng, và trả transcript trong payload `done_audio_only.transcripts = {"<voice_id>/<emotion>": "..."}`; job local ghi `.txt` để lần sau không cần nhận dạng lại. Không có transcript và nạp ASR lỗi thì dùng giọng theo `instruct` và log cảnh báo rõ ràng (không im lặng).

### 13.4 Tạo giọng từ mô tả

UI (tab 4):
1. "Số giọng muốn tạo" (1..6) → hiện đúng số hàng.
2. Hai chế độ: **Thủ công**: mỗi hàng có Tên, Giới tính, Tuổi, Cao độ, Thì thầm (các ô chọn chỉ chứa từ vựng hợp lệ ở 13.1, hiển thị nhãn tiếng Việt). **Auto**: hiện thêm ô văn bản, ví dụ "nhân vật Bạch Tuyết; nhân vật hoàng tử đẹp trai", và nút "✨ Gemini đánh bóng": Gemini đọc mô tả, trả đúng N giọng, **điền vào các hàng thủ công** (người dùng vẫn sửa được), kèm 1 dòng giải thích lựa chọn.
3. "Số ứng viên mỗi giọng" (1..4) và câu mẫu (mặc định câu trung tính `DESIGN_REFERENCE_TEXT`, sửa được).
4. "Tạo giọng trên Colab" → job `kind="design"` (dùng chung hàng đợi GPU) → khi xong hiện lưới ứng viên (▶ nghe), nút "Giữ giọng này" lưu ứng viên thành giọng của tôi (`kind="design"`, `instruct` đã dùng, `.txt` = câu mẫu).
5. Lối tắt ở tab 8: nút "Tạo giọng cho nhân vật" chuyển sang tab 4 chế độ Auto, điền sẵn số giọng và mô tả từ các nhân vật đang chọn (tên, giới tính, tuổi, mô tả).

API:
* `POST /api/voice-design/polish` `{"description": str, "count": 1..6}` → `{"voices": [{"name","gender","age","pitch","whisper": bool,"note"}]}`. Prompt kèm bảng từ vựng 13.1 và cách quy đổi (vd. "hoàng tử đẹp trai" → male, young adult, low pitch; "Bạch Tuyết" → female, young adult, high pitch; "bà phù thủy" → female, elderly, low pitch). Code luôn kiểm/ép giá trị về từ vựng hợp lệ (sai thì về giá trị trung tính hợp lệ), đủ đúng `count` mục.
* `POST /api/voice-design/jobs` `{"voices":[{name,gender,age,pitch,whisper}], "candidates": 1..4, "text": str ≤ 300 ký tự}` → `{"job"}`.
* `GET /api/voice-design/jobs/{job_id}` → `{"status", "voices":[{name, instruct, candidates:[{index, url}]}]}`; `GET /api/voice-design/jobs/{job_id}/audio/{v}/{c}` → WAV.
* `POST /api/voice-design/jobs/{job_id}/keep` `{"voice": v, "candidate": c, "name": str}` → `{"voice": CustomVoice}`.
* Lưu ứng viên ở `data/voice_design/<job_id>/v{v}_c{c}.wav` + `design.json`; xóa thư mục ứng viên sau 7 ngày hoặc khi người dùng bấm "Bỏ".

Worker: nhánh `cfg["timing"] == "design"`: `cfg["design_items"] = [{"key": "v0_c1", "instruct": "...", "text": "..."}]`, sinh theo lô bằng `instruct` (không clone), lưu clip (trim + chuẩn hóa như cũ), tar phẳng `v0_c1.wav` + `manifest.json`, `done_audio_only`. Kiểm `instruct` bằng đúng từ vựng 13.1 trước khi gọi model.

### 13.5 Phân vai chạy nền và đọc lại từng câu

* Job `kind="script"` (không dùng GPU, KHÔNG xếp vào `_run_slot`, tối đa 1 job script chạy cùng lúc): `POST /api/stories` với `mode` llm/podcast tạo truyện ngay (kịch bản đọc nhanh tạm thời, `source_text` đầy đủ), khởi chạy job phân vai và trả `{"story","job"}`; `POST /api/stories/{id}/script` với llm/podcast cũng trả job. Tiến độ "khối k/n" vào log job (tab 2) và vào `GET /api/stories/{id}` (`scripting: {job_id, done, total, message}`). Xong thì nạp story mới nhất, thay `characters/lines/chapters` (giữ voice_id của nhân vật trùng tên), lưu. Hủy job được. Mở truyện đang phân vai: bảng kịch bản khóa sửa, hiện tiến độ.
* `POST /api/stories/{id}/reread` `{"line_ids":[...]}` → xóa clip cache của các câu đó (câu khác dùng chung clip cũng đọc lại), trả `{"clips"}`. Không có seed nên lần đọc sau ra bản khác. UI: nút "↻" cạnh ▶ mỗi câu đã đọc, và ô chọn nhiều + "Đọc lại các câu đã chọn"; sau đó bấm "Tạo audio" như thường.

### 13.6 Model

* `JobState.kind`: thêm `"design"`, `"script"`. Thêm `CustomVoice`, `VoiceDesignSpec{name, gender, age, pitch, whisper}`.
