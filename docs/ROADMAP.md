# Lộ trình phát triển — Thuyet Minh (Nuvio OmniVoice)

Tài liệu lưu lại kế hoạch nâng cấp 3 giai đoạn để tạo thuyết minh chuẩn phim đa nhân vật, khớp thời gian chính xác trên TV Samsung Tizen.

---

## Hiện trạng đã hoàn thành & kiểm chứng thực tế
* **Hệ thống Web UI + Addon `Thuyet Minh` (`port 8787`):** Kết nối trực tiếp `aiometadata`, `aiostreams` (TorBox), `submaker`, hỗ trợ HTTP `206 Partial Content` và khớp mọi ID (IMDb, TMDB, `:season:episode`).
* **Kiến trúc tách việc Colab / Local:** Colab T4 chỉ tạo file audio thuyết minh (`dub_vi.m4a`) và tự động `colab stop` tắt VM ngay khi tải xong audio; máy local tải video đa luồng 8 kết nối (~28 MB/s) và ghép `.mkv` (giữ ngoại cảnh 5.1 hạ kênh `FC` / 2.0 ducking). Hỗ trợ ghép lại video khác hoàn toàn trên máy local (`POST /api/library/{id}/remux`).
* **Kiểm chứng thực tế trên TV Samsung Tizen:** Tập test *Love, Death & Robots — S01E02 (Three Robots)* (`361 MB`, 166 câu) phát mượt và khớp hoàn toàn thuyết minh trên Nuvio TV.

---

## Giai đoạn 1 — Khớp phụ đề & Timing chuẩn tuyệt đối cho phim dài
*Mục tiêu: Khắc phục dứt điểm lỗi trôi/lệch sub ở phim dài 2–3 tiếng (như trường hợp `Inception`) và tăng tương thích hiển thị trên Nuvio TV.*

1. **[Đã xong] Căn `ffsubsync` toàn phim + Chế độ `Auto Sync Sub`:**
   * Đổi thứ tự trong `JobManager`: tải video về máy trước (hoặc chạy với `--multi-segment-sync --skip-intro-outro`), sau đó chạy `ffsubsync` trên toàn bộ track audio gốc kèm `--split-penalty 5` (chống lệch cắt cảnh kiểu `alass`) và `--skip-sync-on-low-quality`.
   * Chế độ `subtitle_mode="auto"` tự xếp hạng sub từ `submaker` theo tên release + `videoHash`, thử top ứng viên và chọn bản có điểm đồng bộ tốt nhất, ghi rõ `offset` và `framerate scale` vào log.
2. **[Đã xong] Trích xuất phụ đề nhúng sẵn trong file phim MKV:**
   * `probe_subtitle_tracks` quét các track phụ đề nhúng (`0:s:...`), ưu tiên lấy làm mốc chuẩn `--reference-stream` / `--pgs-ref-stream` khi căn sub Việt, hoặc trích thẳng sub Việt nhúng sẵn (`extract_embedded_subtitle`).
3. **Forced Alignment / WhisperX trên Colab GPU (Tùy chọn bổ sung sau nếu gặp phim không có sub khớp):**
   * Khi phụ đề tải ngoài bị sai bản cắt cảnh và không có sub nhúng, gửi riêng track audio nhẹ (~50–150 MB) lên Colab chạy Faster-Whisper / WhisperX để lấy mốc thời gian thoại chính xác từng câu.
4. **[Đã xong] Xem trước đối chiếu trước khi chạy Colab TTS:**
   * Endpoint `POST /api/subtitles/sync-preview` và nút kiểm tra trên Web UI hiển thị `SyncReport` kèm 5 câu đầu / giữa / cuối sau sync.
5. **[Đã bỏ qua theo nhu cầu] Đóng gói `.mp4`:** Giữ nguyên chuẩn `.mkv` do Nuvio Tizen phát được mọi định dạng.

---

## Giai đoạn 2 — Phân biệt Người 1, Người 2 & Thuyết minh đa nhân vật (Kiểu NekoDub)
*Mục tiêu: Tự động nhận diện các nhân vật đối thoại và gán giọng đọc riêng biệt cho từng vai.*

1. **[Đã xong — Bước 2.1] Bộ 13 giọng Preset đa nhân vật & Nền tảng đa giọng (`colab_worker.py`):**
   * Mở rộng `DEFAULT_VOICE_PRESETS` trong `config.py` lên 13 giọng hợp chuẩn tag OmniVoice: 3 Nữ trưởng thành (`moderate/low/high pitch`), 3 Nam trưởng thành (`moderate/low/very low pitch`), Thiếu nữ, Thiếu niên, Nữ/Nam trung niên, Bà lão, Ông lão, Trẻ em (kèm tự nâng cấp kho cũ & API `POST /api/voices/seed-defaults`).
   * Hỗ trợ `SubtitleCue.speaker_id`, `voices` + `speaker_map` trong `ColabDubRunner` và `prepare_voice_references`/`resolve_cue_voice` trong `colab_worker.py`.
2. **[Đã xong — Bước 2.2] Nhận diện người nói (Speaker Diarization) & Gán giọng tự động không trùng:**
   * Local trích track thoại 16kHz mono Opus (`diarizer.py:extract_dialogue_audio`, ưu tiên kênh Center `FC` nếu là 5.1) rồi gửi lên Colab (~2–20 MB).
   * Trên Colab GPU (`colab_worker.py:diarize_dialogue_on_worker`), dùng `microsoft/wavlm-base-plus-sv` (`WavLMForXVector`) + đo cao độ `F0` để gom cụm nhân vật (`SPEAKER_00`, `SPEAKER_01`...) và giải phóng VRAM trước khi nạp OmniVoice.
   * Hỗ trợ chọn trực tiếp trên Web UI 3 chế độ: `presets` (tự map không trùng vào 13 giọng Việt sạch), `clone_actors` (cắt đoạn thoại sạch nhất của từng vai để clone giọng gốc diễn viên + Whisper ASR), hoặc `single` (1 giọng).
3. **[Đã xong — Bước 2.3] Trích xuất âm thanh 24kHz từ phim & Clone trực tiếp giọng diễn viên gốc:**
   * Nâng cấp trích track thoại lên 24kHz Opus 48kbps (`diarizer.py:extract_dialogue_audio`) để dữ liệu nạp lên Colab đạt đúng tần số mẫu 24kHz gốc của OmniVoice.
   * Khi chọn `clone_actors`, Colab tự cắt clip mẫu 24kHz chất lượng cao cho từng nhân vật phát hiện được và chạy Whisper ASR để lấy transcript mẫu làm `ref_text`, giữ trọn âm sắc của diễn viên gốc.
   * Áp dụng thuật toán chọn đỉnh RAPT cho F0 (`_pick_fundamental_lag`) chống nhân đôi quãng 8 (không còn nhầm nam thành nữ), thêm regex fallback chống gãy JSON cho `Qwen2.5-3B-Instruct`, và tự động lưu trữ log đầy đủ ra `data/logs/{job_id}.log` / `.json`.

---

## Giai đoạn 3 — Tối ưu tốc độ Colab, nhịp đọc & an toàn tài nguyên
*Mục tiêu: Giảm thời gian thuê GPU Colab trên phim dài và nâng cao trải nghiệm nghe tự nhiên.*

1. **Tăng tốc sinh giọng OmniVoice bằng `voice_clone_prompt`:**
   * Tính trước embedding giọng mẫu (`voice_clone_prompt`) 1 lần cho mỗi `voice_id` thay vì tính lại ở từng câu thoại để rút ngắn thời gian xử lý cho phim 1.500–2.000 câu.
2. **Nhịp đọc tự nhiên hơn:**
   * Tối ưu prompt dịch Gemini theo mật độ âm tiết/giây, tận dụng khoảng lặng kế tiếp trước khi ép tốc độ, và hạ trần nén `atempo` xuống `<= 1.2x` để giọng không bị gấp.
3. **Cơ chế chống sót VM Colab & Cache Drive tùy chọn:**
   * Thêm retry tự động cho `colab stop`, kiểm tra lại `colab sessions` sau khi dừng và nút **"Tắt tất cả VM Colab"** trên Web UI.
   * Bổ sung tùy chọn mount Google Drive (theo ADR-0002) để lưu cache model HuggingFace cho người dùng có nhu cầu khởi động nhanh.
