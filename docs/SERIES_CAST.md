# Ghi nhớ giọng nhân vật theo bộ phim (Series Cast Memory)

Vấn đề: mỗi tập lập Hồ sơ nhân vật (Character Bible) lại từ đầu, nên cùng một nhân vật có thể đổi giọng giữa các tập (Percy Jackson: tập 3 Grover = orus, tập 4 Grover = enceladus). Giọng trẻ em (`tre_em_trai/tre_em_gai`, Voice Design ngẫu nhiên mỗi phiên) còn bị gán cho vai chính.

Mục tiêu: chọn giọng một lần (tự động ở tập đầu hoặc chỉnh tay), các tập sau dùng lại; chặn cứng giọng trẻ em cho vai chính bằng mã; lưu và xem báo cáo phân vai của từng job.

Chỉ áp dụng cho chế độ phân vai (`narration_mode == "cast"`). Thuyết minh 1/2 giọng không đổi.

## 1. Lưu trữ (src/thuyet_minh/series_cast.py, mới)

* `series_key(stremio_id) -> str | None`: phần trước dấu `:` đầu tiên, phải khớp `^tt\d{5,10}$` (phim lẻ cũng dùng, mỗi phim 1 bộ nhớ). Không khớp => None (không ghi nhớ).
* File: `data/series_cast/<series_key>.json`, ghi atomically (tmp + os.replace), có khóa luồng.
* Model (trong models.py):
  ```python
  class SeriesCharacter(BaseModel):
      name: str
      aliases: list[str] = []
      gender: Literal["male", "female"] = "male"
      age_group: Literal["child", "teen", "adult", "elder"] = "adult"
      voice_id: str
      locked: bool = False          # True = người dùng chọn tay, máy không bao giờ đổi
      lines_total: int = 0
      episodes: list[str] = []      # vd "1:3", "1:4"
      updated_at: str
  class SeriesCast(BaseModel):
      series_id: str
      title: str = ""
      characters: list[SeriesCharacter] = []
      updated_at: str
  ```
* `SeriesCastStore(root_dir)`: `get(series_id)`, `save(cast)`, `list()` (tóm tắt), `delete(series_id)`.

## 2. Áp dụng trong pipeline (jobs.py, khối phân vai)

Thứ tự sau khi có `character_bible`:
1. `apply_series_cast(bible, cast) -> (bible, notes)`: nhân vật trong bible khớp (tên hoặc biệt danh, dùng `_match_bible_lock` của srt_utils) với bộ nhớ => ép `voice_preset_id/voice_actor/gender/age_group` theo bộ nhớ. Nhân vật mới mà giọng bible chọn đã "thuộc về" nhân vật khác trong bộ nhớ => đổi sang giọng trống cùng giới tính (ưu tiên hợp tuổi) từ `narrator_voice_catalog` (không lấy giọng của tôi `custom`, không lấy giọng đã có chủ). Hết giọng trống thì giữ nguyên và ghi chú.
2. `req.speaker_map` (tab 7) như cũ, ghi đè sau cùng (thủ công thắng).
3. Voice Director như cũ.
4. **Chặn cứng giọng trẻ em cho vai chính** `enforce_child_guard(cues, bible) -> (cues, notes)`: đếm số câu theo `cue.character`; nhân vật dùng `tre_em_*` mà là vai chính (số câu ≥ max(12, 6% tổng câu thoại) hoặc thuộc 4 nhân vật nhiều câu nhất) => đổi mọi câu của nhân vật đó sang `orus` (nam) / `autonoe`, rồi `kore` (nữ), tránh giọng đang dùng bởi nhân vật chính khác trong tập và trong bộ nhớ khi có thể; cập nhật cả bible. Ngoại lệ: nhân vật đã `locked` trong bộ nhớ với giọng trẻ em (người dùng chủ động chọn) thì giữ.
5. `update_series_cast(cast, bible, cues, episode) -> cast`: cộng số câu; thêm nhân vật mới có ≥ 3 câu (bỏ "Người dẫn truyện", "UNKNOWN", tên chung chung kiểu Man/Woman/Guard/Voice/Crowd/Người đàn ông...); nhân vật đã có và chưa khóa giữ nguyên giọng (không đổi theo bible); ghi `episodes`. Lưu.
   * Nếu `req.save_cast_to_series` (mặc định True) và có `speaker_map`: các nhân vật trong `speaker_map` được lưu `locked=True` với giọng đã chọn.
6. Log đầy đủ: "Đã khóa giọng N nhân vật: A (giọng), B (giọng), ..." tối đa 12 tên; thêm dòng "🧠 [Giọng theo bộ phim] Dùng lại K nhân vật đã nhớ, thêm M nhân vật mới" và các ghi chú chặn giọng trẻ em.
7. Mọi lỗi ở bộ nhớ không được làm hỏng job: log cảnh báo và tiếp tục như cũ.

## 3. Báo cáo phân vai mỗi job

* Sau bước 5 ghi `data/logs/<job_id>.cast.json`: `{"series_id", "episode", "characters": [{"name", "voice_id", "voice_name", "gender", "age_group", "lines", "source": "series"|"bible"|"manual"|"guard"}], "male_lines", "female_lines", "notes": [...]}` sắp theo số câu giảm dần.
* `clear_finished_jobs` xóa luôn file `.cast.json` của job bị xóa.
* `GET /api/jobs/{job_id}/cast` => nội dung trên (404 nếu không có).

## 4. API bộ nhớ

* `GET /api/series-cast` => `{"series": [{series_id, title, characters, updated_at}]}`.
* `GET /api/series-cast/{series_id}` => `{"cast": SeriesCast}` (404 nếu chưa có; id phải khớp `^tt\d{5,10}$`).
* `PUT /api/series-cast/{series_id}` body `{"title", "characters": [...]}` => kiểm voice_id hợp lệ (diễn viên, trẻ em, hoặc giọng của tôi còn tồn tại), tên không trùng (không phân biệt hoa thường), lưu; nhân vật người dùng sửa giọng => `locked=True` (UI gửi sẵn cờ).
* `DELETE /api/series-cast/{series_id}` (quên cả bộ) và `DELETE /api/series-cast/{series_id}/characters/{name}`.
* `JobCreateRequest.save_cast_to_series: bool = True` (thêm mới, có mặc định).

## 5. Giao diện (static/index.html)

* Tab 7: thẻ "🧠 Giọng theo bộ phim" cho phim đang chọn ở tab 1 (và danh sách các bộ đã nhớ để chọn): bảng Tên, Biệt danh, Giới tính, Tuổi, Giọng (select như tab 7, có nhóm Giọng của tôi), ▶ nghe, Khóa (checkbox), Số câu, Các tập, Xóa; nút Lưu, Quên cả bộ. Checkbox "Lưu giọng đã chọn cho cả bộ phim" (mặc định bật) khi tạo job phân vai thủ công.
* Tab 2: job phân vai đã xong có nút "🎭 Phân vai" mở bảng báo cáo (`/api/jobs/{id}/cast`): nhân vật, giọng, số câu, nguồn (Bộ nhớ/Gemini/Thủ công/Chặn trẻ em), ghi chú.

## 6. Kiểm thử

* `tests/test_series_cast.py`: series_key; store; apply_series_cast (khớp biệt danh, đổi giọng bị trùng chủ); enforce_child_guard (vai chính bị đổi, vai phụ giữ, locked giữ); update_series_cast (thêm mới, bỏ tên chung, không đổi giọng đã nhớ, speaker_map => locked); API (validate id, voice, 404); job dùng runner giả: tập 1 ghi bộ nhớ, tập 2 dùng lại đúng giọng, file cast.json đúng.
