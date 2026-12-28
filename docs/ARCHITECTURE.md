# Kiến trúc hệ thống: Thuyet Minh (Nuvio Tizen Dubbing)

Tài liệu chốt thiết kế sau phiên thống nhất yêu cầu (Q1–Q15).

## 1. Thành phần chính (Chạy tại `<workspace-dir>`)
* **Tech Stack:** Python (`FastAPI`, `uvicorn`, `uv`), `ffmpeg` / `ffprobe`, `ffsubsync`, `google-colab-cli` (`colab`).
* **Cấu hình bảo mật (`config.json` / `.env` - nằm trong `.gitignore`):** Lưu URL của `aiometadata`, `aiostreams` (TorBox), `submaker`, `GEMINI_API_KEY` (tùy chọn), đường dẫn **Kho phim**, và cổng mạng LAN.
* **Web UI (`http://<LAN-IP>:<port>/`):**
  1. Tìm kiếm / duyệt phim từ `aiometadata`, chọn tập và tự chuẩn hóa ID (`tt...` / `kitsu:...`).
  2. Lấy danh sách nguồn video từ `aiostreams` (kèm dung lượng, tên file) và soi track âm thanh qua `ffprobe` để chọn **Track nền**.
  3. Lấy danh sách phụ đề từ `submaker` (ưu tiên tiếng Việt, hỗ trợ dịch dự phòng qua Gemini API theo độ dài câu hoặc upload `.srt`), xem trước và tự động căn khớp (`ffsubsync`) nếu cần.
  4. Chọn **Giọng mẫu** lưu trên máy (hoặc Voice Design), chọn **Chế độ trộn**, và bấm tạo job.
  5. Quản lý **Kho phim** (xem trạng thái, dung lượng, xóa thủ công).
* **Addon Stremio/Nuvio (`http://<LAN-IP>:<port>/manifest.json`):**
  * Tên Addon: **Thuyet Minh**.
  * Trả về các phim đã có sẵn trong **Kho phim** cho ứng dụng Nuvio native trên TV Samsung Tizen qua HTTP LAN (hỗ trợ HTTP Range để tua mượt).

## 2. Hai luồng xử lý theo dung lượng (< 30GB vs >= 30GB)
1. **Phim `< 30GB` (Colab Full Pipeline):**
   * `colab new --gpu T4` → kiểm tra `df -h` trên Colab (yêu cầu trống >= `2.2x` dung lượng phim; nếu thiếu tự động chuyển sang luồng Local).
   * Upload giọng mẫu (<1MB) + `.srt` chuẩn → Colab tải video từ TorBox, chạy OmniVoice sinh giọng Việt, trộn Track nền thành Track 1 (`vie` AAC 48kHz) + giữ Track 2 (gốc) bằng `ffmpeg -c:v copy` ra file `.mkv`.
   * Colab mở endpoint HTTP streaming tạm qua `cloudflared` tunnel → máy local kéo thẳng vào **Kho phim** (hỗ trợ resume, tránh giới hạn RAM của `colab download`) → xác nhận đủ byte → tự động chạy `colab stop`.
2. **Phim `>= 30GB` (Local Mux Pipeline):**
   * Máy local tải video từ TorBox trực tiếp vào thư mục tạm/Kho phim.
   * Colab T4 (`colab new --gpu T4`) chỉ nhận `.srt` + giọng mẫu → tạo track audio thuyết minh (~50–100MB) → máy local tải file audio về → `colab stop` ngay lập tức.
   * Máy local chạy `ffmpeg -c:v copy` trộn và đóng gói `.mkv` (2 track audio, AAC 48kHz chuẩn Tizen) vào **Kho phim** rồi xóa file tạm.
