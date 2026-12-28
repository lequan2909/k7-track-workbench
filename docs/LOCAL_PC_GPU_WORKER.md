# Hướng Dẫn Kiến Trúc & Vận Hành Local PC GPU Worker (Windows 11 / GTX 1080)

Tài liệu này mô tả cách kết nối máy tính Windows 11 có GPU NVIDIA (ví dụ `PC_Worker` chạy **GTX 1080 8 GB VRAM**) làm **GPU Worker trong mạng LAN** cho máy chủ `nuvio-dub` (Linux, cổng `8787`), song song với Google Colab.

---

## 1. Triết Lý Thiết Kế: An Toàn Win 11 & Idle = 0 MB VRAM

Để đảm bảo không bao giờ làm chậm máy, không lỗi Windows 11 và không chiếm tài nguyên khi rảnh, `pc_worker/` sử dụng kiến trúc **Subprocess Isolation (Cô lập tiến trình con)**:

1. **Môi trường ảo cô lập 100% (`.venv`):** Toàn bộ PyTorch, `pyannote.audio`, `vieneu` chỉ cài nằm gọn trong `pc_worker\.venv`. Không chỉnh sửa Registry, không cài driver, không đụng Python hệ thống của Windows 11.
2. **Tiến trình Server chính (`server.py`) KHÔNG nạp PyTorch/CUDA:**
   * Khi rảnh (Idle): chỉ tốn **~45 MB RAM**, **0 MB VRAM**, **~0% CPU**.
   * Healthcheck (`GET /health`) chỉ gọi `nvidia-smi` nhẹ để đọc thông tin GPU/VRAM.
3. **Giải phóng 100% RAM & VRAM ngay sau mỗi tác vụ:**
   * Mỗi lần xử lý `pyannote/speaker-diarization-3.1` (`worker_pyannote.py`) hoặc tổng hợp `VieNeu-TTS v3 Turbo 48 kHz` (`worker_vieneu.py`) chạy trong **1 subprocess riêng biệt**.
   * Ngay khi subprocess kết thúc, Windows tự động thu hồi **100% RAM và 100% VRAM về 0 MB**, tuyệt đối không bao giờ bị rò rỉ VRAM sau nhiều tập phim.
4. **Khóa tuần tự (`asyncio.Lock`):** Đảm bảo tại một thời điểm chỉ chạy tối đa 1 tác vụ GPU, tránh tràn 8 GB VRAM của GTX 1080.

---

## 2. Cấu Trúc Thư Mục & API

```
pc_worker/
├── server.py           # FastAPI server nhẹ (cổng 8790, Idle = 0 MB VRAM)
├── worker_pyannote.py  # Subprocess tách người nói pyannote/speaker-diarization-3.1 + đo F0
├── worker_vieneu.py    # Subprocess tổng hợp VieNeu-TTS v3 Turbo 48 kHz -> FLAC lossless
├── setup_win11.ps1     # Script cài đặt cô lập cho Windows 11 + GTX 1080 (PyTorch cu121)
└── start_worker.bat    # File bật nhanh worker trên Windows 11
```

### API Endpoints của PC Worker (`http://<IP-LAN-PC>:8790`)
* `GET /health`: Trả trạng thái `ok`, tên máy, tên GPU, VRAM tổng/đang dùng/trống, trạng thái `busy`.
* `POST /api/pyannote`: Nhận `audio` (WAV 16 kHz kênh Center) + `hf_token` -> trả JSON `{"segments": [...], "speaker_f0": {...}}`.
* `POST /api/tts-v8`: Nhận `config_json` (danh sách cues + `total_ms`) -> trả stream file `dub_48k.flac` (48 kHz lossless, 0.0ms drift).

---

## 3. Tương Thích GTX 1080 (Kiến Trúc Pascal `sm_61`)

* Các bản PyTorch mới (`torch>=2.8 + cu128`) đã ngừng hỗ trợ dòng card GTX 10xx (`sm_61`).
* Script `setup_win11.ps1` cài cố định **`torch==2.5.1+cu121`** và **`torchaudio==2.5.1+cu121`** (hỗ trợ đầy đủ CUDA 12.1 cho GTX 1080).

---

## 4. Cài Đặt & Chạy Trên Máy Windows 11 (`PC_Worker`)

1. Copy thư mục `pc_worker/` sang máy Windows 11 (ví dụ `D:\nuvio-pc-worker\`).
2. Mở PowerShell trong thư mục đó và chạy 1 lần duy nhất:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup_win11.ps1
   ```
3. Cho phép cổng `8790` trên Windows Firewall mạng nội bộ (Private Network) nếu Windows hỏi lần đầu.
4. Bấm đúp `start_worker.bat` khi muốn bật worker. Muốn tắt chỉ cần đóng cửa sổ CMD.

---

## 5. Cấu Hình Trên Web Quản Lý `:8787`

Trên giao diện web `http://<LAN-IP>:8787`, bạn có thể điều khiển nguồn GPU ở **3 nơi**:

1. **Tab Cài đặt (`Settings`):**
   * Nhập **Local PC GPU Worker URL** (ví dụ `http://192.168.1.50:8790`).
   * Bấm **Kiểm tra kết nối PC** để xem trạng thái Online, tên card GTX 1080 và VRAM trống.
   * Chọn **Nguồn GPU mặc định**: `Tự động (Ưu tiên PC, tắt thì Colab)` / `PC Local` / `Google Colab`.
2. **Tab Lồng tiếng (`Dubbing`):**
   * Chọn nhanh **Nguồn GPU xử lý** riêng cho từng tập phim trước khi bấm chạy.
3. **Tab Cấu hình Nuvio TV Addon (`Nuvio`):**
   * Chọn **Nguồn GPU xử lý khi bấm trên TV** (`Tự động` / `Chỉ chạy PC Local` / `Chỉ chạy Google Colab`).
   * Với chế độ **Tự động**: khi `PC_Worker` đang bật, mọi lệnh bấm từ TV Samsung sẽ chạy siêu tốc trên GTX 1080; khi bạn tắt `PC_Worker`, hệ thống tự chuyển mượt sang Google Colab trong 2 giây mà không báo lỗi.
