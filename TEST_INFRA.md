# E2E Test Infra: Nuvio Dub Studio TTS & YouTube Dubbing Upgrade

## Test Philosophy
- Kiểm thử opaque-box hướng yêu cầu, độc lập với cấu trúc nội bộ của module.
- Phương pháp luận kết hợp: Phân vùng tương đương (Category-Partition), Phân tích giá trị biên (BVA), Kiểm thử tổ hợp cặp (Pairwise), và Kiểm thử khối lượng công việc thực tế (Workload Testing).
- Tiêu chuẩn chấp nhận cốt lõi:
  1. 100% các câu thoại khó (1-3 từ, có dấu ngoặc kép, hội thoại dồn dập) đạt tỷ lệ năng lượng dải cao mép câu `edge_rasp <= 1.0%`.
  2. Các câu thoại ngắn liên tiếp cách nhau dưới 100ms không bị đè lấn âm thanh và không bị trượt mốc thời gian gốc quá 300ms.
  3. Bản xuất xưởng mẫu trích đoạn phim thực tế (Percy Jackson S02E05) xuất thành công file .mkv chuẩn Dolby 5.1 (kênh thoại hạ -8dB, 5 kênh vòm nguyên vẹn).

## Feature Inventory & Test Coverage Matrix
| # | Feature | Yêu cầu gốc | Tier 1 (Cơ bản) | Tier 2 (Biên/Góc) | Tier 3 (Tương tác) |
|---|---------|-------------|:---------------:|:-----------------:|:------------------:|
| F1 | Phân đoạn & gom câu thoại ngắn | ORIGINAL_REQUEST §R1, §R3 | 5 test cases | 5 test cases | Có (Pairwise) |
| F2 | Triệt tiêu rè/méo mép câu (Anti-Rasp) | ORIGINAL_REQUEST §R2 | 5 test cases | 5 test cases | Có (Pairwise) |
| F3 | Chống va chạm Timeline (Anti-Collision) | ORIGINAL_REQUEST §R1, §R3 | 5 test cases | 5 test cases | Có (Pairwise) |
| F4 | Tuyển chọn & chuẩn hóa mô hình TTS | ORIGINAL_REQUEST §R2 | 5 test cases | 5 test cases | Có (Pairwise) |
| F5 | Bảo toàn True 5.1 Center Ducking | ORIGINAL_REQUEST §R3 | 5 test cases | 5 test cases | Có (Pairwise) |
| F6 | Đóng gói tức thì Instant Muxing | ORIGINAL_REQUEST §R3 | 5 test cases | 5 test cases | Có (Pairwise) |

## Test Architecture
- Bộ chạy kiểm thử: `uv run pytest tests/`
- Kiểm thử âm học chuyên sâu: `tests/test_e2e_tts_audio_quality.py`
  * Thuật toán đo lường `edge_rasp_pct` có tích hợp VAD và Spectral Flatness Measure (SFM).
  * Kiểm tra 20 câu thoại khó trích từ phim thực tế (câu 1-3 từ, câu cảm thán, câu hỏi dồn dập).
  * Kiểm tra phát hiện đè lấn timeline (timeline collision overlap detector).
- Kiểm thử trích đoạn phim thực tế:
  * Trích đoạn Percy Jackson S02E05.
  * Xuất xưởng file `.mkv` có 2 track âm thanh (Track 1: EAC3 5.1 48kHz thuyết minh tiếng Việt với Center Ducking -8dB, Track 2: Âm thanh gốc).

## Real-World Application Scenarios (Tier 4)
| # | Kịch bản | Tính năng kiểm chứng | Độ phức tạp |
|---|----------|---------------------|-------------|
| 1 | Cảnh chiến đấu thoại dồn dập (Percy Jackson S02E05) | F1, F2, F3, F5, F6 | Cao |
| 2 | Hội thoại ngắn 1-2 từ liên tục ("Được.", "Đi mau!") | F1, F2, F3 | Trung bình |
| 3 | Thoại có câu trích dẫn trong ngoặc kép | F2, F4 | Trung bình |
| 4 | Trộn âm True 5.1 Center Ducking trên nền nhạc phim bùng nổ | F5, F6 | Cao |

## Coverage Thresholds
- Tier 1: >= 5 test cases cho mỗi tính năng cốt lõi.
- Tier 2: >= 5 test cases cho các điều kiện biên (câu siêu ngắn 1 từ, khoảng cách gap = 0ms, gap = 50ms, overlap 200ms, v.v.).
- Tier 3: Kiểm thử tương tác giữa Gom phụ đề <-> Sinh TTS <-> Ghép Timeline.
- Tier 4: Kịch bản phim thực tế trích đoạn Percy Jackson S02E05.
