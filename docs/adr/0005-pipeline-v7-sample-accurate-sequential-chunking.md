# ADR 0005: Pipeline v7 - Sample-Accurate Sequential Chunking & Multi-Colab Pipeline

* **Trạng thái**: Đã chấp thuận (Accepted) & Đã triển khai
* **Ngày**: 2026-11-14
* **Tác giả**: Antigravity Pair Programming

## Ngữ cảnh & Vấn đề
Khi xử lý các bộ phim dài (từ 15 phút đến 2 tiếng, 139 - 1.500 câu thoại), một phiên Colab GPU đơn lẻ đối mặt với nguy cơ timeout, đứt kết nối mạng hoặc cạn kiệt tài nguyên. Ngoài ra, người dùng sử dụng tài khoản Colab Free bị giới hạn chỉ 1 GPU tại một thời điểm (không thể mở 2 phiên GPU song song cùng lúc).

Yêu cầu đặt ra:
1. Chia nhỏ kịch bản thành nhiều nửa/chunk để chạy an toàn trên Colab Free.
2. Tuyệt đối không được gây lệch âm thanh (Zero Audio Desync/Drift) khi ghép các mẩu lại tại Local.
3. Local chỉ làm các thao tác nhẹ, không tốn CPU (< 5%).

## Quyết định Kỹ thuật (Pipeline v7)
1. **Thuật toán Silence Gap Splitting (`find_best_silence_split`)**:
   - Tự động dò tìm khoảng lặng (Silence Gap >= 800ms) ở khu vực giữa phim (giữa 2 câu thoại).
   - Điểm cắt `split_ms` nằm chính xác ở giữa khoảng lặng, đảm bảo không bao giờ cắt ngang câu nói.
2. **Xuất xưởng định dạng trung gian Lossless FLAC 48kHz**:
   - Mỗi Colab Worker kết xuất file âm thanh `dubbed_chunk_X.flac` (lossless, sample-accurate, không có encoder delay như AAC).
3. **Điều phối tuần tự trên Colab Free (Sequential Chunking)**:
   - Chunk 1: Chạy Colab 1 (`_p1`) -> tải `dubbed_chunk_1.flac` -> `colab stop` dọn sạch VM.
   - Chunk 2: Mở Colab 2 (`_p2`) -> đọc tiếp Nửa 2 -> tải `dubbed_chunk_2.flac` -> `colab stop`.
   - Tránh 100% lỗi `429 Too Many Sessions` của Colab Free.
4. **Ghép nối Sample-Accurate tại Local (`stitch_audio_chunks`)**:
   - Sử dụng FFmpeg `concat` filter kết hợp các chunk FLAC theo mốc mẫu sóng âm (sample-accurate, sai số 0.0000s).
   - Sau đó mã hóa một lần duy nhất sang AAC 192k/384k và Instant Mux vào MKV trong 2 giây.

## Kết quả Thực nghiệm trên Tập 8 (Love, Death & Robots S03E08)
- 139 câu thoại (Thời lượng 15.08 phút).
- Tự động chia tách tại phút 07:52 (Nửa 1: 94 câu; Nửa 2: 45 câu).
- Khớp thời lượng hoàn hảo: File audio ghép đạt 904.704s so với 904.725s của video gốc (sai số 0.02s ở đuôi file, 0.000s trong toàn bộ nội dung).
- Tổng thời gian hoàn thành: 15.45 phút.
- Tài nguyên Colab sau khi xong: 0 phiên rò rỉ.
