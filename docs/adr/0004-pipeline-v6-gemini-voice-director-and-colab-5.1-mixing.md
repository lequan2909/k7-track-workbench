# Kiến trúc Pipeline v6: Gemini Voice Director đa cảm xúc và Colab hòa âm 5.1

Quy trình tự động hóa Pipeline v6 phân định rõ ràng 3 giai đoạn:
1. **Tiền xử lý kịch bản với Bộ ba phụ đề (Local)**: Máy local thu nạp bộ 3 phụ đề (SDH khiếm thính, Tiếng Anh chuẩn, Tiếng Việt), gửi qua Gemini Custom API (`gemini-3.8-flash-high`) để làm Đạo diễn âm thanh (AI Voice Director). Gemini xuất ra bảng phân vai nhân vật kèm 2 trường dữ liệu tách biệt: `display_text` (sub chuẩn tiếng Việt hiển thị trên TV) và `speak_text` (kịch bản sạch viết thường 100%, số thành chữ, phiên âm tên riêng tiếng Anh thuần Việt cho F5-TTS) cùng thẻ cảm xúc động `style` cho từng câu thoại.
2. **Xử lý toàn bộ âm thanh trên Colab GPU**: Phiên Colab T4 nạp F5-TTS ViVoice từ Cloudflare R2 cache, sinh giọng đọc theo kịch bản sạch và thẻ cảm xúc, sau đó trực tiếp thực hiện chu trình hòa âm FFmpeg 5.1 Center Ducking (-8 dB), nối đuôi `apad` và chuẩn hóa EBU R128 (-16 LUFS) ngay trên Colab. Kết quả xuất xưởng từ Colab là file âm thanh 5.1 hoàn chỉnh `dubbed_5.1.m4a` (~30–50 MB).
3. **Chuyển giao và ghép luồng siêu tốc tại máy trạm (Local 0% CPU)**: Máy local kéo file âm thanh 50 MB từ Colab về trong 2–3 giây, gọi lệnh `colab stop` tắt ngay máy ảo GPU. Sau đó, máy local chỉ chạy lệnh ghép luồng nhị phân `-c copy` trong 2 giây để xuất xưởng file `.mkv` vào Kho phim mà không tốn tải CPU.

Lý do:
- Loại bỏ hoàn toàn việc gán vai cứng nhắc trong mã nguồn Python; trao toàn quyền đạo diễn cảm xúc và phân vai cho Gemini dựa trên kịch bản thực tế của từng bộ phim.
- Giải quyết triệt để vấn đề F5-TTS đọc ngọng hoặc nuốt chữ khi gặp số, từ viết tắt và tên tiếng Anh nguyên bản bằng kịch bản sạch phiên âm thuần Việt.
- Giải phóng 100% gánh nặng tính toán CPU cho máy local bằng cách chuyển toàn bộ bộ lọc hòa âm nặng sang Colab, đồng thời bảo vệ đường truyền mạng và giảm thời gian thuê GPU xuống mức tối thiểu (chỉ chuyển file audio 50 MB thay vì video nhiều GB).
