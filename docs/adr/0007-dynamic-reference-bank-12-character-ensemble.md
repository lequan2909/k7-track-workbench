# ADR 0007: Dynamic Reference Bank và Dàn Diễn Viên 12 Nhân Vật Đa Cảm Xúc

## Trạng thái
Accepted

## Bối cảnh
Trước đây, việc lồng tiếng phim dựa trên các mẫu giọng đơn lẻ không có biểu cảm hoặc phải dựa vào các tag nội dòng hạn chế của mô hình TTS. Khi thử nghiệm lấy audio từ các bộ dữ liệu bên ngoài, rủi ro lớn nhất là âm sắc của nhân vật bị biến đổi giữa các câu thoại khi đổi cảm xúc (vi phạm nguyên tắc Voice Identity Lock). Đồng thời, mô hình VieNeu-TTS yêu cầu mẫu âm thanh tham chiếu đạt độ dài lý tưởng từ 5.0 đến 7.0 giây để học chuẩn xác cao độ f0 và âm sắc mà không gây sinh tạp âm.

## Quyết định
1. **Dàn Diễn Viên 12 Nhân Vật (Voice Ensemble):** Chốt danh sách 12 người nói độc lập từ Hugging Face Bucket `<hf-voice-bucket>` (gồm 6 Nam: `fenrir`, `enceladus`, `charon`, `orus`, `umbriel`, `algieba` và 6 Nữ: `ly`, `kore`, `callirrhoe`, `leda`, `aoede`, `autonoe`).
2. **Chuẩn Hóa 4 Mẫu Cảm Xúc (5.0s - 7.0s):** Mỗi nhân vật sở hữu 4 file mẫu biểu cảm chuẩn (`normal`, `angry`, `happy`, `sad`). Mọi file đều được kiểm soát độ dài trong khoảng 5.0s đến 7.0s.
3. **Phân Phối Siêu Tốc Qua Cloudflare R2:** Đóng gói toàn bộ 48 file mẫu (`12 nhân vật x 4 cảm xúc`) thành file `dynamic_voice_bank_12.tar.gz`, tải lên Cloudflare R2 để phiên Colab GPU nạp sẵn một lần duy nhất vào `/content/dynamic_bank/` khi worker khởi chạy.
4. **Tích Hợp Tùy Chọn Trên Giao Diện Web:** Bổ sung tùy chọn `v8_dynamic` ("VieNeu-TTS Dynamic Reference Bank 48kHz (12 Diễn viên, 4 Cảm xúc đa dạng)") vào menu chọn mô hình trên Web UI mà không ảnh hưởng tới các phiên bản worker cũ.
5. **Cơ Chế Khóa Giọng (Voice Identity Lock):** Gemini Story Director tự động casting nhân vật trong phim vào 1 trong 12 diễn viên và giữ cố định diễn viên đó trong suốt tập phim, chỉ thay đổi file cảm xúc tương ứng của chính diễn viên đó.

## Hệ quả
- Loại bỏ hoàn toàn hiện tượng lệch giọng nhân vật giữa các phân cảnh giận dữ, buồn bã hay vui vẻ.
- Tốc độ sinh âm thanh trên Colab đạt mức tối đa do toàn bộ kho tham chiếu đã được giải nén sẵn trong RAM/NVMe của máy chủ GPU.
- Người dùng có thể dễ dàng chuyển đổi qua lại giữa chế độ VieNeu tiêu chuẩn và chế độ Dynamic Reference ngay trên giao diện Web.
