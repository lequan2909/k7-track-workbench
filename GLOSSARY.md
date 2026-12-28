# Thuyet Minh

Hệ thống web quản lý trên máy tính cá nhân giúp tải phim, tạo giọng thuyết minh tiếng Việt bằng OmniVoice trên Google Colab, ghép vào kho phim cục bộ và phát lên ứng dụng Nuvio trên TV Samsung Tizen qua mạng LAN.

## Language

**Thuyet Minh**:
Tên chính thức của Stremio/Nuvio Addon cục bộ chạy trên máy trung gian, phục vụ danh sách phim đã lồng tiếng cho TV Samsung Tizen.
_Avoid_: Nuvio Dub, Vietnamese Dub Addon

**Kho phim**:
Thư mục lưu trữ cục bộ trên máy tính chứa các file video đã được ghép hoàn chỉnh track âm thanh thuyết minh tiếng Việt để phát qua mạng LAN.
_Avoid_: Cache tạm, Thư mục tải xuống

**Phiên Colab GPU**:
Một runtime Google Colab sử dụng GPU T4 được khởi tạo tự động qua `colab new --gpu T4` cho một tác vụ tạo giọng đọc và bị hủy ngay bằng `colab stop` khi hoàn thành.
_Avoid_: Server Colab chạy nền, Tunnel server

**Nguồn danh mục (Metadata Source)**:
Addon chuẩn Stremio (như `aiometadatafortheweebs`) cung cấp danh sách phim, tập phim và mã định danh (IMDb, TMDB, Kitsu, AniList).
_Avoid_: Kho phim nguồn

**Nguồn phụ đề (Subtitle Source)**:
Addon chuẩn Stremio (`submaker`) cung cấp các bản phụ đề `.srt`/`.vtt` hoặc phụ đề dịch AI theo mã định danh phim.
_Avoid_: Trang tải sub

**Nguồn phát (Stream Source)**:
Addon chuẩn Stremio (như `aiostreams` kết nối TorBox) trả về danh sách link tải/phát video gốc kèm tên file và dung lượng.
_Avoid_: Link Debrid, Link phim thô

**Track nền (Base Audio Track)**:
Một luồng âm thanh cụ thể trong file phim gốc (ví dụ `eng 5.1` hoặc `jpn 2.0`) được chọn qua `ffprobe` để giữ âm thanh ngoại cảnh và trộn cùng giọng thuyết minh.
_Avoid_: Audio gốc chung chung

**Chế độ trộn (Mix Mode)**:
Chiến lược hòa trộn giọng Việt lên Track nền, gồm trộn theo kênh (`5.1` hạ kênh thoại giữa `FC`, `2.0` dùng ducking) hoặc tách giọng bằng AI.
_Avoid_: Ghép tiếng

**Giọng mẫu (Reference Voice)**:
File âm thanh tiếng Việt ngắn (5–15 giây) lưu cục bộ trên máy dùng để upload lên phiên Colab và nhân bản giọng qua OmniVoice.
_Avoid_: Model giọng

**Kịch bản sạch (Clean Script)**:
Văn bản tiếng Việt đã được chuẩn hóa số thành chữ, chuyển từ viết tắt, phiên âm tên riêng tiếng Anh sang chữ thuần Việt viết thường và gắn thẻ cảm xúc cho mô hình F5-TTS phát âm chuẩn xác.
_Avoid_: Sub thô, Kịch bản gốc

**Phụ đề hiển thị (Display Subtitle)**:
File phụ đề tiếng Việt chuẩn chính tả, ngữ pháp và danh từ gốc được nhúng vào track phụ đề của video MKV để người xem đọc trên màn hình TV.
_Avoid_: Sub đọc

**Đạo diễn âm thanh AI (Gemini Voice Director)**:
Tiến trình sử dụng Gemini Custom API phân tích toàn bộ bối cảnh phim và hội thoại để tự động gán vai diễn, xác định giới tính và cấp phát thông số âm thanh (tốc độ, âm trầm, cảm xúc) cho từng nhân vật mà không hardcode.
_Avoid_: Phân vai cứng, Logic gán vai bằng tay

**Ngân hàng tham chiếu động (Dynamic Reference Bank)**:
Kho dữ liệu âm thanh mẫu cảm xúc (độ dài 5-7 giây) cho từng nhân vật, gồm 4 trạng thái cảm xúc (normal, angry, happy, sad) dùng để clone giọng trên mô hình VieNeu-TTS.
_Avoid_: Voice Bank tĩnh, Mẫu giọng đơn lẻ

**Khóa giọng nhân vật (Voice Identity Lock)**:
Cơ chế ràng buộc một nhân vật trong phim chỉ gắn cố định với một diễn viên lồng tiếng duy nhất, không thay đổi âm sắc khi nhân vật đổi trạng thái cảm xúc.
_Avoid_: Đổi giọng theo cảnh, Casting động từng câu

**Dàn diễn viên lồng tiếng (Voice Ensemble)**:
Bộ 20 nhân vật tiêu chuẩn (10 Nam, 10 Nữ) bao quát đầy đủ độ tuổi, tính cách, âm sắc của hai miền Bắc và Nam (không có âm miền Trung) phục vụ phân vai tự động.
_Avoid_: Danh sách preset cũ, Bảng giọng hardcode

