# Trộn âm thanh giữ ngoại cảnh theo cấu trúc kênh làm mặc định

Hệ thống dùng `ffprobe` quét các luồng âm thanh của file phim (loại bỏ `Commentary`, ưu tiên track gốc nhiều kênh nhất và cho phép đổi trên Web UI), mặc định hạ kênh thoại giữa (`FC`) với nguồn 5.1/7.1 hoặc dùng `sidechaincompress` ducking với nguồn Stereo 2.0, và chỉ chạy tách giọng bằng AI trên Colab khi người dùng bật tùy chọn nâng cao.

Lý do: Hầu hết phim từ TorBox có sẵn audio 5.1 tách sẵn lời thoại ở kênh `FC`, nên xử lý trực tiếp bằng `ffmpeg` giữ được hiệu ứng súng/gió/nhạc nền mà không tốn thêm 3–6 phút GPU Colab và tải thêm model tách vocal khi chưa có Google Drive cache.
