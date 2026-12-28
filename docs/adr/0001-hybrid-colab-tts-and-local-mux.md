# Colab chỉ tạo track thuyết minh, máy local tải đa luồng và ghép MKV

Mặc định (`auto`), hệ thống luôn chạy Colab T4 ở chế độ `audio_only`: Colab chỉ sinh track âm thanh thuyết minh (~100–200MB), máy local kéo file audio qua `colab download` (~4 MB/s) và gọi `colab stop` ngay lập tức; song song đó máy local tải trực tiếp video gốc từ TorBox bằng 8 kết nối HTTP Range (~7.6 MB/s) và ghép `ffmpeg -c:v copy` thành file `.mkv` vào Kho phim. Chế độ `colab_full` chỉ giữ làm tùy chọn ép thủ công.

Lý do: Thử nghiệm thực tế cho thấy Cloudflare Quick Tunnel (`trycloudflare.com`) bóp băng thông tải file 5.86 GB từ Colab xuống ~54 KB/s (mất ~30 giờ), trong khi tách việc giúp giữ thời gian thuê GPU ở mức tối thiểu và tải video từ TorBox nhanh hơn ~140 lần.

