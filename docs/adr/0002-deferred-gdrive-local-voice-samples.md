# Tạm hoãn mount Google Drive để tự động hóa hoàn toàn vòng đời Colab

Trong phiên bản đầu, hệ thống không mount Google Drive trên Colab mà lưu thư viện giọng mẫu tiếng Việt trên máy local và tự động upload (<1MB) vào mỗi phiên `colab new --gpu T4` mới, sau đó tự động `colab stop` khi hoàn tất tác vụ.

Lý do: Lệnh `colab drivemount` yêu cầu xác nhận tương tác trực tiếp qua `/dev/tty` nên chặn khả năng vận hành tự động hoàn toàn từ Web UI. Có thể bổ sung tùy chọn mount Drive ở giai đoạn sau khi chấp nhận thao tác xác nhận đầu phiên.
