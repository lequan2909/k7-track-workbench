# OmniVoice Bank - Vietnamese Reference Audio Library

Thư mục chứa các file WAV tham chiếu (reference audio) cho OmniVoice v9 zero-shot voice cloning.

## Cấu Trúc

```
omnivoice_bank/
├── <speaker_id>/           # ID khớp với voice_preset_id từ Gemini Director
│   ├── normal.wav          # Giọng bình thường (REQUIRED - fallback mặc định)
│   ├── anger.wav           # Giọng tức giận / căng thẳng
│   ├── sad.wav             # Giọng buồn / thất vọng
│   ├── joy.wav             # Giọng vui / hào hứng
│   ├── whisper.wav         # Giọng thì thào (delivery: whisper)
│   └── shouting.wav        # Giọng la hét (delivery: shouting)
└── ...
```

## Yêu Cầu File WAV

| Thông số | Yêu cầu |
|---|---|
| Sample rate | **24kHz** (OmniVoice native - KHÔNG cần 48kHz) |
| Channels | Mono hoặc Stereo (tự động convert sang mono) |
| Duration | **3-10 giây** khuyến nghị (OmniVoice chỉ cảnh báo khi > 20s; có kèm `.txt` thì không cắt clip, không có `.txt` thì cắt ở 20s) |
| Format | WAV PCM 16-bit |
| Nội dung | Câu thoại tiếng Việt rõ ràng, không có nhạc nền, ít echo |

## Danh Sách Speaker ID Mặc Định

| Thư mục | Mô tả | Giới tính |
|---|---|---|
| `nam_bac_chinh` | Nam miền Bắc, trung tuổi, trầm ấm | Nam |
| `nam_bac_tre` | Nam miền Bắc, trẻ trung, năng động | Nam |
| `nam_nam_chinh` | Nam miền Nam, ấm áp, tự nhiên | Nam |
| `nu_bac_chinh` | Nữ miền Bắc, trong sáng, chuyên nghiệp | Nữ |
| `nu_bac_tre` | Nữ miền Bắc, trẻ trung, dịu dàng | Nữ |
| `nu_nam_chinh` | Nữ miền Nam, ấm áp, gần gũi | Nữ |
| `tre_em_trai` | Trẻ em trai, trong sáng, hồn nhiên | Nam |
| `tre_em_gai` | Trẻ em gái, trong trẻo, dễ thương | Nữ |
| `nguoi_cao_tuoi_nam` | Người cao tuổi nam, khàn, từng trải | Nam |
| `nguoi_cao_tuoi_nu` | Người cao tuổi nữ, nhẹ nhàng, trầm lắng | Nữ |
| `phan_dien_nam` | Nam phản diện, lạnh lùng, uy hiếp | Nam |
| `thuyet_minh_phim` | Thuyết minh phim, trung tính, rõ ràng | Nam |

## Thêm Giọng Nhân Vật Tùy Chỉnh

Để thêm giọng riêng cho nhân vật cụ thể (ví dụ nhân vật "Hải Đăng" trong phim):

```bash
mkdir -p omnivoice_bank/hải_đăng
# Đặt file WAV 24kHz 5-10 giây:
cp reference_recording.wav omnivoice_bank/hải_đăng/normal.wav
cp angry_recording.wav omnivoice_bank/hải_đăng/anger.wav
```

Sau đó trong Character Bible, gán `voice_preset_id: "hải_đăng"` cho nhân vật đó.

## Fallback Priority

Khi không tìm thấy file WAV phù hợp, hệ thống fallback theo thứ tự:

```
1. <speaker_id>/<delivery_mapped>.wav   (vd: whisper.wav cho delivery=whisper)
2. <speaker_id>/<emotion_mapped>.wav    (vd: anger.wav cho emotion=anger)
3. <speaker_id>/normal.wav              (safe fallback)
4. <gender_default>/<emotion>.wav       (nam_bac_chinh hoặc nu_bac_chinh)
5. OmniVoice Voice Design               (text description, không cần WAV)
```

## Đóng Gói Lên R2 (Cloudflare)

```bash
# Đóng gói toàn bộ bank
tar -czf omnivoice_bank.tar.gz omnivoice_bank/

# Upload lên R2 và cập nhật config
# r2_omnivoice_bank_url: "https://r2.yourdomain.com/omnivoice_bank.tar.gz"
```
