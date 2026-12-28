# ADR 0006: Pipeline v8 VieNeu-TTS 48kHz & Emotion Cues

## Status
Accepted (Branch: `feat/vieneu-tts`)

## Context
1. **Hạn chế của F5-TTS**:
   - Sử dụng Character-Level Tokenizer, `vocab.txt` chỉ gồm chữ cái và dấu câu cơ bản. Không hỗ trợ thẻ cảm xúc dạng text (nếu đưa `{Thì_thầm}` hay `{Giận_dữ}` vào text, F5-TTS sẽ đọc thành tiếng).
   - Tần số lấy mẫu giới hạn ở 24,000 Hz (âm thanh nén dải trung, dải cao bị đục hoặc có tiếng rè nhẹ của diffusion vocoder).
   - Khi gặp từ mượn tiếng Anh / tên riêng (như "Martha", "David", "OK"), nếu không phiên âm thô thì dễ bị phát âm ngọng.
   - Dễ bị lỗi nuốt từ ở câu ngắn (1-2 từ) do tính khung mel theo độ dài ký tự tuyến tính.
2. **Khảo sát VieNeu-TTS v3 Turbo**:
   - Mô hình Causal Language Model chuyên dụng cho tiếng Việt - Anh, huấn luyện trên ~10,000 giờ dữ liệu song ngữ chất lượng cao.
   - Codec âm thanh: **MOSS-Audio-Tokenizer-Nano** chuẩn phòng thu **48 kHz** (High-Fidelity).
   - Hỗ trợ thẻ cảm xúc phi ngôn ngữ thực sự: `[cười]`, `[thở dài]`, `[hắng giọng]` và thẻ ngắt nghỉ chính xác `[0.3]`, `[0.5]`, `[1]`. Mô hình coi đây là token điều khiển, tuyệt đối không đọc thành tiếng.
   - Tích hợp bộ phát âm ngữ âm `sea-g2p` song ngữ Anh - Việt, tự động đọc chuẩn tên riêng tiếng Anh xen giữa câu tiếng Việt mà không cần phiên âm gượng ép.

## Decision
1. **Tạo worker độc lập `colab_worker_v8_vieneu.py`**:
   - Tự động nạp gói `vieneu` trên Colab T4 qua PyTorch CUDA.
   - Tần số lấy mẫu 48 kHz chuẩn phòng thu cho toàn bộ timeline và mixing.
   - Cơ chế nạp voice kép: Dùng built-in voice presets (Hải Đăng, Mai Anh, Minh Quân, v.v.) hoặc nạp Instant Voice Cloning từ 25 Voice Presets của Voice Bank.
2. **Quy tắc gắn thẻ "Strict Evidence" cho Gemini Voice Director**:
   - Mặc định: KHÔNG gắn thẻ nếu lời thoại bình thường, để ngữ điệu tự nhiên của VieNeu-TTS diễn xuất.
   - CHỈ chèn thẻ khi có căn cứ rõ ràng từ phụ đề khiếm thính SDH ([chuckles], [sighs], [clears throat]) hoặc ngữ cảnh châm chọc / bất lực.
   - Đối thoại kép: Chèn `[0.5]` giữa hai lượt thoại để tạo khoảng ngắt nhịp chính xác.
   - Giữ nguyên 100% dấu câu tự nhiên (. , ! ? ...).
3. **Bộ chuẩn hoá chuyên biệt `normalize_for_vieneu`**:
   - Bảo vệ các thẻ hợp lệ `[cười]`, `[thở dài]`, `[hắng giọng]`, `[0.5]`.
   - Lọc bỏ mọi chú thích âm thanh SDH rác (như `[tiếng súng]`, `[tiếng xe]`).
   - Chuyển số và đơn vị thành chữ tiếng Việt (`15 km` -> `mười lăm ki lô mét`).
   - Giữ nguyên tên riêng tiếng Anh viết hoa/thường cho G2P song ngữ.
4. **Cơ chế Dual-Engine trên GUI và API**:
   - Mặc định đề xuất: `worker_version="v8_vieneu"`.
   - Vẫn duy trì tùy chọn `worker_version="v7"` (F5-TTS ViVoice) để đảm bảo tính ổn định tuyệt đối và khả năng rollback bất kỳ lúc nào.

## Consequences
- Chất lượng âm thanh thuyết minh nâng cấp lên 48 kHz vượt bậc.
- Ngữ điệu câu thoại tiếng Việt có hồn, không còn hiện tượng nuốt từ ở câu ngắn.
- Tính ổn định được bảo toàn 100% nhờ tách biệt worker v7 và v8.
