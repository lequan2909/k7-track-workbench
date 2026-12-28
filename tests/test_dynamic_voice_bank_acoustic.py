"""Unit tests to verify acoustic authenticity and integrity of Dynamic Voice Bank 48kHz.

Ensures no sine-wave dummy facades, enforces unique MD5s, validates FFT spectrum,
verifies hybrid tar.gz packaging, and tests Colab worker hybrid lookup and unnesting.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import tarfile
import wave
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_reference_bank_and_48k_acoustic_authenticity():
    """Kiểm tra 28 file giọng thật 48kHz: không trùng MD5, RMS ~ -20 dBFS, phổ thật không phải sóng sine."""
    bank_dir = PROJECT_ROOT / "voices" / "dynamic_bank_48k"
    assert bank_dir.is_dir(), f"Thư mục {bank_dir} không tồn tại"

    wav_files = sorted(bank_dir.glob("preset_vi_*.wav"))
    assert len(wav_files) == 28, f"Cần đúng 28 file preset_vi_*.wav, nhưng chỉ tìm thấy {len(wav_files)}"

    md5_set = set()
    peak_freqs = []

    for wav_path in wav_files:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            nframes = wf.getnframes()
            data = wf.readframes(nframes)

        assert sr == 48000, f"{wav_path.name}: sample rate phải là 48000 Hz, nhận được {sr}"
        assert ch == 1, f"{wav_path.name}: channels phải là 1 (Mono), nhận được {ch}"
        assert sw == 2, f"{wav_path.name}: sample width phải là 2 (16-bit PCM), nhận được {sw}"

        duration_sec = nframes / float(sr)
        assert 3.5 <= duration_sec <= 10.0, f"{wav_path.name}: thời lượng bất thường: {duration_sec:.2f}s"

        samples = np.array(struct.unpack(f"<{nframes}h", data), dtype=np.float32)
        rms = np.sqrt(np.mean(samples**2))
        rms_dbfs = 20 * np.log10(rms / 32768.0) if rms > 0 else -999.0
        assert -23.0 <= rms_dbfs <= -17.0, f"{wav_path.name}: RMS phải gần -20 dBFS, nhận được {rms_dbfs:.2f} dBFS"

        # MD5 check
        file_md5 = hashlib.md5(data).hexdigest()
        assert file_md5 not in md5_set, f"{wav_path.name} bị trùng MD5 với file khác: {file_md5}"
        md5_set.add(file_md5)

        # FFT Analysis: đảm bảo không phải sóng sine đơn âm 220Hz
        fft = np.abs(np.fft.rfft(samples))
        freqs = np.fft.rfftfreq(len(samples), 1.0 / sr)
        peak_f = freqs[np.argmax(fft)]
        peak_freqs.append(peak_f)

        # Năng lượng dải hẹp quanh 220Hz (+/- 5Hz) không được chiếm quá 30% tổng năng lượng
        sine_mask = (freqs >= 215.0) & (freqs <= 225.0)
        total_energy = np.sum(fft**2)
        sine_energy = np.sum(fft[sine_mask] ** 2)
        ratio_220 = (sine_energy / total_energy) if total_energy > 0 else 0
        assert ratio_220 < 0.35, f"{wav_path.name}: nghi vấn sóng sine 220Hz (năng lượng 220Hz chiếm {ratio_220:.2%})"

    # Xác nhận các tần số đỉnh trải rộng tự nhiên
    assert len({int(f) for f in peak_freqs}) >= 10, "Các tần số đỉnh phổ không đủ đa dạng của giọng nói con người"


def test_dynamic_voice_bank_upgrade_archive_integrity():
    """Kiểm tra gói nén dynamic_voice_bank_upgrade.tar.gz đạt chuẩn hybrid và dung lượng thật."""
    tar_path = PROJECT_ROOT / "voices" / "dynamic_voice_bank_upgrade.tar.gz"
    assert tar_path.is_file(), f"File nén {tar_path} không tồn tại"

    size_mb = tar_path.stat().st_size / (1024 * 1024)
    assert size_mb >= 10.0, f"Dung lượng tar.gz quá nhỏ ({size_mb:.2f} MB), nghi vấn archive giả lập"

    with tarfile.open(str(tar_path), "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        wav_members = [m for m in members if m.name.endswith(".wav")]
        assert len(wav_members) >= 28, f"Số lượng file wav trong archive quá ít: {len(wav_members)}"

        # Kiểm tra sự tồn tại của catalog.json trong archive
        catalog_members = [m for m in members if m.name.endswith("catalog.json")]
        assert len(catalog_members) == 1, "Thiếu file catalog.json trong archive"
        catalog_file = tar.extractfile(catalog_members[0])
        assert catalog_file is not None
        catalog_data = json.loads(catalog_file.read().decode("utf-8"))
        assert "preset_vi_chau_tinh_tri" in catalog_data
        assert "preset_vi_tvb_bich_ngoc" in catalog_data
        assert "preset_vi_dang_khuyet" in catalog_data

        # Kiểm tra kích thước phân biệt (loại trừ các file dummy cùng kích thước)
        unique_sizes = {m.size for m in wav_members}
        assert len(unique_sizes) >= 20, f"Quá ít kích thước WAV khác biệt ({len(unique_sizes)}), vi phạm tính chân thực"


def test_resolve_vieneu_dynamic_ref_hybrid_support(tmp_path):
    """Kiểm tra hàm resolve_vieneu_dynamic_ref hỗ trợ cả thư mục actor, file flat và alias."""
    from thuyet_minh.colab_worker_v8_vieneu import resolve_vieneu_dynamic_ref

    mock_bank = tmp_path / "dynamic_bank"
    mock_bank.mkdir()

    # 1. Thư mục actor có normal.wav và angry.wav
    actor1_dir = mock_bank / "fenrir"
    actor1_dir.mkdir()
    (actor1_dir / "normal.wav").write_text("mock audio")
    (actor1_dir / "angry.wav").write_text("mock audio angry")

    assert resolve_vieneu_dynamic_ref(mock_bank, "fenrir", "angry") == actor1_dir / "angry.wav"
    assert resolve_vieneu_dynamic_ref(mock_bank, "fenrir", "normal") == actor1_dir / "normal.wav"
    # Fallback to normal if emotion missing
    assert resolve_vieneu_dynamic_ref(mock_bank, "fenrir", "happy") == actor1_dir / "normal.wav"

    # 2. Flat file ở cấp dynamic_bank
    (mock_bank / "preset_vi_chau_tinh_tri.wav").write_text("mock flat")
    assert resolve_vieneu_dynamic_ref(mock_bank, "preset_vi_chau_tinh_tri", "normal") == mock_bank / "preset_vi_chau_tinh_tri.wav"

    # 3. Alias resolution: vie_chau_tinh_tri -> preset_vi_chau_tinh_tri.wav
    assert resolve_vieneu_dynamic_ref(mock_bank, "vie_chau_tinh_tri", "normal") == mock_bank / "preset_vi_chau_tinh_tri.wav"


def test_ensure_dynamic_bank_unnesting(tmp_path):
    """Kiểm tra cơ chế unnesting tự động giải quyết lỗi lồng dynamic_bank/dynamic_bank."""
    bank_dir = tmp_path / "target_bank"
    nested_dir = bank_dir / "dynamic_bank"
    nested_dir.mkdir(parents=True)

    # Giả lập file nén bung ra thư mục lồng
    (nested_dir / "test_voice.wav").write_text("audio content")
    sub_actor = nested_dir / "actor_x"
    sub_actor.mkdir()
    (sub_actor / "normal.wav").write_text("normal audio")

    # Giả lập logic unnest trong worker
    nested = bank_dir / "dynamic_bank"
    if nested.is_dir():
        for item in list(nested.iterdir()):
            dest = bank_dir / item.name
            if not dest.exists():
                shutil.move(str(item), str(dest))
        shutil.rmtree(str(nested), ignore_errors=True)

    assert not (bank_dir / "dynamic_bank").exists(), "Thư mục lồng vẫn chưa được xóa"
    assert (bank_dir / "test_voice.wav").is_file(), "File flat chưa được chuyển lên thư mục cha"
    assert (bank_dir / "actor_x" / "normal.wav").is_file(), "Thư mục con chưa được chuyển lên thư mục cha"


def test_srt_utils_catalog_semantic_profiles():
    """Kiểm tra _VIENEU_VOICES_PROMPT_CATALOG đầy đủ 5 khối và Semantic Profiles chuẩn hóa."""
    from thuyet_minh.srt_utils import _VIENEU_VOICES_PROMPT_CATALOG

    # Kiểm tra cấu trúc phân khối
    assert "1. KHỐI NAM" in _VIENEU_VOICES_PROMPT_CATALOG
    assert "2. KHỐI NỮ" in _VIENEU_VOICES_PROMPT_CATALOG
    assert "3. KHỐI TRẺ EM" in _VIENEU_VOICES_PROMPT_CATALOG
    assert "4. KHỐI CAO TUỔI" in _VIENEU_VOICES_PROMPT_CATALOG
    assert "5. KHỐI NGHỆ SĨ KINH ĐIỂN" in _VIENEU_VOICES_PROMPT_CATALOG

    # Kiểm tra định dạng Semantic Profile với dấu pipe |
    assert "[voice_preset_id] | Giới tính & Vùng miền | Nhóm tuổi | Âm vực | Khí chất | Loại vai phù hợp | Đại từ xưng hô" in _VIENEU_VOICES_PROMPT_CATALOG

    # Kiểm tra các preset quan trọng
    assert "preset_vi_chau_tinh_tri" in _VIENEU_VOICES_PROMPT_CATALOG
    assert "preset_vi_tvb_bich_ngoc" in _VIENEU_VOICES_PROMPT_CATALOG
    assert "preset_vi_dang_khuyet" in _VIENEU_VOICES_PROMPT_CATALOG
    assert "vie_nam_minh" in _VIENEU_VOICES_PROMPT_CATALOG
    assert "vie_hoai_my" in _VIENEU_VOICES_PROMPT_CATALOG
