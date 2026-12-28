"""Unit tests for VieNeu-TTS text normalization."""

from thuyet_minh.srt_utils import normalize_for_vieneu


def test_normalize_for_vieneu_preserves_valid_emotion_tags():
    raw = "[cười] Cậu nghĩ tôi sẽ tin lời cậu sao?"
    res = normalize_for_vieneu(raw)
    assert res == "[cười] Cậu nghĩ tôi sẽ tin lời cậu sao?"

    raw_sigh = "[thở dài] Tôi đã cố hết sức rồi..."
    res_sigh = normalize_for_vieneu(raw_sigh)
    assert res_sigh == "[thở dài] Tôi đã cố hết sức rồi..."

    raw_throat = "[hắng giọng] Xin mọi người chú ý lắng nghe."
    res_throat = normalize_for_vieneu(raw_throat)
    assert res_throat == "[hắng giọng] Xin mọi người chú ý lắng nghe."


def test_normalize_for_vieneu_converts_pause_tags_to_ellipsis():
    raw = "- Suỵt! [0.5] Đứng im, có tiếng bước chân..."
    res = normalize_for_vieneu(raw)
    assert res == "Suỵt! ... Đứng im, có tiếng bước chân..."

    raw_comma = "Đợi đã [1,5s] nghe kìa!"
    res_comma = normalize_for_vieneu(raw_comma)
    assert res_comma == "Đợi đã ... nghe kìa!"


def test_normalize_for_vieneu_strips_invalid_tags_and_sdh_noise():
    raw = "[tiếng chuông điện thoại reo] A lô? [cười] Tôi nghe đây."
    res = normalize_for_vieneu(raw)
    assert res == "A lô? [cười] Tôi nghe đây."

    raw_curly = "{Bình_thường} [tiếng súng nổ xa xa] Chạy đi! [0.5]"
    res_curly = normalize_for_vieneu(raw_curly)
    assert res_curly == "Chạy đi! ..."


def test_normalize_for_vieneu_verbalizes_numbers_while_converting_pause_tags():
    raw = "Nhiệt độ hiện tại là 3.5 độ C, vận tốc gió 15 km/h, dừng lại [0.5] kiểm tra 80% dung lượng."
    res = normalize_for_vieneu(raw)
    assert "[0.5]" not in res
    assert "..." in res
    assert "ba phẩy năm độ xê" in res
    assert "mười lăm ki lô mét trên giờ" in res
    assert "tám mươi phần trăm" in res


def test_normalize_for_vieneu_preserves_bilingual_english_names():
    raw = "David và Martha đang lái xe qua New York gặp Arthur."
    res = normalize_for_vieneu(raw)
    assert "David" in res
    assert "Martha" in res
    assert "New York" in res
    assert "Arthur" in res


def test_vieneu_voice_map_eliminates_central_voices():
    from thuyet_minh.colab_worker_v8_vieneu import (
        VIENEU_NATIVE_VOICES,
        VIENEU_VOICE_MAP,
    )

    # Quang Sơn và Ngọc Trân tuyệt đối không nằm trong danh sách native voices
    assert "Quang Sơn" not in VIENEU_NATIVE_VOICES
    assert "Ngọc Trân" not in VIENEU_NATIVE_VOICES

    # Fallback map phải tự động chuyển Quang Sơn -> Anh Khôi, Ngọc Trân -> Trúc Ly
    assert VIENEU_VOICE_MAP["quang sơn"] == "Anh Khôi"
    assert VIENEU_VOICE_MAP["quang son"] == "Anh Khôi"
    assert VIENEU_VOICE_MAP["ngọc trân"] == "Trúc Ly"
    assert VIENEU_VOICE_MAP["ngoc tran"] == "Trúc Ly"
    # Các giọng thật mới trong v3 Turbo không còn bị map sang giọng khác
    assert VIENEU_VOICE_MAP["adam"] == "Adam"
    assert VIENEU_VOICE_MAP["thiện minh"] == "Thiện Minh"
    assert VIENEU_VOICE_MAP["thanh bình"] == "Thanh Bình"


def test_vieneu_v3_turbo_north_south_voices_integrated_without_central(tmp_path):
    from fastapi.testclient import TestClient

    from thuyet_minh.app import create_app
    from thuyet_minh.colab_worker_v8_vieneu import (
        VIENEU_NATIVE_VOICES,
        VIENEU_VOICE_MAP,
    )
    from thuyet_minh.series_cast import v8_voice_catalog
    from thuyet_minh.srt_utils import VIENEU_CATALOG_IDS, omnivoice_voice_gender

    expected_male = {
        "Adam bựa", "Thiện Minh", "Hải Đăng", "Thiền Tâm Đức", "Minh Đức",
        "Phạm Tuyên", "Thái Sơn", "Xuân Vĩnh", "Thanh Bình", "Minh Triết",
        "Đức Trí", "Adam", "Quốc Tuấn",
    }
    expected_female = {
        "Trúc Ly", "Mai Anh", "Thùy Dung", "Ngọc Huyền", "Ngọc Linh",
        "Đoan Trang", "Thục Đoan", "Mỹ Duyên", "Quỳnh Anh", "Kim Thanh",
    }
    excluded_central = {"Quang Sơn", "Ngọc Trân"}

    assert expected_male <= VIENEU_NATIVE_VOICES
    assert expected_female <= VIENEU_NATIVE_VOICES
    assert not (excluded_central & VIENEU_NATIVE_VOICES)

    catalog = v8_voice_catalog()
    male_ids = [v["id"] for v in catalog["male"]]
    female_ids = [v["id"] for v in catalog["female"]]
    assert len(male_ids) == len(set(male_ids))
    assert len(female_ids) == len(set(female_ids))
    assert expected_male <= set(male_ids)
    assert expected_female <= set(female_ids)
    assert not (excluded_central & (set(male_ids) | set(female_ids)))
    assert not (excluded_central & set(VIENEU_CATALOG_IDS))

    for v in expected_male:
        assert omnivoice_voice_gender(v) == "male"
        assert VIENEU_VOICE_MAP[v.lower()] == v
    for v in expected_female:
        assert omnivoice_voice_gender(v) == "female"
        assert VIENEU_VOICE_MAP[v.lower()] == v

    client = TestClient(create_app(root_dir=tmp_path))
    api_voices = client.get("/api/voices").json()["voices"]
    api_ids_names = {v["id"] for v in api_voices} | {v["name"] for v in api_voices}
    assert not (excluded_central & api_ids_names)


def test_app_serves_dist_and_legacy_routes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import thuyet_minh.app as app_mod

    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html>OLD_INDEX</html>", encoding="utf-8")
    (static_dir / "index_legacy.html").write_text("<html>LEGACY_INDEX</html>", encoding="utf-8")
    dist_dir = static_dir / "dist"
    dist_assets = dist_dir / "assets"

    monkeypatch.setattr(app_mod, "STATIC_DIR", static_dir)
    monkeypatch.setattr(app_mod, "STATIC_INDEX", static_dir / "index.html")
    monkeypatch.setattr(app_mod, "STATIC_LEGACY_INDEX", static_dir / "index_legacy.html")
    monkeypatch.setattr(app_mod, "STATIC_DIST_DIR", dist_dir)
    monkeypatch.setattr(app_mod, "STATIC_DIST_INDEX", dist_dir / "index.html")
    monkeypatch.setattr(app_mod, "STATIC_DIST_ASSETS", dist_assets)

    # 1. Trước khi có static/dist: / fallback về index.html, /legacy trả index_legacy.html, /assets trả 404
    client = TestClient(app_mod.create_app(root_dir=tmp_path / "data1"))
    assert "OLD_INDEX" in client.get("/").text
    assert "LEGACY_INDEX" in client.get("/legacy").text
    assert client.get("/assets/missing.js").status_code == 404

    # 2. Khi có static/dist/index.html & static/dist/assets: / trả bản Vite, /legacy vẫn trả bản cũ, /assets phục vụ file
    dist_assets.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html>NEW_VITE_DIST</html>", encoding="utf-8")
    (dist_assets / "main.js").write_text("console.log('ok');", encoding="utf-8")

    # Kiểm tra cả route động trên app đã khởi tạo trước khi build
    assert "NEW_VITE_DIST" in client.get("/").text
    assert "console.log('ok');" in client.get("/assets/main.js").text

    # Kiểm tra cả khi tạo app sau khi thư mục dist/assets đã tồn tại (mount StaticFiles)
    client2 = TestClient(app_mod.create_app(root_dir=tmp_path / "data2"))
    assert "NEW_VITE_DIST" in client2.get("/").text
    assert "LEGACY_INDEX" in client2.get("/legacy").text
    assert "console.log('ok');" in client2.get("/assets/main.js").text

