"""Local JSON configuration, voice registry, and Kho phim library persistence."""

from __future__ import annotations

import json
import socket
from pathlib import Path

from thuyet_minh.models import AppConfig, LibraryItem, VoiceProfile

DEFAULT_VOICE_PRESETS: tuple[VoiceProfile, ...] = (
    VoiceProfile(
        id="preset_vi_female",
        name="Nữ trưởng thành 1 (Rõ ràng - Mặc định)",
        mode="design",
        instruct="female, young adult, moderate pitch",
    ),
    VoiceProfile(
        id="preset_vi_female_low",
        name="Nữ trưởng thành 2 (Trầm ấm)",
        mode="design",
        instruct="female, young adult, low pitch",
    ),
    VoiceProfile(
        id="preset_vi_female_high",
        name="Nữ trưởng thành 3 (Thanh sáng)",
        mode="design",
        instruct="female, young adult, high pitch",
    ),
    VoiceProfile(
        id="preset_vi_female_vhigh",
        name="Nữ trưởng thành 4 (Cao trong)",
        mode="design",
        instruct="female, young adult, very high pitch",
    ),
    VoiceProfile(
        id="preset_vi_female_teen",
        name="Nữ thiếu nữ (Hồn nhiên)",
        mode="design",
        instruct="female, teenager, high pitch",
    ),
    VoiceProfile(
        id="preset_vi_female_teen_mod",
        name="Nữ trẻ (Dễ thương)",
        mode="design",
        instruct="female, teenager, moderate pitch",
    ),
    VoiceProfile(
        id="preset_vi_female_middle",
        name="Nữ trung niên 1 (Đằm thắm)",
        mode="design",
        instruct="female, middle-aged, low pitch",
    ),
    VoiceProfile(
        id="preset_vi_female_middle_mod",
        name="Nữ trung niên 2 (Chững chạc)",
        mode="design",
        instruct="female, middle-aged, moderate pitch",
    ),
    VoiceProfile(
        id="preset_vi_female_elder",
        name="Bà lão 1 (Hiền hậu, trầm nhẹ)",
        mode="design",
        instruct="female, elderly, low pitch",
    ),
    VoiceProfile(
        id="preset_vi_female_elder_vlow",
        name="Bà lão 2 (Trầm khàn)",
        mode="design",
        instruct="female, elderly, very low pitch",
    ),
    VoiceProfile(
        id="preset_vi_female_whisper",
        name="Nữ thì thầm (Huyền bí, hồi hộp)",
        mode="design",
        instruct="female, young adult, whisper",
    ),
    VoiceProfile(
        id="preset_vi_child",
        name="Bé / Thiếu nhi (Giọng sáng)",
        mode="design",
        instruct="child, high pitch",
    ),
    VoiceProfile(
        id="preset_vi_child_girl",
        name="Bé gái (Lanh lợi, hoạt bát)",
        mode="design",
        instruct="female, child, high pitch",
    ),
    VoiceProfile(
        id="preset_vi_child_boy",
        name="Bé trai (Tinh nghịch)",
        mode="design",
        instruct="male, child, high pitch",
    ),
    VoiceProfile(
        id="preset_vi_male",
        name="Nam trưởng thành 1 (Chuẩn rõ)",
        mode="design",
        instruct="male, young adult, moderate pitch",
    ),
    VoiceProfile(
        id="preset_vi_male_low",
        name="Nam trưởng thành 2 (Trầm ấm)",
        mode="design",
        instruct="male, young adult, low pitch",
    ),
    VoiceProfile(
        id="preset_vi_male_vlow",
        name="Nam trưởng thành 3 (Rất trầm - Hào hùng)",
        mode="design",
        instruct="male, young adult, very low pitch",
    ),
    VoiceProfile(
        id="preset_vi_male_high",
        name="Nam thanh niên (Hoạt bát, thanh)",
        mode="design",
        instruct="male, young adult, high pitch",
    ),
    VoiceProfile(
        id="preset_vi_male_teen",
        name="Nam thiếu niên 1 (Năng động)",
        mode="design",
        instruct="male, teenager, moderate pitch",
    ),
    VoiceProfile(
        id="preset_vi_male_teen_high",
        name="Nam thiếu niên 2 (Trẻ trung)",
        mode="design",
        instruct="male, teenager, high pitch",
    ),
    VoiceProfile(
        id="preset_vi_male_middle",
        name="Nam trung niên 1 (Chững chạc)",
        mode="design",
        instruct="male, middle-aged, low pitch",
    ),
    VoiceProfile(
        id="preset_vi_male_middle_mod",
        name="Nam trung niên 2 (Đĩnh đạc, rõ)",
        mode="design",
        instruct="male, middle-aged, moderate pitch",
    ),
    VoiceProfile(
        id="preset_vi_male_middle_vlow",
        name="Nam quyền lực / Phản diện",
        mode="design",
        instruct="male, middle-aged, very low pitch",
    ),
    VoiceProfile(
        id="preset_vi_male_elder",
        name="Ông lão 1 (Trầm sâu, từng trải)",
        mode="design",
        instruct="male, elderly, very low pitch",
    ),
    VoiceProfile(
        id="preset_vi_male_whisper",
        name="Nam thì thầm (Bí ẩn, kịch tính)",
        mode="design",
        instruct="male, young adult, whisper",
    ),
)


def detect_lan_ip() -> str:
    """Detect the primary LAN IPv4 address without sending network traffic."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


class LocalStore:
    """Thread-safe JSON storage for config, Kho phim library, and local voice profiles."""

    def __init__(self, root_dir: Path | None = None):
        self.root_dir = (root_dir or Path.cwd()).resolve()
        self.config_path = self.root_dir / "config.json"
        self.config = self._load_config()
        self.ensure_dirs()

    def _default_config(self) -> AppConfig:
        return AppConfig(
            library_dir=str(self.root_dir / "library"),
            voices_dir=str(self.root_dir / "voices"),
            tmp_dir=str(self.root_dir / "tmp"),
        )

    def _load_config(self) -> AppConfig:
        if self.config_path.exists():
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            if data.get("gemini_model") in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
                data["gemini_model"] = "gemini-3-flash-preview"
            return AppConfig.model_validate(data)
        return self._default_config()

    def save_config(self, cfg: AppConfig) -> AppConfig:
        self.config = cfg
        self.ensure_dirs()
        self.config_path.write_text(
            cfg.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return cfg

    def ensure_dirs(self) -> None:
        Path(self.config.library_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.voices_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.tmp_dir).mkdir(parents=True, exist_ok=True)

    @property
    def library_index_path(self) -> Path:
        return Path(self.config.library_dir) / "index.json"

    @property
    def voices_index_path(self) -> Path:
        return Path(self.config.voices_dir) / "voices.json"

    def list_library(self) -> list[LibraryItem]:
        if not self.library_index_path.exists():
            return []
        raw = json.loads(self.library_index_path.read_text(encoding="utf-8"))
        items = [LibraryItem.model_validate(item) for item in raw]
        # Filter out entries whose video file was removed externally.
        valid = [it for it in items if Path(it.file_path).is_file()]
        if len(valid) != len(items):
            self._write_library(valid)
        return valid

    def _write_library(self, items: list[LibraryItem]) -> None:
        self.ensure_dirs()
        self.library_index_path.write_text(
            json.dumps([it.model_dump() for it in items], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def add_library_item(self, item: LibraryItem) -> LibraryItem:
        items = [it for it in self.list_library() if it.id != item.id]
        items.insert(0, item)
        self._write_library(items)
        return item

    def get_library_item(self, item_id: str) -> LibraryItem | None:
        for item in self.list_library():
            if item.id == item_id:
                return item
        return None

    def find_library_by_stremio_id(self, stremio_id: str) -> list[LibraryItem]:
        """Match exact stremio_id, alt_ids, or series episode suffix on imdb_id."""
        clean_id = stremio_id.removeprefix("thuyetminh:")
        parts = clean_id.split(":")
        ep_suffix = f":{parts[-2]}:{parts[-1]}" if len(parts) >= 3 else ""
        matches: list[LibraryItem] = []
        for item in self.list_library():
            if item.stremio_id == clean_id or clean_id in item.alt_ids:
                matches.append(item)
                continue
            if item.imdb_id and (
                (
                    ep_suffix
                    and clean_id == f"{item.imdb_id}{ep_suffix}"
                    and item.stremio_id.endswith(ep_suffix)
                )
                or (
                    not ep_suffix
                    and item.imdb_id == clean_id
                    and ":" not in item.stremio_id
                )
            ):
                matches.append(item)
        return matches

    def delete_library_item(self, item_id: str) -> bool:
        items = self.list_library()
        target = next((it for it in items if it.id == item_id), None)
        if not target:
            return False
        path = Path(target.file_path)
        if path.is_file():
            path.unlink()
        if target.dub_audio_path:
            dub_path = Path(target.dub_audio_path)
            if dub_path.is_file():
                dub_path.unlink()
        self._write_library([it for it in items if it.id != item_id])
        return True

    def list_voices(self) -> list[VoiceProfile]:
        if not self.voices_index_path.exists():
            defaults = [p.model_copy() for p in DEFAULT_VOICE_PRESETS]
            self._write_voices(defaults)
            return defaults
        raw = json.loads(self.voices_index_path.read_text(encoding="utf-8"))
        voices = [VoiceProfile.model_validate(v) for v in raw]
        # Auto-expand legacy installs so existing users get all 25 character voices.
        if len(voices) < len(DEFAULT_VOICE_PRESETS) and not ({v.id for v in voices} - {p.id for p in DEFAULT_VOICE_PRESETS}):
            return self.seed_default_voices(existing=voices)
        return voices

    def seed_default_voices(self, existing: list[VoiceProfile] | None = None) -> list[VoiceProfile]:
        """Append any missing built-in voice presets while preserving user voices."""
        if existing is None:
            if self.voices_index_path.exists():
                raw = json.loads(self.voices_index_path.read_text(encoding="utf-8"))
                voices = [VoiceProfile.model_validate(v) for v in raw]
            else:
                voices = []
        else:
            voices = list(existing)

        known_ids = {v.id for v in voices}
        added = False
        for preset in DEFAULT_VOICE_PRESETS:
            if preset.id not in known_ids:
                voices.append(preset.model_copy())
                known_ids.add(preset.id)
                added = True
        if added or not self.voices_index_path.exists():
            self._write_voices(voices)
        return voices

    def _write_voices(self, voices: list[VoiceProfile]) -> None:
        self.ensure_dirs()
        self.voices_index_path.write_text(
            json.dumps([v.model_dump() for v in voices], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def save_voice(self, voice: VoiceProfile) -> VoiceProfile:
        voices = [v for v in self.list_voices() if v.id != voice.id]
        voices.append(voice)
        self._write_voices(voices)
        return voice

    def get_voice(self, voice_id: str) -> VoiceProfile | None:
        return next((v for v in self.list_voices() if v.id == voice_id), None)

    def delete_voice(self, voice_id: str) -> bool:
        voices = self.list_voices()
        target = next((v for v in voices if v.id == voice_id), None)
        if not target:
            return False
        if target.file_path:
            p = Path(target.file_path)
            if p.is_file():
                p.unlink()
        self._write_voices([v for v in voices if v.id != voice_id])
        return True

    def get_addon_base_url(self, request_host: str | None = None) -> str:
        if self.config.lan_base_url.strip():
            return self.config.lan_base_url.strip().rstrip("/")
        if request_host and not request_host.startswith(("127.0.0.1", "localhost")):
            return f"http://{request_host}"
        return f"http://{detect_lan_ip()}:{self.config.port}"
