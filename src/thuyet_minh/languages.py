"""Multi-language registry and Qwen3-TTS voice catalog shared across backend, FFmpeg, and API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LanguageSpec:
    """Canonical specification for a supported dubbing language."""

    code: str
    iso3: str
    label: str
    english_name: str
    default_engine: str
    default_male: str
    default_female: str
    aliases: frozenset[str]

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "iso3": self.iso3,
            "label": self.label,
            "english_name": self.english_name,
            "default_engine": self.default_engine,
            "default_male": self.default_male,
            "default_female": self.default_female,
        }


SUPPORTED_LANGUAGES: tuple[LanguageSpec, ...] = (
    LanguageSpec(
        code="vi",
        iso3="vie",
        label="Tiếng Việt (Mặc định)",
        english_name="Vietnamese",
        default_engine="v8_vieneu",
        default_male="enceladus",
        default_female="ly",
        aliases=frozenset({"vi", "vie", "vi-vn", "vietnamese"}),
    ),
    LanguageSpec(
        code="en",
        iso3="eng",
        label="Tiếng Anh",
        english_name="English",
        default_engine="v10_qwen3",
        default_male="Ryan",
        default_female="Serena",
        aliases=frozenset({"en", "eng", "en-us", "en-gb", "english"}),
    ),
    LanguageSpec(
        code="zh",
        iso3="zho",
        label="Tiếng Trung",
        english_name="Chinese",
        default_engine="v10_qwen3",
        default_male="Dylan",
        default_female="Vivian",
        aliases=frozenset({"zh", "zho", "chi", "zh-cn", "zh-tw", "zh-hans", "zh-hant", "chinese", "mandarin"}),
    ),
    LanguageSpec(
        code="ja",
        iso3="jpn",
        label="Tiếng Nhật",
        english_name="Japanese",
        default_engine="v10_qwen3",
        default_male="Ryan",
        default_female="Ono_Anna",
        aliases=frozenset({"ja", "jpn", "ja-jp", "japanese"}),
    ),
    LanguageSpec(
        code="ko",
        iso3="kor",
        label="Tiếng Hàn",
        english_name="Korean",
        default_engine="v10_qwen3",
        default_male="Aiden",
        default_female="Sohee",
        aliases=frozenset({"ko", "kor", "ko-kr", "korean"}),
    ),
    LanguageSpec(
        code="es",
        iso3="spa",
        label="Tiếng Tây Ban Nha",
        english_name="Spanish",
        default_engine="v10_qwen3",
        default_male="Ryan",
        default_female="Serena",
        aliases=frozenset({"es", "spa", "es-es", "es-la", "es-mx", "spanish"}),
    ),
    LanguageSpec(
        code="fr",
        iso3="fra",
        label="Tiếng Pháp",
        english_name="French",
        default_engine="v10_qwen3",
        default_male="Aiden",
        default_female="Serena",
        aliases=frozenset({"fr", "fra", "fre", "fr-fr", "fr-ca", "french"}),
    ),
    LanguageSpec(
        code="de",
        iso3="deu",
        label="Tiếng Đức",
        english_name="German",
        default_engine="v10_qwen3",
        default_male="Uncle_Fu",
        default_female="Serena",
        aliases=frozenset({"de", "deu", "ger", "de-de", "german"}),
    ),
    LanguageSpec(
        code="ru",
        iso3="rus",
        label="Tiếng Nga",
        english_name="Russian",
        default_engine="v10_qwen3",
        default_male="Uncle_Fu",
        default_female="Vivian",
        aliases=frozenset({"ru", "rus", "ru-ru", "russian"}),
    ),
    LanguageSpec(
        code="pt",
        iso3="por",
        label="Tiếng Bồ Đào Nha",
        english_name="Portuguese",
        default_engine="v10_qwen3",
        default_male="Ryan",
        default_female="Serena",
        aliases=frozenset({"pt", "por", "pt-br", "pt-pt", "portuguese"}),
    ),
    LanguageSpec(
        code="it",
        iso3="ita",
        label="Tiếng Ý",
        english_name="Italian",
        default_engine="v10_qwen3",
        default_male="Aiden",
        default_female="Serena",
        aliases=frozenset({"it", "ita", "it-it", "italian"}),
    ),
)

_LANG_BY_CODE: dict[str, LanguageSpec] = {lang.code: lang for lang in SUPPORTED_LANGUAGES}
_ALIAS_TO_CODE: dict[str, str] = {}
for _lang in SUPPORTED_LANGUAGES:
    for _alias in _lang.aliases:
        _ALIAS_TO_CODE[_alias] = _lang.code
    _ALIAS_TO_CODE[_lang.code] = _lang.code
    _ALIAS_TO_CODE[_lang.iso3] = _lang.code
    _ALIAS_TO_CODE[_lang.english_name.lower()] = _lang.code


QWEN3_VOICES: tuple[dict[str, Any], ...] = (
    {
        "id": "Ryan",
        "name": "Ryan (Nam trầm khỏe)",
        "gender": "male",
        "region": "EN",
        "style": "Nam trầm khỏe, tiết tấu rõ ràng, hợp phim hành động & thuyết minh",
        "recommended": True,
    },
    {
        "id": "Aiden",
        "name": "Aiden (Nam trẻ sáng)",
        "gender": "male",
        "region": "EN",
        "style": "Nam trẻ trung, sáng rõ, tự nhiên",
        "recommended": True,
    },
    {
        "id": "Uncle_Fu",
        "name": "Uncle Fu (Nam trung niên trầm ấm)",
        "gender": "male",
        "region": "ZH",
        "style": "Nam trung niên/lớn tuổi, trầm ấm và điềm đạm",
        "recommended": True,
    },
    {
        "id": "Dylan",
        "name": "Dylan (Nam trẻ rõ chữ)",
        "gender": "male",
        "region": "ZH",
        "style": "Nam trẻ giọng Bắc Kinh rõ chữ, năng động",
        "recommended": True,
    },
    {
        "id": "Eric",
        "name": "Eric (Nam cá tính)",
        "gender": "male",
        "region": "ZH",
        "style": "Nam cá tính, hơi khàn sáng, hợp vai phụ dí dỏm",
        "recommended": False,
    },
    {
        "id": "Serena",
        "name": "Serena (Nữ ấm áp)",
        "gender": "female",
        "region": "ZH",
        "style": "Nữ ấm áp, dịu dàng, thuyết minh đa ngôn ngữ rất mượt",
        "recommended": True,
    },
    {
        "id": "Vivian",
        "name": "Vivian (Nữ trẻ sắc sảo)",
        "gender": "female",
        "region": "ZH",
        "style": "Nữ trẻ trung, sắc sảo, sáng rõ",
        "recommended": True,
    },
    {
        "id": "Ono_Anna",
        "name": "Ono Anna (Nữ thanh nhẹ Nhật)",
        "gender": "female",
        "region": "JA",
        "style": "Nữ thanh nhẹ phong cách Nhật Bản, hoạt bát",
        "recommended": True,
    },
    {
        "id": "Sohee",
        "name": "Sohee (Nữ tự nhiên Hàn)",
        "gender": "female",
        "region": "KO",
        "style": "Nữ giàu cảm xúc, tự nhiên phong cách Hàn Quốc",
        "recommended": True,
    },
)

_QWEN3_VOICE_BY_LOWER: dict[str, dict[str, Any]] = {v["id"].lower(): v for v in QWEN3_VOICES}


def normalize_lang_code(code: str | None) -> str:
    """Normalize any language code or name (e.g. 'vie', 'en-US', 'chi', 'Japanese') to a supported 2-letter code."""
    raw = str(code or "").strip().lower().replace("_", "-")
    if not raw:
        return "vi"
    if raw in _ALIAS_TO_CODE:
        return _ALIAS_TO_CODE[raw]
    base = raw.split("-", 1)[0]
    if base in _ALIAS_TO_CODE:
        return _ALIAS_TO_CODE[base]
    return "vi"


def get_language(code: str | None) -> LanguageSpec:
    """Return the LanguageSpec for a language code (defaults to 'vi' if unknown)."""
    return _LANG_BY_CODE[normalize_lang_code(code)]


def lang_aliases(code: str | None) -> frozenset[str]:
    """Return all lowercase aliases matching this language in SubMaker / FFprobe."""
    return get_language(code).aliases


def matches_lang(raw_code: str | None, target_lang: str | None) -> bool:
    """Return True if raw_code matches the target language via any known ISO/alias form."""
    raw = str(raw_code or "").strip().lower().replace("_", "-")
    if not raw:
        return False
    aliases = lang_aliases(target_lang)
    if raw in aliases:
        return True
    base = raw.split("-", 1)[0]
    return base in aliases


def is_qwen3_voice(voice_id: str | None) -> bool:
    """Return True if voice_id is a valid Qwen3-TTS CustomVoice speaker."""
    return str(voice_id or "").strip().lower() in _QWEN3_VOICE_BY_LOWER


def resolve_qwen3_voice(
    voice_id: str | None = "",
    gender: str | None = "male",
    lang_code: str | None = "en",
) -> str:
    """Resolve a canonical Qwen3-TTS speaker ID, falling back to the language's default male/female voice."""
    clean_id = str(voice_id or "").strip().lower()
    if clean_id in _QWEN3_VOICE_BY_LOWER:
        return str(_QWEN3_VOICE_BY_LOWER[clean_id]["id"])
    spec = get_language(lang_code)
    is_female = str(gender or "").strip().lower() == "female"
    candidate = spec.default_female if is_female else spec.default_male
    if candidate.lower() in _QWEN3_VOICE_BY_LOWER:
        return str(_QWEN3_VOICE_BY_LOWER[candidate.lower()]["id"])
    return "Serena" if is_female else "Ryan"


def languages_api_payload() -> dict[str, Any]:
    """Return payload for GET /api/languages."""
    return {
        "languages": [lang.to_dict() for lang in SUPPORTED_LANGUAGES],
        "qwen3_voices": [dict(v) for v in QWEN3_VOICES],
    }
