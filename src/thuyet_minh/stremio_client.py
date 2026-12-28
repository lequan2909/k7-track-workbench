"""Async HTTP client for Stremio-protocol addons (aiometadata, aiostreams, submaker)."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote

import httpx

from thuyet_minh.languages import get_language, matches_lang
from thuyet_minh.models import StreamCandidate, SubtitleCandidate

_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(TB|TiB|GB|GiB|MB|MiB|KB|KiB)", re.IGNORECASE)
_MULTIPLIERS = {
    "kb": 1000,
    "kib": 1024,
    "mb": 1000**2,
    "mib": 1024**2,
    "gb": 1000**3,
    "gib": 1024**3,
    "tb": 1000**4,
    "tib": 1024**4,
}


def normalize_addon_base(addon_url: str) -> str:
    """Strip trailing /manifest.json and slashes from a Stremio addon URL."""
    url = addon_url.strip().rstrip("/")
    url = url.removesuffix("/manifest.json")
    return url.rstrip("/")


def parse_size_from_text(text: str) -> int:
    """Best-effort byte size parser from stream title/description."""
    m = _SIZE_RE.search(text or "")
    if not m:
        return 0
    val = float(m.group(1))
    unit = m.group(2).lower()
    return int(val * _MULTIPLIERS.get(unit, 1))


async def fetch_manifest(addon_url: str) -> dict[str, Any]:
    """Fetch Stremio addon manifest.json."""
    base = normalize_addon_base(addon_url)
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        resp = await client.get(f"{base}/manifest.json")
        resp.raise_for_status()
        return resp.json()


async def fetch_catalog(
    addon_url: str,
    media_type: str,
    catalog_id: str,
    search: str | None = None,
    skip: int = 0,
) -> list[dict[str, Any]]:
    """Query a Stremio catalog endpoint with optional search query."""
    base = normalize_addon_base(addon_url)
    extras: list[str] = []
    if search:
        extras.append(f"search={quote(search)}")
    if skip > 0:
        extras.append(f"skip={skip}")
    if extras:
        url = f"{base}/catalog/{media_type}/{quote(catalog_id)}/{'&'.join(extras)}.json"
    else:
        url = f"{base}/catalog/{media_type}/{quote(catalog_id)}.json"

    async with httpx.AsyncClient(timeout=25.0, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.json().get("metas", [])


async def fetch_meta(addon_url: str, media_type: str, item_id: str) -> dict[str, Any]:
    """Fetch item metadata and extract canonical IMDb ID when present."""
    base = normalize_addon_base(addon_url)
    url = f"{base}/meta/{media_type}/{quote(item_id, safe=':')}.json"
    async with httpx.AsyncClient(timeout=25.0, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        meta = resp.json().get("meta") or {}
        if not isinstance(meta, dict):
            meta = {}

    # Normalize imdb_id lookup across aiometadata fields.
    imdb_id = str(meta.get("imdb_id") or "")
    if not imdb_id and str(meta.get("id", "")).startswith("tt"):
        imdb_id = str(meta["id"])
    if not imdb_id:
        for link in meta.get("links", []) or []:
            u = str(link.get("url") or "")
            if "imdb.com/title/tt" in u:
                m = re.search(r"(tt\d+)", u)
                if m:
                    imdb_id = m.group(1)
                    break
    meta["resolved_imdb_id"] = imdb_id
    return meta


async def fetch_streams(
    addon_url: str,
    media_type: str,
    item_id: str,
) -> list[StreamCandidate]:
    """Fetch playable HTTP video streams from aiostreams / TorBox addon."""
    base = normalize_addon_base(addon_url)
    url = f"{base}/stream/{media_type}/{quote(item_id, safe=':')}.json"
    async with httpx.AsyncClient(timeout=35.0, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        raw_streams = resp.json().get("streams", [])

    candidates: list[StreamCandidate] = []
    for st in raw_streams:
        stream_url = str(st.get("url") or "").strip()
        if not stream_url.startswith(("http://", "https://")):
            continue
        hints = st.get("behaviorHints") or {}
        title = str(st.get("title") or st.get("description") or stream_url).strip()
        name = str(st.get("name") or "").strip()
        filename = str(hints.get("filename") or "").strip()
        size_bytes = int(hints.get("videoSize") or 0) or parse_size_from_text(title)
        video_hash = str(hints.get("videoHash") or "").strip()
        candidates.append(
            StreamCandidate(
                title=title,
                name=name,
                url=stream_url,
                filename=filename,
                size_bytes=size_bytes,
                video_hash=video_hash,
            )
        )
    return candidates


_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_NOISE_TOKENS = {"mkv", "mp4", "avi", "srt", "vtt", "vie", "eng", "sub", "the", "and"}


def _release_tokens(text: str) -> set[str]:
    tokens = {t for t in _TOKEN_SPLIT_RE.split((text or "").lower()) if len(t) >= 2}
    return tokens - _NOISE_TOKENS


def rank_subtitles_for_release(
    subtitles: list[SubtitleCandidate],
    release_filename: str = "",
    target_lang: str = "vi",
) -> list[SubtitleCandidate]:
    """Rank subtitles by target language availability and release-tag similarity."""
    ref_tokens = _release_tokens(release_filename)
    spec = get_language(target_lang)
    eng_name_low = spec.english_name.lower()
    make_prefix = f"make {spec.code}"

    def _score(sub: SubtitleCandidate) -> tuple[int, int, int, str]:
        lang_low = sub.lang.lower()
        if matches_lang(lang_low, spec.code):
            lang_tier = 0
        elif eng_name_low in lang_low or make_prefix in lang_low:
            lang_tier = 1
        elif lang_low in {"eng", "en", "english"}:
            lang_tier = 2
        else:
            lang_tier = 3

        cand_tokens = _release_tokens(f"{sub.label} {sub.id}")
        overlap = len(ref_tokens & cand_tokens) if ref_tokens else 0
        is_season_pack = 1 if "seasonpack" in f"{sub.label} {sub.id}".lower() else 0
        return (lang_tier, -overlap, is_season_pack, sub.label)

    return sorted(subtitles, key=_score)


async def fetch_subtitles(
    addon_url: str,
    media_type: str,
    item_id: str,
    video_hash: str = "",
    video_size: int = 0,
    filename: str = "",
    target_lang: str = "vi",
) -> list[SubtitleCandidate]:
    """Fetch subtitle tracks from SubMaker or another Stremio subtitle addon."""
    base = normalize_addon_base(addon_url)
    extra_parts: list[str] = []
    if video_hash:
        extra_parts.append(f"videoHash={quote(video_hash)}")
    if video_size > 0:
        extra_parts.append(f"videoSize={video_size}")
    if filename:
        extra_parts.append(f"filename={quote(filename)}")

    if extra_parts:
        url = f"{base}/subtitles/{media_type}/{quote(item_id, safe=':')}/{'&'.join(extra_parts)}.json"
    else:
        url = f"{base}/subtitles/{media_type}/{quote(item_id, safe=':')}.json"

    async with httpx.AsyncClient(timeout=35.0, follow_redirects=True) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        subs = resp.json().get("subtitles", [])

    out: list[SubtitleCandidate] = []
    for sub in subs:
        sub_url = str(sub.get("url") or "").strip()
        if not sub_url:
            continue
        lang = str(sub.get("lang") or "und").strip()
        sid = str(sub.get("id") or sub_url)
        label = str(sub.get("name") or sub.get("SubFileName") or f"[{lang}] {sid}")
        out.append(SubtitleCandidate(id=sid, lang=lang, url=sub_url, label=label))

    # Put target language options at the top for quick selection.
    out.sort(key=lambda s: (0 if matches_lang(s.lang, target_lang) else 1, s.lang))
    return out


async def download_subtitle_text(subtitle_url: str) -> str:
    """Download subtitle content (handles SubMaker on-demand AI translation wait)."""
    async with httpx.AsyncClient(timeout=180.0, follow_redirects=True) as client:
        resp = await client.get(subtitle_url)
        resp.raise_for_status()
        return resp.text
