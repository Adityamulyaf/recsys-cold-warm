from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import threading
import urllib.parse

import requests

TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
IMDB_SUGGEST_URL = "https://v3.sg.media-imdb.com/suggestion/x/{slug}.json"
IMDB_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}

DISK_CACHE_PATH = Path(__file__).resolve().parent / ".poster_cache.json"

_ARTICLE_RE = re.compile(r"^(.+?),\s+(The|An|A)(\s*\(.*\))?$", re.IGNORECASE)
_PARENS_RE = re.compile(r"\s*\([^)]*\)\s*")
_POSTER_CACHE: dict[tuple[str, int | None, str], str | None] = {}
_DISK_CACHE: dict[str, str | None] | None = None
_CACHE_LOCK = threading.Lock()


def normalize_query_title(title: str) -> str:
    """Move trailing English articles (', The', ', A', ', An') to the front."""
    text = str(title).strip()
    match = _ARTICLE_RE.match(text)
    if not match:
        return text
    base = match.group(1).strip()
    article = match.group(2)
    suffix = match.group(3) or ""
    return f"{article} {base}{suffix}".strip()


def _clean_query(title: str) -> str:
    normalized = normalize_query_title(title)
    return _PARENS_RE.sub(" ", normalized).strip() or normalized


def _key_digest(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def _disk_key(query: str, year: int | None) -> str:
    return f"{query.casefold()}::{year if year is not None else ''}"


def _load_disk_cache() -> dict[str, str | None]:
    global _DISK_CACHE
    if _DISK_CACHE is not None:
        return _DISK_CACHE
    try:
        if DISK_CACHE_PATH.exists():
            data = json.loads(DISK_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _DISK_CACHE = data
                return _DISK_CACHE
    except Exception:
        pass
    _DISK_CACHE = {}
    return _DISK_CACHE


def _save_disk_cache(cache: dict[str, str | None]) -> None:
    try:
        DISK_CACHE_PATH.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def clear_poster_cache() -> None:
    """Clear the in-memory poster cache."""
    with _CACHE_LOCK:
        _POSTER_CACHE.clear()


def _resize_imdb_image(url: str) -> str:
    if "._V1_.jpg" in url:
        return url.replace("._V1_.jpg", "._V1_UX600_.jpg")
    return url


def fetch_poster_url(
    title: str,
    year: int | None,
    api_key: str | None,
    timeout: float = 3.0,
) -> str | None:
    """Fetch a 16:9 backdrop or poster URL from TMDB, returning None on any failure."""
    if not api_key or not str(api_key).strip():
        return None

    clean_key = str(api_key).strip()
    query = _clean_query(title)
    cache_key = (query.casefold(), year, _key_digest(clean_key))
    with _CACHE_LOCK:
        if cache_key in _POSTER_CACHE:
            return _POSTER_CACHE[cache_key]

    params: dict[str, str | int] = {"query": query, "include_adult": "false"}
    if year is not None:
        params["year"] = int(year)

    headers: dict[str, str] = {"Accept": "application/json"}
    if len(clean_key) > 40:
        headers["Authorization"] = f"Bearer {clean_key}"
    else:
        params["api_key"] = clean_key

    url: str | None = None
    try:
        resp = requests.get(
            TMDB_SEARCH_URL,
            params=params,
            headers=headers,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results") or []
        if results:
            top = results[0]
            path = top.get("backdrop_path") or top.get("poster_path")
            if isinstance(path, str) and path.startswith("/"):
                url = f"{TMDB_IMAGE_BASE}{path}"
    except Exception:
        url = None

    with _CACHE_LOCK:
        _POSTER_CACHE[cache_key] = url
    return url


def fetch_public_poster_url(
    title: str,
    year: int | None,
    timeout: float = 3.5,
    use_disk_cache: bool = True,
) -> str | None:
    """Fetch a real movie poster URL automatically via IMDb public suggest (no API key)."""
    query = _clean_query(title)
    cache_key = (query.casefold(), year, "public-imdb")
    dkey = _disk_key(query, year)

    with _CACHE_LOCK:
        if cache_key in _POSTER_CACHE:
            return _POSTER_CACHE[cache_key]
        if use_disk_cache:
            disk = _load_disk_cache()
            if dkey in disk:
                _POSTER_CACHE[cache_key] = disk[dkey]
                return disk[dkey]

    search_terms = [f"{query} {year}" if year is not None else query]
    if year is not None:
        search_terms.append(query)

    url: str | None = None
    for term in search_terms:
        slug = urllib.parse.quote(term.strip(), safe="")
        if not slug:
            continue
        try:
            resp = requests.get(
                IMDB_SUGGEST_URL.format(slug=slug),
                headers=IMDB_HEADERS,
                timeout=timeout,
            )
            resp.raise_for_status()
            entries = resp.json().get("d") or []
            best_img: str | None = None
            for entry in entries:
                img = (entry.get("i") or {}).get("imageUrl")
                if not isinstance(img, str) or not img.startswith("http"):
                    continue
                entry_year = entry.get("y")
                if year is not None and entry_year == year:
                    best_img = _resize_imdb_image(img)
                    break
                if best_img is None:
                    best_img = _resize_imdb_image(img)
            if best_img:
                url = best_img
                break
        except Exception:
            continue

    with _CACHE_LOCK:
        _POSTER_CACHE[cache_key] = url
        if use_disk_cache and url is not None:
            disk = _load_disk_cache()
            disk[dkey] = url
            _save_disk_cache(disk)
    return url


def resolve_poster_url(
    title: str,
    year: int | None,
    api_key: str | None = None,
    timeout: float = 3.5,
) -> str | None:
    """Resolve poster URL: TMDB when api_key is provided, else automatic public IMDb."""
    if api_key and str(api_key).strip():
        tmdb_url = fetch_poster_url(title, year, api_key=api_key, timeout=timeout)
        if tmdb_url:
            return tmdb_url
    return fetch_public_poster_url(title, year, timeout=timeout)


def fetch_posters_batch(
    items: list[tuple[str, int | None]],
    api_key: str | None = None,
    timeout: float = 3.5,
    max_workers: int = 6,
) -> dict[tuple[str, int | None], str | None]:
    """Fetch multiple movie posters in parallel for snappy UI rendering."""
    unique = list(dict.fromkeys(items))
    if not unique:
        return {}
    out: dict[tuple[str, int | None], str | None] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique))) as pool:
        futs = {
            pool.submit(resolve_poster_url, title, year, api_key, timeout): (title, year)
            for title, year in unique
        }
        for fut, key in futs.items():
            try:
                out[key] = fut.result()
            except Exception:
                out[key] = None
    return out
