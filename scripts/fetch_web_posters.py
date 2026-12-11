"""Bangun web/public/data/posters.json untuk semua film di web/public/data/movies.json.

Membaca `web/public/data/movies.json` secara read-only (tidak mengubah daftar film)
dan memetakan setiap `movieId` ke URL poster asli (ukuran SX300) dari pemetaan
publik MovieLens-1M (`ml1m_images.csv` + fallback `movie_poster.csv`).

    python scripts/fetch_web_posters.py
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
MOVIES_PATH = ROOT / "web" / "public" / "data" / "movies.json"
OUT_PATH = ROOT / "web" / "public" / "data" / "posters.json"

PRIMARY_CSV_URL = (
    "https://raw.githubusercontent.com/antonsteenvoorden/ml1m-images/master/ml1m_images.csv"
)
FALLBACK_CSV_URL = (
    "https://raw.githubusercontent.com/babu-thomas/movielens-posters/master/movie_poster.csv"
)


def _normalize_url(raw: str) -> str | None:
    url = raw.strip()
    if not url or not url.startswith("http"):
        return None
    if url.startswith("http://"):
        url = "https://" + url[len("http://") :]
    if "images-na.ssl-images-amazon.com" in url:
        url = url.replace("images-na.ssl-images-amazon.com", "m.media-amazon.com")
    if url.endswith("..jpg"):
        url = url[:-5] + "._V1_SX300.jpg"
    return url


def _load_primary_map() -> dict[int, str]:
    resp = requests.get(PRIMARY_CSV_URL, timeout=15.0)
    resp.raise_for_status()
    out: dict[int, str] = {}
    reader = csv.DictReader(io.StringIO(resp.text))
    for row in reader:
        try:
            mid = int(row["item_id"])
        except (KeyError, TypeError, ValueError):
            continue
        url = _normalize_url(row.get("image") or "")
        if url:
            out[mid] = url
    return out


def _load_fallback_map() -> dict[int, str]:
    resp = requests.get(FALLBACK_CSV_URL, timeout=15.0)
    resp.raise_for_status()
    out: dict[int, str] = {}
    reader = csv.reader(io.StringIO(resp.text))
    for row in reader:
        if len(row) < 2:
            continue
        try:
            mid = int(row[0])
        except ValueError:
            continue
        url = _normalize_url(row[1])
        if url:
            out[mid] = url
    return out


def main() -> None:
    t0 = time.time()
    movies = json.loads(MOVIES_PATH.read_text(encoding="utf-8"))
    movie_ids: list[int] = movies["movieId"]
    n = len(movie_ids)

    primary = _load_primary_map()
    fallback = _load_fallback_map()

    posters: list[str | None] = []
    for mid in movie_ids:
        posters.append(primary.get(mid) or fallback.get(mid))

    OUT_PATH.write_text(
        json.dumps(posters, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    found = sum(1 for u in posters if u)
    size_kb = OUT_PATH.stat().st_size / 1024
    print(
        f"Selesai: {found}/{n} poster ({found / n * 100:.1f}%), "
        f"{size_kb:.1f} KB, {time.time() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
