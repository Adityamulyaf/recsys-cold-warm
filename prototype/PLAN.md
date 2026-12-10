# Cold-to-Warm Simulator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Membangun prototipe web interaktif 2 tab berbasis Streamlit (**Cold-to-Warm Simulator**) yang mendemokan transisi *cold-to-warm* User-Based (fallback populer ke personalisasi) dan Item-Based (slider $N$ + ablasi `shrink`/`alpha`) menggunakan `src/coldwarm.py` dan dataset MovieLens-1M.

**Architecture:** Logika data, model, explainability, dan simulasi 1-item dipisahkan penuh ke modul murni Python (`prototype/simulator.py`) yang mengimpor langsung `src/coldwarm.py` tanpa mengubahnya. Tampilan UI dipisahkan ke `prototype/styles.py` (CSS adaptasi IMDb/7Movies sesuai `DESIGN.md`) dan `prototype/app.py` (Streamlit dengan `@st.cache_resource` untuk startup cepat dan respon real-time).

**Tech Stack:** Python 3.10+, Streamlit >= 1.38, Altair >= 5.3, NumPy, Pandas, SciPy, Pytest >= 8.0, modul eksisting `src/coldwarm.py`.

**Spec:** [PRD.md](PRD.md) & [DESIGN.md](DESIGN.md)

## Global Constraints

- Seluruh file prototipe berada di dalam folder `prototype/` tanpa memodifikasi `src/coldwarm.py`, `notebooks/`, atau `requirements.txt` root.
- Bahasa UI 100% Bahasa Indonesia, tanpa emoji dekoratif di judul, badge, tombol, maupun teks UI (`DESIGN.md` §5.1).
- Palet warna dikunci ke token `DESIGN.md`: `#0A0A0A` canvas, `#141414` surface, `#262626` border, `#F5C518` aksen Warm, `#5799EF` status Cold; glassmorphism maks. 1 elemen (dock tab atas).
- Semua angka metrik, skor, dan metadata berasal dari data ML-1M nyata & `results/*.csv` (nol angka rekaan).
- Wajib mendukung pembacaan `ml-1m` baik dari folder terekstrak `data/raw/ml-1m/` maupun langsung dari `data/raw/ml-1m.zip`.
- Parameter model default mengikuti `results/tuning.csv`: ItemKNN User-Based (`k=406, shrink=28, alpha=0.5`, threshold `4`), EASE^R (`lam=909.5`, threshold `3`), ItemKNN Item-Based (`k=None`, preset `shrink=427/0`, `alpha=0.5/1.0`).

## Review Focus

1. **Data `ml-1m.zip` belum diekstrak atau hilang:** Aplikasi harus otomatis membaca dari dalam `data/raw/ml-1m.zip` bila folder `data/raw/ml-1m/` tidak ada, dan melempar `FileNotFoundError` dengan pesan instruksi yang jelas bila keduanya tidak ada.
2. **Riwayat kosong (`N = 0`) atau semua film populer sudah ditonton:** `recommend_user_based()` tidak boleh crash saat `history_items=[]` dan harus tetap menyaring seluruh film di riwayat agar tidak muncul kembali di Top-K.
3. **Judul `movies.dat` dengan encoding `latin-1` dan tanda kurung ganda (mis. `"City of Lost Children, The (Cité des enfants perdus, La) (1995)"`):** Parser judul harus hanya mengekstrak tahun 4 digit paling akhir tanpa merusak judul utama.
4. **Nilai `N` di Tab 2 melebihi jumlah interaksi asli film di train:** `simulate_single_item()` harus aman membatasi/menolak `N > len(M_users)` atau memotong ke `len(M_users)` tanpa `ValueError` dari `rng.choice`.
5. **File opsional `results/*.csv` belum ada:** Loader kurva eksperimen & ablasi harus mengembalikan `None` secara aman agar aplikasi tetap berjalan tanpa crash.
6. **TMDB API Key kosong, tidak valid, rate-limit, atau offline:** `fetch_poster_url()` tidak boleh melempar exception atau memblokir UI lebih dari 3 detik; harus langsung mengembalikan `None` sehingga kartu film otomatis dirender sebagai *Cinema Slate*.

---

## File Structure

| File | Tanggung Jawab |
|---|---|
| `prototype/simulator.py` | Data loader (`ratings.dat` + `movies.dat` dari folder/zip), `SimulatorBundle`, rekomendasi User-Based (fallback + personal + explainability ItemKNN), simulasi cepat 1-item Item-Based, loader opsional `results/*.csv`. |
| `prototype/posters.py` | Klien TMDB API ringan (`fetch_poster_url`) dengan timeout 3 detik, normalisasi judul `", The"` → `"The ..."`, cache in-memory/disk, dan fallback aman (`None`) saat offline/tanpa key. |
| `prototype/styles.py` | Injeksi CSS tema gelap IMDb/7Movies (`Manrope` + `DM Mono`), komponen HTML kartu film (dukungan poster TMDB + fallback *Cinema Slate* berasio `16:9`), *Warmth Meter*, dan badge status Cold/Warm tanpa emoji. |
| `prototype/app.py` | Entry point Streamlit: `@st.cache_resource` loader, Sidebar Global (+ input/env `TMDB_API_KEY`), Tab 1 (User Baru), Tab 2 (Film Baru + Ablasi). |
| `prototype/tests/test_simulator.py` | Unit test Pytest untuk seluruh kontrak `prototype/simulator.py`, `prototype/posters.py`, dan `prototype/styles.py` termasuk ke-6 kasus di Review Focus. |

---

### Task 1: Data & Metadata Loader (Folder & Zip Fallback)

**Files:**
- Create: `prototype/simulator.py`
- Create: `prototype/tests/test_simulator.py`

**Interfaces:**
- Consumes: `src.coldwarm.{encode, global_timepoint_split, to_matrix, ItemKNN, EASE}`
- Produces:
  - `parse_movie_title(raw_title: str) -> tuple[str, int | None]`
  - `load_ml1m_sources(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]`
  - `load_optional_csv(path: Path) -> pd.DataFrame | None`

- [ ] **Step 1: Write failing tests for title parsing, zip loading, missing data error, and optional CSV**

```python
from pathlib import Path
import zipfile
import pytest
from prototype.simulator import parse_movie_title, load_ml1m_sources, load_optional_csv

def test_parse_movie_title_handles_nested_parens():
    title, year = parse_movie_title("City of Lost Children, The (Cité des enfants perdus, La) (1995)")
    assert title == "City of Lost Children, The (Cité des enfants perdus, La)"
    assert year == 1995

def test_parse_movie_title_without_year():
    title, year = parse_movie_title("Untitled Film")
    assert title == "Untitled Film"
    assert year is None

def test_load_ml1m_sources_reads_from_zip(tmp_path: Path):
    zip_path = tmp_path / "ml-1m.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("ml-1m/ratings.dat", "1::10::5::100\n2::10::4::200\n1::20::3::300\n")
        zf.writestr("ml-1m/movies.dat", "10::Toy Story (1995)::Animation|Comedy\n20::Heat (1995)::Action\n")
    ratings, movies = load_ml1m_sources(tmp_path)
    assert list(ratings.columns) == ["user_id", "item_id", "timestamp"]
    assert len(ratings) == 3
    assert set(movies["clean_title"]) == {"Toy Story", "Heat"}
    assert set(movies["year"]) == {1995}

def test_load_ml1m_sources_raises_helpful_error_when_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="ml-1m.zip"):
        load_ml1m_sources(tmp_path)

def test_load_optional_csv_returns_none_when_missing(tmp_path: Path):
    assert load_optional_csv(tmp_path / "missing.csv") is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest prototype/tests/test_simulator.py -v`
Expected: FAIL with `ModuleNotFoundError` / `ImportError`.

- [ ] **Step 3: Implement `parse_movie_title`, `load_ml1m_sources`, and `load_optional_csv` in `prototype/simulator.py`**

Implement:
- `parse_movie_title(raw_title: str) -> tuple[str, int | None]`: regex `r"\s*\((\d{4})\)\s*$"` di akhir string.
- `load_ml1m_sources(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]`: cek `data_dir / "ml-1m" / "ratings.dat"` dulu; jika tidak ada, baca dari `data_dir / "ml-1m.zip"` (`ml-1m/ratings.dat` dan `ml-1m/movies.dat`, encoding `latin-1`). Kolom `movies`: `item_id`, `raw_title`, `clean_title`, `year`, `genres`, `primary_genre`. Jika keduanya tidak ditemukan, raise `FileNotFoundError` menyebut path `ml-1m.zip` dan `ml-1m/ratings.dat`.
- `load_optional_csv(path: Path) -> pd.DataFrame | None`: return `pd.read_csv(path)` jika ada, else `None`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest prototype/tests/test_simulator.py -v`
Expected: 5 PASSED.

- [ ] **Step 5: Commit**

```bash
git add prototype/simulator.py prototype/tests/test_simulator.py
git commit -m "feat(prototype): add ml-1m zip/folder loader and movie metadata parser"
```

---

### Task 2: User-Based Engine (Fallback Populer, Transisi Cold→Warm, & Explainability ItemKNN)

**Files:**
- Modify: `prototype/simulator.py`
- Modify: `prototype/tests/test_simulator.py`

**Interfaces:**
- Consumes: `load_ml1m_sources`, `src.coldwarm.{encode, global_timepoint_split, to_matrix, ItemKNN, EASE, recommend}`
- Produces:
  - `@dataclass class RecommendationItem`: `item_idx: int`, `item_id: int`, `title: str`, `year: int | None`, `genres: str`, `primary_genre: str`, `score: float`, `popularity: int`, `reasons: list[str]`
  - `@dataclass class UserSimResult`: `mode: Literal["cold", "warm"]`, `n_interactions: int`, `threshold: int`, `recommendations: list[RecommendationItem]`, `personal_preview: list[RecommendationItem]`
  - `build_simulator_bundle(data_dir: Path, ...) -> SimulatorBundle`
  - `recommend_user_based(bundle: SimulatorBundle, history_indices: list[int], model_name: str, threshold: int, K: int = 10, include_preview: bool = False) -> UserSimResult`
  - `get_presets(bundle: SimulatorBundle) -> dict[str, list[int]]`

- [ ] **Step 1: Write failing tests for cold fallback, warm transition, filter_seen, and ItemKNN reasons**

```python
import numpy as np
import pandas as pd
from prototype.simulator import build_bundle_from_dataframes, recommend_user_based

def _mini_dataframes():
    ratings = pd.DataFrame([
        (1, 10, 1), (1, 20, 2), (1, 30, 3), (1, 40, 4),
        (2, 10, 5), (2, 20, 6), (2, 30, 7),
        (3, 20, 8), (3, 30, 9), (3, 50, 10),
        (4, 40, 11), (4, 50, 12), (4, 60, 13),
        (5, 10, 14), (5, 20, 15), (5, 40, 16), (5, 30, 30), (5, 50, 32),
        (6, 10, 17), (6, 60, 18), (6, 20, 19), (6, 40, 31),
    ], columns=["user_id", "item_id", "timestamp"])
    movies = pd.DataFrame([
        (10, "Film A (1995)", "Sci-Fi"), (20, "Film B (1996)", "Sci-Fi"),
        (30, "Film C (1997)", "Action"), (40, "Film D (1998)", "Drama"),
        (50, "Film E (1999)", "Comedy"), (60, "Film F (2000)", "Drama"),
    ], columns=["item_id", "raw_title", "genres"])
    return ratings, movies

def test_user_based_empty_history_returns_cold_popular_fallback():
    bundle = build_bundle_from_dataframes(*_mini_dataframes(), itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5}, ease_lam=10.0)
    res = recommend_user_based(bundle, [], model_name="ItemKNN", threshold=3, K=3)
    assert res.mode == "cold"
    assert res.n_interactions == 0
    assert len(res.recommendations) == 3
    pops = [r.popularity for r in res.recommendations]
    assert pops == sorted(pops, reverse=True)

def test_user_based_switches_to_warm_at_threshold_and_filters_seen():
    bundle = build_bundle_from_dataframes(*_mini_dataframes(), itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5}, ease_lam=10.0)
    hist = [bundle.item_id_to_idx[10], bundle.item_id_to_idx[20], bundle.item_id_to_idx[40]]
    res = recommend_user_based(bundle, hist, model_name="ItemKNN", threshold=3, K=2)
    assert res.mode == "warm"
    rec_indices = [r.item_idx for r in res.recommendations]
    assert set(rec_indices).isdisjoint(set(hist))
    assert len(res.recommendations[0].reasons) >= 1

def test_user_based_cold_with_preview_populates_personal_preview():
    bundle = build_bundle_from_dataframes(*_mini_dataframes(), itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5}, ease_lam=10.0)
    hist = [bundle.item_id_to_idx[10]]
    res = recommend_user_based(bundle, hist, model_name="EASE^R", threshold=3, K=2, include_preview=True)
    assert res.mode == "cold"
    assert len(res.personal_preview) == 2
    assert all(r.item_idx not in hist for r in res.personal_preview)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest prototype/tests/test_simulator.py -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement `SimulatorBundle`, `build_bundle_from_dataframes`, `build_simulator_bundle`, `recommend_user_based`, and `get_presets` in `prototype/simulator.py`**

Implement:
- `build_bundle_from_dataframes(...)`: jalankan `encode`, `global_timepoint_split(..., q=0.9, n_val_users=1024, include_test_history_in_train=True, seed=0)` untuk User-Based dan `include_test_history_in_train=False` untuk Item-Based; fit `ItemKNN(k=406, shrink=28.0, alpha=0.5)` dan `EASE(lam=909.5)` (parameter bisa di-override untuk unit test); hitung array popularitas per item dari `train`.
- `recommend_user_based(...)`:
  - Jika `len(history_indices) < threshold`: `mode = "cold"`, ambil Top-K dari urutan popularitas train yang tidak ada di `history_indices`. Jika `include_preview=True` dan `len(history_indices) > 0`, hitung juga `personal_preview` memakai model terpilih.
  - Jika `len(history_indices) >= threshold`: `mode = "warm"`, hitung skor memakai `model.score(history_matrix([history_indices], n_items))`, mask `history_indices` ke `-np.inf`, ambil Top-K.
  - Untuk `ItemKNN`, `reasons` berisi hingga 2 judul film dari `history_indices` dengan nilai `model.S[h, rec_idx]` terbesar (> 0).
- `get_presets(bundle)`: mengembalikan 3 skenario (`Pecinta Sci-Fi`, `Komedi 90-an`, `Drama Klasik`) yang di-resolve ke `item_idx` nyata di katalog.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest prototype/tests/test_simulator.py -v`
Expected: 8 PASSED.

- [ ] **Step 5: Commit**

```bash
git add prototype/simulator.py prototype/tests/test_simulator.py
git commit -m "feat(prototype): add user-based cold-to-warm recommender and explainability"
```

---

### Task 3: Fast 1-Item Item-Based Simulator & Ablation Presets

**Files:**
- Modify: `prototype/simulator.py`
- Modify: `prototype/tests/test_simulator.py`

**Interfaces:**
- Consumes: `SimulatorBundle`, `src.coldwarm.{ItemKNN, to_matrix, history_matrix}`
- Produces:
  - `ABLATION_PRESETS: dict[str, dict[str, float]]` (3 preset: `Cosine — Hasil Tuning (shrink=427, α=0.5)`, `Cosine — Tanpa Shrink (shrink=0, α=0.5)`, `Asymmetric Cosine (shrink=0, α=1.0)`)
  - `@dataclass class ItemTestExample`: `user_idx: int`, `rank: int`, `sample_history: list[str]`
  - `@dataclass class ItemSimResult`: `item_idx: int`, `title: str`, `n_requested: int`, `n_effective: int`, `n_train_total: int`, `hr_at_10: float`, `hr_at_100: float`, `best_rank: int | None`, `examples: list[ItemTestExample]`
  - `build_item_eval_context(bundle: SimulatorBundle, shrink: float, alpha: float, max_users: int = 200, seed: int = 0) -> ItemEvalContext`
  - `simulate_single_item(ctx: ItemEvalContext, bundle: SimulatorBundle, item_idx: int, N: int, seed: int = 0) -> ItemSimResult`

- [ ] **Step 1: Write failing tests for single-item simulation, N clamping, and ablation presets**

```python
from prototype.simulator import (
    ABLATION_PRESETS,
    build_bundle_from_dataframes,
    build_item_eval_context,
    simulate_single_item,
)

def test_ablation_presets_match_experiment_configs():
    assert len(ABLATION_PRESETS) == 3
    vals = list(ABLATION_PRESETS.values())
    assert {"shrink": 427.0, "alpha": 0.5} in vals
    assert {"shrink": 0.0, "alpha": 0.5} in vals
    assert {"shrink": 0.0, "alpha": 1.0} in vals

def test_simulate_single_item_clamps_n_and_returns_valid_metrics():
    bundle = build_bundle_from_dataframes(*_mini_dataframes(), itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5}, ease_lam=10.0)
    ctx = build_item_eval_context(bundle, shrink=0.0, alpha=0.5, max_users=10, seed=0)
    item_b = bundle.item_id_to_idx[20]
    res = simulate_single_item(ctx, bundle, item_idx=item_b, N=999, seed=0)
    assert res.n_effective == res.n_train_total
    assert 0.0 <= res.hr_at_10 <= 1.0
    assert 0.0 <= res.hr_at_100 <= 1.0
    if res.hr_at_100 > 0:
        assert res.best_rank is not None and res.best_rank >= 1
        assert len(res.examples) >= 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest prototype/tests/test_simulator.py -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement `ABLATION_PRESETS`, `ItemEvalContext`, `build_item_eval_context`, and `simulate_single_item` in `prototype/simulator.py`**

Pendekatan cepat (< 1 detik di ML-1M):
- `build_item_eval_context`: pakai `bundle.item_split` (`include_test_history_in_train=False`), ambil sampel tetap hingga `max_users=200` user test (seed=0), fit `ItemKNN(k=None, shrink=shrink, alpha=alpha)` sekali pada `train`, lalu precompute skor Top-101 (`topv`, `topi`) untuk riwayat `test_hist` masing-masing user (1 baris per user test → sangat cepat, tidak perlu 95 ribu baris successive untuk demo interaktif).
- `simulate_single_item`:
  - Ambil semua `M_users` yang berinteraksi dengan `item_idx` di `item_split.train`; clamp `n_effective = min(N, len(M_users))`.
  - Hitung kolom `col = co / (counts ** (1 - alpha) * n_effective ** alpha + shrink + 1e-12)` (persis rumus `ItemBasedItemKNN.column`).
  - Hitung skor `item_idx` untuk tiap user test (dengan riwayat tanpa `item_idx`), bandingkan terhadap skor Top-101 selain `item_idx` untuk mendapatkan peringkat (`rank`), lalu hitung `hr_at_10`, `hr_at_100`, `best_rank`, dan hingga 5 `ItemTestExample` dengan peringkat terbaik.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest prototype/tests/test_simulator.py -v`
Expected: 10 PASSED.

- [ ] **Step 5: Commit**

```bash
git add prototype/simulator.py prototype/tests/test_simulator.py
git commit -m "feat(prototype): add fast single-item simulator and ablation presets"
```

---

### Task 4: TMDB Poster Client, IMDb / 7Movies Anti-Slop CSS & UI Components

**Files:**
- Create: `prototype/posters.py`
- Create: `prototype/styles.py`

**Interfaces:**
- Consumes: `RecommendationItem`, `UserSimResult`, `ItemSimResult`
- Produces:
  - `normalize_query_title(title: str) -> str` (mengubah `"Matrix, The"` → `"The Matrix"` untuk akurasi pencarian TMDB)
  - `fetch_poster_url(title: str, year: int | None, api_key: str | None, timeout: float = 3.0) -> str | None`
  - `GLOBAL_CSS: str`
  - `render_warmth_meter(result: UserSimResult, model_name: str) -> str`
  - `render_movie_card_html(rank: int, item: RecommendationItem, is_warm: bool, poster_url: str | None = None) -> str`
  - `render_item_status_html(res: ItemSimResult) -> str`

- [ ] **Step 1: Write failing tests for TMDB fallback/normalization and UI render helpers (zero emoji, poster & fallback)**

```python
import re
from prototype.posters import normalize_query_title, fetch_poster_url
from prototype.simulator import RecommendationItem, UserSimResult
from prototype.styles import render_warmth_meter, render_movie_card_html

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")

def test_normalize_query_title_moves_trailing_article():
    assert normalize_query_title("Matrix, The") == "The Matrix"
    assert normalize_query_title("Silence of the Lambs, The") == "The Silence of the Lambs"
    assert normalize_query_title("Toy Story") == "Toy Story"

def test_fetch_poster_url_returns_none_without_api_key():
    assert fetch_poster_url("Toy Story", 1995, api_key=None) is None
    assert fetch_poster_url("Toy Story", 1995, api_key="") is None

def test_ui_html_has_no_decorative_emoji_and_supports_poster_or_fallback():
    item = RecommendationItem(0, 1, "Toy Story", 1995, "Animation|Comedy", "Animation", 1.42, 1500, ["Aladdin"])
    res = UserSimResult(mode="warm", n_interactions=4, threshold=4, recommendations=[item], personal_preview=[])
    meter = render_warmth_meter(res, "ItemKNN")
    card_fallback = render_movie_card_html(1, item, is_warm=True, poster_url=None)
    card_poster = render_movie_card_html(1, item, is_warm=True, poster_url="https://image.tmdb.org/t/p/w500/abc.jpg")
    assert not EMOJI_RE.search(meter)
    assert not EMOJI_RE.search(card_fallback)
    assert "WARM" in meter and "4 / 4" in meter
    assert "Toy Story" in card_fallback and "Aladdin" in card_fallback and "1995" in card_fallback
    assert "<img" in card_poster and "https://image.tmdb.org/t/p/w500/abc.jpg" in card_poster
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest prototype/tests/test_simulator.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `prototype/posters.py` and `prototype/styles.py` adhering strictly to `prototype/DESIGN.md`**

Implement:
- `prototype/posters.py`:
  - `normalize_query_title(title)`: pindahkan sufiks `, The` / `, A` / `, An` ke depan judul.
  - `fetch_poster_url(title, year, api_key, timeout=3.0)`: jika `api_key` kosong langsung return `None`. Panggil `https://api.themoviedb.org/3/search/movie` dengan `api_key` (atau Bearer token jika panjang > 40), `query`, `year`; utamakan `backdrop_path` (agar pas dengan kartu `16:9` ala 7Movies), fallback ke `poster_path`, dengan prefix `https://image.tmdb.org/t/p/w500`. Tangkap semua error jaringan/HTTP/JSON dan kembalikan `None`.
- `prototype/styles.py`:
  - `GLOBAL_CSS`: load `Manrope` & `DM Mono`, set `#0A0A0A` canvas, `#141414` solid cards with `1px solid #262626`, `#F5C518` warm accent, `#5799EF` cold accent, glassmorphism **only** on the Streamlit tablist dock, no glow, no blue-purple gradient.
  - `render_movie_card_html`: render `<img>` berasio `16:9` (`object-fit: cover`) jika `poster_url` tersedia, atau *Cinema Slate* `#1A1A1A` jika `poster_url is None`; escape judul dengan `html.escape()`; zero emoji.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest prototype/tests/test_simulator.py -v`
Expected: 13 PASSED.

- [ ] **Step 5: Commit**

```bash
git add prototype/posters.py prototype/styles.py prototype/tests/test_simulator.py
git commit -m "feat(prototype): add TMDB poster client and IMDb/7Movies anti-slop UI cards"
```

---

### Task 5: Streamlit App Assembly (`prototype/app.py`) & End-to-End Verification

**Files:**
- Create: `prototype/app.py`

**Interfaces:**
- Consumes: `prototype/simulator.py`, `prototype/styles.py`, `results/{user_based_slopes.csv, item_based_ablation.csv, item_based_itemknn_raw.csv}`
- Produces: Runnable Streamlit app (`streamlit run prototype/app.py`)

- [ ] **Step 1: Implement `prototype/app.py`**

Struktur:
- `st.set_page_config(page_title="Cold-to-Warm Simulator", layout="wide", initial_sidebar_state="expanded")`.
- Inject `GLOBAL_CSS`.
- `@st.cache_resource` untuk `load_bundle()` (memuat ML-1M, split GT 0.9, fit ItemKNN & EASE^R sekali) dan `load_item_ctx(shrink, alpha)`.
- **Sidebar Global:** Pilih model (`ItemKNN` / `EASE^R`), slider threshold user (otomatis update default `4` vs `3` saat model diganti), slider `K` (`5–20`, default `10`), dan ringkasan statistik nyata ML-1M.
- **2 Tab utama (dock pill):**
  - **Tab 1 — Simulasi User Baru (User-Based):**
    - Pencarian film + 3 tombol Preset Cepat + `Tambah 1 Acak` + `Reset`.
    - Daftar riwayat aktif (chip dengan tombol hapus).
    - *Warmth Meter* (`render_warmth_meter`).
    - Toggle *"Bandingkan Personal vs Fallback saat Cold"* (muncul saat `0 < N < threshold`).
    - Grid kartu rekomendasi 2–3 kolom (`render_movie_card_html` + tombol `+ Tambah ke Riwayat` di bawah setiap kartu).
    - Grafik Altair kurva `HR@10` User-Based (dihitung/diambil dari data eksperimen) dengan garis threshold `#F5C518` dan titik sorot posisi `N` saat ini.
  - **Tab 2 — Simulasi Film Baru (Item-Based):**
    - Pemilih film (katalog train dengan $\ge 200$ interaksi), slider diskrit `N`, radio preset ablasi (`ABLATION_PRESETS`).
    - Panel status & metrik (`HR*@100`, `HR*@10`, Peringkat Terbaik) + daftar maks. 5 contoh user test (atau *empty state* jelas jika `HR*@100 == 0`).
    - Grafik Altair + tabel ringkasan dari `results/item_based_ablation.csv` menjawab *"Bagaimana pengaruh shrink dan alpha terhadap kemunculan film di ML-1M?"*.

- [ ] **Step 2: Run full test suite & Streamlit smoke test**

Run:
1. `pytest prototype/tests/test_simulator.py -v`
   Expected: All tests PASS.
2. `python -c "import sys; sys.path.insert(0, 'recsys-cold-warm'); import prototype.app"` (atau `streamlit run prototype/app.py --server.headless true`)
   Expected: Zero syntax/import errors, loads ML-1M from `ml-1m.zip` cleanly.

- [ ] **Step 3: Commit**

```bash
git add prototype/app.py prototype/DESIGN.md prototype/PRD.md prototype/PLAN.md prototype/requirements.txt
git commit -m "feat(prototype): build Cold-to-Warm Simulator Streamlit app"
```
