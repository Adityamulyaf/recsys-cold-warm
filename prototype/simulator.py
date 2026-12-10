from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import coldwarm as cw

ML1M_DOWNLOAD_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
_YEAR_SUFFIX_RE = re.compile(r"\s*\((\d{4})\)\s*$")


def parse_movie_title(raw_title: str) -> tuple[str, int | None]:
    """Extract trailing 4-digit release year while preserving nested parentheses."""
    text = str(raw_title).strip()
    match = _YEAR_SUFFIX_RE.search(text)
    if not match:
        return text, None
    clean_title = text[: match.start()].strip()
    return clean_title, int(match.group(1))


def _enrich_movies_df(movies: pd.DataFrame) -> pd.DataFrame:
    df = movies.copy()
    parsed = [parse_movie_title(t) for t in df["raw_title"].astype(str)]
    df["clean_title"] = [title for title, _ in parsed]
    df["year"] = pd.Series([year for _, year in parsed], index=df.index, dtype=object)
    df["genres"] = df["genres"].fillna("").astype(str)
    df["primary_genre"] = df["genres"].apply(
        lambda g: g.split("|")[0] if g else "Lainnya"
    )
    return df[
        ["item_id", "raw_title", "clean_title", "year", "genres", "primary_genre"]
    ]


def _download_ml1m_zip(zip_path: Path, timeout: float = 30.0) -> None:
    """Download MovieLens-1M zip automatically (used on Streamlit Cloud where data/ is gitignored)."""
    import urllib.request

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_suffix(".zip.tmp")
    with urllib.request.urlopen(ML1M_DOWNLOAD_URL, timeout=timeout) as resp:
        tmp_path.write_bytes(resp.read())
    tmp_path.replace(zip_path)


def load_ml1m_sources(
    data_dir: Path, auto_download: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load MovieLens-1M ratings & movies from extracted folder or ml-1m.zip."""
    data_dir = Path(data_dir)
    folder_dir = data_dir / "ml-1m"
    ratings_file = folder_dir / "ratings.dat"
    movies_file = folder_dir / "movies.dat"

    if ratings_file.is_file() and movies_file.is_file():
        ratings = cw.load_ml1m(str(ratings_file))
        movies = pd.read_csv(
            movies_file,
            sep="::",
            engine="python",
            names=["item_id", "raw_title", "genres"],
            encoding="latin-1",
        )
        return ratings, _enrich_movies_df(movies)

    zip_path = data_dir / "ml-1m.zip"
    if not zip_path.is_file() and auto_download:
        _download_ml1m_zip(zip_path)
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            if "ml-1m/ratings.dat" not in names or "ml-1m/movies.dat" not in names:
                raise FileNotFoundError(
                    f"Arsip '{zip_path}' ditemukan, tetapi tidak berisi "
                    "'ml-1m/ratings.dat' dan 'ml-1m/movies.dat'."
                )
            with zf.open("ml-1m/ratings.dat") as rf:
                ratings = cw.load_ml1m(rf)
            with zf.open("ml-1m/movies.dat") as mf:
                movies = pd.read_csv(
                    mf,
                    sep="::",
                    engine="python",
                    names=["item_id", "raw_title", "genres"],
                    encoding="latin-1",
                )
        return ratings, _enrich_movies_df(movies)

    raise FileNotFoundError(
        "Dataset MovieLens-1M tidak ditemukan. Pastikan folder "
        f"'{ratings_file}' atau arsip '{zip_path}' tersedia."
    )


def load_optional_csv(path: Path) -> pd.DataFrame | None:
    """Safely load an optional CSV file, returning None if absent."""
    csv_path = Path(path)
    if not csv_path.is_file():
        return None
    return pd.read_csv(csv_path)


PRESET_ITEM_IDS: dict[str, list[int]] = {
    "Pecinta Sci-Fi": [260, 2571, 589, 541],
    "Komedi 90-an": [1265, 1, 3253, 1517],
    "Drama Klasik": [318, 356, 527, 1193],
}


@dataclass
class RecommendationItem:
    item_idx: int
    item_id: int
    title: str
    year: int | None
    genres: str
    primary_genre: str
    score: float
    popularity: int
    reasons: list[str]


@dataclass
class UserSimResult:
    mode: Literal["cold", "warm"]
    n_interactions: int
    threshold: int
    recommendations: list[RecommendationItem]
    personal_preview: list[RecommendationItem]


@dataclass
class SimulatorBundle:
    n_users: int
    n_items: int
    user_split: cw.Split
    item_split: cw.Split
    item_id_to_idx: dict[int, int]
    idx_to_item_id: dict[int, int]
    movies_by_idx: dict[int, dict]
    popularity: np.ndarray
    popularity_order: np.ndarray
    item_train_counts: np.ndarray
    itemknn: cw.ItemKNN
    ease: cw.EASE


def build_bundle_from_dataframes(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    itemknn_params: dict | None = None,
    ease_lam: float = 909.5,
    n_val_users: int | None = 1024,
) -> SimulatorBundle:
    """Encode interactions, build GT splits, and fit User-Based ItemKNN & EASE^R."""
    required_cols = {"clean_title", "year", "primary_genre"}
    movies_enriched = (
        movies.copy()
        if required_cols.issubset(movies.columns)
        else _enrich_movies_df(movies)
    )

    df_enc, n_users, n_items = cw.encode(ratings)
    mapping_df = df_enc[["item_id", "i"]].drop_duplicates()
    item_id_to_idx = {
        int(row.item_id): int(row.i) for row in mapping_df.itertuples(index=False)
    }
    idx_to_item_id = {idx: item_id for item_id, idx in item_id_to_idx.items()}

    eff_n_val = (
        n_val_users
        if (n_val_users is not None and n_users > 2 * n_val_users)
        else None
    )

    user_split = cw.global_timepoint_split(
        df_enc,
        q=0.9,
        val_frac=0.1,
        include_test_history_in_train=True,
        seed=0,
        n_val_users=eff_n_val,
    )
    item_split = cw.global_timepoint_split(
        df_enc,
        q=0.9,
        val_frac=0.1,
        include_test_history_in_train=False,
        seed=0,
        n_val_users=eff_n_val,
    )

    X_user = cw.to_matrix(user_split.train, n_users, n_items)
    popularity = np.asarray(X_user.sum(axis=0)).ravel().astype(np.int64)
    popularity_order = np.argsort(-popularity, kind="stable")

    item_train_counts = np.bincount(
        item_split.train["i"].to_numpy(dtype=np.int64),
        minlength=n_items,
    ).astype(np.int64)

    knn_cfg = (
        dict(itemknn_params)
        if itemknn_params is not None
        else {"k": 406, "shrink": 28.0, "alpha": 0.5}
    )
    itemknn = cw.ItemKNN(**knn_cfg).fit(X_user)
    ease = cw.EASE(lam=ease_lam).fit(X_user)

    movies_lookup = {
        int(row.item_id): {
            "item_id": int(row.item_id),
            "raw_title": str(row.raw_title),
            "clean_title": str(row.clean_title),
            "year": None if pd.isna(row.year) else int(row.year),
            "genres": str(row.genres),
            "primary_genre": str(row.primary_genre),
        }
        for row in movies_enriched.itertuples(index=False)
    }

    movies_by_idx: dict[int, dict] = {}
    for idx in range(n_items):
        item_id = idx_to_item_id[idx]
        meta = movies_lookup.get(item_id)
        if meta is None:
            meta = {
                "item_id": item_id,
                "raw_title": f"Film #{item_id}",
                "clean_title": f"Film #{item_id}",
                "year": None,
                "genres": "",
                "primary_genre": "Lainnya",
            }
        movies_by_idx[idx] = meta

    return SimulatorBundle(
        n_users=n_users,
        n_items=n_items,
        user_split=user_split,
        item_split=item_split,
        item_id_to_idx=item_id_to_idx,
        idx_to_item_id=idx_to_item_id,
        movies_by_idx=movies_by_idx,
        popularity=popularity,
        popularity_order=popularity_order,
        item_train_counts=item_train_counts,
        itemknn=itemknn,
        ease=ease,
    )


def build_simulator_bundle(
    data_dir: Path,
    itemknn_params: dict | None = None,
    ease_lam: float = 909.5,
    n_val_users: int | None = 1024,
    auto_download: bool = False,
) -> SimulatorBundle:
    """Load MovieLens-1M from data_dir and return a ready SimulatorBundle."""
    ratings, movies = load_ml1m_sources(data_dir, auto_download=auto_download)
    return build_bundle_from_dataframes(
        ratings,
        movies,
        itemknn_params=itemknn_params,
        ease_lam=ease_lam,
        n_val_users=n_val_users,
    )


def _make_recommendation_item(
    bundle: SimulatorBundle,
    item_idx: int,
    score: float,
    reasons: list[str],
) -> RecommendationItem:
    meta = bundle.movies_by_idx[item_idx]
    return RecommendationItem(
        item_idx=item_idx,
        item_id=meta["item_id"],
        title=meta["clean_title"],
        year=meta["year"],
        genres=meta["genres"],
        primary_genre=meta["primary_genre"],
        score=float(score),
        popularity=int(bundle.popularity[item_idx]),
        reasons=reasons,
    )


def recommend_user_based(
    bundle: SimulatorBundle,
    history_indices: list[int],
    model_name: str,
    threshold: int,
    K: int = 10,
    include_preview: bool = False,
) -> UserSimResult:
    """Recommend Top-K items using cold popularity fallback or warm personalization."""
    clean_hist = list(
        dict.fromkeys(
            int(i) for i in history_indices if 0 <= int(i) < bundle.n_items
        )
    )
    n_interactions = len(clean_hist)
    seen = set(clean_hist)
    k_target = max(0, int(K))

    def _cold_recs() -> list[RecommendationItem]:
        recs: list[RecommendationItem] = []
        for idx_raw in bundle.popularity_order:
            idx = int(idx_raw)
            if idx in seen:
                continue
            recs.append(
                _make_recommendation_item(
                    bundle,
                    idx,
                    score=float(bundle.popularity[idx]),
                    reasons=[],
                )
            )
            if len(recs) >= k_target:
                break
        return recs

    def _personal_recs() -> list[RecommendationItem]:
        if n_interactions == 0 or k_target == 0:
            return []
        is_ease = "ease" in model_name.lower()
        model = bundle.ease if is_ease else bundle.itemknn
        scores = model.score(cw.history_matrix([clean_hist], bundle.n_items))[0].astype(
            np.float64, copy=True
        )
        scores[clean_hist] = -np.inf
        order = np.argsort(-scores, kind="stable")

        recs: list[RecommendationItem] = []
        for idx_raw in order:
            idx = int(idx_raw)
            sc = float(scores[idx])
            if not np.isfinite(sc):
                continue
            reasons: list[str] = []
            if not is_ease:
                contribs = [
                    (h, float(model.S[h, idx]))
                    for h in clean_hist
                    if float(model.S[h, idx]) > 0.0
                ]
                contribs.sort(key=lambda pair: pair[1], reverse=True)
                reasons = [
                    bundle.movies_by_idx[h]["clean_title"] for h, _ in contribs[:2]
                ]
            recs.append(_make_recommendation_item(bundle, idx, score=sc, reasons=reasons))
            if len(recs) >= k_target:
                break
        return recs

    if n_interactions < threshold:
        return UserSimResult(
            mode="cold",
            n_interactions=n_interactions,
            threshold=threshold,
            recommendations=_cold_recs(),
            personal_preview=_personal_recs()
            if (include_preview and n_interactions > 0)
            else [],
        )

    return UserSimResult(
        mode="warm",
        n_interactions=n_interactions,
        threshold=threshold,
        recommendations=_personal_recs(),
        personal_preview=[],
    )


def get_presets(bundle: SimulatorBundle) -> dict[str, list[int]]:
    """Resolve predefined demo scenario movie IDs to valid catalog item indices."""
    resolved: dict[str, list[int]] = {}
    for label, item_ids in PRESET_ITEM_IDS.items():
        resolved[label] = [
            bundle.item_id_to_idx[iid]
            for iid in item_ids
            if iid in bundle.item_id_to_idx
        ]
    return resolved


def compute_user_based_curves(
    bundle: SimulatorBundle,
    K: int = 10,
    n_repeats: int = 1,
    seed: int = 0,
    filter_full_history: bool = True,
    Ns: list[int] | None = None,
) -> pd.DataFrame:
    """Compute HR@K and NDCG@K vs N curves for both ItemKNN and EASE^R."""
    grid = cw.DEFAULT_NS if Ns is None else Ns
    frames: list[pd.DataFrame] = []
    for name, model in [("ItemKNN", bundle.itemknn), ("EASE^R", bundle.ease)]:
        df = cw.user_based_curve(
            model,
            bundle.user_split,
            bundle.n_items,
            Ns=grid,
            K=K,
            seed=seed,
            n_repeats=n_repeats,
            filter_full_history=filter_full_history,
        )
        if not df.empty:
            df = df.copy()
            df["model"] = name
            frames.append(df)
    if not frames:
        return pd.DataFrame(
            columns=["N", "n_users", "HR", "HR_ci", "NDCG", "NDCG_ci", "model"]
        )
    return pd.concat(frames, ignore_index=True)


ABLATION_PRESETS: dict[str, dict[str, float]] = {
    "Cosine — Hasil Tuning (shrink=427, α=0.5)": {"shrink": 427.0, "alpha": 0.5},
    "Cosine — Tanpa Shrink (shrink=0, α=0.5)": {"shrink": 0.0, "alpha": 0.5},
    "Asymmetric Cosine (shrink=0, α=1.0)": {"shrink": 0.0, "alpha": 1.0},
}


@dataclass
class ItemTestExample:
    user_idx: int
    rank: int
    sample_history: list[str]


@dataclass
class ItemSimResult:
    item_idx: int
    title: str
    n_requested: int
    n_effective: int
    n_train_total: int
    hr_at_10: float
    hr_at_100: float
    best_rank: int | None
    examples: list[ItemTestExample]


@dataclass
class ItemEvalContext:
    shrink: float
    alpha: float
    X_train: sp.csr_matrix
    counts: np.ndarray
    S: np.ndarray
    sample_users: list[int]
    sample_hists: list[list[int]]
    B_sample: sp.csr_matrix
    topv: np.ndarray
    topi: np.ndarray
    contains: dict[int, list[int]]


def build_item_eval_context(
    bundle: SimulatorBundle,
    shrink: float,
    alpha: float,
    max_users: int = 200,
    seed: int = 0,
) -> ItemEvalContext:
    """Precompute test-user Top-101 baselines for fast single-item N simulation."""
    X_train = cw.to_matrix(bundle.item_split.train, bundle.n_users, bundle.n_items)
    counts = np.maximum(
        np.asarray(X_train.sum(axis=0)).ravel().astype(np.float64), 1.0
    )
    S = cw.ItemKNN(k=None, shrink=shrink, alpha=alpha).fit(X_train).S

    all_test_users = sorted(bundle.item_split.test_hist.keys())
    rng = np.random.default_rng(seed)
    if max_users > 0 and len(all_test_users) > max_users:
        chosen = rng.choice(
            np.asarray(all_test_users, dtype=np.int64),
            size=max_users,
            replace=False,
        )
        sample_users = [int(u) for u in np.sort(chosen)]
    else:
        sample_users = [int(u) for u in all_test_users]

    sample_hists = [list(bundle.item_split.test_hist[u]) for u in sample_users]
    B_sample = cw.history_matrix(sample_hists, bundle.n_items)

    if sample_users:
        scores = np.asarray(B_sample @ S, dtype=np.float32)
        for r, h in enumerate(sample_hists):
            if h:
                scores[r, h] = -np.inf
        n_items = bundle.n_items
        k_top = min(101, n_items)
        if n_items <= 101:
            topi = np.argsort(-scores, axis=1, kind="stable")[:, :k_top]
        else:
            topi = np.argpartition(-scores, 101, axis=1)[:, :101]
        topv = np.take_along_axis(scores, topi, axis=1)
    else:
        topi = np.empty((0, min(101, bundle.n_items)), dtype=np.int64)
        topv = np.empty((0, min(101, bundle.n_items)), dtype=np.float32)

    contains: dict[int, list[int]] = {}
    for r, h in enumerate(sample_hists):
        for it in set(h):
            contains.setdefault(int(it), []).append(r)

    return ItemEvalContext(
        shrink=float(shrink),
        alpha=float(alpha),
        X_train=X_train,
        counts=counts,
        S=S,
        sample_users=sample_users,
        sample_hists=sample_hists,
        B_sample=B_sample,
        topv=topv,
        topi=topi,
        contains=contains,
    )


def simulate_single_item(
    ctx: ItemEvalContext,
    bundle: SimulatorBundle,
    item_idx: int,
    N: int,
    seed: int = 0,
) -> ItemSimResult:
    """Simulate a single item having N training interactions across sampled test users."""
    title = bundle.movies_by_idx[item_idx]["clean_title"]
    train_df = bundle.item_split.train
    m_users = np.unique(
        train_df.loc[train_df["i"].values == item_idx, "u"].to_numpy(dtype=np.int64)
    )
    n_train_total = int(len(m_users))

    if N <= 0 or n_train_total == 0 or len(ctx.sample_users) == 0:
        return ItemSimResult(
            item_idx=item_idx,
            title=title,
            n_requested=int(N),
            n_effective=0,
            n_train_total=n_train_total,
            hr_at_10=0.0,
            hr_at_100=0.0,
            best_rank=None,
            examples=[],
        )

    n_effective = min(int(N), n_train_total)
    rng = np.random.default_rng(seed)
    keep_users = (
        m_users
        if n_effective == n_train_total
        else rng.choice(m_users, size=n_effective, replace=False)
    )

    co = np.asarray(ctx.X_train[keep_users].sum(axis=0)).ravel().astype(np.float64)
    col = co / (
        ctx.counts ** (1.0 - ctx.alpha) * (float(n_effective) ** ctx.alpha)
        + ctx.shrink
        + 1e-12
    )
    col[item_idx] = 0.0

    item_scores = np.asarray(ctx.B_sample @ col, dtype=np.float64).ravel()
    O = np.where(ctx.topi == item_idx, -np.inf, ctx.topv).astype(np.float64, copy=True)

    k_top = ctx.topi.shape[1]
    for r in ctx.contains.get(item_idx, ()):
        h_clean = [x for x in ctx.sample_hists[r] if x != item_idx]
        item_scores[r] = float(col[h_clean].sum()) if h_clean else 0.0
        row_scores = (
            ctx.S[h_clean].sum(axis=0).astype(np.float64)
            if h_clean
            else np.zeros(bundle.n_items, dtype=np.float64)
        )
        if h_clean:
            row_scores[h_clean] = -np.inf
        row_scores[item_idx] = -np.inf
        if bundle.n_items <= 101:
            row_topi = np.argsort(-row_scores, kind="stable")[:k_top]
        else:
            row_topi = np.argpartition(-row_scores, 101)[:101]
        O[r, :] = row_scores[row_topi]

    ranks = 1 + (O >= item_scores[:, None]).sum(axis=1)
    hr_at_10 = float((ranks <= 10).mean())
    hr_at_100 = float((ranks <= 100).mean())
    hit_mask = ranks <= 100
    best_rank = int(ranks[hit_mask].min()) if hit_mask.any() else None

    examples: list[ItemTestExample] = []
    if best_rank is not None:
        hit_rows = np.flatnonzero(hit_mask)
        hit_rows_sorted = hit_rows[np.argsort(ranks[hit_rows], kind="stable")]
        for r in hit_rows_sorted[:5]:
            h_titles = [
                bundle.movies_by_idx[x]["clean_title"]
                for x in ctx.sample_hists[r]
                if x != item_idx
            ][:3]
            examples.append(
                ItemTestExample(
                    user_idx=ctx.sample_users[r],
                    rank=int(ranks[r]),
                    sample_history=h_titles,
                )
            )

    return ItemSimResult(
        item_idx=item_idx,
        title=title,
        n_requested=int(N),
        n_effective=n_effective,
        n_train_total=n_train_total,
        hr_at_10=hr_at_10,
        hr_at_100=hr_at_100,
        best_rank=best_rank,
        examples=examples,
    )
