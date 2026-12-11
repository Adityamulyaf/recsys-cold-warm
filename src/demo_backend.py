from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import coldwarm as cw

USER_WARM_THRESHOLD = 4
UB_PARAMS = {"k": 406, "shrink": 28.0, "alpha": 0.5}
IB_PARAMS = {"shrink": 427.0, "alpha": 0.5}
ITEM_NS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]


@dataclass
class DemoBundle:
    n_users: int
    n_items: int
    movies: pd.DataFrame          # indexed by internal item id `i`
    sp_ub: cw.Split
    ub_model: cw.ItemKNN
    pop_order: np.ndarray         # item indices sorted by popularity descending
    pop_counts: np.ndarray        # train interaction count per item `i`
    sp_ib: cw.Split
    ibk: cw.ItemBasedItemKNN
    ib_train_users: dict[int, np.ndarray]


def _encode_with_items(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int, np.ndarray]:
    """Encode user_id and item_id identically to cw.encode() while keeping item_id mapping."""
    out = df.copy()
    out["u"], users = pd.factorize(out["user_id"])
    out["i"], items = pd.factorize(out["item_id"])
    return out, len(users), len(items), items.to_numpy()


def load_movie_metadata(movies_path: str | Path, item_ids: np.ndarray) -> pd.DataFrame:
    """Load movies.dat and align it with internal item indices 0..n_items-1."""
    raw_movies = pd.read_csv(
        movies_path,
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["item_id", "title", "genres"],
    )
    base = pd.DataFrame({"i": np.arange(len(item_ids), dtype=np.int64), "item_id": item_ids})
    merged = base.merge(raw_movies, on="item_id", how="left")
    merged["title"] = merged["title"].fillna("Movie #" + merged["item_id"].astype(str))
    merged["genres"] = merged["genres"].fillna("Unknown")
    merged["label"] = merged["title"] + "  [" + merged["genres"] + "]"
    return merged.set_index("i")


def load_demo_bundle(
    ratings_path: str | Path,
    movies_path: str | Path,
) -> DemoBundle:
    """Load ML-1M, run canonical splits, and fit User-Based & Item-Based ItemKNN models."""
    raw = cw.load_ml1m(str(ratings_path))
    df, n_users, n_items, item_ids = _encode_with_items(raw)

    sp_ub = cw.global_timepoint_split(
        df, q=0.9, include_test_history_in_train=True, seed=0, n_val_users=1024
    )
    ub_model = cw.ItemKNN(**UB_PARAMS).fit(cw.to_matrix(sp_ub.train, n_users, n_items))

    ub_counts = np.bincount(sp_ub.train["i"].to_numpy(), minlength=n_items)
    pop_order = np.argsort(-ub_counts, kind="stable")

    sp_ib = cw.global_timepoint_split(
        df, q=0.9, include_test_history_in_train=False, seed=0, n_val_users=1024
    )
    ibk = cw.ItemBasedItemKNN(sp_ib, n_users, n_items, **IB_PARAMS)

    ib_train_grouped = sp_ib.train.groupby("i")["u"].apply(np.asarray).to_dict()
    ib_counts = np.array([len(ib_train_grouped.get(i, ())) for i in range(n_items)], dtype=np.int64)

    movies = load_movie_metadata(movies_path, item_ids)
    movies["ub_count"] = ub_counts
    movies["ib_count"] = ib_counts

    return DemoBundle(
        n_users=n_users,
        n_items=n_items,
        movies=movies,
        sp_ub=sp_ub,
        ub_model=ub_model,
        pop_order=pop_order,
        pop_counts=ub_counts,
        sp_ib=sp_ib,
        ibk=ibk,
        ib_train_users=ib_train_grouped,
    )


def recommend_popularity(
    pop_order: np.ndarray,
    pop_counts: np.ndarray,
    exclude: list[int],
    K: int = 10,
) -> list[dict]:
    """Return Top-K most popular items excluding already-watched items."""
    seen = set(exclude)
    recs = []
    for idx in pop_order:
        i = int(idx)
        if i in seen:
            continue
        recs.append({"i": i, "score": float(pop_counts[i]), "reason": f"{int(pop_counts[i]):,} interaksi di train"})
        if len(recs) >= K:
            break
    return recs


def recommend_itemknn(
    bundle: DemoBundle,
    history: list[int],
    K: int = 10,
    exclude: list[int] | None = None,
) -> list[dict]:
    """Return Top-K ItemKNN recommendations along with top contributing history items."""
    if not history:
        return []
    excl = [exclude] if exclude is not None else None
    top_items = cw.recommend(bundle.ub_model, [history], bundle.n_items, K=K, exclude=excl)[0]
    scores = bundle.ub_model.score(cw.history_matrix([history], bundle.n_items))[0]

    recs = []
    for idx in top_items:
        i = int(idx)
        sc = float(scores[i])
        if sc <= 0:
            reason = "Tidak ada kemiripan positif (skor = 0)"
        else:
            contribs = [(h, float(bundle.ub_model.S[h, i])) for h in history]
            contribs = [(h, c) for h, c in contribs if c > 0]
            contribs.sort(key=lambda x: -x[1])
            top_c = contribs[:2]
            parts = [f"{bundle.movies.loc[h, 'title']} ({c:.3f})" for h, c in top_c]
            reason = "Mirip: " + ", ".join(parts)
        recs.append({"i": i, "score": sc, "reason": reason})
    return recs


def evaluate_item_at_n(
    bundle: DemoBundle,
    prep: dict,
    item: int,
    N: int,
    seed: int = 0,
) -> dict:
    """Evaluate a single item when it only has N training interactions."""
    users = bundle.ib_train_users[item]
    n_eff = min(int(N), len(users))
    rng = np.random.default_rng(seed)
    keep = rng.choice(users, size=n_eff, replace=False)

    col = bundle.ibk.column(item, keep)
    rank = bundle.ibk.ranks(prep, col)
    metrics = bundle.ibk.metrics(rank)

    # Top-10 most similar items to `item` according to learned column
    col_copy = col.copy()
    col_copy[item] = -np.inf
    top_sim_idx = np.argsort(-col_copy)[:10]
    neighbors = [
        {"i": int(j), "sim": float(col_copy[j])}
        for j in top_sim_idx
        if col_copy[j] > 0
    ]

    total_evals = len(rank)
    dist = {
        "Top-10": float((rank <= 10).mean() * 100.0),
        "Rank 11–50": float(((rank > 10) & (rank <= 50)).mean() * 100.0),
        "Rank 51–100": float(((rank > 50) & (rank <= 100)).mean() * 100.0),
        "> 100": float((rank > 100).mean() * 100.0),
        "total_evals": total_evals,
    }

    return {
        "N": n_eff,
        "metrics": metrics,
        "neighbors": neighbors,
        "dist": dist,
    }


def compute_item_curve(
    bundle: DemoBundle,
    prep: dict,
    item: int,
    Ns: list[int] = ITEM_NS,
    seed: int = 0,
) -> pd.DataFrame:
    """Compute HR*@K and NDCG*@K across grid Ns for the selected item."""
    max_n = len(bundle.ib_train_users[item])
    rows = []
    for N in Ns:
        if N > max_n:
            break
        res = evaluate_item_at_n(bundle, prep, item, N, seed=seed)
        rows.append({"N": N, **res["metrics"]})
    return pd.DataFrame(rows)
