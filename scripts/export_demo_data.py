"""Ekspor data untuk demo web (web/public/data/).

Model dan kurva dihitung ulang dari src/coldwarm.py dengan setup yang sama seperti
notebooks/02_ml1m_experiment.ipynb (sel 5, 7, 9, 11).

    python scripts/export_demo_data.py

Isi ekspor:
  meta.json          info dataset, parameter, threshold User-Based
  movies.json        katalog film (judul, tahun, genre, popularitas)
  knn.bin            baris matriks similarity ItemKNN (k=406, shrink=28) dalam format CSR,
                     supaya browser bisa menghitung rekomendasi untuk riwayat apa pun
  user_curve.json    HR@10 / NDCG@10 vs N untuk ItemKNN dan fallback populer, plus rata-rata
                     berapa film Top-12 yang berganti saat satu film ditambahkan ke riwayat
  replay.json        beberapa user test asli (sebagian HIT, sebagian Miss): urutan film yang
                     ditambahkan, film pertama setelah GT, dan peringkatnya di setiap N
  new_films.json     sisi Item-Based: untuk beberapa film yang dipura-purakan baru, metrik
                     HR*@K dan tetangga terdekat di setiap jumlah penonton N (ItemBasedItemKNN)
Selain itu web/tests/fixtures/parity.json berisi contoh riwayat + Top-10 hasil Python,
dipakai `npm test` untuk memastikan hasil di browser sama persis.
"""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import coldwarm as cw  # noqa: E402

DATA = ROOT / "data" / "raw" / "ml-1m"
OUT = ROOT / "web" / "public" / "data"
FIXTURES = ROOT / "web" / "tests" / "fixtures"

# Sama dengan notebook (hasil tuning, results/tuning.csv)
UB_PARAMS = dict(k=406, shrink=28.0, alpha=0.5)
IB_PARAMS = dict(shrink=427.0, alpha=0.5)          # ItemKNN Item-Based, tanpa pruning
IB_NS = cw.DEFAULT_NS + [96, 128, 192, 256, 384, 512]
N_VAL_USERS = 1024
N_REPEATS = 5
K = 10
N_PARITY = 400
K_ROW = 12              # jumlah film di baris Untukmu
CHURN_MAX_N = 20
N_NEW_FILMS = 16
REPLAY_MAX_N = 20
N_REPLAY_HIT, N_REPLAY_MISS = 3, 3
ARTICLES = ("The", "A", "An", "Les", "La", "Le", "Il", "Das", "Der", "Die", "El")


def dump(name: str, obj) -> None:
    path = OUT / name
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  {name:16s} {path.stat().st_size / 1024:8.1f} KB")


def r(x, nd=5):
    return round(float(x), nd)


def split_title(t: str) -> tuple[str, int | None]:
    """'Matrix, The (1999)' -> ('The Matrix', 1999)."""
    t, year = t.strip(), None
    if t.endswith(")") and t[-6:-5] == "(" and t[-5:-1].isdigit():
        year, t = int(t[-5:-1]), t[:-6].strip()
    for art in ARTICLES:
        if t.endswith(f", {art}"):
            t = f"{art} {t[: -len(art) - 2]}"
            break
    return t, year


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for old in ("users.json", "item_curve.json", "item_films.json", "ablation.json"):
        (OUT / old).unlink(missing_ok=True)   # sisa versi demo sebelumnya

    print("Memuat ML-1M, split, latih ItemKNN ...")
    raw = cw.load_ml1m(str(DATA / "ratings.dat"))
    df, n_users, n_items = cw.encode(raw)
    item_ids = pd.factorize(raw["item_id"])[1].to_numpy()
    movies_raw = pd.read_csv(DATA / "movies.dat", sep="::", engine="python",
                             names=["item_id", "title", "genres"], encoding="latin-1").set_index("item_id")

    split = cw.global_timepoint_split(df, q=0.9, include_test_history_in_train=True,
                                      seed=0, n_val_users=N_VAL_USERS)
    X = cw.to_matrix(split.train, n_users, n_items)
    knn = cw.ItemKNN(**UB_PARAMS).fit(X)
    pop = np.asarray(X.sum(axis=0)).ravel().astype(np.int64)
    pop_order = np.argsort(-pop, kind="stable")

    print("Kurva User-Based ...")
    curve = cw.user_based_curve(knn, split, n_items, seed=0, n_repeats=N_REPEATS, filter_full_history=True)

    class Popular:  # fallback: skor = jumlah interaksi di train, sama untuk semua user
        def score(self, H):
            return np.tile(pop.astype(np.float32), (H.shape[0], 1))

    pop_curve = cw.user_based_curve(Popular(), split, n_items, seed=0, n_repeats=1, filter_full_history=True)
    thr_ndcg, _ = cw.detect_threshold(curve.N, curve.NDCG)

    # ---- movies.json
    titles, years = zip(*(split_title(movies_raw.loc[iid, "title"]) for iid in item_ids))
    pop_rank = np.empty(n_items, dtype=np.int64)
    pop_rank[pop_order] = np.arange(1, n_items + 1)
    movies = dict(title=list(titles), year=list(years),
                  genres=[movies_raw.loc[iid, "genres"].split("|") for iid in item_ids],
                  movieId=[int(x) for x in item_ids], pop=pop.tolist(), popRank=pop_rank.tolist())

    # ---- knn.bin: skor kandidat j = sum_h S[h, j] -> simpan baris S per film h (CSR)
    S = knn.S
    cols_l, vals_l, indptr = [], [], [0]
    for h in range(n_items):
        nz = np.flatnonzero(S[h])
        cols_l.append(nz.astype(np.uint16))
        vals_l.append(S[h, nz].astype(np.float32))
        indptr.append(indptr[-1] + len(nz))
    cols, vals = np.concatenate(cols_l), np.concatenate(vals_l)
    indptr = np.asarray(indptr, dtype=np.uint32)
    with open(OUT / "knn.bin", "wb") as f:
        f.write(struct.pack("<4sII", b"KNN1", n_items, len(cols)))
        f.write(indptr.tobytes())
        f.write(vals.tobytes())      # float32, lalu uint16 (alignment aman)
        f.write(cols.tobytes())

    # ---- parity: penjumlahan CSR (float64, urutan riwayat) harus sama dengan ItemKNN.score
    rng = np.random.default_rng(42)
    users = list(split.test_hist)
    parity, mism, ties = [], 0, 0
    for _ in range(N_PARITY):
        L = split.test_hist[users[rng.integers(len(users))]]
        n = int(rng.integers(1, min(40, len(L)) + 1))
        hist = [int(L[j]) for j in sorted(rng.choice(len(L), size=n, replace=False))]
        ref = cw.recommend(knn, [hist], n_items, K)[0].tolist()
        sc = np.zeros(n_items)
        for h in hist:
            sc[cols[indptr[h]:indptr[h + 1]]] += vals[indptr[h]:indptr[h + 1]]
        sc[hist] = -np.inf
        mine = np.argsort(-sc, kind="stable")[:K].tolist()
        if mine != ref:
            same_scores = np.allclose(np.sort(sc[mine]), np.sort(sc[ref]), rtol=1e-5, atol=1e-7)
            ties += same_scores
            mism += not same_scores
        parity.append(dict(history=hist, top10=mine, scores=[float(sc[j]) for j in mine]))
    print(f"  parity CSR vs ItemKNN.score: {N_PARITY - mism - ties}/{N_PARITY} identik, "
          f"{ties} beda urutan karena skor seri, {mism} beda sungguhan")
    (FIXTURES / "parity.json").write_text(json.dumps(parity), encoding="utf-8")

    # ---- churn: berapa film Top-12 yang berganti saat film ke-n ditambahkan (riwayat kronologis)
    print("Perubahan Top-12 per film tambahan ...")
    churn_users = [u for u in split.test_hist if len(split.test_hist[u]) >= CHURN_MAX_N]
    prev = None
    churn = []
    for n in range(1, CHURN_MAX_N + 1):
        tops = cw.recommend(knn, [split.test_hist[u][:n] for u in churn_users], n_items, K_ROW)
        cur = [set(t.tolist()) for t in tops]
        if prev is not None:
            d = np.array([len(c - p) for c, p in zip(cur, prev)])
            churn.append(dict(n=n, mean=r(d.mean(), 3), median=float(np.median(d))))
        prev = cur
    print("  rata-rata: " + ", ".join(f"{c['n'] - 1}->{c['n']}: {c['mean']:.1f}" for c in churn[:6]) + " ...")

    # ---- new_films.json: Item-Based. Penonton film i di data latih dibatasi menjadi N orang,
    # kolom similarity-nya dihitung ulang, lalu diukur HR*@K di user test (successive evaluation).
    print("Item-Based (ItemBasedItemKNN) ...")
    split_ib = cw.global_timepoint_split(df, q=0.9, include_test_history_in_train=False,
                                         seed=0, n_val_users=N_VAL_USERS)
    ibk = cw.ItemBasedItemKNN(split_ib, n_users, n_items, **IB_PARAMS)
    by_item = split_ib.train.groupby("i")["u"].apply(np.asarray).to_dict()
    ib_count = np.array([len(by_item.get(i, ())) for i in range(n_items)])
    cand = np.argsort(-ib_count, kind="stable")
    cand = cand[ib_count[cand] >= 128]           # cukup penonton untuk perjalanan yang menarik
    cand = cand[pop_rank[cand] > 100]            # jangan film yang sangat populer: tidak masuk akal sebagai film baru
    picks = cand[np.unique(np.linspace(0, len(cand) - 1, N_NEW_FILMS).round().astype(int))]
    new_films = []
    for item in map(int, picks):
        prep = ibk.prepare(item)
        rng_i = np.random.default_rng(0)
        steps = []
        for N in IB_NS:
            if N > len(by_item[item]):
                break
            col = ibk.column(item, rng_i.choice(by_item[item], size=N, replace=False))
            m = ibk.metrics(ibk.ranks(prep, col))
            top = np.argsort(-col, kind="stable")[:8]
            steps.append(dict(N=N, HR10=r(m["HR*@10"]), HR100=r(m["HR*@100"]),
                              neighbors=[int(j) for j in top if col[j] > 0]))
        new_films.append(dict(i=item, nTrain=int(len(by_item[item])), steps=steps))
    # ---- replay.json: user test asli. Seperti user_based_curve: N film acak dari riwayat sebelum GT,
    # target = film pertama setelah GT, kandidat tanpa seluruh riwayat user. Di sini N film itu
    # bertingkat (awal dari satu permutasi acak) supaya bisa ditambah satu per satu.
    print("Contoh user asli ...")
    new_set = {f["i"] for f in new_films}

    def csr_scores(hist):
        sc = np.zeros(n_items)
        for h in hist:
            sc[cols[indptr[h]:indptr[h + 1]]] += vals[indptr[h]:indptr[h + 1]]
        return sc

    def rank_of(sc, excl, t):
        ok = np.ones(n_items, bool); ok[excl] = False; ok[t] = False
        return int(1 + (ok & ((sc > sc[t]) | ((sc == sc[t]) & (np.arange(n_items) < t)))).sum())

    hits, misses = [], []
    order_users = sorted(split.test_hist)
    np.random.default_rng(0).shuffle(order_users)
    for u in order_users:
        L = [int(x) for x in split.test_hist[u]]
        gt = int(split.test_holdout[u][0])
        if not (12 <= len(L) <= 40) or gt in new_set or new_set & set(L):
            continue
        perm = np.random.default_rng(u).permutation(len(L))[:REPLAY_MAX_N]
        ranks, clean = [], True
        for N in range(1, len(perm) + 1):
            hist = [L[j] for j in sorted(perm[:N])]          # urutan waktu dipertahankan
            sc = csr_scores(hist)
            ranks.append(rank_of(sc, L, gt))
            sc[L] = -np.inf
            if new_set & set(np.argsort(-sc, kind="stable")[:K_ROW].tolist()):
                clean = False; break                        # film "baru" disembunyikan di app
        if not clean:
            continue
        rec = dict(u=int(u), gt=gt, hist=L, steps=[L[j] for j in perm], ranks=ranks)
        early_miss = ranks[0] > K and ranks[1] > K
        if len(hits) < N_REPLAY_HIT and early_miss and pop_rank[gt] <= 400 and all(x <= K for x in ranks[3:10]):
            hits.append(dict(rec, hit=True))
        elif len(misses) < N_REPLAY_MISS and pop_rank[gt] <= 300 and all(x > K for x in ranks):
            misses.append(dict(rec, hit=False))
        if len(hits) == N_REPLAY_HIT and len(misses) == N_REPLAY_MISS:
            break
    replay = [x for pair in zip(hits, misses) for x in pair]
    for x in replay:
        print(f"  user {x['u']:>5} {'HIT ' if x['hit'] else 'Miss'} target {titles[x['gt']][:30]:<30} peringkat {x['ranks'][:6]}")

    raw_ib = pd.read_csv(ROOT / "results" / "item_based_itemknn_raw.csv")
    agg = cw.aggregate_item_based(raw_ib)
    thr_item, _ = cw.detect_threshold(agg.N, agg["NDCG*@10"])
    first100 = int(agg.loc[agg["HR*@100"] > 0, "N"].iloc[0])
    print(f"  {len(new_films)} film; threshold Item-Based NDCG*@10 = {thr_item}, Top-100 pertama di N = {first100}")

    user_curve = dict(
        Ns=curve.N.tolist(), nUsers=curve.n_users.tolist(),
        knn=dict(HR=[r(x) for x in curve.HR], HR_ci=[r(x) for x in curve.HR_ci],
                 NDCG=[r(x) for x in curve.NDCG], NDCG_ci=[r(x) for x in curve.NDCG_ci]),
        pop=dict(HR=[r(x) for x in pop_curve.HR], NDCG=[r(x) for x in pop_curve.NDCG]),
        threshold=thr_ndcg,
        churn=dict(K=K_ROW, users=len(churn_users), steps=churn),
    )
    meta = dict(
        dataset=dict(name="MovieLens-1M", users=n_users, items=n_items, interactions=int(len(df))),
        gtDate=pd.to_datetime(split.gt_time, unit="s").strftime("%Y-%m-%d"),
        testUsers=len(split.test_hist), ubParams=UB_PARAMS, K=K,
        thresholdUser=thr_ndcg, paperUser="4 ± 1.4",
        thresholdItem=thr_item, paperItem="9 ± 1.8", itemFirstTop100=first100,
        ibEvalSteps=int(len(ibk.row_user)),
    )

    print("Menulis file ...")
    dump("meta.json", meta)
    dump("movies.json", movies)
    print(f"  {'knn.bin':16s} {(OUT / 'knn.bin').stat().st_size / 1024:8.1f} KB")
    dump("user_curve.json", user_curve)
    dump("new_films.json", new_films)
    dump("replay.json", replay)
    print(f"Selesai dalam {time.time() - t0:.0f} detik")
    if mism:
        sys.exit(f"GAGAL: {mism} Top-10 berbeda antara CSR dan ItemKNN.score")


if __name__ == "__main__":
    main()
