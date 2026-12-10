from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import demo_backend as db  # noqa: E402

RATINGS_PATH = ROOT / "data" / "raw" / "ml-1m" / "ratings.dat"
MOVIES_PATH = ROOT / "data" / "raw" / "ml-1m" / "movies.dat"


st.set_page_config(
    page_title="Cold-to-Warm Simulator · ML-1M",
    page_icon="🔥",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat ML-1M & melatih model ItemKNN...")
def get_bundle() -> db.DemoBundle:
    return db.load_demo_bundle(RATINGS_PATH, MOVIES_PATH)


@st.cache_data(show_spinner="Menyiapkan evaluasi Item-Based untuk film ini...")
def get_item_prep_and_curve(_bundle: db.DemoBundle, item_idx: int) -> tuple[dict, pd.DataFrame]:
    prep = _bundle.ibk.prepare(item_idx)
    curve = db.compute_item_curve(_bundle, prep, item_idx)
    return prep, curve


def format_recs_df(bundle: db.DemoBundle, recs: list[dict], highlight_item: int | None = None) -> pd.DataFrame:
    rows = []
    for rank, r in enumerate(recs, 1):
        meta = bundle.movies.loc[r["i"]]
        title = meta["title"]
        if highlight_item is not None and r["i"] == highlight_item:
            title = f"🎯 {title} (TARGET)"
        rows.append(
            {
                "Rank": rank,
                "Judul Film": title,
                "Genre": meta["genres"],
                "Skor": round(r["score"], 4) if r["score"] < 10 else int(r["score"]),
                "Alasan": r["reason"],
            }
        )
    return pd.DataFrame(rows)


def main():
    if not RATINGS_PATH.exists() or not MOVIES_PATH.exists():
        st.error(
            "Dataset ML-1M tidak ditemukan di `data/raw/ml-1m/`. "
            "Pastikan `ratings.dat` dan `movies.dat` tersedia."
        )
        return

    bundle = get_bundle()

    st.title("🔥 Cold-to-Warm Simulator")
    st.caption(
        "Demonstrasi interaktif paper *Recommendation Is a Dish Better Served Warm* "
        "(Gusak dkk., RecSys 2025) pada dataset **MovieLens-1M** dengan model **ItemKNN**."
    )

    with st.sidebar:
        st.header("Konfigurasi Eksperimen")
        st.markdown(
            f"- **Dataset:** MovieLens-1M\n"
            f"- **Users:** {bundle.n_users:,} | **Items:** {bundle.n_items:,}\n"
            f"- **Split:** Global Timepoint (kuantil 0.9)\n"
            f"- **User-Based ItemKNN:** `k=406, shrink=28, α=0.5`\n"
            f"- **Threshold User-Based:** **N = {db.USER_WARM_THRESHOLD}** interaksi\n"
            f"- **Item-Based ItemKNN:** `k=None, shrink=427, α=0.5`\n"
            f"- **Threshold Item-Based:** **N ≥ 512** interaksi"
        )
        st.info(
            "💡 **Pesan Praktis:** Sebelum mencapai threshold (fase dingin), "
            "sistem memakai *fallback* film populer. Begitu melewati threshold "
            "(fase hangat), sistem beralih ke personalisasi ItemKNN."
        )

    tab1, tab2 = st.tabs(["👤 Tab 1: User Baru (User-Based)", "🎬 Tab 2: Film Baru (Item-Based)"])

    # =========================================================================
    # TAB 1: USER-BASED
    # =========================================================================
    with tab1:
        st.subheader("Simulasi User Baru: Dari Dingin ke Hangat")
        st.write(
            f"Tambahkan film yang pernah ditonton satu per satu. Saat jumlah interaksi "
            f"**N < {db.USER_WARM_THRESHOLD}**, sistem memakai **Popularity Fallback**. "
            f"Begitu **N ≥ {db.USER_WARM_THRESHOLD}**, sistem beralih ke **ItemKNN**."
        )

        mode = st.radio(
            "Mode Simulasi:",
            ["Pilih Film Sendiri", "Replay User Test Asli (ML-1M)"],
            horizontal=True,
        )

        movies_sorted = bundle.movies.sort_values("ub_count", ascending=False)
        label_to_idx = dict(zip(movies_sorted["label"], movies_sorted.index))
        all_labels = list(label_to_idx.keys())

        history: list[int] = []
        target_item: int | None = None
        full_exclude: list[int] | None = None

        if mode == "Pilih Film Sendiri":
            if "ub_history" not in st.session_state:
                st.session_state.ub_history = []

            col_sel, col_btn = st.columns([4, 1])
            with col_sel:
                selected_label = st.selectbox(
                    "Cari & pilih film yang pernah ditonton:",
                    all_labels,
                    index=0,
                    key="ub_movie_select",
                )
            with col_btn:
                st.write("")
                st.write("")
                if st.button("➕ Tambah Film", width="stretch"):
                    idx = int(label_to_idx[selected_label])
                    if idx not in st.session_state.ub_history:
                        st.session_state.ub_history.append(idx)

            # Preset persona buttons for quick demo
            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            with p_col1:
                if st.button("🚀 Preset: Sci-Fi", width="stretch"):
                    scifi = bundle.movies[bundle.movies["genres"].str.contains("Sci-Fi", na=False)].sort_values("ub_count", ascending=False).head(4).index.tolist()
                    st.session_state.ub_history = [int(x) for x in scifi]
            with p_col2:
                if st.button("🧸 Preset: Animasi", width="stretch"):
                    anim = bundle.movies[bundle.movies["genres"].str.contains("Animation", na=False)].sort_values("ub_count", ascending=False).head(4).index.tolist()
                    st.session_state.ub_history = [int(x) for x in anim]
            with p_col3:
                if st.button("👻 Preset: Horor", width="stretch"):
                    horror = bundle.movies[bundle.movies["genres"].str.contains("Horror", na=False)].sort_values("ub_count", ascending=False).head(4).index.tolist()
                    st.session_state.ub_history = [int(x) for x in horror]
            with p_col4:
                if st.button("🗑️ Reset Riwayat", width="stretch"):
                    st.session_state.ub_history = []

            history = list(st.session_state.ub_history)

            if history:
                st.markdown("**Riwayat Tontonan Saat Ini:**")
                chip_cols = st.columns(min(len(history), 4))
                for k, item_idx in enumerate(history):
                    with chip_cols[k % 4]:
                        title = bundle.movies.loc[item_idx, "title"]
                        if st.button(f"✕ {title}", key=f"rm_{item_idx}", width="stretch"):
                            st.session_state.ub_history.remove(item_idx)
                            st.rerun()
        else:
            eligible_users = [u for u, h in bundle.sp_ub.test_hist.items() if len(h) >= 8]
            chosen_u = st.selectbox(
                "Pilih Test User (ML-1M):",
                eligible_users[:50],
                format_func=lambda u: f"User #{u} ({len(bundle.sp_ub.test_hist[u])} interaksi historis)",
            )
            full_hist = bundle.sp_ub.test_hist[chosen_u]
            target_item = int(bundle.sp_ub.test_holdout[chosen_u][0])
            max_n = min(16, len(full_hist))
            n_step = st.slider("Jumlah interaksi awal yang diberikan ke sistem (N):", 0, max_n, 2)
            history = list(full_hist[:n_step])
            full_exclude = list(full_hist)

            target_title = bundle.movies.loc[target_item, "title"]
            target_genre = bundle.movies.loc[target_item, "genres"]
            st.info(f"🎯 **Target Film Berikutnya (Ground Truth):** `{target_title}` [{target_genre}]")

            if history:
                watched_titles = [bundle.movies.loc[i, "title"] for i in history]
                st.caption("Riwayat yang terlihat sistem: " + " → ".join(watched_titles))

        # Warmth Indicator
        n_inter = len(history)
        is_warm = n_inter >= db.USER_WARM_THRESHOLD
        st.divider()

        w_col1, w_col2 = st.columns([2, 3])
        with w_col1:
            st.metric("Indikator Kehangatan", f"{n_inter} / {db.USER_WARM_THRESHOLD} interaksi")
            st.progress(min(n_inter / db.USER_WARM_THRESHOLD, 1.0))
        with w_col2:
            if not is_warm:
                st.warning(
                    f"❄️ **Status: DINGIN (N = {n_inter} < {db.USER_WARM_THRESHOLD})** — "
                    "Rekomendasi aktif menggunakan **Popularity Fallback**."
                )
            else:
                st.success(
                    f"🔥 **Status: HANGAT (N = {n_inter} ≥ {db.USER_WARM_THRESHOLD})** — "
                    "Rekomendasi aktif beralih ke **Personalisasi ItemKNN**."
                )

        # Compute both Popularity & ItemKNN
        excl_list = full_exclude if full_exclude is not None else history
        pop_recs = db.recommend_popularity(bundle.pop_order, bundle.pop_counts, excl_list, K=10)
        knn_recs = db.recommend_itemknn(bundle, history, K=10, exclude=excl_list) if history else []

        active_recs = knn_recs if is_warm else pop_recs
        if target_item is not None:
            hit_active = any(r["i"] == target_item for r in active_recs)
            if hit_active:
                st.success("🎯 **HIT@10!** Film target berhasil masuk ke Top-10 rekomendasi aktif.")
            else:
                st.caption("Film target belum masuk ke Top-10 rekomendasi aktif pada N ini.")

        show_compare = st.checkbox("Tampilkan perbandingan Popularity Fallback vs ItemKNN", value=True)

        if show_compare:
            c1, c2 = st.columns(2)
            with c1:
                label_pop = "✅ AKTIF: Popularity Fallback" if not is_warm else "Pembanding: Popularity Fallback"
                st.markdown(f"#### {label_pop}")
                st.dataframe(format_recs_df(bundle, pop_recs, target_item), width="stretch", hide_index=True)
            with c2:
                label_knn = "✅ AKTIF: Personalisasi ItemKNN" if is_warm else "Pembanding: ItemKNN (jika dipaksa saat dingin)"
                st.markdown(f"#### {label_knn}")
                if knn_recs:
                    st.dataframe(format_recs_df(bundle, knn_recs, target_item), width="stretch", hide_index=True)
                else:
                    st.info("Belum ada interaksi (N = 0). ItemKNN tidak bisa menghasilkan skor personalisasi.")
        else:
            active_title = "Personalisasi ItemKNN" if is_warm else "Popularity Fallback"
            st.markdown(f"#### Top-10 Rekomendasi Aktif ({active_title})")
            st.dataframe(format_recs_df(bundle, active_recs, target_item), width="stretch", hide_index=True)

    # =========================================================================
    # TAB 2: ITEM-BASED
    # =========================================================================
    with tab2:
        st.subheader("Simulasi Film Baru: Dari Dingin ke Hangat (Item-Based)")
        st.write(
            "Pilih sebuah film dari katalog, lalu geser jumlah interaksi latih **N** untuk melihat "
            "bagaimana kemiripan item dan peluangnya masuk Top-K rekomendasi user test berubah "
            "menggunakan `ItemBasedItemKNN`."
        )

        ib_candidates = bundle.movies[bundle.movies["ib_count"] >= 100].sort_values("ib_count", ascending=False)
        ib_label_to_idx = dict(zip(ib_candidates["label"], ib_candidates.index))
        ib_labels = list(ib_label_to_idx.keys())

        selected_ib_label = st.selectbox(
            "Pilih film yang disimulasikan sebagai 'film baru':",
            ib_labels,
            index=0,
            key="ib_movie_select",
        )
        item_idx = int(ib_label_to_idx[selected_ib_label])
        max_ib_n = min(512, int(bundle.movies.loc[item_idx, "ib_count"]))
        valid_ns = [n for n in db.ITEM_NS if n <= max_ib_n]

        prep, item_curve = get_item_prep_and_curve(bundle, item_idx)

        n_item = st.select_slider(
            "Jumlah interaksi yang sudah diterima film ini (N):",
            options=valid_ns,
            value=valid_ns[min(3, len(valid_ns) - 1)],
        )

        res = db.evaluate_item_at_n(bundle, prep, item_idx, n_item, seed=0)
        m = res["metrics"]

        # Warmth status for Item-Based
        if n_item < 192:
            st.warning(
                f"❄️ **Film masih sangat dingin (N = {n_item})** — Pada eksperimen ItemKNN tanpa pruning, "
                f"film umumnya baru mulai masuk Top-10 setelah **N ≥ 192** dan mencapai titik *warm* di **N ≥ 512**."
            )
        elif n_item < 512:
            st.info(
                f"🌤️ **Fase Transisi (N = {n_item})** — Kemiripan item mulai terbentuk dan peluang masuk "
                f"Top-10/50/100 mulai meningkat."
            )
        else:
            st.success(
                f"🔥 **Status: HANGAT (N = {n_item} ≥ 512)** — Film sudah memiliki sinyal ko-okurensi yang kuat."
            )

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("HR*@10", f"{m['HR*@10']:.4f}")
        mc2.metric("NDCG*@10", f"{m['NDCG*@10']:.4f}")
        mc3.metric("HR*@50", f"{m['HR*@50']:.4f}")
        mc4.metric("HR*@100", f"{m['HR*@100']:.4f}")

        st.caption(
            f"Dievaluasi pada {res['dist']['total_evals']:,} langkah evaluasi user test "
            f"(successive evaluation). Distribusi posisi film: "
            f"**Top-10:** {res['dist']['Top-10']:.2f}% | "
            f"**Rank 11–50:** {res['dist']['Rank 11–50']:.2f}% | "
            f"**Rank 51–100:** {res['dist']['Rank 51–100']:.2f}% | "
            f"**> 100:** {res['dist']['> 100']:.2f}%."
        )

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown(f"#### Top-10 Film Paling Mirip pada N = {n_item}")
            if res["neighbors"]:
                nb_rows = []
                for r_idx, nb in enumerate(res["neighbors"], 1):
                    meta = bundle.movies.loc[nb["i"]]
                    nb_rows.append(
                        {
                            "Rank": r_idx,
                            "Judul Film": meta["title"],
                            "Genre": meta["genres"],
                            "Similarity": round(nb["sim"], 4),
                        }
                    )
                st.dataframe(pd.DataFrame(nb_rows), width="stretch", hide_index=True)
            else:
                st.info("Belum ada tetangga dengan similarity > 0 pada N ini.")

        with col_right:
            st.markdown("#### Kurva Cold-to-Warm Film Ini (HR*@K vs N)")
            if not item_curve.empty:
                chart_df = item_curve.set_index("N")[["HR*@10", "HR*@50", "HR*@100"]]
                st.line_chart(chart_df)
            else:
                st.info("Data kurva belum tersedia.")


if __name__ == "__main__":
    main()
