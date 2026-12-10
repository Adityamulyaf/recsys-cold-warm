from __future__ import annotations

import os
from pathlib import Path
import random
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from prototype.posters import fetch_posters_batch, resolve_poster_url
from prototype.simulator import (
    ABLATION_PRESETS,
    ItemEvalContext,
    SimulatorBundle,
    build_item_eval_context,
    build_simulator_bundle,
    compute_user_based_curves,
    get_presets,
    load_optional_csv,
    recommend_user_based,
    simulate_single_item,
)
from prototype.styles import (
    GLOBAL_CSS,
    render_hero_card_html,
    render_item_status_html,
    render_movie_card_html,
    render_warmth_meter,
)
from src import coldwarm as cw

DATA_DIR = REPO_ROOT / "data" / "raw"
RESULTS_DIR = REPO_ROOT / "results"
ITEM_N_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 384, 512]

MODEL_OPTIONS = [
    "ItemKNN (k=406, shrink=28)",
    "EASE^R (λ=909.5)",
]


def _fmt_int(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def _is_ease_label(model_label: str) -> bool:
    return "EASE" in model_label.upper()


def _model_short_name(model_label: str) -> str:
    return "EASE^R" if _is_ease_label(model_label) else "ItemKNN"


def _default_threshold_for(model_label: str) -> int:
    return 3 if _is_ease_label(model_label) else 4


def _configure_dark_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="#141414", padding=12)
        .configure_view(stroke="#262626", fill="#141414")
        .configure_axis(
            labelColor="#A3A3A3",
            titleColor="#FFFFFF",
            gridColor="#262626",
            domainColor="#262626",
            tickColor="#262626",
            labelFont="Manrope, sans-serif",
            titleFont="Manrope, sans-serif",
        )
        .configure_title(
            color="#FFFFFF",
            anchor="start",
            font="Manrope, sans-serif",
            fontSize=15,
            subtitleColor="#A3A3A3",
            subtitleFont="Manrope, sans-serif",
        )
        .configure_legend(
            labelColor="#A3A3A3",
            titleColor="#FFFFFF",
            labelFont="Manrope, sans-serif",
            titleFont="Manrope, sans-serif",
        )
    )


@st.cache_resource(
    show_spinner="Memuat dataset MovieLens-1M dan melatih ItemKNN & EASE^R..."
)
def load_bundle() -> SimulatorBundle:
    return build_simulator_bundle(DATA_DIR, auto_download=True)


@st.cache_resource(show_spinner="Menyiapkan konteks evaluasi Item-Based...")
def load_item_ctx(
    _bundle: SimulatorBundle, shrink: float, alpha: float
) -> ItemEvalContext:
    return build_item_eval_context(
        _bundle, shrink=shrink, alpha=alpha, max_users=200, seed=0
    )


@st.cache_resource(show_spinner="Menghitung kurva akurasi HR@10 eksperimen User-Based...")
def load_user_curves(_bundle: SimulatorBundle) -> pd.DataFrame:
    return compute_user_based_curves(
        _bundle, K=10, n_repeats=1, seed=0, filter_full_history=True
    )


def _add_to_history(item_idx: int) -> None:
    hist: list[int] = list(st.session_state.get("user_history", []))
    if item_idx not in hist:
        hist.append(item_idx)
        st.session_state["user_history"] = hist


def _remove_from_history(item_idx: int) -> None:
    hist: list[int] = list(st.session_state.get("user_history", []))
    st.session_state["user_history"] = [x for x in hist if x != item_idx]


def _render_card_grid(
    items,
    is_warm: bool,
    tmdb_key: str | None,
    n_cols: int,
    key_prefix: str,
    start_rank: int = 1,
    poster_map: dict[tuple[str, int | None], str | None] | None = None,
) -> None:
    if not items:
        st.html(
            '<div class="cws-empty-box">Seluruh film yang memenuhi syarat sudah ada di riwayat tontonan Anda.</div>'
        )
        return

    if poster_map is None:
        poster_map = fetch_posters_batch(
            [(it.title, it.year) for it in items], api_key=tmdb_key
        )

    for start in range(0, len(items), n_cols):
        cols = st.columns(n_cols)
        for offset, item in enumerate(items[start : start + n_cols]):
            rank = start_rank + start + offset
            with cols[offset]:
                poster = poster_map.get((item.title, item.year))
                st.html(
                    render_movie_card_html(
                        rank=rank,
                        item=item,
                        is_warm=is_warm,
                        poster_url=poster,
                    )
                )
                if st.button(
                    "+ Tambah ke Riwayat",
                    key=f"{key_prefix}_{item.item_idx}_{rank}",
                    width="stretch",
                ):
                    _add_to_history(item.item_idx)
                    st.rerun()


def _render_user_curve_chart(
    curves_df: pd.DataFrame,
    active_model: str,
    current_n: int,
    exp_threshold: int,
) -> None:
    if curves_df.empty:
        st.html(
            '<div class="cws-empty-box">Kurva eksperimen User-Based tidak tersedia untuk himpunan data saat ini.</div>'
        )
        return

    line = (
        alt.Chart(curves_df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("N:Q", title="Jumlah Interaksi User (N)"),
            y=alt.Y("HR:Q", title="HR@10", axis=alt.Axis(format=".1%")),
            color=alt.Color(
                "model:N",
                title="Model",
                scale=alt.Scale(
                    domain=["ItemKNN", "EASE^R"],
                    range=["#5799EF", "#F5C518"],
                ),
            ),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("N:Q", title="N"),
                alt.Tooltip("HR:Q", title="HR@10", format=".4f"),
                alt.Tooltip("NDCG:Q", title="NDCG@10", format=".4f"),
                alt.Tooltip("n_users:Q", title="User Test"),
            ],
        )
    )

    thresh_df = pd.DataFrame(
        [{"N": exp_threshold, "label": f"Threshold eksperimen (N={exp_threshold})"}]
    )
    thresh_rule = (
        alt.Chart(thresh_df)
        .mark_rule(color="#F5C518", strokeDash=[6, 4], strokeWidth=2)
        .encode(
            x="N:Q",
            tooltip=[alt.Tooltip("label:N", title="Ambang")],
        )
    )

    layers = [line, thresh_rule]

    active_df = curves_df[curves_df["model"] == active_model].copy()
    if not active_df.empty and current_n >= 1:
        nearest_idx = (active_df["N"] - min(current_n, int(active_df["N"].max()))).abs().idxmin()
        highlight_df = active_df.loc[[nearest_idx]].copy()
        highlight_df["status"] = f"Posisi Anda (N={current_n})"
        highlight_pt = (
            alt.Chart(highlight_df)
            .mark_point(size=180, filled=True, color="#FFFFFF", stroke="#F5C518", strokeWidth=2.5)
            .encode(
                x="N:Q",
                y="HR:Q",
                tooltip=[
                    alt.Tooltip("status:N", title="Simulasi"),
                    alt.Tooltip("N:Q", title="Titik kurva N"),
                    alt.Tooltip("HR:Q", title="HR@10", format=".4f"),
                ],
            )
        )
        layers.append(highlight_pt)

    chart = (
        alt.layer(*layers)
        .properties(
            height=300,
            title="Pada N berapa akurasi HR@10 mulai mendatar?",
        )
    )
    st.altair_chart(_configure_dark_chart(chart), theme=None, width="stretch")


def _render_tab_user_based(
    bundle: SimulatorBundle,
    model_label: str,
    threshold: int,
    k_recs: int,
    tmdb_key: str | None,
    curves_df: pd.DataFrame,
    slopes_df: pd.DataFrame | None,
) -> None:
    st.session_state.setdefault("user_history", [])
    model_short = _model_short_name(model_label)
    presets = get_presets(bundle)

    st.html(
        '<h2 class="cws-h2">Mulai tontonan ke berapa rekomendasi personal layak menggantikan daftar film populer?</h2>'
    )

    catalog_indices = [int(i) for i in bundle.popularity_order]
    def _format_movie_opt(idx: int) -> str:
        m = bundle.movies_by_idx[idx]
        yr = f" ({m['year']})" if m["year"] is not None else ""
        return f"{m['clean_title']}{yr} — {m['genres']}"

    sel_col, btn_col = st.columns([4, 1])
    with sel_col:
        chosen_idx = st.selectbox(
            "Cari film dari katalog MovieLens-1M",
            options=catalog_indices,
            format_func=_format_movie_opt,
            key="user_movie_search",
        )
    with btn_col:
        st.write("")
        if st.button("+ Tambah Film", key="add_selected_movie", width="stretch"):
            _add_to_history(int(chosen_idx))
            st.rerun()

    p_cols = st.columns(5)
    preset_names = list(presets.keys())
    for i, pname in enumerate(preset_names):
        with p_cols[i]:
            if st.button(pname, key=f"preset_{i}", width="stretch"):
                st.session_state["user_history"] = list(presets[pname])
                st.rerun()
    with p_cols[3]:
        if st.button("Tambah 1 Acak", key="add_random_movie", width="stretch"):
            seen = set(st.session_state["user_history"])
            pool = [int(x) for x in bundle.popularity_order[:250] if int(x) not in seen]
            if not pool:
                pool = [int(x) for x in bundle.popularity_order if int(x) not in seen]
            if pool:
                _add_to_history(random.choice(pool))
                st.rerun()
    with p_cols[4]:
        if st.button("Reset Riwayat", key="reset_history", width="stretch"):
            st.session_state["user_history"] = []
            st.rerun()

    history: list[int] = list(st.session_state["user_history"])
    if not history:
        st.html(
            '<div class="cws-empty-box">'
            "Belum ada film yang ditonton. Pilih minimal 1 film di kotak pencarian "
            "atau klik salah satu preset di atas untuk melihat transisi dari mode "
            "fallback ke rekomendasi personal."
            "</div>"
        )
    else:
        st.caption("Riwayat tontonan aktif (klik untuk menghapus):")
        for row_start in range(0, len(history), 4):
            chip_cols = st.columns(4)
            for c_idx, item_idx in enumerate(history[row_start : row_start + 4]):
                title = bundle.movies_by_idx[item_idx]["clean_title"]
                with chip_cols[c_idx]:
                    if st.button(
                        f"× {title}",
                        key=f"rm_hist_{item_idx}",
                        width="stretch",
                    ):
                        _remove_from_history(item_idx)
                        st.rerun()

    n_hist = len(history)
    compare_preview = False
    if 0 < n_hist < threshold:
        compare_preview = st.toggle(
            "Bandingkan Personal vs Fallback saat Cold",
            value=False,
            key="compare_cold_personal",
        )

    sim_res = recommend_user_based(
        bundle,
        history_indices=history,
        model_name=model_short,
        threshold=threshold,
        K=k_recs,
        include_preview=compare_preview,
    )

    st.html(render_warmth_meter(sim_res, model_short))

    h2_cls = "cws-h2--warm" if sim_res.mode == "warm" else "cws-h2--cold"
    if sim_res.mode == "cold" and compare_preview and sim_res.personal_preview:
        left_col, right_col = st.columns(2)
        with left_col:
            st.html('<h2 class="cws-h2 cws-h2--cold">Fallback Populer (Aktif)</h2>')
            _render_card_grid(
                sim_res.recommendations,
                is_warm=False,
                tmdb_key=tmdb_key,
                n_cols=2,
                key_prefix="cold_left",
            )
        with right_col:
            st.html(
                f'<h2 class="cws-h2">Pratinjau Personal {model_short} (Belum Aktif)</h2>'
            )
            _render_card_grid(
                sim_res.personal_preview,
                is_warm=True,
                tmdb_key=tmdb_key,
                n_cols=2,
                key_prefix="preview_right",
            )
    else:
        heading = (
            f"Rekomendasi Personal ({model_short})"
            if sim_res.mode == "warm"
            else "Fallback Terpopuler (Belum Dipersonalisasi)"
        )
        st.html(f'<h2 class="cws-h2 {h2_cls}">{heading}</h2>')
        if sim_res.recommendations:
            poster_map = fetch_posters_batch(
                [(it.title, it.year) for it in sim_res.recommendations],
                api_key=tmdb_key,
            )
            top1 = sim_res.recommendations[0]
            st.html(
                render_hero_card_html(
                    item=top1,
                    is_warm=(sim_res.mode == "warm"),
                    model_name=model_short,
                    poster_url=poster_map.get((top1.title, top1.year)),
                )
            )
            hero_btn_col, _ = st.columns([1, 3])
            with hero_btn_col:
                if st.button(
                    f"+ Tambah #{1} ({top1.title}) ke Riwayat",
                    key=f"hero_add_{top1.item_idx}",
                    width="stretch",
                ):
                    _add_to_history(top1.item_idx)
                    st.rerun()
            if len(sim_res.recommendations) > 1:
                _render_card_grid(
                    sim_res.recommendations[1:],
                    is_warm=(sim_res.mode == "warm"),
                    tmdb_key=tmdb_key,
                    n_cols=3,
                    key_prefix="main_grid",
                    start_rank=2,
                    poster_map=poster_map,
                )
        else:
            st.html(
                '<div class="cws-empty-box">Seluruh film yang memenuhi syarat sudah ada di riwayat tontonan Anda.</div>'
            )

    st.html('<h2 class="cws-h2">Konteks Eksperimen User-Based ML-1M</h2>')
    _render_user_curve_chart(
        curves_df,
        active_model=model_short,
        current_n=n_hist,
        exp_threshold=_default_threshold_for(model_label),
    )

    if slopes_df is not None and not slopes_df.empty:
        peak_rows = slopes_df[
            (slopes_df["terbesar_HR"] == "◀") | (slopes_df["terbesar_NDCG"] == "◀")
        ]
        if not peak_rows.empty:
            with st.expander("Ringkasan Slope Kenaikan Terbesar (results/user_based_slopes.csv)"):
                st.dataframe(peak_rows, width="stretch", hide_index=True)


def _render_item_ablation_section(
    ablation_df: pd.DataFrame | None,
    raw_item_df: pd.DataFrame | None,
) -> None:
    st.html('<h2 class="cws-h2">Perbandingan Ablasi Item-Based di MovieLens-1M</h2>')

    has_ablation = (
        ablation_df is not None
        and not ablation_df.empty
        and {"konfigurasi", "HR*@100 di N=64", "HR*@100 di N=512"}.issubset(
            ablation_df.columns
        )
    )
    has_raw = (
        raw_item_df is not None
        and not raw_item_df.empty
        and "HR*@100" in raw_item_df.columns
    )

    if has_ablation:
        melted = ablation_df.melt(
            id_vars=["konfigurasi"],
            value_vars=["HR*@100 di N=64", "HR*@100 di N=512"],
            var_name="Titik Uji",
            value_name="HR*@100",
        )
        bar_chart = (
            alt.Chart(melted)
            .mark_bar()
            .encode(
                x=alt.X("konfigurasi:N", title="Konfigurasi Kemiripan"),
                y=alt.Y("HR*@100:Q", title="HR*@100", axis=alt.Axis(format=".1%")),
                color=alt.Color(
                    "Titik Uji:N",
                    scale=alt.Scale(range=["#5799EF", "#F5C518"]),
                ),
                xOffset="Titik Uji:N",
                tooltip=[
                    "konfigurasi:N",
                    "Titik Uji:N",
                    alt.Tooltip("HR*@100:Q", format=".4f"),
                ],
            )
            .properties(
                height=260,
                title="Bagaimana pengaruh shrink dan alpha terhadap kemunculan film di ML-1M?",
            )
        )
        st.altair_chart(_configure_dark_chart(bar_chart), theme=None, width="stretch")

    if has_raw:
        agg_df = cw.aggregate_item_based(raw_item_df)
        curve_chart = (
            alt.Chart(agg_df)
            .mark_line(point=True, strokeWidth=2.5, color="#F5C518")
            .encode(
                x=alt.X("N:Q", title="Jumlah Interaksi Latih Item (N)"),
                y=alt.Y("HR*@100:Q", title="Rata-rata HR*@100", axis=alt.Axis(format=".1%")),
                tooltip=[
                    alt.Tooltip("N:Q", title="N"),
                    alt.Tooltip("HR*@100:Q", title="HR*@100", format=".4f"),
                    alt.Tooltip("HR*@10:Q", title="HR*@10", format=".4f"),
                    alt.Tooltip("n_items:Q", title="Jumlah Film"),
                ],
            )
            .properties(
                height=260,
                title="Kurva rata-rata HR*@100 terhadap N pada ItemKNN hasil tuning (shrink=427, alpha=0.5)",
            )
        )
        st.altair_chart(_configure_dark_chart(curve_chart), theme=None, width="stretch")

    if not has_ablation and not has_raw:
        st.html(
            '<div class="cws-empty-box">'
            "File opsional <code>results/item_based_ablation.csv</code> dan "
            "<code>results/item_based_itemknn_raw.csv</code> belum tersedia. "
            "Simulasi interaktif 1-film di atas tetap berjalan penuh."
            "</div>"
        )

    if ablation_df is not None and not ablation_df.empty:
        st.caption(
            "Temuan ablasi: hingga N = 64 semua varian cosine mendekati 0, "
            "sedangkan asymmetric cosine (α = 1.0) membalik pola kemunculan film."
        )
        st.dataframe(ablation_df, width="stretch", hide_index=True)


def _render_tab_item_based(
    bundle: SimulatorBundle,
    ablation_df: pd.DataFrame | None,
    raw_item_df: pd.DataFrame | None,
) -> None:
    st.html(
        '<h2 class="cws-h2">Butuh berapa penonton di data latih sampai sebuah film baru mulai muncul di rekomendasi, dan bagaimana pengaruh rumus kemiripan?</h2>'
    )

    eligible = [
        idx
        for idx in range(bundle.n_items)
        if int(bundle.item_train_counts[idx]) >= 200
    ]
    if not eligible:
        eligible = [
            idx
            for idx in range(bundle.n_items)
            if int(bundle.item_train_counts[idx]) > 0
        ]
    eligible.sort(key=lambda idx: int(bundle.item_train_counts[idx]), reverse=True)

    if not eligible:
        st.html(
            '<div class="cws-empty-box">Tidak ada film dengan interaksi di split latih Item-Based.</div>'
        )
        return

    def _fmt_item_test(idx: int) -> str:
        m = bundle.movies_by_idx[idx]
        yr = f" ({m['year']})" if m["year"] is not None else ""
        cnt = _fmt_int(int(bundle.item_train_counts[idx]))
        return f"{m['clean_title']}{yr} — {cnt} interaksi latih"

    ctrl_left, ctrl_right = st.columns([3, 2])
    with ctrl_left:
        selected_item_idx = st.selectbox(
            "Pilih Film Uji (>= 200 interaksi latih)",
            options=eligible,
            format_func=_fmt_item_test,
            key="item_sim_movie",
        )
        max_train = int(bundle.item_train_counts[selected_item_idx])
        valid_ns = [n for n in ITEM_N_GRID if n <= max_train]
        if not valid_ns:
            valid_ns = [max(1, max_train)]
        if len(valid_ns) == 1:
            selected_n = valid_ns[0]
            st.caption(
                f"Jumlah Interaksi Latih (N): {selected_n} (hanya 1 opsi tersedia)"
            )
        else:
            default_n = 128 if 128 in valid_ns else valid_ns[len(valid_ns) // 2]
            selected_n = st.select_slider(
                "Jumlah Interaksi Latih (N)",
                options=valid_ns,
                value=default_n,
                key="item_sim_n",
            )

    with ctrl_right:
        preset_name = st.radio(
            "Preset Ablasi Rumus Kemiripan",
            options=list(ABLATION_PRESETS.keys()),
            key="item_ablation_preset",
        )

    params = ABLATION_PRESETS[preset_name]
    ctx = load_item_ctx(bundle, shrink=params["shrink"], alpha=params["alpha"])
    item_res = simulate_single_item(
        ctx, bundle, item_idx=int(selected_item_idx), N=int(selected_n), seed=0
    )
    selected_meta = bundle.movies_by_idx[int(selected_item_idx)]
    item_poster = resolve_poster_url(
        selected_meta["clean_title"],
        selected_meta["year"],
        api_key=os.environ.get("TMDB_API_KEY", "").strip() or None,
    )

    st.html(render_item_status_html(item_res, poster_url=item_poster))

    st.html('<h2 class="cws-h2">Contoh User Test yang Menerima Rekomendasi Film Ini</h2>')
    if item_res.hr_at_100 == 0.0 or not item_res.examples:
        st.html(
            '<div class="cws-empty-box">'
            f"Pada N = {item_res.n_effective} interaksi latih, film ini belum berhasil "
            f"masuk Top-100 untuk {len(ctx.sample_users)} user test sampel (HR*@100 = 0.00%). "
            "Geser slider ke kanan (N ≥ 128) atau ubah preset ke Asymmetric Cosine untuk melihat perubahannya."
            "</div>"
        )
    else:
        ex_rows = [
            {
                "User Test": f"User #{ex.user_idx}",
                "Peringkat Film": f"#{ex.rank}",
                "Contoh Riwayat Tontonan": ", ".join(ex.sample_history)
                if ex.sample_history
                else "—",
            }
            for ex in item_res.examples
        ]
        st.dataframe(pd.DataFrame(ex_rows), width="stretch", hide_index=True)

    _render_item_ablation_section(ablation_df, raw_item_df)


def main() -> None:
    st.set_page_config(
        page_title="Cold-to-Warm Simulator",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.html(f"<style>{GLOBAL_CSS}</style>")

    try:
        bundle = load_bundle()
    except FileNotFoundError as exc:
        st.error(
            f"Gagal memuat dataset MovieLens-1M: {exc} "
            "Letakkan ml-1m.zip atau folder ml-1m/ di dalam direktori data/raw/."
        )
        st.stop()
        return

    with st.sidebar:
        st.header("Pengaturan Simulator")
        selected_model = st.radio(
            "Model Rekomendasi",
            options=MODEL_OPTIONS,
            index=0,
            key="sidebar_model",
        )
        if st.session_state.get("prev_sidebar_model") != selected_model:
            st.session_state["user_threshold"] = _default_threshold_for(selected_model)
            st.session_state["prev_sidebar_model"] = selected_model

        threshold = st.slider(
            "Threshold User (N_warm)",
            min_value=1,
            max_value=15,
            key="user_threshold",
        )
        k_recs = st.slider(
            "Jumlah Rekomendasi (K)",
            min_value=5,
            max_value=20,
            value=10,
            key="sidebar_k",
        )
        effective_tmdb_key = os.environ.get("TMDB_API_KEY", "").strip() or None

        st.subheader("Info Dataset & Eksperimen")
        st.html(
            '<div class="cws-sidebar-stats">'
            f'<div class="cws-sidebar-stat-row"><span class="cws-sidebar-stat-label">Total User</span><span class="cws-mono cws-sidebar-stat-val">{_fmt_int(bundle.n_users)}</span></div>'
            f'<div class="cws-sidebar-stat-row"><span class="cws-sidebar-stat-label">Total Film</span><span class="cws-mono cws-sidebar-stat-val">{_fmt_int(bundle.n_items)}</span></div>'
            f'<div class="cws-sidebar-stat-row"><span class="cws-sidebar-stat-label">User Test (GT 0.9)</span><span class="cws-mono cws-sidebar-stat-val">{_fmt_int(len(bundle.user_split.test_hist))}</span></div>'
            f'<div class="cws-sidebar-stat-row"><span class="cws-sidebar-stat-label">User Validasi</span><span class="cws-mono cws-sidebar-stat-val">{_fmt_int(len(bundle.user_split.val_hist))}</span></div>'
            f'<div class="cws-sidebar-stat-row"><span class="cws-sidebar-stat-label">Interaksi Latih</span><span class="cws-mono cws-sidebar-stat-val">{_fmt_int(len(bundle.user_split.train))}</span></div>'
            "</div>"
        )

    st.html(
        '<header class="cws-header">'
        '<div>'
        '<h1 class="cws-h1">Cold-to-Warm <span class="cws-h1-accent">Simulator</span></h1>'
        '<p class="cws-subtitle">'
        "Simulasi interaktif transisi cold-to-warm pada MovieLens-1M untuk memahami kapan "
        "rekomendasi personal mengungguli daftar populer dan kapan film baru mulai muncul."
        "</p>"
        "</div>"
        "</header>"
    )

    curves_df = load_user_curves(bundle)
    slopes_df = load_optional_csv(RESULTS_DIR / "user_based_slopes.csv")
    ablation_df = load_optional_csv(RESULTS_DIR / "item_based_ablation.csv")
    raw_item_df = load_optional_csv(RESULTS_DIR / "item_based_itemknn_raw.csv")

    tab_user, tab_item = st.tabs(["Simulasi User Baru", "Simulasi Film Baru"])
    with tab_user:
        _render_tab_user_based(
            bundle=bundle,
            model_label=selected_model,
            threshold=int(threshold),
            k_recs=int(k_recs),
            tmdb_key=effective_tmdb_key,
            curves_df=curves_df,
            slopes_df=slopes_df,
        )
    with tab_item:
        _render_tab_item_based(
            bundle=bundle,
            ablation_df=ablation_df,
            raw_item_df=raw_item_df,
        )


if __name__ == "__main__" or st.runtime.exists():
    main()
