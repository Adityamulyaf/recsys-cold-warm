from __future__ import annotations

from pathlib import Path
import re
from unittest.mock import MagicMock
import zipfile

import numpy as np
import pandas as pd
import pytest

from prototype.posters import fetch_poster_url, normalize_query_title
from prototype.simulator import (
    ABLATION_PRESETS,
    RecommendationItem,
    UserSimResult,
    build_bundle_from_dataframes,
    build_item_eval_context,
    compute_user_based_curves,
    get_presets,
    load_ml1m_sources,
    load_optional_csv,
    parse_movie_title,
    recommend_user_based,
    simulate_single_item,
)
from prototype.styles import (
    GLOBAL_CSS,
    render_item_status_html,
    render_movie_card_html,
    render_warmth_meter,
)


def test_parse_movie_title_handles_nested_parens():
    title, year = parse_movie_title(
        "City of Lost Children, The (Cité des enfants perdus, La) (1995)"
    )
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
        zf.writestr(
            "ml-1m/movies.dat",
            "10::Toy Story (1995)::Animation|Comedy\n20::Heat (1995)::Action\n",
        )
    ratings, movies = load_ml1m_sources(tmp_path)
    assert list(ratings.columns) == ["user_id", "item_id", "timestamp"]
    assert len(ratings) == 3
    assert set(movies["clean_title"]) == {"Toy Story", "Heat"}
    assert set(movies["year"]) == {1995}
    assert set(movies["primary_genre"]) == {"Animation", "Action"}


def test_load_ml1m_sources_prefers_extracted_folder_over_zip(tmp_path: Path):
    folder = tmp_path / "ml-1m"
    folder.mkdir()
    (folder / "ratings.dat").write_text("1::10::5::100\n", encoding="latin-1")
    (folder / "movies.dat").write_text(
        "10::Folder Film (1998)::Drama|Thriller\n", encoding="latin-1"
    )
    with zipfile.ZipFile(tmp_path / "ml-1m.zip", "w") as zf:
        zf.writestr("ml-1m/ratings.dat", "1::10::5::100\n2::10::4::200\n")
        zf.writestr("ml-1m/movies.dat", "10::Zip Film (1995)::Comedy\n")

    ratings, movies = load_ml1m_sources(tmp_path)
    assert len(ratings) == 1
    assert movies.iloc[0]["clean_title"] == "Folder Film"
    assert movies.iloc[0]["year"] == 1998
    assert movies.iloc[0]["primary_genre"] == "Drama"


def test_load_ml1m_sources_reads_latin1_nested_parens(tmp_path: Path):
    with zipfile.ZipFile(tmp_path / "ml-1m.zip", "w") as zf:
        zf.writestr("ml-1m/ratings.dat", "1::73::5::100\n")
        zf.writestr(
            "ml-1m/movies.dat",
            "73::Misérables, Les (1995)::Drama|Musical\n".encode("latin-1"),
        )
    _, movies = load_ml1m_sources(tmp_path)
    assert movies.iloc[0]["clean_title"] == "Misérables, Les"
    assert movies.iloc[0]["year"] == 1995


def test_load_ml1m_sources_raises_helpful_error_when_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="ml-1m.zip"):
        load_ml1m_sources(tmp_path)


def test_load_optional_csv_returns_none_when_missing(tmp_path: Path):
    assert load_optional_csv(tmp_path / "missing.csv") is None


def test_load_optional_csv_reads_existing_file(tmp_path: Path):
    csv_path = tmp_path / "ok.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    df = load_optional_csv(csv_path)
    assert df is not None
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 1


def _mini_dataframes():
    ratings = pd.DataFrame(
        [
            (1, 10, 1),
            (1, 20, 2),
            (1, 30, 3),
            (1, 40, 4),
            (2, 10, 5),
            (2, 20, 6),
            (2, 30, 7),
            (3, 20, 8),
            (3, 30, 9),
            (3, 50, 10),
            (4, 40, 11),
            (4, 50, 12),
            (4, 60, 13),
            (5, 10, 14),
            (5, 20, 15),
            (5, 40, 16),
            (5, 30, 30),
            (5, 50, 32),
            (6, 10, 17),
            (6, 60, 18),
            (6, 20, 19),
            (6, 40, 31),
        ],
        columns=["user_id", "item_id", "timestamp"],
    )
    movies = pd.DataFrame(
        [
            (10, "Film A (1995)", "Sci-Fi"),
            (20, "Film B (1996)", "Sci-Fi"),
            (30, "Film C (1997)", "Action"),
            (40, "Film D (1998)", "Drama"),
            (50, "Film E (1999)", "Comedy"),
            (60, "Film F (2000)", "Drama"),
        ],
        columns=["item_id", "raw_title", "genres"],
    )
    return ratings, movies


def test_user_based_empty_history_returns_cold_popular_fallback():
    bundle = build_bundle_from_dataframes(
        *_mini_dataframes(),
        itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5},
        ease_lam=10.0,
    )
    res = recommend_user_based(bundle, [], model_name="ItemKNN", threshold=3, K=3)
    assert res.mode == "cold"
    assert res.n_interactions == 0
    assert len(res.recommendations) == 3
    pops = [r.popularity for r in res.recommendations]
    assert pops == sorted(pops, reverse=True)


def test_user_based_switches_to_warm_at_threshold_and_filters_seen():
    bundle = build_bundle_from_dataframes(
        *_mini_dataframes(),
        itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5},
        ease_lam=10.0,
    )
    hist = [
        bundle.item_id_to_idx[10],
        bundle.item_id_to_idx[20],
        bundle.item_id_to_idx[40],
    ]
    res = recommend_user_based(bundle, hist, model_name="ItemKNN", threshold=3, K=2)
    assert res.mode == "warm"
    rec_indices = [r.item_idx for r in res.recommendations]
    assert set(rec_indices).isdisjoint(set(hist))
    assert len(res.recommendations[0].reasons) >= 1


def test_user_based_cold_with_preview_populates_personal_preview():
    bundle = build_bundle_from_dataframes(
        *_mini_dataframes(),
        itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5},
        ease_lam=10.0,
    )
    hist = [bundle.item_id_to_idx[10]]
    res = recommend_user_based(
        bundle, hist, model_name="EASE^R", threshold=3, K=2, include_preview=True
    )
    assert res.mode == "cold"
    assert len(res.personal_preview) == 2
    assert all(r.item_idx not in hist for r in res.personal_preview)
    assert all(r.reasons == [] for r in res.personal_preview)


def test_user_based_handles_k_ge_n_items_and_all_popular_watched():
    bundle = build_bundle_from_dataframes(
        *_mini_dataframes(),
        itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5},
        ease_lam=10.0,
    )
    top_popular = list(bundle.popularity_order[:4])
    res_cold = recommend_user_based(
        bundle, top_popular, model_name="ItemKNN", threshold=10, K=20
    )
    assert res_cold.mode == "cold"
    assert len(res_cold.recommendations) == bundle.n_items - 4
    assert set(r.item_idx for r in res_cold.recommendations).isdisjoint(top_popular)

    res_warm = recommend_user_based(
        bundle, top_popular, model_name="ItemKNN", threshold=3, K=20
    )
    assert res_warm.mode == "warm"
    assert len(res_warm.recommendations) == bundle.n_items - 4
    assert set(r.item_idx for r in res_warm.recommendations).isdisjoint(top_popular)


def test_user_based_deduplicates_history_and_computes_curves():
    bundle = build_bundle_from_dataframes(
        *_mini_dataframes(),
        itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5},
        ease_lam=10.0,
    )
    idx_10 = bundle.item_id_to_idx[10]
    res = recommend_user_based(
        bundle, [idx_10, idx_10, idx_10], model_name="ItemKNN", threshold=3, K=3
    )
    assert res.n_interactions == 1
    assert res.mode == "cold"
    assert isinstance(get_presets(bundle), dict)
    curves = compute_user_based_curves(bundle, K=3, n_repeats=1)
    assert set(curves["model"]) == {"ItemKNN", "EASE^R"}
    assert {"N", "HR", "NDCG"}.issubset(curves.columns)


def test_ablation_presets_match_experiment_configs():
    assert len(ABLATION_PRESETS) == 3
    vals = list(ABLATION_PRESETS.values())
    assert {"shrink": 427.0, "alpha": 0.5} in vals
    assert {"shrink": 0.0, "alpha": 0.5} in vals
    assert {"shrink": 0.0, "alpha": 1.0} in vals


def test_simulate_single_item_clamps_n_and_returns_valid_metrics():
    bundle = build_bundle_from_dataframes(
        *_mini_dataframes(),
        itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5},
        ease_lam=10.0,
    )
    ctx = build_item_eval_context(bundle, shrink=0.0, alpha=0.5, max_users=10, seed=0)
    item_b = bundle.item_id_to_idx[20]
    res = simulate_single_item(ctx, bundle, item_idx=item_b, N=999, seed=0)
    assert res.n_effective == res.n_train_total
    assert 0.0 <= res.hr_at_10 <= 1.0
    assert 0.0 <= res.hr_at_100 <= 1.0
    if res.hr_at_100 > 0:
        assert res.best_rank is not None and 1 <= res.best_rank <= 100
        assert len(res.examples) >= 1
        assert all(ex.rank <= 100 for ex in res.examples)
    else:
        assert res.best_rank is None
        assert res.examples == []


def test_simulate_single_item_handles_zero_n_and_zero_hits():
    bundle = build_bundle_from_dataframes(
        *_mini_dataframes(),
        itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5},
        ease_lam=10.0,
    )
    ctx = build_item_eval_context(bundle, shrink=0.0, alpha=0.5, max_users=10, seed=0)
    item_b = bundle.item_id_to_idx[20]
    res_zero = simulate_single_item(ctx, bundle, item_idx=item_b, N=0, seed=0)
    assert res_zero.n_effective == 0
    assert res_zero.hr_at_100 == 0.0
    assert res_zero.best_rank is None
    assert res_zero.examples == []

    # Very large shrink pushes item score to ~0, testing zero-hit path if unranked
    ctx_high = build_item_eval_context(
        bundle, shrink=1e9, alpha=0.5, max_users=10, seed=0
    )
    res_high = simulate_single_item(ctx_high, bundle, item_idx=item_b, N=1, seed=0)
    assert 0.0 <= res_high.hr_at_100 <= 1.0
    if res_high.hr_at_100 == 0.0:
        assert res_high.best_rank is None
        assert res_high.examples == []


EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def test_normalize_query_title_moves_trailing_article():
    assert normalize_query_title("Matrix, The") == "The Matrix"
    assert (
        normalize_query_title("Silence of the Lambs, The")
        == "The Silence of the Lambs"
    )
    assert normalize_query_title("American President, The") == "The American President"
    assert normalize_query_title("Christmas Story, A") == "A Christmas Story"
    assert normalize_query_title("American Tail, An") == "An American Tail"
    assert normalize_query_title("Toy Story") == "Toy Story"


def test_fetch_poster_url_returns_none_without_api_key():
    assert fetch_poster_url("Toy Story", 1995, api_key=None) is None
    assert fetch_poster_url("Toy Story", 1995, api_key="") is None
    assert fetch_poster_url("Toy Story", 1995, api_key="   ") is None


def test_fetch_poster_url_handles_timeout_and_success(monkeypatch):
    import requests

    def _boom(*args, **kwargs):
        raise requests.Timeout("timed out")

    monkeypatch.setattr(requests, "get", _boom)
    assert fetch_poster_url("Timeout Film", 1995, api_key="fake-v3-key") is None

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "results": [{"backdrop_path": "/back123.jpg", "poster_path": "/post123.jpg"}]
    }
    monkeypatch.setattr(requests, "get", lambda *a, **kw: mock_resp)
    url = fetch_poster_url("Success Film", 1999, api_key="fake-v3-key-2")
    assert url == "https://image.tmdb.org/t/p/w500/back123.jpg"


def test_ui_html_has_no_decorative_emoji_and_supports_poster_or_fallback():
    item = RecommendationItem(
        0, 1, "Toy Story", 1995, "Animation|Comedy", "Animation", 1.42, 1500, ["Aladdin"]
    )
    res = UserSimResult(
        mode="warm",
        n_interactions=4,
        threshold=4,
        recommendations=[item],
        personal_preview=[],
    )
    meter = render_warmth_meter(res, "ItemKNN")
    card_fallback = render_movie_card_html(1, item, is_warm=True, poster_url=None)
    card_poster = render_movie_card_html(
        5, item, is_warm=True, poster_url="https://image.tmdb.org/t/p/w500/abc.jpg"
    )
    assert not EMOJI_RE.search(meter)
    assert not EMOJI_RE.search(card_fallback)
    assert not EMOJI_RE.search(card_poster)
    assert not EMOJI_RE.search(GLOBAL_CSS)
    assert "WARM" in meter and "4 / 4" in meter
    assert (
        "Toy Story" in card_fallback
        and "Aladdin" in card_fallback
        and "1995" in card_fallback
    )
    assert "<img" in card_poster and "https://image.tmdb.org/t/p/w500/abc.jpg" in card_poster
    assert 'loading="lazy"' in card_poster
    assert 'loading="lazy"' not in render_movie_card_html(
        1, item, is_warm=True, poster_url="https://image.tmdb.org/t/p/w500/top.jpg"
    )


def test_ui_html_escapes_titles_and_renders_item_status():
    xss_item = RecommendationItem(
        0,
        1,
        '<script>alert("x")</script>',
        1995,
        "Drama",
        "Drama",
        0.9,
        42,
        ["<b>Reason</b>"],
    )
    card_html = render_movie_card_html(1, xss_item, is_warm=True, poster_url=None)
    assert "<script>" not in card_html
    assert "&lt;script&gt;" in card_html
    assert "<b>Reason</b>" not in card_html
    assert "&lt;b&gt;Reason&lt;/b&gt;" in card_html

    bundle = build_bundle_from_dataframes(
        *_mini_dataframes(),
        itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5},
        ease_lam=10.0,
    )
    ctx = build_item_eval_context(bundle, shrink=0.0, alpha=0.5, max_users=10, seed=0)
    sim_res = simulate_single_item(ctx, bundle, bundle.item_id_to_idx[20], N=2, seed=0)
    status_html = render_item_status_html(sim_res)
    assert not EMOJI_RE.search(status_html)
    assert "HR*@100" in status_html


def test_fetch_poster_url_supports_v4_bearer_and_handles_http_errors(monkeypatch):
    import requests

    captured = {}

    def _ok_bearer(url, params=None, headers=None, timeout=None):
        captured["headers"] = headers
        captured["params"] = params
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "results": [{"backdrop_path": None, "poster_path": "/only_poster.jpg"}]
        }
        return resp

    monkeypatch.setattr(requests, "get", _ok_bearer)
    v4_token = "eyJhbGciOiJIUzI1NiJ9." + ("x" * 30)
    url = fetch_poster_url("Bearer Film", 2001, api_key=v4_token)
    assert url == "https://image.tmdb.org/t/p/w500/only_poster.jpg"
    assert captured["headers"]["Authorization"] == f"Bearer {v4_token}"
    assert "api_key" not in captured["params"]


def test_public_poster_fetcher_and_hero_card(monkeypatch):
    import requests
    from prototype.posters import fetch_public_poster_url, resolve_poster_url
    from prototype.styles import render_hero_card_html

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "d": [
            {
                "l": "The Matrix",
                "y": 1999,
                "i": {"imageUrl": "https://m.media-amazon.com/images/M/abc._V1_.jpg"},
            }
        ]
    }
    monkeypatch.setattr(requests, "get", lambda *a, **kw: mock_resp)

    url = fetch_public_poster_url("Matrix, The", 1999, use_disk_cache=False)
    assert url == "https://m.media-amazon.com/images/M/abc._V1_UX600_.jpg"
    assert resolve_poster_url("Matrix, The", 1999, api_key=None) == url

    item = RecommendationItem(
        0, 2571, "Matrix, The", 1999, "Action|Sci-Fi|Thriller", "Action", 1.85, 2590, ["Star Wars"]
    )
    hero_html = render_hero_card_html(item, is_warm=True, model_name="ItemKNN", poster_url=url)
    assert not EMOJI_RE.search(hero_html)
    assert "TOP 10 · #1" in hero_html
    assert "https://m.media-amazon.com/images/M/abc._V1_UX600_.jpg" in hero_html
    assert "Star Wars" in hero_html

    def _http_err(*args, **kwargs):
        resp = MagicMock()
        resp.raise_for_status.side_effect = requests.HTTPError("429 Too Many Requests")
        return resp

    monkeypatch.setattr(requests, "get", _http_err)
    assert fetch_poster_url("Rate Limited Film", 2002, api_key="short-v3-key") is None


def test_simulate_single_item_excludes_target_from_test_user_history():
    bundle = build_bundle_from_dataframes(
        *_mini_dataframes(),
        itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5},
        ease_lam=10.0,
    )
    ctx = build_item_eval_context(bundle, shrink=0.0, alpha=0.5, max_users=10, seed=0)
    item_a = bundle.item_id_to_idx[10]
    assert item_a in ctx.contains
    res = simulate_single_item(ctx, bundle, item_idx=item_a, N=2, seed=0)
    for ex in res.examples:
        assert "Film A" not in ex.sample_history


def test_app_module_imports_cleanly_and_contains_no_emojis():
    import prototype.app as app_mod

    assert app_mod._default_threshold_for("ItemKNN (k=406, shrink=28)") == 4
    assert app_mod._default_threshold_for("EASE^R (λ=909.5)") == 3

    for rel in ["simulator.py", "posters.py", "styles.py", "app.py"]:
        src_text = (Path(__file__).resolve().parents[1] / rel).read_text(encoding="utf-8")
        assert not EMOJI_RE.search(src_text), f"Unexpected emoji/dingbat in {rel}"


def test_global_css_imports_manrope_and_dm_mono_without_link_tags():
    css_stripped = GLOBAL_CSS.lstrip()
    assert css_stripped.startswith("@import url("), (
        "GLOBAL_CSS must start with @import url(...) before :root so Google Fonts load inside <style>"
    )
    import_line = css_stripped.splitlines()[0]
    assert "fonts.googleapis.com/css2" in import_line
    assert "Manrope" in import_line
    assert "DM+Mono" in import_line
    assert "font-size-adjust: from-font;" in GLOBAL_CSS

    app_src = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert "FONTS_LINK_HTML" not in app_src
    assert "<link" not in app_src


def test_render_item_ablation_section_renders_both_ablation_bar_and_raw_curve(monkeypatch):
    import prototype.app as app_mod

    ablation_df = pd.DataFrame(
        [
            {
                "konfigurasi": "hasil tuning",
                "shrink": 427,
                "alpha": 0.5,
                "HR*@100 di N=64": 0.0,
                "HR*@100 di N=512": 0.25,
            },
            {
                "konfigurasi": "asymmetric alpha=1, shrink 0",
                "shrink": 0,
                "alpha": 1.0,
                "HR*@100 di N=64": 0.01,
                "HR*@100 di N=512": 0.0,
            },
        ]
    )
    raw_item_df = pd.DataFrame(
        [
            {
                "item": 1,
                "N": 64,
                "n_train": 300,
                "HR*@1": 0.0,
                "NDCG*@1": 0.0,
                "HR*@5": 0.0,
                "NDCG*@5": 0.0,
                "HR*@10": 0.0,
                "NDCG*@10": 0.0,
                "HR*@50": 0.0,
                "NDCG*@50": 0.0,
                "HR*@100": 0.02,
                "NDCG*@100": 0.01,
            },
            {
                "item": 1,
                "N": 512,
                "n_train": 600,
                "HR*@1": 0.0,
                "NDCG*@1": 0.0,
                "HR*@5": 0.0,
                "NDCG*@5": 0.0,
                "HR*@10": 0.01,
                "NDCG*@10": 0.005,
                "HR*@50": 0.05,
                "NDCG*@50": 0.02,
                "HR*@100": 0.25,
                "NDCG*@100": 0.08,
            },
        ]
    )

    charts: list = []
    html_calls: list[str] = []
    df_calls: list[pd.DataFrame] = []
    captions: list[str] = []

    monkeypatch.setattr(app_mod.st, "altair_chart", lambda c, **kw: charts.append(c))
    monkeypatch.setattr(app_mod.st, "html", lambda body, **kw: html_calls.append(str(body)))
    monkeypatch.setattr(app_mod.st, "dataframe", lambda df, **kw: df_calls.append(df))
    monkeypatch.setattr(app_mod.st, "caption", lambda txt, **kw: captions.append(str(txt)))

    # Both DataFrames present: must render BOTH charts (not shadowed by elif)
    app_mod._render_item_ablation_section(ablation_df, raw_item_df)
    assert len(charts) == 2
    titles = [c.to_dict().get("title") for c in charts]
    assert "Bagaimana pengaruh shrink dan alpha terhadap kemunculan film di ML-1M?" in titles
    assert (
        "Kurva rata-rata HR*@100 terhadap N pada ItemKNN hasil tuning (shrink=427, alpha=0.5)"
        in titles
    )
    assert len(df_calls) == 1
    assert not any(EMOJI_RE.search(str(t)) for t in titles)

    # Empty state when both are missing
    charts.clear()
    html_calls.clear()
    df_calls.clear()
    app_mod._render_item_ablation_section(None, None)
    assert len(charts) == 0
    assert len(df_calls) == 0
    assert any("cws-empty-box" in h for h in html_calls)


def test_tab_item_based_guards_single_option_valid_ns(monkeypatch):
    import prototype.app as app_mod

    bundle = build_bundle_from_dataframes(
        *_mini_dataframes(),
        itemknn_params={"k": None, "shrink": 0.0, "alpha": 0.5},
        ease_lam=10.0,
    )
    item_b = bundle.item_id_to_idx[20]
    # Force only item_b eligible with 1 train count so valid_ns == [1]
    bundle.item_train_counts[:] = 0
    bundle.item_train_counts[item_b] = 1

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    captions: list[str] = []
    html_calls: list[str] = []

    monkeypatch.setattr(
        app_mod.st,
        "columns",
        lambda spec: [
            _DummyCtx()
            for _ in range(len(spec) if isinstance(spec, (list, tuple)) else int(spec))
        ],
    )
    monkeypatch.setattr(app_mod.st, "selectbox", lambda label, options, **kw: options[0])
    monkeypatch.setattr(app_mod.st, "radio", lambda label, options, **kw: options[0])
    monkeypatch.setattr(
        app_mod.st,
        "select_slider",
        lambda *a, **kw: pytest.fail(
            "select_slider must not be called when len(valid_ns) == 1"
        ),
    )
    monkeypatch.setattr(
        app_mod.st, "caption", lambda txt, **kw: captions.append(str(txt))
    )
    monkeypatch.setattr(
        app_mod.st, "html", lambda body, **kw: html_calls.append(str(body))
    )
    monkeypatch.setattr(app_mod.st, "dataframe", lambda *a, **kw: None)
    monkeypatch.setattr(
        app_mod,
        "load_item_ctx",
        lambda b, shrink, alpha: build_item_eval_context(
            b, shrink=shrink, alpha=alpha, max_users=10, seed=0
        ),
    )

    app_mod._render_tab_item_based(bundle, ablation_df=None, raw_item_df=None)
    assert any("N = 1" in h for h in html_calls)
    assert any("1" in c for c in captions)
