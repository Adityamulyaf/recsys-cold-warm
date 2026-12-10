from __future__ import annotations

import html

from prototype.simulator import ItemSimResult, RecommendationItem, UserSimResult

# Curated vibrant cinema genre accents (7Movies dark canvas + colorful genre identity)
GENRE_COLORS: dict[str, tuple[str, str]] = {
    "Sci-Fi": ("#06B6D4", "#0E3A47"),
    "Action": ("#F97316", "#431D0B"),
    "Adventure": ("#FB923C", "#42200D"),
    "Comedy": ("#F59E0B", "#422B08"),
    "Drama": ("#A855F7", "#2F1547"),
    "Animation": ("#10B981", "#0C3B2E"),
    "Children's": ("#34D399", "#0D3A2D"),
    "Horror": ("#F43F5E", "#450D1A"),
    "Thriller": ("#EF4444", "#431015"),
    "Romance": ("#EC4899", "#42112B"),
    "Crime": ("#3B82F6", "#11284B"),
    "Mystery": ("#6366F1", "#1B1E4B"),
    "Film-Noir": ("#60A5FA", "#142742"),
    "Fantasy": ("#EAB308", "#3D3108"),
    "Musical": ("#D946EF", "#3D1245"),
    "War": ("#14B8A6", "#0D3633"),
    "Western": ("#D97706", "#3D2309"),
    "Documentary": ("#22C55E", "#0E381E"),
}
DEFAULT_GENRE_COLOR = ("#F5C518", "#2B2410")


def _genre_palette(primary_genre: str | None) -> tuple[str, str]:
    if not primary_genre:
        return DEFAULT_GENRE_COLOR
    return GENRE_COLORS.get(primary_genre, DEFAULT_GENRE_COLOR)


GLOBAL_CSS = """@import url("https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap");

:root {
  color-scheme: dark;
  --bg-canvas: #0A0A0A;
  --bg-surface: #121214;
  --bg-elevated: #1C1C21;
  --border-subtle: rgba(255, 255, 255, 0.1);
  --text-primary: #FFFFFF;
  --text-secondary: #A1A1AA;
  --accent-warm: #F5C518;
  --accent-warm-end: #F97316;
  --accent-red: #E50914;
  --state-cold: #38BDF8;
  --state-cold-end: #3B82F6;
  --state-success: #22C55E;
  --font-display: "Space Grotesk", "Manrope", system-ui, sans-serif;
  --font-sans: "Manrope", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  --font-mono: "DM Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  accent-color: var(--accent-warm);
  scrollbar-color: #3F3F46 #0A0A0A;
}

@supports not (scrollbar-color: auto) {
  ::-webkit-scrollbar {
    width: 10px;
    height: 10px;
  }
  ::-webkit-scrollbar-track {
    background: #0A0A0A;
  }
  ::-webkit-scrollbar-thumb {
    background: #3F3F46;
    border-radius: 999px;
  }
}

html,
body,
.stApp {
  background-color: var(--bg-canvas);
  color: var(--text-primary);
  font-family: var(--font-sans);
  font-size-adjust: from-font;
  line-height: 1.5;
}

header[data-testid="stHeader"] {
  background: transparent;
}

#MainMenu,
[data-testid="stDecoration"],
[data-testid="stAppDeployButton"],
footer {
  display: none;
}

[data-testid="stSidebar"] {
  background-color: #0E0E11;
  border-inline-end: 1px solid var(--border-subtle);
}

/* Override Streamlit default red sliders/radios to match Cinema Gold */
[data-testid="stSlider"] [role="slider"] {
  background-color: var(--accent-warm) !important;
  border-color: #FFFFFF !important;
}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
  color: var(--accent-warm) !important;
  font-family: var(--font-mono);
}

:where(a, button, input, select, textarea, summary, [tabindex], [role="tab"]):focus-visible {
  outline: 2px solid var(--accent-warm);
  outline-offset: 3px;
}

/* 7Movies-style minimalist brand header */
.cws-header {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.75rem;
  padding-block-end: 0.85rem;
  border-block-end: 1px solid var(--border-subtle);
  margin-block-end: 1.15rem;
}

.cws-h1 {
  margin: 0;
  font-family: var(--font-display);
  font-size: clamp(1.65rem, 1.35rem + 1vw, 2.15rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.2;
  color: var(--text-primary);
  text-wrap: balance;
}

.cws-h1-accent {
  color: var(--accent-warm);
}

.cws-subtitle {
  margin: 0.35rem 0 0;
  font-size: 0.875rem;
  color: var(--text-secondary);
  line-height: 1.5;
  max-inline-size: 74ch;
  text-wrap: pretty;
}

.cws-h2 {
  margin: 0.85rem 0 0.85rem;
  padding-inline-start: 0.75rem;
  font-family: var(--font-display);
  font-size: 1.175rem;
  font-weight: 700;
  letter-spacing: -0.015em;
  line-height: 1.3;
  color: var(--text-primary);
  border-inline-start: 4px solid rgba(255, 255, 255, 0.25);
}

.cws-h2--cold {
  border-inline-start-color: var(--state-cold);
}

.cws-h2--warm {
  border-inline-start-color: var(--accent-warm);
}

/* 7Movies Floating Glass Pill Navigation Dock (single glass element) */
.stTabs :is([role="tablist"], [data-baseweb="tab-list"]) {
  display: flex;
  flex-wrap: nowrap;
  overflow-x: auto;
  gap: 0.35rem;
  padding: 0.35rem;
  margin-block-end: 1.25rem;
  background: rgba(255, 255, 255, 0.06);
  backdrop-filter: blur(14px);
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 999px;
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
  inline-size: fit-content;
  max-inline-size: 100%;
}

.stTabs :is([role="tab"], [data-baseweb="tab"]) {
  position: relative;
  flex: none;
  min-block-size: 2.5rem;
  padding: 0.45rem 1.25rem;
  border-radius: 999px;
  color: #D4D4D8;
  font-family: var(--font-sans);
  font-size: 0.9375rem;
  font-weight: 600;
  white-space: nowrap;
  background: transparent;
  border: none;
}

.stTabs :is([role="tab"], [data-baseweb="tab"])[aria-selected="true"] {
  color: #0A0A0A;
  background: #FFFFFF;
  font-weight: 700;
}

.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
  display: none;
}

/* Warmth Meter & Item Status */
.cws-meter,
.cws-status {
  background-color: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  padding: 1rem 1.2rem;
  margin-block: 0.85rem 1.15rem;
  font-size-adjust: from-font;
}

.cws-meter--cold,
.cws-status--cold {
  border-inline-start: 4px solid var(--state-cold);
  background: linear-gradient(90deg, rgba(56, 189, 248, 0.08) 0%, #121214 45%);
}

.cws-meter--warm,
.cws-status--warm {
  border-inline-start: 4px solid var(--accent-warm);
  background: linear-gradient(90deg, rgba(245, 197, 24, 0.1) 0%, #121214 45%);
}

.cws-meter-top,
.cws-status-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  margin-block-end: 0.65rem;
}

.cws-badge {
  display: inline-flex;
  align-items: center;
  min-block-size: 1.75rem;
  padding: 0.2rem 0.7rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  line-height: 1.3;
}

.cws-badge--cold {
  background: rgba(56, 189, 248, 0.16);
  color: var(--state-cold);
  border: 1px solid rgba(56, 189, 248, 0.45);
}

.cws-badge--warm {
  background: rgba(245, 197, 24, 0.18);
  color: var(--accent-warm);
  border: 1px solid rgba(245, 197, 24, 0.5);
}

.cws-badge--success {
  background: rgba(34, 197, 94, 0.16);
  color: var(--state-success);
  border: 1px solid rgba(34, 197, 94, 0.45);
}

.cws-badge--top10 {
  background: var(--accent-red);
  color: #FFFFFF;
  border: none;
  font-weight: 800;
}

.cws-mono {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size-adjust: from-font;
}

.cws-meter-count {
  font-size: 0.9375rem;
  font-weight: 500;
  color: var(--text-primary);
}

.cws-meter-track {
  inline-size: 100%;
  block-size: 0.55rem;
  background-color: var(--bg-elevated);
  border-radius: 999px;
  overflow: clip;
  border: 1px solid var(--border-subtle);
}

.cws-meter-fill {
  block-size: 100%;
  inline-size: var(--meter-pct, 0%);
  border-radius: 999px;
  background: linear-gradient(90deg, var(--state-cold), var(--state-cold-end));
}

.cws-meter--warm .cws-meter-fill {
  background: linear-gradient(90deg, var(--accent-warm), var(--accent-warm-end));
}

.cws-meter-desc {
  margin: 0.6rem 0 0;
  font-size: 0.875rem;
  color: #D4D4D8;
  line-height: 1.5;
}

/* 7Movies Featured Hero Stage for #1 Recommendation */
.cws-hero {
  position: relative;
  border-radius: 12px;
  overflow: clip;
  border: 1px solid rgba(255, 255, 255, 0.14);
  background: #121214;
  margin-block: 0.5rem 1.25rem;
  min-block-size: 15.5rem;
  display: grid;
  grid-template-columns: 9.5rem 1fr;
  gap: 1.35rem;
  align-items: center;
  padding: 1.35rem 1.5rem;
}

.cws-hero-bg {
  position: absolute;
  inset: -16px;
  background-size: cover;
  background-position: center 25%;
  filter: blur(22px) saturate(1.35) brightness(0.42);
  z-index: 0;
}

.cws-hero-vignette {
  position: absolute;
  inset: 0;
  background: linear-gradient(95deg, rgba(10, 10, 10, 0.9) 0%, rgba(10, 10, 10, 0.72) 55%, rgba(10, 10, 10, 0.35) 100%);
  z-index: 1;
}

.cws-hero-poster-wrap {
  position: relative;
  z-index: 2;
  aspect-ratio: 2 / 3;
  inline-size: 100%;
  border-radius: 8px;
  overflow: clip;
  border: 1px solid rgba(255, 255, 255, 0.18);
  background: #1A1A1F;
  box-shadow: 0 12px 28px rgba(0, 0, 0, 0.6);
}

.cws-hero-poster {
  display: block;
  inline-size: 100%;
  block-size: 100%;
  object-fit: cover;
}

.cws-hero-content {
  position: relative;
  z-index: 2;
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
  min-inline-size: 0;
}

.cws-hero-badges {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}

.cws-hero-title {
  margin: 0;
  font-family: var(--font-display);
  font-size: clamp(1.35rem, 1.1rem + 1vw, 1.95rem);
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.15;
  color: #FFFFFF;
}

.cws-hero-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem;
  font-size: 0.875rem;
  color: #E4E4E7;
}

.cws-hero-reason {
  margin: 0.15rem 0 0;
  font-size: 0.875rem;
  color: #D4D4D8;
  max-inline-size: 62ch;
}

@media (max-width: 640px) {
  .cws-hero {
    grid-template-columns: 1fr;
  }
  .cws-hero-poster-wrap {
    max-inline-size: 8.5rem;
  }
}

/* Vibrant 7Movies-style Movie Cards */
.cws-card {
  background-color: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  overflow: clip;
  display: flex;
  flex-direction: column;
  min-block-size: 17.5rem;
  margin-block-end: 0.5rem;
  font-size-adjust: from-font;
}

.cws-card-media {
  position: relative;
  aspect-ratio: 16 / 10;
  inline-size: 100%;
  background-color: #16161A;
  border-block-end: 1px solid var(--border-subtle);
  overflow: clip;
}

.cws-card-backdrop {
  position: absolute;
  inset: -12px;
  background-size: cover;
  background-position: center;
  filter: blur(16px) saturate(1.3) brightness(0.45);
}

.cws-card-img {
  position: relative;
  z-index: 1;
  display: block;
  inline-size: 100%;
  block-size: 100%;
  object-fit: contain;
  object-position: center;
}

.cws-card-vignette {
  position: absolute;
  inset: 0;
  z-index: 2;
  background: linear-gradient(180deg, rgba(10, 10, 10, 0.55) 0%, rgba(10, 10, 10, 0.05) 45%, rgba(10, 10, 10, 0.75) 100%);
  pointer-events: none;
}

.cws-card-slate {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  block-size: 100%;
  padding: 0.7rem 0.85rem;
}

.cws-card-slate-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
}

.cws-card-overlay {
  position: absolute;
  z-index: 3;
  inset-block-start: 0.5rem;
  inset-inline: 0.6rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  pointer-events: none;
}

.cws-card-bottom-tag {
  position: absolute;
  z-index: 3;
  inset-block-end: 0.5rem;
  inset-inline-start: 0.6rem;
  pointer-events: none;
}

.cws-rank-pill {
  display: inline-flex;
  align-items: center;
  padding: 0.16rem 0.52rem;
  border-radius: 6px;
  background: rgba(10, 10, 10, 0.82);
  border: 1px solid rgba(255, 255, 255, 0.2);
  color: var(--text-primary);
  font-size: 0.75rem;
  font-weight: 600;
}

.cws-rank-pill--top {
  background: var(--accent-red);
  border-color: transparent;
  color: #FFFFFF;
  font-weight: 700;
}

.cws-year-pill {
  display: inline-flex;
  align-items: center;
  padding: 0.16rem 0.5rem;
  border-radius: 6px;
  background: rgba(10, 10, 10, 0.82);
  border: 1px solid rgba(255, 255, 255, 0.18);
  color: #E4E4E7;
  font-size: 0.75rem;
}

.cws-genre-tag {
  display: inline-flex;
  align-items: center;
  padding: 0.16rem 0.55rem;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.02em;
}

.cws-card-body {
  padding: 0.78rem 0.88rem 0.88rem;
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
  flex: 1 1 auto;
  min-inline-size: 0;
}

.cws-card-title {
  margin: 0;
  font-size: 0.95rem;
  font-weight: 700;
  line-height: 1.32;
  color: var(--text-primary);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  line-clamp: 2;
  overflow: clip;
}

.cws-card-genres {
  font-size: 0.75rem;
  color: var(--text-secondary);
  white-space: nowrap;
  overflow: clip;
  text-overflow: ellipsis;
}

.cws-card-metric {
  margin-block-start: 0.15rem;
  font-size: 0.8125rem;
  font-weight: 500;
  color: var(--state-cold);
}

.cws-card-metric--warm {
  color: var(--accent-warm);
}

.cws-card-reason {
  margin: 0.15rem 0 0;
  font-size: 0.75rem;
  color: #A1A1AA;
  line-height: 1.4;
}

/* Item-Based Status with Optional Poster */
.cws-status-layout {
  display: flex;
  gap: 1.15rem;
  align-items: stretch;
}

.cws-status-poster {
  flex: 0 0 6.2rem;
  aspect-ratio: 2 / 3;
  border-radius: 8px;
  overflow: clip;
  border: 1px solid rgba(255, 255, 255, 0.16);
  background: #1A1A1F;
}

.cws-status-poster img {
  display: block;
  inline-size: 100%;
  block-size: 100%;
  object-fit: cover;
}

.cws-status-main {
  flex: 1 1 auto;
  min-inline-size: 0;
}

.cws-status-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(9.5rem, 1fr));
  gap: 0.75rem;
  margin-block-start: 0.55rem;
}

.cws-stat-box {
  background-color: var(--bg-elevated);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 0.65rem 0.85rem;
}

.cws-stat-label {
  font-size: 0.75rem;
  color: var(--text-secondary);
  margin-block-end: 0.2rem;
}

.cws-stat-val {
  font-size: 1.15rem;
  font-weight: 600;
  color: var(--text-primary);
}

.cws-empty-box {
  background-color: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  padding: 0.95rem 1.05rem;
  color: #D4D4D8;
  font-size: 0.875rem;
  line-height: 1.5;
}

.cws-sidebar-stats {
  background-color: var(--bg-elevated);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 0.75rem 0.85rem;
  margin-block-start: 0.5rem;
}

.cws-sidebar-stat-row {
  display: flex;
  justify-content: space-between;
  gap: 0.5rem;
  padding-block: 0.28rem;
  font-size: 0.8125rem;
  border-block-end: 1px solid var(--border-subtle);
}

.cws-sidebar-stat-row:last-child {
  border-block-end: none;
}

.cws-sidebar-stat-label {
  color: var(--text-secondary);
}

.cws-sidebar-stat-val {
  color: var(--text-primary);
}

@media (prefers-reduced-motion: no-preference) {
  .cws-meter-fill {
    transition: inline-size 180ms ease-out, background 180ms ease-out;
  }
  .cws-card {
    transition: border-color 150ms ease-out, transform 150ms ease-out;
  }
  .cws-card:hover {
    border-color: rgba(255, 255, 255, 0.28);
    transform: translateY(-2px);
  }
}

@media (forced-colors: active) {
  .cws-card,
  .cws-hero,
  .cws-meter,
  .cws-status,
  .cws-stat-box,
  .cws-badge,
  .stTabs :is([role="tablist"], [data-baseweb="tab-list"]) {
    border: 1px solid CanvasText;
  }
  .cws-meter-fill {
    background: Highlight;
  }
}
"""


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _format_int_id(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def _safe_url(poster_url: str | None) -> str | None:
    if poster_url and (
        poster_url.startswith("https://") or poster_url.startswith("http://")
    ):
        return _esc(poster_url)
    return None


def render_warmth_meter(result: UserSimResult, model_name: str) -> str:
    """Render the User-Based Cold/Warm meter banner with zero decorative emoji."""
    is_warm = result.mode == "warm"
    state_cls = "cws-meter--warm" if is_warm else "cws-meter--cold"
    badge_cls = "cws-badge--warm" if is_warm else "cws-badge--cold"
    badge_text = (
        "WARM · PERSONALISASI AKTIF" if is_warm else "COLD · MODE FALLBACK"
    )
    safe_model = _esc(model_name)
    denom = max(1, int(result.threshold))
    pct = min(100.0, max(0.0, (float(result.n_interactions) / float(denom)) * 100.0))

    if is_warm:
        desc = (
            f"Riwayat mencapai ambang batas ({result.n_interactions} / {result.threshold}). "
            f"Sistem beralih ke rekomendasi personal dari model {safe_model}."
        )
    else:
        remaining = max(0, result.threshold - result.n_interactions)
        desc = (
            f"Data user belum cukup ({result.n_interactions} / {result.threshold}). "
            f"Sistem menampilkan film terpopuler yang belum ditonton; butuh {remaining} "
            f"film lagi untuk mengaktifkan {safe_model}."
        )

    return (
        f'<section class="cws-meter {state_cls}" aria-label="Status Kehangatan User">'
        f'<div class="cws-meter-top">'
        f'<span class="cws-badge {badge_cls}">{badge_text}</span>'
        f'<span class="cws-mono cws-meter-count">{result.n_interactions} / {result.threshold} interaksi</span>'
        f"</div>"
        f'<div class="cws-meter-track" role="progressbar" aria-valuenow="{result.n_interactions}" '
        f'aria-valuemin="0" aria-valuemax="{result.threshold}">'
        f'<div class="cws-meter-fill" style="--meter-pct: {pct:.1f}%;"></div>'
        f"</div>"
        f'<p class="cws-meter-desc">{desc}</p>'
        f"</section>"
    )


def render_hero_card_html(
    item: RecommendationItem,
    is_warm: bool,
    model_name: str,
    poster_url: str | None = None,
) -> str:
    """Render a 7Movies-inspired featured hero spotlight for the #1 recommendation."""
    safe_title = _esc(item.title)
    year_str = str(item.year) if item.year is not None else "—"
    safe_genres = _esc(item.genres.replace("|", " · ")) if item.genres else "Lainnya"
    safe_primary = _esc(item.primary_genre or "Lainnya")
    fg, bg = _genre_palette(item.primary_genre)
    safe_poster = _safe_url(poster_url)

    if safe_poster:
        bg_layer = f'<div class="cws-hero-bg" style="background-image: url(\'{safe_poster}\');"></div>'
        poster_inner = (
            f'<img class="cws-hero-poster" src="{safe_poster}" alt="{safe_title}" '
            f'width="300" height="450" referrerpolicy="no-referrer" fetchpriority="high">'
        )
    else:
        bg_layer = (
            f'<div class="cws-hero-bg" style="background: linear-gradient(135deg, {bg} 0%, #0A0A0A 100%); '
            f'filter: none;"></div>'
        )
        poster_inner = (
            f'<div style="height:100%;display:flex;flex-direction:column;justify-content:space-between;'
            f'padding:0.75rem;background:linear-gradient(155deg, {bg} 0%, #121214 100%);">'
            f'<span class="cws-mono cws-year-pill">{_esc(year_str)}</span>'
            f'<span class="cws-genre-tag" style="background:{fg}22;color:{fg};border:1px solid {fg}66;">'
            f"{safe_primary}</span>"
            f"</div>"
        )

    if is_warm:
        mode_badge = f'<span class="cws-badge cws-badge--warm">PILIHAN #1 · {_esc(model_name)}</span>'
        metric_text = f'<span class="cws-mono" style="color:var(--accent-warm);font-weight:600;">Skor {item.score:.3f}</span>'
        if item.reasons:
            escaped_reasons = ", ".join(_esc(r) for r in item.reasons)
            reason = f"Direkomendasikan karena mirip dengan: {escaped_reasons}."
        else:
            reason = f"Peringkat teratas berdasarkan pola tontonan Anda pada model {_esc(model_name)}."
    else:
        mode_badge = '<span class="cws-badge cws-badge--cold">TERPOPULER #1 · FALLBACK</span>'
        metric_text = f'<span class="cws-mono" style="color:var(--state-cold);font-weight:600;">{_format_int_id(item.popularity)} penonton</span>'
        reason = "Film terpopuler yang belum Anda tonton di MovieLens-1M sebagai fallback fase cold."

    genre_pill = (
        f'<span class="cws-genre-tag" style="background:{fg}24;color:{fg};border:1px solid {fg}66;">'
        f"{safe_primary}</span>"
    )

    return (
        f'<section class="cws-hero" aria-label="Rekomendasi Utama">'
        f"{bg_layer}"
        f'<div class="cws-hero-vignette"></div>'
        f'<div class="cws-hero-poster-wrap">{poster_inner}</div>'
        f'<div class="cws-hero-content">'
        f'<div class="cws-hero-badges">'
        f'<span class="cws-badge cws-badge--top10">TOP 10 · #1</span>'
        f"{mode_badge}"
        f"{genre_pill}"
        f"</div>"
        f'<h3 class="cws-hero-title">{safe_title}</h3>'
        f'<div class="cws-hero-meta">'
        f'<span class="cws-mono">{_esc(year_str)}</span>'
        f"<span>·</span>"
        f"<span>{safe_genres}</span>"
        f"<span>·</span>"
        f"{metric_text}"
        f"</div>"
        f'<p class="cws-hero-reason">{reason}</p>'
        f"</div>"
        f"</section>"
    )


def render_movie_card_html(
    rank: int,
    item: RecommendationItem,
    is_warm: bool,
    poster_url: str | None = None,
) -> str:
    """Render a colorful 7Movies-inspired movie card with automatic poster or genre slate."""
    safe_title = _esc(item.title)
    year_str = str(item.year) if item.year is not None else "—"
    safe_genres = _esc(item.genres.replace("|", " · ")) if item.genres else "Lainnya"
    safe_primary = _esc(item.primary_genre or "Lainnya")
    fg, bg = _genre_palette(item.primary_genre)
    rank_cls = "cws-rank-pill cws-rank-pill--top" if rank <= 3 else "cws-rank-pill"
    safe_poster = _safe_url(poster_url)

    genre_pill = (
        f'<span class="cws-genre-tag" style="background:{bg};color:{fg};border:1px solid {fg}66;">'
        f"{safe_primary}</span>"
    )

    if safe_poster is not None:
        priority_attr = ""
        if rank == 1:
            priority_attr = ' fetchpriority="high"'
        elif rank > 4:
            priority_attr = ' loading="lazy"'
        header_html = (
            f'<div class="cws-card-media">'
            f'<div class="cws-card-backdrop" style="background-image: url(\'{safe_poster}\');"></div>'
            f'<img class="cws-card-img" src="{safe_poster}" alt="{safe_title}" '
            f'width="500" height="312" referrerpolicy="no-referrer"{priority_attr}>'
            f'<div class="cws-card-vignette"></div>'
            f'<div class="cws-card-overlay">'
            f'<span class="cws-mono {rank_cls}">#{rank}</span>'
            f'<span class="cws-mono cws-year-pill">{_esc(year_str)}</span>'
            f"</div>"
            f'<div class="cws-card-bottom-tag">{genre_pill}</div>'
            f"</div>"
        )
    else:
        header_html = (
            f'<div class="cws-card-media">'
            f'<div class="cws-card-slate" style="background: linear-gradient(145deg, {bg} 0%, #121214 95%);">'
            f'<div class="cws-card-slate-top">'
            f'<span class="cws-mono {rank_cls}">#{rank}</span>'
            f'<span class="cws-mono cws-year-pill">{_esc(year_str)}</span>'
            f"</div>"
            f"{genre_pill}"
            f"</div>"
            f"</div>"
        )

    if is_warm:
        metric_html = f'<div class="cws-mono cws-card-metric cws-card-metric--warm">Skor {item.score:.3f}</div>'
        if item.reasons:
            escaped_reasons = ", ".join(_esc(r) for r in item.reasons)
            reason_html = f'<p class="cws-card-reason">Mirip dengan: {escaped_reasons}</p>'
        else:
            reason_html = '<p class="cws-card-reason">Dipilih oleh model personalisasi aktif</p>'
    else:
        metric_html = (
            f'<div class="cws-mono cws-card-metric">'
            f"{_format_int_id(item.popularity)} penonton"
            f"</div>"
        )
        reason_html = '<p class="cws-card-reason">Populer di data latih MovieLens-1M</p>'

    return (
        f'<article class="cws-card">'
        f"{header_html}"
        f'<div class="cws-card-body">'
        f'<h3 class="cws-card-title">{safe_title}</h3>'
        f'<div class="cws-card-genres">{safe_genres}</div>'
        f"{metric_html}"
        f"{reason_html}"
        f"</div>"
        f"</article>"
    )


def render_item_status_html(
    res: ItemSimResult,
    poster_url: str | None = None,
) -> str:
    """Render Item-Based visibility status panel with optional movie poster."""
    is_visible = res.hr_at_100 > 0.0
    status_cls = "cws-status--warm" if is_visible else "cws-status--cold"
    badge_cls = "cws-badge--success" if is_visible else "cws-badge--cold"
    badge_text = "MULAI MUNCUL" if is_visible else "TERSEMBUNYI (COLD)"
    safe_title = _esc(res.title)
    best_rank_str = f"#{res.best_rank}" if res.best_rank is not None else "> 100"
    safe_poster = _safe_url(poster_url)

    poster_block = ""
    if safe_poster:
        poster_block = (
            f'<div class="cws-status-poster">'
            f'<img src="{safe_poster}" alt="{safe_title}" width="120" height="180" referrerpolicy="no-referrer">'
            f"</div>"
        )

    return (
        f'<section class="cws-status {status_cls}" aria-label="Status Keterlihatan Film">'
        f'<div class="cws-status-layout">'
        f"{poster_block}"
        f'<div class="cws-status-main">'
        f'<div class="cws-status-top">'
        f'<span class="cws-badge {badge_cls}">{badge_text}</span>'
        f'<span class="cws-mono cws-meter-count">{safe_title} · N = {res.n_effective} / {res.n_train_total} latih</span>'
        f"</div>"
        f'<div class="cws-status-grid">'
        f'<div class="cws-stat-box">'
        f'<div class="cws-stat-label">HR*@100</div>'
        f'<div class="cws-mono cws-stat-val">{res.hr_at_100 * 100:.2f}%</div>'
        f"</div>"
        f'<div class="cws-stat-box">'
        f'<div class="cws-stat-label">HR*@10</div>'
        f'<div class="cws-mono cws-stat-val">{res.hr_at_10 * 100:.2f}%</div>'
        f"</div>"
        f'<div class="cws-stat-box">'
        f'<div class="cws-stat-label">Peringkat Terbaik</div>'
        f'<div class="cws-mono cws-stat-val">{best_rank_str}</div>'
        f"</div>"
        f"</div>"
        f"</div>"
        f"</div>"
        f"</section>"
    )
