"""Streamlit web app for the Movie Recommender.

Run with:  streamlit run app.py

Sections:
    1. Discover         - featured cinematic hero, trending releases, popular classics
    2. Worldwide Picks  - rate any movie from TMDB, get recommendations (needs TMDB key)
    3. Latest Releases  - filterable new releases from any country (needs TMDB key)
    4. MovieLens Studio - matrix factorization, content similarity, and popularity baseline
"""

import html
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import DEFAULT_DATA_DIR, load_data, load_links  # noqa: E402
from recommender import (  # noqa: E402
    FUZZY_MATCH_THRESHOLD,
    ContentRecommender,
    MFRecommender,
    build_search_index,
    popular_movies,
    search_movies,
)
from tmdb_client import (  # noqa: E402
    LANGUAGES,
    TMDBClient,
    TMDBError,
    aggregate_recommendations,
    is_valid_youtube_search_url,
    is_valid_youtube_watch_url,
    youtube_trailer_search_url,
)

RATING_OPTIONS = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]
NAV_ITEMS = ["Discover", "Worldwide Picks", "Latest Releases", "MovieLens Studio"]

st.set_page_config(
    page_title="CineVault — Movie Recommender",
    page_icon=":material/movie:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design system: dark cinematic streaming theme
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #08090D;
  --bg-secondary: #11131A;
  --bg-card: #171A23;
  --bg-elevated: #1D212D;
  --accent: #E50914;
  --accent-hover: #FF4545;
  --text: #F5F5F7;
  --text-muted: #A1A1AA;
  --border: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.16);
  --radius: 14px;
  --radius-lg: 20px;
  --shadow-soft: 0 8px 24px rgba(0, 0, 0, 0.45);
  --shadow-hover: 0 18px 40px rgba(0, 0, 0, 0.72);
}

html, body, [data-testid="stAppViewContainer"] {
  background: radial-gradient(circle at 82% -10%, rgba(229, 9, 20, 0.12), transparent 40%),
              radial-gradient(circle at 10% 0%, rgba(99, 125, 255, 0.08), transparent 36%),
              var(--bg);
  color: var(--text);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

[data-testid="stHeader"] {
  background: rgba(8, 9, 13, 0.72);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
}

[data-testid="stAppViewContainer"] .main .block-container {
  max-width: 1320px;
  padding: 1.6rem 2rem 3rem;
  overflow-x: hidden;
}

h1, h2, h3, h4 {
  font-family: 'DM Sans', 'Inter', sans-serif;
  color: var(--text);
  letter-spacing: -0.02em;
}

p, span, label { color: var(--text); }

/* Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0D0F16 0%, #090A10 100%);
  border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.2rem;
}

.brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 0 4px 16px;
  margin-bottom: 14px;
  border-bottom: 1px solid var(--border);
}

.brand-mark {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(135deg, #E50914 0%, #9B060F 100%);
  box-shadow: 0 6px 18px rgba(229, 9, 20, 0.38);
  flex-shrink: 0;
}

.brand-name {
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-weight: 700;
  font-size: 1.12rem;
  letter-spacing: -0.02em;
  color: var(--text);
  line-height: 1.1;
}

.brand-tag {
  font-size: 0.72rem;
  color: var(--text-muted);
  letter-spacing: 0.04em;
  text-transform: uppercase;
  margin-top: 2px;
}

.nav-label {
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--text-muted);
  padding: 0 6px;
  margin-bottom: 6px;
}

[data-testid="stSidebar"] div[role="radiogroup"] {
  gap: 5px;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label {
  background: transparent;
  border: 1px solid transparent;
  border-radius: 10px;
  padding: 9px 12px;
  margin: 0;
  cursor: pointer;
  transition: background 0.16s ease, border-color 0.16s ease, color 0.16s ease;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
  background: rgba(255, 255, 255, 0.05);
  border-color: var(--border);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background: linear-gradient(90deg, rgba(229, 9, 20, 0.22), rgba(229, 9, 20, 0.06));
  border-color: rgba(229, 9, 20, 0.45);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
  display: none;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label p {
  font-size: 0.92rem;
  font-weight: 500;
  color: #D4D4DC;
  margin: 0;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
  color: var(--text);
  font-weight: 600;
}

.side-stats {
  margin-top: 22px;
  padding: 13px;
  border-radius: 12px;
  background: var(--bg-secondary);
  border: 1px solid var(--border);
}

.side-stat-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.8rem;
  padding: 5px 0;
  color: var(--text-muted);
}

.side-stat-row + .side-stat-row {
  border-top: 1px solid var(--border);
}

.side-stat-val {
  color: var(--text);
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.status-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  display: inline-block;
}

.dot-ok { background: #22C55E; box-shadow: 0 0 8px rgba(34, 197, 94, 0.65); }
.dot-warn { background: #F59E0B; box-shadow: 0 0 8px rgba(245, 158, 11, 0.6); }

.side-foot {
  margin-top: 18px;
  font-size: 0.72rem;
  line-height: 1.45;
  color: var(--text-muted);
  opacity: 0.78;
}

/* Fade-in entrance */
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}

/* Cinematic hero banner */
.hero-banner {
  position: relative;
  min-height: 410px;
  border-radius: var(--radius-lg);
  overflow: hidden;
  border: 1px solid var(--border);
  background-color: var(--bg-secondary);
  background-size: cover;
  background-position: center 22%;
  box-shadow: 0 24px 55px rgba(0, 0, 0, 0.6);
  display: flex;
  align-items: flex-end;
  margin-bottom: 1.1rem;
  animation: fadeUp 0.45s ease both;
}

.hero-fallback-bg {
  background-image:
    radial-gradient(circle at 80% 25%, rgba(229, 9, 20, 0.34), transparent 46%),
    radial-gradient(circle at 20% 80%, rgba(79, 70, 229, 0.25), transparent 48%),
    linear-gradient(135deg, #131622 0%, #0A0B10 100%);
}

.hero-scrim {
  position: absolute;
  inset: 0;
  background:
    linear-gradient(90deg, rgba(8, 9, 13, 0.96) 0%, rgba(8, 9, 13, 0.84) 44%, rgba(8, 9, 13, 0.26) 100%),
    linear-gradient(0deg, rgba(8, 9, 13, 0.96) 0%, rgba(8, 9, 13, 0.22) 55%, rgba(8, 9, 13, 0.36) 100%);
}

.hero-body {
  position: relative;
  z-index: 2;
  padding: 2.6rem 2.8rem;
  max-width: 670px;
}

.hero-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #E4E4EA;
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.14);
  backdrop-filter: blur(8px);
  padding: 5px 12px;
  border-radius: 999px;
  margin-bottom: 14px;
}

.hero-eyebrow-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: var(--accent);
  box-shadow: 0 0 10px rgba(229, 9, 20, 0.9);
}

.hero-title {
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-size: clamp(2rem, 4.1vw, 3.3rem);
  font-weight: 700;
  line-height: 1.06;
  letter-spacing: -0.03em;
  color: #FFFFFF;
  margin: 0 0 12px;
  text-shadow: 0 4px 24px rgba(0, 0, 0, 0.55);
}

.hero-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 14px;
  font-size: 0.84rem;
  color: #D4D4DC;
}

.meta-pill {
  padding: 3px 10px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.12);
  font-weight: 500;
  font-size: 0.78rem;
}

.meta-rating {
  background: rgba(229, 9, 20, 0.2);
  border-color: rgba(229, 9, 20, 0.45);
  color: #FFD1D3;
  font-weight: 600;
}

.hero-overview {
  font-size: 0.98rem;
  line-height: 1.55;
  color: #CFCFD8;
  margin: 0 0 22px;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.hero-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}

.btn-hero-primary, .btn-hero-secondary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 11px 22px;
  border-radius: 10px;
  font-size: 0.9rem;
  font-weight: 600;
  text-decoration: none !important;
  transition: transform 0.15s ease, background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}

.btn-hero-primary {
  background: var(--accent);
  color: #FFFFFF !important;
  border: 1px solid var(--accent);
  box-shadow: 0 8px 24px rgba(229, 9, 20, 0.42);
}

.btn-hero-primary:hover {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
  transform: translateY(-1px);
  box-shadow: 0 12px 28px rgba(229, 9, 20, 0.52);
}

.btn-hero-secondary {
  background: rgba(255, 255, 255, 0.1);
  color: #F5F5F7 !important;
  border: 1px solid rgba(255, 255, 255, 0.2);
  backdrop-filter: blur(8px);
}

.btn-hero-secondary:hover {
  background: rgba(255, 255, 255, 0.18);
  border-color: rgba(255, 255, 255, 0.34);
  transform: translateY(-1px);
}

.hero-note {
  margin-top: 12px;
  font-size: 0.72rem;
  color: var(--text-muted);
}

/* Section headers */
.section-head {
  margin: 1.9rem 0 0.9rem;
  padding-bottom: 0.65rem;
  border-bottom: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.section-eyebrow {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent-hover);
}

.section-title {
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-size: clamp(1.32rem, 2.2vw, 1.7rem);
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text);
  margin: 0;
  line-height: 1.2;
}

.section-sub {
  font-size: 0.88rem;
  color: var(--text-muted);
  margin: 0;
}

/* Movie card grid */
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(176px, 1fr));
  gap: 20px;
  margin: 0.8rem 0 1.6rem;
  animation: fadeUp 0.35s ease both;
}

.card {
  position: relative;
  display: flex;
  flex-direction: column;
  border-radius: var(--radius);
  overflow: hidden;
  background: var(--bg-card);
  border: 1px solid var(--border);
  box-shadow: var(--shadow-soft);
  transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
}

.card:hover {
  transform: translateY(-5px);
  border-color: var(--border-strong);
  box-shadow: var(--shadow-hover);
}

.poster-wrap {
  position: relative;
  overflow: hidden;
  background: #12151E;
}

.poster {
  width: 100%;
  aspect-ratio: 2 / 3;
  object-fit: cover;
  display: block;
  transition: transform 0.35s ease;
}

.card:hover .poster {
  transform: scale(1.06);
}

.ph {
  aspect-ratio: 2 / 3;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 16px;
  text-align: center;
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-weight: 700;
  font-size: 0.94rem;
  color: #D4D4DC;
  background: radial-gradient(circle at 30% 20%, rgba(229, 9, 20, 0.2), transparent 55%),
              linear-gradient(160deg, #1E2230, #0F1118);
}

.badge, .lang {
  position: absolute;
  top: 9px;
  background: rgba(8, 9, 13, 0.82);
  border: 1px solid rgba(255, 255, 255, 0.14);
  backdrop-filter: blur(8px);
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  color: var(--text);
  z-index: 2;
}

.badge { left: 9px; color: #FDE68A; }
.lang { right: 9px; letter-spacing: 0.05em; color: #E4E4EA; }

.over {
  position: absolute;
  inset: 0;
  background: linear-gradient(180deg, rgba(8, 9, 13, 0.86) 0%, rgba(8, 9, 13, 0.96) 100%);
  padding: 44px 13px 13px;
  font-size: 0.77rem;
  line-height: 1.42;
  color: #E4E4EA;
  opacity: 0;
  transition: opacity 0.22s ease;
  overflow: hidden;
  z-index: 1;
}

.card:hover .over { opacity: 1; }

.meta {
  padding: 12px 12px 13px;
  display: flex;
  flex-direction: column;
  flex: 1;
}

.t {
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-weight: 700;
  font-size: 0.92rem;
  line-height: 1.28;
  color: var(--text);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  min-height: 2.35em;
}

.sub {
  color: var(--text-muted);
  font-size: 0.76rem;
  margin-top: 3px;
  font-weight: 500;
}

.chips {
  margin-top: 8px;
  display: flex;
  gap: 5px;
  flex-wrap: wrap;
}

.chips span {
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.09);
  color: #D4D4DC;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.68rem;
  font-weight: 500;
}

.trailer-wrap {
  margin-top: auto;
  padding-top: 11px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.trailer {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  padding: 7px 10px;
  border-radius: 8px;
  background: var(--accent);
  border: 1px solid var(--accent);
  color: #FFFFFF !important;
  text-decoration: none !important;
  font-size: 0.76rem;
  font-weight: 600;
  transition: background 0.16s ease, border-color 0.16s ease, transform 0.16s ease;
}

.trailer:hover {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
  transform: translateY(-1px);
}

.trailer-alts {
  display: flex;
  gap: 5px;
  flex-wrap: wrap;
}

.trailer-alt {
  flex: 1 1 auto;
  text-align: center;
  padding: 4px 6px;
  border-radius: 7px;
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid var(--border-strong);
  color: #E4E4EA !important;
  text-decoration: none !important;
  font-size: 0.68rem;
  font-weight: 500;
  transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}

.trailer-alt:hover {
  background: rgba(229, 9, 20, 0.2);
  color: #FFFFFF !important;
  border-color: rgba(229, 9, 20, 0.5);
}

.trailer-note {
  font-size: 0.65rem;
  line-height: 1.28;
  color: var(--text-muted);
  text-align: center;
}

.trailer-search {
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 6px 8px;
  border-radius: 8px;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid var(--border-strong);
  color: #E4E4EA !important;
  text-decoration: none !important;
  font-size: 0.7rem;
  font-weight: 600;
  line-height: 1.22;
  transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}

.trailer-search:hover {
  background: rgba(255, 255, 255, 0.12);
  color: #FFFFFF !important;
  border-color: rgba(255, 255, 255, 0.34);
}

/* Movie Details spotlight panel */
.detail-panel {
  position: relative;
  border-radius: var(--radius-lg);
  overflow: hidden;
  background-color: var(--bg-secondary);
  background-size: cover;
  background-position: center;
  border: 1px solid var(--border-strong);
  box-shadow: 0 20px 44px rgba(0, 0, 0, 0.55);
  margin: 0.8rem 0 1.4rem;
  animation: fadeUp 0.3s ease both;
}

.detail-scrim {
  position: relative;
  display: flex;
  gap: 24px;
  padding: 24px;
  background: linear-gradient(90deg, rgba(11, 13, 20, 0.96) 0%, rgba(11, 13, 20, 0.92) 55%, rgba(11, 13, 20, 0.78) 100%);
  align-items: flex-start;
}

.detail-poster {
  width: 170px;
  min-width: 170px;
  border-radius: 12px;
  overflow: hidden;
  border: 1px solid var(--border-strong);
  box-shadow: 0 12px 28px rgba(0, 0, 0, 0.55);
}

.detail-poster img { width: 100%; display: block; aspect-ratio: 2 / 3; object-fit: cover; }

.detail-content { flex: 1; min-width: 0; }

.detail-title {
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-size: clamp(1.35rem, 2.5vw, 2rem);
  font-weight: 700;
  color: var(--text);
  margin: 0 0 8px;
}

.detail-overview {
  font-size: 0.93rem;
  line-height: 1.58;
  color: #D4D4DC;
  margin: 12px 0 16px;
}

.detail-trailers {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}

/* Empty state & panels */
.empty-state {
  border-radius: var(--radius);
  border: 1px dashed var(--border-strong);
  background: rgba(17, 19, 26, 0.65);
  padding: 26px 22px;
  text-align: center;
  margin: 0.6rem 0 1.2rem;
}

.empty-title {
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-size: 1rem;
  font-weight: 700;
  color: var(--text);
  margin-bottom: 5px;
}

.empty-body {
  font-size: 0.86rem;
  color: var(--text-muted);
  max-width: 520px;
  margin: 0 auto;
  line-height: 1.5;
}

.panel-card {
  background: var(--bg-secondary);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
  margin-bottom: 12px;
}

.search-poster, .search-poster-ph {
  width: 54px;
  height: 81px;
  aspect-ratio: 2 / 3;
  border-radius: 8px;
  border: 1px solid var(--border-strong);
  overflow: hidden;
  display: block;
  flex-shrink: 0;
}

.search-poster {
  object-fit: cover;
  background: #12151E;
}

.search-poster-ph {
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 4px;
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-size: 0.62rem;
  font-weight: 700;
  line-height: 1.15;
  color: var(--text-muted);
  background: radial-gradient(circle at 30% 20%, rgba(229, 9, 20, 0.22), transparent 60%),
              linear-gradient(160deg, #1E2230, #0F1118);
}

.match-count {
  font-size: 0.8rem;
  color: var(--text-muted);
  margin: -4px 0 8px;
}

.match-badge {
  display: inline-block;
  margin-left: 6px;
  padding: 1px 7px;
  border-radius: 999px;
  background: rgba(229, 9, 20, 0.16);
  border: 1px solid rgba(229, 9, 20, 0.4);
  color: #FFB4B8;
  font-size: 0.68rem;
  font-weight: 600;
  vertical-align: middle;
}

/* Streamlit controls polish */
.stTextInput input {
  background: var(--bg-secondary) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
  padding: 0.62rem 0.9rem !important;
  transition: border-color 0.16s ease, box-shadow 0.16s ease;
}

.stTextInput input:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(229, 9, 20, 0.2) !important;
}

div[data-baseweb="select"] > div {
  background: var(--bg-secondary) !important;
  border-color: var(--border-strong) !important;
  border-radius: 10px !important;
}

.stButton > button {
  border-radius: 10px;
  border: 1px solid var(--border-strong);
  background: var(--bg-elevated);
  color: var(--text);
  font-weight: 600;
  transition: background 0.16s ease, border-color 0.16s ease, transform 0.14s ease;
}

.stButton > button:hover {
  border-color: rgba(255, 255, 255, 0.3);
  background: #252A38;
  transform: translateY(-1px);
}

.stButton > button[kind="primary"] {
  background: var(--accent);
  border-color: var(--accent);
  color: #FFFFFF;
  box-shadow: 0 8px 20px rgba(229, 9, 20, 0.35);
}

.stButton > button[kind="primary"]:hover {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 8px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 6px;
}

.stTabs [data-baseweb="tab"] {
  border-radius: 9px;
  padding: 8px 16px;
  font-weight: 600;
  font-size: 0.9rem;
  color: var(--text-muted);
  background: transparent;
  transition: background 0.16s ease, color 0.16s ease;
}

.stTabs [data-baseweb="tab"]:hover {
  color: var(--text);
  background: rgba(255, 255, 255, 0.05);
}

.stTabs [aria-selected="true"] {
  color: var(--text) !important;
  background: rgba(229, 9, 20, 0.16) !important;
}

/* Footer */
.footer {
  margin-top: 3rem;
  padding-top: 1.2rem;
  border-top: 1px solid var(--border);
  color: var(--text-muted);
  font-size: 0.78rem;
  text-align: center;
  line-height: 1.5;
}

/* Responsive adjustments */
@media (max-width: 900px) {
  [data-testid="stAppViewContainer"] .main .block-container {
    padding: 1.1rem 1.1rem 2.2rem;
  }
  .hero-banner { min-height: 350px; }
  .hero-body { padding: 1.8rem 1.6rem; }
  .grid { grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 14px; }
  .detail-scrim { flex-direction: column; }
  .detail-poster { width: 140px; min-width: 140px; }
}

@media (max-width: 600px) {
  .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  .hero-banner { min-height: 310px; border-radius: 16px; }
  .hero-body { padding: 1.35rem 1.2rem; }
  .btn-hero-primary, .btn-hero-secondary { padding: 9px 15px; font-size: 0.84rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

BRAND_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="2" y="4" width="20" height="16" rx="3"></rect>'
    '<path d="M10 9l5 3-5 3V9z" fill="white" stroke="none"></path></svg>'
)

PLAY_SVG = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">'
    '<path d="M8 5v14l11-7z"></path></svg>'
)


# ---------------------------------------------------------------------------
# UI components
# ---------------------------------------------------------------------------
def _safe_image_url(url):
    """Return a validated http(s) image URL safe for HTML/CSS attributes, or None."""
    if not isinstance(url, str):
        return None
    clean = url.strip()
    if not clean or any(ch.isspace() or ch in "\"'()<>\\" or ord(ch) < 32 for ch in clean):
        return None
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return clean


def card_html(movie):
    """One poster card. Self-contained and escapes all external strings."""
    title = html.escape(str(movie.get("title") or "Untitled"))
    poster_url = _safe_image_url(movie.get("poster"))
    if poster_url:
        image = f'<img class="poster" loading="lazy" src="{html.escape(poster_url, quote=True)}" alt="{title}">'
    else:
        image = f'<div class="ph">{title}</div>'
    rating = movie.get("rating") or 0
    badge = f'<div class="badge">★ {rating:.1f}</div>' if rating else ""
    language = movie.get("language") or ""
    lang_tag = f'<div class="lang">{html.escape(language.upper())}</div>' if language else ""
    overview = html.escape((movie.get("overview") or "No description available.")[:230])
    chips = "".join(
        f"<span>{html.escape(g)}</span>"
        for g in (movie.get("genres") or [])[:2]
        if isinstance(g, str) and g
    )
    year = html.escape(str(movie.get("year") or ""))
    valid_candidates = _extract_valid_candidates(movie)

    trailer_parts = []
    if valid_candidates:
        primary = valid_candidates[0]
        primary_url = html.escape(primary["url"], quote=True)
        primary_label = "▶ Official Trailer" if primary["official"] else "▶ Watch Trailer"
        primary_title = (
            "Official YouTube trailer (availability may vary by region)"
            if primary["official"]
            else "YouTube trailer (availability may vary by region)"
        )
        trailer_parts.append(
            f'<a class="trailer" href="{primary_url}" title="{primary_title}" '
            f'target="_blank" rel="noopener noreferrer">{primary_label}</a>'
        )
        alt_items = valid_candidates[1:4]
        if alt_items:
            official_num = 2 if primary["official"] else 1
            alt_num = 1
            alt_links = []
            for item in alt_items:
                if item["official"]:
                    label = f"Official {official_num}"
                    tip = f"Alternative official YouTube trailer {official_num} (may be region-restricted)"
                    official_num += 1
                else:
                    label = f"Alt {alt_num}"
                    tip = f"Alternative YouTube trailer {alt_num} (may be region-restricted)"
                    alt_num += 1
                alt_links.append(
                    f'<a class="trailer-alt" href="{html.escape(item["url"], quote=True)}" '
                    f'title="{tip}" aria-label="{tip}" '
                    f'target="_blank" rel="noopener noreferrer">{label}</a>'
                )
            trailer_parts.append(f'<div class="trailer-alts">{"".join(alt_links)}</div>')
        trailer_parts.append(
            '<div class="trailer-note">Some YouTube trailers may be region-restricted.</div>'
        )

    search_url = youtube_trailer_search_url(movie.get("title"), movie.get("year"))
    if is_valid_youtube_search_url(search_url):
        safe_search = html.escape(search_url, quote=True)
        trailer_parts.append(
            f'<a class="trailer-search" href="{safe_search}" '
            f'target="_blank" rel="noopener noreferrer">Find another trailer on YouTube</a>'
        )

    trailer = f'<div class="trailer-wrap">{"".join(trailer_parts)}</div>' if trailer_parts else ""
    return (
        f'<div class="card"><div class="poster-wrap">{image}{badge}{lang_tag}'
        f'<div class="over">{overview}</div></div>'
        f'<div class="meta"><div class="t">{title}</div><div class="sub">{year}</div>'
        f'<div class="chips">{chips}</div>{trailer}</div></div>'
    )


def section_header(eyebrow, title, subtitle=None):
    sub_html = f'<p class="section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="section-head"><span class="section-eyebrow">{html.escape(eyebrow)}</span>'
        f'<h2 class="section-title">{html.escape(title)}</h2>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title, body):
    st.markdown(
        f'<div class="empty-state"><div class="empty-title">{html.escape(title)}</div>'
        f'<div class="empty-body">{html.escape(body)}</div></div>',
        unsafe_allow_html=True,
    )


def _extract_valid_candidates(movie):
    """Return deduplicated valid YouTube trailer candidate dicts for hero/details views."""
    raw_candidates = movie.get("trailer_candidates")
    items = []
    if isinstance(raw_candidates, (list, tuple)):
        for item in raw_candidates:
            if isinstance(item, dict):
                items.append({"url": item.get("url"), "official": item.get("official") is True})
    legacy_raw = movie.get("trailer_urls")
    legacy_urls = list(legacy_raw) if isinstance(legacy_raw, (list, tuple)) else []
    if not legacy_urls and movie.get("trailer_url"):
        legacy_urls = [movie.get("trailer_url")]
    items.extend({"url": url, "official": False} for url in legacy_urls)

    valid, by_url = [], {}
    for item in items:
        url = item.get("url")
        if not is_valid_youtube_watch_url(url):
            continue
        is_official = item.get("official") is True
        if url in by_url:
            if is_official and not by_url[url]["official"]:
                by_url[url]["official"] = True
            continue
        entry = {"url": url, "official": is_official}
        by_url[url] = entry
        valid.append(entry)
    return valid


def render_hero(movie=None):
    """Render a cinematic backdrop hero banner from real TMDB data (or branded fallback)."""
    if not movie:
        st.markdown(
            '<div class="hero-banner hero-fallback-bg"><div class="hero-scrim"></div>'
            '<div class="hero-body">'
            '<div class="hero-eyebrow"><span class="hero-eyebrow-dot"></span>CineVault Discovery</div>'
            '<h1 class="hero-title">Discover Your Next Favorite Film</h1>'
            '<p class="hero-overview">Explore worldwide releases, get personalized matrix-factorization '
            'recommendations, and jump straight into trailers. Connect a free TMDB API key to unlock '
            'live backdrops, worldwide search, and latest releases.</p>'
            '<div class="hero-actions">'
            '<span class="meta-pill">Worldwide Catalog</span>'
            '<span class="meta-pill">MovieLens ML</span>'
            '<span class="meta-pill">Trailer Fallbacks</span>'
            '</div></div></div>',
            unsafe_allow_html=True,
        )
        return

    bg_url = _safe_image_url(movie.get("backdrop")) or _safe_image_url(movie.get("poster"))
    bg_class = "hero-banner" if bg_url else "hero-banner hero-fallback-bg"
    bg_style = f' style="background-image:url(\'{html.escape(bg_url, quote=True)}\');"' if bg_url else ""

    title = html.escape(movie.get("title") or "Featured Movie")
    overview = html.escape((movie.get("overview") or "Explore full details and trailer options below.")[:280])
    rating = movie.get("rating") or 0
    year = html.escape(str(movie.get("year") or ""))
    lang = html.escape((movie.get("language") or "").upper())

    pills = []
    if rating:
        pills.append(f'<span class="meta-pill meta-rating">★ {rating:.1f} / 10</span>')
    if year:
        pills.append(f'<span class="meta-pill">{year}</span>')
    if lang:
        pills.append(f'<span class="meta-pill">{lang}</span>')
    for g in (movie.get("genres") or [])[:3]:
        if isinstance(g, str) and g:
            pills.append(f'<span class="meta-pill">{html.escape(g)}</span>')

    candidates = _extract_valid_candidates(movie)
    actions = []
    note = ""
    if candidates:
        primary = candidates[0]
        label = "Official Trailer" if primary["official"] else "Watch Trailer"
        actions.append(
            f'<a class="btn-hero-primary" href="{html.escape(primary["url"], quote=True)}" '
            f'target="_blank" rel="noopener noreferrer">{PLAY_SVG} {label}</a>'
        )
        note = '<div class="hero-note">Some YouTube trailers may be region-restricted.</div>'
    search_url = youtube_trailer_search_url(movie.get("title"), movie.get("year"))
    if is_valid_youtube_search_url(search_url):
        btn_cls = "btn-hero-secondary" if candidates else "btn-hero-primary"
        actions.append(
            f'<a class="{btn_cls}" href="{html.escape(search_url, quote=True)}" '
            f'target="_blank" rel="noopener noreferrer">Find another trailer on YouTube</a>'
        )

    st.markdown(
        f'<div class="{bg_class}"{bg_style}><div class="hero-scrim"></div>'
        f'<div class="hero-body">'
        f'<div class="hero-eyebrow"><span class="hero-eyebrow-dot"></span>Featured Release</div>'
        f'<h1 class="hero-title">{title}</h1>'
        f'<div class="hero-meta">{"".join(pills)}</div>'
        f'<p class="hero-overview">{overview}</p>'
        f'<div class="hero-actions">{"".join(actions)}</div>{note}'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def render_movie_details(movie):
    """Render an elevated cinematic details panel with full metadata and trailer options."""
    bg_url = _safe_image_url(movie.get("backdrop")) or _safe_image_url(movie.get("poster"))
    bg_style = f' style="background-image:url(\'{html.escape(bg_url, quote=True)}\');"' if bg_url else ""
    title = html.escape(movie.get("title") or "Untitled")
    poster_url = _safe_image_url(movie.get("poster"))
    if poster_url:
        poster_html = (
            f'<div class="detail-poster"><img src="{html.escape(poster_url, quote=True)}" '
            f'alt="{title}"></div>'
        )
    else:
        poster_html = f'<div class="detail-poster"><div class="ph">{title}</div></div>'

    pills = []
    rating = movie.get("rating") or 0
    if rating:
        votes = movie.get("votes")
        vote_txt = f" ({int(votes):,} votes)" if votes else ""
        pills.append(f'<span class="meta-pill meta-rating">★ {rating:.1f} / 10{vote_txt}</span>')
    release = movie.get("release_date") or movie.get("year")
    if release:
        pills.append(f'<span class="meta-pill">{html.escape(str(release))}</span>')
    lang = movie.get("language") or ""
    if lang:
        pills.append(f'<span class="meta-pill">{html.escape(lang.upper())}</span>')
    for g in (movie.get("genres") or [])[:4]:
        if isinstance(g, str) and g:
            pills.append(f'<span class="meta-pill">{html.escape(g)}</span>')

    overview = html.escape(movie.get("overview") or "No overview available for this movie.")

    candidates = _extract_valid_candidates(movie)
    t_parts = []
    if candidates:
        primary = candidates[0]
        p_label = "Official Trailer" if primary["official"] else "Watch Trailer"
        t_parts.append(
            f'<a class="btn-hero-primary" href="{html.escape(primary["url"], quote=True)}" '
            f'target="_blank" rel="noopener noreferrer">{PLAY_SVG} {p_label}</a>'
        )
        official_num = 2 if primary["official"] else 1
        alt_num = 1
        for item in candidates[1:4]:
            if item["official"]:
                label = f"Official {official_num}"
                official_num += 1
            else:
                label = f"Alt {alt_num}"
                alt_num += 1
            t_parts.append(
                f'<a class="btn-hero-secondary" href="{html.escape(item["url"], quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">{label}</a>'
            )

    search_url = youtube_trailer_search_url(movie.get("title"), movie.get("year"))
    if is_valid_youtube_search_url(search_url):
        t_parts.append(
            f'<a class="btn-hero-secondary" href="{html.escape(search_url, quote=True)}" '
            f'target="_blank" rel="noopener noreferrer">Find another trailer on YouTube</a>'
        )

    note = (
        '<div class="hero-note">Some YouTube trailers may be region-restricted.</div>'
        if candidates
        else ""
    )

    st.markdown(
        f'<div class="detail-panel"{bg_style}><div class="detail-scrim">'
        f'{poster_html}'
        f'<div class="detail-content">'
        f'<h3 class="detail-title">{title}</h3>'
        f'<div class="hero-meta">{"".join(pills)}</div>'
        f'<p class="detail-overview">{overview}</p>'
        f'<div class="detail-trailers">{"".join(t_parts)}</div>{note}'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )


def render_collection_explorer(movies, key):
    """Compact selector to inspect full details and trailer options for any movie in a collection."""
    if not movies:
        return
    labels = [f"{m.get('title', 'Untitled')} ({m.get('year') or 'N/A'})" for m in movies]
    choice = st.selectbox(
        "Inspect movie details",
        ["Select a movie to explore..."] + labels,
        key=key,
    )
    if choice != "Select a movie to explore...":
        selected = movies[labels.index(choice)]
        render_movie_details(selected)


def with_trailers(movies):
    """Return shallow copies of movie dicts with ranked YouTube trailer candidates attached."""
    if not TMDB_KEY or not movies:
        return movies
    tmdb_ids = tuple(
        sorted(
            {
                mid
                for m in movies
                if not m.get("trailer_candidates")
                and not m.get("trailer_urls")
                and not m.get("trailer_url")
                and isinstance((mid := m.get("tmdb_id") or m.get("id")), int)
                and not isinstance(mid, bool)
                and mid > 0
            }
        )
    )
    trailers = {}
    if tmdb_ids:
        try:
            trailers = tmdb_trailers(TMDB_KEY, tmdb_ids)
        except TMDBError:
            trailers = {}
    enriched = []
    for m in movies:
        card = dict(m)
        if not card.get("trailer_candidates") and not card.get("trailer_urls") and not card.get("trailer_url"):
            mid = card.get("tmdb_id") or card.get("id")
            candidates = trailers.get(mid)
            if candidates:
                card["trailer_candidates"] = candidates
                card["trailer_urls"] = [c["url"] for c in candidates]
                card["trailer_url"] = candidates[0]["url"]
        enriched.append(card)
    return enriched


def show_cards(movies):
    cards = with_trailers(movies)
    st.markdown(f'<div class="grid">{"".join(card_html(m) for m in cards)}</div>', unsafe_allow_html=True)
    return cards


# ---------------------------------------------------------------------------
# Data and models (unchanged backend integrations & caching)
# ---------------------------------------------------------------------------
def get_tmdb_key():
    try:
        key = st.secrets.get("TMDB_API_KEY")
    except Exception:  # no secrets file
        key = None
    return key or os.environ.get("TMDB_API_KEY")


TMDB_KEY = get_tmdb_key()


@st.cache_data(ttl=3600, show_spinner=False)
def tmdb_search(key, query):
    return TMDBClient(key).search(query)


@st.cache_data(ttl=86400, show_spinner=False)
def tmdb_genres(key):
    return TMDBClient(key).genres()


@st.cache_data(ttl=1800, show_spinner=False)
def tmdb_new(key, language, genre_id, days):
    return TMDBClient(key).new_releases(language=language, genre_id=genre_id, days=days)


@st.cache_data(ttl=3600, show_spinner=False)
def tmdb_recs(key, movie_id):
    return TMDBClient(key).recommendations(movie_id)


@st.cache_data(ttl=86400, show_spinner=False)
def tmdb_trailers(key, movie_ids):
    return TMDBClient(key).trailer_candidates_many(movie_ids)


@st.cache_data(ttl=86400, show_spinner=False)
def tmdb_details(key, movie_ids):
    return TMDBClient(key).details_many(movie_ids)


@st.cache_data(show_spinner="Loading MovieLens dataset...")
def get_movielens():
    return load_data(), load_links(DEFAULT_DATA_DIR)


@st.cache_resource(show_spinner="Training recommendation models...")
def get_models(_ratings, _movies):
    return MFRecommender(n_factors=30).fit(_ratings), ContentRecommender(_movies)


@st.cache_resource(show_spinner=False)
def get_ml_info(_ratings, _movies):
    """{movieId: title, year, genres, average rating} for building cards."""
    means = _ratings.groupby("movieId")["rating"].mean()
    info = {}
    for row in _movies.itertuples():
        info[int(row.movieId)] = {
            "title": row.title,
            "year": "" if pd.isna(row.year) else int(row.year),
            "genres": row.genres,
            "rating": float(means.get(row.movieId, 0)),
        }
    return info


@st.cache_resource(show_spinner=False)
def get_search_index(_movies):
    """Precompute normalized title index once for fast fuzzy MovieLens search."""
    return build_search_index(_movies)


def genre_names(movie, id_to_name):
    return [id_to_name[g] for g in movie.get("genre_ids", []) if g in id_to_name]


def movielens_cards(movie_ids, ml_info, links):
    """Cards for MovieLens movies, enriched with TMDB artwork and details when a key is set."""
    posters = movielens_posters(movie_ids, links)
    cards = []
    for mid in movie_ids:
        card = dict(ml_info[mid])
        if mid in links:
            card["tmdb_id"] = links[mid]
        extra = posters.get(mid)
        if extra:
            card.update(
                poster=extra["poster"],
                backdrop=extra.get("backdrop"),
                overview=extra["overview"],
                language=extra["language"],
                release_date=extra.get("release_date"),
                votes=extra.get("votes"),
            )
        cards.append(card)
    return cards


def thumb(movie_poster):
    if movie_poster:
        st.image(movie_poster, width=52)


def movielens_posters(movie_ids, links):
    """Return {movieId: tmdb_details_dict} using cached TMDB lookups."""
    if not TMDB_KEY or not movie_ids:
        return {}
    tmdb_ids = {int(mid): links[int(mid)] for mid in movie_ids if int(mid) in links}
    unique_tmdb_ids = tuple(sorted(set(tmdb_ids.values())))
    if not unique_tmdb_ids:
        return {}
    try:
        fetched = tmdb_details(TMDB_KEY, unique_tmdb_ids)
    except TMDBError:
        fetched = {}
    return {mid: fetched[t] for mid, t in tmdb_ids.items() if t in fetched}


def render_search_poster(poster_url, title):
    """Render a consistent 2:3 poster thumbnail or clean CineVault fallback placeholder."""
    safe_url = _safe_image_url(poster_url)
    safe_title = html.escape(str(title or "Untitled"))
    if safe_url:
        st.markdown(
            f'<img class="search-poster" loading="lazy" '
            f'src="{html.escape(safe_url, quote=True)}" alt="{safe_title}">',
            unsafe_allow_html=True,
        )
    else:
        short_label = html.escape(str(title or "No Poster")[:24])
        st.markdown(
            f'<div class="search-poster-ph" title="{safe_title}">{short_label}</div>',
            unsafe_allow_html=True,
        )


NO_KEY_HELP = (
    "This section requires a free TMDB API key.\n\n"
    "1. Create an account at themoviedb.org and request a key under Settings -> API.\n"
    "2. Set `TMDB_API_KEY` as an environment variable or in `.streamlit/secrets.toml`.\n"
    "3. Never hardcode your API key or commit it to GitHub."
)

if "tmdb_ratings" not in st.session_state:
    st.session_state.tmdb_ratings = {}
if "my_ratings" not in st.session_state:
    st.session_state.my_ratings = {}

# ---------------------------------------------------------------------------
# Sidebar navigation & status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="brand"><div class="brand-mark">{BRAND_SVG}</div>'
        '<div><div class="brand-name">CineVault</div>'
        '<div class="brand-tag">Movie Recommender</div></div></div>'
        '<div class="nav-label">Navigation</div>',
        unsafe_allow_html=True,
    )
    active_page = st.radio(
        "Navigation",
        NAV_ITEMS,
        label_visibility="collapsed",
        key="nav_page",
    )

    api_dot = "dot-ok" if TMDB_KEY else "dot-warn"
    api_label = "Connected" if TMDB_KEY else "No API Key"
    st.markdown(
        f'<div class="side-stats">'
        f'<div class="side-stat-row"><span>TMDB API</span>'
        f'<span class="side-stat-val"><span class="status-dot {api_dot}"></span>{api_label}</span></div>'
        f'<div class="side-stat-row"><span>TMDB Rated</span>'
        f'<span class="side-stat-val">{len(st.session_state.tmdb_ratings)}</span></div>'
        f'<div class="side-stat-row"><span>MovieLens Rated</span>'
        f'<span class="side-stat-val">{len(st.session_state.my_ratings)}</span></div>'
        f'</div>'
        '<div class="side-foot">Powered by MovieLens (GroupLens) and TMDB. '
        'This product uses the TMDB API but is not endorsed or certified by TMDB.</div>',
        unsafe_allow_html=True,
    )

genre_map, id_to_genre = {}, {}
if TMDB_KEY:
    try:
        genre_map = tmdb_genres(TMDB_KEY)
        id_to_genre = {v: k for k, v in genre_map.items()}
    except TMDBError as exc:
        st.error(str(exc))


def with_genres(movies):
    enriched = []
    for m in movies:
        copy = dict(m)
        copy["genres"] = genre_names(copy, id_to_genre)
        enriched.append(copy)
    return enriched


# ---------------------------------------------------------------------------
# Page 1: Discover (Hero + Curated Collections)
# ---------------------------------------------------------------------------
if active_page == "Discover":
    trending = []
    if TMDB_KEY:
        try:
            trending = with_genres(tmdb_new(TMDB_KEY, None, None, 120))
        except TMDBError as exc:
            st.error(str(exc))

    hero_movie = None
    if trending:
        hero_candidates = [m for m in trending if m.get("backdrop")] or trending
        hero_movie = with_trailers([hero_candidates[0]])[0]

    render_hero(hero_movie)

    if hero_movie:
        if "show_hero_details" not in st.session_state:
            st.session_state.show_hero_details = False
        col_btn, _ = st.columns([1.4, 5])
        toggle_label = "Hide Details" if st.session_state.show_hero_details else "Explore Movie"
        if col_btn.button(toggle_label, key="hero_explore"):
            st.session_state.show_hero_details = not st.session_state.show_hero_details
            st.rerun()
        if st.session_state.show_hero_details:
            render_movie_details(hero_movie)

    if TMDB_KEY:
        section_header(
            "Now Trending",
            "Latest Releases",
            "Recent popular movies worldwide, updated directly from TMDB.",
        )
        if trending:
            trending_cards = show_cards(trending[:10])
            render_collection_explorer(trending_cards, key="explore_discover_latest")
        else:
            render_empty_state(
                "No trending releases found",
                "TMDB returned no recent movies right now. Try again shortly or open Latest Releases to adjust filters.",
            )
    else:
        render_empty_state("Connect TMDB for Live Releases", NO_KEY_HELP)

    section_header(
        "Critically Acclaimed",
        "Popular Classics",
        "Top Bayesian-weighted picks from the MovieLens community dataset.",
    )
    (ratings, movies), links = get_movielens()
    ml_info = get_ml_info(ratings, movies)
    top = popular_movies(ratings, movies, n=10, min_ratings=50)
    classic_cards = show_cards(movielens_cards([int(m) for m in top["movieId"]], ml_info, links))
    render_collection_explorer(classic_cards, key="explore_discover_classics")


# ---------------------------------------------------------------------------
# Page 2: Worldwide Picks
# ---------------------------------------------------------------------------
elif active_page == "Worldwide Picks":
    section_header(
        "Personalized Discovery",
        "Worldwide Recommendations",
        "Search and rate films from any country to generate tailored TMDB recommendations.",
    )
    if not TMDB_KEY:
        render_empty_state("TMDB API Key Required", NO_KEY_HELP)
    else:
        left, right = st.columns([1.08, 1], gap="large")
        with left:
            st.markdown("#### 1. Search and Rate Movies")
            query = st.text_input(
                "Search any movie worldwide",
                placeholder="Search e.g. RRR, Parasite, Amelie, Interstellar...",
                key="world_query",
            )
            if query:
                try:
                    found = tmdb_search(TMDB_KEY, query)[:6]
                except TMDBError as exc:
                    st.error(str(exc))
                    found = None
                if found is not None and not found:
                    render_empty_state(
                        "No movies found",
                        f"No TMDB match for '{query}'. Try another title or spelling.",
                    )
                for movie in found or []:
                    with st.container(border=True):
                        c0, c1, c2 = st.columns([0.9, 2.8, 2.4], vertical_alignment="center")
                        with c0:
                            thumb(movie["poster_small"])
                        safe_title = html.escape(movie["title"])
                        safe_year = html.escape(str(movie["year"] or "Year N/A"))
                        safe_lang = html.escape(movie["language"].upper() or "N/A")
                        c1.markdown(
                            f"**{safe_title}**  \n"
                            f"<span style='color:#A1A1AA;font-size:0.82rem'>"
                            f"{safe_year} · {safe_lang}"
                            f"</span>",
                            unsafe_allow_html=True,
                        )
                        rating = c2.select_slider(
                            "Rating",
                            options=RATING_OPTIONS,
                            value=4,
                            key=f"tr{movie['id']}",
                            label_visibility="collapsed",
                        )
                        if c2.button("Add Rating", key=f"ta{movie['id']}", use_container_width=True):
                            st.session_state.tmdb_ratings[movie["id"]] = {
                                "title": movie["title"],
                                "rating": rating,
                                "poster": movie["poster_small"],
                            }
                            st.rerun()

        with right:
            st.markdown("#### 2. Your Taste Profile")
            if st.session_state.tmdb_ratings:
                for mid, item in list(st.session_state.tmdb_ratings.items()):
                    with st.container(border=True):
                        c0, c1, c2 = st.columns([0.8, 4.6, 0.9], vertical_alignment="center")
                        with c0:
                            thumb(item["poster"])
                        safe_item_title = html.escape(item["title"])
                        c1.markdown(
                            f"**{safe_item_title}**  \n"
                            f"<span style='color:#FDE68A;font-size:0.82rem'>Rated {item['rating']} / 5</span>",
                            unsafe_allow_html=True,
                        )
                        if c2.button("Remove", key=f"td{mid}"):
                            del st.session_state.tmdb_ratings[mid]
                            st.rerun()
            else:
                render_empty_state(
                    "Your rating list is empty",
                    "Search for movies you have watched on the left and rate at least two 3.5 or higher.",
                )

            f_lang, f_n = st.columns(2)
            lang_name = f_lang.selectbox("Recommendation language", list(LANGUAGES), key="rec_lang")
            n = f_n.slider("Number of picks", 5, 20, 10, key="rec_n")
            get_clicked = st.button(
                "Generate Recommendations",
                type="primary",
                key="get_world",
                use_container_width=True,
            )

        if get_clicked:
            liked = {m: v["rating"] for m, v in st.session_state.tmdb_ratings.items()}
            if sum(1 for r in liked.values() if r >= 3.5) < 2:
                st.warning("Rate at least 2 movies 3.5 or higher so we know what you enjoy.")
            else:
                try:
                    with st.spinner("Curating personalized recommendations..."):
                        recs = aggregate_recommendations(
                            liked,
                            lambda mid: tmdb_recs(TMDB_KEY, mid),
                            n=n,
                            language=LANGUAGES[lang_name],
                        )
                except TMDBError as exc:
                    st.error(str(exc))
                    recs = []
                if recs:
                    section_header(
                        "Tailored For You",
                        "Recommended Movies",
                        "Ranked from overlapping recommendations across movies you rated highly.",
                    )
                    rec_cards = show_cards(with_genres([m for m, _ in recs]))
                    render_collection_explorer(rec_cards, key="explore_world_recs")
                else:
                    render_empty_state(
                        "No matching recommendations",
                        "Try switching the language filter to 'Any language' or adding more highly rated movies.",
                    )


# ---------------------------------------------------------------------------
# Page 3: Latest Releases
# ---------------------------------------------------------------------------
elif active_page == "Latest Releases":
    section_header(
        "Global Cinema",
        "Latest Releases",
        "Filter recent theatrical and streaming releases by original language, genre, and timeframe.",
    )
    if not TMDB_KEY:
        render_empty_state("TMDB API Key Required", NO_KEY_HELP)
    else:
        with st.container(border=True):
            f1, f2, f3 = st.columns(3)
            lang_name = f1.selectbox("Language", list(LANGUAGES), key="new_lang")
            genre_name = f2.selectbox("Genre", ["Any genre"] + list(genre_map), key="new_genre")
            days = f3.slider("Released within the last (days)", 30, 365, 120, key="new_days")
        try:
            with st.spinner("Loading latest releases..."):
                latest = tmdb_new(TMDB_KEY, LANGUAGES[lang_name], genre_map.get(genre_name), days)
        except TMDBError as exc:
            st.error(str(exc))
            latest = []
        if latest:
            latest_cards = show_cards(with_genres(latest[:20]))
            render_collection_explorer(latest_cards, key="explore_latest")
        else:
            render_empty_state(
                "No releases match your filters",
                "Try expanding the release window or selecting a broader language or genre.",
            )


# ---------------------------------------------------------------------------
# Page 4: MovieLens Studio
# ---------------------------------------------------------------------------
else:
    section_header(
        "Machine Learning Lab",
        "MovieLens Studio",
        "Explore collaborative filtering (ALS matrix factorization), TF-IDF genre similarity, and Bayesian popularity on ~9,700 movies.",
    )
    (ratings, movies), links = get_movielens()
    svd, content = get_models(ratings, movies)
    ml_info = get_ml_info(ratings, movies)
    search_index = get_search_index(movies)

    sub_rec, sub_sim, sub_pop = st.tabs(
        ["Personal Recommendations", "Similar Movies", "Popular Movies"]
    )

    with sub_rec:
        left, right = st.columns([1.15, 0.95], gap="large")
        with left:
            st.markdown("#### 1. Rate Movies You Have Seen")
            query = st.text_input(
                "Search the MovieLens catalog",
                placeholder="e.g. The Matrix, Paradise, Spider-Man, toy story...",
                key="ml_query",
            )
            if not query or not query.strip():
                render_empty_state(
                    "Search the full MovieLens catalog",
                    "Enter a full or partial title (case, spacing, and punctuation insensitive) to find movies and view posters.",
                )
            else:
                all_matches = search_movies(
                    movies,
                    query,
                    threshold=FUZZY_MATCH_THRESHOLD,
                    search_index=search_index,
                )
                total_matches = len(all_matches)
                if total_matches == 0:
                    render_empty_state(
                        "No sufficiently similar movies found",
                        f"No MovieLens title reached at least {FUZZY_MATCH_THRESHOLD}% similarity for '{query}'. "
                        "Try a clearer title or check your spelling.",
                    )
                else:
                    show_all = False
                    if total_matches > 20:
                        show_all = st.checkbox(
                            f"Show all {total_matches} matching movies",
                            key="ml_show_all",
                        )
                    displayed = all_matches if show_all else all_matches.head(20)
                    st.markdown(
                        f'<div class="match-count">Showing {len(displayed)} of {total_matches} '
                        f'match{"es" if total_matches != 1 else ""} (≥ {FUZZY_MATCH_THRESHOLD}% similarity)</div>',
                        unsafe_allow_html=True,
                    )
                    displayed_ids = [int(mid) for mid in displayed["movieId"]]
                    search_posters = movielens_posters(displayed_ids, links)

                    for _, row in displayed.iterrows():
                        mid = int(row["movieId"])
                        extra = search_posters.get(mid) or {}
                        poster_url = extra.get("poster") or extra.get("poster_small")
                        year_val = row["year"]
                        year_txt = "" if pd.isna(year_val) else str(int(year_val))
                        genres_list = [g for g in (row["genres"] or []) if isinstance(g, str) and g]
                        meta_parts = []
                        if year_txt:
                            meta_parts.append(year_txt)
                        meta_parts.append(", ".join(genres_list) if genres_list else "Genre N/A")
                        meta_line = html.escape(" · ".join(meta_parts))
                        sim_pct = int(round(float(row["similarity"])))
                        safe_row_title = html.escape(str(row["title"]))
                        with st.container(border=True):
                            c0, c1, c2 = st.columns([0.85, 2.55, 2.2], vertical_alignment="center")
                            with c0:
                                render_search_poster(poster_url, row["title"])
                            c1.markdown(
                                f"**{safe_row_title}** "
                                f"<span class='match-badge'>{sim_pct}% match</span>  \n"
                                f"<span style='color:#A1A1AA;font-size:0.8rem'>{meta_line}</span>",
                                unsafe_allow_html=True,
                            )
                            rating = c2.select_slider(
                                "Rating",
                                options=RATING_OPTIONS,
                                value=4,
                                key=f"r{mid}",
                                label_visibility="collapsed",
                            )
                            if c2.button("Add Rating", key=f"a{mid}", use_container_width=True):
                                st.session_state.my_ratings[mid] = rating
                                st.rerun()

        with right:
            st.markdown("#### 2. Your Ratings")
            if st.session_state.my_ratings:
                rated_ids = list(st.session_state.my_ratings.keys())
                rated_posters = movielens_posters(rated_ids, links)
                for mid, r in list(st.session_state.my_ratings.items()):
                    extra = rated_posters.get(int(mid)) or {}
                    poster_url = extra.get("poster") or extra.get("poster_small")
                    with st.container(border=True):
                        c0, c1, c2 = st.columns([0.9, 3.8, 1.1], vertical_alignment="center")
                        with c0:
                            render_search_poster(poster_url, ml_info[mid]["title"])
                        safe_ml_title = html.escape(ml_info[mid]["title"])
                        c1.markdown(
                            f"**{safe_ml_title}**  \n"
                            f"<span style='color:#FDE68A;font-size:0.82rem'>Rated {r} / 5</span>",
                            unsafe_allow_html=True,
                        )
                        if c2.button("Remove", key=f"d{mid}"):
                            del st.session_state.my_ratings[mid]
                            st.rerun()
            else:
                render_empty_state(
                    "No MovieLens ratings yet",
                    "Search on the left and add at least 3 movies for accurate personalized picks.",
                )
            n_ml = st.slider("Number of recommendations", 5, 20, 10, key="ml_n")
            ml_clicked = st.button(
                "Generate Personal Picks",
                type="primary",
                key="get_ml",
                use_container_width=True,
            )

        if ml_clicked:
            if len(st.session_state.my_ratings) < 3:
                st.warning("Add at least 3 rated movies for better recommendations.")
            else:
                recs = svd.recommend_for_ratings(st.session_state.my_ratings, n_ml)
                section_header(
                    "Collaborative Filtering",
                    "Personal Recommendations",
                    "Predicted using biased ALS matrix factorization on your ratings.",
                )
                with st.spinner("Loading movie cards and artwork..."):
                    personal_cards = show_cards(movielens_cards([mid for mid, _ in recs], ml_info, links))
                    render_collection_explorer(personal_cards, key="explore_ml_personal")

    with sub_sim:
        q = st.text_input(
            "Find movies with similar genres",
            key="sim_q",
            placeholder="e.g. toy story, dark knight, pulp fiction...",
        )
        if q:
            title = content.find_title(q)
            if title is None:
                render_empty_state(
                    "No sufficiently similar movies found",
                    f"No MovieLens title reached at least {FUZZY_MATCH_THRESHOLD}% similarity for '{q}'. "
                    "Try a clearer title or check your spelling.",
                )
            else:
                section_header(
                    "Content Similarity",
                    f"Similar to {title.title()}",
                    "Ranked using TF-IDF genre vectors and cosine similarity.",
                )
                similar = content.similar_to(title, 10)
                sim_cards = show_cards(movielens_cards([int(m) for m in similar["movieId"]], ml_info, links))
                render_collection_explorer(sim_cards, key="explore_ml_sim")
        else:
            render_empty_state(
                "Search a title to find matches",
                "Enter any MovieLens movie above to discover genre-similar films.",
            )

    with sub_pop:
        min_votes = st.slider("Minimum number of ratings", 10, 200, 50, key="pop_min_votes")
        top = popular_movies(ratings, movies, n=20, min_ratings=min_votes)
        pop_cards = show_cards(movielens_cards([int(m) for m in top["movieId"]], ml_info, links))
        render_collection_explorer(pop_cards, key="explore_ml_pop")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="footer">'
    'CineVault · Movie data provided by MovieLens (GroupLens) and The Movie Database (TMDB). '
    'This product uses the TMDB API but is not endorsed or certified by TMDB.'
    '</div>',
    unsafe_allow_html=True,
)
