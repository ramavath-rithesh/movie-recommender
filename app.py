"""Streamlit web app for CineVault — Intelligent Cinema Experience.

Run with:  streamlit run app.py

Sections:
    1. Discover         - holographic cinematic hero, trending & classics carousels
    2. Worldwide Picks  - rate any movie from TMDB, get curated recommendations (needs TMDB key)
    3. Latest Releases  - filterable new releases from any country (needs TMDB key)
    4. MovieLens Studio - ALS matrix factorization, content similarity, fuzzy search & popularity
"""

import html
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

_RECOMMENDER_PATH = SRC_DIR / "recommender.py"
_REQUIRED_RECOMMENDER_EXPORTS = (
    "FUZZY_MATCH_THRESHOLD",
    "ContentRecommender",
    "MFRecommender",
    "build_search_index",
    "classify_tmdb_match",
    "popular_movies",
    "rank_tmdb_results",
    "search_movies",
    "split_query_year",
)


def _load_recommender():
    """Load `src/recommender.py`, reloading if Streamlit hot-reload left a stale module in sys.modules."""
    try:
        mod = importlib.import_module("recommender")
    except ModuleNotFoundError as exc:
        if exc.name != "recommender":
            raise
        mod = None
    mod_file = getattr(mod, "__file__", None) if mod is not None else None
    wrong_path = mod is None or not mod_file or Path(mod_file).resolve() != _RECOMMENDER_PATH.resolve()
    missing_exports = (
        list(_REQUIRED_RECOMMENDER_EXPORTS)
        if mod is None
        else [name for name in _REQUIRED_RECOMMENDER_EXPORTS if not hasattr(mod, name)]
    )
    if wrong_path or missing_exports:
        if not wrong_path and getattr(mod, "__spec__", None) is not None:
            mod = importlib.reload(mod)
        else:
            spec = importlib.util.spec_from_file_location("recommender", _RECOMMENDER_PATH)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create module spec for {_RECOMMENDER_PATH}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules["recommender"] = mod
            spec.loader.exec_module(mod)
    return mod


_recommender = _load_recommender()
from data_loader import DEFAULT_DATA_DIR, load_data, load_links  # noqa: E402
FUZZY_MATCH_THRESHOLD = _recommender.FUZZY_MATCH_THRESHOLD
ContentRecommender = _recommender.ContentRecommender
MFRecommender = _recommender.MFRecommender
build_search_index = _recommender.build_search_index
classify_tmdb_match = _recommender.classify_tmdb_match
popular_movies = _recommender.popular_movies
rank_tmdb_results = _recommender.rank_tmdb_results
search_movies = _recommender.search_movies
split_query_year = _recommender.split_query_year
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
NAV_CONFIG = [
    ("Discover", ":material/explore:"),
    ("Worldwide Picks", ":material/public:"),
    ("Latest Releases", ":material/new_releases:"),
    ("MovieLens Studio", ":material/auto_awesome:"),
]
NAV_ITEMS = [name for name, _ in NAV_CONFIG]

st.set_page_config(
    page_title="CineVault — Intelligent Cinema Experience",
    page_icon=":material/movie:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design system: Space Grotesk + Inter, Holographic Midnight Navy
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --bg: #050811;
  --bg-mid: #080E1E;
  --bg-card: #0F172A;
  --bg-elevated: #162138;
  --glass: rgba(12, 19, 36, 0.78);
  --border: rgba(125, 211, 252, 0.14);
  --border-strong: rgba(139, 92, 246, 0.36);
  --cyan: #22D3EE;
  --blue: #3B82F6;
  --violet: #8B5CF6;
  --purple: #A78BFA;
  --text: #F8FAFC;
  --text-soft: #CBD5E1;
  --text-muted: #94A3B8;
  --holo-grad: linear-gradient(120deg, #22D3EE 0%, #3B82F6 52%, #8B5CF6 100%);
  --holo-soft: linear-gradient(120deg, rgba(34, 211, 238, 0.22) 0%, rgba(59, 130, 246, 0.18) 52%, rgba(139, 92, 246, 0.24) 100%);
  --radius: 16px;
  --radius-lg: 24px;
  --shadow-deep: 0 24px 60px rgba(1, 4, 14, 0.72);
  --shadow-card: 0 12px 30px rgba(1, 4, 14, 0.56);
  --shadow-hover: 0 22px 48px rgba(1, 4, 14, 0.82), 0 0 28px rgba(34, 211, 238, 0.16);
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
  --font-display: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
  --font-body: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Dimensional midnight navy atmosphere */
html, body, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(ellipse 68% 48% at 90% -6%, rgba(34, 211, 238, 0.15), transparent 62%),
    radial-gradient(ellipse 58% 46% at 6% 8%, rgba(139, 92, 246, 0.16), transparent 60%),
    radial-gradient(ellipse 46% 36% at 52% 96%, rgba(59, 130, 246, 0.10), transparent 64%),
    linear-gradient(180deg, #050811 0%, #080E1E 48%, #060A16 100%);
  background-attachment: fixed;
  color: var(--text);
  font-family: var(--font-body);
}

[data-testid="stHeader"] {
  background: rgba(5, 8, 17, 0.62);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border-bottom: 1px solid rgba(125, 211, 252, 0.1);
}

[data-testid="stAppViewContainer"] .main .block-container {
  max-width: 1400px;
  padding: 1.7rem 2.4rem 3.5rem;
  overflow-x: hidden;
}

h1, h2, h3, h4 {
  font-family: var(--font-display);
  color: var(--text);
  letter-spacing: -0.025em;
}

p, span, label {
  font-family: var(--font-body);
  color: var(--text);
}

/* -------------------------------------------------------------------------
 * Priority 1: Custom Floating Glassmorphic Sidebar & Large Nav Buttons
 * ------------------------------------------------------------------------- */
[data-testid="stSidebar"] {
  width: 318px !important;
  min-width: 300px !important;
  background: transparent !important;
  border-right: none !important;
  padding: 14px 0 14px 14px !important;
}

[data-testid="stSidebar"] > div:first-child {
  height: calc(100vh - 28px);
  border-radius: 24px;
  background:
    radial-gradient(ellipse 90% 35% at 50% 0%, rgba(34, 211, 238, 0.14), transparent 65%),
    radial-gradient(ellipse 80% 35% at 50% 100%, rgba(139, 92, 246, 0.14), transparent 65%),
    linear-gradient(180deg, rgba(13, 20, 40, 0.90) 0%, rgba(8, 12, 24, 0.95) 100%);
  backdrop-filter: blur(26px) saturate(138%);
  -webkit-backdrop-filter: blur(26px) saturate(138%);
  border: 1px solid rgba(125, 211, 252, 0.2);
  box-shadow:
    0 26px 64px rgba(0, 0, 0, 0.68),
    inset 0 1px 0 rgba(255, 255, 255, 0.12),
    inset 0 0 32px rgba(59, 130, 246, 0.05);
  padding: 22px 18px 20px !important;
  display: flex;
  flex-direction: column;
  overflow-y: auto;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  gap: 11px;
}

.brand-card {
  padding: 4px 4px 20px;
  margin-bottom: 6px;
  border-bottom: 1px solid rgba(125, 211, 252, 0.14);
}

.brand-row {
  display: flex;
  align-items: center;
  gap: 14px;
}

.brand-mark {
  width: 48px;
  height: 48px;
  border-radius: 15px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--holo-grad);
  box-shadow:
    0 10px 28px rgba(59, 130, 246, 0.42),
    0 0 22px rgba(34, 211, 238, 0.22),
    inset 0 1px 0 rgba(255, 255, 255, 0.45);
  flex-shrink: 0;
}

.brand-name {
  font-family: var(--font-display);
  font-weight: 700;
  font-size: 1.48rem;
  letter-spacing: 0.04em;
  line-height: 1.05;
  background: linear-gradient(115deg, #FFFFFF 8%, #67E8F9 56%, #A78BFA 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.brand-sub {
  font-family: var(--font-body);
  font-size: 0.65rem;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--text-muted);
  margin-top: 5px;
}

.brand-ai-chip {
  margin-top: 13px;
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 11px;
  border-radius: 999px;
  background: rgba(34, 211, 238, 0.1);
  border: 1px solid rgba(34, 211, 238, 0.28);
  font-family: var(--font-display);
  font-size: 0.67rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #67E8F9;
}

.brand-ai-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: var(--cyan);
  box-shadow: 0 0 10px rgba(34, 211, 238, 0.95);
}

.nav-section-label {
  font-family: var(--font-display);
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--text-muted);
  padding: 4px 6px 2px;
}

/* Custom oversized sidebar navigation buttons */
[data-testid="stSidebar"] .stButton > button {
  min-height: 62px !important;
  height: 62px !important;
  padding: 0 20px !important;
  border-radius: 16px !important;
  display: flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  gap: 14px !important;
  font-family: var(--font-display) !important;
  font-size: 1.03rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
  text-align: left !important;
  transition:
    transform 230ms var(--ease),
    background 240ms var(--ease),
    border-color 240ms var(--ease),
    box-shadow 250ms var(--ease),
    color 200ms var(--ease) !important;
}

[data-testid="stSidebar"] .stButton > button p {
  font-family: var(--font-display) !important;
  font-size: 1.03rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
  margin: 0 !important;
}

[data-testid="stSidebar"] .stButton > button [data-testid="stIconMaterial"] {
  font-size: 1.45rem !important;
  width: 24px !important;
  height: 24px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  transition: transform 230ms var(--ease), color 220ms var(--ease);
}

/* Inactive navigation button */
[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
  background: rgba(15, 23, 42, 0.48) !important;
  border: 1px solid rgba(125, 211, 252, 0.1) !important;
  color: #CBD5E1 !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"] p {
  color: #CBD5E1 !important;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
  background: linear-gradient(120deg, rgba(34, 211, 238, 0.11), rgba(59, 130, 246, 0.09), rgba(139, 92, 246, 0.11)) !important;
  border-color: rgba(34, 211, 238, 0.42) !important;
  color: #FFFFFF !important;
  transform: translateY(-2px) !important;
  box-shadow: 0 10px 24px rgba(1, 4, 14, 0.45), 0 0 18px rgba(34, 211, 238, 0.12) !important;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover p,
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover [data-testid="stIconMaterial"] {
  color: #FFFFFF !important;
}

/* Active navigation button */
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: var(--holo-soft) !important;
  border: 1px solid rgba(103, 232, 249, 0.46) !important;
  color: #FFFFFF !important;
  box-shadow:
    inset 4px 0 0 #22D3EE,
    0 12px 28px rgba(1, 4, 14, 0.52),
    0 0 24px rgba(34, 211, 238, 0.16),
    inset 0 1px 0 rgba(255, 255, 255, 0.14) !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] p {
  color: #FFFFFF !important;
  font-weight: 700 !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] [data-testid="stIconMaterial"] {
  color: #67E8F9 !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
  transform: translateY(-2px) !important;
  border-color: rgba(167, 139, 250, 0.65) !important;
  box-shadow:
    inset 4px 0 0 #67E8F9,
    0 14px 32px rgba(1, 4, 14, 0.58),
    0 0 28px rgba(59, 130, 246, 0.24) !important;
}

/* Sidebar system status */
.side-status {
  margin-top: 20px;
  padding: 16px;
  border-radius: 16px;
  background: rgba(9, 14, 28, 0.72);
  border: 1px solid rgba(125, 211, 252, 0.14);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
}

.side-status-title {
  font-family: var(--font-display);
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--text-muted);
  margin-bottom: 10px;
}

.side-stat-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.84rem;
  padding: 7px 0;
  color: var(--text-soft);
}

.side-stat-row + .side-stat-row { border-top: 1px solid rgba(125, 211, 252, 0.09); }

.side-stat-val {
  color: var(--text);
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 0.82rem;
}

.status-dot { width: 8px; height: 8px; border-radius: 999px; display: inline-block; }
.dot-ok { background: #22D3EE; box-shadow: 0 0 10px rgba(34, 211, 238, 0.9); }
.dot-ai { background: #A78BFA; box-shadow: 0 0 10px rgba(167, 139, 250, 0.85); }
.dot-warn { background: #F59E0B; box-shadow: 0 0 8px rgba(245, 158, 11, 0.7); }

.side-foot {
  margin-top: 16px;
  font-size: 0.73rem;
  line-height: 1.5;
  color: var(--text-muted);
  padding: 0 4px;
}

/* Entrance motion */
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(14px); }
  to { opacity: 1; transform: translateY(0); }
}

/* -------------------------------------------------------------------------
 * Hero section
 * ------------------------------------------------------------------------- */
.hero-banner {
  position: relative;
  min-height: 480px;
  border-radius: var(--radius-lg);
  overflow: hidden;
  border: 1px solid rgba(125, 211, 252, 0.22);
  background-color: var(--bg-mid);
  background-size: cover;
  background-position: center 22%;
  box-shadow: var(--shadow-deep), 0 0 40px rgba(59, 130, 246, 0.08);
  display: flex;
  align-items: flex-end;
  margin-bottom: 1.15rem;
  animation: fadeUp 340ms var(--ease) both;
  transition: border-color 300ms var(--ease), box-shadow 300ms var(--ease);
}

.hero-banner:hover {
  border-color: rgba(103, 232, 249, 0.36);
  box-shadow: var(--shadow-deep), 0 0 48px rgba(34, 211, 238, 0.14);
}

.hero-fallback-bg {
  background-image:
    radial-gradient(ellipse 58% 62% at 86% 20%, rgba(34, 211, 238, 0.26), transparent 58%),
    radial-gradient(ellipse 52% 62% at 14% 86%, rgba(139, 92, 246, 0.28), transparent 56%),
    linear-gradient(135deg, #0D162C 0%, #050811 100%);
}

.hero-scrim {
  position: absolute;
  inset: 0;
  background:
    linear-gradient(96deg, rgba(5, 8, 17, 0.97) 0%, rgba(5, 8, 17, 0.85) 45%, rgba(5, 8, 17, 0.20) 100%),
    linear-gradient(0deg, rgba(5, 8, 17, 0.98) 0%, rgba(5, 8, 17, 0.24) 55%, rgba(5, 8, 17, 0.30) 100%),
    radial-gradient(ellipse 64% 44% at 85% 14%, rgba(59, 130, 246, 0.15), transparent 60%);
}

.hero-body { position: relative; z-index: 2; padding: 3.1rem 3.2rem; max-width: 740px; }

.hero-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-family: var(--font-display);
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #E0F2FE;
  background: rgba(15, 23, 42, 0.72);
  border: 1px solid rgba(103, 232, 249, 0.32);
  backdrop-filter: blur(14px);
  padding: 6px 14px;
  border-radius: 999px;
  margin-bottom: 18px;
}

.hero-eyebrow-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: var(--cyan);
  box-shadow: 0 0 10px rgba(34, 211, 238, 0.95);
}

.hero-title {
  font-family: var(--font-display);
  font-size: clamp(2.35rem, 4.6vw, 3.8rem);
  font-weight: 700;
  line-height: 1.04;
  letter-spacing: -0.035em;
  color: #FFFFFF;
  margin: 0 0 15px;
  text-shadow: 0 8px 30px rgba(0, 0, 0, 0.72);
}

.hero-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 9px;
  margin-bottom: 16px;
}

.meta-pill {
  padding: 5px 12px;
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.72);
  border: 1px solid rgba(125, 211, 252, 0.2);
  backdrop-filter: blur(12px);
  font-weight: 500;
  font-size: 0.82rem;
  color: #E2E8F0;
}

.meta-rating {
  background: linear-gradient(120deg, rgba(34, 211, 238, 0.22), rgba(139, 92, 246, 0.24));
  border-color: rgba(103, 232, 249, 0.48);
  color: #FFFFFF;
  font-weight: 600;
}

.hero-overview {
  font-size: 1.02rem;
  line-height: 1.62;
  color: #CBD5E1;
  margin: 0 0 26px;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.hero-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }

.btn-hero-primary, .btn-hero-secondary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 9px;
  min-height: 48px;
  padding: 12px 24px;
  border-radius: 14px;
  font-family: var(--font-display);
  font-size: 0.96rem;
  font-weight: 600;
  letter-spacing: -0.005em;
  text-decoration: none !important;
  transition: transform 230ms var(--ease), box-shadow 250ms var(--ease), background 240ms var(--ease), border-color 240ms var(--ease);
}

.btn-hero-primary {
  background: var(--holo-grad);
  color: #FFFFFF !important;
  border: 1px solid rgba(255, 255, 255, 0.26);
  box-shadow: 0 12px 28px rgba(59, 130, 246, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.3);
}

.btn-hero-primary:hover {
  transform: translateY(-2px);
  box-shadow: 0 16px 36px rgba(34, 211, 238, 0.42), 0 0 22px rgba(139, 92, 246, 0.35);
}

.btn-hero-secondary {
  background: rgba(15, 23, 42, 0.78);
  color: var(--text) !important;
  border: 1px solid rgba(125, 211, 252, 0.32);
  backdrop-filter: blur(14px);
}

.btn-hero-secondary:hover {
  background: rgba(22, 33, 56, 0.94);
  border-color: rgba(103, 232, 249, 0.62);
  transform: translateY(-2px);
}

.hero-note { margin-top: 13px; font-size: 0.78rem; color: var(--text-muted); }

/* -------------------------------------------------------------------------
 * Section headings
 * ------------------------------------------------------------------------- */
.section-head {
  margin: 2.3rem 0 1.05rem;
  padding-bottom: 0.85rem;
  border-bottom: 1px solid var(--border);
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.section-head::after {
  content: "";
  position: absolute;
  left: 0;
  bottom: -1px;
  width: 112px;
  height: 2px;
  border-radius: 999px;
  background: var(--holo-grad);
}

.section-eyebrow-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }

.section-eyebrow {
  font-family: var(--font-display);
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  background: var(--holo-grad);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.ai-pill {
  display: inline-flex;
  align-items: center;
  padding: 3px 10px;
  border-radius: 999px;
  font-family: var(--font-display);
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #E0F2FE;
  background: linear-gradient(120deg, rgba(34, 211, 238, 0.2), rgba(139, 92, 246, 0.24));
  border: 1px solid rgba(103, 232, 249, 0.36);
}

.section-title {
  font-family: var(--font-display);
  font-size: clamp(1.65rem, 2.7vw, 2.2rem);
  font-weight: 600;
  letter-spacing: -0.028em;
  color: var(--text);
  margin: 0;
  line-height: 1.16;
}

.section-sub { font-size: 0.94rem; color: var(--text-muted); margin: 0; line-height: 1.5; }

/* -------------------------------------------------------------------------
 * Movie poster grids & horizontal carousels
 * ------------------------------------------------------------------------- */
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
  gap: 22px;
  margin: 0.9rem 0 1.7rem;
  animation: fadeUp 320ms var(--ease) both;
}

.carousel {
  display: flex;
  gap: 20px;
  overflow-x: auto;
  overflow-y: hidden;
  padding: 10px 2px 18px;
  margin: 0.7rem 0 1.3rem;
  scroll-snap-type: x proximity;
  scrollbar-width: thin;
  scrollbar-color: rgba(103, 232, 249, 0.4) transparent;
  animation: fadeUp 320ms var(--ease) both;
}

.carousel::-webkit-scrollbar { height: 7px; }
.carousel::-webkit-scrollbar-track { background: rgba(15, 23, 42, 0.5); border-radius: 999px; }
.carousel::-webkit-scrollbar-thumb { background: linear-gradient(90deg, #22D3EE, #8B5CF6); border-radius: 999px; }
.carousel .card { flex: 0 0 208px; scroll-snap-align: start; }

.card {
  position: relative;
  display: flex;
  flex-direction: column;
  border-radius: var(--radius);
  overflow: hidden;
  background: linear-gradient(180deg, rgba(22, 33, 56, 0.72) 0%, rgba(15, 23, 42, 0.97) 52%);
  border: 1px solid var(--border);
  box-shadow: var(--shadow-card);
  transition: transform 270ms var(--ease), box-shadow 290ms var(--ease), border-color 260ms var(--ease);
}

.card:hover {
  transform: translateY(-6px);
  border-color: rgba(103, 232, 249, 0.48);
  box-shadow: var(--shadow-hover);
}

.card-ai {
  border-color: rgba(139, 92, 246, 0.36);
  box-shadow: 0 14px 32px rgba(1, 4, 14, 0.62), 0 0 0 1px rgba(34, 211, 238, 0.1);
}

.poster-wrap { position: relative; overflow: hidden; background: var(--bg-mid); }

.poster {
  width: 100%;
  aspect-ratio: 2 / 3;
  object-fit: cover;
  display: block;
  transition: transform 340ms var(--ease);
}

.card:hover .poster { transform: scale(1.06); }

.ph {
  aspect-ratio: 2 / 3;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 18px;
  text-align: center;
  font-family: var(--font-display);
  font-weight: 700;
  font-size: 0.98rem;
  color: #E2E8F0;
  background:
    radial-gradient(circle at 25% 20%, rgba(34, 211, 238, 0.22), transparent 55%),
    radial-gradient(circle at 75% 80%, rgba(139, 92, 246, 0.24), transparent 55%),
    linear-gradient(160deg, #162138, #080E1E);
}

.badge, .lang {
  position: absolute;
  top: 10px;
  background: rgba(5, 8, 17, 0.8);
  border: 1px solid rgba(103, 232, 249, 0.28);
  backdrop-filter: blur(10px);
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
  z-index: 2;
}

.badge { left: 10px; color: #67E8F9; }
.lang { right: 10px; letter-spacing: 0.05em; color: #E2E8F0; }

.card-ai-tag {
  position: absolute;
  left: 10px;
  bottom: 10px;
  z-index: 2;
  padding: 3px 9px;
  border-radius: 999px;
  font-family: var(--font-display);
  font-size: 0.62rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #FFFFFF;
  background: linear-gradient(120deg, rgba(34, 211, 238, 0.88), rgba(139, 92, 246, 0.92));
  backdrop-filter: blur(6px);
}

.over {
  position: absolute;
  inset: 0;
  background: linear-gradient(180deg, rgba(5, 8, 17, 0.78) 0%, rgba(8, 14, 30, 0.97) 100%);
  padding: 46px 14px 34px;
  font-size: 0.8rem;
  line-height: 1.46;
  color: #E2E8F0;
  opacity: 0;
  transition: opacity 250ms var(--ease);
  overflow: hidden;
  z-index: 1;
}

.card:hover .over { opacity: 1; }

.meta { padding: 13px 13px 14px; display: flex; flex-direction: column; flex: 1; }

.t {
  font-family: var(--font-display);
  font-weight: 600;
  font-size: 0.96rem;
  line-height: 1.28;
  color: var(--text);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  min-height: 2.45em;
}

.sub { color: var(--text-muted); font-size: 0.8rem; margin-top: 3px; font-weight: 500; }

.chips { margin-top: 9px; display: flex; gap: 6px; flex-wrap: wrap; }

.chips span {
  background: rgba(59, 130, 246, 0.14);
  border: 1px solid rgba(103, 232, 249, 0.2);
  color: #CBD5E1;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.7rem;
  font-weight: 500;
}

.trailer-wrap {
  margin-top: auto;
  padding-top: 12px;
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.trailer {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  min-height: 36px;
  padding: 8px 11px;
  border-radius: 10px;
  background: var(--holo-grad);
  border: 1px solid rgba(255, 255, 255, 0.2);
  color: #FFFFFF !important;
  text-decoration: none !important;
  font-family: var(--font-display);
  font-size: 0.79rem;
  font-weight: 600;
  transition: transform 220ms var(--ease), box-shadow 220ms var(--ease), filter 220ms var(--ease);
}

.trailer:hover {
  transform: translateY(-1px);
  filter: brightness(1.08);
  box-shadow: 0 10px 22px rgba(34, 211, 238, 0.3);
}

.trailer-alts { display: flex; gap: 5px; flex-wrap: wrap; }

.trailer-alt {
  flex: 1 1 auto;
  text-align: center;
  padding: 5px 7px;
  border-radius: 8px;
  background: rgba(22, 33, 56, 0.82);
  border: 1px solid var(--border);
  color: #E2E8F0 !important;
  text-decoration: none !important;
  font-size: 0.7rem;
  font-weight: 500;
  transition: background 200ms var(--ease), border-color 200ms var(--ease), color 200ms var(--ease);
}

.trailer-alt:hover {
  background: rgba(59, 130, 246, 0.26);
  border-color: rgba(103, 232, 249, 0.5);
  color: #FFFFFF !important;
}

.trailer-note { font-size: 0.68rem; line-height: 1.3; color: var(--text-muted); text-align: center; }

.trailer-search {
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 7px 9px;
  border-radius: 10px;
  background: rgba(139, 92, 246, 0.14);
  border: 1px solid rgba(167, 139, 250, 0.34);
  color: #DDD6FE !important;
  text-decoration: none !important;
  font-size: 0.72rem;
  font-weight: 600;
  line-height: 1.24;
  transition: background 200ms var(--ease), border-color 200ms var(--ease), color 200ms var(--ease);
}

.trailer-search:hover {
  background: rgba(139, 92, 246, 0.3);
  border-color: rgba(103, 232, 249, 0.52);
  color: #FFFFFF !important;
}

/* -------------------------------------------------------------------------
 * Movie details spotlight panel
 * ------------------------------------------------------------------------- */
.detail-panel {
  position: relative;
  border-radius: var(--radius-lg);
  overflow: hidden;
  background-color: var(--bg-mid);
  background-size: cover;
  background-position: center;
  border: 1px solid rgba(103, 232, 249, 0.28);
  box-shadow: var(--shadow-deep), 0 0 32px rgba(59, 130, 246, 0.14);
  margin: 1rem 0 1.5rem;
  animation: fadeUp 280ms var(--ease) both;
}

.detail-scrim {
  position: relative;
  display: flex;
  gap: 28px;
  padding: 28px;
  background: linear-gradient(100deg, rgba(5, 8, 17, 0.97) 0%, rgba(8, 14, 30, 0.92) 56%, rgba(8, 14, 30, 0.78) 100%);
  backdrop-filter: blur(10px);
  align-items: flex-start;
}

.detail-poster {
  width: 192px;
  min-width: 192px;
  border-radius: 15px;
  overflow: hidden;
  border: 1px solid rgba(103, 232, 249, 0.3);
  box-shadow: 0 16px 34px rgba(0, 0, 0, 0.68);
}

.detail-poster img { width: 100%; display: block; aspect-ratio: 2 / 3; object-fit: cover; }
.detail-content { flex: 1; min-width: 0; }

.detail-title {
  font-family: var(--font-display);
  font-size: clamp(1.55rem, 2.7vw, 2.3rem);
  font-weight: 700;
  color: var(--text);
  margin: 0 0 12px;
}

.detail-overview { font-size: 0.98rem; line-height: 1.65; color: #CBD5E1; margin: 16px 0 20px; }
.detail-trailers { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }

/* -------------------------------------------------------------------------
 * Search posters & fuzzy match badge
 * ------------------------------------------------------------------------- */
.search-poster, .search-poster-ph {
  width: 58px;
  height: 87px;
  aspect-ratio: 2 / 3;
  border-radius: 10px;
  border: 1px solid var(--border);
  overflow: hidden;
  display: block;
  flex-shrink: 0;
}

.search-poster { object-fit: cover; background: var(--bg-mid); }

.search-poster-ph {
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 5px;
  font-family: var(--font-display);
  font-size: 0.64rem;
  font-weight: 600;
  line-height: 1.15;
  color: var(--text-muted);
  background:
    radial-gradient(circle at 30% 20%, rgba(34, 211, 238, 0.22), transparent 60%),
    linear-gradient(160deg, #162138, #080E1E);
}

.match-count { font-size: 0.84rem; color: var(--text-muted); margin: -2px 0 10px; }

.match-badge {
  display: inline-block;
  margin-left: 7px;
  padding: 2px 9px;
  border-radius: 999px;
  background: linear-gradient(120deg, rgba(34, 211, 238, 0.16), rgba(139, 92, 246, 0.22));
  border: 1px solid rgba(103, 232, 249, 0.4);
  color: #67E8F9;
  font-family: var(--font-display);
  font-size: 0.7rem;
  font-weight: 600;
  vertical-align: middle;
}

.match-badge-year-ok {
  background: linear-gradient(120deg, rgba(16, 185, 129, 0.2), rgba(34, 211, 238, 0.22));
  border-color: rgba(52, 211, 153, 0.55);
  color: #6EE7B7;
}

.match-badge-diff-year {
  background: rgba(245, 158, 11, 0.16);
  border-color: rgba(251, 191, 36, 0.5);
  color: #FCD34D;
}

.source-badge {
  display: inline-block;
  margin-left: 6px;
  padding: 2px 8px;
  border-radius: 999px;
  font-family: var(--font-display);
  font-size: 0.64rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  vertical-align: middle;
}

.source-ml {
  background: rgba(59, 130, 246, 0.18);
  border: 1px solid rgba(96, 165, 250, 0.4);
  color: #BFDBFE;
}

.source-tmdb {
  background: rgba(139, 92, 246, 0.2);
  border: 1px solid rgba(167, 139, 250, 0.46);
  color: #DDD6FE;
}

/* Empty states */
.empty-state {
  border-radius: var(--radius);
  border: 1px dashed rgba(103, 232, 249, 0.28);
  background: rgba(12, 19, 36, 0.7);
  backdrop-filter: blur(12px);
  padding: 30px 24px;
  text-align: center;
  margin: 0.65rem 0 1.25rem;
}

.empty-title {
  font-family: var(--font-display);
  font-size: 1.08rem;
  font-weight: 600;
  color: var(--text);
  margin-bottom: 6px;
}

.empty-body { font-size: 0.9rem; color: var(--text-muted); max-width: 560px; margin: 0 auto; line-height: 1.55; }

/* -------------------------------------------------------------------------
 * Main canvas buttons, inputs, selects & tabs
 * ------------------------------------------------------------------------- */
.stTextInput input {
  min-height: 48px !important;
  background: rgba(12, 19, 36, 0.85) !important;
  backdrop-filter: blur(14px);
  border: 1px solid rgba(125, 211, 252, 0.26) !important;
  border-radius: 14px !important;
  color: var(--text) !important;
  font-size: 0.96rem !important;
  padding: 0.7rem 1.05rem !important;
  transition: border-color 220ms var(--ease), box-shadow 220ms var(--ease), background 220ms var(--ease);
}

.stTextInput input:focus {
  background: rgba(15, 23, 42, 0.96) !important;
  border-color: var(--cyan) !important;
  box-shadow: 0 0 0 3px rgba(34, 211, 238, 0.2), 0 0 22px rgba(34, 211, 238, 0.14) !important;
}

div[data-baseweb="select"] > div {
  min-height: 46px !important;
  background: rgba(12, 19, 36, 0.85) !important;
  border-color: rgba(125, 211, 252, 0.24) !important;
  border-radius: 13px !important;
  transition: border-color 200ms var(--ease);
}

div[data-baseweb="select"] > div:hover { border-color: rgba(103, 232, 249, 0.48) !important; }

[data-testid="stAppViewContainer"] .main .stButton > button {
  min-height: 46px;
  padding: 0.62rem 1.25rem;
  border-radius: 13px;
  border: 1px solid rgba(125, 211, 252, 0.24);
  background: rgba(22, 33, 56, 0.86);
  color: var(--text);
  font-family: var(--font-display);
  font-size: 0.94rem;
  font-weight: 600;
  transition: background 220ms var(--ease), border-color 220ms var(--ease), transform 200ms var(--ease), box-shadow 220ms var(--ease);
}

[data-testid="stAppViewContainer"] .main .stButton > button:hover {
  border-color: rgba(103, 232, 249, 0.56);
  background: rgba(30, 44, 68, 0.96);
  transform: translateY(-2px);
  box-shadow: 0 10px 24px rgba(1, 4, 14, 0.5);
}

[data-testid="stAppViewContainer"] .main .stButton > button[kind="primary"] {
  background: var(--holo-grad);
  border: 1px solid rgba(255, 255, 255, 0.24);
  color: #FFFFFF;
  box-shadow: 0 12px 28px rgba(59, 130, 246, 0.36);
}

[data-testid="stAppViewContainer"] .main .stButton > button[kind="primary"]:hover {
  filter: brightness(1.07);
  box-shadow: 0 16px 34px rgba(34, 211, 238, 0.38), 0 0 18px rgba(139, 92, 246, 0.26);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 10px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
}

.stTabs [data-baseweb="tab"] {
  min-height: 44px;
  border-radius: 12px;
  padding: 9px 18px;
  font-family: var(--font-display);
  font-weight: 600;
  font-size: 0.95rem;
  color: var(--text-muted);
  background: transparent;
  transition: background 220ms var(--ease), color 220ms var(--ease);
}

.stTabs [data-baseweb="tab"]:hover { color: var(--text); background: rgba(34, 211, 238, 0.08); }

.stTabs [aria-selected="true"] {
  color: var(--text) !important;
  background: var(--holo-soft) !important;
  box-shadow: inset 0 -2px 0 #22D3EE;
}

/* Footer */
.footer {
  margin-top: 3.4rem;
  padding-top: 1.4rem;
  border-top: 1px solid var(--border);
  color: var(--text-muted);
  font-size: 0.82rem;
  text-align: center;
  line-height: 1.6;
}

/* Responsive layouts */
@media (max-width: 1024px) {
  [data-testid="stSidebar"] { width: 278px !important; min-width: 260px !important; }
  [data-testid="stAppViewContainer"] .main .block-container { padding: 1.25rem 1.4rem 2.6rem; }
  .hero-banner { min-height: 400px; }
  .hero-body { padding: 2.1rem 1.9rem; }
  .grid { grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 16px; }
  .carousel .card { flex: 0 0 174px; }
  .detail-scrim { flex-direction: column; padding: 22px; }
  .detail-poster { width: 152px; min-width: 152px; }
}

@media (max-width: 640px) {
  [data-testid="stSidebar"] { padding: 8px !important; }
  [data-testid="stSidebar"] .stButton > button { min-height: 54px !important; height: 54px !important; padding: 0 16px !important; }
  [data-testid="stAppViewContainer"] .main .block-container { padding: 0.9rem 0.95rem 2.2rem; }
  .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  .carousel .card { flex: 0 0 156px; }
  .hero-banner { min-height: 330px; border-radius: 18px; }
  .hero-body { padding: 1.45rem 1.25rem; }
  .btn-hero-primary, .btn-hero-secondary { min-height: 44px; padding: 10px 16px; font-size: 0.88rem; }
}

/* Accessibility: respect reduced motion */
@media (prefers-reduced-motion: reduce) {
  .hero-banner, .grid, .carousel, .detail-panel { animation: none !important; }
  .card, .poster, .over, .trailer, .trailer-alt, .trailer-search,
  .btn-hero-primary, .btn-hero-secondary,
  [data-testid="stSidebar"] .stButton > button,
  [data-testid="stAppViewContainer"] .main .stButton > button {
    transition: none !important;
  }
  .card:hover, .card:hover .poster, .btn-hero-primary:hover, .btn-hero-secondary:hover,
  [data-testid="stSidebar"] .stButton > button:hover {
    transform: none !important;
  }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

BRAND_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
    'stroke="#F8FAFC" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="2" y="4" width="20" height="16" rx="4"></rect>'
    '<path d="M10 9l5 3-5 3V9z" fill="#F8FAFC" stroke="none"></path></svg>'
)

PLAY_SVG = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">'
    '<path d="M8 5v14l11-7z"></path></svg>'
)


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def _go_to_page(page_name):
    st.session_state["nav_page"] = page_name


def _format_runtime(minutes):
    if isinstance(minutes, int) and not isinstance(minutes, bool) and minutes > 0:
        hrs, mins = divmod(minutes, 60)
        return f"{hrs}h {mins}m" if hrs else f"{mins}m"
    return ""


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


def _extract_valid_candidates(movie):
    """Return deduplicated valid YouTube trailer candidate dicts for cards/hero/details."""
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


def card_html(movie, ai_curated=False):
    """One holographic poster card. Escapes all external text and validates URLs."""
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
    ai_tag = '<div class="card-ai-tag">AI Curated</div>' if ai_curated else ""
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

    card_cls = "card card-ai" if ai_curated else "card"
    trailer = f'<div class="trailer-wrap">{"".join(trailer_parts)}</div>' if trailer_parts else ""
    return (
        f'<div class="{card_cls}"><div class="poster-wrap">{image}{badge}{lang_tag}{ai_tag}'
        f'<div class="over">{overview}</div></div>'
        f'<div class="meta"><div class="t">{title}</div><div class="sub">{year}</div>'
        f'<div class="chips">{chips}</div>{trailer}</div></div>'
    )


def section_header(eyebrow, title, subtitle=None, ai_badge=False):
    sub_html = f'<p class="section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    badge_html = '<span class="ai-pill">AI Curated For You</span>' if ai_badge else ""
    st.markdown(
        f'<div class="section-head">'
        f'<div class="section-eyebrow-row">'
        f'<span class="section-eyebrow">{html.escape(eyebrow)}</span>{badge_html}</div>'
        f'<h2 class="section-title">{html.escape(title)}</h2>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title, body):
    st.markdown(
        f'<div class="empty-state"><div class="empty-title">{html.escape(title)}</div>'
        f'<div class="empty-body">{html.escape(body)}</div></div>',
        unsafe_allow_html=True,
    )


def render_hero(movie=None):
    """Render a full-width holographic hero banner from real TMDB data (or branded fallback)."""
    if not movie:
        st.markdown(
            '<div class="hero-banner hero-fallback-bg"><div class="hero-scrim"></div>'
            '<div class="hero-body">'
            '<div class="hero-eyebrow"><span class="hero-eyebrow-dot"></span>CineVault · Intelligent Cinema</div>'
            '<h1 class="hero-title">Discover Cinema Beyond Algorithms</h1>'
            '<p class="hero-overview">Explore worldwide releases, get personalized matrix-factorization '
            'recommendations, and jump straight into trailers. Configure a free TMDB API key to unlock '
            'live cinematic backdrops, global discovery, and movie posters.</p>'
            '<div class="hero-actions">'
            '<span class="meta-pill">Worldwide Catalog</span>'
            '<span class="meta-pill">MovieLens ML</span>'
            '<span class="meta-pill">Fuzzy Search · 75%</span>'
            '</div></div></div>',
            unsafe_allow_html=True,
        )
        return

    bg_url = _safe_image_url(movie.get("backdrop")) or _safe_image_url(movie.get("poster"))
    bg_class = "hero-banner" if bg_url else "hero-banner hero-fallback-bg"
    bg_style = f' style="background-image:url(\'{html.escape(bg_url, quote=True)}\');"' if bg_url else ""

    title = html.escape(str(movie.get("title") or "Featured Movie"))
    overview = html.escape((movie.get("overview") or "Explore full details and trailer options below.")[:280])
    rating = movie.get("rating") or 0
    year = html.escape(str(movie.get("year") or ""))
    lang = html.escape((movie.get("language") or "").upper())
    runtime_txt = _format_runtime(movie.get("runtime"))

    pills = []
    if rating:
        pills.append(f'<span class="meta-pill meta-rating">★ {rating:.1f} / 10</span>')
    if year:
        pills.append(f'<span class="meta-pill">{year}</span>')
    if runtime_txt:
        pills.append(f'<span class="meta-pill">{html.escape(runtime_txt)}</span>')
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
    """Render a holographic two-column movie details spotlight panel."""
    bg_url = _safe_image_url(movie.get("backdrop")) or _safe_image_url(movie.get("poster"))
    bg_style = f' style="background-image:url(\'{html.escape(bg_url, quote=True)}\');"' if bg_url else ""
    title = html.escape(str(movie.get("title") or "Untitled"))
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
    runtime_txt = _format_runtime(movie.get("runtime"))
    if runtime_txt:
        pills.append(f'<span class="meta-pill">{html.escape(runtime_txt)}</span>')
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


def show_cards(movies, layout="grid", ai_curated=False):
    cards = with_trailers(movies)
    container_cls = "carousel" if layout == "carousel" else "grid"
    st.markdown(
        f'<div class="{container_cls}">{"".join(card_html(m, ai_curated=ai_curated) for m in cards)}</div>',
        unsafe_allow_html=True,
    )
    return cards


# ---------------------------------------------------------------------------
# Data and models (existing backend integrations & caching preserved)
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
                runtime=extra.get("runtime"),
            )
        cards.append(card)
    return cards


def thumb(movie_poster):
    if movie_poster:
        st.image(movie_poster, width=52)


def render_search_poster(poster_url, title):
    """Render a consistent 2:3 poster thumbnail or holographic fallback placeholder."""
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


def _format_match_badge(match_label, year_status, movie_year=None, query_year=None, sim_pct=None):
    """Build an HTML match badge that never shows bare Exact · 100% on a year mismatch."""
    label = str(match_label or "Match")
    extra_cls = ""
    parts = [label]
    if year_status == "match":
        extra_cls = " match-badge-year-ok"
    elif year_status == "mismatch":
        extra_cls = " match-badge-diff-year"
        if query_year is not None and movie_year:
            parts.append(f"{movie_year} ≠ {query_year}")
        elif "diff year" not in label.lower():
            parts.append("Diff year")
    elif year_status == "unknown" and query_year is not None and "year n/a" not in label.lower():
        extra_cls = " match-badge-diff-year"
        parts.append("Year N/A")
    if sim_pct is not None:
        parts.append(f"{sim_pct}%")
    text = html.escape(" · ".join(parts))
    return f"<span class='match-badge{extra_cls}'>{text}</span>"


def render_tmdb_fallback_results(
    query,
    tmdb_to_ml,
    ml_info,
    key_prefix="fb",
    exclude_tmdb_ids=None,
    section_eyebrow="TMDB Live Catalog",
    section_title=None,
    section_subtitle="These results come from TMDB. Only movies mapped to MovieLens can be used in ALS/TF-IDF models.",
    show_empty_state=True,
    raw_hits=None,
):
    """Search TMDB and display ranked results cleanly separated from MovieLens.

    TMDB-only movies are NEVER added to MovieLens `my_ratings` or passed to ALS/TF-IDF.
    If a TMDB ID maps to a real MovieLens ID via links.csv, users can rate it in MovieLens.
    Entries whose TMDB ID is in `exclude_tmdb_ids` are omitted to prevent cross-source duplicates.
    """
    if not TMDB_KEY:
        if show_empty_state:
            render_empty_state(
                "Not found in local MovieLens catalog",
                f"MovieLens Latest Small covers ~9,700 movies up to 2018, so '{query}' may not be in the dataset. "
                "Configure a free TMDB API key to automatically search newer and regional movies worldwide.",
            )
        return []

    if raw_hits is None:
        try:
            raw_hits = tmdb_search(TMDB_KEY, query)
        except TMDBError as exc:
            st.error(str(exc))
            return []

    _, query_year = split_query_year(query)
    ranked_hits = rank_tmdb_results(raw_hits, query)
    excluded = {int(tid) for tid in (exclude_tmdb_ids or ()) if tid is not None}
    tmdb_hits = [m for m in ranked_hits if int(m["id"]) not in excluded][:8]

    if not tmdb_hits:
        if show_empty_state and not ranked_hits:
            render_empty_state(
                "No matches found in MovieLens or TMDB",
                f"Could not find '{query}' in either catalog. Check the spelling or try searches like "
                "'The Matrix', 'Interstellar', 'Inception', or 'The Dark Knight'.",
            )
        return []

    section_header(
        section_eyebrow,
        section_title or f"TMDB Results for '{query}'",
        section_subtitle,
    )
    for movie in tmdb_hits:
        tmdb_id = int(movie["id"])
        mapped_ml_id = tmdb_to_ml.get(tmdb_id)
        safe_title = html.escape(str(movie.get("title") or "Untitled"))
        movie_year_raw = movie.get("year")
        year_txt = html.escape(str(movie_year_raw or "Year N/A"))
        lang_txt = html.escape((movie.get("language") or "").upper() or "N/A")
        rating_val = movie.get("rating") or 0
        rating_txt = f"★ {rating_val:.1f} / 10 (TMDB)" if rating_val else "No TMDB rating"
        _, match_label, year_status = classify_tmdb_match(movie, query)
        match_badge_html = _format_match_badge(
            match_label, year_status, movie_year=movie_year_raw, query_year=query_year
        )
        badge_html = (
            '<span class="source-badge source-ml">MovieLens + TMDB</span>'
            if mapped_ml_id is not None and mapped_ml_id in ml_info
            else '<span class="source-badge source-tmdb">TMDB</span>'
        )
        with st.container(border=True):
            c0, c1, c2 = st.columns([0.85, 2.55, 2.2], vertical_alignment="center")
            with c0:
                render_search_poster(movie.get("poster") or movie.get("poster_small"), movie.get("title"))
            c1.markdown(
                f"**{safe_title}** {match_badge_html}{badge_html}  \n"
                f"<span style='color:#94A3B8;font-size:0.82rem'>"
                f"{year_txt} · {lang_txt} · {html.escape(rating_txt)}"
                f"</span>",
                unsafe_allow_html=True,
            )
            if mapped_ml_id is not None and mapped_ml_id in ml_info:
                ml_rating = c2.select_slider(
                    "Rating",
                    options=RATING_OPTIONS,
                    value=4,
                    key=f"{key_prefix}_mlr_{mapped_ml_id}",
                    label_visibility="collapsed",
                )
                if c2.button(
                    "Add to MovieLens",
                    key=f"{key_prefix}_mla_{mapped_ml_id}",
                    icon=":material/add:",
                    use_container_width=True,
                ):
                    st.session_state.my_ratings[int(mapped_ml_id)] = ml_rating
                    st.rerun()
            else:
                wp_rating = c2.select_slider(
                    "Rating",
                    options=RATING_OPTIONS,
                    value=4,
                    key=f"{key_prefix}_tmr_{tmdb_id}",
                    label_visibility="collapsed",
                )
                if c2.button(
                    "Add to Worldwide",
                    key=f"{key_prefix}_tma_{tmdb_id}",
                    icon=":material/public:",
                    use_container_width=True,
                ):
                    st.session_state.tmdb_ratings[tmdb_id] = {
                        "title": movie["title"],
                        "rating": wp_rating,
                        "poster": movie.get("poster_small"),
                    }
                    st.success(f"Added '{movie['title']}' to Worldwide Picks ratings.")

    return tmdb_hits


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
if "nav_page" not in st.session_state or st.session_state.nav_page not in NAV_ITEMS:
    st.session_state.nav_page = NAV_ITEMS[0]

# ---------------------------------------------------------------------------
# Priority 1: Custom Floating Glassmorphic Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="brand-card">'
        f'<div class="brand-row">'
        f'<div class="brand-mark">{BRAND_SVG}</div>'
        f'<div><div class="brand-name">CINEVAULT</div>'
        f'<div class="brand-sub">Intelligent Cinema Experience</div></div>'
        f'</div>'
        f'<div class="brand-ai-chip"><span class="brand-ai-dot"></span>AI-Powered Discovery</div>'
        f'</div>'
        f'<div class="nav-section-label">Explore</div>',
        unsafe_allow_html=True,
    )

    for idx, (label, icon) in enumerate(NAV_CONFIG):
        is_active = st.session_state.nav_page == label
        st.button(
            label,
            key=f"nav_btn_{idx}",
            icon=icon,
            type="primary" if is_active else "secondary",
            use_container_width=True,
            on_click=_go_to_page,
            args=(label,),
        )

    api_dot = "dot-ok" if TMDB_KEY else "dot-warn"
    api_label = "Connected" if TMDB_KEY else "No Key"
    st.markdown(
        f'<div class="side-status">'
        f'<div class="side-status-title">System Status</div>'
        f'<div class="side-stat-row"><span>TMDB API</span>'
        f'<span class="side-stat-val"><span class="status-dot {api_dot}"></span>{api_label}</span></div>'
        f'<div class="side-stat-row"><span>Rec Engine</span>'
        f'<span class="side-stat-val"><span class="status-dot dot-ai"></span>ALS · TF-IDF</span></div>'
        f'<div class="side-stat-row"><span>TMDB Rated</span>'
        f'<span class="side-stat-val">{len(st.session_state.tmdb_ratings)}</span></div>'
        f'<div class="side-stat-row"><span>MovieLens Rated</span>'
        f'<span class="side-stat-val">{len(st.session_state.my_ratings)}</span></div>'
        f'<div class="side-stat-row"><span>Fuzzy Search</span>'
        f'<span class="side-stat-val">{FUZZY_MATCH_THRESHOLD}%</span></div>'
        f'</div>'
        f'<div class="side-foot">Data: MovieLens (GroupLens) &amp; TMDB. '
        f'Not endorsed or certified by TMDB.</div>',
        unsafe_allow_html=True,
    )

active_page = st.session_state.nav_page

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
# Page 1: Discover (Hero + Cinematic Carousels)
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
        hero_base = dict(hero_candidates[0])
        hero_id = hero_base.get("id")
        if isinstance(hero_id, int) and not isinstance(hero_id, bool) and hero_id > 0:
            try:
                hero_extra = tmdb_details(TMDB_KEY, (hero_id,)).get(hero_id)
                if hero_extra and hero_extra.get("runtime"):
                    hero_base["runtime"] = hero_extra["runtime"]
            except TMDBError:
                pass
        hero_movie = with_trailers([hero_base])[0]

    render_hero(hero_movie)

    if hero_movie:
        if "show_hero_details" not in st.session_state:
            st.session_state.show_hero_details = False
        b1, b2, _ = st.columns([1.4, 1.75, 4.0])
        toggle_label = "Hide Details" if st.session_state.show_hero_details else "Explore Movie"
        if b1.button(toggle_label, key="hero_explore", icon=":material/info:", use_container_width=True):
            st.session_state.show_hero_details = not st.session_state.show_hero_details
            st.rerun()
        b2.button(
            "Get Recommendations",
            key="hero_get_recs",
            icon=":material/auto_awesome:",
            type="primary",
            on_click=_go_to_page,
            args=("Worldwide Picks",),
            use_container_width=True,
        )
        if st.session_state.show_hero_details:
            render_movie_details(hero_movie)

    if TMDB_KEY:
        section_header(
            "Trending Now",
            "Latest Releases",
            "Recent popular movies worldwide, streamed live from TMDB.",
        )
        if trending:
            trending_cards = show_cards(trending[:12], layout="carousel")
            render_collection_explorer(trending_cards, key="explore_discover_latest")
        else:
            render_empty_state(
                "No trending releases found",
                "TMDB returned no recent movies right now. Try again shortly or open Latest Releases to adjust filters.",
            )
    else:
        render_empty_state("Connect TMDB for Live Releases", NO_KEY_HELP)

    section_header(
        "Top Rated Classics",
        "Popular Movies",
        "Highest Bayesian-weighted picks across the MovieLens community dataset.",
    )
    (ratings, movies), links = get_movielens()
    ml_info = get_ml_info(ratings, movies)
    top = popular_movies(ratings, movies, n=12, min_ratings=50)
    classic_cards = show_cards(
        movielens_cards([int(m) for m in top["movieId"]], ml_info, links),
        layout="carousel",
    )
    render_collection_explorer(classic_cards, key="explore_discover_classics")


# ---------------------------------------------------------------------------
# Page 2: Worldwide Picks
# ---------------------------------------------------------------------------
elif active_page == "Worldwide Picks":
    section_header(
        "Personalized Discovery",
        "Worldwide Picks",
        "Search and rate films from any country to generate tailored TMDB recommendations.",
        ai_badge=True,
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
                            f"<span style='color:#94A3B8;font-size:0.84rem'>"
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
                        if c2.button("Add Rating", key=f"ta{movie['id']}", icon=":material/add:", use_container_width=True):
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
                        c0, c1, c2 = st.columns([0.8, 4.4, 1.3], vertical_alignment="center")
                        with c0:
                            thumb(item["poster"])
                        safe_item_title = html.escape(item["title"])
                        c1.markdown(
                            f"**{safe_item_title}**  \n"
                            f"<span style='color:#67E8F9;font-size:0.84rem'>Rated {item['rating']} / 5</span>",
                            unsafe_allow_html=True,
                        )
                        if c2.button("Remove", key=f"td{mid}", use_container_width=True):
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
                icon=":material/auto_awesome:",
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
                        "Recommended For You",
                        "Ranked from overlapping TMDB recommendations across movies you rated highly.",
                        ai_badge=True,
                    )
                    rec_cards = show_cards(with_genres([m for m, _ in recs]), ai_curated=True)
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
        "Explore collaborative filtering (ALS matrix factorization), TF-IDF genre similarity, fuzzy search, and Bayesian popularity.",
    )
    (ratings, movies), links = get_movielens()
    tmdb_to_ml = {int(t): int(m) for m, t in links.items()}
    svd, content = get_models(ratings, movies)
    ml_info = get_ml_info(ratings, movies)
    search_index = get_search_index(movies)

    sub_rec, sub_sim, sub_pop = st.tabs(
        ["Recommended For You", "Similar Movies", "Popular Movies"]
    )

    with sub_rec:
        left, right = st.columns([1.15, 0.95], gap="large")
        with left:
            st.markdown("#### 1. Rate Movies You Have Seen")
            query = st.text_input(
                "Search the MovieLens catalog",
                placeholder="e.g. The Matrix, Avengrs, Spidermn, Interstlar...",
                key="ml_query",
            )
            if not query or not query.strip():
                render_empty_state(
                    "Search the full MovieLens catalog",
                    "Supports partial titles, typos, capitalization, and punctuation (≥ 75% similarity threshold).",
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
                    suffix = (
                        " — checking TMDB live catalog below."
                        if TMDB_KEY
                        else "."
                    )
                    st.info(
                        f"No MovieLens title reached at least {FUZZY_MATCH_THRESHOLD}% similarity for '{query}'. "
                        f"MovieLens Latest Small covers ~9,700 movies up to 2018{suffix}"
                    )
                    fallback_hits = render_tmdb_fallback_results(query, tmdb_to_ml, ml_info, key_prefix="ml_fb")
                    if fallback_hits:
                        render_collection_explorer(
                            with_trailers(with_genres(fallback_hits[:8])),
                            key="explore_ml_tmdb_fb",
                        )
                else:
                    _, query_year = split_query_year(query)
                    show_all = False
                    if total_matches > 20:
                        show_all = st.checkbox(
                            f"Show all {total_matches} matching movies",
                            key="ml_show_all",
                        )
                    displayed = all_matches if show_all else all_matches.head(20)
                    displayed_ids = [int(mid) for mid in displayed["movieId"]]
                    displayed_tmdb_ids = {int(links[mid]) for mid in displayed_ids if mid in links}

                    ml_has_exact_top = bool(
                        str(all_matches.iloc[0].get("match_type") or "")
                        in ("Exact", "Exact (year match)")
                    )
                    prefetched_tmdb = None
                    tmdb_error_msg = None
                    tmdb_leads = False
                    if TMDB_KEY:
                        try:
                            prefetched_tmdb = tmdb_search(TMDB_KEY, query)
                        except TMDBError as exc:
                            tmdb_error_msg = str(exc)
                        if prefetched_tmdb and not ml_has_exact_top:
                            top_tmdb = rank_tmdb_results(prefetched_tmdb, query)[0]
                            top_tmdb_tier, _, _ = classify_tmdb_match(top_tmdb, query)
                            if top_tmdb_tier == 0:
                                tmdb_leads = True

                    def _render_ml_rows(heading_note=None):
                        if heading_note:
                            section_header(
                                "MovieLens Catalog",
                                heading_note,
                                f"Showing {len(displayed)} of {total_matches} MovieLens match{'es' if total_matches != 1 else ''} (up to 2018, ≥ {FUZZY_MATCH_THRESHOLD}% similarity).",
                            )
                        else:
                            st.markdown(
                                f'<div class="match-count">Showing {len(displayed)} of {total_matches} '
                                f'MovieLens match{"es" if total_matches != 1 else ""} (≥ {FUZZY_MATCH_THRESHOLD}% similarity)</div>',
                                unsafe_allow_html=True,
                            )
                        search_posters = movielens_posters(displayed_ids, links)
                        for _, row in displayed.iterrows():
                            mid = int(row["movieId"])
                            extra = search_posters.get(mid) or {}
                            poster_url = extra.get("poster") or extra.get("poster_small")
                            year_val = row["year"]
                            movie_year_int = None if pd.isna(year_val) else int(year_val)
                            year_txt = "" if movie_year_int is None else str(movie_year_int)
                            genres_list = [g for g in (row["genres"] or []) if isinstance(g, str) and g]
                            meta_parts = []
                            if year_txt:
                                meta_parts.append(year_txt)
                            meta_parts.append(", ".join(genres_list) if genres_list else "Genre N/A")
                            meta_line = html.escape(" · ".join(meta_parts))
                            sim_pct = int(round(float(row["similarity"])))
                            match_badge_html = _format_match_badge(
                                row.get("match_type") or "Match",
                                row.get("year_status") or "none",
                                movie_year=movie_year_int,
                                query_year=query_year,
                                sim_pct=sim_pct,
                            )
                            safe_row_title = html.escape(str(row["title"]))
                            with st.container(border=True):
                                c0, c1, c2 = st.columns([0.85, 2.55, 2.2], vertical_alignment="center")
                                with c0:
                                    render_search_poster(poster_url, row["title"])
                                c1.markdown(
                                    f"**{safe_row_title}** "
                                    f"{match_badge_html}"
                                    f"<span class='source-badge source-ml'>MovieLens</span>  \n"
                                    f"<span style='color:#94A3B8;font-size:0.82rem'>{meta_line}</span>",
                                    unsafe_allow_html=True,
                                )
                                rating = c2.select_slider(
                                    "Rating",
                                    options=RATING_OPTIONS,
                                    value=4,
                                    key=f"r{mid}",
                                    label_visibility="collapsed",
                                )
                                if c2.button("Add Rating", key=f"a{mid}", icon=":material/add:", use_container_width=True):
                                    st.session_state.my_ratings[mid] = rating
                                    st.rerun()

                    if tmdb_leads:
                        lead_eyebrow = (
                            f"Exact {query_year} Match · TMDB"
                            if query_year is not None
                            else "Exact Match · TMDB Live Catalog"
                        )
                        extra_hits = render_tmdb_fallback_results(
                            query,
                            tmdb_to_ml,
                            ml_info,
                            key_prefix="ml_extra",
                            exclude_tmdb_ids=displayed_tmdb_ids,
                            section_eyebrow=lead_eyebrow,
                            section_title=f"Top TMDB Matches for '{query}'",
                            section_subtitle="TMDB has an exact match missing from MovieLens (up to 2018). TMDB-only titles go to Worldwide Picks, not MovieLens models.",
                            show_empty_state=False,
                            raw_hits=prefetched_tmdb,
                        )
                        if extra_hits:
                            render_collection_explorer(
                                with_trailers(with_genres(extra_hits[:8])),
                                key="explore_ml_tmdb_extra",
                            )
                        ml_note = (
                            f"Older Editions / Related in MovieLens (not {query_year})"
                            if query_year is not None
                            else "Related MovieLens Matches"
                        )
                        _render_ml_rows(heading_note=ml_note)
                    else:
                        _render_ml_rows()
                        if tmdb_error_msg:
                            st.error(tmdb_error_msg)
                        elif TMDB_KEY:
                            extra_hits = render_tmdb_fallback_results(
                                query,
                                tmdb_to_ml,
                                ml_info,
                                key_prefix="ml_extra",
                                exclude_tmdb_ids=displayed_tmdb_ids,
                                section_eyebrow="TMDB Discovery (Newer & Missing)",
                                section_title=f"More TMDB Matches for '{query}'",
                                section_subtitle="Deduplicated against the MovieLens matches above. TMDB-only titles go to Worldwide Picks, not MovieLens models.",
                                show_empty_state=False,
                                raw_hits=prefetched_tmdb,
                            )
                            if extra_hits:
                                render_collection_explorer(
                                    with_trailers(with_genres(extra_hits[:8])),
                                    key="explore_ml_tmdb_extra",
                                )

        with right:
            st.markdown("#### 2. Your Ratings")
            if st.session_state.my_ratings:
                rated_ids = list(st.session_state.my_ratings.keys())
                rated_posters = movielens_posters(rated_ids, links)
                for mid, r in list(st.session_state.my_ratings.items()):
                    extra = rated_posters.get(int(mid)) or {}
                    poster_url = extra.get("poster") or extra.get("poster_small")
                    with st.container(border=True):
                        c0, c1, c2 = st.columns([0.9, 3.6, 1.3], vertical_alignment="center")
                        with c0:
                            render_search_poster(poster_url, ml_info[mid]["title"])
                        safe_ml_title = html.escape(ml_info[mid]["title"])
                        c1.markdown(
                            f"**{safe_ml_title}**  \n"
                            f"<span style='color:#67E8F9;font-size:0.84rem'>Rated {r} / 5</span>",
                            unsafe_allow_html=True,
                        )
                        if c2.button("Remove", key=f"d{mid}", use_container_width=True):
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
                icon=":material/auto_awesome:",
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
                    "Recommended For You",
                    "Predicted by biased ALS matrix factorization trained on MovieLens ratings.",
                    ai_badge=True,
                )
                with st.spinner("Loading movie cards and artwork..."):
                    personal_cards = show_cards(
                        movielens_cards([mid for mid, _ in recs], ml_info, links),
                        ai_curated=True,
                    )
                    render_collection_explorer(personal_cards, key="explore_ml_personal")

    with sub_sim:
        q = st.text_input(
            "Find movies with similar genres",
            key="sim_q",
            placeholder="e.g. toy story, Interstlar, dark knight, pulp fiction...",
        )
        if q:
            title = content.find_title(q)
            if title is None:
                sim_prefix = "Checking TMDB below — " if TMDB_KEY else ""
                st.info(
                    f"'{q}' was not found in the MovieLens catalog (up to 2018). "
                    f"{sim_prefix}note that TMDB-only titles cannot be queried in the MovieLens TF-IDF similarity model."
                )
                sim_fb = render_tmdb_fallback_results(q, tmdb_to_ml, ml_info, key_prefix="sim_fb")
                if sim_fb:
                    render_collection_explorer(
                        with_trailers(with_genres(sim_fb[:8])),
                        key="explore_sim_tmdb_fb",
                    )
            else:
                section_header(
                    "Content Similarity",
                    f"Similar to {title.title()}",
                    "Ranked using TF-IDF genre vectors and cosine similarity.",
                    ai_badge=True,
                )
                similar = content.similar_to(title, 10)
                sim_cards = show_cards(
                    movielens_cards([int(m) for m in similar["movieId"]], ml_info, links),
                    ai_curated=True,
                )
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
    'CineVault · Intelligent Cinema Experience · Movie data provided by MovieLens (GroupLens) '
    'and The Movie Database (TMDB). This product uses the TMDB API but is not endorsed or certified by TMDB.'
    '</div>',
    unsafe_allow_html=True,
)
