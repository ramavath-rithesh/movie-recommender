"""Streamlit web app for CineVault — Holographic AI Movie Recommender.

Run with:  streamlit run app.py

Sections:
    1. Discover         - holographic cinematic hero, trending & classics carousels
    2. Worldwide Picks  - rate any movie from TMDB, get curated recommendations (needs TMDB key)
    3. Latest Releases  - filterable new releases from any country (needs TMDB key)
    4. MovieLens Studio - ALS matrix factorization, content similarity, fuzzy search & popularity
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
    page_title="CineVault — AI Movie Discovery",
    page_icon=":material/movie:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design system: Holographic AI cinematic theme
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg: #070A13;
  --bg-secondary: #0B1020;
  --bg-card: #111827;
  --bg-elevated: #172235;
  --border: rgba(103, 232, 249, 0.15);
  --border-strong: rgba(139, 92, 246, 0.34);
  --cyan: #22D3EE;
  --blue: #3B82F6;
  --violet: #8B5CF6;
  --purple: #A78BFA;
  --text: #F8FAFC;
  --text-muted: #94A3B8;
  --holo-grad: linear-gradient(120deg, #22D3EE, #3B82F6, #8B5CF6);
  --radius: 16px;
  --radius-lg: 22px;
  --shadow-soft: 0 10px 28px rgba(2, 6, 23, 0.55);
  --shadow-hover: 0 20px 44px rgba(2, 6, 23, 0.78), 0 0 24px rgba(34, 211, 238, 0.14);
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

html, body, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(ellipse 60% 42% at 88% -8%, rgba(34, 211, 238, 0.11), transparent 62%),
    radial-gradient(ellipse 52% 40% at 8% 4%, rgba(139, 92, 246, 0.11), transparent 60%),
    linear-gradient(180deg, #070A13 0%, #090D1A 55%, #070A13 100%);
  color: var(--text);
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

[data-testid="stHeader"] {
  background: rgba(7, 10, 19, 0.72);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border-bottom: 1px solid var(--border);
}

[data-testid="stAppViewContainer"] .main .block-container {
  max-width: 1360px;
  padding: 1.5rem 2.1rem 3.2rem;
  overflow-x: hidden;
}

h1, h2, h3, h4 {
  font-family: 'DM Sans', 'Inter', sans-serif;
  color: var(--text);
  letter-spacing: -0.025em;
}

p, span, label { color: var(--text); }

/* Glassmorphic sidebar navigation */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(11, 16, 32, 0.96) 0%, rgba(7, 10, 19, 0.98) 100%);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child { padding-top: 1.25rem; }

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 2px 4px 18px;
  margin-bottom: 16px;
  border-bottom: 1px solid var(--border);
}

.brand-mark {
  width: 40px;
  height: 40px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--holo-grad);
  box-shadow: 0 8px 24px rgba(59, 130, 246, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.35);
  flex-shrink: 0;
}

.brand-name {
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-weight: 700;
  font-size: 1.18rem;
  letter-spacing: -0.025em;
  background: linear-gradient(120deg, #F8FAFC 15%, #67E8F9 65%, #A78BFA 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  line-height: 1.12;
}

.brand-tag {
  font-size: 0.66rem;
  font-weight: 600;
  color: var(--text-muted);
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin-top: 3px;
}

.nav-label {
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--text-muted);
  padding: 0 8px;
  margin-bottom: 8px;
}

[data-testid="stSidebar"] div[role="radiogroup"] { gap: 6px; }

[data-testid="stSidebar"] div[role="radiogroup"] > label {
  position: relative;
  background: transparent;
  border: 1px solid transparent;
  border-radius: 12px;
  padding: 10px 14px;
  margin: 0;
  cursor: pointer;
  transition: background 240ms var(--ease), border-color 240ms var(--ease), transform 220ms var(--ease);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
  background: rgba(34, 211, 238, 0.06);
  border-color: var(--border);
  transform: translateX(2px);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background: linear-gradient(110deg, rgba(34, 211, 238, 0.16), rgba(59, 130, 246, 0.12), rgba(139, 92, 246, 0.16));
  border-color: rgba(103, 232, 249, 0.36);
  box-shadow: 0 8px 22px rgba(2, 6, 23, 0.35), inset 3px 0 0 #22D3EE;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }

[data-testid="stSidebar"] div[role="radiogroup"] > label p {
  font-size: 0.92rem;
  font-weight: 500;
  color: #CBD5E1;
  margin: 0;
  transition: color 200ms var(--ease);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
  color: var(--text);
  font-weight: 600;
}

.side-stats {
  margin-top: 22px;
  padding: 14px;
  border-radius: 14px;
  background: rgba(17, 24, 39, 0.72);
  backdrop-filter: blur(12px);
  border: 1px solid var(--border);
}

.side-stat-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 0.79rem;
  padding: 6px 0;
  color: var(--text-muted);
}

.side-stat-row + .side-stat-row { border-top: 1px solid rgba(103, 232, 249, 0.09); }

.side-stat-val {
  color: var(--text);
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.status-dot { width: 7px; height: 7px; border-radius: 999px; display: inline-block; }
.dot-ok { background: #22D3EE; box-shadow: 0 0 10px rgba(34, 211, 238, 0.8); }
.dot-warn { background: #F59E0B; box-shadow: 0 0 8px rgba(245, 158, 11, 0.65); }

.side-foot {
  margin-top: 18px;
  font-size: 0.71rem;
  line-height: 1.5;
  color: var(--text-muted);
  opacity: 0.8;
}

/* Entrance animation */
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(12px); }
  to { opacity: 1; transform: translateY(0); }
}

/* Cinematic hero section */
.hero-banner {
  position: relative;
  min-height: 440px;
  border-radius: var(--radius-lg);
  overflow: hidden;
  border: 1px solid var(--border);
  background-color: var(--bg-secondary);
  background-size: cover;
  background-position: center 22%;
  box-shadow: 0 28px 64px rgba(2, 6, 23, 0.72), 0 0 0 1px rgba(103, 232, 249, 0.08);
  display: flex;
  align-items: flex-end;
  margin-bottom: 1rem;
  animation: fadeUp 340ms var(--ease) both;
  transition: transform 320ms var(--ease), border-color 320ms var(--ease);
}

.hero-banner:hover { border-color: rgba(103, 232, 249, 0.3); }

.hero-fallback-bg {
  background-image:
    radial-gradient(ellipse 55% 60% at 84% 20%, rgba(34, 211, 238, 0.24), transparent 58%),
    radial-gradient(ellipse 50% 60% at 16% 85%, rgba(139, 92, 246, 0.26), transparent 56%),
    linear-gradient(135deg, #0E1629 0%, #070A13 100%);
}

.hero-scrim {
  position: absolute;
  inset: 0;
  background:
    linear-gradient(95deg, rgba(7, 10, 19, 0.96) 0%, rgba(7, 10, 19, 0.84) 44%, rgba(7, 10, 19, 0.24) 100%),
    linear-gradient(0deg, rgba(7, 10, 19, 0.97) 0%, rgba(7, 10, 19, 0.24) 55%, rgba(7, 10, 19, 0.32) 100%),
    radial-gradient(ellipse 65% 45% at 85% 15%, rgba(59, 130, 246, 0.14), transparent 60%);
}

.hero-body { position: relative; z-index: 2; padding: 2.8rem 3rem; max-width: 710px; }

.hero-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #E0F2FE;
  background: rgba(17, 24, 39, 0.68);
  border: 1px solid rgba(103, 232, 249, 0.28);
  backdrop-filter: blur(12px);
  padding: 5px 13px;
  border-radius: 999px;
  margin-bottom: 16px;
}

.hero-eyebrow-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: var(--cyan);
  box-shadow: 0 0 10px rgba(34, 211, 238, 0.95);
}

.hero-title {
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-size: clamp(2.1rem, 4.3vw, 3.5rem);
  font-weight: 700;
  line-height: 1.05;
  letter-spacing: -0.035em;
  color: #F8FAFC;
  margin: 0 0 14px;
  text-shadow: 0 6px 28px rgba(2, 6, 23, 0.7);
}

.hero-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 14px;
  font-size: 0.82rem;
  color: #E2E8F0;
}

.meta-pill {
  padding: 4px 11px;
  border-radius: 999px;
  background: rgba(17, 24, 39, 0.72);
  border: 1px solid rgba(103, 232, 249, 0.18);
  backdrop-filter: blur(10px);
  font-weight: 500;
  font-size: 0.77rem;
  color: #E2E8F0;
}

.meta-rating {
  background: linear-gradient(120deg, rgba(34, 211, 238, 0.2), rgba(139, 92, 246, 0.2));
  border-color: rgba(103, 232, 249, 0.42);
  color: #F8FAFC;
  font-weight: 600;
}

.hero-overview {
  font-size: 0.98rem;
  line-height: 1.58;
  color: #CBD5E1;
  margin: 0 0 24px;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.hero-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 11px; }

.btn-hero-primary, .btn-hero-secondary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 11px 22px;
  border-radius: 12px;
  font-size: 0.9rem;
  font-weight: 600;
  text-decoration: none !important;
  transition: transform 220ms var(--ease), box-shadow 240ms var(--ease), background 240ms var(--ease), border-color 240ms var(--ease);
}

.btn-hero-primary {
  background: var(--holo-grad);
  color: #FFFFFF !important;
  border: 1px solid rgba(255, 255, 255, 0.22);
  box-shadow: 0 10px 26px rgba(59, 130, 246, 0.36);
}

.btn-hero-primary:hover {
  transform: translateY(-2px);
  box-shadow: 0 14px 32px rgba(34, 211, 238, 0.38), 0 0 18px rgba(139, 92, 246, 0.3);
}

.btn-hero-secondary {
  background: rgba(17, 24, 39, 0.72);
  color: var(--text) !important;
  border: 1px solid rgba(103, 232, 249, 0.28);
  backdrop-filter: blur(12px);
}

.btn-hero-secondary:hover {
  background: rgba(23, 34, 53, 0.92);
  border-color: rgba(103, 232, 249, 0.58);
  transform: translateY(-2px);
}

.hero-note { margin-top: 12px; font-size: 0.72rem; color: var(--text-muted); }

/* Section headers */
.section-head {
  margin: 2rem 0 0.95rem;
  padding-bottom: 0.72rem;
  border-bottom: 1px solid var(--border);
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.section-head::after {
  content: "";
  position: absolute;
  left: 0;
  bottom: -1px;
  width: 84px;
  height: 2px;
  border-radius: 999px;
  background: var(--holo-grad);
}

.section-eyebrow-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

.section-eyebrow {
  font-size: 0.68rem;
  font-weight: 700;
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
  gap: 5px;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.63rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #E0F2FE;
  background: linear-gradient(120deg, rgba(34, 211, 238, 0.18), rgba(139, 92, 246, 0.22));
  border: 1px solid rgba(103, 232, 249, 0.34);
}

.section-title {
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-size: clamp(1.38rem, 2.3vw, 1.8rem);
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--text);
  margin: 0;
  line-height: 1.18;
}

.section-sub { font-size: 0.88rem; color: var(--text-muted); margin: 0; }

/* Movie grids & cinematic horizontal carousels */
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(182px, 1fr));
  gap: 20px;
  margin: 0.85rem 0 1.5rem;
  animation: fadeUp 320ms var(--ease) both;
}

.carousel {
  display: flex;
  gap: 18px;
  overflow-x: auto;
  overflow-y: hidden;
  padding: 8px 2px 16px;
  margin: 0.6rem 0 1.2rem;
  scroll-snap-type: x proximity;
  scrollbar-width: thin;
  scrollbar-color: rgba(103, 232, 249, 0.35) transparent;
  animation: fadeUp 320ms var(--ease) both;
}

.carousel::-webkit-scrollbar { height: 7px; }
.carousel::-webkit-scrollbar-track { background: rgba(17, 24, 39, 0.45); border-radius: 999px; }
.carousel::-webkit-scrollbar-thumb { background: linear-gradient(90deg, #22D3EE, #8B5CF6); border-radius: 999px; }

.carousel .card {
  flex: 0 0 198px;
  scroll-snap-align: start;
}

/* Holographic movie poster cards */
.card {
  position: relative;
  display: flex;
  flex-direction: column;
  border-radius: var(--radius);
  overflow: hidden;
  background: linear-gradient(180deg, rgba(23, 34, 53, 0.65) 0%, rgba(17, 24, 39, 0.96) 50%);
  border: 1px solid var(--border);
  box-shadow: var(--shadow-soft);
  transition: transform 260ms var(--ease), box-shadow 280ms var(--ease), border-color 260ms var(--ease);
}

.card:hover {
  transform: translateY(-6px);
  border-color: rgba(103, 232, 249, 0.45);
  box-shadow: var(--shadow-hover);
}

.card-ai {
  border-color: rgba(139, 92, 246, 0.32);
  box-shadow: 0 12px 30px rgba(2, 6, 23, 0.6), 0 0 0 1px rgba(34, 211, 238, 0.08);
}

.poster-wrap { position: relative; overflow: hidden; background: var(--bg-secondary); }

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
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 18px;
  text-align: center;
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-weight: 700;
  font-size: 0.94rem;
  color: #E2E8F0;
  background:
    radial-gradient(circle at 25% 20%, rgba(34, 211, 238, 0.2), transparent 55%),
    radial-gradient(circle at 75% 80%, rgba(139, 92, 246, 0.22), transparent 55%),
    linear-gradient(160deg, #172235, #0B1020);
}

.badge, .lang {
  position: absolute;
  top: 9px;
  background: rgba(7, 10, 19, 0.78);
  border: 1px solid rgba(103, 232, 249, 0.25);
  backdrop-filter: blur(10px);
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 0.71rem;
  font-weight: 600;
  z-index: 2;
}

.badge { left: 9px; color: #67E8F9; }
.lang { right: 9px; letter-spacing: 0.05em; color: #E2E8F0; }

.card-ai-tag {
  position: absolute;
  left: 9px;
  bottom: 9px;
  z-index: 2;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.6rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #F8FAFC;
  background: linear-gradient(120deg, rgba(34, 211, 238, 0.85), rgba(139, 92, 246, 0.9));
  backdrop-filter: blur(6px);
}

.over {
  position: absolute;
  inset: 0;
  background: linear-gradient(180deg, rgba(7, 10, 19, 0.76) 0%, rgba(11, 16, 32, 0.96) 100%);
  padding: 44px 13px 30px;
  font-size: 0.76rem;
  line-height: 1.44;
  color: #E2E8F0;
  opacity: 0;
  transition: opacity 250ms var(--ease);
  overflow: hidden;
  z-index: 1;
}

.card:hover .over { opacity: 1; }

.meta { padding: 12px 12px 13px; display: flex; flex-direction: column; flex: 1; }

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

.sub { color: var(--text-muted); font-size: 0.76rem; margin-top: 3px; font-weight: 500; }

.chips { margin-top: 8px; display: flex; gap: 5px; flex-wrap: wrap; }

.chips span {
  background: rgba(59, 130, 246, 0.12);
  border: 1px solid rgba(103, 232, 249, 0.18);
  color: #CBD5E1;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.67rem;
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
  border-radius: 9px;
  background: var(--holo-grad);
  border: 1px solid rgba(255, 255, 255, 0.18);
  color: #FFFFFF !important;
  text-decoration: none !important;
  font-size: 0.75rem;
  font-weight: 600;
  transition: transform 220ms var(--ease), box-shadow 220ms var(--ease), filter 220ms var(--ease);
}

.trailer:hover {
  transform: translateY(-1px);
  filter: brightness(1.08);
  box-shadow: 0 8px 20px rgba(34, 211, 238, 0.28);
}

.trailer-alts { display: flex; gap: 5px; flex-wrap: wrap; }

.trailer-alt {
  flex: 1 1 auto;
  text-align: center;
  padding: 4px 6px;
  border-radius: 8px;
  background: rgba(23, 34, 53, 0.78);
  border: 1px solid var(--border);
  color: #E2E8F0 !important;
  text-decoration: none !important;
  font-size: 0.67rem;
  font-weight: 500;
  transition: background 200ms var(--ease), border-color 200ms var(--ease), color 200ms var(--ease);
}

.trailer-alt:hover {
  background: rgba(59, 130, 246, 0.24);
  border-color: rgba(103, 232, 249, 0.45);
  color: #FFFFFF !important;
}

.trailer-note { font-size: 0.64rem; line-height: 1.28; color: var(--text-muted); text-align: center; }

.trailer-search {
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 6px 8px;
  border-radius: 9px;
  background: rgba(139, 92, 246, 0.12);
  border: 1px solid rgba(167, 139, 250, 0.3);
  color: #DDD6FE !important;
  text-decoration: none !important;
  font-size: 0.69rem;
  font-weight: 600;
  line-height: 1.22;
  transition: background 200ms var(--ease), border-color 200ms var(--ease), color 200ms var(--ease);
}

.trailer-search:hover {
  background: rgba(139, 92, 246, 0.28);
  border-color: rgba(103, 232, 249, 0.48);
  color: #FFFFFF !important;
}

/* Movie details spotlight panel */
.detail-panel {
  position: relative;
  border-radius: var(--radius-lg);
  overflow: hidden;
  background-color: var(--bg-secondary);
  background-size: cover;
  background-position: center;
  border: 1px solid rgba(103, 232, 249, 0.26);
  box-shadow: 0 24px 54px rgba(2, 6, 23, 0.72), 0 0 28px rgba(59, 130, 246, 0.12);
  margin: 0.9rem 0 1.4rem;
  animation: fadeUp 280ms var(--ease) both;
}

.detail-scrim {
  position: relative;
  display: flex;
  gap: 26px;
  padding: 26px;
  background: linear-gradient(100deg, rgba(7, 10, 19, 0.96) 0%, rgba(11, 16, 32, 0.92) 55%, rgba(11, 16, 32, 0.78) 100%);
  backdrop-filter: blur(8px);
  align-items: flex-start;
}

.detail-poster {
  width: 184px;
  min-width: 184px;
  border-radius: 14px;
  overflow: hidden;
  border: 1px solid rgba(103, 232, 249, 0.28);
  box-shadow: 0 14px 32px rgba(2, 6, 23, 0.65);
}

.detail-poster img { width: 100%; display: block; aspect-ratio: 2 / 3; object-fit: cover; }

.detail-content { flex: 1; min-width: 0; }

.detail-title {
  font-family: 'DM Sans', 'Inter', sans-serif;
  font-size: clamp(1.45rem, 2.6vw, 2.15rem);
  font-weight: 700;
  color: var(--text);
  margin: 0 0 10px;
}

.detail-overview { font-size: 0.94rem; line-height: 1.62; color: #CBD5E1; margin: 14px 0 18px; }
.detail-trailers { display: flex; flex-wrap: wrap; gap: 9px; align-items: center; }

/* Search posters & fuzzy match badge */
.search-poster, .search-poster-ph {
  width: 54px;
  height: 81px;
  aspect-ratio: 2 / 3;
  border-radius: 9px;
  border: 1px solid var(--border);
  overflow: hidden;
  display: block;
  flex-shrink: 0;
}

.search-poster { object-fit: cover; background: var(--bg-secondary); }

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
  background:
    radial-gradient(circle at 30% 20%, rgba(34, 211, 238, 0.2), transparent 60%),
    linear-gradient(160deg, #172235, #0B1020);
}

.match-count { font-size: 0.8rem; color: var(--text-muted); margin: -4px 0 8px; }

.match-badge {
  display: inline-block;
  margin-left: 6px;
  padding: 1px 8px;
  border-radius: 999px;
  background: linear-gradient(120deg, rgba(34, 211, 238, 0.16), rgba(139, 92, 246, 0.2));
  border: 1px solid rgba(103, 232, 249, 0.36);
  color: #67E8F9;
  font-size: 0.67rem;
  font-weight: 600;
  vertical-align: middle;
}

/* Empty states */
.empty-state {
  border-radius: var(--radius);
  border: 1px dashed rgba(103, 232, 249, 0.26);
  background: rgba(11, 16, 32, 0.68);
  backdrop-filter: blur(10px);
  padding: 28px 22px;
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

.empty-body { font-size: 0.86rem; color: var(--text-muted); max-width: 540px; margin: 0 auto; line-height: 1.5; }

/* Streamlit controls polish */
.stTextInput input {
  background: rgba(11, 16, 32, 0.82) !important;
  backdrop-filter: blur(12px);
  border: 1px solid rgba(103, 232, 249, 0.24) !important;
  border-radius: 12px !important;
  color: var(--text) !important;
  padding: 0.66rem 0.95rem !important;
  transition: border-color 220ms var(--ease), box-shadow 220ms var(--ease), background 220ms var(--ease);
}

.stTextInput input:focus {
  background: rgba(17, 24, 39, 0.95) !important;
  border-color: var(--cyan) !important;
  box-shadow: 0 0 0 3px rgba(34, 211, 238, 0.18), 0 0 18px rgba(34, 211, 238, 0.14) !important;
}

div[data-baseweb="select"] > div {
  background: rgba(11, 16, 32, 0.82) !important;
  border-color: rgba(103, 232, 249, 0.22) !important;
  border-radius: 11px !important;
  transition: border-color 200ms var(--ease);
}

div[data-baseweb="select"] > div:hover { border-color: rgba(103, 232, 249, 0.42) !important; }

.stButton > button {
  border-radius: 11px;
  border: 1px solid var(--border);
  background: rgba(23, 34, 53, 0.86);
  color: var(--text);
  font-weight: 600;
  transition: background 220ms var(--ease), border-color 220ms var(--ease), transform 200ms var(--ease), box-shadow 220ms var(--ease);
}

.stButton > button:hover {
  border-color: rgba(103, 232, 249, 0.48);
  background: rgba(30, 44, 68, 0.95);
  transform: translateY(-1px);
  box-shadow: 0 8px 20px rgba(2, 6, 23, 0.45);
}

.stButton > button[kind="primary"] {
  background: var(--holo-grad);
  border-color: rgba(255, 255, 255, 0.2);
  color: #FFFFFF;
  box-shadow: 0 10px 24px rgba(59, 130, 246, 0.34);
}

.stButton > button[kind="primary"]:hover {
  filter: brightness(1.07);
  box-shadow: 0 12px 28px rgba(34, 211, 238, 0.34);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 8px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 8px;
}

.stTabs [data-baseweb="tab"] {
  border-radius: 10px;
  padding: 8px 16px;
  font-weight: 600;
  font-size: 0.9rem;
  color: var(--text-muted);
  background: transparent;
  transition: background 220ms var(--ease), color 220ms var(--ease), border-color 220ms var(--ease);
}

.stTabs [data-baseweb="tab"]:hover { color: var(--text); background: rgba(34, 211, 238, 0.08); }

.stTabs [aria-selected="true"] {
  color: var(--text) !important;
  background: linear-gradient(120deg, rgba(34, 211, 238, 0.18), rgba(139, 92, 246, 0.2)) !important;
  box-shadow: inset 0 -2px 0 #22D3EE;
}

/* Footer */
.footer {
  margin-top: 3rem;
  padding-top: 1.3rem;
  border-top: 1px solid var(--border);
  color: var(--text-muted);
  font-size: 0.78rem;
  text-align: center;
  line-height: 1.55;
}

/* Responsive layouts */
@media (max-width: 900px) {
  [data-testid="stAppViewContainer"] .main .block-container { padding: 1.1rem 1.1rem 2.3rem; }
  .hero-banner { min-height: 360px; }
  .hero-body { padding: 1.85rem 1.6rem; }
  .grid { grid-template-columns: repeat(auto-fill, minmax(152px, 1fr)); gap: 14px; }
  .carousel .card { flex: 0 0 162px; }
  .detail-scrim { flex-direction: column; padding: 20px; }
  .detail-poster { width: 146px; min-width: 146px; }
}

@media (max-width: 600px) {
  .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
  .carousel .card { flex: 0 0 148px; }
  .hero-banner { min-height: 315px; border-radius: 16px; }
  .hero-body { padding: 1.4rem 1.2rem; }
  .btn-hero-primary, .btn-hero-secondary { padding: 9px 15px; font-size: 0.84rem; }
}

/* Accessibility: respect reduced motion */
@media (prefers-reduced-motion: reduce) {
  .hero-banner, .grid, .carousel, .detail-panel { animation: none !important; }
  .card, .poster, .over, .trailer, .trailer-alt, .trailer-search,
  .btn-hero-primary, .btn-hero-secondary,
  [data-testid="stSidebar"] div[role="radiogroup"] > label {
    transition: none !important;
  }
  .card:hover, .card:hover .poster, .btn-hero-primary:hover, .btn-hero-secondary:hover {
    transform: none !important;
  }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

BRAND_SVG = (
    '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" '
    'stroke="#F8FAFC" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="2" y="4" width="20" height="16" rx="3.5"></rect>'
    '<path d="M10 9l5 3-5 3V9z" fill="#F8FAFC" stroke="none"></path></svg>'
)

PLAY_SVG = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">'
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
            '<div class="hero-eyebrow"><span class="hero-eyebrow-dot"></span>CineVault · AI Discovery Engine</div>'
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
# Sidebar navigation & system status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="brand"><div class="brand-mark">{BRAND_SVG}</div>'
        '<div><div class="brand-name">CineVault</div>'
        '<div class="brand-tag">AI Cinema Engine</div></div></div>'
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
    api_label = "Online" if TMDB_KEY else "No Key"
    st.markdown(
        f'<div class="side-stats">'
        f'<div class="side-stat-row"><span>TMDB Engine</span>'
        f'<span class="side-stat-val"><span class="status-dot {api_dot}"></span>{api_label}</span></div>'
        f'<div class="side-stat-row"><span>TMDB Rated</span>'
        f'<span class="side-stat-val">{len(st.session_state.tmdb_ratings)}</span></div>'
        f'<div class="side-stat-row"><span>MovieLens Rated</span>'
        f'<span class="side-stat-val">{len(st.session_state.my_ratings)}</span></div>'
        f'<div class="side-stat-row"><span>Fuzzy Threshold</span>'
        f'<span class="side-stat-val">{FUZZY_MATCH_THRESHOLD}%</span></div>'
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
        b1, b2, _ = st.columns([1.3, 1.6, 4.2])
        toggle_label = "Hide Details" if st.session_state.show_hero_details else "Explore Movie"
        if b1.button(toggle_label, key="hero_explore", use_container_width=True):
            st.session_state.show_hero_details = not st.session_state.show_hero_details
            st.rerun()
        b2.button(
            "Get Recommendations",
            key="hero_get_recs",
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
                            f"<span style='color:#94A3B8;font-size:0.82rem'>"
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
                            f"<span style='color:#67E8F9;font-size:0.82rem'>Rated {item['rating']} / 5</span>",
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
                                f"<span style='color:#94A3B8;font-size:0.8rem'>{meta_line}</span>",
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
                            f"<span style='color:#67E8F9;font-size:0.82rem'>Rated {r} / 5</span>",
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
    'CineVault · Holographic AI Movie Discovery · Movie data provided by MovieLens (GroupLens) '
    'and The Movie Database (TMDB). This product uses the TMDB API but is not endorsed or certified by TMDB.'
    '</div>',
    unsafe_allow_html=True,
)
