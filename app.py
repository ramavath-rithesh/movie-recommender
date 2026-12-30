"""Streamlit web app for the Movie Recommender.

Run with:  streamlit run app.py

Tabs:
    1. Worldwide picks  - rate any movie from TMDB, get recommendations (needs TMDB key)
    2. Latest releases  - new movies from any country (needs TMDB key)
    3. MovieLens model  - our own matrix factorization model on MovieLens data
"""

import html
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import DEFAULT_DATA_DIR, load_data, load_links  # noqa: E402
from recommender import ContentRecommender, MFRecommender, popular_movies  # noqa: E402
from tmdb_client import (  # noqa: E402
    LANGUAGES,
    YOUTUBE_SEARCH_URL,
    YOUTUBE_WATCH_URL,
    TMDBClient,
    TMDBError,
    aggregate_recommendations,
    youtube_trailer_search_url,
)

RATING_OPTIONS = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# ---------------------------------------------------------------------------
# Design: all colours and sizes live here, so it is easy to restyle
# ---------------------------------------------------------------------------
CSS = """
<style>
.block-container { padding-top: 2rem; max-width: 1250px; }
.hero { padding: 2.2rem 2.4rem; border-radius: 22px; margin-bottom: 1.4rem;
  background: linear-gradient(120deg, #1b1f3b 0%, #4b1f7a 55%, #e50914 130%);
  box-shadow: 0 10px 30px rgba(0,0,0,.4); }
.hero h1 { margin: 0; font-size: 2.6rem; line-height: 1.1; }
.hero p { margin: .5rem 0 0; font-size: 1.05rem; opacity: .85; }
.hero .pills { margin-top: 1rem; display: flex; gap: .5rem; flex-wrap: wrap; }
.hero .pills span { background: rgba(255,255,255,.14); padding: 4px 12px;
  border-radius: 999px; font-size: .82rem; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(165px, 1fr));
  gap: 20px; margin: .8rem 0 1.5rem; }
.card { position: relative; display: flex; flex-direction: column; border-radius: 14px;
  overflow: hidden; background: #151a2e;
  box-shadow: 0 6px 18px rgba(0,0,0,.4); transition: transform .2s ease, box-shadow .2s ease; }
.card:hover { transform: translateY(-6px) scale(1.02); box-shadow: 0 14px 30px rgba(0,0,0,.6); }
.poster-wrap { position: relative; overflow: hidden; }
.poster { width: 100%; aspect-ratio: 2 / 3; object-fit: cover; display: block; background: #1d2240; }
.ph { aspect-ratio: 2 / 3; display: flex; align-items: center; justify-content: center;
  padding: 14px; text-align: center; font-weight: 600;
  background: linear-gradient(160deg, #2a2f55, #14172b); }
.badge, .lang { position: absolute; top: 8px; background: rgba(0,0,0,.78);
  padding: 2px 9px; border-radius: 999px; font-size: .76rem; font-weight: 600; }
.badge { left: 8px; }
.lang { right: 8px; letter-spacing: .04em; }
.over { position: absolute; inset: 0; background: rgba(8,10,20,.93); padding: 14px;
  font-size: .8rem; line-height: 1.35; opacity: 0; transition: opacity .2s ease; overflow: hidden; }
.card:hover .over { opacity: 1; }
.meta { padding: 10px 11px 13px; display: flex; flex-direction: column; flex: 1; }
.t { font-weight: 600; font-size: .92rem; line-height: 1.25; display: -webkit-box;
  -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.sub { opacity: .65; font-size: .8rem; margin-top: 3px; }
.chips { margin-top: 7px; display: flex; gap: 5px; flex-wrap: wrap; }
.chips span { background: rgba(229,9,20,.18); color: #ff8a90; padding: 1px 8px;
  border-radius: 999px; font-size: .7rem; }
.trailer-wrap { margin-top: auto; padding-top: 10px; display: flex; flex-direction: column; gap: 6px; }
.trailer { display: flex; align-items: center; justify-content: center; gap: 5px;
  padding: 6px 10px; border-radius: 8px;
  background: rgba(229,9,20,.16); border: 1px solid rgba(229,9,20,.45);
  color: #ff9ea3 !important; text-decoration: none !important;
  font-size: .78rem; font-weight: 600; transition: background .15s ease, color .15s ease, border-color .15s ease; }
.trailer:hover { background: #e50914; color: #fff !important; border-color: #e50914; }
.trailer-alts { display: flex; gap: 5px; flex-wrap: wrap; }
.trailer-alt { flex: 1 1 auto; text-align: center; padding: 3px 6px; border-radius: 6px;
  background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);
  color: #d6daee !important; text-decoration: none !important;
  font-size: .7rem; font-weight: 500; transition: background .15s ease, color .15s ease, border-color .15s ease; }
.trailer-alt:hover { background: rgba(229,9,20,.25); color: #fff !important; border-color: rgba(229,9,20,.45); }
.trailer-note { font-size: .66rem; line-height: 1.25; color: #9ea6c4; text-align: center; }
.trailer-search { display: flex; align-items: center; justify-content: center; text-align: center;
  padding: 5px 8px; border-radius: 7px;
  background: rgba(99,125,255,.14); border: 1px solid rgba(130,154,255,.4);
  color: #c8d3ff !important; text-decoration: none !important;
  font-size: .72rem; font-weight: 600; line-height: 1.2;
  transition: background .15s ease, color .15s ease, border-color .15s ease; }
.trailer-search:hover { background: rgba(99,125,255,.32); color: #fff !important; border-color: rgba(154,175,255,.75); }
h2, h3 { letter-spacing: -.01em; }
.stTabs [data-baseweb="tab"] { font-size: 1rem; padding: 10px 18px; }
.footer { opacity: .55; font-size: .78rem; text-align: center; margin: 2rem 0 .5rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def card_html(movie):
    """One poster card. Everything coming from outside is escaped."""
    title = html.escape(movie["title"])
    if movie.get("poster"):
        image = f'<img class="poster" loading="lazy" src="{html.escape(movie["poster"])}" alt="{title}">'
    else:
        image = f'<div class="ph">{title}</div>'
    rating = movie.get("rating") or 0
    badge = f'<div class="badge">⭐ {rating:.1f}</div>' if rating else ""
    language = movie.get("language") or ""
    lang_tag = f'<div class="lang">{html.escape(language.upper())}</div>' if language else ""
    overview = html.escape((movie.get("overview") or "No description available.")[:230])
    chips = "".join(f"<span>{html.escape(g)}</span>" for g in (movie.get("genres") or [])[:2])
    year = html.escape(str(movie.get("year") or ""))
    raw_candidates = movie.get("trailer_candidates")
    normalized_candidates = []
    if isinstance(raw_candidates, (list, tuple)):
        for item in raw_candidates:
            if isinstance(item, dict):
                normalized_candidates.append(
                    {"url": item.get("url"), "official": item.get("official") is True}
                )
    legacy_raw = movie.get("trailer_urls")
    legacy_urls = list(legacy_raw) if isinstance(legacy_raw, (list, tuple)) else []
    if not legacy_urls and movie.get("trailer_url"):
        legacy_urls = [movie.get("trailer_url")]
    normalized_candidates.extend({"url": url, "official": False} for url in legacy_urls)

    valid_candidates = []
    by_url = {}
    for item in normalized_candidates:
        url = item.get("url")
        if not isinstance(url, str) or not url.startswith(YOUTUBE_WATCH_URL):
            continue
        is_official = item.get("official") is True
        if url in by_url:
            if is_official and not by_url[url]["official"]:
                by_url[url]["official"] = True
            continue
        entry = {"url": url, "official": is_official}
        by_url[url] = entry
        valid_candidates.append(entry)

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
    if isinstance(search_url, str) and search_url.startswith(YOUTUBE_SEARCH_URL):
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


# ---------------------------------------------------------------------------
# Data and models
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


@st.cache_data(show_spinner="Loading MovieLens data...")
def get_movielens():
    return load_data(), load_links(DEFAULT_DATA_DIR)


@st.cache_resource(show_spinner="Training the model...")
def get_models(_ratings, _movies):
    return MFRecommender(n_factors=30).fit(_ratings), ContentRecommender(_movies)


@st.cache_resource(show_spinner=False)
def get_ml_info(_ratings, _movies):
    """{movieId: title, year, genres, average rating} for building cards."""
    means = _ratings.groupby("movieId")["rating"].mean()
    info = {}
    for row in _movies.itertuples():
        info[int(row.movieId)] = {
            "title": row.title, "year": "" if pd.isna(row.year) else int(row.year),
            "genres": row.genres, "rating": float(means.get(row.movieId, 0)),
        }
    return info


def genre_names(movie, id_to_name):
    return [id_to_name[g] for g in movie.get("genre_ids", []) if g in id_to_name]


def movielens_cards(movie_ids, ml_info, links):
    """Cards for MovieLens movies, with posters from TMDB when a key is available."""
    posters = {}
    if TMDB_KEY:
        tmdb_ids = {mid: links[mid] for mid in movie_ids if mid in links}
        try:
            fetched = TMDBClient(TMDB_KEY).details_many(list(set(tmdb_ids.values())))
        except TMDBError:
            fetched = {}
        posters = {mid: fetched[t] for mid, t in tmdb_ids.items() if t in fetched}
    cards = []
    for mid in movie_ids:
        card = dict(ml_info[mid])
        if mid in links:
            card["tmdb_id"] = links[mid]
        extra = posters.get(mid)
        if extra:
            card.update(poster=extra["poster"], overview=extra["overview"], language=extra["language"])
        cards.append(card)
    return cards


def thumb(movie_poster):
    if movie_poster:
        st.image(movie_poster, width=48)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>🎬 Movie Recommender</h1>'
    "<p>Discover movies from all over the world. Rate a few you know and get picks made for you.</p>"
    '<div class="pills"><span>🌍 Every country</span><span>🆕 New releases</span>'
    "<span>🤖 Machine learning</span></div></div>",
    unsafe_allow_html=True,
)

tab_world, tab_latest, tab_ml = st.tabs(["🌍 Worldwide picks", "🆕 Latest releases", "📊 MovieLens model"])

NO_KEY_HELP = (
    "This tab needs a free TMDB API key.\n\n"
    "1. Create an account at themoviedb.org and request a key under Settings → API.\n"
    "2. In the terminal run: `export TMDB_API_KEY=\"your_key\"`, then restart the app.\n"
    "3. Never put the key in your code or commit it to GitHub."
)

genre_map, id_to_genre = {}, {}
if TMDB_KEY:
    try:
        genre_map = tmdb_genres(TMDB_KEY)
        id_to_genre = {v: k for k, v in genre_map.items()}
    except TMDBError as exc:
        st.error(str(exc))


def with_genres(movies):
    for m in movies:
        m["genres"] = genre_names(m, id_to_genre)
    return movies


# ---------------------------------------------------------------------------
# Tab 1: worldwide picks
# ---------------------------------------------------------------------------
with tab_world:
    if not TMDB_KEY:
        st.info(NO_KEY_HELP)
    else:
        if "tmdb_ratings" not in st.session_state:
            st.session_state.tmdb_ratings = {}

        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("1. Find and rate movies you have seen")
            query = st.text_input("Search any movie, from any country", placeholder="e.g. RRR, Parasite, Amélie")
            if query:
                try:
                    found = tmdb_search(TMDB_KEY, query)[:6]
                except TMDBError as exc:
                    st.error(str(exc))
                    found = None  # an error is not the same as "no results"
                if found is not None and not found:
                    st.info("No movie found.")
                for movie in found or []:
                    c0, c1, c2 = st.columns([1, 3, 3], vertical_alignment="center")
                    with c0:
                        thumb(movie["poster_small"])
                    c1.markdown(f"**{movie['title']}**  \n{movie['year'] or '?'} · {movie['language'].upper()}")
                    rating = c2.select_slider(
                        "Rating", options=RATING_OPTIONS, value=4,
                        key=f"tr{movie['id']}", label_visibility="collapsed",
                    )
                    if c2.button("Add", key=f"ta{movie['id']}"):
                        st.session_state.tmdb_ratings[movie["id"]] = {
                            "title": movie["title"], "rating": rating, "poster": movie["poster_small"],
                        }
                        st.rerun()

        with right:
            st.subheader("2. Your ratings")
            if st.session_state.tmdb_ratings:
                for mid, item in list(st.session_state.tmdb_ratings.items()):
                    c0, c1, c2 = st.columns([1, 5, 1], vertical_alignment="center")
                    with c0:
                        thumb(item["poster"])
                    c1.markdown(f"**{item['title']}** — ⭐ {item['rating']}")
                    if c2.button("✕", key=f"td{mid}"):
                        del st.session_state.tmdb_ratings[mid]
                        st.rerun()
            else:
                st.info("No ratings yet. Search on the left and add a few.")
            lang_name = st.selectbox("Language of recommendations", list(LANGUAGES), key="rec_lang")
            n = st.slider("How many recommendations?", 5, 20, 10, key="rec_n")
            get_clicked = st.button("✨ Get recommendations", type="primary", key="get_world")

        if get_clicked:
            liked = {m: v["rating"] for m, v in st.session_state.tmdb_ratings.items()}
            if sum(1 for r in liked.values() if r >= 3.5) < 2:
                st.warning("Rate at least 2 movies 3.5 or higher so we know what you like.")
            else:
                try:
                    with st.spinner("Finding movies..."):
                        recs = aggregate_recommendations(
                            liked, lambda mid: tmdb_recs(TMDB_KEY, mid),
                            n=n, language=LANGUAGES[lang_name],
                        )
                except TMDBError as exc:
                    st.error(str(exc))
                    recs = []
                if recs:
                    st.subheader("3. Recommended for you")
                    show_cards(with_genres([m for m, _ in recs]))
                else:
                    st.info("No matches. Try 'Any language' or add more liked movies.")

# ---------------------------------------------------------------------------
# Tab 2: latest releases
# ---------------------------------------------------------------------------
with tab_latest:
    if not TMDB_KEY:
        st.info(NO_KEY_HELP)
    else:
        f1, f2, f3 = st.columns(3)
        lang_name = f1.selectbox("Language", list(LANGUAGES), key="new_lang")
        genre_name = f2.selectbox("Genre", ["Any genre"] + list(genre_map), key="new_genre")
        days = f3.slider("Released in the last (days)", 30, 365, 120, key="new_days")
        try:
            latest = tmdb_new(TMDB_KEY, LANGUAGES[lang_name], genre_map.get(genre_name), days)
        except TMDBError as exc:
            st.error(str(exc))
            latest = []
        if latest:
            show_cards(with_genres([dict(m) for m in latest[:20]]))
        else:
            st.info("No releases found for these filters. Try a longer period or another language.")

# ---------------------------------------------------------------------------
# Tab 3: our own MovieLens model
# ---------------------------------------------------------------------------
with tab_ml:
    st.caption(
        "This tab uses our own matrix factorization model trained on MovieLens "
        "(about 9,700 movies, up to 2018). Posters appear when a TMDB key is set."
    )
    (ratings, movies), links = get_movielens()
    svd, content = get_models(ratings, movies)
    ml_info = get_ml_info(ratings, movies)

    sub_rec, sub_sim, sub_pop = st.tabs(["Your recommendations", "Similar movies", "Popular movies"])

    with sub_rec:
        if "my_ratings" not in st.session_state:
            st.session_state.my_ratings = {}
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("1. Rate movies you have seen")
            query = st.text_input("Search for a movie", placeholder="e.g. matrix", key="ml_query")
            if query:
                matches = movies[movies["title"].str.contains(query, case=False, regex=False)].head(30)
                if matches.empty:
                    st.info("No movie found. Try another search.")
                for _, row in matches.iterrows():
                    c1, c2 = st.columns([3, 3], vertical_alignment="center")
                    c1.markdown(f"**{row['title']}**  \n{', '.join(row['genres'])}")
                    rating = c2.select_slider(
                        "Rating", options=RATING_OPTIONS, value=4,
                        key=f"r{row['movieId']}", label_visibility="collapsed",
                    )
                    if c2.button("Add", key=f"a{row['movieId']}"):
                        st.session_state.my_ratings[int(row["movieId"])] = rating
                        st.rerun()
        with right:
            st.subheader("2. Your ratings")
            if st.session_state.my_ratings:
                for mid, r in list(st.session_state.my_ratings.items()):
                    c1, c2 = st.columns([5, 1], vertical_alignment="center")
                    c1.markdown(f"**{ml_info[mid]['title']}** — ⭐ {r}")
                    if c2.button("✕", key=f"d{mid}"):
                        del st.session_state.my_ratings[mid]
                        st.rerun()
            else:
                st.info("No ratings yet. Search on the left and add a few.")
            n_ml = st.slider("How many recommendations?", 5, 20, 10, key="ml_n")
            ml_clicked = st.button("✨ Get recommendations", type="primary", key="get_ml")

        if ml_clicked:
            if len(st.session_state.my_ratings) < 3:
                st.warning("Add at least 3 rated movies for better results.")
            else:
                recs = svd.recommend_for_ratings(st.session_state.my_ratings, n_ml)
                st.subheader("3. Recommended for you")
                with st.spinner("Loading posters..."):
                    show_cards(movielens_cards([mid for mid, _ in recs], ml_info, links))

    with sub_sim:
        q = st.text_input("Type part of a movie title", key="sim_q", placeholder="e.g. toy story")
        if q:
            title = content.find_title(q)
            if title is None:
                st.info("No movie found.")
            else:
                st.write(f"Movies similar to **{title.title()}**:")
                similar = content.similar_to(title, 10)
                show_cards(movielens_cards([int(m) for m in similar["movieId"]], ml_info, links))

    with sub_pop:
        min_votes = st.slider("Minimum number of ratings", 10, 200, 50)
        top = popular_movies(ratings, movies, n=20, min_ratings=min_votes)
        show_cards(movielens_cards([int(m) for m in top["movieId"]], ml_info, links))

st.markdown(
    '<div class="footer">Movie data: MovieLens (GroupLens) and TMDB. '
    "This product uses the TMDB API but is not endorsed or certified by TMDB.</div>",
    unsafe_allow_html=True,
)