"""Small client for The Movie Database (TMDB) API.

TMDB covers movies from every country, including new releases, so the app is
not limited to the old MovieLens dataset.

Get a free API key: https://www.themoviedb.org/settings/api
Never commit the key to GitHub. Provide it as an environment variable:
    export TMDB_API_KEY="your_key_here"
or in .streamlit/secrets.toml:
    TMDB_API_KEY = "your_key_here"

This product uses the TMDB API but is not endorsed or certified by TMDB.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from urllib.parse import parse_qs, quote, quote_plus, urlparse

import requests

BASE_URL = "https://api.themoviedb.org/3"
IMAGE_URL = "https://image.tmdb.org/t/p/w342"
THUMB_URL = "https://image.tmdb.org/t/p/w92"
BACKDROP_URL = "https://image.tmdb.org/t/p/w1280"
YOUTUBE_WATCH_URL = "https://www.youtube.com/watch?v="
YOUTUBE_SEARCH_URL = "https://www.youtube.com/results?search_query="
YOUTUBE_HOSTS = frozenset({"www.youtube.com", "youtube.com", "m.youtube.com"})

# Movie details and trailers never change much, so keep them for the life of the app
_DETAILS_CACHE = {}
_TRAILER_CACHE = {}

# Display name -> TMDB original_language code
LANGUAGES = {
    "Any language": None,
    "English": "en",
    "Hindi": "hi",
    "Telugu": "te",
    "Tamil": "ta",
    "Malayalam": "ml",
    "Kannada": "kn",
    "Korean": "ko",
    "Japanese": "ja",
    "Chinese": "zh",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Italian": "it",
    "Turkish": "tr",
    "Thai": "th",
}


class TMDBError(Exception):
    """Raised when the TMDB API cannot be used (missing key, bad key, no network)."""


def _normalize_movie_id(movie_id):
    """Return a positive integer TMDB movie ID, or None if invalid."""
    if isinstance(movie_id, bool) or movie_id is None:
        return None
    if isinstance(movie_id, int):
        return movie_id if movie_id > 0 else None
    if isinstance(movie_id, str) and movie_id.strip().isdigit():
        mid = int(movie_id.strip())
        return mid if mid > 0 else None
    if hasattr(movie_id, "item"):
        return _normalize_movie_id(movie_id.item())
    return None


def is_valid_youtube_watch_url(url):
    """Return True only for https YouTube /watch URLs with a non-empty video ID."""
    if not isinstance(url, str):
        return False
    stripped = url.strip()
    if not stripped or any(ch.isspace() or ord(ch) < 32 for ch in stripped):
        return False
    parsed = urlparse(stripped)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in YOUTUBE_HOSTS:
        return False
    if parsed.path != "/watch":
        return False
    video_ids = parse_qs(parsed.query).get("v") or []
    return bool(video_ids and video_ids[0].strip())


def is_valid_youtube_search_url(url):
    """Return True only for https YouTube /results URLs with a non-empty search_query."""
    if not isinstance(url, str):
        return False
    stripped = url.strip()
    if not stripped or any(ch.isspace() or ord(ch) < 32 for ch in stripped):
        return False
    parsed = urlparse(stripped)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in YOUTUBE_HOSTS:
        return False
    if parsed.path != "/results":
        return False
    queries = parse_qs(parsed.query).get("search_query") or []
    return bool(queries and queries[0].strip())


def _image_url(base_url, path):
    """Build a TMDB image URL from a validated relative path, or None if invalid."""
    if not isinstance(path, str):
        return None
    clean = path.strip()
    if not clean or not clean.startswith("/") or ".." in clean:
        return None
    if any(ch.isspace() or ch in "\"'()<>\\" or ord(ch) < 32 for ch in clean):
        return None
    return f"{base_url}{clean}"


def youtube_trailer_search_url(title, year=None):
    """Build a YouTube search URL for finding an official trailer by movie title."""
    if not isinstance(title, str):
        return None
    clean_title = title.strip()
    if not clean_title:
        return None
    parts = [clean_title]
    year_str = str(year).strip() if year is not None else ""
    if year_str and year_str not in clean_title:
        parts.append(year_str)
    if not clean_title.lower().endswith("trailer"):
        parts.append("official trailer")
    return f"{YOUTUBE_SEARCH_URL}{quote_plus(' '.join(parts))}"


def _select_trailer_candidates(videos):
    """Return deduplicated YouTube trailer candidates (official first, TMDB order preserved).

    Each item is a dict: {"url": str, "official": bool}.
    If a duplicate key first appears unofficial and later official, it is promoted.
    """
    if not isinstance(videos, list):
        return []
    official_keys = []
    other_keys = []
    official_set = set()
    other_set = set()
    for video in videos:
        if not isinstance(video, dict):
            continue
        if video.get("site") != "YouTube" or video.get("type") != "Trailer":
            continue
        raw_key = video.get("key")
        if not isinstance(raw_key, str):
            continue
        key = raw_key.strip()
        if not key or any(ch.isspace() or ord(ch) < 32 for ch in key) or key in official_set:
            continue
        if video.get("official") is True:
            if key in other_set:
                other_set.remove(key)
                other_keys.remove(key)
            official_set.add(key)
            official_keys.append(key)
        elif key not in other_set:
            other_set.add(key)
            other_keys.append(key)
    candidates = [
        {"url": f"{YOUTUBE_WATCH_URL}{quote(key, safe='')}", "official": True}
        for key in official_keys
    ]
    candidates.extend(
        {"url": f"{YOUTUBE_WATCH_URL}{quote(key, safe='')}", "official": False}
        for key in other_keys
    )
    return candidates


def _select_trailer_urls(videos):
    """Return deduplicated YouTube trailer URLs (official first, preserving TMDB order)."""
    return [c["url"] for c in _select_trailer_candidates(videos)]


def _select_trailer_url(videos):
    """Pick the best YouTube trailer URL (official preferred, else first match)."""
    urls = _select_trailer_urls(videos)
    return urls[0] if urls else None


def normalize(movie):
    """Turn a raw TMDB movie into a small, predictable dict."""
    release = movie.get("release_date") or ""
    poster = movie.get("poster_path")
    backdrop = movie.get("backdrop_path")
    genre_ids = movie.get("genre_ids")
    if not isinstance(genre_ids, list) or not genre_ids:
        raw_genres = movie.get("genres")
        genre_ids = (
            [g["id"] for g in raw_genres if isinstance(g, dict) and "id" in g]
            if isinstance(raw_genres, list)
            else []
        )
    raw_runtime = movie.get("runtime")
    runtime = (
        int(raw_runtime)
        if isinstance(raw_runtime, int) and not isinstance(raw_runtime, bool) and raw_runtime > 0
        else None
    )
    return {
        "id": movie["id"],
        "title": movie.get("title") or movie.get("original_title") or "Untitled",
        "year": release[:4],
        "release_date": release,
        "overview": movie.get("overview") or "",
        "poster": _image_url(IMAGE_URL, poster),
        "poster_small": _image_url(THUMB_URL, poster),
        "backdrop": _image_url(BACKDROP_URL, backdrop),
        "language": movie.get("original_language") or "",
        "rating": movie.get("vote_average") or 0.0,
        "votes": movie.get("vote_count") or 0,
        "genre_ids": genre_ids,
        "runtime": runtime,
    }


class TMDBClient:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.environ.get("TMDB_API_KEY")
        if not self.api_key:
            raise TMDBError("No TMDB API key found. Set TMDB_API_KEY first.")

    def _get(self, path, **params):
        """Call TMDB. Slow or flaky connections are retried a few times."""
        params["api_key"] = self.api_key
        attempts = 3
        for attempt in range(attempts):
            last_try = attempt == attempts - 1
            try:
                # (seconds to connect, seconds to wait for the answer)
                response = requests.get(f"{BASE_URL}{path}", params=params, timeout=(8, 25))
            except (requests.Timeout, requests.ConnectionError) as exc:
                if last_try:
                    raise TMDBError(
                        "TMDB is not responding. Check your internet, try again in a minute, "
                        "or switch network / DNS (for example 1.1.1.1)."
                    ) from exc
                time.sleep(1.5 * (attempt + 1))
                continue
            except requests.RequestException as exc:
                raise TMDBError(f"Could not reach TMDB: {exc}") from exc

            if response.status_code in (429, 500, 502, 503, 504) and not last_try:
                time.sleep(1.5 * (attempt + 1))
                continue
            if response.status_code == 401:
                raise TMDBError("TMDB rejected the API key. Check that it is correct.")
            if not response.ok:
                raise TMDBError(f"TMDB error {response.status_code}")
            return response.json()

    def genres(self):
        """Return {genre_name: genre_id}."""
        data = self._get("/genre/movie/list", language="en-US")
        return {g["name"]: g["id"] for g in data["genres"]}

    def search(self, query, page=1):
        """Search all movies worldwide by title."""
        data = self._get("/search/movie", query=query, page=page, include_adult="false")
        return [normalize(m) for m in data.get("results", [])]

    def new_releases(self, language=None, genre_id=None, days=120, min_votes=5, page=1):
        """Recent releases (up to today), most popular first."""
        today = date.today()
        params = {
            "sort_by": "popularity.desc",
            "primary_release_date.gte": (today - timedelta(days=days)).isoformat(),
            "primary_release_date.lte": today.isoformat(),
            "vote_count.gte": min_votes,
            "include_adult": "false",
            "page": page,
        }
        if language:
            params["with_original_language"] = language
        if genre_id:
            params["with_genres"] = genre_id
        data = self._get("/discover/movie", **params)
        return [normalize(m) for m in data.get("results", [])]

    def details(self, movie_id):
        """Full details for one movie (poster, overview, language, genres)."""
        mid = _normalize_movie_id(movie_id)
        if mid is None:
            raise TMDBError(f"Invalid TMDB movie ID: {movie_id!r}")
        if mid not in _DETAILS_CACHE:
            _DETAILS_CACHE[mid] = normalize(self._get(f"/movie/{mid}"))
        return _DETAILS_CACHE[mid]

    def details_many(self, movie_ids, workers=8):
        """Fetch several movies at once. Movies that fail are skipped."""
        unique_ids = []
        seen = set()
        for raw_id in movie_ids:
            mid = _normalize_movie_id(raw_id)
            if mid is not None and mid not in seen:
                seen.add(mid)
                unique_ids.append(mid)
        if not unique_ids:
            return {}

        def fetch(movie_id):
            try:
                return movie_id, self.details(movie_id)
            except TMDBError:
                return movie_id, None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return {i: d for i, d in pool.map(fetch, unique_ids) if d}

    def trailer_candidates(self, movie_id):
        """Return ranked YouTube trailer dicts ({'url', 'official'}), official first."""
        mid = _normalize_movie_id(movie_id)
        if mid is None:
            return []
        if mid in _TRAILER_CACHE:
            return [{"url": url, "official": official} for url, official in _TRAILER_CACHE[mid]]
        try:
            data = self._get(f"/movie/{mid}/videos")
        except (TMDBError, ValueError):
            return []
        if not isinstance(data, dict):
            return []
        results = data.get("results")
        if not isinstance(results, list):
            return []
        candidates = _select_trailer_candidates(results)
        _TRAILER_CACHE[mid] = tuple((c["url"], c["official"]) for c in candidates)
        return candidates

    def trailer_urls(self, movie_id):
        """Return ranked YouTube trailer URLs for a movie (official first)."""
        return [c["url"] for c in self.trailer_candidates(movie_id)]

    def trailer_url(self, movie_id):
        """Return the primary YouTube trailer URL for a movie, or None if unavailable."""
        urls = self.trailer_urls(movie_id)
        return urls[0] if urls else None

    def trailer_candidates_many(self, movie_ids, workers=8):
        """Fetch ranked YouTube trailer candidates for several movies at once."""
        unique_ids = []
        seen = set()
        for raw_id in movie_ids:
            mid = _normalize_movie_id(raw_id)
            if mid is not None and mid not in seen:
                seen.add(mid)
                unique_ids.append(mid)
        if not unique_ids:
            return {}

        def fetch(movie_id):
            return movie_id, self.trailer_candidates(movie_id)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return {mid: cands for mid, cands in pool.map(fetch, unique_ids) if cands}

    def trailer_urls_many(self, movie_ids, workers=8):
        """Fetch ranked YouTube trailer URLs for several movies at once."""
        return {
            mid: [c["url"] for c in cands]
            for mid, cands in self.trailer_candidates_many(movie_ids, workers=workers).items()
        }

    def trailers_many(self, movie_ids, workers=8):
        """Fetch primary YouTube trailer URL for several movies at once."""
        return {
            mid: urls[0]
            for mid, urls in self.trailer_urls_many(movie_ids, workers=workers).items()
        }

    def recommendations(self, movie_id, pages=2):
        """Movies that TMDB users who liked this movie also liked."""
        results = []
        for page in range(1, pages + 1):
            data = self._get(f"/movie/{movie_id}/recommendations", page=page)
            results.extend(normalize(m) for m in data.get("results", []))
            if page >= data.get("total_pages", 1):
                break
        return results


def get_trailer_urls(movie_id, api_key=None):
    """Fetch ranked YouTube trailer URLs for a movie, returning [] if unavailable."""
    try:
        client = TMDBClient(api_key)
    except TMDBError:
        return []
    return client.trailer_urls(movie_id)


def get_trailer_url(movie_id, api_key=None):
    """Fetch a movie's primary YouTube trailer URL, returning None if unavailable."""
    urls = get_trailer_urls(movie_id, api_key=api_key)
    return urls[0] if urls else None


def aggregate_recommendations(my_ratings, fetch_recs, n=10, language=None, min_votes=10):
    """Combine recommendations from every movie the user liked.

    my_ratings: {tmdb_movie_id: rating from 0.5 to 5}
    fetch_recs: function(movie_id) -> list of normalized movies
    Movies the user rated 3.5 or higher vote for their recommendations, and a
    higher rating means a stronger vote. A movie recommended by several liked
    movies rises to the top. Movies already rated are never suggested.
    """
    scores, info = {}, {}
    for movie_id, rating in my_ratings.items():
        if rating < 3.5:
            continue
        weight = rating - 3.0
        recs = fetch_recs(movie_id)
        for rank, movie in enumerate(recs):
            if movie["id"] in my_ratings or movie["votes"] < min_votes:
                continue
            if language and movie["language"] != language:
                continue
            position = 1.0 - 0.5 * rank / max(len(recs), 1)  # earlier = better
            scores[movie["id"]] = scores.get(movie["id"], 0.0) + weight * position
            info[movie["id"]] = movie
    ranked = sorted(scores, key=scores.get, reverse=True)[:n]
    return [(info[i], scores[i]) for i in ranked]