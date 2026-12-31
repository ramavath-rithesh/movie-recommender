"""Movie recommendation models.

Three approaches, from simple to strong:
    1. popular_movies()       - weighted-rating baseline (Issue #2)
    2. ContentRecommender     - "movies like this one", based on genres
    3. MFRecommender          - collaborative filtering (matrix factorization, ALS)

Run `python src/recommender.py` to compare the models on MovieLens.
"""

import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data_loader import load_data

RANDOM_STATE = 42
FUZZY_MATCH_THRESHOLD = 75
_YEAR_SUFFIX_RE = re.compile(r"\s*\((19\d{2}|20\d{2})\)\s*$")
_QUERY_YEAR_RE = re.compile(r"^(.*?)\s*\(?(19\d{2}|20(?:[0-2]\d|30))\)?\s*$")
_TRAILING_ARTICLE_RE = re.compile(r"^(.+),\s*(the|a|an)(?=\s*\(|\s*$)", re.IGNORECASE)
_PAREN_TEXT_RE = re.compile(r"\s*\([^)]*\)\s*")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_STOP_WORDS = frozenset(
    {"the", "a", "an", "of", "in", "on", "to", "at", "by", "is", "it", "and", "or", "for", "de", "la", "le"}
)


def _strip_accents(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def _normalize_text(text):
    """Lowercase, strip accents, and collapse punctuation/whitespace to single spaces."""
    cleaned = _strip_accents(str(text)).lower()
    return _NON_ALNUM_RE.sub(" ", cleaned).strip()


def _title_variants_meta(title):
    """Return precomputed normalized variants (raw, reordered, base without parentheticals)."""
    no_year = _YEAR_SUFFIX_RE.sub("", str(title or "")).strip()
    reordered = _TRAILING_ARTICLE_RE.sub(r"\2 \1", no_year)
    base = _PAREN_TEXT_RE.sub(" ", reordered).strip()
    seen = set()
    meta = []
    for candidate in (reordered, no_year, base):
        norm = _normalize_text(candidate)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        tokens = norm.split()
        content_tokens = [tok for tok in tokens if tok not in _STOP_WORDS]
        pairs = [
            tokens[i] + tokens[i + 1]
            for i in range(len(tokens) - 1)
            if tokens[i] not in _STOP_WORDS
            and tokens[i + 1] not in _STOP_WORDS
            and len(tokens[i]) >= 2
            and len(tokens[i + 1]) >= 2
        ]
        meta.append((norm, norm.replace(" ", ""), tokens, content_tokens, pairs))
    return tuple(meta)


def _fast_similarity(a, b, threshold):
    """Return SequenceMatcher percentage (0-100) using cheap upper-bound pruning."""
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    if 200.0 * min(la, lb) / (la + lb) < threshold:
        return 0.0
    matcher = SequenceMatcher(None, a, b)
    if matcher.real_quick_ratio() * 100.0 < threshold:
        return 0.0
    if matcher.quick_ratio() * 100.0 < threshold:
        return 0.0
    return matcher.ratio() * 100.0


_MATCH_TIER_LABELS = {
    0: "Exact",
    1: "Exact (diff year)",
    2: "Strong",
    3: "Partial",
    4: "Fuzzy",
}


def _whole_token_subsequence(needle, haystack):
    """Return True if token list `needle` appears contiguously inside `haystack`."""
    n, h = len(needle), len(haystack)
    if n == 0 or n > h:
        return False
    for i in range(h - n + 1):
        if haystack[i : i + n] == needle:
            return True
    return False


def _score_match(query_norm, query_compact, query_tokens, query_content, query_content_str, variants_meta, threshold):
    """Score a normalized movie title using a strict 5-tier ranking hierarchy.

    Returns (tier, score, full_score) where lower tier is better:
      0 = Exact normalized title match (caller promotes year-matching exact hits above year-mismatched exact hits)
      2 = Strong title match (content-token exact match or title prefix match)
      3 = Partial title match (whole-token phrase match inside a longer title)
      4 = Fuzzy match (typo / approximate match)
    """
    best_tier = 5
    best_score = 0.0
    best_full = 0.0
    q_len = len(query_tokens)
    q_content_len = len(query_content)
    has_stopword = any(tok in _STOP_WORDS for tok in query_tokens)

    def _consider(tier, score):
        nonlocal best_tier, best_score
        if score < threshold:
            return
        if tier < best_tier or (tier == best_tier and score > best_score):
            best_tier = tier
            best_score = score

    for norm, compact, tokens, content_tokens, pairs in variants_meta:
        full_r = 100.0 if (query_norm == norm or query_compact == compact) else _fast_similarity(query_norm, norm, 0.0)
        if full_r > best_full:
            best_full = full_r

        # Tier 0: Exact normalized title match
        if query_norm == norm or query_compact == compact:
            return 0, 100.0, 100.0

        # Tier 2: Strong title match — exact match ignoring stop words (e.g. "Avengers" -> "The Avengers")
        if q_content_len and query_content == content_tokens:
            _consider(2, 97.0)
            continue

        # Tier 2: Strong title match — prefix match on whole tokens (e.g. "The Matrix" -> "The Matrix Reloaded")
        if norm.startswith(query_norm + " ") or (
            q_content_len and len(content_tokens) > q_content_len and content_tokens[:q_content_len] == query_content
        ):
            coverage = min(1.0, len(query_norm) / max(len(norm), 1))
            strong_score = round(90.0 + 6.9 * coverage, 1)
            _consider(2, max(strong_score, full_r if full_r < 97.0 else 96.9))
            continue

        # Tier 3: Partial title match — whole-token phrase inside a longer title
        # (never promoted to an exact 100% match)
        if _whole_token_subsequence(query_tokens, tokens) or (
            q_content_len and _whole_token_subsequence(query_content, content_tokens)
        ):
            coverage = min(1.0, len(query_norm) / max(len(norm), 1))
            partial_score = round(75.0 + 14.0 * coverage, 1)
            _consider(3, max(partial_score, threshold if threshold <= 89.0 else 0.0))
            continue

        # Tier 4: Fuzzy matches (never scored as an exact 100% match)
        if full_r >= threshold:
            _consider(4, min(94.9, full_r))

        compact_r = _fast_similarity(query_compact, compact, threshold)
        if compact_r >= threshold:
            _consider(4, min(94.9, compact_r))

        # Content-token sliding window: lets "Avengrs" hit "The Avengers" / "Batmn" hit "Batman Begins"
        if q_content_len:
            if q_content_len <= len(content_tokens):
                for i in range(len(content_tokens) - q_content_len + 1):
                    win = " ".join(content_tokens[i : i + q_content_len])
                    rw = _fast_similarity(query_content_str, win, threshold)
                    if rw >= threshold:
                        _consider(4, min(94.9, rw))
            # Merged multi-char non-stopword pairs let "Spidermn" hit "Spider-Man"
            # without letting French contractions like "d'une" match "dune".
            if q_content_len == 1 and len(query_content[0]) >= 4:
                q_tok = query_content[0]
                for pair in pairs:
                    rp = _fast_similarity(q_tok, pair, threshold)
                    if rp >= threshold:
                        _consider(4, min(94.9, rp))

        # Full article+content window (e.g. "The Matrx" in "The Matrix Reloaded")
        if q_len > 1 and q_len <= len(tokens):
            for i in range(len(tokens) - q_len + 1):
                win_toks = tokens[i : i + q_len]
                if q_content_len and has_stopword:
                    win_content = " ".join(t for t in win_toks if t not in _STOP_WORDS)
                    if _fast_similarity(query_content_str, win_content, threshold) < threshold:
                        continue
                rw = _fast_similarity(query_norm, " ".join(win_toks), threshold)
                if rw >= threshold:
                    _consider(4, min(94.9, rw))

    if best_tier == 5:
        return 5, 0.0, best_full
    return best_tier, best_score, best_full


def _fuzzy_score(query_norm, query_compact, query_tokens, query_content, query_content_str, variants_meta, threshold):
    """Backward-compatible wrapper returning (best_similarity, full_title_similarity)."""
    _, score, full_score = _score_match(
        query_norm, query_compact, query_tokens, query_content, query_content_str, variants_meta, threshold
    )
    return score, full_score


def build_search_index(movies):
    """Precompute deduplicated normalized title metadata for fast fuzzy search."""
    if movies is None or movies.empty:
        return []
    index = []
    seen_ids = set()
    for pos, row in enumerate(movies.itertuples(index=False)):
        mid = int(row.movieId)
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        year_val = getattr(row, "year", None)
        try:
            year_sort = -int(year_val)
        except (TypeError, ValueError):
            year_sort = 0
        meta = _title_variants_meta(row.title)
        if meta:
            index.append((pos, mid, year_sort, meta))
    return index


def _split_query_year(query):
    """Extract an optional 4-digit year suffix from a search query (e.g. 'Matrix (1999)')."""
    stripped = str(query or "").strip()
    match = _QUERY_YEAR_RE.match(stripped)
    if match and match.group(1).strip():
        return match.group(1).strip(), int(match.group(2))
    return stripped, None


split_query_year = _split_query_year


def _classify_rank(tier, movie_year, query_year):
    """Return (rank_tier, match_label, year_status) distinguishing year match vs mismatch."""
    if query_year is None:
        return tier, _MATCH_TIER_LABELS.get(tier, "Fuzzy"), "none"
    if movie_year is None:
        year_status = "unknown"
        year_mismatch = 1
    elif int(movie_year) == int(query_year):
        year_status = "match"
        year_mismatch = 0
    else:
        year_status = "mismatch"
        year_mismatch = 1
    if tier == 0:
        if year_mismatch == 0:
            return 0, "Exact (year match)", "match"
        return 1, "Exact (diff year)" if year_status == "mismatch" else "Exact (year N/A)", year_status
    return tier, _MATCH_TIER_LABELS.get(tier, "Fuzzy"), year_status


def search_movies(movies, query, threshold=FUZZY_MATCH_THRESHOLD, limit=None, search_index=None):
    """Search the full MovieLens catalog with a 5-tier ranking hierarchy.

    Ranking order:
      1. Exact normalized title match with matching year (when query includes a year)
      2. Exact normalized title match (marked diff year when query year differs)
      3. Strong title match (content-exact or prefix match)
      4. Partial title match (whole-token phrase inside a longer title)
      5. Fuzzy matches (typos / approximate matches >= threshold)

    Returns a DataFrame with `similarity` (0.0-100.0), `match_type`, and `year_status` columns.
    """
    if movies is None or movies.empty or not isinstance(query, str):
        empty = movies.iloc[0:0].copy() if movies is not None else movies
        if empty is not None:
            empty["similarity"] = []
            empty["match_type"] = []
            empty["year_status"] = []
        return empty
    clean_query, query_year = _split_query_year(query)
    query_norm = _normalize_text(clean_query)
    if not query_norm:
        empty = movies.iloc[0:0].copy()
        empty["similarity"] = []
        empty["match_type"] = []
        empty["year_status"] = []
        return empty

    query_compact = query_norm.replace(" ", "")
    query_tokens = query_norm.split()
    query_content = [tok for tok in query_tokens if tok not in _STOP_WORDS]
    query_content_str = " ".join(query_content)
    index = search_index if search_index is not None else build_search_index(movies)
    min_score = float(threshold)

    scored = []
    for pos, mid, year_sort, meta in index:
        tier, score, full_score = _score_match(
            query_norm, query_compact, query_tokens, query_content, query_content_str, meta, min_score
        )
        if tier < 5 and score >= min_score:
            movie_year = -year_sort if year_sort < 0 else None
            rank_tier, match_label, year_status = _classify_rank(tier, movie_year, query_year)
            year_mismatch = 0 if (query_year is None or year_status == "match") else 1
            scored.append(
                (
                    rank_tier,
                    -round(score, 1),
                    year_mismatch,
                    -round(full_score, 1),
                    len(meta[0][0]),
                    year_sort,
                    mid,
                    pos,
                    round(score, 1),
                    match_label,
                    year_status,
                )
            )

    scored.sort()
    selected = scored[:limit] if limit is not None else scored
    result = movies.iloc[[item[7] for item in selected]].copy().reset_index(drop=True)
    result["similarity"] = [item[8] for item in selected]
    result["match_type"] = [item[9] for item in selected]
    result["year_status"] = [item[10] for item in selected]
    return result


def classify_tmdb_match(movie, query):
    """Return (rank_tier, match_label, year_status) for a TMDB movie dict against `query`."""
    if not movie or not isinstance(query, str):
        return 5, "TMDB", "none"
    clean_query, query_year = _split_query_year(query)
    query_norm = _normalize_text(clean_query)
    if not query_norm:
        return 5, "TMDB", "none"
    query_compact = query_norm.replace(" ", "")
    query_tokens = query_norm.split()
    query_content = [tok for tok in query_tokens if tok not in _STOP_WORDS]
    query_content_str = " ".join(query_content)
    year_raw = movie.get("year")
    try:
        movie_year = int(year_raw)
    except (TypeError, ValueError):
        movie_year = None
    meta = _title_variants_meta(str(movie.get("title") or ""))
    if not meta:
        _, _, year_status = _classify_rank(5, movie_year, query_year)
        return 5, "TMDB", year_status
    tier, _, _ = _score_match(
        query_norm, query_compact, query_tokens, query_content, query_content_str, meta, 60.0
    )
    if tier == 5:
        _, _, year_status = _classify_rank(5, movie_year, query_year)
        return 5, "TMDB", year_status
    return _classify_rank(tier, movie_year, query_year)


def rank_tmdb_results(movies, query):
    """Rank TMDB search results using the same 5-tier title hierarchy + popularity/recency.

    Preserves all TMDB candidates (e.g. localized/alternate titles that TMDB itself matched),
    placing exact/year-matched titles first and sorting ties by popularity, votes, and recency.
    """
    if not movies or not isinstance(query, str):
        return list(movies or [])
    clean_query, query_year = _split_query_year(query)
    query_norm = _normalize_text(clean_query)
    if not query_norm:
        return list(movies)

    query_compact = query_norm.replace(" ", "")
    query_tokens = query_norm.split()
    query_content = [tok for tok in query_tokens if tok not in _STOP_WORDS]
    query_content_str = " ".join(query_content)

    ranked = []
    for idx, movie in enumerate(movies):
        title = str(movie.get("title") or "")
        year_raw = movie.get("year")
        try:
            year_int = int(year_raw)
        except (TypeError, ValueError):
            year_int = 0
        year_mismatch = 0 if (query_year is None or year_int == query_year) else 1
        meta = _title_variants_meta(title)
        if meta:
            tier, score, full_score = _score_match(
                query_norm, query_compact, query_tokens, query_content, query_content_str, meta, 60.0
            )
            if tier == 0 and query_year is not None and year_mismatch == 1:
                tier = 1
        else:
            tier, score, full_score = 5, 0.0, 0.0
        popularity = float(movie.get("popularity") or 0.0)
        votes = int(movie.get("votes") or 0)
        ranked.append(
            (
                tier,
                -year_int if tier <= 1 and query_year is None else 0,
                -popularity,
                -votes,
                -round(score, 1),
                year_mismatch,
                -round(full_score, 1),
                -year_int,
                idx,
                movie,
            )
        )
    ranked.sort(key=lambda item: item[:-1])
    return [item[-1] for item in ranked]


# ---------------------------------------------------------------------------
# 1. Popularity baseline
# ---------------------------------------------------------------------------
def popular_movies(ratings, movies, n=10, min_ratings=50):
    """Top-n movies by a Bayesian weighted rating.

    A movie with a 5.0 average from 2 votes should not beat one with 4.4 from
    2,000 votes, so averages are pulled toward the global mean:
        score = (v / (v + m)) * R + (m / (v + m)) * C
    v = number of ratings, R = movie mean, C = global mean, m = min_ratings.
    """
    stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
    stats = stats[stats["count"] >= min_ratings]
    c = ratings["rating"].mean()
    v, r = stats["count"], stats["mean"]
    stats["score"] = (v / (v + min_ratings)) * r + (min_ratings / (v + min_ratings)) * c
    top = stats.sort_values("score", ascending=False).head(n).reset_index()
    return top.merge(movies[["movieId", "title", "genres"]], on="movieId")[
        ["movieId", "title", "genres", "mean", "count", "score"]
    ]


# ---------------------------------------------------------------------------
# 2. Content-based
# ---------------------------------------------------------------------------
class ContentRecommender:
    """Recommend movies with similar genres (TF-IDF + cosine similarity)."""

    def __init__(self, movies):
        self.movies = movies.reset_index(drop=True)
        text = self.movies["genres"].apply(lambda g: " ".join(x.replace(" ", "_") for x in g))
        self.matrix = TfidfVectorizer(token_pattern=r"[^ ]+").fit_transform(text)
        self.title_to_idx = {t.lower(): i for i, t in enumerate(self.movies["title"])}

    def find_title(self, query, threshold=FUZZY_MATCH_THRESHOLD):
        """Return the closest matching MovieLens title >= threshold using 5-tier ranking, or None."""
        if not isinstance(query, str):
            return None
        clean_query, query_year = _split_query_year(query)
        query_norm = _normalize_text(clean_query)
        if not query_norm:
            return None
        query_compact = query_norm.replace(" ", "")
        query_tokens = query_norm.split()
        query_content = [tok for tok in query_tokens if tok not in _STOP_WORDS]
        query_content_str = " ".join(query_content)
        min_score = float(threshold)
        best = None
        for title in self.title_to_idx:
            meta = _title_variants_meta(title)
            if not meta:
                continue
            tier, score, full_score = _score_match(
                query_norm, query_compact, query_tokens, query_content, query_content_str, meta, min_score
            )
            if tier < 5 and score >= min_score:
                year_match = _YEAR_SUFFIX_RE.search(title)
                title_year = int(year_match.group(1)) if year_match else 0
                year_mismatch = 0 if (query_year is None or title_year == query_year) else 1
                rank_tier = 1 if (tier == 0 and query_year is not None and year_mismatch == 1) else tier
                key = (rank_tier, -round(score, 1), year_mismatch, -round(full_score, 1), len(meta[0][0]), -title_year)
                if best is None or key < best[0]:
                    best = (key, title)
        return best[1] if best is not None else None

    def similar_to(self, title, n=10):
        idx = self.title_to_idx.get(title.lower())
        if idx is None:
            raise KeyError(f"Movie not found: {title}")
        sims = cosine_similarity(self.matrix[idx], self.matrix).ravel()
        sims[idx] = -1  # exclude the movie itself
        top = np.argsort(sims)[::-1][:n]
        out = self.movies.iloc[top][["movieId", "title", "genres"]].copy()
        out["similarity"] = sims[top]
        return out


# ---------------------------------------------------------------------------
# 3. Collaborative filtering (matrix factorization with ALS)
# ---------------------------------------------------------------------------
class MFRecommender:
    """Biased matrix factorization trained with Alternating Least Squares.

    prediction = global_mean + user_bias + movie_bias + user_factors . movie_factors

    Biases capture "this user rates high" and "this movie is liked by everyone";
    the factors capture taste (for example, who likes sci-fi vs romance).
    Only the ratings that exist are used, so missing ratings are not treated as zeros.
    """

    def __init__(self, n_factors=30, reg=0.1, n_iter=10, bias_reg_user=10, bias_reg_item=25):
        self.k = n_factors
        self.reg = reg
        self.n_iter = n_iter
        self.bias_reg_user = bias_reg_user
        self.bias_reg_item = bias_reg_item

    def fit(self, ratings):
        self.user_ids = np.sort(ratings["userId"].unique())
        self.item_ids = np.sort(ratings["movieId"].unique())
        self.user_idx = {u: i for i, u in enumerate(self.user_ids)}
        self.item_idx = {m: i for i, m in enumerate(self.item_ids)}
        nu, ni = len(self.user_ids), len(self.item_ids)

        u = ratings["userId"].map(self.user_idx).to_numpy()
        i = ratings["movieId"].map(self.item_idx).to_numpy()
        r = ratings["rating"].to_numpy(dtype=float)

        # Step 1: biases (shrunk toward 0 so that rarely rated items do not dominate)
        self.mu = r.mean()
        item_sum = np.bincount(i, weights=r - self.mu, minlength=ni)
        item_cnt = np.bincount(i, minlength=ni)
        self.item_bias = item_sum / (item_cnt + self.bias_reg_item)
        resid = r - self.mu - self.item_bias[i]
        user_sum = np.bincount(u, weights=resid, minlength=nu)
        user_cnt = np.bincount(u, minlength=nu)
        self.user_bias = user_sum / (user_cnt + self.bias_reg_user)
        resid = resid - self.user_bias[u]

        # Step 2: factorize what the biases could not explain
        by_user = csr_matrix((resid, (u, i)), shape=(nu, ni))
        by_item = by_user.T.tocsr()
        rng = np.random.default_rng(RANDOM_STATE)
        self.P = rng.normal(0, 0.1, (nu, self.k))
        self.Q = rng.normal(0, 0.1, (ni, self.k))
        for _ in range(self.n_iter):
            self.P = self._als_step(by_user, self.Q, self.P)
            self.Q = self._als_step(by_item, self.P, self.Q)

        self.seen = csr_matrix((np.ones(len(u)), (u, i)), shape=(nu, ni))
        self.item_count = item_cnt  # how many ratings each movie has
        return self

    def _als_step(self, sparse, fixed, current):
        """Solve for every row of `current`, holding `fixed` constant."""
        out = np.zeros_like(current)
        eye = np.eye(self.k)
        for row in range(sparse.shape[0]):
            start, end = sparse.indptr[row], sparse.indptr[row + 1]
            if start == end:
                continue
            cols = sparse.indices[start:end]
            vals = sparse.data[start:end]
            f = fixed[cols]
            a = f.T @ f + self.reg * len(cols) * eye
            out[row] = np.linalg.solve(a, f.T @ vals)
        return out

    # -- rating prediction (used for RMSE) ---------------------------------
    def predict(self, user_id, movie_id):
        u, i = self.user_idx.get(user_id), self.item_idx.get(movie_id)
        score = self.mu
        if i is not None:
            score += self.item_bias[i]
        if u is not None:
            score += self.user_bias[u]
        if u is not None and i is not None:
            score += self.P[u] @ self.Q[i]
        return float(np.clip(score, 0.5, 5.0))

    # -- top-n for a known user -------------------------------------------
    def recommend(self, user_id, n=10, min_ratings=20):
        if user_id not in self.user_idx:
            raise KeyError(user_id)
        u = self.user_idx[user_id]
        scores = self.item_bias + self.Q @ self.P[u]
        scores[self.seen[u].indices] = -np.inf  # hide movies already rated
        return self._top(scores, n, min_ratings)

    # -- top-n for a brand-new user (used by the web app) ------------------
    def recommend_for_ratings(self, my_ratings, n=10, min_ratings=20):
        """`my_ratings` is {movieId: rating}. Learns this user's taste on the fly."""
        known = {m: r for m, r in my_ratings.items() if m in self.item_idx}
        if not known:
            return []
        idx = np.array([self.item_idx[m] for m in known])
        r = np.array(list(known.values()), dtype=float)
        resid = r - self.mu - self.item_bias[idx]
        bias = resid.sum() / (len(r) + self.bias_reg_user)
        resid = resid - bias
        q = self.Q[idx]
        a = q.T @ q + self.reg * len(r) * np.eye(self.k)
        p = np.linalg.solve(a, q.T @ resid)
        scores = self.item_bias + self.Q @ p
        scores[idx] = -np.inf
        return self._top(scores, n, min_ratings)

    def _top(self, scores, n, min_ratings=20):
        # Ignore movies with very few ratings: their scores are unreliable
        if n <= 0:
            return []
        eligible = np.flatnonzero((self.item_count >= min_ratings) & np.isfinite(scores))
        if len(eligible) == 0:
            return []
        k = min(int(n), len(eligible))
        eligible_scores = scores[eligible]
        if k < len(eligible):
            part = np.argpartition(eligible_scores, -k)[-k:]
        else:
            part = np.arange(len(eligible))
        top = eligible[part[np.argsort(eligible_scores[part])[::-1]]]
        return [(int(self.item_ids[i]), float(scores[i])) for i in top]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def train_test_split(ratings, test_size=0.2):
    test = ratings.sample(frac=test_size, random_state=RANDOM_STATE)
    return ratings.drop(test.index), test


def rmse(model_predict, test):
    preds = [model_predict(u, m) for u, m in zip(test["userId"], test["movieId"])]
    return float(np.sqrt(np.mean((np.array(preds) - test["rating"].to_numpy()) ** 2)))


def precision_at_k(recommend_fn, test, k=10, threshold=4.0, max_users=500):
    """Share of the top-k recommendations that the user later rated >= threshold."""
    liked = test[test["rating"] >= threshold].groupby("userId")["movieId"].apply(set)
    scores = []
    for user_id in list(liked.index)[:max_users]:
        try:
            recs = {m for m, _ in recommend_fn(user_id, k)}
        except KeyError:
            continue
        scores.append(len(recs & liked[user_id]) / k)
    return float(np.mean(scores)) if scores else 0.0


def evaluate(ratings, movies, n_factors=30, reg=0.1, n_iter=10, k=10):
    train, test = train_test_split(ratings)

    # Baselines
    global_mean = train["rating"].mean()
    movie_mean = train.groupby("movieId")["rating"].mean()
    rmse_global = rmse(lambda u, m: global_mean, test)
    rmse_movie = rmse(lambda u, m: movie_mean.get(m, global_mean), test)

    # Matrix factorization
    model = MFRecommender(
        n_factors=n_factors,
        reg=reg,
        n_iter=n_iter
    ).fit(train)
    rmse_mf = rmse(model.predict, test)
    p_mf = precision_at_k(lambda u, n: model.recommend(u, n), test, k)

    # Popularity recommends the same list to everyone
    pop = popular_movies(train, movies, n=k, min_ratings=20)
    pop_ids = list(pop["movieId"])
    seen = train.groupby("userId")["movieId"].apply(set)

    def pop_recs(user_id, n):
        unseen = [m for m in pop_ids if m not in seen.get(user_id, set())]
        return [(m, 0.0) for m in unseen[:n]]

    p_pop = precision_at_k(pop_recs, test, k)

    print(f"{'Model':<24}{'RMSE':>8}{f'P@{k}':>10}")
    print(f"{'Global mean':<24}{rmse_global:>8.3f}{'-':>10}")
    print(f"{'Movie mean':<24}{rmse_movie:>8.3f}{'-':>10}")
    print(f"{'Popularity':<24}{'-':>8}{p_pop:>10.3f}")
    print(f"{f'MF/ALS ({n_factors} factors)':<24}{rmse_mf:>8.3f}{p_mf:>10.3f}")
    return model


if __name__ == "__main__":
    ratings, movies = load_data()
    print("Top 10 popular movies:")
    print(popular_movies(ratings, movies)[["title", "mean", "count"]].to_string(index=False))

    content = ContentRecommender(movies)
    title = content.find_title("toy story")
    if title:
        print(f"\nMovies similar to '{title}':")
        print(content.similar_to(title)[["title", "genres"]].to_string(index=False))

    print("\nModel comparison (80/20 split):")
    evaluate(ratings, movies)
