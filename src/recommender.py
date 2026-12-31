"""Movie recommendation models.

Three approaches, from simple to strong:
    1. popular_movies()       - weighted-rating baseline (Issue #2)
    2. ContentRecommender     - "movies like this one", based on genres
    3. MFRecommender          - collaborative filtering (matrix factorization, ALS)

Run `python src/recommender.py` to compare the models on MovieLens.
"""

import re
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data_loader import load_data

RANDOM_STATE = 42
_YEAR_SUFFIX_RE = re.compile(r"\s*\(\d{4}\)\s*$")
_TRAILING_ARTICLE_RE = re.compile(r"^(.+),\s*(the|a|an)(?=\s*\(|\s*$)", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _strip_accents(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def _normalize_text(text):
    """Lowercase, strip accents, and collapse punctuation/whitespace to single spaces."""
    cleaned = _strip_accents(str(text)).lower()
    return _NON_ALNUM_RE.sub(" ", cleaned).strip()


def _title_variants(title):
    """Return (raw_norm, reordered_norm, compact_norm) for MovieLens title matching."""
    raw = str(title or "").strip()
    no_year = _YEAR_SUFFIX_RE.sub("", raw).strip()
    reordered = _TRAILING_ARTICLE_RE.sub(r"\2 \1", no_year)
    raw_norm = _normalize_text(no_year)
    reordered_norm = _normalize_text(reordered)
    # Compact form lets "spiderman" match "Spider-Man"
    compact_norm = raw_norm.replace(" ", "")
    reordered_compact = reordered_norm.replace(" ", "")
    full_norm = _normalize_text(raw)
    return raw_norm, reordered_norm, compact_norm, reordered_compact, full_norm


def _match_rank(query_norm, query_compact, query_tokens, title):
    """Return sort rank tuple if `title` matches the query, else None."""
    raw_norm, reordered_norm, compact_norm, reordered_compact, full_norm = _title_variants(title)
    if query_norm in (raw_norm, reordered_norm):
        tier = 0
    elif raw_norm.startswith(query_norm) or reordered_norm.startswith(query_norm):
        tier = 1
    elif query_norm in raw_norm or query_norm in reordered_norm or query_norm in full_norm:
        tier = 2
    elif len(query_compact) >= 3 and (
        query_compact in compact_norm or query_compact in reordered_compact
    ):
        tier = 3
    elif query_tokens and all(tok in full_norm.split() or tok in full_norm for tok in query_tokens):
        tier = 4
    else:
        return None
    return (tier, len(reordered_norm))


def search_movies(movies, query, limit=None):
    """Case- and punctuation-insensitive partial search over the full MovieLens catalog.

    Handles trailing MovieLens articles (e.g. "Matrix, The (1999)" matches "The Matrix"),
    accents, hyphens, and partial/multi-word queries. Results are deduplicated by movieId
    and ordered by match relevance.
    """
    if movies is None or movies.empty or not isinstance(query, str):
        return movies.iloc[0:0].copy() if movies is not None else movies
    query_norm = _normalize_text(query)
    if not query_norm:
        return movies.iloc[0:0].copy()
    query_compact = query_norm.replace(" ", "")
    query_tokens = query_norm.split()

    scored = []
    seen_ids = set()
    for pos, row in enumerate(movies.itertuples(index=False)):
        mid = int(row.movieId)
        if mid in seen_ids:
            continue
        rank = _match_rank(query_norm, query_compact, query_tokens, row.title)
        if rank is None:
            continue
        seen_ids.add(mid)
        year_val = getattr(row, "year", None)
        try:
            year_num = int(year_val)
            year_sort = -year_num
        except (TypeError, ValueError):
            year_sort = 0
        scored.append((rank[0], rank[1], year_sort, mid, pos))

    scored.sort()
    indices = [item[4] for item in (scored[:limit] if limit is not None else scored)]
    return movies.iloc[indices].reset_index(drop=True)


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

    def find_title(self, query):
        """Return the best matching MovieLens title (case/punctuation-insensitive), or None."""
        if not isinstance(query, str):
            return None
        query_norm = _normalize_text(query)
        if not query_norm:
            return None
        query_compact = query_norm.replace(" ", "")
        query_tokens = query_norm.split()
        best = None
        for title in self.title_to_idx:
            rank = _match_rank(query_norm, query_compact, query_tokens, title)
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, title)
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
