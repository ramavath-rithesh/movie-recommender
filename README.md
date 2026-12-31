# 🎬 CineVault — Movie Recommendation System

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![TMDB API](https://img.shields.io/badge/TMDB-API%20v3-01B4E4?logo=themoviedatabase&logoColor=white)
![Unit Tests](https://img.shields.io/badge/Tests-24%20Passing-22C55E)

![CineVault Banner](thumbnail.png)

**CineVault** is a cinematic movie discovery and recommendation web application built with **Python**, **Streamlit**, **MovieLens**, and the **TMDB API**. Discover trending global releases, rate movies to generate personalized recommendations, search ~9,700 MovieLens titles with typo-tolerant fuzzy matching, explore movie details and backdrops, and jump directly into YouTube trailers with intelligent fallback links.

- **Live Application:** https://movie-recommender-ffhurarraem3tbhowhawid.streamlit.app/
- **GitHub Repository:** https://github.com/ramavath-rithesh/movie-recommender
- **Open Issues:** https://github.com/ramavath-rithesh/movie-recommender/issues

---

## ✨ Premium UI Showcase

CineVault uses a custom **Holographic AI / glassmorphic dark UI** built directly on top of Streamlit:

- **Midnight Navy Atmosphere:** Layered radial ambient lighting (`#050811` → `#080E1E` → `#060A16`) accented with Electric Cyan (`#22D3EE`), Holographic Blue (`#3B82F6`), and Neon Violet (`#8B5CF6`).
- **Floating Glassmorphic Sidebar Navigation:** Custom `318px` desktop floating panel with blurred translucent surfaces, cyan/violet lighting, **CINEVAULT** brand identity, oversized `62px` Material-icon navigation buttons, glowing active indicator bar, and live TMDB / rating status panel.
- **Typography:** Paired **Space Grotesk** (branding, navigation, headings, buttons) with **Inter** (descriptions and metadata).
- **Cinematic Hero & Carousels:** Full-width TMDB `w1280` backdrop hero with layered dark scrims, runtime/rating/genre pills, quick action CTAs, and horizontal scroll-snap movie poster carousels on the Discover page.
- **Holographic Movie Cards & Details Panel:** Consistent `2:3` poster cards with hover overview scrims, subtle scaling, glass badges, fallback placeholders for missing artwork, and a two-column movie details spotlight panel.
- **Responsive & Accessible:** Adapts cleanly across desktop, laptop, tablet (`<= 1024px`), and mobile (`<= 640px`), and respects `@media (prefers-reduced-motion: reduce)`.

### Screenshots

> Screenshots for the redesigned pages can be added inside a `docs/screenshots/` folder and linked below.

| View | Placeholder |
|------|-------------|
| Discover (Hero & Carousels) | `<!-- Add screenshot: docs/screenshots/discover.png -->` |
| Worldwide Picks | `<!-- Add screenshot: docs/screenshots/worldwide-picks.png -->` |
| Latest Releases | `<!-- Add screenshot: docs/screenshots/latest-releases.png -->` |
| MovieLens Studio (Fuzzy Search & Posters) | `<!-- Add screenshot: docs/screenshots/movielens-studio.png -->` |

---

## 🚀 Features

| Feature | Description |
|---------|-------------|
| **Discover Dashboard** | Featured TMDB hero banner (with backdrop, rating, year, runtime, genres, overview, trailer CTA, and `Explore Movie` details toggle), horizontal `Latest Releases` carousel, and `Popular Movies` MovieLens classics carousel. |
| **Worldwide Picks** | Search any movie worldwide via TMDB, rate films you have watched (`0.5–5`), filter by original language, and generate weighted aggregated recommendations. |
| **Latest Releases** | Browse recent TMDB releases from the last `30–365` days, filtered by original language and genre. |
| **MovieLens Studio** | Explore ~9,700 MovieLens movies across three tabs: **Recommended For You** (ALS matrix factorization), **Similar Movies** (TF-IDF genre similarity), and **Popular Movies** (Bayesian weighted rating). |
| **75% Fuzzy Title Search** | Typo-tolerant, case-, accent-, spacing-, and punctuation-insensitive search across the full MovieLens catalog (default `FUZZY_MATCH_THRESHOLD = 75`), handling trailing articles like `Matrix, The (1999)` and showing `% match` badges. |
| **Posters, Backdrops & Details** | TMDB `w342` posters, `w92` thumbnails, `w1280` backdrops, and optional `runtime` metadata mapped via `links.csv` for MovieLens movies, with URL validation and styled fallback placeholders when artwork or a TMDB key is unavailable. |
| **YouTube Trailers & Fallbacks** | Fetches `/movie/{movie_id}/videos`, filters to valid YouTube `Trailer` entries, prioritizes official trailers, promotes official duplicates, deduplicates keys, displays up to 3 alternative candidates, shows a region-restriction notice, and provides a **Find another trailer on YouTube** search fallback. |
| **Caching & Resilience** | Uses `@st.cache_data` (search, genres, releases, recommendations, trailers, details), `@st.cache_resource` (dataset models, metadata, precomputed fuzzy search index), HTTP retries with timeouts, and clean no-API-key fallback states. |
| **Security & Escaping** | Escapes external text before HTML rendering, validates TMDB image paths (`_image_url` / `_safe_image_url`), and validates YouTube watch/search URLs using `urllib.parse` hostname and query checks. |

---

## 🛠️ Technology Stack

| Layer | Technologies |
|-------|-------------|
| **Language** | Python 3.10+ |
| **Web UI** | [Streamlit](https://streamlit.io/) (`requirements.txt`), custom CSS/HTML, Material icons, Google Fonts (`Space Grotesk`, `Inter`) |
| **Data & ML** | `pandas`, `numpy`, `scipy`, `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`) |
| **API Client** | `requests` (with retries, timeouts, and `ThreadPoolExecutor` batching) |
| **Standard Library** | `difflib.SequenceMatcher`, `unicodedata`, `urllib.parse`, `html`, `unittest` |
| **External Data** | [MovieLens Latest Small](https://grouplens.org/datasets/movielens/) (GroupLens), [TMDB API v3](https://www.themoviedb.org/documentation/api) |

---

## 🏗️ Project Architecture

```text
movie-recommender/
├── .github/
│   └── workflows/
│       └── als-benchmark.yml   # GitHub Actions workflow for ALS hyperparameter benchmarks
├── .streamlit/
│   └── config.toml             # Streamlit Holographic AI dark theme & minimal toolbar config
├── data/                       # MovieLens dataset (auto-downloaded at runtime, gitignored)
├── src/
│   ├── data_loader.py          # Downloads, cleans, and loads MovieLens ratings, movies & links.csv
│   ├── recommender.py          # Popularity, TF-IDF content-based, ALS MF models, evaluation & fuzzy search
│   └── tmdb_client.py          # TMDB v3 client, retries, caching, image/YouTube validation & trailer ranking
├── tests/
│   └── test_trailers.py        # 24 unit tests covering trailers, validation, cards, fuzzy search & ML models
├── app.py                      # Main Streamlit application & CineVault Holographic AI UI
├── BENCHMARK_RESULTS.md        # Recorded ALS hyperparameter benchmark results
├── requirements.txt            # Python package dependencies
├── thumbnail.png               # Project banner image
└── README.md                   # Project documentation
```

---

## 💻 Installation and Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/ramavath-rithesh/movie-recommender.git
cd movie-recommender

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure your TMDB API key (see section below)
export TMDB_API_KEY="your_tmdb_api_key_here"

# 5. Launch the application
streamlit run app.py
```

The MovieLens `ml-latest-small` dataset downloads automatically into `data/ml-latest-small/` on first launch.

---

## 🔑 TMDB API Configuration

The **MovieLens Studio** algorithms work without a TMDB API key. A free key unlocks **Discover** live releases/backdrops, **Worldwide Picks**, **Latest Releases**, movie posters, runtime metadata, and YouTube trailer links.

1. Create a free account at [themoviedb.org](https://www.themoviedb.org/).
2. Request a developer API key under **Settings → API**.
3. Provide the key using **either** option:

   - **Environment variable:**
     ```bash
     export TMDB_API_KEY="your_tmdb_api_key_here"
     ```
   - **Streamlit secrets file** (`.streamlit/secrets.toml`):
     ```toml
     TMDB_API_KEY = "your_tmdb_api_key_here"
     ```

> **Security:** Never hardcode API keys or commit secrets. Both `.env` and `.streamlit/secrets.toml` are already listed in `.gitignore`.

---

## 🧭 How to Use

Use the floating left sidebar to move between the four sections:

| Section | What You Can Do | TMDB Key Required |
|---------|-----------------|-------------------|
| **Discover** | View the featured hero release, toggle full movie details, click `Watch Trailer` / `Get Recommendations`, and scroll horizontal carousels for `Latest Releases` and `Popular Movies`. | Optional (MovieLens classics work without it) |
| **Worldwide Picks** | Search TMDB movies from any country, rate at least 2 movies `3.5+`, choose a recommendation language and count, and click `Generate Recommendations`. | Yes |
| **Latest Releases** | Filter recent releases by language, genre, and release window (`30–365` days), then inspect any movie in the details selector below the grid. | Yes |
| **MovieLens Studio** | Search the full ~9,700-movie catalog with 75% fuzzy matching and TMDB posters, rate at least 3 movies for **Recommended For You**, search **Similar Movies**, or adjust rating thresholds in **Popular Movies**. | Optional (posters/trailers require it) |

---

## 🧠 Recommendation System

All recommendation algorithms live in [`src/recommender.py`](src/recommender.py) (plus TMDB aggregation in [`src/tmdb_client.py`](src/tmdb_client.py)):

1. **Popularity Baseline (`popular_movies`)** — Ranks movies using a Bayesian weighted rating to balance average score and rating count:
   `score = (v / (v + m)) * R + (m / (v + m)) * C`
2. **Content-Based Filtering (`ContentRecommender`)** — Encodes movie genres with `TfidfVectorizer` and computes cosine similarity to find genre-similar films.
3. **Collaborative Filtering (`MFRecommender`)** — Biased matrix factorization trained with **Alternating Least Squares (ALS)** (`n_factors=30`, `reg=0.1`, `n_iter=10`, user/item bias regularization `10` / `25`). Supports on-the-fly personalized recommendations via `recommend_for_ratings()`.
4. **TMDB Recommendation Aggregation (`aggregate_recommendations`)** — For **Worldwide Picks**, movies rated `3.5` or higher vote for TMDB's `/movie/{id}/recommendations` weighted by `(rating - 3.0)` and recommendation rank.
5. **Fuzzy Title Search (`search_movies`)** — Uses Python's `difflib.SequenceMatcher` with upper-bound pruning, accent stripping, article reordering, stop-word-safe content windows, compact alphanumeric matching, and a configurable `FUZZY_MATCH_THRESHOLD = 75`.

### Recorded Evaluation Results

From an 80/20 random split (`random_state=42`) on MovieLens Latest Small:

| Model | RMSE (lower is better) | Precision@10 (higher is better) |
|-------|------------------------|---------------------------------|
| Global mean | 1.049 | - |
| Movie mean | 0.983 | - |
| Popularity baseline | - | 0.048 |
| **Matrix factorization (ALS, 30 factors)** | **0.862** | **0.079** |

See [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) for the full ALS hyperparameter comparison. Reproduce locally with:

```bash
python3 src/recommender.py
```

---

## ☁️ Deployment (Streamlit Community Cloud)

1. Push your fork/branch to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select the repository, branch (`main`), and main file path `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   TMDB_API_KEY = "your_tmdb_api_key_here"
   ```
5. Click **Deploy**. The theme in `.streamlit/config.toml` and dependencies in `requirements.txt` are picked up automatically.

---

## 🧪 Testing

Run Python compilation checks and the automated unit test suite (uses mocked TMDB responses; no live API key required):

```bash
python3 -m py_compile app.py src/tmdb_client.py src/recommender.py src/data_loader.py tests/test_trailers.py
python3 -m unittest discover -s tests -v
```

### Current Test Coverage (`tests/test_trailers.py` — 24 tests)

- **TMDB Trailers & Validation:** Official trailer preference, unofficial fallback, multiple candidates, duplicate promotion to official, invalid/empty payloads, API errors/timeouts without caching failures, invalid movie IDs, missing API key, caching reuse, batch `ThreadPoolExecutor` partial-failure isolation.
- **URL & Image Security:** `urlparse` hostname/scheme/query validation for YouTube watch and search URLs, YouTube search URL encoding without duplicate `"trailer"` words, TMDB `poster_path` / `backdrop_path` validation, malformed `genres` handling, `details()` / `details_many()` ID validation and deduplication.
- **Card Rendering:** `card_html()` with single, multiple, official/alternative, invalid, missing-title, and no-trailer states.
- **Recommender & Fuzzy Search:** `aggregate_recommendations`, `popular_movies`, `ContentRecommender`, `MFRecommender` bounds edge cases, `search_movies` normalization/deduplication/threshold filtering, and real MovieLens dataset typo queries (when `data/ml-latest-small/movies.csv` is present).

---

## 🗺️ Future Improvements *(Planned — Not Yet Implemented)*

- Save, export, and reload user ratings across sessions.
- Cast, crew, and streaming-availability metadata in the details panel.
- Pre-trained/serialized ALS model loading for faster cold starts.
- Region-aware YouTube trailer availability checks (would require YouTube Data API v3).
- CI workflow running `py_compile` and `unittest` automatically on pull requests to `main`.
- Fresh screenshots of the Holographic AI UI stored in `docs/screenshots/`.

---

## 📄 License & Acknowledgements

- **License:** No `LICENSE` file is currently included in this repository.
- **MovieLens Dataset:** Movie ratings and metadata provided by [MovieLens (GroupLens)](https://grouplens.org/datasets/movielens/).
- **TMDB API:** Movie discovery data, artwork, and trailer metadata provided by [The Movie Database (TMDB)](https://www.themoviedb.org/). *This product uses the TMDB API but is not endorsed or certified by TMDB.*
- **Maintainer:** Rithesh Ramavath ([@ramavath-rithesh](https://github.com/ramavath-rithesh))
