"""Unit tests for TMDB trailer fetching and movie card integration."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import tmdb_client  # noqa: E402
from recommender import (  # noqa: E402
    FUZZY_MATCH_THRESHOLD,
    ContentRecommender,
    MFRecommender,
    build_search_index,
    classify_tmdb_match,
    popular_movies,
    rank_tmdb_results,
    search_movies,
)
from tmdb_client import (  # noqa: E402
    TMDBClient,
    TMDBError,
    aggregate_recommendations,
    get_trailer_url,
    get_trailer_urls,
    is_valid_youtube_search_url,
    is_valid_youtube_watch_url,
    normalize,
    youtube_trailer_search_url,
)


def _mock_response(payload=None, status_code=200, json_error=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    if json_error is not None:
        resp.json.side_effect = json_error
    else:
        resp.json.return_value = payload
    return resp


class TestTMDBTrailers(unittest.TestCase):
    def setUp(self):
        tmdb_client._TRAILER_CACHE.clear()

    def tearDown(self):
        tmdb_client._TRAILER_CACHE.clear()

    @patch("tmdb_client.requests.get")
    def test_official_youtube_trailer(self, mock_get):
        mock_get.return_value = _mock_response(
            {
                "id": 550,
                "results": [
                    {
                        "site": "YouTube",
                        "type": "Trailer",
                        "key": "official123",
                        "official": True,
                    }
                ],
            }
        )
        url = TMDBClient("test-key").trailer_url(550)
        self.assertEqual(url, "https://www.youtube.com/watch?v=official123")
        called_url = mock_get.call_args.args[0]
        self.assertTrue(called_url.endswith("/movie/550/videos"))

    @patch("tmdb_client.requests.get")
    def test_unofficial_youtube_trailer_fallback(self, mock_get):
        mock_get.return_value = _mock_response(
            {
                "id": 603,
                "results": [
                    {
                        "site": "YouTube",
                        "type": "Teaser",
                        "key": "teaser999",
                        "official": True,
                    },
                    {
                        "site": "Vimeo",
                        "type": "Trailer",
                        "key": "vimeo888",
                        "official": True,
                    },
                    {
                        "site": "YouTube",
                        "type": "Trailer",
                        "key": "unofficial456",
                        "official": False,
                    },
                ],
            }
        )
        url = TMDBClient("test-key").trailer_url(603)
        self.assertEqual(url, "https://www.youtube.com/watch?v=unofficial456")

    @patch("tmdb_client.requests.get")
    def test_multiple_trailers_prefers_official(self, mock_get):
        mock_get.return_value = _mock_response(
            {
                "id": 157336,
                "results": [
                    {
                        "site": "YouTube",
                        "type": "Trailer",
                        "key": "firstUnofficial",
                        "official": False,
                    },
                    {
                        "site": "YouTube",
                        "type": "Trailer",
                        "key": "firstOfficial",
                        "official": True,
                    },
                    {
                        "site": "YouTube",
                        "type": "Trailer",
                        "key": "secondOfficial",
                        "official": True,
                    },
                ],
            }
        )
        url = TMDBClient("test-key").trailer_url(157336)
        self.assertEqual(url, "https://www.youtube.com/watch?v=firstOfficial")
        urls = TMDBClient("test-key").trailer_urls(157336)
        self.assertEqual(
            urls,
            [
                "https://www.youtube.com/watch?v=firstOfficial",
                "https://www.youtube.com/watch?v=secondOfficial",
                "https://www.youtube.com/watch?v=firstUnofficial",
            ],
        )
        self.assertEqual(mock_get.call_count, 1)

    @patch("tmdb_client.requests.get")
    def test_trailer_urls_deduplicates_and_filters_invalid(self, mock_get):
        mock_get.return_value = _mock_response(
            {
                "id": 551,
                "results": [
                    {"site": "YouTube", "type": "Trailer", "key": "dupKey", "official": False},
                    {"site": "YouTube", "type": "Trailer", "key": "dupKey", "official": True},
                    {"site": "YouTube", "type": "Trailer", "key": "   ", "official": True},
                    {"site": "Vimeo", "type": "Trailer", "key": "vimKey", "official": True},
                    {"site": "YouTube", "type": "Teaser", "key": "teaserKey", "official": True},
                    {"site": "YouTube", "type": "Trailer", "key": "offKey", "official": True},
                    {"site": "YouTube", "type": "Trailer", "key": "altKey", "official": False},
                ],
            }
        )
        urls = TMDBClient("test-key").trailer_urls(551)
        self.assertEqual(
            urls,
            [
                "https://www.youtube.com/watch?v=dupKey",
                "https://www.youtube.com/watch?v=offKey",
                "https://www.youtube.com/watch?v=altKey",
            ],
        )

    @patch("tmdb_client.requests.get")
    def test_trailer_urls_promotes_unofficial_duplicate_to_official(self, mock_get):
        mock_get.return_value = _mock_response(
            {
                "id": 552,
                "results": [
                    {"site": "YouTube", "type": "Trailer", "key": "promotedKey", "official": False},
                    {"site": "YouTube", "type": "Trailer", "key": "otherUnofficial", "official": False},
                    {"site": "YouTube", "type": "Trailer", "key": "firstOfficial", "official": True},
                    {"site": "YouTube", "type": "Trailer", "key": "promotedKey", "official": True},
                    {"site": "YouTube", "type": "Trailer", "key": "firstOfficial", "official": False},
                ],
            }
        )
        urls = TMDBClient("test-key").trailer_urls(552)
        self.assertEqual(
            urls,
            [
                "https://www.youtube.com/watch?v=firstOfficial",
                "https://www.youtube.com/watch?v=promotedKey",
                "https://www.youtube.com/watch?v=otherUnofficial",
            ],
        )

    @patch("tmdb_client.requests.get")
    def test_movie_without_trailer_returns_none_and_caches(self, mock_get):
        mock_get.return_value = _mock_response(
            {
                "id": 999,
                "results": [
                    {"site": "YouTube", "type": "Featurette", "key": "feat1", "official": True},
                    {"site": "Vimeo", "type": "Trailer", "key": "vim1", "official": True},
                ],
            }
        )
        client = TMDBClient("test-key")
        self.assertIsNone(client.trailer_url(999))
        self.assertIsNone(client.trailer_url(999))
        self.assertEqual(mock_get.call_count, 1)

    @patch("tmdb_client.requests.get")
    def test_empty_results_returns_none(self, mock_get):
        mock_get.return_value = _mock_response({"id": 100, "results": []})
        self.assertIsNone(TMDBClient("test-key").trailer_url(100))

    @patch("tmdb_client.time.sleep", return_value=None)
    @patch("tmdb_client.requests.get")
    def test_failed_api_request_returns_none_without_caching(self, mock_get, _sleep):
        mock_get.side_effect = requests.Timeout("timed out")
        client = TMDBClient("test-key")
        self.assertIsNone(client.trailer_url(777))
        self.assertNotIn(777, tmdb_client._TRAILER_CACHE)

        mock_get.side_effect = None
        mock_get.return_value = _mock_response(
            {
                "id": 777,
                "results": [
                    {"site": "YouTube", "type": "Trailer", "key": "recovered", "official": True}
                ],
            }
        )
        self.assertEqual(
            client.trailer_url(777),
            "https://www.youtube.com/watch?v=recovered",
        )

    @patch("tmdb_client.requests.get")
    def test_invalid_http_status_returns_none(self, mock_get):
        mock_get.return_value = _mock_response(status_code=404)
        self.assertIsNone(TMDBClient("test-key").trailer_url(404))

    @patch("tmdb_client.requests.get")
    def test_invalid_video_payloads_handled_gracefully(self, mock_get):
        client = TMDBClient("test-key")
        cases = [
            _mock_response(json_error=ValueError("bad json")),
            _mock_response(["not", "a", "dict"]),
            _mock_response({"id": 1, "results": "not-a-list"}),
            _mock_response({"id": 2, "results": [None, "bad", {"site": "YouTube", "type": "Trailer", "key": "   "}]}),
        ]
        for idx, resp in enumerate(cases, start=1):
            mock_get.return_value = resp
            self.assertIsNone(client.trailer_url(idx))

    @patch.dict(os.environ, {}, clear=True)
    @patch("tmdb_client.requests.get")
    def test_missing_api_key(self, mock_get):
        with self.assertRaises(TMDBError):
            TMDBClient(None)
        self.assertIsNone(get_trailer_url(550, api_key=None))
        self.assertEqual(get_trailer_urls(550, api_key=None), [])
        mock_get.assert_not_called()

    @patch("tmdb_client.requests.get")
    def test_invalid_movie_ids_skip_api_call(self, mock_get):
        client = TMDBClient("test-key")
        for bad_id in (None, 0, -10, "abc", "", True, 3.14):
            self.assertIsNone(client.trailer_url(bad_id))
        mock_get.assert_not_called()

    @patch("tmdb_client.requests.get")
    def test_trailers_many_partial_failure_and_dedup(self, mock_get):
        def fake_get(url, params=None, timeout=None):
            if "/movie/1/videos" in url:
                return _mock_response(
                    {"id": 1, "results": [{"site": "YouTube", "type": "Trailer", "key": "ok1", "official": True}]}
                )
            if "/movie/2/videos" in url:
                return _mock_response(status_code=404)
            return _mock_response({"id": 3, "results": []})

        mock_get.side_effect = fake_get
        result = TMDBClient("test-key").trailers_many([1, 1, 2, 3, None, "bad"])
        self.assertEqual(result, {1: "https://www.youtube.com/watch?v=ok1"})
        self.assertEqual(mock_get.call_count, 3)

    @patch("tmdb_client.time.sleep", return_value=None)
    @patch("tmdb_client.requests.get")
    def test_trailer_urls_many_partial_failure_and_ranking(self, mock_get, _sleep):
        def fake_get(url, params=None, timeout=None):
            if "/movie/10/videos" in url:
                return _mock_response(
                    {
                        "id": 10,
                        "results": [
                            {"site": "YouTube", "type": "Trailer", "key": "u1", "official": False},
                            {"site": "YouTube", "type": "Trailer", "key": "o1", "official": True},
                        ],
                    }
                )
            if "/movie/20/videos" in url:
                return _mock_response(status_code=500)
            return _mock_response({"id": 30, "results": []})

        mock_get.side_effect = fake_get
        result = TMDBClient("test-key").trailer_urls_many([10, 10, 20, 30, None])
        self.assertEqual(
            result,
            {
                10: [
                    "https://www.youtube.com/watch?v=o1",
                    "https://www.youtube.com/watch?v=u1",
                ]
            },
        )
        # 1 call for movie 10 (deduplicated) + 3 retry attempts for movie 20 (HTTP 500) + 1 for movie 30
        self.assertEqual(mock_get.call_count, 5)

    def test_youtube_url_validation_uses_urlparse_and_hostname(self):
        for valid_watch in (
            "https://www.youtube.com/watch?v=YoHD9XEInc0",
            "https://youtube.com/watch?v=abc123",
            "https://m.youtube.com/watch?v=xyz_987-1",
        ):
            self.assertTrue(is_valid_youtube_watch_url(valid_watch), valid_watch)
        for bad_watch in (
            None,
            "",
            "http://www.youtube.com/watch?v=abc123",
            "https://www.youtube.com.evil.com/watch?v=abc123",
            "https://evil-youtube.com/watch?v=abc123",
            "https://www.youtube.com/watch?v=",
            "https://www.youtube.com/watch?foo=bar",
            "https://www.youtube.com/embed/abc123",
            "https://www.youtube.com/watch?v=bad key",
            "javascript:alert(1)",
        ):
            self.assertFalse(is_valid_youtube_watch_url(bad_watch), bad_watch)

        self.assertTrue(
            is_valid_youtube_search_url("https://www.youtube.com/results?search_query=Inception+official+trailer")
        )
        for bad_search in (
            None,
            "http://www.youtube.com/results?search_query=abc",
            "https://www.youtube.com.evil.com/results?search_query=abc",
            "https://www.youtube.com/results?search_query=",
            "https://www.youtube.com/watch?v=abc",
        ):
            self.assertFalse(is_valid_youtube_search_url(bad_search), bad_search)

    def test_normalize_validates_poster_and_backdrop_paths(self):
        valid = normalize(
            {
                "id": 1,
                "title": "Sample",
                "poster_path": "/poster.jpg",
                "backdrop_path": "/backdrop.jpg",
            }
        )
        self.assertEqual(valid["poster"], "https://image.tmdb.org/t/p/w342/poster.jpg")
        self.assertEqual(valid["poster_small"], "https://image.tmdb.org/t/p/w92/poster.jpg")
        self.assertEqual(valid["backdrop"], "https://image.tmdb.org/t/p/w1280/backdrop.jpg")

        for bad_path in (None, "", "   ", "no-slash.jpg", "/../evil.jpg", "/bad path.jpg", "/bad\"quote.jpg", 123):
            item = normalize({"id": 2, "title": "Bad Art", "poster_path": bad_path, "backdrop_path": bad_path})
            self.assertIsNone(item["poster"], f"poster_path={bad_path!r}")
            self.assertIsNone(item["poster_small"], f"poster_path={bad_path!r}")
            self.assertIsNone(item["backdrop"], f"backdrop_path={bad_path!r}")

        malformed_genres = normalize({"id": 3, "title": "Weird Genres", "genres": [None, {}, {"id": 28}]})
        self.assertEqual(malformed_genres["genre_ids"], [28])

    @patch("tmdb_client.requests.get")
    def test_details_validates_id_and_deduplicates_batch(self, mock_get):
        tmdb_client._DETAILS_CACHE.clear()
        client = TMDBClient("test-key")
        with self.assertRaises(TMDBError):
            client.details("not-an-id")
        mock_get.assert_not_called()

        mock_get.return_value = _mock_response({"id": 55, "title": "Test", "poster_path": "/p.jpg"})
        res = client.details_many([55, 55, None, -1, "bad"])
        self.assertEqual(list(res.keys()), [55])
        self.assertEqual(mock_get.call_count, 1)
        tmdb_client._DETAILS_CACHE.clear()

    def test_youtube_trailer_search_url(self):
        self.assertEqual(
            youtube_trailer_search_url("Inception", 2010),
            "https://www.youtube.com/results?search_query=Inception+2010+official+trailer",
        )
        self.assertEqual(
            youtube_trailer_search_url("Toy Story (1995)", 1995),
            "https://www.youtube.com/results?search_query=Toy+Story+%281995%29+official+trailer",
        )
        self.assertEqual(
            youtube_trailer_search_url("Dune: Part Two & More!", 2024),
            "https://www.youtube.com/results?search_query=Dune%3A+Part+Two+%26+More%21+2024+official+trailer",
        )
        self.assertEqual(
            youtube_trailer_search_url("Amélie", 2001),
            "https://www.youtube.com/results?search_query=Am%C3%A9lie+2001+official+trailer",
        )
        self.assertEqual(
            youtube_trailer_search_url("RRR"),
            "https://www.youtube.com/results?search_query=RRR+official+trailer",
        )
        self.assertEqual(
            youtube_trailer_search_url("Inception Trailer", 2010),
            "https://www.youtube.com/results?search_query=Inception+Trailer+2010",
        )
        self.assertEqual(
            youtube_trailer_search_url("Dune Official Trailer", 2021),
            "https://www.youtube.com/results?search_query=Dune+Official+Trailer+2021",
        )
        self.assertEqual(
            youtube_trailer_search_url("Trailer Park Boys", 2001),
            "https://www.youtube.com/results?search_query=Trailer+Park+Boys+2001+official+trailer",
        )
        self.assertIsNone(youtube_trailer_search_url("   "))
        self.assertIsNone(youtube_trailer_search_url(""))
        self.assertIsNone(youtube_trailer_search_url(None))
        self.assertIsNone(youtube_trailer_search_url(123))

    @patch("tmdb_client.requests.get")
    def test_trailer_candidates_and_many_preserve_official_flag(self, mock_get):
        mock_get.return_value = _mock_response(
            {
                "id": 888,
                "results": [
                    {"site": "YouTube", "type": "Trailer", "key": "uKey", "official": False},
                    {"site": "YouTube", "type": "Trailer", "key": "oKey1", "official": True},
                    {"site": "YouTube", "type": "Trailer", "key": "uKey", "official": True},
                    {"site": "YouTube", "type": "Trailer", "key": "altKey", "official": False},
                ],
            }
        )
        client = TMDBClient("test-key")
        cands = client.trailer_candidates(888)
        self.assertEqual(
            cands,
            [
                {"url": "https://www.youtube.com/watch?v=oKey1", "official": True},
                {"url": "https://www.youtube.com/watch?v=uKey", "official": True},
                {"url": "https://www.youtube.com/watch?v=altKey", "official": False},
            ],
        )
        many = client.trailer_candidates_many([888, 888, None])
        self.assertEqual(many, {888: cands})
        self.assertEqual(mock_get.call_count, 1)

    @patch("tmdb_client.requests.get")
    def test_get_trailer_url_reuses_cache(self, mock_get):
        mock_get.return_value = _mock_response(
            {
                "id": 42,
                "results": [
                    {"site": "YouTube", "type": "Trailer", "key": "cached42", "official": True}
                ],
            }
        )
        self.assertEqual(
            get_trailer_url(42, api_key="test-key"),
            "https://www.youtube.com/watch?v=cached42",
        )
        self.assertEqual(
            get_trailer_url(42, api_key="test-key"),
            "https://www.youtube.com/watch?v=cached42",
        )
        self.assertEqual(mock_get.call_count, 1)


class TestAppAndRecommendations(unittest.TestCase):
    def setUp(self):
        tmdb_client._TRAILER_CACHE.clear()

    def tearDown(self):
        tmdb_client._TRAILER_CACHE.clear()

    def test_card_html_with_and_without_trailer(self):
        # Load only card_html logic cleanly by running app.py via Streamlit AppTest would hit network;
        # import via ast extraction of card_html with its globals instead.
        import ast
        import html as html_mod
        from urllib.parse import urlparse

        source = (ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        helper_names = {"_safe_image_url", "_extract_valid_candidates", "card_html"}
        nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in helper_names
        ]
        ns = {
            "html": html_mod,
            "urlparse": urlparse,
            "is_valid_youtube_watch_url": tmdb_client.is_valid_youtube_watch_url,
            "is_valid_youtube_search_url": tmdb_client.is_valid_youtube_search_url,
            "youtube_trailer_search_url": tmdb_client.youtube_trailer_search_url,
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "app.py", "exec"), ns)
        card_html = ns["card_html"]

        # Single legacy trailer (official flag unknown -> Watch Trailer, not Official Trailer)
        with_trailer = card_html(
            {
                "title": "Inception",
                "year": 2010,
                "genres": ["Sci-Fi", "Action"],
                "rating": 8.4,
                "language": "en",
                "overview": "A thief steals secrets through dream-sharing.",
                "trailer_url": "https://www.youtube.com/watch?v=YoHD9XEInc0",
            }
        )
        self.assertIn("▶ Watch Trailer", with_trailer)
        self.assertNotIn("Official Trailer", with_trailer)
        self.assertIn('href="https://www.youtube.com/watch?v=YoHD9XEInc0"', with_trailer)
        self.assertIn('target="_blank" rel="noopener noreferrer"', with_trailer)
        self.assertNotIn("trailer-alts", with_trailer)
        self.assertIn("Some YouTube trailers may be region-restricted.", with_trailer)
        self.assertIn("Find another trailer on YouTube", with_trailer)
        self.assertIn(
            'href="https://www.youtube.com/results?search_query=Inception+2010+official+trailer"',
            with_trailer,
        )
        self.assertIn('class="poster-wrap"', with_trailer)

        # Official + alternative official + unofficial candidates clearly labeled
        official_and_alts = card_html(
            {
                "title": "Dune: Part Two & More!",
                "year": 2024,
                "trailer_candidates": [
                    {"url": "https://www.youtube.com/watch?v=off1", "official": True},
                    {"url": "https://www.youtube.com/watch?v=off2", "official": True},
                    {"url": "https://www.youtube.com/watch?v=alt1", "official": False},
                    {"url": "https://www.youtube.com/watch?v=alt2", "official": False},
                    {"url": "https://www.youtube.com/watch?v=alt3", "official": False},
                ],
            }
        )
        self.assertIn("▶ Official Trailer", official_and_alts)
        self.assertIn('href="https://www.youtube.com/watch?v=off1"', official_and_alts)
        self.assertIn(">Official 2</a>", official_and_alts)
        self.assertIn(">Alt 1</a>", official_and_alts)
        self.assertIn(">Alt 2</a>", official_and_alts)
        self.assertNotIn("alt3", official_and_alts)
        self.assertIn("Some YouTube trailers may be region-restricted.", official_and_alts)
        self.assertIn("Find another trailer on YouTube", official_and_alts)
        self.assertIn(
            'href="https://www.youtube.com/results?search_query=Dune%3A+Part+Two+%26+More%21+2024+official+trailer"',
            official_and_alts,
        )

        # Multiple legacy URLs (capped at 3 alternative links after primary)
        multi_trailer = card_html(
            {
                "title": "Interstellar",
                "year": 2014,
                "trailer_urls": [
                    "https://www.youtube.com/watch?v=primary01",
                    "https://www.youtube.com/watch?v=alt02",
                    "https://www.youtube.com/watch?v=alt03",
                    "https://www.youtube.com/watch?v=alt04",
                    "https://www.youtube.com/watch?v=alt05",
                ],
            }
        )
        self.assertIn('href="https://www.youtube.com/watch?v=primary01"', multi_trailer)
        self.assertIn('class="trailer-alts"', multi_trailer)
        self.assertIn('href="https://www.youtube.com/watch?v=alt02"', multi_trailer)
        self.assertIn('href="https://www.youtube.com/watch?v=alt03"', multi_trailer)
        self.assertIn('href="https://www.youtube.com/watch?v=alt04"', multi_trailer)
        self.assertNotIn("alt05", multi_trailer)
        self.assertIn("Find another trailer on YouTube", multi_trailer)

        # No trailer: omit direct buttons and region note, show prominent fallback search link
        without_trailer = card_html(
            {
                "title": "Obscure Movie",
                "year": 2001,
                "genres": ["Drama"],
                "rating": 6.5,
            }
        )
        self.assertNotIn("Watch Trailer", without_trailer)
        self.assertNotIn("Official Trailer", without_trailer)
        self.assertNotIn("trailer-alts", without_trailer)
        self.assertNotIn("trailer-note", without_trailer)
        self.assertIn("Find another trailer on YouTube", without_trailer)
        self.assertIn(
            'href="https://www.youtube.com/results?search_query=Obscure+Movie+2001+official+trailer"',
            without_trailer,
        )

        # Invalid/missing candidate entries filtered out; valid fallback retained
        mixed_invalid = card_html(
            {
                "title": "Mixed Links",
                "year": 2022,
                "trailer_candidates": [
                    None,
                    "not-a-dict",
                    {"url": None, "official": True},
                    {"url": "javascript:alert(1)", "official": True},
                    {"url": "https://vimeo.com/12345", "official": True},
                    {"url": "https://www.youtube.com/watch?v=validKey", "official": False},
                ],
            }
        )
        self.assertNotIn("javascript:", mixed_invalid)
        self.assertNotIn("vimeo.com", mixed_invalid)
        self.assertIn("▶ Watch Trailer", mixed_invalid)
        self.assertIn('href="https://www.youtube.com/watch?v=validKey"', mixed_invalid)
        self.assertNotIn("trailer-alts", mixed_invalid)

        # Spoofed YouTube domain, empty v=, and unsafe poster URL rejected
        spoofed = card_html(
            {
                "poster": "javascript:alert(1)",
                "trailer_candidates": [
                    {"url": "https://www.youtube.com.evil.com/watch?v=fake", "official": True},
                    {"url": "https://www.youtube.com/watch?v=", "official": True},
                ],
            }
        )
        self.assertIn("Untitled", spoofed)
        self.assertNotIn("javascript:", spoofed)
        self.assertNotIn("evil.com", spoofed)
        self.assertNotIn("Watch Trailer", spoofed)
        self.assertNotIn("Official Trailer", spoofed)

        # Missing title and no valid trailer: no trailer wrapper rendered
        missing_title = card_html({"title": "   ", "trailer_url": "javascript:alert(1)"})
        self.assertNotIn("trailer-wrap", missing_title)
        self.assertNotIn("Find another trailer on YouTube", missing_title)
        self.assertNotIn("javascript:", missing_title)

        # Duplicate candidate promoted to official + legacy fallback when candidates invalid
        dedup_promoted = card_html(
            {
                "title": "Edge Case",
                "year": 2023,
                "trailer_candidates": [
                    {"url": "https://www.youtube.com/watch?v=sameKey", "official": False},
                    {"url": "https://www.youtube.com/watch?v=sameKey", "official": True},
                ],
            }
        )
        self.assertIn("▶ Official Trailer", dedup_promoted)
        self.assertEqual(dedup_promoted.count("sameKey"), 1)
        self.assertNotIn("trailer-alts", dedup_promoted)

        legacy_fallback = card_html(
            {
                "title": "Fallback Case",
                "trailer_candidates": [None, {"url": "javascript:alert(1)", "official": True}],
                "trailer_url": "https://www.youtube.com/watch?v=legacyOk",
            }
        )
        self.assertIn("▶ Watch Trailer", legacy_fallback)
        self.assertIn('href="https://www.youtube.com/watch?v=legacyOk"', legacy_fallback)
        self.assertNotIn("javascript:", legacy_fallback)

        # Only invalid trailer link with valid title: omit Watch Trailer, keep search fallback
        invalid_trailer = card_html(
            {
                "title": "Bad Link Movie",
                "trailer_url": "javascript:alert(1)",
            }
        )
        self.assertNotIn("Watch Trailer", invalid_trailer)
        self.assertNotIn("javascript:", invalid_trailer)
        self.assertIn("Find another trailer on YouTube", invalid_trailer)

    def test_existing_recommendation_functions(self):
        recs = aggregate_recommendations(
            {1: 5.0, 2: 4.5},
            lambda mid: [
                {"id": 10, "title": "Shared Pick", "votes": 100, "language": "en"},
                {"id": 11, "title": "Other Pick", "votes": 50, "language": "te"},
            ],
            n=2,
        )
        self.assertEqual(recs[0][0]["id"], 10)

        movies = pd.DataFrame(
            {
                "movieId": [1, 2, 3],
                "title": ["Toy Story (1995)", "Jumanji (1995)", "Heat (1995)"],
                "genres": [["Adventure", "Animation"], ["Adventure", "Fantasy"], ["Action", "Crime"]],
                "year": [1995, 1995, 1995],
            }
        )
        ratings = pd.DataFrame(
            {
                "userId": [1, 1, 2, 2, 3, 3],
                "movieId": [1, 2, 1, 3, 2, 3],
                "rating": [5.0, 4.0, 4.5, 3.5, 4.0, 5.0],
            }
        )
        pop = popular_movies(ratings, movies, n=2, min_ratings=2)
        self.assertEqual(len(pop), 2)

        content = ContentRecommender(movies)
        sim = content.similar_to("toy story (1995)", n=2)
        self.assertEqual(int(sim.iloc[0]["movieId"]), 2)

        mf = MFRecommender(n_factors=2, n_iter=2).fit(ratings)
        mf_recs = mf.recommend_for_ratings({1: 5.0}, n=2, min_ratings=1)
        self.assertEqual(len(mf_recs), 2)
        # Edge cases: requesting more items than eligible, or 0 items
        mf_over = mf.recommend_for_ratings({1: 5.0}, n=50, min_ratings=1)
        self.assertEqual(len(mf_over), 2)
        self.assertEqual(mf.recommend_for_ratings({1: 5.0}, n=0, min_ratings=1), [])
        self.assertEqual(mf.recommend_for_ratings({1: 5.0}, n=5, min_ratings=999), [])

    def test_search_movies_handles_articles_case_punctuation_and_dedup(self):
        catalog = pd.DataFrame(
            {
                "movieId": [2571, 2571, 6365, 523, 3456, 5349, 527, 4973, 1, 999],
                "title": [
                    "Matrix, The (1999)",
                    "Matrix, The (1999)",
                    "Matrix Reloaded, The (2003)",
                    "Ruby in Paradise (1993)",
                    "Color of Paradise, The (Rang-e khoda) (1999)",
                    "Spider-Man (2002)",
                    "Schindler's List (1993)",
                    "Amélie (2001)",
                    "Toy Story (1995)",
                    "Missing Year Film",
                ],
                "genres": [
                    ["Action", "Sci-Fi"],
                    ["Action", "Sci-Fi"],
                    ["Action", "Sci-Fi"],
                    ["Drama"],
                    ["Drama"],
                    ["Action", "Adventure"],
                    ["Drama", "War"],
                    ["Comedy", "Romance"],
                    ["Adventure", "Animation"],
                    ["Drama"],
                ],
                "year": pd.array([1999, 1999, 2003, 1993, 1999, 2002, 1993, 2001, 1995, pd.NA], dtype="Int64"),
            }
        )

        # Trailing article reordering ("The Matrix" matches "Matrix, The (1999)" at 100%) and deduplication
        matrix_res = search_movies(catalog, "The Matrix")
        self.assertEqual(int(matrix_res.iloc[0]["movieId"]), 2571)
        self.assertEqual(float(matrix_res.iloc[0]["similarity"]), 100.0)
        self.assertEqual(matrix_res["movieId"].nunique(), len(matrix_res))
        self.assertTrue((matrix_res["similarity"] >= FUZZY_MATCH_THRESHOLD).all())

        # Different capitalization and whitespace
        self.assertEqual(int(search_movies(catalog, "  tHe   mAtRiX  ").iloc[0]["movieId"]), 2571)

        # Partial title across matching records (matr -> Matrix is 80% >= 75%)
        mat_partial = search_movies(catalog, "matr")
        self.assertEqual(list(mat_partial["movieId"]), [2571, 6365])
        self.assertTrue((mat_partial["similarity"] >= FUZZY_MATCH_THRESHOLD).all())

        # Paradise query
        paradise = search_movies(catalog, "Paradise")
        self.assertEqual(set(paradise["movieId"]), {523, 3456})
        self.assertTrue((paradise["similarity"] >= FUZZY_MATCH_THRESHOLD).all())

        # Punctuation / hyphen / apostrophe / diacritics
        self.assertEqual(list(search_movies(catalog, "Spiderman")["movieId"]), [5349])
        self.assertEqual(list(search_movies(catalog, "Spider-Man")["movieId"]), [5349])
        self.assertEqual(list(search_movies(catalog, "Schindlers List")["movieId"]), [527])
        self.assertEqual(list(search_movies(catalog, "Amelie")["movieId"]), [4973])

        # Missing year (pd.NA) handled cleanly
        self.assertEqual(list(search_movies(catalog, "Missing Year")["movieId"]), [999])

        # Unrelated random query returns empty
        self.assertTrue(search_movies(catalog, "xyzqwerty").empty)

        # Configurable threshold filters out lower-scoring fuzzy matches
        self.assertTrue(search_movies(catalog, "The Matrx", threshold=99).empty)
        self.assertIn(2571, set(search_movies(catalog, "The Matrx", threshold=75)["movieId"]))

        # Empty and no-result queries
        self.assertTrue(search_movies(catalog, "   ").empty)
        self.assertTrue(search_movies(catalog, "zzzz-no-such-movie").empty)

        # ContentRecommender.find_title uses the same normalized fuzzy matching
        content = ContentRecommender(catalog.drop_duplicates(subset=["movieId"]))
        self.assertEqual(content.find_title("The Matrx"), "matrix, the (1999)")
        self.assertEqual(content.find_title("Spidermn"), "spider-man (2002)")
        self.assertEqual(content.find_title("Amelie"), "amélie (2001)")
        self.assertIsNone(content.find_title("xyzqwerty"))
        self.assertIsNone(content.find_title("   "))

    def test_five_tier_search_ranking_and_tmdb_ranking(self):
        catalog = pd.DataFrame(
            {
                "movieId": [1, 2, 3, 4, 5, 6],
                "title": [
                    "Batman Beyond: Return of the Joker (2000)",
                    "Joker (2019)",
                    "Dune (1984)",
                    "Dune (2000)",
                    "Children of Dune (2003)",
                    "Joker: Folie a Deux (2024)",
                ],
                "genres": [["Action"], ["Drama"], ["Sci-Fi"], ["Sci-Fi"], ["Sci-Fi"], ["Drama"]],
                "year": pd.array([2000, 2019, 1984, 2000, 2003, 2024], dtype="Int64"),
            }
        )
        # Exact match beats Strong (prefix) beats Partial (substring)
        joker_res = search_movies(catalog, "Joker")
        self.assertEqual(list(joker_res["movieId"]), [2, 6, 1])
        self.assertEqual(list(joker_res["match_type"]), ["Exact", "Strong", "Partial"])
        self.assertEqual(float(joker_res.iloc[0]["similarity"]), 100.0)
        self.assertLess(float(joker_res.iloc[1]["similarity"]), 100.0)
        self.assertLess(float(joker_res.iloc[2]["similarity"]), 90.0)

        # Year-matching exact beats year-mismatched exact, with explicit labels
        dune_1984 = search_movies(catalog, "Dune (1984)")
        self.assertEqual(list(dune_1984["movieId"]), [3, 4, 5])
        self.assertEqual(list(dune_1984["match_type"]), ["Exact (year match)", "Exact (diff year)", "Partial"])
        self.assertEqual(list(dune_1984["year_status"]), ["match", "mismatch", "mismatch"])

        # classify_tmdb_match clearly distinguishes year match vs mismatch
        self.assertEqual(
            classify_tmdb_match({"id": 203, "title": "Dune", "year": 2021}, "Dune (2021)"),
            (0, "Exact (year match)", "match"),
        )
        self.assertEqual(
            classify_tmdb_match({"id": 201, "title": "Dune", "year": 2000}, "Dune (2021)"),
            (1, "Exact (diff year)", "mismatch"),
        )
        self.assertEqual(
            classify_tmdb_match({"id": 102, "title": "Joker", "year": 2019}, "Joker (2019)"),
            (0, "Exact (year match)", "match"),
        )
        self.assertEqual(
            classify_tmdb_match({"id": 100, "title": "Batman Beyond: Return of the Joker", "year": 2000}, "Joker (2019)"),
            (3, "Partial", "mismatch"),
        )

        # Without query year, newer exact release ranks first
        dune_any = search_movies(catalog, "Dune")
        self.assertEqual(list(dune_any["movieId"]), [4, 3, 5])

        # TMDB ranking prioritizes exact + newer/popular, and exact + year when provided
        tmdb_hits = [
            {"id": 100, "title": "Batman Beyond: Return of the Joker", "year": 2000, "popularity": 20.0, "votes": 1000},
            {"id": 101, "title": "Joker: Folie a Deux", "year": 2024, "popularity": 95.0, "votes": 4000},
            {"id": 102, "title": "Joker", "year": 2019, "popularity": 85.0, "votes": 24000},
        ]
        self.assertEqual([m["id"] for m in rank_tmdb_results(tmdb_hits, "Joker")], [102, 101, 100])
        self.assertEqual([m["id"] for m in rank_tmdb_results(tmdb_hits, "Joker (2019)")], [102, 101, 100])

        dune_tmdb = [
            {"id": 200, "title": "Dune", "year": 1984, "popularity": 30.0, "votes": 3000},
            {"id": 201, "title": "Dune", "year": 2000, "popularity": 15.0, "votes": 500},
            {"id": 202, "title": "Children of Dune", "year": 2003, "popularity": 12.0, "votes": 400},
            {"id": 203, "title": "Dune", "year": 2021, "popularity": 90.0, "votes": 12000},
        ]
        self.assertEqual([m["id"] for m in rank_tmdb_results(dune_tmdb, "Dune")], [203, 201, 200, 202])
        self.assertEqual([m["id"] for m in rank_tmdb_results(dune_tmdb, "Dune (2021)")], [203, 200, 201, 202])
        self.assertEqual([m["id"] for m in rank_tmdb_results(dune_tmdb, "Dune (1984)")], [200, 203, 201, 202])

    def test_fuzzy_search_on_real_movielens_dataset_if_present(self):
        from data_loader import DEFAULT_DATA_DIR, load_data, load_links

        if not (DEFAULT_DATA_DIR / "movies.csv").exists():
            self.skipTest("MovieLens dataset not present")
        _, movies = load_data(DEFAULT_DATA_DIR, download=False)
        links = load_links(DEFAULT_DATA_DIR)
        idx = build_search_index(movies)
        self.assertEqual(FUZZY_MATCH_THRESHOLD, 75)

        expected_hits = {
            "Avengrs": "avengers",
            "Spidermn": "spider-man",
            "Interstlar": "interstellar",
            "Batmn": "batman",
            "The Matrx": "matrix, the",
            "Amelie": "amelie",
            "The Matrix": "matrix, the",
            "The Matrix (1999)": "matrix, the",
            "The Dark Knight": "dark knight, the",
            "Spider-Man": "spider-man",
            "Avengers": "avengers",
            "Paradise": "paradise",
            "Inception": "inception",
            "Interstellar": "interstellar",
            "Joker": "joker",
            "Dune": "dune",
        }
        tier_order = {
            "Exact": 0,
            "Exact (year match)": 0,
            "Exact (diff year)": 1,
            "Exact (year N/A)": 1,
            "Strong": 2,
            "Partial": 3,
            "Fuzzy": 4,
        }
        for query, must_contain in expected_hits.items():
            res = search_movies(movies, query, threshold=FUZZY_MATCH_THRESHOLD, search_index=idx)
            self.assertFalse(res.empty, f"Expected matches for {query!r}")
            self.assertEqual(res["movieId"].nunique(), len(res))
            self.assertTrue(
                (res["similarity"] >= FUZZY_MATCH_THRESHOLD).all(),
                f"Found result below threshold for {query!r}",
            )
            # Sorted by 5-tier hierarchy, then descending similarity within each tier
            keys = [(tier_order[mt], -sim) for mt, sim in zip(res["match_type"], res["similarity"])]
            self.assertEqual(keys, sorted(keys), f"Ranking order broken for {query!r}")
            self.assertIn(must_contain, res.iloc[0]["title"].lower(), f"Top hit for {query!r}: {res.iloc[0]['title']}")

        # Partial matches must never be scored as exact 100% matches
        joker_real = search_movies(movies, "Joker", threshold=FUZZY_MATCH_THRESHOLD, search_index=idx)
        self.assertEqual(joker_real.iloc[0]["match_type"], "Partial")
        self.assertLess(float(joker_real.iloc[0]["similarity"]), 100.0)

        # Dune exact matches precede partial matches; "Diary of a Chambermaid" is demoted out of exact/top-5
        dune_real = search_movies(movies, "Dune", threshold=FUZZY_MATCH_THRESHOLD, search_index=idx)
        self.assertEqual(list(dune_real.iloc[:2]["title"]), ["Dune (2000)", "Dune (1984)"])
        self.assertEqual(list(dune_real.iloc[:2]["match_type"]), ["Exact", "Exact"])
        self.assertEqual(dune_real.iloc[2]["title"], "Children of Dune (2003)")
        self.assertEqual(dune_real.iloc[2]["match_type"], "Partial")
        self.assertNotIn("Diary of a Chambermaid", " | ".join(dune_real.iloc[:5]["title"]))
        chambermaid = dune_real[dune_real["title"].str.contains("Diary of a Chambermaid")]
        if not chambermaid.empty:
            self.assertEqual(chambermaid.iloc[0]["match_type"], "Fuzzy")
            self.assertLess(float(chambermaid.iloc[0]["similarity"]), 90.0)

        # Exact year query boosts Dune (1984) above Dune (2000), without promoting weak fuzzy hits above strong ones
        dune_1984 = search_movies(movies, "Dune (1984)", threshold=FUZZY_MATCH_THRESHOLD, search_index=idx)
        self.assertEqual(dune_1984.iloc[0]["title"], "Dune (1984)")
        matrix_1999 = search_movies(movies, "The Matrix (1999)", threshold=FUZZY_MATCH_THRESHOLD, search_index=idx)
        self.assertEqual(matrix_1999.iloc[0]["title"], "Matrix, The (1999)")
        self.assertEqual(matrix_1999.iloc[3]["title"], "Animatrix, The (2003)")

        # Post-2018 / absent regional titles are not in MovieLens small (handled via TMDB fallback in app.py)
        self.assertTrue(search_movies(movies, "Rangasthalam", search_index=idx).empty)
        self.assertTrue(search_movies(movies, "Rangastalam", search_index=idx).empty)
        # Future year digits that are part of a title are preserved ("Blade Runner 2049")
        br2049 = search_movies(movies, "Blade Runner 2049", search_index=idx)
        self.assertFalse(br2049.empty)
        self.assertIn("2049", br2049.iloc[0]["title"])

        self.assertEqual(links.get(2571), 603)
        self.assertTrue(search_movies(movies, "xyzqwerty", search_index=idx).empty)

        # Verify unmapped movies remain searchable without crashing
        unmapped = movies[~movies["movieId"].isin(links)]
        self.assertGreater(len(unmapped), 0)
        sample_title = unmapped.iloc[0]["title"]
        self.assertFalse(search_movies(movies, sample_title, search_index=idx).empty)


if __name__ == "__main__":
    unittest.main()
