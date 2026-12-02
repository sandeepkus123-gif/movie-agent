from agent import Pick, Recommendation, render_table
from tmdb import TMDBClient, rank


def movies():
    return [
        {"id": 1, "title": "Acclaimed", "vote_average": 8.5, "popularity": 20, "release_date": "2010-01-01"},
        {"id": 2, "title": "Blockbuster", "vote_average": 6.5, "popularity": 900, "release_date": "2024-01-01"},
        {"id": 3, "title": "Meh", "vote_average": 6.0, "popularity": 10, "release_date": "2000-01-01"},
    ]


def test_weight_shifts_ranking():
    assert rank(movies(), 1.0)[0]["id"] == 1
    assert rank(movies(), 0.0)[0]["id"] == 2
    assert rank(movies(), 0.5)[-1]["id"] == 3


def test_genre_resolution():
    c = TMDBClient.__new__(TMDBClient)
    c._genres = {"Horror": 27, "Thriller": 53, "Science Fiction": 878}
    assert c.resolve_genres(["horror", "Sci-Fi", "nope"]) == ([27, 878], ["nope"])


def test_table_drops_hallucinated_ids():
    pool = {m["id"]: m for m in rank(movies())}
    rec = Recommendation(balance_explanation="x", picks=[Pick(tmdb_id=2, why="a|b"), Pick(tmdb_id=999, why="fake")])
    table = render_table(rec, pool)
    assert "999" not in table and "Blockbuster (2024)" in table and "a/b" in table
