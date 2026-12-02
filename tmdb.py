"""Thin TMDB client + deterministic ranking (no LLM involved here)."""
import math
import os

import httpx

BASE = "https://api.themoviedb.org/3"

GENRE_ALIASES = {
    "sci-fi": "Science Fiction", "scifi": "Science Fiction", "sci fi": "Science Fiction",
    "romcom": "Romance", "rom-com": "Romance", "romantic": "Romance",
    "musical": "Music", "doc": "Documentary", "animated": "Animation",
    "cartoon": "Animation", "scary": "Horror", "suspense": "Thriller",
}


class TMDBClient:
    def __init__(self, token: str | None = None):
        token = token or os.environ["TMDB_TOKEN"]
        verify = os.getenv("SSL_VERIFY", "true").lower() != "false"
        self.http = httpx.Client(
            base_url=BASE, timeout=15, verify=verify,
            headers={"Authorization": f"Bearer {token}", "accept": "application/json"},
        )
        self._genres: dict[str, int] | None = None

    def _get(self, path: str, **params) -> dict:
        r = self.http.get(path, params=params)
        r.raise_for_status()
        return r.json()

    # ---- genres -------------------------------------------------------
    def genres(self) -> dict[str, int]:
        if self._genres is None:
            data = self._get("/genre/movie/list", language="en")
            self._genres = {g["name"]: g["id"] for g in data["genres"]}
        return self._genres

    def resolve_genres(self, names: list[str]) -> tuple[list[int], list[str]]:
        """Map free-text genre names to TMDB ids. Returns (ids, unknown_names)."""
        table = {n.lower(): (n, i) for n, i in self.genres().items()}
        ids, unknown = [], []
        for raw in names:
            key = raw.strip().lower()
            key = GENRE_ALIASES.get(key, key).lower()
            hit = table.get(key) or next((v for k, v in table.items() if key in k or k in key), None)
            if hit and hit[1] not in ids:
                ids.append(hit[1])
            elif not hit:
                unknown.append(raw)
        return ids, unknown

    # ---- movies -------------------------------------------------------
    def discover(self, genre_ids: list[int], match: str = "any",
                 min_votes: int = 300, pages: int = 2) -> list[dict]:
        """Candidate pool = most popular + best rated, so neither axis is missed."""
        sep = "," if match == "all" else "|"  # TMDB: ',' = AND, '|' = OR
        pool: dict[int, dict] = {}
        for sort_by, votes in (("popularity.desc", min_votes), ("vote_average.desc", min_votes * 3)):
            for page in range(1, pages + 1):
                data = self._get(
                    "/discover/movie", with_genres=sep.join(map(str, genre_ids)),
                    sort_by=sort_by, **{"vote_count.gte": votes}, include_adult="false",
                    language="en-US", page=page,
                )
                for m in data.get("results", []):
                    pool.setdefault(m["id"], m)
                if page >= data.get("total_pages", 1):
                    break
        return list(pool.values())

    def runtime(self, movie_id: int) -> int | None:
        return self._get(f"/movie/{movie_id}").get("runtime")


def rank(movies: list[dict], rating_weight: float = 0.6) -> list[dict]:
    """Score = w*rating + (1-w)*popularity, each min-max normalised over the pool.
    Popularity is log-scaled because it is extremely skewed."""
    if not movies:
        return []
    w = min(max(rating_weight, 0.0), 1.0)

    def norm(vals):
        lo, hi = min(vals), max(vals)
        return [0.5 if hi == lo else (v - lo) / (hi - lo) for v in vals]

    r_norm = norm([m.get("vote_average", 0) for m in movies])
    p_norm = norm([math.log1p(m.get("popularity", 0)) for m in movies])
    out = []
    for m, r, p in zip(movies, r_norm, p_norm):
        out.append({**m, "score": round(w * r + (1 - w) * p, 4)})
    return sorted(out, key=lambda m: m["score"], reverse=True)
