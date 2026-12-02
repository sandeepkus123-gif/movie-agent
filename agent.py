"""Movie recommendation agent: Pydantic-AI + Groq + TMDB.

Usage:  python agent.py "I like horror and thriller movies, what should I watch?"
"""
import os
import sys
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext

from tmdb import TMDBClient, rank

DEFAULT_RATING_WEIGHT = 0.6


@dataclass
class Deps:
    tmdb: TMDBClient
    pool: dict[int, dict] = field(default_factory=dict)  # ground truth for the table


class Pick(BaseModel):
    tmdb_id: int = Field(description="TMDb ID exactly as returned by find_movies")
    why: str = Field(description="1-2 sentences on why to watch it, tied to its rating/popularity balance")


class Recommendation(BaseModel):
    balance_explanation: str = Field(description="Explain the rating-vs-popularity weighting used and why")
    picks: list[Pick]


SYSTEM = f"""You recommend movies using TMDB data.
1. Call find_movies with the genres the user likes (call it once; use match='all' only if the
   user clearly wants movies that combine the genres, otherwise 'any').
2. Default rating_weight is {DEFAULT_RATING_WEIGHT} (popularity gets the rest). Raise it if the user wants
   critically acclaimed / hidden gems; lower it if they want crowd-pleasers / what's trending.
3. Return picks ONLY from the tool results, using their exact tmdb_id, in the order returned.
   Never invent movies, IDs or numbers.
4. Each 'why' must mention whether the movie wins on rating, popularity, or both, plus a reason from
   its overview. Explain the chosen weighting in balance_explanation.
If a genre is unknown, tell the user the valid genres instead of guessing."""


def build_agent() -> Agent:
    model = "groq:" + os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    agent = Agent(model, deps_type=Deps, output_type=Recommendation, system_prompt=SYSTEM)

    @agent.tool
    def find_movies(
        ctx: RunContext[Deps],
        genres: list[str],
        match: Literal["any", "all"] = "any",
        rating_weight: float = DEFAULT_RATING_WEIGHT,
        limit: int = 10,
    ) -> dict:
        """Find and rank movies for the given genre names (e.g. ['Horror', 'Thriller'])."""
        tmdb = ctx.deps.tmdb
        ids, unknown = tmdb.resolve_genres(genres)
        if not ids:
            return {"error": f"Unknown genres {unknown}", "valid_genres": list(tmdb.genres())}
        ranked = rank(tmdb.discover(ids, match), rating_weight)[: max(1, min(limit, 15))]
        for m in ranked:
            m["runtime"] = tmdb.runtime(m["id"])
            ctx.deps.pool[m["id"]] = m
        id_to_name = {v: k for k, v in tmdb.genres().items()}
        return {
            "ignored_unknown_genres": unknown,
            "rating_weight": rating_weight,
            "popularity_weight": round(1 - rating_weight, 2),
            "movies": [
                {
                    "tmdb_id": m["id"], "title": m["title"],
                    "year": (m.get("release_date") or "")[:4],
                    "rating": m["vote_average"], "votes": m["vote_count"],
                    "popularity": m["popularity"], "score": m["score"],
                    "runtime_min": m["runtime"],
                    "genres": [id_to_name.get(g, "?") for g in m.get("genre_ids", [])],
                    "overview": (m.get("overview") or "")[:300],
                }
                for m in ranked
            ],
        }

    return agent


def render_table(rec: Recommendation, pool: dict[int, dict]) -> str:
    """Numbers come from TMDB data, never from the LLM; hallucinated IDs are dropped."""
    picks = [p for p in rec.picks if p.tmdb_id in pool]
    picks.sort(key=lambda p: pool[p.tmdb_id]["score"], reverse=True)
    lines = [
        "| # | Title & Year | TMDb ID | TMDb Rating / Popularity | Why Watch It |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for i, p in enumerate(picks, 1):
        m = pool[p.tmdb_id]
        year = (m.get("release_date") or "")[:4]
        why = p.why.replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {i} | **{m['title']} ({year})** | `{m['id']}` | "
            f"⭐ {m['vote_average']:.1f} / Pop: {m['popularity']:.1f} | {why} |"
        )
    return "\n".join(lines)


def main():
    query = " ".join(sys.argv[1:]) or input("What genres do you like? ")
    deps = Deps(tmdb=TMDBClient())
    result = build_agent().run_sync(query, deps=deps)
    rec = result.output
    print(f"\n{rec.balance_explanation}\n")
    print(render_table(rec, deps.pool) if deps.pool else "No movies found.")


if __name__ == "__main__":
    main()
