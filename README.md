# Movie recommendation agent
Setup: `pip install -r requirements.txt`, then export `GROQ_API_KEY` and `TMDB_TOKEN`
(`SSL_VERIFY=false` only if you hit local SSL errors).

Run: `python agent.py "I like horror and thriller movies, what should I watch?"`
Test (offline): `pytest`

Design
- Candidate pool: TMDB discover sorted by popularity AND by rating (min vote counts filter noise), de-duplicated.
- Score = w*rating + (1-w)*popularity, both min-max normalised over the pool (popularity log-scaled). Default w=0.6.
  The LLM can change w from the request (e.g. "hidden gems" -> higher) and must explain the choice.
- Ranking and table numbers are computed in code; the LLM only picks genres/weights and writes "why".
  Picks with IDs not in the TMDB results are dropped.
