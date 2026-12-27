# Bundesliga Matchday Studio

## What this package includes
A colorful multipage-style Streamlit dashboard with recommendations, historical standings, Elo, match prediction, home advantage, evaluation and data health.

## Get the actual dataset (required once before deployment)
The attached project brief contains **API specifications**, not the historical records themselves. No real dataset was available inside the PDF and network fetching was blocked in the build environment. Therefore no dataset has been fabricated or included.

Run locally with internet access:

```bash
pip install -r requirements.txt
python extract_dataset.py --start 2010 --end 2025
streamlit run app.py
```

The extractor saves raw JSON responses in `data/raw/` and a deployable dataset in `data/bundesliga_matches.csv`. It caches raw API responses, reports incomplete seasons, and skips unfinished fixtures for modeling. Inspect the console output for missing or incomplete league-seasons.

## Deploy preloaded on Streamlit Cloud
Commit `app.py`, `requirements.txt`, and **`data/bundesliga_matches.csv`** to GitHub. Deploy `app.py`. Visitors will see the preloaded data immediately without uploading. The app does not call the API at runtime and does not require PostgreSQL.

## Scope and caveats
This is a standalone recommendation-oriented prototype, **not** the complete PostgreSQL/Prefect/SQL capstone specified by the PDF. Recommendations are transparent rankings, not a trained collaborative recommender. Title race is historical standings only; full 10,000-run simulations, exact scoreline heatmap, official table validation, goal-level analysis and SQL pipeline are not implemented. Model uses chronological evaluation and pre-match features. Some league-specific ranking rules are simplified. No fabricated results are used.
