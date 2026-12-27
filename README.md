# ⚽ Bundesliga Elite Studio

A GitHub-ready, Streamlit Cloud-ready football intelligence application with a cinematic stadium hero, high-contrast dark navy and mint design, eight navigation sections, real historical Bundesliga match data, recommendation rankings and ML match outcome estimates.

## ✅ Data is already included

The three **user-provided** CSV files are bundled in `data/`:

- `1bundesliga_matches_2010_2025.csv` (4,896 rows)
- `2bundesliga_matches_2010_2025.csv` (4,896 rows)
- `bundesliga_matches_2010_2025.csv` (9,792 rows; combined file used by the app)

The files each cover 16 labeled seasons (2010/2011–2025/2026). The combined dataset matches the unique match IDs in the two league-specific files. The application reads the combined CSV locally, with **no API, no upload, no database and no credentials**.

## 🚀 Deploy directly

1. Extract the ZIP and upload **all contents** of this folder to the root of a GitHub repository, including the `.streamlit` hidden folder.
2. Go to https://share.streamlit.io/ and create an app from your GitHub repository.
3. Select your repository and branch; set the main file path to `app.py`.
4. Deploy. No secrets or additional setup steps are needed.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pages

1. **Command Center**: overview, goals, historical results and season leaders.
2. **Club Recommender**: discover competitive rivals, top performers, high-scoring clubs and strong defenses using season data.
3. **Match Predictor**: home/draw/away model probabilities and an illustrative independent Poisson scoreline grid.
4. **Time Machine**: reconstructed league table at any matchday.
5. **Team Intelligence**: calculated Elo history, recent matches, home and away win rates.
6. **Home Advantage**: home/draw/away result trends with 2020/21 highlighted.
7. **Model Lab**: chronological holdout accuracy, multiclass log loss, multiclass Brier and downloadable test predictions.
8. **Data Health**: coverage and match ID checks, filtered CSV download.

## Limitations

- Historical match records are supplied by the user and have not been independently reconciled against official tables.
- Elo and model probabilities are exploratory estimates, not betting advice or verified forecasts. Model parameters are not tuned on a separate validation period and predictions are not calibrated.
- Scoreline probabilities are a separate Poisson approximation, not outputs of the classifier.
- No attendance or goal-event data was provided, so attendance, top scorers, late goals and fan-presence analysis are not supported.
- No future fixture schedule was provided, so title and relegation simulations are not claimed.

## Visual credit

Visual in this file was generated with Microsoft Copilot.

The stadium hero image is a synthetic design asset, not a photograph of a named stadium.
