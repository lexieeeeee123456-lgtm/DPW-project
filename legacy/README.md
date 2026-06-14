# Legacy Code Archive

This folder contains two early-stage research tracks from teammate prototyping. They are **kept in the submission** to document how the production system evolved — not because they are still used.

> **None of the production code (`app.py`, `recommenders/`, `data_loader.py`, etc.) imports anything from this folder.** Running the main app does not touch any file in `legacy/`. Deleting `legacy/` would not affect the running application.

---

## What's here

```
legacy/
├── crawler/                       Selenium-based IMDb scrapers (~1.1 MB)
│   ├── poster_crawler/            IMDb poster URL extractor
│   │   ├── browser_driver.py
│   │   ├── crawler_poster_url.py
│   │   ├── download_poster.py
│   │   ├── url_db.py
│   │   ├── imdb_id.csv            Input IMDb IDs
│   │   └── imdb_posters_url.csv   Output URLs (1.1 MB)
│   └── review_crawler/            IMDb user review scraper
│       ├── browser_driver.py
│       ├── main.py                Entry point
│       ├── review_db.py           SQLite abstraction
│       ├── export_to_csv.py
│       └── imdb_id.csv
│
└── evaluation_mudule/             Early recommender experiments (~87 KB)
    │                              (folder-name typo "mudule" preserved from
    │                              the original drop, for traceability)
    ├── svd_recommender.py         SVD collaborative filtering prototype
    ├── Rating_Recommender_v2.py   TF-IDF + SVD + VADER sentiment training (49 KB, largest)
    ├── recommender_api_v2.py      Three-way fusion API (content + SVD + sentiment)
    ├── svd_eval.py                SVD-only evaluation (RMSE)
    ├── fusion_eval_v2.py          Two-way fusion evaluation
    ├── triple_fusion_eval.py      Three-way fusion evaluation
    └── random_eval.py             Random-baseline evaluation
```

### Technology stack of the legacy code

- `crawler/` — Python 3, Selenium WebDriver, pandas, sqlite3. Random 1–3s delays between requests + 30s cookie wait to avoid IMDb's bot detection.
- `evaluation_mudule/` — Python 3, scikit-learn (`TruncatedSVD`, `TfidfVectorizer`), NLTK (VADER sentiment analyzer), pandas. Pickles trained models to disk for the API to reload.

---

## How the production code evolved from this

### 1. `svd_recommender.py` → `recommenders/user_based.py` (V2A)

The original SVD prototype was the seed for the production user-based recommender. Four substantive changes:

| Aspect | Legacy | Production (V2A) |
|---|---|---|
| ID bridge | MovieLens `movieId` → IMDb `imdbId` | MovieLens `movieId` → TMDB `id` (single bridge step) |
| Data scope | 5% sample + hard-coded 2006 year filter | Full 39,542 ratings, no filter |
| Pre-processing | Raw ratings → SVD | **User-mean centered** ratings → SVD (standard CF best practice; improves RMSE noticeably) |
| Output shape | `(imdbId, score)` tuples | Project-wide `movie_to_list_dict` serialized dicts |

The production version also caches a **dense 671-user × 1,956-movie predicted-ratings matrix** at app startup, so per-request work is a row copy + seen-mask + top-N argpartition (rather than re-running SVD on each call).

A side-by-side reference of the original file is preserved at `docs/experimental/svd_recommender_original.py` for the project defense.

### 2. `recommender_api_v2.py` three-way fusion → `recommenders/hybrid.py` (V2C)

The legacy "three-way fusion" combined content (TF-IDF, α=0.3) + SVD (β=0.5) + VADER sentiment (γ=0.2) with fixed weights. The production V2C hybrid:

- **Drops the sentiment leg.** Sentiment scoring required the scraped review corpus, which made reproduction expensive and added complexity for marginal recommendation-quality gain.
- **Keeps content + CF**, and replaces the fixed `(α, β)` with a **user-facing α slider** on the recommender page. Users can drag between "pure content" and "pure CF" to see how the slate shifts.
- **Adds min-max normalization** to put both signals on `[0, 1]` before blending, so α has a consistent meaning across queries.
- **Adds why-this attribution** — each recommendation returns the liked film with the highest V1 cosine similarity to that recommendation, which is more intuitive than CF latent distance.

### 3. `crawler/` → no longer used

Production switched entirely to **TMDB** (well-documented public API, official Kaggle dump). IMDb scraping is no longer in the pipeline, and review-based features were removed alongside the sentiment fusion. The crawler code is kept here as an archive only.

---

## Why this is kept in the submission

1. **Documents the project evolution narrative** — prototype → production, with explicit before/after for each refactoring decision.
2. **Supports the project defense** — when asked "why do you do X this way?", the legacy code shows what was tried first and why it was replaced or simplified.
3. **Completes the code-archaeology chain** alongside `docs/experimental/svd_recommender_original.py`.
4. **Zero runtime impact** — not imported by the running app, not on the dependency graph.

If you only want to inspect or grade the production system, you can safely ignore everything inside this folder.
