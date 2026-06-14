# Reelvana — Final Submission

Movie analytics & discovery web application built on TMDB + MovieLens data (films released up to July 2017).

Group project for **CST3104 Software Development Workshop II** at United International College, 2025–2026 Spring Semester.

---

## 1. Project Overview

Reelvana is a single-machine Flask web app that lets a user:

- **Browse** 22,620 cleaned movies (paginated, filtered, four sort modes)
- **Search** by title with live autocomplete
- **Inspect** rich movie detail pages (cast, director, financials, predicted rating)
- **Explore** a 9-chart analytics dashboard (production trends, financial ROI, audience ratings)
- **Discover new films** through three recommender modes:
  - **From Movie** — TF-IDF + cosine similarity (item-to-item, V1)
  - **From User** — SVD collaborative filtering on 5 curated MovieLens profiles (V2A)
  - **From Favorites** — hybrid recommender that blends content and CF with an interactive α slider (V2C)

All data, models, and indices live in memory; no database, no external services required at runtime.

---

## 2. Features

### V1 — Browse & Analyze

| Feature | URL |
|---|---|
| Movie grid (search, genre filter, infinite scroll, 4 sort modes) | `/` |
| Movie detail page (metadata, poster, cast, director, financials) | `/movie/<id>` |
| 9-chart analytics dashboard, organized in 3 thematic groups | `/analysis` |
| Item-to-item recommender (TF-IDF + cosine similarity) | `/recommender` → **From Movie** tab |

Sort modes: **Normal** (dataset order), **Popular** (Bayesian-weighted score), **Rating** (raw `vote_average` desc), **Date** (release year desc).

### V2A — User-Based SVD Recommender

5 hand-picked MovieLens profiles (Sci-fi enthusiast, Comedy fan, Romance lover, Horror buff, Action junkie). At app startup we build a dense 671-user × 1,956-movie predicted-ratings matrix via `scipy.sparse.linalg.svds` (k=50, user-mean centered). Per-request work is a row copy + seen-mask + top-N argpartition.

| Try it | URL |
|---|---|
| Pick a curated profile, view their personalized top-20 | `/recommender` → **From User** tab |

### V2C — Favorites + Hybrid Recommender

Persistent favorites via `localStorage` (no login). The hybrid engine blends two parallel signals:

- **Content** — sum of V1 cosine similarities over your liked films (covers ~16,500 English films)
- **Collaborative filtering** — SVD fold-in: projects your liked films as a synthetic user into the V2A SVD basis (covers 1,956 films)

A min-max normalization step puts both signals on `[0, 1]`, then they're linearly blended with `α`:

```
final[m] = (1 − α) · content[m] + α · cf[m]
```

| Try it | URL |
|---|---|
| Save a film on its detail page, then visit | `/recommender` → **From Favorites** tab |

---

## 3. Tech Stack

| Layer | Tools |
|---|---|
| Backend | Python 3.9+, Flask 3, pandas, numpy, scikit-learn, scipy |
| Frontend | HTML, vanilla CSS (dark theme, no framework), vanilla JavaScript, Plotly.js, Lucide icons |
| Notebook | matplotlib, seaborn, jupyter, nbconvert |

Single source of truth: `analysis.py` returns raw chart-data dicts that both the live Plotly dashboard and the static matplotlib notebook consume. Numbers cannot drift between the two surfaces.

---

## 4. Project Structure

```
reelvana_final/
├── app.py                  Flask routes (one file)
├── data_loader.py          CSV ingest, poster lookup, per-row serializers
├── analysis.py             9 chart-data functions + KPI summary
├── config.py               Path constants, pagination defaults
├── requirements.txt        Pinned dependencies
├── README.md               (this file)
├── .gitignore
│
├── recommenders/
│   ├── __init__.py
│   ├── item_based.py       V1: TF-IDF + cosine similarity (movie → movie)
│   ├── user_based.py       V2A: SVD collaborative filtering (user → movie)
│   │                       V2B3: SVD fold-in (synthetic user projection)
│   ├── hybrid.py           V2C: content × CF α-blend
│   └── curated.py          5 hand-picked MovieLens user profiles
│
├── templates/              Jinja2 templates (movie_list, movie_detail,
│                           analysis, recommender, _sidebar)
├── static/
│   ├── style.css           One stylesheet
│   ├── script.js           Page-specific IIFEs (grid, recommender tabs, etc.)
│   ├── user_profile.js     Global "Viewing As" state + sidebar UI
│   └── favorites.js        Sidebar favorites badge + localStorage helpers
│
├── notebooks/
│   ├── eda.ipynb           Q1+Q2 EDA, reproducible matplotlib re-renders
│   ├── plot_style.py       matplotlib theme + palettes
│   └── figures/            6 PNG (300dpi) + 6 PDF (vector) chart exports
│
├── scripts/                One-shot offline tools (run from project root):
│   ├── pick_curated_users.py        Re-derive the 5 curated user IDs
│   ├── eval_recommender.py          SVD evaluation (RMSE / MAE / P@10)
│   ├── download_poster_tmdb.py      Re-download poster cache from TMDB API
│   ├── download_poster_tmdb_tv.py   (variant)
│   ├── download_poster_tmdb_search.py (variant)
│   └── build_submission.ps1         The script that built this archive
│
├── data/
│   ├── processed/                          (28 MB — shipped)
│   │   ├── movies_final_clean.csv          22,620 servable rows
│   │   ├── ratings_clean.csv               40,008 ratings
│   │   ├── data_quality_report.txt         Cleaning stats
│   │   └── Data Cleaning Pipeline.txt      Pipeline narrative
│   └── raw/
│       ├── links.csv                       MovieLens↔TMDB bridge (required at runtime)
│       └── preprocess.py                   Data cleaning code (re-runnable)
│
├── docs/
│   ├── assignment/GroupProject26.pdf       Original course brief
│   ├── SoftwareDesignSpecification_v1.3.docx
│   ├── analysis/                           MATLAB Q1/Q2 baseline + PDF outputs
│   ├── ui_reference/                       SDS UI mockups (PNG/JPEG)
│   ├── presentation/                       Standalone HTML presentation
│   ├── experimental/                       Archival: original SVD prototype
│   ├── RECOMMENDER_EVAL.md
│   ├── ANALYSIS_INSIGHTS.md
│   └── Reelvana_Final_Report.docx          The written report (see Section 12)
│
└── legacy/                 Teammate's earlier prototyping (see legacy/README.md)
    ├── crawler/            Selenium-based IMDb scraper (poster URLs + reviews)
    └── evaluation_mudule/  Early SVD + sentiment fusion experiments
```

---

## 5. Setup & Run

The application is pure Python; no external services are required. Tested on Python 3.9, 3.10, 3.11 (Windows 11 and macOS).

```bash
# (a) Unzip the archive and enter the project folder
unzip reelvana_final.zip
cd reelvana_final

# (b) Verify Python 3.9 or higher
python --version

# (c) Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell):  venv\Scripts\Activate.ps1
# Windows (cmd):         venv\Scripts\activate.bat
# macOS / Linux (bash):  source venv/bin/activate

# (d) Install dependencies
pip install -r requirements.txt

# (e) Launch the server
python app.py
```

Open <http://localhost:5000>. Startup takes **3–5 seconds** while the app loads the CSVs, builds the TF-IDF index, and runs SVD on the ratings matrix. When you see this line in the console, the app is ready:

```
[startup] Ready. Open http://127.0.0.1:5000/  (Ctrl+C to quit)
```

### Troubleshooting

| Symptom | Cause / Fix |
|---|---|
| `FileNotFoundError: data/raw/links.csv` | Archive was extracted incompletely. The file is 966 KB and ships in this submission. Re-extract. |
| Posters all show as colored gradient blocks | Expected behavior. The 3.2 GB poster cache is not shipped (see Section 7). The gradient placeholder is deterministic per movie ID. |
| `/recommender` → From User returns empty | Make sure `data/raw/links.csv`, `data/processed/ratings_clean.csv`, and `data/processed/movies_final_clean.csv` are all present. |
| Startup takes longer than 10 seconds | First call to `scipy.sparse.linalg.svds` on a cold scipy install can be slow; subsequent restarts in the same venv are faster. |
| `Address already in use` on port 5000 | Another process is using port 5000. On macOS, AirPlay Receiver often holds it — disable it in System Settings, or change `PORT` in `config.py`. |

### Re-running the EDA notebook (optional)

```bash
cd notebooks
python -m jupyter nbconvert --to notebook --execute eda.ipynb --output eda.ipynb
```

Regenerates 12 files in `notebooks/figures/` (6 PNG at 300 dpi + 6 vector PDFs) from the same `analysis.py` functions that drive the live dashboard.

---

## 6. Data Files: Shipped vs Excluded

| File | Status | Size | Notes |
|---|---|---|---|
| `data/processed/movies_final_clean.csv` | **Shipped** | ~25 MB | Primary source. 22,720 raw rows → 22,620 served (100 dropped by the runtime sanity filter for CSV column-shift corruption — see `data/processed/data_quality_report.txt`). |
| `data/processed/ratings_clean.csv` | **Shipped** | ~1 MB | 40,008 MovieLens ratings (V2A SVD source). |
| `data/raw/links.csv` | **Shipped** | 0.97 MB | MovieLens `movieId` ↔ TMDB `id` bridge — **required at runtime** by `recommenders/user_based.py`. |
| `data/raw/preprocess.py` | **Shipped** | 7.4 KB | Data-cleaning code. Can be re-run if you supply the raw inputs. |
| `data/raw/movies_metadata.csv`, `credits.csv`, `keywords.csv`, `ratings.csv`, `ratings_small.csv`, `links_small.csv` | **Excluded** | ~901 MB total | Original Kaggle dump. Per assignment rules, raw datasets must not be included. Re-download from sources listed in Section 10. |
| `static/posters/*.jpg` | **Excluded** | ~3.2 GB | Poster cache (8,473 JPEGs). See Section 7. |

To **reproduce the cleaned data** from scratch:

```bash
# 1. Download the raw dataset (see Section 10 for links)
# 2. Place CSVs into data/raw/
# 3. Run the cleaning pipeline
python data/raw/preprocess.py
```

The pipeline regenerates `data/processed/movies_final_clean.csv` byte-for-byte equivalent to the one shipped.

---

## 7. Posters

The 3.2 GB poster cache (`static/posters/`, 8,473 JPEGs keyed by IMDB id) is **not shipped** to keep the archive small. The UI falls back to a deterministic gradient placeholder per movie — every detail page, recommender tile, and search result still works correctly; only the visual poster is absent.

**To restore real posters** (optional, requires a free TMDB API key):

```bash
# 1. Get an API key: https://www.themoviedb.org/settings/api
# 2. Set it as an environment variable
export TMDB_API_KEY="your-key-here"     # macOS/Linux
$env:TMDB_API_KEY = "your-key-here"      # PowerShell

# 3. Run the downloader (takes several hours; rate-limited by TMDB)
python scripts/download_poster_tmdb.py
```

The downloader writes into `static/posters/` and is idempotent — re-running skips files already on disk.

---

## 8. Routes & API

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Movie list page (grid, search, filters) |
| `/movie/<id>` | GET | Movie detail page |
| `/analysis` | GET | Analytics dashboard (9 Plotly charts) |
| `/recommender` | GET | Recommender page (3 tabs) |
| `/api/movies` | GET | Paginated movie list. Query: `?genre=&sort=normal\|popular\|rate\|date&q=&page=&per_page=` |
| `/api/movies/<id>` | GET | Full movie detail JSON |
| `/api/genres` | GET | List of 20 canonical TMDB genres |
| `/api/kpis` | GET | Dashboard KPI summary |
| `/api/charts/<name>` | GET | Raw chart data (one of 9 named charts) |
| `/api/recommend/<movie_id>` | GET | V1 item-based recommendations. `?n=10` |
| `/api/users` | GET | Curated MovieLens profiles (V2A) |
| `/api/recommend/user/<user_id>` | GET | V2A SVD recommendations. `?n=20` |
| `/api/recommend/build` | POST | V2C hybrid recommendations. Body: `{movie_ids:[…], alpha:0.5, n:20}` |
| `/api/predict_rating/<user_id>/<movie_id>` | GET | V2A predicted rating on the MovieLens 0.5–5.0 scale |

---

## 9. Legacy Code

The `legacy/` folder contains teammate-developed earlier prototypes (Selenium-based IMDb scraper and an experimental SVD + sentiment fusion recommender). The production code has been re-architected from these starting points; **no production module imports anything from `legacy/`** and the folder is not on the runtime path.

See [`legacy/README.md`](legacy/README.md) for a full breakdown of what's inside and how the production system evolved from each piece (e.g., `legacy/evaluation_mudule/svd_recommender.py` → `recommenders/user_based.py` with TMDB-aligned ID bridge, full-dataset training, and user-mean centering).

---

## 10. References & External Resources

This project uses **no pre-trained models**. The SVD factorization is trained on the public MovieLens ratings at app startup; the TF-IDF index is computed at startup over the cleaned movie metadata.

### Libraries

- [Flask](https://flask.palletsprojects.com/) — web framework
- [pandas](https://pandas.pydata.org/) — data manipulation
- [NumPy](https://numpy.org/) — numerical arrays
- [scikit-learn](https://scikit-learn.org/) — `TfidfVectorizer`, `cosine_similarity`
- [SciPy](https://docs.scipy.org/doc/scipy/) — `scipy.sparse.linalg.svds` (truncated SVD)
- [matplotlib](https://matplotlib.org/) + [seaborn](https://seaborn.pydata.org/) — notebook figures
- [Jupyter / nbconvert](https://jupyter.org/) — notebook execution
- [Plotly.js](https://plotly.com/javascript/) — interactive dashboard charts
- [Lucide icons](https://lucide.dev/) — sidebar SVG icons

### Datasets

- [The Movies Dataset (TMDB + MovieLens on Kaggle)](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) — `movies_metadata.csv`, `credits.csv`, `keywords.csv`, `ratings.csv`, `links.csv`
- [MovieLens (GroupLens)](https://grouplens.org/datasets/movielens/) — original ratings provider, referenced by the Kaggle bundle above

### External APIs (optional)

- [TMDB API](https://www.themoviedb.org/documentation/api) — used only by `scripts/download_poster_tmdb*.py` to re-fetch posters. The app itself does not call any external API at runtime.

---

## 11. Reproducibility

- **Deterministic SVD**: `recommenders/user_based.py` sets `numpy.random.seed(42)` before calling `svds`, so the predicted-ratings matrix is identical across runs.
- **Deterministic train/test split**: `scripts/eval_recommender.py` uses an 80/20 split with `random_state=42`.
- **Evaluation metrics** (on the 7,796 servable held-out ratings):
  - **RMSE = 0.9552** · **MAE = 0.7452**
  - **Precision@10 = 0.0983** (averaged over 287 users with ≥5 liked test ratings)
  - Random baseline P@10 ≈ 0.003 (SVD is ~30× better than random)

Re-run the evaluation locally:

```bash
python scripts/eval_recommender.py
```

The script prints all three metrics and exits in under a minute on commodity hardware.

---

## 12. Group Member Contributions

> **This section is finalized in the written report** (`docs/Reelvana_Final_Report.docx`). The summary table below is a quick reference; the full narrative with deliverables, hours, and reflections is in the report.

| Name | Student ID | Primary responsibility | Approx. effort share |
|---|---|---|---|
| _[Member 1]_ | _[ID]_ | _[e.g. Frontend + UI design]_ | _[%]_ |
| _[Member 2]_ | _[ID]_ | _[e.g. Backend Flask routes + APIs]_ | _[%]_ |
| _[Member 3]_ | _[ID]_ | _[e.g. Data cleaning + EDA notebook]_ | _[%]_ |
| _[Member 4]_ | _[ID]_ | _[e.g. Recommender engines (V1/V2A/V2C)]_ | _[%]_ |
| _[Member 5]_ | _[ID]_ | _[e.g. Analytics dashboard + report]_ | _[%]_ |

The team lead is responsible for submitting; this archive represents the agreed-upon contributions of all listed members.

---

## 13. Submission Notes

This archive complies with the assignment submission rules:

- **Original dataset is not included** (901 MB; violates the "do not include the original dataset" rule and the file-size limit). Public download links are listed in Section 10.
- **Cleaning code is included** at `data/raw/preprocess.py`, with the cleaned outputs at `data/processed/*.csv` for immediate reproducibility.
- **Poster cache is not included** (3.2 GB). UI falls back to gradient placeholders; an opt-in re-download script ships in `scripts/`.
- **External libraries and dataset sources** are listed in Section 10 (References).
- **No pre-trained models** are used. SVD and TF-IDF are trained at app startup from the shipped data.
- The team lead may **upload a new version** if the report is updated post-submission.

---

Built for CST3104 at United International College, 2025–2026 Spring Semester.
