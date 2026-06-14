"""
RatingRecommender v2
====================
Based on the original Simple / Complex / SBERT recommender, the following new features have been added:
  - SVDRecommender       : TF-IDF + TruncatedSVD Collaborative filtering 
  - SentimentAnalyzer    : VADER conducts an NLP sentiment analysis on the genuine reviews in the "reviews_export.csv" file and outputs sentiment scores ranging from 0 to 1.
  - SentimentRatingRec   : Integrate the emotional scores into the Rating Table to create a rating field that can be directly sorted on the front end.

Description of Dataset Fields（cleaned_movies_metadata.csv）：
  Rating recommendations should be used cleaned_movies_metadata.csv。
  Emotional analysis prioritizes reading reviews_export.csv，Support column names review_id, imdb_id, review.
  Without reviews_export.csv Or if there are no matching comments for a certain movie, an automatic neutral sentiment score of 0.5 will be used.

Depend on:
    pip install pandas numpy scipy scikit-learn nltk

Run:
    python "Rating_Recommender_v2.py"
"""

import ast
import re
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ---------- scikit-learn ----------
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

# ---------- NLTK VADER ----------
import nltk
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    pass
from nltk.sentiment.vader import SentimentIntensityAnalyzer

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# Path configuration 
# ─────────────────────────────────────────────

BASE_DIR      = Path(__file__).resolve().parent
DATA_PATH       = BASE_DIR / "cleaned_movies_metadata.csv"
SBERT_PKL_PATH = BASE_DIR / "SBERT_movie_recommender.pkl"
REVIEWS_PATH    = BASE_DIR / "reviews_export.csv"
RATING_TABLE_PATH = BASE_DIR / "rating_table.csv"

TEXT_COL = "overview"


# ═══════════════════════════════════════════════════════════════
# 0. Utility function
# ═══════════════════════════════════════════════════════════════

def minmax_scale(arr: np.ndarray,
                 feature_range: tuple = (0.0, 1.0)) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    lo, hi = feature_range
    a_min, a_max = arr.min(), arr.max()
    if a_max == a_min:
        return np.full_like(arr, (lo + hi) / 2, dtype=float)
    return lo + (arr - a_min) * (hi - lo) / (a_max - a_min)


def compute_vif(df: pd.DataFrame, features: list,
                vif_threshold: float = 10.0) -> pd.DataFrame:
    """Manual OLS can be used to calculate VIF without the need for statsmodels."""
    sub = df[features].dropna().values.astype(float)
    vif_vals = []
    for i in range(len(features)):
        y = sub[:, i]
        X = np.delete(sub, i, axis=1)
        X = np.column_stack([np.ones(len(X)), X])
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            y_hat = X @ beta
            ss_res = ((y - y_hat) ** 2).sum()
            ss_tot = ((y - y.mean()) ** 2).sum()
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            vif = 1 / (1 - r2) if r2 < 1 else np.inf
        except Exception:
            vif = np.inf
        vif_vals.append(vif)

    result = pd.DataFrame({"feature": features, "VIF": vif_vals})
    result["collinear"] = result["VIF"] > vif_threshold
    return result.sort_values("VIF", ascending=False).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════
# 0.1 Text preprocessing
# ═══════════════════════════════════════════════════════════════

_RE_HTML    = re.compile(r"<[^>]+>")
_RE_URL     = re.compile(r"https?://\S+|www\.\S+")
_RE_SPECIAL = re.compile(r"[^a-zA-Z0-9\s\.\!\?\,\'\-]")
_RE_SPACES  = re.compile(r"\s+")


def clean_text(text) -> str:
    """
    Cleaning movie overview text:
    1. NaN / Non-string → Empty string
    2. Remove HTML tags
    3. Remove URLs
    4. Remove special characters (retain basic punctuation)
    5. Merge redundant whitespaces 
    """
    if pd.isna(text):
        return ""
    text = str(text)
    text = _RE_HTML.sub(" ", text)
    text = _RE_URL.sub(" ", text)
    text = _RE_SPECIAL.sub(" ", text)
    text = _RE_SPACES.sub(" ", text)
    return text.strip()


# ═══════════════════════════════════════════════════════════════
# 0.2 Data loading & preprocessing
# ═══════════════════════════════════════════════════════════════

def load_and_clean(filepath: str | Path) -> pd.DataFrame:
    df = pd.read_csv(filepath, low_memory=False)

    for col in ["popularity", "revenue", "runtime",
                "vote_average", "vote_count", "budget"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "release_date" in df.columns:
        df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")

    def parse_genres(raw):
        try:
            items = ast.literal_eval(str(raw))
            return [g["name"] for g in items if isinstance(g, dict) and "name" in g]
        except Exception:
            return []

    df["genres_list"] = df["genres"].apply(parse_genres) if "genres" in df.columns \
        else [[] for _ in range(len(df))]

    # Cleaning Overview 
    if TEXT_COL in df.columns:
        df["clean_overview"] = df[TEXT_COL].apply(clean_text)
    else:
        df["clean_overview"] = ""

    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"])
    if "release_date" in df.columns:
        df = df.dropna(subset=["release_date"])

    print(f"[Data] Loading completed | Total number of records ={len(df)}")
    return df.reset_index(drop=True)


def train_test_split_by_date(df: pd.DataFrame,
                             split_date: str = "2000-01-01"):
    cutoff = pd.Timestamp(split_date)
    train = df[df["release_date"] < cutoff].copy()
    test  = df[df["release_date"] >= cutoff].copy()
    print(f"[Split] cutoff={split_date} | train={len(train)} | test={len(test)}")
    return train, test


# ═══════════════════════════════════════════════════════════════
# 1. Simple RatingRecommender
# ═══════════════════════════════════════════════════════════════

class SimpleRatingRecommender:
    """
    score = (v*R + m*C) / (v + m)
    v = vote_count, R = vote_average, m = percentile threshold, C = global average. Normalized to [0,1].
    """

    def __init__(self, quantile: float = 0.60):
        self.quantile = quantile

    def fit(self, train_df: pd.DataFrame) -> "SimpleRatingRecommender":
        df = train_df.dropna(subset=["vote_count", "vote_average"]).copy()
        df = df[df["vote_count"] > 0]

        C = df["vote_average"].mean()
        m = df["vote_count"].quantile(self.quantile)
        df = df[df["vote_count"] >= m].copy()

        v = df["vote_count"].values
        R = df["vote_average"].values
        df["bayesian_score"]   = (v * R + m * C) / (v + m)
        df["normalized_score"] = minmax_scale(df["bayesian_score"].values)

        self.df_    = df.set_index("id")
        self.scores_ = self.df_["normalized_score"]
        self._C, self._m = C, m

        print(f"[Simple] Training completed | Valid movie ={len(df)} | C={C:.3f} | m={m:.0f}")
        return self

    def recommend(self, top_k: int = 10,
                  genre_filter: str = None,
                  exclude_ids: list = None) -> pd.DataFrame:
        df = self.df_.copy()
        if exclude_ids:
            df = df[~df.index.isin(exclude_ids)]
        if genre_filter:
            df = df[df["genres_list"].apply(lambda g: genre_filter in g)]
        return df.nlargest(top_k, "normalized_score")[[
            "title", "vote_average", "vote_count",
            "bayesian_score", "normalized_score", "release_date", "genres_list"
        ]].reset_index()

    def score(self, movie_id) -> float:
        return float(self.scores_.get(movie_id, 0.0))


# ═══════════════════════════════════════════════════════════════
# 2. Complex RatingRecommender
# ═══════════════════════════════════════════════════════════════

CANDIDATE_FEATURES = ["popularity", "revenue", "runtime",
                      "vote_average", "vote_count"]


def compute_correlations(df: pd.DataFrame,
                         target: str = "vote_average",
                         features: list = None) -> pd.DataFrame:
    if features is None:
        features = CANDIDATE_FEATURES
    feats   = [f for f in features if f != target and f in df.columns]
    all_cols = list(dict.fromkeys(feats + [target]))
    sub = df[all_cols].dropna()

    rows = []
    for feat in feats:
        r, p = stats.pearsonr(sub[feat].values, sub[target].values)
        rows.append({"feature": feat,
                     "correlation": round(r, 4),
                     "abs_corr":    round(abs(r), 4),
                     "p_value":     round(p, 6)})
    return pd.DataFrame(rows).sort_values("abs_corr", ascending=False).reset_index(drop=True)


class ComplexRatingRecommender:
    """
    1. Correlation analysis → Select features with |r| >= corr_threshold
    2. VIF test → Remove collinear features with VIF > vif_threshold
    3. Normalize each feature to [0.01, 1]
    4. Weighted logarithmic scoring → exp → MinMax normalization
    """

    def __init__(self, target: str = "vote_average",
                 corr_threshold: float = 0.05,
                 vif_threshold:  float = 10.0,
                 feature_weights: dict = None):
        self.target          = target
        self.corr_threshold  = corr_threshold
        self.vif_threshold   = vif_threshold
        self.feature_weights = feature_weights

    def fit(self, train_df: pd.DataFrame) -> "ComplexRatingRecommender":
        df = train_df.copy()

        print(f"\n[Complex] correlation analysis (target={self.target})")
        self.corr_table_ = compute_correlations(df, self.target, CANDIDATE_FEATURES)
        print(self.corr_table_.to_string(index=False))

        selected = self.corr_table_[
            self.corr_table_["abs_corr"] >= self.corr_threshold
        ]["feature"].tolist()
        selected = [f for f in selected if f != self.target]
        print(f"  → Selected features: {selected}")

        if len(selected) >= 2:
            print(f"\n[Complex] ② VIF test (threshold={self.vif_threshold})")
            self.vif_table_ = compute_vif(df, selected, self.vif_threshold)
            print(self.vif_table_.to_string(index=False))
            to_remove = self.vif_table_[self.vif_table_["collinear"]]["feature"].tolist()
            if to_remove:
                print(f"  → Remove collinear features: {to_remove}")
                selected = [f for f in selected if f not in to_remove]

        self.selected_features_ = selected
        print(f"\n[Complex] Final feature: {self.selected_features_}")
        if not self.selected_features_:
            raise ValueError("No available features. Please reduce corr_threshold。")

        df_valid = df.dropna(subset=self.selected_features_ + ["id"]).copy()
        if "revenue" in self.selected_features_:
            df_valid = df_valid[df_valid["revenue"] > 0]
        df_valid = df_valid[(df_valid[self.selected_features_] >= 0).all(axis=1)]

        for feat in self.selected_features_:
            df_valid[feat + "_norm"] = minmax_scale(
                df_valid[feat].values, feature_range=(0.01, 1.0))

        if self.feature_weights is None:
            raw_w  = self.corr_table_.set_index("feature")["abs_corr"].reindex(
                self.selected_features_).fillna(0)
            weights = raw_w / raw_w.sum() if raw_w.sum() > 0 else raw_w
        else:
            weights = pd.Series(self.feature_weights).reindex(
                self.selected_features_).fillna(0)
            weights = weights / weights.sum()

        print("\n[Complex] feature weight:")
        for f, w in weights.items():
            print(f"  {f}: {w:.4f}")

        log_score = np.zeros(len(df_valid))
        for feat in self.selected_features_:
            log_score += float(weights[feat]) * np.log(
                df_valid[feat + "_norm"].values + 1e-9)

        df_valid["raw_score"]       = np.exp(log_score)
        df_valid["normalized_score"] = minmax_scale(df_valid["raw_score"].values)
        self.df_    = df_valid.set_index("id")
        self.scores_ = self.df_["normalized_score"]

        print(f"\n[Complex] Training completed | Valid movie={len(df_valid)}")
        return self

    def recommend(self, top_k: int = 10,
                  genre_filter: str = None,
                  exclude_ids: list = None) -> pd.DataFrame:
        df = self.df_.copy()
        if exclude_ids:
            df = df[~df.index.isin(exclude_ids)]
        if genre_filter:
            df = df[df["genres_list"].apply(lambda g: genre_filter in g)]
        return df.nlargest(top_k, "normalized_score")[[
            "title", "vote_average", "vote_count",
            "popularity", "normalized_score", "release_date", "genres_list"
        ]].reset_index()

    def score(self, movie_id) -> float:
        return float(self.scores_.get(movie_id, 0.0))


# ═══════════════════════════════════════════════════════════════
# 3. NLP sentiment analysis
# ═══════════════════════════════════════════════════════════════

class SentimentAnalyzer:

    TEXT_CANDIDATES = [
        "review", "reviews", "review_text", "comment", "comments",
        "content", "text", "body", "overview"
    ]

    KEY_CANDIDATES = [
        ("imdb_id", "imdb_id"),
        ("movie_id", "id"),
        ("tmdb_id", "id"),
        ("id", "id"),
        ("title", "title"),
        ("movie_title", "title"),
    ]

    def __init__(self,
                 reviews_path: str | Path = REVIEWS_PATH,
                 chunksize: int = 50000):
        self.reviews_path = Path(reviews_path)
        self.chunksize = chunksize
        self._sia = None

    def _get_sia(self):
        if self._sia is not None:
            return self._sia

        try:
            self._sia = SentimentIntensityAnalyzer()
            return self._sia
        except LookupError:
            try:
                print("[Sentiment] The VADER lexicon was not found. Attempting to automatically download it...")
                nltk.download("vader_lexicon", quiet=True)
                self._sia = SentimentIntensityAnalyzer()
                return self._sia
            except Exception:
                print("[Sentiment] VADER lexicon not applicable. All movies use the default sentiment score of 0.5.")
                return None
        except Exception as e:
            print(f"[Sentiment] VADER initialization failure：{e}")
            print("[Sentiment] All movies use the default emotional score 0.5")
            return None

    def _score_text(self, text: str) -> dict:
        sia = self._get_sia()
        if sia is None:
            return {
                "compound": 0.0,
                "normalized": 0.5,
                "category": "neutral",
            }

        scores = sia.polarity_scores(text)
        compound = float(scores["compound"])
        normalized = (compound + 1) / 2

        if compound >= 0.05:
            category = "positive"
        elif compound <= -0.05:
            category = "negative"
        else:
            category = "neutral"

        return {
            "compound": compound,
            "normalized": normalized,
            "category": category,
        }

    @staticmethod
    def _normalize_key(value) -> str:
        if pd.isna(value):
            return ""
        value = str(value).strip().lower()
        if value.endswith(".0") and value[:-2].isdigit():
            value = value[:-2]
        return value

    @staticmethod
    def _default_sentiment(df: pd.DataFrame, id_col: str = "id") -> pd.DataFrame:
        return pd.DataFrame({
            id_col: df[id_col].values,
            "sentiment_compound": 0.0,
            "sentiment_score": 0.5,
            "sentiment_category": "neutral",
            "review_count": 0,
        })

    @classmethod
    def _find_text_col(cls, columns) -> str | None:
        lower_map = {str(c).lower().strip(): c for c in columns}
        for candidate in cls.TEXT_CANDIDATES:
            if candidate.lower() in lower_map:
                return lower_map[candidate.lower()]
        return None

    @classmethod
    def _find_join_cols(cls, movies_df: pd.DataFrame,
                        review_columns) -> tuple[str, str] | tuple[None, None]:
        movie_cols = {str(c).lower().strip(): c for c in movies_df.columns}
        review_cols = {str(c).lower().strip(): c for c in review_columns}

        for review_key, movie_key in cls.KEY_CANDIDATES:
            if review_key.lower() in review_cols and movie_key.lower() in movie_cols:
                return review_cols[review_key.lower()], movie_cols[movie_key.lower()]
        return None, None

    def _read_review_header(self) -> list:
        encodings = ["utf-8-sig", "utf-8", "latin1"]
        last_error = None
        for enc in encodings:
            try:
                header_df = pd.read_csv(self.reviews_path, nrows=0, encoding=enc)
                self._reviews_encoding = enc
                return list(header_df.columns)
            except Exception as e:
                last_error = e
        raise RuntimeError(f"Failed to read header of {self.reviews_path.name} with any encoding: {last_error}")

    def fit_transform(self, df: pd.DataFrame,
                      text_col: str = "clean_overview",
                      id_col: str = "id") -> pd.DataFrame:
    
        if id_col not in df.columns:
            raise KeyError(f"Column '{id_col}' not found in input DataFrame.")

        if not self.reviews_path.exists():
            print(f"[Sentiment] File {self.reviews_path.name} not found. All movies use default sentiment score 0.5.")
            return self._default_sentiment(df, id_col=id_col)

        try:
            review_columns = self._read_review_header()
        except Exception as e:
            print(f"[Sentiment] Failed to read header of {self.reviews_path.name} with any encoding: {e}")
            print("[Sentiment] All movies use default sentiment score 0.5.")
            return self._default_sentiment(df, id_col=id_col)

        text_column = self._find_text_col(review_columns)
        review_key, movie_key = self._find_join_cols(df, review_columns)

        if text_column is None:
            print(f"[Sentiment] {self.reviews_path.name} has no review text column.")
            print(f"[Sentiment] Available columns: {review_columns}")
            print("[Sentiment] All movies use default sentiment score 0.5.")
            return self._default_sentiment(df, id_col=id_col)

        if review_key is None or movie_key is None:
            print(f"[Sentiment] {self.reviews_path.name} has no columns to join with movie data.")
            print(f"[Sentiment] reviews columns: {review_columns}")
            print(f"[Sentiment] movie columns: {list(df.columns)}")
            print("[Sentiment] All movies use default sentiment score 0.5.")
            return self._default_sentiment(df, id_col=id_col)

        print(f"[Sentiment] Reading real reviews from: {self.reviews_path.name}")
        print(f"[Sentiment] Review column={text_column} | Join columns reviews.{review_key} -> movies.{movie_key}")
        print(f"[Sentiment] Using chunksize={self.chunksize} for large CSV files.")

        if self._get_sia() is None:
            return self._default_sentiment(df, id_col=id_col)

        movie_key_map = df[[id_col, movie_key]].copy()
        movie_key_map["_join_key"] = movie_key_map[movie_key].apply(self._normalize_key)
        valid_movie_keys = set(movie_key_map["_join_key"])
        valid_movie_keys.discard("")

        if not valid_movie_keys:
            print("[Sentiment] No valid movie key found. All movies use default sentiment score 0.5.")
            return self._default_sentiment(df, id_col=id_col)

   
        agg = {}
        total_reviews = 0
        used_reviews = 0

        usecols = [review_key, text_column]
        try:
            reader = pd.read_csv(
                self.reviews_path,
                usecols=usecols,
                chunksize=self.chunksize,
                low_memory=False,
                encoding=getattr(self, "_reviews_encoding", "utf-8-sig"),
            )

            for chunk_no, chunk in enumerate(reader, start=1):
                chunk = chunk.dropna(subset=[review_key, text_column]).copy()
                total_reviews += len(chunk)
                if chunk.empty:
                    continue

                chunk["_join_key"] = chunk[review_key].apply(self._normalize_key)
                chunk = chunk[chunk["_join_key"].isin(valid_movie_keys)]
                if chunk.empty:
                    continue

                chunk["clean_review"] = chunk[text_column].apply(clean_text)
                chunk = chunk[chunk["clean_review"].str.len() >= 10]
                if chunk.empty:
                    continue

                for key, review_text in zip(chunk["_join_key"], chunk["clean_review"]):
                    score = self._score_text(review_text)
                    if key not in agg:
                        agg[key] = {"compound_sum": 0.0, "score_sum": 0.0, "count": 0}
                    agg[key]["compound_sum"] += score["compound"]
                    agg[key]["score_sum"] += score["normalized"]
                    agg[key]["count"] += 1
                    used_reviews += 1

                if chunk_no % 10 == 0:
                    print(f"[Sentiment] processed chunk={chunk_no} | matched comment={used_reviews}")

        except Exception as e:
            print(f"[Sentiment] Failed to read or analyze the comments in chunks:{e}")
            print("[Sentiment] All movies use the default emotional score 0.5。")
            return self._default_sentiment(df, id_col=id_col)

        if not agg:
            print("[Sentiment] No comments matched the movie imdb_id，All movies use the default emotional score of 0.5.")
            return self._default_sentiment(df, id_col=id_col)

        grouped = pd.DataFrame([
            {
                "_join_key": key,
                "sentiment_compound": val["compound_sum"] / val["count"],
                "sentiment_score": val["score_sum"] / val["count"],
                "review_count": val["count"],
            }
            for key, val in agg.items()
        ])

        result_df = movie_key_map[[id_col, "_join_key"]].merge(
            grouped,
            on="_join_key",
            how="left"
        ).drop(columns=["_join_key"])

        result_df["sentiment_compound"] = result_df["sentiment_compound"].fillna(0.0)
        result_df["sentiment_score"] = result_df["sentiment_score"].fillna(0.5)
        result_df["review_count"] = result_df["review_count"].fillna(0).astype(int)

        def category(score: float) -> str:
            if score >= 0.55:
                return "positive"
            if score <= 0.45:
                return "negative"
            return "neutral"

        result_df["sentiment_category"] = result_df["sentiment_score"].apply(category)
        result_df["sentiment_compound"] = result_df["sentiment_compound"].round(4)
        result_df["sentiment_score"] = result_df["sentiment_score"].round(4)

        matched_movies = int((result_df["review_count"] > 0).sum())
        print(f"[Sentiment] Completed | movie count={len(result_df)} | matched movies={matched_movies} | matched comments={used_reviews}")
        print(f"[Sentiment] positive={(result_df['sentiment_category']=='positive').sum()} | "
              f"neutral={(result_df['sentiment_category']=='neutral').sum()} | "
              f"negative={(result_df['sentiment_category']=='negative').sum()}")

        return result_df


# ═══════════════════════════════════════════════════════════════
# 4. SVD Recommender (Collaborative Filtering + TF-IDF Latent Semantic Analysis)
# ═══════════════════════════════════════════════════════════════

class SVDRecommender:
    """
    A latent semantic recommender based on TF-IDF + TruncatedSVD.
    feature matrix = TF-IDF(overview) + Normalized numerical features + genres one-hot
    """

    def __init__(self,
                 n_components: int = 50,
                 max_tfidf_features: int = 5000,
                 numeric_cols: list = None):
        self.n_components       = n_components
        self.max_tfidf_features = max_tfidf_features
        self.numeric_cols       = numeric_cols or [
            "vote_average", "vote_count", "popularity", "revenue", "runtime"
        ]

    def fit(self, train_df: pd.DataFrame) -> "SVDRecommender":
        df = train_df.reset_index(drop=True).copy()

        # TF-IDF 特征
        print(f"\n[SVD] TF-IDF Vectorization (max_features={self.max_tfidf_features})...")
        tfidf = TfidfVectorizer(
            max_features=self.max_tfidf_features,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
        )
        texts       = df["clean_overview"].fillna("").tolist()
        tfidf_mat   = tfidf.fit_transform(texts)   # sparse (n_movies, vocab)
        self._tfidf = tfidf

        # Normalization of numerical features
        num_feats = []
        for col in self.numeric_cols:
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce").fillna(0).values
                num_feats.append(minmax_scale(vals).reshape(-1, 1))
        num_mat = np.hstack(num_feats) if num_feats else np.zeros((len(df), 1))

        # ③ Genres one-hot
        all_genres = sorted({g for gl in df["genres_list"] for g in gl})
        genre_mat  = np.array([
            [1.0 if g in row else 0.0 for g in all_genres]
            for row in df["genres_list"]
        ])
        self._all_genres = all_genres

        # Concatenate sparse + dense features (convert to dense and then use hstack)
        import scipy.sparse as sp
        feature_matrix = sp.hstack([
            tfidf_mat,
            sp.csr_matrix(num_mat),
            sp.csr_matrix(genre_mat),
        ], format="csr")

        # ⑤ TruncatedSVD
        n_comp = min(self.n_components, feature_matrix.shape[1] - 1)
        print(f"[SVD] ② TruncatedSVD (n_components={n_comp})...")
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        latent_matrix = svd.fit_transform(feature_matrix)  # (n_movies, n_comp)
        latent_matrix = normalize(latent_matrix)            # L2 normalization
        self._svd           = svd
        self._latent_matrix = latent_matrix

        explained = svd.explained_variance_ratio_.sum()
        print(f"[SVD] Completed | movie count={len(df)} | explained variance ratio={explained:.2%}")

        # ⑥ 保存 index → movie info 映射
        self._df        = df.reset_index(drop=True)
        self._id_to_idx = {row["id"]: i for i, row in df.iterrows()}

        return self

    def recommend(self, movie_id=None, movie_title: str = None,
                  top_k: int = 10) -> tuple:

        idx = self._resolve_index(movie_id, movie_title)
        if idx is None:
            return None, pd.DataFrame()

        query_vec = self._latent_matrix[idx].reshape(1, -1)
        sims      = cosine_similarity(query_vec, self._latent_matrix)[0]
        sorted_idx = np.argsort(sims)[::-1]

        results = []
        for i in sorted_idx:
            if i == idx:
                continue
            row = self._df.iloc[i]
            results.append({
                "id":             row["id"],
                "title":          row.get("title", ""),
                "vote_average":   row.get("vote_average", None),
                "genres_list":    row.get("genres_list", []),
                "svd_similarity": round(float(sims[i]), 4),
            })
            if len(results) >= top_k:
                break

        matched_row = self._df.iloc[idx]
        return matched_row, pd.DataFrame(results)

    def recommend_top_global(self, top_k: int = 10,
                             genre_filter: str = None) -> pd.DataFrame:
        """
        SVD Global Top-K: Use L2 norm as proxy metric for overall quality.
        """
        norms = np.linalg.norm(self._latent_matrix, axis=1)
        df    = self._df.copy()
        df["svd_score"] = norms
        df["svd_score"] = minmax_scale(df["svd_score"].values)

        if genre_filter:
            df = df[df["genres_list"].apply(lambda g: genre_filter in g)]

        return df.nlargest(top_k, "svd_score")[[
            "id", "title", "vote_average", "svd_score", "genres_list"
        ]].reset_index(drop=True)

    def _resolve_index(self, movie_id=None, movie_title: str = None):
        if movie_id is not None and movie_id in self._id_to_idx:
            return self._id_to_idx[movie_id]
        if movie_title:
            q = movie_title.strip().lower()
            # Exact match
            for i, row in self._df.iterrows():
                if str(row.get("title", "")).lower() == q:
                    return i
            # fuzzy match
            for i, row in self._df.iterrows():
                if q in str(row.get("title", "")).lower():
                    return i
        return None


# ═══════════════════════════════════════════════════════════════
# 5. Sentiment-enhanced RatingRecommender
#    Emotional score + existing ComplexRatingRecommender features
# ═══════════════════════════════════════════════════════════════

class SentimentRatingRecommender:
    """
    Add VADER sentiment scores to the ComplexRatingRecommender:

        final_score = α * sentiment_score + (1 - α) * complex_score
    """

    def __init__(self, alpha: float = 0.3,
                 corr_threshold: float = 0.05,
                 vif_threshold:  float = 10.0):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must in [0, 1]")
        self.alpha = alpha
        self._complex = ComplexRatingRecommender(
            corr_threshold=corr_threshold,
            vif_threshold=vif_threshold,
        )
        self._sentiment = SentimentAnalyzer()

    def fit(self, train_df: pd.DataFrame) -> "SentimentRatingRecommender":
        # Step 1: sentiment analysis
        sentiment_df = self._sentiment.fit_transform(
            train_df, text_col="clean_overview", id_col="id"
        )

        # Step 2: Merge the emotional scores into the training set
        train_with_sent = train_df.merge(
            sentiment_df[["id", "sentiment_score"]],
            on="id", how="left"
        )
        train_with_sent["sentiment_score"] = (
            train_with_sent["sentiment_score"].fillna(0.5)
        )

        # Step 3: ComplexRatingRecommender
        self._complex.fit(train_with_sent)

        # Step 4: Combine → final_score
        df_result = self._complex.df_.copy()

        # Map the sentiment scores to the result DataFrame
        sent_map = sentiment_df.set_index("id")["sentiment_score"]
        df_result["sentiment_score"] = df_result.index.map(sent_map).fillna(0.5)
        df_result["sentiment_score_norm"] = minmax_scale(
            df_result["sentiment_score"].values)

        df_result["final_score"] = (
            self.alpha * df_result["sentiment_score_norm"]
            + (1 - self.alpha) * df_result["normalized_score"]
        )
        df_result["final_score"] = minmax_scale(df_result["final_score"].values)

        self.df_     = df_result
        self.scores_ = df_result["final_score"]

        print(f"\n[SentimentRating] α={self.alpha} | "
              f"情感权重={self.alpha:.0%} | rating weight={1-self.alpha:.0%}")
        print(f"[SentimentRating] 训练完成 | 有效电影={len(df_result)}")
        return self

    def recommend(self, top_k: int = 10,
                  genre_filter: str = None,
                  exclude_ids: list = None) -> pd.DataFrame:
        df = self.df_.copy()
        if exclude_ids:
            df = df[~df.index.isin(exclude_ids)]
        if genre_filter:
            df = df[df["genres_list"].apply(lambda g: genre_filter in g)]
        cols = ["title", "vote_average", "normalized_score",
                "sentiment_score", "final_score",
                "release_date", "genres_list"]
        cols = [c for c in cols if c in df.columns]
        return df.nlargest(top_k, "final_score")[cols].reset_index()

    def score(self, movie_id) -> float:
        return float(self.scores_.get(movie_id, 0.0))


# ═══════════════════════════════════════════════════════════════
# 6. SBERT Movie Recommender
# ═══════════════════════════════════════════════════════════════

class SBERTMovieRecommender:
    def __init__(self, csv_path=DATA_PATH, pkl_path=SBERT_PKL_PATH):
        self.csv_path  = Path(csv_path)
        self.pkl_path  = Path(pkl_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"cannot find CSV: {self.csv_path}")
        if not self.pkl_path.exists():
            raise FileNotFoundError(f"cannor find PKL: {self.pkl_path}")

        self.movies = pd.read_csv(self.csv_path, low_memory=False).reset_index(drop=True)
        for col in ("title", "imdb_id"):
            if col in self.movies.columns:
                self.movies[col] = self.movies[col].astype(str)

        with open(self.pkl_path, "rb") as f:
            obj = pickle.load(f)
        self.similarity = self._extract_similarity(obj)

        if len(self.movies) != len(self.similarity):
            print("[Warning] The number of CSV rows does not match the number of similarity rows. The recommended results may be out of alignment.")

    @staticmethod
    def _extract_similarity(obj):
        if isinstance(obj, dict):
            for key in ("similarity", "similarity_matrix",
                        "cosine_sim", "cosine_similarity", "matrix"):
                if key in obj:
                    return obj[key]
            raise KeyError(f"PKL dict cannot find similarity。keys={list(obj.keys())}")
        return obj

    def find_movie_index(self, query):
        query = str(query).strip()
        if not query:
            return None, None
        if "imdb_id" in self.movies.columns:
            m = self.movies[self.movies["imdb_id"] == query]
            if not m.empty:
                idx = m.index[0]; return idx, self.movies.iloc[idx]
        if "title" in self.movies.columns:
            m = self.movies[self.movies["title"].str.lower() == query.lower()]
            if not m.empty:
                idx = m.index[0]; return idx, self.movies.iloc[idx]
            m = self.movies[self.movies["title"].str.lower().str.contains(
                query.lower(), na=False, regex=False)]
            if not m.empty:
                idx = m.index[0]; return idx, self.movies.iloc[idx]
        return None, None

    def recommend(self, query, top_k: int = 10):
        movie_index, matched = self.find_movie_index(query)
        if movie_index is None:
            return None, pd.DataFrame(columns=["title", "imdb_id", "similarity_score"])
        scores = sorted(enumerate(self.similarity[movie_index]),
                        key=lambda x: x[1], reverse=True)
        results = []
        for idx, sc in scores:
            if idx == movie_index or idx >= len(self.movies):
                continue
            row = self.movies.iloc[idx]
            results.append({"title":            row.get("title", ""),
                            "imdb_id":          row.get("imdb_id", ""),
                            "similarity_score": float(sc)})
            if len(results) >= top_k:
                break
        return matched, pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════
# 7. Rating Table generator
# ═══════════════════════════════════════════════════════════════

def build_rating_table(df: pd.DataFrame,
                       alpha: float = 0.3,
                       output_path: str | Path | None = RATING_TABLE_PATH,
                       quantile: float = 0.60) -> pd.DataFrame:
    """
    Generate front-end code rating table that can be directly used 

      bayesian_score = (v * R + m * C) / (v + m)
      rating = (1 - alpha) * rating_score + alpha * sentiment_score
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha in [0, 1]")

    required_cols = ["id", "title", "vote_average", "vote_count"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"generate rating table missing necessary fields: {missing}")

    table = df.copy()
    table["vote_average"] = pd.to_numeric(table["vote_average"], errors="coerce")
    table["vote_count"] = pd.to_numeric(table["vote_count"], errors="coerce").fillna(0)

    valid_votes = table.dropna(subset=["vote_average"]).copy()
    valid_votes = valid_votes[valid_votes["vote_count"] > 0]

    if valid_votes.empty:
        C = 0.0
        m = 1.0
    else:
        C = float(valid_votes["vote_average"].mean())
        m = float(valid_votes["vote_count"].quantile(quantile))
        if m <= 0:
            m = 1.0

    table["vote_average"] = table["vote_average"].fillna(C)
    v = table["vote_count"].values.astype(float)
    R = table["vote_average"].values.astype(float)
    table["bayesian_score"] = (v * R + m * C) / (v + m)
    table["rating_score"] = minmax_scale(table["bayesian_score"].values)

    # Sentiment Analysis: Firstly, read the "reviews_export.csv" file; if no file is found, return 0.5 automatically.
    sentiment_df = SentimentAnalyzer().fit_transform(table, id_col="id")
    sentiment_cols = [
        "id", "sentiment_compound", "sentiment_score",
        "sentiment_category", "review_count"
    ]
    sentiment_cols = [c for c in sentiment_cols if c in sentiment_df.columns]
    table = table.merge(sentiment_df[sentiment_cols], on="id", how="left")

    table["sentiment_score"] = table["sentiment_score"].fillna(0.5)
    if "sentiment_compound" not in table.columns:
        table["sentiment_compound"] = 0.0
    table["sentiment_compound"] = table["sentiment_compound"].fillna(0.0)
    if "sentiment_category" not in table.columns:
        table["sentiment_category"] = "neutral"
    table["sentiment_category"] = table["sentiment_category"].fillna("neutral")
    if "review_count" not in table.columns:
        table["review_count"] = 0
    table["review_count"] = table["review_count"].fillna(0).astype(int)

    # The final field for sorting the front end: rating。
    table["rating"] = (
        (1 - alpha) * table["rating_score"].astype(float)
        + alpha * table["sentiment_score"].astype(float)
    ).clip(0, 1)
    table["rating_10"] = (table["rating"] * 10).round(4)

    # genres_list Convert it into a string that is easier for the front-end to use
    if "genres_list" in table.columns:
        table["genres"] = table["genres_list"].apply(
            lambda x: "|".join(x) if isinstance(x, list) else str(x)
        )
    elif "genres" not in table.columns:
        table["genres"] = ""

    if "release_date" in table.columns:
        table["release_date"] = pd.to_datetime(
            table["release_date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")

    output_cols = [
        "id", "imdb_id", "title", "release_date", "genres",
        "vote_average", "vote_count", "popularity",
        "bayesian_score", "rating_score",
        "sentiment_compound", "sentiment_score", "sentiment_category", "review_count",
        "rating", "rating_10",
    ]
    output_cols = [c for c in output_cols if c in table.columns]
    rating_table = table[output_cols].copy()

    numeric_round_cols = [
        "vote_average", "popularity", "bayesian_score", "rating_score",
        "sentiment_compound", "sentiment_score", "rating", "rating_10"
    ]
    for col in numeric_round_cols:
        if col in rating_table.columns:
            rating_table[col] = pd.to_numeric(rating_table[col], errors="coerce").round(4)

    rating_table = rating_table.sort_values("rating", ascending=False).reset_index(drop=True)

    if output_path is not None:
        output_path = Path(output_path)
        rating_table.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"[RatingTable] saved: {output_path}")

    print(f"[RatingTable] Generation completed | Number of movies={len(rating_table)} | alpha={alpha}")
    print("[RatingTable] The front end can simply sort by rating in descending order.")
    return rating_table


# ═══════════════════════════════════════════════════════════════
# 7. Evaluation module
# ═══════════════════════════════════════════════════════════════

def evaluate(recommender, test_df: pd.DataFrame = None,
             top_k: int = 10,
             rating_threshold: float = 7.0) -> dict:

    recs = recommender.recommend(top_k=top_k)

    if recs is None or recs.empty:
        return {
            "top_k": top_k,
            "quality_threshold": rating_threshold,
            "precision@k": 0.0,
            "hit_count": 0,
            "rec_count": 0,
            "avg_vote_average": None,
        }

    recs = recs.copy()
    if "vote_average" not in recs.columns:
        return {
            "top_k": top_k,
            "quality_threshold": rating_threshold,
            "precision@k": None,
            "hit_count": None,
            "rec_count": len(recs),
            "avg_vote_average": None,
            "note": "The recommendation results do not have the ""vote_average"" column, so it is impossible to conduct a quality assessment.",
        }

    recs["vote_average"] = pd.to_numeric(recs["vote_average"], errors="coerce")
    valid = recs.dropna(subset=["vote_average"])
    hit_count = int((valid["vote_average"] >= rating_threshold).sum())
    rec_count = len(valid)
    precision = hit_count / rec_count if rec_count else 0.0
    avg_vote = float(valid["vote_average"].mean()) if rec_count else None

    return {
        "top_k": top_k,
        "quality_threshold": rating_threshold,
        "precision@k": round(precision, 4),
        "hit_count": hit_count,
        "rec_count": rec_count,
        "avg_vote_average": round(avg_vote, 4) if avg_vote is not None else None,
    }


# ═══════════════════════════════════════════════════════════════
# 8. main program
# ═══════════════════════════════════════════════════════════════

def run_rating_demo(df: pd.DataFrame, train_df: pd.DataFrame,
                    test_df: pd.DataFrame, top_k: int = 10):
    print("\n" + "=" * 60)
    print("【Simple RatingRecommender】")
    simple_rec = SimpleRatingRecommender(quantile=0.60).fit(train_df)
    print(f"\n▶ Top-{top_k} Global Recommendations:")
    print(simple_rec.recommend(top_k)[
        ["id", "title", "vote_average", "vote_count", "normalized_score"]
    ].to_string(index=False))
    print(f"\n[Eval - Simple]  {evaluate(simple_rec, test_df, top_k)}")

    print("\n" + "=" * 60)
    print("【Complex RatingRecommender】")
    complex_rec = ComplexRatingRecommender(
        corr_threshold=0.05, vif_threshold=10.0).fit(train_df)
    print(f"\n▶ Top-{top_k} Global Recommendations:")
    print(complex_rec.recommend(top_k)[
        ["id", "title", "vote_average", "popularity", "normalized_score"]
    ].to_string(index=False))
    print(f"\n[Eval - Complex] {evaluate(complex_rec, test_df, top_k)}")


def run_svd_demo(train_df: pd.DataFrame, top_k: int = 10):
    print("\n" + "=" * 60)
    print("【SVD Recommender（Collaborative Filtering + latent semantics）】")
    svd_rec = SVDRecommender(n_components=50, max_tfidf_features=5000).fit(train_df)

    print(f"\n▶ Top-{top_k} SVD Global Recommendations:")
    print(svd_rec.recommend_top_global(top_k).to_string(index=False))

    sample_title = train_df.iloc[0]["title"]
    print(f"\n▶ 与《{sample_title}》similar to Top-{top_k}:")
    _, recs = svd_rec.recommend(movie_title=sample_title, top_k=top_k)
    print(recs.to_string(index=False))


def run_sentiment_rating_demo(df: pd.DataFrame, top_k: int = 10):
    print("\n" + "=" * 60)
    print("【Build Rating Table（Rating + sentiment score）】")
    rating_table = build_rating_table(
        df,
        alpha=0.3,
        output_path=RATING_TABLE_PATH,
        quantile=0.60,
    )

    print(f"\n▶ Top-{top_k} Rating Table Recommendations:") 
    show_cols = [
        "id", "title", "vote_average", "vote_count",
        "rating_score", "sentiment_score", "rating", "rating_10"
    ]
    show_cols = [c for c in show_cols if c in rating_table.columns]
    print(rating_table.head(top_k)[show_cols].to_string(index=False))
    print(f"\n[Frontend] Use {RATING_TABLE_PATH.name} to sort by rating.")

def run_sbert_demo(top_k: int = 10):
    print("\n" + "=" * 60)
    print("【SBERT Movie Recommender】")
    print("Input imdb_id or movie title, output similar movie recommendations. Input q to exit.")

    try:
        sbert_rec = SBERTMovieRecommender()
    except FileNotFoundError as e:
        print(f"[Skip SBERT] {e}")
        return

    while True:
        query = input("\nInput imdb_id or movie title, input q to exit: ").strip()

        if query.lower() in {"q", "quit", "exit"}:
            print("Exit SBERT recommendations.")
            break

        if not query:
            print("Input cannot be empty. Please try again.")
            continue

        matched, results = sbert_rec.recommend(query, top_k=top_k)

        if matched is None or results.empty:
            print("No movie found. Please check title or imdb_id.")
            continue

        print("\nMatched movie:")
        print(f"  title   : {matched.get('title', '')}")
        print(f"  imdb_id : {matched.get('imdb_id', '')}")

        print(f"\n▶ Top-{top_k} SBERT Recommendations:")
        print(results.to_string(index=False))


def main():
    SPLIT_DATE = "2000-01-01"
    TOP_K      = 10

    print("=" * 60)
    print("Movie Recommender v2")
    print("=" * 60)
    print("1. Simple + Complex Rating")
    print("2. SVD Collaborative Filtering Recommendations")
    print("3. Build Rating Table (Rating + sentiment score)")
    print("4. SBERT Content Recommendations")
    print("5. Run All")

    choice = input("\nSelect mode [1-5] (default 5): ").strip() or "5"

    # loading
    df = load_and_clean(DATA_PATH)
    train_df, test_df = train_test_split_by_date(df, SPLIT_DATE)

    if choice in ("1", "5"):
        run_rating_demo(df, train_df, test_df, TOP_K)
    if choice in ("2", "5"):
        run_svd_demo(train_df, TOP_K)
    if choice in ("3", "5"):
        run_sentiment_rating_demo(df, TOP_K)
    if choice in ("4", "5"):
        run_sbert_demo(TOP_K)


if __name__ == "__main__":
    main()
