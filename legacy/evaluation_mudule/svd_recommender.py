import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
import pickle
import os

class SVDMovieRecommender:
    def __init__(self, n_factors=50):
        self.K = n_factors
        self.user_mapper = None
        self.movie_mapper = None
        self.user_inv_mapper = None
        self.movie_inv_mapper = None
        self.R = None
        self.all_user_predicted_ratings = None

    def _prepare_data(self, data_df):
        # For movies, use ratings directly, no log transformation needed
        data_df = data_df[data_df['rating'] > 0]
        data_df['userId']  = data_df['userId'].astype(str).astype('category')
        data_df['movieId'] = data_df['movieId'].astype(str).astype('category')

        self.user_mapper     = {u: i for i, u in enumerate(data_df['userId'].cat.categories)}
        self.movie_mapper    = {m: i for i, m in enumerate(data_df['movieId'].cat.categories)}
        self.user_inv_mapper  = {i: u for u, i in self.user_mapper.items()}
        self.movie_inv_mapper = {i: m for m, i in self.movie_mapper.items()}

        data_df['user_index']  = data_df['userId'].cat.codes
        data_df['movie_index'] = data_df['movieId'].cat.codes

        return data_df

    def fit(self, ratings_path, links_path):
        print("📦 Loading data...")
        data_df = pd.read_csv(ratings_path)
        data_df['timestamp'] = pd.to_datetime(data_df['timestamp'], unit='s')

        # Use links.csv to convert movieId to imdbId
        links = pd.read_csv(links_path).dropna(subset=['imdbId'])
        links['imdbId'] = links['imdbId'].astype(int).astype(str)
        ml_to_imdb = dict(zip(links['movieId'].astype(str), links['imdbId']))
        data_df['movieId'] = data_df['movieId'].astype(str).map(ml_to_imdb)
        data_df = data_df.dropna(subset=['movieId'])

        # Use only data within the training set's time range
        split_ts = pd.Timestamp('2006-07-19')
        data_df  = data_df[data_df['timestamp'] <= split_ts]
        data_df  = data_df.sample(frac=0.05, random_state=42)
        print(f"   Number of samples after sampling: {len(data_df)}")

        data_df = self._prepare_data(data_df)
        print(f"   Number of users: {len(self.user_mapper)}, Number of movies: {len(self.movie_mapper)}")

        self.R = csr_matrix((
            data_df['rating'],
            (data_df['user_index'], data_df['movie_index'])
        ))

        print("🔧 Performing SVD matrix factorization (may take a few minutes)...")
        U, sigma, Vt = svds(self.R, k=self.K)
        sigma = np.diag(sigma)
        self.all_user_predicted_ratings = np.dot(np.dot(U, sigma), Vt)
        print("✅ Training complete!")

    def recommend(self, user_id, num_recommendations=10):
        user_id = str(user_id)
        if user_id not in self.user_mapper:
            return f"userId {user_id} not in training set"

        user_index = self.user_mapper[user_id]
        predicted  = self.all_user_predicted_ratings[user_index].copy()

        # Exclude already seen movies
        seen_indices = self.R[user_index, :].nonzero()[1]
        predicted[seen_indices] = -np.inf

        top_indices = predicted.argsort()[::-1][:num_recommendations]
        return [(self.movie_inv_mapper[i], predicted[i]) for i in top_indices]

    def save_model(self, filename='movie_svd_model.pkl'):
        with open(filename, 'wb') as f:
            pickle.dump(self, f)
        print(f"✅ Model saved: {filename}")


def load_model(filename='movie_svd_model.pkl'):
    if not os.path.exists(filename):
        print(f"❌ File not found: {filename}")
        return None
    with open(filename, 'rb') as f:
        model = pickle.load(f)
    print(f"✅ Model loaded successfully: {filename}")
    return model


# ============================================================
# Main Process
# ============================================================
if __name__ == '__main__':
    RATINGS_PATH = 'ratings.csv'
    LINKS_PATH   = 'links.csv'

    recommender = SVDMovieRecommender(n_factors=50)
    recommender.fit(RATINGS_PATH, LINKS_PATH)
    recommender.save_model('movie_svd_model.pkl')

    # Test
    loaded = load_model('movie_svd_model.pkl')
    if loaded:
        test_df  = pd.read_csv(RATINGS_PATH)
        test_uid = str(test_df['userId'].sample(1).iloc[0])
        print(f"\n🎬 Recommendations for user {test_uid}:")
        recs = loaded.recommend(test_uid, num_recommendations=5)
        if isinstance(recs, str):
            print(recs)
        else:
            for imdb_id, score in recs:
                print(f"   imdbId: {imdb_id} | Predicted rating: {score:.4f}")