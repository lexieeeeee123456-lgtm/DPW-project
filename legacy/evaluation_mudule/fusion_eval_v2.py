"""
movies recommendation system - Double matrix fusion + automatic parameter tuning
(using links.csv) MovieLens ID → TMDB ID → pkl
"""

import pandas as pd
import pickle
import numpy as np
from collections import defaultdict

# ============================================================
# Configuration area
# ============================================================

RATINGS_PATH  = 'ratings_imdb.csv'
PKL_PATH_1    = 'tag_similarity_svd.pkl'
PKL_PATH_2    = 'SBERT_similarity_matrix.pkl'
MAPPING_PATH  = 'movie_index_mapping.csv'
LINKS_PATH    = 'links.csv'

TOP_N         = 20
K_LIST        = [5, 10, 20]
MIN_RATING    = 3.5
ALPHAS        = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# ============================================================
# 1. Load data
# ============================================================

print("Loading data...")
ratings = pd.read_csv(RATINGS_PATH)
ratings['imdbId'] = ratings['imdbId'].astype(str)
ratings['date'] = pd.to_datetime(ratings['timestamp'], unit='s')

mapping = pd.read_csv(MAPPING_PATH)
id_col  = 'id' if 'id' in mapping.columns else 'movie ID(id)'
idx_col = 'matrix_idx' if 'matrix_idx' in mapping.columns else 'matrix index'

links = pd.read_csv(LINKS_PATH).dropna(subset=['imdbId', 'tmdbId'])
links['imdbId'] = links['imdbId'].astype(int).astype(str)
links['tmdbId'] = links['tmdbId'].astype(int).astype(str)

print("loading pkl matrix1...")
with open(PKL_PATH_1, 'rb') as f:
    sim1 = pickle.load(f)
print(f"   matrix1 shape: {sim1.shape}")

print("loading pkl matrix2...")
with open(PKL_PATH_2, 'rb') as f:
    sim2 = pickle.load(f)
print(f"   matrix2 shape: {sim2.shape}")

assert sim1.shape == sim2.shape, "The shapes of the two matrices are different, so they cannot be merged!"

# ============================================================
# 2. Establish an ID conversion chain
# ============================================================

print("\nEstablish an ID conversion chain: imdbId → tmdbId → matrix index...")

tmdb_to_idx = dict(zip(mapping[id_col].astype(str), mapping[idx_col]))
print("mapping id sample:", list(mapping[id_col])[:3])
print("links tmdbId sample:", list(links['tmdbId'])[:3])
tmdb_ids_list = list(mapping[id_col])
imdb_to_tmdb  = dict(zip(links['imdbId'], links['tmdbId']))
tmdb_to_imdb = dict(zip(links['tmdbId'], links['imdbId'])) 

print("links imdbId sample:", list(links['imdbId'])[:3])
print("ratings imdbId sample:", list(ratings['imdbId'])[:3])

imdb_to_idx = {}
for imdb_id, tmdb_id in imdb_to_tmdb.items():
    if tmdb_id in tmdb_to_idx:
        imdb_to_idx[imdb_id] = tmdb_to_idx[tmdb_id]

valid_ids = set(imdb_to_idx.keys())
ratings = ratings[ratings['imdbId'].isin(valid_ids)]
print(f"   The imdbId that can be mapped to the pkl matrix: {len(valid_ids)}")
print(f"   coverage: {len(valid_ids)/ratings['imdbId'].nunique():.1%}")
# ============================================================
# 3. Filtering + Splitting (counted only once)
# ============================================================

print("\nFilter the data...")
ratings_f = ratings.copy()
print(f"   Number of items after filtering: {len(ratings_f)}, Users number: {ratings_f['userId'].nunique()}")

print("\nSearch for the optimal splitting time point...")
ts_sorted  = ratings_f['timestamp'].sort_values()
candidates = np.linspace(ts_sorted.quantile(0.15), ts_sorted.quantile(0.85), 20).astype(int)
all_users  = set(ratings_f['userId'].unique())

best_ts, best_score = None, -1
for ts in candidates:
    train_u = set(ratings_f[ratings_f['timestamp'] <= ts]['userId'])
    test_u  = set(ratings_f[ratings_f['timestamp'] >  ts]['userId'])
    overlap = train_u & test_u
    t_size  = len(ratings_f[ratings_f['timestamp'] <= ts])
    e_size  = len(ratings_f[ratings_f['timestamp'] >  ts])
    balance = min(t_size, e_size) / max(t_size, e_size)
    score   = (len(overlap)/len(all_users)) * 0.6 + balance * 0.4
    if score > best_score:
        best_score, best_ts = score, ts

print(f"   Optimal Split Point: {pd.to_datetime(best_ts, unit='s').strftime('%Y-%m-%d')}")

train = ratings_f[ratings_f['timestamp'] <= best_ts]
test  = ratings_f[ratings_f['timestamp'] >  best_ts]
valid_users = set(train['userId']) & set(test['userId'])
train = train[train['userId'].isin(valid_users)]
test  = test[test['userId'].isin(valid_users)]
print(f"   Effective user count: {len(valid_users)}, training set: {len(train)}, testing set: {len(test)}")

train_dict = defaultdict(list)
for _, row in train.iterrows():
    train_dict[row['userId']].append((row['imdbId'], row['rating']))

test_dict = defaultdict(set)
for _, row in test.iterrows():
    if row['rating'] >= MIN_RATING:
        test_dict[row['userId']].add(row['imdbId'])

# ============================================================
# 4. Recommendation + Evaluation Function
# ============================================================

def recommend(user_movies, sim_matrix, top_n=TOP_N):
    valid = [(mid, r) for mid, r in user_movies if mid in imdb_to_idx]
    if not valid:
        return []
    score_vec  = np.zeros(len(tmdb_ids_list))
    weight_sum = 0
    for mid, rating in valid:
        score_vec += sim_matrix[imdb_to_idx[mid]] * rating
        weight_sum += rating
    if weight_sum > 0:
        score_vec /= weight_sum
    seen = {mid for mid, _ in user_movies}
    for mid in seen:
        if mid in imdb_to_idx:
            score_vec[imdb_to_idx[mid]] = -1
    top_idx = np.argsort(score_vec)[::-1][:top_n]
    result = []
    for i in top_idx:
        if score_vec[i] <= 0:
            continue
        tmdb_id = str(tmdb_ids_list[i])
        imdb_id = tmdb_to_imdb.get(tmdb_id)
        if imdb_id:
            result.append(imdb_id)
    return result

def evaluate(sim_matrix):
    rows = []
    for uid in valid_users:
        relevant = test_dict.get(uid, set())
        if not relevant:
            continue
        recs = recommend(train_dict[uid], sim_matrix)
        for k in K_LIST:
            rec_k = set(recs[:k])
            hit   = rec_k & relevant
            rows.append({
                'k':         k,
                'precision': len(hit) / k,
                'recall':    len(hit) / len(relevant),
                'hit':       1.0 if hit else 0.0
            })
    df = pd.DataFrame(rows)
    return {k: {
        'precision': df[df['k']==k]['precision'].mean(),
        'recall':    df[df['k']==k]['recall'].mean(),
        'hit':       df[df['k']==k]['hit'].mean()
    } for k in K_LIST}

# ============================================================
# 5. Enumerate all alphas
# ============================================================

print(f"\nStart enumerating alpha（Total: {len(ALPHAS)}）...")
print(f"   alpha=1.0 → Completely using matrices1（tag_onehot）")
print(f"   alpha=0.0 → Completely using matrices2（SBERT）\n")

all_results = []

for alpha in ALPHAS:
    combined = alpha * sim1 + (1 - alpha) * sim2
    metrics  = evaluate(combined)

    row = {'alpha': alpha}
    for k in K_LIST:
        row[f'precision@{k}'] = round(metrics[k]['precision'], 4)
        row[f'recall@{k}']    = round(metrics[k]['recall'], 4)
        row[f'hit@{k}']       = round(metrics[k]['hit'], 4)
    all_results.append(row)

    print(f"   alpha={alpha:.1f} | "
          f"P@5={row['precision@5']:.4f} | "
          f"R@5={row['recall@5']:.4f} | "
          f"Hit@5={row['hit@5']:.4f} | "
          f"P@10={row['precision@10']:.4f} | "
          f"Hit@20={row['hit@20']:.4f}")

# ============================================================
# 6. Output the optimal result
# ============================================================

results_df = pd.DataFrame(all_results)
best_row   = results_df.loc[results_df['precision@10'].idxmax()]

print(f"\n{'='*50}")
print(f"optimal alpha = {best_row['alpha']}")
print(f"   matrix1（{PKL_PATH_1}）weight: {best_row['alpha']:.1f}")
print(f"   matrix2（{PKL_PATH_2}）weight: {1-best_row['alpha']:.1f}")
print(f"{'='*50}")
for k in K_LIST:
    print(f"   K={k:<2} | Precision={best_row[f'precision@{k}']} | "
          f"Recall={best_row[f'recall@{k}']} | Hit={best_row[f'hit@{k}']}")

results_df.to_csv('alpha_tuning_results.csv', index=False)
print(f"\nThe complete result has been saved: alpha_tuning_results.csv")
