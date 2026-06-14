import pandas as pd
import numpy as np
from collections import defaultdict

RATINGS_PATH = 'ratings_imdb.csv'
LINKS_PATH   = 'links.csv'
K_LIST       = [5, 10, 20]
MIN_RATING   = 3.5
SPLIT_DATE   = '2006-07-19'

print("Loading data...")
ratings = pd.read_csv(RATINGS_PATH)
print(ratings.columns.tolist())
print(ratings.head(3))
ratings['date'] = pd.to_datetime(ratings['timestamp'], unit='s')

split_ts = int(pd.Timestamp(SPLIT_DATE).timestamp())
train = ratings[ratings['timestamp'] <= split_ts]
test  = ratings[ratings['timestamp'] >  split_ts]

valid_users = set(train['userId']) & set(test['userId'])
test = test[test['userId'].isin(valid_users)]

# all movie pools
all_movies = list(ratings['imdbId'].unique())

# Build a test dictionary
test_dict = defaultdict(set)
for _, row in test.iterrows():
    if row['rating'] >= MIN_RATING:
        test_dict[row['userId']].add(row['imdbId'])

# Build a test dictionary, excluding what has already been seen
train_dict = defaultdict(set)
for _, row in train.iterrows():
    train_dict[row['userId']].add(row['imdbId'])

print(f"Effective user count: {len(valid_users)}")
print(f"\nStart evaluating Random recommendation...")

np.random.seed(42)
results = []
skipped = 0

for uid in valid_users:
    relevant = test_dict.get(uid, set())
    if not relevant:
        skipped += 1
        continue

    seen     = train_dict.get(uid, set())
    pool     = [m for m in all_movies if m not in seen]
    recs     = list(np.random.choice(pool, size=max(K_LIST), replace=False))

    row = {'userId': uid}
    for k in K_LIST:
        rec_k = set(recs[:k])
        hit   = rec_k & relevant
        row[f'precision@{k}'] = len(hit) / k
        row[f'recall@{k}']    = len(hit) / len(relevant)
        row[f'hit@{k}']       = 1.0 if hit else 0.0
    results.append(row)

results_df = pd.DataFrame(results)
print(f"   Count of users evaluated: {len(results_df)}, skip: {skipped}")
print(f"\nRandom evaluation result:")
print(f"   {'K':<5} {'Precision':>10} {'Recall':>10} {'HitRate':>10}")
print(f"   {'-'*38}")
for k in K_LIST:
    p = results_df[f'precision@{k}'].mean()
    r = results_df[f'recall@{k}'].mean()
    h = results_df[f'hit@{k}'].mean()
    print(f"   K={k:<3} {p:>10.4f} {r:>10.4f} {h:>10.4f}")

results_df.to_csv('random_eval_results.csv', index=False)
print(f"\nResult saved: random_eval_results.csv")