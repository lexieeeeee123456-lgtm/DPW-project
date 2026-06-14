"""
电影推荐系统 - SVD协同过滤评估
加载训练好的SVD模型，评估HR@K指标
"""

import pandas as pd
import numpy as np
import pickle
from collections import defaultdict
from svd_recommender import SVDMovieRecommender

# ============================================================
# ⚙️ 配置区
# ============================================================

RATINGS_PATH   = 'ratings_imdb.csv'
LINKS_PATH     = 'links.csv'
SVD_MODEL_PATH = 'movie_svd_model.pkl'

K_LIST     = [5, 10, 20]
MIN_RATING = 3.5
SPLIT_DATE = '2006-07-19'  # 和其他方法保持一致！

# ============================================================
# 1. 加载数据
# ============================================================

print("📦 加载数据...")
ratings = pd.read_csv(RATINGS_PATH)
ratings['imdbId'] = ratings['imdbId'].astype(str)
ratings['date'] = pd.to_datetime(ratings['timestamp'], unit='s')

# 先按时间拆分，再对训练集采样
split_ts = int(pd.Timestamp(SPLIT_DATE).timestamp())
train_all = ratings[ratings['timestamp'] <= split_ts]
test_all  = ratings[ratings['timestamp'] >  split_ts]
train_sample = train_all.sample(frac=0.05, random_state=42)
ratings = pd.concat([train_sample, test_all])

print(f"   训练集采样条数: {len(train_sample)}")
print(f"   测试集条数:     {len(test_all)}")

# ============================================================
# 2. 加载SVD模型
# ============================================================

print("\n📦 加载SVD模型...")
with open(SVD_MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
print(f"   模型用户数: {len(model.user_mapper)}")
print(f"   模型电影数: {len(model.movie_mapper)}")

# ============================================================
# 3. 按时间点拆分（和其他方法一致）
# ============================================================

print(f"\n📊 按 {SPLIT_DATE} 拆分数据集...")
split_ts = int(pd.Timestamp(SPLIT_DATE).timestamp())

train = ratings[ratings['timestamp'] <= split_ts]
test  = ratings[ratings['timestamp'] >  split_ts]

valid_users = set(train['userId']) & set(test['userId'])
test = test[test['userId'].isin(valid_users)]

print(f"   有效用户数: {len(valid_users)}")
print(f"   测试集条数: {len(test)}")

# ============================================================
# 4. 构建测试字典
# ============================================================

test_dict = defaultdict(set)
for _, row in test.iterrows():
    if row['rating'] >= MIN_RATING:
        test_dict[row['userId']].add(row['imdbId'])

# ============================================================
# 5. 评估
# ============================================================

print(f"\n🚀 开始评估（k={K_LIST}）...")

results = []
skipped = 0

sample_user = list(valid_users)[:1][0]
print("测试集imdbId样例:", list(test_dict.get(sample_user, set()))[:3])
recs = model.recommend(str(sample_user), num_recommendations=5)
print("推荐imdbId样例:", [imdb_id for imdb_id, _ in recs] if not isinstance(recs, str) else recs)

for uid in valid_users:
    relevant = test_dict.get(uid, set())
    if not relevant:
        skipped += 1
        continue

    # 调用SVD模型推荐
    recs = model.recommend(str(uid), num_recommendations=max(K_LIST))

    if isinstance(recs, str):
        skipped += 1
        continue

    rec_ids = [imdb_id for imdb_id, _ in recs]

    row = {'userId': uid, 'n_relevant': len(relevant)}
    for k in K_LIST:
        rec_k = set(rec_ids[:k])
        hit   = rec_k & relevant
        row[f'precision@{k}'] = len(hit) / k
        row[f'recall@{k}']    = len(hit) / len(relevant)
        row[f'hit@{k}']       = 1.0 if hit else 0.0
    results.append(row)

results_df = pd.DataFrame(results)

print(f"   评估用户数: {len(results_df)}, 跳过: {skipped}")
print(f"\n📈 SVD评估结果:")
print(f"   {'K':<5} {'Precision':>10} {'Recall':>10} {'HitRate':>10}")
print(f"   {'-'*38}")
for k in K_LIST:
    p = results_df[f'precision@{k}'].mean()
    r = results_df[f'recall@{k}'].mean()
    h = results_df[f'hit@{k}'].mean()
    print(f"   K={k:<3} {p:>10.4f} {r:>10.4f} {h:>10.4f}")

# ============================================================
# 6. 保存结果
# ============================================================

results_df.to_csv('svd_eval_results.csv', index=False)
print(f"\n✅ 结果已保存: svd_eval_results.csv")
