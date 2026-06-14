"""
电影推荐系统 - 三重融合权重枚举评估
枚举 Content-Based (alpha) + SVD (beta) 的最优权重组合
条件：alpha + beta <= 0.9（保证rating至少占10%）
"""

import pandas as pd
import pickle
import numpy as np
from collections import defaultdict
from svd_recommender import SVDMovieRecommender

# ============================================================
# ⚙️ 配置区
# ============================================================

RATINGS_PATH   = 'ratings_imdb.csv'
PKL_PATH_1     = 'tag_similarity_svd.pkl'
PKL_PATH_2     = 'SBERT_similarity_matrix.pkl'
MAPPING_PATH   = 'movie_index_mapping.csv'
LINKS_PATH     = 'links.csv'
SVD_MODEL_PATH = 'movie_svd_model.pkl'

TOP_N      = 20
K_LIST     = [5, 10, 20]
MIN_RATING = 3.5
SPLIT_DATE = '2006-07-19'

# 枚举的权重候选
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]  # Content-Based权重
BETAS  = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]  # SVD权重
# Rating权重 = 1 - alpha - beta（自动计算）

# ============================================================
# 1. 加载数据
# ============================================================

print("📦 加载数据...")
ratings = pd.read_csv(RATINGS_PATH)
ratings['imdbId'] = ratings['imdbId'].astype(str)
ratings['date'] = pd.to_datetime(ratings['timestamp'], unit='s')

mapping = pd.read_csv(MAPPING_PATH)
id_col  = 'id' if 'id' in mapping.columns else '电影ID(id)'
idx_col = 'matrix_idx' if 'matrix_idx' in mapping.columns else '矩阵索引'

links = pd.read_csv(LINKS_PATH).dropna(subset=['imdbId', 'tmdbId'])
links['imdbId'] = links['imdbId'].astype(int).astype(str)
links['tmdbId'] = links['tmdbId'].astype(int).astype(str)

print("📦 加载pkl矩阵...")
with open(PKL_PATH_1, 'rb') as f:
    sim1 = pickle.load(f)
with open(PKL_PATH_2, 'rb') as f:
    sim2 = pickle.load(f)
# 先用各50%融合两个相似度矩阵（之前找到的最优）
combined_sim = 0.5 * sim1 + 0.5 * sim2
print(f"   矩阵形状: {combined_sim.shape}")

print("📦 加载SVD模型...")
with open(SVD_MODEL_PATH, 'rb') as f:
    svd_model = pickle.load(f)
print(f"   SVD用户数: {len(svd_model.user_mapper)}")

# ============================================================
# 2. 建立ID转换链
# ============================================================

print("\n🔗 建立ID转换链...")
tmdb_to_idx   = dict(zip(mapping[id_col].astype(str), mapping[idx_col]))
tmdb_ids_list = list(mapping[id_col].astype(str))
imdb_to_tmdb  = dict(zip(links['imdbId'], links['tmdbId']))
tmdb_to_imdb  = dict(zip(links['tmdbId'], links['imdbId']))

imdb_to_idx = {}
for imdb_id, tmdb_id in imdb_to_tmdb.items():
    if tmdb_id in tmdb_to_idx:
        imdb_to_idx[imdb_id] = tmdb_to_idx[tmdb_id]

valid_ids = set(imdb_to_idx.keys())
ratings   = ratings[ratings['imdbId'].isin(valid_ids)]
print(f"   覆盖电影数: {len(valid_ids)}")

# ============================================================
# 3. 拆分数据集
# ============================================================

print(f"\n📊 按 {SPLIT_DATE} 拆分数据集...")
split_ts    = int(pd.Timestamp(SPLIT_DATE).timestamp())
train       = ratings[ratings['timestamp'] <= split_ts]
test        = ratings[ratings['timestamp'] >  split_ts]
valid_users = set(train['userId']) & set(test['userId'])
train       = train[train['userId'].isin(valid_users)]
test        = test[test['userId'].isin(valid_users)]
print(f"   有效用户数: {len(valid_users)}")
print(f"   训练集: {len(train)}, 测试集: {len(test)}")

train_dict = defaultdict(list)
for _, row in train.iterrows():
    train_dict[row['userId']].append((row['imdbId'], row['rating']))

test_dict = defaultdict(set)
for _, row in test.iterrows():
    if row['rating'] >= MIN_RATING:
        test_dict[row['userId']].add(row['imdbId'])

# ============================================================
# 4. 预计算每个用户的Content-Based分和SVD分（避免重复计算）
# ============================================================

print("\n⚡ 预计算各用户推荐分数（只算一次，加速枚举）...")

user_cb_scores  = {}  # userId → {imdbId: cb_score}
user_svd_scores = {}  # userId → {imdbId: svd_score}

for uid in valid_users:
    user_movies = train_dict[uid]
    seen        = {mid for mid, _ in user_movies}

    # Content-Based分
    cb = {}
    valid_movies = [(mid, r) for mid, r in user_movies if mid in imdb_to_idx]
    if valid_movies:
        score_vec  = np.zeros(len(tmdb_ids_list))
        weight_sum = 0
        for mid, r in valid_movies:
            score_vec += combined_sim[imdb_to_idx[mid]] * r
            weight_sum += r
        if weight_sum > 0:
            score_vec /= weight_sum
        max_cb = score_vec.max()
        if max_cb > 0:
            score_vec /= max_cb
        for i, score in enumerate(score_vec):
            if score > 0:
                rec_imdb = tmdb_to_imdb.get(tmdb_ids_list[i])
                if rec_imdb and rec_imdb not in seen:
                    cb[rec_imdb] = float(score)
    user_cb_scores[uid] = cb

    # SVD分
    svd = {}
    recs = svd_model.recommend(str(uid), num_recommendations=TOP_N * 3)
    if not isinstance(recs, str) and recs:
        max_svd = max(score for _, score in recs)
        if max_svd > 0:
            for imdb_id, score in recs:
                if imdb_id not in seen:
                    svd[imdb_id] = score / max_svd
    user_svd_scores[uid] = svd

print(f"   预计算完成！共 {len(valid_users)} 个用户")

# ============================================================
# 5. 枚举权重组合
# ============================================================

print(f"\n🔁 开始枚举权重组合...")
print(f"   Content-Based候选: {ALPHAS}")
print(f"   SVD候选: {BETAS}")
print(f"   条件：alpha + beta <= 0.9\n")

all_results = []

for alpha in ALPHAS:
    for beta in BETAS:
        gamma = round(1 - alpha - beta, 2)  # Rating权重
        if gamma < 0.1:  # 保证rating至少10%
            continue

        # 对每个用户计算融合推荐
        rows = []
        for uid in valid_users:
            relevant = test_dict.get(uid, set())
            if not relevant:
                continue

            cb_sc  = user_cb_scores[uid]
            svd_sc = user_svd_scores[uid]

            # 融合（注意：评估阶段不加rating分，rating分在接口里加）
            all_movies    = set(cb_sc.keys()) | set(svd_sc.keys())
            hybrid_scores = {}
            for mid in all_movies:
                hybrid_scores[mid] = (
                    alpha * cb_sc.get(mid, 0) +
                    beta  * svd_sc.get(mid, 0)
                )

            recs   = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
            rec_ids = [mid for mid, _ in recs]

            for k in K_LIST:
                rec_k = set(rec_ids[:k])
                hit   = rec_k & relevant
                rows.append({
                    'k':         k,
                    'precision': len(hit) / k,
                    'recall':    len(hit) / len(relevant),
                    'hit':       1.0 if hit else 0.0
                })

        df  = pd.DataFrame(rows)
        row = {
            'alpha': alpha,
            'beta':  beta,
            'gamma': gamma,
        }
        for k in K_LIST:
            row[f'precision@{k}'] = round(df[df['k']==k]['precision'].mean(), 4)
            row[f'recall@{k}']    = round(df[df['k']==k]['recall'].mean(), 4)
            row[f'hit@{k}']       = round(df[df['k']==k]['hit'].mean(), 4)
        all_results.append(row)

        print(f"   alpha={alpha} beta={beta} gamma={gamma} | "
              f"Hit@10={row['hit@10']:.4f} | "
              f"Hit@20={row['hit@20']:.4f}")

# ============================================================
# 6. 输出最优结果
# ============================================================

results_df = pd.DataFrame(all_results)
best_row   = results_df.loc[results_df['hit@10'].idxmax()]

print(f"\n{'='*55}")
print(f"🏆 最优权重组合（按Hit@10）:")
print(f"   Content-Based (alpha) = {best_row['alpha']}")
print(f"   SVD           (beta)  = {best_row['beta']}")
print(f"   Rating        (gamma) = {best_row['gamma']}")
print(f"{'='*55}")
for k in K_LIST:
    print(f"   K={k:<2} | "
          f"Precision={best_row[f'precision@{k}']} | "
          f"Recall={best_row[f'recall@{k}']} | "
          f"Hit={best_row[f'hit@{k}']}")

results_df.to_csv('triple_fusion_eval_results.csv', index=False)
print(f"\n✅ 完整结果已保存: triple_fusion_eval_results.csv")
print(f"   把最优的 alpha={best_row['alpha']}, beta={best_row['beta']}, gamma={best_row['gamma']}")
print(f"   填入 recommender_api_v2.py 的配置区就完成了！")
