import pandas as pd
import pickle
import numpy as np
from collections import defaultdict
from svd_recommender import SVDMovieRecommender

# ============================================================
# ⚙️ 配置区
# ============================================================

RATINGS_PATH    = 'ratings_imdb.csv'
PKL_PATH_1      = 'tag_similarity_svd.pkl'
PKL_PATH_2      = 'SBERT_similarity_matrix.pkl'
MAPPING_PATH    = 'movie_index_mapping.csv'
LINKS_PATH      = 'links.csv'
SVD_MODEL_PATH  = 'movie_svd_model.pkl'
RATING_TABLE    = 'rating_table.csv'     # 情感分析生成的rating表

# 三重融合权重（枚举调参找到的最优值）
ALPHA_CONTENT   = 0.3   # Content-Based权重
BETA_SVD        = 0.5   # SVD权重
GAMMA_RATING    = 0.2   # 情感Rating权重
# 三者之和 = 1.06

# ============================================================
# 初始化：加载所有模型和数据（只在启动时加载一次）
# ============================================================

print("📦 初始化推荐系统...")

# 加载ratings数据
ratings = pd.read_csv(RATINGS_PATH)
ratings['imdbId'] = ratings['imdbId'].astype(str)

# 加载mapping和links
mapping = pd.read_csv(MAPPING_PATH)
id_col  = 'id' if 'id' in mapping.columns else '电影ID(id)'
idx_col = 'matrix_idx' if 'matrix_idx' in mapping.columns else '矩阵索引'

links = pd.read_csv(LINKS_PATH).dropna(subset=['imdbId', 'tmdbId'])
links['imdbId'] = links['imdbId'].astype(int).astype(str)
links['tmdbId'] = links['tmdbId'].astype(int).astype(str)

# 加载相似度矩阵并融合
with open(PKL_PATH_1, 'rb') as f:
    sim1 = pickle.load(f)
with open(PKL_PATH_2, 'rb') as f:
    sim2 = pickle.load(f)
combined_sim = 0.5 * sim1 + 0.5 * sim2  # tag和SBERT各50%融合
print(f"   Content-Based矩阵融合完成（形状: {combined_sim.shape}）")

# 加载SVD模型
with open(SVD_MODEL_PATH, 'rb') as f:
    svd_model = pickle.load(f)
print(f"   SVD模型加载完成（用户数: {len(svd_model.user_mapper)}）")

# 加载rating_table（情感分析评分）
rating_df = pd.read_csv(RATING_TABLE)
# imdbId → rating分（0-1范围）
imdb_to_rating = dict(zip(rating_df['imdb_id'], rating_df['rating']))
imdb_to_title = dict(zip(rating_df['imdb_id'], rating_df['title']))
print(f"   Rating Table加载完成（电影数: {len(imdb_to_rating)}）")

# 建立ID转换链
tmdb_to_idx   = dict(zip(mapping[id_col].astype(str), mapping[idx_col]))
tmdb_ids_list = list(mapping[id_col].astype(str))
imdb_to_tmdb  = dict(zip(links['imdbId'], links['tmdbId']))
tmdb_to_imdb  = dict(zip(links['tmdbId'], links['imdbId']))

imdb_to_idx = {}
for imdb_id, tmdb_id in imdb_to_tmdb.items():
    if tmdb_id in tmdb_to_idx:
        imdb_to_idx[imdb_id] = tmdb_to_idx[tmdb_id]

print(f"   ID转换链建立完成（覆盖电影数: {len(imdb_to_idx)}）")

# 构建用户历史字典
user_history = defaultdict(list)
for _, row in ratings.iterrows():
    user_history[str(row['userId'])].append((str(row['imdbId']), float(row['rating'])))

print("✅ 推荐系统初始化完成！\n")


# ============================================================
# 工具函数：rating重排序
# ============================================================

def rerank_with_rating(candidates):
    """
    对推荐候选列表用情感rating分重新排序
    
    Args:
        candidates: list of {'imdbId': str, 'rec_score': float}
        beta: rating分的权重（0=完全不考虑rating，1=完全按rating排）
    
    Returns:
        list of {'imdbId': str, 'rec_score': float, 
                 'rating_score': float, 'final_score': float}
    """
    # 归一化rec_score到0-1
    if not candidates:
        return []
    
    scores = [c['rec_score'] for c in candidates]
    max_s  = max(scores) if max(scores) > 0 else 1
    
    result = []
    for c in candidates:
        norm_rec    = c['rec_score'] / max_s
        rating_sc = imdb_to_rating.get( 'tt' + str(c['imdbId']).zfill(7),0.5)
        final_score = (ALPHA_CONTENT + BETA_SVD) * norm_rec + GAMMA_RATING * rating_sc
        result.append({
            'imdbId':       c['imdbId'],
            'title':        imdb_to_title.get('tt' + str(c['imdbId']).zfill(7), 'Unknown'),
            'rec_score':    round(norm_rec, 4),
            'rating_score': round(rating_sc, 4),
            'final_score':  round(final_score, 4)
        })
    
    return sorted(result, key=lambda x: x['final_score'], reverse=True)


# ============================================================
# 模式1：Content-Based（输入imdbId）
# ============================================================

def recommend_by_movie(imdb_id, top_n=10, use_rating=True):
    """
    输入一部电影的imdbId，返回最相似的电影列表
    适合：新用户，或「看了这部还想看什么」场景
    
    Args:
        imdb_id:    电影的imdbId（字符串，如 '111161'）
        top_n:      最终返回的推荐数量
        use_rating: 是否用情感rating分重排序
    
    Returns:
        list of {
            'imdbId': str,
            'rec_score': float,      # 相似度分数
            'rating_score': float,   # 情感评分分数（0-1）
            'final_score': float     # 最终综合分数
        }
    """
    # 步骤1：找相似电影
    imdb_id = str(imdb_id)
    if imdb_id not in imdb_to_idx:
        return f"❌ 找不到电影 {imdb_id}，请检查imdbId是否正确"

    idx       = imdb_to_idx[imdb_id]
    score_vec = combined_sim[idx].copy()
    score_vec[idx] = -1  # 排除自身

    # 步骤2：取top候选（多取一些，用于后续重排序）
    top_indices = np.argsort(score_vec)[::-1][:top_n * 2]
    candidates  = []
    for i in top_indices:
        if score_vec[i] <= 0:
            continue
        rec_imdb = tmdb_to_imdb.get(tmdb_ids_list[i])
        if rec_imdb:
            candidates.append({
                'imdbId':    rec_imdb,
                'rec_score': float(score_vec[i])
            })

    # 步骤3：用rating重排序（可选）
    if use_rating:
        result = rerank_with_rating(candidates)
    else:
        result = [{'imdbId': c['imdbId'],
                   'rec_score': round(c['rec_score'], 4),
                   'rating_score': imdb_to_rating.get('tt'+str(c['imdbId']).zfill(7), 0.5),
                   'final_score': round(c['rec_score'], 4)} for c in candidates]

    return result[:top_n]


# ============================================================
# 模式2：个性化Hybrid推荐（输入userId）
# ============================================================

def recommend_for_user(user_id, top_n=10, use_rating=True):
    """
    输入userId，返回个性化推荐列表（SVD + Content-Based + Rating融合）
    适合：有历史记录的老用户
    
    步骤：
        1. 拿到用户历史看过的电影
        2. SVD预测分（协同过滤）
        3. Content-Based相似度分（tag + SBERT）
        4. 加权融合（alpha=0.6 Content + 0.4 SVD）
        5. 用rating_table的rating分重新排序
    
    Args:
        user_id:    用户ID
        top_n:      最终返回的推荐数量
        use_rating: 是否用情感rating分重排序
    
    Returns:
        list of {
            'imdbId': str,
            'rec_score': float,      # 融合推荐分
            'rating_score': float,   # 情感评分分数（0-1）
            'final_score': float     # 最终综合分数
        }
    """
    user_id     = str(user_id)
    user_movies = user_history.get(user_id, [])

    # 步骤1：检查用户历史
    if not user_movies:
        return f"❌ 找不到用户 {user_id} 的历史记录"

    seen = {mid for mid, _ in user_movies}

    # 步骤2：Content-Based分数
    cb_scores = {}
    valid = [(mid, r) for mid, r in user_movies if mid in imdb_to_idx]
    if valid:
        score_vec  = np.zeros(len(tmdb_ids_list))
        weight_sum = 0
        for mid, rating in valid:
            score_vec += combined_sim[imdb_to_idx[mid]] * rating
            weight_sum += rating
        if weight_sum > 0:
            score_vec /= weight_sum
        # 归一化
        max_cb = score_vec.max()
        if max_cb > 0:
            score_vec /= max_cb
        for i, score in enumerate(score_vec):
            if score > 0:
                rec_imdb = tmdb_to_imdb.get(tmdb_ids_list[i])
                if rec_imdb and rec_imdb not in seen:
                    cb_scores[rec_imdb] = float(score)

    # 步骤3：SVD分数
    svd_scores = {}
    recs = svd_model.recommend(user_id, num_recommendations=top_n * 3)
    if not isinstance(recs, str) and recs:
        max_svd = max(score for _, score in recs) if recs else 1
        if max_svd > 0:
            for imdb_id, score in recs:
                if imdb_id not in seen:
                    svd_scores[imdb_id] = score / max_svd

    # 步骤4：加权融合
    all_movies    = set(cb_scores.keys()) | set(svd_scores.keys())
    hybrid_scores = {}
    for mid in all_movies:
        cb  = cb_scores.get(mid, 0)
        svd = svd_scores.get(mid, 0)
        hybrid_scores[mid] = ALPHA_CONTENT * cb + BETA_SVD * svd

    # 转成候选列表
    candidates = [
        {'imdbId': mid, 'rec_score': score}
        for mid, score in hybrid_scores.items()
    ]

    # 步骤5：用rating重排序（可选）
    if use_rating:
        result = rerank_with_rating(candidates)
    else:
        result = sorted(
            [{'imdbId': c['imdbId'],
              'rec_score': round(c['rec_score'], 4),
              'rating_score': imdb_to_rating.get('tt'+str(c['imdbId']).zfill(7), 0.5),
              'final_score': round(c['rec_score'], 4)} for c in candidates],
            key=lambda x: x['final_score'], reverse=True
        )

    return result[:top_n]


# ============================================================
# 测试
# ============================================================

if __name__ == '__main__':
    print("=" * 50)
    print("=== 模式1：Content-Based（输入imdbId）===")
    print("=" * 50)
    result = recommend_by_movie('111161', top_n=5)  # 肖申克的救赎
    if isinstance(result, str):
        print(result)
    else:
        for r in result:
            print(f"   imdbId: {r['imdbId']:<12} | "
                  f"相似度: {r['rec_score']:.4f} | "
                  f"情感评分: {r['rating_score']:.4f} | "
                  f"综合分: {r['final_score']:.4f}")

    print()
    print("=" * 50)
    print("=== 模式2：个性化推荐（输入userId）===")
    print("=" * 50)
    sample_user = ratings['userId'].iloc[0]
    result = recommend_for_user(sample_user, top_n=5)
    if isinstance(result, str):
        print(result)
    else:
        for r in result:
            print(f"   imdbId: {r['imdbId']:<12} | "
                  f"推荐分: {r['rec_score']:.4f} | "
                  f"情感评分: {r['rating_score']:.4f} | "
                  f"综合分: {r['final_score']:.4f}")
            
if __name__ == '__main__':
    # 随便找一个有历史记录的用户
    sample_user = ratings['userId'].iloc[100]
    print(f"测试用户ID: {sample_user}")
    
    result = recommend_for_user(sample_user, top_n=10)
    if isinstance(result, str):
        print(result)
    else:
        print(f"\nTop 10 Movie Recommendations for User {sample_user}:")

        for i, r in enumerate(result, 1):
            print(
                f"{i:2d}. "
                f"{r['title']:<55} | "
                f"IMDb ID: tt{str(r['imdbId']).zfill(7)} | "
                f"Recommendation Score: {r['rec_score']:.4f} | "
                f"Sentiment Score: {r['rating_score']:.4f} | "
                f"Final Score: {r['final_score']:.4f}"
            )