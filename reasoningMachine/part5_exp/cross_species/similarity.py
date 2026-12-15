"""
B 矩阵相似度分析: usage Jaccard + polarity 矩阵, 共享规则对, 谓词分布统计.

新函数:
    compute_gate_similarity(B_m, B_h)       — usage + polarity 相似度矩阵
    find_shared_rule_pairs(sim, threshold)  — 高相似度规则对
    compute_predicate_distribution(B, names) — 每个谓词的使用频率

保留旧函数 (向后兼容):
    compute_rule_similarity
    compute_rule_similarity_matrix
    classify_shared_vs_specific
"""

import numpy as np
import torch


def compute_gate_similarity(B_m: torch.Tensor, B_h: torch.Tensor):
    """
    计算两个物种 B 矩阵之间的两种相似度.

    usage_sim (Jaccard 式): 仅考虑谓词是否被使用, 忽略极性.
        usage_sim[i,j] = |{k: B_m[i,k]≠0 ∧ B_h[j,k]≠0}| / K

    polarity_sim (完整极性): 考虑极性符号.
        polarity_sim[i,j] = Σ_k B_m[i,k]·B_h[j,k] / K ∈ [-1, 1]
        +1 = 完全一致, -1 = 完全相反, 0 = 正交

    Args:
        B_m: (R_m, K) int tensor, 猴子的 B 矩阵.
        B_h: (R_h, K) int tensor, 人类的 B 矩阵.

    Returns:
        usage_sim:    (R_m, R_h) ndarray, 谓词使用 Jaccard 相似度 [0, 1].
        polarity_sim: (R_m, R_h) ndarray, 完整极性相似度 [-1, 1].
    """
    K = B_m.shape[1]
    # 使用矩阵: 是否被使用 (忽略极性)
    usage_m = (B_m != 0).float()  # (R_m, K) bool → float
    usage_h = (B_h != 0).float()  # (R_h, K)
    usage_sim = (usage_m @ usage_h.T) / K  # (R_m, R_h)

    # 极性相似度: 符号敏感的共现
    polarity_sim = (B_m.float() @ B_h.float().T) / K  # (R_m, R_h)

    return usage_sim.cpu().numpy(), polarity_sim.cpu().numpy()


def find_shared_rule_pairs(sim_matrix: np.ndarray, threshold: float = 0.7):
    """
    在相似度矩阵中找出高于阈值的规则对, 按相似度降序排列.

    Args:
        sim_matrix: (R_m, R_h) ndarray, 相似度矩阵.
        threshold:  相似度阈值, 高于此值视为"共享".

    Returns:
        list[tuple[int, int, float]]:
            [(m_idx, h_idx, sim_score), ...], 按 sim_score 降序.
    """
    R_m, R_h = sim_matrix.shape
    pairs = []
    for i in range(R_m):
        for j in range(R_h):
            s = sim_matrix[i, j]
            if s > threshold:
                pairs.append((i, j, float(s)))
    pairs.sort(key=lambda x: -x[2])
    return pairs


def compute_predicate_distribution(B: torch.Tensor, predicate_names=None):
    """
    统计每个谓词在物种内的使用频率和极性分布.

    对每个谓词 k (列), 计算:
        frequency: 即该謂詞被使用的规则比例 (B≠0 的行百分比)
        pos_freq:  肯定使用 B=+1 的比例
        neg_freq:  否定使用 B=-1 的比例

    Args:
        B:              (R, K) int tensor, 某物种的 B 矩阵.
        predicate_names: list[str] | None, 长度 K 的谓词名称.

    Returns:
        dict[str, dict]: {pred_name: {"frequency": float, "pos_freq": float, "neg_freq": float}}
    """
    K = B.shape[1]
    usage = (B != 0).float().mean(dim=0)   # (K,)
    pos = (B == 1).float().mean(dim=0)      # (K,)
    neg = (B == -1).float().mean(dim=0)     # (K,)

    result = {}
    for k in range(K):
        name = (predicate_names[k]
                if predicate_names and k < len(predicate_names)
                else f"P{k}")
        result[name] = {
            "frequency": float(usage[k]),
            "pos_freq": float(pos[k]),
            "neg_freq": float(neg[k]),
        }
    return result


# =============================================================================
# 以下为保留的旧函数 (向后兼容, 新分析流程中不使用)
# =============================================================================


def compute_rule_similarity(r1, r2):
    # Deprecated: retained for backward compatibility, not used in current pipeline.
    """
    计算两条规则之间的语义相似度:
        sim = predicate_overlap × cosine_sim(action_preference)

    predicate_overlap = |{(k, pol): B_{r,k}=B_{r',k}≠0}| / max(|S_r|, |S_r'|)
    """
    lit1 = {(l["pred"], l["polarity"]) for l in r1["literals"]}
    lit2 = {(l["pred"], l["polarity"]) for l in r2["literals"]}
    overlap = len(lit1 & lit2)
    overlap_frac = overlap / max(len(lit1), len(lit2), 1)

    ap1 = np.array(r1["action_preference"])
    ap2 = np.array(r2["action_preference"])
    norm1, norm2 = np.linalg.norm(ap1), np.linalg.norm(ap2)
    if norm1 < 1e-8 or norm2 < 1e-8:
        cos_sim = 0.0
    else:
        cos_sim = float(np.dot(ap1, ap2) / (norm1 * norm2))

    return overlap_frac * cos_sim


def compute_rule_similarity_matrix(monkey_rules, human_rules):
    """
    计算 Monkey-Human 规则逐对相似度矩阵.

    Returns:
        sim_matrix: (R_monkey, R_human) ndarray
        shared_pairs: list[(idx_m, idx_h, sim_score)]
    """
    Rm, Rh = len(monkey_rules), len(human_rules)
    sim_matrix = np.zeros((Rm, Rh))
    shared_pairs = []

    for i, rm in enumerate(monkey_rules):
        for j, rh in enumerate(human_rules):
            sim = compute_rule_similarity(rm, rh)
            sim_matrix[i, j] = sim
            if sim > 0.6:
                shared_pairs.append((i, j, sim))

    shared_pairs.sort(key=lambda x: -x[2])
    return sim_matrix, shared_pairs


def classify_shared_vs_specific(monkey_rules, human_rules, sim_matrix, threshold=0.6):
    """
    基于相似度矩阵分类共享与特有规则.

    Returns:
        shared:           list[(r_monkey, r_human, sim_score)]
        monkey_specific:  list[r_monkey]
        human_specific:   list[r_human]
    """
    Rm, Rh = len(monkey_rules), len(human_rules)
    monkey_matched = set()
    human_matched = set()
    shared = []

    for i in range(Rm):
        for j in range(Rh):
            if sim_matrix[i, j] > threshold:
                shared.append((monkey_rules[i], human_rules[j], float(sim_matrix[i, j])))
                monkey_matched.add(i)
                human_matched.add(j)

    monkey_specific = [r for i, r in enumerate(monkey_rules) if i not in monkey_matched]
    human_specific = [r for j, r in enumerate(human_rules) if j not in human_matched]

    return shared, monkey_specific, human_specific
