"""
基于 B 矩阵的规则行为类别分类 (跨物种分析).

新函数:
    classify_rule_by_gate(B_r, predicate_names)     — 单条规则分类
    compute_category_distribution_from_gates(B, names) — 全物种分布

保留旧函数 (向后兼容):
    classify_rule
    compute_category_distribution
"""

import torch

# =============================================================================
# 新分析使用: B 矩阵驱动的行为类别
# =============================================================================

GATE_BEHAVIOR_CATEGORIES = [
    "avoidance",    # 回避 — 使用 ghost 相关谓词
    "foraging",     # 觅食 — 使用 bean 相关谓词
    "energizer",    # 能量球 — 使用 energizer 相关谓词
    "exploration",  # 探索 — 使用 junction/n_legal 相关谓词
    "general",      # 通用 / 混合 / 未使用
]


def classify_rule_by_gate(B_r: torch.Tensor, predicate_names: list):
    """
    基于 B 矩阵的行 (谓词使用模式) 对规则进行行为分类.

    通过检查规则使用的谓词名称前缀 (ghost/bean/energizer/junction/n_legal)
    确定其行为类别.

    Args:
        B_r:             (K,) int tensor, 单条规则的硬门控向量 {-1, 0, +1}.
        predicate_names: list[str], 长度 K, 每个谓词的语义名称.

    Returns:
        (category: str, confidence: float):
            category:   GATE_BEHAVIOR_CATEGORIES 中的一项.
            confidence: 该类别谓词占所有使用谓词的比例.
    """
    used = (B_r != 0).nonzero(as_tuple=True)[0].tolist()
    if not used:
        return "general", 0.0

    # 按名称前缀归类
    counts = {}
    for k in used:
        name = predicate_names[k] if k < len(predicate_names) else f"P{k}"
        if any(g in name for g in ["ghost"]):
            cat = "avoidance"
        elif "bean" in name:
            cat = "foraging"
        elif "energizer" in name:
            cat = "energizer"
        elif any(x in name for x in ["junction", "n_legal", "legal"]):
            cat = "exploration"
        else:
            cat = "general"
        counts[cat] = counts.get(cat, 0) + 1

    best_cat = max(counts, key=counts.get)
    confidence = counts[best_cat] / len(used)
    return best_cat, confidence


def compute_category_distribution_from_gates(B: torch.Tensor, predicate_names: list):
    """
    计算物种内所有规则的行为类别分布.

    Args:
        B:               (R, K) int tensor, 某物种的 B 矩阵.
        predicate_names: list[str], 长度 K.

    Returns:
        dict[str, dict]: {category: {"count": int, "proportion": float}}
    """
    R = B.shape[0]
    counts = {cat: 0 for cat in GATE_BEHAVIOR_CATEGORIES}

    for i in range(R):
        cat, _ = classify_rule_by_gate(B[i], predicate_names)
        if cat in counts:
            counts[cat] += 1

    result = {}
    for cat in GATE_BEHAVIOR_CATEGORIES:
        result[cat] = {
            "count": counts[cat],
            "proportion": counts[cat] / max(R, 1),
        }
    return result


# =============================================================================
# 以下为保留的旧函数与常量 (向后兼容)
# =============================================================================

BEHAVIOR_CATEGORIES = [
    "avoidance",         # 回避
    "foraging",          # 觅食
    "energizer",         # 能量球
    "path_continuity",   # 路径延续
    "reverse_inhibit",   # 反转抑制
    "legal_constraint",  # 合法性约束
    "exploration",       # 探索
]

FEATURE_CATEGORY_MAP = {
    "ghost": ["feature_2", "feature_3", "feature_4", "feature_5",
              "feature_6", "feature_7", "feature_8", "feature_9"],
    "bean": ["feature_10", "feature_11"],
    "energizer": ["feature_12", "feature_13"],
    "direction": ["feature_14", "feature_15"],
    "position": ["feature_0", "feature_1"],
}


def classify_rule(rule, predicate_features=None):
    # Deprecated: retained for backward compatibility, not used in current pipeline.
    """
    基于规则文字和特征绑定进行行为类别分类 (旧方法).

    Args:
        rule: dict with literals
        predicate_features: dict[int, list[str]]

    Returns:
        (category, confidence): str, float
    """
    literals = rule.get("literals", [])
    n_preds = len(literals)
    if n_preds == 0:
        return "exploration", 0.5

    if predicate_features:
        cat_votes = {cat: 0 for cat in BEHAVIOR_CATEGORIES}
        for lit in literals:
            pid = lit.get("predicate_id", -1)
            if pid < 0 or pid not in predicate_features:
                continue
            feats = predicate_features[pid]
            for f in feats:
                fname = f if isinstance(f, str) else f"feature_{f}"
                if "ghost" in fname or "scared" in fname:
                    cat_votes["avoidance"] += 1
                elif "bean" in fname:
                    cat_votes["foraging"] += 1
                elif "energizer" in fname:
                    cat_votes["energizer"] += 1
                elif "legal" in fname or "continuation" in fname:
                    cat_votes["path_continuity"] += 1
                elif "reverse" in fname:
                    cat_votes["reverse_inhibit"] += 1
                elif "position" in fname or "pacman" in fname:
                    cat_votes["exploration"] += 1
        best_cat = max(cat_votes, key=cat_votes.get)
        confidence = cat_votes[best_cat] / max(sum(cat_votes.values()), 1)
        return best_cat, confidence

    ap = rule.get("action_preference", [0.25, 0.25, 0.25, 0.25])
    confidence = max(ap)
    has_negative = any(l["polarity"] == "-" for l in literals)

    if n_preds <= 1:
        return "legal_constraint", confidence
    if has_negative:
        return "reverse_inhibit" if n_preds <= 3 else "avoidance", confidence
    if n_preds >= 4:
        return "avoidance", confidence
    return "foraging", confidence


def compute_category_distribution(rules, omega_weights=None):
    """
    计算规则集合的行为类别分布 (旧方法).

    Returns:
        dict: {category: {"count": int, "weight": float}}
    """
    dist = {cat: {"count": 0, "weight": 0.0} for cat in BEHAVIOR_CATEGORIES}

    for i, r in enumerate(rules):
        cat, _ = classify_rule(r)
        if cat not in dist:
            cat = "exploration"
        dist[cat]["count"] += 1
        if omega_weights is not None and i < len(omega_weights):
            dist[cat]["weight"] += omega_weights[i]

    total_w = sum(d["weight"] for d in dist.values())
    if total_w > 0:
        for d in dist.values():
            d["weight"] /= total_w

    return dist
