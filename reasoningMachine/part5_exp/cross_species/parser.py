"""
B 矩阵提取与谓词元数据提取（跨物种规则结构分析）。

新增:
    extract_rule_structure(model)      — 从 RuleBank rho/nu hard gates 提取 B 矩阵
    extract_predicate_metadata(model)  — 谓词名称 + 行为类别映射

保留旧函数:
    parse_rules_txt                    — 解析 rules_pruned.txt (向后兼容)
    parse_predicate_features           — 从 checkpoint 解析谓词特征 (向后兼容)
"""

import os, json
import numpy as np
import torch

# =============================================================================
# 固定特征语义映射 (Pacman 环境)
# x_t 维度 39 = state(19) + action(15) + eye(4) + legal(1)
# =============================================================================

# 特征索引 → 语义名称 (覆盖状态特征 0-15)
FEATURE_NAMES = {
    0: "pacman_x", 1: "pacman_y",
    2: "ghost0_x", 3: "ghost0_y", 4: "ghost1_x", 5: "ghost1_y",
    6: "ghost2_x", 7: "ghost2_y", 8: "ghost3_x", 9: "ghost3_y",
    10: "bean_remaining", 11: "bean_closest",
    12: "energizer_remaining", 13: "energizer_active",
    14: "junction_count", 15: "n_legal",
}

# 特征索引 → 行为类别
FEATURE_TO_CATEGORY = {}
for _fi in range(2, 10):           # ghost 坐标 → 回避
    FEATURE_TO_CATEGORY[_fi] = "avoidance"
for _fi in [10, 11]:               # bean 相关 → 觅食
    FEATURE_TO_CATEGORY[_fi] = "foraging"
for _fi in [12, 13]:               # energizer → 能量球
    FEATURE_TO_CATEGORY[_fi] = "energizer"
for _fi in [14, 15]:               # junction/n_legal → 探索
    FEATURE_TO_CATEGORY[_fi] = "exploration"

# 新分析使用的行为类别列表
BEHAVIOR_CATEGORIES_GATE = [
    "avoidance",    # 回避 (ghost)
    "foraging",     # 觅食 (bean)
    "energizer",    # 能量球
    "exploration",  # 探索 (junction/n_legal)
    "general",      # 通用 / 混合 / 其它
]


def extract_rule_structure(model):
    """
    从 RuleBank 的 hard gates (rho > margin) 提取 B 矩阵 (R, K) ∈ {-1, 0, +1}.

    新架构 (CM-FRIM):
        z_hard = (rho > 0.25).float()   — inclusion gate
        p_hard = (nu > 0.0).float()     — polarity gate
        B = +1 当 z_hard=1, p_hard=1  (positive literal)
        B = -1 当 z_hard=1, p_hard=0  (negative literal)
        B =  0 当 z_hard=0             (unused)

    Args:
        model: CMFRIM 实例 (已加载 checkpoint, eval 模式).

    Returns:
        torch.IntTensor | None: 形状 (R, K), 值域 {-1, 0, +1}.
            若模型没有 rules 属性则返回 None.
    """
    if not hasattr(model, 'rules') or model.rules is None:
        return None

    rho_gate_margin = getattr(model, '_rho_gate_margin', 0.25)
    z_hard, p_hard = model.rules.get_all_hard_gates(rho_gate_margin)  # 各 (R, K)

    B = torch.zeros(z_hard.shape, dtype=torch.int)
    B[(z_hard == 1) & (p_hard == 1)] = 1   # positive
    B[(z_hard == 1) & (p_hard == 0)] = -1  # negative
    return B


def extract_predicate_metadata(model):
    """
    提取谓词元数据: 语义名称列表 + 行为类别映射.

    通过每个谓词绑定的 feature_index (来自环境特征空间),
    生成具有语义含义的名称, 并映射到行为类别.

    Args:
        model: CMFRIM 实例.

    Returns:
        predicate_names (list[str]): 长度 K, 每个谓词的语义名称.
        pred_to_category (dict[int, str]): 谓词索引 → 行为类别字符串.
    """
    if not hasattr(model, 'predicates') or model.predicates is None:
        return [], {}

    pred_list = model.predicates.predicates
    K = len(pred_list)

    names = []
    cat_map = {}

    for k in range(K):
        fi = pred_list[k].feature_index  # 绑定的输入特征索引 (0..38)

        # ---- 名称 ----
        if fi in FEATURE_NAMES:
            name = FEATURE_NAMES[fi]
        elif fi < 19:
            name = f"state_{fi}"            # 未知状态特征
        elif fi < 34:
            name = f"action_{fi - 19}"      # 动作后果特征
        elif fi < 38:
            name = f"eye_{fi - 34}"         # 动作独热
        elif fi == 38:
            name = "legal"
        else:
            name = f"feat_{fi}"
        names.append(name)

        # ---- 行为类别 ----
        cat_map[k] = FEATURE_TO_CATEGORY.get(fi, "general")

    return names, cat_map


# =============================================================================
# 以下为保留的旧函数 (向后兼容, 新分析流程中不使用)
# =============================================================================


def parse_rules_txt(rules_path, pruning_stats_path=None):
    # Deprecated: retained for backward compatibility, not used in current pipeline.
    """
    解析 rules_pruned.txt 并叠加剪枝统计信息.

    Returns:
        list[dict]: 每条规则包含 id, literals, action_preference, n_predicates
                    若提供 pruning_stats 则额外包含 U_r, D_r, delta_NLL, composite_score.
    """
    if not rules_path or not os.path.exists(rules_path):
        return []

    rules = []
    with open(rules_path, "r") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    for line in lines:
        parts = line.split(":", 1)
        if len(parts) < 2:
            continue
        rule_id = parts[0].strip()
        body = parts[1].strip()

        literals = []
        for token in body.split("   "):
            token = token.strip()
            if not ('P' in token and '(' in token):
                continue
            if token.startswith('  '):
                polarity = "-"
                token_clean = token[1:]
            else:
                polarity = "+"
                token_clean = token
            try:
                pred_str = token_clean.split("(")[0].strip()
                if pred_str.startswith('P'):
                    pred_idx = int(pred_str[1:])
                    literals.append({"pred": pred_idx, "polarity": polarity})
            except (ValueError, IndexError):
                continue

        action_pref = [0.25, 0.25, 0.25, 0.25]
        if "PREFER action=" in body:
            try:
                act = int(body.split("PREFER action=")[-1].strip().split()[0])
                action_pref = [0.05, 0.05, 0.05, 0.05]
                action_pref[act] = 0.85
            except (ValueError, IndexError):
                pass

        if len(literals) == 0:
            continue

        rules.append({
            "id": rule_id,
            "literals": literals,
            "n_predicates": len(literals),
            "action_preference": action_pref,
        })

    if pruning_stats_path and os.path.exists(pruning_stats_path):
        with open(pruning_stats_path) as f:
            stats = json.load(f)
        pruned_info = stats.get("pruned_rules", {})
        for r in rules:
            rid = r["id"]
            if rid in pruned_info:
                info = pruned_info[rid]
                r["U_r"] = info.get("usage", 0.0)
                r["D_r"] = info.get("discrimination", 0.0)
                r["delta_NLL"] = info.get("delta_nll", 0.0)
            else:
                r["U_r"] = r.get("U_r", 0.0)
                r["D_r"] = r.get("D_r", 0.0)
                r["delta_NLL"] = r.get("delta_NLL", 0.0)

    for r in rules:
        u = r.get("U_r", 0.0)
        d = r.get("D_r", 0.0)
        r["composite_score"] = u * d

    return rules


def parse_predicate_features(model_checkpoint_path):
    """
    从 model checkpoint 解析谓词特征绑定, 将每个谓词映射到其对应的特征名称.

    Returns:
        dict[int, list[str]]: {pred_idx: [feature_name, ...]}
    """
    if not model_checkpoint_path or not os.path.exists(model_checkpoint_path):
        return {}

    ckpt = torch.load(model_checkpoint_path, map_location="cpu")
    pred_weights = {}

    feature_map = ckpt.get("feature_map", [])
    if feature_map:
        for k, feat_idx in enumerate(feature_map):
            pred_weights[k] = [f"feature_{feat_idx}"]
    else:
        for key in ckpt.get("model_state_dict", {}):
            if "predicates.predicates" in key and "q_logit" in key:
                q = torch.sigmoid(ckpt["model_state_dict"][key])
                selected = (q > 0.5).nonzero(as_tuple=True)[0].tolist()
                pred_idx = int(key.split("predicates.")[2].split(".")[0])
                pred_weights[pred_idx] = [f"feature_{i}" for i in selected]

    return pred_weights
