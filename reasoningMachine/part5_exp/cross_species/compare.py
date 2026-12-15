"""
跨物种规则结构比较 —— 主编排模块.

新流程 (无剪枝依赖):
  1. 从 checkpoint 加载两个模型 (monkey / human)
  2. 从 RuleBank rho/nu hard gates 提取 B 矩阵 (R, K) ∈ {-1, 0, +1}
  3. 计算 usage + polarity 相似度矩阵
  4. 统计谓词使用分布
  5. 按谓词类别对规则进行行为分类
  6. (可选) 在验证集上比较证据方向

输出:
    gate_similarity.json       — usage/polarity 矩阵 + 共享规则对
    predicate_distribution.json — 每种谓词的使用频率
    category_distribution.json  — 行为类别分布
    rule_structure_monkey.csv   — Monkey 的 B 矩阵 CSV
    rule_structure_human.csv    — Human 的 B 矩阵 CSV
    evidence_similarity.json    — (仅限 --val-path) 证据方向对比
"""

import os, json, sys
import numpy as np
import torch
import pandas as pd

from part5_exp.utils import load_model_and_config, save_json, save_csv
from part5_exp.cross_species.parser import (
    extract_rule_structure, extract_predicate_metadata, BEHAVIOR_CATEGORIES_GATE)
from part5_exp.cross_species.similarity import (
    compute_gate_similarity, find_shared_rule_pairs, compute_predicate_distribution)
from part5_exp.cross_species.classifier import (
    classify_rule_by_gate, compute_category_distribution_from_gates,
    GATE_BEHAVIOR_CATEGORIES)


# =========================================================================
# 证据方向比较 (辅助, 需验证集数据)
# =========================================================================

def compare_evidence_directions(model_m, model_h, val_path, device,
                                max_games=3):
    """
    在验证集数据上运行前向传播, 收集 ẽ 向量并计算跨物种的余弦相似度.

    Args:
        model_m:  Monkey CMFRIM 模型 (eval 模式).
        model_h:  Human CMFRIM 模型 (eval 模式).
        val_path: .npz 验证集路径.
        device:   torch 设备.
        max_games: 最多处理几局游戏.

    Returns:
        dict or None: 包含相似度矩阵/统计, 若数据问题则返回 None.
    """
    if not os.path.exists(val_path):
        print(f"  [WARNING] 验证集不存在: {val_path}")
        return None

    try:
        data = np.load(val_path)
    except Exception as e:
        print(f"  [WARNING] 无法加载验证集: {e}")
        return None

    required = ["state_features", "action_features", "legal_mask",
                "is_first_frame"]
    for key in required:
        if key not in data:
            print(f"  [WARNING] 验证集缺少字段: {key}")
            return None

    s_t = torch.from_numpy(data["state_features"]).float()
    f_t = torch.from_numpy(data["action_features"]).float()
    legal_t = torch.from_numpy(data["legal_mask"]).float()
    is_first = data["is_first_frame"]
    N = len(s_t)

    model_m.reset_context()
    model_h.reset_context()
    model_m.eval()
    model_h.eval()

    e_m_list, e_h_list = [], []
    game_count = 0
    game_start = 0

    for i in range(1, N + 1):
        is_game_end = (i == N) or (i < N and is_first[i] and i > 0)

        if is_game_end:
            # 前向传播: 逐帧处理该游戏
            for t in range(game_start, i):
                s = s_t[t:t + 1].to(device)
                f = f_t[t:t + 1].to(device)
                l = legal_t[t:t + 1].to(device)

                with torch.no_grad():
                    out_m = model_m(s, f, l)
                    out_h = model_h(s, f, l)

                e_m_list.append(out_m["e_act"].cpu())  # (1, R_m, 4)
                e_h_list.append(out_h["e_act"].cpu())  # (1, R_h, 4)

            game_count += 1
            if game_count >= max_games:
                break

            # 重置上下文 (下一局新游戏)
            game_start = i
            model_m.reset_context()
            model_h.reset_context()

    if not e_m_list:
        print("  [WARNING] 证据收集: 无有效游戏帧.")
        return None

    # 堆叠所有帧: (T, R, 4)
    e_m = torch.cat(e_m_list, dim=0)  # (T, R_m, 4)
    e_h = torch.cat(e_h_list, dim=0)  # (T, R_h, 4)

    # 时间平均: (R, 4)
    e_m_mean = e_m.mean(dim=0)
    e_h_mean = e_h.mean(dim=0)

    # 余弦相似度矩阵 (R_m, R_h)
    from torch.nn import functional as F
    e_m_norm = F.normalize(e_m_mean, dim=-1)
    e_h_norm = F.normalize(e_h_mean, dim=-1)
    sim_mat = (e_m_norm @ e_h_norm.T).cpu().numpy()  # (R_m, R_h)

    R_m, R_h = sim_mat.shape
    top_pairs = []
    for mi in range(R_m):
        for hi in range(R_h):
            top_pairs.append({
                "monkey_rule": mi, "human_rule": hi,
                "cosine_similarity": float(sim_mat[mi, hi]),
            })
    top_pairs.sort(key=lambda x: -x["cosine_similarity"])

    return {
        "evidence_similarity_matrix": sim_mat.tolist(),
        "mean_cosine_similarity": float(sim_mat.mean()),
        "max_cosine_similarity": float(sim_mat.max()),
        "min_cosine_similarity": float(sim_mat.min()),
        "top_pairs": top_pairs[:20],  # 仅保留 top-20
        "n_games": game_count,
        "n_frames": len(e_m_list),
    }


# =========================================================================
# 主比较函数
# =========================================================================

def compare_rules(monkey_checkpoint, human_checkpoint, output_dir,
                  device="cpu", val_path=None):
    """
    跨物种规则结构比较的主入口.

    Args:
        monkey_checkpoint:  Monkey 模型 checkpoint 路径 (*.pt).
        human_checkpoint:   Human 模型 checkpoint 路径 (*.pt).
        output_dir:         输出目录 (自动创建).
        device:             torch 设备 ("cuda" / "cpu").
        val_path:           验证集 .npz 路径 (可选, 证据方向对比用).

    Returns:
        dict: 汇总结果 (同时保存为 JSON/CSV).
    """
    os.makedirs(output_dir, exist_ok=True)

    # =====================================================================
    # Step 1: 加载模型 & 提取 B 矩阵
    # =====================================================================
    print("=" * 60)
    print("  跨物种规则结构比较 (Cross-Species Rule Structure Comparison)")
    print("=" * 60)

    print("\n[Step 1] 加载模型与提取 B 矩阵 ...")
    monkey_model, _ = load_model_and_config(monkey_checkpoint, device)
    human_model, _ = load_model_and_config(human_checkpoint, device)

    B_m = extract_rule_structure(monkey_model)
    B_h = extract_rule_structure(human_model)

    if B_m is None or B_h is None:
        raise RuntimeError(
            "两个模型必须使用 RuleBank (非 Transformer substitute), "
            "才能提取 B 矩阵.")

    # 提取谓词元数据 (以 monkey 为基准)
    pred_names_m, _ = extract_predicate_metadata(monkey_model)
    pred_names_h, _ = extract_predicate_metadata(human_model)
    predicate_names = pred_names_m

    R_m, K_m = B_m.shape
    R_h, K_h = B_h.shape
    print(f"  Monkey: R={R_m}, K={K_m}")
    print(f"  Human:  R={R_h}, K={K_h}")

    if K_m != K_h:
        print(f"  [WARNING] K 值不同 (K_m={K_m}, K_h={K_h}), 使用 min(K)={min(K_m, K_h)}")
        K = min(K_m, K_h)
        B_m = B_m[:, :K]
        B_h = B_h[:, :K]
        predicate_names = pred_names_m[:K]
    else:
        K = K_m

    # =====================================================================
    # Step 2: 计算门控相似度矩阵
    # =====================================================================
    print("\n[Step 2] 计算门控相似度矩阵 ...")
    usage_sim, polarity_sim = compute_gate_similarity(B_m, B_h)

    # 寻找高相似度规则对
    threshold = 0.7
    shared_usage = find_shared_rule_pairs(usage_sim, threshold)
    shared_polarity = find_shared_rule_pairs(polarity_sim, threshold)
    print(f"  Usage 相似度 > {threshold}: {len(shared_usage)} 对")
    print(f"  Polarity 相似度 > {threshold}: {len(shared_polarity)} 对")

    # Top-10 共享规则 (usage)
    top_usage = []
    for mi, hi, s in shared_usage[:10]:
        top_usage.append({
            "monkey_rule": int(mi),
            "human_rule": int(hi),
            "usage_similarity": s,
        })

    top_polarity = []
    for mi, hi, s in shared_polarity[:10]:
        top_polarity.append({
            "monkey_rule": int(mi),
            "human_rule": int(hi),
            "polarity_similarity": s,
        })

    # =====================================================================
    # Step 3: 谓词使用分布
    # =====================================================================
    print("\n[Step 3] 统计谓词使用分布 ...")
    pred_dist_m = compute_predicate_distribution(B_m, predicate_names)
    pred_dist_h = compute_predicate_distribution(B_h, predicate_names)

    # Top-10 最常用谓词 (按 frequency 排序)
    top_pred_m = sorted(pred_dist_m.items(), key=lambda x: -x[1]["frequency"])[:10]
    top_pred_h = sorted(pred_dist_h.items(), key=lambda x: -x[1]["frequency"])[:10]
    print("  Monkey 最常用谓词:")
    for name, stats in top_pred_m:
        print(f"    {name}: freq={stats['frequency']:.3f}")
    print("  Human 最常用谓词:")
    for name, stats in top_pred_h:
        print(f"    {name}: freq={stats['frequency']:.3f}")

    # =====================================================================
    # Step 4: 行为类别分类
    # =====================================================================
    print("\n[Step 4] 基于 B 矩阵的规则行为分类 ...")
    cat_dist_m = compute_category_distribution_from_gates(B_m, predicate_names)
    cat_dist_h = compute_category_distribution_from_gates(B_h, predicate_names)

    print("  类别分布对比:")
    print(f"  {'类别':<15} {'Monkey 计数':<12} {'Monkey 比例':<12} "
          f"{'Human 计数':<12} {'Human 比例':<12}")
    print("  " + "-" * 63)
    for cat in GATE_BEHAVIOR_CATEGORIES:
        cm = cat_dist_m.get(cat, {"count": 0, "proportion": 0.0})
        ch = cat_dist_h.get(cat, {"count": 0, "proportion": 0.0})
        print(f"  {cat:<15} {cm['count']:<12} {cm['proportion']:<12.3f} "
              f"{ch['count']:<12} {ch['proportion']:<12.3f}")

    # =====================================================================
    # Step 5: 证据方向对比 (可选)
    # =====================================================================
    evidence_results = None
    if val_path:
        print(f"\n[Step 5] 证据方向对比 (验证集: {val_path}) ...")
        evidence_results = compare_evidence_directions(
            monkey_model, human_model, val_path, device, max_games=3)
        if evidence_results:
            print(f"  平均余弦相似度: {evidence_results['mean_cosine_similarity']:.4f}")
            print(f"  最大余弦相似度: {evidence_results['max_cosine_similarity']:.4f}")
            print(f"  处理帧数: {evidence_results['n_frames']}")
    else:
        print("\n[Step 5] 证据方向对比: 跳过 (需 --val-path)")

    # =====================================================================
    # Step 6: 保存输出
    # =====================================================================
    print(f"\n[Save] 保存结果到 {output_dir} ...")

    # --- gate_similarity.json ---
    gate_sim_data = {
        "R_monkey": R_m,
        "R_human": R_h,
        "K": K,
        "usage_similarity_matrix": usage_sim.tolist(),
        "polarity_similarity_matrix": polarity_sim.tolist(),
        "usage_threshold": threshold,
        "n_shared_usage": len(shared_usage),
        "n_shared_polarity": len(shared_polarity),
        "top_shared_by_usage": top_usage,
        "top_shared_by_polarity": top_polarity,
    }
    with open(os.path.join(output_dir, "gate_similarity.json"), "w") as f:
        json.dump(gate_sim_data, f, indent=2)
    print("  [OK] gate_similarity.json")

    # --- predicate_distribution.json ---
    pred_dist_data = {
        "monkey": pred_dist_m,
        "human": pred_dist_h,
    }
    with open(os.path.join(output_dir, "predicate_distribution.json"), "w") as f:
        json.dump(pred_dist_data, f, indent=2)
    print("  [OK] predicate_distribution.json")

    # --- category_distribution.json ---
    cat_dist_data = {
        "categories": GATE_BEHAVIOR_CATEGORIES,
        "monkey": cat_dist_m,
        "human": cat_dist_h,
    }
    with open(os.path.join(output_dir, "category_distribution.json"), "w") as f:
        json.dump(cat_dist_data, f, indent=2)
    print("  [OK] category_distribution.json")

    # --- rule_structure_monkey.csv ---
    df_m = pd.DataFrame(B_m.numpy(), columns=predicate_names)
    df_m.index = [f"R{i}" for i in range(R_m)]
    df_m.to_csv(os.path.join(output_dir, "rule_structure_monkey.csv"))
    print("  [OK] rule_structure_monkey.csv")

    # --- rule_structure_human.csv ---
    df_h = pd.DataFrame(B_h.numpy(), columns=predicate_names)
    df_h.index = [f"R{i}" for i in range(R_h)]
    df_h.to_csv(os.path.join(output_dir, "rule_structure_human.csv"))
    print("  [OK] rule_structure_human.csv")

    # --- evidence_similarity.json (可选) ---
    if evidence_results:
        with open(os.path.join(output_dir, "evidence_similarity.json"), "w") as f:
            json.dump(evidence_results, f, indent=2)
        print("  [OK] evidence_similarity.json")

    # =====================================================================
    # 汇总结果
    # =====================================================================
    results = {
        "R_monkey": R_m,
        "R_human": R_h,
        "K": K,
        "gate_similarity": {
            "usage_mean": float(usage_sim.mean()),
            "usage_max": float(usage_sim.max()),
            "polarity_mean": float(polarity_sim.mean()),
            "polarity_max": float(polarity_sim.max()),
            "n_shared_usage": len(shared_usage),
            "n_shared_polarity": len(shared_polarity),
        },
        "category_distribution": {
            "monkey": cat_dist_m,
            "human": cat_dist_h,
        },
        "evidence": evidence_results,
    }

    # =====================================================================
    # 打印摘要
    # =====================================================================
    print("\n" + "=" * 60)
    print("  摘要 (Summary)")
    print("=" * 60)
    print(f"  Monkey: {R_m} 条规则 | Human: {R_h} 条规则 | K = {K}")
    print()
    print(f"  Usage 相似度 (均值): {usage_sim.mean():.4f}")
    print(f"  Polarity 相似度 (均值): {polarity_sim.mean():.4f}")
    print(f"  共享规则对 (usage>{threshold}): {len(shared_usage)}")
    print(f"  共享规则对 (polarity>{threshold}): {len(shared_polarity)}")
    print()
    if top_usage:
        print("  Top-5 共享规则 (usage):")
        for item in top_usage[:5]:
            print(f"    Monkey R{item['monkey_rule']} ↔ Human R{item['human_rule']}"
                  f"  (sim={item['usage_similarity']:.3f})")
    print()
    print("  类别分布:")
    for cat in GATE_BEHAVIOR_CATEGORIES:
        cm = cat_dist_m.get(cat, {"count": 0, "proportion": 0.0})
        ch = cat_dist_h.get(cat, {"count": 0, "proportion": 0.0})
        print(f"    {cat:15s}:  Monkey {cm['count']:3d} ({cm['proportion']:.2f})  "
              f"Human {ch['count']:3d} ({ch['proportion']:.2f})")
    if evidence_results:
        print(f"\n  证据方向余弦相似度: {evidence_results['mean_cosine_similarity']:.4f} "
              f"(max={evidence_results['max_cosine_similarity']:.4f})")
    print(f"\n  输出目录: {output_dir}")
    print("=" * 60)

    return results
