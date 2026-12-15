"""预处理结果校验。

校验 .npz 文件的完整性、形状正确性和数值有效性。
注意：标签与 legal_mask 的不一致不再视为错误（legal 是特征，不是 hard gate）。
"""

import numpy as np
from part2_preprocess.schemas import D_STATE, D_ACTION


def validate_npz(path: str) -> dict:
    """
    校验 .npz 文件。

    检查项：
        1. 所有预期字段存在且形状正确。
        2. 标签值域为 0-3。
        3. 特征无 NaN。
        4. 状态特征值域在 [0, 1] 附近。

    Args:
        path: .npz 文件路径。

    Returns:
        校验结果字典，包含 passed (bool)、issues (list)、
        n_frames、label_distribution、illegal_label_stats 等字段。
    """
    data = np.load(path, allow_pickle=True)
    N = len(data["labels"])
    issues = []

    # ---- 1. 形状检查 ----
    expected = {
        "state_features": (N, D_STATE),
        "action_features": (N, 4, D_ACTION),
        "legal_mask": (N, 4),
        "prev_move": (N, 4),
        "labels": (N,),
        "la1_state": (N, 4, D_STATE),
        "la1_action": (N, 4, 4, D_ACTION),
        "la1_legal": (N, 4, 4),
        "la2_state": (N, 4, 4, D_STATE),
        "la2_action": (N, 4, 4, 4, D_ACTION),
        "la2_legal": (N, 4, 4, 4),
    }
    for key, shape in expected.items():
        if key not in data:
            issues.append(f"缺少字段: {key}")
        elif data[key].shape != shape:
            issues.append(
                f"{key} shape 错误: 期望 {shape}, 实际 {data[key].shape}"
            )

    # ---- 2. 标签值域检查 ----
    labels = data["labels"]
    legal = data["legal_mask"]
    invalid_labels = int(np.sum((labels < 0) | (labels > 3)))
    if invalid_labels > 0:
        issues.append(f"标签越界 (不在 0-3 范围内): {invalid_labels}")

    # ---- 3. 标签与 legal_mask 不一致（统计信息，非错误）----
    label_legal = legal[np.arange(N), labels]
    n_illegal_label = int(np.sum(label_legal < 0.5))
    illegal_label_rate = n_illegal_label / max(N, 1)

    # 仅在不一致率极高（>95%）时报警（可能是数据损坏）
    if illegal_label_rate > 0.95:
        issues.append(
            f"标签与合法掩码不一致率极高: {n_illegal_label}/{N} "
            f"({illegal_label_rate:.2%}) — 可能存在数据问题"
        )

    # ---- 4. NaN 检查 ----
    for key in [
        "state_features", "action_features",
        "la1_state", "la1_action",
        "la2_state", "la2_action",
    ]:
        if key in data and np.any(np.isnan(data[key])):
            issues.append(f"{key} 包含 NaN")

    # ---- 5. 值域检查 ----
    sf = data["state_features"]
    sf_min, sf_max = float(sf.min()), float(sf.max())
    if sf_min < -0.01 or sf_max > 1.01:
        issues.append(
            f"state_features 超出 [0,1]: min={sf_min:.4f}, max={sf_max:.4f}"
        )

    # ---- 6. 标签来源统计 ----
    label_source_stats = {}
    if "label_source" in data:
        sources = data["label_source"]
        label_source_stats = {
            "n_move_dir": int(np.sum(sources == "move_dir")),
            "n_pacman_dir": int(np.sum(sources == "pacman_dir")),
            "n_none": int(np.sum(sources == "none")),
        }

    # ---- 汇总 ----
    label_counts = {a: int(np.sum(labels == a)) for a in range(4)}
    first_frame_count = int(np.sum(data["is_first_frame"]))

    result = {
        "path": path,
        "n_frames": N,
        "issues": issues,
        "passed": len(issues) == 0,
        "label_distribution": label_counts,
        "first_frame_count": first_frame_count,
        "state_feat_range": [sf_min, sf_max],
        "illegal_label_stats": {
            "n_illegal": n_illegal_label,
            "rate": round(illegal_label_rate, 6),
        },
        "label_source_stats": label_source_stats,
    }
    return result
