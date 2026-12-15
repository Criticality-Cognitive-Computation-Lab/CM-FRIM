"""组装并保存 .npz 文件。"""

import numpy as np
import os
import json
from typing import List, Dict, Any


def save_split_npz(frames: List[Dict[str, Any]], output_path: str) -> int:
    """
    将帧数据列表保存为压缩 .npz 文件。

    Args:
        frames: 帧数据字典列表，每帧须包含 state_features, action_features,
                legal_mask, prev_move, label 等字段。
        output_path: 输出文件路径。

    Returns:
        保存的帧数 N。
    """
    if not frames:
        print(f"  [跳过] 无有效帧: {output_path}")
        return 0

    N = len(frames)

    # 构建保存数组
    # label_source 是字符串，使用 object dtype
    label_sources = np.array(
        [f.get("label_source", "none") for f in frames], dtype=object
    )

    save_dict = {
        "state_features": np.stack([f["state_features"] for f in frames]),
        "action_features": np.stack([f["action_features"] for f in frames]),
        "legal_mask": np.stack([f["legal_mask"] for f in frames]),
        "prev_move": np.stack([f["prev_move"] for f in frames]),
        "labels": np.array([f["label"] for f in frames], dtype=np.int64),
        "label_source": label_sources,
        "la1_state": np.stack([f["la1_state"] for f in frames]),
        "la1_action": np.stack([f["la1_action"] for f in frames]),
        "la1_legal": np.stack([f["la1_legal"] for f in frames]),
        "la2_state": np.stack([f["la2_state"] for f in frames]),
        "la2_action": np.stack([f["la2_action"] for f in frames]),
        "la2_legal": np.stack([f["la2_legal"] for f in frames]),
        "day_trial": np.array([f["day_trial"] for f in frames], dtype=object),
        "step": np.array([f["step"] for f in frames], dtype=np.int64),
        "csv_file": np.array([f["csv_file"] for f in frames], dtype=object),
        "row_index": np.array([f["row_index"] for f in frames], dtype=np.int64),
        "is_first_frame": np.array([f["is_first_frame"] for f in frames], dtype=bool),
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(output_path, **save_dict)
    print(f"  已保存: {output_path}  ({N} 帧)")
    return N


def save_meta(meta: dict, output_path: str) -> None:
    """保存预处理元信息为 JSON 文件。"""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    print(f"  已保存: {output_path}")


def save_meta(meta: dict, output_path: str):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    print(f"  已保存: {output_path}")
