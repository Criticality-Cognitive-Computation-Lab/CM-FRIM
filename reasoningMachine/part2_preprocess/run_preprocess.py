"""
数据预处理入口脚本。

用法:
    python -m part2_preprocess.run_preprocess --data-type monkey --input-dir project_data/data --output-dir outputs/preprocessed/monkey
    python -m part2_preprocess.run_preprocess --data-type human --input-dir project_data/data_human --output-dir outputs/preprocessed/human

关键设计:
    - legal 作为动作特征，不作为 hard mask（非法标签帧保留）
    - 动作标签: 优先 move_dir（实际运动方向），回退 pacman_dir（缓存方向）
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional

from tqdm import tqdm

from part1_inspection.core.map_parser import parse_map_string, find_tunnel_rows, compute_topology_id
from part1_inspection.core.bfs import MazeBFS

from part2_preprocess.schemas import MAP_PARAMS, D_STATE, D_ACTION, REVERSE_ACTION
from part2_preprocess.frame_parser import parse_frame
from part2_preprocess.feature_state import compute_state_features
from part2_preprocess.feature_action import compute_action_features
from part2_preprocess.feature_lookahead import compute_lookahead
from part2_preprocess.game_boundary import is_new_game
from part2_preprocess.npz_writer import save_split_npz, save_meta
from part2_preprocess.validation import validate_npz


def _dir_index_to_onehot(idx: int) -> np.ndarray:
    v = np.zeros(4, dtype=np.float32)
    if 0 <= idx <= 3:
        v[idx] = 1.0
    return v


def _build_bfs_tool(data_dir: str, data_type: str) -> Tuple[MazeBFS, str, list]:
    """从任意一个 CSV 读取地图, 构建 MazeBFS。"""
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            continue
        for fn in sorted(os.listdir(split_dir)):
            if not fn.endswith(".csv"):
                continue
            fp = os.path.join(split_dir, fn)
            try:
                df = pd.read_csv(fp, nrows=1)
                if "map" in df.columns and not df.empty:
                    map_data = parse_map_string(df["map"].iloc[0])
                    tunnels = find_tunnel_rows(map_data)
                    topo_id = compute_topology_id(map_data)
                    bfs_tool = MazeBFS(map_data, tunnels)
                    print(f"  地图来源: {fp}")
                    print(f"  尺寸: {map_data.shape[1]} x {map_data.shape[0]}")
                    print(f"  隧道行: {sorted(tunnels)}")
                    print(f"  拓扑ID: {topo_id}")
                    print(f"  路口数: {len(bfs_tool.junctions)}")
                    return bfs_tool, topo_id, sorted(tunnels)
            except Exception:
                continue
    raise RuntimeError(f"无法从 {data_dir} 中读取地图")


def _process_split(
    split: str,
    split_dir: str,
    data_type: str,
    n_ghosts: int,
    bfs_tool: MazeBFS,
    bfs_cache: dict,
    d_max: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    处理一个 split 下的所有 CSV 文件。

    Args:
        split: 'train' | 'val' | 'test'。
        split_dir: CSV 文件所在目录。
        data_type: 'monkey' | 'human'。
        n_ghosts: 鬼数量（monkey=2, human=4）。
        bfs_tool: 迷宫 BFS 工具实例。
        bfs_cache: 跨文件共享的 BFS 缓存字典。
        d_max: 距离归一化因子（W + H）。

    Returns:
        (frames, stats) 二元组:
            frames: 有效帧数据列表。
            stats: 统计字典，包含 illegal_label_count 等字段。
    """
    if not os.path.exists(split_dir):
        print(f"  [跳过] 目录不存在: {split_dir}")
        return [], {}

    csv_files = sorted(f for f in os.listdir(split_dir) if f.endswith(".csv"))
    if not csv_files:
        print(f"  [跳过] 无 CSV 文件: {split_dir}")
        return [], {}

    all_frames: List[Dict[str, Any]] = []

    # 统计计数器
    n_skipped_no_label: int = 0      # 无标签帧（move_dir 和 pacman_dir 皆无效）
    n_skipped_no_pos: int = 0        # 无法解析位置的帧
    n_illegal_label: int = 0          # 标签方向在当前格为非法的帧（保留，只记录）
    n_move_dir_used: int = 0          # 标签来自 move_dir 的帧
    n_pacman_dir_used: int = 0        # 标签回退到 pacman_dir 的帧

    for fn in tqdm(csv_files, desc=f"  {split}", unit="file"):
        fp = os.path.join(split_dir, fn)
        try:
            df = pd.read_csv(fp)
        except Exception as e:
            print(f"    [错误] 读取失败 {fn}: {e}")
            continue

        if df.empty:
            continue

        records = df.to_dict("records")
        prev_row: Optional[dict] = None
        prev_action: int = -1

        for row_idx, row in enumerate(records):
            new_game = is_new_game(row, prev_row)
            if new_game:
                prev_action = -1

            parsed = parse_frame(row, data_type, n_ghosts)
            if parsed is None:
                n_skipped_no_pos += 1
                prev_row = row
                continue

            label = parsed["move_label"]
            label_source = parsed.get("label_source", "none")

            # 仅跳过完全无法确定标签的帧（move_dir 和 pacman_dir 皆无效）
            if label < 0 or label > 3:
                n_skipped_no_label += 1
                prev_row = row
                continue

            # 统计标签来源
            if label_source == "move_dir":
                n_move_dir_used += 1
            elif label_source == "pacman_dir":
                n_pacman_dir_used += 1

            # 记录非法标签（legal 不是 hard gate，只做统计）
            pos = parsed["pacman_pos"]
            lm_check = bfs_tool.legal_mask(pos[0], pos[1])
            if lm_check[label] < 0.5:
                n_illegal_label += 1

            # BFS from current position
            if pos not in bfs_cache:
                bfs_cache[pos] = bfs_tool.bfs_from(pos)
            dist_cur, fdirs_cur = bfs_cache[pos]

            # 状态特征
            sf = compute_state_features(
                pos,
                parsed["normal_ghosts"],
                parsed["scared_ghosts"],
                parsed["flashing_ghosts"],
                parsed["beans"],
                parsed["energizers"],
                parsed["fruit_pos"],
                parsed["fruit_value"],
                n_ghosts,
                prev_action,
                bfs_tool,
                dist_cur,
                d_max,
            )

            # 动作特征
            af, lm = compute_action_features(
                pos,
                parsed["normal_ghosts"],
                parsed["scared_ghosts"],
                parsed["flashing_ghosts"],
                parsed["beans"],
                parsed["energizers"],
                parsed["fruit_pos"],
                n_ghosts,
                prev_action,
                bfs_tool,
                dist_cur,
                fdirs_cur,
                bfs_cache,
                d_max,
            )

            # 前瞻特征
            la = compute_lookahead(
                pos,
                parsed["normal_ghosts"],
                parsed["scared_ghosts"],
                parsed["flashing_ghosts"],
                parsed["beans"],
                parsed["energizers"],
                parsed["fruit_pos"],
                parsed["fruit_value"],
                n_ghosts,
                lm,
                bfs_tool,
                bfs_cache,
                d_max,
            )

            frame_data = {
                "state_features": sf,
                "action_features": af,
                "legal_mask": lm,
                "prev_move": _dir_index_to_onehot(prev_action),
                "label": label,
                "label_source": label_source,
                "la1_state": la["la1_state"],
                "la1_action": la["la1_action"],
                "la1_legal": la["la1_legal"],
                "la2_state": la["la2_state"],
                "la2_action": la["la2_action"],
                "la2_legal": la["la2_legal"],
                "day_trial": parsed["day_trial"],
                "step": parsed["step"],
                "csv_file": fn,
                "row_index": row_idx,
                "is_first_frame": new_game,
            }
            all_frames.append(frame_data)

            prev_action = label
            prev_row = row

    stats = {
        "n_total_parsed": len(all_frames) + n_skipped_no_label + n_skipped_no_pos,
        "n_kept": len(all_frames),
        "n_skipped_no_label": n_skipped_no_label,
        "n_skipped_no_pos": n_skipped_no_pos,
        "n_illegal_label": n_illegal_label,
        "illegal_label_rate": n_illegal_label / max(len(all_frames), 1),
        "n_move_dir_used": n_move_dir_used,
        "n_pacman_dir_used": n_pacman_dir_used,
    }

    return all_frames, stats


def main():
    parser = argparse.ArgumentParser(description="PARM 数据预处理")
    parser.add_argument("--data-type", type=str, required=True, choices=["monkey", "human"])
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    data_type = args.data_type
    input_dir = args.input_dir
    output_dir = args.output_dir

    params = MAP_PARAMS[data_type]
    n_ghosts = params["n_ghosts"]
    d_max = params["width"] + params["height"]

    print("=" * 60)
    print(f"PARM 数据预处理: {data_type}")
    print(f"输入: {input_dir}")
    print(f"输出: {output_dir}")
    print(f"n_ghosts={n_ghosts}, d_max={d_max}")
    print("=" * 60)

    # 构建 BFS 工具
    print("\n构建迷宫 BFS...")
    bfs_tool, topo_id, tunnel_rows = _build_bfs_tool(input_dir, data_type)

    # BFS 缓存 (跨所有 split 共享)
    bfs_cache: Dict[Tuple[int, int], Any] = {}

    meta = {
        "species": data_type,
        "d_state": D_STATE,
        "d_action": D_ACTION,
        "d_max": d_max,
        "n_ghosts": n_ghosts,
        "map_width": params["width"],
        "map_height": params["height"],
        "topology_id": topo_id,
        "tunnel_rows": tunnel_rows,
        "splits": {},
    }

    os.makedirs(output_dir, exist_ok=True)

    for split in ["train", "val", "test"]:
        print(f"\n{'='*40}")
        print(f"处理 {split}...")
        print(f"{'='*40}")

        t0 = time.time()
        split_dir = os.path.join(input_dir, split)
        frames, proc_stats = _process_split(
            split, split_dir, data_type, n_ghosts, bfs_tool, bfs_cache, d_max
        )

        if not frames:
            meta["splits"][split] = {"n_frames": 0, "processing_stats": proc_stats}
            continue

        npz_path = os.path.join(output_dir, f"{split}.npz")
        n_saved = save_split_npz(frames, npz_path)

        elapsed = time.time() - t0
        print(f"  耗时: {elapsed:.1f}s, BFS缓存: {len(bfs_cache)} 个位置")

        # 数据质量统计
        print(f"  解析总帧: {proc_stats.get('n_total_parsed', '?')}")
        print(f"  保留帧:   {n_saved}")
        print(f"  跳过(无标签): {proc_stats.get('n_skipped_no_label', '?')}")
        print(f"  跳过(无位置): {proc_stats.get('n_skipped_no_pos', '?')}")
        print(f"  非法标签帧(保留): {proc_stats.get('n_illegal_label', '?')} "
              f"({proc_stats.get('illegal_label_rate', 0):.2%})")
        print(f"  标签来源 — move_dir: {proc_stats.get('n_move_dir_used', '?')}, "
              f"pacman_dir回退: {proc_stats.get('n_pacman_dir_used', '?')}")

        # 动作分布
        labels = [f["label"] for f in frames]
        label_dist = {a: sum(1 for l in labels if l == a) for a in range(4)}
        first_count = sum(1 for f in frames if f["is_first_frame"])

        meta["splits"][split] = {
            "n_frames": n_saved,
            "label_distribution": label_dist,
            "first_frame_count": first_count,
            "processing_time_s": round(elapsed, 1),
            "processing_stats": proc_stats,
        }

        # 打印统计
        print(f"  有效帧: {n_saved}")
        print(f"  游戏首帧: {first_count}")
        for a in range(4):
            name = ["up", "down", "left", "right"][a]
            cnt = label_dist[a]
            pct = cnt / max(n_saved, 1)
            print(f"    {name:>5s}: {cnt:>6d} ({pct:.2%})")

        # 校验
        print(f"  校验中...")
        val_result = validate_npz(npz_path)
        if val_result["passed"]:
            print(f"  校验通过 ✓")
        else:
            print(f"  校验未通过:")
            for issue in val_result["issues"]:
                print(f"    - {issue}")

    # 保存 meta
    meta_path = os.path.join(output_dir, "meta.json")
    save_meta(meta, meta_path)

    print(f"\n{'='*60}")
    print("预处理完成!")
    print(f"输出目录: {output_dir}")
    print(f"BFS 缓存总量: {len(bfs_cache)} 个位置")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
