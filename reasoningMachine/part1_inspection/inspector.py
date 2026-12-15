"""
数据审查器主类。

对 train/val/test 三个 split 分别统计:
  - 游戏轮数
  - 得分
  - 动作连贯性
  - Stuck 情况
  - 移动一致性（帧间位移）
  - Ghost 状态分布
  - 地图结构
  - 游戏结局
  - 方向列判别
  - 隧道检测
  - move_dir 与 legal_mask 一致性
"""

import ast
import numpy as np
import pandas as pd
from collections import Counter
from typing import Dict, List, Tuple, Any

from part1_inspection.csv_reader import read_all_splits
from part1_inspection.core.coordinate import transform
from part1_inspection.core.ghost_parser import parse_ghost_state, is_active
from part1_inspection.core.map_parser import (
    parse_map_string,
    find_tunnel_rows,
    count_map_elements,
    compute_topology_id,
)
from part1_inspection.core.bfs import MazeBFS
from part1_inspection.core.score_calculator import compute_game_score
from part1_inspection.core.geometry import manhattan_distance


def _parse_pos(s) -> Tuple[int, int]:
    try:
        pos = ast.literal_eval(str(s))
        return (int(pos[0]), int(pos[1]))
    except Exception:
        return None


def _dir_to_int(d) -> int:
    m = {"up": 0, "down": 1, "left": 2, "right": 3}
    return m.get(str(d).lower().strip(), -1)


class DataInspector:

    def __init__(self, data_type: str = "monkey"):
        self.data_type = data_type
        self.n_ghosts = 2 if data_type == "monkey" else 4

    # ------------------------------------------------------------------ #
    #  按 DayTrial 切分游戏
    # ------------------------------------------------------------------ #

    @staticmethod
    def split_games(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        if "DayTrial" not in df.columns:
            return {}
        return {dt: g.reset_index(drop=True) for dt, g in df.groupby("DayTrial")}

    # ------------------------------------------------------------------ #
    #  游戏轮数
    # ------------------------------------------------------------------ #

    def analyze_rounds(self, data_dir: str) -> Dict[str, Any]:
        all_data = read_all_splits(data_dir)
        result: Dict[str, Any] = {}
        for split in ["train", "val", "test"]:
            rounds = []
            for fn, df in all_data[split].items():
                for dt, gdf in self.split_games(df).items():
                    rounds.append(len(gdf))
            if rounds:
                result[split] = {
                    "total_games": len(rounds),
                    "avg_rounds": float(np.mean(rounds)),
                    "min_rounds": int(min(rounds)),
                    "max_rounds": int(max(rounds)),
                    "std_rounds": float(np.std(rounds)),
                    "rounds_distribution": dict(Counter(rounds)),
                }
            else:
                result[split] = {}
        return result

    # ------------------------------------------------------------------ #
    #  得分
    # ------------------------------------------------------------------ #

    def analyze_scores(self, data_dir: str) -> Dict[str, Any]:
        all_data = read_all_splits(data_dir)
        result: Dict[str, Any] = {}
        for split in ["train", "val", "test"]:
            scores, details = [], []
            for fn, df in all_data[split].items():
                for dt, gdf in self.split_games(df).items():
                    frames = gdf.to_dict("records")
                    bd = compute_game_score(frames, self.data_type)
                    scores.append(bd["total"])
                    details.append({"day_trial": dt, "score": bd["total"], "rounds": len(frames)})
            if scores:
                result[split] = {
                    "total_games": len(scores),
                    "avg_score": float(np.mean(scores)),
                    "min_score": int(min(scores)),
                    "max_score": int(max(scores)),
                    "std_score": float(np.std(scores)),
                    "score_distribution": dict(Counter(scores)),
                    "details": details,
                }
            else:
                result[split] = {}
        return result

    # ------------------------------------------------------------------ #
    #  动作连贯性
    # ------------------------------------------------------------------ #

    def analyze_action_continuity(self, data_dir: str) -> Dict[str, Any]:
        all_data = read_all_splits(data_dir)
        result: Dict[str, Any] = {}
        for split in ["train", "val", "test"]:
            total, cont = 0, 0
            changes: Counter = Counter()
            for fn, df in all_data[split].items():
                if "move_dir" not in df.columns:
                    continue
                for dt, gdf in self.split_games(df).items():
                    dirs = gdf["move_dir"].fillna("").tolist()
                    for i in range(1, len(dirs)):
                        p, c = str(dirs[i - 1]).strip().lower(), str(dirs[i]).strip().lower()
                        if p in ("", "none") or c in ("", "none"):
                            continue
                        total += 1
                        if p == c:
                            cont += 1
                        changes[f"{p}->{c}"] += 1
            if total > 0:
                result[split] = {
                    "total_transitions": total,
                    "continuous_transitions": cont,
                    "continuity_rate": cont / total,
                    "direction_changes": dict(changes),
                }
            else:
                result[split] = {}
        return result

    # ------------------------------------------------------------------ #
    #  Stuck 检测
    # ------------------------------------------------------------------ #

    def analyze_stuck(self, data_dir: str) -> Dict[str, Any]:
        all_data = read_all_splits(data_dir)
        result: Dict[str, Any] = {}
        for split in ["train", "val", "test"]:
            total_frames, stuck_frames, stuck_seqs = 0, 0, []
            for fn, df in all_data[split].items():
                if "pacmanPos" not in df.columns:
                    continue
                for dt, gdf in self.split_games(df).items():
                    positions = [_parse_pos(r) for r in gdf["pacmanPos"]]
                    stuck_start = None
                    for i in range(len(positions)):
                        total_frames += 1
                        if i > 0 and positions[i] is not None and positions[i] == positions[i - 1]:
                            if stuck_start is None:
                                stuck_start = i - 1
                            stuck_frames += 1
                        else:
                            if stuck_start is not None:
                                stuck_seqs.append(i - stuck_start)
                                stuck_start = None
                    if stuck_start is not None:
                        stuck_seqs.append(len(positions) - stuck_start)
            if total_frames > 0:
                result[split] = {
                    "total_frames": total_frames,
                    "stuck_frames": stuck_frames,
                    "stuck_rate": stuck_frames / total_frames,
                    "stuck_count": len(stuck_seqs),
                    "avg_stuck_length": float(np.mean(stuck_seqs)) if stuck_seqs else 0.0,
                }
            else:
                result[split] = {}
        return result

    # ------------------------------------------------------------------ #
    #  移动一致性（帧间位移）
    # ------------------------------------------------------------------ #

    def analyze_movement_consistency(self, data_dir: str) -> Dict[str, Any]:
        all_data = read_all_splits(data_dir)
        result: Dict[str, Any] = {}
        for split in ["train", "val", "test"]:
            total, abnormal, max_dist = 0, 0, 0
            dist_counter: Counter = Counter()
            for fn, df in all_data[split].items():
                if "pacmanPos" not in df.columns:
                    continue
                for dt, gdf in self.split_games(df).items():
                    positions = [_parse_pos(r) for r in gdf["pacmanPos"]]
                    for i in range(1, len(positions)):
                        if positions[i] is None or positions[i - 1] is None:
                            continue
                        total += 1
                        d = manhattan_distance(positions[i - 1], positions[i])
                        dist_counter[d] += 1
                        if d > max_dist:
                            max_dist = d
                        if d > 2:
                            abnormal += 1
            if total > 0:
                result[split] = {
                    "total_transitions": total,
                    "abnormal_transitions": abnormal,
                    "abnormal_rate": abnormal / total,
                    "max_distance": max_dist,
                    "distance_distribution": dict(dist_counter),
                }
            else:
                result[split] = {}
        return result

    # ------------------------------------------------------------------ #
    #  Ghost 状态分布
    # ------------------------------------------------------------------ #

    def analyze_ghost_states(self, data_dir: str) -> Dict[str, Any]:
        all_data = read_all_splits(data_dir)
        result: Dict[str, Any] = {}
        for split in ["train", "val", "test"]:
            counter: Counter = Counter()
            total = 0
            for fn, df in all_data[split].items():
                for k in range(1, self.n_ghosts + 1):
                    col = f"ifscared{k}"
                    if col in df.columns:
                        vals = df[col].dropna().tolist()
                        for v in vals:
                            try:
                                counter[int(float(v))] += 1
                                total += 1
                            except (ValueError, TypeError):
                                pass
            if total > 0:
                result[split] = {
                    "total_entries": total,
                    "state_distribution": dict(counter),
                    "state_percentages": {k: v / total for k, v in counter.items()},
                }
            else:
                result[split] = {}
        return result

    # ------------------------------------------------------------------ #
    #  地图结构
    # ------------------------------------------------------------------ #

    def analyze_map(self, data_dir: str) -> Dict[str, Any]:
        all_data = read_all_splits(data_dir)
        result: Dict[str, Any] = {}
        for split in ["train", "val", "test"]:
            for fn, df in all_data[split].items():
                if "map" not in df.columns or df.empty:
                    continue
                try:
                    map_data = parse_map_string(df["map"].iloc[0])
                    info = count_map_elements(map_data)
                    tunnel_rows = find_tunnel_rows(map_data)
                    topo_id = compute_topology_id(map_data)
                    info["tunnel_rows"] = sorted(tunnel_rows)
                    info["topology_id"] = topo_id

                    # 路口统计
                    bfs = MazeBFS(map_data, tunnel_rows)
                    info["junction_count"] = len(bfs.junctions)

                    result[split] = info
                    break
                except Exception:
                    pass
        return result

    # ------------------------------------------------------------------ #
    #  游戏结局
    # ------------------------------------------------------------------ #

    def analyze_outcomes(self, data_dir: str) -> Dict[str, Any]:
        all_data = read_all_splits(data_dir)
        result: Dict[str, Any] = {}
        for split in ["train", "val", "test"]:
            win, lose, other, total = 0, 0, 0, 0
            for fn, df in all_data[split].items():
                for dt, gdf in self.split_games(df).items():
                    if gdf.empty or "pacmanPos" not in gdf.columns:
                        continue
                    total += 1
                    last = gdf.iloc[-1]

                    # 检查胜利: beans 和 energizers 为空
                    beans_str = str(last.get("beans", "[]"))
                    eners_str = str(last.get("energizers", "[]"))
                    is_win = beans_str in ("[]", "", "nan") and eners_str in ("[]", "", "nan")

                    # 检查失败: pacman 与 normal ghost 重合
                    is_lose = False
                    pac = _parse_pos(last.get("pacmanPos", ""))
                    if pac is not None:
                        for k in range(1, self.n_ghosts + 1):
                            gp = _parse_pos(last.get(f"ghost{k}Pos", ""))
                            gs = last.get(f"ifscared{k}", 1)
                            try:
                                gs = int(float(gs))
                            except (ValueError, TypeError):
                                gs = 1
                            if gp is not None and pac == gp and gs in (1, 2):
                                is_lose = True
                                break

                    if is_win:
                        win += 1
                    elif is_lose:
                        lose += 1
                    else:
                        other += 1

            result[split] = {"win": win, "lose": lose, "other": other, "total": total}
        return result

    # ------------------------------------------------------------------ #
    #  方向列判别
    # ------------------------------------------------------------------ #

    def analyze_direction_columns(self, data_dir: str) -> Dict[str, Any]:
        all_data = read_all_splits(data_dir)
        for split in ["train", "val", "test"]:
            for fn, df in all_data[split].items():
                if df.empty:
                    continue
                cols = df.columns.tolist()
                has_move = "move_dir" in cols
                has_pac = "pacman_dir" in cols
                has_joy = "JoyStick" in cols

                info: Dict[str, Any] = {
                    "columns": cols,
                    "has_move_dir": has_move,
                    "has_pacman_dir": has_pac,
                    "has_JoyStick": has_joy,
                }

                total_rows = len(df)
                info["total_rows"] = total_rows

                if has_move:
                    move_filled = df["move_dir"].notna() & (df["move_dir"].astype(str).str.strip() != "") & (df["move_dir"].astype(str).str.lower() != "none")
                    info["move_dir_valid_count"] = int(move_filled.sum())

                if has_pac:
                    pac_filled = df["pacman_dir"].notna() & (df["pacman_dir"].astype(str).str.strip() != "")
                    info["pacman_dir_valid_count"] = int(pac_filled.sum())

                if has_joy:
                    joy_filled = df["JoyStick"].notna() & (df["JoyStick"].astype(str).str.strip() != "")
                    info["joystick_valid_count"] = int(joy_filled.sum())

                # 三列一致性
                if has_move and has_pac:
                    both = df[df["move_dir"].notna() & df["pacman_dir"].notna()]
                    consistent = (both["move_dir"].astype(str).str.lower().str.strip() == both["pacman_dir"].astype(str).str.lower().str.strip()).sum()
                    info["move_pac_consistent"] = int(consistent)
                    info["move_pac_total"] = len(both)

                if has_move and has_joy:
                    both = df[df["move_dir"].notna() & df["JoyStick"].notna()]
                    both = both[(both["move_dir"].astype(str).str.strip() != "") & (both["JoyStick"].astype(str).str.strip() != "")]
                    consistent = (both["move_dir"].astype(str).str.lower().str.strip() == both["JoyStick"].astype(str).str.lower().str.strip()).sum()
                    info["move_joy_consistent"] = int(consistent)
                    info["move_joy_total"] = len(both)

                info["decision_column"] = "move_dir"
                info["reasoning"] = "move_dir 是 Pac-Man 实际运动方向, JoyStick 是摇杆输入(可指向墙), pacman_dir 是缓存方向"

                return info
        return {}

    # ------------------------------------------------------------------ #
    #  move_dir 与 legal_mask 一致性
    # ------------------------------------------------------------------ #

    def analyze_label_legality(self, data_dir: str) -> Dict[str, Any]:
        all_data = read_all_splits(data_dir)
        result: Dict[str, Any] = {}
        bfs_cache: Dict[str, MazeBFS] = {}

        for split in ["train", "val", "test"]:
            total, illegal, no_label = 0, 0, 0
            for fn, df in all_data[split].items():
                if "map" not in df.columns or "pacmanPos" not in df.columns or "move_dir" not in df.columns:
                    continue
                # 取第一帧地图构造 BFS
                try:
                    map_data = parse_map_string(df["map"].iloc[0])
                except Exception:
                    continue
                topo = compute_topology_id(map_data)
                if topo not in bfs_cache:
                    tunnels = find_tunnel_rows(map_data)
                    bfs_cache[topo] = MazeBFS(map_data, tunnels)
                bfs = bfs_cache[topo]

                for _, row in df.iterrows():
                    md = str(row.get("move_dir", "")).strip().lower()
                    if md in ("", "none", "nan"):
                        no_label += 1
                        continue
                    a = _dir_to_int(md)
                    if a == -1:
                        no_label += 1
                        continue
                    pac = _parse_pos(row.get("pacmanPos", ""))
                    if pac is None:
                        no_label += 1
                        continue
                    px, py = transform(pac[0], pac[1], self.data_type)
                    total += 1
                    mask = bfs.legal_mask(px, py)
                    if mask[a] < 0.5:
                        illegal += 1

            result[split] = {
                "total_labeled": total,
                "illegal_labels": illegal,
                "illegal_rate": illegal / total if total > 0 else 0.0,
                "no_label_frames": no_label,
            }
        return result

    # ------------------------------------------------------------------ #
    #  DayTrial 泄漏检查
    # ------------------------------------------------------------------ #

    @staticmethod
    def check_split_leakage(data_dir: str) -> Dict[str, Any]:
        from part1_inspection.csv_reader import read_all_splits as _read
        all_data = _read(data_dir)
        dt_sets: Dict[str, set] = {}
        for split in ["train", "val", "test"]:
            dts = set()
            for fn, df in all_data[split].items():
                if "DayTrial" in df.columns:
                    dts.update(df["DayTrial"].unique().tolist())
            dt_sets[split] = dts

        leaks = {}
        for a in ["train", "val", "test"]:
            for b in ["train", "val", "test"]:
                if a >= b:
                    continue
                overlap = dt_sets.get(a, set()) & dt_sets.get(b, set())
                if overlap:
                    leaks[f"{a}_vs_{b}"] = list(overlap)[:20]

        return {
            "train_daytrials": len(dt_sets.get("train", set())),
            "val_daytrials": len(dt_sets.get("val", set())),
            "test_daytrials": len(dt_sets.get("test", set())),
            "leaks": leaks,
            "has_leakage": len(leaks) > 0,
        }

    # ------------------------------------------------------------------ #
    #  汇总
    # ------------------------------------------------------------------ #

    def get_inspection_data(self, data_dir: str) -> Dict[str, Any]:
        print(f"  分析游戏轮数...")
        rounds_stats = self.analyze_rounds(data_dir)
        print(f"  分析得分...")
        scores_stats = self.analyze_scores(data_dir)
        print(f"  分析动作连贯性...")
        action_stats = self.analyze_action_continuity(data_dir)
        print(f"  分析 stuck...")
        stuck_stats = self.analyze_stuck(data_dir)
        print(f"  分析移动一致性...")
        movement_stats = self.analyze_movement_consistency(data_dir)
        print(f"  分析 Ghost 状态...")
        ghost_stats = self.analyze_ghost_states(data_dir)
        print(f"  分析地图结构...")
        map_stats = self.analyze_map(data_dir)
        print(f"  分析游戏结局...")
        outcome_stats = self.analyze_outcomes(data_dir)
        print(f"  分析方向列...")
        direction_info = self.analyze_direction_columns(data_dir)
        print(f"  分析标签合法性...")
        label_stats = self.analyze_label_legality(data_dir)
        print(f"  检查 split 泄漏...")
        leakage_info = self.check_split_leakage(data_dir)

        # 汇总
        total_games = sum(rounds_stats.get(s, {}).get("total_games", 0) for s in ["train", "val", "test"])
        all_scores = []
        for s in ["train", "val", "test"]:
            for d in scores_stats.get(s, {}).get("details", []):
                all_scores.append(d["score"])
        avg_score = float(np.mean(all_scores)) if all_scores else 0.0

        cont_rates = [action_stats.get(s, {}).get("continuity_rate", 0) for s in ["train", "val", "test"] if action_stats.get(s)]
        avg_cont = float(np.mean(cont_rates)) if cont_rates else 0.0

        ghost_dist_all: Dict[int, int] = {}
        for s in ["train", "val", "test"]:
            for k, v in ghost_stats.get(s, {}).get("state_distribution", {}).items():
                ghost_dist_all[int(k)] = ghost_dist_all.get(int(k), 0) + v

        map_dim = (0, 0)
        for s in ["train", "val", "test"]:
            ms = map_stats.get(s, {})
            if "width" in ms:
                map_dim = (ms["width"], ms["height"])
                break

        return {
            "data_type": self.data_type,
            "total_games": total_games,
            "avg_score": avg_score,
            "action_continuity_rate": avg_cont,
            "map_dimensions": map_dim,
            "ghost_state_distribution": ghost_dist_all,
            "rounds_stats": rounds_stats,
            "scores_stats": scores_stats,
            "action_stats": action_stats,
            "stuck_stats": stuck_stats,
            "movement_consistency_stats": movement_stats,
            "ghost_stats": ghost_stats,
            "map_stats": map_stats,
            "game_outcomes": outcome_stats,
            "direction_info": direction_info,
            "label_legality": label_stats,
            "split_leakage": leakage_info,
        }

    # ------------------------------------------------------------------ #
    #  Markdown 报告
    # ------------------------------------------------------------------ #

    def generate_report(self, data: Dict[str, Any], output_path: str):
        lines = []
        lines.append(f"# 数据审查报告 ({data['data_type']})")
        lines.append("")
        lines.append("## 1. 数据概览")
        lines.append(f"- 数据类型: {data['data_type']}")
        lines.append(f"- 总游戏数: {data['total_games']}")
        lines.append(f"- 平均得分: {data['avg_score']:.2f}")
        lines.append(f"- 动作连贯率: {data['action_continuity_rate']:.2%}")
        lines.append(f"- 地图尺寸: {data['map_dimensions']}")
        lines.append("")

        # 方向列
        di = data.get("direction_info", {})
        if di:
            lines.append("## 2. 方向列判别")
            lines.append(f"- 决策列: {di.get('decision_column', 'N/A')}")
            lines.append(f"- 判别依据: {di.get('reasoning', 'N/A')}")
            if "move_dir_valid_count" in di:
                lines.append(f"- move_dir 有效帧数: {di['move_dir_valid_count']} / {di.get('total_rows', '?')}")
            if "move_joy_consistent" in di:
                lines.append(f"- move_dir 与 JoyStick 一致: {di['move_joy_consistent']} / {di['move_joy_total']}")
            if "move_pac_consistent" in di:
                lines.append(f"- move_dir 与 pacman_dir 一致: {di['move_pac_consistent']} / {di['move_pac_total']}")
            lines.append("")

        # Split 泄漏
        leak = data.get("split_leakage", {})
        lines.append("## 3. Split 泄漏检查")
        lines.append(f"- train DayTrials: {leak.get('train_daytrials', '?')}")
        lines.append(f"- val DayTrials: {leak.get('val_daytrials', '?')}")
        lines.append(f"- test DayTrials: {leak.get('test_daytrials', '?')}")
        lines.append(f"- 存在泄漏: {'**是**' if leak.get('has_leakage') else '否'}")
        if leak.get("leaks"):
            for pair, dts in leak["leaks"].items():
                lines.append(f"  - {pair}: {dts[:5]}...")
        lines.append("")

        # 标签合法性
        ll = data.get("label_legality", {})
        lines.append("## 4. 标签 (move_dir) 与合法掩码一致性")
        for split in ["train", "val", "test"]:
            s = ll.get(split, {})
            if s:
                lines.append(f"### {split.upper()}")
                lines.append(f"- 有效标签帧: {s.get('total_labeled', 0)}")
                lines.append(f"- 非法标签帧: {s.get('illegal_labels', 0)} ({s.get('illegal_rate', 0):.4%})")
                lines.append(f"- 无标签帧: {s.get('no_label_frames', 0)}")
                lines.append("")

        # 游戏轮数
        lines.append("## 5. 游戏轮数统计")
        for split in ["train", "val", "test"]:
            s = data["rounds_stats"].get(split, {})
            if s:
                lines.append(f"### {split.upper()}")
                lines.append(f"- 游戏数: {s['total_games']}")
                lines.append(f"- 平均帧数: {s['avg_rounds']:.1f} ± {s['std_rounds']:.1f}")
                lines.append(f"- 范围: [{s['min_rounds']}, {s['max_rounds']}]")
                lines.append("")

        # 得分
        lines.append("## 6. 得分统计")
        for split in ["train", "val", "test"]:
            s = data["scores_stats"].get(split, {})
            if s:
                lines.append(f"### {split.upper()}")
                lines.append(f"- 游戏数: {s['total_games']}")
                lines.append(f"- 平均得分: {s['avg_score']:.1f} ± {s['std_score']:.1f}")
                lines.append(f"- 范围: [{s['min_score']}, {s['max_score']}]")
                lines.append("")

        # 动作连贯性
        lines.append("## 7. 动作连贯性")
        for split in ["train", "val", "test"]:
            s = data["action_stats"].get(split, {})
            if s:
                lines.append(f"### {split.upper()}")
                lines.append(f"- 总转换: {s['total_transitions']}")
                lines.append(f"- 连续: {s['continuous_transitions']} ({s['continuity_rate']:.2%})")
                lines.append("")

        # Stuck
        lines.append("## 8. Stuck 统计")
        for split in ["train", "val", "test"]:
            s = data["stuck_stats"].get(split, {})
            if s:
                lines.append(f"### {split.upper()}")
                lines.append(f"- 总帧: {s['total_frames']}")
                lines.append(f"- Stuck帧: {s['stuck_frames']} ({s['stuck_rate']:.4%})")
                lines.append(f"- Stuck序列数: {s['stuck_count']}, 平均长度: {s['avg_stuck_length']:.1f}")
                lines.append("")

        # 移动一致性
        lines.append("## 9. 帧间位移一致性")
        for split in ["train", "val", "test"]:
            s = data["movement_consistency_stats"].get(split, {})
            if s:
                lines.append(f"### {split.upper()}")
                lines.append(f"- 总转换: {s['total_transitions']}")
                lines.append(f"- 异常(位移>2): {s['abnormal_transitions']} ({s['abnormal_rate']:.4%})")
                lines.append(f"- 最大位移: {s['max_distance']}")
                dd = s.get("distance_distribution", {})
                if dd:
                    lines.append(f"- 距离分布: " + ", ".join(f"{k}步:{v}" for k, v in sorted(dd.items(), key=lambda x: int(x[0]))))
                lines.append("")

        # Ghost 状态
        lines.append("## 10. Ghost 状态分布")
        gsd = data.get("ghost_state_distribution", {})
        state_labels = {1: "normal", 2: "normal(g2)", 3: "beaten", 4: "scared", 5: "flashing", -1: "unknown"}
        for state, count in sorted(gsd.items(), key=lambda x: int(x[0])):
            label = state_labels.get(int(state), f"state_{state}")
            lines.append(f"- {label} ({state}): {count}")
        lines.append("")

        # 地图结构
        lines.append("## 11. 地图结构")
        for split in ["train", "val", "test"]:
            ms = data["map_stats"].get(split, {})
            if ms:
                lines.append(f"- 尺寸: {ms.get('width', '?')} x {ms.get('height', '?')}")
                lines.append(f"- 墙: {ms.get('wall_count', '?')}, 通道: {ms.get('path_count', '?')}, 特殊: {ms.get('special_count', '?')}")
                lines.append(f"- 可通行格: {ms.get('total_passable', '?')}")
                lines.append(f"- 路口数: {ms.get('junction_count', '?')}")
                lines.append(f"- 隧道行: {ms.get('tunnel_rows', [])}")
                lines.append(f"- 拓扑ID: {ms.get('topology_id', '?')}")
                break
        lines.append("")

        # 游戏结局
        lines.append("## 12. 游戏结局统计")
        for split in ["train", "val", "test"]:
            s = data["game_outcomes"].get(split, {})
            if s.get("total", 0) > 0:
                lines.append(f"### {split.upper()}")
                lines.append(f"- 胜利: {s['win']}, 失败: {s['lose']}, 其他: {s['other']}, 总计: {s['total']}")
                lines.append("")

        import os
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
