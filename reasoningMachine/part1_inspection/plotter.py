"""
图表生成。

生成各类统计图表, 保存为 PNG 文件。
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
from typing import Dict, Any
from scipy import stats as sp_stats

COLORS = {
    "monkey": "#FCDABA",
    "human": "#80B1D3",
    "monkey_dark": "#E8B88A",
    "human_dark": "#5A91B3",
    "pink": "#C39398",
    "purple": "#D0CADE",
}

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def _expand_distribution(dist: dict) -> list:
    out = []
    for k, v in dist.items():
        val = float(k) if isinstance(k, str) else float(k)
        out.extend([val] * int(v))
    return out


class InspectionPlotter:

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _save(self, name: str):
        path = os.path.join(self.output_dir, name)
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()

    # ------------------------------------------------------------------ #

    def plot_frames_distribution(self, data: Dict[str, Any], data_type: str):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        color = COLORS[data_type]
        dark = COLORS[f"{data_type}_dark"]
        for idx, split in enumerate(["train", "val", "test"]):
            ax = axes[idx]
            dist = data["rounds_stats"].get(split, {}).get("rounds_distribution", {})
            vals = _expand_distribution(dist)
            if vals:
                parts = ax.violinplot([vals], positions=[0], showmeans=True, showmedians=True, showextrema=True, widths=0.6)
                for pc in parts["bodies"]:
                    pc.set_facecolor(color)
                    pc.set_alpha(0.4)
                    pc.set_edgecolor("black")
                parts["cmeans"].set_color(COLORS["pink"])
                parts["cmedians"].set_color(COLORS["purple"])
                np.random.seed(42)
                jitter = np.random.normal(0, 0.05, len(vals))
                ax.scatter(jitter, vals, alpha=0.5, s=12, c=dark, edgecolors="black", linewidth=0.3)
                stats_text = f"N={len(vals)}\nMean={np.mean(vals):.0f}\nMed={np.median(vals):.0f}"
                ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, va="top", fontsize=8, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))
            ax.set_xticks([0])
            ax.set_xticklabels([split.upper()])
            ax.set_ylabel("Frames per game")
            ax.set_title(f"{split.upper()}")
            ax.grid(True, alpha=0.3, axis="y")
        fig.suptitle(f"{data_type.upper()} - Frames Distribution", fontsize=14)
        plt.tight_layout()
        self._save(f"{data_type}_frames_distribution.png")

    # ------------------------------------------------------------------ #

    def plot_score_distribution(self, data: Dict[str, Any], data_type: str):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        color = COLORS[data_type]
        dark = COLORS[f"{data_type}_dark"]
        for idx, split in enumerate(["train", "val", "test"]):
            ax = axes[idx]
            dist = data["scores_stats"].get(split, {}).get("score_distribution", {})
            vals = _expand_distribution(dist)
            if vals:
                parts = ax.violinplot([vals], positions=[0], showmeans=True, showmedians=True, showextrema=True, widths=0.6)
                for pc in parts["bodies"]:
                    pc.set_facecolor(color)
                    pc.set_alpha(0.4)
                    pc.set_edgecolor("black")
                parts["cmeans"].set_color(COLORS["pink"])
                parts["cmedians"].set_color(COLORS["purple"])
                np.random.seed(42)
                jitter = np.random.normal(0, 0.05, len(vals))
                ax.scatter(jitter, vals, alpha=0.5, s=12, c=dark, edgecolors="black", linewidth=0.3)
                stats_text = f"N={len(vals)}\nMean={np.mean(vals):.0f}\nMed={np.median(vals):.0f}"
                ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, va="top", fontsize=8, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))
            ax.set_xticks([0])
            ax.set_xticklabels([split.upper()])
            ax.set_ylabel("Score")
            ax.set_title(f"{split.upper()}")
            ax.grid(True, alpha=0.3, axis="y")
        fig.suptitle(f"{data_type.upper()} - Score Distribution", fontsize=14)
        plt.tight_layout()
        self._save(f"{data_type}_score_distribution.png")

    # ------------------------------------------------------------------ #

    def plot_frames_vs_score(self, data: Dict[str, Any], data_type: str):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        color = COLORS[data_type]
        dark = COLORS[f"{data_type}_dark"]
        for idx, split in enumerate(["train", "val", "test"]):
            ax = axes[idx]
            details = data["scores_stats"].get(split, {}).get("details", [])
            if details:
                frames = [d["rounds"] for d in details]
                scores = [d["score"] for d in details]
                ax.scatter(frames, scores, alpha=0.5, s=20, c=color, edgecolors="black", linewidth=0.3)
                if len(frames) > 1:
                    z = np.polyfit(frames, scores, 1)
                    p = np.poly1d(z)
                    xr = np.linspace(min(frames), max(frames), 100)
                    ax.plot(xr, p(xr), "--", color=dark, linewidth=2)
                    corr, pv = sp_stats.pearsonr(frames, scores)
                    ax.text(0.05, 0.95, f"r={corr:.3f}\np={pv:.2e}", transform=ax.transAxes, va="top", fontsize=8, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))
            ax.set_xlabel("Frames")
            ax.set_ylabel("Score")
            ax.set_title(f"{split.upper()}")
            ax.grid(True, alpha=0.3)
        fig.suptitle(f"{data_type.upper()} - Frames vs Score", fontsize=14)
        plt.tight_layout()
        self._save(f"{data_type}_frames_vs_score.png")

    # ------------------------------------------------------------------ #

    def plot_ghost_state_distribution(self, data: Dict[str, Any], data_type: str):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        state_labels = {1: "Normal(1)", 2: "Normal(2)", 3: "Beaten", 4: "Scared", 5: "Flashing", -1: "Unknown"}
        bar_colors = [COLORS["monkey"], COLORS["human"], COLORS["pink"], COLORS["purple"], "#A7D2BA", "#888888"]
        for idx, split in enumerate(["train", "val", "test"]):
            ax = axes[idx]
            dist = data["ghost_stats"].get(split, {}).get("state_distribution", {})
            if dist:
                states_sorted = sorted(dist.keys(), key=lambda x: int(x))
                counts = [dist[s] for s in states_sorted]
                labels = [state_labels.get(int(s), str(s)) for s in states_sorted]
                colors = [bar_colors[i % len(bar_colors)] for i in range(len(states_sorted))]
                ax.bar(range(len(states_sorted)), counts, color=colors, edgecolor="black", alpha=0.7)
                ax.set_xticks(range(len(states_sorted)))
                ax.set_xticklabels(labels, rotation=30, ha="right")
            ax.set_ylabel("Count")
            ax.set_title(f"{split.upper()}")
            ax.grid(True, alpha=0.3, axis="y")
        fig.suptitle(f"{data_type.upper()} - Ghost State Distribution", fontsize=14)
        plt.tight_layout()
        self._save(f"{data_type}_ghost_state_distribution.png")

    # ------------------------------------------------------------------ #

    def plot_action_continuity(self, data: Dict[str, Any], data_type: str):
        fig, ax = plt.subplots(figsize=(8, 5))
        splits = ["train", "val", "test"]
        rates = [data["action_stats"].get(s, {}).get("continuity_rate", 0) * 100 for s in splits]
        color = COLORS[data_type]
        bars = ax.bar(splits, rates, color=color, alpha=0.7, edgecolor="black")
        for b, r in zip(bars, rates):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{r:.1f}%", ha="center", fontsize=10)
        ax.set_ylabel("Continuity Rate (%)")
        ax.set_ylim(0, 100)
        ax.set_title(f"{data_type.upper()} - Action Continuity")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        self._save(f"{data_type}_action_continuity.png")

    # ------------------------------------------------------------------ #

    def plot_all_single(self, data: Dict[str, Any], data_type: str):
        print(f"    生成 {data_type} 帧数分布图...")
        self.plot_frames_distribution(data, data_type)
        print(f"    生成 {data_type} 得分分布图...")
        self.plot_score_distribution(data, data_type)
        print(f"    生成 {data_type} 帧-得分散点图...")
        self.plot_frames_vs_score(data, data_type)
        print(f"    生成 {data_type} Ghost状态图...")
        self.plot_ghost_state_distribution(data, data_type)
        print(f"    生成 {data_type} 连贯性图...")
        self.plot_action_continuity(data, data_type)

    # ------------------------------------------------------------------ #
    #  对比图
    # ------------------------------------------------------------------ #

    def plot_comparison(self, monkey_data: Dict[str, Any], human_data: Dict[str, Any]):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle("Monkey vs Human - Overall Comparison", fontsize=16, fontweight="bold")

        # (A) 帧数
        ax = axes[0, 0]
        m_frames, h_frames = [], []
        for split in ["train", "val", "test"]:
            m_frames.extend(_expand_distribution(monkey_data["rounds_stats"].get(split, {}).get("rounds_distribution", {})))
            h_frames.extend(_expand_distribution(human_data["rounds_stats"].get(split, {}).get("rounds_distribution", {})))
        if m_frames and h_frames:
            parts = ax.violinplot([m_frames, h_frames], positions=[0, 1], showmeans=True, showmedians=True, showextrema=True, widths=0.6)
            for i, pc in enumerate(parts["bodies"]):
                pc.set_facecolor(COLORS["monkey"] if i == 0 else COLORS["human"])
                pc.set_alpha(0.4)
                pc.set_edgecolor("black")
            parts["cmeans"].set_color(COLORS["pink"])
            parts["cmedians"].set_color(COLORS["purple"])
            np.random.seed(42)
            ax.scatter(np.random.normal(0, 0.04, len(m_frames)), m_frames, alpha=0.4, s=8, c=COLORS["monkey_dark"], edgecolors="black", linewidth=0.2)
            ax.scatter(np.random.normal(1, 0.04, len(h_frames)), h_frames, alpha=0.4, s=8, c=COLORS["human_dark"], edgecolors="black", linewidth=0.2)
            ax.text(0.05, 0.95, f"Monkey: N={len(m_frames)}, M={np.mean(m_frames):.0f}\nHuman: N={len(h_frames)}, M={np.mean(h_frames):.0f}", transform=ax.transAxes, va="top", fontsize=8, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Monkey", "Human"])
        ax.set_ylabel("Frames per game")
        ax.set_title("(A) Frame Count")
        ax.grid(True, alpha=0.3, axis="y")

        # (B) 得分
        ax = axes[0, 1]
        m_scores, h_scores = [], []
        for split in ["train", "val", "test"]:
            m_scores.extend(_expand_distribution(monkey_data["scores_stats"].get(split, {}).get("score_distribution", {})))
            h_scores.extend(_expand_distribution(human_data["scores_stats"].get(split, {}).get("score_distribution", {})))
        if m_scores and h_scores:
            parts = ax.violinplot([m_scores, h_scores], positions=[0, 1], showmeans=True, showmedians=True, showextrema=True, widths=0.6)
            for i, pc in enumerate(parts["bodies"]):
                pc.set_facecolor(COLORS["monkey"] if i == 0 else COLORS["human"])
                pc.set_alpha(0.4)
                pc.set_edgecolor("black")
            parts["cmeans"].set_color(COLORS["pink"])
            parts["cmedians"].set_color(COLORS["purple"])
            np.random.seed(42)
            ax.scatter(np.random.normal(0, 0.04, len(m_scores)), m_scores, alpha=0.4, s=8, c=COLORS["monkey_dark"], edgecolors="black", linewidth=0.2)
            ax.scatter(np.random.normal(1, 0.04, len(h_scores)), h_scores, alpha=0.4, s=8, c=COLORS["human_dark"], edgecolors="black", linewidth=0.2)
            ax.text(0.05, 0.95, f"Monkey: M={np.mean(m_scores):.0f}\nHuman: M={np.mean(h_scores):.0f}", transform=ax.transAxes, va="top", fontsize=8, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Monkey", "Human"])
        ax.set_ylabel("Score")
        ax.set_title("(B) Score")
        ax.grid(True, alpha=0.3, axis="y")

        # (C) 动作连贯性
        ax = axes[1, 0]
        splits = ["train", "val", "test"]
        m_cont = [monkey_data["action_stats"].get(s, {}).get("continuity_rate", 0) * 100 for s in splits]
        h_cont = [human_data["action_stats"].get(s, {}).get("continuity_rate", 0) * 100 for s in splits]
        x = np.arange(len(splits))
        w = 0.35
        ax.bar(x - w / 2, m_cont, w, label="Monkey", color=COLORS["monkey"], alpha=0.7, edgecolor="black")
        ax.bar(x + w / 2, h_cont, w, label="Human", color=COLORS["human"], alpha=0.7, edgecolor="black")
        for i in range(len(splits)):
            ax.text(x[i] - w / 2, m_cont[i] + 0.5, f"{m_cont[i]:.1f}%", ha="center", fontsize=8)
            ax.text(x[i] + w / 2, h_cont[i] + 0.5, f"{h_cont[i]:.1f}%", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in splits])
        ax.set_ylabel("Continuity (%)")
        ax.set_ylim(0, 100)
        ax.set_title("(C) Action Continuity")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")

        # (D) 帧-得分散点
        ax = axes[1, 1]
        m_f, m_s, h_f, h_s = [], [], [], []
        for split in ["train", "val", "test"]:
            for d in monkey_data["scores_stats"].get(split, {}).get("details", []):
                m_f.append(d["rounds"])
                m_s.append(d["score"])
            for d in human_data["scores_stats"].get(split, {}).get("details", []):
                h_f.append(d["rounds"])
                h_s.append(d["score"])
        ax.scatter(m_f, m_s, alpha=0.4, s=15, c=COLORS["monkey"], label="Monkey", edgecolors="black", linewidth=0.2)
        ax.scatter(h_f, h_s, alpha=0.4, s=15, c=COLORS["human"], label="Human", edgecolors="black", linewidth=0.2)
        if len(m_f) > 1:
            z = np.polyfit(m_f, m_s, 1)
            xr = np.linspace(min(m_f), max(m_f), 100)
            ax.plot(xr, np.poly1d(z)(xr), "--", color=COLORS["monkey_dark"], linewidth=2)
        if len(h_f) > 1:
            z = np.polyfit(h_f, h_s, 1)
            xr = np.linspace(min(h_f), max(h_f), 100)
            ax.plot(xr, np.poly1d(z)(xr), "--", color=COLORS["human_dark"], linewidth=2)
        ax.set_xlabel("Frames")
        ax.set_ylabel("Score")
        ax.set_title("(D) Frames vs Score")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.output_dir, "monkey_vs_human_overall_statistics.png")
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()

        # ---- 分 split 对比 ----
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle("Monkey vs Human - Summary by Split", fontsize=14)

        ax = axes[0, 0]
        m_avg = [monkey_data["rounds_stats"].get(s, {}).get("avg_rounds", 0) for s in splits]
        h_avg = [human_data["rounds_stats"].get(s, {}).get("avg_rounds", 0) for s in splits]
        ax.bar(x - w / 2, m_avg, w, label="Monkey", color=COLORS["monkey"], alpha=0.7, edgecolor="black")
        ax.bar(x + w / 2, h_avg, w, label="Human", color=COLORS["human"], alpha=0.7, edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in splits])
        ax.set_ylabel("Avg Frames")
        ax.set_title("(a) Avg Frame Count")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        ax = axes[0, 1]
        m_avg_s = [monkey_data["scores_stats"].get(s, {}).get("avg_score", 0) for s in splits]
        h_avg_s = [human_data["scores_stats"].get(s, {}).get("avg_score", 0) for s in splits]
        ax.bar(x - w / 2, m_avg_s, w, label="Monkey", color=COLORS["monkey"], alpha=0.7, edgecolor="black")
        ax.bar(x + w / 2, h_avg_s, w, label="Human", color=COLORS["human"], alpha=0.7, edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in splits])
        ax.set_ylabel("Avg Score")
        ax.set_title("(b) Avg Score")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        ax = axes[1, 0]
        m_out = [monkey_data["game_outcomes"].get(s, {}) for s in splits]
        h_out = [human_data["game_outcomes"].get(s, {}) for s in splits]
        m_win = [o.get("win", 0) for o in m_out]
        h_win = [o.get("win", 0) for o in h_out]
        m_lose = [o.get("lose", 0) for o in m_out]
        h_lose = [o.get("lose", 0) for o in h_out]
        ax.bar(x - w / 2, m_win, w, label="Monkey Win", color=COLORS["monkey"], alpha=0.7, edgecolor="black")
        ax.bar(x + w / 2, h_win, w, label="Human Win", color=COLORS["human"], alpha=0.7, edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in splits])
        ax.set_ylabel("Count")
        ax.set_title("(c) Win Count")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        ax = axes[1, 1]
        ax.bar(x - w / 2, m_lose, w, label="Monkey Lose", color=COLORS["monkey"], alpha=0.7, edgecolor="black")
        ax.bar(x + w / 2, h_lose, w, label="Human Lose", color=COLORS["human"], alpha=0.7, edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in splits])
        ax.set_ylabel("Count")
        ax.set_title("(d) Lose Count")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        path = os.path.join(self.output_dir, "monkey_vs_human_summary.png")
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
