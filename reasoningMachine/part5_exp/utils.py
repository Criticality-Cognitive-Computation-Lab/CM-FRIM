"""
Utility functions for experiment analysis: I/O helpers, plotting, model loading.

Typical usage::

    from part5_exp.utils import save_json, save_csv, plot_bar, plot_scatter
    from part5_exp.utils import load_model_and_config

All functions accept output directory and create it if needed.
"""

import os, json, sys
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Optional, Any, Tuple


# ======================================================================
#             
# ======================================================================

def load_model_and_config(checkpoint_path: str, device: str = "cuda"
                          ) -> Tuple[Any, Any]:
    """
        checkpoint        CM-FRIM                .

                       checkpoint       :
        -     checkpoint        feature_map, directions, predicate_groups
        -     checkpoint                         ,                      

    Returns:
        model:  CMFRIM        (          device    , eval       ).
        config: CMFRIMConfig       .
    """
    #                               
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from part3_model.config import CMFRIMConfig
    from part3_model.model import CMFRIM

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = CMFRIMConfig.from_dict(checkpoint["config"])

    # 检测实际的规则数: 剪枝后 R 可能 < 128, checkpoint 中 W_alpha 的行数 = 真实 R
    actual_R = config.R
    for k, v in checkpoint["model_state_dict"].items():
        if "selector.w_alpha" in k:
            actual_R = v.shape[0]  # W_alpha: (R, H)
            break
    if actual_R != config.R:
        print(f"  检测到剪枝后模型: R={actual_R} (config 默认 R={config.R})")
        config.R = actual_R

    # 谓词配置: 从 checkpoint 恢复 (训练时已保存)
    feature_map = checkpoint.get("feature_map")
    directions = checkpoint.get("directions")
    predicate_groups = checkpoint.get("predicate_groups", None)
    is_action_mask = checkpoint.get("is_action_mask", None)
    is_state_mask = checkpoint.get("is_state_mask", None)
    seed_anchor_mask = checkpoint.get("seed_anchor_mask", None)

    # Compute d_x from runtime or feature_map
    runtime_raw = checkpoint.get("runtime", {})
    d_s = runtime_raw.get("d_s", None)
    d_f = runtime_raw.get("d_f", None)
    d_x = runtime_raw.get("d_x", max(feature_map) + 1 if feature_map else 39)

    model = CMFRIM(config, feature_map=feature_map, directions=directions,
                   d_x=d_x,
                   predicate_groups=predicate_groups,
                   is_action_mask=is_action_mask,
                   is_state_mask=is_state_mask,
                   seed_anchor_mask=seed_anchor_mask)

    # 加载权重 (允许 strict=False, 新旧 checkpoint 可能结构不同)
    model_dict = model.state_dict()
    loaded = 0
    for k, v in checkpoint["model_state_dict"].items():
        if k in model_dict and v.shape == model_dict[k].shape:
            model_dict[k] = v
            loaded += 1
    model.load_state_dict(model_dict, strict=False)
    print(f"  加载了 {loaded}/{len(model_dict)} 个参数")

    # 恢复 runtime (annealing state + adaptive EMA)
    runtime = checkpoint.get("runtime", {})
    model._gamma = runtime.get("gamma", 1.0)
    model._lambda_L1 = runtime.get("lambda_L1", 0.0)
    model._lambda_div = runtime.get("lambda_div", 0.01)
    model.lambda_lapse = runtime.get("lambda_lapse", 0.15)

    # Store diagnostic EMAs as model attributes for external access
    model._nll_ema = runtime.get("nll_ema", 0.0)
    model._div_ema = runtime.get("div_ema", 0.0)
    model._pred_ema = runtime.get("pred_ema", 0.0)
    model._zero_act_ema = runtime.get("zero_act_ema", 0.0)
    model._d_s = runtime.get("d_s", d_s)
    model._d_f = runtime.get("d_f", d_f)
    model._d_x = runtime.get("d_x", d_x)

    model = model.to(torch.device(device))
    model.eval()
    if hasattr(model.lstm, "lstm"):
        model.lstm.lstm.flatten_parameters()
    return model, config


# ======================================================================
#             
# ======================================================================

def save_json(data: Dict[str, Any], output_dir: str, filename: str):
    """       JSON     output_dir/filename."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  [      ] {path}")


def save_csv(df: pd.DataFrame, output_dir: str, filename: str):
    """       DataFrame     output_dir/filename (CSV)."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    df.to_csv(path, index=False)
    print(f"  [      ] {path}")


def save_txt(lines: List[str], output_dir: str, filename: str):
    """  (DEPRECATED — prefer save_json / save_csv; kept for debugging use)."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  [      ] {path}")


# ======================================================================
# 可视化 (matplotlib)
# ======================================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as _plt


def plot_bar(labels: List[str], values: List[float], output_dir: str,
             filename: str = "bar.png", title: str = "", xlabel: str = "",
             ylabel: str = "", color: str = "steelblue", figsize=(8, 5)):
    """柱状图: labels vs values."""
    fig, ax = _plt.subplots(figsize=figsize)
    ax.bar(labels, values, color=color, edgecolor="white")
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    _plt.xticks(rotation=45, ha="right")
    _plt.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    _plt.close(fig)
    print(f"  [      ] {path}")


def plot_scatter(x: List[float], y: List[float], labels: List[str],
                 output_dir: str, filename: str = "scatter.png",
                 title: str = "", xlabel: str = "", ylabel: str = "",
                 figsize=(8, 6)):
    """散点图: 每个点带标签 (用于 offline vs closed-loop 对比)."""
    fig, ax = _plt.subplots(figsize=figsize)
    ax.scatter(x, y, s=80, c="steelblue", edgecolors="white", zorder=3)
    for xi, yi, lab in zip(x, y, labels):
        ax.annotate(lab, (xi, yi), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    _plt.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    _plt.close(fig)
    print(f"  [      ] {path}")


def plot_grouped_bar(groups: Dict[str, Dict[str, float]], output_dir: str,
                     filename: str = "grouped_bar.png", title: str = "",
                     xlabel: str = "", ylabel: str = "", figsize=(10, 5)):
    """分组柱状图: groups = {group_name: {label: value}}."""
    group_names = list(groups.keys())
    label_names = list(groups[group_names[0]].keys())
    n_groups = len(group_names)
    n_labels = len(label_names)
    width = 0.8 / n_labels
    colors = _plt.cm.Set2(np.linspace(0, 1, n_labels))

    fig, ax = _plt.subplots(figsize=figsize)
    x = np.arange(n_groups)
    for i, (lab, c) in enumerate(zip(label_names, colors)):
        vals = [groups[g][lab] for g in group_names]
        ax.bar(x + i * width, vals, width, label=lab, color=c, edgecolor="white")
    ax.set_xticks(x + width * (n_labels - 1) / 2)
    ax.set_xticklabels(group_names, rotation=30, ha="right")
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend()
    _plt.tight_layout()
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    _plt.close(fig)
    print(f"  [      ] {path}")
