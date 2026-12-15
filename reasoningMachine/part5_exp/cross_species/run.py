"""
跨物种规则结构比较 (exp_cross_species) —— 新流程.

从 checkpoint 直接提取 B 矩阵 (gate logits), 对比规则结构而非剪枝产物.
无需 rules_pruned.txt / pruning_stats.json.

用法:
    python -m part5_exp.cross_species.run \
        --monkey-checkpoint outputs/models/monkey/best.pt \
        --human-checkpoint outputs/models/human/best.pt \
        --output-dir outputs/experiments/exp_cross_species \
        [--device cuda] \
        [--val-path data/val.npz]
"""

import os, json, argparse


def main():
    p = argparse.ArgumentParser(
        description="跨物种规则结构比较 (基于 B 矩阵, 无需剪枝文件)")

    p.add_argument("--monkey-checkpoint", type=str, required=True,
                   help="Monkey 模型 checkpoint (*.pt)")
    p.add_argument("--human-checkpoint", type=str, required=True,
                   help="Human 模型 checkpoint (*.pt)")
    p.add_argument("--output-dir", type=str,
                   default="outputs/experiments/exp_cross_species",
                   help="输出目录")
    p.add_argument("--device", type=str, default="cuda",
                   help="torch 设备 (cuda / cpu)")
    p.add_argument("--val-path", type=str, default=None,
                   help="验证集 .npz 路径 (可选, 用于证据方向对比)")

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    from part5_exp.cross_species.compare import compare_rules

    results = compare_rules(
        monkey_checkpoint=args.monkey_checkpoint,
        human_checkpoint=args.human_checkpoint,
        output_dir=args.output_dir,
        device=args.device,
        val_path=args.val_path,
    )

    # 同时保存汇总 JSON
    summary_path = os.path.join(args.output_dir, "results_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n汇总结果已保存: {summary_path}")


if __name__ == "__main__":
    main()
