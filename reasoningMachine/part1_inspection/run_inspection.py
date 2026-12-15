"""
数据审查入口脚本。

用法:
    python -m part1_inspection.run_inspection

产出:
    outputs/inspection/
        monkey_inspection_report.md
        monkey_inspection_data.json
        human_inspection_report.md
        human_inspection_data.json
        plots/
            (所有图表)
"""

import os
import sys
import time

from part1_inspection.inspector import DataInspector
from part1_inspection.saver import save_json, load_json
from part1_inspection.plotter import InspectionPlotter


OUTPUT_DIR = "outputs/inspection"
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

CONFIGS = [
    {
        "data_type": "monkey",
        "data_dir": "project_data/data",
        "report_path": os.path.join(OUTPUT_DIR, "monkey_inspection_report.md"),
        "json_path": os.path.join(OUTPUT_DIR, "monkey_inspection_data.json"),
    },
    {
        "data_type": "human",
        "data_dir": "project_data/data_human",
        "report_path": os.path.join(OUTPUT_DIR, "human_inspection_report.md"),
        "json_path": os.path.join(OUTPUT_DIR, "human_inspection_data.json"),
    },
]


def inspect_single(cfg: dict) -> dict:
    data_type = cfg["data_type"]
    data_dir = cfg["data_dir"]

    print(f"\n{'=' * 60}")
    print(f"审查 {data_type.upper()} 数据: {data_dir}")
    print(f"{'=' * 60}")

    if not os.path.exists(data_dir):
        print(f"  [警告] 数据目录不存在: {data_dir}, 跳过")
        return {}

    t0 = time.time()
    inspector = DataInspector(data_type=data_type)
    data = inspector.get_inspection_data(data_dir)

    # 保存 JSON
    save_json(data, cfg["json_path"])
    print(f"  JSON 已保存: {cfg['json_path']}")

    # 生成 Markdown 报告
    inspector.generate_report(data, cfg["report_path"])
    print(f"  报告已保存: {cfg['report_path']}")

    # 生成图表
    plotter = InspectionPlotter(PLOT_DIR)
    print(f"  生成图表...")
    plotter.plot_all_single(data, data_type)

    elapsed = time.time() - t0
    print(f"  {data_type.upper()} 审查完成, 耗时 {elapsed:.1f}s")

    return data


def main():
    print("\n" + "=" * 60)
    print("PARM Part 1: 数据审查")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    results = {}
    for cfg in CONFIGS:
        data = inspect_single(cfg)
        if data:
            results[cfg["data_type"]] = data

    # 对比图
    if "monkey" in results and "human" in results:
        print(f"\n{'=' * 60}")
        print("生成人猴对比图表...")
        print(f"{'=' * 60}")
        plotter = InspectionPlotter(PLOT_DIR)
        plotter.plot_comparison(results["monkey"], results["human"])
        print(f"  对比图表已保存: {PLOT_DIR}")

    print(f"\n{'=' * 60}")
    print("数据审查全部完成!")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
