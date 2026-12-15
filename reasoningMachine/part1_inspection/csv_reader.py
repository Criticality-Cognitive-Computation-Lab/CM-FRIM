"""CSV 读取器。"""

import os
import pandas as pd
from typing import Dict, List


def read_file(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"[csv_reader] 读取失败 {path}: {e}")
        return pd.DataFrame()


def read_directory(dir_path: str) -> Dict[str, pd.DataFrame]:
    result = {}
    if not os.path.exists(dir_path):
        return result
    for fn in sorted(os.listdir(dir_path)):
        if fn.endswith(".csv"):
            fp = os.path.join(dir_path, fn)
            df = read_file(fp)
            if not df.empty:
                result[fn] = df
    return result


def read_all_splits(base_dir: str) -> Dict[str, Dict[str, pd.DataFrame]]:
    return {
        split: read_directory(os.path.join(base_dir, split))
        for split in ["train", "val", "test"]
    }
