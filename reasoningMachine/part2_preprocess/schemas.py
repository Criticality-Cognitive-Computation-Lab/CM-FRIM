"""
常量与数据结构定义。
所有维度、字段名、特征名在此统一定义。
"""

# 动作编码
NUM_ACTIONS = 4
ACTION_NAMES = ["up", "down", "left", "right"]
DELTAS = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # up, down, left, right
REVERSE_ACTION = {0: 1, 1: 0, 2: 3, 3: 2, -1: -1}

# 特征维度
D_STATE = 19
D_ACTION = 13

# 状态特征名（与向量分量一一对应）
STATE_FEATURE_NAMES = [
    "normal_ghost_d1",          # 0
    "normal_ghost_d2",          # 1
    "normal_ghost_count",       # 2
    "scared_ghost_d1",          # 3
    "scared_ghost_count",       # 4
    "flashing_ghost_d1",        # 5
    "flashing_ghost_count",     # 6
    "bean_d1",                  # 7
    "bean_count",               # 8
    "bean_local_density",       # 9
    "energizer_d1",             # 10
    "energizer_count",          # 11
    "fruit_d1",                 # 12
    "fruit_present",            # 13
    "fruit_value_norm",         # 14
    "n_legal_norm",             # 15
    "at_junction",              # 16
    "dist_to_next_junction",    # 17
    "reward_risk_overlap",      # 18
]

# 动作特征名 (is_continuation/is_reverse 已移除 — LSTM 自行学习路径连续性)
ACTION_FEATURE_NAMES = [
    "legal",                    # 0
    "delta_normal_dist",        # 1
    "delta_scared_dist",        # 2
    "delta_flashing_dist",      # 3
    "delta_bean_dist",          # 4
    "delta_energizer_dist",     # 5
    "delta_fruit_dist",         # 6
    "next_n_legal_norm",        # 7
    "delta_n_legal",            # 8
    "next_is_junction",         # 9
    "bfs_toward_normal",        # 10
    "bfs_toward_scared",        # 11
    "bfs_toward_bean",          # 12
]

# 地图参数
MAP_PARAMS = {
    "monkey": {"width": 28, "height": 32, "n_ghosts": 2},
    "human":  {"width": 29, "height": 36, "n_ghosts": 4},
}

# 前瞻参数
LOOKAHEAD_DEPTH = 2  # 1步 + 2步
JUNCTION_NORM_MAX = 20
BEAN_NORM_MAX = 200
BEAN_LOCAL_RADIUS = 5
BEAN_LOCAL_NORM = 40
ENERGIZER_NORM_MAX = 4
FRUIT_VALUE_MAX = 17
