"""
Part 4: Pac-Man 游戏模拟器。

子模块:
    game_state   — GameState 不可变状态快照
    maze         — 迷宫加载与拓扑查询 (复用 MazeBFS)
    ghosts       — 鬼状态机与移动 AI
    pacman_sim   — PacManSim 主模拟器
    runner       — ClosedLoopRunner 闭环执行
    feature_bridge — 模拟器状态 → 模型特征
"""
