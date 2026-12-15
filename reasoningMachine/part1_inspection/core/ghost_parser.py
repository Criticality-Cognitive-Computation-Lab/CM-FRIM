"""
Ghost 状态解析。

Monkey ghost1: 1=normal, 3=beaten, 4=scared, 5=flashing
Monkey ghost2: 1=normal, 2=normal, 3=beaten, 4=scared, 5=flashing
Human (all):   1=normal, 2=normal, 3=beaten, 4=scared, 5=flashing, -1=beaten
"""


def parse_ghost_state_monkey(value: int, ghost_index: int) -> str:
    if ghost_index == 1:
        mapping = {1: "normal", 3: "beaten", 4: "scared", 5: "flashing"}
    else:
        mapping = {1: "normal", 2: "normal", 3: "beaten", 4: "scared", 5: "flashing"}
    return mapping.get(value, "beaten")


def parse_ghost_state_human(value: int) -> str:
    mapping = {1: "normal", 2: "normal", 3: "beaten", 4: "scared", 5: "flashing", -1: "beaten"}
    return mapping.get(value, "beaten")


def parse_ghost_state(value: int, ghost_index: int, data_type: str) -> str:
    if data_type == "monkey":
        return parse_ghost_state_monkey(value, ghost_index)
    else:
        return parse_ghost_state_human(value)


def is_active(mode: str) -> bool:
    return mode in ("normal", "scared", "flashing")


THREAT_WEIGHT = {"normal": 1.0, "scared": 0.0, "flashing": 0.5, "beaten": 0.0}
EDIBLE_WEIGHT = {"normal": 0.0, "scared": 1.0, "flashing": 0.5, "beaten": 0.0}
