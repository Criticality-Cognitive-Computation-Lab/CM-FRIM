"""Audited feature phrases and operational motif groups.

Indices refer to x=[state(19), action(13), one-hot(4), legal(1)]. Each pair
describes increasing and decreasing raw-feature values, respectively. Literal
polarity and learned predicate direction determine which phrase is selected.
MOTIFS are manually defined descriptive groups, not learned strategy labels.
"""
ACTION_CONCEPTS = {
    20: ("increase normal-ghost distance", "decrease normal-ghost distance"),
    21: ("increase scared-ghost distance", "decrease scared-ghost distance"),
    22: ("increase flashing-ghost distance", "decrease flashing-ghost distance"),
    23: ("increase bean distance", "decrease bean distance"),
    24: ("increase energizer distance", "decrease energizer distance"),
    25: ("increase fruit distance", "decrease fruit distance"),
    26: ("enter a more open next position", "enter a less open next position"),
    27: ("increase the number of legal moves", "decrease the number of legal moves"),
    28: ("next position is a junction", "next position is not a junction"),
    29: ("take a shortest path toward a normal ghost", "avoid a shortest path toward a normal ghost"),
    30: ("take a shortest path toward a scared ghost", "avoid a shortest path toward a scared ghost"),
    31: ("take a shortest path toward a bean", "avoid a shortest path toward a bean"),
    36: ("action is legal", "action is not legal"),
}
STATE_CONCEPTS = {
    0: ("normal ghost is farther", "normal ghost is nearer"),
    3: ("scared ghost is farther", "scared ghost is nearer"),
    7: ("bean is farther", "bean is nearer"),
    10: ("energizer is farther", "energizer is nearer"),
    15: ("more actions are legal", "fewer actions are legal"),
    16: ("Pac-Man is at a junction", "Pac-Man is not at a junction"),
}
MOTIFS = {
    "Toward bean": {"take a shortest path toward a bean"},
    "Toward energizer": {"decrease energizer distance"},
    "Junction": {"Pac-Man is at a junction", "Pac-Man is not at a junction",
                 "next position is a junction", "next position is not a junction"},
    "Avoid normal ghost path": {"avoid a shortest path toward a normal ghost"},
    "Legal action": {"action is legal", "action is not legal"},
}
