"""Grouped time split shared by the multi-game experiments."""

import random

from basketball.features import HALF_WINDOW, WINDOW_FRAMES


def blocks(events, duration, target, seed, *, test_target=None):
    # Treat close shots as one time group; assign intervening background at midpoints.
    groups = []
    for e in events:
        if not groups or e["start"] - groups[-1][-1]["end"] > 12:
            groups.append([])
        groups[-1].append(e)
    rng = random.Random(seed)
    order = list(range(len(groups)))
    rng.shuffle(order)
    roles = ["train"] * len(groups)
    for role in ("val", "test"):
        left = test_target if role == "test" and test_target is not None else target
        for i in order:
            if roles[i] == "train" and len(groups[i]) <= left:
                roles[i] = role
                left -= len(groups[i])
        if left:
            raise ValueError("No feasible grouped split")
    cuts = (
        [0]
        + [
            (a[-1]["end"] + b[0]["start"]) / 2
            for a, b in zip(groups, groups[1:], strict=False)
        ]
        + [duration]
    )
    result = []
    for i, (g, r) in enumerate(zip(groups, roles, strict=True)):
        if result and result[-1]["role"] == r:
            result[-1]["end"] = cuts[i + 1]
            result[-1]["events"].extend(g)
        else:
            result.append(dict(role=r, start=cuts[i], end=cuts[i + 1], events=g.copy()))
    return result


def train_windows(frames, labels):
    import numpy as np

    from basketball.features import FPS, motion_curve

    starts = []
    for e in labels:
        a, b = round(e["start"] * FPS), round(e["end"] * FPS)
        motion = motion_curve(frames[a:b])
        # For a one-second range, allow the 61-frame window one extra frame.
        starts.append(
            int(
                np.clip(a + motion.argmax() - HALF_WINDOW, a, max(a, b - WINDOW_FRAMES))
            )
        )
    return starts
