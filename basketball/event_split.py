"""Grouped time split shared by the multi-game experiments."""

import random

from basketball.features import FPS, HALF_WINDOW, WINDOW_FRAMES, motion_curve

MADE_TAIL_SECONDS = 1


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


def labeled_window(
    frames, event: dict, *, tail_seconds: int = 0
) -> tuple[int, int, float]:
    """Find a motion peak for sampling without changing the human label."""
    a = round(event["start"] * FPS)
    b = min(len(frames), round((event["end"] + tail_seconds) * FPS))
    motion = motion_curve(frames[a:b])
    local_peak = int(motion.argmax())
    peak = a + local_peak
    # For a one-second annotation the 61st frame can fall just past the label.
    start = max(a, min(peak - HALF_WINDOW, b - WINDOW_FRAMES))
    return start, peak, float(motion[local_peak])


def train_windows(frames, labels, *, tail_seconds: int = 0) -> list[int]:
    return [
        labeled_window(frames, event, tail_seconds=tail_seconds)[0] for event in labels
    ]
