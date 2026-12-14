"""Small causal pose model. No pixels, absolute positions or track IDs as features."""
from __future__ import annotations

import json
from functools import lru_cache
from math import exp, isfinite
from pathlib import Path

WINDOW = 1.6
FEATURES = ("near_hip", "far_hip", "arm_extension", "hands_apart", "bent_arm",
            "body_tilt", "hand_height", "hand_offset", "hip_contact")


def describe(pose):
    """COCO-17 upper body in torso units. Unknown joints remain missing."""
    def point(j):
        x, y, score = pose[j]
        if score >= 0.3 and isfinite(x) and isfinite(y):
            return complex(x, y)

    def center(a, b):
        pair = [p for p in (point(a), point(b)) if p is not None]
        return sum(pair) / len(pair) if pair else None

    shoulders, hips = center(5, 6), center(11, 12)
    if shoulders is None or hips is None or abs(hips - shoulders) < 9:
        return None
    axis = hips - shoulders
    wrists, extension, bend = [], [], []
    for side in (0, 1):
        w, e, s = (point(i + side) for i in (9, 7, 5))
        if w is None:
            continue
        wrists.append((w - shoulders) / axis)
        if s is not None:
            extension.append(abs(w - s) / abs(axis))
            if e is not None:
                bend.append(abs(w - s) / max(1, abs(w - e) + abs(e - s)))
    if not wrists:
        return None
    distances = [abs(w - 1) for w in wrists]
    nearest = wrists[distances.index(min(distances))]
    return (min(distances), max(distances), max(extension, default=None),
            abs(wrists[0] - wrists[1]) if len(wrists) == 2 else None,
            min(bend, default=None), abs(axis.real) / abs(axis),
            nearest.real, abs(nearest.imag), float(min(distances) < 0.55))


def features(history):
    """Use observed samples only. Gaps and short tracks give no model vote."""
    if len(history) < 5 or history[-1][0] - history[0][0] < 0.5:
        return None
    vector = []
    for column in zip(*(row for _, row in history)):
        values = [max(-2.0, min(2.0, x)) for x in column if x is not None]
        if len(values) < 3:
            vector.extend([None] * 3)
            continue
        n = len(values) // 3
        vector.extend((sum(values) / len(values), max(values) - min(values),
                       (sum(values[-n:]) - sum(values[:n])) / n))
    return vector


def append(history, timestamp, pose):
    if history and (timestamp - history[-1][0] > 0.45 or timestamp <= history[-1][0]):
        history.clear()
    while history and timestamp - history[0][0] > WINDOW:
        history.popleft()
    sample = describe(pose)
    if sample is not None:
        history.append((timestamp, sample))
        return features(history)
    return None


@lru_cache(maxsize=1)
def model():
    return json.loads(Path(__file__).with_name("retail_motion.json").read_text(encoding="utf8"))


def score(vector, params=None):
    """A relative review score, never a probability of theft."""
    if vector is None:
        return None
    params = params or model()
    logit = params["bias"] + sum(
        weight * (value - mean)
        for value, weight, mean in zip(vector, params["weights"], params["means"], strict=True)
        if value is not None
    )
    return 1 / (1 + exp(-max(-30, min(30, logit))))
