"""Regression checks for the causal motion model and interrupted bag detection."""
from collections import deque
from types import SimpleNamespace

import pytest

from app.pipeline.analytics import retail_motion
from app.pipeline.analytics.concealment_motion import ConcealmentMotion


def pose(wrist):
    points = [(0, 0, 0.0)] * 17
    points[5:7] = [(88, 58, 0.9), (112, 58, 0.9)]
    points[11:13] = [(92, 108, 0.9), (108, 108, 0.9)]
    points[9] = wrist
    return points


def test_relative_features_and_missing_poses():
    points = pose((63, 80, 0.95))
    transformed = [(2 * x + 50, 2 * y - 10, conf) for x, y, conf in points]
    assert retail_motion.describe(points) == retail_motion.describe(transformed)
    history = deque()
    for i in range(8):
        vector = retail_motion.append(history, i / 10, points)
    assert len(vector) == 3 * len(retail_motion.FEATURES)
    assert 0 < retail_motion.score(vector) < 1
    assert retail_motion.append(history, 0.8, pose((0, 0, 0))) is None
    assert retail_motion.append(history, 2, points) is None
    assert len(history) == 1


@pytest.mark.parametrize("case", ["bridge", "no_return", "different_bag", "weak_model",
                                  "one_sighting", "no_occlusion", "hand_back", "one_wrist", "expired", "moved"])
def test_interrupted_bag_contact(case, monkeypatch):
    detector = ConcealmentMotion()
    monkeypatch.setattr(retail_motion, "score", lambda _: 0.4 if case == "weak_model" else 0.94)
    person = SimpleNamespace(track_id=1, bbox=(70, 40, 130, 170))
    shelf = SimpleNamespace(zone_id="shelf", contains_point=lambda p: p[0] <= 65)
    bag = SimpleNamespace(class_id=26, center=(135, 112), bbox=(125, 98, 148, 125))
    other = SimpleNamespace(class_id=26, center=(170, 112), bbox=(160, 98, 180, 125))
    reach, contact, hidden = (60, 78, 0.9), (135, 104, 0.75), (0, 0, 0.1)
    hits = []
    for i in range(17):
        items = []
        wrist = reach if i < 6 else None
        if i == 5 or (i == 4 and case != "one_sighting"):
            items = [bag]
        if i == 6 or (i == 9 and case != "one_wrist"):
            wrist = contact
        if i == 7 and case != "no_occlusion":
            wrist = hidden
        if i == 10 and case == "hand_back":
            wrist = reach
        if i == 10 and case == "moved":
            person.bbox = (150, 40, 210, 170)
        if i >= 11 and case != "no_return":
            items = [other if case == "different_bag" else bag]
        ts = i / 10 + (2 if case == "expired" and i >= 11 else 0)
        hits.extend(detector.update([person], [shelf], items, {1: pose(wrist)} if wrist else {}, ts))
    assert len(hits) == int(case == "bridge")
    if hits:
        state = hits[0][1]
        assert state.recovered and state.target == "bag" and state.bag_samples == 2
        assert state.motion_score == 0.94 and state.occluded
