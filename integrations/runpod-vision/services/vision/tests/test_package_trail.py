from types import SimpleNamespace as Record

import numpy as np
import pytest

from app.pipeline.analytics.item_transfer import ItemTransfer


@pytest.mark.parametrize("case", ["rim", "no_bag", "no_shelf", "empty_hand", "still_held",
                                  "returned", "stationary", "no_withdrawal", "other_hand"])
def test_patch_review_requires_motion_and_disappearance(case):
    rule = ItemTransfer()
    shopper = Record(track_id=1, bbox=(20, 20, 190, 270))
    shelf = Record(zone_id="s", contains_point=lambda p: p[0] <= 65)
    bag = Record(class_id=24, bbox=(110, 100, 180, 200), confidence=.8)
    hits = []
    for index, point in enumerate([(50, 90), (65, 86), (86, 84), (108, 84), (120, 85), (130, 94)]
                                  + [None] * 8):
        frame = np.zeros((300, 240, 3), np.uint8)
        wrist = point or ((130, 110) if index < 9 or case == "no_withdrawal" else (180, 70))
        if case == "still_held":
            point = wrist
        if case == "returned" and index >= 6:
            point = (50, 90)
        if case == "stationary":
            point = (50, 90)
        if point and case != "empty_hand":
            x, y = point
            frame[y-6:y+6, x-6:x+6] = [0, 220, 240]
        pose = [(0, 0, 0)] * 17
        pose[10 if case == "other_hand" and index >= 3 else 9] = (*wrist, .95)
        hits.extend(rule.update([shopper], [] if case == "no_shelf" else [shelf],
                                [] if case == "no_bag" else [bag], {1: pose}, frame, index / 10, "cam"))
    assert len(hits) == int(case == "rim")
    if hits:
        evidence = hits[0][2]
        assert evidence["evidence_type"] == "package_at_rim"
        assert not evidence["item_visually_tracked"]
        assert evidence["requires_review"] and evidence["hand_withdrawn"]
