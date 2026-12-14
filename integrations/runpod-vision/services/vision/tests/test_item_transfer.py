"""Control sequences use known product detections, not measured camera accuracy."""
from types import SimpleNamespace as Record

import numpy as np
import pytest

from app.pipeline.analytics.item_transfer import ItemTransfer


@pytest.mark.parametrize("case", [
    "transfer", "empty_hand", "lost_bag", "side_entry", "no_withdrawal", "other_shopper",
    "changed_class", "lookalike", "returned", "one_inside", "still_visible", "weak_product",
])
def test_product_crossing(case):
    rule = ItemTransfer()
    shopper = Record(track_id=1, bbox=(40, 10, 110, 110))
    second = Record(track_id=2, bbox=(35, 10, 100, 110))
    shelf = Record(zone_id="s", contains_point=lambda p: p[0] < 43)
    bag = Record(class_id=26, bbox=(64, 61, 94, 98), confidence=.9)
    points = [(40, 48), (53, 45), (70, 55), (73, 63), (74, 70)] + [None] * 8
    if case == "side_entry":
        points[2] = (58, 64)
    if case == "one_inside":
        points[4] = None
    hits = []
    for i, point in enumerate(points):
        frame = np.zeros((140, 140, 3), np.uint8)
        hand = point or ((75, 66) if case == "no_withdrawal" else (100, 43))
        pose = [(0, 0, 0)] * 17
        pose[9] = (*hand, .95)
        poses = {1: pose}
        if case == "other_shopper":
            poses[2] = pose
        objects = [] if case == "lost_bag" and i >= 5 else [bag]
        if i >= 5 and case in ("returned", "still_visible"):
            point = (40, 48) if case == "returned" else (74, 70)
        if point and case != "empty_hand":
            x, y = point
            frame[y-4:y+4, x-4:x+4] = 255 if case == "lookalike" and i >= 3 else 70
            objects.append(Record(class_id=41 if case == "changed_class" and i >= 3 else 39,
                                  class_name="bottle", center=point, area=64,
                                  confidence=.34 if case == "weak_product" else .85,
                                  bbox=(x-4, y-4, x+4, y+4)))
        hits.extend(rule.update([shopper, second], [shelf], objects, poses, frame, i / 10, "cam"))
    assert len(hits) == int(case == "transfer")
    if hits:
        evidence = hits[0][2]
        assert evidence["entry_observations"] == 2 and evidence["observed_frames"] == 5
        assert evidence["item_class"] == "bottle" and evidence["requires_review"]


def test_item_evidence_can_upgrade_a_motion_alert(tmp_path):
    from app.pipeline.alerts.alert_manager import AlertManager
    store = Record(save=lambda _: None)
    manager = AlertManager(event_store=store, snapshot_dir=str(tmp_path))
    args = ("possible_concealment", "camera", 3, "review")
    assert manager.create(*args, evidence={"evidence_type": "shelf_to_body_motion"})
    assert manager.create(*args, evidence={"evidence_type": "item_bag_crossing"})
    assert not manager.create(*args, evidence={"evidence_type": "item_bag_crossing"})
