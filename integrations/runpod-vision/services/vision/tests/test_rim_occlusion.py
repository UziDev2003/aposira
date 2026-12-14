import pytest
from types import SimpleNamespace as Obj

from app.pipeline.analytics.rim_occlusion import RimOcclusion


@pytest.mark.parametrize("case", ["entry", "slow_withdrawal", "missing_interval", "translate", "return", "other_wrist", "no_shelf", "still_held",
                                  "no_bag", "other_product", "no_withdrawal", "few_samples"])
def test_progressive_occlusion(case):
    tracker = RimOcclusion()
    shelf = Obj(zone_id="display", contains_point=lambda p: p[0] > 210)
    person = Obj(track_id=3)
    bag = Obj(bbox=(50, 160, 160, 270), confidence=.8)
    hits = []
    for i in range(42 if case in ("slow_withdrawal", "missing_interval") else 19):
        if case == "missing_interval" and 16 <= i < 30:
            continue
        withdraw = 34 if case in ("slow_withdrawal", "missing_interval") else 11
        wrist = (240, 130) if i < 2 else (100, 140) if i < withdraw or case == "no_withdrawal" else (190, 108)
        hand = (person, 10 if i >= 4 and case == "other_wrist" else 9, wrist, 45)
        products = []
        if 4 <= i <= 8 or (i > 9 and case in ("return", "still_held")):
            top = 85 + (i - 4) * 10
            bottom = top + 80 if case == "translate" else 165
            center = (100, (top + bottom)//2) if i <= 8 else (240, 130) if case == "return" else wrist
            if case != "few_samples" or i >= 7:
                item = Obj(center=center, bbox=(90, top, 110, bottom), area=1500,
                           class_id=50 if i >= 6 and case == "other_product" else 39,
                           class_name="bottle", confidence=.85)
                products.append((item, None))
        hits.extend(tracker.update([hand], [] if case == "no_shelf" else [shelf],
                                   [] if case == "no_bag" else [bag], products, i / 10, "cam"))
    assert len(hits) == int(case in ("entry", "slow_withdrawal"))
    if hits:
        assert hits[0][2]["evidence_type"] == "item_occlusion_at_rim"
        assert hits[0][2]["observed_frames"] == 5
