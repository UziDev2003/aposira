"""Track a product that becomes recognizable only after leaving a display."""
from dataclasses import dataclass
from math import dist

from .concealment_motion import ConcealmentMotion


@dataclass
class Entry:
    shelf: str
    pickup: tuple
    bag: tuple
    first: object
    last: object
    appearance: object
    confidence: float
    start: float
    seen: float
    observations: int = 1
    last_hidden: float | None = None
    hidden: int = 0
    withdrew: int = 0


class RimOcclusion:
    """Look for progressive occlusion, not just a disappearing detection."""

    def __init__(self):
        self.reaches = {}
        self.entries = {}
        self.bags = {}

    def update(self, hands, shelves, bags, products, now, camera):
        self.reaches = {k: v for k, v in self.reaches.items() if now - v[0] < 4.0}
        # Some shoppers keep a hand inside the bag for several seconds.
        # Extend the withdrawal window only with fresh, continuous bag evidence.
        self.entries = {k: v for k, v in self.entries.items()
                        if now - v.start < 5 and (now - v.seen < .6 if v.last_hidden is None
                                                  else now - v.last_hidden < .6)}
        self.bags = {k: v for k, v in self.bags.items() if now - v[0] < .55}
        for person, side, wrist, reach in hands:
            key = camera, person.track_id, side
            for shelf in shelves:
                if shelf.contains_point(wrist):
                    self.reaches[key] = now, shelf.zone_id, wrist
            if key not in self.reaches and key not in self.entries:
                continue
            nearby = [b for b in bags if b.bbox[0] - reach < wrist[0] < b.bbox[2] + reach
                      and abs(b.bbox[1] - wrist[1]) < 2 * reach]
            if len(nearby) == 1:
                self.bags[key] = now, nearby[0]
            if key not in self.bags or len(nearby) > 1:
                continue
            bag = self.bags[key][1]
            left, top, right, bottom = bag.bbox
            entry = self.entries.get(key)
            if entry and not ConcealmentMotion._same_box(entry.bag, bag.bbox):
                self.entries.pop(key)
                continue
            items = [(o, hist) for o, hist in products if dist(o.center, wrist) <= 1.05 * reach
                     and left < o.center[0] < right
                     and abs(o.bbox[3] - top) <= .4 * (bottom - top)]
            if len(items) > 1 or any(p.track_id != person.track_id and dist(wrist, pt) < 2 * reach
                                     for p, _, pt, _ in hands):
                self.entries.pop(key, None)
                continue
            if items:
                item, hist = items[0]
                if entry is None:
                    reached, zone, point = self.reaches[key]
                    height = item.bbox[3] - item.bbox[1]
                    if (now - reached < .2 or dist(point, wrist) < reach or height < .55 * reach
                            or item.bbox[1] >= top or item.area > (reach * 2.5) ** 2):
                        continue
                    self.entries[key] = Entry(zone, point, bag.bbox, item, item, hist,
                                              min(float(item.confidence), float(bag.confidence)), now, now)
                    continue
                if (entry.hidden or now - entry.seen > .4 or item.class_id != entry.first.class_id
                        or (entry.appearance is not None and hist is not None and float(hist @ entry.appearance) < .55)
                        or dist(item.center, entry.last.center) > reach or
                        abs(item.center[0] - entry.first.center[0]) > .65 * reach):
                    self.entries.pop(key)
                    continue
                entry.observations += 1
                entry.seen, entry.last = now, item
                entry.confidence = min(entry.confidence, float(item.confidence))
                continue
            if not entry or entry.observations < 3:
                continue
            first, last = entry.first, entry.last
            height = first.bbox[3] - first.bbox[1]
            # The lower edge stalls near the rim as the visible top descends.
            # A rigid translation across the front of the bag fails this test.
            if (last.bbox[1] - first.bbox[1] < height * .22
                    or abs(last.bbox[3] - first.bbox[3]) > height * .33
                    or last.bbox[3] - last.bbox[1] > height * .82
                    or abs(last.bbox[3] - top) > .3 * (bottom - top)):
                continue
            if any(o.class_id == first.class_id and
                   (min(dist(o.center, wrist), dist(o.center, last.center)) < 2 * reach
                    or dist(o.center, entry.pickup) < reach) for o, _ in products):
                self.entries.pop(key)
                continue
            if not nearby:
                continue
            entry.last_hidden = now
            entry.hidden += 1
            outside = not (left <= wrist[0] <= right and top <= wrist[1] <= bottom)
            entry.withdrew = entry.withdrew + 1 if outside and dist(wrist, last.center) > reach else 0
            if entry.hidden >= 4 and entry.withdrew >= 2 and now - entry.seen >= .4:
                self.entries.pop(key)
                self.reaches.pop(key, None)
                yield person, side, dict(
                    evidence_type="item_occlusion_at_rim", target="bag", item_class=first.class_name,
                    shelf_zone=entry.shelf, item_visually_tracked=True, requires_review=True,
                    observed_frames=entry.observations, hidden_frames=entry.hidden,
                    first_item_position=first.center, last_item_position=last.center,
                    hand_withdrawn=True, minimum_confidence=entry.confidence,
                )
