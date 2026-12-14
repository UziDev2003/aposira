"""Corroborate product motion independently of the pose-only review rule.

An image-plane crossing is evidence for review. A monocular view cannot
establish depth, intent, ownership, or payment.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist

import numpy as np

from .package_trail import PackageTrail
from .rim_occlusion import RimOcclusion
from .concealment_motion import BAG_CLASSES, ConcealmentMotion


def _appearance(frame, item):
    x, y, r, b = map(int, item.bbox)
    patch = frame[max(0, y):b, max(0, x):r]
    if min(patch.shape[:2]) < 5:
        return None
    indices = (patch // 64) @ np.array([16, 4, 1], dtype=np.uint8)
    hist = np.bincount(indices.ravel(), minlength=64)
    return np.sqrt(hist / hist.sum())


@dataclass
class _Product:
    shelf: str
    label: str
    cls: int
    origin: tuple
    center: tuple
    area: int
    appearance: np.ndarray
    confidence: float
    started: float
    seen: float
    count: int = 1
    bag: tuple | None = None
    entered: int = 0
    hidden: int = 0
    withdrawn: int = 0


class ItemTransfer:
    """Track a distinct detected product with the same shopper and wrist."""

    def __init__(self):
        self.pending = {}
        self.packages = PackageTrail()
        self.rim = RimOcclusion()

    def update(self, tracks, shelves, objects, poses, frame, now, camera):
        self.pending = {k: p for k, p in self.pending.items()
                        if now - p.started < 6 and now - p.seen <= (1.6 if p.entered >= 2 else 0.36)}
        if frame is None or not shelves or poses is None:
            return
        # A single bag often has both a backpack and handbag prediction.
        # Collapse only overlapping detections, preserving genuinely ambiguous bags.
        bags = []
        for obj in sorted((o for o in objects if o.class_id in BAG_CLASSES and o.confidence >= .5),
                          key=lambda o: -o.confidence):
            if not any(ConcealmentMotion._same_box(b.bbox, obj.bbox) for b in bags):
                bags.append(obj)
        products = [(o, _appearance(frame, o)) for o in objects
                    if o.class_id != 0 and o.class_id not in BAG_CLASSES and o.confidence >= 0.5]
        hands = []
        for person in tracks:
            pose = poses.get(person.track_id)
            if pose is None:
                continue
            height = person.bbox[3] - person.bbox[1]
            for side in (9, 10):
                if pose[side][2] >= 0.5:
                    hands.append((person, side, pose[side][:2], max(6, 0.14 * height)))
        yield from self.rim.update(hands, shelves, bags, products, now, camera)
        yield from self.packages.update(frame, hands, shelves, bags, now, camera)
        for person, side, wrist, reach in hands:
            key = camera, person.track_id, side
            state = self.pending.get(key)
            close = [(o, hist) for o, hist in products if dist(o.center, wrist) <= reach]
            if len(close) > 1 or (close and any(
                    other.track_id != person.track_id and dist(close[0][0].center, point) <= radius
                    for other, _, point, radius in hands)):
                self.pending.pop(key, None)
                continue
            if not close:
                if state and state.entered >= 2:
                    evidence = self._withdrawal(state, wrist, reach, bags, products, now)
                    if evidence is not None:
                        self.pending.pop(key, None)
                        if evidence:
                            yield person, side, evidence
                continue
            item, hist = close[0]
            if hist is None or item.area > (reach * 2.5) ** 2:
                self.pending.pop(key, None)
                continue
            if state is None:
                shelf = next((s for s in shelves if s.contains_point(item.center)), None)
                if shelf and not any(self._inside(item.center, b.bbox) for b in bags):
                    self.pending[key] = _Product(shelf.zone_id, item.class_name, item.class_id,
                                                 item.center, item.center, item.area, hist,
                                                 float(item.confidence), now, now)
                continue
            if (state.cls != item.class_id or not 0.45 <= item.area / state.area <= 2.2
                    or float(hist @ state.appearance) < 0.65 or dist(item.center, state.center) > reach * 1.9
                    or now - state.seen > 0.36 or state.hidden):
                self.pending.pop(key, None)
                continue
            state.count += 1
            state.confidence = min(state.confidence, float(item.confidence))
            prior, state.center, state.seen = state.center, item.center, now
            matches = [b for b in bags if self._inside(item.center, b.bbox)
                       and (state.bag is None or ConcealmentMotion._same_box(state.bag, b.bbox))]
            if len(matches) != 1:
                if state.entered:
                    self.pending.pop(key, None)
                else:
                    x, y = item.center
                    approaching = [b for b in bags if b.bbox[0] <= x <= b.bbox[2]
                                   and 0 < b.bbox[1] - y <= 1.9 * reach]
                    state.bag = approaching[0].bbox if len(approaching) == 1 else None
                continue
            bag = matches[0]
            left, top, right, bottom = bag.bbox
            if not state.entered:
                # Require an approach from above, then descent past the rim
                # of a bag already seen in the preceding observation.
                if (state.count < 3 or prior[1] >= top or not left <= prior[0] <= right
                        or dist(state.origin, item.center) < reach or state.bag is None):
                    self.pending.pop(key, None)
                    continue
            elif item.center[1] < top + (bottom - top) * 0.15:
                continue
            state.bag = bag.bbox
            state.entered += 1
            state.confidence = min(state.confidence, float(bag.confidence))

    @staticmethod
    def _inside(point, box):
        return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]

    @staticmethod
    def _withdrawal(state, wrist, reach, bags, products, now):
        matching = [b for b in bags if ConcealmentMotion._same_box(state.bag, b.bbox)]
        if len(matching) != 1 or any(o.class_id == state.cls and
                min(dist(o.center, state.origin), dist(o.center, state.center),
                    dist(o.center, wrist)) <= reach * 1.5 for o, _ in products):
            return {}
        state.bag = matching[0].bbox
        state.hidden += 1
        outside = not ItemTransfer._inside(wrist, state.bag) and dist(wrist, state.center) > reach
        state.withdrawn = state.withdrawn + 1 if outside else 0
        if state.hidden >= 4 and state.withdrawn >= 2 and now - state.seen >= 0.45:
            return dict(evidence_type="item_bag_crossing", target="bag", item_visually_tracked=True,
                        item_class=state.label, shelf_zone=state.shelf, observed_frames=state.count,
                        entry_observations=state.entered, hidden_frames=state.hidden,
                        first_item_position=state.origin, last_item_position=state.center,
                        hand_withdrawn=True, minimum_confidence=state.confidence, requires_review=True)
        return None
