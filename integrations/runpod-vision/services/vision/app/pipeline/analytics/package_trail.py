"""Class-independent visual cues for packages missing from a detector's label set."""
from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

from .concealment_motion import ConcealmentMotion


@dataclass
class Patch:
    center: tuple
    hue: float
    area: int


def patches(frame, wrist, radius):
    """Find compact high-chroma regions in the hand crop, excluding low contrast skin tones."""
    x, y = map(int, wrist)
    r = int(radius * 1.4)
    left, top = max(0, x - r), max(0, y - r)
    crop = frame[top:y + r, left:x + r]
    if min(crop.shape[:2]) < 12:
        return []
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 165, 185), (179, 255, 255))
    mask |= cv2.inRange(hsv, (16, 130, 110), (179, 255, 255))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    found = []
    for k in range(1, len(stats)):
        u, v, w, h, area = map(int, stats[k])
        if not max(45, radius ** 2 * .024) <= area <= radius ** 2 * .8:
            continue
        center = (float(centers[k][0] + left), float(centers[k][1] + top))
        if dist(center, wrist) > radius or min(w, h) < 5 or area < .28 * w * h:
            continue
        hues = hsv[:, :, 0][labels == k].astype(float)
        # Red spans both ends of OpenCV's hue axis.
        hue = float((np.median((hues + 30) % 180) - 30) % 180)
        found.append(Patch(center, hue, area))
    return found


@dataclass
class Trail:
    shelf: str
    start: tuple
    wrist: tuple
    first: Patch
    last: Patch
    seen: float
    started: float
    count: int = 1
    contacts: int = 0
    hidden: int = 0
    bag: tuple | None = None
    confidence: float = 0
    highest_y: float = 0
    dipped: bool = False


def similar(a, b):
    return abs((a.hue - b.hue + 90) % 180 - 90) < 8 and .18 <= b.area / a.area <= 4


class PackageTrail:
    """Review cue only. A patch disappearing near a bag cannot prove depth or intent."""

    def __init__(self):
        self.trails = {}

    def update(self, frame, hands, shelves, bags, now, camera):
        self.trails = {k: t for k, t in self.trails.items()
                       if now - t.started < 8 and now - t.seen <= (1.8 if t.contacts else .4)}
        for person, side, wrist, reach in hands:
            if reach < 24:
                continue
            key = camera, person.track_id, side
            if any(p.track_id != person.track_id and dist(pt, wrist) < reach * 1.5
                   for p, _, pt, _ in hands):
                self.trails.pop(key, None)
                continue
            trail = self.trails.get(key)
            regions = patches(frame, wrist, reach)
            # A stationary display label must not monopolize a wrist as a package moves away.
            if (trail and not trail.contacts and dist(trail.start, trail.last.center) < reach * .22
                    and any(p.area > 1.65 * trail.last.area and not similar(p, trail.last) for p in regions)):
                self.trails.pop(key)
                trail = None
            if trail is None:
                for region in sorted(regions, key=lambda p: -p.area):
                    shelf = next((s for s in shelves if s.contains_point(region.center)), None)
                    if shelf and not any(self._at_bag(region.center, b.bbox) for b in bags):
                        self.trails[key] = Trail(shelf.zone_id, region.center, wrist, region,
                                                 region, now, now, highest_y=region.center[1])
                        break
                continue
            choices = [p for p in regions if similar(trail.first, p)
                       and dist(p.center, trail.last.center) <= reach * 1.35]
            if len(choices) > 1 or (choices and trail.hidden >= 2):
                self.trails.pop(key)
                continue
            if choices:
                region = choices[0]
                trail.last, trail.seen = region, now
                trail.count += 1
                trail.hidden = 0
                trail.highest_y = min(trail.highest_y, region.center[1])
                if dist(trail.start, region.center) < .65 * reach or dist(trail.wrist, wrist) < .45 * reach:
                    continue
                matching = [b for b in bags if self._at_bag(region.center, b.bbox)
                            and (not trail.bag or ConcealmentMotion._same_box(trail.bag, b.bbox))]
                if matching:
                    bag = max(matching, key=lambda b: b.confidence)
                    trail.bag = bag.bbox
                    trail.confidence = max(trail.confidence, float(bag.confidence))
                    trail.contacts += 1
                elif trail.bag and not self._at_bag(region.center, trail.bag):
                    self.trails.pop(key)
                continue
            if trail.count < 4 or not trail.bag or trail.contacts < 2:
                continue
            nearby = [b for b in bags if ConcealmentMotion._same_box(trail.bag, b.bbox)]
            if not nearby:
                continue
            # Check for a product left at the rim, returned to the display or still carried.
            if any(similar(trail.first, p) for p in regions + patches(frame, trail.last.center, reach)
                   + patches(frame, trail.start, reach * .7)):
                self.trails.pop(key)
                continue
            trail.hidden += 1
            left, top, right, bottom = trail.bag
            if left <= wrist[0] <= right and top - .14 * (bottom - top) <= wrist[1] < bottom:
                trail.dipped |= wrist[1] > trail.highest_y + .18 * reach
            if (trail.dipped and trail.hidden >= 3 and now - trail.seen >= .35
                    and dist(wrist, trail.last.center) > .8 * reach
                    and not (left <= wrist[0] <= right and top <= wrist[1] <= bottom)):
                self.trails.pop(key)
                yield person, side, dict(
                    evidence_type="package_at_rim", target="bag", shelf_zone=trail.shelf,
                    observed_frames=trail.count, entry_observations=trail.contacts,
                    hidden_frames=trail.hidden, hand_withdrawn=True, requires_review=True,
                    minimum_confidence=min(.75, trail.confidence), item_visually_tracked=False,
                    first_item_position=trail.start, last_item_position=trail.last.center,
                )

    @staticmethod
    def _at_bag(point, box):
        x, y = point
        left, top, right, bottom = box
        return left <= x <= right and -.24 <= (y - top) / max(1, bottom - top) <= .40
