"""Temporal shelf-to-pocket and shelf-to-bag evidence from observed wrists."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import hypot

from app.pipeline.analytics import retail_motion

BAG_CLASSES = {24, 26, 28}  # COCO backpack, handbag, suitcase


@dataclass
class HandTransfer:
    shelf: str
    start: tuple[float, float]
    reached_at: float
    last_reach: float
    reach_confidence: float
    samples: int = 1
    target: str = ""
    contact_at: float = 0.0
    contact_confidence: float = 0.0
    contact_samples: int = 0
    last_contact: tuple[float, float] | None = None
    last_contact_at: float = 0.0
    bag_samples: int = 0
    bag_confidence: float = 0.0
    last_bag_at: float = 0.0
    last_bag_wrist: tuple[float, float] | None = None
    occluded: bool = False
    visibility_dropped: bool = False
    withdrawn: bool = False
    motion_score: float | None = None
    recovered: bool = False


@dataclass
class BagGap:
    """A candidate only. Require a matching box after the gap before emitting."""
    box: tuple
    last_seen: float
    entered: float
    wrist: tuple
    confidence: float
    score: float
    scale: float
    person_box: tuple
    samples: int = 1
    hidden: bool = False
    returned: bool = False


class ConcealmentMotion:
    def __init__(self):
        self._hands: dict[tuple[int, int], HandTransfer] = {}
        self._poses = {}
        self._bags = deque(maxlen=128)
        self._gaps: dict[tuple[int, int], BagGap] = {}

    @staticmethod
    def _same_box(a, b):
        width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        intersection = width * height
        area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in (a, b))
        return intersection >= 0.55 * max(1, area - intersection)

    def _recent_opening(self, wrist, bbox, torso, ts):
        for seen, bag in reversed(self._bags):
            if ts - seen > 0.4:
                break
            if (self._bag_target(wrist, [bag], bbox, torso)
                    and any(0 < seen - t <= 0.4 and self._same_box(bag.bbox, other.bbox)
                            for t, other in self._bags)):
                return seen, bag.bbox
        return None

    @staticmethod
    def _midpoint(keypoints, indices):
        points = [(x, y) for x, y, score in (keypoints[index] for index in indices) if score >= 0.35]
        if not points:
            return None
        return (sum(x for x, _ in points) / len(points), sum(y for _, y in points) / len(points))

    @staticmethod
    def _bag_target(wrist, bags, bbox, scale):
        x, y = wrist
        x1, y1, x2, y2 = bbox
        for bag in bags:
            bx, by = bag.center
            if not (x1 - scale <= bx <= x2 + scale and y1 <= by <= y2 + scale * 0.4):
                continue
            left, top, right, bottom = bag.bbox
            # Allow for the opening above the visible fabric and the few
            # pixels of wrist/box jitter common in compressed video.
            opening_margin = min(scale * 0.24, (bottom - top) * 0.36)
            if left <= x <= right and top - opening_margin <= y <= bottom:
                return True
        return False

    def _recover(self, key, pose, bags, ts, bbox):
        """Check both sides of an occlusion, including frames without a pose."""
        gap = self._gaps.get(key)
        if not gap:
            return None
        if not self._same_box(gap.person_box, bbox):
            self._gaps.pop(key)
            return None
        gap.returned |= any(self._same_box(gap.box, b.bbox) for b in bags)
        if pose is not None:
            x, y, visibility = pose[key[1]]
            if visibility < 0.30:
                gap.hidden = True
            elif hypot(x - gap.wrist[0], y - gap.wrist[1]) <= gap.scale * 0.16:
                gap.samples += 1
            else:
                self._gaps.pop(key)
                return None
        if not (gap.returned and gap.hidden and gap.samples >= 2 and ts - gap.entered >= 0.65):
            return None
        state = self._hands.pop(key)
        self._gaps.pop(key)
        state.target, state.recovered, state.occluded = "bag", True, True
        state.bag_samples, state.bag_confidence = gap.samples, gap.confidence
        state.contact_at, state.motion_score = gap.entered, gap.score
        return state

    def update(self, tracks, shelves, detections, observations, ts):
        self._hands = {key: state for key, state in self._hands.items()
                       if ts - max(state.last_reach, state.contact_at) <= 3.0}
        bags = [item for item in detections if item.class_id in BAG_CLASSES]
        while self._bags and ts - self._bags[0][0] > 0.8:
            self._bags.popleft()
        self._poses = {i: h for i, h in self._poses.items() if h and ts - h[-1][0] <= 0.45}
        self._gaps = {k: g for k, g in self._gaps.items()
                      if k in self._hands and ts - g.last_seen <= 1.1}
        hits = []
        for track in tracks:
            pose = observations.get(track.track_id)
            for wrist_id in (9, 10):
                result = self._recover((track.track_id, wrist_id), pose, bags, ts, track.bbox)
                if result:
                    hits.append((track, result, wrist_id))
            if pose is None:
                continue
            history = self._poses.setdefault(track.track_id, deque(maxlen=32))
            score = retail_motion.score(retail_motion.append(history, ts, pose))
            hips = self._midpoint(pose, (11, 12))
            shoulders = self._midpoint(pose, (5, 6))
            if hips is None or shoulders is None:
                continue
            arm = (hips[0] - shoulders[0], hips[1] - shoulders[1])
            torso = hypot(*arm)
            if torso < 9:
                continue
            for wrist_id, hip_id in ((9, 11), (10, 12)):
                x, y, visibility = pose[wrist_id]
                wrist = (x, y)
                key = (track.track_id, wrist_id)
                state = self._hands.get(key)
                # An entering wrist is partly hidden by the bag opening. Keep
                # weaker points there without treating them as shelf reaches.
                inside_bag = visibility >= 0.30 and self._bag_target(wrist, bags, track.bbox, torso)
                if key in self._gaps:
                    # Let direct observations take priority over gap recovery.
                    if not inside_bag:
                        continue
                    self._gaps.pop(key)
                if (state and not state.target and state.samples >= 2 and ts - state.last_reach <= 2.4
                        and not inside_bag and visibility >= 0.38 and score is not None and score >= 0.8
                        and hypot(x - state.start[0], y - state.start[1]) >= max(8.0, torso * 0.34)):
                    opening = self._recent_opening(wrist, track.bbox, torso, ts)
                    if opening:
                        seen, box = opening
                        self._gaps[key] = BagGap(box, seen, ts, wrist, visibility, score, torso, track.bbox)
                        continue
                if state and state.last_bag_wrist and not inside_bag and visibility >= 0.38:
                    # A brief box dropout at the same opening must not turn
                    # this contact into a new shelf reach. Count only frames
                    # with an observed bag when confirming the transfer.
                    last_x, last_y = state.last_bag_wrist
                    if ts - state.last_bag_at <= 0.25 and hypot(x - last_x, y - last_y) <= torso * 0.16:
                        continue
                if visibility < 0.38 and not inside_bag:
                    if state and state.target:
                        state.occluded = True
                else:
                    rx, ry = x - shoulders[0], y - shoulders[1]
                    level = (rx * arm[0] + ry * arm[1]) / torso**2
                    lateral = abs(rx * arm[1] - ry * arm[0]) / torso**2
                    hx, hy, hip_confidence = pose[hip_id]
                    near_hip = hip_confidence >= 0.35 and hypot(x - hx, y - hy) <= torso * 0.64
                    pocket = 0.7 <= level <= 1.38 and (lateral <= 0.56 or near_hip)
                    target = "bag" if inside_bag else ("clothing" if pocket else "")
                    shelf = next((zone for zone in shelves if zone.contains_point(wrist)), None)
                    external_reach = shelf and not target and (lateral >= 0.48 or level < 0.65)
                    if external_reach:
                        if (not state or state.target or state.shelf != shelf.zone_id
                                or ts - state.last_reach > 0.5):
                            self._hands[key] = HandTransfer(shelf.zone_id, wrist, ts, ts, visibility)
                        else:
                            state.samples += 1
                            state.last_reach = ts
                            state.reach_confidence = max(state.reach_confidence, visibility)
                            if hypot(x - hips[0], y - hips[1]) > hypot(state.start[0] - hips[0], state.start[1] - hips[1]):
                                state.start = wrist
                        continue
                    if not state:
                        continue
                    if target and state.samples >= 2 and (state.target or ts - state.last_reach <= 2.4):
                        travel = hypot(wrist[0] - state.start[0], wrist[1] - state.start[1])
                        if travel >= max(8.0, torso * 0.34):
                            if not state.target:
                                state.target = target
                                state.contact_at = ts
                                state.motion_score = score
                            if target == "bag":
                                state.target = "bag"
                                if ts - state.last_bag_at > 0.75:
                                    state.bag_samples = 0
                                    state.bag_confidence = 0.0
                                state.bag_samples += 1
                                state.bag_confidence = max(state.bag_confidence, visibility)
                                state.last_bag_at = ts
                                state.last_bag_wrist = wrist
                            state.contact_samples += 1
                            state.contact_confidence = max(state.contact_confidence, visibility)
                            state.last_contact = wrist
                            state.last_contact_at = ts
                    elif state.target:
                        # A quick tuck can end with the hand emerging while
                        # the item stays hidden. Preserve that evidence until
                        # confirmation unless the hand returns to a shelf.
                        if state.last_contact is not None and ts - state.last_contact_at <= 0.45:
                            jump = hypot(x - state.last_contact[0], y - state.last_contact[1])
                            state.visibility_dropped |= (jump > torso * 0.65
                                                        and visibility <= state.contact_confidence - 0.15)
                        bag_contact = state.bag_samples >= 2 and (state.withdrawn or ts - state.last_bag_at <= 0.45)
                        if shelf or state.contact_samples < 2 or not (
                            bag_contact or state.occluded or state.visibility_dropped
                        ):
                            self._hands.pop(key, None)
                            continue
                        state.withdrawn = True
                if state and state.target and ts - state.contact_at >= 0.65:
                    if state.target == "bag":
                        confirmed = (state.bag_samples >= 2 and state.bag_confidence >= 0.38
                                     and (state.withdrawn or state.occluded or state.bag_samples >= 3))
                    else:
                        confirmed = state.contact_samples >= 3 or ((state.occluded or state.visibility_dropped)
                                                                  and state.contact_samples >= 2)
                    if confirmed:
                        self._hands.pop(key, None)
                        hits.append((track, state, wrist_id))
        self._bags.extend((ts, bag) for bag in bags)
        return hits
