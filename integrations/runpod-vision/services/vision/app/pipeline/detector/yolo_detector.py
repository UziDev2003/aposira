"""
YOLOv8 Human Detector Module
============================
Provides fast and accurate person detection using Ultralytics YOLOv8.
"""

import os
import time
from collections import deque
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import cv2
import numpy as np

from .shared_model import load_model
from app.pipeline.analytics.concealment_motion import BAG_CLASSES


@dataclass
class Detection:
    """Represents a single detection with bounding box and confidence."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2

    @property
    def bbox_xywh(self) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2, x2 - x1, y2 - y1)

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


def _overlap(first: Detection, second: Detection) -> float:
    left = max(first.bbox[0], second.bbox[0])
    top = max(first.bbox[1], second.bbox[1])
    right = min(first.bbox[2], second.bbox[2])
    bottom = min(first.bbox[3], second.bbox[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    return intersection / max(1, first.area + second.area - intersection)


class YOLODetector:
    """YOLOv8-based person detector for retail analytics."""

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        model_size: str = "s",
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "cuda",
        model_path: Optional[str] = None
    ):
        self.model_size = model_size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.inference_times: deque[float] = deque(maxlen=120)
        self.frame_count = 0

        self.model = load_model(model_path or f"yolov8{model_size}.pt", device)
        self.class_names = self.model.names

    def detect(self, frame: np.ndarray, classes: Optional[List[int]] = None) -> List[Detection]:
        return self._detect(frame, classes, self.confidence_threshold)

    def detect_for_tracking(self, frame: np.ndarray, classes: List[int]) -> tuple[List[Detection], List[Detection]]:
        # Weak person detections can maintain an existing track during occlusion.
        # Products and bags still require the configured detection confidence.
        detections = self._detect(frame, classes, min(self.confidence_threshold, 0.2))
        accepted = [item for item in detections if item.class_id == self.PERSON_CLASS_ID
                    or item.confidence >= self.confidence_threshold]
        # Only the temporal wrist rule can use these bags. It requires multiple
        # contacts after a separate shelf reach before raising an alert.
        uncertain_bags = [item for item in detections if item.class_id in BAG_CLASSES
                          and 0.24 <= item.confidence < self.confidence_threshold]
        return accepted, uncertain_bags

    def _detect(self, frame, classes, confidence):
        if classes is None:
            classes = [self.PERSON_CLASS_ID]

        start_time = time.perf_counter()
        results = self._predict(frame, classes, confidence=confidence)
        self.inference_times.append(time.perf_counter() - start_time)
        self.frame_count += 1
        return self._parse_result(results[0]) if results else []

    def _predict(self, frames, classes, max_det=100, confidence=None, crop_size=None):
        # Explicitly restore full-frame resolution after a smaller crop batch.
        size = crop_size if crop_size and os.getenv("VISION_COMPACT_CROPS") == "1" else 640
        return self.model(frames, conf=self.confidence_threshold if confidence is None else confidence,
                          iou=self.iou_threshold, classes=classes, verbose=False, device=self.device,
                          max_det=max_det, imgsz=size)

    def _parse_result(self, result, left=0, top=0) -> List[Detection]:
        if result.boxes is None:
            return []
        detections = []
        for box in result.boxes.data.cpu().numpy():
            x1, y1, x2, y2 = map(int, box[:4])
            class_id = int(box[-1])
            detections.append(Detection(
                class_id=class_id,
                class_name=self.class_names.get(class_id, f"class_{class_id}"),
                confidence=float(box[-2]),
                bbox=(x1 + left, y1 + top, x2 + left, y2 + top),
            ))
        return detections

    def detect_shelf_items(self, frame, tracks, shelves, classes, detections) -> List[Detection]:
        """Run one zoomed pass around up to two shoppers next to a shelf."""
        object_classes = [class_id for class_id in classes if class_id != self.PERSON_CLASS_ID]
        if not object_classes:
            return detections
        height, width = frame.shape[:2]
        polygons = [np.asarray(zone.polygon, dtype=np.float32) for zone in shelves]
        crops = []
        for track in sorted(tracks, key=lambda person: person.confidence, reverse=True):
            x1, y1, x2, y2 = map(int, track.bbox)
            span = max(x2 - x1, (y2 - y1) // 2, 24)
            center = (float((x1 + x2) / 2), float((2 * y1 + y2) / 3))
            if not any(cv2.pointPolygonTest(polygon, center, True) >= -span for polygon in polygons):
                continue
            left, top = max(0, x1 - span), max(0, y1 - span // 3)
            right, bottom = min(width, x2 + span), min(height, y2 + span // 3)
            if right - left < 32 or bottom - top < 32:
                continue
            if max((right - left) / width, (bottom - top) / height) >= 0.9:
                continue
            crops.append((frame[top:bottom, left:right], left, top))
            if len(crops) == 2:
                break
        if not crops:
            return detections
        results = self._predict([crop for crop, _, _ in crops], object_classes, max_det=24, crop_size=448)
        combined = list(detections)
        for result, (_, left, top) in zip(results, crops):
            for item in self._parse_result(result, left, top):
                if not any(item.class_id == existing.class_id and _overlap(item, existing) > 0.45
                           for existing in combined):
                    combined.append(item)
        return combined

    def hand_products(self, frame, tracks, poses, classes, existing):
        """Look for small products at native resolution before resizing for YOLO."""
        products = [c for c in classes if c and c not in BAG_CLASSES]
        crops = []
        height, width = frame.shape[:2]
        for person in tracks:
            pose = poses.get(person.track_id)
            if pose is None:
                continue
            radius = max(32, int((person.bbox[3] - person.bbox[1]) * 0.35))
            for x, y, score in pose[9:11]:
                if score < 0.5 or len(crops) >= 4:
                    continue
                left, top = max(0, int(x) - radius), max(0, int(y) - radius)
                crop = frame[top:min(height, int(y) + radius), left:min(width, int(x) + radius)]
                if min(crop.shape[:2]) >= 40:
                    crops.append((crop, left, top, x, y, radius))
        if not crops or not products:
            return []
        results = self._predict([c[0] for c in crops], products, max_det=8, crop_size=320,
                                confidence=max(0.55, self.confidence_threshold))
        found = []
        for result, (_, left, top, x, y, radius) in zip(results, crops):
            for item in self._parse_result(result, left, top):
                if np.hypot(item.center[0] - x, item.center[1] - y) > radius * 0.45:
                    continue
                if not any(o.class_id == item.class_id and _overlap(o, item) > 0.35
                           for o in [*existing, *found]):
                    found.append(item)
        return found

    def get_performance_stats(self) -> Dict[str, float]:
        if not self.inference_times:
            return {"avg_inference_ms": 0.0, "fps": 0.0, "frames_processed": 0}

        avg_time = sum(self.inference_times) / len(self.inference_times)
        return {
            "avg_inference_ms": avg_time * 1000,
            "fps": 1.0 / avg_time if avg_time > 0 else 0.0,
            "frames_processed": self.frame_count
        }

    def draw_detections(self, frame: np.ndarray, detections: List[Detection],
                        track_ids: Optional[Dict[int, int]] = None) -> np.ndarray:
        output = frame.copy()
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"ID:{track_ids.get(i, '?')} {det.class_name.upper()} {det.confidence:.2f}" \
                    if track_ids else f"{det.class_name.upper()} {det.confidence:.2f}"

            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(output, (x1, y1 - lh - 10), (x1 + lw, y1), (0, 255, 0), -1)
            cv2.putText(output, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return output


def create_detector(config: Optional[Dict[str, Any]] = None) -> YOLODetector:
    if config is None:
        config = {}
    return YOLODetector(
        model_size=config.get("model_size", "s"),
        confidence_threshold=config.get("confidence_threshold", 0.5),
        iou_threshold=config.get("iou_threshold", 0.45),
        device=config.get("device", "cuda"),
        model_path=config.get("model_path")
    )
