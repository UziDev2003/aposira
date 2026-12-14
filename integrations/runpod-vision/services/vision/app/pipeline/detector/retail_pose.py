"""Estimate upper-body keypoints in a shopper crop near a calibrated shelf."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from .shared_model import load_model


class RetailPose:
    def __init__(self, device: str, weights_directory: str | None = None):
        model_name = os.getenv("VISION_POSE_MODEL") or "yolo26s-pose.pt"
        if model_name not in ("yolo26s-pose.pt", "yolo26m-pose.pt"):
            raise ValueError("Choose yolo26s-pose.pt or yolo26m-pose.pt for VISION_POSE_MODEL")
        weights = str(Path(weights_directory) / model_name) if weights_directory else model_name
        self._model = load_model(weights, device)
        self._device = device
        self._last_sample = float("-inf")

    def sample(self, frame, tracks, shelves, timestamp):
        if timestamp - self._last_sample < 0.08:
            return None
        self._last_sample = timestamp
        height, width = frame.shape[:2]
        polygons = [np.asarray(zone.polygon, dtype=np.float32) for zone in shelves]
        crops, people = [], []
        for track in sorted(tracks, key=lambda track: track.confidence, reverse=True):
            x1, y1, x2, y2 = map(int, track.bbox)
            reach = max(12, 0.58 * (x2 - x1), 0.4 * (y2 - y1))
            center = (float((x1 + x2) / 2), float((2 * y1 + y2) / 3))
            if not any(cv2.pointPolygonTest(polygon, center, True) >= -reach for polygon in polygons):
                continue
            left, right = max(0, int(x1 - reach)), min(width, int(x2 + reach))
            top, bottom = max(0, int(y1 - reach / 2)), min(height, int(y2 + reach / 3))
            if right - left < 24 or bottom - top < 24:
                continue
            crops.append(frame[top:bottom, left:right])
            people.append((track, left, top))
            if len(crops) >= 4:
                break
        if not crops:
            return {}
        observations = {}
        for result, (track, left, top) in zip(
            self._model.predict(crops, imgsz=416, conf=0.28, device=self._device, verbose=False), people,
        ):
            if result.keypoints is None or result.boxes is None or not len(result.boxes):
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            boxes += np.array([left, top, left, top])
            x1, y1, x2, y2 = track.bbox
            overlap = (np.maximum(0, np.minimum(boxes[:, 2], x2) - np.maximum(boxes[:, 0], x1))
                       * np.maximum(0, np.minimum(boxes[:, 3], y2) - np.maximum(boxes[:, 1], y1)))
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            iou = overlap / np.maximum(1, area + (x2 - x1) * (y2 - y1) - overlap)
            best = int(iou.argmax())
            if iou[best] < 0.28:
                continue
            keypoints = result.keypoints.data[best].cpu().numpy()
            observations[track.track_id] = tuple(
                (float(x + left), float(y + top), float(confidence)) for x, y, confidence in keypoints
            )
        return observations
