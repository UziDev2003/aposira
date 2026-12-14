"""Coalesce compatible CUDA requests without sharing tracking or camera state."""
from concurrent.futures import Future
from functools import lru_cache
import os
from threading import Lock
import time


class SharedModel:
    def __init__(self, model, wait=.005):
        self.model = model
        self.names = model.names
        self.wait = wait
        self.pending = []
        self.queue_lock = Lock()
        self.predict_lock = Lock()

    def predict(self, images, **options):
        images = images if isinstance(images, list) else [images]
        if not images:
            return []
        # Configure precision before the first prediction, including warmup.
        if os.getenv("VISION_CUDA_FP16") == "1":
            options["half"] = True
        result = Future()
        with self.queue_lock:
            self.pending.append((images, options, result, time.monotonic()))
        # One caller drains each batch. No resident worker or stale queue.
        with self.predict_lock:
            while not result.done():
                self._batch()
        return result.result()

    __call__ = predict

    def _batch(self):
        with self.queue_lock:
            _, options, _, queued = self.pending[0]
        remaining = self.wait - (time.monotonic() - queued)
        if remaining > 0:
            time.sleep(remaining)
        frames, requests = [], []
        with self.queue_lock:
            deferred = []
            for entry in self.pending:
                images, params, future, _ = entry
                if params != options or (frames and len(frames) + len(images) > 8):
                    deferred.append(entry)
                    continue
                requests.append((future, len(frames), len(images)))
                frames.extend(images)
            self.pending = deferred
        try:
            predictions = self.model.predict(frames, **options)
            if len(predictions) != len(frames):
                raise RuntimeError("Invalid prediction batch length")
        except Exception as exc:
            for future, _, _ in requests:
                future.set_exception(exc)
        else:
            for future, offset, count in requests:
                future.set_result(predictions[offset:offset + count])


_loading = Lock()


@lru_cache(maxsize=2)
def _shared(weights, device):
    from ultralytics import YOLO
    return SharedModel(YOLO(weights).to(device))


def load_model(weights, device):
    if str(device).startswith("cuda") and os.getenv("VISION_BATCH_INFERENCE") == "1":
        with _loading:
            return _shared(weights, device)
    from ultralytics import YOLO
    return YOLO(weights).to(device)
