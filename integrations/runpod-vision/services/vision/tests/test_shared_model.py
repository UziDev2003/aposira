from concurrent.futures import ThreadPoolExecutor
import time

import pytest

from app.pipeline.detector.shared_model import SharedModel


class Fake:
    names = {0: "example"}

    def __init__(self):
        self.calls = []

    def predict(self, frames, conf, **kwargs):
        self.calls.append((frames, conf))
        if conf == 0:
            raise RuntimeError("failed inference")
        if conf < 0:
            return []
        return [(x, conf) for x in frames]


def test_cam_batches_keep_results_separate():
    model = SharedModel(Fake(), wait=0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        with model.predict_lock:
            jobs = [pool.submit(model.predict, frames, conf=conf)
                    for frames, conf in [([1, 2], .4), (3, .4), (4, .7), ([5, 6], .4)]]
            deadline = time.monotonic() + 4
            while len(model.pending) < 4 and time.monotonic() < deadline:
                time.sleep(.005)
            assert len(model.pending) == 4
        assert [job.result(timeout=3) for job in jobs] == [
            [(1, .4), (2, .4)], [(3, .4)], [(4, .7)], [(5, .4), (6, .4)]
        ]
    assert len(model.model.calls) == 2
    assert not model.pending


@pytest.mark.parametrize("value", [0, -1])
def test_model_recovers_after_error(value):
    model = SharedModel(Fake(), wait=0)
    with pytest.raises(RuntimeError):
        model(1, conf=value)
    assert model(2, conf=.7) == [(2, .7)]


def test_fp16_is_applied_at_warmup_and_later_requests(monkeypatch):
    from types import SimpleNamespace
    calls = []

    def predict(frames, **options):
        calls.append(options)
        return frames

    monkeypatch.setenv("VISION_CUDA_FP16", "1")
    model = SharedModel(SimpleNamespace(names={}, predict=predict), wait=0)
    assert model.predict(1, imgsz=640) == [1]
    assert model([2], imgsz=416) == [2]
    assert calls == [dict(half=True, imgsz=640), dict(half=True, imgsz=416)]


def test_crop_size_does_not_leak_to_whole_frame(monkeypatch):
    from app.pipeline.detector.yolo_detector import YOLODetector
    detector = YOLODetector.__new__(YOLODetector)
    detector.model = lambda frames, **kwargs: kwargs["imgsz"]
    detector.device = "cuda"
    detector.confidence_threshold = detector.iou_threshold = .5
    monkeypatch.setenv("VISION_COMPACT_CROPS", "1")
    assert detector._predict([], [], crop_size=320) == 320
    assert detector._predict([], [], crop_size=448) == 448
    assert detector._predict([], []) == 640
    monkeypatch.delenv("VISION_COMPACT_CROPS")
    assert detector._predict([], [], crop_size=320) == 640
