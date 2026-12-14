from concurrent.futures import ThreadPoolExecutor
import time

import pytest

from app.pipeline.detector.shared_model import SharedModel


class Fake:
    names = {0: "example"}

    def __init__(self):
        self.calls = []

    def predict(self, frames, conf):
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
