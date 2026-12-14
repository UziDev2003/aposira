"""Exercise the upload worker and alert feed without a GPU."""
from __future__ import annotations

import struct
import time
from threading import Event, Semaphore
from types import SimpleNamespace

import pytest

from apocore.settings import get_settings
from tests.conftest import BRANCH, CAMERA_ID, ORG
from tests.test_worker import _wait_for_settle


SCOPE = {"X-Organization-Id": ORG, "X-Branch-Id": BRANCH}


def test_preview_lasts_until_worker_finishes(monkeypatch):
    import asyncio
    from contextlib import nullcontext
    from app.api import runs
    elapsed = 0.0

    async def advance(_delay):
        nonlocal elapsed
        elapsed += 15

    monkeypatch.setattr(runs, "get_session_factory", lambda: nullcontext)
    monkeypatch.setattr(runs, "get_run", lambda *args: None)
    monkeypatch.setattr(runs, "asyncio", SimpleNamespace(sleep=advance))
    monkeypatch.setattr(runs, "time", SimpleNamespace(monotonic=lambda: elapsed), raising=False)
    monkeypatch.setattr(runs.worker, "preview", lambda _: (int(elapsed) + 1, b'jpeg', 8, 8))
    monkeypatch.setattr(runs.worker, "is_active", lambda _: elapsed < 75)

    async def read():
        return [frame async for frame in runs.stream_preview("test").body_iterator]

    assert asyncio.run(read()) == [struct.pack("!I", 4) + b'jpeg'] * 6


def test_concealment_is_visible_before_the_upload_finishes(client, monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    import app.worker as worker_module
    from app.pipeline.alerts.alert_manager import AlertManager
    from app.pipeline.analytics.behavior_detector import BehaviorDetector
    from app.pipeline.analytics.heatmap import HeatmapGenerator
    from app.pipeline.analytics.suspicious_activity import SuspiciousActivityDetector
    from app.pipeline.analytics.zone_analytics import ZoneAnalytics
    from tests.fixtures.synthetic_tracks import make_stationary

    paused, release, closed = Event(), Event(), Event()
    # The scripted detections depend on observing each successive frame.
    # Pace this fixture explicitly on loaded hosts. A separate test exercises drops.
    consumed = Semaphore(0)
    frame = np.zeros((128, 192, 3), dtype=np.uint8)
    suspicious = SuspiciousActivityDetector.from_config_path(
        str(worker_module.CONFIG_DIR / "suspicious_activity.yaml"),
    )

    class RecordedClip:
        def __init__(self, _filename):
            self.position = 0

        def isOpened(self):
            return True

        def get(self, property_id):
            return 10 if property_id == cv2.CAP_PROP_FPS else 24

        def read(self):
            if 0 < self.position < 20:
                assert consumed.acquire(timeout=4), "Worker missed scripted input"
            self.position += 1
            if self.position == 20:
                paused.set()
                assert release.wait(8), "Test never resumed the upload"
            return self.position <= 24, frame

        def release(self):
            closed.set()

    class RecordedDetections:
        frames = 0

        def detect(self, _frame, classes):
            assert {0, 24, 39} <= set(classes)
            self.frames += 1
            consumed.release()
            person = SimpleNamespace(class_id=0, bbox=(60, 20, 100, 100))
            other_bottle = SimpleNamespace(class_id=39, class_name="bottle", confidence=0.9,
                                           center=(36, 58), bbox=(33, 54, 39, 62))
            if self.frames > 4:
                return [person, other_bottle]
            x = 48 if self.frames <= 2 else 78
            bottle = SimpleNamespace(class_id=39, class_name="bottle", confidence=0.9,
                                     center=(x, 58), bbox=(x - 3, 54, x + 3, 62))
            bag = SimpleNamespace(class_id=24, center=(81, 69), bbox=(72, 52, 90, 86))
            return [person, bottle, bag, other_bottle]

    def build(zones, _options, store):
        observations = 0

        def track(_frame, persons, timestamp):
            nonlocal observations
            assert len(persons) == 1
            observations += 1
            x, y = (80, 60) if observations < 20 else (160, 118)
            person = make_stationary(1, timestamp, timestamp + 0.1, x, y)
            return SimpleNamespace(tracks=[person])

        return {
            "detector": RecordedDetections(),
            "tracker": SimpleNamespace(update=track),
            "zone_analytics": ZoneAnalytics(zones),
            "heatmap": HeatmapGenerator(width=320, height=180, decay=1.0),
            "alert_manager": AlertManager(snapshot_dir=str(tmp_path / "snapshots"), event_store=store),
            "behavior_detector": BehaviorDetector(),
            "sus_detector": suspicious,
        }

    monkeypatch.setenv("VISION_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(cv2, "VideoCapture", RecordedClip)
    monkeypatch.setattr(worker_module, "build_pipeline", build)
    zone = client.post("/api/v1/zones", headers=SCOPE, json={
        "organization_id": ORG, "branch_id": BRANCH, "zone_id": "shelf",
        "name": "Shelf", "zone_type": "shelf",
        "polygon": [[30, 40], [58, 40], [58, 76], [30, 76]],
    })
    assert zone.status_code == 200, zone.text
    started = client.post("/api/v1/runs/upload", headers=SCOPE,
                          data={"camera_id": CAMERA_ID},
                          files={"file": ("clip.mp4", b"test", "video/mp4")})
    assert started.status_code == 202, started.text
    run_id = started.json()["run_id"]
    path = f"/api/v1/runs/{run_id}"
    try:
        assert paused.wait(8), client.get(f"{path}/live", headers=SCOPE).text
        # The decoder pauses independently of the inference worker. Keep it
        # paused while waiting for the alert from the first 19 frames.
        deadline = time.monotonic() + 3
        while True:
            live = client.get(f"{path}/live", headers=SCOPE)
            assert live.status_code == 200, live.text
            feed = live.json()
            if any(e["alert_type"] == "possible_concealment" for e in feed["events"]):
                break
            if time.monotonic() >= deadline:
                pytest.fail(f"No alert while decoder was paused: {feed}")
            time.sleep(.05)
        assert feed["run"]["status"] == "running"
        assert feed["run"]["analysis_fps"] > 0
        assert 0 < feed["run"]["analyzed_frames"] <= 19
        assert feed["preview_size"] == {"width": 192, "height": 128}
        alerts = [item for item in feed["events"] if item["alert_type"] == "possible_concealment"]
        assert len(alerts) == 1, feed
        assert alerts[0]["metadata"]["frame_number"] < 20
        assert alerts[0]["evidence"]["requires_review"] is True
        assert client.get(f"{path}/live?after={feed['after']}", headers=SCOPE).json()["events"] == []
        image = client.get(f"{path}/preview", headers=SCOPE)
        assert image.headers["content-type"] == "image/jpeg"
        assert image.content.startswith(b"\xff\xd8")
        outside = {**SCOPE, "X-Branch-Id": "another-store"}
        assert client.get(f"{path}/live", headers=outside).status_code == 404
        assert client.get(f"{path}/heatmap", headers=outside).status_code == 404
        response = client.get(f"{path}/heatmap", headers=SCOPE)
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == "no-store"
        saved = response.json()
        assert (saved["run_id"], saved["camera_id"]) == (run_id, CAMERA_ID)
        density = saved["heatmap"]
        assert (density["columns"], density["rows"]) == (32, 18)
        assert density["footfall"] == 1
        assert density["values"][8][13] == 1
        assert density["values"][16][26] == 0
        ack = client.post(f"/api/v1/events/{alerts[0]['alert_id']}/acknowledge", headers=SCOPE)
        assert ack.status_code == 200, ack.text
    finally:
        release.set()
        result = _wait_for_settle(client, run_id, timeout=8)

    assert result is not None and result["status"] == "completed"
    assert result["frame"] == 24
    assert closed.wait(2)
    density = client.get(f"{path}/heatmap", headers=SCOPE).json()["heatmap"]
    assert density["values"][16][26] == round(5 / 19, 3)
    assert density["coverage"] == round(2 / (32 * 18), 4)
    final_events = client.get(f"{path}/live", headers=SCOPE).json()["events"]
    assert next(item for item in final_events if item["alert_id"] == alerts[0]["alert_id"])["acknowledged_at"]
    preview_stream = client.get(f"{path}/preview/stream", headers=SCOPE)
    assert preview_stream.status_code == 200
    assert struct.unpack("!I", preview_stream.content[:4])[0] == len(preview_stream.content) - 4
    assert preview_stream.content[4:6] == b"\xff\xd8"


def test_return_to_shelf_does_not_raise_concealment():
    from app.pipeline.analytics.suspicious_activity import CooldownTracker, PossibleConcealmentDetector
    from app.pipeline.utils.config_schema import PossibleConcealmentConfig

    detector = PossibleConcealmentDetector(PossibleConcealmentConfig())
    cooldowns = CooldownTracker()
    person = SimpleNamespace(track_id=1, confidence=0.9, bbox=(60, 20, 100, 100), center=(80, 60))
    shelf = SimpleNamespace(zone_type="shelf", zone_id="test-shelf", contains_point=lambda point: point[0] < 60)
    positions = [48, 48, 78, 78] + [48] * 15
    for index, x in enumerate(positions):
        item = SimpleNamespace(class_id=39, class_name="bottle", confidence=0.9, center=(x, 58))
        assert detector.update([person], {"shelf": shelf}, [item], index / 10, cooldowns, CAMERA_ID) == []


@pytest.mark.parametrize("thread_property", [True, False])
def test_latest_capture_discards_queued_frames(thread_property):
    from app.pipeline.stream.latest_capture import LatestCapture

    release_burst, drained, finish, closed, preview_ready = (Event() for _ in range(5))

    class Camera:
        position = 0

        def isOpened(self):
            return True

        def read(self):
            self.position += 1
            if self.position == 2:
                assert release_burst.wait(4)
            if self.position == 13:
                drained.set()
                assert finish.wait(4)
                return False, None
            return True, self.position

        def release(self):
            closed.set()

    opened = []

    def open_camera(source, backend, params):
        opened.append((source, backend, params))
        return Camera()

    cv2 = SimpleNamespace(VideoCapture=open_camera, CAP_FFMPEG=0,
                          CAP_PROP_OPEN_TIMEOUT_MSEC=1, CAP_PROP_READ_TIMEOUT_MSEC=2)
    if thread_property:
        cv2.CAP_PROP_N_THREADS = 3
    stop = Event()
    published = []
    def publish(index, _timestamp, _frame):
        published.append(index)
        preview_ready.set()

    capture = LatestCapture(cv2, "rtsp://test", stop, publish)
    try:
        assert capture.next(0)[0] == 1
        params = [1, 6000, 2, 6000] + ([3, 1] if thread_property else [])
        assert opened == [("rtsp://test", 0, params)]
        assert preview_ready.wait(4) and published == [1]
        release_burst.set()
        assert drained.wait(4)
        assert capture.next(1)[0] == 12
    finally:
        stop.set()
        release_burst.set()
        finish.set()
        capture.release()
    assert closed.is_set()


def test_camera_zones_are_loaded_only_for_their_own_camera(client, session):
    from app.db import list_zones

    def save(zone_id, camera_id, polygon):
        return client.post("/api/v1/zones", headers=SCOPE, json={
            "organization_id": ORG, "branch_id": BRANCH, "camera_id": camera_id,
            "zone_id": zone_id, "name": zone_id, "zone_type": "shelf", "polygon": polygon,
        })

    polygon = [[0, 0], [80, 0], [80, 60], [0, 60]]
    assert save("branch-shelf", None, polygon).status_code == 200
    setup = save("aisle-shelf", "aisle-camera", polygon)
    assert setup.status_code == 200 and setup.json()["camera_id"] == "aisle-camera"
    assert save("collinear", "aisle-camera", [[0, 0], [10, 10], [20, 20]]).status_code == 422
    assert [zone.zone_id for zone in list_zones(session, ORG, BRANCH, "aisle-camera")] == ["aisle-shelf"]
    other = client.get("/api/v1/zones?camera_id=another-camera", headers=SCOPE).json()["data"]
    assert [zone["zone_id"] for zone in other] == ["branch-shelf"]


@pytest.mark.parametrize("target", ["clothing", "bag", "quick_tuck", "visibility_drop", "plain_withdrawal",
                                   "bag_withdrawal", "single_bag_contact", "bag_returned",
                                   "bag_partial_wrist", "bag_all_weak",
                                   "bag_opening_jitter", "bag_brief_dropout",
                                   "returned", "returned_after_occlusion", "inspected"])
def test_temporal_hand_motion_discriminates_concealment_targets(target):
    from app.pipeline.analytics.concealment_motion import ConcealmentMotion

    detector = ConcealmentMotion()
    person = SimpleNamespace(track_id=1, bbox=(70, 40, 130, 170))
    shelf = SimpleNamespace(zone_id="shelf", contains_point=lambda point: (
        point[0] <= 65 or (target == "bag_brief_dropout" and point[0] >= 125)
    ))
    bag = SimpleNamespace(class_id=26, center=(135, 112), bbox=(125, 98, 148, 125))
    bag_scenario = target.startswith("bag") or target == "single_bag_contact"
    detections = [bag] if bag_scenario else []
    points = [(0, 0, 0.0)] * 17
    points[5:7] = [(88, 58, 0.9), (112, 58, 0.9)]
    points[11:13] = [(92, 108, 0.9), (108, 108, 0.9)]
    approach = (135, 110, 0.9) if bag_scenario else (101, 107, 0.92)
    positions = [(61, 75, 0.9)] * 3
    if target in ("returned", "bag_returned"):
        positions += [approach] * 2 + [(61, 75, 0.9)] * 10
    elif target == "returned_after_occlusion":
        positions += [approach] * 2 + [(0, 0, 0.1)] + [(61, 75, 0.9)] * 9
    elif target == "quick_tuck":
        positions += [approach] * 2 + [(0, 0, 0.1)] + [(71, 142, 0.9)] * 9
    elif target in ("visibility_drop", "plain_withdrawal"):
        positions += [approach] * 2 + [(71, 142, 0.52 if target == "visibility_drop" else 0.9)] * 10
    elif target == "inspected":
        positions += [(100, 76, 0.9)] * 12
    elif target == "bag_withdrawal":
        positions += [(135, 93, 0.9)] * 2 + [(121, 77, 0.9)] * 10
    elif target == "single_bag_contact":
        positions += [approach] + [(101, 107, 0.9)] * 10
    elif target in ("bag_partial_wrist", "bag_all_weak"):
        positions += [(135, 110, 0.31), (135, 110, 0.50 if target == "bag_partial_wrist" else 0.31)]
        positions += [(135, 110, 0.33)] * 3 + [(0, 0, 0.12)] * 7
    elif target == "bag_opening_jitter":
        positions += [approach, (135, 89, 0.8)] * 3 + [(0, 0, 0.12)] * 7
    else:
        positions += [approach] * 4 + [(0, 0, 0.12)] * 7
    hits = []
    for sample, wrist in enumerate(positions):
        points[9] = wrist
        visible = [] if target == "bag_brief_dropout" and sample == 4 else detections
        hits += detector.update([person], [shelf], visible, {1: points}, sample * 0.12)
    expected = "clothing" if target in ("quick_tuck", "visibility_drop") else target
    if target in ("bag_withdrawal", "bag_partial_wrist", "bag_opening_jitter", "bag_brief_dropout"):
        expected = "bag"
    assert [state.target for _, state, _ in hits] == ([expected] if expected in ("clothing", "bag") else [])
    if target == "quick_tuck":
        assert hits[0][1].withdrawn
    if target == "bag_brief_dropout":
        assert hits[0][1].bag_samples == 3


def test_weak_person_detection_preserves_only_the_matching_track():
    from app.pipeline.tracker.bytetrack import ByteTracker

    tracker = ByteTracker()
    left, right = (20, 20, 70, 100), (75, 20, 125, 100)
    initial = tracker.update(None, [[*left, 0.9], [*right, 0.8]], 0.0)
    left_id, right_id = [track.track_id for track in initial.tracks]
    result = tracker.update(None, [[*left, 0.3], [*left, 0.9], [*right, 0.25],
                                   [160, 20, 210, 100, 0.27]], 0.1)
    assert [track.track_id for track in result.tracks] == [left_id, right_id]
    assert tracker.update(None, [[*right, 0.25]], 1.2).tracks == []


def test_live_api_requires_an_organization_key_when_auth_is_enabled(client, monkeypatch):
    with monkeypatch.context() as config:
        config.setenv("AUTH_ENABLED", "true")
        config.setenv("API_KEYS", f"vision-test-key:{ORG}")
        get_settings.cache_clear()
        try:
            url = "/api/v1/runs/live/capabilities"
            assert client.get(url, headers=SCOPE).status_code == 401
            valid = {**SCOPE, "X-API-Key": "vision-test-key"}
            assert client.get(url, headers=valid).status_code == 200
            assert client.get(url, headers={**valid, "X-Organization-Id": "other"}).status_code == 403
        finally:
            get_settings.cache_clear()


def test_cuda_turns_release_on_failure_and_do_not_block_cpu():
    from concurrent.futures import ThreadPoolExecutor
    from app.worker import inference_turn

    waiting, entered = Event(), Event()

    def run_camera():
        waiting.set()
        with inference_turn("cuda:0"):
            entered.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="inference error"):
            with inference_turn("cuda"):
                next_camera = pool.submit(run_camera)
                assert waiting.wait(2)
                with inference_turn("cpu"):
                    assert not entered.wait(0.05)
                raise RuntimeError("inference error")
        next_camera.result(timeout=2)
    assert entered.is_set()
