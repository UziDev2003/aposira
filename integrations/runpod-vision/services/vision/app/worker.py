"""Background processing worker for the APOSIRA vision service.

Each job runs detection, tracking and activity rules in a background thread.
It commits alerts as they are raised and publishes progress and a bounded
cache of the latest annotated frame for each recent run.

Every heavy dependency (OpenCV, ultralytics, MediaPipe) is imported inside
the worker, so the service starts and serves its API even when the GPU stack
is not installed.
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from apocore.database import get_session_factory
from apocore.settings import get_settings

from app.pipeline.alerts.event_store import EventStore
from app.pipeline.alerts.run_store import RunStore
from app.pipeline.stream.latest_capture import LatestCapture

logger = logging.getLogger("aposira.vision.worker")

# Multiple Python predictors launching small operations simultaneously
# contend for the same CUDA device. Take turns in request order. Capture,
# JPEG publication, alert evaluation and database writes stay independent.
_gpu_turn = threading.Condition()
_gpu_next = 0
_gpu_serving = 0


@contextmanager
def inference_turn(device):
    global _gpu_next, _gpu_serving
    if not str(device).startswith("cuda"):
        yield
        return
    with _gpu_turn:
        ticket = _gpu_next
        _gpu_next += 1
        _gpu_turn.wait_for(lambda: ticket == _gpu_serving)
    try:
        yield
    finally:
        with _gpu_turn:
            _gpu_serving += 1
            _gpu_turn.notify_all()


#: Where the bundled YAML configuration lives.
CONFIG_DIR = Path(__file__).resolve().parent / "config"

# Person, carry bags and common merchandise classes in the default COCO model.
DEFAULT_CLASSES = "0,24,25,26,28,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,63,67,73,76,77"


class CameraBusy(RuntimeError):
    """The requested camera already has a processing job."""


def load_zones_from_db(session, organization_id: str, branch_id: str, camera_id: str) -> List[Any]:
    """Build the pipeline `Zone` objects from the database rows."""
    from app.pipeline.analytics.zone_analytics import Zone

    from app.db import list_zones

    zones: List[Any] = []
    for row in list_zones(session, organization_id, branch_id, camera_id):
        if not row.enabled:
            continue
        polygon = [(int(point[0]), int(point[1])) for point in (row.polygon or [])]
        if len(polygon) < 3:
            continue
        zones.append(
            Zone(
                zone_id=row.zone_id,
                name=row.name,
                zone_type=row.zone_type,
                polygon=polygon,
                capacity=row.capacity,
                dwell_threshold=row.dwell_threshold,
            )
        )
    return zones


def load_zones_from_yaml() -> List[Any]:
    """Fall back to the bundled zone configuration."""
    from app.pipeline.utils.zone_io import load_zones

    try:
        return load_zones(path=CONFIG_DIR / "zones.yaml")
    except Exception as exc:  # pragma: no cover - depends on the config file
        logger.warning("Could not load the bundled zone configuration: %s", exc)
        return []


def build_pipeline(zones: List[Any], options: Dict[str, Any], event_store: Any):
    """Build the detection and analytics pipeline.

    Mirrors `setup_pipeline` in the original vision module. Optional
    components (pose analysis, multi-camera correlation, suspicious activity)
    degrade to None when their dependencies are unavailable.
    """
    from app.pipeline.alerts.alert_manager import AlertManager
    from app.pipeline.analytics.behavior_detector import BehaviorDetector
    from app.pipeline.analytics.heatmap import HeatmapGenerator
    from app.pipeline.detector.yolo_detector import YOLODetector
    from app.pipeline.tracker.bytetrack import ByteTracker
    from app.pipeline.analytics.zone_analytics import ZoneAnalytics

    settings = get_settings()
    device = options.get("device") or settings.vision_device
    detector = YOLODetector(
        model_size=options.get("model_size") or settings.vision_model_size,
        confidence_threshold=(
            options.get("confidence")
            if options.get("confidence") is not None
            else settings.vision_confidence
        ),
        device=device,
        model_path=settings.vision_model_path,
    )
    tracker = ByteTracker(track_thresh=0.5, track_buffer=30)
    zone_analytics = ZoneAnalytics(zones)
    heatmap = HeatmapGenerator(width=320, height=180, decay=1.0)
    alert_manager = AlertManager(
        event_store=event_store, snapshot_dir=os.getenv("VISION_SNAPSHOT_DIR", "data/snapshots"),
    )

    pose_analyzer = None
    try:
        from app.pipeline.utils.config_schema import PoseConfig
        from app.pipeline.analytics.pose_analyzer import PoseAnalyzer

        pose_analyzer = PoseAnalyzer(PoseConfig(enabled=True))
    except Exception as exc:
        logger.info("Pose analysis unavailable: %s", exc)

    multi_cam = None
    try:
        from app.pipeline.utils.config_schema import MultiCameraConfig
        from app.pipeline.analytics.multi_camera import MultiCameraCorrelator

        multi_cam = MultiCameraCorrelator(MultiCameraConfig(enabled=True))
    except Exception as exc:
        logger.info("Multi-camera correlation unavailable: %s", exc)

    sus_detector = None
    try:
        from app.pipeline.analytics.suspicious_activity import SuspiciousActivityDetector

        sus_detector = SuspiciousActivityDetector.from_config_path(
            str(CONFIG_DIR / "suspicious_activity.yaml"),
            pose_analyzer=pose_analyzer,
            multi_camera=multi_cam,
        )
    except Exception as exc:
        logger.info("Suspicious-activity detection unavailable: %s", exc)

    retail_pose = None
    pose_error = None
    if options.get("calibrated_shelf") and sus_detector and sus_detector.concealment.config.enabled:
        try:
            from app.pipeline.detector.retail_pose import RetailPose

            retail_pose = RetailPose(device, os.getenv("VISION_POSE_WEIGHTS_DIR") or None)
        except Exception as exc:
            logger.warning("Could not initialize the concealment pose model: %s", exc)
            pose_error = "The hand-motion model could not load. Visible-item detection remains available."

    return {
        "detector": detector,
        "tracker": tracker,
        "zone_analytics": zone_analytics,
        "heatmap": heatmap,
        "alert_manager": alert_manager,
        "behavior_detector": BehaviorDetector(),
        "pose_analyzer": pose_analyzer,
        "multi_cam": multi_cam,
        "sus_detector": sus_detector,
        "retail_pose": retail_pose,
        "pose_error": pose_error,
    }


class VisionWorker:
    """Runs one processing job at a time per camera."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[tuple[str, str, str], str] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self._stops: dict[str, threading.Event] = {}
        self._previews: OrderedDict[str, tuple[int, bytes, int, int]] = OrderedDict()

    @staticmethod
    def _key(organization_id: str, branch_id: str, camera_id: str) -> tuple[str, str, str]:
        return organization_id, branch_id, camera_id

    def preview(self, run_id: str) -> tuple[int, bytes, int, int] | None:
        with self._lock:
            return self._previews.get(run_id)

    def is_active(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._stops

    def stop(self, run_id: str) -> bool:
        with self._lock:
            signal = self._stops.get(run_id)
            if signal is None:
                return False
            signal.set()
            return True

    def active_run(self, organization_id: str, branch_id: str, camera_id: str) -> Optional[str]:
        """The run id currently processing a camera, if any."""
        with self._lock:
            return self._active.get(self._key(organization_id, branch_id, camera_id))

    def is_running(self, organization_id: str, branch_id: str, camera_id: str) -> bool:
        return self.active_run(organization_id, branch_id, camera_id) is not None

    def start(
        self,
        organization_id: str,
        branch_id: str,
        camera_id: str,
        source: str,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Open a run row and process the source in the background."""
        options = dict(options or {})
        key = self._key(organization_id, branch_id, camera_id)
        with self._lock:
            if key in self._active:
                raise CameraBusy("This camera already has a running job")
            with get_session_factory()() as session:
                run_store = RunStore(session, organization_id, branch_id)
                run_id = run_store.start(camera_id, options.get("source_label", source))
                session.commit()
            signal = threading.Event()
            thread = threading.Thread(
                target=self._run,
                args=(run_id, organization_id, branch_id, camera_id, source, options, signal),
                name=f"aposira-vision-{camera_id}", daemon=True,
            )
            self._active[key] = run_id
            self._threads[run_id] = thread
            self._stops[run_id] = signal
            thread.start()
        return run_id

    # â”€â”€ The processing loop â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _run(
        self,
        run_id: str,
        organization_id: str,
        branch_id: str,
        camera_id: str,
        source: str,
        options: Dict[str, Any],
        stop: threading.Event,
    ) -> None:
        """Process one source. Ported from the original `run_stream` loop."""
        session_factory = get_session_factory()
        session = session_factory()
        key = self._key(organization_id, branch_id, camera_id)
        run_store = RunStore(session, organization_id, branch_id)
        event_store = EventStore(
            session,
            organization_id,
            branch_id,
            retention_days=get_settings().vision_retention_days,
            run_id=run_id,
        )
        capture = None
        live_capture = None
        overlay = (0.0, ())
        frame_count = total_frames = 0
        live_source = options.get("source_type") == "rtsp"
        diagnostics: dict[str, float] = {}

        def report(stage: str, message: str) -> None:
            now = time.monotonic()
            if now - diagnostics.get(stage, -60) < 5:
                return
            diagnostics[stage] = now
            run_store.error(run_id, stage, frame_count, message[:500])
            session.commit()

        try:
            # Imported inside the guard so a missing inference stack marks the
            # run as failed instead of leaving it stuck on "running".
            import cv2

            def publish_live(index, captured, frame):
                overlay_time, boxes = overlay
                self._publish_preview(cv2, run_id, index, frame, boxes if captured - overlay_time < 0.25 else ())

            if live_source:
                live_capture = LatestCapture(cv2, source, stop, publish_live)

            zones = load_zones_from_db(session, organization_id, branch_id, camera_id)
            options["calibrated_shelf"] = any(zone.zone_type == "shelf" for zone in zones)
            if not zones:
                zones = load_zones_from_yaml()
                report("zones", "Set a shelf zone for this branch using coordinates from your camera. Sample zones may not match this video.")

            pipeline = build_pipeline(zones, options, event_store)
            detector = pipeline["detector"]
            tracker = pipeline["tracker"]
            zone_analytics = pipeline["zone_analytics"]
            heatmap = pipeline["heatmap"]
            alert_manager = pipeline["alert_manager"]
            behavior_detector = pipeline["behavior_detector"]
            sus_detector = pipeline["sus_detector"]
            retail_pose = pipeline.get("retail_pose")
            if pipeline.get("pose_error"):
                report("concealment_pose", pipeline["pose_error"])
            if sus_detector is None:
                report("setup", "Suspicious activity detector could not initialize. Check the pod log and inference dependencies.")
            if not any(zone.zone_type == "shelf" for zone in zones):
                report("shelf_zone", "Add a shelf zone where shoppers stand to enable possible concealment alerts.")

            fps = 25.0
            if live_capture is None:
                capture = cv2.VideoCapture(source)
                if not capture.isOpened():
                    raise RuntimeError("Could not open the video. Check its format and codec.")
                count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                total_frames = int(count) if math.isfinite(count) and count > 0 else 0
                read_fps = capture.get(cv2.CAP_PROP_FPS)
                if math.isfinite(read_fps) and read_fps > 0:
                    fps = read_fps
                if options.get("temporary_upload") and 1 <= read_fps <= 240:
                    live_capture = LatestCapture(cv2, source, stop, publish_live,
                                                 file_capture=capture, fps=fps)
                    capture = None  # the reader now owns the decoder
            run_store.update(run_id, frame=0, total=total_frames, status="running")
            session.commit()

            class_ids = [
                int(value)
                for value in (options.get("detect_classes") or DEFAULT_CLASSES).split(",")
                if value.strip()
            ]

            start_time = time.monotonic()
            video_epoch = time.time()
            last_progress = last_preview = -1.0
            zone_map = {zone.zone_id: zone for zone in zones}
            shelf_zones = [zone for zone in zones if zone.zone_type == "shelf"]
            detect_for_tracking = getattr(detector, "detect_for_tracking", None)
            detect_shelf_items = getattr(detector, "detect_shelf_items", None)
            hand_products = getattr(detector, "hand_products", None)
            source_frame = 0
            while not stop.is_set():
                if live_capture is not None:
                    sample = live_capture.next(source_frame)
                    if sample is None:
                        break
                    source_frame, timestamp, captured, frame = sample
                else:
                    ret, frame = capture.read()
                    if not ret:
                        if not frame_count and not stop.is_set():
                            raise RuntimeError("The uploaded video did not contain a readable frame.")
                        break
                    source_frame += 1
                    captured = time.monotonic()
                    timestamp = video_epoch + (source_frame - 1) / fps
                frame_count += 1

                model_errors = []
                with inference_turn(getattr(detector, "device", "cpu")):
                    if detect_for_tracking is not None:
                        detections, uncertain_bags = detect_for_tracking(frame, classes=class_ids)
                    else:
                        detections, uncertain_bags = detector.detect(frame, classes=class_ids), []
                    tracking_result = tracker.update(frame, [item for item in detections if item.class_id == 0], timestamp)
                    if detect_shelf_items and shelf_zones and sus_detector is not None:
                        detections = detect_shelf_items(frame, tracking_result.tracks, shelf_zones, class_ids, detections)
                    wrist_observations = None
                    zoom_items = []
                    if sus_detector is not None and retail_pose is not None:
                        try:
                            wrist_observations = retail_pose.sample(frame, tracking_result.tracks, shelf_zones, timestamp)
                        except Exception as exc:
                            model_errors.append(("concealment_pose", str(exc)))
                    if wrist_observations and hand_products:
                        try:
                            zoom_items = hand_products(frame, tracking_result.tracks, wrist_observations,
                                                       class_ids, detections)
                        except Exception as exc:
                            model_errors.append(("hand_products", str(exc)))
                for stage, message in model_errors:
                    report(stage, message)
                zone_analytics.update(tracking_result.tracks, timestamp)
                height, width = frame.shape[:2]
                heatmap.update(tracking_result.tracks, timestamp, frame_size=(width, height))

                activities: list = []
                if sus_detector is not None:
                    try:
                        activities = sus_detector.detect(
                            tracks=tracking_result.tracks,
                            zones=zone_map,
                            zone_occ=zone_analytics.zone_occ,
                            timestamp=timestamp,
                            frame=frame,
                            detections=detections,
                            camera_id=camera_id,
                            wrist_observations=wrist_observations,
                            uncertain_bags=uncertain_bags,
                            zoom_items=zoom_items,
                        )
                    except Exception as exc:
                        report("suspicious_activity", str(exc))
                        activities = []
                    for message in getattr(sus_detector, "last_errors", []):
                        report("suspicious_activity", message)

                for activity in activities:
                    track = next(
                        (t for t in tracking_result.tracks if t.track_id == activity.track_id),
                        None,
                    )
                    bbox = track.bbox if track else None
                    alert_manager.create_from_activity(activity, camera_id, frame, bbox,
                                                       frame_number=source_frame)

                # The legacy behaviour detector still runs for backwards
                # compatibility with the original alert set.
                try:
                    behavior_detector.detect(
                        tracking_result.tracks,
                        {
                            zone.zone_id: {
                                "name": zone.name,
                                "dwell_threshold": zone.dwell_threshold,
                            }
                            for zone in zones
                        },
                        zone_analytics.zone_occ,
                        timestamp,
                        frame,
                        camera_id,
                        detections,
                    )
                except Exception as exc:
                    report("behavior_detector", str(exc))

                now = time.monotonic()
                highlighted = {activity.track_id for activity in activities}
                boxes = tuple((track.bbox, track.track_id in highlighted) for track in tracking_result.tracks)
                overlay = (captured, boxes)
                if live_capture is None and (activities or now - last_preview >= 0.065):
                    self._publish_preview(cv2, run_id, source_frame, frame, boxes)
                    last_preview = now
                if frame_count == 1 or now - last_progress >= 0.75 or activities:
                    elapsed = max(now - start_time, 1e-3)
                    run_store.update(
                        run_id,
                        frame=frame_count if live_source else source_frame,
                        total=total_frames,
                        status="running",
                        summary=self._summary(pipeline, frame_count, elapsed),
                    )
                    session.commit()
                    last_progress = now

            run_store.update(run_id, frame=frame_count if live_source else source_frame,
                             total=total_frames or (0 if live_source else source_frame),
                             status="stopped" if stop.is_set() else "completed",
                             summary=self._summary(pipeline, frame_count, time.monotonic() - start_time)
                             if frame_count else None)
            session.commit()
        except Exception as exc:
            logger.exception("Vision run %s failed", run_id)
            session.rollback()
            try:
                message = str(exc).replace(source, "camera source") if source else str(exc)
                run_store.update(run_id, frame=frame_count, total=total_frames, status="failed", error=message)
                run_store.error(run_id, "pipeline", frame_count, message)
                session.commit()
            except Exception:
                session.rollback()
        finally:
            if live_capture is not None:
                live_capture.release()
            if capture is not None:
                capture.release()
            if options.get("temporary_upload"):
                try:
                    Path(source).unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not remove temporary Vision upload")
            with self._lock:
                self._active.pop(key, None)
                self._threads.pop(run_id, None)
                self._stops.pop(run_id, None)
            session.close()

    def _publish_preview(self, cv2, run_id, frame_number, frame, boxes):
        preview = frame.copy()
        for bbox, highlighted in boxes:
            x1, y1, x2, y2 = map(int, bbox)
            color = (20, 105, 235) if highlighted else (55, 170, 110)
            cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
        height, width = preview.shape[:2]
        scale = min(1, 720 / max(width, height))
        if scale < 1:
            preview = cv2.resize(preview, (max(1, int(width * scale)), max(1, int(height * scale))))
        success, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if success:
            with self._lock:
                self._previews[run_id] = (frame_number, encoded.tobytes(), width, height)
                self._previews.move_to_end(run_id)
                while len(self._previews) > 16:
                    self._previews.popitem(last=False)

    @staticmethod
    def _summary(pipeline: Dict[str, Any], frame_count: int, elapsed: float) -> Dict[str, Any]:
        """A small progress summary for the run row."""
        summary: Dict[str, Any] = {
            "frames": frame_count,
            "fps": round(frame_count / max(elapsed, 1e-3), 2),
        }
        try:
            detector_stats = pipeline["detector"].get_performance_stats()
            if detector_stats:
                summary["detector"] = detector_stats
        except Exception:
            pass
        try:
            density = pipeline["heatmap"].get_density()
            summary["footfall"] = density["footfall"]
            summary["heatmap"] = density
        except Exception:
            pass
        try:
            zone_stats = pipeline["zone_analytics"].stats
            summary["zone_occupancy"] = {
                zone_id: stats.current_occupancy for zone_id, stats in zone_stats.items()
            }
        except Exception:
            pass
        return summary


#: The process-wide worker.
worker = VisionWorker()
