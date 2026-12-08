"""APOSIRA Store Vision; heavy inference dependencies load on demand."""
from importlib import import_module
__version__ = '1.0.0'
_EXPORTS = {
    'YOLODetector': 'app.pipeline.detector.yolo_detector',
    'ByteTracker': 'app.pipeline.tracker.bytetrack',
    'ZoneAnalytics': 'app.pipeline.analytics.zone_analytics',
    'HeatmapGenerator': 'app.pipeline.analytics.heatmap',
    'BehaviorDetector': 'app.pipeline.analytics.behavior_detector',
    'AlertManager': 'app.pipeline.alerts.alert_manager',
    'StreamManager': 'app.pipeline.stream.stream_manager',
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]),name)
    raise AttributeError(name)
