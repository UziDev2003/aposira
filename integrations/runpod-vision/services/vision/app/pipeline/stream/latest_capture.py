"""Drain RTSP continuously and keep a single frame available for inference."""
from __future__ import annotations

import threading
import time


class LatestCapture:
    def __init__(self, cv2, source, stop, publish):
        self._ready = threading.Condition()
        self._latest = None
        self._closed = threading.Event()
        self._stop = stop
        self._done = False
        self._error = None
        self._thread = threading.Thread(
            target=self._read, args=(cv2, source, publish), daemon=True, name="vision-rtsp-capture",
        )
        self._thread.start()

    def _read(self, cv2, source, publish):
        capture = None
        try:
            capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 6000,
            ])
            if not capture.isOpened():
                raise RuntimeError("Could not open the RTSP camera from the Pod.")
            index = 0
            last_preview = 0.0
            while not self._stop.is_set() and not self._closed.is_set():
                success, frame = capture.read()
                if not success:
                    if not self._stop.is_set() and not self._closed.is_set():
                        raise RuntimeError("Camera stopped delivering frames. Check the RTSP feed and restart the run.")
                    break
                index += 1
                timestamp = time.time()
                captured = time.monotonic()
                with self._ready:
                    self._latest = (index, timestamp, captured, frame)
                    self._ready.notify_all()
                if captured - last_preview >= 0.065:
                    publish(index, captured, frame)
                    last_preview = captured
        except Exception as exc:
            self._error = exc
        finally:
            if capture is not None:
                capture.release()
            with self._ready:
                self._done = True
                self._ready.notify_all()

    def next(self, after):
        with self._ready:
            while not self._stop.is_set():
                if self._latest is not None and self._latest[0] > after:
                    return self._latest
                if self._done:
                    if self._error is not None:
                        raise self._error
                    return None
                self._ready.wait(timeout=0.25)
        return None

    def release(self):
        self._closed.set()
        self._thread.join(timeout=7)
