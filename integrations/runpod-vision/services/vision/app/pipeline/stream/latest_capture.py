"""Drain a camera or play an upload on its media clock, independently of inference."""
from __future__ import annotations

import threading
import time
from collections import deque


class LatestCapture:
    def __init__(self, cv2, source, stop, publish, *, file_capture=None, fps=None):
        self._ready = threading.Condition()
        # A small upload-only buffer absorbs short stalls (e.g. writing
        # event snapshots). Cameras always consume the newest frame.
        self._pending = deque(maxlen=4 if file_capture is not None else 1)
        self._closed = threading.Event()
        self._stop = stop
        self._done = False
        self._error = None
        self._thread = threading.Thread(
            target=self._read, args=(cv2, source, publish, file_capture, fps),
            daemon=True, name="vision-capture",
        )
        self._thread.start()

    def _read(self, cv2, source, publish, capture, fps):
        upload = capture is not None
        try:
            if not upload:
                params = [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 6000,
                ]
                # Frame threading queues decoded pictures. At low camera rates
                # even a short queue can hide a hand movement for seconds.
                if hasattr(cv2, "CAP_PROP_N_THREADS"):
                    params.extend([cv2.CAP_PROP_N_THREADS, 1])
                capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
            if not capture.isOpened():
                raise RuntimeError("Could not open the RTSP camera from the Pod.")
            index = 0
            next_preview = 0.0
            epoch, start = time.time(), time.monotonic()
            while not self._stop.is_set() and not self._closed.is_set():
                success, frame = capture.read()
                if not success:
                    if upload and index:
                        break
                    if upload:
                        raise RuntimeError("The uploaded video did not contain a readable frame.")
                    if not self._stop.is_set() and not self._closed.is_set():
                        raise RuntimeError("Camera stopped delivering frames. Check the RTSP feed and restart the run.")
                    break
                index += 1
                if upload:
                    offset = (index - 1) / fps
                    # After a slow decoder read, resume at normal speed. Do
                    # not flush a burst of overdue frames into the sampler.
                    now = time.monotonic()
                    if now - (start + offset) > 1 / fps:
                        start = now - offset
                    if self._closed.wait(max(0, start + offset - time.monotonic())) or self._stop.is_set():
                        break
                    timestamp = epoch + offset
                else:
                    timestamp = time.time()
                captured = time.monotonic()
                with self._ready:
                    if len(self._pending) == self._pending.maxlen:
                        self._pending.clear()
                    self._pending.append((index, timestamp, captured, frame))
                    self._ready.notify_all()
                # Bound bandwidth while allowing 24/25/30 fps sources to
                # present every frame. Keep cadence despite small clock jitter.
                if captured >= next_preview - 0.004:
                    publish(index, captured, frame)
                    next_preview = max(next_preview + 1 / 30, captured + 1 / 60)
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
                while self._pending:
                    sample = self._pending.popleft()
                    if sample[0] > after:
                        return sample
                if self._done:
                    if self._error is not None:
                        raise self._error
                    return None
                self._ready.wait(timeout=0.25)
        return None

    def release(self):
        self._closed.set()
        self._thread.join(timeout=7)
