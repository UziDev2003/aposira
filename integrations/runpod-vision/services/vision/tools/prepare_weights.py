"""Cache official detector weights before the first camera run."""
import hashlib
import os
import tempfile
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

DIGESTS = {
    "yolo26m.pt": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
    "yolo26s-pose.pt": "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646",
    "yolo26m-pose.pt": "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4",
}


def verify(path, digest):
    # RunPod's Ubuntu 22.04 images include Python 3.10, before hashlib.file_digest.
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != digest:
        raise ValueError(f"Unexpected weights in {path}. Check the file or use a separate custom model path.")


def prepare(path):
    digest = DIGESTS[path.name]
    if path.exists():
        verify(path, digest)
        return
    print(f"[vision] Downloading {path.name} from Ultralytics.")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        staging = Path(file.name)
    try:
        url = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{path.name}"
        with urlopen(url, timeout=90) as response, staging.open("wb") as f:
            copyfileobj(response, f)
        verify(staging, digest)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


if __name__ == "__main__":
    detector = Path(os.environ["VISION_MODEL_PATH"])
    pose = os.environ["VISION_POSE_MODEL"]
    if pose not in ("yolo26s-pose.pt", "yolo26m-pose.pt"):
        raise SystemExit("VISION_POSE_MODEL must be yolo26s-pose.pt or yolo26m-pose.pt")
    if detector.name == "yolo26m.pt":
        prepare(detector)
    prepare(Path(os.environ["VISION_POSE_WEIGHTS_DIR"]) / pose)
    print(f"[vision] Detector {detector.name}, pose {pose}")
