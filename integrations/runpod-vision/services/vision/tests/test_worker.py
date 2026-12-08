"""Background worker tests.

These exercise the run lifecycle without a GPU: a run that cannot start must
end in a recorded failure rather than staying stuck on "running".
"""
from __future__ import annotations

import time

from tests.conftest import BRANCH, CAMERA_ID, ORG


def _register_camera(client, source_url: str):
    response = client.post(
        "/api/v1/cameras",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "camera_id": CAMERA_ID,
            "name": "Test camera",
            "source_type": "video",
            "source_url": source_url,
        },
    )
    assert response.status_code == 200, response.text


def _wait_for_settle(client, run_id: str, timeout: float = 30.0):
    """Poll a run until it leaves the running state."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(
            f"/api/v1/runs/{run_id}",
            params={"organization_id": ORG, "branch_id": BRANCH},
        )
        if response.status_code == 200:
            status = response.json()["status"]
            if status != "running":
                return response.json()
        time.sleep(0.25)
    return None


def test_a_run_that_cannot_start_is_marked_failed(client):
    """A source that cannot be opened must not leave the run on "running"."""
    _register_camera(client, "/nonexistent/path/to/video.mp4")

    started = client.post(
        "/api/v1/runs",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "camera_id": CAMERA_ID,
        },
    )
    assert started.status_code == 202, started.text
    run_id = started.json()["run_id"]

    settled = _wait_for_settle(client, run_id)
    assert settled is not None, "the run never left the running state"
    assert settled["status"] == "failed"
    assert settled["error"]


def test_the_failure_is_recorded_as_a_diagnostic(client):
    _register_camera(client, "/nonexistent/path/to/video.mp4")
    started = client.post(
        "/api/v1/runs",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "camera_id": CAMERA_ID,
        },
    )
    run_id = started.json()["run_id"]
    _wait_for_settle(client, run_id)

    errors = client.get(
        f"/api/v1/runs/{run_id}/errors",
        params={"organization_id": ORG, "branch_id": BRANCH},
    )
    assert errors.status_code == 200
    assert errors.json()["count"] >= 1
    assert errors.json()["data"][0]["message"]
