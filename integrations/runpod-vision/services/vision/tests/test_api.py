"""Vision API tests."""
from __future__ import annotations

import time

from tests.conftest import BRANCH, CAMERA_ID, ORG


def _params():
    return {"organization_id": ORG, "branch_id": BRANCH}


def test_camera_crud(client):
    payload = {
        "organization_id": ORG,
        "branch_id": BRANCH,
        "camera_id": CAMERA_ID,
        "name": "Front counter",
        "source_type": "rtsp",
        "source_url": "rtsp://127.0.0.1:8554/store",
        "resolution": "1920x1080",
    }
    created = client.post("/api/v1/cameras", json=payload)
    assert created.status_code == 200, created.text
    assert created.json()["camera_id"] == CAMERA_ID

    listing = client.get("/api/v1/cameras", params=_params())
    assert listing.json()["count"] == 1

    fetched = client.get(f"/api/v1/cameras/{CAMERA_ID}", params=_params())
    assert fetched.status_code == 200
    assert fetched.json()["source_type"] == "rtsp"

    payload["name"] = "Front counter (moved)"
    updated = client.post("/api/v1/cameras", json=payload)
    assert updated.json()["name"] == "Front counter (moved)"


def test_camera_requires_a_source_type(client):
    response = client.post(
        "/api/v1/cameras",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "camera_id": CAMERA_ID,
            "name": "Bad",
            "source_type": "telepathy",
        },
    )
    assert response.status_code == 422


def test_zone_crud(client):
    payload = {
        "organization_id": ORG,
        "branch_id": BRANCH,
        "zone_id": "shelf_a",
        "name": "Shelf A",
        "zone_type": "shelf",
        "polygon": [[450, 200], [800, 200], [800, 650], [450, 650]],
        "capacity": 5,
        "dwell_threshold": 90.0,
    }
    created = client.post("/api/v1/zones", json=payload)
    assert created.status_code == 200, created.text
    assert created.json()["zone_type"] == "shelf"
    assert created.json()["capacity"] == 5

    listing = client.get("/api/v1/zones", params=_params())
    assert listing.json()["count"] == 1

    payload["capacity"] = 8
    updated = client.post("/api/v1/zones", json=payload)
    assert updated.json()["capacity"] == 8

    deleted = client.delete("/api/v1/zones/shelf_a", params=_params())
    assert deleted.status_code == 200
    assert client.get("/api/v1/zones", params=_params()).json()["count"] == 0


def test_zone_requires_three_polygon_points(client):
    response = client.post(
        "/api/v1/zones",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "zone_id": "bad",
            "name": "Bad",
            "polygon": [[1, 1], [2, 2]],
        },
    )
    assert response.status_code == 422


def test_zone_rejects_an_unknown_type(client):
    response = client.post(
        "/api/v1/zones",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "zone_id": "bad",
            "name": "Bad",
            "zone_type": "wormhole",
            "polygon": [[1, 1], [2, 2], [3, 3]],
        },
    )
    assert response.status_code == 422


def test_run_listing_and_unknown_run(client):
    listing = client.get("/api/v1/runs", params=_params())
    assert listing.status_code == 200
    assert listing.json()["count"] == 0

    missing = client.get("/api/v1/runs/does-not-exist", params=_params())
    assert missing.status_code == 404


def test_run_requires_a_registered_camera(client):
    response = client.post(
        "/api/v1/runs",
        json={
            "organization_id": ORG,
            "branch_id": BRANCH,
            "camera_id": "GHOST",
        },
    )
    assert response.status_code == 404


def test_run_heatmap_is_available_for_existing_runs_without_density(client, run_store):
    run_id = run_store.start(CAMERA_ID, "existing upload")
    run_store.update(run_id, status="completed", frame=20, total=20, summary={"footfall": 2})
    run_store.session.commit()

    capabilities = client.get("/api/v1/runs/live/capabilities", params=_params())
    assert capabilities.json()["heatmap"] is True
    response = client.get(f"/api/v1/runs/{run_id}/heatmap", params=_params())
    assert response.status_code == 200
    assert response.json() == {"run_id": run_id, "camera_id": CAMERA_ID, "heatmap": None}


def test_event_timeline_and_acknowledgement(client, session):
    from app.pipeline.alerts.event_store import EventStore

    store = EventStore(session, ORG, BRANCH)
    store.save(
        {
            "alert_id": "evt-1",
            "alert_type": "possible_concealment",
            "severity": "HIGH",
            "camera_id": CAMERA_ID,
            "zone_id": "shelf_a",
            "message": "Item moved toward a bag",
            "timestamp": time.time(),
            "confidence": 0.9,
            "severity_score": 3,
        }
    )
    session.commit()

    listing = client.get("/api/v1/events", params=_params())
    assert listing.status_code == 200
    assert listing.json()["count"] == 1
    assert listing.json()["data"][0]["alert_id"] == "evt-1"

    acked = client.post("/api/v1/events/evt-1/acknowledge", params=_params())
    assert acked.status_code == 200

    after = client.get("/api/v1/events", params=_params())
    assert after.json()["data"][0]["acknowledged_at"] is not None

    unacknowledged = client.get(
        "/api/v1/events", params={**_params(), "include_acknowledged": False}
    )
    assert unacknowledged.json()["count"] == 0


def test_acknowledging_an_unknown_event_returns_404(client):
    response = client.post("/api/v1/events/nope/acknowledge", params=_params())
    assert response.status_code == 404


def test_analytics_summary(client, session):
    from app.pipeline.alerts.event_store import EventStore

    store = EventStore(session, ORG, BRANCH)
    store.save(
        {
            "alert_id": "evt-1",
            "alert_type": "possible_concealment",
            "severity": "HIGH",
            "camera_id": CAMERA_ID,
            "message": "Something",
            "timestamp": time.time(),
            "confidence": 0.9,
            "severity_score": 3,
        }
    )
    session.commit()

    response = client.get("/api/v1/analytics/summary", params=_params())
    assert response.status_code == 200
    body = response.json()
    assert body["total_events"] == 1
    assert body["unacknowledged_events"] == 1
    assert body["by_type"]["possible_concealment"] == 1
