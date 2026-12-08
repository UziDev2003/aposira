"""PostgreSQL-backed event store tests.

Ported from the behaviour of `aposira/vision/src/alerts/event_store.py`: the
same scope, filters, payload round trip and 30-day retention, now running
against a real database rather than SQLite.
"""
from __future__ import annotations

import time

from tests.conftest import BRANCH, ORG


def _event(alert_id: str = "a1", **overrides):
    event = {
        "alert_id": alert_id,
        "alert_type": "possible_concealment",
        "severity": "HIGH",
        "camera_id": "CAM-01",
        "track_id": 7,
        "zone_id": "shelf_a",
        "message": "Item moved toward a tracked person's bag",
        "timestamp": time.time(),
        "confidence": 0.82,
        "severity_score": 3,
        "evidence": {"shelf_item": "SKU-1"},
    }
    event.update(overrides)
    return event


def test_save_and_query(event_store, session):
    event_store.save(_event())
    session.commit()

    rows = event_store.query()
    assert len(rows) == 1
    row = rows[0]
    assert row["alert_id"] == "a1"
    assert row["message"].startswith("Item moved")
    assert row["confidence"] == 0.82
    assert row["acknowledged_at"] is None


def test_query_is_scoped_to_organization_and_branch(event_store, session):
    event_store.save(_event())
    session.commit()

    from app.pipeline.alerts.event_store import EventStore

    other = EventStore(session, "other-org", BRANCH)
    assert other.query() == []
    other_branch = EventStore(session, ORG, "other-branch")
    assert other_branch.query() == []


def test_query_filters(event_store, session):
    now = time.time()
    event_store.save(_event("a1", camera_id="CAM-01", alert_type="possible_concealment",
                             severity_score=3, confidence=0.9, message="Concealment near shelf",
                             zone_id="shelf_a"))
    event_store.save(_event("a2", camera_id="CAM-02", alert_type="unpaid_exit",
                             severity_score=2, confidence=0.4, message="Possible unpaid exit",
                             zone_id="exit_zone"))
    session.commit()

    assert len(event_store.query(camera_id="CAM-01")) == 1
    assert len(event_store.query(alert_type="unpaid_exit")) == 1
    assert len(event_store.query(min_severity=3)) == 1
    assert len(event_store.query(min_confidence=0.5)) == 1
    assert len(event_store.query(search="concealment")) == 1
    assert len(event_store.query(search="shelf")) == 1
    assert len(event_store.query(search="nothing here")) == 0
    assert len(event_store.query(since=now + 60)) == 0


def test_query_respects_the_limit(event_store, session):
    for index in range(5):
        event_store.save(_event(f"a{index}"))
    session.commit()
    assert len(event_store.query(limit=3)) == 3


def test_acknowledge(event_store, session):
    event_store.save(_event())
    session.commit()

    assert event_store.acknowledge("a1") is True
    session.commit()

    rows = event_store.query()
    assert rows[0]["acknowledged_at"] is not None

    # Acknowledging twice keeps the original timestamp.
    first = rows[0]["acknowledged_at"]
    assert event_store.acknowledge("a1") is True
    session.commit()
    assert event_store.query()[0]["acknowledged_at"] == first


def test_acknowledge_unknown_event(event_store):
    assert event_store.acknowledge("does-not-exist") is False


def test_query_can_exclude_acknowledged(event_store, session):
    event_store.save(_event("a1"))
    event_store.save(_event("a2"))
    session.commit()
    event_store.acknowledge("a1")
    session.commit()

    assert len(event_store.query()) == 2
    assert len(event_store.query(include_acknowledged=False)) == 1


def test_prune_removes_events_past_the_retention_window(event_store, session):
    old = time.time() - 40 * 86400
    event_store.save(_event("old", timestamp=old))
    event_store.save(_event("fresh"))
    session.commit()

    removed = event_store.prune()
    session.commit()
    assert removed == 1
    remaining = [row["alert_id"] for row in event_store.query()]
    assert "old" not in remaining
