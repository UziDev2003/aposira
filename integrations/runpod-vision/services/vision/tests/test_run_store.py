"""PostgreSQL-backed run store tests."""
from __future__ import annotations

from tests.conftest import BRANCH, ORG


def test_start_creates_a_running_job(run_store, session):
    run_id = run_store.start("CAM-01", "/data/demo.mp4")
    session.commit()

    runs = run_store.recent()
    assert len(runs) == 1
    assert runs[0]["id"] == run_id
    assert runs[0]["status"] == "running"
    assert runs[0]["camera_id"] == "CAM-01"
    assert runs[0]["source"] == "/data/demo.mp4"


def test_update_records_progress(run_store, session):
    run_id = run_store.start("CAM-01", "/data/demo.mp4")
    run_store.update(run_id, frame=120, total=600, status="running")
    session.commit()

    run = run_store.recent()[0]
    assert run["frame"] == 120
    assert run["total"] == 600
    assert run["status"] == "running"


def test_update_rejects_an_unknown_status(run_store, session):
    run_id = run_store.start("CAM-01", "/data/demo.mp4")
    try:
        run_store.update(run_id, status="exploded")
    except ValueError:
        pass
    else:  # pragma: no cover - the guard must fire
        raise AssertionError("An invalid status must be rejected")


def test_update_can_fail_a_run(run_store, session):
    run_id = run_store.start("CAM-01", "/data/demo.mp4")
    run_store.update(run_id, status="failed", error="Failed to open source")
    session.commit()

    run = run_store.recent()[0]
    assert run["status"] == "failed"
    assert run["error"] == "Failed to open source"


def test_error_records_a_diagnostic(run_store, session):
    run_id = run_store.start("CAM-01", "/data/demo.mp4")
    run_store.error(run_id, "detector", 42, "CUDA out of memory")
    session.commit()

    errors = run_store.errors(run_id)
    assert len(errors) == 1
    assert errors[0]["stage"] == "detector"
    assert errors[0]["frame"] == 42
    assert errors[0]["message"] == "CUDA out of memory"


def test_errors_for_an_unknown_run_are_empty(run_store):
    assert run_store.errors("does-not-exist") == []


def test_recent_is_scoped_and_newest_first(run_store, session):
    from app.pipeline.alerts.run_store import RunStore

    first = run_store.start("CAM-01", "a.mp4")
    second = run_store.start("CAM-02", "b.mp4")
    session.commit()

    other = RunStore(session, "other-org", BRANCH)
    assert other.recent() == []

    runs = run_store.recent()
    assert len(runs) == 2
    assert runs[0]["id"] == second
