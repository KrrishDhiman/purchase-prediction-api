"""Step 6 unit & API tests covering every required edge case."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from serve.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _sample_events(n: int = 3, base_ts: str = "2019-11-02T10:00:00Z") -> list[dict]:
    return [
        {
            "event_time": f"2019-11-02T10:0{i}:00Z",
            "event_type": "cart" if i == 2 else "view",
            "product_id": 1000 + i,
            "category_id": 2053013555631882655,
            "price": 199.99 + i * 10,
        }
        for i in range(n)
    ]


def test_health_endpoints(client: TestClient):
    live = client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "alive"

    ready = client.get("/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["model_loaded"] is True
    assert body["seeds"] == [42, 43, 44]

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ready"


def test_score_new_user_no_history(client: TestClient):
    r = client.post("/score", json={"events": _sample_events(3)})
    assert r.status_code == 200
    d = r.json()
    assert 0.0 <= d["purchase_probability"] <= 1.0
    assert d["events_used"] == 3
    assert d["has_user_history"] is False
    assert d["warnings"] == []


def test_score_returning_user_with_valid_history(client: TestClient):
    payload = {
        "events": _sample_events(3),
        "user_history": {
            "prev_sessions": 4,
            "prev_purchases": 2,
            "prev_buy_rate": 0.5,
            "prev_events_total": 18,
            "prev_carts_total": 3,
            "hours_since_last_session": 6.5,
            "last_session_end_time": "2019-11-02T03:30:00Z",
        },
    }
    r_new = client.post("/score", json={"events": _sample_events(3)}).json()
    r_ret = client.post("/score", json=payload)
    assert r_ret.status_code == 200
    d = r_ret.json()
    assert d["has_user_history"] is True
    assert d["warnings"] == []
    # Returning buyer with 50% buy rate should score higher than brand-new user
    assert d["purchase_probability"] > r_new["purchase_probability"]


def test_empty_input_rejected(client: TestClient):
    r = client.post("/score", json={"events": []})
    assert r.status_code == 422


def test_out_of_order_events_sorted_to_same_score(client: TestClient):
    ordered = _sample_events(3)
    reversed_ev = list(reversed(ordered))
    r1 = client.post("/score", json={"events": ordered}).json()
    r2 = client.post("/score", json={"events": reversed_ev}).json()
    assert math.isclose(r1["purchase_probability"], r2["purchase_probability"], abs_tol=1e-7)
    assert "events_sorted_chronologically" in r2["warnings"]


def test_unknown_and_rare_category(client: TestClient):
    ev = [
        {"event_time": "2019-11-02T10:00:00Z", "event_type": "view", "product_id": 1, "category_id": None, "price": 50.0},
        {"event_time": "2019-11-02T10:01:00Z", "event_type": "view", "product_id": 2, "category_id": 999999999999999999, "price": 60.0},
    ]
    r = client.post("/score", json={"events": ev})
    assert r.status_code == 200
    assert 0.0 <= r.json()["purchase_probability"] <= 1.0


def test_missing_zero_negative_price(client: TestClient):
    ev = [
        {"event_time": "2019-11-02T10:00:00Z", "event_type": "view", "product_id": 1, "category_id": None, "price": None},
        {"event_time": "2019-11-02T10:01:00Z", "event_type": "view", "product_id": 2, "category_id": None, "price": 0.0},
        {"event_time": "2019-11-02T10:02:00Z", "event_type": "view", "product_id": 3, "category_id": None, "price": -25.0},
    ]
    r = client.post("/score", json={"events": ev})
    assert r.status_code == 200
    warnings = r.json()["warnings"]
    assert "missing_price_filled_with_0" in warnings
    assert "negative_price_clamped_to_0" in warnings


def test_bad_timestamp_and_timezone_normalization(client: TestClient):
    bad = [{"event_time": "not-a-timestamp", "event_type": "view", "price": 10.0}]
    assert client.post("/score", json={"events": bad}).status_code == 422

    # Same instant in UTC vs IST (+05:30) MUST return the exact same score!
    ev_utc = [{"event_time": "2019-11-02T10:00:00Z", "event_type": "view", "product_id": 1, "category_id": 2053013555631882655, "price": 120.0}]
    ev_ist = [{"event_time": "2019-11-02T15:30:00+05:30", "event_type": "view", "product_id": 1, "category_id": 2053013555631882655, "price": 120.0}]
    p_utc = client.post("/score", json={"events": ev_utc}).json()["purchase_probability"]
    p_ist = client.post("/score", json={"events": ev_ist}).json()["purchase_probability"]
    assert math.isclose(p_utc, p_ist, abs_tol=1e-7)


def test_overlapping_user_history_ignored(client: TestClient):
    ev = _sample_events(3)
    # History ends AT or AFTER current session start (10:00:00Z) -> must be ignored!
    overlapping = {
        "events": ev,
        "user_history": {
            "prev_sessions": 5,
            "prev_purchases": 5,
            "prev_buy_rate": 1.0,
            "prev_events_total": 20,
            "prev_carts_total": 10,
            "hours_since_last_session": 0.0,
            "last_session_end_time": "2019-11-02T10:00:00Z",
        },
    }
    r_new = client.post("/score", json={"events": ev}).json()
    r_ov = client.post("/score", json=overlapping).json()
    assert r_ov["has_user_history"] is False
    assert "overlapping_user_history_ignored" in r_ov["warnings"]
    assert math.isclose(r_new["purchase_probability"], r_ov["purchase_probability"], abs_tol=1e-7)


def test_more_than_10_events_truncated(client: TestClient):
    ev = [
        {"event_time": f"2019-11-02T10:{i:02d}:00Z", "event_type": "view", "product_id": i, "price": 50.0}
        for i in range(14)
    ]
    r10 = client.post("/score", json={"events": ev[:10]}).json()
    r14 = client.post("/score", json={"events": ev}).json()
    assert r14["events_used"] == 10
    assert "truncated_to_first_10_events" in r14["warnings"]
    assert math.isclose(r10["purchase_probability"], r14["purchase_probability"], abs_tol=1e-7)


def test_purchase_event_truncation_and_first_event_purchase(client: TestClient):
    # Purchase at index 2 -> truncated to first 2 events, same score as first 2 events alone
    ev = _sample_events(2) + [
        {"event_time": "2019-11-02T10:02:00Z", "event_type": "purchase", "product_id": 999, "price": 199.99}
    ]
    r_pre = client.post("/score", json={"events": ev[:2]}).json()
    r_pur = client.post("/score", json={"events": ev}).json()
    assert r_pur["events_used"] == 2
    assert "truncated_before_purchase" in r_pur["warnings"]
    assert math.isclose(r_pre["purchase_probability"], r_pur["purchase_probability"], abs_tol=1e-7)

    # First event is purchase -> HTTP 422
    first_pur = [{"event_time": "2019-11-02T10:00:00Z", "event_type": "purchase", "product_id": 1, "price": 50.0}]
    assert client.post("/score", json={"events": first_pur}).status_code == 422


def test_intermediate_lengths_score_cleanly(client: TestClient):
    for k in (2, 4, 6, 7, 8, 9):
        ev = _sample_events(k)
        r = client.post("/score", json={"events": ev})
        assert r.status_code == 200
        assert r.json()["events_used"] == k
