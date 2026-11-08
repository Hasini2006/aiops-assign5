import re
import uuid

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import eta_app

predict_url = "/v1/models/eta:predict"

valid_instance = {
    "distance_km": 12.5, "n_stops": 4, "hour": 8, "weekday": 2,
    "traffic_index": 0.4, "rain": 0, "weight_kg": 10.0,
}

@pytest.fixture()
def client():
    # raise_server_exceptions=False -> the test sees the real HTTP 500, like a real client would
    return TestClient(eta_app.app, raise_server_exceptions=False)


def make_instance(**changes):
    """copy of the valid instance with some fields changed."""
    instance = dict(valid_instance)
    instance.update(changes)
    return instance


def error_fields(response):
    """field names listed in a validation_failed body."""
    return [detail["field"] for detail in response.json()["details"]]


def read_counter(metrics_text, path, status):
    """value of eta_requests_total{path=...,status=...} (0 if the series does not exist yet)."""
    pattern = rf'eta_requests_total\{{path="{re.escape(path)}",status="{status}"\}} ([0-9.e+]+)'
    match = re.search(pattern, metrics_text)
    return float(match.group(1)) if match else 0.0


# ------------------------------------------------------------------ 1-2: valid request
def test_valid_request(client):
    response = client.post(predict_url, json={"instances": [valid_instance]})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"predictions", "model_version", "request_id"}
    assert len(body["predictions"]) == 1
    assert isinstance(body["predictions"][0], float)
    assert body["model_version"] == eta_app.MODEL_VERSION
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_prediction_matches_model_and_is_rounded(client):
    response = client.post(predict_url, json={"instances": [valid_instance]})
    prediction = response.json()["predictions"][0]

    features = pd.DataFrame([valid_instance])[eta_app.FEATURE_COLUMNS]
    expected_minutes = round(float(eta_app.model.predict(features)[0]), 1)
    assert prediction == expected_minutes


# ------------------------------------------------------------------ 3: batch order
def test_batch_order_preserved(client):
    batch = [make_instance(distance_km=distance, n_stops=stops)
             for distance, stops in [(2, 1), (150, 20), (40, 9), (0.5, 1), (90, 15)]]

    batch_predictions = client.post(predict_url, json={"instances": batch}).json()["predictions"]
    single_predictions = [client.post(predict_url, json={"instances": [instance]}).json()["predictions"][0]
                          for instance in batch]

    assert batch_predictions == single_predictions
    assert len(set(batch_predictions)) == len(batch)     # all different, so a reordering would be caught


# ------------------------------------------------------------------ 4-6: three kinds of invalid input
def test_invalid_missing_field(client):
    instance = dict(valid_instance)
    del instance["traffic_index"]
    response = client.post(predict_url, json={"instances": [instance]})

    assert response.status_code == 422
    assert response.json()["error"] == "validation_failed"
    assert any("traffic_index" in field for field in error_fields(response))


def test_invalid_out_of_range(client):
    out_of_range = {"distance_km": 600, "n_stops": 0, "hour": 24, "weekday": 7,
                    "traffic_index": 1.5, "rain": 2, "weight_kg": 0}
    response = client.post(predict_url, json={"instances": [out_of_range]})

    assert response.status_code == 422
    fields = error_fields(response)
    for feature in out_of_range:                         # every bad feature is reported
        assert any(feature in field for field in fields)


def test_invalid_wrong_type(client):
    response = client.post(predict_url, json={"instances": [make_instance(n_stops="many")]})

    assert response.status_code == 422
    assert response.json()["error"] == "validation_failed"
    assert any("n_stops" in field for field in error_fields(response))


# ------------------------------------------------------------------ 7-8: cross-field rule
def test_cross_field_rule_rejects_infeasible(client):
    infeasible_instance = make_instance(distance_km=150.5, n_stops=21)
    response = client.post(predict_url, json={"instances": [valid_instance, infeasible_instance]})

    assert response.status_code == 422
    assert "infeasible" in response.text
    assert any(field.startswith("instances.1") for field in error_fields(response))   # points at row 1


def test_cross_field_rule_needs_both_conditions(client):
    feasible_batch = [
        make_instance(distance_km=150, n_stops=60),      # distance exactly at the limit
        make_instance(distance_km=400, n_stops=20),      # stops exactly at the limit
    ]
    response = client.post(predict_url, json={"instances": feasible_batch})
    assert response.status_code == 200


# ------------------------------------------------------------------ 9-10: batch-size limits (1-500)
def test_batch_size_lower_limit(client):
    empty_response = client.post(predict_url, json={"instances": []})
    single_response = client.post(predict_url, json={"instances": [valid_instance]})

    assert empty_response.status_code == 422
    assert "instances" in error_fields(empty_response)
    assert single_response.status_code == 200


def test_batch_size_upper_limit(client):
    max_response = client.post(predict_url, json={"instances": [valid_instance] * 500})
    too_big_response = client.post(predict_url, json={"instances": [valid_instance] * 501})

    assert max_response.status_code == 200
    assert len(max_response.json()["predictions"]) == 500
    assert too_big_response.status_code == 422


# ------------------------------------------------------------------ 11-13: request id
def test_request_id_echoed(client):
    response = client.post(predict_url, json={"instances": [valid_instance]},
                           headers={"X-Request-ID": "abc-123"})

    assert response.headers["X-Request-ID"] == "abc-123"
    assert response.json()["request_id"] == "abc-123"


def test_request_id_generated(client):
    first_response = client.post(predict_url, json={"instances": [valid_instance]})
    second_response = client.post(predict_url, json={"instances": [valid_instance]})
    request_id = first_response.headers["X-Request-ID"]

    assert uuid.UUID(request_id)                                     # a valid uuid
    assert first_response.json()["request_id"] == request_id
    assert request_id != second_response.headers["X-Request-ID"]    # a new one per request


def test_request_id_on_error(client):
    echoed_response = client.post(predict_url, json={"instances": []}, headers={"X-Request-ID": "err-1"})
    generated_response = client.post(predict_url, json={"instances": []})

    assert echoed_response.status_code == 422
    assert echoed_response.headers["X-Request-ID"] == "err-1"
    assert echoed_response.json()["request_id"] == "err-1"

    generated_id = generated_response.headers["X-Request-ID"]
    assert uuid.UUID(generated_id)
    assert generated_response.json()["request_id"] == generated_id


# ------------------------------------------------------------------ 14: metrics
def test_metrics_output(client):
    metrics_before = client.get("/metrics").text
    ok_before = read_counter(metrics_before, predict_url, "200")
    invalid_before = read_counter(metrics_before, predict_url, "422")

    client.post(predict_url, json={"instances": [valid_instance]})
    client.post(predict_url, json={"instances": [valid_instance]})
    client.post(predict_url, json={"instances": []})
    metrics_response = client.get("/metrics")
    metrics_text = metrics_response.text

    # counter eta_requests_total{path, status}
    assert metrics_response.status_code == 200
    assert metrics_response.headers["content-type"].startswith("text/plain")
    assert read_counter(metrics_text, predict_url, "200") == ok_before + 2
    assert read_counter(metrics_text, predict_url, "422") == invalid_before + 1

    # latency histogram: several buckets incl. +Inf, plus _sum and _count
    assert "# TYPE eta_request_latency_seconds histogram" in metrics_text
    bucket_lines = re.findall(r"eta_request_latency_seconds_bucket\{.*\}", metrics_text)
    assert len(bucket_lines) >= 5
    assert any('le="+Inf"' in line for line in bucket_lines)
    assert "eta_request_latency_seconds_sum" in metrics_text
    assert "eta_request_latency_seconds_count" in metrics_text

    # requests to /metrics itself are not counted
    assert 'path="/metrics"' not in metrics_text


# ------------------------------------------------------------------ 15: generic 500
def test_generic_500_when_model_raises(client, monkeypatch):
    class failing_model:
        def predict(self, features):
            raise RuntimeError("secret-internal-detail /opt/model.joblib")

    monkeypatch.setattr(eta_app, "model", failing_model())
    response = client.post(predict_url, json={"instances": [valid_instance]},
                           headers={"X-Request-ID": "boom-1"})

    assert response.status_code == 500
    assert response.json() == {"error": "internal_error", "request_id": "boom-1"}
    assert "secret" not in response.text and "Traceback" not in response.text  
    assert response.headers["X-Request-ID"] == "boom-1"