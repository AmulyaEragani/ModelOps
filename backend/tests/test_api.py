SAMPLE = {"air_temperature_k": 298.1, "process_temperature_k": 308.6, "rotational_speed_rpm": 1551,
          "torque_nm": 42.8, "tool_wear_min": 12, "product_type": "M"}


def test_health_and_ready(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").status_code == 200


def test_single_prediction_and_history(client):
    response = client.post("/api/v1/predictions", json=SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"machine_failure", "normal_operation"}
    assert 0 <= body["failure_probability"] <= 1
    assert client.get("/api/v1/predictions/history").json()[0]["request_id"] == body["request_id"]


def test_invalid_input(client):
    response = client.post("/api/v1/predictions", json={**SAMPLE, "torque_nm": -2})
    assert response.status_code == 422


def test_batch_prediction(client):
    csv = "air_temperature_k,process_temperature_k,rotational_speed_rpm,torque_nm,tool_wear_min,product_type\n298,308,1550,40,10,M\n"
    response = client.post("/api/v1/predictions/batch", files={"file": ("batch.csv", csv, "text/csv")})
    assert response.status_code == 200
    assert response.json()["total"] == 1


def test_model_and_metrics_endpoints(client):
    assert client.get("/api/v1/model").status_code == 200
    assert "accuracy" in client.get("/api/v1/model/evaluation").json()
    assert "modelops_api_requests_total" in client.get("/metrics").text
    assert isinstance(client.get("/api/v1/telemetry").json(), list)
