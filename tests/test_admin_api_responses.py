def assert_api_envelope(payload):
    assert isinstance(payload, dict)
    assert "success" in payload
    assert "data" in payload
    assert "error" in payload


def test_admin_documents_returns_envelope(client, admin_token):
    response = client.get(
        "/documents",
        headers={"Authorization": f"Bearer {admin_token}"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")

    payload = response.json()
    assert_api_envelope(payload)
    assert payload["success"] is True
    assert isinstance(payload["data"].get("documents"), list)


def test_admin_analytics_returns_envelope(client, admin_token):
    response = client.get(
        "/analytics/admin",
        headers={"Authorization": f"Bearer {admin_token}"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert_api_envelope(payload)
    assert payload["success"] is True
    assert "total_users" in payload["data"]


def test_validation_errors_return_json_envelope(client, employee_token):
    response = client.post(
        "/upload",
        headers={"Authorization": f"Bearer {employee_token}"},
        data={"document_mode": "manual"},
    )

    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/json")

    payload = response.json()
    assert_api_envelope(payload)
    assert payload["success"] is False
    assert payload["error"] == "Request validation failed."
