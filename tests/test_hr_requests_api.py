import uuid


def _auth_headers(token):
    return {"Authorization": f"Bearer {token}"}


def test_hr_request_thread_flow_and_chat_history_exclusion(client, employee_token, hr_token):
    unique_suffix = uuid.uuid4().hex[:8]
    subject = f"Leave clarification {unique_suffix}"
    description = f"I need help understanding leave carry-over rules ({unique_suffix})."

    create_response = client.post(
        "/hr/requests",
        headers=_auth_headers(employee_token),
        json={
            "subject": subject,
            "description": description,
            "priority": "high",
        },
    )

    assert create_response.status_code == 200
    create_payload = create_response.json()
    assert create_payload["success"] is True

    created_request = create_payload["data"]["request"]
    request_id = created_request["id"]

    assert request_id.startswith("hrreq:")
    assert created_request["subject"] == subject
    assert created_request["description"] == description
    assert created_request["status"] == "open"

    employee_list_response = client.get(
        "/hr/requests",
        headers=_auth_headers(employee_token),
    )

    assert employee_list_response.status_code == 200
    employee_requests = employee_list_response.json()["data"]["requests"]
    employee_request = next(
        request for request in employee_requests if request["id"] == request_id
    )
    assert employee_request["subject"] == subject

    reply_response = client.post(
        "/hr/reply",
        headers=_auth_headers(hr_token),
        json={
            "request_id": request_id,
            "message": "Carry-over is covered in the leave policy. I am reviewing the exact clause.",
        },
    )

    assert reply_response.status_code == 200
    reply_payload = reply_response.json()
    assert reply_payload["success"] is True
    assert reply_payload["data"]["reply"]["requestId"] == request_id

    status_response = client.post(
        "/hr/requests/status",
        headers=_auth_headers(hr_token),
        json={
            "request_id": request_id,
            "status": "closed",
        },
    )

    assert status_response.status_code == 200
    status_payload = status_response.json()
    assert status_payload["success"] is True
    assert status_payload["data"]["request"]["status"] == "closed"

    refreshed_employee_list = client.get(
        "/hr/requests",
        headers=_auth_headers(employee_token),
    )

    assert refreshed_employee_list.status_code == 200
    refreshed_request = next(
        request
        for request in refreshed_employee_list.json()["data"]["requests"]
        if request["id"] == request_id
    )
    assert refreshed_request["status"] == "closed"
    assert any("Carry-over is covered" in reply["message"] for reply in refreshed_request["replies"])
    assert any(reply["eventType"] == "status" for reply in refreshed_request["replies"])

    chat_history_response = client.get(
        "/chat-history",
        headers=_auth_headers(employee_token),
    )

    assert chat_history_response.status_code == 200
    history_items = chat_history_response.json()["data"]["history"]
    assert all(item["conversation_id"] != request_id for item in history_items)
