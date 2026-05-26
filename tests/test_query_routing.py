from backend.rag.query_processing import build_query_profile


def test_unwell_leave_routes_to_hr_sick_leave_terms():
    profile = build_query_profile("What type of leave is used when an employee is unwell?")

    assert profile["primary_intent"] == "leave"
    assert profile["domains"] == ("hr",)
    assert "sick leave" in profile["query_terms"]
    assert "medical leave" in profile["query_terms"]


def test_reimbursement_approvals_routes_to_finance_and_workflow():
    profile = build_query_profile("How do employees request reimbursement approvals?")

    assert profile["primary_intent"] == "reimbursement"
    assert "approval" in profile["secondary_intents"]
    assert "finance" in profile["domains"]
    assert "workflow" in profile["domains"]
    assert "expense reimbursement" in profile["hybrid_query"]["phrases"]
    assert "manager approval" in profile["hybrid_query"]["phrases"]


def test_security_purpose_does_not_expand_to_leave_or_hr():
    profile = build_query_profile("What is the purpose of protecting information assets?")

    assert profile["primary_intent"] == "security"
    assert profile["domains"] == ("security",)
    assert "leave" not in profile["query_terms"]
    assert "hr" not in profile["query_terms"]
    assert "information security" in profile["query_terms"]


def test_leave_reimbursement_query_keeps_mixed_domains():
    profile = build_query_profile("Explain leave carry forward reimbursement rules")

    assert profile["primary_intent"] in {"leave", "reimbursement"}
    assert {"leave", "reimbursement"} <= {profile["primary_intent"], *profile["secondary_intents"]}
    assert "hr" in profile["domains"]
    assert "finance" in profile["domains"]
    assert profile["domain_hint"] == "multi_policy"
