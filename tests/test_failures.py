"""Tests for the additive W4.1 typed failure vocabulary."""
from __future__ import annotations

import ast
import asyncio
from concurrent.futures import CancelledError as FutureCancelledError
from pathlib import Path

import pytest

from penrose.failures import (
    FAILURE_ROUTES,
    ROUTING_STATES,
    TYPED_FAILURES,
    ArtifactWriteFailure,
    DataUnavailable,
    EngineInvariantError,
    FidelityUncertain,
    PenroseFailure,
    SpecInvalid,
    TransientProviderFailure,
    engine_invariant_failure,
    is_graceful_failure,
    redact_operator_detail,
    route_for_failure,
)


@pytest.mark.parametrize("failure_type", TYPED_FAILURES)
def test_each_failure_has_safe_operator_message_and_private_audit_detail(failure_type):
    secret = "sk-" + "live-very-secret-token"
    path = "/home/example/private/catalog/credentials.json"
    raw_detail = {
        "message": f"provider failed with {secret} at {path}",
        "headers": {"Authorization": f"Bearer {secret}"},
        "provider_payload": {"api_key": secret},
    }
    audit = {"raw": raw_detail, "correlation_id": "corr-123"}

    failure = failure_type(detail=raw_detail, audit_detail=audit)

    assert isinstance(failure, PenroseFailure)
    assert failure.operator_message == str(failure)
    assert secret not in failure.operator_message
    assert path not in failure.operator_message
    assert "Bearer" not in failure.operator_message
    assert failure.audit_detail is audit


def test_artifact_write_failure_retains_original_cause_privately():
    cause = OSError("write failed for /home/example/private/run.json")

    failure = ArtifactWriteFailure("artifact persistence failed", cause=cause)

    assert failure.cause is cause
    assert failure.audit_detail is cause
    assert "/home/example/private/run.json" not in failure.operator_message


def test_redaction_covers_url_userinfo_tokens_paths_and_nested_provider_payloads():
    detail = (
        "request https://" + "operator:password@example.test/v1?api_key=sk-live-secret "
        "path=/private/tmp/claim.json token=plain-secret "
        "payload={'headers': {'X-API-Key': 'sk-live-secret'}}"
    )

    safe = redact_operator_detail(detail)

    assert "operator:password" not in safe
    assert "https://" not in safe
    assert "sk-live-secret" not in safe
    assert "/private/tmp/claim.json" not in safe
    assert "token=plain-secret" not in safe


def test_every_typed_failure_has_exactly_one_valid_route():
    assert set(FAILURE_ROUTES) == set(TYPED_FAILURES)
    assert len(FAILURE_ROUTES) == len(TYPED_FAILURES)

    for failure_type in TYPED_FAILURES:
        route = FAILURE_ROUTES[failure_type]
        assert set(route) == {"routing_state", "operator_response"}
        assert route["routing_state"] in ROUTING_STATES
        assert route["operator_response"]
        assert route_for_failure(failure_type("test detail")) == route
        assert route_for_failure(failure_type) == route


def test_control_flow_and_cancellation_are_not_graceful_failures():
    assert is_graceful_failure(KeyboardInterrupt()) is False
    assert is_graceful_failure(SystemExit()) is False
    assert is_graceful_failure(GeneratorExit()) is False
    assert is_graceful_failure(asyncio.CancelledError()) is False
    assert is_graceful_failure(FutureCancelledError()) is False
    assert is_graceful_failure(DataUnavailable("missing series")) is True


def test_engine_failure_has_stable_public_id_and_private_traceback():
    secret = "sk-" + "private-engine-secret"

    def fail():
        raise KeyError(f"defect at /private/tmp/runtime.json with {secret}")

    wrapped = []
    for _ in range(2):
        try:
            fail()
        except KeyError as exc:
            wrapped.append(engine_invariant_failure(exc, boundary="unit.engine"))

    first, second = wrapped
    assert first.operator_message == second.operator_message
    assert first.audit_detail["correlation_id"] == second.audit_detail["correlation_id"]
    assert first.audit_detail["correlation_id"].startswith("eng-")
    assert secret not in first.operator_message
    assert "/private/tmp/runtime.json" not in first.operator_message
    assert secret in first.audit_detail["traceback"]
    assert "/private/tmp/runtime.json" in first.audit_detail["traceback"]


def test_module_does_not_import_scripts_or_dashboard():
    module_path = Path(__file__).parents[1] / "src" / "penrose" / "failures.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)

    assert not any(name == "scripts" or name.startswith("scripts.") for name in imported)
    assert not any(name == "dashboard" or name.startswith("dashboard.") for name in imported)
