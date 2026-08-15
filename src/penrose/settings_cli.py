"""Thin command handlers for the typed operator-settings backend."""
from __future__ import annotations

import argparse
import getpass
import json
from pathlib import Path
import sys
from typing import Any, Callable

from .failures import redact_operator_detail
from . import settings


EXIT_OK = 0
EXIT_INVALID = 2
EXIT_CORRUPT = 3
EXIT_CONFLICT = 4


def add_settings_parsers(sub: argparse._SubParsersAction) -> None:
    configure = sub.add_parser("configure", help="interactive typed setup wizard")
    configure.add_argument("--project-root", help=argparse.SUPPRESS)
    configure.set_defaults(fn=cmd_configure)

    config = sub.add_parser("config", help="show, validate, or diagnose operator configuration")
    actions = config.add_subparsers(dest="config_action", required=True)
    for name, help_text, fn in (
        ("show", "show the redacted effective configuration", cmd_show),
        ("validate", "validate persisted and effective configuration", cmd_validate),
        ("doctor", "run non-mutating configuration readiness checks", cmd_doctor),
        ("rollback", "restore the previous non-secret project configuration", cmd_rollback),
    ):
        parser = actions.add_parser(name, help=help_text)
        parser.add_argument("--project-root", help=argparse.SUPPRESS)
        parser.add_argument("--json", action="store_true", help="print stable JSON")
        parser.set_defaults(fn=fn)


def _root(args: argparse.Namespace) -> Path:
    return Path(args.project_root).resolve() if getattr(args, "project_root", None) else settings.project_settings_path().parent


def _safe_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


def cmd_show(args: argparse.Namespace) -> int:
    root = _root(args)
    payload = {
        "schema_version": settings.SCHEMA_VERSION,
        "schema_hash": settings.schema_hash(),
        "fingerprint": settings.effective_config_fingerprint(project_root=root),
        "precedence": ["explicit", "environment", "project", "project_env", "user", "default"],
        "settings": settings.effective_configuration(project_root=root),
    }
    print(_safe_json(payload))
    return EXIT_OK


def _validate_effective(root: Path) -> list[str]:
    effective = settings.effective_configuration(project_root=root)
    errors: list[str] = []
    verifier_url = effective["models.verifier.base_url"]["value"]
    verifier_url_configured = verifier_url.get("host") not in {None, "invalid"}
    verifier_key = effective["models.verifier.api_key"]["value"]["configured"]
    if verifier_url_configured != verifier_key:
        errors.append("verifier URL and credential must be configured together")
    alpaca = effective["vendors.credential_status"]["value"]["alpaca"]
    alpaca_key = effective["vendors.alpaca_api_key"]["value"]["configured"]
    alpaca_secret = effective["vendors.alpaca_api_secret"]["value"]["configured"]
    if not alpaca and alpaca_key != alpaca_secret:
        errors.append("Alpaca key and secret must be configured together")
    return errors


def cmd_validate(args: argparse.Namespace) -> int:
    root = _root(args)
    project_values, revision = settings.read_settings_file(settings.project_settings_path(root))
    settings.validate_values(project_values, project_root=root)
    errors = _validate_effective(root)
    payload = {
        "status": "invalid" if errors else "valid",
        "schema_version": settings.SCHEMA_VERSION,
        "revision": "present" if revision else "not_created",
        "fingerprint": settings.effective_config_fingerprint(project_root=root),
        "errors": errors,
    }
    print(_safe_json(payload) if getattr(args, "json", False) else (
        "configuration valid" if not errors else "configuration invalid: " + "; ".join(errors)
    ))
    return EXIT_INVALID if errors else EXIT_OK


def cmd_doctor(args: argparse.Namespace) -> int:
    report = settings.doctor(project_root=_root(args))
    if getattr(args, "json", False):
        print(_safe_json(report))
    else:
        print(f"configuration doctor: {report['status']}")
        for row in report["checks"]:
            print(f"  {row['status']:<7} {row['check']}: {row['detail']}")
        if report["restart_scopes"]:
            print("  restart: " + ", ".join(report["restart_scopes"]))
        print(f"  fingerprint: {report['fingerprint']}")
    return EXIT_INVALID if report["errors"] else EXIT_OK


def cmd_rollback(args: argparse.Namespace) -> int:
    revision = settings.rollback_settings_file(settings.project_settings_path(_root(args)))
    payload = {"status": "rolled_back", "revision": revision, "secrets_changed": False}
    print(_safe_json(payload) if getattr(args, "json", False) else "restored previous non-secret configuration")
    return EXIT_OK


_WIZARD_ORDER = (
    "models.primary.base_url", "models.primary.model", "models.primary.api_key",
    "models.verifier.base_url", "models.verifier.model", "models.verifier.api_key",
    "budgets.daily_llm_spend_usd", "runtime.worker_count", "runtime.worker_default_cap",
    "runtime.worker_hard_cap", "budgets.claim_time_seconds", "timeouts.default_seconds",
    "timeouts.claim_extractor_seconds", "timeouts.verifier_seconds", "data.catalog_dir",
    "data.auto_source", "data.allow_synthetic_dev", "vendors.fred_api_key",
    "vendors.alphavantage_api_key", "support.email", "support.contact_consent_default",
    "features.generative_layer", "features.dashboard_pennie_chat",
    "features.shared_corpus_participation",
    "dashboard.port", "dashboard.refresh_seconds",
)


def _prompt_value(
    spec: settings.SettingSpec,
    *,
    current: dict[str, Any],
    input_fn: Callable[[str], str],
    secret_input_fn: Callable[[str], str],
) -> tuple[str, Any] | None:
    if spec.secret:
        status = current[spec.id]["value"]
        state = f"configured via {status['source']}" if status["configured"] else "missing"
        raw = secret_input_fn(f"{spec.title} ({state}; Enter preserves, !remove deletes): ")
    else:
        shown = current[spec.id]["value"]
        raw = input_fn(f"{spec.title} [safe current: {json.dumps(shown, sort_keys=True)}] "
                       "(Enter preserves, !remove restores default): ")
    if raw == "":
        return None
    if raw.strip().lower() == "!remove":
        return "remove", None
    return "set", settings.coerce_value(spec, raw)


def run_configure(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] = input,
    secret_input_fn: Callable[[str], str] = getpass.getpass,
    stdin_isatty: Callable[[], bool] | None = None,
) -> int:
    isatty = stdin_isatty or sys.stdin.isatty
    if not isatty():
        print("penrose configure requires an interactive TTY; automation must use environment or files")
        return EXIT_INVALID
    root = _root(args)
    path = settings.project_settings_path(root)
    persisted, revision = settings.read_settings_file(path)
    current = settings.effective_configuration(project_root=root)
    candidate = dict(persisted)
    secret_actions: dict[str, tuple[str, str | None]] = {}

    print("Penrose typed configuration wizard")
    print("Precedence: explicit run override > process environment > project settings > project .env > user settings > default.")
    print("Displayed values are redacted; credentials are write-only and never echoed.")

    changed: list[str] = []
    restart_scopes: set[str] = set()
    for setting_id in _WIZARD_ORDER:
        spec = settings.SETTINGS_BY_ID[setting_id]
        action = _prompt_value(
            spec, current=current, input_fn=input_fn, secret_input_fn=secret_input_fn,
        )
        if action is None:
            continue
        verb, value = action
        changed.append(setting_id)
        if spec.restart_scope != "none":
            restart_scopes.add(spec.restart_scope)
        if spec.secret:
            secret_actions[setting_id] = (verb, value)
        elif verb == "remove":
            candidate.pop(setting_id, None)
        else:
            candidate[setting_id] = value

    settings.validate_values(candidate, project_root=root)
    # Validate dependent write-only fields against pending actions without ever
    # materializing an existing credential in the read model.
    def future_secret(setting_id: str) -> bool:
        action = secret_actions.get(setting_id)
        if action:
            return action[0] == "set"
        return bool(current[setting_id]["value"]["configured"])

    staged = settings.effective_configuration(project_root=root, explicit=candidate)
    verifier_host = staged["models.verifier.base_url"]["value"].get("host")
    if (verifier_host not in {None, "invalid"}) != future_secret("models.verifier.api_key"):
        raise settings.SettingsError("verifier URL and credential must be configured together")
    if future_secret("vendors.alpaca_api_key") != future_secret("vendors.alpaca_api_secret"):
        raise settings.SettingsError("Alpaca key and secret must be configured together")

    print("Redacted staged changes: " + (", ".join(changed) if changed else "none"))
    confirm = input_fn("Apply atomically? [y/N]: ").strip().lower()
    if confirm not in {"y", "yes"}:
        print("No configuration changes were saved.")
        return EXIT_OK
    if candidate != persisted:
        settings.save_settings_file(path, candidate, expected_revision=revision)
    warnings: list[str] = []
    for setting_id, (verb, value) in secret_actions.items():
        status = (
            settings.remove_secret(setting_id, project_root=root)
            if verb == "remove"
            else settings.set_secret(setting_id, str(value), project_root=root)
        )
        if status.get("warning"):
            warnings.append(str(status["warning"]))
    print("Configuration saved: " + str(path))
    print("Changed: " + (", ".join(changed) if changed else "none"))
    missing = [
        item.id for item in settings.SETTINGS if item.secret
        and settings.secret_status(item.id, project_root=root)["missing"]
    ]
    print("Missing optional/required credentials: " + (", ".join(missing) if missing else "none"))
    if restart_scopes:
        print("Activation/restart scopes: " + ", ".join(sorted(restart_scopes)))
    for warning in sorted(set(warnings)):
        print("Warning: " + warning)
    return EXIT_OK


def cmd_configure(args: argparse.Namespace) -> int:
    return run_configure(args)


def safe_failure_exit(exc: Exception) -> int:
    """Map settings failures to useful codes without leaking exception detail."""
    print("penrose: " + redact_operator_detail(exc))
    if isinstance(exc, settings.SettingsCorruptError):
        return EXIT_CORRUPT
    if isinstance(exc, settings.SettingsConflictError):
        return EXIT_CONFLICT
    return EXIT_INVALID


__all__ = [
    "add_settings_parsers", "cmd_configure", "cmd_show", "cmd_validate", "cmd_doctor",
    "cmd_rollback", "run_configure", "safe_failure_exit", "EXIT_OK", "EXIT_INVALID",
    "EXIT_CORRUPT", "EXIT_CONFLICT",
]
