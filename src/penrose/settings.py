"""Typed operator settings layered additively over :mod:`penrose.config`.

``config.py`` remains Penrose's sole runtime resolver.  This module is the
package-owned metadata, validation, persistence, wizard, and diagnostics layer:
it declares the versioned defaults and environment names, reads the values the
existing resolver understands, and (for CLI launches) supplies persisted values
through the same environment seam *before* ``config.py`` is imported.  It never
rewrites, snapshots, or replaces ``config.py`` resolution.  The consistency
test proves that schema defaults and environment mappings remain aligned with
the existing resolver.

Non-secret project preferences live in ``.penrose-settings.json`` at the
project root (or the XDG user file at ``~/.config/penrose/settings.json``).
Those files are operational configuration, never scientific ledgers.  Secrets
are write-only: an optional OS keyring is preferred, with an owner-only project
``.env`` fallback.  No public read/export API in this module returns a secret.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Callable, Mapping
from urllib.parse import parse_qsl, urlsplit

from .failures import redact_operator_detail
from . import storage


SCHEMA_VERSION = 1
PROJECT_FILE_NAME = ".penrose-settings.json"
USER_FILE_NAME = "settings.json"
MAX_SETTING_CHARS = 4096
MAX_SECRET_CHARS = 16384
KEYRING_SERVICE_PREFIX = "penrose.operator-settings"

CLASSIFICATIONS = frozenset({
    "secret", "operator_editable", "runtime_editable", "scientific_policy",
    "authority_security", "derived_read_only",
})
EDITABILITIES = frozenset({"operator", "runtime", "read_only", "write_only"})
RESTART_SCOPES = frozenset({"none", "dashboard", "next_run", "full_process"})
DIAGNOSTIC_VISIBILITIES = frozenset({"visible", "status_only", "hidden"})
RISK_CLASSES = frozenset({"low", "moderate", "high", "critical"})


class SettingsError(ValueError):
    """A safe, actionable operator-configuration failure."""


class SettingsCorruptError(SettingsError):
    """A persisted file is malformed or fails its revision check."""


class SettingsConflictError(SettingsError):
    """A concurrent writer changed the file after it was read."""


class SettingsPermissionError(SettingsError):
    """A settings or fallback-secret file has unsafe permissions."""


@dataclass(frozen=True)
class SettingSpec:
    id: str
    category: str
    title: str
    description: str
    value_type: str
    default: Any
    env_var: str | None
    secret: bool
    editability: str
    validator: str
    restart_scope: str
    risk_class: str
    classification: str
    diagnostic_visibility: str
    doc_link: str
    constraints: Mapping[str, Any] = field(default_factory=dict)
    default_from: str | None = None
    config_binding: str | None = None
    fingerprinted: bool = True


_DOC = "docs/CONFIGURATION.md"


def _spec(
    id: str,
    category: str,
    title: str,
    description: str,
    value_type: str,
    default: Any,
    env_var: str | None,
    *,
    secret: bool = False,
    editability: str = "operator",
    validator: str = "text",
    restart_scope: str = "next_run",
    risk_class: str = "moderate",
    classification: str = "operator_editable",
    diagnostic_visibility: str = "visible",
    constraints: Mapping[str, Any] | None = None,
    default_from: str | None = None,
    config_binding: str | None = None,
    fingerprinted: bool = True,
) -> SettingSpec:
    return SettingSpec(
        id=id, category=category, title=title, description=description,
        value_type=value_type, default=default, env_var=env_var, secret=secret,
        editability=editability, validator=validator, restart_scope=restart_scope,
        risk_class=risk_class, classification=classification,
        diagnostic_visibility=diagnostic_visibility, doc_link=f"{_DOC}#{category}",
        constraints=dict(constraints or {}), default_from=default_from,
        config_binding=config_binding, fingerprinted=fingerprinted,
    )


SETTINGS: tuple[SettingSpec, ...] = (
    _spec("models.primary.base_url", "models", "Primary LLM base URL",
          "OpenAI-compatible endpoint used for normal model roles.", "url",
          "https://api.artificialanalysis.ai/v1", "PENROSE_LLM_BASE_URL",
          validator="url", restart_scope="full_process", risk_class="high"),
    _spec("models.primary.model", "models", "Primary LLM model",
          "Default model name used by every role without an explicit role override.", "string",
          "glm-5.2", "PENROSE_LLM_DEFAULT_MODEL", validator="model",
          restart_scope="full_process", risk_class="high", config_binding="DEFAULT_LLM_MODEL"),
    _spec("models.primary.api_key", "models", "Primary LLM API credential",
          "Write-only credential for the primary provider.", "secret", "",
          "PENROSE_LLM_API_KEY", secret=True, editability="write_only",
          validator="secret", restart_scope="full_process", risk_class="critical",
          classification="secret", diagnostic_visibility="status_only", fingerprinted=False),
    _spec("models.verifier.base_url", "models", "Verifier base URL",
          "Optional independent OpenAI-compatible verifier endpoint.", "url", "",
          "PENROSE_LLM_VERIFIER_BASE_URL", validator="optional_url",
          restart_scope="full_process", risk_class="high",
          config_binding="VERIFIER_LLM_BASE_URL"),
    _spec("models.verifier.model", "models", "Verifier model",
          "Model used for fidelity review; defaults to the primary model.", "string",
          "glm-5.2", "PENROSE_LLM_VERIFIER_MODEL", validator="model",
          restart_scope="full_process", risk_class="high",
          default_from="models.primary.model", config_binding="VERIFIER_LLM_MODEL"),
    _spec("models.verifier.api_key", "models", "Verifier API credential",
          "Write-only credential for an independent verifier endpoint.", "secret", "",
          "PENROSE_LLM_VERIFIER_API_KEY", secret=True, editability="write_only",
          validator="secret", restart_scope="full_process", risk_class="critical",
          classification="secret", diagnostic_visibility="status_only", fingerprinted=False),
    _spec("research.publisher_private_key", "research-records", "Publisher signing key",
          "Write-only Ed25519 private key for signing reproducible research records.", "secret", "",
          "PENROSE_PUBLISHER_PRIVATE_KEY", secret=True, editability="write_only",
          validator="pem_secret", restart_scope="full_process", risk_class="critical",
          classification="secret", diagnostic_visibility="status_only", fingerprinted=False),
    _spec("budgets.daily_llm_spend_usd", "runtime-budgets", "Daily LLM spend cap",
          "Hard daily model-spend ceiling in US dollars.", "float", 40.0,
          "PENROSE_LLM_MAX_USD_DAY", validator="nonnegative_float",
          constraints={"minimum": 0.0, "maximum": 100000.0},
          config_binding="LLM_BUDGET.max_usd_per_day"),
    _spec("budgets.claim_time_seconds", "runtime-budgets", "Per-claim time budget",
          "Optional wall-clock budget per claim; zero disables the budget.", "float", 0.0,
          "PENROSE_CLAIM_TIME_BUDGET_SECONDS", validator="nonnegative_float",
          constraints={"minimum": 0.0, "maximum": 604800.0},
          config_binding="CLAIM_TIME_BUDGET_SECONDS"),
    _spec("runtime.worker_count", "runtime-budgets", "Claim workers",
          "Requested claim workers: an integer, auto, or default.", "worker_count", "default",
          "PENROSE_MAX_CLAIM_WORKERS", validator="worker_count",
          constraints={"minimum": 1, "maximum": 16, "choices": ["default", "auto"]}),
    _spec("runtime.worker_default_cap", "runtime-budgets", "Default worker cap",
          "Maximum used by the hardware-aware default worker selection.", "integer", 4,
          "PENROSE_WORKER_DEFAULT_CAP", validator="positive_int",
          constraints={"minimum": 1, "maximum": 16}),
    _spec("runtime.worker_hard_cap", "runtime-budgets", "Automatic worker hard cap",
          "Absolute ceiling for auto-selected workers.", "integer", 8,
          "PENROSE_WORKER_HARD_CAP", validator="positive_int",
          constraints={"minimum": 1, "maximum": 16}),
    _spec("timeouts.default_seconds", "runtime-budgets", "Default model timeout",
          "Retry-safe timeout for ordinary model requests.", "integer", 90,
          "PENROSE_LLM_TIMEOUT_DEFAULT", validator="positive_int",
          constraints={"minimum": 1, "maximum": 3600},
          config_binding="LLM_TIMEOUTS.default"),
    _spec("timeouts.claim_extractor_seconds", "runtime-budgets", "Claim extractor timeout",
          "Retry-safe timeout for long claim-extraction requests.", "integer", 240,
          "PENROSE_LLM_TIMEOUT_CLAIM_EXTRACTOR", validator="positive_int",
          constraints={"minimum": 1, "maximum": 3600},
          config_binding="LLM_TIMEOUTS.claim_extractor"),
    _spec("timeouts.verifier_seconds", "runtime-budgets", "Verifier timeout",
          "Retry-safe timeout for fidelity-verifier requests.", "integer", 150,
          "PENROSE_LLM_TIMEOUT_FIDELITY_REFUTER", validator="positive_int",
          constraints={"minimum": 1, "maximum": 3600},
          config_binding="LLM_TIMEOUTS.fidelity_refuter"),
    _spec("data.catalog_dir", "data-sources", "Local data catalog directory",
          "Directory containing the optional provenance-carrying data catalog.", "path",
          "${PROJECT_ROOT}/data", "PENROSE_DATA_DIR", validator="directory",
          restart_scope="next_run", risk_class="high", config_binding="DATA_DIR",
          diagnostic_visibility="hidden"),
    _spec("data.auto_source", "data-sources", "Automatic source acquisition",
          "Allow declared vendor adapters to fetch missing public series.", "boolean", False,
          "PENROSE_AUTO_SOURCE", validator="boolean", risk_class="high",
          config_binding="AUTO_SOURCE.enabled"),
    _spec("data.allow_synthetic_dev", "data-sources", "Synthetic-data development mode",
          "Development-only synthetic substitution; never a production-data claim.", "boolean", False,
          "PENROSE_ALLOW_SYNTHETIC", validator="boolean", risk_class="critical",
          config_binding="ALLOW_SYNTHETIC"),
    _spec("vendors.fred_api_key", "data-sources", "FRED credential",
          "Write-only FRED vendor credential.", "secret", "", "FRED_API_KEY",
          secret=True, editability="write_only", validator="secret",
          classification="secret", diagnostic_visibility="status_only",
          risk_class="critical", fingerprinted=False),
    _spec("vendors.alphavantage_api_key", "data-sources", "Alpha Vantage credential",
          "Write-only Alpha Vantage vendor credential.", "secret", "",
          "ALPHAVANTAGE_API_KEY", secret=True, editability="write_only",
          validator="secret", classification="secret", diagnostic_visibility="status_only",
          risk_class="critical", fingerprinted=False),
    _spec("vendors.polygon_api_key", "data-sources", "Polygon credential",
          "Write-only Polygon vendor credential.", "secret", "", "POLYGON_API_KEY",
          secret=True, editability="write_only", validator="secret",
          classification="secret", diagnostic_visibility="status_only",
          risk_class="critical", fingerprinted=False),
    _spec("vendors.tiingo_api_key", "data-sources", "Tiingo credential",
          "Write-only Tiingo vendor credential.", "secret", "", "TIINGO_API_KEY",
          secret=True, editability="write_only", validator="secret",
          classification="secret", diagnostic_visibility="status_only",
          risk_class="critical", fingerprinted=False),
    _spec("vendors.alpaca_api_key", "data-sources", "Alpaca key",
          "Write-only Alpaca key identifier.", "secret", "", "ALPACA_API_KEY",
          secret=True, editability="write_only", validator="secret",
          classification="secret", diagnostic_visibility="status_only",
          risk_class="critical", fingerprinted=False),
    _spec("vendors.alpaca_api_secret", "data-sources", "Alpaca secret",
          "Write-only Alpaca API secret.", "secret", "", "ALPACA_API_SECRET",
          secret=True, editability="write_only", validator="secret",
          classification="secret", diagnostic_visibility="status_only",
          risk_class="critical", fingerprinted=False),
    _spec("vendors.credential_status", "data-sources", "Vendor credential status",
          "Derived availability only; credential values are never readable.", "status", {}, None,
          editability="read_only", validator="derived", restart_scope="none", risk_class="low",
          classification="derived_read_only", diagnostic_visibility="status_only",
          fingerprinted=False),
    _spec("dashboard.port", "dashboard", "Dashboard port",
          "Loopback port used by the local dashboard.", "integer", 8077, "PENROSE_PORT",
          validator="port", restart_scope="dashboard", constraints={"minimum": 1, "maximum": 65535}),
    _spec("dashboard.refresh_seconds", "dashboard", "Dashboard refresh interval",
          "Refresh interval for the local dashboard projection.", "integer", 60, None,
          validator="positive_int", restart_scope="dashboard",
          constraints={"minimum": 5, "maximum": 3600}),
    _spec("support.email", "support", "Support email",
          "Optional local contact address; never transmitted without per-request consent.", "email", "", None,
          validator="optional_email", restart_scope="none", risk_class="high",
          diagnostic_visibility="status_only", fingerprinted=False),
    _spec("support.contact_consent_default", "support", "Default support contact consent",
          "Default-off suggestion only; every support request asks independently.", "boolean", False, None,
          validator="must_be_false", restart_scope="none", risk_class="high"),
    _spec("features.generative_layer", "features", "Generative layer availability",
          "Enables generation surfaces only; grants no confirmation or P9 authority.", "boolean", False,
          "PENROSE_GENERATIVE_LAYER", validator="boolean", risk_class="critical",
          config_binding="GENERATIVE_LAYER_ENABLED"),
    _spec("features.dashboard_pennie_chat", "features", "Pennie dashboard chat",
          "Shows the read-only Pennie chat drawer and Overview queue briefing.", "boolean", True,
          None, validator="boolean", restart_scope="dashboard", risk_class="low"),
    _spec("features.shared_corpus_participation", "privacy-shared-corpus",
          "Shared-corpus participation", "Stub-only future-interest state. No transport or upload exists.",
          "boolean", False, None, validator="must_be_false", restart_scope="none",
          risk_class="critical"),
)

SETTINGS_BY_ID = {item.id: item for item in SETTINGS}
if len(SETTINGS_BY_ID) != len(SETTINGS):  # pragma: no cover - import-time schema invariant
    raise RuntimeError("duplicate operator setting id")


def project_settings_path(project_root: str | Path | None = None) -> Path:
    return Path(project_root or _default_project_root()).resolve() / PROJECT_FILE_NAME


def user_settings_path(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    base = Path(env.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base / "penrose" / USER_FILE_NAME


def project_env_path(project_root: str | Path | None = None) -> Path:
    return Path(project_root or _default_project_root()).resolve() / ".env"


def _default_project_root() -> Path:
    # Derive the root without importing config; persisted values must be loaded
    # before config's import-time environment reads occur.
    return Path(__file__).resolve().parents[2]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def export_schema() -> dict[str, Any]:
    """Return deterministic public schema data with no callable or secret value."""
    fields = []
    for item in SETTINGS:
        row = asdict(item)
        row["constraints"] = dict(sorted(row["constraints"].items()))
        if item.secret:
            row["default"] = None
        fields.append(row)
    return {"schema_version": SCHEMA_VERSION, "fields": fields}


def export_schema_json(*, pretty: bool = False) -> str:
    if pretty:
        return json.dumps(export_schema(), indent=2, sort_keys=True) + "\n"
    return _canonical_json(export_schema()) + "\n"


def schema_hash() -> str:
    return _digest(export_schema())


def _file_payload(values: Mapping[str, Any]) -> dict[str, Any]:
    clean = dict(sorted(values.items()))
    base = {"schema_version": SCHEMA_VERSION, "values": clean}
    return base | {"revision": _digest(base)}


def _safe_error(exc: object) -> str:
    return redact_operator_detail(exc)


def _check_unknown(values: Mapping[str, Any], *, persisted: bool = False) -> None:
    unknown = sorted(set(values) - set(SETTINGS_BY_ID))
    if unknown:
        kind = "persisted keys" if persisted else "setting ids"
        raise SettingsError(f"unknown {kind}: {', '.join(unknown)}")
    forbidden = sorted(key for key in values if SETTINGS_BY_ID[key].secret)
    if persisted and forbidden:
        raise SettingsCorruptError(
            "secret settings are forbidden in the readable operator file: " + ", ".join(forbidden)
        )


_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})
_EMAIL_RE = re.compile(r"^[^\s@]{1,64}@[^\s@]{1,190}$")
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/+-]{0,254}$")
_SENSITIVE_QUERY = frozenset({"key", "api_key", "apikey", "token", "secret", "password", "credential"})


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in _TRUE:
        return True
    if normalized in _FALSE:
        return False
    raise SettingsError("expected true/false")


def _validate_url(value: str, *, optional: bool) -> str:
    value = value.strip()
    if optional and not value:
        return ""
    try:
        parsed = urlsplit(value)
    except ValueError as exc:
        raise SettingsError("URL is malformed") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise SettingsError("URL must use http or https and include a host")
    if parsed.username is not None or parsed.password is not None:
        raise SettingsError("URL userinfo is forbidden; store credentials in the write-only field")
    if any(key.lower() in _SENSITIVE_QUERY for key, _ in parse_qsl(parsed.query, keep_blank_values=True)):
        raise SettingsError("credential-like URL query parameters are forbidden")
    return value.rstrip("/")


def coerce_value(spec: SettingSpec, value: Any, *, project_root: str | Path | None = None) -> Any:
    """Coerce and validate one value without exposing secret content in errors."""
    if spec.editability == "read_only":
        raise SettingsError(f"{spec.id} is read-only")
    limit = MAX_SECRET_CHARS if spec.secret else MAX_SETTING_CHARS
    if isinstance(value, str) and (
        len(value) > limit or "\x00" in value
        or (spec.validator != "pem_secret" and ("\n" in value or "\r" in value))
    ):
        raise SettingsError(f"{spec.id} contains forbidden or oversized input")
    try:
        if spec.validator == "boolean":
            return _parse_bool(value)
        if spec.validator == "must_be_false":
            parsed = _parse_bool(value)
            if parsed:
                raise SettingsError(f"{spec.id} is a default-off stub and cannot be enabled")
            return False
        if spec.validator in {"nonnegative_float"}:
            parsed = float(value)
        elif spec.validator in {"positive_int", "port"}:
            if isinstance(value, bool):
                raise ValueError
            parsed = int(value)
        elif spec.validator == "worker_count":
            normalized = str(value).strip().lower()
            if normalized in {"default", "auto"}:
                return normalized
            parsed = int(normalized)
        elif spec.validator in {"url", "optional_url"}:
            return _validate_url(str(value), optional=spec.validator == "optional_url")
        elif spec.validator == "model":
            normalized = str(value).strip()
            if not _MODEL_RE.fullmatch(normalized):
                raise SettingsError("model name contains unsupported characters")
            return normalized
        elif spec.validator == "optional_email":
            normalized = str(value).strip()
            if normalized and (len(normalized) > 254 or not _EMAIL_RE.fullmatch(normalized)):
                raise SettingsError("support email is not valid")
            return normalized
        elif spec.validator == "directory":
            normalized = str(value).strip()
            if not normalized:
                raise SettingsError("catalog directory cannot be empty")
            return str(Path(normalized).expanduser())
        elif spec.validator == "secret":
            normalized = str(value)
            if not normalized:
                raise SettingsError("secret replacement cannot be empty")
            return normalized
        elif spec.validator == "pem_secret":
            normalized = str(value).replace("\r\n", "\n")
            begin_marker = "-----BEGIN " + "PRIVATE KEY-----"
            end_marker = "-----END " + "PRIVATE KEY-----"
            if not re.fullmatch(
                re.escape(begin_marker) + r"\n[A-Za-z0-9+/=\n]+\n" + re.escape(end_marker) + r"\n?",
                normalized,
            ):
                raise SettingsError("publisher signing key must be a PKCS8 PEM")
            return normalized
        else:
            return str(value).strip()
        minimum = spec.constraints.get("minimum")
        maximum = spec.constraints.get("maximum")
        if minimum is not None and parsed < minimum:
            raise SettingsError(f"{spec.id} must be at least {minimum}")
        if maximum is not None and parsed > maximum:
            raise SettingsError(f"{spec.id} must be at most {maximum}")
        return parsed
    except SettingsError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise SettingsError(f"{spec.id} has an invalid {spec.value_type} value") from exc


def validate_values(
    values: Mapping[str, Any], *, project_root: str | Path | None = None,
    require_catalog: bool = False,
) -> dict[str, Any]:
    """Validate an allowlisted change/effective set, including cross-field rules."""
    _check_unknown(values)
    clean: dict[str, Any] = {}
    for setting_id, value in values.items():
        clean[setting_id] = coerce_value(SETTINGS_BY_ID[setting_id], value, project_root=project_root)

    if "models.verifier.base_url" in clean and "models.verifier.api_key" in clean:
        verifier_url = bool(clean["models.verifier.base_url"])
        verifier_key_present = bool(clean["models.verifier.api_key"])
        if verifier_url != verifier_key_present:
            raise SettingsError("verifier base URL and verifier credential must be configured together")

    if "vendors.alpaca_api_key" in clean and "vendors.alpaca_api_secret" in clean:
        alpaca_key = bool(clean["vendors.alpaca_api_key"])
        alpaca_secret = bool(clean["vendors.alpaca_api_secret"])
        if alpaca_key != alpaca_secret:
            raise SettingsError("Alpaca key and secret must be configured together")

    if "runtime.worker_default_cap" in clean and "runtime.worker_hard_cap" in clean:
        if clean["runtime.worker_default_cap"] > clean["runtime.worker_hard_cap"]:
            raise SettingsError("default worker cap cannot exceed the automatic hard cap")

    if "data.catalog_dir" in clean:
        path = Path(clean["data.catalog_dir"]).expanduser()
        if not path.is_dir():
            raise SettingsError("configured catalog directory does not exist or is not a directory")
    return clean


def _parse_persisted(raw: Any, *, source: Path) -> tuple[dict[str, Any], str]:
    if not isinstance(raw, dict) or set(raw) != {"schema_version", "revision", "values"}:
        raise SettingsCorruptError(f"operator settings file has unknown persisted keys: {source.name}")
    if raw["schema_version"] != SCHEMA_VERSION:
        raise SettingsCorruptError(
            f"unsupported settings schema version {raw['schema_version']!r}; expected {SCHEMA_VERSION}"
        )
    if not isinstance(raw["values"], dict) or not isinstance(raw["revision"], str):
        raise SettingsCorruptError("operator settings file has invalid field types")
    _check_unknown(raw["values"], persisted=True)
    expected = _file_payload(raw["values"])["revision"]
    if raw["revision"] != expected:
        raise SettingsCorruptError("operator settings revision hash does not match its content")
    clean = validate_values(raw["values"])
    return clean, expected


def read_settings_file(path: str | Path) -> tuple[dict[str, Any], str | None]:
    candidate = Path(path)
    if not candidate.exists():
        return {}, None
    if candidate.is_symlink() or not candidate.is_file():
        raise SettingsPermissionError("operator settings path must be a regular non-symlink file")
    try:
        raw = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SettingsCorruptError(f"cannot read operator settings: {_safe_error(exc)}") from exc
    return _parse_persisted(raw, source=candidate)


def _mode_is_owner_only(path: Path) -> bool:
    return not bool(stat.S_IMODE(path.stat().st_mode) & 0o077)


def save_settings_file(
    path: str | Path,
    values: Mapping[str, Any],
    *,
    expected_revision: str | None = None,
) -> str:
    """Validate and atomically save non-secrets with one bounded backup."""
    target = Path(path)
    clean = validate_values(values, project_root=target.parent)
    _check_unknown(clean, persisted=True)
    if target.is_symlink():
        raise SettingsPermissionError("refusing to replace a symlink settings file")
    payload = _file_payload(clean)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    backup = target.with_name(target.name + ".bak")
    with storage.operation_lock(target):
        current_bytes: bytes | None = None
        current_revision: str | None = None
        if target.exists():
            if target.is_symlink():
                raise SettingsPermissionError("refusing to replace a symlink settings file")
            current_bytes = target.read_bytes()
            try:
                current_raw = json.loads(current_bytes.decode("utf-8"))
                _, current_revision = _parse_persisted(current_raw, source=target)
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise SettingsCorruptError(f"cannot replace corrupted operator settings: {_safe_error(exc)}") from exc
        if expected_revision != current_revision:
            raise SettingsConflictError("operator settings changed concurrently; reload before saving")
        if current_bytes is not None:
            storage.atomic_replace(backup, current_bytes)
            os.chmod(backup, 0o600)
        storage.atomic_replace(target, serialized)
        os.chmod(target, 0o600)
    return payload["revision"]


def rollback_settings_file(path: str | Path) -> str:
    """Atomically exchange the current settings file with its single backup."""
    target = Path(path)
    backup = target.with_name(target.name + ".bak")
    with storage.operation_lock(target):
        if not backup.exists():
            raise SettingsError("no settings backup is available")
        backup_values, _ = read_settings_file(backup)
        replacement = json.dumps(_file_payload(backup_values), indent=2, sort_keys=True) + "\n"
        current = target.read_bytes() if target.exists() else None
        storage.atomic_replace(target, replacement)
        os.chmod(target, 0o600)
        if current is not None:
            storage.atomic_replace(backup, current)
            os.chmod(backup, 0o600)
    _, revision = read_settings_file(target)
    return str(revision)


def _read_dotenv(path: Path) -> dict[str, str]:
    # Hermetic-test flag: the settings module has its own .env reader (independent of
    # config._load_dotenv), so both must honor PENROSE_SKIP_DOTENV or tests inherit the operator's
    # local .env as a "project_env" settings layer (see tests/conftest.py). Skip ONLY the real
    # project-root .env, so tests that exercise the reader with their own temp .env still work.
    if os.environ.get("PENROSE_SKIP_DOTENV"):
        try:
            if path.resolve() == project_env_path().resolve():
                return {}
        except OSError:
            pass
    if not path.exists() or path.is_symlink() or not path.is_file():
        return {}
    result: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        if key:
            result[key] = value.strip().strip('"').strip("'")
    return result


def _dotenv_update(path: Path, changes: Mapping[str, str | None]) -> None:
    """Update only allowlisted secret variables, preserving unrelated .env lines."""
    for name, value in changes.items():
        if name not in {item.env_var for item in SETTINGS if item.secret}:
            raise SettingsError("refusing to write an unmanaged environment variable")
        if value is not None and (
            not value or value != value.strip() or value[:1] in {"'", '"'}
            or value[-1:] in {"'", '"'} or len(value) > MAX_SECRET_CHARS
            or any(c in value for c in "\r\n\x00")
        ):
            raise SettingsError("secret replacement contains forbidden or oversized input")
    backup = path.with_name(path.name + ".penrose-settings.bak")
    with storage.operation_lock(path):
        if path.exists() and (path.is_symlink() or not path.is_file()):
            raise SettingsPermissionError("project .env must be a regular non-symlink file")
        original = path.read_text(encoding="utf-8") if path.exists() else ""
        remaining = []
        changed_names = set(changes)
        for line in original.splitlines():
            key = line.partition("=")[0].strip() if "=" in line else ""
            if key not in changed_names:
                remaining.append(line)
        for name in sorted(changes):
            value = changes[name]
            if value is not None:
                remaining.append(f"{name}={value}")
        rendered = "\n".join(remaining).rstrip("\n")
        if rendered:
            rendered += "\n"
        if path.exists():
            storage.atomic_replace(backup, original)
            os.chmod(backup, 0o600)
        storage.atomic_replace(path, rendered)
        os.chmod(path, 0o600)


def _keyring_backend() -> Any | None:
    """Return a usable optional keyring module, or None without adding a dependency."""
    try:
        module = importlib.import_module("keyring")
        backend = module.get_keyring()
        if float(getattr(backend, "priority", 0) or 0) <= 0:
            return None
        return module
    except Exception:  # noqa: BLE001 - optional external keyring discovery must degrade safely
        return None


def _keyring_service(project_root: str | Path | None) -> str:
    root = str(Path(project_root or _default_project_root()).resolve())
    opaque = hashlib.sha256(root.encode("utf-8")).hexdigest()[:20]
    return f"{KEYRING_SERVICE_PREFIX}.{opaque}"


def _keyring_get(setting_id: str, project_root: str | Path | None) -> str | None:
    module = _keyring_backend()
    if module is None:
        return None
    try:
        value = module.get_password(_keyring_service(project_root), setting_id)
        return str(value) if value else None
    except Exception:  # noqa: BLE001 - an unavailable desktop store falls back to .env
        return None


def _secret_internal(setting_id: str, project_root: str | Path | None, environ: Mapping[str, str]) -> tuple[str | None, str]:
    spec = SETTINGS_BY_ID[setting_id]
    assert spec.secret and spec.env_var
    direct = environ.get(spec.env_var)
    if direct:
        return direct, "environment"
    keyring_value = _keyring_get(setting_id, project_root)
    if keyring_value:
        return keyring_value, "keyring"
    if setting_id == "research.publisher_private_key":
        # Research signing identity is accepted only from the process environment
        # or OS secret store; it must never fall back to a project file.
        return None, "missing"
    fallback = _read_dotenv(project_env_path(project_root)).get(spec.env_var)
    if fallback:
        return fallback, "project_env"
    return None, "missing"


def secret_status(
    setting_id: str,
    *,
    project_root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if setting_id not in SETTINGS_BY_ID or not SETTINGS_BY_ID[setting_id].secret:
        raise SettingsError("secret status requires a known write-only secret setting")
    value, source = _secret_internal(setting_id, project_root, os.environ if environ is None else environ)
    return {
        "configured": bool(value),
        "missing": not bool(value),
        "source": source,
        "validation": "not_checked" if value else "missing",
    }


def set_secret(
    setting_id: str,
    value: str,
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    spec = SETTINGS_BY_ID.get(setting_id)
    if spec is None or not spec.secret or not spec.env_var:
        raise SettingsError("unknown write-only secret setting")
    clean = coerce_value(spec, value)
    module = _keyring_backend()
    if module is not None:
        try:
            module.set_password(_keyring_service(project_root), setting_id, clean)
            return {"configured": True, "missing": False, "source": "keyring", "validation": "not_checked"}
        except Exception:  # noqa: BLE001 - safe fallback is an owner-only project .env
            pass
    if setting_id == "research.publisher_private_key":
        raise SettingsError(
            "publisher signing key requires an OS secret store or PENROSE_PUBLISHER_PRIVATE_KEY environment value"
        )
    _dotenv_update(project_env_path(project_root), {spec.env_var: clean})
    return {
        "configured": True, "missing": False, "source": "project_env",
        "validation": "not_checked",
        "warning": "OS keyring unavailable; credential stored in owner-only project .env",
    }


def remove_secret(
    setting_id: str,
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    spec = SETTINGS_BY_ID.get(setting_id)
    if spec is None or not spec.secret or not spec.env_var:
        raise SettingsError("unknown write-only secret setting")
    module = _keyring_backend()
    if module is not None:
        try:
            module.delete_password(_keyring_service(project_root), setting_id)
        except Exception:  # noqa: BLE001 - missing/unavailable keyring entries are idempotent
            pass
    if setting_id != "research.publisher_private_key":
        _dotenv_update(project_env_path(project_root), {spec.env_var: None})
    return {"configured": False, "missing": True, "source": "missing", "validation": "missing"}


def _materialize_default(spec: SettingSpec, project_root: str | Path) -> Any:
    if spec.id == "data.catalog_dir":
        return str(Path(project_root).resolve() / "data")
    return spec.default


def effective_configuration(
    *,
    project_root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    explicit: Mapping[str, Any] | None = None,
    user_path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve precedence and return the permanently redacted public read model."""
    root = Path(project_root or _default_project_root()).resolve()
    env = os.environ if environ is None else environ
    overrides = dict(explicit or {})
    _check_unknown(overrides)
    user_values, _ = read_settings_file(user_path or user_settings_path(env))
    project_values, _ = read_settings_file(project_settings_path(root))
    dotenv = _read_dotenv(project_env_path(root))
    result: dict[str, dict[str, Any]] = {}
    resolved_nonsecret: dict[str, Any] = {}
    for spec in SETTINGS:
        if spec.secret:
            result[spec.id] = {"value": secret_status(spec.id, project_root=root, environ=env), "source": "status"}
            continue
        if spec.editability == "read_only":
            continue
        source = "default"
        value = _materialize_default(spec, root)
        if spec.default_from and spec.default_from in resolved_nonsecret:
            value = resolved_nonsecret[spec.default_from]
        if spec.id in user_values:
            value, source = user_values[spec.id], "user"
        if spec.env_var and spec.env_var in dotenv and dotenv[spec.env_var] != "":
            value, source = dotenv[spec.env_var], "project_env"
        if spec.id in project_values:
            value, source = project_values[spec.id], "project"
        if spec.env_var and env.get(spec.env_var) not in {None, ""}:
            value, source = env[spec.env_var], "environment"
        if spec.id in overrides:
            value, source = overrides[spec.id], "explicit"
        value = coerce_value(spec, value, project_root=root)
        resolved_nonsecret[spec.id] = value
        shown = value
        if spec.value_type == "url":
            shown = _provider_identity(value)
        elif spec.diagnostic_visibility == "hidden":
            shown = {"configured": source != "default", "available": Path(str(value)).is_dir()}
        elif spec.diagnostic_visibility == "status_only":
            shown = {"configured": bool(value)}
        elif isinstance(value, str):
            shown = redact_operator_detail(value)
        result[spec.id] = {"value": shown, "source": source}

    vendor_status = {}
    for vendor, ids in {
        "fred": ("vendors.fred_api_key",),
        "alphavantage": ("vendors.alphavantage_api_key",),
        "polygon": ("vendors.polygon_api_key",),
        "tiingo": ("vendors.tiingo_api_key",),
        "alpaca": ("vendors.alpaca_api_key", "vendors.alpaca_api_secret"),
    }.items():
        vendor_status[vendor] = all(result[item]["value"]["configured"] for item in ids)
    result["vendors.credential_status"] = {"value": vendor_status, "source": "derived"}
    return result


def _provider_identity(value: Any) -> dict[str, Any]:
    try:
        parsed = urlsplit(str(value))
        host = parsed.hostname or "invalid"
        port = f":{parsed.port}" if parsed.port else ""
        return {"scheme": parsed.scheme if parsed.scheme in {"http", "https"} else "invalid",
                "host": f"{host}{port}"}
    except (TypeError, ValueError):
        return {"scheme": "invalid", "host": "invalid"}


def redacted_fingerprint_payload(
    *,
    project_root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    explicit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build safe deterministic fingerprint input; secret bytes are never hashed."""
    effective = effective_configuration(project_root=project_root, environ=environ, explicit=explicit)
    safe: dict[str, Any] = {}
    for spec in SETTINGS:
        if not spec.fingerprinted and not spec.secret:
            continue
        row = effective[spec.id]
        if spec.secret:
            safe[spec.id] = {"credential_configured": bool(row["value"]["configured"])}
        elif spec.value_type == "url":
            # The public read model may show a safe URL, but the fingerprint only
            # needs provider identity and must never absorb userinfo/query secrets.
            raw = _effective_raw_value(spec.id, project_root=project_root, environ=environ, explicit=explicit)
            safe[spec.id] = _provider_identity(raw)
        elif spec.id == "data.catalog_dir":
            safe[spec.id] = row["value"]
        else:
            safe[spec.id] = row["value"]
    return {"schema_version": SCHEMA_VERSION, "schema_hash": schema_hash(), "effective": dict(sorted(safe.items()))}


def _effective_raw_value(
    setting_id: str, *, project_root: str | Path | None,
    environ: Mapping[str, str] | None, explicit: Mapping[str, Any] | None,
) -> Any:
    """Internal non-secret resolver used only to sanitize provider identity."""
    spec = SETTINGS_BY_ID[setting_id]
    if spec.secret:
        raise SettingsError("raw secret reads are forbidden")
    root = Path(project_root or _default_project_root()).resolve()
    env = os.environ if environ is None else environ
    user, _ = read_settings_file(user_settings_path(env))
    project, _ = read_settings_file(project_settings_path(root))
    dotenv = _read_dotenv(project_env_path(root))
    value = _materialize_default(spec, root)
    if spec.default_from:
        value = _effective_raw_value(spec.default_from, project_root=root, environ=env, explicit=explicit)
    if spec.id in user:
        value = user[spec.id]
    if spec.env_var and dotenv.get(spec.env_var):
        value = dotenv[spec.env_var]
    if spec.id in project:
        value = project[spec.id]
    if spec.env_var and env.get(spec.env_var):
        value = env[spec.env_var]
    if explicit and spec.id in explicit:
        value = explicit[spec.id]
    return value


def effective_config_fingerprint(**kwargs: Any) -> str:
    return _digest(redacted_fingerprint_payload(**kwargs))


def activate_operator_environment(
    *,
    project_root: str | Path | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    """Populate missing process env entries before the existing config import.

    Existing process values always win.  The returned mapping contains only
    variable names and source labels—never values.
    """
    root = Path(project_root or _default_project_root()).resolve()
    env = os.environ if environ is None else environ
    project, _ = read_settings_file(project_settings_path(root))
    user, _ = read_settings_file(user_settings_path(env))
    dotenv = _read_dotenv(project_env_path(root))
    activated: dict[str, str] = {}
    for spec in SETTINGS:
        if not spec.env_var or spec.env_var in env:
            continue
        if spec.secret:
            value, source = _secret_internal(spec.id, root, env)
            if value:
                env[spec.env_var] = value
                activated[spec.env_var] = source
            continue
        value: Any = None
        source = ""
        if spec.id in project:
            value, source = project[spec.id], "project"
        elif dotenv.get(spec.env_var):
            value, source = dotenv[spec.env_var], "project_env"
        elif spec.id in user:
            value, source = user[spec.id], "user"
        if value is None or (spec.id == "runtime.worker_count" and value == "default"):
            continue
        env[spec.env_var] = _env_render(value)
        activated[spec.env_var] = source
    return activated


def _env_render(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def runtime_config_value(setting_id: str) -> Any:
    """Read a schema field from the existing runtime resolver for consistency tests."""
    spec = SETTINGS_BY_ID[setting_id]
    if not spec.config_binding:
        raise SettingsError(f"{setting_id} has no config.py binding")
    from . import config  # intentionally lazy: activation must happen first

    value: Any = config
    for part in spec.config_binding.split("."):
        value = value[part] if isinstance(value, dict) else getattr(value, part)
    return value


def doctor(
    *, project_root: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run non-mutating readiness, permission, precedence, and contradiction checks."""
    root = Path(project_root or _default_project_root()).resolve()
    env = os.environ if environ is None else environ
    checks: list[dict[str, str]] = []
    errors = 0
    warnings = 0

    def add(name: str, status: str, detail: str) -> None:
        nonlocal errors, warnings
        if status == "error":
            errors += 1
        elif status == "warning":
            warnings += 1
        checks.append({"check": name, "status": status, "detail": detail})

    path = project_settings_path(root)
    try:
        _, revision = read_settings_file(path)
        add("schema", "ok", f"schema v{SCHEMA_VERSION}; revision {'present' if revision else 'not yet created'}")
    except SettingsError as exc:
        add("schema", "error", _safe_error(exc))
    for candidate, label in ((path, "project settings"), (project_env_path(root), "project .env")):
        if candidate.exists():
            if candidate.is_symlink() or not candidate.is_file():
                add("permissions", "error", f"{label} is not a regular file")
            elif not _mode_is_owner_only(candidate):
                add("permissions", "error", f"{label} must have owner-only permissions (0600)")
            else:
                add("permissions", "ok", f"{label} is owner-only")
    try:
        effective = effective_configuration(project_root=root, environ=env)
        add("precedence", "ok", "explicit > environment > project > project .env > user > default")
        primary = effective["models.primary.api_key"]["value"]
        add("primary provider", "ok" if primary["configured"] else "warning",
            "credential configured" if primary["configured"] else "credential missing; keyless paths remain available")
        catalog_raw = _effective_raw_value("data.catalog_dir", project_root=root, environ=env, explicit=None)
        catalog_ok = Path(str(catalog_raw)).expanduser().is_dir()
        add("catalog", "ok" if catalog_ok else "warning",
            "catalog directory ready" if catalog_ok else "catalog directory unavailable; catalog-only claims route honestly")
        verifier_url = _effective_raw_value("models.verifier.base_url", project_root=root, environ=env, explicit=None)
        verifier_key = effective["models.verifier.api_key"]["value"]["configured"]
        if bool(verifier_url) != verifier_key:
            add("verifier", "error", "verifier URL and credential must be configured together")
        else:
            add("verifier", "ok", "independent verifier configuration is consistent")
        if effective["features.shared_corpus_participation"]["value"] is not False:
            add("shared corpus", "error", "shared-corpus transport is unavailable and must remain off")
        else:
            add("shared corpus", "ok", "stub is off; no upload transport exists")
        restart = sorted({
            SETTINGS_BY_ID[item].restart_scope
            for item, row in effective.items()
            if item in SETTINGS_BY_ID and row.get("source") in {"project", "user", "project_env"}
            and SETTINGS_BY_ID[item].restart_scope != "none"
        })
    except SettingsError as exc:
        add("effective configuration", "error", _safe_error(exc))
        restart = []
    return {
        "status": "error" if errors else ("warning" if warnings else "ok"),
        "schema_version": SCHEMA_VERSION,
        "schema_hash": schema_hash(),
        "fingerprint": effective_config_fingerprint(project_root=root, environ=env) if not errors else "unavailable",
        "checks": checks,
        "restart_scopes": restart,
        "errors": errors,
        "warnings": warnings,
    }


__all__ = [
    "SCHEMA_VERSION", "PROJECT_FILE_NAME", "SettingSpec", "SETTINGS", "SETTINGS_BY_ID",
    "SettingsError", "SettingsCorruptError", "SettingsConflictError", "SettingsPermissionError",
    "project_settings_path", "user_settings_path", "project_env_path", "export_schema",
    "export_schema_json", "schema_hash", "coerce_value", "validate_values", "read_settings_file",
    "save_settings_file", "rollback_settings_file", "secret_status", "set_secret", "remove_secret",
    "effective_configuration", "redacted_fingerprint_payload", "effective_config_fingerprint",
    "activate_operator_environment", "runtime_config_value", "doctor",
]
