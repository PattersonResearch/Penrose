"""Generate immutable signed editions indexing reproducible-research attempts."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from . import commons, config
from .corpus_publish import DEFAULT_OUTPUT, DEFAULT_PUBLIC_KEY, PublishError, _decision_rows, _json_bytes
from .publisher_keys import PublisherKeyError, public_key_from_private


CATALOG_SCHEMA_VERSION = 1
_NON_ADJUDICATION_STATES = frozenset({"duplicate"})
_TERMINAL_MAP = {
    "kill": "kill",
    "cannot_replicate": "cannot_replicate",
    "needs_data": "needs_data",
    "survived": "survived",
    "watch": "survived",
    "research-supported": "survived",
    "underpowered": "underpowered",
}


def _bundle_index(root: Path) -> dict[tuple[str, str], str]:
    found: dict[tuple[str, str], str] = {}
    if not root.is_dir():
        return found
    for path in sorted(root.glob("*/bundle.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(value, dict) or not value.get("content_hash"):
            continue
        key = (str(value.get("decision_id") or ""), str(value.get("claim_id") or ""))
        found[key] = str(value["content_hash"])
    return found


def _data_domains(row: dict[str, Any]) -> list[str]:
    footprint = commons.data_footprint_from_row(row)
    return list(footprint.get("domains") or [])


def generate_catalog(
    *,
    decisions_path: str | Path | None = None,
    bundles_root: str | Path = DEFAULT_OUTPUT,
    output_dir: str | Path = "corpus_publish/catalog",
    private_key_pem: str | bytes | None = None,
    trusted_public_key_path: str | Path | None = DEFAULT_PUBLIC_KEY,
) -> dict[str, Any]:
    """Write a signed edition containing the full declared terminal denominator."""
    from . import evidence_cards

    key_material = private_key_pem or os.environ.get("PENROSE_PUBLISHER_PRIVATE_KEY", "")
    if not key_material:
        raise PublisherKeyError("publisher private key is missing from the secret seam")
    public_pem = public_key_from_private(key_material)
    if trusted_public_key_path is not None:
        public_path = Path(trusted_public_key_path)
        if not public_path.is_file() or public_path.read_text(encoding="ascii") != public_pem:
            raise PublishError("publisher private key does not match PUBLISHER_PUBKEY")

    bundles = _bundle_index(Path(bundles_root))
    attempts: list[dict[str, Any]] = []
    excluded_nonterminal = 0
    for attempt_index, row in enumerate(_decision_rows(Path(decisions_path or config.DECISIONS_LOG)), start=1):
        if evidence_cards.new_schema_nonadjudicable(row):
            continue
        verdict = str(row.get("verdict") or "")
        if verdict in _NON_ADJUDICATION_STATES:
            continue
        terminal_state = _TERMINAL_MAP.get(verdict)
        if terminal_state is None:
            excluded_nonterminal += 1
            continue
        decision_id = str(row.get("decision_id") or "")
        claim_id = str(row.get("claim_id") or "")
        content_hash = bundles.get((decision_id, claim_id), "")
        provenance = row.get("data_provenance") if isinstance(row.get("data_provenance"), dict) else {}
        attempts.append({
            "attempt_index": attempt_index,
            "decision_id": decision_id,
            "claim_id": claim_id,
            "terminal_state": terminal_state,
            "verdict": verdict,
            "taxonomy": {
                "claim_type": str(row.get("claim_type") or "unknown"),
                "strategy_family": str(row.get("strategy_family") or ""),
                "kill_reason": str(row.get("kill_reason") or ""),
            },
            "data_domain": _data_domains(row),
            "reproducibility_tier": (
                "self-contained-bundle" if content_hash else str(provenance.get("reproducibility_tier") or "unbundled")
            ),
            "bundle_content_hash": content_hash,
        })

    catalog = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "edition": 1,
        "record_type": "penrose.reproducible-research-catalog",
        "inclusion_rules": {
            "denominator": "every decision-ledger attempt with a recognized terminal state",
            "recognized_terminal_states": sorted(set(_TERMINAL_MAP.values())),
            "survived_mapping": sorted(key for key, value in _TERMINAL_MAP.items() if value == "survived"),
            "ordering": "decision-ledger append order",
            "bundle_rule": "content hash is present only when a matching self-contained bundle was found",
        },
        "attempt_count": len(attempts),
        "excluded_nonterminal_count": excluded_nonterminal,
        "attempts": attempts,
    }
    catalog_hash = commons.sha256_json(catalog)
    envelope = commons.sign_receipt(
        {"schema_version": CATALOG_SCHEMA_VERSION, "receipt_hash": catalog_hash}, key_material
    )
    if envelope.get("signature_alg") != "ed25519" or not envelope.get("signature"):
        raise PublisherKeyError(str(envelope.get("signature_note") or "Ed25519 signing failed"))
    edition = {"catalog": catalog, "catalog_hash": catalog_hash, "signature": envelope}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"CATALOG-v{CATALOG_SCHEMA_VERSION}-{catalog_hash}.json"
    payload = _json_bytes(edition)
    if path.exists() and path.read_bytes() != payload:
        raise PublishError("immutable catalog edition already exists with different bytes")
    path.write_bytes(payload)
    return {"catalog": str(path), "catalog_hash": catalog_hash, "attempt_count": len(attempts)}
