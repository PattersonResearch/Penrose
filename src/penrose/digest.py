"""Compose and package curated, reproducible-research adjudication digests.

``compose_digest`` is a read-only projection over the decision ledger, signed
bundles, and signed catalog.  ``write_digest`` is the explicit local-only file
boundary used by the CLI; it never uploads or changes a scientific ledger.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

from . import commons, config
from .corpus_catalog import _bundle_index, generate_catalog
from .corpus_publish import (
    DEFAULT_OUTPUT,
    DEFAULT_PUBLIC_KEY,
    PublishError,
    _json_bytes,
    find_decision,
    publish_bundle,
)
from .failures import redact_operator_detail
from .publisher_keys import PublisherKeyError, public_key_from_private


DIGEST_SCHEMA_VERSION = 1
DEFAULT_CATALOG_DIR = DEFAULT_OUTPUT / "catalog"
_DEFAULT_TITLE = "Penrose Adjudication Digest"
_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [^-\n]*PRIVATE KEY-----.*?(?:-----END [^-\n]*PRIVATE KEY-----|$)",
    re.IGNORECASE | re.DOTALL,
)


class DigestError(ValueError):
    """A digest could not be composed without weakening its research framing."""


def _safe_text(value: Any, *, fallback: str, limit: int = 512) -> str:
    raw = _PRIVATE_KEY_BLOCK.sub("<redacted>", str(value or ""))
    rendered = redact_operator_detail(raw)
    if rendered == "No additional detail provided.":
        rendered = fallback
    rendered = " ".join(rendered.split())
    if len(rendered) > limit:
        rendered = rendered[: max(0, limit - 3)].rstrip() + "..."
    return rendered


def _normalize_ids(ids: Iterable[str] | str) -> list[str]:
    values = ids.split(",") if isinstance(ids, str) else list(ids)
    selected = [str(value or "").strip() for value in values]
    if not selected or any(not value for value in selected):
        raise DigestError("at least one non-empty adjudication id is required")
    if len(set(selected)) != len(selected):
        raise DigestError("adjudication ids must be unique")
    return selected


def _bundle_for_row(row: dict[str, Any], bundles_root: Path) -> tuple[str, Path]:
    bundles = _bundle_index(bundles_root)
    key = (str(row.get("decision_id") or ""), str(row.get("claim_id") or ""))
    content_hash = bundles.get(key, "")
    bundle = bundles_root / content_hash
    index_path = bundle / "bundle.json"
    if not content_hash or not index_path.is_file():
        identifier = key[0] or key[1]
        raise DigestError(f"signed bundle not found for adjudication {identifier}")
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DigestError(f"signed bundle index is unreadable for adjudication {key[0] or key[1]}") from exc
    descriptor = dict(index) if isinstance(index, dict) else {}
    recorded_hash = str(descriptor.pop("content_hash", ""))
    if recorded_hash != content_hash or commons.sha256_json(descriptor) != content_hash:
        raise DigestError(f"signed bundle content hash is invalid for adjudication {key[0] or key[1]}")
    if (str(index.get("decision_id") or ""), str(index.get("claim_id") or "")) != key:
        raise DigestError(f"signed bundle identity does not match adjudication {key[0] or key[1]}")
    files = index.get("files") if isinstance(index.get("files"), dict) else {}
    for relative, expected_hash in files.items():
        relative_path = Path(str(relative))
        path = bundle / relative_path
        if (relative_path.is_absolute() or ".." in relative_path.parts or path.is_symlink()
                or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != str(expected_hash)):
            raise DigestError(f"signed bundle file hash is invalid for adjudication {key[0] or key[1]}")
    try:
        receipt = json.loads((bundle / "receipt.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DigestError(f"signed bundle receipt is unreadable for adjudication {key[0] or key[1]}") from exc
    if commons._verify_signature(receipt) != (True, "signature_ok"):
        raise DigestError(f"signed bundle receipt is invalid for adjudication {key[0] or key[1]}")
    return content_hash, bundle


def _catalog_candidates(catalog_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    candidates: list[tuple[Path, dict[str, Any]]] = []
    if not catalog_dir.is_dir():
        return candidates
    for path in sorted(catalog_dir.glob("CATALOG-v*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and isinstance(value.get("catalog"), dict):
            candidates.append((path, value))
    return candidates


def _matching_catalog(
    entries: list[dict[str, Any]], catalog_dir: Path
) -> tuple[Path, str, int]:
    matches: list[tuple[int, str, Path, str]] = []
    expected = {
        (entry["decision_id"], entry["claim_id"]): entry["bundle_content_hash"]
        for entry in entries
    }
    for path, edition in _catalog_candidates(catalog_dir):
        catalog = edition["catalog"]
        attempts = catalog.get("attempts") if isinstance(catalog.get("attempts"), list) else []
        indexed = {
            (str(item.get("decision_id") or ""), str(item.get("claim_id") or "")):
                str(item.get("bundle_content_hash") or "")
            for item in attempts if isinstance(item, dict)
        }
        if any(indexed.get(key) != content_hash for key, content_hash in expected.items()):
            continue
        catalog_hash = str(edition.get("catalog_hash") or "")
        if not catalog_hash or commons.sha256_json(catalog) != catalog_hash:
            continue
        signature = edition.get("signature") if isinstance(edition.get("signature"), dict) else {}
        if (str(signature.get("receipt_hash") or "") != catalog_hash
                or commons._verify_signature(signature) != (True, "signature_ok")):
            continue
        count = int(catalog.get("attempt_count") or 0)
        matches.append((count, path.name, path, catalog_hash))
    if not matches:
        raise DigestError("no signed catalog edition contains every selected adjudication bundle")
    _, _, path, catalog_hash = sorted(matches, key=lambda item: (-item[0], item[1]))[0]
    edition = json.loads(path.read_text(encoding="utf-8"))
    return path, catalog_hash, int(edition["catalog"].get("attempt_count") or 0)


def _compose_digest(
    ids: Iterable[str] | str,
    *,
    title: str | None,
    audience: str | None,
    decisions_path: str | Path,
    bundles_root: str | Path,
    catalog_dir: str | Path,
) -> tuple[str, dict[str, Any]]:
    from . import evidence_cards

    selected_ids = _normalize_ids(ids)
    root = Path(bundles_root)
    entries: list[dict[str, Any]] = []
    for identifier in selected_ids:
        try:
            row = find_decision(identifier, decisions_path)
        except PublishError as exc:
            raise DigestError(str(exc)) from exc
        if evidence_cards.new_schema_nonadjudicable(row):
            raise DigestError(f"{identifier} is non-adjudicable and cannot enter a digest")
        row_verdict = str(row.get("verdict") or "")
        if row_verdict == "duplicate":
            raise DigestError(
                f"{identifier} is duplicate provenance, not an adjudication"
            )
        content_hash, _ = _bundle_for_row(row, root)
        verdict = str(row.get("verdict") or "")
        summary = _safe_text(
            row.get("claim_statement") or row.get("statement") or row.get("rationale"),
            fallback="No adjudication summary was recorded.",
            limit=280,
        )
        key_gate = _safe_text(
            row.get("kill_reason") or row.get("gate_summary") or row.get("rationale") or verdict,
            fallback="No key gate was recorded.",
            limit=280,
        )
        entries.append({
            "selected_id": identifier,
            "decision_id": str(row.get("decision_id") or ""),
            "claim_id": str(row.get("claim_id") or ""),
            "verdict": verdict,
            "summary": summary,
            "key_gate_or_why": key_gate,
            "bundle_content_hash": content_hash,
            "bundle_path": f"bundles/{content_hash}",
        })

    catalog_path, catalog_hash, attempt_count = _matching_catalog(entries, Path(catalog_dir))
    catalog_ref = f"catalog/{catalog_path.name}"
    rendered_title = _safe_text(title, fallback=_DEFAULT_TITLE, limit=160)
    rendered_audience = _safe_text(audience, fallback="reader", limit=120)
    metadata = {
        "schema_version": DIGEST_SCHEMA_VERSION,
        "record_type": "penrose.adjudication-digest",
        "title": rendered_title,
        "audience": rendered_audience,
        "framing": "curated selection",
        "selected_ids": selected_ids,
        "catalog": {
            "path": catalog_ref,
            "content_hash": catalog_hash,
            "attempt_count": attempt_count,
            "role": "full adjudication denominator",
        },
        "adjudications": entries,
    }

    lines = [
        f"# {rendered_title}",
        "",
        f"**CURATED SELECTION composed for {rendered_audience}.**",
        "",
        "This digest is a chosen subset of adjudications. Read it alongside the "
        f"[full adjudication catalog (the denominator)]({catalog_ref}).",
        "",
    ]
    for entry in entries:
        heading = entry["claim_id"] or entry["decision_id"] or entry["selected_id"]
        lines.extend([
            f"## {heading}",
            "",
            entry["summary"],
            "",
            f"- Verdict: `{entry['verdict']}`",
            f"- Key gate / why: {entry['key_gate_or_why']}",
            "- Signed bundle content hash: "
            f"[`{entry['bundle_content_hash']}`]({entry['bundle_path']}/bundle.json)",
            "",
        ])
    return "\n".join(lines), metadata


def compose_digest(
    ids: Iterable[str] | str,
    *,
    title: str | None = None,
    audience: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return deterministic Markdown and metadata without writing or mutating state."""
    return _compose_digest(
        ids,
        title=title,
        audience=audience,
        decisions_path=config.DECISIONS_LOG,
        bundles_root=DEFAULT_OUTPUT,
        catalog_dir=DEFAULT_CATALOG_DIR,
    )


def _writeup_for(row: dict[str, Any], identifier: str, writeup_dir: Path | None) -> Path | None:
    if writeup_dir is None:
        return None
    names = [identifier, str(row.get("decision_id") or ""), str(row.get("claim_id") or "")]
    for name in dict.fromkeys(value for value in names if value):
        candidate = writeup_dir / f"{name}.md"
        if candidate.is_file():
            return candidate
    return None


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def write_digest(
    ids: Iterable[str] | str,
    *,
    out_dir: str | Path,
    title: str | None = None,
    audience: str | None = None,
    writeup_dir: str | Path | None = None,
    decisions_path: str | Path | None = None,
    bundles_root: str | Path = DEFAULT_OUTPUT,
    catalog_dir: str | Path | None = None,
    private_key_pem: str | bytes | None = None,
    trusted_public_key_path: str | Path | None = DEFAULT_PUBLIC_KEY,
    with_bundles: bool = False,
) -> dict[str, Any]:
    """Build one deterministic, signed, local digest directory.

    The default output is pointers-only.  ``with_bundles`` adds physical
    copies of the selected signed bundles without changing the digest or its
    signed manifest.
    """
    from . import evidence_cards

    selected_ids = _normalize_ids(ids)
    decisions = Path(decisions_path or config.DECISIONS_LOG)
    bundle_root = Path(bundles_root)
    catalog_root = Path(catalog_dir) if catalog_dir is not None else bundle_root / "catalog"
    writeups = Path(writeup_dir) if writeup_dir is not None else None
    if writeups is not None and not writeups.is_dir():
        raise DigestError("writeup directory was not found or is not a directory")
    rows: list[dict[str, Any]] = []
    for identifier in selected_ids:
        try:
            row = find_decision(identifier, decisions)
        except PublishError as exc:
            raise DigestError(str(exc)) from exc
        if evidence_cards.new_schema_nonadjudicable(row):
            raise DigestError(f"{identifier} is non-adjudicable and cannot enter a digest")
        row_verdict = str(row.get("verdict") or "")
        if row_verdict == "duplicate":
            raise DigestError(
                f"{identifier} is duplicate provenance, not an adjudication"
            )
        rows.append(row)

    selected_bundles: dict[tuple[str, str], tuple[str, Path]] = {}
    existing = _bundle_index(bundle_root)
    for identifier, row in zip(selected_ids, rows):
        key = (str(row.get("decision_id") or ""), str(row.get("claim_id") or ""))
        content_hash = existing.get(key, "")
        if content_hash:
            selected_bundles[key] = _bundle_for_row(row, bundle_root)
            continue
        published = publish_bundle(
            identifier,
            decisions_path=decisions,
            output_root=bundle_root,
            writeup_path=_writeup_for(row, identifier, writeups),
            private_key_pem=private_key_pem,
            trusted_public_key_path=trusted_public_key_path,
        )
        selected_bundles[key] = (str(published["content_hash"]), Path(published["bundle"]))

    catalog_result = generate_catalog(
        decisions_path=decisions,
        bundles_root=bundle_root,
        output_dir=catalog_root,
        private_key_pem=private_key_pem,
        trusted_public_key_path=trusted_public_key_path,
    )
    markdown, metadata = _compose_digest(
        selected_ids,
        title=title,
        audience=audience,
        decisions_path=decisions,
        bundles_root=bundle_root,
        catalog_dir=catalog_root,
    )

    key_material = private_key_pem or os.environ.get("PENROSE_PUBLISHER_PRIVATE_KEY", "")
    if not key_material:
        raise PublisherKeyError("publisher private key is missing from the secret seam")
    public_pem = public_key_from_private(key_material)
    if trusted_public_key_path is not None:
        public_path = Path(trusted_public_key_path)
        if not public_path.is_file() or public_path.read_text(encoding="ascii") != public_pem:
            raise DigestError("publisher private key does not match PUBLISHER_PUBKEY")

    markdown_bytes = markdown.encode("utf-8")
    edition = {
        "selected_ids": metadata["selected_ids"],
        "adjudications": [
            {
                "selected_id": entry["selected_id"],
                "decision_id": entry["decision_id"],
                "claim_id": entry["claim_id"],
                "verdict": entry["verdict"],
                "bundle_content_hash": entry["bundle_content_hash"],
            }
            for entry in metadata["adjudications"]
        ],
        "catalog": metadata["catalog"],
    }
    manifest = {
        "schema_version": DIGEST_SCHEMA_VERSION,
        "record_type": "penrose.signed-adjudication-digest-edition",
        "edition": edition,
        "digest": {"path": "digest.md", "sha256": hashlib.sha256(markdown_bytes).hexdigest()},
    }
    manifest_hash = commons.sha256_json(manifest)
    signature = commons.sign_receipt(
        {"schema_version": DIGEST_SCHEMA_VERSION, "receipt_hash": manifest_hash}, key_material
    )
    if signature.get("signature_alg") != "ed25519" or not signature.get("signature"):
        raise PublisherKeyError(str(signature.get("signature_note") or "Ed25519 signing failed"))
    signed_manifest = {"manifest": manifest, "manifest_hash": manifest_hash, "signature": signature}

    destination = Path(out_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".digest-", dir=destination.parent))
    try:
        (work / "digest.md").write_bytes(markdown_bytes)
        catalog_source = Path(catalog_result["catalog"])
        (work / "catalog").mkdir()
        shutil.copyfile(catalog_source, work / metadata["catalog"]["path"])
        if with_bundles:
            for entry in metadata["adjudications"]:
                key = (entry["decision_id"], entry["claim_id"])
                content_hash, source = selected_bundles[key]
                if content_hash != entry["bundle_content_hash"]:
                    raise DigestError("selected bundle changed while composing the digest")
                shutil.copytree(source, work / entry["bundle_path"])
        (work / "digest-manifest.json").write_bytes(_json_bytes(signed_manifest))
        if destination.exists():
            if not destination.is_dir() or _tree_bytes(destination) != _tree_bytes(work):
                raise DigestError("digest output directory already exists with different content")
            shutil.rmtree(work)
        else:
            work.replace(destination)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return {
        "digest": str(destination / "digest.md"),
        "manifest": str(destination / "digest-manifest.json"),
        "manifest_hash": manifest_hash,
        "catalog_hash": metadata["catalog"]["content_hash"],
        "selected_count": len(selected_ids),
    }
