from __future__ import annotations

import hashlib
import json

from penrose.brain_connect import Record, propose_principles
from penrose.connections_snapshot import current_diff, write_connections


def _record(index: int, *, statement: str = "fixture") -> Record:
    return Record(
        id=f"decision-{index}",
        claim_id=f"claim-{index}",
        domain="funding-carry",
        verdict="kill",
        kill_reason="in_sample_only",
        statement=statement,
        structural=True,
        power_sufficient=True,
        date="2020-01-01T00:00:00Z",
        source_id=f"source-{index}",
    )


def _connections(*principles: dict) -> dict:
    return {
        "failure_clusters": [],
        "cross_domain": [],
        "principles": list(principles),
        "contrastive": [],
        "similarity_links": [],
        "stats": {},
    }


def test_principle_hashes_are_order_and_clock_independent():
    records = [_record(index) for index in range(3)]

    first = propose_principles(records, current_year=2021, min_kills=3)[0]
    later_clock = propose_principles(
        list(reversed(records)),
        current_year=2035,
        min_kills=3,
    )[0]

    assert later_clock["confidence"] != first["confidence"]
    assert later_clock["principle_id"] == first["principle_id"]
    assert later_clock["principle_version_id"] == first["principle_version_id"]
    assert later_clock["evidence_root"] == first["evidence_root"]


def test_changed_evidence_creates_version_in_same_lineage_and_supersedes():
    original_records = [_record(index) for index in range(3)]
    original = propose_principles(original_records, min_kills=3)[0]
    changed_records = [_record(index) for index in range(2)] + [
        _record(2, statement="changed supporting decision statement bytes"),
    ]

    changed = propose_principles(
        changed_records,
        min_kills=3,
        prior_principles=[original],
    )[0]

    assert changed["principle_id"] == original["principle_id"]
    assert changed["principle_version_id"] != original["principle_version_id"]
    assert changed["evidence_root"] != original["evidence_root"]
    assert changed["statement"] == original["statement"]
    assert changed["supersedes"] == original["principle_version_id"]


def test_append_only_snapshots_and_derived_diff(tmp_path):
    current = tmp_path / "dashboard" / "connections.json"
    snapshots = tmp_path / "dashboard" / "connections_snapshots"
    records = [_record(index) for index in range(3)]
    old = _connections(
        {"principle_id": "principle-a", "confidence": 0.5},
        {"principle_id": "principle-b", "confidence": 0.4},
    )

    first = write_connections(
        old,
        records=records,
        connections_path=current,
        snapshots_dir=snapshots,
    )
    first_bytes = current.read_bytes()
    assert first["diff"] == {
        "appeared": ["principle-a", "principle-b"],
        "disappeared": [],
        "confidence_moved": [],
    }
    assert len(list(snapshots.glob("*.json"))) == 1
    assert first["snapshot_content_hash"] == hashlib.sha256(first_bytes).hexdigest()
    assert current.read_bytes() == first_bytes

    repeated = write_connections(
        old,
        records=list(reversed(records)),
        connections_path=current,
        snapshots_dir=snapshots,
    )
    assert repeated["created"] is False
    assert current.read_bytes() == first_bytes
    assert len(list(snapshots.glob("*.json"))) == 1

    new = _connections(
        {"principle_id": "principle-a", "confidence": 0.25},
        {"principle_id": "principle-c", "confidence": 0.6},
    )
    second = write_connections(
        new,
        records=records,
        connections_path=current,
        snapshots_dir=snapshots,
    )

    expected = {
        "appeared": ["principle-c"],
        "disappeared": ["principle-b"],
        "confidence_moved": [
            {"principle_id": "principle-a", "old": 0.5, "new": 0.25},
        ],
    }
    assert second["diff"] == expected
    assert len(list(snapshots.glob("*.json"))) == 2
    assert first_bytes == next(
        path.read_bytes()
        for path in snapshots.glob("*.json")
        if path.name == json.loads(current.read_text())["snapshot"]["previous_snapshot"]
    )
    assert current_diff(current, snapshots) == {"status": "ok", **expected}


def test_connections_diff_cli_is_read_only_and_first_snapshot_appears(
    tmp_path, monkeypatch, capsys,
):
    from penrose import cli, config

    snapshots = tmp_path / "dashboard" / "connections_snapshots"
    current = snapshots.parent / "connections.json"
    monkeypatch.setattr(config, "CONNECTIONS_SNAPSHOTS", snapshots)
    write_connections(
        _connections({"principle_id": "principle-only", "confidence": 0.5}),
        records=[],
        connections_path=current,
        snapshots_dir=snapshots,
    )
    before = {
        path: path.read_bytes()
        for path in [current, *snapshots.glob("*.json")]
    }

    assert cli.main(["connections-diff", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)

    assert result == {
        "status": "ok",
        "appeared": ["principle-only"],
        "disappeared": [],
        "confidence_moved": [],
    }
    assert {path: path.read_bytes() for path in before} == before
