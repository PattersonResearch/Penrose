"""Single source of truth for Penrose runtime store classification."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath


PRESERVE = "PRESERVE"
ARCHIVE_AND_REBUILD = "ARCHIVE_AND_REBUILD"
OPERATOR_OWNED = "OPERATOR_OWNED"


@dataclass(frozen=True)
class StoreEntry:
    relative_path: str
    classification: str
    rationale: str

    @property
    def normalized_path(self) -> str:
        return _normalize(self.relative_path)

    @property
    def is_dir(self) -> bool:
        return self.relative_path.endswith("/")


_ENTRIES: tuple[StoreEntry, ...] = (
    StoreEntry("decisions.jsonl", PRESERVE, "Append-only scientific verdict ledger; never reset for replay."),
    StoreEntry("backtest_ledger.tsv", PRESERVE, "Backtest trial denominator ledger; preserves search history."),
    StoreEntry("backtest_ledger.tsv.lock", PRESERVE, "Ledger lock belongs with the protected trial ledger."),
    StoreEntry(".holdout/", PRESERVE, "Single-use holdout burn and lock state; never unburn automatically."),
    StoreEntry("runs.jsonl", PRESERVE, "Run record for scientific replay and audit history."),
    StoreEntry("processed_papers.json", PRESERVE, "Source-processing ledger that prevents accidental replay resets."),
    StoreEntry("archives/papers/", PRESERVE, "Immutable source-paper archive; operator/scientific record."),
    StoreEntry("archives/sources/", PRESERVE,
               "Immutable content-addressed original submissions + normalized claims; never archived or moved."),
    StoreEntry("archives/", PRESERVE, "Immutable source/spec and quarantine archives; never auto-reset."),
    StoreEntry("reset_archive/", PRESERVE, "Reset archives are recovery records; never archive or move recursively."),
    StoreEntry("run_archive/", PRESERVE, "Run snapshots are scientific audit records, not derived cache."),
    StoreEntry(".brain/", ARCHIVE_AND_REBUILD, "Legacy derived learning surface rebuilt from protected ledgers."),
    StoreEntry(".brainstore/", ARCHIVE_AND_REBUILD, "Native derived learning store rebuilt from protected ledgers."),
    StoreEntry("reports/", ARCHIVE_AND_REBUILD, "Generated reports and traces; safe to regenerate."),
    StoreEntry("reports/receipts/", PRESERVE,
               "Replay receipts are provenance records; preserve them in place and never move them during an epoch reset."),
    StoreEntry("reports/audit/", PRESERVE,
               "Audit logs are scientific audit records; preserve them in place and never move them during an epoch reset."),
    StoreEntry("reports/constraint_ledger.jsonl", PRESERVE,
               "Append-only non-evidential cost-feasibility history."),
    StoreEntry("dashboard/corpus.json", ARCHIVE_AND_REBUILD, "Generated dashboard corpus view."),
    StoreEntry("dashboard/connections_snapshots/", PRESERVE,
               "Append-only content-addressed advisory connection snapshots; never delete."),
    StoreEntry("archives/grounding_exposures/", PRESERVE,
               "Append-only content-addressed grounding exposure events; never delete."),
    StoreEntry("dashboard/connections.json", ARCHIVE_AND_REBUILD, "Generated dashboard connection view."),
    StoreEntry("dashboard/grounding_telemetry.json", ARCHIVE_AND_REBUILD,
               "Regenerable grounding exposure telemetry projection."),
    StoreEntry("dashboard/calibration.json", ARCHIVE_AND_REBUILD, "Generated dashboard calibration view."),
    StoreEntry("dashboard/live.json", ARCHIVE_AND_REBUILD, "Generated dashboard live status view."),
    StoreEntry("dashboard/progress.json", ARCHIVE_AND_REBUILD, "Generated dashboard progress view."),
    StoreEntry("dashboard/source_titles.json", ARCHIVE_AND_REBUILD,
               "Regenerable presentation-only source title overlay."),
    StoreEntry("corpus_epoch.json", ARCHIVE_AND_REBUILD,
               "Small active learning-corpus epoch pointer; archived and rebuilt per epoch campaign."),
    StoreEntry("dream_runs.jsonl", ARCHIVE_AND_REBUILD, "Generated hypothesis-run trace."),
    StoreEntry("dream_runs.jsonl.lock", ARCHIVE_AND_REBUILD, "Lock for generated hypothesis-run trace."),
    StoreEntry("review_queue.jsonl", ARCHIVE_AND_REBUILD, "Regenerable action queue derived from run state."),
    StoreEntry("data_requests.jsonl", ARCHIVE_AND_REBUILD, "Regenerable data-blocker queue derived from run state."),
    StoreEntry("principles.jsonl", OPERATOR_OWNED, "Human-authored principles log; never auto-touched."),
    StoreEntry("inbox/", OPERATOR_OWNED, "Operator-supplied source inbox; never auto-touched."),
    StoreEntry("inbox_offdomain/", OPERATOR_OWNED, "Operator-supplied off-domain inbox; never auto-touched."),
    StoreEntry(".env", OPERATOR_OWNED, "Operator-owned credentials and local configuration."),
    StoreEntry(".env.penrose-settings.bak", OPERATOR_OWNED,
               "Bounded rollback copy of operator-owned credential configuration."),
    StoreEntry(".penrose-settings.json", OPERATOR_OWNED,
               "Typed non-secret operator configuration; never a scientific ledger."),
    StoreEntry(".penrose-settings.json.bak", OPERATOR_OWNED,
               "Bounded rollback copy of typed non-secret operator configuration."),
)


IGNORE_NAMES = frozenset({
    ".DS_Store",
    ".git",
    ".gitattributes",
    ".gitignore",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    ".llm_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".sandbox_work",
    "AGENTS.md",
    "ARCHITECTURE.md",
    "CHANGELOG.md",
    "CLAUDE.md",
    "CONTRIBUTING.md",
    "Dockerfile",
    "GUIDE.md",
    "HYPOTHESIS_CREATION.md",
    "LICENSE",
    "Makefile",
    "Makefile.public",
    "README.md",
    "ROADMAP.md",
    "pyproject.toml",
})

IGNORE_SUFFIXES = frozenset({
    ".md",
    ".pdf",
    ".py",
    ".pyc",
    ".toml",
    ".yaml",
    ".yml",
    ".parquet",
    ".png",
    ".jpg",
    ".jpeg",
    ".svg",
    ".html",
    ".css",
    ".js",
})


def all_entries() -> tuple[StoreEntry, ...]:
    return _ENTRIES


def classify(path: str | Path) -> str | None:
    """Return the manifest classification for a relative runtime path, if covered."""
    rel = _normalize(path)
    matches: list[StoreEntry] = []
    for entry in _ENTRIES:
        base = entry.normalized_path
        if rel == base or (entry.is_dir and rel.startswith(f"{base}/")):
            matches.append(entry)
    if not matches:
        return None
    matches.sort(key=lambda e: len(e.normalized_path), reverse=True)
    return matches[0].classification


def discover_unclassified(root: str | Path) -> list[str]:
    """List runtime-looking paths under root that the manifest does not classify."""
    base = Path(root)
    candidates: set[str] = set()

    if not base.exists():
        return []

    for child in base.iterdir():
        if _ignored(child):
            continue
        if child.is_file() and _is_root_state_file(child):
            candidates.add(child.name)
        elif child.is_dir() and child.name in _root_runtime_dirs():
            candidates.add(child.name)

    dashboard = base / "dashboard"
    if dashboard.is_dir():
        for child in dashboard.iterdir():
            if child.is_file() and child.suffix == ".json":
                candidates.add(f"dashboard/{child.name}")

    return sorted(rel for rel in candidates if classify(rel) is None)


def _root_runtime_dirs() -> set[str]:
    return {
        entry.normalized_path
        for entry in _ENTRIES
        if entry.is_dir and "/" not in entry.normalized_path
    }


def _is_root_state_file(path: Path) -> bool:
    if path.suffix in {".jsonl", ".tsv", ".json"}:
        return True
    return path.name in {"backtest_ledger.tsv.lock", "dream_runs.jsonl.lock", ".env"}


def _ignored(path: Path) -> bool:
    name = path.name
    if name in IGNORE_NAMES:
        return True
    if path.is_file() and path.suffix in IGNORE_SUFFIXES:
        return True
    return False


def _normalize(path: str | Path) -> str:
    raw = str(path).replace("\\", "/").strip()
    if raw.startswith("./"):
        raw = raw[2:]
    raw = raw.rstrip("/")
    if raw == ".":
        return ""
    return str(PurePosixPath(raw))
