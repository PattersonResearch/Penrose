"""Fail-closed quarantine for inputs supplied to candidate generation.

Discovery kills and principles are legitimate generator inputs.  Blind-reserve
outcomes are not: letting them into the prompt would turn confirmation into a
training signal.  This module scans only the already-assembled input structures;
it does not read confirmation state or data.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .failures import EngineInvariantError


class GenerationQuarantineError(EngineInvariantError):
    """Reserve or confirmation-outcome material reached generation inputs."""

    default_operator_message = (
        "Generation refused because a reserve or confirmation outcome crossed "
        "the generation quarantine."
    )


_OUTCOME_FIELDS = frozenset({
    "confirmation_outcome",
    "confirmation_outcomes",
    "confirmation_epoch_result",
    "confirmation_epoch_results",
    "confirmation_result",
    "confirmation_results",
    "confirmation_status",
    "epoch_confirmation_result",
    "epoch_confirmation_results",
    "graduation_disposition",
    "graduation_status",
    "holdout_outcome",
    "holdout_outcomes",
    "holdout_result",
    "holdout_results",
    "holdout_statistics",
    "holdout_stats",
    "reserve_outcome",
    "reserve_outcomes",
    "reserve_result",
    "reserve_results",
    "reserve_statistics",
    "reserve_stats",
})
_OUTCOME_STAT_SUFFIXES = frozenset({
    "effect",
    "mean",
    "mean_return",
    "nbars",
    "nobs",
    "p_value",
    "psr",
    "returns",
    "sharpe",
    "statistic",
    "t_stat",
})
_RESERVE_STATUSES = frozenset({
    "confirmed",
    "failed_on_reserve",
    "refuted_on_reserve",
    "underpowered",
})
_OUTCOME_CONTAINER_FIELDS = frozenset({
    "confirmation",
    "confirmation_outcome",
    "confirmation_result",
    "graduation",
    "holdout",
    "reserve",
})
_STATUS_FIELDS = frozenset({
    "disposition",
    "outcome",
    "reason",
    "result",
    "status",
    "verdict",
})

_FORBIDDEN_FILENAMES = frozenset({
    "confirmation.json",
    "graduation.json",
    "review_queue",
    "review_queue.jsonl",
})
_FORBIDDEN_PATH_COMPONENTS = frozenset({
    ".holdout",
    "blind_reserve",
    "confirmation_attempts",
    "confirmation_reserve",
    "holdout",
    "reserve",
})
_PATH_FIELD_RE = re.compile(
    r"(?:^|_)(?:artifact|dir|directory|file|filename|path|source|uri)(?:$|_)"
)


def _field_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).casefold()).strip("_")


def _location(parent: str, key: object) -> str:
    name = str(key)
    if name.isidentifier():
        return f"{parent}.{name}"
    return f"{parent}[{name!r}]"


def _forbidden_path_marker(value: object, *, field: str | None) -> str | None:
    if isinstance(value, Path):
        text = str(value)
        path_like = True
    elif isinstance(value, str):
        text = value.strip()
        path_like = bool(
            field and _PATH_FIELD_RE.search(field)
        ) or (
            bool(text)
            and not any(char.isspace() for char in text)
            and ("/" in text or "\\" in text or text.casefold() in _FORBIDDEN_FILENAMES)
        )
    else:
        return None
    if not path_like:
        return None

    normalized = text.replace("\\", "/").rstrip("/").casefold()
    parts = [part for part in normalized.split("/") if part]
    if not parts:
        return None
    for part in parts:
        if part in _FORBIDDEN_FILENAMES:
            return part
        if part in _FORBIDDEN_PATH_COMPONENTS:
            return part
    return None


def _is_outcome_field(field: str) -> bool:
    if field in _OUTCOME_FIELDS:
        return True
    for prefix in ("holdout_", "reserve_"):
        if field.startswith(prefix) and field.removeprefix(prefix) in _OUTCOME_STAT_SUFFIXES:
            return True
    return False


def _has_outcome_ancestor(ancestors: tuple[str, ...]) -> bool:
    return any(field in _OUTCOME_CONTAINER_FIELDS for field in ancestors)


def _raise_field(location: str, field: str) -> None:
    raise GenerationQuarantineError(
        f"generation quarantine blocked {location}: forbidden "
        f"confirmation-outcome field '{field}'"
    )


def _scan_corpus(value: object, *, root: str) -> None:
    stack: list[tuple[object, str, tuple[str, ...], str | None]] = [
        (value, root, (), None)
    ]
    seen: set[int] = set()
    while stack:
        current, location, ancestors, parent_field = stack.pop()
        marker = _forbidden_path_marker(current, field=parent_field)
        if marker is not None:
            raise GenerationQuarantineError(
                f"generation quarantine blocked {location}: source points to "
                f"forbidden confirmation artifact '{marker}'"
            )

        if isinstance(current, Mapping):
            identity = id(current)
            if identity in seen:
                continue
            seen.add(identity)
            own_node_outcome = any(
                key in current for key in ("node_id", "principle_id", "claim_id")
            )
            for key, item in reversed(list(current.items())):
                field = _field_name(key)
                item_location = _location(location, key)
                if _is_outcome_field(field):
                    _raise_field(item_location, field)
                if (
                    field in {"failed_on_reserve", "refuted_on_reserve"}
                    or (
                        field == "confirmed"
                        and (own_node_outcome or _has_outcome_ancestor(ancestors))
                    )
                ):
                    _raise_field(item_location, field)
                if (
                    _has_outcome_ancestor(ancestors)
                    and field in (_OUTCOME_STAT_SUFFIXES | {"statistics", "stats"})
                ):
                    _raise_field(item_location, field)
                if _has_outcome_ancestor(ancestors) and field in _STATUS_FIELDS:
                    _raise_field(item_location, field)
                if (
                    field in _STATUS_FIELDS
                    and isinstance(item, str)
                    and item.casefold() in _RESERVE_STATUSES
                    and (own_node_outcome or _has_outcome_ancestor(ancestors))
                ):
                    _raise_field(item_location, field)
                stack.append((item, item_location, ancestors + (field,), field))
            continue

        if (
            isinstance(current, Sequence)
            and not isinstance(current, (str, bytes, bytearray))
        ):
            identity = id(current)
            if identity in seen:
                continue
            seen.add(identity)
            for index in range(len(current) - 1, -1, -1):
                stack.append((
                    current[index],
                    f"{location}[{index}]",
                    ancestors,
                    parent_field,
                ))


def _scan_paths(value: object, *, root: str) -> None:
    stack: list[tuple[object, str, str | None]] = [(value, root, None)]
    seen: set[int] = set()
    while stack:
        current, location, parent_field = stack.pop()
        marker = _forbidden_path_marker(current, field=parent_field)
        if marker is not None:
            raise GenerationQuarantineError(
                f"generation quarantine blocked {location}: source points to "
                f"forbidden confirmation artifact '{marker}'"
            )
        if isinstance(current, Mapping):
            identity = id(current)
            if identity in seen:
                continue
            seen.add(identity)
            for key, item in reversed(list(current.items())):
                field = _field_name(key)
                stack.append((item, _location(location, key), field))
        elif (
            isinstance(current, Sequence)
            and not isinstance(current, (str, bytes, bytearray))
        ):
            identity = id(current)
            if identity in seen:
                continue
            seen.add(identity)
            for index in range(len(current) - 1, -1, -1):
                stack.append((current[index], f"{location}[{index}]", parent_field))


def assert_generation_inputs_quarantined(
    *,
    corpus: object,
    capabilities: object,
) -> None:
    """Refuse generation if assembled inputs carry confirmation outcomes.

    Outcome fields are prohibited in the corpus and its embedded grounding.
    Both input structures are checked for source paths into protected artifacts.
    Ordinary discovery outcomes (notably KILL principles) and normal capability
    binding metadata remain valid inputs.
    """
    _scan_corpus(corpus, root="corpus")
    _scan_paths(capabilities, root="capabilities")


__all__ = [
    "GenerationQuarantineError",
    "assert_generation_inputs_quarantined",
]
