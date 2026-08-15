"""Capability-shaped authority for the confirmation data boundary.

Normal adjudication receives only the development view.  Confirmation authority
is intentionally minted through the private factory below; it is not derived
from process environment, CLI arguments, or a boolean switch.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

from . import config
from .failures import EngineInvariantError


class ReservePolicyError(EngineInvariantError):
    """The declared reserve cannot safely define an authorized data view."""

    default_operator_message = (
        "The confirmation-reserve policy is malformed; data access is refused."
    )


class ReserveDataBoundaryError(EngineInvariantError):
    """A loader returned data outside its authorized confirmation view."""

    default_operator_message = (
        "The data-access boundary was violated; the bundle is refused."
    )


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    if isinstance(value, list):
        return [_thaw(item) for item in value]
    return value


def reserve_manifest_hash(reserve: object) -> str:
    """Stable fingerprint of exactly the frozen reserve policy in force."""
    payload = json.dumps(_thaw(reserve), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _policy_is_declared(reserve: object) -> bool:
    """Distinguish absent/default policy from an operator-declared bad policy."""
    raw = os.environ.get("PENROSE_CONFIRMATION_RESERVE")
    if raw is not None and raw.strip():
        return True
    return isinstance(reserve, Mapping) and reserve.get("reserve_id") not in (None, "unconfigured")


def _validated_epochs(reserve: object) -> tuple[dict, ...]:
    if not isinstance(reserve, Mapping):
        if _policy_is_declared(reserve):
            raise ReservePolicyError("declared confirmation reserve is not an object")
        return ()
    raw_epochs = reserve.get("epochs", [])
    if raw_epochs in (None, []):
        if _policy_is_declared(reserve):
            raise ReservePolicyError(
                "declared confirmation reserve has no structurally-valid epochs"
            )
        return ()
    if not isinstance(raw_epochs, list):
        raise ReservePolicyError("declared confirmation reserve epochs must be a list")
    # Keep runtime import-light: corpus imports services which depend on
    # RuntimeContext.  The established validator is loaded only when a view is
    # constructed, after runtime initialization is complete.
    from .corpus import _structurally_valid_reserve_epochs
    valid = _structurally_valid_reserve_epochs(dict(reserve))
    # The corpus validator deliberately returns [] on any malformed member.  At
    # this loader boundary dropping an invalid member would disclose its dates.
    if len(valid) != len(raw_epochs):
        raise ReservePolicyError("declared confirmation reserve has invalid or overlapping epochs")
    return tuple(valid)


_CONFIRMATION_MINT_TOKEN = object()
# This is intentionally process-private rather than an OS security boundary.
# It closes supported in-process ``dataclasses.replace`` retargeting; the
# OS-separated confirmation store remains the hard hostile-code boundary.
_INTERNAL_MINT_SECRET = b"penrose-confirmation-authority-v1"


def _confirmation_signature(mode: str, epoch_id: str | None,
                            window: tuple[str, str] | None,
                            manifest_hash: str) -> str:
    """Return the deterministic identity binding for one minted authority."""
    if (not isinstance(window, tuple) or len(window) != 2
            or not all(isinstance(value, str) for value in window)):
        return ""
    identity = f"{mode}|{epoch_id}|{window[0]}|{window[1]}|{manifest_hash}"
    return hmac.new(_INTERNAL_MINT_SECRET, identity.encode("utf-8"),
                    hashlib.sha256).hexdigest()


def _has_valid_confirmation_signature(authority: "DataAccessAuthority") -> bool:
    expected = _confirmation_signature(
        authority.mode, authority.epoch_id, authority.window,
        authority.manifest_hash,
    )
    return bool(expected and isinstance(authority._signature, str)
                and hmac.compare_digest(authority._signature, expected))


@dataclass(frozen=True)
class DataAccessAuthority:
    """Frozen authorized view attached to one runtime and data bundle."""

    mode: str = "development"
    reserve: Mapping[str, Any] = field(default_factory=lambda: {"reserve_id": "unconfigured", "epochs": []})
    manifest_hash: str = ""
    epochs: tuple[dict, ...] = ()
    epoch_id: str | None = None
    window: tuple[str, str] | None = None
    policy_error: str | None = None
    _mint_token: object | None = field(default=None, repr=False, compare=False)
    _signature: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.mode not in {"development", "confirmation"}:
            raise ValueError("data access mode must be development or confirmation")
        if self.mode == "confirmation":
            if self._mint_token is not _CONFIRMATION_MINT_TOKEN:
                raise ValueError("confirmation data access can only be minted internally")
            if not self.epoch_id or not self.window:
                raise ValueError("confirmation data access requires one exact epoch window")
            if not _has_valid_confirmation_signature(self):
                raise ValueError("confirmation data access signature is invalid")

    @classmethod
    def development(cls, reserve: object | None = None) -> "DataAccessAuthority":
        frozen = _thaw(config.CONFIRMATION_RESERVE if reserve is None else reserve)
        try:
            epochs = _validated_epochs(frozen)
        except ReservePolicyError as exc:
            # Context construction is not data access.  Retaining the refusal on
            # the authority lets non-loader validation report its established
            # graceful status, while every attempted development fetch fails
            # closed before serving one bar.
            return cls(reserve=frozen if isinstance(frozen, Mapping) else {},
                       manifest_hash=reserve_manifest_hash(frozen), epochs=(),
                       policy_error=exc.operator_message)
        return cls(reserve=frozen if isinstance(frozen, Mapping) else {},
                   manifest_hash=reserve_manifest_hash(frozen), epochs=epochs)

    def ensure_valid(self) -> None:
        if self.policy_error:
            raise ReservePolicyError(self.policy_error)


def _boundary_pools() -> list[Mapping[str, Any]]:
    """Reserve pools an authority may legitimately be bound to at the boundary.

    Always the main CONFIRMATION_RESERVE; plus FROZEN_PORTFOLIO_RESERVE when the
    partition is configured and distinct from the main pool (a frozen_portfolio
    confirmation mints its authority against that separate pool).  When the
    partition is the unconfigured sentinel this returns ``[main]`` only, so the
    boundary is byte-identical to its pre-partition behavior.
    """
    main = _thaw(config.CONFIRMATION_RESERVE)
    pools: list[Mapping[str, Any]] = [main]
    frozen = _thaw(getattr(config, "FROZEN_PORTFOLIO_RESERVE", None))
    if isinstance(frozen, Mapping) and frozen.get("epochs"):
        frozen_id = str(frozen.get("reserve_id") or "").casefold()
        main_id = str(main.get("reserve_id") or "").casefold() if isinstance(main, Mapping) else ""
        main_epochs = main.get("epochs") if isinstance(main, Mapping) else []
        frozen_epochs = frozen.get("epochs")
        overlapping_windows = (
            isinstance(main_epochs, list)
            and isinstance(frozen_epochs, list)
            and any(
                str(frozen_epoch["start"]) <= str(main_epoch["end"])
                and str(main_epoch["start"]) <= str(frozen_epoch["end"])
                for frozen_epoch in frozen_epochs
                if isinstance(frozen_epoch, Mapping)
                and all(key in frozen_epoch for key in ("start", "end"))
                for main_epoch in main_epochs
                if isinstance(main_epoch, Mapping)
                and all(key in main_epoch for key in ("start", "end"))
            )
        )
        if (frozen_id and frozen_id != main_id
                and frozen_id not in {"unconfigured-frozen-reserve", "invalid-frozen-reserve"}
                and not overlapping_windows):
            pools.append(frozen)
    return pools


def active_data_access(access: DataAccessAuthority | None = None) -> DataAccessAuthority:
    """Return the current, policy-validated data view.

    An authority is capability-shaped metadata, not a source of truth for the
    reserve dates.  Re-resolve the current frozen policy here so a manually
    constructed or ``dataclasses.replace``-modified authority cannot remove
    protected epochs.  A configured reserve also makes stale/forged manifest
    hashes a hard boundary failure.
    """
    candidate = access or DataAccessAuthority.development()
    if not isinstance(candidate, DataAccessAuthority):
        raise TypeError("data access must be a DataAccessAuthority")
    candidate.ensure_valid()

    # Select the pool whose current manifest the candidate is bound to.  A
    # frozen_portfolio confirmation is minted against FROZEN_PORTFOLIO_RESERVE,
    # so validating only against the main pool would fail-close every partition
    # confirmation.  Matching against no pool is still a hard boundary failure.
    pools = (_boundary_pools() if candidate.mode == "confirmation"
             else [_thaw(config.CONFIRMATION_RESERVE)])
    frozen = next((pool for pool in pools
                   if candidate.manifest_hash == reserve_manifest_hash(pool)), None)
    if frozen is None:
        raise ReserveDataBoundaryError(
            "data access authority does not match the current confirmation reserve"
        )
    epochs = _validated_epochs(frozen)
    manifest_hash = reserve_manifest_hash(frozen)
    if candidate.mode == "confirmation":
        # ``__post_init__`` protects normal construction; repeat the check at
        # the active boundary so a mutated frozen instance cannot reach a clip.
        if not _has_valid_confirmation_signature(candidate):
            raise ReserveDataBoundaryError("confirmation data access signature is invalid")
        epoch = next((item for item in epochs if item["epoch_id"] == candidate.epoch_id), None)
        if epoch is None or candidate.window != (epoch["start"], epoch["end"]):
            raise ReserveDataBoundaryError(
                "confirmation data access authority does not match a current reserve epoch"
            )
    # Never trust candidate.epochs: it is public dataclass state and can be
    # stripped with dataclasses.replace().  The revalidated policy is canonical.
    return DataAccessAuthority(
        mode=candidate.mode,
        reserve=frozen if isinstance(frozen, Mapping) else {},
        manifest_hash=manifest_hash,
        epochs=epochs,
        epoch_id=candidate.epoch_id,
        window=candidate.window,
        policy_error=candidate.policy_error,
        _mint_token=candidate._mint_token,
        _signature=candidate._signature,
    )


def authorized_datetime_mask(index: pd.DatetimeIndex,
                             access: DataAccessAuthority) -> np.ndarray:
    """Return the sole date-view mask used by every reserve-protected contract."""
    if not isinstance(index, pd.DatetimeIndex):
        raise ReserveDataBoundaryError("reserve-protected data must have a DatetimeIndex")
    normalized = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    authority = active_data_access(access)
    if not authority.epochs:
        return np.ones(len(normalized), dtype=bool)
    if authority.mode == "confirmation":
        start, end = (pd.Timestamp(value, tz="UTC") for value in authority.window)
        return np.asarray((normalized >= start) & (normalized <= end))
    allowed = np.ones(len(normalized), dtype=bool)
    for epoch in authority.epochs:
        start, end = (pd.Timestamp(epoch[key], tz="UTC") for key in ("start", "end"))
        allowed &= ~np.asarray((normalized >= start) & (normalized <= end))
    return allowed


def reseal_authorized_datetimes(index: pd.DatetimeIndex,
                                access: DataAccessAuthority, *, label: str) -> None:
    """Fail closed if a contract still contains a row outside its authorized view."""
    if not np.all(authorized_datetime_mask(index, access)):
        raise ReserveDataBoundaryError(
            f"{label} contains rows outside the {active_data_access(access).mode} data view"
        )


def _mint_confirmation_access(reserve: object, epoch_id: str) -> DataAccessAuthority:
    """Internal-only constructor reserved for the future confirmation runner."""
    frozen = _thaw(reserve)
    epochs = _validated_epochs(frozen)
    epoch = next((item for item in epochs if item["epoch_id"] == epoch_id), None)
    if epoch is None:
        raise ReservePolicyError("confirmation epoch is absent from the frozen reserve")
    manifest_hash = reserve_manifest_hash(frozen)
    window = (epoch["start"], epoch["end"])
    return DataAccessAuthority(
        mode="confirmation", reserve=frozen, manifest_hash=manifest_hash,
        epochs=epochs, epoch_id=epoch_id, window=window,
        _mint_token=_CONFIRMATION_MINT_TOKEN,
        _signature=_confirmation_signature("confirmation", epoch_id, window, manifest_hash),
    )


__all__ = [
    "DataAccessAuthority", "ReservePolicyError", "ReserveDataBoundaryError",
    "active_data_access", "authorized_datetime_mask", "reseal_authorized_datetimes",
    "reserve_manifest_hash",
]
