"""W9 architectural budget for broad exception handlers under ``src/penrose``.

This is the enforcement for Mode 2 of the error-handling policy
(docs/adr/0002-error-handling-two-modes.md): annotated fail-soft ``except Exception`` handlers for
additive observability/cleanup are allowed, but bounded. Boundaries that affect a result use the typed
failures in ``penrose.failures`` (Mode 1) instead.

The allowlist is an inventory by boundary.  Counts are post-W9 ceilings, not
targets: reducing a count is always allowed, while adding a broad handler in any
module requires an explicit boundary review and baseline update.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path


EXPECTED_EXTERNAL = "expected external failure"
ARTIFACT_FAILURE = "artifact/persistence failure"
DELIBERATE_CLEANUP = "deliberate cleanup"
UNKNOWN_PROGRAMMER = "unknown programmer error"

RATIONALES = {
    EXPECTED_EXTERNAL: "Optional providers, catalogs, parsers, or read-only projections fail soft.",
    ARTIFACT_FAILURE: "Legacy/advisory persistence boundaries retain fail-soft compatibility.",
    DELIBERATE_CLEANUP: "Cleanup and resource-governor paths must not mask the primary result.",
    UNKNOWN_PROGRAMMER: "Outer engine/per-claim boundaries isolate defects as engine_error.",
}

# path -> (post-migration ceiling, boundary classification)
ALLOWLIST = {
    "audit.py": (2, ARTIFACT_FAILURE),
    "brainstore.py": (17, ARTIFACT_FAILURE),
    "capabilities.py": (3, EXPECTED_EXTERNAL),
    "cli.py": (1, UNKNOWN_PROGRAMMER),
    "commons.py": (10, ARTIFACT_FAILURE),
    "concepts.py": (2, ARTIFACT_FAILURE),
    # Boundary review 2026-07-29 (frozen portfolio reserve partition): +1
    # import-time environment JSON boundary. The optional reserve is inert on a
    # malformed declaration and falls back to an empty sentinel, preserving the
    # existing fail-soft configuration discipline without serving any data.
    "config.py": (2, EXPECTED_EXTERNAL),
    # Boundary review 2026-07-21 (reserve slices 3+4): +2 crash-safety seams around the
    # reserve-slot lifecycle (mint / restrict-bundle). Each catches any post-slot-claim failure,
    # durably charges the ledger slot as "error" (design §2: any failure after authority consumes
    # the slot -- no crash-laundering), and returns a graceful typed `refused` surfacing the
    # exception. Per-stage (not one outer catch) so operators get a precise failure message.
    # Boundary review 2026-07-26 (Slice A canonical pre-registration): +2 refusal-boundary
    # seams in _load_and_verify_pre_registration -- a malformed/unreadable pre_registration.json
    # or per-candidate verify failure must fail CLOSED to a graceful pre_registration_divergence
    # (holdout not consumed), never a traceback. Distinct scopes (file-load vs per-candidate loop).
    # Runs BEFORE any capability mint.
    # Boundary review 2026-07-28 (adaptive-holdout Slice 5): +1 observe-only boundary.
    # The daily-return Thresholdout shadow runs after the legacy evaluator has its reserve
    # return path; any mechanism/config/secret/ledger defect is converted to a separate
    # shadow_unavailable transcript and can never change or abort the one-shot verdict.
    "confirmation.py": (9, UNKNOWN_PROGRAMMER),
    # Boundary review 2026-07-27 (first-class confirmation loop Slice C): the driver has one
    # outer state-machine boundary so an unexpected synthesis/subprocess/graduation defect is
    # durably recorded against the active run and returned as a graceful terminal status. It
    # never substitutes a result, retries with changed parameters, or crosses the P9 human gate.
    "confirmation_loop.py": (1, UNKNOWN_PROGRAMMER),
    "corpus.py": (4, ARTIFACT_FAILURE),
    # Local bundle assembly removes a partially written staging directory and
    # re-raises; cleanup cannot conceal the primary publishing failure.
    "corpus_publish.py": (1, DELIBERATE_CLEANUP),
    # Shared bundles are hostile inputs. Each independent verification boundary
    # converts malformed content into a stable FAIL check instead of a traceback.
    "commons_verify.py": (4, UNKNOWN_PROGRAMMER),
    "corpus_epoch_meta.py": (1, ARTIFACT_FAILURE),
    "corpus_record.py": (2, ARTIFACT_FAILURE),
    "decisions_io.py": (2, ARTIFACT_FAILURE),
    # Local digest packaging removes only its staging directory and re-raises;
    # cleanup cannot conceal the primary composition or signing failure.
    "digest.py": (1, DELIBERATE_CLEANUP),
    "dream.py": (4, UNKNOWN_PROGRAMMER),
    "evidence_cards.py": (4, EXPECTED_EXTERNAL),
    "generation_archive.py": (1, DELIBERATE_CLEANUP),
    # Phase 3 generation grounding is an advisory, fail-soft boundary: latest-live reads,
    # deterministic discovery, and immutable snapshot publication must never block generation.
    # One outer handler preserves the existing view and emits a bounded warning.
    "generation_grounding.py": (1, ARTIFACT_FAILURE),
    "explanations.py": (1, EXPECTED_EXTERNAL),
    "learning.py": (3, EXPECTED_EXTERNAL),
    # Boundary review 2026-07-24 (learning-loop Phase 4 grounding telemetry): +3 handlers on an
    # advisory, non-gating observability seam. record_generation_exposures and the archive-backfill
    # loop must never block generation or hide sibling archives; write_exposure_events unlinks a
    # partial content-addressed event and re-raises so cleanup cannot conceal the write failure.
    # Telemetry is never read during retrieval, ranking, admission, or verdict.
    "learning_telemetry.py": (3, ARTIFACT_FAILURE),
    # Agent-facing digest composition preserves typed user errors, while its
    # outer boundary routes unexpected structural failures without leaking them.
    "mcp_server.py": (5, UNKNOWN_PROGRAMMER),
    "proposals.py": (4, ARTIFACT_FAILURE),
    "receipt.py": (9, ARTIFACT_FAILURE),
    "regime.py": (2, EXPECTED_EXTERNAL),
    # Published bundles are hostile input. The assessment boundary converts any
    # malformed or inconsistent declaration into one deterministic closed report.
    # The additional package-resource boundary fails closed when the shipped
    # publisher trust anchor cannot be located; assessment still continues.
    "repro_preflight.py": (2, UNKNOWN_PROGRAMMER),
    "report.py": (1, EXPECTED_EXTERNAL),
    "retrieval.py": (11, EXPECTED_EXTERNAL),
    # Repository script entrypoints convert unexpected failures into concise
    # user-facing errors while deliberately preserving SystemExit/KeyboardInterrupt.
    # The second, inner boundary guards str(exc) itself: a caught exception whose
    # __str__ throws must not escape as a fresh traceback (AF-1) — it falls back to
    # the class name so the "never a raw traceback" invariant always holds.
    "script_guard.py": (2, UNKNOWN_PROGRAMMER),
    "source_archive.py": (4, ARTIFACT_FAILURE),
    "settings.py": (4, EXPECTED_EXTERNAL),
    "storage.py": (14, DELIBERATE_CLEANUP),
    "synthesize.py": (4, UNKNOWN_PROGRAMMER),
    "views.py": (9, EXPECTED_EXTERNAL),
    "worker_control.py": (7, DELIBERATE_CLEANUP),
    "llm/__init__.py": (2, EXPECTED_EXTERNAL),
    "data/alias_validation.py": (6, EXPECTED_EXTERNAL),
    "data/auto_source.py": (10, EXPECTED_EXTERNAL),
    "data/client.py": (9, EXPECTED_EXTERNAL),
    "data/databento.py": (4, EXPECTED_EXTERNAL),
    "data/event_market.py": (2, EXPECTED_EXTERNAL),
    "data/sec_edgar.py": (10, EXPECTED_EXTERNAL),
    "data/venue.py": (6, EXPECTED_EXTERNAL),
    "data/vendors/__init__.py": (5, EXPECTED_EXTERNAL),
    "data/vendors/alpaca.py": (1, EXPECTED_EXTERNAL),
    "data/vendors/alphavantage.py": (1, EXPECTED_EXTERNAL),
    "data/vendors/fred.py": (1, EXPECTED_EXTERNAL),
    "data/vendors/kenfrench.py": (3, EXPECTED_EXTERNAL),
    "data/vendors/polygon.py": (1, EXPECTED_EXTERNAL),
    "data/vendors/pysystemtrade.py": (2, EXPECTED_EXTERNAL),
    "data/vendors/stooq.py": (1, EXPECTED_EXTERNAL),
    "data/vendors/tiingo.py": (1, EXPECTED_EXTERNAL),
    "data/vendors/tiingo_iex.py": (4, EXPECTED_EXTERNAL),
    # Boundary review 2026-07-28 (adaptive-holdout slice 1): one seam in _read_q_h wraps the
    # INJECTED reserve-statistic evaluator (an arbitrary external callable). Any failure of that
    # evaluator must fail CLOSED to a graceful typed AdaptiveHoldoutRefusal, never a traceback and
    # never a raw reserve read escaping. AdaptiveHoldoutRefusal is re-raised untouched above it.
    "pipeline/adaptive_holdout.py": (1, EXPECTED_EXTERNAL),
    "pipeline/charts.py": (2, EXPECTED_EXTERNAL),
    # Migration: Slice 6 needs two per-candidate failure boundaries that return explicit cannot_confirm records.
    "pipeline/confirmation_eval.py": (2, UNKNOWN_PROGRAMMER),
    # Boundary review 2026-07-28 (frozen_portfolio Slice 1): Gate 0 is a
    # per-claim semantic boundary over an operator-provided nested declaration.
    # Any unexpected shape/serialization defect must fail closed to needs_review
    # with a stable confirmation map; it must never bypass into reconstruction.
    "pipeline/binding_reviews.py": (13, UNKNOWN_PROGRAMMER),
    "pipeline/cross_sectional_alpha.py": (1, UNKNOWN_PROGRAMMER),
    "pipeline/decisions.py": (1, UNKNOWN_PROGRAMMER),
    "pipeline/fidelity.py": (8, UNKNOWN_PROGRAMMER),
    "pipeline/fidelity_memory.py": (6, EXPECTED_EXTERNAL),
    # Boundary review 2026-07-28 (frozen_portfolio Slice 1): this reviewed
    # executor consumes a declared external bundle and numerical pandas inputs.
    # Any hostile or degenerate boundary failure must fail closed to a concise
    # invalid-spec/data result, never escape as a raw traceback or substitute a
    # portfolio value.
    "pipeline/frozen_portfolio.py": (1, EXPECTED_EXTERNAL),
    "pipeline/human_review.py": (1, EXPECTED_EXTERNAL),
    # Boundary review 2026-07-26 (B-004 same-bar-fill timing probe): +6 crash-safety seams.
    # The probe reruns arbitrary LLM-generated modules on perturbed copies of the bundle to
    # test whether the exposure earning bar t's return depends on bar t's own return-ending
    # value (same-bar-fill timing leak). Every rerun/conversion/index step is an independent
    # hostile-input boundary that must degrade to a recorded "inconclusive" skip (never crash
    # the validation gate, never falsely reject) -- the same conservative discipline as the
    # B-003 look-ahead check. Per-step (not one outer catch) so the skip_reason is precise.
    "pipeline/impl_gen.py": (22, UNKNOWN_PROGRAMMER),
    # Boundary review 2026-07-28 (typed execution harness slice 1): +1 parser boundary.
    # parse_execution_report reads UNTRUSTED sandboxed-module output; the broad handler
    # fail-closes any hostile mapping (e.g. a broken __iter__) to a typed ExecutionTypingError,
    # never swallowing -- exactly the parser-fails-soft classification.
    # Boundary review 2026-07-28 (typed execution harness slice 2): +1 derivation boundary.
    # derive_engine_net receives untrusted carrier objects plus a provider-backed bundle; any
    # hostile accessor/arithmetic defect becomes a typed, audit-only derivation failure. It never
    # substitutes a net, changes the scored module series, or affects a verdict in this slice.
    # Boundary review 2026-07-28 (typed execution harness slice 7): +1 fill-ledger derivation
    # boundary. The outer derive_engine_net catch fail-closes any untrusted carrier/bundle defect
    # (the fill-ledger path parses more free-form DataFrame structure) to a typed derivation_failed
    # -> needs_review, never a scored net.
    "pipeline/execution_typing.py": (3, EXPECTED_EXTERNAL),
    "pipeline/p1_ingest.py": (4, EXPECTED_EXTERNAL),
    "pipeline/p7_backtest.py": (10, UNKNOWN_PROGRAMMER),
    "pipeline/p8_inputs.py": (1, UNKNOWN_PROGRAMMER),
    "pipeline/relationship_probe.py": (2, UNKNOWN_PROGRAMMER),
    "pipeline/relationship_signal.py": (2, UNKNOWN_PROGRAMMER),
    "pipeline/relevance.py": (2, EXPECTED_EXTERNAL),
    "pipeline/robustness.py": (6, UNKNOWN_PROGRAMMER),
    "pipeline/run.py": (34, UNKNOWN_PROGRAMMER),
    "pipeline/run_audit.py": (2, ARTIFACT_FAILURE),
    "pipeline/run_cohorts.py": (8, UNKNOWN_PROGRAMMER),
    "pipeline/run_data_requests.py": (7, EXPECTED_EXTERNAL),
    "pipeline/sandbox.py": (3, UNKNOWN_PROGRAMMER),
    "pipeline/spec_builders.py": (4, EXPECTED_EXTERNAL),
    "pipeline/spec_gen.py": (3, EXPECTED_EXTERNAL),
    "pipeline/series_resolution.py": (1, EXPECTED_EXTERNAL),
    "pipeline/stages.py": (3, UNKNOWN_PROGRAMMER),
    "pipeline/run_services/artifacts.py": (2, ARTIFACT_FAILURE),
    # Boundary review 2026-07-28 (OHLC fix-C slice 3): +1 P7 classifier boundary.
    # Catalog snapshot providers and the strict sibling classifier are injected/read-only
    # boundary code. Any defect must preserve the existing terminal needs_review outcome;
    # it may never crash or emit a partial reconstruction-retry control signal.
    # Boundary review 2026-07-28 (typed execution harness slice 4): +1 fail-closed
    # authority boundary. An opted-in claim may never fall back to its module net when
    # the pure typed derivation unexpectedly raises; it routes to needs_review before P7.
    # The same handler is audit-only fail-soft for legacy claims: it records derivation
    # unavailability while preserving module-net scoring instead of leaking a traceback.
    "pipeline/run_services/backtest.py": (6, UNKNOWN_PROGRAMMER),
    "pipeline/run_services/claim_extraction.py": (1, EXPECTED_EXTERNAL),
    "pipeline/run_services/claim_screening.py": (1, UNKNOWN_PROGRAMMER),
    # Boundary review 2026-07-28 (OHLC fix-C slice 5): +1 result-affecting fail-soft
    # boundary around the single feedback spec-generation + fresh-implementation call.
    # Both are injected/LLM-backed and may raise provider or implementer exceptions outside
    # Penrose's typed vocabulary; the boundary converts any such failure to the one typed
    # FAILED reconstruction result. It cannot write a decision or retry a second time.
    "pipeline/run_services/reconstruction.py": (4, UNKNOWN_PROGRAMMER),
    "pipeline/run_services/verdict.py": (2, UNKNOWN_PROGRAMMER),
}

# Honest post-W9 total. The counter now sees `except BaseException:` and tuple
# forms (e.g. `except (Exception, ...)`), which the original detector missed --
# storage.py's 13 cleanup-and-propagate BaseException handlers were invisible, so
# the prior 328 undercounted. The default policy is a ratchet: this can only fall,
# EXCEPT for a dated, justified boundary review that adds a genuinely new safety gate
# (recorded per-module in ALLOWLIST above). Any increase must be minimized first
# (consolidate redundant handlers) and documented here.
# 2026-07-26 (B-004 same-bar-fill timing probe): +9. A new causal-timing detector reruns
# arbitrary LLM-generated modules on perturbed bundle copies at multiple cut points; each
# rerun/conversion/index step is an independent hostile-input boundary that must degrade to
# a recorded "inconclusive" (never crash the validation gate, never falsely reject) -- the
# same discipline as B-003. Two trivially-redundant handlers were already removed; the
# remaining per-step catches preserve precise skip diagnostics.
# 2026-07-26 (Slice A canonical pre-registration): +2 for the two fail-closed refusal
# boundaries in confirmation.py's _load_and_verify_pre_registration (see ALLOWLIST note).
# 2026-07-27 (Slice C confirmation driver): +1 for the durable outer state-machine
# boundary in confirmation_loop.py (see ALLOWLIST note).
# 2026-07-28 adaptive-holdout Slice 5: one catch-all is the deliberate
# observe-only firewall classified on confirmation.py above.
# 2026-07-28 OHLC fix-C slice 3: +1 fail-closed classifier boundary in the P7
# backtest service (see ALLOWLIST note).
# 2026-07-28 OHLC fix-C slice 5: +1 non-decision feedback-reconstruction boundary
# (see ALLOWLIST note).
# 2026-07-28 typed execution harness slice 2: +1 fail-closed, audit-only carrier/bundle
# derivation boundary (see ALLOWLIST note).
# 2026-07-28 typed execution harness slice 4: +1 fail-closed scored-authority
# boundary in BacktestService (see ALLOWLIST note).
# Includes the 2026-07-28 frozen-portfolio Gate-0 fail-closed declaration boundary.
# 2026-07-29 frozen-portfolio Slice 2: +1 for the referee-only perturbation
# battery attachment boundary. A malformed reviewed bundle/probe must record
# `ran: false` and leave the scored verdict path intact, never leak a traceback.
# 2026-07-29: config.py adds the optional frozen-reserve JSON load boundary;
# malformed opt-in configuration remains an inert sentinel rather than a crash.
BROAD_EXCEPTION_BUDGET = 387


# Names that make a handler "broad": Exception (catches almost everything) and
# BaseException (STRICTLY worse -- also swallows KeyboardInterrupt/SystemExit/
# GeneratorError, reopening the control-flow-swallow hole W9 closed).
_BROAD_NAMES = {"Exception", "BaseException"}


def _is_broad_handler(handler: ast.ExceptHandler) -> bool:
    """True if this handler catches Exception/BaseException (bare, named, or in a tuple)."""
    node = handler.type
    if node is None:  # bare `except:`
        return True
    if isinstance(node, ast.Name):  # `except Exception:` / `except BaseException:`
        return node.id in _BROAD_NAMES
    if isinstance(node, ast.Tuple):  # `except (Exception, ...):` / `(BaseException, ...)`
        return any(isinstance(elt, ast.Name) and elt.id in _BROAD_NAMES for elt in node.elts)
    return False


def _broad_handlers(path: Path) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return sum(
        _is_broad_handler(handler)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Try, ast.TryStar))
        for handler in node.handlers
    )


def test_broad_exception_budget_cannot_increase() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "penrose"
    actual = Counter({
        path.relative_to(root).as_posix(): _broad_handlers(path)
        for path in root.rglob("*.py")
        if _broad_handlers(path)
    })
    expected_modules = set(ALLOWLIST)
    assert set(actual) <= expected_modules, (
        "new module contains a broad handler without a boundary classification: "
        f"{sorted(set(actual) - expected_modules)}"
    )
    over = {
        path: {"actual": count, "ceiling": ALLOWLIST[path][0],
               "classification": ALLOWLIST[path][1],
               "rationale": RATIONALES[ALLOWLIST[path][1]]}
        for path, count in actual.items()
        if count > ALLOWLIST[path][0]
    }
    assert not over, f"broad-handler module budget increased: {over}"
    total = sum(actual.values())
    assert total <= BROAD_EXCEPTION_BUDGET, (
        f"broad-handler budget increased: {total} > {BROAD_EXCEPTION_BUDGET}"
    )


def test_counter_detects_baseexception_and_tuple_forms(tmp_path: Path) -> None:
    """Regression for the V-1 audit finding: the detector must see every broad
    shape, not just bare `except:` and `except Exception:`. Otherwise the budget
    is trivially bypassable (and `except BaseException:` even reopens the
    control-flow-swallow hole W9 closed)."""
    probe = tmp_path / "probe.py"
    probe.write_text(
        "def f():\n"
        "    try: pass\n"
        "    except: pass\n"                       # bare -> broad
        "    try: pass\n"
        "    except Exception: pass\n"             # named -> broad
        "    try: pass\n"
        "    except BaseException: pass\n"         # worse -> broad
        "    try: pass\n"
        "    except (Exception,): pass\n"          # 1-tuple -> broad
        "    try: pass\n"
        "    except (Exception, KeyError): pass\n" # tuple w/ Exception -> broad
        "    try: pass\n"
        "    except (BaseException, OSError): pass\n"  # tuple w/ BaseException -> broad
        "    try: pass\n"
        "    except (KeyError, ValueError): pass\n"    # NARROW -> not broad\n"
        "    try: pass\n"
        "    except OSError: pass\n",              # narrow -> not broad
        encoding="utf-8",
    )
    # 6 broad shapes, 2 narrow handlers that must NOT be counted.
    assert _broad_handlers(probe) == 6
