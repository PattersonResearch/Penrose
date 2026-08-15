# ADR 0002 - Error handling has exactly two sanctioned modes

**Status:** accepted · **Date:** 2026-07-14

## Context

A reader opening Penrose sees two kinds of exception handling and could reasonably ask "is this
accident or policy?" It is policy. This ADR names it so the split reads as deliberate design, and so a
reviewer can tell at a glance which mode any handler is in and why.

The two modes are *semantically different things* and should not be collapsed into one for the sake of
uniformity - doing so would either weaken control-flow safety or dress fail-soft observability up as a
scientific outcome. Both are wrong.

## Decision

**Mode 1 - Typed failures at boundaries (the default for anything that affects a result).**
Data adapters, the LLM/provider client, spec generation, persistence, the engine top level, the CLI,
and the dashboard raise/route the typed vocabulary in `src/penrose/failures.py`
(`DataUnavailable`, `SpecInvalid`, `FidelityUncertain`, `TransientProviderFailure`,
`ArtifactWriteFailure`, `EngineInvariantError`). Each type maps to exactly one routing state
(`needs_data` / `cannot_replicate` / `needs_review` / `engine_error` / …), carries a redacted
operator message vs. a private audit detail, and keeps an unknown defect distinguishable from a
scientific result. This is where "what happened, and how does the pipeline route it" is decided.

**Mode 2 - Annotated fail-soft for additive observability and cleanup (never touches the result).**
Emitting a receipt, appending an audit event, writing a trace, or a best-effort cleanup must *never*
change the scientific control flow - an observability failure cannot be allowed to fail a run or, worse,
alter a verdict. These handlers deliberately catch `Exception` (never `BaseException` - see below), do
their fail-soft thing, and continue. Every one is annotated at the site:

```python
except Exception:  # noqa: BLE001 - fail-soft per docs/adr/0002; observability must not change control flow
    ...
```

### Guard rails that make Mode 2 safe rather than sloppy

- **Never `BaseException`.** `KeyboardInterrupt`, `SystemExit`, `GeneratorExit`, and cancellation are
  control flow and must propagate. `failures.is_graceful_failure()` returns `False` for them.
- **No swallowing at a boundary.** Mode 2 is only for additive/observability/cleanup paths. A boundary
  that affects a result uses Mode 1.
- **Budgeted and inventoried.** `tests/test_broad_exception_budget.py` counts every broad handler
  (including `except BaseException:` and tuple forms) per module against an allowlist with a boundary
  classification. The count can only fall; adding one requires an explicit review and baseline update.
  A budgeted, documented, tested exception is deliberate design, not debt.

## Consequences

- A reviewer can classify any handler in seconds: typed → it's a boundary decision; annotated broad →
  it's fail-soft observability, and the budget test proves the set is bounded.
- We do **not** run a migration converting the annotated fail-soft handlers into typed failures. That
  would be uniformity for its own sake, at the cost of control-flow-safety clarity and with real
  behavior-change risk. Uniformity is not the goal; legibility of intent is.

## References
- `src/penrose/failures.py` - the typed vocabulary + routing table (Mode 1).
- `tests/test_broad_exception_budget.py` - the Mode 2 budget/inventory guard.
- `ARCHITECTURE.md` §4 (foundations), §7 (invariants).
