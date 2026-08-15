# ADR 0001: Append-only decision supersession and loud zero extraction

- Status: accepted
- Incident date: 2026-07-04
- Scope: decision-history preservation in `pipeline.run`

## Context

The former supersession path truncated `decisions.jsonl`, removing prior rows for a source before a
replacement row necessarily existed. Off-domain and zero-claim early returns could reach that path,
so a forced re-run that produced no adjudicated claims could permanently erase the earlier decision.
This occurred for two `funding_drift_claim` rows on 2026-07-04.

The same incident exposed a fail-soft extraction problem. A real source could produce zero claims
after an extraction exception fell back to an absent manual `claims.py`, or after the model returned
an empty list for non-trivial, administrative-looking text. Treating either case as an ordinary
successful empty paper hid an engine failure and made the destructive supersession path reachable.

## Decision

`decisions.jsonl` is append-only. Supersession appends a marker that reuses the original
`decision_id`; it never deletes or rewrites an earlier line. Latest-state readers may let the marker
win by append order, while full-history readers can always recover the original bytes. A decision
already replaced by the current run needs no marker, and a truncated run may mark only the claims it
actually attempted.

Off-domain and zero-claim results do not re-adjudicate a claim, so they must not supersede any prior
decision. Suspicious zero extraction is surfaced as an `engine_error` plus review-queue entry:

1. `fallback-after-error` is always suspicious because the extractor raised and the manual fallback
   may be empty simply because no fixture exists.
2. An LLM result with zero extracted claims is suspicious for a non-trivial source. The 80-character
   boundary preserves legitimate blank/tiny fixtures while catching the incident class.

These checks fail open for genuinely trivial input and the guard itself must never crash the run.

## Consequences

Decision history is never destroyed by rerun bookkeeping. Non-results remain visible without
changing earlier adjudications, and suspicious empty extraction requires operator attention. The
marker format preserves compatibility with decision-ID-keyed latest-state rebuilds.
