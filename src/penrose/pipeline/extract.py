"""P2 claim extraction + P3 falsifiability — LLM-driven.

Both roles use json_mode and require verbatim source_spans (anti-
hallucination). Falls back to operator-supplied claims.py when no API key is
present (offline / cold-box dev). The fallback path is explicit and flagged in
the decision record so a hand-authored run is never mistaken for an LLM run.
"""
from __future__ import annotations

import json
import hashlib
import math
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Optional

from .. import config, llm
from ..brain import Claim
from ..failures import PenroseFailure
from . import fidelity_memory


# --- P2: claim extraction --------------------------------------------------- #

# A frozen P2 output is part of the claim's provenance boundary.  Keep both
# values explicit so a changed extraction shape cannot be mistaken for an old
# extraction during audit/replay.
P2_EXTRACTION_PROMPT_VERSION = "claim-extraction-v2"
P2_EXTRACTION_SCHEMA_VERSION = 2

CLAIM_KIND_DEFINITIONS = (
    "Every claim is exactly ONE KIND:\n"
    "- STRATEGY: a decision rule whose success is measured in realized P&L. A claim is a "
    "STRATEGY only if the source gives affirmative trading construction — an observable->position "
    "rule AND a performance/return claim. Only strategies carry applicable_strategy_class and "
    "expected_edge.\n"
    "- RELATIONSHIP: a statistical assertion about how quantities behave or co-move (a "
    "correlation, a regime shift, a predictive-regression coefficient, a spread, a forecast-skill "
    "differential), falsified by RE-ESTIMATING the statistic — NOT by trading it. A relationship "
    "whose variables merely happen to be tradable is still a relationship. Relationships carry "
    "target_statistic, claimed_value_quote, and falsification_condition."
)

P2_SYSTEM = (
    "You are a research-engine claim extractor. You read a research source and extract every "
    "falsifiable RESEARCH CLAIM it makes — not its summary, not its motivation, only its "
    "testable assertions.\n\n"
    + CLAIM_KIND_DEFINITIONS
    + "\n\n"
    "If you genuinely cannot tell, set claim_kind='needs_kind_review' — NEVER guess 'strategy'. "
    "You never emit principles: principles are derived internally from adjudicated evidence, never "
    "extracted. For each claim quote the exact sentence(s) it came from (source_span) AND the exact "
    "phrase that decides its kind (kind_rationale). If you cannot quote the source sentence, do not "
    "emit the claim. Never invent metrics or numbers; copy any stated metric verbatim. Respond "
    "strictly in JSON only: no markdown fences, no analysis, no prose."
)

P2_USER_TMPL = """Source: {title}
Source ID: {source_id}

Extract every falsifiable research claim — a directional, testable assertion, not narrative,
motivation, or literature review. Reject hand-waving. Classify each claim's KIND honestly per the
rules above; the strategy-only fields must be null for a relationship, and the relationship-only
fields must be null for a strategy.

Output JSON: {{"claims": [{{
  "claim_kind": "strategy" | "relationship" | "needs_kind_review",
  "statement": str,                     // one human-readable sentence
  "kind_rationale": str,                // the exact phrase that decides the kind
  "mechanism": str, "scope": str, "horizon": str,
  "source_span": str,                   // verbatim quote from the source
  "decision_relevance": str,            // one line: if falsified, what would a PM do differently?
  "claimed_metric_quote": str or null,
  "sample_period": {{"start": str, "end": str}} or null,
  "applicable_strategy_class": str or null,   // STRATEGY only
  "expected_edge": float or null,             // STRATEGY only: net edge per trade, if stated
  "target_statistic": str or null,            // RELATIONSHIP only, e.g. "weekly return correlation"
  "claimed_value_quote": str or null,         // RELATIONSHIP only, verbatim, e.g. "~1% pre-2020 to ~39% post-2020"
  "falsification_condition": str or null,     // RELATIONSHIP only, e.g. "absent if re-estimated post-2020 rho < X"
  "declared_series": [{{"identifier": str, "quote": str}}] or null
}}]}}
expected_edge is the source's own claimed net edge per trade as a fraction, only if numerically
stated; else null. sample_period is the source's own evaluation window (data start/end),
verbatim-derived; null if not stated.
If the author explicitly names exact machine-readable catalog series identifiers for THIS claim
(for example in a Data section, like `eth_perp_close_daily_5y`), copy each identifier verbatim
and the exact source line (quote) containing it. Do NOT invent, normalize, or guess identifiers;
copy only strings that literally appear. Omit if none.
{vocab}
tile {tile_label}
Source text:
---
{body}
---
"""

P2_RETRY_FRAMING = (
    "\n\nRETRY INSTRUCTION: this document contains research/trading claims; extract them. "
    "It is not an administrative, audit, supersession, or status document. Return JSON only."
)

# P2 full-source extraction tiles. `new` text is owned by that tile; overlap is
# context only and can never produce an owned claim. These are module constants
# so boundaries are a pure, replay-stable function of source text.
TILE_NEW_CHARS = 16_000
TILE_BACKWARD_OVERLAP_CHARS = 2_000
TILE_FORWARD_OVERLAP_CHARS = TILE_BACKWARD_OVERLAP_CHARS
TILE_BOUNDARY_TOLERANCE_CHARS = 2_000
MAX_TILE_WORKERS = 4

# `deep_reader` is the strongest JSON-capable role available for a hard semantic tie-break:
# config groups it with the frontier-tier roles. `module_implementer` may use a stronger Codex
# model, but that provider explicitly refuses JSON-mode calls and is code-generation-only.
KIND_SECOND_PASS_ROLE = "deep_reader"
KIND_SECOND_PASS_FAILURES = (
    PenroseFailure,
    RuntimeError,
    TypeError,
    ValueError,
    KeyError,
    AttributeError,
    OSError,
)

KIND_SECOND_PASS_SYSTEM = (
    "You are the second-pass referee for an unresolved research-claim kind. Apply exactly the "
    "same definitions as the claim extractor.\n\n"
    + CLAIM_KIND_DEFINITIONS
    + "\n\nDecide exactly one of 'strategy', 'relationship', or 'needs_kind_review'. "
    "Use 'needs_kind_review' only when the supplied evidence cannot resolve the kind. Return JSON "
    "only with keys decision and rationale; rationale must be one line."
)


def _kind_second_pass_available() -> bool:
    """Mirror P2's availability check in run._llm_available exactly."""
    return bool(os.environ.get("PENROSE_LLM_API_KEY"))


def _kind_second_pass_model() -> str:
    return str(config.LLM_ROLES[KIND_SECOND_PASS_ROLE]["model"])


def _kind_second_pass_fallback() -> dict:
    return {
        "model": _kind_second_pass_model(),
        "decision": "needs_kind_review",
        "rationale": "Second-pass classification was unavailable.",
    }


def second_pass_kind(claim, source=None) -> dict:
    """Resolve an ambiguous coarse kind with the frontier-tier reader, failing open."""
    del source  # The referee receives only the claim evidence required by the B2b contract.
    fallback = _kind_second_pass_fallback()
    if not _kind_second_pass_available():
        return fallback

    validation = getattr(claim, "data_provenance", {}).get("kind_validation", {})
    payload = {
        "statement": getattr(claim, "statement", ""),
        "mechanism": getattr(claim, "mechanism", ""),
        "source_span": getattr(claim, "source_span", ""),
        "proposed_kinds": {
            "extractor_kind": validation.get("extractor_kind", "needs_kind_review"),
            "classifier_kind": validation.get("classifier_kind", "needs_kind_review"),
        },
    }
    try:
        parsed, resp = llm.call_json(
            KIND_SECOND_PASS_ROLE,
            [
                {"role": "system", "content": KIND_SECOND_PASS_SYSTEM},
                {"role": "user", "content": json.dumps(payload, sort_keys=True)},
            ],
            temperature=0.0,
            max_tokens=500,
        )
        if not isinstance(parsed, dict):
            return fallback
        decision = str(parsed.get("decision") or "").strip().lower()
        if decision not in ("strategy", "relationship", "needs_kind_review"):
            decision = "needs_kind_review"
        rationale = " ".join(str(parsed.get("rationale") or "").split())
        return {
            "model": str(resp.model or _kind_second_pass_model()),
            "decision": decision,
            "rationale": rationale or "Second-pass classifier supplied no rationale.",
        }
    except KIND_SECOND_PASS_FAILURES:
        return fallback


def _norm_ws(s: str) -> str:
    """Collapse all runs of whitespace to single spaces (case-sensitive)."""
    return " ".join((s or "").split())


# Fold formatting-only differences so an LLM's normalized quote still matches the source
# VERBATIM: unicode punctuation (dashes/arrows/smart-quotes) -> ASCII, and PAIRED markdown
# emphasis (**bold**, *italic*, _x_, `code`) -> its content. Paired-ONLY on purpose: an
# UNPAIRED marker such as the binary operator `*` in "A*B" has no closing partner and is
# preserved -- otherwise "A*B" would wrongly match a memorized "AB" span (grounding-by-memory)
# and two distinct mathematical claims would wrongly merge in the dedup key (denominator).
_SPAN_FOLD = str.maketrans({
    "–": "-", "—": "-", "−": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"', "…": "...",
    "→": "->", "⇒": "->", "⟶": "->",
    " ": " ", " ": " ", " ": " ", " ": " ", " ": " ",
})
# longest markers first so ``**x**`` is consumed by the ``**`` rule, not the ``*`` rule.
_EMPHASIS_PAIR_RE = [
    re.compile(re.escape(marker) + r"(\S(?:.*?\S)?)" + re.escape(marker))
    for marker in ("**", "__", "*", "_", "`")
]


def _canonical_span_text(s: str) -> str:
    """Fold formatting-only differences (unicode punctuation + PAIRED markdown emphasis)
    WITHOUT altering content characters, so binary operators (A*B, A_B) are preserved."""
    folded = unicodedata.normalize("NFKC", s or "").translate(_SPAN_FOLD)
    for rx in _EMPHASIS_PAIR_RE:
        folded = rx.sub(r"\1", folded)
    return _norm_ws(folded)


def _canonical_text_with_offsets(text: str) -> tuple[str, list[int]]:
    """Return the span canonical form plus an original offset for every char.

    This intentionally applies the *same* folding, paired-emphasis removal, and
    whitespace collapse as ``_canonical_span_text``.  Keeping the two forms in
    lockstep makes a successfully accepted source span locatable for tile
    ownership as well.
    """
    chars: list[str] = []
    offsets: list[int] = []
    for index, char in enumerate(text or ""):
        for normalized_char in unicodedata.normalize("NFKC", char).translate(_SPAN_FOLD):
            chars.append(normalized_char)
            offsets.append(index)
    for rx in _EMPHASIS_PAIR_RE:
        kept_chars: list[str] = []
        kept_offsets: list[int] = []
        cursor = 0
        folded = "".join(chars)
        for match in rx.finditer(folded):
            start, end = match.span()
            content_start, content_end = match.span(1)
            kept_chars.extend(chars[cursor:start])
            kept_offsets.extend(offsets[cursor:start])
            kept_chars.extend(chars[content_start:content_end])
            kept_offsets.extend(offsets[content_start:content_end])
            cursor = end
        kept_chars.extend(chars[cursor:])
        kept_offsets.extend(offsets[cursor:])
        chars, offsets = kept_chars, kept_offsets

    canonical_chars: list[str] = []
    canonical_offsets: list[int] = []
    pending_space_offset: int | None = None
    for char, offset in zip(chars, offsets):
        if char.isspace():
            if canonical_chars and pending_space_offset is None:
                pending_space_offset = offset
            continue
        if pending_space_offset is not None:
            canonical_chars.append(" ")
            canonical_offsets.append(pending_space_offset)
            pending_space_offset = None
        canonical_chars.append(char)
        canonical_offsets.append(offset)
    return "".join(canonical_chars), canonical_offsets


def _span_match_start(span: str, text: str) -> int | None:
    """Return the deterministic source offset for every accepted span match."""
    if not span:
        return None
    span_n = _canonical_span_text(span)
    # A span with no substantive (word) content -- whitespace, punctuation, or
    # markdown markers only (e.g. "**", "` __ *") -- never matches, even though a
    # bare marker can occur literally in the source. Guard BEFORE the exact-match
    # fast path so an incidental marker substring cannot ground a claim.
    if not span_n or re.search(r"\w", span_n) is None:
        return None
    exact_start = (text or "").find(span)
    if exact_start >= 0:
        return exact_start
    text_n, offsets = _canonical_text_with_offsets(text)
    canonical_start = text_n.find(span_n)
    if canonical_start >= 0:
        return offsets[canonical_start]
    return None


def span_in_text(span: str, text: str) -> bool:
    """Verbatim-span guarantee: does `span` actually occur in `text`?

    Both sides receive the conservative formatting-only canonicalization used
    for source quotes: Unicode NFKC, approved punctuation/paired-emphasis
    folding, and whitespace normalization.  Content-bearing operators, digits,
    and unpaired markdown markers remain significant.
    An empty span never matches.
    """
    return _span_match_start(span, text) is not None


def _declared_series_identifier_pattern(identifier: str) -> re.Pattern[str]:
    """Match an identifier literally, without accepting it as a token substring."""
    return re.compile(
        r"(?<![A-Za-z0-9_])" + re.escape(identifier) + r"(?![A-Za-z0-9_])"
    )


def verified_declared_series(raw: object, body: str) -> tuple[list[dict], list[dict]]:
    """Keep only claim-local, verbatim author-declared series evidence.

    The extractor transcribes identifiers; it never judges catalog membership.
    Rejections are intentionally drop-only: repairing a model spelling would
    turn a provenance anchor into a nominated catalog key.
    """
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        return [], [{"reason": "declared_series_not_list"}]
    accepted: list[dict] = []
    rejected: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for item in raw:
        if not isinstance(item, dict):
            rejected.append({"reason": "declared_series_entry_not_object"})
            continue
        identifier = item.get("identifier")
        quote = item.get("quote")
        if not isinstance(identifier, str) or not identifier or not isinstance(quote, str) or not quote:
            rejected.append({"reason": "declared_series_entry_invalid"})
            continue
        if not span_in_text(quote, body):
            rejected.append({"identifier": identifier, "reason": "declared_series_quote_not_claim_local"})
            continue
        if _declared_series_identifier_pattern(identifier).search(quote) is None:
            rejected.append({"identifier": identifier, "reason": "declared_series_identifier_not_token_bounded"})
            continue
        evidence = {"identifier": identifier, "quote": quote}
        key = (identifier, quote)
        if key not in seen:
            seen.add(key)
            accepted.append(evidence)
    return accepted, rejected


def _span_start_in_tile(span: str, tile_text: str) -> int | None:
    """Resolve a span's local start after the tile-local verbatim check.

    This is deliberately the same routine as acceptance: a span accepted by
    ``span_in_text`` must always have an ownership offset.
    """
    return _span_match_start(span, tile_text)


@dataclass(frozen=True)
class _ExtractionTile:
    index: int
    start: int
    end: int
    own_start: int
    own_end: int


def _snap_tile_end(text: str, own_start: int, proposed_end: int) -> int:
    """Snap an end backwards to a paragraph, then sentence, then hard boundary."""
    text_len = len(text)
    proposed_end = min(text_len, proposed_end)
    if proposed_end >= text_len:
        return text_len
    search_start = max(own_start + 1, proposed_end - TILE_BOUNDARY_TOLERANCE_CHARS)
    paragraph_end = text.rfind("\n\n", search_start, proposed_end)
    if paragraph_end >= search_start:
        return paragraph_end + 2
    sentence_ends = list(re.finditer(r"[.!?](?=\s|$)", text[search_start:proposed_end]))
    if sentence_ends:
        return search_start + sentence_ends[-1].end()
    return proposed_end


def build_extraction_tiles(text: str) -> list[_ExtractionTile]:
    """Build full-source P2 windows with deterministic ownership intervals."""
    text_len = len(text)
    if text_len <= TILE_NEW_CHARS:
        return [_ExtractionTile(0, 0, text_len, 0, text_len)]

    tiles: list[_ExtractionTile] = []
    own_start = 0
    while own_start < text_len:
        start = 0 if not tiles else max(0, own_start - TILE_BACKWARD_OVERLAP_CHARS)
        own_end = _snap_tile_end(text, own_start, own_start + TILE_NEW_CHARS)
        # A pathological boundary (for example a one-character tolerance) must
        # still make forward progress, or tiling would cease to be pure/total.
        if own_end <= own_start:
            own_end = min(text_len, own_start + TILE_NEW_CHARS)
        end = min(text_len, own_end + TILE_FORWARD_OVERLAP_CHARS)
        tiles.append(_ExtractionTile(len(tiles), start, end, own_start, own_end))
        own_start = own_end
    return tiles


def _expected_edge_or_none(value) -> float | None:
    if value is None:
        return None
    try:
        edge = float(value)
    except (TypeError, ValueError):
        return None
    return edge if math.isfinite(edge) and edge >= 0 else None


def _scrub_kind_conditional_fields(claim) -> None:
    """Apply P2's mutually exclusive field contract to the claim's final kind."""
    if claim.claim_kind == "strategy":
        claim.target_statistic = None
        claim.claimed_value_quote = None
        claim.falsification_condition = None
    elif claim.claim_kind == "relationship":
        claim.applicable_strategy_class = "unspecified"
        claim.expected_edge = None
    else:
        claim.applicable_strategy_class = "unspecified"
        claim.expected_edge = None
        claim.target_statistic = None
        claim.claimed_value_quote = None
        claim.falsification_condition = None


def _claims_from_parsed(source, parsed, *, grounding_text: str | None = None,
                        claim_id_prefix: str | None = None) -> tuple[list[Claim], int]:
    """Construct claims after enforcing a verbatim grounding surface.

    ``grounding_text`` is normally a P2 tile, never the full source, so a model
    cannot ground a remembered quote against text it did not receive.  It is
    optional solely for direct callers that retain the historical full-source
    parser behavior.
    """
    grounding_text = source.text if grounding_text is None else grounding_text
    raw = parsed.get("claims", []) if isinstance(parsed, dict) else []
    claims: list[Claim] = []
    for i, c in enumerate(raw):
        if not isinstance(c, dict):
            continue
        span = (c.get("source_span") or "").strip()
        statement = (c.get("statement") or "").strip()
        if not span or not statement:
            # anti-hallucination gate: drop anything without a verbatim span
            continue
        if not span_in_text(span, grounding_text):
            # Verbatim-span guarantee: the span must actually occur in the
            # supplied grounding text. A non-empty-but-fabricated span
            # (hallucinated, injected, or remembered from elsewhere) is dropped.
            continue
        # Kind is set explicitly by the extractor; anything unrecognized (or absent) fails CLOSED
        # to needs_kind_review — an extracted claim is NEVER silently defaulted to 'strategy'.
        # str() coercion keeps a malformed non-string claim_kind (e.g. ["strategy"], true, 1)
        # from raising — it fails closed to needs_kind_review rather than a raw traceback.
        kind = str(c.get("claim_kind") or "").strip().lower()
        if kind not in ("strategy", "relationship", "needs_kind_review"):
            kind = "needs_kind_review"
        # B-014: verbatim fields must occur in the source text; a fabricated quote is dropped.
        _vq = lambda q: (q if (q and span_in_text(q, source.text)) else "")  # noqa: E731
        _s = lambda v: (str(v).strip() or None) if v is not None else None  # noqa: E731
        base = dict(
            claim_id=(f"{claim_id_prefix}{i+1}" if claim_id_prefix
                      else f"{source.source_id}-c{i+1}"),
            statement=statement,
            mechanism=(c.get("mechanism") or "").strip(),
            scope=(c.get("scope") or "").strip(),
            horizon=(c.get("horizon") or "").strip(),
            source_id=source.source_id,
            source_span=span,
            claimed_metric_quote=_vq((c.get("claimed_metric_quote") or "").strip()),
            # Preserve both candidate field sets until reconciliation and the optional second pass
            # choose a final kind; the shared scrubber below then enforces the same P2 contract.
            applicable_strategy_class=(c.get("applicable_strategy_class") or "unspecified"),
            sample_period=c.get("sample_period"),
            expected_edge=_expected_edge_or_none(c.get("expected_edge")),
            claim_kind=kind,
            kind_rationale=_s(c.get("kind_rationale")),
            decision_relevance=_s(c.get("decision_relevance")),
            target_statistic=_s(c.get("target_statistic")),
            claimed_value_quote=_s(c.get("claimed_value_quote")),
            falsification_condition=_s(c.get("falsification_condition")),
        )
        try:
            claim = Claim(**base)
        except ValueError:
            base.pop("sample_period", None)   # drop an unparseable sample_period, keep the claim
            claim = Claim(**base)
        declared_series, declared_series_rejections = verified_declared_series(
            c.get("declared_series"), grounding_text
        )
        if declared_series:
            claim.data_provenance["declared_series"] = declared_series
        if declared_series_rejections:
            claim.data_provenance["declared_series_rejections"] = declared_series_rejections
        claims.append(claim)

    # The extractor assigns the coarse kind; the deterministic regex classifier only checks it.
    # Any strategy-vs-relationship disagreement fails closed for a later review pass.
    for claim in claims:
        validation = fidelity_memory.validate_claim_kind(claim, source)
        reconciled_kind = fidelity_memory.reconcile_kind(validation)
        if reconciled_kind != claim.claim_kind:
            claim.claim_kind = reconciled_kind
        if reconciled_kind == "needs_kind_review":
            claim.data_provenance["kind_validation"] = validation
            if _kind_second_pass_available():
                try:
                    result = second_pass_kind(claim, source)
                except KIND_SECOND_PASS_FAILURES:
                    result = _kind_second_pass_fallback()
                if not isinstance(result, dict):
                    result = _kind_second_pass_fallback()
                decision = str(result.get("decision") or "").strip().lower()
                if decision not in ("strategy", "relationship", "needs_kind_review"):
                    decision = "needs_kind_review"
                claim.data_provenance["kind_second_pass"] = {
                    "model": str(result.get("model") or _kind_second_pass_model()),
                    "decision": decision,
                    "rationale": " ".join(str(result.get("rationale") or "").split()),
                }
                if decision in ("strategy", "relationship"):
                    claim.claim_kind = decision
        _scrub_kind_conditional_fields(claim)
    return claims, len(raw)


def _normalized_frozen_value(value):
    if isinstance(value, str):
        return _canonical_span_text(value)
    if isinstance(value, dict):
        return tuple((str(key), _normalized_frozen_value(value[key]))
                     for key in sorted(value))
    if isinstance(value, (list, tuple)):
        return tuple(_normalized_frozen_value(item) for item in value)
    return value


def _exact_grounding_key(claim: Claim) -> tuple:
    """A conservative duplicate key: grounding plus every frozen P2 field."""
    fields = (
        "statement", "mechanism", "scope", "horizon", "source_id",
        "claimed_metric_quote", "applicable_strategy_class", "sample_period",
        "expected_edge", "claim_kind", "kind_rationale", "decision_relevance",
        "target_statistic", "claimed_value_quote", "falsification_condition",
    )
    return (
        _canonical_span_text(claim.source_span),
        tuple((name, _normalized_frozen_value(getattr(claim, name))) for name in fields),
    )


def _merge_tiled_claims(tile_results: list[dict]) -> tuple[list[Claim], list[dict]]:
    """Concatenate tile slots in index order, then remove exact-grounding duplicates."""
    winners: dict[tuple, Claim] = {}
    merged: list[Claim] = []
    drops: list[dict] = []
    for result in tile_results:
        for claim in result.get("claims", []):
            key = _exact_grounding_key(claim)
            winner = winners.get(key)
            if winner is None:
                winners[key] = claim
                merged.append(claim)
                continue
            winner.data_provenance.setdefault("deduped_against", []).append(claim.claim_id)
            drops.append({"dropped_id": claim.claim_id, "deduped_against": winner.claim_id})
    return merged, drops


def _extract_tile(source, tile: _ExtractionTile, vocab: str, *, n_tiles: int,
                  retry: bool) -> dict:
    """One P2 call for one tile.  A zero result is valid and is never retried here."""
    body = source.text[tile.start:tile.end]
    user = P2_USER_TMPL.format(
        title=source.title,
        source_id=source.source_id,
        tile_label=f"{tile.index + 1} of {n_tiles}, source chars {tile.start}-{tile.end}",
        body=body,
        vocab=vocab,
    )
    parsed, response = llm.call_json(
        "claim_extractor",
        [{"role": "system", "content": P2_SYSTEM},
         {"role": "user", "content": user + (P2_RETRY_FRAMING if retry else "")}],
        temperature=0.1,
        timeout=240,
    )
    if not isinstance(parsed, dict) or not isinstance(parsed.get("claims"), list):
        return {
            "claims": [],
            "n_raw": 0,
            "drop_counts": {},
            "response": response,
            "error": "schema-error: expected JSON object with a 'claims' list",
        }
    if not all(isinstance(claim, dict) for claim in parsed["claims"]):
        return {
            "claims": [],
            "n_raw": 0,
            "drop_counts": {},
            "response": response,
            "error": "schema-error: expected 'claims' to contain only claim objects",
        }
    raw_claims = parsed["claims"]
    drop_counts = {
        "dropped_missing_field": 0,
        "dropped_nonverbatim_span": 0,
        "dropped_unlocatable_span": 0,
        "dropped_out_of_own_tile": 0,
    }
    for raw_claim in raw_claims:
        if not isinstance(raw_claim, dict):
            drop_counts["dropped_missing_field"] += 1
            continue
        span = str(raw_claim.get("source_span") or "").strip()
        statement = str(raw_claim.get("statement") or "").strip()
        if not span or not statement:
            drop_counts["dropped_missing_field"] += 1
        elif not span_in_text(span, body):
            drop_counts["dropped_nonverbatim_span"] += 1
    parsed_claims, raw_count = _claims_from_parsed(
        source,
        parsed,
        grounding_text=body,
        claim_id_prefix=f"{source.source_id}-t{tile.index:02d}-c",
    )
    claims = []
    for claim in parsed_claims:
        local_start = _span_start_in_tile(claim.source_span, body)
        absolute_start = tile.start + local_start if local_start is not None else None
        if absolute_start is None:
            drop_counts["dropped_unlocatable_span"] += 1
            continue
        if not (tile.own_start <= absolute_start < tile.own_end):
            drop_counts["dropped_out_of_own_tile"] += 1
            continue
        claims.append(claim)
    return {
        "claims": claims,
        "n_raw": raw_count,
        "drop_counts": drop_counts,
        "response": response,
        "error": None,
    }


def _run_tile_round(source, tiles: list[_ExtractionTile], vocab: str, *, retry: bool) -> list[dict]:
    """Run tiles concurrently, while storing every outcome in its deterministic slot."""
    results: list[dict | None] = [None] * len(tiles)

    def run_one(tile: _ExtractionTile) -> dict:
        try:
            return _extract_tile(source, tile, vocab, n_tiles=len(tiles), retry=retry)
        except KIND_SECOND_PASS_FAILURES as exc:  # call_json has exhausted its own retries
            return {"claims": [], "n_raw": 0, "response": None,
                    "drop_counts": {},
                    "error": f"{type(exc).__name__}: {exc}"[:500]}

    with ThreadPoolExecutor(max_workers=min(MAX_TILE_WORKERS, len(tiles))) as executor:
        futures = {executor.submit(run_one, tile): tile.index for tile in tiles}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return [result for result in results if result is not None]


def extract_claims(source, known_classes: dict | None = None,
                   *, retry_on_zero: bool = True) -> tuple[list[Claim], dict]:
    """Run full-source P2 extraction through deterministic, boundary-aware tiles."""
    tiles = build_extraction_tiles(source.text)
    if len(tiles) > config.MAX_TILES:
        reason = (f"source is {len(source.text)} chars / {len(tiles)} tiles, exceeds "
                  f"MAX_TILES={config.MAX_TILES}; split or raise the cap")
        return [], {
            "role": "claim_extractor", "model": None, "resolved_model": None,
            "prompt_version": P2_EXTRACTION_PROMPT_VERSION,
            "schema_version": P2_EXTRACTION_SCHEMA_VERSION,
            "in_tokens": 0, "out_tokens": 0, "cost_usd": 0.0, "cached": False,
            "n_extracted": 0, "n_rejected_no_span": 0, "input_chars": len(source.text),
            "dropped_missing_field": 0, "dropped_nonverbatim_span": 0,
            "dropped_unlocatable_span": 0, "dropped_out_of_own_tile": 0,
            "total_input_chars": len(source.text), "source_char_coverage": 0.0,
            "claims_per_10k_chars": 0.0,
            "n_tiles": len(tiles), "tiles": [], "dedup_drops": [], "deduped_against": [],
            "coverage_flag": False, "extraction_incomplete": True, "reason": reason,
            "attempts": [], "retry_on_zero": False,
        }

    vocab = ""
    if known_classes:
        lines = "\n".join(f'- "{k}": {v}' for k, v in known_classes.items())
        vocab = ("\nEXISTING strategy classes (a module already implements each). If a claim "
                 "CLEARLY fits one, set applicable_strategy_class to its EXACT name (verbatim) "
                 "so it routes to that module and gets backtested. Otherwise propose a new "
                 "concise class.\n" + lines + "\n")

    tile_results = _run_tile_round(source, tiles, vocab, retry=False)
    all_attempt_results = [tile_results]
    should_retry = (
        retry_on_zero and len(source.text) >= 80
        and not any(result["error"] for result in tile_results)
        and not any(result["claims"] for result in tile_results)
    )
    if should_retry:
        tile_results = _run_tile_round(source, tiles, vocab, retry=True)
        all_attempt_results.append(tile_results)

    claims, dedup_drops = _merge_tiled_claims(tile_results)
    responses = [result["response"] for results in all_attempt_results for result in results
                 if result["response"] is not None]
    failures = [(tile, result) for tile, result in zip(tiles, tile_results) if result["error"]]
    successful_chars = sum(tile.own_end - tile.own_start for tile, result in zip(tiles, tile_results)
                           if not result["error"])
    coverage = 1.0 if not source.text else successful_chars / len(source.text)
    empty_tile_fraction = (sum(not result["claims"] for result in tile_results) / len(tiles))
    claims_per_10k_chars = 0.0 if not source.text else len(claims) * 10_000 / len(source.text)
    attempts = []
    for round_index, results in enumerate(all_attempt_results, start=1):
        for tile, result in zip(tiles, results):
            response = result["response"]
            attempts.append({
                "attempt": round_index, "retry": round_index == 2, "tile_index": tile.index,
                "resolved_model": response.model if response else None,
                "finish_reason": response.finish_reason if response else None,
                "n_raw_claims": result["n_raw"], "n_extracted": len(result["claims"]),
                **result.get("drop_counts", {}),
                "error": result["error"],
            })
    tile_provenance = []
    for tile, result in zip(tiles, tile_results):
        body = source.text[tile.start:tile.end]
        tile_provenance.append({
            "index": tile.index, "start": tile.start, "end": tile.end,
            "own_start": tile.own_start, "own_end": tile.own_end,
            "content_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "n_raw": result["n_raw"], "n_extracted": len(result["claims"]),
            **result.get("drop_counts", {}),
            "error": result["error"],
        })
    reason = ""
    if failures:
        tile, failure = failures[0]
        reason = f"tile {tile.index + 1}/{len(tiles)} failed: {failure['error']}"
    model = responses[0].model if responses else None
    prov = {
        "role": "claim_extractor", "model": model, "resolved_model": model,
        "prompt_version": P2_EXTRACTION_PROMPT_VERSION,
        "schema_version": P2_EXTRACTION_SCHEMA_VERSION,
        "in_tokens": sum(response.in_tokens for response in responses),
        "out_tokens": sum(response.out_tokens for response in responses),
        "cost_usd": round(sum(response.cost_usd for response in responses), 5),
        "cached": bool(responses) and all(response.cached for response in responses),
        "n_extracted": len(claims),
        "n_rejected_no_span": sum(result["n_raw"] - len(result["claims"])
                                  for result in tile_results),
        **{
            reason: sum(result.get("drop_counts", {}).get(reason, 0)
                        for result in tile_results)
            for reason in (
                "dropped_missing_field", "dropped_nonverbatim_span",
                "dropped_unlocatable_span", "dropped_out_of_own_tile",
            )
        },
        "input_chars": len(source.text), "total_input_chars": len(source.text),
        "source_char_coverage": coverage,
        "claims_per_10k_chars": claims_per_10k_chars,
        "n_tiles": len(tiles), "tiles": tile_provenance,
        "dedup_drops": dedup_drops, "deduped_against": dedup_drops,
        "empty_tile_fraction": empty_tile_fraction,
        "coverage_flag": len(tiles) > 3 and empty_tile_fraction > 0.60,
        "extraction_incomplete": bool(failures), "reason": reason or None,
        "attempts": attempts, "retry_on_zero": should_retry,
    }
    return claims, prov


def fallback_claims(source) -> tuple[list[Claim], dict]:
    """Offline path: try to import a hand-authored claims.py for this source.

    Used when no LLM API key is configured. The decision record carries
    `extracted_by: "manual-fallback"` so a hand-authored run is never mistaken
    for an LLM-driven one.
    """
    try:
        from . import claims as manual  # noqa: PLC0415
    except ImportError as e:
        return [], {"extracted_by": "manual-fallback", "error": str(e),
                    "n_extracted": 0}

    if manual.SOURCE_ID != source.source_id:
        return [], {"extracted_by": "manual-fallback",
                    "error": f"claims.py is for {manual.SOURCE_ID}, "
                             f"not {source.source_id}",
                    "n_extracted": 0}

    return list(manual.CLAIMS), {"extracted_by": "manual-fallback",
                                 "n_extracted": len(manual.CLAIMS)}


# --- P3: falsifiability classifier ------------------------------------------ #

P3_SYSTEM = (
    "You are a falsifiability classifier for a research pipeline. You decide "
    "whether a claim can be tested deterministically (via a backtest against "
    "data) or whether it is qualitative narrative that no historical data can "
    "falsify. Be strict: 'companies with strong management outperform' is "
    "qualitative-only. 'Daily |Δprob| in KXFED predicts 5-day-ahead BTC vol' "
    "is generated-module-testable. Never call anything testable that lacks a "
    "measurable outcome and a time horizon. Respond strictly in JSON."
)

P3_USER_TMPL = """Classify this claim:
{{
  "statement": "{statement}",
  "mechanism": "{mechanism}",
  "scope":    "{scope}",
  "horizon":  "{horizon}"
}}

Output JSON: {{"route": "deterministic-testable" | "generated-module-testable" |
"qualitative-only" | "unfalsifiable", "reason": str, "note": str}}
"""


_P3_TESTABILITY_AFFIRMATIONS = (
    # Keep these as affirmative signals, rather than treating every occurrence of
    # "test" or "data" as a contradiction.  The short negation window below
    # prevents e.g. "no measurable outcome" from routing a consistent kill to review.
    r"\bback\s*test(?:s|ed|ing)?\b",
    r"\bcan\s+be\s+(?:(?:unambiguously|clearly|directly)\s+)?"
    r"(?:test(?:ed|ing)?|evaluat(?:e|ed|ing)|confirm(?:ed|ation)?|"
    r"reject(?:ed|ion)?|falsif(?:ied|y|able))\b",
    r"\b(?:confirm(?:ed)?|reject(?:ed)?)\s+or\s+"
    r"(?:confirm(?:ed)?|reject(?:ed)?)\b",
    r"\b(?:is|are|remains?|becomes?)\s+(?:(?:a|an|the)\s+)?"
    r"(?:testable|falsifiable)\b",
    r"\b(?:testable|falsifiable)\s+"
    r"(?:claim|hypothesis|prediction|relationship|statement)\b",
    r"\b(?:testable|falsifiable)\b",
    r"\b(?:measurable|quantifiable)\s+outcome\b",
    r"\bhistorical\s+(?:data|observations|prices|returns)\b",
    r"\bregression\b",
    r"\bt\s*stat(?:istic)?\b",
    r"\bsharpe(?:\s+ratio)?\b",
    r"\bhypothesis\s+test(?:ing)?\b",
)
_P3_NEGATION_WORDS = frozenset({
    "no", "not", "never", "cannot", "without", "lack", "lacks", "lacking",
    "unable", "impossible", "unavailable", "insufficient", "nothing", "none",
    "zero", "absent", "missing",
})


def _p3_normalize_rationale(value) -> str:
    """Normalize punctuation so the P3 contradiction check is deterministic."""
    text = str(value or "").lower().replace("can't", "cannot")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def _p3_affirms_testability(text: str) -> bool:
    normalized = _p3_normalize_rationale(text)
    if not normalized:
        return False
    for pattern in _P3_TESTABILITY_AFFIRMATIONS:
        for match in re.finditer(pattern, normalized):
            before = normalized[:match.start()].split()[-5:]
            after = normalized[match.end():].split()[:5]
            if not any(word in _P3_NEGATION_WORDS for word in (*before, *after)):
                return True
    return False


def _p3_rationale_parts(result: dict) -> list[str]:
    return [
        str(result.get(field) or "")
        for field in ("note", "reason")
        if str(result.get(field) or "").strip()
    ]


def p3_is_internally_inconsistent(result: dict) -> bool:
    """Return whether a terminal P3 kill conflicts with its own rationale.

    This only recognizes affirmative testability language on an ``unfalsifiable``
    result.  A consistent qualitative/no-measurable-outcome rationale remains a
    terminal kill.
    """
    if not isinstance(result, dict) or result.get("route") != "unfalsifiable":
        return False
    return any(_p3_affirms_testability(part) for part in _p3_rationale_parts(result))


def p3_inconsistency_snippet(result: dict, max_chars: int = 240) -> str:
    """Return a short rationale excerpt suitable for the human-review record."""
    parts = _p3_rationale_parts(result) if isinstance(result, dict) else []
    for part in parts:
        for sentence in re.split(r"(?:[\r\n]+|(?<=[.!?])\s+)", part):
            sentence = _norm_ws(sentence)
            if sentence and _p3_affirms_testability(sentence):
                return sentence[:max_chars].rstrip() + ("…" if len(sentence) > max_chars else "")
    for part in parts:
        part = _norm_ws(part)
        if part:
            return part[:max_chars].rstrip() + ("…" if len(part) > max_chars else "")
    return "classifier rationale was empty"


def classify_claim(claim: Claim) -> dict:
    """Run the P3 LLM role; return route/reason/note dict."""
    user = P3_USER_TMPL.format(
        statement=claim.statement[:500],
        mechanism=(claim.mechanism or "")[:300],
        scope=(claim.scope or "")[:200],
        horizon=(claim.horizon or "")[:80],
    )
    parsed, resp = llm.call_json(
        "falsifiability_classifier",
        [{"role": "system", "content": P3_SYSTEM},
         {"role": "user",   "content": user}],
        temperature=0.0,
    )
    route = parsed.get("route", "unfalsifiable") if isinstance(parsed, dict) else "unfalsifiable"
    if route not in ("deterministic-testable", "generated-module-testable",
                     "qualitative-only", "unfalsifiable"):
        route = "unfalsifiable"
    return {
        "stage": "P3", "route": route, "killed": route == "unfalsifiable",
        "reason": "unfalsifiable" if route == "unfalsifiable" else None,
        "note": parsed.get("note", "") if isinstance(parsed, dict) else "",
        "_llm": {"model": resp.model, "cost_usd": round(resp.cost_usd, 5),
                 "cached": resp.cached},
    }


def classify_claim_stub(claim: Claim) -> dict:
    """Offline fallback: assume testable. Flags the assumption."""
    return {"stage": "P3", "route": "generated-module-testable", "killed": False,
            "reason": None,
            "note": "OFFLINE: LLM unavailable; assumed testable. Re-run with API key.",
            "_llm": {"model": "stub", "cost_usd": 0.0, "cached": False}}
