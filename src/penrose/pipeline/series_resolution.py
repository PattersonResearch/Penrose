"""Deterministic prose-to-series resolution helpers."""
from __future__ import annotations

import re

from .. import config
from ..data.contract import load_catalog_loader


_SERIES_DECISION_EXCLUSION_CUES = (
    "not part of the decision",
    "reported, not",
    "for reference",
    "benchmark",
    "control series",
    "control:",
    "comparison",
    "compared to",
    "baseline",
    "reference series",
    "context (",
    "descriptive only",
    "not a gate",
    "reported only",
    "informational",
    "for context",
    "as context",
    "contextual",
    "as reference",
    "we also report",
    "reported alongside",
    "illustrative",
)

_SERIES_RESOLVER_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "daily",
    "for",
    "from",
    "in",
    "index",
    "of",
    "on",
    "signal",
    "the",
    "to",
    "with",
}

_SINGLE_TOKEN_SERIES_GENERIC = {
    "abs",
    "change",
    "delta",
    "funding",
    "native",
    "perp",
    "price",
    "prices",
    "prob",
    "probability",
    "ret",
    "return",
    "returns",
    "rv",
    "signal",
    "spot",
    "vol",
    "volume",
}

_RELATION_TRAILING_CUES_RE = re.compile(
    r"\b(?:in[- ]sample|out[- ]of[- ]sample|oos|is|with|regression|beta|coefficient|"
    r"t[- ]?stat(?:istic)?|p\s*=|r\s*(?:\^2|2)|msfe|sharpe|information ratio)\b.*$",
    flags=re.IGNORECASE,
)
_HORIZON_PREFIX_RE = re.compile(
    r"^\s*(?:next\s+)?(?:\d+\s*[- ]?)?"
    r"(?:d|day|days|period|periods|week|weeks|month|months|quarter|quarters|year|years)?"
    r"\s*(?:ahead|forward|future)?\s*",
    flags=re.IGNORECASE,
)


# Full crypto asset names as written in claims -> the ticker the catalog uses. Applied only as an
# ADDITIVE expansion (the full word is kept too), so a claim saying "Chainlink"/"Bitcoin" can bind to
# link_/btc_ series whose ticker is not a prefix of the full name. Deterministic; no model.
_ASSET_SYNONYMS = {
    "bitcoin": "btc", "ethereum": "eth", "solana": "sol", "ripple": "xrp",
    "dogecoin": "doge", "cardano": "ada", "chainlink": "link", "binance": "bnb",
    "polkadot": "dot", "avalanche": "avax", "litecoin": "ltc", "polygon": "matic",
}


def _series_resolver_tokens(text: str) -> list[str]:
    out: list[str] = []
    for tok in re.split(r"[^a-z0-9]+", str(text or "").lower()):
        if not tok or tok in _SERIES_RESOLVER_STOPWORDS:
            continue
        out.append(tok)
        syn = _ASSET_SYNONYMS.get(tok)
        if syn and syn not in out:
            out.append(syn)
    return out


def _prefix_token_match(a: str, b: str) -> bool:
    return len(a) >= 3 and len(b) >= 3 and (a.startswith(b) or b.startswith(a))


def _single_content_token_binding_allowed(name_tokens: list[str], score: float) -> bool:
    if len(name_tokens) != 1 or score != 1.0:
        return False
    token = name_tokens[0]
    return len(token) >= 3 and token not in _SINGLE_TOKEN_SERIES_GENERIC


def resolve_series_from_prose(description: str, catalog_names: list[str]) -> dict | None:
    """Resolve prose to a catalog series by deterministic prefix-token coverage."""
    desc_tokens = _series_resolver_tokens(description)
    if not desc_tokens:
        return None
    best: tuple[float, int, str, list[tuple[str, str]], list[str]] | None = None
    for raw_name in sorted(str(n) for n in catalog_names if str(n or "").strip()):
        name_tokens = _series_resolver_tokens(raw_name)
        if not name_tokens:
            continue
        matches: list[tuple[str, str]] = []
        used_desc: set[int] = set()
        for name_tok in name_tokens:
            for idx, desc_tok in enumerate(desc_tokens):
                if idx in used_desc:
                    continue
                if _prefix_token_match(name_tok, desc_tok):
                    used_desc.add(idx)
                    matches.append((name_tok, desc_tok))
                    break
        score = len(matches) / float(len(name_tokens))
        matched_name = {name_tok for name_tok, _ in matches}
        unmatched_name = [tok for tok in name_tokens if tok not in matched_name]
        candidate = (score, len({d for _, d in matches}), raw_name, matches, unmatched_name)
        if best is None or candidate > best:
            best = candidate
    if best is None:
        return None
    score, matched_desc_count, series, matches, unmatched_name = best
    name_tokens = _series_resolver_tokens(series)
    if score < 0.5 or (
        matched_desc_count < 2
        and not _single_content_token_binding_allowed(name_tokens, score)
    ):
        return None
    matched_tokens = [
        name_tok if name_tok == desc_tok else f"{name_tok}~{desc_tok}"
        for name_tok, desc_tok in matches
    ]
    full_coverage = not unmatched_name
    return {
        "series": series,
        "score": float(score),
        "matched_tokens": matched_tokens,
        "full_coverage": full_coverage,
        "unmatched_name_tokens": unmatched_name,
        "why": (
            f"matched {series} by prefix-token coverage "
            f"({len(matches)}/{len(name_tokens)}): "
            + ", ".join(matched_tokens)
            + ("" if full_coverage else "; unmatched name tokens: " + ", ".join(unmatched_name))
        ),
    }


def _resolve_signal_alias_from_prose(description: str, catalog_names: list[str]) -> dict | None:
    """Resolve terse '<entity> signal' prose to a unique abs-prob-change catalog signal."""
    raw = str(description or "").lower()
    if "signal" not in raw:
        return None
    desc_tokens = _series_resolver_tokens(description)
    if not desc_tokens:
        return None
    candidates = []
    for name in sorted(str(n) for n in catalog_names if str(n or "").strip()):
        name_tokens = _series_resolver_tokens(name)
        if not {"abs", "prob", "change"}.issubset(set(name_tokens)):
            continue
        entity_hits = [
            tok for tok in desc_tokens
            if any(_prefix_token_match(tok, name_tok) for name_tok in name_tokens)
        ]
        if entity_hits:
            candidates.append((name, entity_hits[0]))
    if len(candidates) != 1:
        return None
    series, entity = candidates[0]
    matched_tokens = [entity, "abs~signal", "prob~signal", "change~signal"]
    return {
        "series": series,
        "score": 1.0,
        "matched_tokens": matched_tokens,
        "full_coverage": True,
        "unmatched_name_tokens": [],
        "why": (
            f"matched unique abs_prob_change catalog signal {series} from terse "
            f"signal phrase: " + ", ".join(matched_tokens)
        ),
    }


def _resolve_spot_alias_from_prose(description: str, catalog_names: list[str]) -> dict | None:
    """Resolve terse asset prose such as 'Solana' to a unique '<asset>_spot_daily' series."""
    desc_tokens = _series_resolver_tokens(description)
    if not desc_tokens:
        return None
    candidates = []
    for name in sorted(str(n) for n in catalog_names if str(n or "").strip()):
        name_tokens = _series_resolver_tokens(name)
        if "spot" not in name_tokens:
            continue
        entity_hits = [
            tok for tok in desc_tokens
            if any(
                name_tok != "spot" and _prefix_token_match(tok, name_tok)
                for name_tok in name_tokens
            )
        ]
        if entity_hits:
            candidates.append((name, entity_hits[0]))
    if not candidates:
        return None
    # Disambiguate multiple spot variants for the SAME asset (e.g. sol_spot_daily / sol_okx_spot_daily /
    # price.sol_usd_spot_daily). Bail only when candidates span DIFFERENT asset tickers (genuinely
    # ambiguous); otherwise prefer the canonical bare "<ticker>_spot_daily" (no dotted namespace, no
    # exchange qualifier, shortest).
    def _spot_ticker(name: str) -> str | None:
        toks = [t for t in _series_resolver_tokens(name)
                if t not in ("spot", "daily", "usd", "price")]
        return toks[0] if toks else None
    tickers = {_spot_ticker(n) for n, _ in candidates}
    tickers.discard(None)
    if len(tickers) != 1:
        return None
    def _canonical_rank(item: tuple[str, str]) -> tuple[int, int]:
        name = item[0]
        canonical = ("." not in name) and name.endswith("_spot_daily")
        return (0 if canonical else 1, len(name))
    series, entity = min(candidates, key=_canonical_rank)
    name_entity = next(
        (tok for tok in _series_resolver_tokens(series) if tok != "spot"),
        entity,
    )
    matched_tokens = [
        name_entity if name_entity == entity else f"{name_entity}~{entity}",
        "spot~asset",
    ]
    return {
        "series": series,
        "score": 1.0,
        "matched_tokens": matched_tokens,
        "full_coverage": True,
        "unmatched_name_tokens": [],
        "why": (
            f"matched unique spot catalog series {series} from asset phrase: "
            + ", ".join(matched_tokens)
        ),
    }


def _horizon_to_int_for_spec(value: int | str) -> int:
    if isinstance(value, int):
        return max(1, value)
    m = re.search(r"\d+", str(value or ""))
    return max(1, int(m.group(0))) if m else 1


def _trim_series_phrase(text: str) -> str:
    # Keep commas: a series is often named in an appositive clause ("the inflation channel, measured by
    # CPI repricing on KXCPI contracts") whose identifying tokens sit AFTER the comma. Truncating at the
    # comma dropped them and left an unresolvable head. The resolver scores by token coverage (extra words
    # are harmless) and BIND-1's measurement-conflict gate guards against a wrong bind, so keeping the full
    # clause up to sentence-ending punctuation is safe and recovers paraphrase predictors.
    phrase = re.split(r"[.;:()\[\]\n]", str(text or ""), maxsplit=1)[0]
    phrase = _RELATION_TRAILING_CUES_RE.sub("", phrase)
    phrase = re.sub(
        r"\b(?:for|over|at)\s+(?:the\s+)?(?:next\s+)?\d+\s*[- ]?"
        r"(?:d|day|days|period|periods|week|weeks|month|months|quarter|quarters|year|years)"
        r"(?:\s+(?:horizon|ahead|forward|future))?\b",
        "",
        phrase,
        flags=re.IGNORECASE,
    )
    phrase = _HORIZON_PREFIX_RE.sub("", phrase)
    return " ".join(phrase.split()).strip(" -")


def _derived_base_phrase(description: str, match: re.Match) -> str:
    before = _trim_series_phrase(description[:match.start()])
    after = _trim_series_phrase(description[match.end():])
    m = re.match(r"^\s*(?:of|for|on|in)\s+(.+)$", after, flags=re.IGNORECASE)
    if m:
        return _trim_series_phrase(m.group(1))
    if before:
        return before
    return after


def resolve_derived_series(description: str, catalog_names: list[str],
                           horizon: int | str) -> dict | None:
    """Resolve prose describing a deterministic derived series."""
    text = str(description or "")
    horizon_int = _horizon_to_int_for_spec(horizon)
    for transform, pattern in (
        ("realized_vol", r"\b(?:realized\s+vol(?:atility)?|rv)\b"),
        ("log_returns", r"\blog\s+returns?\b"),
        ("returns", r"\breturns?\b"),
    ):
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if not m:
            continue
        base_phrase = _derived_base_phrase(text, m)
        base = (
            resolve_series_from_prose(base_phrase, catalog_names)
            or _resolve_spot_alias_from_prose(base_phrase, catalog_names)
        )
        if base is None:
            continue
        out = {
            "kind": "derived_series",
            "transform": transform,
            "base_series": base["series"],
            "why": f"{transform} derived from {base['series']}; {base['why']}",
            "base_resolution": base,
            "full_coverage": bool(base.get("full_coverage")),
            "unmatched_name_tokens": list(base.get("unmatched_name_tokens") or []),
        }
        if transform == "realized_vol":
            out["window"] = horizon_int
            out["horizon_encoded"] = True
        return out
    return None


def _series_text_units(text: str) -> list[str]:
    """Text units for the decision-exclusion scan. Split on BLANK-line paragraph
    boundaries and JOIN soft-wrapped lines within each paragraph first, so a cue like
    "Context (reported, not part of the decision):" stays attached to the series names
    that wrap onto the following physical line(s). Emit each joined paragraph AND its
    sentences, so a series named in a context paragraph/sentence is correctly excluded."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text or ""):
        joined = " ".join(para.split())     # collapse soft wraps + whitespace
        if not joined:
            continue
        units.append(joined)
        units.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", joined) if s.strip())
    return units


def _declared_series_from_text(claim: Claim, source: IngestedSource | None = None) -> list[str]:
    """Deterministically pull any catalog series names that literally appear in the
    claim/source text, excluding names that appear only in context/reference units.
    No invention, no LLM: a name is included only if it is BOTH a real catalog series
    AND already named by the claim/source -- the same discipline as the #5a
    catalog-vocabulary guard, applied without a model in the loop. Fail-open to [] on
    any catalog error."""
    try:
        catalog = load_catalog_loader(config.DATA_DIR)
        names = list(catalog.available()) if hasattr(catalog, "available") else []
    except Exception:  # noqa: BLE001
        return []
    text = "\n".join([
        getattr(claim, "statement", "") or "",
        getattr(claim, "mechanism", "") or "",
        getattr(claim, "source_span", "") or "",
        getattr(claim, "claimed_metric_quote", "") or "",
        getattr(source, "text", "") if source is not None else "",
    ])
    matched = set()
    for unit in _series_text_units(text):
        lowered = unit.lower()
        if any(cue in lowered for cue in _SERIES_DECISION_EXCLUSION_CUES):
            continue
        matched.update(
            n for n in names
            if n and re.search(rf"(?<![A-Za-z0-9_]){re.escape(n)}(?![A-Za-z0-9_])", unit)
        )
    return sorted(matched)


def _literal_series_in_text(text: str, catalog_names: list[str]) -> str:
    for name in sorted(catalog_names):
        if name and re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text):
            return name
    return ""
