"""Corpus-grounded candidate-family generation.

This is a source adapter around the existing Referee. It preregisters the complete emitted
population and runs discovery with the production holdout physically read-only.
"""
from __future__ import annotations

import ast
import hashlib
import json
import uuid
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, config, constraint_ledger, llm, storage
from .audit import config_fingerprint
from .brain import Claim
from .corpus import build_files, node_maturity
from .generation_quarantine import assert_generation_inputs_quarantined
from .runtime import RuntimeContext
from .dream import (_append_run_manifest, _call_generation_json,
                    _create_run_manifest, _generation_operation_target,
                    _load_run_manifest, _recoverable_unregistered_root,
                    _read_jsonl, _read_run_bytes, _read_run_json, _run_artifact_exists,
                    _snapshot_hash, _validate_run_id, _write_immutable,
                    capability_manifest, record_candidates, register_search)
from .pipeline import formulaic_signal
from .pipeline import confirmation_eval

_SYSTEM = """You synthesize candidate quantitative-research families from a leveled corpus.
You propose; you never certify. Ground every component in supplied node ids and boundaries.
Every supplied node is labeled with maturity. Prioritize established nodes over provisional
nodes, and provisional nodes over seeds. A seed is low-confidence inspiration that must be
independently re-tested; never present or treat a seed as established fact. Preserve the exact
source node ids in inspired_by so maturity and provenance can be attached deterministically.
Return the complete requested population as strict JSON. Never use or request confirmation data.
Each candidate must keep the prose fields and also include a structured, buildable spec object.
The spec is the EXECUTABLE contract -- the referee runs it EXACTLY as declared, nothing more: a
literal DSL formula, an exact traded series, and a position map, always held one-bar-lagged. It
does not support conditioning/regime rules, custom entry/exit logic, parameter grids, or any
holding horizon other than one bar -- do not include those fields; a candidate that claims them
anyway will not be admitted.
- signal: a formulaic_signal DSL formula using ONLY the operators and capability series names below.
  Do not invent operators and do not use generic names such as close/open/price unless those exact
  names appear in the supplied capability series list. Window arguments are positive integer literals.
- trade_series: the exact capability series name whose returns are traded.
- position_map: either "sign" or "zscore_clip".
- expected_direction: the expected sign of mean_net_return, exactly "positive" or "negative".
  Use "two_sided" only when the original hypothesis is explicitly two-sided. Never infer this
  field from discovery results."""

_USER = """Create exactly {n} distinct candidate strategy families from these maturity-labeled
corpus nodes. The nodes are confidence-ordered established, then provisional, then seed; within
each tier, cost-feasibility estimates are down-ranked. Seeds are low-confidence inspiration only
and every proposal must be independently re-tested through the full referee pipeline:
{corpus}

Capabilities:
{capabilities}

Allowed capability series names:
{capability_series}

Use ONLY the allowed capability series names as identifiers in spec.signal and spec.trade_series.
Allowed formulaic_signal DSL operators:
- returns(series,n): log return over n bars
- price(series): identity for a price series
- funding(series): identity for a funding or carry series
- rolling_sum(series,n), rolling_mean(series,n), rolling_std(series,n)
- sign(x)
- lag(series,n), delta(series,n), zscore(series,n)
- binary operators + - * / and unary -

Worked DSL example:
{{
  "signal": "zscore(funding_btc, 20) - rolling_mean(funding_btc, 60)",
  "trade_series": "btc_perp_close_daily_5y",
  "position_map": "zscore_clip"
}}

Return {{"candidates":[{{"statement":"falsifiable claim","mechanism":"tentative mechanism",
"scope":"market/universe","horizon":"measurable horizon","strategy_class":"class",
"candidate_class":"testable_now|testable_with_new_module|requires_data_acquisition|conceptual_only",
"required_series":[],"inspired_by":["node ids"],"boundaries":[],"falsifier":"specific rejection",
"spec":{{"signal":"formulaic_signal DSL over allowed series","trade_series":"allowed_series_name",
"position_map":"sign|zscore_clip","expected_direction":"positive|negative|two_sided"}}}}]}}.

Preregistered generation seed (do not vary how you interpret this task because of it; it exists
only to keep independently-run batches distinguishable): {seed}"""

_REQUIRED_SPEC_FIELDS = ("signal", "trade_series", "position_map")
# UNSUPPORTED_SEMANTICS_FIELDS: structured spec fields the DSL executor (pipeline/formulaic_signal.py
# ::run) cannot honor -- it always trades one-bar-lagged sign(signal)/zscore_clip(signal) exposure to
# trade_series, nothing else. A (non-legacy) candidate that carries non-empty content in any of these
# is claiming behavior the referee cannot faithfully execute, not merely omitting an optional field.
UNSUPPORTED_SEMANTICS_FIELDS = ("params", "param_grid", "conditioning")
_LEGACY_REQUIRED_SPEC_FIELDS = ("signal", "params", "param_grid", "entry_exit", "horizon")
_LEGACY_FUNC_ALIASES = {
    "ma": "rolling_mean",
    "sma": "rolling_mean",
    "sum": "rolling_sum",
    "std": "rolling_std",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_INTAKE_LEVELS = frozenset({
    "observation", "specific_claim", "family_principle", "cross_family_mechanism",
})
_MATURITY_RANK = {"established": 0, "provisional": 1, "seed": 2}


def _family_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _node_families(node: dict) -> list[object]:
    values = node.get("families")
    if not isinstance(values, (list, tuple, set)):
        values = [node.get("family")]
    families = [value for value in values if value not in (None, "")]
    if not families:
        provenance = node.get("data_provenance")
        if isinstance(provenance, dict):
            value = provenance.get("strategy_family") or provenance.get("family")
            if value not in (None, ""):
                families.append(value)
    return sorted(families, key=_family_key)


def _support_count(node: dict) -> int:
    default = 1 if node.get("level") == "observation" else 0
    try:
        return int(node.get("support_count", default))
    except (TypeError, ValueError):
        return default


def _inputs(graph: dict, *, constraint_path: Path | str | None = None) -> dict:
    """Select generation-only corpus inputs without changing corpus certification.

    Measured cost infeasibility is a hard screen. Estimated infeasibility is retained but sorted
    behind otherwise-equivalent nodes. Maturity remains the primary confidence ordering.
    """
    if constraint_path is None:
        constraints = constraint_ledger.read_effective()
    else:
        constraints = constraint_ledger.read_effective(constraint_path)
    constraints_by_family: dict[str, list[dict]] = {}
    for entry in constraints:
        constraints_by_family.setdefault(_family_key(entry.get("family")), []).append(entry)

    nodes, screened = [], []
    for raw_node in graph.get("nodes", []):
        if not isinstance(raw_node, dict) or raw_node.get("level") not in _INTAKE_LEVELS:
            continue
        node = deepcopy(raw_node)
        node["maturity"] = node_maturity(node.get("level"), _support_count(node))
        matched = [
            entry
            for family in _node_families(node)
            for entry in constraints_by_family.get(_family_key(family), [])
        ]
        measured = [entry for entry in matched if entry.get("basis") == "measured"]
        if measured:
            screened.append({
                "node_id": node.get("node_id"),
                "reason": "measured_cost_infeasibility",
                "families": _node_families(node),
            })
            continue
        estimated = [entry for entry in matched if entry.get("basis") == "estimated"]
        if estimated:
            node["generation_feasibility"] = {
                "cost_infeasibility": "estimated",
                "disposition": "down_ranked",
                "families": _node_families(node),
            }
        nodes.append(node)

    def order_key(node: dict) -> tuple:
        maturity = str(node.get("maturity") or "seed")
        estimated = bool(node.get("generation_feasibility"))
        try:
            confidence = float(node.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        return (_MATURITY_RANK.get(maturity, 3), estimated, -confidence,
                -_support_count(node), str(node.get("node_id") or ""))

    nodes.sort(key=order_key)
    screened.sort(key=lambda row: str(row.get("node_id") or ""))
    grounding = graph.get("generation_grounding")
    snapshot_input: object = nodes
    if isinstance(grounding, dict):
        snapshot_input = {"nodes": nodes, "generation_grounding": grounding}
    out = {
        "nodes": nodes,
        "screened_nodes": screened,
        "snapshot_hash": _snapshot_hash(snapshot_input),
    }
    if isinstance(grounding, dict):
        out["generation_grounding"] = dict(grounding)
    return out


def _capability_series_names(capabilities: object) -> set[str]:
    if not isinstance(capabilities, dict):
        return set()
    raw = capabilities.get("series")
    if isinstance(raw, dict):
        return {str(k) for k in raw if str(k).strip()}
    if isinstance(raw, (list, tuple, set)):
        return {
            str(x.get("name")) if isinstance(x, dict) else str(x)
            for x in raw
            if (isinstance(x, dict) and str(x.get("name") or "").strip())
            or (not isinstance(x, dict) and str(x).strip())
        }
    return set()


_REPAIR_KINDS = frozenset({
    "series_name_normalize", "series_alias_resolve", "schema_whitespace",
    "schema_default_fill", "schema_shape_coerce",
})


def _capability_catalog_ready(capabilities: object) -> bool:
    """Whether the loaded snapshot is safe to use for mechanical repair."""
    if not isinstance(capabilities, dict) or not _capability_series_names(capabilities):
        return False
    if "catalog_available" in capabilities:
        return capabilities.get("catalog_available") is True
    # Preserve the older test/fixture envelope where a non-empty series mapping was the
    # capability snapshot itself. An explicitly unavailable catalog always fails closed.
    return True


def _normalized_series_name(value: object) -> str:
    """Normalize only case and whitespace; deliberately do not fuzzy-match identifiers."""
    return " ".join(str(value).strip().split()).casefold()


def _capability_aliases(capabilities: object, names: set[str]) -> dict[str, set[str]]:
    """Read declared alias -> canonical mappings from the loaded capability envelope.

    The production manifest currently carries ``alias_of`` on a series descriptor. The
    additional small shapes below let callers pass an already-loaded alias layer directly,
    without consulting a different catalog or inventing an alias from the candidate text.
    """
    if not isinstance(capabilities, dict):
        return {}
    aliases: dict[str, set[str]] = {}

    def add(alias: object, target: object) -> None:
        if not isinstance(alias, str) or not isinstance(target, str):
            return
        alias = alias.strip()
        target = target.strip()
        if alias and target in names:
            aliases.setdefault(alias, set()).add(target)

    def add_alias_values(values: object, target: object) -> None:
        if isinstance(values, str):
            add(values, target)
        elif isinstance(values, (list, tuple, set)):
            for value in sorted(values, key=str):
                add(value, target)

    series = capabilities.get("series")
    if isinstance(series, dict):
        for name, descriptor in series.items():
            if not isinstance(descriptor, dict):
                continue
            add(name, descriptor.get("alias_of"))
            for key in ("alias", "aliases", "alias_names"):
                add_alias_values(descriptor.get(key), name)
    elif isinstance(series, (list, tuple, set)):
        for descriptor in series:
            if not isinstance(descriptor, dict):
                continue
            name = descriptor.get("name")
            add(name, descriptor.get("alias_of"))
            for key in ("alias", "aliases", "alias_names"):
                add_alias_values(descriptor.get(key), name)

    def read_layer(layer: object) -> None:
        if isinstance(layer, dict):
            for alias, target in layer.items():
                if isinstance(target, str):
                    add(alias, target)
                elif isinstance(target, dict):
                    resolved = (target.get("target") or target.get("canonical")
                                or target.get("series") or target.get("alias_of"))
                    add(alias, resolved)
                    add_alias_values(target.get("aliases"), alias)
                elif isinstance(target, (list, tuple, set)):
                    values = sorted(target, key=str)
                    if alias in names:
                        add_alias_values(values, alias)
                    else:
                        for value in values:
                            add(alias, value)
        elif isinstance(layer, (list, tuple, set)):
            for entry in layer:
                if not isinstance(entry, dict):
                    continue
                alias = entry.get("alias") or entry.get("name") or entry.get("key")
                target = (entry.get("target") or entry.get("canonical")
                          or entry.get("series") or entry.get("alias_of"))
                add(alias, target)

    for key in ("aliases", "alias_layer", "catalog_aliases"):
        read_layer(capabilities.get(key))
    return aliases


def _resolve_capability_name(name: object, capabilities: object) -> tuple[str | None, str | None]:
    """Resolve one name by exact/case-whitespace match or a declared alias only."""
    if not isinstance(name, str) or not _capability_catalog_ready(capabilities):
        return None, None
    names = _capability_series_names(capabilities)
    if name in names:
        return name, None
    target = _normalized_series_name(name)
    direct = sorted(candidate for candidate in names
                    if _normalized_series_name(candidate) == target)
    if len(direct) == 1:
        return direct[0], "series_name_normalize"
    if len(direct) > 1:
        return None, None

    alias_layer = _capability_aliases(capabilities, names)
    alias_hits = sorted(alias for alias in alias_layer
                        if _normalized_series_name(alias) == target)
    alias_targets = sorted({target_name for alias in alias_hits
                            for target_name in alias_layer.get(alias, set())})
    if len(alias_hits) == 1 and len(alias_targets) == 1:
        return alias_targets[0], "series_alias_resolve"
    # Multiple aliases, or aliases pointing at multiple catalog series, are ambiguous.
    return None, None


def _present(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def _is_legacy_spec(spec: dict) -> bool:
    if str(spec.get("trade_series") or "").strip():
        return False
    series = spec.get("series")
    return isinstance(series, list) and bool(series)


def _legacy_signal_to_dsl(signal: str, params: dict) -> str:
    numeric = {
        str(k): v for k, v in (params or {}).items()
        if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
    }

    class _LegacyRewriter(ast.NodeTransformer):
        def visit_Call(self, node):  # noqa: N802 - ast API
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id in _LEGACY_FUNC_ALIASES:
                node.func.id = _LEGACY_FUNC_ALIASES[node.func.id]
            return node

        def visit_Name(self, node):  # noqa: N802 - ast API
            if node.id in numeric:
                return ast.copy_location(ast.Constant(value=numeric[node.id]), node)
            return node

    try:
        tree = ast.parse(str(signal or "").strip(), mode="eval")
        tree = _LegacyRewriter().visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    except Exception:  # noqa: BLE001
        return signal


def _dsl_values(spec: dict, capabilities: object | None) -> tuple[str, str, str]:
    signal = str(spec.get("signal") or "").strip()
    trade_series = str(spec.get("trade_series") or "").strip()
    position_map = str(spec.get("position_map") or "").strip().lower()

    # Backward-compatible migration for pre-DSL fixtures:
    # convert `series[0]` into trade_series and inline numeric param names into DSL literals.
    if _is_legacy_spec(spec):
        series = spec.get("series")
        if isinstance(series, list) and series and isinstance(series[0], str):
            trade_series = series[0].strip()
        if not position_map:
            position_map = "sign"
        signal = _legacy_signal_to_dsl(signal, spec.get("params") if isinstance(spec, dict) else {})
    return signal, trade_series, position_map


def _formulaic_spec_from_candidate(
    item: dict, claim_id: str, run_id: str, capabilities: object | None = None
) -> dict:
    spec = item.get("spec") if isinstance(item.get("spec"), dict) else {}
    signal, trade_series, position_map = _dsl_values(spec, capabilities)
    names = formulaic_signal.referenced_names(signal)
    inputs = sorted(names | {trade_series})
    # W4 (learning-integrity work order): NO params/param_grid passthrough. The executor
    # (pipeline/formulaic_signal.py::run) never reads either field -- it runs exactly the parsed
    # signal AST, nothing else -- so a non-empty grid here used to be charged to deflation as a
    # robustness experiment that never actually ran, and nothing ever executed the declared
    # params either. Unconditionally empty for every admitted candidate (a non-legacy candidate
    # that DID declare a non-empty params/param_grid was already refused admission by
    # _reconstructability's unsupported_semantics check before reaching this function; a legacy
    # candidate may still legitimately carry them for its own required-fields validation, but the
    # EXECUTED spec emitted here is never charged for a grid search that will not run either way).
    pipeline_spec = {
        "module_id": f"auto_{claim_id}",
        "version": 0,
        "status": "spec-only",
        "strategy_class": str(item.get("strategy_class") or "synthesized-family"),
        "claim_type": "formulaic_signal",
        "source": run_id,
        "claim_statement": str(item.get("statement") or ""),
        "claim_translation": (
            "Synthesized formulaic_signal candidate: parse the declared DSL signal, map it "
            "to exposure with position_map, and apply one-bar-lagged exposure to trade_series returns."
        ),
        "signal": signal,
        "trade_series": trade_series,
        "position_map": position_map,
        "inputs": inputs,
        "grid": {},
        "param_grid": {},
        "params": {},
        "binding_provenance": {
            "synthesis_run_id": run_id,
            "signal_names": sorted(names),
            "trade_series": {"series": trade_series, "confirmed": True},
        },
        "unknowns": [],
        "implementation_notes": (
            "Deterministic trusted formulaic_signal executor. No generated Python module; "
            "executor applies structural one-bar lag and production verdict gates."
        ),
        "_llm_mode": "synthesized-formulaic-signal",
    }
    # A formulaic_signal strategy claim's null is definitionally "the strategy earns a
    # positive net return", so an OMITTED confirmation direction is frozen as the canonical
    # "positive" default at generation. This is a generation-time canonical default, NOT
    # confirm-time inference from discovery/reserve results; a post-hoc flip is still caught
    # as divergence. An EXPLICIT value is passed through verbatim and validated downstream by
    # confirmation_eval.canonical_expected_direction, which fails closed (refuses) on any
    # non-canonical string -- we never silently reinterpret a malformed direction.
    declared_direction = spec.get("expected_direction")
    pipeline_spec["confirmation_expected_direction"] = (
        "positive" if declared_direction is None else declared_direction
    )
    return pipeline_spec


def _formulaic_source_span(statement: str, spec: dict | None) -> str:
    if not isinstance(spec, dict):
        return statement
    return "\n".join([
        statement,
        f"signal: {str(spec.get('signal') or '').strip()}",
        f"trade_series: {str(spec.get('trade_series') or '').strip()}",
        f"position_map: {str(spec.get('position_map') or '').strip().lower()}",
    ]).strip()


def _reconstructability(item: dict, capabilities: object | None) -> tuple[bool, str]:
    spec = item.get("spec")
    if not isinstance(spec, dict):
        return False, "missing spec"

    legacy_spec = _is_legacy_spec(spec)
    required_fields = _LEGACY_REQUIRED_SPEC_FIELDS if legacy_spec else _REQUIRED_SPEC_FIELDS
    for field in required_fields:
        if not _present(spec.get(field)):
            return False, f"missing spec.{field}"

    signal, trade_series, position_map = _dsl_values(spec, capabilities)
    if not signal:
        return False, "spec.signal must be a non-empty string"

    if not trade_series:
        return False, "spec.trade_series must be a non-empty capability series name"

    if position_map not in {"sign", "zscore_clip"}:
        return False, "spec.position_map must be sign or zscore_clip"

    if legacy_spec:
        # Backward-compatible migration path only (pre-DSL test fixtures, see _is_legacy_spec's
        # docstring) -- params/param_grid are REQUIRED and validated exactly as before this work
        # order; unaffected by the W4 executable-contract narrowing in the else branch below.
        params = spec.get("params")
        # N-1(c): param VALUES must be numeric, not just the keys — a non-numeric/None value breaks code-gen.
        if not isinstance(params, dict) or not params or not all(
            isinstance(k, str) and k.strip()
            and isinstance(v, (int, float)) and not isinstance(v, bool)
            for k, v in params.items()
        ):
            return False, "spec.params must map named params to numeric values"

        param_grid = spec.get("param_grid")
        if not isinstance(param_grid, dict) or not all(
            isinstance(k, str) and k.strip()
            and isinstance(v, (list, tuple, set)) and _present(v)
            for k, v in param_grid.items()
        ):
            return False, "spec.param_grid must be an object with non-empty ranges"
        # N-1(d): the grid may only vary DECLARED params — gridding an undeclared param while pinning the
        # real one to a single tuned point defeats the from-priors-grid promise (and feeds #58 a bad grid).
        if not set(param_grid) <= set(params):
            return False, "spec.param_grid grids a param not declared in spec.params"
        # Audit T-2: the legacy migration path inlines params as literal constants (a single
        # deterministic signal) so declared params/param_grid are executable there -- but
        # CONDITIONING is not executable on ANY path. Refuse it here too, so legacy-shaped
        # candidates cannot smuggle in the one semantic the modern gate exists to refuse.
        if _present(spec.get("conditioning")):
            return False, "unsupported_semantics: conditioning"
    else:
        # W4 (learning-integrity work order): the executor (pipeline/formulaic_signal.py::run)
        # honors ONLY signal/trade_series/position_map, always one-bar-lagged sign/zscore_clip
        # exposure. A candidate that ALSO declares non-empty params/param_grid/conditioning is
        # claiming behavior the referee cannot faithfully execute -- a declared grid used to be
        # charged to deflation as a robustness experiment that never actually ran. Reject
        # explicitly (naming exactly what) rather than silently drop it; it stays archived in the
        # raw/normalized record as today (charged to the generation budget), just never admitted.
        # Audit T-2: match keys case-insensitively -- `Params`/`PARAM_GRID` must refuse, not
        # silently drop (the emitted spec would blank them either way, but a candidate that
        # DECLARED them claimed semantics the executor will not honor).
        lowered = {str(k).lower(): v for k, v in spec.items()}
        unsupported = [f for f in UNSUPPORTED_SEMANTICS_FIELDS if _present(lowered.get(f))]
        if unsupported:
            return False, f"unsupported_semantics: {', '.join(unsupported)}"

    try:
        tree, signal_names = formulaic_signal.parse_formula(signal)
        formulaic_signal.validate_signal(signal)
    except formulaic_signal.FormulaicSignalError as exc:
        return False, f"signal not valid DSL: {exc}"
    if isinstance(tree.body, (ast.Name, ast.Constant)):
        return False, "spec.signal is a bare identifier/constant, not an operation on the series"
    # S72-1: a constant-only signal (e.g. zscore(1,20), sign(5)) parses + passes arity but references NO
    # series, so it is not executable (the DSL operators require a series argument). Require >=1 series.
    if not signal_names:
        return False, "spec.signal must reference at least one capability series (constant-only is not executable)"

    if legacy_spec:
        series = spec.get("series")
        declared_series = {str(x).strip() for x in series if isinstance(x, str) and x.strip()}
        undeclared = sorted(signal_names - declared_series)
        if undeclared:
            return False, f"undeclared signal identifier: {undeclared[0]}"

    # S72-3: capability resolution is fail-closed. Without a readable, non-empty runtime snapshot,
    # the referee cannot verify that a generated series exists, so the candidate stays archived but
    # cannot enter the falsification pipeline.
    allowed_series = _capability_series_names(capabilities)
    if isinstance(capabilities, dict) and "catalog_available" not in capabilities:
        # Legacy unit callers supplied only a non-empty series envelope; retain that compatible
        # interpretation while empty/malformed capability envelopes remain fail-closed.
        catalog_available = bool(allowed_series)
    else:
        catalog_available = isinstance(capabilities, dict) and capabilities.get(
            "catalog_available") is True
    referenced_series = sorted(signal_names | {trade_series})
    if not catalog_available or not allowed_series:
        return False, (
            "capabilities_unavailable: cannot verify series "
            f"{', '.join(referenced_series)} exist"
        )

    unknown = sorted(set(referenced_series) - allowed_series)
    if unknown:
        return False, f"unknown series: {', '.join(unknown[:5])}"

    return True, ""


def _repairable_reconstructability_reason(spec: object, reason: str) -> bool:
    """Keep repair scoped to form and capability-name failures."""
    if not isinstance(spec, dict) or not reason:
        return False
    legacyish = _is_legacy_spec(spec) or (
        not str(spec.get("trade_series") or "").strip()
        and isinstance(spec.get("series"), str)
        and any(field in spec for field in ("params", "param_grid", "entry_exit", "horizon")))
    if not legacyish:
        lowered = {str(key).lower(): value for key, value in spec.items()}
        if any(_present(lowered.get(field)) for field in UNSUPPORTED_SEMANTICS_FIELDS):
            return False
    if reason.startswith("unknown series:"):
        return True
    if reason == "missing spec.position_map":
        return True
    if reason.startswith("spec.signal must"):
        value = spec.get("signal")
        return isinstance(value, list) and len(value) == 1
    if reason.startswith("spec.trade_series must"):
        value = spec.get("trade_series")
        return isinstance(value, list) and len(value) == 1
    if reason == "missing spec.trade_series":
        value = spec.get("series")
        return (isinstance(value, str) and bool(value.strip())
                and any(field in spec for field in ("params", "param_grid", "entry_exit", "horizon")))
    if reason.startswith("spec.position_map must"):
        value = spec.get("position_map")
        return isinstance(value, list) and len(value) == 1
    if reason.startswith("signal not valid DSL:"):
        value = spec.get("signal")
        return isinstance(value, list) and len(value) == 1
    return False


def _repair_record(attempt: int, kind: str, field: str, before: object,
                   after: object, reason: str) -> dict | None:
    if kind not in _REPAIR_KINDS or after is None or before == after:
        return None
    return {
        "attempt": attempt,
        "kind": kind,
        "field": field,
        "before": deepcopy(before),
        "after": deepcopy(after),
        "reason": reason,
    }


def _repair_signal_names(spec: dict, capabilities: object, kind: str) -> str | None:
    signal = spec.get("signal")
    if not isinstance(signal, str):
        return None
    try:
        tree, names = formulaic_signal.parse_formula(signal)
    except formulaic_signal.FormulaicSignalError:
        return None

    replacements = {}
    for name in sorted(names):
        if name in _capability_series_names(capabilities):
            continue
        resolved, resolution_kind = _resolve_capability_name(name, capabilities)
        if resolved is not None and resolution_kind == kind:
            replacements[name] = resolved
    if not replacements:
        return None

    class _NameRewriter(ast.NodeTransformer):
        def visit_Name(self, node):  # noqa: N802 - ast API
            if node.id in replacements:
                node.id = replacements[node.id]
            return node

    rewritten = _NameRewriter().visit(tree)
    ast.fix_missing_locations(rewritten)
    return ast.unparse(rewritten)


def _repair_once(spec: dict, capabilities: object, attempt: int, gate_reason: str) -> tuple[dict | None, dict | None]:
    """Apply exactly one safe, deterministic edit to a copied spec."""
    current = deepcopy(spec)

    # Modern scalar fields may arrive as a one-element list. This is a shape correction only;
    # no value is synthesized and multi-element lists remain rejected.
    for field in ("signal", "trade_series", "position_map"):
        value = current.get(field)
        if (isinstance(value, list) and len(value) == 1
                and isinstance(value[0], str)):
            after = value[0]
            record = _repair_record(
                attempt, "schema_shape_coerce", f"spec.{field}", value, after,
                "coerce a one-element list to the documented scalar field shape")
            if record:
                current[field] = after
                return current, record

    # The legacy contract's known series field is list-shaped. Only coerce a scalar when the
    # candidate already has legacy fields; this cannot turn a modern semantic field into a new
    # executable behavior or invent its required params.
    series = current.get("series")
    if ("series" in current and isinstance(series, str) and series.strip()
            and not str(current.get("trade_series") or "").strip()
            and any(field in current for field in ("params", "param_grid", "entry_exit", "horizon"))):
        after = [series]
        record = _repair_record(
            attempt, "schema_shape_coerce", "spec.series", series, after,
            "coerce the known legacy series field to its documented list shape")
        if record:
            current["series"] = after
            return current, record

    # `sign` is the documented executor default (and is also the confirmation default). It is
    # the only missing value this repair path may fill.
    position_map = current.get("position_map")
    if ("position_map" not in current or position_map is None
            or (isinstance(position_map, str) and not position_map.strip())):
        record = _repair_record(
            attempt, "schema_default_fill", "spec.position_map", position_map, "sign",
            "fill the documented position_map default")
        if record:
            current["position_map"] = "sign"
            return current, record

    # Resolve formula identifiers one field/version at a time. AST rewriting changes only Name
    # leaves; operators, constants, and formula structure are untouched.
    for kind, reason in (
        ("series_name_normalize", "resolve to one exact catalog name after case/whitespace normalization"),
        ("series_alias_resolve", "resolve through one declared catalog alias to an existing series"),
    ):
        before = current.get("signal")
        after = _repair_signal_names(current, capabilities, kind)
        record = _repair_record(attempt, kind, "spec.signal", before, after, reason)
        if record:
            current["signal"] = after
            return current, record

        trade_series = current.get("trade_series")
        resolved, resolution_kind = _resolve_capability_name(trade_series, capabilities)
        if resolution_kind == kind:
            record = _repair_record(attempt, kind, "spec.trade_series", trade_series, resolved, reason)
            if record:
                current["trade_series"] = resolved
                return current, record

        legacy_series = current.get("series")
        if (not str(current.get("trade_series") or "").strip()
                and isinstance(legacy_series, list) and legacy_series
                and isinstance(legacy_series[0], str)):
            resolved, resolution_kind = _resolve_capability_name(legacy_series[0], capabilities)
            if resolution_kind == kind:
                after = list(legacy_series)
                after[0] = resolved
                record = _repair_record(
                    attempt, kind, "spec.series[0]", legacy_series, after, reason)
                if record:
                    current["series"] = after
                    return current, record

    # This is intentionally last: the executable fields already strip their own surrounding
    # whitespace at the admission boundary, so whitespace repair is only a harmless schema
    # cleanup when another form/name error made the candidate reach this path.
    if gate_reason.startswith("unknown series:"):
        return None, None
    for field in ("signal", "trade_series", "position_map", "entry_exit", "horizon"):
        value = current.get(field)
        if isinstance(value, str) and value != value.strip():
            after = value.strip()
            record = _repair_record(
                attempt, "schema_whitespace", f"spec.{field}", value, after,
                "strip surrounding whitespace from a known string field")
            if record:
                current[field] = after
                return current, record

    return None, None


def repair_spec(spec: object, capabilities: object, *, max_attempts: int = 2) -> tuple[dict | None, list[dict]]:
    """Apply at most ``max_attempts`` deterministic mechanical repairs to a spec.

    The helper never calls an LLM, reads the clock, or mutates its input. A partial repaired copy
    is returned with its complete edit history when the fixed budget is exhausted; the caller
    must still run `_reconstructability` before admitting it.
    """
    if not _capability_catalog_ready(capabilities) or not isinstance(spec, dict):
        return None, []
    try:
        attempts = max(0, int(max_attempts))
        if attempts == 0:
            return None, []
        current = deepcopy(spec)
        history = []
        for attempt in range(1, attempts + 1):
            reconstructable, reason = _reconstructability({"spec": current}, capabilities)
            if reconstructable or not _repairable_reconstructability_reason(current, reason):
                break
            repaired, record = _repair_once(current, capabilities, attempt, reason)
            if repaired is None or record is None:
                break
            current = repaired
            history.append(record)
            reconstructable, _ = _reconstructability({"spec": current}, capabilities)
            if reconstructable:
                break
        return (current if history else None), history
    except Exception:  # noqa: BLE001 - candidate repair must never break the generation run
        return None, []


def _upsert_synthesis_summary(payload: dict, *, context: RuntimeContext | None = None) -> None:
    """Append one full lifecycle snapshot; readers select the latest physical row."""
    path = (context or RuntimeContext.from_config()).paths.synthesis_runs
    serialized = json.dumps(payload, default=str) + "\n"
    # A durability failure after append is commit-uncertain. Retrying may add an
    # identical snapshot; latest-row readers deliberately collapse that safely.
    storage.locked_append(
        path, serialized=serialized, require_clean_jsonl_tail=True)


# W2 (learning-integrity work order): the preregistered, fixed shortlist rule. Generated
# claims are watch-capped (see brain.source_is_unanchored / the dream/synthesis fidelity cap),
# so `watch` IS survivor-grade evidence for them -- a `watch` verdict means "this discovery
# candidate cleared every discovery gate up to the unanchored-source cap", not "borderline".
SHORTLIST_RULE = (
    "a candidate is shortlisted iff its discovery verdict is 'watch' (generated claims are "
    "watch-capped, so watch IS survivor-grade for them)"
)


class PreRegistrationRefusal(ValueError):
    """A discovery survivor lacks an unambiguous canonical confirmation contract."""


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_hypothesis(row: dict) -> dict:
    raw = row.get("raw") if isinstance(row.get("raw"), dict) else {}
    return {
        field: " ".join(str(raw.get(field) or "").split())
        for field in ("statement", "mechanism", "scope", "horizon", "falsifier")
    }


def _declared_ancestry_inputs(row: dict) -> dict:
    raw = row.get("raw") if isinstance(row.get("raw"), dict) else {}
    provenance = (
        row.get("data_provenance")
        if isinstance(row.get("data_provenance"), dict) else {}
    )
    ancestry = {
        "inspired_by": list(raw.get("inspired_by") or []),
        "corpus_nodes": list(provenance.get("corpus_nodes") or []),
    }
    for key in ("generation_parent", "parent_claim_id", "parent_id", "parent"):
        values = []
        for container in (provenance, row, raw):
            value = container.get(key)
            if value not in (None, ""):
                values.append(value)
        if values:
            ancestry[key] = values
    return ancestry


def _declared_family(row: dict) -> object:
    raw = row.get("raw") if isinstance(row.get("raw"), dict) else {}
    provenance = (
        row.get("data_provenance")
        if isinstance(row.get("data_provenance"), dict) else {}
    )
    spec = row.get("pipeline_spec") if isinstance(row.get("pipeline_spec"), dict) else {}
    for value in (
        spec.get("strategy_family"),
        row.get("strategy_family"),
        raw.get("strategy_family"),
        provenance.get("strategy_family"),
        provenance.get("family"),
    ):
        if value not in (None, ""):
            return value
    return None


def build_pre_registration(
    run_id: str,
    manifest: dict,
    normalized_rows: list[dict],
    discovery_decisions: list[dict],
    shortlist: dict,
    *,
    root: Path,
    context: RuntimeContext,
) -> dict:
    """Build the canonical, deterministic discovery-time confirmation contract."""
    shortlisted_ids = {
        item.get("claim_id")
        for item in shortlist.get("candidates", [])
        if isinstance(item, dict) and item.get("shortlisted") is True
    }
    rows_by_id = {
        row.get("claim_id"): row
        for row in normalized_rows
        if isinstance(row, dict) and row.get("claim_id") in shortlisted_ids
    }
    decisions_by_id = {
        item.get("claim_id"): item
        for item in discovery_decisions
        if isinstance(item, dict) and item.get("claim_id") in shortlisted_ids
    }
    if set(rows_by_id) != shortlisted_ids or set(decisions_by_id) != shortlisted_ids:
        raise PreRegistrationRefusal(
            "canonical pre-registration refused: shortlisted candidate coverage is incomplete"
        )

    artifact_payloads = ({
        "source_sha256": _read_run_bytes(root, root / "source.md"),
        "normalized_candidates_sha256": _read_run_bytes(
            root, root / "candidates.normalized.jsonl"
        ),
        "confirmation_shortlist_sha256": _read_run_bytes(
            root, root / "confirmation_shortlist.json"
        ),
    } if shortlisted_ids else {})
    artifact_digests = {
        key: _sha256_bytes(payload) for key, payload in artifact_payloads.items()
    }
    candidates = []
    for claim_id in [
        item.get("claim_id")
        for item in shortlist.get("candidates", [])
        if isinstance(item, dict) and item.get("shortlisted") is True
    ]:
        row = rows_by_id[claim_id]
        decision = decisions_by_id[claim_id]
        spec = row.get("pipeline_spec")
        if not isinstance(spec, dict):
            raise PreRegistrationRefusal(
                f"canonical pre-registration refused for {claim_id}: pipeline_spec is missing"
            )
        if spec.get("claim_type") == "frozen_portfolio":
            # The portfolio declaration is already its complete execution
            # authority.  Confirmation requires a positive OOS mean and never
            # routes through formulaic direction extraction.
            try:
                from .pipeline.frozen_portfolio import canonical_spec, frozen_spec_hash
                canonical_spec(spec)
                if spec.get("frozen_spec_hash") != frozen_spec_hash(spec):
                    raise ValueError("frozen_spec_hash does not match the canonical declaration")
            except ValueError as exc:
                raise PreRegistrationRefusal(
                    f"canonical pre-registration refused for {claim_id}: {exc}"
                ) from exc
            expected_direction = "positive"
        else:
            try:
                expected_direction = confirmation_eval.canonical_expected_direction(
                    spec.get("confirmation_expected_direction")
                )
            except ValueError as exc:
                raise PreRegistrationRefusal(
                    f"canonical pre-registration refused for {claim_id}: {exc}"
                ) from exc
        effect = confirmation_eval.discovery_effect(decision)
        if effect is None:
            raise PreRegistrationRefusal(
                f"canonical pre-registration refused for {claim_id}: "
                "the discovery effect used for power is missing"
            )
        raw = row.get("raw") if isinstance(row.get("raw"), dict) else {}
        provenance = (
            row.get("data_provenance")
            if isinstance(row.get("data_provenance"), dict) else {}
        )
        candidates.append({
            "claim_id": claim_id,
            "raw_hypothesis_id": row.get("raw_hypothesis_id"),
            "canonical_hypothesis": _canonical_hypothesis(row),
            "frozen_spec_sha256": _sha256_bytes(_canonical_bytes(spec)),
            "expected_direction": expected_direction,
            "estimand": spec.get("estimand", raw.get("estimand")),
            "statistic": spec.get("statistic", raw.get("statistic")),
            "cost_contract": spec.get(
                "cost_contract", spec.get("costs", raw.get("cost_contract", raw.get("costs")))
            ),
            "execution_contract": provenance.get(
                "execution", spec.get("execution", raw.get("execution"))
            ),
            "discovery_decision_sha256": _sha256_bytes(_canonical_bytes(decision)),
            "discovery_effect": effect,
            "declared_family": _declared_family(row),
            "ancestry_inputs": _declared_ancestry_inputs(row),
            "artifact_digests": {
                **artifact_digests,
                "normalized_candidate_sha256": _sha256_bytes(_canonical_bytes(row)),
            },
        })

    whole_search = max(
        int(manifest.get("generation_budget", 0)),
        int(manifest.get("candidates_generated", 0)),
    )
    confirmation_policy = {
        "version": confirmation_eval.CONFIRMATION_POLICY_VERSION,
        "canonical_direction_version": confirmation_eval.CANONICAL_DIRECTION_VERSION,
        "discovery_effect_fields": list(confirmation_eval.DISCOVERY_EFFECT_FIELDS),
        "denominator_formula_version": confirmation_eval.DENOMINATOR_FORMULA_VERSION,
        "denominator_formula": confirmation_eval.DENOMINATOR_FORMULA,
        "local_floor": whole_search,
    }
    reserve = context.policy.get("CONFIRMATION_RESERVE", {})
    return {
        "schema_version": 1,
        "run_id": run_id,
        "engine_version": __version__,
        "engine_fingerprint": _sha256_bytes(_canonical_bytes({"version": __version__})),
        "config_fingerprint": config_fingerprint(),
        "policy_fingerprint": _sha256_bytes(_canonical_bytes(confirmation_policy)),
        "generation_budget": int(manifest.get("generation_budget", 0)),
        "candidates_generated": int(manifest.get("candidates_generated", 0)),
        "whole_search": whole_search,
        "denominator_contract": {
            "formula": confirmation_eval.DENOMINATOR_FORMULA,
            "version": confirmation_eval.DENOMINATOR_FORMULA_VERSION,
            "local_floor": whole_search,
        },
        "confirmation_policy": confirmation_policy,
        "reserve_manifest": {
            "sha256": _sha256_bytes(_canonical_bytes(reserve)),
            "binding": "informational_only",
        },
        "candidates": candidates,
    }


def _shortlist_candidate_rows(
    admitted_rows: list[dict], verdict_by_claim: dict[str, dict], decision_id_by_claim: dict[str, str],
) -> list[dict]:
    out = []
    for row in admitted_rows:
        claim_id = row["claim_id"]
        verdict = (verdict_by_claim.get(claim_id) or {}).get("verdict")
        out.append({
            "claim_id": claim_id,
            "discovery_verdict": verdict,
            "decision_id": decision_id_by_claim.get(claim_id),
            "shortlisted": verdict == "watch",
        })
    return out


def build_confirmation_shortlist(
    run_id: str, normalized_rows: list[dict], discovery_decisions: list[dict], *,
    derived_post_hoc: bool = False, decisions_log_path: str | Path | None = None,
) -> dict:
    """Build the confirmation_shortlist.json payload: the preregistered rule applied to
    discovery outcomes. `discovery_decisions` is the discovery run's own
    `[{"claim_id","verdict","kill_reason"}, ...]` list (either fresh, from `run_source`'s
    return value, or recovered from an already-archived manifest for a legacy run).

    Only ADMITTED candidates (structurally reconstructable, non-duplicate, grounded) are
    scored against the rule -- a candidate discovery never even tried to test (not admitted)
    was never a discovery survivor and is correctly absent from the shortlist entirely.
    """
    from .decisions_io import latest_live_decisions

    admitted_rows = [r for r in normalized_rows if r.get("admitted")]
    verdict_by_claim = {d.get("claim_id"): d for d in discovery_decisions if d.get("claim_id")}
    admitted_ids = {r["claim_id"] for r in admitted_rows}
    live = latest_live_decisions(decisions_log_path)
    decision_id_by_claim = {
        row.get("claim_id"): row.get("decision_id")
        for row in live if row.get("claim_id") in admitted_ids
    }
    # The manifest lifecycle is immutable and hash-linked; the decisions ledger is append-only
    # and independently authoritative. Whenever the ledger
    # holds a latest-live verdict for an admitted candidate, it must AGREE with the manifest's
    # discovery verdict -- a divergence means one of them was edited after the fact, and a
    # shortlist must never be derived from divergent records.
    ledger_verdict_by_claim = {
        row.get("claim_id"): row.get("verdict")
        for row in live if row.get("claim_id") in admitted_ids
    }
    for cid, ledger_verdict in sorted(ledger_verdict_by_claim.items()):
        manifest_verdict = (verdict_by_claim.get(cid) or {}).get("verdict")
        if manifest_verdict is not None and str(manifest_verdict) != str(ledger_verdict):
            raise ValueError(
                f"discovery verdict mismatch for {cid}: archive says {manifest_verdict!r}, "
                f"decisions ledger says {ledger_verdict!r} -- refusing to derive a shortlist "
                "from divergent records")
    candidates = _shortlist_candidate_rows(admitted_rows, verdict_by_claim, decision_id_by_claim)
    return {
        "schema_version": 1,
        "rule": SHORTLIST_RULE,
        "engine_version": __version__,
        "run_id": run_id,
        "candidates": candidates,
        "decision_ids_consulted": sorted({c["decision_id"] for c in candidates if c["decision_id"]}),
        "derived_post_hoc": derived_post_hoc,
        "generated_at": _now(),
    }


def missing_admitted_verdicts(normalized_rows: list[dict], discovery_decisions: list[dict]) -> list[str]:
    """claim_ids of admitted candidates for which no discovery verdict is on record --
    the "never guess" refusal signal for legacy shortlist derivation."""
    admitted_ids = [r["claim_id"] for r in normalized_rows if r.get("admitted")]
    known = {d.get("claim_id") for d in discovery_decisions if d.get("claim_id")}
    return sorted(cid for cid in admitted_ids if cid not in known)


def _generation_seed(run_id: str) -> str:
    """Preregistered generation seed, derived ONLY from run_id -- no wall-clock randomness, so a
    replay of the SAME run_id always reproduces the SAME seed (byte-identical batch under an
    unchanged corpus/capabilities/n), while a NEW run_id always gets a NEW seed. The seed is
    folded into the LLM prompt text itself, so it is automatically part of llm.call_json's
    content-hash cache key too -- a fresh run_id can no longer silently reuse a different run's
    cached response for an unchanged (corpus, capabilities, n) triple."""
    import hashlib
    return hashlib.sha256(f"penrose-synthesis-generation-seed\0{run_id}".encode()).hexdigest()[:16]


def _executable_fingerprint(spec: object, capabilities: object | None) -> str | None:
    """Fingerprint of the NORMALIZED EXECUTABLE spec -- parsed formula AST (not raw statement
    text), inputs, trade_series, position_map. Two candidates with cosmetically different
    statements but identical executable behavior fingerprint identically. Returns None when the
    signal doesn't parse (that candidate's duplicate status then rests on statement-text dedup
    only -- an unreconstructable candidate has no "executable behavior" to fingerprint)."""
    if not isinstance(spec, dict):
        return None
    signal, trade_series, position_map = _dsl_values(spec, capabilities)
    if not signal or not trade_series:
        return None
    try:
        tree, _names = formulaic_signal.parse_formula(signal)
    except formulaic_signal.FormulaicSignalError:
        return None
    return "|".join([ast.dump(tree, annotate_fields=False), trade_series.strip(),
                     (position_map or "sign").strip().lower()])


def generate(n: int, corpus: dict, capabilities: dict, *, seed: str) -> tuple[list[dict], dict]:
    assert_generation_inputs_quarantined(corpus=corpus, capabilities=capabilities)
    capability_series = sorted(_capability_series_names(capabilities))
    user = _USER.format(n=n, corpus=json.dumps(corpus, indent=2)[:14000],
                        capabilities=json.dumps(capabilities, indent=2)[:6000],
                        capability_series=json.dumps(capability_series, indent=2)[:6000],
                        seed=seed)
    parsed, resp, generation_attempts = _call_generation_json(
        "synthesizer", [{"role": "system", "content": _SYSTEM},
                        {"role": "user", "content": user}],
                        temperature=0.5, timeout=300)
    rows = parsed.get("candidates", []) if isinstance(parsed, dict) else []
    if not isinstance(rows, list):
        rows = []
    rows = [x for x in rows if isinstance(x, dict) and x.get("statement")]
    return rows, {"model": resp.model, "prompt_hash": _snapshot_hash(user), "generation_seed": seed,
                  "generation_attempts": generation_attempts,
                  "in_tokens": resp.in_tokens, "out_tokens": resp.out_tokens,
                  "cost_usd": round(resp.cost_usd, 5)}


def normalize(run_id: str, raw: list[dict], graph: dict,
              capabilities: object | None = None) -> tuple[list[Claim], list[dict]]:
    node_map = {n.get("node_id"): n for n in graph.get("nodes", [])}
    valid_nodes = set(node_map)
    claims, normalized, seen, seen_fingerprints = [], [], set(), set()
    for i, item in enumerate(raw, 1):
        statement = " ".join(str(item.get("statement", "")).split())
        inspirations = [x for x in item.get("inspired_by", []) if x in valid_nodes]
        source_maturities = {
            node_id: node_maturity(
                node_map[node_id].get("level"), _support_count(node_map[node_id]))
            for node_id in inspirations
        }
        source_maturity = (
            max(source_maturities.values(), key=lambda value: _MATURITY_RANK.get(value, 3))
            if source_maturities else None
        )
        domains, datasets, periods = set(), set(), []
        for node_id in inspirations:
            p = node_map[node_id].get("data_provenance") or {}
            domains.update(map(str, p.get("data_domains") or []))
            datasets.update(map(str, p.get("datasets") or []))
            periods.extend(p.get("periods") or [])
        lineage = {"corpus_nodes": inspirations,
                   "corpus_node_maturities": source_maturities,
                   "source_maturity": source_maturity,
                   "data_domains": sorted(domains),
                   "datasets": sorted(datasets), "periods": periods}
        klass = str(item.get("candidate_class", "conceptual_only"))
        grounded = bool(inspirations)
        # W4: duplicate detection fingerprints the normalized EXECUTABLE spec (parsed formula
        # AST + inputs + trade_series + position_map), not just lowercased statement text -- two
        # candidates with cosmetically different prose but identical executable behavior must
        # still dedup. This is ADDITIVE to the original statement-text check, never narrower.
        reconstructable, reconstructable_reason = _reconstructability(item, capabilities)
        raw_fingerprint = _executable_fingerprint(item.get("spec"), capabilities)
        duplicate_before_repair = statement.lower() in seen or (
            raw_fingerprint is not None and raw_fingerprint in seen_fingerprints)
        effective_item = item
        repair_history = []
        repaired = False
        # Never repair an ungrounded or already-duplicate slot. Mechanical repair is allowed only
        # for a structurally rejected, grounded, unique candidate; the raw candidate remains the
        # registered/auditable slot identity in every case.
        if (not reconstructable and grounded and not duplicate_before_repair
                and _repairable_reconstructability_reason(item.get("spec"), reconstructable_reason)):
            try:
                repaired_spec, repair_history = repair_spec(item.get("spec"), capabilities)
                if repaired_spec is not None and repair_history:
                    effective_item = deepcopy(item)
                    effective_item["spec"] = repaired_spec
                    reconstructable, reconstructable_reason = _reconstructability(
                        effective_item, capabilities)
                    repaired = True
            except Exception:  # noqa: BLE001 - a bad repair stays a clean rejected slot
                effective_item = item
                repair_history = []
                repaired = False
                reconstructable, reconstructable_reason = _reconstructability(item, capabilities)

        fingerprint = _executable_fingerprint(effective_item.get("spec"), capabilities)
        duplicate = duplicate_before_repair or (
            fingerprint is not None and fingerprint in seen_fingerprints)
        seen.add(statement.lower())
        if fingerprint is not None:
            seen_fingerprints.add(fingerprint)
        claim_id = f"{run_id}-c{i:03d}"
        pipeline_spec = (
            _formulaic_spec_from_candidate(effective_item, claim_id, run_id, capabilities)
            if reconstructable else None
        )
        if pipeline_spec is not None:
            pipeline_spec["binding_provenance"]["corpus_node_maturities"] = source_maturities
            pipeline_spec["binding_provenance"]["source_maturity"] = source_maturity
            lineage["formulaic_signal_spec"] = pipeline_spec
        source_span = _formulaic_source_span(statement, item.get("spec"))
        claim = Claim(
            claim_id=claim_id, statement=statement,
            mechanism=str(item.get("mechanism", ""))[:1000],
            scope=str(item.get("scope", ""))[:300], horizon=str(item.get("horizon", ""))[:120],
            source_id=run_id, source_span=source_span, claimed_metric_quote="",
            applicable_strategy_class="formulaic_signal",
            source_type="synthesized_hypothesis", search_cohort_id=run_id,
            raw_hypothesis_id=f"{run_id}-raw-{i:03d}",
            data_provenance=lineage)
        admitted = (grounded and not duplicate and reconstructable
                    and klass in {"testable_now", "testable_with_new_module"})
        claims.append(claim)
        normalized.append({"raw_hypothesis_id": claim.raw_hypothesis_id, "claim_id": claim_id,
                           "raw": item, "candidate_class": klass, "grounded": grounded,
                           "duplicate_in_run": duplicate, "reconstructable": reconstructable,
                           "reconstructable_reason": reconstructable_reason,
                           "repair_history": repair_history, "repaired": repaired,
                           "admitted": admitted,
                           "source_maturity": source_maturity,
                           "source_maturities": source_maturities,
                           "pipeline_spec": pipeline_spec,
                           "data_provenance": lineage})
    return claims, normalized


_FUNNEL_STAGES = (
    "budget", "emitted", "schema_valid", "capability_valid", "semantically_unique",
    "reconstructable", "admitted", "executed", "discovery_verdict",
    "confirmation_shortlist", "confirmation_result",
)
_SCHEMA_REASON_MARKERS = (
    "spec-not-a-dict", "spec not a dict", "missing spec", "signal not valid dsl",
    "bare identifier/constant", "undeclared signal identifier", "vacuous",
    "constant-only", "non-dsl", "non dsl", "unsupported_semantics", "schema_invalid",
    "spec.signal", "spec.trade_series",
    "spec.position_map", "spec.params", "spec.param_grid",
)
_CAPABILITY_REASON_MARKERS = (
    "unknown series", "unknown_series", "capabilities_unavailable", "capabilities unavailable",
    "capability unavailable",
)


def _funnel_reason(row: dict) -> str:
    return str(row.get("reconstructable_reason") or "").strip()


def _reason_matches(reason: str, markers: tuple[str, ...]) -> bool:
    lowered = reason.lower().replace("_", " ").replace("-", " ")
    return any(marker.lower().replace("_", " ").replace("-", " ") in lowered
               for marker in markers)


def _dominant_funnel_reason(drops: list[dict]) -> str | None:
    if not drops:
        return None
    counts = Counter(str(drop.get("reason") or "unknown") for drop in drops)
    return sorted(counts, key=lambda reason: (-counts[reason], reason))[0]


def _funnel_stage(stage: str, count: int | str, drops: list[dict], *,
                  status: str | None = None, outcomes: list[dict] | None = None) -> dict:
    payload = {
        "stage": stage,
        "count": count,
        "dropped": len(drops),
        "drops": drops,
        "dominant_reason": _dominant_funnel_reason(drops),
    }
    if status is not None:
        payload["status"] = status
    if outcomes is not None:
        payload["outcomes"] = outcomes
    return payload


def _funnel_decision_map(discovery_decisions: object) -> dict[str, object]:
    if isinstance(discovery_decisions, dict):
        if isinstance(discovery_decisions.get("decisions"), list):
            discovery_decisions = discovery_decisions["decisions"]
        else:
            return {
                str(claim_id): value.get("verdict") if isinstance(value, dict) else value
                for claim_id, value in discovery_decisions.items()
                if claim_id not in {"status", "report"}
            }
    if not isinstance(discovery_decisions, (list, tuple)):
        return {}
    out = {}
    for decision in discovery_decisions:
        if isinstance(decision, dict) and decision.get("claim_id"):
            out[str(decision["claim_id"])] = decision.get("verdict")
    return out


def _funnel_shortlist_ids(shortlist: object) -> set[str]:
    if isinstance(shortlist, dict):
        if isinstance(shortlist.get("candidates"), list):
            shortlist = shortlist["candidates"]
        else:
            return {str(claim_id) for claim_id, selected in shortlist.items() if selected}
    if not isinstance(shortlist, (list, tuple, set)):
        return set()
    out = set()
    for item in shortlist:
        if isinstance(item, dict):
            if item.get("shortlisted") and item.get("claim_id"):
                out.add(str(item["claim_id"]))
        elif item:
            out.add(str(item))
    return out


def _funnel_confirmation_map(confirmation_results: object) -> dict[str, object]:
    if isinstance(confirmation_results, dict):
        items = confirmation_results.get("candidate_results")
        if not isinstance(items, list):
            items = confirmation_results.get("results")
        if isinstance(items, list):
            confirmation_results = items
        else:
            return {
                str(claim_id): value
                for claim_id, value in confirmation_results.items()
                if claim_id not in {"status", "reason", "reserve_id", "whole_search_denominator"}
            }
    if not isinstance(confirmation_results, (list, tuple)):
        return {}
    out = {}
    for result in confirmation_results:
        if not isinstance(result, dict) or not result.get("claim_id"):
            continue
        claim_id = str(result["claim_id"])
        out[claim_id] = result
        if "-confirm-" in claim_id:
            out.setdefault(claim_id.split("-confirm-", 1)[0], result)
    return out


def _funnel_result_label(result: object) -> str:
    if isinstance(result, dict):
        for key in ("verdict", "status", "result", "reason"):
            if result.get(key) not in (None, ""):
                return str(result[key])
        return "recorded"
    return str(result)


def build_generation_funnel(
    manifest: dict, normalized_rows: list[dict], *, discovery_decisions: object = None,
    shortlist: object = None, confirmation_results: object = None,
) -> dict:
    """Build a deterministic, slot-accounted generation funnel from archived records.

    This function only counts the records supplied by the caller. It does not read the clock,
    call a model, or infer a verdict. A row is assigned to the first stage at which it drops;
    later stages cannot hide an earlier failure.
    """
    rows = [row for row in normalized_rows if isinstance(row, dict)]
    raw_emitted = manifest.get("candidates_generated") if isinstance(manifest, dict) else None
    emitted = int(raw_emitted) if raw_emitted is not None else len(rows)
    budget = int(manifest.get("generation_budget", emitted)) if isinstance(manifest, dict) else emitted
    emitted = max(emitted, 0)
    budget = max(budget, 0)
    row_count_matches = emitted == len(rows)

    # Keep an internal slot identity separate from claim_id: the latter is the audit label, while
    # the former still accounts for malformed fixtures that accidentally repeat a claim id.
    slots = []
    for index in range(emitted):
        row = rows[index] if index < len(rows) else {}
        claim_id = str(row.get("claim_id") or f"slot-{index + 1:03d}")
        slots.append({"index": index, "claim_id": claim_id, "row": row})

    stages = [_funnel_stage(
        "budget", budget,
        [{"claim_id": f"slot-{index:03d}", "slot_id": f"slot-{index:03d}",
          "reason": "not_emitted"} for index in range(emitted + 1, budget + 1)],
    )]
    stages.append(_funnel_stage("emitted", emitted, []))
    first_drops = []

    def gate(stage: str, predicate, reason_for) -> None:
        nonlocal slots
        survivors, drops = [], []
        for slot in slots:
            if predicate(slot):
                survivors.append(slot)
            else:
                reason = str(reason_for(slot) or "unknown")
                drops.append({"claim_id": slot["claim_id"], "reason": reason})
                first_drops.append(slot["index"])
        stages.append(_funnel_stage(stage, len(survivors), drops))
        slots = survivors

    gate(
        "schema_valid",
        lambda slot: not _reason_matches(_funnel_reason(slot["row"]), _SCHEMA_REASON_MARKERS),
        lambda slot: _funnel_reason(slot["row"]) or "schema_invalid",
    )
    gate(
        "capability_valid",
        lambda slot: not _reason_matches(_funnel_reason(slot["row"]), _CAPABILITY_REASON_MARKERS),
        lambda slot: _funnel_reason(slot["row"]) or "capability_invalid",
    )
    gate(
        "semantically_unique",
        lambda slot: not bool(slot["row"].get("duplicate_in_run")),
        lambda _slot: "duplicate_in_run",
    )
    gate(
        "reconstructable",
        lambda slot: bool(slot["row"].get("reconstructable", True)),
        lambda slot: _funnel_reason(slot["row"]) or "not_reconstructable",
    )
    gate(
        "admitted",
        lambda slot: bool(slot["row"].get(
            "admitted", bool(slot["row"].get("grounded", True))
            and not bool(slot["row"].get("duplicate_in_run"))
        )),
        lambda slot: "not_grounded" if slot["row"].get("grounded") is False else "not_admitted",
    )
    if stages[-1]["stage"] == "admitted":
        stages[-1]["repaired"] = sum(bool(slot["row"].get("repaired")) for slot in slots)

    verdict_by_claim = _funnel_decision_map(discovery_decisions)
    def verdict_for(slot):
        verdict = verdict_by_claim.get(slot["claim_id"])
        return verdict if verdict not in (None, "") else None

    gate("executed", lambda slot: verdict_for(slot) is not None,
         lambda _slot: "no_discovery_verdict")
    discovery_outcomes = [
        {"claim_id": slot["claim_id"], "verdict": str(verdict_for(slot))}
        for slot in slots
    ]
    stages.append(_funnel_stage(
        "discovery_verdict", len(slots), [], outcomes=discovery_outcomes))

    shortlist_ids = set()
    shortlisted_count = 0
    if shortlist is None:
        stages.append(_funnel_stage(
            "confirmation_shortlist", "not_run", [], status="not_run"))
    else:
        shortlist_ids = _funnel_shortlist_ids(shortlist)
        survivors, drops = [], []
        for slot in slots:
            if slot["claim_id"] in shortlist_ids:
                survivors.append(slot)
            else:
                drops.append({"claim_id": slot["claim_id"],
                              "reason": str(verdict_for(slot) or "not_shortlisted")})
                first_drops.append(slot["index"])
        stages.append(_funnel_stage("confirmation_shortlist", len(survivors), drops,
                                    status="available"))
        shortlisted_count = len(survivors)
        slots = survivors

    confirmation_outcomes = []
    if confirmation_results is None:
        stages.append(_funnel_stage(
            "confirmation_result", "not_run", [], status="not_run"))
    else:
        result_by_claim = _funnel_confirmation_map(confirmation_results)
        survivors, drops = [], []
        for slot in slots:
            result = result_by_claim.get(slot["claim_id"])
            if result is None:
                drops.append({"claim_id": slot["claim_id"],
                              "reason": "no_confirmation_result"})
                first_drops.append(slot["index"])
            else:
                survivors.append(slot)
                confirmation_outcomes.append({
                    "claim_id": slot["claim_id"],
                    "result": _funnel_result_label(result),
                })
        stages.append(_funnel_stage(
            "confirmation_result", len(survivors), drops, status="available",
            outcomes=confirmation_outcomes))
        slots = survivors

    # A generated-only run can stop before confirmation. The surviving shortlisted/discovery rows
    # are still accounted for; `not_run` is a state, not a fabricated drop.
    emitted_slot_drops = len(first_drops)
    final_survivors = len(slots)
    slots_accounted = row_count_matches and final_survivors + emitted_slot_drops == emitted
    budget_drops = stages[0]["dropped"]
    budget_slots_accounted = (
        final_survivors + emitted_slot_drops + budget_drops == budget
        if emitted <= budget else False
    )
    over_budget = emitted > budget
    summary = {
        "budget": budget,
        "emitted": emitted,
        "admitted": next((stage["count"] for stage in stages if stage["stage"] == "admitted"), 0),
        "shortlisted": shortlisted_count,
        "repaired": sum(bool(row.get("repaired")) for row in rows),
    }
    transition_reconciles = all(
        not isinstance(stage["count"], str) or stage.get("status") == "not_run"
        for stage in stages
    )
    reconciles = bool(
        slots_accounted and budget_slots_accounted and transition_reconciles and not over_budget
    )

    zero_yield_stage = None
    zero_yield_reason = None
    prior_reason = None
    for stage in stages:
        count = stage.get("count")
        if isinstance(count, int) and count == 0:
            zero_yield_stage = stage["stage"]
            zero_yield_reason = (stage.get("dominant_reason") or prior_reason or
                                 ("no_budget" if stage["stage"] == "budget" else "no_survivors"))
            break
        if stage.get("dominant_reason"):
            prior_reason = stage["dominant_reason"]

    return {
        "schema_version": 1,
        "stages": stages,
        "summary": summary,
        **summary,
        "reconciles": reconciles,
        "over_budget": over_budget,
        "row_count_matches_emitted": row_count_matches,
        "slots_accounted": slots_accounted,
        "budget_slots_accounted": budget_slots_accounted,
        "final_survivors": final_survivors,
        "cumulative_drops": emitted_slot_drops + budget_drops,
        "shortlisted_claim_ids": sorted(shortlist_ids),
        "zero_yield_stage": zero_yield_stage,
        "zero_yield_reason": zero_yield_reason,
    }


def _source(root: Path, run_id: str, normalized: list[dict]) -> Path:
    text = [f"# Penrose synthesis {run_id}", "",
            "Untrusted candidate hypotheses. The Synthesizer proposes; the Referee judges.", ""]
    for row in normalized:
        spec = row.get("pipeline_spec") or {}
        text += [f"## {row['claim_id']}", "", row["raw"].get("statement", ""), "",
                 f"- signal: {spec.get('signal', '')}",
                 f"- trade_series: {spec.get('trade_series', '')}",
                 f"- position_map: {spec.get('position_map', '')}",
                 f"- inputs: {spec.get('inputs', [])}",
                 f"- grid: {spec.get('grid', {})}",
                 f"- inspired_by: {row['raw'].get('inspired_by', [])}",
                 f"- source_maturity: {row.get('source_maturity')}",
                 f"- source_maturities: {row.get('source_maturities', {})}",
                 f"- falsifier: {row['raw'].get('falsifier', '')}", ""]
    path = root / "source.md"
    _write_immutable(path, "\n".join(text), root=root)
    return path


def run_synthesis(*, n: int = 10, generate_only: bool = False,
                  run_id: str | None = None,
                  calibration_arm: dict | None = None,
                  context: RuntimeContext | None = None) -> dict:
    if not config.GENERATIVE_LAYER_ENABLED:
        raise RuntimeError("the generative layer is frozen (PEN-17): the verdict corpus is being "
                           "recalibrated; set PENROSE_GENERATIVE_LAYER=1 to override")
    if not 1 <= n <= 100:
        raise ValueError("n must be between 1 and 100")
    run_id = _validate_run_id(run_id or
        datetime.now(timezone.utc).strftime("synth-%Y%m%dT%H%M%S.%fZ") + f"-{uuid.uuid4().hex[:8]}")
    explicit_context = context is not None
    context = context or RuntimeContext.from_config()
    root = context.paths.synthesis_archives / run_id
    with storage.operation_lock(_generation_operation_target(root)):
        return _run_synthesis_locked(
            n=n,
            generate_only=generate_only,
            run_id=run_id,
            calibration_arm=calibration_arm,
            context=context,
            explicit_context=explicit_context,
        )


def _run_synthesis_locked(
    *,
    n: int,
    generate_only: bool,
    run_id: str,
    calibration_arm: dict | None,
    context: RuntimeContext,
    explicit_context: bool,
) -> dict:
    def call_with_context(function, *args):
        return function(*args, context=context) if explicit_context else function(*args)
    root = context.paths.synthesis_archives / run_id
    if _run_artifact_exists(root, root / "manifest.json"):
        manifest = _load_run_manifest(root, run_id, "synthesized_hypothesis")
        manifest = _append_run_manifest(manifest)
        if manifest.get("status") in {
            "complete", "generated_only", "no_admitted_candidates",
            "pre_registration_refused",
        }:
            _upsert_synthesis_summary(manifest, context=context)
            return manifest
    else:
        root.parent.mkdir(parents=True, exist_ok=True)
        try:
            root.mkdir()
        except FileExistsError:
            if not _recoverable_unregistered_root(root):
                raise RuntimeError(
                    f"synthesis run directory exists without a manifest: {root}"
                )
        graph = build_files(context=context) if explicit_context else build_files()
        corpus = _inputs(graph, constraint_path=context.paths.constraint_ledger)
        capabilities = call_with_context(capability_manifest)
        assert_generation_inputs_quarantined(
            corpus=corpus,
            capabilities=capabilities,
        )
        manifest = {"schema_version": 1, "dream_run_id": run_id, "synthesis_run_id": run_id,
                    "source_type": "synthesized_hypothesis", "status": "registered",
                    "registered_at": _now(), "generation_budget": n,
                    "candidates_generated": 0, "candidates_admitted": 0,
                    "model": config.LLM_ROLES["synthesizer"]["model"],
                    "corpus_snapshot_hash": corpus["snapshot_hash"],
                    "capability_snapshot_hash": capabilities.get(
                        "capability_snapshot_hash", "catalog_unavailable"),
                    "catalog_available": bool(capabilities.get("catalog_available", False)),
                    # W4: preregistered at run creation, derived only from run_id (no wall-clock
                    # randomness) -- see _generation_seed's docstring.
                    "generation_seed": _generation_seed(run_id),
                    "artifact_dir": str(root)}
        if isinstance(corpus.get("generation_grounding"), dict):
            manifest.update(corpus["generation_grounding"])
        if calibration_arm is not None:
            from .learning_telemetry import validate_arm_registration
            manifest["calibration_arm"] = validate_arm_registration(calibration_arm)
        manifest = _create_run_manifest(
            root, manifest, run_id=run_id,
            source_type="synthesized_hypothesis",
        )
        _write_immutable(root / "corpus.json", json.dumps(corpus, indent=2), root=root)
        _write_immutable(
            root / "capabilities.json", json.dumps(capabilities, indent=2), root=root)
    try:
        corpus = _read_run_json(root, root / "corpus.json")
        if _run_artifact_exists(root, root / "capabilities.json"):
            caps = _read_run_json(root, root / "capabilities.json")
        else:
            caps = call_with_context(capability_manifest)
            _write_immutable(
                root / "capabilities.json", json.dumps(caps, indent=2), root=root)
        assert_generation_inputs_quarantined(corpus=corpus, capabilities=caps)
        manifest.setdefault(
            "capability_snapshot_hash",
            caps.get("capability_snapshot_hash", "catalog_unavailable"),
        )
        manifest.setdefault("catalog_available", bool(caps.get("catalog_available", False)))
        manifest.pop("degraded_reason", None)
        # A legacy manifest from before W4 has no generation_seed on disk; derive it the same
        # way and persist it now rather than ever regenerating with wall-clock randomness.
        seed = manifest.get("generation_seed") or _generation_seed(run_id)
        manifest["generation_seed"] = seed
        raw_path = root / "candidates.raw.jsonl"
        if _run_artifact_exists(root, raw_path):
            raw = _read_jsonl(raw_path, root=root)
            manifest = record_candidates(manifest, raw)
            manifest.setdefault("generation_attempts", 1)
        else:
            raw, prov = generate(n, corpus, caps, seed=seed)
            manifest["generation_provenance"] = prov
            manifest["generation_attempts"] = int(prov.get("generation_attempts", 1))
            manifest = record_candidates(manifest, raw)
        graph = {"nodes": corpus.get("nodes", [])}
        claims, normalized = normalize(run_id, raw, graph, caps)
        manifest = register_search(manifest, claims, normalized)
        manifest["generation_funnel"] = build_generation_funnel(manifest, normalized)
        manifest = _append_run_manifest(manifest)
        manifest["source_type"] = "synthesized_hypothesis"
        source = _source(root, run_id, normalized)
        admitted_ids = {r["claim_id"] for r in normalized if r["admitted"]}
        admitted = [c for c in claims if c.claim_id in admitted_ids]
        discovery_decisions = None
        shortlist = None
        if generate_only or not admitted:
            manifest["status"] = "generated_only" if generate_only else "no_admitted_candidates"
        else:
            from .pipeline.run import _progress, run_source
            try:
                result = run_source(
                    source,
                    use_llm=True,
                    claims_override=admitted,
                    source_type="synthesized_hypothesis",
                    context=context.with_holdout(mode="readonly"),
                )
            finally:
                _progress(None)
            discovery_decisions = result.get("decisions", [])
            manifest["pipeline_run"] = {"decisions": discovery_decisions,
                                        "report": result.get("report")}
            # W2: write the confirmation shortlist at the SAME discovery-completion seam that
            # just finalized these outcomes, before anything else can read this run's manifest
            # as "complete" -- confirm_run() will refuse to derive its own shortlist once this
            # file exists, so a fresh run always gets the authoritative (non-post-hoc) version.
            shortlist = build_confirmation_shortlist(
                run_id, normalized, discovery_decisions)
            _write_immutable(
                root / "confirmation_shortlist.json",
                json.dumps(shortlist, indent=2, default=str), root=root)
            shortlist_bytes = _read_run_bytes(root, root / "confirmation_shortlist.json")
            manifest["confirmation_shortlist_sha256"] = _sha256_bytes(shortlist_bytes)
            try:
                pre_registration = build_pre_registration(
                    run_id,
                    manifest,
                    normalized,
                    discovery_decisions,
                    shortlist,
                    root=root,
                    context=context,
                )
            except PreRegistrationRefusal as exc:
                # Discovery evidence remains archived, but this run never
                # becomes confirmation-authorized. The terminal hash-linked
                # state names the refusal without exposing a traceback.
                manifest["status"] = "pre_registration_refused"
                manifest["pre_registration_refusal"] = str(exc)
            else:
                _write_immutable(
                    root / "pre_registration.json",
                    json.dumps(pre_registration, indent=2, default=str),
                    root=root,
                )
                pre_registration_bytes = _read_run_bytes(
                    root, root / "pre_registration.json"
                )
                manifest["pre_registration_sha256"] = _sha256_bytes(
                    pre_registration_bytes
                )
                manifest["pre_registration_schema_version"] = 1
                manifest["status"] = "complete"
        manifest["generation_funnel"] = build_generation_funnel(
            manifest, normalized, discovery_decisions=discovery_decisions, shortlist=shortlist)
        manifest["completed_at"] = _now()
    except Exception as e:
        manifest["status"] = "failed"
        if getattr(e, "generation_attempts", None) is not None:
            manifest["generation_attempts"] = int(e.generation_attempts)
        else:
            manifest.setdefault("generation_attempts", 1)
        if getattr(e, "degraded_reason", None):
            manifest["degraded_reason"] = str(e.degraded_reason)
        manifest["error"] = f"{type(e).__name__}: {e}"[:500]
        manifest["completed_at"] = _now()
        manifest = _append_run_manifest(manifest)
        _upsert_synthesis_summary(manifest, context=context)
        raise
    manifest = _append_run_manifest(manifest)
    _upsert_synthesis_summary(manifest, context=context)
    from .learning_telemetry import record_generation_exposures
    record_generation_exposures(
        manifest=manifest,
        normalized_rows=normalized,
        decisions=discovery_decisions or [],
        principle_rows=[
            row
            for row in (corpus.get("nodes") or [])
            if isinstance(row, dict) and row.get("principle_version_id")
        ],
        context=context,
    )
    return manifest
