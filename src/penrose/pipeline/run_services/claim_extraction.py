"""P2 input selection without routing or persistence side effects."""
from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Any, Callable


@dataclass(frozen=True)
class ClaimExtractionDeps:
    progress: Callable[..., None]
    perf_counter: Callable[[], float]
    record_duration: Callable[[dict, str, float], None]
    extract_claims: Callable[..., tuple[list[Any], dict]]
    fallback_claims: Callable[[Any], tuple[list[Any], dict]]


@dataclass(frozen=True)
class ClaimExtractionResult:
    claims: list[Any]
    provenance: dict


class ClaimExtraction:
    """Select the existing override, LLM, or manual P2 path exactly once."""

    def __init__(self, deps: ClaimExtractionDeps):
        self._deps = deps

    def extract(
        self,
        *,
        source: Any,
        title: str,
        source_type: str,
        run_log: dict,
        claims_override: list[Any] | None,
        use_llm: bool,
        known_classes: list[str],
    ) -> ClaimExtractionResult:
        self._deps.progress("extract", paper=title)
        started_at = self._deps.perf_counter()
        try:
            if claims_override is not None:
                claims = list(claims_override)
                provenance = {
                    "mode": "source-adapter",
                    "source_type": source_type,
                    "n_extracted": len(claims),
                    "note": "canonical claims supplied by source adapter; paper-specific P2 skipped",
                }
            elif use_llm:
                try:
                    claims, provenance = self._deps.extract_claims(
                        source, known_classes=known_classes
                    )
                    provenance["mode"] = "llm"
                except Exception as exc:  # noqa: BLE001 - preserve legacy fallback boundary
                    print(
                        f"[penrose] P2 LLM call failed ({exc}); falling back to manual",
                        file=sys.stderr,
                    )
                    claims, provenance = self._deps.fallback_claims(source)
                    provenance["mode"] = "fallback-after-error"
                    provenance["extraction_error"] = str(exc)
            else:
                claims, provenance = self._deps.fallback_claims(source)
                provenance["mode"] = "manual"
        finally:
            self._deps.record_duration(run_log, "P2", started_at)
        return ClaimExtractionResult(claims=list(claims), provenance=provenance)
