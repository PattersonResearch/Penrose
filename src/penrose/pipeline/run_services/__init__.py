"""Behavior-preserving services composed by :func:`pipeline.run.run_source`.

W7 moves orchestration responsibilities here one bounded slice at a time.  The
facade constructs dependencies at call time so existing operator/test
monkeypatch seams remain effective while the legacy scientific flow is being
characterized.
"""

from .claim_extraction import ClaimExtraction, ClaimExtractionDeps, ClaimExtractionResult
from .claim_screening import ClaimScreening, ClaimScreeningDeps
from .artifacts import ArtifactCommitDeps, ArtifactCommitter
from .backtest import (
    BacktestControl,
    BacktestDeps,
    BacktestResult,
    BacktestService,
    SpecReconciliationRequest,
)
from .finalization import RunFinalizer, RunFinalizerDeps
from .reconstruction import (
    DeterministicExecutor,
    FeedbackReconstructionControl,
    FeedbackReconstructionResult,
    ReconstructionControl,
    ReconstructionDeps,
    ReconstructionResult,
    ReconstructionService,
    build_spec_reconciliation_sidecar,
    validate_reconciliation_delta,
)
from .source_session import SourceSession, SourceSessionDeps
from .verdict import VerdictControl, VerdictDeps, VerdictResult, VerdictService

__all__ = [
    "ArtifactCommitDeps",
    "ArtifactCommitter",
    "BacktestControl",
    "BacktestDeps",
    "BacktestResult",
    "BacktestService",
    "SpecReconciliationRequest",
    "ClaimExtraction",
    "ClaimExtractionDeps",
    "ClaimExtractionResult",
    "ClaimScreening",
    "ClaimScreeningDeps",
    "DeterministicExecutor",
    "FeedbackReconstructionControl",
    "FeedbackReconstructionResult",
    "ReconstructionControl",
    "ReconstructionDeps",
    "ReconstructionResult",
    "ReconstructionService",
    "build_spec_reconciliation_sidecar",
    "validate_reconciliation_delta",
    "RunFinalizer",
    "RunFinalizerDeps",
    "SourceSession",
    "SourceSessionDeps",
    "VerdictControl",
    "VerdictDeps",
    "VerdictResult",
    "VerdictService",
]
