"""Reviewed W10 entrypoint for a published Penrose adjudication."""
from __future__ import annotations


def reproduce(inputs, parameters):
    from penrose.pipeline.reproducibility import replay_verdict_with_access

    return replay_verdict_with_access(inputs, parameters)
