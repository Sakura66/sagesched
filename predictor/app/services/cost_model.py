"""Workload cost proxy: quadratic output term captures common attention/memory scaling."""

from __future__ import annotations


def workload_cost(input_tokens: int, output_tokens: int) -> float:
    """
    Scalar cost proxy used for scheduling / tail-risk summaries.

    cost = input_tokens * output_tokens + (output_tokens^2) / 2
    """
    ot = float(max(0, output_tokens))
    it = float(max(0, input_tokens))
    return it * ot + (ot * ot) / 2.0


def costs_from_output_samples(
    input_tokens: int, output_samples: list[float]
) -> list[float]:
    """Vector of costs for a fixed input size and neighbor output token samples."""
    it = int(max(0, input_tokens))
    return [workload_cost(it, int(round(x))) for x in output_samples]
