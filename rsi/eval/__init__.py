"""Immutable evaluation core: Tier 0 static audit, Tier 1 D1-D6 torture suite, Tier 2 perf bench."""
from rsi.eval.evaluator import EvaluationRecord, SingleGpuEvaluator
from rsi.eval.static_audit import run_static_audit
from rsi.eval.torture_suite import build_canonical_torture_suite

__all__ = [
    "EvaluationRecord",
    "SingleGpuEvaluator",
    "build_canonical_torture_suite",
    "run_static_audit",
]
