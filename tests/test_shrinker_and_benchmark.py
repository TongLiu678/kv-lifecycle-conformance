"""Tests for delta-debugging counterexample shrinker and naive-vs-contract benchmark."""

from kv_lifecycle.adapters import (
    BranchForkPrefetchLeakFault,
    TreeParentEvictWhileChildActiveFault,
)
from kv_lifecycle.benchmark import run_benchmark
from kv_lifecycle.fault_models import ResetLateCallbackDoubleFreeAdapter, ZeroHitPinLeakAdapter
from kv_lifecycle.fuzzer import FuzzConfig
from kv_lifecycle.reference import ReferenceKVManager
from kv_lifecycle.shrinker import (
    FuzzOp,
    find_and_shrink_fault,
    replay_ops,
    shrink_counterexample,
)


def test_replay_and_shrink_minimizes_counterexample() -> None:
    # Wrap a minimal I1 violation in irrelevant filler operations
    noisy_ops = [
        FuzzOp("alloc", ("req-noise", 1)),
        FuzzOp("mark_computed", ("req-noise",)),
        FuzzOp("finish", ("req-noise",)),
        FuzzOp("lookup_commit", ("req-z", 2)),
        FuzzOp("alloc", ("req-noise2", 1)),
        FuzzOp("finish", ("req-noise2",)),
        FuzzOp("drop_hit", ("req-z",)),
        FuzzOp("check_i1", ("zero-hit fallback",)),
    ]
    res = shrink_counterexample(ZeroHitPinLeakAdapter, noisy_ops, target_invariant="I1")
    assert res.failed_invariant == "I1"
    assert res.shrunk_len < res.original_len
    assert res.shrunk_len <= 3


def test_find_and_shrink_detects_faults_and_passes_reference() -> None:
    assert find_and_shrink_fault(ReferenceKVManager, FuzzConfig(num_seeds=20, ops_per_seed=60)) is None

    for cls, expected_inv in (
        (ResetLateCallbackDoubleFreeAdapter, "I3"),
        (TreeParentEvictWhileChildActiveFault, "I3"),
        (BranchForkPrefetchLeakFault, "I1"),
    ):
        shrunk = find_and_shrink_fault(cls, FuzzConfig(num_seeds=20, ops_per_seed=60))
        assert shrunk is not None
        assert shrunk.failed_invariant == expected_inv
        assert replay_ops(cls, shrunk.shrunk_ops) is not None


def test_benchmark_reports_zero_false_positives_and_full_fault_detection() -> None:
    report = run_benchmark(stress_seeds=25, ops_per_seed=60, fault_seeds=15)
    assert report["false_positives"] == 0
    assert report["total_clean_adapters"] == 9
    assert report["total_fault_models"] == 17
    assert report["contract_caught"] == 17
    assert report["naive_caught"] < report["contract_caught"]
