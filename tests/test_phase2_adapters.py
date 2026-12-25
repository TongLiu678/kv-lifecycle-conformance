"""Phase 2 cross-engine adapter conformance and regression fault tests."""

import pytest

from kv_lifecycle.adapters import (
    BranchForkPrefetchLeakFault,
    CrossNodeRestoreEpochFault,
    DiskOffloadAdapter,
    DiskSilentFailureFault,
    HybridMambaBoundsFault,
    HybridMambaOffloadAdapter,
    LMCacheL2Adapter,
    LMCacheUnlockedDeleteFault,
    LookaheadSSDOffloadAdapter,
    MooncakeConnectorAdapter,
    MooncakeMissingFallbackFault,
    MultiGroupHybridAdapter,
    MultiGroupLoadFailureFault,
    PrefetchCancelHandleLeakFault,
    QuotaEvictionHoldFault,
    TieringStoreAdapter,
    TieringStoreRollbackFault,
    TreeParentEvictWhileChildActiveFault,
    TreePrefixSSDAdapter,
)
from kv_lifecycle.fuzzer import FuzzConfig, run_conformance_suite


@pytest.mark.parametrize(
    "adapter_cls",
    [
        MooncakeConnectorAdapter,
        LMCacheL2Adapter,
        HybridMambaOffloadAdapter,
        TieringStoreAdapter,
        MultiGroupHybridAdapter,
        DiskOffloadAdapter,
        LookaheadSSDOffloadAdapter,
        TreePrefixSSDAdapter,
    ],
)
def test_phase2_clean_adapters_pass_full_conformance_suite(adapter_cls) -> None:
    config = FuzzConfig(num_seeds=100, ops_per_seed=120, total_blocks=16)
    result = run_conformance_suite(adapter_cls, config)
    assert result.passed, result.error


@pytest.mark.parametrize(
    ("fault_cls", "expected_invariant"),
    [
        (MooncakeMissingFallbackFault, "I1"),
        (LMCacheUnlockedDeleteFault, "I1"),
        (HybridMambaBoundsFault, "I3"),
        (TieringStoreRollbackFault, "I1"),
        (MultiGroupLoadFailureFault, "I1"),
        (DiskSilentFailureFault, "I1"),
        (PrefetchCancelHandleLeakFault, "I1"),
        (QuotaEvictionHoldFault, "I2"),
        (CrossNodeRestoreEpochFault, "I4"),
        (TreeParentEvictWhileChildActiveFault, "I3"),
        (BranchForkPrefetchLeakFault, "I1"),
    ],
)
def test_phase2_fault_variants_are_caught(fault_cls, expected_invariant: str) -> None:
    config = FuzzConfig(num_seeds=20, ops_per_seed=60, total_blocks=16)
    result = run_conformance_suite(fault_cls, config)
    assert not result.passed
    assert result.failed_invariant == expected_invariant
