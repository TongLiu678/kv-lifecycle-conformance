"""Tests verifying that ReferenceKVManager satisfies all I1–I5 conformance checks."""

from kv_lifecycle.fuzzer import FuzzConfig, run_conformance_suite
from kv_lifecycle.reference import ReferenceKVManager


def test_reference_manager_passes_full_suite_under_2s() -> None:
    config = FuzzConfig(num_seeds=200, ops_per_seed=150, total_blocks=16)
    result = run_conformance_suite(ReferenceKVManager, config)
    assert result.passed, result.error
    assert result.elapsed_ms < 2000.0
