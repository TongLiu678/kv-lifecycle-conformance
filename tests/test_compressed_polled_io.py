"""Tests for pure-CPU compressed extent & polled-I/O conformance (I9–I11)."""

from __future__ import annotations

import pytest

from kv_lifecycle import (
    CLEAN_COMPRESSED_ADAPTERS,
    COMPRESSED_FAULT_MODELS,
    FTQ_BITRATE_LEVELS,
    BitrateSpec,
    CompressedPolledFuzzConfig,
    CompressedPolledViolation,
    run_compressed_polled_benchmark,
    run_compressed_polled_suite,
)
from kv_lifecycle.compressed_polled_io import (
    _execute_ops,
    shrink_compressed_trace,
    validate_ftq_bpw,
)


def test_ftq_57_bitrate_levels_and_validation() -> None:
    assert len(FTQ_BITRATE_LEVELS) == 57
    assert FTQ_BITRATE_LEVELS[0] == 1.0
    assert FTQ_BITRATE_LEVELS[-1] == 8.0
    assert FTQ_BITRATE_LEVELS[1] - FTQ_BITRATE_LEVELS[0] == pytest.approx(0.125)

    for bpw in FTQ_BITRATE_LEVELS:
        spec = BitrateSpec(bpw=bpw, rows_per_tile=16, cols=4096)
        assert spec.bpw == bpw
        assert spec.payload_bytes > 0

    for bad in (0.5, 1.1, 2.05, 8.125, -1.0, float("nan"), True):
        with pytest.raises(ValueError):
            validate_ftq_bpw(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", sorted(CLEAN_COMPRESSED_ADAPTERS.keys()))
def test_clean_compressed_polled_adapters_zero_false_positives(name: str) -> None:
    factory = CLEAN_COMPRESSED_ADAPTERS[name]
    res = run_compressed_polled_suite(
        factory, CompressedPolledFuzzConfig(num_seeds=120, ops_per_seed=90, total_pages=12)
    )
    assert res.passed, f"{name} unexpectedly failed {res.failed_invariant}: {res.error}"


@pytest.mark.parametrize("name", sorted(COMPRESSED_FAULT_MODELS.keys()))
def test_fault_models_caught_and_shrunk(name: str) -> None:
    expected_inv, factory = COMPRESSED_FAULT_MODELS[name]
    res = run_compressed_polled_suite(
        factory, CompressedPolledFuzzConfig(num_seeds=100, ops_per_seed=80, total_pages=12)
    )
    assert not res.passed, f"{name} slipped past I9-I11 suite"
    assert res.failed_invariant == expected_inv
    assert len(res.raw_ops) > 0

    # Naive crash-only execution must succeed silently (zero uncaught exceptions).
    _execute_ops(factory(12), res.raw_ops, check_invariants=False)

    # Delta shrinker produces a strictly minimal/smaller failing reproducer.
    shrunk = shrink_compressed_trace(factory, res.raw_ops, expected_inv, total_pages=12)
    assert 1 <= len(shrunk) <= len(res.raw_ops)
    with pytest.raises(CompressedPolledViolation) as exc_info:
        _execute_ops(factory(12), shrunk, check_invariants=True)
    assert exc_info.value.invariant == expected_inv


def test_compressed_polled_benchmark_summary() -> None:
    report = run_compressed_polled_benchmark(stress_seeds=100)
    assert report["clean_adapters"] == 4
    assert report["false_positives"] == 0
    assert report["fault_models"] == 6
    assert report["naive_caught"] == 0
    assert report["contract_caught"] == 6
    for info in report["fault_results"].values():
        assert 1 <= info["shrunk_ops"] <= info["raw_ops"]
