"""Tests verifying each fault model trips its exact expected invariant."""

import pytest

from kv_lifecycle.fault_models import FAULT_MODELS
from kv_lifecycle.fuzzer import FuzzConfig, run_conformance_suite


@pytest.mark.parametrize("name", list(FAULT_MODELS.keys()))
def test_fault_model_is_caught_with_expected_invariant(name: str) -> None:
    cls, expected_invariant, _, _ = FAULT_MODELS[name]
    config = FuzzConfig(num_seeds=50, ops_per_seed=80, total_blocks=16)
    result = run_conformance_suite(cls, config)
    assert not result.passed, f"{name} unexpectedly passed conformance"
    assert result.failed_invariant == expected_invariant
