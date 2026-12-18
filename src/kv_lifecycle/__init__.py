"""Pure-CPU KV offload lifecycle conformance harness (I1–I5)."""

from kv_lifecycle.adapter import EpochStatus, KVLifecycleAdapter, PoolSnapshot
from kv_lifecycle.fault_models import FAULT_MODELS
from kv_lifecycle.fuzzer import ConformanceResult, FuzzConfig, run_conformance_suite
from kv_lifecycle.invariants import InvariantViolation
from kv_lifecycle.reference import ReferenceKVManager

__all__ = [
    "ConformanceResult",
    "EpochStatus",
    "FAULT_MODELS",
    "FuzzConfig",
    "InvariantViolation",
    "KVLifecycleAdapter",
    "PoolSnapshot",
    "ReferenceKVManager",
    "run_conformance_suite",
]
