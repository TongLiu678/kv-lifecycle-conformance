"""Pure-CPU KV offload lifecycle conformance harness (I1–I5, I9–I11)."""

from kv_lifecycle.adapter import EpochStatus, KVLifecycleAdapter, PoolSnapshot
from kv_lifecycle.compressed_polled_io import (
    CLEAN_COMPRESSED_ADAPTERS,
    COMPRESSED_FAULT_MODELS,
    FTQ_BITRATE_LEVELS,
    BitrateSpec,
    CompressedPolledAdapter,
    CompressedPolledFuzzConfig,
    CompressedPolledSnapshot,
    CompressedPolledViolation,
    PolledNVMeRingAdapter,
    ReferenceCompressedPolledStore,
    TieredCompressedKVAdapter,
    VariableBitrateExtentAdapter,
    run_compressed_polled_benchmark,
    run_compressed_polled_suite,
)
from kv_lifecycle.fault_models import FAULT_MODELS
from kv_lifecycle.fuzzer import ConformanceResult, FuzzConfig, run_conformance_suite
from kv_lifecycle.invariants import InvariantViolation
from kv_lifecycle.reference import ReferenceKVManager

__all__ = [
    "BitrateSpec",
    "CLEAN_COMPRESSED_ADAPTERS",
    "COMPRESSED_FAULT_MODELS",
    "CompressedPolledAdapter",
    "CompressedPolledFuzzConfig",
    "CompressedPolledSnapshot",
    "CompressedPolledViolation",
    "ConformanceResult",
    "EpochStatus",
    "FAULT_MODELS",
    "FTQ_BITRATE_LEVELS",
    "FuzzConfig",
    "InvariantViolation",
    "KVLifecycleAdapter",
    "PolledNVMeRingAdapter",
    "PoolSnapshot",
    "ReferenceCompressedPolledStore",
    "ReferenceKVManager",
    "TieredCompressedKVAdapter",
    "VariableBitrateExtentAdapter",
    "run_compressed_polled_benchmark",
    "run_compressed_polled_suite",
    "run_conformance_suite",
]
