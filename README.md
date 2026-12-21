# kv-lifecycle-conformance

[![CI](https://github.com/TongLiu678/kv-lifecycle-conformance/actions/workflows/ci.yml/badge.svg)](https://github.com/TongLiu678/kv-lifecycle-conformance/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Pure-CPU lifecycle contract (I1–I5) and randomized state-machine conformance harness for LLM KV-cache offloading** — zero GPUs, zero model weights, zero external runtime dependencies, `< 200 ms` execution.

> Companion repository to [vLLM RFC #74139](https://github.com/vllm-project/vllm/issues/74139), [vLLM PR #74929](https://github.com/vllm-project/vllm/pull/74929), and the deep-dive post:  
> **[Five Lifecycle Bug Classes in LLM KV Offloading (vLLM, LMCache, SGLang, NIXL, Mooncake)](https://tongliu678.github.io/posts/kv-offload-lifecycle-bugs/)**

---

## Why This Exists

When LLM serving engines offload KV caches across GPU HBM, host DRAM, NVMe, object stores, and RDMA/NIXL peers, the hardest production bugs rarely happen inside attention or quantization kernels. They happen in the **scheduler–worker lifecycle**:

```text
  [Free] ──allocate──> [Allocated / Uncomputed]
    ▲                         │
    │               pin / hold / prepare_store
    │                         ▼
    │                 [In-Flight Async DMA] ──reset() / abort()──> [Draining / Tainted]
    │                    │            │                                    │
    └────unpin / free────┴──complete──┴────late / duplicate callback───────┘
                      (idempotent; ref_cnt >= 0; zero leaks)
```

This repository distills recurring upstream regressions across **vLLM**, **LMCache**, **SGLang**, **NVIDIA NIXL**, and **Mooncake** into:
1. A backend-agnostic adapter protocol (`KVLifecycleAdapter`),
2. Five verifiable invariants (**I1–I5**),
3. A fast deterministic + multi-seed randomized state-machine fuzzer, and
4. Six minimal fault models reproducing real upstream bug classes.

---

## The Unified Lifecycle Contract (I1–I5)

| ID | Invariant | Exact Contract & What It Catches |
|---|---|---|
| **I1** | **Zero-Hit & Exception Conservation** | Zero-hit fallbacks and submission errors release 100% of staged plans, pins, locks, and handles (`pending_plans == 0`, `leaked_handles == 0`). |
| **I2** | **Subset-Safe Capacity Accounting** | `1 + in_use + held + free == total_blocks` and `free >= 0` hold at every step, even when held blocks are re-touched (`ref_cnt > 0`). |
| **I3** | **Reset / Abort & Preemption Idempotency** | Late or duplicate worker callbacks after `reset()` never drive `ref_cnt < 0`; same-step priority preemption leaves `uncomputed_cached_hashes == 0`. |
| **I4** | **Epoch-Taint Monotonicity** | A request crossing weight epochs (`v1 -> unversioned -> v1`) stays tainted until `num_computed_tokens == 0`. |
| **I5** | **Quiesce-Complete Randomized Fuzzing** | Multi-seed interleavings of allocate, hold, zero-hit, store failure, out-of-order callbacks, preemption, and reset assert I2/I3 per step and full quiescence after a zero-token step. |

---

## Real Upstream Bug Classes Included as Fault Models

| Fault Model | Catches | Upstream Reference |
|---|---|---|
| `ZeroHitPinLeakAdapter` | **I1** | [vLLM #73351](https://github.com/vllm-project/vllm/pull/73351) · [LMCache #7405](https://github.com/LMCache/LMCache/pull/7405) |
| `SubmitExceptionHandleLeakAdapter` | **I1** | [vLLM #73333](https://github.com/vllm-project/vllm/pull/73333) · [Mooncake #6308](https://github.com/kvcache-ai/Mooncake/pull/6308) |
| `HoldDoubleSubtractAdapter` | **I2** | [vLLM #73380 review](https://github.com/vllm-project/vllm/pull/73380#issuecomment-7624155399) |
| `ResetLateCallbackDoubleFreeAdapter` | **I3** | [vLLM #73380](https://github.com/vllm-project/vllm/pull/73380#issuecomment-7624155399) · [vLLM #74239](https://github.com/vllm-project/vllm/pull/74239) |
| `SameStepPreemptionHashLeakAdapter` | **I3** | [vLLM #73405](https://github.com/vllm-project/vllm/pull/73405) · [vLLM #72882](https://github.com/vllm-project/vllm/pull/72882) |
| `NonStickyEpochTaintAdapter` | **I4** | [vLLM #73499 review](https://github.com/vllm-project/vllm/pull/73499#issuecomment-7713451994) |

---

## Phase 2 Cross-Engine Reference Adapters (`kv_lifecycle.adapters`)

| Engine / Connector Model | Clean Adapter | Fault Regression Model | Target Ecosystem |
|---|---|---|---|
| **Mooncake v1 Connector** | `MooncakeConnectorAdapter` | `MooncakeMissingFallbackFault` (**I1**) | [kvcache-ai/Mooncake#6308](https://github.com/kvcache-ai/Mooncake/pull/6308) |
| **LMCache MP L2 & Serde** | `LMCacheL2Adapter` | `LMCacheUnlockedDeleteFault` (**I1**) | [LMCache/LMCache#7548](https://github.com/LMCache/LMCache/pull/7548) · [#7358](https://github.com/LMCache/LMCache/pull/7358) |
| **Hybrid Mamba + Attention KV** | `HybridMambaOffloadAdapter` | `HybridMambaBoundsFault` (**I3**) | [vllm-project/vllm#75456](https://github.com/vllm-project/vllm/pull/75456) |
| **Tiering Store Cascade** | `TieringStoreAdapter` | `TieringStoreRollbackFault` (**I1**) | [vllm-project/vllm#76139](https://github.com/vllm-project/vllm/issues/76139) |
| **Multi-Group Hybrid Config** | `MultiGroupHybridAdapter` | `MultiGroupLoadFailureFault` (**I1**) | [vllm-project/vllm#74929](https://github.com/vllm-project/vllm/pull/74929) · [#73380](https://github.com/vllm-project/vllm/pull/73380) |
| **Disk Offload Coordinator** | `DiskOffloadAdapter` | `DiskSilentFailureFault` (**I1**) | [vllm-project/vllm#74929](https://github.com/vllm-project/vllm/pull/74929) · [#73380](https://github.com/vllm-project/vllm/pull/73380) |

---

## Quickstart

```bash
git clone https://github.com/TongLiu678/kv-lifecycle-conformance.git
cd kv-lifecycle-conformance
python -m pip install -e ".[dev]"

# Run the full pytest suite (including 200 seeds x 150 ops)
pytest -v

# Run the CLI demo comparing ReferenceKVManager vs. all 6 fault models
kv-conformance
```

Or run directly with zero installation (`PYTHONPATH=src python -m kv_lifecycle.cli`):

```text
KV Offload Lifecycle Conformance Suite (I1–I5, Pure CPU)
========================================================================
[reference] ReferenceKVManager           | PASS           |   ... ms | 100 seeds x 120 ops
[fault]     zero-hit-pin-leak            | CAUGHT (I1)    |   ... ms | vLLM #73351 / LMCache #7405
[fault]     submit-exception-leak        | CAUGHT (I1)    |   ... ms | vLLM #73333 / Mooncake #6308
[fault]     hold-double-subtract         | CAUGHT (I2)    |   ... ms | vLLM #73380 review
[fault]     reset-late-callback          | CAUGHT (I3)    |   ... ms | vLLM #73380 / #74239
[fault]     same-step-preemption-hash    | CAUGHT (I3)    |   ... ms | vLLM #73405
[fault]     non-sticky-epoch-taint       | CAUGHT (I4)    |   ... ms | vLLM #73499 review
```

---

## Testing Your Own Backend or Connector

Implement `kv_lifecycle.KVLifecycleAdapter` (or subclass `ReferenceKVManager`) and pass your factory to `run_conformance_suite`:

```python
from kv_lifecycle import FuzzConfig, KVLifecycleAdapter, run_conformance_suite

def make_my_adapter(total_blocks: int) -> KVLifecycleAdapter:
    return MyBackendAdapter(total_blocks=total_blocks)

result = run_conformance_suite(
    make_my_adapter,
    FuzzConfig(num_seeds=200, ops_per_seed=150, total_blocks=16),
)
assert result.passed, f"{result.failed_invariant}: {result.error}\ntrace={result.trace}"
```
