# kv-lifecycle-conformance

[![CI](https://github.com/TongLiu678/kv-lifecycle-conformance/actions/workflows/ci.yml/badge.svg)](https://github.com/TongLiu678/kv-lifecycle-conformance/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Dependencies: zero](https://img.shields.io/badge/Dependencies-zero-success.svg)](pyproject.toml)

**Pure-CPU lifecycle contract (I1–I5), randomized state-machine fuzzer, automated delta counterexample shrinker, and naive-vs-contract benchmark for LLM KV-cache offloading** — zero GPUs, zero model weights, zero runtime dependencies, `29` tests in `< 1 s`.

> **Verified Headline (`kv-conformance-bench --stress-seeds 1000`)**:  
> `9` clean cross-engine adapters × `1,000` seeds (**`1,080,000` ops**) → **`0` false positives** · **`17/17`** real fault classes caught (`0/17` by naive crash-only testing) in **`0.02–0.09 ms`** each, automatically delta-shrunk to **`2–6` steps**.

**Companion links:** [vLLM RFC #74139](https://github.com/vllm-project/vllm/issues/74139) · [vLLM Phase 1 PR #74929](https://github.com/vllm-project/vllm/pull/74929) · [vLLM Blog PR #475](https://github.com/vllm-project/vllm-project.github.io/pull/475) · [Pure-CPU Conformance Deep Dive](https://tongliu678.github.io/posts/pure-cpu-kv-offload-conformance/) · [Five Lifecycle Bug Classes Survey](https://tongliu678.github.io/posts/kv-offload-lifecycle-bugs/)

---

## Upstream Track Record (Merged PRs & Confirmed Reviews)

The **I1–I5** contract was distilled directly from real lifecycle regressions found, fixed, and reviewed upstream across serving engines and transfer runtimes:

| Category | Repository | PR / Review | Bug Class & Outcome |
|---|---|---|---|
| **Merged PR** | **vllm-project/vllm** | [#73405](https://github.com/vllm-project/vllm/pull/73405) | **I3** — Evict uncomputed cached blocks on same-step priority preemption (independently verified on H200) |
| **Merged PR** | **vllm-project/vllm** | [#73351](https://github.com/vllm-project/vllm/pull/73351) | **I1** — Release prior pending commit when lookup returns zero hits |
| **Merged PR** | **vllm-project/vllm** | [#73333](https://github.com/vllm-project/vllm/pull/73333) | **I1** — Release NIXL `OBJ` handles and fail job on submission exception |
| **Merged PR** | **vllm-project/vllm** | [#72419](https://github.com/vllm-project/vllm/pull/72419) | **I1/I3** — Record partial-tail and bridge event residency on `HIT_PENDING` |
| **Merged PR** | **vllm-project/vllm** | [#72328](https://github.com/vllm-project/vllm/pull/72328) | **I2/I3** — Track shared running T1 prefixes across concurrent requests in ARC |
| **Merged PR** | **LMCache/LMCache** | [#7235](https://github.com/LMCache/LMCache/pull/7235) · [#7236](https://github.com/LMCache/LMCache/pull/7236) | **I1** — Skip locked keys in `NativeConnectorL2Adapter.delete`; promote `B1`/`B2` ghost hits to `T2` |
| **Merged PR** | **ai-dynamo/nixl** | [#2919](https://github.com/ai-dynamo/nixl/pull/2919) | **I1** — Per-item copy callback failure test coverage in `upsert_many` |
| **Review Fix** | **vllm-project/vllm** | [#73380](https://github.com/vllm-project/vllm/pull/73380#issuecomment-7624155399) · [#73499](https://github.com/vllm-project/vllm/pull/73499#issuecomment-7713451994) · [#75456](https://github.com/vllm-project/vllm/pull/75456) | **I1–I4** — Reset double-free, hold double-subtraction, cross-epoch KV reuse, Hybrid Mamba preemption bounds |
| **Review Fix** | **LMCache/LMCache** | [#7409](https://github.com/LMCache/LMCache/pull/7409#issuecomment-7654733674) · [#7414](https://github.com/LMCache/LMCache/pull/7414#issuecomment-7654536470) · [#7495](https://github.com/LMCache/LMCache/pull/7495) | **I1/I3** — Premature session end, prefetch lock release, and session-removal TOCTOU |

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
3. A fast deterministic + multi-seed randomized state-machine fuzzer,
4. An automated delta counterexample shrinker (`kv_lifecycle.shrinker`), and
5. `17` minimal fault models reproducing real upstream and cross-tier bug classes.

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
| **Lookahead SSD Prefetch & Tiering** | `LookaheadSSDOffloadAdapter` | `PrefetchCancelHandleLeakFault` (**I1**), `QuotaEvictionHoldFault` (**I2**), `CrossNodeRestoreEpochFault` (**I4**) | Async NVMe lookahead prefetch cancellation, HBM quota hold accounting, and cross-node restore epoch taint |
| **Branching Tree-Prefix SSD Offload** | `TreePrefixSSDAdapter` | `TreeParentEvictWhileChildActiveFault` (**I3**), `BranchForkPrefetchLeakFault` (**I1**) | Parent-prefix pinning across sibling branches and pruned-branch prefetch cleanup |

---

## Counterexample Shrinking & Naive-vs-Contract Benchmark

```bash
# Run the 1,000-seed clean-adapter false-positive sweep and 17-fault comparison
kv-conformance-bench --stress-seeds 1000
# or without installing:
PYTHONPATH=src python -m kv_lifecycle.benchmark --stress-seeds 1000
```

Verified output (`9` clean adapters, `17` fault models):

```text
Clean adapters: 9 | Total seeds: 9000 (1,080,000 ops) | False positives: 0
Fault models: 17 | Naive crash-only caught: 0/17 | I1-I5 caught: 17/17
----------------------------------------------------------------------------------
Fault                        | Inv |  Naive |  I1-I5 |     ms | Raw->Shrunk
----------------------------------------------------------------------------------
zero-hit-pin-leak            |  I1 |     no |    YES |   0.04 | 4->2
submit-exception-leak        |  I1 |     no |    YES |   0.04 | 5->3
hold-double-subtract         |  I2 |     no |    YES |   0.06 | 4->3
reset-late-callback          |  I3 |     no |    YES |   0.06 | 6->5
same-step-preemption-hash    |  I3 |     no |    YES |   0.08 | 2->2
non-sticky-epoch-taint       |  I4 |     no |    YES |   0.08 | 6->6
mooncake-missing-fallback    |  I1 |     no |    YES |   0.03 | 5->3
lmcache-unlocked-delete      |  I1 |     no |    YES |   0.02 | 4->2
prefetch-cancel-leak         |  I1 |     no |    YES |   0.02 | 4->2
tree-parent-evict-active     |  I3 |     no |    YES |   0.08 | 2->2
```

Every single fault passes silently under naive crash-only execution (`0/17`) yet violates an explicit **I1–I5** invariant in `< 0.1 ms` (`17/17`), with the delta shrinker reducing multi-op traces down to minimal reproducible sequences (e.g. `4->2`, `5->3`, `6->5`).

---

## Quickstart

```bash
git clone https://github.com/TongLiu678/kv-lifecycle-conformance.git
cd kv-lifecycle-conformance
python -m pip install -e ".[dev]"

# Run the full pytest suite (29 tests in < 1 s, including 200 seeds x 150 ops)
pytest -v

# Run the CLI demo comparing ReferenceKVManager vs. all 6 core fault models
kv-conformance

# Run the 1,000-seed false-positive sweep & 17-fault naive-vs-contract benchmark
kv-conformance-bench --stress-seeds 1000
```

Or run the CLI directly with zero installation (`PYTHONPATH=src python -m kv_lifecycle.cli`):

```text
KV Offload Lifecycle Conformance Suite (I1–I5, Pure CPU)
========================================================================
[reference] ReferenceKVManager           | PASS           |   56.7 ms | 100 seeds x 120 ops
[fault]     zero-hit-pin-leak            | CAUGHT (I1)    |    0.0 ms | vLLM #73351 / LMCache #7405
[fault]     submit-exception-leak        | CAUGHT (I1)    |    0.0 ms | vLLM #73333 / Mooncake #6308
[fault]     hold-double-subtract         | CAUGHT (I2)    |    0.1 ms | vLLM #73380 review
[fault]     reset-late-callback          | CAUGHT (I3)    |    0.1 ms | vLLM #73380 / #74239
[fault]     same-step-preemption-hash    | CAUGHT (I3)    |    0.1 ms | vLLM #73405
[fault]     non-sticky-epoch-taint       | CAUGHT (I4)    |    0.1 ms | vLLM #73499 review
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
