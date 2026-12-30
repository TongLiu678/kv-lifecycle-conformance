# RFC: Conformance Contract for Compressed 4 KiB Extents & Polled Async I/O (`I9–I11`)

**Status:** Draft Community Proposal  
**Package:** `kv-lifecycle-conformance` (pure Python, zero runtime dependencies)  
**Companion Reference Runtime:** `MemPlane` (`memplane.runtime.variable_bitrate`, `memplane.runtime.async_io_backend`, `memplane.engines.mlx_ftq_streamer`)

---

## 1. Motivation

Modern LLM serving and edge-inference stacks increasingly combine two techniques to bypass GPU HBM and host-memory walls:

1. **Fine-grained variable-bitrate compression** (e.g., trellis-coded formats offering 57 levels from `1.000` to `8.000` bpw in `0.125` bpw steps, per-16-row mixed precision, or two-tier hot FP8/INT4 KV caches compacted asynchronously into cold low-bit archives).
2. **Polled direct async storage/network rings** (kernel-bypass NVMe poll queues, `io_uring` `SQPOLL`, GDS/RDMA one-sided reads, and `F_NOCACHE`/`O_DIRECT` edge streaming) driven by lookahead prefetch windows.

Existing unit tests focus on arithmetic accuracy or crash-free happy paths. In production, the highest-severity regressions occur silently at the **compression × async-polling boundary**—none of which raise an immediate exception in naive tests:

- **DMA Use-After-Free on cancel**: a lookahead prefetch is cancelled on sparse-attention or routing miss, and its destination HBM/DRAM page is returned to the allocator before the hardware CQE drains.
- **Compaction Epoch Skew**: background compaction upgrades/downgrades a tile's bitrate and codebook while a reader fetches stale metadata (or receives a silent downgrade without updating its decode scale header).
- **Shared 4 KiB Extent Sibling Eviction / Rollback Leak**: multiple variable-bitrate slices share one 4 KiB NVMe/RDMA extent; evicting one tile drops live siblings, or a failed compaction leaks its staging extent.

---

## 2. The `I9–I11` Invariant Contract

| ID | Invariant | Formal Condition | Fault Classes Caught |
|---|---|---|---|
| **I9** | **Polled DMA Quiesce-Before-Free** | `uaf_violations == 0`, `unquarantined_inflight_frees == 0`, `in_use_pages + quarantined_pages + free_pages == total_pages`, no negative counts. Pages with live or cancelled-but-undrained SQEs must remain quarantined until their CQE retires. | Early free on cancel; late CQE overwrite of a reused destination page |
| **I10** | **Precision & Codebook-Epoch Fidelity** | `precision_epoch_mismatches == 0`. Every non-cancelled polled read CQE must return the exact `(bpw, codebook_epoch)` snapshot expected by its SQE (CoW isolation across concurrent compaction). | Async compaction epoch skew; silent progressive-refinement bitrate mismatch |
| **I11** | **Packed 4 KiB Extent Sibling Conservation** | `sibling_corruptions == 0`, `leaked_extents == 0`; at quiesce: `inflight_sqes == 0`, `pending_cqes == 0`, `quarantined_pages == 0`. | Shared-extent sibling eviction; torn partial compaction rollback leak |

---

## 3. Unified Reference Protocol (`CompressedPolledAdapter`)

Implementations plug into the pure-CPU fuzzer and delta-debugging shrinker via a minimal 10-method protocol defined in `kv_lifecycle.compressed_polled_io`:

- `snapshot() -> CompressedPolledSnapshot`
- `pack_tile(tile_id, bpw, codebook_epoch=0) -> (extent_id, offset)`
- `pin_tile(tile_id) -> bool` / `unpin_tile(tile_id) -> bool`
- `compact_tile(tile_id, new_bpw, new_codebook_epoch, *, fail_midway=False) -> bool`
- `submit_polled_read(tile_id, *, expected_bpw=None, expected_epoch=None) -> PolledIOSQE | None`
- `cancel_sqe(sqe_id) -> bool`
- `free_dest_page(page_id) -> bool`
- `poll_complete(sqe_id) -> PolledIOCQE | None`
- `quiesce() -> None`

---

## 4. Ecosystem Integration Hook Points

| Ecosystem | Target Subsystem / Hook Point | Mapped Adapter / Invariants | Recommended CI Check |
|---|---|---|---|
| **vLLM** | Tiered KV connector offload / async DMA cancellation & disk cache block packing | `PolledNVMeRingAdapter` + `I9`, `I11` | Pure-CPU adapter test in scheduler CI (`< 1 s`, zero GPU) |
| **LMCache** | L2 disk/object backends & compressed serde hot→cold compaction | `TieredCompressedKVAdapter` + `I10`, `I11` | Assert atomic codebook-epoch swap & sibling ref-count conservation |
| **Mooncake** | Transfer Engine async RDMA/NVMe-oF batch cancellation & pooled extent lifetimes | `PolledNVMeRingAdapter` + `I9` | Verify quarantine-until-CQE-drain under cancel + retry |
| **NVIDIA NIXL** | GDS / NVMe / RDMA one-sided async handle release & callback quarantine | `PolledNVMeRingAdapter` + `I9` | Verify generation-fenced destination buffer reuse |
| **SGLang HiCache** | Hierarchical L1/L2/L3 KV cache tiering & background compression | `TieredCompressedKVAdapter` + `I10`, `I11` | Verify CoW snapshot isolation during background compaction |
| **mlx-lm** | Apple Silicon dynamic-sensitivity mixed-bitrate plans (`estimate_sensitivities`) streamed from NVMe | `VariableBitrateExtentAdapter` + `I9`, `I10`, `I11` | `MlxFtqNVMeStreamer` CRC32 & `F_NOCACHE` polled streaming test |

---

## 5. Verification & Reproduction

Run the standalone pure-CPU conformance suite and benchmark in `< 1 s`:

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_compressed_polled_io.py
PYTHONPATH=src python3 -c "from kv_lifecycle.compressed_polled_io import run_compressed_polled_benchmark; print(run_compressed_polled_benchmark(stress_seeds=200))"
```

Every fault class in `COMPRESSED_FAULT_MODELS` passes silently under naive crash-only execution (`0/6`), yet is deterministically caught (`6/6`) and delta-shrunk to a minimal reproducer by `I9–I11`.
