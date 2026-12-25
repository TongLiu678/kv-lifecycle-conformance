"""Pure-CPU benchmark comparing naive crash-only fuzzing vs. I1–I5 contract conformance."""

import argparse
import json
from pathlib import Path
import time
from typing import Any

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
from kv_lifecycle.fault_models import FAULT_MODELS
from kv_lifecycle.fuzzer import FuzzConfig, run_conformance_suite
from kv_lifecycle.reference import ReferenceKVManager
from kv_lifecycle.shrinker import (
    find_and_shrink_fault,
    generate_seed_ops,
    replay_ops,
)

CLEAN_ADAPTERS: list[tuple[str, type[ReferenceKVManager]]] = [
    ("ReferenceKVManager", ReferenceKVManager),
    ("MooncakeConnectorAdapter", MooncakeConnectorAdapter),
    ("LMCacheL2Adapter", LMCacheL2Adapter),
    ("HybridMambaOffloadAdapter", HybridMambaOffloadAdapter),
    ("TieringStoreAdapter", TieringStoreAdapter),
    ("MultiGroupHybridAdapter", MultiGroupHybridAdapter),
    ("DiskOffloadAdapter", DiskOffloadAdapter),
    ("LookaheadSSDOffloadAdapter", LookaheadSSDOffloadAdapter),
    ("TreePrefixSSDAdapter", TreePrefixSSDAdapter),
]

ALL_FAULTS: list[tuple[str, type[ReferenceKVManager], str]] = [
    *((name, cls, inv) for name, (cls, inv, _, _) in FAULT_MODELS.items()),
    ("mooncake-missing-fallback", MooncakeMissingFallbackFault, "I1"),
    ("lmcache-unlocked-delete", LMCacheUnlockedDeleteFault, "I1"),
    ("hybrid-mamba-bounds", HybridMambaBoundsFault, "I3"),
    ("tiering-store-rollback", TieringStoreRollbackFault, "I1"),
    ("multigroup-load-failure", MultiGroupLoadFailureFault, "I1"),
    ("disk-silent-failure", DiskSilentFailureFault, "I1"),
    ("prefetch-cancel-leak", PrefetchCancelHandleLeakFault, "I1"),
    ("quota-eviction-hold", QuotaEvictionHoldFault, "I2"),
    ("cross-node-restore-epoch", CrossNodeRestoreEpochFault, "I4"),
    ("tree-parent-evict-active", TreeParentEvictWhileChildActiveFault, "I3"),
    ("branch-fork-prefetch-leak", BranchForkPrefetchLeakFault, "I1"),
]


def _run_naive_crash_only(
    factory: type[ReferenceKVManager],
    *,
    num_seeds: int,
    ops_per_seed: int,
    total_blocks: int,
) -> bool:
    """Return True if naive crash-only random fuzzing raises an uncaught runtime exception."""
    for seed in range(num_seeds):
        ops = generate_seed_ops(seed, ops_per_seed)
        try:
            replay_ops(factory, ops, total_blocks=total_blocks, check_invariants=False)
        except Exception:
            return True
    return False


def run_benchmark(
    *,
    stress_seeds: int = 1000,
    ops_per_seed: int = 120,
    fault_seeds: int = 30,
    total_blocks: int = 16,
) -> dict[str, Any]:
    """Run clean-adapter false-positive sweep and 17-fault naive-vs-contract comparison."""
    clean_results: list[dict[str, Any]] = []
    false_positives = 0
    total_clean_seeds = 0
    total_ops_clean = 0

    for name, cls in CLEAN_ADAPTERS:
        res = run_conformance_suite(
            cls,
            FuzzConfig(num_seeds=stress_seeds, ops_per_seed=ops_per_seed, total_blocks=total_blocks),
        )
        total_clean_seeds += stress_seeds
        total_ops_clean += stress_seeds * ops_per_seed
        if not res.passed:
            false_positives += 1
        clean_results.append(
            {
                "adapter": name,
                "seeds": stress_seeds,
                "ops": stress_seeds * ops_per_seed,
                "passed": res.passed,
                "elapsed_ms": round(res.elapsed_ms, 2),
                "error": res.error,
            }
        )

    fault_results: list[dict[str, Any]] = []
    naive_caught = 0
    contract_caught = 0

    for name, cls, expected_inv in ALL_FAULTS:
        t0 = time.perf_counter()
        naive_hit = _run_naive_crash_only(
            cls, num_seeds=fault_seeds, ops_per_seed=ops_per_seed, total_blocks=total_blocks
        )
        naive_ms = (time.perf_counter() - t0) * 1000.0
        if naive_hit:
            naive_caught += 1

        cfg = FuzzConfig(num_seeds=fault_seeds, ops_per_seed=ops_per_seed, total_blocks=total_blocks)
        res = run_conformance_suite(cls, cfg)
        hit = (not res.passed) and (res.failed_invariant == expected_inv)
        if hit:
            contract_caught += 1

        shrunk = find_and_shrink_fault(cls, cfg)
        fault_results.append(
            {
                "fault": name,
                "expected_invariant": expected_inv,
                "naive_crash_caught": naive_hit,
                "naive_elapsed_ms": round(naive_ms, 2),
                "contract_caught": hit,
                "caught_invariant": res.failed_invariant,
                "contract_elapsed_ms": round(res.elapsed_ms, 2),
                "original_trace_len": None if shrunk is None else shrunk.original_len,
                "shrunk_trace_len": None if shrunk is None else shrunk.shrunk_len,
            }
        )

    return {
        "stress_seeds_per_adapter": stress_seeds,
        "ops_per_seed": ops_per_seed,
        "total_clean_adapters": len(CLEAN_ADAPTERS),
        "total_clean_seeds": total_clean_seeds,
        "total_clean_ops": total_ops_clean,
        "false_positives": false_positives,
        "total_fault_models": len(ALL_FAULTS),
        "naive_caught": naive_caught,
        "contract_caught": contract_caught,
        "clean_adapters": clean_results,
        "fault_models": fault_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark I1–I5 conformance vs. naive crash-only fuzzing.")
    parser.add_argument("--stress-seeds", type=int, default=1000)
    parser.add_argument("--ops-per-seed", type=int, default=120)
    parser.add_argument("--fault-seeds", type=int, default=30)
    parser.add_argument("--out-json", default="")
    args = parser.parse_args(argv)

    report = run_benchmark(
        stress_seeds=args.stress_seeds,
        ops_per_seed=args.ops_per_seed,
        fault_seeds=args.fault_seeds,
    )
    print(
        f"Clean adapters: {report['total_clean_adapters']} | "
        f"Total seeds: {report['total_clean_seeds']} ({report['total_clean_ops']:,} ops) | "
        f"False positives: {report['false_positives']}"
    )
    print(
        f"Fault models: {report['total_fault_models']} | "
        f"Naive crash-only caught: {report['naive_caught']}/{report['total_fault_models']} | "
        f"I1-I5 caught: {report['contract_caught']}/{report['total_fault_models']}"
    )
    print("-" * 82)
    print(f"{'Fault':<28} | {'Inv':>3} | {'Naive':>6} | {'I1-I5':>6} | {'ms':>6} | {'Raw->Shrunk'}")
    print("-" * 82)
    for row in report["fault_models"]:
        sh = "-" if row["shrunk_trace_len"] is None else f"{row['original_trace_len']}->{row['shrunk_trace_len']}"
        print(
            f"{row['fault']:<28} | {row['expected_invariant']:>3} | "
            f"{'YES' if row['naive_crash_caught'] else 'no':>6} | "
            f"{'YES' if row['contract_caught'] else 'NO':>6} | "
            f"{row['contract_elapsed_ms']:>6.2f} | {sh}"
        )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
    return 0 if (report["false_positives"] == 0 and report["contract_caught"] == report["total_fault_models"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
