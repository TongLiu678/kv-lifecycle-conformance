"""CLI demo running the I1–I5 conformance suite on ReferenceKVManager and fault models."""

from kv_lifecycle.fault_models import FAULT_MODELS
from kv_lifecycle.fuzzer import FuzzConfig, run_conformance_suite
from kv_lifecycle.reference import ReferenceKVManager


def main() -> int:
    config = FuzzConfig(num_seeds=100, ops_per_seed=120, total_blocks=16)
    print("KV Offload Lifecycle Conformance Suite (I1–I5, Pure CPU)")
    print("=" * 72)

    ref_result = run_conformance_suite(ReferenceKVManager, config)
    status = "PASS" if ref_result.passed else f"FAIL ({ref_result.failed_invariant})"
    print(
        f"[reference] {'ReferenceKVManager':<28} | {status:<14} | "
        f"{ref_result.elapsed_ms:6.1f} ms | 100 seeds x 120 ops"
    )
    if not ref_result.passed:
        print(f"  unexpected failure: {ref_result.error}")
        return 1

    all_caught = True
    for name, (cls, expected_inv, upstream_ref, _) in FAULT_MODELS.items():
        res = run_conformance_suite(cls, config)
        if res.passed:
            all_caught = False
            print(f"[fault]     {name:<28} | MISSED         | expected {expected_inv}")
        else:
            caught = f"CAUGHT ({res.failed_invariant})"
            print(
                f"[fault]     {name:<28} | {caught:<14} | "
                f"{res.elapsed_ms:6.1f} ms | {upstream_ref}"
            )
    return 0 if all_caught else 1


if __name__ == "__main__":
    raise SystemExit(main())
