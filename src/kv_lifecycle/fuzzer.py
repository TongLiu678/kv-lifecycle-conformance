"""Targeted I1–I4 checks and randomized I5 state-machine conformance runner."""

from collections.abc import Callable
from dataclasses import dataclass, field
import random
import time

from kv_lifecycle.adapter import KVLifecycleAdapter
from kv_lifecycle.invariants import (
    InvariantViolation,
    check_i1_conservation,
    check_i2_accounting,
    check_i3_reset_and_preemption,
    check_i4_epoch_taint,
    check_i5_quiescence,
)


@dataclass(frozen=True)
class FuzzConfig:
    """Configuration for the pure-CPU conformance suite."""

    num_seeds: int = 100
    ops_per_seed: int = 120
    total_blocks: int = 16


@dataclass(frozen=True)
class ConformanceResult:
    """Outcome of running the I1–I5 suite against a backend adapter."""

    passed: bool
    failed_invariant: str | None = None
    seed: int | None = None
    error: str | None = None
    trace: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0


def run_targeted_contracts(
    factory: Callable[[int], KVLifecycleAdapter],
    *,
    total_blocks: int = 16,
) -> None:
    """Run deterministic targeted tests covering I1, I2, I3, and I4."""
    # I1a: zero-hit / early-return plan conservation
    mgr = factory(total_blocks)
    trace = ["lookup_and_commit(req-z, 2)", "drop_or_zero_hit(req-z)"]
    mgr.lookup_and_commit("req-z", 2)
    mgr.drop_or_zero_hit("req-z")
    mgr.zero_token_step()
    check_i1_conservation(mgr.snapshot(), "zero-hit fallback", trace=trace)
    mgr.finish_request("req-z")

    # I1b: submission failure resource conservation
    mgr = factory(total_blocks)
    trace = ["allocate_and_hash(req-err, 2)", "prepare_store(req-err, fail_on_submit=True)", "finish_request(req-err)"]
    bids = mgr.allocate_and_hash("req-err", 2)
    mgr.mark_computed("req-err")
    mgr.prepare_store("req-err", bids, fail_on_submit=True)
    mgr.finish_request("req-err")
    mgr.zero_token_step()
    check_i1_conservation(mgr.snapshot(), "transfer submission error", trace=trace)

    # I2: subset-safe capacity accounting when held blocks are re-touched
    mgr = factory(total_blocks)
    trace = [
        "allocate_and_hash(req-h, 3)",
        "mark_computed(req-h)",
        "unpin_with_hold(req-h)",
        "touch_block(req-h2, held[0])",
    ]
    mgr.allocate_and_hash("req-h", 3)
    mgr.mark_computed("req-h")
    held = mgr.unpin_with_hold("req-h")
    check_i2_accounting(mgr.snapshot(), trace=trace)
    if held:
        mgr.touch_block("req-h2", held[0])
        check_i2_accounting(mgr.snapshot(), trace=trace)

    # I3a: reset() vs late / duplicate async transfer callback idempotency
    mgr = factory(total_blocks)
    trace = ["allocate_and_hash(req-r, 2)", "prepare_store(req-r)", "reset()", "complete_transfer(tid)"]
    bids = mgr.allocate_and_hash("req-r", 2)
    mgr.mark_computed("req-r")
    tid = mgr.prepare_store("req-r", bids)
    mgr.reset()
    if tid is not None:
        mgr.complete_transfer(tid, success=True)
        mgr.complete_transfer(tid, success=True)
    check_i3_reset_and_preemption(mgr.snapshot(), has_uncomputed_running=False, trace=trace)

    # I3b: same-step priority preemption evicts uncomputed cached hashes
    mgr = factory(total_blocks)
    trace = ["allocate_and_hash(req-p, 3)", "preempt_request(req-p)"]
    mgr.allocate_and_hash("req-p", 3)
    mgr.preempt_request("req-p")
    check_i3_reset_and_preemption(mgr.snapshot(), has_uncomputed_running=False, trace=trace)

    # I4: sticky epoch taint across v1 -> unversioned -> v1 until num_computed_tokens == 0
    mgr = factory(total_blocks)
    trace = [
        "switch_weight_epoch(v1)",
        "advance_prefill(req-e, 16)",
        "switch_weight_epoch(None)",
        "advance_prefill(req-e, 16)",
        "switch_weight_epoch(v1)",
        "advance_prefill(req-e, 16)",
    ]
    mgr.switch_weight_epoch("v1")
    mgr.advance_prefill("req-e", 16)
    mgr.switch_weight_epoch(None)
    mgr.advance_prefill("req-e", 16)
    mgr.switch_weight_epoch("v1")
    status = mgr.advance_prefill("req-e", 16)
    check_i4_epoch_taint(status, trace=trace)


def run_fuzz_seed(
    factory: Callable[[int], KVLifecycleAdapter],
    seed: int,
    *,
    ops_per_seed: int = 120,
    total_blocks: int = 16,
) -> None:
    """Run one randomized multi-actor state-machine seed checking I2, I3, and I5 quiescence."""
    rng = random.Random(seed)
    mgr = factory(total_blocks)
    trace: list[str] = []
    req_pool = [f"req-{i}" for i in range(6)]
    active_reqs: set[str] = set()
    uncomputed_reqs: set[str] = set()
    req_blocks: dict[str, list[int]] = {}
    held_blocks: list[int] = []
    transfer_ids: list[int] = []

    for step in range(ops_per_seed):
        op = rng.choice(
            [
                "alloc",
                "mark_computed",
                "touch",
                "unpin_hold",
                "release_hold",
                "lookup_commit",
                "drop_hit",
                "store",
                "store_fail",
                "complete_xfer",
                "preempt",
                "finish",
                "reset",
            ]
        )
        req_id = rng.choice(req_pool)

        if op == "alloc":
            k = rng.randint(1, 3)
            bids = mgr.allocate_and_hash(req_id, k)
            trace.append(f"allocate_and_hash({req_id}, {k})->{len(bids)}")
            if bids:
                active_reqs.add(req_id)
                uncomputed_reqs.add(req_id)
                req_blocks.setdefault(req_id, []).extend(bids)
        elif op == "mark_computed":
            mgr.mark_computed(req_id)
            uncomputed_reqs.discard(req_id)
            trace.append(f"mark_computed({req_id})")
        elif op == "touch":
            candidates = held_blocks or [bid for bs in req_blocks.values() for bid in bs]
            if candidates:
                bid = rng.choice(candidates)
                if mgr.touch_block(req_id, bid):
                    active_reqs.add(req_id)
                    req_blocks.setdefault(req_id, []).append(bid)
                    trace.append(f"touch_block({req_id}, {bid})")
        elif op == "unpin_hold":
            held = mgr.unpin_with_hold(req_id)
            if held:
                uncomputed_reqs.discard(req_id)
                req_blocks.pop(req_id, None)
                held_blocks.extend(held)
            trace.append(f"unpin_with_hold({req_id})->{len(held)}")
        elif op == "release_hold":
            if held_blocks:
                bid = held_blocks.pop(rng.randrange(len(held_blocks)))
                mgr.release_hold(bid)
                trace.append(f"release_hold({bid})")
        elif op == "lookup_commit":
            k = rng.randint(1, 2)
            ok = mgr.lookup_and_commit(req_id, k)
            if ok:
                active_reqs.add(req_id)
            trace.append(f"lookup_and_commit({req_id}, {k})->{ok}")
        elif op == "drop_hit":
            mgr.drop_or_zero_hit(req_id)
            trace.append(f"drop_or_zero_hit({req_id})")
        elif op == "store":
            bids = req_blocks.get(req_id, [])
            if bids:
                tid = mgr.prepare_store(req_id, bids[:2], fail_on_submit=False)
                if tid is not None:
                    transfer_ids.append(tid)
                trace.append(f"prepare_store({req_id})->{tid}")
        elif op == "store_fail":
            bids = req_blocks.get(req_id, [])
            if bids:
                mgr.prepare_store(req_id, bids[:2], fail_on_submit=True)
                trace.append(f"prepare_store({req_id}, fail=True)")
        elif op == "complete_xfer":
            if transfer_ids:
                tid = rng.choice(transfer_ids)
                mgr.complete_transfer(tid, success=rng.choice([True, False]))
                trace.append(f"complete_transfer({tid})")
        elif op == "preempt":
            mgr.preempt_request(req_id)
            uncomputed_reqs.discard(req_id)
            req_blocks.pop(req_id, None)
            trace.append(f"preempt_request({req_id})")
        elif op == "finish":
            mgr.finish_request(req_id)
            active_reqs.discard(req_id)
            uncomputed_reqs.discard(req_id)
            req_blocks.pop(req_id, None)
            trace.append(f"finish_request({req_id})")
        elif op == "reset":
            mgr.reset()
            uncomputed_reqs.clear()
            held_blocks.clear()
            trace.append("reset()")

        snap = mgr.snapshot()
        check_i2_accounting(snap, seed=seed, trace=trace)
        check_i3_reset_and_preemption(
            snap,
            has_uncomputed_running=bool(uncomputed_reqs),
            seed=seed,
            trace=trace,
        )

    # Drain everything cleanly to verify I5 full quiescence
    for tid in transfer_ids:
        mgr.complete_transfer(tid, success=True)
    for bid in held_blocks:
        mgr.release_hold(bid)
    for req_id in list(active_reqs) + req_pool:
        mgr.finish_request(req_id)
    mgr.zero_token_step()
    trace.append("teardown_drain->zero_token_step()")
    check_i5_quiescence(mgr.snapshot(), seed=seed, trace=trace)


def run_conformance_suite(
    factory: Callable[[int], KVLifecycleAdapter],
    config: FuzzConfig = FuzzConfig(),
) -> ConformanceResult:
    """Run I1–I4 targeted contracts followed by I5 multi-seed randomized fuzzing."""
    start = time.perf_counter()
    try:
        run_targeted_contracts(factory, total_blocks=config.total_blocks)
        for seed in range(config.num_seeds):
            run_fuzz_seed(
                factory,
                seed,
                ops_per_seed=config.ops_per_seed,
                total_blocks=config.total_blocks,
            )
    except InvariantViolation as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ConformanceResult(
            passed=False,
            failed_invariant=exc.invariant,
            seed=exc.seed,
            error=exc.message,
            trace=exc.trace,
            elapsed_ms=elapsed_ms,
        )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return ConformanceResult(passed=True, elapsed_ms=elapsed_ms)
