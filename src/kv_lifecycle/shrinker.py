"""Replayable structured operation recorder and delta-debugging counterexample shrinker."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import random
from typing import Any

from kv_lifecycle.adapter import KVLifecycleAdapter
from kv_lifecycle.fuzzer import FuzzConfig
from kv_lifecycle.invariants import (
    InvariantViolation,
    check_i1_conservation,
    check_i2_accounting,
    check_i3_reset_and_preemption,
    check_i4_epoch_taint,
    check_i5_quiescence,
)


@dataclass(frozen=True)
class FuzzOp:
    """Single deterministic replayable adapter transition."""

    name: str
    args: tuple[Any, ...] = ()

    def format(self) -> str:
        arg_str = ", ".join(repr(a) for a in self.args)
        return f"{self.name}({arg_str})"


@dataclass(frozen=True)
class ShrinkResult:
    """Result of minimizing a failing lifecycle operation sequence."""

    original_len: int
    shrunk_len: int
    shrunk_ops: list[FuzzOp]
    failed_invariant: str
    error: str


def generate_seed_ops(seed: int, ops_per_seed: int = 120) -> list[FuzzOp]:
    """Generate a deterministic structured operation trace for ``seed``."""
    rng = random.Random(seed)
    req_pool = [f"req-{i}" for i in range(6)]
    ops: list[FuzzOp] = []
    for _ in range(ops_per_seed):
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
            ops.append(FuzzOp("alloc", (req_id, rng.randint(1, 3))))
        elif op in ("mark_computed", "unpin_hold", "drop_hit", "store", "store_fail", "preempt", "finish"):
            ops.append(FuzzOp(op, (req_id,)))
        elif op == "lookup_commit":
            ops.append(FuzzOp("lookup_commit", (req_id, rng.randint(1, 2))))
        elif op == "touch":
            ops.append(FuzzOp("touch", (req_id, rng.randint(0, 63))))
        elif op == "release_hold":
            ops.append(FuzzOp("release_hold", (rng.randint(0, 63),)))
        elif op == "complete_xfer":
            ops.append(FuzzOp("complete_xfer", (rng.randint(0, 63), rng.choice([True, False]))))
        elif op == "reset":
            ops.append(FuzzOp("reset", ()))
    return ops


def targeted_contract_ops() -> list[tuple[str, list[FuzzOp]]]:
    """Return replayable op sequences corresponding to targeted contracts I1–I4."""
    return [
        (
            "I1",
            [
                FuzzOp("lookup_commit", ("req-z", 2)),
                FuzzOp("drop_hit", ("req-z",)),
                FuzzOp("check_i1", ("zero-hit fallback",)),
                FuzzOp("finish", ("req-z",)),
            ],
        ),
        (
            "I1",
            [
                FuzzOp("alloc", ("req-err", 2)),
                FuzzOp("mark_computed", ("req-err",)),
                FuzzOp("store_fail", ("req-err",)),
                FuzzOp("finish", ("req-err",)),
                FuzzOp("check_i1", ("transfer submission error",)),
            ],
        ),
        (
            "I2",
            [
                FuzzOp("alloc", ("req-h", 3)),
                FuzzOp("mark_computed", ("req-h",)),
                FuzzOp("unpin_hold", ("req-h",)),
                FuzzOp("touch", ("req-h2", 0)),
            ],
        ),
        (
            "I3",
            [
                FuzzOp("alloc", ("req-r", 2)),
                FuzzOp("mark_computed", ("req-r",)),
                FuzzOp("store", ("req-r",)),
                FuzzOp("reset", ()),
                FuzzOp("complete_xfer", (0, True)),
                FuzzOp("complete_xfer", (0, True)),
            ],
        ),
        (
            "I3",
            [
                FuzzOp("alloc", ("req-p", 3)),
                FuzzOp("preempt", ("req-p",)),
            ],
        ),
        (
            "I4",
            [
                FuzzOp("switch_epoch", ("v1",)),
                FuzzOp("advance_prefill", ("req-e", 16)),
                FuzzOp("switch_epoch", (None,)),
                FuzzOp("advance_prefill", ("req-e", 16)),
                FuzzOp("switch_epoch", ("v1",)),
                FuzzOp("advance_prefill", ("req-e", 16)),
            ],
        ),
    ]


def replay_ops(
    factory: Callable[[int], KVLifecycleAdapter],
    ops: Sequence[FuzzOp],
    *,
    total_blocks: int = 16,
    check_invariants: bool = True,
) -> InvariantViolation | None:
    """Replay ``ops`` on a fresh adapter instance and return the first violation, if any."""
    mgr = factory(total_blocks)
    trace: list[str] = []
    active_reqs: set[str] = set()
    uncomputed_reqs: set[str] = set()
    req_blocks: dict[str, list[int]] = {}
    held_blocks: list[int] = []
    transfer_ids: list[int] = []

    try:
        for op in ops:
            trace.append(op.format())
            if op.name == "alloc":
                req_id, k = op.args
                bids = mgr.allocate_and_hash(req_id, k)
                if bids:
                    active_reqs.add(req_id)
                    uncomputed_reqs.add(req_id)
                    req_blocks.setdefault(req_id, []).extend(bids)
            elif op.name == "mark_computed":
                req_id = op.args[0]
                mgr.mark_computed(req_id)
                uncomputed_reqs.discard(req_id)
            elif op.name == "touch":
                req_id, idx = op.args
                candidates = held_blocks or [bid for bs in req_blocks.values() for bid in bs]
                if candidates:
                    bid = candidates[idx % len(candidates)]
                    if mgr.touch_block(req_id, bid):
                        active_reqs.add(req_id)
                        req_blocks.setdefault(req_id, []).append(bid)
            elif op.name == "unpin_hold":
                req_id = op.args[0]
                held = mgr.unpin_with_hold(req_id)
                if held:
                    uncomputed_reqs.discard(req_id)
                    req_blocks.pop(req_id, None)
                    held_blocks.extend(held)
            elif op.name == "release_hold":
                idx = op.args[0]
                if held_blocks:
                    bid = held_blocks.pop(idx % len(held_blocks))
                    mgr.release_hold(bid)
            elif op.name == "lookup_commit":
                req_id, k = op.args
                if mgr.lookup_and_commit(req_id, k):
                    active_reqs.add(req_id)
            elif op.name == "drop_hit":
                mgr.drop_or_zero_hit(op.args[0])
            elif op.name == "store":
                req_id = op.args[0]
                bids = req_blocks.get(req_id, [])
                if bids:
                    tid = mgr.prepare_store(req_id, bids[:2], fail_on_submit=False)
                    if tid is not None:
                        transfer_ids.append(tid)
            elif op.name == "store_fail":
                req_id = op.args[0]
                bids = req_blocks.get(req_id, [])
                if bids:
                    mgr.prepare_store(req_id, bids[:2], fail_on_submit=True)
            elif op.name == "complete_xfer":
                idx, success = op.args
                if transfer_ids:
                    tid = transfer_ids[idx % len(transfer_ids)]
                    mgr.complete_transfer(tid, success=success)
            elif op.name == "preempt":
                req_id = op.args[0]
                mgr.preempt_request(req_id)
                uncomputed_reqs.discard(req_id)
                req_blocks.pop(req_id, None)
            elif op.name == "finish":
                req_id = op.args[0]
                mgr.finish_request(req_id)
                active_reqs.discard(req_id)
                uncomputed_reqs.discard(req_id)
                req_blocks.pop(req_id, None)
            elif op.name == "reset":
                mgr.reset()
                uncomputed_reqs.clear()
                held_blocks.clear()
            elif op.name == "switch_epoch":
                mgr.switch_weight_epoch(op.args[0])
            elif op.name == "advance_prefill":
                req_id, tokens = op.args
                status = mgr.advance_prefill(req_id, tokens)
                if check_invariants:
                    check_i4_epoch_taint(status, trace=trace)
            elif op.name == "check_i1":
                mgr.zero_token_step()
                if check_invariants:
                    check_i1_conservation(mgr.snapshot(), op.args[0], trace=trace)
            else:
                raise ValueError(f"Unknown FuzzOp: {op.name!r}")

            if check_invariants:
                snap = mgr.snapshot()
                if op.name in ("complete_xfer", "reset", "preempt"):
                    check_i3_reset_and_preemption(
                        snap,
                        has_uncomputed_running=bool(uncomputed_reqs),
                        trace=trace,
                    )
                check_i2_accounting(snap, trace=trace)
                check_i3_reset_and_preemption(
                    snap,
                    has_uncomputed_running=bool(uncomputed_reqs),
                    trace=trace,
                )

        if check_invariants:
            for tid in transfer_ids:
                mgr.complete_transfer(tid, success=True)
            for bid in held_blocks:
                mgr.release_hold(bid)
            for req_id in list(active_reqs) + [f"req-{i}" for i in range(6)]:
                mgr.finish_request(req_id)
            mgr.zero_token_step()
            trace.append("teardown_drain->zero_token_step()")
            check_i5_quiescence(mgr.snapshot(), trace=trace)
    except InvariantViolation as exc:
        return exc
    return None


def shrink_counterexample(
    factory: Callable[[int], KVLifecycleAdapter],
    ops: Sequence[FuzzOp],
    *,
    target_invariant: str | None = None,
    total_blocks: int = 16,
) -> ShrinkResult:
    """Minimize a failing ``FuzzOp`` sequence using chunk-removal delta debugging."""
    initial = replay_ops(factory, ops, total_blocks=total_blocks)
    if initial is None:
        raise ValueError("Cannot shrink a passing operation sequence")
    inv = target_invariant or initial.invariant

    current = list(ops)
    chunk = max(1, len(current) // 2)
    while chunk >= 1 and len(current) > 1:
        changed = False
        idx = 0
        while idx < len(current) and len(current) > 1:
            candidate = current[:idx] + current[idx + chunk :]
            if candidate:
                res = replay_ops(factory, candidate, total_blocks=total_blocks)
                if res is not None and res.invariant == inv:
                    current = candidate
                    changed = True
                    continue
            idx += chunk
        if not changed:
            if chunk == 1:
                break
            chunk = max(1, chunk // 2)

    final_err = replay_ops(factory, current, total_blocks=total_blocks)
    assert final_err is not None
    return ShrinkResult(
        original_len=len(ops),
        shrunk_len=len(current),
        shrunk_ops=current,
        failed_invariant=final_err.invariant,
        error=final_err.message,
    )


def find_and_shrink_fault(
    factory: Callable[[int], KVLifecycleAdapter],
    config: FuzzConfig = FuzzConfig(num_seeds=50, ops_per_seed=120, total_blocks=16),
) -> ShrinkResult | None:
    """Locate the first failing sequence (targeted or fuzz seed) and shrink it."""
    for _, t_ops in targeted_contract_ops():
        err = replay_ops(factory, t_ops, total_blocks=config.total_blocks)
        if err is not None:
            return shrink_counterexample(
                factory, t_ops, target_invariant=err.invariant, total_blocks=config.total_blocks
            )
    for seed in range(config.num_seeds):
        f_ops = generate_seed_ops(seed, config.ops_per_seed)
        err = replay_ops(factory, f_ops, total_blocks=config.total_blocks)
        if err is not None:
            return shrink_counterexample(
                factory, f_ops, target_invariant=err.invariant, total_blocks=config.total_blocks
            )
    return None
