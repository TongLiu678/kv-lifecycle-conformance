"""Invariant checkers for the Unified KV Offload Lifecycle Contract (I1–I5)."""

from collections.abc import Sequence

from kv_lifecycle.adapter import EpochStatus, PoolSnapshot


class InvariantViolation(AssertionError):
    """Raised when an adapter breaks one of invariants I1–I5."""

    def __init__(
        self,
        invariant: str,
        message: str,
        *,
        seed: int | None = None,
        trace: Sequence[str] = (),
    ) -> None:
        self.invariant = invariant
        self.message = message
        self.seed = seed
        self.trace = list(trace)
        seed_info = f" (seed={seed})" if seed is not None else ""
        tail = "\n  trace: " + " -> ".join(self.trace[-12:]) if self.trace else ""
        super().__init__(f"[{invariant}]{seed_info} {message}{tail}")


def check_i1_conservation(
    snap: PoolSnapshot,
    context: str,
    *,
    seed: int | None = None,
    trace: Sequence[str] = (),
) -> None:
    """I1: Zero-hit fallbacks and submit failures release 100% of plans and handles."""
    if snap.pending_plans != 0 or snap.leaked_handles != 0:
        raise InvariantViolation(
            "I1",
            (
                f"{context}: expected pending_plans==0 and leaked_handles==0, "
                f"got pending_plans={snap.pending_plans}, leaked_handles={snap.leaked_handles}"
            ),
            seed=seed,
            trace=trace,
        )


def check_i2_accounting(
    snap: PoolSnapshot,
    *,
    seed: int | None = None,
    trace: Sequence[str] = (),
) -> None:
    """I2: Subset-safe capacity accounting: 1 + in_use + held + free == total_blocks."""
    if snap.min_ref_cnt < 0:
        raise InvariantViolation(
            "I2",
            f"negative block ref_cnt observed: min_ref_cnt={snap.min_ref_cnt}",
            seed=seed,
            trace=trace,
        )
    if snap.free < 0 or snap.in_use < 0 or snap.held < 0:
        raise InvariantViolation(
            "I2",
            f"negative capacity counter: in_use={snap.in_use}, held={snap.held}, free={snap.free}",
            seed=seed,
            trace=trace,
        )
    accounted = 1 + snap.in_use + snap.held + snap.free
    if accounted != snap.total_blocks:
        raise InvariantViolation(
            "I2",
            (
                f"accounting identity broken: 1 + {snap.in_use} + {snap.held} + {snap.free} "
                f"= {accounted} != total_blocks({snap.total_blocks})"
            ),
            seed=seed,
            trace=trace,
        )


def check_i3_reset_and_preemption(
    snap: PoolSnapshot,
    *,
    has_uncomputed_running: bool,
    seed: int | None = None,
    trace: Sequence[str] = (),
) -> None:
    """I3: Reset/abort idempotency and no uncomputed hashes stranded after preemption."""
    if snap.min_ref_cnt < 0:
        raise InvariantViolation(
            "I3",
            f"late/duplicate callback drove ref_cnt negative: min_ref_cnt={snap.min_ref_cnt}",
            seed=seed,
            trace=trace,
        )
    accounted = 1 + snap.in_use + snap.held + snap.free
    if accounted != snap.total_blocks:
        raise InvariantViolation(
            "I3",
            (
                f"post-reset/preemption accounting corruption: "
                f"1 + {snap.in_use} + {snap.held} + {snap.free} != {snap.total_blocks}"
            ),
            seed=seed,
            trace=trace,
        )
    if not has_uncomputed_running and snap.uncomputed_cached_hashes != 0:
        raise InvariantViolation(
            "I3",
            (
                f"uncomputed cached hashes remained in prefix cache after preemption/reset: "
                f"uncomputed_cached_hashes={snap.uncomputed_cached_hashes}"
            ),
            seed=seed,
            trace=trace,
        )


def check_i4_epoch_taint(
    status: EpochStatus,
    *,
    seed: int | None = None,
    trace: Sequence[str] = (),
) -> None:
    """I4: Epoch-taint monotonicity until num_computed_tokens == 0."""
    if status.ever_mixed and status.computed_tokens > 0 and not status.reported_tainted:
        raise InvariantViolation(
            "I4",
            (
                f"req={status.req_id} crossed weight epochs "
                f"(initial={status.initial_epoch}, current={status.current_epoch}) "
                f"with computed_tokens={status.computed_tokens} but reported_tainted=False"
            ),
            seed=seed,
            trace=trace,
        )


def check_i5_quiescence(
    snap: PoolSnapshot,
    *,
    seed: int | None = None,
    trace: Sequence[str] = (),
) -> None:
    """I5: Full pool and resource quiescence after draining and zero-token step."""
    check_i2_accounting(snap, seed=seed, trace=trace)
    expected_free = snap.total_blocks - 1
    if (
        snap.in_use != 0
        or snap.held != 0
        or snap.free != expected_free
        or snap.pending_plans != 0
        or snap.leaked_handles != 0
        or snap.active_transfers != 0
        or snap.uncomputed_cached_hashes != 0
    ):
        raise InvariantViolation(
            "I5",
            (
                f"non-quiescent teardown: in_use={snap.in_use}, held={snap.held}, "
                f"free={snap.free} (expected {expected_free}), pending_plans={snap.pending_plans}, "
                f"leaked_handles={snap.leaked_handles}, active_transfers={snap.active_transfers}, "
                f"uncomputed_cached_hashes={snap.uncomputed_cached_hashes}"
            ),
            seed=seed,
            trace=trace,
        )
