"""Pure-CPU lookahead SSD prefetch and shared-SSD tiering lifecycle adapter."""

from kv_lifecycle.adapter import EpochStatus, PoolSnapshot
from kv_lifecycle.reference import ReferenceKVManager


class LookaheadSSDOffloadAdapter(ReferenceKVManager):
    """Models async lookahead NVMe prefetch, HBM quota holds, and cross-node SSD restore.

    Enforces:
    - I1: cancelled/zero-hit lookahead prefetch descriptors release all staged HBM pins and handles.
    - I2: cold blocks held for SSD flush remain subset-safe when re-touched by active decode steps.
    - I3: reset/preemption aborts in-flight lookahead reads idempotently with zero uncomputed hashes.
    - I4: cross-node session restore from shared SSD preserves sticky weight-epoch taint.
    """

    def __init__(self, total_blocks: int = 16) -> None:
        super().__init__(total_blocks=total_blocks)
        self._inflight_prefetches: dict[str, list[int]] = {}
        self._restored_ssd_epochs: dict[str, str | None] = {}

    def lookup_and_commit(self, req_id: str, num_keys: int) -> bool:
        committed = super().lookup_and_commit(req_id, num_keys)
        if committed:
            req = self._requests.get(req_id)
            if req is not None:
                self._inflight_prefetches[req_id] = list(req.staged_plan_pins)
                self._restored_ssd_epochs[req_id] = self._current_epoch
        return committed

    def drop_or_zero_hit(self, req_id: str) -> None:
        self._inflight_prefetches.pop(req_id, None)
        self._restored_ssd_epochs.pop(req_id, None)
        super().drop_or_zero_hit(req_id)

    def preempt_request(self, req_id: str) -> None:
        self._inflight_prefetches.pop(req_id, None)
        self._restored_ssd_epochs.pop(req_id, None)
        super().preempt_request(req_id)

    def finish_request(self, req_id: str) -> None:
        self._inflight_prefetches.pop(req_id, None)
        self._restored_ssd_epochs.pop(req_id, None)
        super().finish_request(req_id)

    def reset(self) -> None:
        self._inflight_prefetches.clear()
        self._restored_ssd_epochs.clear()
        super().reset()


class PrefetchCancelHandleLeakFault(LookaheadSSDOffloadAdapter):
    """Fault model: cancelling a zero-hit lookahead SSD prefetch leaks its handle and pins (I1)."""

    def drop_or_zero_hit(self, req_id: str) -> None:
        staged = self._inflight_prefetches.pop(req_id, None)
        if staged:
            # Simulates dropping the host request while leaving the NVMe prefetch descriptor
            # and staged HBM destination pins attached.
            self._leaked_handles += 1
            return
        super().drop_or_zero_hit(req_id)


class QuotaEvictionHoldFault(LookaheadSSDOffloadAdapter):
    """Fault model: HBM quota shrink double-counts re-touched held blocks in snapshot (I2)."""

    def snapshot(self) -> PoolSnapshot:
        snap = super().snapshot()
        # Bug: counts every block in _reuse_holds as `held`, even those already re-touched (ref_cnt > 0).
        double_counted = sum(
            1 for bid in self._reuse_holds if self._blocks[bid].ref_cnt > 0
        )
        if double_counted == 0:
            return snap
        return PoolSnapshot(
            total_blocks=snap.total_blocks,
            in_use=snap.in_use,
            held=snap.held + double_counted,
            free=snap.free,
            min_ref_cnt=snap.min_ref_cnt,
            pending_plans=snap.pending_plans,
            leaked_handles=snap.leaked_handles,
            active_transfers=snap.active_transfers,
            uncomputed_cached_hashes=snap.uncomputed_cached_hashes,
        )


class CrossNodeRestoreEpochFault(LookaheadSSDOffloadAdapter):
    """Fault model: cross-node SSD restore checks only current==initial epoch instead of sticky taint (I4)."""

    def advance_prefill(self, req_id: str, tokens: int) -> EpochStatus:
        status = super().advance_prefill(req_id, tokens)
        if status.ever_mixed and status.current_epoch == status.initial_epoch:
            return EpochStatus(
                req_id=status.req_id,
                computed_tokens=status.computed_tokens,
                initial_epoch=status.initial_epoch,
                current_epoch=status.current_epoch,
                ever_mixed=status.ever_mixed,
                reported_tainted=False,
            )
        return status
