"""Minimal fault models reproducing real upstream KV offload lifecycle bugs."""

from kv_lifecycle.adapter import EpochStatus, PoolSnapshot
from kv_lifecycle.reference import ReferenceKVManager, _EpochTrack


class ZeroHitPinLeakAdapter(ReferenceKVManager):
    """Reproduces vLLM #73351 / LMCache #7405: zero-hit / early-return skips plan pin release."""

    def drop_or_zero_hit(self, req_id: str) -> None:
        # Bug: returns without releasing staged_plan_pins.
        return


class SubmitExceptionHandleLeakAdapter(ReferenceKVManager):
    """Reproduces vLLM #73333 / Mooncake #6308: submit exception leaks handles & pins."""

    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None:
        if not block_ids:
            return None
        for bid in block_ids:
            self._inc_ref(bid)
        if fail_on_submit:
            # Bug: acquires handle/pin before raising/returning None, never cleans up.
            self._leaked_handles += 1
            return None
        return super().prepare_store(req_id, block_ids, fail_on_submit=False)


class HoldDoubleSubtractAdapter(ReferenceKVManager):
    """Reproduces vLLM #73380 review: unconditionally subtracting len(_reuse_holds) in free count."""

    def snapshot(self) -> PoolSnapshot:
        snap = super().snapshot()
        # Bug: counts held blocks that were re-touched (ref_cnt > 0) as still reducing free.
        re_touched_holds = sum(
            1 for bid in self._reuse_holds if self._blocks[bid].ref_cnt > 0
        )
        return PoolSnapshot(
            total_blocks=snap.total_blocks,
            in_use=snap.in_use,
            held=snap.held,
            free=snap.free - re_touched_holds,
            min_ref_cnt=snap.min_ref_cnt,
            pending_plans=snap.pending_plans,
            leaked_handles=snap.leaked_handles,
            active_transfers=snap.active_transfers,
            uncomputed_cached_hashes=snap.uncomputed_cached_hashes,
        )


class ResetLateCallbackDoubleFreeAdapter(ReferenceKVManager):
    """Reproduces vLLM #73380 / #74239: reset drops generation guard, late DMA double-frees."""

    def complete_transfer(self, transfer_id: int, *, success: bool = True) -> None:
        xfer = self._transfers.get(transfer_id)
        if xfer is None:
            return
        # Bug: forgets generation check & completed guard when callback arrives after reset.
        xfer.completed = True
        for bid in xfer.block_ids:
            self._dec_ref(bid)


class SameStepPreemptionHashLeakAdapter(ReferenceKVManager):
    """Reproduces vLLM #73405: same-step preemption leaves uncomputed blocks in prefix hash table."""

    def preempt_request(self, req_id: str) -> None:
        req = self._requests.get(req_id)
        if req is not None:
            # Bug: unpins blocks without evicting uncomputed hashes from _cached_hashes.
            for bid in req.block_ids:
                self._unpin_block_id(bid)
            req.block_ids.clear()
            for bid in req.staged_plan_pins:
                self._unpin_block_id(bid)
            req.staged_plan_pins.clear()
        self._epoch_tracks.pop(req_id, None)


class NonStickyEpochTaintAdapter(ReferenceKVManager):
    """Reproduces vLLM #73499 review: v1 -> unversioned -> v1 resets taint flag."""

    def advance_prefill(self, req_id: str, tokens: int) -> EpochStatus:
        track = self._epoch_tracks.setdefault(req_id, _EpochTrack())
        if track.computed_tokens == 0:
            track.initial_epoch = self._current_epoch
            track.ever_mixed = False
        elif self._current_epoch != track.initial_epoch:
            track.ever_mixed = True
        track.computed_tokens += tokens
        # Bug: compares only initial vs current epoch instead of sticky ever_mixed.
        reported = self._current_epoch != track.initial_epoch
        return EpochStatus(
            req_id=req_id,
            computed_tokens=track.computed_tokens,
            initial_epoch=track.initial_epoch,
            current_epoch=self._current_epoch,
            ever_mixed=track.ever_mixed,
            reported_tainted=reported,
        )


FAULT_MODELS: dict[str, tuple[type[ReferenceKVManager], str, str, str]] = {
    "zero-hit-pin-leak": (
        ZeroHitPinLeakAdapter,
        "I1",
        "vLLM #73351 / LMCache #7405",
        "Zero-hit / early-return exit fails to release staged plan pins or read locks.",
    ),
    "submit-exception-leak": (
        SubmitExceptionHandleLeakAdapter,
        "I1",
        "vLLM #73333 / Mooncake #6308",
        "Exception during async transfer submission leaks handles and block pins.",
    ),
    "hold-double-subtract": (
        HoldDoubleSubtractAdapter,
        "I2",
        "vLLM #73380 review",
        "Free block accounting double-subtracts reuse holds once a held block is re-touched.",
    ),
    "reset-late-callback": (
        ResetLateCallbackDoubleFreeAdapter,
        "I3",
        "vLLM #73380 / #74239",
        "Late transfer completion after reset() executes a second free and drives ref_cnt < 0.",
    ),
    "same-step-preemption-hash": (
        SameStepPreemptionHashLeakAdapter,
        "I3",
        "vLLM #73405",
        "Same-step priority preemption leaves uncomputed blocks hashed in prefix cache.",
    ),
    "non-sticky-epoch-taint": (
        NonStickyEpochTaintAdapter,
        "I4",
        "vLLM #73499 review",
        "Switching weight epoch v1 -> unversioned -> v1 clears taint despite mixed KV prefix.",
    ),
}
