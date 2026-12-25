"""Pure-CPU branching tree-prefix SSD offloading lifecycle adapter and fault models."""

from kv_lifecycle.adapters.lookahead_ssd import LookaheadSSDOffloadAdapter


class TreePrefixSSDAdapter(LookaheadSSDOffloadAdapter):
    """Models branching tree-search KV offloading with parent-prefix pinning and SSD tail demotion.

    Ensures sibling child branches keep shared parent prefixes pinned while cold branch tails
    offload asynchronously to shared SSD, satisfying invariants I1–I5.
    """

    def __init__(self, total_blocks: int = 16) -> None:
        super().__init__(total_blocks=total_blocks)
        self._branch_parents: dict[str, set[int]] = {}

    def touch_block(self, req_id: str, block_id: int) -> bool:
        ok = super().touch_block(req_id, block_id)
        if ok:
            self._branch_parents.setdefault(req_id, set()).add(block_id)
        return ok

    def preempt_request(self, req_id: str) -> None:
        self._branch_parents.pop(req_id, None)
        super().preempt_request(req_id)

    def finish_request(self, req_id: str) -> None:
        self._branch_parents.pop(req_id, None)
        super().finish_request(req_id)

    def reset(self) -> None:
        self._branch_parents.clear()
        super().reset()


class TreeParentEvictWhileChildActiveFault(TreePrefixSSDAdapter):
    """Fault model: preempting a branch drops its uncomputed parent hash eviction guard (I3)."""

    def preempt_request(self, req_id: str) -> None:
        self._branch_parents.pop(req_id, None)
        self._inflight_prefetches.pop(req_id, None)
        self._restored_ssd_epochs.pop(req_id, None)
        req = self._requests.get(req_id)
        if req is not None:
            # Bug: releases block pins without evicting uncomputed hashes from prefix table.
            for bid in req.block_ids:
                self._unpin_block_id(bid)
            req.block_ids.clear()
            for bid in req.staged_plan_pins:
                self._unpin_block_id(bid)
            req.staged_plan_pins.clear()
        self._epoch_tracks.pop(req_id, None)


class BranchForkPrefetchLeakFault(TreePrefixSSDAdapter):
    """Fault model: pruning a forked sibling branch leaks staged shared-prefix read pins (I1)."""

    def drop_or_zero_hit(self, req_id: str) -> None:
        req = self._requests.get(req_id)
        if req is not None and req.staged_plan_pins:
            # Bug: clears descriptor metadata while leaking staged pins & handle.
            self._inflight_prefetches.pop(req_id, None)
            self._leaked_handles += 1
            return
        super().drop_or_zero_hit(req_id)
