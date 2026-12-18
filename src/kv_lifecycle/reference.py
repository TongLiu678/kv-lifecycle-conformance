"""Reference pure-CPU KV lifecycle manager satisfying all invariants I1–I5."""

from dataclasses import dataclass, field

from kv_lifecycle.adapter import EpochStatus, PoolSnapshot


@dataclass
class _Block:
    block_id: int
    ref_cnt: int = 0
    computed: bool = False
    cached_hash: str | None = None


@dataclass
class _Transfer:
    transfer_id: int
    req_id: str
    block_ids: list[int]
    generation: int
    completed: bool = False


@dataclass
class _EpochTrack:
    computed_tokens: int = 0
    initial_epoch: str | None = None
    ever_mixed: bool = False


@dataclass
class _RequestState:
    block_ids: list[int] = field(default_factory=list)
    staged_plan_pins: list[int] = field(default_factory=list)


class ReferenceKVManager:
    """Clean reference implementation enforcing I1–I5 across block pool and async transfers."""

    def __init__(self, total_blocks: int = 16) -> None:
        if total_blocks < 4:
            raise ValueError("total_blocks must be at least 4 (1 sentinel + >=3 usable)")
        self.total_blocks = total_blocks
        # Block 0 is the sentinel null block, matching vLLM BlockPool's `1 + in_use + held + free == total`.
        self._blocks: dict[int, _Block] = {i: _Block(i) for i in range(1, total_blocks)}
        self._free_queue: list[int] = list(range(1, total_blocks))
        self._reuse_holds: set[int] = set()
        self._cached_hashes: dict[str, int] = {}
        self._requests: dict[str, _RequestState] = {}
        self._transfers: dict[int, _Transfer] = {}
        self._next_transfer_id = 1
        self._generation = 0
        self._leaked_handles = 0
        self._current_epoch: str | None = "v0"
        self._epoch_tracks: dict[str, _EpochTrack] = {}

    def _evict_hash_for_block(self, block: _Block) -> None:
        if block.cached_hash is not None:
            if self._cached_hashes.get(block.cached_hash) == block.block_id:
                del self._cached_hashes[block.cached_hash]
            block.cached_hash = None

    def _allocate_one(self) -> int | None:
        while self._free_queue:
            bid = self._free_queue.pop(0)
            block = self._blocks[bid]
            if block.ref_cnt == 0 and bid not in self._reuse_holds:
                self._evict_hash_for_block(block)
                block.ref_cnt = 1
                block.computed = False
                return bid
        return None

    def _inc_ref(self, bid: int) -> None:
        block = self._blocks[bid]
        if block.ref_cnt == 0 and bid in self._free_queue:
            self._free_queue.remove(bid)
        block.ref_cnt += 1

    def _dec_ref(self, bid: int) -> None:
        block = self._blocks[bid]
        block.ref_cnt -= 1
        if block.ref_cnt == 0 and bid not in self._reuse_holds:
            if bid not in self._free_queue:
                self._free_queue.append(bid)

    def _unpin_block_id(self, bid: int) -> None:
        self._dec_ref(bid)

    def snapshot(self) -> PoolSnapshot:
        in_use = sum(1 for b in self._blocks.values() if b.ref_cnt > 0)
        held = sum(
            1 for bid, b in self._blocks.items() if b.ref_cnt == 0 and bid in self._reuse_holds
        )
        free = len(self._free_queue)
        min_ref = min(b.ref_cnt for b in self._blocks.values())
        pending_plans = sum(len(r.staged_plan_pins) for r in self._requests.values())
        active_transfers = sum(
            1
            for t in self._transfers.values()
            if not t.completed and t.generation == self._generation
        )
        uncomputed_hashes = sum(
            1
            for bid in self._cached_hashes.values()
            if not self._blocks[bid].computed
        )
        return PoolSnapshot(
            total_blocks=self.total_blocks,
            in_use=in_use,
            held=held,
            free=free,
            min_ref_cnt=min_ref,
            pending_plans=pending_plans,
            leaked_handles=self._leaked_handles,
            active_transfers=active_transfers,
            uncomputed_cached_hashes=uncomputed_hashes,
        )

    def allocate_and_hash(self, req_id: str, num_blocks: int) -> list[int]:
        req = self._requests.setdefault(req_id, _RequestState())
        allocated: list[int] = []
        for idx in range(num_blocks):
            bid = self._allocate_one()
            if bid is None:
                break
            h = f"{req_id}:{len(req.block_ids)}:{idx}:{self._generation}"
            self._blocks[bid].cached_hash = h
            self._cached_hashes[h] = bid
            req.block_ids.append(bid)
            allocated.append(bid)
        return allocated

    def mark_computed(self, req_id: str) -> None:
        req = self._requests.get(req_id)
        if req is None:
            return
        for bid in req.block_ids:
            self._blocks[bid].computed = True

    def touch_block(self, req_id: str, block_id: int) -> bool:
        block = self._blocks.get(block_id)
        if block is None:
            return False
        self._inc_ref(block_id)
        req = self._requests.setdefault(req_id, _RequestState())
        req.block_ids.append(block_id)
        return True

    def unpin_with_hold(self, req_id: str) -> list[int]:
        req = self._requests.get(req_id)
        if req is None or not req.block_ids:
            return []
        held: list[int] = []
        for bid in req.block_ids:
            block = self._blocks[bid]
            if not block.computed:
                self._evict_hash_for_block(block)
            self._reuse_holds.add(bid)
            self._unpin_block_id(bid)
            held.append(bid)
        req.block_ids.clear()
        return held

    def release_hold(self, block_id: int) -> None:
        if block_id not in self._reuse_holds:
            return
        self._reuse_holds.remove(block_id)
        block = self._blocks[block_id]
        if block.ref_cnt == 0 and block_id not in self._free_queue:
            self._free_queue.append(block_id)

    def lookup_and_commit(self, req_id: str, num_keys: int) -> bool:
        req = self._requests.setdefault(req_id, _RequestState())
        if num_keys <= 0 or req.staged_plan_pins:
            return False
        pinned: list[int] = []
        for _ in range(num_keys):
            bid = self._allocate_one()
            if bid is None:
                for p in pinned:
                    self._unpin_block_id(p)
                return False
            pinned.append(bid)
        req.staged_plan_pins.extend(pinned)
        return True

    def drop_or_zero_hit(self, req_id: str) -> None:
        req = self._requests.get(req_id)
        if req is None:
            return
        for bid in req.staged_plan_pins:
            self._unpin_block_id(bid)
        req.staged_plan_pins.clear()

    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None:
        if not block_ids:
            return None
        for bid in block_ids:
            self._inc_ref(bid)
        if fail_on_submit:
            for bid in block_ids:
                self._unpin_block_id(bid)
            return None
        tid = self._next_transfer_id
        self._next_transfer_id += 1
        self._transfers[tid] = _Transfer(
            transfer_id=tid,
            req_id=req_id,
            block_ids=list(block_ids),
            generation=self._generation,
        )
        return tid

    def complete_transfer(self, transfer_id: int, *, success: bool = True) -> None:
        xfer = self._transfers.get(transfer_id)
        if xfer is None or xfer.completed or xfer.generation != self._generation:
            return
        xfer.completed = True
        for bid in xfer.block_ids:
            self._unpin_block_id(bid)

    def preempt_request(self, req_id: str) -> None:
        req = self._requests.get(req_id)
        if req is not None:
            for bid in req.block_ids:
                block = self._blocks[bid]
                if not block.computed:
                    self._evict_hash_for_block(block)
                self._unpin_block_id(bid)
            req.block_ids.clear()
            for bid in req.staged_plan_pins:
                self._unpin_block_id(bid)
            req.staged_plan_pins.clear()
        self._epoch_tracks.pop(req_id, None)

    def finish_request(self, req_id: str) -> None:
        req = self._requests.pop(req_id, None)
        if req is not None:
            for bid in req.block_ids:
                block = self._blocks[bid]
                if not block.computed:
                    self._evict_hash_for_block(block)
                self._unpin_block_id(bid)
            for bid in req.staged_plan_pins:
                self._unpin_block_id(bid)
        self._epoch_tracks.pop(req_id, None)

    def reset(self) -> None:
        self._generation += 1
        self._cached_hashes.clear()
        for block in self._blocks.values():
            block.cached_hash = None
            block.computed = False
        # Abort active transfers cleanly once per live transfer before resetting pins.
        for xfer in self._transfers.values():
            if not xfer.completed:
                xfer.completed = True
                for bid in xfer.block_ids:
                    self._unpin_block_id(bid)
        for bid in list(self._reuse_holds):
            self.release_hold(bid)

    def switch_weight_epoch(self, epoch: str | None) -> None:
        self._current_epoch = epoch

    def advance_prefill(self, req_id: str, tokens: int) -> EpochStatus:
        track = self._epoch_tracks.setdefault(req_id, _EpochTrack())
        if track.computed_tokens == 0:
            track.initial_epoch = self._current_epoch
            track.ever_mixed = False
        elif self._current_epoch != track.initial_epoch:
            track.ever_mixed = True
        track.computed_tokens += tokens
        return EpochStatus(
            req_id=req_id,
            computed_tokens=track.computed_tokens,
            initial_epoch=track.initial_epoch,
            current_epoch=self._current_epoch,
            ever_mixed=track.ever_mixed,
            reported_tainted=track.ever_mixed,
        )

    def zero_token_step(self) -> None:
        # Reference manager completes synchronous housekeeping immediately; nothing to drain.
        return
