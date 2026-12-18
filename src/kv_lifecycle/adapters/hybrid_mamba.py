"""Pure-CPU Hybrid Mamba + Attention KV-offload state alignment adapter."""

from kv_lifecycle.reference import ReferenceKVManager


class HybridMambaOffloadAdapter(ReferenceKVManager):
    """Models coordinated hybrid linear/Mamba state hashes alongside attention KV blocks.

    Ensures priority preemption evicts all uncomputed block hashes across both state arrays
    so hybrid state slices never drift out of bounds relative to attention block pools.
    """

    def __init__(self, total_blocks: int = 16) -> None:
        super().__init__(total_blocks=total_blocks)
        self._mamba_hashes: dict[str, list[str]] = {}

    def allocate_and_hash(self, req_id: str, num_blocks: int) -> list[int]:
        allocated = super().allocate_and_hash(req_id, num_blocks)
        if allocated:
            req_hashes = self._mamba_hashes.setdefault(req_id, [])
            for bid in allocated:
                h = self._blocks[bid].cached_hash
                if h is not None:
                    req_hashes.append(h)
        return allocated

    def preempt_request(self, req_id: str) -> None:
        self._mamba_hashes.pop(req_id, None)
        super().preempt_request(req_id)

    def finish_request(self, req_id: str) -> None:
        self._mamba_hashes.pop(req_id, None)
        super().finish_request(req_id)

    def reset(self) -> None:
        self._mamba_hashes.clear()
        super().reset()


class HybridMambaBoundsFault(HybridMambaOffloadAdapter):
    """Reproduces uncomputed prefix-hash leakage when hybrid state slices skip the final block."""

    def preempt_request(self, req_id: str) -> None:
        req = self._requests.get(req_id)
        if req is not None and len(req.block_ids) > 1:
            # Skip evicting the tail block's uncomputed hash to simulate truncated block_hashes slice.
            for bid in req.block_ids[:-1]:
                block = self._blocks[bid]
                if not block.computed:
                    self._evict_hash_for_block(block)
                self._unpin_block_id(bid)
            tail = req.block_ids[-1]
            self._unpin_block_id(tail)
            req.block_ids.clear()
            for bid in req.staged_plan_pins:
                self._unpin_block_id(bid)
            req.staged_plan_pins.clear()
            self._epoch_tracks.pop(req_id, None)
            self._mamba_hashes.pop(req_id, None)
            return
        super().preempt_request(req_id)
