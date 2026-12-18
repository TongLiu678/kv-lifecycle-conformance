"""Pure-CPU LMCache MP L2 storage & serde staging lifecycle adapter."""

from kv_lifecycle.reference import ReferenceKVManager


class LMCacheL2Adapter(ReferenceKVManager):
    """Models LMCache MP L2 read-lock protection, serde write->read rollback, and close drain."""

    def __init__(self, total_blocks: int = 16) -> None:
        super().__init__(total_blocks=total_blocks)
        self._l2_read_locks: dict[str, int] = {}
        self._staged_serde_writes: set[int] = set()

    def lookup_and_commit(self, req_id: str, num_keys: int) -> bool:
        ok = super().lookup_and_commit(req_id, num_keys)
        if ok:
            self._l2_read_locks[req_id] = self._l2_read_locks.get(req_id, 0) + num_keys
        return ok

    def drop_or_zero_hit(self, req_id: str) -> None:
        self._l2_read_locks.pop(req_id, None)
        super().drop_or_zero_hit(req_id)

    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None:
        if fail_on_submit:
            # Serde staging aborts inner store transaction and cleans temp lock cleanly.
            return super().prepare_store(req_id, block_ids, fail_on_submit=True)
        tid = super().prepare_store(req_id, block_ids, fail_on_submit=False)
        if tid is not None:
            self._staged_serde_writes.add(tid)
        return tid

    def complete_transfer(self, transfer_id: int, *, success: bool = True) -> None:
        self._staged_serde_writes.discard(transfer_id)
        super().complete_transfer(transfer_id, success=success)

    def finish_request(self, req_id: str) -> None:
        self._l2_read_locks.pop(req_id, None)
        super().finish_request(req_id)

    def preempt_request(self, req_id: str) -> None:
        self._l2_read_locks.pop(req_id, None)
        super().preempt_request(req_id)

    def reset(self) -> None:
        self._l2_read_locks.clear()
        self._staged_serde_writes.clear()
        super().reset()


class LMCacheUnlockedDeleteFault(LMCacheL2Adapter):
    """Reproduces leaked read locks / uncommitted serde handle on zero-hit or abort."""

    def drop_or_zero_hit(self, req_id: str) -> None:
        # Drops read-lock map cleanup while retaining a synthetic handle leak on L2 delete conflict.
        if self._l2_read_locks.get(req_id, 0) > 0:
            self._leaked_handles += 1
        super().drop_or_zero_hit(req_id)
