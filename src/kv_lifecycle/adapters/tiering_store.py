"""Pure-CPU TieringOffloadingManager store-cascading rollback model (vLLM #76139)."""

from dataclasses import dataclass

from kv_lifecycle.reference import ReferenceKVManager


@dataclass
class _TieringJob:
    req_id: str
    tier_idx: int
    block_ids: list[int]


class TieringStoreAdapter(ReferenceKVManager):
    """Models primary-to-secondary store cascading with full submission rollback.

    Mirrors ``TieringOffloadingManager._claim()`` pinning primary CPU chunks and registering
    a secondary tier job before ``SecondaryTierManager.submit_store()``: synchronous submit
    errors roll back the job entry, primary chunk pins, metrics, and pending_primary_stores.
    """

    def __init__(self, total_blocks: int = 16) -> None:
        super().__init__(total_blocks=total_blocks)
        self._tiering_jobs: dict[int, _TieringJob] = {}
        self._pending_primary_stores: dict[str, int] = {}

    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None:
        if fail_on_submit:
            # Roll back claimed primary pins and metrics before returning cleanly.
            return super().prepare_store(req_id, block_ids, fail_on_submit=True)
        tid = super().prepare_store(req_id, block_ids, fail_on_submit=False)
        if tid is not None:
            self._tiering_jobs[tid] = _TieringJob(req_id=req_id, tier_idx=0, block_ids=list(block_ids))
            self._pending_primary_stores[req_id] = self._pending_primary_stores.get(req_id, 0) + 1
        return tid

    def complete_transfer(self, transfer_id: int, *, success: bool = True) -> None:
        job = self._tiering_jobs.pop(transfer_id, None)
        if job is not None:
            cnt = self._pending_primary_stores.get(job.req_id, 0)
            if cnt <= 1:
                self._pending_primary_stores.pop(job.req_id, None)
            else:
                self._pending_primary_stores[job.req_id] = cnt - 1
        super().complete_transfer(transfer_id, success=success)

    def reset(self) -> None:
        self._tiering_jobs.clear()
        self._pending_primary_stores.clear()
        super().reset()


class TieringStoreRollbackFault(TieringStoreAdapter):
    """Reproduces vLLM #76139 where SecondaryTierManager.submit_store() raises without rollback."""

    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None:
        if fail_on_submit and block_ids:
            # _claim() pinned primary chunks and registered a job, then submit_store() raised
            # without popping the job or releasing primary CPU pins.
            for bid in block_ids:
                self._inc_ref(bid)
            self._leaked_handles += 1
            return None
        return super().prepare_store(req_id, block_ids, fail_on_submit=fail_on_submit)
