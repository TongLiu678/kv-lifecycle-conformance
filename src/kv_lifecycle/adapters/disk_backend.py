"""Pure-CPU disk offload coordinator loop adapter (vLLM #73380 / #74929)."""

from kv_lifecycle.reference import ReferenceKVManager


class DiskOffloadAdapter(ReferenceKVManager):
    """Models disk coordinator I/O worker loops with explicit failure reporting and cleanup.

    Wraps disk read/write coordinator submissions in error handling so worker exceptions
    emit failed completion statuses and release all staged descriptors and GPU pins cleanly.
    """

    def __init__(self, total_blocks: int = 16) -> None:
        super().__init__(total_blocks=total_blocks)
        self._inflight_disk_ops: set[int] = set()
        self._reported_failures: int = 0

    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None:
        if fail_on_submit and block_ids:
            self._reported_failures += 1
            return super().prepare_store(req_id, block_ids, fail_on_submit=True)
        tid = super().prepare_store(req_id, block_ids, fail_on_submit=False)
        if tid is not None:
            self._inflight_disk_ops.add(tid)
        return tid

    def complete_transfer(self, transfer_id: int, *, success: bool = True) -> None:
        if transfer_id in self._inflight_disk_ops:
            self._inflight_disk_ops.discard(transfer_id)
            if not success:
                self._reported_failures += 1
        super().complete_transfer(transfer_id, success=success)

    def reset(self) -> None:
        self._inflight_disk_ops.clear()
        super().reset()


class DiskSilentFailureFault(DiskOffloadAdapter):
    """Reproduces an unguarded disk coordinator loop swallowing I/O errors without release."""

    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None:
        if fail_on_submit and block_ids:
            # Simulates an unhandled worker exception that never notifies completion or releases pins.
            for bid in block_ids:
                self._inc_ref(bid)
            self._leaked_handles += 1
            return None
        return super().prepare_store(req_id, block_ids, fail_on_submit=fail_on_submit)
