"""Pure-CPU MooncakeConnectorWorker send-lifecycle model (v1 reqs_need_send & fallback expire)."""

from dataclasses import dataclass

from kv_lifecycle.reference import ReferenceKVManager


@dataclass
class _SendMetaEntry:
    req_id: str
    started_waiting: bool = False
    fallback_expire: bool = False


class MooncakeConnectorAdapter(ReferenceKVManager):
    """Pure-CPU state machine modeling MooncakeConnector v1 send lifecycle.

    Models ``SendBlockMeta`` staging, waiting-queue ``fallback_expire`` restoration when a send
    fails or drains, and missing-meta error cleanup without handle or pin leaks.
    """

    def __init__(self, total_blocks: int = 16) -> None:
        super().__init__(total_blocks=total_blocks)
        self._send_meta: dict[int, _SendMetaEntry] = {}

    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None:
        entry = _SendMetaEntry(req_id=req_id, started_waiting=True, fallback_expire=True)
        tid = super().prepare_store(req_id, block_ids, fail_on_submit=fail_on_submit)
        if tid is not None:
            self._send_meta[tid] = entry
        return tid

    def complete_transfer(self, transfer_id: int, *, success: bool = True) -> None:
        entry = self._send_meta.pop(transfer_id, None)
        if entry is not None and not success and entry.started_waiting:
            # Restore fallback expiration on failed waiting send before releasing block pins.
            entry.fallback_expire = True
        super().complete_transfer(transfer_id, success=success)

    def reset(self) -> None:
        self._send_meta.clear()
        super().reset()


class MooncakeMissingFallbackFault(MooncakeConnectorAdapter):
    """Reproduces a failed send leaving SendBlockMeta/waiting handle un-reclaimed on submit error."""

    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None:
        if fail_on_submit and block_ids:
            self._leaked_handles += 1
            return None
        return super().prepare_store(req_id, block_ids, fail_on_submit=fail_on_submit)
