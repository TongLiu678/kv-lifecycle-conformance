"""Pure-CPU multi-group hybrid KV-offload adapter (vLLM #73380 / #74929)."""

from kv_lifecycle.reference import ReferenceKVManager


class MultiGroupHybridAdapter(ReferenceKVManager):
    """Models multi-group (``len(kv_cache_groups) > 1``) hybrid offload state transitions.

    Tracks sibling KV-cache group plans and transitions failed multi-group loads cleanly
    to ``failed_recving`` while releasing every sibling group's pins and staged metadata.
    """

    def __init__(self, total_blocks: int = 16, num_groups: int = 2) -> None:
        super().__init__(total_blocks=total_blocks)
        self.num_groups = max(2, num_groups)
        self._group_staged_plans: dict[str, int] = {}
        self._failed_recving: set[str] = set()

    def lookup_and_commit(self, req_id: str, num_keys: int) -> bool:
        ok = super().lookup_and_commit(req_id, num_keys)
        if ok:
            self._group_staged_plans[req_id] = self.num_groups
        return ok

    def drop_or_zero_hit(self, req_id: str) -> None:
        if req_id in self._group_staged_plans:
            self._failed_recving.add(req_id)
            self._group_staged_plans.pop(req_id, None)
        super().drop_or_zero_hit(req_id)

    def finish_request(self, req_id: str) -> None:
        self._group_staged_plans.pop(req_id, None)
        self._failed_recving.discard(req_id)
        super().finish_request(req_id)

    def preempt_request(self, req_id: str) -> None:
        self._group_staged_plans.pop(req_id, None)
        self._failed_recving.discard(req_id)
        super().preempt_request(req_id)

    def reset(self) -> None:
        self._group_staged_plans.clear()
        self._failed_recving.clear()
        super().reset()


class MultiGroupLoadFailureFault(MultiGroupHybridAdapter):
    """Reproduces unguarded sibling group pins/plans left behind on partial-group failure."""

    def drop_or_zero_hit(self, req_id: str) -> None:
        if self._group_staged_plans.get(req_id, 0) > 1:
            # Sibling group pin remains leaked when early abort/failure skips failed_recving cleanup.
            self._leaked_handles += 1
        super().drop_or_zero_hit(req_id)
