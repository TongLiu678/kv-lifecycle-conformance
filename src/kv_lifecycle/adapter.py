"""Backend-agnostic adapter protocol and state snapshots for KV lifecycle conformance."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class PoolSnapshot:
    """Point-in-time accounting snapshot of a KV block pool and offload manager."""

    total_blocks: int
    in_use: int
    held: int
    free: int
    min_ref_cnt: int
    pending_plans: int
    leaked_handles: int
    active_transfers: int
    uncomputed_cached_hashes: int


@dataclass(frozen=True)
class EpochStatus:
    """Weight-epoch taint state for an in-flight request."""

    req_id: str
    computed_tokens: int
    initial_epoch: str | None
    current_epoch: str | None
    ever_mixed: bool
    reported_tainted: bool


class KVLifecycleAdapter(Protocol):
    """Minimal pure-CPU adapter interface exercised by the I1–I5 conformance harness."""

    def snapshot(self) -> PoolSnapshot:
        """Return a consistent snapshot of block accounting and resource counters."""
        ...

    def allocate_and_hash(self, req_id: str, num_blocks: int) -> list[int]:
        """Allocate blocks for ``req_id`` and insert uncomputed hashes into the prefix table."""
        ...

    def mark_computed(self, req_id: str) -> None:
        """Mark currently allocated blocks of ``req_id`` as computed/materialized."""
        ...

    def touch_block(self, req_id: str, block_id: int) -> bool:
        """Increment ref_cnt on an existing block for ``req_id`` (reusing from free or held set)."""
        ...

    def unpin_with_hold(self, req_id: str) -> list[int]:
        """Unpin blocks of ``req_id`` while retaining copy-in-flight reuse holds."""
        ...

    def release_hold(self, block_id: int) -> None:
        """Release a copy-in-flight hold on ``block_id``."""
        ...

    def lookup_and_commit(self, req_id: str, num_keys: int) -> bool:
        """Lookup and stage/pin a read plan for ``req_id``."""
        ...

    def drop_or_zero_hit(self, req_id: str) -> None:
        """Discard a staged plan on zero-hit fallback or early SDK return."""
        ...

    def prepare_store(
        self, req_id: str, block_ids: list[int], *, fail_on_submit: bool = False
    ) -> int | None:
        """Stage handles/pins and submit an async offload store; returns transfer ID or None."""
        ...

    def complete_transfer(self, transfer_id: int, *, success: bool = True) -> None:
        """Deliver an async transfer completion callback (may arrive late or duplicated)."""
        ...

    def preempt_request(self, req_id: str) -> None:
        """Priority-preempt ``req_id`` and release its active GPU block pins."""
        ...

    def finish_request(self, req_id: str) -> None:
        """Finish ``req_id`` and release its non-held pins and staged plans."""
        ...

    def reset(self) -> None:
        """Reset prefix cache and invalidate pre-reset async transfer generations."""
        ...

    def switch_weight_epoch(self, epoch: str | None) -> None:
        """Switch the active model weight epoch (e.g., online RL weight sync)."""
        ...

    def advance_prefill(self, req_id: str, tokens: int) -> EpochStatus:
        """Advance prefill tokens under the current epoch and return taint status."""
        ...

    def zero_token_step(self) -> None:
        """Execute an idle / zero-token scheduler step to verify quiescent drain."""
        ...
