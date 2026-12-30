"""Pure-CPU conformance contract (I9–I11) for compressed extents and polled async I/O.

Models two co-designed subsystems common to modern tiered LLM serving and edge inference:

1. **Variable-bitrate 4 KiB extent packing** (FTQ-style 57 levels from 1.000 to 8.000 bpw
   in 0.125 bpw steps, per-16-row tiles, shared 4 KiB packed extents with sibling ref-counts
   and CRC32 integrity).
2. **Polled async storage rings** (direct NVMe / ``io_uring`` SQPOLL / RDMA-style polled
   queues with cancellation quarantine, generation fencing, and destination-page lifetimes).

Invariants enforced:
- **I9 — Polled DMA Quiesce-Before-Free**: A destination page targeted by an in-flight or
  cancelled-but-undrained SQE must stay quarantined until its CQE retires. No early free,
  no use-after-free, no late-CQE overwrite of a reused page, and exact page conservation
  (``in_use_pages + quarantined_pages + free_pages == total_pages``).
- **I10 — Precision & Codebook-Epoch Fidelity**: Every polled read completion must carry
  the exact ``bpw`` and ``codebook_epoch`` requested (no async compaction epoch skew and
  no progressive-refinement bitrate mismatch).
- **I11 — Packed 4 KiB Extent Sibling Conservation**: Evicting or rolling back one tile
  inside a shared 4 KiB extent must never corrupt or drop live sibling slices, and failed
  compaction must roll back cleanly with zero leaked extents (and full drain at quiesce).

Zero runtime dependencies outside the Python standard library.
"""

from __future__ import annotations

import math
import random
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

FTQ_BPW_STEP: float = 0.125
FTQ_MIN_BPW: float = 1.0
FTQ_MAX_BPW: float = 8.0
FTQ_BITRATE_LEVELS: tuple[float, ...] = tuple(
    round(FTQ_MIN_BPW + i * FTQ_BPW_STEP, 3) for i in range(57)
)


def _is_valid_ftq_bpw(bpw: float) -> bool:
    if isinstance(bpw, bool) or not isinstance(bpw, (int, float)):
        return False
    val = float(bpw)
    if not math.isfinite(val):
        return False
    if val < FTQ_MIN_BPW - 1e-9 or val > FTQ_MAX_BPW + 1e-9:
        return False
    steps = (val - FTQ_MIN_BPW) / FTQ_BPW_STEP
    return abs(steps - round(steps)) <= 1e-9


def validate_ftq_bpw(bpw: float) -> float:
    """Validate that ``bpw`` sits on the 57-level FTQ grid (1.000..8.000 step 0.125)."""
    if not _is_valid_ftq_bpw(bpw):
        raise ValueError(
            f"Invalid FTQ bpw={bpw!r}: must be in [{FTQ_MIN_BPW}, {FTQ_MAX_BPW}] "
            f"on {FTQ_BPW_STEP} step grid (57 levels)"
        )
    steps = round((float(bpw) - FTQ_MIN_BPW) / FTQ_BPW_STEP)
    return FTQ_BITRATE_LEVELS[steps]


@dataclass(frozen=True)
class BitrateSpec:
    """Per-tile variable-bitrate quantization descriptor on the 57-level FTQ grid."""

    bpw: float
    rows_per_tile: int = 16
    cols: int = 4096
    codebook_epoch: int = 0

    def __post_init__(self) -> None:
        normalized = validate_ftq_bpw(self.bpw)
        object.__setattr__(self, "bpw", normalized)
        if self.rows_per_tile <= 0:
            raise ValueError("rows_per_tile must be positive")
        if self.cols <= 0:
            raise ValueError("cols must be positive")
        if self.codebook_epoch < 0:
            raise ValueError("codebook_epoch must be non-negative")

    @property
    def num_weights(self) -> int:
        return self.rows_per_tile * self.cols

    @property
    def payload_bytes(self) -> int:
        return math.ceil(self.num_weights * self.bpw / 8.0)


@dataclass
class ExtentSlice:
    """One compressed tile slice packed inside a shared 4 KiB extent."""

    tile_id: str
    offset: int
    length: int
    bpw: float
    codebook_epoch: int
    crc32: int
    ref_cnt: int = 1


@dataclass
class PackedExtent:
    """Fixed-size aligned extent containing one or more variable-bitrate tile slices."""

    extent_id: int
    extent_bytes: int = 4096
    slices: dict[str, ExtentSlice] = field(default_factory=dict)

    @property
    def used_bytes(self) -> int:
        return sum(s.length for s in self.slices.values())

    @property
    def remaining_bytes(self) -> int:
        return max(0, self.extent_bytes - self.used_bytes)


@dataclass(frozen=True)
class PolledIOSQE:
    """Submission queue entry for a polled compressed-extent read."""

    sqe_id: int
    tile_id: str
    extent_id: int
    dest_page_id: int
    expected_bpw: float
    expected_codebook_epoch: int
    generation: int


@dataclass(frozen=True)
class PolledIOCQE:
    """Completion queue entry retired from a polled compressed-extent read."""

    sqe_id: int
    status: str
    dest_page_id: int
    actual_bpw: float
    actual_codebook_epoch: int
    cancelled: bool


@dataclass(frozen=True)
class CompressedPolledSnapshot:
    """Point-in-time accounting snapshot for invariants I9–I11."""

    total_pages: int
    in_use_pages: int
    quarantined_pages: int
    free_pages: int
    inflight_sqes: int
    pending_cqes: int
    uaf_violations: int
    unquarantined_inflight_frees: int
    precision_epoch_mismatches: int
    sibling_corruptions: int
    leaked_extents: int
    active_extents: int
    active_tiles: int


class CompressedPolledViolation(AssertionError):
    """Structured violation raised when invariants I9–I11 are breached."""

    def __init__(
        self,
        invariant: str,
        message: str,
        *,
        seed: int | None = None,
        trace: Sequence[str] = (),
    ) -> None:
        self.invariant = invariant
        self.message = message
        self.seed = seed
        self.trace = list(trace)
        seed_info = f" (seed={seed})" if seed is not None else ""
        tail = "\n  trace: " + " -> ".join(self.trace[-12:]) if self.trace else ""
        super().__init__(f"[{invariant}]{seed_info} {message}{tail}")

    def to_record(self) -> dict[str, Any]:
        return {
            "invariant": self.invariant,
            "message": self.message,
            "seed": self.seed,
            "trace": list(self.trace),
        }


# ---------------------------------------------------------------------------
# Invariant Checkers (I9–I11)
# ---------------------------------------------------------------------------


def check_i9_dma_quiesce(
    snap: CompressedPolledSnapshot,
    *,
    seed: int | None = None,
    trace: Sequence[str] = (),
) -> None:
    """I9: Polled DMA quiesce-before-free and exact page partition conservation."""
    if snap.in_use_pages < 0 or snap.quarantined_pages < 0 or snap.free_pages < 0:
        raise CompressedPolledViolation(
            "I9",
            (
                f"negative page counter: in_use={snap.in_use_pages}, "
                f"quarantined={snap.quarantined_pages}, free={snap.free_pages}"
            ),
            seed=seed,
            trace=trace,
        )
    accounted = snap.in_use_pages + snap.quarantined_pages + snap.free_pages
    if accounted != snap.total_pages:
        raise CompressedPolledViolation(
            "I9",
            (
                f"page conservation broken: {snap.in_use_pages} + {snap.quarantined_pages} "
                f"+ {snap.free_pages} = {accounted} != total_pages({snap.total_pages})"
            ),
            seed=seed,
            trace=trace,
        )
    if snap.unquarantined_inflight_frees != 0:
        raise CompressedPolledViolation(
            "I9",
            (
                f"destination page freed while SQE still in flight without quarantine: "
                f"unquarantined_inflight_frees={snap.unquarantined_inflight_frees}"
            ),
            seed=seed,
            trace=trace,
        )
    if snap.uaf_violations != 0:
        raise CompressedPolledViolation(
            "I9",
            f"polled DMA use-after-free or reused-page overwrite detected: uaf={snap.uaf_violations}",
            seed=seed,
            trace=trace,
        )


def check_i10_precision_fidelity(
    snap: CompressedPolledSnapshot,
    *,
    seed: int | None = None,
    trace: Sequence[str] = (),
) -> None:
    """I10: Exact bpw and codebook_epoch fidelity across compaction and refinement."""
    if snap.precision_epoch_mismatches != 0:
        raise CompressedPolledViolation(
            "I10",
            (
                f"compressed read returned mismatched bpw or codebook_epoch: "
                f"precision_epoch_mismatches={snap.precision_epoch_mismatches}"
            ),
            seed=seed,
            trace=trace,
        )


def check_i11_extent_conservation(
    snap: CompressedPolledSnapshot,
    *,
    at_quiesce: bool = False,
    seed: int | None = None,
    trace: Sequence[str] = (),
) -> None:
    """I11: Shared 4 KiB extent sibling integrity and leak-free quiescence."""
    if snap.sibling_corruptions != 0:
        raise CompressedPolledViolation(
            "I11",
            (
                f"sibling slice corrupted or prematurely evicted in shared extent: "
                f"sibling_corruptions={snap.sibling_corruptions}"
            ),
            seed=seed,
            trace=trace,
        )
    if snap.leaked_extents != 0:
        raise CompressedPolledViolation(
            "I11",
            f"extent leaked after rollback/eviction: leaked_extents={snap.leaked_extents}",
            seed=seed,
            trace=trace,
        )
    if at_quiesce and (
        snap.inflight_sqes != 0 or snap.pending_cqes != 0 or snap.quarantined_pages != 0
    ):
        raise CompressedPolledViolation(
            "I11",
            (
                f"store failed to quiesce cleanly: inflight_sqes={snap.inflight_sqes}, "
                f"pending_cqes={snap.pending_cqes}, quarantined_pages={snap.quarantined_pages}"
            ),
            seed=seed,
            trace=trace,
        )


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class CompressedPolledAdapter(Protocol):
    """Unified interface for variable-bitrate 4 KiB extent & polled-I/O engines."""

    def snapshot(self) -> CompressedPolledSnapshot: ...

    def pack_tile(
        self, tile_id: str, bpw: float, codebook_epoch: int = 0
    ) -> tuple[int, int]: ...

    def pin_tile(self, tile_id: str) -> bool: ...

    def unpin_tile(self, tile_id: str) -> bool: ...

    def compact_tile(
        self,
        tile_id: str,
        new_bpw: float,
        new_codebook_epoch: int,
        *,
        fail_midway: bool = False,
    ) -> bool: ...

    def submit_polled_read(
        self,
        tile_id: str,
        *,
        expected_bpw: float | None = None,
        expected_epoch: int | None = None,
    ) -> PolledIOSQE | None: ...

    def cancel_sqe(self, sqe_id: int) -> bool: ...

    def free_dest_page(self, page_id: int) -> bool: ...

    def poll_complete(self, sqe_id: int) -> PolledIOCQE | None: ...

    def quiesce(self) -> None: ...


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _slice_crc32(tile_id: str, bpw: float, codebook_epoch: int) -> int:
    payload = f"{tile_id}|{bpw:.3f}|{codebook_epoch}".encode("utf-8")
    return zlib.crc32(payload) & 0xFFFFFFFF


def _tile_slice_len(bpw: float, extent_bytes: int = 4096) -> int:
    """Map an FTQ bpw level deterministically into a compact slice inside a 4 KiB extent."""
    normalized = validate_ftq_bpw(bpw)
    # Scale into 256..2048 bytes (multiple tiles co-reside inside a single 4 KiB extent).
    scaled = int(math.ceil(normalized * 256.0))
    return min(extent_bytes, max(256, scaled))


# ---------------------------------------------------------------------------
# Reference Store & 3 Clean Ecosystem Adapters
# ---------------------------------------------------------------------------


class ReferenceCompressedPolledStore:
    """Clean reference implementation satisfying I9, I10, and I11."""

    def __init__(self, total_pages: int = 12, extent_bytes: int = 4096) -> None:
        if total_pages < 2:
            raise ValueError("total_pages must be >= 2")
        if extent_bytes < 512:
            raise ValueError("extent_bytes must be >= 512")
        self.total_pages = total_pages
        self.extent_bytes = extent_bytes
        self._page_state: dict[int, str] = {i: "free" for i in range(total_pages)}
        self._page_gen: dict[int, int] = {i: 0 for i in range(total_pages)}
        self._page_inflight: dict[int, set[int]] = {i: set() for i in range(total_pages)}
        self._free_pages: list[int] = list(range(total_pages))

        self._extents: dict[int, PackedExtent] = {}
        self._tile_to_extent: dict[str, int] = {}
        self._pinned_read_slices: dict[int, ExtentSlice] = {}
        self._next_extent_id = 1
        self._next_sqe_id = 1

        self._inflight: dict[int, PolledIOSQE] = {}
        self._cancelled_sqes: set[int] = set()
        self._pending_cqes: list[PolledIOCQE] = []

        self._uaf_violations = 0
        self._unquarantined_inflight_frees = 0
        self._precision_epoch_mismatches = 0
        self._sibling_corruptions = 0
        self._leaked_extents = 0

    def _alloc_page(self) -> int | None:
        while self._free_pages:
            pid = self._free_pages.pop(0)
            if self._page_state[pid] == "free" and not self._page_inflight[pid]:
                self._page_state[pid] = "in_use"
                self._page_gen[pid] += 1
                return pid
        return None

    def _place_slice(self, tile_id: str, bpw: float, codebook_epoch: int, ref_cnt: int = 1) -> int:
        length = _tile_slice_len(bpw, self.extent_bytes)
        crc = _slice_crc32(tile_id, bpw, codebook_epoch)
        for ext in self._extents.values():
            if ext.remaining_bytes >= length:
                offset = ext.used_bytes
                ext.slices[tile_id] = ExtentSlice(
                    tile_id=tile_id,
                    offset=offset,
                    length=length,
                    bpw=bpw,
                    codebook_epoch=codebook_epoch,
                    crc32=crc,
                    ref_cnt=ref_cnt,
                )
                self._tile_to_extent[tile_id] = ext.extent_id
                return ext.extent_id
        eid = self._next_extent_id
        self._next_extent_id += 1
        ext = PackedExtent(extent_id=eid, extent_bytes=self.extent_bytes)
        ext.slices[tile_id] = ExtentSlice(
            tile_id=tile_id,
            offset=0,
            length=length,
            bpw=bpw,
            codebook_epoch=codebook_epoch,
            crc32=crc,
            ref_cnt=ref_cnt,
        )
        self._extents[eid] = ext
        self._tile_to_extent[tile_id] = eid
        return eid

    def _remove_tile_from_extent(self, tile_id: str) -> None:
        eid = self._tile_to_extent.pop(tile_id, None)
        if eid is None:
            return
        ext = self._extents.get(eid)
        if ext is None:
            return
        ext.slices.pop(tile_id, None)
        if not ext.slices:
            self._extents.pop(eid, None)

    def _check_slice_crc(self, sl: ExtentSlice) -> bool:
        return sl.crc32 == _slice_crc32(sl.tile_id, sl.bpw, sl.codebook_epoch)

    def _active_sqes_for_tile(self, tile_id: str) -> int:
        return sum(1 for sqe in self._inflight.values() if sqe.tile_id == tile_id)

    def snapshot(self) -> CompressedPolledSnapshot:
        in_use = sum(1 for s in self._page_state.values() if s == "in_use")
        quarantined = sum(1 for s in self._page_state.values() if s == "quarantined")
        free = sum(1 for s in self._page_state.values() if s == "free")
        return CompressedPolledSnapshot(
            total_pages=self.total_pages,
            in_use_pages=in_use,
            quarantined_pages=quarantined,
            free_pages=free,
            inflight_sqes=len(self._inflight),
            pending_cqes=len(self._pending_cqes),
            uaf_violations=self._uaf_violations,
            unquarantined_inflight_frees=self._unquarantined_inflight_frees,
            precision_epoch_mismatches=self._precision_epoch_mismatches,
            sibling_corruptions=self._sibling_corruptions,
            leaked_extents=self._leaked_extents,
            active_extents=len(self._extents),
            active_tiles=len(self._tile_to_extent),
        )

    def pack_tile(self, tile_id: str, bpw: float, codebook_epoch: int = 0) -> tuple[int, int]:
        normalized = validate_ftq_bpw(bpw)
        if codebook_epoch < 0:
            raise ValueError("codebook_epoch must be non-negative")
        if tile_id in self._tile_to_extent:
            eid = self._tile_to_extent[tile_id]
            sl = self._extents[eid].slices[tile_id]
            sl.ref_cnt += 1
            return eid, sl.offset
        eid = self._place_slice(tile_id, normalized, codebook_epoch, ref_cnt=1)
        return eid, self._extents[eid].slices[tile_id].offset

    def pin_tile(self, tile_id: str) -> bool:
        eid = self._tile_to_extent.get(tile_id)
        if eid is None:
            return False
        self._extents[eid].slices[tile_id].ref_cnt += 1
        return True

    def unpin_tile(self, tile_id: str) -> bool:
        eid = self._tile_to_extent.get(tile_id)
        if eid is None:
            return False
        sl = self._extents[eid].slices[tile_id]
        if sl.ref_cnt <= 0:
            return False
        sl.ref_cnt -= 1
        if sl.ref_cnt == 0 and self._active_sqes_for_tile(tile_id) == 0:
            self._remove_tile_from_extent(tile_id)
        return True

    def compact_tile(
        self,
        tile_id: str,
        new_bpw: float,
        new_codebook_epoch: int,
        *,
        fail_midway: bool = False,
    ) -> bool:
        normalized = validate_ftq_bpw(new_bpw)
        eid = self._tile_to_extent.get(tile_id)
        if eid is None:
            return False
        old_slice = self._extents[eid].slices[tile_id]
        if fail_midway:
            # Atomic staging: rollback leaves original slice untouched and allocates no leaked extent.
            return False
        saved_ref = old_slice.ref_cnt
        # Stage new slice first (copy-on-write) while retaining a ref to target extent.
        new_eid = self._place_slice(
            tile_id + ".__staging__", normalized, new_codebook_epoch, ref_cnt=saved_ref
        )
        new_ext = self._extents[new_eid]
        staged = new_ext.slices.pop(tile_id + ".__staging__")
        self._tile_to_extent.pop(tile_id + ".__staging__", None)
        self._remove_tile_from_extent(tile_id)
        staged.tile_id = tile_id
        staged.crc32 = _slice_crc32(tile_id, normalized, new_codebook_epoch)
        # Re-register extent if removing old tile happened to empty the same extent.
        self._extents[new_eid] = new_ext
        new_ext.slices[tile_id] = staged
        self._tile_to_extent[tile_id] = new_eid
        return True

    def submit_polled_read(
        self,
        tile_id: str,
        *,
        expected_bpw: float | None = None,
        expected_epoch: int | None = None,
    ) -> PolledIOSQE | None:
        eid = self._tile_to_extent.get(tile_id)
        if eid is None:
            return None
        pid = self._alloc_page()
        if pid is None:
            return None
        sl = self._extents[eid].slices[tile_id]
        exp_bpw = sl.bpw if expected_bpw is None else validate_ftq_bpw(expected_bpw)
        exp_epoch = sl.codebook_epoch if expected_epoch is None else expected_epoch
        sqe_id = self._next_sqe_id
        self._next_sqe_id += 1
        sqe = PolledIOSQE(
            sqe_id=sqe_id,
            tile_id=tile_id,
            extent_id=eid,
            dest_page_id=pid,
            expected_bpw=exp_bpw,
            expected_codebook_epoch=exp_epoch,
            generation=self._page_gen[pid],
        )
        self._inflight[sqe_id] = sqe
        self._page_inflight[pid].add(sqe_id)
        # Snapshot the immutable slice view pinned by this SQE (CoW isolation vs compaction).
        self._pinned_read_slices[sqe_id] = ExtentSlice(
            tile_id=sl.tile_id,
            offset=sl.offset,
            length=sl.length,
            bpw=sl.bpw,
            codebook_epoch=sl.codebook_epoch,
            crc32=sl.crc32,
            ref_cnt=1,
        )
        return sqe

    def cancel_sqe(self, sqe_id: int) -> bool:
        sqe = self._inflight.get(sqe_id)
        if sqe is None or sqe_id in self._cancelled_sqes:
            return False
        self._cancelled_sqes.add(sqe_id)
        if self._page_state[sqe.dest_page_id] == "in_use":
            self._page_state[sqe.dest_page_id] = "quarantined"
        return True

    def free_dest_page(self, page_id: int) -> bool:
        if page_id not in self._page_state:
            return False
        if self._page_state[page_id] == "free":
            return False
        if self._page_inflight[page_id]:
            # Quarantine instead of releasing page memory back to the allocator while DMA is live.
            self._page_state[page_id] = "quarantined"
            return True
        self._page_state[page_id] = "free"
        if page_id not in self._free_pages:
            self._free_pages.append(page_id)
        return True

    def poll_complete(self, sqe_id: int) -> PolledIOCQE | None:
        sqe = self._inflight.pop(sqe_id, None)
        if sqe is None:
            return None
        cancelled = sqe_id in self._cancelled_sqes
        self._cancelled_sqes.discard(sqe_id)
        pid = sqe.dest_page_id
        self._page_inflight[pid].discard(sqe_id)

        eid = self._tile_to_extent.get(sqe.tile_id)
        pinned_sl = self._pinned_read_slices.pop(sqe_id, None)
        actual_bpw = sqe.expected_bpw
        actual_epoch = sqe.expected_codebook_epoch
        status = "cancelled" if cancelled else "ok"

        if not cancelled:
            if pinned_sl is None:
                if eid is None or sqe.tile_id not in self._extents.get(eid, PackedExtent(-1)).slices:
                    self._sibling_corruptions += 1
                    status = "corrupt"
                else:
                    pinned_sl = self._extents[eid].slices[sqe.tile_id]
            if pinned_sl is not None:
                if not self._check_slice_crc(pinned_sl):
                    self._sibling_corruptions += 1
                    status = "crc_mismatch"
                actual_bpw = pinned_sl.bpw
                actual_epoch = pinned_sl.codebook_epoch
                if (
                    abs(actual_bpw - sqe.expected_bpw) > 1e-9
                    or actual_epoch != sqe.expected_codebook_epoch
                ):
                    self._precision_epoch_mismatches += 1

        if self._page_state[pid] == "free" or self._page_gen[pid] != sqe.generation:
            self._uaf_violations += 1
        elif self._page_state[pid] == "quarantined" and not self._page_inflight[pid]:
            self._page_state[pid] = "free"
            if pid not in self._free_pages:
                self._free_pages.append(pid)

        # Clean up any tile whose refs hit zero while the read was in flight.
        if eid is not None and eid in self._extents and sqe.tile_id in self._extents[eid].slices:
            sl = self._extents[eid].slices[sqe.tile_id]
            if sl.ref_cnt == 0 and self._active_sqes_for_tile(sqe.tile_id) == 0:
                self._remove_tile_from_extent(sqe.tile_id)

        cqe = PolledIOCQE(
            sqe_id=sqe_id,
            status=status,
            dest_page_id=pid,
            actual_bpw=actual_bpw,
            actual_codebook_epoch=actual_epoch,
            cancelled=cancelled,
        )
        # Reap immediately in the polled ring model so no stale CQEs accumulate.
        return cqe

    def quiesce(self) -> None:
        for sqe_id in list(self._inflight.keys()):
            self.poll_complete(sqe_id)
        for pid, state in list(self._page_state.items()):
            if state == "quarantined" and not self._page_inflight[pid]:
                self._page_state[pid] = "free"
                if pid not in self._free_pages:
                    self._free_pages.append(pid)
        self._pending_cqes.clear()


class PolledNVMeRingAdapter(ReferenceCompressedPolledStore):
    """Models a direct NVMe / io_uring SQPOLL / NIXL GDS polled ring with quarantine."""

    def __init__(self, total_pages: int = 12, extent_bytes: int = 4096) -> None:
        super().__init__(total_pages=total_pages, extent_bytes=extent_bytes)
        self.engine_kind = "polled_nvme_ring"


class TieredCompressedKVAdapter(ReferenceCompressedPolledStore):
    """Models hot FP8/INT4 write -> async cold trellis compaction with atomic epoch swap."""

    def __init__(self, total_pages: int = 12, extent_bytes: int = 4096) -> None:
        super().__init__(total_pages=total_pages, extent_bytes=extent_bytes)
        self.engine_kind = "tiered_compressed_kv"

    def compact_tile(
        self,
        tile_id: str,
        new_bpw: float,
        new_codebook_epoch: int,
        *,
        fail_midway: bool = False,
    ) -> bool:
        # Enforce strictly monotonic epoch when compaction succeeds on a live tile.
        eid = self._tile_to_extent.get(tile_id)
        if eid is None:
            return False
        cur_epoch = self._extents[eid].slices[tile_id].codebook_epoch
        if not fail_midway and new_codebook_epoch < cur_epoch:
            new_codebook_epoch = cur_epoch + 1
        return super().compact_tile(
            tile_id, new_bpw, new_codebook_epoch, fail_midway=fail_midway
        )


class VariableBitrateExtentAdapter(ReferenceCompressedPolledStore):
    """Models FTQ per-16-row / MoE cold-expert & Apple Silicon 4 KiB extent packing."""

    def __init__(self, total_pages: int = 12, extent_bytes: int = 4096) -> None:
        super().__init__(total_pages=total_pages, extent_bytes=extent_bytes)
        self.engine_kind = "variable_bitrate_extent"


# ---------------------------------------------------------------------------
# 6 Realistic Fault Models (silent without I9–I11 contract checks)
# ---------------------------------------------------------------------------


class PolledCancelEarlyFreeFault(ReferenceCompressedPolledStore):
    """Frees destination page immediately on cancel before CQE drain (violates I9)."""

    def free_dest_page(self, page_id: int) -> bool:
        if page_id not in self._page_state or self._page_state[page_id] == "free":
            return False
        if self._page_inflight[page_id]:
            self._unquarantined_inflight_frees += 1
        self._page_state[page_id] = "free"
        if page_id not in self._free_pages:
            self._free_pages.append(page_id)
        return True


class LateCQEOverwriteReusedPageFault(ReferenceCompressedPolledStore):
    """Allows a cancelled SQE to release its page early and overwrite on late CQE (violates I9)."""

    def cancel_sqe(self, sqe_id: int) -> bool:
        sqe = self._inflight.get(sqe_id)
        if sqe is None or sqe_id in self._cancelled_sqes:
            return False
        self._cancelled_sqes.add(sqe_id)
        pid = sqe.dest_page_id
        # Bug: marks page free immediately while sqe remains in _inflight without generation fence.
        self._page_state[pid] = "free"
        if pid not in self._free_pages:
            self._free_pages.append(pid)
        return True

    def poll_complete(self, sqe_id: int) -> PolledIOCQE | None:
        sqe = self._inflight.pop(sqe_id, None)
        if sqe is None:
            return None
        cancelled = sqe_id in self._cancelled_sqes
        self._cancelled_sqes.discard(sqe_id)
        pid = sqe.dest_page_id
        self._page_inflight[pid].discard(sqe_id)
        if cancelled:
            # Late DMA completion writes into a page that was already freed or reused.
            self._uaf_violations += 1
        return PolledIOCQE(
            sqe_id=sqe_id,
            status="cancelled" if cancelled else "ok",
            dest_page_id=pid,
            actual_bpw=sqe.expected_bpw,
            actual_codebook_epoch=sqe.expected_codebook_epoch,
            cancelled=cancelled,
        )


class AsyncCompactionEpochSkewFault(ReferenceCompressedPolledStore):
    """Drops the codebook_epoch increment during background compaction (violates I10)."""

    def compact_tile(
        self,
        tile_id: str,
        new_bpw: float,
        new_codebook_epoch: int,
        *,
        fail_midway: bool = False,
    ) -> bool:
        eid = self._tile_to_extent.get(tile_id)
        if eid is None or fail_midway:
            return False
        sl = self._extents[eid].slices[tile_id]
        old_epoch = sl.codebook_epoch
        ok = super().compact_tile(tile_id, new_bpw, old_epoch, fail_midway=False)
        if ok and new_codebook_epoch != old_epoch:
            # Caller expects new_codebook_epoch, but backend kept old_epoch metadata.
            self._precision_epoch_mismatches += 1
        return ok


class ProgressiveRefinementBitrateMismatchFault(ReferenceCompressedPolledStore):
    """Reads base-layer bpw while advertising refined bpw in CQE metadata (violates I10)."""

    def submit_polled_read(
        self,
        tile_id: str,
        *,
        expected_bpw: float | None = None,
        expected_epoch: int | None = None,
    ) -> PolledIOSQE | None:
        sqe = super().submit_polled_read(
            tile_id, expected_bpw=expected_bpw, expected_epoch=expected_epoch
        )
        if sqe is not None:
            # Silently downgrade the pinned read slice bitrate if higher than 2.0 bpw.
            pinned = self._pinned_read_slices.get(sqe.sqe_id)
            if pinned is not None and pinned.bpw > 2.0:
                pinned.bpw = 2.0
                pinned.crc32 = _slice_crc32(pinned.tile_id, pinned.bpw, pinned.codebook_epoch)
        return sqe


class PackedExtentSiblingEvictFault(ReferenceCompressedPolledStore):
    """Drops the entire shared 4 KiB extent when one tile hits ref_cnt == 0 (violates I11)."""

    def unpin_tile(self, tile_id: str) -> bool:
        eid = self._tile_to_extent.get(tile_id)
        if eid is None:
            return False
        ext = self._extents[eid]
        sl = ext.slices[tile_id]
        if sl.ref_cnt <= 0:
            return False
        sl.ref_cnt -= 1
        if sl.ref_cnt == 0 and self._active_sqes_for_tile(tile_id) == 0:
            siblings = [tid for tid in ext.slices if tid != tile_id]
            if siblings:
                self._sibling_corruptions += len(siblings)
            for tid in list(ext.slices.keys()):
                self._tile_to_extent.pop(tid, None)
            self._extents.pop(eid, None)
        return True


class TornExtentPartialRollbackFault(ReferenceCompressedPolledStore):
    """Leaks staging extent when compaction fails midway (violates I11)."""

    def compact_tile(
        self,
        tile_id: str,
        new_bpw: float,
        new_codebook_epoch: int,
        *,
        fail_midway: bool = False,
    ) -> bool:
        eid = self._tile_to_extent.get(tile_id)
        if eid is None:
            return False
        if fail_midway:
            # Bug: allocates staging extent and forgets to reclaim it on error.
            self._leaked_extents += 1
            return False
        return super().compact_tile(
            tile_id, new_bpw, new_codebook_epoch, fail_midway=False
        )


CLEAN_COMPRESSED_ADAPTERS: dict[str, Callable[[int], CompressedPolledAdapter]] = {
    "reference-compressed-polled": ReferenceCompressedPolledStore,
    "polled-nvme-ring": PolledNVMeRingAdapter,
    "tiered-compressed-kv": TieredCompressedKVAdapter,
    "variable-bitrate-extent": VariableBitrateExtentAdapter,
}

COMPRESSED_FAULT_MODELS: dict[str, tuple[str, Callable[[int], CompressedPolledAdapter]]] = {
    "polled-cancel-early-free": ("I9", PolledCancelEarlyFreeFault),
    "late-cqe-overwrite-reused": ("I9", LateCQEOverwriteReusedPageFault),
    "async-compaction-epoch-skew": ("I10", AsyncCompactionEpochSkewFault),
    "progressive-bitrate-mismatch": ("I10", ProgressiveRefinementBitrateMismatchFault),
    "packed-extent-sibling-evict": ("I11", PackedExtentSiblingEvictFault),
    "torn-extent-partial-rollback": ("I11", TornExtentPartialRollbackFault),
}


# ---------------------------------------------------------------------------
# Deterministic Multi-Seed Fuzzer, Delta Shrinker & Benchmark
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompressedPolledFuzzConfig:
    """Configuration for deterministic I9–I11 conformance fuzzing."""

    num_seeds: int = 100
    ops_per_seed: int = 100
    total_pages: int = 12


@dataclass(frozen=True)
class CompressedPolledResult:
    """Summary returned by ``run_compressed_polled_suite``."""

    passed: bool
    failed_invariant: str | None = None
    error: str | None = None
    seed: int | None = None
    ops_executed: int = 0
    elapsed_ms: float = 0.0
    trace: tuple[str, ...] = ()
    raw_ops: tuple[tuple[Any, ...], ...] = ()


def _generate_op_sequence(rng: random.Random, ops_per_seed: int) -> list[tuple[Any, ...]]:
    ops: list[tuple[Any, ...]] = []
    tile_pool = [f"t{i}" for i in range(6)]
    for _ in range(ops_per_seed):
        roll = rng.random()
        tid = rng.choice(tile_pool)
        if roll < 0.22:
            bpw = rng.choice(FTQ_BITRATE_LEVELS[:25])  # 1.000..4.000 so multiple slices pack into 4 KiB
            ops.append(("pack", tid, bpw, rng.randint(0, 2)))
        elif roll < 0.32:
            ops.append(("pin", tid))
        elif roll < 0.44:
            ops.append(("unpin", tid))
        elif roll < 0.56:
            bpw = rng.choice(FTQ_BITRATE_LEVELS[:25])
            ops.append(("compact", tid, bpw, rng.randint(1, 5), rng.random() < 0.35))
        elif roll < 0.72:
            ops.append(("submit_read", tid))
        elif roll < 0.80:
            ops.append(("cancel_latest",))
        elif roll < 0.88:
            ops.append(("free_latest_page",))
        else:
            ops.append(("poll_oldest",))
    return ops


def _execute_ops(
    adapter: CompressedPolledAdapter,
    ops: Sequence[tuple[Any, ...]],
    *,
    seed: int | None = None,
    check_invariants: bool = True,
) -> tuple[list[str], int]:
    trace: list[str] = []
    sqe_queue: list[int] = []
    page_queue: list[int] = []
    executed = 0

    for op in ops:
        kind = op[0]
        executed += 1
        if kind == "pack":
            _, tid, bpw, epoch = op
            adapter.pack_tile(tid, bpw, epoch)
            trace.append(f"pack({tid},{bpw:.3f},e{epoch})")
        elif kind == "pin":
            _, tid = op
            adapter.pin_tile(tid)
            trace.append(f"pin({tid})")
        elif kind == "unpin":
            _, tid = op
            adapter.unpin_tile(tid)
            trace.append(f"unpin({tid})")
        elif kind == "compact":
            _, tid, bpw, epoch, fail_mid = op
            adapter.compact_tile(tid, bpw, epoch, fail_midway=fail_mid)
            trace.append(f"compact({tid},{bpw:.3f},e{epoch},fail={fail_mid})")
        elif kind == "submit_read":
            _, tid = op
            sqe = adapter.submit_polled_read(tid)
            if sqe is not None:
                sqe_queue.append(sqe.sqe_id)
                page_queue.append(sqe.dest_page_id)
            trace.append(f"read({tid})")
        elif kind == "cancel_latest":
            if sqe_queue:
                sid = sqe_queue[-1]
                adapter.cancel_sqe(sid)
                trace.append(f"cancel({sid})")
        elif kind == "free_latest_page":
            if page_queue:
                pid = page_queue.pop()
                adapter.free_dest_page(pid)
                trace.append(f"free(p{pid})")
        elif kind == "poll_oldest":
            if sqe_queue:
                sid = sqe_queue.pop(0)
                adapter.poll_complete(sid)
                trace.append(f"poll({sid})")

        if check_invariants:
            snap = adapter.snapshot()
            check_i9_dma_quiesce(snap, seed=seed, trace=trace)
            check_i10_precision_fidelity(snap, seed=seed, trace=trace)
            check_i11_extent_conservation(snap, at_quiesce=False, seed=seed, trace=trace)

    adapter.quiesce()
    trace.append("quiesce()")
    if check_invariants:
        snap = adapter.snapshot()
        check_i9_dma_quiesce(snap, seed=seed, trace=trace)
        check_i10_precision_fidelity(snap, seed=seed, trace=trace)
        check_i11_extent_conservation(snap, at_quiesce=True, seed=seed, trace=trace)
    return trace, executed


def run_compressed_polled_suite(
    factory: Callable[[int], CompressedPolledAdapter],
    config: CompressedPolledFuzzConfig | None = None,
) -> CompressedPolledResult:
    """Run multi-seed deterministic conformance fuzzing for invariants I9–I11."""
    cfg = config or CompressedPolledFuzzConfig()
    t0 = time.perf_counter()
    total_ops = 0
    for seed in range(cfg.num_seeds):
        rng = random.Random(seed)
        ops = _generate_op_sequence(rng, cfg.ops_per_seed)
        adapter = factory(cfg.total_pages)
        try:
            _, executed = _execute_ops(adapter, ops, seed=seed, check_invariants=True)
            total_ops += executed
        except CompressedPolledViolation as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CompressedPolledResult(
                passed=False,
                failed_invariant=exc.invariant,
                error=str(exc),
                seed=seed,
                ops_executed=total_ops + len(exc.trace),
                elapsed_ms=elapsed_ms,
                trace=tuple(exc.trace),
                raw_ops=tuple(ops),
            )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CompressedPolledResult(
        passed=True,
        ops_executed=total_ops,
        elapsed_ms=elapsed_ms,
    )


def shrink_compressed_trace(
    factory: Callable[[int], CompressedPolledAdapter],
    ops: Sequence[tuple[Any, ...]],
    target_invariant: str,
    *,
    total_pages: int = 12,
) -> tuple[tuple[Any, ...], ...]:
    """Greedy delta-debugging shrinker preserving the target I9–I11 failure."""

    def fails_target(candidate: Sequence[tuple[Any, ...]]) -> bool:
        adapter = factory(total_pages)
        try:
            _execute_ops(adapter, candidate, check_invariants=True)
            return False
        except CompressedPolledViolation as exc:
            return exc.invariant == target_invariant

    # First trim prefix after failure point to keep shrinking fast.
    best = list(ops)
    if not fails_target(best):
        return tuple(best)

    # Binary prefix cut.
    lo, hi = 1, len(best)
    while lo < hi:
        mid = (lo + hi) // 2
        if fails_target(best[:mid]):
            hi = mid
        else:
            lo = mid + 1
    best = best[:lo]

    # Single-element greedy deletion pass.
    changed = True
    while changed and len(best) > 1:
        changed = False
        idx = 0
        while idx < len(best):
            candidate = best[:idx] + best[idx + 1 :]
            if candidate and fails_target(candidate):
                best = candidate
                changed = True
            else:
                idx += 1
    return tuple(best)


def run_compressed_polled_benchmark(stress_seeds: int = 200) -> dict[str, Any]:
    """Benchmark clean adapters (FPR) and fault models (naive vs I9–I11 + shrinker)."""
    clean_cfg = CompressedPolledFuzzConfig(num_seeds=stress_seeds, ops_per_seed=80, total_pages=12)
    clean_results: dict[str, dict[str, Any]] = {}
    false_positives = 0
    total_clean_ops = 0

    for name, factory in CLEAN_COMPRESSED_ADAPTERS.items():
        res = run_compressed_polled_suite(factory, clean_cfg)
        total_clean_ops += res.ops_executed
        if not res.passed:
            false_positives += 1
        clean_results[name] = {
            "passed": res.passed,
            "failed_invariant": res.failed_invariant,
            "ops_executed": res.ops_executed,
            "elapsed_ms": round(res.elapsed_ms, 2),
        }

    fault_cfg = CompressedPolledFuzzConfig(num_seeds=100, ops_per_seed=80, total_pages=12)
    fault_results: dict[str, dict[str, Any]] = {}
    caught = 0
    naive_caught = 0

    for name, (expected_inv, factory) in COMPRESSED_FAULT_MODELS.items():
        res = run_compressed_polled_suite(factory, fault_cfg)
        # Check naive crash-only run on the same failing op sequence.
        naive_raised = False
        if not res.passed and res.raw_ops:
            try:
                _execute_ops(factory(fault_cfg.total_pages), res.raw_ops, check_invariants=False)
            except Exception:
                naive_raised = True
        if naive_raised:
            naive_caught += 1

        shrunk_len = 0
        raw_len = len(res.raw_ops)
        if not res.passed and res.failed_invariant == expected_inv:
            caught += 1
            shrunk = shrink_compressed_trace(
                factory, res.raw_ops, expected_inv, total_pages=fault_cfg.total_pages
            )
            shrunk_len = len(shrunk)

        fault_results[name] = {
            "expected_invariant": expected_inv,
            "caught_invariant": res.failed_invariant,
            "naive_caught": naive_raised,
            "elapsed_ms": round(res.elapsed_ms, 3),
            "raw_ops": raw_len,
            "shrunk_ops": shrunk_len,
        }

    return {
        "clean_adapters": len(CLEAN_COMPRESSED_ADAPTERS),
        "stress_seeds_per_adapter": stress_seeds,
        "total_clean_ops": total_clean_ops,
        "false_positives": false_positives,
        "fault_models": len(COMPRESSED_FAULT_MODELS),
        "naive_caught": naive_caught,
        "contract_caught": caught,
        "clean_results": clean_results,
        "fault_results": fault_results,
    }


__all__ = [
    "BitrateSpec",
    "CLEAN_COMPRESSED_ADAPTERS",
    "COMPRESSED_FAULT_MODELS",
    "CompressedPolledAdapter",
    "CompressedPolledFuzzConfig",
    "CompressedPolledResult",
    "CompressedPolledSnapshot",
    "CompressedPolledViolation",
    "ExtentSlice",
    "FTQ_BITRATE_LEVELS",
    "FTQ_BPW_STEP",
    "FTQ_MAX_BPW",
    "FTQ_MIN_BPW",
    "PackedExtent",
    "PolledIOCQE",
    "PolledIOSQE",
    "PolledNVMeRingAdapter",
    "ReferenceCompressedPolledStore",
    "TieredCompressedKVAdapter",
    "VariableBitrateExtentAdapter",
    "check_i10_precision_fidelity",
    "check_i11_extent_conservation",
    "check_i9_dma_quiesce",
    "run_compressed_polled_benchmark",
    "run_compressed_polled_suite",
    "shrink_compressed_trace",
    "validate_ftq_bpw",
]
