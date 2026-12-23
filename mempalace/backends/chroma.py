"""ChromaDB-backed MemPalace storage backend (RFC 001 reference implementation)."""

import contextlib
import datetime as _dt
import gc
import logging
import os
import sqlite3
import uuid
import weakref
from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.api.shared_system_client import SharedSystemClient

from ..palace_lock import palace_write_lock

from .base import (
    BaseBackend,
    BaseCollection,
    GetResult,
    HealthStatus,
    PalaceNotFoundError,
    PalaceRef,
    QueryResult,
    UnsupportedFilterError,
    _IncludeSpec,
)

logger = logging.getLogger(__name__)


_REQUIRED_OPERATORS = frozenset({"$eq", "$ne", "$in", "$nin", "$and", "$or", "$contains"})
_OPTIONAL_OPERATORS = frozenset({"$gt", "$gte", "$lt", "$lte"})
_SUPPORTED_OPERATORS = _REQUIRED_OPERATORS | _OPTIONAL_OPERATORS

# HNSW tuning. Two competing failure modes shape the choice:
#
#   1. link_lists.bin sparse-bloat on large mines (#344). Pre-content-
#      addressed-ID palaces re-inserted the same position-derived IDs on
#      every re-mine; each re-insert triggered a persistDirty() seek-drift
#      cycle, growing link_lists.bin into hundreds of GB sparse, eventually
#      segfaulting. The original guard pushed batch_size=50_000 to defer
#      persistence past the resize-cycle window.
#
#   2. embeddings_queue stranding under incremental writes. ChromaDB's
#      consumer pulls from the queue only when its in-memory _curr_batch
#      reaches batch_size. With batch_size=50_000, any write that adds
#      fewer pending records than that — every Stop-hook ingest, every
#      small mine — sits in the queue forever. The 16k-drawer divergence
#      we observe in steady-state hook traffic is exactly this.
#
# Content-addressed drawer IDs (commit 324d363, NORMALIZE_VERSION 3)
# closed the duplicate-re-insert path that drove failure mode #1: today's
# upserts hash deterministically and don't churn the resize cycle.
# Lowering the guard to 1_000 keeps a flush cadence the queue compactor
# can actually reach under hook-driven writes. Existing palaces baked at
# 50_000 retrofit on the next cold-start auto-drain (see
# _maybe_auto_drain_unflushed_queue).
_HNSW_BLOAT_GUARD = {
    "hnsw:batch_size": 1_000,
    "hnsw:sync_threshold": 1_000,
}

# Small-collection variant of the bloat guard. Closets and other indexes
# whose total size is bounded well below the resize-cycle threshold (~10k
# entries — see PR #344) never reach `sync_threshold=50_000` and would
# leave their HNSW pickle permanently unflushed. `hnsw_capacity_status`
# then reports them DIVERGED once sqlite crosses 2,000 rows, search
# falls through to BM25-only, and `mempalace repair --mode legacy` is
# the recommended remedy — but rebuilding a never-flushed segment hits
# chromadb's missing-pickle path and SIGSEGVs on 1.5.x.
#
# A 100-item threshold flushes during normal closet upsert batches
# without re-introducing the resize-cycle bloat (which only fires when
# a single collection grows past ~10k items).
_HNSW_BLOAT_GUARD_SMALL = {
    "hnsw:batch_size": 100,
    "hnsw:sync_threshold": 100,
}

# Collection names whose total size is bounded well below 10k entries
# and therefore need the small-collection guard. Adding a name here is
# a deliberate signal that the collection is index-shaped (closets,
# summaries, etc.) rather than verbatim drawer storage.
_SMALL_COLLECTIONS = frozenset({"mempalace_closets"})


def _hnsw_metadata_for(collection_name: str) -> dict:
    """Return the HNSW guard metadata appropriate for ``collection_name``.

    Bounded-size index collections (``mempalace_closets``) get a low
    sync threshold so their pickle actually flushes during normal use.
    Drawer-shaped collections keep the 50_000 guard from PR #344.
    """
    if collection_name in _SMALL_COLLECTIONS:
        return _HNSW_BLOAT_GUARD_SMALL
    return _HNSW_BLOAT_GUARD


def _validate_where(where: Optional[dict]) -> None:
    """Scan a where-clause for unknown operators and raise ``UnsupportedFilterError``.

    Spec (RFC 001 §1.4): silent dropping of unknown operators is forbidden.
    """
    if not where:
        return
    stack = [where]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        for k, v in node.items():
            if k.startswith("$") and k not in _SUPPORTED_OPERATORS:
                raise UnsupportedFilterError(f"operator {k!r} not supported by chroma backend")
            if isinstance(v, dict):
                stack.append(v)
            elif isinstance(v, list):
                stack.extend(x for x in v if isinstance(x, dict))


def _segment_appears_healthy(seg_dir: str) -> bool:
    """Return True if a chromadb HNSW segment dir looks intact.

    Sniff-tests the chromadb-written segment metadata file
    (``index_metadata.pickle``) for its expected format bytes without
    parsing it. ChromaDB writes that file after a successful HNSW flush;
    a complete write starts with byte ``0x80`` and ends with byte
    ``0x2e`` (the protocol/terminator byte sequence chromadb serializes
    with). If both bytes are present and the file is non-trivially sized,
    chromadb will load the segment cleanly even when its on-disk mtime
    trails ``chroma.sqlite3`` — which is the *steady state* under
    chromadb 1.5.x's async batched flush, not corruption.

    A missing metadata file is treated as "fresh / never-flushed" and
    considered healthy. Renaming an empty dir orphans nothing, and a
    real corruption case manifests as a present-but-malformed file or a
    chromadb load error caught downstream by palace-daemon's
    ``_auto_repair`` retry path.

    Deliberately format-sniffs only; never deserializes. Deserialization
    can execute arbitrary code, and the byte-sniff is sufficient to
    distinguish a complete write from truncation, zero-fill, or
    partial-flush corruption.

    Assumes pickle protocol >= 2 (``0x80`` PROTO marker). Matches what
    chromadb writes today; if a future chromadb version emits protocol
    0/1 segments, this check would start returning False on healthy
    files and quarantine_stale_hnsw would conservatively rename them
    out of the way (lazy rebuild on next open recovers).
    """
    meta_path = os.path.join(seg_dir, "index_metadata.pickle")
    if not os.path.isfile(meta_path):
        # No metadata file. Two cases:
        #  - Truly fresh / empty: data_level0.bin is absent or 0 bytes
        #    too. Renaming would orphan nothing; consider healthy.
        #  - Mid-write corruption: data_level0.bin is non-empty (HNSW
        #    data was written) but the pickle never landed (chromadb
        #    crashed mid-flush, or sync_threshold was never crossed —
        #    the closet-flush incident leaves segments in exactly this
        #    shape). The next PersistentClient open SIGSEGVs in
        #    chromadb's Rust HNSW loader, so this case must NOT be
        #    classified healthy.
        data_path = os.path.join(seg_dir, "data_level0.bin")
        try:
            data_size = os.path.getsize(data_path) if os.path.isfile(data_path) else 0
        except OSError:
            return False
        return data_size == 0
    try:
        size = os.path.getsize(meta_path)
        # A real chromadb metadata file is at least tens of bytes; a
        # smaller-than-floor file is almost certainly truncated.
        if size < 16:
            return False
        with open(meta_path, "rb") as f:
            head = f.read(2)
            f.seek(-1, 2)  # last byte
            tail = f.read(1)
    except OSError:
        return False
    return len(head) == 2 and head[0] == 0x80 and tail == b"\x2e"


def quarantine_stale_hnsw(palace_path: str, stale_seconds: float = 300.0) -> list[str]:
    """Rename HNSW segment dirs that are both stale-by-mtime AND fail an
    integrity sniff-test.

    Catches the segfault failure mode from #823 (semantic search stale
    after ``add_drawer``), observed at neo-cortex-mcp#2 (SIGSEGV on
    ``count()`` with chromadb 1.5.5), and acknowledged as by-design at
    chroma-core/chroma#2594. Renaming a corrupt segment lets chromadb
    rebuild lazily on next open instead of segfaulting.

    Two-stage check:

    1. **mtime gate.** If ``chroma.sqlite3`` is less than
       ``stale_seconds`` newer than the segment's ``data_level0.bin``,
       skip — chromadb is in normal write-path territory.

    2. **Integrity gate** (``_segment_appears_healthy``). Even when the
       mtime gap exceeds the threshold, a segment whose
       ``index_metadata.pickle`` passes a format sniff-test is healthy:
       chromadb 1.5.x flushes HNSW state asynchronously and a clean
       shutdown does NOT force-flush, so the on-disk HNSW is *always*
       somewhat older than ``chroma.sqlite3``. Production observation
       (2026-04-26 disks daemon): three of three segments quarantined
       on every cold start, with 538-557s gaps, leaving the 151K-drawer
       palace with vector_ranked=0 until rebuild. Renaming a healthy
       segment based on mtime alone destroys a valid index — chromadb
       creates an empty replacement, orphaning every drawer in sqlite
       from vector recall until the operator runs ``mempalace repair
       --mode rebuild`` (15+ min on a 151K palace).

    Only segments that pass stage 1 (suspiciously stale) AND fail stage
    2 (metadata file truncated, zero-filled, or absent-with-data) are
    renamed to ``<uuid>.drift-<timestamp>``. The original directory is
    renamed, not deleted, so recovery remains possible if the heuristic
    misfires.

    The default threshold (5 min) is advisory under daemon-strict; the
    integrity gate is what actually distinguishes corruption from flush
    lag. The threshold still matters for the cross-machine replication
    case (#823), where it bounds how stale a Syncthing-replicated
    segment can be before we look harder at it.

    Args:
        palace_path: path to the palace directory containing ``chroma.sqlite3``
        stale_seconds: minimum mtime gap to *consider* a segment for quarantine

    Returns:
        List of paths that were quarantined (empty if nothing actually
        looked corrupt).
    """
    db_path = os.path.join(palace_path, "chroma.sqlite3")
    if not os.path.isfile(db_path):
        return []
    try:
        sqlite_mtime = os.path.getmtime(db_path)
    except OSError:
        return []

    moved: list[str] = []
    try:
        entries = os.listdir(palace_path)
    except OSError:
        return []

    for name in entries:
        if "-" not in name or name.startswith(".") or ".drift-" in name:
            continue
        seg_dir = os.path.join(palace_path, name)
        if not os.path.isdir(seg_dir):
            continue
        hnsw_bin = os.path.join(seg_dir, "data_level0.bin")
        if not os.path.isfile(hnsw_bin):
            continue
        try:
            hnsw_mtime = os.path.getmtime(hnsw_bin)
        except OSError:
            continue
        if sqlite_mtime - hnsw_mtime < stale_seconds:
            continue

        # Stage 2: integrity gate. mtime drift is necessary but not
        # sufficient — chromadb's async flush makes drift the steady-
        # state condition. A healthy segment metadata file proves
        # chromadb can open the segment without segfault; don't
        # quarantine a healthy index.
        if _segment_appears_healthy(seg_dir):
            logger.info(
                "HNSW mtime gap %.0fs on %s exceeds threshold but segment "
                "metadata file is intact — flush-lag, not corruption. "
                "Leaving in place.",
                sqlite_mtime - hnsw_mtime,
                seg_dir,
            )
            continue

        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        target = f"{seg_dir}.drift-{stamp}"
        try:
            os.rename(seg_dir, target)
            moved.append(target)
            logger.warning(
                "Quarantined corrupt HNSW segment %s (sqlite %.0fs newer than HNSW, integrity check failed); renamed to %s",
                seg_dir,
                sqlite_mtime - hnsw_mtime,
                target,
            )
        except OSError:
            logger.exception("Failed to quarantine corrupt HNSW segment %s", seg_dir)
    return moved


def _vector_segment_id(palace_path: str, collection_name: str) -> Optional[str]:
    """Return the VECTOR segment UUID for ``collection_name`` or ``None``.

    Reads ``chroma.sqlite3`` directly so we never have to load a segment
    that may segfault on open (#1222 is exactly this case).
    """
    db_path = os.path.join(palace_path, "chroma.sqlite3")
    if not os.path.isfile(db_path):
        return None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = conn.execute(
                """
                SELECT s.id
                FROM segments s
                JOIN collections c ON s.collection = c.id
                WHERE c.name = ? AND s.scope = 'VECTOR'
                LIMIT 1
                """,
                (collection_name,),
            ).fetchone()
            return row[0] if row else None
        finally:
            conn.close()
    except sqlite3.Error:
        return None


class _PersistentDataStub:
    """Minimal stand-in for chromadb's ``PersistentData`` during safe unpickling.

    Accepts any constructor args so pickle's REDUCE opcode succeeds,
    captures ``__setstate__`` into ``__dict__``. Only used by
    :func:`_hnsw_element_count` — never persisted, never re-pickled.
    """

    def __init__(self, *args, **kwargs):
        # Some chromadb versions pickle PersistentData by passing init args
        # positionally via REDUCE. We don't care about reconstructing the
        # object faithfully — we only need the id_to_label dict — so swallow
        # all positional args and re-expose the relevant attributes via
        # __setstate__ or __dict__ population further down.
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            # (slot_state, dict_state) two-tuple form — only the dict part has
            # the named attributes we care about.
            self.__dict__.update(state[1])


class _SafePersistentDataUnpickler:
    """Whitelist-only unpickler for ``index_metadata.pickle``.

    Allows only ``PersistentData`` from chromadb's HNSW module; everything
    else raises ``UnpicklingError``. Standard container types (dict, list,
    tuple, str, int, float) are handled by the pickle machinery itself
    and don't need allowlisting via ``find_class`` — only constructed
    classes do.

    This is the same trust model chromadb uses (it pickles its own files),
    but with a tight class allowlist so a tampered file can't instantiate
    arbitrary classes during deserialization.
    """

    _ALLOWED = frozenset(
        {
            (
                "chromadb.segment.impl.vector.local_persistent_hnsw",
                "PersistentData",
            ),
        }
    )

    @classmethod
    def load(cls, path: str):
        import pickle

        class _Restricted(pickle.Unpickler):
            def find_class(self, module: str, name: str):
                if (module, name) in cls._ALLOWED:
                    return _PersistentDataStub
                raise pickle.UnpicklingError(f"disallowed class: {module}.{name}")

        with open(path, "rb") as f:
            return _Restricted(f).load()


def _hnsw_element_count(palace_path: str, segment_id: str) -> Optional[int]:
    """Return the element count chromadb thinks the HNSW segment holds.

    Reads ``index_metadata.pickle`` via a tight-allowlist unpickler and
    counts ``id_to_label`` entries. This is the count chromadb consults
    when sizing/loading the HNSW index on next open — distinct from
    hnswlib's internal ``cur_element_count`` in the binary files. For
    #1222's divergence check this is the number that matters, because it
    is what gets compared against ``count() * resize_factor`` when
    chromadb decides whether to resize HNSW on load.

    Uses :class:`_SafePersistentDataUnpickler` rather than chromadb's own
    ``PersistentData.load_from_file`` so the probe works even when
    ``hnswlib`` is not installed (chromadb's persistent_hnsw module
    imports hnswlib at module load — a probe that requires hnswlib would
    refuse to run in environments where the segfault risk is moot
    anyway). The allowlisted unpickler is also the safer default: the
    pickle file is owned by the same user, but a tighter trust boundary
    costs us nothing.

    Returns ``None`` when the file is absent (fresh / never-flushed
    segment) or the unpickle fails. Callers treat ``None`` as "unknown".
    """
    pickle_path = os.path.join(palace_path, segment_id, "index_metadata.pickle")
    if not os.path.isfile(pickle_path):
        return None
    try:
        pd = _SafePersistentDataUnpickler.load(pickle_path)
        # ChromaDB serializes PersistentData differently across versions:
        # 1.5.x writes a plain dict via ``__reduce_ex__``; older versions
        # pickled the class instance and rely on ``__setstate__`` to
        # populate ``__dict__``. Handle both shapes.
        if isinstance(pd, dict):
            id_to_label = pd.get("id_to_label")
        else:
            id_to_label = getattr(pd, "id_to_label", None)
        if isinstance(id_to_label, dict):
            return len(id_to_label)
        return None
    except Exception:
        logger.debug("_hnsw_element_count failed for %s", pickle_path, exc_info=True)
        return None


def _hnsw_length_bin_estimate(palace_path: str, segment_id: str) -> Optional[int]:
    """Estimate the HNSW element count from ``length.bin`` (4 bytes/element).

    hnswlib's ``length.bin`` stores one uint32 per added element, so its
    size tracks ``total_elements_added`` (verified against production
    pickles: 729,356 bytes / 4 = 182,339 = the pickle's count). Used when
    the pickle is absent, where trusting ``data_level0.bin``'s mere
    presence proved wrong: chromadb 1.5.7 recreates an *empty* index
    (167 KB binary, 400-byte length.bin) over a segment whose pickle was
    deleted, and the old heuristic reported it as a healthy full index.

    Upper bound of the live count when elements were deleted; fine for
    divergence detection, which only cares about sqlite >> hnsw.
    """
    path = os.path.join(palace_path, segment_id, "length.bin")
    try:
        size = os.path.getsize(path) if os.path.isfile(path) else 0
    except OSError:
        return None
    return size // 4 if size > 0 else None


# Divergence threshold: chromadb's HNSW flushes asynchronously, so HNSW
# typically lags sqlite by up to ``sync_threshold`` (default 1000) records
# under active write load — that's the *brute-force batch* that hasn't
# been compacted into HNSW yet, plus the un-persisted tail beyond the
# last sync. Two synchronization windows worth (2 × sync_threshold = 2000)
# is a safe steady-state ceiling; anything past that is real divergence,
# not flush-lag.
#
# The #1222 case was 176 613 missing out of 192 997 (91% gone) — orders
# of magnitude past 2000. A typical post-mine palace shows a few hundred
# to ~1000 missing, well under threshold.
_HNSW_DIVERGENCE_ABSOLUTE = 2000
_HNSW_DIVERGENCE_FRACTION = 0.10


def hnsw_capacity_status(palace_path: str, collection_name: str = "mempalace_drawers") -> dict:
    """Compare sqlite embedding count against HNSW element count.

    The #1222 failure mode: ``max_elements`` froze at 16 384 while sqlite
    accumulated 192 997 embeddings. Every subsequent tool call segfaulted
    when chromadb tried to load the undersized HNSW. This probe runs
    *before* anything touches the segment so we can warn (or fall back to
    BM25) instead of crashing.

    Returns a dict with:

    * ``segment_id``       — VECTOR segment UUID, or ``None`` if no palace
    * ``sqlite_count``     — embeddings present in chroma.sqlite3
    * ``hnsw_count``       — elements chromadb's pickle knows about
    * ``divergence``       — ``sqlite_count - hnsw_count`` when both known
    * ``diverged``         — True when divergence exceeds the threshold
    * ``status``           — ``"ok"`` | ``"diverged"`` | ``"unknown"``
    * ``message``          — human-readable summary

    Never raises — a probe that throws would defeat the point.
    """
    out: dict[str, Any] = {
        "segment_id": None,
        "sqlite_count": None,
        "hnsw_count": None,
        "divergence": None,
        "diverged": False,
        "status": "unknown",
        "message": "",
    }

    try:
        seg_id = _vector_segment_id(palace_path, collection_name)
        out["segment_id"] = seg_id

        sqlite_count = _sqlite_embedding_count(palace_path, collection_name)
        out["sqlite_count"] = sqlite_count

        if seg_id is None or sqlite_count is None:
            out["message"] = "palace state unreadable; skipping HNSW capacity check"
            return out

        hnsw_count = _hnsw_element_count(palace_path, seg_id)
        out["hnsw_count"] = hnsw_count

        note = ""
        if hnsw_count is None:
            # No pickle. Three sub-cases distinguished by what's on disk:
            #
            #  A) Segment dir exists with non-empty ``data_level0.bin``:
            #     estimate the element count from ``length.bin`` and run
            #     the normal divergence math. We previously trusted the
            #     binary's presence and reported sqlite_count as the HNSW
            #     count ("binary loadable" heuristic) — disproven
            #     2026-07-14: chromadb 1.5.7 recreates an *empty* index
            #     over a pickle-less segment, and that heuristic reported
            #     the emptied 182k-drawer segment as a healthy full one.
            #
            #  B) Segment dir absent or ``data_level0.bin`` empty/missing
            #     AND sqlite holds clearly more than two flush windows
            #     worth: real divergence — the segment has never received
            #     any persisted data even though sqlite has substantial
            #     content. Existing #1222 behavior; recommend ``mempalace
            #     repair``.
            #
            #  C) Empty/fresh segment under threshold: skip.
            seg_dir = os.path.join(palace_path, seg_id)
            data_path = os.path.join(seg_dir, "data_level0.bin")
            try:
                data_size = os.path.getsize(data_path) if os.path.isfile(data_path) else 0
            except OSError:
                data_size = 0

            estimate = _hnsw_length_bin_estimate(palace_path, seg_id) if data_size > 0 else None
            if estimate is not None:
                # Sub-case A: binary present, pickle absent — fall through
                # to the divergence math with the length.bin estimate.
                hnsw_count = estimate
                out["hnsw_count"] = estimate
                note = " (pickle absent — count estimated from length.bin)"
            elif data_size > 0:
                # Binary present but no length.bin to estimate from —
                # element count unverifiable; assume the worst past the
                # absolute threshold.
                if sqlite_count > _HNSW_DIVERGENCE_ABSOLUTE:
                    out["status"] = "diverged"
                    out["diverged"] = True
                    out["divergence"] = sqlite_count
                    out["message"] = (
                        f"sqlite holds {sqlite_count:,} embeddings but the HNSW "
                        "segment's pickle is absent and its element count is "
                        "unverifiable. Run `mempalace repair`."
                    )
                else:
                    out["message"] = "HNSW segment pickle absent and count unverifiable; skipping"
                return out
            elif sqlite_count > _HNSW_DIVERGENCE_ABSOLUTE:
                # Sub-case B: existing #1222 behavior unchanged.
                out["status"] = "diverged"
                out["diverged"] = True
                out["divergence"] = sqlite_count
                out["message"] = (
                    f"sqlite holds {sqlite_count:,} embeddings but the HNSW segment "
                    "has never flushed metadata — vector search will return nothing "
                    "until the segment is rebuilt. Run `mempalace repair`."
                )
                return out
            else:
                # Sub-case C: empty/fresh, under threshold.
                out["message"] = "HNSW segment metadata not yet flushed; skipping"
                return out

        divergence = sqlite_count - hnsw_count
        out["divergence"] = divergence
        threshold = max(_HNSW_DIVERGENCE_ABSOLUTE, int(sqlite_count * _HNSW_DIVERGENCE_FRACTION))
        if divergence > threshold:
            out["status"] = "diverged"
            out["diverged"] = True
            pct = 100.0 * divergence / max(sqlite_count, 1)
            out["message"] = (
                f"HNSW index holds {hnsw_count:,} elements but sqlite has "
                f"{sqlite_count:,} embeddings — {divergence:,} drawers ({pct:.0f}%) "
                f"are invisible to vector search. Run `mempalace repair` to rebuild.{note}"
            )
        else:
            out["status"] = "ok"
            out["message"] = (
                f"HNSW {hnsw_count:,} / sqlite {sqlite_count:,} (within flush-lag tolerance){note}"
            )
    except Exception:
        logger.debug("hnsw_capacity_status failed", exc_info=True)
        out["message"] = "HNSW capacity probe raised; skipping"
    return out


# Divergence above this is no longer queue stranding — it's a missing
# segment binary, a deleted/quarantined directory, or post-truncation
# corruption. Auto-drain can't help; explicit ``mempalace repair`` is
# the correct response. Kept loosely aligned with the historical
# bloat-guard ceiling (50_000) so the gap on a freshly-baked
# pre-content-addressed-ID palace never auto-recovers silently.
_AUTO_DRAIN_MAX_DIVERGENCE = 50_000


def _maybe_auto_drain_unflushed_queue(palace_path: str) -> None:
    """Drain a queue-stranded drawers segment if probe shows stranding.

    Cold-start companion to ``quarantine_stale_hnsw``. Where quarantine
    handles "the segment file is corrupt", this handles "the segment is
    fine but ChromaDB's queue compactor never reached batch_size and
    stranded the trailing buffer in embeddings_queue". See
    :func:`mempalace.repair.recover_unflushed_buffer` for the cause.

    Conservative gating: fires only when ``hnsw_capacity_status``
    reports diverged with ``0 < divergence < _AUTO_DRAIN_MAX_DIVERGENCE``.
    Larger gaps are usually structural (missing segment, post-truncation,
    cross-machine replica drift) and need explicit repair.

    Best-effort: any failure is logged at DEBUG and swallowed. The
    caller still gets a working client — auto-drain is a healing
    optimization, not a correctness gate.
    """
    try:
        cap = hnsw_capacity_status(palace_path, "mempalace_drawers")
    except Exception:
        logger.debug("auto-drain probe raised on %s", palace_path, exc_info=True)
        return
    if not cap.get("diverged"):
        return
    divergence = cap.get("divergence") or 0
    if divergence <= 0 or divergence >= _AUTO_DRAIN_MAX_DIVERGENCE:
        return
    try:
        from ..repair import recover_unflushed_buffer

        recover_unflushed_buffer(palace_path, quiet=True)
    except Exception:
        logger.debug("auto-drain failed on %s", palace_path, exc_info=True)


def _sqlite_embedding_count(palace_path: str, collection_name: str) -> Optional[int]:
    """Count rows in chroma.sqlite3.embeddings for ``collection_name``.

    Mirrors :func:`mempalace.repair.sqlite_drawer_count` but kept in this
    module so the backend probe doesn't pull in the repair CLI module.
    """
    db_path = os.path.join(palace_path, "chroma.sqlite3")
    if not os.path.isfile(db_path):
        return None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = conn.execute(
                """
                SELECT COUNT(*)
                FROM embeddings e
                JOIN segments s ON e.segment_id = s.id
                JOIN collections c ON s.collection = c.id
                WHERE c.name = ?
                """,
                (collection_name,),
            ).fetchone()
            return int(row[0]) if row and row[0] is not None else None
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def _pin_hnsw_threads(collection) -> None:
    """Best-effort retrofit: pin ``hnsw:num_threads=1`` on an existing collection.

    Fresh collections set this via ``metadata=`` at creation. Legacy palaces
    built before that change keep the default (parallel insert) and can hit
    the HNSW race described in #974/#965. ChromaDB's
    ``collection.modify(configuration=...)`` lets us re-apply ``num_threads=1``
    in memory at load time so every new process is protected.

    Note: in chromadb 1.5.x the modified ``configuration_json["hnsw"]`` does
    not persist to disk across ``PersistentClient`` reopens, so this must
    run on every ``get_collection`` call, not just once.
    """
    try:
        from chromadb.api.collection_configuration import (
            UpdateCollectionConfiguration,
            UpdateHNSWConfiguration,
        )
    except ImportError:
        logger.debug("_pin_hnsw_threads skipped: chromadb too old", exc_info=True)
        return
    try:
        collection.modify(
            configuration=UpdateCollectionConfiguration(hnsw=UpdateHNSWConfiguration(num_threads=1))
        )
    except Exception:
        logger.debug("_pin_hnsw_threads modify failed", exc_info=True)


_BLOB_FIX_MARKER = ".blob_seq_ids_migrated"


def _fix_blob_seq_ids(palace_path: str) -> None:
    """Fix ChromaDB 0.6.x -> 1.5.x migration bug: BLOB seq_ids -> INTEGER.

    ChromaDB 0.6.x stored seq_id as big-endian 8-byte BLOBs. ChromaDB 1.5.x
    expects INTEGER. The auto-migration doesn't convert existing rows, causing
    the Rust compactor to crash with "mismatched types; Rust type u64 (as SQL
    type INTEGER) is not compatible with SQL type BLOB".

    Scoped to the ``embeddings`` table only. The ``max_seq_id`` table used
    to be included in this loop, but chromadb 1.5.x writes its own BLOB
    format there (``b'\\x11\\x11'`` + 6 ASCII digits). Misinterpreting that
    format via ``int.from_bytes(..., 'big')`` yields a ~1.23e18 integer
    that silently suppresses every subsequent write for the affected
    segment (``embeddings_queue`` filters on ``seq_id > start``). chromadb
    owns the ``max_seq_id`` column — we leave it alone. Palaces already
    poisoned by the old behaviour can be repaired via
    ``mempalace repair --mode max-seq-id``.

    Defense-in-depth: rows with the sysdb-10 ``b'\\x11\\x11'`` prefix in
    ``embeddings`` are skipped rather than converted. Real 0.6.x BLOBs are
    pure big-endian u64 with no text prefix, so the prefix check is a
    no-op for genuine legacy data.

    Must run BEFORE PersistentClient is created (the compactor fires on init).

    Opening a Python sqlite3 connection against a ChromaDB 1.5.x WAL-mode
    database leaves state that segfaults the next PersistentClient call. After
    the migration has run once successfully, a marker file is written so
    subsequent opens skip the sqlite connection entirely. Already-migrated
    palaces can touch the marker manually to opt into the fast path.
    """
    db_path = os.path.join(palace_path, "chroma.sqlite3")
    if not os.path.isfile(db_path):
        return
    marker = os.path.join(palace_path, _BLOB_FIX_MARKER)
    if os.path.isfile(marker):
        return
    try:
        with sqlite3.connect(db_path) as conn:
            try:
                rows = conn.execute(
                    "SELECT rowid, seq_id FROM embeddings WHERE typeof(seq_id) = 'blob'"
                ).fetchall()
            except sqlite3.OperationalError:
                return
            safe_rows = [(rowid, blob) for rowid, blob in rows if not blob.startswith(b"\x11\x11")]
            skipped = len(rows) - len(safe_rows)
            if skipped:
                logger.warning(
                    "Skipped %d sysdb-10-format BLOB seq_id(s) in embeddings (not converting)",
                    skipped,
                )
            if safe_rows:
                updates = [
                    (int.from_bytes(blob, byteorder="big"), rowid) for rowid, blob in safe_rows
                ]
                conn.executemany("UPDATE embeddings SET seq_id = ? WHERE rowid = ?", updates)
                logger.info("Fixed %d BLOB seq_ids in embeddings", len(updates))
                conn.commit()
    except Exception:
        logger.exception("Could not fix BLOB seq_ids in %s", db_path)
        return
    # Write marker whether or not rows needed migration — the palace is now
    # confirmed to be in the INTEGER-seq_id state and future opens can skip the
    # sqlite3.connect() entirely.
    try:
        Path(marker).touch()
    except OSError:
        logger.exception("Could not write migration marker %s", marker)


# ---------------------------------------------------------------------------
# Collection adapter
# ---------------------------------------------------------------------------


def _as_list(v: Any) -> list:
    """Coerce possibly-None scalar-or-list into a list (defensive for chroma nulls)."""
    if v is None:
        return []
    if isinstance(v, list):
        return v
    return [v]


# Cross-process write coherence. chromadb caches one System per palace path
# per process (SharedSystemClient), and that System snapshots segment state
# at construction. palace_write_lock serializes writes, but a serialized
# write through a System that predates another process's write operates on
# stale HNSW state and corrupts the segment on disk (2026-07-15 incident;
# reproduced in tmp/flush_race_repro.py — overlapping writer *lifetimes*
# corrupt even with every call locked, whole-process-serial writers do not).
#
# The stamp file records the palace's write generation. Each System object
# carries a `_mempalace_gen` tag: the generation it is known to reflect.
# Writers check tag == disk under the lock and rebuild through
# clear_system_cache() (the only call that truly discards the cached rust
# System — a new PersistentClient alone returns the same instance) when
# stale or unknown.
_GENERATION_FILE = ".write_generation"
_HANDLES: weakref.WeakSet = weakref.WeakSet()
_BACKENDS: weakref.WeakSet = weakref.WeakSet()


def _read_generation(palace_path: str) -> str:
    try:
        with open(os.path.join(palace_path, _GENERATION_FILE)) as f:
            return f.read()
    except OSError:
        return ""


def _bump_generation(palace_path: str) -> str:
    token = f"{os.getpid()}-{uuid.uuid4().hex}"
    with open(os.path.join(palace_path, _GENERATION_FILE), "w") as f:
        f.write(token)
    return token


class ChromaCollection(BaseCollection):
    """Thin adapter translating ChromaDB dict returns into typed results.

    Every mutation acquires the cross-process ``palace_write_lock`` when
    the collection knows its palace path — this is the single choke
    point that makes multi-session MemPalace safe. ChromaDB's
    ``PersistentClient`` corrupts HNSW permanently under concurrent
    multi-process writes (chroma-core/chroma#1584; 2026-07-13 incident),
    and every writer in the system — miners, MCP tools, closet rebuilds,
    stubs, repair — funnels through these four methods.
    """

    def __init__(self, collection, palace_path: Optional[str] = None):
        self._collection = collection
        self._palace_path = palace_path
        _HANDLES.add(self)

    def _write_lock(self):
        if self._palace_path:
            return palace_write_lock(self._palace_path)
        return contextlib.nullcontext()

    def _ensure_fresh(self):
        """Move the collection onto a System that reflects the last write.

        Called under the write lock. The drawers and closets of one process
        share its cached System: when that System is already tagged with the
        disk generation, only this handle is behind and it is rebound without
        reloading the index. Otherwise another process has written: the cache
        is cleared and every handle and backend in this process moves to the
        new System, because one that kept the old would keep a second copy of
        the index in memory. An untagged System (created by a raw
        ``PersistentClient`` path) is treated as stale — one redundant
        rebuild beats one corrupted segment.
        """
        path = self._palace_path
        if not path:
            return
        gen = _read_generation(path)
        if getattr(self._collection._client, "_mempalace_gen", None) == gen:
            return
        if path in SharedSystemClient._identifier_to_system:
            client = chromadb.PersistentClient(path=path)
            if getattr(client._server, "_mempalace_gen", None) == gen:
                self._rebind(client)
                return
            del client
        SharedSystemClient.clear_system_cache()
        client = chromadb.PersistentClient(path=path)
        client._server._mempalace_gen = gen
        self._rebind(client)
        for handle in list(_HANDLES):
            if handle is not self and handle._palace_path == path:
                try:
                    handle._rebind(client)
                except chromadb.errors.NotFoundError:
                    logger.debug("a handle's collection is gone from %s", path)
        for backend in list(_BACKENDS):
            if path in backend._clients:
                backend._clients[path] = client
        gc.collect()

    def _rebind(self, client):
        ef = getattr(self._collection, "_embedding_function", None)
        kwargs = {"embedding_function": ef} if ef is not None else {}
        self._collection = client.get_collection(self._collection.name, **kwargs)
        _pin_hnsw_threads(self._collection)

    def _mark_written(self):
        if self._palace_path:
            self._collection._client._mempalace_gen = _bump_generation(self._palace_path)

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def add(self, *, documents, ids, metadatas=None, embeddings=None):
        kwargs: dict[str, Any] = {"documents": documents, "ids": ids}
        if metadatas is not None:
            kwargs["metadatas"] = metadatas
        if embeddings is not None:
            kwargs["embeddings"] = embeddings
        with self._write_lock():
            self._ensure_fresh()
            self._collection.add(**kwargs)
            self._mark_written()

    def upsert(self, *, documents, ids, metadatas=None, embeddings=None):
        kwargs: dict[str, Any] = {"documents": documents, "ids": ids}
        if metadatas is not None:
            kwargs["metadatas"] = metadatas
        if embeddings is not None:
            kwargs["embeddings"] = embeddings
        with self._write_lock():
            self._ensure_fresh()
            self._collection.upsert(**kwargs)
            self._mark_written()

    def update(
        self,
        *,
        ids,
        documents=None,
        metadatas=None,
        embeddings=None,
    ):
        if documents is None and metadatas is None and embeddings is None:
            raise ValueError("update requires at least one of documents, metadatas, embeddings")
        kwargs: dict[str, Any] = {"ids": ids}
        if documents is not None:
            kwargs["documents"] = documents
        if metadatas is not None:
            kwargs["metadatas"] = metadatas
        if embeddings is not None:
            kwargs["embeddings"] = embeddings
        with self._write_lock():
            self._ensure_fresh()
            self._collection.update(**kwargs)
            self._mark_written()

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def query(
        self,
        *,
        query_texts=None,
        query_embeddings=None,
        n_results=10,
        where=None,
        where_document=None,
        include=None,
    ) -> QueryResult:
        _validate_where(where)
        _validate_where(where_document)

        if (query_texts is None) == (query_embeddings is None):
            raise ValueError("query requires exactly one of query_texts or query_embeddings")
        chosen = query_texts if query_texts is not None else query_embeddings
        if not chosen:
            raise ValueError("query input must be a non-empty list")

        spec = _IncludeSpec.resolve(include, default_distances=True)
        chroma_include: list[str] = []
        if spec.documents:
            chroma_include.append("documents")
        if spec.metadatas:
            chroma_include.append("metadatas")
        if spec.distances:
            chroma_include.append("distances")
        if spec.embeddings:
            chroma_include.append("embeddings")

        kwargs: dict[str, Any] = {
            "n_results": n_results,
            "include": chroma_include,
        }
        if query_texts is not None:
            kwargs["query_texts"] = query_texts
        if query_embeddings is not None:
            kwargs["query_embeddings"] = query_embeddings
        if where is not None:
            kwargs["where"] = where
        if where_document is not None:
            kwargs["where_document"] = where_document

        raw = self._collection.query(**kwargs)

        num_queries = (
            len(query_texts)
            if query_texts is not None
            else (len(query_embeddings) if query_embeddings is not None else 1)
        )

        ids = raw.get("ids") or []
        if not ids:
            return QueryResult.empty(
                num_queries=num_queries,
                embeddings_requested=spec.embeddings,
            )

        documents = raw.get("documents") or [[] for _ in ids]
        metadatas = raw.get("metadatas") or [[] for _ in ids]
        distances = raw.get("distances") or [[] for _ in ids]
        embeddings_raw = raw.get("embeddings") if spec.embeddings else None

        def _none_list_to_empty(outer):
            return [(inner or []) for inner in outer]

        return QueryResult(
            ids=_none_list_to_empty(ids),
            documents=_none_list_to_empty(documents),
            metadatas=_none_list_to_empty(metadatas),
            distances=_none_list_to_empty(distances),
            embeddings=(
                [list(inner) for inner in embeddings_raw]
                if spec.embeddings and embeddings_raw is not None
                else None
            ),
        )

    def get(
        self,
        *,
        ids=None,
        where=None,
        where_document=None,
        limit=None,
        offset=None,
        include=None,
    ) -> GetResult:
        _validate_where(where)
        _validate_where(where_document)

        spec = _IncludeSpec.resolve(include, default_distances=False)
        chroma_include: list[str] = []
        if spec.documents:
            chroma_include.append("documents")
        if spec.metadatas:
            chroma_include.append("metadatas")
        if spec.embeddings:
            chroma_include.append("embeddings")

        kwargs: dict[str, Any] = {"include": chroma_include}
        if ids is not None:
            kwargs["ids"] = ids
        if where is not None:
            kwargs["where"] = where
        if where_document is not None:
            kwargs["where_document"] = where_document
        if limit is not None:
            kwargs["limit"] = limit
        if offset is not None:
            kwargs["offset"] = offset

        raw = self._collection.get(**kwargs)
        out_ids = list(raw.get("ids") or [])
        out_docs = list(raw.get("documents") or []) if spec.documents else []
        out_metas = list(raw.get("metadatas") or []) if spec.metadatas else []
        out_embeds = raw.get("embeddings") if spec.embeddings else None

        # Pad doc/meta lists to match ids so downstream zipping is safe.
        if spec.documents and len(out_docs) < len(out_ids):
            out_docs = out_docs + [""] * (len(out_ids) - len(out_docs))
        if spec.metadatas and len(out_metas) < len(out_ids):
            out_metas = out_metas + [{}] * (len(out_ids) - len(out_metas))

        return GetResult(
            ids=out_ids,
            documents=out_docs,
            metadatas=out_metas,
            embeddings=[list(v) for v in out_embeds] if out_embeds is not None else None,
        )

    def delete(self, *, ids=None, where=None):
        _validate_where(where)
        kwargs: dict[str, Any] = {}
        if ids is not None:
            kwargs["ids"] = ids
        if where is not None:
            kwargs["where"] = where
        with self._write_lock():
            self._ensure_fresh()
            self._collection.delete(**kwargs)
            self._mark_written()

    def count(self):
        return self._collection.count()

    @property
    def metadata(self) -> dict:
        """Pass-through to the underlying ChromaDB collection's metadata.

        Used by the searcher to detect legacy palaces that were created
        without ``hnsw:space=cosine`` and therefore silently use L2
        distance, which breaks cosine-based similarity interpretation.
        Returns ``{}`` when metadata is absent so callers can do a plain
        ``.get("hnsw:space")`` without None-checks.
        """
        return self._collection.metadata or {}


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


class ChromaBackend(BaseBackend):
    """MemPalace's default ChromaDB backend.

    Maintains two caches:

    * ``self._clients`` — ``palace_path -> PersistentClient`` for callers
      using the ``PalaceRef`` / :meth:`get_collection` path.
    * An inode+mtime freshness check absorbed from ``mcp_server._get_client``
      (merged via #757) ensuring a palace rebuild on disk is detected on the
      next :meth:`get_collection` call.
    """

    name = "chroma"
    capabilities = frozenset(
        {
            "supports_embeddings_in",
            "supports_embeddings_passthrough",
            "supports_embeddings_out",
            "supports_metadata_filters",
            "supports_contains_fast",
            "local_mode",
        }
    )

    def __init__(self):
        # palace_path -> PersistentClient
        self._clients: dict[str, Any] = {}
        # palace_path -> (inode, mtime) of chroma.sqlite3 at cache time.
        self._freshness: dict[str, tuple[int, float]] = {}
        self._closed = False
        _BACKENDS.add(self)

    @staticmethod
    def _resolve_embedding_function():
        """Return the EF for the user's ``embedding_device`` setting.

        Both ``get_collection`` and ``get_or_create_collection`` must receive
        the EF explicitly — ChromaDB 1.x does not persist it with the
        collection, so a reader that omits the argument silently gets the
        library default and its queries won't match the writer's vectors.
        """
        try:
            from ..embedding import get_embedding_function

            return get_embedding_function()
        except Exception:
            logger.exception("Failed to build embedding function; using chromadb default")
            return None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _db_stat(palace_path: str) -> tuple[int, float]:
        """Return ``(inode, mtime)`` of ``chroma.sqlite3`` or ``(0, 0.0)`` if absent."""
        db_path = os.path.join(palace_path, "chroma.sqlite3")
        try:
            st = os.stat(db_path)
            return (st.st_ino, st.st_mtime)
        except OSError:
            return (0, 0.0)

    def _client(self, palace_path: str):
        """Return a cached ``PersistentClient``, rebuilding on inode/mtime change.

        Handles the palace-rebuild case (repair/nuke/purge) by invalidating the
        cache when ``chroma.sqlite3`` changes on disk. Mirrors the semantics of
        ``mcp_server._get_client`` (merged via #757):

        * DB file missing while we hold a cached client → drop the cache so we
          do not serve stale data after a rebuild that has not yet re-created
          the DB.
        * Transition 0 → nonzero stat (DB created after cache) counts as a
          change, so the cached client is replaced with one that sees the DB.
        * FAT/exFAT filesystems return inode 0; we never fire inode comparisons
          when either side is 0 (safe fallback) but still honor mtime.
        * Mtime change uses an epsilon (0.01 s) to tolerate FS timestamp
          granularity without thrashing.
        """
        if self._closed:
            from .base import BackendClosedError  # late import avoids cycles at module load

            raise BackendClosedError("ChromaBackend has been closed")

        cached = self._clients.get(palace_path)
        cached_inode, cached_mtime = self._freshness.get(palace_path, (0, 0.0))
        current_inode, current_mtime = self._db_stat(palace_path)

        db_path = os.path.join(palace_path, "chroma.sqlite3")
        # DB was present when cache was built but is now missing → invalidate.
        if cached is not None and not os.path.isfile(db_path):
            self._clients.pop(palace_path, None)
            self._freshness.pop(palace_path, None)
            cached = None
            cached_inode, cached_mtime = 0, 0.0

        inode_changed = current_inode != 0 and cached_inode != 0 and current_inode != cached_inode
        # Transition from no-stat (0.0) to a real stat counts as a change so we
        # pick up a DB that was created after the cache was built.
        mtime_appeared = cached_mtime == 0.0 and current_mtime != 0.0
        mtime_changed = (
            current_mtime != 0.0
            and cached_mtime != 0.0
            and abs(current_mtime - cached_mtime) > 0.01
        )

        if cached is None or inode_changed or mtime_changed or mtime_appeared:
            # The open-heal gate mutates the palace (BLOB fix, segment
            # renames) and the client constructor reads segment files —
            # hold the write lock so neither races a mid-flush writer in
            # another process (a torn segment read is the reader-side
            # SIGSEGV from the 2026-07-13 incident).
            with palace_write_lock(palace_path):
                _fix_blob_seq_ids(palace_path)
                # Cold-start protection: same once-per-palace-per-process
                # quarantine that ``make_client`` performs. Without this,
                # ``mempalace repair --mode legacy`` (and any other code path
                # going through ``get_collection``) opens chromadb against
                # any stale-corrupt segment and SIGSEGVs in the Rust HNSW
                # loader. ``_quarantined_paths`` keeps the cost at O(1) for
                # subsequent reopens within the same process.
                if palace_path not in ChromaBackend._quarantined_paths:
                    quarantine_stale_hnsw(palace_path)
                    ChromaBackend._quarantined_paths.add(palace_path)
                first = palace_path not in SharedSystemClient._identifier_to_system
                cached = chromadb.PersistentClient(path=palace_path)
                if first:
                    cached._server._mempalace_gen = _read_generation(palace_path)
            self._clients[palace_path] = cached
            # Re-stat after the client constructor runs: chromadb creates
            # chroma.sqlite3 lazily, so the stat captured before the call
            # may still be (0, 0.0) on first open.
            self._freshness[palace_path] = self._db_stat(palace_path)
        return cached

    # ------------------------------------------------------------------
    # Public static helpers (legacy; prefer :meth:`get_collection`)
    # ------------------------------------------------------------------

    # Per-process record of palaces that have already had quarantine_stale_hnsw
    # invoked at least once. The proactive drift check is a *cold-start*
    # protection — it catches HNSW segments that arrived stale relative to
    # ``chroma.sqlite3`` (e.g. cross-machine replication, partial restore,
    # crashed-mid-write). Once a long-running process has opened the palace
    # cleanly, re-firing on every reconnect is a *runtime thrash*: the
    # daemon's own writes bump sqlite mtime but HNSW flushes batch on
    # chromadb's internal cadence, so the mtime gap naturally exceeds the
    # threshold under steady write load even though nothing is corrupt.
    # Real runtime drift is still handled — palace-daemon's ``_auto_repair``
    # calls :func:`quarantine_stale_hnsw` directly on observed HNSW errors,
    # which bypasses this gate.
    #
    # Thread-safety: this set is mutated without a lock. Two concurrent
    # ``make_client()`` calls for the same palace can both pass the
    # membership check and both invoke ``quarantine_stale_hnsw``. That's
    # safe because the function is idempotent (mtime check + timestamped
    # rename of distinct directories), so the worst-case race produces
    # one redundant rename attempt that no-ops. Idempotency is the
    # safety property; locking would add cost without correctness gain.
    _quarantined_paths: set[str] = set()

    # Per-process record of palaces where we've already attempted a queue
    # auto-drain. Set BEFORE invoking the drain so reentrant
    # ChromaBackend calls (recover_unflushed_buffer opens its own
    # collection mid-flow) hit the marker and skip rather than recurse.
    # Idempotent at the operation level — the drain no-ops on a converged
    # palace — so a missed marker would only cost latency, never
    # correctness.
    _auto_drained_paths: set[str] = set()

    @staticmethod
    def make_client(palace_path: str):
        """Create a fresh ``PersistentClient`` (fixes BLOB seq_ids first).

        Deprecated-ish: exposed for legacy long-lived callers that manage their
        own client cache. New code should obtain a collection through
        :meth:`get_collection` which manages caching internally.

        Quarantines stale HNSW segments **once per palace per process**. See
        :attr:`_quarantined_paths` for the rationale (cold-start protection
        vs. runtime thrash on steady-write daemons).

        Also drains a queue-stranded HNSW segment once per palace per
        process when ``hnsw_capacity_status`` reports stranding-shaped
        divergence. See :func:`_maybe_auto_drain_unflushed_queue`.
        """
        with palace_write_lock(palace_path):
            _fix_blob_seq_ids(palace_path)
            if palace_path not in ChromaBackend._quarantined_paths:
                quarantine_stale_hnsw(palace_path)
                ChromaBackend._quarantined_paths.add(palace_path)
            client = chromadb.PersistentClient(path=palace_path)
            if palace_path not in ChromaBackend._auto_drained_paths:
                ChromaBackend._auto_drained_paths.add(palace_path)
                _maybe_auto_drain_unflushed_queue(palace_path)
        return client

    @staticmethod
    def backend_version() -> str:
        """Return the installed chromadb package version string."""
        return chromadb.__version__

    # ------------------------------------------------------------------
    # BaseBackend surface
    # ------------------------------------------------------------------

    def get_collection(
        self,
        *args,
        **kwargs,
    ) -> ChromaCollection:
        """Obtain a collection for a palace.

        Supports two calling conventions during the RFC 001 transition:

        * New (preferred): ``get_collection(palace=PalaceRef, collection_name=...,
          create=False, options=None)``.
        * Legacy: ``get_collection(palace_path, collection_name, create=False)``
          — still used by callers not yet migrated.
        """
        palace_ref, collection_name, create, options = _normalize_get_collection_args(args, kwargs)

        palace_path = palace_ref.local_path
        if palace_path is None:
            raise PalaceNotFoundError("ChromaBackend requires PalaceRef.local_path")

        if not create and not os.path.isdir(palace_path):
            raise PalaceNotFoundError(palace_path)

        if create:
            os.makedirs(palace_path, exist_ok=True)
            try:
                os.chmod(palace_path, 0o700)
            except (OSError, NotImplementedError):
                pass

        client = self._client(palace_path)
        hnsw_space = "cosine"
        if options and isinstance(options, dict):
            hnsw_space = options.get("hnsw_space", hnsw_space)

        ef = self._resolve_embedding_function()
        ef_kwargs = {"embedding_function": ef} if ef is not None else {}

        if create:
            with palace_write_lock(palace_path):
                collection = client.get_or_create_collection(
                    collection_name,
                    metadata={
                        "hnsw:space": hnsw_space,
                        "hnsw:num_threads": 1,
                        **_hnsw_metadata_for(collection_name),
                    },
                    **ef_kwargs,
                )
        else:
            collection = client.get_collection(collection_name, **ef_kwargs)
        _pin_hnsw_threads(collection)
        return ChromaCollection(collection, palace_path=palace_path)

    def close_palace(self, palace) -> None:
        """Drop cached handles for ``palace``. Accepts ``PalaceRef`` or legacy path str."""
        path = palace.local_path if isinstance(palace, PalaceRef) else palace
        if path is None:
            return
        self._clients.pop(path, None)
        self._freshness.pop(path, None)

    def close(self) -> None:
        self._clients.clear()
        self._freshness.clear()
        self._closed = True

    def health(self, palace: Optional[PalaceRef] = None) -> HealthStatus:
        if self._closed:
            return HealthStatus.unhealthy("backend closed")
        return HealthStatus.healthy()

    @classmethod
    def detect(cls, path: str) -> bool:
        return os.path.isfile(os.path.join(path, "chroma.sqlite3"))

    # ------------------------------------------------------------------
    # Legacy (pre-RFC 001) surface — retained while callers migrate.
    # ------------------------------------------------------------------

    def get_or_create_collection(self, palace_path: str, collection_name: str) -> ChromaCollection:
        """Legacy shim for ``get_collection(..., create=True)`` by path string."""
        return self.get_collection(palace_path, collection_name, create=True)

    def delete_collection(self, palace_path: str, collection_name: str) -> None:
        """Delete ``collection_name`` from the palace at ``palace_path``."""
        client = self._client(palace_path)
        with palace_write_lock(palace_path):
            client.delete_collection(collection_name)
            _bump_generation(palace_path)

    def create_collection(
        self,
        palace_path: str,
        collection_name: str,
        hnsw_space: str = "cosine",
        metadata_overrides: Optional[dict] = None,
    ) -> ChromaCollection:
        """Create (not get-or-create) ``collection_name`` with the given HNSW space.

        ``metadata_overrides`` lets a caller replace specific HNSW params
        (e.g. ``hnsw:sync_threshold``) for workloads where the default
        ``_HNSW_BLOAT_GUARD`` is wrong. Bulk-rebuilds in particular MUST
        override the 50_000 sync_threshold: the guard is sized for
        incremental writes and leaves the trailing buffer between the
        last flush and end-of-write unflushed on a one-shot rebuild,
        silently dropping up to ~50_000 records from the persistent
        index.
        """
        ef = self._resolve_embedding_function()
        ef_kwargs = {"embedding_function": ef} if ef is not None else {}
        metadata = {
            "hnsw:space": hnsw_space,
            "hnsw:num_threads": 1,
            **_hnsw_metadata_for(collection_name),
        }
        if metadata_overrides:
            metadata.update(metadata_overrides)
        client = self._client(palace_path)
        with palace_write_lock(palace_path):
            collection = client.create_collection(
                collection_name,
                metadata=metadata,
                **ef_kwargs,
            )
            _bump_generation(palace_path)
        return ChromaCollection(collection, palace_path=palace_path)


def _normalize_get_collection_args(args, kwargs):
    """Unify legacy positional ``(palace_path, collection_name, create)`` calls
    with the new kwargs-only ``(palace=PalaceRef, collection_name=..., create=...)``.

    Returns ``(PalaceRef, collection_name, create, options)``.
    """
    # New-style: palace= kwarg with a PalaceRef (spec path).
    if "palace" in kwargs:
        palace_ref = kwargs.pop("palace")
        if not isinstance(palace_ref, PalaceRef):
            raise TypeError("palace= must be a PalaceRef instance")
        collection_name = kwargs.pop("collection_name")
        create = kwargs.pop("create", False)
        options = kwargs.pop("options", None)
        if kwargs:
            raise TypeError(f"unexpected kwargs: {sorted(kwargs)}")
        if args:
            raise TypeError("positional args not allowed with palace= kwarg")
        return palace_ref, collection_name, create, options

    # Legacy: first positional is a path string.
    if args:
        palace_path = args[0]
        rest = list(args[1:])
        collection_name = kwargs.pop("collection_name", None) or (rest.pop(0) if rest else None)
        if collection_name is None:
            raise TypeError("collection_name is required")
        create = kwargs.pop("create", False)
        if rest:
            create = rest.pop(0)
        if rest:
            raise TypeError(f"unexpected positional args: {rest!r}")
        if kwargs:
            raise TypeError(f"unexpected kwargs: {sorted(kwargs)}")
        return (
            PalaceRef(id=palace_path, local_path=palace_path),
            collection_name,
            bool(create),
            None,
        )

    # Legacy kwargs-only (palace_path=..., collection_name=..., create=...)
    if "palace_path" in kwargs:
        palace_path = kwargs.pop("palace_path")
        collection_name = kwargs.pop("collection_name")
        create = kwargs.pop("create", False)
        if kwargs:
            raise TypeError(f"unexpected kwargs: {sorted(kwargs)}")
        return (
            PalaceRef(id=palace_path, local_path=palace_path),
            collection_name,
            bool(create),
            None,
        )

    raise TypeError("get_collection requires palace= or a positional palace_path")
