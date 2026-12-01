"""Pure sampling-plan logic.

A *round* fixes three numbers: total samples, seed and global batch size.  The
seed produces one permutation of ``0 .. total-1``.  That permutation is cut
into consecutive batches of ``global_batch`` slots (the last batch is padded).
A batch is then cut into ``process_count`` consecutive, equally sized shards --
one per rank.  Changing the process count only re-cuts the *same* slot
sequence, it never regenerates the permutation.
"""

from __future__ import annotations

import hashlib
import sys
from array import array

Sample = int | None


def round_seed(run_seed: int, round_no: int) -> int | str:
    """Seed used for round ``round_no``.

    Round 0 uses the user supplied seed verbatim; later rounds derive a stable
    seed from it so the whole multi-round schedule is reproducible.
    """
    if round_no == 0:
        return run_seed
    return f"{run_seed}#round-{round_no}"


def generate_order(total_samples: int, seed: int | str) -> list[int]:
    """Return a permutation of ``range(total_samples)`` driven by ``seed``."""
    order = list(range(total_samples))
    # ``random.Random(int|str)`` is deterministic for a given Python version.
    # The resulting order is persisted, so a restart never re-generates it.
    import random

    random.Random(seed).shuffle(order)
    return order


def steps_for(total_samples: int, global_batch: int) -> int:
    """Number of whole steps needed for one round (ceil division)."""
    return max(1, -(-total_samples // global_batch))


def padding_for_step(total_samples: int, global_batch: int, step: int) -> int:
    """How many slots of ``step`` are padding (non-training) entries."""
    return max(0, (step + 1) * global_batch - total_samples)


def total_padding(total_samples: int, global_batch: int) -> int:
    return steps_for(total_samples, global_batch) * global_batch - total_samples


def encode_order(order: list[int]) -> bytes:
    """Compact, endian-normalised encoding used for persistence."""
    arr = array("q", order)
    if sys.byteorder == "big":
        arr.byteswap()
    return arr.tobytes()


def decode_order(blob: bytes) -> list[int]:
    arr = array("q")
    arr.frombytes(blob)
    if sys.byteorder == "big":
        arr.byteswap()
    return arr.tolist()


def order_digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def batch_slots(order: list[int], global_batch: int, step: int) -> list[Sample]:
    """The ``global_batch`` slots of ``step``; ``None`` marks tail padding."""
    start = step * global_batch
    chunk: list[Sample] = list(order[start : start + global_batch])
    chunk.extend([None] * (global_batch - len(chunk)))
    return chunk


def shard_slots(slots: list[Sample], process_count: int) -> list[list[Sample]]:
    """Cut a full batch into ``process_count`` consecutive equal shards.

    The caller must guarantee ``process_count`` divides ``len(slots)``.
    """
    if process_count <= 0 or len(slots) % process_count:
        raise ValueError("process_count must divide the batch size")
    width = len(slots) // process_count
    return [slots[i * width : (i + 1) * width] for i in range(process_count)]


def rank_samples(
    order: list[int],
    global_batch: int,
    process_count: int,
    step: int,
    rank: int,
) -> list[Sample]:
    """Expected sample ids (``None`` for padding) for one rank in one step."""
    return shard_slots(batch_slots(order, global_batch, step), process_count)[rank]


def build_plan(
    order: list[int],
    global_batch: int,
    process_count: int,
    start_step: int,
    num_steps: int,
    confirmed_steps: int,
) -> list[dict]:
    """Per-rank assignment for ``num_steps`` consecutive steps."""
    total = len(order)
    steps = steps_for(total, global_batch)
    last = min(start_step + num_steps, steps)
    plan: list[dict] = []
    for step in range(start_step, last):
        slots = batch_slots(order, global_batch, step)
        shards = shard_slots(slots, process_count)
        width = len(shards[0]) if shards else 0
        plan.append(
            {
                "step": step,
                "global_slot_start": step * global_batch,
                "confirmed": step < confirmed_steps,
                "padding_slots": sum(1 for value in slots if value is None),
                "ranks": [
                    {
                        "rank": rank,
                        "slot_start": step * global_batch + rank * width,
                        "samples": shard,
                        "padding_slots": sum(1 for value in shard if value is None),
                    }
                    for rank, shard in enumerate(shards)
                ],
            }
        )
    return plan


def valid_process_counts(global_batch: int) -> list[int]:
    """All process counts that evenly divide the global batch size."""
    if global_batch < 1:
        return []
    counts: list[int] = []
    i = 1
    while i * i <= global_batch:
        if global_batch % i == 0:
            counts.append(i)
            if i != global_batch // i:
                counts.append(global_batch // i)
        i += 1
    return sorted(counts)
