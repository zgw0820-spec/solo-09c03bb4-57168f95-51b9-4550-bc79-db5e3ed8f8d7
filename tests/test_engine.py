"""Unit tests for the pure sampling engine."""

import pytest

from app import engine


def test_order_is_permutation_and_deterministic():
    a = engine.generate_order(1000, 42)
    b = engine.generate_order(1000, 42)
    c = engine.generate_order(1000, 43)
    assert sorted(a) == list(range(1000))
    assert a == b
    assert a != c


def test_each_id_appears_exactly_once_across_round():
    order = engine.generate_order(53, 7)
    slots = []
    for step in range(engine.steps_for(53, 8)):
        slots.extend(engine.batch_slots(order, 8, step))
    real = [s for s in slots if s is not None]
    assert sorted(real) == list(range(53))
    assert len(slots) == 56  # 7 steps * 8
    assert slots.count(None) == engine.total_padding(53, 8) == 3


def test_padding_only_in_last_batch():
    order = engine.generate_order(53, 7)
    assert engine.padding_for_step(53, 8, 5) == 0
    assert engine.padding_for_step(53, 8, 6) == 3


def test_shards_are_consecutive_and_cover_batch():
    order = engine.generate_order(64, 1)
    slots = engine.batch_slots(order, 16, 2)
    shards = engine.shard_slots(slots, 4)
    assert [len(s) for s in shards] == [4, 4, 4, 4]
    assert [v for s in shards for v in s] == slots


def test_process_count_must_divide_batch():
    slots = list(range(8))
    with pytest.raises(ValueError):
        engine.shard_slots(slots, 3)


def test_switching_process_count_preserves_slot_sequence():
    order = engine.generate_order(37, 5)
    a = []
    for step in range(engine.steps_for(37, 12)):
        for rank in range(3):
            a.extend(engine.rank_samples(order, 12, 3, step, rank))
    b = []
    for step in range(engine.steps_for(37, 12)):
        for rank in range(6):
            b.extend(engine.rank_samples(order, 12, 6, step, rank))
    assert a == b  # same slots, only regrouped


def test_valid_process_counts():
    assert engine.valid_process_counts(12) == [1, 2, 3, 4, 6, 12]
    assert engine.valid_process_counts(7) == [1, 7]


def test_order_roundtrip_encoding():
    order = engine.generate_order(500, "seed-text")
    blob = engine.encode_order(order)
    assert engine.decode_order(blob) == order
    assert len(engine.order_digest(blob)) == 64
