import random

import pytest

from lab08.experiment import (
    DICT_OPERATIONS,
    HISTOGRAM_KEYS,
    chain_length_experiment,
    load_pair_keys,
    random_keys,
    verify_table,
)
from lab08.hash_table import (
    POLYNOMIAL_BASE,
    HashTable,
    bad_hash,
    check_invariants,
    poly_hash,
)


@pytest.mark.parametrize("key", ["", "abc", "\x00A", "строка", "😀🦉"])
def test_poly_hash_matches_definition(key):
    mod = 997
    expected = sum(
        ord(char) * POLYNOMIAL_BASE ** (len(key) - index - 1)
        for index, char in enumerate(key)
    ) % mod
    assert poly_hash(key, mod) == expected


def test_empty_table_and_stored_none():
    table = HashTable()
    absent = object()
    assert len(table) == 0
    assert table.load_factor == 0
    assert table.get("ключ") is None
    assert table.get("ключ", absent) is absent
    with pytest.raises(KeyError, match="ключ"):
        table.delete("ключ")
    table.put("", None)
    assert table.get("", absent) is None
    table.delete("")
    assert table.get("", absent) is absent
    check_invariants(table)


def test_rehash_only_after_three_quarters_and_preserves_every_mapping():
    table = HashTable(capacity=8)
    expected = {chr(97 + index): index for index in range(6)}
    for key, value in expected.items():
        table.put(key, value)
    table.put("a", None)
    expected["a"] = None
    assert table.capacity == 8
    assert table.load_factor == 0.75
    table.put("g", 7)
    expected["g"] = 7
    assert len(table) == 7
    assert table.capacity == 16
    assert table.load_factor == 7 / 16
    assert dict(table.items()) == expected
    check_invariants(table)


def test_collisions_support_update_delete_and_missing_key():
    table = HashTable(hash_fn=bad_hash)
    keys = ("a1", "a2", "a3", "a4")
    assert len({bad_hash(key) for key in keys}) == 1
    for index, key in enumerate(keys):
        table.put(key, index)
    table.put("a2", 99)
    assert table.get("a2") == 99
    assert table.chain_lengths().count(4) == 1
    table.delete("a3")
    table.delete("a1")
    table.delete("a4")
    assert dict(table.items()) == {"a2": 99}
    with pytest.raises(KeyError):
        table.delete("a3")
    check_invariants(table)


def test_capacity_one_and_many_rehashes_with_colliding_keys():
    table = HashTable(capacity=1, hash_fn=lambda _: -1)
    expected = {str(value): value for value in range(51)}
    for key, value in expected.items():
        table.put(key, value)
        check_invariants(table)
    assert table.capacity == 128
    assert max(table.chain_lengths()) == 51
    assert dict(table.items()) == expected
    for key in expected:
        table.delete(key)
    assert len(table) == 0
    assert table.capacity == 128
    check_invariants(table)
    with pytest.raises(ValueError):
        HashTable(capacity=0)


def test_reference_sequence_uses_all_operations_and_seed_39():
    result = verify_table(random.Random(39))
    assert result["operation_count"] == DICT_OPERATIONS
    assert set(result["operations"]) == {
        "insert", "update", "get_hit", "get_miss", "delete_hit", "delete_miss",
    }
    assert sum(result["operations"].values()) == DICT_OPERATIONS
    assert result["rehashes"]


def test_histograms_count_all_buckets_and_keys():
    result = chain_length_experiment(random_keys(random.Random(39), HISTOGRAM_KEYS))
    for statistics in result["hashes"].values():
        histogram = statistics["histogram"]
        assert sum(histogram.values()) == result["capacity"]
        assert sum(length * count for length, count in histogram.items()) == result["n"]
    assert result["hashes"]["bad_hash"]["occupied_buckets"] <= 26


def test_key_generator_is_unique_and_keeps_stable_order():
    keys = random_keys(random.Random(39), 100)
    assert len(set(keys)) == 100
    assert keys == random_keys(random.Random(39), 100)
    assert random_keys(random.Random(39), 1, length=0) == [""]
    with pytest.raises(ValueError):
        random_keys(random.Random(39), 2, length=0)


def test_pairs_first_unique_keys_and_manifest(tmp_path):
    keys = [f"user_{index:04d}" for index in range(HISTOGRAM_KEYS + 1)]
    (tmp_path / "manifest.json").write_text(
        '{"variant": 9, "seed": 39, "sets": ["pairs"]}', encoding="utf-8",
    )
    (tmp_path / "pairs_keys.txt").write_text(
        "".join(f"{key}\n{key}\n" for key in keys), encoding="utf-8",
    )
    assert load_pair_keys(tmp_path, 9) == keys[:-1]
    with pytest.raises(ValueError, match="варианту 8"):
        load_pair_keys(tmp_path, 8)
    stats = chain_length_experiment(keys[:-1])["hashes"]["bad_hash"]
    assert stats["occupied_buckets"] == 1
    assert stats["max_chain"] == HISTOGRAM_KEYS
