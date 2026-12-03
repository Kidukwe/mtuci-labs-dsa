import importlib.util
import random
from itertools import combinations_with_replacement
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "lab06_search", Path(__file__).with_name("lab06-search-starter.py")
)
search = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(search)


@pytest.mark.parametrize(
    ("name", "a", "key", "expected"),
    [
        ("linear", [], 4, (-1, 0)),
        ("binary", [], 4, (-1, 0)),
        ("interpolation", [], 4, (-1, 0)),
        ("linear", [1, 3, 3, 5], 3, (1, 2)),
        ("linear", [1, 3, 5], 0, (-1, 3)),
        ("binary", [1, 3, 5], 3, (1, 1)),
        ("binary", [1, 3, 5], 1, (0, 3)),
        ("binary", [1, 3, 5], 5, (2, 3)),
        ("binary", [1, 3, 5], 4, (-1, 4)),
        ("interpolation", [5, 5, 5], 5, (0, 2)),
        ("interpolation", [1, 3, 5], 0, (-1, 1)),
        ("interpolation", [1, 3, 5], 6, (-1, 2)),
        ("interpolation", [1, 3, 5], 3, (1, 3)),
        ("interpolation", [1, 3, 5], 4, (-1, 5)),
        ("interpolation", [1, 2, 100], 2, (1, 7)),
        ("interpolation", [1, 99, 100, 101], 50, (-1, 6)),
    ],
)
def test_exact_comparison_counts(name, a, key, expected):
    fn = dict(search.ALGORITHMS)[name]
    assert fn(a, key) == expected


def test_all_short_sorted_arrays_with_duplicates_and_negative_values():
    for length in range(7):
        for values in combinations_with_replacement(range(-2, 3), length):
            a = list(values)
            for key in range(-3, 4):
                search.check_case(a, key)
            assert a == list(values)


def test_interpolation_can_take_a_linear_number_of_steps():
    n = 100
    a = list(range(n - 1)) + [n**2]
    assert search.interpolation_search(a, n - 2) == (n - 2, 4 * (n - 2) + 3)


@pytest.mark.parametrize("distribution", search.DISTRIBUTIONS)
def test_data_and_queries_are_reproducible(distribution):
    def generate():
        rng = random.Random(39)
        a = search.make_dataset(1000, distribution, rng)
        return (
            a,
            search.pick_keys(a, rng, 200, True),
            search.pick_keys(a, rng, 200, False),
        )

    a, hits, misses = generate()
    assert (a, hits, misses) == generate()
    assert len(a) == 1000 and a == sorted(a)
    assert len(hits) == len(misses) == 200
    assert all(key in a for key in hits)
    assert all(key not in a for key in misses)
    assert sum(a[0] < key < a[-1] for key in misses) == 150
    assert misses.count(a[0] - 1) == misses.count(a[-1] + 1) == 25


@pytest.mark.parametrize("a", ([], [5], [5, 5], [5, 6, 7]))
def test_miss_generation_when_there_are_no_internal_gaps(a):
    keys = search.pick_keys(a, random.Random(39), 8, False)
    assert len(keys) == 8
    assert all(key not in a for key in keys)


def test_bench_excludes_warmup_and_reuses_queries():
    calls = []

    def spy(a, key):
        calls.append((a, key))
        return -1, 1

    a, keys = [0], [1, 2]
    samples = search.bench(spy, a, keys)
    assert len(samples) == search.REPEATS
    assert calls == [(a, 1), (a, 2)] * (1 + search.REPEATS)
