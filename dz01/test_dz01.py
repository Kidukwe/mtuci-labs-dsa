import importlib.util
import random
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "dz01_verification", HERE / "dz01-verification-starter.py"
)
verification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verification)


@pytest.fixture(scope="module")
def fixed_sort():
    return verification.load_quicksort(verification.FIXED_CODE_PATH)


def test_sorting_invariants_are_independent():
    check = verification.check_invariants
    assert check([3, 1, 3], [1, 3, 3]) == []
    assert check([3, 1, 3], [1, 3]) == ["Мультимножества элементов различаются"]
    assert check([3, 1, 3], [3, 1, 3]) == ["Результат не упорядочен"]
    assert len(check([3, 1, 3], [3, 1])) == 2


def test_original_loses_one_occurrence():
    quicksort = verification.load_quicksort()
    assert quicksort([-3, -3]) == [-3]


@pytest.mark.parametrize(
    "data",
    [
        [],
        [-1],
        [2, 1],
        [-3, -3],
        [2, -3, 0, 2, -3],
        [5] * 8192,
        list(range(8192)),
        list(range(8191, -1, -1)),
        list(range(2048)) + list(range(2047, -1, -1)),
    ],
)
def test_fixed_sorts_and_preserves_input(data, fixed_sort):
    original = data.copy()
    result = fixed_sort(data)
    assert result == sorted(original)
    assert data == original
    assert result is not data


def test_fixed_matches_reference_with_distinct_and_repeated_values(fixed_sort):
    rng = random.Random(39)
    for n in (1, 10, 100, 1000):
        distinct = rng.sample(range(-2 * n, 2 * n), n)
        repeated = [rng.randint(-n // 4, n // 4) for _ in range(n)]
        assert fixed_sort(distinct) == sorted(distinct)
        assert fixed_sort(repeated) == sorted(repeated)


def test_fixed_falls_back_to_heap_sort_on_unbalanced_partitions(
    fixed_sort, monkeypatch
):
    namespace = fixed_sort.__globals__
    heap_sort = namespace["_heap_sort_range"]
    calls = []

    def spy(a, lo, hi):
        calls.append((lo, hi))
        heap_sort(a, lo, hi)

    monkeypatch.setitem(namespace, "_median_of_three", max)
    monkeypatch.setitem(namespace, "_heap_sort_range", spy)
    data = list(range(1024))
    assert fixed_sort(data) == data
    assert calls


def test_benchmark_uses_same_distinct_keys_in_all_orders():
    inputs = verification.make_benchmark_inputs(random.Random(39))
    for n in verification.SIZES:
        data = inputs["random", n]
        assert len(set(data)) == n
        assert inputs["sorted", n] == sorted(data)
        assert inputs["reversed", n] == sorted(data, reverse=True)


def test_bench_excludes_the_warmup():
    calls = []

    def spy(data):
        calls.append(data)
        return data

    data = [1]
    samples = verification.bench(spy, data)
    assert len(samples) == verification.REPEATS
    assert len(calls) == verification.REPEATS + 1
    assert all(call is data for call in calls)
