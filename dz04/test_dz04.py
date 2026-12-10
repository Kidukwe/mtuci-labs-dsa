import math
import random

import numpy as np
import pytest

from dz04.experiment import REPEATS, K, benchmark, calculate_relevance
from dz04.semantic_matching import (
    BucketHashTable,
    CosineSearch,
    LSHSearch,
    lsh_signature,
    random_hyperplanes,
    recall_at_k,
)


def reference_cosine(query, vector):
    dot = math.fsum(x * y for x, y in zip(query, vector))
    return dot / math.hypot(*query) / math.hypot(*vector)


def reference_bits(vector, planes):
    return tuple(
        math.fsum(x * y for x, y in zip(vector, plane)) >= 0 for plane in planes
    )


def test_cosine_ranking_edge_cases():
    assert CosineSearch([]).search([1, 0], 10) == []
    assert CosineSearch([[1, 0]]).search([7, 0], 2) == [0]
    search = CosineSearch([[0, -1], [1, 0], [3, 0], [-4, 0]])
    assert search.search([1, 0], 0) == []
    assert search.search([1, 0], 1) == [1]
    assert search.search([1, 0], 100) == [1, 2, 0, 3]
    assert search.rank(search.unit_query([1, 0]), 1, [2, 1]) == [1]
    assert search.search([1e-300, 0], 100) == [1, 2, 0, 3]
    assert CosineSearch([[1e300, 1e300], [-1, -1]]).search([1, 1], 2) == [0, 1]


@pytest.mark.parametrize("bad", ([0, 0], [1], [np.nan, 1], [1, np.inf]))
def test_rejects_invalid_query(bad):
    with pytest.raises(ValueError):
        CosineSearch([[1, 0]]).search(bad, 1)


def test_signatures_and_filters():
    planes = np.array([[1, 0], [0, 1], [1, -1]])
    vector = np.array([3, -1])
    assert lsh_signature(vector, planes) == 0b101
    assert lsh_signature(7 * vector, planes) == 0b101
    assert lsh_signature(np.array([1, 1]), planes) == 0b111

    exact = CosineSearch([[7, 4], [1, 0], [9, -1], [0, 2]])
    lsh = LSHSearch(exact, planes)
    assert lsh.search(vector, 3) == [2]
    assert lsh.search([-1, -1], 10) == []
    assert LSHSearch(CosineSearch([]), planes).search(vector, 1) == []


def test_buckets_match_dict_and_keep_insertion_order():
    rng = random.Random(39)
    actual = BucketHashTable()
    expected = {}
    for index in range(500):
        # Подписи с общими младшими битами сталкиваются в одних цепочках.
        signature = 256 * rng.randrange(100)
        expected.setdefault(signature, []).append(index)
        actual.add(signature, index)
    for signature in range(0, 256 * 120, 256):
        assert actual.get(signature) == expected.get(signature, [])
    assert actual.get(1) == []


def test_exact_and_lsh_match_independent_references():
    rng = random.Random(39)
    for _ in range(250):
        dim = rng.randint(2, 12)
        base = [
            [rng.gauss(0, 1) for _ in range(dim)] for _ in range(rng.randint(1, 50))
        ]
        query = [rng.gauss(0, 1) for _ in range(dim)]
        k = rng.randint(1, len(base) + 2)
        planes = random_hyperplanes(rng.randint(1, 8), dim, rng)

        exact = CosineSearch(base)
        lsh = LSHSearch(exact, planes)
        ranked = sorted(
            range(len(base)), key=lambda i: (-reference_cosine(query, base[i]), i)
        )
        query_bits = reference_bits(query, planes)
        candidates = [
            i for i in range(len(base)) if reference_bits(base[i], planes) == query_bits
        ]
        assert lsh.candidates(exact.unit_query(query)) == candidates
        assert exact.search(query, k) == ranked[:k]
        assert lsh.search(query, k) == [i for i in ranked if i in candidates][:k]


@pytest.mark.parametrize(
    ("exact", "approx", "score"),
    [
        ([1, 2, 3, 4], [4, 3, 2, 1], 1.0),
        ([1, 2, 3, 4], [8, 9], 0.0),
        ([1, 2, 3, 4], [1, 2, 2], 0.5),
        ([1, 2], [], 0.0),
        ([], [], 1.0),
    ],
)
def test_recall_uses_number_of_exact_neighbors(exact, approx, score):
    assert recall_at_k(exact, approx) == score


def test_cluster_precision_uses_vacancy_ids():
    actual = calculate_relevance(
        [[1, 0], [2, 1]],
        ["r2", "r1"],
        ["v0", "v1", "v2"],
        {"r1": ["v0", "v2"], "r2": ["v0", "v1"]},
    )
    assert actual == {
        "cluster_hits": 3,
        "retrieved": 4,
        "precision": 0.75,
        "queries_with_all_relevant": 1,
    }


def test_benchmark_reuses_same_queries_and_excludes_warmup():
    queries = np.array([[1, 0], [0, 1]])
    calls = []

    def search(query, k):
        calls.append((tuple(query), k))
        return []

    assert len(benchmark(search, queries)) == REPEATS
    assert calls == [((1, 0), K), ((0, 1), K)] * (1 + REPEATS)
