"""Точный поиск по косинусу и LSH с одной таблицей бакетов."""

from __future__ import annotations

import heapq
import random

import numpy as np

from dz03.chained_hash_table import ChainedHashTable


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    if not len(vectors):
        return vectors.copy()
    if not vectors.shape[1] or not np.isfinite(vectors).all():
        raise ValueError("Векторы должны быть непустыми и конечными")
    # Масштабирование до вычисления нормы защищает от переполнения и потери масштаба.
    scales = np.max(np.abs(vectors), axis=1)
    if np.any(scales == 0):
        raise ValueError("Косинусная близость не определена для нулевого вектора")
    scaled = vectors / scales[:, None]
    return scaled / np.linalg.norm(scaled, axis=1)[:, None]


class CosineSearch:
    """Нормализация базы один раз, полный просмотр при каждом точном запросе."""

    def __init__(self, base: np.ndarray | list[list[float]]) -> None:
        vectors = np.asarray(base, dtype=float)
        if vectors.shape == (0,):
            vectors = vectors.reshape(0, 0)
        if vectors.ndim != 2:
            raise ValueError("База должна быть матрицей векторов")
        self.vectors = _normalize_rows(vectors)

    def unit_query(self, query: np.ndarray | list[float]) -> np.ndarray:
        vector = np.asarray(query, dtype=float)
        if vector.ndim != 1 or len(vector) != self.vectors.shape[1]:
            raise ValueError("Размерность запроса должна совпадать с базой")
        return _normalize_rows(vector[None, :])[0]

    def search(self, query: np.ndarray | list[float], k: int) -> list[int]:
        if k <= 0 or not len(self.vectors):
            return []
        return self.rank(self.unit_query(query), k)

    def rank(
        self, unit_query: np.ndarray, k: int, candidates: list[int] | None = None
    ) -> list[int]:
        """Ранжировать нормированный запрос по всем векторам или по бакету."""
        if k <= 0 or (candidates is not None and not candidates):
            return []
        vectors = self.vectors if candidates is None else self.vectors[candidates]
        scores = np.einsum("ij,j->i", vectors, unit_query).tolist()
        indices = range(len(vectors)) if candidates is None else candidates
        best: list[tuple[float, int]] = []
        for index, score in zip(indices, scores):
            # В корне кучи худший ответ. При равном косинусе меньший индекс лучше.
            entry = (score, -index)
            if len(best) < k:
                heapq.heappush(best, entry)
            elif entry > best[0]:
                heapq.heapreplace(best, entry)
        best.sort(reverse=True)
        return [-negative_index for _, negative_index in best]


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> np.ndarray:
    if m < 1 or dim < 1:
        raise ValueError(
            "Число гиперплоскостей и размерность должны быть положительными"
        )
    return np.array([[rng.gauss(0, 1) for _ in range(dim)] for _ in range(m)])


def lsh_signature(vector: np.ndarray, planes: np.ndarray) -> int:
    """Бит i равен 1, если проекция на нормаль i неотрицательна."""
    signature = 0
    for bit, projection in enumerate(np.einsum("ij,j->i", planes, vector)):
        if projection >= 0:
            signature |= 1 << bit
    return signature


class BucketHashTable:
    """Хранит списки индексов вакансий по целочисленной подписи."""

    def __init__(self) -> None:
        self._table = ChainedHashTable[int, list[int]](int)

    def add(self, signature: int, index: int) -> None:
        self._table.setdefault(signature, []).append(index)

    def get(self, signature: int) -> list[int]:
        return self._table.get(signature, [])


class LSHSearch:
    """Поиск в одном бакете, затем тот же косинусный отбор кандидатов."""

    def __init__(self, exact: CosineSearch, planes: np.ndarray) -> None:
        if planes.ndim != 2 or not all(planes.shape) or not np.isfinite(planes).all():
            raise ValueError("Гиперплоскости должны быть непустой конечной матрицей")
        if len(exact.vectors) and planes.shape[1] != exact.vectors.shape[1]:
            raise ValueError("Размерность гиперплоскостей должна совпадать с базой")
        self.exact = exact
        self.planes = planes.copy()
        self.table = BucketHashTable()
        for index, vector in enumerate(exact.vectors):
            self.table.add(lsh_signature(vector, self.planes), index)

    def candidates(self, unit_query: np.ndarray) -> list[int]:
        return self.table.get(lsh_signature(unit_query, self.planes))

    def search(self, query: np.ndarray | list[float], k: int) -> list[int]:
        if k <= 0 or not len(self.exact.vectors):
            return []
        unit_query = self.exact.unit_query(query)
        return self.exact.rank(unit_query, k, self.candidates(unit_query))


def recall_at_k(exact_ids: list[int], approx_ids: list[int]) -> float:
    expected = set(exact_ids)
    if not expected:
        return float(not approx_ids)
    return len(expected.intersection(approx_ids)) / len(expected)
