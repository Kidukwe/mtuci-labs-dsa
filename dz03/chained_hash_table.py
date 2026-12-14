"""Хеш-таблица с отдельными цепочками и удвоением ёмкости."""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar, overload

K = TypeVar("K")
V = TypeVar("V")
D = TypeVar("D")


class ChainedHashTable(Generic[K, V]):
    def __init__(self, hash_key: Callable[[K], int], capacity: int = 8) -> None:
        if capacity < 1:
            raise ValueError("Ёмкость должна быть положительной")
        self._hash_key = hash_key
        self._buckets: list[list[tuple[K, V]]] = [[] for _ in range(capacity)]
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return len(self._buckets)

    @property
    def load_factor(self) -> float:
        return self._size / self.capacity

    def _index(self, key: K) -> int:
        return self._hash_key(key) % len(self._buckets)

    def _locate(self, key: K) -> tuple[list[tuple[K, V]], int | None]:
        bucket = self._buckets[self._index(key)]
        for index, (stored_key, _) in enumerate(bucket):
            if stored_key == key:
                return bucket, index
        return bucket, None

    def _append(self, bucket: list[tuple[K, V]], key: K, value: V) -> None:
        bucket.append((key, value))
        self._size += 1
        if self._size * 4 > len(self._buckets) * 3:
            self._grow()

    def _grow(self) -> None:
        old_buckets = self._buckets
        self._buckets = [[] for _ in range(2 * len(old_buckets))]
        for bucket in old_buckets:
            for key, value in bucket:
                self._buckets[self._index(key)].append((key, value))

    @overload
    def get(self, key: K) -> V | None: ...

    @overload
    def get(self, key: K, default: D) -> V | D: ...

    def get(self, key: K, default: D | None = None) -> V | D | None:
        bucket, index = self._locate(key)
        if index is None:
            return default
        return bucket[index][1]

    def put(self, key: K, value: V) -> None:
        bucket, index = self._locate(key)
        if index is None:
            self._append(bucket, key, value)
        else:
            bucket[index] = (key, value)

    def delete(self, key: K) -> None:
        bucket, index = self._locate(key)
        if index is None:
            raise KeyError(key)
        del bucket[index]
        self._size -= 1

    def setdefault(self, key: K, default: V) -> V:
        bucket, index = self._locate(key)
        if index is not None:
            return bucket[index][1]
        self._append(bucket, key, default)
        return default

    def items(self) -> list[tuple[K, V]]:
        return [entry for bucket in self._buckets for entry in bucket]

    def chain_lengths(self) -> list[int]:
        return [len(bucket) for bucket in self._buckets]
