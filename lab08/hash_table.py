"""Хеш-таблица с отдельными цепочками для строковых ключей."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from dz03.chained_hash_table import ChainedHashTable

V = TypeVar("V")

POLYNOMIAL_BASE = 31
HASH_MODULUS = 2**61 - 1


def poly_hash(key: str, mod: int = HASH_MODULUS) -> int:
    """Вычислить по схеме Горнера полиномиальный хеш строки по модулю mod."""
    value = 0
    for symbol in key:
        value = (value * POLYNOMIAL_BASE + ord(symbol)) % mod
    return value


def bad_hash(key: str, mod: int = HASH_MODULUS) -> int:
    """Хеш-контрпример, использующий только первый символ."""
    return (ord(key[0]) if key else 0) % mod


class HashTable(ChainedHashTable[str, V]):
    """Задать строковый полиномиальный хеш для общей таблицы с цепочками."""

    def __init__(self, capacity: int = 8, hash_fn: Callable[[str], int] = poly_hash) -> None:
        super().__init__(hash_key=hash_fn, capacity=capacity)


def check_invariants(table: HashTable[V]) -> None:
    """Проверить размещение, уникальность ключей и счётчик размера."""
    seen: set[str] = set()
    for index, bucket in enumerate(table._buckets):
        for key, _ in bucket:
            assert table._index(key) == index, f"Ключ {key!r} лежит не в своём бакете"
            assert key not in seen, f"Ключ {key!r} встречается дважды"
            seen.add(key)
    assert sum(table.chain_lengths()) == len(table)
    assert table.load_factor <= 0.75
