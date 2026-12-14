"""Проверки перекрытий, коллизий, счётчиков и таблиц Бойера–Мура."""

from __future__ import annotations

from itertools import product

import pytest

from lab07.substring_search import (
    bad_char_table,
    boyer_moore_search,
    good_suffix_shifts,
    kmp_search,
    naive_search,
    prefix_function,
    rabin_karp_search,
)

SEARCHES = (naive_search, kmp_search, rabin_karp_search, boyer_moore_search)


def test_prefix_function() -> None:
    assert prefix_function("") == []
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]
    assert prefix_function("😀я😀я😀") == [0, 0, 1, 2, 3]


def test_boyer_moore_shifts() -> None:
    assert bad_char_table("я😀я") == {"я": 2, "😀": 1}
    assert good_suffix_shifts("ababa")[0] == 2
    assert good_suffix_shifts("ABBB")[1] == 4
    assert boyer_moore_search("XBBBABBB", "ABBB") == ([4], 8)


def test_rabin_karp_checks_hash_collisions() -> None:
    assert rabin_karp_search("baaba", "ab", base=1) == ([2], 4)
    assert rabin_karp_search("cccaa", "aa", mod=1) == ([3], 5)


@pytest.mark.parametrize("search", SEARCHES)
def test_no_comparisons_for_empty_or_oversized_patterns(search) -> None:
    assert search("abc", "") == ([], 0)
    assert search("", "a") == ([], 0)
    assert search("ab", "abc") == ([], 0)


def test_exact_character_counts() -> None:
    assert naive_search("aaaa", "aa") == ([0, 1, 2], 6)
    assert kmp_search("aaaa", "aa") == ([0, 1, 2], 4)
    assert kmp_search("aabaa", "aaa") == ([], 7)
    assert rabin_karp_search("aaaa", "aa") == ([0, 1, 2], 6)
    assert boyer_moore_search("aaaa", "aa") == ([0, 1, 2], 6)


@pytest.mark.parametrize("search", SEARCHES)
def test_all_short_binary_inputs_against_startswith(search) -> None:
    texts = [
        "".join(chars) for length in range(8) for chars in product("a😀", repeat=length)
    ]
    patterns = [
        "".join(chars) for length in range(5) for chars in product("a😀", repeat=length)
    ]
    for text in texts:
        for pattern in patterns:
            expected = [
                i for i in range(len(text)) if pattern and text.startswith(pattern, i)
            ]
            assert search(text, pattern)[0] == expected, (text, pattern)
