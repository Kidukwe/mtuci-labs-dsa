"""Поиск всех вхождений и счётчик сравнений символов текста с шаблоном."""

from __future__ import annotations


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Проверить все выравнивания шаблона, сдвигаясь на один символ."""
    if not pattern or len(pattern) > len(text):
        return [], 0

    positions = []
    comparisons = 0
    for start in range(len(text) - len(pattern) + 1):
        for offset, char in enumerate(pattern):
            comparisons += 1
            if text[start + offset] != char:
                break
        else:
            positions.append(start)
    return positions, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Для каждого префикса найти длину его наибольшей собственной границы."""
    prefix = [0] * len(pattern)
    matched = 0
    for index in range(1, len(pattern)):
        while matched and pattern[index] != pattern[matched]:
            matched = prefix[matched - 1]
        if pattern[index] == pattern[matched]:
            matched += 1
        prefix[index] = matched
    return prefix


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Двигаться по тексту слева направо и сохранять совпавшие префиксы."""
    m = len(pattern)
    if m == 0 or m > len(text):
        return [], 0

    prefix = prefix_function(pattern)
    positions = []
    comparisons = 0
    matched = 0
    for index, char in enumerate(text):
        while True:
            comparisons += 1
            if char == pattern[matched]:
                matched += 1
                break
            if matched == 0:
                break
            matched = prefix[matched - 1]
        if matched == m:
            positions.append(index - m + 1)
            matched = prefix[matched - 1]
    return positions, comparisons


def rabin_karp_search(
    text: str,
    pattern: str,
    base: int = 256,
    mod: int = 1_000_000_007,
) -> tuple[list[int], int]:
    """Обновлять полиномиальный хеш окна и посимвольно проверять кандидатов."""
    if base < 1 or mod < 1:
        raise ValueError("Основание и модуль хеша должны быть положительными")
    m = len(pattern)
    last_start = len(text) - m
    if m == 0 or last_start < 0:
        return [], 0

    highest_power = pow(base, m - 1, mod)
    pattern_hash = window_hash = 0
    for index, char in enumerate(pattern):
        pattern_hash = (pattern_hash * base + ord(char)) % mod
        window_hash = (window_hash * base + ord(text[index])) % mod

    positions = []
    comparisons = 0
    for start in range(last_start + 1):
        if window_hash == pattern_hash:
            for offset, char in enumerate(pattern):
                comparisons += 1
                if text[start + offset] != char:
                    break
            else:
                positions.append(start)
        if start < last_start:
            without_first = window_hash - ord(text[start]) * highest_power
            window_hash = (without_first * base + ord(text[start + m])) % mod
    return positions, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Вернуть индекс последнего вхождения каждого символа шаблона."""
    return {char: index for index, char in enumerate(pattern)}


def good_suffix_shifts(pattern: str) -> list[int]:
    """Индекс j задаёт сдвиг для уже совпавшего суффикса pattern[j:]."""
    m = len(pattern)
    shifts = [0] * (m + 1)
    borders = [0] * (m + 1)
    start = m
    border = m + 1
    borders[start] = border

    # Ищем внутреннее вхождение суффикса с другим предыдущим символом.
    while start > 0:
        while border <= m and pattern[start - 1] != pattern[border - 1]:
            if shifts[border] == 0:
                shifts[border] = border - start
            border = borders[border]
        start -= 1
        border -= 1
        borders[start] = border

    # Без внутреннего вхождения выравниваем с суффиксом префикс шаблона.
    border = borders[0]
    for index in range(m + 1):
        if shifts[index] == 0:
            shifts[index] = border
        if index == border:
            border = borders[border]
    return shifts


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Сравнивать справа налево и брать максимум сдвигов двух эвристик."""
    m = len(pattern)
    last_start = len(text) - m
    if m == 0 or last_start < 0:
        return [], 0

    last_occurrence = bad_char_table(pattern)
    suffix = good_suffix_shifts(pattern)
    start = 0
    positions = []
    comparisons = 0
    while start <= last_start:
        index = m - 1
        while index >= 0:
            char = text[start + index]
            comparisons += 1
            if char != pattern[index]:
                break
            index -= 1

        if index < 0:
            positions.append(start)
            start += suffix[0]
        else:
            bad_shift = index - last_occurrence.get(char, -1)
            start += max(bad_shift, suffix[index + 1])
    return positions, comparisons
