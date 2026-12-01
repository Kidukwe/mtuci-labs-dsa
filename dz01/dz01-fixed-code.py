"""QuickSort с трёхчастным разбиением и ограничением глубины."""

from __future__ import annotations


def _median_of_three(first: int, middle: int, last: int) -> int:
    if first > middle:
        first, middle = middle, first
    return max(first, min(middle, last))


def _partition(a: list[int], lo: int, hi: int, pivot: int) -> tuple[int, int]:
    """Разбить a[lo:hi] на <, == и > pivot. Вернуть границы равных."""
    less = index = lo
    greater = hi
    while index < greater:
        if a[index] < pivot:
            a[less], a[index] = a[index], a[less]
            less += 1
            index += 1
        elif a[index] > pivot:
            greater -= 1
            a[index], a[greater] = a[greater], a[index]
        else:
            index += 1
    return less, greater


def _heap_sort_range(a: list[int], lo: int, hi: int) -> None:
    """Отсортировать a[lo:hi] на месте с помощью максимальной кучи."""

    def sift_down(root: int, size: int) -> None:
        child = 2 * root + 1
        while child < size:
            right = child + 1
            if right < size and a[lo + child] < a[lo + right]:
                child = right
            if a[lo + root] >= a[lo + child]:
                break
            a[lo + root], a[lo + child] = a[lo + child], a[lo + root]
            root = child
            child = 2 * root + 1

    size = hi - lo
    for root in range(size // 2 - 1, -1, -1):
        sift_down(root, size)
    for end in range(size - 1, 0, -1):
        a[lo], a[lo + end] = a[lo + end], a[lo]
        sift_down(0, end)


def quicksort(data: list[int]) -> list[int]:
    """Вернуть новую отсортированную копию. Худшее время O(n log n).

    Стек занимает O(log n), копия для результата — O(n).
    """
    result = data.copy()

    def sort_range(lo: int, hi: int, remaining_depth: int) -> None:
        if hi - lo <= 1:
            return
        if remaining_depth == 0:
            _heap_sort_range(result, lo, hi)
            return
        mid = (lo + hi) // 2
        pivot = _median_of_three(result[lo], result[mid], result[hi - 1])
        equal_lo, equal_hi = _partition(result, lo, hi, pivot)
        sort_range(lo, equal_lo, remaining_depth - 1)
        sort_range(equal_hi, hi, remaining_depth - 1)

    n = len(result)
    if n > 1:
        depth_limit = 2 * (n.bit_length() - 1)
        sort_range(0, n, depth_limit)
    return result
