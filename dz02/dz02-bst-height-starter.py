"""ДЗ 2. Высота BST при случайном и возрастающем порядке вставок."""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import statistics
import sys
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab05.bst import BST, Node

SIZES = (100, 300, 1_000, 3_000, 10_000)
RANDOM_CHECKS = 200
QUERY_COUNT = 1_000
REPEATS = 5


@dataclass(frozen=True)
class TreeStats:
    height: int
    average_depth: float
    search_median_seconds: float


@dataclass(frozen=True)
class ExperimentRow:
    n: int
    log2_n: float
    shuffled: TreeStats
    ascending: TreeStats


def build_bst(keys: Iterable[int]) -> BST:
    """Вставить ключи в заданном порядке с помощью итеративной вставки ЛР 5."""
    tree = BST()
    for key in keys:
        tree.insert(key)
    return tree


def average_depth(tree: BST) -> float:
    """Средняя глубина в рёбрах за Θ(n) времени и O(h + 1) памяти."""
    if tree.root is None:
        return 0.0

    total_depth = 0
    stack = [(tree.root, 0)]
    while stack:
        node, depth = stack.pop()
        total_depth += depth
        if node.right is not None:
            stack.append((node.right, depth + 1))
        if node.left is not None:
            stack.append((node.left, depth + 1))
    return total_depth / tree.size()


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def reference_depths(node: Node | None, depth: int = 0) -> list[int]:
    """Рекурсивный эталон глубин для маленьких деревьев самопроверки."""
    if node is None:
        return []
    return (
        [depth]
        + reference_depths(node.left, depth + 1)
        + reference_depths(node.right, depth + 1)
    )


def self_check(seed: int) -> None:
    """Проверить глубины аналитически и сверить инвариант BST с sorted()."""
    empty = build_bst([])
    expect(empty.height() == -1 and average_depth(empty) == 0.0, "Пустое дерево")
    expect(empty.size() == 0 and empty.in_order() == [], "Размер и обход пустого дерева")

    single = build_bst([42, 42])
    expect(single.height() == 0 and average_depth(single) == 0.0, "Один узел")
    expect(single.size() == 1 and single.in_order() == [42], "Повторная вставка ключа")

    balanced = build_bst([2, 1, 3])
    expect(balanced.height() == 1 and average_depth(balanced) == 2 / 3, "Три узла")
    expect(balanced.in_order() == [1, 2, 3], "Обход сбалансированного дерева")

    n = 1_200
    for keys in (range(1, n + 1), range(n, 0, -1)):
        chain = build_bst(keys)
        expect(chain.height() == n - 1, "Высота цепочки")
        expect(average_depth(chain) == (n - 1) / 2, "Средняя глубина цепочки")
        expect(chain.size() == n and chain.in_order() == sorted(keys), "Обход цепочки")

    rng = random.Random(seed)
    for _ in range(RANDOM_CHECKS):
        keys = rng.sample(range(-1_000, 1_000), rng.randint(1, 60))
        tree = build_bst(keys)
        depths = reference_depths(tree.root)
        expect(tree.in_order() == sorted(keys), "Инвариант BST на случайных ключах")
        expect(tree.size() == len(keys), "Размер случайного дерева")
        expect(tree.height() == max(depths), "Высота случайного дерева")
        expect(average_depth(tree) == statistics.mean(depths), "Глубина случайного дерева")

    print(f"Самопроверка пройдена, в том числе {RANDOM_CHECKS} случайных наборов.")


def bench_search(tree: BST, queries: list[int]) -> float:
    """Замерить медиану времени пачки после одного прогрева."""
    search = tree.search
    for query in queries:
        search(query)

    durations = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for query in queries:
            search(query)
        durations.append(time.perf_counter() - start)
    return statistics.median(durations)


def measure(tree: BST, keys: list[int], queries: list[int]) -> TreeStats:
    """Сверить ключи и результаты поиска до замеров."""
    expect(tree.size() == len(keys), "Размер дерева в эксперименте")
    expect(tree.in_order() == keys, "Инвариант BST в эксперименте")
    reference = set(keys)
    for query in queries:
        expect(tree.search(query) == (query in reference), f"Поиск ключа {query}")
    return TreeStats(tree.height(), average_depth(tree), bench_search(tree, queries))


def run_experiment(seed: int) -> list[ExperimentRow]:
    """Менять порядок вставки, сохраняя один набор ключей и одну пачку запросов."""
    rng = random.Random(seed)
    rows = []
    print(
        f"{'n':>7} {'h случ.':>10} {'d случ.':>10} {'h возр.':>10} {'d возр.':>10} "
        f"{'log₂(n)':>10} {'мс случ.':>11} {'мс возр.':>11}",
        flush=True,
    )
    for n in SIZES:
        keys = list(range(1, n + 1))
        shuffled_keys = keys.copy()
        rng.shuffle(shuffled_keys)
        queries = [rng.randint(1, n) for _ in range(QUERY_COUNT // 2)]
        queries.extend(rng.randint(n + 1, 2 * n) for _ in range(QUERY_COUNT // 2))
        rng.shuffle(queries)

        shuffled = measure(build_bst(shuffled_keys), keys, queries)
        ascending = measure(build_bst(keys), keys, queries)
        expect(ascending.height == n - 1, "Высота возрастающего дерева в эксперименте")
        expect(ascending.average_depth == (n - 1) / 2, "Глубина возрастающего дерева")
        log2_n = math.log2(n)
        rows.append(ExperimentRow(n, log2_n, shuffled, ascending))
        print(
            f"{n:>7} {shuffled.height:>10} {shuffled.average_depth:>10.2f} "
            f"{ascending.height:>10} {ascending.average_depth:>10.2f} {log2_n:>10.2f} "
            f"{1_000 * shuffled.search_median_seconds:>11.4f} "
            f"{1_000 * ascending.search_median_seconds:>11.4f}",
            flush=True,
        )
    return rows


def plot_results(rows: list[ExperimentRow], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = [row.n for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for axis, metric, ylabel in zip(
        axes,
        ("height", "average_depth"),
        ("Высота, рёбра", "Средняя глубина, рёбра"),
    ):
        axis.loglog(
            sizes, [getattr(row.shuffled, metric) for row in rows], "o-",
            color="#126982", label="Случайный порядок",
        )
        axis.loglog(
            sizes, [getattr(row.ascending, metric) for row in rows], "s-",
            color="#ba5424", label="Возрастающий порядок", zorder=2,
        )
        axis.loglog(
            sizes, [row.log2_n for row in rows], "--", color="#788394",
            label="log₂(n)", zorder=1,
        )
        axis.loglog(sizes, sizes, ":", linewidth=2, color="#343d48", label="n", zorder=3)
        axis.set(xlabel="Число ключей n", ylabel=ylabel)
        axis.grid(True, which="major", alpha=0.25)
        axis.legend(loc="upper left")
    figure.suptitle("BST при двух порядках вставки")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True, help="номер варианта")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).with_name("reports"),
        help="каталог для таблицы JSON и графика",
    )
    args = parser.parse_args()
    seed = 30 + args.variant
    print(f"Вариант {args.variant}, seed = {seed}, Python {platform.python_version()}")
    self_check(seed)
    rows = run_experiment(seed)

    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "variant": args.variant,
        "seed": seed,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "random_checks": RANDOM_CHECKS,
        "search_queries": QUERY_COUNT,
        "search_repeats": REPEATS,
        "rows": [asdict(row) for row in rows],
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    plot_results(rows, args.out / "dz02_height_depth.png")


if __name__ == "__main__":
    main()
