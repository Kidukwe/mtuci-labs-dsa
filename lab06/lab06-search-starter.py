"""ЛР 6. Линейный, бинарный и интерполяционный поиск."""

from __future__ import annotations

import argparse
import bisect
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

Search = Callable[[list[int], int], tuple[int, int]]


def linear_search(a: list[int], key: int) -> tuple[int, int]:
    """Вернуть первое вхождение или -1. Время Θ(n) в худшем случае."""
    for comparisons, value in enumerate(a, start=1):
        if value == key:
            return comparisons - 1, comparisons
    return -1, len(a)


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    """Вернуть любое вхождение или -1. Время O(log n)."""
    lo, hi = 0, len(a) - 1
    comparisons = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        value = a[mid]
        comparisons += 1
        if value == key:
            return mid, comparisons
        comparisons += 1
        if value < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    """Вернуть любое вхождение или -1. Худшее время Θ(n)."""
    lo, hi = 0, len(a) - 1
    comparisons = 0
    while lo <= hi:
        first, last = a[lo], a[hi]
        comparisons += 1
        if key < first:
            break
        comparisons += 1
        if key > last:
            break

        span = last - first
        if span == 0:
            return lo, comparisons

        mid = lo + (key - first) * (hi - lo) // span
        value = a[mid]
        comparisons += 1
        if value == key:
            return mid, comparisons
        comparisons += 1
        if value < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, comparisons


ALGORITHMS: tuple[tuple[str, Search], ...] = (
    ("linear", linear_search),
    ("binary", binary_search),
    ("interpolation", interpolation_search),
)
DISTRIBUTIONS = ("uniform", "exponential")
SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
N_KEYS = 200
REPEATS = 5
N_RANDOM_CASES = 400
HERE = Path(__file__).resolve().parent


def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    """Построить отсортированный массив по генераторам заготовки курса."""
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / 1000.0)) for _ in range(n))
    raise ValueError(f"Неизвестное распределение: {distribution!r}")


def pick_keys(a: list[int], rng: random.Random, count: int, present: bool) -> list[int]:
    """Выбрать ключи из массива или сформировать гарантированные промахи."""
    if present:
        return [rng.choice(a) for _ in range(count)]
    if not a:
        return [0] * count

    gaps = [(a[i - 1] + 1, a[i] - 1) for i in range(1, len(a)) if a[i] - a[i - 1] > 1]
    n_inside = 3 * count // 4 if gaps else 0
    keys = []
    for _ in range(n_inside):
        start, end = rng.choice(gaps)
        keys.append(rng.randint(start, end))
    outside = (a[0] - 1, a[-1] + 1)
    keys.extend(outside[i % 2] for i in range(count - n_inside))
    rng.shuffle(keys)
    return keys


def check_case(a: list[int], key: int) -> None:
    """Сверить индекс и счётчик всех алгоритмов на одном входе."""
    first = bisect.bisect_left(a, key)
    present = key in a
    expected_linear = a.index(key) if present else -1
    if present != (first < len(a) and a[first] == key):
        raise AssertionError(f"Эталоны расходятся для ключа {key}")
    if present and first != expected_linear:
        raise AssertionError(f"Эталоны расходятся по первому индексу для ключа {key}")

    for name, fn in ALGORITHMS:
        index, comparisons = fn(a, key)
        valid_index = 0 <= index < len(a) and a[index] == key
        if (present and not valid_index) or (not present and index != -1):
            raise AssertionError(f"{name}: неверный индекс {index} для {key} в {a}")
        if (not a and comparisons != 0) or (a and comparisons < 1):
            raise AssertionError(f"{name}: неверный счётчик {comparisons}")
        if name == "linear":
            steps = expected_linear + 1 if present else len(a)
            if (index, comparisons) != (expected_linear, steps):
                raise AssertionError(f"{name}: ожидается {(expected_linear, steps)}")


def self_check(seed: int) -> dict[str, int]:
    """Проверить граничные и случайные случаи по эталонам Python."""
    cases = (
        ([], 1),
        ([7], 7),
        ([7], 3),
        ([7], 9),
        ([1, 3, 3, 5, 8, 13, 21], 1),
        ([1, 3, 3, 5, 8, 13, 21], 21),
        ([1, 3, 3, 5, 8, 13, 21], 3),
        ([1, 3, 3, 5, 8, 13, 21], 4),
        ([1, 3, 3, 5, 8, 13, 21], 100),
        ([-7, -3, 0, 4], -3),
        ([5, 5, 5], 5),
        ([5, 5, 5], 6),
        ([0, 10**400], 10**399),
    )
    for a, key in cases:
        check_case(a, key)
    rng = random.Random(seed)
    for trial in range(N_RANDOM_CASES):
        distribution = DISTRIBUTIONS[trial % len(DISTRIBUTIONS)]
        a = make_dataset(rng.randint(1, 128), distribution, rng)
        keys = pick_keys(a, rng, 4, present=trial % 4 < 2)
        key = rng.choice(keys)
        check_case(a, key)

    counts = {"representative_cases": len(cases), "random_cases": N_RANDOM_CASES}
    print(f"self_check: OK ({len(cases)} граничных, {N_RANDOM_CASES} случайных)")
    return counts


def bench(fn: Search, a: list[int], keys: list[int]) -> list[float]:
    """Вернуть времена пяти серий в секундах после прогрева."""
    for key in keys:
        fn(a, key)
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for key in keys:
            fn(a, key)
        samples.append(time.perf_counter() - start)
    return samples


def mean_comparisons(fn: Search, a: list[int], keys: list[int]) -> float:
    return statistics.mean(fn(a, key)[1] for key in keys)


def run_benchmarks(seed: int) -> list[dict]:
    """Замерить три поиска на одинаковых массивах и сериях запросов."""
    rng = random.Random(seed)
    rows = []
    for distribution in DISTRIBUTIONS:
        print(f"\n{distribution}")
        for n in SIZES:
            a = make_dataset(n, distribution, rng)
            for present in (True, False):
                keys = pick_keys(a, rng, N_KEYS, present)
                in_range = sum(a[0] <= key <= a[-1] for key in keys)
                for name, fn in ALGORITHMS:
                    comparisons = mean_comparisons(fn, a, keys)
                    samples = bench(fn, a, keys)
                    median_us = statistics.median(samples) * 1_000_000 / len(keys)
                    rows.append(
                        {
                            "distribution": distribution,
                            "n": n,
                            "present": present,
                            "in_range": in_range,
                            "algorithm": name,
                            "mean_comparisons": comparisons,
                            "samples_seconds": samples,
                            "median_us_per_query": median_us,
                        }
                    )
                    label = "есть" if present else "нет "
                    print(
                        f"n={n:>6} ключ {label}  {name:<13} "
                        f"{comparisons:>10.2f} сравн.  {median_us:>9.3f} мкс"
                    )
    return rows


def plot_results(rows: list[dict], output: Path, variant: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"uniform": "равномерное", "exponential": "экспоненциальное"}
    styles = {
        "linear": ("Линейный", "#5d537d", "o"),
        "binary": ("Бинарный", "#166682", "s"),
        "interpolation": ("Интерполяционный", "#bd552a", "^"),
    }
    metrics = (
        ("mean_comparisons", "Среднее число сравнений", "comparisons"),
        ("median_us_per_query", "Медиана на запрос, мкс", "time"),
    )
    for distribution in DISTRIBUTIONS:
        for metric, ylabel, suffix in metrics:
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
            for ax, present in zip(axes, (True, False)):
                for name, (label, color, marker) in styles.items():
                    points = [
                        row
                        for row in rows
                        if row["distribution"] == distribution
                        and row["present"] == present
                        and row["algorithm"] == name
                    ]
                    ax.loglog(
                        [row["n"] for row in points],
                        [row[metric] for row in points],
                        label=label,
                        color=color,
                        marker=marker,
                    )
                ax.set(
                    xlabel="Размер массива n",
                    title="Ключ есть" if present else "Ключа нет",
                )
                ax.grid(True, which="both", alpha=0.25)
            axes[0].set_ylabel(ylabel)
            axes[0].legend(loc="best")
            fig.suptitle(f"ЛР 6 · {titles[distribution]} · вариант {variant}")
            fig.tight_layout()
            fig.savefig(output / f"lab06_{distribution}_{suffix}.png", dpi=160)
            plt.close(fig)


def system_output(*command: str) -> str:
    """Получить вывод системной команды, если она доступна."""
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=3
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def power_source() -> dict[str, str]:
    if sys.platform != "darwin":
        return {}
    lines = system_output("/usr/bin/pmset", "-g", "ps").splitlines()
    status = {}
    if lines:
        status["source"] = lines[0]
    if len(lines) > 1:
        status["battery"] = lines[1].partition("\t")[2].strip()
    return status


def environment() -> dict:
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        text = system_output("/usr/sbin/system_profiler", "SPHardwareDataType")
        for line in text.splitlines():
            label, _, value = line.partition(":")
            if label.strip() in {"Chip", "Processor Name"} and value.strip():
                cpu = value.strip()
                break
    return {
        "cpu": cpu,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True, help="номер варианта")
    parser.add_argument("--check-only", action="store_true", help="только самопроверка")
    parser.add_argument("--out", type=Path, default=HERE / "reports")
    args = parser.parse_args()
    seed = 30 + args.variant
    print(f"Вариант {args.variant}, seed={seed}")
    checks = self_check(seed)
    if args.check_only:
        return

    system = environment()
    system["power_before"] = power_source()
    rows = run_benchmarks(seed)
    system["power_after"] = power_source()

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "variant": args.variant,
        "seed": seed,
        "sizes": SIZES,
        "keys_per_series": N_KEYS,
        "warmups": 1,
        "repeats": REPEATS,
        "environment": system,
        "self_check": checks,
        "benchmarks": rows,
    }
    (args.out / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(rows, args.out, args.variant)
    location = args.out.name if args.out == HERE / "reports" else str(args.out)
    print(f"\nРезультаты и графики сохранены в {location}")


if __name__ == "__main__":
    main()
