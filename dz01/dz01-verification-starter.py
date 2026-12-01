#!/usr/bin/env python3
"""Четыре шага верификации сортировки из ДЗ 1 курса МТУСИ."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
AI_CODE_PATH = HERE / "dz01-ai-code.py"
FIXED_CODE_PATH = HERE / "dz01-fixed-code.py"
SIZES = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
REPEATS = 5
INPUT_KINDS = ("random", "sorted", "reversed")
Sort = Callable[[list[int]], list[int]]


def load_quicksort(path: Path = AI_CODE_PATH) -> Sort:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Не удалось загрузить {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quicksort


def is_sorted(a: list[int]) -> bool:
    return all(a[i - 1] <= a[i] for i in range(1, len(a)))


def same_multiset(a: list[int], b: list[int]) -> bool:
    return Counter(a) == Counter(b)


def check_invariants(original: list[int], result: list[int]) -> list[str]:
    violations = []
    if not is_sorted(result):
        violations.append("Результат не упорядочен")
    if not same_multiset(original, result):
        violations.append("Мультимножества элементов различаются")
    return violations


def representative_cases(rng: random.Random) -> list[tuple[str, list[int]]]:
    return [
        ("пустой", []),
        ("один элемент", [7]),
        ("два разных", [2, 1]),
        ("два равных", [1, 1]),
        ("все равны", [3] * 8),
        ("уже отсортированный", list(range(-8, 8))),
        ("обратно отсортированный", list(range(7, -9, -1))),
        ("отрицательные без дубликатов", [0, -3, 5, -1]),
        (
            "случайный с дубликатами и отрицательными",
            [rng.randint(-5, 5) for _ in range(24)] + [-3, -3],
        ),
    ]


def verify_case(fn: Sort, data: list[int], expected: list[int]) -> dict:
    argument = data.copy()
    try:
        result = fn(argument)
    except RecursionError:
        return {"input": data, "violations": ["RecursionError"], "matches": False}

    violations = check_invariants(data, result)
    if argument != data:
        violations.append("Исходный список изменён")
    if result is argument:
        violations.append("Возвращён сам входной список")
    return {
        "input": data,
        "output": result,
        "expected": expected,
        "violations": violations,
        "matches": result == expected,
    }


def run_representative_tests(
    fn: Sort, cases: list[tuple[str, list[int]]]
) -> list[dict]:
    rows = []
    for name, data in cases:
        row = verify_case(fn, data, sorted(data))
        rows.append({"case": name, **row})
        print(f"  {name}: {', '.join(row['violations']) or 'OK'}")
    return rows


def compare_with_reference(fn: Sort, inputs: list[list[int]], source: Path) -> dict:
    failures = []
    for trial, data in enumerate(inputs, 1):
        row = verify_case(fn, data, sorted(data))
        if row["matches"] and not row["violations"]:
            continue
        if "output" in row:
            missing = Counter(data) - Counter(row["output"])
            row["missing"] = dict(missing)
            if source == AI_CODE_PATH and set(data) == set(row["output"]) and missing:
                row["location"] = "dz01-ai-code.py:29–31"
                row["cause"] = "Строгие < и > отбрасывают копии опорного элемента"
        failures.append({"trial": trial, **row})

    shortest = min(failures, key=lambda row: len(row["input"]), default=None)
    mismatches = sum(not row["matches"] for row in failures)
    print(f"  Расхождения с sorted(): {mismatches}/{len(inputs)}")
    if shortest is not None:
        print(
            f"  Кратчайший найденный: вход {shortest['input']}, "
            f"выход {shortest.get('output')}, эталон {shortest.get('expected')}"
        )
    return {
        "runs": len(inputs),
        "mismatches": mismatches,
        "failed_checks": len(failures),
        "shortest_failure": shortest,
        "failures": failures,
    }


def bench(fn: Sort, data: list[int]) -> list[float]:
    fn(data)
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn(data)
        samples.append(time.perf_counter() - start)
    return samples


def run_benchmarks(fn: Sort, inputs: dict[tuple[str, int], list[int]]) -> list[dict]:
    rows = []
    for (kind, n), data in inputs.items():
        row = {"kind": kind, "n": n}
        try:
            samples = bench(fn, data)
        except RecursionError:
            row.update(status="RecursionError", samples_seconds=[], median_seconds=None)
            print(f"  {kind:8} n={n:5}  RecursionError")
        else:
            median = statistics.median(samples)
            row.update(status="ok", samples_seconds=samples, median_seconds=median)
            print(f"  {kind:8} n={n:5}  {median * 1000:10.4f} мс")
        rows.append(row)
    return rows


def make_benchmark_inputs(rng: random.Random) -> dict[tuple[str, int], list[int]]:
    random_inputs = {n: rng.sample(range(-n, n), n) for n in SIZES}
    return {
        (kind, n): (
            random_inputs[n]
            if kind == "random"
            else sorted(random_inputs[n], reverse=kind == "reversed")
        )
        for kind in INPUT_KINDS
        for n in SIZES
    }


def plot_results(versions: dict, output: Path, variant: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    titles = ("Случайный", "По возрастанию", "По убыванию")
    labels = {"original": "Исходная", "fixed": "Исправленная"}
    colors = {"original": "#b64131", "fixed": "#176a81"}
    markers = {"original": "o", "fixed": "s"}

    for kind, title, ax in zip(INPUT_KINDS, titles, axes):
        for version, data in versions.items():
            rows = [row for row in data["benchmarks"] if row["kind"] == kind]
            ok = [row for row in rows if row["status"] == "ok"]
            ax.loglog(
                [row["n"] for row in ok],
                [row["median_seconds"] * 1000 for row in ok],
                marker=markers[version],
                color=colors[version],
                label=labels[version],
            )
            failed = [row["n"] for row in rows if row["status"] != "ok"]
            if failed:
                ax.plot(
                    failed,
                    [0.05] * len(failed),
                    transform=ax.get_xaxis_transform(),
                    linestyle="none",
                    marker="x",
                    color=colors[version],
                    label="RecursionError",
                )
        ax.set(title=title, xlabel="Размер входа n")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)

    axes[0].set_ylabel("Медиана времени, мс")
    fig.suptitle(f"ДЗ 1 · Верификация QuickSort · Вариант {variant}")
    fig.tight_layout()
    fig.savefig(output / "dz01_benchmark.png", dpi=170)
    plt.close(fig)


def power_status() -> dict[str, str]:
    if sys.platform != "darwin":
        return {}
    info = {}
    power = subprocess.run(
        ["/usr/bin/pmset", "-g", "ps"], capture_output=True, text=True, check=False
    )
    lines = power.stdout.splitlines()
    if lines:
        info["source"] = lines[0].strip()
    if len(lines) > 1:
        info["battery"] = lines[1].partition("\t")[2].strip()
    return info


def environment() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "recursion_limit": sys.getrecursionlimit(),
    }
    if sys.platform == "darwin":
        hardware = subprocess.run(
            ["/usr/sbin/system_profiler", "SPHardwareDataType"],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in hardware.stdout.splitlines():
            label, _, value = line.partition(":")
            if label.strip() in {"Chip", "Processor Name"}:
                info["cpu"] = value.strip()
                break
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True)
    parser.add_argument("--only", choices=("original", "fixed"))
    parser.add_argument("--out", type=Path, default=HERE / "reports")
    args = parser.parse_args()
    seed = 30 + args.variant
    rng = random.Random(seed)
    cases = representative_cases(rng)
    random_inputs = []
    for trial in range(300):
        size = trial % 100
        if trial % 3 == 0:
            data = rng.sample(range(-150, 151), size)
        else:
            data = [rng.randint(-12, 12) for _ in range(size)]
        random_inputs.append(data)
    benchmark_inputs = make_benchmark_inputs(rng)

    system_info = environment()
    system_info["power_before"] = power_status()
    versions = {}
    print(f"Вариант {args.variant}, seed={seed}")
    for version, path in (("original", AI_CODE_PATH), ("fixed", FIXED_CODE_PATH)):
        if args.only and version != args.only:
            continue
        fn = load_quicksort(path)
        print(f"\n{path.name}\nИнварианты и репрезентативные тесты")
        representative = run_representative_tests(fn, cases)
        print("Сверка с sorted()")
        reference = compare_with_reference(fn, random_inputs, path)
        print("Замеры")
        benchmarks = run_benchmarks(fn, benchmark_inputs)
        versions[version] = {
            "representative": representative,
            "reference": reference,
            "benchmarks": benchmarks,
        }
    system_info["power_after"] = power_status()

    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "variant": args.variant,
        "seed": seed,
        "warmups": 1,
        "repeats": REPEATS,
        "environment": system_info,
        "versions": versions,
    }
    (output / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(versions, output, args.variant)
    print(f"\nРезультаты сохранены в {output}")


if __name__ == "__main__":
    main()
