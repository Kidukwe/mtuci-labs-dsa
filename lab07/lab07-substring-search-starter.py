"""ЛР 7. Сравнение четырёх алгоритмов поиска подстрок на данных варианта."""

from __future__ import annotations

import argparse
import json
import platform
import random
import re
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from substring_search import (
    boyer_moore_search,
    kmp_search,
    naive_search,
    rabin_karp_search,
)

HERE = Path(__file__).resolve().parent
REPEATS = 5
RANDOM_CASES = 300
SCALE_SIZES = (10_000, 30_000, 100_000, 300_000)
CORPORA = {
    "texts_small_alphabet.txt": "Малый алфавит",
    "texts_natural.txt": "Естественно-подобный текст",
}
ALGORITHMS = {
    "naive": naive_search,
    "kmp": kmp_search,
    "rabin_karp": rabin_karp_search,
    "boyer_moore": boyer_moore_search,
}
STYLES = {
    "naive": ("Наивный", "#40546a", "o"),
    "kmp": ("КМП", "#146c81", "s"),
    "rabin_karp": ("Рабин–Карп", "#8c405c", "^"),
    "boyer_moore": ("Бойер–Мур", "#b44b20", "D"),
}
Search = Callable[[str, str], tuple[list[int], int]]


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Линейное продвижение начала str.find() с сохранением перекрытий."""
    if not pattern:
        return []

    positions = []
    start = text.find(pattern)
    while start != -1:
        positions.append(start)
        start = text.find(pattern, start + 1)
    return positions


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def verify_searches(text: str, pattern: str, expected: list[int]) -> dict[str, int]:
    comparisons = {}
    for name, search in ALGORITHMS.items():
        positions, count = search(text, pattern)
        expect(positions == expected, f"{name} расходится с эталоном для {pattern!r}")
        expect(count >= 0, f"{name} вернул отрицательный счётчик")
        comparisons[name] = count
    return comparisons


def self_check(seed: int) -> dict[str, int]:
    cases = (
        ("", "", []),
        ("abc", "", []),
        ("", "a", []),
        ("a", "a", [0]),
        ("abc", "abcd", []),
        ("abc", "abc", [0]),
        ("abcabc", "abc", [0, 3]),
        ("aaaa", "aa", [0, 1, 2]),
        ("abababa", "ababa", [0, 2]),
        ("😀я😀я😀", "😀я😀", [0, 2]),
        ("abcabc", "z", []),
    )
    for text, pattern, expected in cases:
        expect(reference_occurrences(text, pattern) == expected, "Ошибка эталона")
        verify_searches(text, pattern, expected)

    collision = rabin_karp_search("baaba", "ab", base=1)
    expect(collision == ([2], 4), "Рабин–Карп не отфильтровал коллизию хеша")

    rng = random.Random(seed)
    for index in range(RANDOM_CASES):
        alphabet = "ab" if index % 2 == 0 else "aя漢😀"
        text = "".join(rng.choices(alphabet, k=rng.randrange(61)))
        pattern = "".join(rng.choices(alphabet, k=rng.randrange(9)))
        verify_searches(text, pattern, reference_occurrences(text, pattern))
    print(
        f"Самопроверка пройдена: {len(cases)} примеров, {RANDOM_CASES} случайных пар и коллизия."
    )
    return {
        "representative": len(cases),
        "random": RANDOM_CASES,
        "forced_collisions": 1,
    }


def load_data(data: Path, variant: int) -> tuple[dict[str, str], list[tuple[str, str]]]:
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("variant") != variant or manifest.get("seed") != 30 + variant:
        raise ValueError(
            f"Паспорт {data / 'manifest.json'} относится к другому варианту или seed"
        )
    if "texts" not in manifest.get("sets", []):
        raise ValueError(f"Паспорт {data / 'manifest.json'} не содержит набора texts")

    corpora = {
        name: (data / name).read_text(encoding="utf-8").rstrip("\n") for name in CORPORA
    }
    patterns = []
    for line_number, row in enumerate(
        (data / "patterns.txt").read_text(encoding="utf-8").splitlines(), 1
    ):
        filename, _, pattern = row.partition("\t")
        if filename not in corpora or not pattern:
            raise ValueError(f"Некорректная запись patterns.txt, строка {line_number}")
        patterns.append((filename, pattern))
    if set(corpora) != {filename for filename, _ in patterns}:
        raise ValueError("В patterns.txt нужны шаблоны для обоих текстов")
    return corpora, patterns


def bench(search: Search, text: str, pattern: str) -> list[float]:
    search(text, pattern)
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        search(text, pattern)
        samples.append(time.perf_counter() - start)
    return samples


def measure(
    text: str,
    pattern: str,
    expected: list[int],
    filename: str,
    pattern_id: int,
) -> dict:
    counts = verify_searches(text, pattern, expected)
    measurements = {}
    for name, search in ALGORITHMS.items():
        elapsed = bench(search, text, pattern)
        measurements[name] = {
            "comparisons": counts[name],
            "median_seconds": statistics.median(elapsed),
            "seconds": elapsed,
        }
    print(
        f"{filename}, шаблон {pattern_id}, n={len(text):>7}, "
        f"m={len(pattern):>2}, вхождений={len(expected):>4}",
        flush=True,
    )
    for name, stats in measurements.items():
        print(
            f"  {name:<12} {stats['comparisons']:>9} сравнений  {stats['median_seconds']:.6f} с"
        )
    return {
        "text": filename,
        "n": len(text),
        "m": len(pattern),
        "pattern_id": pattern_id,
        "occurrences": len(expected),
        "algorithms": measurements,
    }


def run_benchmarks(
    corpora: dict[str, str], patterns: list[tuple[str, str]]
) -> tuple[list[dict], list[dict]]:
    full_rows = []
    longest: dict[str, tuple[dict, str, int]] = {}
    print("\nВсе шаблоны на полных текстах", flush=True)
    for pattern_id, (filename, pattern) in enumerate(patterns, 1):
        text = corpora[filename]
        positions = reference_occurrences(text, pattern)
        expect(bool(positions), f"Шаблон {pattern_id} отсутствует в тексте {filename}")
        row = measure(text, pattern, positions, filename, pattern_id)
        full_rows.append(row)
        if filename not in longest or len(pattern) > len(longest[filename][1]):
            longest[filename] = (row, pattern, positions[0])

    scale_rows = []
    print("\nПрогоны при разной длине текста, один шаблон на корпус", flush=True)
    for filename, (full_row, pattern, anchor) in longest.items():
        text = corpora[filename]
        for size in SCALE_SIZES:
            if size < len(pattern) or size >= len(text):
                continue
            start = max(0, min(anchor - (size - len(pattern)) // 2, len(text) - size))
            sample = text[start : start + size]
            positions = reference_occurrences(sample, pattern)
            expect(anchor - start in positions, "Потеряно опорное вхождение")
            scale_rows.append(
                measure(sample, pattern, positions, filename, full_row["pattern_id"])
            )
        scale_rows.append(full_row)
    return full_rows, scale_rows


def plot_results(rows: list[dict], destination: Path, x_key: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        2, 2, figsize=(11, 7.4), layout="constrained", sharey="row"
    )
    xlabel = "Длина шаблона m" if x_key == "m" else "Длина текста n"
    pattern_ticks = sorted({row["m"] for row in rows}) if x_key == "m" else []
    for column, (filename, label) in enumerate(CORPORA.items()):
        series = sorted(
            (row for row in rows if row["text"] == filename), key=lambda row: row[x_key]
        )
        x_values = [row[x_key] for row in series]
        axes[0, column].set_title(label)
        for axis, key, factor, ylabel in (
            (axes[0, column], "comparisons", 1, "Сравнения символов"),
            (axes[1, column], "median_seconds", 1000, "Медиана времени, мс"),
        ):
            for name, (algorithm, color, marker) in STYLES.items():
                values = [row["algorithms"][name][key] * factor for row in series]
                if x_key == "m":
                    axis.scatter(
                        x_values,
                        values,
                        label=algorithm,
                        edgecolors=color,
                        marker=marker,
                        facecolors="none" if name == "naive" else color,
                        s=72 if name == "naive" else 40,
                        zorder=4 if name == "naive" else 3,
                    )
                else:
                    axis.loglog(
                        x_values,
                        values,
                        label=algorithm,
                        color=color,
                        marker=marker,
                        linestyle="--" if name == "naive" else "-",
                        markerfacecolor="none" if name == "naive" else color,
                    )
            if pattern_ticks:
                axis.set_xticks(pattern_ticks)
            axis.set(yscale="log", xlabel=xlabel, ylabel=ylabel)
            axis.grid(True, which="major", alpha=0.25)
        axes[0, column].legend(loc="best")
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def system_output(*command: str) -> str:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=15
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def machine() -> dict[str, str]:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        details = system_output("/usr/sbin/system_profiler", "SPHardwareDataType")
        match = re.search(
            r"^\s*(?:Chip|Processor Name):\s*(.+)$", details, re.MULTILINE
        )
        if match:
            cpu = match[1]
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu,
    }


def power_source() -> dict[str, str]:
    if platform.system() != "Darwin":
        return {}
    result = {}
    status = system_output("/usr/bin/pmset", "-g", "batt").splitlines()
    if status:
        result["pmset_source"] = status[0]
    if len(status) > 1:
        result["pmset_battery"] = status[1].partition("\t")[2].strip()
    registry = system_output("/usr/sbin/ioreg", "-r", "-c", "AppleSmartBattery", "-w0")
    for key in ("ExternalConnected", "IsCharging"):
        match = re.search(rf'^\s*\|?\s*"{key}"\s*=\s*(\w+)', registry, re.MULTILINE)
        if match:
            result[key] = match[1]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True, help="номер варианта")
    parser.add_argument("--data", type=Path, default=HERE.parent / "data" / "generated")
    parser.add_argument("--out", type=Path, default=HERE / "reports")
    parser.add_argument("--check-only", action="store_true", help="только самопроверка")
    args = parser.parse_args()
    seed = 30 + args.variant
    print(f"Вариант {args.variant}, seed = {seed}", flush=True)
    checks = self_check(seed)
    if args.check_only:
        return

    try:
        corpora, patterns = load_data(args.data, args.variant)
    except (OSError, ValueError) as error:
        parser.error(
            f"{error}. Сгенерируйте данные через scripts/generate_data.py --only texts"
        )

    environment = machine()
    power_before = power_source()
    full_rows, scale_rows = run_benchmarks(corpora, patterns)
    power_after = power_source()
    print(
        f"\nОкружение: {environment}\nПитание до: {power_before}\nПитание после: {power_after}"
    )

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "variant": args.variant,
        "seed": seed,
        "environment": environment,
        "power_before": power_before,
        "power_after": power_after,
        "self_check": checks,
        "warmups": 1,
        "repeats": REPEATS,
        "corpora": {
            name: {"n": len(text), "alphabet_size": len(set(text))}
            for name, text in corpora.items()
        },
        "by_pattern_length": full_rows,
        "by_text_length": scale_rows,
    }
    (args.out / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(full_rows, args.out / "lab07_pattern_lengths.png", "m")
    plot_results(scale_rows, args.out / "lab07_text_lengths.png", "n")


if __name__ == "__main__":
    main()
