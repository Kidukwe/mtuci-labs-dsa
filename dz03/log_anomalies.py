"""Подсчёт частот, всплесков и сигнатур в синтетическом журнале ДЗ 3."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .chained_hash_table import ChainedHashTable
else:
    from chained_hash_table import ChainedHashTable

Record = tuple[float, str, str, str]
EventKey = tuple[str, str]

WINDOW = 10.0
REPEATS = 5
BENCHMARK_SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
DEFAULT_EVENT_TYPES = ("login", "net_conn", "exec")
DEFAULT_THRESHOLD = 20
DEFAULT_SIGNATURES = (
    "/tmp/.cache.bin",
    "path=/etc/shadow",
    "method=sudo-misconfig",
    "path=/etc/cron.d/backdoor",
)


@dataclass(frozen=True)
class BurstWindow:
    event_type: str
    start_seconds: float
    end_seconds: float
    count: int


@dataclass(frozen=True)
class SignatureHit:
    line: int
    signature: str
    position: int


def _read_timestamp(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        moment = datetime.fromisoformat(value)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        seconds = moment.timestamp()
    if not math.isfinite(seconds):
        raise ValueError("время должно быть конечным числом")
    return seconds


def parse_log(path: str | Path) -> list[Record]:
    records: list[Record] = []
    previous = -math.inf
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source, delimiter=";")
        if next(rows, []) != ["timestamp", "process", "event_type", "details"]:
            raise ValueError("Ожидается заголовок timestamp;process;event_type;details")
        for row in rows:
            if len(row) != 4:
                raise ValueError(f"Строка {rows.line_num}: ожидалось четыре поля")
            value, process, event_type, details = row
            try:
                timestamp = _read_timestamp(value)
            except ValueError as exc:
                raise ValueError(f"Строка {rows.line_num}: неверное время {value!r}") from exc
            if timestamp < previous:
                raise ValueError(f"Строка {rows.line_num}: нарушен порядок времени")
            records.append((timestamp, process, event_type, details))
            previous = timestamp
    return records


def _event_key_hash(key: EventKey) -> int:
    # Схема Горнера из ЛР 8. Разделитель лежит за пределами Unicode.
    code = 0
    modulus = 2**61 - 1
    for field in key:
        for char in field:
            code = (code * 31 + ord(char)) % modulus
        code = (code * 31 + 0x110000) % modulus
    return code


def event_frequencies(records: list[Record]) -> ChainedHashTable[EventKey, int]:
    frequencies = ChainedHashTable[EventKey, int](_event_key_hash)
    for _, process, event_type, _ in records:
        key = (process, event_type)
        frequencies.put(key, frequencies.get(key, 0) + 1)
    return frequencies


def detect_bursts(
    records: list[Record], event_types: tuple[str, ...], window: float, threshold: int,
) -> tuple[list[BurstWindow], set[int]]:
    """Вернуть окна [t, t + window) и индексы событий искомых типов в них."""
    if not math.isfinite(window) or window <= 0 or threshold < 0:
        raise ValueError("Длина окна должна быть положительной, порог — неотрицательным")
    by_type: dict[str, list[tuple[float, int]]] = {name: [] for name in event_types}
    for line, (timestamp, _, event_type, _) in enumerate(records):
        events = by_type.get(event_type)
        if events is not None:
            events.append((timestamp, line))

    windows: list[BurstWindow] = []
    found_lines: set[int] = set()
    for event_type, events in by_type.items():
        right = 0
        marked_until = 0
        for left, (start, _) in enumerate(events):
            if left and start == events[left - 1][0]:
                continue
            end = start + window
            right = max(left, right)
            while right < len(events) and events[right][0] < end:
                right += 1
            count = right - left
            if count > threshold:
                windows.append(BurstWindow(event_type, start, end, count))
                for position in range(max(left, marked_until), right):
                    found_lines.add(events[position][1])
                marked_until = right
    return windows, found_lines


def prefix_function(pattern: str) -> list[int]:
    prefix = [0] * len(pattern)
    for index in range(1, len(pattern)):
        matched = prefix[index - 1]
        while matched and pattern[index] != pattern[matched]:
            matched = prefix[matched - 1]
        if pattern[index] == pattern[matched]:
            matched += 1
        prefix[index] = matched
    return prefix


def _kmp_positions(text: str, pattern: str, prefix: list[int]) -> list[int]:
    if not pattern:
        return []
    positions: list[int] = []
    matched = 0
    length = len(pattern)
    for index, char in enumerate(text):
        while matched and char != pattern[matched]:
            matched = prefix[matched - 1]
        if char == pattern[matched]:
            matched += 1
        if matched == length:
            positions.append(index - length + 1)
            matched = prefix[matched - 1]
    return positions


def find_all(text: str, pattern: str) -> list[int]:
    """Вернуть начала вхождений КМП, учитывая перекрытия."""
    return _kmp_positions(text, pattern, prefix_function(pattern))


def find_signatures(records: list[Record], signatures: tuple[str, ...]) -> list[SignatureHit]:
    prepared = [(part, prefix_function(part)) for part in dict.fromkeys(signatures) if part]
    hits: list[SignatureHit] = []
    for line, (_, _, _, details) in enumerate(records):
        for pattern, prefix in prepared:
            if len(pattern) <= len(details):
                hits.extend(
                    SignatureHit(line, pattern, position)
                    for position in _kmp_positions(details, pattern, prefix)
                )
    return hits


def load_answer_positions(path: Path) -> tuple[set[int], set[int]]:
    answers = json.loads(path.read_text(encoding="utf-8"))
    burst_lines = {
        line
        for window in answers["bursts"]
        for line in range(window["start_index"], window["end_index"] + 1)
    }
    signature_lines = {line for item in answers["signatures"] for line in item["indices"]}
    return burst_lines, signature_lines


def line_metrics(found: set[int], expected: set[int]) -> dict[str, int | float | list[int]]:
    true_positives = len(found & expected)
    false_positives = sorted(found - expected)
    false_negatives = sorted(expected - found)
    return {
        "tp": true_positives,
        "fp": len(false_positives),
        "fn": len(false_negatives),
        "precision": true_positives / len(found) if found else 0.0,
        "recall": true_positives / len(expected) if expected else 0.0,
        "false_positive_lines": false_positives,
        "false_negative_lines": false_negatives,
    }


def _measure(fn, *args) -> list[float]:
    fn(*args)
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn(*args)
        samples.append(time.perf_counter() - start)
    return samples


def run_benchmarks(
    records: list[Record], event_types: tuple[str, ...], threshold: int,
    signatures: tuple[str, ...],
) -> list[dict]:
    results = []
    for size in BENCHMARK_SIZES:
        if size > len(records):
            break
        prefix = records[:size]
        samples = {
            "frequency": _measure(event_frequencies, prefix),
            "burst": _measure(detect_bursts, prefix, event_types, WINDOW, threshold),
            "signature": _measure(find_signatures, prefix, signatures),
        }
        results.append({
            "n": size,
            "samples_seconds": samples,
            "medians_seconds": {stage: statistics.median(times) for stage, times in samples.items()},
        })
    return results


def plot_benchmarks(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = [row["n"] for row in rows]
    anchor = rows[0]["medians_seconds"]["frequency"] / sizes[0]
    fig, axis = plt.subplots(figsize=(8, 4.7), constrained_layout=True)
    for stage, label in (
        ("frequency", "Частоты по процессам"),
        ("burst", "Всплески, окно 10 с"),
        ("signature", "Сигнатуры, КМП"),
    ):
        times = [1000 * row["medians_seconds"][stage] for row in rows]
        axis.loglog(sizes, times, marker="o", label=label)
    axis.loglog(sizes, [1000 * anchor * size for size in sizes], "k:", label="Линейный рост")
    axis.set(title="Время этапов детектора", xlabel="Строки журнала", ylabel="Медиана, мс")
    axis.grid(alpha=0.25, which="both")
    axis.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _check_manifest(path: Path, variant: int) -> None:
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_file():
        passport = json.loads(manifest_path.read_text(encoding="utf-8"))
        if passport.get("variant") != variant or passport.get("seed") != 30 + variant:
            raise ValueError(f"Паспорт данных {manifest_path} не соответствует варианту {variant}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True, help="номер варианта")
    parser.add_argument("--log", type=Path, required=True, help="журнал CSV")
    parser.add_argument("--answers", type=Path, help="JSON для итоговой проверки")
    parser.add_argument("--event-type", action="append", help="тип события, можно повторить")
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD, help="порог всплеска")
    parser.add_argument("--signature", action="append", help="сигнатура, можно повторить")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "reports")
    args = parser.parse_args()
    if args.threshold < 0:
        parser.error("--threshold должен быть неотрицательным")
    event_types = tuple(args.event_type) if args.event_type else DEFAULT_EVENT_TYPES
    signatures = tuple(args.signature) if args.signature else DEFAULT_SIGNATURES
    if not all(event_types) or not all(signatures):
        parser.error("--event-type и --signature принимают только непустые значения")
    try:
        _check_manifest(args.log, args.variant)
        records = parse_log(args.log)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    frequencies = event_frequencies(records)
    frequency_rows = sorted(frequencies.items())
    chain_lengths = frequencies.chain_lengths()
    reference = Counter((process, event_type) for _, process, event_type, _ in records)
    if dict(frequency_rows) != reference:
        raise RuntimeError("Частоты не совпадают с Counter")
    windows, burst_lines = detect_bursts(records, event_types, WINDOW, args.threshold)
    hits = find_signatures(records, signatures)
    signature_lines = {hit.line for hit in hits}
    benchmarks = run_benchmarks(records, event_types, args.threshold, signatures)
    results = {
        "variant": args.variant,
        "seed": 30 + args.variant,
        "n_rows": len(records),
        "environment": {"platform": platform.platform(), "python": platform.python_version()},
        "settings": {
            "window_seconds": WINDOW,
            "threshold": args.threshold,
            "event_types": event_types,
            "signatures": signatures,
            "benchmark_warmups": 1,
            "benchmark_repeats": REPEATS,
        },
        "verification": {
            "frequency_matches_counter": True,
            "frequency_bucket_count": len(chain_lengths),
            "frequency_max_chain": max(chain_lengths),
        },
        "frequencies": [
            {"process": process, "event_type": event_type, "count": count}
            for (process, event_type), count in frequency_rows
        ],
        "burst_windows": [asdict(window) for window in windows],
        "burst_lines": sorted(burst_lines),
        "signature_hits": [asdict(hit) for hit in hits],
        "benchmarks": benchmarks,
    }
    if args.answers:
        try:
            expected_burst, expected_signatures = load_answer_positions(args.answers)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"Ошибка чтения файла-ответа: {exc}")
        results["metrics"] = {
            "burst": line_metrics(burst_lines, expected_burst),
            "signature": line_metrics(signature_lines, expected_signatures),
            "all": line_metrics(burst_lines | signature_lines, expected_burst | expected_signatures),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    plot_benchmarks(benchmarks, args.out / "dz03_benchmark.png")
    print(f"ДЗ 3, вариант {args.variant}, строк {len(records)}, пар частот {len(frequencies)}")
    print(f"Окон всплеска: {len(windows)}, строк с сигнатурами: {len(signature_lines)}")
    if args.answers:
        metrics = results["metrics"]["all"]
        print(f"precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}")
    print(f"Результаты: {args.out}")


if __name__ == "__main__":
    main()
