"""ЛР 8. Распределение длин цепочек и замеры хеш-таблицы."""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import string
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from lab08.hash_table import HashTable, bad_hash, check_invariants, poly_hash

CAPACITY = 4096
HISTOGRAM_KEYS = 2000
ALPHAS = (0.10, 0.25, 0.40, 0.55, 0.65, 0.74)
N_PROBES = 5000
N_INSERTIONS = 1024
INSERT_BATCH = 32
REPEATS = 7
DICT_OPERATIONS = 2000

HASH_FUNCTIONS = {"poly_hash": poly_hash, "bad_hash": bad_hash}


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """Вернуть уникальные ключи в порядке генерации."""
    if length < 0 or n < 0 or n > len(string.ascii_lowercase) ** length:
        raise ValueError("Недопустимое число ключей заданной длины")
    keys: list[str] = []
    seen: set[str] = set()
    while len(keys) < n:
        key = "".join(rng.choices(string.ascii_lowercase, k=length))
        if key not in seen:
            keys.append(key)
            seen.add(key)
    return keys


def _delete_missing(table: HashTable[int], key: str) -> None:
    try:
        table.delete(key)
    except KeyError as exc:
        assert exc.args == (key,)
    else:
        raise AssertionError(f"Удаление отсутствующего ключа {key!r} обязано дать KeyError")


def verify_table(rng: random.Random) -> dict:
    """Сверить каждую операцию и полное состояние со словарём."""
    table = HashTable[int]()
    reference: dict[str, int] = {}
    marker = object()
    keys = random_keys(rng, 200)
    counters: Counter[str] = Counter()
    rehashes: list[tuple[int, int]] = []
    for _ in range(DICT_OPERATIONS):
        key, action = rng.choice(keys), rng.random()
        old_capacity = table.capacity
        if action < 0.5:
            counters["update" if key in reference else "insert"] += 1
            value = rng.randrange(1000)
            table.put(key, value)
            reference[key] = value
        elif action < 0.8:
            counters["get_hit" if key in reference else "get_miss"] += 1
            assert table.get(key, marker) == reference.get(key, marker)
        elif key in reference:
            counters["delete_hit"] += 1
            table.delete(key)
            del reference[key]
        else:
            counters["delete_miss"] += 1
            _delete_missing(table, key)
        assert len(table) == len(reference)
        assert dict(table.items()) == reference
        check_invariants(table)
        if table.capacity != old_capacity:
            assert table.capacity == 2 * old_capacity
            assert len(table) == 3 * old_capacity // 4 + 1
            rehashes.append((old_capacity, table.capacity))
    return {
        "operation_count": DICT_OPERATIONS,
        "operations": dict(counters),
        "rehashes": rehashes,
        "final_size": len(table),
        "final_capacity": table.capacity,
    }


def _filled_table(keys: list[str], hash_fn: Callable[[str], int]) -> HashTable[int]:
    table = HashTable[int](capacity=CAPACITY, hash_fn=hash_fn)
    for key in keys:
        table.put(key, 0)
    return table


def _chain_statistics(table: HashTable[int]) -> dict:
    lengths = table.chain_lengths()
    return {
        "empty_buckets": lengths.count(0),
        "occupied_buckets": table.capacity - lengths.count(0),
        "max_chain": max(lengths),
        "histogram": dict(sorted(Counter(lengths).items())),
    }


def load_pair_keys(data: Path, variant: int) -> list[str]:
    passport = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if passport.get("variant") != variant or passport.get("seed") != 30 + variant:
        raise ValueError(f"Паспорт данных не соответствует варианту {variant}")
    if "pairs" not in passport.get("sets", []):
        raise ValueError("В паспорте отсутствует набор pairs")
    keys: dict[str, None] = {}
    with (data / "pairs_keys.txt").open(encoding="utf-8") as source:
        for line in source:
            keys.setdefault(line.rstrip("\r\n"), None)
            if len(keys) == HISTOGRAM_KEYS:
                return list(keys)
    raise ValueError(f"Для опыта нужно {HISTOGRAM_KEYS} различных ключей")


def chain_length_experiment(keys: list[str]) -> dict:
    results = {}
    for name, hash_fn in HASH_FUNCTIONS.items():
        table = _filled_table(keys, hash_fn)
        check_invariants(table)
        results[name] = _chain_statistics(table)
    return {"capacity": CAPACITY, "n": len(keys), "alpha": len(keys) / CAPACITY, "hashes": results}


def _time_get(get_value: Callable[[str], object], probes: list[str]) -> float:
    started = time.perf_counter()
    for key in probes:
        get_value(key)
    return (time.perf_counter() - started) * 1e6 / len(probes)


def _time_insert(
    prepare: Callable[[], Callable[[str, int], None]], batches: list[list[str]],
) -> float:
    elapsed = 0.0
    for batch in batches:
        put = prepare()
        started = time.perf_counter()
        for key in batch:
            put(key, 1)
        elapsed += time.perf_counter() - started
    return elapsed * 1e6 / N_INSERTIONS


def _bench(sample: Callable[[], float]) -> dict:
    sample()
    measurements = [sample() for _ in range(REPEATS)]
    return {
        "median_us_per_op": statistics.median(measurements),
        "samples_us_per_op": measurements,
    }


def _measure_operations(
    get_value: Callable[[str], object],
    prepare_put: Callable[[], Callable[[str, int], None]],
    hits: list[str],
    misses: list[str],
    batches: list[list[str]],
) -> dict:
    return {
        "get_hit": _bench(lambda: _time_get(get_value, hits)),
        "get_miss": _bench(lambda: _time_get(get_value, misses)),
        "put_insert": _bench(lambda: _time_insert(prepare_put, batches)),
    }


def run_benchmarks(rng: random.Random) -> list[dict]:
    max_size = int(ALPHAS[-1] * CAPACITY)
    corpus = random_keys(rng, max_size + N_INSERTIONS)
    existing, fresh = corpus[:max_size], corpus[max_size:]
    misses = rng.choices(fresh, k=N_PROBES)
    batches = [fresh[i:i + INSERT_BATCH] for i in range(0, len(fresh), INSERT_BATCH)]
    results = []
    for alpha in ALPHAS:
        size = int(alpha * CAPACITY)
        # Серия вставляет новые ключи, удерживая таблицу ниже порога rehash.
        assert 4 * (size + INSERT_BATCH) <= 3 * CAPACITY
        keys = existing[:size]
        hits = rng.choices(keys, k=N_PROBES)
        measurements = {}
        chains = {}
        for name, hash_fn in HASH_FUNCTIONS.items():
            table = _filled_table(keys, hash_fn)
            chains[name] = _chain_statistics(table)
            measurements[name] = _measure_operations(
                table.get,
                lambda keys=keys, hash_fn=hash_fn: _filled_table(keys, hash_fn).put,
                hits, misses, batches,
            )
        reference = dict.fromkeys(keys, 0)
        measurements["dict"] = _measure_operations(
            reference.get, lambda reference=reference: reference.copy().__setitem__,
            hits, misses, batches,
        )
        results.append({
            "target_alpha": alpha,
            "alpha": size / CAPACITY,
            "n": size,
            "chains": chains,
            "implementations": measurements,
        })
    return results


def plot_results(distributions: dict, benchmarks: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    labels = {
        "poly_hash": "Полиномиальный хеш",
        "bad_hash": "Хеш по первому символу",
        "dict": "Встроенный dict",
    }
    colors = {"poly_hash": "#215D9C", "bad_hash": "#A44922", "dict": "#3A7464"}
    for (title, filename), distribution in distributions.items():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained")
        fig.suptitle(f"{title} при α = {distribution['alpha']:.3f}")
        for axis, (name, entry) in zip(axes, distribution["hashes"].items()):
            histogram = {int(length): count for length, count in entry["histogram"].items()}
            bar_width = max(0.85, max(histogram) / 100)
            axis.bar(histogram.keys(), histogram.values(), color=colors[name], width=bar_width)
            axis.set(
                title=labels[name], xlabel="Длина цепочки", ylabel="Количество бакетов",
                yscale="log",
            )
            if len(histogram) <= 2:
                axis.set_xticks(list(histogram))
            else:
                axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    fig.suptitle("Время операций при разных коэффициентах загрузки")
    alphas = [row["alpha"] for row in benchmarks]
    operations = {"get_hit": "Успешный get", "get_miss": "Неуспешный get", "put_insert": "Вставка put"}
    for axis, (operation, title) in zip(axes, operations.items()):
        for name, label in labels.items():
            values = [
                row["implementations"][name][operation]["median_us_per_op"]
                for row in benchmarks
            ]
            axis.semilogy(alphas, values, marker="o", color=colors[name], label=label)
        axis.set(title=title, xlabel="α нашей таблицы")
        axis.set_xticks(alphas, [f"{row['target_alpha']:.2f}" for row in benchmarks])
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Медиана, мкс/операция")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncols=3)
    fig.savefig(out / "lab08_alpha_time.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=int, required=True, help="номер варианта")
    parser.add_argument("--data", type=Path, help="каталог паспорта и pairs_keys.txt")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "reports")
    args = parser.parse_args()
    try:
        pair_keys = load_pair_keys(args.data, args.variant) if args.data else []
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    seed = 30 + args.variant
    rng = random.Random(seed)
    verification = verify_table(rng)
    print(f"ЛР 8, вариант {args.variant}, seed={seed}")
    print(f"Сверка с dict: {verification['operation_count']} операций, "
          f"изменения ёмкости {verification['rehashes']}")
    distribution = chain_length_experiment(random_keys(rng, HISTOGRAM_KEYS))
    course_distribution = chain_length_experiment(pair_keys) if pair_keys else None
    distributions = {("Случайные ключи", "lab08_chain_lengths.png"): distribution}
    if course_distribution:
        distributions[("Ключи user_XXXX", "lab08_pairs_chain_lengths.png")] = course_distribution
    for (title, _), entries in distributions.items():
        for name, entry in entries["hashes"].items():
            print(f"{title}, {name}: максимум цепочки {entry['max_chain']}, "
                  f"пусто {entry['empty_buckets']} из {entries['capacity']}")
    benchmarks = run_benchmarks(rng)
    print("Ниже — мкс/операция, в порядке get (успех), get (промах), put (вставка)")
    for row in benchmarks:
        for name, operations in row["implementations"].items():
            medians = [operation["median_us_per_op"] for operation in operations.values()]
            print(f"α={row['alpha']:.4f}  {name:9s}  "
                  f"{medians[0]:.4f}  {medians[1]:.4f}  {medians[2]:.4f}")
    results = {
        "variant": args.variant,
        "seed": seed,
        "environment": {"platform": platform.platform(), "python": platform.python_version()},
        "verification": verification,
        "chain_lengths": distribution,
        "course_chain_lengths": course_distribution,
        "settings": {
            "capacity": CAPACITY,
            "warmups": 1,
            "repeats": REPEATS,
            "get_probes": N_PROBES,
            "put_insertions": N_INSERTIONS,
            "put_batch_size": INSERT_BATCH,
        },
        "benchmark": benchmarks,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    plot_results(distributions, benchmarks, args.out)


if __name__ == "__main__":
    main()
