"""Эксперимент по семантическому подбору на данных варианта."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from dz04.semantic_matching import (
    CosineSearch,
    LSHSearch,
    random_hyperplanes,
    recall_at_k,
)

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "data" / "generated"
K = 10
M_BITS = (4, 8, 12, 16)
M_SWEEP = 8
REPEATS = 5


def read_embeddings(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.reader(source)
        header = next(rows, [])
        if len(header) < 2 or header[0] != "id":
            raise ValueError(f"{path.name}: ожидается заголовок id и координаты")
        ids = []
        vectors = []
        for item, *coords in rows:
            if len(coords) != len(header) - 1:
                raise ValueError(f"{path.name}: неверное число координат у {item}")
            ids.append(item)
            vectors.append([float(value) for value in coords])
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(
            f"{path.name}: нужны непустые данные с уникальными идентификаторами"
        )
    return ids, np.asarray(vectors, dtype=float)


def benchmark(
    search: Callable[[np.ndarray, int], list[int]], queries: np.ndarray
) -> list[float]:
    for query in queries:
        search(query, K)
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        for query in queries:
            search(query, K)
        samples.append(1e6 * (time.perf_counter() - start) / len(queries))
    return samples


def calculate_relevance(
    exact_answers: list[list[int]],
    resume_ids: list[str],
    vacancy_ids: list[str],
    matches: dict[str, list[str]],
) -> dict:
    hits = []
    retrieved = []
    for resume_id, top_ids in zip(resume_ids, exact_answers):
        relevant = set(matches[resume_id])
        hits.append(sum(vacancy_ids[index] in relevant for index in top_ids))
        retrieved.append(len(top_ids))
    return {
        "cluster_hits": sum(hits),
        "retrieved": sum(retrieved),
        "precision": sum(hits) / sum(retrieved),
        "queries_with_all_relevant": sum(
            got == total for got, total in zip(hits, retrieved)
        ),
    }


def measure_lsh(
    exact: CosineSearch,
    planes: np.ndarray,
    queries: np.ndarray,
    exact_answers: list[list[int]],
) -> dict:
    start = time.perf_counter()
    lsh = LSHSearch(exact, planes)
    build_ms = 1e3 * (time.perf_counter() - start)
    samples = benchmark(lsh.search, queries)
    candidate_counts = [
        len(lsh.candidates(exact.unit_query(query))) for query in queries
    ]
    answers = [lsh.search(query, K) for query in queries]
    return {
        "m": len(planes),
        "build_ms": build_ms,
        "samples_us": samples,
        "median_us": statistics.median(samples),
        "recall": statistics.fmean(
            recall_at_k(ref, result) for ref, result in zip(exact_answers, answers)
        ),
        "mean_candidates": statistics.fmean(candidate_counts),
        "empty_queries": candidate_counts.count(0),
        "queries_with_fewer_than_k": sum(count < K for count in candidate_counts),
    }


def environment() -> dict[str, str]:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            hardware = subprocess.run(
                ["/usr/sbin/system_profiler", "SPHardwareDataType"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            ).stdout
        except (OSError, subprocess.TimeoutExpired):
            hardware = ""
        for line in hardware.splitlines():
            label, _, value = line.partition(":")
            if label.strip() in {"Chip", "Processor Name"} and value.strip():
                cpu = value.strip()
                break
    return {
        "cpu": cpu,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def run_experiment(data: Path, variant: int) -> dict:
    seed = 30 + variant
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["variant"] != variant
        or manifest["seed"] != seed
        or "embeddings" not in manifest["sets"]
    ):
        raise ValueError(
            "Паспорт данных не соответствует варианту или не содержит embeddings"
        )
    resume_ids, queries = read_embeddings(data / "embeddings_resumes.csv")
    vacancy_ids, vacancies = read_embeddings(data / "embeddings_vacancies.csv")
    ground_truth = json.loads(
        (data / "embeddings_ground_truth.json").read_text(encoding="utf-8")
    )
    planes = random_hyperplanes(max(M_BITS), vacancies.shape[1], random.Random(seed))

    exact = CosineSearch(vacancies)
    exact_samples = benchmark(exact.search, queries)
    exact_answers = [exact.search(query, K) for query in queries]
    exact_median = statistics.median(exact_samples)
    relevance = calculate_relevance(
        exact_answers, resume_ids, vacancy_ids, ground_truth["matches"]
    )
    lsh_results = [
        measure_lsh(exact, planes[:m], queries, exact_answers) for m in M_BITS
    ]

    n = len(vacancies)
    size_sweep = []
    for size in sorted({n // scale for scale in (16, 8, 4, 2)} - {0, n}):
        exact_prefix = CosineSearch(vacancies[:size])
        prefix_samples = benchmark(exact_prefix.search, queries)
        prefix_answers = [exact_prefix.search(query, K) for query in queries]
        size_sweep.append(
            {
                "n": size,
                "exact_samples_us": prefix_samples,
                "exact_median_us": statistics.median(prefix_samples),
                "lsh": measure_lsh(
                    exact_prefix, planes[:M_SWEEP], queries, prefix_answers
                ),
            }
        )
    size_sweep.append(
        {
            "n": n,
            "exact_samples_us": exact_samples,
            "exact_median_us": exact_median,
            "lsh": next(row for row in lsh_results if row["m"] == M_SWEEP),
        }
    )
    return {
        "variant": variant,
        "seed": seed,
        "queries": len(queries),
        "vacancies": n,
        "dimensions": vacancies.shape[1],
        "clusters": ground_truth["k"],
        "k": K,
        "warmups": 1,
        "repeats": REPEATS,
        "environment": environment(),
        "exact": {
            "samples_us": exact_samples,
            "median_us": exact_median,
            "recall": 1.0,
            "mean_candidates": float(n),
            "cluster_relevance": relevance,
        },
        "lsh": lsh_results,
        "size_sweep": size_sweep,
    }


def plot_results(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (tradeoff, scaling) = plt.subplots(
        1, 2, figsize=(10.5, 4.1), layout="constrained"
    )
    lsh = results["lsh"]
    tradeoff.plot(
        [row["recall"] for row in lsh],
        [row["median_us"] for row in lsh],
        "o-",
        color="#1d6e8b",
        label="LSH",
        zorder=2,
    )
    for row in lsh:
        tradeoff.annotate(
            f"m = {row['m']}",
            (row["recall"], row["median_us"]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
        )
    tradeoff.scatter(
        [1],
        [results["exact"]["median_us"]],
        color="#ad4923",
        label="Точный поиск",
        zorder=2,
    )
    full_size = f"{results['vacancies']:,}".replace(",", " ")
    tradeoff.set(
        xlabel=f"Recall@{K}",
        ylabel="Время запроса, мкс",
        yscale="log",
        title=f"Полная база (N = {full_size})",
    )
    tradeoff.margins(x=0.08)

    sweep = results["size_sweep"]
    sizes = [row["n"] for row in sweep]
    scaling.loglog(
        sizes,
        [row["exact_median_us"] for row in sweep],
        "o-",
        color="#ad4923",
        label="Точный поиск",
    )
    scaling.loglog(
        sizes,
        [row["lsh"]["median_us"] for row in sweep],
        "o-",
        color="#1d6e8b",
        label=f"LSH, m = {M_SWEEP}",
    )
    scaling.set(
        xlabel="Число вакансий N",
        ylabel="Время запроса, мкс",
        title="Рост времени с размером базы",
        xticks=sizes,
        xticklabels=sizes,
    )
    for ax in (tradeoff, scaling):
        ax.grid(True, which="major", alpha=0.25)
        ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", type=int, default=9, help="номер варианта (seed = 30 + вариант)"
    )
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA, help="каталог данных и паспорта"
    )
    parser.add_argument(
        "--out", type=Path, default=HERE / "reports", help="каталог результатов"
    )
    args = parser.parse_args()
    try:
        results = run_experiment(args.data, args.variant)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Ошибка входных данных: {error}\n")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(results, args.out / "dz04_search.png")

    exact = results["exact"]
    print(
        f"Вариант {args.variant}, seed={results['seed']}, "
        f"{results['queries']} резюме × {results['vacancies']} вакансий, "
        f"d={results['dimensions']}, k={K}"
    )
    print(
        f"Точный поиск: {exact['median_us']:.2f} мкс, "
        f"Precision@{K} по кластерам = {exact['cluster_relevance']['precision']:.4f}"
    )
    for row in results["lsh"]:
        print(
            f"LSH m={row['m']:>2}: {row['median_us']:7.2f} мкс, "
            f"Recall@{K} = {row['recall']:.4f}, кандидатов в среднем {row['mean_candidates']:.2f}"
        )
    print(f"Результаты: {args.out / 'results.json'}")
    print(f"График: {args.out / 'dz04_search.png'}")


if __name__ == "__main__":
    main()
