import random
from collections import Counter

import pytest

from dz03.chained_hash_table import ChainedHashTable
from dz03.log_anomalies import (
    BurstWindow,
    SignatureHit,
    _event_key_hash,
    detect_bursts,
    event_frequencies,
    find_all,
    find_signatures,
    line_metrics,
    load_answer_positions,
    parse_log,
)


def _naive_bursts(records, types, window, threshold):
    windows = []
    lines = set()
    for event_type in types:
        starts = sorted({row[0] for row in records if row[2] == event_type})
        for start in starts:
            matching_lines = {
                line for line, (time, _, kind, _) in enumerate(records)
                if kind == event_type and start <= time < start + window
            }
            if len(matching_lines) > threshold:
                windows.append(BurstWindow(event_type, start, start + window, len(matching_lines)))
                lines.update(matching_lines)
    return windows, lines


def _naive_occurrences(text, pattern):
    if not pattern:
        return []
    positions = []
    position = text.find(pattern)
    while position != -1:
        positions.append(position)
        position = text.find(pattern, position + 1)
    return positions


def test_hash_table_preserves_colliding_keys_after_resize():
    table = ChainedHashTable[int, list[int]](lambda _: -3, capacity=2)
    for key in range(40):
        table.setdefault(key, []).append(key)
    for key in range(40):
        table.setdefault(key, []).append(-key)
    table.put(10, [2])
    assert len(table) == 40
    assert table.get(10) == [2]
    assert table.get(50) is None
    assert table.get(50, []) == []
    assert dict(table.items()) == {key: [2] if key == 10 else [key, -key] for key in range(40)}
    assert sum(table.chain_lengths()) == 40
    assert max(table.chain_lengths()) == 40
    assert len(table.chain_lengths()) == 64


def test_frequency_matches_counter_and_bucket_invariant():
    assert event_frequencies([]).items() == []
    rng = random.Random(39)
    records = [
        (float(line), f"процесс {rng.randrange(40)}", f"акт {rng.randrange(8)}", "")
        for line in range(1_500)
    ]
    records.extend([(1501.0, "ab", "c", ""), (1502.0, "a", "bc", "")])
    table = event_frequencies(records)
    assert dict(table.items()) == Counter((row[1], row[2]) for row in records)
    chain_lengths = table.chain_lengths()
    assert len(table) == sum(chain_lengths)
    assert all(
        _event_key_hash(key) % len(chain_lengths) == index
        for index, bucket in enumerate(table._buckets)
        for key, _ in bucket
    )


def test_burst_boundary_counts_all_duplicate_starts_and_excludes_end():
    records = [
        (0.0, "a", "login", ""),
        (0.0, "b", "login", ""),
        (8.0, "you", "logout", ""),
        (9.0, "a", "login", ""),
        (10.0, "a", "login", ""),
    ]
    assert detect_bursts([], ("login",), 10.0, 0) == ([], set())
    assert detect_bursts(records, ("login",), 10.0, 3) == ([], set())
    assert detect_bursts(records, ("login",), 10.0, 2) == (
        [BurstWindow("login", 0.0, 10.0, 3)], {0, 1, 3},
    )


def test_burst_matches_naive_with_overlapping_windows_and_multiple_types():
    rng = random.Random(39)
    types = ("login", "exec", "net_conn")
    for size in range(100):
        times = sorted(rng.randrange(50) for _ in range(size))
        records = [(time, "p", rng.choice((*types, "logout")), "") for time in times]
        window, threshold = rng.randint(1, 12), rng.randrange(6)
        assert detect_bursts(records, types, window, threshold) == _naive_bursts(
            records, types, window, threshold,
        )


def test_kmp_matches_find_on_unicode_periodic_and_random_inputs():
    assert find_all("aaaa", "aa") == [0, 1, 2]
    assert find_all("абабаба", "аба") == [0, 2, 4]
    assert find_all("a", "aaaa") == []
    assert find_all("", "a") == []
    assert find_all("a", "") == []
    rng = random.Random(39)
    for size in range(300):
        text = "".join(rng.choices("aäб", k=size % 100))
        pattern = "".join(rng.choices("aäб", k=rng.randrange(9)))
        assert find_all(text, pattern) == _naive_occurrences(text, pattern)


def test_signatures_use_only_details_and_keep_overlaps_and_line_numbers():
    records = [(0.0, "aba", "aba", "none"), (0.0, "p", "e", "ababa")]
    assert find_signatures(records, ("aba", "bab")) == [
        SignatureHit(1, "aba", 0), SignatureHit(1, "aba", 2), SignatureHit(1, "bab", 1),
    ]


def test_parse_log_accepts_generator_iso_and_numeric_times(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text(
        "timestamp;process;event_type;details\n"
        '0.5;systemd;boot;"semicolon; inside details"\n'
        "1970-01-01T04:00:01+04:00;sshd;login;details\n"
        "1970-01-01T00:00:02;sshd;login;again\n",
        encoding="utf-8",
    )
    assert parse_log(log) == [
        (0.5, "systemd", "boot", "semicolon; inside details"),
        (1.0, "sshd", "login", "details"),
        (2.0, "sshd", "login", "again"),
    ]


@pytest.mark.parametrize("line", ["-1;p;e;d", "nan;p;e;d", "inf;p;e;d", "1;p;e"])
def test_parse_log_reports_invalid_rows(tmp_path, line):
    log = tmp_path / "log.csv"
    log.write_text(f"timestamp;process;event_type;details\n0;p;e;d\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Строка 3"):
        parse_log(log)


def test_answer_ranges_and_precision_recall(tmp_path):
    path = tmp_path / "answers.json"
    path.write_text(
        '{"bursts":[{"start_index":2,"end_index":4}],"signatures":[{"indices":[6,7]}]}',
        encoding="utf-8",
    )
    assert load_answer_positions(path) == ({2, 3, 4}, {6, 7})
    assert line_metrics({1, 2, 3}, {2, 3, 4}) == {
        "tp": 2, "fp": 1, "fn": 1, "precision": 2 / 3, "recall": 2 / 3,
        "false_positive_lines": [1], "false_negative_lines": [4],
    }
    assert line_metrics(set(), {1})["precision"] == 0.0
    assert line_metrics({1}, set())["recall"] == 0.0
