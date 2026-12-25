"""Replay VLMEvalKit #2015 on archived HRBench4K outcomes, without model calls.

Run from a VLMEvalKit checkout with Python, numpy, pandas and pyarrow.
    python /path/to/replay_hrbench.py /tmp/hrbench --fetch
    python /path/to/replay_hrbench.py /tmp/hrbench
Use --fetch only for the initial data download (curl required). The second
command is offline. Repeat at fb1923f4 and 61506dbe to compare the reporters.

Outcomes: ARMS: Routing by Model Capabilities for Evolving Vision-Language
Model Pools, https://github.com/WangCan1178/arms/tree/ee5fc61f927289624e7b889a03ace0e413340cc7
Metadata: HR-Bench, https://huggingface.co/datasets/DreamMr/HR-Bench
Only the reporter is under test. Use ARMS' archived hits, no new answer extraction.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from math import isclose
from pathlib import Path
from runpy import run_path
from statistics import mean
import subprocess

import pandas as pd
import pyarrow.parquet as pq

ARMS = 'https://raw.githubusercontent.com/WangCan1178/arms/ee5fc61f927289624e7b889a03ace0e413340cc7/dataset/result/hrbench/gpt-5-mini.jsonl'
SOURCE = 'https://huggingface.co/datasets/DreamMr/HR-Bench/resolve/83b9013d6293b85dc507e87199ca52517536939c/hr_bench_4k.parquet'
PINS = {
    'gpt.jsonl': '19e5dda81ef917997baa270e72ea30b7ec881fe305bba02eae86bfc794e8e3f5',
    '0-4497.bin': 'f4b0c5e7fa2528faf22e8709b3d578bbc525e5a42d2a0221e3cb4b6730decc2f',
    '32381-32729.bin': '7624948cc811ae5f0830d88084f40414e9612c9fb28667b476852af7b37bc199',
    '430111520-430116870.bin': '6c4751d4d85213b0c56c3d75d28b54efa9258d114e759a80849319259da53149',
}


def inputs(folder, fetch):
    parts = {}
    for name, digest in PINS.items():
        path = folder / name
        if fetch and not path.exists():
            command = ['curl', '-q', '-fsSL', '--proto', '=https', '--max-time', '60']
            if name.endswith('.bin'):
                span = path.stem
                command += ['--range', span, '--max-filesize', '5600', f'{SOURCE}?download=true&part={span}']
            else:
                command += ['--max-filesize', '230000', ARMS]
            data = subprocess.check_output(command)
            assert sha256(data).hexdigest() == digest, name
            folder.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as file:
                file.write(data)
        parts[name] = path.read_bytes()
        assert sha256(parts[name]).hexdigest() == digest, name
    return parts


def load_rows(parts):
    # Only index, answer, category, cycle and the Parquet footer are needed.
    # Pad past omitted questions and options to preserve the category offsets.
    compact = (parts['0-4497.bin'].ljust(32381, b'\0')
               + parts['32381-32729.bin'] + parts['430111520-430116870.bin'])
    metadata = pq.ParquetFile(io.BytesIO(compact)).read(
        columns=['index', 'answer', 'category', 'cycle_category']).to_pylist()
    answers = [json.loads(line) for line in parts['gpt.jsonl'].splitlines()]
    by_id = {r['query_id']: r for r in answers}
    assert len(by_id) == len(answers) == len(metadata) == 800
    assert [r['index'] for r in metadata] == list(range(800))
    rows = []
    for item in metadata:
        record = by_id[f"hrbench4k:{item['index']}"]
        assert record['ground_truth'] == item['answer']
        assert record['question_type'] == item['category']
        assert record['label'] is (record['parsed_answer'] == item['answer'])
        rows.append((item['cycle_category'], item['category'], int(record['label'])))
    assert sum(hit for _, _, hit in rows) == 523
    assert Counter((c, t) for c, t, _ in rows) == {
        (c, t): 100 for c in range(4) for t in ('single', 'cross')}
    return rows


def check(report, rows, show=False):
    hits = defaultdict(list)
    for cycle, category, hit in rows:
        hits[cycle, category].append(hit)
        hits[cycle, 'all'].append(hit)
    expected = {key: mean(values) for key, values in hits.items()}
    groups = defaultdict(list)
    for (_, category), score in expected.items():
        groups[category].append(score)
    result = report(pd.DataFrame(rows, columns=['cycle_category', 'category', 'hit']))
    actual = {(cycle, category): score for cycle, category, score in result.itertuples(index=False)}
    assert len(result) == len(actual) == len(expected) + len(groups)
    assert all(isclose(actual[key], value) for key, value in expected.items())
    differences = []
    for category, values in sorted(groups.items()):
        observed, reference = actual['Average', category], mean(values)
        if show:
            print(f'{len(rows):3} {category:6s} reported {observed:.6f} reference {reference:.6f}')
        if not isclose(observed, reference):
            assert category != 'all' and len(values) < len(groups['all'])
            differences.append(category)
    return differences


def main():
    if not __debug__:
        raise RuntimeError("Use standard Python with assertions enabled.")
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    rows = load_rows(inputs(args.data, args.fetch))
    report = run_path('vlmeval/dataset/utils/hrbench.py')['report_acc_hrbench']
    assert not check(report, rows, show=True)
    check(report, rows[:10], show=True)
    misses = [i for i in range(1, len(rows) + 1) if check(report, rows[:i])]
    print('Mismatching prefixes by length:', misses)
    failures = 0
    for cell in sorted({row[:2] for row in rows}):
        subset = [row for row in rows if row[:2] != cell]
        assert len(subset) == 700
        failures += bool(check(report, subset))
    print(f'Mismatching leave-one-cell-out reports: {failures}/8')


if __name__ == '__main__':
    main()
