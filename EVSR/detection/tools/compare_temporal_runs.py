"""Reject per-method comparisons with different queries, GT, or protocol inputs."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IDENTITY = ('protocol', 'sequence_id', 'query_id')
MATCH = ('query_timestamp', 'reference_timestamp', 'gt_timestamp', 'gt_sha256',
         'event_window_start', 'event_window_end')


def read_run(paths, whitelist=None):
    result = {}
    for path in paths:
        with open(path, newline='') as handle:
            for row in csv.DictReader(handle):
                if row.get('inference_performed') != 'True' or row.get('record_kind') != 'successful_model_forward':
                    raise ValueError(f'{path}: metadata replay cannot certify a method comparison')
                if whitelist is not None and row['query_id'] not in whitelist:
                    continue
                key = tuple(row[field] for field in IDENTITY)
                value = tuple(row[field] for field in MATCH)
                if key in result and result[key] != value:
                    raise ValueError(f'{path}: conflicting duplicate/padded sample {key}')
                # DistributedSampler padding is removed only after identity agrees.
                result[key] = value
    if not result:
        raise ValueError('no successful model-forward records')
    if whitelist is not None and {key[2] for key in result} != whitelist:
        raise ValueError('run does not cover every query in the explicit common manifest')
    return result


def compare_runs(reference, candidate, whitelist=None):
    first, second = read_run(reference, whitelist), read_run(candidate, whitelist)
    if first.keys() != second.keys():
        raise ValueError(f'query-set mismatch: reference-only={len(first.keys() - second.keys())}, '
                         f'candidate-only={len(second.keys() - first.keys())}')
    for key in first:
        if first[key] != second[key]:
            raise ValueError(f'query/GT/reference/window mismatch: {key}')
    return len(first)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', nargs='+', required=True)
    parser.add_argument('--candidate', nargs='+', required=True)
    parser.add_argument('--common-queries')
    args = parser.parse_args()
    whitelist = None
    if args.common_queries:
        with open(args.common_queries) as handle:
            whitelist = {row['query_id'] for row in csv.DictReader(handle)}
    count = compare_runs(args.reference, args.candidate, whitelist)
    print(f'MATCH: {count} successful query/GT identities')
