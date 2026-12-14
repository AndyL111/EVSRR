"""Replay real DSEC metadata through before/after loader methods; never invent inference.

Run from the repository root with the detection environment. Data is read-only.
The baseline is the immutable source snapshot captured before the repair.
"""
import argparse
import ast
from collections import Counter
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pickle5 as pickle

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'EVSR' / 'detection'))
sys.path.insert(0, str(ROOT / 'EVSR' / 'utils'))
from al3d_det.datasets.dsec.dsec_dataset import DSECTrainingDataset
from al3d_det.datasets.dsec_protocol import temporal_group, annotation_sha256
from al3d_det.datasets.dsec_temporal_audit import file_sha256

PROTOCOLS = [(1, 10), (2, 10), (2, 20), (3, 15), (4, 10), (4, 20)]
DATASET = Path('EVSR/detection/al3d_det/datasets/dsec/dsec_dataset.py')
PROTOCOL = Path('EVSR/detection/al3d_det/datasets/dsec_protocol.py')


def write_csv(path, rows, fields=None):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def baseline_method(snapshot):
    spec = importlib.util.spec_from_file_location('baseline_protocol', str(snapshot / PROTOCOL))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tree = ast.parse((snapshot / DATASET).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'init_infos')
    # Execute the original function itself; omit imports of optional CUDA stacks.
    source = ast.Module(body=[method])
    scope = dict(os=__import__('os'), copy=copy, np=np, pickle=pickle,
                 protocol_name=module.protocol_name, annotation_indices=module.annotation_indices)
    exec(compile(source, str(snapshot / DATASET), 'exec'), scope)
    return scope['init_infos']


def counts(annotation):
    names = Counter(annotation['name'].tolist())
    return int(names['Vehicle']), int(names['Pedestrian'])


def metadata_time(infos, index, slot):
    start = int(infos[index]['time_stamp'])
    return start if slot == 0 else start + (int(infos[index + 1]['time_stamp']) - start) * slot // 10


def run(args):
    out, data = Path(args.output), Path(args.data)
    out.mkdir(parents=True, exist_ok=True)
    split = data.parent / 'detection_val_sample_new.txt'
    names = [Path(line).stem for line in split.read_text().splitlines() if line.strip()]
    metadata, inventory, alignment, raw_inventory, object_evidence = {}, [], [], [], []
    for name in names:
        path = data / name / f'{name}_interpolate_fov_bbox_lidar_check.pkl'
        with path.open('rb') as handle:
            infos = pickle.load(handle)
        metadata[name] = infos
        raw_path = data / name / f'{name}_fov_bbox_lidar_check.pkl'
        raw = pickle.load(raw_path.open('rb'))
        equal = [annotation_sha256(info['annos'][0]) == annotation_sha256(original['annos'])
                 for info, original in zip(infos, raw)]
        origin = dict(sequence_id=name, slot_zero_matched_objects=0, slot_zero_equal_raw_boxes=0,
                      unmatched_slot_zero_objects=0, affine_position_checks=0, affine_position_matches=0)
        for index, (info, original) in enumerate(zip(infos, raw)):
            gt = original['annos']
            lookup = {obj: j for j, obj in enumerate(gt['obj_ids'])}
            for j, obj in enumerate(info['annos'][0]['obj_ids']):
                if obj not in lookup:
                    origin['unmatched_slot_zero_objects'] += 1
                    continue
                origin['slot_zero_matched_objects'] += 1
                origin['slot_zero_equal_raw_boxes'] += int(np.allclose(
                    info['annos'][0]['gt_boxes_lidar'][j, :7], gt['gt_boxes_lidar'][lookup[obj], :7], rtol=0, atol=1e-6))
            if index + 1 < len(raw) and len(info['annos']) == 10:
                next_gt = raw[index + 1]['annos']
                next_lookup = {obj: j for j, obj in enumerate(next_gt['obj_ids'])}
                for slot, annotation in enumerate(info['annos']):
                    for j, obj in enumerate(annotation['obj_ids']):
                        if obj in lookup and obj in next_lookup:
                            expected = (gt['gt_boxes_lidar'][lookup[obj], :3] * (1 - slot / 10) +
                                        next_gt['gt_boxes_lidar'][next_lookup[obj], :3] * (slot / 10))
                            origin['affine_position_checks'] += 1
                            origin['affine_position_matches'] += int(np.allclose(
                                annotation['gt_boxes_lidar'][j, :3], expected, rtol=0, atol=1e-6))
        object_evidence.append(origin)
        alignment.append(dict(sequence_id=name, frames=len(infos), slot_zero_equals_raw=sum(equal),
                              nonempty_frames=sum(bool(len(v['annos'][0]['name'])) for v in infos),
                              dense_slots=sorted(set(len(v['annos']) for v in infos))))
        inventory.append(dict(sequence_id=name, metadata_path=str(path), metadata_sha256=file_sha256(path),
                              frames=len(infos), protocol_cache_directories=sum(
                                  (data / name / 'voxel' / f'ms{ms}_ts{ts}').exists() for ms, ts in PROTOCOLS),
                              prior_directory_exists=(data / name / 'selective_reuse_prior').exists(),
                              sensor_timestamps_exist=(data / name / 'sensor_timestamps.json').exists()))
        for info in infos:
            event_name = Path(info['image']['event_0_path']).name
            event_path = data / name / 'raw_events' / event_name
            if event_path.exists():
                events = np.load(str(event_path), mmap_mode='r')
                raw_inventory.append(dict(sequence_id=name, path=str(event_path), events=len(events),
                    first_local_event_timestamp=int(events[0, 0]), last_local_event_timestamp=int(events[-1, 0]),
                    absolute_time_sidecar_exists=event_path.with_suffix('.temporal.json').exists(),
                    extent_check='first_and_last_only_no_absolute_origin'))
    write_csv(out / 'asset_inventory.csv', inventory)
    write_csv(out / 'gt_alignment_evidence.csv', alignment)
    write_csv(out / 'gt_origin_object_evidence.csv', object_evidence)
    write_csv(out / 'raw_event_inventory.csv', raw_inventory)
    before = baseline_method(out / 'baseline_source')
    summaries, records, query_maps, probes = [], [], {}, []
    for phase, method in [('before', before), ('after', DSECTrainingDataset.init_infos)]:
        for ms, ts in PROTOCOLS:
            protocol = f'ms{ms}_ts{ts}'
            loader = DSECTrainingDataset.__new__(DSECTrainingDataset)
            loader.infos = []
            loader.sample_sequence_list = names
            loader.motion_scale, loader.time_slices = ms, ts
            loader.data_path, loader.root_path = str(data), str(data.parent)
            loader.dataset_cfg = SimpleNamespace(SAMPLED_INTERVAL={'test': 1})
            loader.training = False
            loader.logger = SimpleNamespace(info=lambda *args: None)
            error = ''
            try:
                method(loader)
            except ValueError as exc:
                error = str(exc)
            group_rows, group_times, seen = [], [], Counter()
            ref_times = {}
            for info in loader.infos:
                sequence = info['sequence_name']
                infos = metadata[sequence]
                # sample_idx is checked against the true list index, not assumed.
                index = next(i for i, v in enumerate(infos) if v['sample_idx'] == info['sample_idx'])
                t0 = int(info['time_stamp'])
                ref_times.setdefault(sequence, []).append(t0)
                if phase == 'after':
                    timeline = info['temporal_expected']
                else:
                    timeline = []
                    for step in range(1, ts + 1):
                        endpoint = step * (10 * ms // ts)
                        interval, slot = divmod(endpoint, 10)
                        gt_interval, gt_slot = divmod(endpoint - 1, 10)
                        query = metadata_time(infos, index + interval, slot)
                        gt_time = metadata_time(infos, index + gt_interval, gt_slot)
                        previous = t0 if step == 1 else timeline[-1]['query_timestamp']
                        timeline.append(dict(protocol=protocol, sequence_id=sequence, source_index=index,
                            reference_sample_idx=int(info['sample_idx']), step=step,
                            query_id=f'{sequence}:{index + interval}:{slot}', query_timestamp=query,
                            reference_timestamp=t0, rgb_timestamp=t0, lidar_timestamp=t0, disparity_timestamp=t0,
                            event_window_start=previous, event_window_end=query,
                            gt_timestamp=gt_time, gt_source_index=index + gt_interval, gt_slot=gt_slot,
                            history_age_us=query - t0, gt_sha256=annotation_sha256(info['seq_annos'][step - 1]),
                            timestamp_basis='requested_metadata_grid;cache_absolute_time_unavailable'))
                for row, gt in zip(timeline, info['seq_annos']):
                    row = dict(row)
                    vehicle, pedestrian = counts(gt)
                    row.update(phase=phase, record_kind='metadata_loader_replay', inference_performed=False,
                               method='EVSRR', rgb_timestamp_basis='shared_frame_metadata_unverified',
                               lidar_timestamp_basis='shared_frame_metadata_unverified',
                               gt_timestamp_basis='reconstructed_left_closed_interpolation',
                               history_event_start='', history_event_end='', history_event_min_timestamp='',
                               history_event_max_timestamp='', event_min_timestamp='', event_max_timestamp='',
                               event_window_basis='requested_bounds_not_observed_cache_bounds',
                               history_raw_event_path=str(data / sequence / 'raw_events' / Path(info['image']['event_0_path']).name),
                               rgb_path=str(data / info['image']['image_0_path']), lidar_path=str(data / info['lidar_path']),
                               current_event_cache_path=str(info['event_paths'][row['step'] - 1]),
                               gt_vehicle_count=vehicle, gt_pedestrian_count=pedestrian,
                               query_gt_delta_us=row['query_timestamp'] - row['gt_timestamp'],
                               causal_status='UNVERIFIED_MISSING_ABSOLUTE_EVENT_AND_SENSOR_TIMES',
                               event_window_nominal_us=100000 * ms // ts)
                    group_rows.append(row)
                    seen[row['query_id']] += 1
                if phase == 'after' and not any(v['protocol'] == protocol for v in probes):
                    loader.use_right_event = False
                    try:
                        loader.get_events(0, [0])
                    except (ValueError, FileNotFoundError) as exc:
                        probes.append(dict(protocol=protocol, stage='real_get_events', status='BLOCKED', error=str(exc)))
            if phase == 'after':
                query_maps[protocol] = {v['query_id']: v for v in group_rows}
            ages = [v['history_age_us'] for v in group_rows]
            windows = [v['event_window_end'] - v['event_window_start'] for v in group_rows]
            deltas = [b - a for values in ref_times.values() for a, b in zip(values, values[1:])]
            summaries.append(dict(phase=phase, protocol=protocol, MS=ms, TS=ts,
                event_window_nominal_us=100000 * ms // ts,
                requested_window_min_us=min(windows) if windows else '',
                requested_window_max_us=max(windows) if windows else '',
                requested_window_mean_us=float(np.mean(windows)) if windows else '',
                history_age_min_us=min(ages) if ages else '', history_age_max_us=max(ages) if ages else '',
                history_age_mean_us=float(np.mean(ages)) if ages else '',
                reference_update_min_us=min(deltas) if deltas else '',
                reference_update_max_us=max(deltas) if deltas else '',
                reference_update_mean_us=float(np.mean(deltas)) if deltas else '',
                reference_groups=len(loader.infos), query_count=len(group_rows), unique_query_count=len(seen),
                duplicate_query_rows=sum(v - 1 for v in seen.values()),
                vehicle_gt_count=sum(v['gt_vehicle_count'] for v in group_rows),
                pedestrian_gt_count=sum(v['gt_pedestrian_count'] for v in group_rows),
                query_gt_mismatch_count=sum(v['query_gt_delta_us'] != 0 for v in group_rows),
                actual_inference_query_count=0, verified_causal_query_count=0,
                status='REJECTED_UNSUPPORTED' if error else 'METADATA_REPLAY_ONLY_INFERENCE_BLOCKED',
                error=error))
            records.extend(group_rows)
    write_csv(out / 'temporal_audit.csv', records)
    shared = set.intersection(*(set(mapping) for mapping in query_maps.values()))
    common_rows = []
    for key in sorted(shared):
        rows = [mapping[key] for mapping in query_maps.values()]
        identity = {(v['query_timestamp'], v['gt_timestamp'], v['gt_sha256']) for v in rows}
        if len(identity) != 1:
            raise ValueError(f'cross-protocol GT mismatch: {key}')
        v = rows[0]
        common_rows.append({k: v[k] for k in ['query_id', 'sequence_id', 'query_timestamp', 'gt_timestamp',
                                             'gt_sha256', 'gt_vehicle_count', 'gt_pedestrian_count']})
    write_csv(out / 'common_queries.csv', common_rows)
    for row in summaries:
        row['cross_protocol_common_queries'] = len(common_rows) if row['phase'] == 'after' else ''
        row['method_comparison_status'] = 'UNVERIFIED_NO_METHOD_PREDICTIONS'
    write_csv(out / 'protocol_summary.csv', summaries)
    write_csv(out / 'runtime_probes.csv', list({v['protocol']: v for v in probes}.values()))
    status = dict(validation_sequences=len(names), data_root=str(data), split=str(split), split_sha256=file_sha256(split),
                  actual_model_inference_performed=False, metadata_rows=len(records),
                  corrected_common_queries=len(common_rows), alignment_frames=sum(v['frames'] for v in alignment),
                  alignment_slot_zero_matches=sum(v['slot_zero_equals_raw'] for v in alignment),
                  nonempty_alignment_frames=sum(v['nonempty_frames'] for v in alignment),
                  raw_arrays_with_relative_timestamps=len(raw_inventory),
                  raw_arrays_with_absolute_time_sidecar=sum(v['absolute_time_sidecar_exists'] for v in raw_inventory),
                  unavailable=['EVSRR detector checkpoint', 'six protocol left-event caches', 'selective reuse priors',
                               'independent sensor acquisition timestamps', 'absolute raw-event origin metadata',
                               'original per-method predictions and logs'])
    (out / 'audit_status.json').write_text(json.dumps(status, indent=2) + '\n')
    from audit_gt_partitions import audit_gt_partitions
    audit_gt_partitions(out, data)
    print(json.dumps(status, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='/data/libohao/DSEC-3DOD/dsec_detection')
    parser.add_argument('--output', default=str(ROOT / 'output/ms_ts_temporal_audit'))
    run(parser.parse_args())
