"""Execute original/fixed GT preparation without changing points or sensor data."""
import ast
import copy
import csv
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pickle5 as pickle

from al3d_det.datasets.dataset_dsec import DatasetTemplate
from al3d_det.datasets.dsec.dsec_dataset import DSECTrainingDataset


def audit_gt_partitions(out, data):
    path = out / 'baseline_source/EVSR/detection/al3d_det/datasets/dataset_dsec.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'prepare_data')
    scope = dict(DatasetTemplate.prepare_data.__globals__)
    exec(compile(ast.Module(body=[method]), str(path), 'exec'), scope)
    methods = {'before': scope['prepare_data'], 'after': DatasetTemplate.prepare_data}
    loader = DSECTrainingDataset.__new__(DSECTrainingDataset)
    loader.training = False
    loader.class_names = ['Vehicle', 'Pedestrian']
    # In evaluation, these stages transform points and do not filter GT.
    loader.point_feature_encoder = SimpleNamespace(forward=lambda value: value)
    loader.data_processor = SimpleNamespace(forward=lambda data_dict: data_dict)
    metadata, stats = {}, {}
    fields = ['loaded_gt_vehicle_count', 'loaded_gt_pedestrian_count', 'gt_tensor_partition_matches_selected_annotation']
    source = out / 'temporal_audit.csv'
    target = out / 'temporal_audit.with_gt.csv'
    with source.open() as handle, target.open('w', newline='') as dest:
        reader = csv.DictReader(handle)
        writer = csv.DictWriter(dest, fieldnames=reader.fieldnames + fields)
        writer.writeheader()
        key = lambda row: (row['phase'], row['protocol'], row['sequence_id'], row['source_index'])
        for identity, values in groupby(reader, key):
            phase, protocol, sequence, index = identity
            rows = list(values)
            if sequence not in metadata:
                p = data / sequence / f'{sequence}_interpolate_fov_bbox_lidar_check.pkl'
                with p.open('rb') as meta_handle:
                    metadata[sequence] = pickle.load(meta_handle)
            infos = metadata[sequence]
            annotations = [infos[int(row['gt_source_index'])]['annos'][int(row['gt_slot'])] for row in rows]
            boxes = np.concatenate([gt['gt_boxes_lidar'] for gt in annotations])
            prepared = methods[phase](loader, dict(
                gt_boxes=boxes, gt_names=np.concatenate([gt['name'] for gt in annotations]),
                gt_obj_ids=np.concatenate([gt['obj_ids'] for gt in annotations]),
                gt_len=np.cumsum([len(gt['name']) for gt in annotations])))
            stat = stats.setdefault((phase, protocol), dict(groups=0, affected_groups=0, mismatched_gt_slices=0,
                loaded_gt_vehicle_count=0, loaded_gt_pedestrian_count=0))
            stat['groups'] += 1
            affected = False
            for row, gt, actual in zip(rows, annotations, prepared['gt_boxes']):
                mask = np.array([name in loader.class_names for name in gt['name']], dtype=bool)
                expected = gt['gt_boxes_lidar'][mask]
                same = expected.shape[0] == actual.shape[0] and np.array_equal(expected[:, :7], actual[:, :7])
                vehicle = int(np.sum(actual[:, -1] == 1))
                pedestrian = int(np.sum(actual[:, -1] == 2))
                row.update(loaded_gt_vehicle_count=vehicle, loaded_gt_pedestrian_count=pedestrian,
                           gt_tensor_partition_matches_selected_annotation=same)
                writer.writerow(row)
                stat['mismatched_gt_slices'] += int(not same)
                stat['loaded_gt_vehicle_count'] += vehicle
                stat['loaded_gt_pedestrian_count'] += pedestrian
                affected = affected or not same
            stat['affected_groups'] += int(affected)
    target.replace(source)
    partitions = [dict(phase=phase, protocol=protocol, **values) for (phase, protocol), values in stats.items()]
    with (out / 'gt_partition_summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(partitions[0]))
        writer.writeheader()
        writer.writerows(partitions)
    summary_path = out / 'protocol_summary.csv'
    with summary_path.open() as handle:
        reader = csv.DictReader(handle)
        summaries = list(reader)
        summary_fields = reader.fieldnames + ['loaded_gt_vehicle_count', 'loaded_gt_pedestrian_count', 'mismatched_gt_slices']
    for row in summaries:
        stat = stats.get((row['phase'], row['protocol']), {})
        for field in summary_fields[-3:]:
            row[field] = stat.get(field, 0)
    with summary_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)
