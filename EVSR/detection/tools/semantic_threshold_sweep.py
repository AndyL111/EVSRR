"""Three fixed-weight MS1/TS10 evaluations, with a stdlib-only resource check."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parents[2]
THRESHOLDS = (0.25, 0.50, 0.75)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resource_check(data_root, checkpoint):
    """Check actual files without importing torch, unpickling, or loading data."""
    data_root = Path(data_root)
    missing = []
    sidecars = {}
    sequence_counts = {}
    for split in ('val',):
        split_file = data_root / ('detection_' + split + '_sample_new.txt')
        if not split_file.is_file():
            missing.append(str(split_file))
            continue
        sequences = [Path(line.strip()).stem for line in split_file.read_text().splitlines() if line.strip()]
        sequence_counts[split] = len(sequences)
        for sequence in sequences:
            folder = data_root / 'dsec_detection' / sequence
            for cache in ('voxel', 'selective_reuse_prior'):
                cache_dir = folder / cache / 'revision_v2'
                if cache=='selective_reuse_prior':cache_dir=cache_dir/'lidar'
                cache_dir=cache_dir/'ms1_ts10'
                if not cache_dir.is_dir() or not any(cache_dir.glob('*.npz')):
                    missing.append(str(cache_dir))
            timelines = sorted((folder / 'voxel/revision_v2/ms1_ts10').glob('*.temporal.json'))
            if not timelines:
                missing.append(str(folder / 'voxel/ms1_ts10/*.temporal.json'))
            for path in timelines:
                timeline = json.loads(path.read_text())
                if timeline['version'] != 3 or timeline['sensor_timestamp_basis'] != 'verified_acquisition':
                    missing.append('uncertified: ' + str(path))
                sidecars[str(path)] = sha256_file(path)
    for path in (
        PROJECT / 'E-RAFT/checkpoints/mvsec_20.tar',
        PROJECT / 'mmsegmentation/deeplabv3plus_r101-d8_512x1024_40k_cityscapes_20200605_094614-3769eecf.pth',
    ):
        if not path.is_file():
            missing.append(str(path))
    if checkpoint is None or not Path(checkpoint).is_file():
        missing.append('final corrected 50-epoch detector checkpoint: ' + str(checkpoint))
    return {'ready': not missing, 'missing': missing, 'sequence_counts': sequence_counts,
            'cache_contract_sha256': hashlib.sha256(json.dumps(sidecars, sort_keys=True).encode()).hexdigest()}


def collect_results(output):
    runs = {}
    metrics = {}
    for threshold in THRESHOLDS:
        folder = output / ('tau_%0.2f' % threshold)
        with (folder / 'semantic_reliability.rank0.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        keyed = {}
        for row in rows:
            key = (row['sequence_id'], int(row['query_timestamp']))
            if row['record_kind'] != 'successful_model_forward' or key in keyed:
                raise ValueError('expected one actual forward per query: ' + str(key))
            keyed[key] = row
        if not keyed:
            raise ValueError('no successful queries')
        runs[threshold] = keyed
        metrics[threshold] = json.loads((folder / 'metrics.json').read_text())
    reference = runs[0.50]
    for threshold, run in runs.items():
        if run.keys() != reference.keys():
            raise ValueError('query sets differ between thresholds')
        for key, row in run.items():
            for field in ('reference_timestamp', 'gt_sha256', 'input_identity_sha256',
                          'feature_reliability_sha256', 'geometry_sha256', 'feature_count'):
                if row[field] != reference[key][field]:
                    raise ValueError('threshold comparison changed inputs: ' + str((key, field)))

    ap_rows, auxiliary_rows = [], []
    for threshold in THRESHOLDS:
        rows = list(runs[threshold].values())
        cells = sum(int(r['feature_count']) for r in rows)
        pixel_cells = sum(int(r['pixel_count']) for r in rows)
        sem = sum(int(r['semantic_count']) for r in rows)
        joint = sum(int(r['joint_count']) for r in rows)
        metric = metrics[threshold]
        veh3d, vehbev = metric['Vehicle_3d/easy_R40'], metric['Vehicle_bev/easy_R40']
        ped3d, pedbev = metric['Pedestrian_3d/easy_R40'], metric['Pedestrian_bev/easy_R40']
        ap_rows.append([threshold, veh3d, vehbev, ped3d, pedbev, (veh3d + ped3d) / 2,
                        (vehbev + pedbev) / 2])
        auxiliary_rows.append([
            threshold, len(rows), sem / cells, joint / cells,
            sum(int(r['changed_semantic_vs_050']) for r in rows),
            sum(int(r['changed_joint_vs_050']) for r in rows),
            min(float(r['pixel_min']) for r in rows), max(float(r['pixel_max']) for r in rows),
            sum(int(r['pixel_intermediate_count']) for r in rows) / pixel_cells,
            min(float(r['feature_min']) for r in rows), max(float(r['feature_max']) for r in rows),
            sum(int(r['feature_intermediate_count']) for r in rows) / cells,
        ])
    # Fixed R_sem/geometry makes these per-query counts monotone; AP need not be.
    for key in reference:
        for field in ('semantic_count', 'joint_count'):
            counts = [int(runs[t][key][field]) for t in THRESHOLDS]
            if not counts[0] >= counts[1] >= counts[2]:
                raise ValueError('nonmonotone admission counts: ' + str(key))
    for name, headers, rows in [
        ('threshold_results.csv', ['threshold','VEH_AP3D','VEH_APBEV','PED_AP3D','PED_APBEV','mAP3D','mAPBEV'], ap_rows),
        ('threshold_auxiliary.csv', ['threshold','queries','semantic_rate','joint_rate','changed_semantic_vs_050',
         'changed_joint_vs_050','pixel_min','pixel_max','pixel_intermediate_fraction',
         'feature_min','feature_max','feature_intermediate_fraction'], auxiliary_rows),
    ]:
        with (output / name).open('x', newline='') as handle:
            writer = csv.writer(handle); writer.writerow(headers); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg_file', type=Path, default=TOOLS / 'cfgs/det_model_cfgs/dsec/CenterPointSelectiveReuse-dsec.yaml')
    parser.add_argument('--data_root', type=Path, default=Path('/data/libohao/DSEC-3DOD'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    args.cfg_file = args.cfg_file.resolve()
    args.data_root = args.data_root.resolve()
    args.output = args.output.resolve()
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    status = resource_check(args.data_root, args.checkpoint)
    (args.output / 'resource_status.json').write_text(json.dumps(status, indent=2))
    if args.check_only:
        print(json.dumps({'ready': status['ready'], 'missing_count': len(status['missing'])}))
        return
    if not status['ready']:
        raise RuntimeError('resources incomplete; see resource_status.json')

    # All deep-learning imports and model work are below the real resource check.
    sys.path.insert(0, str(TOOLS.parent))
    sys.path.insert(0, str(PROJECT / 'EVSR/utils'))
    os.chdir(str(TOOLS))
    import torch
    import numpy as np
    from al3d_utils import common_utils
    from al3d_utils.config_utils import cfg, cfg_from_yaml_file, log_config_to_file
    from al3d_det.datasets import build_dataloader
    from al3d_det.models import build_network
    from al3d_det.utils.semantic_reliability_audit import operator_source_hashes
    import eval_utils

    cfg_from_yaml_file(str(args.cfg_file), cfg)
    cfg.DATA_CONFIG.DATA_PATH = str(args.data_root)
    assert (cfg.DATA_CONFIG.MOTION_SCALE, cfg.DATA_CONFIG.TIME_SLICES) == (1, 10)
    assert cfg.MODEL.NAME == 'CenterPointSelectiveReuse'
    assert cfg.MODEL.SELECTIVE_REUSE.DEPTH_COVERAGE_THRESH == 0.2
    assert cfg.MODEL.SELECTIVE_REUSE.GEO_PRIOR_LAMBDA == 1.0
    np.random.seed(1024)
    logger = common_utils.create_logger(args.output / 'sweep.log', rank=0)
    dataset, loader, _ = build_dataloader(
        cfg.DATA_CONFIG, cfg.CLASS_NAMES, cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU,
        dist=False, workers=args.workers, logger=logger, training=False,
    )
    model = build_network(cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    checkpoint = torch.load(str(args.checkpoint), map_location='cpu')
    assert checkpoint['epoch'] == cfg.OPTIMIZATION.NUM_EPOCHS == 50
    protocol = checkpoint['semantic_reliability_protocol']
    assert protocol['source_sha256'] == operator_source_hashes()
    assert protocol['training_threshold'] == 0.50
    from al3d_det.utils.evaluation_integrity import preflight_evaluation
    from al3d_det.utils.experiment_identity import load_checkpoint,write_run_identity
    from al3d_det.utils.experiment_identity import fingerprint
    model.optimization_sha256=fingerprint(cfg.OPTIMIZATION)
    integrity=preflight_evaluation(model,dataset,args.checkpoint)
    load_checkpoint(model,checkpoint,require_complete=True)
    model.cuda().eval()
    manifest = {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha256_file(args.checkpoint),
                'cfg_sha256': sha256_file(args.cfg_file), 'cache_contract_sha256': status['cache_contract_sha256'],
                'thresholds': THRESHOLDS, 'MS': 1, 'TS': 10, 'metric': 'Easy KITTI R40',
                'semantic_reliability_protocol': protocol}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    for threshold in THRESHOLDS:
        cfg.MODEL.SELECTIVE_REUSE.SEMANTIC_RELIABILITY_THRESH = threshold
        model.semantic_painting.semantic_reliability_threshold = threshold
        result_dir = args.output / ('tau_%0.2f' % threshold)
        model.evaluation_identity_path=write_run_identity(result_dir,model,cfg,'fixed_checkpoint_threshold_evaluation',
            checkpoint=args.checkpoint,extra=dict(integrity,only_override='SEMANTIC_RELIABILITY_THRESH'))
        log_config_to_file(cfg, logger=logger)
        metrics = eval_utils.eval_one_epoch(
            cfg, model, loader, 50, logger, result_dir=result_dir, log_semantic_reliability=True,
        )
        (result_dir / 'metrics.json').write_text(json.dumps({key: float(value) for key, value in metrics.items()}, indent=2))
        current = resource_check(args.data_root, args.checkpoint)
        assert current['cache_contract_sha256'] == status['cache_contract_sha256']
        assert sha256_file(args.checkpoint) == manifest['checkpoint_sha256']
    collect_results(args.output)


if __name__ == '__main__':
    main()
