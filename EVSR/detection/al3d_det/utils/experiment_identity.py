"""Run and checkpoint identity. Unknown historical provenance is never inferred."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

MODEL_VERSION = 'evsrr_revision_v2'


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), 'rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def serializable(value):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def fingerprint(value):
    return hashlib.sha256(json.dumps(serializable(value), sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def structure_fingerprint(model):
    return fingerprint({k: [list(v.shape), str(v.dtype)] for k, v in model.state_dict().items()})


def model_config_identity(cfg):
    # Only declared inference-threshold overrides may reuse one trained checkpoint.
    import copy
    value = copy.deepcopy(serializable(cfg))
    value.get('SELECTIVE_REUSE', {}).pop('SEMANTIC_RELIABILITY_THRESH', None)
    return fingerprint(value)


def repository_identity(root):
    root = Path(root)
    def git(*args):
        try:
            return subprocess.check_output(['git', '-C', str(root)] + list(args), stderr=subprocess.DEVNULL).decode()
        except (OSError, subprocess.CalledProcessError):
            return 'UNVERIFIED'
    files = {}
    for folder in ('EVSR/detection/al3d_det', 'EVSR/detection/tools', 'EVSR/utils/al3d_utils', 'selective_reuse_precompute'):
        for path in sorted((root / folder).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.yaml', '.yml'):
                files[str(path.relative_to(root))] = sha256_file(path)
    return dict(commit=git('rev-parse', 'HEAD').strip(), dirty_diff=git('diff', 'HEAD', '--binary'),
                source_sha256=files, code_sha256=fingerprint(files))


def checkpoint_identity(model):
    source_root=Path(__file__).resolve().parents[1]
    relevant=[source_root/'models/centerpoint_selective_reuse.py',source_root/'models/modules/event_lss.py',
              source_root/'models/modules/lss_ops.py',source_root/'models/image_modules/mmdet_ffn.py']
    relevant+=sorted((source_root/'models/modules/selective_reuse').glob('*.py'))
    operator_sha=fingerprint({str(p.relative_to(source_root)):sha256_file(p) for p in relevant})
    return dict(model_version=getattr(model, 'model_version', MODEL_VERSION),
                structure_sha256=structure_fingerprint(model),
                model_config_sha256=model_config_identity(model.model_cfg),
                effective_model_config=serializable(model.model_cfg),
                input_contract=getattr(model,'input_contract',{}),
                auxiliary_weights=getattr(model,'auxiliary_weights',{}),
                operator_source_sha256=operator_sha,
                optimization_sha256=getattr(model,'optimization_sha256',None),
                run_identity=getattr(model, 'run_identity', None),
                transfer_incomplete=bool(getattr(model, 'transfer_incomplete', False)))


def load_checkpoint(model, checkpoint, mode='strict', require_identity=True,require_complete=False):
    """Validate the entire state before mutating any parameter."""
    if mode not in ('strict', 'transfer'):
        raise ValueError('load mode must be strict or explicit transfer')
    disk = checkpoint.get('model_state')
    if not isinstance(disk, dict):
        raise ValueError('checkpoint has no model_state')
    if disk and all(k.startswith('module.') for k in disk):
        disk = {k[7:]: v for k, v in disk.items()}
    current = model.state_dict()
    missing = sorted(set(current) - set(disk))
    extra = sorted(set(disk) - set(current))
    mismatch = sorted(k for k in set(current) & set(disk) if current[k].shape != disk[k].shape)
    loaded = sorted(k for k in set(current) & set(disk) if k not in mismatch)
    parameters=dict(model.named_parameters())
    coverage = sum(parameters[k].numel() for k in loaded if k in parameters) / max(sum(v.numel() for v in parameters.values()), 1)
    state_coverage=sum(current[k].numel() for k in loaded) / max(sum(v.numel() for v in current.values()),1)
    report = dict(mode=mode, loaded=loaded, missing=missing, unexpected=extra, shape_mismatch=mismatch,
                  initialized=sorted(set(current) - set(loaded)), parameter_coverage=coverage,
                  state_element_coverage=state_coverage,
                  newly_initialized_parameters=sorted(set(parameters)-set(loaded)))
    if mode == 'strict':
        if missing or extra or mismatch:
            raise ValueError('incompatible complete checkpoint: ' + json.dumps(report))
        identity = checkpoint.get('revision_identity')
        if require_identity:
            if not identity:
                raise ValueError('checkpoint lacks revision identity')
            if require_complete and (identity.get('transfer_incomplete') or not identity.get('training_complete')):
                raise ValueError('formal checkpoint is not a completed training run')
            expected = checkpoint_identity(model)
            for key in ('model_version', 'structure_sha256', 'model_config_sha256','input_contract','auxiliary_weights',
                        'operator_source_sha256','optimization_sha256'):
                if identity.get(key) != expected[key]:
                    raise ValueError('checkpoint identity mismatch: ' + key)
        model.load_state_dict(disk, strict=True)
        model.transfer_incomplete = bool((identity or {}).get('transfer_incomplete',False)) if require_identity else False
    else:
        model.load_state_dict({k: disk[k] for k in loaded}, strict=False)
        model.transfer_incomplete = True
    return report


def write_run_identity(directory, model, cfg, kind, checkpoint=None, extra=None):
    import torch
    root = Path(__file__).resolve().parents[4]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    run_id = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:12]
    splits = {}
    data_cfg = cfg.get('DATA_CONFIG', {})
    for split in ('train', 'val'):
        path = Path(data_cfg.get('DATA_PATH', '.')) / ('detection_' + split + '_sample_new.txt')
        if path.is_file():
            splits[str(path)] = sha256_file(path)
    record = dict(run_id=run_id, kind=kind, command=sys.argv, cwd=os.getcwd(),
                  repository=repository_identity(root), config=serializable(cfg), config_sha256=fingerprint(cfg),
                  model=checkpoint_identity(model) if model is not None else None, split_sha256=splits,
                  checkpoint=dict(path=str(checkpoint), sha256=sha256_file(checkpoint)) if checkpoint else None,
                  dataset_version=data_cfg.get('DATASET_VERSION', 'UNVERIFIED'),
                  input_contract={k: serializable(data_cfg.get(k)) for k in (
                      'INPUT_MODE', 'HISTORICAL_DEPTH_SOURCE', 'PRIOR_CACHE_VERSION', 'CALIBRATION_ROOT',
                      'MOTION_SCALE', 'TIME_SLICES', 'IMAGE_COLOR_ORDER')},
                  software=dict(python=sys.version, torch=torch.__version__, platform=platform.platform()),
                  gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                  seed=int(torch.initial_seed()), evaluator_version=MODEL_VERSION,
                  extra=serializable(extra or {}))
    path = directory / ('run_' + run_id + '.json')
    with path.open('x') as handle:
        json.dump(record, handle, indent=2)
    if model is not None:model.run_identity = dict(run_id=run_id, path=str(path), sha256=sha256_file(path))
    return path


def finalize_outputs(identity_path, outputs):
    identity_path = Path(identity_path)
    destination = identity_path.with_suffix('.outputs.json')
    with destination.open('x') as handle:
        json.dump({str(p): sha256_file(p) for p in outputs}, handle, indent=2)
    return destination
