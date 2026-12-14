"""Formal evaluation preflight, distinct from explicitly synthetic engineering tests."""
import json
from pathlib import Path
from .experiment_identity import sha256_file, fingerprint, checkpoint_identity
from .prior_cache_contract import load_prior_cache


def validate_dataset(model,dataset):
    checked=[]
    auxiliary_weights=None
    for info_index,info in enumerate(dataset.infos):
        timeline=Path(info['temporal_manifest_path'])
        if not timeline.is_file():raise ValueError('missing query manifest: '+str(timeline))
        # Invoke the same loader validators without running the detector.
        from al3d_det.datasets.dsec_temporal_audit import load_cache_timeline
        artifacts=list(info['event_paths'])
        if not dataset.strict_event_only:artifacts.append(info['history_event_path'])
        if dataset.use_right_event:artifacts+=list(info['right_event_paths'])
        rows=load_cache_timeline(timeline,info['temporal_expected'],artifacts,event_only=dataset.strict_event_only)
        import numpy as np
        native_shape=tuple(map(int,info['image']['image_shape_0'][:2]))
        for event_path in info['event_paths']:
            with np.load(str(event_path),allow_pickle=False) as payload:
                tensor=payload['voxel']
                if tensor.shape!=(5,)+native_shape or not np.isfinite(tensor).all():
                    raise ValueError('event tensor shape/values disagree with sensor calibration: '+str(event_path))
        item=dict(sequence=info['sequence_name'],manifest=str(timeline),manifest_sha256=sha256_file(timeline),
                  queries=[r['query_id'] for r in rows])
        if not dataset.strict_event_only:
            prior,meta=load_prior_cache(info['prior_path'],expected=dict(cache_version='revision_v2',
                source_type=dataset.dataset_cfg.HISTORICAL_DEPTH_SOURCE,reference_timestamp=int(info['time_stamp']),
                motion_scale=dataset.motion_scale,time_slices=dataset.time_slices,
                path=str((Path(dataset.data_path)/info['lidar_path']).resolve())))
            historical_image=Path(dataset.data_path)/info['image']['image_0_path']
            if str(historical_image.resolve())!=meta['semantic_image']['path']:
                raise ValueError('historical semantic image reference mismatch')
            image=info['image']
            if fingerprint(dict(transform=np.asarray(image['image_0_extrinsic']),intrinsic=np.asarray(image['image_0_intrinsic'])[:3,:3]))!=meta['calibration_sha256']:
                raise ValueError('Dataset/prior projection calibration mismatch')
            item.update(prior=str(info['prior_path']),prior_sha256=sha256_file(info['prior_path']))
            if auxiliary_weights is not None and auxiliary_weights!=meta['auxiliary_weights']:
                raise ValueError('mixed auxiliary pretrained weights within one dataset')
            auxiliary_weights=meta['auxiliary_weights']
        if dataset.use_right_event:
            dataset.get_right_events(info_index,(
                int(info['image']['image_shape_0'][0]*dataset.event_scale),
                int(info['image']['image_shape_0'][1]*dataset.event_scale)))
        checked.append(item)
    if not checked:raise ValueError('empty evaluation dataset')
    model.auxiliary_weights=auxiliary_weights or {}
    return dict(status='VALIDATED_INPUTS_ONLY',query_manifest_sha256=fingerprint(checked),inputs=checked,
                auxiliary_weights=auxiliary_weights or {})


def preflight_evaluation(model,dataset,checkpoint_path):
    if not checkpoint_path or not Path(checkpoint_path).is_file():raise FileNotFoundError('formal evaluation requires checkpoint')
    if getattr(model,'transfer_incomplete',False):raise ValueError('transfer-initialized model is not a completed evaluation checkpoint')
    if getattr(model,'model_version',None)!='evsrr_revision_v2':raise ValueError('formal revised evaluation requires revision_v2')
    for info in dataset.infos:
        for gt in info['seq_annos']:
            if len(gt['name']) and not all(k in gt for k in ('bbox','occluded','truncated')):
                raise ValueError('NOT_EVALUATED: original difficulty evidence (bbox/occluded/truncated) is required')
    result=validate_dataset(model,dataset)
    return dict(result,checkpoint_sha256=sha256_file(checkpoint_path),model=checkpoint_identity(model))
