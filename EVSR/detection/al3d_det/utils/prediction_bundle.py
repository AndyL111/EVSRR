"""Export actual detector outputs with their query and data identities."""
from pathlib import Path
import numpy as np
from .experiment_identity import fingerprint,serializable


def export_prediction_bundle(dataset,predictions,checkpoint_sha256,run_identity):
    records=[];cursor=0
    for info in dataset.infos:
        for step,gt in enumerate(info['seq_annos']):
            pred=predictions[cursor];row=dict(info['temporal_expected'][step]);cursor+=1
            for key in ('query_id','query_timestamp','reference_timestamp','gt_sha256'):
                if pred[key]!=row[key]:raise ValueError('prediction export query mismatch: '+key)
            # Input hashes refer to the exact unmodified cache tensor bytes.
            from .experiment_identity import sha256_file
            with np.load(str(info['event_paths'][step]),allow_pickle=False) as payload:
                event=dataset.resize_event_voxel(np.asarray(payload['voxel'],dtype=np.float32))
                event_hash=fingerprint(dict(shape=event.shape,
                                             tensor_sha256=__import__('hashlib').sha256(event.tobytes()).hexdigest()))
            boxes=[]
            supplied_difficulty='occluded' in gt and 'truncated' in gt and 'bbox' in gt
            for index,(name,box,obj) in enumerate(zip(gt['name'],gt['gt_boxes_lidar'],gt['obj_ids'])):
                if name not in ('Vehicle','Pedestrian'):continue
                moderate=None
                if supplied_difficulty:
                    bbox=gt['bbox'][index]
                    moderate=bool(gt['occluded'][index]<=1 and gt['truncated'][index]<=.3 and bbox[3]-bbox[1]>25)
                elif 'difficulty' in gt:
                    moderate=bool(0<=int(gt['difficulty'][index])<=1)
                boxes.append(dict(object_id=str(obj),**{'class':str(name)},box=np.asarray(box)[:7].tolist(),moderate=moderate))
            detections=[dict(**{'class':str(name)},box=np.asarray(box)[:7].tolist(),score=float(score))
                        for name,box,score in zip(pred['name'],pred['boxes_lidar'],pred['score']) if name in ('Vehicle','Pedestrian')]
            row.update(original_sequence=info['sequence_name'][:-3],subsequence=info['sequence_name'],
                       gt=boxes,predictions=detections,gt_sha256=fingerprint(boxes),event_sha256=event_hash,
                       difficulty_rule='KITTI_moderate_from_provided_GT' if all(g['moderate'] is not None for g in boxes) else 'UNVERIFIED',
                       image_info=serializable(info['image']),kitti_gt={k:serializable(np.asarray(gt[k])[np.isin(gt['name'],['Vehicle','Pedestrian'])]) for k in ('bbox','occluded','truncated') if k in gt},
                       synchronous_boundary=step==len(info['seq_annos'])-1,
                       event_cache_sha256=sha256_file(info['event_paths'][step]))
            records.append(serializable(row))
    if cursor!=len(predictions):raise ValueError('extra exported predictions')
    return dict(schema_version=2,evidence_type='REAL_PREDICTIONS',method='EVSRR',checkpoint_sha256=checkpoint_sha256,
                run_identity=serializable(run_identity),records=records)


def export_query_manifest(dataset):
    """Produce the full query/GT population independently of detector predictions."""
    from al3d_det.datasets.dsec_temporal_audit import load_cache_timeline
    empty=[]
    for info in dataset.infos:
        artifacts=list(info['event_paths'])
        if not dataset.strict_event_only:artifacts.append(info['history_event_path'])
        load_cache_timeline(info['temporal_manifest_path'],info['temporal_expected'],artifacts,
                            event_only=dataset.strict_event_only)
        for planned in info['temporal_expected']:
            row={k:planned[k] for k in ('query_id','query_timestamp','reference_timestamp','gt_sha256')}
            row.update(name=[],boxes_lidar=np.empty((0,7)),score=[]);empty.append(row)
    bundle=export_prediction_bundle(dataset,empty,None,None)
    records=bundle['records']
    if any(g['moderate'] is None for r in records for g in r['gt']):
        raise ValueError('NOT_EVALUATED: query manifest requires independent Moderate difficulty evidence')
    return dict(schema_version=2,evidence_type='REAL_QUERY_GT_MANIFEST',records=records,
                original_sequence_population=sorted({r['original_sequence'] for r in records}),
                population_sha256=fingerprint([(r['original_sequence'],r['query_id'],r['gt_sha256'],r['event_sha256']) for r in records]))
