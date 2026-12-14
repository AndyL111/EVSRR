"""Repository-native real-data benchmark construction; no measurements on import."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'EVSR/detection'),str(ROOT/'EVSR/utils'),str(ROOT/'selective_reuse_precompute')]


def build(cfg_path,checkpoint_path,full=False,raw_root=None):
    if not torch.cuda.is_available():raise RuntimeError('BLOCKED: benchmark construction requires real CUDA')
    from easydict import EasyDict
    from al3d_utils.config_utils import cfg_from_yaml_file
    from al3d_det.datasets import build_dataloader
    from al3d_det.models import build_network,load_data_to_gpu
    from al3d_det.utils.evaluation_integrity import preflight_evaluation
    from al3d_det.utils.experiment_identity import load_checkpoint,fingerprint
    from al3d_det.utils.runtime_measurement import FullOnlinePipeline
    cfg=EasyDict();cfg_from_yaml_file(cfg_path,cfg)
    logger=SimpleNamespace(info=lambda *a,**kw:None)
    dataset,loader,_=build_dataloader(cfg.DATA_CONFIG,cfg.CLASS_NAMES,1,False,workers=0,training=False,logger=logger)
    detector=build_network(cfg.MODEL,len(cfg.CLASS_NAMES),dataset)
    detector.optimization_sha256=fingerprint(cfg.OPTIMIZATION)
    integrity=preflight_evaluation(detector,dataset,checkpoint_path)
    payload=torch.load(checkpoint_path,map_location='cpu');load_checkpoint(detector,payload,require_complete=True)
    detector.cuda().eval()
    modules={'Detection':detector,'EventEncoder':detector.event_backbone,'EventLSS':detector.event_lss}
    if detector.use_rscma:modules.update(ImageEncoder=detector.image_backbone,ImageLSS=detector.image_lss,RSCMA=detector.rs_cma)
    if hasattr(detector,'recovery_head'):modules['Recovery']=detector.recovery_head
    callback=detector
    if full:
        if not raw_root:raise ValueError('Full benchmark needs certified raw event inputs for online ERAFT')
        from generate_dsec_selective_reuse_priors import build_eraft,build_mmseg
        args=SimpleNamespace(eraft_root=str(ROOT/'E-RAFT'),eraft_device='cuda:0',
            eraft_checkpoint=str(ROOT/'E-RAFT/checkpoints/mvsec_20.tar'),mmseg_root=str(ROOT/'mmsegmentation-v0.12'),
            mmseg_device='cuda:0',mmseg_checkpoint=str(next((ROOT/'mmsegmentation').glob('*.pth'))),width=640,height=480)
        flow,device=build_eraft(args);segmentor,infer_segment=build_mmseg(args)
        callback=FullOnlinePipeline(detector,flow,device,segmentor,infer_segment)
        modules.update(ERAFT=flow,DeepLabV3Plus=segmentor)
    iterator=iter(loader)
    def group_factory():
        nonlocal iterator
        try:batch=next(iterator)
        except StopIteration:iterator=iter(loader);batch=next(iterator)
        if full:
            import pickle5 as pickle
            from al3d_det.datasets.dsec_left_right_voxel_npz import protocol_event_inputs,events_to_voxel_grid,raw_sequence_name_from_image_path
            sequence=str(batch['sequence_name'][0]);sample=int(batch['frame_id'][0])
            data=Path(cfg.DATA_CONFIG.DATA_PATH)/cfg.DATA_CONFIG.PROCESSED_DATA_TAG
            with (data/sequence/(sequence+'_interpolate_fov_bbox_lidar_check.pkl')).open('rb') as handle:infos=pickle.load(handle)
            matches=[i for i,info in enumerate(infos) if int(info['sample_idx'])==sample]
            if len(matches)!=1:raise ValueError('ambiguous benchmark history reference')
            info=infos[matches[0]];raw_sequence=raw_sequence_name_from_image_path(info['image']['image_0_path'])
            history,current,rows=protocol_event_inputs(Path(raw_root)/raw_sequence/'raw_events',infos,matches[0],dataset.motion_scale,dataset.time_slices)
            ref=rows[0]['reference_timestamp'];duration=100000*dataset.motion_scale//dataset.time_slices
            reference=events_to_voxel_grid(history,ref-duration,ref,480,640,15,normalize=True)
            targets=[events_to_voxel_grid(current,r['event_window_start'],r['event_window_end'],480,640,15,normalize=True) for r in rows]
        load_data_to_gpu(batch)
        queries=int(batch['batch_size']*batch['events'].shape[1])
        if not full:return batch,queries
        return dict(detector_batch=batch,history_image_path=str(data/info['image']['image_0_path']),
                    flow_history_voxel=reference,flow_current_voxels=targets),queries
    identity=dict(validated_checkpoint_sha256=integrity['checkpoint_sha256'],
                  query_manifest_sha256=integrity['query_manifest_sha256'],scope='Full' if full else 'Detection',
                  input_transfer_voxelization_and_LiDAR_projection='outside timer',
                  historical_image_file_decode='inside Full segmentation callback',batch_size=1)
    return callback,group_factory,modules,identity
