"""Depth-only diagnostic sharing the production source and geometry operators."""
import numpy as np
import torch
from .historical_depth import load_historical_depth
from al3d_det.models.modules.selective_reuse import EventVerifiedCorrespondence,GatedGeometryPrior


def evaluate_depth_query(history_info,query_info,data_root,source_evidence,flow_fwd,flow_bwd,pre_mask,
                         query_gt_loader,source='lidar',require_verified=True):
    if int(history_info['time_stamp'])>=int(query_info['time_stamp']):raise ValueError('noncausal historical depth')
    shape=tuple(flow_fwd.shape[-2:])
    depth,valid,provenance=load_historical_depth(history_info,data_root,shape,source,source_evidence,
        require_verified,reference_timestamp=int(history_info['time_stamp']))
    device=flow_fwd.device
    depth=torch.from_numpy(depth)[None].to(device);valid=torch.from_numpy(valid)[None].to(device)
    correspondence=EventVerifiedCorrespondence(3)(flow_fwd,flow_bwd,pre_mask)['m_cons']
    shape_feature=(shape[0]//4,shape[1]//4)
    # Logits do not define this diagnostic's depth samples or accepted masks.
    logits=depth.new_zeros((1,59)+shape_feature)
    predictions={}
    with torch.no_grad():
        for name,verified in [('Unfiltered Depth Propagation',False),('Reliability-Gated Depth Propagation',True)]:
            geometry=GatedGeometryPrior([1.,60.,1.],coverage_thresh=.2,verify_geometry=verified)
            output=geometry(depth,valid,flow_fwd,correspondence,logits)
            predictions[name]=(output['depth_feat'].clone(),output['m_gate'][:,0].clone())
    # The callable is invoked only after predictions and all admission decisions exist.
    gt_depth,gt_valid=query_gt_loader(query_info)
    gt_depth=torch.as_tensor(gt_depth,device=device,dtype=depth.dtype)[None]
    gt_valid=torch.as_tensor(gt_valid,device=device).bool()[None]
    pooling=GatedGeometryPrior([1.,60.,1.])
    gt,coverage=pooling.min_pool(gt_depth,gt_valid,shape_feature);gt_mask=coverage>0
    result={}
    for name,(prediction,accepted) in predictions.items():
        overlap=accepted & gt_mask;error=prediction[overlap]-gt[overlap]
        result[name]=dict(accepted_grids=int(accepted.sum()),gt_valid_grids=int(gt_mask.sum()),
            evaluated_grids=int(overlap.sum()),sum_abs_error_m=float(error.abs().sum()),
            sum_squared_error_m2=float((error**2).sum()),
            MAE=float(error.abs().mean()) if error.numel() else None,
            RMSE=float(torch.sqrt((error**2).mean())) if error.numel() else None,
            Coverage=float(overlap.sum())/float(gt_mask.sum()) if gt_mask.any() else None)
    return dict(history_provenance=provenance,history_timestamp=int(history_info['time_stamp']),
                query_timestamp=int(query_info['time_stamp']),results=result,
                scope='depth-only diagnostic; current LiDAR is withheld GT, no detection AP')
