"""Opt-in CUDA measurement with explicit boundaries and real call counts."""
import copy
import time
import numpy as np
import torch

DETECTION_SCOPE=['current_event_encoding','history_event_splat_and_encoding','history_BGR_or_RGB_splat_and_encoding',
                 'semantic_and_geometry_prior','three_LSS','RSCMA','CenterHead','decode_and_NMS']


class CallLedger:
    def __init__(self,modules,record_scopes=False):
        self.calls={k:0 for k in modules};self.handles=[]
        self.scopes={k:[] for k in modules}
        self.unique_parameters={k:sum(p.numel() for p in v.parameters()) for k,v in modules.items()}
        for name,module in modules.items():
            if record_scopes:
                def before(m,args,name=name):
                    context=torch.autograd.profiler.record_function('EVSRR_MODULE::'+name)
                    context.__enter__();self.scopes[name].append(context)
                self.handles.append(module.register_forward_pre_hook(before))
            def hook(m,args,result,name=name):
                self.calls[name]+=1
                if self.scopes[name]:self.scopes[name].pop().__exit__(None,None,None)
            self.handles.append(module.register_forward_hook(hook))
    def close(self):
        for handle in self.handles:handle.remove()
        for stack in self.scopes.values():
            while stack:stack.pop().__exit__(None,None,None)


def measure_cuda(callback,group_factory,groups=100,warmup=10,batch_size=1,precision='float32',scope=None):
    if not torch.cuda.is_available():raise RuntimeError('BLOCKED: real CUDA event timing requires CUDA')
    if groups<1 or warmup<0:raise ValueError('invalid measurement counts')
    if precision not in ('float32','float16'):raise ValueError('unsupported precision')
    def run():
        # Data construction/transfers are outside the GPU event interval and declared.
        group,queries=group_factory()
        if queries<1:raise ValueError('no actual queries in measured group')
        torch.cuda.synchronize()
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        wall=time.perf_counter();start.record()
        with torch.no_grad(),torch.cuda.amp.autocast(enabled=precision=='float16'):callback(group)
        end.record();torch.cuda.synchronize()
        return start.elapsed_time(end),(time.perf_counter()-wall)*1000,queries
    for _ in range(warmup):run()
    measurements=[run() for _ in range(groups)]
    gpu=sum(m[0] for m in measurements);wall=sum(m[1] for m in measurements);queries=sum(m[2] for m in measurements)
    return dict(evidence_type='MEASURED_CUDA',device=torch.cuda.get_device_name(torch.cuda.current_device()),
                batch_size=batch_size,precision=precision,warmup_groups=warmup,measured_groups=groups,
                total_queries=queries,gpu_group_ms=[m[0] for m in measurements],
                gpu_ms_per_query=gpu/queries,wall_ms_per_query=wall/queries,FPS=1000*queries/wall,
                scope=scope or DETECTION_SCOPE,input_construction_and_transfer='excluded; reported separately by caller')


def profile_computation(callback,modules,group,scope):
    ledger=CallLedger(modules,record_scopes=True)
    unique={id(p):p.numel() for module in modules.values() for p in module.parameters()}
    activities=[torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():activities.append(torch.profiler.ProfilerActivity.CUDA)
    try:
        with torch.no_grad(),torch.profiler.profile(activities=activities,with_flops=True,record_shapes=True) as profile:
            callback(group)
        covered=sum(e.flops or 0 for e in profile.key_averages())
        def subtree_flops(event):
            return (event.flops or 0)+sum(subtree_flops(child) for child in event.cpu_children)
        module_flops={name:sum(subtree_flops(event) for event in profile.events()
                              if event.name=='EVSRR_MODULE::'+name) for name in modules}
    finally:ledger.close()
    return dict(scope=scope,unique_parameters=sum(unique.values()),module_parameters=ledger.unique_parameters,
                actual_module_calls=ledger.calls,profiler_covered_FLOPs=covered,
                module_covered_FLOPs=module_flops,
                module_FLOPs_aggregation='inclusive scopes; nested module rows overlap and must not be added',
                convention='one multiply plus add = 2 FLOPs; profiler counts only supported operators',
                uncovered=['scatter_add','scatter_min','QuickCumsum','voxel_indexing','custom_CUDA_NMS',
                           'unsupported_attention_or_normalization_operations'],complete_FLOPs=None)


class FullOnlinePipeline:
    """Real group pipeline: one segmentation, two ERAFT calls/query, then detection.

    The group supplies certified current/history detection voxels and 15-bin native
    ERAFT voxels, source image path, and verified projected LiDAR. Event voxelization
    and disk reads outside this boundary must be timed separately if reported.
    """
    def __init__(self,detector,flow,flow_device,segmentor,inference_segmentor,iterations=12):
        self.detector=detector;self.flow=flow;self.flow_device=flow_device
        self.segmentor=segmentor;self.inference_segmentor=inference_segmentor;self.iterations=iterations
    def __call__(self,group):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'selective_reuse_precompute'))
        from generate_dsec_selective_reuse_priors import infer_flow,infer_semantic
        batch=group['detector_batch']
        if batch['batch_size']!=1:raise ValueError('Full online pipeline currently supports explicit batch_size=1')
        shape=batch['events'].shape[-2:];device=batch['events'].device
        semantic=infer_semantic(self.segmentor,self.inference_segmentor,group['history_image_path'],shape)
        forwards=[];backwards=[];masks=[]
        for current in group['flow_current_voxels']:
            f,b,m=infer_flow(self.flow,self.flow_device,group['flow_history_voxel'],current,self.iterations,shape)
            forwards.append(f);backwards.append(b);masks.append(m)
        if len(forwards)!=batch['events'].shape[1]:raise ValueError('online flow/query count mismatch')
        batch['semantic_prior_t0']=torch.from_numpy(semantic)[None].to(device)
        for key,values in [('flow_fwd',forwards),('flow_bwd',backwards),('m_cons_pre_work',masks)]:
            batch[key]=torch.from_numpy(np.stack(values))[None].to(device)
        return self.detector(batch)
