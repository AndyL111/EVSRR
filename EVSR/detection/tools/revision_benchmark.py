"""Opt-in measurement/profiling of a validated detector or full online group."""
import argparse
import importlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from al3d_det.utils.runtime_measurement import measure_cuda,profile_computation,DETECTION_SCOPE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--factory',help='optional module:function returning validated callback, group_factory, modules, identity')
    p.add_argument('--cfg');p.add_argument('--checkpoint');p.add_argument('--raw-root')
    p.add_argument('--scope',choices=['Detection','Full'],required=True)
    p.add_argument('--output',required=True);p.add_argument('--groups',type=int,default=100)
    p.add_argument('--warmup',type=int,default=10);p.add_argument('--precision',choices=['float32','float16'],default='float32')
    p.add_argument('--profile',action='store_true')
    args=p.parse_args()
    if args.factory:
        module,function=args.factory.split(':');callback,factory,modules,identity=getattr(importlib.import_module(module),function)()
    else:
        if not args.cfg or not args.checkpoint:raise ValueError('repository benchmark requires --cfg and --checkpoint')
        from revision_benchmark_factory import build
        callback,factory,modules,identity=build(args.cfg,args.checkpoint,args.scope=='Full',args.raw_root)
    if not identity.get('validated_checkpoint_sha256') or not identity.get('query_manifest_sha256'):
        raise ValueError('benchmark factory must return validated real checkpoint/query identity')
    scope=DETECTION_SCOPE if args.scope=='Detection' else ['DeepLab_once_per_reference','ERAFT_forward_and_backward_per_query']+DETECTION_SCOPE
    result=measure_cuda(callback,factory,args.groups,args.warmup,precision=args.precision,scope=scope)
    result['identity']=identity
    if args.profile:
        group,_=factory();result['computation']=profile_computation(callback,modules,group,scope)
    with Path(args.output).open('x') as handle:json.dump(result,handle,indent=2)


if __name__=='__main__':main()
