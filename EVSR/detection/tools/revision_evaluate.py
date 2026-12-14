"""Offline real-prediction evaluation entry; task implementation does not execute it."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from al3d_det.utils.revision_evaluation import (load_bundle,matched_causal_queries,standard_age_ap,
    attach_verified_targets,newly_visible_metrics,paired_bootstrap,load_review_manifest)
from al3d_det.utils.experiment_identity import sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['matched','age','newly-visible','bootstrap'])
    p.add_argument('--predictions',nargs='+',required=True,help='method=versioned_prediction_bundle.json')
    p.add_argument('--verified-targets')
    p.add_argument('--age-edges-ms',nargs='+',type=float,default=[0,50,100,150,200,250,300,350,400])
    p.add_argument('--ours',default='EVSRR');p.add_argument('--baseline',nargs='+')
    p.add_argument('--iterations',type=int,default=100000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--score-threshold',type=float)
    p.add_argument('--history-independent-method',nargs='*',default=[])
    p.add_argument('--output',required=True)
    args=p.parse_args()
    paths=dict(v.split('=',1) for v in args.predictions)
    bundles={name:load_bundle(path) for name,path in paths.items()}
    if args.action=='matched':
        result=matched_causal_queries(bundles,history_independent_methods=args.history_independent_method)
    elif args.action=='age':
        result={name:standard_age_ap(bundle['records'],args.age_edges_ms) for name,bundle in bundles.items()}
    else:
        if not args.verified_targets:raise ValueError('manual prediction-independent verified targets required')
        verified=load_review_manifest(args.verified_targets,next(iter(bundles.values()))['records'])
        records={name:attach_verified_targets(b['records'],verified) for name,b in bundles.items()}
        if args.action=='newly-visible':
            result={name:newly_visible_metrics(rows,args.score_threshold) for name,rows in records.items()}
        else:
            if args.score_threshold is not None:raise ValueError('bootstrap AP requires full PR curves, not fixed-confidence recall mode')
            if not args.baseline:raise ValueError('paired bootstrap requires named baseline methods')
            result=paired_bootstrap(records,args.ours,args.baseline,args.iterations,args.seed)
    output=dict(evidence_type='REAL_PREDICTION_EVALUATION',action=args.action,
                inputs={name:dict(path=path,sha256=sha256_file(path)) for name,path in paths.items()},
                verified_targets_sha256=sha256_file(args.verified_targets) if args.verified_targets else None,
                AP_definition='existing_DSEC_KITTI_AP_R40' if args.action=='age' else 'all_point_interpolated_PR',
                Recall_definition='maximum recall over complete PR curve' if args.score_threshold is None else 'fixed threshold '+str(args.score_threshold),result=result)
    with Path(args.output).open('x') as handle:json.dump(output,handle,indent=2,allow_nan=False)


if __name__=='__main__':main()
