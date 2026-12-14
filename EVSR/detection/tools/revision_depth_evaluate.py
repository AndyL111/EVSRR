"""Depth reliability on an explicit certified manifest; never run during implementation."""
import argparse
import json
import sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2]/'utils')]
import numpy as np
import torch
import pickle5 as pickle
from al3d_det.utils.depth_reliability_evaluation import evaluate_depth_query
from al3d_det.utils.historical_depth import load_historical_depth
from al3d_det.utils.experiment_identity import sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();manifest=json.loads(Path(args.manifest).read_text())
    if manifest.get('timestamp_basis')!='verified_acquisition':raise ValueError('depth evaluation requires certified acquisition timestamps')
    results=[]
    for query in manifest['queries']:
        if sha256_file(query['metadata_path'])!=query['metadata_sha256']:raise ValueError('metadata hash mismatch')
        infos=pickle.load(open(query['metadata_path'],'rb'));history=infos[query['history_index']];current=infos[query['query_index']]
        if sha256_file(query['flow_path'])!=query['flow_sha256']:raise ValueError('flow file identity mismatch')
        with np.load(query['flow_path'],allow_pickle=False) as payload:
            flow={k:torch.from_numpy(payload[k]) for k in ('flow_fwd','flow_bwd','m_cons_pre_work')}
        def withheld_gt(info):
            depth,valid,_=load_historical_depth(info,query['data_root'],flow['flow_fwd'].shape[-2:],
                'lidar',query['depth_evidence'],True,reference_timestamp=int(info['time_stamp']))
            return depth,valid
        results.append(evaluate_depth_query(history,current,query['data_root'],query['depth_evidence'],
            flow['flow_fwd'],flow['flow_bwd'],flow['m_cons_pre_work'],withheld_gt))
    with Path(args.output).open('x') as handle:json.dump(dict(manifest_sha256=sha256_file(args.manifest),queries=results),handle,indent=2)


if __name__=='__main__':main()
