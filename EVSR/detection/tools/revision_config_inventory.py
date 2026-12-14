"""Expand canonical configs, verify controlled contrasts, and construct real models."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path
import numpy as np
from types import SimpleNamespace
TOOLS=Path(__file__).resolve().parent
sys.path[:0]=[str(TOOLS.parent),str(TOOLS.parents[1]/'utils')]
from easydict import EasyDict
from al3d_utils.config_utils import cfg_from_yaml_file
from al3d_det.utils.experiment_identity import fingerprint,structure_fingerprint,serializable


def expand(path):
    cfg=EasyDict();cfg_from_yaml_file(str(path),cfg);return cfg


def differences(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        return sum([differences(a.get(k),b.get(k),prefix+'.'+k) for k in sorted(set(a)|set(b))],[])
    return [] if a==b else [dict(field=prefix,a=serializable(a),b=serializable(b))]


def inventory(directory):
    from al3d_det.models import build_network
    output={};configs={}
    for path in sorted(Path(directory).glob('*.yaml')):
        cfg=expand(path);configs[path.stem]=cfg
        metadata=SimpleNamespace(class_names=cfg.CLASS_NAMES,dataset_cfg=cfg.DATA_CONFIG,
            grid_size=np.array([528,1056,40]),voxel_size=np.array([.1,.1,.15]),
            point_cloud_range=np.array([0,-52.8,-2,52.8,52.8,4]))
        model=build_network(cfg.MODEL,2,metadata)
        output[path.stem]=dict(config_id=cfg.CONFIG_ID,path=str(path),configuration_sha256=fingerprint(cfg),
            effective_config=serializable(cfg),structure_sha256=structure_fingerprint(model),
            effective_parameters=model.effective_parameters,
            dependencies=dict(current_event=True,historical_prior=model.admission_mode!='event_only' or model.use_history_supervision,
                              history_event=model.use_rscma,history_image=model.use_rscma,
                              right_event=model.use_stereo),
            enabled_modules=[name for name,_ in model.named_children()],
            loss_terms=['L_det']+(['L_sem_rec','L_dep_rec'] if model.use_history_supervision else [])+
                       (['0.5*L_sem_st','0.5*L_dep_st'] if model.use_stereo else []),
            checkpoint_status='UNVERIFIED_NO_RUN_MATCHED_DETECTOR_CHECKPOINT')
        del model
    for left,right in [('independent','joint'),('independent_rscma','t6_s1_d1_r1')]:
        a=copy.deepcopy(configs[left]);b=copy.deepcopy(configs[right]);a.pop('CONFIG_ID');b.pop('CONFIG_ID')
        delta=differences(a,b)
        if [d['field'] for d in delta]!=['.MODEL.SELECTIVE_REUSE.ADMISSION_MODE']:
            raise ValueError('uncontrolled independent/joint contrast: '+str(delta))
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',default=str(TOOLS/'cfgs/det_model_cfgs/dsec/revision_v2'))
    p.add_argument('--output',required=True);args=p.parse_args()
    result=inventory(args.directory)
    with Path(args.output).open('x') as handle:json.dump(result,handle,indent=2)
