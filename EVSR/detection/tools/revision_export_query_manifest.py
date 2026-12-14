"""Export prediction-independent query/GT manifest with actual current tensor hashes."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2]/'utils')]
from easydict import EasyDict
from al3d_utils.config_utils import cfg_from_yaml_file
from al3d_det.datasets.dsec.dsec_dataset import DSECTrainingDataset
from al3d_det.utils.prediction_bundle import export_query_manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cfg',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();cfg=EasyDict();cfg_from_yaml_file(args.cfg,cfg)
    dataset=DSECTrainingDataset(cfg.DATA_CONFIG,cfg.CLASS_NAMES,cfg.DATA_CONFIG.DATA_PATH,training=False,
                               logger=SimpleNamespace(info=lambda *a,**kw:None))
    result=export_query_manifest(dataset)
    with Path(args.output).open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False)
