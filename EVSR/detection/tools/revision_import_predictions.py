"""Bind real external-method lidar predictions to an explicit full query/GT manifest."""
import argparse
import copy
import json
import pickle
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from al3d_det.utils.experiment_identity import sha256_file
from al3d_det.utils.revision_evaluation import load_bundle


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',required=True);p.add_argument('--query-manifest',required=True)
    p.add_argument('--index-map',help='explicit output-index -> query_id mapping for legacy unkeyed outputs')
    p.add_argument('--class-map',required=True,help='JSON object mapping source class names to Vehicle/Pedestrian or null')
    p.add_argument('--run-identity',required=True);p.add_argument('--method',required=True);p.add_argument('--output',required=True)
    args=p.parse_args()
    manifest=json.loads(Path(args.query_manifest).read_text())
    if manifest.get('evidence_type')!='REAL_QUERY_GT_MANIFEST':raise ValueError('certified full query/GT manifest required')
    records=copy.deepcopy(manifest['records']);queries={r['query_id']:r for r in records}
    if len(queries)!=len(records):raise ValueError('ambiguous duplicate query IDs')
    if Path(args.predictions).suffix=='.json':raw=json.loads(Path(args.predictions).read_text())
    else:
        with open(args.predictions,'rb') as handle:raw=pickle.load(handle)
    if not isinstance(raw,list):raise ValueError('predictions must be an explicit list of query annotations')
    mapping=json.loads(Path(args.index_map).read_text()) if args.index_map else None
    if mapping is not None and len(mapping)!=len(raw):raise ValueError('index map length mismatch')
    classes=json.loads(Path(args.class_map).read_text());seen=set()
    for index,annotation in enumerate(raw):
        query_id=annotation.get('query_id') or (mapping[index] if mapping is not None else None)
        if query_id not in queries or query_id in seen:raise ValueError('missing, duplicated, or unknown query identity')
        seen.add(query_id);row=queries[query_id]
        for key in ('query_timestamp','gt_sha256','event_sha256'):
            if key in annotation and annotation[key]!=row[key]:raise ValueError('prediction manifest mismatch: '+key)
        if not all(key in annotation for key in ('boxes_lidar','name','score')):
            raise ValueError('requires actual centered lidar boxes_lidar/name/score; no guessed camera conversion')
        boxes=np.asarray(annotation['boxes_lidar']);names=annotation['name'];scores=np.asarray(annotation['score'])
        if boxes.shape!=(len(names),7) or len(scores)!=len(names):raise ValueError('prediction array shape mismatch')
        output=[]
        for box,name,score in zip(boxes,names,scores):
            if str(name) not in classes:raise ValueError('class mapping missing for '+str(name))
            cls=classes[str(name)]
            if cls is not None:output.append(dict(**{'class':cls},box=box.tolist(),score=float(score)))
        row['predictions']=output
    if seen!=set(queries):raise ValueError('missing background or positive queries; evaluation population must be complete')
    identity_path=Path(args.run_identity);identity=json.loads(identity_path.read_text())
    checkpoint=identity.get('checkpoint') or {}
    bundle=dict(schema_version=2,evidence_type='REAL_PREDICTIONS',method=args.method,
        run_identity={'path':str(identity_path.resolve()),'sha256':sha256_file(identity_path)},
        checkpoint_sha256=checkpoint.get('sha256'),records=records,
        import_provenance={'predictions_sha256':sha256_file(args.predictions),
                           'query_manifest_sha256':sha256_file(args.query_manifest),
                           'index_map_sha256':sha256_file(args.index_map) if args.index_map else None,
                           'class_map_sha256':sha256_file(args.class_map)})
    destination=Path(args.output)
    with destination.open('x') as handle:json.dump(bundle,handle,indent=2,allow_nan=False)
    load_bundle(destination)


if __name__=='__main__':main()
