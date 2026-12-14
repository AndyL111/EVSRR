"""Causal grouping and newly-visible all-point evaluation, never simulated AP.

Boxes use the detector's lidar convention [cx,cy,cz,dx,dy,dz,yaw], centered Z.
The standard age evaluator delegates AP_R40 to the existing DSEC/KITTI evaluator.
The newly-visible evaluator has a distinct, explicit all-point PR definition.
"""
import copy
import json
from pathlib import Path
import numpy as np
from .experiment_identity import fingerprint,sha256_file

CLASSES=('Vehicle','Pedestrian')
THRESHOLDS={'Vehicle':.7,'Pedestrian':.5}


def load_bundle(path,allow_synthetic=False):
    value=json.loads(Path(path).read_text())
    if value.get('schema_version')!=2:raise ValueError('evaluation bundle schema_version must be 2')
    if value.get('evidence_type')!='REAL_PREDICTIONS':
        if not (allow_synthetic and value.get('evidence_type')=='SYNTHETIC_ENGINEERING_TEST'):
            raise ValueError('NOT_EVALUATED: real predictions are required')
    elif not value.get('run_identity') or not value.get('checkpoint_sha256'):
        raise ValueError('formal predictions lack checkpoint/run identity')
    if value.get('evidence_type')=='REAL_PREDICTIONS':
        identity=value['run_identity']
        if not isinstance(identity,dict) or not Path(identity.get('path','')).is_file():raise ValueError('formal prediction run identity file missing')
        if sha256_file(identity['path'])!=identity.get('sha256'):raise ValueError('prediction run identity hash mismatch')
        run=json.loads(Path(identity['path']).read_text())
        checkpoint=run.get('checkpoint') or {}
        if not Path(checkpoint.get('path','')).is_file():raise ValueError('formal prediction checkpoint missing')
        if sha256_file(checkpoint['path'])!=checkpoint.get('sha256') or checkpoint.get('sha256')!=value['checkpoint_sha256']:
            raise ValueError('prediction/checkpoint identity mismatch')
    records=value.get('records',[])
    if not records:raise ValueError('NOT_EVALUATED: no prediction/query records')
    seen=set()
    for record in records:
        key=(record['original_sequence'],record['query_id'])
        if key in seen:raise ValueError('duplicate query record')
        seen.add(key)
        for field in ('query_timestamp','reference_timestamp','event_window_start','event_window_end',
                      'event_sha256','gt_sha256','subsequence','difficulty_rule','gt','predictions'):
            if field not in record:raise ValueError('query lacks '+field)
        if not record['reference_timestamp']<record['query_timestamp'] or record['event_window_end']!=record['query_timestamp']:
            raise ValueError('noncausal reference/current query')
        if record['event_window_start']>=record['event_window_end']:raise ValueError('empty/reversed current interval')
        if fingerprint(record['gt'])!=record['gt_sha256']:raise ValueError('GT fingerprint mismatch')
        for collection in ('gt','predictions'):
            ids=[]
            for box in record[collection]:
                a=np.asarray(box['box'],dtype=float)
                if a.shape!=(7,) or not np.isfinite(a).all() or (a[3:6]<=0).any():raise ValueError('invalid box')
                if box['class'] not in CLASSES:raise ValueError('unsupported class')
                if collection=='predictions' and not np.isfinite(box['score']):raise ValueError('nonfinite prediction confidence')
                if collection=='gt':
                    ids.append(str(box['object_id']))
                    if not isinstance(box.get('moderate'),bool):raise ValueError('Moderate GT qualification must be supplied explicitly')
            if collection=='gt' and len(ids)!=len(set(ids)):raise ValueError('duplicate GT object identity')
    return value


def matched_causal_queries(bundles,exclude_boundaries=True,history_independent_methods=()):
    by_method={name:{(r['original_sequence'],r['query_id']):r for r in b['records']} for name,b in bundles.items()}
    common=set.intersection(*(set(v) for v in by_method.values()))
    accepted=[]
    for key in sorted(common):
        rows=[v[key] for v in by_method.values()]
        if exclude_boundaries and any(r.get('synchronous_boundary',False) for r in rows):continue
        for field in ('query_timestamp','event_window_start','event_window_end','event_sha256','gt_sha256','difficulty_rule'):
            if any(r[field]!=rows[0][field] for r in rows):raise ValueError('matched current input mismatch: '+field)
        for row in rows:
            if row['reference_timestamp']>=row['query_timestamp']:raise ValueError('noncausal history')
        accepted.append(key)
    if not accepted:raise ValueError('no common strict causal queries')
    # A history-independent method can supply several MS runs under one method ID.
    for method in history_independent_methods:
        grouped={}
        for name,bundle in bundles.items():
            if bundle.get('method')!=method:continue
            for row in bundle['records']:
                key=(row['original_sequence'],row['query_id'])
                identity=tuple(row.get(k) for k in ('event_sha256','state_initialization_sha256','temporal_context_sha256'))
                if None in identity:raise ValueError('history-independent method lacks state/context evidence')
                if key in grouped and grouped[key]!=identity:raise ValueError('MS changed a history-independent method state')
                grouped[key]=identity
    return {name:[rows[k] for k in accepted] for name,rows in by_method.items()}


def age_statistics(records,edges_ms):
    edges=np.asarray(edges_ms,dtype=float)
    if len(edges)<2 or np.any(np.diff(edges)<=0):raise ValueError('age bin edges must strictly increase')
    groups=[[] for _ in range(len(edges)-1)]
    for row in records:
        age=(row['query_timestamp']-row['reference_timestamp'])/1000.
        index=int(np.searchsorted(edges,age,side='right')-1)
        if age==edges[-1]:index=len(groups)-1
        if index<0 or index>=len(groups):raise ValueError('query age outside declared bins')
        groups[index].append(row)
    summary=[]
    for i,rows in enumerate(groups):
        ages=[(r['query_timestamp']-r['reference_timestamp'])/1000. for r in rows]
        summary.append(dict(interval_ms=[float(edges[i]),float(edges[i+1])],
            boundary_rule='[lo,hi), final bin includes hi',queries=len(rows),
            gt={c:sum(g['class']==c for r in rows for g in r['gt']) for c in CLASSES},
            age_min_ms=min(ages) if ages else None,age_max_ms=max(ages) if ages else None,
            age_mean_ms=float(np.mean(ages)) if ages else None))
    merged=[r for group in groups for r in group]
    identity=lambda rows:sorted((r['original_sequence'],r['query_id']) for r in rows)
    if identity(merged)!=identity(records):raise ValueError('age grouping lost/duplicated queries')
    return groups,summary


def standard_age_ap(records,edges_ms,evaluator=None):
    if evaluator is None:evaluator=kitti_r40_records
    groups,summary=age_statistics(records,edges_ms)
    for rows,item in zip(groups,summary):
        item['metrics']=evaluator(rows) if rows else None
    direct=evaluator(records)
    merged=evaluator([r for group in groups for r in group])
    if fingerprint(direct)!=fingerprint(merged):raise ValueError('merged grouped AP differs from direct whole-set AP')
    return dict(groups=summary,whole=direct,merged_whole=merged,
                aggregation='AP recomputed on merged predictions/GT, never average of bin AP')


def kitti_r40_records(records):
    from al3d_det.datasets.dsec.dsec_kitti_eval import to_kitti_annotation
    from al3d_det.datasets.dsec.kitti_object_eval_python import get_official_eval_result
    gt=[];pred=[]
    counts={c:0 for c in CLASSES}
    for row in records:
        if 'image_info' not in row:raise ValueError('standard AP_R40 requires original image calibration/difficulty geometry')
        image=row['image_info']
        boxes=lambda xs:np.asarray([x['box'] for x in xs],dtype=np.float32).reshape(-1,7)
        annotation=to_kitti_annotation([x['class'] for x in row['gt']],boxes(row['gt']),image)
        # Preserve real difficulty attributes when supplied; never fabricate them.
        for key in ('truncated','occluded','bbox'):
            if key not in row.get('kitti_gt',{}):
                if row['gt']:raise ValueError('standard evaluator lacks original '+key)
            else:annotation[key]=np.asarray(row['kitti_gt'][key])
        gt.append(annotation)
        pred.append(to_kitti_annotation([x['class'] for x in row['predictions']],boxes(row['predictions']),image,
                                       [x['score'] for x in row['predictions']]))
        for c in CLASSES:counts[c]+=sum(x['class']==c for x in row['gt'])
    _,metrics=get_official_eval_result(gt,pred,list(CLASSES))
    metrics={str(k):float(v) for k,v in metrics.items()}
    for c in CLASSES:
        if not counts[c]:
            for k in list(metrics):
                if k.startswith(c):metrics[k]=None
    for metric in ('3d','bev'):
        for difficulty in ('easy','moderate','hard'):
            values=[metrics.get(c+'_'+metric+'/'+difficulty+'_R40') for c in CLASSES]
            metrics['mAP_'+metric+'/'+difficulty+'_R40']=float(np.mean(values)) if all(v is not None for v in values) else None
    return metrics


def _corners(box):
    x,y,_,dx,dy,_,yaw=box
    local=np.array([[-dx,-dy],[dx,-dy],[dx,dy],[-dx,dy]])/2
    rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    return local@rotation.T+[x,y]


def _area(poly):
    if len(poly)<3:return 0.
    p=np.asarray(poly)
    return abs(np.dot(p[:,0],np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1)))/2


def box_iou(a,b,metric='3d'):
    if metric not in ('3d','bev'):raise ValueError('metric must be 3d or bev')
    subject=list(_corners(a));clip=_corners(b)
    cross=lambda x,y:x[0]*y[1]-x[1]*y[0]
    for p,q in zip(clip,np.roll(clip,-1,axis=0)):
        old=subject;subject=[]
        if not old:break
        previous=old[-1]
        for current in old:
            current_in=cross(q-p,current-p)>=-1e-10
            previous_in=cross(q-p,previous-p)>=-1e-10
            if current_in!=previous_in:
                direction=current-previous;den=cross(direction,q-p)
                if abs(den)>1e-14:
                    subject.append(previous+cross(p-previous,q-p)/den*direction)
            if current_in:subject.append(current)
            previous=current
    intersection=_area(subject)
    area_a=a[3]*a[4];area_b=b[3]*b[4]
    if metric=='3d':
        height=max(0.,min(a[2]+a[5]/2,b[2]+b[5]/2)-max(a[2]-a[5]/2,b[2]-b[5]/2))
        intersection*=height;area_a*=a[5];area_b*=b[5]
    union=area_a+area_b-intersection
    return float(intersection/union) if union>0 else 0.


def attach_verified_targets(records,verified):
    """The review manifest is independent of predictions and includes full population."""
    if not verified.get('evaluation_ready'):
        raise ValueError('NOT_EVALUATED: manually reviewed set is not evaluation-ready')
    population=set(verified.get('original_sequence_population',[]))
    if population!={r['original_sequence'] for r in records}:
        raise ValueError('review population must include sequences with zero targets and background queries')
    valid={(str(x['original_sequence']),str(x['query_id']),str(x['object_id'])) for x in verified['instances']}
    if len(valid)!=len(verified['instances']):raise ValueError('duplicate verified instance')
    found=set();output=copy.deepcopy(records)
    for row in output:
        for gt in row['gt']:
            key=(str(row['original_sequence']),str(row['query_id']),str(gt['object_id']))
            gt['target']=key in valid
            if gt['target']:found.add(key)
    if found!=valid:raise ValueError('verified target identities do not resolve to supplied GT')
    return output


def load_review_manifest(path,records):
    """Accept the existing human-review package without inventing identity mappings."""
    value=json.loads(Path(path).read_text())
    if 'instances' in value:return value
    if not value.get('ready_for_detection_evaluation'):
        raise ValueError('NOT_EVALUATED: visibility review lacks split/weight/input independence certification')
    lookup={}
    for row in records:
        key=(row['subsequence'],int(row['query_timestamp']))
        if key in lookup:raise ValueError('ambiguous query timestamp mapping for reviewed set')
        lookup[key]=row
    instances=[]
    for reviewed in value.get('records',[]):
        if not reviewed.get('individually_confirmed') or not reviewed.get('ready_for_detection_evaluation'):
            raise ValueError('unconfirmed or ineligible reviewed instance')
        key=(reviewed['subsequence_id'],int(reviewed['query_timestamp']))
        if key not in lookup:raise ValueError('reviewed query is missing from full evaluation population')
        row=lookup[key]
        instances.append(dict(original_sequence=row['original_sequence'],query_id=row['query_id'],object_id=str(reviewed['object_id'])))
    return dict(evaluation_ready=True,original_sequence_population=sorted({r['original_sequence'] for r in records}),
                instances=instances,review_sha256=sha256_file(path))


def match_records(records,cls,metric,score_threshold=None):
    events=[];valid_gt=0
    for row in records:
        targets=[g for g in row['gt'] if g['class']==cls and g.get('target',False) and g['moderate']]
        ignored=[g for g in row['gt'] if g['class']==cls and not (g.get('target',False) and g['moderate'])]
        valid_gt+=len(targets);used=set();used_ignored=set()
        predictions=sorted((p for p in row['predictions'] if p['class']==cls and
                            (score_threshold is None or p['score']>=score_threshold)),key=lambda p:-p['score'])
        for index,prediction in enumerate(predictions):
            overlaps=[box_iou(prediction['box'],g['box'],metric) if i not in used else -1 for i,g in enumerate(targets)]
            best=int(np.argmax(overlaps)) if overlaps else -1
            # A valid target has priority over any ignored GT, independent of overlap ordering.
            if best>=0 and overlaps[best]>=THRESHOLDS[cls]:
                used.add(best);events.append((float(prediction['score']),1,0));continue
            # A duplicate of an already detected target remains a false positive.
            if any(box_iou(prediction['box'],g['box'],metric)>=THRESHOLDS[cls] for i,g in enumerate(targets) if i in used):
                events.append((float(prediction['score']),0,1));continue
            overlap_ignored=[box_iou(prediction['box'],g['box'],metric) if i not in used_ignored else -1 for i,g in enumerate(ignored)]
            ignore_best=int(np.argmax(overlap_ignored)) if overlap_ignored else -1
            if ignore_best>=0 and overlap_ignored[ignore_best]>=THRESHOLDS[cls]:
                used_ignored.add(ignore_best);continue
            events.append((float(prediction['score']),0,1))
    return dict(events=events,gt=valid_gt)


def summarize_matches(matches):
    events=sorted(matches['events'],key=lambda x:-x[0]);gt=int(matches['gt'])
    if not gt:return dict(AP=None,Recall=None,TP=0,FP=sum(e[2] for e in events),FN=0,GT=0,defined=False)
    if not events:return dict(AP=0.,Recall=0.,TP=0,FP=0,FN=gt,GT=gt,defined=True)
    scores=np.asarray([e[0] for e in events]);tp=np.cumsum([e[1] for e in events]);fp=np.cumsum([e[2] for e in events])
    # Equal confidence thresholds are accumulated together; ordering ties cannot change AP.
    indices=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    recalls=tp[indices]/gt;precisions=tp[indices]/np.maximum(tp[indices]+fp[indices],1)
    envelope=np.maximum.accumulate(precisions[::-1])[::-1]
    ap=100*float(np.sum(np.diff(np.r_[0.,recalls])*envelope))
    return dict(AP=ap,Recall=100*float(recalls[-1]),TP=int(tp[-1]),FP=int(fp[-1]),FN=gt-int(tp[-1]),GT=gt,
                defined=True,precision=precisions.tolist(),recall=recalls.tolist(),scores=scores[indices].tolist())


def newly_visible_metrics(records,score_threshold=None):
    return {cls+'_'+metric:summarize_matches(match_records(records,cls,metric,score_threshold))
            for cls in CLASSES for metric in ('3d','bev')}


def paired_bootstrap(method_records,ours,baselines,iterations=100000,seed=42,optimized=True):
    if ours not in method_records or any(b not in method_records for b in baselines):raise ValueError('missing compared method')
    identities={m:{(r['original_sequence'],r['query_id']):r for r in records} for m,records in method_records.items()}
    reference=identities[ours]
    for method,values in identities.items():
        if set(values)!=set(reference):raise ValueError('paired methods have different query populations')
        for key,row in values.items():
            if row['gt_sha256']!=reference[key]['gt_sha256'] or fingerprint(row['gt'])!=fingerprint(reference[key]['gt']):
                raise ValueError('paired methods disagree on target/GT identity')
    sequences=sorted({r['original_sequence'] for r in reference.values()})
    if not sequences or iterations<1:raise ValueError('empty bootstrap population/iteration count')
    grouped={m:{s:[r for r in rows if r['original_sequence']==s] for s in sequences} for m,rows in method_records.items()}
    metrics=[c+'_'+k for c in CLASSES for k in ('3d','bev')]
    precomputed={m:{s:{c+'_'+k:match_records(rows,c,k) for c in CLASSES for k in ('3d','bev')}
                        for s,rows in groups.items()} for m,groups in grouped.items()}
    original={m:newly_visible_metrics(rows) for m,rows in method_records.items()}
    distributions={b:{k:[] for k in metrics} for b in baselines};rng=np.random.RandomState(seed)
    sample_digest=[]
    for _ in range(iterations):
        draw=[sequences[i] for i in rng.randint(0,len(sequences),len(sequences))]
        sample_digest.append(fingerprint(draw))
        sampled={}
        for method in grouped:
            if optimized:
                sampled[method]={k:summarize_matches(dict(
                    events=sum([precomputed[method][s][k]['events'] for s in draw],[]),
                    gt=sum(precomputed[method][s][k]['gt'] for s in draw))) for k in metrics}
            else:
                rows=[]
                for occurrence,seq in enumerate(draw):
                    for record in grouped[method][seq]:
                        item=copy.deepcopy(record)
                        item['query_id']='bootstrap_%d:%s'%(occurrence,item['query_id'])
                        item['original_sequence']='bootstrap_%d:%s'%(occurrence,seq)
                        rows.append(item)
                sampled[method]=newly_visible_metrics(rows)
        for baseline in baselines:
            for k in metrics:
                a=sampled[ours][k]['AP'];b=sampled[baseline][k]['AP']
                if a is not None and b is not None:distributions[baseline][k].append(a-b)
    summaries={}
    for baseline,values in distributions.items():
        summaries[baseline]={}
        for k,dist in values.items():
            a=original[ours][k]['AP'];b=original[baseline][k]['AP']
            x=np.asarray(dist)
            summaries[baseline][k]=dict(original_delta=None if a is None or b is None else a-b,
                valid_iterations=len(dist),invalid_iterations=iterations-len(dist),
                lower_2_5=float(np.percentile(x,2.5)) if len(x) else None,
                upper_97_5=float(np.percentile(x,97.5)) if len(x) else None,
                positive_fraction=float(np.mean(x>0)) if len(x) else None,
                zero_fraction=float(np.mean(x==0)) if len(x) else None,
                negative_fraction=float(np.mean(x<0)) if len(x) else None)
    return dict(original=original,summary=summaries,distributions=distributions,iterations=iterations,
                seed=seed,unit='original_acquisition_sequence',sequence_population=sequences,
                sampling_sha256=fingerprint(sample_digest),paired=True,optimized=optimized)
