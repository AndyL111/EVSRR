"""Versioned, fail-closed prior caches. Legacy NPZs are never auto-upgraded."""
import json
from pathlib import Path
import numpy as np
from .experiment_identity import sha256_file, fingerprint

VERSION = 'revision_v2'
PAYLOAD_KEYS = ('flow_fwd','flow_bwd','m_cons_pre_work','m_cons_pre_native',
                'semantic_prior_t0','depth_t0','depth_valid_t0')


def save_prior_cache(path, prior, metadata):
    path=Path(path)
    if path.exists() or path.with_suffix('.provenance.json').exists():
        raise FileExistsError('preserving prior cache: '+str(path))
    if set(prior)!=set(PAYLOAD_KEYS):raise ValueError('invalid revised prior payload keys')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as handle:np.savez_compressed(handle,**prior)
    manifest=dict(metadata,cache_version=VERSION,payload_sha256=sha256_file(path))
    with path.with_suffix('.provenance.json').open('x') as handle:json.dump(manifest,handle,indent=2)
    # A failed validation leaves an explicit incomplete artifact, never an accepted cache.
    load_prior_cache(path,expected={k:manifest[k] for k in ('cache_version','source_type','reference_timestamp')})


def load_prior_cache(path, expected):
    path=Path(path);sidecar=path.with_suffix('.provenance.json')
    if not sidecar.is_file():raise ValueError('missing revised prior provenance: '+str(sidecar))
    metadata=json.loads(sidecar.read_text())
    if metadata.get('cache_version')!=VERSION:raise ValueError('legacy/incompatible prior cache version')
    for k,v in expected.items():
        if metadata.get(k)!=v:raise ValueError('prior cache identity mismatch: '+k)
    if sha256_file(path)!=metadata.get('payload_sha256'):raise ValueError('prior payload hash mismatch')
    if metadata.get('verification')!='VERIFIED_LINEAGE':raise ValueError('prior depth lineage is unverified')
    acquisition=metadata.get('acquisition_timestamp')
    if not isinstance(acquisition,int) or acquisition>metadata.get('reference_timestamp',-1):
        raise ValueError('prior depth acquisition time missing/noncausal')
    for k in ('source_type','path','sha256','original_sequence','calibration','calibration_sha256',
              'depth_range','work_shape','motion_scale','time_slices','code','configuration_sha256','auxiliary_weights','semantic_image'):
        if not metadata.get(k):raise ValueError('prior provenance lacks '+k)
    if sha256_file(metadata['path'])!=metadata['sha256']:raise ValueError('historical source file changed')
    if sha256_file(metadata['semantic_image']['path'])!=metadata['semantic_image']['sha256']:
        raise ValueError('historical semantic image source changed')
    for auxiliary_path,digest in metadata['auxiliary_weights'].items():
        if sha256_file(auxiliary_path)!=digest:raise ValueError('auxiliary checkpoint identity changed')
    calibration=metadata['calibration']
    if fingerprint(dict(transform=np.asarray(calibration['camera_to_lidar']),intrinsic=np.asarray(calibration['intrinsic'])))!=metadata['calibration_sha256']:
        raise ValueError('prior projection calibration identity mismatch')
    with np.load(str(path),allow_pickle=False) as data:
        if set(data.files)!=set(PAYLOAD_KEYS):raise ValueError('legacy/incompatible prior field names')
        prior={k:np.asarray(data[k]) for k in PAYLOAD_KEYS}
    ts=int(metadata['time_slices']);h,w=metadata['work_shape']
    shapes=dict(flow_fwd=(ts,2,h,w),flow_bwd=(ts,2,h,w),m_cons_pre_work=(ts,h,w),
                m_cons_pre_native=(ts,480,640),semantic_prior_t0=(3,h,w),depth_t0=(h,w),depth_valid_t0=(h,w))
    for k,shape in shapes.items():
        if prior[k].shape!=shape or not np.isfinite(prior[k]).all():raise ValueError('invalid prior tensor '+k)
        if k in ('flow_fwd','flow_bwd','semantic_prior_t0','depth_t0') and prior[k].dtype!=np.float32:
            raise ValueError('prior floating tensors must be float32: '+k)
    for k in ('m_cons_pre_work','m_cons_pre_native','depth_valid_t0'):
        if not np.isin(prior[k],[0,1]).all():raise ValueError('nonbinary '+k)
    sem=prior['semantic_prior_t0']
    depth=prior['depth_t0'];depth_valid=prior['depth_valid_t0'].astype(bool)
    if np.any(depth_valid & ((depth<1)|(depth>=60))):raise ValueError('valid depth outside [1,60)')
    if (sem<0).any() or not np.allclose(sem.sum(0),1,atol=1e-5):raise ValueError('invalid semantic distribution')
    native=prior['m_cons_pre_native']
    yi=np.floor(np.arange(h)*native.shape[1]/h).astype(int);xi=np.floor(np.arange(w)*native.shape[2]/w).astype(int)
    if not np.array_equal(prior['m_cons_pre_work'],native[:,yi[:,None],xi[None,:]]):
        raise ValueError('pre-consistency mask resize must be nearest')
    prior.pop('m_cons_pre_native')
    return prior,metadata
