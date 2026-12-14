"""One historical point projection used by cache production and depth validation."""
import json
from pathlib import Path
import numpy as np
from .experiment_identity import sha256_file, fingerprint


def project_points(points, camera_to_lidar, intrinsic, raw_shape, work_shape, depth_range=(1., 60.)):
    points = np.asarray(points, dtype=np.float64)
    transform = np.asarray(camera_to_lidar, dtype=np.float64)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)[:3, :3]
    if points.ndim != 2 or points.shape[1] < 3 or transform.shape != (4, 4):
        raise ValueError('expected lidar-frame [N,>=3] points and camera-to-lidar [4,4]')
    if not np.isfinite(transform).all() or not np.isfinite(intrinsic).all():
        raise ValueError('nonfinite calibration')
    rotation=transform[:3,:3]
    if (not np.allclose(transform[3], [0, 0, 0, 1]) or abs(np.linalg.det(rotation) - 1) > 1e-3
            or not np.allclose(rotation@rotation.T,np.eye(3),atol=1e-3)):
        raise ValueError('invalid rigid camera-to-lidar calibration')
    points=points[np.isfinite(points[:,:3]).all(1)]
    camera = np.c_[points[:, :3], np.ones(len(points))] @ np.linalg.inv(transform).T
    z = camera[:, 2]
    good = np.isfinite(camera[:, :3]).all(1) & (z >= depth_range[0]) & (z < depth_range[1])
    camera, z = camera[good], z[good]
    projected = camera[:, :3] @ intrinsic.T
    h, w = map(int, work_shape)
    raw_h, raw_w = map(int, raw_shape[:2])
    uv = projected[:, :2] / projected[:, 2:3]
    xy = np.rint(uv * [w / raw_w, h / raw_h]).astype(np.int64)
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    depth = np.full(h * w, depth_range[1], dtype=np.float32)
    np.minimum.at(depth, xy[valid, 1] * w + xy[valid, 0], z[valid])
    depth = depth.reshape(h, w)
    mask = depth < depth_range[1]
    return depth, mask


def load_historical_depth(info, data_path, work_shape, source='lidar', evidence_path=None,
                          require_verified=True, reference_timestamp=None):
    if source not in ('lidar', 'legacy_disparity'):
        raise ValueError('explicit historical source must be lidar or legacy_disparity')
    key = 'lidar_path' if source == 'lidar' else 'disparity_path'
    path = Path(data_path) / info[key]  # No fallback to the other source.
    if not path.is_file():
        raise FileNotFoundError('missing historical ' + source + ': ' + str(path))
    stamp = int(info['time_stamp'])
    if reference_timestamp is not None and stamp != int(reference_timestamp):
        raise ValueError('depth source is not the selected historical reference')
    digest = sha256_file(path)
    evidence = {}
    if evidence_path:
        document = json.loads(Path(evidence_path).read_text())
        evidence = document.get('samples', {}).get(str(info['sample_idx']), {})
    if require_verified:
        required = dict(source_type=source, coordinate_frame='lidar', sha256=digest,
                        reference_timestamp=stamp, original_sequence=info['sequence_name'][:-3])
        for k, value in required.items():
            if evidence.get(k) != value:
                raise ValueError('historical depth provenance missing/mismatched: ' + k)
        lineage = evidence.get('lineage', {})
        for item in ('raw_sensor', 'generation_code'):
            origin = lineage.get(item, {})
            origin_path = Path(origin.get('path', ''))
            if not origin_path.is_file() or sha256_file(origin_path) != origin.get('sha256'):
                raise ValueError('unverified depth lineage: ' + item)
        if lineage.get('sensor_type') != 'lidar' and source == 'lidar':
            raise ValueError('source is not verified LiDAR')
        if evidence.get('target_camera_frame')!='camRect0' or evidence.get('extrinsic_direction')!='camera_to_lidar':
            raise ValueError('depth projection coordinate convention is unverified')
        acquisition=evidence.get('acquisition_timestamp')
        if not isinstance(acquisition,int) or acquisition>stamp:
            raise ValueError('missing or noncausal LiDAR acquisition timestamp')
    image = info['image']
    transform = np.asarray(image['image_0_extrinsic'])
    intrinsic = np.asarray(image['image_0_intrinsic'])[:3, :3]
    depth, valid = project_points(np.load(str(path), allow_pickle=False), transform, intrinsic,
                                  image['image_shape_0'], work_shape)
    metadata = dict(source_type=source, path=str(path.resolve()), sha256=digest,
                    reference_timestamp=stamp, original_sequence=info['sequence_name'][:-3],
                    acquisition_timestamp=evidence.get('acquisition_timestamp'),
                    coordinate_frame='lidar', calibration=dict(camera_to_lidar=transform.tolist(),
                    intrinsic=intrinsic.tolist(), raw_shape=list(image['image_shape_0'][:2])),
                    calibration_sha256=fingerprint(dict(transform=transform, intrinsic=intrinsic)),
                    depth_range=[1., 60.], work_shape=list(work_shape),
                    verification='VERIFIED_LINEAGE' if require_verified else 'UNVERIFIED_LINEAGE',
                    evidence_sha256=sha256_file(evidence_path) if evidence_path else None)
    return depth, valid, metadata
