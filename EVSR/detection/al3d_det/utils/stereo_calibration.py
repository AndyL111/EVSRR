"""Explicit per-sequence rectified or general stereo calibration contracts."""
import json
from pathlib import Path
import numpy as np
import yaml
from .experiment_identity import sha256_file


def _intrinsic(item):
    a = np.asarray(item['camera_matrix'], dtype=np.float64)
    if a.shape == (4,):
        fx, fy, cx, cy = a
        a = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    if a.shape != (3, 3) or not np.isfinite(a).all() or a[0, 0] <= 0 or a[1, 1] <= 0:
        raise ValueError('invalid stereo intrinsic')
    return a


def load_stereo_calibration(path, sequence=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('real per-sequence stereo calibration required: ' + str(path))
    value = yaml.safe_load(path.read_text())
    if 'intrinsics' in value:  # Official DSEC: left event cam0, right event cam3.
        intr = value['intrinsics']; extr = value['extrinsics']
        left, right = _intrinsic(intr['camRect0']), _intrinsic(intr['camRect3'])
        raw_transform = np.asarray(extr['T_32']) @ np.asarray(extr['T_21']) @ np.asarray(extr['T_10'])
        rotations = value.get('rectification', extr)
        rl = np.asarray(rotations['R_rect0']); rr = np.asarray(rotations['R_rect3'])
        rotation = rr @ raw_transform[:3, :3] @ rl.T
        translation = rr @ raw_transform[:3, 3]
        resolution = intr['camRect0']['resolution']
        distortion = dict(left=intr['cam0'].get('distortion_coeffs'),right=intr['cam3'].get('distortion_coeffs'))
        rectified = True
    else:  # Versioned normalized calibration with explicit provenance, no defaults.
        if value.get('schema_version') != 1 or value.get('coordinate_convention') != 'right_from_left':
            raise ValueError('unsupported normalized stereo calibration schema')
        if sequence is not None and value.get('sequence') != sequence:
            raise ValueError('calibration sequence mismatch')
        left = _intrinsic(dict(camera_matrix=value['K_left']))
        right = _intrinsic(dict(camera_matrix=value['K_right']))
        rotation=np.asarray(value['R_right_from_left'],dtype=np.float64)
        translation=np.asarray(value['t_right_from_left'],dtype=np.float64)
        resolution=value['resolution'];distortion=value['distortion'];rectified=bool(value['events_rectified'])
    if not rectified:
        raise ValueError('event cache must be rectified before this stereo recovery path')
    if rotation.shape != (3,3) or translation.shape != (3,) or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError('invalid right-from-left transform')
    if not np.allclose(rotation @ rotation.T,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(rotation),1,atol=1e-5):
        raise ValueError('stereo rotation is not SO(3)')
    if np.linalg.norm(translation) <= 0:
        raise ValueError('stereo baseline must be nonzero')
    if len(resolution)!=2 or min(resolution)<=0:raise ValueError('invalid native stereo resolution')
    return dict(K_left=left.astype(np.float32), K_right=right.astype(np.float32),
                R=rotation.astype(np.float32), t=translation.astype(np.float32),
                P_left=(left@np.c_[np.eye(3),np.zeros(3)]).astype(np.float32),
                P_right=(right@np.c_[rotation,translation]).astype(np.float32),
                resolution=list(resolution), distortion=distortion, events_rectified=True,
                path=str(path.resolve()),sha256=sha256_file(path),sequence=sequence)


def calibration_path(root, sequence):
    raw = sequence[:-3] if len(sequence) > 3 and sequence[-3] == '_' else sequence
    root = Path(root)
    candidates = [root / raw / 'calibration' / 'cam_to_cam.yaml',root / raw / 'cam_to_cam.yaml',root / (raw+'.json')]
    for path in candidates:
        if path.is_file():return path
    raise FileNotFoundError('no real stereo calibration for '+raw+' under '+str(root))


def feature_calibration(calibration, feature_shape):
    h,w=feature_shape;raw_w,raw_h=calibration['resolution']
    scale=np.diag([w/raw_w,h/raw_h,1.])
    return dict(K_left=(scale@calibration['K_left']).astype(np.float32),
                K_right=(scale@calibration['K_right']).astype(np.float32),R=calibration['R'],t=calibration['t'])
