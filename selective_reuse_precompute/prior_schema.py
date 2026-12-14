from pathlib import Path

import numpy as np


SEMANTIC_CLASSES = ("bg", "ped", "car")
REQUIRED_KEYS = (
    "flow_fwd", "flow_bwd", "m_cons", "semantic_prior_t0", "depth_t0", "depth_valid_t0",
)


class PriorValidationError(ValueError):
    pass


def validate_prior_dict(prior, time_slices=None):
    if set(prior) != set(REQUIRED_KEYS):
        raise PriorValidationError(f"keys must be exactly {sorted(REQUIRED_KEYS)}, got {sorted(prior)}")
    checked = {key: np.asarray(prior[key]) for key in REQUIRED_KEYS}
    if checked["m_cons"].ndim != 3:
        raise PriorValidationError(f"m_cons must be [TS,H,W], got {checked['m_cons'].shape}")
    ts, height, width = checked["m_cons"].shape
    if time_slices is not None and ts != int(time_slices):
        raise PriorValidationError(f"TIME_SLICES must be {time_slices}, got {ts}")
    expected = {
        "flow_fwd": (ts, 2, height, width), "flow_bwd": (ts, 2, height, width),
        "m_cons": (ts, height, width), "semantic_prior_t0": (3, height, width),
        "depth_t0": (height, width), "depth_valid_t0": (height, width),
    }
    for key, shape in expected.items():
        if checked[key].shape != shape:
            raise PriorValidationError(f"{key} shape must be {shape}, got {checked[key].shape}")
    for key in ("flow_fwd", "flow_bwd", "semantic_prior_t0", "depth_t0"):
        if checked[key].dtype != np.float32 or not np.isfinite(checked[key]).all():
            raise PriorValidationError(f"{key} must be finite float32")
    for key in ("m_cons", "depth_valid_t0"):
        if checked[key].dtype not in (np.uint8, np.bool_):
            raise PriorValidationError(f"{key} must be uint8 or bool")
        if not np.isin(checked[key], [0, 1]).all():
            raise PriorValidationError(f"{key} must contain only 0/1")
    if not np.allclose(checked["semantic_prior_t0"].sum(axis=0), 1.0, atol=1e-3):
        raise PriorValidationError("semantic_prior_t0 probabilities must sum to one")
    return checked


def save_prior_npz(path, prior):
    checked = validate_prior_dict(prior)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **checked)


def load_prior_npz(path, time_slices=None):
    with np.load(path, allow_pickle=False) as data:
        prior = {key: data[key] for key in data.files}
    return validate_prior_dict(prior, time_slices=time_slices)


def validate_prior_file(path, height=None, width=None, time_slices=None):
    prior = load_prior_npz(path, time_slices=time_slices)
    _, actual_height, actual_width = prior["m_cons"].shape
    if height is not None and actual_height != int(height):
        raise PriorValidationError(f"height must be {height}, got {actual_height}")
    if width is not None and actual_width != int(width):
        raise PriorValidationError(f"width must be {width}, got {actual_width}")
    return prior
