from pathlib import Path

import numpy as np


REQUIRED_KEYS = ("right_event_tn", "baseline_fx")


class RightEventCacheValidationError(ValueError):
    pass


def validate_right_event_cache_dict(cache):
    if set(cache) != set(REQUIRED_KEYS):
        raise RightEventCacheValidationError(
            f"keys must be exactly {sorted(REQUIRED_KEYS)}, got {sorted(cache)}"
        )
    event = np.asarray(cache["right_event_tn"], dtype=np.float32)
    baseline_fx = np.asarray(float(np.asarray(cache["baseline_fx"])), dtype=np.float32)
    if event.ndim != 3 or min(event.shape) <= 0 or not np.isfinite(event).all():
        raise RightEventCacheValidationError(f"right_event_tn must be finite [C,H,W], got {event.shape}")
    if not np.isfinite(baseline_fx) or float(baseline_fx) <= 0:
        raise RightEventCacheValidationError("baseline_fx must be finite and positive")
    return {"right_event_tn": event, "baseline_fx": baseline_fx}


def save_right_event_cache(path, right_event, baseline_fx):
    checked = validate_right_event_cache_dict({"right_event_tn": right_event, "baseline_fx": baseline_fx})
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **checked)


def load_right_event_cache(path):
    with np.load(path, allow_pickle=False) as data:
        return validate_right_event_cache_dict({key: data[key] for key in data.files})


def validate_right_event_cache_file(path, height=None, width=None, channels=None):
    cache = load_right_event_cache(path)
    shape = cache["right_event_tn"].shape
    for actual, wanted, label in zip(shape, (channels, height, width), ("channels", "height", "width")):
        if wanted is not None and actual != int(wanted):
            raise RightEventCacheValidationError(f"{label} must be {wanted}, got {actual}")
    return cache
