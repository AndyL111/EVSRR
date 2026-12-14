from pathlib import Path
import sys


DETECTION_DIR = Path(__file__).resolve().parents[1] / "EVSR" / "detection"
UTILS_DIR = Path(__file__).resolve().parents[1] / "EVSR" / "utils"
sys.path.insert(0, str(UTILS_DIR))
sys.path.insert(0, str(DETECTION_DIR))

from al3d_det.datasets.dsec_left_right_voxel_npz import generate_protocol_cache, parse_args


if __name__ == "__main__":
    generate_protocol_cache(**vars(parse_args()))
