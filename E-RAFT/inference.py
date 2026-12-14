"""Standard E-RAFT inference on preprocessed DSEC event voxels."""

import json
from pathlib import Path

import torch

from model.eraft import ERAFT


def load_model(device="cuda", config_path="config/dsec_mvsec20.json"):
    """Strictly load the official checkpoint and freeze the evaluation model."""
    root = Path(__file__).resolve().parent
    with (root / config_path).open() as config_file:
        config = json.load(config_file)
    model = ERAFT(
        config,
        n_first_channels=config["data_loader"]["test"]["args"]["num_voxel_bins"],
    )
    checkpoint = torch.load(root / config["test"]["checkpoint"], map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def bidirectional_flow(model, historical_voxel, current_voxel):
    """Return history->current and current->history flow, each [N, 2, 480, 640].

    Inputs are normalized float32 voxels [N, 15, 480, 640] on the model device.
    Their temporal separation is unrestricted. The backward call swaps the
    inputs without changing their bin order or polarity. Both directions start
    independently with flow_init=None and use the same frozen model parameters.
    """
    _, forward_predictions = model(
        historical_voxel, current_voxel, iters=12, flow_init=None,
    )
    forward_flow = forward_predictions[-1]
    del forward_predictions
    _, backward_predictions = model(
        current_voxel, historical_voxel, iters=12, flow_init=None,
    )
    return forward_flow, backward_predictions[-1]
