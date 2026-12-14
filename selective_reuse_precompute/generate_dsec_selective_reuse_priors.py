import argparse
import sys
from pathlib import Path

import numpy as np
import pickle5 as pickle
import torch
import torch.nn.functional as F

from prior_schema import save_prior_npz

DETECTION_DIR = Path(__file__).resolve().parents[1] / "EVSR" / "detection"
UTILS_DIR = Path(__file__).resolve().parents[1] / "EVSR" / "utils"
sys.path.insert(0, str(UTILS_DIR))
sys.path.insert(0, str(DETECTION_DIR))
from al3d_det.datasets.dsec_left_right_voxel_npz import (
    SUPPORTED_PROTOCOLS, events_to_voxel_grid, protocol_event_inputs,
    raw_sequence_name_from_image_path, read_sequences, save_cache_timeline,
)
from al3d_det.datasets.dsec_protocol import source_indices

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="/data/libohao/DSEC-3DOD")
    parser.add_argument("--raw_root", required=True)
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--motion_scale", type=int, required=True)
    parser.add_argument("--time_slices", type=int, required=True)
    parser.add_argument("--sequence_name")
    parser.add_argument("--event_scale", type=float, default=0.5)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--eraft_root", default=str(PROJECT_ROOT / "E-RAFT"))
    parser.add_argument("--eraft_checkpoint", default=str(PROJECT_ROOT / "E-RAFT" / "checkpoints" / "mvsec_20.tar"))
    parser.add_argument("--eraft_device", default="cuda:0")
    parser.add_argument("--eraft_iters", type=int, default=12)
    parser.add_argument("--mmseg_root", default=str(PROJECT_ROOT / "mmsegmentation-v0.12"))
    parser.add_argument(
        "--mmseg_checkpoint",
        default=str(PROJECT_ROOT / "mmsegmentation" / "deeplabv3plus_r101-d8_512x1024_40k_cityscapes_20200605_094614-3769eecf.pth"),
    )
    parser.add_argument("--mmseg_device", default="cuda:0")
    parser.add_argument('--historical_depth_source',choices=['lidar','legacy_disparity'],default='lidar')
    parser.add_argument('--depth_evidence_root',required=True)
    parser.add_argument('--cache_version',choices=['revision_v2','legacy_disparity_v1'],default='revision_v2')
    return parser.parse_args()


def build_eraft(args):
    sys.path.insert(0, str(Path(args.eraft_root).resolve()))
    from model.eraft import ERAFT
    device = torch.device(args.eraft_device)
    from al3d_det.utils.experiment_identity import sha256_file
    if getattr(args,'cache_version','revision_v2')=='revision_v2':
        official_sha='d9845c0b85a1e5b2d5b664f27706e9a86270afcff42cb16457aeb9c2cbdb9ba2'
        if sha256_file(args.eraft_checkpoint)!=official_sha:
            raise ValueError('revised model requires the verified official MVSEC20 checkpoint, not a substituted flow weight')
    model = ERAFT({"subtype": "standard"}, n_first_channels=15)
    checkpoint = torch.load(args.eraft_checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval().requires_grad_(False), device


def build_mmseg(args):
    sys.path.insert(0, str(Path(args.mmseg_root).resolve()))
    from mmcv import Config
    from mmseg.apis import inference_segmentor, init_segmentor
    checkpoint = torch.load(args.mmseg_checkpoint, map_location="cpu")
    config = Config.fromstring(checkpoint["meta"]["config"], ".py")
    config.model.decode_head.type = "DepthwiseSeparableASPPHead"
    config.model.decode_head.dropout_ratio = config.model.decode_head.pop("drop_out_ratio")
    config.model.auxiliary_head.dropout_ratio = config.model.auxiliary_head.pop("drop_out_ratio")
    if torch.device(args.mmseg_device).type == "cpu":
        config.model.backbone.norm_cfg.type = "BN"
        config.model.decode_head.norm_cfg.type = "BN"
        config.model.auxiliary_head.norm_cfg.type = "BN"
    # Run the auxiliary network at the native sensor resolution, not the
    # Cityscapes test preset (2048x1024). Only its semantic output is resized.
    config.data.test.pipeline[1].img_scale = (int(args.width), int(args.height))
    model = init_segmentor(config, args.mmseg_checkpoint, device=args.mmseg_device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().requires_grad_(False), inference_segmentor


def resize_flow(flow, shape):
    old_h, old_w = flow.shape[-2:]
    new_h, new_w = shape
    resized = F.interpolate(torch.from_numpy(flow).unsqueeze(0), size=shape, mode="bilinear", align_corners=False)[0]
    resized[0] *= new_w / old_w
    resized[1] *= new_h / old_h
    return resized.numpy().astype(np.float32)


def fixed_cycle_mask(flow_fwd, flow_bwd):
    _, _, height, width = flow_fwd.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=flow_fwd.device), torch.arange(width, device=flow_fwd.device), indexing="ij"
    )
    coords = torch.stack((xx, yy), dim=0).float().unsqueeze(0) + flow_fwd
    grid = torch.stack((
        2 * coords[:, 0] / max(width - 1, 1) - 1,
        2 * coords[:, 1] / max(height - 1, 1) - 1,
    ), dim=-1)
    sampled_bwd = F.grid_sample(flow_bwd, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    residual = torch.linalg.vector_norm(flow_fwd + sampled_bwd, dim=1)
    in_bounds = (
        (coords[:, 0] >= 0) & (coords[:, 0] <= width - 1)
        & (coords[:, 1] >= 0) & (coords[:, 1] <= height - 1)
    )
    # Raw 480x640 pixels; distinct from detector FLOW_CONSISTENCY_EPS in work pixels.
    return (residual < 3.0) & in_bounds


def infer_flow(model, device, reference, target, iterations, work_shape, return_native_mask=False):
    reference = torch.from_numpy(reference).unsqueeze(0).to(device)
    target = torch.from_numpy(target).unsqueeze(0).to(device)
    _, forward_predictions = model(reference, target, iters=iterations)
    _, backward_predictions = model(target, reference, iters=iterations)
    flow_fwd = forward_predictions[-1]
    flow_bwd = backward_predictions[-1]
    mask = fixed_cycle_mask(flow_fwd, flow_bwd)
    native_mask = mask[0].cpu().numpy().astype(np.uint8)
    mask = F.interpolate(mask.float().unsqueeze(1), size=work_shape, mode="nearest")[:, 0].bool()
    result = (resize_flow(flow_fwd[0].cpu().numpy(), work_shape), resize_flow(
        flow_bwd[0].cpu().numpy(), work_shape
    ), mask[0].cpu().numpy().astype(np.uint8))
    return result + (native_mask,) if return_native_mask else result


def infer_semantic(model, inference_segmentor, image_path, shape):
    labels = np.asarray(inference_segmentor(model, str(image_path))[0], dtype=np.int64)
    labels = F.interpolate(
        torch.from_numpy(labels).view(1, 1, *labels.shape).float(), size=shape, mode="nearest"
    )[0, 0].long()
    class_names = [name.lower() for name in model.CLASSES]
    person_index = class_names.index("person")
    car_index = class_names.index("car")
    pedestrian = labels == person_index
    car = labels == car_index
    background = ~(pedestrian | car)
    return torch.stack((background, pedestrian, car)).float().numpy().astype(np.float32)


def project_depth(info, shape):
    # Explicit legacy helper; revised production uses load_historical_depth below.
    points = np.asarray(np.load(info["disparity_path"]), dtype=np.float64)
    height, width = shape
    depth = np.zeros(shape, dtype=np.float32)
    valid = np.zeros(shape, dtype=np.uint8)
    lidar_to_camera = np.linalg.inv(np.asarray(info["image"]["image_0_extrinsic"], dtype=np.float64))
    intrinsic = np.asarray(info["image"]["image_0_intrinsic"], dtype=np.float64)[:3, :3]
    points_h = np.concatenate((points[:, :3], np.ones((len(points), 1))), axis=1)
    camera = points_h @ lidar_to_camera.T
    projected = camera[:, :3] @ intrinsic.T
    z = projected[:, 2]
    uv = projected[:, :2] / np.clip(z[:, None], 1e-6, None)
    raw_h, raw_w = info["image"]["image_shape_0"][:2]
    x = np.rint(uv[:, 0] * width / raw_w).astype(np.int64)
    y = np.rint(uv[:, 1] * height / raw_h).astype(np.int64)
    # Filter to the detector's [1,60)m range before the work-plane Z-buffer,
    # so an out-of-range nearer point cannot erase valid historical depth.
    keep = (z >= 1.0) & (z < 60.0) & np.isfinite(z) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    flat = np.full(height * width, np.inf)
    np.minimum.at(flat, y[keep] * width + x[keep], z[keep])
    finite = np.isfinite(flat)
    depth.reshape(-1)[finite] = flat[finite].astype(np.float32)
    valid.reshape(-1)[finite] = 1
    return depth, valid


def generate(args):
    from al3d_det.utils.historical_depth import load_historical_depth
    from al3d_det.utils.prior_cache_contract import save_prior_cache
    from al3d_det.utils.experiment_identity import repository_identity,fingerprint,sha256_file,write_run_identity
    if (args.motion_scale, args.time_slices) not in SUPPORTED_PROTOCOLS:
        raise ValueError("unsupported MOTION_SCALE/TIME_SLICES protocol")
    eraft, eraft_device = build_eraft(args)
    segmentor, inference_segmentor = build_mmseg(args)
    data_path = Path(args.data_root) / "dsec_detection"
    protocol = f"ms{args.motion_scale}_ts{args.time_slices}"
    work_shape = (round(args.height * args.event_scale), round(args.width * args.event_scale))
    if args.cache_version=='revision_v2' and args.historical_depth_source!='lidar':
        raise ValueError('revised default cache requires verified historical lidar')
    if args.cache_version=='legacy_disparity_v1' and args.historical_depth_source!='legacy_disparity':
        raise ValueError('legacy disparity cache requires explicit legacy source')
    code_identity=repository_identity(PROJECT_ROOT)
    auxiliary_weights={str(p):sha256_file(p) for p in [args.eraft_checkpoint,args.mmseg_checkpoint]}
    with torch.no_grad():
        for sequence in read_sequences(args.data_root, args.split):
            if args.sequence_name and sequence != args.sequence_name:
                continue
            with open(data_path / sequence / f"{sequence}_interpolate_fov_bbox_lidar_check.pkl", "rb") as handle:
                infos = pickle.load(handle)
            output_root = data_path / sequence / "selective_reuse_prior" / args.cache_version / args.historical_depth_source / protocol
            output_root.mkdir(parents=True, exist_ok=True)
            identity_path=write_run_identity(output_root,None,dict(DATA_CONFIG={'DATA_PATH':args.data_root},
                PREPROCESS=vars(args)),'prior_preprocessing',extra={'auxiliary_weights':auxiliary_weights,
                'sequence':sequence,'projection_source':args.historical_depth_source})
            for index in source_indices(len(infos), args.motion_scale):
                info = infos[index]
                sample_idx = int(info["sample_idx"])
                output = output_root / f"{sample_idx:06d}.npz"
                if output.exists():
                    raise FileExistsError(f'preserving existing prior: {output}; use a new cache directory')
                evidence=Path(args.depth_evidence_root)/sequence/'depth_sources.json'
                depth,depth_valid,metadata=load_historical_depth(info,data_path,work_shape,
                    source=args.historical_depth_source,evidence_path=evidence,require_verified=True,
                    reference_timestamp=int(info['time_stamp']))
                raw_sequence = raw_sequence_name_from_image_path(info["image"]["image_0_path"])
                raw_root = Path(args.raw_root) / raw_sequence / "raw_events"
                history_events, target_events, rows = protocol_event_inputs(
                    raw_root, infos, index, args.motion_scale, args.time_slices)
                history_end = rows[0]['reference_timestamp']
                slice_duration = 100000 * args.motion_scale // args.time_slices
                reference = events_to_voxel_grid(
                    history_events, history_end - slice_duration, history_end,
                    args.height, args.width, num_bins=15, normalize=True,
                )
                flow_fwd, flow_bwd, masks, native_masks = [], [], [], []
                for row in rows:
                    begin = row['event_window_start']
                    end = row['event_window_end']
                    target = events_to_voxel_grid(target_events, begin, end, args.height, args.width, num_bins=15, normalize=True)
                    fwd, bwd, mask, native_mask = infer_flow(
                        eraft, eraft_device, reference, target, args.eraft_iters, work_shape,return_native_mask=True
                    )
                    flow_fwd.append(fwd)
                    flow_bwd.append(bwd)
                    masks.append(mask)
                    native_masks.append(native_mask)
                image_path = data_path / info["image"]["image_0_path"]
                semantic = infer_semantic(segmentor, inference_segmentor, image_path, work_shape)
                metadata.update(motion_scale=args.motion_scale,time_slices=args.time_slices,
                    code={k:code_identity[k] for k in ('commit','code_sha256')},
                    preprocessing_identity={'path':str(identity_path),'sha256':sha256_file(identity_path)},
                    semantic_image={'path':str(image_path.resolve()),'sha256':sha256_file(image_path)},
                    configuration_sha256=fingerprint(vars(args)),auxiliary_weights=auxiliary_weights,
                    masks=dict(m_cons_pre_native=[480,640],m_cons_pre_work=list(work_shape),
                               final_mask='computed by detector as pre_work AND work-cycle'))
                payload={
                    "flow_fwd": np.stack(flow_fwd).astype(np.float32),
                    "flow_bwd": np.stack(flow_bwd).astype(np.float32),
                    "m_cons_pre_work": np.stack(masks).astype(np.uint8),
                    "m_cons_pre_native": np.stack(native_masks).astype(np.uint8),
                    "semantic_prior_t0": semantic,
                    "depth_t0": depth,
                    "depth_valid_t0": depth_valid,
                }
                if args.cache_version=='revision_v2':
                    save_prior_cache(output,payload,metadata)
                else:
                    legacy=dict(payload);legacy['m_cons']=legacy.pop('m_cons_pre_work');legacy.pop('m_cons_pre_native')
                    save_prior_npz(output,legacy)
                    with output.with_suffix('.provenance.json').open('x') as handle:
                        import json
                        json.dump(dict(metadata,cache_version=args.cache_version),handle,indent=2)


if __name__ == "__main__":
    generate(parse_args())
