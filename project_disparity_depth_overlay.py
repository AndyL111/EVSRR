#!/usr/bin/env python3
"""
Standalone utility to project disparity point clouds to a depth map aligned with an image.

Inputs:
- disparity point cloud (.npy), expected shape [N, 3] or [N, >=3] in lidar coordinates
- image (.png)
- optional info pkl that contains calibration metadata

Outputs:
- depth_raw.npy: float32 depth map (H, W)
- depth_vis.png: pseudo-color depth visualization
- overlay.png: depth visualization overlaid on the image

Optional:
- z-buffer switch to choose nearest-depth-per-pixel behavior
- save both z-buffer and non-z-buffer overlays for comparison
"""

from __future__ import annotations

import argparse
import pickle
import struct
import zlib
from pathlib import Path

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

try:
    import pickle5  # type: ignore
except Exception:
    pickle5 = None


def inverse_transform(T: np.ndarray) -> np.ndarray:
    """Inverse of a 4x4 rigid transform."""
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform, got {T.shape}")
    R = T[:3, :3]
    t = T[:3, 3]
    R_inv = np.linalg.inv(R)
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R_inv
    T_inv[:3, 3] = -R_inv @ t
    return T_inv


class SimpleCalibration:
    """Minimal calibration helper aligned with this project's DSEC conventions."""

    def __init__(self, P2: np.ndarray, R0_rect: np.ndarray, Tr_velo_to_cam: np.ndarray):
        self.P2 = np.asarray(P2, dtype=np.float64)  # [3, 4]
        self.R0 = np.asarray(R0_rect, dtype=np.float64)[:3, :3]  # [3, 3]
        self.V2C = np.asarray(Tr_velo_to_cam, dtype=np.float64)[:3, :]  # [3, 4]

    @staticmethod
    def cart_to_hom(pts: np.ndarray) -> np.ndarray:
        return np.hstack((pts, np.ones((pts.shape[0], 1), dtype=pts.dtype)))

    def lidar_to_rect(self, pts_lidar: np.ndarray) -> np.ndarray:
        pts_h = self.cart_to_hom(pts_lidar)
        pts_rect = pts_h @ self.V2C.T
        pts_rect = pts_rect @ self.R0.T
        return pts_rect

    def rect_to_img(self, pts_rect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts_h = self.cart_to_hom(pts_rect)
        pts_2d_h = pts_h @ self.P2.T
        z = pts_h[:, 2]
        uv = (pts_2d_h[:, :2].T / z).T
        depth = pts_2d_h[:, 2] - self.P2.T[3, 2]
        return uv, depth


def points_to_depth_map(
    pts_rect: np.ndarray, img_shape: tuple[int, int], calib: SimpleCalibration, use_zbuffer: bool
) -> np.ndarray:
    """Project 3D points to image plane and fill a depth map."""
    H, W = img_shape
    depth_map = np.zeros((H, W), dtype=np.float32)
    uv, depth = calib.rect_to_img(pts_rect[:, :3])
    iy = np.round(uv[:, 1]).astype(np.int64)
    ix = np.round(uv[:, 0]).astype(np.int64)

    mask = (iy >= 0) & (ix >= 0) & (iy < H) & (ix < W) & np.isfinite(depth) & (depth > 0)
    iy = iy[mask]
    ix = ix[mask]
    depth = depth[mask].astype(np.float32)

    if not use_zbuffer:
        # Keep the existing project behavior: last write wins.
        depth_map[iy, ix] = depth
        return depth_map

    # Z-buffer mode: keep nearest depth at each pixel.
    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    np.minimum.at(zbuf, (iy, ix), depth)
    valid = np.isfinite(zbuf)
    depth_map[valid] = zbuf[valid]
    return depth_map


def infer_sample_idx(disparity_npy: Path) -> int:
    try:
        return int(disparity_npy.stem)
    except ValueError as exc:
        raise ValueError(
            f"Cannot infer sample index from filename '{disparity_npy.name}'. "
            "Please provide --sample-idx explicitly."
        ) from exc


def infer_info_pkl(disparity_npy: Path) -> Path:
    seq_dir = disparity_npy.parent.parent
    seq_name = seq_dir.name
    candidates = [
        seq_dir / f"{seq_name}_interpolate_fov_bbox_lidar_check.pkl",
        seq_dir / f"{seq_name}_fov_bbox_lidar_check.pkl",
    ]
    for p in candidates:
        if p.exists():
            return p

    wildcard = list(seq_dir.glob("*_interpolate_fov_bbox_lidar_check.pkl"))
    if wildcard:
        return wildcard[0]
    raise FileNotFoundError(
        f"Could not infer info pkl under '{seq_dir}'. "
        "Please provide --info-pkl explicitly."
    )


def load_info_record(info_pkl: Path, sample_idx: int) -> dict:
    infos = None
    with info_pkl.open("rb") as f:
        try:
            infos = pickle.load(f)
        except ValueError as exc:
            # Python 3.7's stdlib pickle cannot read protocol 5.
            if "unsupported pickle protocol" in str(exc):
                if pickle5 is None:
                    raise RuntimeError(
                        "This info pkl uses pickle protocol 5, but your Python cannot read it.\n"
                        "Install pickle5 in your current env and rerun:\n"
                        "  pip install pickle5\n"
                        f"File: {info_pkl}"
                    ) from exc
                f.seek(0)
                infos = pickle5.load(f)
            else:
                raise

    if infos is None:
        raise RuntimeError(f"Failed to load info pkl: {info_pkl}")
    if not isinstance(infos, list) or not infos:
        raise ValueError(f"Invalid info pkl format: {info_pkl}")

    for info in infos:
        if int(info.get("sample_idx", -1)) == int(sample_idx):
            return info

    # Fallback: if sample_idx is a valid list index.
    if 0 <= sample_idx < len(infos):
        return infos[sample_idx]

    raise ValueError(f"sample_idx={sample_idx} not found in {info_pkl}")


def build_calibration_from_info(info: dict) -> SimpleCalibration:
    image_meta = info.get("image", {})
    if "image_0_intrinsic" not in image_meta or "image_0_extrinsic" not in image_meta:
        raise KeyError("Info record missing image_0_intrinsic/image_0_extrinsic.")

    P2 = np.asarray(image_meta["image_0_intrinsic"], dtype=np.float64)
    ext = np.asarray(image_meta["image_0_extrinsic"], dtype=np.float64)
    R0_rect = np.eye(4, dtype=np.float64)
    Tr_velo_to_cam = inverse_transform(ext)
    return SimpleCalibration(P2=P2, R0_rect=R0_rect, Tr_velo_to_cam=Tr_velo_to_cam)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_scanlines(raw: bytes, width: int, height: int, bpp: int) -> np.ndarray:
    stride = width * bpp
    out = np.zeros((height, stride), dtype=np.uint8)
    idx = 0
    for y in range(height):
        filter_type = raw[idx]
        idx += 1
        line = np.frombuffer(raw[idx : idx + stride], dtype=np.uint8).copy()
        idx += stride

        if filter_type == 0:
            pass
        elif filter_type == 1:
            line[bpp:] = (line[bpp:] + line[:-bpp]) & 0xFF
        elif filter_type == 2:
            if y > 0:
                line = (line + out[y - 1]) & 0xFF
        elif filter_type == 3:
            left = np.zeros_like(line)
            left[bpp:] = line[:-bpp]
            up = out[y - 1] if y > 0 else 0
            line = (line + ((left + up) // 2)) & 0xFF
        elif filter_type == 4:
            up = out[y - 1] if y > 0 else np.zeros_like(line)
            recon = np.empty_like(line)
            for i in range(stride):
                a = recon[i - bpp] if i >= bpp else 0
                b = int(up[i])
                c = int(up[i - bpp]) if i >= bpp else 0
                recon[i] = (int(line[i]) + _paeth(int(a), b, c)) & 0xFF
            line = recon
        else:
            raise ValueError(f"Unsupported PNG filter type: {filter_type}")
        out[y] = line
    return out


def read_png(path: Path) -> np.ndarray:
    """Read image with OpenCV and return RGB uint8."""
    if cv2 is None:
        raise RuntimeError(
            "OpenCV (cv2) is required to read images in this script. "
            "Please install it in your env: pip install opencv-python"
        )
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image with cv2: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    head = struct.pack(">I", len(payload)) + chunk_type + payload
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return head + struct.pack(">I", crc)


def write_png(path: Path, img: np.ndarray) -> None:
    """Write uint8 PNG (grayscale or RGB) using only stdlib + numpy."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        raise ValueError("PNG writer expects uint8 image array.")
    if arr.ndim == 2:
        color_type = 0
        H, W = arr.shape
        payload = arr
    elif arr.ndim == 3 and arr.shape[2] == 3:
        color_type = 2
        H, W = arr.shape[:2]
        payload = arr
    else:
        raise ValueError(f"Unsupported image shape for PNG writer: {arr.shape}")

    raw_lines = []
    for row in payload:
        raw_lines.append(b"\x00" + row.tobytes())  # filter type 0
    compressed = zlib.compress(b"".join(raw_lines), level=6)

    ihdr = struct.pack(">IIBBBBB", W, H, 8, color_type, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def depth_to_colormap(depth: np.ndarray) -> np.ndarray:
    """Pseudo-color depth map (jet-like), invalid pixels stay black."""
    valid = depth > 0
    vis = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not np.any(valid):
        return vis

    d = depth[valid]
    d_min = np.percentile(d, 2.0)
    d_max = np.percentile(d, 98.0)
    if not np.isfinite(d_min) or not np.isfinite(d_max) or d_max <= d_min:
        d_min = float(np.min(d))
        d_max = float(np.max(d) + 1e-6)

    norm = np.zeros_like(depth, dtype=np.float32)
    norm[valid] = np.clip((depth[valid] - d_min) / (d_max - d_min + 1e-6), 0.0, 1.0)

    x = norm
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    cmap = np.stack([r, g, b], axis=-1)
    vis[valid] = (cmap[valid] * 255.0).astype(np.uint8)
    return vis


def overlay_depth_on_image(image: np.ndarray, depth_vis: np.ndarray, depth: np.ndarray, alpha: float) -> np.ndarray:
    valid = depth > 0
    img = image.astype(np.float32)
    dep = depth_vis.astype(np.float32)
    mask = valid[..., None]
    out = np.where(mask, (1.0 - alpha) * img + alpha * dep, img)
    return np.clip(out, 0, 255).astype(np.uint8)


def compose_preview_triptych(image: np.ndarray, depth_vis: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    """
    Build a single preview image:
    [left: original image | mid: depth colormap | right: overlay].
    """
    h, w = image.shape[:2]
    sep = np.full((h, 4, 3), 255, dtype=np.uint8)
    return np.concatenate([image, sep, depth_vis, sep, overlay], axis=1)


def build_depth_overlay_visualization(
    image: np.ndarray, depth: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Visualization module:
    returns (depth_vis, overlay, preview_triptych).
    """
    depth_vis = depth_to_colormap(depth)
    overlay = overlay_depth_on_image(image, depth_vis, depth, alpha=alpha)
    preview = compose_preview_triptych(image, depth_vis, overlay)
    return depth_vis, overlay, preview


def save_outputs(depth: np.ndarray, image: np.ndarray, alpha: float, out_dir: Path, suffix: str = "") -> None:
    depth_vis = depth_to_colormap(depth)
    overlay = overlay_depth_on_image(image, depth_vis, depth, alpha=alpha)
    preview = compose_preview_triptych(image, depth_vis, overlay)

    suffix_token = f"_{suffix}" if suffix else ""
    np.save(out_dir / f"depth_raw{suffix_token}.npy", depth.astype(np.float32))
    write_png(out_dir / f"depth_vis{suffix_token}.png", depth_vis)
    write_png(out_dir / f"overlay{suffix_token}.png", overlay)
    write_png(out_dir / f"preview_triptych{suffix_token}.png", preview)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project disparity point cloud to aligned depth map and overlay.")
    parser.add_argument("--disparity-npy", type=Path, required=True, help="Path to disparity .npy file.")
    parser.add_argument("--image-path", type=Path, required=True, help="Path to aligned image .png file.")
    parser.add_argument(
        "--info-pkl",
        type=Path,
        default=None,
        help="Optional path to *_interpolate_fov_bbox_lidar_check.pkl. If omitted, auto-inferred.",
    )
    parser.add_argument(
        "--sample-idx",
        type=int,
        default=None,
        help="Optional sample index. If omitted, inferred from disparity filename stem.",
    )
    parser.add_argument(
        "--use-zbuffer",
        action="store_true",
        help="Use z-buffer (nearest depth per pixel). Default is disabled (last write wins).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"D:\phd\code\Ev-Stereo3D\outputs\depth_overlay"),
        help="Output directory.",
    )
    parser.add_argument("--alpha", type=float, default=0.55, help="Overlay alpha in [0,1].")
    parser.add_argument(
        "--save-both",
        action="store_true",
        help="Additionally save both non-zbuffer and z-buffer variants for comparison.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.disparity_npy.exists():
        raise FileNotFoundError(f"Disparity file not found: {args.disparity_npy}")
    if not args.image_path.exists():
        raise FileNotFoundError(f"Image file not found: {args.image_path}")
    if args.image_path.suffix.lower() != ".png":
        raise ValueError("This standalone script currently supports PNG image input only.")
    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError("--alpha must be in [0, 1].")

    sample_idx = args.sample_idx if args.sample_idx is not None else infer_sample_idx(args.disparity_npy)
    info_pkl = args.info_pkl if args.info_pkl is not None else infer_info_pkl(args.disparity_npy)
    if not info_pkl.exists():
        raise FileNotFoundError(f"Info pkl not found: {info_pkl}")

    disparity_np = np.load(args.disparity_npy)
    if disparity_np.ndim != 2 or disparity_np.shape[1] < 3:
        raise ValueError(
            f"Expected disparity npy with shape [N, >=3], got {disparity_np.shape}. "
            "This script expects lidar-like 3D points."
        )
    points_lidar = disparity_np[:, :3].astype(np.float64)

    info = load_info_record(info_pkl, sample_idx=sample_idx)
    calib = build_calibration_from_info(info)
    image = read_png(args.image_path)
    H, W = image.shape[:2]

    pts_rect = calib.lidar_to_rect(points_lidar)
    depth = points_to_depth_map(pts_rect, (H, W), calib, use_zbuffer=args.use_zbuffer)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_outputs(depth, image, alpha=args.alpha, out_dir=args.out_dir, suffix="")

    if args.save_both:
        depth_no = points_to_depth_map(pts_rect, (H, W), calib, use_zbuffer=False)
        depth_ze = points_to_depth_map(pts_rect, (H, W), calib, use_zbuffer=True)
        save_outputs(depth_no, image, alpha=args.alpha, out_dir=args.out_dir, suffix="no_zbuffer")
        save_outputs(depth_ze, image, alpha=args.alpha, out_dir=args.out_dir, suffix="zbuffer")

    print("Done.")
    print(f"disparity_npy : {args.disparity_npy}")
    print(f"image_path    : {args.image_path}")
    print(f"info_pkl      : {info_pkl}")
    print(f"sample_idx    : {sample_idx}")
    print(f"use_zbuffer   : {args.use_zbuffer}")
    print(f"out_dir       : {args.out_dir}")
    print("Generated:")
    print(f"- {args.out_dir / 'depth_raw.npy'}")
    print(f"- {args.out_dir / 'depth_vis.png'}")
    print(f"- {args.out_dir / 'overlay.png'}")
    print(f"- {args.out_dir / 'preview_triptych.png'}")
    if args.save_both:
        print(f"- {args.out_dir / 'overlay_no_zbuffer.png'}")
        print(f"- {args.out_dir / 'overlay_zbuffer.png'}")
        print(f"- {args.out_dir / 'preview_triptych_no_zbuffer.png'}")
        print(f"- {args.out_dir / 'preview_triptych_zbuffer.png'}")


if __name__ == "__main__":
    main()
