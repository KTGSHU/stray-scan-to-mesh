#!/usr/bin/env python3
"""
stray_to_mesh.py - turn a Stray Scanner recording into a 3D mesh and a 2D floor plan.

    python3 stray_to_mesh.py <scan_folder> [options]

Input: one dataset folder copied off the iPhone from the Stray Scanner app
(github.com/strayrobots/scanner, docs/format.md):

    rgb.mp4             color video (HEVC), one frame per depth frame
    depth/000000.png    16-bit depth in millimeters, 256 x 192
    confidence/*.png    0, 1 or 2 per pixel (2 = most confident)
    odometry.csv        timestamp, frame, x, y, z, qx, qy, qz, qw[, fx, fy, cx, cy, ...]
    camera_matrix.csv   3x3 intrinsics (fallback for older recordings)
    imu.csv             not needed here

Output (default: <scan_folder>/output/):

    mesh.ply              colored triangle mesh (open in MeshLab / Blender)
    mesh.stl              same mesh for slicers / CAD (no color)
    floor_plan.png        top-down occupancy map: black = wall/obstacle,
                          white = open floor, gray = not seen
    floor_plan_preview.png  same map, bigger, with camera path and 1 m scale bar
    floor_plan.yaml       ROS map_server style metadata (resolution, origin)
    scan_info.json        everything needed to go from pixels back to meters

Coordinate frame of the outputs: Z is up, the floor is at Z = 0, and the
scene is turned so the main walls line up with X and Y (turn that off with
--no-align). Units are meters.

Pose convention (checked against the app's source, OdometryEncoder.swift): the
app writes ARKit's camera pose already multiplied by a 180 degree turn about X,
so odometry.csv poses are camera-to-world in the OpenCV convention (x right,
y down, z forward) that Open3D expects. ARKit's world frame is gravity aligned
with +Y up, which is what the floor search uses.
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("Missing OpenCV. Run:  pip install opencv-python")
try:
    import open3d as o3d
except ImportError:
    sys.exit("Missing Open3D. Run:  pip install open3d")


# ----------------------------------------------------------------------------
# Reading the dataset
# ----------------------------------------------------------------------------

def quat_to_rot(qx, qy, qz, qw):
    """Unit quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n == 0:
        return np.eye(3)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def read_odometry(scan_dir):
    """Returns a list of dicts with frame name, 4x4 pose (camera to world) and
    optional per-frame intrinsics (in RGB pixel units)."""
    path = os.path.join(scan_dir, "odometry.csv")
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        col = {name: i for i, name in enumerate(header)}
        has_names = all(k in col for k in ("x", "y", "z", "qx", "qy", "qz", "qw"))
        for line in reader:
            vals = [v.strip() for v in line]
            if not vals or all(v == "" for v in vals):
                continue

            def get(name, fallback_index):
                i = col[name] if has_names and name in col else fallback_index
                return vals[i] if i < len(vals) else ""

            x, y, z = float(get("x", 2)), float(get("y", 3)), float(get("z", 4))
            qx, qy, qz, qw = (float(get("qx", 5)), float(get("qy", 6)),
                              float(get("qz", 7)), float(get("qw", 8)))
            T = np.eye(4)
            T[:3, :3] = quat_to_rot(qx, qy, qz, qw)
            T[:3, 3] = (x, y, z)

            frame = get("frame", 1)
            try:
                frame = f"{int(float(frame)):06d}"
            except ValueError:
                frame = f"{len(rows):06d}"

            K = None
            if all(k in col for k in ("fx", "fy", "cx", "cy")):
                try:
                    K = tuple(float(get(k, -1)) for k in ("fx", "fy", "cx", "cy"))
                except ValueError:
                    K = None  # empty columns
            rows.append({"frame": frame, "T_WC": T, "K": K})
    if not rows:
        sys.exit(f"No poses found in {path}")
    return rows


def read_camera_matrix(scan_dir):
    path = os.path.join(scan_dir, "camera_matrix.csv")
    if not os.path.exists(path):
        return None
    M = np.loadtxt(path, delimiter=",")
    return (M[0, 0], M[1, 1], M[0, 2], M[1, 2])


def rgb_video_size(scan_dir):
    path = os.path.join(scan_dir, "rgb.mp4")
    if not os.path.exists(path):
        return None, None
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if w <= 0 or h <= 0:
        return None, None
    return (w, h), n


class VideoFrames:
    """Reads rgb.mp4 one frame at a time, only decoding frames we ask for."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path) if path and os.path.exists(path) else None
        if self.cap is not None and not self.cap.isOpened():
            self.cap = None
        self.pos = 0
        self.ended = self.cap is None

    def get(self, index):
        if self.ended:
            return None
        while self.pos < index:
            if not self.cap.grab():
                self.ended = True
                return None
            self.pos += 1
        ok, img = self.cap.read()
        self.pos += 1
        if not ok:
            self.ended = True
            return None
        return img


# ----------------------------------------------------------------------------
# Fusion
# ----------------------------------------------------------------------------

def fuse(scan_dir, args):
    odo = read_odometry(scan_dir)
    K_file = read_camera_matrix(scan_dir)

    depth_dir = os.path.join(scan_dir, "depth")
    conf_dir = os.path.join(scan_dir, "confidence")
    if not os.path.isdir(depth_dir):
        sys.exit(f"{scan_dir} has no depth/ folder. Is this a Stray Scanner dataset?")

    rgb_size, n_video = rgb_video_size(scan_dir)
    if args.rgb_size:
        rgb_size = tuple(args.rgb_size)
    if rgb_size is None:
        rgb_size = (1920, 1440)
        print("  ! Could not read rgb.mp4 size, assuming 1920x1440 (set --rgb-size W H if wrong).")
    use_color = not args.no_color and n_video is not None
    if not args.no_color and n_video is None:
        print("  ! Could not open rgb.mp4, building an uncolored mesh.")
    if use_color and n_video and abs(n_video - len(odo)) > 2:
        print(f"  ! rgb.mp4 has {n_video} frames but odometry has {len(odo)} rows; colors may be slightly off.")
    video = VideoFrames(os.path.join(scan_dir, "rgb.mp4") if use_color else None)

    # Sparse (hashed) TSDF volume from Open3D's tensor API. The older
    # o3d.pipelines.integration.ScalableTSDFVolume returns an empty mesh in
    # Open3D 0.20.0, which is the only release with wheels for Python 3.13/3.14.
    o3c = o3d.core
    device = o3c.Device("CPU:0")
    volume = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)),
        voxel_size=args.voxel,
        block_resolution=16,
        block_count=args.blocks,
        device=device)

    used = 0
    skipped_missing = 0
    positions = []
    intr_cache = {}
    t0 = time.time()
    frame_ids = list(range(0, len(odo), args.every))
    for count, i in enumerate(frame_ids):
        row = odo[i]
        dpath = os.path.join(depth_dir, row["frame"] + ".png")
        if not os.path.exists(dpath):
            skipped_missing += 1
            continue
        depth_mm = cv2.imread(dpath, cv2.IMREAD_UNCHANGED)
        if depth_mm is None:
            skipped_missing += 1
            continue
        dh, dw = depth_mm.shape[:2]
        depth = depth_mm.astype(np.float32) / 1000.0

        cpath = os.path.join(conf_dir, row["frame"] + ".png")
        if args.confidence > 0 and os.path.exists(cpath):
            conf = cv2.imread(cpath, cv2.IMREAD_UNCHANGED)
            if conf is not None and conf.shape[:2] == depth.shape:
                depth[conf < args.confidence] = 0.0
        depth[(depth < args.min_depth) | (depth > args.max_depth)] = 0.0

        # Intrinsics are given for the RGB image; scale them to the depth image.
        fx, fy, cx, cy = row["K"] if row["K"] else (K_file or (None,) * 4)
        if fx is None:
            sys.exit("No intrinsics found (odometry.csv has no fx/fy/cx/cy and camera_matrix.csv is missing).")
        sx, sy = dw / rgb_size[0], dh / rgb_size[1]
        key = (round(fx * sx, 4), round(fy * sy, 4), round(cx * sx, 4), round(cy * sy, 4))
        if key not in intr_cache:
            intr_cache[key] = o3c.Tensor(np.array([[key[0], 0, key[2]], [0, key[1], key[3]], [0, 0, 1]]),
                                         o3c.float64)
        intr = intr_cache[key]

        color = None
        if use_color:
            bgr = video.get(i)
            if bgr is not None:
                color = cv2.cvtColor(cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA),
                                     cv2.COLOR_BGR2RGB)
        if color is None:
            color = np.full((dh, dw, 3), 180, np.uint8)

        depth_t = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(depth)))
        color_t = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(color, dtype=np.float32) / 255.0))
        extr = o3c.Tensor(np.linalg.inv(row["T_WC"]), o3c.float64)
        blocks = volume.compute_unique_block_coordinates(
            depth_t, intr, extr, 1.0, args.max_depth, args.trunc_voxels)
        volume.integrate(blocks, depth_t, color_t, intr, intr, extr,
                         1.0, args.max_depth, args.trunc_voxels)
        positions.append(row["T_WC"][:3, 3].copy())
        used += 1

        if count % 50 == 0 or count == len(frame_ids) - 1:
            el = time.time() - t0
            rate = (count + 1) / el if el > 0 else 0
            left = (len(frame_ids) - count - 1) / rate if rate > 0 else 0
            print(f"  fusing frame {count + 1}/{len(frame_ids)}  ({rate:.0f} fps, ~{left:.0f}s left)",
                  end="\r", flush=True)
    print()
    if used == 0:
        sys.exit("No frames could be fused. Check that depth/*.png match the frame column in odometry.csv.")
    if skipped_missing:
        print(f"  ! {skipped_missing} frames had no depth image and were skipped.")
    return volume, np.array(positions), used


# ----------------------------------------------------------------------------
# Mesh cleanup
# ----------------------------------------------------------------------------

def clean_mesh(mesh, min_cluster):
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    if min_cluster > 0 and len(mesh.triangles) > 0:
        clusters, counts, _ = mesh.cluster_connected_triangles()
        clusters = np.asarray(clusters)
        counts = np.asarray(counts)
        mesh.remove_triangles_by_mask(counts[clusters] < min_cluster)
        mesh.remove_unreferenced_vertices()
    return mesh


# ----------------------------------------------------------------------------
# Floor and alignment
# ----------------------------------------------------------------------------

def find_floor(points, normals, up_guess, args):
    """Returns (up_vector, floor_offset) so that height = points @ up - floor_offset."""
    up_guess = up_guess / np.linalg.norm(up_guess)
    h = points @ up_guess
    horiz = np.abs(normals @ up_guess) > 0.9 if normals is not None and len(normals) else np.ones(len(points), bool)
    cand = h[horiz]
    if len(cand) < 50:
        cand = h

    if args.floor_height is not None:
        return up_guess, float(args.floor_height), "set by --floor-height"

    # Lowest well-populated horizontal layer = floor candidate.
    bin_w = 0.03
    lo, hi = np.percentile(cand, 0.5), np.percentile(cand, 99.5)
    bins = np.arange(lo - bin_w, hi + 2 * bin_w, bin_w)
    hist, edges = np.histogram(cand, bins)
    thresh = max(0.15 * hist.max(), 30)
    idx = int(np.argmax(hist >= thresh))
    floor_guess = 0.5 * (edges[idx] + edges[idx + 1])

    # Refine with a RANSAC plane on points near that height.
    near = np.abs(h - floor_guess) < 0.08
    if near.sum() >= 100:
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[near]))
        try:
            plane, inliers = pc.segment_plane(distance_threshold=max(0.01, args.voxel),
                                              ransac_n=3, num_iterations=1000)
            n = np.array(plane[:3], float)
            nn = np.linalg.norm(n)
            n /= nn
            d = plane[3] / nn
            if n @ up_guess < 0:
                n, d = -n, -d
            if n @ up_guess > math.cos(math.radians(10)) and len(inliers) > 0.3 * near.sum():
                # plane: n.p + d = 0  ->  height = n.p + d = n.p - (-d)
                return n, float(-d), "RANSAC plane"
        except RuntimeError:
            pass
    return up_guess, float(floor_guess), "height histogram"


def wall_yaw(normals, up):
    """Main wall direction (radians, mod 90 deg) from normals of vertical surfaces."""
    if normals is None or len(normals) == 0:
        return 0.0
    vert = np.abs(normals @ up) < 0.2
    nv = normals[vert]
    if len(nv) < 100:
        return 0.0
    # Build a horizontal basis.
    a = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 0, 1.0])
    e1 = a - (a @ up) * up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    ang = np.arctan2(nv @ e2, nv @ e1)
    # Fold to [0, 90 deg) and find the peak with a circular histogram.
    folded = np.mod(ang * 4, 2 * np.pi)  # 4x angle: 90 deg period becomes 360
    hist, edges = np.histogram(folded, bins=180, range=(0, 2 * np.pi))
    hist = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(7) / 7, "valid")
    k = int(np.argmax(hist))
    return 0.5 * (edges[k] + edges[k + 1]) / 4.0


def alignment_transform(up, floor_offset, yaw, align):
    """4x4 transform from scan world to output frame (Z up, floor at Z=0,
    walls along X/Y when align is True)."""
    up = up / np.linalg.norm(up)
    # Start from ARKit's world X projected onto the floor plane.
    a = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 0, 1.0])
    x = a - (a @ up) * up
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    if align:
        c, s = math.cos(yaw), math.sin(yaw)
        x, y = c * x + s * y, -s * x + c * y
    R = np.stack([x, y, up])  # rows: new axes in world coords
    T = np.eye(4)
    T[:3, :3] = R
    T[2, 3] = -floor_offset
    return T


# ----------------------------------------------------------------------------
# Floor plan
# ----------------------------------------------------------------------------

def floor_plan(points_aligned, cam_aligned, args):
    res = args.map_res
    pts = points_aligned
    z = pts[:, 2]
    obstacle = (z > args.obstacle_min) & (z < args.obstacle_max)
    floor = np.abs(z) < args.floor_tol
    keep = obstacle | floor
    if keep.sum() == 0:
        sys.exit("No floor or obstacle points found for the floor plan. Try --floor-height.")
    xy = pts[keep, :2]
    margin = 3 * res
    xmin, ymin = xy.min(0) - margin
    xmax, ymax = xy.max(0) + margin
    W = int(math.ceil((xmax - xmin) / res))
    H = int(math.ceil((ymax - ymin) / res))
    if W * H > 40_000_000:
        sys.exit(f"Floor plan would be {W}x{H} pixels. Increase --map-res.")

    def to_px(p):
        col = np.floor((p[:, 0] - xmin) / res).astype(int)
        row = np.floor((ymax - p[:, 1]) / res).astype(int)  # +Y is up in the image
        return np.clip(row, 0, H - 1), np.clip(col, 0, W - 1)

    occ_count = np.zeros((H, W), np.int32)
    r, c = to_px(pts[obstacle])
    np.add.at(occ_count, (r, c), 1)
    free_count = np.zeros((H, W), np.int32)
    r, c = to_px(pts[floor])
    np.add.at(free_count, (r, c), 1)

    occupied = occ_count >= args.min_hits
    free = free_count >= 1
    # Fill small holes in the seen floor, then never mark walls as free.
    k = np.ones((3, 3), np.uint8)
    free = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    occupied = cv2.morphologyEx(occupied.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    free &= ~occupied

    img = np.full((H, W), 205, np.uint8)  # unknown
    img[free] = 254
    img[occupied] = 0

    # Preview: scaled up, camera path in red, 1 m scale bar.
    scale = int(np.clip(round(res / 0.0125), 1, 8))  # ~1.25 cm per preview pixel
    prev = cv2.cvtColor(cv2.resize(img, (W * scale, H * scale), interpolation=cv2.INTER_NEAREST),
                        cv2.COLOR_GRAY2BGR)
    if cam_aligned is not None and len(cam_aligned) > 1:
        r, c = to_px(cam_aligned)
        path = np.stack([c * scale + scale // 2, r * scale + scale // 2], 1).astype(np.int32)
        cv2.polylines(prev, [path], False, (40, 40, 220), max(1, scale // 2), cv2.LINE_AA)
        cv2.circle(prev, tuple(path[0]), 3 * max(1, scale // 2), (40, 160, 40), -1)
    # White strip at the bottom with a 1 m scale bar.
    bar_px = int(round(1.0 / res * scale))
    prev = np.vstack([prev, np.full((34, prev.shape[1], 3), 255, np.uint8)])
    x0, y0 = 10, prev.shape[0] - 10
    cv2.line(prev, (x0, y0), (x0 + bar_px, y0), (0, 0, 0), 3)
    cv2.putText(prev, "1 m", (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    meta = {
        "meters_per_pixel": res,
        "width_px": W, "height_px": H,
        "x_min_m": float(xmin), "y_max_m": float(ymax),
        "pixel_to_meters": "x = x_min_m + (col + 0.5) * m_per_px ;  y = y_max_m - (row + 0.5) * m_per_px",
        "origin_bottom_left_m": [float(xmin), float(ymax - H * res)],
        "obstacle_band_m": [args.obstacle_min, args.obstacle_max],
        "occupied_cells": int(occupied.sum()), "free_cells": int(free.sum()),
        "preview_scale": scale,
    }
    return img, prev, meta


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Stray Scanner recording -> mesh (PLY + STL) and 2D floor plan (PNG).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("scan", help="Stray Scanner dataset folder (has rgb.mp4, depth/, odometry.csv)")
    p.add_argument("--out", help="output folder (default: <scan>/output)")
    p.add_argument("--voxel", type=float, default=0.02,
                   help="voxel size in meters. 0.01 for small objects, 0.03-0.05 for a whole house")
    p.add_argument("--every", type=int, default=1, help="use every Nth frame (2-5 is faster)")
    p.add_argument("--confidence", type=int, default=2, choices=[0, 1, 2],
                   help="drop depth pixels below this confidence (2 = only the best)")
    p.add_argument("--max-depth", type=float, default=3.5, help="ignore depth beyond this (m)")
    p.add_argument("--min-depth", type=float, default=0.15, help="ignore depth closer than this (m)")
    p.add_argument("--trunc-voxels", type=float, default=4.0, help="TSDF truncation in voxels")
    p.add_argument("--min-weight", type=float, default=3.0,
                   help="a surface must be seen in at least this many frames to be kept")
    p.add_argument("--blocks", type=int, default=50000,
                   help="starting size of the voxel block table (grows as needed)")
    p.add_argument("--min-cluster", type=int, default=300,
                   help="remove loose mesh pieces with fewer triangles than this (0 = keep all)")
    p.add_argument("--simplify", type=int, default=0,
                   help="reduce the mesh to about this many triangles (0 = no)")
    p.add_argument("--no-color", action="store_true", help="skip the video (faster, gray mesh)")
    p.add_argument("--rgb-size", type=int, nargs=2, metavar=("W", "H"),
                   help="RGB resolution the intrinsics refer to (read from rgb.mp4 by default)")
    p.add_argument("--no-align", action="store_true",
                   help="keep ARKit's yaw (don't turn the walls to line up with X/Y)")
    p.add_argument("--keep-arkit-frame", action="store_true",
                   help="save the mesh in the raw ARKit frame (Y up) instead of Z up / floor at 0")
    p.add_argument("--floor-height", type=float, default=None,
                   help="floor height in the ARKit frame (m, along +Y) if auto-detect fails")
    p.add_argument("--no-floor-plan", action="store_true", help="only make the mesh")
    p.add_argument("--map-res", type=float, default=0.05, help="floor plan meters per pixel")
    p.add_argument("--obstacle-min", type=float, default=0.10,
                   help="lowest height above floor that counts as an obstacle (m)")
    p.add_argument("--obstacle-max", type=float, default=1.80,
                   help="highest height that counts (m). ~0.4 shows only what a robot vacuum hits")
    p.add_argument("--floor-tol", type=float, default=0.05, help="+/- band around floor counted as free (m)")
    p.add_argument("--min-hits", type=int, default=2, help="points needed to mark a map cell occupied")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    scan = os.path.abspath(os.path.expanduser(args.scan))
    if not os.path.isfile(os.path.join(scan, "odometry.csv")):
        sys.exit(f"{scan} has no odometry.csv. Point this at one Stray Scanner dataset folder.")
    out = os.path.abspath(os.path.expanduser(args.out or os.path.join(scan, "output")))
    os.makedirs(out, exist_ok=True)
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    print(f"Open3D {o3d.__version__}, OpenCV {cv2.__version__}, Python {sys.version.split()[0]}")
    print(f"Scan: {scan}")

    t_start = time.time()
    print("1/4 Fusing depth frames (TSDF)...")
    volume, cam_pos, used = fuse(scan, args)

    print("2/4 Extracting mesh...")
    mesh = volume.extract_triangle_mesh(weight_threshold=args.min_weight).to_legacy()
    n_raw = len(mesh.triangles)
    mesh = clean_mesh(mesh, args.min_cluster)
    if len(mesh.triangles) == 0:
        sys.exit("The mesh came out empty. Try --confidence 1, a bigger --max-depth or a bigger --voxel.")

    # Floor / alignment from the mesh vertices (about one per voxel) and their normals.
    mesh.compute_vertex_normals()
    pts = np.asarray(mesh.vertices).copy()
    nrm = np.asarray(mesh.vertex_normals).copy()
    up, floor_off, floor_how = find_floor(pts, nrm, np.array([0.0, 1.0, 0.0]), args)
    yaw = 0.0 if args.no_align else wall_yaw(nrm, up)
    T = alignment_transform(up, floor_off, yaw, not args.no_align)

    if args.simplify and len(mesh.triangles) > args.simplify:
        mesh = mesh.simplify_quadric_decimation(args.simplify)
        mesh = clean_mesh(mesh, 0)

    print("3/4 Saving mesh...")
    mesh_out = o3d.geometry.TriangleMesh(mesh)
    if not args.keep_arkit_frame:
        mesh_out.transform(T)
    mesh_out.compute_vertex_normals()
    mesh_out.compute_triangle_normals()
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.ply"), mesh_out)
    stl_mesh = o3d.geometry.TriangleMesh(mesh_out.vertices, mesh_out.triangles)
    stl_mesh.compute_triangle_normals()
    stl_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(os.path.join(out, "mesh.stl"), stl_mesh)

    info = {
        # Folder name only, so the JSON never records your home directory.
        "scan": os.path.basename(scan),
        "frames_fused": used,
        "voxel_m": args.voxel,
        "triangles_raw": n_raw,
        "triangles_saved": len(mesh_out.triangles),
        "floor_detection": floor_how,
        "up_vector_arkit": [float(v) for v in up],
        "floor_height_arkit_m": floor_off,
        "wall_yaw_deg": math.degrees(yaw),
        "mesh_frame": "arkit (Y up)" if args.keep_arkit_frame else "Z up, floor at Z=0",
        "arkit_to_output_4x4": T.tolist(),
        "versions": {"open3d": o3d.__version__, "opencv": cv2.__version__, "python": sys.version.split()[0]},
    }
    ext = mesh_out.get_axis_aligned_bounding_box().get_extent()
    info["mesh_size_m"] = [round(float(v), 3) for v in ext]

    if not args.no_floor_plan:
        print("4/4 Making floor plan...")
        pts_h = np.c_[pts, np.ones(len(pts))]
        pts_a = (T @ pts_h.T).T[:, :3]
        cam_a = (T @ np.c_[cam_pos, np.ones(len(cam_pos))].T).T[:, :3] if len(cam_pos) else None
        img, prev, meta = floor_plan(pts_a, cam_a, args)
        cv2.imwrite(os.path.join(out, "floor_plan.png"), img)
        cv2.imwrite(os.path.join(out, "floor_plan_preview.png"), prev)
        with open(os.path.join(out, "floor_plan.yaml"), "w") as f:
            ox, oy = meta["origin_bottom_left_m"]
            f.write("image: floor_plan.png\n"
                    f"resolution: {args.map_res}\n"
                    f"origin: [{ox:.4f}, {oy:.4f}, 0.0]\n"
                    "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
        info["floor_plan"] = meta

    with open(os.path.join(out, "scan_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nDone in {time.time() - t_start:.0f}s. {used} frames fused, "
          f"{len(mesh_out.triangles):,} triangles, size {info['mesh_size_m']} m.")
    print(f"Floor found by {floor_how}; walls turned {math.degrees(yaw):.1f} deg.")
    print(f"Files in {out}:")
    for name in ("mesh.ply", "mesh.stl", "floor_plan.png", "floor_plan_preview.png",
                 "floor_plan.yaml", "scan_info.json"):
        if os.path.exists(os.path.join(out, name)):
            print(f"  {name}")
    return info


if __name__ == "__main__":
    main()
