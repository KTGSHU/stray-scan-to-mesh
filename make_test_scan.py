#!/usr/bin/env python3
"""
make_test_scan.py - build a fake Stray Scanner recording of a simple room, so you
can check that stray_to_mesh.py works on your laptop before using a real scan.

    python3 make_test_scan.py test_scan
    python3 stray_to_mesh.py test_scan

The room is 4 m x 5 m x 2.5 m with a table (1.0 x 0.6 x 0.75 m) and a box
(0.5 x 0.5 x 0.4 m). It is turned 20 degrees in the ARKit world and the phone
starts 1.4 m above the floor, like a real handheld scan. Files follow the
app's format (docs/format.md): depth in mm at 256x192, confidence 0-2,
odometry.csv with the app's header and pose convention, rgb.mp4 at 1920x1440
(HEVC if ffmpeg with libx265 is installed, otherwise MPEG-4).

It also writes ground_truth.json, which check_test_scan.py uses to score the
result.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import open3d as o3d

RGB_W, RGB_H = 1920, 1440
D_W, D_H = 256, 192
FX = FY = 1450.0
CX, CY = 959.5, 719.5


def box(sx, sy, sz, cx, cy, cz):
    """Axis-aligned box given its size and the center of its bottom face (room frame, Y up)."""
    m = o3d.geometry.TriangleMesh.create_box(sx, sy, sz)
    m.translate((cx - sx / 2, cy, cz - sz / 2))
    return m


def build_room():
    W, D, Hh, t = 4.0, 5.0, 2.5, 0.1
    parts = [
        box(W + 2 * t, t, D + 2 * t, W / 2, -t, D / 2),          # floor (top at y=0)
        box(W + 2 * t, t, D + 2 * t, W / 2, Hh, D / 2),          # ceiling
        box(t, Hh, D, -t / 2, 0, D / 2),                         # wall x=0
        box(t, Hh, D, W + t / 2, 0, D / 2),                      # wall x=W
        box(W, Hh, t, W / 2, 0, -t / 2),                         # wall z=0
        box(W, Hh, t, W / 2, 0, D + t / 2),                      # wall z=D
        box(1.0, 0.75, 0.6, 1.3, 0, 1.4),                        # table (solid block)
        box(0.5, 0.4, 0.5, 3.0, 0, 3.8),                         # box on floor
    ]
    return parts


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_to_quat(R):
    """3x3 rotation -> (x, y, z, w)."""
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return x, y, z, w


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python3 make_test_scan.py <output_folder> [frames]")
    out = sys.argv[1]
    n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 240
    os.makedirs(os.path.join(out, "depth"), exist_ok=True)
    os.makedirs(os.path.join(out, "confidence"), exist_ok=True)
    rng = np.random.default_rng(7)

    # Room frame -> ARKit world: turn 20 deg about Y, put the start camera at the origin.
    yaw_world = math.radians(20.0)
    Rw = rot_y(yaw_world)
    room_center = np.array([2.0, 0.0, 2.5])
    cam_h = 1.4

    def cam_pos_room(k):
        a = 2 * math.pi * k / n_frames
        return room_center + np.array([0.9 * math.cos(a), cam_h + 0.05 * math.sin(3 * a), 1.2 * math.sin(a)])

    p0 = cam_pos_room(0)
    to_world = lambda p: Rw @ (p - p0)

    scene = o3d.t.geometry.RaycastingScene()
    colors = [(170, 150, 120), (235, 235, 235), (120, 160, 200), (200, 120, 120),
              (120, 200, 140), (210, 190, 110), (90, 60, 40), (160, 90, 200)]
    world_parts = []
    for m in build_room():
        v = np.asarray(m.vertices)
        mw = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector((Rw @ (v - p0).T).T), m.triangles)
        world_parts.append(mw)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mw))

    K_d = np.array([[FX * D_W / RGB_W, 0, CX * D_W / RGB_W],
                    [0, FY * D_H / RGB_H, CY * D_H / RGB_H],
                    [0, 0, 1]])
    q_AC = np.diag([1.0, -1.0, -1.0])  # 180 deg about X, as in the app's OdometryEncoder.swift

    tmp = tempfile.mkdtemp()
    odo = ["timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y"]
    gt_poses = []
    for k in range(n_frames):
        a = 2 * math.pi * k / n_frames
        # Look outward and around (two turns), pitched down 20 deg so the floor shows.
        look_yaw = a * 2 + 0.3
        pitch = math.radians(-20 + 8 * math.sin(5 * a))
        fwd_room = np.array([math.cos(look_yaw) * math.cos(pitch), math.sin(pitch),
                             math.sin(look_yaw) * math.cos(pitch)])
        fwd = Rw @ fwd_room
        up_w = np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, up_w); right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R_cv = np.stack([right, down, fwd], 1)        # OpenCV camera -> world
        R_arkit = R_cv @ np.diag([1.0, -1.0, -1.0])   # ARKit camera: x right, y up, z back
        R_written = R_arkit @ q_AC                     # what the app writes
        pos = to_world(cam_pos_room(k))
        T = np.eye(4); T[:3, :3] = R_written; T[:3, 3] = pos
        gt_poses.append(T.tolist())

        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(K_d), o3d.core.Tensor(np.linalg.inv(T)), D_W, D_H)
        hit = scene.cast_rays(rays)
        t_hit = hit["t_hit"].numpy()
        dirs = rays.numpy()[..., 3:]
        pts_w = rays.numpy()[..., :3] + dirs * t_hit[..., None]
        pts_c = (np.linalg.inv(T) @ np.c_[pts_w.reshape(-1, 3), np.ones(D_W * D_H)].T).T[:, 2]
        depth = pts_c.reshape(D_H, D_W)
        depth[~np.isfinite(depth)] = 0
        depth = depth + rng.normal(0, 0.004, depth.shape)
        depth_mm = np.clip(depth * 1000, 0, 65535).astype(np.uint16)
        conf = np.full((D_H, D_W), 2, np.uint8)
        conf[depth > 4.0] = 1
        conf[rng.random(conf.shape) < 0.03] = 0
        # Low-confidence pixels get garbage depth, which the script must drop.
        bad = conf == 0
        depth_mm[bad] = (rng.random(bad.sum()) * 5000).astype(np.uint16)
        cv2.imwrite(os.path.join(out, "depth", f"{k:06d}.png"), depth_mm)
        cv2.imwrite(os.path.join(out, "confidence", f"{k:06d}.png"), conf)

        ids = hit["geometry_ids"].numpy()
        rgb = np.zeros((D_H, D_W, 3), np.uint8)
        for gi, col in enumerate(colors):
            rgb[ids == gi] = col
        rgb = cv2.resize(rgb, (RGB_W, RGB_H), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(tmp, f"{k:06d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        qx, qy, qz, qw = rot_to_quat(R_written)
        odo.append(f"{k / 60:.6f}, {k:06d}, {pos[0]}, {pos[1]}, {pos[2]}, {qx}, {qy}, {qz}, {qw}, "
                   f"{FX}, {FY}, {CX}, {CY}, , ")
        if k % 20 == 0:
            print(f"  frame {k + 1}/{n_frames}", end="\r", flush=True)
    print()

    with open(os.path.join(out, "odometry.csv"), "w") as f:
        f.write("\n".join(odo) + "\n")
    with open(os.path.join(out, "camera_matrix.csv"), "w") as f:
        f.write(f"{FX}, 0.0, {CX}\n0.0, {FY}, {CY}\n0.0, 0.0, 1.0")
    with open(os.path.join(out, "imu.csv"), "w") as f:
        f.write("timestamp, a_x, a_y, a_z, alpha_x, alpha_y, alpha_z\n0.0, 0.0, -9.81, 0.0, 0.0, 0.0, 0.0\n")

    video = os.path.join(out, "rgb.mp4")
    made = False
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "60",
                            "-i", os.path.join(tmp, "%06d.png"), "-c:v", "libx265", "-tag:v", "hvc1",
                            "-pix_fmt", "yuv420p", "-x265-params", "log-level=error", video])
        made = r.returncode == 0
    if not made:
        vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 60, (RGB_W, RGB_H))
        for k in range(n_frames):
            vw.write(cv2.imread(os.path.join(tmp, f"{k:06d}.png")))
        vw.release()
    shutil.rmtree(tmp)

    gt = {"floor_y_arkit": float(-p0[1]), "room_size_m": [4.0, 5.0, 2.5],
          "yaw_deg": 20.0, "poses": gt_poses, "video_codec": "hevc" if made else "mpeg4"}
    with open(os.path.join(out, "ground_truth.json"), "w") as f:
        json.dump(gt, f)
    o3d.io.write_triangle_mesh(os.path.join(out, "ground_truth_room.ply"),
                               sum(world_parts[1:], world_parts[0]))
    print(f"Wrote test scan to {out} ({n_frames} frames, video {gt['video_codec']}).")


if __name__ == "__main__":
    main()
