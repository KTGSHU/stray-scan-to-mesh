#!/usr/bin/env python3
"""
check_test_scan.py - score stray_to_mesh.py's output on the fake room from
make_test_scan.py.

    python3 make_test_scan.py test_scan
    python3 stray_to_mesh.py test_scan
    python3 check_test_scan.py test_scan

Prints PASS or FAIL for: floor height, wall angle, room size, how close the
mesh is to the true room, and whether the floor plan has walls and open floor.
"""

import json
import os
import sys

import cv2
import numpy as np
import open3d as o3d


def main():
    scan = sys.argv[1] if len(sys.argv) > 1 else "test_scan"
    out = os.path.join(scan, "output")
    gt = json.load(open(os.path.join(scan, "ground_truth.json")))
    info = json.load(open(os.path.join(out, "scan_info.json")))
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}: {detail}")

    floor_err = abs(info["floor_height_arkit_m"] - gt["floor_y_arkit"])
    check("floor height", floor_err < 0.02, f"off by {floor_err * 100:.1f} cm")

    yaw = info["wall_yaw_deg"] % 90
    yaw_err = min(abs(yaw - gt["yaw_deg"] % 90), 90 - abs(yaw - gt["yaw_deg"] % 90))
    check("wall angle", yaw_err < 2.0, f"found {yaw:.1f} deg, true {gt['yaw_deg']:.1f} deg")

    size = sorted(info["mesh_size_m"][:2])
    true = sorted(gt["room_size_m"][:2])
    size_err = max(abs(a - b) for a, b in zip(size, true))
    check("room footprint", size_err < 0.1, f"{size[0]:.2f} x {size[1]:.2f} m, true {true[0]} x {true[1]} m")

    mesh = o3d.io.read_triangle_mesh(os.path.join(out, "mesh.ply"))
    T = np.array(info["arkit_to_output_4x4"])
    if info["mesh_frame"].startswith("Z up"):
        mesh.transform(np.linalg.inv(T))  # back to the ARKit frame
    room = o3d.io.read_triangle_mesh(os.path.join(scan, "ground_truth_room.ply"))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(room))
    v = np.asarray(mesh.vertices, np.float32)
    d = scene.compute_distance(o3d.core.Tensor(v)).numpy()
    med, p95 = np.median(d) * 100, np.percentile(d, 95) * 100
    check("mesh accuracy", med < 1.5 and p95 < 4.0, f"median {med:.2f} cm, 95% within {p95:.2f} cm")

    has_color = mesh.has_vertex_colors() and np.asarray(mesh.vertex_colors).std() > 0.02
    check("mesh color", has_color, "colored from rgb.mp4" if has_color else "no color")

    img = cv2.imread(os.path.join(out, "floor_plan.png"), cv2.IMREAD_GRAYSCALE)
    occ, free = (img == 0).mean(), (img == 254).mean()
    fp = info["floor_plan"]
    area = free * fp["width_px"] * fp["height_px"] * fp["meters_per_pixel"] ** 2
    # True open floor: 20 m^2 minus the table (0.6) and box (0.25), minus wall cells.
    check("floor plan", occ > 0.03 and 15 < area < 20.5, f"{occ * 100:.0f}% wall cells, {area:.1f} m^2 open floor")

    stl = o3d.io.read_triangle_mesh(os.path.join(out, "mesh.stl"))
    check("STL file", len(stl.triangles) > 1000, f"{len(stl.triangles):,} triangles")

    print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
