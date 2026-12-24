# Stray Scanner to mesh and floor plan

Turn a recording from [Stray Scanner](https://github.com/strayrobots/scanner) (a free iPhone LiDAR app) into a 3D mesh and a top-down floor plan, on a normal computer with no GPU.

![Floor plan from the built-in test room](example_floor_plan.png)

*Floor plan made from the synthetic test room, with the camera path in red.*

## What you get

- `mesh.ply`: colored 3D mesh (MeshLab, Blender)
- `mesh.stl`: the same mesh for a slicer or CAD
- `floor_plan.png`: top-down map. Black is walls and furniture, white is open floor, gray is not seen
- `floor_plan_preview.png`: bigger copy with the walking path and a 1 m scale bar
- `floor_plan.yaml` and `scan_info.json`: meters per pixel and map origin (ROS map_server format)

Outputs use meters, Z up, floor at Z = 0, with the main walls lined up to X and Y.

## Status

Tested on a synthetic room (room size within 3 cm, mesh within 2 mm). Not yet tested on a real phone scan.

## Setup (Linux)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install open3d opencv-python numpy
```

If `pip install open3d` finds no matching version, your Python is too new for Open3D. Use Python 3.12 instead (for example with `uv venv -p 3.12`).

Check it works with the fake room (about 30 seconds):

```bash
python3 make_test_scan.py test_scan
python3 stray_to_mesh.py test_scan
python3 check_test_scan.py test_scan   # last line should say ALL PASS
```

## Scanning tips

- Walk slowly, 0.5 to 3 m from walls, with the phone tilted a little down so the floor is in view.
- End where you started. Scan one or two rooms per recording, because phone tracking drifts on long scans.
- Copy the recording folder to the computer (for example zip it in the Files app and send it with LocalSend).

## Run

```bash
python3 stray_to_mesh.py path/to/recording
```

Results go to `path/to/recording/output/`. `python3 stray_to_mesh.py -h` lists all options. Useful ones:

| Option | What it does |
|---|---|
| `--voxel 0.01` | finer detail; `0.03` to `0.05` for a whole floor |
| `--every 3` | use every 3rd frame, about 3x faster |
| `--confidence 1` | keep more depth (if the mesh has holes) |
| `--obstacle-max 0.4` | floor plan shows only what a robot vacuum would bump into |
| `--map-res 0.02` | sharper floor plan |
| `--no-color` | skip the video (faster, gray mesh) |

## Notes

- CPU only. In testing it fused 70 to 100 frames a second.
- Open3D 0.20's older `ScalableTSDFVolume` returns empty meshes, so this uses the newer `VoxelBlockGrid`. Tested with Open3D 0.19 and 0.20.
- Your scans can show the inside of your home. Don't commit real recordings or their output to a public repo.

## Related projects

- [robot-vacuum-lift](https://github.com/KTGSHU/robot-vacuum-lift): lifts that carry a robot vacuum between floor levels.
- [deebot-600-uart](https://github.com/KTGSHU/deebot-600-uart): talking to a Deebot 600 over its internal UART.

## License

MIT
