"""Interactive Open3D 3D Viewer for reconstructed dense RGB point clouds and triangle meshes.

Supports mouse rotation, scroll zooming, and middle-click / Shift+drag panning.
Usage:
    python scripts/view_3d.py outputs/recon_3d/Motorcycle_Hybrid_QPU_pointcloud.ply
    python scripts/view_3d.py outputs/recon_3d/Motorcycle_CUDA_mesh.ply --mesh
"""

from __future__ import annotations

import argparse
from pathlib import Path

import open3d as o3d


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Open3D viewer for stereo 3D reconstructions.")
    parser.add_argument("ply_path", type=Path, help="Path to .ply point cloud or mesh file.")
    parser.add_argument("--mesh", action="store_true", help="Load as a TriangleMesh instead of PointCloud.")
    parser.add_argument("--point-size", type=float, default=2.2, help="Point size in pixels.")
    args = parser.parse_args()

    if not args.ply_path.exists():
        raise FileNotFoundError(f"File not found: {args.ply_path}")

    if args.mesh or args.ply_path.stem.endswith("_mesh"):
        geom = o3d.io.read_triangle_mesh(str(args.ply_path))
        geom.compute_vertex_normals()
        title = f"Open3D Mesh — {args.ply_path.name}"
    else:
        geom = o3d.io.read_point_cloud(str(args.ply_path))
        title = f"Open3D Point Cloud — {args.ply_path.name} ({len(geom.points):,} pts)"

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1280, height=800)
    vis.add_geometry(geom)
    opt = vis.get_render_option()
    opt.background_color = [0.06, 0.06, 0.08]
    opt.point_size = args.point_size
    opt.mesh_show_back_face = True
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
