"""Dense RGB 3D Point Cloud, Discontinuity-Aware Surface Mesh, Interactive HTML, and Multi-View Renders.

Uses native CUDA back-projection + Open3D geometry processing + Plotly interactive WebGL HTML.
Strictly avoids hallucinating hidden geometry: depth jumps are masked before surface triangulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import plotly.graph_objects as go

from stereo_qaoa.datasets.pfm import StereoCalibration
from stereo_qaoa.pipeline.cuda_backend import backproject_3d_cuda


@dataclass
class Reconstruction3DStats:
    num_raw_points: int
    num_clean_points: int
    num_mesh_vertices: int
    num_mesh_triangles: int
    backproject_gpu_ms: float
    depth_min_m: float
    depth_max_m: float
    ply_pointcloud_path: str
    ply_mesh_path: str
    render_image_path: str
    interactive_html_path: Optional[str]


def build_3d_reconstruction(
    scene_id: str,
    method: str,
    left_bgr: np.ndarray,
    disparity: np.ndarray,
    calib: StereoCalibration,
    out_dir: Path,
    grad_jump_thresh_px: float = 2.6,
    max_mesh_edge_m: float = 0.055,
    export_html: bool = True,
    html_max_points: int = 85000,
) -> Reconstruction3DStats:
    """Reconstruct dense RGB point cloud & discontinuity-aware 3D mesh from disparity map."""
    out_dir.mkdir(parents=True, exist_ok=True)
    H, W = disparity.shape

    # 1. Native CUDA 3D back-projection
    xyz_grid, gpu_bp_ms = backproject_3d_cuda(disparity, calib, min_disp=1.0)
    rgb_grid = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0

    # 2. Flying-pixel edge mask (removes interpolated mid-air artifacts at steep foreground/background jumps)
    d_f = np.nan_to_num(disparity.astype(np.float32), nan=0.0)
    gx = np.abs(cv2.Sobel(d_f, cv2.CV_32F, 1, 0, ksize=3)) / 4.0
    gy = np.abs(cv2.Sobel(d_f, cv2.CV_32F, 0, 1, ksize=3)) / 4.0
    grad_mag = np.hypot(gx, gy)

    Z = xyz_grid[:, :, 2]
    z_valid_all = Z[np.isfinite(Z) & (Z > 0.2) & (Z < 15.0)]
    if z_valid_all.size == 0:
        raise ValueError(f"No valid 3D points for {scene_id}/{method}")
    z_lo = float(np.percentile(z_valid_all, 0.3))
    z_hi = float(np.percentile(z_valid_all, 99.7))

    # Exclude left stereo-occlusion strip where right camera has no view, plus flying pixels
    valid_mask = (
        np.isfinite(Z)
        & (Z >= z_lo)
        & (Z <= z_hi)
        & (grad_mag <= grad_jump_thresh_px)
    )
    # Trim extreme 3-pixel border
    valid_mask[:3, :] = False
    valid_mask[-3:, :] = False
    valid_mask[:, :3] = False
    valid_mask[:, -3:] = False

    pts_raw = xyz_grid[valid_mask].astype(np.float64)
    cols_raw = rgb_grid[valid_mask].astype(np.float64)
    # Flip Y and Z into intuitive viewer frame (X right, Y up, Z toward camera)
    pts_view = pts_raw.copy()
    pts_view[:, 1] = -pts_view[:, 1]
    pts_view[:, 2] = -pts_view[:, 2]

    # 3. Open3D point cloud + statistical outlier removal + normals
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_view)
    pcd.colors = o3d.utility.Vector3dVector(cols_raw)
    pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.2)
    pcd_clean.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.04, max_nn=24))
    pcd_clean.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))

    ply_pcd_path = out_dir / f"{scene_id}_{method}_pointcloud.ply"
    o3d.io.write_point_cloud(str(ply_pcd_path), pcd_clean, write_ascii=False)

    # 4. Discontinuity-aware 2.5D organized surface mesh (ZERO invented bridging surfaces across occlusions!)
    xyz_view_grid = xyz_grid.astype(np.float64).copy()
    xyz_view_grid[:, :, 1] = -xyz_view_grid[:, :, 1]
    xyz_view_grid[:, :, 2] = -xyz_view_grid[:, :, 2]

    v_idx_map = np.full((H, W), -1, dtype=np.int32)
    valid_coords = np.argwhere(valid_mask)
    v_idx_map[valid_mask] = np.arange(len(valid_coords), dtype=np.int32)

    # Build vectorized grid triangles between valid 2x2 quads whose 3D edges are < max_mesh_edge_m
    v00 = v_idx_map[:-1, :-1]
    v10 = v_idx_map[1:, :-1]
    v01 = v_idx_map[:-1, 1:]
    v11 = v_idx_map[1:, 1:]

    p00 = xyz_view_grid[:-1, :-1]
    p10 = xyz_view_grid[1:, :-1]
    p01 = xyz_view_grid[:-1, 1:]
    p11 = xyz_view_grid[1:, 1:]

    d_00_10 = np.linalg.norm(p00 - p10, axis=2)
    d_00_01 = np.linalg.norm(p00 - p01, axis=2)
    d_10_01 = np.linalg.norm(p10 - p01, axis=2)
    d_11_10 = np.linalg.norm(p11 - p10, axis=2)
    d_11_01 = np.linalg.norm(p11 - p01, axis=2)

    t1_ok = (v00 >= 0) & (v10 >= 0) & (v01 >= 0) & (d_00_10 < max_mesh_edge_m) & (d_00_01 < max_mesh_edge_m) & (d_10_01 < max_mesh_edge_m * 1.45)
    t2_ok = (v11 >= 0) & (v10 >= 0) & (v01 >= 0) & (d_11_10 < max_mesh_edge_m) & (d_11_01 < max_mesh_edge_m) & (d_10_01 < max_mesh_edge_m * 1.45)

    tris1 = np.stack([v00[t1_ok], v10[t1_ok], v01[t1_ok]], axis=1)
    tris2 = np.stack([v11[t2_ok], v01[t2_ok], v10[t2_ok]], axis=1)
    tris = np.concatenate([tris1, tris2], axis=0).astype(np.int32)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(pts_view)
    mesh.vertex_colors = o3d.utility.Vector3dVector(cols_raw)
    mesh.triangles = o3d.utility.Vector3iVector(tris)
    mesh.compute_vertex_normals()

    ply_mesh_path = out_dir / f"{scene_id}_{method}_mesh.ply"
    o3d.io.write_triangle_mesh(str(ply_mesh_path), mesh, write_ascii=False)

    # 5. Crisp multi-angle 3D perspective renders (using clean Z-buffered projection!)
    clean_pts = np.asarray(pcd_clean.points)
    clean_cols = np.asarray(pcd_clean.colors)
    render_path = out_dir / f"{scene_id}_{method}_3d_views.png"
    _render_multi_angle_3d_views(clean_pts, clean_cols, f"{scene_id} — {method} ({len(clean_pts):,} pts)", render_path)

    # 6. Interactive WebGL HTML 3D viewer (rotate/zoom/pan in any browser!)
    html_path: Optional[Path] = None
    if export_html:
        html_path = out_dir / f"{scene_id}_{method}_interactive_3d.html"
        _export_interactive_plotly_3d(clean_pts, clean_cols, f"{scene_id} — {method} 3D Reconstruction", html_path, html_max_points)

    return Reconstruction3DStats(
        num_raw_points=int(len(pts_view)),
        num_clean_points=int(len(clean_pts)),
        num_mesh_vertices=int(len(mesh.vertices)),
        num_mesh_triangles=int(len(mesh.triangles)),
        backproject_gpu_ms=round(gpu_bp_ms, 3),
        depth_min_m=round(z_lo, 3),
        depth_max_m=round(z_hi, 3),
        ply_pointcloud_path=str(ply_pcd_path),
        ply_mesh_path=str(ply_mesh_path),
        render_image_path=str(render_path),
        interactive_html_path=str(html_path) if html_path else None,
    )


def _render_zbuffered_view(
    pts: np.ndarray,
    cols: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    img_w: int = 760,
    img_h: int = 540,
    splat_radius: int = 1,
) -> np.ndarray:
    """Fast, photorealistic Z-buffered perspective point splat renderer (works headless without GPU EGL)."""
    center = np.median(pts, axis=0)
    p = pts - center

    # Rotation around Y (yaw) and X (pitch)
    yr = np.deg2rad(yaw_deg)
    pr = np.deg2rad(pitch_deg)
    Ry = np.array([[np.cos(yr), 0, np.sin(yr)], [0, 1, 0], [-np.sin(yr), 0, np.cos(yr)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pr), -np.sin(pr)], [0, np.sin(pr), np.cos(pr)]])
    p_rot = p @ Ry.T @ Rx.T

    # Place virtual camera back along +Z looking at origin (tight framing for vivid detail)
    extent = float(np.percentile(np.linalg.norm(p_rot, axis=1), 95))
    cam_dist = extent * 1.58
    z_cam = cam_dist - p_rot[:, 2]  # positive depth in front of virtual camera
    valid = z_cam > 0.1
    p_rot = p_rot[valid]
    c_val = cols[valid]
    z_cam = z_cam[valid]

    f = img_w * 0.92
    u = np.rint(f * (p_rot[:, 0] / z_cam) + img_w * 0.5).astype(np.int32)
    v = np.rint(f * (-p_rot[:, 1] / z_cam) + img_h * 0.5).astype(np.int32)

    inb = (u >= splat_radius) & (u < img_w - splat_radius) & (v >= splat_radius) & (v < img_h - splat_radius)
    u, v, z_cam, c_val = u[inb], v[inb], z_cam[inb], c_val[inb]

    # Painter's algorithm (back-to-front sort -> exact Z-buffer occlusion in vectorized NumPy!)
    order = np.argsort(-z_cam)
    u, v, c_val = u[order], v[order], (np.clip(c_val[order], 0, 1) * 255).astype(np.uint8)

    # Dark studio background gradient
    canvas = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    grad_bg = np.linspace(24, 10, img_h, dtype=np.uint8)[:, None, None]
    canvas[:, :, :] = grad_bg

    for dy in range(-splat_radius, splat_radius + 1):
        for dx in range(-splat_radius, splat_radius + 1):
            canvas[v + dy, u + dx] = c_val
    return canvas


def _render_multi_angle_3d_views(pts: np.ndarray, cols: np.ndarray, title: str, out_path: Path) -> None:
    views = [
        ("Front-Left 3/4 View (yaw=-26°, pitch=8°)", -26.0, 8.0),
        ("Front-Right 3/4 View (yaw=+26°, pitch=8°)", 26.0, 8.0),
        ("Elevated Oblique Depth View (yaw=-34°, pitch=24°)", -34.0, 24.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=150)
    for ax, (vtitle, yaw, pitch) in zip(axes, views):
        img = _render_zbuffered_view(pts, cols, yaw_deg=yaw, pitch_deg=pitch)
        ax.imshow(img)
        ax.set_title(vtitle, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.suptitle(title, fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _export_interactive_plotly_3d(
    pts: np.ndarray, cols: np.ndarray, title: str, out_path: Path, max_points: int = 85000
) -> None:
    if len(pts) > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pts), size=max_points, replace=False)
        pts_s = pts[idx]
        cols_s = cols[idx]
    else:
        pts_s = pts
        cols_s = cols

    rgb_strs = [
        f"rgb({int(r*255)},{int(g*255)},{int(b*255)})" for r, g, b in np.clip(cols_s, 0.0, 1.0)
    ]
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=pts_s[:, 0],
                y=pts_s[:, 2],
                z=pts_s[:, 1],
                mode="markers",
                marker=dict(size=1.8, color=rgb_strs, opacity=0.98),
            )
        ]
    )
    fig.update_layout(
        title=title,
        scene=dict(
            aspectmode="data",
            xaxis=dict(title="X (m)", backgroundcolor="rgb(18,18,22)", gridcolor="rgb(50,50,60)"),
            yaxis=dict(title="-Z Depth (m)", backgroundcolor="rgb(18,18,22)", gridcolor="rgb(50,50,60)"),
            zaxis=dict(title="Y (m)", backgroundcolor="rgb(18,18,22)", gridcolor="rgb(50,50,60)"),
            camera=dict(eye=dict(x=-0.9, y=1.4, z=0.45)),
        ),
        paper_bgcolor="rgb(14,14,18)",
        font=dict(color="white"),
        margin=dict(l=0, r=0, b=0, t=38),
    )
    fig.write_html(str(out_path), include_plotlyjs="cdn")
