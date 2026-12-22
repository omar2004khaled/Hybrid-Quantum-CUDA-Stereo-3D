"""Phase 1B: Download and quantitatively/visually evaluate stereo dataset candidates."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.datasets.download import (
    download_eth3d_two_view,
    download_middlebury_scenes,
)
from stereo_qaoa.datasets.selection import (
    evaluate_candidate,
    save_candidate_contact_sheet,
    save_metrics_json,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    out_dir = root / "outputs" / "dataset_selection"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download curated Middlebury 2014 candidates (perfect + one imperfect for rectification test)
    mb_scenes = ["Motorcycle", "Adirondack", "Piano", "Vintage", "Backpack"]
    mb_paths = download_middlebury_scenes(mb_scenes, raw_dir, variant="perfect")
    # Also download Motorcycle-imperfect to demonstrate real epipolar rectification later
    download_middlebury_scenes(["Motorcycle"], raw_dir, variant="imperfect")

    # 2. Download ETH3D low-res two-view stereo training set + ground truth
    eth_dir = download_eth3d_two_view(raw_dir)

    candidates: list[tuple[str, str, Path, str, str, str, str, str]] = []
    for name, sdir in mb_paths.items():
        candidates.append((name, "Middlebury2014", sdir, "im0.png", "im1.png", "disp0.pfm", "calib.txt", "mm"))

    # Inspect ETH3D extracted directory structure and select top recognizable scenes
    eth_candidates = ["delivery_area_1l", "facade_1s", "statue_1s", "playground_1l", "terrains_1l", "pipes_1l"]
    eth_train_root = eth_dir / "two_view_training"
    eth_gt_root = eth_dir / "two_view_training_gt"
    if not eth_train_root.exists():
        # Fallback: find where im0.png files live
        for p in sorted(eth_dir.rglob("im0.png")):
            scene_name = p.parent.name
            if scene_name in eth_candidates:
                # Find matching disp0GT.pfm
                gt_candidates = list(eth_dir.rglob(f"{scene_name}/disp0GT.pfm"))
                if gt_candidates:
                    gt_src = gt_candidates[0]
                    gt_dst = p.parent / "disp0GT.pfm"
                    if not gt_dst.exists():
                        gt_dst.write_bytes(gt_src.read_bytes())
                candidates.append(
                    (f"ETH3D-{scene_name}", "ETH3D", p.parent, "im0.png", "im1.png", "disp0GT.pfm", "calib.txt", "m")
                )
    else:
        for scene_name in eth_candidates:
            sdir = eth_train_root / scene_name
            gt_file = eth_gt_root / scene_name / "disp0GT.pfm"
            if sdir.exists() and (sdir / "im0.png").exists():
                if gt_file.exists() and not (sdir / "disp0GT.pfm").exists():
                    (sdir / "disp0GT.pfm").write_bytes(gt_file.read_bytes())
                candidates.append(
                    (f"ETH3D-{scene_name}", "ETH3D", sdir, "im0.png", "im1.png", "disp0GT.pfm", "calib.txt", "m")
                )

    evaluated = []
    metrics_list = []
    for args in candidates:
        scene_id = args[0]
        try:
            m, l_img, r_img, disp_gt, _ = evaluate_candidate(*args)
            evaluated.append((m, l_img, r_img, disp_gt))
            metrics_list.append(m)
            print(
                f"Evaluated {m.scene_id:24s} | {m.width}x{m.height} | "
                f"grad={m.mean_grad_mag:5.1f} | GT={m.gt_valid_pct:5.1f}% | "
                f"Δd={m.disp_dynamic_range:6.1f} | depth_ratio={m.depth_ratio_95_05:4.2f} | "
                f"epi_dy={m.epipolar_dy_median_px:5.3f}px | SCORE={m.suitability_score:5.1f}"
            )
        except Exception as exc:
            print(f"[WARN] Failed evaluating {scene_id}: {exc}")

    # Sort by suitability score descending
    paired = sorted(zip(metrics_list, evaluated), key=lambda x: x[0].suitability_score, reverse=True)
    metrics_sorted = [p[0] for p in paired]
    eval_sorted = [p[1] for p in paired]

    save_metrics_json(metrics_sorted, out_dir / "candidate_metrics.json")
    save_candidate_contact_sheet(eval_sorted, out_dir / "candidates_contact_sheet.png")
    print(f"\nSaved contact sheet to {out_dir / 'candidates_contact_sheet.png'}")
    print(f"Saved metrics JSON to {out_dir / 'candidate_metrics.json'}")


if __name__ == "__main__":
    main()
