#!/usr/bin/env python3
"""
3D Consistency Eval Protocol v6

Dual-metric evaluation: global (full-frame) + ROI (object-level) grayscale LPIPS.
  For each sampled pred frame:
    → exhaustive search all GT frames for best match (ORB+RANSAC, ROI-verified)
    → if match found: compute two grayscale LPIPS scores
        - global: full-frame 960×540
        - ROI: mean of per-region 64×64 patches (from interest regions)
    → if no match (collapsed): both scores = 0
  → aggregate → score_global + score_roi

Changes from v5: added ROI LPIPS back as second metric alongside full-frame.
Changes from v4: switched LPIPS from ROI-only to full-frame (now both are reported).

Usage:
    python scripts/eval_protocol.py \
        --pred_video shikewei_data/genie3/physics/1st_data/Urban/0039/video_pred.mp4 \
        --gt_bank test_suite_shikewei/physics-3d-0606/1st_data/Urban/0039/gt_bank \
        --num_pred_samples 16 \
        --output outputs/eval/0039_v4_genie3
"""

import argparse
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import lpips


# ─────────────────────────── video_io ───────────────────────────

def sample_pred_frames(video_path: str, num_samples: int) -> tuple[list[np.ndarray], list[int], int]:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total - 1, num_samples, dtype=int).tolist()
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError(f"Failed to read frame {idx} from {video_path}")
        frames.append(frame)
    cap.release()
    return frames, indices, total


def load_gt_frames(gt_bank_dir: str) -> tuple[list[np.ndarray], list[str]]:
    gt_dir = Path(gt_bank_dir)
    paths = sorted(
        [p for p in gt_dir.glob("*.png")] + [p for p in gt_dir.glob("*.jpg")],
        key=lambda p: _extract_index(p.stem),
    )
    frames = []
    names = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to read GT frame {p}")
        frames.append(img)
        names.append(p.name)
    return frames, names


def _extract_index(stem: str) -> int:
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else 0


# ─────────────────── auto region detection ─────────────────────

def auto_detect_regions(
    frame: np.ndarray,
    target_size: tuple[int, int] = (960, 540),
    num_regions: int = 6,
    grid_cols: int = 8,
    grid_rows: int = 5,
    min_kp_per_cell: int = 3,
) -> list[tuple[int, int, int, int]]:
    """Auto-detect high-texture regions using ORB keypoint density on a grid."""
    resized = cv2.resize(frame, target_size)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=3000)
    kps = orb.detect(gray, None)

    w, h = target_size
    cell_w = w // grid_cols
    cell_h = h // grid_rows

    counts = {}
    for kp in kps:
        cx = min(int(kp.pt[0] / cell_w), grid_cols - 1)
        cy = min(int(kp.pt[1] / cell_h), grid_rows - 1)
        counts[(cy, cx)] = counts.get((cy, cx), 0) + 1

    sorted_cells = sorted(counts.items(), key=lambda x: x[1], reverse=True)

    boxes = []
    for (cy, cx), count in sorted_cells[:num_regions]:
        if count < min_kp_per_cell:
            break
        x1 = cx * cell_w
        y1 = cy * cell_h
        x2 = (cx + 1) * cell_w
        y2 = (cy + 1) * cell_h
        boxes.append((x1, y1, x2, y2))

    return boxes


# ─────────────────────────── matcher ───────────────────────────

def _project_box(box, H):
    x1, y1, x2, y2 = box
    corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    px1, py1 = projected.min(axis=0)
    px2, py2 = projected.max(axis=0)
    return (px1, py1, px2, py2)


def _point_in_box(pt, box):
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def _compute_coverage(points, box, grid=3):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return 0.0
    cell_w, cell_h = bw / grid, bh / grid
    occupied = set()
    for pt in points:
        cx = min(int((pt[0] - x1) / cell_w), grid - 1)
        cy = min(int((pt[1] - y1) / cell_h), grid - 1)
        if 0 <= cx < grid and 0 <= cy < grid:
            occupied.add((cy, cx))
    return len(occupied) / (grid * grid)


class ORBMatcher:
    def __init__(self, max_features=5000, ratio_test=0.75, ransac_threshold=5.0):
        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ratio_test = ratio_test
        self.ransac_threshold = ransac_threshold

    def match(self, img1: np.ndarray, img2: np.ndarray, interest_boxes: list[tuple]) -> dict:
        """Match img1 (GT) against img2 (pred) with ROI verification."""
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        kp1, des1 = self.orb.detectAndCompute(gray1, None)
        kp2, des2 = self.orb.detectAndCompute(gray2, None)

        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return self._empty_result(len(interest_boxes))

        matches = self.bf.knnMatch(des1, des2, k=2)

        good = []
        for pair in matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self.ratio_test * n.distance:
                    good.append(m)

        num_good = len(good)
        if num_good < 4:
            return self._empty_result(len(interest_boxes))

        pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

        H, inlier_mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, self.ransac_threshold)

        if inlier_mask is None:
            return self._empty_result(len(interest_boxes))

        inlier_mask = inlier_mask.ravel().astype(bool)
        inlier_pts1 = pts1[inlier_mask]
        inlier_pts2 = pts2[inlier_mask]
        num_global_inliers = int(inlier_mask.sum())

        if H is not None and num_global_inliers > 0:
            projected_pts = cv2.perspectiveTransform(
                inlier_pts1.reshape(-1, 1, 2), H
            ).reshape(-1, 2)
            reproj_errors = np.linalg.norm(projected_pts - inlier_pts2, axis=1)
        else:
            reproj_errors = np.array([999.0])

        global_inlier_ratio = num_global_inliers / num_good if num_good > 0 else 0.0

        projected_boxes = []
        verified_total = 0
        per_region_verified = [0] * len(interest_boxes)
        all_verified_gt_pts = []
        all_verified_reproj = []
        region_coverages = []

        for ri, gt_box in enumerate(interest_boxes):
            if H is not None:
                proj_box = _project_box(gt_box, H)
            else:
                proj_box = gt_box
            projected_boxes.append(proj_box)

            verified_gt_pts_this = []
            verified_reproj_this = []

            for i in range(num_global_inliers):
                p1 = inlier_pts1[i]
                p2 = inlier_pts2[i]
                if _point_in_box(p1, gt_box) and _point_in_box(p2, proj_box):
                    verified_total += 1
                    per_region_verified[ri] += 1
                    verified_gt_pts_this.append(p1)
                    verified_reproj_this.append(reproj_errors[i])
                    all_verified_gt_pts.append(p1)
                    all_verified_reproj.append(reproj_errors[i])

            cov = _compute_coverage(verified_gt_pts_this, gt_box) if verified_gt_pts_this else 0.0
            region_coverages.append(cov)

        region_inlier_ratio = verified_total / num_good if num_good > 0 else 0.0
        mean_coverage = float(np.mean(region_coverages)) if region_coverages else 0.0

        if all_verified_reproj:
            local_reproj_median = float(np.median(all_verified_reproj))
        else:
            local_reproj_median = 999.0

        img_diag = math.sqrt(img1.shape[1]**2 + img1.shape[0]**2)
        local_reproj_norm = local_reproj_median / img_diag

        return {
            "num_global_inliers": num_global_inliers,
            "num_good_matches": num_good,
            "global_inlier_ratio": round(global_inlier_ratio, 4),
            "verified_region_inliers": verified_total,
            "per_region_verified": per_region_verified,
            "region_inlier_ratio": round(region_inlier_ratio, 4),
            "region_coverage": round(mean_coverage, 4),
            "region_coverages": [round(c, 4) for c in region_coverages],
            "local_reproj_median": round(local_reproj_median, 4),
            "local_reproj_norm": round(local_reproj_norm, 6),
            "mean_reprojection_error": round(float(reproj_errors.mean()), 4) if len(reproj_errors) > 0 else 999.0,
            "homography": H,
            "projected_boxes": projected_boxes,
            "inlier_pts1": inlier_pts1,
            "inlier_pts2": inlier_pts2,
        }

    def _empty_result(self, num_regions=0):
        return {
            "num_global_inliers": 0,
            "num_good_matches": 0,
            "global_inlier_ratio": 0.0,
            "verified_region_inliers": 0,
            "per_region_verified": [0] * num_regions,
            "region_inlier_ratio": 0.0,
            "region_coverage": 0.0,
            "region_coverages": [0.0] * num_regions,
            "local_reproj_median": 999.0,
            "local_reproj_norm": 1.0,
            "mean_reprojection_error": 999.0,
            "homography": None,
            "projected_boxes": [],
            "inlier_pts1": np.array([]),
            "inlier_pts2": np.array([]),
        }


def compute_match_score(result: dict) -> float:
    return (
        2.0 * result["region_inlier_ratio"]
        + 1.0 * math.log1p(result["verified_region_inliers"])
        + 1.0 * result["region_coverage"]
        - 1.0 * result["local_reproj_norm"]
        + 0.2 * result["global_inlier_ratio"]
    )


# ──────────────────── retrieval (pred → GT, exhaustive) ────────────────────

def retrieve_pred_to_gt(
    pred_frames: list[np.ndarray],
    gt_frames: list[np.ndarray],
    gt_interest_regions: list[list[tuple]],
    matcher: ORBMatcher,
    target_size: tuple[int, int] = (960, 540),
    min_match_score: float = 3.0,
) -> list[dict]:
    """For each pred frame, find the best matching GT frame (exhaustive)."""
    pred_resized = [cv2.resize(f, target_size) for f in pred_frames]
    gt_resized = [cv2.resize(f, target_size) for f in gt_frames]

    results = []
    for pi in range(len(pred_frames)):
        best_score = -1e9
        best_gt_idx = 0
        best_result = None

        for gi in range(len(gt_frames)):
            match_result = matcher.match(gt_resized[gi], pred_resized[pi], gt_interest_regions[gi])
            score = compute_match_score(match_result)
            if score > best_score:
                best_score = score
                best_gt_idx = gi
                best_result = match_result

        if best_result is None:
            best_result = matcher._empty_result(0)

        collapsed = best_score < min_match_score

        results.append({
            "pred_sample_idx": pi,
            "gt_frame_idx": best_gt_idx,
            "match_score": best_score,
            "match_result": best_result,
            "collapsed": collapsed,
        })

        tag = "COLLAPSED" if collapsed else ""
        print(f"  pred_{pi:3d} → gt_{best_gt_idx:3d}  "
              f"score={best_score:.3f}  "
              f"verified={best_result['verified_region_inliers']:3d}  "
              f"ratio={best_result['region_inlier_ratio']:.3f}  "
              f"cov={best_result['region_coverage']:.3f}  "
              f"reproj_n={best_result['local_reproj_norm']:.4f}"
              f"  {tag}")

    return results


# ─────────────────────────── loss (LPIPS) ───────────────────────

_lpips_model = None
_lpips_device = None

def _get_lpips_model():
    global _lpips_model, _lpips_device
    if _lpips_model is None:
        _lpips_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _lpips_model = lpips.LPIPS(net="alex", verbose=False).to(_lpips_device)
        _lpips_model.eval()
    return _lpips_model, _lpips_device


def _reinhard_color_transfer(src_bgr, ref_bgr):
    """Reinhard color transfer: align src's color distribution to ref's in LAB space.
    Both inputs are uint8 BGR. Returns uint8 BGR."""
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for ch in range(3):
        s_mean, s_std = src_lab[:, :, ch].mean(), src_lab[:, :, ch].std() + 1e-6
        r_mean, r_std = ref_lab[:, :, ch].mean(), ref_lab[:, :, ch].std() + 1e-6
        src_lab[:, :, ch] = (src_lab[:, :, ch] - s_mean) * (r_std / s_std) + r_mean
    src_lab = np.clip(src_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(src_lab, cv2.COLOR_LAB2BGR)


def _crop_gray_patch(img, box, patch_size=64):
    """Crop region, convert to grayscale 3-ch, return LPIPS-ready tensor."""
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = cv2.resize(img[y1:y2, x1:x2], (patch_size, patch_size))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray3 = np.stack([gray] * 3, axis=-1)
    return torch.from_numpy(gray3).permute(2, 0, 1).float() / 255.0 * 2.0 - 1.0


def compute_batch_losses(
    pred_frames: list[np.ndarray],
    gt_frames: list[np.ndarray],
    matches: list[dict],
    gt_interest_regions: list[list[tuple]],
    target_size: tuple[int, int],
    patch_size: int = 64,
) -> None:
    """Compute dual LPIPS: full-frame (global) + ROI patches (local), both grayscale."""
    model, device = _get_lpips_model()

    # ── full-frame batch ──
    ff_pred, ff_gt = [], []
    ff_map = []

    # ── ROI patch batch ──
    roi_pred, roi_gt = [], []
    roi_map = []  # (match_idx, region_idx)

    for mi, m in enumerate(matches):
        if m.get("collapsed"):
            m["loss_detail"] = {
                "lpips_global": 1.0, "lpips_roi": 1.0,
                "mean_lpips": 1.0, "mean_lpips_ct": 1.0,
                "mean_mse_rgb": 1.0, "mean_mse_gray": 1.0,
            }
            continue

        pi = m["pred_sample_idx"]
        gi = m["gt_frame_idx"]
        pred_resized = cv2.resize(pred_frames[pi], target_size)
        gt_resized = cv2.resize(gt_frames[gi], target_size)

        # full-frame grayscale tensors
        pred_gray = cv2.cvtColor(pred_resized, cv2.COLOR_BGR2GRAY)
        gt_gray = cv2.cvtColor(gt_resized, cv2.COLOR_BGR2GRAY)
        pred_g3 = np.stack([pred_gray] * 3, axis=-1)
        gt_g3 = np.stack([gt_gray] * 3, axis=-1)
        ff_pred.append(torch.from_numpy(pred_g3).permute(2, 0, 1).float() / 255.0 * 2.0 - 1.0)
        ff_gt.append(torch.from_numpy(gt_g3).permute(2, 0, 1).float() / 255.0 * 2.0 - 1.0)
        ff_map.append(mi)

        # ROI patch tensors
        mr = m["match_result"]
        gt_boxes = gt_interest_regions[gi]
        proj_boxes = mr.get("projected_boxes", gt_boxes)
        for ri, (gt_box, pred_box) in enumerate(zip(gt_boxes, proj_boxes)):
            gt_patch = _crop_gray_patch(gt_resized, gt_box, patch_size)
            pred_patch = _crop_gray_patch(pred_resized, pred_box, patch_size)
            if gt_patch is not None and pred_patch is not None:
                roi_gt.append(gt_patch)
                roi_pred.append(pred_patch)
                roi_map.append((mi, ri))

    # ── GPU forward: full-frame ──
    ff_lpips = {}
    if ff_pred:
        pred_t = torch.stack(ff_pred).to(device)
        gt_t = torch.stack(ff_gt).to(device)
        with torch.no_grad():
            vals = model(pred_t, gt_t).squeeze().cpu().numpy()
        if vals.ndim == 0:
            vals = np.array([float(vals)])
        for idx, mi in enumerate(ff_map):
            ff_lpips[mi] = float(vals[idx])

    # ── GPU forward: ROI patches ──
    roi_lpips_per_region = {}
    if roi_pred:
        pred_t = torch.stack(roi_pred).to(device)
        gt_t = torch.stack(roi_gt).to(device)
        with torch.no_grad():
            vals = model(pred_t, gt_t).squeeze().cpu().numpy()
        if vals.ndim == 0:
            vals = np.array([float(vals)])
        for idx, (mi, ri) in enumerate(roi_map):
            roi_lpips_per_region.setdefault(mi, []).append(float(vals[idx]))

    # ── assemble loss_detail ──
    for mi, m in enumerate(matches):
        if m.get("collapsed"):
            continue
        lpips_g = ff_lpips.get(mi, 1.0)
        roi_vals = roi_lpips_per_region.get(mi, [1.0])
        lpips_r = float(np.mean(roi_vals))
        m["loss_detail"] = {
            "lpips_global": round(lpips_g, 4),
            "lpips_roi": round(lpips_r, 4),
            "mean_lpips": round(lpips_g, 4),
            "mean_lpips_ct": 0.0,
            "mean_mse_rgb": 0.0,
            "mean_mse_gray": 0.0,
        }


# ─────────────────────────── aggregation ───────────────────────

def aggregate(matches: list[dict]) -> dict:
    """Dual scoring: global (full-frame) + ROI (object-level)."""
    scores_global = []
    scores_roi = []
    num_collapsed = 0

    for m in matches:
        if m.get("collapsed"):
            m["frame_score_global"] = 0.0
            m["frame_score_roi"] = 0.0
            m["frame_score"] = 0.0
            num_collapsed += 1
        else:
            ld = m["loss_detail"]
            m["frame_score_global"] = max(0.0, 1.0 - ld["lpips_global"])
            m["frame_score_roi"] = max(0.0, 1.0 - ld["lpips_roi"])
            m["frame_score"] = m["frame_score_global"]
        scores_global.append(m["frame_score_global"])
        scores_roi.append(m["frame_score_roi"])

    num_total = len(matches)
    num_matched = num_total - num_collapsed
    score_global = round(float(np.mean(scores_global)), 4) if scores_global else 0.0
    score_roi = round(float(np.mean(scores_roi)), 4) if scores_roi else 0.0

    matched = [m for m in matches if not m.get("collapsed")]
    mean_lpips_global = round(float(np.mean([m["loss_detail"]["lpips_global"] for m in matched])), 4) if matched else 1.0
    mean_lpips_roi = round(float(np.mean([m["loss_detail"]["lpips_roi"] for m in matched])), 4) if matched else 1.0

    return {
        "score_global": score_global,
        "score_roi": score_roi,
        "final_score": score_global,
        "mean_lpips_global": mean_lpips_global,
        "mean_lpips_roi": mean_lpips_roi,
        "mean_lpips": mean_lpips_global,
        "num_matched": num_matched,
        "num_collapsed": num_collapsed,
        "num_total": num_total,
        "matched_ratio": round(num_matched / num_total, 4) if num_total > 0 else 0.0,
    }


# ─────────────────────────── visualize ───────────────────────────

def _scale_boxes(boxes, src_wh, dst_wh):
    sw, sh = src_wh
    dw, dh = dst_wh
    sx, sy = dw / sw, dh / sh
    return [(int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)) for (x1, y1, x2, y2) in boxes]


def draw_match_debug(pred_img, gt_img, match_result, gt_boxes, match_target_size, viz_size=(640, 360)):
    """Pred on left, GT on right with green boxes, pred side with yellow projected boxes."""
    pred_vis = cv2.resize(pred_img.copy(), viz_size)
    gt_vis = cv2.resize(gt_img.copy(), viz_size)

    gt_boxes_vis = _scale_boxes(gt_boxes, match_target_size, viz_size)
    for (bx1, by1, bx2, by2) in gt_boxes_vis:
        cv2.rectangle(gt_vis, (bx1, by1), (bx2, by2), (0, 255, 0), 2)

    proj_boxes = match_result.get("projected_boxes", [])
    if proj_boxes:
        proj_boxes_vis = _scale_boxes(proj_boxes, match_target_size, viz_size)
        for (bx1, by1, bx2, by2) in proj_boxes_vis:
            bx1 = max(0, min(bx1, viz_size[0] - 1))
            by1 = max(0, min(by1, viz_size[1] - 1))
            bx2 = max(0, min(bx2, viz_size[0] - 1))
            by2 = max(0, min(by2, viz_size[1] - 1))
            cv2.rectangle(pred_vis, (bx1, by1), (bx2, by2), (0, 255, 255), 2)

    canvas = np.hstack([pred_vis, gt_vis])

    mr = match_result
    label = (f"verified={mr['verified_region_inliers']} "
             f"ratio={mr['region_inlier_ratio']:.3f} "
             f"cov={mr['region_coverage']:.2f} "
             f"reproj_n={mr['local_reproj_norm']:.4f}")
    cv2.putText(canvas, label, (10, viz_size[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return canvas


def save_debug_frames(
    output_dir: Path,
    pred_frames: list[np.ndarray],
    gt_frames: list[np.ndarray],
    pred_indices: list[int],
    matches: list[dict],
    gt_interest_regions: list[list[tuple]],
    match_target_size: tuple[int, int],
):
    debug_dir = output_dir / "debug_matches"
    debug_dir.mkdir(parents=True, exist_ok=True)

    for m in matches:
        pi = m["pred_sample_idx"]
        gi = m["gt_frame_idx"]
        pred_img = pred_frames[pi]
        gt_img = gt_frames[gi]

        debug_img = draw_match_debug(
            pred_img, gt_img, m["match_result"],
            gt_interest_regions[gi], match_target_size,
        )
        if m.get("collapsed"):
            cv2.putText(debug_img, "COLLAPSED",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        pred_frame_idx = pred_indices[pi]
        cv2.imwrite(str(debug_dir / f"pred{pred_frame_idx:04d}_gt{gi:03d}.png"), debug_img)


def generate_html(
    output_dir: Path,
    matches: list[dict],
    pred_indices: list[int],
    metrics: dict,
    config: dict,
):
    html_parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>3D Consistency Eval v6</title>",
        "<style>",
        "body{font-family:monospace;margin:20px;background:#1a1a2e;color:#eee}",
        "table{border-collapse:collapse;margin:10px 0}",
        "td,th{border:1px solid #444;padding:6px 10px;text-align:center}",
        "th{background:#16213e}",
        ".valid{color:#0f0}.invalid{color:#f55}",
        "img{max-width:900px;height:auto}",
        ".card{background:#16213e;padding:15px;margin:10px 0;border-radius:8px}",
        "h1,h2{color:#e94560}",
        "</style></head><body>",
        "<h1>3D Consistency Eval v6 (dual: global + ROI)</h1>",
        "<div class='card'>",
        f"<b>Pred video:</b> {config.get('pred_video','')}<br>",
        f"<b>GT bank:</b> {config.get('gt_bank','')}<br>",
        f"<b>Pred samples:</b> {config.get('num_pred_samples','')}<br>",
        "</div>",
        "<div class='card'>",
        "<h2>Metrics</h2>",
        f"<b>Score (Global):</b> {metrics['score_global']:.4f}<br>",
        f"<b>Score (ROI):</b> {metrics['score_roi']:.4f}<br>",
        f"<b>Matched:</b> {metrics['num_matched']}/{metrics['num_total']}<br>",
        f"<b>Collapsed:</b> {metrics['num_collapsed']}<br>",
        "</div>",
        "<h2>Per-Frame Results</h2>",
        "<table><tr><th>#</th><th>Pred Frame</th><th>GT#</th><th>Match Score</th>"
        "<th>Verified</th><th>Coverage</th>"
        "<th>Global</th><th>ROI</th><th>Status</th></tr>",
    ]

    for m in matches:
        mr = m["match_result"]
        pi = m["pred_sample_idx"]
        pred_frame_idx = pred_indices[pi]
        if m.get("collapsed"):
            status_cls = "invalid"
            status_text = "COLLAPSED"
        else:
            status_cls = "valid"
            status_text = "OK"
        ld = m["loss_detail"]
        html_parts.append(
            f"<tr>"
            f"<td>{pi}</td>"
            f"<td>{pred_frame_idx}</td>"
            f"<td>gt_{m['gt_frame_idx']:03d}</td>"
            f"<td>{m['match_score']:.3f}</td>"
            f"<td>{mr['verified_region_inliers']}</td>"
            f"<td>{mr['region_coverage']:.3f}</td>"
            f"<td>{m['frame_score_global']:.4f}</td>"
            f"<td>{m['frame_score_roi']:.4f}</td>"
            f"<td class='{status_cls}'>{status_text}</td>"
            f"</tr>"
        )

    html_parts.append("</table>")
    html_parts.append("<h2>Visual Matches</h2>")

    for m in matches:
        pi = m["pred_sample_idx"]
        gi = m["gt_frame_idx"]
        pred_frame_idx = pred_indices[pi]
        collapsed = m.get("collapsed", False)
        status = "COLLAPSED" if collapsed else "OK"
        html_parts.append(
            f"<div class='card'>"
            f"<b>Pred {pred_frame_idx}</b> → GT {gi} | "
            f"Match={m['match_score']:.3f} | "
            f"Global={m['frame_score_global']:.4f} | "
            f"ROI={m['frame_score_roi']:.4f} | {status}"
            f"<br><img src='debug_matches/pred{pred_frame_idx:04d}_gt{gi:03d}.png'>"
            f"</div>"
        )

    html_parts.append("</body></html>")

    with open(output_dir / "index.html", "w") as f:
        f.write("\n".join(html_parts))


# ─────────────────────────── main ───────────────────────────

def main():
    parser = argparse.ArgumentParser(description="3D Consistency Eval Protocol v6")
    parser.add_argument("--pred_video", required=True)
    parser.add_argument("--gt_bank", required=True)
    parser.add_argument("--num_pred_samples", type=int, default=16)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_features", type=int, default=5000)
    parser.add_argument("--min_match_score", type=float, default=3.0)
    parser.add_argument("--num_regions", type=int, default=6)
    parser.add_argument("--grid_cols", type=int, default=8)
    parser.add_argument("--grid_rows", type=int, default=5)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    match_target_size = (960, 540)

    print(f"[1/5] Sampling {args.num_pred_samples} pred frames...")
    pred_frames, pred_indices, total_frames = sample_pred_frames(args.pred_video, args.num_pred_samples)
    pred_h, pred_w = pred_frames[0].shape[:2]
    print(f"  Total frames: {total_frames}, sampled {len(pred_frames)}")
    print(f"  Pred resolution: {pred_w}x{pred_h}")

    print(f"[2/5] Loading GT frame bank...")
    gt_frames, gt_names = load_gt_frames(args.gt_bank)
    gt_h, gt_w = gt_frames[0].shape[:2]
    print(f"  Loaded {len(gt_frames)} GT frames ({gt_w}x{gt_h})")

    ann_path = Path(args.gt_bank) / "annotations.json"
    manual_annotations = None
    if ann_path.exists():
        with open(ann_path) as f:
            manual_annotations = json.load(f)
        print(f"[3/5] Using manual annotations from {ann_path}")
    else:
        print(f"[3/5] Auto-detecting {args.num_regions} interest regions per GT frame...")

    gt_interest_regions = []
    for gi, gt in enumerate(gt_frames):
        if manual_annotations:
            fn = gt_names[gi]
            ann_boxes = manual_annotations.get("roi_regions", {}).get(fn, [])
            ann_w = manual_annotations.get("image_width", gt_w)
            ann_h = manual_annotations.get("image_height", gt_h)
            sx = match_target_size[0] / ann_w
            sy = match_target_size[1] / ann_h
            regions = [
                (int(b["bbox_xyxy"][0] * sx), int(b["bbox_xyxy"][1] * sy),
                 int(b["bbox_xyxy"][2] * sx), int(b["bbox_xyxy"][3] * sy))
                for b in ann_boxes
            ]
        else:
            regions = auto_detect_regions(
                gt, target_size=match_target_size,
                num_regions=args.num_regions,
                grid_cols=args.grid_cols,
                grid_rows=args.grid_rows,
            )
        gt_interest_regions.append(regions)
        print(f"  gt_{gi:3d}: {len(regions)} regions{'  [manual]' if manual_annotations else ''}")

    print(f"[4/5] Matching pred→GT (exhaustive, {len(pred_frames)}×{len(gt_frames)}={len(pred_frames)*len(gt_frames)} pairs)...")
    matcher = ORBMatcher(max_features=args.max_features)
    matches = retrieve_pred_to_gt(
        pred_frames, gt_frames,
        gt_interest_regions, matcher,
        target_size=match_target_size,
        min_match_score=args.min_match_score,
    )

    print(f"\n[5/5] Computing LPIPS (global full-frame + ROI patches, grayscale, batched on GPU)...")
    compute_batch_losses(
        pred_frames, gt_frames, matches,
        gt_interest_regions, match_target_size,
    )
    for m in matches:
        pi = m["pred_sample_idx"]
        ld = m["loss_detail"]
        tag = "COLLAPSED" if m.get("collapsed") else ""
        print(f"  pred_{pi:3d}: Global={ld['lpips_global']:.4f}  ROI={ld['lpips_roi']:.4f}  {tag}")

    print(f"\nAggregating...")
    metrics = aggregate(matches)

    print(f"\n  Score (Global): {metrics['score_global']:.4f}  (full-frame grayscale LPIPS)")
    print(f"  Score (ROI):    {metrics['score_roi']:.4f}  (object-level patch LPIPS)")
    print(f"  Matched:        {metrics['num_matched']}/{metrics['num_total']}")
    print(f"  Collapsed:      {metrics['num_collapsed']}")

    print(f"\nSaving outputs to {output_dir}...")

    alignment = {
        "pred_video": str(args.pred_video),
        "gt_bank": str(args.gt_bank),
        "num_pred_samples": args.num_pred_samples,
        "sampled_pred_indices": pred_indices,
        "config": {
            "max_features": args.max_features,
            "min_match_score": args.min_match_score,
            "num_regions": args.num_regions,
            "grid": f"{args.grid_cols}x{args.grid_rows}",
            "match_target_size": list(match_target_size),
        },
        "matches": [
            {
                "pred_sample_idx": m["pred_sample_idx"],
                "pred_frame_idx": pred_indices[m["pred_sample_idx"]],
                "gt_frame_idx": m["gt_frame_idx"],
                "match_score": round(m["match_score"], 4),
                "verified_region_inliers": m["match_result"]["verified_region_inliers"],
                "region_inlier_ratio": m["match_result"]["region_inlier_ratio"],
                "region_coverage": m["match_result"]["region_coverage"],
                "local_reproj_norm": m["match_result"]["local_reproj_norm"],
                "num_global_inliers": m["match_result"]["num_global_inliers"],
                "collapsed": m.get("collapsed", False),
                "lpips_global": round(m["loss_detail"]["lpips_global"], 4),
                "lpips_roi": round(m["loss_detail"]["lpips_roi"], 4),
                "frame_score_global": round(m.get("frame_score_global", 0.0), 4),
                "frame_score_roi": round(m.get("frame_score_roi", 0.0), 4),
            }
            for m in matches
        ],
    }
    with open(output_dir / "alignment.json", "w") as f:
        json.dump(alignment, f, indent=2, ensure_ascii=False)

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    save_debug_frames(output_dir, pred_frames, gt_frames, pred_indices, matches, gt_interest_regions, match_target_size)

    generate_html(output_dir, matches, pred_indices, metrics, config={
        "pred_video": args.pred_video,
        "gt_bank": args.gt_bank,
        "num_pred_samples": args.num_pred_samples,
    })

    print(f"\nDone! Open {output_dir / 'index.html'} to view results.")


if __name__ == "__main__":
    main()
