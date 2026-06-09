"""
FPV Optical Flow Action-Following Module
==========================================

Evaluates whether a first-person-view (FPV) video follows an expected action
(w/s/a/d) by analyzing dense optical flow patterns.

Motion classification:
    - w (forward):  radial expansion from center
    - s (backward): radial contraction toward center
    - a (left):     scene flows rightward (camera moves left)
    - d (right):    scene flows leftward (camera moves right)
    - static:       insufficient motion energy
    - uncertain:    no clear dominant motion pattern

Dependencies:
    - opencv-python (cv2)
    - numpy
    - decord

Usage:
    python scripts/optical_flow.py \
        --video path/to/video.mp4 \
        --expected_action w \
        --num_pairs 8 \
        --pair_gap_frames 4
"""

import argparse
import json
import sys

import cv2
import numpy as np

try:
    from decord import VideoReader, cpu
except ImportError:
    print("Error: decord is required. Install via: pip install decord")
    sys.exit(1)

# =============================================================================
# Constants & Defaults
# =============================================================================

# Farneback parameters (OpenCV defaults tuned for moderate motion)
FARNEBACK_PARAMS = dict(
    pyr_scale=0.5,
    levels=3,
    winsize=15,
    iterations=3,
    poly_n=5,
    poly_sigma=1.2,
    flags=0,
)

# Default classifier thresholds (intentionally loose for first-round calibration)
DEFAULT_TAU_MOTION = 0.1       # minimum motion energy to not be "static" (calibrated: static~0.02, real_w~0.32)
DEFAULT_TAU_EXPECTED = 0.05    # minimum score for the dominant action
DEFAULT_TAU_MARGIN = 0.02      # margin between best and second-best score
DEFAULT_TAU_CONSISTENCY = 0.3  # minimum dominant_action_consistency

# Score composition weights
DEFAULT_LAMBDA1 = 0.3   # divergence ratio weight for w/s
DEFAULT_LAMBDA2 = 0.2   # divergence penalty weight for a/d

# Numerical stability
EPS = 1e-6

# Valid actions
VALID_ACTIONS = {"w", "s", "a", "d"}


# =============================================================================
# 1. Frame-pair Sampling
# =============================================================================

def sample_frame_pairs(video_path: str,
                       num_pairs: int = 8,
                       pair_gap_frames: int = 4) -> dict:
    """
    Sample frame pairs from a video for optical flow computation.

    Strategy: uniformly distribute `num_pairs` anchor positions across the
    video, then pair each anchor with anchor + pair_gap_frames.

    Args:
        video_path: Path to the video file.
        num_pairs: Number of frame pairs to sample.
        pair_gap_frames: Frame gap between anchor and its pair (delta).

    Returns:
        dict with keys:
            "frame_pairs": list of (gray_anchor, gray_delta) np arrays
            "anchor_indices": list of anchor frame indices
            "delta_indices": list of delta frame indices
            "frame_shape": (H, W) of the frames
            "video_fps": original video fps
            "total_frames": total number of frames in video
    """
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frames = len(vr)
    video_fps = vr.get_avg_fps()

    # Ensure we have enough frames for the gap
    max_anchor = total_frames - pair_gap_frames - 1
    if max_anchor < 0:
        raise ValueError(
            f"Video too short ({total_frames} frames) for pair_gap_frames={pair_gap_frames}"
        )

    # Uniformly sample anchor positions
    if num_pairs == 1:
        anchors = [max_anchor // 2]
    else:
        anchors = np.linspace(0, max_anchor, num_pairs, dtype=int).tolist()

    # Remove duplicates while preserving order
    seen = set()
    unique_anchors = []
    for a in anchors:
        if a not in seen:
            seen.add(a)
            unique_anchors.append(a)
    anchors = unique_anchors

    delta_indices = [a + pair_gap_frames for a in anchors]

    # Read all needed frames at once
    all_indices = sorted(set(anchors + delta_indices))
    frames_raw = vr.get_batch(all_indices).asnumpy()  # (N, H, W, 3)

    # Build index map: frame_index -> position in frames_raw
    idx_map = {idx: pos for pos, idx in enumerate(all_indices)}

    # Convert to grayscale pairs
    frame_pairs = []
    for a_idx, d_idx in zip(anchors, delta_indices):
        frame_a = frames_raw[idx_map[a_idx]]
        frame_d = frames_raw[idx_map[d_idx]]
        gray_a = cv2.cvtColor(frame_a, cv2.COLOR_RGB2GRAY)
        gray_d = cv2.cvtColor(frame_d, cv2.COLOR_RGB2GRAY)
        frame_pairs.append((gray_a, gray_d))

    frame_shape = frame_pairs[0][0].shape  # (H, W)

    del vr

    return {
        "frame_pairs": frame_pairs,
        "anchor_indices": anchors,
        "delta_indices": delta_indices,
        "frame_shape": frame_shape,
        "video_fps": video_fps,
        "total_frames": total_frames,
    }


# =============================================================================
# 2. Dense Optical Flow Computation
# =============================================================================

def compute_dense_flow(frame_pairs: list, backend: str = "farneback") -> list:
    """
    Compute dense optical flow for each frame pair.

    Args:
        frame_pairs: list of (gray_frame_t, gray_frame_t_plus_delta) tuples.
        backend: "farneback" (default) or "raft" (reserved for future).

    Returns:
        list of flow arrays, each shape (H, W, 2) where [:,:,0]=u, [:,:,1]=v.
    """
    if backend == "farneback":
        return _compute_flow_farneback(frame_pairs)
    elif backend == "raft":
        raise NotImplementedError(
            "RAFT backend is reserved for future implementation. "
            "Use backend='farneback' for now."
        )
    else:
        raise ValueError(f"Unknown flow backend: '{backend}'. Supported: farneback, raft")


def _compute_flow_farneback(frame_pairs: list) -> list:
    """Compute Farneback dense optical flow for each pair."""
    flows = []
    for gray_a, gray_d in frame_pairs:
        flow = cv2.calcOpticalFlowFarneback(
            gray_a, gray_d, None, **FARNEBACK_PARAMS
        )
        flows.append(flow)
    return flows


# =============================================================================
# 3. Motion Feature Extraction
# =============================================================================

def _per_pair_radial_outward(flow: np.ndarray, center: np.ndarray,
                             radial_vecs: np.ndarray,
                             radial_norms: np.ndarray) -> float:
    """
    Compute radial outward alignment score for a single flow field.

    R_out = sum(|F| * cos(F, r)) / sum(|F|)
    where r = pixel_pos - center (pointing outward from center).
    """
    u = flow[:, :, 0]
    v = flow[:, :, 1]
    mag = np.sqrt(u ** 2 + v ** 2)

    # Dot product of flow with radial direction
    dot = u * radial_vecs[:, :, 0] + v * radial_vecs[:, :, 1]

    # Cosine similarity weighted by magnitude
    cos_sim = dot / (mag * radial_norms + EPS)
    weighted = mag * cos_sim

    total_mag = np.sum(mag)
    if total_mag < EPS:
        return 0.0

    return float(np.sum(weighted) / total_mag)


def _per_pair_horizontal_bias(flow: np.ndarray) -> float:
    """
    Compute normalized horizontal flow bias for a single flow field.

    H = median(u / (|F| + eps))
    Positive = scene flows right (camera moves left, action=a)
    Negative = scene flows left (camera moves right, action=d)
    """
    u = flow[:, :, 0]
    mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
    normalized_u = u / (mag + EPS)
    return float(np.median(normalized_u))


def _per_pair_divergence(flow: np.ndarray) -> float:
    """
    Compute median divergence of a flow field.

    div = du/dx + dv/dy
    Positive divergence = expansion (forward motion)
    Negative divergence = contraction (backward motion)
    """
    u = flow[:, :, 0]
    v = flow[:, :, 1]

    du_dx = np.gradient(u, axis=1)  # derivative along x
    dv_dy = np.gradient(v, axis=0)  # derivative along y

    div = du_dx + dv_dy
    return float(np.median(div))


def _per_pair_motion_energy(flow: np.ndarray) -> float:
    """Compute median flow magnitude for a single flow field."""
    mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
    return float(np.median(mag))


def _per_pair_classify(radial_out: float, h_bias: float, div_val: float,
                       energy: float,
                       lambda1: float, lambda2: float) -> str:
    """
    Classify a single frame pair's motion for dominant_action_consistency.
    Uses simplified score computation (no divergence ratio, just sign).
    """
    if energy < EPS:
        return "static"

    pos_div = 1.0 if div_val > 0 else 0.0
    neg_div = 1.0 if div_val < 0 else 0.0
    abs_div = abs(div_val)

    scores = {
        "w": radial_out + lambda1 * pos_div,
        "s": -radial_out + lambda1 * neg_div,
        "a": h_bias - lambda2 * abs_div,
        "d": -h_bias - lambda2 * abs_div,
    }

    best = max(scores, key=scores.get)
    return best


def extract_motion_features(flows: list, frame_shape: tuple,
                            lambda1: float = DEFAULT_LAMBDA1,
                            lambda2: float = DEFAULT_LAMBDA2) -> dict:
    """
    Extract motion features from a list of optical flow fields.

    Args:
        flows: list of flow arrays, each (H, W, 2).
        frame_shape: (H, W) of the original frames.
        lambda1: weight for divergence ratio in w/s scoring.
        lambda2: weight for divergence penalty in a/d scoring.

    Returns:
        dict of motion features (see implementation plan for full spec).
    """
    H, W = frame_shape

    # Precompute radial vectors from center
    cy, cx = H / 2.0, W / 2.0
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    radial_vecs = np.stack([xs - cx, ys - cy], axis=-1)  # (H, W, 2)
    radial_norms = np.sqrt(radial_vecs[:, :, 0] ** 2 + radial_vecs[:, :, 1] ** 2)

    # Per-pair features
    energies = []
    radial_outs = []
    h_biases = []
    divergences = []
    per_pair_actions = []

    for flow in flows:
        e = _per_pair_motion_energy(flow)
        r = _per_pair_radial_outward(flow, np.array([cx, cy]), radial_vecs, radial_norms)
        h = _per_pair_horizontal_bias(flow)
        d = _per_pair_divergence(flow)

        energies.append(e)
        radial_outs.append(r)
        h_biases.append(h)
        divergences.append(d)

        # Per-pair local classification
        action = _per_pair_classify(r, h, d, e, lambda1, lambda2)
        per_pair_actions.append(action)

    # Aggregate across pairs
    motion_energy = float(np.median(energies))
    radial_outward_score = float(np.median(radial_outs))
    radial_inward_score = -radial_outward_score
    horizontal_right_score = float(np.median(h_biases))
    horizontal_left_score = -horizontal_right_score
    divergence_score = float(np.median(divergences))

    # Divergence ratios: fraction of pairs with positive/negative divergence
    n = len(divergences)
    positive_divergence_ratio = sum(1 for d in divergences if d > 0) / n if n > 0 else 0.0
    negative_divergence_ratio = sum(1 for d in divergences if d < 0) / n if n > 0 else 0.0

    # dominant_action_consistency will be computed after classify_motion
    # For now, compute it based on per_pair_actions
    # (We'll use the most frequent action among per-pair predictions)

    return {
        "motion_energy": round(motion_energy, 4),
        "radial_outward_score": round(radial_outward_score, 4),
        "radial_inward_score": round(radial_inward_score, 4),
        "horizontal_right_score": round(horizontal_right_score, 4),
        "horizontal_left_score": round(horizontal_left_score, 4),
        "divergence_score": round(divergence_score, 4),
        "positive_divergence_ratio": round(positive_divergence_ratio, 4),
        "negative_divergence_ratio": round(negative_divergence_ratio, 4),
        "per_pair_actions": per_pair_actions,
        "per_pair_energies": [round(e, 4) for e in energies],
        "per_pair_radial_outs": [round(r, 4) for r in radial_outs],
        "per_pair_h_biases": [round(h, 4) for h in h_biases],
        "per_pair_divergences": [round(d, 4) for d in divergences],
    }


# =============================================================================
# 4. Action Score Composition
# =============================================================================

def compute_action_scores(features: dict,
                          lambda1: float = DEFAULT_LAMBDA1,
                          lambda2: float = DEFAULT_LAMBDA2) -> dict:
    """
    Compose w/s/a/d action scores from extracted features.

    score_w = radial_outward_score + lambda1 * positive_divergence_ratio
    score_s = radial_inward_score  + lambda1 * negative_divergence_ratio
    score_a = horizontal_right_score - lambda2 * |divergence_score|
    score_d = horizontal_left_score  - lambda2 * |divergence_score|

    Args:
        features: dict from extract_motion_features()
        lambda1: divergence ratio weight for w/s
        lambda2: divergence penalty for a/d

    Returns:
        {"w": float, "s": float, "a": float, "d": float}
    """
    abs_div = abs(features["divergence_score"])

    scores = {
        "w": round(features["radial_outward_score"] + lambda1 * features["positive_divergence_ratio"], 4),
        "s": round(features["radial_inward_score"] + lambda1 * features["negative_divergence_ratio"], 4),
        "a": round(features["horizontal_right_score"] - lambda2 * abs_div, 4),
        "d": round(features["horizontal_left_score"] - lambda2 * abs_div, 4),
    }
    return scores


# =============================================================================
# 5. Motion Classifier
# =============================================================================

def classify_motion(scores: dict, motion_energy: float,
                    dominant_action_consistency: float,
                    tau_motion: float = DEFAULT_TAU_MOTION,
                    tau_expected: float = DEFAULT_TAU_EXPECTED,
                    tau_margin: float = DEFAULT_TAU_MARGIN,
                    tau_consistency: float = DEFAULT_TAU_CONSISTENCY) -> str:
    """
    Classify the dominant motion type based on action scores.

    Decision logic (in order):
        1. motion_energy < tau_motion -> "static"
        2. Find the action with highest score
        3. highest score < tau_expected -> "uncertain"
        4. margin between highest and second-highest < tau_margin -> "uncertain"
        5. dominant_action_consistency < tau_consistency -> "uncertain"
        6. Otherwise return the highest-scoring action

    Args:
        scores: {"w": float, "s": float, "a": float, "d": float}
        motion_energy: overall motion energy
        dominant_action_consistency: fraction of frame pairs agreeing with prediction
        tau_motion: threshold for static detection
        tau_expected: minimum score for the dominant action
        tau_margin: minimum margin over second-best
        tau_consistency: minimum consistency across frame pairs

    Returns:
        predicted_motion in {"w", "s", "a", "d", "static", "uncertain"}
    """
    # Step 1: check if video is basically static
    if motion_energy < tau_motion:
        return "static"

    # Step 2: find best and second-best
    sorted_actions = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    best_action, best_score = sorted_actions[0]
    _, second_score = sorted_actions[1]

    # Step 3: best score too low
    if best_score < tau_expected:
        return "uncertain"

    # Step 4: margin too small
    margin = best_score - second_score
    if margin < tau_margin:
        return "uncertain"

    # Step 5: temporal consistency too low
    if dominant_action_consistency < tau_consistency:
        return "uncertain"

    # Step 6: confident prediction
    return best_action


def compute_dominant_action_consistency(per_pair_actions: list,
                                        predicted_motion: str) -> float:
    """
    Compute the fraction of per-pair actions that agree with the
    final predicted motion.

    Args:
        per_pair_actions: list of per-pair action predictions
        predicted_motion: the globally predicted motion

    Returns:
        float in [0, 1]
    """
    if not per_pair_actions:
        return 0.0
    agree = sum(1 for a in per_pair_actions if a == predicted_motion)
    return round(agree / len(per_pair_actions), 4)


# =============================================================================
# 6. Top-level Entry Point
# =============================================================================

def evaluate_fpv_action_following(video_path: str, expected_action: str,
                                  num_frame_pairs: int = 8,
                                  pair_gap_frames: int = 4,
                                  flow_backend: str = "farneback",
                                  lambda1: float = DEFAULT_LAMBDA1,
                                  lambda2: float = DEFAULT_LAMBDA2,
                                  tau_motion: float = DEFAULT_TAU_MOTION,
                                  tau_expected: float = DEFAULT_TAU_EXPECTED,
                                  tau_margin: float = DEFAULT_TAU_MARGIN,
                                  tau_consistency: float = DEFAULT_TAU_CONSISTENCY,
                                  ) -> dict:
    """
    Evaluate whether an FPV video follows the expected action using optical flow.

    This is the main entry point called by eval_physics_v1.py for FPV
    validity triggers.

    Args:
        video_path: path to the video file
        expected_action: one of "w", "s", "a", "d"
        num_frame_pairs: number of anchor-delta frame pairs to sample
        pair_gap_frames: frame gap between anchor and its pair
        flow_backend: optical flow backend ("farneback" or "raft")
        lambda1: divergence ratio weight for w/s score composition
        lambda2: divergence penalty weight for a/d score composition
        tau_motion: minimum motion energy (below = "static")
        tau_expected: minimum score for dominant action
        tau_margin: minimum margin over second-best
        tau_consistency: minimum dominant_action_consistency

    Returns:
        {
            "valid": bool,
            "predicted_motion": str,  # w/s/a/d/static/uncertain
            "expected_action": str,
            "motion_energy": float,
            "scores": {"w": ..., "s": ..., "a": ..., "d": ...},
            "features": {...},
            "sampling": {
                "num_frame_pairs": int,
                "pair_gap_frames": int,
                "flow_backend": str,
                "video_fps": float,
                "total_frames": int,
                "anchor_indices": list,
                "delta_indices": list,
            },
            "thresholds": {
                "tau_motion": float,
                "tau_expected": float,
                "tau_margin": float,
                "tau_consistency": float,
                "lambda1": float,
                "lambda2": float,
            },
            "dominant_action_consistency": float,
        }
    """
    expected_action = expected_action.lower()
    if expected_action not in VALID_ACTIONS:
        raise ValueError(
            f"Invalid expected_action: '{expected_action}'. Must be one of {VALID_ACTIONS}"
        )

    # 1. Sample frame pairs
    sample_data = sample_frame_pairs(video_path, num_frame_pairs, pair_gap_frames)
    frame_pairs = sample_data["frame_pairs"]
    frame_shape = sample_data["frame_shape"]

    # 2. Compute optical flow
    flows = compute_dense_flow(frame_pairs, backend=flow_backend)

    # 3. Extract motion features
    features = extract_motion_features(flows, frame_shape, lambda1=lambda1, lambda2=lambda2)

    # 4. Compose action scores
    scores = compute_action_scores(features, lambda1=lambda1, lambda2=lambda2)

    # 5. First-pass classification (without consistency, to determine dominant action)
    # We do a preliminary classify to get predicted_motion, then compute consistency
    preliminary = classify_motion(
        scores, features["motion_energy"], 1.0,  # bypass consistency check
        tau_motion=tau_motion, tau_expected=tau_expected,
        tau_margin=tau_margin, tau_consistency=0.0,  # no consistency filter yet
    )

    # 6. Compute dominant_action_consistency
    if preliminary in VALID_ACTIONS:
        consistency = compute_dominant_action_consistency(
            features["per_pair_actions"], preliminary
        )
    else:
        # For static/uncertain, compute consistency against the best-scoring action
        best_action = max(scores, key=scores.get)
        consistency = compute_dominant_action_consistency(
            features["per_pair_actions"], best_action
        )

    # 7. Final classification with consistency
    predicted_motion = classify_motion(
        scores, features["motion_energy"], consistency,
        tau_motion=tau_motion, tau_expected=tau_expected,
        tau_margin=tau_margin, tau_consistency=tau_consistency,
    )

    # Recompute consistency for the final prediction
    if predicted_motion in VALID_ACTIONS:
        consistency = compute_dominant_action_consistency(
            features["per_pair_actions"], predicted_motion
        )

    # 8. Determine validity
    valid = (predicted_motion == expected_action)

    return {
        "valid": valid,
        "predicted_motion": predicted_motion,
        "expected_action": expected_action,
        "motion_energy": features["motion_energy"],
        "scores": scores,
        "features": features,
        "dominant_action_consistency": consistency,
        "sampling": {
            "num_frame_pairs": len(frame_pairs),
            "pair_gap_frames": pair_gap_frames,
            "flow_backend": flow_backend,
            "video_fps": round(sample_data["video_fps"], 2),
            "total_frames": sample_data["total_frames"],
            "anchor_indices": sample_data["anchor_indices"],
            "delta_indices": sample_data["delta_indices"],
        },
        "thresholds": {
            "tau_motion": tau_motion,
            "tau_expected": tau_expected,
            "tau_margin": tau_margin,
            "tau_consistency": tau_consistency,
            "lambda1": lambda1,
            "lambda2": lambda2,
        },
    }


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="FPV Optical Flow Action-Following Evaluator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--video", type=str, required=True,
                        help="Path to FPV video file")
    parser.add_argument("--expected_action", type=str, default="w",
                        choices=["w", "s", "a", "d"],
                        help="Expected action (default: w)")
    parser.add_argument("--num_pairs", type=int, default=8,
                        help="Number of frame pairs to sample (default: 8)")
    parser.add_argument("--pair_gap_frames", type=int, default=4,
                        help="Frame gap between anchor and pair (default: 4)")
    parser.add_argument("--backend", type=str, default="farneback",
                        choices=["farneback", "raft"],
                        help="Optical flow backend (default: farneback)")

    # Classifier thresholds
    parser.add_argument("--tau_motion", type=float, default=DEFAULT_TAU_MOTION)
    parser.add_argument("--tau_expected", type=float, default=DEFAULT_TAU_EXPECTED)
    parser.add_argument("--tau_margin", type=float, default=DEFAULT_TAU_MARGIN)
    parser.add_argument("--tau_consistency", type=float, default=DEFAULT_TAU_CONSISTENCY)

    # Score weights
    parser.add_argument("--lambda1", type=float, default=DEFAULT_LAMBDA1)
    parser.add_argument("--lambda2", type=float, default=DEFAULT_LAMBDA2)

    args = parser.parse_args()

    print(f"[INFO] Video: {args.video}")
    print(f"[INFO] Expected action: {args.expected_action}")
    print(f"[INFO] Sampling: {args.num_pairs} pairs, gap={args.pair_gap_frames} frames")
    print(f"[INFO] Backend: {args.backend}")
    print()

    result = evaluate_fpv_action_following(
        video_path=args.video,
        expected_action=args.expected_action,
        num_frame_pairs=args.num_pairs,
        pair_gap_frames=args.pair_gap_frames,
        flow_backend=args.backend,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        tau_motion=args.tau_motion,
        tau_expected=args.tau_expected,
        tau_margin=args.tau_margin,
        tau_consistency=args.tau_consistency,
    )

    # Print summary
    status = "VALID" if result["valid"] else "INVALID"
    print(f"{'='*60}")
    print(f"Result: {status}")
    print(f"  Expected action:  {result['expected_action']}")
    print(f"  Predicted motion: {result['predicted_motion']}")
    print(f"  Motion energy:    {result['motion_energy']:.4f}")
    print(f"  Consistency:      {result['dominant_action_consistency']:.4f}")
    print(f"  Scores:")
    for action, score in sorted(result["scores"].items()):
        marker = " <-- expected" if action == result["expected_action"] else ""
        print(f"    {action}: {score:+.4f}{marker}")
    print(f"{'='*60}")

    # Print per-pair details
    print(f"\nPer-pair breakdown:")
    features = result["features"]
    for i, (action, energy, radial, h_bias, div) in enumerate(zip(
        features["per_pair_actions"],
        features["per_pair_energies"],
        features["per_pair_radial_outs"],
        features["per_pair_h_biases"],
        features["per_pair_divergences"],
    )):
        anchor = result["sampling"]["anchor_indices"][i]
        delta = result["sampling"]["delta_indices"][i]
        print(f"  pair {i}: frames [{anchor}->{delta}] "
              f"action={action} energy={energy:.3f} "
              f"radial={radial:+.3f} h_bias={h_bias:+.3f} div={div:+.4f}")

    # Print full JSON
    print(f"\n{'='*60}")
    print("Full result JSON:")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
