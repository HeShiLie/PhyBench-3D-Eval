"""
Physics Video Generation Evaluation Script (v3 - Answer Aggregation)
=====================================================================

Evaluates generated videos against physical correctness using a VLM-based
trigger protocol.

Design:
    - Each test case defines triggers (yes/no questions) with roles: "validity" or "score".
    - Each trigger declares an expected_answer and an answer_aggregation mode.
    - Frames are split into batches; each batch is queried independently.
    - Batch answers are aggregated via aggregate_answers() (supports any_yes/all_yes).
    - "unclear" answers are explicitly propagated — never silently coerced.
    - If any validity trigger fails, case is invalid (score=-1).
    - Otherwise, score=1 if all score triggers match, else 0.

Usage:

    ---------------- 规模化：------------------

## happy_oyster

### physics-1st_data-Urban-0000

    python scripts/eval_physics_v1.py \
        --api_key "JZNLQIi0Wk4yspyiHpuCqoxj" \
        --base_url "http://ai-llm-gateway.amap.com/open_api/v1" \
        --model "qwen3-vl-plus"\
        --test_bank_dir ./test_suite \
        --video_root ./outputs/happy_oyster \
        --output_dir ./results \
        --num_frames 8 \
        --case_id physics-1st_data-Urban-0000

    python scripts/eval_physics_v1.py \
        --api_key "JZNLQIi0Wk4yspyiHpuCqoxj" \
        --base_url "http://ai-llm-gateway.amap.com/open_api/v1" \
        --model "qwen3-vl-plus"\
        --test_bank_dir ./test_suite \
        --video_root ./outputs/happy_oyster \
        --output_dir ./results \
        --num_frames 8 \
        --case_id physics-1st_data-landscape-0000

## worldplay 

### physics-1st_data-Urban-0000
    python scripts/eval_physics_v1.py \
        --api_key "JZNLQIi0Wk4yspyiHpuCqoxj" \
        --base_url "http://ai-llm-gateway.amap.com/open_api/v1" \
        --model "qwen3-vl-plus"\
        --test_bank_dir ./test_suite \
        --video_root ./outputs/worldplay \
        --output_dir ./results \
        --num_frames 8 \
        --case_id physics-1st_data-Urban-0000


"""

import argparse
import base64
import io
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from openai import OpenAI

try:
    from decord import VideoReader, cpu
except ImportError:
    print("Error: decord is required. Install via: pip install decord")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("Error: Pillow is required. Install via: pip install Pillow")
    sys.exit(1)

try:
    from scripts.optical_flow import evaluate_fpv_action_following
except ImportError:
    # Fallback: try relative import when running from project root
    try:
        from optical_flow import evaluate_fpv_action_following
    except ImportError:
        print("Warning: optical_flow module not found. FPV optical flow evaluation will not be available.")
        evaluate_fpv_action_following = None


# =============================================================================
# Viewpoint Inference & Action Resolution
# =============================================================================

def infer_viewpoint(case_config: dict, meta_json_path: str = None) -> str:
    """
    Infer the viewpoint type (FPV or TPV) for a test case.

    Fallback order:
        1. case_config["viewpoint"] (explicit field, if present)
        2. case_id contains "1st_data" -> fpv, "3rd_data" -> tpv
        3. meta_json_path directory path contains "1st_data" / "3rd_data"
        4. Raise ValueError (no silent fallback)

    Returns:
        "fpv" or "tpv"
    """
    # Level 1: explicit viewpoint field
    vp = case_config.get("viewpoint")
    if vp:
        vp = vp.lower().strip()
        if vp in ("fpv", "first_person", "1st"):
            return "fpv"
        elif vp in ("tpv", "third_person", "3rd"):
            return "tpv"

    # Level 2: infer from case_id
    case_id = case_config.get("case_id", "")
    if "1st_data" in case_id:
        return "fpv"
    elif "3rd_data" in case_id:
        return "tpv"

    # Level 3: infer from meta_json_path
    if meta_json_path:
        path_str = str(meta_json_path)
        if "1st_data" in path_str:
            return "fpv"
        elif "3rd_data" in path_str:
            return "tpv"

    # Level 4: fail explicitly
    raise ValueError(
        f"Cannot infer viewpoint for case '{case_id}'. "
        f"Please add a 'viewpoint' field ('fpv' or 'tpv') to meta.json, "
        f"or ensure the case_id or path contains '1st_data' or '3rd_data'."
    )


def resolve_expected_action(trigger: dict, case_dir: str) -> str:
    """
    Resolve the expected action for an FPV validity trigger.

    Priority:
        1. trigger["expected_action"] (explicit field)
        2. Parse dominant action from case_dir/action_easy.json

    Args:
        trigger: Trigger config dict
        case_dir: Directory containing meta.json (and action_easy.json)

    Returns:
        One of "w", "s", "a", "d"

    Raises:
        FileNotFoundError: if action_easy.json not found and no explicit field
        ValueError: if unable to determine a single dominant action
    """
    # Level 1: explicit field in trigger
    explicit = trigger.get("expected_action")
    if explicit:
        action = explicit.lower().strip()
        if action in ("w", "s", "a", "d"):
            return action
        raise ValueError(f"Invalid expected_action in trigger: '{explicit}'")

    # Level 2: parse from action_easy.json
    action_json_path = os.path.join(case_dir, "action_easy.json")
    if not os.path.exists(action_json_path):
        raise FileNotFoundError(
            f"Cannot resolve expected_action: no 'expected_action' in trigger "
            f"and action_easy.json not found at {action_json_path}"
        )

    with open(action_json_path, "r", encoding="utf-8") as f:
        action_data = json.load(f)

    actions_list = action_data.get("actions", [])
    if not actions_list:
        raise ValueError(f"action_easy.json at {action_json_path} has empty actions list")

    # Count all single keys across all frames
    from collections import Counter
    key_counter = Counter()
    for entry in actions_list:
        keys = entry.get("keys", [])
        for k in keys:
            k_lower = k.lower().strip()
            if k_lower in ("w", "s", "a", "d"):
                key_counter[k_lower] += 1

    if not key_counter:
        raise ValueError(
            f"No valid action keys (w/s/a/d) found in {action_json_path}"
        )

    # Return the most common key
    dominant_action, _ = key_counter.most_common(1)[0]
    return dominant_action


# =============================================================================
# FPV Optical Flow Trigger Evaluation
# =============================================================================

def evaluate_trigger_optical_flow(video_path: str, trigger: dict,
                                  case_dir: str) -> dict:
    """
    Evaluate an FPV validity trigger using optical flow instead of VLM.

    Output structure is compatible with VLM trigger results (final_answer,
    final_matched), with additional debug info in 'details'.

    Args:
        video_path: Path to the video file
        trigger: Trigger config dict
        case_dir: Directory containing meta.json and action_easy.json

    Returns:
        Trigger result dict compatible with existing pipeline
    """
    if evaluate_fpv_action_following is None:
        raise RuntimeError(
            "optical_flow module is not available. "
            "Cannot evaluate FPV validity trigger with optical flow."
        )

    # Resolve expected action
    expected_action = resolve_expected_action(trigger, case_dir)
    expected_answer = trigger.get("expected_answer", "yes").lower()

    print(f"      [optical_flow] expected_action={expected_action}")

    # Get scoring args from trigger if available
    scoring_args = trigger.get("scoring_args", {})
    num_frame_pairs = scoring_args.get("num_frame_pairs", 8)
    pair_gap_frames = scoring_args.get("pair_gap_frames", 4)
    flow_backend = scoring_args.get("flow_model", "farneback")

    # Run optical flow evaluation
    of_result = evaluate_fpv_action_following(
        video_path=video_path,
        expected_action=expected_action,
        num_frame_pairs=num_frame_pairs,
        pair_gap_frames=pair_gap_frames,
        flow_backend=flow_backend,
    )

    # Map to yes/no
    predicted_motion = of_result["predicted_motion"]
    if predicted_motion == expected_action:
        final_answer = "yes"
    else:
        final_answer = "no"

    final_matched = (final_answer == expected_answer)

    # Print status
    status = "\u2713" if final_matched else "\u2717"
    scores = of_result["scores"]
    print(f"       {status} predicted_motion={predicted_motion} / expected={expected_action} "
          f"| energy={of_result['motion_energy']:.3f} "
          f"| scores: w={scores['w']:+.3f} s={scores['s']:+.3f} "
          f"a={scores['a']:+.3f} d={scores['d']:+.3f} "
          f"| consistency={of_result['dominant_action_consistency']:.3f}")

    return {
        "id": trigger["id"],
        "role": trigger["role"],
        "question": trigger.get("question", ""),
        "expected_answer": expected_answer,
        "final_answer": final_answer,
        "final_matched": final_matched,
        "eval_method": "optical_flow",
        "details": {
            "expected_action": expected_action,
            "predicted_motion": predicted_motion,
            "motion_energy": of_result["motion_energy"],
            "scores": of_result["scores"],
            "dominant_action_consistency": of_result["dominant_action_consistency"],
            "features": of_result["features"],
            "sampling": of_result["sampling"],
            "thresholds": of_result["thresholds"],
        },
    }


# =============================================================================
# Answer Aggregation
# =============================================================================

def aggregate_answers(answers: list, mode: str) -> str:
    """
    Aggregate batch answers into a final answer.

    Only two modes are supported (any_no/all_no are mathematically redundant):
        - "any_yes": yes if any batch says yes; no if all say no; unclear otherwise
        - "all_yes": yes if all batches say yes; no if any says no; unclear otherwise

    The "unclear" state is explicitly propagated — it is never silently
    coerced into yes or no.

    Args:
        answers: list of "yes"/"no"/"unclear" from each batch
        mode: "any_yes" or "all_yes"

    Returns:
        "yes", "no", or "unclear"
    """
    if not answers:
        return "unclear"

    if mode == "any_yes":
        if any(a == "yes" for a in answers):
            return "yes"
        if all(a == "no" for a in answers):
            return "no"
        return "unclear"

    elif mode == "all_yes":
        if all(a == "yes" for a in answers):
            return "yes"
        if any(a == "no" for a in answers):
            return "no"
        return "unclear"

    else:
        raise ValueError(f"Unknown aggregation mode: '{mode}'. Must be 'any_yes' or 'all_yes'.")


# =============================================================================
# Sampling Args Resolution
# =============================================================================

def resolve_sampling_args(trigger: dict, global_num_frames: int,
                          video_duration: float, video_fps: float) -> dict:
    """
    Resolve per-trigger sampling parameters, falling back to global defaults.

    The "fps" field in sampling_args is a *density control*: it is converted to
    num_frames = ceil(video_duration * fps), then uniform sampling is applied.
    It is NOT strict equal-interval sampling at that fps.

    Priority for num_frames:
        1. trigger["sampling_args"]["num_frames"] (highest)
        2. trigger["sampling_args"]["fps"] -> ceil(duration * fps)
        3. global_num_frames (fallback)

    Args:
        trigger: Trigger dict from JSON config
        global_num_frames: Global --num_frames from CLI
        video_duration: Video duration in seconds
        video_fps: Video original fps

    Returns:
        dict with resolved {num_frames, max_frames_per_request, answer_aggregation}
    """
    sampling_args = trigger.get("sampling_args")

    if sampling_args is None:
        # No per-trigger config: use global defaults, no batching
        return {
            "num_frames": global_num_frames,
            "max_frames_per_request": global_num_frames,
            "answer_aggregation": "all_yes",
        }

    # Resolve num_frames
    num_frames = sampling_args.get("num_frames")
    if num_frames is None:
        # fps is a density control: fps -> num_frames via duration
        fps_val = sampling_args.get("fps")
        if fps_val is not None and fps_val > 0:
            num_frames = math.ceil(video_duration * fps_val)
        else:
            num_frames = global_num_frames

    # Resolve max_frames_per_request (default: no batching)
    max_frames_per_request = sampling_args.get("max_frames_per_request")
    if max_frames_per_request is None or max_frames_per_request <= 0:
        max_frames_per_request = num_frames

    # Resolve answer_aggregation (only any_yes / all_yes allowed)
    answer_aggregation = sampling_args.get("answer_aggregation", "all_yes")
    if answer_aggregation not in ("any_yes", "all_yes"):
        print(f"    [WARN] Invalid answer_aggregation '{answer_aggregation}', defaulting to 'all_yes'")
        answer_aggregation = "all_yes"

    return {
        "num_frames": num_frames,
        "max_frames_per_request": max_frames_per_request,
        "answer_aggregation": answer_aggregation,
    }


# =============================================================================
# Video Frame Extraction
# =============================================================================

def extract_frames(video_path: str, num_frames: int = 16, max_resolution: int = 384) -> dict:
    """
    Uniformly sample frames from a video file.

    Note: fps-based density is resolved upstream in resolve_sampling_args().
    This function only does uniform sampling given a target num_frames.

    Args:
        video_path: Path to the video file.
        num_frames: Number of frames to uniformly sample.
        max_resolution: Max size for the longer side of each frame.

    Returns:
        dict with keys:
            - "frames": list of dicts with "frame_base64", "timestamp_sec", "frame_index"
            - "duration_sec": total video duration in seconds
            - "fps": video original fps
            - "total_frames": total frame count
    """
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frames = len(vr)
    video_fps = vr.get_avg_fps()
    duration_sec = total_frames / video_fps

    # Uniform sampling
    if total_frames <= num_frames:
        frame_indices = list(range(total_frames))
    else:
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()

    # Extract and encode frames
    frames_np = vr.get_batch(frame_indices).asnumpy()  # (N, H, W, C)

    results = []
    for i, idx in enumerate(frame_indices):
        timestamp_sec = idx / video_fps

        img = Image.fromarray(frames_np[i])
        # Resize: scale down so the longer side <= max_resolution
        w, h = img.size
        if max(w, h) > max_resolution:
            scale = max_resolution / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            img = img.resize((new_w, new_h), Image.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=80)
        frame_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        results.append({
            "frame_base64": frame_base64,
            "timestamp_sec": round(timestamp_sec, 2),
            "frame_index": idx,
        })

    return {
        "frames": results,
        "duration_sec": round(duration_sec, 2),
        "fps": round(video_fps, 2),
        "total_frames": total_frames,
    }


# =============================================================================
# VLM Message Construction
# =============================================================================

def build_vlm_message(frames: list, question: str,
                      video_duration: float, video_fps: float) -> list:
    """
    Build OpenAI Vision API compatible messages for a batch of frames.

    Args:
        frames: List of frame dicts (subset of extract_frames output)
        question: The trigger question to ask
        video_duration: Total video duration
        video_fps: Original video fps

    Returns:
        List of message dicts for the OpenAI API
    """
    num_frames = len(frames)
    timestamps = [f"{f['timestamp_sec']:.2f}s" for f in frames]
    timestamp_str = ", ".join(timestamps)

    context_text = (
        f"You are analyzing a video that lasts {video_duration:.2f} seconds (original fps: {video_fps}).\n"
        f"I am showing you {num_frames} frames from this video.\n"
        f"These frames are located at timestamps: [{timestamp_str}].\n\n"
        f"Based on these frames, answer the following question with ONLY 'yes' or 'no'.\n"
        f"Do not provide any explanation, just answer 'yes' or 'no'.\n\n"
        f"Question: {question}"
    )

    content = []
    for frame in frames:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{frame['frame_base64']}",
            }
        })
    content.append({
        "type": "text",
        "text": context_text,
    })

    return [{"role": "user", "content": content}]


# =============================================================================
# VLM Query
# =============================================================================

def query_vlm(client: OpenAI, model: str, messages: list, max_retries: int = 3) -> str:
    """
    Send a query to the VLM and return the raw text response.
    """
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=50,
                temperature=0,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False}
                },
            )

            # Guard: some gateways return HTTP 200 with null choices on error
            if not response.choices:
                error_msg = getattr(response, 'error', None)
                if error_msg:
                    raise RuntimeError(f"Gateway error: {error_msg}")
                raise RuntimeError("Empty response: choices is null/empty")

            content = response.choices[0].message.content
            if content is None:
                # Qwen3 thinking mode may put response in reasoning_content
                reasoning = getattr(response.choices[0].message, 'reasoning_content', None)
                if reasoning:
                    return reasoning.strip()
                raise RuntimeError("Model returned null content (possible thinking mode or permission issue)")

            return content.strip()
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"    [WARN] VLM query failed (attempt {attempt + 1}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"    [ERROR] VLM query failed after {max_retries} attempts: {e}")
                return f"ERROR: {str(e)}"


# =============================================================================
# Answer Parsing
# =============================================================================

def parse_yes_no(response: str) -> str:
    """
    Extract yes/no from a VLM response. Returns "yes", "no", or "unclear".

    Handles thinking model tags and various response formats.
    """
    if not response or response.startswith("ERROR:"):
        return "unclear"

    text = response
    # Remove thinking tags if present (Qwen3 reasoning models)
    think_open = "<" + "think>"
    think_close = "</" + "think>"
    if think_open in text:
        parts = text.split(think_close)
        if len(parts) > 1:
            text = parts[-1].strip()
        else:
            text = text.replace(think_open, "").strip()

    text = text.lower().strip().rstrip(".")

    if text.startswith("yes"):
        return "yes"
    elif text.startswith("no"):
        return "no"

    # Fallback: check if yes/no appears in short response
    if len(text) < 100:
        if "yes" in text and "no" not in text:
            return "yes"
        elif "no" in text and "yes" not in text:
            return "no"

    return "unclear"


# =============================================================================
# Batched Trigger Evaluation
# =============================================================================

def evaluate_trigger_batched(client: OpenAI, model: str, frames_data: dict,
                             trigger: dict, sampling_config: dict) -> dict:
    """
    Evaluate a single trigger with batched requests and answer aggregation.

    Process:
        1. Split frames into batches of max_frames_per_request
        2. For each batch, query VLM
        3. Apply early-exit based on answer_aggregation mode
        4. Aggregate all batch answers via aggregate_answers()

    Early-exit rules:
        - any_yes: exit on first "yes" (final is guaranteed "yes")
        - all_yes: exit on first "no" (final is guaranteed "no")

    Args:
        client: OpenAI client
        model: Model name
        frames_data: Output from extract_frames
        trigger: Trigger config dict
        sampling_config: Resolved sampling config

    Returns:
        Trigger result dict with batch details, final_answer, final_matched
    """
    question = trigger["question"]
    expected = trigger["expected_answer"].lower()
    max_per_req = sampling_config["max_frames_per_request"]
    answer_aggregation = sampling_config["answer_aggregation"]

    all_frames = frames_data["frames"]
    video_duration = frames_data["duration_sec"]
    video_fps = frames_data["fps"]

    # Split frames into batches
    batches = []
    for i in range(0, len(all_frames), max_per_req):
        batches.append(all_frames[i:i + max_per_req])

    num_batches = len(batches)
    batch_results = []
    batch_answers = []

    for batch_idx, batch_frames in enumerate(batches):
        if num_batches > 1:
            frame_indices = [f["frame_index"] for f in batch_frames]
            print(f"      batch {batch_idx + 1}/{num_batches} (frames: {frame_indices})...")

        # Build message and query
        messages = build_vlm_message(batch_frames, question, video_duration, video_fps)
        raw_response = query_vlm(client, model, messages)
        parsed_answer = parse_yes_no(raw_response)

        batch_result = {
            "batch_idx": batch_idx,
            "frame_indices": [f["frame_index"] for f in batch_frames],
            "timestamps": [f["timestamp_sec"] for f in batch_frames],
            "raw_response": raw_response,
            "parsed_answer": parsed_answer,
        }
        batch_results.append(batch_result)
        batch_answers.append(parsed_answer)

        # Early-exit logic
        if answer_aggregation == "any_yes" and parsed_answer == "yes":
            # Found a yes — final answer is guaranteed "yes", can stop
            break
        if answer_aggregation == "all_yes" and parsed_answer == "no":
            # Found a no — final answer is guaranteed "no", can stop
            break

    # Aggregate final answer
    final_answer = aggregate_answers(batch_answers, answer_aggregation)
    final_matched = (final_answer == expected)

    # Print status
    status = "\u2713" if final_matched else "\u2717"
    batches_run = len(batch_results)
    print(f"       {status} final_answer={final_answer} / expected={expected} "
          f"[{answer_aggregation}: {batches_run}/{num_batches} batches queried]")

    return {
        "id": trigger["id"],
        "role": trigger["role"],
        "question": question,
        "expected_answer": expected,
        "sampling_config": sampling_config,
        "batches": batch_results,
        "final_answer": final_answer,
        "final_matched": final_matched,
    }


# =============================================================================
# Case Evaluation
# =============================================================================

def evaluate_case(client: OpenAI, model: str, case_config: dict,
                  video_path: str, global_num_frames: int,
                  max_resolution: int = 384,
                  json_path: str = None) -> dict:
    """
    Evaluate a single test case against all its triggers.

    Each trigger independently resolves sampling, extracts frames, and evaluates.
    For FPV cases, validity triggers use optical flow instead of VLM.

    Logic:
        - If any "validity" trigger doesn't match -> invalid (score = -1)
        - For "score" triggers: all match -> score = 1, else score = 0
    """
    case_id = case_config["case_id"]

    print(f"\n{'='*60}")
    print(f"[{case_id}] Evaluating: {video_path}")
    print(f"{'='*60}")

    if not os.path.exists(video_path):
        print(f"  [ERROR] Video file not found: {video_path}")
        return {
            "case_id": case_id,
            "video_path": video_path,
            "valid": False,
            "score": -1,
            "error": "Video file not found",
            "triggers": [],
        }

    # Infer viewpoint (FPV or TPV)
    try:
        viewpoint = infer_viewpoint(case_config, meta_json_path=json_path)
    except ValueError as e:
        print(f"  [WARN] {e}. Defaulting to VLM evaluation for all triggers.")
        viewpoint = "tpv"  # safe default: use VLM for everything

    case_dir = os.path.dirname(json_path) if json_path else None

    print(f"  Viewpoint: {viewpoint.upper()}")

    # Get video metadata
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    video_fps = vr.get_avg_fps()
    video_duration = len(vr) / video_fps
    total_video_frames = len(vr)
    del vr

    print(f"  Video: {video_duration:.2f}s, {video_fps:.1f}fps, {total_video_frames} total frames")

    # Process triggers
    trigger_results = []
    is_valid = True
    score_matches = []

    for trigger in case_config["triggers"]:
        tid = trigger["id"]
        role = trigger["role"]
        question = trigger.get("question", "")

        # Decide evaluation method
        use_optical_flow = (
            role == "validity"
            and viewpoint == "fpv"
            and evaluate_fpv_action_following is not None
        )

        if use_optical_flow:
            # FPV validity trigger -> optical flow
            print(f"  [{tid}] ({role}) [optical_flow] {question[:45]}...")

            try:
                trigger_result = evaluate_trigger_optical_flow(
                    video_path, trigger, case_dir
                )
            except Exception as e:
                print(f"      [ERROR] Optical flow evaluation failed: {e}")
                print(f"      [FALLBACK] Falling back to VLM evaluation.")
                use_optical_flow = False

        if not use_optical_flow:
            # TPV / score triggers / fallback -> VLM
            # 1. Resolve sampling args
            sampling_config = resolve_sampling_args(
                trigger, global_num_frames, video_duration, video_fps
            )

            print(f"  [{tid}] ({role}) [VLM] {question[:50]}...")
            print(f"      sampling: {sampling_config['num_frames']} frames, "
                  f"batch={sampling_config['max_frames_per_request']}, "
                  f"agg={sampling_config['answer_aggregation']}")

            # 2. Extract frames for this trigger
            frames_data = extract_frames(
                video_path,
                num_frames=sampling_config["num_frames"],
                max_resolution=max_resolution,
            )

            # 3. Evaluate with batched requests
            trigger_result = evaluate_trigger_batched(
                client, model, frames_data, trigger, sampling_config
            )

        trigger_results.append(trigger_result)

        # 4. Apply validity/score logic
        if role == "validity" and not trigger_result["final_matched"]:
            is_valid = False
            print(f"  [!] Validity check failed at {tid} "
                  f"(final_answer={trigger_result['final_answer']}). Marking INVALID.")
            break
        elif role == "score":
            score_matches.append(trigger_result["final_matched"])

    # Compute final score
    if not is_valid:
        final_score = -1
    elif not score_matches:
        final_score = 1
    else:
        final_score = 1 if all(score_matches) else 0

    result = {
        "case_id": case_id,
        "video_path": video_path,
        "valid": is_valid,
        "score": final_score,
        "triggers": trigger_results,
    }

    score_str = {-1: "INVALID", 0: "FAIL", 1: "PASS"}[final_score]
    print(f"\n  >>> [{case_id}] Result: {score_str} (score={final_score})")

    return result


# =============================================================================
# Main
# =============================================================================

def discover_cases(test_bank_dir: str, case_id: str = None) -> list:
    """
    Discover test cases by recursively scanning for meta.json files.

    Supports:
        - Nested directory structures (e.g., test_suite/physics/1st_data/Urban/0000/meta.json)
        - case_id matching: exact match or prefix match (e.g., "physics-1st_data" matches all under that prefix)
        - If case_id is None, returns all discovered cases

    Args:
        test_bank_dir: Root directory of test bank (e.g., ./test_suite)
        case_id: Optional case ID filter (exact or prefix match)

    Returns:
        List of (case_id, json_path) tuples
    """
    cases = []
    test_bank = Path(test_bank_dir)

    if not test_bank.exists():
        print(f"[ERROR] Test bank directory not found: {test_bank_dir}")
        return cases

    # Recursively find all meta.json files
    for meta_json in sorted(test_bank.rglob("meta.json")):
        try:
            with open(meta_json, "r", encoding="utf-8") as f:
                config = json.load(f)
            discovered_case_id = config.get("case_id")
            if not discovered_case_id:
                print(f"  [WARN] meta.json without case_id: {meta_json}")
                continue

            # Filter by case_id: exact match or prefix match
            if case_id is not None:
                if discovered_case_id != case_id and not discovered_case_id.startswith(case_id + "-"):
                    continue

            cases.append((discovered_case_id, str(meta_json)))
        except (json.JSONDecodeError, IOError) as e:
            print(f"  [WARN] Failed to read {meta_json}: {e}")
            continue

    return cases


def print_summary(results: list):
    """Print a formatted summary of all evaluation results."""
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")

    total = len(results)
    valid_cases = [r for r in results if r["valid"]]
    invalid_cases = [r for r in results if not r["valid"]]
    passed = [r for r in valid_cases if r["score"] == 1]
    failed = [r for r in valid_cases if r["score"] == 0]

    print(f"  Total cases:   {total}")
    print(f"  Valid cases:   {len(valid_cases)}")
    print(f"  Invalid cases: {len(invalid_cases)}")
    print(f"  Passed:        {len(passed)}")
    print(f"  Failed:        {len(failed)}")

    if valid_cases:
        avg_score = sum(r["score"] for r in valid_cases) / len(valid_cases)
        print(f"  Avg score:     {avg_score:.4f}")

    print(f"\nPer-case details:")
    for r in results:
        score_str = {-1: "INVALID", 0: "FAIL", 1: "PASS"}[r["score"]]
        print(f"  [{r['case_id']}] {score_str}")
        for t in r["triggers"]:
            status = "\u2713" if t["final_matched"] else "\u2717"
            eval_method = t.get("eval_method", "vlm")

            if eval_method == "optical_flow":
                # Optical flow trigger: show predicted_motion and scores
                details = t.get("details", {})
                predicted = details.get("predicted_motion", "?")
                expected_action = details.get("expected_action", "?")
                energy = details.get("motion_energy", 0)
                scores = details.get("scores", {})
                print(f"    {status} {t['id']} ({t['role']}): "
                      f"final_answer={t['final_answer']} / expected={t['expected_answer']} "
                      f"[optical_flow: predicted={predicted}, expected_action={expected_action}, "
                      f"energy={energy:.3f}, "
                      f"w={scores.get('w', 0):+.3f} s={scores.get('s', 0):+.3f} "
                      f"a={scores.get('a', 0):+.3f} d={scores.get('d', 0):+.3f}]")
            else:
                # VLM trigger: show batch statistics
                sampling_config = t.get("sampling_config", {})
                agg = sampling_config.get("answer_aggregation", "?")
                num_frames = sampling_config.get("num_frames", 1)
                max_per_req = sampling_config.get("max_frames_per_request", 1)
                n_batches_total = math.ceil(num_frames / max_per_req) if max_per_req > 0 else 1
                n_batches_run = len(t.get("batches", []))
                print(f"    {status} {t['id']} ({t['role']}): "
                      f"final_answer={t['final_answer']} / expected={t['expected_answer']} "
                      f"[{agg}: {n_batches_run}/{n_batches_total} batches]")




def print_fpv_debug_table(results: list):
    """
    Print a debug summary table for all FPV cases evaluated with optical flow.

    Shows expected/predicted action, motion energy, per-action scores, and match status.
    This table is the primary tool for calibrating thresholds after a batch run.
    """
    # Collect FPV optical flow entries
    fpv_entries = []
    for r in results:
        for t in r.get("triggers", []):
            if t.get("eval_method") == "optical_flow":
                details = t.get("details", {})
                scores = details.get("scores", {})
                fpv_entries.append({
                    "case_id": r["case_id"],
                    "expected": details.get("expected_action", "?"),
                    "predicted": details.get("predicted_motion", "?"),
                    "energy": details.get("motion_energy", 0),
                    "w": scores.get("w", 0),
                    "s": scores.get("s", 0),
                    "a": scores.get("a", 0),
                    "d": scores.get("d", 0),
                    "consistency": details.get("dominant_action_consistency", 0),
                    "matched": "YES" if t["final_matched"] else "NO",
                })

    if not fpv_entries:
        return

    # Print table
    sep = "=" * 100
    print(f"\n{sep}")
    print("FPV Optical Flow Debug Summary")
    print(sep)

    # Header
    hdr_case = "case_id"
    hdr = (f"{hdr_case:<40} | {'exp':>3} | {'pred':>8} | {'energy':>7} | "
           f"{'w':>7} | {'s':>7} | {'a':>7} | {'d':>7} | {'cons':>5} | {'match':>5}")
    print(hdr)
    print("-" * len(hdr))

    for e in fpv_entries:
        row = (f"{e['case_id']:<40} | {e['expected']:>3} | {e['predicted']:>8} | "
               f"{e['energy']:>7.3f} | "
               f"{e['w']:>+7.3f} | {e['s']:>+7.3f} | "
               f"{e['a']:>+7.3f} | {e['d']:>+7.3f} | "
               f"{e['consistency']:>5.3f} | {e['matched']:>5}")
        print(row)

    print(sep)
    total = len(fpv_entries)
    matched_count = sum(1 for e in fpv_entries if e["matched"] == "YES")
    print(f"  Total FPV cases: {total}")
    print(f"  Matched: {matched_count}/{total}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Physics Video Generation Evaluator (v3 - Answer Aggregation)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--api_key", type=str, default="EMPTY")
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model", type=str, default=None,
                        help="Model name. Auto-detects if not provided.")
    parser.add_argument("--test_bank_dir", type=str, default="./test_bank")
    parser.add_argument("--video_root", type=str, default="./data/Happy-Oyster")
    parser.add_argument("--case_id", type=str, default=None,
                        help="Specific case ID (e.g., Phy00001). Evaluates all if not set.")
    parser.add_argument("--num_frames", type=int, default=8,
                        help="Global fallback num_frames (when trigger has no sampling_args)")
    parser.add_argument("--max_resolution", type=int, default=384,
                        help="Max frame resolution (longer side)")
    parser.add_argument("--output_dir", type=str, default="./results")

    args = parser.parse_args()

    # Initialize client
    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    # Auto-detect model
    model = args.model
    if model is None:
        try:
            models = client.models.list()
            model = models.data[0].id
            print(f"[INFO] Auto-detected model: {model}")
        except Exception as e:
            print(f"[ERROR] Failed to detect model: {e}")
            sys.exit(1)

    # Discover cases
    cases = discover_cases(args.test_bank_dir, args.case_id)
    if not cases:
        print(f"[ERROR] No test cases found in {args.test_bank_dir}")
        sys.exit(1)

    print(f"[INFO] Found {len(cases)} test case(s)")
    print(f"[INFO] Model: {model}")
    print(f"[INFO] Global num_frames: {args.num_frames}")
    print(f"[INFO] Max resolution: {args.max_resolution}")

    # Evaluate
    all_results = []
    for case_id, json_path in cases:
        with open(json_path, "r", encoding="utf-8") as f:
            case_config = json.load(f)

        video_relative = case_config.get("video_relative_path", f"{case_id}/{case_id}.mp4")
        video_path = os.path.join(args.video_root, video_relative)

        result = evaluate_case(
            client, model, case_config, video_path,
            global_num_frames=args.num_frames,
            max_resolution=args.max_resolution,
            json_path=json_path,
        )
        all_results.append(result)

    # Summary
    print_summary(all_results)

    # FPV debug table (for threshold calibration)
    print_fpv_debug_table(all_results)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(args.output_dir, f"eval_results_{timestamp}.json")
    latest_path = os.path.join(args.output_dir, "eval_results_latest.json")

    output_data = {
        "eval_meta": {
            "model": model,
            "global_num_frames": args.num_frames,
            "max_resolution": args.max_resolution,
            "base_url": args.base_url,
            "video_root": args.video_root,
            "test_bank_dir": args.test_bank_dir,
            "timestamp": datetime.now().isoformat(),
        },
        "results": all_results,
        "summary": {
            "total_cases": len(all_results),
            "valid_cases": sum(1 for r in all_results if r["valid"]),
            "invalid_cases": sum(1 for r in all_results if not r["valid"]),
            "passed": sum(1 for r in all_results if r["score"] == 1),
            "failed": sum(1 for r in all_results if r["score"] == 0),
            "avg_score": (
                sum(r["score"] for r in all_results if r["valid"])
                / max(1, sum(1 for r in all_results if r["valid"]))
            ),
        },
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n[INFO] Results saved to: {output_path}")
    print(f"[INFO] Latest:          {latest_path}")


if __name__ == "__main__":
    main()
