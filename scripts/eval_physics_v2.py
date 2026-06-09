"""
Physics Video Generation Evaluation Script (v2 - Taxonomy-Aware Scoring)
=========================================================================

Extends v1 with:
    - Taxonomy-aware scoring: mechanics (binary) vs optics (dense voting)
    - Reads taxonomy.domain from metadata.json to select scoring path
    - Optics path: dense frame sampling -> per-frame VLM query -> vote average
    - Results include taxonomy info and per-domain/category statistics

Usage:
    python scripts/eval_physics_v2.py \
        --api_key "JZNLQIi0Wk4yspyiHpuCqoxj" \
        --base_url "http://ai-llm-gateway.amap.com/open_api/v1" \
        --model "qwen3-vl-plus" \
        --test_bank_dir ./test_suite/physics-v5 \
        --video_root ./outputs/happy_oyster \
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
import re
import sys
import threading
import time
from collections import defaultdict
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
    try:
        from optical_flow import evaluate_fpv_action_following
    except ImportError:
        print("Warning: optical_flow module not found. FPV optical flow evaluation will not be available.")
        evaluate_fpv_action_following = None


# =============================================================================
# Viewpoint Inference & Action Resolution (unchanged from v1)
# =============================================================================

def infer_viewpoint(case_config: dict, meta_json_path: str = None) -> str:
    vp = case_config.get("viewpoint")
    if vp:
        vp = vp.lower().strip()
        if vp in ("fpv", "first_person", "1st"):
            return "fpv"
        elif vp in ("tpv", "third_person", "3rd"):
            return "tpv"

    case_id = case_config.get("case_id", "")
    if "1st_data" in case_id:
        return "fpv"
    elif "3rd_data" in case_id:
        return "tpv"

    if meta_json_path:
        path_str = str(meta_json_path)
        if "1st_data" in path_str:
            return "fpv"
        elif "3rd_data" in path_str:
            return "tpv"

    raise ValueError(
        f"Cannot infer viewpoint for case '{case_id}'. "
        f"Please add a 'viewpoint' field ('fpv' or 'tpv') to metadata.json."
    )


def resolve_expected_action(trigger: dict, case_dir: str) -> str:
    explicit = trigger.get("expected_action")
    if explicit:
        action = explicit.lower().strip()
        if action in ("w", "s", "a", "d"):
            return action
        raise ValueError(f"Invalid expected_action in trigger: '{explicit}'")

    action_json_path = os.path.join(case_dir, "action_easy.json")
    if not os.path.exists(action_json_path):
        action_json_path = os.path.join(case_dir, "action.json")
    if not os.path.exists(action_json_path):
        raise FileNotFoundError(
            f"Cannot resolve expected_action: no action json found at {case_dir}"
        )

    with open(action_json_path, "r", encoding="utf-8") as f:
        action_data = json.load(f)

    actions_list = action_data.get("actions", [])
    if not actions_list:
        raise ValueError(f"action json at {action_json_path} has empty actions list")

    from collections import Counter
    key_counter = Counter()
    for entry in actions_list:
        keys = entry.get("keys", [])
        for k in keys:
            k_lower = k.lower().strip()
            if k_lower in ("w", "s", "a", "d"):
                key_counter[k_lower] += 1

    if not key_counter:
        raise ValueError(f"No valid action keys (w/s/a/d) found in {action_json_path}")

    dominant_action, _ = key_counter.most_common(1)[0]
    return dominant_action


# =============================================================================
# FPV Optical Flow Trigger Evaluation (unchanged from v1)
# =============================================================================

def evaluate_trigger_optical_flow(video_path: str, trigger: dict,
                                  case_dir: str) -> dict:
    if evaluate_fpv_action_following is None:
        raise RuntimeError("optical_flow module is not available.")

    expected_action = resolve_expected_action(trigger, case_dir)
    expected_answer = trigger.get("expected_answer", "yes").lower()

    print(f"      [optical_flow] expected_action={expected_action}")

    scoring_args = trigger.get("scoring_args", {})
    num_frame_pairs = scoring_args.get("num_frame_pairs", 8)
    pair_gap_frames = scoring_args.get("pair_gap_frames", 4)
    flow_backend = scoring_args.get("flow_model", "farneback")

    of_result = evaluate_fpv_action_following(
        video_path=video_path,
        expected_action=expected_action,
        num_frame_pairs=num_frame_pairs,
        pair_gap_frames=pair_gap_frames,
        flow_backend=flow_backend,
    )

    predicted_motion = of_result["predicted_motion"]
    final_answer = "yes" if predicted_motion == expected_action else "no"
    final_matched = (final_answer == expected_answer)

    status = "✓" if final_matched else "✗"
    scores = of_result["scores"]
    print(f"       {status} predicted_motion={predicted_motion} / expected={expected_action} "
          f"| energy={of_result['motion_energy']:.3f} "
          f"| scores: w={scores['w']:+.3f} s={scores['s']:+.3f} "
          f"a={scores['a']:+.3f} d={scores['d']:+.3f}")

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
# Answer Aggregation (unchanged from v1)
# =============================================================================

def aggregate_answers(answers: list, mode: str) -> str:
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
        raise ValueError(f"Unknown aggregation mode: '{mode}'.")


# =============================================================================
# Sampling Args Resolution (unchanged from v1)
# =============================================================================

def resolve_sampling_args(trigger: dict, global_num_frames: int,
                          video_duration: float, video_fps: float) -> dict:
    sampling_args = trigger.get("sampling_args")

    if sampling_args is None:
        return {
            "num_frames": global_num_frames,
            "max_frames_per_request": global_num_frames,
            "answer_aggregation": "all_yes",
        }

    num_frames = sampling_args.get("num_frames")
    if num_frames is None:
        fps_val = sampling_args.get("fps")
        if fps_val is not None and fps_val > 0:
            num_frames = math.ceil(video_duration * fps_val)
        else:
            num_frames = global_num_frames

    max_frames_per_request = sampling_args.get("max_frames_per_request")
    if max_frames_per_request is None or max_frames_per_request <= 0:
        max_frames_per_request = num_frames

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
# Video Frame Extraction (unchanged from v1)
# =============================================================================

def extract_frames(video_path: str, num_frames: int = 16, max_resolution: int = 384) -> dict:
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frames = len(vr)
    video_fps = vr.get_avg_fps()
    duration_sec = total_frames / video_fps

    if total_frames <= num_frames:
        frame_indices = list(range(total_frames))
    else:
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()

    frames_np = vr.get_batch(frame_indices).asnumpy()

    results = []
    for i, idx in enumerate(frame_indices):
        timestamp_sec = idx / video_fps
        img = Image.fromarray(frames_np[i])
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
# VLM Message Construction (unchanged from v1)
# =============================================================================

def build_vlm_message(frames: list, question: str,
                      video_duration: float, video_fps: float) -> list:
    num_frames = len(frames)
    timestamps = [f"{f['timestamp_sec']:.2f}s" for f in frames]
    timestamp_str = ", ".join(timestamps)

    context_text = (
        f"You are analyzing a video that lasts {video_duration:.2f} seconds (original fps: {video_fps}).\n"
        f"I am showing you {num_frames} frames from this video.\n"
        f"These frames are located at timestamps: [{timestamp_str}].\n\n"
        f"Based on these frames, answer the following question.\n"
        f"First, think step by step inside <think></think> tags.\n"
        f"Then, give your final answer (ONLY 'yes' or 'no') inside <answer></answer> tags.\n\n"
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


def build_vlm_message_single_frame(frame: dict, question: str,
                                   video_duration: float, video_fps: float) -> list:
    """Build VLM message for a single frame (used in dense voting)."""
    context_text = (
        f"You are analyzing a single frame from a video that lasts {video_duration:.2f} seconds "
        f"(original fps: {video_fps}).\n"
        f"This frame is at timestamp: {frame['timestamp_sec']:.2f}s.\n\n"
        f"Based on this frame, answer the following question.\n"
        f"First, think step by step inside <think></think> tags.\n"
        f"Then, give your final answer (ONLY 'yes' or 'no') inside <answer></answer> tags.\n\n"
        f"Question: {question}"
    )

    content = [
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{frame['frame_base64']}",
            }
        },
        {
            "type": "text",
            "text": context_text,
        }
    ]

    return [{"role": "user", "content": content}]


# =============================================================================
# Rate Limiter
# =============================================================================

class RateLimiter:
    """Token-bucket rate limiter that enforces QPM (queries per minute)."""

    def __init__(self, qpm: int):
        self.min_interval = 60.0 / qpm if qpm > 0 else 0
        self._last_call = 0.0
        self._lock = threading.Lock()

    def wait(self):
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_call = time.monotonic()


# Global rate limiter, initialized in main()
_rate_limiter: RateLimiter = None


# =============================================================================
# VLM Query
# =============================================================================

def query_vlm(client: OpenAI, model: str, messages: list, max_retries: int = 6) -> str:
    for attempt in range(max_retries):
        if _rate_limiter:
            _rate_limiter.wait()
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=500,
                temperature=0,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False}
                },
            )

            if not response.choices:
                error_msg = getattr(response, 'error', None)
                if error_msg:
                    raise RuntimeError(f"Gateway error: {error_msg}")
                raise RuntimeError("Empty response: choices is null/empty")

            content = response.choices[0].message.content
            if content is None:
                reasoning = getattr(response.choices[0].message, 'reasoning_content', None)
                if reasoning:
                    return reasoning.strip()
                raise RuntimeError("Model returned null content")

            return content.strip()
        except Exception as e:
            is_rate_limit = "429" in str(e) or "rate" in str(e).lower()
            if attempt < max_retries - 1:
                if is_rate_limit:
                    wait_time = min(30 + 15 * attempt, 90)
                else:
                    wait_time = 2 ** attempt
                print(f"    [WARN] VLM query failed (attempt {attempt + 1}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"    [ERROR] VLM query failed after {max_retries} attempts: {e}")
                return f"ERROR: {str(e)}"


# =============================================================================
# Answer Parsing
# =============================================================================

def parse_response(response: str) -> dict:
    """
    Parse VLM response with <think>...</think> and <answer>...</answer> tags.

    Returns:
        {"thinking": str or None, "answer": "yes"/"no"/"unclear"}
    """
    if not response or response.startswith("ERROR:"):
        return {"thinking": None, "answer": "unclear"}

    text = response

    # Extract thinking
    thinking = None
    think_match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if think_match:
        thinking = think_match.group(1).strip()

    # Extract answer from <answer> tag
    answer_match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if answer_match:
        answer_text = answer_match.group(1).strip().lower().rstrip(".")
        if answer_text.startswith("yes"):
            return {"thinking": thinking, "answer": "yes"}
        elif answer_text.startswith("no"):
            return {"thinking": thinking, "answer": "no"}
        return {"thinking": thinking, "answer": "unclear"}

    # Fallback: strip thinking tags and parse remainder
    remainder = text
    if think_match:
        remainder = text[think_match.end():].strip()
    # Also handle Qwen3 native thinking tags
    qwen_think_close = "</" + "think>"
    if qwen_think_close in remainder:
        remainder = remainder.split(qwen_think_close)[-1].strip()

    remainder = remainder.lower().strip().rstrip(".")

    if remainder.startswith("yes"):
        return {"thinking": thinking, "answer": "yes"}
    elif remainder.startswith("no"):
        return {"thinking": thinking, "answer": "no"}

    if len(remainder) < 100:
        if "yes" in remainder and "no" not in remainder:
            return {"thinking": thinking, "answer": "yes"}
        elif "no" in remainder and "yes" not in remainder:
            return {"thinking": thinking, "answer": "no"}

    return {"thinking": thinking, "answer": "unclear"}


# =============================================================================
# Batched Trigger Evaluation (mechanics path - same as v1)
# =============================================================================

def evaluate_trigger_batched(client: OpenAI, model: str, frames_data: dict,
                             trigger: dict, sampling_config: dict) -> dict:
    question = trigger["question"]
    expected = trigger["expected_answer"].lower()
    max_per_req = sampling_config["max_frames_per_request"]
    answer_aggregation = sampling_config["answer_aggregation"]

    all_frames = frames_data["frames"]
    video_duration = frames_data["duration_sec"]
    video_fps = frames_data["fps"]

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

        messages = build_vlm_message(batch_frames, question, video_duration, video_fps)
        raw_response = query_vlm(client, model, messages)
        parsed = parse_response(raw_response)
        parsed_answer = parsed["answer"]

        batch_result = {
            "batch_idx": batch_idx,
            "frame_indices": [f["frame_index"] for f in batch_frames],
            "timestamps": [f["timestamp_sec"] for f in batch_frames],
            "raw_response": raw_response,
            "thinking": parsed["thinking"],
            "parsed_answer": parsed_answer,
        }
        batch_results.append(batch_result)
        batch_answers.append(parsed_answer)

        if answer_aggregation == "any_yes" and parsed_answer == "yes":
            break
        if answer_aggregation == "all_yes" and parsed_answer == "no":
            break

    final_answer = aggregate_answers(batch_answers, answer_aggregation)
    final_matched = (final_answer == expected)

    status = "✓" if final_matched else "✗"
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
        "eval_method": "vlm_batched",
    }


# =============================================================================
# Dense Voting Trigger Evaluation (NEW - optics path)
# =============================================================================

def evaluate_trigger_dense_voting(client: OpenAI, model: str, frames_data: dict,
                                  trigger: dict, sampling_config: dict) -> dict:
    """
    Evaluate a trigger using dense per-frame voting.

    Each frame is independently queried with the same question.
    Final score = yes_count / (yes_count + no_count).
    'unclear' answers are excluded from the vote.

    Returns a trigger result dict with vote_score (float 0~1).
    """
    question = trigger["question"]
    expected = trigger["expected_answer"].lower()

    all_frames = frames_data["frames"]
    video_duration = frames_data["duration_sec"]
    video_fps = frames_data["fps"]

    num_frames = len(all_frames)
    frame_results = []
    yes_count = 0
    no_count = 0
    unclear_count = 0

    print(f"      [dense_voting] querying {num_frames} frames individually...")

    for i, frame in enumerate(all_frames):
        if (i + 1) % 20 == 0 or i == num_frames - 1:
            print(f"        frame {i + 1}/{num_frames} "
                  f"(yes={yes_count} no={no_count} unclear={unclear_count})")

        messages = build_vlm_message_single_frame(frame, question, video_duration, video_fps)
        raw_response = query_vlm(client, model, messages)
        parsed = parse_response(raw_response)
        parsed_answer = parsed["answer"]

        frame_results.append({
            "frame_index": frame["frame_index"],
            "timestamp_sec": frame["timestamp_sec"],
            "raw_response": raw_response,
            "thinking": parsed["thinking"],
            "parsed_answer": parsed_answer,
        })

        if parsed_answer == "yes":
            yes_count += 1
        elif parsed_answer == "no":
            no_count += 1
        else:
            unclear_count += 1

    # Compute vote score
    valid_votes = yes_count + no_count
    if valid_votes == 0:
        vote_score = 0.0
        final_answer = "unclear"
    else:
        vote_score = yes_count / valid_votes
        if expected == "yes":
            final_answer = "yes" if vote_score > 0.5 else "no"
        else:
            final_answer = "no" if vote_score <= 0.5 else "yes"

    final_matched = (final_answer == expected)

    status = "✓" if final_matched else "✗"
    print(f"       {status} vote_score={vote_score:.3f} "
          f"(yes={yes_count}, no={no_count}, unclear={unclear_count}) "
          f"/ expected={expected}")

    return {
        "id": trigger["id"],
        "role": trigger["role"],
        "question": question,
        "expected_answer": expected,
        "sampling_config": sampling_config,
        "frame_votes": frame_results,
        "vote_score": round(vote_score, 4),
        "yes_count": yes_count,
        "no_count": no_count,
        "unclear_count": unclear_count,
        "final_answer": final_answer,
        "final_matched": final_matched,
        "eval_method": "dense_voting",
    }


# =============================================================================
# Case Evaluation (v2 - taxonomy-aware)
# =============================================================================

def evaluate_case(client: OpenAI, model: str, case_config: dict,
                  video_path: str, global_num_frames: int,
                  max_resolution: int = 384,
                  json_path: str = None,
                  optics_fps: float = 10.0) -> dict:
    """
    Evaluate a single test case against all its triggers.

    v2 changes:
        - Reads taxonomy.domain to decide scoring path
        - mechanics: binary scoring (same as v1)
        - optics: dense voting for score triggers -> continuous score
    """
    case_id = case_config["case_id"]
    taxonomy = case_config.get("taxonomy", {})
    domain = taxonomy.get("domain", "mechanics")
    category = taxonomy.get("category", "unknown")

    print(f"\n{'='*60}")
    print(f"[{case_id}] Evaluating: {video_path}")
    print(f"  Taxonomy: {domain}/{category}")
    print(f"{'='*60}")

    if not os.path.exists(video_path):
        print(f"  [SKIP] Video file not found: {video_path}")
        return None

    # Infer viewpoint
    try:
        viewpoint = infer_viewpoint(case_config, meta_json_path=json_path)
    except ValueError as e:
        print(f"  [WARN] {e}. Defaulting to VLM evaluation for all triggers.")
        viewpoint = "tpv"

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
    score_triggers_results = []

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
            print(f"  [{tid}] ({role}) [optical_flow] {question[:45]}...")
            try:
                trigger_result = evaluate_trigger_optical_flow(
                    video_path, trigger, case_dir
                )
            except Exception as e:
                print(f"      [ERROR] Optical flow failed: {e}. Falling back to VLM.")
                use_optical_flow = False

        if not use_optical_flow:
            # Determine: optics score triggers use dense voting
            use_dense_voting = (domain == "optics" and role == "score")

            if use_dense_voting:
                # Dense voting path for optics score triggers
                # Override sampling: use high fps for dense frames, cap at 100
                dense_num_frames = min(math.ceil(video_duration * optics_fps), 100)
                sampling_config = {
                    "num_frames": dense_num_frames,
                    "max_frames_per_request": 1,
                    "answer_aggregation": "dense_voting",
                }

                print(f"  [{tid}] ({role}) [dense_voting] {question[:45]}...")
                print(f"      sampling: {dense_num_frames} frames (cap=100, per-frame voting)")

                frames_data = extract_frames(
                    video_path,
                    num_frames=dense_num_frames,
                    max_resolution=max_resolution,
                )

                trigger_result = evaluate_trigger_dense_voting(
                    client, model, frames_data, trigger, sampling_config
                )
            else:
                # Standard batched path (validity triggers + mechanics score triggers)
                sampling_config = resolve_sampling_args(
                    trigger, global_num_frames, video_duration, video_fps
                )

                # Cap mechanics score triggers to hard limit (32 frames max)
                if domain == "mechanics" and role == "score":
                    max_frames = 32
                    if sampling_config["num_frames"] > max_frames:
                        sampling_config["num_frames"] = max_frames
                        sampling_config["max_frames_per_request"] = min(
                            sampling_config["max_frames_per_request"], max_frames
                        )

                print(f"  [{tid}] ({role}) [VLM] {question[:50]}...")
                print(f"      sampling: {sampling_config['num_frames']} frames, "
                      f"batch={sampling_config['max_frames_per_request']}, "
                      f"agg={sampling_config['answer_aggregation']}")

                frames_data = extract_frames(
                    video_path,
                    num_frames=sampling_config["num_frames"],
                    max_resolution=max_resolution,
                )

                trigger_result = evaluate_trigger_batched(
                    client, model, frames_data, trigger, sampling_config
                )

        trigger_results.append(trigger_result)

        # Apply validity/score logic
        if role == "validity" and not trigger_result["final_matched"]:
            is_valid = False
            print(f"  [!] Validity check failed at {tid}. Marking INVALID.")
            break
        elif role == "score":
            score_triggers_results.append(trigger_result)

    # Compute final score
    if not is_valid:
        final_score = -1.0
    elif not score_triggers_results:
        final_score = 1.0
    elif domain == "optics":
        # Optics: average vote_scores from dense voting triggers
        vote_scores = [t.get("vote_score", 1.0 if t["final_matched"] else 0.0)
                       for t in score_triggers_results]
        final_score = sum(vote_scores) / len(vote_scores)
    else:
        # Mechanics: binary (all match -> 1, else 0)
        all_matched = all(t["final_matched"] for t in score_triggers_results)
        final_score = 1.0 if all_matched else 0.0

    result = {
        "case_id": case_id,
        "video_path": video_path,
        "viewpoint": viewpoint,
        "taxonomy": taxonomy,
        "valid": is_valid,
        "score": round(final_score, 4),
        "triggers": trigger_results,
    }

    if final_score < 0:
        score_str = "INVALID"
    elif domain == "optics":
        score_str = f"{final_score:.3f}"
    else:
        score_str = "PASS" if final_score == 1.0 else "FAIL"

    print(f"\n  >>> [{case_id}] Result: {score_str} (score={final_score:.4f})")

    return result


# =============================================================================
# Main
# =============================================================================

def discover_cases(test_bank_dir: str, case_id: str = None) -> list:
    cases = []
    test_bank = Path(test_bank_dir)

    if not test_bank.exists():
        print(f"[ERROR] Test bank directory not found: {test_bank_dir}")
        return cases

    for meta_json in sorted(test_bank.rglob("metadata.json")):
        try:
            with open(meta_json, "r", encoding="utf-8") as f:
                config = json.load(f)
            discovered_case_id = config.get("case_id")
            if not discovered_case_id:
                continue

            if case_id is not None:
                if discovered_case_id != case_id and not discovered_case_id.startswith(case_id + "-"):
                    continue

            cases.append((discovered_case_id, str(meta_json)))
        except (json.JSONDecodeError, IOError):
            continue

    return cases


def print_summary(results: list):
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")

    total = len(results)
    valid_cases = [r for r in results if r["valid"]]
    invalid_cases = [r for r in results if not r["valid"]]

    print(f"  Total cases:   {total}")
    print(f"  Valid cases:   {len(valid_cases)}")
    print(f"  Invalid cases: {len(invalid_cases)}")

    if valid_cases:
        avg_score = sum(r["score"] for r in valid_cases) / len(valid_cases)
        print(f"  Avg score:     {avg_score:.4f}")

    # Per-domain/category breakdown
    domain_scores = defaultdict(list)
    category_scores = defaultdict(list)
    vp_domain_scores = defaultdict(list)
    for r in valid_cases:
        taxonomy = r.get("taxonomy", {})
        domain = taxonomy.get("domain", "unknown")
        category = taxonomy.get("category", "unknown")
        vp = r.get("viewpoint", "unknown")
        domain_scores[domain].append(r["score"])
        category_scores[f"{domain}/{category}"].append(r["score"])
        vp_domain_scores[f"{vp}/{domain}"].append(r["score"])

    print(f"\n  By viewpoint × domain:")
    for key in sorted(vp_domain_scores.keys()):
        scores = vp_domain_scores[key]
        avg = sum(scores) / len(scores)
        print(f"    {key}: avg={avg:.4f} (n={len(scores)})")

    print(f"\n  By domain:")
    for domain in sorted(domain_scores.keys()):
        scores = domain_scores[domain]
        avg = sum(scores) / len(scores)
        print(f"    {domain}: avg={avg:.4f} (n={len(scores)})")

    print(f"\n  By category:")
    for cat in sorted(category_scores.keys()):
        scores = category_scores[cat]
        avg = sum(scores) / len(scores)
        print(f"    {cat}: avg={avg:.4f} (n={len(scores)})")

    # Per-case details
    print(f"\n  Per-case details:")
    for r in results:
        taxonomy = r.get("taxonomy", {})
        domain = taxonomy.get("domain", "?")
        category = taxonomy.get("category", "?")

        if r["score"] < 0:
            score_str = "INVALID"
        elif domain == "optics":
            score_str = f"{r['score']:.3f}"
        else:
            score_str = "PASS" if r["score"] == 1.0 else "FAIL"

        print(f"    [{r['case_id']}] {score_str}  ({domain}/{category})")


def print_fpv_debug_table(results: list):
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

    sep = "=" * 100
    print(f"\n{sep}")
    print("FPV Optical Flow Debug Summary")
    print(sep)

    hdr = (f"{'case_id':<40} | {'exp':>3} | {'pred':>8} | {'energy':>7} | "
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
    print(f"  Total FPV cases: {total}, Matched: {matched_count}/{total}")


def resolve_video_path(json_path: str, test_bank_dir: str,
                       video_root: str, case_config: dict) -> str:
    """
    Resolve the video file path for a test case.

    Search order:
        1. {video_root}/{relative_case_dir}/video_pred.mp4
           (relative_case_dir derived from json_path relative to test_bank_dir,
            e.g. 1st_data/Urban/0000)
        2. {video_root}/{video_relative_path} from metadata.json
        3. Return the path from option 1 (even if not exists, let downstream report error)
    """
    # Derive case directory relative to test_bank_dir
    json_abs = os.path.abspath(json_path)
    bank_abs = os.path.abspath(test_bank_dir)
    case_dir_abs = os.path.dirname(json_abs)

    if case_dir_abs.startswith(bank_abs):
        relative_case_dir = os.path.relpath(case_dir_abs, bank_abs)
    else:
        relative_case_dir = None

    # Option 1: video_pred.mp4 in matching directory structure
    if relative_case_dir:
        candidate = os.path.join(video_root, relative_case_dir, "video_pred.mp4")
        if os.path.exists(candidate):
            return candidate

    # Option 2: video_relative_path from metadata (legacy format)
    video_relative = case_config.get("video_relative_path")
    if video_relative:
        candidate = os.path.join(video_root, video_relative)
        if os.path.exists(candidate):
            return candidate

    # Fallback: return option 1 path (will trigger "not found" downstream)
    if relative_case_dir:
        return os.path.join(video_root, relative_case_dir, "video_pred.mp4")
    return os.path.join(video_root, case_config.get("case_id", "unknown"), "video_pred.mp4")


def main():
    parser = argparse.ArgumentParser(
        description="Physics Video Generation Evaluator (v2 - Taxonomy-Aware)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--api_key", type=str, default="EMPTY")
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--test_bank_dir", type=str, default="./test_suite/physics-v5")
    parser.add_argument("--video_root", type=str, default="./outputs/happy_oyster")
    parser.add_argument("--case_id", type=str, default=None)
    parser.add_argument("--num_frames", type=int, default=8,
                        help="Global fallback num_frames for mechanics triggers")
    parser.add_argument("--optics_fps", type=float, default=5.0,
                        help="Frame sampling rate (fps) for optics dense voting")
    parser.add_argument("--qpm", type=int, default=50,
                        help="Max queries per minute to VLM API (rate limiting)")
    parser.add_argument("--max_resolution", type=int, default=384)
    parser.add_argument("--output_dir", type=str, default="./results")

    args = parser.parse_args()

    # Initialize rate limiter
    global _rate_limiter
    _rate_limiter = RateLimiter(args.qpm)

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
    print(f"[INFO] Global num_frames (mechanics): {args.num_frames}")
    print(f"[INFO] Optics dense voting fps: {args.optics_fps}")
    print(f"[INFO] Mechanics frames cap: 32")
    print(f"[INFO] Max resolution: {args.max_resolution}")
    print(f"[INFO] QPM rate limit: {args.qpm}")

    # Evaluate
    all_results = []
    skipped_count = 0
    for case_id, json_path in cases:
        with open(json_path, "r", encoding="utf-8") as f:
            case_config = json.load(f)

        video_path = resolve_video_path(
            json_path, args.test_bank_dir, args.video_root, case_config
        )

        result = evaluate_case(
            client, model, case_config, video_path,
            global_num_frames=args.num_frames,
            max_resolution=args.max_resolution,
            json_path=json_path,
            optics_fps=args.optics_fps,
        )
        if result is not None:
            all_results.append(result)
        else:
            skipped_count += 1

    if skipped_count > 0:
        print(f"\n[INFO] Skipped {skipped_count} case(s) due to missing video files")

    # Summary
    print_summary(all_results)
    print_fpv_debug_table(all_results)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(args.output_dir, f"eval_v2_results_{timestamp}.json")
    latest_path = os.path.join(args.output_dir, "eval_v2_results_latest.json")

    # Build summary stats
    valid_results = [r for r in all_results if r["valid"]]
    domain_stats = defaultdict(lambda: {"scores": [], "count": 0})
    category_stats = defaultdict(lambda: {"scores": [], "count": 0})
    vp_domain_stats = defaultdict(lambda: {"scores": [], "count": 0})
    for r in valid_results:
        t = r.get("taxonomy", {})
        d = t.get("domain", "unknown")
        c = t.get("category", "unknown")
        vp = r.get("viewpoint", "unknown")
        domain_stats[d]["scores"].append(r["score"])
        domain_stats[d]["count"] += 1
        category_stats[f"{d}/{c}"]["scores"].append(r["score"])
        category_stats[f"{d}/{c}"]["count"] += 1
        vp_domain_stats[f"{vp}/{d}"]["scores"].append(r["score"])
        vp_domain_stats[f"{vp}/{d}"]["count"] += 1

    domain_summary = {}
    for k, v in domain_stats.items():
        domain_summary[k] = {
            "count": v["count"],
            "avg_score": round(sum(v["scores"]) / len(v["scores"]), 4) if v["scores"] else 0,
        }
    category_summary = {}
    for k, v in category_stats.items():
        category_summary[k] = {
            "count": v["count"],
            "avg_score": round(sum(v["scores"]) / len(v["scores"]), 4) if v["scores"] else 0,
        }
    vp_domain_summary = {}
    for k, v in vp_domain_stats.items():
        vp_domain_summary[k] = {
            "count": v["count"],
            "avg_score": round(sum(v["scores"]) / len(v["scores"]), 4) if v["scores"] else 0,
        }

    output_data = {
        "eval_meta": {
            "script_version": "v2",
            "model": model,
            "global_num_frames": args.num_frames,
            "optics_fps": args.optics_fps,
            "max_resolution": args.max_resolution,
            "base_url": args.base_url,
            "video_root": args.video_root,
            "test_bank_dir": args.test_bank_dir,
            "timestamp": datetime.now().isoformat(),
        },
        "results": all_results,
        "summary": {
            "total_cases": len(all_results),
            "valid_cases": len(valid_results),
            "skipped_cases": skipped_count,
            "invalid_cases": len(all_results) - len(valid_results),
            "avg_score": round(
                sum(r["score"] for r in valid_results) / max(1, len(valid_results)), 4
            ),
            "by_domain": domain_summary,
            "by_viewpoint_domain": vp_domain_summary,
            "by_category": category_summary,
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
