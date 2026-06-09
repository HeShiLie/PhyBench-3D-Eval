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
    python scripts/eval_physics.py \
        --api_key "EMPTY" \
        --base_url "http://localhost:8000/v1" \
        --test_bank_dir ./test_suite/TPV \
        --video_root ./data/Happy-Oyster/TPV \
        --output_dir ./results \
        --num_frames 8 \
        --case_id Phy00001

    python scripts/eval_physics.py \
        --api_key "xz6gpBNmR33auolyjj6zbTgA" \
        --base_url "http://ai-llm-gateway.amap.com/open_api/v1" \
        --model "qwen3-vl-plus"\
        --test_bank_dir ./test_suite/TPV \
        --video_root ./data/Happy-Oyster/TPV \
        --output_dir ./results \
        --num_frames 8 \
        --case_id Phy00001

    python scripts/eval_physics.py \
        --api_key "JZNLQIi0Wk4yspyiHpuCqoxj" \
        --base_url "http://ai-llm-gateway.amap.com/open_api/v1" \
        --model "qwen3.6-plus"\
        --test_bank_dir ./test_suite/TPV \
        --video_root ./data/Happy-Oyster/TPV \
        --output_dir ./results \
        --num_frames 8 \
        --case_id Phy00001

---------------- 规模化：------------------

    python scripts/eval_physics.py \
        --api_key "JZNLQIi0Wk4yspyiHpuCqoxj" \
        --base_url "http://ai-llm-gateway.amap.com/open_api/v1" \
        --model "qwen3-vl-plus"\
        --test_bank_dir ./test_suite \
        --video_root ./outputs/happy_oyster \
        --output_dir ./results \
        --num_frames 8 \
        --case_id Phy00001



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
                  max_resolution: int = 384) -> dict:
    """
    Evaluate a single test case against all its triggers.

    Each trigger independently resolves sampling, extracts frames, and evaluates.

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
        question = trigger["question"]

        # 1. Resolve sampling args
        sampling_config = resolve_sampling_args(
            trigger, global_num_frames, video_duration, video_fps
        )

        print(f"  [{tid}] ({role}) {question[:55]}...")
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
    """Discover test cases from test_bank directory."""
    cases = []
    test_bank = Path(test_bank_dir)

    if not test_bank.exists():
        print(f"[ERROR] Test bank directory not found: {test_bank_dir}")
        return cases

    for case_dir in sorted(test_bank.iterdir()):
        if not case_dir.is_dir():
            continue
        json_file = case_dir / f"{case_dir.name}.json"
        if json_file.exists():
            if case_id is None or case_dir.name == case_id:
                cases.append((case_dir.name, str(json_file)))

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
            agg = t["sampling_config"]["answer_aggregation"]
            n_batches_total = math.ceil(
                t["sampling_config"]["num_frames"] / t["sampling_config"]["max_frames_per_request"]
            )
            n_batches_run = len(t["batches"])
            print(f"    {status} {t['id']} ({t['role']}): "
                  f"final_answer={t['final_answer']} / expected={t['expected_answer']} "
                  f"[{agg}: {n_batches_run}/{n_batches_total} batches]")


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
        )
        all_results.append(result)

    # Summary
    print_summary(all_results)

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
