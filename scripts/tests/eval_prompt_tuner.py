"""
Eval Prompt Tuner — interactive web UI for iterating on eval trigger prompts.

Launch:
    python scripts/tests/eval_prompt_tuner.py --port 7860

    # Custom paths
    python scripts/tests/eval_prompt_tuner.py \
        --port 7860 \
        --project-root /mnt/xlab-nas-wm/gaozhe.gz/codes/PlayGround/Attempts_On_PhyBench_Design \
        --test-bank physics-v5
"""

import argparse
import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from flask import Flask, request, jsonify, send_file
from openai import OpenAI

try:
    from decord import VideoReader, cpu
except ImportError:
    print("Error: decord is required. pip install decord")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("Error: Pillow is required. pip install Pillow")
    sys.exit(1)

# =============================================================================
# Globals (populated at startup)
# =============================================================================
PROJECT_ROOT: Path = None
TEST_BANK_DIR: Path = None
VIDEO_DIRS: list = []
CACHED_CASES: list = []
CACHED_MODELS: dict = {}

app = Flask(__name__)


# =============================================================================
# Data loading
# =============================================================================

def discover_all_cases(test_bank: Path) -> list:
    cases = []
    for meta_path in sorted(test_bank.rglob("metadata.json")):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            case_id = config.get("case_id")
            if not case_id:
                continue
            cases.append({
                "case_id": case_id,
                "meta_path": str(meta_path),
                "case_dir": str(meta_path.parent),
                "config": config,
            })
        except (json.JSONDecodeError, IOError):
            continue
    return cases


def discover_models(video_dirs: list, cases: list) -> dict:
    """Discover available models and which cases have videos across multiple dirs."""
    models = {}
    for vdir in video_dirs:
        if not vdir.exists():
            continue
        for model_dir in sorted(vdir.iterdir()):
            if not model_dir.is_dir():
                continue
            model_name = model_dir.name
            if model_name not in models:
                models[model_name] = {"dir": str(model_dir), "videos": {}, "count": 0}
            for case in cases:
                if case["case_id"] in models[model_name]["videos"]:
                    continue
                video_path = find_video_for_case(model_dir, case)
                if video_path and os.path.exists(video_path):
                    models[model_name]["videos"][case["case_id"]] = video_path
            models[model_name]["count"] = len(models[model_name]["videos"])

    return {k: v for k, v in models.items() if v["count"] > 0}


def find_video_for_case(model_dir: Path, case: dict) -> str:
    config = case["config"]
    case_dir_rel = os.path.relpath(case["case_dir"], str(TEST_BANK_DIR))

    # shikewei_data layout: {model}/physics/{1st_data}/{Scene}/{NNNN}/video_pred.mp4
    candidate = model_dir / "physics" / case_dir_rel / "video_pred.mp4"
    if candidate.exists():
        return str(candidate)

    # outputs layout: {model}/{1st_data}/{Scene}/{NNNN}/video_pred.mp4
    candidate = model_dir / case_dir_rel / "video_pred.mp4"
    if candidate.exists():
        return str(candidate)

    # legacy: video_relative_path from metadata
    video_rel = config.get("video_relative_path")
    if video_rel:
        candidate = model_dir / video_rel
        if candidate.exists():
            return str(candidate)

    return None


# =============================================================================
# Video frame extraction
# =============================================================================

def extract_frames(video_path: str, num_frames: int = 8,
                   max_resolution: int = 384) -> dict:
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
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        results.append({
            "frame_base64": base64.b64encode(buf.getvalue()).decode("utf-8"),
            "timestamp_sec": round(timestamp_sec, 2),
            "frame_index": idx,
        })

    return {
        "frames": results,
        "duration_sec": round(duration_sec, 2),
        "fps": round(video_fps, 2),
        "total_frames": total_frames,
    }


def extract_frames_at_timestamps(video_path: str, timestamps: list,
                                 max_resolution: int = 384) -> dict:
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frames = len(vr)
    video_fps = vr.get_avg_fps()
    duration_sec = total_frames / video_fps

    frame_indices = []
    for ts in timestamps:
        idx = int(round(ts * video_fps))
        idx = max(0, min(idx, total_frames - 1))
        frame_indices.append(idx)

    frames_np = vr.get_batch(frame_indices).asnumpy()
    results = []
    for i, idx in enumerate(frame_indices):
        timestamp_sec = idx / video_fps
        img = Image.fromarray(frames_np[i])
        w, h = img.size
        if max(w, h) > max_resolution:
            scale = max_resolution / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        results.append({
            "frame_base64": base64.b64encode(buf.getvalue()).decode("utf-8"),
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
# VLM interaction
# =============================================================================

def build_vlm_messages(frames: list, question: str,
                       video_duration: float, video_fps: float) -> list:
    timestamps = [f"{f['timestamp_sec']:.2f}s" for f in frames]
    context = (
        f"You are analyzing a video that lasts {video_duration:.2f} seconds "
        f"(original fps: {video_fps}).\n"
        f"I am showing you {len(frames)} frames from this video.\n"
        f"These frames are located at timestamps: [{', '.join(timestamps)}].\n\n"
        f"Based on these frames, answer the following question.\n"
        f"Give your final answer (ONLY 'yes' or 'no') inside <answer></answer> tags.\n\n"
        f"Question: {question}"
    )
    content = []
    for frame in frames:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{frame['frame_base64']}"},
        })
    content.append({"type": "text", "text": context})
    return [{"role": "user", "content": content}]


def build_vlm_messages_single(frame: dict, question: str,
                              video_duration: float, video_fps: float) -> list:
    context = (
        f"You are analyzing a single frame from a video that lasts {video_duration:.2f} seconds "
        f"(original fps: {video_fps}).\n"
        f"This frame is at timestamp: {frame['timestamp_sec']:.2f}s.\n\n"
        f"Based on this frame, answer the following question.\n"
        f"Give your final answer (ONLY 'yes' or 'no') inside <answer></answer> tags.\n\n"
        f"Question: {question}"
    )
    content = [
        {"type": "image_url",
         "image_url": {"url": f"data:image/jpeg;base64,{frame['frame_base64']}"}},
        {"type": "text", "text": context},
    ]
    return [{"role": "user", "content": content}]


def query_vlm(client: OpenAI, model: str, messages: list,
              max_retries: int = 3) -> dict:
    """Returns {"content": str, "reasoning": str|None}."""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=8192,
                temperature=0,
                extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            )
            if not resp.choices:
                raise RuntimeError("Empty response")
            msg = resp.choices[0].message
            content = (msg.content or "").strip()
            # reasoning_content may live in different places depending on SDK version
            reasoning = getattr(msg, "reasoning_content", None)
            if reasoning is None and hasattr(msg, "model_extra"):
                reasoning = (msg.model_extra or {}).get("reasoning_content")
            if reasoning is None:
                try:
                    raw_msg = msg.model_dump()
                    reasoning = raw_msg.get("reasoning_content")
                except Exception:
                    pass
            if reasoning:
                reasoning = reasoning.strip()
            # Fallback: if content has <think> tags, extract from there
            if not reasoning and content:
                think_match = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
                if think_match:
                    reasoning = think_match.group(1).strip()
                    content = content[think_match.end():].strip()
            if not content and not reasoning:
                raise RuntimeError("Null content and reasoning")
            return {"content": content, "reasoning": reasoning}
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt if "429" not in str(e) else 15
                time.sleep(wait)
            else:
                return {"content": f"ERROR: {e}", "reasoning": None}


def parse_response(vlm_result: dict) -> dict:
    content = vlm_result.get("content", "")
    reasoning = vlm_result.get("reasoning")

    if not content or content.startswith("ERROR:"):
        return {"thinking": reasoning, "answer": "unclear", "raw": content}

    # Extract answer from <answer> tag
    answer_match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
    if answer_match:
        ans = answer_match.group(1).strip().lower().rstrip(".")
        if ans.startswith("yes"):
            return {"thinking": reasoning, "answer": "yes", "raw": content}
        elif ans.startswith("no"):
            return {"thinking": reasoning, "answer": "no", "raw": content}
        return {"thinking": reasoning, "answer": "unclear", "raw": content}

    # Fallback: parse content directly
    text = content.lower().strip().rstrip(".")
    if text.startswith("yes"):
        return {"thinking": reasoning, "answer": "yes", "raw": content}
    elif text.startswith("no"):
        return {"thinking": reasoning, "answer": "no", "raw": content}

    if len(text) < 100:
        if "yes" in text and "no" not in text:
            return {"thinking": reasoning, "answer": "yes", "raw": content}
        if "no" in text and "yes" not in text:
            return {"thinking": reasoning, "answer": "no", "raw": content}

    return {"thinking": reasoning, "answer": "unclear", "raw": content}


# =============================================================================
# Flask routes
# =============================================================================

@app.route("/")
def index():
    cases_for_frontend = []
    for c in CACHED_CASES:
        cfg = c["config"]
        taxonomy = cfg.get("taxonomy", {})
        model_availability = {}
        for model_name, model_info in CACHED_MODELS.items():
            model_availability[model_name] = c["case_id"] in model_info["videos"]
        cases_for_frontend.append({
            "case_id": cfg["case_id"],
            "description": cfg.get("description", ""),
            "perspective": cfg.get("perspective", ""),
            "domain": taxonomy.get("domain", ""),
            "category": taxonomy.get("category", ""),
            "triggers": cfg.get("triggers", []),
            "models": model_availability,
        })

    models_for_frontend = {}
    for name, info in CACHED_MODELS.items():
        models_for_frontend[name] = {"count": info["count"]}

    init_data = {
        "cases": cases_for_frontend,
        "models": models_for_frontend,
        "default_api": {
            "base_url": "http://ai-llm-gateway.amap.com/open_api/v1",
            "api_key": "JZNLQIi0Wk4yspyiHpuCqoxj",
            "model": "qwen3-vl-plus",
        },
    }

    data_json = json.dumps(init_data, ensure_ascii=True)
    return HTML_PAGE.replace('"__PLACEHOLDER__"', data_json)


@app.route("/video/<model_name>/<case_id>")
def serve_video(model_name, case_id):
    model_info = CACHED_MODELS.get(model_name)
    if not model_info:
        return "Model not found", 404
    video_path = model_info["videos"].get(case_id)
    if not video_path or not os.path.exists(video_path):
        return "Video not found", 404
    return send_file(video_path, mimetype="video/mp4", conditional=True)


@app.route("/first_frame/<path:case_rel>")
def serve_first_frame(case_rel):
    full = TEST_BANK_DIR / case_rel / "first_frame.png"
    if not full.exists():
        return "Not found", 404
    return send_file(str(full), mimetype="image/png")


@app.route("/api/eval_trigger", methods=["POST"])
def api_eval_trigger():
    try:
        data = request.json
        case_id = data["case_id"]
        model_name = data["model_name"]
        trigger = data["trigger"]
        api_cfg = data["api_config"]
        sampling = data.get("sampling", {})

        num_frames = sampling.get("num_frames", 8)
        max_frames_per_request = sampling.get("max_frames_per_request", num_frames)
        eval_mode = sampling.get("eval_mode", "batched")
        max_resolution = sampling.get("max_resolution", 384)
        timestamps_str = sampling.get("timestamps", "").strip()
        frames_per_vote = sampling.get("frames_per_vote", 1)

        model_info = CACHED_MODELS.get(model_name)
        if not model_info:
            return jsonify({"error": f"Model '{model_name}' not found"}), 400
        video_path = model_info["videos"].get(case_id)
        if not video_path:
            return jsonify({"error": f"No video for case '{case_id}' in model '{model_name}'"}), 400

        client = OpenAI(api_key=api_cfg["api_key"], base_url=api_cfg["base_url"])
        vlm_model = api_cfg["model"]
        question = trigger["question"]
        expected = trigger.get("expected_answer", "yes").lower()

        if timestamps_str:
            timestamps = _parse_timestamps(timestamps_str)
            frames_data = extract_frames_at_timestamps(
                video_path, timestamps, max_resolution=max_resolution)
        else:
            frames_data = extract_frames(video_path, num_frames=num_frames,
                                         max_resolution=max_resolution)

        if eval_mode == "dense_voting":
            return _eval_dense_voting(client, vlm_model, frames_data,
                                     question, expected, frames_per_vote)
        else:
            return _eval_batched(client, vlm_model, frames_data, question, expected,
                                 max_frames_per_request)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


def _parse_timestamps(ts_str: str) -> list:
    """Parse timestamp string. Supports:
      - comma-separated: "0.5, 1.0, 2.5"
      - space-separated: "0.5 1.0 2.5"
      - range with step:  "0.5-2.5:0.5"  -> [0.5, 1.0, 1.5, 2.0, 2.5]
    """
    ts_str = ts_str.strip()
    range_match = re.match(r'^([\d.]+)\s*-\s*([\d.]+)\s*:\s*([\d.]+)$', ts_str)
    if range_match:
        start, end, step = float(range_match.group(1)), float(range_match.group(2)), float(range_match.group(3))
        result = []
        t = start
        while t <= end + 1e-9:
            result.append(round(t, 3))
            t += step
        return result

    parts = re.split(r'[,\s]+', ts_str)
    return [float(p) for p in parts if p]


def _eval_batched(client, model, frames_data, question, expected,
                  max_per_req):
    all_frames = frames_data["frames"]
    duration = frames_data["duration_sec"]
    fps = frames_data["fps"]

    batches = []
    for i in range(0, len(all_frames), max_per_req):
        batches.append(all_frames[i:i + max_per_req])

    batch_results = []
    batch_answers = []
    for idx, batch in enumerate(batches):
        msgs = build_vlm_messages(batch, question, duration, fps)
        vlm_result = query_vlm(client, model, msgs)
        parsed = parse_response(vlm_result)
        batch_results.append({
            "batch_idx": idx,
            "frame_indices": [f["frame_index"] for f in batch],
            "timestamps": [f["timestamp_sec"] for f in batch],
            "raw_response": vlm_result["content"],
            "thinking": parsed["thinking"],
            "answer": parsed["answer"],
        })
        batch_answers.append(parsed["answer"])

    if any(a == "yes" for a in batch_answers):
        final_answer = "yes"
    elif all(a == "no" for a in batch_answers):
        final_answer = "no"
    else:
        final_answer = "unclear"

    matched = (final_answer == expected)
    return jsonify({
        "eval_mode": "batched",
        "batches": batch_results,
        "final_answer": final_answer,
        "expected_answer": expected,
        "matched": matched,
        "video_info": {
            "duration_sec": frames_data["duration_sec"],
            "fps": frames_data["fps"],
            "total_frames": frames_data["total_frames"],
            "sampled_frames": len(frames_data["frames"]),
        },
    })


def _eval_dense_voting(client, model, frames_data, question, expected,
                       frames_per_vote=1):
    all_frames = frames_data["frames"]
    duration = frames_data["duration_sec"]
    fps = frames_data["fps"]

    # Group frames into vote chunks
    chunks = []
    for i in range(0, len(all_frames), frames_per_vote):
        chunks.append(all_frames[i:i + frames_per_vote])

    vote_results = []
    yes_count = 0
    no_count = 0
    unclear_count = 0

    for chunk in chunks:
        if len(chunk) == 1:
            msgs = build_vlm_messages_single(chunk[0], question, duration, fps)
        else:
            msgs = build_vlm_messages(chunk, question, duration, fps)
        vlm_result = query_vlm(client, model, msgs)
        parsed = parse_response(vlm_result)
        vote_results.append({
            "frame_indices": [f["frame_index"] for f in chunk],
            "timestamps": [f["timestamp_sec"] for f in chunk],
            "timestamp_sec": chunk[0]["timestamp_sec"],
            "frame_index": chunk[0]["frame_index"],
            "raw_response": vlm_result["content"],
            "thinking": parsed["thinking"],
            "answer": parsed["answer"],
        })
        if parsed["answer"] == "yes":
            yes_count += 1
        elif parsed["answer"] == "no":
            no_count += 1
        else:
            unclear_count += 1

    valid_votes = yes_count + no_count
    vote_score = (yes_count / valid_votes) if valid_votes > 0 else 0.0
    final_answer = "yes" if vote_score > 0.5 else "no"
    matched = (final_answer == expected)

    return jsonify({
        "eval_mode": "dense_voting",
        "frames_per_vote": frames_per_vote,
        "frame_votes": vote_results,
        "vote_score": round(vote_score, 4),
        "yes_count": yes_count,
        "no_count": no_count,
        "unclear_count": unclear_count,
        "final_answer": final_answer,
        "expected_answer": expected,
        "matched": matched,
        "video_info": {
            "duration_sec": frames_data["duration_sec"],
            "fps": frames_data["fps"],
            "total_frames": frames_data["total_frames"],
            "sampled_frames": len(frames_data["frames"]),
        },
    })


@app.route("/api/debug")
def api_debug():
    return jsonify({
        "project_root": str(PROJECT_ROOT),
        "test_bank_dir": str(TEST_BANK_DIR),
        "video_dirs": [str(d) for d in VIDEO_DIRS],
        "num_cases": len(CACHED_CASES),
        "models": {k: v["count"] for k, v in CACHED_MODELS.items()},
    })


# =============================================================================
# HTML / JS frontend (single-page, inline)
# =============================================================================

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Eval Prompt Tuner</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       background: #0f0f0f; color: #e0e0e0; height: 100vh; overflow: hidden; }

.layout { display: flex; height: 100vh; }

/* ---- Sidebar ---- */
.sidebar { width: 320px; min-width: 280px; background: #1a1a1a; border-right: 1px solid #333;
           display: flex; flex-direction: column; overflow: hidden; }
.sidebar-header { padding: 12px 16px; border-bottom: 1px solid #333; }
.sidebar-header h2 { font-size: 16px; color: #fff; margin-bottom: 8px; }
.sidebar-controls { padding: 8px 16px; border-bottom: 1px solid #333; }
.sidebar-controls label { font-size: 11px; color: #888; text-transform: uppercase; display: block; margin-bottom: 4px; }
.sidebar-controls select, .sidebar-controls input {
    width: 100%; padding: 6px 8px; background: #2a2a2a; border: 1px solid #444;
    color: #e0e0e0; border-radius: 4px; font-size: 13px; margin-bottom: 8px; }
.case-list { flex: 1; overflow-y: auto; }
.case-item { padding: 8px 16px; cursor: pointer; border-bottom: 1px solid #222; transition: background .15s; }
.case-item:hover { background: #252525; }
.case-item.active { background: #1e3a5f; border-left: 3px solid #4a9eff; }
.case-item .case-id { font-size: 13px; font-weight: 600; color: #ccc; }
.case-item .case-meta { font-size: 11px; color: #777; margin-top: 2px; }
.case-item .badge { display: inline-block; padding: 1px 6px; border-radius: 8px;
                    font-size: 10px; margin-right: 4px; }
.badge-optics { background: #3d2b5a; color: #c8a2f8; }
.badge-mechanics { background: #2b3d2b; color: #8cd98c; }
.badge-fpv { background: #3d3d2b; color: #d9d98c; }
.badge-tpv { background: #2b3d3d; color: #8cd9d9; }
.no-video { opacity: 0.4; }

/* ---- Main ---- */
.main { flex: 1; display: flex; flex-direction: column; overflow: hidden; min-width: 0; }
#mainContent { flex: 1; display: flex; flex-direction: column; overflow: hidden; min-height: 0; }
.main-header { padding: 12px 20px; border-bottom: 1px solid #333; background: #1a1a1a;
               display: flex; align-items: center; gap: 16px; flex-wrap: wrap; flex-shrink: 0; }
.main-header h3 { font-size: 15px; color: #fff; }
.main-header .desc { font-size: 12px; color: #888; }
.main-content { flex: 1; overflow-y: auto; padding: 16px 20px; min-height: 0; }

/* ---- Media row ---- */
.media-row { display: flex; gap: 16px; margin-bottom: 20px; }
.media-row video, .media-row img { max-height: 280px; border-radius: 6px; background: #222; }
.media-row video { flex: 2; max-width: 60%; object-fit: contain; }
.media-row img { flex: 1; max-width: 35%; object-fit: contain; }

/* ---- API config ---- */
.api-config { display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
              padding: 10px 12px; background: #1e1e1e; border-radius: 6px; margin-bottom: 16px; }
.api-config label { font-size: 11px; color: #888; margin-right: 2px; }
.api-config input, .api-config select {
    padding: 4px 8px; background: #2a2a2a; border: 1px solid #444;
    color: #e0e0e0; border-radius: 4px; font-size: 12px; }
.api-config input.url-input { width: 280px; }
.api-config input.key-input { width: 160px; }
.api-config input.model-input { width: 140px; }

/* ---- Trigger card ---- */
.trigger-card { background: #1e1e1e; border: 1px solid #333; border-radius: 8px;
                padding: 16px; margin-bottom: 16px; }
.trigger-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
.trigger-header .trigger-id { font-size: 14px; font-weight: 600; color: #fff; }
.trigger-header .trigger-role { font-size: 11px; padding: 2px 8px; border-radius: 10px; }
.role-validity { background: #3d2b2b; color: #f8a2a2; }
.role-score { background: #2b2b3d; color: #a2a2f8; }

.trigger-field { margin-bottom: 10px; }
.trigger-field label { display: block; font-size: 11px; color: #888; text-transform: uppercase;
                       margin-bottom: 4px; }
.trigger-field textarea { width: 100%; padding: 8px; background: #2a2a2a; border: 1px solid #444;
                          color: #e0e0e0; border-radius: 4px; font-size: 13px; resize: vertical;
                          min-height: 60px; font-family: inherit; }
.trigger-field input, .trigger-field select {
    padding: 6px 8px; background: #2a2a2a; border: 1px solid #444;
    color: #e0e0e0; border-radius: 4px; font-size: 13px; }

.sampling-row { display: flex; gap: 12px; flex-wrap: wrap; }
.sampling-row .trigger-field { flex: 1; min-width: 100px; }

.btn { padding: 8px 20px; border: none; border-radius: 6px; font-size: 13px;
       font-weight: 600; cursor: pointer; transition: all .15s; }
.btn-primary { background: #4a9eff; color: #fff; }
.btn-primary:hover { background: #3a8eef; }
.btn-primary:disabled { background: #333; color: #666; cursor: not-allowed; }
.btn-run-all { background: #5a7; color: #fff; margin-left: 8px; }
.btn-run-all:hover { background: #4a6; }

/* ---- Result display ---- */
.result-box { margin-top: 12px; padding: 12px; background: #151515; border-radius: 6px;
              border: 1px solid #333; }
.result-header { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }
.result-answer { font-size: 16px; font-weight: 700; }
.answer-yes { color: #4caf50; }
.answer-no { color: #f44336; }
.answer-unclear { color: #ff9800; }
.answer-matched { color: #4caf50; }
.answer-unmatched { color: #f44336; }
.result-meta { font-size: 12px; color: #888; }
.thinking-box { margin-top: 8px; padding: 10px; background: #1a1a1a; border-radius: 4px;
                border-left: 3px solid #4a9eff; max-height: 300px; overflow-y: auto; }
.thinking-label { font-size: 11px; color: #4a9eff; text-transform: uppercase; margin-bottom: 6px; }
.thinking-text { font-size: 13px; color: #bbb; white-space: pre-wrap; line-height: 1.5; }

/* Dense voting results */
.vote-bar { height: 24px; display: flex; border-radius: 4px; overflow: hidden; margin: 8px 0; }
.vote-yes { background: #4caf50; }
.vote-no { background: #f44336; }
.vote-unclear { background: #ff9800; }
.vote-details { max-height: 400px; overflow-y: auto; }
.vote-frame { padding: 6px 8px; border-bottom: 1px solid #222; font-size: 12px;
              display: flex; gap: 8px; align-items: flex-start; cursor: pointer; }
.vote-frame:hover { background: #222; }
.vote-frame .vf-ts { color: #888; min-width: 60px; flex-shrink: 0; }
.vote-frame .vf-ans { font-weight: 600; min-width: 50px; }
.vote-frame .vf-think { color: #777; flex: 1; white-space: nowrap; overflow: hidden;
                        text-overflow: ellipsis; }
.vote-frame.expanded .vf-think { white-space: pre-wrap; }

.spinner { display: inline-block; width: 16px; height: 16px;
           border: 2px solid #444; border-top-color: #4a9eff;
           border-radius: 50%; animation: spin .6s linear infinite; margin-right: 8px; }
@keyframes spin { to { transform: rotate(360deg); } }

.empty-state { text-align: center; padding: 80px 20px; color: #555; }
.empty-state h3 { font-size: 18px; margin-bottom: 8px; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #444; border-radius: 3px; }
</style>
</head>
<body>
<div class="layout">
  <!-- Sidebar -->
  <div class="sidebar">
    <div class="sidebar-header"><h2>Eval Prompt Tuner</h2></div>
    <div class="sidebar-controls">
      <label>Model</label>
      <select id="modelSelect"></select>
      <label>Filter</label>
      <input id="filterInput" placeholder="Search case_id, domain, category..." />
      <label>Domain</label>
      <select id="domainFilter">
        <option value="">All</option>
        <option value="optics">optics</option>
        <option value="mechanics">mechanics</option>
      </select>
    </div>
    <div class="case-list" id="caseList"></div>
  </div>

  <!-- Main -->
  <div class="main">
    <div id="mainContent">
      <div class="empty-state">
        <h3>Select a case from the left panel</h3>
        <p>Choose a model and click on a test case to start evaluating</p>
      </div>
    </div>
  </div>
</div>

<script>
const BASE = location.pathname.replace(/\/$/, '');
let DATA = "__PLACEHOLDER__";
let currentCaseId = null;
let currentModel = null;

async function init() {
    if (typeof DATA === 'string') {
        try {
            const resp = await fetch(BASE + '/api/debug');
            DATA = await resp.json();
            console.error('Inline data not available, using fallback');
        } catch(e) { return; }
    }

    // Populate model select
    const modelSel = document.getElementById('modelSelect');
    modelSel.innerHTML = '';
    for (const [name, info] of Object.entries(DATA.models)) {
        const opt = document.createElement('option');
        opt.value = name;
        opt.textContent = `${name} (${info.count} videos)`;
        modelSel.appendChild(opt);
    }
    currentModel = modelSel.value;
    modelSel.addEventListener('change', () => { currentModel = modelSel.value; renderCaseList(); renderMain(); });

    document.getElementById('filterInput').addEventListener('input', renderCaseList);
    document.getElementById('domainFilter').addEventListener('change', renderCaseList);

    renderCaseList();
}

function renderCaseList() {
    const filter = document.getElementById('filterInput').value.toLowerCase();
    const domainFilter = document.getElementById('domainFilter').value;
    const list = document.getElementById('caseList');
    list.innerHTML = '';

    for (const c of DATA.cases) {
        if (filter && !c.case_id.toLowerCase().includes(filter)
            && !c.domain.toLowerCase().includes(filter)
            && !c.category.toLowerCase().includes(filter)
            && !c.description.toLowerCase().includes(filter)) continue;
        if (domainFilter && c.domain !== domainFilter) continue;

        const hasVideo = currentModel && c.models[currentModel];
        const div = document.createElement('div');
        div.className = 'case-item' + (c.case_id === currentCaseId ? ' active' : '') + (!hasVideo ? ' no-video' : '');
        const perspective = c.perspective === 'first_person' ? 'FPV' : 'TPV';
        div.innerHTML = `
            <div class="case-id">${c.case_id}</div>
            <div class="case-meta">
                <span class="badge badge-${c.domain}">${c.domain}</span>
                <span class="badge badge-${perspective.toLowerCase()}">${perspective}</span>
                <span class="badge" style="background:#2a2a2a;color:#888">${c.category}</span>
                ${!hasVideo ? '<span style="color:#f44;font-size:10px">no video</span>' : ''}
            </div>`;
        div.onclick = () => { currentCaseId = c.case_id; renderCaseList(); renderMain(); };
        list.appendChild(div);
    }
}

function getCase(caseId) { return DATA.cases.find(c => c.case_id === caseId); }

function getCaseRelPath(caseId) {
    // physics-1st_data-Urban-0005 -> 1st_data/Urban/0005
    const parts = caseId.split('-');
    if (parts.length >= 4) return parts.slice(1).join('/');
    return caseId;
}

function renderMain() {
    const container = document.getElementById('mainContent');
    if (!currentCaseId || !currentModel) {
        container.innerHTML = '<div class="empty-state"><h3>Select a case</h3></div>';
        return;
    }

    const c = getCase(currentCaseId);
    if (!c) return;

    const hasVideo = c.models[currentModel];
    const relPath = getCaseRelPath(currentCaseId);
    const videoUrl = hasVideo ? `${BASE}/video/${currentModel}/${currentCaseId}` : '';
    const firstFrameUrl = `${BASE}/first_frame/${relPath}`;

    let html = `
    <div class="main-header">
        <h3>${c.case_id}</h3>
        <span class="desc">${c.description}</span>
    </div>
    <div class="main-content">
        <div class="media-row">
            ${hasVideo ? `<video src="${videoUrl}" controls loop muted></video>` : '<div style="flex:2;display:flex;align-items:center;justify-content:center;background:#222;border-radius:6px;color:#666;">No video available</div>'}
            <img src="${firstFrameUrl}" alt="First frame" onerror="this.style.display='none'" />
        </div>

        <div class="api-config">
            <label>URL</label><input class="url-input" id="apiUrl" value="${DATA.default_api.base_url}" />
            <label>Key</label><input class="key-input" id="apiKey" value="${DATA.default_api.api_key}" />
            <label>Model</label><input class="model-input" id="apiModel" value="${DATA.default_api.model}" />
            <label>Resolution</label><input style="width:60px" id="maxRes" type="number" value="384" />
        </div>`;

    for (let i = 0; i < c.triggers.length; i++) {
        const t = c.triggers[i];
        const sa = t.sampling_args || {};
        html += renderTriggerCard(t, i, c.domain, sa);
    }

    html += `</div>`;
    container.innerHTML = html;
}

function renderTriggerCard(t, idx, domain, sa) {
    const isOptics = domain === 'optics';
    const defaultMode = (isOptics && t.role === 'score') ? 'dense_voting' : 'batched';
    const numFrames = sa.num_frames || 8;
    const fps = sa.fps || '';
    const maxPerReq = sa.max_frames_per_request || numFrames || 8;
    const agg = sa.answer_aggregation || 'all_yes';

    return `
    <div class="trigger-card" id="trigger-${idx}">
        <div class="trigger-header">
            <span class="trigger-id">${t.id}</span>
            <span class="trigger-role role-${t.role}">${t.role}</span>
        </div>
        <div class="trigger-field">
            <label>Question</label>
            <textarea id="q-${idx}">${t.question}</textarea>
        </div>
        <div class="trigger-field">
            <label>Expected Answer</label>
            <select id="exp-${idx}">
                <option value="yes" ${t.expected_answer==='yes'?'selected':''}>yes</option>
                <option value="no" ${t.expected_answer==='no'?'selected':''}>no</option>
            </select>
        </div>
        <div class="sampling-row">
            <div class="trigger-field">
                <label>Eval Mode</label>
                <select id="mode-${idx}" onchange="onModeChange(${idx})">
                    <option value="batched" ${defaultMode==='batched'?'selected':''}>batched</option>
                    <option value="dense_voting" ${defaultMode==='dense_voting'?'selected':''}>dense_voting</option>
                </select>
            </div>
            <div class="trigger-field">
                <label>num_frames</label>
                <input id="nf-${idx}" type="number" value="${numFrames}" style="width:70px" />
            </div>
            <div class="trigger-field">
                <label>fps (override)</label>
                <input id="fps-${idx}" type="number" value="${fps}" style="width:70px" placeholder="auto" />
            </div>
            <div class="trigger-field">
                <label>max_per_request</label>
                <input id="mpr-${idx}" type="number" value="${maxPerReq}" style="width:70px" />
            </div>
            <div class="trigger-field">
                <label>frames_per_vote</label>
                <input id="fpv-${idx}" type="number" value="1" style="width:70px" title="dense voting: how many frames per VLM call" />
            </div>
        </div>
        <div class="trigger-field" style="margin-top:6px">
            <label>Timestamps (optional — overrides num_frames)</label>
            <input id="ts-${idx}" type="text" style="width:100%" placeholder="e.g. 0.5, 1.0, 2.5  or  0.5-3.0:0.5" />
        </div>
        <div style="margin-top:10px">
            <button class="btn btn-primary" id="runBtn-${idx}" onclick="runEval(${idx})">Run Eval</button>
        </div>
        <div id="result-${idx}"></div>
    </div>`;
}

function onModeChange(idx) {
    const mode = document.getElementById('mode-' + idx).value;
    if (mode === 'dense_voting') {
        document.getElementById('mpr-' + idx).value = 1;
    }
}

async function runEval(idx) {
    const btn = document.getElementById('runBtn-' + idx);
    const resultDiv = document.getElementById('result-' + idx);
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span>Running...';
    resultDiv.innerHTML = '<div class="result-box"><span class="spinner"></span> Querying VLM...</div>';

    const question = document.getElementById('q-' + idx).value;
    const expected = document.getElementById('exp-' + idx).value;
    const mode = document.getElementById('mode-' + idx).value;
    let numFrames = parseInt(document.getElementById('nf-' + idx).value) || 8;
    const maxPerReq = parseInt(document.getElementById('mpr-' + idx).value) || numFrames;
    const maxRes = parseInt(document.getElementById('maxRes').value) || 384;
    const timestamps = (document.getElementById('ts-' + idx) || {}).value || '';
    const framesPerVote = parseInt((document.getElementById('fpv-' + idx) || {}).value) || 1;

    const payload = {
        case_id: currentCaseId,
        model_name: currentModel,
        trigger: { question, expected_answer: expected },
        api_config: {
            base_url: document.getElementById('apiUrl').value,
            api_key: document.getElementById('apiKey').value,
            model: document.getElementById('apiModel').value,
        },
        sampling: {
            num_frames: numFrames,
            max_frames_per_request: maxPerReq,
            eval_mode: mode,
            max_resolution: maxRes,
            timestamps: timestamps,
            frames_per_vote: framesPerVote,
        },
    };

    try {
        const resp = await fetch(BASE + '/api/eval_trigger', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(payload),
        });
        if (!resp.ok) {
            let errMsg = `HTTP ${resp.status}`;
            try { const j = await resp.json(); errMsg = j.error || errMsg; } catch(_) {}
            resultDiv.innerHTML = `<div class="result-box" style="border-color:#f44"><span style="color:#f44">${escapeHtml(errMsg)}</span></div>`;
        } else {
            const result = await resp.json();
            if (result.error) {
                resultDiv.innerHTML = `<div class="result-box" style="border-color:#f44"><span style="color:#f44">${escapeHtml(result.error)}</span></div>`;
            } else {
                resultDiv.innerHTML = renderResult(result);
            }
        }
    } catch(e) {
        resultDiv.innerHTML = `<div class="result-box" style="border-color:#f44"><span style="color:#f44">Request failed: ${escapeHtml(e.message)}</span></div>`;
    }

    btn.disabled = false;
    btn.textContent = 'Run Eval';
}

function renderResult(r) {
    if (r.eval_mode === 'dense_voting') return renderDenseResult(r);
    return renderBatchedResult(r);
}

function renderBatchedResult(r) {
    const matchClass = r.matched ? 'answer-matched' : 'answer-unmatched';
    const matchIcon = r.matched ? '✓' : '✗';
    const ansClass = 'answer-' + r.final_answer;

    let html = `<div class="result-box">
        <div class="result-header">
            <span class="result-answer ${ansClass}">${r.final_answer.toUpperCase()}</span>
            <span class="${matchClass}" style="font-size:18px">${matchIcon}</span>
            <span class="result-meta">expected: ${r.expected_answer} | ${r.batches.length} batch(es) | ${r.video_info.sampled_frames} frames</span>
        </div>`;

    for (const b of r.batches) {
        const bAnsClass = 'answer-' + b.answer;
        html += `<div style="margin-top:8px;padding-top:8px;border-top:1px solid #333">
            <div style="font-size:12px;color:#888">Batch ${b.batch_idx + 1} — frames: [${b.frame_indices.join(', ')}] — timestamps: [${b.timestamps.map(t=>t.toFixed(2)+'s').join(', ')}]</div>
            <div style="margin-top:4px"><span class="result-answer ${bAnsClass}" style="font-size:14px">${b.answer}</span></div>`;

        html += `<div class="thinking-box">
            <div class="thinking-label">Thinking</div>
            <div class="thinking-text">${escapeHtml(b.thinking || '(no reasoning returned)')}</div>
        </div>`;
        html += `<div class="thinking-box" style="border-left-color:#666;margin-top:6px">
            <div class="thinking-label" style="color:#666">Raw Response</div>
            <div class="thinking-text">${escapeHtml(b.raw_response || '')}</div>
        </div>`;
        html += `</div>`;
    }

    html += `</div>`;
    return html;
}

function renderDenseResult(r) {
    const matchClass = r.matched ? 'answer-matched' : 'answer-unmatched';
    const matchIcon = r.matched ? '✓' : '✗';

    const total = r.yes_count + r.no_count + r.unclear_count;
    const yesPct = total > 0 ? (r.yes_count / total * 100) : 0;
    const noPct = total > 0 ? (r.no_count / total * 100) : 0;
    const unclearPct = total > 0 ? (r.unclear_count / total * 100) : 0;

    const fpv = r.frames_per_vote || 1;
    let html = `<div class="result-box">
        <div class="result-header">
            <span class="result-answer" style="font-size:20px;color:#4a9eff">${r.vote_score.toFixed(3)}</span>
            <span class="${matchClass}" style="font-size:18px">${matchIcon}</span>
            <span class="result-meta">
                final: ${r.final_answer} | expected: ${r.expected_answer} |
                yes=${r.yes_count} no=${r.no_count} unclear=${r.unclear_count}
                ${fpv > 1 ? ` | ${fpv} frames/vote` : ''}
            </span>
        </div>
        <div class="vote-bar">
            <div class="vote-yes" style="width:${yesPct}%" title="yes: ${r.yes_count}"></div>
            <div class="vote-no" style="width:${noPct}%" title="no: ${r.no_count}"></div>
            <div class="vote-unclear" style="width:${unclearPct}%" title="unclear: ${r.unclear_count}"></div>
        </div>
        <div class="vote-details">`;

    for (const fv of r.frame_votes) {
        const ansClass = 'answer-' + fv.answer;
        const tsLabel = fv.timestamps
            ? fv.timestamps.map(t => t.toFixed(2) + 's').join(', ')
            : fv.timestamp_sec.toFixed(2) + 's';
        const thinkText = fv.thinking || '(no reasoning)';
        const rawText = fv.raw_response || '';
        html += `<div class="vote-frame" onclick="this.classList.toggle('expanded')">
            <span class="vf-ts">${tsLabel}</span>
            <span class="vf-ans ${ansClass}">${fv.answer}</span>
            <span class="vf-think">${escapeHtml(thinkText)}\n\n<span style="color:#666">[Raw] ${escapeHtml(rawText)}</span></span>
        </div>`;
    }

    html += `</div></div>`;
    return html;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

init();
</script>
</body>
</html>"""


# =============================================================================
# Main
# =============================================================================

def main():
    global PROJECT_ROOT, TEST_BANK_DIR, VIDEO_DIRS, CACHED_CASES, CACHED_MODELS

    parser = argparse.ArgumentParser(description="Eval Prompt Tuner")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--test-bank", type=str, default="physics-v5")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    if args.project_root:
        PROJECT_ROOT = Path(args.project_root)
    else:
        script_path = Path(__file__).resolve()
        PROJECT_ROOT = script_path.parent.parent.parent

    TEST_BANK_DIR = PROJECT_ROOT / "test_suite" / args.test_bank
    VIDEO_DIRS = [PROJECT_ROOT / "shikewei_data", PROJECT_ROOT / "outputs"]

    if not TEST_BANK_DIR.exists():
        print(f"[ERROR] Test bank not found: {TEST_BANK_DIR}")
        sys.exit(1)

    print(f"[INFO] Project root: {PROJECT_ROOT}")
    print(f"[INFO] Test bank:    {TEST_BANK_DIR}")
    print(f"[INFO] Video dirs:   {[str(d) for d in VIDEO_DIRS]}")

    print("[INFO] Loading cases...")
    CACHED_CASES = discover_all_cases(TEST_BANK_DIR)
    print(f"[INFO] Found {len(CACHED_CASES)} cases")

    print("[INFO] Discovering model outputs...")
    CACHED_MODELS = discover_models(VIDEO_DIRS, CACHED_CASES)
    for name, info in CACHED_MODELS.items():
        print(f"  {name}: {info['count']} videos")

    print(f"\n[INFO] Starting server on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
