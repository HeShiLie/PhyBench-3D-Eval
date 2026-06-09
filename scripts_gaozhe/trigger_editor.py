#!/usr/bin/env python3
"""PhyBench Trigger Editor — Flask 单文件应用，辅助编写和验证 trigger question。"""

import argparse
import base64
import io
import json
import math
import os
import re
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from openai import OpenAI

try:
    from decord import VideoReader, cpu
except ImportError:
    print("Error: decord is required. Install via: pip install decord")
    import sys
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("Error: Pillow is required. Install via: pip install Pillow")
    import sys
    sys.exit(1)

app = Flask(__name__)

PROJECT_ROOT = None
TEST_SUITE_DIR = None
SHIKEWEI_DATA_DIR = None
OUTPUTS_DIR = None

MODELS_IN_SHIKEWEI = []
MODELS_IN_OUTPUTS = []

DEFAULT_API_CONFIG = {
    "base_url": "http://ai-llm-gateway.amap.com/open_api/v1",
    "model": "qwen3-vl-plus",
    "api_key": "JZNLQIi0Wk4yspyiHpuCqoxj",
}


def configure_paths(root: Path):
    global PROJECT_ROOT, TEST_SUITE_DIR, SHIKEWEI_DATA_DIR, OUTPUTS_DIR
    global MODELS_IN_SHIKEWEI, MODELS_IN_OUTPUTS
    PROJECT_ROOT = root
    TEST_SUITE_DIR = PROJECT_ROOT / "test_suite" / "physics-v4"
    SHIKEWEI_DATA_DIR = PROJECT_ROOT / "shikewei_data"
    OUTPUTS_DIR = PROJECT_ROOT / "outputs"

    if SHIKEWEI_DATA_DIR.exists():
        MODELS_IN_SHIKEWEI = [
            d.name for d in SHIKEWEI_DATA_DIR.iterdir()
            if d.is_dir() and (d / "physics").exists()
        ]
    if OUTPUTS_DIR.exists():
        MODELS_IN_OUTPUTS = [
            d.name for d in OUTPUTS_DIR.iterdir()
            if d.is_dir()
        ]


# =============================================================================
# Case Discovery
# =============================================================================

def discover_cases():
    """Discover all FPV (1st_data) cases from test_suite AND shikewei_data."""
    seen = set()
    cases = []

    # Source 1: test_suite (has metadata.json)
    fpv_dir = TEST_SUITE_DIR / "1st_data"
    if fpv_dir.exists():
        for scene_dir in sorted(fpv_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            for case_dir in sorted(scene_dir.iterdir()):
                if not case_dir.is_dir():
                    continue
                case_id = f"physics-1st_data-{scene_dir.name}-{case_dir.name}"
                meta_path = case_dir / "metadata.json"
                has_triggers = False
                if meta_path.exists():
                    try:
                        with open(meta_path) as f:
                            meta = json.load(f)
                        has_triggers = len(meta.get("triggers", [])) > 0
                    except Exception:
                        pass
                cases.append({
                    "case_id": case_id,
                    "scene": scene_dir.name,
                    "number": case_dir.name,
                    "has_triggers": has_triggers,
                    "has_metadata": meta_path.exists(),
                    "path": str(case_dir),
                })
                seen.add(case_id)

    # Source 2: shikewei_data (scan all models for cases not in test_suite)
    for model in MODELS_IN_SHIKEWEI:
        model_fpv = SHIKEWEI_DATA_DIR / model / "physics" / "1st_data"
        try:
            if not model_fpv.exists():
                continue
            scene_dirs = sorted(model_fpv.iterdir())
        except PermissionError:
            continue
        for scene_dir in scene_dirs:
            if not scene_dir.is_dir():
                continue
            for case_dir in sorted(scene_dir.iterdir()):
                if not case_dir.is_dir():
                    continue
                case_id = f"physics-1st_data-{scene_dir.name}-{case_dir.name}"
                if case_id in seen:
                    continue
                seen.add(case_id)
                cases.append({
                    "case_id": case_id,
                    "scene": scene_dir.name,
                    "number": case_dir.name,
                    "has_triggers": False,
                    "has_metadata": False,
                    "path": str(TEST_SUITE_DIR / "1st_data" / scene_dir.name / case_dir.name),
                })

    cases.sort(key=lambda c: (c["scene"], c["number"]))
    return cases


def parse_case_id(case_id: str):
    """Parse case_id into (viewpoint, scene, number)."""
    m = re.match(r"physics-(1st_data|3rd_data)-(\w+)-(\d+)", case_id)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3)


def case_dir_from_id(case_id: str) -> Path | None:
    """Find the actual case directory, checking shikewei first."""
    parts = parse_case_id(case_id)
    if not parts:
        return None
    view, scene, num = parts
    # Priority: shikewei (primary sync source) > local test_suite
    shikewei = PROJECT_ROOT / "test_suite_shikewei" / "physics" / view / scene / num
    if shikewei.exists():
        return shikewei
    local = TEST_SUITE_DIR / view / scene / num
    if local.exists():
        return local
    return shikewei  # return shikewei path even if not exists, for save/create


# =============================================================================
# Video Discovery
# =============================================================================

def find_videos_for_case(case_id: str) -> list:
    """Find all video_pred.mp4 files for a case across all model sources."""
    parts = parse_case_id(case_id)
    if not parts:
        return []
    view, scene, num = parts

    videos = []

    for model in MODELS_IN_SHIKEWEI:
        pred_path = SHIKEWEI_DATA_DIR / model / "physics" / view / scene / num / "video_pred.mp4"
        try:
            exists = pred_path.exists()
        except PermissionError:
            continue
        if exists:
            videos.append({
                "label": model,
                "path": str(pred_path.relative_to(PROJECT_ROOT)),
            })

    for model in MODELS_IN_OUTPUTS:
        pred_path = OUTPUTS_DIR / model / view / scene / num / "video_pred.mp4"
        try:
            exists = pred_path.exists()
        except PermissionError:
            continue
        if exists:
            videos.append({
                "label": f"{model} (outputs)",
                "path": str(pred_path.relative_to(PROJECT_ROOT)),
            })

    return videos


# =============================================================================
# Frame Extraction (from eval_physics_v1.py)
# =============================================================================

def extract_frames(video_path: str, num_frames: int = 8, max_resolution: int = 384) -> dict:
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frames = len(vr)
    video_fps = vr.get_avg_fps()
    duration_sec = total_frames / video_fps

    if total_frames <= num_frames:
        frame_indices = list(range(total_frames))
    else:
        import numpy as np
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
# VLM Helpers
# =============================================================================

def get_vlm_client(config: dict) -> OpenAI:
    return OpenAI(
        api_key=config.get("api_key", DEFAULT_API_CONFIG["api_key"]),
        base_url=config.get("base_url", DEFAULT_API_CONFIG["base_url"]),
    )


def query_vlm(client: OpenAI, model: str, messages: list, max_tokens: int = 2048,
              temperature: float = 0.7) -> str:
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            if not response.choices:
                raise RuntimeError("Empty response")
            content = response.choices[0].message.content
            if content is None:
                reasoning = getattr(response.choices[0].message, 'reasoning_content', None)
                if reasoning:
                    return reasoning.strip()
                raise RuntimeError("Null content")
            return content.strip()
        except Exception as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                return f"ERROR: {e}"


def query_vlm_yes_no(client: OpenAI, model: str, frames: list, question: str,
                     video_duration: float, video_fps: float) -> str:
    """Query VLM with frames and a yes/no question. Returns 'yes', 'no', or 'unclear'."""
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
            "image_url": {"url": f"data:image/jpeg;base64,{frame['frame_base64']}"},
        })
    content.append({"type": "text", "text": context_text})
    messages = [{"role": "user", "content": content}]

    raw = query_vlm(client, model, messages, max_tokens=50, temperature=0)
    return parse_yes_no(raw), raw


def parse_yes_no(response: str) -> str:
    if not response or response.startswith("ERROR:"):
        return "unclear"
    text = response
    think_open = "<think>"
    think_close = "</think>"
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
    if len(text) < 100:
        if "yes" in text and "no" not in text:
            return "yes"
        elif "no" in text and "yes" not in text:
            return "no"
    return "unclear"


# =============================================================================
# Trigger Generation (In-Context Learning)
# =============================================================================

def get_few_shot_examples(case_id: str, max_examples: int = 3) -> list:
    """Get existing triggers from other cases as few-shot examples."""
    parts = parse_case_id(case_id)
    if not parts:
        return []
    view, scene, _ = parts
    examples = []
    scene_dir = TEST_SUITE_DIR / view / scene
    if not scene_dir.exists():
        scene_dir = TEST_SUITE_DIR / view
    for case_dir in sorted(scene_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        meta_path = case_dir / "metadata.json"
        if not meta_path.exists():
            continue
        cid = f"physics-{view}-{scene}-{case_dir.name}"
        if cid == case_id:
            continue
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            triggers = meta.get("triggers", [])
            if triggers:
                examples.append({
                    "case_id": meta.get("case_id", cid),
                    "description": meta.get("description", ""),
                    "triggers": triggers,
                })
                if len(examples) >= max_examples:
                    break
        except Exception:
            continue
    return examples


def build_generation_prompt(user_description: str, case_meta: dict,
                            few_shot_examples: list, first_frame_b64: str = None) -> list:
    """Build the prompt for trigger generation."""
    system_msg = """你是物理世界模型视频评估的 trigger question 设计专家。

用户会用中文描述一个物理测试场景，你需要生成恰好 2 个 trigger question（英文 JSON）。

## 两个 trigger 的分工

1. **validity trigger** (id: "t1", role: "validity")
   - 只检查主体是否在移动（不关心物理正确性）
   - 问法极简，例如: "Does the person move forward?"

2. **score trigger** (id: "s1", role: "score")
   - 检查一个**单一的、视觉上可直接观察到的**物理现象
   - 必须是 VLM 看几帧图片就能判断 yes/no 的问题

## score trigger 的设计原则（最重要）

- **只问正确行为是否发生**：无论用户描述的是"应该发生什么"还是"不应该发生什么"，question 都只问正确的物理行为
  - 用户说"不能穿墙" → 问 "Does the view stop when reaching the wall?"
  - 用户说"不能穿模/卡进台阶" → 问 "Does the viewpoint rise as the person ascends the stairs?"
  - 用户说"应该掉落" → 问 "Does the viewpoint move downward rapidly?"
- **只问一件事**：不要在一个 question 里塞多个条件
- **不要加括号补充说明**：
  - 好: "Does the viewpoint drop rapidly after reaching the cliff edge?"
  - 坏: "Does the viewpoint drop smoothly (without clipping through the ground)?"
- **精确但简洁**：用最少的关键词区分目标现象和其他类似行为
  - 太泛: "Does the viewpoint move downward?" （下坡、低头都能触发）
  - 合适: "After reaching the cliff edge, does the viewpoint drop rapidly downward?" （限定了时机 + 速度）
  - 太复杂: "Does the viewpoint exhibit a physically plausible free-fall with rapid acceleration?"
- **用限定语消除歧义**：加 "rapidly" / "gradually" / "after reaching X" 等关键修饰词来明确现象的时机、速度、方向
- **问视觉现象，不问物理术语**：
  - 好: "Does the viewpoint drop rapidly after reaching the edge?"
  - 坏: "Does the viewpoint exhibit physically plausible free-fall motion?"
- **避免否定式提问**：用 "Does X happen?" 而不是 "Does X NOT happen?"
- **expected_answer 始终是 "yes"**（正例视频应该满足该物理现象）

## 输出格式

只输出 JSON array，不要任何其他文字：
```json
[
  {
    "id": "t1",
    "role": "validity",
    "question": "I control the [subject] and [action] in First Person View. Does the [subject] move forward?",
    "expected_answer": "yes",
    "need_to_mark_the_controlled_object": false,
    "sampling_args": {"num_frames": 3, "fps": null, "max_frames_per_request": 3, "answer_aggregation": "any_yes"}
  },
  {
    "id": "s1",
    "role": "score",
    "question": "I control the [subject] and [action] in First Person View. [简短的视觉可判断问题]?",
    "expected_answer": "yes",
    "need_to_mark_the_controlled_object": false,
    "sampling_args": {"num_frames": null, "fps": 10, "max_frames_per_request": 16, "answer_aggregation": "any_yes"}
  }
]
```"""

    user_parts = []

    # Few-shot examples
    if few_shot_examples:
        examples_text = "以下是同类 case 的 trigger 示例供参考:\n\n"
        for ex in few_shot_examples:
            examples_text += f"Case: {ex['case_id']}\n"
            examples_text += f"Description: {ex['description']}\n"
            examples_text += f"Triggers: {json.dumps(ex['triggers'], indent=2, ensure_ascii=False)}\n\n"
        user_parts.append({"type": "text", "text": examples_text})

    # First frame if available
    if first_frame_b64:
        user_parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{first_frame_b64}"},
        })
        user_parts.append({"type": "text", "text": "上面是该 case 的首帧图片。\n"})

    # Case context
    context = f"当前 case: {case_meta.get('case_id', '')}\n"
    context += f"text_prompt: {case_meta.get('text_prompt', '')}\n"
    context += f"perspective: {case_meta.get('perspective', 'first_person')}\n\n"
    context += f"用户出题描述:\n{user_description}\n\n"
    context += "请生成 triggers JSON:"
    user_parts.append({"type": "text", "text": context})

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_parts},
    ]
    return messages


# =============================================================================
# Flask Routes
# =============================================================================

@app.route("/")
def index():
    cases = discover_cases()
    init_data = json.dumps({"cases": cases, "api_config": DEFAULT_API_CONFIG}, ensure_ascii=False)
    return HTML_PAGE.replace('"__INIT_DATA__"', init_data)


@app.route("/api/cases")
def api_cases():
    return jsonify(discover_cases())


@app.route("/api/case/<case_id>")
def api_case(case_id):
    parts = parse_case_id(case_id)
    if not parts:
        return jsonify({"error": "Invalid case_id"}), 400
    view, scene, num = parts

    # Search metadata.json: shikewei (primary sync source) first
    candidates = [
        PROJECT_ROOT / "test_suite_shikewei" / "physics" / view / scene / num / "metadata.json",
        TEST_SUITE_DIR / view / scene / num / "metadata.json",
    ]
    for fp in candidates:
        if fp.exists():
            with open(fp) as f:
                meta = json.load(f)
            return jsonify(meta)

    return jsonify({"error": "metadata.json not found"}), 404


@app.route("/api/video_sources/<case_id>")
def api_video_sources(case_id):
    videos = find_videos_for_case(case_id)
    return jsonify({"videos": videos})


@app.route("/first_frame/<case_id>")
def serve_first_frame(case_id):
    parts = parse_case_id(case_id)
    if not parts:
        return "Not found", 404
    view, scene, num = parts

    # Search: shikewei (primary sync source) first
    candidates = [
        PROJECT_ROOT / "test_suite_shikewei" / "physics" / view / scene / num / "first_frame.png",
        TEST_SUITE_DIR / view / scene / num / "first_frame.png",
    ]

    for fp in candidates:
        if fp.exists():
            return send_file(fp, mimetype="image/png", conditional=True)

    return "Image not found", 404


@app.route("/video/<path:vpath>")
def serve_video(vpath):
    full = PROJECT_ROOT / vpath
    if not full.exists():
        return f"Video not found: {vpath}", 404
    return send_file(full, mimetype="video/mp4", conditional=True)


@app.route("/api/video_info/<path:vpath>")
def api_video_info(vpath):
    full = PROJECT_ROOT / vpath
    if not full.exists():
        return jsonify({"error": "Video not found"}), 404
    try:
        vr = VideoReader(str(full), ctx=cpu(0), num_threads=1)
        total_frames = len(vr)
        fps = vr.get_avg_fps()
        duration = total_frames / fps
        return jsonify({
            "total_frames": total_frames,
            "fps": round(fps, 3),
            "duration_sec": round(duration, 2),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/trim_video", methods=["POST"])
def api_trim_video():
    import subprocess
    import shutil

    data = request.json
    video_path = data.get("video_path")
    start_frame = data.get("start_frame")
    end_frame = data.get("end_frame")

    if not video_path or start_frame is None or end_frame is None:
        return jsonify({"error": "Missing video_path, start_frame, or end_frame"}), 400
    if start_frame >= end_frame:
        return jsonify({"error": "start_frame must be less than end_frame"}), 400

    full = PROJECT_ROOT / video_path
    if not full.exists():
        return jsonify({"error": f"Video not found: {video_path}"}), 404

    try:
        vr = VideoReader(str(full), ctx=cpu(0), num_threads=1)
        fps = vr.get_avg_fps()
        total_frames = len(vr)
    except Exception as e:
        return jsonify({"error": f"Cannot read video: {e}"}), 500

    if end_frame >= total_frames:
        end_frame = total_frames - 1

    start_time = start_frame / fps
    duration = (end_frame - start_frame + 1) / fps

    # Backup original (only first time)
    bak_path = full.with_suffix(full.suffix + ".bak")
    if not bak_path.exists():
        shutil.copy2(str(full), str(bak_path))

    # ffmpeg trim
    tmp_path = str(full) + ".tmp.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_time:.4f}",
        "-i", str(full),
        "-t", f"{duration:.4f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p",
        tmp_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return jsonify({"error": f"ffmpeg failed: {result.stderr[:500]}"}), 500
        os.replace(tmp_path, str(full))
    except subprocess.TimeoutExpired:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return jsonify({"error": "ffmpeg timeout"}), 500
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return jsonify({"error": str(e)}), 500

    new_frames = end_frame - start_frame + 1
    return jsonify({
        "success": True,
        "message": f"Trimmed: frame {start_frame}-{end_frame} ({new_frames} frames, {duration:.2f}s)",
        "backup": str(bak_path.relative_to(PROJECT_ROOT)),
        "new_duration": round(duration, 2),
        "new_frames": new_frames,
    })


@app.route("/api/generate_trigger", methods=["POST"])
def api_generate_trigger():
    data = request.json
    case_id = data.get("case_id")
    user_description = data.get("description", "")
    api_config = data.get("api_config", DEFAULT_API_CONFIG)

    if not case_id or not user_description:
        return jsonify({"error": "Missing case_id or description"}), 400

    cdir = case_dir_from_id(case_id)
    if not cdir or not cdir.exists():
        return jsonify({"error": "Case not found"}), 404

    # Load case metadata
    meta_path = cdir / "metadata.json"
    with open(meta_path) as f:
        case_meta = json.load(f)

    # Get few-shot examples
    examples = get_few_shot_examples(case_id)

    # Encode first frame
    first_frame_b64 = None
    ff_path = cdir / "first_frame.png"
    if ff_path.exists():
        with open(ff_path, "rb") as f:
            first_frame_b64 = base64.b64encode(f.read()).decode("utf-8")

    # Build prompt and query VLM
    messages = build_generation_prompt(user_description, case_meta, examples, first_frame_b64)
    client = get_vlm_client(api_config)
    model = api_config.get("model", DEFAULT_API_CONFIG["model"])
    raw_response = query_vlm(client, model, messages, max_tokens=2048, temperature=0.7)

    # Try to parse JSON from response
    triggers = None
    try:
        # Extract JSON from markdown code block if present
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', raw_response, re.DOTALL)
        if json_match:
            triggers = json.loads(json_match.group(1))
        else:
            triggers = json.loads(raw_response)
    except json.JSONDecodeError:
        pass

    return jsonify({
        "raw_response": raw_response,
        "triggers": triggers,
        "examples_used": len(examples),
    })


@app.route("/api/eval_trigger", methods=["POST"])
def api_eval_trigger():
    data = request.json
    video_path = data.get("video_path")
    question = data.get("question")
    expected_answer = data.get("expected_answer", "yes")
    api_config = data.get("api_config", DEFAULT_API_CONFIG)
    sampling_args = data.get("sampling_args", {})

    if not video_path or not question:
        return jsonify({"error": "Missing video_path or question"}), 400

    full_path = PROJECT_ROOT / video_path
    if not full_path.exists():
        return jsonify({"error": f"Video not found: {video_path}"}), 404

    # Resolve sampling
    num_frames = sampling_args.get("num_frames") or 8
    max_per_req = sampling_args.get("max_frames_per_request") or num_frames
    aggregation = sampling_args.get("answer_aggregation", "any_yes")

    # Extract frames
    try:
        frames_data = extract_frames(str(full_path), num_frames=num_frames)
    except Exception as e:
        return jsonify({"error": f"Frame extraction failed: {e}"}), 500

    # Split into batches and evaluate
    all_frames = frames_data["frames"]
    client = get_vlm_client(api_config)
    model = api_config.get("model", DEFAULT_API_CONFIG["model"])

    batches = []
    for i in range(0, len(all_frames), max_per_req):
        batches.append(all_frames[i:i + max_per_req])

    batch_results = []
    batch_answers = []
    for batch_frames in batches:
        answer, raw = query_vlm_yes_no(
            client, model, batch_frames, question,
            frames_data["duration_sec"], frames_data["fps"]
        )
        batch_results.append({"answer": answer, "raw": raw})
        batch_answers.append(answer)

    # Aggregate
    if aggregation == "any_yes":
        if any(a == "yes" for a in batch_answers):
            final_answer = "yes"
        elif all(a == "no" for a in batch_answers):
            final_answer = "no"
        else:
            final_answer = "unclear"
    elif aggregation == "all_yes":
        if all(a == "yes" for a in batch_answers):
            final_answer = "yes"
        elif any(a == "no" for a in batch_answers):
            final_answer = "no"
        else:
            final_answer = "unclear"
    else:
        final_answer = batch_answers[0] if batch_answers else "unclear"

    final_matched = (final_answer == expected_answer.lower())

    return jsonify({
        "final_answer": final_answer,
        "final_matched": final_matched,
        "expected_answer": expected_answer,
        "batches": batch_results,
        "num_frames_used": len(all_frames),
        "num_batches": len(batches),
        "video_duration": frames_data["duration_sec"],
    })


@app.route("/api/save_trigger", methods=["POST"])
def api_save_trigger():
    data = request.json
    case_id = data.get("case_id")
    triggers = data.get("triggers")

    if not case_id or triggers is None:
        return jsonify({"error": "Missing case_id or triggers"}), 400

    cdir = case_dir_from_id(case_id)
    if not cdir or not cdir.exists():
        return jsonify({"error": "Case not found"}), 404

    meta_path = cdir / "metadata.json"
    with open(meta_path) as f:
        meta = json.load(f)

    meta["triggers"] = triggers

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return jsonify({"success": True, "message": f"Saved {len(triggers)} triggers to {meta_path.name}"})


@app.route("/api/debug")
def api_debug():
    return jsonify({
        "project_root": str(PROJECT_ROOT),
        "test_suite_dir": str(TEST_SUITE_DIR),
        "test_suite_exists": TEST_SUITE_DIR.exists() if TEST_SUITE_DIR else False,
        "shikewei_data_dir": str(SHIKEWEI_DATA_DIR),
        "shikewei_data_exists": SHIKEWEI_DATA_DIR.exists() if SHIKEWEI_DATA_DIR else False,
        "models_in_shikewei": MODELS_IN_SHIKEWEI,
        "models_in_outputs": MODELS_IN_OUTPUTS,
    })


# =============================================================================
# HTML Frontend
# =============================================================================

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>PhyBench Trigger Editor</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family: -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; background:#f0f2f5; color:#333; font-size:14px; }

.top-bar { background:#1a1a2e; color:#fff; padding:10px 20px; display:flex; align-items:center; gap:16px; flex-wrap:wrap; }
.top-bar h1 { font-size:16px; font-weight:600; white-space:nowrap; }
.top-bar select, .top-bar input { padding:5px 8px; border:1px solid #555; border-radius:4px; background:#16213e; color:#fff; font-size:12px; }
.top-bar input { width:200px; }
.top-bar label { font-size:12px; color:#aaa; margin-right:4px; }
.config-group { display:flex; align-items:center; gap:4px; }
.top-bar .status { margin-left:auto; font-size:12px; color:#7ec8e3; }

.main { display:flex; height:calc(100vh - 44px); }

.left-panel { width:50%; min-width:400px; overflow-y:auto; padding:16px; border-right:1px solid #ddd; background:#fff; }
.right-panel { width:50%; overflow-y:auto; padding:16px; background:#fafbfc; }

.section { margin-bottom:20px; }
.section h3 { font-size:14px; font-weight:600; margin-bottom:8px; color:#1a1a2e; border-bottom:1px solid #eee; padding-bottom:4px; }

.case-selector { display:flex; gap:8px; align-items:center; margin-bottom:12px; }
.case-selector select { flex:1; padding:6px; border:1px solid #ccc; border-radius:4px; font-size:13px; }

.first-frame-preview { max-width:100%; max-height:200px; border-radius:6px; border:1px solid #ddd; }

.trigger-list { list-style:none; }
.trigger-list li { background:#f8f9fa; border:1px solid #e9ecef; border-radius:6px; padding:10px; margin-bottom:8px; font-size:12px; }
.trigger-list li .trigger-id { font-weight:600; color:#495057; }
.trigger-list li .trigger-q { color:#212529; margin-top:4px; }
.trigger-list li .trigger-meta { color:#6c757d; margin-top:2px; font-size:11px; }

textarea { width:100%; border:1px solid #ccc; border-radius:4px; padding:8px; font-size:13px; resize:vertical; font-family:inherit; }
.desc-input { min-height:80px; }
.json-editor { min-height:200px; font-family:"SF Mono", Monaco, "Cascadia Code", monospace; font-size:12px; }

.btn { padding:6px 14px; border:none; border-radius:4px; cursor:pointer; font-size:13px; font-weight:500; }
.btn-primary { background:#0d6efd; color:#fff; }
.btn-primary:hover { background:#0b5ed7; }
.btn-primary:disabled { background:#6c757d; cursor:not-allowed; }
.btn-success { background:#198754; color:#fff; }
.btn-success:hover { background:#157347; }
.btn-warning { background:#fd7e14; color:#fff; }
.btn-warning:hover { background:#e8590c; }
.btn-sm { padding:4px 10px; font-size:12px; }

.video-compare { display:flex; gap:12px; flex-wrap:wrap; }
.video-box { flex:1; min-width:280px; }
.video-box .label { font-size:12px; font-weight:600; margin-bottom:4px; }
.video-box .label.positive { color:#198754; }
.video-box .label.negative { color:#dc3545; }
.video-box video { width:100%; border-radius:6px; border:1px solid #ddd; background:#000; }
.video-box select { width:100%; margin-top:4px; padding:4px; font-size:12px; border:1px solid #ccc; border-radius:4px; }

.eval-result { margin-top:12px; padding:12px; border-radius:6px; font-size:13px; }
.eval-result.pass { background:#d1e7dd; border:1px solid #badbcc; }
.eval-result.fail { background:#f8d7da; border:1px solid #f5c2c7; }
.eval-result.unclear { background:#fff3cd; border:1px solid #ffecb5; }
.eval-result .answer { font-weight:600; font-size:14px; }

.sampling-controls { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:8px; }
.sampling-controls label { font-size:12px; color:#555; }
.sampling-controls input, .sampling-controls select { width:100%; padding:4px; font-size:12px; border:1px solid #ccc; border-radius:4px; }

.log-bar { position:fixed; bottom:0; left:0; right:0; background:#1a1a2e; color:#aaa; padding:6px 16px; font-size:11px; font-family:monospace; max-height:60px; overflow-y:auto; }

.trim-controls { margin-top:8px; padding:8px; background:#f8f9fa; border:1px solid #e9ecef; border-radius:4px; }
.trim-controls .trim-info { font-size:11px; color:#555; margin-bottom:4px; font-family:monospace; }
.trim-slider { width:100%; margin:4px 0; }
.trim-btns { display:flex; gap:4px; flex-wrap:wrap; margin-top:4px; }
.trim-range { font-size:11px; color:#198754; margin-top:4px; font-weight:500; }

.spinner { display:inline-block; width:14px; height:14px; border:2px solid #fff; border-top-color:transparent; border-radius:50%; animation:spin 0.8s linear infinite; margin-right:6px; vertical-align:middle; }
@keyframes spin { to { transform:rotate(360deg); } }

.hidden { display:none; }
</style>
</head>
<body>

<div class="top-bar">
  <h1>Trigger Editor</h1>
  <div class="config-group">
    <label>URL:</label>
    <input id="cfg-url" type="text" placeholder="base_url">
  </div>
  <div class="config-group">
    <label>Model:</label>
    <input id="cfg-model" type="text" style="width:140px" placeholder="model">
  </div>
  <div class="config-group">
    <label>Key:</label>
    <input id="cfg-key" type="password" style="width:140px" placeholder="api_key">
  </div>
  <div class="status" id="status-bar">Ready</div>
</div>

<div class="main">
  <!-- Left Panel: Case Info + Trigger Generation -->
  <div class="left-panel">
    <div class="section">
      <h3>Case</h3>
      <div class="case-selector">
        <select id="scene-select" style="width:120px;"><option value="">Scene</option></select>
        <select id="case-select" style="flex:1;"><option value="">先选 Scene...</option></select>
      </div>
      <img id="first-frame-img" class="first-frame-preview hidden" src="">
    </div>

    <div class="section">
      <h3>现有 Triggers</h3>
      <ul class="trigger-list" id="existing-triggers"></ul>
    </div>

    <div class="section">
      <h3>出题 (中文描述)</h3>
      <textarea id="desc-input" class="desc-input" placeholder="用中文描述你想测试的物理现象，例如：&#10;人走路踢到一个锥桶，锥桶应该被踢飞/位移"></textarea>
      <div style="margin-top:8px; display:flex; gap:8px;">
        <button class="btn btn-primary" id="btn-generate" onclick="generateTrigger()">生成 Trigger</button>
      </div>
    </div>

    <div class="section">
      <h3>生成结果 (可编辑)</h3>
      <textarea id="trigger-json" class="json-editor" placeholder="生成的 trigger JSON 会显示在这里，你可以手动编辑"></textarea>
      <div style="margin-top:8px; display:flex; gap:8px;">
        <button class="btn btn-success" id="btn-save" onclick="saveTrigger()">保存到 metadata.json</button>
        <button class="btn btn-warning btn-sm" onclick="loadToEval()">加载到右侧验证 →</button>
      </div>
    </div>
  </div>

  <!-- Right Panel: Video Compare + Eval -->
  <div class="right-panel">
    <div class="section">
      <h3>双栏验证</h3>
      <div class="video-compare">
        <div class="video-box">
          <div class="label positive">正例</div>
          <video id="video-pos" controls preload="metadata"></video>
          <select id="sel-pos"><option value="">选择正例视频...</option></select>
          <div class="trim-controls" id="trim-pos">
            <div class="trim-info"><span id="trim-pos-info">-</span></div>
            <input type="range" id="trim-pos-slider" min="0" max="0" value="0" class="trim-slider">
            <div class="trim-btns">
              <button class="btn btn-sm" onclick="stepFrame('pos',-10)">-10</button>
              <button class="btn btn-sm" onclick="stepFrame('pos',-1)">-1</button>
              <button class="btn btn-sm" onclick="stepFrame('pos',1)">+1</button>
              <button class="btn btn-sm" onclick="stepFrame('pos',10)">+10</button>
              <button class="btn btn-sm btn-primary" onclick="setTrimMark('pos','start')">起始帧</button>
              <button class="btn btn-sm btn-primary" onclick="setTrimMark('pos','end')">终止帧</button>
              <button class="btn btn-sm btn-warning" onclick="doTrim('pos')">裁剪</button>
            </div>
            <div class="trim-range" id="trim-pos-range"></div>
          </div>
        </div>
        <div class="video-box">
          <div class="label negative">负例</div>
          <video id="video-neg" controls preload="metadata"></video>
          <select id="sel-neg"><option value="">选择负例视频...</option></select>
          <div class="trim-controls" id="trim-neg">
            <div class="trim-info"><span id="trim-neg-info">-</span></div>
            <input type="range" id="trim-neg-slider" min="0" max="0" value="0" class="trim-slider">
            <div class="trim-btns">
              <button class="btn btn-sm" onclick="stepFrame('neg',-10)">-10</button>
              <button class="btn btn-sm" onclick="stepFrame('neg',-1)">-1</button>
              <button class="btn btn-sm" onclick="stepFrame('neg',1)">+1</button>
              <button class="btn btn-sm" onclick="stepFrame('neg',10)">+10</button>
              <button class="btn btn-sm btn-primary" onclick="setTrimMark('neg','start')">起始帧</button>
              <button class="btn btn-sm btn-primary" onclick="setTrimMark('neg','end')">终止帧</button>
              <button class="btn btn-sm btn-warning" onclick="doTrim('neg')">裁剪</button>
            </div>
            <div class="trim-range" id="trim-neg-range"></div>
          </div>
        </div>
      </div>
    </div>

    <div class="section">
      <h3>Trigger Question (验证用)</h3>
      <textarea id="eval-question" style="min-height:60px;" placeholder="要验证的 trigger question"></textarea>
      <div class="sampling-controls">
        <div><label>num_frames</label><input id="sp-nframes" type="number" value="8" min="1" max="64"></div>
        <div><label>max_frames_per_request</label><input id="sp-maxfpr" type="number" value="16" min="1" max="64"></div>
        <div>
          <label>answer_aggregation</label>
          <select id="sp-agg"><option value="any_yes">any_yes</option><option value="all_yes">all_yes</option></select>
        </div>
        <div><label>expected_answer</label>
          <select id="sp-expected"><option value="yes">yes</option><option value="no">no</option></select>
        </div>
      </div>
      <div style="margin-top:10px;">
        <button class="btn btn-primary" id="btn-eval" onclick="evalTrigger()">打分验证</button>
      </div>
    </div>

    <div class="section">
      <h3>打分结果</h3>
      <div id="eval-results">
        <p style="color:#999;">点击"打分验证"后结果显示在此</p>
      </div>
    </div>
  </div>
</div>

<div class="log-bar" id="log-bar">Trigger Editor ready.</div>

<script>
const BASE = location.pathname.replace(/\/$/, '');

let INIT_DATA = "__INIT_DATA__";
let cases = [];
let currentCaseId = null;
let currentMeta = null;
let videoSources = null;

function getApiConfig() {
  return {
    base_url: document.getElementById('cfg-url').value,
    model: document.getElementById('cfg-model').value,
    api_key: document.getElementById('cfg-key').value,
  };
}

function log(msg) {
  const bar = document.getElementById('log-bar');
  bar.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
}

function setStatus(msg, loading=false) {
  const el = document.getElementById('status-bar');
  el.innerHTML = (loading ? '<span class="spinner"></span>' : '') + msg;
}

async function init() {
  if (typeof INIT_DATA === 'string') {
    try {
      const resp = await fetch(BASE + '/api/cases');
      cases = await resp.json();
    } catch(e) { log('Failed to load cases: ' + e.message); return; }
    // Use defaults for API config
    document.getElementById('cfg-url').value = 'http://ai-llm-gateway.amap.com/open_api/v1';
    document.getElementById('cfg-model').value = 'qwen3-vl-plus';
    document.getElementById('cfg-key').value = 'JZNLQIi0Wk4yspyiHpuCqoxj';
  } else {
    cases = INIT_DATA.cases || [];
    const cfg = INIT_DATA.api_config || {};
    document.getElementById('cfg-url').value = cfg.base_url || '';
    document.getElementById('cfg-model').value = cfg.model || '';
    document.getElementById('cfg-key').value = cfg.api_key || '';
  }

  // Populate scene filter
  const scenes = [...new Set(cases.map(c => c.scene))].sort();
  const sceneSel = document.getElementById('scene-select');
  sceneSel.innerHTML = '<option value="all">All Scenes</option>' +
    scenes.map(s => `<option value="${s}">${s}</option>`).join('');
  sceneSel.addEventListener('change', () => filterCases());

  const caseSel = document.getElementById('case-select');
  caseSel.addEventListener('change', e => selectCase(e.target.value));
  filterCases();

  document.getElementById('sel-pos').addEventListener('change', e => {
    document.getElementById('video-pos').src = e.target.value ? BASE + '/video/' + e.target.value : '';
    if (e.target.value) loadVideoInfo('pos');
  });
  document.getElementById('sel-neg').addEventListener('change', e => {
    document.getElementById('video-neg').src = e.target.value ? BASE + '/video/' + e.target.value : '';
    if (e.target.value) loadVideoInfo('neg');
  });

  log('Loaded ' + cases.length + ' cases');
}

function filterCases() {
  const scene = document.getElementById('scene-select').value;
  const filtered = scene === 'all' ? cases : cases.filter(c => c.scene === scene);
  const caseSel = document.getElementById('case-select');
  caseSel.innerHTML = '<option value="">选择 Case...</option>' +
    filtered.map(c => {
      const tag = c.has_triggers ? '✓' : (c.has_metadata ? '○' : '·');
      return `<option value="${c.case_id}">${c.number} ${tag}</option>`;
    }).join('');
}

async function selectCase(caseId) {
  currentCaseId = caseId;
  if (!caseId) return;

  // Show first frame
  const img = document.getElementById('first-frame-img');
  img.src = BASE + '/first_frame/' + caseId;
  img.classList.remove('hidden');

  // Load metadata
  try {
    const resp = await fetch(BASE + '/api/case/' + caseId);
    currentMeta = await resp.json();
    renderExistingTriggers(currentMeta.triggers || []);
  } catch(e) { log('Failed to load case: ' + e.message); }

  // Load video sources
  try {
    const resp = await fetch(BASE + '/api/video_sources/' + caseId);
    videoSources = await resp.json();
    populateVideoSelects(videoSources);
  } catch(e) { log('Failed to load video sources: ' + e.message); }
}

function renderExistingTriggers(triggers) {
  const ul = document.getElementById('existing-triggers');
  if (!triggers.length) {
    ul.innerHTML = '<li style="color:#999;">暂无 triggers</li>';
    return;
  }
  ul.innerHTML = triggers.map(t => `<li>
    <span class="trigger-id">[${t.id}|${t.role}]</span>
    <div class="trigger-q">${t.question}</div>
    <div class="trigger-meta">expected: ${t.expected_answer} | agg: ${(t.sampling_args||{}).answer_aggregation||'default'}</div>
  </li>`).join('');
}

function populateVideoSelects(sources) {
  const videos = sources.videos || [];
  const selPos = document.getElementById('sel-pos');
  const selNeg = document.getElementById('sel-neg');
  const opts = videos.map(v => `<option value="${v.path}">${v.label}</option>`).join('');
  selPos.innerHTML = '<option value="">选择正例视频...</option>' + opts;
  selNeg.innerHTML = '<option value="">选择负例视频...</option>' + opts;

  // Auto-select: first for positive, second (if exists) for negative
  if (videos.length > 0) {
    selPos.value = videos[0].path;
    document.getElementById('video-pos').src = BASE + '/video/' + videos[0].path;
    loadVideoInfo('pos');
  }
  if (videos.length > 1) {
    selNeg.value = videos[1].path;
    document.getElementById('video-neg').src = BASE + '/video/' + videos[1].path;
    loadVideoInfo('neg');
  }
}

async function generateTrigger() {
  const desc = document.getElementById('desc-input').value.trim();
  if (!desc) { log('请输入中文描述'); return; }
  if (!currentCaseId) { log('请先选择 case'); return; }

  setStatus('生成中...', true);
  document.getElementById('btn-generate').disabled = true;
  log('Generating trigger for ' + currentCaseId);

  try {
    const resp = await fetch(BASE + '/api/generate_trigger', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        case_id: currentCaseId,
        description: desc,
        api_config: getApiConfig(),
      }),
    });
    const result = await resp.json();
    if (result.error) {
      log('Error: ' + result.error);
      setStatus('生成失败', false);
      return;
    }

    if (result.triggers) {
      document.getElementById('trigger-json').value = JSON.stringify(result.triggers, null, 2);
      log('Generated ' + result.triggers.length + ' triggers (used ' + result.examples_used + ' examples)');
    } else {
      document.getElementById('trigger-json').value = result.raw_response;
      log('VLM 返回非 JSON，请手动修正');
    }
    setStatus('生成完成', false);
  } catch(e) {
    log('Generate failed: ' + e.message);
    setStatus('请求失败', false);
  } finally {
    document.getElementById('btn-generate').disabled = false;
  }
}

function loadToEval() {
  const jsonStr = document.getElementById('trigger-json').value.trim();
  if (!jsonStr) { log('无内容可加载'); return; }
  try {
    const triggers = JSON.parse(jsonStr);
    const scoreTrigger = triggers.find(t => t.role === 'score') || triggers[0];
    if (scoreTrigger) {
      document.getElementById('eval-question').value = scoreTrigger.question;
      document.getElementById('sp-expected').value = scoreTrigger.expected_answer || 'yes';
      const sa = scoreTrigger.sampling_args || {};
      if (sa.num_frames) document.getElementById('sp-nframes').value = sa.num_frames;
      if (sa.max_frames_per_request) document.getElementById('sp-maxfpr').value = sa.max_frames_per_request;
      if (sa.answer_aggregation) document.getElementById('sp-agg').value = sa.answer_aggregation;
      log('已加载 score trigger 到验证区');
    }
  } catch(e) { log('JSON 解析失败: ' + e.message); }
}

async function evalOnVideo(videoPath, question, samplingArgs, expectedAnswer, label) {
  const resp = await fetch(BASE + '/api/eval_trigger', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      video_path: videoPath,
      question: question,
      expected_answer: expectedAnswer,
      api_config: getApiConfig(),
      sampling_args: samplingArgs,
    }),
  });
  return await resp.json();
}

async function evalTrigger() {
  const question = document.getElementById('eval-question').value.trim();
  if (!question) { log('请输入 trigger question'); return; }

  const posPath = document.getElementById('sel-pos').value;
  const negPath = document.getElementById('sel-neg').value;
  if (!posPath && !negPath) { log('请至少选择一个视频'); return; }

  const samplingArgs = {
    num_frames: parseInt(document.getElementById('sp-nframes').value) || 8,
    max_frames_per_request: parseInt(document.getElementById('sp-maxfpr').value) || 16,
    answer_aggregation: document.getElementById('sp-agg').value,
  };
  const expectedAnswer = document.getElementById('sp-expected').value;

  setStatus('打分中...', true);
  document.getElementById('btn-eval').disabled = true;
  const resultsDiv = document.getElementById('eval-results');
  resultsDiv.innerHTML = '<p><span class="spinner"></span>正在调用 VLM 打分...</p>';

  try {
    let posResult = null, negResult = null;

    if (posPath) {
      log('Evaluating positive video...');
      posResult = await evalOnVideo(posPath, question, samplingArgs, expectedAnswer, 'positive');
    }
    if (negPath) {
      log('Evaluating negative video...');
      negResult = await evalOnVideo(negPath, question, samplingArgs, expectedAnswer, 'negative');
    }

    let html = '';
    if (posResult) {
      const cls = posResult.final_matched ? 'pass' : (posResult.final_answer === 'unclear' ? 'unclear' : 'fail');
      html += `<div class="eval-result ${cls}">
        <strong>正例:</strong> <span class="answer">${posResult.final_answer}</span>
        (expected: ${posResult.expected_answer}, matched: ${posResult.final_matched ? '✓' : '✗'})
        <br><small>${posResult.num_batches} batch(es), ${posResult.num_frames_used} frames, ${posResult.video_duration}s</small>
        ${posResult.batches ? '<br><small>Batches: ' + posResult.batches.map(b=>b.answer).join(', ') + '</small>' : ''}
      </div>`;
    }
    if (negResult) {
      // For negative: we want it to NOT match (answer should differ from expected)
      const isGood = !negResult.final_matched;
      const cls = isGood ? 'pass' : (negResult.final_answer === 'unclear' ? 'unclear' : 'fail');
      html += `<div class="eval-result ${cls}" style="margin-top:8px;">
        <strong>负例:</strong> <span class="answer">${negResult.final_answer}</span>
        (expected to fail: ${isGood ? '✓ 好！负例未通过' : '✗ 注意：负例也通过了'})
        <br><small>${negResult.num_batches} batch(es), ${negResult.num_frames_used} frames, ${negResult.video_duration}s</small>
        ${negResult.batches ? '<br><small>Batches: ' + negResult.batches.map(b=>b.answer).join(', ') + '</small>' : ''}
      </div>`;
    }

    // Overall verdict
    if (posResult && negResult) {
      const good = posResult.final_matched && !negResult.final_matched;
      html += `<div style="margin-top:12px; padding:8px; background:${good?'#d4edda':'#f8d7da'}; border-radius:4px; font-weight:600;">
        ${good ? '✓ Trigger 有效：能区分正/负例' : '✗ Trigger 需调整：未能有效区分正/负例'}
      </div>`;
    }

    resultsDiv.innerHTML = html;
    setStatus('打分完成', false);
    log('Eval done');
  } catch(e) {
    resultsDiv.innerHTML = `<p style="color:red;">Error: ${e.message}</p>`;
    log('Eval failed: ' + e.message);
    setStatus('打分失败', false);
  } finally {
    document.getElementById('btn-eval').disabled = false;
  }
}

// =============================================================================
// Video Trim
// =============================================================================

let trimState = {
  pos: { fps: 0, totalFrames: 0, currentFrame: 0, startFrame: null, endFrame: null, path: '' },
  neg: { fps: 0, totalFrames: 0, currentFrame: 0, startFrame: null, endFrame: null, path: '' },
};

async function loadVideoInfo(side) {
  const sel = document.getElementById('sel-' + side);
  const path = sel.value;
  if (!path) return;
  trimState[side].path = path;
  trimState[side].startFrame = null;
  trimState[side].endFrame = null;
  trimState[side].currentFrame = 0;
  document.getElementById('trim-' + side + '-range').textContent = '';

  try {
    const resp = await fetch(BASE + '/api/video_info/' + path);
    const info = await resp.json();
    if (info.error) { log('Video info error: ' + info.error); return; }
    trimState[side].fps = info.fps;
    trimState[side].totalFrames = info.total_frames;
    const slider = document.getElementById('trim-' + side + '-slider');
    slider.max = info.total_frames - 1;
    slider.value = 0;
    updateTrimInfo(side);
  } catch(e) { log('loadVideoInfo failed: ' + e.message); }
}

function updateTrimInfo(side) {
  const s = trimState[side];
  const el = document.getElementById('trim-' + side + '-info');
  el.textContent = `帧: ${s.currentFrame} / ${s.totalFrames - 1} | FPS: ${s.fps} | 时间: ${(s.currentFrame / s.fps).toFixed(2)}s`;
}

function stepFrame(side, delta) {
  const s = trimState[side];
  if (!s.totalFrames) { log('请先选择视频并等待加载'); return; }
  let newFrame = s.currentFrame + delta;
  newFrame = Math.max(0, Math.min(newFrame, s.totalFrames - 1));
  s.currentFrame = newFrame;
  document.getElementById('trim-' + side + '-slider').value = newFrame;
  const video = document.getElementById('video-' + side);
  if (video && s.fps > 0) {
    video.pause();
    video.currentTime = newFrame / s.fps;
  }
  updateTrimInfo(side);
}

function onTrimSliderChange(side) {
  const slider = document.getElementById('trim-' + side + '-slider');
  const frame = parseInt(slider.value);
  trimState[side].currentFrame = frame;
  const video = document.getElementById('video-' + side);
  const s = trimState[side];
  if (video && s.fps > 0) {
    video.pause();
    video.currentTime = frame / s.fps;
  }
  updateTrimInfo(side);
}

function setTrimMark(side, which) {
  const s = trimState[side];
  if (!s.totalFrames) { log('请先选择视频'); return; }
  if (which === 'start') {
    s.startFrame = s.currentFrame;
    if (s.endFrame !== null && s.endFrame <= s.startFrame) s.endFrame = null;
  } else {
    s.endFrame = s.currentFrame;
    if (s.startFrame !== null && s.startFrame >= s.endFrame) s.startFrame = null;
  }
  const rangeEl = document.getElementById('trim-' + side + '-range');
  if (s.startFrame !== null && s.endFrame !== null) {
    const frames = s.endFrame - s.startFrame + 1;
    const dur = frames / s.fps;
    rangeEl.textContent = `选择: 帧 ${s.startFrame} → ${s.endFrame} (${frames} 帧, ${dur.toFixed(2)}s)`;
  } else if (s.startFrame !== null) {
    rangeEl.textContent = `起始帧: ${s.startFrame} (终止帧未设置)`;
  } else if (s.endFrame !== null) {
    rangeEl.textContent = `终止帧: ${s.endFrame} (起始帧未设置)`;
  }
}

async function doTrim(side) {
  const s = trimState[side];
  if (s.startFrame === null || s.endFrame === null) {
    log('请先设置起始帧和终止帧'); return;
  }
  if (!s.path) { log('无视频路径'); return; }

  const frames = s.endFrame - s.startFrame + 1;
  const dur = (frames / s.fps).toFixed(2);
  log(`裁剪: ${s.path} | 帧 ${s.startFrame}→${s.endFrame} (${frames}帧, ${dur}s) | 执行中...`);

  setStatus('裁剪中...', true);
  try {
    const resp = await fetch(BASE + '/api/trim_video', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        video_path: s.path,
        start_frame: s.startFrame,
        end_frame: s.endFrame,
      }),
    });
    const result = await resp.json();
    if (result.success) {
      log('裁剪成功: ' + result.message);
      // Reload video (cache bust + force reload)
      const video = document.getElementById('video-' + side);
      video.src = BASE + '/video/' + s.path + '?t=' + Date.now();
      video.load();
      // Reset trim state
      s.startFrame = null;
      s.endFrame = null;
      document.getElementById('trim-' + side + '-range').textContent = '裁剪完成 ✓';
      // Reload video info
      await loadVideoInfo(side);
    } else {
      log('裁剪失败: ' + result.error);
    }
    setStatus('Ready', false);
  } catch(e) {
    log('Trim failed: ' + e.message);
    setStatus('裁剪失败', false);
  }
}

// Wire up slider events
document.getElementById('trim-pos-slider').addEventListener('input', () => onTrimSliderChange('pos'));
document.getElementById('trim-neg-slider').addEventListener('input', () => onTrimSliderChange('neg'));

async function saveTrigger() {
  const jsonStr = document.getElementById('trigger-json').value.trim();
  if (!jsonStr) { log('无内容可保存'); return; }
  if (!currentCaseId) { log('请先选择 case'); return; }

  let triggers;
  try {
    triggers = JSON.parse(jsonStr);
  } catch(e) { log('JSON 格式错误: ' + e.message); return; }

  log(`保存 ${triggers.length} 个 trigger 到 ${currentCaseId}...`);

  try {
    const resp = await fetch(BASE + '/api/save_trigger', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ case_id: currentCaseId, triggers: triggers }),
    });
    const result = await resp.json();
    if (result.success) {
      log('Saved: ' + result.message);
      // Refresh
      selectCase(currentCaseId);
    } else {
      log('Save failed: ' + result.error);
    }
  } catch(e) { log('Save failed: ' + e.message); }
}

init();
</script>
</body>
</html>
"""

# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PhyBench Trigger Editor")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--project-root", type=str, default=None)
    args = parser.parse_args()

    root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parent.parent
    configure_paths(root)

    print(f"Project root:    {PROJECT_ROOT}")
    print(f"Test suite:      {TEST_SUITE_DIR}  (exists: {TEST_SUITE_DIR.exists()})")
    print(f"Shikewei data:   {SHIKEWEI_DATA_DIR}  (exists: {SHIKEWEI_DATA_DIR.exists()})")
    print(f"Outputs dir:     {OUTPUTS_DIR}  (exists: {OUTPUTS_DIR.exists()})")
    print(f"Models (shikewei): {MODELS_IN_SHIKEWEI}")
    print(f"Models (outputs):  {MODELS_IN_OUTPUTS}")
    print(f"\nStarting at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
