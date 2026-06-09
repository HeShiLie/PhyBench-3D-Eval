#!/usr/bin/env python3
"""
将 action JSON（逐帧按键）转换为 YUME 的 caption.txt 格式。

action JSON 格式: {"actions": [{"action_id": 0, "keys": ["w"]}, ...]}

YUME 每条 caption 控制约 2 秒 (33 帧) 的视频生成。
将 action 按 chunk_size 帧分组，取每 chunk 的主导动作生成一行 caption。

每行 caption 格式：
  "{perspective}. {movement_desc} {camera_desc} Actual distance moved:4 at 100 meters per second. Angular change rate (turn speed):4. View rotation speed:4."

参数：
  action_json_path: action json 文件路径
  output_path: 输出 caption.txt 路径
  --perspective: fpv (默认) 或 tpv
  --chunk_size: 每 chunk 帧数 (默认 33)
"""

import argparse
import json
import sys

# Movement keys (keyboard): w=forward, s=backward, a=left, d=right
# Camera keys: l=camera left, j=camera right
MOVEMENT_VOCAB = {
    ("w",): "The camera pushes forward (W).",
    ("s",): "The camera pulls back (S).",
    ("a",): "The camera moves to the left (A).",
    ("d",): "The camera moves to the right (D).",
    ("w", "a"): "The camera pushes forward and left (W+A).",
    ("w", "d"): "The camera pushes forward and right (W+D).",
    ("s", "a"): "The camera pulls back and left (S+A).",
    ("s", "d"): "The camera pulls back and right (S+D).",
}

CAMERA_VOCAB = {
    "l": "The camera pans to the left (\u2190).",
    "j": "The camera pans to the right (\u2192).",
    "still": "The rotation direction of the camera remains stationary (\u00b7).",
}


def classify_keys(keys):
    """Separate action keys into movement keys and camera keys."""
    movement_keys = sorted([k for k in keys if k in ("w", "a", "s", "d")])
    camera_keys = [k for k in keys if k in ("l", "j")]
    return tuple(movement_keys) if movement_keys else None, camera_keys


def action_to_caption_line(keys, perspective="First-person perspective"):
    """Convert a single action's keys list into a YUME caption line."""
    movement, camera = classify_keys(keys)

    # Build movement description
    if movement and movement in MOVEMENT_VOCAB:
        move_desc = MOVEMENT_VOCAB[movement]
    elif movement:
        key_str = "+".join(k.upper() for k in movement)
        move_desc = f"The camera moves ({key_str})."
    else:
        move_desc = "The camera remains still (\u00b7)."

    # Build camera rotation description
    if camera:
        cam_key = camera[-1]
        cam_desc = CAMERA_VOCAB.get(cam_key, CAMERA_VOCAB["still"])
    else:
        cam_desc = CAMERA_VOCAB["still"]

    caption_line = (
        f"{perspective}. {move_desc} {cam_desc} "
        f"Actual distance moved:4 at 100 meters per second. "
        f"Angular change rate (turn speed):4. View rotation speed:4."
    )
    return caption_line


def generate_captions(action_json_path, perspective="First-person perspective", chunk_size=33):
    """Read action json and generate caption lines."""
    with open(action_json_path, "r") as f:
        data = json.load(f)

    actions = data["actions"]
    captions = []

    for start_idx in range(0, len(actions), chunk_size):
        chunk = actions[start_idx:start_idx + chunk_size]

        # Find the dominant action in this chunk
        key_counts = {}
        for action in chunk:
            key_tuple = tuple(sorted(action["keys"]))
            key_counts[key_tuple] = key_counts.get(key_tuple, 0) + 1

        dominant_keys = max(key_counts, key=key_counts.get)
        caption_line = action_to_caption_line(list(dominant_keys), perspective)
        captions.append(caption_line)

    return captions


def main():
    parser = argparse.ArgumentParser(description="Convert action JSON to YUME caption.txt")
    parser.add_argument("action_json", help="Path to action JSON file")
    parser.add_argument("output_path", help="Path to output caption.txt")
    parser.add_argument("--perspective", choices=["fpv", "tpv"], default="fpv",
                        help="Perspective: fpv=first-person, tpv=third-person")
    parser.add_argument("--chunk_size", type=int, default=33,
                        help="Frames per caption chunk (default: 33)")
    args = parser.parse_args()

    perspective = "First-person perspective" if args.perspective == "fpv" else "Third-person perspective"
    captions = generate_captions(args.action_json, perspective, args.chunk_size)

    with open(args.output_path, "w") as f:
        f.write("\n".join(captions))

    print(f"Generated {len(captions)} caption lines -> {args.output_path}")


if __name__ == "__main__":
    main()
