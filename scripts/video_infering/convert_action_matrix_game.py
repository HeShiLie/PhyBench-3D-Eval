#!/usr/bin/env python3
"""
将 action JSON（逐帧按键）转换为 Matrix-Game-3 的 keyboard/mouse condition JSON。

action JSON 格式: {"actions": [{"action_id": 0, "keys": ["w"]}, ...]}

Matrix-Game-3 使用:
  - keyboard condition: [forward, back, left, right, 0, 0] (one-hot, 6维)
  - mouse condition: [pitch_delta, yaw_delta] (2维, 值为 ±0.1 或 0)

按键映射:
  w -> forward: [1,0,0,0,0,0]
  s -> back:    [0,1,0,0,0,0]
  a -> left:    [0,0,1,0,0,0]
  d -> right:   [0,0,0,1,0,0]
  j -> camera right (yaw +0.1):  mouse=[0, 0.1]
  l -> camera left (yaw -0.1):   mouse=[0, -0.1]

输出 JSON 格式:
{
  "num_frames": N,
  "keyboard_condition": [[...], ...],  // (N, 6)
  "mouse_condition": [[...], ...]      // (N, 2)
}
"""

import argparse
import json
import sys

CAM_VALUE = 0.1

KEYBOARD_MAP = {
    'w': [1, 0, 0, 0, 0, 0],
    's': [0, 1, 0, 0, 0, 0],
    'a': [0, 0, 1, 0, 0, 0],
    'd': [0, 0, 0, 1, 0, 0],
}

MOUSE_MAP = {
    'j': [0, CAM_VALUE],     # camera right (yaw positive)
    'l': [0, -CAM_VALUE],    # camera left (yaw negative)
}


def convert(action_json_path):
    with open(action_json_path, "r") as f:
        data = json.load(f)

    actions = data["actions"]
    num_frames = len(actions)

    keyboard_conditions = []
    mouse_conditions = []

    for action in actions:
        keys = action["keys"]

        # Keyboard: combine movement keys (take first match or zero)
        kb = [0, 0, 0, 0, 0, 0]
        mouse = [0.0, 0.0]

        for key in keys:
            if key in KEYBOARD_MAP:
                kb_val = KEYBOARD_MAP[key]
                # OR the one-hot (support multi-key like w+a)
                kb = [max(kb[i], kb_val[i]) for i in range(6)]
            if key in MOUSE_MAP:
                m_val = MOUSE_MAP[key]
                mouse = [mouse[0] + m_val[0], mouse[1] + m_val[1]]

        keyboard_conditions.append(kb)
        mouse_conditions.append(mouse)

    return {
        "num_frames": num_frames,
        "keyboard_condition": keyboard_conditions,
        "mouse_condition": mouse_conditions,
    }


def main():
    parser = argparse.ArgumentParser(description="Convert action JSON to Matrix-Game-3 conditions")
    parser.add_argument("action_json", help="Path to action JSON file")
    parser.add_argument("output_path", help="Path to output condition JSON file")
    args = parser.parse_args()

    result = convert(args.action_json)

    with open(args.output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Converted {result['num_frames']} frames -> {args.output_path}")


if __name__ == "__main__":
    main()
