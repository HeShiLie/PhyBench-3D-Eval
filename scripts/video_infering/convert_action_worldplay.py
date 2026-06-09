#!/usr/bin/env python3
"""
将 action JSON（逐帧按键）转换为 HY-WorldPlay 的 pose string 和 video_length。

action JSON 格式: {"actions": [{"action_id": 0, "keys": ["w"]}, ...]}

pose string 中 duration 表示 latent 数（1 latent = 4 frames）。

流程：
1. 合并连续相同按键段（帧级别）
2. 每段帧数 / 4 = latent duration
3. Padding 最后一段使总 latent_num 能被 4 整除
4. 输出 pose string 和 video_length

按键映射：
  w -> w (forward)    s -> s (backward)
  a -> a (strafe left)   d -> d (strafe right)
  j -> left (yaw left)   l -> right (yaw right)

输出（两行）：
  第 1 行：pose string（如 w-75,left-76）
  第 2 行：video_length（帧数）
"""

import json
import sys

KEY_MAP = {
    'w': 'w',
    's': 's',
    'a': 'a',
    'd': 'd',
    'j': 'left',
    'l': 'right',
}


def convert(action_json_path):
    with open(action_json_path) as f:
        data = json.load(f)

    actions = data['actions']

    # Step 1: 合并连续相同按键为段（帧级别）
    segments = []
    current_key = None
    count = 0
    for action in actions:
        key = action['keys'][0] if action['keys'] else ''
        if key == current_key:
            count += 1
        else:
            if current_key is not None:
                segments.append((current_key, count))
            current_key = key
            count = 1
    if current_key is not None:
        segments.append((current_key, count))

    # Step 2: 帧数 / 4 = latent duration
    durations = []
    for key, frame_count in segments:
        pose_action = KEY_MAP.get(key, key)
        latent_count = frame_count // 4
        if latent_count > 0:
            durations.append((pose_action, latent_count))

    # 如果没有有效 segment，fallback
    if not durations:
        durations = [('w', 1)]

    # Step 3: Padding 使总 latent_num（total_motions + 1）能被 4 整除
    total_motions = sum(d for _, d in durations)
    total_latents = total_motions + 1
    padded_latents = ((total_latents + 3) // 4) * 4
    pad_motions = padded_latents - total_latents

    if pad_motions > 0:
        last_action, last_dur = durations[-1]
        durations[-1] = (last_action, last_dur + pad_motions)

    # Step 4: 构建 pose string
    pose_string = ','.join('{}-{}'.format(action, dur) for action, dur in durations)

    # Step 5: 计算 video_length = total_motions * 4 + 1
    padded_total_motions = sum(d for _, d in durations)
    video_length = padded_total_motions * 4 + 1

    return pose_string, video_length


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 convert_action_worldplay.py <action_json_path>")
        sys.exit(1)

    pose_string, video_length = convert(sys.argv[1])
    print(pose_string)
    print(video_length)
