'''
考题补救：拆分 test2 试卷并规范化目录

功能：
1. 将 physics-v4/3rd_data 下各 case 中的 00xx.png 重命名为 first_frame.png
2. 将 00xx-test2.png 移动到新 case 目录，重命名为 first_frame.png
3. 将 00xx-ori.png（如果存在）重命名为 first_frame_ori.png
4. 从 physics-v2-new-formality/3rd_data 复制对应的 action.json 到原 case 和新 case

Usage:
    python scripts_gaozhe/split_test2_cases.py --dry-run
    python scripts_gaozhe/split_test2_cases.py
'''

import os
import shutil
import argparse
from pathlib import Path


# 映射表：(scene, old_id) -> new_id
# old_id 的 test2 试卷将移动到 new_id 目录
CASE_MAPPING = {
    # Urban: 0000->0011, 0001->0012, ..., 0010->0021
    ("Urban", "0000"): "0011",
    ("Urban", "0001"): "0012",
    ("Urban", "0002"): "0013",
    ("Urban", "0003"): "0014",
    ("Urban", "0004"): "0015",
    ("Urban", "0005"): "0016",
    ("Urban", "0006"): "0017",
    ("Urban", "0007"): "0018",
    ("Urban", "0008"): "0019",
    ("Urban", "0009"): "0020",
    ("Urban", "0010"): "0021",
    # Landscape: 0000->0007, 0001->0008, ..., 0006->0013
    ("Landscape", "0000"): "0007",
    ("Landscape", "0001"): "0008",
    ("Landscape", "0002"): "0009",
    ("Landscape", "0003"): "0010",
    ("Landscape", "0004"): "0011",
    ("Landscape", "0005"): "0012",
    ("Landscape", "0006"): "0013",
    # Indoor: 0000->0001
    ("Indoor", "0000"): "0001",
}


def parse_args():
    parser = argparse.ArgumentParser(description="拆分 test2 试卷到新 case 目录")
    parser.add_argument(
        "--base-dir",
        type=str,
        default="test_suite/physics-v4",
        help="physics-v4 根目录（默认: test_suite/physics-v4）",
    )
    parser.add_argument(
        "--action-source",
        type=str,
        default="test_suite/physics-v2-new-formality",
        help="action.json 来源目录（默认: test_suite/physics-v2-new-formality）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="预览模式：仅打印操作，不实际执行",
    )
    return parser.parse_args()


def process_case(scene, old_id, new_id, base_dir, action_source, dry_run):
    """处理单个 case 的拆分操作"""
    prefix = "[DRY-RUN] " if dry_run else ""
    operations = []
    errors = []

    old_case_dir = Path(base_dir) / "3rd_data" / scene / old_id
    new_case_dir = Path(base_dir) / "3rd_data" / scene / new_id
    action_src = Path(action_source) / "3rd_data" / scene / old_id / "action.json"

    # 检查源目录
    if not old_case_dir.exists():
        errors.append(f"  [错误] 源目录不存在: {old_case_dir}")
        return operations, errors

    # --- 1. 创建新 case 目录 ---
    if new_case_dir.exists():
        errors.append(f"  [警告] 目标目录已存在，跳过: {new_case_dir}")
        return operations, errors
    operations.append(f"  创建目录: {new_case_dir}")
    if not dry_run:
        new_case_dir.mkdir(parents=True, exist_ok=True)

    # --- 2. 移动 test2 图片到新目录 ---
    test2_file = old_case_dir / f"{old_id}-test2.png"
    if test2_file.exists():
        new_first_frame = new_case_dir / "first_frame.png"
        operations.append(f"  移动: {test2_file} -> {new_first_frame}")
        if not dry_run:
            shutil.move(str(test2_file), str(new_first_frame))
    else:
        errors.append(f"  [错误] test2 文件不存在: {test2_file}")

    # --- 3. 重命名原 case 的 00xx.png -> first_frame.png ---
    orig_file = old_case_dir / f"{old_id}.png"
    if orig_file.exists():
        orig_dest = old_case_dir / "first_frame.png"
        operations.append(f"  重命名: {orig_file} -> {orig_dest}")
        if not dry_run:
            os.rename(str(orig_file), str(orig_dest))
    else:
        errors.append(f"  [错误] 原始图片不存在: {orig_file}")

    # --- 4. 重命名 00xx-ori.png -> first_frame_ori.png（如果存在）---
    ori_file = old_case_dir / f"{old_id}-ori.png"
    if ori_file.exists():
        ori_dest = old_case_dir / "first_frame_ori.png"
        operations.append(f"  重命名: {ori_file} -> {ori_dest}")
        if not dry_run:
            os.rename(str(ori_file), str(ori_dest))

    # --- 5. 复制 action.json 到原 case 和新 case ---
    if action_src.exists():
        # 复制到原 case
        action_dest_old = old_case_dir / "action.json"
        if not action_dest_old.exists():
            operations.append(f"  复制 action: {action_src} -> {action_dest_old}")
            if not dry_run:
                shutil.copy2(str(action_src), str(action_dest_old))
        # 复制到新 case
        action_dest_new = new_case_dir / "action.json"
        operations.append(f"  复制 action: {action_src} -> {action_dest_new}")
        if not dry_run:
            shutil.copy2(str(action_src), str(action_dest_new))
    else:
        errors.append(f"  [警告] action 源文件不存在: {action_src}")

    return operations, errors


def main():
    args = parse_args()
    prefix = "[DRY-RUN] " if args.dry_run else ""

    print(f"{prefix}考题补救 — 拆分 test2 试卷")
    print(f"  base-dir: {args.base_dir}")
    print(f"  action-source: {args.action_source}")
    print(f"  映射条目数: {len(CASE_MAPPING)}")
    print("=" * 60)

    total_ops = 0
    total_errors = 0

    for (scene, old_id), new_id in sorted(CASE_MAPPING.items()):
        print(f"\n{prefix}[{scene}/{old_id}] -> [{scene}/{new_id}]")
        operations, errors = process_case(
            scene, old_id, new_id, args.base_dir, args.action_source, args.dry_run
        )

        for op in operations:
            print(op)
        for err in errors:
            print(err)

        total_ops += len(operations)
        total_errors += len(errors)

    print("\n" + "=" * 60)
    print(f"{prefix}总计: {total_ops} 项操作, {total_errors} 项警告/错误")
    if args.dry_run:
        print(f"\n[DRY-RUN] 以上为预览，去掉 --dry-run 参数以实际执行。")


if __name__ == "__main__":
    main()
