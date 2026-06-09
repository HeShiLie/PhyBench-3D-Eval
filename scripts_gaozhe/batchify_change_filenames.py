'''
需求：
当前的test_suite/physics-v2-new-formality (做成可传的args) 底下命名格式不规范，需要和可为对齐协议

具体来说：
1. 目录层级的命名都不用改（如test_suite/physics-v2-new-formality/1st_data/Indoor/0000，不用改）
2. 各底层目录下的各文件：
    - 00xx.png/jpeg/... -> first_frame.png/jpeg/...
    - 00xx-ori.png/jpeg/... -> first_frame_ori.png/jpeg/...
    - action_*.json -> action.json

---

Usage

    python scripts_gaozhe/batchify_change_filenames.py test_suite/physics-v2-new-formality
    python scripts_gaozhe/batchify_change_filenames.py test_suite/physics-v4/1st_data

'''

import os
import re
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="批量重命名 test_suite 底层目录下的文件")
    parser.add_argument(
        "root_dir",
        type=str,
        help="目标根目录路径，如 test_suite/physics-v2-new-formality",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="预览模式：仅打印将要执行的重命名操作，不实际执行",
    )
    return parser.parse_args()


def collect_rename_operations(root_dir: str):
    """遍历所有底层目录，收集需要重命名的文件对 (old_path, new_path)"""
    operations = []
    root = Path(root_dir)

    # 图片后缀
    image_extensions = {".png", ".jpeg", ".jpg", ".bmp", ".tiff", ".webp"}

    for dirpath, dirnames, filenames in os.walk(root):
        for filename in filenames:
            filepath = Path(dirpath) / filename
            stem = filepath.stem
            suffix = filepath.suffix.lower()

            # 跳过非目标文件
            if suffix not in image_extensions and suffix != ".json":
                continue

            new_name = None

            # 规则1: 00xx-ori.png -> first_frame_ori.png
            if suffix in image_extensions and re.match(r"^\d+-ori$", stem):
                new_name = f"first_frame_ori{filepath.suffix}"

            # 规则2: 00xx.png -> first_frame.png (纯数字命名的图片)
            elif suffix in image_extensions and re.match(r"^\d+$", stem):
                new_name = f"first_frame{filepath.suffix}"

            # 规则3: action_*.json -> action.json
            elif suffix == ".json" and stem.startswith("action_"):
                new_name = f"action.json"

            if new_name:
                new_path = filepath.parent / new_name
                operations.append((str(filepath), str(new_path)))

    return operations


def execute_rename(operations, dry_run: bool):
    """执行或预览重命名操作"""
    if not operations:
        print("没有需要重命名的文件。")
        return

    print(f"{'[DRY-RUN] ' if dry_run else ''}共 {len(operations)} 个文件待重命名:\n")

    for old_path, new_path in sorted(operations):
        print(f"  {old_path}")
        print(f"    -> {new_path}\n")

    if dry_run:
        print(f"[DRY-RUN] 以上为预览，未执行任何操作。去掉 --dry-run 参数以实际执行。")
    else:
        for old_path, new_path in operations:
            if os.path.exists(new_path):
                print(f"  [跳过] 目标已存在: {new_path}")
                continue
            os.rename(old_path, new_path)
        print(f"\n完成！共重命名 {len(operations)} 个文件。")


def main():
    args = parse_args()

    if not os.path.isdir(args.root_dir):
        print(f"错误: 目录不存在 - {args.root_dir}")
        return

    operations = collect_rename_operations(args.root_dir)
    execute_rename(operations, dry_run=args.dry_run)


if __name__ == "__main__":
    main()