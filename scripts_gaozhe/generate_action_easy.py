"""批量为 scene 目录生成 action_easy.json。

按 ``root/*/*/<4位数字>`` 的 glob 模式遍历指定 root 下所有 scene 目录，
为每个 scene 生成 ``action_easy.json``：默认动作序列为 150 个 ``w``；
对少数特殊 scene 使用自定义动作序列（见 ``SPECIAL_RULES``）。

输出 JSON 结构示例::

    {
      "actions": [
        {"action_id": 0, "keys": ["w"]},
        {"action_id": 1, "keys": ["w"]},
        ...
      ]
    }

Usage
-----
    # 使用默认 root（test_suite/physics-v1），跳过已存在的 action_easy.json
    python scripts_gaozhe/generate_action_easy.py

    # 指定其他 root
    python scripts_gaozhe/generate_action_easy.py --root test_suite/physics-v1

    # 覆盖已存在文件
    python scripts_gaozhe/generate_action_easy.py --overwrite

    # 仅打印将要处理的 scene，不实际写文件
    python scripts_gaozhe/generate_action_easy.py --dry-run

特殊规则
--------
- test_suite/physics-v1/1st_data/Landscape/0005: w*50 + s*100
- test_suite/physics-v1/1st_data/Landscape/0006: w*50 + s*100
- test_suite/physics-v1/1st_data/Urban/0006:     (w+a)*150  # 每个 action 同时按 w 与 a
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Union

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DEFAULT_ROOT = "test_suite/physics-v1"

# 默认动作序列：150 个 "w"
DEFAULT_ACTION: List[Union[str, List[str]]] = ["w"] * 150

# 特殊规则：key 是 scene 相对 ``test_suite/`` 父目录的 POSIX 路径。
# value 是一个动作序列，元素可以是 str（单键）或 list[str]（同时按下的多键）。
SPECIAL_RULES: dict[str, List[Union[str, List[str]]]] = {
    "physics-v1/1st_data/Landscape/0005": ["w"] * 50 + ["s"] * 100,
    "physics-v1/1st_data/Landscape/0006": ["w"] * 50 + ["s"] * 100,
    "physics-v1/1st_data/Urban/0006": [["w", "a"]] * 150,
}


# ---------------------------------------------------------------------------
# 核心函数
# ---------------------------------------------------------------------------

def iter_scene_dirs(root: Path) -> Iterable[Path]:
    """按 ``root/*/*/<4位数字>`` 模式遍历所有 scene 目录。

    例如 root = ``test_suite/physics-v1`` 时，会匹配
    ``test_suite/physics-v1/1st_data/Indoor/0000`` 等目录。
    """
    pattern = "*/*/[0-9][0-9][0-9][0-9]"
    for path in sorted(root.glob(pattern)):
        if path.is_dir():
            yield path


def get_relative_key(scene_dir: Path, root: Path) -> str:
    """获取用于匹配 SPECIAL_RULES 的相对路径 key。

    返回相对于 ``root.parent``（一般是 ``test_suite/``）的 POSIX 路径，
    例如：``physics-v1/1st_data/Landscape/0005``。
    """
    try:
        rel = scene_dir.resolve().relative_to(root.parent.resolve())
    except ValueError:
        # root 可能不是 scene_dir 的祖先（极端情况），退化为完整路径
        rel = scene_dir
    return rel.as_posix()


def get_action_keys(scene_dir: Path, root: Path) -> List[Union[str, List[str]]]:
    """根据 scene 路径返回应使用的动作序列。命中特殊规则返回其副本，否则返回默认序列副本。"""
    key = get_relative_key(scene_dir, root)
    if key in SPECIAL_RULES:
        return list(SPECIAL_RULES[key])
    return list(DEFAULT_ACTION)


def build_action_json(keys_seq: List[Union[str, List[str]]]) -> dict:
    """根据动作序列构建符合 action_easy.json 格式的字典。

    序列中元素若为 list，则原样作为该 action 的 keys；若为 str，则包装成单元素列表。
    """
    actions = []
    for i, item in enumerate(keys_seq):
        if isinstance(item, list):
            keys = list(item)
        else:
            keys = [item]
        actions.append({"action_id": i, "keys": keys})
    return {"actions": actions}


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量为 scene 目录生成 action_easy.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--root",
        default=DEFAULT_ROOT,
        help=f"扫描根目录（默认: {DEFAULT_ROOT}），将按 root/*/*/<4位数字> 匹配 scene 目录",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若 action_easy.json 已存在则覆盖（默认跳过）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将要处理的 scene，不实际写文件",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.root)
    if not root.is_dir():
        print(f"[ERROR] root 不存在或不是目录: {root}", file=sys.stderr)
        return 2

    created = 0
    overwritten = 0
    skipped = 0
    total = 0

    for scene_dir in iter_scene_dirs(root):
        total += 1
        out_path = scene_dir / "action_easy.json"
        rel_key = get_relative_key(scene_dir, root)
        is_special = rel_key in SPECIAL_RULES
        tag = "SPECIAL" if is_special else "default"

        if out_path.exists() and not args.overwrite:
            skipped += 1
            print(f"[SKIP   ][{tag:7s}] {out_path}  (已存在，使用 --overwrite 可覆盖)")
            continue

        keys_seq = get_action_keys(scene_dir, root)
        data = build_action_json(keys_seq)

        if args.dry_run:
            action_word = "OVERWRITE" if out_path.exists() else "CREATE"
            print(f"[DRY-{action_word}][{tag:7s}] {out_path}  (actions={len(data['actions'])})")
            continue

        will_overwrite = out_path.exists()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")

        if will_overwrite:
            overwritten += 1
            print(f"[OVERWRT][{tag:7s}] {out_path}  (actions={len(data['actions'])})")
        else:
            created += 1
            print(f"[CREATE ][{tag:7s}] {out_path}  (actions={len(data['actions'])})")

    print()
    print("=" * 60)
    print(f"扫描 scene 目录总数: {total}")
    if args.dry_run:
        print("(dry-run 模式，未写入任何文件)")
    else:
        print(f"  新建 (created):     {created}")
        print(f"  覆盖 (overwritten): {overwritten}")
        print(f"  跳过 (skipped):     {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
