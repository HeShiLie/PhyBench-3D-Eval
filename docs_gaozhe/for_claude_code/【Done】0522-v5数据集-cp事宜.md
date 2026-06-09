# 目标/交付物

需求：
1. cp test_suite_with_videos 到test_suite/physics-v5
1. 改名 test_suite/physics-v5（xxxx.png --> first_frame.png, 逻辑见scripts_gaozhe/batchify_change_filenames.py）
2. 把action和metadata.json 从 test_suite/physics-v4对应位置复制过来

---

## 执行总结 (2026-05-22)

### 执行步骤

1. **cp 完成** — `test_suite_with_videos/` → `test_suite/physics-v5/`
2. **重命名完成** — 47 个文件被重命名（`xxxx.png → first_frame.png`, `xxxx-ori.png → first_frame_ori.png`）
   - 1 个跳过: `3rd_data/Urban/0004/0015.png` 因为 `0004.png` 已经先被重命名为 `first_frame.png`
3. **v4 配置复制完成** — 从 `physics-v4` 对应位置复制了 action.json + metadata.json

### 最终状态

| 指标 | 数量 |
|------|------|
| v5 leaf 目录数 | 54 |
| action.json | 54 |
| metadata.json | 54 |
| 总文件数（不含 .DS_Store） | 121 + 108 = ~229 |

### 每个 case 目录的典型内容

```
test_suite/physics-v5/1st_data/Urban/0000/
├── 0000.mp4          # 视频（来自 test_suite_with_videos）
├── first_frame.png   # 首帧（重命名后）
├── action.json       # 动作（从 v4 复制）
└── metadata.json     # 配置（从 v4 复制）
```

### 注意事项

- `3rd_data/Urban/0004` 中有残留的 `0015.png`（未被重命名，因 first_frame.png 已存在）
- 部分 case 含有 `-test2.png` 文件（如 `3rd_data/Landscape/0005/0005-test2.png`），这些不在重命名规则内，保持原样
- 部分 case 含有 `first_frame_ori.png`（原始分辨率首帧）

