#!/bin/bash
# 定期同步 test_suite_shikewei/physics -> OSS bucket
# 源: NAS 上 shikewei 的 test_suite/physics (通过软链 test_suite_shikewei/physics)
# 目标: /data/oss_bucket_0/gaozhe.gz/oss_sync_roambench/
#
# 用法:
#   bash scripts_gaozhe/sync_to_oss.sh          # 单次执行
#   bash scripts_gaozhe/sync_to_oss.sh --loop   # 每5分钟循环执行

SRC="/mnt/xlab-nas-wm/shikewei.skw/benchmark/test_suite/physics/"
DST="/data/oss_bucket_0/gaozhe.gz/oss_sync_roambench/"

do_sync() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Syncing $SRC -> $DST"
    rsync -av --delete \
        --exclude='*.bak' \
        --exclude='.claude/' \
        "$SRC" "$DST"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Sync done."
}

if [ "$1" = "--loop" ]; then
    INTERVAL="${2:-300}"
    echo "Loop mode: syncing every ${INTERVAL}s. Ctrl+C to stop."
    while true; do
        do_sync
        echo "--- Sleeping ${INTERVAL}s ---"
        sleep "$INTERVAL"
    done
else
    do_sync
fi
