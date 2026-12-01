#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
V=/root/autodl-tmp/work/venv/bin/python
cp -f /tmp/make_upper_cache.py $P/make_upper_cache.py
pkill -f 'queue.sh' || true
echo "=== 建 192 全身缓存（并行解码） ==="
cd $P
rm -rf cache/v192
$V make_upper_cache.py --view global --output cache/v192 --size 192 --workers 48 2>&1 | tail -3
ls -la cache/v192
echo "=== 启动 queue2 ==="
cp -f /tmp/queue2.sh /root/autodl-tmp/work/queue2.sh
nohup setsid bash /root/autodl-tmp/work/queue2.sh > logs/queue2.log 2>&1 &
echo "queue2 pid=$!"
sleep 5
tail -3 logs/queue2.log
echo "=== panel 进度 ==="
tail -3 $P/logs/panel-v7.log
