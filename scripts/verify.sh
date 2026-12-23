#!/usr/bin/env bash
# 一键验收：跑 lab + 逐条断言。用法：
#   bash scripts/verify.sh          # 跑全部 12 讲并断言
#   bash scripts/verify.sh 7 8      # 只重跑并断言第 7、8 讲（其余用已有日志）
# 退出码 0 = 35 条判据全绿
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
mkdir -p out

# 1) 跑实验，日志同时落到 out/labNN.run.log（check.py 读的就是它）
bash scripts/run.sh "$@" 2>&1 | tee out/verify.log | grep -E "^\[L|^----|^====|^全部结束" 

# 2) 断言
echo
echo "========== 判据 =========="
python3 scripts/check.py out
