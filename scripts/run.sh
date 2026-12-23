#!/usr/bin/env bash
# 跑一个或全部 lab。用法：
#   bash scripts/run.sh          # 全部 12 个
#   bash scripts/run.sh 3        # 只跑第 3 讲
#   bash scripts/run.sh 7 8 9    # 跑多个
# 注意：本脚本刻意兼容 macOS 自带的 bash 3.2（无关联数组、无 ${var,,}）
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
mkdir -p out

file_of() {
  case "$1" in
    1)  echo "labs/lab01_bp.py" ;;
    2)  echo "labs/lab02_wordvec.py" ;;
    3)  echo "labs/lab03_pipeline.py" ;;
    4)  echo "labs/lab04_rnnlm.py" ;;
    5)  echo "labs/lab05_cls.py" ;;
    6)  echo "labs/lab06_hardware.py" ;;
    7)  echo "labs/lab07_seq2seq.py" ;;
    8)  echo "labs/lab08_attention.py" ;;
    9)  echo "labs/lab09_asr.py" ;;
    10) echo "labs/lab10_tts.py" ;;
    11) echo "labs/lab11_qa.py" ;;
    12) echo "labs/lab12_memory.py" ;;
    *)  echo "" ;;
  esac
}

if [ "$#" -eq 0 ]; then
  SET="1 2 3 4 5 6 7 8 9 10 11 12"
else
  SET="$*"
fi

START=$(date +%s)
for n in $SET; do
  f=$(file_of "$n")
  if [ -z "$f" ]; then
    echo "跳过：没有第 $n 讲（只有 1~12）"
    continue
  fi
  echo "================ 第 $n 讲：$f ================"
  s=$(date +%s)
  python3 -u "$f" 2>&1 | tee "out/lab$(printf %02d "$n").run.log"
  e=$(date +%s)
  echo "---- 第 $n 讲结束，用时 $((e - s))s ----"
done
END=$(date +%s)
echo "全部结束，总用时 $((END - START))s"
