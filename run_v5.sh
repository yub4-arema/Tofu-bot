#!/bin/sh
# Irodori-TTS v5 サーバーを落ちても起こし直すラッパー。
# VM (Proxmox x86-64-v3) で数 % の確率で torch の計算中に Illegal instruction (SIGILL) が出たため、
# 命令セットを固定したうえで、それでもプロセスが死んだら 5 秒後に再起動する。
# 使い方: cd ~/irodori-v5 && setsid nohup sh ~/tofu-bot/run_v5.sh > /dev/null 2>&1 < /dev/null &
# 止めるとき: このラッパーを先に kill してから、irodori_v5_server を kill する。
cd "$HOME/irodori-v5" || exit 1
# スレッドごとの malloc 領域を増やさない (長文のあと常駐メモリが戻らなくなるのを防ぐ)
export MALLOC_ARENA_MAX=2
# 数学ライブラリが選ぶ命令セットを AVX2 までに固定する (SIGILL が 4〜15% → 40 回中 0 回になった)
export MKL_ENABLE_INSTRUCTIONS=AVX2 ONEDNN_MAX_CPU_ISA=AVX2 ATEN_CPU_CAPABILITY=avx2
while :; do
  "$HOME/irodori-v5/.venv/bin/python" -X faulthandler "$HOME/tofu-bot/irodori_v5_server.py" \
    --port 8081 --threads 4 --steps 10 >> server.log 2>&1 < /dev/null
  echo "$(date '+%F %T') run_v5: server exited with status $?, restarting in 5s" >> server.log
  sleep 5
done
