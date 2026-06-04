#!/bin/bash
# Run all 5 LoRA+ experiments in parallel — one GPU each.
# Requires a node with at least 5 H100s.
set -e

PIDS=()
LABELS=()
LOGS=()

BASE_OUT="/data/xun/xun-checkpoint/checkpoints"

echo "============================================================"
echo " Launching 5 LoRA+ experiments in parallel"
echo " GPU 0 -> lora-plus-r1  (baseline, eta_A = eta_B / 1)"
echo " GPU 1 -> lora-plus-r2  (eta_A = eta_B / 2)"
echo " GPU 2 -> lora-plus-r4  (eta_A = eta_B / 4)"
echo " GPU 3 -> lora-plus-r8  (eta_A = eta_B / 8)"
echo " GPU 4 -> lora-plus-r16 (eta_A = eta_B / 16)"
echo "============================================================"
echo ""

mkdir -p \
  "${BASE_OUT}/lora-plus-r1" \
  "${BASE_OUT}/lora-plus-r2" \
  "${BASE_OUT}/lora-plus-r4" \
  "${BASE_OUT}/lora-plus-r8" \
  "${BASE_OUT}/lora-plus-r16"

launch() {
  local gpu=$1
  local ratio=$2
  local port=$3
  local log="${BASE_OUT}/lora-plus-r${ratio}/train.log"

  echo "[launcher] GPU ${gpu} -> lora-plus-r${ratio}  port=${port}  log=${log}"
  CUDA_VISIBLE_DEVICES=${gpu} bash /data/xun/run_lora_plus_r${ratio}.sh \
    > "${log}" 2>&1 &
  PIDS+=($!)
  LABELS+=("lora-plus-r${ratio} (GPU ${gpu})")
  LOGS+=("${log}")
}

launch 0  1  29500
launch 1  2  29501
launch 2  4  29502
launch 3  8  29503
launch 4  16 29504

echo ""
echo "All 5 launched. PIDs: ${PIDS[*]}"
echo "Tailing logs — Ctrl-C here is safe, experiments keep running."
echo ""

# Poll until all jobs finish, printing a live status line every 60s.
while true; do
  all_done=true
  status_parts=()
  for i in "${!PIDS[@]}"; do
    pid=${PIDS[$i]}
    label=${LABELS[$i]}
    log=${LOGS[$i]}
    if kill -0 "$pid" 2>/dev/null; then
      all_done=false
      # grab last loss line from the log
      last=$(grep -oP "loss=\K[0-9.]+" "${log}" 2>/dev/null | tail -1 || echo "…")
      step=$(grep -oP "\[debug\]\[step=\K[0-9]+" "${log}" 2>/dev/null | tail -1 || echo "0")
      status_parts+=("  ${label}: step=${step} loss=${last} (running)")
    else
      wait "$pid" 2>/dev/null && exitcode=0 || exitcode=$?
      if [ "$exitcode" -eq 0 ]; then
        status_parts+=("  ${label}: DONE ✓")
      else
        status_parts+=("  ${label}: FAILED (exit ${exitcode}) — see ${log}")
      fi
    fi
  done

  echo "[$(date '+%H:%M:%S')] Status:"
  for s in "${status_parts[@]}"; do echo "$s"; done
  echo ""

  if $all_done; then break; fi
  sleep 60
done

echo "============================================================"
echo " All experiments finished."
echo ""
for i in "${!LABELS[@]}"; do
  label=${LABELS[$i]}
  ratio=$(echo "$label" | grep -oP 'r\K[0-9]+')
  ckpt_dir="${BASE_OUT}/lora-plus-r${ratio}"
  metrics="${ckpt_dir}/loss_metrics.jsonl"
  echo " ${label}"
  echo "   checkpoints: ${ckpt_dir}/"
  echo "   loss log:    ${metrics}"
done
echo "============================================================"
