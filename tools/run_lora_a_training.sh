#!/bin/bash
set -e
TRAINER_DIR="/data/xun/github_mew/pixai-training-job/trainingenv/trainer-mmdit26a"
IMAGE_DIR="/data/xun/lora_checkpoints/images"
BASE="/data/xun/xun-checkpoint/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
MMDIT_DIR="/data/models/Qwen-Image-2512"
PYTHON="/opt/venv/bin/python3"
export PATH="/opt/venv/bin:$PATH"
export PYTHONPATH="$PYTHONPATH:/data/xun/job_deps"

# Ensure required packages are present on this node's venv
$PYTHON -m pip install stopit peft -q 2>/dev/null || true

_skip_if_done() {
  # Returns 0 (skip) if the step-1000 checkpoint already exists, 1 (run) otherwise.
  local ckpt_dir=$1
  if [ -f "$ckpt_dir/global_step1000/lora_global_step1000.safetensors" ]; then
    echo " [skip] final checkpoint already exists in $ckpt_dir"
    return 0
  fi
  return 1
}

echo "============================================================"
echo " STANDARD LoRA (r=64, all-linear, 1000 steps, ckpt every 100)"
echo "============================================================"
mkdir -p /data/xun/xun-checkpoint/checkpoints/lora-std-rank64
if ! _skip_if_done /data/xun/xun-checkpoint/checkpoints/lora-std-rank64; then
  cd "$TRAINER_DIR"
  $PYTHON run_train_lora.py \
    --job_dir /data/xun/xun-checkpoint/jobs/lora-std \
    --image_dir "$IMAGE_DIR" \
    --mmdit26a_dir "$MMDIT_DIR" \
    --base "$BASE" \
    --output_dir /data/xun/xun-checkpoint/checkpoints/lora-std-rank64 \
    --max_steps 1000 \
    --checkpoint_steps 100 \
    --trigger-words "shs" \
    --recursive \
    2>&1 | tee /data/xun/xun-checkpoint/checkpoints/lora-std-rank64/train.log
fi

echo ""
echo "============================================================"
echo " LoRA-B-ONLY naive (r=64, A frozen, raw B.grad, 1000 steps)"
echo "============================================================"
mkdir -p /data/xun/xun-checkpoint/checkpoints/lora-b-only-rank64
if ! _skip_if_done /data/xun/xun-checkpoint/checkpoints/lora-b-only-rank64; then
  cd "$TRAINER_DIR"
  $PYTHON run_train_lora.py \
    --job_dir /data/xun/xun-checkpoint/jobs/lora-b-only \
    --image_dir "$IMAGE_DIR" \
    --mmdit26a_dir "$MMDIT_DIR" \
    --base "$BASE" \
    --output_dir /data/xun/xun-checkpoint/checkpoints/lora-b-only-rank64 \
    --max_steps 1000 \
    --checkpoint_steps 100 \
    --trigger-words "shs" \
    --recursive \
    --config configs/train-qwen-image-ulysses-lora-b-only.yaml \
    2>&1 | tee /data/xun/xun-checkpoint/checkpoints/lora-b-only-rank64/train.log
fi

echo ""
echo "============================================================"
echo " LoRA-FA r=64 (A frozen, corrected B.grad via pinv(AAᵀ), 1000 steps)"
echo "============================================================"
mkdir -p /data/xun/xun-checkpoint/checkpoints/lora-fa-rank64
if ! _skip_if_done /data/xun/xun-checkpoint/checkpoints/lora-fa-rank64; then
  cd "$TRAINER_DIR"
  $PYTHON run_train_lora.py \
    --job_dir /data/xun/xun-checkpoint/jobs/lora-fa \
    --image_dir "$IMAGE_DIR" \
    --mmdit26a_dir "$MMDIT_DIR" \
    --base "$BASE" \
    --output_dir /data/xun/xun-checkpoint/checkpoints/lora-fa-rank64 \
    --max_steps 1000 \
    --checkpoint_steps 100 \
    --trigger-words "shs" \
    --recursive \
    --config configs/train-qwen-image-ulysses-lorafa.yaml \
    2>&1 | tee /data/xun/xun-checkpoint/checkpoints/lora-fa-rank64/train.log
fi

echo ""
echo "============================================================"
echo " LoRA-FA r=128 (A frozen, corrected B.grad via pinv(AAᵀ), 1000 steps)"
echo "============================================================"
mkdir -p /data/xun/xun-checkpoint/checkpoints/lora-fa-rank128
if ! _skip_if_done /data/xun/xun-checkpoint/checkpoints/lora-fa-rank128; then
  cd "$TRAINER_DIR"
  $PYTHON run_train_lora.py \
    --job_dir /data/xun/xun-checkpoint/jobs/lora-fa-r128 \
    --image_dir "$IMAGE_DIR" \
    --mmdit26a_dir "$MMDIT_DIR" \
    --base "$BASE" \
    --output_dir /data/xun/xun-checkpoint/checkpoints/lora-fa-rank128 \
    --max_steps 1000 \
    --checkpoint_steps 100 \
    --trigger-words "shs" \
    --recursive \
    --config configs/train-qwen-image-ulysses-lorafa-r128.yaml \
    2>&1 | tee /data/xun/xun-checkpoint/checkpoints/lora-fa-rank128/train.log
fi

echo ""
echo "============================================================"
echo " All training runs complete."
echo " Standard:      /data/xun/xun-checkpoint/checkpoints/lora-std-rank64/"
echo " B-only:        /data/xun/xun-checkpoint/checkpoints/lora-b-only-rank64/"
echo " LoRA-FA r=64:  /data/xun/xun-checkpoint/checkpoints/lora-fa-rank64/"
echo " LoRA-FA r=128: /data/xun/xun-checkpoint/checkpoints/lora-fa-rank128/"
echo "============================================================"

echo ""
echo "Extracting loss curves..."
_extract_loss() {
  local log=$1 out=$2
  grep -oP "\[debug\]\[step=\K[0-9]+" "$log" | \
    paste - <(grep -oP "\[debug\]\[step=[0-9]+\].*?loss=\K[0-9]+\.[0-9]+" "$log") \
    > "$out" || true
}
_extract_loss /data/xun/xun-checkpoint/checkpoints/lora-std-rank64/train.log     /data/xun/xun-checkpoint/checkpoints/lora-std-rank64/loss.csv
_extract_loss /data/xun/xun-checkpoint/checkpoints/lora-b-only-rank64/train.log  /data/xun/xun-checkpoint/checkpoints/lora-b-only-rank64/loss.csv
_extract_loss /data/xun/xun-checkpoint/checkpoints/lora-fa-rank64/train.log      /data/xun/xun-checkpoint/checkpoints/lora-fa-rank64/loss.csv
_extract_loss /data/xun/xun-checkpoint/checkpoints/lora-fa-rank128/train.log     /data/xun/xun-checkpoint/checkpoints/lora-fa-rank128/loss.csv
echo "Loss CSVs (step  loss):"
echo "  lora-std-rank64/loss.csv"
echo "  lora-b-only-rank64/loss.csv"
echo "  lora-fa-rank64/loss.csv"
echo "  lora-fa-rank128/loss.csv"
