#!/bin/bash
set -e
TRAINER_DIR="/data/xun/github_mew/pixai-training-job/trainingenv/trainer-mmdit26a"
IMAGE_DIR="/data/xun/lora_checkpoints/images"
BASE="/data/xun/xun-checkpoint/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
MMDIT_DIR="/data/models/Qwen-Image-2512"
PYTHON="/opt/venv/bin/python3"
export PATH="/opt/venv/bin:$PATH"

# Ensure required packages are present on this node's venv
$PYTHON -m pip install stopit peft -q 2>/dev/null || true

echo "============================================================"
echo " STANDARD LoRA (r=64, all-linear, 1000 steps, ckpt every 100)"
echo "============================================================"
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

echo ""
echo "============================================================"
echo " SURGICAL LoRA (per-module ranks, skip txt_mlp 51-59)"
echo "============================================================"
cd "$TRAINER_DIR"
$PYTHON run_train_lora.py \
  --job_dir /data/xun/xun-checkpoint/jobs/lora-surgical \
  --image_dir "$IMAGE_DIR" \
  --mmdit26a_dir "$MMDIT_DIR" \
  --base "$BASE" \
  --output_dir /data/xun/xun-checkpoint/checkpoints/lora-surgical-v1 \
  --max_steps 1000 \
  --checkpoint_steps 100 \
  --trigger-words "shs" \
  --recursive \
  --config configs/train-qwen-image-ulysses-lora-surgical.yaml \
  2>&1 | tee /data/xun/xun-checkpoint/checkpoints/lora-surgical-v1/train.log

echo ""
echo "============================================================"
echo " Both training runs complete."
echo " Standard:  /data/xun/xun-checkpoint/checkpoints/lora-std-rank64/"
echo " Surgical:  /data/xun/xun-checkpoint/checkpoints/lora-surgical-v1/"
echo "============================================================"

echo ""
echo "Assembling training evolution GIFs..."
VIZ="$TRAINER_DIR/lora_training_visualizer.py"
$PYTHON "$VIZ" --ckpt_dir /data/xun/xun-checkpoint/checkpoints/lora-std-rank64    --make_gif --fps 2
$PYTHON "$VIZ" --ckpt_dir /data/xun/xun-checkpoint/checkpoints/lora-surgical-v1   --make_gif --fps 2
echo "GIF assembly done."
