#!/bin/bash
# Run all activation-space experiments
# Usage: bash run_activation_experiments.sh

set -e
cd /data/xun/github_mew/trans_tools

PYTHON="source /opt/venv/bin/activate && python"

echo "==========================================="
echo "Running Activation-Space Experiments"
echo "==========================================="

echo ""
echo "=== Experiment 11: Gate & Activation Norms ==="
source /opt/venv/bin/activate && python 11_activation_gates.py 2>&1 | tee outputs/11_run.log

echo ""
echo "=== Experiment 12: Attention Entropy ==="
source /opt/venv/bin/activate && python 12_attention_entropy.py 2>&1 | tee outputs/12_run.log

echo ""
echo "=== Experiment 13: Txt-Stream Ablation (requires full pipeline) ==="
source /opt/venv/bin/activate && python 13_ablation_txt_stream.py 2>&1 | tee outputs/13_run.log

echo ""
echo "==========================================="
echo "All experiments complete!"
echo "==========================================="
