"""
Experiment 21: Real LoRA File Analysis

Run this once real LoRA files (character or style) are available.
Usage:
    python 21_real_lora_analysis.py --lora /path/to/lora.safetensors [--type style|character]

Analyzes a real LoRA against our predicted rank requirements from exp 14-20:
  1. What rank did the LoRA actually use per block/component?
  2. How does the LoRA weight update magnitude compare to our predicted sensitivity?
  3. Is the LoRA's implicit rank (stable rank of ΔW) consistent with our activation rank estimates?
  4. Which blocks did the LoRA skip / over/under-provision?
  5. Comparative efficiency: % style signal captured per parameter

The script auto-detects LoRA format (diffusers-native, kohya-ss, or custom).
"""

import sys
import json
import argparse
import math
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = "/data/xun/github_mew/trans_tools"

# Our predicted optimal rank per block (from activation analysis, t=0.5, 95% energy threshold)
PREDICTED_RANK = {
    **{b: 128 for b in range(0, 30)},    # Early blocks: high rank needed
    **{b: 90 for b in range(30, 45)},    # Mid blocks: somewhat lower
    **{b: 64 for b in range(45, 50)},    # Upper mid
    **{b: 32 for b in range(50, 57)},    # Late blocks
    57: 16, 58: 16, 59: 4,               # Very late: low rank
}

# Expected sensitivity (from exp 15: img_mlp frob_delta, style variation)
STYLE_SENSITIVITY = {
    **{b: 50e3 for b in range(0, 20)},
    **{b: 150e3 for b in range(20, 44)},
    **{b: 50e3 for b in range(44, 56)},
    57: 198e3, 58: 89e3, 59: 20e6,
}


def detect_lora_format(sd):
    """Detect whether this is diffusers-native, kohya-ss, or custom LoRA format."""
    keys = list(sd.keys())[:10]
    if any('lora_A' in k for k in keys):
        return 'diffusers_native'
    if any('lora_up' in k or 'lora_down' in k for k in keys):
        return 'kohya_ss'
    return 'unknown'


def parse_block_component(key, fmt):
    """Extract (block_idx, component_name) from a LoRA key."""
    import re
    if fmt == 'diffusers_native':
        # e.g.: transformer.transformer_blocks.57.img_mlp.net.0.proj.lora_A.weight
        m = re.search(r'transformer_blocks\.(\d+)\.([\w.]+)\.lora_[AB]', key)
        if m:
            return int(m.group(1)), m.group(2)
    elif fmt == 'kohya_ss':
        # e.g.: lora_unet_transformer_blocks_57_img_mlp_net_0_proj.lora_up.weight
        m = re.search(r'transformer_blocks_(\d+)_([\w_]+)\.lora_', key)
        if m:
            comp = m.group(2).replace('_', '.')
            return int(m.group(1)), comp
    return None, None


def load_lora(path):
    """Load LoRA safetensors file."""
    try:
        from safetensors.torch import load_file
        return load_file(path)
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return {}


def analyze_lora(sd, fmt):
    """Extract per-block, per-component LoRA rank and effective magnitude."""
    results = {}  # {block: {comp: {rank, eff_rank, frob, lora_r}}}

    # Group A and B matrices
    pairs = {}  # key_prefix → {A: tensor, B: tensor}
    for k, v in sd.items():
        if fmt == 'diffusers_native':
            if 'lora_A' in k:
                prefix = k.replace('.lora_A.weight', '')
                pairs.setdefault(prefix, {})['A'] = v
            elif 'lora_B' in k:
                prefix = k.replace('.lora_B.weight', '')
                pairs.setdefault(prefix, {})['B'] = v
        elif fmt == 'kohya_ss':
            if 'lora_down' in k:
                prefix = k.replace('.lora_down.weight', '')
                pairs.setdefault(prefix, {})['A'] = v
            elif 'lora_up' in k:
                prefix = k.replace('.lora_up.weight', '')
                pairs.setdefault(prefix, {})['B'] = v

    for prefix, mats in pairs.items():
        if 'A' not in mats or 'B' not in mats:
            continue
        A = mats['A'].float()  # [r, in]
        B = mats['B'].float()  # [out, r]

        # Explicit rank from matrix shape
        lora_r = A.shape[0]

        # Compute ΔW = B @ A: [out, in]
        dW = B @ A
        frob = dW.norm().item()

        # Effective (stable) rank of ΔW
        svs = torch.linalg.svdvals(dW)
        sq = svs ** 2
        eff_rank = (svs.sum().item() ** 2) / sq.sum().item() if sq.sum() > 0 else 0

        # Map to block/component
        block, comp = parse_block_component(prefix, fmt)
        if block is None:
            continue

        results.setdefault(block, {})[comp] = {
            'lora_r': lora_r,
            'eff_rank': eff_rank,
            'frob': frob,
            'dW_shape': list(dW.shape),
        }

    return results


def compare_to_predictions(lora_results):
    """Compare real LoRA ranks to our predicted requirements."""
    print("\n" + "=" * 90)
    print("REAL LoRA ANALYSIS: Block-Level Comparison vs Predictions")
    print("=" * 90)

    blocks_with_lora = sorted(lora_results.keys())
    n_blocks = len(blocks_with_lora)
    print(f"LoRA applied to {n_blocks} blocks: {blocks_with_lora[:10]}{'...' if n_blocks > 10 else ''}")
    print()

    print(f"{'Blk':>4} | {'Component':>25} | {'LoRA-r':>7} | {'Eff-rank':>9} | "
          f"{'Frob':>10} | {'Pred-r':>7} | {'Over/Under':>10}")
    print("-" * 85)

    total_params = 0
    for b in sorted(lora_results.keys()):
        for comp, stats in lora_results[b].items():
            r = stats['lora_r']
            eff_r = stats['eff_rank']
            frob = stats['frob']
            pred_r = PREDICTED_RANK.get(b, 64)
            ratio = r / pred_r
            flag = 'OVER' if ratio > 1.5 else ('UNDER' if ratio < 0.5 else 'OK')
            shape = stats['dW_shape']
            params = r * (shape[0] + shape[1]) if len(shape) == 2 else 0
            total_params += params
            print(f"  {b:3d} | {comp:>25} | {r:7d} | {eff_r:9.1f} | "
                  f"{frob:10.1e} | {pred_r:7d} | {flag:>10}  ({ratio:.1f}×)")

    print(f"\nTotal LoRA params: {total_params / 1e6:.1f}M")
    print("=" * 90)


def plot_comparison(lora_results, lora_path):
    blocks = sorted(lora_results.keys())

    # Extract img_mlp stats (most comparable to our analysis)
    lora_ranks = {}
    eff_ranks = {}
    frobs = {}
    for b in blocks:
        for comp, stats in lora_results[b].items():
            if 'img_mlp' in comp:
                lora_ranks[b] = stats['lora_r']
                eff_ranks[b] = stats['eff_rank']
                frobs[b] = stats['frob']

    pred_ranks = [PREDICTED_RANK.get(b, 64) for b in range(60)]
    real_ranks = [lora_ranks.get(b, 0) for b in range(60)]
    real_eff = [eff_ranks.get(b, 0) for b in range(60)]

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle(f'Real LoRA Analysis: {Path(lora_path).name}\nvs. Predicted Rank Requirements',
                 fontsize=12, fontweight='bold')

    ax = axes[0]
    ax.fill_between(range(60), 0, pred_ranks, alpha=0.25, color='blue', label='Predicted required rank')
    ax.plot(range(60), pred_ranks, color='navy', lw=1.5, ls='--')
    ax.bar(range(60), real_ranks, color='red', alpha=0.7, label='Real LoRA rank')
    ax.plot([b for b in range(60) if real_eff[b] > 0],
            [real_eff[b] for b in range(60) if real_eff[b] > 0],
            'r:', lw=1.5, label='Effective (stable) rank')
    ax.axhline(16, color='orange', ls=':', lw=1, label='r=16')
    ax.axhline(64, color='gray', ls=':', lw=1, label='r=64')
    ax.set_ylabel('Rank')
    ax.set_title('LoRA Rank: Real vs. Predicted (img_mlp)', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ratio = [real_ranks[b] / pred_ranks[b] if pred_ranks[b] > 0 and real_ranks[b] > 0 else 0
             for b in range(60)]
    colors = ['green' if 0.5 <= r <= 1.5 else ('red' if r > 1.5 else 'orange') for r in ratio]
    ax.bar(range(60), ratio, color=colors, alpha=0.7)
    ax.axhline(1.0, color='k', lw=1.5, ls='-', label='Predicted = actual')
    ax.axhline(0.5, color='orange', lw=1, ls='--', label='Under-provisioned (0.5×)')
    ax.axhline(1.5, color='red', lw=1, ls='--', label='Over-provisioned (1.5×)')
    ax.set_ylabel('Real rank / Predicted rank')
    ax.set_title('LoRA Rank Efficiency (green=well-matched, red=over, orange=under)',
                 fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    pred_sens = [STYLE_SENSITIVITY.get(b, 50e3) for b in range(60)]
    real_frobs_all = [frobs.get(b, 0) for b in range(60)]
    # Normalize both to compare
    ps_max = max(pred_sens)
    rf_max = max(real_frobs_all) if max(real_frobs_all) > 0 else 1
    ax.plot(range(60), [s / ps_max for s in pred_sens], color='blue', lw=2, label='Predicted sensitivity (norm)')
    ax.plot(range(60), [f / rf_max for f in real_frobs_all], 'r-o', ms=4, lw=1.5, label='Real LoRA ΔW Frobenius (norm)')
    ax.set_ylabel('Normalized value')
    ax.set_title('Sensitivity Alignment: Do High-Rank Real LoRA Weights Match Sensitive Blocks?',
                 fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    lora_name = Path(lora_path).stem
    path = f"{OUT_DIR}/figures/21_real_lora_{lora_name}.png"
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description='Analyze a real LoRA file vs. our predictions')
    parser.add_argument('--lora', required=True, help='Path to LoRA .safetensors file')
    parser.add_argument('--type', default='unknown', choices=['style', 'character', 'unknown'])
    args = parser.parse_args()

    print(f"Loading LoRA: {args.lora}")
    sd = load_lora(args.lora)
    if not sd:
        print("Failed to load LoRA")
        return

    print(f"Keys: {len(sd)} tensors")
    fmt = detect_lora_format(sd)
    print(f"Detected format: {fmt}")

    print("Analyzing LoRA rank structure...")
    lora_results = analyze_lora(sd, fmt)
    print(f"Found LoRA in {len(lora_results)} blocks")

    compare_to_predictions(lora_results)
    plot_comparison(lora_results, args.lora)

    save_path = f"{OUT_DIR}/outputs/21_lora_analysis_{Path(args.lora).stem}.json"
    with open(save_path, "w") as f:
        json.dump({str(b): {comp: {k: float(v) if not isinstance(v, list) else v
                                   for k, v in stats.items()}
                            for comp, stats in block.items()}
                   for b, block in lora_results.items()}, f, indent=2)
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
