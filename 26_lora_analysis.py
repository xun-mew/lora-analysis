"""
Experiment 26: Real LoRA Analysis — 2000302543387025082.safetensors

Style LoRA trained on ptv03-qwen-image-260202 EMA, rank=64, alpha=32, all-linear.

Analysis dimensions:
  1. Effective update magnitude per block per module (||alpha/r * B @ A||_F)
  2. Effective rank per block (intrinsic dimensionality used from rank-64 budget)
  3. Singular value spectrum decay (how concentrated is the LoRA update?)
  4. Cross-compare with exp 22 gradient sensitivity predictions
  5. Cross-compare with exp 11 gate magnitudes (do high-gate modules get large LoRA?)
  6. txt_mlp dead-zone confirmation (blocks 55–59 should be near-zero)
  7. img_mod dominance check (predicted: highest gradient → largest LoRA norms?)
  8. Weight-space LoRA vs base EMA: cosine similarity of LoRA direction to EMA columns
"""

import sys
sys.path.insert(0, '/data/xun/github_mew/naifu')

import os
import re
import json
import math
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from safetensors.torch import load_file

LORA_PATH = "/data/xun/lora_checkpoints/2000302543387025082.safetensors"
EMA_PATH  = "/data/xun/xun-checkpoint/checkpoints/ptv03-qwen-image-260202/ema.safetensors"
OUT_DIR   = "/data/xun/github_mew/trans_tools"
NUM_BLOCKS = 60
ALPHA = 32.0
RANK  = 64
SCALE = ALPHA / RANK   # 0.5

os.makedirs(f"{OUT_DIR}/outputs", exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)

# Module groups for plotting
IMG_ATTN  = ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0']
TXT_ATTN  = ['attn.add_q_proj', 'attn.add_k_proj', 'attn.add_v_proj', 'attn.to_add_out']
IMG_MLP   = ['img_mlp.net.0.proj', 'img_mlp.net.2']
TXT_MLP   = ['txt_mlp.net.0.proj', 'txt_mlp.net.2']
IMG_MOD   = ['img_mod.1']
TXT_MOD   = ['txt_mod.1']

MODULE_GROUPS = {
    'img_attn':  IMG_ATTN,
    'txt_attn':  TXT_ATTN,
    'img_mlp':   IMG_MLP,
    'txt_mlp':   TXT_MLP,
    'img_mod':   IMG_MOD,
    'txt_mod':   TXT_MOD,
}
GROUP_COLORS = {
    'img_attn': 'steelblue',
    'txt_attn': 'cornflowerblue',
    'img_mlp':  'firebrick',
    'txt_mlp':  'salmon',
    'img_mod':  'darkorange',
    'txt_mod':  'gold',
}


# ─────────────────────────── helpers ────────────────────────────────────────

def _AB(sd, block, module):
    """Return (A, B) float tensors for a block/module, or (None, None)."""
    prefix = f"transformer.transformer_blocks.{block}.{module}"
    key_a = f"{prefix}.lora_A.default.weight"
    key_b = f"{prefix}.lora_B.default.weight"
    if key_a not in sd or key_b not in sd:
        return None, None
    return sd[key_a].float(), sd[key_b].float()   # A: (r,in)  B: (out,r)


def _core_svd(A, B):
    """
    Singular values of (B @ A) without forming the large matrix.
    Uses QR decomposition: B = Q_B R_B, A^T = Q_A R_A
    Then svd(R_B @ R_A^T) gives singular values of B @ A.
    Cost: O(out*r^2 + in*r^2 + r^3) instead of O(out*in*r).
    """
    _, R_B = torch.linalg.qr(B)         # R_B: (r, r)
    _, R_A = torch.linalg.qr(A.T)       # R_A: (r, r)  (A^T = Q_A R_A)
    M = R_B @ R_A.T                     # (r, r) — same singular values as B@A
    sv = torch.linalg.svdvals(M)
    return sv.abs()


def frob_from_sv(sv):
    """||B@A||_F = sqrt(sum(sv^2))."""
    return float((sv ** 2).sum().sqrt())


def effective_rank(sv, thresh=0.01):
    """Number of singular values ≥ thresh * sv_max."""
    sv = sv[sv > 0]
    if len(sv) == 0:
        return 0
    return int((sv >= thresh * sv[0]).sum())


def spectral_decay(sv, top_k=32):
    """Singular values normalized to sv[0], first top_k entries."""
    sv = sv[:top_k]
    if sv[0] > 0:
        sv = sv / sv[0]
    return sv.cpu().numpy()


def group_frob(sd, block, group_modules):
    """Sum of scaled Frobenius norms across all modules in a group."""
    total = 0.0
    for m in group_modules:
        A, B = _AB(sd, block, m)
        if A is not None:
            sv = _core_svd(A, B)
            total += SCALE * frob_from_sv(sv)
    return total


def group_eff_rank(sd, block, group_modules):
    """Average effective rank across modules in a group."""
    ranks = []
    for m in group_modules:
        A, B = _AB(sd, block, m)
        if A is not None:
            sv = _core_svd(A, B)
            ranks.append(effective_rank(sv))
    return float(np.mean(ranks)) if ranks else 0.0


# ─────────────────────────── main ───────────────────────────────────────────

def main():
    print("Loading LoRA...")
    sd = load_file(LORA_PATH)
    print(f"  {len(sd)} tensors, rank={RANK}, alpha={ALPHA}, scale={SCALE}")

    # ── 1. Per-block per-group Frobenius norms ──
    print("\nComputing per-block norms and effective ranks...")
    blocks = list(range(NUM_BLOCKS))

    group_norms  = {g: [] for g in MODULE_GROUPS}
    group_eranks = {g: [] for g in MODULE_GROUPS}

    for b in blocks:
        for g, mods in MODULE_GROUPS.items():
            group_norms[g].append(group_frob(sd, b, mods))
            group_eranks[g].append(group_eff_rank(sd, b, mods))

    # ── 2. Spectral decay per group at representative blocks ──
    print("Computing spectral decay at key blocks...")
    key_blocks = [0, 10, 20, 30, 40, 50, 55, 59]
    spectra = {}  # {(block, group): sv_array}
    for b in key_blocks:
        for g, mods in MODULE_GROUPS.items():
            A, B = _AB(sd, b, mods[0])
            if A is not None:
                sv = _core_svd(A, B)
                spectra[(b, g)] = spectral_decay(sv, top_k=RANK)

    # ── 3. Load comparison data ──
    grad_data, gate_data = {}, {}
    grad_path = f"{OUT_DIR}/outputs/22_gradient_sensitivity.json"
    gate_path = f"{OUT_DIR}/outputs/11_activation_gates.json"

    if os.path.exists(grad_path):
        with open(grad_path) as f:
            raw = json.load(f)
        for b in blocks:
            d = raw.get('0.5', {}).get(str(b), {})
            grad_data[b] = {
                'img_mod':  d.get('img_mod_grad_frob', 0),
                'img_mlp':  d.get('img_mlp_grad_frob', 0),
                'img_attn': d.get('img_attn_grad_frob', 0),
                'txt_mlp':  d.get('txt_mlp_grad_frob', 0),
            }
    if os.path.exists(gate_path):
        with open(gate_path) as f:
            raw = json.load(f)
        for b in blocks:
            d = raw.get(str(b), {}).get('0.5', {})
            gate_data[b] = {
                'img_gate_mlp':  d.get('img_gate_mlp_mean', 0),
                'img_gate_attn': d.get('img_gate_attn_mean', 0),
                'txt_gate_mlp':  d.get('txt_gate_mlp_mean', 0),
                'txt_gate_attn': d.get('txt_gate_attn_mean', 0),
            }

    # ── 4. Summary printout ──
    print("\n" + "=" * 90)
    print("LORA UPDATE NORM  (||SCALE * B@A||_F)  per group per block (selected)")
    print("=" * 90)
    print(f"{'Blk':>4} | {'img_mod':>10} | {'img_attn':>10} | {'img_mlp':>10} "
          f"| {'txt_attn':>10} | {'txt_mlp':>10} | {'txt_mod':>10}")
    print("-" * 90)
    for b in list(range(0, 60, 5)) + [57, 59]:
        row = "  ← late" if b >= 50 else ""
        print(f"  {b:3d} | "
              f"{group_norms['img_mod'][b]:10.2f} | "
              f"{group_norms['img_attn'][b]:10.2f} | "
              f"{group_norms['img_mlp'][b]:10.2f} | "
              f"{group_norms['txt_attn'][b]:10.2f} | "
              f"{group_norms['txt_mlp'][b]:10.2f} | "
              f"{group_norms['txt_mod'][b]:10.2f}{row}")
    print("=" * 90)

    print("\n" + "=" * 90)
    print("EFFECTIVE RANK (singular values ≥ 1% of σ_max, out of rank-64)")
    print("=" * 90)
    print(f"{'Blk':>4} | {'img_mod':>10} | {'img_attn':>10} | {'img_mlp':>10} "
          f"| {'txt_attn':>10} | {'txt_mlp':>10}")
    print("-" * 90)
    for b in list(range(0, 60, 5)) + [57, 59]:
        print(f"  {b:3d} | "
              f"{group_eranks['img_mod'][b]:10.1f} | "
              f"{group_eranks['img_attn'][b]:10.1f} | "
              f"{group_eranks['img_mlp'][b]:10.1f} | "
              f"{group_eranks['txt_attn'][b]:10.1f} | "
              f"{group_eranks['txt_mlp'][b]:10.1f}")

    # ── 5. Correlation: LoRA norm vs gradient ──
    if grad_data:
        print("\n" + "=" * 70)
        print("GRADIENT PREDICTION vs ACTUAL LORA NORM (Spearman correlation)")
        print("=" * 70)
        for lora_g, grad_g in [('img_mod', 'img_mod'), ('img_mlp', 'img_mlp'),
                                ('img_attn', 'img_attn'), ('txt_mlp', 'txt_mlp')]:
            lora_vals = group_norms[lora_g]
            grad_vals = [grad_data[b].get(grad_g, 0) for b in blocks]
            if max(grad_vals) > 0:
                from scipy.stats import spearmanr
                rho, p = spearmanr(lora_vals, grad_vals)
                print(f"  {lora_g:12s}: Spearman ρ={rho:+.3f}  p={p:.3f}")

    # ── 6. txt_mlp dead-zone verification ──
    print("\n" + "=" * 60)
    print("TXT_MLP NORM PROFILE (exp 22 predicted: blks 55-59 ≈ 0)")
    print("=" * 60)
    for b in [45, 50, 53, 55, 56, 57, 58, 59]:
        n = group_norms['txt_mlp'][b]
        flag = " ← predicted dead" if b >= 55 else ""
        print(f"  blk{b:2d}: {n:.4f}{flag}")

    # ── 7. EMA alignment (LoRA direction vs base weight) ──
    print("\nLoading EMA for alignment analysis (first 10 blocks, img_mod only)...")
    try:
        ema = load_file(EMA_PATH)
        print("  EMA loaded. Computing cosine alignment for img_mod...")
        alignments = []
        for b in range(NUM_BLOCKS):
            A, B = _AB(sd, b, 'img_mod.1')
            ema_key = f"transformer_blocks.{b}.img_mod.1.weight"
            if A is not None and ema_key in ema:
                W_base = ema[ema_key].float()
                sv = _core_svd(A, B)
                lora_frob = SCALE * frob_from_sv(sv)
                ema_frob  = float(W_base.norm())
                # Frobenius inner product without forming B@A:
                # <B@A, W_base> = trace(Aᵀ Bᵀ W_base) = (A * (Bᵀ W_base)).sum()
                # B.T@W_base: (r,out)@(out,in) = (r,in); then elementwise with A (r,in)
                dot = float(SCALE * (A * (B.T @ W_base)).sum())
                # Fallback: direct if matrices small enough
                cos = dot / (lora_frob * ema_frob + 1e-12)
                alignments.append((b, cos, lora_frob, ema_frob))
        print(f"\n{'Blk':>4} | {'LoRA norm':>12} | {'EMA norm':>12} | {'LoRA/EMA ratio':>15} | {'cosine align':>14}")
        print("-" * 70)
        for b, cos, ln, bn in alignments[::5] + [alignments[-2], alignments[-1]]:
            ratio = ln / bn if bn > 0 else float('inf')
            print(f"  {b:3d} | {ln:12.2f} | {bn:12.1f} | {ratio:15.4f} | {cos:14.6f}")
    except Exception as e:
        print(f"  EMA load failed: {e}")
        alignments = []

    # ─── PLOTS ───────────────────────────────────────────────────────────────
    print("\nPlotting...")

    # ── Plot 1: Norm profiles per group ──
    fig, axes = plt.subplots(3, 2, figsize=(18, 16))
    fig.suptitle('Experiment 26: LoRA Update Magnitude per Block\n'
                 f'Style LoRA rank={RANK} α={ALPHA:.0f}  ||scale·B@A||_F',
                 fontsize=13, fontweight='bold')
    for ax, (g, mods) in zip(axes.flatten(), MODULE_GROUPS.items()):
        vals = group_norms[g]
        ax.bar(blocks, vals, color=GROUP_COLORS[g], alpha=0.75, label=f'{g} norm')
        ax.set_title(f'{g}  (modules: {", ".join(m.split(".")[-1] for m in mods)})',
                     fontsize=9, fontweight='bold')
        ax.set_ylabel('Frobenius norm')
        ax.set_xlabel('Block')
        ax.axvspan(55, 59, alpha=0.12, color='red', label='predicted dead zone')
        ax.set_xlim(-1, 60)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26_lora_norms.png"
    plt.savefig(p, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # ── Plot 2: Effective rank profiles ──
    fig, axes = plt.subplots(3, 2, figsize=(18, 16))
    fig.suptitle('Experiment 26: LoRA Effective Rank per Block\n'
                 f'(# singular values ≥ 1% of σ_max, out of rank={RANK})',
                 fontsize=13, fontweight='bold')
    for ax, (g, mods) in zip(axes.flatten(), MODULE_GROUPS.items()):
        vals = group_eranks[g]
        ax.bar(blocks, vals, color=GROUP_COLORS[g], alpha=0.75)
        ax.axhline(RANK, color='gray', ls='--', lw=1, alpha=0.5, label=f'max={RANK}')
        ax.set_title(f'{g} — effective rank', fontsize=9, fontweight='bold')
        ax.set_ylabel('Effective rank')
        ax.set_xlabel('Block')
        ax.axvspan(55, 59, alpha=0.12, color='red')
        ax.set_xlim(-1, 60)
        ax.set_ylim(0, RANK + 4)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26_lora_eranks.png"
    plt.savefig(p, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # ── Plot 3: Gradient prediction vs actual norm (overlay) ──
    if grad_data:
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        fig.suptitle('Experiment 26: Gradient Prediction vs Actual LoRA Norm\n'
                     '(validates exp 22 gradient sensitivity as LoRA targeting guide)',
                     fontsize=12, fontweight='bold')
        pairs = [('img_mod', 'img_mod'), ('img_mlp', 'img_mlp'),
                 ('img_attn', 'img_attn'), ('txt_mlp', 'txt_mlp')]
        for ax, (lg, gg) in zip(axes.flatten(), pairs):
            lora_v = np.array(group_norms[lg])
            grad_v = np.array([grad_data[b].get(gg, 0) for b in blocks])
            # Normalize for overlay
            ln_max = lora_v.max() or 1
            gn_max = grad_v.max() or 1
            ax2 = ax.twinx()
            ax.bar(blocks, lora_v / ln_max, color=GROUP_COLORS.get(lg, 'gray'),
                   alpha=0.5, label='LoRA norm (normalized)')
            ax2.plot(blocks, grad_v / gn_max, 'k-o', ms=4, lw=1.5,
                     label='Gradient (normalized)')
            ax.set_title(f'{lg}', fontsize=10, fontweight='bold')
            ax.set_ylabel('LoRA norm (bar)', color=GROUP_COLORS.get(lg, 'gray'))
            ax2.set_ylabel('Gradient norm (line)', color='black')
            ax.set_xlim(-1, 60)
            ax.grid(alpha=0.2)
            ax.legend(loc='upper left', fontsize=8)
            ax2.legend(loc='upper right', fontsize=8)
        plt.tight_layout()
        p = f"{OUT_DIR}/figures/26_grad_vs_lora.png"
        plt.savefig(p, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {p}")

    # ── Plot 4: Spectral decay heatmap ──
    # Show how quickly singular values decay at key blocks, for img_mod and img_mlp
    fig, axes = plt.subplots(2, len(key_blocks), figsize=(22, 8))
    fig.suptitle('Experiment 26: Singular Value Decay of LoRA Update\n'
                 '(normalized to σ₁; full rank=64 budget used?)',
                 fontsize=12, fontweight='bold')
    for col, b in enumerate(key_blocks):
        for row, g in enumerate(['img_mod', 'img_mlp']):
            ax = axes[row, col]
            sv = spectra.get((b, g))
            if sv is not None:
                ax.plot(np.arange(1, len(sv) + 1), sv,
                        color=GROUP_COLORS[g], lw=2)
                ax.fill_between(np.arange(1, len(sv) + 1), sv,
                                alpha=0.2, color=GROUP_COLORS[g])
                ax.axhline(0.01, color='gray', ls='--', lw=0.8, alpha=0.5)
                eff_r = int((sv >= 0.01).sum())
                ax.set_title(f'blk{b} {g}\neff_r={eff_r}', fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.set_xlim(1, min(RANK, 32))
            ax.grid(alpha=0.25)
            if col == 0:
                ax.set_ylabel('σᵢ/σ₁', fontsize=8)
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26_spectral_decay.png"
    plt.savefig(p, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # ── Plot 5: Combined overview heatmap ──
    # Rows = module groups, Cols = blocks, Value = normalized Frobenius norm
    fig, ax = plt.subplots(figsize=(22, 5))
    group_list = list(MODULE_GROUPS.keys())
    matrix = np.zeros((len(group_list), NUM_BLOCKS))
    for gi, g in enumerate(group_list):
        vals = np.array(group_norms[g])
        vmax = vals.max() or 1
        matrix[gi] = vals / vmax
    im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='Normalized LoRA norm (per-row max=1)')
    ax.set_yticks(range(len(group_list)))
    ax.set_yticklabels(group_list, fontsize=10)
    ax.set_xlabel('Block index', fontsize=11)
    ax.set_title('Experiment 26: LoRA Update Magnitude Overview\n'
                 '(each row normalized to its own max; shows relative within-group variation)',
                 fontsize=11, fontweight='bold')
    # Add block tick labels
    tick_positions = list(range(0, 60, 5)) + [59]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([str(b) for b in tick_positions])
    plt.tight_layout()
    p = f"{OUT_DIR}/figures/26_lora_overview_heatmap.png"
    plt.savefig(p, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {p}")

    # ─── Save results ────────────────────────────────────────────────────────
    results = {
        'lora_path': LORA_PATH,
        'rank': RANK,
        'alpha': ALPHA,
        'scale': SCALE,
        'total_lora_params': sum(v.numel() for v in sd.values() if v.ndim > 0),
        'group_norms': {g: [float(x) for x in group_norms[g]] for g in MODULE_GROUPS},
        'group_eranks': {g: [float(x) for x in group_eranks[g]] for g in MODULE_GROUPS},
        'ema_alignments': [
            {'block': b, 'cos': float(cos), 'lora_norm': float(ln), 'ema_norm': float(bn)}
            for b, cos, ln, bn in alignments
        ] if alignments else [],
    }
    out_path = f"{OUT_DIR}/outputs/26_lora_analysis.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")
    print("Experiment 26 complete.")


if __name__ == "__main__":
    main()
